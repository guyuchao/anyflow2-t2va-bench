import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

import torch.multiprocessing as mp

from anyflow_bench import AnyFlowBench


class FixtureBench(AnyFlowBench):
    def __init__(self, failure=None):
        super().__init__(devices=['cpu'])
        self.failure = failure

    def _prepare(self, samples_dir, output_dir):
        if self.failure == 'prepare':
            raise ValueError('prepare failure')
        output_dir.mkdir(parents=True, exist_ok=True)
        with (output_dir / 'prepared').open('a') as stream:
            stream.write('prepared\n')
        self.config_path = output_dir / 'runtime.json'
        tasks = [(str(i), output_dir / 'media.json', output_dir) for i in range(20)
                 if not (output_dir / f'{i}.json').exists()]
        return tasks

    def _run(self, module, args, log, python=None):
        metric = args[args.index('--metric') + 1]
        if self.failure == 'score' and metric == '1':
            raise ValueError('score failure')
        output = Path(args[args.index('--output') + 1])
        with (output / f'{metric}.json').open('x') as stream:
            json.dump({'value': int(metric), 'rank': os.environ.get('RANK', '0')}, stream)

    def _summarize(self, output, model):
        if self.failure == 'summary':
            raise ValueError('summary failure')
        values = [json.loads((output / f'{i}.json').read_text())['value'] for i in range(20)]
        result = {'model': model, 'mean': sum(values) / len(values)}
        with (output / 'summary_calls').open('a') as stream:
            stream.write('summary\n')
        (output / 'summary.json').write_text(json.dumps(result))
        return result


def worker(rank, world, port, folder, failure):
    os.environ.update(RANK=str(rank), LOCAL_RANK=str(rank), WORLD_SIZE=str(world),
                      MASTER_ADDR='127.0.0.1', MASTER_PORT=str(port))
    bench = FixtureBench(failure)
    try:
        for step in (4, 8):
            result = bench.evaluate(folder, Path(folder) / f'step{step}', f'step{step}')
            assert result == {'model': f'step{step}', 'mean': 9.5}
        # Resume with no pending tasks must still synchronize and return a summary.
        bench.evaluate(folder, Path(folder) / 'step4', 'step4')
    except RuntimeError as exc:
        if failure is None:
            raise
        (Path(folder) / f'error{rank}').write_text(str(exc))
    else:
        assert failure is None


class DistributedTests(unittest.TestCase):
    def run_workers(self, folder, failure=None):
        with socket.socket() as sock:
            sock.bind(('127.0.0.1', 0))
            port = sock.getsockname()[1]
        context = mp.start_processes(worker, args=(3, port, folder, failure), nprocs=3,
                                     join=False, start_method='fork')
        import time
        deadline = time.monotonic() + 60
        while not context.join(timeout=1):
            if time.monotonic() > deadline:
                for process in context.processes:
                    process.terminate()
                self.fail('Distributed evaluation timed out')

    def test_partition_resume_and_single_process_equivalence(self):
        with tempfile.TemporaryDirectory() as folder:
            self.run_workers(folder)
            output = Path(folder) / 'step4'
            actual = json.loads((output / 'summary.json').read_text())
            expected = FixtureBench().evaluate(folder, Path(folder) / 'single', 'step4')
            self.assertEqual(actual, expected)
            for i in range(20):
                self.assertEqual(json.loads((output / f'{i}.json').read_text())['rank'], str(i % 3))
            self.assertEqual((output / 'prepared').read_text().splitlines(), ['prepared'] * 2)
            self.assertEqual((output / 'summary_calls').read_text().splitlines(), ['summary'] * 2)
            self.assertEqual((Path(folder) / 'step8' / 'summary_calls').read_text(), 'summary\n')

    def test_torchrun_repeated_evaluation(self):
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder) / 'repeat.py'
            script.write_text(
                'import sys\nfrom pathlib import Path\n'
                f'sys.path.insert(0, {str(Path(__file__).parent)!r})\n'
                'from test_distributed import FixtureBench\n'
                f'folder = Path({folder!r})\n'
                'for step in (4, 8, 32):\n'
                '    result = FixtureBench().evaluate(folder, folder / str(step), str(step))\n'
                '    assert result == {"model": str(step), "mean": 9.5}\n'
            )
            result = subprocess.run(
                [sys.executable, '-m', 'torch.distributed.run', '--standalone', '--nproc-per-node=2', str(script)],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stdout)
            for step in (4, 8, 32):
                self.assertEqual((Path(folder) / str(step) / 'summary_calls').read_text(), 'summary\n')

    def test_failures_reach_every_rank(self):
        for phase in ('prepare', 'score', 'summary'):
            with self.subTest(phase=phase), tempfile.TemporaryDirectory() as folder:
                self.run_workers(folder, phase)
                errors = [(Path(folder) / f'error{i}').read_text() for i in range(3)]
                self.assertEqual(len(set(errors)), 1)
                self.assertIn(f'{phase} failure', errors[0])
