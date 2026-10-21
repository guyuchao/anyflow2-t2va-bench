"""CPU-only public API; each GPU metric runs in its configured interpreter."""
import atexit
import csv
import os
import shutil
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from queue import Queue
import subprocess
import sys
import tempfile

from .common import (ROOT, QUALITY, SEMANTIC, AUDIO_METRICS, load_config, load_prompts,
                     read_json, sha256, verify_input, expanded_prompts)


def generation_samples(vbench_samples_per_prompt=1):
    """Both frozen prompt sets, with independent zero-based seeds and filenames."""
    return [dict(row, benchmark=dataset, video_path=f'{dataset}/{row["sample_index"]}.mp4')
            for dataset in ('vbench', 'videogen_eval') for row in expanded_prompts(dataset, vbench_samples_per_prompt)]


def summary_row(report, model):
    """One horizontal row: model plus the eight agreed metrics, in group order."""
    if not report['benchmark_complete'] or report['evaluation_mode'] != 'full':
        raise ValueError('A final summary requires a complete benchmark')
    row = {'model': model}
    row.update({k: 100 * report['video'][k] for k in ('total_video_quality', 'quality', 'semantic')})
    row.update({k: report['audio'][k] for k in (
        'audio_aesthetics', 'imagebind_AV', 'desync_seconds', 'javis_score', 'imagebind_AT')})
    return row


class AnyFlowBench:
    """Evaluate samples/{vbench,videogen_eval}/{sample_index}.mp4.

    The runtime JSON selects checkpoint paths and per-metric Python interpreters.
    Existing scores are reusable only for identical inputs, config, and package code.
    """

    def __init__(self, config=None, devices=('cuda:0',), cache_dir='experiments/pretrained_models', width=832, height=480,
                 vbench_samples_per_prompt=None, deterministic=None):
        self.config_path = Path(config).resolve() if config is not None else None
        if config is not None:
            self.config = load_config(self.config_path)
        else:
            from .assets import model_paths
            paths = model_paths(cache_dir)
            paths.update(ffmpeg=shutil.which('ffmpeg'), ffprobe=shutil.which('ffprobe'))
            self.config = {'paths': paths, 'python': {'vbench': sys.executable},
                           'video': {'width': width, 'height': height}}
        if vbench_samples_per_prompt is not None:
            if not isinstance(vbench_samples_per_prompt, int) or isinstance(vbench_samples_per_prompt, bool) or vbench_samples_per_prompt < 1:
                raise ValueError('vbench_samples_per_prompt must be a positive integer')
            self.config['vbench_samples_per_prompt'] = vbench_samples_per_prompt
        if deterministic is not None:
            self.config['deterministic'] = deterministic
        if vbench_samples_per_prompt is not None or deterministic is not None:
            self.config_path = None
        self.devices = tuple(devices)
        if not self.devices or len(set(self.devices)) != len(self.devices):
            raise ValueError('Provide at least one distinct scoring device')

    def _env(self):
        env = os.environ.copy()
        # Workers are single-process scorers, never members of the training job.
        for key in list(env):
            if key in ('RANK', 'LOCAL_RANK', 'WORLD_SIZE', 'LOCAL_WORLD_SIZE', 'GROUP_RANK',
                       'ROLE_RANK', 'ROLE_WORLD_SIZE', 'MASTER_ADDR', 'MASTER_PORT') or key.startswith('TORCHELASTIC_'):
                env.pop(key)
        ffmpeg_bin = Path(self.config['paths']['ffmpeg']).parent
        env['PATH'] = str(ffmpeg_bin) + os.pathsep + env.get('PATH', '')
        env['LD_LIBRARY_PATH'] = str(ffmpeg_bin.parent / 'lib') + os.pathsep + env.get('LD_LIBRARY_PATH', '')
        env.update(OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1')
        env['PYTHONHASHSEED'] = '42'
        if self.config.get('deterministic', False):
            env['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        return env

    def _run(self, module, args, log, python=None):
        args = list(map(str, args))
        env = self._env()
        if module == 'score' and '--device' in args:
            position = args.index('--device') + 1
            device = args[position]
            if device.startswith('cuda:'):
                index = int(device.split(':')[1])
                visible = env.get('CUDA_VISIBLE_DEVICES')
                env['CUDA_VISIBLE_DEVICES'] = visible.split(',')[index] if visible is not None else str(index)
                args[position] = 'cuda:0'
            elif device == 'cpu':
                env['CUDA_VISIBLE_DEVICES'] = ''
        # Expose this package alone, never the frontend's entire site-packages.
        # Each configured interpreter must keep its own Torch/Transformers versions.
        with tempfile.TemporaryDirectory(prefix='anyflow-bench-import-') as package_dir:
            (Path(package_dir) / 'anyflow_bench').symlink_to(ROOT, target_is_directory=True)
            env['PYTHONPATH'] = package_dir + os.pathsep + env.get('PYTHONPATH', '')
            with Path(log).open('w') as stream:
                proc = subprocess.run([python or sys.executable, '-m', f'anyflow_bench.{module}',
                                       *args], env=env, stdout=stream, stderr=subprocess.STDOUT)
        if proc.returncode:
            raise RuntimeError(f'{module} failed with exit {proc.returncode}; see {log}')

    def evaluate(self, samples_dir, output_dir, model='model', smoke_indices=None):
        self.smoke_indices = smoke_indices
        output = Path(output_dir).resolve()
        if int(os.environ.get('WORLD_SIZE', '1')) == 1:
            tasks = self._prepare(samples_dir, output)
            self._score(tasks, self.devices)
            return self._summarize(output, model)

        import torch.distributed as dist
        if not dist.is_initialized():
            dist.init_process_group('gloo', timeout=timedelta(hours=6))
            atexit.register(lambda: dist.destroy_process_group() if dist.is_initialized() else None)
        rank, world = dist.get_rank(), dist.get_world_size()
        prepared = self._distributed_phase(
            lambda: (self._prepare(samples_dir, output), self.config_path) if rank == 0 else None, dist,
        )
        payload = [prepared]
        dist.broadcast_object_list(payload, src=0)
        tasks, self.config_path = payload[0]
        devices = ('cpu',) if self.devices == ('cpu',) else (f"cuda:{os.environ['LOCAL_RANK']}",)
        self._distributed_phase(lambda: self._score(tasks[rank::world], devices), dist)
        result = self._distributed_phase(lambda: self._summarize(output, model) if rank == 0 else None, dist)
        payload = [result]
        dist.broadcast_object_list(payload, src=0)
        return payload[0]

    @staticmethod
    def _distributed_phase(operation, dist):
        result, error = None, None
        try:
            result = operation()
        except Exception as exc:
            error = f'rank {dist.get_rank()}: {type(exc).__name__}: {exc}'
        errors = [None] * dist.get_world_size()
        dist.all_gather_object(errors, error)
        if any(errors):
            raise RuntimeError('; '.join(error for error in errors if error))
        return result

    def _prepare(self, samples_dir, output_dir):
        from .summarize import load_group

        samples_dir, output = Path(samples_dir).resolve(), Path(output_dir).resolve()
        output.mkdir(parents=True, exist_ok=True)
        # Refuse to mix resumed results with a different evaluator implementation.
        signature = {str(p.relative_to(ROOT)): sha256(p) for p in sorted(ROOT.rglob('*'))
                     if p.is_file() and p.suffix in ('.py', '.json', '.yaml')}
        from .common import write_json
        if self.config_path is None:
            self.config_path = output / 'runtime.json'
            write_json(self.config_path, self.config)
        source_record = output / 'evaluator_sources.json'
        if source_record.exists() and read_json(source_record) != signature:
            raise ValueError('Evaluator code or prompts changed; use a new output directory')
        write_json(source_record, signature)
        tasks = []
        for dataset, metrics in [('vbench', QUALITY + SEMANTIC), ('videogen_eval', AUDIO_METRICS)]:
            folder = output / dataset
            folder.mkdir(exist_ok=True)
            media = folder / 'media.json'
            if not media.exists():
                self._run('prepare', ['--dataset', dataset, '--videos', samples_dir / dataset,
                          '--out', folder, '--config', self.config_path] +
                          (['--smoke-indices', ','.join(map(str, self.smoke_indices[dataset]))] if self.smoke_indices else []),
                          folder / 'prepare.log')
            payload = verify_input(media, metrics[0], allow_smoke=bool(self.smoke_indices))
            repeats = self.config.get('vbench_samples_per_prompt', 1) if dataset == 'vbench' else 1
            if payload.get('samples_per_prompt', 1) != repeats:
                raise ValueError('Prepared sample multiplicity differs from config; use a new output directory')
            expected_indices = [i * repeats + j for i in self.smoke_indices[dataset] for j in range(repeats)] if self.smoke_indices else None
            if self.smoke_indices and payload['sample_indices'] != expected_indices:
                raise ValueError('Prepared smoke sample indices differ from requested indices')
            if payload.get('video', {'width': 832, 'height': 480}) != self.config.get('video', {'width': 832, 'height': 480}):
                raise ValueError('Prepared media resolution differs from config; use a new output directory')
            expected_paths = [str((samples_dir / dataset / f'{r["sample_index"]}.mp4').resolve())
                              for r in payload['records']]
            if [r['video_path'] for r in payload['records']] != expected_paths:
                raise ValueError('Prepared media belongs to another input directory')
            if dataset == 'vbench' and sha256(folder / 'vbench_full_info.json') != payload['vbench_info_sha256']:
                raise ValueError('VBench scoring labels changed')
            scores = folder / 'scores'
            scores.mkdir(exist_ok=True)
            for metric in metrics:
                result = scores / f'{metric}.json'
                if result.exists():
                    cached = load_group(scores, [metric], dataset, smoke=bool(self.smoke_indices))[metric]
                    if cached['input_sha256'] != sha256(media) or cached['config_sha256'] != sha256(self.config_path):
                        raise ValueError(f'Stale cached score: {result}')
                else:
                    tasks.append((metric, media, scores))
        return tasks

    def _score(self, tasks, devices):
        available = Queue()
        for device in devices:
            available.put(device)

        def score(task):
            metric, media, scores = task
            device = available.get()
            try:
                python = self.config['python'].get(metric, self.config['python']['vbench'])
                self._run('score', ['--metric', metric, '--input', media, '--output', scores,
                          '--config', self.config_path, '--device', device] +
                          (['--smoke'] if self.smoke_indices else []), scores / f'{metric}.log', python)
            finally:
                available.put(device)

        with ThreadPoolExecutor(max_workers=len(devices)) as pool:
            list(pool.map(score, tasks))

    def _summarize(self, output, model):
        from .common import write_json

        self._run('summarize', ['--video-scores', output / 'vbench/scores', '--audio-scores',
                  output / 'videogen_eval/scores', '--output', output / 'details.json'] + (['--smoke'] if self.smoke_indices else []), output / 'summarize.log')
        report = read_json(output / 'details.json')
        if self.smoke_indices:
            return report
        row = summary_row(report, model)
        write_json(output / 'summary.json', row)
        with (output / 'metrics_summary.csv').open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(row))
            writer.writeheader()
            writer.writerow(row)
        return row
