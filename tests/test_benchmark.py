"""CPU regression tests; scorer fixtures do not represent model quality results."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

from anyflow_bench import AnyFlowBench, generation_samples, summary_row
from anyflow_bench.common import (ROOT, COUNTS, QUALITY, SEMANTIC, AUDIO_METRICS, PROMPTS,
                                 read_json, sha256, video_totals, write_json)
from anyflow_bench.prepare import check_video


class BenchmarkTests(unittest.TestCase):
    def test_frozen_sets_and_independent_seeds(self):
        rows = generation_samples()
        self.assertEqual(len(rows), 1333)
        self.assertEqual([rows[i]['seed'] for i in (0, 945, 946, 1332)], [0, 945, 0, 386])
        self.assertEqual(rows[946]['video_path'], 'videogen_eval/0.mp4')
        self.assertEqual(len({r['video_path'] for r in rows}), 1333)
        self.assertEqual(rows[495]['prompt'], rows[748]['prompt'])

    def test_v2_preserves_original_constraints_in_repaired_visuals(self):
        report = read_json(ROOT / 'metadata/prompt_corrections_v2.json')
        rows = generation_samples()[:946]
        self.assertEqual(len(report['corrected_ids']), 81)
        self.assertEqual(sha256(ROOT / 'prompts/eval_caption_vbench_h3.json'), report['v2_sha256'])
        for row in rows:
            self.assertTrue(row['prompt'].startswith('integrated_multimodal_description: [Shot 1] ' + row['h3_visual_prompt']))
            if row['sample_index'] in report['corrected_ids']:
                self.assertTrue(row['h3_visual_prompt'].startswith(row['original_prompt']))

    def test_wheel_contains_runtime_assets(self):
        for path in ['vendor/vbench/third_party/amt/cfgs/AMT-S.yaml',
                     'vendor/third_party/Synchformer/model/sync_model.py',
                     'vendor/imagebind/bpe/bpe_simple_vocab_16e6.txt.gz',
                     'prompts/LICENSE-VideoGen-Eval.txt', 'vendor/vbench/LICENSE']:
            self.assertTrue((ROOT / path).is_file(), path)
        self.assertNotIn('passt_is', AUDIO_METRICS)

    def test_audio_track_and_geometry_required(self):
        video = {'codec_type': 'video', 'width': 832, 'height': 480,
                 'nb_read_frames': '124', 'avg_frame_rate': '24/1'}
        info = {'streams': [video, {'codec_type': 'audio', 'duration': '5.167'}], 'format': {'duration': '5.167'}}
        check_video(info, True)
        info['streams'][0]['width'] = 480
        with self.assertRaises(ValueError):
            check_video(info, True)
        video['width'] = 832
        info['streams'].pop()
        with self.assertRaises(StopIteration):
            check_video(info, True)

    def test_default_cache_layout_without_runtime_file(self):
        with tempfile.TemporaryDirectory() as folder:
            bench = AnyFlowBench(cache_dir=folder, width=1280, height=704)
            self.assertIsNone(bench.config_path)
            self.assertEqual(bench.config['paths']['audiobox'], str(Path(folder) / 'vabench/audiobox/checkpoint.pt'))
            self.assertEqual(bench.config['video'], {'width': 1280, 'height': 704})
            self.assertEqual(bench.config['python'], {'vbench': sys.executable})
            self.assertEqual(list(Path(folder).iterdir()), [])

    def test_configured_resolution(self):
        info = {'streams': [
            {'codec_type': 'video', 'width': 1280, 'height': 704,
             'nb_read_frames': '124', 'avg_frame_rate': '24/1'},
            {'codec_type': 'audio', 'duration': '5.167'}], 'format': {'duration': '5.167'}}
        check_video(info, True, width=1280, height=704)
        with self.assertRaises(ValueError):
            check_video(info, True, width=832, height=480)
        with self.assertRaises(ValueError):
            check_video(info, True, width=704, height=1280)

    def test_video_formula_and_eight_column_summary(self):
        totals = video_totals({k: 1.0 for k in QUALITY + SEMANTIC})
        self.assertAlmostEqual(totals['total_video_quality'], 1.)
        report = {'benchmark_complete': True, 'evaluation_mode': 'full', 'video': totals,
                  'audio': dict(audio_aesthetics=3., imagebind_AV=.2, desync_seconds=.7,
                                javis_score=.18, imagebind_TV=.1, imagebind_AT=.13, PQ=6.)}
        row = summary_row(report, 'test')
        self.assertEqual(list(row), ['model', 'total_video_quality', 'quality', 'semantic',
                                    'audio_aesthetics', 'imagebind_AV', 'desync_seconds',
                                    'javis_score', 'imagebind_AT'])
        self.assertEqual(row['total_video_quality'], 100.)
        report['benchmark_complete'] = False
        with self.assertRaises(ValueError):
            summary_row(report, 'test')

    def test_workers_isolate_cuda_and_distributed_environment(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / 'runtime.json', {'paths': {'ffmpeg': '/bin/ffmpeg'}, 'python': {}})
            bench = AnyFlowBench(root / 'runtime.json')
            with patch.dict(os.environ, {'RANK': '2', 'WORLD_SIZE': '4', 'CUDA_VISIBLE_DEVICES': 'GPU-a,GPU-b'}), \
                    patch('subprocess.run', return_value=types.SimpleNamespace(returncode=0)) as run:
                bench._run('score', ['--device', 'cuda:1'], root / 'log')
                env = run.call_args.kwargs['env']
                self.assertNotIn('RANK', env)
                self.assertNotIn('WORLD_SIZE', env)
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], 'GPU-b')
                self.assertEqual(run.call_args.args[0][-1], 'cuda:0')

    def test_full_orchestration_resume_and_stale_rejection(self):
        # Real input/result validators and summary subprocess; replace only media
        # decoding and neural inference with deterministic full-coverage fixtures.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            write_json(root / 'runtime.json', {'paths': {'ffmpeg': '/bin/ffmpeg'},
                                               'python': {'vbench': sys.executable}})
            bench = AnyFlowBench(root / 'runtime.json', ['cpu'])
            real_run = bench._run
            executed = []

            def fixture_run(self, module, args, log, python=None):
                if module == 'summarize':
                    return real_run(module, args, log, python)
                options = dict(zip(args[::2], args[1::2]))
                if module == 'prepare':
                    dataset = options['--dataset']
                    folder = Path(options['--out'])
                    rows = []
                    for i in range(COUNTS[dataset]):
                        video = Path(options['--videos']) / f'{i}.mp4'
                        video.parent.mkdir(parents=True, exist_ok=True)
                        video.write_bytes(b'fixture media')
                        row = {'sample_index': i, 'video_path': str(video), 'video_sha256': sha256(video)}
                        if dataset == 'videogen_eval':
                            row.update(audio_path=str(video), audio_sha256=sha256(video))
                        rows.append(row)
                    payload = {'dataset': dataset, 'records': rows, 'mode': 'full',
                               'sample_indices': list(range(COUNTS[dataset])),
                               'prompt_sha256': sha256(ROOT / 'prompts' / PROMPTS[dataset])}
                    if dataset == 'vbench':
                        write_json(folder / 'vbench_full_info.json', [])
                        payload['vbench_info_sha256'] = sha256(folder / 'vbench_full_info.json')
                    write_json(folder / 'media.json', payload)
                else:
                    metric = options['--metric']
                    executed.append(metric)
                    media = Path(options['--input'])
                    dataset = read_json(media)['dataset']
                    if dataset == 'vbench':
                        samples = [{'video_path': r['video_path'], 'video_results': .75}
                                   for r in generation_samples()[:946] if metric in r['dimension']]
                        scores = {'raw': .75}
                    else:
                        scores = {'audiobox': {'PQ': 6., 'CE': 4., 'CU': 6., 'PC': 3., 'audio_aesthetics': 3.25},
                                  'imagebind': {'imagebind_AV': .2, 'imagebind_TV': .1, 'imagebind_AT': .15},
                                  'desync': {'desync_seconds': .7}, 'javis': {'javis_score': .18}}[metric]
                        samples = [{'sample_index': i, **scores} for i in range(387)]
                    write_json(Path(options['--output']) / f'{metric}.json', {
                        'metric': metric, 'dataset': dataset, 'status': 'complete', 'mode': 'full',
                        'input_sha256': sha256(media), 'config_sha256': sha256(self.config_path),
                        'count': len(samples), 'per_sample': samples, 'scores': scores,
                        'sample_indices': list(range(COUNTS[dataset]))})

            bench._run = types.MethodType(fixture_run, bench)
            first = bench.evaluate(root / 'samples', root / 'output', 'fixture-model')
            self.assertEqual(len(executed), 20)
            self.assertEqual(first['audio_aesthetics'], 3.25)
            self.assertFalse((root / 'output/evaluator_sources.json').exists())
            write_json(root / 'output/evaluator_sources.json', {'old.py': 'outdated hash'})
            self.assertEqual(bench.evaluate(root / 'samples', root / 'output', 'fixture-model'), first)
            self.assertEqual(len(executed), 20, 'Resume must not rerun completed scorers')
            changed = root / 'samples/videogen_eval/0.mp4'
            changed.write_bytes(b'changed')
            with self.assertRaisesRegex(ValueError, 'Media changed'):
                bench.evaluate(root / 'samples', root / 'output')
            changed.write_bytes(b'fixture media')
            write_json(root / 'runtime.json', {'paths': {'ffmpeg': '/different/ffmpeg'}, 'python': {'vbench': sys.executable}})
            with self.assertRaisesRegex(ValueError, 'Stale cached score'):
                bench.evaluate(root / 'samples', root / 'output')


if __name__ == '__main__':
    unittest.main()
