import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from anyflow_bench import AnyFlowBench, generation_samples
from anyflow_bench import prepare
from anyflow_bench.common import read_json, verify_input, write_json
from anyflow_bench.summarize import load_group


class FiveSeedTests(unittest.TestCase):
    def test_mapping_and_legacy_unchanged(self):
        old = generation_samples()
        rows = generation_samples(5)
        self.assertEqual(len(rows), 5117)
        self.assertEqual(rows[4730:], old[946:])
        self.assertEqual(len({r['video_path'] for r in rows}), 5117)
        for i in range(946):
            for j in range(5):
                r = rows[i * 5 + j]
                self.assertEqual((r['prompt_index'], r['seed'], r['sample_index']), (i, i * 5 + j, i * 5 + j))
                self.assertEqual(r['prompt'], old[i]['prompt'])
                self.assertEqual(r['dimension'], old[i]['dimension'])

    def test_preparation_labels_coverage_and_missing_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp); videos = root / 'videos'; videos.mkdir()
            selected = [0, 157]
            for i in selected:
                for j in range(5):
                    (videos / f'{i * 5 + j}.mp4').write_bytes(b'fixture')
            config = root / 'runtime.json'
            write_json(config, {'paths': {'ffprobe': '/bin/true'}, 'python': {}, 'vbench_samples_per_prompt': 5})
            media = {'format': {'duration': str(124 / 24)}, 'streams': [{'codec_type': 'video', 'width': 832, 'height': 480, 'nb_read_frames': '124', 'avg_frame_rate': '24/1'},
                                 {'codec_type': 'audio', 'duration': str(124 / 24)}]}
            args = ['prepare', '--dataset', 'vbench', '--videos', str(videos), '--out', str(root / 'out'), '--config', str(config), '--smoke-indices', '0,157']
            with patch('sys.argv', args), patch.object(prepare.subprocess, 'check_output', return_value=json.dumps(media)):
                prepare.main()
            payload = verify_input(root / 'out/media.json', 'human_action', allow_smoke=True)
            self.assertEqual(payload['sample_indices'], list(range(5)) + list(range(785, 790)))
            infos = read_json(root / 'out/vbench_full_info.json')
            self.assertEqual(len(infos), 10)
            self.assertEqual(len({x['video_list'][0] for x in infos}), 10)
            for x in infos[5:]:
                self.assertEqual(x['prompt_en'], 'A person is riding a bike')
                self.assertEqual(Path(x['video_list'][0]).parent.name, str(x['sample_index']))
                self.assertEqual(Path(x['video_list'][0]).resolve(), videos / f"{x['sample_index']}.mp4")
            score = {'metric': 'human_action', 'dataset': 'vbench', 'status': 'complete', 'mode': 'smoke',
                     'samples_per_prompt': 5, 'sample_indices': payload['sample_indices'], 'input_sha256': 'x', 'config_sha256': 'y',
                     'count': 5, 'scores': {'raw': .8}, 'per_sample': [dict(sample_index=i, prompt_index=157, seed=i, video_results=(i != 785)) for i in range(785, 790)]}
            write_json(root / 'human_action.json', score)
            self.assertEqual(load_group(root, ['human_action'], 'vbench', smoke=True)['human_action']['scores']['raw'], .8)
            score['per_sample'][-1]['sample_index'] = 785
            write_json(root / 'human_action.json', score)
            with self.assertRaises(AssertionError): load_group(root, ['human_action'], 'vbench', smoke=True)
            payload['records'].pop()
            write_json(root / 'out/media.json', payload)
            with self.assertRaises(ValueError): verify_input(root / 'out/media.json', 'human_action', allow_smoke=True)
            payload['sample_indices'].pop()
            write_json(root / 'out/media.json', payload)
            with self.assertRaises(ValueError): verify_input(root / 'out/media.json', 'human_action', allow_smoke=True)

    def test_deterministic_worker_environment(self):
        bench = AnyFlowBench(vbench_samples_per_prompt=5, deterministic=True)
        self.assertEqual(bench._env()['PYTHONHASHSEED'], '42')
        self.assertEqual(bench._env()['CUBLAS_WORKSPACE_CONFIG'], ':4096:8')
        self.assertEqual(bench.config['vbench_samples_per_prompt'], 5)
        for value in [0, -1, 1.5, True]:
            with self.assertRaises(ValueError): AnyFlowBench(vbench_samples_per_prompt=value)


if __name__ == '__main__':
    unittest.main()
