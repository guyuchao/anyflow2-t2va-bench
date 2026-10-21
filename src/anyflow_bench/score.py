"""Run one extracted metric on a fully validated dataset, in its own process."""
import argparse
import functools
import importlib
import os
from pathlib import Path
import random
import sys

from .common import (ROOT, QUALITY, SEMANTIC, AUDIO_METRICS, finite, load_config, mean,
                    read_json, sha256, verify_input, write_json)


def vbench_modules(cache):
    cache = Path(cache)
    def p(name):
        path = cache / name
        if not path.exists():
            raise FileNotFoundError(path)
        return str(path)
    return {
        'subject_consistency': lambda: dict(repo_or_dir=p('dino_model/facebookresearch_dino_main'),
            path=p('dino_model/dino_vitbase16_pretrain.pth'), model='dino_vitb16', source='local', read_frame=False),
        'background_consistency': lambda: [p('clip_model/ViT-B-32.pt'), False],
        'motion_smoothness': lambda: dict(config=str(ROOT / 'vendor/vbench/third_party/amt/cfgs/AMT-S.yaml'), ckpt=p('amt_model/amt-s.pth')),
        'temporal_flickering': lambda: [],
        'dynamic_degree': lambda: dict(model=p('raft_model/models/raft-things.pth')),
        'aesthetic_quality': lambda: [p('clip_model/ViT-L-14.pt'), str(Path(p('aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth')).parent)],
        'imaging_quality': lambda: dict(model_path=p('pyiqa_model/musiq_spaq_ckpt-358bb6af.pth')),
        **{k: lambda: dict(model_weight=p('grit_model/grit_b_densecap_objectdet.pth')) for k in ['object_class', 'multiple_objects', 'color', 'spatial_relationship']},
        'human_action': lambda: [p('umt_model/l16_ptk710_ftk710_ftk400_f16_res224.pth')],
        'scene': lambda: dict(pretrained=p('caption_model/tag2text_swin_14m.pth'), image_size=384, vit='swin_b'),
        'appearance_style': lambda: dict(name=p('clip_model/ViT-B-32.pt')),
        **{k: lambda: dict(pretrain=p('ViCLIP/ViClip-InternVid-10M-FLT.pth')) for k in ['temporal_style', 'overall_consistency']},
    }


def setup(config):
    paths = config['paths']
    os.environ.update(VBENCH_CACHE_DIR=paths['vbench_cache'], VABENCH_CACHE_DIR=paths['audio_cache'],
                      HF_HOME=paths['hf_home'], TORCH_HOME=paths['torch_home'],
                      HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
    sys.path.insert(0, str(ROOT / 'vendor'))
    import numpy as np
    import torch
    import torchaudio
    import torchvision.transforms.functional as functional
    import soundfile as sf
    sys.modules.setdefault('torchvision.transforms.functional_tensor', functional)
    # Preserve decoded WAV samples without relying on unavailable ARM TorchCodec binaries.
    original_load = torchaudio.load
    def load_audio(path, *args, **kwargs):
        if str(path).endswith('.wav') and not args and not kwargs:
            data, sr = sf.read(path, dtype='float32', always_2d=True)
            return torch.from_numpy(data.T.copy()), sr
        return original_load(path, *args, **kwargs)
    torchaudio.load = load_audio
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    if config.get('deterministic', False):
        os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.use_deterministic_algorithms(True)


def metric_module(metric):
    if metric in QUALITY + SEMANTIC:
        return importlib.import_module('vbench.' + metric)
    names = {'audiobox': 'vabench.first_audiobox', 'desync': 'vabench.second_desync',
             'imagebind': 'vabench.second_imagebind', 'javis': 'javis_score.javisbench_av_score'}
    return importlib.import_module(names[metric])


def run_vbench(args, config, payload, module):
    import torch
    info_path = args.input.parent / 'vbench_full_info.json'
    if sha256(info_path) != payload['vbench_info_sha256']:
        raise ValueError('VBench evaluation metadata changed')
    info = read_json(info_path)
    expected = [p for r in info if args.metric in r['dimension'] for p in r['video_list']]
    submodules = vbench_modules(config['paths']['vbench_cache'])[args.metric]()
    fn = getattr(module, 'compute_' + args.metric)
    aggregate, details = fn(str(info_path), torch.device(args.device), submodules)
    actual = [r['video_path'] for r in details]
    if len(actual) != len(expected) or set(actual) != set(expected):
        raise ValueError('Incomplete VBench dimension coverage')
    for row in details:
        if args.metric == 'color' and row['video_results'] is None:
            assert row['excluded_reason'] == 'no_colored_target_detection'
        else:
            finite(row['video_results'])
    sample_ids = {p: r['sample_index'] for r in info for p in r['video_list']}
    details.sort(key=lambda row: sample_ids[row['video_path']])
    repeats = payload.get('samples_per_prompt', 1)
    for row in details:
        row['sample_index'] = sample_ids[row['video_path']]
        row['prompt_index'] = row['sample_index'] // repeats
        row['seed'] = row['sample_index']
    scored_count = sum(r['video_results'] is not None for r in details)
    return {'count': len(details), 'scored_count': scored_count, 'excluded_count': len(details) - scored_count,
            'scores': {'raw': finite(aggregate)}, 'per_sample': details}


def run_audio(args, config, payload, module):
    import torch
    paths, device = config['paths'], torch.device(args.device)
    metric = args.metric
    if metric == 'audiobox':
        predictor = module._get_audiobox_predictor({'first_audiobox_model_path': paths['audiobox']})
        predictor.device = device
        predictor.model.to(device)
    elif metric == 'desync':
        model, cfg = module._load_synchformer_model(paths['synchformer_config'], paths['synchformer'], device)
    elif metric == 'imagebind':
        model = module._get_imagebind_model(device, {'second_imagebind_model_name': paths['imagebind']})
    elif metric == 'javis':
        module._load_imagebind_model = functools.lru_cache(maxsize=1)(module._load_imagebind_model)
    results = []
    for row in payload['records']:
        video, audio = row['video_path'], row['audio_path']
        if metric == 'audiobox':
            native, _ = module._process_audiobox_audio(audio, predictor)
            values = {axis: native['aesthetic_' + axis.lower()] for axis in ['PQ', 'CE', 'CU', 'PC']}
            values['audio_aesthetics'] = native['video_results']
        elif metric == 'desync':
            values = {'desync_seconds': round(module._evaluate_desync_direct(video, audio, model, cfg, device), 5)}
        elif metric == 'imagebind':
            _, at, av = module._calc_imagebind_scores_for_single(video, audio, row['prompt_vision'], row['prompt_audio'], device, model)
            values = {'imagebind_AV': round(av, 5), 'imagebind_AT': round(at, 5)}
        elif metric == 'javis':
            native = module.evaluate_av_score([video], [audio], imagebind_checkpoint=paths['imagebind'],
                device=device, window_size_s=2., window_overlap_s=1.5, topk_min=.4)
            values = {'javis_score': native['javis_score']}
        values = {k: finite(v) for k, v in values.items()}
        results.append({'sample_index': row['sample_index'], **values})
        print(f'{metric}: {len(results)}/{len(payload["records"])}', flush=True)
        write_json(args.output / (metric + '.partial.json'), results)
    scores = {key: mean([r[key] for r in results]) for key in values}
    return {'count': len(results), 'scores': scores, 'per_sample': results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--metric', required=True, choices=QUALITY + SEMANTIC + AUDIO_METRICS)
    parser.add_argument('--input', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--device', default='cuda:0')
    parser.add_argument('--check-imports', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='Accept explicitly marked smoke inputs, never full benchmark reports')
    args = parser.parse_args()
    config = load_config(args.config)
    setup(config)
    module = metric_module(args.metric)
    if args.check_imports:
        if args.metric == 'desync' and not module._lazy_import_synchformer():
            raise ImportError('Synchformer dependencies unavailable')
        print(f'Import OK: {args.metric}')
        return
    if not args.input or not args.output:
        parser.error('--input and --output are required for scoring')
    args.input = args.input.resolve()
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    destination = args.output / (args.metric + '.json')
    if destination.exists():
        raise FileExistsError(f'Result already exists: {destination}; use a fresh output directory')
    payload = verify_input(args.input, args.metric, allow_smoke=args.smoke)
    if args.metric not in QUALITY + SEMANTIC:
        assets = {'audiobox': ['audiobox'], 'desync': ['synchformer', 'synchformer_config'],
                  'imagebind': ['imagebind'], 'javis': ['imagebind']}[args.metric]
        for key in assets:
            if not Path(config['paths'][key]).is_file():
                raise FileNotFoundError(config['paths'][key])
    result = (run_vbench if args.metric in QUALITY + SEMANTIC else run_audio)(args, config, payload, module)
    result.update(samples_per_prompt=payload.get('samples_per_prompt', 1), metric=args.metric, dataset=payload['dataset'], input_sha256=sha256(args.input),
                  config_sha256=sha256(args.config), status='complete', mode=payload.get('mode', 'full'),
                  sample_indices=[r['sample_index'] for r in payload['records']])
    write_json(destination, result)
    print(result['scores'])


if __name__ == '__main__':
    main()
