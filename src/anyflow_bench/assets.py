"""Checkpoint layout shared by download tooling and the evaluator."""
from pathlib import Path


def model_paths(cache_dir):
    root = Path(cache_dir).absolute()
    audio = root / 'vabench'
    return {key: str(path) for key, path in {
        'vbench_cache': root / 'vbench', 'audio_cache': audio,
        'audiobox': audio / 'audiobox/checkpoint.pt',
        'imagebind': audio / 'imagebind/imagebind_huge.pth',
        'synchformer': audio / 'synchformer/checkpoints/24-01-04T16-39-21.pt',
        'synchformer_config': audio / 'synchformer/configs/cfg-24-01-04T16-39-21.yaml',
        'hf_home': audio / 'huggingface', 'torch_home': audio / 'torch',
    }.items()}
