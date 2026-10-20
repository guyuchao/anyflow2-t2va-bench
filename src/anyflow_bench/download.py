"""Download metric checkpoints into the layout used by AnyFlowBench."""
import argparse
from pathlib import Path
import shutil
import subprocess
import zipfile

VBENCH_HF = 'https://huggingface.co/OpenGVLab/VBench_Used_Models/resolve/83290ee59b4e2c0a4d198857edbc79dd186b8d44'
SYNC = 'https://a3s.fi/swift/v1/AUTH_a235c0f452d648828f745589cde1219a/sync/sync_models/24-01-04T16-39-21'
FILES = {
    'vbench/clip_model/ViT-B-32.pt': 'https://openaipublic.azureedge.net/clip/models/40d365715913c9da98579312b702a82c18be219cc2a73407c4526f58eba950af/ViT-B-32.pt',
    'vbench/clip_model/ViT-L-14.pt': 'https://openaipublic.azureedge.net/clip/models/b8cca3fd41ae0c99ba7e8951adf17d267cdb84cd88be6f7c2e0eca1737a03836/ViT-L-14.pt',
    'vbench/dino_model/dino_vitbase16_pretrain.pth': 'https://dl.fbaipublicfiles.com/dino/dino_vitbase16_pretrain/dino_vitbase16_pretrain.pth',
    'vbench/amt_model/amt-s.pth': 'https://huggingface.co/lalala125/AMT/resolve/main/amt-s.pth',
    'vbench/aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth': 'https://raw.githubusercontent.com/LAION-AI/aesthetic-predictor/main/sa_0_4_vit_l_14_linear.pth',
    'vbench/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth': 'https://github.com/chaofengc/IQA-PyTorch/releases/download/v0.1-weights/musiq_spaq_ckpt-358bb6af.pth',
    'vbench/grit_model/grit_b_densecap_objectdet.pth': VBENCH_HF + '/grit_b_densecap_objectdet.pth',
    'vbench/umt_model/l16_ptk710_ftk710_ftk400_f16_res224.pth': VBENCH_HF + '/l16_ptk710_ftk710_ftk400_f16_res224.pth',
    'vbench/ViCLIP/ViClip-InternVid-10M-FLT.pth': VBENCH_HF + '/ViClip-InternVid-10M-FLT.pth',
    'vbench/caption_model/tag2text_swin_14m.pth': 'https://huggingface.co/spaces/xinyu1205/recognize-anything/resolve/main/tag2text_swin_14m.pth',
    'vabench/audiobox/checkpoint.pt': 'https://huggingface.co/facebook/audiobox-aesthetics/resolve/9b1dd8e5df9af7216e836a98974fe3b82c56ded6/checkpoint.pt',
    'vabench/imagebind/imagebind_huge.pth': 'https://dl.fbaipublicfiles.com/imagebind/imagebind_huge.pth',
    'vabench/synchformer/checkpoints/24-01-04T16-39-21.pt': SYNC + '/24-01-04T16-39-21.pt',
    'vabench/synchformer/configs/cfg-24-01-04T16-39-21.yaml': SYNC + '/cfg-24-01-04T16-39-21.yaml',
}


def fetch(url, path):
    if path.is_file():
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + '.partial')
    subprocess.run(['curl', '--fail', '--location', '--retry', '3', '--output', str(partial), url], check=True)
    partial.replace(path)


BERT_REVISION = '86b5e0934494bd15c9632b12f734a8a67f723594'
BERT_FILES = ('config.json', 'tokenizer.json', 'tokenizer_config.json', 'vocab.txt')


def download_bert(cache_dir):
    storage = cache_dir / 'models--bert-base-uncased'
    ref = storage / 'refs/main'
    revision = ref.read_text().strip() if ref.is_file() else BERT_REVISION
    snapshot = storage / 'snapshots' / revision
    if all((snapshot / name).is_file() for name in BERT_FILES) and any(
        (snapshot / name).is_file() for name in ('model.safetensors', 'pytorch_model.bin')
    ):
        print('BERT cache complete; skipping download', flush=True)
        return
    snapshot = storage / 'snapshots' / BERT_REVISION
    for name in (*BERT_FILES, 'model.safetensors'):
        fetch(f'https://huggingface.co/google-bert/bert-base-uncased/resolve/{BERT_REVISION}/{name}', snapshot / name)
    ref.parent.mkdir(parents=True, exist_ok=True)
    ref.write_text(BERT_REVISION)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache-dir', type=Path, default=Path('experiments/pretrained_models'))
    args = parser.parse_args()
    root = args.cache_dir.absolute()
    for name, url in FILES.items():
        print(name, flush=True)
        fetch(url, root / name)
    raft = root / 'vbench/raft_model/models/raft-things.pth'
    if not raft.exists():
        archive = root / 'vbench/raft_model/models.zip'
        fetch('https://dl.dropboxusercontent.com/s/4j4z58wuv8o0mfz/models.zip', archive)
        raft.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as bundle, bundle.open('models/raft-things.pth') as src, raft.open('wb') as dst:
            shutil.copyfileobj(src, dst)
        archive.unlink()
    dino = root / 'vbench/dino_model/facebookresearch_dino_main'
    if not dino.exists():
        subprocess.run(['git', 'clone', '--depth', '1', 'https://github.com/facebookresearch/dino.git', str(dino)], check=True)
    download_bert(root / 'vabench/huggingface/hub')
    print(f'Metric assets downloaded to {root}')


if __name__ == '__main__':
    main()
