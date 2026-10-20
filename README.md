# AnyFlow T2VA Bench

Evaluate generated audiovisual clips with VBench quality/semantic, Audiobox Aesthetics, ImageBind AV/AT, DeSync, and Javis.

## Installation

Install directly into an existing PyTorch/CUDA environment. No manual clone is required:

```bash
python -m pip install --no-deps --upgrade "git+https://github.com/Orannue/Anyflow_T2VA_Bench.git"
python -m pip install huggingface_hub
```

The system must provide `git`, `curl`, `ffmpeg`, and `ffprobe`. Installing the package does not install GPU metric dependencies or download model weights.

### Metric dependencies

The requirements target Transformers 5.14.1, matching the H3 environment. First install `torch`, `torchvision`, and `torchaudio` builds matching your hardware and CUDA version. Then install the requirements directly from this repository:

```bash
python -m pip install "setuptools<81" wheel
python -m pip install --no-build-isolation -r https://raw.githubusercontent.com/Orannue/Anyflow_T2VA_Bench/main/requirements.txt
```

All Python metric dependencies are in [requirements.txt](requirements.txt), including OpenAI CLIP, Transformers 5.14.1, and a pinned Detectron2 source revision. Detectron2 is compiled against the installed Torch, so install platform-matched Torch/torchvision/torchaudio first. Building CUDA extensions also requires a matching CUDA toolkit and compiler.

## Download metric weights

Run this command from your project root, such as the FAR repository:

```bash
python -m anyflow_bench.download --cache-dir experiments/pretrained_models
```

The [download script](src/anyflow_bench/download.py) uses public upstream sources and skips existing files. Each checkpoint remains subject to its upstream license.

```text
experiments/pretrained_models/
├── vbench/                 # DINO, CLIP, AMT, RAFT, MUSIQ, GRiT, UMT, Tag2Text, ViCLIP, etc.
└── vabench/
    ├── audiobox/checkpoint.pt
    ├── imagebind/imagebind_huge.pth
    ├── synchformer/
    │   ├── checkpoints/24-01-04T16-39-21.pt
    │   └── configs/cfg-24-01-04T16-39-21.yaml
    └── huggingface/hub/    # BERT cache used by GRiT and Tag2Text
```

Javis reuses ImageBind and requires no separate checkpoint. This command downloads evaluation assets only, not MiniMax-H3 or generation LoRAs.

## Generate benchmark samples

```python
from anyflow_bench import generation_samples

for sample in generation_samples():
    prompt = sample['prompt']
    seed = sample['seed']
    video_path = sample['video_path']
    # Run your generation model and save an MP4 with audio at video_path.
```

The benchmark contains 946 VBench prompts and 387 PDMD VideoGen-Eval prompts. Seeds start at zero independently for each dataset. Generation uses the full H3 prompt; VBench semantic evaluation uses the original VBench text and labels.

Save clips in this layout:

```text
samples/
├── vbench/0.mp4 ... 945.mp4
└── videogen_eval/0.mp4 ... 386.mp4
```

Inputs must contain audio and have 124 frames at 24 FPS. Resolution is specified when constructing the evaluator. Use separate sample and evaluation directories for each inference step count.

## Run evaluation

```python
from anyflow_bench import AnyFlowBench

bench = AnyFlowBench(
    cache_dir='experiments/pretrained_models',
    devices=['cuda:0', 'cuda:1', 'cuda:2', 'cuda:3'],
    width=1280,
    height=704,
)
result = bench.evaluate(
    samples_dir='results/step4/samples',
    output_dir='results/step4/evaluation',
    model='my_model_step4',
)
print(result)
```

Set `width` and `height` to match your generation config. Metric workers use the current Python interpreter by default. No manually written runtime JSON is required; the library records the runtime configuration internally.

Outputs include:

- `metrics_summary.csv`: one summary row.
- `summary.json`: the same summary in JSON format.
- `details.json`: detailed aggregate scores.
- `vbench/scores/` and `videogen_eval/scores/`: per-metric and per-sample results.

Summary columns are `model`, `total_video_quality`, `quality`, `semantic`, `audio_aesthetics`, `imagebind_AV`, `desync_seconds`, `javis_score`, and `imagebind_AT`.

Total Video Quality = 0.8 × Quality + 0.2 × Semantic. Audiobox Aesthetics = (PQ + CE + CU − PC) / 4. Lower DeSync is better; higher values are better for the other summary metrics.

Rerunning identical inputs can reuse valid cached scores. Use a new output directory when changing the model, resolution, videos, evaluator code, or configuration.

The bundled Tag2Text and Synchformer code adapts removed Transformers interfaces. Tag2Text retains its original beam-search ranking and cache behavior so upgrading Transformers does not redefine the scene metric.
