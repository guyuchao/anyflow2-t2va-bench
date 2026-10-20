# AnyFlow T2VA Bench

Evaluate generated audiovisual clips with VBench quality/semantic, Audiobox Aesthetics, ImageBind AV/AT, DeSync, and Javis.

## Install and download metric weights

Run the complete block below from your project root (for example, FAR), in an existing H3/PyTorch environment. No manual clone or local benchmark checkout is required. Install hardware-compatible `torch`, `torchvision`, and `torchaudio` first; the system must provide `git`, `curl`, `ffmpeg`, `ffprobe`, and a compiler for Detectron2. CUDA extension builds require a matching CUDA toolkit.

```bash
set -e

# Install the benchmark directly from GitHub.
python -m pip install --no-deps --upgrade "git+https://github.com/Orannue/Anyflow_T2VA_Bench.git"

# Install build tools and all metric dependencies from the remote requirements file.
python -m pip install "setuptools<81" wheel ninja
python -m pip install --no-build-isolation -r https://raw.githubusercontent.com/Orannue/Anyflow_T2VA_Bench/main/requirements.txt

# Fetch the download script from GitHub and download weights into the project.
mkdir -p .cache/anyflow-bench
curl --fail --location --retry 3 \
  https://raw.githubusercontent.com/Orannue/Anyflow_T2VA_Bench/main/src/anyflow_bench/download.py \
  --output .cache/anyflow-bench/download.py
python .cache/anyflow-bench/download.py --cache-dir experiments/pretrained_models
```

The requirements target Transformers 5.14.1, matching the H3 environment. All Python metric dependencies are listed in [requirements.txt](requirements.txt), including OpenAI CLIP and a pinned Detectron2 source revision. Detectron2 is compiled against the installed Torch.

The remote-script command above is equivalent to `python -m anyflow_bench.download --cache-dir experiments/pretrained_models` after installation. The module command also downloads weights from remote sources; it does not require a local repository checkout.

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
    width=832,
    height=480,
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
