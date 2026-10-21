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

### Multiple nodes

Run the same Python evaluation script on every GPU process with `torchrun`. For example, inside a four-node Slurm allocation with four GPUs per node:

```bash
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n 1)
export MASTER_PORT=29500
srun --nodes=4 --ntasks=4 --ntasks-per-node=1 \
  torchrun --nnodes=4 --nproc-per-node=4 \
  --rdzv-id="$SLURM_JOB_ID" --rdzv-backend=c10d \
  --rdzv-endpoint="$MASTER_ADDR:$MASTER_PORT" evaluate.py
```

`evaluate.py` can use the Python example above. Every rank must call `evaluate()` for the same inputs and steps. All nodes need the same package version, environment, and access to shared sample, output, and checkpoint paths. In distributed mode, each process uses its `LOCAL_RANK` GPU; the `devices` list applies to ordinary single-process evaluation.

Rank 0 prepares inputs once. Pending metric tasks are partitioned across ranks without splitting or changing metric algorithms. After every task completes, rank 0 writes the summary and broadcasts the result to all ranks. Only rank 0 should write any additional application-level result files. Valid cached metric results are skipped on resume. Preparation, scoring, and summary errors are reported to all ranks.

For a diagnostic subset, pass `smoke_indices={'vbench': [...], 'videogen_eval': [...]}` to `evaluate()`. Use original dataset-local IDs and include coverage for every video metric. The returned report is marked `evaluation_mode: smoke` and `benchmark_complete: false`; it is not a full benchmark summary.

There are 20 metric tasks; tasks have different runtimes, so scaling is limited by the slowest assigned task. Coordination uses Gloo and does not reserve GPU memory for NCCL. The communication group is reused across successive `evaluate()` calls and closed at process exit. The original single-process API remains supported.

Outputs include:

- `metrics_summary.csv`: one summary row.
- `summary.json`: the same summary in JSON format.
- `details.json`: detailed aggregate scores.
- `vbench/scores/` and `videogen_eval/scores/`: per-metric and per-sample results.

Summary columns are `model`, `total_video_quality`, `quality`, `semantic`, `audio_aesthetics`, `imagebind_AV`, `desync_seconds`, `javis_score`, and `imagebind_AT`.

Total Video Quality = 0.8 × Quality + 0.2 × Semantic. Audiobox Aesthetics = (PQ + CE + CU − PC) / 4. Lower DeSync is better; higher values are better for the other summary metrics.

Rerunning identical inputs can reuse valid cached scores. Use a new output directory when changing the model, resolution, videos, evaluator code, or configuration.

The bundled Tag2Text and Synchformer code adapts removed Transformers interfaces. Tag2Text retains its original beam-search ranking and cache behavior so upgrading Transformers does not redefine the scene metric.

## MiniMax-H3 base: 704p, 20-clip evaluation

MiniMax-H3 base without LoRA, **4 inference steps (NFE), 1280 × 704 pixels, 124 frames at 24 FPS**. Evaluated with `anyflow-bench` 0.2.7 on 11 VBench clips and 9 PDMD VideoGen-Eval clips, using corrected H3-style generation prompts, original VBench semantic references, and dataset-local sample IDs as seeds. These are diagnostic subset results, not a full-benchmark aggregate.

| Model | Steps | Clips | Total Video Quality ↑ | Quality ↑ | Semantic ↑ | Audiobox Aesthetics ↑ | ImageBind AV ↑ | DeSync (s) ↓ | Javis ↑ | ImageBind AT ↑ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| MiniMax-H3 base | 4 | 20 | 85.404 | 85.944 | 83.243 | 3.137 | 0.0901 | 0.9444 | 0.0811 | 0.0888 |

Total Video Quality, Quality, and Semantic use a 0–100 scale. Lower DeSync is better; higher values are better for the other metrics.

### Reproduce this 20-clip comparison

Use these exact dataset-local IDs; do not replace them with the first 20 prompts or renumber the selected clips:

- VBench: `0, 75, 157, 257, 329, 409, 493, 583, 683, 776, 862`.
- PDMD VideoGen-Eval: `0, 1, 2, 3, 4, 5, 6, 7, 8`.

The generation prompt files, relative to the repository root, are `src/anyflow_bench/prompts/eval_caption_vbench_h3.json` and `src/anyflow_bench/prompts/eval_caption_videogen_eval_h3.json`. Use the full `prompt` field, including its audio description. The library supplies the original VBench semantic references automatically.

Generate one audiovisual clip per selected prompt at **width=1280, height=704, num_frames=124, fps=24**, with 32 kHz audio and **seed equal to the original dataset-local sample index**. Save under `samples/vbench/<ID>.mp4` or `samples/videogen_eval/<ID>.mp4`. For example, VBench ID 409 uses seed 409 and is saved as `samples/vbench/409.mp4`; VideoGen-Eval ID 0 uses seed 0, not its source ID 730.

The reference base run uses BF16, native attention, no LoRA, no additional CFG branch, and the native MiniMax-H3 scheduler with video/audio shifts 12/3. Its four actual transformer forwards use raw sigma points `[1, 0.75, 0.5, 0.25, 0]`: this native pipeline receives `num_inference_steps=5` because it counts the terminal grid point. Match **4 actual forwards (NFE)** when comparing another method; its pipeline argument may differ.

```python
from anyflow_bench import AnyFlowBench, generation_samples

selection = {
    'vbench': [0, 75, 157, 257, 329, 409, 493, 583, 683, 776, 862],
    'videogen_eval': list(range(9)),
}
selected_samples = [
    sample for sample in generation_samples()
    if sample['sample_index'] in selection[sample['benchmark']]
]
assert len(selected_samples) == 20
# Generate each sample using sample['prompt'] and sample['seed'].
# Save it to 'samples/' + sample['video_path'] with the settings above.

bench = AnyFlowBench(
    cache_dir='experiments/pretrained_models',
    devices=['cuda:0'],
    width=1280,
    height=704,
)
report = bench.evaluate(
    samples_dir='samples',
    output_dir='results/my_model_4step_704p_subset20',
    model='my_model_4step_704p_subset20',
    smoke_indices=selection,
)
# Convert the diagnostic report to the scales used in the table.
metrics = {
    key: 100 * report['video'][key]
    for key in ('total_video_quality', 'quality', 'semantic')
}
metrics.update({
    key: report['audio'][key]
    for key in ('audio_aesthetics', 'imagebind_AV', 'desync_seconds',
                'javis_score', 'imagebind_AT')
})
print(metrics)
```

Video metrics use the 11 VBench clips; audio and audiovisual metrics use the 9 VideoGen-Eval clips. Keep this split, prompt revision, seeds, resolution, duration, and metric configuration fixed across methods. Use a separate output directory per method. Subset reports intentionally retain `evaluation_mode: smoke` and `benchmark_complete: false`; compare them only with results for this exact subset, not with full-benchmark scores.
