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

## MiniMax-H3 base: 20 scored examples (32 steps)

Historical run `minimax_h3_base32_v2_20261019`: **832 × 480 pixels (width × height), 124 frames, 24 FPS, 32 actual transformer forwards**. Model: `MiniMaxAI/MiniMax-H3` base, **no LoRA**, BF16, native attention. Native scheduler: 33 raw sigma points (`num_inference_steps=33`) produce 32 forwards, with video/audio shifts 12/3. All 20 selected videos and generation receipts were checked for this configuration.

These are recorded results from benchmark **0.2.1**, using `AnyFlow2-v2` prompts; they have not been rescored with the latest checkout. The subset contains 16 distinct VBench videos covering its 16 dimensions and VideoGen-Eval samples 0–3. VBench selection takes the smallest available unused sample ID for each dimension in the order below; selection does not rank scores. These 20 examples are not a full-benchmark aggregate.

Each linked sample ID opens its scored video. IDs and seeds are zero-based independently within each dataset; VideoGen-Eval source IDs are also shown. Prompt excerpts identify the samples; generation used the full multimodal prompts in the [20-sample JSON](docs/examples/minimax_h3_base_32step_20samples.json). [Download all corresponding raw scores as CSV](docs/examples/minimax_h3_base_32step_20samples.csv).

### VBench: 16 videos

The table includes every available scored dimension for each selected video. Values use each metric’s native per-sample scale, including `true`/`false` where returned by the metric; they are not uniformly percentages. VBench semantic metrics use original VBench text and labels.

| Sample ID / video | Seed | Original prompt (excerpt) | Raw metric results |
| --- | ---: | --- | --- |
| [vbench/257](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/257.mp4) | 257 | a person swimming in ocean | `subject_consistency`: 0.909110<br>`motion_smoothness`: 0.980843<br>`dynamic_degree`: true |
| [vbench/776](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/776.mp4) | 776 | alley | `background_consistency`: 0.960412<br>`scene`: 1.000000 |
| [vbench/258](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/258.mp4) | 258 | a person giving a presentation to a room full of colleagues | `subject_consistency`: 0.988561<br>`motion_smoothness`: 0.996665<br>`dynamic_degree`: false |
| [vbench/0](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/0.mp4) | 0 | In a still frame, a stop sign | `temporal_flickering`: 0.999710 |
| [vbench/259](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/259.mp4) | 259 | a person washing the dishes | `subject_consistency`: 0.967163<br>`motion_smoothness`: 0.994629<br>`dynamic_degree`: true |
| [vbench/683](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/683.mp4) | 683 | Close up of grapes on a rotating table. | `aesthetic_quality`: 0.594655<br>`imaging_quality`: 71.074262<br>`overall_consistency`: 0.244401 |
| [vbench/684](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/684.mp4) | 684 | Turtle swimming in ocean. | `aesthetic_quality`: 0.662387<br>`imaging_quality`: 75.849069<br>`overall_consistency`: 0.234664 |
| [vbench/329](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/329.mp4) | 329 | a person | `object_class`: 1.000000 |
| [vbench/75](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/75.mp4) | 75 | a bird and a cat | `multiple_objects`: 1.000000 |
| [vbench/157](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/157.mp4) | 157 | A person is riding a bike | `human_action`: true |
| [vbench/408](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/408.mp4) | 408 | a red bicycle | `color`: 1.000000 |
| [vbench/862](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/862.mp4) | 862 | a bicycle on the left of a car, front view | `spatial_relationship`: 1.000000 |
| [vbench/777](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/777.mp4) | 777 | amusement park | `background_consistency`: 0.855266<br>`scene`: 0.750000 |
| [vbench/493](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/493.mp4) | 493 | A beautiful coastal beach in spring, waves lapping on sand, Van Gogh style | `appearance_style`: 0.245844 |
| [vbench/583](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/583.mp4) | 583 | A beautiful coastal beach in spring, waves lapping on sand, in super slow motion | `temporal_style`: 0.150490 |
| [vbench/685](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/vbench/685.mp4) | 685 | A storm trooper vacuuming the beach. | `aesthetic_quality`: 0.769190<br>`imaging_quality`: 74.155525<br>`overall_consistency`: 0.332715 |

### VideoGen-Eval: 4 videos

Audio Aesthetics = (PQ + CE + CU − PC) / 4. Lower DeSync (seconds) is better; higher values are better for the other columns. PQ/CE/CU/PC components and full-precision scores are included in the JSON and CSV.

| Sample ID / video | Source ID | Seed | Original prompt (excerpt) | Audio Aesthetics ↑ | ImageBind AV ↑ | ImageBind AT ↑ | DeSync (s) ↓ | Javis ↑ |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| [videogen_eval/0](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/videogen_eval/0.mp4) | 730 | 0 | A static camera captures two men shaking hands happily in a modern office setting. The men a… | 3.592490 | 0.027990 | 0.104700 | 2.000000 | 0.040780 |
| [videogen_eval/1](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/videogen_eval/1.mp4) | 731 | 1 | A static camera shows a man and a woman walking hand in hand on the street. They are casuall… | 2.811100 | 0.181510 | 0.109330 | 1.000000 | 0.121561 |
| [videogen_eval/2](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/videogen_eval/2.mp4) | 732 | 2 | A close-up shot captures a boy stretching out his right hand to happily stroke the head of a… | 3.476190 | 0.163910 | -0.003810 | 1.100000 | 0.141377 |
| [videogen_eval/3](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/videos/videogen_eval/3.mp4) | 733 | 3 | A zooming hyper-fast camera focuses on a red rose, showcasing the intricate details of its p… | 3.782250 | 0.080880 | 0.159290 | 1.900000 | 0.108749 |

Source: [pinned historical release](https://huggingface.co/datasets/Orannue/data_vertical/tree/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019), [original per-video scores](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/per_sample_video.csv), and [original audio/AV scores](https://huggingface.co/datasets/Orannue/data_vertical/blob/d1d717facce8bd6333205e7923521cec018ec451/anyflow2_eval/minimax_h3_base32_v2_20261019/per_sample_audio.csv). The JSON includes source CSV SHA-256 hashes and each selected video’s SHA-256 from its generation receipt for traceability.
