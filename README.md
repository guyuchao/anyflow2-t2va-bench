# AnyFlow T2VA Bench

用于已生成音视频的评测，包含 VBench quality/semantic、Audiobox Aesthetics、ImageBind AV/AT、DeSync 和 Javis。

## 1. 安装

在已有 PyTorch/CUDA 环境中执行：

```bash
git clone https://github.com/Orannue/Anyflow_T2VA_Bench.git
cd Anyflow_T2VA_Bench
python -m pip install --no-deps .
python -m pip install huggingface_hub
```

系统需安装 `git`、`curl`、`ffmpeg` 和 `ffprobe`。包本身不自动安装 GPU 指标依赖；依赖清单见 `requirements-metrics.txt`，另外需要 OpenAI CLIP 和匹配 Torch/CUDA 的 Detectron2。

**单环境兼容性尚未完成验证。** 旧版 Tag2Text/scene 依赖见 `requirements-scene.txt`，其中 Transformers 版本与 H3 环境可能冲突，不要直接覆盖训练环境。下载权重不等于完成指标环境安装。

## 2. 下载指标权重

切换到使用 benchmark 的项目根目录（例如 FAR），执行：

```bash
python -m anyflow_bench.download --cache-dir experiments/pretrained_models
```

下载脚本：[`src/anyflow_bench/download.py`](src/anyflow_bench/download.py)。使用上游公开下载地址，已有文件会跳过；各权重遵循其上游许可。

下载后的结构：

```text
experiments/pretrained_models/
├── vbench/                 # DINO、CLIP、AMT、RAFT、MUSIQ、GRiT、UMT、Tag2Text、ViCLIP等
└── vabench/
    ├── audiobox/checkpoint.pt
    ├── imagebind/imagebind_huge.pth
    ├── synchformer/
    │   ├── checkpoints/24-01-04T16-39-21.pt
    │   └── configs/cfg-24-01-04T16-39-21.yaml
    └── huggingface/hub/    # GRiT/Tag2Text使用的BERT缓存
```

Javis 复用 ImageBind，不需要额外 checkpoint。此命令只下载评测资源，不下载 MiniMax-H3 或 LoRA 生成模型。

## 3. 获取 prompts 并生成视频

```python
from anyflow_bench import generation_samples

samples = generation_samples()
for sample in samples:
    prompt = sample['prompt']
    seed = sample['seed']
    video_path = sample['video_path']
    # 调用自己的生成模型，并按 video_path 保存带音轨的 MP4。
```

包含 VBench 946 条、PDMD VideoGen-Eval 387 条。每套数据集的 seed 独立从 0 开始；生成使用完整 H3 prompt，VBench semantic 使用原始 VBench 文本和标签。

文件布局：

```text
samples/
├── vbench/0.mp4 ... 945.mp4
└── videogen_eval/0.mp4 ... 386.mp4
```

输入需要带音轨，124 帧、24 FPS；分辨率由调用参数指定。不同推理步数使用独立 samples 和评测输出目录。

## 4. 运行评测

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

`width/height` 应与生成 config 一致。默认使用当前 Python；无需手写 runtime JSON。库会在输出目录记录运行配置、逐样本分数和日志。

主要输出：

- `metrics_summary.csv`：一行汇总指标。
- `summary.json`：相同汇总的 JSON。
- `details.json`：分项汇总。
- `vbench/scores/`、`videogen_eval/scores/`：逐指标、逐样本结果。

汇总列为 `model`、`total_video_quality`、`quality`、`semantic`、`audio_aesthetics`、`imagebind_AV`、`desync_seconds`、`javis_score`、`imagebind_AT`。

Total Video Quality = 0.8 × Quality + 0.2 × Semantic。Audiobox Aesthetics = (PQ + CE + CU − PC) / 4。DeSync 越低越好，其余汇总指标越高越好。

重新运行相同输入可复用有效缓存；更换模型、分辨率、视频、评测代码或配置时使用新的输出目录。
