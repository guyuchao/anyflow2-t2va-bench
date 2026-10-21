# AnyFlow2 音视频同出模型评测协议

协议版本：`Anyflow2-eval-v2`，通过 `anyflow-bench` 提供冻结 prompts、评分及汇总。

当前分辨率配置为 **1280×704（横屏）**。历史 832×480 结果及其运行内协议快照保持原样；两种分辨率的分数应分开标注和比较。

## 五 seed 扩展协议

默认单 seed 协议及下方历史样本数不变。设置 `vbench_samples_per_prompt=5` 后，VBench 每条原始 prompt `i` 展开五次，`sample_index = seed = 5*i+j`，`j=0..4`；共 4730 条视频，PDMD 仍为 387 条。文件名使用展开后的 sample_index，评测按 `sample_index // 5` 取原始语义文本和维度标签。报告协议为 `Anyflow2-eval-v2-vbench-5seeds`。

按各维度的原生 VBench 规则聚合所有视频，不选择最优 seed，不额外改变帧权重或 prompt 权重。color 无有效检测的样本仍排除并报告数量。子集选择使用原始 prompt ID，并检查五次重复全部齐全。单 seed 与五 seed 缓存不得混用。

`deterministic=True` 在指标子进程中固定 seed=42 和 Python hash seed，开启严格确定性算子、配置 cuBLAS workspace、关闭 cuDNN benchmark 和 TF32。没有确定性实现的算子直接报错。可复现限定于相同输入、代码、模型权重、软硬件环境和配置；不保证跨版本逐 bit 相同，不修改生成/训练进程的 RNG。

## 1. 数据集与生成标准

| 用途 | 冻结 prompt 文件 | 样本数 | seed |
|---|---|---:|---|
| 视频 Quality / Semantic / Total | [eval_caption_vbench_h3.json](prompts/eval_caption_vbench_h3.json) | 946 | 0–945 |
| 音频美学、同步、跨模态对齐、JavisScore | [eval_caption_videogen_eval_h3.json](prompts/eval_caption_videogen_eval_h3.json) | 387 | 0–386 |

所有模型使用相同的 `prompt` 字段生成，每条生成一次。宽 **1280**、高 **704**，**124 frames，24 fps**，视频名义时长 `124/24 ≈ 5.166667 s`。每份数据集分别从 0 开始，`seed = sample_index`；VideoGen-Eval 的源 ID 730–1116 只是来源标识，不是 seed。

VBench 来自 AnyFlow commit `bf9195aa04b708a8cd9a7e742bb03265ec3a6c29` 的 `VBench_aug_full_info.json`。初版 H3 prompt 基于 `aug_prompt_en`。v2 对 81 条存在语义漂移或歧义的条目进行了修正，修正版视觉段以原始 VBench prompt 原文开头，再补充相容细节。其余 865 条生成文本保持不变。`augmented_prompt` 保留官方 AnyFlow 文本作对照；`h3_visual_prompt` 是当前实际视觉描述，不含新增音频。更改清单和哈希见 [prompt_corrections_v2.json](metadata/prompt_corrections_v2.json)。946 行包括 944 条唯一描述，重复行对为 `[495,748]` 和 `[503,746]`；保留全部行，各行独立 seed。源文本的中英文均保持原样。

387 条 VideoGen-Eval H3 prompt 与 PDMD release `prompts_vgeneval_h3pe_v2.jsonl` 完全一致，源 commit 为 `6b6e10635495a2d9b989fee393235d406d3840c4`。VideoGen-Eval 文件保持官方 release 字节不变；VBench 使用经复查冻结的 v2 文件，哈希见 [prompt_validation_report.json](metadata/prompt_validation_report.json)。PDMD 原文中已有的字面量 `\n` 在生成文本中保持不变，仅在提取评分文本时解释为换行。

本协议是 AnyFlow 系列的 H3 音视频适配评测。AnyFlow 原始 dataset 默认每 prompt 生成 5 次，而本协议固定每行 1 次；PDMD 旧实验的 seed 42 和混合画幅也不适用于这里。历史分数与本协议新分数应注明设置差异。

## 2. VBench：Quality、Semantic 与 Total

指标分组、归一化上下界、组内权重和总分公式直接对应 [AnyFlow 的 evaluator](https://github.com/NVlabs/AnyFlow/blob/bf9195aa04b708a8cd9a7e742bb03265ec3a6c29/far/metrics/vbench.py)，保留副本于 [vendor/anyflow/vbench.py](vendor/anyflow/vbench.py)。底层指标使用提取的 VBench **0.1.5**。

### 2.1 Quality：7 项

| 指标 | 含义 | 组内权重 | 归一化范围 `[lo,hi]` | 本协议条数 |
|---|---|---:|---|---:|
| `subject_consistency` | 主体一致性 | 1 | `[0.1462,1]` | 72 |
| `background_consistency` | 背景一致性 | 1 | `[0.2615,1]` | 86 |
| `motion_smoothness` | 运动平滑度 | 1 | `[0.706,0.9975]` | 72 |
| `temporal_flickering` | 时间闪烁稳定性 | 1 | `[0.6293,1]` | 75 |
| `dynamic_degree` | 动态程度 | **0.5** | `[0,1]` | 72 |
| `aesthetic_quality` | 视觉美学质量 | 1 | `[0,1]` | 93 |
| `imaging_quality` | 成像质量 | 1 | `[0,1]` | 93 |

### 2.2 Semantic：9 项

| 指标 | 含义 | 组内权重 | 归一化范围 `[lo,hi]` | 本协议条数 |
|---|---|---:|---|---:|
| `object_class` | 单对象类别 | 1 | `[0,1]` | 79 |
| `multiple_objects` | 多对象 | 1 | `[0,1]` | 82 |
| `human_action` | 人物动作 | 1 | `[0,1]` | 100 |
| `color` | 颜色 | 1 | `[0,1]` | 85 |
| `spatial_relationship` | 空间关系 | 1 | `[0,1]` | 84 |
| `scene` | 场景 | 1 | `[0,0.8222]` | 86 |
| `appearance_style` | 外观风格 | 1 | `[0.0009,0.2855]` | 90 |
| `temporal_style` | 时间/运动风格 | 1 | `[0,0.364]` | 100 |
| `overall_consistency` | 整体文本一致性 | 1 | `[0,0.364]` | 93 |

先使用各底层指标自己的聚合方法得到原始维度分 `x_d`，再执行 AnyFlow 的归一化，不能统一把所有底层逐视频值再做一次平均替代原实现：

```text
z_d = (clip(x_d, lo_d, hi_d) - lo_d) / (hi_d - lo_d)

Quality = (z_subject + z_background + z_motion + z_flickering
           + 0.5*z_dynamic + z_aesthetic + z_imaging) / 6.5
Semantic = sum(9 个 Semantic 维度的 z_d) / 9
Total Video Quality = 0.8*Quality + 0.2*Semantic
```

JSON 中三个汇总分为 `[0,1]`，展示百分制时统一乘 100。同时保存 16 项原始分和归一化分。MUSIQ 底层已经把数据集分除以 100，视觉 aesthetic 已除以 10，汇总时不得重复缩放。成像预处理沿用 AnyFlow 不传额外参数时 VBench 0.1.5 的默认值 `longer`。

**生成文本与评分标签分离：**生成使用 H3 prompt；评分使用 AnyFlow 原始 `VBench_full_info.json` 的 `prompt_en`、`dimension`、`auxiliary_info`。每个指标只评测其标注子集，不把全部 946 条都送入每个维度，也不使用加入音频后的长文本代替 VBench 的语义标签。运行元数据逐行映射，保留重复 prompt 的不同样本。

`human_action` 原实现从文件名读取动作标签，因此 `prepare.py` 为它建立按样本分目录的 `<原始prompt>-0.mp4` 符号链接。其它指标直接使用明确的文件路径；不用文件名前缀猜测样本归属。

## 3. VideoGen-Eval 上的音频与跨模态指标

以下项目统一在 **387 条**生成结果上计算，不套用 VABench 原数据集的分类筛选条件，不引入 VABench QA、DNSMOS、NISQA、LipSync 等额外评测。

### 3.1 Audio Aesthetics / Audiobox Aesthetics

采用 [vendor/vabench/first_audiobox.py](vendor/vabench/first_audiobox.py)，来自本地 `VABench/vabench/first_audiobox.py`。

| 输出 | 名称 | 报告方式 |
|---|---|---|
| PQ | Production Quality | 387 条算术平均 |
| CE | Content Enjoyment | 387 条算术平均 |
| CU | Content Usefulness | 387 条算术平均 |
| PC | Production Complexity | 387 条算术平均，同时保留原值 |
| Audio Aesthetics | VABench 定义的合成分 | 先逐条合成，再平均 |

```text
Aesthetics_i = (PQ_i + CE_i + CU_i - PC_i) / 4
Audio Aesthetics = mean_i(Aesthetics_i)
```

该减号与分母 4 是 **VABench 源码的选择**；不改成 `10-PC`，不把这四项重新归一化，也不把 PC 本身解释成通用的“越低越好”的质量分。沿用源代码的逐条 5 位小数舍入，之后做数据集平均；因此用已舍入的四个汇总分重算可能有末位差异。PQ、CE、CU、PC 必须与合成分同时报告。

### 3.2 DeSync（秒，越低越好）

采用 [vendor/vabench/second_desync.py](vendor/vabench/second_desync.py) 的 Synchformer 实现及其依赖。音频 mono / 16 kHz；音频窗口 10240 samples、步长 5120。视频按 25 fps 取样，16 帧窗口、8 帧步长，Resize(224)+CenterCrop(224)。这些是**评测预处理**，不会改变生成标准 24 fps。

分类 offset 网格为 `[-2,2]` 秒，共 21 个点，间隔 0.2 秒。对头部 14 段和尾部 14 段分别取最大 logit 的 offset；不足 14 段时两次均使用全部段：

```text
DeSync_i = (abs(offset_front_i) + abs(offset_back_i)) / 2
DeSync = mean_i(DeSync_i)
```

它是预测的绝对时间偏差，单位秒，不是同步概率，也不是 `1 - offset`。单样本范围 `[0,2]` 秒。使用直接评分函数，异常向上传递，不采用原批处理包装器在失败时写入 1.0 的回退分数。

### 3.3 ImageBind AV / AT（越高越好）

采用 [vendor/vabench/second_imagebind.py](vendor/vabench/second_imagebind.py)。同一个 ImageBind-Huge checkpoint，分别报告两项 cosine：

```text
AV_i = cosine(video_embedding, audio_embedding)
AT_i = cosine(audio_text_embedding, audio_embedding)
```

`AT` 与源代码字段 `sim_ta` 是同一个对称 cosine。两项各自对 387 条做算术平均，不合成一个分数，也不混入 JavisScore。

文本约定固定如下：

- AT 文本：官方 H3 prompt 中的 `overall_soundscape`，接上非 `N/A` 的 `non_diegetic_music`。二者都为 `N/A` 时使用 `Silence.`。不另行调用 LLM 生成评分参考文本。
- 参考文本固定在 `metadata/audio_text_references.json`，准备媒体时写入 `media.json`。AT 不额外抽取 integrated 段中的对白，避免未定义的文本提取规则；这一点是本协议明确选择的评分文本范围。

沿用提取的 ImageBind preprocessing：音频 16 kHz、3 个 2 秒 clip；视频 5 个 2 秒 clip、每个 clip 2 帧。文本 tokenizer context length 为 **77 tokens**，超长内容按该实现截断；保留完整评分文本用于审计，不声称全部长文本都进入了 embedding。保留原生 cosine 尺度与逐条 5 位舍入，不乘 100。

### 3.4 JavisScore（越高越好）

代码从实际存在的 `JavisDiT/javisdit/evaluation/javisbench_av_score.py` 提取到 [vendor/javis_score/javisbench_av_score.py](vendor/javis_score/javisbench_av_score.py)。核对了 `JavisDiT/eval/javisbench/main.py` 的调用参数，固定：

```text
window_size_s = 2.0
window_overlap_s = 1.5
topk_min = 0.4
audio_sample_rate = 16000
```

每个窗口计算窗口音频 embedding 与各视频帧 embedding 的 cosine，取**最低** `max(1, floor(帧数*0.4))` 个值平均；再平均该视频的窗口分，最后平均 387 个视频。24 fps 下完整 2 秒窗口有 48 帧，取最低 19 帧。末尾窗口按原实现向前对齐到 clip 尾部。

源评分器也产生 AVHScore，本协议只把 `javis_score` 纳入汇总。JavisScore 不是 ImageBind AV 的别名，也不包含 TV/AT。

## 4. 输入媒体、失败处理与覆盖率

推荐每个数据集使用独立目录，视频命名为 `0.mp4`、`1.mp4`……。也支持 `--name-by source_id`，便于对接以 PDMD 源 ID 命名的视频；文件名不决定 seed。

`prepare.py` 用 ffprobe 验证 832×480、124 帧、24 fps。两个评测集均要求视频内有音轨，其容器时长与 `124/24` 相差不超过 0.1 秒，容许编解码边界误差；不主动平移音轨或做同步修复。音频统一从**待评 MP4 自身**提取为 native-rate / native-channel PCM16 WAV，各指标再执行自己的标准重采样，不使用另一个版本的外部 WAV。

准备时对媒体做 SHA256，评分前检查媒体未改变；最终结果保存输入 manifest 和配置哈希。视频本身无法证明使用了哪个随机 seed，生成方须保存实际生成配置/receipt，不得把旧 seed=42 的视频更名后声称满足新协议。

指标报错、非有限分数、漏样本或不完整输出都不能进入最终汇总。修正了 ImageBind 的异常返回三项 0、Audiobox 缺失轴默认 0、GRiT 检测异常变成空预测等问题；有效样本的公式和预处理保持来源实现。ImageBind checkpoint 必须严格匹配。

Color 有一项原生的条件计分规则：仅当 GRiT 在至少一帧检测到目标对象且描述带有颜色词时，该视频才进入 Color 平均分的分母。所有 85 条仍必须实际运行；未满足条件的样本显式记录 `no_colored_target_detection`，不补零、不算程序失败。CSV 同时列出 eligible/scored 数量。若整个评测子集都没有可计分对象，则 Color 未定义，停止汇总，不能伪造 0 分。小样本据此预先覆盖多类颜色对象；正式 85 条不筛选、不替换。

最终报告要求 946 条视频全部有媒体记录、387 条音频集全部覆盖，16 项视频维度分别满足其标注子集数量，且同一组指标的输入/配置哈希一致。数据集宏平均和 VBench 维度原始聚合分别按前文执行，不用失败样本补零。

## 5. 包接口与输出

安装及 FAR-Dev 接入见包 README 与 FAR-Dev `docs/anyflow_av_bench.md`。使用 `AnyFlowBench(runtime_config, devices=[...]).evaluate(samples_dir, output_dir, model)`；输入按 `samples/{vbench,videogen_eval}/{sample_index}.mp4` 存放。

正式评测必须覆盖两组全部样本。中断后只复用媒体、配置、评测代码哈希完全一致的结果。详细结果保存于 `details.json`，包括 16 项视频原始分/归一化分及 PQ、CE、CU、PC；最终 `summary.json` 和 `metrics_summary.csv` 只包含模型名称和八项指标：

| 分组 | 顺序 |
|---|---|
| Video Quality | Total Video Quality、Quality、Semantic |
| Audio Quality | Audiobox Aesthetic |
| Audio-Video Alignment | ImageBind-AV、DeSync(s)、JavisScore |
| Audio-Text Alignment | ImageBind-AT |

最终 summary 中视频三项乘 100，其余维持原始量纲。DeSync 越低越好，其余越高越好。包不包含 PaSST/IS 指标。

## 6. 来源

冻结 prompt 来源及校验见 `metadata/prompt_provenance.txt`、`metadata/prompt_validation_report.json`。原提取记录见 `metadata/extraction_sources.json` 和 `metadata/adaptations.json`。这些为从独立 Anyflow2-eval 迁入时保留的历史出处记录。各第三方模块的许可证随 `vendor/` 分发；当前安装版本与文件哈希会写入每次评测的 `evaluator_sources.json`。

## 修正版的语义约束与对照评分

v2 保持全部样本索引、seed、原始 VBench 文本/标注、946+387 条覆盖和媒体规格不变。81 条修正分别处理主体替换/缺失、镜头动作遗漏、空间关系反转、内部矛盾和有歧义的描述；946 条最终文本均经过带输入哈希的模型辅助复查，未再检出未解决的视觉/音频冲突。该检查不等同于对实际生成视频的保证。

主 Semantic 仍按原始 VBench 文本和标注计算。另外分别用原始 AnyFlow augmented 文本与当前 `h3_visual_prompt` 重算 `temporal_style`、`overall_consistency`，其余七项 Semantic 保留原标注，以相同权重汇总。三个参考版本分别报告，v2 不再把后两个版本视为等价。ViCLIP 这两项实际上下文为 32 tokens（包含起止标记），长文本保留原实现截断行为。
