# anyflow-bench

Standalone package: https://github.com/Orannue/Anyflow_T2VA_Bench

Install the benchmark frontend directly from this repository (model and metric environments remain separate):

```bash
python -m pip install --no-deps "git+https://github.com/Orannue/Anyflow_T2VA_Bench.git@main"
```

This is a standalone Git repository, separate from FAR-Dev. Run the installation commands
from this repository root. FAR-Dev depends on the installed package through its evaluation adapter.

Pip-installable evaluation package for the frozen AnyFlow H3 audiovisual protocol:
946 AnyFlow-augmented VBench-H3 prompts and 387 official PDMD VideoGen-Eval H3 prompts.
Generation is 832×480, 124 frames at 24 fps, one sample per prompt, with `seed = sample_index`
starting at zero independently for each set. Generation itself belongs to the caller (FAR-Dev).

```bash
pip install .
```

The public API and prompt loading use only the Python standard library. GPU scoring uses
explicit per-metric Python interpreters from a runtime JSON, so installing this package
in a training environment does not replace its PyTorch or Transformers. The package includes
all extracted scoring source and both frozen prompt files, but no checkpoints or virtualenvs.
It can also be installed from a built wheel or with `pip install -e .`.

```python
from anyflow_bench import AnyFlowBench, generation_samples

samples = generation_samples()  # 1333 records: prompt, benchmark, seed, video_path, ...
# Generate and mux each prompt to samples/{record['video_path']} with an audio track.
result = AnyFlowBench("runtime.json", devices=["cuda:0", "cuda:1"]).evaluate(
    samples_dir="samples", output_dir="evaluation", model="my-model-4step"
)
```

Or score existing samples:

```bash
anyflow-bench --config runtime.json --samples samples --output evaluation --model my-model-4step --devices cuda:0 cuda:1
```

Each GPU runs one scorer at a time; the process pool uses all requested devices. Each scorer
receives the vendored modules from this installation, even if its Python environment does
not have `anyflow-bench` installed. `scene` uses a separate Transformers 4.26.1 runtime;
see `requirements-scene.txt`. The other scoring dependencies are in `requirements-metrics.txt`.
These requirements describe scoring environments, not the minimal frontend installation.
Use matched torch/torchvision/torchaudio wheels, OpenAI CLIP and a platform-appropriate
detectron2 build; the latter is required by GRiT. An existing working set of environments can
be reused. Weights are supplied locally and model downloads are disabled during scoring.

Copy `configs/runtime.example.json` to `configs/runtime.local.json` and configure its
`paths` and `python` entries. Relative paths are resolved against that JSON's directory,
not the current working directory. FFmpeg and FFprobe must be installed; their directory
is placed on the worker PATH. Checkpoints include DINO, CLIP, AMT, RAFT, MUSIQ, GRiT, UMT,
Tag2Text/BERT, ViCLIP, Audiobox, ImageBind and Synchformer. Runtime environments and weight
versions must match the intended evaluation protocol; pip installation alone does not
install GPU backends or download these assets.

Outputs:

- `summary.json` and `metrics_summary.csv`: model plus eight metrics in the agreed order.
- `details.json`: complete scientific aggregation, including PQ/CE/CU/PC and 16 video dimensions.
- `{vbench,videogen_eval}/scores/`: per-metric/per-sample results and logs.
- `evaluator_sources.json`: installed implementation and resource hashes for safe resume.

The final columns are `total_video_quality`, `quality`, `semantic`, `audio_aesthetics`,
`imagebind_AV`, `desync_seconds`, `javis_score`, `imagebind_AT`.
The three video summaries use percent; others retain native units. Lower DeSync is better.
The package has no IS metric. Incomplete, stale, or smoke results cannot become a full summary.
Re-running with the same inputs/config/code resumes completed metrics; changed inputs/config/code
require a new output directory. Failed partial scorer outputs are not treated as complete.

See the installed `anyflow_bench/PROTOCOL.md` for formulas and provenance, and
FAR-Dev's `docs/anyflow_av_bench.md` for the generation integration. Third-party source
retains its own licenses in `vendor/`; the top-level license covers the integration code.

## Tests and build

```bash
python -m pip install -e .
python -m unittest discover -s tests -v
python -m pip wheel --no-deps . -w dist
```

## Prompt revision v2

Version 0.2.0 freezes 81 corrected VBench H3 prompts, preserving original benchmark constraints and all seeds, indices and dimensions. The other 865 VBench prompts and all 387 official PDMD prompts are unchanged. `augmented_prompt` remains the upstream AnyFlow control; `h3_visual_prompt` is the actual final visual text without added audio. See `metadata/prompt_corrections_v2.json` in the installed package for the exact IDs/hashes. Re-evaluate previous results against this protocol; stale v1 aggregates are not reusable.

## Installed worker isolation (0.2.2)

Metric subprocesses import only the benchmark package through a temporary package link. The frontend environment's entire site-packages is never added to their PYTHONPATH. This preserves each configured interpreter's own Torch/Transformers dependencies. Numerical scorer code, prompts and aggregation are unchanged from0.2.1. Scores from a previously contaminated installed-package run must be recomputed in a new output directory.
