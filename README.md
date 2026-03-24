# FunctionForge

Fine-tune [FunctionGemma-270M](https://huggingface.co/unsloth/functiongemma-270m-it) to route natural-language attendance messages to structured function calls. Uses [Unsloth](https://github.com/unslothai/unsloth) for 4-bit QLoRA training.

## macOS (Apple Silicon) support

This repo now supports running the same workflow on Apple Silicon via [MLX-Tune](https://github.com/ARahim3/mlx-tune) (an Unsloth-compatible API on top of Apple’s MLX).

- On **macOS**, install pulls in `mlx-tune` and skips `unsloth`/`trl`.
- You’ll also want to set `model.name` in `configs/default.yaml` to an MLX-compatible base model (typically `mlx-community/*` on HuggingFace). Keeping `unsloth/functiongemma-270m-it` will work on CUDA but usually won’t on MLX.

## Task

Given a short user message like `"take a sick day tomorrow"`, the model must output a structured function call:

```json
{"name": "apply_leave", "arguments": {"leave_type": "sick", "start_date": "tomorrow"}}
```

Nine tools are supported: `apply_leave`, `clock_in`, `clock_out`, `get_summary`, `get_timesheet`, `change_manager`, `take_break`, `get_help`, `ask_clarify`.

## Repo Structure

```text
.
├── train.py              # Fine-tuning script (QLoRA via Unsloth / MLX-Tune)
├── eval.py               # Evaluation script (exact match, tool accuracy, schema validity)
├── predict.py            # Single-example inference script
├── utils.py              # Prompt building, dataset loading, output parsing
├── compat.py             # Platform shim (Unsloth on CUDA, MLX-Tune on macOS)
├── autotune.py           # Hyperparameter sweep runner (LR, epochs, LoRA rank, template)
├── configs/
│   └── default.yaml      # Model, LoRA, training, and data configuration
├── sample_dataset/
│   ├── train.jsonl       # 30 sample training examples
│   ├── eval.jsonl        # 15 sample eval examples
│   └── tools.json        # Tool schemas
├── Makefile              # Convenience targets: train, eval, eval-base, sweep
├── requirements.txt      # pip-compatible mirror of pyproject.toml dependencies
├── pyproject.toml
└── uv.lock
```

## Quickstart

**Install dependencies (requires [uv](https://docs.astral.sh/uv/)):**

```bash
uv sync
```

**Train:**

```bash
uv run python train.py --config configs/default.yaml
# or
make train
```

**Evaluate** (auto-selects the latest run in `results/`):

```bash
uv run python eval.py --config configs/default.yaml
# or
make eval
```

If no `results/run_*` directory exists yet, eval falls back to the configured base model (`model.name`) and writes outputs to `results/base_<timestamp>/`.

**Evaluate the pretrained model** (no finetuning, useful as a baseline):

```bash
uv run python eval.py --config configs/default.yaml --base
# or
make eval-base
```

Or point at a specific run directory:

```bash
uv run python eval.py --config configs/default.yaml --run_dir results/run_20240101_120000
```

## Autotune

Autotune sweeps hyperparameters in two stages, evaluates every run, and produces a ranked summary.

```bash
uv run python autotune.py
# or
make sweep
```

This runs on the shipped `sample_dataset/` out of the box — no extra data or flags needed. Results are written to `runs/autotune_<timestamp>/`.

**What it does:**

1. **Pre-stage** — Evaluates the pretrained model (no training) to establish a true baseline.
2. **Stage 0** — Trains a baseline model with default config settings.
3. **Stage 1** — Sweeps learning rate x epochs (3x3 = 9 combinations by default).
4. **Stage 2** — Takes the top 2 configs from Stage 1 and sweeps LoRA rank x prompt template.

The final `results.md` report shows all runs ranked by accuracy with deltas against the pretrained baseline.

**Options:**

| Flag | Default | Description |
|---|---|---|
| `--config` | `configs/default.yaml` | Base config file |
| `--output` | `runs/autotune_<timestamp>` | Output directory |
| `--max_runs` | unlimited | Cap the number of training runs |
| `--stage` | `all` | Run only `baseline`, `sweep1`, or `sweep2` |
| `--resume` | off | Skip runs that already completed with a matching config |

Sweep parameters are configured in the `autotune` section of the config YAML:

```yaml
autotune:
  learning_rates: [5.0e-5, 1.0e-4, 2.0e-4]
  epochs: [1, 2, 3]
  lora_ranks: [8, 16, 32]
  template_versions: ["v1", "v2"]
  baseline_epochs: 3
  top_n: 2
```

## Configuration

Edit `configs/default.yaml` to change the model, LoRA rank, training steps, or data paths.

Key fields:

| Field | Default | Description |
|---|---|---|
| `model.name` | `unsloth/functiongemma-270m-it` | Base model |
| `model.load_in_4bit` | `true` | 4-bit quantization |
| `lora.r` | `16` | LoRA rank |
| `training.max_steps` | `150` | Training steps |
| `training.learning_rate` | `2e-4` | Peak LR |
| `data.train_file` | `sample_dataset/train.jsonl` | Training data |
| `data.eval_file` | `sample_dataset/eval.jsonl` | Eval data |
| `data.tools_file` | `sample_dataset/tools.json` | Tool schemas |

## Dataset Format

Each `.jsonl` line is a JSON object with `input` (user message) and `output` (target function call):

```jsonl
{"input": "clock in", "output": {"name": "clock_in", "arguments": {}}}
{"input": "sick today", "output": {"name": "apply_leave", "arguments": {"leave_type": "sick", "start_date": "today"}}}
{"input": "who's off tomorrow", "output": {"name": "get_summary", "arguments": {"scope": "team", "date": "tomorrow"}}}
```

See `sample_dataset/` for examples.

Note: the `data/` directory is not committed anymore. Keep your full datasets locally and point `data.train_file`, `data.eval_file`, and `data.tools_file` in `configs/default.yaml` to your local paths.

## Eval Metrics

| Metric | Description |
|---|---|
| Overall Accuracy | Exact match on tool name + all arguments |
| Tool Selection Accuracy | Correct tool name regardless of arguments |
| Invalid Function Call Rate | Fraction of outputs that couldn't be parsed |
| JSON Schema Validity Rate | Fraction of predictions that pass the tool schema |

Per-intent precision/recall/F1 is also reported via `sklearn.metrics.classification_report`.

Results are written to the run directory as `eval_report.json`, `eval_report.md`, and `failures.json`.

## Requirements

- Python >= 3.10
- CUDA GPU for Unsloth training (tested on A100/T4; 4-bit quantization reduces VRAM to ~4 GB for the 270M model), or Apple Silicon for MLX-Tune
