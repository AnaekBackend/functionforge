# FunctionForge

A small workflow for **evaluating and fine-tuning function-calling models**. Drop in your datasets and tools, pick a base model, then run **eval → train → eval** to see how the model performs before and after fine-tuning.

It ships with a sample dataset and config so you can try it immediately; point `configs/default.yaml` at your own train/eval JSONL and tools schema when you're ready.

## macOS (Apple Silicon) support

This repo now supports running the same workflow on Apple Silicon via [MLX-Tune](https://github.com/ARahim3/mlx-tune) (an Unsloth-compatible API on top of Apple's MLX).

- On **macOS**, install pulls in `mlx-tune` and skips `unsloth`/`trl`.
- You'll also want to set `model.name` in `configs/default.yaml` to an MLX-compatible base model (typically `mlx-community/*` on HuggingFace). Keeping `unsloth/functiongemma-270m-it` will work on CUDA but usually won't on MLX.

## Task

Given a short user message like `"take a sick day tomorrow"`, the model must output a structured function call:

```json
{"name": "apply_leave", "arguments": {"leave_type": "sick", "start_date": "tomorrow"}}
```

Nine tools are supported: `apply_leave`, `clock_in`, `clock_out`, `get_summary`, `get_timesheet`, `change_manager`, `take_break`, `get_help`, `ask_clarify`.

## Quickstart

**Install** (requires [uv](https://docs.astral.sh/uv/)):

```bash
uv sync
```

**1. Eval base model** (no training yet; writes to `results/base_<timestamp>/`):

```bash
uv run python eval.py --config configs/default.yaml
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
uv run python eval.py --config configs/default.yaml --run_dir results/run_YYYYMMDD_HHMMSS
```

**2. Train** (creates `results/run_<timestamp>/`):

```bash
uv run python train.py --config configs/default.yaml
```

**3. Eval fine-tuned model** (uses latest `results/run_*`; reports go into that run dir):

```bash
uv run python eval.py --config configs/default.yaml
```

To eval a specific run: `uv run python eval.py --config configs/default.yaml --run_dir results/run_YYYYMMDD_HHMMSS`.

Single-query inference: `uv run python predict.py "your query" --config configs/default.yaml`.

## Repo structure

```text
.
├── train.py              # Fine-tuning (QLoRA)
├── eval.py               # Evaluation (exact match, tool accuracy, schema validity)
├── predict.py            # Single-query inference
├── utils.py              # Prompt building, dataset loading, output parsing
├── compat.py             # Platform shim (Unsloth on CUDA, MLX-Tune on macOS)
├── autotune.py           # Hyperparameter sweep runner (LR, epochs, LoRA rank, template)
├── configs/default.yaml  # Model, LoRA, training, and data paths
├── sample_dataset/       # Sample train/eval JSONL + tools schema
├── Makefile              # Convenience targets: train, eval, eval-base, sweep
├── pyproject.toml
└── uv.lock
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

Edit `configs/default.yaml` to point at your data and choose the model:

| Field | Description |
|-------|-------------|
| `model.name` | Base model (HuggingFace id or local path). Use an MLX-converted model on macOS (e.g. `mlx-community/*`). |
| `model.load_in_4bit` | 4-bit quantization (recommended for memory). |
| `data.train_file` | Path to training JSONL. |
| `data.eval_file` | Path to eval JSONL. |
| `data.tools_file` | Path to tools schema (OpenAI-style function definitions). |
| `training.max_steps`, `learning_rate`, `lora.r` | Training knobs. |

## Dataset format

Each line in your train/eval JSONL is one example: `input` (user message) and `output` (target function call):

```jsonl
{"input": "clock in", "output": {"name": "clock_in", "arguments": {}}}
{"input": "sick today", "output": {"name": "apply_leave", "arguments": {"leave_type": "sick", "start_date": "today"}}}
```

Tools are defined in a single JSON file (e.g. `sample_dataset/tools.json`) in OpenAI function-calling format. See `sample_dataset/` for the bundled example.

## Eval metrics

Reports include: **overall accuracy** (exact tool + args match), **tool selection accuracy**, **invalid function-call rate**, **JSON schema validity rate**, and per-intent precision/recall/F1. Outputs: `eval_report.json`, `eval_report.md`, and `failures.json` in the run (or base) directory.

## Platforms

- **CUDA (Linux / Windows)**: Uses [Unsloth](https://github.com/unslothai/unsloth) and TRL. `uv sync` installs `unsloth`, `trl`, and `torchvision` on non-macOS.
- **macOS (Apple Silicon)**: Uses [MLX-Tune](https://github.com/ARahim3/mlx-tune). `uv sync` installs `mlx-tune` and skips Unsloth/TRL. Set `model.name` to an MLX model (e.g. `mlx-community/functiongemma-270m-it-4bit`). See `MLX_MACOS_SUPPORT.md` for implementation notes.

## Requirements

- Python ≥ 3.10
- CUDA GPU for Unsloth (e.g. 4 GB+ VRAM with 4-bit for 270M), or Apple Silicon for MLX-Tune
