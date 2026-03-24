#!/usr/bin/env python3
"""
Autotune experiment runner for function-calling finetuning.

Runs a two-stage sweep (LR x Epochs, then LoRA rank x Template on the best
configs from stage 1), evaluates every run, and produces a ranked summary.
"""

import argparse
import copy
import json
import os
import subprocess
import sys
import time
from datetime import datetime
from itertools import product
from pathlib import Path

import yaml


# ---------------------------------------------------------------------------
# Variant generation
# ---------------------------------------------------------------------------

_AUTOTUNE_DEFAULTS = {
    "learning_rates": [5e-5, 1e-4, 2e-4],
    "epochs": [1, 2, 3],
    "lora_ranks": [8, 16, 32],
    "template_versions": ["v1", "v2"],
    "baseline_epochs": 3,
    "top_n": 2,
}


def _get_autotune_params(base_config):
    """Read autotune sweep parameters from config, falling back to defaults."""
    section = base_config.get("autotune", {})
    return {k: section.get(k, v) for k, v in _AUTOTUNE_DEFAULTS.items()}


def _set_epoch_based(cfg, epochs):
    cfg["training"]["max_steps"] = -1
    cfg["training"]["num_train_epochs"] = epochs


def _set_lr(cfg, lr):
    cfg["training"]["learning_rate"] = lr


def _set_lora_rank(cfg, rank):
    cfg["lora"]["r"] = rank
    cfg["lora"]["lora_alpha"] = rank


def _set_template(cfg, version):
    cfg.setdefault("template", {})["version"] = version


def generate_baseline(base_config):
    params = _get_autotune_params(base_config)
    cfg = copy.deepcopy(base_config)
    _set_epoch_based(cfg, params["baseline_epochs"])
    return [("baseline", cfg)]


def generate_sweep1(base_config):
    params = _get_autotune_params(base_config)
    variants = []
    for lr, ep in product(params["learning_rates"], params["epochs"]):
        cfg = copy.deepcopy(base_config)
        _set_lr(cfg, lr)
        _set_epoch_based(cfg, ep)
        name = f"sweep1_lr{lr:.0e}_ep{ep}".replace("+", "")
        variants.append((name, cfg))
    return variants


def generate_sweep2(base_config, top_configs):
    """Generate sweep 2 variants from the top configs of sweep 1."""
    params = _get_autotune_params(base_config)
    variants = []
    for i, (top_name, top_cfg) in enumerate(top_configs):
        for rank, tpl in product(params["lora_ranks"], params["template_versions"]):
            cfg = copy.deepcopy(top_cfg)
            _set_lora_rank(cfg, rank)
            _set_template(cfg, tpl)
            name = f"sweep2_best{i}_r{rank}_t{tpl}"
            variants.append((name, cfg))
    return variants


def generate_all_variants(base_config, stage="all", top_configs=None):
    variants = []
    if stage in ("all", "baseline"):
        variants.extend(generate_baseline(base_config))
    if stage in ("all", "sweep1"):
        variants.extend(generate_sweep1(base_config))
    if stage in ("all", "sweep2"):
        if top_configs is None:
            raise ValueError("sweep2 requires top_configs from sweep1")
        variants.extend(generate_sweep2(base_config, top_configs))
    return variants


# ---------------------------------------------------------------------------
# Run a single experiment
# ---------------------------------------------------------------------------

def _try_load_cached_result(name, config_dict, run_dir):
    """Return a cached result dict if this run already completed successfully."""
    report_path = os.path.join(run_dir, "eval_report.json")
    config_path = os.path.join(run_dir, "config.yaml")
    if not os.path.exists(report_path) or not os.path.exists(config_path):
        return None
    try:
        with open(config_path) as f:
            saved_cfg = yaml.safe_load(f)
        if saved_cfg != config_dict:
            return None
        with open(report_path) as f:
            metrics = json.load(f)
        if not metrics:
            return None
    except (json.JSONDecodeError, yaml.YAMLError, OSError):
        return None
    return {
        "name": name,
        "config": config_dict,
        "run_dir": run_dir,
        "status": "ok",
        "metrics": metrics,
        "error": None,
        "train_time_s": None,
        "eval_time_s": None,
    }


def run_experiment(name, config_dict, output_dir, resume=False):
    """Write variant config, train, eval, return result dict."""
    run_dir = os.path.join(output_dir, name)
    os.makedirs(run_dir, exist_ok=True)

    if resume:
        cached = _try_load_cached_result(name, config_dict, run_dir)
        if cached:
            print(f"\n{'='*60}")
            print(f"[{name}] SKIPPED (cached) — accuracy={_accuracy(cached):.2%}")
            return cached

    config_path = os.path.join(run_dir, "config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False)

    result = {
        "name": name,
        "config": config_dict,
        "run_dir": run_dir,
        "status": "ok",
        "metrics": None,
        "error": None,
        "train_time_s": None,
        "eval_time_s": None,
    }

    python = sys.executable

    # --- Train ---
    t0 = time.time()
    train_cmd = [python, "train.py", "--config", config_path, "--run_dir", run_dir]
    print(f"\n{'='*60}")
    print(f"[{name}] Training...")
    print(f"  cmd: {' '.join(train_cmd)}")
    try:
        subprocess.run(train_cmd, check=True, capture_output=False)
    except subprocess.CalledProcessError as exc:
        result["status"] = "train_failed"
        result["error"] = f"train exit code {exc.returncode}"
        result["train_time_s"] = time.time() - t0
        print(f"[{name}] TRAIN FAILED ({result['error']})")
        return result
    result["train_time_s"] = time.time() - t0

    # --- Eval ---
    t0 = time.time()
    eval_cmd = [python, "eval.py", "--config", config_path, "--run_dir", run_dir]
    print(f"[{name}] Evaluating...")
    print(f"  cmd: {' '.join(eval_cmd)}")
    try:
        subprocess.run(eval_cmd, check=True, capture_output=False)
    except subprocess.CalledProcessError as exc:
        result["status"] = "eval_failed"
        result["error"] = f"eval exit code {exc.returncode}"
        result["eval_time_s"] = time.time() - t0
        print(f"[{name}] EVAL FAILED ({result['error']})")
        return result
    result["eval_time_s"] = time.time() - t0

    # --- Read eval report ---
    report_path = os.path.join(run_dir, "eval_report.json")
    if os.path.exists(report_path):
        with open(report_path) as f:
            result["metrics"] = json.load(f)
    else:
        result["status"] = "eval_report_missing"
        result["error"] = "eval_report.json not found"

    print(f"[{name}] Done — accuracy={_accuracy(result):.2%}")
    return result


def run_pretrained_eval(config_dict, output_dir, resume=False):
    """Evaluate the pretrained model (no finetuning) to establish a true baseline."""
    name = "pretrained_baseline"
    run_dir = os.path.join(output_dir, name)
    os.makedirs(run_dir, exist_ok=True)

    if resume:
        cached = _try_load_cached_result(name, config_dict, run_dir)
        if cached:
            print(f"\n{'='*60}")
            print(f"[{name}] SKIPPED (cached) — accuracy={_accuracy(cached):.2%}")
            return cached

    config_path = os.path.join(run_dir, "config.yaml")
    with open(config_path, "w") as f:
        yaml.dump(config_dict, f, default_flow_style=False)

    result = {
        "name": name,
        "config": config_dict,
        "run_dir": run_dir,
        "status": "ok",
        "metrics": None,
        "error": None,
        "train_time_s": None,
        "eval_time_s": None,
    }

    python = sys.executable
    t0 = time.time()
    eval_cmd = [python, "eval.py", "--config", config_path, "--base",
                "--run_dir", run_dir]
    print(f"\n{'='*60}")
    print(f"[{name}] Evaluating pretrained model (no finetuning)...")
    print(f"  cmd: {' '.join(eval_cmd)}")
    try:
        subprocess.run(eval_cmd, check=True, capture_output=False)
    except subprocess.CalledProcessError as exc:
        result["status"] = "eval_failed"
        result["error"] = f"eval exit code {exc.returncode}"
        result["eval_time_s"] = time.time() - t0
        print(f"[{name}] EVAL FAILED ({result['error']})")
        return result
    result["eval_time_s"] = time.time() - t0

    report_path = os.path.join(run_dir, "eval_report.json")
    if os.path.exists(report_path):
        with open(report_path) as f:
            result["metrics"] = json.load(f)
    else:
        result["status"] = "eval_report_missing"
        result["error"] = "eval_report.json not found"

    acc = _accuracy(result)
    m = result.get("metrics") or {}
    print(f"[{name}] Done — accuracy={acc:.2%}")
    print(f"  Tool Selection: {m.get('tool_selection_accuracy', 0):.2%}")
    print(f"  Schema Validity: {m.get('json_schema_validity_rate', 0):.2%}")
    print(f"  Invalid Call Rate: {m.get('invalid_function_call_rate', 0):.2%}")
    return result


# ---------------------------------------------------------------------------
# Ranking helpers
# ---------------------------------------------------------------------------

def _accuracy(result):
    if result.get("metrics"):
        return result["metrics"].get("overall_accuracy", 0.0)
    return 0.0


def rank_results(results):
    return sorted(results, key=_accuracy, reverse=True)


def pick_top_n(results, n=2):
    """Return (name, config) tuples for the top-n successful results."""
    successful = [r for r in results if r["status"] == "ok"]
    ranked = rank_results(successful)
    return [(r["name"], r["config"]) for r in ranked[:n]]


# ---------------------------------------------------------------------------
# Summary generation
# ---------------------------------------------------------------------------

def _delta_str(value, baseline_value):
    delta = value - baseline_value
    sign = "+" if delta >= 0 else ""
    return f"{sign}{delta:.2%}"


def generate_summary(all_results, baseline_result, output_dir, pretrained_result=None):
    ranked = rank_results([r for r in all_results if r["status"] == "ok"])
    failed = [r for r in all_results if r["status"] != "ok"]
    best = ranked[0] if ranked else None

    pretrained_acc = _accuracy(pretrained_result) if pretrained_result else None
    baseline_acc = _accuracy(baseline_result) if baseline_result else 0.0
    ref_acc = pretrained_acc if pretrained_acc is not None else baseline_acc

    # ---- results.json ----
    summary_json = {
        "generated_at": datetime.now().isoformat(),
        "total_runs": len(all_results),
        "successful_runs": len(ranked),
        "failed_runs": len(failed),
        "pretrained_baseline": pretrained_result,
        "baseline": baseline_result,
        "best": best,
        "runs": ranked,
        "failed": failed,
    }
    json_path = os.path.join(output_dir, "results.json")
    with open(json_path, "w") as f:
        json.dump(summary_json, f, indent=2, default=str)

    # ---- results.md ----
    md = _build_markdown(ranked, failed, best, baseline_result, ref_acc,
                         all_results, pretrained_result=pretrained_result)
    md_path = os.path.join(output_dir, "results.md")
    with open(md_path, "w") as f:
        f.write(md)

    print(f"\nSummary written to:\n  {json_path}\n  {md_path}")


def _build_markdown(ranked, failed, best, baseline_result, ref_acc, all_results,
                    pretrained_result=None):
    lines = ["# Autotune Results\n"]

    # Pretrained baseline (no training)
    if pretrained_result:
        lines.append("## Pretrained Baseline (no finetuning)\n")
        if pretrained_result["status"] == "ok":
            pm = pretrained_result["metrics"]
            lines.append(f"- **Overall Accuracy:** {_accuracy(pretrained_result):.2%}")
            lines.append(f"- **Tool Selection Accuracy:** {pm.get('tool_selection_accuracy', 0):.2%}")
            lines.append(f"- **Invalid Call Rate:** {pm.get('invalid_function_call_rate', 0):.2%}")
            lines.append(f"- **Schema Validity:** {pm.get('json_schema_validity_rate', 0):.2%}\n")
        else:
            lines.append("Pretrained eval failed.\n")

    # Trained baseline
    lines.append("## Trained Baseline\n")
    if baseline_result and baseline_result["status"] == "ok":
        m = baseline_result["metrics"]
        baseline_acc = _accuracy(baseline_result)
        lines.append(f"- **Overall Accuracy:** {baseline_acc:.2%}"
                      + (f" ({_delta_str(baseline_acc, ref_acc)} vs pretrained)"
                         if pretrained_result else ""))
        lines.append(f"- **Tool Selection Accuracy:** {m.get('tool_selection_accuracy', 0):.2%}")
        lines.append(f"- **Invalid Call Rate:** {m.get('invalid_function_call_rate', 0):.2%}")
        lines.append(f"- **Schema Validity:** {m.get('json_schema_validity_rate', 0):.2%}\n")
    else:
        lines.append("Baseline run failed or was not executed.\n")

    # Best run
    lines.append("## Best Run\n")
    if best:
        m = best["metrics"]
        cfg = best["config"]
        lines.append(f"**{best['name']}** — accuracy {_accuracy(best):.2%} "
                      f"(delta vs {'pretrained' if pretrained_result else 'baseline'}: "
                      f"{_delta_str(_accuracy(best), ref_acc)})\n")
        lines.append(f"- LR: `{cfg['training']['learning_rate']}`")
        lines.append(f"- Epochs: `{cfg['training'].get('num_train_epochs', 'N/A')}`")
        lines.append(f"- LoRA rank: `{cfg['lora']['r']}`")
        lines.append(f"- Template: `{cfg.get('template', {}).get('version', 'v1')}`")
        lines.append(f"- Tool Accuracy: `{m.get('tool_selection_accuracy', 0):.2%}`")
        lines.append(f"- Schema Validity: `{m.get('json_schema_validity_rate', 0):.2%}`\n")
    else:
        lines.append("No successful runs.\n")

    # Top 5
    delta_label = "vs pretrained" if pretrained_result else "vs baseline"
    lines.append(f"## Top 5 Runs\n")
    lines.append(f"| Rank | Name | Accuracy | Delta ({delta_label}) | LR | Epochs | LoRA r | Template |")
    lines.append("|------|------|----------|-------|----|--------|--------|----------|")
    for i, r in enumerate(ranked[:5]):
        cfg = r["config"]
        acc = _accuracy(r)
        lines.append(
            f"| {i+1} | {r['name']} | {acc:.2%} | {_delta_str(acc, ref_acc)} "
            f"| {cfg['training']['learning_rate']:.0e} "
            f"| {cfg['training'].get('num_train_epochs', 'N/A')} "
            f"| {cfg['lora']['r']} "
            f"| {cfg.get('template', {}).get('version', 'v1')} |"
        )
    lines.append("")

    # All runs
    lines.append("## All Runs Ranked\n")
    lines.append(f"| Rank | Name | Accuracy | Delta ({delta_label}) | Status |")
    lines.append("|------|------|----------|-------|--------|")
    for i, r in enumerate(ranked):
        acc = _accuracy(r)
        lines.append(f"| {i+1} | {r['name']} | {acc:.2%} | {_delta_str(acc, ref_acc)} | ok |")
    lines.append("")

    # Observations
    lines.append("## Observations\n")
    lines.append(_generate_observations(ranked, ref_acc))
    lines.append("")

    # Failed
    lines.append("## Failed Configs\n")
    if failed:
        for r in failed:
            lines.append(f"- **{r['name']}**: {r['status']} — {r.get('error', 'unknown')}")
    else:
        lines.append("None.")
    lines.append("")

    return "\n".join(lines)


def _generate_observations(ranked, baseline_acc):
    """Auto-generate simple observations about which knobs mattered."""
    if len(ranked) < 2:
        return "Not enough successful runs to draw observations."

    obs = []

    # Group sweep1 results by LR and by epoch to see which dimension has more variance
    sweep1 = [r for r in ranked if r["name"].startswith("sweep1_")]
    if sweep1:
        by_lr = {}
        by_ep = {}
        for r in sweep1:
            cfg = r["config"]
            lr = cfg["training"]["learning_rate"]
            ep = cfg["training"].get("num_train_epochs", "?")
            by_lr.setdefault(lr, []).append(_accuracy(r))
            by_ep.setdefault(ep, []).append(_accuracy(r))

        if by_lr:
            lr_means = {k: sum(v)/len(v) for k, v in by_lr.items()}
            best_lr = max(lr_means, key=lr_means.get)
            obs.append(f"- Best average accuracy by LR: `{best_lr:.0e}` ({lr_means[best_lr]:.2%})")

        if by_ep:
            ep_means = {k: sum(v)/len(v) for k, v in by_ep.items()}
            best_ep = max(ep_means, key=ep_means.get)
            obs.append(f"- Best average accuracy by epochs: `{best_ep}` ({ep_means[best_ep]:.2%})")

        if by_lr and by_ep:
            lr_spread = max(lr_means.values()) - min(lr_means.values())
            ep_spread = max(ep_means.values()) - min(ep_means.values())
            more_imp = "learning rate" if lr_spread > ep_spread else "epoch count"
            obs.append(f"- **{more_imp.title()}** had more impact on accuracy "
                       f"(spread: LR={lr_spread:.2%}, Epochs={ep_spread:.2%})")

    sweep2 = [r for r in ranked if r["name"].startswith("sweep2_")]
    if sweep2:
        by_rank = {}
        by_tpl = {}
        for r in sweep2:
            cfg = r["config"]
            by_rank.setdefault(cfg["lora"]["r"], []).append(_accuracy(r))
            by_tpl.setdefault(cfg.get("template", {}).get("version", "v1"), []).append(_accuracy(r))

        if by_rank:
            rank_means = {k: sum(v)/len(v) for k, v in by_rank.items()}
            best_rank = max(rank_means, key=rank_means.get)
            obs.append(f"- Best average accuracy by LoRA rank: `{best_rank}` ({rank_means[best_rank]:.2%})")

        if by_tpl:
            tpl_means = {k: sum(v)/len(v) for k, v in by_tpl.items()}
            best_tpl = max(tpl_means, key=tpl_means.get)
            obs.append(f"- Best average accuracy by template: `{best_tpl}` ({tpl_means[best_tpl]:.2%})")

    if not obs:
        return "Not enough data to generate observations."
    return "\n".join(obs)


# ---------------------------------------------------------------------------
# Main orchestrator
# ---------------------------------------------------------------------------

def load_previous_results(output_dir):
    path = os.path.join(output_dir, "results.json")
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return None


def autotune(config_path, output_dir, max_runs=None, stage="all", resume=False):
    with open(config_path) as f:
        base_config = yaml.safe_load(f)

    os.makedirs(output_dir, exist_ok=True)

    if resume:
        print("  Resume mode: completed runs with matching configs will be skipped.")

    all_results = []
    baseline_result = None
    pretrained_result = None
    runs_done = 0

    def budget_ok():
        return max_runs is None or runs_done < max_runs

    # --- Pre-stage: Pretrained baseline eval (no training) ---
    if stage in ("all", "baseline"):
        print("\n" + "=" * 60)
        print("PRE-STAGE: Pretrained model evaluation (no finetuning)")
        print("=" * 60)
        pretrained_result = run_pretrained_eval(base_config, output_dir, resume=resume)

    # --- Stage 0: Baseline ---
    if stage in ("all", "baseline") and budget_ok():
        print("\n" + "=" * 60)
        print("STAGE 0: Baseline")
        print("=" * 60)
        variants = generate_baseline(base_config)
        for name, cfg in variants:
            if not budget_ok():
                break
            result = run_experiment(name, cfg, output_dir, resume=resume)
            all_results.append(result)
            if name == "baseline":
                baseline_result = result
            runs_done += 1

    # --- Stage 1: LR x Epochs ---
    if stage in ("all", "sweep1") and budget_ok():
        print("\n" + "=" * 60)
        print("STAGE 1: Learning Rate x Epochs sweep")
        print("=" * 60)
        variants = generate_sweep1(base_config)
        for name, cfg in variants:
            if not budget_ok():
                break
            result = run_experiment(name, cfg, output_dir, resume=resume)
            all_results.append(result)
            runs_done += 1

    # --- Stage 2: LoRA rank x Template on best 2 from sweep1 ---
    if stage in ("all", "sweep2") and budget_ok():
        print("\n" + "=" * 60)
        print("STAGE 2: LoRA rank x Template sweep (on top 2 from sweep 1)")
        print("=" * 60)

        # Determine top configs: from current run or from previous results file
        sweep1_results = [r for r in all_results if r["name"].startswith("sweep1_")]
        if not sweep1_results:
            prev = load_previous_results(output_dir)
            if prev:
                sweep1_results = [r for r in prev.get("runs", []) if r["name"].startswith("sweep1_")]
                if not baseline_result and prev.get("baseline"):
                    baseline_result = prev["baseline"]

        if not sweep1_results:
            print("WARNING: No sweep1 results available; skipping sweep2.")
        else:
            params = _get_autotune_params(base_config)
            top_configs = pick_top_n(sweep1_results, n=params["top_n"])
            if not top_configs:
                print("WARNING: No successful sweep1 runs; skipping sweep2.")
            else:
                variants = generate_sweep2(base_config, top_configs)
                for name, cfg in variants:
                    if not budget_ok():
                        break
                    result = run_experiment(name, cfg, output_dir, resume=resume)
                    all_results.append(result)
                    runs_done += 1

    # --- Summary ---
    if not all_results:
        print("No experiments were run.")
        return

    if baseline_result is None:
        baselines = [r for r in all_results if r["name"] == "baseline"]
        baseline_result = baselines[0] if baselines else all_results[0]

    generate_summary(all_results, baseline_result, output_dir,
                     pretrained_result=pretrained_result)

    best = rank_results([r for r in all_results if r["status"] == "ok"])
    if best:
        print(f"\nBest run: {best[0]['name']} — accuracy {_accuracy(best[0]):.2%}")
    print(f"Total runs: {runs_done}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Autotune: sweep training configs, eval each, rank results.",
    )
    parser.add_argument(
        "--config", type=str, default="configs/default.yaml",
        help="Base configuration YAML file",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Output directory for all runs and summary (default: runs/autotune_<timestamp>)",
    )
    parser.add_argument(
        "--max_runs", type=int, default=None,
        help="Maximum number of experiment runs (default: unlimited)",
    )
    parser.add_argument(
        "--stage", type=str, default="all",
        choices=["all", "baseline", "sweep1", "sweep2"],
        help="Which stage(s) to run (default: all)",
    )
    parser.add_argument(
        "--resume", action="store_true",
        help="Skip runs that already completed with a matching config",
    )
    args = parser.parse_args()

    if args.output is None:
        args.output = os.path.join(
            "runs", f"autotune_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        )

    print(f"Autotune starting")
    print(f"  Config:  {args.config}")
    print(f"  Output:  {args.output}")
    print(f"  Stage:   {args.stage}")
    print(f"  Max runs: {args.max_runs or 'unlimited'}")
    print(f"  Resume:  {args.resume}")

    autotune(args.config, args.output, max_runs=args.max_runs, stage=args.stage, resume=args.resume)


if __name__ == "__main__":
    main()
