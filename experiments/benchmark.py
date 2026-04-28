"""
Throughput benchmark for DDTree+SSD — DFlash paper comparison protocol.

Evaluates wall-clock speedup vs autoregressive on HumanEval and MATH-500,
using Qwen3-4B as the target model (greedy, non-thinking mode).

Usage:
    python -m experiments.benchmark \
        --config configs/experiment_configs/dflash_paper.yaml \
        --output results/dflash_comparison.json
"""

from __future__ import annotations
import argparse
import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

DTYPE_MAP = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}

# ── dataset loaders ────────────────────────────────────────────────────────────

def _format_code_prompt(tokenizer, raw_prompt: str, thinking_mode: bool) -> str:
    """
    HumanEval: the raw prompt is already a Python function stub with docstring.
    Wrap in Qwen3 chat template asking for a completion.
    """
    user_msg = (
        "Complete the following Python function. "
        "Return only the completed function body, no explanation.\n\n"
        f"```python\n{raw_prompt}\n```"
    )
    messages = [{"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        # Qwen3: enable_thinking=False suppresses <think> tokens for speed benchmarks
        enable_thinking=thinking_mode,
    )


def _format_math_prompt(tokenizer, problem: str, thinking_mode: bool) -> str:
    """
    MATH-500: wrap the problem in a chat message asking for a boxed answer.
    """
    user_msg = (
        "Solve the following math problem. "
        "Put your final answer inside \\boxed{}.\n\n"
        f"{problem}"
    )
    messages = [{"role": "user", "content": user_msg}]
    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=thinking_mode,
    )


def load_humaneval(tokenizer, num_problems: int, thinking_mode: bool) -> List[torch.Tensor]:
    from datasets import load_dataset

    ds = load_dataset("openai/openai_humaneval", split="test")
    prompts = []
    for sample in ds:
        text = _format_code_prompt(tokenizer, sample["prompt"], thinking_mode)
        ids = tokenizer(text, return_tensors="pt").input_ids
        prompts.append(ids)
        if len(prompts) >= num_problems:
            break
    return prompts


def load_math500(tokenizer, num_problems: int, thinking_mode: bool) -> List[torch.Tensor]:
    from datasets import load_dataset

    # hendrycks/competition_math test split has 5000 problems;
    # we take the first `num_problems` (500 for MATH-500).
    ds = load_dataset("hendrycks/competition_math", split="test", streaming=True)
    prompts = []
    for sample in ds:
        text = _format_math_prompt(tokenizer, sample["problem"], thinking_mode)
        ids = tokenizer(text, return_tensors="pt").input_ids
        prompts.append(ids)
        if len(prompts) >= num_problems:
            break
    return prompts


LOADERS = {
    "humaneval": load_humaneval,
    "math500":   load_math500,
}

# ── generation runners ─────────────────────────────────────────────────────────

def run_autoregressive(model, tokenizer, prompts: List[torch.Tensor],
                       max_new_tokens: int, device: str) -> List[dict]:
    results = []
    for ids in prompts:
        ids = ids.to(device)
        t0 = time.perf_counter()
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
        dt = time.perf_counter() - t0
        n_gen = out.shape[1] - ids.shape[1]
        results.append({"tokens": n_gen, "time_s": dt, "tok_per_s": n_gen / max(dt, 1e-9)})
    return results


def run_ddtree_ssd(decoder, prompts: List[torch.Tensor],
                   max_new_tokens: int) -> List[dict]:
    results = []
    for ids in prompts:
        t0 = time.perf_counter()
        _, metrics = decoder.generate(ids, max_new_tokens=max_new_tokens)
        dt = time.perf_counter() - t0
        row = metrics.summary()
        row["time_s"] = dt
        row["tok_per_s"] = metrics.total_tokens / max(dt, 1e-9)
        results.append(row)
    return results


def aggregate(results: List[dict]) -> dict:
    import numpy as np
    keys = [k for k in results[0] if isinstance(results[0][k], (int, float))]
    return {k: float(np.mean([r[k] for r in results])) for k in keys}


# ── config helpers ─────────────────────────────────────────────────────────────

def _load_config(path: str) -> dict:
    """Load YAML config; resolve 'extends' by merging parent first."""
    with open(path) as f:
        cfg = yaml.safe_load(f)
    if "extends" in cfg:
        parent_path = Path(path).parent.parent.parent / cfg.pop("extends")
        with open(parent_path) as f:
            parent = yaml.safe_load(f)
        parent.update(cfg)
        cfg = parent
    return cfg


def _dtype(cfg: dict) -> torch.dtype:
    return DTYPE_MAP.get(cfg.get("dtype", "bfloat16"), torch.bfloat16)


def _load_model(model_name: str, dtype: torch.dtype, device: str, multi_gpu: bool):
    """
    Load a HuggingFace causal-LM onto the right device(s).

    single-GPU: plain .to(device) so TargetModelWrapper can also call .to() safely.
    multi-GPU:  device_map="auto" distributes layers; TargetModelWrapper detects
                hf_device_map and skips the redundant .to() call.
    """
    from transformers import AutoModelForCausalLM

    if multi_gpu:
        return AutoModelForCausalLM.from_pretrained(
            model_name, torch_dtype=dtype, device_map="auto"
        )
    return AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype
    ).to(device)


# ── main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", default="results/benchmark.json")
    gpu_group = parser.add_mutually_exclusive_group()
    gpu_group.add_argument("--multi-gpu", dest="multi_gpu", action="store_true",
                           default=None, help="Force device_map='auto' across all visible GPUs")
    gpu_group.add_argument("--single-gpu", dest="multi_gpu", action="store_false",
                           help="Force single-GPU mode even on multi-GPU machines")
    args = parser.parse_args()

    cfg = _load_config(args.config)
    device = cfg.get("device", "cuda" if torch.cuda.is_available() else "cpu")
    dtype = _dtype(cfg)
    thinking_mode = cfg.get("thinking_mode", False)
    top_k_sweep = cfg.get("top_k_sweep", [cfg.get("top_k", 3)])
    # CLI flag > config file > auto-detect
    if args.multi_gpu is not None:
        multi_gpu = args.multi_gpu
    else:
        multi_gpu = cfg.get("multi_gpu", torch.cuda.device_count() > 1)

    from transformers import AutoTokenizer
    from ddtree_ssd.models import TargetModelWrapper, DFlashDrafter
    from ddtree_ssd.builder import DDTreeBuilder
    from ddtree_ssd.outcome_predictor import DDTreeOutcomePredictor
    from ddtree_ssd.algorithm import DDTreeSSDDecoder

    print(f"GPUs available: {torch.cuda.device_count()}  |  multi_gpu={multi_gpu}")
    print(f"Loading target: {cfg['target_model']}")
    tokenizer = AutoTokenizer.from_pretrained(cfg["target_model"])
    target_hf = _load_model(cfg["target_model"], dtype, device, multi_gpu)

    print(f"Loading drafter: {cfg['drafter_model']}")
    drafter_hf = _load_model(cfg["drafter_model"], dtype, device, multi_gpu=False)

    target  = TargetModelWrapper(target_hf, tokenizer, device=device)
    drafter = DFlashDrafter(drafter_hf, device=device)
    builder = DDTreeBuilder(
        node_budget=cfg.get("node_budget", 64),
        top_k_expand=cfg.get("top_k_expand", 10),
    )

    datasets_cfg: Dict[str, dict] = cfg.get("datasets", {})
    all_results = {}

    for ds_name, ds_cfg in datasets_cfg.items():
        loader = LOADERS.get(ds_name)
        if loader is None:
            print(f"Unknown dataset '{ds_name}', skipping.")
            continue

        num = ds_cfg["num_problems"]
        max_new = ds_cfg["max_new_tokens"]
        print(f"\n{'='*60}")
        print(f"Dataset: {ds_name.upper()}  ({num} problems, max {max_new} tokens)")
        print(f"{'='*60}")

        prompts = loader(tokenizer, num, thinking_mode)
        print(f"Loaded {len(prompts)} prompts.")

        # ── autoregressive baseline ──
        print("Running autoregressive baseline...")
        ar_results = run_autoregressive(target_hf, tokenizer, prompts, max_new, device)
        ar_agg = aggregate(ar_results)
        print(f"  AR throughput: {ar_agg['tok_per_s']:.1f} tok/s")

        # ── DDTree+SSD sweep over top_k ──
        sweep_results = {}
        for k in top_k_sweep:
            predictor = DDTreeOutcomePredictor(
                top_k=k, adaptive=cfg.get("adaptive", False)
            )
            decoder = DDTreeSSDDecoder(
                target_model=target,
                drafter=drafter,
                builder=builder,
                predictor=predictor,
                block_len=cfg.get("block_len", 8),
                temperature=cfg.get("temperature", 0.0),
                device=device,
            )
            print(f"Running DDTree+SSD  k={k}...")
            ssd_results = run_ddtree_ssd(decoder, prompts, max_new)
            ssd_agg = aggregate(ssd_results)
            speedup = ssd_agg["tok_per_s"] / ar_agg["tok_per_s"]
            ssd_agg["wall_clock_speedup"] = speedup
            sweep_results[f"top_k_{k}"] = ssd_agg
            print(
                f"  k={k}: {speedup:.2f}x speedup | "
                f"accept_len={ssd_agg.get('mean_acceptance_length', 0):.2f} | "
                f"hit_rate={ssd_agg.get('hit_rate', 0):.1%}"
            )

        all_results[ds_name] = {
            "autoregressive": ar_agg,
            "ddtree_ssd": sweep_results,
        }

    output = {"config": cfg, "results": all_results}
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved to {out_path}")

    # ── summary table ──
    print("\n" + "="*60)
    print(f"{'Dataset':<12} {'k':<5} {'Speedup':>8} {'Accept len':>12} {'Hit rate':>10}")
    print("-"*60)
    for ds_name, ds_res in all_results.items():
        for k_key, ssd_agg in ds_res["ddtree_ssd"].items():
            k_val = k_key.split("_")[-1]
            print(
                f"{ds_name:<12} {k_val:<5} "
                f"{ssd_agg['wall_clock_speedup']:>7.2f}x "
                f"{ssd_agg.get('mean_acceptance_length', 0):>12.2f} "
                f"{ssd_agg.get('hit_rate', 0):>9.1%}"
            )


if __name__ == "__main__":
    main()
