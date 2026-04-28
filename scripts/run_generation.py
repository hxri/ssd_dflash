"""
CLI script: generate text with DDTree+SSD and print metrics.

Usage:
    python scripts/run_generation.py \
        --target meta-llama/Llama-3.1-8B-Instruct \
        --drafter meta-llama/Llama-3.2-1B-Instruct \
        --prompt "Explain speculative decoding in simple terms." \
        --max-new-tokens 256 \
        --top-k 3 \
        --block-len 8

For a quick smoke-test without real models:
    python scripts/run_generation.py --mock
"""

from __future__ import annotations
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _parse_args():
    p = argparse.ArgumentParser(description="DDTree+SSD text generation")
    p.add_argument("--target",        default="Qwen/Qwen3-4B")
    p.add_argument("--drafter",       default="Qwen/Qwen3-0.6B")
    p.add_argument("--prompt",        default="Once upon a time")
    p.add_argument("--max-new-tokens", type=int, default=128)
    p.add_argument("--top-k",         type=int, default=3)
    p.add_argument("--block-len",     type=int, default=8)
    p.add_argument("--node-budget",   type=int, default=64)
    p.add_argument("--temperature",   type=float, default=0.0)
    p.add_argument("--device",        default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--adaptive",      action="store_true")
    p.add_argument("--mock",          action="store_true", help="Use tiny random models for smoke-test")
    gpu_group = p.add_mutually_exclusive_group()
    gpu_group.add_argument("--multi-gpu", dest="multi_gpu", action="store_true", default=False,
                           help="Load target with device_map='auto' across all visible GPUs")
    gpu_group.add_argument("--single-gpu", dest="multi_gpu", action="store_false",
                           help="Force single-GPU mode (default)")
    return p.parse_args()


def _build_mock_models(device: str):
    """Build tiny random transformer models for smoke-testing the pipeline."""
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    vocab = 256
    cfg_dict = {
        "model_type": "gpt2",
        "vocab_size": vocab,
        "n_positions": 128,
        "n_embd": 64,
        "n_layer": 2,
        "n_head": 2,
    }
    from transformers import GPT2Config, GPT2LMHeadModel
    config = GPT2Config(**{k: v for k, v in cfg_dict.items() if k != "model_type"})
    target_hf = GPT2LMHeadModel(config)
    drafter_hf = GPT2LMHeadModel(config)

    from transformers import GPT2Tokenizer
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token

    return target_hf, drafter_hf, tokenizer


def main():
    args = _parse_args()
    device = args.device

    if args.mock:
        print("[mock mode] Building tiny random models for smoke-test...")
        target_hf, drafter_hf, tokenizer = _build_mock_models(device)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print(f"Loading target: {args.target}  (multi_gpu={args.multi_gpu})")
        tokenizer = AutoTokenizer.from_pretrained(args.target)
        if args.multi_gpu:
            target_hf = AutoModelForCausalLM.from_pretrained(
                args.target, torch_dtype=torch.bfloat16, device_map="auto"
            )
        else:
            target_hf = AutoModelForCausalLM.from_pretrained(
                args.target, torch_dtype=torch.bfloat16
            ).to(device)
        print(f"Loading drafter: {args.drafter}")
        drafter_hf = AutoModelForCausalLM.from_pretrained(
            args.drafter, torch_dtype=torch.bfloat16
        ).to(device)

    from ddtree_ssd.models import TargetModelWrapper, DFlashDrafter
    from ddtree_ssd.builder import DDTreeBuilder
    from ddtree_ssd.outcome_predictor import DDTreeOutcomePredictor
    from ddtree_ssd.algorithm import DDTreeSSDDecoder

    target = TargetModelWrapper(target_hf, tokenizer, device=device)
    drafter = DFlashDrafter(drafter_hf, device=device)
    builder = DDTreeBuilder(node_budget=args.node_budget, top_k_expand=10)
    predictor = DDTreeOutcomePredictor(top_k=args.top_k, adaptive=args.adaptive)
    decoder = DDTreeSSDDecoder(
        target_model=target,
        drafter=drafter,
        builder=builder,
        predictor=predictor,
        block_len=args.block_len,
        temperature=args.temperature,
        device=device,
    )

    input_ids = tokenizer(args.prompt, return_tensors="pt").input_ids
    print(f"\nPrompt: {args.prompt!r}")
    print(f"Generating up to {args.max_new_tokens} tokens...\n")

    output_ids, metrics = decoder.generate(input_ids, max_new_tokens=args.max_new_tokens)
    generated = output_ids[0, input_ids.shape[1]:]
    text = tokenizer.decode(generated, skip_special_tokens=True)

    print("=" * 60)
    print(text)
    print("=" * 60)
    print("\nMetrics:")
    for k, v in metrics.summary().items():
        print(f"  {k:30s}: {v:.4f}" if isinstance(v, float) else f"  {k:30s}: {v}")


if __name__ == "__main__":
    main()
