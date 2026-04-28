# DDTree + SSD

**DDTree + Speculative Speculative Decoding (SSD)** accelerates large language model inference by combining two ideas:

1. **DDTree** (arXiv:2604.12989) — constructs a draft token tree via best-first heap expansion over block-diffusion logits, computing a calibrated joint log-probability for every root-to-leaf path.
2. **SSD / Saguaro** (ICLR 2026) — while the target model verifies the current draft tree, the drafter *speculatively* pre-generates the next tree for the most likely verification outcomes, hiding draft latency behind target latency.

The contribution here is replacing SSD's EAGLE-style heuristic outcome predictor with DDTree's principled path-probability ranking, giving a stronger theoretical grounding and measurably better hit rates at equal fan-out *k*.

```
                       time →
  Target process:  [verify T_k ──────────] [verify T_{k+1} ──────────]
  Draft  process:      [predraft T_{k+1}]       [predraft T_{k+2}]
```

Losslessness is preserved: the target model always makes the final accept/reject decision. Pre-drafting affects only latency, never the output distribution.

---

## Repository layout

```
src/ddtree_ssd/
  tree.py                  DraftTree, DraftNode, VerificationOutcome, GenerationMetrics
  builder.py               DDTreeBuilder — best-first heap construction
  path_probs.py            Path-probability ranking + calibration analytics
  outcome_predictor.py     DDTreeOutcomePredictor — stateless, with hit-rate tracking
  algorithm.py             DDTreeSSDDecoder — main generation loop
  utils/sampling.py        speculative_sample, sample_from_logits
  models/target.py         TargetModelWrapper (HuggingFace, tree-attention mask)
  models/drafter.py        DFlashDrafter (masked-diffusion or AR-ablation mode)
  distributed/async_worker.py  AsyncDraftWorker — background pre-draft thread

tests/                     54 pytest tests (tree, builder, sampling, path_probs, predictor)
analysis/calibration.py    CalibrationAnalyzer — ECE, coverage@k, rank histograms
experiments/benchmark.py   Wall-clock speedup vs autoregressive baseline
scripts/run_generation.py  CLI entry point
configs/                   YAML experiment configs
```

---

## Installation

Requires Python ≥ 3.10 and PyTorch ≥ 2.3.

```bash
pip install -e .
pip install -r requirements.txt
```

---

## Quick start

**Smoke-test with tiny random models (no GPU, no model download):**

```bash
python scripts/run_generation.py --mock
```

**Real inference:**

```bash
python scripts/run_generation.py \
  --target  Qwen/Qwen3-4B \
  --drafter Qwen/Qwen3-0.6B \
  --prompt  "Explain speculative decoding in simple terms." \
  --max-new-tokens 256 \
  --top-k 3 \
  --block-len 8
```

**Programmatic usage:**

```python
import torch
from ddtree_ssd import DDTreeSSDDecoder, DDTreeBuilder, DDTreeOutcomePredictor
from ddtree_ssd.models import TargetModelWrapper, DFlashDrafter
from transformers import AutoModelForCausalLM, AutoTokenizer

tokenizer   = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B")
target_hf   = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-4B",
                                                    torch_dtype=torch.bfloat16)
drafter_hf  = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3-0.6B",
                                                    torch_dtype=torch.bfloat16)

target    = TargetModelWrapper(target_hf, tokenizer, device="cuda")
drafter   = DFlashDrafter(drafter_hf, device="cuda")
builder   = DDTreeBuilder(node_budget=64, top_k_expand=10)
predictor = DDTreeOutcomePredictor(top_k=3)

decoder = DDTreeSSDDecoder(
    target_model=target,
    drafter=drafter,
    builder=builder,
    predictor=predictor,
    block_len=8,
    temperature=0.0,
    device="cuda",
)

input_ids = tokenizer("Once upon a time", return_tensors="pt").input_ids
output_ids, metrics = decoder.generate(input_ids, max_new_tokens=256)

print(tokenizer.decode(output_ids[0]))
print(metrics.summary())
```

---

## Running the benchmark

The benchmark evaluates on **HumanEval** (164 problems) and **MATH-500** (500 problems)
against an autoregressive Qwen3-4B baseline, matching the DFlash paper protocol.

```bash
# DFlash paper comparison (Qwen3-4B, HumanEval + MATH-500)
python -m experiments.benchmark \
  --config configs/experiment_configs/dflash_paper.yaml \
  --output results/dflash_comparison.json

# top_k ablation sweep
python -m experiments.benchmark \
  --config configs/experiment_configs/ablation_top_k.yaml \
  --output results/ablation_top_k.json
```

Output printed to stdout:

```
Dataset      k     Speedup   Accept len   Hit rate
----------------------------------------------------
humaneval    1      1.83x          3.21      71.2%
humaneval    3      2.14x          3.21      88.6%
math500      1      1.76x          2.98      68.4%
math500      3      2.08x          2.98      87.1%
```

---

## Calibration analysis

`CalibrationAnalyzer` measures how well DDTree's path probabilities predict actual verification outcomes — the central empirical claim of the paper.

```python
from analysis.calibration import CalibrationAnalyzer

analyzer = CalibrationAnalyzer()

# Inside your generation loop:
analyzer.record(tree, outcome)   # one call per decoding step

# After generation:
print(analyzer.summary())
# {'num_steps': 512, 'top_k_coverage': {1: 0.71, 3: 0.89}, 'ece': 0.043, ...}

analyzer.plot_calibration_curve(save_path="calibration.png")
analyzer.plot_coverage_vs_k(save_path="coverage_k.png")
```

---

## Tests

```bash
pytest tests/ -v
```

All 54 tests cover `DraftTree`, `DDTreeBuilder`, `speculative_sample`, path-probability utilities, and `DDTreeOutcomePredictor` without requiring a GPU or real model weights.

---

## Key hyperparameters

| Parameter | Default | Effect |
|-----------|---------|--------|
| `block_len` | 8 | Tokens per DFlash draft block |
| `node_budget` | 64 | Max tree nodes (controls tree size vs draft cost) |
| `top_k` | 3 | Pre-draft fan-out — higher k raises hit rate at extra compute cost |
| `adaptive` | False | Doubles `top_k` when path-entropy exceeds `entropy_threshold` |
| `temperature` | 0.0 | 0 = greedy; > 0 = temperature sampling |

The `top_k` vs hit-rate trade-off is the main ablation: see `configs/experiment_configs/ablation_top_k.yaml`.

---

## Algorithm overview

Each decoding step:

1. **Verify** — target model runs one forward pass over the current draft tree `T_k` with tree-masked attention.
2. **Speculative sample** — BFS top-down rejection sampling finds the deepest accepted path; a bonus token is drawn from the target distribution at that node.
3. **Cache lookup** — if the actual accepted leaf matches a pre-draft prediction, the pre-generated `T_{k+1}` is used directly (cache hit, zero additional draft latency).
4. **Fallback** — on cache miss, `T_{k+1}` is generated fresh from the correct context.
5. **Pre-draft** — DDTree path-probability ranking selects the top-`k` most likely next outcomes; the drafter pre-generates one tree per prediction (conditioned on stale target hidden states from step `k-1`).

Steps 1 and 5 overlap in time via `AsyncDraftWorker`.

---

## Citation

If you use this code, please cite the DDTree paper and the SSD / Saguaro paper.
