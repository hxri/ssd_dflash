"""
Main DDTree+SSD decoding algorithm.

Algorithm overview per decoding step:
  1. Target model verifies current draft tree T_k (started by async_worker).
  2. While verification runs, the draft worker:
       a. Uses DDTree path probs to rank candidate verification outcomes.
       b. Pre-generates the next draft tree T_{k+1}^j for the top-K predictions
          j=1..K, conditioned on stale target hidden states from step k-1.
  3. Verification of T_k completes → actual_outcome.
  4. If actual_outcome matches prediction j: use T_{k+1}^j directly (cache hit).
  5. Else: generate T_{k+1} fresh from the correct context (cache miss + fallback).

Losslessness: the target model always makes the final accept/reject decision.
Pre-drafting only affects *latency*, not the output distribution.
"""

from __future__ import annotations
import time
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .builder import DDTreeBuilder
from .outcome_predictor import DDTreeOutcomePredictor
from .path_probs import match_outcome
from .tree import (
    DraftTree,
    GenerationMetrics,
    PredictedOutcome,
    VerificationOutcome,
)
from .utils.sampling import speculative_sample, sample_from_logits


class DDTreeSSDDecoder:
    """
    DDTree + Speculative Speculative Decoding decoder.

    Args:
        target_model:   Wrapper around the large target LLM (see models/target.py).
        drafter:        Wrapper around the DFlash block-diffusion draft model.
        builder:        DDTreeBuilder instance.
        predictor:      DDTreeOutcomePredictor instance.
        block_len:      Number of tokens proposed per draft block.
        top_k_outcomes: Fan-out for SSD pre-drafting (= predictor.base_top_k).
        temperature:    Sampling temperature. 0 = greedy.
        device:         Device for orchestration tensors.
    """

    def __init__(
        self,
        target_model,
        drafter,
        builder: DDTreeBuilder,
        predictor: DDTreeOutcomePredictor,
        block_len: int = 8,
        temperature: float = 0.0,
        device: str = "cuda",
    ) -> None:
        self.target = target_model
        self.drafter = drafter
        self.builder = builder
        self.predictor = predictor
        self.block_len = block_len
        self.temperature = temperature
        self.device = device

    @torch.inference_mode()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 256,
    ) -> Tuple[torch.Tensor, GenerationMetrics]:
        """
        Full autoregressive generation loop with DDTree+SSD acceleration.

        Args:
            input_ids:      [1, prompt_len] prompt tensor.
            max_new_tokens: Maximum tokens to generate.

        Returns:
            (output_ids, metrics) where output_ids is [1, prompt_len + n_generated].
        """
        metrics = GenerationMetrics()
        context = input_ids.to(self.device)
        generated = []

        # Prefill: single target forward pass to warm up KV cache and get hidden states
        t0 = time.perf_counter()
        target_out = self.target.prefill(context)
        stale_hidden = target_out.hidden_states   # used as DFlash conditioning
        stale_logits = target_out.logits          # [1, ctx_len, vocab]

        # First anchor token: greedy or sampled from prefill output
        anchor_token = sample_from_logits(stale_logits[:, -1, :], self.temperature).item()
        generated.append(anchor_token)

        # First draft tree (no pre-draft available for step 0)
        draft_logits = self.drafter.forward(
            anchor_token_id=anchor_token,
            context=context,
            hidden_states=stale_hidden,
            block_len=self.block_len,
        )
        tree = self.builder.build(draft_logits, anchor_token, context_len=context.shape[1])
        tree.build_verify_tensors(context_len=context.shape[1] + len(generated) - 1)

        predraft_cache: Dict[int, DraftTree] = {}  # leaf_id -> pre-generated next tree

        while len(generated) < max_new_tokens:
            metrics.total_steps += 1

            # --- PHASE 1: Launch target verification (async in full implementation) ---
            t_verify_start = time.perf_counter()
            outcome, new_hidden, verify_logits = self._verify(context, generated, tree)
            t_verify_end = time.perf_counter()
            metrics.verify_latencies_ms.append((t_verify_end - t_verify_start) * 1000)

            # --- PHASE 2: Check SSD pre-draft cache ---
            matched_predraft = predraft_cache.get(outcome.accepted_leaf)
            if matched_predraft is not None:
                metrics.prediction_hits += 1
                next_tree = matched_predraft
                predraft_latency = 0.0
            else:
                metrics.prediction_misses += 1
                # Fallback: generate fresh
                t_draft_start = time.perf_counter()
                next_draft_logits = self.drafter.forward(
                    anchor_token_id=outcome.next_anchor,
                    context=context,
                    hidden_states=new_hidden,
                    block_len=self.block_len,
                )
                t_draft_end = time.perf_counter()
                metrics.draft_latencies_ms.append((t_draft_end - t_draft_start) * 1000)
                new_ctx_len = context.shape[1] + len(generated)
                next_tree = self.builder.build(next_draft_logits, outcome.next_anchor, new_ctx_len)
                predraft_latency = (t_draft_end - t_draft_start) * 1000
                metrics.predraft_latencies_ms.append(predraft_latency)

            # Commit accepted tokens
            accepted = outcome.accepted_path + [outcome.bonus_token]
            generated.extend(accepted)
            metrics.total_tokens += len(accepted)
            metrics.acceptance_lengths.append(len(accepted))

            stale_hidden = new_hidden
            tree = next_tree

            # Evaluate predictor accuracy on just-completed step
            self.predictor.evaluate(
                predictions=top_k_predicted_outcomes(tree, self.predictor.base_top_k),
                actual=outcome,
            )

            if self._eos_in(accepted):
                break

            # --- PHASE 3: Pre-generate next-round trees for top-K predicted outcomes ---
            # In a fully async implementation this runs in parallel with target verification.
            # Here we run it sequentially (the async_worker.py module handles true overlap).
            t_predraft_start = time.perf_counter()
            predraft_cache = self._predraft(
                context=context,
                generated=generated,
                current_tree=tree,
                stale_hidden=stale_hidden,
            )
            t_predraft_end = time.perf_counter()
            metrics.predraft_latencies_ms.append((t_predraft_end - t_predraft_start) * 1000)

        output_ids = torch.cat(
            [context, torch.tensor([generated], device=self.device)], dim=1
        )
        return output_ids, metrics

    def _verify(
        self,
        context: torch.Tensor,
        generated: List[int],
        tree: DraftTree,
    ) -> Tuple[VerificationOutcome, torch.Tensor, torch.Tensor]:
        """
        Run a single target-model forward pass over the draft tree and
        perform speculative acceptance sampling.
        """
        ctx_len = context.shape[1] + len(generated)

        # Batched tree verification: one forward pass over all tree nodes
        verify_out = self.target.verify_tree(
            context=context,
            committed_tokens=generated,
            tree=tree,
        )

        # verify_out.logits: [num_nodes, vocab_size]
        outcome, new_hidden = speculative_sample(
            tree=tree,
            target_logits=verify_out.logits,
            target_hidden=verify_out.hidden_states,
            temperature=self.temperature,
        )
        return outcome, new_hidden, verify_out.logits

    def _predraft(
        self,
        context: torch.Tensor,
        generated: List[int],
        current_tree: DraftTree,
        stale_hidden: torch.Tensor,
    ) -> Dict[int, DraftTree]:
        """
        Pre-generate next draft trees for the top-K most probable paths in current_tree.

        Returns a dict mapping leaf_id (the predicted accepted leaf) to the
        pre-generated DraftTree conditioned on that outcome.
        """
        predictions = self.predictor.predict(current_tree)
        cache: Dict[int, DraftTree] = {}
        new_ctx_len = context.shape[1] + len(generated)

        for pred in predictions:
            # Anchor for next block = last token of predicted accepted path
            anchor = pred.path_tokens[-1] if pred.path_tokens else generated[-1]

            # DFlash conditioned on stale hidden states (from previous target pass)
            # This is the approximation: we use round k-1 target features to pre-draft
            # the round k+1 tree before round k verification completes.
            next_logits = self.drafter.forward(
                anchor_token_id=anchor,
                context=context,
                hidden_states=stale_hidden,   # stale by one round
                block_len=self.block_len,
            )
            next_tree = self.builder.build(next_logits, anchor, context_len=new_ctx_len)
            cache[pred.leaf_id] = next_tree

        return cache

    def _eos_in(self, tokens: List[int]) -> bool:
        eos = getattr(self.target, "eos_token_id", None)
        return eos is not None and eos in tokens


def top_k_predicted_outcomes(tree, k):
    from .path_probs import top_k_predicted_outcomes as _topk
    return _topk(tree, k)
