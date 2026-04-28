"""
SSD outcome prediction using DDTree path probabilities.

The SSD paper (ICLR 2026) uses EAGLE heuristics to predict which verification
outcome will occur, then pre-drafts for that outcome. This module replaces
the heuristic with DDTree's principled joint-probability ranking.

The predictor is stateless — it computes predictions from a tree and nothing
else. Stateful components (KV caches, stale hidden states) are in the workers.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Optional, Tuple
import logging

import torch

from .path_probs import match_outcome, top_k_predicted_outcomes
from .tree import DraftTree, PredictedOutcome, VerificationOutcome

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    """Output of the outcome predictor for one decoding step."""
    predictions: List[PredictedOutcome]        # ranked top-k predictions
    matched: Optional[PredictedOutcome]        # None until outcome is known
    hit: bool = False
    hit_rank: Optional[int] = None             # which prediction was correct


class DDTreeOutcomePredictor:
    """
    Wraps the path-probability outcome prediction logic with hit-rate tracking.

    Args:
        top_k: Number of candidate outcomes to predict per step.
               Directly controls the SSD pre-draft fan-out (and hardware cost).
               Recommended: start with top_k=3 and ablate.
        adaptive: If True, dynamically adjust top_k based on observed entropy
                  of the path distribution (high entropy → more predictions needed).
        entropy_threshold: Entropy level (nats) above which top_k is doubled.
                           Only used when adaptive=True.
    """

    def __init__(
        self,
        top_k: int = 3,
        adaptive: bool = False,
        entropy_threshold: float = 2.0,
    ) -> None:
        self.base_top_k = top_k
        self.adaptive = adaptive
        self.entropy_threshold = entropy_threshold

        self._total = 0
        self._hits = 0
        self._rank_histogram: List[int] = []

    def predict(self, tree: DraftTree) -> List[PredictedOutcome]:
        """
        Given a completed DraftTree, return top-k predicted verification outcomes.

        The predictions are ordered by joint log-probability (highest first).
        Each prediction defines:
          - which tokens the target model is predicted to accept
          - the anchor token for the next draft block
        """
        k = self._effective_k(tree)
        return top_k_predicted_outcomes(tree, k=k)

    def evaluate(
        self,
        predictions: List[PredictedOutcome],
        actual: VerificationOutcome,
    ) -> PredictionResult:
        """
        Called after verification completes. Records metrics and returns result.
        """
        self._total += 1
        matched = match_outcome(predictions, actual)
        hit = matched is not None

        if hit:
            self._hits += 1
            self._rank_histogram.append(matched.rank)
        else:
            self._rank_histogram.append(-1)

        return PredictionResult(
            predictions=predictions,
            matched=matched,
            hit=hit,
            hit_rank=matched.rank if hit else None,
        )

    @property
    def hit_rate(self) -> float:
        return self._hits / self._total if self._total > 0 else 0.0

    @property
    def rank_distribution(self) -> dict:
        """Fraction of hits at each rank (useful for choosing top_k)."""
        from collections import Counter
        counts = Counter(r for r in self._rank_histogram if r >= 0)
        total = self._total
        return {rank: count / total for rank, count in sorted(counts.items())}

    def reset_stats(self) -> None:
        self._total = 0
        self._hits = 0
        self._rank_histogram = []

    def _effective_k(self, tree: DraftTree) -> int:
        if not self.adaptive:
            return self.base_top_k

        # Compute entropy of the normalised path distribution
        import numpy as np
        from .path_probs import path_prob_distribution
        import torch, torch.nn.functional as F

        log_probs, _ = path_prob_distribution(tree)
        if len(log_probs) == 0:
            return self.base_top_k
        lp_t = torch.tensor(log_probs, dtype=torch.float32)
        probs = F.softmax(lp_t, dim=0)
        entropy = -(probs * torch.log(probs + 1e-12)).sum().item()

        if entropy > self.entropy_threshold:
            return min(self.base_top_k * 2, len(tree.ranked_leaves))
        return self.base_top_k

    def stats_summary(self) -> dict:
        return {
            "total_steps": self._total,
            "hit_rate": self.hit_rate,
            "rank_distribution": self.rank_distribution,
            "effective_top_k": self.base_top_k,
            "adaptive": self.adaptive,
        }
