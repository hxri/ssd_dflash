"""
Calibration analysis for DDTree path-probability predictions.

The central research claim of DDTree+SSD is that DFlash's per-path joint
log-probabilities are well-calibrated as predictors of which path the target
model will accept.  This module provides tools to measure and visualise that
calibration empirically.

Usage:
    analyzer = CalibrationAnalyzer()
    # During or after generation, feed trees and outcomes:
    analyzer.record(tree, outcome)
    # Evaluate:
    print(analyzer.summary())
    # Plot:
    analyzer.plot_calibration_curve(save_path="calibration.png")
    analyzer.plot_rank_histogram(save_path="rank_hist.png")
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np

from ddtree_ssd.path_probs import (
    calibration_data,
    compute_top_k_coverage,
    normalised_path_probs,
    rank_of_actual_outcome,
)
from ddtree_ssd.tree import DraftTree, VerificationOutcome


class CalibrationAnalyzer:
    """
    Accumulates (tree, outcome) pairs and computes calibration statistics.

    Call record() after each verification step, then call summary() or any
    plot_*() method after generation completes.
    """

    def __init__(self) -> None:
        self._trees: List[DraftTree] = []
        self._outcomes: List[VerificationOutcome] = []

    def record(self, tree: DraftTree, outcome: VerificationOutcome) -> None:
        self._trees.append(tree)
        self._outcomes.append(outcome)

    @property
    def num_steps(self) -> int:
        return len(self._trees)

    def top_k_coverage(self, k_values: Optional[List[int]] = None) -> Dict[int, float]:
        if k_values is None:
            k_values = [1, 2, 3, 5]
        return compute_top_k_coverage(self._trees, self._outcomes, k_values)

    def rank_histogram(self) -> Dict[int, int]:
        """
        Histogram of the rank of the actual accepted path among all leaves.
        rank=0 means the top prediction was correct.
        rank=None means the path wasn't found (not in ranked_leaves).
        """
        hist: Dict[int, int] = {}
        for tree, outcome in zip(self._trees, self._outcomes):
            rank = rank_of_actual_outcome(tree, outcome)
            key = rank if rank is not None else -1
            hist[key] = hist.get(key, 0) + 1
        return hist

    def mean_acceptance_length(self) -> float:
        if not self._outcomes:
            return 0.0
        return np.mean([o.num_accepted for o in self._outcomes])

    def calibration_curve(self, n_bins: int = 10) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute binned calibration: for each bin of predicted probability,
        what fraction of steps was the top-1 prediction actually correct?

        Returns:
            bin_centers:   [n_bins] predicted probability midpoints
            empirical_acc: [n_bins] fraction of steps that were correct in each bin
            counts:        [n_bins] number of samples per bin
        """
        pred_probs, is_top1 = calibration_data(self._trees, self._outcomes)

        bin_edges = np.linspace(0, 1, n_bins + 1)
        bin_centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        empirical_acc = np.zeros(n_bins)
        counts = np.zeros(n_bins, dtype=int)

        for b in range(n_bins):
            lo, hi = bin_edges[b], bin_edges[b + 1]
            mask = (pred_probs >= lo) & (pred_probs < hi)
            counts[b] = mask.sum()
            if counts[b] > 0:
                empirical_acc[b] = is_top1[mask].mean()

        return bin_centers, empirical_acc, counts

    def expected_calibration_error(self, n_bins: int = 10) -> float:
        """
        Expected Calibration Error (ECE): weighted average deviation from perfect
        calibration.  Lower is better; 0 = perfectly calibrated.
        """
        centers, emp, counts = self.calibration_curve(n_bins=n_bins)
        total = counts.sum()
        if total == 0:
            return 0.0
        ece = np.sum(counts * np.abs(emp - centers)) / total
        return float(ece)

    def summary(self) -> dict:
        coverage = self.top_k_coverage()
        return {
            "num_steps": self.num_steps,
            "mean_acceptance_length": self.mean_acceptance_length(),
            "top_k_coverage": coverage,
            "ece": self.expected_calibration_error(),
            "rank_histogram": self.rank_histogram(),
        }

    def plot_calibration_curve(self, save_path: Optional[str] = None) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed; skipping plot")
            return

        centers, emp, counts = self.calibration_curve()
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
        ax.bar(centers, emp, width=0.09, alpha=0.6, label="DDTree calibration")
        ax.set_xlabel("Predicted probability (path rank 1)")
        ax.set_ylabel("Empirical accuracy")
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.legend()
        ax.set_title(f"DDTree path-prob calibration  (ECE={self.expected_calibration_error():.3f})")
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        else:
            plt.show()
        plt.close(fig)

    def plot_rank_histogram(self, save_path: Optional[str] = None) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed; skipping plot")
            return

        hist = self.rank_histogram()
        ranks = sorted(k for k in hist if k >= 0)
        freqs = [hist[r] / self.num_steps for r in ranks]

        fig, ax = plt.subplots(figsize=(6, 3))
        ax.bar(ranks, freqs, color="steelblue")
        ax.set_xlabel("Rank of actual accepted path")
        ax.set_ylabel("Fraction of steps")
        ax.set_title("DDTree prediction rank distribution")
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        else:
            plt.show()
        plt.close(fig)

    def plot_coverage_vs_k(self, k_max: int = 8, save_path: Optional[str] = None) -> None:
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("matplotlib not installed; skipping plot")
            return

        k_values = list(range(1, k_max + 1))
        coverage = self.top_k_coverage(k_values)

        fig, ax = plt.subplots(figsize=(6, 3))
        ax.plot(k_values, [coverage[k] for k in k_values], marker="o")
        ax.set_xlabel("k (number of pre-drafted outcomes)")
        ax.set_ylabel("Hit rate")
        ax.set_ylim(0, 1)
        ax.set_title("DDTree+SSD coverage vs pre-draft fan-out k")
        ax.grid(True, alpha=0.3)
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
        else:
            plt.show()
        plt.close(fig)
