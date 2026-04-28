"""
Path probability computation and analysis for the DDTree+SSD contribution.

This module is the core of the research idea: using DDTree's per-path joint
probability estimates to predict which verification outcome will occur, rather
than the heuristic prediction used in the original SSD/Saguaro paper.

Key insight: DDTree's best-first heap construction already computes joint
log-probabilities for every root-to-leaf path. These probabilities are
calibrated against the target model (since the drafter was trained to maximise
acceptance rate). We can therefore use path_log_probs[leaf] as a proxy for
P(target accepts exactly path to leaf), and rank prediction candidates accordingly.

This module also provides calibration analysis tools to measure how well the
draft path probabilities predict true verification outcomes empirically.
"""

from __future__ import annotations
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .tree import DraftTree, PredictedOutcome, VerificationOutcome


def top_k_predicted_outcomes(
    tree: DraftTree,
    k: int,
) -> List[PredictedOutcome]:
    """
    Return the top-k most probable paths as predicted verification outcomes.

    Each PredictedOutcome contains the predicted accepted token sequence and the
    anchor token for the next draft. We use the last token of the path as the
    anchor, treating the bonus token as unknown (it will be sampled by the target).

    Args:
        tree:  A fully built DraftTree with path_log_probs populated.
        k:     Number of outcomes to predict. Higher k → better hit rate but
               more pre-draft compute. Typical range: 1–5.

    Returns:
        List of PredictedOutcome sorted by probability (highest first).
    """
    top_leaves = tree.ranked_leaves[:k]
    outcomes = []
    for rank, leaf_id in enumerate(top_leaves):
        path_tokens = tree.get_path_tokens(leaf_id)
        # Exclude the root anchor (it's already committed context)
        draft_tokens = path_tokens[1:]
        outcomes.append(
            PredictedOutcome(
                leaf_id=leaf_id,
                path_tokens=draft_tokens,
                path_log_prob=tree.path_log_probs[leaf_id],
                rank=rank,
            )
        )
    return outcomes


def match_outcome(
    predicted: List[PredictedOutcome],
    actual: VerificationOutcome,
) -> Optional[PredictedOutcome]:
    """
    Check whether the actual verification outcome matches any prediction.

    Matching criterion: the actual accepted path is a prefix of (or equal to)
    one of the predicted paths. We match on accepted_path token sequence.

    Returns the matching PredictedOutcome, or None on cache miss.
    """
    actual_seq = tuple(actual.accepted_path)
    for pred in predicted:
        pred_seq = tuple(pred.path_tokens)
        # The actual accepted path is a prefix of the prediction
        # (acceptance can stop anywhere along the predicted path)
        if len(actual_seq) <= len(pred_seq) and pred_seq[:len(actual_seq)] == actual_seq:
            return pred
    return None


def path_prob_distribution(tree: DraftTree) -> Tuple[np.ndarray, np.ndarray]:
    """
    Return (log_probs, leaf_ids) arrays for all leaves, sorted descending.
    Useful for calibration analysis.
    """
    leaf_ids = np.array(tree.ranked_leaves, dtype=np.int64)
    log_probs = np.array([tree.path_log_probs[lid] for lid in leaf_ids], dtype=np.float64)
    return log_probs, leaf_ids


def normalised_path_probs(tree: DraftTree) -> Dict[int, float]:
    """
    Normalise path log-probs to a proper probability distribution over leaves.
    Returns {leaf_id: probability}.
    """
    log_probs, leaf_ids = path_prob_distribution(tree)
    log_probs_t = torch.tensor(log_probs)
    probs = F.softmax(log_probs_t, dim=0).numpy()
    return {int(lid): float(p) for lid, p in zip(leaf_ids, probs)}


def compute_top_k_coverage(
    trees: List[DraftTree],
    outcomes: List[VerificationOutcome],
    k_values: List[int],
) -> Dict[int, float]:
    """
    Compute hit rate (coverage) for each value of k across a set of steps.

    hit_rate[k] = fraction of steps where the actual outcome's accepted path
    is a prefix of one of the top-k predicted paths.

    Args:
        trees:    List of DraftTrees (one per decoding step).
        outcomes: Corresponding list of VerificationOutcomes.
        k_values: List of k values to evaluate.

    Returns:
        {k: hit_rate}
    """
    assert len(trees) == len(outcomes)
    results = {}
    for k in k_values:
        hits = 0
        for tree, outcome in zip(trees, outcomes):
            predictions = top_k_predicted_outcomes(tree, k)
            if match_outcome(predictions, outcome) is not None:
                hits += 1
        results[k] = hits / len(trees)
    return results


def rank_of_actual_outcome(
    tree: DraftTree,
    outcome: VerificationOutcome,
) -> Optional[int]:
    """
    Return the rank (0-indexed, lower = better) of the actual accepted path
    among all leaf paths sorted by probability. Returns None if the accepted
    path doesn't correspond to any leaf (shouldn't happen with a well-built tree).
    """
    actual_seq = tuple(outcome.accepted_path)
    for rank, leaf_id in enumerate(tree.ranked_leaves):
        path_tokens = tree.get_path_tokens(leaf_id)[1:]  # exclude root
        if tuple(path_tokens[:len(actual_seq)]) == actual_seq:
            return rank
    return None


def calibration_data(
    trees: List[DraftTree],
    outcomes: List[VerificationOutcome],
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute calibration curve data: predicted probability vs empirical frequency.

    For each decoding step, we record the predicted probability assigned to the
    path that was actually accepted. A well-calibrated drafter would have these
    two quantities track each other. This is the key analysis for the paper.

    Returns:
        predicted_probs: [N] array of P_draft(accepted path) at each step
        is_top1:         [N] bool array, True if the actual outcome was top-1 prediction
    """
    predicted_probs = []
    is_top1 = []

    for tree, outcome in zip(trees, outcomes):
        actual_seq = tuple(outcome.accepted_path)
        norm_probs = normalised_path_probs(tree)

        # Find which leaf (if any) corresponds to the actual accepted path
        matched_prob = 0.0
        top1_match = False
        for rank, leaf_id in enumerate(tree.ranked_leaves):
            path_tokens = tree.get_path_tokens(leaf_id)[1:]
            if tuple(path_tokens[:len(actual_seq)]) == actual_seq:
                matched_prob = norm_probs.get(leaf_id, 0.0)
                top1_match = (rank == 0)
                break

        predicted_probs.append(matched_prob)
        is_top1.append(top1_match)

    return np.array(predicted_probs), np.array(is_top1)
