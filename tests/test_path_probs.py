"""Tests for path probability utilities and calibration functions."""

import numpy as np
import pytest
import torch
from ddtree_ssd.tree import DraftNode, DraftTree, VerificationOutcome
from ddtree_ssd.path_probs import (
    calibration_data,
    compute_top_k_coverage,
    match_outcome,
    normalised_path_probs,
    path_prob_distribution,
    rank_of_actual_outcome,
    top_k_predicted_outcomes,
)


def _tree_with_leaves(log_probs: dict) -> DraftTree:
    """Build a flat tree (root + one leaf per entry in log_probs)."""
    nodes = [DraftNode(node_id=0, token_id=0, position=0, log_prob=0.0, parent_id=None, children=[])]
    for i, (leaf_id, lp) in enumerate(log_probs.items(), start=1):
        child = DraftNode(
            node_id=i,
            token_id=i * 10,
            position=1,
            log_prob=lp,
            parent_id=0,
            children=[],
        )
        nodes[0].children.append(i)
        nodes.append(child)

    path_log_probs = {i: lp for i, (leaf_id, lp) in enumerate(log_probs.items(), start=1)}
    ranked = sorted(path_log_probs.keys(), key=lambda k: path_log_probs[k], reverse=True)
    tree = DraftTree(nodes=nodes, root_id=0, path_log_probs=path_log_probs, ranked_leaves=ranked)
    tree.build_verify_tensors(context_len=0)
    return tree


def _simple_tree_with_two_levels() -> DraftTree:
    """
    root → A(node 1, token 10) → C(node 3, token 30)
         ↘ B(node 2, token 20)
    """
    nodes = [
        DraftNode(node_id=0, token_id=5,  position=0, log_prob=0.0,  parent_id=None, children=[1, 2]),
        DraftNode(node_id=1, token_id=10, position=1, log_prob=-0.5, parent_id=0,    children=[3]),
        DraftNode(node_id=2, token_id=20, position=1, log_prob=-1.5, parent_id=0,    children=[]),
        DraftNode(node_id=3, token_id=30, position=2, log_prob=-0.3, parent_id=1,    children=[]),
    ]
    path_log_probs = {2: -1.5, 3: -0.8}
    ranked = [3, 2]
    tree = DraftTree(nodes=nodes, root_id=0, path_log_probs=path_log_probs, ranked_leaves=ranked)
    tree.build_verify_tensors(context_len=0)
    return tree


class TestTopKPredictedOutcomes:
    def test_returns_k_outcomes(self):
        tree = _tree_with_leaves({0: -0.1, 1: -0.5, 2: -1.0})
        outcomes = top_k_predicted_outcomes(tree, k=2)
        assert len(outcomes) == 2

    def test_ranked_by_prob(self):
        tree = _tree_with_leaves({0: -0.1, 1: -0.5, 2: -1.0})
        outcomes = top_k_predicted_outcomes(tree, k=3)
        lps = [o.path_log_prob for o in outcomes]
        assert lps == sorted(lps, reverse=True)

    def test_rank_field(self):
        tree = _tree_with_leaves({0: -0.1, 1: -0.5, 2: -1.0})
        outcomes = top_k_predicted_outcomes(tree, k=3)
        assert [o.rank for o in outcomes] == [0, 1, 2]

    def test_k_larger_than_leaves_clips(self):
        tree = _tree_with_leaves({0: -0.1, 1: -0.5})
        outcomes = top_k_predicted_outcomes(tree, k=10)
        assert len(outcomes) == 2


class TestMatchOutcome:
    def _make_outcome(self, accepted_path):
        return VerificationOutcome(
            accepted_path=accepted_path, bonus_token=99, accepted_leaf=-1, num_accepted=len(accepted_path)
        )

    def test_exact_match(self):
        tree = _simple_tree_with_two_levels()
        predictions = top_k_predicted_outcomes(tree, k=2)
        # Top prediction: path through node 3 → tokens [10, 30]
        outcome = self._make_outcome([10, 30])
        matched = match_outcome(predictions, outcome)
        assert matched is not None

    def test_prefix_match(self):
        tree = _simple_tree_with_two_levels()
        predictions = top_k_predicted_outcomes(tree, k=2)
        # Accept only first token of the top path
        outcome = self._make_outcome([10])
        matched = match_outcome(predictions, outcome)
        assert matched is not None

    def test_no_match(self):
        tree = _simple_tree_with_two_levels()
        predictions = top_k_predicted_outcomes(tree, k=2)
        # Token 99 not in tree
        outcome = self._make_outcome([99])
        assert match_outcome(predictions, outcome) is None

    def test_empty_accepted_path_matches_any(self):
        tree = _simple_tree_with_two_levels()
        predictions = top_k_predicted_outcomes(tree, k=2)
        # Empty accepted path is a prefix of everything
        outcome = self._make_outcome([])
        matched = match_outcome(predictions, outcome)
        assert matched is not None


class TestPathProbDistribution:
    def test_shape(self):
        tree = _tree_with_leaves({0: -0.1, 1: -0.5, 2: -1.0})
        lps, leaf_ids = path_prob_distribution(tree)
        assert len(lps) == 3
        assert len(leaf_ids) == 3

    def test_sorted_descending(self):
        tree = _tree_with_leaves({0: -0.1, 1: -0.5, 2: -1.0})
        lps, _ = path_prob_distribution(tree)
        assert list(lps) == sorted(lps, reverse=True)


class TestNormalisedPathProbs:
    def test_sums_to_one(self):
        tree = _tree_with_leaves({0: -0.1, 1: -0.5, 2: -1.0})
        probs = normalised_path_probs(tree)
        assert abs(sum(probs.values()) - 1.0) < 1e-5

    def test_higher_log_prob_gets_higher_weight(self):
        tree = _tree_with_leaves({0: -0.1, 1: -5.0})
        probs = normalised_path_probs(tree)
        leaf_ids = sorted(probs.keys())
        lps = [tree.path_log_probs[lid] for lid in leaf_ids]
        sorted_by_lp = sorted(zip(lps, leaf_ids), reverse=True)
        assert probs[sorted_by_lp[0][1]] > probs[sorted_by_lp[1][1]]


class TestComputeTopKCoverage:
    def _make_outcome(self, tokens):
        return VerificationOutcome(
            accepted_path=tokens, bonus_token=0, accepted_leaf=-1, num_accepted=len(tokens)
        )

    def test_perfect_coverage_at_k1(self):
        tree = _simple_tree_with_two_levels()
        # Top prediction is path through node 3 → [10, 30]
        outcomes = [self._make_outcome([10, 30])]
        results = compute_top_k_coverage([tree], outcomes, k_values=[1, 2])
        assert results[1] == 1.0
        assert results[2] == 1.0

    def test_miss_at_all_k(self):
        tree = _simple_tree_with_two_levels()
        outcomes = [self._make_outcome([999])]  # not in tree
        results = compute_top_k_coverage([tree], outcomes, k_values=[1, 2])
        assert results[1] == 0.0
        assert results[2] == 0.0


class TestRankOfActualOutcome:
    def _make_outcome(self, tokens):
        return VerificationOutcome(
            accepted_path=tokens, bonus_token=0, accepted_leaf=-1, num_accepted=len(tokens)
        )

    def test_top1_returns_0(self):
        tree = _simple_tree_with_two_levels()
        # Top leaf is node 3 with path [10, 30]
        outcome = self._make_outcome([10, 30])
        rank = rank_of_actual_outcome(tree, outcome)
        assert rank == 0

    def test_second_path_returns_1(self):
        tree = _simple_tree_with_two_levels()
        # Second leaf is node 2 with path [20]
        outcome = self._make_outcome([20])
        rank = rank_of_actual_outcome(tree, outcome)
        assert rank == 1

    def test_not_found_returns_none(self):
        tree = _simple_tree_with_two_levels()
        outcome = self._make_outcome([999])
        assert rank_of_actual_outcome(tree, outcome) is None


class TestCalibrationData:
    def _make_outcome(self, tokens):
        return VerificationOutcome(
            accepted_path=tokens, bonus_token=0, accepted_leaf=-1, num_accepted=len(tokens)
        )

    def test_shape(self):
        tree = _simple_tree_with_two_levels()
        outcomes = [self._make_outcome([10, 30]), self._make_outcome([20])]
        probs, is_top1 = calibration_data([tree, tree], outcomes)
        assert probs.shape == (2,)
        assert is_top1.shape == (2,)

    def test_top1_match_flagged(self):
        tree = _simple_tree_with_two_levels()
        outcomes = [self._make_outcome([10, 30])]  # this is the top prediction
        probs, is_top1 = calibration_data([tree], outcomes)
        assert is_top1[0]

    def test_probs_in_range(self):
        tree = _simple_tree_with_two_levels()
        outcomes = [self._make_outcome([10, 30]), self._make_outcome([99])]
        probs, _ = calibration_data([tree, tree], outcomes)
        assert all(0.0 <= p <= 1.0 for p in probs)
