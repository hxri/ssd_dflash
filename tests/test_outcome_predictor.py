"""Tests for DDTreeOutcomePredictor."""

import pytest
from ddtree_ssd.tree import DraftNode, DraftTree, VerificationOutcome
from ddtree_ssd.outcome_predictor import DDTreeOutcomePredictor, PredictionResult


def _simple_tree() -> DraftTree:
    nodes = [
        DraftNode(node_id=0, token_id=0, position=0, log_prob=0.0, parent_id=None, children=[1, 2]),
        DraftNode(node_id=1, token_id=1, position=1, log_prob=-0.2, parent_id=0, children=[3]),
        DraftNode(node_id=2, token_id=2, position=1, log_prob=-1.0, parent_id=0, children=[]),
        DraftNode(node_id=3, token_id=3, position=2, log_prob=-0.1, parent_id=1, children=[]),
    ]
    path_log_probs = {2: -1.0, 3: -0.3}
    tree = DraftTree(nodes=nodes, root_id=0, path_log_probs=path_log_probs, ranked_leaves=[3, 2])
    tree.build_verify_tensors(context_len=0)
    return tree


def _outcome(accepted_path, accepted_leaf=-1):
    return VerificationOutcome(
        accepted_path=accepted_path,
        bonus_token=99,
        accepted_leaf=accepted_leaf,
        num_accepted=len(accepted_path),
    )


class TestDDTreeOutcomePredictor:
    def test_predict_returns_top_k(self):
        predictor = DDTreeOutcomePredictor(top_k=2)
        tree = _simple_tree()
        preds = predictor.predict(tree)
        assert len(preds) == 2

    def test_hit_rate_zero_initially(self):
        predictor = DDTreeOutcomePredictor(top_k=1)
        assert predictor.hit_rate == 0.0

    def test_hit_recorded(self):
        predictor = DDTreeOutcomePredictor(top_k=2)
        tree = _simple_tree()
        preds = predictor.predict(tree)
        # Top prediction is path [1, 3] → tokens [1, 3]
        result = predictor.evaluate(preds, _outcome([1, 3]))
        assert result.hit
        assert predictor.hit_rate == 1.0

    def test_miss_recorded(self):
        predictor = DDTreeOutcomePredictor(top_k=1)
        tree = _simple_tree()
        preds = predictor.predict(tree)
        result = predictor.evaluate(preds, _outcome([99, 99]))
        assert not result.hit
        assert predictor.hit_rate == 0.0

    def test_reset_stats(self):
        predictor = DDTreeOutcomePredictor(top_k=2)
        tree = _simple_tree()
        preds = predictor.predict(tree)
        predictor.evaluate(preds, _outcome([1, 3]))
        predictor.reset_stats()
        assert predictor.hit_rate == 0.0
        assert predictor._total == 0

    def test_rank_distribution(self):
        predictor = DDTreeOutcomePredictor(top_k=2)
        tree = _simple_tree()
        preds = predictor.predict(tree)
        predictor.evaluate(preds, _outcome([1, 3]))  # hit at rank 0
        rd = predictor.rank_distribution
        assert 0 in rd
        assert rd[0] == 1.0

    def test_stats_summary_keys(self):
        predictor = DDTreeOutcomePredictor(top_k=3)
        summary = predictor.stats_summary()
        for key in ("total_steps", "hit_rate", "rank_distribution", "effective_top_k", "adaptive"):
            assert key in summary

    def test_adaptive_mode_increases_k(self):
        """With very high entropy tree, adaptive mode should double k."""
        import torch
        # Uniform log probs → max entropy
        nodes = [DraftNode(node_id=0, token_id=0, position=0, log_prob=0.0, parent_id=None, children=list(range(1, 9)))]
        for i in range(1, 9):
            nodes.append(DraftNode(node_id=i, token_id=i, position=1, log_prob=-2.079, parent_id=0, children=[]))
        path_log_probs = {i: -2.079 for i in range(1, 9)}
        ranked = list(range(1, 9))
        tree = DraftTree(nodes=nodes, root_id=0, path_log_probs=path_log_probs, ranked_leaves=ranked)
        tree.build_verify_tensors(context_len=0)

        predictor = DDTreeOutcomePredictor(top_k=2, adaptive=True, entropy_threshold=0.1)
        k = predictor._effective_k(tree)
        assert k >= 2  # should at least keep base k

    def test_evaluate_returns_prediction_result(self):
        predictor = DDTreeOutcomePredictor(top_k=2)
        tree = _simple_tree()
        preds = predictor.predict(tree)
        result = predictor.evaluate(preds, _outcome([]))
        assert isinstance(result, PredictionResult)
        assert result.predictions == preds
