"""Tests for speculative_sample and sample_from_logits."""

import pytest
import torch
from ddtree_ssd.tree import DraftNode, DraftTree, VerificationOutcome
from ddtree_ssd.utils.sampling import sample_from_logits, speculative_sample


def _make_tree_and_logits(vocab: int = 10):
    """
    Two-path tree:
      root(token=5) → A(token=2, log_prob=-0.1) → C(token=4, log_prob=-0.2)
                    ↘ B(token=7, log_prob=-2.0)

    Target logits are such that:
      - At root position: strongly favour token 2 (so A is very likely accepted)
      - At A position: strongly favour token 4 (so C is very likely accepted)
    """
    import math

    nodes = [
        DraftNode(node_id=0, token_id=5,  position=0, log_prob=0.0,  parent_id=None, children=[1, 2]),
        DraftNode(node_id=1, token_id=2,  position=1, log_prob=-0.1, parent_id=0,    children=[3]),
        DraftNode(node_id=2, token_id=7,  position=1, log_prob=-2.0, parent_id=0,    children=[]),
        DraftNode(node_id=3, token_id=4,  position=2, log_prob=-0.2, parent_id=1,    children=[]),
    ]
    path_log_probs = {2: -2.0, 3: -0.3}
    ranked_leaves = [3, 2]
    tree = DraftTree(nodes=nodes, root_id=0, path_log_probs=path_log_probs, ranked_leaves=ranked_leaves)
    tree.build_verify_tensors(context_len=0)

    num_nodes = tree.num_nodes
    target_logits = torch.full((num_nodes, vocab), -10.0)

    # At root (node 0): push p_target(token=2) very high → A accepted with ~prob 1
    idx_root = tree.node_to_idx[0]
    target_logits[idx_root, 2] = 10.0   # strongly prefer token 2

    # At A (node 1): push p_target(token=4) very high → C accepted with ~prob 1
    idx_a = tree.node_to_idx[1]
    target_logits[idx_a, 4] = 10.0      # strongly prefer token 4

    # At B (node 2): doesn't matter much (B is likely rejected)
    idx_b = tree.node_to_idx[2]
    target_logits[idx_b, 0] = 5.0

    # At C (node 3): bonus token distribution
    idx_c = tree.node_to_idx[3]
    target_logits[idx_c, 9] = 5.0

    target_hidden = torch.zeros(num_nodes, 16)
    return tree, target_logits, target_hidden


class TestSampleFromLogits:
    def test_greedy(self):
        logits = torch.tensor([0.0, 0.0, 10.0, 0.0])
        token = sample_from_logits(logits, temperature=0.0)
        assert token.item() == 2

    def test_temperature_returns_valid_token(self):
        logits = torch.zeros(100)
        for _ in range(10):
            token = sample_from_logits(logits, temperature=1.0)
            assert 0 <= token.item() < 100

    def test_peaked_temperature(self):
        logits = torch.full((50,), -100.0)
        logits[7] = 100.0
        token = sample_from_logits(logits, temperature=0.5)
        assert token.item() == 7


class TestSpeculativeSample:
    def test_returns_verification_outcome_and_hidden(self):
        tree, logits, hidden = _make_tree_and_logits()
        outcome, h = speculative_sample(tree, logits, hidden, temperature=0.0)
        assert isinstance(outcome, VerificationOutcome)
        assert h.shape == (16,)

    def test_high_acceptance_path(self):
        """With very high target probability for the draft tokens, path [2,4] should be accepted."""
        accepted_counts = []
        for _ in range(20):
            tree, logits, hidden = _make_tree_and_logits()
            outcome, _ = speculative_sample(tree, logits, hidden, temperature=0.0)
            accepted_counts.append(outcome.num_accepted)
        # Most runs should accept at least 1 token (token 2)
        assert sum(c >= 1 for c in accepted_counts) >= 15

    def test_bonus_token_is_valid(self):
        tree, logits, hidden = _make_tree_and_logits(vocab=10)
        outcome, _ = speculative_sample(tree, logits, hidden, temperature=0.0)
        assert 0 <= outcome.bonus_token < 10

    def test_accepted_leaf_in_tree(self):
        tree, logits, hidden = _make_tree_and_logits()
        outcome, _ = speculative_sample(tree, logits, hidden, temperature=0.0)
        assert outcome.accepted_leaf in tree.node_to_idx

    def test_accepted_path_length_matches_num_accepted(self):
        tree, logits, hidden = _make_tree_and_logits()
        outcome, _ = speculative_sample(tree, logits, hidden, temperature=0.0)
        assert len(outcome.accepted_path) == outcome.num_accepted

    def test_rejection_scenario(self):
        """Force rejection by making target prefer a token not in the tree."""
        import math
        nodes = [
            DraftNode(node_id=0, token_id=0, position=0, log_prob=0.0, parent_id=None, children=[1]),
            DraftNode(node_id=1, token_id=3, position=1, log_prob=-0.01, parent_id=0, children=[]),
        ]
        path_log_probs = {1: -0.01}
        tree = DraftTree(nodes=nodes, root_id=0, path_log_probs=path_log_probs, ranked_leaves=[1])
        tree.build_verify_tensors(context_len=0)

        # Target at root strongly prefers token 9, NOT token 3
        vocab = 20
        target_logits = torch.full((2, vocab), -10.0)
        idx_root = tree.node_to_idx[0]
        target_logits[idx_root, 9] = 10.0  # target wants 9, draft proposed 3 → rejected

        target_hidden = torch.zeros(2, 8)
        rejection_count = 0
        for _ in range(30):
            outcome, _ = speculative_sample(tree, target_logits, target_hidden, temperature=0.0)
            if outcome.num_accepted == 0:
                rejection_count += 1
        assert rejection_count >= 20, f"Expected mostly rejections, got {rejection_count}/30"
