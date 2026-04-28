"""Tests for DDTreeBuilder best-first construction."""

import pytest
import torch
from ddtree_ssd.builder import DDTreeBuilder
from ddtree_ssd.tree import DraftTree


def _uniform_logits(block_len: int = 4, vocab: int = 50) -> torch.Tensor:
    return torch.zeros(block_len, vocab)


def _peaked_logits(block_len: int = 4, vocab: int = 50, peak_token: int = 0) -> torch.Tensor:
    """Logits with a strong peak at peak_token at every position."""
    logits = torch.full((block_len, vocab), -10.0)
    logits[:, peak_token] = 10.0
    return logits


def test_build_returns_draft_tree():
    builder = DDTreeBuilder(node_budget=20, top_k_expand=5)
    logits = _uniform_logits()
    tree = builder.build(logits, anchor_token_id=99, context_len=10)
    assert isinstance(tree, DraftTree)


def test_root_is_anchor():
    builder = DDTreeBuilder(node_budget=20, top_k_expand=5)
    logits = _uniform_logits()
    tree = builder.build(logits, anchor_token_id=42, context_len=0)
    assert tree.nodes[tree.root_id].token_id == 42


def test_node_budget_respected():
    builder = DDTreeBuilder(node_budget=10, top_k_expand=5)
    logits = _uniform_logits(block_len=4, vocab=100)
    tree = builder.build(logits, anchor_token_id=0, context_len=0)
    assert tree.num_nodes <= 10


def test_all_leaves_have_log_probs():
    builder = DDTreeBuilder(node_budget=30, top_k_expand=5)
    logits = _uniform_logits()
    tree = builder.build(logits, anchor_token_id=0, context_len=0)
    for leaf_id in tree.leaves():
        assert leaf_id in tree.path_log_probs


def test_ranked_leaves_sorted():
    builder = DDTreeBuilder(node_budget=30, top_k_expand=5)
    logits = _uniform_logits()
    tree = builder.build(logits, anchor_token_id=0, context_len=0)
    lps = [tree.path_log_probs[lid] for lid in tree.ranked_leaves]
    assert lps == sorted(lps, reverse=True)


def test_peaked_tree_top_leaf():
    """With a strongly peaked distribution, top leaf should use token 0 at every position."""
    builder = DDTreeBuilder(node_budget=64, top_k_expand=10)
    logits = _peaked_logits(block_len=3, vocab=50, peak_token=0)
    tree = builder.build(logits, anchor_token_id=99, context_len=0)
    top_leaf = tree.ranked_leaves[0]
    path_tokens = tree.get_path_tokens(top_leaf)
    # root is anchor (99), then all tokens should be 0
    assert path_tokens[0] == 99
    assert all(t == 0 for t in path_tokens[1:])


def test_verify_tensors_built():
    builder = DDTreeBuilder(node_budget=20, top_k_expand=5)
    logits = _uniform_logits()
    tree = builder.build(logits, anchor_token_id=0, context_len=5)
    assert tree.token_ids is not None
    assert tree.tree_attn_mask is not None


def test_build_from_multiple_passes():
    builder = DDTreeBuilder(node_budget=20, top_k_expand=5)
    logits_list = [_uniform_logits() for _ in range(3)]
    tree = builder.build_from_multiple_passes(logits_list, anchor_token_id=0, context_len=0)
    assert isinstance(tree, DraftTree)
    assert tree.num_nodes >= 1


def test_min_log_prob_pruning():
    """With very tight min_log_prob, no children should be added below threshold."""
    builder = DDTreeBuilder(node_budget=100, top_k_expand=50, min_log_prob=0.0)
    logits = torch.full((4, 50), -5.0)  # all log-probs << 0, cumulative will fail
    tree = builder.build(logits, anchor_token_id=0, context_len=0)
    # Root only (all children pruned since cumulative log prob < 0)
    assert tree.num_nodes == 1
