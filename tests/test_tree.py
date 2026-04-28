"""Tests for DraftTree data structure."""

import pytest
import torch
from ddtree_ssd.tree import DraftNode, DraftTree


def _simple_tree() -> DraftTree:
    """
    Build a hand-crafted tree for testing:

        root(0) → A(1) → C(3)
               ↘ B(2) → D(4)
                       ↘ E(5)
    """
    nodes = [
        DraftNode(node_id=0, token_id=10, position=0, log_prob=0.0, parent_id=None, children=[1, 2]),
        DraftNode(node_id=1, token_id=11, position=1, log_prob=-0.5, parent_id=0, children=[3]),
        DraftNode(node_id=2, token_id=12, position=1, log_prob=-1.0, parent_id=0, children=[4, 5]),
        DraftNode(node_id=3, token_id=13, position=2, log_prob=-0.3, parent_id=1, children=[]),
        DraftNode(node_id=4, token_id=14, position=2, log_prob=-0.4, parent_id=2, children=[]),
        DraftNode(node_id=5, token_id=15, position=2, log_prob=-2.0, parent_id=2, children=[]),
    ]
    path_log_probs = {3: -0.8, 4: -1.4, 5: -3.0}
    ranked_leaves = sorted(path_log_probs.keys(), key=lambda lid: path_log_probs[lid], reverse=True)
    tree = DraftTree(
        nodes=nodes,
        root_id=0,
        path_log_probs=path_log_probs,
        ranked_leaves=ranked_leaves,
    )
    return tree


def test_get_path():
    tree = _simple_tree()
    path = tree.get_path(3)
    assert [n.node_id for n in path] == [0, 1, 3]


def test_get_path_tokens():
    tree = _simple_tree()
    tokens = tree.get_path_tokens(4)
    assert tokens == [10, 12, 14]


def test_ancestors():
    tree = _simple_tree()
    assert tree.ancestors(5) == [0, 2]
    assert tree.ancestors(0) == []


def test_leaves():
    tree = _simple_tree()
    assert set(tree.leaves()) == {3, 4, 5}


def test_ranked_leaves_order():
    tree = _simple_tree()
    lps = [tree.path_log_probs[lid] for lid in tree.ranked_leaves]
    assert lps == sorted(lps, reverse=True)


def test_build_verify_tensors():
    tree = _simple_tree()
    tree.build_verify_tensors(context_len=5)

    assert tree.token_ids is not None
    assert tree.position_ids is not None
    assert tree.tree_attn_mask is not None
    assert tree.token_ids.shape == (6,)
    assert tree.position_ids.shape == (6,)
    assert tree.tree_attn_mask.shape == (6, 6)

    # Every node should attend to itself
    for node in tree.nodes:
        idx = tree.node_to_idx[node.node_id]
        assert tree.tree_attn_mask[idx, idx].item()

    # A child should attend to its parent but NOT vice versa
    idx_root = tree.node_to_idx[0]
    idx_a = tree.node_to_idx[1]
    assert tree.tree_attn_mask[idx_a, idx_root].item()   # A attends to root
    assert not tree.tree_attn_mask[idx_root, idx_a].item()  # root does NOT attend to A


def test_position_ids_offset():
    tree = _simple_tree()
    tree.build_verify_tensors(context_len=20)
    positions = tree.position_ids.tolist()
    # root is position 0 in block → absolute 20
    root_idx = tree.node_to_idx[0]
    assert positions[root_idx] == 20
