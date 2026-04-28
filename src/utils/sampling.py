"""
Speculative sampling utilities for DDTree+SSD tree verification.

speculative_sample implements tree-aware rejection sampling:
  - target_logits at node p predict what token follows p
  - each child node's token is accepted with prob min(1, p_target/p_draft)
  - acceptance decisions propagate top-down; a child cannot be accepted if
    its parent was rejected
  - the deepest fully-accepted node determines the accepted path
  - bonus token is sampled from the target distribution at that node
"""

from __future__ import annotations
import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F

from ..ddtree_ssd.tree import DraftNode, DraftTree, VerificationOutcome


def sample_from_logits(logits: torch.Tensor, temperature: float = 0.0) -> torch.Tensor:
    """
    Sample a single token from logits.

    Args:
        logits:      [vocab_size] unnormalised logits.
        temperature: 0.0 → greedy argmax; >0 → categorical sample.

    Returns:
        Scalar int64 tensor.
    """
    if temperature == 0.0:
        return logits.argmax(dim=-1)
    probs = F.softmax(logits / temperature, dim=-1)
    return torch.multinomial(probs, num_samples=1).squeeze(-1)


def speculative_sample(
    tree: DraftTree,
    target_logits: torch.Tensor,
    target_hidden: torch.Tensor,
    temperature: float = 0.0,
) -> Tuple[VerificationOutcome, torch.Tensor]:
    """
    Tree speculative rejection sampling.

    The target model has already run one forward pass over all tree nodes with
    tree attention; target_logits[node_to_idx[n]] is the target distribution for
    the token that comes *after* node n.

    The algorithm (top-down BFS):
      1. Root is always accepted (it is the already-committed anchor).
      2. For each non-root node c with parent p:
           alpha = min(1, p_target_at_p(c.token) / p_draft(c.token))
           accept c  iff  Uniform(0,1) < alpha  AND  p was accepted.
      3. Walk every root-to-leaf path; the deepest prefix of all-accepted nodes
         defines the winning path.
      4. Bonus token: sampled from target distribution at the deepest accepted node.

    Args:
        tree:          A fully built DraftTree with node_to_idx populated.
        target_logits: [num_nodes, vocab_size] float — target logits per tree node.
        target_hidden: [num_nodes, hidden_dim]  float — hidden states per node.
        temperature:   Sampling temperature (0 = greedy).

    Returns:
        (VerificationOutcome, hidden_state_at_deepest_accepted_node)
    """
    device = target_logits.device
    nodes = tree.nodes
    node_to_idx = tree.node_to_idx

    # --- Step 1: determine acceptance for each node top-down ---
    accepted: Dict[int, bool] = {tree.root_id: True}
    # BFS order guarantees we process parents before children
    queue: List[DraftNode] = [nodes[tree.root_id]]
    bfs_order: List[DraftNode] = []
    head = 0
    bfs_order.append(nodes[tree.root_id])
    while head < len(bfs_order):
        node = bfs_order[head]
        head += 1
        for child_id in node.children:
            bfs_order.append(nodes[child_id])

    for node in bfs_order[1:]:  # skip root
        parent_id = node.parent_id
        if not accepted.get(parent_id, False):
            accepted[node.node_id] = False
            continue

        parent_idx = node_to_idx[parent_id]
        p_logits = target_logits[parent_idx]  # [vocab_size]

        if temperature == 0.0:
            p_target_probs = F.softmax(p_logits, dim=-1)
        else:
            p_target_probs = F.softmax(p_logits / temperature, dim=-1)

        p_target = p_target_probs[node.token_id].item()
        p_draft = math.exp(node.log_prob)  # node.log_prob is conditional log prob

        alpha = min(1.0, p_target / (p_draft + 1e-10))
        accepted[node.node_id] = (torch.rand(1).item() < alpha)

    # --- Step 2: find the deepest accepted node across all paths ---
    best_depth = 0
    best_path: List[DraftNode] = [nodes[tree.root_id]]  # at least the root

    for leaf_id in tree.ranked_leaves:
        path = tree.get_path(leaf_id)  # root → leaf, inclusive
        depth = 0
        for node in path[1:]:  # skip root (always accepted)
            if accepted.get(node.node_id, False):
                depth += 1
            else:
                break
        if depth > best_depth:
            best_depth = depth
            best_path = path[: depth + 1]  # root + depth accepted nodes

    deepest_accepted = best_path[-1]
    deepest_idx = node_to_idx[deepest_accepted.node_id]

    # --- Step 3: bonus token from target distribution at deepest accepted ---
    bonus_logits = target_logits[deepest_idx]  # [vocab_size]
    bonus_token = sample_from_logits(bonus_logits, temperature).item()

    accepted_path = [n.token_id for n in best_path[1:]]  # exclude root anchor

    outcome = VerificationOutcome(
        accepted_path=accepted_path,
        bonus_token=bonus_token,
        accepted_leaf=deepest_accepted.node_id,
        num_accepted=best_depth,
    )
    hidden = target_hidden[deepest_idx]
    return outcome, hidden
