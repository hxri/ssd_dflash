"""
DDTree construction via best-first heap over block-diffusion draft logits.

Given per-position logit distributions from a DFlash forward pass, this module
builds a DraftTree by greedily expanding the highest joint-probability paths
subject to a fixed node budget. This is the DDTree algorithm from arXiv:2604.12989,
kept as a standalone module so it can be used independently of the SSD layer.
"""

from __future__ import annotations
import heapq
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F

from .tree import DraftNode, DraftTree


class DDTreeBuilder:
    """
    Constructs a DraftTree from DFlash per-position logit distributions.

    Args:
        node_budget:    Maximum number of nodes in the tree (controls tree size vs cost).
        top_k_expand:   At each node expansion, only consider top-k tokens by draft prob.
                        Setting this equal to vocab_size gives the exact best-first tree;
                        smaller values trade recall for speed.
        min_log_prob:   Prune paths whose cumulative log prob falls below this threshold.
    """

    def __init__(
        self,
        node_budget: int = 64,
        top_k_expand: int = 10,
        min_log_prob: float = -50.0,
    ) -> None:
        self.node_budget = node_budget
        self.top_k_expand = top_k_expand
        self.min_log_prob = min_log_prob

    @torch.inference_mode()
    def build(
        self,
        per_position_logits: torch.Tensor,
        anchor_token_id: int,
        context_len: int,
    ) -> DraftTree:
        """
        Args:
            per_position_logits: [block_len, vocab_size] float tensor from DFlash.
                                 Logits (not log-probs) at each draft position.
            anchor_token_id:     Token that anchors the start of this draft block
                                 (last accepted token from previous round).
            context_len:         Length of the committed context (for position IDs).

        Returns:
            DraftTree with path_log_probs and ranked_leaves populated.
        """
        block_len, vocab_size = per_position_logits.shape
        log_probs = F.log_softmax(per_position_logits, dim=-1)  # [block_len, vocab_size]
        log_probs_cpu = log_probs.cpu()

        # Root node represents the anchor (already accepted; not itself a draft candidate)
        root = DraftNode(
            node_id=0,
            token_id=anchor_token_id,
            position=0,
            log_prob=0.0,
            parent_id=None,
        )
        nodes: List[DraftNode] = [root]
        path_log_probs: dict[int, float] = {}

        # heap entries: (-cumulative_log_prob, node_id, depth)
        # Negated because Python's heapq is a min-heap.
        heap: List[Tuple[float, int, int]] = [(-0.0, 0, 0)]

        while heap and len(nodes) < self.node_budget:
            neg_lp, parent_id, depth = heapq.heappop(heap)
            parent_lp = -neg_lp
            parent_node = nodes[parent_id]

            if depth >= block_len:
                # Leaf at max depth
                path_log_probs[parent_id] = parent_lp
                continue

            pos = depth  # position within this draft block (0-indexed)
            pos_log_probs = log_probs_cpu[pos]  # [vocab_size]

            top_lps, top_ids = torch.topk(pos_log_probs, k=min(self.top_k_expand, vocab_size))

            for child_lp_t, child_token_t in zip(top_lps, top_ids):
                child_lp = child_lp_t.item()
                child_token = child_token_t.item()
                cum_lp = parent_lp + child_lp

                if cum_lp < self.min_log_prob:
                    continue  # prune

                if len(nodes) >= self.node_budget:
                    break

                child_id = len(nodes)
                child_node = DraftNode(
                    node_id=child_id,
                    token_id=child_token,
                    position=pos + 1,
                    log_prob=child_lp,
                    parent_id=parent_id,
                )
                nodes.append(child_node)
                parent_node.children.append(child_id)

                heapq.heappush(heap, (-cum_lp, child_id, depth + 1))

        # Any node still in the heap that wasn't expanded is a leaf
        for neg_lp, node_id, depth in heap:
            if node_id not in path_log_probs and not nodes[node_id].children:
                path_log_probs[node_id] = -neg_lp

        # Collect remaining leaves not captured above
        for node in nodes:
            if not node.children and node.node_id not in path_log_probs:
                # Reconstruct cumulative log prob
                cum = 0.0
                n = node
                while n.parent_id is not None:
                    cum += n.log_prob
                    n = nodes[n.parent_id]
                path_log_probs[node.node_id] = cum

        ranked_leaves = sorted(path_log_probs.keys(), key=lambda lid: path_log_probs[lid], reverse=True)

        tree = DraftTree(
            nodes=nodes,
            root_id=0,
            path_log_probs=path_log_probs,
            ranked_leaves=ranked_leaves,
        )
        tree.build_verify_tensors(context_len=context_len)
        return tree

    def build_from_multiple_passes(
        self,
        per_position_logits_list: List[torch.Tensor],
        anchor_token_id: int,
        context_len: int,
    ) -> DraftTree:
        """
        Build a richer tree by merging outputs from multiple DFlash forward passes
        with different noise seeds. Each pass samples a different draft trajectory;
        combining them gives better coverage for SSD's outcome space.
        """
        # Average the logits across passes before building the tree.
        # Alternatively, could keep the best-per-position from each pass.
        stacked = torch.stack(per_position_logits_list, dim=0)  # [n_passes, block_len, vocab_size]
        avg_logits = torch.logsumexp(stacked, dim=0) - torch.log(torch.tensor(stacked.shape[0], dtype=stacked.dtype))
        return self.build(avg_logits, anchor_token_id, context_len)
