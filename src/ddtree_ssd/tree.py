"""
Draft tree data structure for DDTree speculative decoding.

A DraftTree represents the set of candidate token sequences proposed by
the block-diffusion drafter. Each path from root to a leaf is one candidate
continuation, with an associated joint log-probability under the draft model.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
import torch


@dataclass
class DraftNode:
    node_id: int
    token_id: int
    position: int          # absolute sequence position
    log_prob: float        # log p_draft(token | parent path)
    parent_id: Optional[int]
    children: List[int] = field(default_factory=list)


@dataclass
class DraftTree:
    """
    Stores the full tree plus pre-computed data needed for:
      - Batched tree verification (ancestor-only attention mask)
      - Path probability ranking (for SSD outcome prediction)
    """
    nodes: List[DraftNode]
    root_id: int

    # Maps leaf node_id -> cumulative log prob of the path root→leaf
    path_log_probs: Dict[int, float] = field(default_factory=dict)

    # Ordered list of leaf node_ids, sorted by path_log_probs descending
    ranked_leaves: List[int] = field(default_factory=list)

    # Tensors for batched target-model verification (built by build_verify_tensors)
    token_ids: Optional[torch.Tensor] = None         # [num_nodes]
    position_ids: Optional[torch.Tensor] = None      # [num_nodes]
    tree_attn_mask: Optional[torch.Tensor] = None    # [num_nodes, num_nodes]

    # Map node_id -> index in the token_ids / position_ids tensors
    node_to_idx: Dict[int, int] = field(default_factory=dict)

    @property
    def num_nodes(self) -> int:
        return len(self.nodes)

    def get_path(self, leaf_id: int) -> List[DraftNode]:
        """Return ordered list of nodes from root to leaf_id."""
        path = []
        node = self.nodes[leaf_id]
        while node.parent_id is not None:
            path.append(node)
            node = self.nodes[node.parent_id]
        path.append(node)  # root
        return list(reversed(path))

    def get_path_tokens(self, leaf_id: int) -> List[int]:
        return [n.token_id for n in self.get_path(leaf_id)]

    def ancestors(self, node_id: int) -> List[int]:
        """Return all ancestor node_ids (root first)."""
        ancs = []
        n = self.nodes[node_id]
        while n.parent_id is not None:
            ancs.append(n.parent_id)
            n = self.nodes[n.parent_id]
        return list(reversed(ancs))

    def build_verify_tensors(self, context_len: int) -> None:
        """
        Populate token_ids, position_ids, and tree_attn_mask for batched
        verification in a single target-model forward pass.

        tree_attn_mask[i, j] = 1 means node i can attend to node j.
        A node can attend to itself and all its ancestors (plus the context).
        """
        n = self.num_nodes
        self.node_to_idx = {node.node_id: i for i, node in enumerate(self.nodes)}

        self.token_ids = torch.tensor(
            [node.token_id for node in self.nodes], dtype=torch.long
        )
        self.position_ids = torch.tensor(
            [context_len + node.position for node in self.nodes], dtype=torch.long
        )

        mask = torch.zeros(n, n, dtype=torch.bool)
        for node in self.nodes:
            idx = self.node_to_idx[node.node_id]
            mask[idx, idx] = True
            for anc_id in self.ancestors(node.node_id):
                anc_idx = self.node_to_idx[anc_id]
                mask[idx, anc_idx] = True

        self.tree_attn_mask = mask

    def leaves(self) -> List[int]:
        return [n.node_id for n in self.nodes if not n.children]


@dataclass
class VerificationOutcome:
    """
    Result of verifying a DraftTree against the target model.

    accepted_path: token_ids of accepted tokens (may be empty)
    bonus_token:   token sampled from target at first rejection point
    accepted_leaf: node_id of the deepest accepted node (-1 if root rejected)
    num_accepted:  len(accepted_path)
    """
    accepted_path: List[int]
    bonus_token: int
    accepted_leaf: int
    num_accepted: int

    @property
    def next_anchor(self) -> int:
        """Token id to use as anchor for the next draft block."""
        return self.bonus_token


@dataclass
class PredictedOutcome:
    """A single SSD pre-prediction: which path we think will be accepted."""
    leaf_id: int
    path_tokens: List[int]
    path_log_prob: float
    rank: int  # 0 = most likely


@dataclass
class GenerationMetrics:
    """Per-step metrics accumulated over a full generation."""
    total_steps: int = 0
    total_tokens: int = 0
    prediction_hits: int = 0       # SSD pre-draft matched actual outcome
    prediction_misses: int = 0
    acceptance_lengths: List[int] = field(default_factory=list)
    draft_latencies_ms: List[float] = field(default_factory=list)
    verify_latencies_ms: List[float] = field(default_factory=list)
    predraft_latencies_ms: List[float] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        total = self.prediction_hits + self.prediction_misses
        return self.prediction_hits / total if total > 0 else 0.0

    @property
    def mean_acceptance_length(self) -> float:
        return sum(self.acceptance_lengths) / len(self.acceptance_lengths) if self.acceptance_lengths else 0.0

    @property
    def speedup_estimate(self) -> float:
        """
        Rough speedup vs autoregressive: tokens / steps.
        True wall-clock speedup requires latency measurements.
        """
        return self.total_tokens / self.total_steps if self.total_steps > 0 else 0.0

    def summary(self) -> dict:
        return {
            "total_tokens": self.total_tokens,
            "total_steps": self.total_steps,
            "hit_rate": self.hit_rate,
            "mean_acceptance_length": self.mean_acceptance_length,
            "speedup_estimate": self.speedup_estimate,
            "mean_draft_latency_ms": sum(self.draft_latencies_ms) / len(self.draft_latencies_ms) if self.draft_latencies_ms else 0,
            "mean_verify_latency_ms": sum(self.verify_latencies_ms) / len(self.verify_latencies_ms) if self.verify_latencies_ms else 0,
            "mean_predraft_latency_ms": sum(self.predraft_latencies_ms) / len(self.predraft_latencies_ms) if self.predraft_latencies_ms else 0,
        }
