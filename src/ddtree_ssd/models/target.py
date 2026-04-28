"""
Target (large) model wrapper for DDTree+SSD decoding.

The wrapper exposes two operations:
  - prefill(context)                       — prompt forward pass, warms KV cache
  - verify_tree(context, committed, tree)  — batched tree verification pass

Both return TargetModelOutput(logits, hidden_states).

The tree verification pass builds a combined attention mask:
  ┌──────────────────┬──────────────────────┐
  │ context causal   │        0             │
  ├──────────────────┼──────────────────────┤
  │ full attention   │  tree ancestor mask  │
  └──────────────────┴──────────────────────┘
so each draft-tree node attends to the full context and its own ancestors.
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import List, Optional

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel, PreTrainedTokenizer

from ..tree import DraftTree


@dataclass
class TargetModelOutput:
    logits: torch.Tensor         # [seq_len, vocab_size] or [num_nodes, vocab_size]
    hidden_states: torch.Tensor  # [seq_len, hidden_dim] or [num_nodes, hidden_dim]


class TargetModelWrapper:
    """
    Wraps a HuggingFace causal-LM as the target model for speculative decoding.

    Args:
        model:     A HuggingFace PreTrainedModel in eval mode (e.g. LlamaForCausalLM).
        tokenizer: Corresponding tokenizer (used only for eos_token_id).
        device:    Torch device string.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: Optional[PreTrainedTokenizer] = None,
        device: str = "cuda",
    ) -> None:
        # Models loaded with device_map="auto" are already placed; .to() would raise.
        if getattr(model, "hf_device_map", None) is None:
            model = model.to(device)
        self.model = model.eval()
        self.device = device
        self.eos_token_id: Optional[int] = (
            tokenizer.eos_token_id if tokenizer is not None else None
        )
        self._kv_cache = None

    @torch.inference_mode()
    def prefill(self, context: torch.Tensor) -> TargetModelOutput:
        """
        Full forward pass over the prompt.

        Args:
            context: [1, prompt_len] token ids.

        Returns:
            TargetModelOutput with logits [prompt_len, vocab] and
            hidden_states [prompt_len, hidden_dim].
        """
        context = context.to(self.device)
        out = self.model(
            input_ids=context,
            output_hidden_states=True,
            use_cache=True,
        )
        self._kv_cache = out.past_key_values
        logits = out.logits[0]            # [prompt_len, vocab]
        hidden = out.hidden_states[-1][0]  # [prompt_len, hidden_dim]
        return TargetModelOutput(logits=logits, hidden_states=hidden)

    @torch.inference_mode()
    def verify_tree(
        self,
        context: torch.Tensor,
        committed_tokens: List[int],
        tree: DraftTree,
    ) -> TargetModelOutput:
        """
        Single forward pass over the draft tree with tree attention masking.

        The full sequence presented to the model is:
          [context | committed_tokens | tree_nodes]

        Tree nodes use a custom attention mask that restricts each node to attend
        only to the context, committed prefix, and its own ancestors in the tree.

        Args:
            context:          [1, prompt_len] prompt token ids.
            committed_tokens: List of token ids generated so far.
            tree:             Fully built DraftTree with build_verify_tensors called.

        Returns:
            TargetModelOutput with logits and hidden_states shaped [num_nodes, ...].
            Index i corresponds to tree.nodes[tree.node_to_idx_inverse[i]].
        """
        context = context.to(self.device)
        ctx_len = context.shape[1]
        committed_len = len(committed_tokens)
        prefix_len = ctx_len + committed_len
        num_nodes = tree.num_nodes
        total_len = prefix_len + num_nodes

        # Build full input_ids: [1, total_len]
        if committed_tokens:
            committed_t = torch.tensor(
                [committed_tokens], dtype=torch.long, device=self.device
            )
            prefix = torch.cat([context, committed_t], dim=1)
        else:
            prefix = context

        tree_tok = tree.token_ids.unsqueeze(0).to(self.device)  # [1, num_nodes]
        input_ids = torch.cat([prefix, tree_tok], dim=1)         # [1, total_len]

        # Build 4D attention mask [1, 1, total_len, total_len]
        # Prefix: causal lower-triangular
        # Tree nodes: attend to all of prefix + ancestors in tree
        attn_mask = torch.zeros(total_len, total_len, dtype=torch.bool, device=self.device)

        # Prefix can attend causally to itself
        causal = torch.tril(torch.ones(prefix_len, prefix_len, dtype=torch.bool, device=self.device))
        attn_mask[:prefix_len, :prefix_len] = causal

        # Each tree node attends to the full prefix
        attn_mask[prefix_len:, :prefix_len] = True

        # Tree nodes attend to themselves and ancestors (from tree.tree_attn_mask)
        if tree.tree_attn_mask is not None:
            tree_mask = tree.tree_attn_mask.to(self.device)
            attn_mask[prefix_len:, prefix_len:] = tree_mask

        # HuggingFace expects float mask: 0 = attend, -inf = block
        float_mask = torch.zeros(1, 1, total_len, total_len, dtype=torch.float, device=self.device)
        float_mask.masked_fill_(~attn_mask.unsqueeze(0).unsqueeze(0), float("-inf"))

        position_ids = torch.arange(total_len, dtype=torch.long, device=self.device).unsqueeze(0)

        out = self.model(
            input_ids=input_ids,
            attention_mask=float_mask,
            position_ids=position_ids,
            output_hidden_states=True,
            use_cache=False,
        )

        # Extract only the tree-node outputs
        logits = out.logits[0, prefix_len:]           # [num_nodes, vocab]
        hidden = out.hidden_states[-1][0, prefix_len:]  # [num_nodes, hidden_dim]
        return TargetModelOutput(logits=logits, hidden_states=hidden)
