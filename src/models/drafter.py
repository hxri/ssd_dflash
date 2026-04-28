"""
DFlash block-diffusion drafter wrapper for DDTree+SSD.

DFlash (arXiv:2604.xxxxx) is a masked block-diffusion model that generates
a full block of `block_len` tokens in a small number of denoising steps,
conditioned on a prefix and (optionally) target hidden states from the previous
verification step.  At inference time we run a single forward pass.

This wrapper presents a uniform interface regardless of whether the underlying
model is the real DFlash checkpoint or a lightweight substitute (e.g. a small
autoregressive LM used for ablations).

The single required method:

    forward(anchor_token_id, context, hidden_states, block_len)
        → [block_len, vocab_size] logit tensor

The logits at position i represent the draft model's distribution over the
token at offset i+1 from the anchor, conditioned on the anchor and context.
"""

from __future__ import annotations
from typing import Optional

import torch
import torch.nn.functional as F
from transformers import PreTrainedModel


class DFlashDrafter:
    """
    Wraps a block-diffusion (or small autoregressive) draft model.

    Args:
        model:           HuggingFace model used as the drafter.
                         For DFlash: a masked-diffusion transformer.
                         For ablation: any causal LM (e.g. a smaller Llama).
        device:          Torch device.
        use_hidden_cond: If True, attempt to inject target hidden states as a
                         prefix conditioning signal (DFlash-specific; ignored if
                         the underlying model does not accept encoder_hidden_states).
        num_diffusion_steps: Number of DFlash denoising steps (1 = single-step,
                             which is what DDTree+SSD uses during the pre-draft phase).
    """

    def __init__(
        self,
        model: PreTrainedModel,
        device: str = "cuda",
        use_hidden_cond: bool = False,
        num_diffusion_steps: int = 1,
    ) -> None:
        self.model = model.to(device).eval()
        self.device = device
        self.use_hidden_cond = use_hidden_cond
        self.num_diffusion_steps = num_diffusion_steps

    @torch.inference_mode()
    def forward(
        self,
        anchor_token_id: int,
        context: torch.Tensor,
        hidden_states: Optional[torch.Tensor],
        block_len: int,
    ) -> torch.Tensor:
        """
        Generate per-position logit distributions for a draft block.

        Args:
            anchor_token_id: Last accepted token (serves as the first token of the
                             draft block prefix).
            context:         [1, ctx_len] prompt + committed tokens.
            hidden_states:   [ctx_len, hidden_dim] or [num_nodes, hidden_dim] target
                             hidden states from the previous verification step.
                             Used as conditioning signal when use_hidden_cond=True.
            block_len:       Number of draft positions to generate logits for.

        Returns:
            [block_len, vocab_size] float32 logit tensor on self.device.
        """
        context = context.to(self.device)
        anchor = torch.tensor([[anchor_token_id]], dtype=torch.long, device=self.device)
        input_ids = torch.cat([context, anchor], dim=1)  # [1, ctx_len + 1]

        # For a masked-diffusion model we need to append [MASK] tokens for the block.
        # For a standard causal LM we just run autoregressive forward passes.
        if self._is_masked_diffusion():
            logits = self._diffusion_forward(input_ids, block_len, hidden_states)
        else:
            logits = self._autoregressive_forward(input_ids, block_len)

        return logits  # [block_len, vocab_size]

    def _is_masked_diffusion(self) -> bool:
        model_type = getattr(self.model.config, "model_type", "")
        return "dflash" in model_type.lower() or "diffusion" in model_type.lower()

    def _diffusion_forward(
        self,
        prefix_ids: torch.Tensor,
        block_len: int,
        hidden_states: Optional[torch.Tensor],
    ) -> torch.Tensor:
        """Single DFlash forward pass with optional hidden-state conditioning."""
        mask_token_id = getattr(self.model.config, "mask_token_id", self.model.config.vocab_size - 1)
        mask_ids = torch.full((1, block_len), mask_token_id, dtype=torch.long, device=self.device)
        input_ids = torch.cat([prefix_ids, mask_ids], dim=1)

        kwargs = {}
        if self.use_hidden_cond and hidden_states is not None:
            # Expand to batch dimension if needed
            h = hidden_states.to(self.device)
            if h.dim() == 2:
                h = h.unsqueeze(0)  # [1, seq, hidden]
            kwargs["encoder_hidden_states"] = h

        out = self.model(input_ids=input_ids, output_hidden_states=False, **kwargs)
        # Only take logits at the masked (block) positions
        logits = out.logits[0, -block_len:]  # [block_len, vocab_size]
        return logits

    def _autoregressive_forward(
        self,
        prefix_ids: torch.Tensor,
        block_len: int,
    ) -> torch.Tensor:
        """
        Autoregressive draft: run the model forward once for each block position.
        Used when the drafter is a small causal LM (ablation mode).
        """
        all_logits = []
        current_ids = prefix_ids

        out = self.model(input_ids=current_ids, use_cache=True)
        kv = out.past_key_values
        logits_last = out.logits[0, -1]  # [vocab_size]
        all_logits.append(logits_last)

        next_token = logits_last.argmax(dim=-1, keepdim=True).unsqueeze(0)  # [1, 1]
        for _ in range(block_len - 1):
            out = self.model(input_ids=next_token, past_key_values=kv, use_cache=True)
            kv = out.past_key_values
            logits_last = out.logits[0, -1]
            all_logits.append(logits_last)
            next_token = logits_last.argmax(dim=-1, keepdim=True).unsqueeze(0)

        return torch.stack(all_logits, dim=0)  # [block_len, vocab_size]
