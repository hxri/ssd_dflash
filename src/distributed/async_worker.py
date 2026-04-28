"""
Async pre-drafting worker for DDTree+SSD.

In the synchronous algorithm.py the pre-drafting runs sequentially after
verification.  This module provides AsyncDraftWorker, which runs pre-drafting
in a background thread so it overlaps with the target-model verification of the
current tree.

                         time →
  Target process:  [verify T_k] [verify T_{k+1}]
  Draft  process:      [predraft T_{k+1}]   [predraft T_{k+2}]

The worker uses a pair of queues:
  - request_queue:  receives (tree, stale_hidden, context, generated, callback) tuples
  - The callback is called with the completed predraft_cache once drafting is done.

Usage:
    worker = AsyncDraftWorker(drafter, builder, predictor, block_len, device)
    worker.start()

    # Before verification of T_k:
    worker.submit(tree=current_tree, stale_hidden=h, context=ctx,
                  generated=gen, on_done=lambda cache: ...)

    # After verification of T_k completes, retrieve from cache via the callback.

    worker.stop()
"""

from __future__ import annotations
import threading
from typing import Callable, Dict, List, Optional

import torch

from ..ddtree_ssd.builder import DDTreeBuilder
from ..ddtree_ssd.outcome_predictor import DDTreeOutcomePredictor
from ..ddtree_ssd.tree import DraftTree


class AsyncDraftWorker:
    """
    Background thread that pre-generates draft trees for predicted outcomes.

    Args:
        drafter:    DFlashDrafter instance (must be thread-safe for inference).
        builder:    DDTreeBuilder instance.
        predictor:  DDTreeOutcomePredictor (stateless predict() only).
        block_len:  Number of tokens per draft block.
        device:     Device for draft tensors.
    """

    def __init__(
        self,
        drafter,
        builder: DDTreeBuilder,
        predictor: DDTreeOutcomePredictor,
        block_len: int = 8,
        device: str = "cuda",
    ) -> None:
        self.drafter = drafter
        self.builder = builder
        self.predictor = predictor
        self.block_len = block_len
        self.device = device

        self._request_queue: "Queue" = _Queue()
        self._thread: Optional[threading.Thread] = None
        self._running = False

    def start(self) -> None:
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True, name="draftworker")
        self._thread.start()

    def stop(self) -> None:
        self._running = False
        self._request_queue.put(None)  # sentinel
        if self._thread is not None:
            self._thread.join(timeout=5.0)

    def submit(
        self,
        tree: DraftTree,
        stale_hidden: torch.Tensor,
        context: torch.Tensor,
        generated: List[int],
        on_done: Callable[[Dict[int, DraftTree]], None],
    ) -> None:
        """
        Schedule a pre-draft job.  on_done is called from the worker thread
        with the completed predraft_cache once all top-K trees are built.
        """
        self._request_queue.put((tree, stale_hidden, context, list(generated), on_done))

    def _loop(self) -> None:
        while self._running:
            item = self._request_queue.get()
            if item is None:
                break
            tree, stale_hidden, context, generated, on_done = item
            cache = self._predraft(tree, stale_hidden, context, generated)
            on_done(cache)

    @torch.inference_mode()
    def _predraft(
        self,
        tree: DraftTree,
        stale_hidden: torch.Tensor,
        context: torch.Tensor,
        generated: List[int],
    ) -> Dict[int, DraftTree]:
        predictions = self.predictor.predict(tree)
        cache: Dict[int, DraftTree] = {}
        new_ctx_len = context.shape[1] + len(generated)

        for pred in predictions:
            anchor = pred.path_tokens[-1] if pred.path_tokens else generated[-1]
            next_logits = self.drafter.forward(
                anchor_token_id=anchor,
                context=context,
                hidden_states=stale_hidden,
                block_len=self.block_len,
            )
            cache[pred.leaf_id] = self.builder.build(next_logits, anchor, context_len=new_ctx_len)

        return cache


class _Queue:
    """Minimal thread-safe queue to avoid importing queue.Queue in the module namespace."""

    def __init__(self) -> None:
        self._items: list = []
        self._lock = threading.Lock()
        self._event = threading.Event()

    def put(self, item) -> None:
        with self._lock:
            self._items.append(item)
        self._event.set()

    def get(self):
        while True:
            self._event.wait()
            with self._lock:
                if self._items:
                    item = self._items.pop(0)
                    if not self._items:
                        self._event.clear()
                    return item
                self._event.clear()
