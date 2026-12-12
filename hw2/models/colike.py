"""Item-based kNN on H likes plus the exact co-occurrence statistics of item pairs.

``colike(a, c)`` -- users who liked both; ``corate(a, c)`` -- users who liked ``a`` and rated
``c`` (liked or not). Both are computed on the GPU in anchor blocks as sparse x dense
products ``M^T[:, block]`` (no item x item matrix is ever materialised).

The i2i similarity of the source is the shrunk cosine
``colike / (sqrt(likes_a * likes_c) + shrink)``.
"""

from __future__ import annotations

import logging
from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from models.base import HistoryData, I2ISource, register_source
from utils.gpu_ops import csr_to_torch, dense_rows, iter_blocks

logger = logging.getLogger(__name__)

__all__ = ["ColikeSource", "PairCooccurrence"]


class PairCooccurrence:
    """Block co-occurrence of anchor likes with the likes / ratings of all items."""

    def __init__(self, likes: sp.csr_matrix, rated: sp.csr_matrix, device: str, block: int) -> None:
        self.device = torch.device(device)
        self.block = block
        self.likes_t = likes.T.tocsr()  # items x users
        self.likes_t_gpu = csr_to_torch(self.likes_t, self.device)
        self.rated_t_gpu = csr_to_torch(rated.T.tocsr(), self.device)
        self.n_likes = np.asarray(likes.sum(axis=0)).ravel().astype(np.float32)
        self.n_rated = np.asarray(rated.sum(axis=0)).ravel().astype(np.float32)

    @torch.no_grad()
    def block_counts(self, anchors: np.ndarray, with_rated: bool) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """``colike`` (and ``corate``) of ``anchors`` with every item: ``(len(anchors), n_items)``."""
        anchor_users = dense_rows(self.likes_t, anchors, self.device)  # (b, users)
        colike = (self.likes_t_gpu @ anchor_users.T).T
        corate = (self.rated_t_gpu @ anchor_users.T).T if with_rated else None
        return colike, corate

    def pair_counts(self, indptr: np.ndarray, cand: np.ndarray, with_rated: bool = True) -> Dict[str, np.ndarray]:
        """``colike`` (and ``corate``) for the pairs of a CSR list structure (anchor rows).

        ``corate`` multiplies by the much denser rating matrix; skip it when only ``colike`` is needed.
        """
        n_anchors = len(indptr) - 1
        out = {"colike": np.zeros(len(cand), dtype=np.float32)}
        if with_rated:
            out["corate"] = np.zeros(len(cand), dtype=np.float32)
        for start, end in iter_blocks(n_anchors, self.block):
            lo, hi = indptr[start], indptr[end]
            if hi == lo:
                continue
            c_like, c_rate = self.block_counts(np.arange(start, end), with_rated=with_rated)
            rows = torch.from_numpy(np.repeat(np.arange(end - start), np.diff(indptr[start : end + 1]))).to(self.device)
            cols = torch.from_numpy(cand[lo:hi].astype(np.int64)).to(self.device)
            out["colike"][lo:hi] = c_like[rows, cols].cpu().numpy()
            if with_rated:
                out["corate"][lo:hi] = c_rate[rows, cols].cpu().numpy()
        return out


@register_source("colike")
class ColikeSource(I2ISource):
    def fit(self, data: HistoryData) -> "ColikeSource":
        self.cooc = PairCooccurrence(data.likes, data.rated, data.device, self.cfg.block)
        return self

    def _cosine(self, colike: torch.Tensor, anchors: np.ndarray, cols: torch.Tensor | None = None) -> torch.Tensor:
        n_likes = torch.from_numpy(self.cooc.n_likes).to(colike.device)
        left = n_likes[torch.from_numpy(anchors).to(colike.device)]
        right = n_likes if cols is None else n_likes[cols]
        if cols is None:
            denom = torch.sqrt(left[:, None] * right[None, :]) + self.cfg.shrink
        else:
            denom = torch.sqrt(left * right) + self.cfg.shrink
        return colike / denom

    @torch.no_grad()
    def neighbors(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        n_items = len(self.cooc.n_likes)
        idx = np.empty((n_items, k), dtype=np.int64)
        val = np.empty((n_items, k), dtype=np.float32)
        for start, end in iter_blocks(n_items, self.cfg.block):
            anchors = np.arange(start, end)
            colike, _ = self.cooc.block_counts(anchors, with_rated=False)
            sim = self._cosine(colike, anchors)
            sim.masked_fill_(colike <= 0, -torch.inf)  # never co-liked: not a neighbour
            rows = torch.arange(end - start, device=sim.device)
            sim[rows, rows + start] = -torch.inf
            top = torch.topk(sim, k, dim=1)
            idx[start:end] = top.indices.cpu().numpy()
            val[start:end] = top.values.cpu().numpy()
        return idx, val

    def pair_scores(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Shrunk cosine for arbitrary pairs (pairs are grouped by anchor internally)."""
        order = np.argsort(a, kind="stable")
        a_s, b_s = a[order], b[order]
        indptr = np.searchsorted(a_s, np.arange(len(self.cooc.n_likes) + 1))
        colike = self.cooc.pair_counts(indptr, b_s, with_rated=False)["colike"]
        n_likes = self.cooc.n_likes
        sim = colike / (np.sqrt(n_likes[a_s] * n_likes[b_s]) + self.cfg.shrink)
        out = np.empty(len(a), dtype=np.float32)
        out[order] = sim
        return out
