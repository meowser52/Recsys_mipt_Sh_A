"""GPU building blocks: block top-k similarity, co-occurrence blocks, list expansion.

Everything is processed in row blocks so that the peak GPU memory stays at a few GB
(the server GPUs are shared with other jobs).
"""

from __future__ import annotations

import logging
import warnings
from typing import Iterator, Tuple

import numpy as np
import scipy.sparse as sp
import torch

logger = logging.getLogger(__name__)

__all__ = [
    "csr_contains",
    "csr_to_torch",
    "dense_mask",
    "dense_rows",
    "expand_ranges",
    "iter_blocks",
    "rowwise_dot",
    "sparse_pair_dot",
    "topk_dot",
]


def csr_contains(mat: sp.csr_matrix, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Boolean: is ``(rows[i], cols[i])`` a stored entry of ``mat`` (CPU, vectorised)."""
    mat = mat.tocsr()
    mat.sort_indices()
    n_cols = mat.shape[1]
    keys = np.repeat(np.arange(mat.shape[0], dtype=np.int64), np.diff(mat.indptr)) * n_cols + mat.indices
    query = rows.astype(np.int64) * n_cols + cols.astype(np.int64)
    if len(keys) == 0:
        return np.zeros(len(query), dtype=bool)
    pos = np.minimum(np.searchsorted(keys, query), len(keys) - 1)
    return keys[pos] == query


def iter_blocks(n: int, block: int) -> Iterator[Tuple[int, int]]:
    for start in range(0, n, block):
        yield start, min(start + block, n)


def csr_to_torch(mat: sp.csr_matrix, device: torch.device | str) -> torch.Tensor:
    """scipy CSR -> torch sparse CSR (float32) on ``device``."""
    mat = mat.tocsr()
    with warnings.catch_warnings():  # "sparse CSR support is in beta"
        warnings.simplefilter("ignore", UserWarning)
        return torch.sparse_csr_tensor(
            torch.from_numpy(mat.indptr.astype(np.int64)),
            torch.from_numpy(mat.indices.astype(np.int64)),
            torch.from_numpy(mat.data.astype(np.float32)),
            size=mat.shape,
            check_invariants=False,
        ).to(device)


def dense_mask(mat: sp.csr_matrix, rows: np.ndarray, device: torch.device | str) -> torch.Tensor:
    """Boolean ``(len(rows), n_cols)`` mask of the stored entries of the selected CSR rows."""
    sub = mat[rows]
    out = torch.zeros(sub.shape, dtype=torch.bool, device=device)
    r = torch.from_numpy(np.repeat(np.arange(sub.shape[0]), np.diff(sub.indptr))).to(device)
    c = torch.from_numpy(sub.indices.astype(np.int64)).to(device)
    out[r, c] = True
    return out


def dense_rows(mat: sp.csr_matrix, rows: np.ndarray, device: torch.device | str) -> torch.Tensor:
    """Selected CSR rows as a dense float32 tensor; only the non-zeros are transferred."""
    sub = mat[rows]
    out = torch.zeros(sub.shape, dtype=torch.float32, device=device)
    r = torch.from_numpy(np.repeat(np.arange(sub.shape[0]), np.diff(sub.indptr))).to(device)
    c = torch.from_numpy(sub.indices.astype(np.int64)).to(device)
    out[r, c] = torch.from_numpy(sub.data.astype(np.float32)).to(device)
    return out


@torch.no_grad()
def topk_dot(
    left: torch.Tensor,
    right: torch.Tensor,
    k: int,
    block: int = 2048,
    exclude_self: bool = True,
    valid_right: torch.Tensor | None = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Top-``k`` columns of ``left @ right.T`` for every row (``left`` and ``right`` on GPU).

    ``exclude_self`` masks the diagonal (rows and columns index the same items);
    ``valid_right`` (bool, len(right)) masks columns that may not be returned.
    """
    n = left.shape[0]
    idx = np.empty((n, k), dtype=np.int64)
    val = np.empty((n, k), dtype=np.float32)
    for start, end in iter_blocks(n, block):
        scores = left[start:end] @ right.T
        if exclude_self:
            rows = torch.arange(end - start, device=scores.device)
            scores[rows, rows + start] = -torch.inf
        if valid_right is not None:
            scores.masked_fill_(~valid_right[None, :], -torch.inf)
        top = torch.topk(scores, k, dim=1)
        idx[start:end] = top.indices.cpu().numpy()
        val[start:end] = top.values.float().cpu().numpy()
    return idx, val


@torch.no_grad()
def rowwise_dot(
    left: torch.Tensor, right: torch.Tensor, a: np.ndarray, b: np.ndarray, chunk: int = 1 << 16
) -> np.ndarray:
    """``(left[a_i] * right[b_i]).sum()`` for every pair ``(a_i, b_i)``.

    A chunk gathers ``chunk x d`` rows from both sides (65k x 768 float32 = 0.2 GB each).
    """
    out = np.empty(len(a), dtype=np.float32)
    for start, end in iter_blocks(len(a), chunk):
        ia = torch.from_numpy(a[start:end].astype(np.int64)).to(left.device)
        ib = torch.from_numpy(b[start:end].astype(np.int64)).to(left.device)
        out[start:end] = (left[ia].float() * right[ib].float()).sum(1).cpu().numpy()
    return out


@torch.no_grad()
def sparse_pair_dot(
    mat: sp.csr_matrix, indptr: np.ndarray, cand: np.ndarray, device: torch.device | str, block: int = 512
) -> np.ndarray:
    """``<mat[a], mat[c]>`` for the pairs of a CSR list structure (rows of ``mat`` = items).

    For a block of anchors the anchor rows are densified and multiplied by the whole
    sparse matrix on the GPU, then the needed entries are gathered.
    """
    mat = mat.tocsr()
    gpu = csr_to_torch(mat, device)
    out = np.zeros(len(cand), dtype=np.float32)
    n_anchors = len(indptr) - 1
    for start, end in iter_blocks(n_anchors, block):
        lo, hi = int(indptr[start]), int(indptr[end])
        if hi == lo:
            continue
        dense = dense_rows(mat, np.arange(start, end), device)  # (b, n_features)
        prod = gpu @ dense.T.contiguous()  # (n_items, b)
        rows = torch.from_numpy(np.repeat(np.arange(end - start), np.diff(indptr[start : end + 1]))).to(prod.device)
        cols = torch.from_numpy(cand[lo:hi].astype(np.int64)).to(prod.device)
        out[lo:hi] = prod[cols, rows].cpu().numpy()
    return out


def expand_ranges(starts: torch.Tensor, counts: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Concatenate ``arange(starts[i], starts[i] + counts[i])`` for all ``i``.

    Returns ``(owner, index)``: the position ``i`` each element came from and the element.
    """
    owner = torch.repeat_interleave(torch.arange(len(counts), device=counts.device), counts)
    offsets = torch.cumsum(counts, 0) - counts
    index = starts[owner] + (torch.arange(len(owner), device=counts.device) - offsets[owner])
    return owner, index
