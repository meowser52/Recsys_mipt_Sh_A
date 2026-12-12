"""User candidates from the i2i lists of the known likes, computed on the GPU.

For a block of users every (user, anchor) pair of the known history is expanded into the
anchor's list, giving (user, anchor, candidate, pair) triples; a boolean pair mask
restricts the expansion to a filtered list. The triples are scattered into a dense
``(block, n_items)`` matrix to score candidates and pick a top-``M`` pool, or reduced into
per-(user, slot) aggregates for the ranker features. Already rated (known) items are never
candidates. Blocks are sized by the number of triples, so heavy users do not blow up the
GPU memory.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, Iterator, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
import torch

from models.candidates import I2ILists
from utils.gpu_ops import dense_mask, expand_ranges

logger = logging.getLogger(__name__)

__all__ = ["Triples", "aggregate_over_anchors", "iter_triples", "iter_user_blocks", "pool_candidates"]


def _to_device(values: np.ndarray, dtype: type, device: str) -> torch.Tensor:
    """Array -> tensor on ``device``; read-only views (pandas columns) are copied first."""
    return torch.from_numpy(np.require(values, dtype=dtype, requirements=["W"])).to(device)


@dataclass
class Triples:
    """(user row inside the block, anchor, candidate, pair index) for one user block."""

    users: np.ndarray  # global user ids of the block
    row: torch.Tensor
    cand: torch.Tensor
    pair: torch.Tensor
    anchor: torch.Tensor


def iter_user_blocks(
    known_likes: sp.csr_matrix, list_lengths: np.ndarray, users: np.ndarray, max_users: int, max_triples: int
) -> Iterator[Tuple[int, int]]:
    """Consecutive ``[start, end)`` slices of ``users`` with at most ``max_triples`` expanded triples."""
    load = np.asarray(known_likes[users] @ list_lengths.astype(np.float64)).ravel()
    start = 0
    while start < len(users):
        csum = np.cumsum(load[start : start + max_users])
        n = max(int(np.searchsorted(csum, max_triples, side="right")), 1)
        yield start, start + n
        start += n


def iter_triples(
    known_likes: sp.csr_matrix,
    lists: I2ILists,
    users: np.ndarray,
    device: str,
    pair_mask: Optional[np.ndarray] = None,
    max_users: int = 2048,
    max_triples: int = 30_000_000,
) -> Iterator[Triples]:
    indptr = torch.from_numpy(lists.indptr).to(device)
    cand_all = torch.from_numpy(lists.pairs["cand"].to_numpy().astype(np.int64)).to(device)
    mask = None if pair_mask is None else _to_device(pair_mask, bool, device)
    if pair_mask is None:
        lengths = np.diff(lists.indptr)
    else:
        kept = np.r_[0, np.cumsum(np.asarray(pair_mask, dtype=np.int64))]
        lengths = kept[lists.indptr[1:]] - kept[lists.indptr[:-1]]
    for start, end in iter_user_blocks(known_likes, lengths, users, max_users, max_triples):
        batch = users[start:end]
        sub = known_likes[batch]
        row_of_anchor = torch.from_numpy(np.repeat(np.arange(len(batch)), np.diff(sub.indptr))).to(device)
        anchors = torch.from_numpy(sub.indices.astype(np.int64)).to(device)
        counts = indptr[anchors + 1] - indptr[anchors]
        owner, pair = expand_ranges(indptr[anchors], counts)
        if mask is not None:
            keep = mask[pair]
            owner, pair = owner[keep], pair[keep]
        yield Triples(users=batch, row=row_of_anchor[owner], cand=cand_all[pair], pair=pair, anchor=anchors[owner])


@torch.no_grad()
def pool_candidates(
    known_likes: sp.csr_matrix,
    known_rated: sp.csr_matrix,
    lists: I2ILists,
    pair_score: np.ndarray,
    users: np.ndarray,
    pool_size: int,
    device: str,
    pair_mask: Optional[np.ndarray] = None,
    reduce: str = "sum",
    max_users: int = 2048,
    max_triples: int = 30_000_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Top-``pool_size`` candidates per user by the sum (or max) of ``pair_score`` over anchors.

    Returns ``(cand, score)`` of shape ``(len(users), pool_size)``; rows with fewer
    candidates are padded with ``-1`` / ``-inf``. Ties are broken by the item id.
    """
    n_items = known_likes.shape[1]
    values = _to_device(pair_score, np.float32, device)
    out_c = np.full((len(users), pool_size), -1, dtype=np.int64)
    out_s = np.full((len(users), pool_size), -np.inf, dtype=np.float32)
    offset = 0
    tie = torch.arange(n_items, device=device, dtype=torch.float32) * 1e-12  # deterministic tie break
    for tri in iter_triples(known_likes, lists, users, device, pair_mask, max_users, max_triples):
        b = len(tri.users)
        flat = tri.row * n_items + tri.cand
        score = torch.zeros(b * n_items, device=device, dtype=torch.float64)
        if reduce == "sum":
            score.index_add_(0, flat, values[tri.pair].double())
        else:
            score.fill_(-torch.inf)
            score.scatter_reduce_(0, flat, values[tri.pair].double(), reduce="amax")
        present = torch.zeros(b * n_items, dtype=torch.bool, device=device)
        present[flat] = True
        score = score.view(b, n_items)
        score.sub_(tie.double())
        # masked_fill_ needs no index tensors (boolean indexing would materialise ~1e8 indices per block)
        score.masked_fill_(~present.view(b, n_items), -torch.inf)
        score.masked_fill_(dense_mask(known_rated, tri.users, device), -torch.inf)
        k = min(pool_size, n_items)
        top = torch.topk(score, k, dim=1)
        cand = top.indices.cpu().numpy()
        val = top.values.float().cpu().numpy()
        cand[~np.isfinite(val)] = -1
        out_c[offset : offset + b, :k] = cand
        out_s[offset : offset + b, :k] = val
        offset += b
        del score, present
    return out_c, out_s


@torch.no_grad()
def aggregate_over_anchors(
    known_likes: sp.csr_matrix,
    lists: I2ILists,
    pair_values: Dict[str, np.ndarray],
    cand: np.ndarray,
    users: np.ndarray,
    device: str,
    pair_mask: Optional[np.ndarray] = None,
    reducers: Sequence[str] = ("sum", "max"),
    max_users: int = 2048,
    max_triples: int = 30_000_000,
) -> Dict[str, np.ndarray]:
    """Aggregate per-pair values over the anchors that bring each pooled candidate.

    ``cand`` is the ``(len(users), M)`` pool. Returns ``n_anchors`` (count) and, for every
    value, ``<name>_<reducer>`` arrays of shape ``(len(users), M)``; candidates brought by no
    anchor get 0 (sum/count) or NaN (max/min).
    """
    n_items = known_likes.shape[1]
    m = cand.shape[1]
    vals = {k: _to_device(v, np.float32, device) for k, v in pair_values.items()}
    out: Dict[str, np.ndarray] = {"n_anchors": np.zeros(cand.shape, dtype=np.float32)}
    for name in pair_values:
        for red in reducers:
            out[f"{name}_{red}"] = np.zeros(cand.shape, dtype=np.float32)
    offset = 0
    for tri in iter_triples(known_likes, lists, users, device, pair_mask, max_users, max_triples):
        b = len(tri.users)
        pool = torch.from_numpy(cand[offset : offset + b]).to(device)
        slot_of = torch.full((b, n_items), -1, dtype=torch.int32, device=device)
        rows = torch.arange(b, device=device)[:, None].expand(b, m)
        valid = pool >= 0
        slot_of[rows[valid], pool[valid]] = torch.arange(m, device=device, dtype=torch.int32)[None, :].expand(b, m)[
            valid
        ]
        slot = slot_of[tri.row, tri.cand].long()
        keep = slot >= 0
        flat = tri.row[keep] * m + slot[keep]
        pair = tri.pair[keep]
        count = torch.zeros(b * m, device=device).index_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
        out["n_anchors"][offset : offset + b] = count.view(b, m).cpu().numpy()
        for name, v in vals.items():
            x = v[pair]
            for red in reducers:
                if red == "sum":
                    acc = torch.zeros(b * m, device=device).index_add_(0, flat, x)
                elif red in ("max", "min"):
                    init = -torch.inf if red == "max" else torch.inf
                    acc = torch.full((b * m,), init, device=device)
                    acc.scatter_reduce_(0, flat, x, reduce="amax" if red == "max" else "amin")
                    acc.masked_fill_(~torch.isfinite(acc), torch.nan)
                else:
                    raise ValueError(f"unknown reducer {red!r}")
                out[f"{name}_{red}"][offset : offset + b] = acc.view(b, m).cpu().numpy()
        offset += b
        del slot_of
    return out
