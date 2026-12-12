"""i2i lists: union of the per-source top-K neighbours and the base (fusion) score.

The lists are stored as one flat pair table sorted by anchor (CSR layout): row ``r`` of
the table is the pair ``(anchor[r], cand[r])``, ``indptr[a]:indptr[a + 1]`` are the rows of
anchor ``a``. Every per-pair array used later (features, relevance, attractiveness) is
aligned with this table; a filtered list is the same table with a boolean pair mask.

The order *inside* a list is given by a per-pair score (fusion score, relevance or
attractiveness); ``list_positions`` turns a score into 0-based positions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = ["I2ILists", "build_union", "csr_indptr", "list_positions", "rrf_score", "source_membership"]


def csr_indptr(anchor_sorted: np.ndarray, n_items: int) -> np.ndarray:
    """``indptr`` of a table sorted by anchor."""
    return np.searchsorted(anchor_sorted, np.arange(n_items + 1)).astype(np.int64)


@dataclass
class I2ILists:
    """Flat pair table (sorted by anchor) and its ``indptr``."""

    pairs: pd.DataFrame
    indptr: np.ndarray
    sources: Tuple[str, ...] = field(default_factory=tuple)

    @property
    def n_pairs(self) -> int:
        return len(self.pairs)

    def subset(self, keep: np.ndarray) -> "I2ILists":
        """Lists restricted to the pairs where ``keep`` is True (order preserved)."""
        pairs = self.pairs.loc[keep].reset_index(drop=True)
        return I2ILists(
            pairs=pairs, indptr=csr_indptr(pairs["anchor"].to_numpy(), len(self.indptr) - 1), sources=self.sources
        )

    def lengths(self) -> np.ndarray:
        return np.diff(self.indptr)


def build_union(neighbors: Dict[str, Tuple[np.ndarray, np.ndarray]], n_items: int, rrf_k: float) -> I2ILists:
    """Merge per-source neighbour lists into one table with per-source ranks and an RRF score.

    ``rank_<source>`` is the 0-based rank in that source's list (``K`` when absent),
    ``base = sum_s 1 / (rrf_k + rank_s + 1)`` over the sources that contain the pair.
    Neighbours with a non-finite score (e.g. no co-like at all) are dropped.
    """
    names = list(neighbors)
    keys, src_ids, ranks = [], [], []
    for s, name in enumerate(names):
        idx, val = neighbors[name]
        k = idx.shape[1]
        anchor = np.repeat(np.arange(n_items, dtype=np.int64), k)
        ok = np.isfinite(val.ravel())
        keys.append((anchor * n_items + idx.ravel())[ok])
        src_ids.append(np.full(int(ok.sum()), s, dtype=np.int8))
        ranks.append(np.tile(np.arange(k, dtype=np.int16), n_items)[ok])
        logger.info("source %s: %d neighbours kept of %d", name, int(ok.sum()), ok.size)
    key = np.concatenate(keys)
    uniq, inverse = np.unique(key, return_inverse=True)
    src = np.concatenate(src_ids)
    rank = np.concatenate(ranks)
    pairs = pd.DataFrame({"anchor": (uniq // n_items).astype(np.int32), "cand": (uniq % n_items).astype(np.int32)})
    n_sources = np.zeros(len(uniq), dtype=np.int8)
    k_max = max(neighbors[name][0].shape[1] for name in names)
    for s, name in enumerate(names):
        col = np.full(len(uniq), k_max, dtype=np.int16)
        sel = src == s
        col[inverse[sel]] = rank[sel]
        pairs[f"rank_{name}"] = col
        n_sources += (col < k_max).astype(np.int8)
    pairs["n_sources"] = n_sources
    pairs["base"] = rrf_score(pairs, names, k_max, rrf_k)
    indptr = csr_indptr(pairs["anchor"].to_numpy(), n_items)
    lengths = np.diff(indptr)
    logger.info(
        "i2i union: %d pairs, list length mean %.1f (min %d, max %d)",
        len(pairs),
        lengths.mean(),
        lengths.min(),
        lengths.max(),
    )
    return I2ILists(pairs=pairs, indptr=indptr, sources=tuple(names))


def rrf_score(
    pairs: pd.DataFrame, sources: Sequence[str], k: int, rrf_k: float, weights: Optional[Dict[str, float]] = None
) -> np.ndarray:
    """Reciprocal-rank fusion ``sum_s w_s / (rrf_k + rank_s + 1)`` over the sources containing the pair."""
    base = np.zeros(len(pairs), dtype=np.float64)
    for name in sources:
        rank = pairs[f"rank_{name}"].to_numpy()
        present = rank < k
        w = 1.0 if weights is None else weights.get(name, 1.0)
        base[present] += w / (rrf_k + rank[present] + 1.0)
    return base.astype(np.float32)


def source_membership(pairs: pd.DataFrame, sources: Sequence[str], k: int) -> Dict[str, np.ndarray]:
    """Boolean per pair: proposed by each source."""
    return {name: pairs[f"rank_{name}"].to_numpy() < k for name in sources}


def list_positions(
    anchor: np.ndarray, cand: np.ndarray, score: np.ndarray, keep: Optional[np.ndarray] = None
) -> np.ndarray:
    """0-based position of every pair in its anchor's list sorted by descending ``score``.

    Only pairs with ``keep`` are ranked (positions are recomputed inside the filtered list);
    the others get ``-1``. Ties are broken by the candidate id.
    """
    idx = np.arange(len(anchor)) if keep is None else np.flatnonzero(keep)
    order = idx[np.lexsort((cand[idx], -np.asarray(score, dtype=np.float64)[idx], anchor[idx]))]
    a_sorted = anchor[order]
    new = np.r_[True, a_sorted[1:] != a_sorted[:-1]] if len(order) else np.zeros(0, dtype=bool)
    starts = np.flatnonzero(new)
    group = np.cumsum(new) - 1
    pos = np.full(len(anchor), -1, dtype=np.int32)
    pos[order] = (np.arange(len(order)) - starts[group]).astype(np.int32)
    return pos
