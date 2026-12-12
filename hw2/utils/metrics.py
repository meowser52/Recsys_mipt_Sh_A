"""Top-K ranking metrics, grouped NDCG and bootstrap confidence intervals.

The top-K metrics are taken from HW1 (same definitions): binary relevance, ``IDCG`` over
``min(|rel|, k)`` ideal positions, Recall divides by the number of relevant items, so
relevant items that the candidate generator never produced still count in the denominator.
"""

from __future__ import annotations

from typing import Dict, Tuple

import numpy as np
import scipy.sparse as sp

__all__ = [
    "bootstrap_ci",
    "catalog_coverage",
    "grouped_ndcg",
    "hits_matrix",
    "paired_bootstrap",
    "ranking_metrics",
    "recall_at_m",
]


def hits_matrix(topk: np.ndarray, relevant: sp.csr_matrix) -> np.ndarray:
    """Boolean ``(n_users, k)``: is the item at each rank relevant for that user.

    ``relevant`` must have one row per row of ``topk`` (same order). Entries of ``topk``
    equal to ``-1`` (padding) never hit.
    """
    relevant = relevant.tocsr()
    relevant.sort_indices()
    n_rows, n_cols = relevant.shape
    if relevant.nnz == 0:
        return np.zeros(topk.shape, dtype=bool)
    rows = np.repeat(np.arange(n_rows, dtype=np.int64), np.diff(relevant.indptr))
    rel_keys = rows * n_cols + relevant.indices
    safe = np.where(topk >= 0, topk, 0).astype(np.int64)
    top_keys = np.arange(n_rows, dtype=np.int64)[:, None] * n_cols + safe
    pos = np.minimum(np.searchsorted(rel_keys, top_keys), len(rel_keys) - 1)
    return (rel_keys[pos] == top_keys) & (topk >= 0)


def ranking_metrics(topk: np.ndarray, relevant: sp.csr_matrix) -> Dict[str, np.ndarray]:
    """Per-user NDCG, Recall, HitRate, Precision and MRR at ``k = topk.shape[1]``."""
    k = topk.shape[1]
    hits = hits_matrix(topk, relevant)
    n_rel = np.diff(relevant.tocsr().indptr)
    if (n_rel == 0).any():
        raise ValueError("every evaluated user needs at least one relevant item")
    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = hits @ discounts
    idcg = np.cumsum(discounts)[np.minimum(n_rel, k) - 1]
    n_hits = hits.sum(axis=1)
    any_hit = hits.any(axis=1)
    mrr = np.zeros(len(hits))
    mrr[any_hit] = 1.0 / (hits[any_hit].argmax(axis=1) + 1.0)
    return {
        "ndcg": dcg / idcg,
        "recall": n_hits / n_rel,
        "hit_rate": (n_hits > 0).astype(np.float64),
        "precision": n_hits / k,
        "mrr": mrr,
    }


def recall_at_m(candidates: np.ndarray, relevant: sp.csr_matrix) -> np.ndarray:
    """Per-user share of relevant items present in the candidate pool (rows padded with -1)."""
    hits = hits_matrix(candidates, relevant)
    n_rel = np.diff(relevant.tocsr().indptr)
    return hits.sum(axis=1) / np.maximum(n_rel, 1)


def grouped_ndcg(group: np.ndarray, score: np.ndarray, gain: np.ndarray, k: int = 10) -> np.ndarray:
    """NDCG@k inside every group: items of a group are ordered by ``score`` (descending).

    ``group`` must be sorted (contiguous groups). Ties in ``score`` are broken by the
    original order, so pass rows in a random order for an unbiased tie break.
    Returns one value per group in order of first appearance; groups without positive gain
    get NaN.
    """
    group = np.asarray(group)
    if len(group) and (np.diff(group) < 0).any():
        raise ValueError("group must be sorted")
    order = np.lexsort((-np.asarray(score, dtype=np.float64), group))
    g_sorted, gain_sorted = group[order], np.asarray(gain, dtype=np.float64)[order]
    starts = np.flatnonzero(np.r_[True, g_sorted[1:] != g_sorted[:-1]])
    sizes = np.diff(np.r_[starts, len(g_sorted)])
    rank = np.arange(len(g_sorted)) - np.repeat(starts, sizes)
    discount = np.where(rank < k, 1.0 / np.log2(rank + 2.0), 0.0)
    dcg = np.add.reduceat(gain_sorted * discount, starts)
    ideal = gain_sorted[np.lexsort((-gain_sorted, g_sorted))]  # groups stay contiguous, gains descending
    idcg = np.add.reduceat(ideal * discount, starts)
    out = np.full(len(starts), np.nan)
    ok = idcg > 0
    out[ok] = dcg[ok] / idcg[ok]
    return out


def catalog_coverage(topk: np.ndarray, n_items: int) -> float:
    """Share of the catalogue that appears in at least one top-K list."""
    values = topk[topk >= 0]
    return float(np.unique(values).size / n_items)


def _resample_means(values: np.ndarray, n_boot: int, seed: int, chunk: int = 100) -> np.ndarray:
    """Means of ``n_boot`` bootstrap resamples of ``values`` (one entry per user), drawn in chunks.

    The same ``seed`` gives the same user resamples for every array of the same length, so
    variants evaluated on one user array are resampled in a paired way.
    """
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(n_boot, dtype=np.float64)
    for start in range(0, n_boot, chunk):
        size = min(chunk, n_boot - start)
        means[start : start + size] = values[rng.integers(0, n, size=(size, n))].mean(axis=1)
    return means


def bootstrap_ci(
    values: np.ndarray, n_boot: int = 1000, seed: int = 0, level: float = 0.95
) -> Tuple[float, float, float]:
    """Mean and percentile bootstrap CI over users."""
    values = np.asarray(values, dtype=np.float64)
    means = _resample_means(values, n_boot, seed)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    return float(values.mean()), float(lo), float(hi)


def paired_bootstrap(
    a: np.ndarray, b: np.ndarray, n_boot: int = 1000, seed: int = 0, level: float = 0.95
) -> Dict[str, float]:
    """Paired bootstrap of ``mean(a - b)`` over the same users.

    Two-sided p-value with the add-one correction, ``2 (1 + #extreme) / (n_boot + 1)``, where
    ``#extreme`` counts resampled means on the smaller side of zero: a Monte Carlo p-value is
    never exactly zero and cannot be resolved below ``2 / (n_boot + 1)``.
    """
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    means = _resample_means(diff, n_boot, seed)
    tail = (1.0 - level) / 2.0
    lo, hi = np.quantile(means, [tail, 1.0 - tail])
    n_extreme = min(int((means <= 0).sum()), int((means >= 0).sum()))
    p_value = min(1.0, 2.0 * (1 + n_extreme) / (n_boot + 1))
    return {"diff": float(diff.mean()), "lo": float(lo), "hi": float(hi), "p_value": float(p_value)}
