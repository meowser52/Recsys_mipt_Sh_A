"""Evaluation of top-K recommendations against a world's targets, plus summary tables.

Every variant is evaluated on the same users (``World.eval_users``) with the same rules:
known items are never recommended, the relevant items are ALL target likes of the user
(also the ones no candidate generator reached), metrics are averaged over users.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from utils.gpu_ops import dense_rows, iter_blocks
from utils.metrics import bootstrap_ci, catalog_coverage, hits_matrix, paired_bootstrap, ranking_metrics
from utils.split import World

logger = logging.getLogger(__name__)

__all__ = ["evaluate_topk", "paired_table", "popular_topk", "summary_table", "topk_from_scores"]


def evaluate_topk(topk: np.ndarray, world: World, users: np.ndarray) -> Dict[str, np.ndarray]:
    """Per-user metrics of ``topk`` (rows aligned with ``users``; -1 = empty slot)."""
    relevant = world.target_likes[users]
    out = ranking_metrics(topk, relevant)
    rated_hits = hits_matrix(topk, world.target_rated[users]).sum(axis=1)
    like_hits = hits_matrix(topk, relevant).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        out["like_share_rated"] = np.where(rated_hits > 0, like_hits / rated_hits, np.nan)
    out["rated_share"] = rated_hits / topk.shape[1]
    return out


def summary_table(
    results: Dict[str, Dict[str, np.ndarray]],
    topks: Optional[Dict[str, np.ndarray]] = None,
    n_items: Optional[int] = None,
    n_boot: int = 1000,
    seed: int = 0,
) -> pd.DataFrame:
    """Mean metrics per variant with 95% bootstrap CIs for NDCG and Recall."""
    rows = []
    for name, per_user in results.items():
        row = {"variant": name}
        for metric in ("ndcg", "recall"):
            mean, lo, hi = bootstrap_ci(per_user[metric], n_boot=n_boot, seed=seed)
            row[f"{metric}@10"] = mean
            row[f"{metric}_ci"] = f"[{lo:.4f}, {hi:.4f}]"
        row["hit_rate@10"] = float(per_user["hit_rate"].mean())
        row["mrr@10"] = float(per_user["mrr"].mean())
        row["precision@10"] = float(per_user["precision"].mean())
        # micro ratio sum(like hits) / sum(rated hits) over all users: precision = rated_share * like_share_rated
        row["like_share_rated"] = float(per_user["precision"].sum() / max(per_user["rated_share"].sum(), 1e-12))
        row["rated_share"] = float(per_user["rated_share"].mean())
        if topks is not None and n_items is not None:
            row["coverage"] = catalog_coverage(topks[name], n_items)
        rows.append(row)
    return pd.DataFrame(rows).set_index("variant")


def paired_table(
    results: Dict[str, Dict[str, np.ndarray]], reference: str, metric: str = "ndcg", seed: int = 0
) -> pd.DataFrame:
    """Paired bootstrap of every variant against ``reference`` on the same users."""
    ref = results[reference][metric]
    rows = []
    for name, per_user in results.items():
        if name == reference:
            continue
        rows.append({"variant": name, **paired_bootstrap(per_user[metric], ref, seed=seed)})
    return pd.DataFrame(rows).set_index("variant")


@torch.no_grad()
def topk_from_scores(cand: np.ndarray, score: np.ndarray, k: int) -> np.ndarray:
    """Top-``k`` of a per-user candidate pool by ``score`` (both ``(n_users, M)``; -1 = padding)."""
    s = np.where(cand >= 0, score, -np.inf)
    order = np.argsort(-s, axis=1, kind="stable")[:, :k]
    top = np.take_along_axis(cand, order, axis=1)
    top_s = np.take_along_axis(s, order, axis=1)
    top[~np.isfinite(top_s)] = -1
    return top


@torch.no_grad()
def popular_topk(
    item_score: np.ndarray, known_rated: sp.csr_matrix, users: np.ndarray, k: int, device: str, block: int = 4096
) -> np.ndarray:
    """Most popular items (by ``item_score``) the user has not rated yet."""
    scores = torch.from_numpy(item_score.astype(np.float32)).to(device)
    out = np.empty((len(users), k), dtype=np.int64)
    for start, end in iter_blocks(len(users), block):
        batch = users[start:end]
        s = scores[None, :].repeat(len(batch), 1)
        s.masked_fill_(dense_rows(known_rated, batch, device) > 0, -torch.inf)
        out[start:end] = torch.topk(s, k, dim=1).indices.cpu().numpy()
    return out
