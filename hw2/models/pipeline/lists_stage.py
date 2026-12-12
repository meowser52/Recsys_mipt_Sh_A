"""User candidates from the i2i lists: position aggregation, Recall@M, fusion selection, list baselines.

A list order is a per-pair score plus an optional pair mask (the relevance filter). The
user score of a candidate is ``sum over known likes a of 1 / (agg_k + pos_a(c))`` with the
1-based position of ``c`` in the (filtered) list of ``a`` sorted by that order -- the same
rule for the base, relevance and attractiveness orders, so the rows of the final table
differ only in the order of the lists.
"""

from __future__ import annotations

import logging
from typing import Dict, Iterable, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch

from models.candidates import I2ILists, list_positions, rrf_score, source_membership
from models.pipeline.context import Context
from models.user_candidates import iter_triples, pool_candidates
from utils.evaluation import evaluate_topk, popular_topk
from utils.gpu_ops import dense_mask
from utils.metrics import hits_matrix
from utils.split import World

logger = logging.getLogger(__name__)

__all__ = [
    "fusion_selection",
    "list_topk",
    "order_values",
    "pad_with",
    "popular_fallback",
    "position_values",
    "reachable",
    "recall_at",
    "source_table",
    "user_pool",
    "world_popular",
]


def position_values(pos: np.ndarray, agg_k: float) -> np.ndarray:
    """``1 / (agg_k + position)`` with 1-based positions; 0 for pairs outside the list."""
    return np.where(pos >= 0, 1.0 / (agg_k + pos + 1.0), 0.0).astype(np.float32)


def order_values(lists: I2ILists, score: np.ndarray, keep: Optional[np.ndarray], agg_k: float) -> np.ndarray:
    pairs = lists.pairs
    pos = list_positions(pairs["anchor"].to_numpy(), pairs["cand"].to_numpy(), score, keep)
    return position_values(pos, agg_k)


def user_pool(
    ctx: Context,
    world: World,
    users: np.ndarray,
    lists: I2ILists,
    values: np.ndarray,
    keep: Optional[np.ndarray],
    size: int,
) -> Tuple[np.ndarray, np.ndarray]:
    c = ctx.cfg.candidates
    return pool_candidates(
        world.known_likes,
        world.known_rated,
        lists,
        values,
        users,
        size,
        ctx.device,
        keep,
        "sum",
        c.max_block_users,
        c.max_block_triples,
    )


def recall_at(cand: np.ndarray, world: World, users: np.ndarray, sizes: Iterable[int]) -> Dict[int, np.ndarray]:
    """Per-user Recall@M for every ``M`` (pools are sorted, so the top-M is a prefix)."""
    rel = world.target_likes[users]
    cum = np.cumsum(hits_matrix(cand, rel), axis=1)
    n_rel = np.maximum(np.diff(rel.indptr), 1)
    return {m: cum[:, min(m, cand.shape[1]) - 1] / n_rel for m in sizes}


@torch.no_grad()
def reachable(
    ctx: Context, world: World, users: np.ndarray, lists: I2ILists, keep: Optional[np.ndarray]
) -> pd.DataFrame:
    """Uncut candidate set of every user: its size and the share of target likes it contains."""
    c = ctx.cfg.candidates
    n_items = lists.indptr.shape[0] - 1
    sizes, reach = np.zeros(len(users)), np.zeros(len(users))
    offset = 0
    for tri in iter_triples(world.known_likes, lists, users, ctx.device, keep, c.max_block_users, c.max_block_triples):
        b = len(tri.users)
        present = torch.zeros(b * n_items, dtype=torch.bool, device=ctx.device)
        present[tri.row * n_items + tri.cand] = True
        present = present.view(b, n_items) & ~dense_mask(world.known_rated, tri.users, ctx.device)
        target = dense_mask(world.target_likes, tri.users, ctx.device)
        sizes[offset : offset + b] = present.sum(1).cpu().numpy()
        reach[offset : offset + b] = ((present & target).sum(1) / target.sum(1).clamp_min(1)).cpu().numpy()
        offset += b
    return pd.DataFrame({"user": users, "candidates": sizes, "reachable_recall": reach})


def fusion_selection(ctx: Context, lists: I2ILists, users: np.ndarray, world_name: str = "valid") -> pd.DataFrame:
    """Recall@M of the unfiltered base-order pool on the selection users for the (rrf_k, agg_k) grid."""
    cfg = ctx.cfg.candidates
    world = ctx.worlds[world_name]
    pairs = lists.pairs
    rows = []
    for rrf_k in cfg.rrf_k_grid:
        base = rrf_score(pairs, cfg.sources, cfg.k_per_source, rrf_k)
        pos = list_positions(pairs["anchor"].to_numpy(), pairs["cand"].to_numpy(), base)
        for agg_k in cfg.agg_k_grid:
            cand, _ = user_pool(ctx, world, users, lists, position_values(pos, agg_k), None, cfg.pool_size)
            metrics = evaluate_topk(cand[:, : ctx.cfg.eval.k], world, users)
            rows.append(
                {
                    "rrf_k": rrf_k,
                    "agg_k": agg_k,
                    f"recall@{cfg.pool_size}": float(
                        recall_at(cand, world, users, [cfg.pool_size])[cfg.pool_size].mean()
                    ),
                    "ndcg@10": float(metrics["ndcg"].mean()),
                }
            )
            logger.info("fusion rrf_k=%g agg_k=%g: %s", rrf_k, agg_k, rows[-1])
    return pd.DataFrame(rows)


def source_table(ctx: Context, lists: I2ILists, users: np.ndarray, world: World, sizes: Sequence[int]) -> pd.DataFrame:
    """Every source alone, the union and the union without each source: list length and Recall@M."""
    cfg = ctx.cfg.candidates
    pairs = lists.pairs
    member = source_membership(pairs, cfg.sources, cfg.k_per_source)
    anchor_of = pairs["anchor"].to_numpy()
    variants: Dict[str, Tuple[Optional[np.ndarray], Sequence[str]]] = {
        name: (member[name], [name]) for name in cfg.sources
    }
    variants["union"] = (None, cfg.sources)
    for name in cfg.sources:
        others = [s for s in cfg.sources if s != name]
        keep = np.zeros(len(pairs), dtype=bool)
        for s in others:
            keep |= member[s]
        variants[f"union without {name}"] = (keep, others)
    rows = []
    for label, (keep, srcs) in variants.items():
        score = rrf_score(pairs, srcs, cfg.k_per_source, cfg.rrf_k)
        values = order_values(lists, score, keep, cfg.agg_k)
        cand, _ = user_pool(ctx, world, users, lists, values, keep, max(sizes))
        rec = recall_at(cand, world, users, sizes)
        kept = np.ones(len(pairs), dtype=bool) if keep is None else keep
        lengths = np.bincount(anchor_of[kept], minlength=len(lists.indptr) - 1)
        rows.append(
            {
                "variant": label,
                "mean_list_len": float(lengths.mean()),
                **{f"recall@{m}": float(r.mean()) for m, r in rec.items()},
            }
        )
        logger.info("sources %s: %s", label, rows[-1])
    return pd.DataFrame(rows).set_index("variant")


def world_popular(world: World) -> np.ndarray:
    """Item popularity in the known history of the world (number of likes)."""
    return np.asarray(world.known_likes.sum(axis=0)).ravel().astype(np.float32)


def pad_with(topk: np.ndarray, fallback: np.ndarray) -> Tuple[np.ndarray, int]:
    """Fill ``-1`` slots with the first fallback items not already in the row."""
    out = topk.copy()
    rows = np.flatnonzero((out < 0).any(axis=1))
    for r in rows:
        have = set(out[r][out[r] >= 0].tolist())
        extra = [i for i in fallback[r] if i not in have]
        missing = np.flatnonzero(out[r] < 0)
        out[r, missing] = extra[: len(missing)]
    return out, len(rows)


def list_topk(
    ctx: Context,
    world: World,
    users: np.ndarray,
    lists: I2ILists,
    values: np.ndarray,
    keep: Optional[np.ndarray],
    fallback: np.ndarray,
) -> Tuple[np.ndarray, int]:
    """Top-k of a list baseline, padded with the popular items for short candidate sets."""
    k = ctx.cfg.eval.k
    cand, _ = user_pool(ctx, world, users, lists, values, keep, k)
    return pad_with(cand, fallback)


def popular_fallback(ctx: Context, world: World, users: np.ndarray, extra: int = 10) -> np.ndarray:
    """Most liked items of the world's history the user has not rated (top ``k + extra``)."""
    return popular_topk(world_popular(world), world.known_rated, users, ctx.cfg.eval.k + extra, ctx.device)
