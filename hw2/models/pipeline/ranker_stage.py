"""Ranker stage: pair values of a pool variant, training frame, chunked ranking of a world."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import torch

from models.candidates import I2ILists
from models.gbdt import GBDTModel
from models.pipeline.context import Context
from models.pipeline.lists_stage import order_values, pad_with, recall_at, user_pool
from models.ranker import UserModels, build_pool_frame, fit_ranker, ranker_features, scores_to_topk
from utils.gpu_ops import iter_blocks

logger = logging.getLogger(__name__)

__all__ = ["PoolVariant", "make_variant", "rank_world", "train_ranker", "user_models", "variant_frame"]

PAIR_COLUMNS = (
    "base",
    "sim_colike",
    "sim_ials",
    "sim_lightgcn",
    "e5_full",
    "tfidf_full",
    "cond_like",
    "lift",
    "exposure",
)


@dataclass
class PoolVariant:
    """Candidate lists of one pipeline variant: pair mask and the per-pair ranker inputs."""

    name: str
    keep: Optional[np.ndarray]
    values: Dict[str, np.ndarray]  # pos_base drives the pool; all are aggregated into features


def make_variant(
    ctx: Context, lists: I2ILists, name: str, keep: Optional[np.ndarray], p_rel: np.ndarray, attr: np.ndarray
) -> PoolVariant:
    agg_k = ctx.cfg.candidates.agg_k
    pairs = lists.pairs
    values = {
        "pos_base": order_values(lists, pairs["base"].to_numpy(), keep, agg_k),
        "pos_rel": order_values(lists, p_rel, keep, agg_k),
        "pos_attr": order_values(lists, attr, keep, agg_k),
        "p_rel": p_rel.astype(np.float32),
        "attr": attr.astype(np.float32),
    }
    for col in PAIR_COLUMNS:
        values[col] = pairs[col].to_numpy(np.float32)
    return PoolVariant(name=name, keep=keep, values=values)


def user_models(ctx: Context) -> UserModels:
    e5 = torch.nn.functional.normalize(torch.from_numpy(ctx.text.e5_full).to(ctx.device), dim=1)
    return UserModels(ials=ctx.sources["ials"], lightgcn=ctx.sources["lightgcn"], e5=e5)


def variant_frame(
    ctx: Context,
    world_name: str,
    users: np.ndarray,
    lists: I2ILists,
    variant: PoolVariant,
    models: UserModels,
    with_labels: bool,
) -> Tuple[pd.DataFrame, np.ndarray]:
    """Pool (top-M by the base-order position score) and its feature frame."""
    world = ctx.worlds[world_name]
    c = ctx.cfg.candidates
    cand, score = user_pool(ctx, world, users, lists, variant.values["pos_base"], variant.keep, c.pool_size)
    frame = build_pool_frame(
        world,
        users,
        lists,
        variant.values,
        variant.keep,
        cand,
        score,
        ctx.stats,
        models,
        ctx.device,
        with_labels,
        c.max_block_users,
        c.max_block_triples,
    )
    return frame, cand


def train_ranker(
    ctx: Context, lists: I2ILists, variant: PoolVariant, models: UserModels
) -> Tuple[GBDTModel, pd.DataFrame]:
    """LambdaMART on G2 users in the world (H+V -> A)."""
    start = time.time()
    frame, _ = variant_frame(ctx, "fit", ctx.users["ranker_train"], lists, variant, models, with_labels=True)
    logger.info(
        "ranker frame (%s): %d rows x %d columns in %.0fs",
        variant.name,
        len(frame),
        frame.shape[1],
        time.time() - start,
    )
    features = ranker_features(frame)
    model = fit_ranker(frame, features, ctx.cfg.ranker, ctx.device)
    summary = pd.DataFrame(
        {
            "rows": [len(frame)],
            "users": [frame["user"].nunique()],
            "positives": [int(frame["label"].sum())],
            "users_with_positive": [int(frame.groupby("user")["label"].max().sum())],
            "best_iteration": [model.best_iteration],
        },
        index=[variant.name],
    )
    return model, summary


def rank_world(
    ctx: Context,
    world_name: str,
    users: np.ndarray,
    lists: I2ILists,
    variant: PoolVariant,
    models: UserModels,
    model: GBDTModel,
    fallback: np.ndarray,
) -> Dict[str, object]:
    """Top-k of the ranker for ``users`` (chunked), padded with popular items; also the pool recall."""
    k = ctx.cfg.eval.k
    m = ctx.cfg.candidates.pool_size
    world = ctx.worlds[world_name]
    topk = np.full((len(users), k), -1, dtype=np.int64)
    pool_recall = np.zeros(len(users))
    for start, end in iter_blocks(len(users), ctx.cfg.ranker.predict_block_users):
        batch = users[start:end]
        frame, cand = variant_frame(ctx, world_name, batch, lists, variant, models, with_labels=False)
        pred = model.predict(frame)
        topk[start:end] = scores_to_topk(frame, pred, batch, m, k)
        pool_recall[start:end] = recall_at(cand, world, batch, [m])[m]
        logger.info("ranked %s users %d-%d of %d", world_name, start, end, len(users))
    padded, n_padded = pad_with(topk, fallback)
    return {"topk": padded, "n_padded": n_padded, "pool_recall": pool_recall}
