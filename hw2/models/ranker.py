"""Final ranking of the user candidate pool with LambdaMART (XGBoost ``rank:ndcg``).

Rows are (user, candidate) pairs of the top-``M`` pool. The ranker is trained in the world
(H+V known -> A targets) and applied with more history (validation: H+A, test: everything),
so every user-level input is scale-free -- shares, means, maxima, sums divided by the
number of known likes, within-user standardised scores -- and the history size itself is
a separate feature. Features:

* aggregates over the anchors that bring the candidate: share of the user's anchors,
  position scores under the base / relevance / attractiveness orders (normalised sums),
  mean and max of relevance, attractiveness, fusion score, source similarities, text
  similarities and co-occurrence statistics;
* the pool position (percentile) and the normalised pool score;
* user-level model scores, computed by the same fold-in in every world: iALS and LightGCN
  (cosine and within-user z-score of the dot product), cosine of the candidate's e5
  embedding with the mean e5 vector of the known likes and of the known non-likes;
* candidate statistics (H likes / ratings / like rate, text lengths) and user statistics.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from models.candidates import I2ILists
from models.gbdt import GBDTModel, train_gbdt
from models.ials import IALSSource
from models.lightgcn import LightGCNSource
from models.pair_features import ItemStats
from models.user_candidates import aggregate_over_anchors
from utils.gpu_ops import csr_contains, csr_to_torch, iter_blocks
from utils.split import World

logger = logging.getLogger(__name__)

__all__ = ["UserModels", "build_pool_frame", "fit_ranker", "ranker_features", "scores_to_topk"]

ID_COLUMNS = ("user", "cand", "slot", "label", "target_rated")


@dataclass(frozen=True)
class UserModels:
    ials: IALSSource
    lightgcn: LightGCNSource
    e5: torch.Tensor  # (n_items, d) L2-normalised, on the GPU


def _zscore_rows(x: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Standardise every row over its valid slots (rows without valid slots give 0)."""
    n = np.maximum(valid.sum(axis=1, keepdims=True), 1)
    v = np.where(valid, x, 0.0)
    mean = v.sum(axis=1, keepdims=True) / n
    var = (np.where(valid, x - mean, 0.0) ** 2).sum(axis=1, keepdims=True) / n
    return np.where(valid, (x - mean) / np.maximum(np.sqrt(var), 1e-6), 0.0).astype(np.float32)


@torch.no_grad()
def _user_scores(
    known_likes: sp.csr_matrix,
    known_dislikes: sp.csr_matrix,
    users: np.ndarray,
    cand: np.ndarray,
    models: UserModels,
    block: int,
) -> Dict[str, np.ndarray]:
    """Fold-in user vectors from the known history, compared with the pooled items."""
    names = ("ials_cos", "ials_z", "lgcn_cos", "lgcn_z", "e5_like_cos", "e5_dislike_cos")
    out = {k: np.zeros(cand.shape, dtype=np.float32) for k in names}
    e5 = models.e5
    device = e5.device
    valid = cand >= 0
    for start, end in iter_blocks(len(users), block):
        batch = users[start:end]
        likes = known_likes[batch]
        pool = torch.from_numpy(np.maximum(cand[start:end], 0)).to(device)
        for key, user_vec, item_mat in (
            ("ials", models.ials.fold_in(likes), models.ials.item_factors),
            ("lgcn", models.lightgcn.fold_in(likes), models.lightgcn.item_raw),
        ):
            items = item_mat[pool]
            dot = torch.einsum("bd,bmd->bm", user_vec, items)
            cos = dot / (user_vec.norm(dim=1, keepdim=True) * items.norm(dim=2)).clamp_min(1e-9)
            out[f"{key}_cos"][start:end] = cos.cpu().numpy()
            out[f"{key}_z"][start:end] = _zscore_rows(dot.cpu().numpy(), valid[start:end])
        for key, mat in (("e5_like_cos", likes), ("e5_dislike_cos", known_dislikes[batch])):
            prof = torch.nn.functional.normalize(csr_to_torch(mat.tocsr(), device) @ e5, dim=1)
            out[key][start:end] = torch.einsum("bd,bmd->bm", prof, e5[pool]).cpu().numpy()
    return out


def build_pool_frame(
    world: World,
    users: np.ndarray,
    lists: I2ILists,
    pair_values: Dict[str, np.ndarray],
    pair_mask: Optional[np.ndarray],
    cand: np.ndarray,
    pool_score: np.ndarray,
    stats: ItemStats,
    models: UserModels,
    device: str,
    with_labels: bool = True,
    max_users: int = 1024,
    max_triples: int = 15_000_000,
) -> pd.DataFrame:
    """Feature frame of the pooled (user, candidate) rows of one world (rows grouped by user)."""
    agg = aggregate_over_anchors(
        world.known_likes, lists, pair_values, cand, users, device, pair_mask, ("sum", "max"), max_users, max_triples
    )
    m = cand.shape[1]
    n_like = np.diff(world.known_likes.indptr)[users].astype(np.float32)
    n_rated = np.diff(world.known_rated.indptr)[users].astype(np.float32)
    valid = cand >= 0
    rep = valid.sum(1)
    n_like_rows = np.repeat(np.maximum(n_like, 1.0), rep)
    frame = pd.DataFrame({"user": np.repeat(users, rep).astype(np.int32), "cand": cand[valid].astype(np.int32)})
    frame["slot"] = np.broadcast_to(np.arange(m), cand.shape)[valid].astype(np.int16)
    frame["pool_rank"] = frame["slot"].to_numpy(np.float32) / m
    frame["pool_score_norm"] = pool_score[valid] / n_like_rows
    n_anchors = agg.pop("n_anchors")[valid]
    frame["anchor_share"] = n_anchors / n_like_rows
    for name in pair_values:
        total, best = agg[f"{name}_sum"][valid], agg[f"{name}_max"][valid]
        if name.startswith("pos_"):
            frame[f"{name}_norm"] = total / n_like_rows
        frame[f"{name}_mean"] = total / np.maximum(n_anchors, 1.0)
        frame[f"{name}_max"] = best
    for key, values in _user_scores(world.known_likes, world.known_dislikes, users, cand, models, max_users).items():
        frame[key] = values[valid]
    flat_c = cand[valid]
    frame["log_likes_c"] = np.log1p(stats.likes[flat_c])
    frame["log_rated_c"] = np.log1p(stats.rated[flat_c])
    frame["like_rate_c"] = stats.like_rate[flat_c]
    frame["log_title_len_c"] = np.log1p(stats.title_len[flat_c])
    frame["log_body_len_c"] = np.log1p(stats.body_len[flat_c])
    frame["log_user_likes"] = np.repeat(np.log1p(n_like), rep)
    frame["log_user_rated"] = np.repeat(np.log1p(n_rated), rep)
    frame["user_like_rate"] = np.repeat((n_like + 2.0) / (n_rated + 15.0), rep)
    if with_labels:
        local = np.repeat(np.arange(len(users)), rep)
        frame["label"] = csr_contains(world.target_likes[users], local, flat_c).astype(np.int8)
        frame["target_rated"] = csr_contains(world.target_rated[users], local, flat_c).astype(np.int8)
    return frame


def ranker_features(frame: pd.DataFrame, exclude: Sequence[str] = ()) -> List[str]:
    skip = {*ID_COLUMNS, *exclude}
    return [c for c in frame.columns if c not in skip]


def fit_ranker(frame: pd.DataFrame, features: List[str], cfg: object, device: str) -> GBDTModel:
    """LambdaMART on query groups = users; groups without a positive are dropped (no signal)."""
    has_pos = frame.groupby("user")["label"].transform("max").to_numpy() > 0
    data = frame.loc[has_pos].reset_index(drop=True)
    rng = np.random.default_rng(cfg.seed)
    users = data["user"].unique()
    hold = rng.choice(users, max(int(len(users) * cfg.holdout_user_frac), 1), replace=False)
    is_hold = data["user"].isin(hold).to_numpy()
    logger.info(
        "ranker data: %d rows, %d users with a positive (of %d); train %d users, early stopping %d users",
        len(data),
        len(users),
        frame["user"].nunique(),
        len(users) - len(hold),
        len(hold),
    )
    y = data["label"].to_numpy(np.float32)
    qid = data["user"].to_numpy()
    return train_gbdt(
        cfg.params,
        features,
        data.loc[~is_hold],
        y[~is_hold],
        data.loc[is_hold],
        y[is_hold],
        objective="rank:ndcg",
        n_rounds=cfg.n_rounds,
        early_stopping=cfg.early_stopping,
        seed=cfg.seed,
        device=device,
        qid_train=qid[~is_hold],
        qid_valid=qid[is_hold],
        eval_metric="ndcg@10",
    )


def scores_to_topk(frame: pd.DataFrame, score: np.ndarray, users: np.ndarray, m: int, k: int) -> np.ndarray:
    """Top-``k`` candidates per user from row scores of a pool frame (``-1`` padding)."""
    pos = np.searchsorted(users, frame["user"].to_numpy())
    mat = np.full((len(users), m), -np.inf, dtype=np.float64)
    cand = np.full((len(users), m), -1, dtype=np.int64)
    slot = frame["slot"].to_numpy()
    mat[pos, slot] = score
    cand[pos, slot] = frame["cand"].to_numpy()
    order = np.argsort(-mat, axis=1, kind="stable")[:, :k]
    top = np.take_along_axis(cand, order, axis=1)
    top[~np.isfinite(np.take_along_axis(mat, order, axis=1))] = -1
    return top
