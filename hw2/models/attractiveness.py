"""Attractiveness of a candidate for the users who liked the anchor.

Examples are (user, anchor, candidate) triples: the anchor is a known like of the user,
the candidate is in the anchor's i2i list and the user rated the candidate in the label
part; the label is that rating (1 like / 0 not liked). Features are pair-level only
(including the relevance probability), so the model estimates
P(like c | liked a, c shown) -- a property of the pair, reusable for every user. It is
trained on the unfiltered lists, hence valid for the filtered and the unfiltered pool.

A user's rating of ``c`` reaches the training set through every sampled anchor whose list
contains ``c``; the weight ``1 / #anchors`` makes each rating count once, and a per-user
cap keeps heavy raters from dominating.

The same expansion with the validation (or test) ratings gives the groups
"user - anchor" of the part-4 evaluation.
"""

from __future__ import annotations

import logging
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from models.candidates import I2ILists
from models.gbdt import GBDTModel, train_gbdt
from models.user_candidates import iter_triples
from utils.gpu_ops import dense_rows

logger = logging.getLogger(__name__)

__all__ = ["cap_anchors", "fit_attractiveness", "group_exclusions", "group_table", "rated_triples"]


def cap_anchors(likes: sp.csr_matrix, max_per_user: int, seed: int) -> sp.csr_matrix:
    """Keep at most ``max_per_user`` random anchors (known likes) per user."""
    likes = likes.tocsr()
    rng = np.random.default_rng(seed)
    key = rng.random(likes.nnz)
    rows = np.repeat(np.arange(likes.shape[0]), np.diff(likes.indptr))
    order = np.lexsort((key, rows))
    rank = np.empty(likes.nnz, dtype=np.int64)
    rank[order] = np.arange(likes.nnz) - likes.indptr[rows[order]]
    keep = rank < max_per_user
    indptr = np.r_[0, np.cumsum(np.bincount(rows[keep], minlength=likes.shape[0]))]
    out = sp.csr_matrix((likes.data[keep], likes.indices[keep], indptr), shape=likes.shape)
    out.sort_indices()
    return out


@torch.no_grad()
def rated_triples(
    anchors: sp.csr_matrix,
    target_likes: sp.csr_matrix,
    target_rated: sp.csr_matrix,
    lists: I2ILists,
    users: np.ndarray,
    device: str,
    pair_mask: Optional[np.ndarray] = None,
    user_cap: Optional[float] = None,
    max_users: int = 2048,
    max_triples: int = 30_000_000,
) -> pd.DataFrame:
    """(user, anchor, pair, label, weight) for list candidates the user rated in the target part."""
    target = (target_rated + target_likes).tocsr()  # 1 = rated not liked, 2 = liked
    parts: List[pd.DataFrame] = []
    n_items = anchors.shape[1]
    for tri in iter_triples(anchors, lists, users, device, pair_mask, max_users, max_triples):
        value = dense_rows(target, tri.users, device)[tri.row, tri.cand]
        keep = value > 0
        row, cand = tri.row[keep], tri.cand[keep]
        key = row * n_items + cand
        _, inverse, counts = torch.unique(key, return_inverse=True, return_counts=True)
        parts.append(
            pd.DataFrame(
                {
                    "user": tri.users[row.cpu().numpy()].astype(np.int32),
                    "anchor": tri.anchor[keep].cpu().numpy().astype(np.int32),
                    "pair": tri.pair[keep].cpu().numpy(),
                    "label": (value[keep] > 1.5).cpu().numpy().astype(np.int8),
                    "weight": (1.0 / counts[inverse].float()).cpu().numpy(),
                }
            )
        )
    out = pd.concat(parts, ignore_index=True)
    if user_cap is not None and len(out):
        n_rated = out.groupby("user")["weight"].transform("sum").to_numpy()  # distinct rated candidates
        out["weight"] *= np.minimum(1.0, user_cap / np.maximum(n_rated, 1e-9)).astype(np.float32)
    logger.info(
        "rated triples: %d rows, %d users, like share %.3f",
        len(out),
        out["user"].nunique() if len(out) else 0,
        out["label"].mean() if len(out) else np.nan,
    )
    return out


def fit_attractiveness(
    examples: pd.DataFrame, pair_frame: pd.DataFrame, features: List[str], cfg: object, device: str
) -> GBDTModel:
    """Binary GBDT on pair features of the examples; early stopping on a user holdout."""
    rng = np.random.default_rng(cfg.seed)
    users = examples["user"].unique()
    hold_users = rng.choice(users, max(int(len(users) * cfg.holdout_user_frac), 1), replace=False)
    is_hold = examples["user"].isin(hold_users).to_numpy()
    frame = pair_frame.iloc[examples["pair"].to_numpy()].reset_index(drop=True)
    y = examples["label"].to_numpy().astype(np.float32)
    w = examples["weight"].to_numpy().astype(np.float32)
    return train_gbdt(
        cfg.params,
        features,
        frame.loc[~is_hold],
        y[~is_hold],
        frame.loc[is_hold],
        y[is_hold],
        objective="binary:logistic",
        n_rounds=cfg.n_rounds,
        early_stopping=cfg.early_stopping,
        seed=cfg.seed,
        device=device,
        weight_train=w[~is_hold],
        weight_valid=w[is_hold],
        eval_metric="logloss",
    )


def group_table(triples: pd.DataFrame, seed: int) -> Dict[str, object]:
    """Groups "user - anchor" of rated list candidates, sorted by group (random order inside).

    Returns the informative rows (groups with at least one like and one non-like) and the
    counts of every exclusion step.
    """
    rng = np.random.default_rng(seed)
    t = triples.assign(_r=rng.random(len(triples)))
    t = t.sort_values(["user", "anchor", "_r"], kind="stable").reset_index(drop=True)
    gkey = t["user"].to_numpy().astype(np.int64) * (int(t["anchor"].max()) + 1) + t["anchor"].to_numpy()
    new = np.r_[True, gkey[1:] != gkey[:-1]]
    gid = np.cumsum(new) - 1
    t["group"] = gid
    stats = t.groupby("group").agg(size=("label", "size"), likes=("label", "sum"))
    informative = (stats["likes"] > 0) & (stats["likes"] < stats["size"])
    keep_rows = informative.to_numpy()[gid]
    counts = {
        "groups_with_rated": int(len(stats)),
        "groups_no_like": int((stats["likes"] == 0).sum()),
        "groups_only_likes": int((stats["likes"] == stats["size"]).sum()),
        "groups_informative": int(informative.sum()),
        "users_with_rated": int(t["user"].nunique()),
        "users_informative": int(t.loc[keep_rows, "user"].nunique()),
        "rows_informative": int(keep_rows.sum()),
        "size_hist": stats.loc[informative, "size"].clip(upper=20).value_counts().sort_index(),
    }
    rows = t.loc[keep_rows].drop(columns="_r").reset_index(drop=True)
    rows["group"] = np.cumsum(np.r_[True, rows["group"].to_numpy()[1:] != rows["group"].to_numpy()[:-1]]) - 1
    return {"rows": rows, "counts": counts}


def group_exclusions(
    triples: pd.DataFrame, rows: pd.DataFrame, pair_cand: np.ndarray, n_users: int, n_groups: int
) -> Dict[str, int]:
    """What the part-4 group rules drop, in groups, users and rated targets.

    ``triples`` are all rated list candidates, ``rows`` those in informative groups (from
    ``group_table``), ``pair_cand`` maps a pair index to its candidate, ``n_users`` is the
    population and ``n_groups`` the number of its (user, anchor) combinations. A target is a
    distinct rated (user, candidate) pair; it is excluded when no informative group has it.
    """
    n_items = int(pair_cand.max()) + 1

    def targets(frame: pd.DataFrame) -> Dict[str, int]:
        key = frame["user"].to_numpy().astype(np.int64) * n_items + pair_cand[frame["pair"].to_numpy()]
        return {"targets": len(np.unique(key)), "likes": len(np.unique(key[frame["label"].to_numpy() == 1]))}

    every, kept = targets(triples), targets(rows)
    with_rated = triples[["user", "anchor"]].drop_duplicates()
    return {
        "users_total": int(n_users),
        "users_excluded": int(n_users) - int(rows["user"].nunique()),
        "groups_total": int(n_groups),
        "groups_without_rated": int(n_groups) - len(with_rated),
        "targets_rated": every["targets"],
        "targets_excluded": every["targets"] - kept["targets"],
        "likes_rated": every["likes"],
        "likes_excluded": every["likes"] - kept["likes"],
    }
