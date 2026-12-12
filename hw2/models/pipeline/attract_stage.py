"""Attractiveness stage: training on G1 ratings and the part-4 evaluation in "user - anchor" groups."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from models.attractiveness import (
    cap_anchors,
    fit_attractiveness,
    group_exclusions,
    group_table,
    rated_triples,
)
from models.candidates import I2ILists
from models.gbdt import GBDTModel
from models.pipeline.context import Context
from utils.metrics import grouped_ndcg

logger = logging.getLogger(__name__)

__all__ = ["AttractStage", "attract_features", "group_metrics", "part4_groups", "run_attractiveness"]

NON_FEATURES = ("anchor", "cand")


@dataclass
class AttractStage:
    model: GBDTModel
    attr: np.ndarray  # predicted attractiveness of every pair of the lists
    examples: pd.DataFrame


def attract_features(pairs: pd.DataFrame) -> List[str]:
    """Every pair column (collaborative, text, provenance, p_rel, item statistics)."""
    return [c for c in pairs.columns if c not in NON_FEATURES]


def run_attractiveness(ctx: Context, lists: I2ILists) -> AttractStage:
    """Examples from G1 users in the world (H -> A), unfiltered lists; ``lists.pairs`` must hold ``p_rel``."""
    cfg = ctx.cfg.attract
    world = ctx.worlds["train"]
    users = ctx.users["attract_train"]
    anchors = cap_anchors(world.known_likes, cfg.max_anchors_per_user, cfg.seed)
    c = ctx.cfg.candidates
    examples = rated_triples(
        anchors,
        world.target_likes,
        world.target_rated,
        lists,
        users,
        ctx.device,
        None,
        cfg.user_weight_cap,
        c.max_block_users,
        c.max_block_triples,
    )
    features = attract_features(lists.pairs)
    model = fit_attractiveness(examples, lists.pairs, features, cfg, ctx.device)
    attr = model.predict(lists.pairs)
    logger.info("attractiveness predicted for %d pairs: mean %.4f", len(attr), attr.mean())
    return AttractStage(model=model, attr=attr, examples=examples)


def part4_groups(
    ctx: Context, lists: I2ILists, keep: Optional[np.ndarray], world_name: str, users: np.ndarray
) -> Dict[str, object]:
    """Rated candidates of the (filtered) lists of every known like, grouped by (user, anchor)."""
    world = ctx.worlds[world_name]
    c = ctx.cfg.candidates
    triples = rated_triples(
        world.known_likes,
        world.target_likes,
        world.target_rated,
        lists,
        users,
        ctx.device,
        keep,
        None,
        c.max_block_users,
        c.max_block_triples,
    )
    out = group_table(triples, ctx.cfg.eval.seed)
    out["counts"].update(
        group_exclusions(
            triples,
            out["rows"],
            lists.pairs["cand"].to_numpy(),
            len(users),
            world.known_likes[users].nnz,
        )
    )
    return out


def _group_auc(group: np.ndarray, score: np.ndarray, label: np.ndarray) -> np.ndarray:
    """Pairwise accuracy (AUC) of like vs non-like inside every group (ties count 1/2)."""
    frame = pd.DataFrame({"g": group, "s": score, "y": label})
    frame["r"] = frame.groupby("g")["s"].rank(method="average")
    agg = (
        frame.assign(rp=frame["r"] * frame["y"])
        .groupby("g")
        .agg(n=("y", "size"), pos=("y", "sum"), rank_pos=("rp", "sum"))
    )
    neg = agg["n"] - agg["pos"]
    return ((agg["rank_pos"] - agg["pos"] * (agg["pos"] + 1) / 2) / (agg["pos"] * neg)).to_numpy()


def _user_mean(values: np.ndarray, group_user: np.ndarray) -> np.ndarray:
    """Average over the groups of each user (users weigh equally)."""
    frame = pd.DataFrame({"u": group_user, "v": values})
    return frame.groupby("u")["v"].mean().to_numpy()


def group_metrics(
    rows: pd.DataFrame, scores: Dict[str, np.ndarray], n_random: int, n_boot: int, seed: int
) -> Tuple[pd.DataFrame, Dict[str, np.ndarray]]:
    """NDCG@10 and AUC inside the groups for every pair score, plus the random-order reference.

    ``rows`` comes from ``group_table`` (sorted by group, random order inside); ``scores``
    maps a name to a per-pair array (indexed by ``rows['pair']``). CIs resample users.
    Also returns the per-user mean NDCG of every score (users sorted by id) for paired tests.
    """
    group = rows["group"].to_numpy()
    label = rows["label"].to_numpy().astype(np.float64)
    pair = rows["pair"].to_numpy()
    first = np.flatnonzero(np.r_[True, group[1:] != group[:-1]])
    group_user = rows["user"].to_numpy()[first]
    rng = np.random.default_rng(seed)
    per_user: Dict[str, np.ndarray] = {}
    out = {}
    for name, arr in scores.items():
        s = arr[pair]
        ndcg = grouped_ndcg(group, s, label, k=10)
        per_user[name] = _user_mean(ndcg, group_user)
        out[name] = {
            "ndcg@10 (groups)": float(np.mean(ndcg)),
            "auc (groups)": float(np.nanmean(_group_auc(group, s, label))),
        }
    rand_ndcg = np.mean([grouped_ndcg(group, rng.random(len(group)), label, k=10) for _ in range(n_random)], axis=0)
    per_user["random"] = _user_mean(rand_ndcg, group_user)
    out["random"] = {"ndcg@10 (groups)": float(rand_ndcg.mean()), "auc (groups)": 0.5}
    n_users = len(per_user["random"])
    idx = rng.integers(0, n_users, size=(n_boot, n_users))
    for name, values in per_user.items():
        boot = values[idx].mean(axis=1)
        out[name]["ndcg@10 (users)"] = float(values.mean())
        out[name]["ci95 (users)"] = f"[{np.quantile(boot, 0.025):.4f}, {np.quantile(boot, 0.975):.4f}]"
        rnd = out["random"]["ndcg@10 (groups)"]
        out[name]["lift over random"] = (out[name]["ndcg@10 (groups)"] - rnd) / max(1.0 - rnd, 1e-9)
    return pd.DataFrame(out).T, per_user
