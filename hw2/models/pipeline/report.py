"""Protocol tables: excluded users / targets per evaluation, catalogue reachability, step-by-step tests."""

from __future__ import annotations

import logging
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from models.candidates import I2ILists
from utils.metrics import paired_bootstrap
from utils.split import World

logger = logging.getLogger(__name__)

__all__ = ["catalog_table", "exclusion_table", "holm", "step_table"]


def exclusion_table(world: World, population: Optional[np.ndarray] = None, name: str = "") -> pd.DataFrame:
    """Users and target likes removed by each rule of an evaluation, computed from the data.

    ``population`` restricts the evaluation to a user group (e.g. G2); rules are applied in
    order: no target like (nothing to measure), no known like (no anchors -> no lists).
    """
    n_users = world.known_likes.shape[0]
    users = np.arange(n_users) if population is None else np.asarray(population)
    t_likes = np.diff(world.target_likes.indptr)[users]
    k_likes = np.diff(world.known_likes.indptr)[users]
    rows = [{"rule": "population", "users": len(users), "target_likes": int(t_likes.sum())}]
    no_target = t_likes == 0
    rows.append({"rule": "excluded: no target like", "users": int(no_target.sum()), "target_likes": 0})
    no_known = (~no_target) & (k_likes == 0)
    rows.append(
        {"rule": "excluded: no known like", "users": int(no_known.sum()), "target_likes": int(t_likes[no_known].sum())}
    )
    kept = ~no_target & ~no_known
    rows.append({"rule": "evaluated", "users": int(kept.sum()), "target_likes": int(t_likes[kept].sum())})
    out = pd.DataFrame(rows)
    out.insert(0, "evaluation", name or world.name)
    return out


def catalog_table(
    n_items: int, h_likes: np.ndarray, lists: I2ILists, keep: np.ndarray, test_world: World, users: np.ndarray
) -> pd.DataFrame:
    """What part of the catalogue each stage can reach, and the test targets nobody can reach."""
    cand = lists.pairs["cand"].to_numpy()
    in_union = np.zeros(n_items, dtype=bool)
    in_union[cand] = True
    in_filtered = np.zeros(n_items, dtype=bool)
    in_filtered[cand[keep]] = True
    targets = test_world.target_likes[users]
    target_items = targets.indices
    rows = [
        ("items in item_meta", n_items, 1.0),
        (
            "items with >= 1 like in H (collaborative sources)",
            int((h_likes > 0).sum()),
            float((h_likes[target_items] > 0).mean()),
        ),
        (
            "items that are candidates in some unfiltered list",
            int(in_union.sum()),
            float(in_union[target_items].mean()),
        ),
        (
            "items that are candidates in some filtered list",
            int(in_filtered.sum()),
            float(in_filtered[target_items].mean()),
        ),
    ]
    return pd.DataFrame(rows, columns=["items", "count", "share of test target likes on such items"]).set_index("items")


def holm(p_values: Sequence[float]) -> np.ndarray:
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p_values, dtype=np.float64)
    order = np.argsort(p)
    adjusted = np.empty_like(p)
    running = 0.0
    for rank, idx in enumerate(order):
        running = max(running, (len(p) - rank) * p[idx])
        adjusted[idx] = min(running, 1.0)
    return adjusted


def step_table(
    results: Dict[str, Dict[str, np.ndarray]],
    steps: List[Tuple[str, str]],
    metrics: Sequence[str],
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    """Paired bootstrap (same users) of every step ``(before, after)`` with Holm correction per metric."""
    rows = []
    for metric in metrics:
        block = []
        for before, after in steps:
            res = paired_bootstrap(results[after][metric], results[before][metric], n_boot=n_boot, seed=seed)
            base = float(np.mean(results[before][metric]))
            block.append(
                {"step": f"{before} -> {after}", "metric": metric, **res, "relative": res["diff"] / max(base, 1e-12)}
            )
        adjusted = holm([r["p_value"] for r in block])
        for r, adj in zip(block, adjusted, strict=True):
            r["p_holm"] = float(adj)
        rows.extend(block)
    return pd.DataFrame(rows).set_index(["metric", "step"])
