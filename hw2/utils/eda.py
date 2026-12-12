"""Part-1 statistics: dataset counts, history / popularity distributions, the dict-order checks."""

from __future__ import annotations

import logging
from typing import Dict

import numpy as np
import pandas as pd
from scipy import stats

logger = logging.getLogger(__name__)

__all__ = ["basic_counts", "dict_order_checks", "like_rate_gap", "order_dispersion", "position_deciles"]


def basic_counts(inter: pd.DataFrame, n_users: int, n_items: int) -> pd.DataFrame:
    """Users, items, ratings and likes of the train / test parts."""
    rows = {}
    for name, part in (("train", inter[~inter["is_test"]]), ("test", inter[inter["is_test"]]), ("all", inter)):
        per_user = np.bincount(part["user"].to_numpy(), minlength=n_users)
        per_item = np.bincount(part["item"].to_numpy(), minlength=n_items)
        rows[name] = {
            "users": int((per_user > 0).sum()),
            "items": int((per_item > 0).sum()),
            "ratings": len(part),
            "likes": int(part["rating"].sum()),
            "like_rate": float(part["rating"].mean()),
            "ratings_per_user_median": float(np.median(per_user[per_user > 0])),
            "ratings_per_item_min": int(per_item[per_item > 0].min()),
            "ratings_per_item_median": float(np.median(per_item[per_item > 0])),
        }
    return pd.DataFrame(rows).T


def like_rate_gap(inter: pd.DataFrame, min_test: int = 5) -> Dict[str, float]:
    """Is the lower test like rate a within-user effect or a weighting effect?

    Paired per-user difference (test minus train like rate) for users with at least
    ``min_test`` test ratings, Wilcoxon signed-rank test, and the correlation between a
    user's test share and like rate (which alone shifts the pooled rates).
    """
    g = inter.groupby(["user", "is_test"])["rating"].agg(["mean", "size"]).unstack("is_test")
    g = g.dropna()
    rate_tr, rate_te = g[("mean", False)], g[("mean", True)]
    n_tr, n_te = g[("size", False)], g[("size", True)]
    ok = n_te >= min_test
    diff = (rate_te - rate_tr)[ok]
    test_share = n_te / (n_tr + n_te)
    user_rate = (rate_tr * n_tr + rate_te * n_te) / (n_tr + n_te)
    return {
        "users": float(ok.sum()),
        "mean_diff": float(diff.mean()),
        "median_diff": float(diff.median()),
        "wilcoxon_p": float(stats.wilcoxon(diff).pvalue),
        "spearman(test_share, like_rate)": float(stats.spearmanr(test_share, user_rate).statistic),
        "pooled_train_rate": float(inter.loc[~inter["is_test"], "rating"].mean()),
        "pooled_test_rate": float(inter.loc[inter["is_test"], "rating"].mean()),
    }


def order_dispersion(pos: np.ndarray, users: np.ndarray, items: np.ndarray, n_items: int) -> float:
    """Variance of per-item mean normalised dict position relative to the random-order value.

    Under a random order inside each user dict the normalised position is ~U(0, 1), so the
    mean over ``n_i`` ratings of an item has variance ``1 / (12 n_i)``. A ratio far above 1
    means the dict order carries structure (time, or an artificial sort).
    """
    lengths = np.bincount(users)
    rel = pos / np.maximum(lengths[users] - 1, 1)
    counts = np.bincount(items, minlength=n_items)
    means = np.bincount(items, weights=rel, minlength=n_items) / np.maximum(counts, 1)
    ok = counts > 0
    expected = (1.0 / (12.0 * counts[ok])).mean()
    return float(means[ok].var() / expected)


def position_deciles(inter: pd.DataFrame) -> pd.DataFrame:
    """Like rate by decile of the normalised position inside the user's dict (train / test)."""
    out = {}
    for name, part in (("train", inter[~inter["is_test"]]), ("test", inter[inter["is_test"]])):
        n = part.groupby("user")["pos"].transform("size").to_numpy()
        dec = np.minimum((part["pos"].to_numpy() / np.maximum(n - 1, 1) * 10).astype(int), 9)
        out[name] = part.groupby(dec)["rating"].mean()
    frame = pd.DataFrame(out)
    frame.index.name = "position decile"
    return frame


def dict_order_checks(inter: pd.DataFrame, items: pd.DataFrame, seed: int = 0, n_users: int = 2000) -> Dict[str, float]:
    """Does the order of a user's ratings dict carry time? Item-level structure vs like-rate trend."""
    n_items = len(items)
    tr, te = inter[~inter["is_test"]], inter[inter["is_test"]]
    out = {
        "dispersion_ratio_train": order_dispersion(
            tr["pos"].to_numpy(), tr["user"].to_numpy(), tr["item"].to_numpy(), n_items
        ),
        "dispersion_ratio_test": order_dispersion(
            te["pos"].to_numpy(), te["user"].to_numpy(), te["item"].to_numpy(), n_items
        ),
    }
    n = tr.groupby("user")["pos"].transform("size").to_numpy()
    rel = tr["pos"].to_numpy() / np.maximum(n - 1, 1)
    cnt = np.bincount(tr["item"].to_numpy(), minlength=n_items)
    mean_rel = np.bincount(tr["item"].to_numpy(), weights=rel, minlength=n_items) / np.maximum(cnt, 1)
    te_cnt = np.bincount(te["item"].to_numpy(), minlength=n_items)
    test_share = te_cnt / np.maximum(te_cnt + cnt, 1)
    raw_id = items["item_id"].to_numpy().astype(np.float64)
    out["spearman(item mean position, item test share)"] = float(stats.spearmanr(mean_rel, test_share).statistic)
    out["spearman(item mean position, meta row)"] = float(stats.spearmanr(mean_rel, np.arange(n_items)).statistic)
    out["spearman(item mean position, raw id)"] = float(stats.spearmanr(mean_rel, raw_id).statistic)
    out["spearman(item mean position, popularity)"] = float(stats.spearmanr(mean_rel, cnt).statistic)
    rng = np.random.default_rng(seed)
    users = rng.choice(tr["user"].unique(), n_users, replace=False)
    sub = tr[tr["user"].isin(users)]
    rhos = [stats.spearmanr(g["pos"], g["item"]).statistic for _, g in sub.groupby("user") if len(g) >= 30]
    out["per-user spearman(position, item index), median"] = float(np.median(rhos))
    s = tr.sort_values(["user", "pos"])
    r, u = s["rating"].to_numpy(), s["user"].to_numpy()
    same = u[1:] == u[:-1]
    user_rate = s.groupby("user")["rating"].transform("mean").to_numpy()
    out["adjacent both liked"] = float((r[1:] & r[:-1])[same].mean())
    out["adjacent both liked, independence"] = float((user_rate[1:] ** 2)[same].mean())
    return out
