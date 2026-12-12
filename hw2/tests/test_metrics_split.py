"""Metrics against hand-computed values; split invariants."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from models.pipeline.context import WORLDS, _user_sets
from utils.evaluation import summary_table
from utils.metrics import grouped_ndcg, hits_matrix, paired_bootstrap, ranking_metrics, recall_at_m
from utils.split import PART_A, PART_H, PART_TEST, PART_V, make_split


def test_ranking_metrics_hand_example() -> None:
    topk = np.array([[3, 1, 2], [0, 4, -1]])
    relevant = sp.csr_matrix(np.array([[0, 1, 0, 0, 1], [0, 0, 0, 1, 0]], dtype=np.float32))
    m = ranking_metrics(topk, relevant)
    disc = 1 / np.log2(np.arange(2, 5))
    assert np.isclose(m["ndcg"][0], disc[1] / (disc[0] + disc[1]))
    assert np.isclose(m["recall"][0], 0.5)
    assert m["ndcg"][1] == 0 and m["hit_rate"][1] == 0
    assert np.isclose(m["mrr"][0], 0.5)


def test_hits_ignore_padding() -> None:
    relevant = sp.csr_matrix(np.array([[1, 0, 0]], dtype=np.float32))
    assert not hits_matrix(np.array([[-1, -1]]), relevant).any()
    assert recall_at_m(np.array([[2, 0, -1]]), relevant)[0] == 1.0


def _brute_ndcg(scores: np.ndarray, gains: np.ndarray, k: int) -> float:
    order = np.argsort(-scores, kind="stable")[:k]
    disc = 1 / np.log2(np.arange(2, k + 2))
    dcg = (gains[order] * disc[: len(order)]).sum()
    ideal = np.sort(gains)[::-1][:k]
    idcg = (ideal * disc[: len(ideal)]).sum()
    return dcg / idcg if idcg > 0 else np.nan


def test_grouped_ndcg_matches_brute_force(rng: np.random.Generator) -> None:
    sizes = rng.integers(1, 25, size=30)
    group = np.repeat(np.arange(len(sizes)), sizes)
    score = rng.random(len(group))
    gain = (rng.random(len(group)) < 0.3).astype(float)
    got = grouped_ndcg(group, score, gain, k=10)
    starts = np.r_[0, np.cumsum(sizes)[:-1]]
    for g, (s, n) in enumerate(zip(starts, sizes, strict=True)):
        want = _brute_ndcg(score[s : s + n], gain[s : s + n], 10)
        assert (np.isnan(want) and np.isnan(got[g])) or np.isclose(want, got[g])


def test_split_partitions_each_user(interactions: pd.DataFrame) -> None:
    split = make_split(interactions, 60, 40, 0.7, 0.15, 0.5, seed=7)
    again = make_split(interactions, 60, 40, 0.7, 0.15, 0.5, seed=7)
    assert np.array_equal(split.part, again.part)
    is_test = interactions["is_test"].to_numpy()
    assert (split.part[is_test] == PART_TEST).all()
    assert np.isin(split.part[~is_test], [PART_H, PART_A, PART_V]).all()
    train = interactions[~is_test].assign(part=split.part[~is_test])
    share_h = (train["part"] == PART_H).mean()
    assert 0.6 < share_h < 0.8
    for world in WORLDS:
        w = split.world(interactions, world)
        overlap = w.known_rated.multiply(w.target_rated)
        assert overlap.nnz == 0
        assert (w.known_likes.multiply(w.known_dislikes)).nnz == 0


def test_user_sets_keep_selection_check_and_report_users_apart(interactions: pd.DataFrame) -> None:
    split = make_split(interactions, 60, 40, 0.7, 0.15, 0.5, seed=7)
    worlds = {name: split.world(interactions, name) for name in WORLDS}
    g2 = split.ranker_users
    valid_users = worlds["valid"].eval_users()
    g1_valid = valid_users[~g2[valid_users]]
    assert len(g1_valid) >= 4  # the toy data must have G1 users on both sides
    n_select = len(g1_valid) // 2
    users = _user_sets(split, worlds, n_select=n_select, seed=0)
    assert len(users["select"]) == n_select and not np.intersect1d(users["select"], users["valid_check"]).size
    assert np.array_equal(np.union1d(users["select"], users["valid_check"]), g1_valid)
    assert not g2[users["select"]].any() and not g2[users["valid_check"]].any() and not g2[users["attract_train"]].any()
    assert g2[users["valid_g2"]].all() and g2[users["ranker_train"]].all()


def test_paired_bootstrap_p_value_floor_and_identity() -> None:
    rng = np.random.default_rng(0)
    a, b = rng.random(3000) + 0.5, rng.random(3000)
    clear = paired_bootstrap(a, b, n_boot=200, seed=1)
    assert np.isclose(clear["p_value"], 2 / 201)  # every resample is positive: the add-one floor, never 0
    assert clear["lo"] > 0
    assert paired_bootstrap(a, a, n_boot=200, seed=1)["p_value"] == 1.0


def test_summary_table_precision_decomposes_into_exposure_and_like_share() -> None:
    # user 1: 2 of 10 rated, 1 liked; user 2: 8 rated, 1 liked (per-user ratios 0.5 and 0.125)
    per_user = {
        "ndcg": np.array([0.3, 0.1]),
        "recall": np.array([0.5, 0.2]),
        "hit_rate": np.array([1.0, 1.0]),
        "mrr": np.array([1.0, 0.5]),
        "precision": np.array([0.1, 0.1]),
        "rated_share": np.array([0.2, 0.8]),
        "like_share_rated": np.array([0.5, 0.125]),
    }
    row = summary_table({"x": per_user}, n_boot=20).loc["x"]
    assert np.isclose(row["like_share_rated"], 0.2)
    assert np.isclose(row["precision@10"], row["rated_share"] * row["like_share_rated"])
