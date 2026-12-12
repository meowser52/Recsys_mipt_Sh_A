"""i2i union, co-occurrence statistics and the GPU user aggregation against brute force (CPU)."""

from __future__ import annotations

from collections import defaultdict

import numpy as np

from models.base import HistoryData
from models.candidates import build_union
from models.colike import ColikeSource, PairCooccurrence
from models.user_candidates import aggregate_over_anchors, pool_candidates
from tests.conftest import random_csr
from utils.config import ColikeConfig


def _neighbors(rng: np.random.Generator, n: int, k: int) -> tuple:
    idx = np.stack([rng.choice(np.delete(np.arange(n), i), k, replace=False) for i in range(n)])
    return idx, rng.random((n, k)).astype(np.float32)


def test_union_ranks_and_rrf(rng: np.random.Generator) -> None:
    n, k = 12, 4
    nb = {"s1": _neighbors(rng, n, k), "s2": _neighbors(rng, n, k)}
    lists = build_union(nb, n, rrf_k=60.0)
    pairs = lists.pairs
    assert not pairs.duplicated(["anchor", "cand"]).any()
    assert (np.diff(pairs["anchor"].to_numpy()) >= 0).all()
    for _, row in pairs.sample(10, random_state=0).iterrows():
        a, c = int(row["anchor"]), int(row["cand"])
        expected = 0.0
        for s in ("s1", "s2"):
            hit = np.flatnonzero(nb[s][0][a] == c)
            rank = int(hit[0]) if len(hit) else k
            assert row[f"rank_{s}"] == rank
            if len(hit):
                expected += 1.0 / (60.0 + rank + 1.0)
        assert np.isclose(row["base"], expected, atol=1e-6)
    assert lists.indptr[-1] == len(pairs)


def test_cooccurrence_and_colike_neighbors(rng: np.random.Generator) -> None:
    likes = random_csr(rng, 50, 30, 0.2)
    rated = ((likes + random_csr(rng, 50, 30, 0.2)) > 0).astype(np.float32).tocsr()
    cooc = PairCooccurrence(likes, rated, "cpu", block=7)
    colike, corate = cooc.block_counts(np.arange(30), with_rated=True)
    dense_l, dense_r = likes.toarray(), rated.toarray()
    assert np.allclose(colike.numpy(), dense_l.T @ dense_l)
    assert np.allclose(corate.numpy(), dense_l.T @ dense_r)
    src = ColikeSource(ColikeConfig(shrink=2.0, block=7)).fit(
        HistoryData(likes=likes, rated=rated, dislikes=rated - likes, device="cpu")
    )
    idx, val = src.neighbors(3)
    n_l = dense_l.sum(0)
    sim = (dense_l.T @ dense_l) / (np.sqrt(np.outer(n_l, n_l)) + 2.0)
    sim[(dense_l.T @ dense_l) == 0] = -np.inf  # never co-liked: not a neighbour
    np.fill_diagonal(sim, -np.inf)
    assert np.allclose(np.sort(val, axis=1), np.sort(np.sort(sim, axis=1)[:, -3:], axis=1), atol=1e-5)
    a, b = rng.integers(0, 30, 40), rng.integers(0, 30, 40)
    raw = (dense_l.T @ dense_l)[a, b] / (np.sqrt(n_l[a] * n_l[b]) + 2.0)
    assert np.allclose(src.pair_scores(a, b), raw, atol=1e-5)


def test_pool_and_aggregation_brute_force(rng: np.random.Generator) -> None:
    n_users, n_items, k = 25, 20, 5
    nb = {"s": _neighbors(rng, n_items, k)}
    lists = build_union(nb, n_items, rrf_k=60.0)
    value = rng.random(lists.n_pairs).astype(np.float32)
    likes = random_csr(rng, n_users, n_items, 0.15)
    rated = ((likes + random_csr(rng, n_users, n_items, 0.1)) > 0).astype(np.float32).tocsr()
    users = np.arange(n_users)
    cand, score = pool_candidates(likes, rated, lists, value, users, pool_size=6, device="cpu", max_users=4)
    agg = aggregate_over_anchors(likes, lists, {"v": value}, cand, users, "cpu", reducers=("sum", "max"), max_users=4)
    a_arr, c_arr = lists.pairs["anchor"].to_numpy(), lists.pairs["cand"].to_numpy()
    for u in users:
        acc = defaultdict(list)
        for a in likes[u].indices:
            for r in range(lists.indptr[a], lists.indptr[a + 1]):
                if rated[u, c_arr[r]] == 0:
                    acc[int(c_arr[r])].append(value[r])
        best = sorted(acc.items(), key=lambda kv: -sum(kv[1]))[:6]
        got = {int(c): s for c, s in zip(cand[u], score[u], strict=True) if c >= 0}
        assert len(got) == len(best)
        for c, vals in best:
            assert np.isclose(got.get(c, np.nan), sum(vals), atol=1e-5) or np.isclose(
                sorted(got.values())[0], sum(vals), atol=1e-5
            )
        for slot, c in enumerate(cand[u]):
            if c < 0:
                continue
            assert agg["n_anchors"][u, slot] == len(acc[int(c)])
            assert np.isclose(agg["v_sum"][u, slot], sum(acc[int(c)]), atol=1e-5)
            assert np.isclose(agg["v_max"][u, slot], max(acc[int(c)]), atol=1e-6)
    assert (a_arr >= 0).all()
