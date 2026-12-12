"""List positions, position-based user pools with a filter mask, padding, part-4 group metrics, Holm."""

from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from models.attractiveness import group_exclusions, group_table
from models.candidates import build_union, list_positions
from models.pipeline.attract_stage import _group_auc
from models.pipeline.lists_stage import pad_with, position_values
from models.pipeline.report import exclusion_table, holm
from models.ranker import scores_to_topk
from models.user_candidates import pool_candidates
from tests.conftest import random_csr
from utils.split import make_split


def _lists(rng: np.random.Generator, n: int, k: int):
    idx = np.stack([rng.choice(np.delete(np.arange(n), i), k, replace=False) for i in range(n)])
    return build_union({"s": (idx, np.ones((n, k), np.float32))}, n, 60.0)


def test_list_positions_brute_force(rng: np.random.Generator) -> None:
    lists = _lists(rng, 15, 6)
    a, c = lists.pairs["anchor"].to_numpy(), lists.pairs["cand"].to_numpy()
    score = rng.integers(0, 3, len(a)).astype(np.float32)  # many ties -> broken by candidate id
    keep = rng.random(len(a)) < 0.6
    pos = list_positions(a, c, score, keep)
    assert (pos[~keep] == -1).all()
    for anchor in range(15):
        rows = [r for r in range(len(a)) if a[r] == anchor and keep[r]]
        ranked = sorted(rows, key=lambda r: (-score[r], c[r]))
        assert [pos[r] for r in ranked] == list(range(len(ranked)))


def test_position_pool_respects_filter(rng: np.random.Generator) -> None:
    n_users, n_items = 20, 15
    lists = _lists(rng, n_items, 5)
    a, c = lists.pairs["anchor"].to_numpy(), lists.pairs["cand"].to_numpy()
    score = rng.random(len(a))
    keep = rng.random(len(a)) < 0.5
    values = position_values(list_positions(a, c, score, keep), agg_k=3.0)
    likes = random_csr(rng, n_users, n_items, 0.2)
    rated = ((likes + random_csr(rng, n_users, n_items, 0.1)) > 0).astype(np.float32).tocsr()
    cand, got = pool_candidates(likes, rated, lists, values, np.arange(n_users), 4, "cpu", pair_mask=keep, max_users=3)
    for u in range(n_users):
        acc = defaultdict(float)
        for anchor in likes[u].indices:
            for r in range(lists.indptr[anchor], lists.indptr[anchor + 1]):
                if keep[r] and rated[u, c[r]] == 0:
                    acc[int(c[r])] += float(values[r])
        best = sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
        assert [int(x) for x in cand[u] if x >= 0] == [i for i, _ in best]
        assert np.allclose([s for s in got[u] if np.isfinite(s)], [v for _, v in best], atol=1e-6)


def test_pad_with_popular() -> None:
    topk = np.array([[3, -1, -1], [1, 2, 0]])
    fallback = np.array([[3, 5, 7, 8], [9, 9, 9, 9]])
    out, n = pad_with(topk, fallback)
    assert n == 1 and out[0].tolist() == [3, 5, 7] and out[1].tolist() == [1, 2, 0]


def test_group_auc_and_informative_groups(rng: np.random.Generator) -> None:
    triples = pd.DataFrame(
        {
            "user": np.repeat([0, 0, 1, 2], [4, 3, 5, 2]),
            "anchor": np.repeat([5, 6, 5, 1], [4, 3, 5, 2]),
            "pair": np.arange(14),
            "label": [1, 0, 0, 1, 1, 1, 1, 0, 1, 0, 0, 0, 0, 0],
            "weight": 1.0,
        }
    )
    out = group_table(triples, seed=0)
    counts = out["counts"]
    assert counts["groups_with_rated"] == 4 and counts["groups_only_likes"] == 1 and counts["groups_no_like"] == 1
    rows = out["rows"]
    assert counts["groups_informative"] == 2 and len(rows) == 9
    score = rng.random(14)
    auc = _group_auc(rows["group"].to_numpy(), score[rows["pair"].to_numpy()], rows["label"].to_numpy())
    for g in range(2):
        sub = rows[rows["group"] == g]
        assert np.isclose(auc[g], roc_auc_score(sub["label"], score[sub["pair"].to_numpy()]))


def test_group_exclusions_counts_users_groups_and_targets() -> None:
    # user 0: an informative group and a like-only group sharing candidate 1; user 1: like-only
    triples = pd.DataFrame({"user": [0, 0, 0, 1], "anchor": [5, 5, 6, 5], "pair": [0, 1, 2, 3], "label": [1, 0, 1, 1]})
    rows = group_table(triples.assign(weight=1.0), seed=0)["rows"]
    pair_cand = np.array([1, 2, 1, 3])
    counts = group_exclusions(triples, rows, pair_cand, n_users=3, n_groups=5)
    assert counts["users_total"] == 3 and counts["users_excluded"] == 2
    assert counts["groups_total"] == 5 and counts["groups_without_rated"] == 2
    # rated (user, candidate) pairs: (0,1), (0,2), (1,3); only (1,3) is in no informative group
    assert counts["targets_rated"] == 3 and counts["targets_excluded"] == 1
    assert counts["likes_rated"] == 2 and counts["likes_excluded"] == 1


def test_holm() -> None:
    assert np.allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_exclusion_table(interactions: pd.DataFrame) -> None:
    split = make_split(interactions, 60, 40, 0.7, 0.15, 0.5, seed=7)
    world = split.world(interactions, "test")
    table = exclusion_table(world).set_index("rule")
    total = table.loc["population", "target_likes"]
    assert total == world.target_likes.nnz
    assert table.loc["evaluated", "users"] == len(world.eval_users())
    assert table.loc["evaluated", "target_likes"] + table.loc["excluded: no known like", "target_likes"] == total


def test_scores_to_topk() -> None:
    frame = pd.DataFrame({"user": [2, 2, 2, 7], "cand": [10, 11, 12, 13], "slot": [0, 1, 2, 0]})
    top = scores_to_topk(frame, np.array([0.1, 0.9, 0.5, 0.3]), np.array([2, 7]), m=3, k=2)
    assert top.tolist() == [[11, 12], [13, -1]]
