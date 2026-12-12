"""Relevance labelling, attractiveness examples, LightGCN adjacency, iALS fold-in, text helpers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from models.attractiveness import cap_anchors, rated_triples
from models.base import HistoryData
from models.candidates import build_union
from models.ials import IALSSource
from models.lightgcn import normalized_adjacency
from models.relevance import (
    LABEL_RELATED,
    LABEL_UNLABELED,
    LABEL_UNRELATED,
    STUDENT_FEATURES,
    TeacherThresholds,
    pair_folds,
    teacher_labels,
)
from tests.conftest import random_csr
from utils.config import IALSConfig
from utils.text import StemAnalyzer, clean_text


def test_teacher_labels_and_student_features() -> None:
    pairs = pd.DataFrame({"tfidf_full": [0.9, 0.01, 0.9, 0.5], "e5_full": [0.95, 0.70, 0.70, 0.85]})
    thr = TeacherThresholds(
        tfidf_pos=0.3, e5_pos=0.9, tfidf_neg=0.05, e5_neg=0.75, null_tfidf=np.zeros(1), null_e5=np.zeros(1)
    )
    labels = teacher_labels(pairs, thr)
    assert labels.tolist() == [LABEL_RELATED, LABEL_UNRELATED, LABEL_UNLABELED, LABEL_UNLABELED]
    pairs["anchor"], pairs["cand"] = [0, 1, 2, 3], [1, 2, 3, 0]
    short = teacher_labels(pairs, thr, text_ok=np.array([True, False, True, True]))
    assert short.tolist() == [LABEL_UNLABELED, LABEL_UNLABELED, LABEL_UNLABELED, LABEL_UNLABELED]
    # the student never sees provenance (ranks, number of sources, fusion score) or the teacher signals
    banned = {"tfidf_full", "e5_full", "n_sources", "base", "sim_content"}
    assert not banned & set(STUDENT_FEATURES)
    assert not any(f.startswith("rank_") for f in STUDENT_FEATURES)


def test_pair_folds_are_symmetric(rng: np.random.Generator) -> None:
    a, c = rng.integers(0, 1000, 500), rng.integers(0, 1000, 500)
    assert np.array_equal(pair_folds(a, c, 5, 3), pair_folds(c, a, 5, 3))
    assert set(np.unique(pair_folds(a, c, 5, 3))) <= set(range(5))


def test_cap_anchors_keeps_subset(rng: np.random.Generator) -> None:
    likes = random_csr(rng, 30, 50, 0.3)
    capped = cap_anchors(likes, 4, seed=1)
    assert (np.diff(capped.indptr) == np.minimum(np.diff(likes.indptr), 4)).all()
    assert (capped.multiply(likes) != capped).nnz == 0


def test_rated_triples_weights(rng: np.random.Generator) -> None:
    n_items, k = 30, 6
    idx = np.stack([rng.choice(np.delete(np.arange(n_items), i), k, replace=False) for i in range(n_items)])
    lists = build_union({"s": (idx, np.ones((n_items, k), np.float32))}, n_items, 60.0)
    anchors = random_csr(rng, 20, n_items, 0.2)
    target_rated = random_csr(rng, 20, n_items, 0.3)
    target_likes = target_rated.multiply(random_csr(rng, 20, n_items, 0.5)).tocsr()
    out = rated_triples(anchors, target_likes, target_rated, lists, np.arange(20), "cpu", max_users=7)
    cand = lists.pairs["cand"].to_numpy()[out["pair"].to_numpy()]
    per_rating = out.assign(cand=cand).groupby(["user", "cand"])["weight"].sum()
    assert np.allclose(per_rating.to_numpy(), 1.0)
    for row in out.sample(min(20, len(out)), random_state=0).itertuples():
        c = cand[row.Index]
        assert target_rated[row.user, c] == 1
        assert row.label == int(target_likes[row.user, c] > 0)
        assert anchors[row.user, row.anchor] == 1


def test_lightgcn_adjacency_is_normalised(rng: np.random.Generator) -> None:
    likes = random_csr(rng, 15, 10, 0.3)
    adj = normalized_adjacency(likes, torch.device("cpu")).to_dense().numpy()
    assert np.allclose(adj, adj.T, atol=1e-6)
    a = np.zeros((25, 25))
    a[:15, 15:] = likes.toarray()
    a[15:, :15] = likes.toarray().T
    deg = a.sum(1)
    inv = np.zeros_like(deg)
    inv[deg > 0] = deg[deg > 0] ** -0.5
    assert np.allclose(adj, inv[:, None] * a * inv[None, :], atol=1e-6)


def test_ials_fold_in_is_the_exact_least_squares_solution(rng: np.random.Generator) -> None:
    likes = random_csr(rng, 40, 25, 0.2)
    cfg = IALSConfig(factors=8, n_iters=10, cg_steps=8, l2=0.5)
    model = IALSSource(cfg).fit(
        HistoryData(likes=likes, rated=likes, dislikes=sp.csr_matrix(likes.shape), device="cpu")
    )
    folded = model.fold_in(likes, steps=30).double().numpy()
    y = model.item_factors.double().numpy()
    for u in range(likes.shape[0]):
        liked = likes[u].indices
        a = y.T @ y + cfg.alpha * y[liked].T @ y[liked] + cfg.l2 * np.eye(cfg.factors)
        b = (1.0 + cfg.alpha) * y[liked].sum(axis=0)
        assert np.allclose(folded[u], np.linalg.solve(a, b), atol=1e-4)


def test_text_helpers() -> None:
    text = "Котики / Фото: site.ru и https://ya.ru/x КОТИКИ бегают"
    cleaned = clean_text(text, 100)
    assert "http" not in cleaned and "site.ru" not in cleaned
    stems = StemAnalyzer()("Котики бегают, котик бежал")
    assert stems[0] == stems[2]
