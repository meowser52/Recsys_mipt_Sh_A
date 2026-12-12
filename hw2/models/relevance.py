"""Relevance of a candidate to its anchor: teacher auto-labels and the student model.

Teacher (automatic labelling). Two similarities of the title plus the beginning of the body
(first 3000 characters; e5 sees at most 512 tokens): lexical (TF-IDF cosine over Snowball
stems) and semantic (cosine of e5 embeddings). Their null distribution is estimated on
random item pairs. A pair is *related* when both similarities exceed the ``pos_quantile``
of random pairs, *unrelated* when both are below the ``neg_quantile``, and unlabelled
otherwise (the signals disagree, or one of the articles is too short for a reliable text
similarity).

Student. A gradient-boosting classifier whose features never reveal *where* a pair came
from: no per-source ranks, no number of sources, no fusion score and neither ``tfidf_full``
nor ``e5_full`` (those define the content source and the labels). It sees collaborative
similarities that exist for every pair (co-like statistics, iALS / LightGCN cosines),
title-only text similarities and item statistics, with monotone (+1) constraints on the
similarities. It is trained only on pairs proposed by at least one collaborative source:
inside the union a pair with weak collaborative evidence could only have entered through
the e5 neighbours, so training on content-only pairs would teach "weak co-likes => related"
(a selection effect). Mirror pairs (a, c) and (c, a) share features and labels, so the
cross-fitting folds are defined on the unordered pair {a, c}; every pair, collaborative or
content-only, gets ``p_rel`` from the model of its own fold, which saw neither the pair nor
its mirror (a content-only (a, c) may have a labelled collaborative mirror (c, a)). The
filter keeps pairs with ``p_rel >= tau``; ``tau`` maximises F1 on the out-of-fold
predictions of all folds except ``report_fold``, which is kept for the part-3 report.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

from models.gbdt import GBDTModel, train_gbdt
from models.pair_features import ItemStats, TextSignals, pair_text_similarity
from utils.split import split_hash

logger = logging.getLogger(__name__)

__all__ = [
    "LABEL_RELATED",
    "LABEL_UNLABELED",
    "LABEL_UNRELATED",
    "STUDENT_FEATURES",
    "RelevanceResult",
    "TeacherThresholds",
    "best_f1_threshold",
    "fit_relevance",
    "null_thresholds",
    "pair_folds",
    "teacher_labels",
    "text_ok_items",
]

LABEL_RELATED, LABEL_UNRELATED, LABEL_UNLABELED = 1, 0, -1
STUDENT_FEATURES = (
    "sim_colike",
    "sim_ials",
    "sim_lightgcn",
    "colike",
    "corate",
    "p_like_given_a",
    "cond_like",
    "lift",
    "jaccard",
    "exposure",
    "tfidf_title",
    "e5_title",
    "log_likes_a",
    "log_rated_a",
    "like_rate_a",
    "log_likes_c",
    "log_rated_c",
    "like_rate_c",
    "log_title_len_c",
    "log_body_len_c",
)


@dataclass(frozen=True)
class TeacherThresholds:
    tfidf_pos: float
    e5_pos: float
    tfidf_neg: float
    e5_neg: float
    null_tfidf: np.ndarray  # random-pair similarities, kept for the notebook plots
    null_e5: np.ndarray


def null_thresholds(
    text: TextSignals, n_items: int, n_pairs: int, pos_q: float, neg_q: float, seed: int, device: str
) -> TeacherThresholds:
    """Quantiles of the teacher similarities on uniformly random item pairs."""
    rng = np.random.default_rng(seed)
    a = np.sort(rng.integers(0, n_items, n_pairs))
    b = rng.integers(0, n_items, n_pairs)
    keep = a != b
    a, b = a[keep], b[keep]
    indptr = np.searchsorted(a, np.arange(n_items + 1)).astype(np.int64)
    sims = pair_text_similarity(text, indptr, a, b, device)
    tf, e5 = sims["tfidf_full"], sims["e5_full"]
    thr = TeacherThresholds(
        tfidf_pos=float(np.quantile(tf, pos_q)),
        e5_pos=float(np.quantile(e5, pos_q)),
        tfidf_neg=float(np.quantile(tf, neg_q)),
        e5_neg=float(np.quantile(e5, neg_q)),
        null_tfidf=tf,
        null_e5=e5,
    )
    logger.info(
        "teacher thresholds: related if tfidf>=%.4f & e5>=%.4f; unrelated if tfidf<=%.4f & e5<=%.4f",
        thr.tfidf_pos,
        thr.e5_pos,
        thr.tfidf_neg,
        thr.e5_neg,
    )
    return thr


def teacher_labels(pairs: pd.DataFrame, thr: TeacherThresholds, text_ok: np.ndarray | None = None) -> np.ndarray:
    """1 related / 0 unrelated / -1 unlabelled; ``text_ok`` (bool per item) marks articles long enough."""
    tf, e5 = pairs["tfidf_full"].to_numpy(), pairs["e5_full"].to_numpy()
    labels = np.full(len(pairs), LABEL_UNLABELED, dtype=np.int8)
    labels[(tf >= thr.tfidf_pos) & (e5 >= thr.e5_pos)] = LABEL_RELATED
    labels[(tf <= thr.tfidf_neg) & (e5 <= thr.e5_neg)] = LABEL_UNRELATED
    if text_ok is not None:
        short = ~(text_ok[pairs["anchor"].to_numpy()] & text_ok[pairs["cand"].to_numpy()])
        labels[short] = LABEL_UNLABELED
    return labels


def pair_folds(anchor: np.ndarray, cand: np.ndarray, n_folds: int, seed: int) -> np.ndarray:
    """Fold of the unordered pair {anchor, cand}: (a, c) and (c, a) always share a fold."""
    lo, hi = np.minimum(anchor, cand), np.maximum(anchor, cand)
    return (split_hash(lo.astype(np.int64), hi.astype(np.int64), seed) % np.uint64(n_folds)).astype(np.int8)


def best_f1_threshold(y_true: np.ndarray, prob: np.ndarray) -> float:
    precision, recall, thresholds = precision_recall_curve(y_true, prob)
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
    return float(thresholds[np.argmax(f1[:-1])])


@dataclass
class RelevanceResult:
    p_rel: np.ndarray  # out-of-fold probability per pair of the lists
    threshold: float
    fold: np.ndarray  # fold of every pair (only collaborative pairs are used in training)
    cf_pair: np.ndarray  # bool: proposed by at least one collaborative source
    models: List[GBDTModel]
    fold_metrics: pd.DataFrame


def _fold_metrics(y: np.ndarray, prob: np.ndarray) -> Dict[str, float]:
    return {
        "n_pairs": float(len(y)),
        "related_share": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, prob)),
        "pr_auc": float(average_precision_score(y, prob)),
    }


def fit_relevance(
    pairs: pd.DataFrame, labels: np.ndarray, cf_pair: np.ndarray, cfg: object, device: str
) -> RelevanceResult:
    """Cross-fitted student over unordered-pair folds; returns out-of-fold ``p_rel`` and ``tau``."""
    rng = np.random.default_rng(cfg.seed)
    features = list(STUDENT_FEATURES)
    monotone = "(" + ",".join("1" if f in cfg.monotone else "0" for f in features) + ")"
    params = {**cfg.params, "monotone_constraints": monotone}
    fold = pair_folds(pairs["anchor"].to_numpy(), pairs["cand"].to_numpy(), cfg.n_folds, cfg.seed)
    labeled = (labels != LABEL_UNLABELED) & cf_pair
    p_rel = np.zeros(len(pairs), dtype=np.float32)
    models, rows = [], []
    for f in range(cfg.n_folds):
        stop_fold = (f + 1) % cfg.n_folds
        train_idx = np.flatnonzero(labeled & (fold != f) & (fold != stop_fold))
        if len(train_idx) > cfg.max_train_pairs:
            train_idx = np.sort(rng.choice(train_idx, cfg.max_train_pairs, replace=False))
        stop_idx = np.flatnonzero(labeled & (fold == stop_fold))
        model = train_gbdt(
            params,
            features,
            pairs.iloc[train_idx],
            labels[train_idx].astype(np.float32),
            pairs.iloc[stop_idx],
            labels[stop_idx].astype(np.float32),
            objective="binary:logistic",
            n_rounds=cfg.n_rounds,
            early_stopping=cfg.early_stopping,
            seed=cfg.seed + f,
            device=device,
            eval_metric="logloss",
        )
        # every pair of fold f (and its mirror) is outside the training and stopping folds of this model
        own = np.flatnonzero(fold == f)
        p_rel[own] = model.predict(pairs.iloc[own])
        held = labeled[own]  # fold metrics on labelled collaborative pairs only
        rows.append({"fold": f, "n_train": len(train_idx), **_fold_metrics(labels[own][held], p_rel[own][held])})
        models.append(model)
    fold_metrics = pd.DataFrame(rows).set_index("fold")
    dev = labeled & (fold != cfg.report_fold)
    tau = best_f1_threshold(labels[dev], p_rel[dev])
    logger.info(
        "relevance student: tau=%.4f (max F1 on out-of-fold dev pairs)\n%s", tau, fold_metrics.round(4).to_string()
    )
    return RelevanceResult(
        p_rel=p_rel, threshold=tau, fold=fold, cf_pair=cf_pair, models=models, fold_metrics=fold_metrics
    )


def text_ok_items(stats: ItemStats, min_chars: int) -> np.ndarray:
    """Articles whose title + body is long enough for a text similarity label."""
    return (stats.title_len + stats.body_len) >= min_chars
