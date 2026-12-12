"""Part-3 diagnostics of the relevance filter (all computed on the pair table of the lists)."""

from __future__ import annotations

import logging
from typing import Dict, Sequence

import numpy as np
import pandas as pd

from models.relevance import LABEL_RELATED, LABEL_UNLABELED, LABEL_UNRELATED, TeacherThresholds

logger = logging.getLogger(__name__)

__all__ = ["STRATA", "filter_by_stratum", "label_free_check", "pair_strata", "report_fold_quality", "threshold_sweep"]

STRATA = ("CF only", "CF + content", "content only")


def pair_strata(membership: Dict[str, np.ndarray], content: str = "content") -> np.ndarray:
    """0 = proposed only by collaborative sources, 1 = by both kinds, 2 = only by the e5 neighbours."""
    in_content = membership[content]
    in_cf = np.zeros_like(in_content)
    for name, present in membership.items():
        if name != content:
            in_cf |= present
    return np.where(in_cf & ~in_content, 0, np.where(in_cf, 1, 2)).astype(np.int8)


def _row(labels: np.ndarray, keep: np.ndarray) -> Dict[str, float]:
    labeled = labels != LABEL_UNLABELED
    rel = labels == LABEL_RELATED
    unrel = labels == LABEL_UNRELATED
    return {
        "pairs": int(len(labels)),
        "labelled_share": float(labeled.mean()) if len(labels) else np.nan,
        "related_before": float(rel[labeled].mean()) if labeled.any() else np.nan,
        "related_after": float(rel[labeled & keep].mean()) if (labeled & keep).any() else np.nan,
        "kept_share": float(keep.mean()) if len(labels) else np.nan,
        "kept_of_related": float(keep[rel].mean()) if rel.any() else np.nan,
        "kept_of_unrelated": float(keep[unrel].mean()) if unrel.any() else np.nan,
    }


def filter_by_stratum(labels: np.ndarray, keep: np.ndarray, strata: np.ndarray) -> pd.DataFrame:
    """Share of related pairs among the labelled ones before / after the filter, by source stratum."""
    rows = {name: _row(labels[strata == s], keep[strata == s]) for s, name in enumerate(STRATA)}
    rows["all pairs"] = _row(labels, keep)
    return pd.DataFrame(rows).T


def label_free_check(pairs: pd.DataFrame, keep: np.ndarray, thr: TeacherThresholds) -> pd.DataFrame:
    """Mean full-text similarities of kept vs removed pairs, including the unlabelled ones."""
    tf, e5 = pairs["tfidf_full"].to_numpy(), pairs["e5_full"].to_numpy()
    both_high = (tf >= thr.tfidf_pos) & (e5 >= thr.e5_pos)
    rows = {}
    for name, mask in (("kept", keep), ("removed", ~keep)):
        rows[name] = {
            "pairs": int(mask.sum()),
            "mean_tfidf_full": float(tf[mask].mean()) if mask.any() else np.nan,
            "mean_e5_full": float(e5[mask].mean()) if mask.any() else np.nan,
            "share_both_above_q_pos": float(both_high[mask].mean()) if mask.any() else np.nan,
        }
    return pd.DataFrame(rows).T


def threshold_sweep(p_rel: np.ndarray, labels: np.ndarray, indptr: np.ndarray, taus: Sequence[float]) -> pd.DataFrame:
    """For every candidate threshold: kept share, related share after the filter, list lengths."""
    labeled = labels != LABEL_UNLABELED
    rel = labels == LABEL_RELATED
    anchor_of = np.repeat(np.arange(len(indptr) - 1), np.diff(indptr))
    rows = []
    for tau in taus:
        keep = p_rel >= tau
        lengths = np.bincount(anchor_of[keep], minlength=len(indptr) - 1)
        rows.append(
            {
                "tau": float(tau),
                "kept_share": float(keep.mean()),
                "related_after": float(rel[labeled & keep].mean()) if (labeled & keep).any() else np.nan,
                "kept_of_related": float(keep[rel].mean()) if rel.any() else np.nan,
                "mean_list_len": float(lengths.mean()),
                "empty_lists": int((lengths == 0).sum()),
            }
        )
    return pd.DataFrame(rows).set_index("tau")


def report_fold_quality(labels: np.ndarray, p_rel: np.ndarray, mask: np.ndarray, tau: float) -> Dict[str, float]:
    """Precision / recall / F1 / accuracy at ``tau`` on the labelled pairs in ``mask``."""
    labeled = mask & (labels != LABEL_UNLABELED)
    y = labels[labeled] == LABEL_RELATED
    pred = p_rel[labeled] >= tau
    tp = float((pred & y).sum())
    precision = tp / max(pred.sum(), 1)
    recall = tp / max(y.sum(), 1)
    return {
        "pairs": float(labeled.sum()),
        "related_share": float(y.mean()),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / max(precision + recall, 1e-12),
        "accuracy": float((pred == y).mean()),
    }
