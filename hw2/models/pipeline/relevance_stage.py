"""Relevance stage: teacher thresholds and labels, cross-fitted student, the filter mask."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd

from models.candidates import I2ILists, source_membership
from models.pipeline.context import Context
from models.relevance import (
    TeacherThresholds,
    fit_relevance,
    null_thresholds,
    teacher_labels,
    text_ok_items,
)
from models.relevance_report import pair_strata

logger = logging.getLogger(__name__)

__all__ = ["RelevanceStage", "run_relevance"]


@dataclass
class RelevanceStage:
    thresholds: TeacherThresholds
    labels: np.ndarray  # teacher label per pair (1 / 0 / -1)
    strata: np.ndarray  # 0 CF only, 1 CF + content, 2 content only
    p_rel: np.ndarray  # out-of-fold student probability per pair
    fold: np.ndarray
    tau: float
    fold_metrics: pd.DataFrame
    importance: pd.Series

    @property
    def keep(self) -> np.ndarray:
        return self.p_rel >= self.tau


def run_relevance(ctx: Context, lists: I2ILists, recompute: bool = False) -> RelevanceStage:
    cfg = ctx.cfg.relevance
    pairs = lists.pairs
    thr = null_thresholds(
        ctx.text, ctx.data.n_items, cfg.n_random_pairs, cfg.pos_quantile, cfg.neg_quantile, cfg.seed, ctx.device
    )
    labels = teacher_labels(pairs, thr, text_ok_items(ctx.stats, cfg.min_text_chars))
    member = source_membership(pairs, ctx.cfg.candidates.sources, ctx.cfg.candidates.k_per_source)
    strata = pair_strata(member)
    counts = pd.Series(labels).value_counts().to_dict()
    logger.info("teacher labels over %d pairs: %s", len(labels), counts)
    cache = ctx.cache / "relevance.npz"
    if cache.exists() and not recompute:
        z = np.load(cache, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        fold_metrics = pd.DataFrame(meta["fold_metrics"])
        importance = pd.Series(meta["importance"])
        return RelevanceStage(thr, labels, strata, z["p_rel"], z["fold"], float(meta["tau"]), fold_metrics, importance)
    res = fit_relevance(pairs, labels, strata != 2, cfg, ctx.device)
    importance = sum(m.importance() for m in res.models) / len(res.models)
    meta: Dict[str, object] = {
        "tau": res.threshold,
        "fold_metrics": res.fold_metrics.reset_index().to_dict(orient="list"),
        "importance": importance.sort_values(ascending=False).to_dict(),
    }
    np.savez(cache, p_rel=res.p_rel, fold=res.fold, meta=json.dumps(meta))
    return RelevanceStage(
        thr,
        labels,
        strata,
        res.p_rel,
        res.fold,
        res.threshold,
        res.fold_metrics,
        importance.sort_values(ascending=False),
    )
