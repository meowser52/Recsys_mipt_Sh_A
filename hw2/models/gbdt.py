"""Thin XGBoost wrapper shared by the relevance, attractiveness and ranking models.

Training runs on the GPU (``device="cuda"``, histogram trees) with early stopping on a
held-out part; ``qid`` switches to learning-to-rank (LambdaMART, ``rank:ndcg``).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import xgboost as xgb

logger = logging.getLogger(__name__)

__all__ = ["GBDTModel", "train_gbdt"]


@dataclass
class GBDTModel:
    booster: xgb.Booster
    features: List[str]
    best_iteration: int
    history: Dict[str, Dict[str, List[float]]]

    def predict(self, frame: pd.DataFrame, batch: int = 2_000_000) -> np.ndarray:
        out = np.empty(len(frame), dtype=np.float32)
        for start in range(0, len(frame), batch):
            chunk = xgb.DMatrix(
                frame[self.features].iloc[start : start + batch].to_numpy(np.float32), feature_names=self.features
            )
            out[start : start + batch] = self.booster.predict(chunk, iteration_range=(0, self.best_iteration + 1))
        return out

    def importance(self, kind: str = "total_gain") -> pd.Series:
        score = self.booster.get_score(importance_type=kind)
        return pd.Series({f: score.get(f, 0.0) for f in self.features}).sort_values(ascending=False)


def train_gbdt(
    params: Dict,
    features: List[str],
    train: pd.DataFrame,
    y_train: np.ndarray,
    valid: pd.DataFrame,
    y_valid: np.ndarray,
    objective: str,
    n_rounds: int,
    early_stopping: int,
    seed: int,
    device: str,
    qid_train: Optional[np.ndarray] = None,
    qid_valid: Optional[np.ndarray] = None,
    weight_train: Optional[np.ndarray] = None,
    weight_valid: Optional[np.ndarray] = None,
    eval_metric: Optional[str] = None,
) -> GBDTModel:
    """Fit with early stopping on ``valid``; rows of a query must be contiguous when ``qid`` is given."""
    full = {
        "objective": objective,
        "tree_method": "hist",
        "device": device,
        "seed": seed,
        "max_bin": 256,
        **params,
    }
    if eval_metric:
        full["eval_metric"] = eval_metric
    dtrain = xgb.DMatrix(
        train[features].to_numpy(np.float32), label=y_train, weight=weight_train, qid=qid_train, feature_names=features
    )
    dvalid = xgb.DMatrix(
        valid[features].to_numpy(np.float32), label=y_valid, weight=weight_valid, qid=qid_valid, feature_names=features
    )
    history: Dict[str, Dict[str, List[float]]] = {}
    booster = xgb.train(
        full,
        dtrain,
        num_boost_round=n_rounds,
        evals=[(dtrain, "train"), (dvalid, "valid")],
        early_stopping_rounds=early_stopping,
        evals_result=history,
        verbose_eval=max(n_rounds // 10, 1),
    )
    best = int(getattr(booster, "best_iteration", n_rounds - 1))
    metric = list(history["valid"])[-1]
    logger.info("%s: best iteration %d, valid %s %.5f", objective, best, metric, history["valid"][metric][best])
    return GBDTModel(booster=booster, features=list(features), best_iteration=best, history=history)
