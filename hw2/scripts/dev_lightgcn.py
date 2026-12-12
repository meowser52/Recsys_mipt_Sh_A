"""Development sweep: LightGCN learning rate (short runs) and the iALS reference recall.

Everything is measured on V likes of the selection sample S of G1 users (as in the notebook).

Usage (from ``hw2/``)::

    python -m scripts.dev_lightgcn --epochs 10 --lrs 1e-3 3e-3 1e-2
"""

from __future__ import annotations

import argparse
import logging
from dataclasses import replace

import numpy as np
import torch

from models.base import HistoryData, build_source
from models.pipeline import setup
from utils.config import PipelineConfig
from utils.gpu_ops import dense_rows, iter_blocks

logger = logging.getLogger("dev_lightgcn")


@torch.no_grad()
def user_recall(
    user_vec: torch.Tensor, item_vec: torch.Tensor, data: HistoryData, users: np.ndarray, k: int = 50
) -> float:
    out = []
    for start, end in iter_blocks(len(users), 1024):
        batch = users[start:end]
        scores = user_vec[torch.from_numpy(batch).to(user_vec.device)] @ item_vec.T
        scores[dense_rows(data.valid_exclude, batch, scores.device) > 0] = -torch.inf
        top = torch.topk(scores, k, dim=1).indices
        target = dense_rows(data.valid_likes, batch, scores.device)
        out.append((target.gather(1, top).sum(1) / target.sum(1).clamp_min(1)).cpu().numpy())
    return float(np.concatenate(out).mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--lrs", type=float, nargs="+", default=[1e-3, 3e-3, 1e-2])
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    cfg = PipelineConfig()
    # same split, worlds and selection sample S as the notebook: only V likes of S are used here
    ctx = setup(cfg, with_text=False)
    hist = ctx.history
    rng = np.random.default_rng(cfg.seed)
    users = ctx.users["select"]
    users = np.sort(rng.choice(users, min(10000, len(users)), replace=False))
    ials = build_source("ials", cfg.ials).fit(hist)
    logger.info(
        "iALS user Recall@50 %.4f (trained user factors)",
        user_recall(ials.user_factors, ials.item_factors, hist, users),
    )
    pop = torch.from_numpy(ctx.stats.likes).to(cfg.device)
    logger.info(
        "popularity Recall@50 %.4f",
        user_recall(torch.ones((ctx.data.n_users, 1), device=cfg.device), pop[:, None], hist, users),
    )
    for lr in args.lrs:
        src = build_source(
            "lightgcn", replace(cfg.lightgcn, lr=lr, max_epochs=args.epochs, eval_every=2, patience=10)
        ).fit(hist)
        logger.info("lr %.0e: best Recall@50 %.4f", lr, src.best_recall)
        del src
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
