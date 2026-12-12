"""Experiment context: data, split, worlds, user groups, sources and the i2i lists.

Heavy artefacts are cached under ``cfg.paths.cache_dir`` (text representations, LightGCN
embeddings, the pair table); ``recompute=True`` ignores the caches.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from models.base import HistoryData, I2ISource, build_source
from models.candidates import I2ILists, build_union, csr_indptr, rrf_score
from models.colike import ColikeSource
from models.pair_features import ItemStats, TextSignals, add_pair_features, item_stats
from models.text_signals import load_or_compute_text_signals
from utils.config import PipelineConfig
from utils.data import ZenData, load_processed
from utils.split import PART_A, PART_H, PART_TEST, PART_V, Split, World, make_split

logger = logging.getLogger(__name__)

__all__ = ["Context", "build_lists", "fit_sources", "part_sizes", "setup", "with_candidates"]

WORLDS = ("train", "fit", "valid", "test")


@dataclass
class Context:
    cfg: PipelineConfig
    data: ZenData
    split: Split
    worlds: Dict[str, World]
    history: HistoryData
    stats: ItemStats
    text: TextSignals
    users: Dict[str, np.ndarray]  # named user sets (sorted global ids)
    sources: Dict[str, I2ISource] = field(default_factory=dict)

    @property
    def cache(self) -> Path:
        return Path(self.cfg.paths.cache_dir)

    @property
    def device(self) -> str:
        return self.cfg.device


def _user_sets(split: Split, worlds: Dict[str, World], n_select: int, seed: int) -> Dict[str, np.ndarray]:
    """G1 / G2 users that are evaluable in each world; G1 validation users split into selection / check."""
    g2 = split.ranker_users
    valid_users = worlds["valid"].eval_users()
    g1_valid = valid_users[~g2[valid_users]]
    rng = np.random.default_rng(seed)
    select = np.sort(rng.choice(g1_valid, min(n_select, len(g1_valid)), replace=False))
    train_users = worlds["train"].eval_users()
    fit_users = worlds["fit"].eval_users()
    return {
        "attract_train": train_users[~g2[train_users]],  # G1, (H -> A)
        "ranker_train": fit_users[g2[fit_users]],  # G2, (H+V -> A)
        "select": select,  # G1 sample S, (H+A -> V): every hyperparameter choice
        "valid_check": np.setdiff1d(g1_valid, select),  # G1 outside S, (H+A -> V): untouched ranker check
        "valid_g2": valid_users[g2[valid_users]],  # G2, (H+A -> V): reported parts 3-4
        "test": worlds["test"].eval_users(),  # everybody, (train -> test)
    }


def setup(cfg: PipelineConfig, data: Optional[ZenData] = None, with_text: bool = True) -> Context:
    """Load the processed data (unless given), split it, build the worlds, user sets and text signals."""
    start = time.time()
    data = data if data is not None else load_processed(Path(cfg.paths.processed_dir))
    inter = data.interactions
    s = cfg.split
    split = make_split(inter, data.n_users, data.n_items, s.history_frac, s.attract_frac, s.ranker_user_frac, s.seed)
    worlds = {name: split.world(inter, name) for name in WORLDS}
    train = worlds["train"]
    stats = item_stats(train.known_likes, train.known_rated, data.items)
    text = None
    if with_text:
        text = load_or_compute_text_signals(
            data.items, cfg.content, cfg.paths.encoder_dir, Path(cfg.paths.cache_dir), cfg.device
        )
    users = _user_sets(split, worlds, cfg.eval.select_users, cfg.eval.seed)
    # LightGCN early stopping looks only at V likes of the selection sample S, like every other choice
    in_select = np.zeros(data.n_users, dtype=np.float32)
    in_select[users["select"]] = 1.0
    select_valid_likes = (sp.diags(in_select) @ worlds["valid"].target_likes).tocsr()
    select_valid_likes.eliminate_zeros()
    history = HistoryData(
        likes=train.known_likes,
        rated=train.known_rated,
        dislikes=train.known_dislikes,
        device=cfg.device,
        valid_likes=select_valid_likes,
        valid_exclude=worlds["valid"].known_rated,
        content_emb=None if text is None else text.e5_full,
    )
    logger.info("setup done in %.0fs; user sets: %s", time.time() - start, {k: len(v) for k, v in users.items()})
    return Context(cfg=cfg, data=data, split=split, worlds=worlds, history=history, stats=stats, text=text, users=users)


def fit_sources(ctx: Context, recompute: bool = False) -> Dict[str, I2ISource]:
    """Fit every candidate source on H (LightGCN embeddings are cached)."""
    cfg = ctx.cfg
    configs = {"colike": cfg.colike, "ials": cfg.ials, "lightgcn": cfg.lightgcn, "content": cfg.content}
    ctx.cache.mkdir(parents=True, exist_ok=True)
    for name in cfg.candidates.sources:
        start = time.time()
        source = build_source(name, configs[name])
        cache = ctx.cache / "lightgcn_embedding.pt"
        if name == "lightgcn" and cache.exists() and not recompute:
            source.load(cache, ctx.history)
        else:
            source.fit(ctx.history)
            if name == "lightgcn":
                source.save(cache)
        ctx.sources[name] = source
        logger.info("source %s ready in %.0fs", name, time.time() - start)
        torch.cuda.empty_cache()
    return ctx.sources


def build_lists(ctx: Context, recompute: bool = False) -> I2ILists:
    """Union of the per-source neighbours with all pair features (cached as parquet)."""
    cfg = ctx.cfg.candidates
    cache = ctx.cache / "i2i_pairs.parquet"
    if cache.exists() and not recompute:
        pairs = pd.read_parquet(cache)
        lists = I2ILists(
            pairs=pairs, indptr=csr_indptr(pairs["anchor"].to_numpy(), ctx.data.n_items), sources=tuple(cfg.sources)
        )
    else:
        neighbors = {}
        for name in cfg.sources:
            start = time.time()
            neighbors[name] = ctx.sources[name].neighbors(cfg.k_per_source)
            logger.info("neighbours of %s in %.0fs", name, time.time() - start)
        lists = build_union(neighbors, ctx.data.n_items, cfg.rrf_k)
        colike = ctx.sources["colike"]
        assert isinstance(colike, ColikeSource)
        add_pair_features(lists, ctx.sources, colike.cooc, ctx.text, ctx.stats, ctx.device)
        lists.pairs.to_parquet(cache, index=False)
        torch.cuda.empty_cache()
    lists.pairs["base"] = rrf_score(lists.pairs, cfg.sources, cfg.k_per_source, cfg.rrf_k)
    return lists


def part_sizes(split: Split, inter: pd.DataFrame) -> pd.DataFrame:
    """Ratings and likes in every part of the split."""
    names = {PART_H: "H (история)", PART_A: "A (метки)", PART_V: "V (валидация)", PART_TEST: "test"}
    rating = inter["rating"].to_numpy()
    rows = []
    for part, name in names.items():
        mask = split.part == part
        rows.append(
            {
                "part": name,
                "ratings": int(mask.sum()),
                "likes": int(rating[mask].sum()),
                "users": int(np.unique(inter["user"].to_numpy()[mask]).size),
            }
        )
    out = pd.DataFrame(rows).set_index("part")
    out["like_rate"] = out["likes"] / out["ratings"]
    return out


def with_candidates(cfg: PipelineConfig, **changes: object) -> PipelineConfig:
    """Copy of the config with updated candidate settings (e.g. the selected ``rrf_k``)."""
    return replace(cfg, candidates=replace(cfg.candidates, **changes))
