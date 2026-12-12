"""Compute (or load from cache) the four text representations of every article."""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

from models.pair_features import TextSignals
from utils.text import clean_text, encode_texts, tfidf_matrix

logger = logging.getLogger(__name__)

__all__ = ["load_or_compute_text_signals"]


def load_or_compute_text_signals(
    items: pd.DataFrame, cfg: object, encoder_dir: str, cache_dir: Path, device: str
) -> TextSignals:
    """TF-IDF of "title + body" and of titles, e5 embeddings of "title. body" and of titles.

    Results are cached in ``cache_dir`` (``text_*.npz`` / ``.npy``).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    titles = items["title"].tolist()
    bodies = None

    def get_bodies() -> list:
        nonlocal bodies
        if bodies is None:
            bodies = [clean_text(t, cfg.max_chars) for t in items["content"].tolist()]
        return bodies

    paths = {
        name: cache_dir / f"text_{name}"
        for name in ("tfidf_full.npz", "tfidf_title.npz", "e5_full.npy", "e5_title.npy")
    }
    if not paths["tfidf_full.npz"].exists():
        start = time.time()
        docs = [f"{t} {b}" for t, b in zip(titles, get_bodies(), strict=True)]
        sp.save_npz(paths["tfidf_full.npz"], tfidf_matrix(docs, cfg.tfidf_min_df, cfg.tfidf_max_df))
        logger.info("TF-IDF full done in %.0fs", time.time() - start)
    if not paths["tfidf_title.npz"].exists():
        sp.save_npz(paths["tfidf_title.npz"], tfidf_matrix(titles, cfg.title_min_df, 0.5))
    if not paths["e5_full.npy"].exists():
        start = time.time()
        docs = [f"{t}. {b}" for t, b in zip(titles, get_bodies(), strict=True)]
        emb = encode_texts(docs, encoder_dir, cfg.encoder_max_length, cfg.batch_size, device)
        np.save(paths["e5_full.npy"], emb.astype(np.float16))
        logger.info("e5 full done in %.0fs", time.time() - start)
    if not paths["e5_title.npy"].exists():
        emb = encode_texts(titles, encoder_dir, cfg.title_max_length, cfg.batch_size * 8, device)
        np.save(paths["e5_title.npy"], emb.astype(np.float16))
    return TextSignals(
        tfidf_full=sp.load_npz(paths["tfidf_full.npz"]).tocsr(),
        tfidf_title=sp.load_npz(paths["tfidf_title.npz"]).tocsr(),
        e5_full=np.load(paths["e5_full.npy"]).astype(np.float32),
        e5_title=np.load(paths["e5_title.npy"]).astype(np.float32),
    )
