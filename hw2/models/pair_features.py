"""Features of (anchor, candidate) pairs of the i2i lists.

Groups of features (all computed on H and the item texts only):

* ``sim_<source>`` -- similarity of every source for every pair (not only where the
  source proposed it), ``rank_<source>``, ``n_sources``, ``base`` (from the union);
* co-occurrence: ``colike``, ``corate`` and derived ``p_like_given_a`` = P(like c | like a),
  ``cond_like`` = smoothed P(like c | like a, rated c), ``lift``, ``jaccard``, ``exposure``;
* text: ``tfidf_full`` / ``e5_full`` (title + beginning of the body; the relevance *teacher* signals),
  ``tfidf_title`` / ``e5_title`` (titles only);
* item statistics of both ends: H likes, ratings, smoothed like rate, text lengths.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List

import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch

from models.base import I2ISource
from models.candidates import I2ILists
from models.colike import PairCooccurrence
from utils.gpu_ops import rowwise_dot, sparse_pair_dot

logger = logging.getLogger(__name__)

__all__ = ["ItemStats", "TextSignals", "add_pair_features", "item_stats", "pair_text_similarity"]

SMOOTH = 20.0  # pseudo-ratings of the like-rate priors


@dataclass(frozen=True)
class ItemStats:
    likes: np.ndarray
    rated: np.ndarray
    like_rate: np.ndarray  # smoothed towards the global like rate
    title_len: np.ndarray
    body_len: np.ndarray


@dataclass(frozen=True)
class TextSignals:
    tfidf_full: sp.csr_matrix
    tfidf_title: sp.csr_matrix
    e5_full: np.ndarray
    e5_title: np.ndarray


def item_stats(likes: sp.csr_matrix, rated: sp.csr_matrix, items: pd.DataFrame) -> ItemStats:
    n_likes = np.asarray(likes.sum(axis=0)).ravel().astype(np.float32)
    n_rated = np.asarray(rated.sum(axis=0)).ravel().astype(np.float32)
    global_rate = n_likes.sum() / max(n_rated.sum(), 1.0)
    rate = (n_likes + SMOOTH * global_rate) / (n_rated + SMOOTH)
    return ItemStats(
        likes=n_likes,
        rated=n_rated,
        like_rate=rate.astype(np.float32),
        title_len=items["title"].str.len().to_numpy(dtype=np.float32),
        body_len=items["content"].str.len().to_numpy(dtype=np.float32),
    )


def pair_text_similarity(
    text: TextSignals, indptr: np.ndarray, anchor: np.ndarray, cand: np.ndarray, device: str
) -> Dict[str, np.ndarray]:
    """The four text similarities for pairs given in CSR layout (sorted by anchor)."""
    e5_full = torch.from_numpy(text.e5_full).to(device)
    e5_title = torch.from_numpy(text.e5_title).to(device)
    out = {
        "tfidf_full": sparse_pair_dot(text.tfidf_full, indptr, cand, device),
        "tfidf_title": sparse_pair_dot(text.tfidf_title, indptr, cand, device, block=1024),
        "e5_full": rowwise_dot(e5_full, e5_full, anchor, cand),
        "e5_title": rowwise_dot(e5_title, e5_title, anchor, cand),
    }
    del e5_full, e5_title
    torch.cuda.empty_cache()
    return out


def add_pair_features(
    lists: I2ILists,
    sources: Dict[str, I2ISource],
    cooc: PairCooccurrence,
    text: TextSignals,
    stats: ItemStats,
    device: str,
) -> List[str]:
    """Add the feature columns to ``lists.pairs`` in place and return their names."""
    pairs = lists.pairs
    a = pairs["anchor"].to_numpy()
    c = pairs["cand"].to_numpy()
    for name, source in sources.items():
        if name == "content":
            continue  # identical to e5_full below
        pairs[f"sim_{name}"] = source.pair_scores(a, c)
        logger.info("pair feature sim_%s done", name)
    counts = cooc.pair_counts(lists.indptr, c)
    colike, corate = counts["colike"], counts["corate"]
    likes_a, likes_c = stats.likes[a], stats.likes[c]
    rate_c = stats.like_rate[c]
    pairs["colike"] = colike
    pairs["corate"] = corate
    pairs["p_like_given_a"] = colike / np.maximum(likes_a, 1.0)
    pairs["cond_like"] = (colike + SMOOTH * rate_c) / (corate + SMOOTH)
    pairs["lift"] = pairs["cond_like"].to_numpy() / rate_c
    pairs["jaccard"] = colike / np.maximum(likes_a + likes_c - colike, 1.0)
    pairs["exposure"] = corate / np.maximum(likes_a, 1.0)
    for key, values in pair_text_similarity(text, lists.indptr, a, c, device).items():
        pairs[key] = values
    for end, idx in (("a", a), ("c", c)):
        pairs[f"log_likes_{end}"] = np.log1p(stats.likes[idx])
        pairs[f"log_rated_{end}"] = np.log1p(stats.rated[idx])
        pairs[f"like_rate_{end}"] = stats.like_rate[idx]
    pairs["log_title_len_c"] = np.log1p(stats.title_len[c])
    pairs["log_body_len_c"] = np.log1p(stats.body_len[c])
    names = [col for col in pairs.columns if col not in ("anchor", "cand")]
    for col in names:
        if pairs[col].dtype == np.float64:
            pairs[col] = pairs[col].astype(np.float32)
    logger.info("pair features: %d columns for %d pairs", len(names), len(pairs))
    return names
