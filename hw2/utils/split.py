"""Reproducible within-user split of ``trainRatings`` and the evaluation "worlds".

There are no timestamps, so ``trainRatings`` of every user is split by a deterministic
pseudo-random key ``hash(seed, user, item)``, stratified by the rating value:

* ``H`` (history) -- builds the i2i lists, CF models and every statistic / feature;
* ``A`` -- labels: users of group G1 label the attractiveness model, users of group G2
  label the final ranker (disjoint users, so no stacking leak between the two models);
* ``V`` -- validation.

The original ``testRatings`` never enter fitting, features or selection; they are used for the final
metrics, the report-only test rows and descriptive statistics. A *world* is the pair
(known history, targets); known items are excluded from candidates, known likes are the
anchors of the user's lists:

* ``train`` = (H, A) -- attractiveness examples of G1;
* ``fit`` = (H+V, A) -- ranker training rows of G2 (V is known, so hidden V likes are never
  labelled as negatives, and the anchor share 85% is close to the test one);
* ``valid`` = (H+A, V) -- selection (G1) and the reported validation numbers (G2);
* ``test`` = (H+A+V, test) -- the final table.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict

import numpy as np
import pandas as pd
import scipy.sparse as sp

logger = logging.getLogger(__name__)

__all__ = ["PART_A", "PART_H", "PART_TEST", "PART_V", "Split", "World", "make_split", "split_hash"]

PART_H, PART_A, PART_V, PART_TEST = 0, 1, 2, 3
_M1, _M2 = np.uint64(0xBF58476D1CE4E5B9), np.uint64(0x94D049BB133111EB)


def split_hash(user: np.ndarray, item: np.ndarray, seed: int) -> np.ndarray:
    """SplitMix64 of ``(seed, user, item)``: an order-independent pseudo-random key."""
    with np.errstate(over="ignore"):
        x = (user.astype(np.uint64) << np.uint64(32)) | item.astype(np.uint64)
        x ^= np.uint64((seed * 0x9E3779B97F4A7C15) % (1 << 64))
        x = (x ^ (x >> np.uint64(30))) * _M1
        x = (x ^ (x >> np.uint64(27))) * _M2
        return x ^ (x >> np.uint64(31))


@dataclass(frozen=True)
class World:
    """Known history and targets of one evaluation setting, as user x item CSR matrices."""

    name: str
    known_likes: sp.csr_matrix  # anchors
    known_rated: sp.csr_matrix  # excluded from recommendations
    known_dislikes: sp.csr_matrix
    target_likes: sp.csr_matrix  # relevant items
    target_rated: sp.csr_matrix  # likes and non-likes of the target part (for like-share metrics)

    def eval_users(self) -> np.ndarray:
        """Users with at least one known like and at least one target like."""
        has_anchor = np.diff(self.known_likes.indptr) > 0
        has_target = np.diff(self.target_likes.indptr) > 0
        return np.flatnonzero(has_anchor & has_target)


@dataclass(frozen=True)
class Split:
    """Part label of every interaction plus the user groups of the A part."""

    part: np.ndarray  # PART_* per row of the interaction table
    ranker_users: np.ndarray  # bool per user: True -> G2 (ranker labels), False -> G1 (attractiveness)
    n_users: int
    n_items: int

    def matrix(self, inter: pd.DataFrame, parts: tuple, rating: int | None = None) -> sp.csr_matrix:
        """Binary user x item CSR of the interactions in ``parts`` (optionally one rating value)."""
        mask = np.isin(self.part, parts)
        if rating is not None:
            mask &= inter["rating"].to_numpy() == rating
        rows, cols = inter["user"].to_numpy()[mask], inter["item"].to_numpy()[mask]
        mat = sp.csr_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(self.n_users, self.n_items))
        mat.sum_duplicates()
        mat.sort_indices()
        return mat

    def world(self, inter: pd.DataFrame, name: str) -> World:
        known_parts: Dict[str, tuple] = {
            "train": (PART_H,),
            "fit": (PART_H, PART_V),
            "valid": (PART_H, PART_A),
            "test": (PART_H, PART_A, PART_V),
        }
        target_part: Dict[str, int] = {"train": PART_A, "fit": PART_A, "valid": PART_V, "test": PART_TEST}
        known = known_parts[name]
        return World(
            name=name,
            known_likes=self.matrix(inter, known, rating=1),
            known_rated=self.matrix(inter, known),
            known_dislikes=self.matrix(inter, known, rating=0),
            target_likes=self.matrix(inter, (target_part[name],), rating=1),
            target_rated=self.matrix(inter, (target_part[name],)),
        )


def make_split(
    inter: pd.DataFrame,
    n_users: int,
    n_items: int,
    history_frac: float,
    attract_frac: float,
    ranker_user_frac: float,
    seed: int,
) -> Split:
    """Stratified (user, rating) split of the train rows; test rows keep ``PART_TEST``."""
    is_test = inter["is_test"].to_numpy()
    user = inter["user"].to_numpy()
    item = inter["item"].to_numpy()
    rating = inter["rating"].to_numpy()
    part = np.full(len(inter), PART_TEST, dtype=np.int8)
    train_idx = np.flatnonzero(~is_test)
    u, r = user[train_idx], rating[train_idx]
    key = split_hash(u, item[train_idx], seed)
    order = np.lexsort((key, r, u))
    u_s, r_s = u[order], r[order]
    new_group = np.r_[True, (u_s[1:] != u_s[:-1]) | (r_s[1:] != r_s[:-1])]
    starts = np.flatnonzero(new_group)
    sizes = np.diff(np.r_[starts, len(u_s)])
    group_id = np.cumsum(new_group) - 1
    rank = np.arange(len(u_s)) - starts[group_id]
    frac = (rank + 0.5) / sizes[group_id]
    part_sorted = np.where(frac < history_frac, PART_H, np.where(frac < history_frac + attract_frac, PART_A, PART_V))
    part[train_idx[order]] = part_sorted.astype(np.int8)
    user_key = split_hash(np.arange(n_users), np.zeros(n_users, dtype=np.int64), seed + 1)
    ranker_users = (user_key / np.float64(2**64)) < ranker_user_frac
    counts = np.bincount(part, minlength=4)
    logger.info("split sizes H/A/V/test: %s; ranker users (G2) %d of %d", counts.tolist(), ranker_users.sum(), n_users)
    return Split(part=part, ranker_users=ranker_users, n_users=n_users, n_items=n_items)
