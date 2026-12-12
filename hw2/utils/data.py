"""Zen dataset: parse the raw files into compact interaction and item tables.

Raw layout (``zen_dataset.tar.gz``):

* ``user_ratings.gz`` -- CSV ``,userId,trainRatings,testRatings``; the two rating columns
  are Python dict literals ``{'<itemId>': 0|1, ...}``;
* ``item_meta.gz`` -- CSV ``,itemId,title,content`` (Russian articles);
* ``item_counts.csv`` -- an auxiliary popularity file, not used (it mixes train and test).

The processed tables are

* ``items.parquet``: ``item`` (dense index), ``item_id`` (raw int64 id), ``title``, ``content``;
* ``interactions.parquet``: ``user``, ``item`` (dense indices), ``rating`` (0/1), ``is_test``
  and ``pos`` -- the position of the rating inside its user's dict (used only to check
  whether the dict order carries time information).
"""

from __future__ import annotations

import hashlib
import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

__all__ = [
    "DATA_URL",
    "ZenData",
    "file_sha256",
    "load_processed",
    "parse_rating_dicts",
    "prepare_dataset",
]

DATA_URL = "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0"
_DICT_TRANS = str.maketrans({"{": None, "}": None, "'": None, " ": None, ":": ","})


@dataclass(frozen=True)
class ZenData:
    """Processed dataset: item table, interaction table and the raw user ids."""

    items: pd.DataFrame
    interactions: pd.DataFrame
    user_ids: np.ndarray

    @property
    def n_users(self) -> int:
        return int(len(self.user_ids))

    @property
    def n_items(self) -> int:
        return int(len(self.items))


def file_sha256(path: Path, chunk: int = 1 << 22) -> str:
    """SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_rating_dicts(texts: Iterable[str]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse dict literals ``{'<id>': r, ...}`` into flat arrays.

    Returns ``(lengths, item_ids, ratings)``: the number of entries per dict and the
    concatenated int64 ids and int8 ratings in dict order.
    """
    lengths: List[int] = []
    chunks: List[np.ndarray] = []
    for text in texts:
        flat = text.translate(_DICT_TRANS) if isinstance(text, str) else ""
        if not flat:
            lengths.append(0)
            continue
        values = np.array(flat.split(","), dtype=np.int64)
        lengths.append(len(values) // 2)
        chunks.append(values)
    flat_all = np.concatenate(chunks) if chunks else np.empty(0, dtype=np.int64)
    return np.asarray(lengths, dtype=np.int64), flat_all[0::2], flat_all[1::2].astype(np.int8)


def _read_items(raw_dir: Path) -> pd.DataFrame:
    meta = pd.read_csv(raw_dir / "item_meta.gz", compression="gzip", usecols=["itemId", "title", "content"])
    meta = meta.rename(columns={"itemId": "item_id"})
    if meta["item_id"].duplicated().any():
        raise ValueError("duplicate item ids in item_meta")
    meta["title"] = meta["title"].fillna("").astype(str)
    meta["content"] = meta["content"].fillna("").astype(str)
    meta.insert(0, "item", np.arange(len(meta), dtype=np.int32))
    return meta


def _read_interactions(raw_dir: Path, item_index: pd.Series) -> Tuple[pd.DataFrame, np.ndarray]:
    ratings = pd.read_csv(
        raw_dir / "user_ratings.gz", compression="gzip", usecols=["userId", "trainRatings", "testRatings"]
    )
    user_ids = ratings["userId"].to_numpy(dtype=np.int64)
    if len(np.unique(user_ids)) != len(user_ids):
        raise ValueError("duplicate user ids in user_ratings")
    parts = []
    for column, is_test in (("trainRatings", False), ("testRatings", True)):
        lengths, raw_items, values = parse_rating_dicts(ratings[column].to_numpy())
        users = np.repeat(np.arange(len(user_ids), dtype=np.int32), lengths)
        starts = np.repeat(np.cumsum(lengths) - lengths, lengths)
        items = item_index.reindex(raw_items).to_numpy()
        if np.isnan(items).any():
            raise ValueError(f"{column}: {int(np.isnan(items).sum())} ratings on items without metadata")
        parts.append(
            pd.DataFrame(
                {
                    "user": users,
                    "item": items.astype(np.int32),
                    "rating": values,
                    "is_test": np.full(len(users), is_test),
                    "pos": (np.arange(len(users)) - starts).astype(np.int32),
                }
            )
        )
        logger.info("%s: %d ratings, values %s", column, len(users), np.unique(values).tolist())
    return pd.concat(parts, ignore_index=True), user_ids


def prepare_dataset(raw_dir: Path, out_dir: Path) -> ZenData:
    """Parse the raw files once and store parquet tables in ``out_dir``."""
    start = time.time()
    raw_dir, out_dir = Path(raw_dir), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items = _read_items(raw_dir)
    item_index = pd.Series(items["item"].to_numpy(), index=items["item_id"].to_numpy())
    interactions, user_ids = _read_interactions(raw_dir, item_index)
    dup = interactions.duplicated(["user", "item"]).sum()
    if dup:
        raise ValueError(f"{dup} (user, item) pairs occur twice")
    items.to_parquet(out_dir / "items.parquet", index=False)
    interactions.to_parquet(out_dir / "interactions.parquet", index=False)
    np.save(out_dir / "user_ids.npy", user_ids)
    logger.info(
        "prepared %d users, %d items, %d ratings in %.0fs",
        len(user_ids),
        len(items),
        len(interactions),
        time.time() - start,
    )
    return ZenData(items=items, interactions=interactions, user_ids=user_ids)


def load_processed(processed_dir: Path, with_text: bool = True) -> ZenData:
    """Load the parquet tables written by :func:`prepare_dataset`."""
    processed_dir = Path(processed_dir)
    columns = None if with_text else ["item", "item_id"]
    items = pd.read_parquet(processed_dir / "items.parquet", columns=columns)
    interactions = pd.read_parquet(processed_dir / "interactions.parquet")
    user_ids = np.load(processed_dir / "user_ids.npy")
    return ZenData(items=items, interactions=interactions, user_ids=user_ids)
