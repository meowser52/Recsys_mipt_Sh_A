"""Common interface of the i2i candidate sources and their registry.

A source is fitted on the history part ``H`` only and then provides

* ``neighbors(k)`` -- the top-``k`` most similar items of every item (the i2i list), and
* ``pair_scores(a, b)`` -- its similarity for arbitrary item pairs (a pair feature).
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple, Type, TypeVar

import numpy as np
import scipy.sparse as sp
import torch

from utils.gpu_ops import rowwise_dot, topk_dot

logger = logging.getLogger(__name__)

__all__ = ["SOURCE_REGISTRY", "EmbeddingSource", "HistoryData", "I2ISource", "build_source", "register_source"]

SOURCE_REGISTRY: Dict[str, Type["I2ISource"]] = {}
SourceT = TypeVar("SourceT", bound=Type["I2ISource"])


@dataclass(frozen=True)
class HistoryData:
    """Inputs of the sources: H matrices (users x items) and optional extras."""

    likes: sp.csr_matrix
    rated: sp.csr_matrix
    dislikes: sp.csr_matrix
    device: str
    valid_likes: Optional[sp.csr_matrix] = None  # V likes, only for early stopping
    valid_exclude: Optional[sp.csr_matrix] = None  # items to mask when validating (H + A ratings)
    content_emb: Optional[np.ndarray] = None  # L2-normalised text embeddings (content source)

    @property
    def n_users(self) -> int:
        return int(self.likes.shape[0])

    @property
    def n_items(self) -> int:
        return int(self.likes.shape[1])


def register_source(name: str) -> Callable[[SourceT], SourceT]:
    def decorator(cls: SourceT) -> SourceT:
        if name in SOURCE_REGISTRY:
            raise ValueError(f"source {name!r} is already registered")
        SOURCE_REGISTRY[name] = cls
        cls.registry_name = name
        return cls

    return decorator


def build_source(name: str, cfg: object) -> "I2ISource":
    if name not in SOURCE_REGISTRY:
        raise KeyError(f"unknown source {name!r}; known: {sorted(SOURCE_REGISTRY)}")
    return SOURCE_REGISTRY[name](cfg)


class I2ISource(ABC):
    registry_name: str = ""

    def __init__(self, cfg: object) -> None:
        self.cfg = cfg

    @abstractmethod
    def fit(self, data: HistoryData) -> "I2ISource":
        """Train on the history part."""

    @abstractmethod
    def neighbors(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        """``(idx, score)`` arrays of shape ``(n_items, k)``; the item itself is excluded."""

    @abstractmethod
    def pair_scores(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """Similarity of item pairs ``(a_i, b_i)``."""


class EmbeddingSource(I2ISource):
    """A source whose similarity is the cosine of item vectors ``self.item_vectors``."""

    item_vectors: torch.Tensor  # L2-normalised, on the GPU after ``fit``
    valid_items: Optional[torch.Tensor] = None  # items allowed as neighbours

    def neighbors(self, k: int) -> Tuple[np.ndarray, np.ndarray]:
        idx, val = topk_dot(self.item_vectors, self.item_vectors, k, valid_right=self.valid_items)
        if self.valid_items is not None:  # an item without H likes has no collaborative vector
            val[~self.valid_items.cpu().numpy()] = -np.inf
        return idx, val

    def pair_scores(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return rowwise_dot(self.item_vectors, self.item_vectors, a, b)
