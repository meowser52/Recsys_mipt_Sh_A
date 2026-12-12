"""Content source: cosine of e5 text embeddings ("title. body", see ``utils.text``)."""

from __future__ import annotations

import logging

import torch

from models.base import EmbeddingSource, HistoryData, register_source

logger = logging.getLogger(__name__)

__all__ = ["ContentSource"]


@register_source("content")
class ContentSource(EmbeddingSource):
    """Needs ``data.content_emb``; covers every item, including ones without H likes."""

    def fit(self, data: HistoryData) -> "ContentSource":
        if data.content_emb is None:
            raise ValueError("content source needs precomputed text embeddings")
        emb = torch.from_numpy(data.content_emb).to(data.device)
        self.item_vectors = torch.nn.functional.normalize(emb.float(), dim=1)
        self.valid_items = None
        logger.info("content source: %d items x %d dims", emb.shape[0], emb.shape[1])
        return self
