"""Article texts: cleaning, Russian stemming, TF-IDF and the e5 sentence encoder."""

from __future__ import annotations

import logging
import re
from typing import Dict, List, Sequence

import numpy as np
import scipy.sparse as sp
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

logger = logging.getLogger(__name__)

__all__ = ["StemAnalyzer", "clean_text", "encode_texts", "tfidf_matrix"]

_URL_RE = re.compile(r"https?://\S+|www\.\S+|\b[\w.-]+\.(?:ru|com|net|org|se|рф|info|su|me|io)\b", re.IGNORECASE)
_PHOTO_RE = re.compile(r"/?\s*Фото:\s*\S+", re.IGNORECASE)
_SPACE_RE = re.compile(r"\s+")
_TOKEN_RE = re.compile(r"[а-яёa-z]+")


def clean_text(text: str, max_chars: int) -> str:
    """Drop URLs, domains and photo credits, squeeze whitespace, cut to ``max_chars``."""
    text = _PHOTO_RE.sub(" ", text)
    text = _URL_RE.sub(" ", text)
    return _SPACE_RE.sub(" ", text).strip()[:max_chars]


class StemAnalyzer:
    """Callable analyzer for :class:`TfidfVectorizer`: lowercase words -> Snowball stems.

    Stems are cached per surface form, so every distinct word is stemmed once.
    """

    def __init__(self, min_len: int = 3) -> None:
        import Stemmer  # PyStemmer, C implementation of the Snowball stemmers

        self._stemmer = Stemmer.Stemmer("russian")
        self._cache: Dict[str, str] = {}
        self.min_len = min_len

    def __call__(self, text: str) -> List[str]:
        words = [w for w in _TOKEN_RE.findall(text.lower()) if len(w) >= self.min_len]
        unknown = [w for w in set(words) if w not in self._cache]
        if unknown:
            self._cache.update(zip(unknown, self._stemmer.stemWords(unknown), strict=True))
        return [self._cache[w] for w in words]


def tfidf_matrix(docs: Sequence[str], min_df: int, max_df: float, max_features: int | None = None) -> sp.csr_matrix:
    """L2-normalised TF-IDF (sublinear tf) over stems; rows are float32 CSR."""
    vectorizer = TfidfVectorizer(
        analyzer=StemAnalyzer(),
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=True,
        dtype=np.float32,
    )
    mat = vectorizer.fit_transform(docs).tocsr()
    mat.sort_indices()
    logger.info("TF-IDF: %d docs x %d stems, %.1f nnz/doc", mat.shape[0], mat.shape[1], mat.nnz / max(mat.shape[0], 1))
    return mat


@torch.no_grad()
def encode_texts(
    texts: Sequence[str],
    model_dir: str,
    max_length: int,
    batch_size: int,
    device: str,
    prefix: str = "query: ",
) -> np.ndarray:
    """Mean-pooled, L2-normalised e5 embeddings (float32). Batches are formed by length."""
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModel.from_pretrained(model_dir, torch_dtype=torch.float16).to(device).eval()
    order = np.argsort([len(t) for t in texts])[::-1]
    out = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    for start in range(0, len(texts), batch_size):
        idx = order[start : start + batch_size]
        batch = tokenizer(
            [prefix + texts[i] for i in idx], max_length=max_length, truncation=True, padding=True, return_tensors="pt"
        ).to(device)
        hidden = model(**batch).last_hidden_state
        mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
        pooled = (hidden * mask).sum(1).float() / mask.sum(1).float().clamp_min(1.0)
        out[idx] = torch.nn.functional.normalize(pooled, dim=1).cpu().numpy()
        if (start // batch_size) % 100 == 0:
            logger.info("encoded %d / %d", start + len(idx), len(texts))
    return out
