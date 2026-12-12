"""i2i candidate sources, pair features, relevance / attractiveness models and the ranker.

Importing the package registers every candidate source in ``SOURCE_REGISTRY``.
"""

from models.base import SOURCE_REGISTRY, HistoryData, I2ISource, build_source, register_source
from models.colike import ColikeSource
from models.content import ContentSource
from models.ials import IALSSource
from models.lightgcn import LightGCNSource

__all__ = [
    "SOURCE_REGISTRY",
    "ColikeSource",
    "ContentSource",
    "HistoryData",
    "I2ISource",
    "IALSSource",
    "LightGCNSource",
    "build_source",
    "register_source",
]
