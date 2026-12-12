"""Precompute the text representations (TF-IDF, e5) into the cache directory.

Usage (from ``hw2/``)::

    python -m scripts.compute_text --encoder <hf id or local path> [--device cuda]
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from models.text_signals import load_or_compute_text_signals
from utils.config import PipelineConfig
from utils.data import load_processed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--encoder", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    cfg = PipelineConfig()
    data = load_processed(Path(cfg.paths.processed_dir))
    signals = load_or_compute_text_signals(
        data.items, cfg.content, args.encoder or cfg.paths.encoder_dir, Path(cfg.paths.cache_dir), args.device
    )
    logging.getLogger(__name__).info(
        "text signals: tfidf %s, title tfidf %s, e5 %s, title e5 %s",
        signals.tfidf_full.shape,
        signals.tfidf_title.shape,
        signals.e5_full.shape,
        signals.e5_title.shape,
    )


if __name__ == "__main__":
    main()
