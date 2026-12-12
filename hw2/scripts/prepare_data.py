"""Parse the raw Zen files into parquet tables and print a few sanity statistics.

Usage (from ``hw2/``)::

    python -m scripts.prepare_data --raw data/raw/zen_dataset --out data/processed
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np

from utils.data import prepare_dataset
from utils.eda import order_dispersion

logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", force=True)
    data = prepare_dataset(args.raw, args.out)
    inter = data.interactions
    for is_test in (False, True):
        part = inter[inter["is_test"] == is_test]
        ratio = order_dispersion(part["pos"].to_numpy(), part["user"].to_numpy(), part["item"].to_numpy(), data.n_items)
        like_by_pos = part.groupby(np.minimum(part["pos"].to_numpy() // 50, 10))["rating"].mean().round(4)
        logger.info(
            "is_test=%s order dispersion ratio %.2f; like rate by dict position/50: %s",
            is_test,
            ratio,
            like_by_pos.to_dict(),
        )


if __name__ == "__main__":
    main()
