"""Tiny synthetic data shared by the tests (everything runs on the CPU)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture()
def rng() -> np.random.Generator:
    return np.random.default_rng(0)


@pytest.fixture()
def interactions(rng: np.random.Generator) -> pd.DataFrame:
    """60 users x 40 items, ~35% density, 0/1 ratings, plus a test part."""
    n_users, n_items = 60, 40
    rows = []
    for u in range(n_users):
        items = rng.choice(n_items, size=rng.integers(8, 20), replace=False)
        n_test = max(2, len(items) // 5)
        for j, i in enumerate(items):
            rows.append((u, int(i), int(rng.random() < 0.35), j < n_test, j))
    df = pd.DataFrame(rows, columns=["user", "item", "rating", "is_test", "pos"])
    df["user"] = df["user"].astype(np.int32)
    df["item"] = df["item"].astype(np.int32)
    df["rating"] = df["rating"].astype(np.int8)
    return df


def random_csr(rng: np.random.Generator, n_rows: int, n_cols: int, density: float) -> sp.csr_matrix:
    mat = sp.random(n_rows, n_cols, density=density, format="csr", random_state=int(rng.integers(1 << 30)))
    mat.data[:] = 1.0
    mat.sort_indices()
    return mat.astype(np.float32)
