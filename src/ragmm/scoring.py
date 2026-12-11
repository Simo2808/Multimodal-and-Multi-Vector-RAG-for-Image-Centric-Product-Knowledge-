"""Per-channel product scores: for each query and product, the max cosine over the product's
records of the given channels (-inf if the product has none).

Source: baselne-sistemi-test-c, cell 15 (`product_scores`; same code in generation-0 cell 11 and
the other v3 notebooks).
"""
from __future__ import annotations

from typing import Sequence

import numpy as np


def product_scores(M: np.ndarray, rec_prod: np.ndarray, rec_type: np.ndarray,
                   channels: Sequence[str], n_products: int) -> np.ndarray:
    """(queries, products) max of `M` (queries, records) over the records of `channels`.

    Records must be grouped by product (`rec_prod` non-decreasing), as built by `records.py`.
    Source: baselne-sistemi-test-c, cell 15.
    """
    idx_ = np.where(np.isin(rec_type, list(channels)))[0]
    prods = rec_prod[idx_]
    starts = np.r_[0, np.where(np.diff(prods))[0] + 1]
    out = np.full((M.shape[0], n_products), -np.inf, dtype=np.float32)
    out[:, prods[starts]] = np.maximum.reduceat(M[:, idx_], starts, axis=1)
    return out


def check_grouped(rec_prod: np.ndarray) -> None:
    """Source: baselne-sistemi-test-c, cell 15 (`assert (np.diff(rec_prod) >= 0).all()`)."""
    assert (np.diff(rec_prod) >= 0).all(), "records must be grouped by product"
