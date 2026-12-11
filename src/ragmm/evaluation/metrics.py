"""Retrieval metrics for queries with one relevant product (the seed / source product).

Source: baselne-sistemi-test-c, cell 15 (`seed_ranks`, `metrics_from_ranks`). Step 8 adds the
other metrics of the thesis.
"""
from __future__ import annotations

import numpy as np


def seed_ranks(Sc: np.ndarray, sidx: np.ndarray) -> np.ndarray:
    """Rank (1 = first) of product `sidx[i]` in row i of `Sc`; ties broken by product index;
    `inf` if its score is not finite. Source: baselne-sistemi-test-c, cell 15."""
    ar = np.arange(Sc.shape[1])
    s = Sc[np.arange(len(Sc)), sidx][:, None]
    r = 1 + (Sc > s).sum(1) + ((Sc == s) & (ar[None, :] < sidx[:, None])).sum(1)
    return np.where(np.isfinite(s[:, 0]), r, np.inf).astype(float)


def metrics_from_ranks(r: np.ndarray) -> dict[str, np.ndarray]:
    """Per-query Recall@1, Recall@10, nDCG@5, MRR (cut at 100). Source: baselne-sistemi-test-c, cell 15."""
    rr = np.minimum(r, 1e9)
    return {"Recall@1": (r <= 1) * 1.0, "Recall@10": (r <= 10) * 1.0,
            "nDCG@5": np.where(r <= 5, 1.0 / np.log2(rr + 1), 0.0), "MRR": np.where(r <= 100, 1.0 / rr, 0.0)}
