"""S3 retrieval: per-channel max cosine, global z calibration, normalized log-sum-exp over the
channels a product has.

    LSE_tau(x) = m + tau * log( mean_c exp((x_c - m) / tau) ),   m = max_c x_c

over the channels present (missing channels are NaN and ignored). With tau = 1 this is the
thesis S3; the max of the calibrated channels is S1; the raw max over all channels is S0.

Source: baselne-sistemi-test-c, cell 15 (`systems`), cell 23 (ranking with a stable argsort).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .calibration import Calibration
from .scoring import check_grouped, product_scores


def calibrated_channels(S: np.ndarray, stats: dict, rec_prod, rec_type, channels: Sequence[str],
                        n_products: int) -> np.ndarray:
    """(channels, queries, products) z-scores as float64, NaN where a product lacks the channel.

    Source: baselne-sistemi-test-c, cell 15.
    """
    CH = {}
    for t in channels:
        mu, sd = np.float32(stats[t][0]), np.float32(stats[t][1])
        CH[t] = (product_scores(S, rec_prod, rec_type, [t], n_products) - mu) / sd
    X = np.stack([CH[t] for t in channels]).astype(np.float64)
    return np.where(np.isfinite(X), X, np.nan)


def lse_fuse(X: np.ndarray, tau: float = 1.0) -> np.ndarray:
    """Normalized log-sum-exp over axis 0, ignoring NaN (missing channels).

    Source: exp-3-fusione, cell 16 (`fuse_lse`); with tau = 1 it gives exactly the expression of
    baselne-sistemi-test-c, cell 15 (division by 1.0 and multiplication by 1.0 are exact).
    """
    m = np.nanmax(X, axis=0)
    return m + tau * np.log(np.nanmean(np.exp((X - m) / tau), axis=0))


def max_fuse(X: np.ndarray) -> np.ndarray:
    """S1: max of the calibrated channels. Source: baselne-sistemi-test-c, cell 15."""
    return np.nanmax(X, axis=0)


def rank(scores: np.ndarray, k: int | None = None) -> np.ndarray:
    """Product indices by decreasing score; ties keep catalog order. Source: cell 23."""
    order = np.argsort(-scores, axis=1, kind="stable")
    return order if k is None else order[:, :k]


@dataclass
class Retriever:
    """S3 over an index: `scores(Q)` for query vectors of one kind, `search(Q, k)`."""
    emb: np.ndarray
    rec_prod: np.ndarray
    rec_type: np.ndarray
    n_products: int
    calibration: Calibration
    channels: Sequence[str] = ("image", "title", "desc")
    tau: float = 1.0
    fusion: str = "lse"

    def __post_init__(self):
        check_grouped(self.rec_prod)

    def scores(self, Q: np.ndarray, kind: str = "text") -> np.ndarray:
        X = calibrated_channels(Q @ self.emb.T, self.calibration.stats(kind), self.rec_prod,
                                self.rec_type, self.channels, self.n_products)
        return lse_fuse(X, self.tau) if self.fusion == "lse" else max_fuse(X)

    def search(self, Q: np.ndarray, k: int = 10, kind: str = "text"):
        """(indices, scores) of the top-k products per query."""
        sc = self.scores(Q, kind)
        idx = rank(sc, k)
        return idx, np.take_along_axis(sc, idx, axis=1)

    @classmethod
    def from_config(cls, cfg, emb, rec_prod, rec_type, n_products, calibration) -> "Retriever":
        from .selection import selected_channels
        f = cfg.section("fusion")
        return cls(emb, rec_prod, rec_type, n_products, calibration, tuple(selected_channels(cfg)),
                   float(f.get("tau", 1.0)), f.get("method", "lse"))


def raw_max_scores(S: np.ndarray, rec_prod, rec_type, channels: Sequence[str], n_products: int) -> np.ndarray:
    """S0: raw max cosine over all records of `channels` (baseline). Source: cell 15."""
    return product_scores(S, rec_prod, rec_type, channels, n_products)
