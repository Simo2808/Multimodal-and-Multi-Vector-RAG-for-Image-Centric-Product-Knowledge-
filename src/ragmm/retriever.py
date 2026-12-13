"""S3 retrieval: per-channel max cosine, global z calibration, normalized log-sum-exp over the
channels a product has.

    LSE_tau(x) = m + tau * log( mean_c exp((x_c - m) / tau) ),   m = max_c x_c

over the channels present (missing channels are NaN and ignored). With tau = 1 this is the
thesis S3; the max of the calibrated channels is S1; the raw max over all channels is S0.

Source: baselne-sistemi-test-c, cell 15 (`systems`), cell 23 (ranking with a stable argsort).

Large catalogs (step 10): `search` can score the products by blocks (exhaustive, same ranking) or
only the candidates of an IVF per channel (`ivf.py`, `retrieval.preselect`); the score of a
product is the same in all three ways because the calibration is global.
"""
from __future__ import annotations

from dataclasses import dataclass, field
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
    preselect: dict = field(default_factory=dict)   # retrieval.preselect: kind none | ivf | auto, nprobe, ...
    ivf: object = None                              # IVFIndex, needed when the IVF is used
    block_products: int | None = None               # exhaustive search by blocks above this many products

    def __post_init__(self):
        check_grouped(self.rec_prod)
        self._starts = np.searchsorted(self.rec_prod, np.arange(self.n_products + 1))

    def scores(self, Q: np.ndarray, kind: str = "text") -> np.ndarray:
        X = calibrated_channels(Q @ self.emb.T, self.calibration.stats(kind), self.rec_prod,
                                self.rec_type, self.channels, self.n_products)
        return lse_fuse(X, self.tau) if self.fusion == "lse" else max_fuse(X)

    def search(self, Q: np.ndarray, k: int = 10, kind: str = "text"):
        """(indices, scores) of the top-k products per query (IVF: -1 / -inf when fewer candidates)."""
        if self.uses_ivf():
            return self.search_candidates(Q, k, kind)
        if self.block_products and self.n_products > self.block_products:
            return self.search_blocks(Q, k, kind)
        sc = self.scores(Q, kind)
        idx = rank(sc, k)
        return idx, np.take_along_axis(sc, idx, axis=1)

    def uses_ivf(self) -> bool:
        """`ivf`, or `auto` with at least `auto_min_products` products."""
        kind = (self.preselect or {}).get("kind", "none")
        return kind == "ivf" or (kind == "auto" and self.n_products >= int(self.preselect.get("auto_min_products", 50_000)))

    def subset_scores(self, Q: np.ndarray, prods: np.ndarray, kind: str = "text") -> np.ndarray:
        """S3 (or S1) of the products `prods` (sorted) only, computed from their records."""
        prods = np.asarray(prods, dtype=np.int64)
        lo, hi = self._starts[prods], self._starts[prods + 1]
        cnt = hi - lo
        recs = np.repeat(lo - np.r_[0, np.cumsum(cnt)[:-1]], cnt) + np.arange(cnt.sum())
        local = np.repeat(np.arange(len(prods)), cnt)
        X = calibrated_channels(Q @ np.asarray(self.emb[recs], dtype=np.float32).T, self.calibration.stats(kind), local,
                                self.rec_type[recs], self.channels, len(prods))
        return lse_fuse(X, self.tau) if self.fusion == "lse" else max_fuse(X)

    def search_blocks(self, Q: np.ndarray, k: int = 10, kind: str = "text", block: int | None = None):
        """Exhaustive search by blocks of products, keeping the best k: the same ranking as `rank`
        (ties by catalog order, because earlier blocks hold lower product indices)."""
        block = block or self.block_products
        best_i = np.zeros((len(Q), 0), dtype=np.int64)
        best_s = np.zeros((len(Q), 0))
        for p0 in range(0, self.n_products, block):
            prods = np.arange(p0, min(p0 + block, self.n_products))
            sc = self.subset_scores(Q, prods, kind)
            all_i = np.concatenate([best_i, np.broadcast_to(prods, sc.shape)], axis=1)
            all_s = np.concatenate([best_s, sc], axis=1)
            o = np.argsort(-all_s, axis=1, kind="stable")[:, :k]
            best_i, best_s = np.take_along_axis(all_i, o, 1), np.take_along_axis(all_s, o, 1)
        return best_i, best_s

    def seed_ranks(self, Q: np.ndarray, gold: np.ndarray, kind: str = "text", block: int | None = None) -> np.ndarray:
        """Rank of each query's gold product (`evaluation.metrics.seed_ranks` rule; -1 or a non-finite
        score: inf), by blocks above `block_products` products (two passes, no full matrix)."""
        from .evaluation.metrics import seed_ranks
        gold = np.asarray(gold)
        block = block or self.block_products
        if not (block and self.n_products > block):
            out = np.full(len(Q), np.inf)
            ok = gold >= 0
            if ok.any():
                out[ok] = seed_ranks(self.scores(Q[ok], kind), gold[ok])
            return out
        blocks = [np.arange(p0, min(p0 + block, self.n_products)) for p0 in range(0, self.n_products, block)]
        g = np.full(len(Q), -np.inf)
        for prods in blocks:                                    # pass 1: gold scores, computed as in pass 2
            rows = np.where((gold >= prods[0]) & (gold <= prods[-1]))[0]
            if len(rows):
                g[rows] = self.subset_scores(Q, prods, kind)[rows, gold[rows] - prods[0]]
        cnt = np.zeros(len(Q))
        for prods in blocks:                                    # pass 2: products above the gold one
            sc = self.subset_scores(Q, prods, kind)
            cnt += (sc > g[:, None]).sum(1) + ((sc == g[:, None]) & (prods[None, :] < gold[:, None])).sum(1)
        return np.where(np.isfinite(g), 1 + cnt, np.inf)

    def search_candidates(self, Q: np.ndarray, k: int = 10, kind: str = "text", candidates=None, nprobe: int | None = None):
        """S3 on the IVF candidates of each query (or on the given `candidates`), top k."""
        if candidates is None:
            from .ivf import auto_params
            assert self.ivf is not None, "retrieval.preselect uses the IVF but no IVF index was given"
            npb = nprobe or auto_params(self.n_products, self.ivf.nlist, self.preselect.get("nprobe"))[1]
            candidates = self.ivf.candidates(Q, npb, self.rec_prod, self.rec_type)
        idx = np.full((len(Q), k), -1, dtype=np.int64)
        sc = np.full((len(Q), k), -np.inf)
        for i, c in enumerate(candidates):
            if len(c) == 0:
                continue
            s = self.subset_scores(Q[i:i + 1], c, kind)[0]
            o = np.argsort(-s, kind="stable")[:k]
            idx[i, :len(o)], sc[i, :len(o)] = c[o], s[o]
        return idx, sc

    @classmethod
    def from_config(cls, cfg, emb, rec_prod, rec_type, n_products, calibration, ivf=None) -> "Retriever":
        from .selection import selected_channels
        f = cfg.section("fusion")
        r = cfg.section("retrieval")
        return cls(emb, rec_prod, rec_type, n_products, calibration, tuple(selected_channels(cfg)),
                   float(f.get("tau", 1.0)), f.get("method", "lse"), dict(r.get("preselect") or {}), ivf,
                   r.get("block_products"))


def raw_max_scores(S: np.ndarray, rec_prod, rec_type, channels: Sequence[str], n_products: int) -> np.ndarray:
    """S0: raw max cosine over all records of `channels` (baseline). Source: cell 15."""
    return product_scores(S, rec_prod, rec_type, channels, n_products)
