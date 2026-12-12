"""IVF per channel: candidate preselection for S3 on large catalogs.

For every fusion channel, k-means splits the channel's vectors into `nlist` clusters. A query
probes, per channel, the `nprobe` clusters whose (normalized) centroids are closest to it; the
candidates are the products with at least one vector in a probed cluster; S3 is then computed
exactly on the candidates (all their channels). With a global calibration the S3 score of a
product does not depend on the other products, so a candidate gets the same score as in the
exhaustive search.

Cost per query, in dot products (as in the notebook): `channels × nlist` (centroids) + the
vectors of the candidates on the fusion channels (the scanned vectors plus the missing channels
of the candidates, which are fetched to complete S3).

Large catalogs: k-means is trained on a sample of at most `train_per_cluster × nlist` vectors per
channel (and at most `max_train`), then every vector is assigned to its nearest centroid; when
the channel has fewer vectors than the limit, all are used and the clusters are those of the
notebook.

Source: selective-search-0 (07_efficiency), cell 10 (`unit`) and cell 20 (`run_ivf`): k-means per
channel with `KMeans(n_clusters=nlist, n_init=10, random_state=SEED)`, normalized centroids,
clusters ordered by `argsort(-(QE @ C.T))`, candidates, cost `3 * nlist + scanned + completion`.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np


def unit(X):
    """Source: selective-search-0, cell 10."""
    return X / np.linalg.norm(X, axis=-1, keepdims=True)


def auto_params(n_products: int, nlist=None, nprobe=None) -> tuple[int, int]:
    """Defaults for a catalog: nlist = 4·√(products), nprobe = nlist / 16 (the ratio of the best
    configuration at about 20% of the cost in selective-search-0: nlist 64, nprobe 4)."""
    nl = int(nlist) if nlist else max(1, int(round(4 * math.sqrt(n_products))))
    npb = int(nprobe) if nprobe else max(1, nl // 16)
    return nl, min(npb, nl)


@dataclass
class IVFIndex:
    """Per channel: unit centroids `(nlist, dim)` and the cluster of each vector of the channel
    (aligned with `np.where(rec_type == channel)[0]`)."""
    channels: tuple
    nlist: int
    centroids: dict
    labels: dict
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        self._members = None

    def members(self, rec_prod, rec_type) -> dict:
        """channel -> list over clusters of the (sorted, unique) products with a vector in it."""
        if self._members is None:
            self._members = {}
            for t in self.channels:
                prods = rec_prod[np.where(rec_type == t)[0]]
                lab = self.labels[t]
                order = np.argsort(lab, kind="stable")
                bounds = np.searchsorted(lab[order], np.arange(self.nlist + 1))
                self._members[t] = [np.unique(prods[order[bounds[c]:bounds[c + 1]]]) for c in range(self.nlist)]
        return self._members

    def probe_order(self, Q: np.ndarray) -> dict:
        """channel -> (queries, nlist) clusters from the closest to the farthest. Source: cell 20."""
        return {t: np.argsort(-(Q @ self.centroids[t].T), axis=1) for t in self.channels}

    def candidates(self, Q: np.ndarray, nprobe: int, rec_prod, rec_type) -> list[np.ndarray]:
        """Sorted product indices to score, one array per query."""
        order, mem = self.probe_order(Q), self.members(rec_prod, rec_type)
        out = []
        for i in range(len(Q)):
            parts = [mem[t][c] for t in self.channels for c in order[t][i, :nprobe]]
            out.append(np.unique(np.concatenate(parts)) if parts else np.zeros(0, dtype=np.int64))
        return out

    def cost(self, candidates: Sequence[np.ndarray], rec_prod, rec_type, n_products: int) -> np.ndarray:
        """Dot products per query: centroids + every fusion-channel vector of the candidates.

        Equal to the notebook's `3 * nlist + scanned.sum(1) + (need & ~scanned).sum(1)`: the scanned
        vectors are vectors of the candidates, and the completion adds the others."""
        nvec = np.bincount(rec_prod[np.isin(rec_type, list(self.channels))], minlength=n_products)
        return np.array([len(self.channels) * self.nlist + int(nvec[c].sum()) for c in candidates])

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"centroids__{t}": self.centroids[t] for t in self.channels}
        arrays |= {f"labels__{t}": self.labels[t] for t in self.channels}
        np.savez(path, meta=json.dumps({"channels": list(self.channels), "nlist": self.nlist, **self.meta}), **arrays)
        return path

    @classmethod
    def load(cls, path: str | Path) -> "IVFIndex":
        z = np.load(path, allow_pickle=False)
        meta = json.loads(str(z["meta"]))
        ch = tuple(meta.pop("channels"))
        nlist = int(meta.pop("nlist"))
        return cls(ch, nlist, {t: z[f"centroids__{t}"] for t in ch}, {t: z[f"labels__{t}"] for t in ch}, meta)


def train_ivf(emb, rec_type, channels: Sequence[str], nlist: int, seed: int = 20261111, n_init: int = 10,
              train_per_cluster: int | None = 256, max_train: int | None = 200_000, block: int = 65_536) -> IVFIndex:
    """k-means per channel. All the channel's vectors are used when they are at most
    `min(train_per_cluster * nlist, max_train)`: then labels and centroids are those of the
    notebook (`KMeans(...).fit(emb[VEC[t]])`, `labels_`, `unit(cluster_centers_)`); otherwise the
    k-means is fit on a random sample and every vector gets its nearest centroid (`predict`, by blocks).

    Source: selective-search-0, cell 20 (`run_ivf`, first loop).
    """
    from sklearn.cluster import KMeans
    centroids, labels, sampled = {}, {}, {}
    for t in channels:
        idx = np.where(rec_type == t)[0]
        limit = min(x for x in (train_per_cluster * nlist if train_per_cluster else None, max_train, len(idx)) if x is not None)
        km = KMeans(n_clusters=nlist, n_init=n_init, random_state=seed)
        if limit >= len(idx):
            km.fit(emb[idx])
            labels[t] = km.labels_.astype(np.int32)
            sampled[t] = len(idx)
        else:
            rng = np.random.default_rng(seed)
            km.fit(np.asarray(emb[np.sort(rng.choice(idx, limit, replace=False))], dtype=np.float32))
            labels[t] = np.concatenate([km.predict(np.asarray(emb[idx[i:i + block]], dtype=np.float32))
                                        for i in range(0, len(idx), block)]).astype(np.int32)
            sampled[t] = int(limit)
        centroids[t] = unit(km.cluster_centers_).astype(np.float32)
    return IVFIndex(tuple(channels), int(nlist), centroids, labels,
                    {"seed": seed, "n_init": n_init, "train_vectors": sampled})
