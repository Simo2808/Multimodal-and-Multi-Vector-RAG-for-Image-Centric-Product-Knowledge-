"""Global z calibration: mean and standard deviation of each channel's product scores over a set
of background queries, per query kind: `text`, and `photo_text` (photo + text encoded jointly;
photo-only queries use it too, with the fixed text). For queries with a photo, the product the
photo belongs to is left out of the statistics (query-miste-testing, cell 13).

`calibration.json`:
    {"kinds": {"text": {"image": [mu, sigma], "title": [...], ...}}, "meta": {...}}

Source: baselne-sistemi-test-c, cell 15 (`systems`: `g = product_scores(S_bg, [t]);
g = g[np.isfinite(g)]; (product_scores(S, [t]) - g.mean()) / g.std()`).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .scoring import product_scores


def channel_stats(S_bg: np.ndarray, rec_prod: np.ndarray, rec_type: np.ndarray,
                  channels: Sequence[str], n_products: int,
                  exclude: np.ndarray | None = None) -> dict[str, tuple[float, float]]:
    """`{channel: (mean, std)}` of the finite background product scores (float32, as in the notebook).

    `exclude[i]`: product left out for background query i (the product of its photo).
    Source: baselne-sistemi-test-c, cell 15; query-miste-testing, cell 13 (`calib(Q, own)`).
    """
    stats = {}
    for t in channels:
        g = product_scores(S_bg, rec_prod, rec_type, [t], n_products)
        if exclude is not None:
            g[np.arange(len(g)), exclude] = -np.inf
        g = g[np.isfinite(g)]
        stats[t] = (float(g.mean()), float(g.std()))
    return stats


def channel_stats_blocks(Q: np.ndarray, emb, rec_prod: np.ndarray, rec_type: np.ndarray,
                         channels: Sequence[str], n_products: int, exclude: np.ndarray | None = None,
                         block_products: int = 20_000) -> dict[str, tuple[float, float]]:
    """Same statistics as `channel_stats(Q @ emb.T, ...)` without the full similarity matrix: the
    products are taken in blocks (a product is never split), and per channel the count, the sum and
    the sum of squares of the finite scores are accumulated in float64; then mean = sum / n and
    std = sqrt(sum of squares / n - mean²). Equal to `channel_stats` up to float rounding (about 1e-7: the notebooks sum in float32).
    """
    starts = np.searchsorted(rec_prod, np.arange(n_products + 1))
    acc = {t: [0, 0.0, 0.0] for t in channels}
    for p0 in range(0, n_products, block_products):
        p1 = min(p0 + block_products, n_products)
        r0, r1 = starts[p0], starts[p1]
        S = Q @ np.asarray(emb[r0:r1], dtype=np.float32).T
        for t in channels:
            g = product_scores(S, rec_prod[r0:r1] - p0, rec_type[r0:r1], [t], p1 - p0)
            if exclude is not None:
                rows = np.where((exclude >= p0) & (exclude < p1))[0]
                g[rows, exclude[rows] - p0] = -np.inf
            g = g[np.isfinite(g)].astype(np.float64)
            acc[t][0] += g.size; acc[t][1] += g.sum(); acc[t][2] += (g * g).sum()
    out = {}
    for t, (n, s1, s2) in acc.items():
        mu = s1 / n
        out[t] = (float(mu), float(np.sqrt(max(s2 / n - mu * mu, 0.0))))
    return out


def _stats(Q, emb, rec_prod, rec_type, channels, n_products, exclude=None, block_products=None):
    """`channel_stats` on the full matrix (as the notebooks) or, above `block_products`
    products, `channel_stats_blocks`."""
    if block_products and n_products > block_products:
        return channel_stats_blocks(Q, emb, rec_prod, rec_type, channels, n_products, exclude, block_products)
    return channel_stats(Q @ emb.T, rec_prod, rec_type, channels, n_products, exclude)


@dataclass
class Calibration:
    kinds: dict[str, dict[str, tuple[float, float]]] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    def stats(self, kind: str = "text") -> dict[str, tuple[float, float]]:
        if kind not in self.kinds:
            raise KeyError(f"no calibration for query kind '{kind}' (available: {sorted(self.kinds)})")
        return self.kinds[kind]

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        data = {"kinds": {k: {c: list(v) for c, v in s.items()} for k, s in self.kinds.items()},
                "meta": self.meta}
        path.write_text(json.dumps(data, indent=1), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls({k: {c: tuple(v) for c, v in s.items()} for k, s in data["kinds"].items()},
                   data.get("meta", {}))


def fit_text_calibration(encoder, emb: np.ndarray, rec_prod: np.ndarray, rec_type: np.ndarray,
                         n_products: int, channels: Sequence[str], queries: Sequence[str],
                         meta: dict | None = None, block_products: int | None = None) -> Calibration:
    """Encode the background text queries and compute the per-channel statistics.

    Source: baselne-sistemi-test-c, cells 13 and 19 (`BG = np.vstack([qemb_v2, qemb_gen]) @ emb.T`).
    """
    Q = encoder.encode_queries(list(queries))
    stats = _stats(Q, emb, rec_prod, rec_type, channels, n_products, None, block_products)
    return Calibration({"text": stats}, {**(meta or {}), "n_background_text": len(queries)})


def read_background(cfg, kind: str = "text") -> list[str]:
    """Background queries of `kind` from the files listed in the configuration, in order.

    Source: baselne-sistemi-test-c, cell 11 (`pd.read_csv(find("queries_v2.csv"))`, same for the
    generic queries) and cell 19 (`np.vstack([qemb_v2, qemb_gen])`).
    """
    import pandas as pd
    c = cfg.section("calibration")
    files = (c.get("background") or {}).get(kind)
    if not files:  # the generated set (background.py)
        from .background import background_dir
        files = [background_dir(cfg) / "text.csv"]
    col = c.get("query_column", "query")
    return [q for f in files for q in pd.read_csv(cfg.resolve(f))[col].tolist()]


def read_photo_background(cfg, catalog) -> tuple[list[Path], list[str], np.ndarray]:
    """Photo + text background: (photo paths, texts, index of the photo's product).

    Columns and photo folder from `calibration.photo_text` (thesis: `bgM_query.csv`, columns
    `ref_file`, `testo`, `ref_id`; generated set: `photo_text.csv`, columns `image`, `text`,
    `ref_id`, photos in the catalog images folder). Source: query-miste-testing, cell 9.
    """
    import pandas as pd
    c = cfg.section("calibration")
    files = (c.get("background") or {}).get("photo_text")
    if not files:  # the generated set (background.py): main photos of the catalog
        from .background import background_dir
        files = [background_dir(cfg) / "photo_text.csv"]
    pt = c.get("photo_text") or {}
    df = pd.concat([pd.read_csv(cfg.resolve(f), dtype={pt.get("ref_column", "ref_id"): str}) for f in files], ignore_index=True)
    photos_dir = cfg.resolve(pt.get("images_dir")) if pt.get("images_dir") else catalog.images_dir
    idx = {p: i for i, p in enumerate(catalog.ids)}
    photos = [photos_dir / f for f in df[pt.get("image_column", "image")]]
    return photos, df[pt.get("text_column", "text")].tolist(), df[pt.get("ref_column", "ref_id")].map(idx).values


def fit_photo_text_calibration(joint_encoder, emb, rec_prod, rec_type, n_products, channels,
                               photos, texts, own, meta: dict | None = None, block_products: int | None = None) -> dict:
    """Statistics of the `photo_text` kind: joint vectors of the background, own product left out.

    Source: query-miste-testing, cells 11 (`joint`) and 13 (`calib(QJ_BG, BG["r"].values)`).
    """
    Q = joint_encoder.encode(photos, texts)
    return _stats(Q, emb, rec_prod, rec_type, channels, n_products, np.asarray(own), block_products)
