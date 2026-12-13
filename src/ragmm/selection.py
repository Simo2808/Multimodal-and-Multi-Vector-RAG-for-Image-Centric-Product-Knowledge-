"""Automatic channel selection.

1. Candidates: the channels of the record specification that cover at least `coverage_min` of the
   products (share of products with at least one record of the channel).
2. Queries: the generated text background (step 6); the source product of each query is its
   pseudo-gold.
3. Score: S3 (global z calibration per channel, normalized LSE over the channels present), the
   scoring the system uses. The per-channel statistics come from the same queries (no labels used)
   and do not depend on the channel set, so they are computed once.
4. Backward elimination with a non-inferiority rule: at each round, for each channel of the current
   set, ΔMRR = MRR(set without the channel) − MRR(set), in points, with a paired bootstrap over the
   queries (the same resamples for every variant). A channel can be removed if the lower bound of
   the 95% interval is ≥ −margin (removing it costs at most `margin` points, even in the worst
   case); among those, the one with the best ΔMRR is removed. Stop when no channel can be removed
   or one is left.

Sources: ablation-tipi (cells 16, 18: one channel removed at a time, the same bootstrap resamples
for all variants, 2.5/97.5 percentiles), test-analisi-di-non-inferiorita (cell 5: non-inferiority
margins on paired bootstrap differences), baselne-sistemi-test-c cell 15 (S3, seed ranks).

Large catalogs (step 11): above `block_products` products the query × product matrices are never
built. One pass over blocks of products keeps the calibrated channel scores of each query's gold
product; then each round of the elimination is one more pass, where every variant of the round is
fused and the products scoring above the gold one are counted (ties by catalog order, as
`seed_ranks`). The ranks are the same as with the full matrices.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .evaluation.metrics import metrics_from_ranks, seed_ranks
from .retriever import calibrated_channels, lse_fuse, max_fuse

DEFAULTS = {"coverage_min": 0.5, "margin": 1.0, "bootstrap": 10000, "seed": 0, "level": 0.95, "metric": "MRR"}


def coverage(rec_prod: np.ndarray, rec_type: np.ndarray, n_products: int, channels: Sequence[str]) -> dict[str, float]:
    """Share of products with at least one record of each channel."""
    return {c: len(np.unique(rec_prod[rec_type == c])) / n_products for c in channels}


def per_query_metric(scores: np.ndarray, gold: np.ndarray, metric: str = "MRR") -> np.ndarray:
    """Per-query value of `metric` for the gold product of each query."""
    return metrics_from_ranks(seed_ranks(scores, gold))[metric]


def backward_elimination(Z: dict[str, np.ndarray], gold: np.ndarray, channels: Sequence[str],
                         margin: float = 1.0, B: int = 10000, seed: int = 0, level: float = 0.95,
                         metric: str = "MRR", tau: float = 1.0, values=None):
    """Backward elimination on calibrated channel scores `Z[c]` (queries, products), NaN if missing.

    `values`: optional function from a list of channel sets to their per-query metric arrays (the
    block-wise computation); by default they come from `Z`.
    Returns (selected channels, rows of the report: one per round and candidate channel).
    """
    n = len(gold)
    idx = np.random.default_rng(seed).integers(0, n, size=(B, n))   # same resamples for every variant
    q_lo, q_hi = 100 * (1 - level) / 2, 100 * (1 + level) / 2
    value = lambda cs: per_query_metric(lse_fuse(np.stack([Z[c] for c in cs]), tau), gold, metric)
    values = values or (lambda sets: [value(cs) for cs in sets])
    current, rows, rnd = list(channels), [], 0
    while len(current) > 1:
        rnd += 1
        vals = values([current] + [[x for x in current if x != c] for c in current])
        base = vals[0]
        cands = []
        for c, v in zip(current, vals[1:]):
            d = 100 * (v - base)
            lo, hi = np.percentile(d[idx].mean(axis=1), [q_lo, q_hi])
            cands.append({"round": rnd, "set": "+".join(current), "set_value": 100 * base.mean(), "channel": c,
                          "delta": d.mean(), "ci_lo": lo, "ci_hi": hi, "removable": bool(lo >= -margin), "removed": False})
        ok = [r for r in cands if r["removable"]]
        if ok:
            best = max(ok, key=lambda r: r["delta"])        # ties: first channel in order
            best["removed"] = True
            current.remove(best["channel"])
        rows += cands
        if not ok:
            break
    return current, rows


def channel_blocks(Q, emb, rec_prod, rec_type, stats: dict, channels: Sequence[str], n_products: int, block: int):
    """(first product, calibrated channel scores (channels, queries, block products)) per block."""
    starts = np.searchsorted(rec_prod, np.arange(n_products + 1))
    for p0 in range(0, n_products, block):
        p1 = min(p0 + block, n_products)
        r0, r1 = starts[p0], starts[p1]
        S = Q @ np.asarray(emb[r0:r1], dtype=np.float32).T
        yield p0, calibrated_channels(S, stats, rec_prod[r0:r1] - p0, rec_type[r0:r1], channels, p1 - p0)


def ranks_by_blocks(blocks, gold: np.ndarray, sets, channels: Sequence[str], tau: float = 1.0, fusion: str = "lse"):
    """Rank of each query's gold product for every channel set, without full matrices.

    `blocks`: a function returning a fresh `channel_blocks` iterator (two passes are made).
    Ranks as `seed_ranks`: 1 + higher scores + equal scores of lower product index; inf if the gold
    score is not finite."""
    fuse = (lambda X: lse_fuse(X, tau)) if fusion == "lse" else max_fuse
    ch = list(channels)
    pos = [[ch.index(c) for c in cs] for cs in sets]
    n = len(gold)
    G = np.full((len(ch), n), np.nan)
    for p0, X in blocks():                                    # pass 1: the gold products' channel scores
        rows = np.where((gold >= p0) & (gold < p0 + X.shape[2]))[0]
        G[:, rows] = X[:, rows, gold[rows] - p0]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)        # all-NaN columns, as with full matrices
        g = [fuse(G[p]) for p in pos]
        cnt = [np.zeros(n) for _ in sets]
        for p0, X in blocks():                                # pass 2: count the products above the gold one
            ar = np.arange(p0, p0 + X.shape[2])
            for k, p in enumerate(pos):
                F = fuse(X[p])
                cnt[k] += (F > g[k][:, None]).sum(1) + ((F == g[k][:, None]) & (ar[None, :] < gold[:, None])).sum(1)
    return [np.where(np.isfinite(g[k]), 1 + cnt[k], np.inf) for k in range(len(sets))]


def select_channels(emb: np.ndarray, rec_prod: np.ndarray, rec_type: np.ndarray, n_products: int,
                    Q: np.ndarray, gold: np.ndarray, candidates: Sequence[str], settings: dict | None = None,
                    stats: dict | None = None, tau: float = 1.0, block_products: int | None = None) -> dict:
    """The whole selection on query vectors `Q` with gold products `gold`.

    `stats`: per-channel (μ, σ); if None they are computed from `Q` itself (the background set).
    `block_products`: above this many products, statistics and ranks are computed by blocks.
    """
    from .calibration import channel_stats, channel_stats_blocks
    s = {**DEFAULTS, **(settings or {})}
    cov = coverage(rec_prod, rec_type, n_products, candidates)
    kept = [c for c in candidates if cov[c] >= s["coverage_min"]]
    gold = np.asarray(gold)
    if block_products and n_products > block_products:
        stats = stats or channel_stats_blocks(Q, emb, rec_prod, rec_type, kept, n_products, None, block_products)
        blocks = lambda: channel_blocks(Q, emb, rec_prod, rec_type, stats, kept, n_products, block_products)
        values = lambda sets: [metrics_from_ranks(r)[s["metric"]] for r in ranks_by_blocks(blocks, gold, sets, kept, tau)]
        all_value = 100 * values([kept])[0].mean()
        selected, rows = backward_elimination({}, gold, kept, s["margin"], s["bootstrap"], s["seed"], s["level"],
                                              s["metric"], tau, values)
        sel_value = 100 * values([selected])[0].mean()
        return {"selected": selected, "candidates": list(candidates), "coverage": cov,
                "dropped_by_coverage": [c for c in candidates if c not in kept],
                "metric": s["metric"], "value_all": all_value, "value_selected": sel_value,
                "n_queries": int(len(gold)), "settings": s, "stats": {c: list(v) for c, v in stats.items()},
                "rounds": rows, "block_products": block_products}
    S = Q @ emb.T
    stats = stats or channel_stats(S, rec_prod, rec_type, kept, n_products)
    X = calibrated_channels(S, stats, rec_prod, rec_type, kept, n_products)
    Z = dict(zip(kept, X))
    selected, rows = backward_elimination(Z, np.asarray(gold), kept, s["margin"], s["bootstrap"], s["seed"],
                                          s["level"], s["metric"], tau)
    all_value = 100 * per_query_metric(lse_fuse(X, tau), gold, s["metric"]).mean()
    sel_value = 100 * per_query_metric(lse_fuse(np.stack([Z[c] for c in selected]), tau), gold, s["metric"]).mean()
    return {"selected": selected, "candidates": list(candidates), "coverage": cov,
            "dropped_by_coverage": [c for c in candidates if c not in kept],
            "metric": s["metric"], "value_all": all_value, "value_selected": sel_value,
            "n_queries": int(len(gold)), "settings": s, "stats": {c: list(v) for c, v in stats.items()}, "rounds": rows}


def save_selection(result: dict, directory: str | Path) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(result["rounds"]).to_csv(d / "ablation.csv", index=False)
    out = {k: v for k, v in result.items() if k != "rounds"}
    (d / "selection.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return d / "selection.json"


def selection_dir(cfg) -> Path:
    return cfg.resolve(cfg.data.get("artifacts", "artifacts")) / cfg.section("catalog")["name"] / "selection"


def selected_channels(cfg) -> list[str]:
    """`fusion.channels` from the YAML: a list, or `auto` for the channels in `selection.json`."""
    ch = cfg.section("fusion").get("channels", "auto")
    if ch != "auto":
        return list(ch)
    path = selection_dir(cfg) / "selection.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the channel selection or list the channels in fusion.channels")
    return json.loads(path.read_text(encoding="utf-8"))["selected"]


def run_selection(cfg, emb, rec_prod, rec_type, catalog, encoder, progress: bool = False) -> dict:
    """Selection on the generated text background (`text.csv`: query, seed_id); saves the report."""
    from .background import background_dir
    st = {**DEFAULTS, **cfg.section("selection")}
    bg = pd.read_csv(background_dir(cfg) / "text.csv", dtype={"seed_id": str}, keep_default_na=False)
    idx = {p: i for i, p in enumerate(catalog.ids)}
    gold = bg["seed_id"].map(idx).values.astype(int)
    Q = encoder.encode_queries(list(bg["query"]))
    candidates = list((cfg.section("channels").get("spec") or {}).keys()) or ["image", "title", "category", "desc", "feat", "det"]
    res = select_channels(emb, rec_prod, rec_type, len(catalog), Q, gold, candidates, st,
                          tau=float(cfg.section("fusion").get("tau", 1.0)),
                          block_products=cfg.section("retrieval").get("block_products"))
    save_selection(res, selection_dir(cfg))
    return res
