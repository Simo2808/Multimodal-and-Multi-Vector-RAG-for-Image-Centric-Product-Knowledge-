"""Cost and quality of the IVF preselection against the exhaustive S3 search.

- cost: dot products per query (centroids + vectors of the candidates on the fusion channels), in
  % of the exhaustive search (all the fusion-channel vectors);
- quality: overlap@50 and @10 of the top 50 / top 10 with those of the exhaustive search (all
  queries); R@10 and R@50 of the seed product (queries with a seed), the seed counting as missed
  when it is not a candidate.

Scales with the catalog: the reference comes from the search by blocks and each query scores only
its candidates (no query × product matrix).

Source: selective-search-0 (07_efficiency), cells 6 (`REF`, `seed_rank`), 8 (`evaluate`,
`summary`), 20 (`run_ivf`, `nprobe_grid`) and 25 (best configuration under a cost budget); only
the IVF per channel, the strategy kept in the package.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..ivf import train_ivf

TOPN = 50
NLIST = [16, 32, 64]
BUDGETS = [10, 20, 30, 50]


def nprobe_grid(n: int) -> list[int]:
    """Source: selective-search-0, cell 20."""
    return [x for x in (1, 2, 3, 4, 6, 8, 12, 16, 24, 32, 48, 64) if x <= n]


def n_vectors(retriever) -> int:
    """Cost of the exhaustive search: the vectors of the fusion channels (`N_VEC`, cell 6)."""
    return int(np.isin(retriever.rec_type, list(retriever.channels)).sum())


def reference(retriever, Q: np.ndarray, kind: str = "text", topn: int = TOPN, block: int = 20_000) -> np.ndarray:
    """Top `topn` products of the exhaustive search (`REF`, cell 6), computed by blocks."""
    return retriever.search_blocks(Q, topn, kind, block)[0]


def evaluate(retriever, Q: np.ndarray, candidates, cost, ref: np.ndarray, seed_ix: np.ndarray,
             kind: str = "text", topn: int = TOPN) -> dict:
    """Per-query metrics of a preselection. `seed_ix[i]`: product index of the seed, -1 if none.

    Source: selective-search-0, cell 8 (`evaluate`) and cell 6 (`seed_rank`: 1 + higher scores +
    equal scores of lower index, among the evaluated products; inf if the seed was not evaluated).
    """
    n = len(Q)
    ov50, ov10, srank = np.zeros(n), np.zeros(n), np.full(n, np.inf)
    for i, c in enumerate(candidates):
        if len(c) == 0:
            continue
        s = retriever.subset_scores(Q[i:i + 1], c, kind)[0]
        top = c[np.argsort(-s, kind="stable")[:topn]]
        ov50[i] = len(set(top) & set(ref[i, :topn])) / topn
        ov10[i] = len(set(top[:10]) & set(ref[i, :10])) / 10
        sd = seed_ix[i]
        if sd >= 0:
            j = np.searchsorted(c, sd)
            if j < len(c) and c[j] == sd:
                sv = s[j]
                srank[i] = 1 + (s > sv).sum() + ((s == sv) & (c < sd)).sum()
    return {"ov50": ov50, "ov10": ov10, "seed_rank": srank, "cost": np.asarray(cost, float) / n_vectors(retriever),
            "evaluated": np.array([len(c) for c in candidates])}


def summary(res: dict, has_seed: np.ndarray, where: np.ndarray | None = None) -> dict:
    """Source: selective-search-0, cell 8 (`summary`)."""
    w = np.ones(len(res["ov50"]), bool) if where is None else where
    ws = w & has_seed
    r = res["seed_rank"]
    return {"cost %": 100 * res["cost"][w].mean(), "products evaluated": res["evaluated"][w].mean(),
            "overlap@50": res["ov50"][w].mean(), "overlap@10": res["ov10"][w].mean(),
            "R@10 seed": 100 * (r[ws] <= 10).mean() if ws.any() else np.nan,
            "R@50 seed": 100 * (r[ws] <= 50).mean() if ws.any() else np.nan}


def ivf_curve(retriever, Q: np.ndarray, seed_ix: np.ndarray, nlists=NLIST, nprobes=None, kind: str = "text",
              seed: int = 20261111, n_init: int = 10, train_per_cluster: int | None = 256,
              max_train: int | None = 200_000, ref: np.ndarray | None = None, progress: bool = False):
    """Cost and quality of the IVF per channel for every `nlist` and `nprobe` (default: the grid of
    the notebook). Returns (curve DataFrame, per-query results keyed by (nlist, nprobe)).

    Source: selective-search-0, cell 20 (`run_ivf`).
    """
    ref = reference(retriever, Q, kind) if ref is None else ref
    has_seed = np.asarray(seed_ix) >= 0
    rows, perq = [], {}
    for nlist in nlists:
        ivf = train_ivf(retriever.emb, retriever.rec_type, retriever.channels, nlist, seed, n_init, train_per_cluster, max_train)
        for npb in (nprobes or nprobe_grid(nlist)):
            if npb > nlist:
                continue
            cand = ivf.candidates(Q, npb, retriever.rec_prod, retriever.rec_type)
            cost = ivf.cost(cand, retriever.rec_prod, retriever.rec_type, retriever.n_products)
            r = evaluate(retriever, Q, cand, cost, ref, seed_ix, kind)
            perq[(nlist, npb)] = r
            rows.append({"nlist": nlist, "nprobe": npb, **summary(r, has_seed)})
            if progress:
                print(f"nlist={nlist} nprobe={npb}: " + " | ".join(f"{k} {v:.3f}" for k, v in rows[-1].items() if k not in ("nlist", "nprobe")))
    return pd.DataFrame(rows), perq


def budget_table(curve: pd.DataFrame, perq: dict, has_seed: np.ndarray, sets: pd.Series | None = None,
                 budgets=BUDGETS) -> pd.DataFrame:
    """For each cost budget, the configuration with the highest overlap@50 at that cost or below, on
    all queries and on each query set. Source: selective-search-0, cell 25 (IVF rows)."""
    rows = []
    groups = ["all"] + ([] if sets is None else list(pd.unique(sets)))
    for b in budgets:
        d = curve[curve["cost %"] <= b]
        if d.empty:
            continue
        best = d.loc[d["overlap@50"].idxmax()]
        key = (int(best["nlist"]), int(best["nprobe"]))
        for g in groups:
            w = None if g == "all" else (sets == g).values
            rows.append({"budget %": b, "configuration": f"nlist={key[0]} · nprobe={key[1]}", "queries": g,
                         **summary(perq[key], has_seed, w)})
    cols = ["budget %", "configuration", "queries", "cost %", "products evaluated", "overlap@50", "overlap@10", "R@10 seed", "R@50 seed"]
    return pd.DataFrame(rows, columns=cols)
