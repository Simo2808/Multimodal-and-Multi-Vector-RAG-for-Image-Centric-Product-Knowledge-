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


# the same ranking rule under the name used by the mixed-query notebook
ranks_of = seed_ranks


def rank_metrics(r: np.ndarray) -> dict[str, np.ndarray]:
    """Per-query R@1, R@10, R@50, nDCG@5, MRR (cut at 100), the mixed-query version.

    Source: query-miste-testing, cell 15 (`metrics_from_ranks`).
    """
    rr = np.minimum(r, 1e9)
    return {"R@1": (r <= 1) * 1.0, "R@10": (r <= 10) * 1.0, "R@50": (r <= 50) * 1.0,
            "nDCG@5": np.where(r <= 5, 1.0 / np.log2(rr + 1), 0.0), "MRR": np.where(r <= 100, 1.0 / rr, 0.0)}


# ---- metrics from the VLM judge (graded relevance 0/1/2 and expected score p1 + 2 p2)

JUDGE_METRICS = ["mean score", "mean score@5", "P@10 (grade>=1)", "P@10 (grade=2)", "nDCG@10"]


def dcg(v) -> float:
    """Source: baselne-sistemi-test-c, cell 37."""
    return sum(x / np.log2(i + 2) for i, x in enumerate(v))


def judge_pool_ideal(top: dict, gain: dict, queries, k: int = 10) -> dict:
    """Per query, the k best expected scores among the union of the systems' top-k (ideal of nDCG).

    `top[system][query]` = list of product ids. Source: baselne-sistemi-test-c, cell 37 (`pool`).
    """
    return {q: sorted((gain[(q, p)] for p in {p for s in top for p in top[s][q]}), reverse=True)[:k] for q in queries}


def judge_metrics(top_s: dict, gain: dict, grade: dict, pool: dict, queries, k: int = 10):
    """Per-query judge metrics of one system (DataFrame indexed by query id).

    Source: baselne-sistemi-test-c, cell 37 (`per_query`).
    """
    import pandas as pd
    rows = []
    for q in queries:
        L = top_s[q]
        g = [gain[(q, p)] for p in L]
        gr = [grade[(q, p)] for p in L]
        ideal = dcg(pool[q])
        rows.append({"query_id": q, "mean score": float(np.mean(g)) if g else 0.0,
                     "mean score@5": float(np.mean(g[:5])) if g else 0.0,
                     "P@10 (grade>=1)": sum(x >= 1 for x in gr) / k, "P@10 (grade=2)": sum(x == 2 for x in gr) / k,
                     "nDCG@10": dcg(g) / ideal if ideal > 0 else 0.0})
    return pd.DataFrame(rows).set_index("query_id")
