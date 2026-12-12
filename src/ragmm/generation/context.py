"""The products shown to the generator and the expected outcome.

- Context: the first K products of S4. In a run, from the pipeline; to reproduce the thesis, from
  the saved files (S3 candidates sorted by reranker logit, then S3 rank; out-of-catalog contexts).
- Expected outcome: the best judge grade over the K products (2 recommend, 1 partial, 0 none);
  manual revisions override it.

Source: gen_lib.py (`load_contexts`, `load_grades`, `load_expected`, `subset_of`).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .prompt import GRADE_TO_LABEL, K_CTX, LABELS


def contexts_from_files(candidates_csv, rerank_csv, ooc_csv=None, k: int = K_CTX) -> dict[str, list[str]]:
    """Source: gen_lib.py (`load_contexts`)."""
    cand = pd.read_csv(candidates_csv, dtype={"query_id": str, "parent_asin": str})
    rr = pd.read_csv(rerank_csv, dtype={"query_id": str, "product_id": str}).drop_duplicates(["query_id", "product_id"])
    cand = cand.merge(rr.rename(columns={"product_id": "parent_asin"}), on=["query_id", "parent_asin"], how="left")
    assert cand["logit"].notna().all(), "candidates without a reranker logit"
    cand = cand.sort_values(["query_id", "logit", "rank_S3"], ascending=[True, False, True])
    ctx = {q: list(g["parent_asin"].head(k)) for q, g in cand.groupby("query_id", sort=False)}
    if ooc_csv is not None:
        o = pd.read_csv(ooc_csv, dtype={"query_id": str, "parent_asin": str}).sort_values(["query_id", "rank_S4"])
        ctx |= {q: list(g["parent_asin"]) for q, g in o.groupby("query_id", sort=False)}
    return ctx


def grades_from_files(files) -> dict[tuple[str, str], int]:
    """Judge grades (0/1/2) per (query, product). Source: gen_lib.py (`load_grades`)."""
    J = pd.concat([pd.read_csv(f, dtype={"query_id": str, "product_id": str}) for f in files]).drop_duplicates(["query_id", "product_id"])
    return {(r.query_id, r.product_id): int(r.grade) for r in J.itertuples(index=False)}


def expected_outcomes(ctx: dict, grades: dict, review_csv: str | Path | None = None):
    """(query -> expected outcome, query -> source). Queries without all grades are left out.

    Source: gen_lib.py (`load_expected`).
    """
    exp, src = {}, {}
    for q, pids in ctx.items():
        g = [grades.get((q, p)) for p in pids]
        if all(x is not None for x in g):
            exp[q], src[q] = GRADE_TO_LABEL[max(g)], "judge"
    if review_csv is not None and Path(review_csv).exists():
        R = pd.read_csv(review_csv, dtype={"query_id": str})
        for r in R.itertuples(index=False):
            v = str(getattr(r, "esito_rivisto", "")).strip().lower()
            if v in LABELS:
                exp[r.query_id], src[r.query_id] = v, "review"
    return exp, src


def subset_of(qid) -> str:
    """Source: gen_lib.py (`subset_of`)."""
    return "out of catalog" if str(qid).startswith("OOC_") else "C"
