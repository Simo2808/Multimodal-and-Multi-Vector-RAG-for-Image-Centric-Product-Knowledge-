"""Metrics of the generation (defined in the thesis' generation task definition):

- decision: F1 macro over recommend / partial / none against the expected outcome;
- faithfulness: SUPPORTED / claims, mean per answer;
- contradiction rate: REFUTED / claims, mean per answer;
- clean answers: share of answers with no REFUTED claim;
with 95% bootstrap intervals (queries for the decision, answers with claims for the others),
paired comparisons between generators (permutation test) and Cohen's κ for the human check.

Source: gen_lib.py (`f1_macro`, `per_answer_faithfulness`, `METRICS`, `metric_value`,
`bootstrap_ci`, `paired_compare`, `cohen_kappa`; `holm` is the one of `stats.py`, identical).
Names in English: decisione_f1_macro -> decision_f1_macro, fedelta -> faithfulness,
tasso_contraddizioni -> contradiction_rate, risposte_pulite -> clean_answers (column `clean`),
atteso -> expected, previsto -> predicted, generatore -> generator, n_affermazioni -> n_claims,
confermate -> supported, contraddette -> refuted, non_verificabili -> not_enough_info.
"""
from __future__ import annotations

import itertools

import numpy as np
import pandas as pd

from ..generation.context import subset_of
from ..generation.prompt import LABELS
from .generation_judge import JUDGE_LABELS
from .stats import holm  # noqa: F401  (same values as gen_lib.holm, see the tests)

METRICS = ["decision_f1_macro", "faithfulness", "contradiction_rate", "clean_answers"]
_FAITH_COL = {"faithfulness": "faithfulness", "contradiction_rate": "contradiction_rate", "clean_answers": "clean"}


def f1_macro(y_true, y_pred) -> float:
    """F1 macro over the classes present among the expected or predicted outcomes (as sklearn,
    average="macro"); a prediction outside the three classes (invalid format) is always an error."""
    y_true, y_pred = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    f = []
    for c in [c for c in LABELS if (y_true == c).any() or (y_pred == c).any()]:
        tp = np.sum((y_pred == c) & (y_true == c)); fp = np.sum((y_pred == c) & (y_true != c)); fn = np.sum((y_pred != c) & (y_true == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def per_answer_faithfulness(claims_df: pd.DataFrame) -> pd.DataFrame:
    """From one row per product claim (generator, query_id, label) to one row per answer."""
    g = claims_df.groupby(["generator", "query_id"])["label"]
    A = pd.DataFrame({"n_claims": g.size(), "supported": g.apply(lambda s: (s == "SUPPORTED").sum()),
                      "refuted": g.apply(lambda s: (s == "REFUTED").sum()),
                      "not_enough_info": g.apply(lambda s: (s == "NOT_ENOUGH_INFO").sum())}).reset_index()
    A["faithfulness"] = A["supported"] / A["n_claims"]
    A["contradiction_rate"] = A["refuted"] / A["n_claims"]
    A["clean"] = (A["refuted"] == 0).astype(float)
    return A


def metric_value(metric: str, dec: pd.DataFrame, faith: pd.DataFrame) -> float:
    """dec: (expected, predicted) of one generator; faith: one row per answer of one generator."""
    if metric == "decision_f1_macro":
        return f1_macro(dec["expected"], dec["predicted"]) if len(dec) else np.nan
    v = faith[_FAITH_COL[metric]]
    return float(v.mean()) if len(v) else np.nan


def bootstrap_ci(metric: str, dec: pd.DataFrame, faith: pd.DataFrame, B: int = 10_000, seed: int = 0):
    """95% percentile interval resampling the queries (decision) or the answers with claims (others)."""
    rng = np.random.default_rng(seed)
    unit = dec if metric == "decision_f1_macro" else faith
    n = len(unit)
    if n == 0:
        return np.nan, np.nan
    if metric == "decision_f1_macro":
        yt, yp = unit["expected"].to_numpy(object), unit["predicted"].to_numpy(object)
        vals = [f1_macro(yt[i], yp[i]) for i in (rng.integers(0, n, n) for _ in range(B))]
    else:
        x = unit[_FAITH_COL[metric]].to_numpy(float)
        vals = x[rng.integers(0, n, (B, n))].mean(axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def paired_compare(metric: str, decA, decB, faithA, faithB, B: int = 10_000, seed: int = 0) -> dict:
    """A − B on the same queries: estimate, 95% bootstrap interval, two-sided paired permutation p."""
    rng = np.random.default_rng(seed)
    if metric == "decision_f1_macro":
        m = decA.merge(decB, on="query_id", suffixes=("_a", "_b"))
        assert (m["expected_a"] == m["expected_b"]).all()
        yt, pa, pb = m["expected_a"].to_numpy(object), m["predicted_a"].to_numpy(object), m["predicted_b"].to_numpy(object)
        n = len(m); stat = lambda i, a, b: f1_macro(yt[i], a[i]) - f1_macro(yt[i], b[i]); idx = np.arange(n)
        d = stat(idx, pa, pb)
        boots = [stat(i, pa, pb) for i in (rng.integers(0, n, n) for _ in range(B))]
        cnt = 0
        for _ in range(B):
            sw = rng.random(n) < 0.5
            a2, b2 = np.where(sw, pb, pa), np.where(sw, pa, pb)
            cnt += abs(stat(idx, a2, b2)) >= abs(d) - 1e-12
    else:
        col = _FAITH_COL[metric]
        m = faithA[["query_id", col]].merge(faithB[["query_id", col]], on="query_id", suffixes=("_a", "_b"))
        n = len(m)
        if n == 0:
            return dict(diff=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=0)
        x = (m[f"{col}_a"] - m[f"{col}_b"]).to_numpy(float); d = x.mean()
        boots = x[rng.integers(0, n, (B, n))].mean(axis=1)
        signs = rng.choice([-1.0, 1.0], size=(B, n))
        cnt = int(np.sum(np.abs((signs * x).mean(axis=1)) >= abs(d) - 1e-12))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(diff=float(d), lo=float(lo), hi=float(hi), p=(cnt + 1) / (B + 1), n=int(n))


def cohen_kappa(a, b, labels=JUDGE_LABELS) -> float:
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    po = np.mean(a == b)
    pe = sum(np.mean(a == l) * np.mean(b == l) for l in labels)
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan


def decision_frame(R: pd.DataFrame, expected: dict) -> pd.DataFrame:
    """Queries with an expected outcome: generator, query_id, subset, outcome, expected, predicted
    (a missing outcome is "invalid format"). Source: generation-eval, cell 10."""
    D = R.loc[R["query_id"].isin(expected), ["generator", "query_id", "outcome"]].copy()
    D["subset"] = D["query_id"].map(subset_of)
    D["expected"] = D["query_id"].map(expected)
    D["predicted"] = D["outcome"].fillna("invalid format")
    return D


def metrics_table(D: pd.DataFrame, FA: pd.DataFrame, B: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Value and 95% interval of every metric per generator and subset (all, C, out of catalog).
    `FA`: `per_answer_faithfulness` output. Source: generation-eval, cell 18."""
    FA = FA.assign(subset=FA["query_id"].map(subset_of))
    tab = []
    for g in sorted(set(D["generator"]) | set(FA["generator"])):
        for sub in ("all", "C", "out of catalog"):
            dd = D[(D["generator"] == g) & ((D["subset"] == sub) | (sub == "all"))]
            ff = FA[(FA["generator"] == g) & ((FA["subset"] == sub) | (sub == "all"))]
            for m in METRICS:
                v = metric_value(m, dd, ff); lo, hi = bootstrap_ci(m, dd, ff, B=B, seed=seed)
                tab.append({"generator": g, "subset": sub, "metric": m, "value": v, "ci_low": lo, "ci_high": hi,
                            "n": len(dd) if m == "decision_f1_macro" else len(ff)})
    return pd.DataFrame(tab)


def comparisons_table(D: pd.DataFrame, FA: pd.DataFrame, B: int = 10_000, seed: int = 0) -> pd.DataFrame:
    """Every pair of generators, every metric, Holm over the metrics of a pair. Source: generation-eval, cell 18."""
    gens = sorted(set(D["generator"]) | set(FA["generator"]))
    cmp = []
    for a, b in itertools.combinations(gens, 2):
        res = [paired_compare(m, D[D["generator"] == a], D[D["generator"] == b], FA[FA["generator"] == a], FA[FA["generator"] == b], B=B, seed=seed)
               for m in METRICS]
        for m, r, pa in zip(METRICS, res, holm([r["p"] for r in res])):
            cmp.append({"A": a, "B": b, "metric": m, **r, "p_holm": pa})
    return pd.DataFrame(cmp)
