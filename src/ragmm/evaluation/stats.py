"""Paired comparisons over queries: bootstrap interval, two-sided paired permutation test (random
sign flips), wins/ties/losses, Holm correction.

Source: baselne-sistemi-test-c, cells 39 (`make_rs`, `paired`, `holm`, outcome) and 43 (`boot_ci`);
B = 10 000, α = 0.05, seed 20261109 in the thesis.
"""
from __future__ import annotations

import numpy as np

DEFAULTS = {"B": 10000, "alpha": 0.05, "seed": 20261109}


def make_resamples(m: int, B: int = 10000, seed: int = 20261109):
    """Bootstrap indices (B, m) and permutation signs (B, m), drawn in this order from one generator.

    Source: baselne-sistemi-test-c, cell 39 (`make_rs`).
    """
    rng = np.random.default_rng(seed)
    return rng.integers(0, m, size=(B, m)), rng.choice([-1.0, 1.0], size=(B, m))


def paired(d: np.ndarray, resamples) -> dict:
    """Mean of the per-query differences `d`, 95% bootstrap interval, permutation p = (count + 1)/(B + 1),
    wins/ties/losses. Source: baselne-sistemi-test-c, cell 39 (`paired`)."""
    idx, signs = resamples
    B = len(idx)
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    p = (np.sum(np.abs((signs * d).mean(1)) >= abs(d.mean())) + 1) / (B + 1)
    return {"diff": d.mean(), "ci_lo": lo, "ci_hi": hi, "p": p,
            "wins": int((d > 1e-12).sum()), "ties": int((np.abs(d) <= 1e-12).sum()), "losses": int((d < -1e-12).sum())}


def holm(p) -> np.ndarray:
    """Holm-adjusted p-values. Source: baselne-sistemi-test-c, cell 39."""
    p = np.asarray(p, float)
    o = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (len(p) - k) * p[i])
        adj[i] = min(1.0, run)
    return adj


def outcome(diff: np.ndarray, p_holm: np.ndarray, alpha: float = 0.05) -> np.ndarray:
    """"confirmed" (significant, positive), "contrary" (significant, negative), "not confirmed".

    Source: baselne-sistemi-test-c, cell 39 (`esito`)."""
    return np.where(np.asarray(p_holm) >= alpha, "not confirmed", np.where(np.asarray(diff) > 0, "confirmed", "contrary"))


def boot_ci(d: np.ndarray, B: int = 10000, seed: int = 20261109) -> np.ndarray:
    """95% bootstrap interval of the mean. Source: baselne-sistemi-test-c, cell 43 (`boot_ci`)."""
    ii = np.random.default_rng(seed).integers(0, len(d), size=(B, len(d)))
    return np.percentile(d[ii].mean(1), [2.5, 97.5])
