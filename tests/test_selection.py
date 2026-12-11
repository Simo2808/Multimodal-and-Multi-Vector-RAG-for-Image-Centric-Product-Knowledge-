from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from notebook_code import notebook_systems
from ragmm.catalog import load_catalog
from ragmm.config import load_config
from ragmm.evaluation.metrics import metrics_from_ranks, seed_ranks
from ragmm.records import build_records
from ragmm.selection import (backward_elimination, coverage, run_selection, save_selection, select_channels,
                             selected_channels, selection_dir)

FIX = Path(__file__).parent / "fixtures" / "catalog.jsonl"
ROOT = Path(__file__).resolve().parents[1]


def test_metrics_equivalent():
    cat = load_catalog(FIX)
    rec = build_records(cat)
    ns = notebook_systems(cat.products, rec.prod, rec.type)
    rng = np.random.default_rng(0)
    Sc = np.round(rng.normal(size=(30, len(cat))), 1)          # ties
    Sc[3, 4] = -np.inf
    sidx = rng.integers(0, len(cat), 30); sidx[3] = 4
    r = seed_ranks(Sc, sidx)
    assert np.array_equal(r, ns["seed_ranks"](Sc, sidx)) and np.isinf(r[3])
    a, b = metrics_from_ranks(r), ns["metrics_from_ranks"](r)
    assert all(np.array_equal(a[k], b[k]) for k in b)


def test_coverage():
    cat = load_catalog(FIX)
    rec = build_records(cat)
    cov = coverage(rec.prod, rec.type, len(cat), ["image", "desc", "det"])
    assert cov["image"] == 1.0 and cov["desc"] == 11 / 13 and cov["det"] == 12 / 13   # 2 and 3 lack a description, 3 lacks details


def synthetic_Z(n_q=300, n_p=200, seed=0):
    """Channel 'good' points to the gold product, 'weak' a little, 'noise' never, 'bad' away from it."""
    rng = np.random.default_rng(seed)
    gold = rng.integers(0, n_p, n_q)
    Z = {c: rng.normal(size=(n_q, n_p)) for c in ("good", "weak", "noise", "bad")}
    Z["good"][np.arange(n_q), gold] += 3.0
    Z["weak"][np.arange(n_q), gold] += 1.0
    Z["bad"][np.arange(n_q), gold] -= 2.0
    return Z, gold


def test_backward_elimination():
    Z, gold = synthetic_Z()
    sel, rows = backward_elimination(Z, gold, ["good", "weak", "noise", "bad"], margin=1.0, B=2000)
    assert "good" in sel and "bad" not in sel and "noise" not in sel
    first = [r for r in rows if r["round"] == 1]
    assert {r["channel"] for r in first} == {"good", "weak", "noise", "bad"}
    assert [r["channel"] for r in first if r["removed"]] == ["bad"]       # the best Δ is removed first
    g = next(r for r in first if r["channel"] == "good")
    assert g["delta"] < -10 and not g["removable"] and g["ci_lo"] <= g["delta"] <= g["ci_hi"]
    # a huge margin removes everything down to one channel; a negative one removes nothing
    assert len(backward_elimination(Z, gold, list(Z), margin=1000, B=200)[0]) == 1
    assert backward_elimination(Z, gold, list(Z), margin=-1000, B=200)[0] == list(Z)


def test_select_and_auto(tmp_path):
    cat = load_catalog(FIX)
    rec = build_records(cat)
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(len(rec), 16)).astype("float32"); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    gold = rng.integers(0, len(cat), 40)
    img = emb[(rec.type == "image")]                                  # queries close to the gold's image
    Q = img[gold] + 0.3 * rng.normal(size=(40, 16)).astype("float32"); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    res = select_channels(emb, rec.prod, rec.type, len(cat), Q, gold, ["image", "title", "desc", "det"],
                          {"bootstrap": 500, "coverage_min": 0.9})
    assert res["dropped_by_coverage"] == ["desc"] and "image" in res["selected"]
    cfg = load_config(ROOT / "configs/default.yaml", overrides={"artifacts": str(tmp_path)})
    with pytest.raises(FileNotFoundError):
        selected_channels(cfg)
    save_selection(res, selection_dir(cfg))
    assert selected_channels(cfg) == res["selected"]
    assert set(pd.read_csv(selection_dir(cfg) / "ablation.csv").columns) >= {"round", "channel", "delta", "ci_lo", "removable"}
    assert selected_channels(load_config(ROOT / "configs/thesis.yaml")) == ["image", "title", "desc"]


def test_run_selection(tmp_path):
    from fake_model import FakeModel
    from ragmm.background import background_dir
    from ragmm.encoders import STEncoder
    cfg = load_config(ROOT / "configs/default.yaml", overrides={"artifacts": str(tmp_path), "selection": {"bootstrap": 200}})
    cat = load_catalog(FIX)
    rec = build_records(cat)
    rng = np.random.default_rng(2)
    emb = rng.normal(size=(len(rec), 8)).astype("float32"); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    d = background_dir(cfg); d.mkdir(parents=True)
    pd.DataFrame({"query_id": ["G_001", "G_002", "G_003"], "query": ["red dress", "blue shoes", "hat"],
                  "seed_id": cat.ids[:3]}).to_csv(d / "text.csv", index=False)
    res = run_selection(cfg, emb, rec.prod, rec.type, cat, STEncoder(st_model=FakeModel()))
    assert res["n_queries"] == 3 and res["candidates"] == ["image", "title", "category", "desc", "feat", "det"]
    assert (selection_dir(cfg) / "selection.json").exists() and selected_channels(cfg) == res["selected"]
