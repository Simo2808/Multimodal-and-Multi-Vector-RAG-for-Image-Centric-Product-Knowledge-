from pathlib import Path

import numpy as np
import pytest

from notebook_code import notebook_systems
from ragmm.calibration import Calibration, channel_stats, fit_text_calibration, read_background
from ragmm.catalog import load_catalog
from ragmm.config import load_config
from ragmm.records import build_records
from ragmm.retriever import Retriever, calibrated_channels, lse_fuse, max_fuse, rank, raw_max_scores
from ragmm.scoring import product_scores

FIX = Path(__file__).parent / "fixtures" / "catalog.jsonl"
ROOT = Path(__file__).resolve().parents[1]
CH3, CH6 = ["image", "title", "desc"], ["image", "title", "category", "desc", "feat", "det"]


def unit(rng, n, d=16):
    v = rng.normal(size=(n, d)).astype("float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


@pytest.fixture
def setup():
    cat = load_catalog(FIX)
    rec = build_records(cat)
    rng = np.random.default_rng(0)
    emb, Q, B = unit(rng, len(rec)), unit(rng, 7), unit(rng, 40)
    return cat, rec, emb, Q @ emb.T, B @ emb.T


def test_equivalent_to_notebook(setup):
    cat, rec, emb, S, S_bg = setup
    ns = notebook_systems(cat.products, rec.prod, rec.type)
    nb = ns["systems"](S, S_bg)
    n = len(cat)
    stats = channel_stats(S_bg, rec.prod, rec.type, CH3, n)
    X = calibrated_channels(S, stats, rec.prod, rec.type, CH3, n)
    assert np.array_equal(raw_max_scores(S, rec.prod, rec.type, CH6, n), nb["S0"])
    assert np.array_equal(max_fuse(X), nb["S1"])
    assert np.array_equal(lse_fuse(X, 1.0), nb["S3"])


def test_retriever_scores(setup):
    cat, rec, emb, S, S_bg = setup
    Q = unit(np.random.default_rng(1), 5)
    stats = channel_stats(S_bg, rec.prod, rec.type, CH3, len(cat))
    r = Retriever(emb, rec.prod, rec.type, len(cat), Calibration({"text": stats}))
    ns = notebook_systems(cat.products, rec.prod, rec.type)
    assert np.array_equal(r.scores(Q), ns["systems"](Q @ emb.T, S_bg)["S3"])
    idx, sc = r.search(Q, k=4)
    assert idx.shape == (5, 4) and (np.diff(sc, axis=1) <= 0).all()


def test_missing_channel_and_tau(setup):
    cat, rec, emb, S, S_bg = setup
    stats = channel_stats(S_bg, rec.prod, rec.type, CH3, len(cat))
    X = calibrated_channels(S, stats, rec.prod, rec.type, CH3, len(cat))
    no_desc = [i for i in range(len(cat)) if "desc" not in rec.type[rec.prod == i]]
    assert no_desc and np.isnan(X[2][:, no_desc]).all()
    # with two channels present the LSE uses only those two
    i = no_desc[0]
    x = X[:2, :, i]
    assert np.allclose(lse_fuse(X)[:, i], x.max(0) + np.log(np.exp(x - x.max(0)).mean(0)))
    assert np.allclose(lse_fuse(X, 1e-3), max_fuse(X), atol=1e-2)   # tau -> 0: max
    assert (lse_fuse(X) <= max_fuse(X) + 1e-12).all()


def test_rank_ties():
    sc = np.array([[1.0, 2.0, 2.0, 0.5]])
    assert rank(sc).tolist() == [[1, 2, 0, 3]]


def test_calibration_io_and_fit(setup, tmp_path):
    from fake_model import FakeModel
    from ragmm.encoders import STEncoder
    cat, rec, emb, S, S_bg = setup
    emb8 = unit(np.random.default_rng(3), len(rec), 8)
    cal = fit_text_calibration(STEncoder(st_model=FakeModel()), emb8, rec.prod, rec.type, len(cat), CH3,
                               ["red dress", "blue shoes", "warm jacket"], {"source": "test"})
    p = cal.save(tmp_path / "calibration.json")
    back = Calibration.load(p)
    assert back.kinds == cal.kinds and back.meta["n_background_text"] == 3
    assert all(np.float32(v[0]) == np.float32(cal.kinds["text"][c][0]) for c, v in back.kinds["text"].items())


def test_config_sections(tmp_path):
    cfg = load_config(ROOT / "configs/thesis.yaml")
    assert cfg.section("fusion") == {"channels": CH3, "method": "lse", "tau": 1.0}
    assert cfg.section("calibration")["background"]["text"] == ["data/queries_v2.csv", "data/queries_generiche.csv"]
    (tmp_path / "a.csv").write_text("query\nred dress\n", encoding="utf-8")
    (tmp_path / "b.csv").write_text("query,x\nblue shoes,1\nhat,2\n", encoding="utf-8")
    cfg2 = load_config(ROOT / "configs/default.yaml",
                       overrides={"calibration": {"background": {"text": [str(tmp_path / "a.csv"), str(tmp_path / "b.csv")]}}})
    assert read_background(cfg2) == ["red dress", "blue shoes", "hat"]
