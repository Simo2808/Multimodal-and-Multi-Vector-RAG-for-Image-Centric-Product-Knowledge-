"""Step 10: IVF per channel and its cost/quality analysis (against the code of selective-search-0,
run as it is), search and calibration by blocks, index by blocks, float16 and memory map."""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from fake_model import FakeModel
from notebook_code import cell_source
from ragmm.calibration import Calibration, channel_stats, channel_stats_blocks, fit_text_calibration
from ragmm.catalog import load_catalog
from ragmm.config import load_config
from ragmm.encoders import STEncoder
from ragmm.evaluation import efficiency as ef
from ragmm.index import build_index, build_index_blocks, load_index, save_index
from ragmm.ivf import IVFIndex, auto_params, train_ivf
from ragmm.records import build_records
from ragmm.retriever import Retriever, rank

ROOT = Path(__file__).resolve().parents[1]
SELECTIVE = ROOT / "experiments/07_efficiency/selective-search-0.ipynb"
FIX = Path(__file__).parent / "fixtures" / "catalog.jsonl"
CH3 = ("image", "title", "desc")


def unit(X):
    return (X / np.linalg.norm(X, axis=-1, keepdims=True)).astype(np.float32)


@pytest.fixture(scope="module")
def synth():
    """300 products: image, title, 0-3 description blocks, some other channels; clustered vectors."""
    rng = np.random.default_rng(1)
    P, d = 300, 24
    centers = unit(rng.normal(size=(12, d)))
    rp, rt, vecs = [], [], []
    for p in range(P):
        c = centers[rng.integers(12)]
        kinds = ["image", "title", "category"] + ["desc"] * int(rng.integers(0, 4)) + ["feat"]
        for t in kinds:
            rp.append(p); rt.append(t); vecs.append(c + 0.6 * rng.normal(size=d))
    emb = unit(np.array(vecs))
    rec_prod, rec_type = np.array(rp), np.array(rt)
    nQ = 60
    QE = unit(centers[rng.integers(12, size=nQ)] + 0.8 * rng.normal(size=(nQ, d)))
    BG = unit(rng.normal(size=(40, d)))
    seeds = np.where(rng.random(nQ) < 0.5, rng.integers(0, P, nQ), -1)
    return dict(P=P, emb=emb, rec_prod=rec_prod, rec_type=rec_type, QE=QE, BG=BG, seeds=seeds)


def notebook_ivf(s):
    """Cells 6, 8, 10 (`unit`) and 20 of selective-search-0, run as they are on the synthetic data."""
    from sklearn.cluster import KMeans
    products = [{"parent_asin": f"P{i:04d}"} for i in range(s["P"])]
    Q = pd.DataFrame({"set": "x", "query": "q", "seed_id": [products[i]["parent_asin"] if i >= 0 else "" for i in s["seeds"]]})
    ns = {"np": np, "pd": pd, "time": time, "KMeans": KMeans, "SEED": 20261111, "products": products,
          "emb": s["emb"], "rec_prod": s["rec_prod"], "rec_type": s["rec_type"], "QE": s["QE"], "nQ": len(s["QE"]),
          "Q": Q, "qemb_v2": s["BG"][:25], "qemb_gen": s["BG"][25:], "RES": [], "PERQ": {}, "print": lambda *a, **k: None}
    exec(cell_source(SELECTIVE, 6), ns)
    exec(cell_source(SELECTIVE, 8), ns)
    c10 = cell_source(SELECTIVE, 10)
    exec(c10[c10.index("def unit"):c10.index("# vettore di canale")], ns)
    exec(cell_source(SELECTIVE, 20), ns)
    return ns


def retriever_for(s, stats=None, **kw):
    stats = stats or channel_stats(s["BG"] @ s["emb"].T, s["rec_prod"], s["rec_type"], CH3, s["P"])
    return Retriever(s["emb"], s["rec_prod"], s["rec_type"], s["P"], Calibration({"text": stats}), CH3, **kw)


def test_ivf_curve_equals_notebook(synth):
    ns = notebook_ivf(synth)
    r = retriever_for(synth, ns["STATS"])
    ref = ef.reference(r, synth["QE"], block=50)
    assert np.array_equal(ref, ns["REF"])
    curve, perq = ef.ivf_curve(r, synth["QE"], synth["seeds"], ref=ref)
    nb = ns["CURVES"]
    assert len(curve) == len(nb)
    cols = {"cost %": "costo %", "products evaluated": "prodotti valutati", "overlap@50": "sovrapp.@50",
            "overlap@10": "sovrapp.@10", "R@10 seed": "R@10 seed", "R@50 seed": "R@50 seed"}
    for a, b in cols.items():
        assert np.allclose(curve[a].to_numpy(), nb[b].to_numpy(), atol=1e-12), a
    assert list(curve["nprobe"]) == list(nb["parametro"])
    for (nl, npb), res in perq.items():
        ref_r = ns["PERQ"][(f"IVF per canale nlist={nl}", npb)]
        assert np.array_equal(res["seed_rank"][synth["seeds"] >= 0], ref_r["seed_rank"])   # the notebook keeps the seeded queries only
        assert np.allclose(res["cost"], ref_r["cost"])
        assert np.array_equal(res["evaluated"], ref_r["valutati"])
    # budget table: best configuration under each budget, as cell 25 does for the IVF rows
    T = ef.budget_table(curve, perq, synth["seeds"] >= 0)
    for b in ef.BUDGETS:
        d = nb[nb["costo %"] <= b]
        if len(d):
            best = d.loc[d["sovrapp.@50"].idxmax()]
            assert T[T["budget %"] == b]["configuration"].iloc[0] == f"nlist={best['configurazione'].split('=')[-1]} · nprobe={int(best['parametro'])}"


def test_ivf_index_sampled_save_load(synth, tmp_path):
    s = synth
    full = train_ivf(s["emb"], s["rec_type"], CH3, 8, n_init=2)
    assert all(full.meta["train_vectors"][t] == (s["rec_type"] == t).sum() for t in CH3)
    samp = train_ivf(s["emb"], s["rec_type"], CH3, 8, n_init=2, train_per_cluster=10)
    assert all(samp.meta["train_vectors"][t] == 80 for t in CH3)
    for t in CH3:   # every vector gets its nearest centroid
        assert len(samp.labels[t]) == (s["rec_type"] == t).sum() and samp.labels[t].max() < 8
    f = samp.save(tmp_path / "ivf.npz")
    back = IVFIndex.load(f)
    assert back.channels == CH3 and back.nlist == 8 and back.meta["n_init"] == 2
    assert all(np.array_equal(back.labels[t], samp.labels[t]) and np.array_equal(back.centroids[t], samp.centroids[t]) for t in CH3)
    # all clusters probed: every product with a fusion-channel vector is a candidate
    cand = full.candidates(s["QE"][:3], 8, s["rec_prod"], s["rec_type"])
    assert all(np.array_equal(c, np.arange(s["P"])) for c in cand)
    assert auto_params(2483) == (199, 12) and auto_params(10**6) == (4000, 250) and auto_params(100, 64, 4) == (64, 4)


def test_search_modes_equal(synth):
    s = synth
    r = retriever_for(s)
    idx, sc = r.search(s["QE"], 20)
    ib, sb = r.search_blocks(s["QE"], 20, block=37)
    assert np.array_equal(idx, ib) and np.allclose(sc, sb, rtol=0, atol=1e-6)
    ic, scc = r.search_candidates(s["QE"], 20, candidates=[np.arange(s["P"])] * len(s["QE"]))
    assert np.array_equal(idx, ic) and np.allclose(sc, scc, rtol=0, atol=1e-6)
    # block_products in the retriever: same results
    rb = retriever_for(s, block_products=50)
    assert np.array_equal(rb.search(s["QE"], 20)[0], idx)
    # IVF with every cluster probed = exhaustive; auto below the threshold = exhaustive
    ivf = train_ivf(s["emb"], s["rec_type"], CH3, 8, n_init=2)
    ri = retriever_for(s, preselect={"kind": "ivf", "nprobe": 8}, ivf=ivf)
    assert ri.uses_ivf() and np.array_equal(ri.search(s["QE"], 20)[0], idx)
    ra = retriever_for(s, preselect={"kind": "auto", "auto_min_products": 1000}, ivf=ivf)
    assert not ra.uses_ivf()
    ra2 = retriever_for(s, preselect={"kind": "auto", "auto_min_products": 100, "nprobe": 2}, ivf=ivf)
    i2, s2 = ra2.search(s["QE"], 20)
    cand = ivf.candidates(s["QE"], 2, s["rec_prod"], s["rec_type"])
    for i, c in enumerate(cand):   # the IVF results are the exhaustive ranking restricted to the candidates
        full = rank(r.scores(s["QE"][i:i + 1]))[0]
        exp = [p for p in full if p in set(c)][:20]
        got = [p for p in i2[i] if p >= 0]
        assert got == exp


def test_calibration_blocks(synth):
    s = synth
    for excl in (None, np.random.default_rng(3).integers(0, s["P"], len(s["BG"]))):
        a = channel_stats(s["BG"] @ s["emb"].T, s["rec_prod"], s["rec_type"], CH3, s["P"], excl)
        b = channel_stats_blocks(s["BG"], s["emb"], s["rec_prod"], s["rec_type"], CH3, s["P"], excl, block_products=41)
        for t in CH3:
            assert np.allclose(a[t], b[t], rtol=1e-6, atol=1e-7)

    class Enc:
        def encode_queries(self, q):
            return s["BG"]
    c1 = fit_text_calibration(Enc(), s["emb"], s["rec_prod"], s["rec_type"], s["P"], CH3, ["q"] * 40)
    c2 = fit_text_calibration(Enc(), s["emb"], s["rec_prod"], s["rec_type"], s["P"], CH3, ["q"] * 40, block_products=1000)
    assert c1.kinds == c2.kinds   # at most block_products products: the notebook path, unchanged


@pytest.fixture
def catalog(tmp_path):
    cat = load_catalog(FIX, images_dir=tmp_path / "img")
    (tmp_path / "img").mkdir()
    rng = np.random.default_rng(0)
    for p in cat.products:
        Image.fromarray(rng.integers(0, 255, (60, 40, 3), dtype=np.uint8)).save(cat.image_path(p))
    return cat


def test_index_blocks_resume_float16_mmap(catalog, tmp_path):
    rec = build_records(catalog)
    emb = build_index(rec, catalog, STEncoder(st_model=FakeModel()))
    one = build_index_blocks(rec, catalog, STEncoder(st_model=FakeModel()), tmp_path / "one", block_products=100)
    e1, rp, rt, meta = load_index(one, rec)
    assert np.array_equal(e1, emb) and meta["block_products"] == 100 and not (one / "parts").exists()
    # by blocks of 4 products, with an interrupted build: the finished parts are reused
    d = tmp_path / "blocks"
    starts = np.searchsorted(rec.prod, np.arange(len(catalog) + 1))
    (d / "parts").mkdir(parents=True)
    np.save(d / "parts" / f"part_{0:09d}_{4:09d}.npy", np.full((starts[4], emb.shape[1]), 7, np.float32))
    build_index_blocks(rec, catalog, STEncoder(st_model=FakeModel()), d, block_products=4)
    e2 = load_index(d, rec, mmap=True)[0]
    assert isinstance(e2, np.memmap) and (e2[:starts[4]] == 7).all()        # the existing part was kept
    assert np.allclose(e2[starts[4]:], emb[starts[4]:], atol=1e-6)
    # float16 on disk
    save_index(tmp_path / "f16", emb, rec, dtype="float16")
    e3 = load_index(tmp_path / "f16", rec)[0]
    assert e3.dtype == np.float16 and np.allclose(e3, emb, atol=1e-3)


def test_float16_mmap_retrieval(synth, tmp_path):
    s = synth
    np.save(tmp_path / "e.npy", s["emb"].astype(np.float16))
    e16 = np.load(tmp_path / "e.npy", mmap_mode="r")
    r32 = retriever_for(s)
    r16 = retriever_for(s, stats=r32.calibration.stats("text"))
    r16.emb = e16
    i32, s32 = r32.search_blocks(s["QE"], 10, block=64)
    i16, s16 = r16.search_blocks(s["QE"], 10, block=64)
    assert (i32[:, 0] == i16[:, 0]).mean() > 0.9 and np.allclose(s32, s16, atol=0.05)


def test_config():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    r = cfg.section("retrieval")
    assert r["preselect"]["kind"] == "auto" and r["preselect"]["auto_min_products"] == 50000
    assert r["preselect"]["kmeans"] == {"seed": 20261111, "n_init": 10, "train_per_cluster": 256, "max_train": 200000}
    assert cfg.section("index") == {"dtype": "float32", "mmap": False, "block_products": 20000}
    assert load_config(ROOT / "configs" / "thesis.yaml").section("retrieval")["preselect"]["kind"] == "auto"


# ---- step 11a: channel selection and seed ranks by blocks

def test_selection_by_blocks_equals_full(synth):
    from ragmm.selection import channel_blocks, ranks_by_blocks, select_channels
    from ragmm.evaluation.metrics import seed_ranks
    from ragmm.retriever import calibrated_channels, lse_fuse
    s = synth
    rng = np.random.default_rng(5)
    gold = rng.integers(0, s["P"], len(s["QE"]))
    Q = unit(s["emb"][np.searchsorted(s["rec_prod"], gold)] + 0.7 * rng.normal(size=(len(gold), s["emb"].shape[1])))
    ch = ["image", "title", "category", "desc", "feat"]
    stats = channel_stats(s["BG"] @ s["emb"].T, s["rec_prod"], s["rec_type"], ch, s["P"])
    X = calibrated_channels(Q @ s["emb"].T, stats, s["rec_prod"], s["rec_type"], ch, s["P"])
    sets = [ch, ["image", "title", "desc"], ["desc"], ["title", "feat"]]
    blocks = lambda: channel_blocks(Q, s["emb"], s["rec_prod"], s["rec_type"], stats, ch, s["P"], 37)
    got = ranks_by_blocks(blocks, gold, sets, ch)
    for cs, r in zip(sets, got):
        with np.errstate(all="ignore"):
            ref = seed_ranks(lse_fuse(X[[ch.index(c) for c in cs]]), gold)
        assert np.array_equal(r, ref), cs
    st = {"bootstrap": 500, "margin": 1.0}
    a = select_channels(s["emb"], s["rec_prod"], s["rec_type"], s["P"], Q, gold, ch, st, stats=stats)
    b = select_channels(s["emb"], s["rec_prod"], s["rec_type"], s["P"], Q, gold, ch, st, stats=stats, block_products=41)
    assert a["selected"] == b["selected"] and np.isclose(a["value_all"], b["value_all"]) and np.isclose(a["value_selected"], b["value_selected"])
    assert len(a["rounds"]) == len(b["rounds"])
    for x, y in zip(a["rounds"], b["rounds"]):
        assert x["channel"] == y["channel"] and x["removed"] == y["removed"]
        assert np.allclose([x["delta"], x["ci_lo"], x["ci_hi"]], [y["delta"], y["ci_lo"], y["ci_hi"]])


def test_retriever_seed_ranks_by_blocks(synth):
    from ragmm.evaluation.metrics import seed_ranks
    s = synth
    r = retriever_for(s)
    gold = np.random.default_rng(2).integers(0, s["P"], len(s["QE"]))
    gold[:3] = -1
    full = r.seed_ranks(s["QE"], gold)
    assert np.isinf(full[:3]).all() and np.array_equal(full[3:], seed_ranks(r.scores(s["QE"][3:]), gold[3:]))
    assert np.array_equal(r.seed_ranks(s["QE"], gold, block=29), full)
