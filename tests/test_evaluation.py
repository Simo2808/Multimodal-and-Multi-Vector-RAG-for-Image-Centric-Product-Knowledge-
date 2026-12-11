from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from notebook_code import (mixed_metric_functions, notebook_eval_functions, notebook_judge_fields,
                           notebook_judge_metrics, notebook_systems)
from ragmm.catalog import load_catalog
from ragmm.config import load_config
from ragmm.evaluation.judges import VLMJudge, judge_fields, judge_pairs, judgment_pool, judgment_row
from ragmm.evaluation.metrics import JUDGE_METRICS, judge_metrics, judge_pool_ideal, rank_metrics, ranks_of
from ragmm.evaluation.stats import boot_ci, holm, make_resamples, outcome, paired

FIX = Path(__file__).parent / "fixtures" / "catalog.jsonl"
ROOT = Path(__file__).resolve().parents[1]
IT = ["punteggio medio", "punteggio medio@5", "P@10 (voto>=1)", "P@10 (voto=2)", "nDCG@10"]


def test_stats_equivalent():
    nb = notebook_eval_functions(B=2000, seed=7)
    rng = np.random.default_rng(0)
    d = np.round(rng.normal(0.05, 0.3, 120), 2)
    d[:10] = 0.0
    rs, nb_rs = make_resamples(120, 2000, 7), nb["make_rs"](120, seed=7)
    assert all(np.array_equal(a, b) for a, b in zip(rs, nb_rs))
    nb["RS"] = {"x": nb_rs}
    got, ref = paired(d, rs), nb["paired"](d, "x")
    assert list(got.values()) == list(ref.values())
    p = np.array([0.01, 0.04, 0.03, 0.2, 0.0001])
    assert np.array_equal(holm(p), nb["holm"](p))
    assert np.array_equal(boot_ci(d, 2000, 7), nb["boot_ci"](d, seed=7))
    assert outcome([0.1, -0.1, 0.1], [0.01, 0.01, 0.2]).tolist() == ["confirmed", "contrary", "not confirmed"]


def test_judge_metrics_equivalent():
    rng = np.random.default_rng(1)
    qids = [f"C_{i}" for i in range(15)]
    prods = [f"P{i}" for i in range(40)]
    systems = ["S0", "S3", "S4"]
    TOP = {s: {q: list(rng.choice(prods, 10, replace=False)) for q in qids} for s in systems}
    TOP["S4"]["C_0"] = []                                         # empty list: 0 by definition
    GAIN, GRADE = {}, {}
    for q in qids:
        for p in prods:
            pr = rng.dirichlet([1, 1, 1]); GAIN[(q, p)] = pr[1] + 2 * pr[2]; GRADE[(q, p)] = int(pr.argmax())
    nb = notebook_judge_metrics(TOP, GAIN, GRADE, qids, systems)
    pool = judge_pool_ideal(TOP, GAIN, qids)
    for s in systems:
        got = judge_metrics(TOP[s], GAIN, GRADE, pool, qids)
        assert np.array_equal(got[JUDGE_METRICS].values, nb[s][IT].values)


def test_rank_metrics_equivalent():
    cat = load_catalog(FIX)
    rng = np.random.default_rng(2)
    Sc = np.round(rng.normal(size=(25, 13)), 1)
    t = rng.integers(0, 13, 25)
    nb_ranks, nb_metrics = mixed_metric_functions(13)
    assert np.array_equal(ranks_of(Sc, t), nb_ranks(Sc, t))
    a, b = rank_metrics(ranks_of(Sc, t)), nb_metrics(nb_ranks(Sc, t))
    assert a.keys() == b.keys() and all(np.array_equal(a[k], b[k]) for k in a)


def test_judge_fields_and_prompt(tmp_path):
    cat = load_catalog(FIX, images_dir=tmp_path)
    for p in cat.products:
        assert judge_fields(cat, p) == notebook_judge_fields(cat.products, p["parent_asin"])
    cfg = load_config(ROOT / "configs/thesis.yaml")
    import json, re
    src = "".join(json.loads((ROOT / "experiments/05_confirmation_and_reranker/baselne-sistemi-test-c.ipynb").read_text())["cells"][35]["source"])
    assert cfg.prompt("judge_retrieval_vlm").text == re.search(r'RUBRIC = """(.*?)"""', src, re.S).group(1)


def test_judge_pairs_checkpoint(tmp_path):
    cat = load_catalog(FIX, images_dir=tmp_path)
    for p in cat.products:
        Image.new("RGB", (30, 30)).save(cat.image_path(p))
    calls = []

    def fake(text, image):
        calls.append(text)
        return np.array([0.2, 0.3, 0.5]) if "red" in text else np.array([0.6, 0.2, 0.2])
    cfg = load_config(ROOT / "configs/thesis.yaml", overrides={"evaluation": {"judge": {"save_every": 2}}})
    judge = VLMJudge.from_config(cfg, cat, prob_fn=fake)
    top = {"S3": {"q1": ["SYN0000", "SYN0001"], "q2": ["SYN0002"]}, "S4": {"q1": ["SYN0001", "SYN0003"], "q2": ["SYN0002"]}}
    pairs = judgment_pool(top, ["q1", "q2"])
    assert pairs == [("q1", "SYN0000"), ("q1", "SYN0001"), ("q1", "SYN0003"), ("q2", "SYN0002")]
    path = tmp_path / "judgments.csv"
    J = judge_pairs(judge, pairs[:3], {"q1": "red dress", "q2": "shoes"}, path)
    assert len(J) == 3 and len(calls) == 3 and 'A user typed the following search query:\n"red dress"' in calls[0]
    J = judge_pairs(judge, pairs, {"q1": "red dress", "q2": "shoes"}, path)     # resumes: one new pair
    assert len(J) == 4 and len(calls) == 4
    row = J.set_index(["query_id", "product_id"]).loc[("q1", "SYN0000")]
    assert row["grade"] == 2 and abs(row["expected_score"] - 1.3) < 1e-12
    assert judgment_row("q", "p", [0.4, 0.4, 0.2], "j", "v")["grade"] == 0   # ties: first max, as argmax
