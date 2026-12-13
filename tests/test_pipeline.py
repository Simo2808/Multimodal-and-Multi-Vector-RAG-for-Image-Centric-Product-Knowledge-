"""Step 11: the whole system on the synthetic catalog with stand-in models, through the command
line: build (index, generated background, selection, calibration, IVF), skipping of up-to-date
stages, import of an existing index, search and answers, batch answers, evaluation of retrieval
(with the VLM judge) and of the generation (with the Claude judge)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from PIL import Image

from fake_model import FakeModel
from test_background import FakeGenerator as FakeBackgroundGenerator
from test_generation import FakeClient
from test_photo_queries import FakeEmbedder
from ragmm import cli
from ragmm.catalog import load_catalog
from ragmm.config import load_config
from ragmm.encoders import JointEncoder, STEncoder
from ragmm.evaluation.judges import VLMJudge
from ragmm.pipeline import Builder, RetrievalPipeline, artifacts_dir
from ragmm.reranker import Reranker

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures" / "catalog.jsonl"


class FakeAnswerGenerator:
    def __init__(self):
        self.calls = 0

    def generate(self, content):
        self.calls += 1
        return "OUTCOME: recommend\nCITED: P1\n[P1] is a black top.", {
            "tokens_in": 10, "tokens_out": 5, "response_id": "", "effective_model": "fake", "status": "completed"}


@pytest.fixture
def setup(tmp_path):
    rng = np.random.default_rng(0)
    rows = [json.loads(l) for l in open(FIX)]
    for i, p in enumerate(rows):
        p["group"] = "scarpe" if i % 2 else "abiti"
        p["audience"] = "men" if i % 3 == 0 else "women"
    (tmp_path / "catalog.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    (tmp_path / "img").mkdir()
    for p in rows:
        Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)).resize((300, 300)).save(tmp_path / "img" / Path(p["image_path"]).name)
    conf = {"extends": str(ROOT / "configs/default.yaml"), "root": str(ROOT), "artifacts": str(tmp_path / "art"),
            "catalog": {"name": "synthetic", "path": str(tmp_path / "catalog.jsonl"), "images_dir": str(tmp_path / "img"),
                        "fields": {"audience": "audience", "group": "group"}},
            "background": {"sample": {"fraction": 1.0, "min": 6, "max": 6}},
            "selection": {"bootstrap": 200},
            "index": {"block_products": 4},
            "retrieval": {"block_products": 5},
            "reranker": {"top_k": 8}}
    path = tmp_path / "conf.yaml"
    path.write_text(yaml.safe_dump(conf))
    cat = load_catalog(tmp_path / "catalog.jsonl", tmp_path / "img", fields={"audience": "audience", "group": "group"})
    st = FakeModel()
    models = {"encoder": STEncoder(st_model=st), "joint": JointEncoder(embedder=FakeEmbedder()),
              "bg_generate": FakeBackgroundGenerator(),
              "reranker": Reranker(cat, logit_fn=lambda qt, qi, dt, di, **kw: float(len(dt) % 7) + (0.5 if qi is not None else 0)),
              "generators": {"gemma-12b": FakeAnswerGenerator()},
              "vlm_judge": VLMJudge(cat, (ROOT / "prompts/evaluation/judge_retrieval_vlm.txt").read_text(),
                                    prob_fn=lambda text, image: np.array([0.2, 0.3, 0.5]) if "Top" in text else np.array([0.6, 0.3, 0.1])),
              "client": FakeClient()}
    return tmp_path, path, cat, st, models


def run(path, *args, **models):
    return cli.main(["--config", str(path), *args], **models)


def test_end_to_end(setup, capsys):
    tmp, path, cat, st, models = setup
    cfg = load_config(path)
    art = artifacts_dir(cfg)
    assert run(path, "build", **models) == 0
    m = json.loads((art / "manifest.json").read_text())
    assert set(m) == {"index", "background", "selection", "calibration"}            # no IVF: 13 products < 50 000
    assert (art / "index" / "emb.npy").exists() and not (art / "index" / "parts").exists()
    sel = json.loads((art / "selection" / "selection.json").read_text())
    cal = json.loads((art / "calibration.json").read_text())
    assert set(cal["kinds"]) == {"text", "photo_text"} and sorted(cal["kinds"]["text"]) == sorted(sel["selected"])
    assert cal["meta"]["n_background_text"] == 6 and cal["meta"]["n_background_photo_text"] > 0
    # a second build skips every stage
    n_calls = len(st.calls)
    run(path, "build", **models)
    out = capsys.readouterr().out
    assert len(st.calls) == n_calls and out.count("up to date") == 4
    # a change in the selection settings redoes selection and calibration, not the index
    path.write_text(path.read_text().replace("bootstrap: 200", "bootstrap: 300"))
    run(path, "build", **models)
    out = capsys.readouterr().out
    assert "index: up to date" in out and "background: up to date" in out and "selection: up to date" not in out
    assert "calibration: up to date" not in out

    # search: text, photo, photo + text
    run(path, "search", "black cotton top", "-k", "3", **models)
    assert "SYN" in capsys.readouterr().out
    pipe = RetrievalPipeline.from_config(load_config(path), cat, **{k: models[k] for k in ("encoder", "joint", "reranker", "generators")})
    photo = cat.image_path(cat.products[2])
    for kw in ({"text": "black top"}, {"photo": photo}, {"text": "in red", "photo": photo}):
        r = pipe.search(k=5, **kw)
        assert len(r) == 5 and r["logit"].notna().all() and r["product_id"].is_unique
    r0 = pipe.search("black top", k=8, rerank=False)
    assert r0["logit"].isna().all() and r0["s3_score"].is_monotonic_decreasing
    a = pipe.answer("black top")
    assert a["outcome"] == "recommend" and len(a["context"]) == 5 and a["generator"] == "gemma-12b"
    assert a["context"] == list(pipe.search("black top", k=5)["product_id"])
    run(path, "answer", "black top", **models)
    assert "[outcome: recommend" in capsys.readouterr().out

    # batch answers and evaluations
    q = pd.DataFrame({"query_id": [f"C_{i}" for i in range(5)], "query": ["black top", "red dress", "shoes", "linen shirt", "blue jeans"],
                      "seed_id": [cat.ids[i] for i in range(5)]})
    q.to_csv(tmp / "q.csv", index=False)
    gen = models["generators"]["gemma-12b"]
    run(path, "generate", "--queries", str(tmp / "q.csv"), "--out", str(tmp / "gen.csv"), **models)
    n = gen.calls
    run(path, "generate", "--queries", str(tmp / "q.csv"), "--out", str(tmp / "gen.csv"), **models)
    assert gen.calls == n                                                      # resumed: nothing new
    G = pd.read_csv(tmp / "gen.csv")
    assert len(G) == 5 and (G["prompt_sha"] == "707902ce20c6").all() and G["context"].str.split().str.len().eq(5).all()
    capsys.readouterr()
    run(path, "evaluate-retrieval", "--queries", str(tmp / "q.csv"), "--out", str(tmp / "ev"), "--judge", **models)
    s = json.loads((tmp / "ev" / "summary.json").read_text())
    assert set(s["seed"]) == {"S3", "S4"} and set(s["seed"]["S3"]) == {"R@1", "R@10", "R@50", "nDCG@5", "MRR"}
    assert s["with_seed"] == 5 and len(s["comparisons"]) == 5 and set(s["judge"]) == {"S3", "S4"}
    assert (tmp / "ev" / "judgments.csv").exists() and len(pd.read_csv(tmp / "ev" / "top10.csv")) == 5 * 10 * 2
    n_logits = []
    rk = models["reranker"]; f = rk._logit_fn
    rk._logit_fn = lambda *a, **kw: n_logits.append(1) or f(*a, **kw)
    cli.main(["--config", str(path), "evaluate-retrieval", "--queries", str(tmp / "q.csv"), "--out", str(tmp / "ev")], **models)
    assert json.loads((tmp / "ev" / "summary.json").read_text())["seed"] == s["seed"] and len((tmp / "ev" / "s4_orders.jsonl").read_text().splitlines()) == 5
    assert not n_logits                                                        # S4 resumed from s4_orders.jsonl
    pq = pd.read_csv(tmp / "ev" / "per_query.csv")
    exact = pipe.retriever.seed_ranks(pipe.encode(list(q["query"]))[0], np.arange(5))
    assert np.array_equal(pq["rank_S3"].to_numpy(), np.where(exact <= 100, exact, np.inf))   # first-100 ranks = exact ranks
    run(path, "evaluate-generation", "--queries", str(tmp / "q.csv"), "--generations", str(tmp / "gen.csv"),
        "--out", str(tmp / "evg"), "--judge-contexts", **models)
    T = pd.read_csv(tmp / "evg" / "metrics.csv")
    assert set(T["metric"]) == {"decision_f1_macro", "faithfulness", "contradiction_rate", "clean_answers"}
    assert (tmp / "evg" / "claims.csv").exists() and (tmp / "evg" / "judgments_context.csv").exists()


def test_import_index_and_ivf(setup, capsys):
    tmp, path, cat, st, models = setup
    cfg = load_config(path)
    b = Builder(cfg, encoder=models["encoder"], log=lambda s: None)
    b.build_index()
    emb, rp, rt, _ = b.index()
    np.save(tmp / "emb.npy", emb); np.save(tmp / "rp.npy", rp); np.save(tmp / "rt.npy", rt)
    # another artifacts folder: import the vectors, then the IVF (preselect forced on)
    conf = yaml.safe_load(path.read_text())
    conf["artifacts"] = str(tmp / "art2")
    conf["fusion"] = {"channels": ["image", "title", "desc"]}
    conf["retrieval"]["preselect"] = {"kind": "ivf", "nlist": 2, "nprobe": 1, "kmeans": {"n_init": 2}}
    conf["calibration"] = {"kinds": ["text"], "background": {"text": [str(tmp / "bg.csv")]}}
    pd.DataFrame({"query": ["black top", "red dress", "white sneakers"]}).to_csv(tmp / "bg.csv", index=False)
    p2 = tmp / "conf2.yaml"
    p2.write_text(yaml.safe_dump(conf))
    run(p2, "import-index", "--emb", str(tmp / "emb.npy"), "--rec-prod", str(tmp / "rp.npy"), "--rec-type", str(tmp / "rt.npy"), **models)
    n_calls = len(st.calls)
    run(p2, "build", **models)
    out = capsys.readouterr().out
    assert "index: up to date" in out and "background: not needed" in out and "selection: not needed" in out
    assert "ivf: nlist 2" in out and len(st.calls) == n_calls + 1                  # only the background queries encoded
    art2 = artifacts_dir(load_config(p2))
    assert np.array_equal(np.load(art2 / "index" / "emb.npy"), emb) and (art2 / "ivf.npz").exists()
    pipe = RetrievalPipeline.from_config(load_config(p2), cat, **{k: models[k] for k in ("encoder", "reranker")})
    assert pipe.retriever.uses_ivf() and pipe.retriever.ivf.nlist == 2
    r = pipe.search("black top", k=3, rerank=False)
    assert 1 <= len(r) <= 3
    with pytest.raises(AssertionError):
        Builder(load_config(p2), log=lambda s: None).import_index(tmp / "emb.npy", tmp / "rt.npy")   # wrong rec_prod file
