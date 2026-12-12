"""Step 9: generation (prompt, cards, parsing, contexts, generators) and its judge and metrics,
checked against `experiments/08_generation/gen_lib.py` and the code of generation-eval, on synthetic
data. gen_lib still has the gen-v1 card limits (300/100/60 words) and the judge version
judge-verify-v1; the fixture sets them to the gen-v3 pilot limits of generation-0 (150/60/40) and
to judge-verify-v2 (judge cards = generator cards), the package's choices."""
import importlib
import json
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from ragmm.catalog import load_catalog
from ragmm.config import load_config
from ragmm.evaluation import generation_judge as gj
from ragmm.evaluation import generation_metrics as gm
from ragmm.evaluation.stats import holm
from ragmm.generation import context as gc
from ragmm.generation import generators as gg
from ragmm.generation import parse as gp
from ragmm.generation import prompt as gpr

ROOT = Path(__file__).resolve().parents[1]
FIX = Path(__file__).parent / "fixtures" / "catalog.jsonl"
PARSE_KEYS = {"esito": "outcome", "testo": "text", "formato_valido": "valid_format", "parole": "words",
              "citati_testo": "cited_text", "citati_riga": "cited_line", "citazioni_nel_range": "citations_in_range",
              "citazioni_coerenti": "citations_consistent", "none_senza_citazioni": "none_without_citations",
              "entro_120_parole": "within_120_words"}


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    """gen_lib pointed at a synthetic Kaggle input folder, and the package catalog on the same files."""
    inp, work = tmp_path_factory.mktemp("input"), tmp_path_factory.mktemp("work")
    shutil.copy(FIX, inp / "dataset_fashion_v3.jsonl")
    (inp / "images_v3").mkdir()
    rng = np.random.default_rng(0)
    for l in open(FIX):
        p = json.loads(l)
        Image.fromarray(rng.integers(0, 255, (60, 40, 3), dtype=np.uint8)).save(inp / "images_v3" / Path(p["image_path"]).name)
    sys.path.insert(0, str(ROOT / "experiments" / "08_generation"))
    gl = importlib.import_module("gen_lib")
    gl.GEN_V1_WORDS = (gl.W_DESC, gl.W_FEAT, gl.W_DET)
    gl.W_DESC, gl.W_FEAT, gl.W_DET = 150, 60, 40          # generation-0, gen-v3 pilot
    gl.VERIFY_VERSION = "judge-verify-v2"
    gl.set_roots(inp, work)
    gl.load_catalog()
    cat = load_catalog(inp / "dataset_fashion_v3.jsonl", inp / "images_v3")
    return SimpleNamespace(gl=gl, cat=cat, inp=inp, work=work)


def prompt_file(name):
    return (ROOT / "prompts" / name).read_text()


def test_prompt_files_equal_gen_lib(env):
    gl = env.gl
    cfg = load_config(ROOT / "configs" / "default.yaml")
    assert cfg.prompt("generation").text == gl.INSTRUCTIONS and gpr.sha12(gl.INSTRUCTIONS) == gl.PROMPT_SHA == "707902ce20c6"
    assert cfg.prompt("judge_gen_extract").text == gl.EXTRACT_INSTR
    assert cfg.prompt("judge_gen_verify").text == gl.VERIFY_INSTR
    assert gj.EXTRACT_SCHEMA == gl.EXTRACT_TOOL["input_schema"] and gj.VERIFY_SCHEMA == gl.VERIFY_TOOL["input_schema"]
    assert (gj.EXTRACT_VERSION, gj.JUDGE_LABELS) == (gl.EXTRACT_VERSION, gl.JUDGE_LABELS) and gj.VERIFY_VERSION == "judge-verify-v2"
    assert gl.GEN_V1_WORDS == (300, 100, 60) and (gpr.W_DESC, gpr.W_FEAT, gpr.W_DET) == (150, 60, 40)
    assert load_config(ROOT / "configs" / "default.yaml").section("generation")["card_words"] == \
           {"description": 150, "features": 60, "details": 40}
    assert (gpr.K_CTX, gpr.W_DESC, gpr.W_FEAT, gpr.W_DET, gpr.IMG_SIDE, gpr.MAX_WORDS, gpr.LABELS, gpr.GRADE_TO_LABEL) == \
           (gl.K_CTX, gl.W_DESC, gl.W_FEAT, gl.W_DET, gl.IMG_SIDE, gl.MAX_WORDS, gl.LABELS, gl.GRADE_TO_LABEL)


def test_cards_and_content_equal(env):
    gl, cat = env.gl, env.cat
    for p in cat.products:
        assert gpr.product_card(cat, p) == gl.product_card(gl.product(p["parent_asin"]))
    ctx = cat.ids[3:8]
    ref_img = Image.new("RGB", (10, 10))
    for ref in (None, ref_img):
        a = gpr.build_content(gl.INSTRUCTIONS, cat, ctx, "a black legging", ref)
        b = gl.build_content("q", {"q": ctx}, {"q": "a black legging"}, ref)
        assert [c["type"] for c in a] == [c["type"] for c in b]
        for x, y in zip(a, b):
            if x["type"] == "text":
                assert x["text"] == y["text"]
            else:
                assert x["image"].size == y["image"].size and x["image"].tobytes() == y["image"].tobytes()
    # explicit limits: the gen-v1 card of gen_lib
    v1 = dict(zip(("description", "features", "details"), gl.GEN_V1_WORDS))
    old = (gl.W_DESC, gl.W_FEAT, gl.W_DET)
    gl.W_DESC, gl.W_FEAT, gl.W_DET = gl.GEN_V1_WORDS
    try:
        assert all(gpr.product_card(cat, p, v1) == gl.product_card(gl.product(p["parent_asin"])) for p in cat.products)
        assert any(gpr.product_card(cat, p, v1) != gpr.product_card(cat, p) for p in cat.products)
    finally:
        gl.W_DESC, gl.W_FEAT, gl.W_DET = old
    im = gpr.load_img(cat, cat.products[0])
    assert gpr.to_jpeg_b64(im) == gl.to_jpeg_b64(im)


ANSWERS = [
    "OUTCOME: recommend\nCITED: P1, P3\nTry [P1], a black legging, or [P3].",
    "Try [P2].\nOUTCOME: partial\nCITED: P2",
    "OUTCOME: none\nCITED: none\nNothing in the catalog fits.",
    "OUTCOME: none\nCITED:\nnone\nNothing fits.",
    "OUTCOME: recommend\nCITED: P1\nTry [P1] and [P2].",
    "outcome: Recommend \nCited: p7\nTry [P7].",
    "No format at all, [P1] maybe.",
    "",
    "OUTCOME: maybe\nCITED: P1\n[P1]",
    "OUTCOME: partial\nCITED: P2\n" + " ".join(["word"] * 130) + " [P2]",
    "OUTCOME: none\nCITED: P4\nNot really [P4].",
    "OUTCOME: recommend\nCITED: 'none'.\nGo.",
]


def test_parse_equal(env):
    for a in ANSWERS + [np.nan, 3]:
        ref = env.gl.parse(a)
        assert gp.parse(a) == {PARSE_KEYS[k]: v for k, v in ref.items()}
    assert gp.FORMAT_CHECKS == [PARSE_KEYS[k] for k in env.gl.FORMAT_CHECKS]


@pytest.fixture(scope="module")
def ctx_files(env):
    """Synthetic candidates, logits, out-of-catalog contexts and judgments, in gen_lib's input folder."""
    rng = np.random.default_rng(3)
    ids = env.cat.ids
    cand, rr, J = [], [], []
    for qi in range(12):
        q = f"C_{qi:03d}"
        pids = list(rng.choice(ids, 12, replace=False))
        for r, pid in enumerate(pids, 1):
            cand.append({"query_id": q, "parent_asin": pid, "rank_S3": r})
            rr.append({"query_id": q, "product_id": pid, "logit": float(rng.choice([1.0, 2.0, 3.0, rng.normal()]))})
            J.append({"query_id": q, "product_id": pid, "grade": int(rng.integers(0, 3))})
    rr.append(dict(rr[0]))      # a duplicate row
    ooc = []
    for qi in range(4):
        q = f"OOC_{qi:02d}"
        for r, pid in enumerate(rng.choice(ids, 5, replace=False), 1):
            ooc.append({"query_id": q, "parent_asin": pid, "rank_S4": 6 - r})
            if qi < 3:
                J.append({"query_id": q, "product_id": pid, "grade": int(rng.integers(0, 2))})
    d = env.inp
    pd.DataFrame(cand).to_csv(d / "candidati_testC_top50.csv", index=False)
    pd.DataFrame(rr).to_csv(d / "rerank_scores_testC.csv", index=False)
    pd.DataFrame(ooc).to_csv(d / "contesto_ooc_top5.csv", index=False)
    JJ = pd.DataFrame(J)
    JJ[JJ.query_id.str.startswith("C_")].to_csv(d / "judgments_testC.csv", index=False)
    JJ[JJ.query_id.str.startswith("OOC_")].to_csv(d / "judgments_ooc.csv", index=False)
    return d


def test_contexts_and_expected_equal(env, ctx_files):
    gl, d = env.gl, ctx_files
    ctx = gc.contexts_from_files(d / "candidati_testC_top50.csv", d / "rerank_scores_testC.csv", d / "contesto_ooc_top5.csv")
    assert ctx == gl.load_contexts() and len(ctx) == 16
    grades = gc.grades_from_files([d / "judgments_testC.csv", d / "judgments_ooc.csv"])
    assert grades == gl.load_grades()
    exp, src = gc.expected_outcomes(ctx, grades)
    ref_exp, ref_src = gl.load_expected(ctx, grades)
    assert exp == ref_exp and "OOC_03" not in exp
    assert {q: {"judge": "giudice"}[s] for q, s in src.items()} == ref_src
    pd.DataFrame([{"query_id": "OOC_03", "esito_rivisto": " Partial"}, {"query_id": "C_000", "esito_rivisto": "x"}]).to_csv(
        d / "revisione_esito_ooc.csv", index=False)
    try:
        exp, src = gc.expected_outcomes(ctx, grades, d / "revisione_esito_ooc.csv")
        ref_exp, _ = gl.load_expected(ctx, grades)
        assert exp == ref_exp and exp["OOC_03"] == "partial" and src["OOC_03"] == "review"
    finally:
        (d / "revisione_esito_ooc.csv").unlink()
    assert [gc.subset_of(q) for q in ("C_1", "OOC_1")] == ["C", "out of catalog"]


def test_judge_requests_equal(env):
    gl, cat = env.gl, env.cat
    ex, ve = gl.EXTRACT_INSTR, gl.VERIFY_INSTR
    m = "claude-sonnet-5-5"
    assert gj.extract_key(ex, m, "q", "answer [P1]") == gl.extract_key(m, "q", "answer [P1]")
    assert gj.extract_params(ex, m, "q", "answer [P1]") == gl.extract_params(m, "q", "answer [P1]")
    claims = [{"claim_id": 1, "claim": "P1 is black"}, {"claim_id": 2, "claim": "P1 is a legging"}]
    pid = cat.ids[5]
    assert gj.verify_key(ve, m, pid, claims) == gl.verify_key(m, pid, claims)
    assert gj.verify_params(ve, m, cat, pid, claims) == gl.verify_params(m, pid, claims)
    # a changed prompt changes the key (the cache is never reused across prompts)
    assert gj.extract_key(ex + " ", m, "q", "a") != gj.extract_key(ex, m, "q", "a")
    msg_dict = {"content": [{"type": "text", "text": '{"claims": []}'}], "usage": {"input_tokens": 5, "output_tokens": 2}}
    msg_tool = SimpleNamespace(content=[SimpleNamespace(type="tool_use", input={"verdicts": []})],
                               usage=SimpleNamespace(input_tokens=7, output_tokens=None))
    for msg in (msg_dict, msg_tool):
        assert gj.tool_input(msg) == gl.tool_input(msg) and gj.usage_of(msg) == gl.usage_of(msg)
    with pytest.raises(ValueError):
        gj.tool_input({"content": [{"type": "text", "text": " "}]})
    vs = [{"id": 2, "label": "REFUTED"}, {"id": 1, "label": "BAD"}, {"id": "3", "label": "SUPPORTED"}]
    assert gj.clean_verdicts(vs, 4) == gl.clean_verdicts(vs, 4)


def _fake_metrics_data(seed=0):
    rng = np.random.default_rng(seed)
    labels = list(gpr.LABELS)
    qs = [f"C_{i:03d}" for i in range(30)] + [f"OOC_{i:02d}" for i in range(8)]
    exp = {q: labels[rng.integers(0, 3)] for q in qs}
    dec, claims = [], []
    for g in ("gemma-3-12b", "gpt-x"):
        for q in qs:
            pred = exp[q] if rng.random() < 0.6 else rng.choice(labels + ["invalid format"])
            dec.append({"generator": g, "query_id": q, "expected": exp[q], "predicted": pred})
            if rng.random() < 0.8:
                for _ in range(int(rng.integers(1, 6))):
                    claims.append({"generator": g, "query_id": q, "label": rng.choice(gj.JUDGE_LABELS, p=[0.8, 0.1, 0.1])})
    return pd.DataFrame(dec), pd.DataFrame(claims)


IT = {"generator": "generatore", "expected": "atteso", "predicted": "previsto"}
IT_M = dict(zip(gm.METRICS, ["decisione_f1_macro", "fedelta", "tasso_contraddizioni", "risposte_pulite"]))


def test_metrics_equal(env):
    gl = env.gl
    dec, claims = _fake_metrics_data()
    FA = gm.per_answer_faithfulness(claims)
    ref_FA = gl.per_answer_faithfulness(claims.rename(columns=IT))
    assert np.array_equal(FA.to_numpy(), ref_FA.to_numpy())
    for g in ("gemma-3-12b", "gpt-x"):
        d, f = dec[dec.generator == g], FA[FA.generator == g]
        rd, rf = d.rename(columns=IT), ref_FA[ref_FA.generatore == g]
        for m in gm.METRICS:
            assert gm.metric_value(m, d, f) == gl.metric_value(IT_M[m], rd, rf)
            assert gm.bootstrap_ci(m, d, f, B=300, seed=5) == gl.bootstrap_ci(IT_M[m], rd, rf, B=300, seed=5)
    a, b = "gemma-3-12b", "gpt-x"
    for m in gm.METRICS:
        got = gm.paired_compare(m, dec[dec.generator == a], dec[dec.generator == b], FA[FA.generator == a], FA[FA.generator == b], B=200, seed=9)
        R, RF = dec.rename(columns=IT), ref_FA
        ref = gl.paired_compare(IT_M[m], R[R.generatore == a], R[R.generatore == b], RF[RF.generatore == a], RF[RF.generatore == b], B=200, seed=9)
        assert got == ref
    p = [0.01, 0.2, 0.03, 0.0004]
    assert np.array_equal(holm(p), gl.holm(p))
    x = ["SUPPORTED", "REFUTED", "SUPPORTED", "NOT_ENOUGH_INFO", "SUPPORTED"]
    y = ["SUPPORTED", "SUPPORTED", "SUPPORTED", "NOT_ENOUGH_INFO", "REFUTED"]
    assert gm.cohen_kappa(x, y) == gl.cohen_kappa(x, y)
    assert gm.f1_macro(["none", "partial"], ["none", "invalid format"]) == gl.f1_macro(["none", "partial"], ["none", "formato non valido"])


def test_metrics_table_equal(env):
    """metrics_table / comparisons_table vs the loop of generation-eval cell 18."""
    gl = env.gl
    dec, claims = _fake_metrics_data(1)
    dec["outcome"] = dec["predicted"].where(dec["predicted"] != "invalid format")
    exp = dict(zip(dec.query_id, dec.expected))
    D = gm.decision_frame(dec[["generator", "query_id", "outcome"]], exp)
    FA = gm.per_answer_faithfulness(claims)
    T = gm.metrics_table(D, FA, B=200, seed=4)
    RD = D.rename(columns=IT).assign(sottoinsieme=D["query_id"].map(gl.subset_of))
    RF = gl.per_answer_faithfulness(claims.rename(columns=IT)); RF["sottoinsieme"] = RF["query_id"].map(gl.subset_of)
    ref = []
    for g in sorted(RD.generatore.unique()):
        for sub in ("tutte", "C", "fuori catalogo"):
            dd = RD[(RD["generatore"] == g) & ((RD["sottoinsieme"] == sub) | (sub == "tutte"))]
            ff = RF[(RF["generatore"] == g) & ((RF["sottoinsieme"] == sub) | (sub == "tutte"))]
            for m in gl.METRICS:
                ref.append((gl.metric_value(m, dd, ff), *gl.bootstrap_ci(m, dd, ff, B=200, seed=4)))
    assert [tuple(r) for r in T[["value", "ci_low", "ci_high"]].to_numpy()] == ref
    C = gm.comparisons_table(D, FA, B=200, seed=4)
    assert len(C) == 4 and np.allclose(C["p_holm"], holm(C["p"]))


class FakeClient:
    """Stand-in for anthropic.Anthropic: canned claims and verdicts, counts the calls."""

    def __init__(self):
        self.calls = 0
        self.messages = SimpleNamespace(create=self.create)

    def create(self, **params):
        self.calls += 1
        content = params["messages"][0]["content"]
        if isinstance(content, str):            # extraction
            answer = content.split("Assistant's answer:\n", 1)[1]
            labs = sorted(set(x for x in answer.split() if x.startswith("[P")))
            claims = [{"product": l.strip("[].,"), "claim": f"{l.strip('[].,')} is black", "kind": "visual"} for l in labs]
            claims.append({"product": "general", "claim": "the store sells leggings", "kind": "textual"})
            body = {"claims": claims}
        else:                                   # verification
            n = content[1]["text"].count("\n") - content[1]["text"].split("Statements")[0].count("\n")
            body = {"verdicts": [{"id": i, "label": "SUPPORTED" if i % 2 else "REFUTED", "source": "photo", "reason": "r"}
                                 for i in range(1, n + 1)]}
        return {"content": [{"type": "text", "text": json.dumps(body)}], "usage": {"input_tokens": 10, "output_tokens": 3}}


def test_judge_pipeline_equal(env, tmp_path):
    """extract_claims / verify_claims with a cache vs generation-eval cells 14 and 16 run with gen_lib."""
    gl, cat = env.gl, env.cat
    m = "claude-sonnet-5-5"
    ids = cat.ids
    ctx = {"C_001": ids[:5], "C_002": ids[5:10], "OOC_01": ids[10:15]}
    queries = {q: f"request {q}" for q in ctx}
    answers = {"C_001": "OUTCOME: recommend\nCITED: P1, P2\nTry [P1] or [P2].",
               "C_002": "OUTCOME: none\nCITED: none\nNothing.", "OOC_01": "OUTCOME: partial\nCITED: P3\nMaybe [P3]."}
    R = pd.DataFrame([{"generator": "gemma-3-12b", "query_id": q, **gp.parse(a)} for q, a in answers.items()])
    client = FakeClient()
    runner = gj.JudgeRunner(client, tmp_path, log=lambda s: None)
    A = gj.extract_claims(R, queries, ctx, gl.EXTRACT_INSTR, m, runner)
    A = gj.verify_claims(A, gl.VERIFY_INSTR, m, cat, runner)
    n_calls = client.calls
    assert n_calls == 3 + 3                     # 3 extractions, 3 (answer, product) verifications
    # the same with gen_lib and the notebook's loops, on the cached messages
    CE = {json.loads(l)["key"]: json.loads(l) for l in open(tmp_path / "cache_estrazione.jsonl")}
    CV = {json.loads(l)["key"]: json.loads(l) for l in open(tmp_path / "cache_verifica.jsonl")}
    rows = []
    for r in R.itertuples(index=False):
        k = gl.extract_key(m, queries[r.query_id], r.text) if str(r.text).strip() else None
        cited = set(f"P{x}" for x in str(r.cited_text).split(",") if x)
        for i, c in enumerate(gl.tool_input(CE[k]["message"]).get("claims", []), 1):
            lab = c["product"]
            pid = ctx[r.query_id][int(lab[1:]) - 1] if lab != "general" else None
            rows.append({"generator": r.generator, "query_id": r.query_id, "claim_id": i, "product": lab, "product_id": pid,
                         "cited": lab in cited, "claim": c["claim"], "kind": c["kind"]})
    ref = pd.DataFrame(rows)
    AP = ref[ref["product"] != "general"]
    ver = []
    for (g, q, lab), d in AP.groupby(["generator", "query_id", "product"], sort=False):
        claims = d.sort_values("claim_id")[["claim_id", "claim"]].to_dict("records")
        k = gl.verify_key(m, d["product_id"].iloc[0], claims)
        for c, v in zip(claims, gl.clean_verdicts(gl.tool_input(CV[k]["message"])["verdicts"], len(claims))):
            ver.append({"generator": g, "query_id": q, "claim_id": c["claim_id"], "label": v["label"], "source": v["source"], "reason": v["reason"]})
    ref = ref.merge(pd.DataFrame(ver), on=["generator", "query_id", "claim_id"], how="left")
    pd.testing.assert_frame_equal(A, ref)
    assert A["label"].notna().sum() == 3 and (A["product"] == "general").sum() == 3
    # a second run reads everything from the cache
    runner2 = gj.JudgeRunner(client, tmp_path, log=lambda s: None)
    A2 = gj.verify_claims(gj.extract_claims(R, queries, ctx, gl.EXTRACT_INSTR, m, runner2), gl.VERIFY_INSTR, m, cat, runner2)
    assert client.calls == n_calls
    pd.testing.assert_frame_equal(A, A2)
    # a cache found in another folder (e.g. the thesis' files) is copied into the work folder and reused
    other = tmp_path / "new"
    other.mkdir()
    runner3 = gj.JudgeRunner(client, other, log=lambda s: None)
    gj.extract_claims(R, queries, ctx, gl.EXTRACT_INSTR, m, runner3, extra_dirs=[tmp_path])
    assert client.calls == n_calls and (other / "cache_estrazione.jsonl").exists()


class FakeGenerator:
    def __init__(self):
        self.n = 0

    def generate(self, content):
        self.n += 1
        assert content[0]["text"].startswith("You are a shopping assistant")
        n_img = sum(c["type"] == "image" for c in content)
        return f"OUTCOME: partial\nCITED: P1\n[P1] fits ({n_img} images).", {
            "tokens_in": 100, "tokens_out": 10, "response_id": "", "effective_model": "fake", "status": "completed"}


def test_run_generation_resume(env, tmp_path):
    gl, cat = env.gl, env.cat
    ctx = {f"C_{i}": cat.ids[i:i + 5] for i in range(4)}
    queries = {q: f"request {q}" for q in ctx}
    cfg = {"kind": "gemma", "model": "google/gemma-3-12b-it", "max_new_tokens": 300}
    path, gen = tmp_path / "gen.csv", FakeGenerator()
    gg.run_generation(gen, "gemma-12b", cfg, gl.INSTRUCTIONS, "gen-v3", cat, ctx, queries, list(ctx)[:2], path)
    out = gg.run_generation(gen, "gemma-12b", cfg, gl.INSTRUCTIONS, "gen-v3", cat, ctx, queries, list(ctx), path)
    assert gen.n == 4 and list(out.index) == list(ctx)
    raw = pd.read_csv(path)
    assert list(raw.columns) == gg.COLUMNS and len(raw) == 4
    assert (out["prompt_sha"] == "707902ce20c6").all() and out.loc["C_2", "context"] == " ".join(ctx["C_2"])
    assert json.loads(out["parameters"].iloc[0]) == {"max_new_tokens": 300}
    assert "5 images" in out.loc["C_0", "answer"]
    with pytest.raises(AssertionError):
        gg.run_generation(gen, "gemma-12b", cfg, gl.INSTRUCTIONS + "x", "gen-v4", cat, ctx, queries, list(ctx), path)


def test_read_thesis_generations(tmp_path):
    """Both formats of the thesis files: generazioni_*.csv (Italian columns) and the pilot (no `generatore`)."""
    row = {"query_id": "C_1", "modello": "google/gemma-3-12b-it", "prompt_version": "gen-v3", "prompt_sha": "707902ce20c6",
           "contesto": "a b c d e", "risposta": "OUTCOME: none\nCITED: none\nNo."}
    pd.DataFrame([row]).to_csv(tmp_path / "pilot.csv", index=False)
    pd.DataFrame([{**row, "generatore": "gemma-12b"}]).to_csv(tmp_path / "gen.csv", index=False)
    a, b = gg.read_generations(tmp_path / "pilot.csv"), gg.read_generations(tmp_path / "gen.csv")
    assert a.loc[0, "generator"] == "gemma-3-12b" and b.loc[0, "generator"] == "gemma-12b"
    assert {"model", "context", "answer"} <= set(a.columns)


def test_openai_input(env):
    cat = env.cat
    content = gpr.build_content("instr", cat, cat.ids[:2], "q")
    msg = gg.OpenAIGenerator.to_input(content)
    parts = msg[0]["content"]
    assert [p["type"] for p in parts] == ["input_text" if c["type"] == "text" else "input_image" for c in content]
    assert parts[2]["image_url"].startswith("data:image/jpeg;base64,") and parts[2]["detail"] == "high"


def test_generation_config():
    cfg = load_config(ROOT / "configs" / "default.yaml")
    g = cfg.section("generation")
    assert g["prompt_version"] == "gen-v3" and g["context_size"] == gpr.K_CTX
    assert g["generators"]["gemma-12b"]["max_new_tokens"] == 300 and g["generators"]["gpt"]["model"] is None
    assert g["judge"]["model"] == "claude-sonnet-5-5" and g["judge"]["stats"] == {"B": 10000, "seed": 20261208}
