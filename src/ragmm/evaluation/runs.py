"""Evaluation runs on a query file, through the pipeline.

- `evaluate_retrieval`: S3 and S4 on queries with a seed product (text, photo or photo + text):
  R@1, R@10, R@50, nDCG@5, MRR (cut at 100) from the rank of the seed in the first 100 (S4: the
  first `top_k` reranked, the rest in S3 order), so no query × product matrix is needed; share of
  queries whose reference photo's product comes first (`ref_column`); paired comparison S4 − S3
  (bootstrap interval, permutation p, Holm); optionally the VLM judge on the union of the top 10
  and its metrics.
- `generate_answers`: the generator on the S4 context of each text query (`generations.csv`).
- `evaluate_generation`: format checks, decision F1 macro (expected outcome from the VLM judge's
  grades of the context products), claims extracted and verified by the Claude judge, metric
  table with intervals and paired comparisons between generators.

Sources: the metric and statistics functions of steps 8-9 (baselne-sistemi-test-c cells 15, 37,
39; query-miste-testing cell 15; generation-eval cells 10-18); this module only runs them.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics import JUDGE_METRICS, judge_metrics, judge_pool_ideal, rank_metrics
from .stats import holm, make_resamples, outcome, paired

TOP = 100          # MRR is cut at 100: ranks beyond are not needed


def _rank_in(lists, gold) -> np.ndarray:
    """1-based position of `gold[i]` in `lists[i]`, inf if absent (or no gold)."""
    out = np.full(len(gold), np.inf)
    for i, (L, g) in enumerate(zip(lists, gold)):
        if g >= 0:
            w = np.where(np.asarray(L) == g)[0]
            if len(w):
                out[i] = w[0] + 1
    return out


def read_queries(path, text_column="query", image_column=None, images_dir=None, id_column="query_id"):
    """(DataFrame, texts or None, photos or None) of a query file."""
    df = pd.read_csv(path, dtype=str, keep_default_na=False)
    if id_column not in df.columns:
        df[id_column] = [f"q{i:05d}" for i in range(len(df))]
    texts = list(df[text_column]) if text_column and text_column in df.columns else None
    photos = None
    if image_column:
        base = Path(images_dir) if images_dir else Path(path).parent
        photos = [base / f for f in df[image_column]]
    return df, texts, photos


def evaluate_retrieval(pipe, df: pd.DataFrame, texts=None, photos=None, seed_column="seed_id", ref_column=None,
                       id_column="query_id", rerank: bool = True, judge=None, out_dir=None, progress: bool = False) -> dict:
    """Seed metrics of S3 and S4 (and judge metrics with `judge`, a `VLMJudge`); writes the per-query
    table, the top lists and the summary to `out_dir`."""
    from .judges import judge_pairs, judgment_pool
    if out_dir:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
    cat = pipe.catalog
    idx_of = {p: i for i, p in enumerate(cat.ids)}
    gold = np.array([idx_of.get(s, -1) for s in df[seed_column]]) if seed_column in df.columns else np.full(len(df), -1)
    k = int(pipe.cfg.section("reranker").get("top_k", 50))
    Q, kind = pipe.encode(texts, photos)
    idx, _ = pipe.retriever.search(Q, TOP, kind)
    lists = {"S3": [[int(c) for c in row if c >= 0] for row in idx]}
    if rerank:
        it = range(len(df))
        if progress:
            from tqdm.auto import tqdm
            it = tqdm(it, desc="S4")
        lists["S4"] = []
        ckpt = Path(out_dir) / "s4_orders.jsonl" if out_dir else None      # resumes an interrupted S4 run
        done = {}
        if ckpt is not None and ckpt.exists():
            done = {e["query_id"]: e["order"] for e in map(json.loads, ckpt.read_text(encoding="utf-8").splitlines()) if e}
        for i in it:
            q = str(df[id_column].iloc[i])
            if q in done and done[q][:k] and sorted(done[q]) == sorted(lists["S3"][i][:k]):
                order = done[q]
            else:
                order, _ = pipe.rerank(lists["S3"][i][:k], None if texts is None else texts[i], None if photos is None else photos[i])
                if ckpt is not None:
                    with open(ckpt, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"query_id": q, "order": [int(x) for x in order]}) + "\n")
            lists["S4"].append(list(order) + lists["S3"][i][k:])
    has = gold >= 0
    ranks = {s: _rank_in(L, gold) for s, L in lists.items()}
    per_q = pd.DataFrame({id_column: df[id_column]})
    summary, comparisons = {}, []
    for s, r in ranks.items():
        m = rank_metrics(r[has])
        summary[s] = {k_: round(100 * float(v.mean()), 2) for k_, v in m.items()}
        per_q[f"rank_{s}"] = r
        if ref_column and ref_column in df.columns:
            ref = np.array([idx_of.get(x, -1) for x in df[ref_column]])
            summary[s]["reference first %"] = round(100 * float((_rank_in(lists[s], ref) <= 1)[ref >= 0].mean()), 2)
    st = pipe.cfg.section("evaluation").get("stats") or {}
    if "S4" in ranks and has.sum() > 1:
        rs = make_resamples(int(has.sum()), int(st.get("B", 10000)), int(st.get("seed", 20261109)))
        m4, m3 = rank_metrics(ranks["S4"][has]), rank_metrics(ranks["S3"][has])
        rows = [{"comparison": "S4 - S3", "metric": k_, **paired(100 * (m4[k_] - m3[k_]), rs)} for k_ in m4]
        ph = holm([r["p"] for r in rows])
        for r, p in zip(rows, ph):
            r["p_holm"] = p
        oc = outcome([r["diff"] for r in rows], ph, float(st.get("alpha", 0.05)))
        comparisons = [{**r, "outcome": o} for r, o in zip(rows, oc)]
    top10 = int(pipe.cfg.section("evaluation").get("top_k", 10))
    qids = list(df[id_column])
    tops = {s: {q: [cat.ids[i] for i in L[:top10]] for q, L in zip(qids, lists_s)} for s, lists_s in lists.items()}
    judge_summary = {}
    if judge is not None:
        qtext = dict(zip(qids, texts if texts is not None else [pipe.cfg.section("reranker").get("photo_only_text")] * len(qids)))
        path = Path(out_dir or ".") / "judgments.csv"
        J = judge_pairs(judge, judgment_pool(tops, qids), qtext, path, progress)
        gain = {(r.query_id, r.product_id): float(r.expected_score) for r in J.itertuples(index=False)}
        grade = {(r.query_id, r.product_id): int(r.grade) for r in J.itertuples(index=False)}
        pool = judge_pool_ideal(tops, gain, qids, top10)
        for s in tops:
            jm = judge_metrics(tops[s], gain, grade, pool, qids, top10)
            judge_summary[s] = {m_: round(float(jm[m_].mean()), 4) for m_ in JUDGE_METRICS}
            for m_ in JUDGE_METRICS:
                per_q[f"{m_} {s}"] = jm[m_].values
    out = {"n_queries": int(len(df)), "with_seed": int(has.sum()), "kind": kind, "seed": summary,
           "comparisons": comparisons, "judge": judge_summary}
    if out_dir:
        d = Path(out_dir)
        d.mkdir(parents=True, exist_ok=True)
        per_q.to_csv(d / "per_query.csv", index=False)
        pd.DataFrame([{"query_id": q, "system": s, "rank": r + 1, "product_id": p}
                      for s in tops for q in qids for r, p in enumerate(tops[s][q])]).to_csv(d / "top10.csv", index=False)
        (d / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out


def generate_answers(pipe, df: pd.DataFrame, texts, path, generator: str | None = None, id_column="query_id",
                     sample: str = "", progress: bool = False) -> pd.DataFrame:
    """Answers of the generator on the S4 context of each text query; resumes `path`."""
    from ..generation.generators import read_generations, run_generation
    g = pipe.cfg.section("generation")
    qids = list(df[id_column])
    queries = dict(zip(qids, texts))
    done = set(read_generations(path)["query_id"]) if Path(path).exists() else set()
    todo = [q for q in qids if q not in done]
    contexts = {}
    if todo:
        k = int(g.get("context_size", 5))
        idx, _ = pipe.candidates([queries[q] for q in todo])
        for q, row in zip(todo, idx):
            order, _ = pipe.rerank([int(c) for c in row if c >= 0], queries[q])
            contexts[q] = [pipe.catalog.ids[i] for i in order[:k]]
    if done:
        prev = read_generations(path)
        contexts |= dict(zip(prev["query_id"], prev["context"].str.split()))
    pipe.release("encoder", "joint", "reranker")             # GPU memory for the generator
    name, gen = pipe.generator(generator)
    return run_generation(gen, name, g["generators"][name], pipe.cfg.prompt("generation").text, g.get("prompt_version", ""),
                          pipe.catalog, contexts, queries, qids, path, sample, progress, words=g.get("card_words"))


def evaluate_generation(cfg, catalog, generations, queries: dict, out_dir, judgments=None, vlm_judge=None,
                        client=None, mode: str | None = None, progress: bool = False) -> dict:
    """Generation metrics. `generations`: one or more generation files (one per generator);
    `judgments`: VLM judge grades of the context products (CSV files) for the expected outcome, or
    `vlm_judge` to judge them now; `client`: `anthropic.Anthropic()` (or a stand-in) for the Claude judge."""
    from ..generation.context import expected_outcomes, grades_from_files
    from ..generation.generators import read_generations
    from ..generation.parse import FORMAT_CHECKS, parse
    from .generation_judge import JudgeRunner, extract_claims, verify_claims
    from .generation_metrics import comparisons_table, decision_frame, metrics_table, per_answer_faithfulness
    from .judges import judge_pairs
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)
    G = pd.concat([read_generations(f) for f in generations], ignore_index=True).drop_duplicates(["generator", "query_id"])
    ctx = {q: c.split() for q, c in zip(G["query_id"], G["context"])}
    R = pd.concat([G[["generator", "query_id"]].reset_index(drop=True), pd.DataFrame([parse(a) for a in G["answer"]])], axis=1)
    files = [Path(f) for f in (judgments or [])]
    if vlm_judge is not None:
        pairs = sorted({(q, p) for q, ps in ctx.items() for p in ps})
        judge_pairs(vlm_judge, pairs, queries, d / "judgments_context.csv", progress)
        files.append(d / "judgments_context.csv")
    exp = expected_outcomes(ctx, grades_from_files(files))[0] if files else {}
    D = decision_frame(R, exp)
    jg = cfg.section("generation").get("judge") or {}
    runner = JudgeRunner(client, d, mode or jg.get("mode", "sync"), jg.get("extra"))
    words = cfg.section("generation").get("card_words")
    A = extract_claims(R, queries, ctx, cfg.prompt("judge_gen_extract").text, jg["model"], runner)
    A = verify_claims(A, cfg.prompt("judge_gen_verify").text, jg["model"], catalog, runner, words=words)
    FA = per_answer_faithfulness(A[A["product"] != "general"].dropna(subset=["label"]))
    B, seed = int((jg.get("stats") or {}).get("B", 10000)), int((jg.get("stats") or {}).get("seed", 20261208))
    T = metrics_table(D, FA, B=B, seed=seed)
    C = comparisons_table(D, FA, B=B, seed=seed) if R["generator"].nunique() > 1 else pd.DataFrame()
    fmt = R.groupby("generator")[FORMAT_CHECKS].mean().round(4)
    R.to_csv(d / "answers_parsed.csv", index=False)
    A.to_csv(d / "claims.csv", index=False)
    T.to_csv(d / "metrics.csv", index=False)
    if len(C):
        C.to_csv(d / "comparisons.csv", index=False)
    out = {"answers": int(len(R)), "with_expected_outcome": int(len(D)), "format": fmt.to_dict(orient="index"),
           "metrics": T.to_dict(orient="records")}
    (d / "summary.json").write_text(json.dumps(out, indent=1, default=float), encoding="utf-8")
    return out
