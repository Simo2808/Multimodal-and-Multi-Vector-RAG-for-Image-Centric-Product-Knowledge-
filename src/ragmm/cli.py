"""Command line: `ragmm <command> --config <yaml> [--set section.key=value ...]`.

Build:   build [--stages ...] | build-index | import-index | background | select | calibrate | build-ivf
         (each stage is skipped when up to date; --force redoes it)
Use:     search "text" [--image photo] | answer "text" [--image photo] [--generator name]
Batch:   generate --queries file.csv --out answers.csv
Eval:    evaluate-retrieval --queries file.csv --out dir [--judge]
         evaluate-generation --generations a.csv [b.csv] --queries file.csv --out dir [--judgments j.csv | --judge-contexts]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml


def _overrides(items) -> dict:
    """`a.b=value` (value parsed as YAML) -> nested dict."""
    out = {}
    for it in items or []:
        key, _, val = it.partition("=")
        d = out
        *parents, last = key.split(".")
        for p in parents:
            d = d.setdefault(p, {})
        d[last] = yaml.safe_load(val)
    return out


def _config(a):
    from .config import load_config
    return load_config(a.config, _overrides(a.set))


def _queries(a):
    from .evaluation.runs import read_queries
    return read_queries(a.queries, a.text_column, a.image_column, a.images_dir, a.id_column)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="ragmm", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a configuration value (repeatable)")
    sub = ap.add_subparsers(dest="command", required=True)

    def stage(name, help_):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--force", action="store_true")
        p.add_argument("--progress", action="store_true")
        return p
    b = stage("build", "all build stages (or --stages)")
    b.add_argument("--stages", nargs="+", default=None, choices=["index", "background", "selection", "calibration", "ivf"])
    for n, h in [("build-index", "records and vectors"), ("background", "generated background queries"),
                 ("select", "channel selection"), ("calibrate", "calibration statistics"), ("build-ivf", "IVF per channel")]:
        stage(n, h)
    i = stage("import-index", "use existing vectors as the index")
    i.add_argument("--emb", required=True)
    i.add_argument("--rec-prod")
    i.add_argument("--rec-type")

    for n in ("search", "answer"):
        p = sub.add_parser(n, help=f"{n} for one query")
        p.add_argument("text", nargs="?")
        p.add_argument("--image")
        p.add_argument("-k", type=int, default=10)
        if n == "search":
            p.add_argument("--no-rerank", action="store_true")
        else:
            p.add_argument("--generator")
        p.add_argument("--json", action="store_true")

    def qfile(p):
        p.add_argument("--queries", required=True)
        p.add_argument("--text-column", default="query")
        p.add_argument("--image-column")
        p.add_argument("--images-dir")
        p.add_argument("--id-column", default="query_id")
        p.add_argument("--progress", action="store_true")
    g = sub.add_parser("generate", help="answers for a file of text queries")
    qfile(g)
    g.add_argument("--out", required=True)
    g.add_argument("--generator")
    g.add_argument("--sample", default="")
    e = sub.add_parser("evaluate-retrieval", help="S3 / S4 metrics on a query file with seed products")
    qfile(e)
    e.add_argument("--out", required=True)
    e.add_argument("--seed-column", default="seed_id")
    e.add_argument("--ref-column")
    e.add_argument("--no-rerank", action="store_true")
    e.add_argument("--judge", action="store_true", help="VLM judge on the union of the top 10")
    v = sub.add_parser("evaluate-generation", help="generation metrics (Claude judge via the API)")
    qfile(v)
    v.add_argument("--generations", nargs="+", required=True)
    v.add_argument("--out", required=True)
    v.add_argument("--judgments", nargs="*")
    v.add_argument("--judge-contexts", action="store_true", help="grade the context products with the VLM judge")
    v.add_argument("--mode", choices=["sync", "batch"])
    return ap


def main(argv=None, **models) -> int:
    """`models`: objects to inject instead of loading the real models (tests): encoder, joint,
    bg_generate, reranker, generators, vlm_judge, client."""
    a = build_parser().parse_args(argv)
    cfg = _config(a)
    c = a.command
    if c in ("build", "build-index", "import-index", "background", "select", "calibrate", "build-ivf"):
        from .pipeline import STAGES, Builder
        b = Builder(cfg, encoder=models.get("encoder"), joint=models.get("joint"), bg_generate=models.get("bg_generate"),
                    force=a.force, progress=a.progress)
        if c == "import-index":
            b.import_index(a.emb, a.rec_prod, a.rec_type)
        else:
            one = {"build-index": "index", "background": "background", "select": "selection", "calibrate": "calibration", "build-ivf": "ivf"}
            b.build([one[c]] if c in one else (a.stages or STAGES))
        return 0

    from .pipeline import RetrievalPipeline
    pipe = RetrievalPipeline.from_config(cfg, encoder=models.get("encoder"), joint=models.get("joint"),
                                         reranker=models.get("reranker"), generators=models.get("generators"))
    if c in ("search", "answer"):
        if a.text is None and a.image is None:
            raise SystemExit("give a text, an --image, or both")
        if c == "search":
            out = pipe.search(a.text, a.image, a.k, rerank=not a.no_rerank)
            print(out.to_json(orient="records", indent=1) if a.json else out.to_string(index=False))
        else:
            out = pipe.answer(a.text, a.image, a.generator, free_retrieval_models=True)
            print(json.dumps(out, indent=1, default=str) if a.json else
                  f"{out['answer']}\n\n[outcome: {out['outcome']} | context: {', '.join(out['context'])}]")
        return 0

    df, texts, photos = _queries(a)
    if c == "generate":
        from .evaluation.runs import generate_answers
        if texts is None or photos is not None:
            raise SystemExit("generate takes text queries (a --text-column, no --image-column)")
        out = generate_answers(pipe, df, texts, a.out, a.generator, a.id_column, a.sample, a.progress)
        print(f"{len(out)} answers in {a.out}")
    elif c == "evaluate-retrieval":
        from .evaluation.runs import evaluate_retrieval
        judge = None
        if a.judge:
            from .evaluation.judges import VLMJudge
            judge = models.get("vlm_judge") or VLMJudge.from_config(cfg, pipe.catalog)
        out = evaluate_retrieval(pipe, df, texts, photos, a.seed_column, a.ref_column, a.id_column,
                                 not a.no_rerank, judge, a.out, a.progress)
        print(json.dumps({k: out[k] for k in ("n_queries", "with_seed", "seed", "judge")}, indent=1))
    elif c == "evaluate-generation":
        from .evaluation.runs import evaluate_generation
        vj = None
        if a.judge_contexts:
            from .evaluation.judges import VLMJudge
            vj = models.get("vlm_judge") or VLMJudge.from_config(cfg, pipe.catalog)
        client = models.get("client")
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        out = evaluate_generation(cfg, pipe.catalog, a.generations, dict(zip(df[a.id_column], texts)), a.out,
                                  a.judgments, vj, client, a.mode, a.progress)
        print(json.dumps(out["metrics"], indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
