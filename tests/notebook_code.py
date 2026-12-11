"""Run code taken verbatim from a thesis notebook, for equivalence tests."""
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SET_C = ROOT / "experiments/05_confirmation_and_reranker/baselne-sistemi-test-c.ipynb"


def cell_source(notebook: Path, index: int) -> str:
    return "".join(json.loads(notebook.read_text(encoding="utf-8"))["cells"][index]["source"])


def notebook_records(products):
    """Records built by cell 9 of the set C notebook (with `_s` from cell 8) on `products`."""
    cell8 = cell_source(SET_C, 8)
    s_def = cell8[cell8.index("def _s(x):"):].split("\n\n")[0]
    ns = {"np": np, "re": re, "products": products}
    exec(s_def, ns)
    cell9 = cell_source(SET_C, 9)
    exec(cell9[:cell9.index("TEXT_TYPES")], ns)  # stop before the prints
    return ns["records"], ns["rec_prod"], ns["rec_type"]


ABLATION = ROOT / "experiments/04_channels_calibration_fusion/ablation-tipi.ipynb"


def notebook_index(model, products, records, rec_prod, rec_type, images_dir, workdir):
    """Vectors built by cell 10 of ablation-tipi (encoding branch) with `model`.

    The Kaggle folders are replaced by temporary ones; the final zip/display lines are skipped.
    """
    from PIL import Image
    src = cell_source(ABLATION, 10)
    src = src.replace('Path("/kaggle/input")', f'Path(r"{workdir}/input")')
    src = src.replace('Path("/kaggle/working/emb_cache_v3")', f'Path(r"{workdir}/emb_cache_v3")')
    src = src[:src.index("    import shutil")]  # stop after the np.save lines
    (Path(workdir) / "input").mkdir(parents=True, exist_ok=True)
    ns = {"np": np, "Path": Path, "Image": Image, "tqdm": lambda x: x, "model": model,
          "products": products, "records": records, "rec_prod": rec_prod, "rec_type": rec_type,
          "img_path": lambda p: Path(images_dir) / Path(p["image_path"]).name}
    exec(src, ns)
    return ns["emb"]


def notebook_systems(products, rec_prod, rec_type):
    """Namespace of cell 15 of the set C notebook: `product_scores`, `systems`, `seed_ranks`, ..."""
    ns = {"np": np, "products": products, "rec_prod": rec_prod, "rec_type": rec_type}
    exec(cell_source(SET_C, 15), ns)
    return ns


def notebook_doc_text(products, pid):
    """Text of `doc_of` (set C notebook, cell 25) for product `pid`, without opening the image."""
    src = cell_source(SET_C, 25)
    fn = src[src.index("DOC_CACHE = {}"):src.index("@torch.no_grad()")]
    cell9 = cell_source(SET_C, 9)
    clean = cell9[cell9.index("def clean_text"):cell9.index("def details_text")]
    cell8 = cell_source(SET_C, 8)
    s_def = cell8[cell8.index("def _s(x):"):].split("\n\n")[0]

    class _Img:
        def convert(self, mode):
            return None
    ns = {"re": re, "DOC_DESC_WORDS": 300, "id_to_product": {p["parent_asin"]: p for p in products},
          "Image": type("I", (), {"open": staticmethod(lambda path: _Img())}), "img_path": lambda p: None}
    exec(s_def, ns); exec(clean, ns); exec(fn, ns)
    return ns["doc_of"](pid)[0]


def notebook_rerank(cand, rr, k):
    """The reordering expression of cell 31 of the set C notebook."""
    src = cell_source(SET_C, 31)
    expr = src[src.index("sorted(CAND[q][:k]"):src.index(" for q in qids}")]
    return eval(expr, {"CAND": {"q": cand}, "RR": {("q", p): v for p, v in rr.items()}, "q": "q", "k": k})


MIXED = ROOT / "experiments/06_image_and_mixed_queries/query-miste-testing.ipynb"


def _block(src, start, end):
    return src[src.index(start):src.index(end)]


def notebook_joint(embedder, qimg, texts_files, instr):
    """`joint` of query-miste-testing cell 11 with `embedder`; `texts_files` = (files, texts)."""
    import contextlib
    import types
    src = cell_source(MIXED, 11)
    code = _block(src, "def enc_official", "chk = TEST.head(8)")
    torch = types.SimpleNamespace(no_grad=contextlib.nullcontext)
    ns = {"np": np, "embedder": embedder, "tqdm": lambda x, **k: x, "torch": torch, "qimg": qimg, "QUERY_INSTR": instr}
    exec(code, ns)
    files, texts = texts_files
    return ns["enc_official"]([{"image": qimg(f), "text": t, "instruction": instr} for f, t in zip(files, texts)])


def notebook_calib(emb, rec_prod, rec_type, n_products, Q, own):
    """`calib(Q, own)` of query-miste-testing cell 13 (with `product_scores` of cell 7)."""
    c7 = cell_source(MIXED, 7)
    ps = _block(c7, "def product_scores", "ar = np.arange(P)")
    c13 = cell_source(MIXED, 13)
    calib = _block(c13, "def calib", "STATS = ")
    ns = {"np": np, "emb": emb, "rec_prod": rec_prod, "rec_type": rec_type, "P": n_products,
          "TYPES3": ["image", "title", "desc"]}
    exec(ps, ns); exec(calib, ns)
    return ns["calib"](Q, own)


def notebook_reranked_order(cand, rr):
    """The order of `reranked_ranks` (query-miste-testing cell 19): all candidates by logit."""
    return sorted(cand, key=lambda p: -rr[p])


def notebook_mixed_metrics():
    """`ranks_of` (cell 7, with `ar`) and `metrics_from_ranks` (cell 15) of query-miste-testing."""
    c7 = cell_source(MIXED, 7)
    ranks = _block(c7, "ar = np.arange(P)", 'print(P, "prodotti')
    c15 = cell_source(MIXED, 15)
    metr = _block(c15, "def metrics_from_ranks", "RANK = {s:")
    return ranks, metr


def mixed_metric_functions(n_products):
    ranks, metr = notebook_mixed_metrics()
    ns = {"np": np, "P": n_products}
    exec(ranks, ns); exec(metr, ns)
    return ns["ranks_of"], ns["metrics_from_ranks"]


TEST_C = ROOT / "experiments/05_confirmation_and_reranker/test-c.ipynb"
BG_M = ROOT / "experiments/06_image_and_mixed_queries/query-sfondo-img-txt.ipynb"


def notebook_testc_texts():
    """EXAMPLES, PROMPT_RICORDO, PROMPT_BISOGNO, FORM_TXT, LEN_RANGE, audience_txt of test-c cell 11."""
    import hashlib as _h
    ns = {"json": json, "hashlib": _h, "print": lambda *a, **k: None, "PERSONAS": [], "SITUATIONS": {}, "SEASONS": []}
    exec(cell_source(TEST_C, 11), ns)
    return ns


def notebook_testc_quota(spec, n, seed):
    src = cell_source(TEST_C, 7)
    ns = {"np": np, "rng": np.random.default_rng(seed)}
    exec(_block(src, "def quota", "FORM_Q ="), ns)
    return ns["quota"](spec, n)


def notebook_testc_check(products, len_range, accepted, existing):
    """`check`, `clean_line`, `words` of test-c cell 13 over `products`."""
    src = cell_source(TEST_C, 13)
    c8 = cell_source(SET_C, 8)
    s_def = c8[c8.index("def _s(x):"):].split("\n\n")[0]
    c9 = cell_source(SET_C, 9)
    ns = {"re": re, "LEN_RANGE": len_range, "id_to_product": {p["parent_asin"]: p for p in products},
          "EXISTING_QUERIES": existing}
    exec(s_def, ns); exec(_block(c9, "def clean_text", "def details_text"), ns)
    exec(_block(src, "words = lambda", "def content_of"), ns)
    ns["ACCEPTED"].extend(accepted)
    return ns


def notebook_bg_text_functions(products):
    """`brand_words`, `clean_completion`, `check`, `words` of query-sfondo-img-txt cell 17 (no model)."""
    src = cell_source(BG_M, 17)
    c8 = cell_source(SET_C, 8)
    s_def = c8[c8.index("def _s(x):"):].split("\n\n")[0]
    ns = {"re": re, "products": products, "MIN_W": 4, "MAX_W": 20}
    exec(s_def, ns)
    exec(_block(src, "GENERIC = {", "def small"), ns)
    exec(_block(src, "def clean_completion", "GEN_PATH ="), ns)
    return ns


def notebook_pairs(products, main_hash, excluded_pairs_csv, tfidf_thr, hash_thr, seed, max_per_group):
    """PAIRS (cell 11) and ORDERED (cell 13) of query-sfondo-img-txt, with every product allowed as R
    (the secondary-photo condition `has_ref` replaced by all True: the query photo is now the main one)."""
    import pandas as pd
    from sklearn.feature_extraction.text import TfidfVectorizer
    c8 = cell_source(SET_C, 8)
    s_def = c8[c8.index("def _s(x):"):].split("\n\n")[0]
    P = len(products)
    ns = {"np": np, "pd": pd, "TfidfVectorizer": TfidfVectorizer, "products": products, "P": P,
          "pid_arr": np.array([p["parent_asin"] for p in products]), "MAIN_HASH": main_hash,
          "REF": pd.DataFrame({"idx": np.arange(P)}), "find": lambda name: excluded_pairs_csv,
          "TFIDF_THR": tfidf_thr, "HASH_THR": hash_thr, "SEED": seed, "MAX_PAIRS_PER_GROUP": max_per_group,
          "display": lambda *a, **k: None, "print": lambda *a, **k: None}
    exec(s_def, ns)
    exec(cell_source(BG_M, 11), ns)
    c13 = cell_source(BG_M, 13)
    exec(c13[:c13.index('ORDERED["r_id"]')], ns)
    return ns["PAIRS"], ns["ORDERED"]


def notebook_targets(avail, n):
    src = cell_source(BG_M, 15)
    code = _block(src, "TARGET, left, gs", "print(\"coppie utilizzabili")
    ns = {"avail": avail, "N_BG": n}
    exec(code, ns)
    return ns["TARGET"]


def notebook_eval_functions(B=10000, seed=20261109):
    """`make_rs`, `paired`, `holm` (cell 39) and `boot_ci` (cell 43) of the set C notebook."""
    ns = {"np": np, "B": B, "STAT_SEED": seed}
    c39 = cell_source(SET_C, 39)
    exec(_block(c39, "def make_rs", "RS = {"), ns)
    exec(_block(c39, "def paired", "jd = lambda"), ns)
    c43 = cell_source(SET_C, 43)
    exec(_block(c43, "def boot_ci", "STEP_M ="), ns)
    return ns


def notebook_judge_metrics(TOP, GAIN, GRADE, qids, systems, top_k=10):
    """`pool` and `per_query` of cell 37 of the set C notebook, for every system."""
    import pandas as pd
    c37 = cell_source(SET_C, 37)
    ns = {"np": np, "pd": pd, "TOP": TOP, "GAIN": GAIN, "GRADE": GRADE, "qids": qids, "SYSTEMS": systems, "TOP_K": top_k}
    exec(_block(c37, "def dcg", "PQ = {s: per_query"), ns)
    return {s: ns["per_query"](s) for s in systems}


def notebook_judge_fields(products, pid):
    """`judge_fields` of cell 35 of the set C notebook."""
    c35 = cell_source(SET_C, 35)
    c8 = cell_source(SET_C, 8)
    s_def = c8[c8.index("def _s(x):"):].split("\n\n")[0]
    c9 = cell_source(SET_C, 9)
    ns = {"re": re, "id_to_product": {p["parent_asin"]: p for p in products}}
    exec(s_def, ns); exec(_block(c9, "def clean_text", "def details_text"), ns)
    exec(_block(c35, "def judge_fields", "new_rows = []"), ns)
    return ns["judge_fields"](pid)
