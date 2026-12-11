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
