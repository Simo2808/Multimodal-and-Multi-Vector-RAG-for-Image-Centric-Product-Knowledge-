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
