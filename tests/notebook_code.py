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
