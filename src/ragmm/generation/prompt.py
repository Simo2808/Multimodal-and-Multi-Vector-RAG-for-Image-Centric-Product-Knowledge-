"""Prompt of the generator: the instructions (gen-v3, from a prompt file), the product cards and
the neutral message (text and PIL images in one user message).

Source: gen_lib.py (constants, `first_words`, `sha12`, `product_card`, `load_img`, `build_content`,
`to_jpeg_b64`). Card word limits from generation-0 (the notebook that made the gen-v3 pilot):
150 / 60 / 40; gen_lib.py still has the gen-v1 limits 300 / 100 / 60.
The judge of the generation sees the same cards as the generator.
"""
from __future__ import annotations

import base64
import hashlib
import io
from typing import Sequence

from ..catalog import Catalog
from ..channels import as_text, clean_text, details_text

K_CTX = 5                               # products in the context
W_DESC, W_FEAT, W_DET = 150, 60, 40     # maximum words per card field (gen-v3 pilot; gen-v1: 300, 100, 60)
IMG_SIDE = 896                          # longer side of the images (generator and judge)
MAX_WORDS = 120
LABELS = ("recommend", "partial", "none")
GRADE_TO_LABEL = {2: "recommend", 1: "partial", 0: "none"}

first_words = lambda t, n: " ".join(str(t).split()[:n])
sha12 = lambda s: hashlib.sha256(str(s).encode()).hexdigest()[:12]


def product_of(catalog: Catalog, pid: str) -> dict:
    """The product with id `pid` (an id -> product map is kept on the catalog after the first call).

    Source: gen_lib.py (`product`)."""
    by_id = getattr(catalog, "_by_id", None)
    if by_id is None:
        by_id = {catalog.get(p, "id"): p for p in catalog.products}
        catalog._by_id = by_id
    return by_id[pid]


def product_card(catalog: Catalog, p: dict, words: dict | None = None) -> str:
    """`words`: maximum words of description, features, details (default: the module limits).

    Source: gen_lib.py (`product_card`)."""
    w = {"description": W_DESC, "features": W_FEAT, "details": W_DET, **(words or {})}
    fields = [("Title", " ".join(as_text(catalog.get(p, "title")).split())),
              ("Category", " > ".join((catalog.get(p, "categories") or [])[1:])),
              ("Description", first_words(clean_text(catalog.get(p, "description")), w["description"])),
              ("Features", first_words(clean_text(catalog.get(p, "features")), w["features"])),
              ("Details", first_words(details_text(catalog.get(p, "details")), w["details"]))]
    return "\n".join(f"{k}: {v}" for k, v in fields if v.strip())


def load_img(catalog: Catalog, p: dict, side: int = IMG_SIDE):
    """Source: gen_lib.py (`load_img`)."""
    from PIL import Image
    im = Image.open(catalog.image_path(p)).convert("RGB")
    im.thumbnail((side, side))
    return im


def build_content(instructions: str, catalog: Catalog, context: Sequence[str], query: str, ref_image=None,
                  words: dict | None = None) -> list[dict]:
    """Neutral message: instructions -> [P1]..[P5] with image and card -> customer request.

    `context`: product ids. Source: gen_lib.py (`build_content`).
    """
    c = [{"type": "text", "text": instructions + "\n\nProducts:"}]
    for k, pid in enumerate(context, 1):
        p = product_of(catalog, pid)
        c += [{"type": "text", "text": f"\n[P{k}]"}, {"type": "image", "image": load_img(catalog, p)},
              {"type": "text", "text": product_card(catalog, p, words)}]
    if ref_image is not None:
        c += [{"type": "text", "text": "\nCustomer's reference photo:"}, {"type": "image", "image": ref_image}]
    c.append({"type": "text", "text": f"\nCustomer request: {query}"})
    return c


def to_jpeg_b64(img, quality: int = 90) -> str:
    """Source: gen_lib.py (`to_jpeg_b64`)."""
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode()
