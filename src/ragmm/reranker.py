"""S4: Qwen3-VL-Reranker-2B on the top K candidates of S3.

- Model: the official `Qwen3VLReranker` class, imported from a local clone of
  https://github.com/QwenLM/Qwen3-VL-Embedding (`src/models/qwen3_vl_reranker.py`), fp16,
  `max_pixels = 512 * 28 * 28`; fields returned as lists are turned into tensors (newer
  `transformers`, no effect on the scores); one pair at a time (no padding across pairs).
- Document: the product's main photo + "Title: <title>" + "\\nDescription: <first 300 words of the
  cleaned description>" (the description line only if not empty).
- Score: the logit, i.e. `score_linear` of the last hidden state (before the sigmoid).
- Reranking: the first K candidates of S3 sorted by decreasing logit (stable sort: equal logits
  keep the S3 order), followed by the rest of the S3 list unchanged.

Queries with a photo (M-RR): photo (resized to 448 px, as in the first stage) + text, with the
mixed-query instruction; a photo-only query gets the fixed text "products like this one".

Sources: baselne-sistemi-test-c, cells 2 (settings), 25 (model, `doc_of`, `rerank_logit`), 31
(reordering); same settings in exp-4-reranker, query-con-immagini and query-miste-testing;
query-miste-testing cells 2 (mixed instruction), 17 (`rerank_logit` with `query_image`), 19
(`reranked_ranks`: the 50 candidates sorted by logit).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Sequence

from .catalog import Catalog
from .channels import clean_text, whitespace_text

DEFAULTS = {
    "model": "Qwen/Qwen3-VL-Reranker-2B",
    "repo_dir": "Qwen3-VL-Embedding",      # local clone of QwenLM/Qwen3-VL-Embedding
    "dtype": "float16",
    "max_pixels": 512 * 28 * 28,
    "top_k": 50,
    "doc_desc_words": 300,
    "instruction": "Retrieve products relevant to the query.",
    # queries with a photo (photo + text, and photo only with the fixed text)
    "instruction_mixed": ("Given a reference product image and a requested modification, "
                          "retrieve the product that matches the reference image after applying the modification."),
    "photo_only_text": "products like this one",
}


def document_text(catalog: Catalog, p: dict, desc_words: int = 300) -> str:
    """Text part of the reranker document. Source: baselne-sistemi-test-c, cell 25 (`doc_of`)."""
    title = whitespace_text(catalog.get(p, "title"))
    desc = " ".join(clean_text(catalog.get(p, "description")).split()[:desc_words])
    return f"Title: {title}" + (f"\nDescription: {desc}" if desc else "")


def rerank_order(candidates: Sequence, logits: Sequence[float], k: int) -> list:
    """First `k` candidates by decreasing logit (stable), then the remaining ones unchanged.

    `logits[i]` is the logit of `candidates[i]` (only the first `k` are used).
    Source: baselne-sistemi-test-c, cell 31 (`sorted(CAND[q][:k], key=lambda p: -RR[(q, p)]) + CAND[q][k:]`).
    """
    lg = {c: float(l) for c, l in zip(candidates[:k], logits[:k])}
    return sorted(candidates[:k], key=lambda c: -lg[c]) + list(candidates[k:])


class Reranker:
    """Logits from the official class; `logit_fn(query_text, query_image, doc_text, doc_image)`
    can replace the model (tests)."""

    def __init__(self, catalog: Catalog, logit_fn: Callable | None = None, root: Path | None = None, **settings):
        self.catalog = catalog
        self.settings = {**DEFAULTS, **{k: v for k, v in settings.items() if v is not None}}
        self.root = Path(root) if root else Path.cwd()
        self._logit_fn = logit_fn
        self._docs = {}

    @classmethod
    def from_config(cls, cfg, catalog: Catalog, logit_fn: Callable | None = None) -> "Reranker":
        return cls(catalog, logit_fn, cfg.root, **cfg.section("reranker"))

    def _load(self) -> Callable:
        """Source: baselne-sistemi-test-c, cell 25."""
        repo = Path(self.settings["repo_dir"])
        repo = repo if repo.is_absolute() else self.root / repo
        path = repo / "src/models/qwen3_vl_reranker.py"
        if not path.is_file():
            raise FileNotFoundError(f"{path} not found: clone https://github.com/QwenLM/Qwen3-VL-Embedding "
                                    f"and set reranker.repo_dir")
        import importlib.util

        import numpy as np
        import torch
        spec = importlib.util.spec_from_file_location("qwen3_vl_reranker", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        rr = mod.Qwen3VLReranker(self.settings["model"], max_pixels=self.settings["max_pixels"],
                                 torch_dtype=getattr(torch, self.settings["dtype"]))
        tokenize_orig = rr.tokenize

        def tokenize_tensors(pairs, **kw):
            x = tokenize_orig(pairs, **kw)
            assert len(pairs) == 1  # one pair at a time: no padding across rows
            for k, v in list(x.items()):
                if not torch.is_tensor(v):
                    x[k] = torch.as_tensor(np.asarray(v))
            if "mm_token_type_ids" in x:
                assert x["mm_token_type_ids"].shape == x["input_ids"].shape
            return x
        rr.tokenize = tokenize_tensors
        self.rr = rr
        instruction = self.settings["instruction"]

        @torch.no_grad()
        def logit(query_text, query_image, doc_text, doc_image, instruction=instruction):
            q = {k: v for k, v in (("query_text", query_text), ("query_image", query_image)) if v is not None}
            pair = rr.format_mm_instruction(**q, doc_text=doc_text, doc_image=doc_image, instruction=instruction)
            inputs = rr.tokenize([pair]).to(rr.model.device)
            h = rr.model(**inputs).last_hidden_state[:, -1]
            return float(rr.score_linear(h).float().squeeze())
        return logit

    def document(self, i: int):
        """(text, RGB image) of product `i`, cached. Source: cell 25 (`doc_of`)."""
        if i not in self._docs:
            from PIL import Image
            p = self.catalog.products[i]
            self._docs[i] = (document_text(self.catalog, p, self.settings["doc_desc_words"]),
                             Image.open(self.catalog.image_path(p)).convert("RGB"))
        return self._docs[i]

    def logit(self, i: int, query_text: str | None = None, query_image=None, **kw) -> float:
        """Logit of product `i` for a text query, a photo, or both."""
        if self._logit_fn is None:
            self._logit_fn = self._load()
        text, image = self.document(i)
        return self._logit_fn(query_text, query_image, text, image, **kw)

    def rerank(self, candidates: Sequence[int], query_text: str | None = None, query_image=None,
               k: int | None = None, **kw):
        """(new order, logits of the first k) for one query; `candidates` in S3 order."""
        k = self.settings["top_k"] if k is None else k
        logits = [self.logit(i, query_text, query_image, **kw) for i in candidates[:k]]
        return rerank_order(list(candidates), logits, k), logits

    def rerank_photo(self, candidates: Sequence[int], photo, text: str | None = None,
                     k: int | None = None, image_side: int = 448):
        """M-RR for a photo + text query (photo only if `text` is None: fixed text).

        Source: query-miste-testing, cells 9 (`qimg`), 17 and 19.
        """
        from .encoders import load_image
        img = load_image(photo, image_side) if isinstance(photo, (str, Path)) else photo
        text = self.settings["photo_only_text"] if text is None else text
        return self.rerank(candidates, query_text=text, query_image=img, k=k,
                           instruction=self.settings["instruction_mixed"])
