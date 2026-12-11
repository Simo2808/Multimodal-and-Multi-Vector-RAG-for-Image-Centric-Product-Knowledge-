"""Encoders: Qwen3-VL-Embedding-2B through sentence-transformers.

`STEncoder` encodes catalog records (text and image), text queries (with the query
instruction) and photos, exactly as the thesis notebooks call the model. `JointEncoder` encodes
a photo and a text together in one vector with the official `Qwen3VLEmbedder` class (M-joint);
a photo-only query is a photo with the fixed text `photo_only_text` ("products like this one").

Sources:
- model loading: ablation-tipi, cell 8 (`SentenceTransformer(name, device, model_kwargs={"torch_dtype": float16})`);
- catalog records: ablation-tipi, cell 10 (`load_img`, `put`): texts in batches of 32, then images
  in batches of 16, `encode(batch, batch_size=len(batch), normalize_embeddings=True,
  convert_to_numpy=True)` as float32, no prompt;
- text queries: baselne-sistemi-test-c, cell 13 (`encode(texts, prompt=QUERY_INSTR, batch_size=32,
  normalize_embeddings=True, convert_to_numpy=True)` as float32);
- photos: query-con-immagini, cell 13 (`convert("RGB")`, `thumbnail((448, 448))`, batches of 16);
- photo + text: query-miste-testing, cells 5 (official code from a local clone of
  QwenLM/Qwen3-VL-Embedding), 9 (`qimg`) and 11 (`Qwen3VLEmbedder(model, torch_dtype=float16)`,
  `process()` in batches of 8 of `{"image", "text", "instruction"}`).
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
from PIL import Image

DEFAULTS = {
    "model": "Qwen/Qwen3-VL-Embedding-2B",
    "dtype": "float16",
    "device": None,          # None: cuda if available, else cpu
    "image_side": 448,
    "batch_text": 32,
    "batch_image": 16,
    "batch_query": 32,
    "query_instruction": "Retrieve products relevant to the query.",
    "repo_dir": "Qwen3-VL-Embedding",   # local clone of QwenLM/Qwen3-VL-Embedding (joint encoder)
    "batch_joint": 8,
    "photo_only_text": "products like this one",
}


def load_image(path: str | Path, side: int = 448) -> Image.Image:
    """RGB image whose longer side is at most `side` (aspect ratio kept).

    Source: ablation-tipi, cell 10 (`load_img`); query-con-immagini, cell 13 (`load_ref`).
    """
    im = Image.open(path).convert("RGB")
    im.thumbnail((side, side))
    return im


class STEncoder:
    """Qwen3-VL-Embedding through sentence-transformers; `st_model` can be injected (tests)."""

    def __init__(self, st_model=None, **settings):
        self.settings = {**DEFAULTS, **{k: v for k, v in settings.items() if v is not None}}
        self._model = st_model

    @classmethod
    def from_config(cls, cfg, st_model=None) -> "STEncoder":
        return cls(st_model=st_model, **cfg.section("encoder"))

    @property
    def model(self):
        """The model, loaded on first use. Source: ablation-tipi, cell 8."""
        if self._model is None:
            import torch
            from sentence_transformers import SentenceTransformer
            device = self.settings["device"] or ("cuda" if torch.cuda.is_available() else "cpu")
            self._model = SentenceTransformer(self.settings["model"], device=device,
                                              model_kwargs={"torch_dtype": getattr(torch, self.settings["dtype"])})
        return self._model

    def _encode_batches(self, inputs: Sequence, bs: int, progress: bool = False) -> np.ndarray:
        """Source: ablation-tipi, cell 10 (`put`), without the index bookkeeping."""
        out = []
        it = range(0, len(inputs), bs)
        if progress:
            from tqdm.auto import tqdm
            it = tqdm(it)
        for s in it:
            batch = list(inputs[s:s + bs])
            out.append(self.model.encode(batch, batch_size=len(batch), normalize_embeddings=True,
                                         convert_to_numpy=True).astype("float32"))
        return np.concatenate(out) if out else np.zeros((0, 0), dtype="float32")

    def encode_texts(self, texts: Sequence[str], progress: bool = False) -> np.ndarray:
        """Catalog text records (no prompt)."""
        return self._encode_batches(texts, self.settings["batch_text"], progress)

    def encode_images(self, paths: Sequence[str | Path], progress: bool = False) -> np.ndarray:
        """Catalog images or query photos (no prompt), resized to `image_side`."""
        side = self.settings["image_side"]
        bs = self.settings["batch_image"]
        out = []
        for s in range(0, len(paths), bs):  # images loaded one batch at a time
            out.append(self._encode_batches([load_image(p, side) for p in paths[s:s + bs]], bs, progress))
        return np.concatenate(out) if out else np.zeros((0, 0), dtype="float32")

    def encode_queries(self, texts: Sequence[str]) -> np.ndarray:
        """Text queries with the query instruction. Source: baselne-sistemi-test-c, cell 13."""
        return self.model.encode(list(texts), prompt=self.settings["query_instruction"],
                                 batch_size=self.settings["batch_query"], normalize_embeddings=True,
                                 convert_to_numpy=True).astype("float32")


class JointEncoder:
    """Photo + text in one vector with the official `Qwen3VLEmbedder`; `embedder` can be injected (tests)."""

    def __init__(self, embedder=None, root: Path | None = None, **settings):
        self.settings = {**DEFAULTS, **{k: v for k, v in settings.items() if v is not None}}
        self.root = Path(root) if root else Path.cwd()
        self._embedder = embedder

    @classmethod
    def from_config(cls, cfg, embedder=None) -> "JointEncoder":
        return cls(embedder, cfg.root, **cfg.section("encoder"))

    @property
    def embedder(self):
        """The official class, loaded on first use. Source: query-miste-testing, cells 5 and 11."""
        if self._embedder is None:
            repo = Path(self.settings["repo_dir"])
            repo = repo if repo.is_absolute() else self.root / repo
            path = repo / "src/models/qwen3_vl_embedding.py"
            if not path.is_file():
                raise FileNotFoundError(f"{path} not found: clone https://github.com/QwenLM/Qwen3-VL-Embedding "
                                        f"and set encoder.repo_dir")
            import importlib.util

            import torch
            spec = importlib.util.spec_from_file_location("qwen3_vl_embedding", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            self._embedder = mod.Qwen3VLEmbedder(self.settings["model"],
                                                 torch_dtype=getattr(torch, self.settings["dtype"]))
        return self._embedder

    def encode_items(self, items: Sequence[dict], progress: bool = False) -> np.ndarray:
        """`process()` in batches. Source: query-miste-testing, cell 11 (`enc_official`)."""
        bs = self.settings["batch_joint"]
        it = range(0, len(items), bs)
        if progress:
            from tqdm.auto import tqdm
            it = tqdm(it)
        out = []
        for s in it:
            try:
                import torch
                ctx = torch.no_grad()
            except ImportError:  # tests without torch
                import contextlib
                ctx = contextlib.nullcontext()
            with ctx:
                v = self.embedder.process(list(items[s:s + bs]))
            v = v.float().cpu().numpy() if hasattr(v, "cpu") else np.asarray(v)
            out.append(v)
        return np.concatenate(out).astype("float32")

    def encode(self, photos: Sequence, texts: Sequence[str], progress: bool = False) -> np.ndarray:
        """Joint vectors of (photo, text) pairs; a photo is a path or a PIL image (resized to `image_side`).

        Source: query-miste-testing, cell 11 (`joint`).
        """
        side, instr = self.settings["image_side"], self.settings["query_instruction"]
        img = lambda x: load_image(x, side) if isinstance(x, (str, Path)) else x
        return self.encode_items([{"image": img(f), "text": t, "instruction": instr}
                                  for f, t in zip(photos, texts)], progress)

    def encode_photo_only(self, photos: Sequence, progress: bool = False) -> np.ndarray:
        """Photo-only queries: the photo with the fixed text `photo_only_text`."""
        return self.encode(photos, [self.settings["photo_only_text"]] * len(photos), progress)

    def encode_texts_official(self, texts: Sequence[str]) -> np.ndarray:
        """Texts with the official class, for the coherence check with sentence-transformers.

        Source: query-miste-testing, cell 11 (`cos_txt`).
        """
        return self.encode_items([{"text": t, "instruction": self.settings["query_instruction"]} for t in texts])
