"""The system end to end: building the artifacts of a catalog (`Builder`) and using them
(`RetrievalPipeline`).

Build stages, each writing under `artifacts/<catalog name>/` and recorded in `manifest.json` with
a hash of the configuration it depends on (and of the stages before it); a stage whose hash and
outputs are unchanged is skipped, `force=True` redoes it:

1. `index`       records of the catalog and their vectors, by blocks, resumable (`index/`);
                 `import_index` takes existing vectors instead (e.g. the thesis `emb_v3.npy`);
2. `background`  the generated background queries (`background/`), only for the kinds the
                 configuration does not give as files, and the text set when channels are `auto`;
3. `selection`   the channel selection (`selection/`), only with `fusion.channels: auto`;
4. `calibration` per-channel statistics for text and photo + text queries (`calibration.json`);
5. `ivf`         the IVF per channel (`ivf.npz`), only when `retrieval.preselect` uses it.

Use: `RetrievalPipeline.from_config(cfg)`; `search` (text, photo or photo + text: S3 candidates,
S4 reranking), `answer` (search + the configured generator on the first products).

Models are loaded on first use and can be released (`release()`): on 2×T4 the encoder, the
reranker and Gemma 12B do not fit together.

Sources: the modules of steps 1-10, called as their check notebooks call them; this module only
chains them.
"""
from __future__ import annotations

import datetime
import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from .catalog import Catalog, catalog_from_config, sha256_file
from .index import build_index_blocks, load_index, save_index
from .records import records_from_config

STAGES = ["index", "background", "selection", "calibration", "ivf"]


def artifacts_dir(cfg) -> Path:
    return cfg.resolve(cfg.data.get("artifacts", "artifacts")) / cfg.section("catalog")["name"]


def _hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def _release(*objs):
    for o in objs:
        del o
    import gc
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except ImportError:
        pass


def needed_background(cfg) -> list[str]:
    """Background kinds to generate: those without files in `calibration.background` (among the
    calibrated kinds), and the text set when the channels are selected automatically."""
    bg = cfg.section("calibration").get("background") or {}
    kinds = calibration_kinds(cfg)
    need = [k for k in ("text", "photo_text") if k in kinds and not bg.get(k)]
    if cfg.section("fusion").get("channels", "auto") == "auto" and "text" not in need:
        need.insert(0, "text")
    return need


def calibration_kinds(cfg) -> list[str]:
    return list(cfg.section("calibration").get("kinds") or ["text", "photo_text"])


def uses_ivf(cfg, n_products: int) -> bool:
    p = cfg.section("retrieval").get("preselect") or {}
    kind = p.get("kind", "none")
    return kind == "ivf" or (kind == "auto" and n_products >= int(p.get("auto_min_products", 50_000)))


class Builder:
    """Builds the artifacts stage by stage. Models (`encoder`, `joint`, `bg_generate`) can be injected."""

    def __init__(self, cfg, catalog: Catalog | None = None, encoder=None, joint=None, bg_generate=None,
                 force: bool = False, progress: bool = False, log=print):
        self.cfg, self.force, self.progress, self.log = cfg, force, progress, log
        self.catalog = catalog or catalog_from_config(cfg)
        self.dir = artifacts_dir(cfg)
        self.dir.mkdir(parents=True, exist_ok=True)
        self._encoder, self._joint, self.bg_generate = encoder, joint, bg_generate
        self._records = None

    # ---- models and shared objects
    @property
    def encoder(self):
        if self._encoder is None:
            from .encoders import STEncoder
            self._encoder = STEncoder.from_config(self.cfg)
        return self._encoder

    @property
    def joint(self):
        if self._joint is None:
            from .encoders import JointEncoder
            self._joint = JointEncoder.from_config(self.cfg)
        return self._joint

    def release(self):
        """Free the encoders (GPU memory)."""
        self._encoder = self._joint = None
        _release()

    @property
    def records(self):
        if self._records is None:
            self._records = records_from_config(self.cfg, self.catalog)
        return self._records

    def index(self):
        """(emb, rec_prod, rec_type, meta) of the built index."""
        return load_index(self.dir / "index", self.records, mmap=bool(self.cfg.section("index").get("mmap")))

    # ---- manifest
    def manifest(self) -> dict:
        f = self.dir / "manifest.json"
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}

    def _record(self, stage: str, h: str, info: dict | None = None):
        m = self.manifest()
        m[stage] = {"hash": h, "created": datetime.datetime.now().isoformat(timespec="seconds"), **(info or {})}
        (self.dir / "manifest.json").write_text(json.dumps(m, indent=1, default=str), encoding="utf-8")

    def stage_hash(self, stage: str) -> str:
        """Hash of what the stage depends on: its configuration sections and the earlier stages."""
        c, m = self.cfg, self.manifest()
        up = lambda *s: {k: (m.get(k) or {}).get("hash") for k in s}
        enc = {k: v for k, v in c.section("encoder").items() if k not in ("query_instruction", "batch_query", "batch_joint", "repo_dir", "photo_only_text")}
        if stage == "index":
            cat = c.section("catalog")
            return _hash({"catalog": {k: v for k, v in cat.items() if k != "path"}, "catalog_sha256": sha256_file(c.resolve(cat["path"])),
                          "channels": c.section("channels"), "encoder": enc, "dtype": c.section("index").get("dtype", "float32")})
        if stage == "background":
            names = [n for n in c.section("prompts") if n.startswith("background")]
            return _hash({"background": c.section("background"), "kinds": needed_background(c),
                          "prompts": {n: c.prompt(n).sha256 for n in names}, **up("index")})
        if stage == "selection":
            return _hash({"selection": c.section("selection"), "tau": c.section("fusion").get("tau"),
                          "encoder": c.section("encoder"), **up("index", "background")})
        if stage == "calibration":
            from .selection import selected_channels
            return _hash({"calibration": c.section("calibration"), "encoder": c.section("encoder"),
                          "channels": selected_channels(c), **up("index", "background", "selection")})
        if stage == "ivf":
            from .selection import selected_channels
            return _hash({"preselect": c.section("retrieval").get("preselect"), "channels": selected_channels(c), **up("index", "selection")})
        raise KeyError(stage)

    def up_to_date(self, stage: str, outputs: Sequence[Path]) -> bool:
        m = self.manifest().get(stage)
        return (not self.force) and m is not None and m.get("hash") == self.stage_hash(stage) and all(Path(o).exists() for o in outputs)

    # ---- stages
    def build_index(self):
        out = [self.dir / "index" / "emb.npy"]
        if self.up_to_date("index", out):
            return self.log("index: up to date")
        ix = self.cfg.section("index")
        build_index_blocks(self.records, self.catalog, self.encoder, self.dir / "index", int(ix.get("block_products") or 20_000),
                           {"model": self.cfg.section("encoder").get("model")}, ix.get("dtype", "float32"), self.progress)
        self._record("index", self.stage_hash("index"), {"records": len(self.records)})
        self.log(f"index: {len(self.records)} records")

    def import_index(self, emb_path, rec_prod_path=None, rec_type_path=None):
        """Use existing vectors (rows in the order of the records of this configuration)."""
        emb = np.load(emb_path)
        rec = self.records
        assert len(emb) == len(rec), f"{len(emb)} vectors for {len(rec)} records"
        if rec_prod_path is not None:
            assert (np.load(rec_prod_path) == rec.prod).all(), "rec_prod differs from the records of this configuration"
        if rec_type_path is not None:
            assert (np.load(rec_type_path) == rec.type).all(), "rec_type differs from the records of this configuration"
        save_index(self.dir / "index", emb, rec, {"imported_from": str(emb_path)}, self.cfg.section("index").get("dtype"))
        self._record("index", self.stage_hash("index"), {"records": len(rec), "imported_from": str(emb_path)})
        self.log(f"index: {len(rec)} vectors imported from {emb_path}")

    def build_background(self):
        from .background import background_dir, build_background
        kinds = needed_background(self.cfg)
        if not kinds:
            return self.log("background: not needed (files given in calibration.background, channels fixed)")
        out = [background_dir(self.cfg) / f"{k}.csv" for k in kinds]
        if self.up_to_date("background", out):
            return self.log("background: up to date")
        res = build_background(self.cfg, self.catalog, self.bg_generate, progress=self.progress, kinds=tuple(kinds))
        self._record("background", self.stage_hash("background"), {k: len(v) for k, v in res.items()})
        self.log("background: " + ", ".join(f"{k} {len(v)}" for k, v in res.items()))

    def build_selection(self):
        from .selection import run_selection, selection_dir
        if self.cfg.section("fusion").get("channels", "auto") != "auto":
            return self.log(f"selection: not needed (fusion.channels = {self.cfg.section('fusion')['channels']})")
        out = [selection_dir(self.cfg) / "selection.json"]
        if self.up_to_date("selection", out):
            return self.log("selection: up to date")
        emb, rp, rt, _ = self.index()
        res = run_selection(self.cfg, emb, rp, rt, self.catalog, self.encoder, self.progress)
        self._record("selection", self.stage_hash("selection"), {"selected": res["selected"]})
        self.log(f"selection: {res['selected']}")

    def build_calibration(self):
        from .calibration import (Calibration, fit_photo_text_calibration, fit_text_calibration,
                                  read_background, read_photo_background)
        from .selection import selected_channels
        out = [self.dir / "calibration.json"]
        if self.up_to_date("calibration", out):
            return self.log("calibration: up to date")
        emb, rp, rt, _ = self.index()
        ch, n = selected_channels(self.cfg), len(self.catalog)
        block = self.cfg.section("retrieval").get("block_products")
        kinds, meta = {}, {"channels": ch}
        if "text" in calibration_kinds(self.cfg):
            qs = read_background(self.cfg, "text")
            kinds["text"] = fit_text_calibration(self.encoder, emb, rp, rt, n, ch, qs, block_products=block).kinds["text"]
            meta["n_background_text"] = len(qs)
            self._encoder = None                                   # free the GPU before the joint encoder
            _release()
        if "photo_text" in calibration_kinds(self.cfg):
            photos, texts, own = read_photo_background(self.cfg, self.catalog)
            kinds["photo_text"] = fit_photo_text_calibration(self.joint, emb, rp, rt, n, ch, photos, texts, own, block_products=block)
            meta["n_background_photo_text"] = len(texts)
        Calibration(kinds, meta).save(out[0])
        self._record("calibration", self.stage_hash("calibration"), meta)
        self.log(f"calibration: {list(kinds)} on {ch}")

    def build_ivf(self):
        from .ivf import auto_params, train_ivf
        from .selection import selected_channels
        if not uses_ivf(self.cfg, len(self.catalog)):
            return self.log("ivf: not needed (retrieval.preselect)")
        out = [self.dir / "ivf.npz"]
        if self.up_to_date("ivf", out):
            return self.log("ivf: up to date")
        p = self.cfg.section("retrieval").get("preselect") or {}
        km = p.get("kmeans") or {}
        nlist, _ = auto_params(len(self.catalog), p.get("nlist"), p.get("nprobe"))
        emb, rp, rt, _ = self.index()
        ivf = train_ivf(emb, rt, selected_channels(self.cfg), nlist, km.get("seed", 20261111), km.get("n_init", 10),
                        km.get("train_per_cluster", 256), km.get("max_train", 200_000))
        ivf.save(out[0])
        self._record("ivf", self.stage_hash("ivf"), {"nlist": nlist})
        self.log(f"ivf: nlist {nlist}")

    def build(self, stages: Sequence[str] = STAGES):
        for s in stages:
            getattr(self, f"build_{s}")()
        self.release()


class RetrievalPipeline:
    """Search and answers over the built artifacts. Models can be injected (`encoder`, `joint`,
    `reranker`, `generators`: name -> object with `generate(content)`)."""

    def __init__(self, cfg, catalog: Catalog, emb, rec_prod, rec_type, calibration, ivf=None,
                 encoder=None, joint=None, reranker=None, generators: dict | None = None):
        from .retriever import Retriever
        self.cfg, self.catalog = cfg, catalog
        self.retriever = Retriever.from_config(cfg, emb, rec_prod, rec_type, len(catalog), calibration, ivf)
        self._encoder, self._joint, self._reranker = encoder, joint, reranker
        self._generators = dict(generators or {})

    @classmethod
    def from_config(cls, cfg, catalog: Catalog | None = None, **models) -> "RetrievalPipeline":
        from .calibration import Calibration
        from .ivf import IVFIndex
        catalog = catalog or catalog_from_config(cfg)
        d = artifacts_dir(cfg)
        emb, rp, rt, _ = load_index(d / "index", mmap=bool(cfg.section("index").get("mmap")))
        if not (d / "calibration.json").exists():
            raise FileNotFoundError(f"{d / 'calibration.json'} not found: run the build first (ragmm build)")
        ivf = IVFIndex.load(d / "ivf.npz") if uses_ivf(cfg, len(catalog)) else None
        return cls(cfg, catalog, emb, rp, rt, Calibration.load(d / "calibration.json"), ivf, **models)

    # ---- models
    @property
    def encoder(self):
        if self._encoder is None:
            from .encoders import STEncoder
            self._encoder = STEncoder.from_config(self.cfg)
        return self._encoder

    @property
    def joint(self):
        if self._joint is None:
            from .encoders import JointEncoder
            self._joint = JointEncoder.from_config(self.cfg)
        return self._joint

    @property
    def reranker(self):
        if self._reranker is None:
            from .reranker import Reranker
            self._reranker = Reranker.from_config(self.cfg, self.catalog)
        return self._reranker

    def generator(self, name: str | None = None):
        g = self.cfg.section("generation")
        name = name or g.get("default_generator") or next(iter(g["generators"]))
        if name not in self._generators:
            from .generation.generators import GemmaGenerator, OpenAIGenerator
            spec = g["generators"][name]
            self._generators[name] = GemmaGenerator(spec) if spec["kind"] == "gemma" else OpenAIGenerator(spec)
        return name, self._generators[name]

    def release(self, *which):
        """Free models: any of "encoder", "joint", "reranker", "generators" (all by default)."""
        for w in which or ("encoder", "joint", "reranker", "generators"):
            if w == "generators":
                self._generators = {}
            else:
                setattr(self, f"_{w}", None)
        _release()

    # ---- search
    def encode(self, texts: Sequence[str] | None = None, photos: Sequence | None = None):
        """(query vectors, calibration kind): text queries, or photos with optional texts (joint)."""
        if photos is None:
            return self.encoder.encode_queries(list(texts)), "text"
        if texts is None:
            return self.joint.encode_photo_only(list(photos)), "photo_text"
        return self.joint.encode(list(photos), list(texts)), "photo_text"

    def candidates(self, texts=None, photos=None, k: int | None = None):
        """S3: (product indices, scores) of the first `k` (default `reranker.top_k`) per query."""
        k = k or int(self.cfg.section("reranker").get("top_k", 50))
        Q, kind = self.encode(texts, photos)
        return self.retriever.search(Q, k, kind)

    def rerank(self, cand: Sequence[int], text: str | None = None, photo=None):
        """S4 order of one query's S3 candidates (and the logits of the reranked ones)."""
        cand = [int(c) for c in cand if c >= 0]
        if photo is None:
            return self.reranker.rerank(cand, query_text=text)
        return self.reranker.rerank_photo(cand, photo, text)

    def search(self, text: str | None = None, photo=None, k: int = 10, rerank: bool = True) -> pd.DataFrame:
        """The first `k` products for one query (text, photo, or both)."""
        idx, sc = self.candidates(None if text is None else [text], None if photo is None else [photo])
        cand, s3 = [int(c) for c in idx[0] if c >= 0], dict(zip(idx[0].tolist(), sc[0].tolist()))
        logit = {}
        if rerank and cand:
            order, lg = self.rerank(cand, text, photo)
            logit = dict(zip(cand, lg))
        else:
            order = cand
        rows = [{"rank": r + 1, "product_id": self.catalog.ids[i],
                 "title": " ".join(str(self.catalog.get(self.catalog.products[i], "title") or "").split()),
                 "s3_score": s3[i], "logit": logit.get(i)} for r, i in enumerate(order[:k])]
        return pd.DataFrame(rows)

    # ---- answers
    def answer(self, text: str, photo=None, generator: str | None = None, free_retrieval_models: bool = False) -> dict:
        """Search (S4) and the generator's answer on the first `generation.context_size` products.
        `free_retrieval_models`: release the encoders and the reranker before loading the generator."""
        from .generation.parse import parse
        from .generation.prompt import build_content
        g = self.cfg.section("generation")
        top = self.search(text, photo, k=int(g.get("context_size", 5)))
        ref = None
        if photo is not None:
            from .encoders import load_image
            ref = load_image(photo, 896) if isinstance(photo, (str, Path)) else photo
        if free_retrieval_models:
            self.release("encoder", "joint", "reranker")
        name, gen = self.generator(generator)
        content = build_content(self.cfg.prompt("generation").text, self.catalog, list(top["product_id"]),
                                text or self.cfg.section("reranker").get("photo_only_text", "products like this one"),
                                ref, words=g.get("card_words"))
        out, info = gen.generate(content)
        return {"generator": name, "context": list(top["product_id"]), "answer": out, **parse(out), **info}
