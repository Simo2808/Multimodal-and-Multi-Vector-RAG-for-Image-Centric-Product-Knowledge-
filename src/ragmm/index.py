"""Encode the catalog records once and store the vectors as artifacts.

Layout of `artifacts/<catalog name>/index/`:
- `emb.npy`: one row per record, in record order (float32, L2-normalized);
- `rec_prod.npy`, `rec_type.npy`: product index and channel of each record;
- `meta.json`: encoder settings, catalog sha256, channel specification, counts.

Source: ablation-tipi, cell 10 (encoding and the consistency checks done when the cached
`emb_v3.npy` is loaded).

Large catalogs (step 10): `build_index_blocks` encodes blocks of products, saves each block as
soon as it is done (an interrupted build resumes) and writes `emb.npy` without holding all the
vectors in memory; `emb.npy` can be stored as float16 and opened as a memory map.
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path

import numpy as np

from .catalog import Catalog
from .records import Records


def build_index(records: Records, catalog: Catalog, encoder, progress: bool = False) -> np.ndarray:
    """Vectors of all records: text records first, then images, each written at its record row.

    Source: ablation-tipi, cell 10 (`img_k`, `txt_k`, `put`).
    """
    img_k = [k for k, r in enumerate(records.records) if r[2] is None]
    txt_k = [k for k, r in enumerate(records.records) if r[2] is not None]
    v_txt = encoder.encode_texts([records.records[k][2] for k in txt_k], progress)
    v_img = encoder.encode_images([catalog.image_path(catalog.products[records.records[k][0]]) for k in img_k], progress)
    dim = (v_txt if len(txt_k) else v_img).shape[1]
    emb = np.zeros((len(records), dim), dtype="float32")
    if txt_k:
        emb[np.array(txt_k)] = v_txt
    if img_k:
        emb[np.array(img_k)] = v_img
    return emb


def build_index_blocks(records: Records, catalog: Catalog, encoder, directory: str | Path,
                       block_products: int = 20_000, meta: dict | None = None, dtype: str = "float32",
                       progress: bool = False) -> Path:
    """`build_index` on blocks of products (a product is never split), each block saved in
    `<directory>/parts/` when done; existing parts are reused, so an interrupted build resumes.
    The parts are then copied into `emb.npy` (memory-mapped write) and removed. With one block the
    vectors are those of `build_index`."""
    d = Path(directory)
    parts = d / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    n_products = len(catalog)
    starts = np.searchsorted(records.prod, np.arange(n_products + 1))
    blocks = [(p0, min(p0 + block_products, n_products)) for p0 in range(0, n_products, block_products)]
    files = []
    for p0, p1 in blocks:
        f = parts / f"part_{p0:09d}_{p1:09d}.npy"
        if not f.exists():
            r0, r1 = starts[p0], starts[p1]
            sub = Records(records.records[r0:r1], records.prod[r0:r1], records.type[r0:r1])
            np.save(parts / "tmp.npy", build_index(sub, catalog, encoder, progress).astype(dtype))
            (parts / "tmp.npy").replace(f)
        files.append(f)
    dim = int(np.load(files[0], mmap_mode="r").shape[1])
    out = np.lib.format.open_memmap(d / "emb.npy", mode="w+", dtype=dtype, shape=(len(records), dim))
    for (p0, p1), f in zip(blocks, files):
        out[starts[p0]:starts[p1]] = np.load(f)
    out.flush()
    del out
    np.save(d / "rec_prod.npy", records.prod)
    np.save(d / "rec_type.npy", records.type)
    meta = {**(meta or {}), "n_records": int(len(records)), "dim": dim, "dtype": dtype, "counts": records.counts(),
            "block_products": block_products, "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    for f in files:
        f.unlink()
    parts.rmdir()
    return d


def spec_hash(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def save_index(directory: str | Path, emb: np.ndarray, records: Records, meta: dict | None = None,
               dtype: str | None = None) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    np.save(d / "emb.npy", emb if dtype is None else emb.astype(dtype))
    np.save(d / "rec_prod.npy", records.prod)
    np.save(d / "rec_type.npy", records.type)
    meta = {**(meta or {}), "n_records": int(len(records)), "dim": int(emb.shape[1]),
            "counts": records.counts(), "created": time.strftime("%Y-%m-%dT%H:%M:%S")}
    (d / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    return d


def load_index(directory: str | Path, records: Records | None = None, mmap: bool = False):
    """Load `(emb, rec_prod, rec_type, meta)`; if `records` is given, check they match.
    `mmap`: open `emb.npy` as a read-only memory map (large catalogs).

    Source: ablation-tipi, cell 10 (the asserts on the cached vectors).
    """
    d = Path(directory)
    emb = np.load(d / "emb.npy", mmap_mode="r" if mmap else None)
    rec_prod, rec_type = np.load(d / "rec_prod.npy"), np.load(d / "rec_type.npy")
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8")) if (d / "meta.json").exists() else {}
    assert emb.shape[0] == len(rec_prod) == len(rec_type)
    if records is not None:
        assert emb.shape[0] == len(records), "the index does not match the records"
        assert (rec_prod == records.prod).all() and (rec_type == records.type).all(), \
            "the index does not match the records"
    return emb, rec_prod, rec_type, meta


def import_index(directory: str | Path, emb_path, rec_prod_path, rec_type_path,
                 records: Records, meta: dict | None = None) -> Path:
    """Store already computed vectors (e.g. the thesis `emb_v3.npy`) as an index, after checking
    that they match the records."""
    emb = np.load(emb_path)
    rp, rt = np.load(rec_prod_path), np.load(rec_type_path)
    assert emb.shape[0] == len(records) and (rp == records.prod).all() and (rt == records.type).all(), \
        "the vectors do not match the records"
    return save_index(directory, emb, records, {**(meta or {}), "imported_from": str(emb_path)})


def index_meta(cfg, encoder) -> dict:
    """What identifies an index: encoder settings, catalog sha256, channel specification."""
    return {"encoder": {k: encoder.settings[k] for k in ("model", "dtype", "image_side")},
            "catalog_sha256": cfg.section("catalog").get("sha256"),
            "channels_hash": spec_hash(cfg.section("channels"))}


def index_dir(cfg) -> Path:
    """`<artifacts>/<catalog name>/index`."""
    return cfg.resolve(cfg.data.get("artifacts", "artifacts")) / cfg.section("catalog")["name"] / "index"
