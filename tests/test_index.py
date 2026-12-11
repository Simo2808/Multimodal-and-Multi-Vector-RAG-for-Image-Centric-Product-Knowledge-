from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from fake_model import FakeModel
from notebook_code import notebook_index
from ragmm.catalog import load_catalog
from ragmm.config import load_config
from ragmm.encoders import STEncoder, load_image
from ragmm.index import build_index, import_index, load_index, save_index
from ragmm.records import build_records

FIX = Path(__file__).parent / "fixtures" / "catalog.jsonl"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def catalog(tmp_path):
    cat = load_catalog(FIX, images_dir=tmp_path / "img")
    (tmp_path / "img").mkdir()
    rng = np.random.default_rng(0)
    for i, p in enumerate(cat.products):  # synthetic images of different sizes, some larger than 448
        w, h = [(900, 600), (300, 500), (448, 448)][i % 3]
        Image.fromarray(rng.integers(0, 255, (h, w, 3), dtype=np.uint8)).save(cat.image_path(p))
    return cat


def test_load_image_side(catalog):
    im = load_image(catalog.image_path(catalog.products[0]), 448)
    assert im.mode == "RGB" and max(im.size) == 448 and im.size == (448, 299)


def test_index_equivalent_to_notebook(catalog, tmp_path):
    rec = build_records(catalog)
    emb = build_index(rec, catalog, STEncoder(st_model=FakeModel()))
    nb = notebook_index(FakeModel(), catalog.products, rec.records, rec.prod, rec.type,
                        catalog.images_dir, tmp_path / "nb")
    assert emb.dtype == np.float32 and np.array_equal(emb, nb)
    assert np.allclose(np.linalg.norm(emb, axis=1), 1)


def test_batches_and_prompts(catalog):
    m = FakeModel()
    enc = STEncoder(st_model=m)
    rec = build_records(catalog)
    build_index(rec, catalog, enc)
    n_txt = sum(r[2] is not None for r in rec.records)
    sizes = [c[0] for c in m.calls]
    assert sizes == [32] * (n_txt // 32) + ([n_txt % 32] if n_txt % 32 else []) + [13]  # texts, then 13 images
    assert all(c[2] is None for c in m.calls)                      # documents: no prompt
    m.calls.clear()
    enc.encode_queries(["red dress", "running shoes"])
    assert m.calls == [(2, 32, "Retrieve products relevant to the query.")]


def test_thesis_instruction():
    cfg = load_config(ROOT / "configs/thesis.yaml")
    enc = STEncoder.from_config(cfg, st_model=FakeModel())
    assert enc.settings["query_instruction"] == "Retrieve fashion products relevant to the query."
    assert enc.settings["image_side"] == 448 and cfg.section("catalog")["name"] == "fashion_v3"


def test_save_load_import(catalog, tmp_path):
    rec = build_records(catalog)
    emb = build_index(rec, catalog, STEncoder(st_model=FakeModel()))
    d = save_index(tmp_path / "index", emb, rec, {"encoder": {"model": "fake"}})
    e2, rp, rt, meta = load_index(d, rec)
    assert np.array_equal(e2, emb) and meta["n_records"] == len(rec) and meta["counts"]["image"] == 13
    np.save(tmp_path / "e.npy", emb); np.save(tmp_path / "p.npy", rec.prod); np.save(tmp_path / "t.npy", rec.type)
    import_index(tmp_path / "imp", tmp_path / "e.npy", tmp_path / "p.npy", tmp_path / "t.npy", rec)
    assert np.array_equal(load_index(tmp_path / "imp", rec)[0], emb)
    np.save(tmp_path / "t.npy", rec.type[::-1])
    with pytest.raises(AssertionError):
        import_index(tmp_path / "bad", tmp_path / "e.npy", tmp_path / "p.npy", tmp_path / "t.npy", rec)
