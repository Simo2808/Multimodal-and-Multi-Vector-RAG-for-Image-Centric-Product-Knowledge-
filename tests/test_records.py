from pathlib import Path

import pytest

from ragmm.catalog import load_catalog
from ragmm.channels import chunk_words, clean_text, details_text, path_text
from ragmm.config import load_config
from ragmm.records import build_records, records_from_config
from notebook_code import notebook_records

FIX = Path(__file__).parent / "fixtures" / "catalog.jsonl"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def catalog():
    return load_catalog(FIX)


def test_equivalent_to_notebook(catalog):
    """The package gives exactly the records of the notebook: same order, channels, texts."""
    nb_records, nb_prod, nb_type = notebook_records(catalog.products)
    rec = build_records(catalog)
    assert rec.records == nb_records
    assert (rec.prod == nb_prod).all() and (rec.type == nb_type).all()


def test_config_spec_equals_default(catalog):
    """The specification in configs/default.yaml gives the same records as the built-in default."""
    cfg = load_config(ROOT / "configs/default.yaml")
    assert records_from_config(cfg, catalog).records == build_records(catalog).records


def test_cases(catalog):
    rec = build_records(catalog)
    by = lambda i, t: [r[2] for r in rec.records if r[0] == i and r[1] == t]
    assert by(1, "desc") == ["Soft cotton top Machine washable and light"]
    assert by(2, "desc") == []                       # under 5 words
    assert by(3, "desc") == by(3, "feat") == by(3, "det") == []
    assert len(by(4, "feat")) == 3 and len(by(4, "feat")[0].split()) == 100
    assert len(by(5, "desc")) == 3
    assert len(by(6, "det")) == 1 and not by(6, "det")[0].startswith("Size")
    assert by(7, "title") == [""]                    # empty title kept
    assert by(8, "category") == []                   # root only
    assert by(9, "title") == ["Two spaced words"]
    assert len(by(11, "desc")) == 1
    assert by(12, "det") == ["Weight: 0.5; Pack: 2"]
    assert rec.counts()["image"] == len(catalog)


def test_channel_functions():
    assert chunk_words("") == []
    assert chunk_words("a " * 250, n=100, max_chunks=None)[-1] == " ".join(["a"] * 50)
    assert clean_text(None) == "" and clean_text("<i>x</i>") == "x"
    assert details_text(None) == ""
    assert path_text(None) == ""


def test_sha_check():
    with pytest.raises(ValueError):
        load_catalog(FIX, sha256="0" * 64)


def test_field_mapping(tmp_path):
    p = tmp_path / "c.jsonl"
    p.write_text('{"sku": "A1", "name": "Red  shoe", "pic": "x/a1.jpg"}\n', encoding="utf-8")
    cat = load_catalog(p, images_dir=tmp_path, fields={"id": "sku", "title": "name", "image": "pic",
                                                       "categories": None, "description": None,
                                                       "features": None, "details": None})
    rec = build_records(cat)
    assert cat.ids == ["A1"] and cat.image_path(cat.products[0]) == tmp_path / "a1.jpg"
    assert rec.records == [(0, "image", None), (0, "title", "Red shoe")]
