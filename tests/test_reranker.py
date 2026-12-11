from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from notebook_code import notebook_doc_text, notebook_rerank
from ragmm.catalog import load_catalog
from ragmm.config import load_config
from ragmm.reranker import Reranker, document_text, rerank_order

FIX = Path(__file__).parent / "fixtures" / "catalog.jsonl"
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def catalog(tmp_path):
    cat = load_catalog(FIX, images_dir=tmp_path)
    for p in cat.products:
        Image.new("RGB", (60, 40), "white").save(cat.image_path(p))
    return cat


def test_document_text_equivalent(catalog):
    for p in catalog.products:
        assert document_text(catalog, p) == notebook_doc_text(catalog.products, p["parent_asin"])
    assert document_text(catalog, catalog.products[2]) == "Title: Synthetic product 2\nDescription: Nice shirt"
    assert "\nDescription" not in document_text(catalog, catalog.products[3])
    assert len(document_text(catalog, catalog.products[5]).split("\nDescription: ")[1].split()) == 250


@pytest.mark.parametrize("k", [1, 5, 10, 13])
def test_rerank_order_equivalent(k):
    rng = np.random.default_rng(k)
    cand = [f"P{i}" for i in rng.permutation(13)]
    logits = np.round(rng.normal(size=13), 1)          # rounding creates ties
    rr = dict(zip(cand, logits))
    assert rerank_order(cand, logits, k) == notebook_rerank(cand, rr, k)


def test_ties_keep_s3_order():
    assert rerank_order(["a", "b", "c", "d"], [0.5, 0.9, 0.5, 9.0], 3) == ["b", "a", "c", "d"]


def test_reranker_with_fake_model(catalog):
    calls = []

    def fake(query_text, query_image, doc_text, doc_image, **kw):
        calls.append((query_text, doc_text, doc_image.size))
        return float(len(doc_text))                       # longer document, higher logit
    cfg = load_config(ROOT / "configs/thesis.yaml")
    r = Reranker.from_config(cfg, catalog, logit_fn=fake)
    assert r.settings["instruction"] == "Retrieve fashion products relevant to the query."
    assert r.settings["max_pixels"] == 512 * 28 * 28 and r.settings["top_k"] == 50
    order, logits = r.rerank([0, 1, 2, 3, 4], query_text="red top", k=3)
    assert len(calls) == 3 and calls[0][0] == "red top" and calls[0][2] == (60, 40)
    assert order[3:] == [3, 4] and sorted(order[:3]) == [0, 1, 2]
    assert [logits[[0, 1, 2].index(i)] for i in order[:3]] == sorted(logits, reverse=True)


def test_missing_repo(catalog, tmp_path):
    r = Reranker(catalog, root=tmp_path)
    with pytest.raises(FileNotFoundError):
        r.logit(0, "x")
