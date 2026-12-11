import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from notebook_code import notebook_calib, notebook_joint, notebook_reranked_order
from ragmm.calibration import Calibration, channel_stats, read_photo_background
from ragmm.catalog import load_catalog
from ragmm.config import load_config
from ragmm.encoders import JointEncoder, load_image
from ragmm.records import build_records
from ragmm.reranker import Reranker, rerank_order
from ragmm.retriever import Retriever

FIX = Path(__file__).parent / "fixtures" / "catalog.jsonl"
ROOT = Path(__file__).resolve().parents[1]
CH3 = ["image", "title", "desc"]
MIXED_INSTR = ("Given a reference product image and a requested modification, "
               "retrieve the product that matches the reference image after applying the modification.")


class FakeTensor:
    def __init__(self, a): self.a = a
    def float(self): return self
    def cpu(self): return self
    def numpy(self): return self.a


class FakeEmbedder:
    """Deterministic stand-in for Qwen3VLEmbedder.process."""
    def __init__(self): self.batches = []

    def process(self, items):
        self.batches.append(len(items))
        out = []
        for it in items:
            key = (it.get("text", "") + "|" + it.get("instruction", "")).encode()
            if "image" in it:
                key += it["image"].tobytes() + str(it["image"].size).encode()
            v = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:4], "little")).normal(size=8)
            out.append(v / np.linalg.norm(v))
        return FakeTensor(np.array(out))


@pytest.fixture
def photos(tmp_path):
    rng = np.random.default_rng(0)
    files = []
    for i in range(11):
        f = tmp_path / f"R{i}_PT01.jpg"
        Image.fromarray(rng.integers(0, 255, (700, 500, 3), dtype=np.uint8)).save(f)
        files.append(f)
    return files


def test_joint_equivalent_to_notebook(photos):
    texts = [f"Unlike the provided image, the one I want is {c}." for c in "red blue green black white pink grey tan navy gold teal".split()]
    enc = JointEncoder(embedder=FakeEmbedder(), query_instruction="Q")
    v = enc.encode(photos, texts)
    nb = notebook_joint(FakeEmbedder(), lambda f: load_image(f, 448), (photos, texts), "Q")
    assert v.dtype == np.float32 and np.array_equal(v, nb)
    assert enc.embedder.batches == [8, 3]


def test_photo_only_text(photos):
    emb = FakeEmbedder()
    enc = JointEncoder(embedder=emb, query_instruction="Q")
    assert np.array_equal(enc.encode_photo_only(photos[:2]), enc.encode(photos[:2], ["products like this one"] * 2))


def test_calibration_exclusion_equivalent(photos):
    cat = load_catalog(FIX)
    rec = build_records(cat)
    rng = np.random.default_rng(1)
    emb = rng.normal(size=(len(rec), 8)).astype("float32"); emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    Q = rng.normal(size=(20, 8)).astype("float32"); Q /= np.linalg.norm(Q, axis=1, keepdims=True)
    own = rng.integers(0, len(cat), 20)
    got = channel_stats(Q @ emb.T, rec.prod, rec.type, CH3, len(cat), own)
    assert got == notebook_calib(emb, rec.prod, rec.type, len(cat), Q, own)
    assert got != channel_stats(Q @ emb.T, rec.prod, rec.type, CH3, len(cat))
    r = Retriever(emb, rec.prod, rec.type, len(cat), Calibration({"photo_text": got}))
    assert r.scores(Q[:3], kind="photo_text").shape == (3, len(cat))
    with pytest.raises(KeyError):
        r.scores(Q[:3], kind="text")


def test_mixed_rerank(photos, tmp_path):
    cat = load_catalog(FIX, images_dir=tmp_path)
    for p in cat.products:
        Image.new("RGB", (50, 50)).save(cat.image_path(p))
    calls = []

    def fake(qt, qi, dt, di, instruction=None):
        calls.append((qt, qi.size, instruction))
        return -float(len(dt))
    r = Reranker.from_config(load_config(ROOT / "configs/thesis.yaml"), cat, logit_fn=fake)
    order, lg = r.rerank_photo(list(range(13)), photos[0], "the one I want is red", k=13)
    assert calls[0][0] == "the one I want is red" and calls[0][2] == MIXED_INSTR
    assert all(c[1] == load_image(photos[0], 448).size == (320, 448) for c in calls)
    rr = dict(zip(range(13), lg))
    assert order == notebook_reranked_order(list(range(13)), rr) == rerank_order(list(range(13)), lg, 13)
    calls.clear()
    r.rerank_photo([0, 1], photos[0], k=2)
    assert calls[0][0] == "products like this one" and calls[0][2] == MIXED_INSTR


def test_photo_background_reading(tmp_path):
    cat = load_catalog(FIX)
    (tmp_path / "bg.csv").write_text("query_id,ref_id,ref_file,testo\nB1,SYN0003,a.jpg,red\nB2,SYN0007,b.jpg,blue\n", encoding="utf-8")
    cfg = load_config(ROOT / "configs/thesis.yaml", overrides={"calibration": {
        "background": {"photo_text": [str(tmp_path / "bg.csv")]}, "photo_text": {"images_dir": str(tmp_path)}}})
    photos, texts, own = read_photo_background(cfg, cat)
    assert photos == [tmp_path / "a.jpg", tmp_path / "b.jpg"] and texts == ["red", "blue"] and own.tolist() == [3, 7]
    assert JointEncoder.from_config(cfg).settings["photo_only_text"] == "products like this one"
