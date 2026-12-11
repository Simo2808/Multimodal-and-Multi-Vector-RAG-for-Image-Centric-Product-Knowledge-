import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

import ragmm.background as bgm
from notebook_code import (notebook_bg_text_functions, notebook_pairs, notebook_targets, notebook_testc_check,
                           notebook_testc_quota, notebook_testc_texts)
from ragmm.calibration import read_background, read_photo_background
from ragmm.catalog import load_catalog
from ragmm.config import load_config

FIX = Path(__file__).parent / "fixtures" / "catalog.jsonl"
ROOT = Path(__file__).resolve().parents[1]
FORM_IT = {"keywords": "parole chiave", "sentence": "frase", "description": "descrizione"}
LEVEL_IT = {"explicit": "esplicito", "implicit": "implicito", "unsaid": "non detto"}


@pytest.fixture
def cfg(tmp_path):
    return load_config(ROOT / "configs/thesis.yaml", overrides={"artifacts": str(tmp_path / "art"),
                                                               "background": {"exclude": []}})


@pytest.fixture
def catalog(tmp_path):
    cat = load_catalog(FIX, images_dir=tmp_path / "img", fields={"audience": "audience", "group": "group"})
    (tmp_path / "img").mkdir()
    rng = np.random.default_rng(0)
    base = rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)
    for i, p in enumerate(cat.products):
        a = base if i in (0, 1) else rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)  # 0 and 1: same photo
        Image.fromarray(a).resize((300, 300)).save(cat.image_path(p))
    for i, p in enumerate(cat.products):  # two groups and two audiences
        p["group"] = "scarpe" if i % 2 else "abiti"
        p["audience"] = "men" if i % 3 == 0 else "women"
    return cat


def test_prompts_verbatim(cfg):
    nb = notebook_testc_texts()
    pr = bgm.prompt_texts(cfg)
    assert pr["recall"].text == nb["PROMPT_RICORDO"] and pr["need"].text == nb["PROMPT_BISOGNO"]
    assert pr["examples"].text == nb["EXAMPLES"]
    forms = bgm.DEFAULTS["text"]["forms"]
    assert {FORM_IT[f]: v["text"] for f, v in forms.items()} == nb["FORM_TXT"]
    assert {FORM_IT[f]: tuple(v["words"]) for f, v in forms.items()} == nb["LEN_RANGE"]
    for lvl in ("explicit", "implicit", "unsaid"):
        assert bgm.audience_txt(lvl, "men", "for my dad") == nb["audience_txt"](LEVEL_IT[lvl], "men", "for my dad")
    assert bgm.audience_txt("explicit", None) == "Do not say who it is for."


def test_quota_equivalent():
    spec = {"a": 0.25, "b": 0.5, "c": 0.25}
    for n in (7, 50, 201):
        assert bgm.quota(spec, n, np.random.default_rng(5)) == notebook_testc_quota(spec, n, 5)


def test_text_checks_equivalent(catalog):
    st = bgm.DEFAULTS
    len_range = {FORM_IT[f]: tuple(v["words"]) for f, v in st["text"]["forms"].items()}
    nb = notebook_testc_check(catalog.products, len_range, ["red summer dress for women"], ["black ankle boots low heel women"])
    p0 = catalog.products[0]
    cases = [("", "explicit"), ("red dress", "unsaid"), ("women's red cotton dress for summer", "explicit"),
             ("red cotton dress for summer", "explicit"), ("a dress for my wife, red and light", "implicit"),
             ("red summer dress for women", "explicit"), ("black ankle boots low heel women", "explicit"),
             ("soft cotton blend fabric dress", "unsaid"), ("caffè dress for men", "explicit")]
    for q, lvl in cases:
        r = {"seed_idx": 0, "seed_id": p0["parent_asin"], "form": "keywords", "audience_level": lvl, "audience": "women"}
        r_nb = {"tipo": "articolo noto", "seed_id": p0["parent_asin"], "forma": "parole chiave", "pubblico": LEVEL_IT[lvl], "audience": "women"}
        got = bgm.check_text(q, r, q, catalog, st, ["red summer dress for women"], ["black ankle boots low heel women"])
        assert len(got) == len(nb["check"](q, r_nb, q)), q
    for raw in ['  "1. Red dress"  ', "– women’s boots —", "* item"]:
        assert bgm.clean_line(raw) == nb["clean_line"](raw)


def test_completion_checks_equivalent(catalog):
    nb = notebook_bg_text_functions(catalog.products)
    catalog.products[3]["details"] = {"Brand": "Acme Shoes", "Manufacturer": "Zeta Inc"}
    r = type("R", (), {"r": 3, "t": 4})()
    for raw in ["Unlike the provided image, the one I want has long sleeves.", "NONE", "", "the one I want ... is acme red",
                "has a zeta logo and a round toe with laces and a thick sole that is very comfortable all day long ok",
                '"has short sleeves"\nextra line']:
        s = bgm.clean_completion(raw)
        assert s == nb["clean_completion"](raw)
        assert len(bgm.check_completion(s, r, catalog, bgm.DEFAULTS)) == len(nb["check"](s, r))
    for p in catalog.products:
        assert bgm.brand_words(catalog, p) == nb["brand_words"](p)


def test_pairs_equivalent(catalog, tmp_path):
    hashes = bgm.main_hashes(catalog)
    excl = tmp_path / "testM.csv"
    pd.DataFrame({"ref_id": ["SYN0005"], "seed_id": ["SYN0006"], "ref_file": ["x.jpg"]}).to_csv(excl, index=False)
    st = bgm.DEFAULTS
    pairs = bgm.candidate_pairs(catalog, hashes, {"SYN0005", "SYN0006"}, st)
    nb_pairs, nb_ord = notebook_pairs(catalog.products, hashes, excl, 0.3, 10, st["photo_text"]["seed"], 400)
    cols = ["r", "t", "sim", "hash_main", "group"]
    assert pairs[cols].reset_index(drop=True).equals(nb_pairs[cols].reset_index(drop=True))
    assert (pairs["audience_diff"].values == nb_pairs["pubblico_diverso"].values).all()
    assert not ((pairs["r"] == 0) & (pairs["t"] == 1)).any()          # identical main photos excluded
    ordered = bgm.order_pairs(pairs, st)
    assert ordered[["r", "t", "group", "pos"]].equals(nb_ord[["r", "t", "group", "pos"]])
    assert ordered["r"].is_unique and ordered["t"].is_unique and len(ordered) > 0


def test_targets_equivalent():
    for avail, n in [({"a": 50, "b": 300, "c": 400}, 500), ({"a": 10, "b": 10}, 15), ({"a": 100}, 40)]:
        assert bgm.group_targets(avail, n) == notebook_targets(avail, n)


def test_sample(catalog):
    s = bgm.stratified_sample(catalog, 6, {"SYN0000"}, 1)
    assert len(s) == len(set(s)) == 6 and 0 not in s
    assert sorted(bgm.stratum(catalog, catalog.products[i]) for i in s) == ["abiti"] * 3 + ["scarpe"] * 3
    assert bgm.sample_size(2483, bgm.DEFAULTS["sample"]) == 248 and bgm.sample_size(100, bgm.DEFAULTS["sample"]) == 150


class FakeGenerator:
    """Text set: a valid query after one bad attempt for odd k; pairs: NONE for pos 0."""
    def __init__(self): self.calls = []

    def __call__(self, content, seed, max_new_tokens, **kw):
        self.calls.append((seed, max_new_tokens, kw.get("temperature"), [c["type"] for c in content]))
        text = content[-1]["text"]
        if "Unlike the provided image" in text:
            return "NONE" if seed % 100000 < 10 else "has long sleeves and a round neckline"
        if seed % 2 and seed < 20261109 + 1000:
            return "x"                                                     # too short: retried
        n = {30: 5, 60: 15, 110: 30}[max_new_tokens]
        return " ".join(["women", "nice"] + [f"w{seed % 97}x{i}" for i in range(n - 2)])


def test_build_background(cfg, catalog, tmp_path):
    cfg.data["background"]["sample"] = {"fraction": 1.0, "min": 6, "max": 6}
    gen = FakeGenerator()
    out = bgm.build_background(cfg, catalog, generate=gen)
    t, m = out["text"], out["photo_text"]
    assert len(t) == 6 and set(t.columns) >= {"query_id", "query", "seed_id", "mode", "form", "flagged"}
    per_group = t.groupby("group")["mode"].value_counts().unstack(fill_value=0)   # quota per stratum (3 + 3)
    assert ((per_group["recall"] - per_group["need"]).abs() <= 1).all()
    assert (t.loc[t["attempts"] > 1, "query"] != "x").all()
    assert all(c[3] == ["image", "text"] for c in gen.calls if c[2] == 0.8)
    assert len(m) == 6 and (m["text"].str.startswith("Unlike the provided image, the one I want has")).all()
    assert (m["image"] == m["ref_id"] + ".jpg").all()                  # the main photo of A
    assert all(c[3] == ["image", "image", "text"] for c in gen.calls if c[2] == 0.7)
    log = json.loads((bgm.background_dir(cfg) / "background_log.json").read_text())
    assert log["audience"] and log["text"]["n"] == 6
    # the generated sets are what the calibration reads by default
    cfg.data["calibration"]["background"] = {"text": None, "photo_text": None}
    cfg.data["calibration"]["photo_text"] = {"images_dir": None, "image_column": "image", "text_column": "text", "ref_column": "ref_id"}
    assert read_background(cfg) == list(t["query"])
    photos, texts, own = read_photo_background(cfg, catalog)
    assert photos[0] == catalog.image_path(catalog.products[own[0]]) and texts == list(m["text"])
    # resume: a second run generates nothing new
    n_calls = len(gen.calls)
    bgm.build_background(cfg, catalog, generate=gen)
    assert len(gen.calls) == n_calls


def test_no_audience(catalog, tmp_path):
    cfg = load_config(ROOT / "configs/default.yaml", overrides={"artifacts": str(tmp_path / "a2")})
    prompts = bgm.prompt_texts(cfg)
    r = type("R", (), {"r": 2, "t": 3})()
    txt = bgm.pair_content(r, catalog, prompts, bgm.DEFAULTS, audience_on=False)[-1]["text"]
    assert 'First image: "Synthetic product 2"\nSecond image: "Synthetic product 3"\n' in txt
    txt = bgm.pair_content(r, catalog, prompts, bgm.DEFAULTS, audience_on=True)[-1]["text"]
    assert '"Synthetic product 2" (for women)' in txt
    rows = bgm.text_profiles(catalog, list(range(6)), bgm.DEFAULTS, audience_on=False)
    assert {r["audience_level"] for r in rows} == {"unsaid"}
