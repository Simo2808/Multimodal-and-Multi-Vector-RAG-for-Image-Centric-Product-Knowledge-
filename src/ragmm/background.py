"""Automatic background queries, used for the calibration (step 3 and 5) and as pseudo-labelled
queries for the channel selection (step 7).

Two sets, generated from the catalog alone:

- **text**: a stratified sample of products (10% of the catalog, at least 150, at most 400); for
  each one a generator writes a known-item query, half in "recall" mode (photo only) and half in
  "need" mode (photo + description), with exact quotas of three forms (keywords, sentence,
  description). The source product is the pseudo-gold. Copied from the known-item queries of set C.
- **photo_text**: pairs A -> B (same category path and group, title TF-IDF >= 0.3, main photos not
  near-identical, each product at most once as A and once as B); the query is the **main photo of
  A** + "Unlike the provided image, the one I want ..." written by the generator. Copied from the
  test M background, with the main photo of A instead of a secondary photo.

The audience enters the prompts and the checks only if `catalog.fields.audience` is set.

Sources: test-c (cells 7, 9, 11, 13, 17), query-sfondo-img-txt (cells 2, 9, 11, 13, 15, 17, 19, 21),
tesi-sfondo-foto-principali (main photo of A).
"""
from __future__ import annotations

import collections
import hashlib
import json
import re
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd

from .catalog import Catalog
from .channels import as_text, clean_text

# ----------------------------------------------------------------------------------------------
# settings (thesis values; all can be changed in the YAML, section `background`)

DEFAULTS = {
    "sample": {"fraction": 0.10, "min": 150, "max": 400},
    "exclude": [],                      # [{file: ..., columns: [...]}]: products never sampled nor paired
    "image_side": 448,
    "generator": {"model": "google/gemma-3-12b-it", "precision": "4bit-fp32", "device_map": "auto"},
    "text": {
        "seed": 20261109,
        "modes": {"recall": 0.5, "need": 0.5},
        "forms": {
            "keywords": {"share": 0.25, "words": [3, 8], "max_new_tokens": 30,
                         "text": "a short keyword-style query of 3 to 8 words, as typed in a search bar (not a full sentence)"},
            "sentence": {"share": 0.50, "words": [10, 25], "max_new_tokens": 60,
                         "text": "one natural sentence of 10 to 25 words, as you would ask a shop assistant"},
            "description": {"share": 0.25, "words": [25, 45], "max_new_tokens": 110,
                            "text": "a conversational description of 25 to 45 words in 2 or 3 sentences, as you would write to a shopping assistant chat"},
        },
        "audience_levels": {"explicit": 0.40, "implicit": 0.20, "unsaid": 0.40},
        "need_desc_words": 120,
        "max_tries": 3,
        "copy_ngram": 4,
        "dup_jaccard": 0.8,
        "generation": {"do_sample": True, "temperature": 0.8, "top_p": 0.95, "top_k": 64},
    },
    "photo_text": {
        "seed": 20261123,
        "size": None,                   # None: same rule as the text sample
        "tfidf_threshold": 0.3,
        "hash_threshold": 10,
        "category_skip_levels": 2,      # thesis: path without root and audience
        "max_pairs_per_group": 400,
        "prefix": "Unlike the provided image, the one I want",
        "min_words": 4,
        "max_words": 20,
        "desc_words": 60,
        "max_tries": 3,
        "max_new_tokens": 50,
        "placeholder_ids": [],          # products whose main photo is a placeholder ("No image available")
        "generation": {"do_sample": True, "temperature": 0.7, "top_p": 0.95, "top_k": 64},
    },
}

PROMPT_NAMES = {"recall": "background_recall", "need": "background_need",
                "examples": "background_examples", "pair": "background_pair"}


def settings_from_config(cfg) -> dict:
    from .config import deep_merge
    return deep_merge(DEFAULTS, cfg.section("background"))


def prompt_texts(cfg) -> dict:
    """The four background prompts (text and sha256) listed under `prompts`."""
    return {k: cfg.prompt(name) for k, name in PROMPT_NAMES.items()}


# ----------------------------------------------------------------------------------------------
# products: strata, exclusions, sample

def quota(spec: dict, n: int, rng) -> list:
    """n values with the shares of `spec`, rounded so that they sum to n, shuffled.

    Source: test-c, cell 7 (`quota`).
    """
    vals = list(spec)
    raw = np.array([spec[v] * n for v in vals])
    cnt = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - cnt))[: n - cnt.sum()]:
        cnt[i] += 1
    out = [v for v, c in zip(vals, cnt) for _ in range(c)]
    return [out[i] for i in rng.permutation(n)]


def stratum(catalog: Catalog, p: dict) -> str:
    """The group field if mapped, else the first category level under the root."""
    g = catalog.get(p, "group")
    if g is not None:
        return str(g)
    cats = catalog.get(p, "categories") or []
    return str(cats[1]) if len(cats) > 1 else (str(cats[0]) if cats else "")


def excluded_ids(cfg, settings: dict) -> set:
    """Product ids listed in the exclusion files (e.g. the products of the test sets)."""
    out = set()
    for e in settings.get("exclude") or []:
        df = pd.read_csv(cfg.resolve(e["file"]), dtype=str, keep_default_na=False)
        for c in e["columns"]:
            out |= {x for x in df[c] if x}
    return out


def sample_size(n_products: int, s: dict) -> int:
    return int(min(s["max"], max(s["min"], round(s["fraction"] * n_products))))


def stratified_sample(catalog: Catalog, n: int, excluded: set, seed: int) -> list[int]:
    """`n` product indices, allocated to the strata in proportion to their size (largest remainder),
    drawn without replacement from the ids sorted alphabetically.

    Source: test-c, cell 7 (`pool`, `rng.choice(pool[g], N_PER_GROUP, replace=False)`), with a
    proportional allocation instead of 50 per group.
    """
    rng = np.random.default_rng(seed)
    pools = collections.defaultdict(list)
    for i, p in enumerate(catalog.products):
        if catalog.get(p, "id") not in excluded:
            pools[stratum(catalog, p)].append(i)
    groups = sorted(pools)
    sizes = np.array([len(pools[g]) for g in groups], float)
    raw = sizes / sizes.sum() * n
    cnt = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - cnt))[: n - cnt.sum()]:
        cnt[i] += 1
    ids = catalog.ids
    out = []
    for g, k in zip(groups, cnt):
        pool = sorted(pools[g], key=lambda i: ids[i])
        out += [int(i) for i in rng.choice(pool, int(k), replace=False)]
    return out


# ----------------------------------------------------------------------------------------------
# text set: profiles, prompts, checks (test-c, cells 7, 11, 13)

GENDER = {"women": ("a woman", "women"), "men": ("a man", "men")}
IMPLICIT_PHRASES = {"women": ["for my wife", "for my mom", "for my sister", "for my daughter", "for my girlfriend", "I'm a mom"],
                    "men": ["for my husband", "for my dad", "for my brother", "for my son", "for my boyfriend", "as a guy"]}
GENDER_WORDS = {"women", "woman", "women's", "woman's", "womens", "ladies", "lady", "men", "man", "men's", "man's", "mens", "male", "female"}
IMPLICIT_CUES = {"women": {"wife", "girlfriend", "mom", "mother", "mum", "sister", "daughter", "grandma", "grandmother", "aunt", "niece",
                           "she", "her", "girl", "gal", "bride"},
                 "men": {"husband", "boyfriend", "dad", "father", "brother", "son", "grandpa", "grandfather", "uncle", "nephew",
                         "he", "him", "his", "guy", "boy", "groom"}}


def audience_txt(level: str, aud: str | None, cue: str | None = None) -> str:
    """Source: test-c, cell 11 (`audience_txt`). Without a known audience: "Do not say who it is for."."""
    if level == "unsaid" or aud not in GENDER:
        return "Do not say who it is for."
    who, word = GENDER[aud]
    return {"explicit": f"Make clear that it is for {who}, using a word like '{word}'.",
            "implicit": f"Include the phrase '{cue}' (or a natural variation of it) to make clear who it is for, "
                        f"without using the words woman, women, man, men, male or female."}[level]


def text_profiles(catalog: Catalog, sample: Sequence[int], st: dict, audience_on: bool) -> list[dict]:
    """One profile per sampled product: mode (quota per stratum), form and audience level (quotas).

    Source: test-c, cell 7 (`known`, quotas, implicit cues with a separate seed).
    """
    t = st["text"]
    rng = np.random.default_rng(t["seed"])
    by_group = collections.defaultdict(list)
    for i in sample:
        by_group[stratum(catalog, catalog.products[i])].append(i)
    rows = []
    for g in sorted(by_group):
        modes = quota(t["modes"], len(by_group[g]), rng)
        rows += [{"seed_idx": i, "seed_id": catalog.ids[i], "group": g, "mode": m} for i, m in zip(by_group[g], modes)]
    forms = quota({f: v["share"] for f, v in t["forms"].items()}, len(rows), rng)
    levels = quota(t["audience_levels"], len(rows), rng) if audience_on else ["unsaid"] * len(rows)
    rng_imp = np.random.default_rng(t["seed"] + 2)
    for k, (r, f, a) in enumerate(zip(rows, forms, levels)):
        aud = catalog.get(catalog.products[r["seed_idx"]], "audience") if audience_on else None
        if a != "unsaid" and aud not in GENDER:   # audience values without gender words: nothing to say
            a = "unsaid"
        r.update(k=k, form=f, audience_level=a, audience=aud)
        if a == "implicit":
            r["cue"] = str(rng_imp.choice(IMPLICIT_PHRASES[aud]))
    return rows


words = lambda s: re.findall(r"[a-z0-9]+(?:'[a-z]+)?", s.lower())


def clean_line(s: str) -> str:
    """Source: test-c, cell 13."""
    s = s.translate(str.maketrans({"’": "'", "‘": "'", "“": '"', "”": '"', "–": "-", "—": "-"}))
    s = s.strip().strip('"').strip("'").strip()
    s = re.sub(r"^\s*(?:[-*•]|\d+[.)])\s*", "", s)
    return " ".join(s.split()).strip('"').strip()


def ngrams(ws, n=4):
    return {tuple(ws[i:i + n]) for i in range(len(ws) - n + 1)}


def jaccard(a, b):
    a, b = set(words(a)), set(words(b))
    return len(a & b) / max(1, len(a | b))


def check_text(q: str, r: dict, raw: str, catalog: Catalog, st: dict, accepted: list, existing: Sequence[str] = ()) -> list[str]:
    """Automatic checks of a known-item query. Source: test-c, cell 13 (`check`)."""
    t = st["text"]
    errs = []
    if not q:
        return ["empty"]
    if len([l for l in raw.split("\n") if l.strip()]) > 1:
        errs.append("several lines")
    n = len(q.split())
    lo, hi = t["forms"][r["form"]]["words"]
    if not lo <= n <= hi:
        errs.append(f"length {n} (form {r['form']})")
    if any(ord(c) > 127 for c in q):
        errs.append("non ascii")
    gw = bool(set(words(q)) & GENDER_WORDS)
    if r["audience_level"] == "explicit" and not gw:
        errs.append("explicit audience missing")
    if r["audience_level"] != "explicit" and gw and r.get("audience") in GENDER:
        errs.append(f"gender word with audience {r['audience_level']}")
    if r["audience_level"] == "implicit" and not set(words(q)) & IMPLICIT_CUES[r["audience"]]:
        errs.append("implicit audience missing")
    p = catalog.products[r["seed_idx"]]
    m = t["copy_ngram"]
    if ngrams(words(q), m) & (ngrams(words(as_text(catalog.get(p, "title"))), m) | ngrams(words(clean_text(catalog.get(p, "description"))), m)):
        errs.append("copied from title or description")
    if any(jaccard(q, x) >= t["dup_jaccard"] for x in accepted):
        errs.append("duplicate of a new query")
    elif any(jaccard(q, x) >= t["dup_jaccard"] for x in existing):
        errs.append("duplicate of an existing query")
    return errs


def text_content(r: dict, catalog: Catalog, prompts: dict, st: dict) -> list[dict]:
    """Message of the generator: product photo + prompt. Source: test-c, cell 13 (`content_of`)."""
    from PIL import Image
    t = st["text"]
    p = catalog.products[r["seed_idx"]]
    common = dict(form=t["forms"][r["form"]]["text"], audience=audience_txt(r["audience_level"], r.get("audience"), r.get("cue")),
                  examples=prompts["examples"].text)
    img = {"type": "image", "image": Image.open(catalog.image_path(p)).convert("RGB")}
    if r["mode"] == "recall":
        return [img, {"type": "text", "text": prompts["recall"].text.format(**common)}]
    desc = " ".join(clean_text(catalog.get(p, "description")).split()[:t["need_desc_words"]]) or "(none)"
    return [img, {"type": "text", "text": prompts["need"].text.format(description=desc, **common)}]


def gen_one_text(r: dict, generate: Callable, catalog: Catalog, prompts: dict, st: dict, accepted: list, existing=()):
    """Up to `max_tries` attempts with different seeds; (query, attempts, flagged).

    Source: test-c, cell 13 (`gen_one`): the best attempt is kept and flagged if none is valid.
    """
    t = st["text"]
    log = []
    for a in range(t["max_tries"]):
        seed = t["seed"] + 1000 * a + r["k"]
        raw = generate(text_content(r, catalog, prompts, st), seed, t["forms"][r["form"]]["max_new_tokens"], **t["generation"])
        q = clean_line(raw.split("\n")[0]) if raw.strip() else ""
        errs = check_text(q, r, raw, catalog, st, accepted, existing)
        log.append({"seed": seed, "raw": raw, "query": q, "errors": errs})
        if not errs:
            return q, log, False
    best = min(log, key=lambda x: len(x["errors"]))
    return best["query"], log, True


def _read_checkpoint(path: Path, key: str) -> dict:
    done = {}
    if path.exists():
        for l in open(path, encoding="utf-8"):
            try:
                rec = json.loads(l)
            except json.JSONDecodeError:  # line cut by an interruption
                continue
            done.setdefault(rec[key], rec)
    return done


def generate_text_set(catalog: Catalog, generate: Callable, prompts: dict, st: dict, sample: Sequence[int],
                      out_dir: Path, audience_on: bool, existing: Sequence[str] = (), progress: bool = False) -> pd.DataFrame:
    """Text background set with a checkpoint (`text_checkpoint.jsonl`): an interrupted run restarts
    from the missing queries. Source: test-c, cell 17 (`run_phase`)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = text_profiles(catalog, sample, st, audience_on)
    ckpt = out_dir / "text_checkpoint.jsonl"
    done = _read_checkpoint(ckpt, "k")
    accepted = [rec["query"] for rec in done.values()]
    it = rows
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(rows, desc="text queries")
    with open(ckpt, "a", encoding="utf-8") as f:
        for r in it:
            if r["k"] in done:
                continue
            q, log, flag = gen_one_text(r, generate, catalog, prompts, st, accepted, existing)
            rec = {**r, "query": q, "attempts": len(log), "flagged": flag, "log": log}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            done[r["k"]] = rec
            accepted.append(q)
    out = pd.DataFrame([{**{c: done[r["k"]].get(c) for c in ("seed_id", "group", "mode", "form", "audience_level", "query", "flagged", "attempts")}}
                        for r in rows])
    out.insert(0, "query_id", [f"G_{i + 1:03d}" for i in range(len(out))])
    out.to_csv(out_dir / "text.csv", index=False)
    return out


# ----------------------------------------------------------------------------------------------
# photo + text set: pairs (query-sfondo-img-txt, cells 9, 11, 13, 15)

def phash(path, size: int = 32, keep: int = 8) -> np.ndarray:
    """Perceptual hash (DCT). Source: query-sfondo-img-txt, cell 9."""
    from PIL import Image
    from scipy.fft import dctn
    a = np.asarray(Image.open(path).convert("L").resize((size, size), Image.LANCZOS), dtype=np.float64)
    d = dctn(a, norm="ortho")[:keep, :keep].ravel()
    return d[1:] > np.median(d[1:])


def main_hashes(catalog: Catalog, progress: bool = False) -> np.ndarray:
    it = catalog.products
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(it, desc="hash of main photos")
    return np.stack([phash(catalog.image_path(p)) for p in it])


def candidate_pairs(catalog: Catalog, hashes: np.ndarray, excluded: set, st: dict) -> pd.DataFrame:
    """Ordered pairs A -> B: same category path (without the first `category_skip_levels` levels)
    and same stratum, title TF-IDF >= threshold, main photos not near-identical, A and B free.

    Source: query-sfondo-img-txt, cell 11, without the condition that A has a valid secondary photo
    (the query photo is now the main photo of A).
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    s = st["photo_text"]
    titles = [" ".join(as_text(catalog.get(p, "title")).split()) for p in catalog.products]
    X = TfidfVectorizer(stop_words="english", min_df=2).fit_transform(titles)
    SIM = (X @ X.T).toarray()
    np.fill_diagonal(SIM, 0)
    k = s["category_skip_levels"]
    cat_key = np.array([" > ".join((catalog.get(p, "categories") or [])[k:]) for p in catalog.products])
    grp = np.array([stratum(catalog, p) for p in catalog.products])
    aud = np.array([str(catalog.get(p, "audience")) for p in catalog.products])
    free = ~np.isin(np.array(catalog.ids), list(excluded))
    cand = free[:, None] & free[None, :] & (SIM >= s["tfidf_threshold"]) & (cat_key[:, None] == cat_key[None, :]) & (grp[:, None] == grp[None, :])
    ii, jj = np.where(cand)
    hd = (hashes[ii] != hashes[jj]).sum(1)
    keep = hd > s["hash_threshold"]
    pairs = pd.DataFrame({"r": ii[keep], "t": jj[keep], "sim": SIM[ii[keep], jj[keep]], "hash_main": hd[keep]})
    pairs["group"] = grp[pairs["r"]]
    pairs["audience_diff"] = aud[pairs["r"]] != aud[pairs["t"]]
    return pairs


def order_pairs(pairs: pd.DataFrame, st: dict) -> pd.DataFrame:
    """Per group, pairs in random order; each product at most once as A and once as B.

    Source: query-sfondo-img-txt, cell 13.
    """
    s = st["photo_text"]
    rng = np.random.default_rng(s["seed"])
    ordered = []
    for g, d in pairs.groupby("group"):
        d = d.iloc[rng.permutation(len(d))]
        used_r, used_t, used_pair, k = set(), set(), set(), 0
        for r in d.itertuples(index=False):
            pair = frozenset((r.r, r.t))
            if r.r in used_r or r.t in used_t or pair in used_pair:
                continue
            used_r.add(r.r)
            used_t.add(r.t)
            used_pair.add(pair)
            ordered.append({**r._asdict(), "pos": k})
            k += 1
            if k >= s["max_pairs_per_group"]:
                break
    return pd.DataFrame(ordered)


def placeholder_products(catalog: Catalog, hashes: np.ndarray, st: dict) -> set:
    """Products whose main photo is close (hash) to a known placeholder photo.

    Source: query-sfondo-img-txt, cell 15 (`NO_IMG`); the ids come from the YAML.
    """
    s = st["photo_text"]
    idx = {p: i for i, p in enumerate(catalog.ids)}
    ids = [p for p in (s.get("placeholder_ids") or []) if p in idx]  # ids of another catalog are ignored
    if not ids:
        return set()
    ph = hashes[[idx[p] for p in ids]]
    bad = ((hashes[:, None, :] != ph[None]).sum(-1) <= s["hash_threshold"]).any(1)
    return set(np.array(catalog.ids)[bad])


def group_targets(avail: dict, n: int) -> dict:
    """Level filling: the groups with fewer pairs give all they have, the others share the rest.

    Source: query-sfondo-img-txt, cell 15 (`TARGET`).
    """
    target, left, gs = {}, n, sorted(avail, key=avail.get)
    for k, g in enumerate(gs):
        target[g] = min(avail[g], left // (len(gs) - k))
        left -= target[g]
    return target


GENERIC = {"women", "womens", "men", "mens", "the", "and", "for", "inc", "llc", "ltd", "co", "company", "fashion", "shoes", "shoe",
           "apparel", "clothing", "sport", "sports", "brand", "collection", "official", "store", "unisex", "girls", "boys"}


def _words(s):
    return re.findall(r"[a-z0-9]+", str(s).lower().replace("'", ""))


def brand_words(catalog: Catalog, p: dict) -> set:
    """Source: query-sfondo-img-txt, cell 17 (`brand_words`)."""
    d = catalog.get(p, "details") or {}
    w = {x for k in ("Manufacturer", "Brand", "Brand Name") if d.get(k) for x in _words(d[k])}
    t = _words(as_text(catalog.get(p, "title")))
    if t:
        w.add(t[0])
    return {x for x in w if len(x) >= 3 and x not in GENERIC}


def clean_completion(raw: str) -> str:
    """Source: query-sfondo-img-txt, cell 17."""
    s = (raw.strip().split("\n")[0] if raw.strip() else "").strip().strip('"').strip("'").strip()
    s = re.sub(r"(?i)^unlike the provided image,?\s*", "", s)
    s = re.sub(r"(?i)^the one i want\s*", "", s)
    return s.strip().lstrip(".…").strip().rstrip(".").strip()


def check_completion(s: str, r, catalog: Catalog, st: dict) -> list[str]:
    """Source: query-sfondo-img-txt, cell 17 (`check`)."""
    c = st["photo_text"]
    errs = []
    if not s:
        errs.append("empty")
    elif s.upper().startswith("NONE"):
        errs.append("NONE")
    else:
        n = len(s.split())
        if not c["min_words"] <= n <= c["max_words"]:
            errs.append(f"length {n}")
        hit = set(_words(s)) & (brand_words(catalog, catalog.products[r.r]) | brand_words(catalog, catalog.products[r.t]))
        if hit:
            errs.append("brand: " + ", ".join(sorted(hit)))
    return errs


def pair_content(r, catalog: Catalog, prompts: dict, st: dict, audience_on: bool) -> list[dict]:
    """Main photo of A, main photo of B, prompt. Source: query-sfondo-img-txt, cell 17 (`content_of`),
    with the main photo of A instead of the secondary one."""
    from .encoders import load_image
    c = st["photo_text"]
    pr, pt = catalog.products[r.r], catalog.products[r.t]
    title = lambda p: " ".join(as_text(catalog.get(p, "title")).split())
    for_aud = lambda p: f" (for {catalog.get(p, 'audience')})" if audience_on else ""
    desc = " ".join(clean_text(catalog.get(pt, "description")).split()[:c["desc_words"]]) or "(none)"
    txt = prompts["pair"].text.format(title_r=title(pr), for_aud_r=for_aud(pr), title_t=title(pt), for_aud_t=for_aud(pt),
                                      desc_t=desc, min_w=c["min_words"], max_w=c["max_words"])
    side = st["image_side"]
    return [{"type": "image", "image": load_image(catalog.image_path(pr), side)},
            {"type": "image", "image": load_image(catalog.image_path(pt), side)},
            {"type": "text", "text": txt}]


def generate_photo_text_set(catalog: Catalog, generate: Callable, prompts: dict, st: dict, ordered: pd.DataFrame,
                            targets: dict, bad: set, out_dir: Path, audience_on: bool, progress: bool = False) -> pd.DataFrame:
    """Per group, pairs in order until the target of valid texts; checkpoint `photo_text_checkpoint.csv`.

    Source: query-sfondo-img-txt, cells 17 (loop, seeds), 19 (set), 21 (columns).
    """
    c = st["photo_text"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = np.array(catalog.ids)
    ordered = ordered.copy()
    ordered["r_id"], ordered["t_id"] = ids[ordered["r"]], ids[ordered["t"]]
    ckpt = out_dir / "photo_text_checkpoint.csv"
    done = pd.read_csv(ckpt, dtype={"r_id": str, "t_id": str}) if ckpt.exists() else \
        pd.DataFrame(columns=["group", "pos", "r_id", "t_id", "ok"])
    done_keys = set(zip(done["r_id"], done["t_id"]))
    groups = sorted(ordered["group"].unique())
    for g, d in ordered.groupby("group"):
        acc = int(((done["group"] == g) & done["ok"].astype(bool) & ~done["t_id"].isin(bad) & ~done["r_id"].isin(bad)).sum())
        it = list(d.sort_values("pos").itertuples(index=False))
        if progress:
            from tqdm.auto import tqdm
            it = tqdm(it, desc=str(g))
        for r in it:
            if acc >= targets.get(g, 0):
                break
            if r.t_id in bad or r.r_id in bad or (r.r_id, r.t_id) in done_keys:
                continue
            log = []
            for a in range(c["max_tries"]):
                seed = c["seed"] + 100000 * a + 10 * int(r.pos) + groups.index(g)
                raw = generate(pair_content(r, catalog, prompts, st, audience_on), seed, c["max_new_tokens"], **c["generation"])
                s = clean_completion(raw)
                errs = check_completion(s, r, catalog, st)
                log.append({"seed": seed, "raw": raw, "completion": s, "errors": "; ".join(errs)})
                if not errs:
                    break
            ok = not log[-1]["errors"]
            row = {"group": g, "pos": int(r.pos), "r_id": r.r_id, "t_id": r.t_id, "sim": r.sim,
                   "audience_diff": bool(r.audience_diff), "ok": ok, "attempts": len(log),
                   "text": f"{c['prefix']} {log[-1]['completion']}." if ok else "", "log": json.dumps(log, ensure_ascii=False)}
            pd.DataFrame([row]).to_csv(ckpt, mode="a", header=not ckpt.exists(), index=False)
            acc += ok
    gen = pd.read_csv(ckpt, dtype={"r_id": str, "t_id": str})
    gen["ok"] = gen["ok"].astype(bool) & ~gen["t_id"].isin(bad) & ~gen["r_id"].isin(bad)
    gen["text"] = gen["text"].fillna("").str.replace(r"want\s*(\.{2,}|…)\s*", "want ", regex=True)
    sel = [d.head(targets[g]) for g, d in gen[gen["ok"]].sort_values(["group", "pos"]).groupby("group") if g in targets]
    bg = pd.concat(sel).sample(frac=1, random_state=c["seed"]).reset_index(drop=True) if sel else gen.iloc[:0]
    img_name = {catalog.ids[i]: catalog.image_path(p).name for i, p in enumerate(catalog.products)}
    out = pd.DataFrame({"query_id": [f"BG_{k:03d}" for k in range(1, len(bg) + 1)], "group": bg["group"],
                        "ref_id": bg["r_id"], "image": bg["r_id"].map(img_name), "seed_id": bg["t_id"],
                        "text": bg["text"], "sim": bg["sim"], "audience_diff": bg["audience_diff"]})
    out.to_csv(out_dir / "photo_text.csv", index=False)
    return out


# ----------------------------------------------------------------------------------------------
# generator and the whole run

class GemmaGenerator:
    """Gemma 3 (image + text -> text), 4-bit weights. Source: test-c, cell 9; query-sfondo-img-txt, cell 17."""

    def __init__(self, model: str = "google/gemma-3-12b-it", precision: str = "4bit-fp32", device_map: str = "auto"):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Gemma3ForConditionalGeneration
        self.torch = torch
        self.dtype = torch.float32 if precision == "4bit-fp32" else torch.float16  # fp16 on a T4 can give NaN
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=self.dtype)
        self.model = Gemma3ForConditionalGeneration.from_pretrained(model, quantization_config=bnb, torch_dtype=self.dtype,
                                                                    device_map=device_map).eval()
        self.processor = AutoProcessor.from_pretrained(model)

    def __call__(self, content: list[dict], seed: int, max_new_tokens: int, **gen_kw) -> str:
        with self.torch.inference_mode():
            msgs = [{"role": "user", "content": content}]
            inputs = self.processor.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True, return_dict=True,
                                                        return_tensors="pt").to(self.model.device, dtype=self.dtype)
            n_in = inputs["input_ids"].shape[-1]
            self.torch.manual_seed(seed)
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, **gen_kw)
            return self.processor.decode(out[0][n_in:], skip_special_tokens=True).strip()


def background_dir(cfg) -> Path:
    return cfg.resolve(cfg.data.get("artifacts", "artifacts")) / cfg.section("catalog")["name"] / "background"


def build_background(cfg, catalog: Catalog, generate: Callable | None = None, out_dir: Path | None = None,
                     existing: Sequence[str] = (), progress: bool = False, kinds=("text", "photo_text")) -> dict:
    """Generate the two background sets and write them with a log (settings, prompt hashes, counts)."""
    st = settings_from_config(cfg)
    out_dir = Path(out_dir) if out_dir else background_dir(cfg)
    prompts = prompt_texts(cfg)
    audience_on = cfg.section("catalog").get("fields", {}).get("audience") is not None
    excl = excluded_ids(cfg, st)
    n = sample_size(len(catalog), st["sample"])
    if generate is None:
        generate = GemmaGenerator(**st["generator"])
    out, log = {}, {"settings": st, "prompts_sha256": {k: v.sha256 for k, v in prompts.items()},
                    "excluded_products": len(excl), "audience": audience_on}
    if "text" in kinds:
        sample = stratified_sample(catalog, n, excl, st["text"]["seed"])
        out["text"] = generate_text_set(catalog, generate, prompts, st, sample, out_dir, audience_on, existing, progress)
        log["text"] = {"n": len(out["text"]), "flagged": int(out["text"]["flagged"].sum()),
                       "by_group": out["text"]["group"].value_counts().to_dict()}
    if "photo_text" in kinds:
        hashes = main_hashes(catalog, progress)
        bad = placeholder_products(catalog, hashes, st)
        ordered = order_pairs(candidate_pairs(catalog, hashes, excl, st), st)
        r_id, t_id = np.array(catalog.ids)[ordered["r"]], np.array(catalog.ids)[ordered["t"]]
        usable = ordered[~(pd.Series(t_id).isin(bad).values | pd.Series(r_id).isin(bad).values)]
        targets = group_targets(usable["group"].value_counts().to_dict(), st["photo_text"]["size"] or n)
        out["photo_text"] = generate_photo_text_set(catalog, generate, prompts, st, ordered, targets, bad, out_dir, audience_on, progress)
        log["photo_text"] = {"candidate_pairs": int(len(ordered)), "targets": targets, "n": len(out["photo_text"]),
                             "placeholders": len(bad)}
    (out_dir / "background_log.json").write_text(json.dumps(log, indent=1, default=str), encoding="utf-8")
    return out
