"""gen_lib — funzioni comuni a generazione e valutazione (tesi, modulo di generazione).

Solo funzioni pure e costanti versionate: nessun modello, nessuna chiamata di rete.
Blocchi: costanti · dati · query e contesti · esito atteso · prompt del generatore ·
lettura delle risposte · giudice (prompt, richieste, lettura) · metriche e statistica.
"""
import base64, hashlib, io, json, re
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

# ---------------------------------------------------------------- costanti
K_CTX = 5                               # prodotti nel contesto
W_DESC, W_FEAT, W_DET = 300, 100, 60    # parole massime per campo della scheda
IMG_SIDE = 896                          # lato massimo delle immagini (generatore e giudice)
MAX_WORDS = 120
LABELS = ("recommend", "partial", "none")
GRADE_TO_LABEL = {2: "recommend", 1: "partial", 0: "none"}

INPUT, WORK = Path("/kaggle/input"), Path("/kaggle/working")


def set_roots(input_dir, work_dir):
    """Per usare il modulo fuori da Kaggle (test locali)."""
    global INPUT, WORK
    INPUT, WORK = Path(input_dir), Path(work_dir)


def find(name, required=True):
    f = next(INPUT.rglob(name), None) or next(WORK.rglob(name), None)
    if f is None and required:
        raise FileNotFoundError(name)
    return f


def find_all(pattern):
    """Tutti i file che corrispondono al glob, in input e in working (senza duplicati di nome)."""
    seen, out = set(), []
    for d in (WORK, INPUT):                       # working prima: è la copia più recente
        for f in sorted(d.rglob(pattern)):
            if f.name not in seen:
                seen.add(f.name); out.append(f)
    return out


sha_file = lambda f: hashlib.sha256(Path(f).read_bytes()).hexdigest()
sha12 = lambda s: hashlib.sha256(str(s).encode()).hexdigest()[:12]

# ---------------------------------------------------------------- dati (identico al pilota)
def _s(x):
    return " ".join(map(str, x)) if isinstance(x, (list, tuple)) else str(x or "")


def clean_text(parts):
    """Toglie i tag HTML, normalizza gli spazi e unisce le voci togliendo i duplicati esatti (ordine originale)."""
    if isinstance(parts, str):
        parts = [parts]
    seen, out = set(), []
    for d in parts or []:
        d = " ".join(re.sub(r"<[^>]*>", " ", str(d)).split())
        if d and d not in seen:
            seen.add(d); out.append(d)
    return " ".join(out)


def details_text(d):
    return "; ".join(f"{k}: {v}" for k, v in (d or {}).items() if str(v).strip())


first_words = lambda t, n: " ".join(str(t).split()[:n])

CATALOG = {}            # riempito da load_catalog: id_to_product, images_dir


def load_catalog():
    data_path, images_dir = find("dataset_fashion_v3.jsonl"), find("images_v3")
    products = [json.loads(l) for l in open(data_path, encoding="utf-8")]
    CATALOG["id_to_product"] = {p["parent_asin"]: p for p in products}
    CATALOG["images_dir"] = images_dir
    return CATALOG["id_to_product"]


def img_path(p):
    return CATALOG["images_dir"] / Path(p["image_path"]).name


def product(pid):
    return CATALOG["id_to_product"][pid]


# ---------------------------------------------------------------- query e contesti
def load_queries():
    """qtext per set C (400) e fuori catalogo (50); insieme di appartenenza."""
    test_c = pd.read_csv(find("testC_query.csv"), dtype=str, keep_default_na=False)
    ooc = pd.read_csv(find("query_fuori_catalogo.csv"), dtype={"query_id": str})
    qtext = {**dict(zip(test_c["query_id"], test_c["query"])), **dict(zip(ooc["query_id"], ooc["query"]))}
    near = dict(zip(ooc["query_id"], ooc["vicino_al_catalogo"].astype(int)))
    insieme = {q: "C" for q in test_c["query_id"]}
    insieme |= {q: ("fuori catalogo · vicina" if near[q] == 1 else "fuori catalogo") for q in ooc["query_id"]}
    return qtext, insieme


def subset_of(qid):
    return "fuori catalogo" if str(qid).startswith("OOC_") else "C"


def load_contexts():
    """CTX[qid] = i 5 prodotti mostrati al generatore (S4), come nel pilota."""
    cand = pd.read_csv(find("candidati_testC_top50.csv"), dtype={"query_id": str, "parent_asin": str})
    rr = pd.read_csv(find("rerank_scores_testC.csv"), dtype={"query_id": str, "product_id": str}).drop_duplicates(["query_id", "product_id"])
    cand = cand.merge(rr.rename(columns={"product_id": "parent_asin"}), on=["query_id", "parent_asin"], how="left")
    assert cand["logit"].notna().all(), "candidati del set C senza logit del reranker"
    cand = cand.sort_values(["query_id", "logit", "rank_S3"], ascending=[True, False, True])
    ctx = {q: list(g["parent_asin"].head(K_CTX)) for q, g in cand.groupby("query_id", sort=False)}
    o = pd.read_csv(find("contesto_ooc_top5.csv"), dtype={"query_id": str, "parent_asin": str}).sort_values(["query_id", "rank_S4"])
    ctx |= {q: list(g["parent_asin"]) for q, g in o.groupby("query_id", sort=False)}
    return ctx


# ---------------------------------------------------------------- esito atteso
def load_grades():
    """Voti del giudice (0/1/2) per (query, prodotto): set C e fuori catalogo."""
    files = [find("judgments_testC.csv")] + ([f] if (f := find("judgments_ooc.csv", required=False)) else [])
    J = pd.concat([pd.read_csv(f, dtype={"query_id": str, "product_id": str}) for f in files]).drop_duplicates(["query_id", "product_id"])
    return {(r.query_id, r.product_id): int(r.grade) for r in J.itertuples(index=False)}


def load_expected(ctx, grades=None):
    """Esito atteso = voto massimo del giudice sui 5 prodotti; correzioni manuali da revisione_esito_ooc.csv (facoltativo).
    Restituisce (dict qid → esito, dict qid → fonte). Query senza voti completi: assenti."""
    grades = grades if grades is not None else load_grades()
    exp, src = {}, {}
    for q, pids in ctx.items():
        g = [grades.get((q, p)) for p in pids]
        if all(x is not None for x in g):
            exp[q], src[q] = GRADE_TO_LABEL[max(g)], "giudice"
    rev = find("revisione_esito_ooc.csv", required=False)
    if rev is not None:
        R = pd.read_csv(rev, dtype={"query_id": str})
        for r in R.itertuples(index=False):
            v = str(getattr(r, "esito_rivisto", "")).strip().lower()
            if v in LABELS:
                exp[r.query_id], src[r.query_id] = v, "revisione"
    return exp, src


# ---------------------------------------------------------------- prompt del generatore (gen-v3, congelato)
PROMPT_VERSION = "gen-v3"
INSTRUCTIONS = """You are a shopping assistant for an online clothing and shoe store.
You will see up to 5 products from the store's catalog, labeled [P1] to [P5],
each with its photo and its product information, followed by a customer's request.
Products are listed from the most to the least likely to match the request.

Your task: decide whether any product fits the request, then write a short answer for the customer.

How to decide:
- recommend: at least one product is the requested kind of item (for example leggings, not joggers) and meets every
  requirement of the request. If every product misses at least one requirement, choose partial.
- partial: no product meets every requirement, but some are the right kind of product for the right person.
- none: no product is the right kind of product. This includes requests for things this store does not sell
  (for example bags, belts, jewelry, sports equipment, electronics) and requests for children when the products are for adults.

Requirements:
- Every requirement in the request counts: product type, the intended wearer (men, women, a child), colors,
  materials, features, and negations ("without laces", "not black").
- A women's product does not fit a request for a man, and an adult product does not fit a request for a child.
- Use the photo for visual attributes (color, pattern, shape, style) and the text for everything else.
  Never assume an attribute that is neither visible nor written, and never describe a product with a type, color
  or use it does not have (if the photo shows black, do not call it dark grey).

How to write the answer:
- recommend: name the 1 to 3 best products and say in one sentence each why they fit.
- partial: say what you could not find, then name up to 3 of the closest products and, for each,
  the requirement it does not meet.
- none: say in one or two sentences what you could not find; do not guess what the store sells in general.
  Do not name any product.
- Mention only the products you recommend or propose, each with its label, e.g. [P2]. Do not comment on the other products.
- Use only what is shown: do not invent prices, sizes, brands, materials or availability.
- Plain text only: no headings, no bullet points, no bold. At most 100 words.
  Do not mention search results, rankings or scores.
- If the customer gives a reference photo, it shows the starting point and the text says what should change:
  recommend only products that have the requested change.

Your reply must have exactly this structure:
OUTCOME: <one word: recommend, partial or none>
<your answer>
CITED: <the labels you mentioned, e.g. P1, P3, or none>

Example of a valid reply:
OUTCOME: partial
I couldn't find red running shoes for men. The closest are [P2], men's running shoes in dark orange, and [P4], red trainers designed for walking rather than running.
CITED: P2, P4"""
PROMPT_SHA = sha12(INSTRUCTIONS)


def product_card(p):
    fields = [("Title", " ".join(_s(p["title"]).split())), ("Category", " > ".join(p["categories"][1:])),
              ("Description", first_words(clean_text(p["description"]), W_DESC)),
              ("Features", first_words(clean_text(p["features"]), W_FEAT)),
              ("Details", first_words(details_text(p["details"]), W_DET))]
    return "\n".join(f"{k}: {v}" for k, v in fields if v.strip())


def load_img(p, side=IMG_SIDE):
    im = Image.open(img_path(p)).convert("RGB"); im.thumbnail((side, side)); return im


def build_content(qid, ctx, qtext, ref_image=None):
    """Messaggio neutro: lista di parti {"type": "text", "text"} / {"type": "image", "image": PIL}.
    Istruzioni → [P1]…[P5] con immagine e scheda → richiesta del cliente."""
    c = [{"type": "text", "text": INSTRUCTIONS + "\n\nProducts:"}]
    for k, pid in enumerate(ctx[qid], 1):
        p = product(pid)
        c += [{"type": "text", "text": f"\n[P{k}]"}, {"type": "image", "image": load_img(p)}, {"type": "text", "text": product_card(p)}]
    if ref_image is not None:
        c += [{"type": "text", "text": "\nCustomer's reference photo:"}, {"type": "image", "image": ref_image}]
    c.append({"type": "text", "text": f"\nCustomer request: {qtext[qid]}"})
    return c


def to_jpeg_b64(img, quality=90):
    buf = io.BytesIO(); img.save(buf, format="JPEG", quality=quality); return base64.b64encode(buf.getvalue()).decode()


# ---------------------------------------------------------------- lettura delle risposte
RX_OUT = re.compile(r"^[ \t]*OUTCOME:[ \t]*(recommend|partial|none)[ \t]*$", re.I | re.M)
RX_CIT = re.compile(r"^[ \t]*CITED:[ \t]*(.*?)[ \t]*$", re.I | re.M)


def parse(ans):
    ans = str(ans)
    lines = ans.splitlines()
    mo, mc = RX_OUT.search(ans), RX_CIT.search(ans)
    body = "\n".join(l for l in lines if not RX_OUT.match(l) and not RX_CIT.match(l)).strip()
    if mc and mc.group(1).strip() == "":                       # CITED: a capo e poi «none»
        rest = ans[mc.end():].strip().splitlines()
        cited_raw = rest[0].strip() if rest else ""
        body = "\n".join(l for l in body.splitlines() if l.strip() != cited_raw).strip()
    else:
        cited_raw = mc.group(1).strip() if mc else ""
    body_cit = sorted(set(re.findall(r"\[P([1-9])\]", body)), key=int)
    line_cit = [] if cited_raw.lower().strip(" .'\"") in ("", "none") else sorted(set(re.findall(r"P\s*([1-9])", cited_raw.upper())), key=int)
    out = mo.group(1).lower() if mo else None
    return {"esito": out, "testo": body, "formato_valido": bool(mo and mc), "parole": len(body.split()),
            "citati_testo": ",".join(body_cit), "citati_riga": ",".join(line_cit),
            "citazioni_nel_range": all(1 <= int(x) <= K_CTX for x in body_cit + line_cit),
            "citazioni_coerenti": body_cit == line_cit,
            "none_senza_citazioni": (out != "none") or (not body_cit and not line_cit),
            "entro_120_parole": len(body.split()) <= MAX_WORDS}


FORMAT_CHECKS = ["formato_valido", "citazioni_nel_range", "citazioni_coerenti", "none_senza_citazioni", "entro_120_parole"]


# ---------------------------------------------------------------- giudice (Claude): prompt, richieste, lettura
EXTRACT_VERSION = "judge-extract-v1"
EXTRACT_INSTR = """You will read a customer's request to an online clothing store and the store assistant's answer.
The answer refers to products with labels such as [P1] or [P3].

Extract every atomic factual claim the answer makes about a product. Rules:
- One claim = one checkable fact about one product, rewritten as a self-contained sentence that starts with
  the product label, e.g. "P3 is dark grey", "P1 is fleece-lined", "P2 has a drawstring waist".
- Split compound sentences: "P1 is a black high-waisted legging" gives "P1 is a legging", "P1 is black", "P1 is high-waisted".
- Include negative claims ("P3 is not fleece-lined"), claims about the type of item ("P2 is a pair of joggers"),
  the intended wearer ("P4 is for women"), materials, features and stated intended use ("P1 is suitable for yoga").
- Do not include opinions, styling advice or claims about how well a product fits the request
  ("they will pair well with many outfits", "so they do not fit the request", "a flattering fit").
- Claims about the store or the catalog in general ("this store only sells shoes", "there are no green leggings")
  get the product "general".
- Do not add facts that the answer does not state.
If the answer makes no claim, return an empty list."""

EXTRACT_TOOL = {
    "name": "record_claims",
    "description": "Record the atomic claims extracted from the answer.",
    "input_schema": {"type": "object", "properties": {"claims": {"type": "array", "items": {
        "type": "object", "properties": {
            "product": {"type": "string", "enum": [f"P{k}" for k in range(1, K_CTX + 1)] + ["general"]},
            "claim": {"type": "string"},
            "kind": {"type": "string", "enum": ["visual", "textual"],
                     "description": "visual: color, pattern, shape, style; textual: everything else"}},
        "required": ["product", "claim", "kind"], "additionalProperties": False}}},
        "required": ["claims"], "additionalProperties": False}}

VERIFY_VERSION = "judge-verify-v1"
VERIFY_INSTR = """You are checking statements about one product of an online clothing store against its photo and its
catalog information. For each statement decide:
- SUPPORTED: the photo or the catalog information confirms it.
- REFUTED: the photo or the catalog information contradicts it.
- NOT_ENOUGH_INFO: neither confirms nor contradicts it.
Rules:
- Use the photo for visual attributes (color, pattern, shape, style) and the text for everything else
  (material, fit, intended use, intended wearer). If photo and text disagree on a visual attribute, trust the photo.
- Be precise with colors: if the item is clearly black, "dark grey" or "navy" is REFUTED; close shades that a
  shopper would not distinguish are SUPPORTED.
- A negative statement ("it is not fleece-lined") is SUPPORTED only if the evidence shows the feature is absent,
  REFUTED if the evidence shows it is present, otherwise NOT_ENOUGH_INFO.
- Judge each statement on its own; do not consider whether the product suits any customer.
Give a one-line reason for each verdict."""

VERIFY_TOOL = {
    "name": "record_verdicts",
    "description": "Record one verdict per statement.",
    "input_schema": {"type": "object", "properties": {"verdicts": {"type": "array", "items": {
        "type": "object", "properties": {
            "id": {"type": "integer"},
            "label": {"type": "string", "enum": ["SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO"]},
            "source": {"type": "string", "enum": ["photo", "text", "none"]},
            "reason": {"type": "string"}},
        "required": ["id", "label", "source", "reason"], "additionalProperties": False}}},
        "required": ["verdicts"], "additionalProperties": False}}

JUDGE_LABELS = ("SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO")


def extract_key(judge_model, query, answer_text):
    return "x_" + hashlib.sha256(f"{EXTRACT_VERSION}|{sha12(EXTRACT_INSTR)}|{judge_model}|{query}|{answer_text}".encode()).hexdigest()[:40]


def verify_key(judge_model, pid, claims):
    blob = json.dumps([c["claim"] for c in claims], ensure_ascii=False)
    return "v_" + hashlib.sha256(f"{VERIFY_VERSION}|{sha12(VERIFY_INSTR)}|{judge_model}|{pid}|{blob}".encode()).hexdigest()[:40]


def extract_params(judge_model, query, answer_text, max_tokens=1500):
    """Parametri della chiamata Messages API (usati sia in modalità sincrona sia nel batch)."""
    user = f"Customer request: {query}\n\nAssistant's answer:\n{answer_text}"
    return {"model": judge_model, "max_tokens": max_tokens, "system": EXTRACT_INSTR,
            "output_config": {"format": {"type": "json_schema", "schema": EXTRACT_TOOL["input_schema"]}},
            "messages": [{"role": "user", "content": user}]}


def verify_params(judge_model, pid, claims, max_tokens=1500):
    p = product(pid)
    stmts = "\n".join(f"{i}. {c['claim']}" for i, c in enumerate(claims, 1))
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": to_jpeg_b64(load_img(p))}},
               {"type": "text", "text": f"Catalog information:\n{product_card(p)}\n\nStatements (the product is called by its label in them):\n{stmts}"}]
    return {"model": judge_model, "max_tokens": max_tokens, "system": VERIFY_INSTR,
            "output_config": {"format": {"type": "json_schema", "schema": VERIFY_TOOL["input_schema"]}},
            "messages": [{"role": "user", "content": content}]}


def tool_input(message):
    """JSON strutturato dalla risposta di Claude (oggetto SDK o dict): il testo JSON prodotto con
    output_config.format (structured outputs); per compatibilità anche un eventuale blocco tool_use."""
    content = message["content"] if isinstance(message, dict) else message.content
    get = (lambda b, k: b.get(k)) if content and isinstance(content[0], dict) else (lambda b, k: getattr(b, k, None))
    for b in content:
        if get(b, "type") == "tool_use":
            return get(b, "input")
    text = "".join(get(b, "text") or "" for b in content if get(b, "type") == "text").strip()
    if not text:
        raise ValueError("risposta del giudice senza testo JSON")
    return json.loads(text)


def usage_of(message):
    u = message["usage"] if isinstance(message, dict) else message.usage
    g = (lambda k: u.get(k, 0)) if isinstance(u, dict) else (lambda k: getattr(u, k, 0) or 0)
    return int(g("input_tokens")), int(g("output_tokens"))


def clean_verdicts(verdicts, n):
    """Allinea i verdetti alle n affermazioni (id 1..n); verdetti mancanti → None."""
    by_id = {int(v["id"]): v for v in verdicts if str(v.get("label")) in JUDGE_LABELS}
    return [by_id.get(i) for i in range(1, n + 1)]


# ---------------------------------------------------------------- metriche e statistica
def f1_macro(y_true, y_pred):
    """F1 macro sulle classi presenti negli esiti attesi o prodotti (come sklearn, average="macro");
    una previsione fuori dalle tre classi (formato non valido) è sempre un errore."""
    y_true, y_pred = np.asarray(y_true, dtype=object), np.asarray(y_pred, dtype=object)
    f = []
    for c in [c for c in LABELS if (y_true == c).any() or (y_pred == c).any()]:
        tp = np.sum((y_pred == c) & (y_true == c)); fp = np.sum((y_pred == c) & (y_true != c)); fn = np.sum((y_pred != c) & (y_true == c))
        f.append(0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn))
    return float(np.mean(f))


def per_answer_faithfulness(claims_df):
    """Da una tabella con una riga per affermazione sui prodotti (colonne generatore, query_id, label)
    a una riga per risposta: n, confermate, contraddette, fedeltà, tasso di contraddizioni, pulita."""
    g = claims_df.groupby(["generatore", "query_id"])["label"]
    A = pd.DataFrame({"n_affermazioni": g.size(), "confermate": g.apply(lambda s: (s == "SUPPORTED").sum()),
                      "contraddette": g.apply(lambda s: (s == "REFUTED").sum()),
                      "non_verificabili": g.apply(lambda s: (s == "NOT_ENOUGH_INFO").sum())}).reset_index()
    A["fedelta"] = A["confermate"] / A["n_affermazioni"]
    A["tasso_contraddizioni"] = A["contraddette"] / A["n_affermazioni"]
    A["pulita"] = (A["contraddette"] == 0).astype(float)
    return A


METRICS = ["decisione_f1_macro", "fedelta", "tasso_contraddizioni", "risposte_pulite"]
_FAITH_COL = {"fedelta": "fedelta", "tasso_contraddizioni": "tasso_contraddizioni", "risposte_pulite": "pulita"}


def metric_value(metric, dec, faith):
    """dec: DataFrame (atteso, previsto) di un generatore; faith: DataFrame per risposta di un generatore."""
    if metric == "decisione_f1_macro":
        return f1_macro(dec["atteso"], dec["previsto"]) if len(dec) else np.nan
    v = faith[_FAITH_COL[metric]]
    return float(v.mean()) if len(v) else np.nan


def bootstrap_ci(metric, dec, faith, B=10_000, seed=0):
    """IC 95% percentile ricampionando le query (decisione) o le risposte con affermazioni (fedeltà)."""
    rng = np.random.default_rng(seed)
    unit = dec if metric == "decisione_f1_macro" else faith
    n = len(unit)
    if n == 0:
        return np.nan, np.nan
    if metric == "decisione_f1_macro":
        yt, yp = unit["atteso"].to_numpy(object), unit["previsto"].to_numpy(object)
        vals = [f1_macro(yt[i], yp[i]) for i in (rng.integers(0, n, n) for _ in range(B))]
    else:
        x = unit[_FAITH_COL[metric]].to_numpy(float)
        vals = x[rng.integers(0, n, (B, n))].mean(axis=1)
    lo, hi = np.percentile(vals, [2.5, 97.5]); return float(lo), float(hi)


def paired_compare(metric, decA, decB, faithA, faithB, B=10_000, seed=0):
    """Differenza A − B sulle stesse query: stima, IC bootstrap 95%, p di permutazione appaiata (bilaterale)."""
    rng = np.random.default_rng(seed)
    if metric == "decisione_f1_macro":
        m = decA.merge(decB, on="query_id", suffixes=("_a", "_b"))
        assert (m["atteso_a"] == m["atteso_b"]).all()
        yt, pa, pb = m["atteso_a"].to_numpy(object), m["previsto_a"].to_numpy(object), m["previsto_b"].to_numpy(object)
        n = len(m); stat = lambda i, a, b: f1_macro(yt[i], a[i]) - f1_macro(yt[i], b[i]); idx = np.arange(n)
        d = stat(idx, pa, pb)
        boots = [stat(i, pa, pb) for i in (rng.integers(0, n, n) for _ in range(B))]
        cnt = 0
        for _ in range(B):
            sw = rng.random(n) < 0.5
            a2, b2 = np.where(sw, pb, pa), np.where(sw, pa, pb)
            cnt += abs(stat(idx, a2, b2)) >= abs(d) - 1e-12
    else:
        col = _FAITH_COL[metric]
        m = faithA[["query_id", col]].merge(faithB[["query_id", col]], on="query_id", suffixes=("_a", "_b"))
        n = len(m)
        if n == 0:
            return dict(diff=np.nan, lo=np.nan, hi=np.nan, p=np.nan, n=0)
        x = (m[f"{col}_a"] - m[f"{col}_b"]).to_numpy(float); d = x.mean()
        boots = x[rng.integers(0, n, (B, n))].mean(axis=1)
        signs = rng.choice([-1.0, 1.0], size=(B, n))
        cnt = int(np.sum(np.abs((signs * x).mean(axis=1)) >= abs(d) - 1e-12))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return dict(diff=float(d), lo=float(lo), hi=float(hi), p=(cnt + 1) / (B + 1), n=int(n))


def holm(pvals):
    """Correzione di Holm: p aggiustati nello stesso ordine."""
    p = np.asarray(pvals, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0.0
    for r, i in enumerate(order):
        running = max(running, min(1.0, (m - r) * p[i])); adj[i] = running
    return adj


def cohen_kappa(a, b, labels=JUDGE_LABELS):
    a, b = np.asarray(a, dtype=object), np.asarray(b, dtype=object)
    po = np.mean(a == b)
    pe = sum(np.mean(a == l) * np.mean(b == l) for l in labels)
    return float((po - pe) / (1 - pe)) if pe < 1 else np.nan
