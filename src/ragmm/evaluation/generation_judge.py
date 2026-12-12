"""Judge of the generation (Claude): (1) extraction of the atomic claims of an answer (text only),
(2) verification of each product's claims against its photo and card. Structured outputs
(`output_config.format` with a JSON schema); requests cached by a key that depends on the judge
version, the prompt text, the judge model and the content, so a cached request is never paid twice;
synchronous calls or the Batch API.

The verification shows the judge the same product cards as the generator (decided with the author;
the thesis pilot used gen_lib's 300/100/60-word cards, version judge-verify-v1): version judge-verify-v2,
so the verification keys differ from gen_lib's.

Source: gen_lib.py (versions, schemas, keys, `extract_params`, `verify_params`, `tool_input`,
`usage_of`, `clean_verdicts`) and generation-eval.ipynb cells 12 (cache, sync and batch calls),
14 (extraction) and 16 (verification). Column names in English (prodotto -> product,
affermazione -> claim, tipo -> kind, citato -> cited, fonte -> source, motivazione -> reason).
"""
from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from typing import Callable

import pandas as pd

from ..catalog import Catalog
from ..generation.prompt import K_CTX, load_img, product_card, product_of, sha12, to_jpeg_b64

EXTRACT_VERSION = "judge-extract-v1"
VERIFY_VERSION = "judge-verify-v2"   # v1 (gen_lib): cards of 300/100/60 words; v2: the generator's cards
JUDGE_LABELS = ("SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO")

EXTRACT_SCHEMA = {"type": "object", "properties": {"claims": {"type": "array", "items": {
    "type": "object", "properties": {
        "product": {"type": "string", "enum": [f"P{k}" for k in range(1, K_CTX + 1)] + ["general"]},
        "claim": {"type": "string"},
        "kind": {"type": "string", "enum": ["visual", "textual"],
                 "description": "visual: color, pattern, shape, style; textual: everything else"}},
    "required": ["product", "claim", "kind"], "additionalProperties": False}}},
    "required": ["claims"], "additionalProperties": False}

VERIFY_SCHEMA = {"type": "object", "properties": {"verdicts": {"type": "array", "items": {
    "type": "object", "properties": {
        "id": {"type": "integer"},
        "label": {"type": "string", "enum": ["SUPPORTED", "REFUTED", "NOT_ENOUGH_INFO"]},
        "source": {"type": "string", "enum": ["photo", "text", "none"]},
        "reason": {"type": "string"}},
    "required": ["id", "label", "source", "reason"], "additionalProperties": False}}},
    "required": ["verdicts"], "additionalProperties": False}


def extract_key(extract_instr: str, judge_model: str, query: str, answer_text: str) -> str:
    """Source: gen_lib.py (`extract_key`)."""
    return "x_" + hashlib.sha256(f"{EXTRACT_VERSION}|{sha12(extract_instr)}|{judge_model}|{query}|{answer_text}".encode()).hexdigest()[:40]


def verify_key(verify_instr: str, judge_model: str, pid: str, claims: list[dict]) -> str:
    """Source: gen_lib.py (`verify_key`)."""
    blob = json.dumps([c["claim"] for c in claims], ensure_ascii=False)
    return "v_" + hashlib.sha256(f"{VERIFY_VERSION}|{sha12(verify_instr)}|{judge_model}|{pid}|{blob}".encode()).hexdigest()[:40]


def extract_params(extract_instr: str, judge_model: str, query: str, answer_text: str, max_tokens: int = 1500) -> dict:
    """Messages API parameters (sync and batch). Source: gen_lib.py (`extract_params`)."""
    user = f"Customer request: {query}\n\nAssistant's answer:\n{answer_text}"
    return {"model": judge_model, "max_tokens": max_tokens, "system": extract_instr,
            "output_config": {"format": {"type": "json_schema", "schema": EXTRACT_SCHEMA}},
            "messages": [{"role": "user", "content": user}]}


def verify_params(verify_instr: str, judge_model: str, catalog: Catalog, pid: str, claims: list[dict], max_tokens: int = 1500,
                  words: dict | None = None) -> dict:
    """Source: gen_lib.py (`verify_params`)."""
    p = product_of(catalog, pid)
    stmts = "\n".join(f"{i}. {c['claim']}" for i, c in enumerate(claims, 1))
    content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": to_jpeg_b64(load_img(catalog, p))}},
               {"type": "text", "text": f"Catalog information:\n{product_card(catalog, p, words)}\n\nStatements (the product is called by its label in them):\n{stmts}"}]
    return {"model": judge_model, "max_tokens": max_tokens, "system": verify_instr,
            "output_config": {"format": {"type": "json_schema", "schema": VERIFY_SCHEMA}},
            "messages": [{"role": "user", "content": content}]}


def tool_input(message) -> dict:
    """The structured JSON of a Claude answer (SDK object or dict): the JSON text of `output_config.format`,
    or a `tool_use` block for compatibility. Source: gen_lib.py (`tool_input`)."""
    content = message["content"] if isinstance(message, dict) else message.content
    get = (lambda b, k: b.get(k)) if content and isinstance(content[0], dict) else (lambda b, k: getattr(b, k, None))
    for b in content:
        if get(b, "type") == "tool_use":
            return get(b, "input")
    text = "".join(get(b, "text") or "" for b in content if get(b, "type") == "text").strip()
    if not text:
        raise ValueError("judge answer without JSON text")
    return json.loads(text)


def usage_of(message) -> tuple[int, int]:
    """Source: gen_lib.py (`usage_of`)."""
    u = message["usage"] if isinstance(message, dict) else message.usage
    g = (lambda k: u.get(k, 0)) if isinstance(u, dict) else (lambda k: getattr(u, k, 0) or 0)
    return int(g("input_tokens")), int(g("output_tokens"))


def clean_verdicts(verdicts, n: int) -> list:
    """Verdicts aligned to the n claims (ids 1..n); missing ones -> None. Source: gen_lib.py."""
    by_id = {int(v["id"]): v for v in verdicts if str(v.get("label")) in JUDGE_LABELS}
    return [by_id.get(i) for i in range(1, n + 1)]


class JudgeRunner:
    """Cached calls to Claude. `client` = `anthropic.Anthropic(...)` or a stand-in with
    `messages.create` (and `messages.batches` for the batch mode).

    Source: generation-eval, cell 12 (`load_cache`, `save_entry`, `with_extra`, `call_sync`, `run_requests`).
    """

    def __init__(self, client, work_dir: str | Path, mode: str = "sync", extra: dict | None = None,
                 sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = print):
        self.client, self.work, self.mode = client, Path(work_dir), mode
        self.extra = dict(extra or {})
        self.sleep, self.log = sleep, log

    def load_cache(self, name: str, extra_dirs=()) -> dict:
        C = {}
        files = [self.work / name] + [f for d in extra_dirs for f in sorted(Path(d).rglob(name))]
        for f in files:
            if f.exists():
                for line in open(f, encoding="utf-8"):
                    e = json.loads(line)
                    C.setdefault(e["key"], e)
        if C and not (self.work / name).exists():
            with open(self.work / name, "w", encoding="utf-8") as fo:
                for e in C.values():
                    fo.write(json.dumps(e, ensure_ascii=False) + "\n")
        return C

    def save_entry(self, name: str, C: dict, key: str, message, mode: str) -> None:
        e = {"key": key, "mode": mode, "message": message if isinstance(message, dict) else message.model_dump(mode="json")}
        C[key] = e
        with open(self.work / name, "a", encoding="utf-8") as fo:
            fo.write(json.dumps(e, ensure_ascii=False) + "\n")

    def with_extra(self, params: dict) -> dict:
        return {**params, **self.extra}

    def call_sync(self, params: dict):
        import anthropic
        for attempt in range(5):
            try:
                return self.client.messages.create(**self.with_extra(params))
            except anthropic.BadRequestError as e:
                if "temperature" in str(e) and "temperature" in self.extra:
                    self.log("the model does not accept temperature: removed")
                    self.extra = {k: v for k, v in self.extra.items() if k != "temperature"}
                    continue
                raise
            except (anthropic.RateLimitError, anthropic.APIConnectionError, anthropic.InternalServerError, anthropic.APITimeoutError) as e:
                if attempt == 4:
                    raise
                self.log(f"retry: {type(e).__name__}")
                self.sleep(5 * 2 ** attempt)

    def run_requests(self, stage: str, reqs: dict, cache_name: str, extra_dirs=()) -> dict:
        """reqs: key -> parameters; returns the updated cache."""
        C = self.load_cache(cache_name, extra_dirs)
        todo = {k: p for k, p in reqs.items() if k not in C}
        self.log(f"{stage}: {len(reqs)} requests, {len(reqs) - len(todo)} cached, {len(todo)} to do ({self.mode})")
        if not todo:
            return C
        if self.client is None:
            raise RuntimeError(f"{stage}: {len(todo)} requests are not in the cache and no client was given")
        if self.mode == "sync":
            for k, p in todo.items():
                self.save_entry(cache_name, C, k, self.call_sync(p), "sync")
            return C
        state_f = self.work / f"batch_{stage}.json"
        state = json.load(open(state_f)) if state_f.exists() else None
        if state is None or not set(state["keys"]) & set(todo):
            b = self.client.messages.batches.create(requests=[{"custom_id": k, "params": self.with_extra(p)} for k, p in todo.items()])
            state = {"id": b.id, "keys": list(todo)}
            json.dump(state, open(state_f, "w"))
            self.log(f"batch created: {b.id}")
        else:
            self.log(f"resuming batch {state['id']}")
        while True:
            b = self.client.messages.batches.retrieve(state["id"])
            if b.processing_status == "ended":
                break
            self.sleep(60)
        errors = 0
        for r in self.client.messages.batches.results(state["id"]):
            if r.result.type == "succeeded":
                if r.custom_id not in C:
                    self.save_entry(cache_name, C, r.custom_id, r.result.message, "batch")
            else:
                errors += 1
                if "temperature" in str(getattr(r.result, "error", "")) and "temperature" in self.extra:
                    self.extra = {k: v for k, v in self.extra.items() if k != "temperature"}
        self.log(f"batch ended | failed: {errors}" + (" (run again: they go into a new batch)" if errors else ""))
        state_f.unlink(missing_ok=True)
        return C


def extract_claims(R: pd.DataFrame, queries: dict, contexts: dict, extract_instr: str, judge_model: str,
                   runner: JudgeRunner, cache_name: str = "cache_estrazione.jsonl", extra_dirs=()) -> pd.DataFrame:
    """One extraction request per answer with text; one row per claim (product label, product id,
    cited in the text, claim, kind). `R`: parsed answers (generator, query_id, text, cited_text).

    Source: generation-eval, cell 14.
    """
    keys = [extract_key(extract_instr, judge_model, queries[q], t) if str(t).strip() else None for q, t in zip(R["query_id"], R["text"])]
    reqs = {k: extract_params(extract_instr, judge_model, queries[q], t) for k, q, t in zip(keys, R["query_id"], R["text"]) if k}
    CE = runner.run_requests("estrazione", reqs, cache_name, extra_dirs)
    rows = []
    for r, k in zip(R.itertuples(index=False), keys):
        if not k or k not in CE:
            continue
        cited = set(f"P{x}" for x in str(r.cited_text).split(",") if x)
        for i, c in enumerate(tool_input(CE[k]["message"]).get("claims", []), 1):
            lab = c["product"]
            pid = contexts[r.query_id][int(lab[1:]) - 1] if lab != "general" else None
            rows.append({"generator": r.generator, "query_id": r.query_id, "claim_id": i, "product": lab, "product_id": pid,
                         "cited": lab in cited, "claim": c["claim"], "kind": c["kind"]})
    return pd.DataFrame(rows, columns=["generator", "query_id", "claim_id", "product", "product_id", "cited", "claim", "kind"])


def verify_claims(A: pd.DataFrame, verify_instr: str, judge_model: str, catalog: Catalog, runner: JudgeRunner,
                  cache_name: str = "cache_verifica.jsonl", extra_dirs=(), words: dict | None = None) -> pd.DataFrame:
    """One verification request per (answer, product); adds label, source, reason to the product claims.

    Source: generation-eval, cell 16.
    """
    AP = A[A["product"] != "general"].copy()
    groups = {}
    for (g, q, lab), d in AP.groupby(["generator", "query_id", "product"], sort=False):
        claims = d.sort_values("claim_id")[["claim_id", "claim"]].to_dict("records")
        pid = d["product_id"].iloc[0]
        groups[(g, q, lab)] = (verify_key(verify_instr, judge_model, pid, claims), pid, claims)
    reqs = {k: verify_params(verify_instr, judge_model, catalog, pid, claims, words=words) for k, pid, claims in groups.values()}
    CV = runner.run_requests("verifica", reqs, cache_name, extra_dirs)
    ver = []
    for (g, q, lab), (k, pid, claims) in groups.items():
        vs = clean_verdicts(tool_input(CV[k]["message"]).get("verdicts", []), len(claims)) if k in CV else [None] * len(claims)
        for c, v in zip(claims, vs):
            ver.append({"generator": g, "query_id": q, "claim_id": c["claim_id"], "label": v["label"] if v else None,
                        "source": v["source"] if v else None, "reason": v["reason"] if v else None})
    V = pd.DataFrame(ver, columns=["generator", "query_id", "claim_id", "label", "source", "reason"])
    return A.merge(V, on=["generator", "query_id", "claim_id"], how="left")
