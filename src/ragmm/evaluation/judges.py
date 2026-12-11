"""VLM relevance judge for retrieval: Qwen2.5-VL-7B-Instruct (4-bit) reads the product photo, title,
category path and cleaned description, and the rubric with the query; the judgment is the
probability of the first generated token restricted to the digits 0, 1, 2:
grade = argmax, expected score = p1 + 2 p2.

The judge of the generation (Claude) is added in step 9.

Source: baselne-sistemi-test-c, cells 33 (pool of the systems' top-10, checkpoint file, judge name
and version), 35 (`RUBRIC`, `judge_fields`, model loading, `judge_pair`, saving every 50).
"""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from ..catalog import Catalog
from ..channels import clean_text, whitespace_text

DEFAULTS = {"model": "Qwen/Qwen2.5-VL-7B-Instruct", "name": "qwen2.5-vl-7b-instruct-4bit", "version": "gen1",
            "min_pixels": 128 * 28 * 28, "max_pixels": 512 * 28 * 28, "title_chars": 200, "save_every": 50}
COLUMNS = ["query_id", "product_id", "judge", "prompt_version", "p0", "p1", "p2", "grade", "expected_score"]


def judge_fields(catalog: Catalog, p: dict) -> tuple[str, str, str]:
    """Title, category path without the root, cleaned description. Source: cell 35 (`judge_fields`)."""
    return (whitespace_text(catalog.get(p, "title")), " > ".join((catalog.get(p, "categories") or [])[1:]),
            clean_text(catalog.get(p, "description")))


def judge_text(rubric: str, query: str, catalog: Catalog, p: dict, title_chars: int = 200) -> str:
    """The rubric filled for one (query, product) pair. Source: cell 35 (`judge_pair`)."""
    title, category, description = judge_fields(catalog, p)
    return rubric.format(query=query, title=title[:title_chars], category=category, description=description)


def judgment_row(query_id: str, product_id: str, p, name: str, version: str) -> dict:
    """Source: cell 35 (the row appended to `judgments_*.csv`)."""
    p = np.asarray(p, float)
    return {"query_id": query_id, "product_id": product_id, "judge": name, "prompt_version": version,
            "p0": float(p[0]), "p1": float(p[1]), "p2": float(p[2]),
            "grade": int(p.argmax()), "expected_score": float(p[1] + 2 * p[2])}


class VLMJudge:
    """`judge(query, i)` -> (p0, p1, p2) for product `i`; `prob_fn(text, image)` can replace the model (tests)."""

    def __init__(self, catalog: Catalog, rubric: str, prob_fn: Callable | None = None, **settings):
        self.catalog = catalog
        self.rubric = rubric
        self.settings = {**DEFAULTS, **{k: v for k, v in settings.items() if v is not None}}
        self._prob_fn = prob_fn

    @classmethod
    def from_config(cls, cfg, catalog: Catalog, prob_fn: Callable | None = None) -> "VLMJudge":
        ev = cfg.section("evaluation")
        return cls(catalog, cfg.prompt("judge_retrieval_vlm").text, prob_fn, **(ev.get("judge") or {}))

    def _load(self) -> Callable:
        """Source: cell 35 (model, processor, digit token ids, `judge_pair`)."""
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration
        s = self.settings
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)
        self.vlm = Qwen2_5_VLForConditionalGeneration.from_pretrained(s["model"], quantization_config=bnb, device_map="auto")
        self.proc = AutoProcessor.from_pretrained(s["model"], min_pixels=s["min_pixels"], max_pixels=s["max_pixels"])
        digit_ids = []
        for d in "012":
            ids = self.proc.tokenizer.encode(d, add_special_tokens=False)
            assert len(ids) == 1, f"'{d}' is not a single token: {ids}"
            digit_ids.append(ids[0])

        @torch.no_grad()
        def prob(text, image):
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
            prompt = self.proc.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = self.proc(text=[prompt], images=[image], return_tensors="pt").to(self.vlm.device)
            logits = self.vlm(**inputs).logits[0, -1, :]
            return torch.softmax(logits[digit_ids].float(), dim=-1).cpu().numpy()
        return prob

    def judge(self, query: str, i: int) -> np.ndarray:
        from PIL import Image
        if self._prob_fn is None:
            self._prob_fn = self._load()
        p = self.catalog.products[i]
        text = judge_text(self.rubric, query, self.catalog, p, self.settings["title_chars"])
        return np.asarray(self._prob_fn(text, Image.open(self.catalog.image_path(p)).convert("RGB")))


def judgment_pool(top: dict, queries: Iterable[str]) -> list[tuple[str, str]]:
    """Sorted union of the (query, product) pairs in the systems' top lists. Source: cell 33 (`pairs`)."""
    queries = list(queries)
    return sorted({(q, p) for s in top for q in queries for p in top[s][q]})


def judge_pairs(judge: VLMJudge, pairs: Iterable[tuple[str, str]], query_text: dict, path: str | Path,
                progress: bool = False) -> pd.DataFrame:
    """Judge the pairs not yet in `path` (same judge name and version), appending every `save_every`.

    Source: cells 33 (reading previous judgments) and 35 (loop, saving).
    """
    path = Path(path)
    s = judge.settings
    prev = pd.read_csv(path, dtype={"query_id": str, "product_id": str}, on_bad_lines="skip") if path.exists() \
        else pd.DataFrame(columns=COLUMNS)
    prev = prev[(prev["judge"] == s["name"]) & (prev["prompt_version"] == s["version"])]
    prev = prev.dropna(subset=["p0", "p1", "p2", "grade", "expected_score"]).drop_duplicates(["query_id", "product_id"])
    done = set(zip(prev["query_id"], prev["product_id"]))
    idx = {pid: i for i, pid in enumerate(judge.catalog.ids)}
    todo = [(q, p) for q, p in pairs if (q, p) not in done]
    if progress:
        from tqdm.auto import tqdm
        todo = tqdm(todo, desc="judgments")
    buf, new = [], []

    def flush():
        if buf:
            pd.DataFrame(buf, columns=COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)
            new.extend(buf)
            buf.clear()
    try:
        for q, p in todo:
            buf.append(judgment_row(q, p, judge.judge(query_text[q], idx[p]), s["name"], s["version"]))
            if len(buf) >= s["save_every"]:
                flush()
    finally:
        flush()
    return pd.concat([prev, pd.DataFrame(new, columns=COLUMNS)], ignore_index=True).drop_duplicates(["query_id", "product_id"])
