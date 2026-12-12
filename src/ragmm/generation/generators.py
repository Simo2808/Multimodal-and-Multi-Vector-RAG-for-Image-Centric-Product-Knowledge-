"""Generators with one interface, `generate(content) -> (text, info)`, where `content` is the neutral
message of `prompt.build_content` (text and PIL images in one user message, no system message:
Gemma 3 has no system role, and GPT receives exactly the same), and the generation loop, which
saves after every answer and resumes.

Source: tesi-generazione.ipynb, cells 2 (settings), 8 (`GemmaHF`, `OpenAIGen`), 10 (loop and
columns of `generazioni_*.csv`).
"""
from __future__ import annotations

import datetime
import json
import time
from pathlib import Path
from typing import Callable, Sequence

import pandas as pd

from .prompt import build_content, sha12, to_jpeg_b64

GENERATORS = {
    "gemma-12b": {"kind": "gemma", "model": "google/gemma-3-12b-it", "max_new_tokens": 300,
                  "note": "4-bit nf4, float32 compute, greedy"},
    "gpt": {"kind": "openai", "model": None, "max_output_tokens": 2000, "extra": {},
            "note": "Responses API, JPEG base64 images, detail=high; set a dated snapshot as model"},
}
COLUMNS = ["query_id", "generator", "model", "effective_model", "prompt_version", "prompt_sha", "parameters", "sample",
           "context", "answer", "tokens_in", "tokens_out", "status", "seconds", "timestamp", "response_id"]
# column names of the thesis files (generazioni_*.csv)
THESIS_COLUMNS = {"generatore": "generator", "modello": "model", "modello_effettivo": "effective_model",
                  "parametri": "parameters", "campione": "sample", "contesto": "context", "risposta": "answer",
                  "token_in": "tokens_in", "token_out": "tokens_out", "stato": "status", "secondi": "seconds",
                  "id_risposta": "response_id"}


class GemmaGenerator:
    """Gemma 3 12B, 4-bit nf4 weights, float32 compute (fp16 on a T4 gives NaN), greedy.

    Source: tesi-generazione, cell 8 (`GemmaHF`)."""

    def __init__(self, cfg: dict):
        import torch
        from transformers import AutoProcessor, BitsAndBytesConfig, Gemma3ForConditionalGeneration
        self.torch, self.cfg, self.cdt = torch, cfg, torch.float32
        self.processor = AutoProcessor.from_pretrained(cfg["model"])
        bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=self.cdt)
        n = torch.cuda.device_count()
        # more GPUs: "auto" balances the layers (as in generation-0, which made the pilot); a per-GPU cap
        # (tesi-generazione: 13GiB) fills GPU 0 first and leaves no room for the float32 activations on a T4
        cap = cfg.get("max_memory_per_gpu")
        dm = (dict(device_map="auto", **({"max_memory": {i: cap for i in range(n)}} if cap else {})) if n > 1
              else dict(device_map={"": "cuda:0"}))
        self.model = Gemma3ForConditionalGeneration.from_pretrained(
            cfg["model"], quantization_config=bnb, torch_dtype=self.cdt, attn_implementation="sdpa", use_kernels=False, **dm).eval()
        self.model_id = cfg["model"]

    def generate(self, content):
        torch = self.torch
        with torch.inference_mode():
            inputs = self.processor.apply_chat_template([{"role": "user", "content": content}], add_generation_prompt=True,
                                                        tokenize=True, return_dict=True, return_tensors="pt").to(self.model.device, dtype=self.cdt)
            n_in = inputs["input_ids"].shape[-1]
            out = self.model.generate(**inputs, max_new_tokens=self.cfg["max_new_tokens"], do_sample=False)
            text = self.processor.decode(out[0][n_in:], skip_special_tokens=True).strip()
            n_out = int(out.shape[-1] - n_in)
        del out, inputs
        torch.cuda.empty_cache()
        return text, {"tokens_in": int(n_in), "tokens_out": n_out, "response_id": "", "effective_model": self.model_id,
                      "status": "completed"}


class OpenAIGenerator:
    """OpenAI Responses API; images as JPEG base64, detail=high; raw responses appended to `raw_path`.

    Source: tesi-generazione, cell 8 (`OpenAIGen`). `client` can be injected (tests)."""

    def __init__(self, cfg: dict, client=None, api_key: str | None = None, raw_path: str | Path | None = None):
        import openai
        assert cfg.get("model"), "set a dated snapshot of the GPT model in the configuration"
        self.openai, self.cfg = openai, cfg
        self.client = client or openai.OpenAI(api_key=api_key)
        self.raw = Path(raw_path) if raw_path else None

    @staticmethod
    def to_input(content):
        parts = [{"type": "input_text", "text": c["text"]} if c["type"] == "text" else
                 {"type": "input_image", "image_url": "data:image/jpeg;base64," + to_jpeg_b64(c["image"]), "detail": "high"}
                 for c in content]
        return [{"role": "user", "content": parts}]

    def generate(self, content):
        o = self.openai
        retry = (o.RateLimitError, o.APIConnectionError, o.InternalServerError, o.APITimeoutError)
        for attempt in range(4):
            try:
                r = self.client.responses.create(model=self.cfg["model"], input=self.to_input(content),
                                                 max_output_tokens=self.cfg["max_output_tokens"], store=False, **self.cfg.get("extra", {}))
                break
            except retry:
                if attempt == 3:
                    raise
                time.sleep(5 * 2 ** attempt)
        if self.raw is not None:
            with open(self.raw, "a") as f:
                f.write(r.model_dump_json() + "\n")
        return (r.output_text or "").strip(), {"tokens_in": r.usage.input_tokens, "tokens_out": r.usage.output_tokens,
                                               "response_id": r.id, "effective_model": r.model, "status": r.status}


def read_generations(path) -> pd.DataFrame:
    """A generations file of the package or of the thesis (Italian column names), with package names."""
    d = pd.read_csv(path, dtype={"query_id": str}).rename(columns=THESIS_COLUMNS)
    if "generator" not in d.columns:      # pilot file (older format): generator from the model name
        d["generator"] = d["model"].str.split("/").str[-1].str.replace("-it", "", regex=False)
    return d


def run_generation(generator, name: str, cfg: dict, instructions: str, prompt_version: str, catalog, contexts: dict,
                   queries: dict, qids: Sequence[str], path: str | Path, sample: str = "", progress: bool = False,
                   words: dict | None = None) -> pd.DataFrame:
    """One answer per query, saved right away; an existing file is resumed (same prompt required).

    Source: tesi-generazione, cell 10.
    """
    path = Path(path)
    psha = sha12(instructions)
    done = read_generations(path).drop_duplicates("query_id") if path.exists() else pd.DataFrame(columns=["query_id"])
    if len(done):
        assert (done["prompt_sha"] == psha).all(), "the saved file was produced with a different prompt"
    todo = [q for q in qids if q not in set(done["query_id"])]
    params = json.dumps({k: v for k, v in cfg.items() if k not in ("kind", "model", "note")}, ensure_ascii=False)
    it = todo
    if progress:
        from tqdm.auto import tqdm
        it = tqdm(todo, desc=name)
    for q in it:
        t0 = time.time()
        text, info = generator.generate(build_content(instructions, catalog, contexts[q], queries[q], words=words))
        row = {"query_id": q, "generator": name, "model": cfg.get("model"), "effective_model": info["effective_model"],
               "prompt_version": prompt_version, "prompt_sha": psha, "parameters": params, "sample": sample,
               "context": " ".join(contexts[q]), "answer": text, "tokens_in": info["tokens_in"], "tokens_out": info["tokens_out"],
               "status": info["status"], "seconds": round(time.time() - t0, 1),
               "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"), "response_id": info["response_id"]}
        pd.DataFrame([row], columns=COLUMNS).to_csv(path, mode="a", header=not path.exists(), index=False)
    return read_generations(path).drop_duplicates("query_id").set_index("query_id").loc[list(qids)]
