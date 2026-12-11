"""Reading the generator's answer: OUTCOME line, CITED line, citations [Pk] in the text, format checks.

Source: gen_lib.py (`RX_OUT`, `RX_CIT`, `parse`, `FORMAT_CHECKS`). Keys in English:
esito -> outcome, testo -> text, formato_valido -> valid_format, parole -> words,
citati_testo -> cited_text, citati_riga -> cited_line, citazioni_nel_range -> citations_in_range,
citazioni_coerenti -> citations_consistent, none_senza_citazioni -> none_without_citations,
entro_120_parole -> within_120_words.
"""
from __future__ import annotations

import re

from .prompt import K_CTX, MAX_WORDS

RX_OUT = re.compile(r"^[ \t]*OUTCOME:[ \t]*(recommend|partial|none)[ \t]*$", re.I | re.M)
RX_CIT = re.compile(r"^[ \t]*CITED:[ \t]*(.*?)[ \t]*$", re.I | re.M)
FORMAT_CHECKS = ["valid_format", "citations_in_range", "citations_consistent", "none_without_citations", "within_120_words"]


def parse(ans) -> dict:
    """Source: gen_lib.py (`parse`)."""
    ans = str(ans)
    lines = ans.splitlines()
    mo, mc = RX_OUT.search(ans), RX_CIT.search(ans)
    body = "\n".join(l for l in lines if not RX_OUT.match(l) and not RX_CIT.match(l)).strip()
    if mc and mc.group(1).strip() == "":                       # CITED: on its own line, then «none»
        rest = ans[mc.end():].strip().splitlines()
        cited_raw = rest[0].strip() if rest else ""
        body = "\n".join(l for l in body.splitlines() if l.strip() != cited_raw).strip()
    else:
        cited_raw = mc.group(1).strip() if mc else ""
    body_cit = sorted(set(re.findall(r"\[P([1-9])\]", body)), key=int)
    line_cit = [] if cited_raw.lower().strip(" .'\"") in ("", "none") else sorted(set(re.findall(r"P\s*([1-9])", cited_raw.upper())), key=int)
    out = mo.group(1).lower() if mo else None
    return {"outcome": out, "text": body, "valid_format": bool(mo and mc), "words": len(body.split()),
            "cited_text": ",".join(body_cit), "cited_line": ",".join(line_cit),
            "citations_in_range": all(1 <= int(x) <= K_CTX for x in body_cit + line_cit),
            "citations_consistent": body_cit == line_cit,
            "none_without_citations": (out != "none") or (not body_cit and not line_cit),
            "within_120_words": len(body.split()) <= MAX_WORDS}
