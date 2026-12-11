"""Text cleaning and chunking rules per channel (HTML removal, de-duplication, 100-word blocks).

The functions are copied from the record-building cell shared by all the v3 notebooks
(`experiments/05_confirmation_and_reranker/baselne-sistemi-test-c.ipynb`, cell 9; the same code
is in cell 7 of the notebooks in `experiments/06_image_and_mixed_queries/`).
"""
from __future__ import annotations

import re


def as_text(x) -> str:
    """Join a list into one string, or turn a scalar into a string ("" for None).

    Source: baselne-sistemi-test-c, cell 8 (`_s`).
    """
    return " ".join(map(str, x)) if isinstance(x, (list, tuple)) else str(x or "")


def chunk_words(text: str, n: int = 100, max_chunks: int | None = 3) -> list[str]:
    """Split a text into blocks of `n` words and keep the first `max_chunks` (all if None).

    Source: baselne-sistemi-test-c, cell 9. An empty text gives no blocks.
    """
    w = text.split()
    return [" ".join(w[i:i + n]) for i in range(0, len(w), n)][:max_chunks]


def clean_text(parts) -> str:
    """Remove HTML tags, normalize spaces, join the entries dropping exact duplicates (original order).

    Source: baselne-sistemi-test-c, cell 9.
    """
    if isinstance(parts, str):
        parts = [parts]
    seen, out = set(), []
    for d in parts or []:
        d = " ".join(re.sub(r"<[^>]*>", " ", str(d)).split())
        if d and d not in seen:
            seen.add(d)
            out.append(d)
    return " ".join(out)


def details_text(d) -> str:
    """All `key: value` pairs, without choosing keys; empty values are skipped.

    Source: baselne-sistemi-test-c, cell 9.
    """
    return "; ".join(f"{k}: {v}" for k, v in (d or {}).items() if str(v).strip())


def whitespace_text(x) -> str:
    """A scalar or list as one string with normalized spaces (the title channel).

    Source: baselne-sistemi-test-c, cell 9 (`" ".join(_s(p["title"]).split())`).
    """
    return " ".join(as_text(x).split())


def path_text(levels, skip_levels: int = 1) -> str:
    """A category path as `"a > b > c"`, without the first `skip_levels` levels (the root).

    Source: baselne-sistemi-test-c, cell 9 (`" > ".join(p["categories"][1:])`).
    """
    return " > ".join((levels or [])[skip_levels:])


# name used in the YAML -> cleaning function
CLEANERS = {
    "whitespace": whitespace_text,
    "path": path_text,
    "text": clean_text,
    "key_value": details_text,
}
