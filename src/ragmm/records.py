"""Build the per-product records: (product index, channel, text, or None for the image).

The records are produced product by product, channel by channel, in the order of the channel
specification; with the default specification the order is exactly the one of the thesis
vectors (`emb_v3.npy`, `rec_prod_v3.npy`, `rec_type_v3.npy`).

Source: baselne-sistemi-test-c, cell 9 (identical in every v3 notebook).

Channel specification (one entry per channel, in order; see `configs/default.yaml`):

- `source`: internal catalog field (see `catalog.DEFAULT_FIELDS`); `image` makes an image record.
- `cleaner`: name in `channels.CLEANERS` (text channels).
- `skip_levels`: for the `path` cleaner, number of leading levels dropped (default 1).
- `min_words`: the channel is skipped when the cleaned text has fewer words (default 0).
- `max_blocks`: if set, the text is split into blocks of `chunk_words` words and the first
  `max_blocks` are kept (an empty text then gives no record); if absent, one record.
- `skip_empty`: for channels without `max_blocks`, skip an empty text (default true).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalog import Catalog
from .channels import CLEANERS, chunk_words

# The thesis specification (baselne-sistemi-test-c, cell 9).
DEFAULT_CHANNELS = {
    "image": {"source": "image"},
    "title": {"source": "title", "cleaner": "whitespace", "skip_empty": False},
    "category": {"source": "categories", "cleaner": "path", "skip_levels": 1},
    "desc": {"source": "description", "cleaner": "text", "min_words": 5, "max_blocks": 3},
    "feat": {"source": "features", "cleaner": "text", "max_blocks": 3},
    "det": {"source": "details", "cleaner": "key_value", "max_blocks": 1},
}
DEFAULT_CHUNK_WORDS = 100


@dataclass
class Records:
    records: list[tuple[int, str, str | None]]
    prod: np.ndarray   # product index of each record (rec_prod)
    type: np.ndarray   # channel of each record (rec_type)

    @property
    def texts(self) -> list[str | None]:
        return [r[2] for r in self.records]

    def __len__(self) -> int:
        return len(self.records)

    def counts(self) -> dict[str, int]:
        names = list(dict.fromkeys(self.type.tolist()))
        return {t: int((self.type == t).sum()) for t in names}


def channel_texts(value, spec: dict, chunk: int = DEFAULT_CHUNK_WORDS) -> list[str]:
    """Texts of one text channel of one product, after cleaning, filtering and chunking."""
    cleaner = CLEANERS[spec["cleaner"]]
    text = cleaner(value, spec.get("skip_levels", 1)) if spec["cleaner"] == "path" else cleaner(value)
    if len(text.split()) < spec.get("min_words", 0):
        return []
    if spec.get("max_blocks") is not None:
        return chunk_words(text, n=chunk, max_chunks=spec["max_blocks"])
    if spec.get("skip_empty", True) and not text.strip():
        return []
    return [text]


def build_records(catalog: Catalog, channels: dict | None = None,
                  chunk: int = DEFAULT_CHUNK_WORDS) -> Records:
    """Records of the whole catalog, product by product.

    Source: baselne-sistemi-test-c, cell 9.
    """
    channels = DEFAULT_CHANNELS if channels is None else channels
    records = []
    for i, p in enumerate(catalog.products):
        for name, spec in channels.items():
            if spec["source"] == "image":
                records.append((i, name, None))
                continue
            for t in channel_texts(catalog.get(p, spec["source"]), spec, chunk):
                records.append((i, name, t))
    return Records(records,
                   np.array([r[0] for r in records]),
                   np.array([r[1] for r in records]))


def records_from_config(cfg, catalog: Catalog) -> Records:
    """`build_records` with the `channels` section of a `Config`."""
    c = cfg.section("channels")
    return build_records(catalog, c.get("spec") or DEFAULT_CHANNELS,
                         c.get("chunk_words", DEFAULT_CHUNK_WORDS))
