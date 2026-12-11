"""Read the catalog (JSONL) and map its fields to the internal schema.

Internal field names: id, title, categories, description, features, details, image, and the
optional audience and group. The YAML maps each of them to a field of the catalog
(`catalog.fields`); the defaults are the fields of `dataset_fashion_v3.jsonl`.

Source: baselne-sistemi-test-c, cell 8 (loading, `img_path`); field names from
`experiments/00_dataset/dataset_v2.ipynb`.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

DEFAULT_FIELDS = {
    "id": "parent_asin",
    "title": "title",
    "categories": "categories",
    "description": "description",
    "features": "features",
    "details": "details",
    "image": "image_path",
    "audience": None,  # optional: used by the background pairs only when set
    "group": None,     # optional
}
REQUIRED = ("id", "title", "image")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def check_sha256(path: str | Path, expected: str | None) -> None:
    """Raise if `expected` is set and the file's sha256 differs."""
    if expected:
        got = sha256_file(path)
        if got != expected:
            raise ValueError(f"{path}: sha256 {got} differs from the expected {expected}")


@dataclass
class Catalog:
    products: list[dict]
    images_dir: Path | None = None
    fields: dict = field(default_factory=lambda: dict(DEFAULT_FIELDS))

    def __len__(self) -> int:
        return len(self.products)

    def get(self, p: dict, name: str):
        """Value of internal field `name` for product `p` (None if the field is not mapped)."""
        key = self.fields.get(name)
        return None if key is None else p.get(key)

    @property
    def ids(self) -> list[str]:
        return [self.get(p, "id") for p in self.products]

    def image_path(self, p: dict) -> Path:
        """Images dir / basename of the product's image field.

        Source: baselne-sistemi-test-c, cell 8 (`img_path`).
        """
        return Path(self.images_dir) / Path(self.get(p, "image")).name


def load_catalog(path: str | Path, images_dir: str | Path | None = None,
                 fields: dict | None = None, sha256: str | None = None) -> Catalog:
    """Read a JSONL catalog, one product per line, in file order.

    Source: baselne-sistemi-test-c, cell 8.
    """
    check_sha256(path, sha256)
    fmap = dict(DEFAULT_FIELDS)
    fmap.update(fields or {})
    missing = [k for k in REQUIRED if not fmap.get(k)]
    if missing:
        raise ValueError(f"catalog.fields: required fields not mapped: {missing}")
    products = [json.loads(l) for l in open(path, encoding="utf-8")]
    return Catalog(products, Path(images_dir) if images_dir else None, fmap)


def catalog_from_config(cfg) -> Catalog:
    """`load_catalog` with the `catalog` section of a `Config`."""
    c = cfg.section("catalog")
    return load_catalog(cfg.resolve(c["path"]), cfg.resolve(c.get("images_dir")),
                        c.get("fields"), c.get("sha256"))
