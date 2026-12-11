"""Load and validate the YAML configuration and the prompt files it references.

- Relative paths in the YAML are resolved against `root`, itself relative to the YAML file
  (default `..`, i.e. the repository root for `configs/default.yaml`).
- A YAML file can start from another one with `extends: <file>` (relative to itself); its
  values are merged on top, section by section (nested dictionaries merged recursively).
- One-line strings live in the YAML; multi-line prompt templates live in files listed under
  `prompts` (name -> path). Every prompt is read at load time and hashed (sha256), so a run can
  record exactly which prompts it used (`Config.prompt_hashes`).
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import yaml

from .channels import CLEANERS


@dataclass(frozen=True)
class Prompt:
    name: str
    path: Path
    text: str
    sha256: str


@dataclass
class Config:
    data: dict
    root: Path
    source: Path | None = None

    def section(self, name: str) -> dict:
        return self.data.get(name) or {}

    def resolve(self, p: str | Path | None) -> Path | None:
        if p is None:
            return None
        p = Path(p)
        return p if p.is_absolute() else self.root / p

    def prompt(self, name: str) -> Prompt:
        rel = self.section("prompts").get(name)
        if rel is None:
            raise KeyError(f"prompt '{name}' is not listed under 'prompts' in the configuration")
        path = self.resolve(rel)
        text = path.read_text(encoding="utf-8")
        return Prompt(name, path, text, hashlib.sha256(text.encode("utf-8")).hexdigest())

    def prompt_hashes(self) -> dict[str, str]:
        return {name: self.prompt(name).sha256 for name in self.section("prompts")}


def validate(cfg: Config) -> None:
    """Basic checks that fail early: channel specification and prompt files."""
    ch = cfg.section("channels")
    for name, spec in (ch.get("spec") or {}).items():
        if "source" not in spec:
            raise ValueError(f"channels.spec.{name}: 'source' is missing")
        if spec["source"] != "image" and spec.get("cleaner") not in CLEANERS:
            raise ValueError(f"channels.spec.{name}: cleaner must be one of {sorted(CLEANERS)}")
    for name in cfg.section("prompts"):
        path = cfg.resolve(cfg.section("prompts")[name])
        if not path.is_file():
            raise FileNotFoundError(f"prompts.{name}: {path} not found")


def deep_merge(base: dict, top: dict) -> dict:
    """`top` merged over `base`; nested dictionaries are merged, other values replaced."""
    out = dict(base)
    for k, v in (top or {}).items():
        out[k] = deep_merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def read_yaml(path: Path) -> dict:
    """A YAML file with its `extends` chain resolved."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    parent = data.pop("extends", None)
    return deep_merge(read_yaml((path.parent / parent).resolve()), data) if parent else data


def load_config(path: str | Path, overrides: dict | None = None) -> Config:
    """Read a YAML file (with `extends`), merge `overrides` on top, validate."""
    path = Path(path)
    data = deep_merge(read_yaml(path), overrides or {})
    root = (path.parent / data.get("root", "..")).resolve()
    cfg = Config(data, root, path)
    validate(cfg)
    return cfg
