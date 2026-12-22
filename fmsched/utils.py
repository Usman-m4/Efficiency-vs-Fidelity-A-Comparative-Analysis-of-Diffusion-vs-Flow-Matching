"""Config handling, hashing, RNG state and atomic file writes (all stages share these)."""
from __future__ import annotations

import ast
import copy
import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]


# ----------------------------------------------------------------------------- config
def deep_merge(a: dict, b: dict) -> dict:
    out = copy.deepcopy(a)
    for k, v in (b or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def parse_value(s: str):
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return s


def get_in(cfg: dict, dotted: str):
    cur = cfg
    for part in dotted.split("."):
        cur = cur[part]
    return cur


def apply_overrides(cfg: dict, items) -> list:
    """Apply 'a.b.c=value' overrides in place. Returns [(key, old, new), ...]."""
    changes = []
    for item in items or []:
        key, _, raw = item.partition("=")
        if not _:
            raise ValueError(f"override must look like key=value, got {item!r}")
        parts = key.split(".")
        cur = cfg
        for p in parts[:-1]:
            cur = cur.setdefault(p, {})
        old = cur.get(parts[-1])
        new = parse_value(raw)
        cur[parts[-1]] = new
        if old != new:
            changes.append((key, old, new))
    return changes


def load_config(paths, overrides=()) -> dict:
    if isinstance(paths, (str, Path)):
        paths = [paths]
    cfg: dict = {}
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            cfg = deep_merge(cfg, yaml.safe_load(f) or {})
    apply_overrides(cfg, overrides)
    return cfg


def add_config_args(ap):
    ap.add_argument("--config", action="append", default=None,
                    help="YAML config (repeatable; later files override earlier ones)")
    ap.add_argument("--set", dest="sets", action="append", default=[],
                    help="override, e.g. --set train.lr=1e-4 (repeatable)")


def cfg_from_args(args) -> dict:
    paths = [str(ROOT / "configs" / "default.yaml")] + list(args.config or [])  # default always first
    return load_config(paths, args.sets)


def stable_hash(obj, n: int = 10) -> str:
    s = json.dumps(obj, sort_keys=True, default=str)
    return hashlib.sha1(s.encode()).hexdigest()[:n]


def file_hash(path, n: int = 10) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


# ----------------------------------------------------------------------------- IO
def atomic_json(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


def atomic_torch_save(obj, path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def torch_load(path, device="cpu"):
    # our own checkpoints contain RNG state tuples, so weights_only must be False
    return torch.load(path, map_location=device, weights_only=False)


# ----------------------------------------------------------------------------- RNG / device
def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_rng_state() -> dict:
    st = {"py": random.getstate(), "np": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def set_rng_state(st: dict) -> None:
    random.setstate(st["py"])
    np.random.set_state(st["np"])
    torch.set_rng_state(st["torch"].cpu())
    if "cuda" in st and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in st["cuda"]])


def pick_device(name: str = "auto") -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def count_params(m: torch.nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
