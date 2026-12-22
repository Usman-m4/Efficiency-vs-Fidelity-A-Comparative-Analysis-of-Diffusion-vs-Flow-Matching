"""Checkpointing and versioning. Everything needed to continue training EXACTLY (weights, EMA,
optimizer, step, RNG, config) is stored; writes are atomic; milestones are kept; frozen models are
exported to models/<name>/ and never overwritten (v1, v2, ...)."""
from __future__ import annotations

import re
import time
from pathlib import Path

import torch

from .utils import atomic_json, atomic_torch_save, count_params, stable_hash, torch_load

_PAT = re.compile(r"step_(\d+)\.pt$")


class CheckpointManager:
    def __init__(self, directory, keep_last=3, keep_every=10000):
        self.dir = Path(directory)
        self.keep_last, self.keep_every = keep_last, keep_every

    def list(self):
        if not self.dir.exists():
            return []
        found = [(int(m.group(1)), p) for p in self.dir.glob("step_*.pt") if (m := _PAT.search(p.name))]
        return sorted(found)

    def latest(self):
        ck = self.list()
        return ck[-1][1] if ck else None

    def path_for(self, step: int) -> Path:
        return self.dir / f"step_{step:07d}.pt"

    def save(self, state: dict) -> Path:
        p = self.path_for(state["step"])
        atomic_torch_save(state, p)
        atomic_json({"latest_step": state["step"], "saved": time.strftime("%Y-%m-%d %H:%M:%S")},
                    self.dir / "latest.json")
        self._prune()
        return p

    def _prune(self):
        ck = self.list()
        keep = {s for s, _ in ck[-self.keep_last:]}
        if self.keep_every:
            keep |= {s for s, _ in ck if s % self.keep_every == 0}
        for s, p in ck:
            if s not in keep:
                p.unlink()


def export_frozen(run_dir, step, models_dir, name, extra=None) -> Path:
    """Copy EMA weights of one checkpoint into models/<name>/ (refuses to overwrite)."""
    out = Path(models_dir) / name
    if out.exists():
        raise FileExistsError(f"{out} already exists: pick a new version name (never overwrite a working model)")
    run_dir = Path(run_dir)
    mgr = CheckpointManager(run_dir / "ckpt")
    path = mgr.path_for(step) if step is not None else mgr.latest()
    if path is None or not Path(path).exists():
        raise FileNotFoundError(f"no checkpoint found in {run_dir/'ckpt'} for step={step}")
    st = torch_load(path)
    out.mkdir(parents=True)
    atomic_torch_save({"ema": st["ema"], "kind": st["kind"], "cfg": st["cfg"], "step": st["step"]}, out / "ema.pt")
    meta = {"name": name, "kind": st["kind"], "step": st["step"], "run": run_dir.name,
            "arch_hash": st["arch_hash"], "cfg_hash": st["cfg_hash"], "exported": time.strftime("%Y-%m-%d %H:%M:%S"),
            "train_cfg": st["cfg"]["train"], "last_loss": st.get("last_loss")}
    meta.update(extra or {})
    atomic_json(meta, out / "metadata.json")
    return out


def load_frozen(models_dir, name, device="cpu"):
    """Return (net, path, meta) for a frozen model, ready for sampling (eval mode, no grad)."""
    from .paths import build_path
    from .unet import UNet

    d = Path(models_dir) / name
    st = torch_load(d / "ema.pt", device)
    cfg = st["cfg"]
    net = UNet(**cfg["model"]).to(device)
    net.load_state_dict(st["ema"])
    net.eval().requires_grad_(False)
    path = build_path(cfg, st["kind"], device)
    meta = {"name": name, "step": st["step"], "kind": st["kind"], "params": count_params(net),
            "weights_hash": stable_hash([float(v.float().sum()) for v in st["ema"].values()])}
    return net, path, meta
