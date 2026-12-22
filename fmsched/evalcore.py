"""Shared evaluation helpers (condition naming, schedule construction, fixed evaluation noise)."""
from __future__ import annotations

import time

import numpy as np
import torch

from .schedules import gits_schedule, uniform_schedule, variation_schedule


def cond_name(sched, N, M=None, rep=None):
    return f"{sched}_N{N}" + (f"_M{M}_r{rep}" if M is not None else "")


def build_schedule(sched: str, N: int, cc: dict, calib=None):
    """Returns (grid, build_seconds). calib = npz with a (K,) and C (K+1,K+1)."""
    t0 = time.perf_counter()
    if sched == "uniform":
        g = uniform_schedule(N)
    elif sched.startswith("var_p"):
        g = variation_schedule(calib["a"], N, float(sched[5:]), cc["lam"], cc["offset_rel"])
    elif sched == "gits":
        g = gits_schedule(calib["C"], N)
    else:
        raise ValueError(sched)
    return g, time.perf_counter() - t0


def eval_noise(cfg, device):
    e = cfg["evaluation"]
    g = torch.Generator().manual_seed(e["eval_seed"])
    return torch.randn(e["n_images"], 1, 32, 32, generator=g).to(device)  # SAME noise for every condition (paired)
