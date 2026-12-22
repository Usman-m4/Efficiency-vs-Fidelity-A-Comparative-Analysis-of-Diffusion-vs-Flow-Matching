"""Diagnostic for the Part 1 critique: the paper's straightness ratio C (Eq. 3) is a path-LENGTH/displacement ratio and
says nothing about SPEED variation. For each frozen model, integrate N reference trajectories (K Euler intervals) and report
 - C (mean/std),  - mean speed profile ||v(s)||,  - the endpoint error of uniform N-step Euler vs the K-step reference.
A path with C=1 but non-constant speed still has Euler error (Fig. 2 of Part 1)."""
import argparse
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import torch

from fmsched.ckpt import load_frozen
from fmsched.sampler import euler_sample
from fmsched.schedules import reference_trajectory, uniform_schedule
from fmsched.utils import add_config_args, atomic_json, cfg_from_args, pick_device


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--model", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--out", default="straightness", help="result file stem, e.g. straightness_K2000")
    args = ap.parse_args()
    cfg = cfg_from_args(args)
    device = pick_device(cfg["train"]["device"])
    net, path, meta = load_frozen(cfg["paths"]["models"], args.model, device)
    K = cfg["calibration"]["K"]
    g = torch.Generator().manual_seed(2024)
    z = torch.randn(args.n, 1, 32, 32, generator=g).to(device)
    xs, vs = reference_trajectory(path, net, z, K)
    seg = (xs[1:] - xs[:-1]).norm(dim=-1)                     # (K, n)
    C = (seg.sum(0) / (xs[-1] - xs[0]).norm(dim=-1)).cpu().numpy()
    speed = (vs.norm(dim=-1).mean(1)).cpu().numpy()            # (K+1,)
    ref = xs[-1].view_as(z)
    err = {}
    for N in cfg["evaluation"]["nfe_list"]:
        x = euler_sample(path, net, z, uniform_schedule(N))
        err[N] = float((x - ref).flatten(1).norm(dim=1).mean() / ref.flatten(1).norm(dim=1).mean())
    res = {"model": args.model, "n": args.n, "C_mean": float(C.mean()), "C_std": float(C.std()),
           "speed_profile": speed.tolist(), "rel_euler_endpoint_error": err}
    out = Path(cfg["paths"]["results"]) / args.model
    atomic_json(res, out / f"{args.out}.json")
    print(f"{args.model}: C = {C.mean():.3f} +- {C.std():.3f} | rel. Euler error {err}")


if __name__ == "__main__":
    main()
