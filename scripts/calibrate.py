"""Stage: offline calibration on a FROZEN model (Part 1, Fig. 3 top).
For each (M, repeat): integrate M calibration noises with K reference Euler intervals, then store the
variation profile a_i (Eq. 6) and the GITS one-step cost matrix. Cached per (M, rep): re-running skips finished files,
and schedules (p, lambda, offset, N) are built later from these, so changing them needs NO recalibration."""
import argparse
import time
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import torch

from fmsched.ckpt import load_frozen
from fmsched.schedules import gits_cost_matrix, reference_trajectory, variation_profile
from fmsched.utils import add_config_args, atomic_json, cfg_from_args, pick_device, stable_hash


def calib_noise(cfg, rep, M, device):
    g = torch.Generator().manual_seed(cfg["calibration"]["seed_base"] + rep)
    return torch.randn(max(cfg["calibration"]["M_list"]), 1, 32, 32, generator=g)[:M].to(device)  # nested in M


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--model", required=True, help="frozen model name under paths.models")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = cfg_from_args(args)
    cc = cfg["calibration"]
    device = pick_device(cfg["train"]["device"])
    net, path, meta = load_frozen(cfg["paths"]["models"], args.model, device)
    store = torch.float16 if device.type == "cuda" else torch.float32
    out = Path(cfg["paths"]["calib"]) / args.model
    out.mkdir(parents=True, exist_ok=True)
    key = stable_hash({"K": cc["K"], "seed": cc["seed_base"], "comp": cc["gits_comp"], "w": meta["weights_hash"]})
    for M in cc["M_list"]:
        for rep in range(cc["reps"]):
            f = out / f"M{M}_r{rep}.npz"
            if f.exists() and not args.force and str(np.load(f)["key"]) == key:
                print(f"[skip] {f.name} (cached)")
                continue
            x0 = calib_noise(cfg, rep, M, device)
            t0 = time.perf_counter()
            xs, vs = reference_trajectory(path, net, x0, cc["K"], store)
            if device.type == "cuda": torch.cuda.synchronize()
            t_traj = time.perf_counter() - t0
            t0 = time.perf_counter()
            a = variation_profile(vs)
            t_var = time.perf_counter() - t0
            t0 = time.perf_counter()
            C = gits_cost_matrix(xs, vs, cc["gits_comp"])
            t_cost = time.perf_counter() - t0
            np.savez(f, a=a, C=C.astype(np.float32), t_traj=t_traj, t_var=t_var, t_cost=t_cost,
                     nfe=(cc["K"] + 1) * 1, M=M, rep=rep, key=key)
            print(f"[calib] {args.model} M={M:3d} rep={rep} | traj {t_traj:.1f}s  a_i {t_var:.2f}s  cost-matrix {t_cost:.1f}s")
            del xs, vs
    atomic_json({"model": args.model, "key": key, "K": cc["K"], **meta}, out / "calib_meta.json")


if __name__ == "__main__":
    main()
