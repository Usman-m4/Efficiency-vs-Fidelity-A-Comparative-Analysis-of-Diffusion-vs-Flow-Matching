"""GPU/CPU latency + peak memory per NFE (warm-up, synchronisation, repeated timings), plus calibration cost
from the calibration cache. Energy is NOT measured here, so no energy claim is made (Henderson et al. 2020)."""
import argparse
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import torch

from fmsched.ckpt import load_frozen
from fmsched.evalcore import build_schedule
from fmsched.metrics import time_fn
from fmsched.sampler import euler_sample
from fmsched.utils import add_config_args, atomic_json, cfg_from_args, pick_device


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--model", required=True)
    args = ap.parse_args()
    cfg = cfg_from_args(args)
    bc, device = cfg["benchmark"], pick_device(cfg["train"]["device"])
    net, path, meta = load_frozen(cfg["paths"]["models"], args.model, device)
    res = {"model": args.model, "device": str(device), "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None,
           "generation": [], "calibration": []}
    for B in bc["batch_sizes"]:
        for N in cfg["evaluation"]["nfe_list"]:
            grid, _ = build_schedule("uniform", N, cfg["calibration"])
            z = torch.randn(B, 1, 32, 32, device=device)
            r = time_fn(lambda: euler_sample(path, net, z, grid), device, bc["warmup"], bc["repeats"])
            r.update(batch=B, N=N, ms_per_sample=1000 * r["median_s"] / B)
            res["generation"].append(r)
            print(f"B={B:4d} NFE={N:3d} | {r['ms_per_sample']:.3f} ms/sample | peak {r['peak_mem_mb']} MB")
    for f in sorted((Path(cfg["paths"]["calib"]) / args.model).glob("M*_r*.npz")):
        d = np.load(f)
        res["calibration"].append({"M": int(d["M"]), "rep": int(d["rep"]), "t_traj_s": float(d["t_traj"]),
                                   "t_var_s": float(d["t_var"]), "t_cost_matrix_s": float(d["t_cost"])})
    out = Path(cfg["paths"]["results"]) / args.model
    atomic_json(res, out / "benchmark.json")
    print(f"[done] {out/'benchmark.json'}")


if __name__ == "__main__":
    main()
