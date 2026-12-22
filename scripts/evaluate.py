"""Stage: evaluate every (schedule, NFE, M, repeat) condition for one frozen model.
Same model, solver, NFE and evaluation noise for every schedule (paired design, Part 1 Fig. 3).
Each condition is cached as results/<model>/<condition>.json; interrupted runs resume where they stopped, and a result
is recomputed automatically if its evaluation settings (hash) changed."""
import argparse
import time
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import torch

from fmsched import data as D
from fmsched.ckpt import load_frozen
from fmsched.evalcore import build_schedule, cond_name, eval_noise
from fmsched.metrics import (DigitClassifier, InceptionFeatures, extract, frechet_distance, gaussian_stats,
                             precision_recall)
from fmsched.sampler import euler_sample
from fmsched.utils import add_config_args, atomic_json, cfg_from_args, pick_device, stable_hash, torch_load


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--model", required=True)
    ap.add_argument("--only", default=None, help="comma list of schedules to run, e.g. uniform,gits")
    ap.add_argument("--reps", default=None, help="comma list of calibration repeats to run, e.g. 2,3,4 (to split work across GPUs)")
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    cfg = cfg_from_args(args)
    cc, ec = cfg["calibration"], cfg["evaluation"]
    device = pick_device(cfg["train"]["device"])
    net, path, meta = load_frozen(cfg["paths"]["models"], args.model, device)

    cls_dir = Path(cfg["paths"]["runs"]) / "classifier"
    clf = DigitClassifier(cfg["classifier"]["feat_dim"]).to(device)
    clf.load_state_dict(torch_load(cls_dir / "classifier.pt", device)["model"])
    clf.eval().requires_grad_(False)
    real = np.load(cls_dir / "real_stats.npz")
    mu_r, sg_r, feats_r, radii_r = real["mu"], real["sigma"], real["feats"].astype(np.float64), real["radii"]
    inc, inc_real = None, None
    if ec["inception"]:
        inc = InceptionFeatures(device)
        xt, _ = D.load_mnist_u8(cfg["paths"]["data"], False, cfg["data"]["limit"], device)
        inc_real = gaussian_stats(extract(lambda b: inc(D.to_float(b)), xt, batch=200))  # 299x299 inputs: smaller batches fit a 16 GB GPU

    # only settings that change a result's VALUE are hashed (so e.g. adding an NFE to nfe_list reuses cached results)
    eval_key = stable_hash({"n": ec["n_images"], "seed": ec["eval_seed"], "k": ec["knn_k"], "inc": ec["inception"],
                            "w": meta["weights_hash"], "clf": cfg["classifier"],
                            "calib": {k: cc[k] for k in ("K", "seed_base", "lam", "offset_rel", "gits_comp")}})
    out = Path(cfg["paths"]["results"]) / args.model
    out.mkdir(parents=True, exist_ok=True)
    z = eval_noise(cfg, device)
    only = set(args.only.split(",")) if args.only else None

    def run_condition(sched, N, M=None, rep=None, calib=None):
        name = cond_name(sched, N, M, rep)
        f = out / f"{name}.json"
        if f.exists() and not args.force:
            import json
            if json.load(open(f)).get("eval_key") == eval_key:
                return json.load(open(f))
        grid, t_build = build_schedule(sched, N, cc, calib)
        t0 = time.perf_counter()
        imgs = torch.cat([euler_sample(path, net, z[i:i + ec["batch_size"]], grid) for i in range(0, len(z), ec["batch_size"])]).clamp(-1, 1)
        if device.type == "cuda": torch.cuda.synchronize()
        t_gen = time.perf_counter() - t0
        feats = extract(lambda b: clf.features(b), imgs)
        mu, sg = gaussian_stats(feats)
        fd = frechet_distance(mu, sg, mu_r, sg_r)
        prec, rec, _ = precision_recall(feats_r, feats, ec["knn_k"], device, radii_r)
        res = {"model": args.model, "sched": sched, "N": N, "M": M, "rep": rep, "fd": fd, "precision": prec,
               "recall": rec, "grid": [float(g) for g in grid], "t_build_s": t_build, "t_gen_total_s": t_gen,
               "n_images": len(imgs), "eval_key": eval_key, "weights_hash": meta["weights_hash"]}
        with torch.no_grad():
            res["class_conf"] = float(torch.softmax(clf(imgs[:2000]), 1).max(1).values.mean())  # sanity: digit-ness
        if inc is not None and (rep is None or rep < ec["inception_reps"]):
            m2, s2 = gaussian_stats(extract(lambda b: inc(b), imgs, batch=200))
            res["fd_inception"] = frechet_distance(m2, s2, *inc_real)
        if rep in (None, 0) and M in (None, cc["M_list"][-1]):
            np.save(out / f"{name}_samples.npy", D.to_u8(imgs[: ec["save_samples"]]).cpu().numpy())
        atomic_json(res, f)
        print(f"[{args.model}] {name:28s} FD {fd:9.3f} | P {prec:.3f} R {rec:.3f} | gen {t_gen:.1f}s")
        return res

    wanted = lambda s: only is None or s in only
    if wanted("uniform"):
        run_condition("uniform", ec["reference_nfe"])  # high-NFE reference
        for N in ec["nfe_list"]:
            run_condition("uniform", N)
    for M in cc["M_list"]:
        for rep in ([int(r) for r in args.reps.split(",")] if args.reps else range(cc["reps"])):
            cf = Path(cfg["paths"]["calib"]) / args.model / f"M{M}_r{rep}.npz"
            if not cf.exists():
                print(f"[warn] {cf} missing: run calibrate.py first"); continue
            calib = dict(np.load(cf))
            for sched in [f"var_p{p}" for p in cc["p_list"]] + ["gits"]:
                if wanted(sched):
                    for N in ec["nfe_list"]:
                        run_condition(sched, N, M, rep, calib)


if __name__ == "__main__":
    main()
