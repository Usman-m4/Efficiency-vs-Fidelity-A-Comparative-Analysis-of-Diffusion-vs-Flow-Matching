"""Train a flow-matching or DDPM U-Net with full checkpoint/resume support.

New run     : python scripts/train.py --model fm   --run fm_v1
Resume      : python scripts/train.py --run fm_v1 --resume
Change mid-training (no restart): python scripts/train.py --run fm_v1 --resume --set train.lr=1e-4 --set train.max_steps=60000
Fork a version from a checkpoint: python scripts/train.py --model fm --run fm_v2 --init-from runs/fm_v1/ckpt/step_0020000.pt
"""
import argparse
import csv
import signal
import time
from pathlib import Path

import _common  # noqa: F401
import torch
import torch.nn.functional as F
from torchvision.utils import save_image

from fmsched import data as D
from fmsched.ckpt import CheckpointManager
from fmsched.paths import build_path
from fmsched.sampler import euler_sample
from fmsched.schedules import uniform_schedule
from fmsched.unet import UNet
from fmsched.utils import (add_config_args, apply_overrides, atomic_json, cfg_from_args, count_params, deep_merge,
                           get_rng_state, pick_device, seed_everything, set_rng_state, stable_hash, torch_load)

FROZEN_KEYS = ("model", "diffusion")  # architecture / noise-schedule cannot change when resuming


def make_state(step, net, ema, opt, cfg, kind, last_loss):
    return {"step": step, "model": net.state_dict(), "ema": ema.state_dict(), "optim": opt.state_dict(),
            "rng": get_rng_state(), "cfg": cfg, "kind": kind, "last_loss": last_loss,
            "arch_hash": stable_hash([cfg["model"], cfg["diffusion"], kind]), "cfg_hash": stable_hash(cfg["train"])}


@torch.no_grad()
def ema_update(ema, net, decay, step):
    d = min(decay, (1 + step) / (10 + step))
    for pe, p in zip(ema.parameters(), net.parameters()):
        pe.lerp_(p, 1 - d)
    for be, b in zip(ema.buffers(), net.buffers()):
        be.copy_(b)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_args(ap)
    ap.add_argument("--model", choices=["fm", "ddpm"], help="objective (required for a new run)")
    ap.add_argument("--run", required=True, help="run name -> <paths.runs>/<run>")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--init-from", help="checkpoint to warm-start a NEW run from (weights+EMA; step restarts at 0 unless --keep-step)")
    ap.add_argument("--keep-step", action="store_true")
    ap.add_argument("--no-optim", action="store_true", help="with --init-from: do not load optimizer state")
    args = ap.parse_args()

    cfg = cfg_from_args(args)
    run_dir = Path(cfg["paths"]["runs"]) / args.run
    ck = CheckpointManager(run_dir / "ckpt", cfg["train"]["keep_last"], cfg["train"]["keep_every"])
    device = pick_device(cfg["train"]["device"])
    hist_path = run_dir / "config_history.json"
    state, changes = None, []

    if args.resume:
        latest = ck.latest()
        if latest is None:
            raise SystemExit(f"nothing to resume in {run_dir/'ckpt'}")
        state = torch_load(latest, device)
        kind = state["kind"]
        saved = state["cfg"]
        new = deep_merge(saved, {})
        changes = apply_overrides(new, args.sets)  # on resume only --set is applied; config files are ignored
        for k, _, _ in changes:
            if k.split(".")[0] in FROZEN_KEYS:
                raise SystemExit(f"cannot change '{k}' while resuming (architecture/noise schedule are frozen); "
                                 f"use --init-from to fork a new version instead")
        cfg = new
    else:
        if ck.list():
            raise SystemExit(f"{run_dir} already has checkpoints: use --resume, or choose a new --run name "
                             f"(a working model is never overwritten)")
        if not args.model:
            raise SystemExit("--model {fm,ddpm} is required for a new run")
        kind = args.model

    tc = cfg["train"]
    seed_everything(cfg["seed"])
    net = UNet(**cfg["model"]).to(device)
    ema = UNet(**cfg["model"]).to(device).requires_grad_(False)
    ema.load_state_dict(net.state_dict())
    opt = torch.optim.AdamW(net.parameters(), lr=tc["lr"], weight_decay=tc["weight_decay"])
    path = build_path(cfg, kind, device)
    step, last_loss = 0, None

    if state is not None:
        net.load_state_dict(state["model"]); ema.load_state_dict(state["ema"]); opt.load_state_dict(state["optim"])
        step, last_loss = state["step"], state.get("last_loss")
        set_rng_state(state["rng"])
        print(f"[resume] {run_dir.name} from step {step}" + (f", changes: {changes}" if changes else ""))
    elif args.init_from:
        src = torch_load(args.init_from, device)
        if src["kind"] != kind:
            raise SystemExit(f"--init-from checkpoint is '{src['kind']}' but --model is '{kind}'")
        net.load_state_dict(src["model"]); ema.load_state_dict(src["ema"])
        if not args.no_optim:
            opt.load_state_dict(src["optim"])
        if args.keep_step:
            step = src["step"]
        print(f"[fork] weights from {args.init_from} (step {src['step']}) -> new run {args.run}")

    run_dir.mkdir(parents=True, exist_ok=True)
    if changes or state is None:
        hist = []
        if hist_path.exists():
            import json
            hist = json.load(open(hist_path))
        hist.append({"step": step, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                     "event": "resume" if state is not None else ("fork" if args.init_from else "start"),
                     "changes": changes, "parent": args.init_from})
        atomic_json(hist, hist_path)
    atomic_json({"run": args.run, "kind": kind, "params": count_params(net), "parent": args.init_from,
                 "arch_hash": stable_hash([cfg["model"], cfg["diffusion"], kind])}, run_dir / "metadata.json")

    x_train, _ = D.load_mnist_u8(cfg["paths"]["data"], True, cfg["data"]["limit"], device)
    N = len(x_train)

    # metrics.csv: drop rows beyond the resumed step (crash between log and save)
    mpath = run_dir / "metrics.csv"
    rows = []
    if mpath.exists():
        rows = [r for r in csv.reader(open(mpath)) if r and (r[0] == "step" or int(r[0]) <= step)]
    with open(mpath, "w", newline="") as f:
        csv.writer(f).writerows(rows or [["step", "loss", "lr", "grad_norm", "elapsed_s"]])
    logf = open(mpath, "a", newline="")
    logw = csv.writer(logf)

    stop = {"flag": False}
    for sig in (signal.SIGINT, getattr(signal, "SIGTERM", None)):
        if sig is not None:
            signal.signal(sig, lambda *_: stop.__setitem__("flag", True))

    fixed_noise = torch.randn(64, 1, 32, 32, generator=torch.Generator().manual_seed(0)).to(device)

    def checkpoint():
        ck.save(make_state(step, net, ema, opt, cfg, kind, last_loss))
        (run_dir / "samples").mkdir(exist_ok=True)
        x = euler_sample(path, ema.eval(), fixed_noise, uniform_schedule(50))
        save_image((x.clamp(-1, 1) + 1) / 2, run_dir / "samples" / f"step_{step:07d}.png", nrow=8)
        logf.flush()

    t0, run_loss, n_run = time.time(), 0.0, 0
    net.train()
    print(f"[train] {kind} | {count_params(net)/1e6:.2f}M params | device={device} | step {step} -> {tc['max_steps']}")
    while step < tc["max_steps"] and not stop["flag"]:
        lr = tc["lr"] * min(1.0, (step + 1) / max(1, tc["warmup_steps"]))
        for g in opt.param_groups:
            g["lr"] = lr
        x1 = D.to_float(x_train[torch.randint(0, N, (tc["batch_size"],), device=device)])
        eps = torch.randn_like(x1)
        s = torch.rand(x1.shape[0], device=device)
        xs, target = path.train_pair(x1, eps, s)
        loss = F.mse_loss(net(xs, path.net_time(s)), target)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(net.parameters(), tc["grad_clip"])
        opt.step()
        step += 1
        ema_update(ema, net, tc["ema_decay"], step)
        run_loss += loss.item(); n_run += 1
        if step % tc["log_every"] == 0:
            last_loss = run_loss / n_run
            logw.writerow([step, f"{last_loss:.6f}", f"{lr:.3e}", f"{gn:.4f}", f"{time.time()-t0:.1f}"])
            logf.flush()
            print(f"step {step:7d} | loss {last_loss:.4f} | lr {lr:.2e} | {time.time()-t0:.0f}s")
            run_loss, n_run = 0.0, 0
        if step % tc["save_every"] == 0:
            checkpoint(); net.train()
    if stop["flag"]:
        print("[signal] interrupt received: saving checkpoint before exit")
    if step % tc["save_every"] != 0 or stop["flag"]:
        checkpoint()
    logf.close()
    print(f"[done] step {step}. Resume with: python scripts/train.py --run {args.run} --resume")


if __name__ == "__main__":
    main()
