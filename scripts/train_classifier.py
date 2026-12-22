"""Train the frozen digit classifier (feature extractor for the primary Frechet distance) on MNIST *train* only.
Resumable per epoch. Also caches real-test-set feature statistics used by evaluate.py."""
import argparse
from pathlib import Path

import _common  # noqa: F401
import numpy as np
import torch
import torch.nn.functional as F

from fmsched import data as D
from fmsched.metrics import DigitClassifier, extract, gaussian_stats, knn_radii
from fmsched.utils import (add_config_args, atomic_torch_save, cfg_from_args, pick_device, seed_everything, torch_load)


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    args = ap.parse_args()
    cfg = cfg_from_args(args)
    cc = cfg["classifier"]
    device = pick_device(cfg["train"]["device"])
    out = Path(cfg["paths"]["runs"]) / "classifier"
    out.mkdir(parents=True, exist_ok=True)
    seed_everything(cfg["seed"])
    net = DigitClassifier(cc["feat_dim"]).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=cc["lr"])
    ep0, ck = 0, out / "classifier.pt"
    if ck.exists():
        st = torch_load(ck, device)
        net.load_state_dict(st["model"]); opt.load_state_dict(st["optim"]); ep0 = st["epoch"]
        print(f"[resume] classifier at epoch {ep0}")
    x, y = D.load_mnist_u8(cfg["paths"]["data"], True, cfg["data"]["limit"], device)
    xt, yt = D.load_mnist_u8(cfg["paths"]["data"], False, cfg["data"]["limit"], device)
    for ep in range(ep0, cc["epochs"]):
        net.train()
        perm = torch.randperm(len(x), device=device)
        for i in range(0, len(x), cc["batch_size"]):
            idx = perm[i:i + cc["batch_size"]]
            loss = F.cross_entropy(net(D.to_float(x[idx])), y[idx])
            opt.zero_grad(); loss.backward(); opt.step()
        net.eval()
        with torch.no_grad():
            acc = (torch.cat([net(D.to_float(xt[i:i + 1000])).argmax(1) for i in range(0, len(xt), 1000)]) == yt).float().mean().item()
        print(f"epoch {ep+1}/{cc['epochs']} | test acc {acc:.4f}")
        atomic_torch_save({"model": net.state_dict(), "optim": opt.state_dict(), "epoch": ep + 1, "acc": acc}, ck)
    net.eval().requires_grad_(False)
    feats = extract(lambda b: net.features(D.to_float(b)), xt)  # real test set features
    mu, sigma = gaussian_stats(feats)
    radii = knn_radii(feats, cfg["evaluation"]["knn_k"], device)
    np.savez(out / "real_stats.npz", mu=mu, sigma=sigma, feats=feats.astype(np.float32), radii=radii, n=len(feats))
    print(f"[done] real-feature stats cached ({len(feats)} test images) -> {out/'real_stats.npz'}")


if __name__ == "__main__":
    main()
