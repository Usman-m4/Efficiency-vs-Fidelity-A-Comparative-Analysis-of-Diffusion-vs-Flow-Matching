"""Quality metrics: Frechet distance on frozen-classifier features (primary), optional Inception FD
(secondary), k-NN precision/recall (Kynkaanniemi 2019), and GPU timing helpers."""
from __future__ import annotations

import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import linalg


class DigitClassifier(nn.Module):
    """Small CNN trained on MNIST *train* only; penultimate layer = feature extractor."""

    def __init__(self, feat_dim=128):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.ReLU(), nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
            nn.Linear(128 * 8 * 8, feat_dim), nn.ReLU())
        self.head = nn.Linear(feat_dim, 10)

    def features(self, x):
        return self.body(x)

    def forward(self, x):
        return self.head(self.features(x))


@torch.no_grad()
def extract(fn, images: torch.Tensor, batch=1000) -> np.ndarray:
    out = [fn(images[i:i + batch]).float().cpu() for i in range(0, len(images), batch)]
    return torch.cat(out).numpy().astype(np.float64)


def gaussian_stats(feats: np.ndarray):
    return feats.mean(0), np.cov(feats, rowvar=False)


def frechet_distance(mu1, s1, mu2, s2, eps=1e-6) -> float:
    diff = mu1 - mu2
    covmean = linalg.sqrtm(s1.dot(s2))  # (scipy >= 1.16 dropped the `disp` argument)
    if not np.isfinite(covmean).all():
        off = np.eye(s1.shape[0]) * eps
        covmean = linalg.sqrtm((s1 + off).dot(s2 + off))
    covmean = covmean.real
    return float(diff.dot(diff) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))


def _kth_radius(feats: torch.Tensor, k: int, chunk=1000) -> torch.Tensor:
    radii = []
    for i in range(0, len(feats), chunk):
        d = torch.cdist(feats[i:i + chunk], feats)
        radii.append(d.topk(k + 1, dim=1, largest=False).values[:, -1])  # k+1 because self-distance = 0
    return torch.cat(radii)


@torch.no_grad()
def knn_radii(feats: np.ndarray, k=3, device="cpu", chunk=1000) -> np.ndarray:
    return _kth_radius(torch.tensor(feats, dtype=torch.float32, device=device), k, chunk).cpu().numpy()


@torch.no_grad()
def precision_recall(real: np.ndarray, fake: np.ndarray, k=3, device="cpu", real_radii=None, chunk=1000):
    """Improved precision/recall. Returns (precision, recall, real_radii) so real radii can be cached."""
    R = torch.tensor(real, dtype=torch.float32, device=device)
    G = torch.tensor(fake, dtype=torch.float32, device=device)
    rr = torch.as_tensor(real_radii, device=device) if real_radii is not None else _kth_radius(R, k, chunk)
    rf = _kth_radius(G, k, chunk)
    prec_hits, rec_mask = 0, torch.zeros(len(R), dtype=torch.bool, device=device)
    for i in range(0, len(G), chunk):
        d = torch.cdist(G[i:i + chunk], R)                      # (g, r)
        prec_hits += (d <= rr[None]).any(1).sum().item()
        rec_mask |= (d <= rf[i:i + chunk, None]).any(0)
    return prec_hits / len(G), rec_mask.float().mean().item(), rr.cpu().numpy()


class InceptionFeatures:
    """Secondary metric. torchvision Inception-v3 (ImageNet weights) pool features, 2048-d.
    NOT identical to the TF-Inception used for standard FID numbers, so it is reported as 'FD-Inception'."""

    def __init__(self, device):
        from torchvision.models import Inception_V3_Weights, inception_v3

        m = inception_v3(weights=Inception_V3_Weights.IMAGENET1K_V1, aux_logits=True)
        m.fc = nn.Identity()
        self.m = m.to(device).eval().requires_grad_(False)
        self.device = device
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)

    @torch.no_grad()
    def __call__(self, x):  # x in [-1,1], (B,1,32,32)
        x = ((x.clamp(-1, 1) + 1) / 2).repeat(1, 3, 1, 1)
        x = F.interpolate(x, size=(299, 299), mode="bilinear", align_corners=False)
        return self.m((x - self.mean) / self.std)


# ----------------------------------------------------------------------------- timing
def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()


@torch.no_grad()
def time_fn(fn, device, warmup=10, repeats=50):
    """Median/IQR wall-clock of fn() with warm-up and GPU synchronisation; also peak CUDA memory."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        fn()
    sync(device)
    ts = []
    for _ in range(repeats):
        sync(device)
        t0 = time.perf_counter()
        fn()
        sync(device)
        ts.append(time.perf_counter() - t0)
    ts = np.array(ts)
    peak = torch.cuda.max_memory_allocated() / 2**20 if device.type == "cuda" else None
    return {"median_s": float(np.median(ts)), "q25_s": float(np.quantile(ts, .25)),
            "q75_s": float(np.quantile(ts, .75)), "peak_mem_mb": peak}
