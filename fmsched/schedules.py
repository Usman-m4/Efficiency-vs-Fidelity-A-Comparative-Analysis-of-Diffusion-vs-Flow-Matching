"""Time schedules s_0=0 < ... < s_N=1 for an N-step (= N NFE) Euler sampler (Part 1, Sec 3.2-3.3).

  uniform_schedule   : s_k = k/N                                  (baseline, no calibration)
  variation_schedule : a_i from reference trajectories (Eq. 6) -> density rho (Eq. 7) -> s_k = R^-1(k/N)
  gits_schedule      : adapted GITS (Chen et al. 2024): 1-step Euler cost table + dynamic programming
All schedules are computed from the SAME frozen reference trajectories; nothing is tuned on test metrics.
"""
from __future__ import annotations

import numpy as np
import torch


def uniform_schedule(N: int) -> np.ndarray:
    return np.linspace(0.0, 1.0, N + 1)


@torch.no_grad()
def reference_trajectory(path, net, x0: torch.Tensor, K: int, store_dtype=torch.float32):
    """Euler with K uniform intervals. Returns x (K+1,M,D) and v (K+1,M,D) at u_i = i/K (v_K at s=1)."""
    M = x0.shape[0]
    x = x0.clone()
    xs = torch.empty(K + 1, M, x0[0].numel(), dtype=store_dtype, device=x0.device)
    vs = torch.empty_like(xs)
    h = 1.0 / K
    for i in range(K + 1):
        s = torch.full((M,), i * h, device=x0.device)
        v = path.velocity(net, x, s)
        xs[i], vs[i] = x.flatten(1).to(store_dtype), v.flatten(1).to(store_dtype)
        if i < K:
            x = x + h * v
    return xs, vs


@torch.no_grad()
def variation_profile(vs: torch.Tensor) -> np.ndarray:
    """Eq. 6: a_i = mean_m || v_{i+1} - v_i ||_2 / (u_{i+1} - u_i),  i = 0..K-1  (u spacing = 1/K)."""
    K = vs.shape[0] - 1
    acc = torch.zeros(K, device=vs.device, dtype=torch.float64)
    for i in range(K):
        acc[i] = (vs[i + 1].float() - vs[i].float()).norm(dim=-1).mean()
    return (acc * K).cpu().numpy()


@torch.no_grad()
def gits_cost_matrix(xs: torch.Tensor, vs: torch.Tensor, comp: float, chunk: int = 128) -> np.ndarray:
    """C[i,j] (i<j) = mean_m || x_i + comp*(u_j-u_i)*v_i - x_j ||_2 : error of ONE Euler jump i -> j."""
    K1 = xs.shape[0]
    K = K1 - 1
    u = torch.arange(K1, device=xs.device, dtype=torch.float32) / K
    C = torch.zeros(K1, K1, device=xs.device)
    for i in range(K1 - 1):
        xi, vi = xs[i].float(), vs[i].float()
        for j0 in range(i + 1, K1, chunk):
            j1 = min(K1, j0 + chunk)
            du = (u[j0:j1] - u[i])[:, None, None]
            pred = xi[None] + comp * du * vi[None]
            C[i, j0:j1] = (pred - xs[j0:j1].float()).norm(dim=-1).mean(1)
    return C.cpu().numpy()


def variation_schedule(a: np.ndarray, N: int, p: float, lam: float = 0.1, offset_rel: float = 1e-3) -> np.ndarray:
    """Eq. 7 with the positive offset of Eq. 6:  a <- a + offset_rel*mean(a);  rho = (1-lam) a^p/int a^p + lam."""
    K = len(a)
    a = a + offset_rel * a.mean()
    w = a ** p
    rho = (1 - lam) * w / w.mean() + lam            # piecewise constant on K intervals, integrates to 1
    R = np.concatenate([[0.0], np.cumsum(rho) / K])  # R(u_i), R(0)=0, R(1)=1
    u = np.linspace(0.0, 1.0, K + 1)
    s = np.interp(np.arange(N + 1) / N, R, u)
    s[0], s[-1] = 0.0, 1.0
    return s


def gits_schedule(C: np.ndarray, N: int) -> np.ndarray:
    """Pick N-step path 0=i_0<...<i_N=K minimising the summed jump cost (dynamic programming)."""
    K1 = C.shape[0]
    K = K1 - 1
    if N > K:
        raise ValueError("N must not exceed K")
    Cm = np.where(np.triu(np.ones((K1, K1), bool), 1), C, np.inf)
    dp = np.full((N + 1, K1), np.inf)
    arg = np.zeros((N + 1, K1), dtype=int)
    dp[0, 0] = 0.0
    for n in range(1, N + 1):
        tot = dp[n - 1][:, None] + Cm
        arg[n] = tot.argmin(0)
        dp[n] = tot.min(0)
    idx, j = [K], K
    for n in range(N, 0, -1):
        j = arg[n][j]
        idx.append(j)
    return np.array(idx[::-1], dtype=np.float64) / K
