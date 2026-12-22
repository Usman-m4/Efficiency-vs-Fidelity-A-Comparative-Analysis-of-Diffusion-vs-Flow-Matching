"""Unified probability-path view (Part 1, Eq. 5):  x_s = alpha_s * x_data + sigma_s * eps,  s=0 noise -> s=1 data.

  FM   : alpha_s = s,            sigma_s = 1 - s                 (network predicts velocity x_data - eps)
  DDPM : alpha_s = sqrt(abar_t), sigma_s = sqrt(1 - abar_t),
         t(s) = T * (tau_min + (1 - tau_min) * (1 - s))          (network predicts noise eps)

Both give the sampling ODE dx/ds = v(x, s) = alpha'_s * x_hat + sigma'_s * eps_hat, so the SAME Euler
solver and the SAME time grids are used for both models. log(abar) is interpolated with a monotone
cubic (PCHIP) so alpha, sigma and their derivatives are smooth at continuous t.
"""
from __future__ import annotations

import numpy as np
import torch


class FMPath:
    kind = "fm"

    def coeffs(self, s):
        one = torch.ones_like(s)
        return s, 1.0 - s, one, -one

    def net_time(self, s):
        return s

    def train_pair(self, x1, eps, s):
        a = s.view(-1, 1, 1, 1)
        return a * x1 + (1 - a) * eps, x1 - eps  # (x_s, regression target)

    def velocity(self, net, x, s):
        return net(x, self.net_time(s))


class DDPMPath:
    kind = "ddpm"

    def __init__(self, T=1000, beta_start=1e-4, beta_end=0.02, tau_min=0.001, n_table=20001, device="cpu"):
        from scipy.interpolate import PchipInterpolator

        self.T, self.tau_min, self.n = T, tau_min, n_table
        betas = np.linspace(beta_start, beta_end, T, dtype=np.float64)
        log_abar = np.concatenate([[0.0], np.log(np.cumprod(1.0 - betas))])
        pchip = PchipInterpolator(np.arange(T + 1), log_abar)
        dpchip = pchip.derivative()
        sg = np.linspace(0.0, 1.0, n_table)
        t = T * (tau_min + (1 - tau_min) * (1 - sg))
        L, dL = pchip(t), dpchip(t)
        abar = np.exp(L)
        alpha, sigma = np.sqrt(abar), np.sqrt(1 - abar)
        dt_ds = -T * (1 - tau_min)
        dalpha = 0.5 * dL * alpha * dt_ds
        dsigma = -(dL * abar) / (2 * sigma) * dt_ds
        self.tab = torch.tensor(np.stack([alpha, sigma, dalpha, dsigma]), dtype=torch.float32, device=device)
        self.to(device)

    def to(self, device):
        self.tab = self.tab.to(device)
        return self

    def coeffs(self, s):
        pos = s.clamp(0, 1) * (self.n - 1)
        lo = pos.floor().long().clamp(max=self.n - 2)
        w = pos - lo
        out = self.tab[:, lo] * (1 - w) + self.tab[:, lo + 1] * w
        return out[0], out[1], out[2], out[3]

    def net_time(self, s):  # continuous diffusion time in [tau_min, 1]
        return self.tau_min + (1 - self.tau_min) * (1 - s)

    def train_pair(self, x1, eps, s):
        a, sg, _, _ = self.coeffs(s)
        return a.view(-1, 1, 1, 1) * x1 + sg.view(-1, 1, 1, 1) * eps, eps

    def velocity(self, net, x, s):
        a, sg, da, ds = (c.view(-1, 1, 1, 1) for c in self.coeffs(s))
        eps_hat = net(x, self.net_time(s))
        x_hat = (x - sg * eps_hat) / a
        return da * x_hat + ds * eps_hat


def build_path(cfg: dict, kind: str, device="cpu"):
    if kind == "fm":
        return FMPath()
    if kind == "ddpm":
        d = cfg["diffusion"]
        return DDPMPath(d["T"], d["beta_start"], d["beta_end"], d["tau_min"], device=device)
    raise ValueError(kind)
