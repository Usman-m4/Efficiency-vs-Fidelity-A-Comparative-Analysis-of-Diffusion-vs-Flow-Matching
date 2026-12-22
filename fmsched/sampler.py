"""Forward-Euler sampler on an arbitrary time grid. One network call per step => NFE = N exactly."""
from __future__ import annotations

import torch


@torch.no_grad()
def euler_sample(path, net, x0: torch.Tensor, grid, return_traj: bool = False):
    """x_{k+1} = x_k + (s_{k+1}-s_k) v(x_k, s_k). No extra final denoising call (endpoints are matched)."""
    x = x0
    traj = [x0] if return_traj else None
    B = x0.shape[0]
    n_calls = 0
    for k in range(len(grid) - 1):
        s = torch.full((B,), float(grid[k]), device=x0.device)
        x = x + float(grid[k + 1] - grid[k]) * path.velocity(net, x, s)
        n_calls += 1
        if return_traj:
            traj.append(x)
    assert n_calls == len(grid) - 1
    return (x, traj) if return_traj else x
