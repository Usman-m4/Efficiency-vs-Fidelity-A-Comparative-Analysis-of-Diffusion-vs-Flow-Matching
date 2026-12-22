"""MNIST (the dataset used by Gupta & Taiwade 2025) as in-memory uint8 tensors.

Batches are drawn with torch.randint from the global RNG (no DataLoader), so the data order
is restored exactly when training resumes from a checkpoint.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torchvision import datasets


def load_mnist_u8(root: str, train: bool, limit=None, device="cpu") -> tuple[torch.Tensor, torch.Tensor]:
    ds = datasets.MNIST(root=root, train=train, download=True)
    x = ds.data  # (N,28,28) uint8
    y = ds.targets
    if limit:
        x, y = x[: int(limit)], y[: int(limit)]
    x = F.pad(x, (2, 2, 2, 2))  # 28x28 -> 32x32 by zero padding (pixels unchanged)
    return x.to(device), y.to(device)


def to_float(x_u8: torch.Tensor) -> torch.Tensor:
    """uint8 (B,32,32) -> float (B,1,32,32) in [-1, 1]."""
    return (x_u8.float().unsqueeze(1) / 127.5) - 1.0


def to_u8(x: torch.Tensor) -> torch.Tensor:
    return ((x.clamp(-1, 1) + 1.0) * 127.5).round().to(torch.uint8)
