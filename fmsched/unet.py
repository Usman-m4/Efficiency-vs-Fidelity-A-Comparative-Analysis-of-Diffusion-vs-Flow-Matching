"""Shared time-conditioned U-Net (paper Table I): 3 down / 3 up levels, channels [64,128,256],
self-attention at 16x16 (128 ch), sinusoidal time embedding inside ResNet blocks, ~4.5M params.
The same architecture is used for the flow-matching (velocity) and DDPM (noise) objectives."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinusoidalEmb(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half = self.dim // 2
        freqs = torch.exp(-math.log(10000.0) * torch.arange(half, device=t.device) / half)
        args = (t.float() * 1000.0)[:, None] * freqs[None]
        return torch.cat([args.sin(), args.cos()], dim=-1)


class ResBlock(nn.Module):
    def __init__(self, cin, cout, temb, groups):
        super().__init__()
        self.n1 = nn.GroupNorm(groups, cin)
        self.c1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.t = nn.Linear(temb, cout)
        self.n2 = nn.GroupNorm(groups, cout)
        self.c2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, emb):
        h = self.c1(F.silu(self.n1(x)))
        h = h + self.t(emb)[:, :, None, None]
        h = self.c2(F.silu(self.n2(h)))
        return h + self.skip(x)


class SelfAttn(nn.Module):
    def __init__(self, ch, groups, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(groups, ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.proj = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, hh, ww = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, hh * ww).unbind(1)
        o = F.scaled_dot_product_attention(q.transpose(-1, -2), k.transpose(-1, -2), v.transpose(-1, -2))
        return x + self.proj(o.transpose(-1, -2).reshape(b, c, hh, ww))


class UNet(nn.Module):
    def __init__(self, in_ch=1, base_ch=64, ch_mult=(1, 2, 4), attn_levels=(1,), temb_dim=256, groups=8, up_cap=None):
        super().__init__()
        chs = [base_ch * m for m in ch_mult]
        L = len(chs)
        self.temb = nn.Sequential(SinusoidalEmb(base_ch), nn.Linear(base_ch, temb_dim), nn.SiLU(),
                                  nn.Linear(temb_dim, temb_dim))
        self.conv_in = nn.Conv2d(in_ch, base_ch, 3, padding=1)
        self.down, self.down_attn, self.downs = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        ch = base_ch
        for l, c in enumerate(chs):
            self.down.append(ResBlock(ch, c, temb_dim, groups))
            self.down_attn.append(SelfAttn(c, groups) if l in attn_levels else nn.Identity())
            ch = c
            if l < L - 1:
                self.downs.append(nn.Conv2d(c, c, 3, stride=2, padding=1))
        self.mid = ResBlock(ch, ch, temb_dim, groups)
        self.up, self.up_attn = nn.ModuleList(), nn.ModuleList()
        for l in reversed(range(L)):
            c = chs[l]
            co = min(c, up_cap or 2 * base_ch)  # decoder width capped (keeps the model at ~4.5M params, paper Table I)
            self.up.append(ResBlock(ch + c, co, temb_dim, groups))
            self.up_attn.append(SelfAttn(co, groups) if l in attn_levels else nn.Identity())
            ch = co
        self.out = nn.Sequential(nn.GroupNorm(groups, ch), nn.SiLU(), nn.Conv2d(ch, in_ch, 3, padding=1))
        self.L = L

    def forward(self, x, t):
        emb = self.temb(t)
        h = self.conv_in(x)
        skips = []
        for l in range(self.L):
            h = self.down_attn[l](self.down[l](h, emb))
            skips.append(h)
            if l < self.L - 1:
                h = self.downs[l](h)
        h = self.mid(h, emb)
        for i, l in enumerate(reversed(range(self.L))):
            h = torch.cat([h, skips.pop()], dim=1)
            h = self.up_attn[i](self.up[i](h, emb))
            if l > 0:
                h = F.interpolate(h, scale_factor=2, mode="nearest")
        return self.out(h)
