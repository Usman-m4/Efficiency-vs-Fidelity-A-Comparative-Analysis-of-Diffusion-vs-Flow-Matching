"""Fast correctness tests (CPU, seconds). Run:  python tests/test_core.py   (or pytest tests/)"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch

from fmsched.paths import DDPMPath, FMPath
from fmsched.schedules import gits_schedule, uniform_schedule, variation_schedule
from fmsched.stats import tost
from fmsched.unet import UNet
from fmsched.utils import count_params


def test_param_count_matches_paper():
    n = count_params(UNet(base_ch=64, ch_mult=(1, 2, 4), attn_levels=(1,), temb_dim=256, groups=8))
    print("params", n)
    assert 4.0e6 < n < 5.0e6, n


def test_unet_shapes():
    net = UNet(base_ch=16, temb_dim=64, groups=4)
    assert net(torch.randn(3, 1, 32, 32), torch.rand(3)).shape == (3, 1, 32, 32)


def test_ddpm_path_derivatives_and_endpoints():
    p = DDPMPath()
    s = torch.linspace(0.05, 0.95, 7, dtype=torch.float32)
    h = 1e-3
    a0, s0, da, ds = p.coeffs(s)
    a1, s1, _, _ = p.coeffs(s + h); am, sm, _, _ = p.coeffs(s - h)
    assert torch.allclose(da, (a1 - am) / (2 * h), rtol=2e-2, atol=2e-2)
    assert torch.allclose(ds, (s1 - sm) / (2 * h), rtol=2e-2, atol=2e-2)
    a, sg, _, _ = p.coeffs(torch.tensor([0.0, 1.0]))
    assert a[0] < 0.01 and sg[0] > 0.999 and a[1] > 0.99 and sg[1] < 0.02   # noise at s=0, data at s=1
    assert torch.allclose(a0 ** 2 + s0 ** 2, torch.ones_like(a0), atol=1e-5)  # variance preserving


def test_fm_velocity_is_exact_for_straight_path():
    # network that returns the true constant velocity => Euler with ANY grid is exact
    x1, eps = torch.randn(4, 1, 32, 32), torch.randn(4, 1, 32, 32)
    net = lambda x, t: x1 - eps
    from fmsched.sampler import euler_sample
    out = euler_sample(FMPath(), net, eps, [0, 0.1, 0.55, 1.0])
    assert torch.allclose(out, x1, atol=1e-5)


def test_schedules_valid():
    K = 200
    a = np.abs(np.sin(np.linspace(0, 3, K))) + 0.1
    for p in (0.5, 1.0):
        g = variation_schedule(a, 10, p)
        assert g[0] == 0 and g[-1] == 1 and np.all(np.diff(g) > 0)
    # uniform lambda=1 collapses to uniform
    assert np.allclose(variation_schedule(a, 10, 1.0, lam=1.0), uniform_schedule(10), atol=1e-6)
    # high-variation region gets denser steps
    a2 = np.ones(K); a2[:20] = 50
    g = variation_schedule(a2, 10, 1.0, lam=0.1)
    assert (g <= 0.1).sum() > (uniform_schedule(10) <= 0.1).sum()


def test_gits_dp_matches_bruteforce():
    import itertools
    rng = np.random.default_rng(0)
    K, N = 9, 3
    C = np.abs(rng.normal(size=(K + 1, K + 1)))
    best = min(itertools.combinations(range(1, K), N - 1), key=lambda mid: sum(C[i, j] for i, j in zip((0,) + mid, mid + (K,))))
    assert np.allclose(gits_schedule(C, N) * K, [0, *best, K])


def test_tost():
    assert tost(np.array([0.01, -0.02, 0.0, 0.01, -0.01]), 0.5)["equivalent"]
    assert not tost(np.array([1.0, 1.2, 0.9, 1.1, 1.0]), 0.5)["equivalent"]


def test_resume_is_bit_exact():
    """train 20 steps straight  ==  train 10, 'crash', resume to 20   (weights identical)."""
    tmp = Path(tempfile.mkdtemp())
    base = [sys.executable, str(ROOT / "scripts" / "train.py"), "--config", str(ROOT / "configs" / "smoke.yaml"),
            "--set", f"paths.runs={tmp/'runs'}", "--set", f"paths.data={ROOT/'data'}", "--set", "train.device=cpu",
            "--set", "train.save_every=10", "--set", "train.log_every=5"]
    run = lambda *a: subprocess.run(base + list(a), check=True, capture_output=True, text=True)
    run("--model", "fm", "--run", "straight", "--set", "train.max_steps=20")
    run("--model", "fm", "--run", "split", "--set", "train.max_steps=10")
    run("--run", "split", "--resume", "--set", "train.max_steps=20")
    from fmsched.utils import torch_load
    a = torch_load(tmp / "runs/straight/ckpt/step_0000020.pt")["model"]
    b = torch_load(tmp / "runs/split/ckpt/step_0000020.pt")["model"]
    assert all(torch.equal(a[k], b[k]) for k in a), "resume changed the trajectory"


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok  ", name)
