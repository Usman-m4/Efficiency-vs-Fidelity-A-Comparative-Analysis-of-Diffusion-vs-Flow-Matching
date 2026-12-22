"""Pre-specified statistical tests for H1-H3. Calibration repeats are NOT independent training runs, so every test is
on paired differences across repeats (conditional on one checkpoint per model), as stated in Part 1 Sec 3.3."""
from __future__ import annotations

import numpy as np
from scipy import stats


def paired_summary(d: np.ndarray, alpha=0.05) -> dict:
    """d = baseline - method (positive = method better). One-sided test of mean(d) > 0 + 95% two-sided CI."""
    d = np.asarray(d, float)
    n = len(d)
    m, sd = d.mean(), d.std(ddof=1) if n > 1 else float("nan")
    se = sd / np.sqrt(n) if n > 1 else float("nan")
    t = m / se if se and se > 0 else (np.inf if m > 0 else -np.inf if m < 0 else 0.0)
    p_one = float(stats.t.sf(t, n - 1)) if n > 1 else float("nan")
    h = stats.t.ppf(1 - alpha / 2, n - 1) * se if n > 1 else float("nan")
    return {"n": n, "mean": float(m), "sd": float(sd), "ci95": [float(m - h), float(m + h)], "p_one_sided": p_one}


def tost(d: np.ndarray, margin: float, alpha=0.05) -> dict:
    """Two one-sided t-tests: equivalent if mean(d) lies within (-margin, +margin) at level alpha."""
    d = np.asarray(d, float)
    n = len(d)
    m, se = d.mean(), d.std(ddof=1) / np.sqrt(n)
    if se == 0:
        pl = pu = 0.0 if abs(m) < margin else 1.0
    else:
        pl = float(stats.t.sf((m + margin) / se, n - 1))   # H0: mean <= -margin
        pu = float(stats.t.cdf((m - margin) / se, n - 1))  # H0: mean >= +margin
    p = max(pl, pu)
    return {"n": n, "mean": float(m), "margin": float(margin), "p_tost": float(p), "equivalent": bool(p < alpha)}


def variance_ratio(x: np.ndarray, y: np.ndarray) -> dict:
    """H3: is Var(x) < Var(y)? one-sided F-test (low power with 5 repeats: report descriptively too)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    sx, sy = x.std(ddof=1), y.std(ddof=1)
    F = (sx ** 2) / (sy ** 2) if sy > 0 else np.inf
    p = float(stats.f.cdf(F, len(x) - 1, len(y) - 1))
    return {"sd_x": float(sx), "sd_y": float(sy), "ratio_sd": float(sx / sy) if sy > 0 else float("inf"), "p_one_sided": p}
