"""Stage: aggregate cached results -> tables, figures and the H1-H3 verdicts used in the Part 2 report."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import _common  # noqa: F401
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from fmsched.stats import paired_summary, tost, variance_ratio
from fmsched.utils import add_config_args, atomic_json, cfg_from_args

COL = {"uniform": "#555555", "var_p0.5": "#1f77b4", "var_p1.0": "#2ca02c", "gits": "#d62728"}


def load(results_dir, model):
    rows = []
    for f in (Path(results_dir) / model).glob("*.json"):
        if f.stem == "benchmark" or f.stem.startswith("straightness"):
            continue
        rows.append(json.load(open(f)))
    return rows


def fd_of(rows, sched, N, M=None, rep=None):
    for r in rows:
        if r["sched"] == sched and r["N"] == N and r["M"] == M and r["rep"] == rep:
            return r["fd"]
    return None


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--fm", required=True); ap.add_argument("--ddpm", required=True)
    args = ap.parse_args()
    cfg = cfg_from_args(args)
    cc, ec, st = cfg["calibration"], cfg["evaluation"], cfg["stats"]
    out = Path(cfg["paths"]["report"]); out.mkdir(parents=True, exist_ok=True)
    models = {"FM": args.fm, "DDPM": args.ddpm}
    data = {k: load(cfg["paths"]["results"], v) for k, v in models.items()}
    scheds = ["uniform"] + [f"var_p{p}" for p in cc["p_list"]] + ["gits"]
    Mmax, M0 = cc["M_list"][-1], cc["M_list"][0]
    reps = range(cc["reps"])

    # ---------------- Table 1: uniform-Euler baseline (replicates the paper's setting with numbers + CIs-free single checkpoint)
    t1 = [["model", "NFE", "FD (classifier)", "precision", "recall", "class-conf"]]
    for k, rows in data.items():
        for N in ec["nfe_list"] + [ec["reference_nfe"]]:
            r = next((r for r in rows if r["sched"] == "uniform" and r["N"] == N), None)
            if r:
                t1.append([k, N, f"{r['fd']:.3f}", f"{r['precision']:.3f}", f"{r['recall']:.3f}", f"{r['class_conf']:.3f}"])
    # ---------------- Table 2: schedules, mean +- sd over calibration repeats
    t2 = [["model", "NFE", "M", "schedule", "FD mean", "FD sd", "rel. gain vs uniform (%)", "precision", "recall"]]
    for k, rows in data.items():
        for N in ec["nfe_list"]:
            u = fd_of(rows, "uniform", N)
            t2.append([k, N, "-", "uniform", f"{u:.3f}" if u is not None else "n/a", "-", "0.0", "", ""])
            for M in cc["M_list"]:
                for s in scheds[1:]:
                    sel = [r for r in rows if r["sched"] == s and r["N"] == N and r["M"] == M]
                    if not sel: continue
                    f = np.array([r["fd"] for r in sel])
                    gain = 100 * (u - f.mean()) / u if u else float("nan")
                    t2.append([k, N, M, s, f"{f.mean():.3f}", f"{f.std(ddof=1) if len(f) > 1 else 0:.3f}", f"{gain:.1f}",
                               f"{np.mean([r['precision'] for r in sel]):.3f}", f"{np.mean([r['recall'] for r in sel]):.3f}"])

    # ---------------- Hypotheses (Part 1 Sec 3.4)
    H = {"H1": {}, "H2": {}, "H3": {}}
    rel_gain = {}
    for k, rows in data.items():
        for N in ec["nfe_list"]:
            u = fd_of(rows, "uniform", N)
            for M in cc["M_list"]:
                for p in cc["p_list"]:
                    fv = [fd_of(rows, f"var_p{p}", N, M, r) for r in reps]
                    if u is None or any(v is None for v in fv): continue
                    d = u - np.array(fv)
                    ps = paired_summary(d, st["alpha"]); ps["rel_gain_mean"] = float(d.mean() / u)
                    ps["bonferroni_alpha"] = st["alpha"] / len(cc["p_list"])
                    ps["supported"] = bool(ps["p_one_sided"] < ps["bonferroni_alpha"] and ps["mean"] > 0)
                    H["H1"][f"{k}|N={N}|M={M}|p={p}"] = ps
                    rel_gain[(k, N, M, p)] = ps["rel_gain_mean"]
                # H2 equivalence with GITS, margin = pre-specified fraction of the uniform FD
                for p in cc["p_list"]:
                    a = [fd_of(rows, f"var_p{p}", N, M, r) for r in reps]; g = [fd_of(rows, "gits", N, M, r) for r in reps]
                    if u is None or any(v is None for v in a + g): continue
                    H["H2"][f"{k}|N={N}|M={M}|p={p}"] = tost(np.array(a) - np.array(g), st["equivalence_margin_rel"] * u, st["alpha"])
                # H3 stability at smallest M
                if M == M0:
                    g = [fd_of(rows, "gits", N, M, r) for r in reps]
                    for p in cc["p_list"]:
                        a = [fd_of(rows, f"var_p{p}", N, M, r) for r in reps]
                        if any(v is None for v in a + g): continue
                        vr = variance_ratio(np.array(a), np.array(g)); vr["supported"] = bool(vr["sd_x"] < vr["sd_y"] and vr["p_one_sided"] < st["alpha"])
                        H["H3"][f"{k}|N={N}|M={M}|p={p}"] = vr
    N10 = ec["nfe_list"][0]
    H["H1_summary"] = {"definition": "variation schedule beats uniform at the smallest NFE, with larger relative gain for DDPM than FM",
                       "ddpm_vs_fm_rel_gain": {f"p={p}": {"DDPM": rel_gain.get(("DDPM", N10, Mmax, p)), "FM": rel_gain.get(("FM", N10, Mmax, p))} for p in cc["p_list"]}}
    atomic_json(H, out / "hypotheses.json")

    # ---------------- write tables
    for name, tab in (("table_uniform_baseline", t1), ("table_schedules", t2)):
        with open(out / f"{name}.csv", "w", newline="") as f: csv.writer(f).writerows(tab)
        with open(out / f"{name}.md", "w") as f:
            f.write("| " + " | ".join(map(str, tab[0])) + " |\n|" + "---|" * len(tab[0]) + "\n")
            for r in tab[1:]: f.write("| " + " | ".join(map(str, r)) + " |\n")

    # ---------------- Fig 1: FD vs NFE
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), sharey=False)
    for ax, (k, rows) in zip(axs, data.items()):
        for s in scheds:
            xs, ys, es = [], [], []
            for N in ec["nfe_list"]:
                if s == "uniform":
                    v = fd_of(rows, s, N); vals = [v] if v is not None else []
                else:
                    vals = [fd_of(rows, s, N, Mmax, r) for r in reps]; vals = [v for v in vals if v is not None]
                if vals: xs.append(N); ys.append(np.mean(vals)); es.append(np.std(vals, ddof=1) if len(vals) > 1 else 0)
            if xs: ax.errorbar(xs, ys, yerr=es, marker="o", capsize=3, color=COL.get(s), label=s)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xticks(ec["nfe_list"]); ax.set_xticklabels(ec["nfe_list"])
        ax.set_title(f"{k} (M={Mmax}, mean ± sd over repeats)"); ax.set_xlabel("NFE"); ax.set_ylabel("Frechet distance (lower is better)")
        ax.legend(); ax.grid(alpha=.3, which="both")
    fig.tight_layout(); fig.savefig(out / "fig_fd_vs_nfe.png", dpi=160); plt.close(fig)

    # ---------------- Fig 2: stability at smallest M
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (k, rows) in zip(axs, data.items()):
        for i, s in enumerate(scheds[1:]):
            v = [fd_of(rows, s, N10, M0, r) for r in reps]; v = [x for x in v if x is not None]
            ax.scatter([i] * len(v), v, color=COL[s]); ax.boxplot(v, positions=[i], widths=.4) if v else None
        u = fd_of(rows, "uniform", N10)
        if u is not None: ax.axhline(u, ls="--", color=COL["uniform"], label="uniform")
        ax.set_xticks(range(len(scheds) - 1)); ax.set_xticklabels(scheds[1:]); ax.set_title(f"{k}: FD over {cc['reps']} calibration repeats (M={M0}, NFE={N10})")
        ax.set_ylabel("Frechet distance"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "fig_stability.png", dpi=160); plt.close(fig)

    # ---------------- Fig 3: example schedules
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for ax, (k, rows) in zip(axs, data.items()):
        for s in scheds:
            r = next((r for r in rows if r["sched"] == s and r["N"] == N10 and r["M"] == (None if s == "uniform" else Mmax) and r["rep"] in (None, 0)), None)
            if r: ax.plot(range(N10 + 1), r["grid"], marker="o", color=COL[s], label=s)
        ax.set_title(f"{k}: time grids for NFE={N10}"); ax.set_xlabel("step k"); ax.set_ylabel("s_k"); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "fig_schedules.png", dpi=160); plt.close(fig)

    # ---------------- Fig 4: sample grids
    fig, axs = plt.subplots(len(models), len(scheds), figsize=(2.6 * len(scheds), 2.8 * len(models)), squeeze=False)
    for i, (k, mname) in enumerate(models.items()):
        for j, s in enumerate(scheds):
            name = f"{s}_N{N10}" + ("" if s == "uniform" else f"_M{Mmax}_r0") + "_samples.npy"
            f = Path(cfg["paths"]["results"]) / mname / name
            ax = axs[i][j]; ax.axis("off"); ax.set_title(f"{k} {s}", fontsize=8)
            if f.exists():
                a = np.load(f)[:16, 0]; n = int(np.sqrt(len(a)))
                ax.imshow(np.vstack([np.hstack(a[r * n:(r + 1) * n]) for r in range(n)]), cmap="gray")
    fig.tight_layout(); fig.savefig(out / "fig_samples.png", dpi=160); plt.close(fig)

    # ---------------- Fig 5: speed profile + training curves (diagnostics)
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.6))
    for k, mname in models.items():
        sf = Path(cfg["paths"]["results"]) / mname / "straightness.json"
        if sf.exists():
            d = json.load(open(sf)); sp = np.array(d["speed_profile"])
            axs[0].plot(np.linspace(0, 1, len(sp)), sp, label=f"{k} (C={d['C_mean']:.3f})")
    axs[0].set_title("mean speed ||v(s)|| along reference paths"); axs[0].set_xlabel("s"); axs[0].legend(); axs[0].grid(alpha=.3)
    for k, mname in models.items():
        mp = Path(cfg["paths"]["runs"]) / mname.split("_s")[0] / "metrics.csv"
        for cand in (Path(cfg["paths"]["runs"]) / mname / "metrics.csv", mp):
            if cand.exists():
                r = list(csv.reader(open(cand)))[1:]
                if r: axs[1].plot([int(x[0]) for x in r], [float(x[1]) for x in r], label=k); break
    axs[1].set_title("training loss (note: different targets, not comparable)"); axs[1].set_xlabel("step"); axs[1].set_yscale("log"); axs[1].legend(); axs[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(out / "fig_diagnostics.png", dpi=160); plt.close(fig)

    # ---------------- console verdicts
    def line(tag, d):
        for key, v in d.items():
            if isinstance(v, dict) and "supported" in v: print(f"{tag} {key}: supported={v['supported']} | {({a: b for a, b in v.items() if a not in ('supported',)})}")
    print("\n== H1 (variation vs uniform) =="); line("H1", H["H1"])
    print("\n== H2 (equivalence vs GITS) =="); [print("H2", k, v) for k, v in H["H2"].items()]
    print("\n== H3 (stability at smallest M) =="); line("H3", H["H3"])
    print(f"\nTables/figures/hypotheses.json written to {out}")


if __name__ == "__main__":
    main()
