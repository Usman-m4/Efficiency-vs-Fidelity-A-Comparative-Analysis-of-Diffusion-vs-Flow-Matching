"""Small desktop dashboard to try the trained models.  Run:  python app.py

Tab "Generate": pick model (FM / DDPM), schedule, number of steps (NFE) and calibration size M, then
generate digits on this computer (CPU is fine). The schedules are the exact time grids used in the
experiment (read from results/), so no calibration data or GPU is needed. Each image is labelled by the
frozen digit classifier, and the experiment's FD for that condition is shown next to it.
"Compare 4 schedules" runs all schedules on the SAME noise, side by side.

Tab "Results": the figures and tables produced by the full Kaggle run (report_assets/).
"""
from __future__ import annotations

import json
import os
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

import matplotlib

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg  # noqa: E402

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
if os.name == "nt":  # sharp text and correct sizes on scaled Windows displays
    try:
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)
    except Exception:
        pass

from fmsched.ckpt import load_frozen  # noqa: E402
from fmsched.data import to_u8  # noqa: E402
from fmsched.metrics import DigitClassifier  # noqa: E402
from fmsched.sampler import euler_sample  # noqa: E402
from fmsched.schedules import uniform_schedule  # noqa: E402
from fmsched.utils import load_config, pick_device, torch_load  # noqa: E402

CFG = load_config(ROOT / "configs" / "default.yaml")
MODELS = {"FM": "fm_v1", "DDPM": "ddpm_v1"}
SCHEDS = {"Uniform": "uniform", "Variation p=0.5": "var_p0.5", "Variation p=1": "var_p1.0", "GITS": "gits"}
NFES, MS, REPS = ["10", "20", "40"], ["8", "32", "128"], ["0", "1", "2", "3", "4"]
RESULTS = ROOT / CFG["paths"]["results"]
DEVICE = pick_device("auto")
_cache: dict = {}


# ----------------------------------------------------------------------------- model side
def get_model(name):
    if name not in _cache:
        _cache[name] = load_frozen(ROOT / CFG["paths"]["models"], name, DEVICE)
    return _cache[name]


def get_classifier():
    if "clf" not in _cache:
        clf = DigitClassifier(CFG["classifier"]["feat_dim"]).to(DEVICE)
        clf.load_state_dict(torch_load(ROOT / CFG["paths"]["runs"] / "classifier" / "classifier.pt", DEVICE)["model"])
        _cache["clf"] = clf.eval().requires_grad_(False)
    return _cache["clf"]


def condition(model, sched, N, M, rep):
    """Time grid used in the experiment + its FD (this repeat, and mean over repeats)."""
    if sched == "uniform":
        f = RESULTS / model / f"uniform_N{N}.json"
        d = json.load(open(f)) if f.exists() else {}
        return uniform_schedule(N), d.get("fd"), None
    files = [RESULTS / model / f"{sched}_N{N}_M{M}_r{r}.json" for r in range(5)]
    rows = [json.load(open(f)) for f in files if f.exists()]
    this = json.load(open(files[rep]))
    return np.array(this["grid"]), this.get("fd"), (float(np.mean([r["fd"] for r in rows])) if rows else None)


@torch.no_grad()
def generate(model, grid, n, seed):
    net, path, _ = get_model(model)
    g = torch.Generator().manual_seed(seed)
    x0 = torch.randn(n, 1, 32, 32, generator=g).to(DEVICE)
    t0 = time.perf_counter()
    x = euler_sample(path, net, x0, grid)
    dt = time.perf_counter() - t0
    p = torch.softmax(get_classifier()(x.clamp(-1, 1)), 1)
    conf, lab = p.max(1)
    return to_u8(x)[:, 0].cpu().numpy(), lab.cpu().numpy(), conf.cpu().numpy(), dt


def tile(imgs):
    k = int(np.ceil(np.sqrt(len(imgs))))
    pad = np.zeros((k * k - len(imgs), 32, 32), np.uint8)
    a = np.concatenate([imgs, pad])
    return np.vstack([np.hstack(a[r * k:(r + 1) * k]) for r in range(k)]), k


# ----------------------------------------------------------------------------- UI
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Flow Matching vs DDPM - schedule tester")
        w, h = min(1200, self.winfo_screenwidth() - 60), min(780, self.winfo_screenheight() - 100)
        self.geometry(f"{w}x{h}")
        self.minsize(900, 600)
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self._build_generate(nb)
        self._build_results(nb)

    # -------- Generate tab
    def _build_generate(self, nb):
        tab = ttk.Frame(nb)
        nb.add(tab, text="Generate")
        side = ttk.Frame(tab, padding=10)
        side.pack(side="left", fill="y")
        self.v = {k: tk.StringVar(value=d) for k, d in
                  [("model", "FM"), ("sched", "GITS"), ("N", "10"), ("M", "128"), ("rep", "0"), ("n", "16"), ("seed", "0")]}

        def row(label, key, values=None):
            ttk.Label(side, text=label).pack(anchor="w", pady=(8, 0))
            if values is None:
                w = ttk.Spinbox(side, from_=0, to=99999, textvariable=self.v[key], width=18)
            else:
                w = ttk.Combobox(side, values=values, textvariable=self.v[key], state="readonly", width=18)
            w.pack(anchor="w")
            return w

        row("Model", "model", list(MODELS))
        row("Schedule", "sched", list(SCHEDS)).bind("<<ComboboxSelected>>", lambda e: self._toggle())
        row("Steps (NFE)", "N", NFES)
        self.w_M = row("Calibration size M", "M", MS)
        self.w_rep = row("Calibration repeat", "rep", REPS)
        row("Number of images", "n", ["16", "36", "64"])
        row("Noise seed", "seed")
        self.btn1 = ttk.Button(side, text="Generate", command=lambda: self._run(self._one))
        self.btn1.pack(fill="x", pady=(16, 4))
        self.btn2 = ttk.Button(side, text="Compare 4 schedules", command=lambda: self._run(self._compare))
        self.btn2.pack(fill="x")
        self.info = tk.Text(side, width=34, height=14, wrap="word", relief="flat", bg=self.cget("bg"))
        self.info.pack(pady=12)
        ttk.Label(side, text=f"Device: {DEVICE}", foreground="gray").pack(anchor="w")

        self.fig = plt.Figure(figsize=(6, 5), dpi=100)
        self.canvas = FigureCanvasTkAgg(self.fig, master=tab)
        self.canvas.get_tk_widget().pack(side="left", fill="both", expand=True)
        self._say("Choose settings and press Generate.\n\nFirst run loads the model (a few seconds).")
        self._toggle()

    def _toggle(self):
        st = "disabled" if SCHEDS[self.v["sched"].get()] == "uniform" else "readonly"
        self.w_M.configure(state=st)
        self.w_rep.configure(state=st)

    def _say(self, text):
        self.info.configure(state="normal")
        self.info.delete("1.0", "end")
        self.info.insert("end", text)
        self.info.configure(state="disabled")

    def _run(self, fn):
        self.btn1.configure(state="disabled")
        self.btn2.configure(state="disabled")
        n_img = 4 * 16 if fn == self._compare else int(self.v["n"].get())
        est = n_img * int(self.v["N"].get()) * (0.004 if DEVICE.type == "cuda" else 0.035)
        self._say(f"Working... (about {max(2, round(est))} s on {DEVICE})")

        def job():
            try:
                res = fn()
            except Exception as e:  # show the error in the window instead of crashing
                res = lambda: self._say(f"Error:\n{e}")  # noqa: E731
            self.after(0, lambda: (res(), self.btn1.configure(state="normal"), self.btn2.configure(state="normal")))

        threading.Thread(target=job, daemon=True).start()

    def _params(self):
        v = {k: x.get() for k, x in self.v.items()}
        return MODELS[v["model"]], v["model"], SCHEDS[v["sched"]], v["sched"], int(v["N"]), int(v["M"]), int(v["rep"]), int(v["n"]), int(v["seed"])

    def _one(self):
        model, mlabel, sched, slabel, N, M, rep, n, seed = self._params()
        grid, fd, fd_mean = condition(model, sched, N, M, rep)
        imgs, lab, conf, dt = generate(model, grid, n, seed)

        def draw():
            self.fig.clf()
            gs = self.fig.add_gridspec(2, 1, height_ratios=[5, 1])
            ax = self.fig.add_subplot(gs[0])
            big, k = tile(imgs)
            ax.imshow(big, cmap="gray")
            ax.axis("off")
            for i, (l, c) in enumerate(zip(lab, conf)):
                ax.text((i % k) * 32 + 2, (i // k) * 32 + 8, f"{l}", color="lime" if c > 0.9 else "orange", fontsize=8)
            ax.set_title(f"{mlabel} | {slabel} | NFE={N}" + ("" if sched == "uniform" else f" | M={M}, repeat {rep}"))
            ax2 = self.fig.add_subplot(gs[1])
            ax2.plot(grid, np.zeros_like(grid), "|", ms=18, mew=2)
            ax2.set_xlim(-0.02, 1.02)
            ax2.set_yticks([])
            ax2.set_xlabel("step positions s_k   (0 = noise, 1 = image)")
            self.fig.tight_layout()
            self.canvas.draw()
            txt = (f"Model: {mlabel}\nSchedule: {slabel}\nSteps (NFE): {N}\n\n"
                   f"Generated {n} images in {dt:.2f} s on {DEVICE}\n"
                   f"Classifier: mean confidence {conf.mean():.2f}\n(green = confident, orange = unsure)\n\n")
            if fd is not None:
                txt += f"Experiment FD (10,000 images):\n  this condition: {fd:.2f}\n"
            if fd_mean is not None:
                txt += f"  mean over 5 repeats: {fd_mean:.2f}\n"
            txt += "\nLower FD = closer to real digits."
            self._say(txt)
        return draw

    def _compare(self):
        model, mlabel, _, _, N, M, rep, _, seed = self._params()
        out = []
        for slabel, sched in SCHEDS.items():
            grid, fd, fd_mean = condition(model, sched, N, M, rep)
            imgs, lab, conf, dt = generate(model, grid, 16, seed)
            out.append((slabel, imgs, conf, fd_mean if fd_mean is not None else fd, dt))

        def draw():
            self.fig.clf()
            for j, (slabel, imgs, conf, fd, dt) in enumerate(out):
                ax = self.fig.add_subplot(2, 2, j + 1)
                ax.imshow(tile(imgs)[0], cmap="gray")
                ax.axis("off")
                ax.set_title(f"{slabel}\nexperiment FD {fd:.1f} | conf {conf.mean():.2f}", fontsize=9)
            self.fig.suptitle(f"{mlabel}, NFE={N}, M={M} - same noise (seed {seed}) for all schedules")
            self.fig.tight_layout()
            self.canvas.draw()
            best = min(out, key=lambda r: r[3])
            self._say(f"Compared 4 schedules for {mlabel} at NFE={N}.\n\nLowest experiment FD: {best[0]} ({best[3]:.2f}).\n\n"
                      "Images use the same starting noise, so differences come only from the schedule.")
        return draw

    # -------- Results tab
    def _build_results(self, nb):
        tab = ttk.Frame(nb)
        nb.add(tab, text="Results")
        rep_dir = ROOT / CFG["paths"]["report"]
        figs = sorted(p.name for p in rep_dir.glob("*.png"))
        top = ttk.Frame(tab, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="Figure:").pack(side="left")
        self.fv = tk.StringVar(value=figs[0] if figs else "")
        cb = ttk.Combobox(top, values=figs, textvariable=self.fv, state="readonly", width=30)
        cb.pack(side="left", padx=6)
        body = ttk.Panedwindow(tab, orient="horizontal")
        body.pack(fill="both", expand=True)
        rfig = plt.Figure(figsize=(6, 5), dpi=100)
        rcanvas = FigureCanvasTkAgg(rfig, master=body)
        body.add(rcanvas.get_tk_widget(), weight=3)
        tf = ttk.Frame(body)
        txt = tk.Text(tf, wrap="none", font=("Consolas", 9), width=55)
        ys, xs = ttk.Scrollbar(tf, command=txt.yview), ttk.Scrollbar(tf, orient="horizontal", command=txt.xview)
        txt.configure(yscrollcommand=ys.set, xscrollcommand=xs.set)
        ys.pack(side="right", fill="y")
        xs.pack(side="bottom", fill="x")
        txt.pack(fill="both", expand=True)
        body.add(tf, weight=2)
        for name in ("table_uniform_baseline.md", "table_schedules.md"):
            f = rep_dir / name
            if f.exists():
                txt.insert("end", f"{name}\n{f.read_text(encoding='utf-8')}\n\n")
        txt.configure(state="disabled")

        def show(_=None):
            rfig.clf()
            if self.fv.get():
                ax = rfig.add_subplot(111)
                ax.imshow(plt.imread(rep_dir / self.fv.get()))
                ax.axis("off")
            rfig.tight_layout()
            rcanvas.draw()
        cb.bind("<<ComboboxSelected>>", show)
        show()


if __name__ == "__main__":
    App().mainloop()
