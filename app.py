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


def tile(imgs, gap=3, label=0):
    """Square sheet of digits on a white background; `label` leaves room under each digit."""
    k = int(np.ceil(np.sqrt(len(imgs))))
    ch, cw = 32 + label + gap, 32 + gap
    sheet = np.full((k * ch - gap, k * cw - gap), 255, np.uint8)
    for i, im in enumerate(imgs):
        r, c = divmod(i, k)
        sheet[r * ch:r * ch + 32, c * cw:c * cw + 32] = im
    return sheet, k


# ----------------------------------------------------------------------------- look
BG, CARD, INK, MUTED, LINE = "#f1f5f9", "#ffffff", "#0f172a", "#64748b", "#e2e8f0"
ACCENT, ACCENT_DARK, GOOD, WARN = "#2563eb", "#1d4ed8", "#15803d", "#c2410c"
FONT = "Segoe UI"


def apply_style(root):
    root.configure(bg=BG)
    root.option_add("*TCombobox*Listbox.font", (FONT, 10))
    st = ttk.Style(root)
    st.theme_use("clam")
    st.configure(".", font=(FONT, 10), background=BG, foreground=INK)
    st.configure("Card.TFrame", background=CARD)
    st.configure("Card.TLabel", background=CARD)
    st.configure("Section.TLabel", background=CARD, foreground=MUTED, font=(FONT, 9, "bold"))
    st.configure("StatName.TLabel", background=CARD, foreground=MUTED, font=(FONT, 9))
    st.configure("StatValue.TLabel", background=CARD, foreground=INK, font=(FONT, 18, "bold"))
    st.configure("TNotebook", borderwidth=0, tabmargins=(12, 8, 0, 0))
    st.configure("TNotebook.Tab", padding=(18, 7), background=LINE, foreground=MUTED, borderwidth=0)
    st.map("TNotebook.Tab", background=[("selected", CARD)], foreground=[("selected", ACCENT)])
    for w in ("TCombobox", "TSpinbox"):
        st.configure(w, fieldbackground=CARD, background=CARD, bordercolor=LINE, lightcolor=LINE,
                     darkcolor=LINE, arrowcolor=INK, padding=4)
        st.map(w, fieldbackground=[("disabled", BG), ("readonly", CARD)], foreground=[("disabled", MUTED)],
               selectbackground=[("readonly", CARD)], selectforeground=[("readonly", INK)])
    st.configure("Primary.TButton", background=ACCENT, foreground="white", font=(FONT, 11, "bold"),
                 padding=8, borderwidth=0)
    st.map("Primary.TButton", background=[("disabled", "#93c5fd"), ("active", ACCENT_DARK)])
    st.configure("Secondary.TButton", background=BG, foreground=INK, padding=7, bordercolor=LINE,
                 lightcolor=BG, darkcolor=BG)
    st.map("Secondary.TButton", background=[("active", LINE)], foreground=[("disabled", MUTED)])
    st.configure("Treeview", background=CARD, fieldbackground=CARD, rowheight=26, borderwidth=0)
    st.configure("Treeview.Heading", font=(FONT, 9, "bold"), background=BG, relief="flat", padding=5)
    st.configure("TProgressbar", background=ACCENT, troughcolor=LINE, borderwidth=0, thickness=4)
    plt.rcParams.update({"font.family": FONT, "text.color": INK, "axes.labelcolor": MUTED,
                         "xtick.color": MUTED, "axes.edgecolor": LINE})


def read_md_table(path):
    rows = [[c.strip() for c in ln.strip().strip("|").split("|")]
            for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip().startswith("|")]
    return rows[0], [r for r in rows[1:] if not set("".join(r)) <= set("-: ")]


# ----------------------------------------------------------------------------- UI
class App(tk.Tk):
    def __init__(self):
        super().__init__()
        self.title("Flow Matching vs DDPM - schedule tester")
        w, h = min(1200, self.winfo_screenwidth() - 60), min(780, self.winfo_screenheight() - 100)
        self.geometry(f"{w}x{h}")
        self.minsize(900, 600)
        apply_style(self)
        head = tk.Frame(self, bg=INK, padx=18, pady=10)
        head.pack(fill="x")
        tk.Label(head, text="Flow Matching vs DDPM", bg=INK, fg="white", font=(FONT, 16, "bold")).pack(side="left")
        tk.Label(head, text="  Euler schedule tester on MNIST", bg=INK, fg="#94a3b8",
                 font=(FONT, 11)).pack(side="left", pady=(4, 0))
        tk.Label(head, text=f"Device: {DEVICE}", bg=INK, fg="#94a3b8", font=(FONT, 9)).pack(side="right")
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True)
        self._build_generate(nb)
        self._build_results(nb)

    # -------- Generate tab
    def _build_generate(self, nb):
        tab = ttk.Frame(nb, padding=12)
        nb.add(tab, text="Generate")
        side = ttk.Frame(tab, style="Card.TFrame", padding=16)
        side.pack(side="left", fill="y")
        self.v = {k: tk.StringVar(value=d) for k, d in
                  [("model", "FM"), ("sched", "GITS"), ("N", "10"), ("M", "128"), ("rep", "0"), ("n", "16"), ("seed", "0")]}
        side.columnconfigure((0, 1), weight=1, uniform="col")

        def section(text, r):
            ttk.Label(side, text=text, style="Section.TLabel").grid(row=r, column=0, columnspan=2, sticky="w", pady=(6, 4))

        def field(label, key, r, c, values=None, span=1):
            box = ttk.Frame(side, style="Card.TFrame")
            box.grid(row=r, column=c, columnspan=span, sticky="ew", padx=(0 if c == 0 else 6, 0), pady=(0, 7))
            ttk.Label(box, text=label, style="Card.TLabel").pack(anchor="w")
            if values is None:
                w = ttk.Spinbox(box, from_=0, to=99999, textvariable=self.v[key], width=9)
            else:
                w = ttk.Combobox(box, values=values, textvariable=self.v[key], state="readonly", width=9)
            w.pack(fill="x")
            return w

        section("WHAT TO RUN", 0)
        field("Model", "model", 1, 0, list(MODELS))
        field("Steps (NFE)", "N", 1, 1, NFES)
        field("Schedule", "sched", 2, 0, list(SCHEDS), span=2).bind("<<ComboboxSelected>>", lambda e: self._toggle())
        section("CALIBRATION", 3)
        self.w_M = field("Size M", "M", 4, 0, MS)
        self.w_rep = field("Repeat", "rep", 4, 1, REPS)
        section("OUTPUT", 5)
        field("Images", "n", 6, 0, ["16", "36", "64"])
        field("Noise seed", "seed", 6, 1)
        self.btn1 = ttk.Button(side, text="Generate digits", style="Primary.TButton",
                               command=lambda: self._run(self._one))
        self.btn1.grid(row=7, column=0, columnspan=2, sticky="ew", pady=(10, 6))
        self.btn2 = ttk.Button(side, text="Compare 4 schedules", style="Secondary.TButton",
                               command=lambda: self._run(self._compare))
        self.btn2.grid(row=8, column=0, columnspan=2, sticky="ew")

        main = ttk.Frame(tab)
        main.pack(side="left", fill="both", expand=True, padx=(12, 0))
        cards = ttk.Frame(main)
        cards.pack(fill="x")
        self.stats = []
        for i, name in enumerate(("Experiment FD (lower is better)", "Classifier confidence", "Generation time")):
            c = ttk.Frame(cards, style="Card.TFrame", padding=(14, 8))
            c.grid(row=0, column=i, sticky="ew", padx=(0 if i == 0 else 10, 0))
            cards.columnconfigure(i, weight=1, uniform="stat")
            title = ttk.Label(c, text=name, style="StatName.TLabel")
            title.pack(anchor="w")
            val = ttk.Label(c, text="\u2013", style="StatValue.TLabel")
            val.pack(anchor="w")
            self.stats.append(val)
        self.status = ttk.Label(main, foreground=MUTED)
        self.status.pack(fill="x", pady=(8, 4))
        self.status.bind("<Configure>", lambda e: self.status.configure(wraplength=e.width))
        self.bar = ttk.Progressbar(main, mode="indeterminate")

        self.fig = plt.Figure(figsize=(6, 5), dpi=100, facecolor=CARD)
        self.canvas = FigureCanvasTkAgg(self.fig, master=main)
        self.canvas.get_tk_widget().configure(highlightthickness=0, bg=CARD)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.fig.text(0.5, 0.5, "Choose settings, then press Generate digits", ha="center", color=MUTED, fontsize=12)
        self._say("Ready. The first run also loads the model (a few seconds).")
        self._toggle()

    def _stats(self, fd="\u2013", conf="\u2013", secs="\u2013"):
        for label, value in zip(self.stats, (fd, conf, secs)):
            label.configure(text=value)

    def _toggle(self):
        st = "disabled" if SCHEDS[self.v["sched"].get()] == "uniform" else "readonly"
        self.w_M.configure(state=st)
        self.w_rep.configure(state=st)

    def _say(self, text):
        self.status.configure(text=text)

    def _run(self, fn):
        self.btn1.configure(state="disabled")
        self.btn2.configure(state="disabled")
        n_img = 4 * 16 if fn == self._compare else int(self.v["n"].get())
        est = n_img * int(self.v["N"].get()) * (0.004 if DEVICE.type == "cuda" else 0.035)
        self._say(f"Working... (about {max(2, round(est))} s on {DEVICE})")
        self.bar.pack(fill="x", pady=(0, 6), after=self.status)
        self.bar.start(12)

        def job():
            try:
                res = fn()
            except Exception as e:  # show the error in the window instead of crashing
                res = lambda: self._say(f"Error:\n{e}")  # noqa: E731
            self.after(0, lambda: (self.bar.stop(), self.bar.pack_forget(), res(), self.btn1.configure(state="normal"),
                                   self.btn2.configure(state="normal")))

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
            gs = self.fig.add_gridspec(2, 1, height_ratios=[9, 1], left=0.04, right=0.96, top=0.93,
                                       bottom=0.1, hspace=0.12)
            ax = self.fig.add_subplot(gs[0])
            lh, gap = 11, 12
            sheet, k = tile(imgs, gap=gap, label=lh)
            ax.imshow(sheet, cmap="gray", vmin=0, vmax=255)
            ax.axis("off")
            for i, (l, c) in enumerate(zip(lab, conf)):
                r, col = divmod(i, k)
                ax.text(col * (32 + gap) + 16, r * (32 + lh + gap) + 32 + lh / 2, f"{l}  \u00b7  {c:.0%}",
                        ha="center", va="center", color=GOOD if c > 0.9 else WARN,
                        fontsize={4: 9, 6: 8}.get(k, 6))
            ax.set_title(f"{mlabel}  \u00b7  {slabel}  \u00b7  {N} steps"
                         + ("" if sched == "uniform" else f"  \u00b7  M={M}, repeat {rep}"), fontsize=11)
            ax2 = self.fig.add_subplot(gs[1])
            ax2.plot([0, 1], [0, 0], color=LINE, lw=2, zorder=1)
            ax2.scatter(grid, np.zeros_like(grid), s=36, color=ACCENT, zorder=2)
            ax2.set_xlim(-0.02, 1.02)
            ax2.set_yticks([])
            for side_ in ("left", "right", "top", "bottom"):
                ax2.spines[side_].set_visible(False)
            ax2.tick_params(length=0, labelsize=8)
            ax2.set_xlabel("where the steps are placed   (0 = noise, 1 = image)", fontsize=8)
            self.canvas.draw()
            shown = fd_mean if fd_mean is not None else fd
            self._stats("\u2013" if shown is None else f"{shown:.2f}", f"{conf.mean():.0%}", f"{dt:.1f} s")
            note = f"Generated {n} images on {DEVICE}. Green = classifier is sure, orange = unsure."
            if fd_mean is not None and fd is not None:
                note += f" FD is the mean of 5 repeats (this repeat: {fd:.2f})."
            self._say(note)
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
            best = min(out, key=lambda r: r[3])
            for j, (slabel, imgs, conf, fd, dt) in enumerate(out):
                ax = self.fig.add_subplot(2, 2, j + 1)
                ax.imshow(tile(imgs, gap=2)[0], cmap="gray", vmin=0, vmax=255)
                ax.axis("off")
                win = slabel == best[0]
                ax.set_title(f"{slabel}{'  (best)' if win else ''}\nFD {fd:.1f}  \u00b7  confidence {conf.mean():.0%}",
                             fontsize=9, color=GOOD if win else INK, fontweight="bold" if win else "normal")
            self.fig.subplots_adjust(left=0.02, right=0.98, top=0.9, bottom=0.02, wspace=0.08, hspace=0.3)
            self.canvas.draw()
            self._stats(f"{best[3]:.2f}", f"{best[2].mean():.0%}", f"{sum(r[4] for r in out):.1f} s")
            self._say(f"{mlabel}, {N} steps, same noise for all four. Best experiment FD: {best[0]}. "
                      "Cards show the best schedule; time is the total.")
        return draw

    # -------- Results tab
    def _build_results(self, nb):
        tab = ttk.Frame(nb, padding=12)
        nb.add(tab, text="Results")
        rep_dir = ROOT / CFG["paths"]["report"]
        views = ttk.Notebook(tab)
        views.pack(fill="both", expand=True)

        fig_tab = ttk.Frame(views, style="Card.TFrame", padding=10)
        views.add(fig_tab, text="Figures")
        figs = sorted(p.name for p in rep_dir.glob("*.png"))
        self.fv = tk.StringVar(value=figs[0] if figs else "")
        cb = ttk.Combobox(fig_tab, values=figs, textvariable=self.fv, state="readonly", width=34)
        cb.pack(anchor="w", pady=(0, 8))
        rfig = plt.Figure(figsize=(6, 5), dpi=100, facecolor=CARD)
        rcanvas = FigureCanvasTkAgg(rfig, master=fig_tab)
        rcanvas.get_tk_widget().configure(highlightthickness=0, bg=CARD)
        rcanvas.get_tk_widget().pack(fill="both", expand=True)

        for name, title in (("table_uniform_baseline.md", "Uniform baseline"), ("table_schedules.md", "Schedules")):
            f = rep_dir / name
            if not f.exists():
                continue
            frame = ttk.Frame(views, style="Card.TFrame", padding=10)
            views.add(frame, text=title)
            head, rows = read_md_table(f)
            tree = ttk.Treeview(frame, columns=head, show="headings")
            for c in head:
                tree.heading(c, text=c)
                tree.column(c, anchor="center", width=190 if c.startswith("rel.") else 100)
            for i, r in enumerate(rows):
                tree.insert("", "end", values=[x.replace("**", "") for x in r], tags=("odd",) if i % 2 else ())
            tree.tag_configure("odd", background=BG)
            tree.pack(fill="both", expand=True)

        def show(_=None):
            rfig.clf()
            if self.fv.get():
                ax = rfig.add_axes([0, 0, 1, 1])
                ax.imshow(plt.imread(rep_dir / self.fv.get()))
                ax.axis("off")
            rcanvas.draw()
        cb.bind("<<ComboboxSelected>>", show)
        show()


if __name__ == "__main__":
    App().mainloop()
