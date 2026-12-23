# Schedule-Calibrated Euler Sampling for Flow Matching vs DDPM (Part 2 artefact)

Author: Usman

Deep Learning and Generative AI (CMP030L043), Part 2 artefact. A controlled re-examination of Gupta & Taiwade (2025),
arXiv:2511.19379 (flow matching vs diffusion), and a test of **velocity-variation-adaptive time schedules** for a fixed-NFE Euler
sampler, evaluated on **frozen** flow-matching and DDPM-trained U-Nets (MNIST, 32x32). Trained models and all experiment results are included.

## Repository layout

```
fmsched/        library: U-Net, FM/DDPM paths, schedules, Euler sampler, checkpoints, metrics, statistics
scripts/        train, export, calibrate, evaluate, straightness, benchmark, analyse, run_all
configs/        default.yaml (all hyper-parameters, fixed before evaluation), smoke.yaml (tiny CPU check)
tests/          unit tests, including the exact-resume test
app.py          desktop tester (generate digits, compare schedules)
models/         frozen EMA weights: fm_v1, ddpm_v1
runs/           training logs, DDPM sample grids, frozen digit classifier used by the FD metric
results/        one JSON per evaluated condition (139 per model) plus straightness and benchmark files
report_assets/  tables, figures, hypotheses.json, test images
logs/           Kaggle evaluation logs
*.ipynb         the notebooks that produced the results (Colab / Kaggle)
```

## What this project tests (Part 1 -> code)

| Part 1 element | Where |
|---|---|
| Shared time-conditioned U-Net, ~4.5M params (paper Table I) | `fmsched/unet.py` |
| Common sampler: both models as ODE `dx/ds = alpha' x_hat + sigma' eps_hat` (Eq. 5), forward Euler, NFE = steps | `fmsched/paths.py`, `fmsched/sampler.py` |
| Variation rule `a_i` (Eq. 6, **with a small positive offset**), density/CDF inversion with `p`, `lambda` (Eq. 7) | `fmsched/schedules.py` |
| Adapted GITS (1-step Euler cost table, comp. coeff 1.15, dynamic programming) | `fmsched/schedules.py` |
| Calibration `M in {8,32,128}` x 5 repeats, `K=1000` | `scripts/calibrate.py` |
| NFE 10/20/40, paired evaluation noise, 10,000 images/condition | `scripts/evaluate.py` |
| Primary metric: Frechet distance on a frozen digit-classifier; precision/recall; optional Inception FD | `fmsched/metrics.py`, `scripts/train_classifier.py` |
| Latency (warm-up + sync + repeats), peak memory, calibration cost timed separately; **no energy claim** | `scripts/benchmark.py` |
| Straightness `C` vs Euler error (the critique that `C=1` does not imply low Euler error) | `scripts/straightness.py` |
| H1 (beats uniform, more for DDPM), H2 (TOST equivalence to GITS, **pre-set margin**), H3 (lower variance at M=8) | `fmsched/stats.py`, `scripts/analyse.py` |

All training hyper-parameters, the DDPM noise schedule and the equivalence margin are fixed in `configs/default.yaml`
*before* benchmarking; the Eq. 6 offset is `calibration.offset_rel`; results are reported as numeric FD with the spread over repeats.

## Design for "change mid-training without retraining" (checkpoints)

* **Train once, save everything.** `runs/<run>/ckpt/step_*.pt` hold weights, EMA, optimizer state, step, RNG state and config
  (atomic writes, last 3 + every 10k steps kept). `metrics.csv`, sample grids and `config_history.json` are written per run.
* **Resume exactly.** `--resume` continues bit-for-bit (tested in `tests/test_core.py`). Ctrl+C / SIGTERM (e.g. Vast.ai pre-emption) saves a checkpoint first.
* **Change settings on the fly**: lr, max_steps, batch size, EMA ... are applied at resume and logged:
  `python scripts/train.py --run fm_v1 --resume --set train.lr=1e-4 --set train.max_steps=60000`
  (architecture/noise schedule are locked; fork a new version instead).
* **Versioning, never overwrite.** `--init-from runs/fm_v1/ckpt/step_0020000.pt --run fm_v2` forks; `export_model.py` freezes
  `models/<name>/` and refuses to overwrite it.
* **Everything after training is cached.** Calibration per `(M, rep)`, evaluation per condition (hash-checked). Changing `p`, `lambda`,
  offset, NFE list, or adding a schedule re-uses calibration and finished results; only affected conditions are recomputed.
* Experiment workflow (as in the guidance): develop -> smoke test small -> evaluate -> full training only when justified -> export version.

## Run it

```bash
pip install -r requirements.txt           # inside a virtual environment
python tests/test_core.py                  # unit tests incl. exact-resume test (~1 min, CPU)
python scripts/run_all.py --config configs/smoke.yaml     # tiny end-to-end check on CPU (minutes, NOT results)
python scripts/run_all.py                  # FULL experiment: needs a GPU (see below)
```

MNIST downloads automatically through torchvision into `data/`. Stage by stage (same as `run_all.py`):

```bash
python scripts/train_classifier.py
python scripts/train.py --model fm   --run fm_v1        # add --resume to continue
python scripts/train.py --model ddpm --run ddpm_v1
python scripts/export_model.py --run fm_v1   --name fm_v1
python scripts/export_model.py --run ddpm_v1 --name ddpm_v1
python scripts/calibrate.py --model fm_v1      # and ddpm_v1
python scripts/evaluate.py  --model fm_v1      # and ddpm_v1
python scripts/straightness.py --model fm_v1   # and ddpm_v1
python scripts/benchmark.py --model fm_v1      # and ddpm_v1
python scripts/analyse.py --fm fm_v1 --ddpm ddpm_v1     # tables, figures, hypotheses.json -> report_assets/
```

**Compute.** Smoke test: laptop CPU. Full run: one GPU (T4 is enough). Rough budget: 2 x 40k training steps ~1-1.5 h,
calibration + evaluation ~2-3 h. On Colab/Vast set persistent paths so checkpoints survive disconnects, e.g.
`--set paths.runs=/content/drive/MyDrive/fms/runs --set paths.models=... ` (see `colab_run.ipynb`).
Runs resume where they stopped when you re-run the same command.

## Outputs

`report_assets/`: `table_uniform_baseline.md/csv`, `table_schedules.md/csv`, `hypotheses.json`, `fig_fd_vs_nfe.png`,
`fig_stability.png`, `fig_schedules.png`, `fig_samples.png`, `fig_diagnostics.png`. Raw per-condition results: `results/<model>/*.json`.

## Try it: desktop dashboard

```bash
pip install -r requirements.txt     # CPU PyTorch is enough
python app.py
```

A window opens with two tabs:

* **Generate**: pick FM or DDPM, a schedule (Uniform, Variation p=0.5, Variation p=1, GITS), the number of steps
  (10/20/40) and the calibration size M, then press **Generate**. Digits are generated on your computer with the trained
  models in `models/`, using the exact time grids from the experiment (`results/`), so no GPU or calibration data is needed.
  The frozen classifier labels each digit, and the experiment's FD for that setting is shown. **Compare 4 schedules**
  runs all schedules on the same noise, side by side.
* **Results**: the figures and tables from the full run (`report_assets/`).

## Results (full run, Kaggle Tesla T4)

All figures and tables are also shown, already run, in [`results.ipynb`](results.ipynb).

Everything below is produced by the code in this repository; the files are included.

| Folder | Contents |
|---|---|
| `report_assets/` | figures (`fig_*.png`), tables (`table_*.md/csv`), `hypotheses.json` (all H1-H3 tests) |
| `results/fm_v1/`, `results/ddpm_v1/` | one JSON per evaluated condition (139 per model), `straightness*.json`, `benchmark.json` |
| `models/fm_v1/`, `models/ddpm_v1/` | frozen EMA weights used for every evaluation (`ema.pt`, ~18 MB each) + metadata |
| `runs/` | training logs (`metrics.csv`), DDPM sample grids, frozen digit classifier for the FD metric |
| `logs/` | Kaggle evaluation and run logs |
| `kaggle_run.ipynb`, `kaggle_ddpm.ipynb` | the two notebooks that produced the results (run 1: classifier + FM, run 2: DDPM + analysis) |

Excluded (re-created by the scripts): MNIST data, intermediate training checkpoints, calibration trajectories, sample arrays.

**Uniform-schedule baseline** (FD on frozen classifier features, 10,000 images; lower is better)

| Model | NFE 10 | NFE 20 | NFE 40 | NFE 200 (reference) |
|---|---|---|---|---|
| FM | 42.75 | 16.88 | 9.65 | 6.38 |
| DDPM | 60.24 | 23.04 | 13.34 | 8.82 |

**Schedules at M = 128** (mean FD over 5 calibration repeats)

| Model | NFE | Uniform | Variation p=0.5 | Variation p=1 | GITS |
|---|---|---|---|---|---|
| FM | 10 | 42.75 | 45.54 | 101.76 | **32.76** |
| FM | 20 | 16.88 | 18.24 | 30.01 | **16.12** |
| FM | 40 | **9.65** | 10.21 | 13.85 | 11.20 |
| DDPM | 10 | 60.24 | 73.11 | 119.25 | **57.71** |
| DDPM | 20 | **23.04** | 27.23 | 43.01 | 30.94 |
| DDPM | 40 | **13.34** | 14.74 | 19.25 | 31.04 |

**Hypotheses** (details in `report_assets/hypotheses.json`)

* **H1, variation schedule beats uniform: not supported.** It is worse than uniform in every condition, for both models (paired t-test, Bonferroni).
* **H2, variation schedule equivalent to GITS: not supported.** It is worse than GITS at NFE 10 and better than GITS for DDPM at NFE 20-40, never inside the pre-set 5 % margin (TOST).
* **H3, more stable than GITS at M = 8: partly supported.** p = 0.5 has lower spread at NFE 20 and 40 for both models; p = 1 only for DDPM at NFE 40 (F-test).
* **Straightness:** FM paths are nearly straight (C = 1.015), DDPM paths curved (C = 1.113) with about 1.6x the Euler error; doubling the reference resolution K (1000 -> 2000) changes neither.
* **Cost:** a schedule only moves the step positions, so sampling time depends on NFE alone: about 4.6-4.9 ms per step per image at batch 1 on a T4 (`benchmark.json`); calibration is a one-off cost.

**Inception-feature FD** (secondary check; calibrated schedules at M = 128, repeat 0 only, no significance test; lower is better)

| Model | NFE | Uniform | Variation p=0.5 | Variation p=1 | GITS |
|---|---|---|---|---|---|
| FM | 10 | 4.85 | 4.93 | 8.92 | **4.24** |
| FM | 20 | 3.14 | 3.19 | 3.92 | **3.09** |
| FM | 40 | **2.74** | 2.80 | 2.98 | 2.95 |
| DDPM | 10 | 68.63 | 73.68 | 83.34 | **65.92** |
| DDPM | 20 | 36.10 | 33.95 | **31.97** | 43.18 |
| DDPM | 40 | 25.65 | 20.17 | **18.17** | 41.32 |

On Inception features the DDPM ranking at 20 and 40 steps differs from the classifier FD, so conclusions about schedules depend on the feature space.

Compute used: 40k training steps took about 2.7 h (FM) and 2.4 h (DDPM) on a Tesla T4; generation for the full evaluation took about 14 GPU-hours in total
(about 20 GPU-hours including training). Energy was not measured.

## Reproducibility notes

* All random seeds, hyper-parameters and the evaluation protocol are in `configs/default.yaml`; evaluation noise is shared across schedules (paired).
* The frozen models in `models/` are the exact weights behind every number in `results/`; `python app.py` regenerates images from them on a CPU.
* Unit tests: `python tests/test_core.py` (8 tests, including bit-exact resume).

## Honest scope (as in Part 1)

One checkpoint per model; conclusions are conditional on those checkpoints. Calibration repeats are not independent training runs
(paired differences are reported). MNIST only; no claim about photographic data or deployment hardware; energy is not measured.
If the variation schedule does not beat uniform, the report states that hypothesis was not supported.
