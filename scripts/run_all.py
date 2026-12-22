"""Run the whole pipeline. Every stage is resumable/cached, so re-running this after an interruption (or after changing a
config value) only redoes the work that is actually affected.
  python scripts/run_all.py                       # full experiment
  python scripts/run_all.py --config configs/smoke.yaml   # laptop smoke test
"""
import argparse
import subprocess
import sys
from pathlib import Path

S = Path(__file__).resolve().parent


def run(*a):
    print("\n>>", " ".join(map(str, a)), flush=True)
    subprocess.run([sys.executable, *map(str, a)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", action="append", default=[])
    ap.add_argument("--set", dest="sets", action="append", default=[])
    ap.add_argument("--skip-train", action="store_true")
    a = ap.parse_args()
    common = [x for c in a.config for x in ("--config", c)] + [x for s in a.sets for x in ("--set", s)]
    sys.path.insert(0, str(S.parent))
    import types

    from fmsched.ckpt import CheckpointManager
    from fmsched.utils import cfg_from_args
    cfg = cfg_from_args(types.SimpleNamespace(config=a.config, sets=a.sets))
    runs, models = Path(cfg["paths"]["runs"]), Path(cfg["paths"]["models"])
    run(S / "train_classifier.py", *common)
    for kind in ("fm", "ddpm"):
        name = f"{kind}_v1"
        if not (models / name).exists():
            if not a.skip_train:
                ck = CheckpointManager(runs / name / "ckpt")
                run(S / "train.py", *common, "--run", name, *(["--resume"] if ck.latest() else ["--model", kind]))
                done = ck.list()[-1][0] if ck.list() else 0
                if done < cfg["train"]["max_steps"]:
                    sys.exit(f"{name} stopped at step {done}/{cfg['train']['max_steps']}: re-run to resume from the checkpoint")
            run(S / "export_model.py", *common, "--run", name, "--name", name)
        run(S / "calibrate.py", *common, "--model", name)
        run(S / "evaluate.py", *common, "--model", name)
        run(S / "straightness.py", *common, "--model", name)
        # Part 1 check: does doubling the reference resolution (K=1000 -> 2000) change the reference paths?
        run(S / "straightness.py", *common, "--model", name, "--set", "calibration.K=2000", "--out", "straightness_K2000")
        run(S / "benchmark.py", *common, "--model", name)
    run(S / "analyse.py", *common, "--fm", "fm_v1", "--ddpm", "ddpm_v1")


if __name__ == "__main__":
    main()
