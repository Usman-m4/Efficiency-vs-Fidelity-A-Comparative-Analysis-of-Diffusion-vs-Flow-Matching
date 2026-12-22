"""Freeze one checkpoint as a versioned model: models/<name>/{ema.pt,metadata.json}. Never overwrites.
Example: python scripts/export_model.py --run fm_v1 --name fm_v1            (latest step)
         python scripts/export_model.py --run fm_v1 --step 20000 --name fm_v1_s20k"""
import argparse

import _common  # noqa: F401
from fmsched.ckpt import export_frozen
from fmsched.utils import add_config_args, cfg_from_args
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    add_config_args(ap)
    ap.add_argument("--run", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--step", type=int, default=None)
    args = ap.parse_args()
    cfg = cfg_from_args(args)
    out = export_frozen(Path(cfg["paths"]["runs"]) / args.run, args.step, cfg["paths"]["models"], args.name)
    print(f"[exported] {out}")


if __name__ == "__main__":
    main()
