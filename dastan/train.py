#!/usr/bin/env python3
"""Train Dastan's release model from the published frame.

    python -m dastan.train --n-jobs 8 --out build/a5

Fits all four members from scratch with the published plan (docs/RETRAINING.md):
train on every row through 2026-27 GW3, early-stop on GW4-11, then refit every model on
all rows through GW11 with its tree count scaled up. A4R keeps the bucket calibration
and the direct-blend weight of its early-stopped models. Nothing is loaded from a
previous model.

Writes the 111 model files, ``a4r_meta.json``, ``config.json`` and ``manifest.json``:
a directory that ``dastan.predictor.Dastan`` loads and ``dastan.artifacts`` verifies.

The GW4-11 rows choose the tree counts, the calibration and the blend weights, and the
refit then learns from them too, so nothing scored on them is out of sample. The
accuracy report scores separate chronological blocks instead; see docs/ACCURACY.md.
"""

from __future__ import annotations

import argparse
import shutil
import time
from pathlib import Path

from . import a5, data, seasons
from .serving import verify_manifest, write_manifest

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "build" / "a5"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--data-dir", type=Path, default=data.DATA)
    ap.add_argument("--replace-release", action="store_true",
                    help="allow --out to be models/a5 (the released weights)")
    args = ap.parse_args()

    out = args.out.resolve()
    if out == a5.MODEL_DIR.resolve() and not args.replace_release:
        raise SystemExit("refusing to overwrite the released weights in models/a5; "
                         "pass --replace-release if that is what you mean")
    if out.exists() and any(out.iterdir()) and out != a5.MODEL_DIR.resolve():
        raise SystemExit(f"{out} is not empty")

    plan = seasons.published_plan()
    frame = a5.load(args.data_dir)
    train, early = a5.split_release(frame, plan.data_season, tuple(plan.holdout))
    print(f"plan {plan.run_id}: train {len(train):,} rows (through {plan.data_season} "
          f"GW{plan.train_max_gw}), early stopping {len(early):,} rows "
          f"({plan.data_season} GW{plan.holdout[0]}-{plan.holdout[1]}), then a refit on both\n",
          flush=True)
    started = time.time()
    model = a5.train(train, early, args.n_jobs,
                     log=lambda line: print(f"  {line}", flush=True))
    a5.save(model, out)
    shutil.copy2(a5.MODEL_DIR / "config.json", out / "config.json")
    write_manifest(out)
    manifest = verify_manifest(out)
    print(f"\nwrote {manifest['model_file_count']} model files to {out} "
          f"in {time.time() - started:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
