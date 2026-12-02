#!/usr/bin/env python3
"""Retrain Dastan from the published frame and compare it with the released weights.

    python -m dastan.reproduce --n-jobs 8 [--strict]

Stronger than ``dastan.verify``: verify reloads the released files, while this starts
from the published training frame, fits every model of all four members again in a
temporary directory, and compares the two on the fitting holdout (2026-27 GW4-11).

By default the retrained model must score within the measured seed noise of the release
(0.0106 on the decision score). ``--strict`` also requires every prediction to match to
``--atol``. That holds on the release platform: x86-64 Linux, CPU, Python 3.12 with the
pinned LightGBM 4.7.0 and XGBoost 3.2.0, and ``--n-jobs 8``, the thread count the release
was trained with (LightGBM's histogram sums, and so its trees, can depend on it).
Model files are also compared byte for byte, for information: LightGBM writes the thread
count into each file, so they can only be identical at ``--n-jobs 8``.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
from pathlib import Path

import lightgbm
import numpy as np
import xgboost

from . import a5, seasons
from .metrics import score
from .serving import score_a5_sequential

ROOT = Path(__file__).resolve().parent.parent
PINNED = {"lightgbm": "4.7.0", "xgboost": "3.2.0"}
COMPARED = ("TWR", "STACKR", "HURR", "A4R", "A5", "p_play", "p_60")
DEFAULT_ATOL = 1e-6
DEFAULT_OBJECTIVE_ATOL = 0.0106


def _scores(rows, scores) -> dict:
    frame = rows[["season", "gameweek", "fpl_code", "target_points", "minutes"]].assign(
        pred=scores["xpts"].to_numpy())
    players = frame.groupby(["season", "gameweek", "fpl_code"], as_index=False).agg(
        pred=("pred", "sum"), actual=("target_points", "sum"), minutes=("minutes", "sum"))
    return {cohort: score(players, "pred", cohort) for cohort in ("all", "starters")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--atol", type=float, default=DEFAULT_ATOL)
    ap.add_argument("--objective-atol", type=float, default=DEFAULT_OBJECTIVE_ATOL)
    ap.add_argument("--strict", action="store_true",
                    help="also require every prediction to match the release to --atol")
    args = ap.parse_args()

    installed = {"lightgbm": lightgbm.__version__, "xgboost": xgboost.__version__}
    if installed != PINNED:
        raise SystemExit(f"reproduction requires {PINNED}; found {installed}. "
                         "Install requirements.txt first.")

    plan = seasons.published_plan()
    frame = a5.load()
    holdout = frame[frame["season"].eq(plan.data_season)
                    & frame["gameweek"].between(*plan.holdout)]
    released = score_a5_sequential(holdout, a5.MODEL_DIR, verify_integrity=True)

    with tempfile.TemporaryDirectory(prefix="dastan-reproduce-") as tmp:
        candidate_dir = Path(tmp) / "a5"
        subprocess.run([sys.executable, "-m", "dastan.train", "--n-jobs", str(args.n_jobs),
                        "--out", str(candidate_dir)], cwd=ROOT, check=True)
        candidate = score_a5_sequential(holdout, candidate_dir, verify_integrity=True)
        files = sorted(p.name for p in a5.MODEL_DIR.iterdir() if p.name != "manifest.json")
        identical = sum((a5.MODEL_DIR / name).read_bytes() == (candidate_dir / name).read_bytes()
                        for name in files)

    if not np.isfinite(candidate.to_numpy(float)).all() or (candidate["xpts"] < 0).any():
        raise SystemExit("the retrained model produced invalid predictions")
    worst = {name: float((released[name] - candidate[name]).abs().max()) for name in COMPARED}
    print(f"\nlightgbm {installed['lightgbm']}, xgboost {installed['xgboost']}, n_jobs {args.n_jobs}")
    print(f"holdout rows: {len(holdout):,} ({plan.data_season} GW{plan.holdout[0]}-{plan.holdout[1]})")
    print(f"files byte-identical to the release: {identical}/{len(files)}")
    print("largest prediction difference: " + ", ".join(f"{k} {v:.1e}" for k, v in worst.items()))

    released_scores, candidate_scores = _scores(holdout, released), _scores(holdout, candidate)
    failures = []
    for cohort in ("all", "starters"):
        before, after = released_scores[cohort]["obj"], candidate_scores[cohort]["obj"]
        print(f"{cohort} decision score: release {before:.4f}, retrained {after:.4f}, "
              f"delta {after - before:+.4f}")
        if not np.isfinite(after) or abs(after - before) > args.objective_atol:
            failures.append(f"{cohort} decision score")
    if args.strict and max(worst.values()) > args.atol:
        failures.append(f"predictions (largest difference {max(worst.values()):.1e} > {args.atol})")
    if failures:
        raise SystemExit("reproduction differs in: " + ", ".join(failures))
    mode = "strictly" if args.strict else "within the seed-noise tolerance"
    print(f"\nthe released model is reproduced {mode} from the published training frame")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
