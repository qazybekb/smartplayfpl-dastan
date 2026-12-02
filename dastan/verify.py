#!/usr/bin/env python3
"""Reload the released weights from disk and score them, as production does.

    python -m dastan.verify

Training scripts report numbers from objects still in memory. This reloads every one of
the 111 model files the way an application would, after checking each against
models/a5/manifest.json, so a model that trains correctly but serialises wrongly, or a
file that changed, fails loudly rather than silently.

It then checks three things on the release's fitting holdout (2026-27 GW4-11):

  * the outputs are valid: finite, xPts never negative, and the minutes outputs coherent
    (p_any >= p60, 60 * p60 <= expected minutes <= 90 * p_any, and
    p60 * xpts_if60 + (1 - p60) * pred_non60 == xpts);
  * they equal docs/release_reference.parquet, the same rows scored by production on its
    release platform, to within --atol (1e-6 by default: XGBoost's float32 arithmetic
    differs in the last digits between x86-64 and arm64; LightGBM's does not);
  * and it prints their scores. The holdout rows are inside the released weights'
    training data after the refit, so these numbers say the weights reproduce, not that
    the model generalises. Generalisation numbers are in docs/ACCURACY.md and come from
    chronological blocks the weights never saw.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import a5
from .metrics import auc, brier, collapse_to_player_gameweek, score
from .predictor import MODELS, Dastan

ROOT = Path(__file__).resolve().parent.parent
REFERENCE = ROOT / "docs" / "release_reference.parquet"
KEY = ["season", "gameweek", "fpl_code", "fixture"]
COMPARED = ("TWR", "STACKR", "HURR", "A4R", "xpts", "p_play", "p60")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--season", default="2026-27")
    ap.add_argument("--gw", nargs=2, type=int, default=[4, 11])
    ap.add_argument("--model-dir", type=Path, default=MODELS)
    ap.add_argument("--reference", type=Path, default=REFERENCE)
    ap.add_argument("--atol", type=float, default=1e-6)
    args = ap.parse_args()

    model = Dastan(args.model_dir)
    frame = a5.load()
    rows = frame[frame["season"].eq(args.season) & frame["gameweek"].between(*args.gw)]
    print(f"{len(model.manifest['files'])} files verified against the manifest | "
          f"{len(rows):,} rows ({args.season} GW{args.gw[0]}-{args.gw[1]})\n")
    out = model.predict_frame(rows, with_parts=True)

    values = out[["xpts", "p60", "p_any", "expected_minutes", "xpts_if60", "pred_non60"]].to_numpy(float)
    problems = []
    if not np.isfinite(values).all():
        problems.append("non-finite outputs")
    if (out["xpts"] < 0).any():
        problems.append(f"{int((out['xpts'] < 0).sum())} negative xPts")
    coherent = bool(
        out["p60"].between(0.0, 1.0).all() and out["p_any"].between(0.0, 1.0).all()
        and out["p_any"].ge(out["p60"] - 1e-9).all()
        and out["expected_minutes"].ge(60.0 * out["p60"] - 1e-6).all()
        and out["expected_minutes"].le(90.0 * out["p_any"] + 1e-6).all()
        and (out["p60"] * out["xpts_if60"] + (1 - out["p60"]) * out["pred_non60"]
             - out["xpts"]).abs().le(1e-7).all()
    )
    if not coherent:
        problems.append("incoherent minutes outputs")
    print(f"outputs: finite={np.isfinite(values).all()} non_negative={not (out['xpts'] < 0).any()} "
          f"coherent={coherent}")

    if args.model_dir.resolve() == MODELS.resolve():
        reference = pd.read_parquet(args.reference)
        joined = out[KEY + list(COMPARED)].merge(reference, on=KEY, suffixes=("", "_reference"),
                                                 validate="one_to_one")
        if len(joined) != len(out) or len(joined) != len(reference):
            problems.append(f"reference rows differ: {len(out)} scored, {len(reference)} in the reference")
        worst = {name: float((joined[name] - joined[f"{name}_reference"]).abs().max()) for name in COMPARED}
        print("largest difference from the reference: "
              + ", ".join(f"{name} {value:.1e}" for name, value in worst.items()))
        if max(worst.values()) > args.atol:
            problems.append(f"predictions differ from the reference by more than {args.atol}")

    pf = collapse_to_player_gameweek(out.assign(pred=out["xpts"], actual=out["target_points"]), "pred")
    p60 = out.groupby(["season", "gameweek", "fpl_code"], as_index=False).agg(
        p60=("p60", "mean"), minutes=("minutes", "sum"))
    y = (p60["minutes"].fillna(0) >= 60).astype(int)
    for cohort in ("all", "starters"):
        s = score(pf, "pred", cohort)
        print(f"  {cohort:9} obj {s['obj']:.4f}  spearman {s['spearman']:.4f}  "
              f"ndcg@10 {s['ndcg@10']:.4f}  mae {s['mae']:.3f}  (in-sample)")
    print(f"  p60       AUC {auc(y, p60['p60']):.4f}  Brier {brier(y, p60['p60']):.4f}  (in-sample)")

    if problems:
        raise SystemExit("invalid output from the reloaded Dastan weights: " + "; ".join(problems))
    print("\nthe released weights reload, score validly and match the reference")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
