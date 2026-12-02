#!/usr/bin/env python3
"""Walk-forward evaluation of Dastan against baselines.

    python -m dastan.evaluate --n-jobs 8                      retrain every window (about an hour)
    python -m dastan.evaluate --from-predictions              rebuild the report from retained predictions
    python -m dastan.evaluate --check                         verify docs/evaluation.json against them

Retrains A5 from scratch for each chronological block, so nothing in a block's test
window, and nothing after it, was available when its models were fitted: training keeps
only seasons up to the block's own, drops that season's gameweeks after the last training
gameweek, and holds the four before the block out for early stopping. A5 then refits on
both, which is still strictly earlier than the block. The fitted predictions are kept in
docs/a5_window_predictions.parquet, so the report can be rebuilt and checked without
training.

Blocks, and what each is for this model:

  2024-25 GW15-22, 23-30, 31-38   development: 2024-25 is one of the four seasons A5's design
                                  was chosen on, so these are walk-forward results, not a
                                  sealed test. They are the headline because every earlier
                                  release and every baseline was scored on exactly these rows.
  2025-26 GW23-30, 31-38          confirmation: held out until A5 was frozen, scored once,
                                  looked at again since.
  2026-27 GW8-11                  recheck: looked at many times while A5 was chosen.

Baselines are scored on exactly the rows each one covers:

  FPL ep_next       FPL's own published projection, captured before the deadline.
  last GW points    what the player scored last time.
  rolling-5 points  mean points over the last five appearances.
  price             current cost; a ranking signal, not a forecast of points.

The v12 feature-recipe arm and release 1.2.0 are not retrained: their numbers are carried
from the 1.2.0 report (docs/archive/evaluation-1.2.0.json), which scored them on these same
rows, with the same seeds and protocol.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import a5
from .metrics import auc, brier, score

ROOT = Path(__file__).resolve().parent.parent
REPORT = ROOT / "docs" / "evaluation.json"
PREDICTIONS = ROOT / "docs" / "a5_window_predictions.parquet"
PREVIOUS = ROOT / "docs" / "archive" / "evaluation-1.2.0.json"
SEEDS = (42, 7, 2026)
KEYS = ["season", "gameweek", "fpl_code"]
FIXTURE_KEYS = ["season", "gameweek", "fixture", "fpl_code"]
BASELINES = {"FPL ep_next": "ep_next", "last GW points": "player_fpl_points_1",
             "rolling-5 points": "player_fpl_points_5", "price": "value"}
BASELINE_KIND = {name: "rank_only" if name == "price" else "point_forecast" for name in BASELINES}
KEEP = ["season", "gameweek", "fixture", "fpl_code", "position", "minutes", "target_points",
        "selected", "ep_next", "player_fpl_points_1", "player_fpl_points_5", "value"]
MEMBER_COLUMNS = ["TWR", "STACKR", "HURR", "A4R", "A5", "p_play", "p_60"]

# (label, season, last training GW, test range, early-stopping range, tag)
BLOCKS = [
    ("2024-25 GW15-22", "2024-25", 14, (15, 22), (11, 14), "development"),
    ("2024-25 GW23-30", "2024-25", 22, (23, 30), (19, 22), "development"),
    ("2024-25 GW31-38", "2024-25", 30, (31, 38), (27, 30), "development"),
    ("2025-26 GW23-30", "2025-26", 22, (23, 30), (19, 22), "confirmation"),
    ("2025-26 GW31-38", "2025-26", 30, (31, 38), (27, 30), "confirmation"),
    ("2026-27 GW8-11", "2026-27", 7, (8, 11), (4, 7), "recheck"),
]
TAGS = {
    "development": (
        "2024-25 is one of the four seasons (2021-22 to 2024-25) on which A5's design was chosen: "
        "candidate models were compared on season-ahead forecasts of those seasons, and the "
        "hyperparameter search was validated on 2021-22 and 2024-25. These blocks keep the "
        "walk-forward protocol (each block is predicted by models trained only on earlier rows), "
        "so no block's own rows were learned from, but they are not a sealed test of A5. They "
        "remain the headline because every earlier release and every baseline was scored on "
        "exactly these rows. The sealed test is the live season from 2026-27 GW13."
    ),
    "confirmation": (
        "2025-26 was held out until A5's design was frozen and then scored once as confirmation; "
        "it was looked at again afterwards. These blocks are the closest thing to held-out data "
        "for A5, but they are not sealed either."
    ),
    "recheck": (
        "2026-27 GW1-11 was looked at many times while A5 was chosen (it was one of the two "
        "confirmation periods, and it decided against a separate DefCon model), so GW8-11 is not "
        "independent evidence."
    ),
}
MEMBERS = {
    "TWR": "LightGBM, Tweedie loss (power 1.3), points predicted directly",
    "STACKR": "the same, plus out-of-fold chances of playing and of playing 60 minutes",
    "HURR": "chance of playing x LightGBM Tweedie trained only on players who played",
    "A4R": "the XGBoost recipe of release 1.2.0 per position (60-minute gate, four scoring "
           "bands, direct blend), refit",
}
EVIDENCE_CODE = {
    "evaluate": Path(__file__).resolve(),
    "a5": ROOT / "dastan" / "a5.py",
    "metrics": ROOT / "dastan" / "metrics.py",
    "model": ROOT / "dastan" / "model.py",
    "config": ROOT / "models" / "a5" / "config.json",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def block_split(full: pd.DataFrame, season: str, train_max_gw: int, es: tuple):
    """Chronological split. Every later season is dropped, not just later gameweeks.

    Forgetting the season drop is the easy way to leak: holding back 2024-25 GW31-38
    while leaving all of 2025-26 in the training set trains the model on a year of
    football from after the test window.
    """
    df = full[full["season"] <= season]
    ts = df["season"].eq(season)
    pool = df[~(ts & df["gameweek"].gt(train_max_gw))]
    vm = pool["season"].eq(season) & pool["gameweek"].between(*es)
    return df, pool[~vm], pool[vm]


def train_windows(n_jobs: int, log=print) -> pd.DataFrame:
    """Fit A5 once per block; per-fixture test predictions of every member, with the block label."""
    full = a5.load()
    frames = []
    for label, season, tmax, test_gws, es, _ in BLOCKS:
        df, train, early = block_split(full, season, tmax, es)
        test = df[df["season"].eq(season) & df["gameweek"].between(*test_gws)]
        log(f"{label}  train {len(train):,}  early stopping {len(early):,}  test {len(test):,}")
        model = a5.train(train, early, n_jobs, log=lambda line: log(f"  {line}"))
        frames.append(test[KEEP].join(a5.predict(model, test)[MEMBER_COLUMNS]).assign(block=label))
    return pd.concat(frames, ignore_index=True)


def _scored(frame, column, cohort, kind):
    result = score(frame, column, cohort)
    if kind == "rank_only":
        for key in ("mae", "rmse", "mean_pred", "mean_actual"):
            result.pop(key, None)
    return result


def block_report(fx: pd.DataFrame) -> dict:
    """The A5 arm, its 60-minute gate and every paired baseline for one block."""
    pg = fx.groupby(KEYS, as_index=False).agg(
        pred=("A5", "sum"), actual=("target_points", "sum"),
        minutes=("minutes", "sum"), p60=("p_60", "mean"))
    block = {
        "test_rows": int(len(fx)),
        "player_gameweeks": int(len(pg)),
        "starter_player_gameweeks": int(pg["minutes"].ge(60).sum()),
        "arms": {"a5": {c: score(pg, "pred", c) for c in ("all", "starters")}},
        "paired_baselines": {},
    }
    y = (pg["minutes"] >= 60).astype(int)
    block["p60"] = {"auc": round(auc(y, pg["p60"]), 4), "brier": round(brier(y, pg["p60"]), 4),
                    "base_rate": round(float(y.mean()), 4)}
    raw = fx.groupby(KEYS, as_index=False).agg(
        **{col: (col, "first") for col in BASELINES.values()},
        actual=("target_points", "sum"), minutes=("minutes", "sum"))
    for name, col in BASELINES.items():
        values = pd.to_numeric(raw[col], errors="coerce")
        available = np.isfinite(values.to_numpy())
        # Only exactly -1 means no ep_next snapshot; a negative forecast such as -1.5 stays.
        if col == "ep_next":
            available &= values.ne(-1.0).to_numpy()
        d = raw.loc[available].copy()
        d[col] = values.loc[available]
        if len(d) < 100:
            continue
        ours = pg.merge(d[KEYS], on=KEYS, validate="one_to_one")
        kind = BASELINE_KIND[name]
        block["paired_baselines"][name] = {
            "kind": kind,
            "rows": int(len(d)),
            "coverage": round(len(d) / len(raw), 6),
            "dastan": {c: _scored(ours, "pred", c, kind) for c in ("all", "starters")},
            "baseline": {c: _scored(d, col, c, kind) for c in ("all", "starters")},
        }
        if col == "ep_next":
            block["a5_on_ep_next_rows"] = block["paired_baselines"][name]["dastan"]
    return block


def build_report(predictions: pd.DataFrame, previous: dict, generated_at: str) -> dict:
    blocks = {}
    for label, *_, tag in BLOCKS:
        block = block_report(predictions[predictions["block"].eq(label)].drop(columns="block"))
        old = previous["blocks"].get(label)
        if old is not None:
            for field in ("test_rows", "player_gameweeks", "starter_player_gameweeks"):
                if block[field] != old[field]:
                    raise RuntimeError(f"{label}: {field} differs from the 1.2.0 report")
            for name, comparison in block["paired_baselines"].items():
                if comparison["baseline"] != old["paired_baselines"][name]["baseline"]:
                    raise RuntimeError(f"{label}: the {name} baseline differs from the 1.2.0 report")
            block["arms"]["v12"] = old["arms"]["v12"]
        blocks[label] = {"tag": tag, **block}
    return {
        "schema_version": 2,
        "generated_at": generated_at,
        "benchmark_id": "dastan-walk-forward-a5",
        "model": {"features": len(a5.A4R_FEATURES), "seeds": list(SEEDS), "missing_policy": "nan",
                  "headline_arm": "a5",
                  "members": {name: {"weight": a5.WEIGHTS[name], "description": text}
                              for name, text in MEMBERS.items()},
                  "prediction_aggregation": "each member is the mean of three seeds; A5 is the "
                                            "equal-weight mean of the four members"},
        "protocol": {
            "grain": "player-gameweek",
            "metric_aggregation": "compute within gameweek, then average",
            "comparison_rule": "Dastan and every baseline use identical eligible rows",
            "scope": "2024-25 development blocks, 2025-26 confirmation blocks, and the 2026-27 "
                     "release window",
        },
        "tags": TAGS,
        "provenance": {
            "predictions": {"path": str(PREDICTIONS.relative_to(ROOT)), "sha256": sha256(PREDICTIONS)},
            "code": {name: {"path": str(path.relative_to(ROOT)), "sha256": sha256(path)}
                     for name, path in EVIDENCE_CODE.items()},
            "carried": {"path": str(PREVIOUS.relative_to(ROOT)), "sha256": sha256(PREVIOUS),
                        "note": "v12 and release 1.2.0 are carried from this report: the same rows, "
                                "seeds and protocol"},
        },
        "previous_release": {
            "label": "release 1.2.0 (one XGBoost recipe per position, 392 features)",
            "blocks": {label: {c: previous["blocks"][label]["arms"]["a4"][c] for c in ("all", "starters")}
                       for label, *_ in BLOCKS if label in previous["blocks"]},
        },
        "blocks": blocks,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-jobs", type=int, default=8)
    ap.add_argument("--from-predictions", nargs="?", const=PREDICTIONS, type=Path,
                    help="rebuild the report from retained predictions without fitting")
    ap.add_argument("--check", action="store_true",
                    help="verify docs/evaluation.json against the retained predictions")
    ap.add_argument("--out", type=Path, default=REPORT)
    args = ap.parse_args()
    previous = json.loads(PREVIOUS.read_text(encoding="utf-8"))

    if args.check or args.from_predictions:
        source = args.from_predictions or PREDICTIONS
        predictions = pd.read_parquet(source)
        if args.check:
            committed = json.loads(args.out.read_text(encoding="utf-8"))
            rebuilt = build_report(predictions, previous, committed["generated_at"])
            if json.dumps(rebuilt, indent=2, allow_nan=False) != json.dumps(committed, indent=2, allow_nan=False):
                raise SystemExit(f"{args.out} does not match the retained predictions; rebuild it")
            print(f"verified {args.out} against {len(predictions):,} retained predictions")
            return 0
    else:
        train_windows(args.n_jobs, log=lambda line: print(line, flush=True)).to_parquet(
            PREDICTIONS, index=False)
        print(f"wrote {PREDICTIONS}")
        # Report from the file as stored, so --check rebuilds exactly this report.
        predictions = pd.read_parquet(PREDICTIONS)
    report = build_report(predictions, previous, datetime.now(timezone.utc).isoformat())
    args.out.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for label, block in report["blocks"].items():
        o = block["arms"]["a5"]["all"]
        print(f"{label:16} [{block['tag']:12}] obj {o['obj']:.4f}  spearman {o['spearman']:.4f}  "
              f"ndcg@10 {o['ndcg@10']:.4f}  mae {o['mae']:.3f}")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
