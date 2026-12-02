"""Memory-safe sequential scoring of the full Dastan A5 ensemble.

A5 = 0.25*TWR + 0.25*STACKR + 0.25*HURR + 0.25*A4R, per fixture, each member the mean
of three seeds. The LightGBM members score on the 407-column matrix; STACKR adds the
two playing-time probabilities (409); the A4R XGBoost members score on 403 columns,
per position and per seed, exactly as the trainer scored them (bucket calibration +
per-position direct-blend weight from ``a4r_meta.json``).

"Sequential" is the point: every booster is loaded, used, deleted, and garbage
collected before the next one exists, and the A4R heads run one (position, seed)
group at a time. A 4 GB container cannot hold 111 live boosters and their matrices;
it never needs to.

Missing values stay NaN in the design matrix -- the release's missing policy is
"nan" and zero-filling would move rows across splits the models never saw.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
from typing import Dict, Mapping

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb

from .config import load_a5_config
from ..model import POSITIONS, _pad, apply_bucket_calibration, compose
from .manifest import verify_manifest

SCORED_COLUMNS = [
    "TWR", "STACKR", "HURR", "A4R", "A5",
    "p_play", "p_60", "p_any", "p60", "e_minutes",
    "xpts", "xpts_if60", "pred_non60",
    "p_bucket_0", "p_bucket_1", "p_bucket_2", "p_bucket_3",
]


def companion_outputs(*, a5, p_play, p_60, a4r_total, a4r_if60) -> Dict[str, np.ndarray]:
    """The minutes / conditional-points companions of xPts, as the A4 rows publish them.

    ``p60`` gates minutes and the if-started projection; ``p_any = max(p_play, p60)``
    bounds them above. The if60/non60 pair is solved so that recomposing
    ``p60 * xpts_if60 + (1 - p60) * pred_non60`` reproduces ``xpts`` to floating
    point, xpts_if60 >= xpts (and <= 25 unless xpts itself exceeds 25), and
    pred_non60 >= 0.

    Tail snapping: probabilities within ``1e-6`` of 0 or 1 are snapped to exactly
    0.0 / 1.0 *before* any companion is computed, and the snapped value is what this
    function returns as ``p60``. Without the snap, a boundary row (say p60 = 1e-7)
    would be solved as if it were 0 but published with the unsnapped p60, so the
    recomposition ``p60 * xpts_if60 + (1 - p60) * pred_non60`` drifts from ``xpts``
    by up to ~1e-6 * 25 ~= 2.5e-5, breaking the ``1e-7`` contract that
    ``predict_xpts.py`` enforces after the minutes adjustment. On the snapped tails
    the identity is exact: at p60 = 1 we publish ``xpts_if60 = xpts`` with
    ``pred_non60 = 0``; at p60 = 0 we publish ``pred_non60 = xpts`` with
    ``xpts_if60 = max(clip(raw_if60, 0, 25), xpts)`` (the max keeps the
    ``xpts_if60 >= xpts`` bound even if xpts itself exceeds 25).
    """
    a5 = np.asarray(a5, dtype=float)
    p_play = np.asarray(p_play, dtype=float)
    p_60 = np.asarray(p_60, dtype=float)
    a4r_total = np.asarray(a4r_total, dtype=float)
    a4r_if60 = np.asarray(a4r_if60, dtype=float)

    p60 = np.clip(p_60, 0.0, 1.0)
    at_one = p60 >= 1.0 - 1e-6
    at_zero = p60 <= 1e-6
    mid = ~(at_one | at_zero)
    # Snap the boundary tails before any companion is derived, so the published
    # p60 and the solved if60/non60 pair satisfy the recomposition contract exactly.
    p60 = np.where(at_one, 1.0, np.where(at_zero, 0.0, p60))

    p_any = np.clip(np.maximum(p_play, p60), 0.0, 1.0)
    e_minutes = np.clip(p60 * 84.0 + (p_any - p60) * 20.0, 60.0 * p60, 90.0 * p_any)

    # Where A4R is informative, scale its started-branch expectation onto the A5
    # total; where it is not, fall back to spreading xPts over the play probability.
    raw_if60 = np.where(
        a4r_total > 1e-3,
        a4r_if60 * (a5 / np.maximum(a4r_total, 1e-3)),
        a5 / np.maximum(p60, 0.15),
    )

    xpts_if60 = np.empty_like(a5)
    pred_non60 = np.empty_like(a5)

    xpts_if60[at_one] = a5[at_one]
    pred_non60[at_one] = 0.0

    xpts_if60[at_zero] = np.maximum(np.clip(raw_if60[at_zero], 0.0, 25.0), a5[at_zero])
    pred_non60[at_zero] = a5[at_zero]

    pm, am, rm = p60[mid], a5[mid], raw_if60[mid]
    upper = np.minimum(25.0, am / pm)
    if60 = np.clip(rm, am, np.maximum(am, upper))
    non60 = np.maximum(0.0, (am - pm * if60) / (1.0 - pm))
    # Re-derive if60 from the solved non60 so the recomposition is exact.
    if60 = (am - (1.0 - pm) * non60) / pm
    # For 1e-6 < p60 < 1e-4 the subtraction above cancels almost completely
    # (am ~ (1 - pm) * non60), so rounding noise of ~eps * am / pm (up to ~2e-9) lands
    # on if60 and can push it below a5 or above the 25 cap. Pull it back inside the
    # bounds it was solved under. The clamp moves if60 by at most that noise, so the
    # recomposition changes by pm * noise ~ eps * am: orders of magnitude under 1e-7.
    if60 = np.clip(if60, am, np.maximum(am, 25.0))
    xpts_if60[mid] = if60
    pred_non60[mid] = non60

    return {
        "p60": p60,
        "p_any": p_any,
        "e_minutes": e_minutes,
        "xpts_if60": xpts_if60,
        "pred_non60": pred_non60,
    }


def _lgb_mean(artifacts_dir: Path, name: str, seeds, X: np.ndarray) -> np.ndarray:
    """Mean seed prediction for one LightGBM member; boosters are released one by one."""
    acc = np.zeros(len(X))
    for seed in seeds:
        booster = lgb.Booster(model_file=str(artifacts_dir / f"{name}_{seed}.txt"))
        acc += booster.predict(X)
        del booster
        gc.collect()
    return acc / len(seeds)


def score_a5_sequential(df: pd.DataFrame, artifacts_dir: str | Path, *,
                        verify_integrity: bool = False) -> pd.DataFrame:
    """Score every A5 member over ``df`` (one row per player x fixture) sequentially.

    ``df`` must carry the 407 LGB_FEATURES and 403 A4R_FEATURES columns (position
    included); missing columns abort the run, listing what is absent. Values are
    passed through as float with NaN preserved. Returns a frame indexed like ``df``
    with :data:`SCORED_COLUMNS`.
    """
    artifacts_dir = Path(artifacts_dir)
    if verify_integrity:
        verify_manifest(artifacts_dir)
    cfg = load_a5_config(artifacts_dir)
    a4r_feats, lgb_feats, seeds, weights = (
        cfg["A4R_FEATURES"], cfg["LGB_FEATURES"], cfg["SEEDS"], cfg["WEIGHTS"])

    absent_a4r = [c for c in a4r_feats if c not in df.columns]
    absent_lgb = [c for c in lgb_feats if c not in df.columns]
    problems = []
    if absent_lgb:
        problems.append(f"missing {len(absent_lgb)}/407 LGB features: {absent_lgb}")
    if absent_a4r:
        problems.append(f"missing {len(absent_a4r)}/403 A4R features: {absent_a4r}")
    if "position" not in df.columns:
        problems.append("missing 'position' column")
    if problems:
        raise KeyError("; ".join(problems))

    n = len(df)
    position = df["position"].astype(str).to_numpy()
    # A4R has one set of heads per position. A row it has no heads for would keep
    # A4R = 0 and publish three quarters of a prediction, so refuse it instead.
    unknown = sorted(set(position) - set(POSITIONS))
    if unknown:
        raise ValueError(
            f"no A4R model for position(s) {unknown}: expected one of {list(POSITIONS)}")
    X_lgb = df[lgb_feats].astype(float).to_numpy()

    pe = np.column_stack([
        _lgb_mean(artifacts_dir, "PLAY1", seeds, X_lgb),
        _lgb_mean(artifacts_dir, "PLAY60", seeds, X_lgb),
    ])
    twr = _lgb_mean(artifacts_dir, "TWR", seeds, X_lgb)

    X_stack = np.c_[X_lgb, pe]
    stackr = _lgb_mean(artifacts_dir, "STACKR", seeds, X_stack)
    del X_stack
    gc.collect()

    hurr = pe[:, 0] * _lgb_mean(artifacts_dir, "HURR", seeds, X_lgb)

    meta = json.loads((artifacts_dir / "a4r_meta.json").read_text())
    a4r = np.zeros(n)
    a4r_if60 = np.zeros(n)
    p_bars = np.zeros((n, 4))
    for pos in POSITIONS:
        mask = position == pos
        if not mask.any():
            continue
        X_pos = df.loc[mask, a4r_feats].astype(float).to_numpy()
        for seed in seeds:
            models = {
                "p60": xgb.XGBClassifier(),
                "non60": xgb.XGBRegressor(),
                "bucket": xgb.XGBClassifier(),
                "bucketreg": [xgb.XGBRegressor() for _ in range(4)],
                "direct": xgb.XGBRegressor(),
            }
            models["p60"].load_model(str(artifacts_dir / f"A4R_{pos}_{seed}_p60.json"))
            models["non60"].load_model(str(artifacts_dir / f"A4R_{pos}_{seed}_non60.json"))
            models["bucket"].load_model(str(artifacts_dir / f"A4R_{pos}_{seed}_bucket.json"))
            for k in range(4):
                models["bucketreg"][k].load_model(
                    str(artifacts_dir / f"A4R_{pos}_{seed}_bucketreg{k}.json"))
            models["direct"].load_model(str(artifacts_dir / f"A4R_{pos}_{seed}_direct.json"))

            entry = meta[f"{pos}_{seed}"]
            cal, w = entry.get("cal"), float(entry["w"])

            p60_m = models["p60"].predict_proba(X_pos)[:, 1]
            non60_m = np.clip(models["non60"].predict(X_pos), 0.0, None)
            pb = _pad(models["bucket"].predict_proba(X_pos), models["bucket"].classes_)
            if cal is not None:
                pb = apply_bucket_calibration(pb, cal)
            reg = np.column_stack(
                [np.clip(r.predict(X_pos), 0.0, None) for r in models["bucketreg"]])
            mb = compose(p60_m, non60_m, pb, reg)
            direct = np.clip(models["direct"].predict(X_pos), 0.0, None)
            blend = np.clip((1.0 - w) * mb + w * direct, 0.0, None)

            a4r[mask] += blend / len(seeds)
            a4r_if60[mask] += (pb * reg).sum(1) / len(seeds)
            p_bars[mask] += pb / len(seeds)

            del models, p60_m, non60_m, pb, reg, mb, direct, blend
            gc.collect()
        del X_pos
        gc.collect()

    members = {"TWR": twr, "STACKR": stackr, "HURR": hurr, "A4R": a4r}
    members = {k: np.clip(v, 0.0, None) for k, v in members.items()}
    a5 = np.zeros(n)
    for name, weight in weights.items():
        a5 = a5 + weight * members[name]

    comp = companion_outputs(a5=a5, p_play=pe[:, 0], p_60=pe[:, 1],
                             a4r_total=members["A4R"], a4r_if60=a4r_if60)

    out = {name: members[name] for name in ("TWR", "STACKR", "HURR", "A4R")}
    out.update({
        "A5": a5,
        "p_play": pe[:, 0],
        "p_60": pe[:, 1],
        "p_any": comp["p_any"],
        "p60": comp["p60"],
        "e_minutes": comp["e_minutes"],
        "xpts": a5,
        "xpts_if60": comp["xpts_if60"],
        "pred_non60": comp["pred_non60"],
    })
    for k in range(4):
        out[f"p_bucket_{k}"] = p_bars[:, k]
    return pd.DataFrame(out, index=df.index)[SCORED_COLUMNS]
