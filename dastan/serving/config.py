"""A5 feature configuration: the exact column lists and orders the models were trained on.

The lists are read from ``config.json`` inside the artifacts directory (the trainer
wrote them; serving must not maintain a second copy). Module-level constants resolve
against this repository's ``models/a5`` directory; callers that
score a different directory use :func:`load_a5_config` with that path.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Mapping, Sequence, Tuple

# models/a5 in this repository: byte-for-byte the production artifacts directory.
DEFAULT_ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "models" / "a5"

# Position indicators appended for the LightGBM members only (a5.add_features).
POS_FLAGS: List[str] = ["pos_GKP", "pos_DEF", "pos_MID", "pos_FWD"]

# Frozen in the release; cross-checked against config.json on load.
EXPECTED_SEEDS: Tuple[int, ...] = (42, 7, 2026)
EXPECTED_WEIGHTS: Dict[str, float] = {"TWR": 0.25, "STACKR": 0.25, "HURR": 0.25, "A4R": 0.25}
EXPECTED_COUNTS: Dict[str, int] = {
    "base": 392, "i1": 11, "pos": 4, "a4r": 403, "lgb": 407, "stackr": 409,
}


class A5ConfigError(RuntimeError):
    """The artifacts directory does not describe the A5 model it claims to be."""


def load_a5_config(artifacts_dir: str | Path) -> Dict[str, Any]:
    """Read ``config.json`` from an A5 artifacts directory and derive the column orders.

    Returns a dict with keys ``raw``, ``A4_FEATURES``, ``I1_FEATURES``, ``POS_FLAGS``,
    ``A4R_FEATURES``, ``LGB_FEATURES``, ``SEEDS``, ``WEIGHTS``, ``COUNTS``. Order is
    part of the model contract and is preserved exactly as written.
    """
    path = Path(artifacts_dir) / "config.json"
    if not path.exists():
        raise A5ConfigError(f"A5 config not found: {path}")
    raw = json.loads(path.read_text())
    a4 = list(raw.get("a4_features") or [])
    i1 = list(raw.get("i1_features") or [])
    if not a4 or not i1:
        raise A5ConfigError(f"{path} is missing a4_features / i1_features")
    columns = a4 + i1 + POS_FLAGS
    if len(set(columns)) != len(columns):
        raise A5ConfigError(
            f"{path}: feature lists must be unique and disjoint, position flags included")

    a4r = a4 + i1                    # A4R XGBoost members: 392 + 11 = 403
    lgb = a4 + POS_FLAGS + i1        # LightGBM members: 392 + 4 + 11 = 407
    stackr = lgb + ["oof_p_play", "oof_p_60"]  # STACKR adds the two playing-time inputs

    seeds = tuple(int(s) for s in raw.get("seeds") or ())
    if seeds != EXPECTED_SEEDS:
        raise A5ConfigError(f"{path}: seeds {seeds} != {EXPECTED_SEEDS}")
    weights = {str(k): float(v) for k, v in (raw.get("weights") or {}).items()}
    if weights != EXPECTED_WEIGHTS:
        raise A5ConfigError(f"{path}: weights {weights} != {EXPECTED_WEIGHTS}")

    counts = {
        "base": len(a4), "i1": len(i1), "pos": len(POS_FLAGS),
        "a4r": len(a4r), "lgb": len(lgb), "stackr": len(stackr),
    }
    for key, want in EXPECTED_COUNTS.items():
        if counts[key] != want:
            raise A5ConfigError(
                f"{path}: {key} feature count {counts[key]} != {want} -- "
                "this artifacts directory is not the A5 release"
            )

    return {
        "raw": raw,
        "A4_FEATURES": a4,
        "I1_FEATURES": i1,
        "POS_FLAGS": list(POS_FLAGS),
        "A4R_FEATURES": a4r,
        "LGB_FEATURES": lgb,
        "STACKR_FEATURES": stackr,
        "SEEDS": seeds,
        "WEIGHTS": weights,
        "COUNTS": counts,
    }


_DEFAULT = load_a5_config(DEFAULT_ARTIFACTS_DIR)

A4_FEATURES: List[str] = _DEFAULT["A4_FEATURES"]
I1_FEATURES: List[str] = _DEFAULT["I1_FEATURES"]
A4R_FEATURES: List[str] = _DEFAULT["A4R_FEATURES"]
LGB_FEATURES: List[str] = _DEFAULT["LGB_FEATURES"]
STACKR_FEATURES: List[str] = _DEFAULT["STACKR_FEATURES"]
SEEDS: Tuple[int, ...] = _DEFAULT["SEEDS"]
WEIGHTS: Dict[str, float] = _DEFAULT["WEIGHTS"]
COUNTS: Dict[str, int] = _DEFAULT["COUNTS"]
