"""Load the released weights and predict. The shortest path to using Dastan.

    from dastan import a5, predictor
    frame = a5.load()                       # the public frame plus A5's 15 extra inputs
    gw11 = frame[frame["season"].eq("2026-27") & frame["gameweek"].eq(11)]
    xpts = predictor.Dastan().predict_frame(gw11)

The released weights are scored exactly as production scores them (dastan/serving,
copied from production), after every file has been checked against
models/a5/manifest.json. A model that trains correctly but serialises wrongly, or a
file that changed on disk, fails here rather than silently.

Add A5's ownership and price features to the whole frame before filtering it: they are
computed over the rows of each gameweek and the season so far (managers is a running
maximum, a price change is measured from the season's first price), so a frame that
holds one gameweek gives them different values from the ones the models learned on.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from .serving import load_a5_config, score_a5_sequential, verify_manifest

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models" / "a5"
PARTS = {
    "TWR": "TWR", "STACKR": "STACKR", "HURR": "HURR", "A4R": "A4R",
    "p_play": "p_play", "p60": "p60", "p_any": "p_any", "e_minutes": "expected_minutes",
    "xpts_if60": "xpts_if60", "pred_non60": "pred_non60",
    "p_bucket_0": "p_band0", "p_bucket_1": "p_band1", "p_bucket_2": "p_band2", "p_bucket_3": "p_band3",
}


class Dastan:
    """The released model: four members, three seeds each, 111 model files.

    ``missing_policy`` is "nan": missing inputs reach the trees as missing, never as
    zero, exactly as in training.
    """

    missing_policy = "nan"

    def __init__(self, model_dir: Path | str = MODELS, *, verify: bool = True):
        self.dir = Path(model_dir)
        self.manifest = verify_manifest(self.dir) if verify else None
        self.config = load_a5_config(self.dir)
        self.features: list[str] = list(self.config["LGB_FEATURES"])

    def predict_frame(self, df: pd.DataFrame, with_parts: bool = False) -> pd.DataFrame:
        """xPts for every row (one row per player and fixture) of a frame with A5's inputs.

        ``with_parts=True`` also returns the four members, the chance of playing
        (``p_play``), of playing 60 minutes (``p60``), of any appearance (``p_any``),
        ``expected_minutes``, the projection if the player starts (``xpts_if60``) and if
        not (``pred_non60``), and the A4R member's four scoring-band probabilities. They
        are coherent: ``p_any >= p60``, ``60 * p60 <= expected_minutes <= 90 * p_any``,
        and ``p60 * xpts_if60 + (1 - p60) * pred_non60`` equals ``xpts``.
        """
        missing = [c for c in self.features if c not in df.columns]
        if missing:
            hint = (" A5's ownership, price and position inputs are added by "
                    "dastan.a5.add_features (or dastan.a5.load).")
            raise ValueError(f"frame is missing {len(missing)} inputs, e.g. {missing[:5]}.{hint}")
        scores = score_a5_sequential(df, self.dir)
        out = df.copy()
        out["xpts"] = scores["xpts"].to_numpy()
        if with_parts:
            for source, name in PARTS.items():
                out[name] = scores[source].to_numpy()
        return out
