"""A5: its column contract, its integrity checks, its minutes outputs and its features.

Most tests run on synthetic numbers. The few that use the released weights or data say
so; they take seconds, not minutes.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
import unittest.mock
from pathlib import Path

import numpy as np
import pandas as pd

from dastan import a5, artifacts, evaluate
from dastan.serving import (
    A5ConfigError,
    ManifestError,
    companion_outputs,
    load_a5_config,
    verify_manifest,
)

ROOT = Path(__file__).resolve().parent.parent


class ContractTests(unittest.TestCase):
    def test_config_fixes_the_columns_and_their_order(self) -> None:
        config = load_a5_config(a5.MODEL_DIR)
        self.assertEqual(config["COUNTS"], {"base": 392, "i1": 11, "pos": 4, "a4r": 403,
                                            "lgb": 407, "stackr": 409})
        self.assertEqual(config["LGB_FEATURES"], a5.LGB_FEATURES)
        self.assertEqual(config["A4R_FEATURES"], a5.A4R_FEATURES)
        released = json.loads((ROOT / "models" / "feature_cols.json").read_text())
        self.assertEqual(config["A4_FEATURES"], released)
        self.assertEqual(config["SEEDS"], (42, 7, 2026))
        self.assertEqual(sum(config["WEIGHTS"].values()), 1.0)

    def test_release_record_matches_the_files(self) -> None:
        summary = artifacts.verify_release()
        self.assertEqual(summary["model_files"], 111)
        self.assertEqual(summary["features"], 403)
        self.assertEqual(summary["missing_policy"], "nan")

    def _copy(self) -> Path:
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory)
        target = directory / "a5"
        shutil.copytree(a5.MODEL_DIR, target)
        return target

    def test_a_changed_byte_is_refused(self) -> None:
        copy = self._copy()
        victim = copy / "TWR_42.txt"
        victim.write_bytes(victim.read_bytes() + b"\n")
        with self.assertRaisesRegex(ManifestError, "Checksum mismatch for TWR_42.txt"):
            verify_manifest(copy)

    def test_an_extra_or_missing_file_is_refused(self) -> None:
        copy = self._copy()
        (copy / "notes.txt").write_text("x")
        with self.assertRaisesRegex(ManifestError, "Unexpected files"):
            verify_manifest(copy)
        (copy / "notes.txt").unlink()
        (copy / "HURR_7.txt").unlink()
        with self.assertRaisesRegex(ManifestError, "missing file: HURR_7.txt"):
            verify_manifest(copy)

    def test_a_config_with_other_columns_is_refused(self) -> None:
        copy = self._copy()
        config = json.loads((copy / "config.json").read_text())
        config["i1_features"] = config["i1_features"][:-1]
        (copy / "config.json").write_text(json.dumps(config))
        with self.assertRaises(A5ConfigError):
            load_a5_config(copy)


class CompanionTests(unittest.TestCase):
    """p60, p_any, expected minutes and the if-started split are derived, not modelled:
    the derivation must be coherent for every input, tails included."""

    def test_outputs_are_coherent_everywhere(self) -> None:
        rng = np.random.default_rng(7)
        n = 20_000
        tails = [0, 1e-7, 1e-6, 2e-6, 1 - 2e-6, 1 - 1e-6, 1 - 1e-8, 1]
        p_60 = np.concatenate([rng.uniform(0, 1, n - len(tails)), tails])
        p_play = np.clip(p_60 + rng.uniform(-0.2, 0.4, n), 0, 1)
        a5_pred = rng.gamma(1.2, 1.5, n)
        a4r = np.where(rng.uniform(size=n) < 0.1, 0.0, a5_pred * rng.uniform(0.5, 1.5, n))
        if60 = a4r * rng.uniform(1.0, 3.0, n)
        out = companion_outputs(a5=a5_pred, p_play=p_play, p_60=p_60, a4r_total=a4r, a4r_if60=if60)
        p60, p_any, minutes = out["p60"], out["p_any"], out["e_minutes"]
        self.assertTrue(((p60 >= 0) & (p60 <= 1) & (p_any >= p60) & (p_any <= 1)).all())
        self.assertTrue(((minutes >= 60 * p60 - 1e-9) & (minutes <= 90 * p_any + 1e-9)).all())
        recomposed = p60 * out["xpts_if60"] + (1 - p60) * out["pred_non60"]
        self.assertLessEqual(float(np.abs(recomposed - a5_pred).max()), 1e-7)
        self.assertTrue((out["xpts_if60"] >= a5_pred - 1e-9).all())
        self.assertTrue((out["pred_non60"] >= 0).all())
        self.assertTrue((out["xpts_if60"] <= np.maximum(25.0, a5_pred) + 1e-9).all())

    def test_tails_are_snapped_exactly(self) -> None:
        out = companion_outputs(a5=np.array([3.0, 2.0]), p_play=np.array([1.0, 0.5]),
                                p_60=np.array([1 - 1e-7, 1e-7]), a4r_total=np.array([3.0, 2.0]),
                                a4r_if60=np.array([4.0, 5.0]))
        self.assertEqual(out["p60"].tolist(), [1.0, 0.0])
        self.assertEqual(out["xpts_if60"][0], 3.0)
        self.assertEqual(out["pred_non60"].tolist(), [0.0, 2.0])


class FeatureTests(unittest.TestCase):
    def _league(self) -> pd.DataFrame:
        rows = []
        for gw in (1, 2, 3):
            for player in range(6):
                if gw == 2 and player >= 3:
                    continue                     # a blank gameweek lists fewer players
                rows.append({"season": "2025-26", "gameweek": gw, "fixture": 100 + gw * 10 + player % 2,
                             "fpl_code": player, "position": ["GKP", "DEF", "MID", "FWD", "MID", "DEF"][player],
                             "is_home_num": player % 2, "us_opponent": f"T{(player + 1) % 2}",
                             "selected": 1000 * (player + 1) * gw, "transfers_balance": 50 * (player - 2) * gw,
                             "value": 50 + player + gw})
        return pd.DataFrame(rows)

    def test_features_use_nothing_from_later_rows(self) -> None:
        league = self._league()
        full = a5.add_features(league)
        early = a5.add_features(league[league["gameweek"] <= 2])
        merged = full.merge(early, on=["season", "gameweek", "fpl_code", "fixture"], suffixes=("", "_early"))
        for column in a5.I1 + a5.POS_FLAGS:
            np.testing.assert_allclose(merged[column], merged[f"{column}_early"], equal_nan=True,
                                       err_msg=column)

    def test_managers_is_a_running_maximum_and_price_change_starts_at_zero(self) -> None:
        full = a5.add_features(self._league())
        managers = full.groupby("gameweek").apply(
            lambda g: (g["selected"] / g["i1_own"]).iloc[0], include_groups=False)
        self.assertEqual(managers.tolist(), sorted(managers.tolist()))   # never falls in the blank week
        self.assertTrue((full[full["gameweek"].eq(1)]["i1_val_chg"] == 0).all())


class PredictorTests(unittest.TestCase):
    def test_a_frame_without_a5_inputs_is_refused_with_a_hint(self) -> None:
        from dastan.predictor import Dastan
        frame = pd.DataFrame({"position": ["MID"], **{c: [0.0] for c in a5.A4_FEATURES}})
        with self.assertRaisesRegex(ValueError, "add_features"):
            Dastan().predict_frame(frame)

    def test_missing_values_reach_the_trees_as_missing(self) -> None:
        """Released weights, 200 real rows: zero-filling the gaps must change the answer."""
        from dastan.predictor import Dastan
        frame = a5.load()
        rows = frame[frame["season"].eq("2026-27") & frame["gameweek"].eq(11)].head(200)
        self.assertTrue(rows[a5.A4R_FEATURES].isna().any().any())
        model = Dastan()
        kept = model.predict_frame(rows)["xpts"].to_numpy()
        filled = rows.copy()
        filled[a5.A4R_FEATURES] = filled[a5.A4R_FEATURES].fillna(0.0)
        zeroed = model.predict_frame(filled)["xpts"].to_numpy()
        self.assertGreater(float(np.abs(kept - zeroed).max()), 0.0)


class TrainingTests(unittest.TestCase):
    def test_training_refuses_to_overwrite_the_release(self) -> None:
        from dastan import train
        with unittest.mock.patch("sys.argv", ["train", "--out", str(a5.MODEL_DIR)]):
            with self.assertRaisesRegex(SystemExit, "refusing to overwrite"):
                train.main()

    def test_walk_forward_blocks_never_train_on_their_window_or_later(self) -> None:
        league = pd.DataFrame([{"season": season, "gameweek": gw}
                               for season in ("2023-24", "2024-25", "2025-26") for gw in range(1, 39)])
        for label, season, tmax, test_gws, es, _ in evaluate.BLOCKS[:5]:
            _, train, early = evaluate.block_split(league, season, tmax, es)
            for part in (train, early):
                self.assertFalse((part["season"] > season).any(), label)
                same = part[part["season"].eq(season)]
                self.assertTrue((same["gameweek"] < test_gws[0]).all(), label)
            self.assertTrue(early["gameweek"].between(*es).all(), label)


if __name__ == "__main__":
    unittest.main()
