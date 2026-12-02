from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from dastan.benchmark_baselines import BASELINES, available_rows, return_bucket
from dastan.benchmark_openfpl import (
    _eligible,
    _paired_bootstrap,
    _return_band_errors,
)
from dastan.metrics import score

ROOT = Path(__file__).resolve().parent.parent


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def metric_frame() -> pd.DataFrame:
    rows = []
    for gameweek in (1, 2):
        for player in range(25):
            actual = float((player * 3 + gameweek) % 11)
            rows.append(
                {
                    "season": "2025-26",
                    "gameweek": gameweek,
                    "fpl_code": gameweek * 100 + player,
                    "minutes": 90,
                    "actual": actual,
                    "dastan": actual * 0.8 + player / 100,
                    "openfpl": actual * 0.6 - player / 100,
                }
            )
    return pd.DataFrame(rows)


class MetricCoverageTests(unittest.TestCase):
    def test_one_missing_baseline_value_does_not_discard_its_gameweek(self) -> None:
        frame = metric_frame()
        frame.loc[0, "dastan"] = np.nan

        result = score(frame, "dastan")

        self.assertEqual(result["gameweeks"], 2)
        self.assertEqual(result["rows"], 49)

    def test_missing_sentinel_is_exact_and_negative_forecasts_remain_valid(self) -> None:
        frame = pd.DataFrame({"ep_next": [-1.0, -1.5, 0.0, np.nan, np.inf]})

        eligible = _eligible(frame, "ep_next", missing_value=-1.0)

        self.assertEqual(eligible["ep_next"].tolist(), [-1.5, 0.0])


class OpenFplProtocolTests(unittest.TestCase):
    def test_return_bands_are_mutually_exclusive_and_exhaustive(self) -> None:
        frame = pd.DataFrame(
            {
                "season": ["2025-26"] * 4,
                "gameweek": [1] * 4,
                "fpl_code": [1, 2, 3, 4],
                "minutes": [0, 45, 90, 90],
                # A retrospective -1 on a zero-minute row exists in the released
                # benchmark. Participation, not a perfect-zero assumption, defines
                # OpenFPL's non-player band here.
                "actual": [-1, 2, 4, 8],
                "dastan": [0.2, 1.4, 3.2, 5.0],
                "openfpl": [0.4, 1.6, 2.8, 4.5],
            }
        )

        report = _return_band_errors(frame, ("dastan", "openfpl"))

        self.assertEqual({band: value["rows"] for band, value in report.items()}, {
            "zeros": 1,
            "blanks": 1,
            "tickers": 1,
            "haulers": 1,
        })

    def test_bootstrap_is_paired_by_gameweek_and_deterministic(self) -> None:
        frame = metric_frame()

        first = _paired_bootstrap(
            frame, "dastan", "openfpl", "all", samples=500, seed=7
        )
        second = _paired_bootstrap(
            frame, "dastan", "openfpl", "all", samples=500, seed=7
        )

        self.assertEqual(first, second)
        self.assertEqual(first["gameweeks"], 2)
        self.assertLessEqual(first["obj"]["lower"], first["obj"]["delta"])
        self.assertGreaterEqual(first["obj"]["upper"], first["obj"]["delta"])

    def test_published_report_is_paired_and_bound_to_release_inputs(self) -> None:
        report = json.loads((ROOT / "docs" / "openfpl_benchmark.json").read_text())

        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["model"]["architecture"], "a5")
        self.assertEqual(report["model"]["features"], 403)
        self.assertEqual(report["model"]["missing_policy"], "nan")
        self.assertEqual(report["model"]["seeds"], [42, 7, 2026])
        self.assertEqual(report["regime"]["fixture_rows"], 18_173)
        self.assertEqual(report["regime"]["player_gameweeks"], 18_173)
        self.assertEqual(report["paired_baselines"]["fpl_ep_next"]["gameweeks"], 24)

        provenance = report["provenance"]
        self.assertEqual(
            provenance["openfpl_predictions"]["sha256"],
            sha256(ROOT / provenance["openfpl_predictions"]["path"]),
        )
        self.assertEqual(
            provenance["openfpl_row_keys"]["sha256"],
            sha256(ROOT / provenance["openfpl_row_keys"]["path"]),
        )
        self.assertEqual(
            provenance["data_release_manifest_sha256"],
            sha256(ROOT / "data" / "release_manifest.json"),
        )
        self.assertEqual(
            provenance["model_artifact_manifest_sha256"],
            sha256(ROOT / "models" / "a5" / "manifest.json"),
        )
        self.assertEqual(
            provenance["predictions"]["sha256"],
            sha256(ROOT / provenance["predictions"]["path"]),
        )
        for source in provenance["code"].values():
            self.assertEqual(source["sha256"], sha256(ROOT / source["path"]))
        self.assertTrue(any("confirmation season" in line for line in report["limitations"]))


class WalkForwardReportTests(unittest.TestCase):
    def test_published_report_uses_the_release_contract_and_says_what_each_block_is(self) -> None:
        report = json.loads((ROOT / "docs" / "evaluation.json").read_text())

        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["benchmark_id"], "dastan-walk-forward-a5")
        self.assertEqual(report["model"]["features"], 403)
        self.assertEqual(report["model"]["seeds"], [42, 7, 2026])
        self.assertEqual(report["model"]["missing_policy"], "nan")
        self.assertEqual(report["model"]["headline_arm"], "a5")
        self.assertEqual(set(report["model"]["members"]), {"TWR", "STACKR", "HURR", "A4R"})

        tags = {label: block["tag"] for label, block in report["blocks"].items()}
        self.assertEqual(tags, {
            "2024-25 GW15-22": "development", "2024-25 GW23-30": "development",
            "2024-25 GW31-38": "development", "2025-26 GW23-30": "confirmation",
            "2025-26 GW31-38": "confirmation", "2026-27 GW8-11": "recheck",
        })
        self.assertEqual(set(report["tags"]), {"development", "confirmation", "recheck"})
        self.assertIn("not a sealed test", report["tags"]["development"])

        development = [block for block in report["blocks"].values() if block["tag"] == "development"]
        for block in development:
            self.assertEqual(set(block["arms"]), {"a5", "v12"})
        self.assertEqual(sum(block["test_rows"] for block in development), 17_986)
        self.assertEqual(sum(block["player_gameweeks"] for block in development), 17_622)
        self.assertEqual(
            sum(block["paired_baselines"]["FPL ep_next"]["rows"] for block in development), 17_307)
        self.assertTrue(all(
            block["paired_baselines"]["rolling-5 points"]["baseline"]["all"]["gameweeks"] == 8
            for block in development))
        self.assertEqual(set(report["previous_release"]["blocks"]),
                         {"2024-25 GW15-22", "2024-25 GW23-30", "2024-25 GW31-38"})

        provenance = report["provenance"]
        for source in [provenance["predictions"], provenance["carried"], *provenance["code"].values()]:
            self.assertEqual(source["sha256"], sha256(ROOT / source["path"]))

    def test_human_readable_accuracy_numbers_match_the_reports(self) -> None:
        accuracy = (ROOT / "docs" / "ACCURACY.md").read_text()
        readme = (ROOT / "README.md").read_text()
        baselines = json.loads((ROOT / "docs" / "baseline_benchmark.json").read_text())
        openfpl = json.loads((ROOT / "docs" / "openfpl_benchmark.json").read_text())
        evaluation = json.loads((ROOT / "docs" / "evaluation.json").read_text())

        def f4(value: float) -> str:
            return f"{value:.4f}"

        def f3(value: float) -> str:
            return f"{value:.3f}"

        headline = baselines["headline"]
        ep_all = baselines["comparisons"]["FPL ep_next"]["results"]["all"]
        ep_starters = baselines["comparisons"]["FPL ep_next"]["results"]["starters"]
        check = baselines["ep_next_feature_check"]["without_ep_next_vs_fpl"]["results"]["all"]
        primary = openfpl["primary"]["results"]
        bands = openfpl["return_bands"]["overall"]
        expected = {
            # development headline, 2024-25 GW15-38
            f4(headline["all"]["obj"]): "development headline, all players",
            f4(headline["starters"]["obj"]): "development headline, starters",
            f3(headline["all"]["mae"]): "development headline MAE",
            # paired comparison with FPL ep_next
            f4(ep_all["dastan"]["obj"]): "paired ep_next, Dastan",
            f4(ep_all["baseline"]["obj"]): "paired ep_next, FPL",
            f4(ep_all["advantage"]["objective"]): "paired ep_next advantage",
            f4(ep_starters["dastan"]["obj"]): "paired ep_next starters, Dastan",
            f4(ep_starters["baseline"]["obj"]): "paired ep_next starters, FPL",
            # the retrain without ep_next
            f4(check["dastan_without_ep_next"]["obj"]): "no-ep_next arm",
            # OpenFPL regime
            f4(primary["dastan"]["all"]["obj"]): "OpenFPL regime, Dastan",
            f4(primary["openfpl"]["all"]["obj"]): "OpenFPL regime, OpenFPL",
            f4(primary["dastan"]["starters"]["obj"]): "OpenFPL regime starters, Dastan",
            f4(primary["openfpl"]["starters"]["obj"]): "OpenFPL regime starters, OpenFPL",
            f3(primary["dastan"]["all"]["mae"]): "OpenFPL regime MAE, Dastan",
            f3(primary["openfpl"]["all"]["mae"]): "OpenFPL regime MAE, OpenFPL",
            f3(bands["haulers"]["results"]["dastan"]["rmse"]): "haulers RMSE, Dastan",
            f3(bands["haulers"]["results"]["openfpl"]["rmse"]): "haulers RMSE, OpenFPL",
            # minutes
            f4(baselines["minutes_gate"]["auc"]): "60-minute AUC",
            f4(baselines["minutes_gate"]["brier"]): "60-minute Brier",
        }
        for block, report in evaluation["blocks"].items():
            expected[f4(report["arms"]["a5"]["all"]["obj"])] = f"{block}, all players"
        for number, what in expected.items():
            self.assertIn(number, accuracy, f"{what} ({number}) missing from docs/ACCURACY.md")
        for number, what in list(expected.items())[:19]:
            self.assertIn(number, readme, f"{what} ({number}) missing from README.md")

        # the starters difference against OpenFPL must stay described as too small to call
        # for as long as its paired interval includes zero
        starters = openfpl["primary"]["paired_gameweek_bootstrap"]["starters"]["obj"]
        self.assertLess(starters["lower"], 0.0)
        self.assertGreater(starters["upper"], 0.0)
        self.assertIn("too small to call", accuracy)
        self.assertIn("too small to call", readme)

        # numbers from an earlier model that must not reappear as current, after checking
        # that none of them is a legitimate number in the current reports
        stale = ("0.6117", "0.6124", "0.5560", "0.5641", "0.6072", "0.5602", "0.0558", "0.0803", "0.0516")
        reports = "".join(
            path.read_text()
            for path in (ROOT / "docs" / "evaluation.json", ROOT / "docs" / "baseline_benchmark.json",
                         ROOT / "docs" / "openfpl_benchmark.json", ROOT / "docs" / "BASELINES.md")
        )
        for number in stale:
            self.assertNotIn(number, reports, f"{number} is a current report number; drop it from the stale list")
            self.assertNotIn(number, accuracy)
            self.assertNotIn(number, readme)


class RetainedBaselineReportTests(unittest.TestCase):
    def test_ep_next_sentinel_does_not_drop_real_negative_forecasts(self) -> None:
        frame = pd.DataFrame(
            {
                "ep_next": [-1.0, -1.5, 0.0, np.nan],
                "player_fpl_points_1": [-1.0, np.nan, 2.0, 3.0],
            }
        )

        ep_next = available_rows(frame, BASELINES[0])
        recent_points = available_rows(frame, BASELINES[1])

        self.assertEqual(ep_next.index.tolist(), [1, 2])
        self.assertEqual(recent_points.index.tolist(), [0, 2, 3])

    def test_return_buckets_follow_openfpl_participation_definition(self) -> None:
        frame = pd.DataFrame(
            {
                "minutes": [0, 90, 90, 90],
                "actual": [-1, 2, 4, 5],
            }
        )

        self.assertEqual(
            return_bucket(frame).tolist(),
            ["zeros", "blanks", "tickers", "haulers"],
        )

    def test_retained_predictions_and_published_comparison_are_paired(self) -> None:
        report = json.loads((ROOT / "docs" / "baseline_benchmark.json").read_text())
        predictions = pd.read_parquet(ROOT / "docs" / "walkforward_predictions.parquet")

        self.assertEqual(report["schema_version"], 2)
        self.assertEqual(report["protocol"]["seeds"], [42, 7, 2026])
        self.assertEqual(report["protocol"]["player_gameweeks"], 17_622)
        self.assertEqual(len(predictions), 17_622)
        self.assertFalse(
            predictions.duplicated(["season", "gameweek", "fpl_code"]).any()
        )
        self.assertIn("dastan_without_ep_next", predictions)
        self.assertEqual(
            set(report["comparisons"]), {"FPL ep_next", "Last appearance points",
                                         "Last-5 appearance mean", "Price"}
        )

        comparison = report["comparisons"]["FPL ep_next"]
        self.assertEqual(comparison["coverage"]["rows"], 17_307)
        for cohort in ("all", "starters"):
            results = comparison["results"][cohort]
            self.assertEqual(results["dastan"]["rows"], results["baseline"]["rows"])

        no_ep = report["ep_next_feature_check"]["without_ep_next_vs_fpl"]
        self.assertEqual(no_ep["coverage"]["rows"], 17_307)


if __name__ == "__main__":
    unittest.main()
