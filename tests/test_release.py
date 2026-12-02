from __future__ import annotations

import json
import unittest
from unittest.mock import patch

import numpy as np

from dastan import artifacts, mappings, seasons


class SeasonPlanTests(unittest.TestCase):
    def test_published_plan_is_the_midseason_release(self) -> None:
        plan = seasons.published_plan()
        self.assertEqual(plan.mode, "midseason")
        self.assertEqual(plan.data_season, "2026-27")
        self.assertEqual(plan.available_through_gw, 11)
        self.assertEqual(plan.train_max_gw, 3)
        self.assertEqual(plan.holdout, (4, 11))
        self.assertEqual(plan.target_season, "2026-27")
        self.assertEqual(plan.expected_rows, 170_308)
        self.assertEqual(plan.seasons[-1], "2026-27")

    def test_annual_plan_still_targets_the_following_season(self) -> None:
        plan = seasons.make_plan("annual")
        self.assertEqual(plan.data_season, "2025-26")
        self.assertEqual(plan.holdout, (31, 38))
        self.assertEqual(plan.target_season, "2026-27")

    def test_midseason_holdout_can_start_earlier_than_four_gameweeks(self) -> None:
        plan = seasons.make_plan("midseason", season="2026-27", through_gw=11, holdout_start=4)
        self.assertEqual((plan.train_max_gw, plan.holdout), (3, (4, 11)))
        default = seasons.make_plan("midseason", season="2026-27", through_gw=11)
        self.assertEqual(default.holdout, (8, 11))
        with self.assertRaises(ValueError):
            seasons.make_plan("midseason", season="2026-27", through_gw=11, holdout_start=12)

    def test_midseason_plan_is_derived_without_python_edits(self) -> None:
        plan = seasons.make_plan("midseason", season="2026-27", through_gw=19)
        self.assertEqual(plan.train_max_gw, 15)
        self.assertEqual(plan.holdout, (16, 19))
        self.assertEqual(plan.target_season, "2026-27")
        self.assertEqual(plan.seasons[-1], "2026-27")

    def test_midseason_rejects_non_successor(self) -> None:
        with self.assertRaisesRegex(ValueError, "immediate successor"):
            seasons.make_plan("midseason", season="2027-28", through_gw=19)


class ArtifactContractTests(unittest.TestCase):
    def test_release_record_binds_the_a5_directory_and_the_retraining_files(self) -> None:
        summary = artifacts.verify_release()
        self.assertEqual(summary["architecture"], "a5")
        self.assertEqual(summary["files"], 113)
        self.assertEqual(summary["model_files"], 111)
        self.assertEqual(summary["features"], 403)
        self.assertEqual(summary["lgb_features"], 407)
        self.assertEqual(summary["missing_policy"], "nan")
        record = json.loads(artifacts.RELEASE.read_text(encoding="utf-8"))
        self.assertEqual(record["production_source"]["artifact_directory"],
                         "python/ml/model/artifacts/dastan_a5")
        self.assertEqual(set(record["retraining_files"]), set(artifacts.RETRAINING_FILES))

    def test_production_commit_requires_full_sha(self) -> None:
        self.assertEqual(artifacts.validate_production_commit("a" * 40), "a" * 40)
        with self.assertRaisesRegex(RuntimeError, "40-character SHA"):
            artifacts.validate_production_commit("a" * 12)


class NewSeasonMappingTests(unittest.TestCase):
    def test_new_season_assignments_derive_from_operational_release(self) -> None:
        with patch.object(mappings, "assert_operational_clubs_ready"):
            assignments = mappings.assignments_for_seasons(["2025-26", "2026-27"])
        current = assignments[assignments["season"].eq("2026-27")]
        published_current = mappings.load_current()
        mapped_current = published_current[
            published_current["understat_id"].notna()
        ]
        self.assertEqual(
            set(current["fpl_code"].astype(int)),
            set(mapped_current["fpl_code"].astype(int)),
        )
        self.assertTrue(current["first_gameweek"].eq(1).all())
        self.assertTrue(current["last_gameweek"].eq(38).all())
        self.assertFalse(current["fpl_code"].duplicated().any())


if __name__ == "__main__":
    unittest.main()
