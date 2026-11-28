"""A4 features, missing-value policy and the repairs to release features.

Everything here runs on a small synthetic league (see a4_synthetic.py), so the arithmetic
is checked without the released data.
"""
from __future__ import annotations

import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from dastan import data, model
from dastan.rebuild import features as rebuild_features
from dastan.rebuild import v14_features as v14
from dastan.rebuild import v14_frame

from .a4_synthetic import SEASONS, TEAMS, build_league

ROOT = Path(__file__).resolve().parent.parent
DATA_COLS = [c for c in v14.V14_COLUMNS if c not in v14.V14_FAMILIES["fixes_flags"]]


def matches(n=60, seed=0, start="2025-01-01") -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        home, away = rng.choice(TEAMS, 2, replace=False)
        kickoff = pd.Timestamp(start, tz="UTC") + pd.Timedelta(days=3 * i)
        rows.append({"team": home, "opp": away, "kickoff": kickoff, "is_home_num": 1,
                     "xg_for": rng.gamma(4, 0.4)})
        rows.append({"team": away, "opp": home, "kickoff": kickoff, "is_home_num": 0,
                     "xg_for": rng.gamma(4, 0.3)})
    return pd.DataFrame(rows)


class ContractTests(unittest.TestCase):
    def test_feature_contract_is_106_unique_columns(self) -> None:
        self.assertEqual(len(v14.V14_COLUMNS), 106)
        self.assertEqual(len(set(v14.V14_COLUMNS)), 106)
        self.assertEqual(
            {k: len(v) for k, v in v14.V14_FAMILIES.items()},
            {"fixes_flags": 4, "ratings_understat": 10, "ratings_fplxg": 10,
             "understat_coverage": 2, "per90_understat": 18, "shares_understat": 4,
             "fplxg_player": 15, "fplxg_per90": 9, "fplxg_shares": 4, "fplxg_team": 10,
             "fplxg_opponent": 10, "structural_understat": 5, "structural_fplxg": 5},
        )

    def test_released_feature_list_is_the_286_then_the_106(self) -> None:
        features = json.loads((ROOT / "models" / "feature_cols.json").read_text())
        self.assertEqual(len(features), 392)
        self.assertEqual(features[286:], v14.V14_COLUMNS)
        self.assertFalse(set(features[:286]) & set(v14.V14_COLUMNS))

    def test_frame_plus_snapshot_columns_cover_every_shipped_feature(self) -> None:
        frame_columns = set(pd.read_parquet(data.FRAME).columns)
        joined = {"sig_status_risk", "sig_chance_playing", "sig_has_news", "ep_next",
                  "ar_ep_next", *v14.V14_FAMILIES["fixes_flags"]}
        for column in json.loads((ROOT / "models" / "feature_cols.json").read_text()):
            self.assertIn(column, frame_columns | joined, column)

    def test_poisson_pmf_matches_scipy(self) -> None:
        mu = np.array([0.05, 0.8, 1.45, 3.2, 6.0])
        reference = np.stack([stats.poisson.pmf(np.arange(11), m) for m in mu])
        self.assertLess(np.abs(v14._poisson_pmf(mu) - reference).max(), 1e-13)


class RatingTests(unittest.TestCase):
    def test_rating_fit_refuses_future_matches_and_ignores_them_when_filtered(self) -> None:
        m = matches()
        asof = m.kickoff.iloc[40]
        with self.assertRaises(AssertionError):
            v14.fit_ratings(m, asof)
        past = m[m.kickoff < asof]
        first = v14.fit_ratings(past, asof)
        changed = m.copy()
        changed.loc[changed.kickoff >= asof, "xg_for"] = 99.0
        second = v14.fit_ratings(changed[changed.kickoff < asof], asof)
        self.assertEqual(first[:2], second[:2])
        self.assertEqual(first[2:], second[2:])

    def test_ratings_are_normalised_and_strong_attacks_rank_first(self) -> None:
        m = matches(n=400, seed=3)
        m.loc[m.team == "Ajax", "xg_for"] *= 2.0
        att, _, mu_home, mu_away = v14.fit_ratings(m, m.kickoff.max() + pd.Timedelta(days=1))
        self.assertAlmostEqual(float(np.exp(np.mean(np.log(list(att.values()))))), 1.0, places=9)
        self.assertEqual(max(att, key=att.get), "Ajax")
        self.assertGreater(mu_home, mu_away)

    def test_match_probabilities_are_coherent_and_use_only_earlier_matches(self) -> None:
        m = matches(n=80, seed=5)
        fixtures = pd.DataFrame({
            "season": ["s"] * 2, "gameweek": [1, 1], "fixture": [1, 1], "is_home_num": [1, 0],
            "team": ["Ajax", "Brent"], "opp": ["Brent", "Ajax"],
            "deadline": [m.kickoff.iloc[50]] * 2})
        out = v14.rating_features(fixtures, m, "rt_")
        self.assertTrue(((out.rt_p_cs > 0) & (out.rt_p_cs < 1)).all())
        home, away = out.iloc[0], out.iloc[1]
        self.assertTrue(0 < home.rt_p_win < 1 and 0 < away.rt_p_win < 1)
        self.assertLess(home.rt_p_win + away.rt_p_win, 1.0)
        later = m.copy()
        later.loc[later.kickoff >= fixtures.deadline.iat[0], "xg_for"] = 50.0
        pd.testing.assert_frame_equal(out, v14.rating_features(fixtures, later, "rt_"))

    def test_fpl_xg_ratings_are_unknown_without_history_but_understat_ratings_are_neutral(self) -> None:
        m = matches(n=4)
        fixtures = pd.DataFrame({
            "season": ["s"], "gameweek": [1], "fixture": [1], "is_home_num": [1], "team": ["Ajax"],
            "opp": ["Brent"], "deadline": [m.kickoff.max() + pd.Timedelta(days=1)]})
        self.assertTrue(v14.rating_features(fixtures, m, "rt_fx_").empty)
        self.assertEqual(len(v14.rating_features(fixtures, m, "rt_")), 1)


class FplXgSourceTests(unittest.TestCase):
    def test_league_wide_zero_weeks_are_missing_not_zero(self) -> None:
        per_side = pd.DataFrame({
            "season": ["2022-23"] * 4, "gameweek": [1, 1, 20, 20], "fixture": [1, 1, 2, 2],
            "is_home_num": [1, 0, 1, 0], "xg": [0.0, 0.0, 1.4, 0.0]})
        self.assertEqual(v14.fpl_xg_blank_keys(per_side), {("2022-23", 1)})
        table = v14.fpl_team_xg_table(per_side)
        self.assertTrue(table.loc[table.gameweek == 1, "xg"].isna().all())
        self.assertEqual(table.loc[(table.gameweek == 20) & (table.is_home_num == 0), "xg"].iat[0], 0.0)

    def test_player_windows_skip_blank_weeks(self) -> None:
        players = pd.DataFrame({
            "fpl_code": [1, 1, 1], "season": ["2021-22", "2022-23", "2022-23"],
            "gameweek": [5, 2, 20], "fixture": [1, 2, 3], "is_home_num": [1, 1, 0],
            "kickoff_time": pd.to_datetime(["2021-09-01", "2022-08-20", "2023-01-01"], utc=True),
            "minutes": [90, 90, 60], "expected_goals": [0.3, 0.0, 0.5],
            "expected_assists": [0.1, 0.0, 0.2]})
        matches_ = v14.fpl_player_matches(players, {("2022-23", 2)})
        self.assertEqual(list(matches_.season.unique()), ["2022-23"])
        self.assertTrue(math.isnan(matches_.expected_goals.iloc[0]))
        self.assertTrue(math.isnan(matches_.min_valid.iloc[0]))
        self.assertEqual(matches_.min_valid.iloc[1], 60)
        rolled = v14.fpl_player_rolling(matches_)
        self.assertAlmostEqual(rolled["fx_xg_5"].iloc[-1], 0.5)
        self.assertEqual(rolled["fx_nvalid_5"].iloc[-1], 1)


class ShareAndFlagTests(unittest.TestCase):
    def test_share_shrinks_towards_the_position_prior_and_keeps_unknown_unknown(self) -> None:
        pos = pd.Series(["FWD"] * 3)
        player = pd.Series([2.0, 0.0, np.nan])
        team = pd.Series([2.0] * 3)
        minutes = pd.Series([90.0] * 3)
        share = v14.apply_share(pos, player, team, minutes, pd.Series([38] * 3), 38, {"FWD": 0.3})
        self.assertTrue(0.3 < share.iat[0] < 1.0 and 0.0 < share.iat[1] < 0.3)
        self.assertTrue(math.isnan(share.iat[2]))
        none = v14.apply_share(pos, player, team, minutes, pd.Series([0] * 3), 38, {"FWD": 0.3})
        self.assertAlmostEqual(none.iat[0], 0.3)
        nan_team = pd.Series([np.nan] * 3)
        self.assertTrue(math.isnan(
            v14.apply_share(pos, player, nan_team, minutes, pd.Series([38] * 3), 38, {"FWD": 0.3}).iat[0]))
        self.assertAlmostEqual(v14.apply_share(
            pos, player, nan_team, minutes, pd.Series([38] * 3), 38, {"FWD": 0.3},
            team_required=False).iat[0], 0.3)

    def test_snapshot_flags_separate_missing_from_sentinels(self) -> None:
        index = range(5)
        flags = v14.snapshot_flags(
            pd.Series([2.0, -1.0, -1.0, 0.0, -1.0], index=index),
            pd.Series([True, True, False, True, False], index=index),
            pd.Series([75.0, -1.0, -1.0, -1.0, -1.0], index=index),
            pd.Series([1.0, 0.0, 0.0, 3.0, -1.0], index=index),
            pd.Series([True, True, True, True, False], index=index))
        self.assertEqual(flags.snap_ep_missing.tolist(), [0, 0, 1, 0, 1])
        self.assertEqual(flags.ep_next_clean.iloc[1], -1.0)        # a genuine -1.0 survives
        self.assertTrue(math.isnan(flags.ep_next_clean.iloc[2]))
        self.assertEqual(flags.snap_sig_missing.tolist(), [0, 0, 0, 0, 1])
        self.assertEqual(flags.sig_chance_playing_clean.iloc[0], 75.0)
        self.assertEqual(flags.sig_chance_playing_clean.iloc[1], 100.0)   # silent and available
        self.assertEqual(flags.sig_chance_playing_clean.iloc[3], -1.0)    # silent but flagged
        self.assertTrue(math.isnan(flags.sig_chance_playing_clean.iloc[4]))

    def test_priors_match_flags_drift(self) -> None:
        self.assertEqual(v14.priors_match(v14.PRIORS), [])
        drifted = {**v14.PRIORS, "us_calib": {
            "goal": {**v14.PRIORS["us_calib"]["goal"], "DEF": 0.9},
            "ast": v14.PRIORS["us_calib"]["ast"]}}
        self.assertEqual(v14.priors_match(drifted), ["us_calib.goal.DEF"])


class RepairTests(unittest.TestCase):
    def test_blank_starts_flags_only_all_zero_gameweeks(self) -> None:
        frame = pd.DataFrame({
            "season": ["2022-23"] * 4 + ["2023-24"] * 2 + ["2020-21"] * 2,
            "gameweek": [1, 1, 20, 20, 1, 1, 1, 1],
            "starts": [0, 0, 1, 0, 0, 1, np.nan, np.nan]})
        self.assertEqual(v14.blank_starts_gameweeks(frame).tolist(),
                         [True, True, False, False, False, False, False, False])

    def test_pre_defcon_opponent_windows_become_missing(self) -> None:
        frame = pd.DataFrame({"season": ["2024-25", "2025-26", "2025-26", "2025-26"],
                              "gameweek": [10, 1, 1, 2]})
        for column in v14.AR_OPP:
            frame[column] = [0.0, 0.0, 0.0, 12.0]
        out = v14.mask_pre_defcon_opponent_windows(frame.copy())
        self.assertTrue(out[v14.AR_OPP].isna().iloc[:3].all().all())
        self.assertTrue(out[v14.AR_OPP].iloc[3].eq(12.0).all())

    def test_uncollected_understat_matches_stay_missing_through_the_fill(self) -> None:
        frame = pd.DataFrame({
            "minutes": [90, 90, 0], "us_xG": [0.4, np.nan, np.nan], "us_shots": [2.0, np.nan, np.nan]})
        mask = rebuild_features.understat_uncollected_mask(frame)
        self.assertEqual(mask.us_xG.tolist(), [False, True, False])   # a non-player has no row
        filled = frame.fillna(0.0)
        restored = rebuild_features.restore_uncollected_understat(filled, mask)
        self.assertTrue(math.isnan(restored.us_xG.iat[1]))
        self.assertEqual(restored.us_xG.iat[2], 0.0)

    def test_us_player_missing_5_counts_earlier_matches_only(self) -> None:
        kickoffs = pd.date_range("2026-09-01", periods=7, freq="7D", tz="UTC")
        frame = pd.DataFrame({
            "player_uid": ["a"] * 7 + ["b"], "kickoff_time": list(kickoffs) + [kickoffs[0]],
            "us_missing": [1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]})
        frame["kickoff_time"] = pd.to_datetime(frame.kickoff_time, utc=True)
        out = v14.us_player_missing_5(frame)
        self.assertTrue(math.isnan(out.iloc[0]))
        self.assertEqual(out.iloc[3], 2.0)
        self.assertEqual(out.iloc[6], 2.0)
        self.assertTrue(math.isnan(out.iloc[7]))

    def test_promoted_clubs_resolve_to_their_understat_names(self) -> None:
        self.assertEqual(rebuild_features.fpl_to_understat("Coventry City"), "Coventry")
        self.assertEqual(rebuild_features.fpl_to_understat("Hull City"), "Hull")
        self.assertEqual(rebuild_features.fpl_to_understat("Ipswich Town"), "Ipswich")
        self.assertEqual(rebuild_features.fpl_to_understat("Man City"), "Manchester City")

    def test_team_state_is_as_of_the_deadline_and_uses_fpl_scores_in_an_understat_gap(self) -> None:
        kickoffs = [pd.Timestamp("2026-09-12T14:00Z"), pd.Timestamp("2026-09-19T14:00Z"),
                    pd.Timestamp("2026-09-26T14:00Z")]
        rows = []
        for i, (home, away) in enumerate([("A", "B"), ("B", "A"), ("A", "B")]):
            for side, (team, opp) in enumerate([(home, away), (away, home)]):
                rows.append({"season": "2026-27", "gameweek": i + 1, "fixture": i + 1,
                             "is_home_num": 1 - side, "team": team, "opp": opp, "kickoff": kickoffs[i]})
        sides = v14.add_deadlines(pd.DataFrame(rows))
        understat = pd.DataFrame({
            "season": ["2026-27"] * 2, "match_date": pd.to_datetime(["2026-09-12"] * 2, utc=True),
            "understat_team": ["A", "B"], "is_home": [True, False], "scored": [2, 0], "missed": [0, 2],
            "xg": [1.9, 0.4], "xga": [0.4, 1.9], "pts": [3.0, 0.0]})
        fpl = pd.DataFrame({"season": ["2026-27"] * 3, "fixture": [1, 2, 3],
                            "team_h_score": [2, 1, np.nan], "team_a_score": [0, 1, np.nan]})
        state = v14.deadline_team_state(v14.attach_understat(sides, understat), fpl)
        final = state[(state.gameweek == 3) & (state.is_home_num == 1)].iloc[0]
        self.assertAlmostEqual(final.team_xg_5, 1.9)               # GW2 has no Understat row: skipped
        self.assertAlmostEqual(final.team_goals_scored_5, (2 + 1) / 2)   # but FPL's score counts
        self.assertIn(final.status_league_rank, (1, 2))
        first = state[(state.gameweek == 1) & (state.is_home_num == 1)].iloc[0]
        self.assertTrue(math.isnan(first.team_xg_5) and math.isnan(first.opp_xg_5))


class SyntheticLeagueTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.frame, cls.understat = build_league()
        cls.trained = v14_frame.add_v14_features(cls.frame, cls.understat, verify_priors=False)

    def test_history_features_are_identical_across_a_double_gameweek(self) -> None:
        week = self.trained[(self.trained.season == SEASONS[1]) & (self.trained.gameweek == 5)]
        double = week[week.groupby("fpl_code").fixture.transform("size") == 2]
        self.assertEqual(double.fpl_code.nunique(), 12)
        v14_frame.assert_history_features_anchored(self.trained)
        self.assertEqual(double.groupby("fpl_code")["rt_xg_for"].nunique().max(), 2)

    def test_blank_fpl_xg_stretch_is_missing(self) -> None:
        early = self.trained[(self.trained.season == SEASONS[0]) & (self.trained.gameweek <= 4)]
        self.assertTrue(early[["fx_xg_5", "fxt_xg_for_5", "rt_fx_xg_for", "st_fx_att90"]].isna().all().all())
        self.assertTrue(self.trained[self.trained.season == SEASONS[1]].rt_fx_xg_for.notna().all())

    def test_a_gameweek_scored_with_only_earlier_data_matches_the_full_frame(self) -> None:
        """What live inference does: only the target week plus history, nothing after the deadline."""
        for season, gameweek in [(SEASONS[1], 7), (SEASONS[2], 5), (SEASONS[2], 10)]:
            target = self.frame[(self.frame.season == season) & (self.frame.gameweek == gameweek)]
            anchor = target.kickoff_time.min()
            keep = self.frame.kickoff_time < anchor
            truncated = pd.concat([self.frame[keep], target]).sort_index()
            direct = v14_frame.add_v14_features(truncated, self.understat, verify_priors=False)
            row = direct.loc[target.index, DATA_COLS].to_numpy(float)
            full = self.trained.loc[target.index, DATA_COLS].to_numpy(float)
            self.assertTrue((np.isnan(row) == np.isnan(full)).all(), (season, gameweek))
            ok = ~np.isnan(row)
            self.assertLess(np.abs(row[ok] - full[ok]).max(), 1e-12, (season, gameweek))

    def test_adapter_names_the_missing_columns(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "expected_goals"):
            v14_frame.add_v14_features(
                self.frame.drop(columns=["expected_goals"]), self.understat, verify_priors=False)


class MissingPolicyTests(unittest.TestCase):
    def test_design_matrix_applies_the_declared_policy(self) -> None:
        frame = pd.DataFrame({"a": [1.0, np.nan], "b": [np.nan, 2]})
        kept = model.design_matrix(frame, ["a", "b"], "nan")
        filled = model.design_matrix(frame, ["a", "b"], "zero")
        self.assertTrue(np.isnan(kept).sum() == 2)
        self.assertEqual(filled.tolist(), [[1.0, 0.0], [0.0, 2.0]])
        with self.assertRaises(ValueError):
            model.design_matrix(frame, ["a"], "median")

    def test_released_metadata_declares_nan_and_the_predictor_reads_it(self) -> None:
        from dastan.predictor import Dastan

        metadata = json.loads((ROOT / "models" / "train_metadata.json").read_text())
        self.assertEqual(metadata["missing_policy"], "nan")
        self.assertEqual(Dastan().missing_policy, "nan")
        with tempfile.TemporaryDirectory() as directory:       # metadata that predates the field
            copy = Path(directory)
            for name in ("feature_cols.json", "bucket_calibration.json", "blend.json",
                         "minutes_calibration.json"):
                (copy / name).write_bytes((ROOT / "models" / name).read_bytes())
            legacy = {k: v for k, v in metadata.items() if k != "missing_policy"}
            (copy / "train_metadata.json").write_text(json.dumps(legacy))
            self.assertEqual(Dastan(copy).missing_policy, "zero")

    def test_policy_changes_predictions_when_features_are_missing(self) -> None:
        from dastan.predictor import Dastan

        frame = data.load().query("season == '2026-27' and gameweek == 11").head(200).copy()
        reference = Dastan()
        a = reference.predict_frame(frame)["xpts"].to_numpy()
        zeroed = Dastan()
        zeroed.missing_policy = "zero"
        b = zeroed.predict_frame(frame)["xpts"].to_numpy()
        self.assertTrue(frame[reference.features].isna().any().any())
        self.assertGreater(np.abs(a - b).max(), 0.0)


class ReleasedFrameTests(unittest.TestCase):
    def test_loader_adds_the_snapshot_flags_without_changing_raw_columns(self) -> None:
        frame = data.load()
        self.assertEqual(len(frame), data.EXPECTED_ROWS)
        self.assertEqual(frame.shape[1], 420)
        genuine = frame[(frame.ep_next == -1.0) & (frame.snap_ep_missing == 0)]
        self.assertGreater(len(genuine), 0)           # a real -1.0 is no longer confused with a gap
        self.assertTrue(frame.loc[frame.snap_ep_missing == 1, "ep_next_clean"].isna().all())
        self.assertTrue(frame.loc[frame.snap_ep_missing == 1, "ep_next"].eq(-1.0).all())

    def test_repairs_are_visible_in_the_released_frame(self) -> None:
        frame = data.load()
        pre_defcon = frame[frame.season < "2025-26"]
        self.assertTrue(pre_defcon[v14.AR_OPP].isna().all().all())
        starts = frame[(frame.season == "2022-23") & (frame.gameweek <= 15)]
        self.assertTrue(starts[["ar_starts_3", "ar_starts_5", "ar_starts_10"]].isna().all().all())
        promoted = frame[(frame.season == "2026-27") & frame.team_name.isin(
            ["Coventry City", "Hull City", "Ipswich Town"]) & (frame.gameweek >= 3)]
        self.assertGreater(len(promoted), 0)
        self.assertTrue(promoted["team_xg_5"].notna().mean() > 0.95)

    def test_ablation_arms_drop_every_column_derived_from_their_source(self) -> None:
        frame = data.load()
        without_availability, shipped = data.feature_sets(frame, data.SHIPPED_CANDIDATES)
        self.assertEqual(len(shipped), 392)
        self.assertEqual(len(shipped) - len(without_availability), 5)
        self.assertFalse(set(data.AVAILABILITY_COLUMNS) & set(without_availability))
        self.assertEqual(set(data.EP_NEXT_COLUMNS), {"ar_ep_next", "ep_next_clean", "snap_ep_missing"})
        self.assertTrue(set(data.EP_NEXT_COLUMNS) <= set(shipped))


if __name__ == "__main__":
    unittest.main()
