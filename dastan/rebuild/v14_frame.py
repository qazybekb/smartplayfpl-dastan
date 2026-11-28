"""Training-frame adapter for the A4 ("v14") features.

All arithmetic lives in `dastan.rebuild.v14_features`. This module only turns a rebuilt
frame into that module's inputs and checks two invariants the module cannot check for
itself:

  * the frozen priors (`v14_features.PRIORS`) still equal what the frame's prior seasons
    fit, so a changed source cannot silently move a "constant"; and
  * history-type features are identical across the fixtures of a double gameweek.

The frame must already be deadline-anchored: the Understat windows (`player_*`) it
reads are release features and must be as of the deadline.
"""

from __future__ import annotations

import pandas as pd

from . import v14_features as v14

# Features whose value legitimately depends on the fixture (opponent, venue); every other
# v14 feature describes history as of the deadline and must not differ between a player's
# fixtures in one gameweek.
FIXTURE_SPECIFIC_PREFIXES = (
    "rt_opp_", "rt_xg_", "rt_p_", "rt_e_", "rt_fx_opp_", "rt_fx_xg_", "rt_fx_p_", "rt_fx_e_",
    "st_", "fxo_",
)
SNAPSHOT_COLUMNS = tuple(v14.V14_FAMILIES["fixes_flags"])

# Columns the builder needs on the player-match frame before the v14 step.
FRAME_INPUTS = [
    "season", "gameweek", "fixture", "fpl_code", "is_home_num", "us_opponent", "kickoff_time",
    "position", "minutes", "expected_goals", "expected_assists", "goals_scored", "assists",
    "fpl_h_score", "fpl_a_score", "us_player_missing_5", "p60_5", "e_minutes_5",
]


def training_sources(frame: pd.DataFrame, understat: pd.DataFrame) -> v14.V14Sources:
    """The module's sources, taken from every row of the frame (history and own gameweek)."""
    missing = [c for c in FRAME_INPUTS + v14.BASE_REQUIRED if c not in frame.columns]
    if missing:
        raise RuntimeError(f"frame lacks columns the v14 features need: {sorted(set(missing))}")
    sides = v14.fixture_sides(frame[v14.SIDE + ["kickoff_time", "us_opponent"]])
    players = frame[["fpl_code", "season", "gameweek", "fixture", "is_home_num", "kickoff_time",
                     "minutes", "expected_goals", "expected_assists", "goals_scored", "assists"]]
    scores = (frame[["season", "fixture", "fpl_h_score", "fpl_a_score"]]
              .drop_duplicates(["season", "fixture"])
              .rename(columns={"fpl_h_score": "team_h_score", "fpl_a_score": "team_a_score"}))
    return v14.V14Sources(
        sides=sides, understat=understat, fpl_team_xg=v14.aggregate_fpl_team_xg(frame),
        fpl_players=players, player_history=frame[["fpl_code", "kickoff_time"]], fpl_scores=scores,
    )


def assert_history_features_anchored(frame: pd.DataFrame) -> None:
    """One player, one deadline -> one history, for every history-type v14 feature."""
    cols = [c for c in v14.V14_COLUMNS if c in frame.columns and c not in SNAPSHOT_COLUMNS
            and not c.startswith(FIXTURE_SPECIFIC_PREFIXES)]
    dup = frame[frame.duplicated(["season", "gameweek", "fpl_code"], keep=False)]
    if dup.empty:
        return
    worst = dup.groupby(["season", "gameweek", "fpl_code"])[cols].nunique(dropna=False).max()
    bad = worst[worst > 1]
    if len(bad):
        raise RuntimeError(
            f"{len(bad)} v14 history features differ within a player-gameweek: "
            f"{bad.sort_values(ascending=False).head(5).to_dict()}")


def add_v14_features(frame: pd.DataFrame, understat: pd.DataFrame, *,
                     verify_priors: bool = True) -> pd.DataFrame:
    """`frame` plus the 102 v14 columns that do not need the snapshot artifacts.

    The four snapshot flags (`snap_*`, `ep_next_clean`, `sig_chance_playing_clean`) are added
    where the artifacts are joined (`dastan.data.load`). `understat` is the raw Understat
    team-match table (gaps left as NaN: a missing match is not a 0-0 draw).
    """
    src = training_sources(frame, understat)
    fit: dict = {}
    out = v14.compute_v14_features(frame, src, fit=fit, us_missing=frame["us_player_missing_5"])
    prior_seasons_present = set(v14.US_PRIOR_SEASONS) <= set(frame.season.unique())
    if verify_priors and prior_seasons_present:
        fitted = v14.fit_priors(frame, fit, src.fpl_players, v14.fpl_xg_blank_keys(src.fpl_team_xg))
        bad = v14.priors_match(fitted)
        if bad:
            raise RuntimeError(
                "frozen v14 priors disagree with this frame's prior seasons: "
                f"{bad[:6]}. The frame or its sources changed; re-freeze v14_features.PRIORS "
                "deliberately (and retrain), do not let live and training drift apart."
            )
    elif verify_priors:
        print("v14: prior seasons not all in this frame; frozen priors used unverified")
    res = pd.concat([frame.drop(columns=[c for c in out.columns if c in frame.columns]), out], axis=1)
    assert_history_features_anchored(res)
    return res
