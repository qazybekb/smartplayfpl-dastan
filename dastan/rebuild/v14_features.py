"""Dastan A4 ("v14") features: 106 new columns and the repairs to release features.

This module is the single implementation of every A4 feature. SmartPlayFPL's live
inference imports the same arithmetic, and the frame builder here
(`dastan.rebuild.features.build_feature_frame`) calls it for every training row, so the
two paths cannot drift:

    live      compute_v14_features(target rows, live sources)
    training  compute_v14_features(every frame row, frame sources)

Every function works "as of the gameweek deadline" and uses strictly earlier data:

* team and player states are rolled over history and then looked up with `merge_asof`
  (backward, `allow_exact_matches=False`) at the row's deadline, so a match that has not
  kicked off before the deadline can never enter, whether or not the caller supplied it;
* rating fits filter `kickoff < deadline` themselves and assert it;
* the only fitted constants (position priors, goals/xG calibrations) are frozen in `PRIORS`
  and come from seasons that precede every test block. `fit_priors` re-derives them from a
  training frame so the builder can verify the frozen values instead of trusting them.

Feature families (106 columns, see `V14_FAMILIES`):
    rt_* / rt_fx_*     team attack/defence ratings and Poisson match probabilities
                       (Understat xG, and FPL xG where FPL published it)
    us_hist_complete_5 / us_player_missing_5   Understat coverage flags
    p90_* / shr_*      per-90 rates and shrunk team-goal/assist shares (Understat)
    fx_* / fxt_* / fxo_*   FPL xG/xA for the player, his team and the opponent
    fx_p90_* / fx_shr_*    the same rates and shares from FPL xG
    st_* / st_fx_*     structural expected-points components
    snap_* / *_clean   snapshot-presence flags and sentinel-free ep_next / chance of playing

The rating and share structure follows AIrsenal's XGTeamModel and player-share priors
(decay 0.6, prior of 5 matches; share priors GK 700 / DEF 15 / MID 6 / FWD 60).

It also holds the repairs the training builder applies to release features:
    deadline_team_state          team_* / opp_* / status_league_rank as of the deadline
    blank_starts_gameweeks       FPL `starts` is 0 for every player in 2022-23 GW1-15: missing
    mask_pre_defcon_opponent_windows   ar_opp_* zero-coded before DefCon existed: missing
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

K3 = ["season", "gameweek", "fpl_code"]
K4 = K3 + ["fixture"]
SIDE = ["season", "gameweek", "fixture", "is_home_num"]

DECAY, PRIOR_MATCHES, ITERS = 0.6, 5.0, 15            # AIrsenal XGTeamModel defaults
RATING_WINDOW_DAYS = 3 * 365
N0 = {"GKP": 700.0, "DEF": 15.0, "MID": 6.0, "FWD": 60.0}   # AIrsenal share priors (team goals)
GOAL_PTS = {"GKP": 10, "DEF": 6, "MID": 5, "FWD": 4}
CS_PTS = {"GKP": 4, "DEF": 4, "MID": 1, "FWD": 0}
US_PRIOR_SEASONS = ("2020-21", "2021-22", "2022-23", "2023-24")   # before every test block
FX_PRIOR_SEASONS = ("2022-23", "2023-24")                          # first FPL-xG seasons
FPL_XG_FIRST_SEASON = "2022-23"        # earlier seasons carry no FPL xG at all
AR_OPP = ["ar_opp_dc_allowed_3", "ar_opp_dc_allowed_5", "ar_opp_dc_allowed_10", "ar_opp_tackles_allowed_5"]
WINDOWS = (1, 3, 5, 10, 38)
EPS = 1e-9
POSITIONS = ("GKP", "DEF", "MID", "FWD")

V14_FAMILIES: Dict[str, List[str]] = {
    "fixes_flags": ["snap_ep_missing", "snap_sig_missing", "ep_next_clean", "sig_chance_playing_clean"],
    "ratings_understat": [f"rt_{c}" for c in (
        "att", "def", "opp_att", "opp_def", "xg_for", "xg_against", "p_cs", "p_2plus", "p_win", "e_gc_pen")],
    "ratings_fplxg": [f"rt_fx_{c}" for c in (
        "att", "def", "opp_att", "opp_def", "xg_for", "xg_against", "p_cs", "p_2plus", "p_win", "e_gc_pen")],
    "understat_coverage": ["us_hist_complete_5", "us_player_missing_5"],
    "per90_understat": [f"p90_{s}_{k}" for k in (5, 10, 38)
                        for s in ("xg", "xa", "shots", "key_passes", "bps", "fpl_points")],
    "shares_understat": ["shr_goal_10", "shr_ast_10", "shr_goal_38", "shr_ast_38"],
    "fplxg_player": [f"fx_{s}_{w}" for s in ("xg", "xa", "xgi") for w in WINDOWS],
    "fplxg_per90": [f"fx_p90_{s}_{k}" for s in ("xg", "xa", "xgi") for k in (5, 10, 38)],
    "fplxg_shares": ["fx_shr_goal_10", "fx_shr_ast_10", "fx_shr_goal_38", "fx_shr_ast_38"],
    "fplxg_team": [f"fxt_xg_{side}_{w}" for side in ("for", "against") for w in WINDOWS],
    "fplxg_opponent": [f"fxo_xg_{side}_{w}" for side in ("for", "against") for w in WINDOWS],
    "structural_understat": ["st_att90", "st_def90", "st_if90", "st_if90_x_p60", "st_x_emin"],
    "structural_fplxg": ["st_fx_att90", "st_fx_def90", "st_fx_if90", "st_fx_if90_x_p60", "st_fx_x_emin"],
}
V14_COLUMNS: List[str] = [c for cols in V14_FAMILIES.values() for c in cols]

# Release columns the v14 derivations read from the base feature frame.
BASE_PLAYER_STATS = ("xg", "xa", "shots", "key_passes", "bps", "fpl_points")
BASE_REQUIRED = (["position", "p60_5", "e_minutes_5"]
                 + [f"player_minutes_played_{k}" for k in (5, 10, 38)]
                 + [f"player_{s}_{k}" for s in BASE_PLAYER_STATS for k in (5, 10, 38)])

# Frozen priors: fitted on the seasons in US_PRIOR_SEASONS / FX_PRIOR_SEASONS, which precede every
# test block, so a retrain on new seasons does not move them. `fit_priors` re-derives them and the
# training builder asserts agreement (`priors_match`). Re-freeze deliberately, never implicitly.
PRIORS: Dict[str, Dict] = {
    "us_share": {
        "goal_10": {"DEF": 0.035298180433258025, "FWD": 0.2993280483409174, "GKP": 6.094323102709704e-05, "MID": 0.11248861245779766},
        "ast_10": {"DEF": 0.04089747449579565, "FWD": 0.09152804245550103, "GKP": 0.0012443496531003052, "MID": 0.09426448829486296},
        "goal_38": {"DEF": 0.03481347077022322, "FWD": 0.3048224745493414, "GKP": 5.320402995860366e-05, "MID": 0.1110917226797306},
        "ast_38": {"DEF": 0.04090399819482717, "FWD": 0.09159085335658992, "GKP": 0.0012884816002000084, "MID": 0.09268880084303811},
    },
    "fx_share": {
        "goal_10": {"DEF": 0.03493798347267958, "FWD": 0.2844656308029988, "GKP": 0.00012645679358531047, "MID": 0.11277994862833865},
        "ast_10": {"DEF": 0.03864429655198538, "FWD": 0.057908697368545425, "GKP": 0.0013028924845928558, "MID": 0.0832413995681081},
        "goal_38": {"DEF": 0.03496585009484996, "FWD": 0.2894080925533647, "GKP": 0.0001428491944421397, "MID": 0.1116798510004532},
        "ast_38": {"DEF": 0.03963498601759682, "FWD": 0.05737562643798906, "GKP": 0.0013700213231183835, "MID": 0.08207074884922062},
    },
    "us_calib": {
        "goal": {"DEF": 0.8508261557492907, "FWD": 0.8662187263421961, "GKP": 4.109645239131349, "MID": 1.0005287575085653},
        "ast": {"DEF": 1.1658733959708933, "FWD": 1.4446884557617683, "GKP": 1.8688299071439338, "MID": 1.1469452291590285},
    },
    "fx_calib": {
        "goal": {"DEF": 0.8413343634607412, "FWD": 0.9469222866317766, "GKP": 0.0, "MID": 1.0114338845566726},
        "ast": {"DEF": 1.1913996511895886, "FWD": 2.1581721170827417, "GKP": 1.4608278998651167, "MID": 1.3540569389381338},
    },
}


# ----------------------------------------------------------------------------- small helpers
def _mode(s: pd.Series):
    m = s.mode()
    return m.iat[0] if len(m) else np.nan


def _utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce")


def _season_start(season: str) -> int:
    return int(str(season).split("-")[0])


def _roll_mean(x: pd.Series, w: int) -> pd.Series:
    return x.rolling(w, min_periods=1).mean()


# ----------------------------------------------------------------------------- A. fixture sides
def fixture_sides(rows: pd.DataFrame) -> pd.DataFrame:
    """One row per (season, gameweek, fixture, side) with the club on that side and its opponent.

    `rows` is player-level (training frame) or pre-aggregated (live), and needs season, gameweek,
    fixture, is_home_num, kickoff_time and us_opponent (the Understat name of the OPPONENT). An
    optional `n_rows` weight lets an aggregate stand in for the player rows when picking the
    opponent name. A side's own club is the opponent name on the other side.
    """
    r = rows[SIDE + ["kickoff_time", "us_opponent"] + (["n_rows"] if "n_rows" in rows.columns else [])].copy()
    r["kickoff_time"] = _utc(r["kickoff_time"])
    if "n_rows" in r.columns:
        # most frequent opponent name (ties: smallest), equal to the mode over the player rows
        cnt = (r.dropna(subset=["us_opponent"]).groupby(SIDE + ["us_opponent"], as_index=False)
               .n_rows.sum().sort_values(SIDE + ["n_rows", "us_opponent"], ascending=[True] * 4 + [False, True]))
        opp = cnt.drop_duplicates(SIDE)[SIDE + ["us_opponent"]].rename(columns={"us_opponent": "opp"})
        kick = r.groupby(SIDE, as_index=False).kickoff_time.min().rename(columns={"kickoff_time": "kickoff"})
        tf = kick.merge(opp, on=SIDE, how="left")
    else:
        tf = r.groupby(SIDE, as_index=False).agg(kickoff=("kickoff_time", "min"), opp=("us_opponent", _mode))
    other = tf[["season", "fixture", "is_home_num", "opp"]].rename(columns={"opp": "team"})
    other["is_home_num"] = 1 - other.is_home_num
    tf = tf.merge(other, on=["season", "fixture", "is_home_num"], how="left")
    return add_deadlines(tf)


def add_deadlines(sides: pd.DataFrame) -> pd.DataFrame:
    """Deadline of a gameweek = its earliest kickoff (what the frame builder and live both use)."""
    out = sides.drop(columns=["deadline"], errors="ignore")
    dl = out.groupby(["season", "gameweek"]).kickoff.min().rename("deadline").reset_index()
    return out.merge(dl, on=["season", "gameweek"], how="left")


def normalize_understat(us: pd.DataFrame) -> pd.DataFrame:
    """Understat team-match table with short column names; accepts DB or OpenFPL spellings."""
    out = us.rename(columns={"us_team_xg": "xg", "us_team_xga": "xga", "xG": "xg", "xGA": "xga",
                             "us_deep": "deep", "us_deep_allowed": "deep_allowed", "date": "match_date"})
    if "understat_team" not in out.columns:
        raise ValueError("Understat table needs understat_team")
    return out


US_STAT_COLS = ["xg", "xga", "deep", "deep_allowed", "ppda_att", "ppda_def", "ppda_allowed_att",
                "ppda_allowed_def", "scored", "missed", "pts"]


def attach_understat(sides: pd.DataFrame, us: pd.DataFrame) -> pd.DataFrame:
    """Join Understat's per-match numbers onto fixture sides by (club, calendar day).

    The side's kickoff comes from FPL (it has a time of day); Understat dates may not. The join is
    one-to-one by construction, and a fixture Understat never published simply has NaN stats.
    """
    us = normalize_understat(us)
    keep = ["understat_team", "match_date"] + [c for c in US_STAT_COLS if c in us.columns]
    u = us[keep].copy()
    u["day"] = _utc(u.match_date).dt.date
    u = u.drop(columns=["match_date"]).rename(columns={"understat_team": "team"})
    t = sides.copy()
    t["day"] = _utc(t.kickoff).dt.date
    out = t.merge(u, on=["team", "day"], how="left", validate="many_to_one")
    for c in US_STAT_COLS:
        if c not in out.columns:
            out[c] = np.nan
    return out.drop(columns=["day"])


def understat_match_xg(sides_us: pd.DataFrame) -> pd.DataFrame:
    """Per-match xG table the rating fits consume: team, opp, kickoff, is_home_num, xg_for/against."""
    m = sides_us[["season", "gameweek", "fixture", "is_home_num", "team", "opp", "kickoff", "deadline"]].copy()
    m["xg_for"], m["xg_against"] = sides_us["xg"].to_numpy(), sides_us["xga"].to_numpy()
    return m


# ----------------------------------------------------------------------------- B. ratings
def _log_factorials(n: int = 11) -> np.ndarray:
    return np.array([math.lgamma(k + 1) for k in range(n)])


_LOGFACT = _log_factorials()


def _poisson_pmf(mu: np.ndarray, n: int = 11) -> np.ndarray:
    """P(X = 0..n-1) for each mean in `mu` -> (len(mu), n). Same values as scipy.stats.poisson.pmf."""
    mu = np.asarray(mu, dtype=float)[:, None]
    k = np.arange(n)[None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = k * np.log(mu) - mu - _LOGFACT[None, :n]
    p = np.exp(logp)
    return np.where(mu <= 0, (k == 0).astype(float), p)


WIN_MASK = np.tril(np.ones((11, 11)), -1)


def fit_ratings(hist: pd.DataFrame, asof: pd.Timestamp):
    """AIrsenal-style exponentially weighted attack/defence ratings from matches before `asof`."""
    assert (hist.kickoff < asof).all(), "future match in rating history"
    if hist.is_home_num.eq(1).sum() < 10 or hist.is_home_num.eq(0).sum() < 10:
        return {}, {}, None, None
    w = np.exp(-DECAY * ((asof - hist.kickoff).dt.total_seconds() / (365.25 * 86400)).to_numpy())
    home = hist.is_home_num.to_numpy() == 1
    xf = hist.xg_for.to_numpy()
    mu_h, mu_a = np.average(xf[home], weights=w[home]), np.average(xf[~home], weights=w[~home])
    mbar, mu_v = np.average(xf, weights=w), np.where(home, mu_h, mu_a)
    teams = pd.Index(sorted(set(hist.team) | set(hist.opp)))
    ti, oi = teams.get_indexer(hist.team), teams.get_indexer(hist.opp)
    att, dfn = np.ones(len(teams)), np.ones(len(teams))
    for _ in range(ITERS):
        att = (np.bincount(ti, w * xf, len(teams)) + PRIOR_MATCHES * mbar) / (
            np.bincount(ti, w * mu_v * dfn[oi], len(teams)) + PRIOR_MATCHES * mbar)
        att /= np.exp(np.log(att).mean())
        dfn = (np.bincount(oi, w * xf, len(teams)) + PRIOR_MATCHES * mbar) / (
            np.bincount(oi, w * mu_v * att[ti], len(teams)) + PRIOR_MATCHES * mbar)
        dfn /= np.exp(np.log(dfn).mean())
    return dict(zip(teams, att)), dict(zip(teams, dfn)), mu_h, mu_a


def rating_features(fixtures: pd.DataFrame, matches: pd.DataFrame, prefix: str,
                    default_mu: Tuple[float, float] = (1.45, 1.15)) -> pd.DataFrame:
    """Ratings and Poisson match probabilities for `fixtures`, each as of its own deadline.

    `fixtures`: SIDE + team, opp, deadline (the rows to score; live passes only the target week).
    `matches`:  team, opp, kickoff, is_home_num, xg_for with NaN where the source has no xG.
    """
    usable = matches.xg_for.notna() & matches.team.notna() & matches.opp.notna()
    hist_all = matches[usable][["team", "opp", "kickoff", "is_home_num", "xg_for"]]
    rows = []
    for (season, gw), fx in fixtures.groupby(["season", "gameweek"]):
        asof = fx.deadline.iat[0]
        hist = hist_all[(hist_all.kickoff < asof) & (hist_all.kickoff >= asof - pd.Timedelta(days=RATING_WINDOW_DAYS))]
        att, dfn, mu_h, mu_a = fit_ratings(hist, asof)
        if mu_h is None:
            if prefix == "rt_fx_":       # no FPL-xG history yet: leave unknown rather than invent
                continue
            mu_h, mu_a = default_mu
        for r in fx.itertuples():
            a_t, d_t = att.get(r.team, 1.0), dfn.get(r.team, 1.0)
            a_o, d_o = att.get(r.opp, 1.0), dfn.get(r.opp, 1.0)
            mu_t, mu_o = (mu_h, mu_a) if r.is_home_num == 1 else (mu_a, mu_h)
            rows.append({"season": season, "gameweek": gw, "fixture": r.fixture, "is_home_num": r.is_home_num,
                         "att": a_t, "def": d_t, "opp_att": a_o, "opp_def": d_o,
                         "xg_for": mu_t * a_t * d_o, "xg_against": mu_o * a_o * d_t})
    cols = ["att", "def", "opp_att", "opp_def", "xg_for", "xg_against", "p_cs", "p_2plus", "p_win", "e_gc_pen"]
    if not rows:
        return pd.DataFrame(columns=SIDE + [prefix + c for c in cols])
    rt = pd.DataFrame(rows)
    k = np.arange(11)
    pf, pa = _poisson_pmf(rt.xg_for.to_numpy()), _poisson_pmf(rt.xg_against.to_numpy())
    rt["p_cs"], rt["p_2plus"] = pa[:, 0], 1 - pf[:, 0] - pf[:, 1]
    rt["p_win"] = ((pf[:, :, None] * pa[:, None, :]) * WIN_MASK[None]).sum(axis=(1, 2))
    rt["e_gc_pen"] = (pa * (k // 2)[None, :]).sum(axis=1)
    return rt.rename(columns={c: prefix + c for c in rt.columns if c not in SIDE})


def understat_coverage_flag(fixtures: pd.DataFrame, matches: pd.DataFrame) -> pd.DataFrame:
    """Share of a team's last 5 completed matches before the deadline that carry Understat xG."""
    srt = matches.sort_values("kickoff")
    seq = srt[["team", "kickoff"]].copy()
    seq["has"] = srt.xg_for.notna().astype(float).to_numpy()
    seq["us_hist_complete_5"] = seq.groupby("team").has.transform(lambda x: x.rolling(5, min_periods=1).mean())
    rows = fixtures[SIDE + ["team", "deadline"]].sort_values("deadline")
    res = pd.merge_asof(rows, seq[["team", "kickoff", "us_hist_complete_5"]], left_on="deadline",
                        right_on="kickoff", by="team", direction="backward", allow_exact_matches=False)
    assert (res.kickoff.isna() | (res.kickoff < res.deadline)).all()
    return res[SIDE + ["us_hist_complete_5"]]


# ----------------------------------------------------------------------------- C. FPL xG sources
def fpl_xg_blank_keys(per_side: pd.DataFrame) -> set:
    """(season, gameweek) pairs whose league-wide FPL xG is exactly 0: FPL published none."""
    tot = per_side.groupby(["season", "gameweek"]).xg.sum()
    return set(tot[tot.eq(0)].index)


def aggregate_fpl_team_xg(players: pd.DataFrame) -> pd.DataFrame:
    """Sum player-match FPL xG to (season, gameweek, fixture, side). NaN when no player has any."""
    p = players[players.season.map(_season_start) >= _season_start(FPL_XG_FIRST_SEASON)]
    return (p.groupby(SIDE).expected_goals.sum(min_count=1).rename("xg").reset_index())


def fpl_team_xg_table(per_side: pd.DataFrame, blank_keys: Optional[set] = None) -> pd.DataFrame:
    """Per-side FPL xG with blank (league-wide-zero) gameweeks set to NaN."""
    t = per_side.copy()
    blank_keys = fpl_xg_blank_keys(t) if blank_keys is None else blank_keys
    idx = pd.MultiIndex.from_frame(t[["season", "gameweek"]])
    t.loc[idx.isin(list(blank_keys)), "xg"] = np.nan
    return t


def fpl_player_matches(players: pd.DataFrame, blank_keys: set) -> pd.DataFrame:
    """Player-match FPL xG/xA with blank weeks NaN and minutes kept only where xG exists.

    `players` needs fpl_code, season, gameweek, fixture, is_home_num, kickoff_time, minutes,
    expected_goals, expected_assists. Earlier-than-2022-23 seasons are dropped: FPL had no xG.
    """
    m = players[players.season.map(_season_start) >= _season_start(FPL_XG_FIRST_SEASON)].copy()
    m["kickoff"] = _utc(m.kickoff_time)
    m = m.drop_duplicates(["season", "fpl_code", "fixture"])
    idx = pd.MultiIndex.from_frame(m[["season", "gameweek"]])
    blank = idx.isin(list(blank_keys))
    m.loc[blank, ["expected_goals", "expected_assists"]] = np.nan
    m["min_valid"] = m.minutes.where(m.expected_goals.notna())
    m["xgi"] = m.expected_goals + m.expected_assists
    return m


def fpl_player_rolling(fm: pd.DataFrame) -> pd.DataFrame:
    """State of each player's FPL-xG windows after each of his matches (as-of lookup happens later)."""
    fm = fm.sort_values(["fpl_code", "kickoff"]).copy()
    g = fm.groupby("fpl_code")
    stats = {"expected_goals": "xg", "expected_assists": "xa", "xgi": "xgi", "min_valid": "min"}
    for src, short in stats.items():
        for w in WINDOWS:
            fm[f"fx_{short}_{w}"] = g[src].transform(lambda x, w=w: _roll_mean(x, w))
    for w in WINDOWS:   # matches in the window that carry FPL xG: exposure for shares, per-90 guard
        fm[f"fx_nvalid_{w}"] = g["expected_goals"].transform(lambda x, w=w: x.rolling(w, min_periods=1).count())
    return fm


def fpl_team_rolling(sides: pd.DataFrame, fpl_xg: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Team FPL-xG windows after each match (`fxt_*`), and the per-side table they derive from."""
    tm = sides[SIDE + ["team", "opp", "kickoff", "deadline"]].merge(
        fpl_xg[["season", "fixture", "is_home_num", "xg"]].rename(columns={"xg": "fxg_for"}),
        on=["season", "fixture", "is_home_num"], how="left")
    oth = tm[["season", "fixture", "is_home_num", "fxg_for"]].rename(columns={"fxg_for": "fxg_against"})
    oth["is_home_num"] = 1 - oth.is_home_num
    tm = tm.merge(oth, on=["season", "fixture", "is_home_num"], how="left")
    seq = tm[tm.fxg_for.notna()].sort_values(["team", "kickoff"]).copy()
    gt = seq.groupby("team")
    for side in ("for", "against"):
        for w in WINDOWS:
            seq[f"fxt_xg_{side}_{w}"] = gt[f"fxg_{side}"].transform(lambda x, w=w: _roll_mean(x, w))
    return seq, tm


def _asof(left: pd.DataFrame, right: pd.DataFrame, by: str) -> pd.DataFrame:
    """Latest `right` row per `by` whose kickoff is strictly before the left row's deadline."""
    res = pd.merge_asof(left.sort_values("deadline"), right.sort_values("kickoff"), left_on="deadline",
                        right_on="kickoff", by=by, direction="backward", allow_exact_matches=False)
    assert (res.kickoff.isna() | (res.kickoff < res.deadline)).all(), "state from after the deadline"
    return res.drop(columns="kickoff")


def fpl_xg_states(rows: pd.DataFrame, sides: pd.DataFrame, fm_rolled: pd.DataFrame,
                  team_seq: pd.DataFrame) -> pd.DataFrame:
    """Player, team and opponent FPL-xG states for `rows` at their deadlines, keyed by K4.

    `rows` needs K4, is_home_num, deadline. Returns fx_* (incl. fx_min_*, fx_nvalid_*), fxt_*, fxo_*.
    """
    pcols = [c for c in fm_rolled.columns if c.startswith("fx_")]
    sd = sides[["season", "fixture", "is_home_num", "team", "opp"]]
    left = rows[K4 + ["is_home_num", "deadline"]].merge(sd, on=["season", "fixture", "is_home_num"], how="left")
    res = _asof(left, fm_rolled[["fpl_code", "kickoff"] + pcols], "fpl_code")
    tcols = [c for c in team_seq.columns if c.startswith("fxt_")]
    tstate = team_seq[["team", "kickoff"] + tcols]
    res = _asof(res, tstate, "team")
    ostate = tstate.rename(columns={"team": "opp", **{c: c.replace("fxt_", "fxo_") for c in tcols}})
    res = _asof(res, ostate, "opp")
    return rows[K4].merge(res, on=K4, how="left", validate="one_to_one")


# ----------------------------------------------------------------------------- D. player blocks
def n_prior_at_deadline(history: pd.DataFrame, rows: pd.DataFrame) -> np.ndarray:
    """How many matches each player had before the row's deadline, across ALL seasons.

    `history`: fpl_code, kickoff_time (one row per player-match). `rows`: K4 + deadline.
    """
    seq = history[["fpl_code", "kickoff_time"]].copy()
    seq["kickoff_time"] = _utc(seq.kickoff_time)
    seq = seq.sort_values("kickoff_time")
    seq["n"] = seq.groupby("fpl_code").cumcount() + 1
    left = rows[K4 + ["deadline"]].sort_values("deadline")
    res = pd.merge_asof(left, seq.rename(columns={"kickoff_time": "k"}), left_on="deadline", right_on="k",
                        by="fpl_code", direction="backward", allow_exact_matches=False)
    return rows[K4].merge(res[K4 + ["n"]], on=K4, how="left").n.fillna(0).to_numpy()


def _share_parts(pos, player_x, team_x, mins):
    on_pitch = team_x * mins / 90
    raw = player_x / on_pitch.where(on_pitch > EPS)
    return on_pitch, raw


def share_prior(pos: pd.Series, player_x: pd.Series, team_x: pd.Series, mins: pd.Series,
                prior_mask: pd.Series) -> Dict[str, float]:
    """Position-level share of team xG, over the prior rows (frozen into PRIORS)."""
    on_pitch, _ = _share_parts(pos, player_x, team_x, mins)
    num = player_x[prior_mask].groupby(pos[prior_mask]).sum()
    den = on_pitch[prior_mask].groupby(pos[prior_mask]).sum()
    return {p: float(v) for p, v in (num / den).to_dict().items()}


def apply_share(pos, player_x, team_x, mins, n_prior, k: int, prior: Dict[str, float],
                team_required: bool = True) -> pd.Series:
    """Share of team xG shrunk toward the position prior by exposure (AIrsenal-style).

    A missing player window is always unknown (never the position average). A missing team window
    is unknown too for Understat shares (`team_required`); FPL shares keep the prior, as in the
    research builder, because their team window comes from the same FPL rows.
    """
    on_pitch, raw = _share_parts(pos, player_x, team_x, mins)
    expo = (on_pitch * np.minimum(k, n_prior)).fillna(0)
    n0, pr = pos.map(N0), pos.map(prior)
    out = (raw.fillna(0) * expo + pr * n0) / (expo + n0)
    unknown = player_x.isna() | team_x.isna() if team_required else player_x.isna()
    return out.where(~unknown)


def fit_calibration(frame: pd.DataFrame, prior_seasons: Sequence[str], goals: str, xg: str, assists: str, xa: str):
    g = frame[frame.season.isin(prior_seasons)].groupby("position")
    fin = lambda d: {k: (float(v) if np.isfinite(v) else 1.0) for k, v in d.items()}
    return fin((g[goals].sum() / g[xg].sum()).to_dict()), fin((g[assists].sum() / g[xa].sum()).to_dict())


def player_blocks(base: pd.DataFrame, n_prior: pd.Series, priors: Dict, team_xg: Dict[int, pd.Series],
                  fit: Optional[Dict] = None) -> pd.DataFrame:
    """p90_* and shr_* from Understat-based release windows (as already as-of-deadline in `base`)."""
    p = pd.DataFrame(index=base.index)
    pos = base.position
    for k in (5, 10, 38):
        mn = base[f"player_minutes_played_{k}"]
        mins = mn.where(mn > 0)
        enough = (mn * np.minimum(k, n_prior)) >= 90      # < 90 total minutes: unstable
        for stat in BASE_PLAYER_STATS:
            if f"player_{stat}_{k}" in base:
                p[f"p90_{stat}_{k}"] = (base[f"player_{stat}_{k}"] / mins * 90).where(enough)
    prior_mask = base.season.isin(US_PRIOR_SEASONS) & (base.player_minutes_played_38 > 0)
    for k in (10, 38):
        mn = base[f"player_minutes_played_{k}"]
        mins = mn.where(mn > 0)
        for kind, stat in (("goal", "xg"), ("ast", "xa")):
            px, tx = base[f"player_{stat}_{k}"], team_xg[k]
            p[f"shr_{kind}_{k}"] = apply_share(pos, px, tx, mins, n_prior, k, priors["us_share"][f"{kind}_{k}"])
            if fit is not None:
                fit.setdefault("us_share", {})[f"{kind}_{k}"] = share_prior(pos, px, tx, mins, prior_mask)
    return p


def structural(base: pd.DataFrame, rt: pd.DataFrame, rt_prefix: str, sh_goal, sh_ast, cg, ca, tag: str) -> pd.DataFrame:
    """Expected attacking/defensive points per 90 from ratings, shares and calibrations."""
    pos = base.position
    gp, cs = pos.map(GOAL_PTS), pos.map(CS_PTS)
    out = pd.DataFrame(index=base.index)
    att = rt[rt_prefix + "xg_for"] * (gp * pos.map(cg) * sh_goal + 3 * pos.map(ca) * sh_ast)
    dfn = cs * rt[rt_prefix + "p_cs"] - np.where(pos.isin(["GKP", "DEF"]), rt[rt_prefix + "e_gc_pen"], 0.0)
    out[f"{tag}att90"], out[f"{tag}def90"] = att, dfn
    out[f"{tag}if90"] = 2 + att + dfn
    out[f"{tag}if90_x_p60"] = out[f"{tag}if90"] * base.p60_5
    out[f"{tag}x_emin"] = att * base.e_minutes_5 / 90 + dfn * base.p60_5 + 2 * base.p60_5
    return out


# ----------------------------------------------------------------------------- E. team state repair
STATS = {"scored": "goals_scored", "missed": "goals_conceded", "league_rank": "league_rank",
         "opp_league_rank": "opponent_league_rank", "xg": "xg", "deep_allowed": "deep_allowed",
         "ppda_allowed_att": "ppda_allowed_att", "ppda_allowed_def": "ppda_allowed_def", "xga": "xga",
         "deep": "deep", "ppda_att": "ppda_att", "ppda_def": "ppda_def"}
TEAM_STATE_COLUMNS = [f"team_{f}_{w}" for f in STATS.values() for w in (1, 3, 5, 10, 38)]


def _season_deadline_ranks(t: pd.DataFrame):
    """League position before each kickoff slot, and the table as of each deadline (one season).

    Teams tie-break on first-seen order, exactly as the OpenFPL replay. Ranks use every result:
    Understat's score where it has the match, otherwise the FPL score.
    """
    t = t.sort_values(["kickoff", "team"], kind="mergesort")
    teams = list(dict.fromkeys(t.team))
    cum = {x: [0, 0, 0] for x in teams}                      # pts, gd, gs

    def table():
        order = sorted(teams, key=lambda x: (-cum[x][0], -cum[x][1], -cum[x][2]))
        return {x: i + 1 for i, x in enumerate(order)}

    slot_rank, dl_rank = {}, {}
    deadlines = sorted(t.deadline.unique())
    di = 0
    for k, slot in t.groupby("kickoff", sort=True):
        while di < len(deadlines) and deadlines[di] <= k:
            dl_rank[deadlines[di]] = table()
            di += 1
        rm = table()
        for r in slot.itertuples():
            slot_rank[(r.team, k)] = rm.get(r.team, 10)
        for r in slot.itertuples():
            if pd.notna(r.sc):
                cum[r.team][0] += r.pt
                cum[r.team][1] += r.sc - r.mi
                cum[r.team][2] += r.sc
    while di < len(deadlines):
        dl_rank[deadlines[di]] = table()
        di += 1
    return slot_rank, dl_rank


def deadline_team_state(sides_us: pd.DataFrame, fpl_scores: Optional[pd.DataFrame] = None,
                        output: Optional[pd.DataFrame] = None) -> pd.DataFrame:
    """team_* (60), opp_* (60), status_league_rank and opp_status_league_rank as of each deadline.

    `sides_us`: fixture sides joined with Understat stats (`attach_understat`), history and targets.
    `fpl_scores`: season, fixture, team_h_score, team_a_score; used where Understat has no score,
        so the table still moves during an Understat outage.
    `output`: SIDE + team + opp rows to return (default: every side).

    Windows roll over every fixture of the club (a fixture without Understat stats is a NaN in
    the window, skipped by the mean), and the value used is the state after the last match that
    KICKED OFF BEFORE THE DEADLINE, never the kickoff-anchored shift the original frame used.
    """
    tf = sides_us.copy()
    tf["sc"], tf["mi"], tf["pt"] = tf.get("scored"), tf.get("missed"), tf.get("pts")
    if fpl_scores is not None and len(fpl_scores):
        fx = fpl_scores[["season", "fixture", "team_h_score", "team_a_score"]].drop_duplicates(["season", "fixture"])
        tf = tf.merge(fx, on=["season", "fixture"], how="left")
        fs = np.where(tf.is_home_num == 1, tf.team_h_score, tf.team_a_score)
        fm = np.where(tf.is_home_num == 1, tf.team_a_score, tf.team_h_score)
        tf["sc"] = tf["sc"].fillna(pd.Series(fs, index=tf.index))
        tf["mi"] = tf["mi"].fillna(pd.Series(fm, index=tf.index))
    tf["pt"] = tf["pt"].fillna(pd.Series(np.select([tf.sc > tf.mi, tf.sc == tf.mi], [3, 1], 0), index=tf.index))

    rank, dl_rank = {}, {}
    for s, t in tf.groupby("season"):
        a, b = _season_deadline_ranks(t)
        rank.update({(s,) + k: v for k, v in a.items()})
        dl_rank.update({(s, d): v for d, v in b.items()})
    tf["league_rank"] = [rank.get((r.season, r.team, r.kickoff), 10) for r in tf.itertuples()]
    ok = tf.set_index(["season", "fixture", "is_home_num"]).league_rank
    tf["opp_league_rank"] = [ok.get((r.season, r.fixture, 1 - r.is_home_num), np.nan) for r in tf.itertuples()]
    tf["dl_rank"] = [dl_rank[(r.season, r.deadline)].get(r.team, 10) for r in tf.itertuples()]

    sq = tf.sort_values(["team", "kickoff"], kind="mergesort").copy()
    sq["scored"], sq["missed"] = sq.sc, sq.mi
    g = sq.groupby("team")
    for src, f in STATS.items():
        for w in (1, 3, 5, 10, 38):
            sq[f"team_{f}_{w}"] = g[src].transform(lambda x, w=w: _roll_mean(x, w))   # state after the match
    keys = tf[["season", "gameweek", "team", "deadline", "dl_rank"]].drop_duplicates(["season", "gameweek", "team"])
    st = _asof(keys, sq[["team", "kickoff"] + TEAM_STATE_COLUMNS], "team")
    st = st.drop(columns=["deadline"]).rename(columns={"dl_rank": "status_league_rank"})
    out = (output if output is not None else tf)[SIDE + ["team", "opp"]]
    own = out.merge(st, on=["season", "gameweek", "team"], how="left")
    opp_st = st.rename(columns={**{c: c.replace("team_", "opp_", 1) for c in TEAM_STATE_COLUMNS},
                                "status_league_rank": "opp_status_league_rank", "team": "opp"})
    res = own.merge(opp_st, on=["season", "gameweek", "opp"], how="left").drop(columns=["team", "opp"])
    assert len(res) == len(out)
    return res


# ----------------------------------------------------------------------------- F. other repairs
def blank_starts_gameweeks(frame: pd.DataFrame) -> pd.Series:
    """True on rows of a gameweek where FPL's `starts` is 0 for every player (none was published)."""
    s = pd.to_numeric(frame["starts"], errors="coerce")
    has = s.notna().groupby([frame["season"], frame["gameweek"]]).transform("any")
    allzero = (s.fillna(0) == 0).groupby([frame["season"], frame["gameweek"]]).transform("all")
    return has & allzero


def mask_pre_defcon_opponent_windows(df: pd.DataFrame, first_defcon_season: str = "2025-26",
                                     gw1_zero_share: float = 0.95) -> pd.DataFrame:
    """ar_opp_* windows were 0.0 before the DefCon stat existed; they are unknown, not zero."""
    pre = df.season < first_defcon_season
    g1 = (df.season == first_defcon_season) & (df.gameweek == 1)
    for c in AR_OPP:
        if c not in df.columns:
            continue
        z1 = float((df.loc[g1, c].fillna(0) == 0).mean()) if g1.any() else 0.0
        df.loc[pre, c] = np.nan
        if z1 > gw1_zero_share:      # GW1 window holds only pre-DefCon matches
            df.loc[g1, c] = np.nan
    return df


def us_player_missing_5(frame: pd.DataFrame) -> pd.Series:
    """Played-but-uncollected Understat matches among the player's last five, as of each row.

    `frame`: player_uid, kickoff_time and `us_missing` (1.0 where he played and Understat has no
    row). The row's own match is excluded (shift), like every other rolling window, so rows that
    stand for the match being predicted are safe to include.
    """
    f = frame.assign(kickoff_time=_utc(frame.kickoff_time)).sort_values(["player_uid", "kickoff_time"], kind="mergesort")
    out = f.groupby("player_uid").us_missing.transform(lambda x: x.shift(1).rolling(5, min_periods=1).sum())
    return out.reindex(frame.index)


# ----------------------------------------------------------------------------- G. snapshot flags
def snapshot_flags(ep_next: pd.Series, ep_present: pd.Series, chance_playing: pd.Series,
                   status_risk: pd.Series, sig_present: pd.Series) -> pd.DataFrame:
    """Presence flags and sentinel-free versions of ep_next and chance of playing.

    -1 is a legitimate FPL value for neither: it marks "no snapshot" in the raw columns and also,
    for chance_playing, "FPL silent". `ep_present` / `sig_present` say whether a pre-deadline
    snapshot exists for the row. Silent-and-available is 100; silent-but-flagged stays -1.
    """
    out = pd.DataFrame(index=ep_next.index)
    out["snap_ep_missing"] = (~ep_present.astype(bool)).astype(int)
    out["snap_sig_missing"] = (~sig_present.astype(bool)).astype(int)
    out["ep_next_clean"] = ep_next.where(out.snap_ep_missing == 0)
    cop = chance_playing.where(out.snap_sig_missing == 0)
    silent = cop.eq(-1.0)
    out["sig_chance_playing_clean"] = np.where(silent & status_risk.eq(0), 100.0, cop)
    return out


# ----------------------------------------------------------------------------- H. orchestration
@dataclass
class V14Sources:
    """Everything outside the target rows that the v14 features read.

    sides:        fixture sides (history AND the target gameweek's fixtures): SIDE, team, opp, kickoff.
                  `deadline` is added here. Understat names for team/opp.
    understat:    Understat team matches (any columns of `US_STAT_COLS`, understat_team, match_date).
    fpl_team_xg:  per-side summed FPL player xG (SIDE + xg), 2022-23 onward, history only needed.
    fpl_players:  player-match FPL xG rows (see fpl_player_matches) for the players being scored.
    player_history: fpl_code + kickoff_time of every match each scored player has played (any season).
    fpl_scores:   season, fixture, team_h_score, team_a_score (fallback results during Understat gaps).
    blank_keys:   optional precomputed league-wide-zero xG gameweeks (else derived from fpl_team_xg).
    """
    sides: pd.DataFrame
    understat: pd.DataFrame
    fpl_team_xg: pd.DataFrame
    fpl_players: pd.DataFrame
    player_history: pd.DataFrame
    fpl_scores: Optional[pd.DataFrame] = None
    blank_keys: Optional[set] = None


def compute_v14_features(rows: pd.DataFrame, src: V14Sources, priors: Optional[Dict] = None, *,
                         snapshot: Optional[pd.DataFrame] = None,
                         us_missing: Optional[pd.Series] = None,
                         fit: Optional[Dict] = None) -> pd.DataFrame:
    """The v14 feature columns for `rows`, each as of its gameweek's deadline.

    `rows`: one per player-fixture. Needs K4, is_home_num, position, p60_5, e_minutes_5 and the
    release windows listed in BASE_REQUIRED. `snapshot` (snap_*/*_clean, see `snapshot_flags`) and
    `us_missing` (`us_player_missing_5`) come from the caller because they read data this function
    does not own; pass them to get all 106 columns. `fit`, if a dict, receives the priors re-derived
    from `rows` so the training builder can compare them with the frozen ones.

    Live passes only the target gameweek, training passes every row: a row's values depend only on
    sources strictly earlier than its own deadline, so the two agree row for row.
    """
    priors = priors or PRIORS
    missing = [c for c in BASE_REQUIRED + K4 + ["is_home_num"] if c not in rows.columns]
    if missing:
        raise ValueError(f"rows lack columns the v14 features read: {missing}")
    sides = add_deadlines(src.sides)
    dl = sides[["season", "gameweek", "deadline"]].drop_duplicates(["season", "gameweek"])
    index = rows.index
    rows = rows.drop(columns=["deadline"], errors="ignore").merge(dl, on=["season", "gameweek"], how="left")
    rows.index = index                                    # left merge on unique keys keeps order
    assert len(rows) == len(index) and rows.deadline.notna().all(), "target rows without a fixture side / deadline"

    # fixtures to score: the sides the rows play in
    wanted = rows[["season", "fixture", "is_home_num"]].drop_duplicates()
    target_sides = sides.merge(wanted, on=["season", "fixture", "is_home_num"], how="inner")

    # --- A. Understat team ratings and coverage
    sides_us = attach_understat(sides, src.understat)
    um = understat_match_xg(sides_us)
    rt_us = rating_features(target_sides, um, "rt_")
    cov = understat_coverage_flag(target_sides, um)

    # --- B. FPL-xG team ratings
    blank_keys = src.blank_keys if src.blank_keys is not None else fpl_xg_blank_keys(src.fpl_team_xg)
    fx_team = fpl_team_xg_table(src.fpl_team_xg, blank_keys)
    team_seq, fpl_tm = fpl_team_rolling(sides, fx_team)
    fpl_matches = fpl_tm.rename(columns={"fxg_for": "xg_for", "fxg_against": "xg_against"})
    rt_fx = rating_features(target_sides, fpl_matches, "rt_fx_")

    key = rows[K4 + ["is_home_num"]]
    new = (key.merge(rt_us, on=SIDE, how="left", validate="many_to_one")
              .merge(rt_fx, on=SIDE, how="left", validate="many_to_one")
              .merge(cov, on=SIDE, how="left", validate="many_to_one"))
    assert len(new) == len(rows)
    new.index = rows.index

    # --- C. Understat-based player blocks (windows are release features, already as of deadline)
    n_prior = pd.Series(n_prior_at_deadline(src.player_history, rows), index=rows.index)
    ts = deadline_team_state(sides_us, src.fpl_scores, output=target_sides)
    team_xg = {}
    for k in (10, 38):
        tx = rows[SIDE].merge(ts[SIDE + [f"team_xg_{k}"]], on=SIDE, how="left")[f"team_xg_{k}"]
        team_xg[k] = pd.Series(tx.to_numpy(), index=rows.index)
    fitted: Dict = {}
    pb = player_blocks(rows, n_prior, priors, team_xg, fit=fitted if fit is not None else None)

    # --- D. FPL-xG player/team/opponent states, rates and shares
    fm = fpl_player_matches(src.fpl_players, blank_keys)
    fm_rolled = fpl_player_rolling(fm)
    fxr = fpl_xg_states(rows, sides, fm_rolled, team_seq)
    fxr.index = rows.index
    fx = fxr[[c for c in fxr.columns if c.startswith(("fx_", "fxt_", "fxo_"))]].copy()
    for short in ("xg", "xa", "xgi"):
        for w in (5, 10, 38):
            mins = fxr[f"fx_min_{w}"].where(fxr[f"fx_min_{w}"] > 0)
            enough = (fxr[f"fx_min_{w}"] * fxr[f"fx_nvalid_{w}"]) >= 90
            fx[f"fx_p90_{short}_{w}"] = (fxr[f"fx_{short}_{w}"] / mins * 90).where(enough)
    pre_fx = rows.season.isin(FX_PRIOR_SEASONS) & (fxr["fx_min_38"] > 0)
    for k in (10, 38):
        mins = fxr[f"fx_min_{k}"].where(fxr[f"fx_min_{k}"] > 0)
        n_valid = fxr[f"fx_nvalid_{k}"].fillna(0)         # blank-xG matches are not evidence
        for kind, stat in (("goal", "xg"), ("ast", "xa")):
            px, tx = fxr[f"fx_{stat}_{k}"], fxr[f"fxt_xg_for_{k}"]
            fx[f"fx_shr_{kind}_{k}"] = apply_share(rows.position, px, tx, mins, n_valid, k,
                                                   priors["fx_share"][f"{kind}_{k}"], team_required=False)
            if fit is not None:
                fitted.setdefault("fx_share", {})[f"{kind}_{k}"] = share_prior(rows.position, px, tx, mins, pre_fx)
    fx = fx.drop(columns=[c for c in fx.columns if c.startswith(("fx_min_", "fx_nvalid_"))])

    # --- E. structural expected points
    cg_us, ca_us = priors["us_calib"]["goal"], priors["us_calib"]["ast"]
    cg_fx, ca_fx = priors["fx_calib"]["goal"], priors["fx_calib"]["ast"]
    st = pd.concat([
        structural(rows, new, "rt_", pb.shr_goal_38, pb.shr_ast_38, cg_us, ca_us, "st_"),
        structural(rows, new, "rt_fx_", fx.fx_shr_goal_38, fx.fx_shr_ast_38, cg_fx, ca_fx, "st_fx_"),
    ], axis=1)

    out = pd.concat([new.drop(columns=K4 + ["is_home_num"]), pb, fx, st], axis=1)
    if snapshot is not None:
        out = pd.concat([out, snapshot.reindex(out.index)], axis=1)
    if us_missing is not None:
        out["us_player_missing_5"] = us_missing.reindex(out.index)
    if fit is not None:
        fit.update(fitted)
    cols = [c for c in V14_COLUMNS if c in out.columns]
    assert not out.columns.duplicated().any()
    return out[cols]


def fit_priors(rows: pd.DataFrame, fitted_shares: Dict, fpl_players: pd.DataFrame,
               blank_keys: set) -> Dict:
    """Priors as they would be fitted from this data: shares from `compute_v14_features(fit=...)`,
    calibrations from the prior seasons' goals/assists per unit of xG/xA by position."""
    cg_us, ca_us = fit_calibration(rows, US_PRIOR_SEASONS, "player_goals_scored_38", "player_xg_38",
                                   "player_assists_38", "player_xa_38")
    fm = fpl_player_matches(fpl_players, blank_keys)
    pos = rows[["season", "fpl_code", "position"]].drop_duplicates(["season", "fpl_code"])
    mm = fm[fm.season.isin(FX_PRIOR_SEASONS) & fm.expected_goals.notna()].merge(pos, on=["season", "fpl_code"])
    cg_fx, ca_fx = fit_calibration(mm, FX_PRIOR_SEASONS, "goals_scored", "expected_goals", "assists",
                                   "expected_assists")
    return {"us_share": fitted_shares["us_share"], "fx_share": fitted_shares["fx_share"],
            "us_calib": {"goal": cg_us, "ast": ca_us}, "fx_calib": {"goal": cg_fx, "ast": ca_fx}}


def priors_match(fitted: Dict, frozen: Dict = PRIORS, tol: float = 1e-9) -> List[str]:
    """Names of priors whose re-fitted value differs from the frozen one by more than `tol`."""
    bad: List[str] = []

    def walk(a, b, path):
        for k in b:
            if isinstance(b[k], dict):
                walk(a.get(k, {}), b[k], path + [str(k)])
            elif k not in a or abs(float(a[k]) - float(b[k])) > tol:
                bad.append(".".join(path + [str(k)]))

    walk(fitted, frozen, [])
    return bad
