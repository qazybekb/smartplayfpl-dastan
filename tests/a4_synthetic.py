"""A small synthetic league, rich enough to exercise every A4 code path.

Six clubs, three seasons, double round robin (10 matchdays), one double-gameweek fixture, an FPL-xG
blank stretch at the start of the first season and a stretch where Understat published nothing.
Everything is random but seeded, so the live-vs-training test is exact and repeatable.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from dastan.rebuild import v14_features as v14

TEAMS = ["Ajax", "Brent", "Chel", "Derby", "Everton", "Fulham"]
SEASONS = ["2022-23", "2023-24", "2024-25"]
POSITIONS = ["GKP", "DEF", "DEF", "MID", "MID", "FWD"]


def _schedule(season_idx: int):
    """(gameweek, home, away, kickoff) with a DGW second fixture in matchday 5."""
    t0 = pd.Timestamp("2022-08-06T14:00:00Z") + pd.DateOffset(years=season_idx)
    rounds = []
    teams = list(TEAMS)
    n = len(teams)
    for r in range(n - 1):      # circle method
        pairs = [(teams[i], teams[n - 1 - i]) for i in range(n // 2)]
        rounds.append(pairs)
        teams = [teams[0]] + [teams[-1]] + teams[1:-1]
    fixtures = []
    for leg in range(2):
        for r, pairs in enumerate(rounds):
            gw = leg * (n - 1) + r + 1
            for j, (a, b) in enumerate(pairs):
                home, away = (a, b) if leg == 0 else (b, a)
                kick = t0 + pd.Timedelta(days=7 * (gw - 1), hours=2 * j)
                fixtures.append((gw, home, away, kick))
    # a double gameweek: two clubs that do NOT meet in matchday 5 play each other three days later
    first, second = rounds[4][0][0], rounds[4][1][0]
    fixtures.append((5, first, second, t0 + pd.Timedelta(days=7 * 4 + 3)))
    return fixtures


def build_league(seed: int = 7):
    """Returns (frame, understat, sides_rows) where frame has one row per player-fixture."""
    rng = np.random.default_rng(seed)
    rows, us = [], []
    fid = 0
    for si, season in enumerate(SEASONS):
        for gw, home, away, kick in sorted(_schedule(si), key=lambda f: (f[3], f[1])):
            fid += 1
            goals_h, goals_a = int(rng.poisson(1.5)), int(rng.poisson(1.2))
            xg_h, xg_a = float(rng.gamma(4, 0.37)), float(rng.gamma(4, 0.3))
            us_published = not (season == SEASONS[-1] and 8 <= gw <= 9)      # an Understat outage
            for team, opp, is_home, g_for, g_ag, xg_for, xg_ag in (
                    (home, away, 1, goals_h, goals_a, xg_h, xg_a), (away, home, 0, goals_a, goals_h, xg_a, xg_h)):
                if us_published:
                    us.append({"season": season, "match_date": kick.normalize(), "understat_team": team,
                               "is_home": bool(is_home), "scored": g_for, "missed": g_ag, "xg": xg_for, "xga": xg_ag,
                               "deep": int(rng.integers(2, 10)), "deep_allowed": int(rng.integers(2, 10)),
                               "ppda_att": float(rng.uniform(6, 14)), "ppda_def": float(rng.uniform(6, 14)),
                               "ppda_allowed_att": float(rng.uniform(6, 14)), "ppda_allowed_def": float(rng.uniform(6, 14)),
                               "pts": 3 if g_for > g_ag else (1 if g_for == g_ag else 0)})
                # FPL published no xG for the first three matchdays of the first season
                blank = season == SEASONS[0] and gw <= 3
                share = rng.dirichlet(np.ones(len(POSITIONS)) * 2)
                for pi, pos in enumerate(POSITIONS):
                    minutes = int(rng.choice([0, 30, 70, 90], p=[0.1, 0.1, 0.2, 0.6]))
                    rows.append({
                        "season": season, "gameweek": gw, "fixture": fid, "is_home_num": is_home,
                        "fpl_code": 1000 * (TEAMS.index(team) + 1) + pi, "team_name": team, "us_opponent": opp,
                        "kickoff_time": kick, "position": pos, "minutes": minutes,
                        "expected_goals": 0.0 if blank else float(xg_for * share[pi] * (minutes > 0)),
                        "expected_assists": 0.0 if blank else float(xg_for * share[(pi + 1) % 6] * 0.6 * (minutes > 0)),
                        "goals_scored": int(rng.poisson(0.2 + 0.2 * (pos in ("MID", "FWD")))),
                        "assists": int(rng.poisson(0.2)),
                        "fpl_h_score": goals_h, "fpl_a_score": goals_a,
                    })
    frame = pd.DataFrame(rows)
    frame["kickoff_time"] = pd.to_datetime(frame.kickoff_time, utc=True)
    understat = pd.DataFrame(us)
    understat["match_date"] = pd.to_datetime(understat.match_date, utc=True)
    return add_base_columns(frame, rng), understat


def add_base_columns(frame: pd.DataFrame, rng) -> pd.DataFrame:
    """Release-style windows, constant across a player's fixtures in a gameweek (deadline-anchored)."""
    frame = frame.sort_values(["fpl_code", "kickoff_time"]).reset_index(drop=True)
    stats = ["xg", "xa", "shots", "key_passes", "bps", "fpl_points"]
    per_player = {}
    for code, g in frame.groupby("fpl_code"):
        base = {}
        for k in (5, 10, 38):
            base[f"player_minutes_played_{k}"] = g.minutes.shift(1).rolling(k, min_periods=1).mean()
            for s in stats:
                noise = pd.Series(rng.gamma(2, 0.3, len(g)), index=g.index)
                if s in ("bps", "fpl_points"):
                    noise = noise * 20
                base[f"player_{s}_{k}"] = noise.shift(1).rolling(k, min_periods=1).mean()
            base[f"player_goals_scored_{k}"] = g.goals_scored.shift(1).rolling(k, min_periods=1).mean()
            base[f"player_assists_{k}"] = g.assists.shift(1).rolling(k, min_periods=1).mean()
        per_player[code] = pd.DataFrame(base, index=g.index)
    base_df = pd.concat(per_player.values()).sort_index()
    frame = pd.concat([frame, base_df], axis=1)
    cols = [c for c in frame.columns if c.startswith("player_")]
    keys = ["season", "gameweek", "fpl_code"]
    frame = frame.sort_values(["season", "gameweek", "fpl_code", "kickoff_time"], kind="mergesort")
    frame[cols] = frame.groupby(keys, sort=False)[cols].transform("first")          # deadline anchoring
    frame = frame.sort_index()
    frame["p60_5"] = rng.uniform(0, 1, len(frame))
    frame["p60_5"] = frame.groupby(keys).p60_5.transform("first")
    frame["e_minutes_5"] = frame["p60_5"] * 80
    frame["us_player_missing_5"] = 0.0
    frame["understat_id"] = np.nan
    return frame
