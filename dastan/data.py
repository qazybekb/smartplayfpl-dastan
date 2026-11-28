"""Loading the frame, and the one correctness property it must satisfy.

The training frame is one row per player per fixture: six completed seasons plus the
2026-27 gameweeks played so far (170,308 rows in the A4 release; the exact count is the
season registry's `release_rows`). It carries rolling historical features, the
pre-deadline snapshot columns, and targets.

Everything here exists to protect a single invariant: **a feature vector may only
contain information that existed at the deadline the squad was picked for.** That is
harder than it sounds, and the subtle violation is documented in `anchor_to_deadline`
below.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .rebuild import v14_features, v14_frame
from .seasons import load_registry

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

FRAME = DATA / "features.parquet"
EP_NEXT = DATA / "pre_deadline_ep_next.parquet"
SIGNALS = DATA / "pre_deadline_signals.parquet"
FEATURE_COLS = ROOT / "models" / "feature_cols.json"

_REGISTRY = load_registry()
SEASONS = list(_REGISTRY["release_seasons"])
EXPECTED_ROWS = int(_REGISTRY["release_rows"])

# Rolling-history columns. `opp_` is deliberately excluded: opponent form genuinely
# differs between the two fixtures of a double gameweek and must not be flattened.
HISTORY_PREFIXES = ("player_", "team_", "ar_", "cx_", "p_any_", "p60_", "e_minutes_")


def anchor_to_deadline(df: pd.DataFrame, cols: list[str] | None = None) -> pd.DataFrame:
    """Give every fixture in a gameweek the history that existed at its deadline.

    This is the least obvious source of leakage in the whole pipeline, and it is
    worth understanding before trusting any FPL model, including this one.

    Rolling features are normally built by shifting one row back in time, ordered by
    kickoff. That correctly keeps a fixture out of its own feature vector. But FPL
    squads are locked at a *deadline*, not at a kickoff, and in a double gameweek two
    fixtures share one deadline. Sorted by kickoff, the second fixture's "previous
    match" is the first fixture of the same gameweek -- a result nobody had seen when
    the squad was picked. The model then learns from the answer key.

    Measured on this frame: 6,958 player-gameweeks contain more than one fixture, and
    **40.6% of them carried different rolling values across those fixtures** before
    this fix.

    The correction is to broadcast the earliest fixture's historical values across the
    whole gameweek. That fixture's shifted window contains exactly the matches
    completed before the deadline, so it is the right snapshot for every fixture in it.
    """
    if cols is None:
        cols = [c for c in df.columns if c.startswith(HISTORY_PREFIXES)]
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return df
    out = df.sort_values(["season", "gameweek", "fpl_code", "kickoff_time"],
                         kind="mergesort").copy()
    # transform("first") on a kickoff-sorted frame == the earliest fixture's value
    out[cols] = out.groupby(["season", "gameweek", "fpl_code"], sort=False)[cols].transform("first")
    return out.sort_index()


def assert_deadline_anchored(df: pd.DataFrame, cols: list[str] | None = None) -> None:
    """One player, one deadline, one history. Raises if that is violated."""
    check_v14 = cols is None
    if cols is None:
        cols = [c for c in df.columns if c.startswith(HISTORY_PREFIXES)]
    cols = [c for c in cols if c in df.columns]
    if check_v14:
        v14_frame.assert_history_features_anchored(df)
    dup = df[df.duplicated(["season", "gameweek", "fpl_code"], keep=False)]
    if dup.empty:
        return
    worst = dup.groupby(["season", "gameweek", "fpl_code"])[cols].nunique().max()
    bad = worst[worst > 1]
    if len(bad):
        raise RuntimeError(
            f"{len(bad)} history columns differ within a player-gameweek -- the frame "
            f"is not deadline-anchored. Worst: {bad.sort_values(ascending=False).head(5).to_dict()}")


# Pre-deadline snapshot columns, joined from separate artefacts. Provenance for these
# is strict and is described in docs/DATA.md: a snapshot is used only if it names the
# gameweek as `is_next`, agrees on its deadline, and was captured before it.
CANDIDATES = {
    "availability": {
        "art": SIGNALS, "on": ["season", "gameweek", "fpl_code"],
        "cols": ["sig_status_risk", "sig_chance_playing", "sig_has_news"]},
    "set_pieces": {
        "art": SIGNALS, "on": ["season", "gameweek", "fpl_code"],
        "cols": ["sig_pens_order", "sig_fk_order", "sig_corners_order"]},
    "biographical": {
        "art": SIGNALS, "on": ["season", "gameweek", "fpl_code"],
        "cols": ["sig_age_years", "sig_days_at_club"]},
}
EP = {"art": EP_NEXT, "on": ["season", "gameweek", "fpl_code"], "cols": ["ep_next"]}

SHIPPED_CANDIDATES = ["availability"]

# Columns that carry the availability snapshot, including the A4 flags derived from it.
# The ablation arm removes all of them, not just the three raw `sig_*` columns.
AVAILABILITY_COLUMNS = (
    CANDIDATES["availability"]["cols"] + ["sig_chance_playing_clean", "snap_sig_missing"]
)
# Everything computed from FPL's `ep_next`. The "without ep_next" arm must drop all of them:
# `ep_next_clean` is the same number with the -1 sentinel removed.
EP_NEXT_COLUMNS = ("ar_ep_next", "ep_next_clean", "snap_ep_missing")


def load(
    candidates=tuple(CANDIDATES),
    check_rows: bool = True,
    data_dir: Path | str | None = None,
) -> pd.DataFrame:
    """The frame with every snapshot artefact joined.

    Raw snapshot columns keep the historical convention, **-1, never 0**: 54,430 rows
    carry a genuine `ep_next` of exactly zero (FPL expecting nothing from a player), and
    filling absent snapshots with 0 would teach the model that "we have no data" and "FPL
    expects nothing" are the same event.

    The -1 is still ambiguous (a genuine `ep_next` of -1.0 exists; `chance_playing` uses -1
    for both "no snapshot" and "FPL silent"), so A4 adds four columns that separate the
    cases: `snap_ep_missing`, `snap_sig_missing`, `ep_next_clean` and
    `sig_chance_playing_clean`, which are NaN where there is no snapshot.
    """
    base = Path(data_dir) if data_dir is not None else DATA
    frame_path = base / FRAME.name
    df = pd.read_parquet(frame_path)
    if check_rows and len(df) != EXPECTED_ROWS:
        raise RuntimeError(f"expected {EXPECTED_ROWS:,} rows, got {len(df):,}")
    assert_deadline_anchored(df)
    n0 = len(df)

    wanted: dict = {}
    for name in list(candidates) + ["__ep__"]:
        spec = EP if name == "__ep__" else CANDIDATES[name]
        artifact = base / Path(spec["art"]).name
        wanted.setdefault((artifact, tuple(spec["on"])), []).extend(spec["cols"])

    for (art, on), cols in wanted.items():
        a = pd.read_parquet(art)[list(on) + cols].drop_duplicates(subset=list(on))
        df = df.merge(a, on=list(on), how="left", validate="many_to_one")
        if len(df) != n0:
            raise RuntimeError(f"{Path(art).name} join fanned out: {n0:,} -> {len(df):,}")
        for c in cols:
            df[c] = df[c].fillna(-1.0)
    df["ar_ep_next"] = df["ep_next"]
    return _add_snapshot_flags(df, base)


def _add_snapshot_flags(df: pd.DataFrame, base: Path) -> pd.DataFrame:
    """snap_*_missing, ep_next_clean, sig_chance_playing_clean (A4)."""
    if not {"sig_chance_playing", "sig_status_risk", "ep_next"} <= set(df.columns):
        return df                      # availability family not loaded: nothing to disambiguate
    keys = ["season", "gameweek", "fpl_code"]
    n0 = len(df)
    ep = pd.read_parquet(base / EP_NEXT.name)[keys].drop_duplicates().assign(_ep=1)
    sg = pd.read_parquet(base / SIGNALS.name)[keys].drop_duplicates().assign(_sg=1)
    present = df[keys].merge(ep, on=keys, how="left").merge(sg, on=keys, how="left")
    if len(present) != n0:
        raise RuntimeError(f"snapshot presence join fanned out: {n0:,} -> {len(present):,}")
    flags = v14_features.snapshot_flags(
        ep_next=df["ep_next"], ep_present=present["_ep"].notna().to_numpy(),
        chance_playing=df["sig_chance_playing"], status_risk=df["sig_status_risk"],
        sig_present=present["_sg"].notna().to_numpy())
    return pd.concat([df.drop(columns=[c for c in flags.columns if c in df.columns]), flags], axis=1)


def feature_sets(df: pd.DataFrame, candidates=SHIPPED_CANDIDATES):
    """(features without the availability family, all shipped features).

    The A4 availability family is the three raw `sig_*` columns plus the two A4 columns
    derived from the same snapshot (`sig_chance_playing_clean`, `snap_sig_missing`).
    """
    shipped = [c for c in json.loads(FEATURE_COLS.read_text()) if c in df.columns]
    extra = set(AVAILABILITY_COLUMNS) if "availability" in candidates else set()
    return [c for c in shipped if c not in extra], shipped


def shipped_features(df: pd.DataFrame) -> list[str]:
    """Exactly the 392 columns the released weights were trained on, in order.

    That is the 286 v13 features followed by the 106 A4 columns.
    """
    cols = json.loads(FEATURE_COLS.read_text())
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise RuntimeError(f"frame is missing {len(missing)} shipped features: {missing[:5]}")
    return cols
