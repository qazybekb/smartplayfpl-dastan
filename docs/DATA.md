# Data

Everything needed to retrain Dastan is in this repository. No API keys or database are
required. Optional public-source reconstruction code is documented in
[`REBUILDING_DATA.md`](REBUILDING_DATA.md).

| file | rows | size |
|---|---|---|
| `data/features.parquet` | 170,308 | 50 MB |
| `data/pre_deadline_ep_next.parquet` | 149,368 | 285 KB |
| `data/pre_deadline_signals.parquet` | 145,177 | 478 KB |
| `data/openfpl_predictions.csv` | 18,173 | 1.3 MB |
| `data/openfpl_row_keys.csv` | 18,173 | 444 KB |
| `data/players.csv` | 5,391 | 160 KB |
| `data/mappings/fpl_understat_training_snapshot.csv` | 1,681 | 93 KB |
| `data/mappings/fpl_understat_training_assignments.csv` | 4,833 | 135 KB |
| `data/mappings/fpl_understat_players.csv` | 1,681 | 93 KB |
| `data/mappings/fpl_understat_current.csv` | 654 | 57 KB |
| `docs/walkforward_predictions.parquet` | see `BASELINES.md` | |

## The repairs in the frame

The frame runs to the 2026-27 gameweeks played so far and repairs seven defects of the
earlier frame it replaced. None of them was a bug in a single row; each was a systematic
bias that the earlier frame carried into every season it touched.

| # | defect in the earlier frame | repair | columns affected |
|---|---|---|---|
| 1 | Understat player matches that Understat never published were counted as **0** xG/xA/shots/key passes/xGChain/xGBuildup before the rolling mean (2025-26 GW24 had no Understat data at all; GW25-38 lacked it for 37-42% of the players who played; 2026-27 lacked GW9-11). 2,613 played matches in total: 1,909 in 2025-26 and 704 in 2026-27 (the frame only flags played matches, so a non-player's missing row is not counted). | uncollected matches are **skipped**: a window averages the matches that were collected, and is missing if none was. `us_player_missing_5` counts them. | 30 `player_{xg,xa,shots,key_passes,xgchain,xgbuildup}_{1,3,5,10,38}` |
| 2 | Team, opponent and league-rank windows were anchored to each fixture's **kickoff**, not the gameweek deadline: 24% of team-fixture rows saw results from the same gameweek (the table at a Sunday kickoff included Saturday's games). | everything is as of the deadline; opponent features are the opponent's own deadline state. Where Understat has no row (the 2026-27 outage), FPL's own final score moves the table. | 120 `team_*`/`opp_*`, `status_league_rank`, `opp_status_league_rank` |
| 3 | FPL's `starts` is 0 for **every** player in 2022-23 GW1-15 (FPL published none), which the rolling mean read as "never starts" until GW26. | those gameweeks are missing, not 0. | `ar_starts_3/5/10` |
| 4 | The promoted clubs Coventry City, Hull City and Ipswich Town were absent from the FPL-to-Understat club names, so every `team_*` feature of their players was empty (801 player rows in 2026-27). | the three names are in `FPL_TO_UNDERSTAT`; 2026-27 rows without team features fell from 34.4% to 1.0% (GW1 promoted clubs with no Premier League history). | `team_*`, `opp_*` |
| 5 | `ar_opp_*` windows were stored as 0.0 before the defensive-contribution stat existed (2025-26). | missing before 2025-26 (and in 2025-26 GW1, whose window holds only earlier matches). | `ar_opp_dc_allowed_3/5/10`, `ar_opp_tackles_allowed_5` |
| 6 | The `-1` that marks "no snapshot" collided with a genuine `ep_next` of -1.0 (2,467 rows) and, for `chance_playing`, with "FPL silent". | presence flags and sentinel-free columns (`snap_*`, `ep_next_clean`, `sig_chance_playing_clean`). The raw columns keep their `-1`. | 4 new |
| 7 | FPL's own xG is 0.0 for **every** player in 2022-23 GW1-15 (FPL published none until GW16). | treated as missing in every FPL-xG feature. | the 106 new columns that read it |

The Understat ÷ FPL xG ratio for 2025-26 GW26-38 moves from 0.77 (deflated by defect 1)
to 1.00; a complete season such as 2024-25 reads 1.12.

The 2026-27 rows are GW1-11 (7,236 player-fixtures, 110 fixtures, no double gameweeks
yet). They are captures made by SmartPlayFPL's pipeline of the same sources the earlier
seasons come from (the FPL API, Understat, the fplcache archive), not rows rebuilt from
the pinned archive commits; see "The 2026-27 rows" below.

`features.parquet` has 406 columns: the 304 columns of the base release plus 102 added feature columns.
`dastan.data.load()` joins the pre-deadline artifacts and adds the last 14 columns
(eight `sig_*`, `ep_next`, `ar_ep_next`, and the four snapshot columns), giving the
420 columns the models score from. The reviewed dataset behind this frame has SHA-256
`0df22a1c9149ec8638593d35198f909e0dca7f2ed4c9a9ce7e3f01edce563aff` (the `load()` output,
row for row).

The walk-forward file is an evaluation artifact rather than training input. It retains
the three-seed averaged Dastan prediction, the separately fitted no-`ep_next` arm,
`p60`, actual points/minutes, position, and each public baseline for every clean
out-of-sample player-gameweek. It is the source for
`docs/baseline_benchmark.json` and can regenerate the published tables without fitting
the models again:

```bash
python -m dastan.benchmark_baselines \
  --from-predictions docs/walkforward_predictions.parquet
```

---

## 1. `features.parquet` — the training frame

One row per **player per fixture**: six completed seasons (2020-21 through 2025-26) and
2026-27 GW1-11.

Identity columns: `season`, `gameweek`, `fixture`, `fpl_code`, `position`,
`team_name`, `kickoff_time`. **Player names are not in the frame** — join
`data/players.csv` on `(season, fpl_code)`.
Targets: `target_points`, `target_bucket`, `target_minutes_ge60`, `minutes`.
Features: 392 columns, listed in `models/feature_cols.json` — the first 286
columns, then the 106 added columns in `dastan.rebuild.v14_features.V14_COLUMNS` order.

### Sources

| block | source |
|---|---|
| FPL scoring, minutes, price, ownership, transfers | the official FPL API |
| Shots, xG, xA, xGChain, xGBuildup, deep passes, PPDA | Understat |
| FPL's own xG and xA per player-match | FPL API (published from 2022-23 GW16) |
| Defensive contributions, CBIT, recoveries, tackles | FPL API (2025-26 onward) |
| Team ratings, per-90 rates, shares, structural points | derived from the two rows above; code in `dastan/rebuild/v14_features.py` |
| Rolling feature construction | [OpenFPL](https://github.com/daniegr/OpenFPL) (MIT) |

### `fpl_code`, not `element`

**FPL renumbers `element` IDs every season.** Player 233 in 2023-24 is a different human
from player 233 in 2024-25. Joining on `element` across seasons silently mixes players
together and produces rolling features that are an average of two careers.

`fpl_code` is stable across seasons and is the join key everywhere in this repo.
**1,130 of the 1,959 players in this dataset had their `element` id change between
seasons** — joining on it merges careers together.

`data/players.csv` maps `(season, fpl_code)` to a name and position. It deliberately
carries **no club column**: 3,683 rows belong to players who changed club mid-season, and
the frame's own per-gameweek `team_name` is correct for those where a season-level
lookup would not be. Use `team_name` from the frame.

### FPL to Understat identities

`data/mappings/fpl_understat_training_snapshot.csv` publishes the exact 1,681-player
identity snapshot present in the release (including the 2026-27 players
Understat covers). It intentionally retains two identities later
confirmed to be wrong. `fpl_understat_training_assignments.csv` records the precise
season/gameweek intervals in which those IDs were attached to rows; use both artifacts
for release reconstruction.

`data/mappings/fpl_understat_players.csv` applies the evidence-backed audit and is the
map recommended for new joins. Load it with `dastan.mappings.load()`. Use
`load_training()` and `load_training_assignments()` only when reproducing the historical
release. The 2026-27 roster map covers 627 of 654 players and keeps 27 unresolved rather
than guessing by name.

The exact snapshot contains three Understat IDs associated with six FPL-code rows
(the 2026-27 additions introduce no new shared ID). Two
shared IDs are the audited mistakes; the remaining pair is two FPL spellings of Kaine
Kesler-Hayden. See [`data/mappings/README.md`](../data/mappings/README.md) for the audit,
confidence levels, current-roster provenance, and reverse-join rules. `understat_id` is
an identity key, not a model feature.

### Deadline anchoring

The frame is **already anchored** — every fixture in a gameweek carries the history that
existed at that gameweek's deadline. `data.assert_deadline_anchored` enforces it and is
called on every load.

If you rebuild the frame from other sources, this is the property to get right. Rolling
features shifted by kickoff let the second fixture of a double gameweek see the first
fixture's result, which nobody had when the squad was locked. On this data, **6,958
player-gameweeks have more than one fixture and 40.6% of them carried different rolling
values across those fixtures** before the fix.

### Columns present but deliberately unused

`starts`, `defensive_contribution`, `cbit`, `recoveries`, `tackles` describe **the
gameweek being predicted**. They are 100% zero whenever the player recorded zero minutes
and correlate 0.60–0.90 with minutes. They are in the frame so the rolling versions can
be rebuilt; **using them directly is leakage.**

---

## 2. The pre-deadline artefacts

These are the reason Dastan can use FPL's own projection and availability flags without
leaking.

Both are derived from [Randdalf/fplcache](https://github.com/Randdalf/fplcache)
(Unlicense — public domain), a daily archive of the FPL bootstrap endpoint.

### The acceptance test

A snapshot is used for a gameweek **only if all three hold**:

1. it names that gameweek as `is_next`,
2. its recorded deadline for that gameweek matches ours,
3. it was captured **strictly before** that deadline.

Anything else is discarded. There is no backfill and no interpolation. This is the whole
reason these columns are features rather than answers.

Resulting capture ages:

| artefact | rows | median age before deadline | max | after deadline |
|---|---|---|---|---|
| `pre_deadline_ep_next` | 149,368 | 4.37 h | 12.4 h | **0** |
| `pre_deadline_signals` | 145,177 | 4.35 h | 12.4 h | **0** |

The 12.4 h maximum is the 2026-27 GW10 snapshot; every snapshot through 2025-26 is within
6.2 h of its deadline. The 2026-27 rows alone have a median of 4.5 h.

### `pre_deadline_ep_next.parquet`

FPL's own published projection for the coming gameweek — the number shown in the app.
It is both a feature and the most meaningful external benchmark.

Coverage is 2020-21 partially and ~99.4% for later seasons.

### `pre_deadline_signals.parquet`

Eight fields from the same snapshots. The published artifact starts in 2021-22; the six
2020-21 gameweeks available in the archive are deliberately excluded from this release.

| column | meaning | informative on |
|---|---|---|
| `sig_status_risk` | FPL status as an ordinal: available 0 → unavailable 4 | 32.0% |
| `sig_chance_playing` | `chance_of_playing_next_round` | 62.0% |
| `sig_has_news` | whether news text is attached | 32.0% |
| `sig_pens_order` | declared penalty-taker order | 7.7% |
| `sig_fk_order` | declared free-kick order | 8.8% |
| `sig_corners_order` | declared corner order | 10.8% |
| `sig_age_years` | age at the deadline | 30.7% |
| `sig_days_at_club` | days since joining | 34.7% |

Only the first three (and the columns derived from them, below) are in the model. The
rest were measured and rejected — see [FEATURES.md](FEATURES.md).

`sig_has_news` is **99.97% identical** to `sig_status_risk > 0` (38 differing rows in
145,177). It is retained because it was part of the family that was measured, but it
carries essentially no independent information.

### Missing is `-1`, never `0` — and now also flagged

57,393 of the 170,308 frame rows carry a genuine `ep_next` of exactly zero: a snapshot
exists (`snap_ep_missing == 0`) and its value is 0.0, FPL expecting nothing from the
player. Filling absent snapshots with `0` would make those indistinguishable, teaching
the model that "we have no data" and "FPL expects nothing" are the same event.

`data.load()` fills every joined raw column with `-1`. That sentinel is itself ambiguous:
2,467 rows carry a genuine `ep_next` of **-1.0**, and for `chance_playing` the value -1
means both "no snapshot" and "FPL stated nothing". The frame therefore adds four columns, computed
in `load()` from whether a snapshot exists for the row:

| column | meaning |
|---|---|
| `snap_ep_missing`, `snap_sig_missing` | 1 where there is no pre-deadline snapshot (20,962 and 25,154 rows; 2020-21 is 83% and 100% missing, every later season under 1%) |
| `ep_next_clean` | `ep_next`, missing where there is no snapshot, so a real -1.0 survives |
| `sig_chance_playing_clean` | 100 when FPL is silent and the player is available, the stated chance otherwise, missing where there is no snapshot |

**Missing values are not zero-filled when the models read them.** Every member of the
released model was trained with missing values kept as NaN, and the release declares it
(`missing_policy` is `nan` in `models/a5/manifest.json`; `dastan.predictor.Dastan`
applies it). `dastan.model.design_matrix` is the single place that turns a frame into an
XGBoost matrix under a policy. Release 1.3.0 adds no data: its 11 ownership and price
features are computed from columns already in the frame
(`dastan.a5.add_features`, [FEATURES.md](FEATURES.md)), and `dastan.a5.load()` returns
that frame with those 11 features and four position flags added.

---

## 3. `openfpl_predictions.csv`

OpenFPL's predictions for 2025-26 GW1-24, produced by running the published OpenFPL
model under its published regime (train 2020-21..2023-24, early stop 2024-25). Used by
`dastan.benchmark_openfpl` so both models are scored on identical rows.

`openfpl_row_keys.csv` maps `(element, gameweek)` to
`(season, gameweek, fixture, fpl_code)`, because of the ID-renumbering issue above.

**The `ep_next` column in `openfpl_predictions.csv` is not provenance-checked** and some
of it was captured after the deadline it describes. Use
`pre_deadline_ep_next.parquet` for any honest FPL comparison. This is not hypothetical:
the unchecked version scores an NDCG@10 of 0.4062 against the checked version's 0.2939.

---

## 4. The 2026-27 rows

Everything before 2026-27 can be traced to the pinned `vaastav/Fantasy-Premier-League` and
`Randdalf/fplcache` commits in `data/source_pins.json`. The 2026-27 GW1-11 rows cannot:
those pins were reviewed on 2026-08-08, before the season started.

The 2026-27 frame rows, `pre_deadline_ep_next` and `pre_deadline_signals` for GW1-11 were
captured by SmartPlayFPL's production pipeline from the same three upstream sources — the
FPL API (results, minutes, FPL xG/xA and defensive statistics), Understat (team and player
matches, with the GW9-11 outage described above) and the FPL bootstrap endpoint (the
snapshot rows record `source = Randdalf/fplcache` and a `snapshot_path`). They are
published under the same provenance rule as every earlier row (named `is_next`, matching
deadline, captured before it; no row is after its deadline).

No new third-party source is introduced by this data: nothing in the frame comes from a
bookmaker, odds feed or any provider other than the three above.

What is **not** claimed: that the 2026-27 rows can be rebuilt byte-for-byte from the
pinned archives. `source_pins.json` has not been advanced, and `python -m dastan.datasets`
reconstructs the six completed seasons only (see
[`REBUILDING_DATA.md`](REBUILDING_DATA.md)). Eleven 2026-27 `player_name` values are
placeholders (`FPL element N`): those players joined FPL after the captured roster and the
public registry has no name for them.

---

## 5. Rebuilding

The raw-source builders are included under `dastan/rebuild`. A full reconstruction uses
pinned Vaastav and fplcache commits plus cached Understat fallbacks for incomplete
histories:

```bash
python -m pip install -r requirements-data.txt
python -m dastan.datasets verify
python -m dastan.datasets all
python -m dastan.datasets compare .cache/rebuilt-data
```

`verify` is the exact offline release check. `all` reconstructs a candidate without
overwriting `data/`. Understat can apply corrections after the release, so the comparison
reports key/schema agreement, numeric drift, semantic equality, and byte equality
separately. Source and output manifests contain SHA-256 hashes for every run.

Commands, source pins, the 406-column pipeline, cache behavior, and exactness
boundaries are in
[`REBUILDING_DATA.md`](REBUILDING_DATA.md).

---

## 6. Licensing

| component | licence |
|---|---|
| this repository (code, weights, derived data) | MIT |
| OpenFPL feature engineering | MIT |
| Vaastav FPL archive code/repository | MIT |
| fplcache snapshot archive | Unlicense (public domain) |
| understatAPI client | MIT |
| FPL and Understat source data | see their respective terms |

Not affiliated with the Premier League or Fantasy Premier League. The derived data here
is aggregated and transformed, not a redistribution of any provider's raw feed.
