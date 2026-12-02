# Features

Release 1.3.0 reads **403 inputs** per player-fixture: the 392 base features and 11 ownership and price features computed from three of them. The three
LightGBM members also read four position flags (407 columns), and one of them, STACKR,
two more (409): the out-of-fold chances of playing and of playing 60 minutes. This file
says where each input comes from, then keeps the history of the 392 base features and,
more usefully, the eleven candidate families that were tested, with numbers: nine were
left out of the model, and two are in it.

| member | columns | what |
|---|---:|---|
| A4R (XGBoost, one model set per position) | 403 | 392 base + 11 ownership and price |
| TWR, HURR (LightGBM) | 407 | 403 + 4 position flags |
| STACKR (LightGBM) | 409 | 407 + chance of playing + chance of playing 60 minutes (out-of-fold) |

`models/a5/config.json` fixes the lists and their order, and order matters. Missing
values stay NaN in every column.

## How 1.3.0 uses the 392 base features

All four members read all of them: the frame (`data/features.parquet` plus the two
pre-deadline tables, 420 columns after `dastan.data.load()`, of which the models read
392) with its repairs ([DATA.md](DATA.md)). Everything below the next two sections says
where those 392 come from and which candidate families were tested and left out. The
measurements in it were made on earlier XGBoost models, during feature screening; they
are the reason a feature is in or out, not accuracy figures for the final model.

## The 11 ownership and price features

Three of the base columns are raw FPL fields: `selected` (how many managers own the
player), `value` (price) and `transfers_balance` (transfers in minus transfers out for
the gameweek). They were already inputs, as raw numbers. The trouble with raw
ownership is that it does not keep its scale: the number of FPL managers changes from
season to season (4.8 million at 2020-21 GW1, 13.1 million at the 2025-26 peak), so
`selected = 2,000,000` means a different thing in different years. The 11 features
re-express the same three fields on scales that do not drift. All are computed by
`dastan.a5.add_features` and are known before the gameweek deadline.

`managers` below is the number of managers: for each gameweek, the sum of `selected`
over players divided by 15 (each squad holds 15 players), then the running maximum
over the season so far, because a blank gameweek lists fewer players and would make
the sum dip.

| feature | definition |
|---|---|
| `i1_own` | `selected` / `managers`: the share of managers who own the player |
| `i1_logown` | log of `i1_own`, with `i1_own` floored at 0.00001 |
| `i1_tb` | `transfers_balance` / `managers` |
| `i1_tb_rel` | `transfers_balance` / (`selected` + 0.002 × `managers`): transfers relative to the player's own ownership |
| `i1_own_rk` | percentile rank of `selected` within the season, gameweek and position |
| `i1_tb_rk` | percentile rank of `transfers_balance`, same grouping |
| `i1_val_rk` | percentile rank of `value`, same grouping |
| `i1_val_z` | (`value` − the group mean) / the group standard deviation, same grouping |
| `i1_own_team` | `selected` / the sum of `selected` over the player's side in that fixture |
| `i1_val_team_rk` | percentile rank of `value` within the player's side in that fixture |
| `i1_val_chg` | `value` minus the player's first `value` of the season |

"Within the season, gameweek and position" means each gameweek is ranked against that
gameweek's own pool, so a rank never compares one season's crowd with another's. The
player's side is the team he plays for in that fixture. Because `managers`, the ranks
and the first price all use rows around the target row, **compute these on the whole
frame before filtering it** (`dastan.a5.load()` does): a frame holding one gameweek
gives them different values from the ones the models learned on.

In the research that chose this model, the gain came from two data changes, not from a
different model type: these ownership and price features, and refitting on the
early-stopping rows ([METHODOLOGY.md](METHODOLOGY.md) §10). Removing price and ownership
raised the validation error by 0.0073; it was one of the sets the reduction study could
not remove (availability cost 0.0155).

**Live caution.** The frame holds exact ownership counts. FPL's public bootstrap
endpoint publishes ownership only as a percentage to one decimal place, so a frame
built from it holds ownership quantised to 0.1% of managers. In a check against the
exact counts, the ranks of `i1_own` agreed at Spearman 0.987, but the values differ
most for lightly owned players, and `i1_logown` differed by as much as 3.9 in log
terms. `transfers_balance` taken hours before the deadline is also a partial count of
the gameweek's transfers (Spearman 0.990 against the full count). Anyone scoring live
with the released weights should expect that gap.

## Position flags

`pos_GKP`, `pos_DEF`, `pos_MID`, `pos_FWD`: one if the player holds that position, zero
otherwise (`dastan.model.POSITIONS` order). Only the LightGBM members read them. A4R
trains a separate set of models for each position and needs no flag.

---

## The 392 base features

| block | count | origin |
|---|---|---|
| Player rolling | 115 | **OpenFPL** — 23 stats × 5 windows |
| Team rolling | 60 | **OpenFPL** — 12 stats × 5 windows |
| Opponent rolling | 60 | OpenFPL, extended (they ship 10 stats; 2 added) |
| Availability | 9 | Dastan — `p_any` / `p60` / `e_minutes` over 3, 5, 10 |
| Flat context | 6 | Dastan — price, ownership, transfer balance, venue, ranks |
| Defensive-contribution families | 27 | Dastan — `ar_defensive_contribution_*`, `ar_cbit_*`, `ar_recoveries_*`, `ar_tackles_*`, `ar_dc_*`, `ar_opp_dc_allowed_*`, `ar_opp_tackles_allowed_5` |
| Start rate | 3 | Dastan — `ar_starts_3/5/10` |
| Rest and congestion | 2 | Dastan — `ar_rest_days`, `ar_team_matches_14d` (the `F4_congestion` family, see below) |
| Pre-deadline `ep_next` | 1 | FPL's own projection, provenance-checked |
| Pre-deadline availability signals | 3 | FPL bootstrap — status, chance of playing, news |
| **Subtotal** | **286** | |
| team ratings and match probabilities | 20 | Dastan — `rt_*`, `rt_fx_*` |
| Understat coverage flags | 2 | Dastan — `us_hist_complete_5`, `us_player_missing_5` |
| per-90 rates and shrunk shares (Understat) | 22 | Dastan — `p90_*`, `shr_*` |
| FPL xG/xA windows, per-90, shares | 28 | Dastan — `fx_*`, `fx_p90_*`, `fx_shr_*` |
| team and opponent FPL-xG windows | 20 | Dastan — `fxt_*`, `fxo_*` |
| structural expected points | 10 | Dastan — `st_*`, `st_fx_*` |
| snapshot flags and sentinel-free columns | 4 | Dastan — `snap_*`, `ep_next_clean`, `sig_chance_playing_clean` |
| **Total** | **392** | |

The repairs that changed the first 286 columns in place are in [DATA.md](DATA.md).

Rolling windows are `[1, 3, 5, 10, 38]` — last match, short form, medium form, long
form, and a full-season prior. Every rolling column is shifted so a fixture can never
contain its own result, and then **deadline-anchored** so it cannot contain the result
of an earlier fixture in the same gameweek (see METHODOLOGY §4).

### The one that surprised us

`ar_defensive_contribution_*`, `ar_cbit_*`, `ar_recoveries_*`, `ar_tackles_*` — player
defensive workload — is the **strongest single family in the model at +0.0171**. An
earlier, broken measurement had reported it at −0.0084 and it was excluded on that
basis. Defensive contributions became a scoring category in 2025-26 and the model was
blind to them.

### Pre-deadline signals, and why provenance is the whole game

Three columns from the FPL bootstrap: `status` (mapped to an ordinal risk),
`chance_of_playing_next_round`, and whether news text is attached. Worth **+0.0064**
pooled across three independent windows (the defensive-workload family above measured
larger, at +0.0171).

The gain sits almost entirely in the `all` cohort and is ~0 on `starters`. That is
exactly what the mechanism predicts: a flag tells you **whether** a player features,
not how he ranks among those who do. A family that helps where its mechanism says it
should is more believable than one that merely scores well.

**These are only usable because of when they were captured.** A snapshot is accepted
only if it names the gameweek as `is_next`, agrees on its deadline, **and predates it**.
Median capture is about 4.4 hours before the deadline (4.35 for these three columns);
zero rows come from after it. Without that check these columns are the answer key, not a
feature — see [DATA.md](DATA.md).

Missing values are **−1, never 0**. 57,393 of the 170,308 frame rows carry a genuine
`ep_next` of exactly zero (a snapshot exists and its value is 0.0); collapsing "no snapshot" into "FPL expects nothing" teaches the model that two
very different events are the same.

---

## What the 106 added columns are

All arithmetic is in `dastan/rebuild/v14_features.py`, evaluated as of each gameweek's
deadline from strictly earlier matches. The only fitted constants (position priors and
goal/xG calibrations) are frozen from 2020-21..2023-24, a window that precedes every
evaluation block, and the builder refuses to run if refitting them from the frame
disagrees.

**Team ratings (`rt_*`, `rt_fx_*`, 20).** Multiplicative attack and defence ratings in the
style of AIrsenal's `XGTeamModel`: expected goals for a side = home/away base rate ×
own attack × opponent defence, with exponential decay 0.6 per year over three years of
matches and a prior worth five matches. Fitted twice, once on Understat xG and once on
the FPL-published xG (where FPL published it). Each fixture then gets Poisson
probabilities: clean sheet, two-plus goals, win, and expected goals-conceded penalty.
`us_hist_complete_5` is the share of a team's last five matches that carry Understat xG,
so the model can tell a rating built on a gap from a full one.

**Rates and shares (`p90_*`, `shr_*`, `fx_*`).** Per-90 rates of xG, xA, shots, key
passes, BPS and FPL points over 5/10/38 matches, set to missing below 90 minutes of
evidence. Shares of team xG/xA are shrunk towards a position prior by exposure, with
AIrsenal-style prior weights (GK 700 / DEF 15 / MID 6 / FWD 60). An unknown window stays
unknown; it is never replaced by the position average.

**Structural points (`st_*`, `st_fx_*`).** Expected goal and clean-sheet points per 90
from rating × share × points-per-goal, and the same combined with the 60-minute
probability and expected minutes.

**FPL xG windows (`fx_*`, `fxt_*`, `fxo_*`).** FPL publishes xG and xA per player-match
(from 2022-23 GW16; the archive stores 0.0 for everyone before that, which is treated as
missing). Rolling windows for the player, his team and the opponent.

## Rejected — measured, with numbers

Every family here was implemented and measured. The first table was screened at three
seeds against the 0.0061 noise floor; the second was measured under an earlier protocol
(see below). Nine of the eleven families are not in the model. Two are, and the tables
say why: `dc_threshold` (the six `ar_dc_hit_rate_*` and `ar_dc_near_rate_*` columns) is
retained, and `congestion` ships as `F4_congestion`. Published because knowing what has
already failed is more valuable than another list of what worked, and because several of
these sound obviously good.

### Tested against the model at the time

| family | columns | all | verdict |
|---|---|---|---|
| **biographical** — age at deadline, days since joining club | 2 | +0.0021 | below noise floor |
| **set_pieces** — declared penalty / free-kick / corner order | 3 | +0.0003 | below noise floor |
| **crowd** — behind-closed-doors and limited-capacity regime | 2 | −0.0018 | rejected |
| **travel** — away-team travel distance in km | 1 | −0.0041 | rejected |
| **kickoff** — hour, day of week, lunchtime/evening flags | 5 | −0.0057 | rejected, actively harmful |
| **rest_diff** — rest days, opponent rest days, differential | 3 | −0.0064 | rejected, worst of the six |

**`set_pieces` is the instructive one.** Declared taker order sounds strictly better
than penalty share inferred from history — it is known before the player has taken
anything. It measured +0.0003. Five windows of scoring history has already learned who
takes penalties, and only 7–10% of rows are designated takers at all. Redundancy beats
plausibility.

**`crowd` is the other one.** Home advantage really does invert in empty stadiums
(−0.05 versus +0.41). The effect is real and the feature is still worthless, because
rolling team form computed during that period already contains it. See METHODOLOGY §7.

**`biographical`** failed partly on coverage: `birth_date` is populated on only 27% of
rows.

### Tested earlier, under a protocol now known to be unreliable

These were screened before the harness defects were found, so treat them as *unproven*
rather than *disproven*. Re-testing them properly is a genuinely open contribution.

| family | reported | status |
|---|---|---|
| `history_depth` — deeper rolling windows | −0.0117 | not re-run |
| `opp_position_concession` — goals conceded to each position | −0.0058 | not re-run |
| `pen_share` — penalty share inferred from history | −0.0033 | superseded by `set_pieces` (+0.0003) |
| `dc_threshold` — defensive-contribution hit/near rates | −0.0017 | **in the model** (6 columns, not shown to help) |
| `congestion` — rest days, matches in 14 days | −0.0024 | **in the model**, see below |

### The family that is in the model on no evidence

`F4_congestion` (2 columns: `ar_rest_days`, `ar_team_matches_14d`) is **shipped, and
should probably not be**. It entered on "+0.0058" under the old 0.0020 margin — a
number inside its own measurement error. Re-screened properly, removing it measured
+0.0010 on discovery and −0.0029 on the confirmation window: a coin flip.

It is retained only because changing it costs a retrain and buys nothing measurable.
It is documented here rather than quietly left looking justified.

There is a plausible reason it does nothing: **the frame contains Premier League
fixtures only**. A player who went 90 minutes in the Europa League on Thursday looks
fully rested to `ar_rest_days`. Real congestion is all-competition congestion, and
testing that properly needs European and domestic-cup fixture data this dataset does
not have. That is the most promising open lead in this file.

---

## What is deliberately not in the feature set

**Target-gameweek outcomes.** Five columns in the raw data (`starts`,
`defensive_contribution`, `cbit`, `recoveries`, `tackles`) describe the gameweek being
predicted. They are 100% zero whenever the player recorded zero minutes and correlate
0.60–0.90 with minutes. Using them is leakage. Their *lagged rolling* versions are
features; the contemporaneous columns are not.

**Anything without pre-deadline provenance.** If it cannot be shown to have existed
before the deadline, it does not go in, regardless of how predictive it looks. Features
that look extraordinarily strong are usually leaking.

**Player embeddings or per-player fixed effects.** Not tested. The rolling windows
already carry per-player level, and identity features risk memorising rather than
generalising across the season boundary where squads change.

---

## Ideas worth testing that we have not

Ranked by our guess at expected value. All are open.

1. **All-competition minutes.** European and cup fixtures, to make congestion real.
   The single most likely win in this list.
2. **Physical load** — distance covered, sprint counts. A genuinely different axis from
   anything here; needs a licensed provider.
3. **Lineup / team-news scraping closer to the deadline.** The availability family shows
   that "will he play" is where the points are. Better availability data should beat
   better points modelling.
4. **Set-piece order interacted with fixture** — the flat version failed, but
   "designated penalty taker *against a team that concedes penalties*" is a different
   quantity.
5. **Opponent-adjusted rolling stats.** The rolling features are raw; normalising by
   opponent strength at the point of accumulation is untested here.
