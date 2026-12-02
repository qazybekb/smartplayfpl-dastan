# Dastan

**An open-source expected-points model for Fantasy Premier League.**
Six completed seasons plus 2026-27 GW1-11, 170,308 player-fixtures, 403 inputs, four
models, weights included. This is release **1.3.0**.

Named after [Dastan Satpayev](https://en.wikipedia.org/wiki/Dastan_Satpayev), the first
Kazakh footballer signed by an English Premier League club.

Published by [SmartPlayFPL](https://smartplayfpl.com). MIT licensed — the code, the
weights, and the training data.

---

## Why this repo exists

Most public FPL models publish a notebook and a leaderboard number. The number is
usually not reproducible, and often not meaningful — pooled across a season, scored on
a restricted pool, or quietly leaking the deadline.

This repository publishes the opposite: **the full training data, the trained weights,
the evaluation harness, and the things that did not work.** Including two
hyperparameter searches that produced nothing (500 trials, then 198), a model for a
scoring rule that failed its confirmation and was dropped, and a feature family
currently shipped on no evidence at all.

The most valuable thing here is probably not the model. It is
[METHODOLOGY.md](docs/METHODOLOGY.md) — specifically the measurement that the
seed-to-seed noise of this objective is **0.0106**, which is larger than almost every
feature effect anyone will ever report on FPL data.

---

## Quick start

```bash
git clone https://github.com/qazybekb/smartplayfpl-dastan
cd smartplayfpl-dastan
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python -m dastan.artifacts     # verify the 111 model files and their manifest
python -m dastan.verify        # reload the released weights and score them
```

The dependency versions are pinned because LightGBM and XGBoost minor versions can fit
different trees from the same data and seed. The release was trained on x86-64 Linux
(AMD Ryzen 7 9800X3D), CPU only, Python 3.12, LightGBM 4.7.0, XGBoost 3.2.0, 8 threads.
`python -m dastan.verify` compares the reloaded weights with
[`docs/release_reference.parquet`](docs/release_reference.parquet), production's own
scorer on that platform, and passes on other machines: on Apple silicon the largest
difference was 2.2e-7 (XGBoost's float32 arithmetic) and the LightGBM members were
identical to 1e-15. Retraining is stricter than scoring; see
[RETRAINING.md](docs/RETRAINING.md#the-release-platform-and-cross-platform-notes).

Predicting:

```python
import pandas as pd
from dastan import a5, predictor

df = a5.load()                                # 170,308 rows: the public frame plus A5's
                                              # 11 ownership/price features and 4 position flags
model = predictor.Dastan()                    # the released weights, checked against
                                              # models/a5/manifest.json on load
gw11 = df[df["season"].eq("2026-27") & df["gameweek"].eq(11)]
out = model.predict_frame(gw11, with_parts=True)

# Names are a separate lookup: the frame is keyed by fpl_code, which is stable across
# seasons. FPL's `element` id is not -- 1,130 of the 1,959 players in 2020-26 had theirs
# change.
players = pd.read_csv("data/players.csv")
out = out.merge(players[["season", "fpl_code", "player_name"]],
                on=["season", "fpl_code"], how="left")

out.nlargest(10, "xpts")[["player_name", "team_name", "gameweek", "xpts", "p60"]]
```

The frame must carry the model's inputs. Use `dastan.a5.load()`, or call
`dastan.a5.add_features()` on the **whole** frame before filtering it: the ownership and
price features use the season so far, so a frame holding one gameweek gives them
different values from the ones the models learned on. `predict_frame` names the missing
columns if you forget.

`with_parts=True` also returns the four members (`TWR`, `STACKR`, `HURR`, `A4R`),
`p_play` (chance of playing), `p60`, `p_any`, `expected_minutes`, `xpts_if60` and
`pred_non60` (the projection if he plays 60 minutes, and if not), and the four
scoring-band probabilities `p_band0` to `p_band3`. The minutes values are coherent:
`p_any >= p60`, `60 * p60 <= expected_minutes <= 90 * p_any`, and
`p60 * xpts_if60 + (1 - p60) * pred_non60` equals `xpts`.

---

## Accuracy

The headline evaluation contains **24 gameweeks, 17,986 player-fixtures, and 17,622
player-gameweeks** from 2024-25 GW15-38. Each block is walk-forward: Dastan is retrained
without its test window, using the 403 inputs, missing values kept as NaN, and three seeds
whose predictions are averaged. Metrics are calculated inside each gameweek and then
averaged, never pooled across a season.

**What the blocks are.** 2024-25 is a *development* season: it is one of the four seasons
(2021-22 to 2024-25) on which the model's design was chosen, so these blocks are
walk-forward results but not a sealed test. They stay the headline because every baseline
here is scored on exactly these rows. 2025-26 was held out until the design was frozen and
scored once (*confirmation*); it was looked at again afterwards. 2026-27 GW8-11 is a
*recheck*: it was looked at many times and is not independent evidence. **The sealed test
is the live season from 2026-27 GW13.**

### Dastan on every 2024-25 row

| metric | all players | starters only | what it means |
|---|---:|---:|---|
| objective | **0.6178** | **0.4079** | ranking score; higher is better, not a percentage |
| Spearman | 0.7483 | 0.3034 | correlation of the full predicted and actual ranks |
| NDCG@10 | 0.4873 | 0.5125 | quality of the predicted top ten |
| MAE | **0.906 pts** | 2.162 pts | absolute points error; lower is better |
| mean prediction / actual | 1.124 / 1.133 | 2.734 / 3.525 | calibration; starter projections are conservative |

Objective is `0.5 × Spearman + 0.5 × NDCG@10`. It measures selection quality, not the
probability that a forecast is "correct". MAE should not be compared across the two
cohorts because the all-player pool contains many zero-minute rows.

### Against FPL on identical rows

FPL's `ep_next` is missing for a small part of the evaluation set, so this comparison
restricts **both models to the rows where it exists**.

| cohort | Dastan | FPL `ep_next` | delta |
|---|---:|---:|---:|
| all players | **0.6185** | 0.5321 | **+0.0864** |
| starters only | **0.4066** | 0.3139 | **+0.0927** |

`ep_next` covers **17,307 player-gameweeks (98.2%)** here. Both methods are rescored on
that subset; missing FPL forecasts are never turned into zero. The paired 95% interval of
the all-player objective advantage is **+0.0640 to +0.1093**, and of the MAE reduction
**0.133 to 0.172 points**.

Because `ep_next` is also an input, the same model was retrained without it, dropping all
three columns that carry it (`ar_ep_next`, `ep_next_clean`, `snap_ep_missing`). That arm
scores **0.6194** against FPL's 0.5321 on the identical rows, a little *above* the full
model's 0.6185: **removing `ep_next` makes no measurable difference.** Across all 17,622
rows, adding it changes the objective by **-0.0010** (paired 95% interval **-0.0045 to
+0.0022**, which includes zero), so the benchmark win does not depend on echoing FPL's
forecast.

### Other sanity checks, on paired rows

| cohort | Dastan | previous-five mean | last match | price (rank-only) |
|---|---:|---:|---:|---:|
| all players | **0.6178–0.6185** | 0.5317 | 0.4977 | 0.3571 |
| starters only | **0.4066–0.4082** | 0.2760 | 0.2343 | 0.3584 |

The small Dastan range reflects each baseline's eligible-row subset. Price is a ranking
baseline only: a price MAE would compare £0.1m units with FPL points and mean nothing.

### Across blocks

| block | tag | all players | starters only | FPL `ep_next`, all players |
|---|---|---:|---:|---:|
| 2024-25 GW15-22 | development | 0.6278 | 0.4135 | 0.5416 |
| 2024-25 GW23-30 | development | 0.6270 | 0.4192 | 0.5442 |
| 2024-25 GW31-38 | development | 0.5987 | 0.3911 | 0.5105 |
| 2025-26 GW23-30 | confirmation | 0.5855 | 0.3128 | 0.5284 |
| 2025-26 GW31-38 | confirmation | 0.5905 | 0.3387 | 0.5246 |
| 2026-27 GW8-11 | recheck | 0.5511 | 0.2520 | 0.5485 |

2025-26 is harder to rank than 2024-25, FPL's own projection included, and in the four
gameweeks of 2026-27 Dastan is level with it. Those four gameweeks are too few to read
anything into.

### Practical reading

- The 60-minute head has **0.9547 AUC** out of sample (Brier 0.0761). That is ranking
  AUC, not 95.47% classification accuracy.
- Of the actual top ten in a gameweek, a share of **0.2042** is in Dastan's predicted top
  ten, on average.
- Its top-ranked player finishes in the actual top ten in half of the gameweeks (0.5).

Full baseline tables, per-block detail, calibration, coverage and caveats are in
[docs/ACCURACY.md](docs/ACCURACY.md). The generated
[baseline report](docs/BASELINES.md), [machine-readable metrics](docs/baseline_benchmark.json),
and [17,622 retained predictions](docs/walkforward_predictions.parquet) let reviewers
audit the comparison without refitting the models.

```bash
python -m dastan.evaluate --check
python -m dastan.benchmark_baselines --check
python -m dastan.benchmark_baselines \
  --from-predictions docs/walkforward_predictions.parquet
```

### What we will not claim

Nothing here is a live result: the headline is on a development season, and the live
season from 2026-27 GW13 is the first sealed test. Expect live results to be weaker,
above all at the very top of the list.

Also worth knowing: **price alone scores 0.3584 on starters.** The market is good; check
any model against it.

---

## Against OpenFPL

Dastan's rolling feature engineering is **OpenFPL's**, used as code rather than
reimplemented. The team ratings (attack/defence multipliers, decay 0.6, a five-match
prior) and the share priors (GK 700 / DEF 15 / MID 6 / FWD 60) follow
[AIrsenal](https://github.com/alan-turing-institute/AIrsenal)'s `XGTeamModel` (MIT):

> Groos, D. *OpenFPL: An open-source forecasting method rivaling
> state-of-the-art Fantasy Premier League services.*
> [arXiv:2508.09992](https://arxiv.org/abs/2508.09992) ·
> [github.com/daniegr/OpenFPL](https://github.com/daniegr/OpenFPL) · MIT

| layer | origin |
|---|---|
| Player rolling features (115) | **OpenFPL**, exact |
| Team rolling features (60) | **OpenFPL**, exact |
| Opponent rolling features (60) | OpenFPL, extended by 2 stats |
| Availability, context, defensive-contribution, pre-deadline signals (51) | Dastan |
| Team ratings, rates, shares, FPL-xG windows, structural points, snapshot flags (106) | Dastan, with AIrsenal-style team ratings and share priors |
| Ownership and price features (11) | Dastan |
| Model | Dastan |

What is **not** taken is OpenFPL's estimator: roughly 250 genetically-searched RF/XGB
models aggregated by median, with MinMax feature scaling and a target scaler. Dastan
replaces it with the four-model mix below. Dropping the scalers is safe: tree splits are
invariant to monotone rescaling.

### Head to head

Both models score on **identical rows** under a controlled regime: train 2020-21..2023-24,
early stop 2024-25, test 2025-26 GW1-24, 18,173 player-gameweeks. Dastan is averaged over
all three published seeds. Both models train without the test season, and Dastan's usual
extra seasons are **not** a factor. The test window is Dastan's confirmation season.

| cohort | Dastan | OpenFPL | delta |
|---|---|---|---|
| **all players** | **0.5657** | 0.5044 | **+0.0613** |
| starters only | 0.2708 | 0.2564 | +0.0144 |

| metric (all players) | Dastan | OpenFPL |
|---|---|---|
| Spearman | 0.7579 | 0.6961 |
| NDCG@10 | 0.3734 | 0.3128 |
| MAE | **0.929** | 1.167 |
| RMSE | **1.921** | 2.017 |

The paired gameweek-bootstrap interval for the full-pool decision-score delta is
**+0.0395 to +0.0844**. Dastan's MAE is lower by 0.238 points per player-gameweek.

**Among 60-minute players the starters difference is too small to call.** The +0.0144
interval is -0.0038 to +0.0343. Dastan's Spearman is 0.1508 against OpenFPL's 0.1334 and
its NDCG@10 0.3909 against 0.3794, but OpenFPL's MAE is slightly lower, 2.319 against
2.332.

### Where the difference comes from

Following OpenFPL's return categories, RMSE on the same 18,173 rows is:

| realized return | Dastan | OpenFPL | lower error |
|---|---:|---:|---|
| 0 minutes | 0.581 | 0.964 | Dastan |
| played, ≤2 points | 1.410 | 1.518 | Dastan |
| 3–4 points | 1.470 | 1.304 | OpenFPL |
| ≥5 points | 5.705 | 5.675 | OpenFPL |

So the full-pool advantage is participation and low-return prediction. **OpenFPL is closer
on tickers and haulers.** That qualification matters more than the headline win.

On the 17,888 rows with provenance-checked FPL projections, the three-way decision scores
are **Dastan 0.5663, OpenFPL 0.5048, FPL `ep_next` 0.4946**. The previous-five baseline
scores 0.4883 on its 17,927 eligible rows.

These numbers are lower than the 2024-25 figures above because this regime trains on four
seasons instead of five and tests on GW1-24, which includes the hard early-season
gameweeks where little form has accumulated.

Reproduce and inspect the machine-readable evidence:

```bash
python -m dastan.benchmark_openfpl --check
python -m dastan.benchmark_openfpl --n-jobs 8
```

We do not quote FPL Review or multi-gameweek horizons: synchronized FPL Review
predictions are unavailable for these rows, and this benchmark is one gameweek ahead.

---

## The model

Release 1.3.0 is an equal-weight mix of four gradient-boosted models. Each predicts a
player's points **per fixture**; the four predictions are averaged, and a player's
gameweek projection is the sum over his fixtures.

```
xPts = (TWR + STACKR + HURR + A4R) / 4        per fixture; summed over a double gameweek
```

| member | model | predicts |
|---|---|---|
| `TWR` | LightGBM, Tweedie loss (power 1.3) | FPL points (clipped at 0) directly |
| `STACKR` | the same, plus two out-of-fold inputs | the same; the inputs are the chance of playing and of playing 60 minutes |
| `HURR` | chance of playing × LightGBM Tweedie | the chance of playing, times points given that he plays; the second model is trained only on players who played |
| `A4R` | release 1.2.0's XGBoost recipe, one set per position | see below |

Every member is the **mean of three seeds** (42, 7, 2026): 111 model files in all (15
LightGBM text files, including the playing-time models, and 96 XGBoost JSON files). The
Tweedie loss suits the target, which is non-negative, mostly small, and has a large mass
at zero. In the research that chose this model, fitted mixing weights did no better than
equal ones (METHODOLOGY section 10).

Inputs: 392 base features plus 11 ownership and price features
(403), which A4R reads; the three LightGBM members also read four position flags (407),
and STACKR the two playing-time inputs (409). See [FEATURES.md](docs/FEATURES.md).
Missing values stay NaN in every model.

**Training.** Every model is trained twice. First on all rows through 2026-27 GW3, with
early stopping on GW4-11, to find its tree count; then it is **refit on all rows through
GW11** with that count scaled by `1 + 0.5 × (early-stopping rows / training rows)`,
because the refit sees more rows. The chance of playing and of playing 60 minutes that
feed STACKR and HURR come from LightGBM classifiers trained out of fold (one season at a
time) so a model never reads a prediction fitted on its own row. LightGBM settings are in
`models/a5/config.json`; XGBoost's in `models/hyperparameters.json`.

### A4R: one XGBoost set per position

A single regressor trained on FPL points spends its capacity learning that most players
score nothing: about 59% of player-fixtures here are zero minutes. So A4R decomposes the
target:

```
xPts = p60 · Σ P(band k | started) · E[points | band k]
     + (1 − p60) · E[points | did not start]
```

| head | trained on | predicts |
|---|---|---|
| `p60` | everyone | P(60+ minutes) |
| `non60` | rows under 60 minutes | expected points given a cameo or absence |
| `bucket` | rows 60+ minutes | P(scoring band), split at 1, 3, 10 points |
| `bucketreg` ×4 | each band | expected points within the band |
| `direct` | everyone | ordinary regression, blended in per position |

**Each head early-stops on the population it models**, not on the full validation set.
That sounds pedantic and is not: early-stopping the "given under 60 minutes" head on a
validation set dominated by starters picks the wrong tree count for the job it has.
Fixing this class of defect was worth more than any feature in this repo.

Positions are fitted independently. Band probabilities are calibrated per position on the
early-stopping rows, which also fit the blend weight with the direct head; the refit keeps
both. They are never loaded from elsewhere, which would be model-selection leakage.
`p_band0` to `p_band3` in the output are this member's band probabilities.

### Scoring

The released weights are scored by `dastan/serving`, which is production's scorer
(copied from it; only imports and the path changed), wrapped by `dastan/predictor.py`.
`models/a5` is a byte-for-byte copy of production's artifacts directory at the commit
recorded in `models/release.json`. The files are native formats only (LightGBM text,
XGBoost JSON, JSON): no pickles.

---

## Data

| file | rows | what |
|---|---|---|
| `data/features.parquet` | 170,308 | the training frame (406 columns), deadline-anchored: 2020-26 and 2026-27 GW1-11 |
| `data/pre_deadline_ep_next.parquet` | 149,368 | FPL's own projection, provenance-checked |
| `data/pre_deadline_signals.parquet` | 145,177 | status, chance of playing, set-piece order, age |
| `data/openfpl_predictions.csv` | 18,173 | OpenFPL's predictions, for the head-to-head |
| `data/players.csv` | 5,391 | `fpl_code` → name and position, per season |
| `data/mappings/fpl_understat_training_snapshot.csv` | 1,681 | exact historical IDs present in the release |
| `data/mappings/fpl_understat_players.csv` | 1,681 | audited historical IDs recommended for new joins |
| `data/mappings/current_fpl_understat_players.csv` | 1,738 | latest versioned operational player registry; 1,686 mapped |
| `data/mappings/current_fpl_understat_clubs.csv` | 30 | latest versioned operational club registry; 30 mapped |
| `data/mappings/fpl_understat_current.csv` | 654 | complete 2026-27 roster; 627 mapped, 27 unresolved |
| `data/season_registry.json` | — | completed-season coverage and immutable row/hash guards |
| `data/source_pins.json` | — | reviewed source commits for future data rebuilds |

Sources and the provenance rules: [docs/DATA.md](docs/DATA.md).

**The provenance rule, because it is the whole game.** A snapshot is used only if it
names the gameweek as `is_next`, agrees on its deadline, **and was captured before it**.
Median capture is about 4.4 hours pre-deadline (4.37 for `ep_next`, 4.35 for the
availability signals); zero rows come from after. Without that check these columns are
the answer key rather than a feature.

**Missing is `-1` in the raw snapshot columns, never `0`, and the frame flags it.** Of the
170,308 frame rows, 57,393 carry a genuine `ep_next` of exactly zero (a snapshot exists and
its value is 0.0), and 2,467 a genuine -1.0. Collapsing "no
snapshot" into "FPL expects nothing" teaches the model that different events are the same,
so `snap_*_missing`, `ep_next_clean` and `sig_chance_playing_clean` separate them.

**Missing is NaN everywhere else, and the models read it as NaN.** Gaps are never
zero-filled: every member is trained and scored with them missing (`missing_policy` is
`nan` in `models/a5/manifest.json`). See [docs/DATA.md](docs/DATA.md) for the seven
repairs made to the frame. The 11 ownership and price features are computed from columns
already in it (`dastan.a5.add_features`).

---

## Reproducing

```bash
python -m dastan.verify                # reload and score the published weights
python -m dastan.artifacts             # verify models/a5 against its manifest, and the retraining files
python -m dastan.datasets verify       # verify release data hashes and invariants
python -m dastan.mappings              # verify the published FPL-to-Understat mapping
python -m dastan.train --out build/a5  # retrain all four members: through 2026-27 GW3, then refit
python -m dastan.reproduce             # retrain and require equivalent holdout quality
python -m dastan.reproduce --strict    # also require identical predictions (release platform)
python -m dastan.evaluate --check              # the walk-forward report against its retained predictions
python -m dastan.benchmark_openfpl --check     # the OpenFPL head-to-head, likewise
python -m dastan.benchmark_baselines --check   # the paired baselines, likewise
```

`models/a5` holds the 111 model files, `a4r_meta.json`, `config.json`, and
`manifest.json` with the SHA-256 of those 113. They are a byte-for-byte copy of
production's directory at the commit in `models/release.json`. `models/` also holds the
four files retraining needs and prediction does not: `feature_cols.json` (the 392 base
features, in order), `core_feature_cols.json`, `hyperparameters.json` and
`tuned_params.json`. `python -m dastan.reproduce` retrains from the published frame and
compares the retrained weights with the released ones on the fitting holdout (2026-27
GW4-11): CI gates on the decision score within the 0.0106 seed noise and reports the
largest prediction difference. The release platform is x86-64 Linux, CPU, Python 3.12,
LightGBM 4.7.0, XGBoost 3.2.0, 8 threads; `--strict` is meant for that platform and
thread count, and other machines can fit slightly different trees
([RETRAINING.md](docs/RETRAINING.md#the-release-platform-and-cross-platform-notes)).
The evaluation commands without `--check` retrain every model for every block and are
slow; the `--check` forms only verify the checked-in reports against their retained predictions
(`docs/a5_window_predictions.parquet`, `docs/openfpl_window_predictions.parquet`,
`docs/walkforward_predictions.parquet`). Release 1.2.0's reports are kept in
[`docs/archive/`](docs/archive/README.md).

Model reproduction starts from the published, deadline-anchored feature frame. The
optional public-source reconstruction is separate so provider corrections cannot
silently overwrite the release:

```bash
python -m pip install -r requirements-data.txt
python -m dastan.datasets all
python -m dastan.datasets compare .cache/rebuilt-data
```

The raw cache and candidate outputs are gitignored. Each run records source and output
SHA-256 manifests. See [`docs/REBUILDING_DATA.md`](docs/REBUILDING_DATA.md) for source
pins, measured reconstruction coverage, and the boundary between exact release bytes
and mutable Understat data.

The published weights train through 2026-27 GW3, early-stop (and, for A4R, calibrate and
blend) on GW4-11, and are then refit on all rows through GW11. They are therefore
**in-sample for every window above except the OpenFPL regime**, which retrains from
scratch; the released weights are for use, the walk-forward numbers are for judging the
recipe. Mid-season and annual releases use a separate prepare → review → accept →
register → train workflow, and promotion copies the weights production serves. No season
number is edited in Python. See [`docs/RETRAINING.md`](docs/RETRAINING.md).

The default reproduction threshold is the documented 0.0106 seed-to-seed objective
noise for both evaluation cohorts. Exact model bytes and prediction deltas are always
reported; `--strict` makes the prediction comparison mandatory. The tighter 0.0061 keep
margin applies to the three-seed experiment protocol, not to this check.

`notebook/dastan.ipynb` walks through the whole thing with explanations.

---

## What we tested and rejected

[docs/FEATURES.md](docs/FEATURES.md) lists eleven candidate families that were built and
measured, with numbers: nine were left out of the model, and two (`dc_threshold` and
`F4_congestion`) are in it. It also holds the evidence for the 392 base features, with
its selection caveats. [METHODOLOGY.md](docs/METHODOLOGY.md) section 10 describes how
the four-model mix was chosen: development seasons 2021-22 to 2024-25, confirmation on
2025-26 and 2026-27 GW1-11 scored once after the design was frozen, and every rule
written before results. Highlights:

- **Declared set-piece taker order: +0.0003.** Sounds strictly better than inferred
  penalty share. Five windows of scoring history has already learned who takes them.
- **Empty-stadium crowd regime: −0.0018.** Home advantage genuinely *inverts* behind
  closed doors (−0.05 vs +0.41). Rolling team form already encodes it. A real mechanism
  is not automatically a useful feature.
- **Kickoff time: −0.0057.** Actively harmful.
- **500 Optuna trials: −0.0015.** Claimed +0.0161 on its tuning window. Two separate
  selection biases, and only one of them is intuitive.
- **198 more Optuna trials, on the four-model mix: nothing.** For the Tweedie models no
  setting beat the defaults; one setting for the hurdle model passed alone and moved the
  whole model by −0.0002. Defaults kept.
- **An automated code search (48 attempts): nothing adopted.** Five changes were kept,
  38 discarded and 5 failed to apply; on seasons the search never used they moved RMSE by
  −0.0015, and the larger gains it found shrank to −0.0008 once models were refit
  in-season.
- **A separate model for defensive contributions: dropped.** It helped on 2025-26,
  was frozen into the design, then hurt on 2026-27 (without it the model was better by
  0.0031). It was accepted on development data and failed confirmation.
- **Other model families: no better.** Plain LightGBM tied the XGBoost recipe; CatBoost,
  a neural net and ridge regression were worse. Recency weights, other Tweedie powers,
  Poisson and squared-error losses, teammate features, cross-season form averages and
  feature pruning to 100 or 200 columns did not help, and fitted mix weights did no
  better than equal ones.
- **Ideas from four other open models: one gain.** Averaging more seeds with a Tweedie
  member helped; declared set-piece orders (a one-seed +0.0065 that three seeds erased),
  a structural goals blend, a substitution-aware line-up and minutes-gated points did
  not. None of the four beat Dastan overall.
- **Fewer features or fewer rows: not adopted.** A 196-feature set that won on validation
  was worse on 2025-26 and cost 1.2 squad points per gameweek.

And one we are not proud of: **`F4_congestion` is in the shipped model on no evidence.**
It entered under a threshold 5.3× below the noise floor, and re-screening put its
removal at a coin flip. It is documented rather than quietly left looking justified.

---

## Limitations

- **It has not predicted a live gameweek.** Release 1.3.0's design was chosen on
  2021-22 to 2024-25 and confirmed on 2025-26 and 2026-27 GW1-11, and those periods were
  looked at again afterwards. The 2024-25 blocks stay the headline because every
  baseline was scored on them, but for this model they are development
  data, not a sealed test. **The sealed test is the live season from 2026-27 GW13.**
- **Differences between the model's design variants were small.** The selection
  research found that tuning, extra features and other model families moved the error by
  less than 0.2% on seasons they were not chosen on (METHODOLOGY section 10). Better
  information, not more tuning, is the way forward.
- **Premier League fixtures only.** A player who went 90 minutes in the Europa League on
  Thursday looks fully rested. This is the most promising open lead in the repo.
- **Rule changes outrun the training data.** Defensive contributions became a scoring
  category in 2025-26: starting defenders averaged 2.85-2.90 points in 2023-25 and
  3.70-3.74 since, and most training rows predate the rule.
- **Starters are under-forecast by about one point** on average, in every model
  tested during selection (XGBoost, plain LightGBM, the mix); nothing tested fixed it. It ranks
  well; do not read the level as a point estimate.
- **Live inputs differ from the training frame.** The frame holds exact ownership counts;
  FPL's public endpoint gives ownership to 0.1%, and transfers taken hours before the
  deadline are a partial count. The ranks agree closely (Spearman 0.987 for ownership)
  but the values do not. See [FEATURES.md](docs/FEATURES.md).
- **Top-10 overlap is modest.** Most of a gameweek's ten highest scorers are not in any
  model's predicted ten (ACCURACY.md has the figure); any FPL model claiming dramatically
  better is probably scoring pooled or leaking.
- **Not a squad optimiser.** This produces expected points. Turning those into
  transfers, captaincy and chip timing is a separate problem.

---

## Contributing

The most useful contributions, in order:

1. **All-competition minutes** — European and domestic cup fixtures, to make congestion
   real.
2. **Anything that improves the starters cohort.** The starters cohort is where the model is
   weakest, and a second season of evidence would settle what helps.
3. **Re-test the families in FEATURES.md §"tested earlier"** — those were screened under
   a protocol now known to be unreliable, so they are unproven rather than disproven.

If you measure a feature effect, please report **seed count and noise floor** alongside
it. A single-seed "+0.005" on this objective is indistinguishable from having changed
nothing.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the experiment and pull-request workflow.

---

## Citation

```bibtex
@software{dastan2026,
  title   = {Dastan: an open-source expected-points model for Fantasy Premier League},
  author  = {SmartPlayFPL},
  year    = {2026},
  version = {1.3.0},
  url     = {https://github.com/qazybekb/smartplayfpl-dastan},
  note    = {Built on OpenFPL (arXiv:2508.09992)}
}
```

Please also cite OpenFPL, whose feature engineering this depends on.

## Licence

MIT, including the data and weights. OpenFPL is MIT. The FPL snapshot archive
([Randdalf/fplcache](https://github.com/Randdalf/fplcache)) is Unlicense.
Not affiliated with the Premier League or Fantasy Premier League.
