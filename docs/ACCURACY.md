# Accuracy

Dastan is evaluated against things an FPL manager could actually use instead: FPL's
official `ep_next`, OpenFPL, recent points and player price. A score without those
references is not an accuracy claim.

There are two kinds of test, and a number from one must not be compared with a number
from the other:

| protocol | purpose | train / test | rows |
|---|---|---|---:|
| walk-forward blocks | Dastan, `ep_next`, simple baselines | eight-gameweek blocks of 2024-25 and 2025-26, and the four gameweeks of 2026-27 GW8-11; each block is predicted by models trained only on earlier rows | 17,622 player-GWs in the 2024-25 headline |
| OpenFPL head-to-head | Dastan, OpenFPL, `ep_next`, simple baselines | train 2020-21..2023-24, early-stop 2024-25, test 2025-26 GW1-24 | 18,173 player-GWs |

Both operate at **player-gameweek grain**: a double gameweek is one decision, so its
fixtures are summed before scoring. Metrics are computed inside each gameweek and then
averaged. Every paired comparison restricts all methods to the exact same eligible rows.
Dastan's predictions are the equal-weight mean of four models, each the mean of seeds 42,
7 and 2026 (see the [README](../README.md#the-model)); in every block the models are
retrained without the block's own rows.

The machine-readable evidence is [`evaluation.json`](evaluation.json),
[`baseline_benchmark.json`](baseline_benchmark.json) and
[`openfpl_benchmark.json`](openfpl_benchmark.json). The retained
[`a5_window_predictions.parquet`](a5_window_predictions.parquet),
[`walkforward_predictions.parquet`](walkforward_predictions.parquet) and
[`openfpl_window_predictions.parquet`](openfpl_window_predictions.parquet) rebuild each
report without fitting a model again.

## The short answer

On the 24 gameweeks of 2024-25 GW15-38 (the headline blocks), Dastan's decision score is
**0.6178** over all players and **0.4079** over players who reached 60 minutes. The score
is `0.5 × Spearman + 0.5 × NDCG@10`; it is a ranking score, not "61.78% accurate."

Against FPL's official projection on the **same 17,307 rows**:

| cohort | Dastan | FPL `ep_next` | delta | paired 95% interval |
|---|---:|---:|---:|---:|
| all players | **0.6185** | 0.5321 | **+0.0864** | +0.0640 to +0.1093 |
| 60+ minutes | **0.4066** | 0.3139 | **+0.0927** | +0.0589 to +0.1260 |

Under the separate OpenFPL protocol, Dastan and OpenFPL are trained without the test
season and scored on the same 18,173 rows:

| cohort | Dastan | OpenFPL | delta | paired 95% interval |
|---|---:|---:|---:|---:|
| all players | **0.5657** | 0.5044 | **+0.0613** | +0.0395 to +0.0844 |
| 60+ minutes | 0.2708 | 0.2564 | +0.0144 | -0.0038 to +0.0343 |

The intervals resample gameweeks while holding the fitted predictions fixed. They measure
week-to-week variation, not all uncertainty in model training. The seed-to-seed noise of
this score is 0.0106 for one seed and 0.0061 for a mean of three seeds, as here
([METHODOLOGY.md](METHODOLOGY.md)). The deltas above are large against both, but a
difference between two models smaller than 0.0061 is not a result.

The conclusion is narrower than "Dastan wins": **Dastan is clearly better over the full
player pool. Among 60-minute players, its difference from OpenFPL is too small to call.**
The return-band table below shows where the gap comes from. And it is a result on seasons
the model has been looked at on: see the next section.

## What each block is

The report tags every block. The tags are part of the result.

| tag | blocks | what it means |
|---|---|---|
| development | 2024-25 GW15-22, GW23-30, GW31-38 | 2024-25 is one of the four seasons (2021-22 to 2024-25) on which the model's design was chosen: candidate models were compared on season-ahead forecasts of those seasons, and the hyperparameter search was validated on 2021-22 and 2024-25. Each block is still walk-forward, so no block's own rows were learned from, but these blocks are not a sealed test. They remain the headline because every baseline here is scored on exactly these rows |
| confirmation | 2025-26 GW23-30, GW31-38 | 2025-26 was held out until the design was frozen, then scored once. It was looked at again afterwards. The closest thing to held-out data, but not sealed either |
| recheck | 2026-27 GW8-11 | 2026-27 GW1-11 was looked at many times while the model was chosen (it was one of the two confirmation periods, and it decided against a separate defensive-contribution model), so GW8-11 is not independent evidence |

**The sealed test is the live season from 2026-27 GW13.** The OpenFPL test window,
2025-26 GW1-24, is the model's confirmation season. Expect live results to be weaker than
the table below, above all at the very top of the list.

## How to read the metrics

| metric | direction | interpretation |
|---|---|---|
| decision score | higher | `0.5 × Spearman + 0.5 × NDCG@10`; model-selection score |
| Spearman | higher | quality of the full player ranking within each gameweek |
| NDCG@10 | higher | quality of the ten players ranked highest |
| MAE / RMSE | lower | absolute / squared points error |
| top-10 overlap | higher | fraction of the actual top ten found in the predicted top ten |
| p60 AUC | higher | ranking quality for reaching 60 minutes; not classification accuracy |
| Brier | lower | calibration and sharpness of the 60-minute probability |

Two cohorts are always shown:

| cohort | question | important caveat |
|---|---|---|
| all players | can the model rank the entire available pool? | most rows are non-players, so availability dominates |
| 60+ minutes | can it rank players who actually played substantial minutes? | harder and much noisier; selected after the match, for diagnosis only |

MAE should not be compared across the cohorts. Removing non-players removes many easy
zero-point rows.

## Walk-forward blocks

### Dastan on every 2024-25 row

Development blocks, 2024-25 GW15-38: 24 gameweeks, 17,622 player-gameweeks (4,849 reached
60 minutes).

| metric | all players | starters only | what it means |
|---|---:|---:|---|
| decision score | **0.6178** | **0.4079** | ranking score; higher is better, not a percentage |
| Spearman | 0.7483 | 0.3034 | correlation of the full predicted and actual ranks |
| NDCG@10 | 0.4873 | 0.5125 | quality of the predicted top ten |
| MAE | **0.906 pts** | 2.162 pts | absolute points error; lower is better |
| mean prediction / actual | 1.124 / 1.133 | 2.734 / 3.525 | calibration; starter projections are conservative |

Pooled over all rows, rather than averaged by gameweek, Dastan's MAE is 0.905 against
1.145 for a constant forecast of zero, and RMSE 1.839 against 2.605. A forecast of zero
cannot rank anyone, so it has no decision score; it is there because most registered
players do not play, and an all-player MAE alone can look good for that reason.

### Per block

All players, with each block's own tag. "On `ep_next` rows" is Dastan rescored on the rows
where FPL's projection exists, the same rows as the `ep_next` column:

| block | tag | Dastan | on `ep_next` rows | FPL `ep_next` | rows |
|---|---|---:|---:|---:|---:|
| 2024-25 GW15-22 | development | 0.6278 | 0.6284 | 0.5416 | 5,610 |
| 2024-25 GW23-30 | development | 0.6270 | 0.6275 | 0.5442 | 5,927 |
| 2024-25 GW31-38 | development | 0.5987 | 0.5995 | 0.5105 | 6,085 |
| 2025-26 GW23-30 | confirmation | 0.5855 | 0.5863 | 0.5284 | 6,527 |
| 2025-26 GW31-38 | confirmation | 0.5905 | 0.5911 | 0.5246 | 6,252 |
| 2026-27 GW8-11 | recheck | 0.5511 | 0.5511 | 0.5485 | 2,685 |

Players who reached 60 minutes:

| block | tag | Dastan | on `ep_next` rows | FPL `ep_next` | rows |
|---|---|---:|---:|---:|---:|
| 2024-25 GW15-22 | development | 0.4135 | 0.4116 | 0.3211 | 1,629 |
| 2024-25 GW23-30 | development | 0.4192 | 0.4183 | 0.3131 | 1,614 |
| 2024-25 GW31-38 | development | 0.3911 | 0.3898 | 0.3075 | 1,606 |
| 2025-26 GW23-30 | confirmation | 0.3128 | 0.3128 | 0.2367 | 1,632 |
| 2025-26 GW31-38 | confirmation | 0.3387 | 0.3371 | 0.2587 | 1,570 |
| 2026-27 GW8-11 | recheck | 0.2520 | 0.2520 | 0.2243 | 824 |

Two things stand out. The score falls from 2024-25 to 2025-26, most of all among starters
(about 0.39-0.42 against 0.31-0.34): 2025-26 is harder to rank, and FPL's own projection
scores lower there too. And in 2026-27 GW8-11, four gameweeks, Dastan (0.5511) is level with FPL's
own projection (0.5485); its lead over `ep_next` in the other five blocks does not appear
there. Four gameweeks are too few to say whether that is noise, and that block is not
independent evidence anyway.

Per-block rows for the other tables are in `evaluation.json`.

### Simple baselines

Every row below is its own exact-row comparison on the 2024-25 development blocks.
`ep_next` has 98.2% coverage; the recent-points baselines 99.6%. Price covers the full
frame but is **rank-only**: price is not measured in FPL points, so MAE or RMSE for it
would be meaningless.

All players:

| baseline | Dastan, same rows | baseline | delta | rows | GWs |
|---|---:|---:|---:|---:|---:|
| FPL `ep_next` | **0.6185** | 0.5321 | **+0.0864** | 17,307 | 24 |
| previous-five mean | **0.6180** | 0.5317 | **+0.0863** | 17,547 | 24 |
| last match points | **0.6180** | 0.4977 | **+0.1203** | 17,547 | 24 |
| price, rank-only | **0.6178** | 0.3571 | **+0.2607** | 17,622 | 24 |

Players who reached 60 minutes:

| baseline | Dastan, same rows | baseline | delta | rows | GWs |
|---|---:|---:|---:|---:|---:|
| FPL `ep_next` | **0.4066** | 0.3139 | **+0.0927** | 4,835 | 24 |
| previous-five mean | **0.4082** | 0.2760 | **+0.1322** | 4,841 | 24 |
| last match points | **0.4082** | 0.2343 | **+0.1739** | 4,841 | 24 |
| price, rank-only | **0.4079** | 0.3584 | **+0.0495** | 4,849 | 24 |

Price alone scores 0.3584 among starters, above FPL's own projection (0.3139 on almost the
same rows). The market is good; check any model against it. Against price, Dastan's starter
advantage is +0.0495 (paired 95% interval +0.0203 to +0.0802).

For point forecasts, the error comparison against `ep_next` is also favourable:

| cohort | Dastan MAE | `ep_next` MAE | Dastan RMSE | `ep_next` RMSE |
|---|---:|---:|---:|---:|
| all players | **0.918** | 1.070 | **1.848** | 2.090 |
| 60+ minutes | **2.164** | 2.546 | **3.143** | 3.523 |

The MAE reduction against `ep_next` has a paired 95% interval of 0.133 to 0.172 points
over all players.

### Independence from FPL's input

`ep_next` is one of Dastan's inputs, so the head-to-head alone cannot show that the gain
is independent of FPL's forecast. A separate arm retrains the same model without it. Three
columns carry the projection, `ar_ep_next`, `ep_next_clean` (the same number with the -1
sentinel removed) and `snap_ep_missing`, so the arm drops all three; removing only
`ar_ep_next` would leave the forecast in through the back door. On the 17,307 FPL-covered
rows:

| forecast | decision score | MAE | delta versus FPL |
|---|---:|---:|---:|
| Dastan | **0.6185** | 0.918 | **+0.0864** |
| Dastan without `ep_next` | **0.6194** | 0.917 | **+0.0873** |
| FPL `ep_next` | 0.5321 | 1.070 | - |

**Removing `ep_next` makes no measurable difference.** The arm without it scores 0.6194,
slightly above the full model's 0.6185; among starters it is 0.4083 against 0.4066.
Across all 17,622 rows, adding `ep_next` changes the decision score by -0.0010 (interval
-0.0045 to +0.0022; starters -0.0017, interval -0.0058 to +0.0019): zero is inside both
intervals, so the input makes no measurable difference on this sample. The lead over FPL
does not depend on echoing FPL's forecast. These intervals resample the 24 test
gameweeks.

### Practical and minutes metrics

| result | value |
|---|---:|
| share of the actual top ten found in the predicted top ten (all players) | 0.2042 |
| gameweeks in which the top-ranked player finishes in the actual top ten | 0.5 |
| 60-minute AUC | **0.9547** |
| 60-minute Brier score | **0.0761** |
| share of rows that reach 60 minutes | 0.2755 |

AUC is ranking quality, not 95% classification accuracy. By block, the AUC runs from
0.9510 to 0.9593 in the three development blocks, 0.9578 to 0.9630 in the two
confirmation blocks, and is 0.9500 in the recheck. Actual top-ten scorers are dominated by
difficult-to-predict hauls; the overlap is useful context for what a high rank correlation
does, and does not, guarantee.

By position, on the `ep_next` rows (RMSE, lower is better):

| position | rows | Dastan | FPL `ep_next` |
|---|---:|---:|---:|
| GKP | 1,775 | 1.574 | 1.826 |
| DEF | 5,853 | 1.800 | 2.008 |
| MID | 7,760 | 1.905 | 2.159 |
| FWD | 1,919 | 2.045 | 2.340 |

## Controlled head-to-head with OpenFPL

[OpenFPL](https://github.com/daniegr/OpenFPL) is the fairest external reference because
Dastan's rolling feature engineering originates there. To avoid scoring Dastan on a window
its released weights saw, Dastan is retrained using OpenFPL's four-season development
regime: 2020-21..2023-24 training, 2024-25 early stopping, and 2025-26 GW1-24 testing.
OpenFPL's stored predictions are fixed. This test window is Dastan's confirmation season.

### Primary exact-row result

| metric, all players | Dastan | OpenFPL | delta |
|---|---:|---:|---:|
| decision score | **0.5657** | 0.5044 | **+0.0613** |
| Spearman | **0.7579** | 0.6961 | **+0.0618** |
| NDCG@10 | **0.3734** | 0.3128 | **+0.0606** |
| MAE | **0.929** | 1.167 | **-0.238** |
| RMSE | **1.921** | 2.017 | **-0.095** |

The paired interval for the decision score is +0.0395 to +0.0844, for MAE -0.250 to
-0.227. This regime trains on four seasons instead of five and includes the early
gameweeks, where little form has accumulated, so its scores are lower than the headline
blocks'.

Among 60-minute players the two are not distinguishable. Dastan's decision-score delta is
+0.0144 and its paired 95% interval (-0.0038 to +0.0343) includes zero. Dastan's Spearman
is 0.1508 against OpenFPL's 0.1334 and its NDCG@10 0.3909 against 0.3794, but OpenFPL's
MAE is slightly lower, 2.319 against 2.332. **The starters difference is too small to
call.**

### Three-way comparison with official FPL

The provenance-checked `ep_next` data cover 17,888 of the OpenFPL test rows. All three
methods are rescored on that subset:

| cohort | Dastan | OpenFPL | FPL `ep_next` |
|---|---:|---:|---:|
| all players | **0.5663** | 0.5048 | 0.4946 |
| 60+ minutes | **0.2710** | 0.2566 | 0.2123 |

The previous-five baseline covers 17,927 rows and scores 0.4883, against Dastan at 0.5666
and OpenFPL at 0.5072 on those same rows. Price covers all 18,173 rows and scores 0.3382
as a rank-only baseline (0.2749 among starters, against Dastan's 0.2708 and OpenFPL's
0.2564: price ranks starters as well as either model does).

### Return bands, following OpenFPL

OpenFPL reports error separately for non-players, blanks, 3-4 point returns and haulers.
Applying the same idea to the exact shared rows produces this RMSE table (lower is
better):

| realized return | rows | Dastan | OpenFPL | lower error |
|---|---:|---:|---:|---|
| 0 minutes (`Zeros`) | 10,902 | **0.581** | 0.964 | Dastan |
| played, ≤2 points (`Blanks`) | 4,562 | **1.410** | 1.518 | Dastan |
| 3-4 points (`Tickers`) | 1,112 | 1.470 | **1.304** | OpenFPL |
| ≥5 points (`Haulers`) | 1,597 | 5.705 | **5.675** | OpenFPL |

This is the most important qualification in the report. **Dastan's overall advantage comes
from non-players and low returns. OpenFPL is closer on tickers and haulers.** The JSON
report also provides this split for GKP, DEF, MID and FWD.

## What we do not claim

- We do not claim any of this is a live result. The 2024-25 headline is on a development
  season, 2025-26 was looked at again after it was scored, and 2026-27 GW8-11 is a recheck
  that is not independent evidence. The sealed test is the live season from 2026-27 GW13,
  and live results can be weaker, above all at the very top of the list.
- We do not claim a starters advantage over OpenFPL: that difference is too small to call.
  Price alone ranks starters better than FPL's own projection does.
- We do not claim anything from 2026-27 GW8-11 beyond what the table shows. It was looked
  at many times while the model was chosen, and four gameweeks are too few to separate a
  real change from noise.
- We do not compare with FPL Review. Synchronized proprietary forecasts for these rows are
  unavailable; copying numbers from OpenFPL's different sample would not be a head-to-head
  comparison.
- We do not claim two- or three-gameweek forecast accuracy. The controlled benchmarks are
  one gameweek ahead.
- The 2024-25 headline covers 24 gameweeks of one season. The OpenFPL test adds 2025-26
  GW1-24, the confirmation blocks add GW23-38 of the same season (GW23-24 are in both),
  and the recheck adds four gameweeks of 2026-27. None of it substitutes for continued
  live tracking.
- The no-`ep_next` arm establishes independence on this 24-gameweek sample, not every
  future season.
- The 60-minute cohort is selected using realized minutes. It diagnoses ranking among
  players who played; it is not a pre-deadline selection rule.
- Starter projections are conservative: the mean prediction among starters (2.734) is below
  the mean actual (3.525). Dastan ranks well; do not read the level as a point estimate.

## Reproduce and audit

```bash
python -m dastan.datasets verify
python -m dastan.artifacts
python -m dastan.evaluate --check
python -m dastan.benchmark_openfpl --check
python -m dastan.benchmark_baselines --check
python -m unittest discover -v
```

The three `--check` commands rebuild each report from its retained predictions and fail if
a checked-in number differs. The commands without `--check` retrain every model for every
block and are slow, so they are not part of normal CI. CI also verifies the evidence
schema, row counts, input hashes and release contracts. Regenerate and review all reports
whenever data, features, model code or the protocol changes, and commit the reports, the
retained predictions and this prose together; the documentation tests reject stale
headline numbers.
