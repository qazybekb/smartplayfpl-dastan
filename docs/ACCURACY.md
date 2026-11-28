# Accuracy

Dastan is evaluated against things an FPL manager could actually use instead:
FPL's official `ep_next`, OpenFPL, recent points, player price, and the previous
Dastan recipe. A score without those references is not an accuracy claim.

There are two controlled protocols. Do not compare a number from one protocol with a
number from the other:

| protocol | purpose | train / test | rows |
|---|---|---|---:|
| clean walk-forward | Dastan, `ep_next`, simple baselines, prior recipe | three 2024-25 blocks | 17,622 player-GWs |
| OpenFPL head-to-head | Dastan, OpenFPL, `ep_next`, simple baselines | train 2020-21..2023-24; test 2025-26 GW1-24 | 18,173 player-GWs |

Both operate at **player-gameweek grain**. Metrics are computed inside each gameweek
and then averaged. Every paired comparison restricts all methods to the exact same
eligible rows. Dastan predictions are the arithmetic mean of seeds 42, 7, and 2026.

The machine-readable evidence is [`evaluation.json`](evaluation.json),
[`baseline_benchmark.json`](baseline_benchmark.json), and
[`openfpl_benchmark.json`](openfpl_benchmark.json). The retained
[`walkforward_predictions.parquet`](walkforward_predictions.parquet) can reproduce the
clean baseline report without fitting models again.

## The short answer

This is the A4 release: 392 features, missing values kept as NaN, and a repaired frame
(see [DATA.md](DATA.md)). Under the identical protocols and seeds, against the previous
release:

| measure | previous release | A4 | change | against the 0.0061 floor |
|---|---:|---:|---:|---|
| clean walk-forward, all players | 0.6090 | 0.6117 | +0.0027 | inside the 0.0061 noise floor |
| clean walk-forward, 60+ minutes | 0.3977 | 0.4058 | +0.0081 | above the noise floor |
| advantage over FPL `ep_next`, all players | 0.0776 | 0.0803 | +0.0027 | inside the 0.0061 noise floor |
| advantage over FPL `ep_next`, 60+ minutes | 0.0824 | 0.0906 | +0.0082 | above the noise floor |
| OpenFPL regime, all players | 0.5641 | 0.5560 | -0.0081 | below the noise floor (worse) |
| OpenFPL regime, 60+ minutes | 0.2626 | 0.2643 | +0.0017 | inside the 0.0061 noise floor |
| 60-minute AUC (clean) | 0.9538 | 0.9537 | -0.0001 | not a decision score |
| MAE, all players (clean) | 0.918 | 0.920 | +0.003 | lower is better |
| MAE, 60+ minutes (clean) | 2.171 | 2.159 | -0.012 | lower is better |

Read that table before anything below. **A4 is not a clear headline improvement.** On the
clean walk-forward blocks the all-player score moves by +0.0027, inside the
noise floor, and the 60-minute score by +0.0081, just above it. Under
the OpenFPL regime the all-player score is **-0.0081** — worse than the previous release, and
outside the noise floor in that direction — while the 60-minute score is inside it. What A4 does
is move the 60-minute cohort up on the clean blocks and repair a frame that was
systematically wrong in 2025-26 and 2026-27. The unofficial experiments in
[FEATURES.md](FEATURES.md) prefer A4 most where that damage was largest; those numbers are
not clean evidence (see "How selected this evidence is" there).

On the clean 2024-25 walk-forward blocks, Dastan's decision score is **0.6117** over all
players and **0.4058** over players who reached 60 minutes. The score is
`0.5 × Spearman + 0.5 × NDCG@10`; it is a ranking score, not "61.17% accurate."

Against FPL's official projection on the **same 17,307 rows**:

| cohort | Dastan | FPL `ep_next` | delta | previous release's delta |
|---|---:|---:|---:|---:|
| all players | **0.6124** | 0.5321 | **+0.0803** | +0.0776 |
| 60+ minutes | **0.4045** | 0.3139 | **+0.0906** | +0.0824 |

Under the separate OpenFPL protocol, Dastan and OpenFPL are trained without the test
season and scored on the same 18,173 rows:

| cohort | Dastan | OpenFPL | delta | paired 95% interval | previous release's delta |
|---|---:|---:|---:|---:|---:|
| all players | **0.5560** | 0.5044 | **+0.0516** | **+0.0344 to +0.0700** | +0.0597 |
| 60+ minutes | 0.2643 | 0.2564 | +0.0079 | -0.0097 to +0.0257 | +0.0062 |

The interval resamples gameweeks while holding the fitted predictions fixed. It
measures week-to-week variation, not all uncertainty in model training.

The conclusion is narrower than "Dastan wins": **Dastan is clearly better over the
full player pool, while Dastan and OpenFPL are not distinguishable among 60-minute
players on this sample.** The return-band table below shows why.

## How to read the metrics

| metric | direction | interpretation |
|---|---|---|
| decision score | higher | `0.5 × Spearman + 0.5 × NDCG@10`; model-selection score |
| Spearman | higher | quality of the full player ranking within each gameweek |
| NDCG@10 | higher | quality of the ten players ranked highest |
| MAE / RMSE | lower | absolute / squared points error |
| top-10 overlap | higher | fraction of actual top ten found in predicted top ten |
| p60 AUC | higher | ranking quality for reaching 60 minutes; not classification accuracy |
| Brier | lower | calibration and sharpness of the 60-minute probability |

Two cohorts are always shown:

| cohort | question | important caveat |
|---|---|---|
| all players | can the model rank the entire available pool? | most rows are non-players, so availability dominates |
| 60+ minutes | can it rank players who actually played substantial minutes? | harder and much noisier; selected after the match only for diagnosis |

MAE should not be compared across the cohorts. Removing non-players removes many easy
zero-point rows.

## Clean walk-forward evaluation

Each eight-gameweek block is retrained from scratch using only earlier data. Later
seasons are removed when an earlier window is evaluated. These results use the exact
current **392-feature** public contract, missing values kept as NaN, and the three-seed
prediction ensemble. The frozen position priors inside the new features are fitted on
2020-21..2023-24, which precedes all three blocks.

**How clean "clean" is.** No feature, hyperparameter, prior or threshold was tuned on these
blocks. A pooled summary of the 2024-25 blocks was nevertheless viewed while A4 was being
chosen, so they are *not* untouched; they are the blocks least involved in the selection.
2026-27 GW5-11 was inspected repeatedly while A4 was chosen and is not used here as evidence.

### Dastan on every clean row

| metric | all players | 60+ minutes |
|---|---:|---:|
| decision score | **0.6117** | **0.4058** |
| Spearman | 0.7466 | 0.3004 |
| NDCG@10 | 0.4768 | 0.5113 |
| MAE | 0.920 | 2.159 |
| RMSE | 1.837 | 3.153 |
| mean prediction | 1.128 | 2.696 |
| mean actual | 1.133 | 3.525 |
| player-gameweeks | 17,622 | 4,849 |

Dastan is well calibrated across the full pool (1.128 predicted versus 1.133 actual)
and conservative among 60-minute players (2.696 versus 3.525). That is one reason to
use it primarily as a ranking, not as a promise of an exact score.

### Paired baselines

Every row below is its own exact-row comparison. `ep_next` has 98.2% coverage; the
recent-points baselines have 99.6%. Price covers the full frame but is **rank-only**:
price is not measured in FPL points, so MAE or RMSE for it would be meaningless. The
`ep_next` eligibility rule is unchanged from the previous release (exactly `-1` means "no
forecast"); the A4 snapshot flags show 252 of the 315 excluded rows hold a genuine `-1.0`
forecast, so the coverage is slightly understated.

All players:

| baseline | Dastan, same rows | baseline | delta | rows | GWs |
|---|---:|---:|---:|---:|---:|
| FPL `ep_next` | **0.6124** | 0.5321 | **+0.0803** | 17,307 | 24 |
| previous-five mean | **0.6119** | 0.5317 | **+0.0802** | 17,547 | 24 |
| last match points | **0.6119** | 0.4977 | **+0.1142** | 17,547 | 24 |
| price, rank-only | **0.6117** | 0.3571 | **+0.2546** | 17,622 | 24 |
| previous recipe on repaired data | **0.6117** | 0.6098 | **+0.0019** | 17,622 | 24 |
| v12 recipe | **0.6117** | 0.5871 | **+0.0246** | 17,622 | 24 |

Players who reached 60 minutes:

| baseline | Dastan, same rows | baseline | delta | rows | GWs |
|---|---:|---:|---:|---:|---:|
| FPL `ep_next` | **0.4045** | 0.3139 | **+0.0906** | 4,835 | 24 |
| previous-five mean | **0.4062** | 0.2760 | **+0.1302** | 4,841 | 24 |
| last match points | **0.4062** | 0.2343 | **+0.1719** | 4,841 | 24 |
| price, rank-only | **0.4058** | 0.3584 | **+0.0474** | 4,849 | 24 |
| previous recipe on repaired data | **0.4058** | 0.3947 | **+0.0111** | 4,849 | 24 |
| v12 recipe | **0.4058** | 0.3868 | **+0.0190** | 4,849 | 24 |

"Previous recipe on repaired data" is the previous release's 286 features and zero-fill,
retrained on the repaired frame, so the difference to A4 is the new feature families and
the NaN policy. Comparing it with the previous release's published 0.6090 / 0.3977
(old frame) isolates the data repairs: +0.0008 all, -0.0031 starters.

For point forecasts, the error comparison against `ep_next` is also favourable:

| cohort | Dastan MAE | `ep_next` MAE | Dastan RMSE | `ep_next` RMSE |
|---|---:|---:|---:|---:|
| all players | **0.932** | 1.070 | **1.852** | 2.090 |
| 60+ minutes | **2.162** | 2.546 | **3.156** | 3.523 |

### Independence from FPL's input

`ep_next` is one of Dastan's inputs, so the head-to-head alone cannot show that the gain
is independent of FPL's forecast. A separate three-seed arm retrains the same architecture
without it. In A4 three columns carry the projection — `ar_ep_next`, `ep_next_clean`
(the same number with the -1 sentinel removed) and `snap_ep_missing` — so the arm drops
all three; removing only `ar_ep_next` would leave the forecast in through the back door.
On the 17,307 FPL-covered rows:

| forecast | decision score | MAE | delta versus FPL |
|---|---:|---:|---:|
| Dastan | **0.6124** | **0.932** | **+0.0803** |
| Dastan without `ep_next` | **0.6105** | 0.936 | **+0.0784** |
| FPL `ep_next` | 0.5321 | 1.070 | - |

The full-model advantage has a paired-gameweek 95% interval of **+0.0562 to +0.1042**;
its MAE reduction is **0.118 to 0.158 points**. Across all 17,622 clean rows, adding
`ep_next` back changes Dastan's decision score by **+0.0019**, with an interval of
**-0.0045 to +0.0090**. The observed lead over FPL remains
when its projection is not an input. These intervals resample the 24 test gameweeks
while holding each three-seed forecast ensemble fixed.

### Per-block decision score

All players (`v13 recipe` is the previous release's recipe on the repaired frame):

| block | Dastan | on `ep_next` rows | FPL `ep_next` | no availability | v13 recipe | v12 recipe |
|---|---:|---:|---:|---:|---:|---:|
| 2024-25 GW15-22 | 0.6159 | 0.6167 | 0.5416 | 0.6139 | 0.6108 | 0.5900 |
| 2024-25 GW23-30 | 0.6249 | 0.6254 | 0.5442 | 0.6141 | 0.6232 | 0.6075 |
| 2024-25 GW31-38 | 0.5943 | 0.5952 | 0.5105 | 0.5780 | 0.5955 | 0.5637 |

Players who reached 60 minutes:

| block | Dastan | on `ep_next` rows | FPL `ep_next` | no availability | v13 recipe | v12 recipe |
|---|---:|---:|---:|---:|---:|---:|
| 2024-25 GW15-22 | 0.4135 | 0.4117 | 0.3211 | 0.4096 | 0.3998 | 0.3963 |
| 2024-25 GW23-30 | 0.4152 | 0.4143 | 0.3131 | 0.4220 | 0.4031 | 0.4052 |
| 2024-25 GW31-38 | 0.3887 | 0.3875 | 0.3075 | 0.3773 | 0.3811 | 0.3589 |

Availability (the three `sig_*` columns plus the two A4 columns derived from the same
snapshot) improves the all-player average by **+0.0097** here and the 60-minute average by
**+0.0028**. Against the predeclared 0.0061 three-seed keep margin, the all-player figure is above it and the 60-minute figure is below it.
That pattern is consistent with the mechanism — availability helps identify who plays — and is
not evidence of a starter-ranking gain: the 60-minute block results disagree in sign.
(Previous release: **+0.0044** all, **+0.0001** 60+.)

### Practical and minutes metrics

| result | value |
|---|---:|
| actual top-ten players found in predicted top ten | **1.96 of 10** |
| top prediction finishes in actual top ten | **11 of 24 GWs (45.8%)** |
| 60-minute AUC | **0.9537** |
| 60-minute Brier score | **0.0769** |

Actual top-ten scorers are dominated by difficult-to-predict hauls. The overlap is
useful context for what a high rank correlation does—and does not—guarantee.

## Controlled head-to-head with OpenFPL

[OpenFPL](https://github.com/daniegr/OpenFPL) is the fairest external reference because
Dastan's rolling feature engineering originates there. To avoid scoring Dastan on a
window its released weights saw, Dastan is retrained using OpenFPL's four-season
development regime: 2020-21..2023-24 training, 2024-25 early stopping, and 2025-26
GW1-24 testing. Dastan uses three seeds here; OpenFPL's stored predictions are fixed.

### Primary exact-row result

| metric, all players | Dastan | OpenFPL | delta |
|---|---:|---:|---:|
| decision score | **0.5560** | 0.5044 | **+0.0516** |
| Spearman | **0.7533** | 0.6961 | **+0.0572** |
| NDCG@10 | **0.3586** | 0.3128 | **+0.0458** |
| MAE | **0.960** | 1.167 | **-0.207** |
| RMSE | **1.929** | 2.017 | **-0.088** |

Against the previous release's own run of this protocol (decision score 0.5641, NDCG@10
0.3744, MAE 0.948), A4 is **-0.0081** on the decision score and
**-0.0158** on NDCG@10, and keeps its lead over OpenFPL on all four metrics. This
regime trains on four seasons only, so the repairs that matter most (2025-26 and 2026-27
Understat gaps) are mostly outside its training window; it is an unfavourable place to look
for A4's benefit, and it is reported because it is the second controlled protocol.

For 60-minute players, Dastan's decision-score delta is only +0.0079 and its paired
95% interval (-0.0097 to +0.0257) crosses zero. OpenFPL has Spearman 0.1334 versus
Dastan's 0.1392, and MAE 2.319 versus 2.339; Dastan has NDCG@10 0.3893
versus 0.3794. Treat the two methods as tied in this cohort.

### Three-way comparison with official FPL

The provenance-checked `ep_next` data cover 17,888 of the OpenFPL test rows. All three
models are rescored on that subset:

| cohort | Dastan | OpenFPL | FPL `ep_next` |
|---|---:|---:|---:|
| all players | **0.5566** | 0.5048 | 0.4946 |
| 60+ minutes | **0.2644** | 0.2566 | 0.2123 |

The previous-five baseline covers 17,927 rows and scores 0.4883, versus Dastan at
0.5569 and OpenFPL at 0.5072 on those same rows. Price covers all 18,173 rows and
scores 0.3382 as a rank-only baseline.

### Return bands, following OpenFPL

OpenFPL reports error separately for non-players, blanks, 3–4 point returns, and
haulers. Applying the same idea to the exact shared rows produces this RMSE table
(lower is better):

| realized return | rows | Dastan | OpenFPL | lower error |
|---|---:|---:|---:|---|
| 0 minutes (`Zeros`) | 10,902 | **0.596** | 0.964 | Dastan |
| played, ≤2 points (`Blanks`) | 4,562 | **1.391** | 1.518 | Dastan |
| 3–4 points (`Tickers`) | 1,112 | 1.457 | **1.304** | OpenFPL |
| ≥5 points (`Haulers`) | 1,597 | 5.739 | **5.675** | OpenFPL |

This is the most important qualification in the report. **Dastan's overall advantage
comes from non-players and low returns. OpenFPL is slightly better on tickers and
haulers.** The JSON report also provides this split for GKP, DEF, MID, and FWD.

## What we do not claim

- We do not claim A4 is more accurate than the previous release. The clean-block change
  is +0.0027 / +0.0081 (all / 60+), the OpenFPL-regime change is -0.0081 / +0.0017, and
  the noise floor of a three-seed comparison is 0.0061.
- We do not claim anything from 2026-27 GW5-11. It was inspected repeatedly while A4 was
  chosen, and the released weights were trained on 2026-27 GW1-3 and early-stopped on
  GW4-11. Live tracking of later gameweeks is the only clean test left.
- We do not compare with FPL Review. Synchronized proprietary forecasts for these
  rows are unavailable; copying numbers from OpenFPL's different 2024-25 sample would
  not be a head-to-head comparison.
- We do not claim two- or three-gameweek forecast accuracy. The controlled benchmark
  here is one gameweek ahead.
- The clean walk-forward suite covers 24 gameweeks of one season. The OpenFPL test adds
  24 gameweeks of a second season, but neither substitutes for continued live tracking.
- The no-`ep_next` arm establishes independence on this 24-gameweek sample, not every
  future season. Continued prospective tracking remains necessary.
- The 60-minute cohort is selected using realized minutes. It diagnoses ranking among
  players who played; it is not a pre-deadline selection rule.
- The unofficial five-seed GPU experiments in [FEATURES.md](FEATURES.md) are evidence of
  how A4 was chosen, not of how accurate it is.

## Reproduce and audit

```bash
python -m dastan.datasets verify
python -m dastan.artifacts
python -m dastan.benchmark_baselines --check
python -m dastan.evaluate --scope clean --seeds 3
python -m dastan.benchmark_openfpl --seeds 3
python -m unittest discover -v
```

The two training benchmarks are intentionally not part of normal CI because they fit
dozens of XGBoost heads. CI regenerates the clean baseline report from retained
predictions, then verifies the evidence schema, row counts, input hashes, and release
contracts. Regenerate and review all reports whenever data, features, model code, or
the evaluation protocol changes. The A4 reports were produced on CPU with XGBoost 3.2.0.
