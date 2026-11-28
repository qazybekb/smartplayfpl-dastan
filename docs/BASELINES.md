# Reproducible baselines

This report is generated from retained, out-of-sample walk-forward predictions.
Every head-to-head comparison restricts Dastan and the baseline to identical
player-gameweek rows. Ranking metrics are calculated within each gameweek and
then averaged.

```bash
python -m dastan.benchmark_baselines --seeds 3 --n-jobs 8
```

Scope: **24 gameweeks, 17,622 player-gameweeks**.

## FPL's projection

FPL `ep_next` is the strongest free external baseline available in the official
game. It is also one Dastan input, so the full-model row measures value added
over FPL; the separately retrained no-`ep_next` row tests independence. That arm
drops every column derived from the projection (`ar_ep_next`, `ep_next_clean`,
`snap_ep_missing`), not just the raw one.

| cohort | forecast | rows | objective | Spearman | NDCG@10 | MAE | RMSE |
|---|---|---:|---:|---:|---:|---:|---:|
| all | **Dastan** | 17,307 | 0.6124 | 0.7481 | 0.4768 | 0.932 | 1.852 |
| all | **Dastan without `ep_next`** | 17,307 | 0.6105 | 0.7471 | 0.4739 | 0.936 | 1.851 |
| all | **FPL `ep_next`** | 17,307 | 0.5321 | 0.6696 | 0.3946 | 1.070 | 2.090 |
| starters | **Dastan** | 4,835 | 0.4045 | 0.2977 | 0.5113 | 2.162 | 3.156 |
| starters | **Dastan without `ep_next`** | 4,835 | 0.4029 | 0.2992 | 0.5067 | 2.160 | 3.153 |
| starters | **FPL `ep_next`** | 4,835 | 0.3139 | 0.2071 | 0.4207 | 2.546 | 3.523 |

Paired-gameweek bootstrap (95%): objective advantage
**+0.0562 to +0.1042**; MAE reduction
**0.118 to 0.158 points**. This interval resamples the
24 test gameweeks; it does not add another layer of model-seed uncertainty.

Removing `ep_next` still leaves an objective advantage of
**+0.0784** over FPL. Adding the feature
back changes Dastan's objective by only
**+0.0019**; see the JSON report for its
paired interval and error metrics.

## Public baselines

The table below reports the all-player cohort. `Price` is a ranking proxy, not a
points forecast, so point-error metrics do not apply.

| baseline | coverage | Dastan objective | baseline objective | advantage | baseline MAE |
|---|---:|---:|---:|---:|---:|
| FPL ep_next | 17,307/17,622 (98.2%) | 0.6124 | 0.5321 | +0.0803 | 1.070 |
| Last appearance points | 17,547/17,622 (99.6%) | 0.6119 | 0.4977 | +0.1142 | 1.122 |
| Last-5 appearance mean | 17,547/17,622 (99.6%) | 0.6119 | 0.5317 | +0.0802 | 1.025 |
| Price | 17,622/17,622 (100.0%) | 0.6117 | 0.3571 | +0.2546 | n/a |

## Participation

The 60-minute head is evaluated as a probability model, separately from xPts.
AUC measures ranking of participation likelihood; Brier measures probability
calibration and sharpness. AUC is not classification accuracy.

| AUC | Brier | 60-minute base rate |
|---:|---:|---:|
| 0.9537 | 0.0769 | 27.6% |

## Error sanity check

An all-player MAE can look artificially good because most registered players do
not appear. The constant-zero forecast is included as an error-only sanity check;
it cannot rank players and therefore has no Spearman or NDCG score.

| forecast | rows | MAE | RMSE |
|---|---:|---:|---:|
| Dastan | 17,622 | 0.920 | 1.843 |
| Always zero | 17,622 | 1.145 | 2.605 |

## OpenFPL-style return buckets

These outcome-conditioned errors use the buckets from the OpenFPL paper.
They explain *where* error occurs; they do not test whether a model can identify a
future bucket before the match. The test window differs, so these numbers are not
directly comparable with OpenFPL's paper tables.

| actual outcome | rows | Dastan RMSE (MAE) | FPL `ep_next` RMSE (MAE) |
|---|---:|---:|---:|
| Zeros | 10,181 | 0.640 (0.290) | 0.740 (0.300) |
| Blanks | 4,979 | 1.407 (1.074) | 2.034 (1.443) |
| Tickers | 645 | 1.426 (1.106) | 2.290 (1.771) |
| Haulers | 1,502 | 5.438 (4.730) | 5.572 (4.770) |

## Error by position

This is the same paired `ep_next` sample, split by the player's FPL position.

| position | rows | Dastan RMSE (MAE) | FPL `ep_next` RMSE (MAE) |
|---|---:|---:|---:|
| GKP | 1,775 | 1.579 (0.723) | 1.826 (0.936) |
| DEF | 5,853 | 1.809 (0.946) | 2.008 (1.067) |
| MID | 7,760 | 1.898 (0.935) | 2.159 (1.089) |
| FWD | 1,919 | 2.069 (1.069) | 2.340 (1.138) |

## Limits of comparison

- Eligibility for the `ep_next` comparison is unchanged from the previous release:
  exactly `-1` is treated as a missing forecast. The A4 snapshot flags show that 252 of
  the 315 excluded clean-block rows carry a genuine `-1.0` forecast, so FPL's coverage
  here is slightly understated rather than flattered.
- The public benchmark is one gameweek ahead. Historical two- and three-gameweek
  pre-deadline forecasts were not captured, so no multi-horizon claim is made.
- FPL Review is not included. A fair comparison requires licensed forecasts
  captured before the same deadlines; OpenFPL's paper values use a different test
  window and cannot be pasted beside Dastan's numbers.
- The separate OpenFPL head-to-head retrains both methods under OpenFPL's published
  regime and scores 18,173 identical rows. See `openfpl_benchmark.json`.

The machine-readable source is [`baseline_benchmark.json`](baseline_benchmark.json),
and the retained predictions are
[`walkforward_predictions.parquet`](walkforward_predictions.parquet).
