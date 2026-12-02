# Retraining and releasing Dastan

This is the public release checklist for retraining Dastan and publishing the result,
for a mid-season update or an annual rollover. It complements the production
SmartPlayFPL runbook: production source-data and mapping synchronization happen first,
then this repository receives the exact reviewed data and model release.

Do not retrain from memory. Do not overwrite `data/` or `models/` while exploring.
Candidate data belongs under `.cache/`; candidate models belong under `build/` or
`experiments/` (both gitignored).

Before anything is trained, a data release has to pass these: the frozen position priors in
`dastan/rebuild/v14_features.PRIORS` must equal what the new frame fits (the builder
aborts otherwise; re-freeze them deliberately, never implicitly), and
`python -m unittest tests.test_a4` must pass.

## What a release is

Release 1.3.0 is four models (TWR, STACKR, HURR and A4R), three seeds each, in
`models/a5`: 111 model files, `a4r_meta.json`, `config.json`, and `manifest.json` with
the SHA-256 of the other 113. The directory is a byte-for-byte copy of production's
`python/ml/model/artifacts/dastan_a5` at the commit in `models/release.json`. Four more
files in `models/` are needed to retrain and not to predict: `feature_cols.json` (the
392 base features, in order), `core_feature_cols.json`, `hyperparameters.json` (the
XGBoost settings of A4R) and `tuned_params.json`. LightGBM settings and the feature
lists of the other members are in `models/a5/config.json`. Every file is written in a
native format (LightGBM text, XGBoost JSON, JSON); there are no pickles.

## Release modes

| release | data cutoff | training | fitting holdout | target |
|---|---:|---:|---:|---|
| **published (1.3.0)** | GW11 | through GW3 | GW4-11 | 2026-27 |
| next mid-season | GW19 | through GW15 | GW16-19 | 2026-27 |
| end of 2026-27 | GW38 | through GW30 | GW31-38 | 2027-28 |

The "fitting holdout" does three jobs: it early-stops every model, it fits A4R's
scoring-band calibration and blend weight, and its rows are then added back for the
refit (below). Nothing scored on it is out of sample.

A mid-season plan's holdout defaults to the last four gameweeks, and may start earlier
(`--holdout-start`). The published plan does: the window runs from GW4, not GW8,
because goalkeepers have about 75 rows a gameweek, so GW8-11 held 299 goalkeeper
rows against 589 for GW4-11, and the per-position heads and calibration need enough
early-stopping rows. The right answer was more data, not a lower floor.

The plan is generated from `data/season_registry.json`; these windows are not spread
through Python constants. The registry's `published_retraining_plan` is the plan
`dastan.train` runs. Check any plan at any time:

```bash
python -m dastan.release plan
python -m dastan.release plan --mode midseason --season 2026-27 --through-gw 11 --holdout-start 4
python -m dastan.release plan --mode midseason --season 2026-27 --through-gw 19
python -m dastan.release plan --mode annual --season 2026-27
```

## One-time setup

Use the pinned Python 3.12 environment (LightGBM 4.7.0 and XGBoost 3.2.0; other minor
versions can fit different trees from the same data and seed):

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements-data.txt

python -m unittest discover -v
python -m dastan.datasets verify
python -m dastan.mappings
python -m dastan.artifacts
python -m dastan.verify
```

## Retraining

```bash
python -m dastan.train --out build/a5          # 8 threads by default; --n-jobs N
```

The published plan, from the checked-in frame: load the frame and add the 11 ownership
and price features and the 4 position flags (`dastan.a5.load`); train every model on all
rows through 2026-27 GW3 and early-stop it on GW4-11 (100 rounds for the LightGBM
members and the two playing-time models, `early_stopping_rounds` in
`models/a5/config.json`; 30 for A4R's XGBoost classifier heads and 90 for its
regressors, from `models/hyperparameters.json`); then **refit every model on all rows
through GW11**, with its tree count scaled by `1 + 0.5 x (early-stopping rows / training
rows)`, because the refit sees more rows than the early-stopped model did. A4R keeps the
bucket calibration and the blend weight of its early-stopped models. The two
playing-time models that feed STACKR and HURR are trained out of fold on the training
rows, one season at a time (six-gameweek blocks when only one season is in training).
`dastan.train` refuses to write into a non-empty directory and, unless
`--replace-release` is given, into `models/a5`. CI's own comment puts a run at about
half an hour on a four-core runner.

`dastan.train` has no mode flags: it always trains the registry's
`published_retraining_plan`, from `--data-dir` (default `data/`).

### Reproducing the published weights

```bash
python -m dastan.reproduce --n-jobs 8            # retrain, compare holdout quality
python -m dastan.reproduce --n-jobs 8 --strict   # also require identical predictions
```

`dastan.reproduce` trains the published plan into a temporary directory, scores the
GW4-11 fitting holdout with the released and the retrained weights, and prints how many
files are byte-identical, the largest prediction difference per member, and the decision
score of both on both cohorts. By default the decision score of the retrained model must
be within 0.0106 of the release on all players and on starters, the measured seed noise
(METHODOLOGY section 1). `--strict` also requires every prediction to match to 1e-6.

On the release machine, `python -m dastan.reproduce --n-jobs 8 --strict` passed on
2026-12-02, run from a clean export of this release: 107 of the 113 checksummed files
were byte-identical, every prediction was within 8.9e-16 of the release, and the decision
scores on the GW4-11 fitting holdout were unchanged (0.6178 over all players, 0.3904 over
starters).

### The release platform and cross-platform notes

The release platform is **x86-64 Linux** (AMD Ryzen 7 9800X3D), CPU only, Python 3.12,
LightGBM 4.7.0, XGBoost 3.2.0, **8 threads**. Earlier releases were trained on Apple
silicon (arm64); this one is not, and the arm64 reproduction claims of those releases do
not carry over.

- **Thread count matters.** LightGBM's histogram sums, and so its trees, can depend on
  it, and LightGBM writes the thread count into each model file. Files can only be
  byte-identical at `--n-jobs 8`; reproduction needs the same count.
- **Another x86-64 CPU** can sum a histogram in a different order, so a retrain there can
  give slightly different predictions. CI retrains on a GitHub-hosted runner on every
  push, gates on the decision score within 0.0106, and prints the largest prediction
  difference without gating on it.
- **Scoring is portable.** `python -m dastan.verify` reloads the weights and compares
  them with `docs/release_reference.parquet` (production's scorer on the release
  platform, 2026-27 GW4-11, 5,346 rows). On Apple silicon the largest difference was
  2.2e-7, from XGBoost's float32 arithmetic; the LightGBM members were identical to
  1e-15. The tolerance is 1e-6.
- **Retraining on Apple silicon or on another architecture** can fit different trees from
  the same data and seed; this has not been measured for release 1.3.0.

Missing values are kept as NaN in every model; the policy is part of the contract
(`missing_policy` is `nan` in `models/a5/manifest.json`).

## Gate 1: mappings

The editable mapping source is maintained in SmartPlayFPL. This repository contains
two generated contracts:

- `data/mappings/current_*` is the latest operational mapping release used for new
  data;
- `fpl_understat_training_snapshot.csv` and
  `fpl_understat_training_assignments.csv` remain frozen with the published frame.

Never hand-edit a generated current file and never copy the frozen mapping back over
the operational release. After the canonical mapping release is accepted and synced
to production, export it here and run:

```bash
python -m dastan.mappings --refresh-current
python -m dastan.mappings
```

New-season data preparation fails closed until every current club has an Understat
identity. It is normal for promoted clubs to be `awaiting_understat` before Understat
publishes the season, but it is not permissible to train through that state. In the
current operational release all 30 club-registry rows are mapped. A promoted club also
needs its FPL name in `dastan.rebuild.features.FPL_TO_UNDERSTAT` (Coventry City, Hull
City and Ipswich Town were added for the 2026-27 frame): without it the club's `team_*` features join
to nothing and the build still "succeeds".

Frozen assignments are used for all released seasons. For the immediate active
season, `dastan.mappings.assignments_for_seasons()` derives assignments from stable
FPL codes in the accepted operational release; no name-based fallback is used.

## Gate 2: source pins

`data/source_pins.json` is the only place that identifies the Vaastav and fplcache
commits used by the public builder. Before adding a season:

1. select commits that contain every completed gameweek through the cutoff;
2. review both commit hashes rather than using a moving branch;
3. update `data/source_pins.json` in the release PR;
4. retain the generated `downloads.json`, which fingerprints every downloaded byte.

Do not use `--allow-missing-understat` for a release candidate.

## Mid-season release

Start only after GW19 is finished and the production mapping/source pipeline has
completed. Build all released seasons plus the active season into an isolated
directory:

```bash
python -m dastan.datasets all \
  --seasons 2020-21,2021-22,2022-23,2023-24,2024-25,2025-26,2026-27 \
  --raw-dir .cache/dastan-raw-2026-27-gw19 \
  --output-dir .cache/releases/midseason-2026-27-gw19
```

Prepare a fingerprinted candidate. Preparation writes a manifest but neither accepts
the data nor trains a model:

```bash
python -m dastan.release prepare \
  --mode midseason --season 2026-27 --through-gw 19 \
  --candidate-dir .cache/releases/midseason-2026-27-gw19   # add --holdout-start N to widen the holdout
```

Review `dastan_release_candidate.json`, including per-season row/GW/fixture coverage,
the four-position holdout counts, snapshot coverage, mapping release, source pins, and
every SHA256. Then preview and explicitly accept those exact bytes:

```bash
python -m dastan.release accept \
  --manifest .cache/releases/midseason-2026-27-gw19/dastan_release_candidate.json

python -m dastan.release accept \
  --manifest .cache/releases/midseason-2026-27-gw19/dastan_release_candidate.json \
  --apply
```

`dastan.train` has no mode flags and does not read the accepted manifest: it trains the
registry's `published_retraining_plan` from `--data-dir`. So register the accepted
release first (next block), then train from the same data directory into an isolated
model directory:

```bash
python -m dastan.train \
  --data-dir .cache/releases/midseason-2026-27-gw19 \
  --out experiments/midseason-2026-27-gw19 \
  --n-jobs 8
```

If any accepted data, mapping, source pin, feature contract, hyperparameter, or tuning
record changes after acceptance, accept it again (`dastan.release check` compares a
manifest with a data directory) before registering or training.

When publishing the mid-season frame, preview and apply its registry update:

```bash
python -m dastan.release register \
  --manifest .cache/releases/midseason-2026-27-gw19/dastan_release_accepted.json \
  --data-dir .cache/releases/midseason-2026-27-gw19
python -m dastan.release register \
  --manifest .cache/releases/midseason-2026-27-gw19/dastan_release_accepted.json \
  --data-dir .cache/releases/midseason-2026-27-gw19 --apply
```

The command appends `2026-27` to `release_seasons`, updates its coverage/row guard,
and records the accepted GW19 plan. It does **not** add it to `completed_seasons` or
advance `latest_completed_season`, so reproduction uses the exact partial-season plan
without pretending the season is complete.

After registration, promote the accepted data bytes into the release directory and
regenerate the mappings derived from that exact frame. Do this as one release change;
do not commit the temporarily inconsistent state between commands:

```bash
cp .cache/releases/midseason-2026-27-gw19/features.parquet data/
cp .cache/releases/midseason-2026-27-gw19/pre_deadline_ep_next.parquet data/
cp .cache/releases/midseason-2026-27-gw19/pre_deadline_signals.parquet data/
cp .cache/releases/midseason-2026-27-gw19/players.csv data/
python -m dastan.mappings --write
python -m dastan.datasets verify --write-manifest
```

`mappings --write` freezes the exact player snapshot and season/gameweek assignment
intervals present in the newly published frame. The operational `current_*` mapping
release remains separate and continues to drive later active-season additions.

## Annual rollover

Build the just-completed season before the official FPL API rolls to the next roster:

```bash
python -m dastan.datasets all \
  --seasons 2020-21,2021-22,2022-23,2023-24,2024-25,2025-26,2026-27 \
  --raw-dir .cache/dastan-raw-2026-27-final \
  --output-dir .cache/releases/annual-2026-27

python -m dastan.release prepare \
  --mode annual --season 2026-27 \
  --candidate-dir .cache/releases/annual-2026-27

python -m dastan.release accept \
  --manifest .cache/releases/annual-2026-27/dastan_release_candidate.json
python -m dastan.release accept \
  --manifest .cache/releases/annual-2026-27/dastan_release_candidate.json --apply

# then, after `register --apply` below:
python -m dastan.train \
  --data-dir .cache/releases/annual-2026-27 \
  --out experiments/annual-2026-27 \
  --n-jobs 8
```

When the reviewed data is published, preview and apply `python -m dastan.release
register` with the annual accepted manifest and data directory, exactly as above.
For an annual plan it moves `2026-27` into `completed_seasons`, advances
`latest_completed_season`, and records the accepted annual plan. Commit the registry
with the new immutable data manifest. Copy the four accepted data files and regenerate
the frozen mappings/release manifest with the same commands shown in the mid-season
section, substituting `.cache/releases/annual-2026-27`. Archived coverage is preserved
and only the immediate successor can be registered.

## Candidate verification and promotion

Reload the candidate artifacts and score them on their fitting holdout:

```bash
python -m dastan.verify --model-dir build/a5 --season 2026-27 --gw 4 11
```

(`--gw` is the candidate's own holdout, for example `16 19` for a GW19 mid-season
release. The comparison with `docs/release_reference.parquet` runs only for `models/a5`
itself.) The holdout rows are inside the candidate's training data after the refit, so
the scores printed say the weights reload and score validly, not that they generalise.
Judge generalisation on chronological blocks the weights never saw, and do not tune on
a release holdout after inspecting it. The documented three-seed keep margin is 0.0061.

Review every `paired_baselines` result too. FPL `ep_next`, previous-five form, and
last-match points are only valid when Dastan is rescored on the exact same eligible
player-gameweek rows; price is ranking-only. Missing forecasts must be excluded from
both sides, never imputed as zero. Do not import FPL Review or any other published
score from a different season, horizon, or row set and present it as a head-to-head.

Before promotion, regenerate the checked evidence when its inputs changed (each fits
every model again, per block, and writes its retained predictions):

```bash
python -m dastan.evaluate --n-jobs 8              # walk-forward blocks -> docs/evaluation.json
python -m dastan.benchmark_openfpl --n-jobs 8     # OpenFPL regime
python -m dastan.benchmark_baselines --n-jobs 8   # paired baselines and the independence arm
```

and check each report against its retained predictions without fitting anything:

```bash
python -m dastan.evaluate --check
python -m dastan.benchmark_openfpl --check
python -m dastan.benchmark_baselines --check
```

The OpenFPL benchmark is required when the recipe, feature contract, training data,
or benchmark protocol changes. A weights-only release under an unchanged recipe may
retain the existing controlled report, but reviewers must confirm its provenance and
limitations. Commit the JSON reports, the retained predictions and the matching prose
together; the documentation tests reject stale headline numbers. Release 1.2.0's reports are kept in `docs/archive/`.

Public promotion is an atomic, explicit operation, and it promotes what production
serves rather than a local candidate: the weights are trained and put into production
first, and this repository then takes a byte-for-byte copy. Supply production's
`dastan_a5` artifacts directory and the exact SmartPlayFPL commit that holds it:

```bash
python -m dastan.release promote \
  --source <production dastan_a5 directory> \
  --production-commit FULL_40_CHARACTER_COMMIT

python -m dastan.release promote \
  --source <production dastan_a5 directory> \
  --production-commit FULL_40_CHARACTER_COMMIT \
  --apply
```

Without `--apply` it verifies the source against its own manifest and reports how many of
its files differ from `models/a5`. With it, the files are staged, checked again, swapped
in atomically, and `models/release.json` is rewritten with the commit and the manifest's
SHA-256. A failed swap restores the previous directory.

## Final release checks

Run all of these from a clean checkout:

```bash
python -m unittest discover -v
python -m dastan.datasets verify
python -m dastan.mappings
python -m dastan.artifacts
python -m dastan.verify
python -m dastan.evaluate --check
python -m dastan.benchmark_openfpl --check
python -m dastan.benchmark_baselines --check
python -m dastan.reproduce --n-jobs 8 --strict   # on the release platform (x86-64 Linux)
```

The release PR must contain together:

- new immutable data and `data/release_manifest.json`, if the training frame changed;
- the advanced season registry, if a season completed;
- the exact operational mapping projection and manifest;
- the 114 files of `models/a5` (its 113 checksummed files and `manifest.json`), the four
  retraining files, and `models/release.json`;
- updated accuracy/evaluation evidence and documentation;
- the full production commit linking public artifacts to what SmartPlayFPL serves.

CI runs on x86-64 Linux (GitHub-hosted runners): the offline tests, the dataset, mapping
and weight checks, the three `--check` commands, `python -m dastan.verify` and
`python -m dastan.artifacts`, and a retrain that must land within the 0.0106 seed noise
of the release. The retrain also prints the largest prediction difference, which is
reported and not gated (see [the release platform](#the-release-platform-and-cross-platform-notes)).
Merge only when all of these pass.

## Recovery rules

- A failed preparation changes no released data or model.
- A changed candidate must be prepared and accepted again; never edit an accepted
  manifest.
- A failed model promotion restores the prior `models/a5` directory.
- Old seasons are append-only. Provider corrections are reported as drift, not
  silently folded into the immutable release.
- A missing promoted-club mapping is a hard stop, not permission to guess an ID.
- The public frozen mapping changes only with a new model/data release; current
  operational mappings may update independently between model releases.
