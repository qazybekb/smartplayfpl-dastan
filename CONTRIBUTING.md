# Contributing to Dastan

Dastan welcomes model, evaluation, documentation, and data-provenance improvements.
The standard is not whether an idea sounds useful; it is whether the result survives
the chronological, multi-seed protocol in this repository.

## Set up

Use Python 3.12 and the pinned environment:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m dastan.verify
python -m dastan.datasets verify
python -m dastan.artifacts
python -m dastan.evaluate --check
python -m dastan.benchmark_openfpl --check
python -m dastan.benchmark_baselines --check
python -m dastan.reproduce
```

`verify` reloads the 111 published model files, checks them against
`models/a5/manifest.json`, and compares their predictions with
`docs/release_reference.parquet`. `reproduce` retrains all four members in a temporary
directory and requires the decision score on the fitting holdout to be within the
documented 0.0106 seed noise. It also reports exact file and prediction differences.
Use `python -m dastan.reproduce --strict` only on the release platform (x86-64 Linux,
CPU, 8 threads; see [`docs/RETRAINING.md`](docs/RETRAINING.md)) when changing weights.
The three-seed evidence standard below uses the tighter 0.0061 keep margin.

## Run an experiment

Do not overwrite `models/` while exploring. Write candidate artefacts under the
gitignored `experiments/` directory:

```bash
python -m dastan.train --out experiments/candidate
python -m dastan.evaluate --out experiments/evaluation.json
python -m dastan.benchmark_baselines --n-jobs 8
```

Changes to the model belong in `dastan/a5.py` (the four members and their training) and,
for the XGBoost member, `dastan/model.py`; every member already averages the three seeds. Feature-family changes
should be expressed through `dastan/data.py` and documented with their provenance.

## Evidence required

- Score predictions within each gameweek at player-gameweek grain.
- Score every head-to-head on identical rows and report baseline coverage.
- Report both the all-player and 60-plus-minute starter cohorts.
- Use the three published seeds: 42, 7, and 2026.
- Compare the effect with the measured 0.0061 keep margin.
- Do not use a discovery or tuning window as confirmation evidence.
- Preserve deadline anchoring. Raw snapshot columns keep `-1` for "no snapshot" and are
  accompanied by the presence flags (`snap_*_missing`, `ep_next_clean`); a missing value in
  any other column stays NaN and reaches the trees as NaN (`dastan.model.design_matrix`
  for XGBoost; LightGBM reads NaN natively). Never write 0 for a value that was not
  measured.
- State the missing-value policy of every arm you compare. Weights are only comparable
  with weights trained and scored under the same one.
- Say which of your evaluation windows you looked at while choosing what to try.

A useful negative result is welcome. Record what was tried, the exact window and seeds,
and why it should remain rejected.

## New data

The repository contains both the immutable derived frame and the optional public-source
builder. Read [`docs/REBUILDING_DATA.md`](docs/REBUILDING_DATA.md) before changing it.
New or updated data must document its source, join keys, capture time, deadline
acceptance rule, coverage, missing-value policy, and licence. Never admit information
captured after the FPL deadline for the gameweek being predicted.

Seasonal model releases must follow [`docs/RETRAINING.md`](docs/RETRAINING.md). Data
preparation and acceptance are separate actions, and a completed season is appended
through the registry rather than by changing Python constants.

## Pull requests

Include:

1. The hypothesis and mechanism.
2. The exact commands used.
3. Per-cohort, multi-seed results and the relevant baseline.
4. Runtime or model-size changes.
5. Any provenance or licensing implications.

Run `python -m dastan.verify`, `python -m dastan.artifacts`,
`python -m dastan.datasets verify`, the three `--check` commands
(`dastan.evaluate`, `dastan.benchmark_openfpl`, `dastan.benchmark_baselines`),
and `python -m unittest discover -v` before opening the pull request. Changes to training
code, dependencies, features, or released weights must also pass
`python -m dastan.reproduce`. Changes to FPL/Understat identities must pass
`python -m dastan.mappings`.
