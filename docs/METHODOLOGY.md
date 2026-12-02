# Methodology

How Dastan is evaluated, and why the protocol is stricter than it first appears
necessary. If you take one thing from this repository, take this document rather than
the model.

---

## 1. The number that governs everything: noise

Train the identical configuration on the identical data with a different random seed,
and the objective moves by **0.0106 on average, and 0.0178 at worst**.

That is larger than almost every real feature effect anyone will ever measure on FPL
data. It means a single-seed experiment showing "+0.005 from my new feature" is
**indistinguishable from having changed nothing at all**.

So every result here uses **three seeds (42, 7, 2026)**, and the threshold for keeping
a feature is derived from that measurement rather than chosen:

```
keep margin = 0.0106 / sqrt(3) = 0.0061
```

This is not conservatism for its own sake. Before this was measured, the working
threshold was 0.0020 — **5.3× below the noise it was screening against**. A protocol
like that does not detect signal; it manufactures it. One feature family entered an
earlier version of this model on a "+0.0058" that turned out to be entirely inside its
own measurement error.

**If you fork this repo and add features, measure your seed noise first.** It costs one
afternoon and it determines whether anything else you do means anything.

---

## 2. Scoring inside a gameweek, never pooled

Metrics are computed **within each gameweek and then averaged**, never by pooling every
player-gameweek in a season into one correlation.

Pooling flatters a model badly. Most of the variance across a pooled season is
*between* gameweeks — blank weeks against double gameweeks, easy fixture runs against
hard ones. A model can score a superb pooled Spearman while being no use at the only
question a manager faces: **given this week, who do I pick?**

The difference is not cosmetic. Pooled Spearman on this data reads around 0.73; the
per-gameweek figure for the same predictions is a different number measuring a
different thing. Anyone comparing FPL models should check which one is being quoted.

Grain is **player-gameweek**, not player-fixture. A double gameweek is two fixtures but
one decision, so its fixtures are summed before scoring. Scoring at fixture grain
double-counts exactly the players whose weeks matter most.

---

## 3. Two cohorts, always, and only one of them is optimised

Every number in this repository is reported for two populations:

| cohort | who | what it measures |
|---|---|---|
| **all** | every player in the pool | ~59% recorded zero minutes, so this rewards knowing **who will not play** |
| **starters** | played 60+ minutes | much harder, much noisier — **who you were actually choosing between** |

These behave differently and can disagree. A change that improves availability
prediction moves `all` substantially and `starters` barely at all, because it is
answering "does he feature?" rather than "how well does he do?".

`starters` is **reported but never optimised against**. That asymmetry is deliberate:
it means a model that wins only by getting better at predicting non-players is visible
in the numbers rather than hidden by them.

---

## 4. Chronological splits, and the season you forget to drop

Training data always precedes test data. That much is obvious. Two failures are not.

**Failure 1 — the later season left in.** Holding back 2024-25 GW31-38 as a test window
while leaving all of 2025-26 in the training set trains the model on a full year of
football from *after* the window it is being judged on. The split must drop every later
season, not merely later gameweeks. `evaluate.block_split` does this.

**Failure 2 — the deadline is not the kickoff.** Rolling features are normally built by
shifting one row back, ordered by kickoff. In a double gameweek both fixtures share one
deadline, so sorted by kickoff the second fixture's "previous match" is the first
fixture of the same gameweek — a result nobody had seen when the squad was locked.

Measured on this dataset: **6,958 player-gameweeks contain more than one fixture, and
40.6% of them carried different rolling values across those fixtures** before this was
fixed. The correction (`data.anchor_to_deadline`) broadcasts the earliest fixture's
history across the whole gameweek, and `data.assert_deadline_anchored` fails loudly if
a frame violates it.

---

## 5. Discovery windows and confirmation windows are different windows

Screening many candidates on the same window and then quoting that window's number for
the winner is the multiple-comparisons problem wearing a lab coat. With 8 candidates
and noise of 0.0106, something will look good.

So windows have roles, and the roles are not reused. (This table is the screening of the
base features; the roles for the final model are in §10 and §11.)

| window | role |
|---|---|
| 2025-26 GW23-30, GW31-38 | **discovery** — screened on repeatedly |
| 2025-26 GW15-22 | **hyperparameter tuning only** |
| 2024-25 GW31-38 | **confirmation** — has never selected anything |

A candidate that passes discovery is re-measured on a window that has selected nothing.
The availability family, the only one of eight that shipped, was positive on all three
independent windows (+0.0036, +0.0107, +0.0057).

---

## 6. Best-of-N tuning needs two separate corrections

A 500-trial Optuna search over the hyperparameters claimed **+0.0161**. It was worth
**nothing**, and the way it failed is worth more than the search.

| stage | value |
|---|---|
| best of 500 trials, single seed (the stage-1 leader) | 0.5919 |
| the same configuration at three seeds | 0.5775 |
| the leader's own seed luck (0.5919 − 0.5775) | +0.0144 |
| **median seed-selection bias over the top 12** | **+0.0090** |
| held-out windows: A / B / confirmation | +0.0058 / −0.0082 / −0.0022 |
| **honest mean across three held-out windows** | **−0.0015** |

Two distinct biases, and they need different instruments:

1. **Seed-luck (+0.0090 at the median of the top 12, +0.0144 for the leader alone).**
   Picking the maximum of 500 noisy draws selects for luck. Re-running the top 12
   configurations at three seeds removes it — and it *reordered* them: the stage-1
   leader finished **8th of 12**. Shipping the top trial naively would have cost 0.0062
   against the config that actually won (0.5837 against 0.5775), itself larger than the
   noise floor.
2. **Window-luck (the rest).** 500 trials selecting on one 8-gameweek block overfit that
   block. **No amount of re-seeding on the tuning window can detect this** — only
   scoring a *different* window does.

The released model therefore uses untuned hyperparameters, because they are better.

---

## 7. A real mechanism is not automatically a useful feature

The most useful negative result in this project. Home advantage genuinely **inverts** in
empty stadiums:

| crowd regime | away | home | home advantage |
|---|---|---|---|
| empty | 3.60 | 3.55 | **−0.05** |
| limited | 3.25 | 3.66 | +0.41 |
| full | 3.33 | 3.74 | +0.41 |

Real, cleanly identified, on 6,802 starter-rows, and the `limited` and `full` regimes
agreeing exactly is a good sign the windows are drawn correctly.

Adding it as a feature measured **−0.0018**. Rolling team form computed *during* the
empty-stadium period already encodes the weaker home effect; the model does not need to
be told. Football insight and feature value are different things, and only one of them
is measurable.

---

## 8. Suspect the instrument before the model

The harness that produced this project's early results had four defects: conditional
heads early-stopping on the wrong population, metrics aggregated at fixture rather than
player-gameweek grain, features not deadline-anchored, and position-gated feature
dictionaries silently ignored.

Fixing them was worth **+0.0144** — more than every feature added afterwards combined.
Several earlier conclusions reversed sign entirely, including one family reported at
−0.0084 that actually measures **+0.0171** and is now the strongest in the model.

Before trusting a measurement, check what is doing the measuring.

---

## 9. A gap is not a zero

The frame carries the repair of one defect and one policy.

**The defect.** When a source did not publish a value, the old frame wrote 0 and then
averaged it. Understat's outage in 2025-26 and 2026-27 turned roughly 2,600 played matches
into "0 xG, 0 shots, 0 key passes" inside every player's rolling window, so the Understat
signal read about a quarter low (ratio to FPL's own xG 0.77, against 1.12 in a complete
season). The same family of error: FPL's `starts` and FPL xG are 0.0 for everyone in
2022-23 GW1-15; DefCon windows were 0.0 before DefCon existed; `-1` meant both "no
snapshot" and a real value. The repairs are listed in [DATA.md](DATA.md).

**The policy.** Missing values reach the trees as missing: XGBoost and LightGBM both
learn a default direction for each split, so "no data" is a different input from
"zero". Every member of release 1.3.0 is trained and scored this way, and
`dastan.predictor.Dastan.missing_policy` is `"nan"`. In `dastan/model.py`,
`design_matrix` is the only function that turns a frame into an XGBoost matrix, and it
refuses any other policy name. Weights trained under one policy must be scored under the
same one; scoring NaN-trained weights on zero-filled input is silently wrong. (The
zero-fill option is kept for rebuilding release 1.1-style weights, which are not part of
this release.)

---

## 10. How the model was selected

Dastan averages four gradient-boosted models (README, "The model"). It was chosen in one
stretch of research, with the rules fixed first.

**Rules written before results.** The metrics, the splits, the number of experiments and
the acceptance thresholds were written down before any candidate was scored, one plan
per stage (the metric and split plan, the model search, the hyperparameter search, the
reduction study). A candidate was accepted or dropped by those rules, not by looking at
the numbers afterwards.

**Splits.**

| period | role |
|---|---|
| 2020-21 | training only: nothing comes before it |
| 2021-22 to 2024-25 | **development**: candidates were compared and chosen here |
| 2025-26, and 2026-27 GW1-11 | **confirmation**: held out until the design was frozen, then scored once |
| 2026-27 from GW13 | **sealed**: live predictions made before the deadline, not yet scored |

**Protocol.**

- *Season-ahead:* train on earlier seasons, early-stop on the previous season's GW31-38,
  predict the whole season with the model frozen. 200 gameweeks, 140,422 player-gameweeks
  over six seasons.
- *In-season:* refit after GW11, 15, and so on, and predict the weeks that follow, to test
  how often a model needs refitting. 135 gameweeks.
- *Reference runs:* a single-seed run of the XGBoost recipe is noisy (§1), so its numbers
  here are the mean of eight separately scored seeds.
- *Metrics:* an expected-points forecast is an expected value, so squared error is the
  matching score and absolute error rewards the median instead. The primary metrics were
  RMSE over all players, RMSE over players owned by at least 1% of managers, MAE,
  Spearman correlation among players with 60+ minutes, and NDCG@15, plus squad points
  (best 15 by prediction, one-week free-hit squads). Losses were averaged to gameweeks
  before any test, because errors inside a gameweek are dependent and testing on player
  rows overstates significance.
- *Intervals:* a four-gameweek moving-block bootstrap within each season (20,000 draws;
  5,000 for screening), cross-checked with a Diebold-Mariano test and corrected over the
  five primary metrics with Holm's method. On synthetic data with a known effect the
  method recovered it; with no effect the intervals covered zero in 92% of 60 runs, so
  they may be slightly narrow.
- *Seeds:* nothing was accepted on one seed (see "A single-seed gain" below).

This uses squared-error metrics, where the rest of this repository reports the decision
score of §2-§3. Accuracy numbers for release 1.3.0 are in [ACCURACY.md](ACCURACY.md);
what is reported here is how the design was chosen.

### What was found

**What mattered.** Two data changes, not the model type: ownership and price features on a
scale that does not drift with the number of managers ([FEATURES.md](FEATURES.md)), and
refitting every model on its early-stopping rows as well, so that the rows which chose the
tree counts are not then left out of training. Everything else tried moved the error by
less than 0.2% on seasons it was not chosen on. The design was frozen before the
confirmation periods were scored.

**Borrowed ideas.** Four open-source FPL models were read and run on the same rows. None
beat Dastan overall; at the top 15 picks they tied with it, and so did plain LightGBM.
One of them reached a lower MAE only by discounting availability twice: multiplying the
XGBoost recipe's forecasts by 0.7 scored a lower MAE than it did. Ideas taken from them:

| idea | test | result |
|---|---|---|
| eight seeds and a 50% Tweedie LightGBM share | 114 gameweeks | the one gain, better in 6 of 6 seasons on the full data. Three XGBoost plus three Tweedie models beat six XGBoost models by 0.0061, so it is not just averaging |
| a separate chance-of-playing model | 86,755 rows | log loss 0.2324 against 0.2452 for a chance derived from the 60-minute head alone. Later wired into STACKR and HURR |
| declared set-piece orders | 47 gameweeks, three seeds | NDCG@15 -0.0015. A one-seed +0.0065 had looked real |
| a structural goals forecast, blended | 47 gameweeks | no gain |
| a substitution-aware line-up | 114 gameweeks | +0.00 (interval -0.47 to +0.47). Its claimed +1.33 came from three gameweeks |
| points gated by minutes | 38 gameweeks | lowers MAE only by biasing predictions down |

**Other model families and settings, all rejected or tied.** Plain LightGBM tied the
XGBoost recipe (NDCG@15 0.4487 against 0.4488 on 47 gameweeks); ridge regression scored
0.4451 there. On the development seasons, CatBoost reached RMSE 2.0152, a neural net
1.9973 (six settings) and ridge regression 2.0005. Also tried and dropped: recency
weights, Tweedie powers 1.1 and 1.5, Poisson and squared-error losses, tree-size and
penalty settings, a capped target, teammate features, cross-season form averages,
feature pruning to 100 or 200 features (equal, not better), and fitted mix weights
(equal weights were as good, so the four members are averaged 0.25 each).

**Hyperparameter search.** 198 Optuna trials, tuned on 2022-23 and 2023-24 and validated
on 2021-22 and 2024-25. For the Tweedie members no setting beat the defaults. For the
hurdle member one setting passed on its own (-0.0029, interval -0.0049 to -0.0009) but
moved the whole model by -0.0002 (interval -0.0005 to 0.0000). The defaults were kept.
This is the second search in this repository that found nothing (§6).

**Automated code search.** An autoresearch loop (one editable training file, a fixed
harness, a fixed number of experiments) made 48 attempts: 5 kept, 38 discarded, 5 failed
to apply. On the two seasons the loop never used, the kept model changes moved RMSE by
-0.0015 (interval -0.0022 to -0.0007). The three-part hurdle among them did nothing on
unseen seasons (+0.0001). A position-level correction helped on unseen seasons (-0.0024,
and -0.0092 on 2025-26) but added only -0.0008 once models were refit in-season as they
would be live, and a player-level correction made the starters' ranking worse (by 0.0026
in-season). Nothing from this stage was adopted.

**Fewer features, fewer rows.** Between 120 and 240 of the 407 inputs gave about the same
average error, but the sign flips by season. The one set that was significantly better on
validation (196 features, -0.0033) was 0.0033 worse on 2025-26 inside the full model and
cost 1.2 squad points per gameweek (interval -2.4 to -0.2) over 200 gameweeks; it was not
adopted. Some inputs cannot be removed: availability (error +0.0155 without it), price
and ownership (+0.0073), minutes, `ep_next` (+0.0052 on validation), the structural
points, and the one- and ten-match windows. Using only the last two or three seasons was
clearly worse on the newest seasons (+0.006 to +0.011). Keeping 75% of the rows is free on
the newest seasons and keeping 50% costs 0.001 to 0.004; removing the rows of players
who never play costs 0.0053, while thinning them to a quarter is neutral on average. The
model is not starved of rows or overloaded with features. It is short of information.

**The DefCon model: dropped.** Starting defenders average 2.85-2.90 points in 2023-25 and
3.70-3.74 since 2025-26, because defensive contributions became a scoring category, and
most of the training data predates the rule. A separate model for that part helped on
2025-26 GW12-38 (RMSE -0.0034, interval -0.0068 to -0.0006), so it was frozen into the
design. It then hurt on 2026-27: without it the model is better by 0.0031 (interval
0.0020 to 0.0055). The rule written beforehand said only 2026-27 could confirm it, so it
was dropped. The 2026-27 numbers quoted for the design were scored with it, so they are
slightly optimistic.

### Mistakes made while choosing, and how they were corrected

| what | correction |
|---|---|
| The chance-of-playing model was said not to improve expected points | It had not been tested. Wired in properly, it helps (STACKR, HURR) |
| Refitting every eight gameweeks was said to clearly help | The test compared with never refitting. Against the real plan (GW11 and GW19) the gain is small: -0.0015 (interval -0.0026 to -0.0001) every eight gameweeks, -0.0022 every four |
| The manager count summed over players dipped in blank gameweeks | A running maximum, fixed before any ownership result was used |
| CatBoost's Tweedie output was exponentiated twice (RMSE above 72) | Fixed and rerun; the bad files were set aside |
| **A single-seed gain.** A set-piece gain of +0.0065 NDCG@15 looked real | Three seeds: none. Nothing is accepted on one seed |
| The DefCon model was accepted on development data | It failed confirmation and was removed |
| The three-part hurdle from the code search was expected to hold | It adds nothing on unseen seasons |
| Fewer features was reported as matching all 407 (60 to 120 features) | True on the tuning seasons; worse on 2021-22 (validation +0.0022 to +0.0040) |
| The 196-feature set was reported as a win after validation | The full model on 2025-26, and squad points, reversed it |

### Limits of this selection

- The frozen position priors in the base features use 2020-24, so 2021-22 to 2023-24
  levels are slightly optimistic for every model alike.
- Squad points are one-week free-hit squads, not a season with transfers.
- MAE is flattered a little by the model predicting slightly low (mean error -0.037),
  which is why the decision score, not MAE, is the headline.
- Starters (60+ minutes) are under-forecast by about one point in the XGBoost recipe,
  the Tweedie blend and the chosen model alike. Nothing tested fixed it.

## 11. What each block is

Each evaluation block carries one of three tags, written into the report
(`TAGS` in `dastan/evaluate.py`):

| block | tag | what it means |
|---|---|---|
| 2024-25 GW15-22, GW23-30, GW31-38 | development | 2024-25 is one of the four seasons (2021-22 to 2024-25) on which the design was chosen: candidates were compared on season-ahead forecasts of those seasons, and the hyperparameter search was validated on 2021-22 and 2024-25. Each block is still walk-forward (predicted by models trained only on earlier rows), so no block's own rows were learned from, but they are not a sealed test. They remain the headline because every baseline was scored on exactly these rows |
| 2025-26 GW23-30, GW31-38 | confirmation | held out until the design was frozen, then scored once; looked at again afterwards. The closest thing to held-out data, but not sealed either |
| 2026-27 GW8-11 | recheck | looked at many times while the model was chosen (it was one of the two confirmation periods, and it decided against a separate DefCon model), so it is not independent evidence |

The OpenFPL benchmark's test window, 2025-26 GW1-24, is the model's confirmation season.
**The sealed test is the live season from 2026-27 GW13.**
