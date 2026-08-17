# experiments

The project README asserts three things about how the model is trained. Each one
is the kind of claim that is easy to state and rarely checked, so this directory
turns each into a measurement: the same data and estimator, one declared
dimension changed, and both numbers printed side by side. When fold construction
is not itself the treatment, both arms reuse the same materialized folds.

The results are deliberately not forced into dramatic headlines. All three
reference-feature differences are modest on this generator. Adverse controls
then make two failure mechanisms visible: label-aware preprocessing leakage and
row-wise validation when the model can memorize users.

## Running

```bash
uv run python -m experiments.run_all        # all three, plus a combined summary
uv run python -m experiments.leakage        # or one at a time
uv run python -m experiments.grouping
uv run python -m experiments.label_scope
uv run python scripts/sync_experiment_docs.py --check  # verify regions + inputs
uv run python scripts/sync_experiment_docs.py --write  # canonical local refresh
```

Under a minute for the full suite on a laptop, the bulk of it in experiment 1,
which repeats a small cross-validation several hundred times. Each module also
exposes `run()`, which returns its numbers as a dict for anything that wants to
chart them:

```python
from experiments.label_scope import run

ndcg = run()["results"]["per-item label"]["ndcg"]
```

Every seed is fixed, so two runs in the same locked environment print identical
reported numbers. That is a requirement rather than a nicety: an experiment
whose output drifts between runs cannot attribute a difference to the thing it
changed. The transcript manifest binds the canonical regions below to their
source files and lockfile without assuming fitted floating-point output is
byte-identical across operating systems.

## The data

All three run on `slate.synth`, whose click model is written down in
`make_events`: an item is more likely to be clicked when it matches the user's
preferred category, when it is popular, when it is cheap, and when its tier
matches. Each user keeps one preferred category and one tier across every slate
they are shown — the property experiment 2 turns on.

The logged exposures are randomized within the service's hard clicked/recent
eligibility boundary; they do not pass through `SlateBuilder` or a composition
constraint. Each item click is an independent Bernoulli draw, so a logged slate
may contain more than one click. The ranking results below are offline scorer
diagnostics within those randomized exposures, not end-to-end policy estimates.

The shared dataset is 400 users x 4 slates x 4 items = 6,400 rows and 15
features, featurized by the same `Featurizer` the service uses at request time,
through the same `build_training_frame` the CLI trains on. Experiment 1 also
subsamples that matrix and builds a pure-noise control; experiment 2 generates
logs of its own for the history sweep. Each says so where it does.

Because the data is synthetic, the *sizes* below are properties of this
generator, not universal constants. What transfers is the shape of each effect
and the method for measuring it.

---

## 1. Preprocessing leakage — `leakage.py`

**Claim.** Imputation and scaling belong inside the estimator so cross-validation
fits them per fold; fitting transforms before the split contaminates evaluation.

**Result: true in principle, unmeasurable here.** On the full dataset the leak is
worth -0.000004 AUC. Pushed into every regime where it should bite — down to 40
rows, and with 40% of cells blanked so mean imputation has something to leak —
the difference stays a fraction of its own replicate-to-replicate spread and its
sign is not even stable.

That is a real finding, not a failed experiment: a mean and a standard deviation
are computed without looking at the label, so what leaks across the fold boundary
is very little information. The control at the end changes exactly one thing —
the pre-split step now looks at the label, selecting the 15 columns most
associated with it — and the same structural mistake turns 400 columns of pure
noise into a reported AUC of 0.78. The pipeline is not insurance against the
scaler. It is insurance against whatever transform gets added next to it.

<!-- BEGIN GENERATED: leakage -->

```text
EXPERIMENT 1 — preprocessing leakage
========================================================================================

Both arms use the same 6400 rows, the same 5 folds and the same logistic estimator. The
only difference is *when* the imputer and the scaler are fit: inside each fold
(correct), or once on the whole matrix before the folds are cut (leaky). 'Inflation' is
the AUC the leaky arm claims over the correct one — the amount by which a reported score
would overstate the model.

Full dataset
-------------------------------------------------------
arm                             rows  features  cv AUC
-------------------------------------------------------
correct (fit inside each fold)  6400  15        0.71619
leaky (fit on the full matrix)  6400  15        0.71618

inflation: -0.00000 AUC

The observed difference is -0.00000 AUC — far below anything that would change a
decision here. This is not a broken experiment. A mean and a standard deviation are
label-blind statistics, and across thousands of rows a fold's column moments and the
whole matrix's agree closely. Crossing the fold boundary is still a leak; this run
measures its size rather than presuming that it must inflate.

So push it into the regime where it should bite — fewer rows, and heavy missingness so
mean imputation has something to leak. Each row below draws random subsamples of that
size, runs both arms on each, and averages the paired difference. 'sd' is the spread of
that difference across subsamples; 'share up' is the fraction of subsamples where the
leaky arm came out ahead, which a systematic inflation would push toward 1.00.

Subsampled, with and without injected missingness
-------------------------------------------------------------------------
rows  missing  reps  correct AUC  leaky AUC  inflation  sd       share up
-------------------------------------------------------------------------
1000  0.00     12    0.71110      0.71111    +0.00001   0.00005  0.58
300   0.00     24    0.67718      0.67705    -0.00014   0.00027  0.17
100   0.00     40    0.64027      0.64025    -0.00002   0.00202  0.23
40    0.00     60    0.54042      0.54217    +0.00175   0.01129  0.27
100   0.40     40    0.57487      0.57577    +0.00090   0.00942  0.60
40    0.40     60    0.54109      0.54178    +0.00069   0.02537  0.42

Across this descriptive stress sweep, signs vary and every mean paired difference is
small relative to its replicate-to-replicate spread; the largest absolute mean is
0.00175 AUC at 40 rows with 0% missingness. These overlapping random subsamples are a
sensitivity analysis, not a formal significance test.

The narrow reading is that leaking a scaler and mean-imputer — transforms that never
look at the label — has no decision-relevant effect in the regimes tried here. That is
not a general licence, which is exactly what the label-aware control below demonstrates.

Which raises the obvious question — why insist on the pipeline at all? Because the
arithmetic that makes scaler leakage harmless is a property of the *statistic*, not of
the practice. Below, the only change is what the pre-split step computes: the 15 columns
most associated with the label, chosen over the whole dataset, on a matrix of pure noise
where the honest answer is 0.5.

Control — 400 pure-noise columns, 200 rows, 15 replicates
---------------------------------------------------------------
arm                                leaked statistic      cv AUC
---------------------------------------------------------------
correct (select inside each fold)  column F-scores vs y  0.5059
leaky (select on the full matrix)  column F-scores vs y  0.7810

inflation: +0.2750 AUC

Same mistake, same shape, +0.28 AUC — a model with no information in it reported as
strong. Fitting preprocessing inside the fold is cheap insurance whose payout depends
entirely on which transform someone adds next; the pipeline is what makes the answer
'no' by construction rather than by luck.
```

<!-- END GENERATED: leakage -->

---

## 2. Row-wise vs grouped splits — `grouping.py`

**Claim.** A row-wise split puts the same user on both sides of the fold and
measures memorisation rather than generalisation.

**Result: true, but only for a model that learns users.** On the features this
service uses, the gap is -0.0007 AUC, well inside the spread between folds. The
reason is that `Featurizer` hands the model `category_match` and `tier_match` —
the user's preference is an *input*, already computed against the request, so
there is nothing left to memorise from their other rows.

Swap in a feature set that has to learn each person (item attributes plus one
indicator per user-category pair) and the mechanism appears. The gap grows with
how much of each user sits in the training fold: -0.01 at 4 slates per user,
where the memorised coefficients are still noise, +0.03 at 12, +0.04 at 30. The
control column settles it — delete the per-user indicators entirely and the
grouped score barely moves (0.6239 against 0.6239), because for a user the model
has never seen, all of that personalisation is worth nothing.

The row-wise number is not even a clean returning-user estimate: it can put
sibling items from one slate on opposite sides. That estimand needs whole later
slates, preferably held out by time.

<!-- BEGIN GENERATED: grouping -->

```text
EXPERIMENT 2 — splitting by row vs by user
========================================================================================

One dataset of 6400 rows from 400 users, one estimator, two ways of cutting 5 folds.
KFold shuffles rows, so a user's slates are scattered across training and validation.
GroupKFold keys on user_id, so every row of a user lands on the same side and each fold
is scored on people the model has never seen. 'Gap' is what the row-wise number claims
over the grouped one.

Relational features — the model the service ships
-------------------------------------------------------
split                     rows  users  cv AUC   fold sd
-------------------------------------------------------
KFold (by row, shuffled)  6400  400    0.71601  0.02224
GroupKFold (by user_id)   6400  400    0.71671  0.01075

gap: -0.00070 AUC

The observed gap is -0.00070 AUC, small relative to the 0.01075 spread across
GroupKFold's folds. The reason is in the feature list rather than in the splitter. Every
user in this generator has one preferred category and one tier for life — but the
featurizer hands the model 'category_match' and 'tier_match', already computed against
the request being served. The user's preference is an input, not something to be
inferred from their history, so a training fold holding their other rows tells the model
nothing it was not going to be told anyway. Splitting by user is still the correct
default: it costs nothing here and it is the only thing standing between you and the
table below.

Now the same comparison on features that have to *learn* each person: item attributes
plus one indicator per (user, category) pair, no relational shortcut. 100 users per log,
with the amount of history per user swept — because what a row-wise split leaks is
precisely the part of a user's behaviour that sits in the training fold. The last column
is the same grouped evaluation with the per-user indicators removed altogether, i.e.
what the personalisation is worth on a stranger.

Personalised features — 100 users, history per user swept
----------------------------------------------------------------------------
slates/user  rows   columns  KFold AUC  GroupKFold AUC  gap      no-user AUC
----------------------------------------------------------------------------
4            1600   401      0.6039     0.6139          -0.0101  0.6126
12           4800   403      0.6338     0.6059          +0.0279  0.6054
30           12000  403      0.6687     0.6239          +0.0448  0.6239

The gap tracks how much of each user is in the training fold. At 4 slates per user it is
-0.0101 — negative, because roughly three training rows per (user, category) cell
produce coefficients that are mostly noise, and the row-wise split is the only one that
applies that noise to the same user's held-out rows. By 30 slates the memorised
preference is real and the gap is +0.0448 AUC.

The last column is the tell. Dropping the per-user indicators entirely and re-running
the grouped evaluation lands within a whisker of the grouped number with them — 0.6239
against 0.6239. For a user the model has never seen, all that personalisation is worth
nothing, because their columns are zero. The row-wise split reports 0.6687 for the same
model.

The row-wise number is an invalid shortcut, not a returning-user estimand: it can put
sibling items from the *same slate* on opposite sides of a fold. To evaluate returning
users honestly, hold out whole later slates (preferably by time) while keeping earlier
slates for those users in training. Grouped CV answers a different, harder question — a
user the model has never seen — and this experiment isolates how the row shortcut can be
misquoted as that form of generalisation.
```

<!-- END GENERATED: grouping -->

---

## 3. Per-item vs per-slate label — `label_scope.py`

**Claim.** The per-item target ("was this item clicked") matches what the service
ranks. The per-slate target ("did this slate draw any click") marks all four
items of a clicked slate positive, so the target is constant within a slate and
within-slate variation carries no signal.

**Result: a modest descriptive difference.** Relabelling inflates the positive
rate from 0.32 to 0.78 (x2.45). Across 20 seeded, overlapping held-out-user
splits, the mean per-item-minus-per-slate top-1 gap is **0.0085** (SD 0.0142;
per-item ranks higher in 14 of 20), judged against per-item truth in both cases.

Raw differences understate it, because none of these metrics starts at zero: a
random ranking of four items already puts a clicked item first about 40% of the
time. Measured against that floor, the per-slate model keeps **97.0%** of this
per-item model's gain on average. That is a model- and generator-specific scale,
not a universal share of achievable performance.

The single split shown below is an illustration: its 0.0032 top-1 gap is smaller
than the descriptive mean. Quoting any one split as the headline would be the
mistake this directory exists to warn about, which is why the overlapping-split
summary is reported with its spread and no independence claim.

Two reference rows are included so the numbers have a scale: a seeded random
score, and the raw popularity column the service falls back to when no model is
loaded. Both models beat popularity; only one of them is answering the question
the service asks.

<!-- BEGIN GENERATED: label_scope -->

```text
EXPERIMENT 3 — per-item label vs per-slate label
========================================================================================

4800 training rows from users disjoint from the 1600 held-out rows. Relabelling changes
nothing about the features and everything about what counts as a positive: an item is
positive if it was clicked (per-item), or if anything in its slate was (per-slate). With
slates of four, that turns every clicked slate's one or more item positives into four
positives.

What the relabelling does to the target
-----------------------------------------------------------
target                       positives  rows  positive rate
-----------------------------------------------------------
per-item ('clicked')         2029       6400  0.3170
per-slate (label_per_slate)  4968       6400  0.7762

positive-rate inflation: x2.45

Now train on each target and score both models on the same held-out rows, against the
per-item truth in both cases. MRR, top-1 and nDCG rank inside each slate and ask where a
clicked item landed; AUC pools every held-out row. Two reference rows are included so
the metrics have a floor and a cheap baseline to sit against: a seeded random score, and
the raw popularity column the service falls back to when no model is loaded.

Held-out: 400 slates, 310 with a click
------------------------------------------------------------------
scored by        mrr     top_1   ndcg    auc     top-1 over random
------------------------------------------------------------------
per-item label   0.8075  0.6645  0.8488  0.7249  +0.2484
per-slate label  0.8059  0.6613  0.8473  0.6981  +0.2452
popularity only  0.7320  0.5516  0.7893  0.6033  +0.1355
random (seeded)  0.6457  0.4161  0.7315  0.5116  +0.0000

The table above is one held-out user set. A single split gives a number with no error
bar, and this effect varies enough between splits that one draw can be twice the typical
size — so the run below repeats the whole procedure over 20 random held-out user sets.
Each is disjoint from its own training fold, but they resample one pool of users and so
overlap each other: the spread below is variation across resamples, not a standard error
over independent replicates. This is the headline; the single split is only an
illustration.

Across 20 random held-out user sets
------------------------------------------------------------------------
quantity                               mean     sd      min      max
------------------------------------------------------------------------
top-1 gap (per-item minus per-slate)   +0.0085  0.0142  -0.0193  +0.0321
share of per-item model gain retained  97.0%    5.5%    88.3%    108.8%

Per-item ranks better on 14 of 20 seeded, overlapping held-out-user splits. The
descriptive mean cost of relabelling is 0.0085 of top-1 — the per-slate model keeps
about 97% of this per-item model's gain over a random ranking. Top-1 is conditional on
the held-out slate containing at least one click. The resamples share one fixed
synthetic dataset, so the spread is sensitivity across splits, not independent
replication or a confidence interval.

Why it is not worse: the per-slate target is not noise. A slate draws a click because it
contained something the user liked, so 'this item matches the request' still moves the
label — through the slate it sits in. What the relabelling removes is the within-slate
contrast, which is the only thing the service is ever asked for: a slate's four items
now share one label, so every difference between them is trained toward the same number.
The model that should say 'this one out of these four' can only say 'this looks like a
set that gets clicked'. Its exact random floor here is 0.4185, computed rather than
sampled.
```

<!-- END GENERATED: label_scope -->

---

## Combined summary

`run_all.py` runs all three and reduces each to the number its claim rests on.

<!-- BEGIN GENERATED: summary -->

```text
SUMMARY — three claims, measured
========================================================================================

Each row is one claim the README makes, reduced to the number it rests on. 'Honest' is
the disciplined choice, 'naive' the shortcut, and the difference is what the shortcut
would have added to a reported score (naive minus honest — negative means the shortcut
scores worse, not that it is safe).

Headline numbers
----------------------------------------------------
experiment   metric       honest  naive   difference
----------------------------------------------------
leakage      cv AUC       0.7162  0.7162  -0.00000
grouping     cv AUC       0.6239  0.6687  +0.04479
label_scope  slate top-1  0.6698  0.6613  -0.00847

  leakage      preprocessing fit outside CV contaminates evaluation
               -> real but negligible here; catastrophic for a label-aware step
  grouping     row-wise folds measure memorisation, not generalisation
               -> nil on relational features; +0.0448 once the model learns users
  label_scope  a per-slate target changes the within-slate ranking estimand
               -> top-1 gap +0.0085 +/- 0.0142 over 20 splits; positives x2.45

Read together: none of the three headline differences is large for this reference
feature set and generator. Relabelling per slate changes the question and gives away a
modest amount of this per-item model's top-1 gain over random in the seeded splits. The
adverse controls show where shortcuts become expensive: row-wise splitting when the
model learns individual users, and preprocessing leakage when the leaked statistic looks
at the label.
```

<!-- END GENERATED: summary -->

## Caveats

- Synthetic data. The generator has no unobserved per-user heterogeneity beyond
  a fixed preferred category and tier, which is why experiment 2 needs a
  personalised feature set to show its mechanism. On a real log, where users
  differ in ways no feature captures, the row-wise gap would open on the shipped
  features too.
- One estimator throughout (the default logistic reference configuration,
  cloned from `slate.training.MODELS`; `slate-train` separately tunes it). A gradient
  boosting model memorises users more readily and would widen experiment 2's gap;
  it would not change experiment 1's, which is arithmetic rather than capacity.
- Experiment 1's sweep averages paired differences over subsamples rather than
  reporting a single small-sample comparison, because at 40 rows the run-to-run
  spread is 100x the effect being measured. The `sd` and `share up` columns are
  there so the reader can see that for themselves.
- Experiment 1 intentionally uses item-row folds and row subsamples to isolate
  preprocessing arithmetic; it is not a user-generalization estimate.
- Experiments 2 and 3 use held-out-user folds or splits for their grouped arms.
  The row-wise arm in experiment 2 is deliberately invalid and may split one
  logged slate across folds; it is an adverse shortcut, not a returning-user
  evaluation.
