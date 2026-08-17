# Architecture

A request arrives with a user context; four items come back. Between those two
points the service makes two decisions that are deliberately kept apart:

- **What is each item worth to this user?** — the scorer's job, and the only
  part a model touches.
- **What should the set as a whole look like?** — the constraint's job, decided
  over the ranking rather than by it.

Keeping them separate is what lets the composition rule change per request
without retraining anything, and lets the model be swapped without any rule
being rewritten.

## How a request flows

```mermaid
flowchart TB
    subgraph store["Store — LocalStore or S3Store, chosen by env var"]
        EVT[("tables/events.csv")]
        CAT[("tables/catalog.csv")]
        ART[("artifacts/*.model + *.schema")]
    end

    subgraph training["Training — slate-train, offline"]
        FRAME["build_training_frame<br/>one context per slate,<br/>as it stood when it was shown"]
        SPLIT["outer user split<br/>holdout stays untouched"]
        SELECT["select family + parameters<br/>GroupKFold on development users"]
        GATE["evaluate once on holdout users<br/>strict AUC publication floor"]
        REFIT["refit chosen configuration<br/>on all rows"]
    end

    FEAT["Featurizer.transform<br/>one definition of every feature,<br/>called by both paths"]

    subgraph serving["Serving — POST /slate"]
        REQ["Request<br/>preferred_category, tier, seen,<br/>clicked, location, constraint, seed"]
        BUILD["SlateBuilder.build"]
        MOD["ModelScorer<br/>reindexed onto the schema"]
        POP["PopularityScorer<br/>needs no model"]
        SCORE["Scorer.score → item_id, score"]
        FILT["Filters.apply<br/>hard: clicked + recent<br/>soft: location + described"]
        CONS["Constraint.fill<br/>open · quota · coverage<br/>softmax over score, never argmax"]
        SLATE["slate of 4"]
    end

    EVT --> FRAME --> FEAT --> SPLIT --> SELECT --> GATE --> REFIT --> ART
    CAT --> FRAME
    ART --> MOD
    FEAT --> MOD
    CAT --> BUILD
    REQ --> BUILD --> SCORE --> FILT --> CONS --> SLATE
    MOD -. when SLATE_MODEL is set .-> SCORE
    POP -. fallback .-> SCORE

    style FEAT stroke-width:3px
```

The one node both halves of the diagram point at is `Featurizer.transform`.
That is the point of the module. When training and serving each build their own
version of a feature, the two definitions drift, the model is scored on one
quantity and deployed against another, and nothing anywhere raises an error —
the model just performs worse in production than it did in the notebook.
`test_features_are_identical_in_training_and_serving` pins it.

## What each stage owns

| Stage | Lives in | Decides | When it cannot |
| --- | --- | --- | --- |
| `Request` | `recommender.py` | what the user asked for | unknown fields are rejected at the API boundary, not ignored |
| `Scorer.score` | `scoring.py` | a score per item, for the whole catalog | a missing or unreadable artifact falls back to popularity and says so loudly |
| `Filters.apply` | `recommender.py` | which items are eligible | clicked and recent exclusions never relax; location and descriptive-completeness preferences log and relax before they would leave fewer than four |
| `Constraint.fill` | `constraints.py` | which eligible items get the four places | quota/coverage log unattainable cells, then sample from the remaining eligible pool |
| `SlateBuilder._finalize` | `recommender.py` | that exactly four distinct eligible items come back | tops up only from filtered candidates; a request with fewer than four gets a 400 |

Scores go through a softmax, not an `argmax`. The top four items by score are
usually near-duplicates of each other — same category, same tier, same price
bracket — so sampling with softmax weights keeps the ranking's information
while leaving the composition rule something to work with.

## How training reaches serving

Training writes two files. The schema makes prediction shape-safe; it does not
make Python deserialization safe:

- `<stamp>-<model>.model` — the fitted pipeline, preprocessing included, so
  cross-validation fits imputation and scaling inside each fold instead of on
  the full dataset.
- `<stamp>-<model>.schema` — the exact feature columns it was fit on.

`ModelScorer.load` refuses a model whose schema carries no columns, and
reindexes every prediction-time frame onto them. A request that happens to
contain fewer categorical levels than training did then gets zero-filled
columns instead of a silently shifted feature matrix — the failure mode that
produces confident nonsense rather than an error. Both files are pickle/joblib
artifacts and must come from a trusted local store or write-restricted bucket.

Nothing about serving triggers training. `POST /train` is disabled in the
shipped WSGI/container and exists only when an embedding application configures
`TRAIN_RUNNER`; its job registry is in-process. Scheduled work should call the
CLI directly.

## What the constraints actually do

![Slate composition under each constraint: quota holds three of four places for the preferred category in every slate, coverage fills all four category-by-tier cells in every slate, and none of the three simply takes the top-ranked four items.](images/slate-composition.svg)

The three columns of every panel are the same 350 requests with the same seeds —
the only difference between them is the composition rule. `quota` holds three of
the four places for the preferred category every time; `coverage` fills all four
`(category-match × tier)` cells every time; `open` does neither and simply
follows the score. The right-hand panel is the reason the softmax matters: no
constraint, `open` included, spends its four places on the top four items.

## What the model's score is worth

![Two panels: predicted click probability separates clicked from unclicked items with substantial overlap, and a decile calibration curve comparing class-weighted and unweighted reference configurations.](images/model-calibration.svg)

Scores are out-of-fold, with folds split by user, so no user contributes to the
model that scores them. Two things are worth reading off the right-hand panel:

- The class-weighted reference sits **below** the diagonal: it predicts a higher click
  probability than it observes, in every decile. `class_weight="balanced"`
  reweights the classes to fit, which lifts the predicted level; the unweighted
  refit of the same pipeline lands near the diagonal. Their AUCs are close, so
  weighting changes probability level while leaving discrimination nearly
  unchanged in this run; equal AUC would not imply identical ordering.
- MRR and top-1 complement AUC by ranking inside each randomized logged
  exposure slate. They are scorer diagnostics, not evaluations of the
  downstream constraint policy; top-1 excludes slates with no click.

## Reproducing both figures

```bash
uv run python scripts/make_charts.py --refresh  # SVGs + embedded demo + manifest
uv run python scripts/make_charts.py --demo-data  # inspect JSON on stdout
uv run python scripts/make_charts.py --check-generated
```

Every input is generated in-process by `slate.synth` and every draw is seeded,
so the script needs no store, credentials, or network. The manifest binds the
committed files to their generator code and locked dependencies without relying
on byte-identical SVG rendering across operating systems.

`demo/index.html` renders one request under all three constraints, side by side,
from that JSON. It is a single file with no external requests — open it directly.
