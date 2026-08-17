# Slate: constrained recommendation under composition rules

[![CI](https://github.com/mkmacho/constrained-slate-recommender/actions/workflows/ci.yml/badge.svg)](https://github.com/mkmacho/constrained-slate-recommender/actions/workflows/ci.yml)
![coverage](https://img.shields.io/badge/coverage-%E2%89%A585%25-brightgreen)
![python](https://img.shields.io/badge/python-3.11%20%7C%203.12%20%7C%203.13-blue)
[![licence: MIT](https://img.shields.io/badge/licence-MIT-green)](LICENSE)

Every catalog and interaction in this repository is generated in-process by
`slate.synth` — there is no real data of any kind here, and none is needed to
run anything. The logs use randomized eligible exposures so scorer diagnostics
are not confounded with a constraint policy.

> [!NOTE]
> This is an independent, from-scratch reference implementation. It is not a
> copy of a production system and contains no employer or client code, data,
> configuration, credentials, or confidential details.

A recommendation service that assembles a **slate** — a small set of items shown
together — from a larger catalog, under composition rules.

Picking the top *N* items by score is rarely what you want on a slate. The top
four are often near-duplicates: same category, same tier, same price bracket.
`slate` separates the two concerns. A **scorer** ranks items; a **constraint**
decides what the set as a whole should look like, and samples from the ranking
to satisfy it.

```bash
POST /slate  {"preferred_category": 2, "tier": 1, "constraint": "coverage"}

{ "constraint": "coverage",
  "slate": [ {"item_id": 14, "title": "Item 14", "category": 2, "tier": 1, ...},
             ... 3 more ] }
```

## Why it is built this way

The design decisions here are all reactions to failure modes that are quiet —
the kind that produce a plausible answer rather than an error, and so survive in
production for years.

**Storage is an interface, not a client.** `LocalStore` and `S3Store` implement
the same protocol, chosen by environment variable. The suite exercises local
storage and a fully mocked S3 boundary with no credentials or network. A
service whose tests require live infrastructure has tests that do not run.

**Training and serving share one feature module.** `Featurizer.transform` is
called by both paths. When each path builds its own copy of a feature, the
definitions drift, and the model ends up scored on one quantity and deployed
against another — with no error anywhere. A regression compares the two paths
even when the last clicked item is absent from the current exposure slate.

**Preprocessing lives inside the model.** Imputation and scaling are pipeline
steps, so cross-validation fits them per fold. The usual claim is that fitting a
scaler on the full dataset inflates every score — and
[the experiment](experiments/) shows that for *label-blind* transforms like a
scaler or a mean-imputer, on this data, it does not: the measured difference is
−0.000004 AUC. The discipline still matters, because the same structural mistake
with a step that *looks at the label* is worth +0.275 AUC of pure illusion, and
the two are indistinguishable by inspection of the pipeline. Reporting the
result that came out rather than the one expected is the point.

**Evaluation splits by user, not by row.** Interaction logs carry many rows per
person. A row-wise split can even put sibling items from one request on both
sides. Training first reserves an untouched set of users; model-family and
hyperparameter selection use grouped folds on the remaining users, and the
publication gate sees the holdout once. The experiment shows why this matters:
the gap is nil for relational request features, but grows when a model can
memorize user-specific coefficients.

**The feature schema ships with the model.** Each `.model` has a `.schema`
recording the exact training columns. At prediction time the frame is reindexed
onto it, so a request containing fewer categorical levels than training gets
zero-filled columns instead of a silently shifted matrix — otherwise the model
returns confident nonsense rather than failing.

**The label matches what the service ranks.** The default target is per-item
("was this item clicked"). A per-slate target ("did this slate draw any click")
is available for comparison, but it marks all four items of a clicked slate
positive, inflating the positive rate and flattening the within-slate contrast.
The comparison scores both targets against the same per-item truth over seeded,
overlapping held-out-user splits; its spread is descriptive, not a confidence
interval. The observed mean top-1 difference is 0.0085 (split-to-split SD 0.0142;
per-item ranks higher in 14 of 20 splits). Top-1 is conditional on a logged
slate containing at least one click.

**Sampling is numerically stable.** Softmax subtracts the max before
exponentiating. Non-finite scores receive no preference weight; a negligible
floor is used only when a without-replacement draw needs more items than have
positive weight, and an all-non-finite pool is sampled uniformly.

**Errors keep their own status codes.** Bad input is 400, a conflicting job is
409, a missing route is 404, and only genuine faults are 500 — each as the same
JSON envelope. Collapsing everything onto one code leaves a client unable to
tell "you sent something wrong" from "we broke".

## Evidence, not assertions

The three methodology claims above are measured rather than asserted; the rest
are pinned by tests. `experiments/` reproduces each comparison. The leakage
stress test deliberately uses row-level folds to isolate preprocessing
arithmetic; the generalization and label comparisons hold out whole users.

```bash
uv run python -m experiments.run_all      # ~60s, deterministic
```

See [experiments/README.md](experiments/README.md) for what each shows and the
numbers it produces.

| | |
| --- | --- |
| [`experiments/`](experiments/) | Reproducible comparisons for the three methodology claims |
| [`docs/failure-modes.md`](docs/failure-modes.md) | Ten ways an ML service silently returns a plausible wrong answer, each with a test that catches it |
| [`docs/architecture.md`](docs/architecture.md) | How a request flows, and how training relates to serving |
| [`demo/index.html`](demo/index.html) | Self-contained page showing the same request under each constraint |

![Slate composition by constraint](docs/images/slate-composition.svg)

The three constraints applied to the same request: `open` samples purely by
score, `quota` reserves places for the preferred category, `coverage` spreads
the slate across category-match × tier cells.

## Quick start

```bash
uv sync
uv run pytest                 # offline: synthetic data, no credentials

# generate a store, train, and serve
uv run python -c "
from slate.synth import make_catalog, make_events, write_store
c = make_catalog(); write_store('.store', c, make_events(c))"

MODEL_NAME=$(
  uv run slate-train --store .store --models logistic |
  uv run python -c 'import json,pathlib,sys; print(pathlib.Path(json.load(sys.stdin)["model_path"]).stem)'
)
SLATE_STORE_DIR=.store SLATE_MODEL="$MODEL_NAME" \
  uv run flask --app 'slate.api:create_app()' run
```

```bash
curl -s localhost:5000/slate -H 'content-type: application/json' \
  -d '{"preferred_category": 2, "tier": 1, "constraint": "quota"}'
```

The container installs the committed lock file, including the optional S3
backend as well as the local one:

```bash
docker build -t slate-recommender .
docker run --rm -p 8080:8080 \
  -e SLATE_STORE_DIR=/data -v "$PWD/.store:/data:ro" \
  slate-recommender
```

## Constraints

| Name | Rule |
| --- | --- |
| `open` | No composition rule; sample purely by score. |
| `quota` | Reserve *k* of the places for the preferred category, fill the rest from outside it. |
| `coverage` | Spread the slate across (category-match × tier) cells before doubling up. |

Quota and coverage log and relax unattainable composition cells into the
remaining eligible pool. Clicked items and the eight most recently seen items
are hard exclusions: if fewer than four eligible items remain, the request gets
a 400 rather than silently reintroducing them.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `SLATE_STORE_DIR` | – | Local store directory. Wins over S3 when both are set. |
| `SLATE_S3_BUCKET` | – | Object-storage bucket (needs the `s3` extra). |
| `SLATE_S3_PREFIX` | `""` | Key prefix within the bucket. |
| `SLATE_CACHE_DIR` | `/tmp/slate-cache` | Local cache for S3 downloads. |
| `SLATE_CATALOG` | `catalog` | Catalog table name. |
| `SLATE_MODEL` | – | Artifact basename to score with; unset scores by popularity. |
| `SLATE_LOG_LEVEL` | `INFO` | Logging level. |
| `SLATE_LOG_FILE` | – | Also log to this file. |

## Training

```bash
uv run slate-train --store .store --models logistic forest \
  --label-scope item --min-auc 0.5
```

Training selects a model on development users with grouped inner CV, evaluates
it once on untouched holdout users, and only then refits the chosen configuration
on all rows. Publication requires held-out AUC to strictly clear a configurable
floor; that floor is a deployment heuristic, not a statistical test against
chance. Pointwise AUC is the selection proxy; the separate `experiments/`
reports add within-exposure ranking diagnostics.

`POST /train` exists only when an embedding application explicitly configures a
`TRAIN_RUNNER`; the shipped WSGI/container leaves it disabled. Its job registry
is in-process, so scheduled work should call `slate-train` directly.

## Scope

This repository demonstrates recommendation, evaluation and serving boundaries;
it is not a turnkey production deployment. Authentication, authorization, rate
limiting, persistent or distributed jobs, monitoring, and online evaluation are
deliberately outside its scope. Synthetic randomized exposures test that the
scorer detects planted signal, while separate builder sweeps test composition;
neither is an end-to-end estimate of online lift. Model and schema files are
pickle/joblib artifacts and therefore trusted inputs: the local store or S3
bucket and its write permissions are part of the security boundary.

## Layout

```
slate/
  storage.py     Store protocol, LocalStore, S3Store
  catalog…       (catalog is a plain DataFrame; no wrapper needed)
  features.py    Featurizer — shared by training and serving
  scoring.py     PopularityScorer, ModelScorer
  constraints.py Softmax sampling; open / quota / coverage
  recommender.py Filters and SlateBuilder
  training.py    Nested user split, publication gate, artifact + schema writing
  jobs.py        In-process background jobs
  api.py         Flask app and error envelope
  cli.py         slate-train entrypoint
  synth.py       Synthetic catalog and interaction generator
tests/           Offline suite
```

## Licence

MIT — see [LICENSE](LICENSE).
