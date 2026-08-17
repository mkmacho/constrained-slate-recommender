# Changelog

All notable changes to this project are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- `slate.metrics`: slate-level ranking metrics (MRR, top-1, nDCG) alongside the
  pointwise view (AUC, average precision), providing within-exposure scorer
  diagnostics alongside per-item classification.
- Property-based tests (`tests/test_properties.py`, Hypothesis) for the sampler
  and the constraints: the draw is distinct, drawn from the pool it was given,
  never short of the places it could fill, reproducible from a seed, and
  unchanged by a constant shift applied to every score.
- Pre-commit configuration: ruff lint and format check, plus a file-size guard
  so generated tables and model artifacts cannot be committed by accident.
- This changelog.

### Changed

- Training now reserves an untouched user-group holdout before model-family and
  hyperparameter selection, gates publication on that holdout, then refits only
  the selected configuration on all rows. Grouped CV reduces its fold count for
  small samples and never silently falls back to row-wise folds.
- Synthetic exposures share one pre-request history, avoid clicked and recently
  seen items, and remain randomized rather than pretending to be production
  constraint logs. Per-item and per-slate target semantics are recorded in each
  model schema.
- Container dependencies install from `uv.lock`, include the S3 extra and MIT
  license, and run as an unprivileged user. CI checks the lock, formatting,
  coverage floor, container application factory, and source-bound manifests for
  generated visual artifacts and experiment transcripts.

### Fixed

- Passed request context explicitly into quota and coverage constraints; public
  charts and the service now execute the same builder path.
- Preserved hard clicked/recent exclusions during final top-up, while logging
  relaxation of unattainable composition cells.
- Validated API bodies and scorer output contracts, preserved client/server
  error taxonomy, emitted standards-compliant JSON for missing numeric values,
  and prevented background-job failures from exposing internal exception text.
- Matched training features to serving by featurizing against the full catalog,
  enforced request-level event invariants, and rejected unknown or duplicate IDs.
- Staged model/schema publication as a pair with rollback, published only the
  winning model, and prevented rejected or non-finite evaluations from leaving
  artifacts.
- Installed and tested the S3 path in the container; failed downloads no longer
  leave partial files that can be mistaken for cache hits.

## [0.1.0] - 2026-08-16

Initial release.

### Added

- Slate service (`POST /slate`): scores the catalog, applies ordered filters,
  and lets a constraint fill the four places. `GET /constraints` lists the
  available rules; `GET /healthz` is the liveness probe.
- Constraints — `open` (score only), `quota` (reserve places for a preferred
  category), `coverage` (spread the slate across category/tier cells) — filling
  from a numerically stable softmax sample that shifts by the maximum score and
  gives non-finite scores no preference weight instead of propagating NaN,
  using a negligible floor only when it must fill otherwise weightless places.
- Scorers: a popularity baseline and a trained `ModelScorer`. A missing or
  unreadable model artifact falls back to popularity and logs it, rather than
  taking the endpoint down.
- One `Featurizer` shared by training and serving, with the feature schema
  written next to each model artifact and reapplied at prediction time.
- Training via `slate-train` (or a host-configured `POST /train`, polled at `/train/<job_id>`):
  preprocessing inside the pipeline, cross-validation folds grouped by user,
  and a choice of per-item or per-slate labels.
- `Store` protocol with local-directory and S3 implementations, selected by
  environment variable.
- Synthetic catalog and event generation, with the click model written down in
  `slate.synth.make_events` so tests can assert that training detects its signal.
- Job registry that refuses a second run for a key already in flight.
- Test suite that runs fully offline: no credentials, no network, no committed
  data.
- Container image and CI running lint and tests on Python 3.11 and 3.12.
