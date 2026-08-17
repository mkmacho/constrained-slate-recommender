# Failure modes

The bugs that hurt a service in production are rarely the ones that crash it. A
crash is a gift: it has a traceback, a timestamp, and an alert attached. The
expensive bugs are the quiet ones — a feature that means one thing in training
and another at serving, a filter that decides by spelling, a search grid that
searches a single value. Nothing raises. The dashboard stays green. The output
is the right shape, the right type, and the right order of magnitude, so it
passes review, passes monitoring, and is wrong.

None of these are caught by a type checker, and only some are caught by a
linter. What catches them is a test that pins the intended behaviour, written
by someone who has seen the failure before. This is that list. Every entry has
a runnable test in [`tests/test_failure_modes.py`](../tests/test_failure_modes.py):
it reproduces the broken behaviour and asserts the correct one, so the file is
both the documentation and the regression suite.

```
uv run pytest tests/test_failure_modes.py -q
```

| # | Failure | Symptom |
|---|---------|---------|
| [1](#1-one-feature-name-two-definitions) | One feature name, two definitions | Offline metrics are good; live quality is worse, and nothing explains it |
| [2](#2-a-duplicate-key-in-a-dict-literal) | Duplicate key in a dict literal | A hyperparameter search reports a best value it never searched |
| [3](#3-late-binding-closures-in-a-comprehension) | Late-binding closures | Every error returns the same status code |
| [4](#4-validating-an-error-envelope-against-the-success-schema) | Error envelope validated against the success schema | Every 400 arrives at the client as a 500 |
| [5](#5-a-substring-test-standing-in-for-a-membership-test) | Substring test instead of membership | A named filter keeps and drops items by spelling |
| [6](#6-dropnathreshn-counting-identifier-columns) | `dropna(thresh=N)` over all columns | A "has enough information" filter passes rows with no information |
| [7](#7-groupbymeancol) | `groupby(...).mean("col")` | Every numeric column is averaged, including identifiers |
| [8](#8--binds-tighter-than-a-comparison) | `&` binds tighter than a comparison | One condition in a chain is silently never applied |
| [9](#9-unshifted-softmax-overflowing-to-nan) | Unshifted softmax | Sampling weights become NaN when the score scale changes |
| [10](#10-a-bare-assert-used-for-production-validation) | `assert` as production validation | Validation disappears under `python -O` |

---

## 1. One feature name, two definitions

**Symptom.** Cross-validated metrics look fine, production quality is worse, and
no single request looks wrong enough to debug.

A feature is defined once in the training script and again in the serving path.
Both are called `same_category_as_last_click`. One means the last item the user
*clicked*; the other means the last item the user was *shown*. The model was fit
against one quantity and is deployed against another.

```python
# training
last = context.clicked[-1] if context.clicked else None

# serving, written months later by someone reading the feature's name
last = request.seen[-1] if request.seen else None
```

The fix is structural rather than textual: one implementation, imported by both
callers. That is what [`slate/features.py`](../slate/features.py) is for — the
training loop in `slate/cli.py` and `ModelScorer` in `slate/scoring.py` both
call the same `Featurizer.transform`, and neither is allowed a local variant.

```python
featurizer = Featurizer()
training_matrix = featurizer.transform(shown, training_context)
serving_matrix = featurizer.transform(catalog, request)
```

**Why it is silent.** Both versions produce a float column of the right length
with the right name, in range and with a plausible distribution. Schema checks
pass. The only visible trace is an offline/online gap, which is usually blamed
on distribution shift.

**How to catch it.** Feed the training context object and the serving request
object through the same transform and assert the frames are equal, column order
and dtypes included. The review question: *can I point at the single function
that defines this feature?* If the answer names two files, the drift has already
happened, it just has not been measured yet.

**Test.** `test_training_and_serving_share_one_feature_definition` (the guard)
and `test_a_second_definition_of_a_feature_reorders_the_slate` (the damage: the
same model, the same request, a different top item).

---

## 2. A duplicate key in a dict literal

**Symptom.** A hyperparameter search reports a best value for a parameter it
only ever tried once.

```python
GRID = {
    "classifier__C": [0.01, 0.1, 1.0, 10.0],
    "classifier__max_iter": [2000],
    "classifier__C": [1.0],  # a rebase artifact, or a careless paste
}
```

The dict is built left to right, so the last assignment wins and the intended
four-value sweep is gone. `GRID` has two entries, not three, and the search runs
one fit where it should have run four.

```python
GRID = {
    "classifier__C": [0.01, 0.1, 1.0, 10.0],
    "classifier__max_iter": [2000],
}
```

**Why it is silent.** It is legal Python with well-defined semantics. The search
still runs, still cross-validates, still reports a best score and a best
parameter set — a result that is entirely believable because `C=1.0` really was
the best of the values tried.

**How to catch it.** Ruff/pyflakes **F601** (`multi-value-repeated-key-literal`)
flags it in CI, which is the cheapest possible defence and the reason the rule
belongs in the enabled set. For grids assembled at runtime from several
fragments — where a literal check cannot see the duplication — assert on the
size of the search space before fitting: `len(list(ParameterGrid(grid)))` is a
number a reviewer can sanity-check.

**Test.** `test_duplicate_key_discards_the_earlier_value` pins the language
behaviour; `test_the_package_has_no_duplicate_dict_keys` walks the AST of every
module in `slate/` so the repository cannot acquire one, and
`test_the_ast_scan_finds_a_duplicate_key` checks that the scan itself works —
a detector nobody has tested against a positive case is not a defence.

---

## 3. Late-binding closures in a comprehension

**Symptom.** A set of generated handlers all behave like the last one. Every
error comes back with the same status code.

```python
handlers = [lambda: status for status in (400, 404, 409)]
[h() for h in handlers]  # [409, 409, 409]
```

Each lambda closes over the *variable*, not over the value it had when the
lambda was created. By the time any of them runs, the comprehension has
finished and the variable holds its final value.

```python
handlers = [lambda status=status: status for status in (400, 404, 409)]
# or bind the value explicitly
handlers = [functools.partial(make_handler, status) for status in (400, 404, 409)]
```

The default-argument form is the idiomatic fix: defaults are evaluated at
definition time, so each lambda gets its own value.

**Why it is silent.** Building the handlers works. Calling one works. The
returned code is a real code from the intended set, so a test that checks "the
response has a status code" passes, and so does a test that happens to exercise
only the last case.

**How to catch it.** Ruff/flake8-bugbear **B023**
(`function-uses-loop-variable`) flags exactly this. Beyond the linter: test the
generated collection as a collection — assert the full mapping of input to
output, not one member of it. Any test written as "each of these produces its
own value" fails immediately.

**Test.** `test_closures_in_a_comprehension_all_capture_the_last_value`.

---

## 4. Validating an error envelope against the success schema

**Symptom.** Clients see 500s for their own bad requests. Server error rate
tracks client mistakes, so an input-validation problem looks like an outage.

A response validator is added to catch malformed payloads before they reach a
client. It is registered for every response, and it only knows the success
schema:

```python
@app.after_request
def enforce_schema(response):
    check_slate_schema(response.get_json())  # runs on error envelopes too
    return response
```

The 400 handler has already produced `{"message": ..., "status": 400,
"detail": {...}}`. That does not match the slate schema, so the validator
raises, the framework converts the new exception into a 500, and the original
400 is lost.

```python
@app.after_request
def enforce_schema(response):
    if response.status_code < 400:
        check_slate_schema(response.get_json())
    return response
```

**Why it is silent.** The happy path is untouched, so every success test passes.
The failure only appears on requests that were already failing, and it converts
one error into another error — the kind of difference nobody notices until a
client asks why the service keeps breaking on their traffic.

**How to catch it.** Assert the status code *and* the body shape for a
deliberately bad request, not just "it did not return 200". The repo's contract
is that every failure keeps its own code in a uniform envelope, and
`tests/test_api.py` pins 400, 404, 405 and 409 individually for that reason.
The review question: *what does this middleware do to a response the error
handler produced?*

**Test.** `test_validating_the_error_envelope_turns_every_400_into_a_500` shows
both versions of the miniature service side by side;
`test_repo_api_keeps_client_errors_at_400` pins the real API.

---

## 5. A substring test standing in for a membership test

**Symptom.** A named filter drops items that belong and keeps items that do
not, with no pattern a user could describe.

```python
def select(item_ids, mode):
    if mode == "all":
        return list(item_ids)
    return [i for i in item_ids if i in mode]  # mode is a str
```

The last branch was meant to look the mode up in a table of cohorts and test
membership against a list of ids. Instead it tests whether each id is a
*substring* of the mode's name. With `mode="available_info"`, the id `"info"`
is kept because the letters appear in the name, and the id `"a1"` is dropped
because they do not.

```python
def select(item_ids, mode):
    if mode == "all":
        return list(item_ids)
    if mode not in COHORTS:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(COHORTS)}")
    allowed = set(COHORTS[mode])
    return [i for i in item_ids if i in allowed]
```

**Why it is silent.** `in` is defined for `str`, so there is no type error and
no lookup failure. The branch returns a list of the right type; sometimes it is
even empty, which reads as "that cohort has nothing available today". The
common `mode="all"` path is correct, so manual testing finds nothing.

**How to catch it.** Test a named mode with ids that are *not* substrings of the
name and ids that *are* — the two disagreements show up immediately. More
generally: make the unknown-mode branch raise. A filter that falls through to a
default is a filter that cannot tell "no matches" from "I did not understand the
question", and `slate/constraints.py` takes the same line with `build_constraint`
rejecting unknown names rather than substituting a default.

**Test.** `test_substring_membership_filters_by_spelling` and
`test_an_unknown_mode_is_an_error_not_an_empty_answer`.

---

## 6. `dropna(thresh=N)` counting identifier columns

**Symptom.** A "keep only items with enough information to choose between" rule
passes rows that carry no information at all.

```python
described = frame.dropna(thresh=2)  # 2 non-null out of *all* columns
```

`thresh` counts non-null values across every column in the frame. A row with an
`item_id`, a `category` and a `tier` already has three, so it clears a threshold
of two while every descriptive field is missing. The filter's stated intent —
at least two of summary, cost, duration — is never expressed anywhere.

```python
DESCRIPTIVE = ["summary", "cost", "duration"]
described = frame.dropna(subset=DESCRIPTIVE, thresh=2)
# or, explicitly, as slate/recommender.py does it:
described = frame[frame[DESCRIPTIVE].notna().sum(axis=1) >= 2]
```

**Why it is silent.** The filter runs, drops some rows, and returns a smaller
frame — visible evidence that it "worked". The rows it should have removed are
exactly the ones with nothing to display, so the damage surfaces downstream as
empty fields in a response rather than as an error here.

**How to catch it.** Build a fixture row that has identifiers and nothing else,
and assert it is gone. The review question for any `thresh`: *counted over which
columns?* Prefer the explicit mask — it names the columns in the code, so the
intent survives a schema change that adds a column.

**Test.** `test_dropna_thresh_counts_columns_nobody_meant_to_count` and
`test_repo_filter_drops_items_with_no_information`, which runs the same fixture
through the real `Filters`.

---

## 7. `groupby(...).mean("col")`

**Symptom.** A table labelled "mean cost by category" also contains the mean of
every other numeric column, including identifiers.

```python
frame.groupby("category").mean("cost")
```

The first positional parameter of `GroupBy.mean` is `numeric_only`, not a column
selection. The string is consumed as a flag, and because a non-empty string is
truthy the call means `numeric_only=True`: average everything numeric. The
result includes a mean `item_id`, which is a number with no meaning that will
happily join, plot and export like any other.

```python
frame.groupby("category")[["cost"]].mean()
```

**Why it is silent.** It reads like a column selection, it returns a DataFrame
indexed by group, and the `cost` column in it is genuinely correct — so
spot-checking the number you cared about confirms the code. Current pandas has
tightened this: the pinned version rejects a non-boolean `numeric_only` with a
`ValueError`. Older versions accepted it and returned the wide frame, and the
underlying hazard — a positional argument that is silently a different
parameter — is not specific to pandas or to this method.

**How to catch it.** Assert the *columns* of an aggregation, not only its
values. `assert list(result.columns) == ["cost"]` is one line and fails on both
the old silent behaviour and any future re-interpretation. When reviewing an
aggregation call, check the signature rather than the reading: positional
arguments to pandas reducers are almost never column selectors.

**Test.** `test_mean_with_a_column_name_is_not_a_column_selection`, which
asserts the broken form never yields a cost-only result — whether it raises or
returns the wide frame — and reproduces the wide output that older pandas gave.

---

## 8. `&` binds tighter than a comparison

**Symptom.** A function that reads as two conditions enforces one of them.

```python
def eligible(score, cost):
    return score >= 2 & cost < 500
```

Python's bitwise operators bind *tighter* than comparisons, so this parses as
the chained comparison `score >= (2 & cost) < 500`. The right half is
effectively always true, and the left half compares the score against a bitmask
of the cost. The cost cap is never applied: an item at 10,000 passes.

```python
def eligible(score, cost):
    return score >= 2 and cost < 500


# and in pandas, where `and` is not available elementwise:
mask = (frame["score"] >= 2) & (frame["cost"] < 500)
```

**Why it is silent.** It is valid Python with no type error, and it agrees with
the intended function on most inputs — `eligible(3, 402)` and `eligible(3, 100)`
are both correct. It differs only where the ignored condition would have
mattered, which is the tail of the distribution, which is the part nobody eyeballs.

**How to catch it.** Test the boundary, not the middle: one case that should
fail on each condition alone. Parenthesise every operand of `&` and `|` in
pandas masks as a matter of habit — the pattern `(a) & (b)` is not noise, it is
the only form that means what it looks like.

**Test.** `test_precedence_silently_drops_a_condition` shows the agreement and
the disagreement; `test_the_broken_form_is_a_chained_comparison` parses the
expression and asserts it really is two comparisons sharing a term, which is
why nothing can raise.

---

## 9. Unshifted softmax overflowing to NaN

**Symptom.** Sampling weights become NaN as soon as the score scale changes —
for example when a scorer switches from probabilities to log-odds.

```python
weights = np.exp(scores)
probabilities = weights / weights.sum()  # inf / inf -> nan
```

`np.exp(1000)` is `inf`. Divide `inf` by `inf` and every probability is NaN.
Softmax is invariant to a constant offset, so subtracting the maximum before
exponentiating changes nothing about the result and removes the overflow.

```python
shifted = scores - scores.max()
weights = np.exp(shifted)
probabilities = weights / weights.sum()
```

`softmax_sample` in [`slate/constraints.py`](../slate/constraints.py) does this.
Non-finite scores contribute no preference weight; if filling every place
requires otherwise weightless candidates, it adds a negligible floor, and if
nothing is finite it draws uniformly.

**Why it is silent.** Not silent at the point of failure — `numpy` warns, and
`rng.choice` will reject NaN probabilities — but silent in development, because
small scores never overflow. The bug ships in code that has been exercised
thousands of times with a scorer whose outputs happen to live near zero, and
detonates the day a model is retrained or a scorer is swapped.

**How to catch it.** A property test: add a large constant to every score and
assert the sampled result is unchanged. That is the mathematical guarantee
softmax offers, so it is the right thing to pin, and it fails loudly on the
naive implementation. Test the non-finite path too — `inf` and `NaN` scores
arrive from real models often enough to plan for.

**Test.** `test_unshifted_softmax_produces_nan_probabilities`,
`test_repo_softmax_is_invariant_to_a_constant_offset`, and
`test_repo_softmax_survives_non_finite_scores`.

---

## 10. A bare `assert` used for production validation

**Symptom.** Input validation works everywhere except in the environment that
runs with optimisations enabled, where invalid input is accepted.

```python
def validate(payload):
    assert "tier" in payload, "tier is required"
    return payload
```

`python -O` removes assert statements entirely. The function keeps its
signature, keeps returning the payload, and stops checking anything. Container
images and WSGI entrypoints are common places for `-O` or `PYTHONOPTIMIZE` to be
set by someone optimising startup, usually without knowing that a validation
layer depends on assertions.

```python
def validate(payload):
    if "tier" not in payload:
        raise ValueError("tier is required")
    return payload
```

**Why it is silent.** The code is unchanged and the tests still pass, because
tests do not run under `-O`. The behaviour differs only in the deployed
environment, which is the worst possible place for a divergence and the hardest
to reproduce from a laptop.

**How to catch it.** Run the validation path in a subprocess with `-O` and
assert it still rejects bad input. As a rule: `assert` states an invariant the
programmer believes is already true — useful for catching a broken assumption
during development, never for enforcing a contract with a caller. Anything
validating untrusted input raises. (`slate/metrics.py` keeps an internal
assertion that the other ranking metrics exist once reciprocal rank exists;
that is an invariant, not a caller-facing contract.)

**Test.** `test_assert_based_validation_vanishes_under_python_O` runs both
forms under `-O` and plain Python;
`test_repo_validation_still_rejects_under_python_O` runs the real
`SlateBuilder` check the same way; and
`test_modules_that_validate_untrusted_input_use_raise_not_assert` walks the AST
of the modules that face a caller and asserts they contain no `assert` at all.

---

## Using this list

Two of these (2 and 3) are caught by a linter that is already configured — the
`F` and `B` rule sets in [`pyproject.toml`](../pyproject.toml) are not
decoration. Two more (1 and 9) are designed out and regression-tested: a single
shared `Featurizer`, a single numerically-stable sampler.
The rest are only ever caught by someone writing the test that says what the
code was supposed to do.

The pattern worth taking away is not the list. It is the shape of the defence:
for each one, the test asserts the *intent* — these two frames are equal, this
grid has four values, this filter removed that row, this result has one column,
this sample is unchanged by a constant offset. Assertions about intent survive
refactors, library upgrades, and the next person. Assertions that the code did
not crash do not.
