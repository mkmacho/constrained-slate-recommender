"""
Executable companion to ``docs/failure-modes.md``.

Every test here pins one way a service can silently do the wrong thing: no
exception, no alert, just a plausible answer that is not the answer anyone
asked for. Each test reproduces the broken behaviour *and* asserts the correct
one, so the file is documentation that runs.

Where the repository already guards against a failure, the test exercises the
real code in ``slate``. Where the failure is a language- or library-level trap,
the pattern is reproduced standalone on small inline data. Nothing here touches
the network, the filesystem outside ``tmp_path``, or any other track's output.
"""

from __future__ import annotations

import ast
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from flask import Flask, jsonify, request

from slate.constraints import softmax_sample
from slate.features import Featurizer
from slate.recommender import Filters, Request

REPO_ROOT = Path(__file__).resolve().parents[1]
PACKAGE = REPO_ROOT / "slate"


def _catalog(n: int = 8) -> pd.DataFrame:
    """A catalog carrying the columns the Featurizer and Filters expect."""
    return pd.DataFrame(
        {
            "item_id": list(range(1, n + 1)),
            "category": [1 + (i % 3) for i in range(n)],
            "tier": [1 + (i % 2) for i in range(n)],
            "location": [1 + (i % 2) for i in range(n)],
            "popularity": [round(0.1 * i, 2) for i in range(n)],
            "cost": [100.0 + 50 * i for i in range(n)],
            "duration": [1.0 + (i % 4) for i in range(n)],
            "summary": [f"Item {i}" for i in range(1, n + 1)],
        }
    )


# ---------------------------------------------------------------------------
# 1. One feature name, two definitions (train/serve skew)
# ---------------------------------------------------------------------------


class _TrainingContext:
    """What the training loop hands the Featurizer: no ``seen``, only clicks."""

    __slots__ = ("preferred_category", "tier", "clicked")

    def __init__(self, preferred_category, tier, clicked):
        self.preferred_category = preferred_category
        self.tier = tier
        self.clicked = clicked


def _serving_side_copy(catalog: pd.DataFrame, req: Request) -> pd.DataFrame:
    """
    A second definition of ``same_category_as_last_click``, written at serving
    time because "the last item the user interacted with" sounded unambiguous.
    Training means the last *clicked* item; this means the last item *shown*.
    """
    frame = Featurizer().transform(catalog, req)
    last = req.seen[-1] if req.seen else None
    if last is not None:
        row = catalog.loc[catalog["item_id"] == last].iloc[0]
        frame["same_category_as_last_click"] = (
            catalog["category"] == row["category"]
        ).astype(float)
    return frame


# Stand-in for a fitted linear model: the coefficients do not matter, only that
# the skewed feature carries weight.
_WEIGHTS = {"same_category_as_last_click": 1.0, "popularity": 0.5, "cost": -0.002}


def _ranked_items(catalog: pd.DataFrame, features: pd.DataFrame) -> list[int]:
    scores = sum(features[col] * weight for col, weight in _WEIGHTS.items())
    order = scores.sort_values(ascending=False).index
    return catalog.loc[order, "item_id"].tolist()


def test_training_and_serving_share_one_feature_definition():
    """The repo's guard: both callers go through the same ``transform``."""
    catalog = _catalog()
    featurizer = Featurizer()

    serving = featurizer.transform(
        catalog, Request(preferred_category=2, tier=1, seen=[7], clicked=[3])
    )
    training = featurizer.transform(catalog, _TrainingContext(2, 1, [3]))

    # Identical down to column order and dtype, despite one caller carrying a
    # ``seen`` list the other has never heard of.
    pd.testing.assert_frame_equal(serving, training)


def test_a_second_definition_of_a_feature_reorders_the_slate():
    catalog = _catalog()
    req = Request(preferred_category=2, tier=1, seen=[7], clicked=[3])

    shared = Featurizer().transform(catalog, req)
    skewed = _serving_side_copy(catalog, req)

    column = "same_category_as_last_click"
    assert not shared[column].equals(skewed[column])
    # Same model, same request, same column names — different top item.
    assert _ranked_items(catalog, shared)[0] != _ranked_items(catalog, skewed)[0]


# ---------------------------------------------------------------------------
# 2. A duplicate key in a dict literal
# ---------------------------------------------------------------------------


def _broken_grid() -> dict:
    """A search grid that quietly searches one value instead of four."""
    return {
        "classifier__C": [0.01, 0.1, 1.0, 10.0],
        "classifier__max_iter": [2000],
        "classifier__C": [1.0],  # noqa: F601 - the bug this test pins
    }


def _fixed_grid() -> dict:
    return {
        "classifier__C": [0.01, 0.1, 1.0, 10.0],
        "classifier__max_iter": [2000],
    }


def _duplicate_dict_keys(source: str) -> list[str]:
    """Constant keys that appear more than once in the same dict literal."""
    duplicates = []
    for node in ast.walk(ast.parse(source)):
        if not isinstance(node, ast.Dict):
            continue
        seen: set = set()
        for key in node.keys:
            if not isinstance(key, ast.Constant):
                continue  # a computed key cannot be checked statically
            if key.value in seen:
                duplicates.append(f"line {key.lineno}: {key.value!r}")
            seen.add(key.value)
    return duplicates


def test_duplicate_key_discards_the_earlier_value():
    grid = _broken_grid()

    assert len(grid) == 2  # three lines, two entries
    assert grid["classifier__C"] == [1.0]  # the four-value search is gone
    assert len(_fixed_grid()["classifier__C"]) == 4


def test_the_ast_scan_finds_a_duplicate_key():
    """The detector used below is itself worth a test."""
    source = "grid = {'a': [1, 2], 'b': [3], 'a': [4]}\n"
    assert _duplicate_dict_keys(source) == ["line 1: 'a'"]
    assert _duplicate_dict_keys("grid = {'a': [1], 'b': [2]}\n") == []


def test_the_package_has_no_duplicate_dict_keys():
    offenders = {
        path.name: _duplicate_dict_keys(path.read_text())
        for path in sorted(PACKAGE.glob("*.py"))
    }
    assert {name: found for name, found in offenders.items() if found} == {}


# ---------------------------------------------------------------------------
# 3. Late-binding closures in a comprehension
# ---------------------------------------------------------------------------

STATUS_CODES = (400, 404, 409)


def _broken_handlers():
    # Every lambda closes over the comprehension's cell, not over its value.
    return [lambda: status for status in STATUS_CODES]  # noqa: B023


def _fixed_handlers():
    # The default argument is evaluated at definition time, one value each.
    return [lambda status=status: status for status in STATUS_CODES]


def test_closures_in_a_comprehension_all_capture_the_last_value():
    assert [handler() for handler in _broken_handlers()] == [409, 409, 409]
    assert [handler() for handler in _fixed_handlers()] == [400, 404, 409]


# ---------------------------------------------------------------------------
# 4. Validating an error envelope against the success schema
# ---------------------------------------------------------------------------

SLATE_RESPONSE_KEYS = {"constraint", "slate"}


def _check_slate_schema(body) -> None:
    if not isinstance(body, dict) or set(body) != SLATE_RESPONSE_KEYS:
        raise ValueError(f"Response does not match the slate schema: {body!r}")


def _tiny_service(*, validate_every_response: bool) -> Flask:
    """A miniature of the repo's API, with the response validator as a switch."""
    app = Flask(__name__)
    app.logger.disabled = True  # the broken path logs a traceback by design

    @app.errorhandler(ValueError)
    def on_bad_request(exc):
        return jsonify({"message": str(exc), "status": 400, "detail": {}}), 400

    @app.errorhandler(Exception)
    def on_unexpected(exc):
        return jsonify({"message": "Internal error.", "status": 500, "detail": {}}), 500

    @app.post("/slate")
    def slate():
        payload = request.get_json(silent=True) or {}
        if "tier" not in payload:
            raise ValueError("Missing required field(s): ['tier']")
        return jsonify({"constraint": "open", "slate": [1, 2, 3, 4]})

    @app.after_request
    def enforce_schema(response):
        if validate_every_response or response.status_code < 400:
            _check_slate_schema(response.get_json())
        return response

    return app


def test_validating_the_error_envelope_turns_every_400_into_a_500():
    broken = _tiny_service(validate_every_response=True).test_client()
    fixed = _tiny_service(validate_every_response=False).test_client()

    # Identical bad request, two different stories about whose fault it is.
    assert broken.post("/slate", json={}).status_code == 500
    assert fixed.post("/slate", json={}).status_code == 400

    # The success path is unaffected, which is why this survives review.
    assert broken.post("/slate", json={"tier": 1}).status_code == 200
    assert fixed.post("/slate", json={"tier": 1}).status_code == 200


def test_repo_api_keeps_client_errors_at_400(client):
    """The real service: a bad request stays the client's fault."""
    response = client.post("/slate", json={"preferred_category": 1})
    assert response.status_code == 400
    body = response.get_json()
    assert body["status"] == 400
    assert set(body) == {"message", "status", "detail"}


# ---------------------------------------------------------------------------
# 5. A substring test standing in for a membership test
# ---------------------------------------------------------------------------

COHORTS = {"available_info": ("a1", "b2")}


def _select_broken(item_ids, mode: str) -> list[str]:
    if mode == "all":
        return list(item_ids)
    # Intended: ``mode`` names a cohort and the cohort lists the ids to keep.
    # ``mode`` is a str, so ``in`` runs a substring test that never fails.
    return [item for item in item_ids if item in mode]


def _select(item_ids, mode: str) -> list[str]:
    if mode == "all":
        return list(item_ids)
    if mode not in COHORTS:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {sorted(COHORTS)}")
    allowed = set(COHORTS[mode])
    return [item for item in item_ids if item in allowed]


def test_substring_membership_filters_by_spelling():
    ids = ["a1", "b2", "info", "zz"]

    # "a1" is in the cohort but not a substring of its name, so it vanishes;
    # "info" is not in the cohort but is a substring, so it appears.
    assert _select_broken(ids, "available_info") == ["info"]
    assert _select(ids, "available_info") == ["a1", "b2"]

    # Both agree on "all", which is the case anyone testing by hand would try.
    assert _select_broken(ids, "all") == _select(ids, "all") == ids


def test_an_unknown_mode_is_an_error_not_an_empty_answer():
    assert _select_broken(["a1"], "typo") == []  # silently selects nothing
    with pytest.raises(ValueError, match="Unknown mode"):
        _select(["a1"], "typo")


# ---------------------------------------------------------------------------
# 6. dropna(thresh=N) counting identifier columns
# ---------------------------------------------------------------------------

DESCRIPTIVE = ["summary", "cost", "duration"]


def _uninformative_catalog() -> pd.DataFrame:
    """Eight complete items plus three that carry ids and nothing else."""
    catalog = _catalog(11)
    catalog.loc[8:, DESCRIPTIVE] = np.nan
    return catalog


def test_dropna_thresh_counts_columns_nobody_meant_to_count():
    catalog = _uninformative_catalog()
    empty_ids = {9, 10, 11}

    # Eight columns wide; the id columns alone clear a threshold of two.
    kept_broken = set(catalog.dropna(thresh=2)["item_id"])
    assert empty_ids <= kept_broken

    kept_fixed = set(catalog.dropna(subset=DESCRIPTIVE, thresh=2)["item_id"])
    assert kept_fixed.isdisjoint(empty_ids)
    assert len(kept_fixed) == 8


def test_repo_filter_drops_items_with_no_information():
    catalog = _uninformative_catalog()
    scored = pd.DataFrame({"item_id": catalog["item_id"], "score": 1.0})

    kept = Filters(catalog).apply(scored, Request(preferred_category=1, tier=1))

    assert set(kept["item_id"]) == set(range(1, 9))


# ---------------------------------------------------------------------------
# 7. groupby(...).mean("col") — the string is consumed as numeric_only
# ---------------------------------------------------------------------------


def _cost_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "item_id": [101, 102, 103, 104],
            "category": [1, 1, 2, 2],
            "cost": [100.0, 300.0, 200.0, 600.0],
            "popularity": [0.1, 0.9, 0.5, 0.5],
        }
    )


def test_mean_with_a_column_name_is_not_a_column_selection():
    frame = _cost_frame()

    try:
        broken_columns = list(frame.groupby("category").mean("cost").columns)
    except (TypeError, ValueError):
        # Newer pandas rejects the non-boolean outright. Older pandas took the
        # string as a truthy ``numeric_only`` and returned every numeric column.
        broken_columns = None
    assert broken_columns != ["cost"]

    # The shape that used to come back, still reproducible on purpose: a mean
    # item id sitting in a table labelled "mean cost by category".
    legacy = frame.groupby("category").mean(numeric_only=True)
    assert list(legacy.columns) == ["item_id", "cost", "popularity"]
    assert legacy.loc[1, "item_id"] == 101.5

    correct = frame.groupby("category")[["cost"]].mean()
    assert list(correct.columns) == ["cost"]
    assert correct["cost"].tolist() == [200.0, 400.0]


# ---------------------------------------------------------------------------
# 8. '&' binds tighter than a comparison
# ---------------------------------------------------------------------------


def _eligible_broken(score: int, cost: int) -> bool:
    # Reads as "score at least 2 and cost under the cap". Parses as
    # ``score >= (2 & cost) < 500``: a chained comparison whose right half is
    # always true, so the cost cap is never applied.
    return score >= 2 & cost < 500


def _eligible(score: int, cost: int) -> bool:
    return score >= 2 and cost < 500


def test_precedence_silently_drops_a_condition():
    # Agrees on the ordinary cases, which is why it reviews clean.
    for score, cost in [(3, 402), (3, 100), (1, 402)]:
        assert _eligible_broken(score, cost) == _eligible(score, cost)

    # And is wrong exactly where it matters: over the cap, under the score.
    assert _eligible_broken(3, 10_000) is True
    assert _eligible(3, 10_000) is False
    assert _eligible_broken(1, 100) is True
    assert _eligible(1, 100) is False


def test_the_broken_form_is_a_chained_comparison():
    """Why it cannot raise: it is valid Python that means something else."""
    tree = ast.parse("score >= 2 & cost < 500", mode="eval")
    assert isinstance(tree.body, ast.Compare)
    assert len(tree.body.ops) == 2  # two comparisons, one term shared
    assert isinstance(tree.body.left, ast.Name)
    assert isinstance(tree.body.comparators[0], ast.BinOp)  # 2 & cost


# ---------------------------------------------------------------------------
# 9. Unshifted softmax overflowing to NaN
# ---------------------------------------------------------------------------


def _naive_softmax(scores) -> np.ndarray:
    with np.errstate(over="ignore", invalid="ignore"):
        weights = np.exp(np.asarray(scores, dtype=float))
        return weights / weights.sum()


def test_unshifted_softmax_produces_nan_probabilities():
    assert np.isnan(_naive_softmax([1000.0, 1001.0, 1002.0])).all()
    # Same relative ordering, small absolute values: no problem at all. The
    # bug only shows up once the scorer's scale changes.
    assert np.isfinite(_naive_softmax([0.0, 1.0, 2.0])).all()


def test_repo_softmax_is_invariant_to_a_constant_offset():
    base = pd.DataFrame({"item_id": [1, 2, 3, 4], "score": [0.0, 1.0, 2.0, -1.0]})
    shifted = base.assign(score=base["score"] + 1000.0)

    drawn_base = softmax_sample(base, 3, np.random.default_rng(7))
    drawn_shifted = softmax_sample(shifted, 3, np.random.default_rng(7))

    assert drawn_base == drawn_shifted
    assert len(set(drawn_base)) == 3


def test_repo_softmax_survives_non_finite_scores():
    scored = pd.DataFrame({"item_id": [1, 2, 3, 4], "score": [np.nan, 1.0, 2.0, np.inf]})

    drawn = softmax_sample(scored, 3, np.random.default_rng(0))

    assert len(set(drawn)) == 3


# ---------------------------------------------------------------------------
# 10. A bare assert used for production validation
# ---------------------------------------------------------------------------

_VALIDATORS = """
def validate_with_assert(payload):
    assert "tier" in payload, "tier is required"
    return payload


def validate_with_raise(payload):
    if "tier" not in payload:
        raise ValueError("tier is required")
    return payload


for name, check in (("assert", validate_with_assert),
                    ("raise", validate_with_raise)):
    try:
        check({})
    except (AssertionError, ValueError):
        print(f"{name}: rejected")
    else:
        print(f"{name}: accepted")
"""

_REPO_VALIDATION = """
import pandas as pd

from slate.recommender import SlateBuilder

try:
    SlateBuilder(pd.DataFrame({"item_id": [1]}), scorer=None)
except ValueError:
    print("rejected")
else:
    print("accepted")
"""


def _run(args: list[str]) -> list[str]:
    """Run a script in a child interpreter and return its stdout lines."""
    env = {**os.environ, "PYTHONPATH": str(REPO_ROOT)}
    # Optimisation must come from argv, not from whatever the shell happens to
    # export, or the two halves of the comparison below are not comparable.
    env.pop("PYTHONOPTIMIZE", None)
    completed = subprocess.run(
        args,
        capture_output=True,
        text=True,
        timeout=120,
        check=True,
        cwd=REPO_ROOT,
        env=env,
    )
    return completed.stdout.splitlines()


def test_assert_based_validation_vanishes_under_python_O(tmp_path):
    script = tmp_path / "validators.py"
    script.write_text(_VALIDATORS)

    assert _run([sys.executable, str(script)]) == ["assert: rejected", "raise: rejected"]
    # -O strips the assert, so the invalid payload is now accepted in silence.
    assert _run([sys.executable, "-O", str(script)]) == [
        "assert: accepted",
        "raise: rejected",
    ]


def test_repo_validation_still_rejects_under_python_O(tmp_path):
    script = tmp_path / "repo_validation.py"
    script.write_text(_REPO_VALIDATION)

    assert _run([sys.executable, "-O", str(script)]) == ["rejected"]


def _assert_lines(path: Path) -> list[int]:
    tree = ast.parse(path.read_text())
    return [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Assert)]


def test_modules_that_validate_untrusted_input_use_raise_not_assert():
    for name in ("api.py", "recommender.py", "constraints.py"):
        found = _assert_lines(PACKAGE / name)
        assert found == [], f"{name} validates with assert at line(s) {found}"
