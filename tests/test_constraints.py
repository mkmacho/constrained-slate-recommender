import numpy as np
import pandas as pd
import pytest

from slate.constraints import (
    CoverageConstraint,
    OpenConstraint,
    QuotaConstraint,
    build_constraint,
    softmax_sample,
)


@pytest.fixture
def rng():
    return np.random.default_rng(0)


@pytest.fixture
def scored(catalog):
    return pd.DataFrame(
        {
            "item_id": catalog["item_id"],
            "score": np.linspace(-2, 2, len(catalog)),
        }
    )


def test_softmax_sample_returns_distinct_items(scored, rng):
    picked = softmax_sample(scored, 4, rng)
    assert len(picked) == 4
    assert len(set(picked)) == 4


def test_softmax_sample_is_stable_for_huge_scores(rng):
    """Unshifted exp() overflows to inf and yields NaN probabilities."""
    frame = pd.DataFrame({"item_id": [1, 2, 3, 4], "score": [1e4, 1e4 + 1, 1e4 - 1, 1e4]})
    assert len(softmax_sample(frame, 3, rng)) == 3


def test_softmax_sample_tolerates_non_finite(rng):
    frame = pd.DataFrame(
        {
            "item_id": [1, 2, 3, 4],
            "score": [np.nan, -np.inf, 1.0, 2.0],
        }
    )
    assert len(softmax_sample(frame, 2, rng)) == 2


def test_softmax_sample_all_nan_falls_back_to_uniform(rng):
    frame = pd.DataFrame({"item_id": [1, 2, 3], "score": [np.nan] * 3})
    assert len(softmax_sample(frame, 2, rng)) == 2


def test_softmax_sample_caps_at_available(rng):
    frame = pd.DataFrame({"item_id": [1, 2], "score": [0.1, 0.2]})
    assert len(softmax_sample(frame, 9, rng)) == 2


def test_softmax_sample_prefers_higher_scores():
    frame = pd.DataFrame({"item_id": [1, 2], "score": [10.0, -10.0]})
    counts = {1: 0, 2: 0}
    for seed in range(200):
        counts[softmax_sample(frame, 1, np.random.default_rng(seed))[0]] += 1
    assert counts[1] > counts[2] * 20


def test_open_constraint_fills_every_place(scored, catalog, rng):
    picked = OpenConstraint().fill(scored, catalog, [], 4, rng, preferred_category=1)
    assert len(picked) == 4


def test_quota_reserves_places_for_preferred_category(scored, catalog, rng):
    picked = QuotaConstraint(quota=3).fill(
        scored, catalog, [], 4, rng, preferred_category=1
    )
    assert len(picked) == 4
    categories = catalog.set_index("item_id").loc[picked, "category"]
    assert (categories == 1).sum() == 3


def test_quota_counts_already_chosen_against_the_quota(scored, catalog, rng):
    in_category = list(catalog.loc[catalog["category"] == 1, "item_id"][:3])
    picked = QuotaConstraint(quota=3).fill(
        scored, catalog, in_category, 1, rng, preferred_category=1
    )
    assert len(picked) == 1
    # The quota is already met, so the last place goes outside the category.
    assert catalog.set_index("item_id").loc[picked[0], "category"] != 1


def test_quota_never_requests_a_negative_count(scored, catalog, rng):
    plenty = list(catalog.loc[catalog["category"] == 1, "item_id"][:5])
    picked = QuotaConstraint(quota=3).fill(
        scored, catalog, plenty, 1, rng, preferred_category=1
    )
    assert len(picked) == 1


def test_coverage_spreads_across_cells(scored, catalog, rng):
    picked = CoverageConstraint().fill(scored, catalog, [], 4, rng, preferred_category=1)
    assert len(picked) == 4
    rows = catalog.set_index("item_id").loc[picked]
    cells = {(row["category"] == 1, row["tier"]) for _, row in rows.iterrows()}
    assert cells == {(True, 1), (True, 2), (False, 1), (False, 2)}


def test_coverage_terminates_when_candidates_run_out(catalog, rng):
    tiny = pd.DataFrame({"item_id": [1, 2], "score": [0.5, 0.5]})
    picked = CoverageConstraint().fill(tiny, catalog, [], 4, rng, preferred_category=1)
    assert len(picked) <= 2


def test_build_constraint_rejects_unknown_name(rng):
    with pytest.raises(ValueError, match="Unknown constraint"):
        build_constraint("Quota", rng)  # wrong case


def test_build_constraint_random_when_unspecified(rng):
    assert build_constraint(None, rng).name in {"open", "quota", "coverage"}


@pytest.mark.parametrize("name", ["open", "quota", "coverage"])
def test_build_constraint_by_name(name, rng):
    assert build_constraint(name, rng).name == name
