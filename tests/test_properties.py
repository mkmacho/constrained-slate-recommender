"""
Property-based tests for the sampler and the constraints.

``test_constraints.py`` checks the sampler against a handful of hand-written
frames. These tests check the same claims against every frame Hypothesis can
construct, including the ones nobody writes by hand: empty pools, all-NaN
scores, scores sitting on the exp() overflow boundary, and requests for more
items than exist.

The invariants are worth stating this way because ``softmax_sample`` sits
directly under the serving path. A scorer that emits a NaN, an inf, or a
constant offset large enough to overflow ``exp`` should cost slate quality, not
fail the request — and what comes back must still be distinct real item ids.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from hypothesis import assume, given, settings
from hypothesis import strategies as st

from slate.constraints import (
    ITEM_ID,
    SCORE,
    CoverageConstraint,
    OpenConstraint,
    QuotaConstraint,
    softmax_sample,
)

# Enough examples to reach the boundaries without slowing the suite down;
# deadline is off because the first example pays for pandas warm-up, and a
# timing flake in CI would say nothing about correctness.
PROPERTY_SETTINGS = settings(max_examples=150, deadline=None)

MAX_ITEMS = 12
MAX_PLACES = 6

# Everything a scorer could plausibly emit, plus everything it should not: NaN
# from a model that saw a null feature, ±inf from an overflowing transform, and
# the magnitudes where exp() overflows (above 709.8) or underflows (below
# -745). Naming those edges keeps Hypothesis pushing on them rather than on
# whatever a uniform float strategy happens to find.
SCORE_VALUES = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True),
    st.sampled_from(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            np.nan,
            np.inf,
            -np.inf,
            709.0,
            710.0,
            -745.0,
            -746.0,
            1e308,
            -1e308,
            5e-324,
        ]
    ),
)

# Scores at the float64 extremes make `scores - max` overflow to -inf inside
# the sampler. The clip there handles it — the item ends up with a ~zero
# weight, which is the right answer — but numpy still warns, and a suite that
# feeds in those values on purpose should not spray warnings over everyone
# else's run.
pytestmark = pytest.mark.filterwarnings(
    "ignore:overflow encountered in subtract:RuntimeWarning"
)


def _frame(item_ids, scores) -> pd.DataFrame:
    """A scored frame in exactly the shape the constraints expect."""
    return pd.DataFrame(
        {
            ITEM_ID: pd.Series(list(item_ids), dtype="int64"),
            SCORE: pd.Series(list(scores), dtype="float64"),
        }
    )


@st.composite
def scored_frames(draw, max_items: int = MAX_ITEMS, values=SCORE_VALUES):
    """Frames of unique item ids with arbitrary scores; may be empty."""
    item_ids = draw(
        st.lists(st.integers(1, 200), unique=True, min_size=0, max_size=max_items)
    )
    if draw(st.booleans()):
        # One value repeated: all-equal, all-NaN and all--inf are the
        # degenerate columns that break naive weighting, and drawing scores
        # independently almost never produces them.
        scores = [draw(values)] * len(item_ids)
    else:
        scores = draw(st.lists(values, min_size=len(item_ids), max_size=len(item_ids)))
    return _frame(item_ids, scores)


@st.composite
def catalog_and_pool(draw):
    """
    A catalog plus a candidate pool drawn from it, as a constraint sees them.

    The pool is a subset because filtering runs first: a constraint has to cope
    with a pool smaller than the catalog, and with a preferred category the
    catalog cannot supply.
    """
    n_items = draw(st.integers(1, MAX_ITEMS))
    item_ids = list(range(1, n_items + 1))
    n_categories = draw(st.integers(1, 3))
    n_tiers = draw(st.integers(1, 3))

    catalog = pd.DataFrame(
        {
            ITEM_ID: pd.Series(item_ids, dtype="int64"),
            "category": draw(
                st.lists(st.integers(1, n_categories), min_size=n_items, max_size=n_items)
            ),
            "tier": draw(
                st.lists(st.integers(1, n_tiers), min_size=n_items, max_size=n_items)
            ),
        }
    )

    pool_ids = draw(
        st.lists(st.sampled_from(item_ids), unique=True, min_size=0, max_size=n_items)
    )
    scores = draw(st.lists(SCORE_VALUES, min_size=len(pool_ids), max_size=len(pool_ids)))
    scored = _frame(pool_ids, scores)
    # n_categories + 1 is a category no item carries: a request for something
    # the catalog does not stock.
    preferred_category = draw(st.integers(1, n_categories + 1))

    already_chosen = draw(
        st.lists(st.sampled_from(item_ids), unique=True, min_size=0, max_size=n_items)
    )
    return catalog, scored, already_chosen, preferred_category


CONSTRAINT_CASES = [
    pytest.param(OpenConstraint, id="open"),
    pytest.param(lambda: QuotaConstraint(quota=3), id="quota"),
    pytest.param(CoverageConstraint, id="coverage"),
]


def assert_is_a_valid_draw(picked: list, pool: pd.DataFrame, requested: int) -> None:
    """The claims that hold for the sampler and for every constraint alike."""
    assert isinstance(picked, list)
    assert len(picked) <= max(requested, 0), "returned more items than requested"
    assert len(picked) <= len(pool), "returned more items than were available"
    assert len(set(picked)) == len(picked), "returned a duplicate item"
    assert set(picked) <= set(pool[ITEM_ID]), "returned an id that was not offered"


# --------------------------------------------------------------------------
# softmax_sample
# --------------------------------------------------------------------------


@PROPERTY_SETTINGS
@given(frame=scored_frames(), n=st.integers(-2, 15), seed=st.integers(0, 2**32 - 1))
def test_softmax_sample_draw_is_always_valid(frame, n, seed):
    """No score column, however degenerate, may produce an invalid draw."""
    picked = softmax_sample(frame, n, np.random.default_rng(seed))
    assert_is_a_valid_draw(picked, frame, n)


@PROPERTY_SETTINGS
@given(frame=scored_frames(), n=st.integers(0, 15), seed=st.integers(0, 2**32 - 1))
def test_softmax_sample_fills_every_place_it_can(frame, n, seed):
    """
    The short slate is the failure mode that matters here: no combination of
    scores — all-NaN, all equal, all -inf — may cost the caller a place that
    the pool could have filled.
    """
    picked = softmax_sample(frame, n, np.random.default_rng(seed))
    assert len(picked) == min(n, len(frame))


@PROPERTY_SETTINGS
@given(frame=scored_frames(), n=st.integers(-2, 15), seed=st.integers(0, 2**32 - 1))
def test_softmax_sample_is_reproducible_from_a_seed(frame, n, seed):
    """Two generators from one seed must draw the same slate: replayability."""
    first = softmax_sample(frame, n, np.random.default_rng(seed))
    second = softmax_sample(frame, n, np.random.default_rng(seed))
    assert first == second


@PROPERTY_SETTINGS
@given(frame=scored_frames(), n=st.integers(-2, 15), seed=st.integers(0, 2**32 - 1))
def test_softmax_sample_does_not_mutate_the_pool(frame, n, seed):
    """One builder serves concurrent requests, so the pool must be read-only."""
    before = frame.copy(deep=True)
    softmax_sample(frame, n, np.random.default_rng(seed))
    pd.testing.assert_frame_equal(frame, before)


def _centred(values: pd.Series) -> np.ndarray:
    array = values.to_numpy(dtype=float)
    return array - array.max() if array.size else array


@PROPERTY_SETTINGS
@given(
    # Integer-valued scores, so that adding the constant below is exact in
    # float64; see the `assume` in the body.
    frame=scored_frames(values=st.integers(-1000, 1000).map(float)),
    shift=st.sampled_from([-1e6, -1000.0, -700.0, -1.0, 0.0, 1.0, 700.0, 1000.0, 1e6]),
    n=st.integers(0, 8),
    seed=st.integers(0, 2**32 - 1),
)
def test_softmax_sample_is_invariant_to_a_constant_score_shift(frame, shift, n, seed):
    """
    softmax is shift-invariant, and preserving that is why ``softmax_sample``
    subtracts the maximum: without it, a score column offset to around 800
    exponentiates to inf and every probability becomes NaN.

    Bit-identical output is the strict form of the claim, so that is what the
    test asserts — but only where the shift is itself lossless. Adding a large
    constant to a small score can round away the very differences the softmax
    reads, and that is float64 precision, not a broken invariant.
    """
    shifted = frame.assign(**{SCORE: frame[SCORE] + shift})
    assume(np.array_equal(_centred(shifted[SCORE]), _centred(frame[SCORE])))

    assert softmax_sample(frame, n, np.random.default_rng(seed)) == softmax_sample(
        shifted, n, np.random.default_rng(seed)
    )


@PROPERTY_SETTINGS
@given(
    others=st.lists(st.floats(-20, 20), min_size=1, max_size=MAX_ITEMS - 1),
    seed=st.integers(0, 2**32 - 1),
)
def test_softmax_sample_draws_a_dominant_score(others, seed):
    """
    Tolerating bad scores must not turn the draw uniform. An item scoring 60
    above the field outweighs it by exp(60) ≈ 1e26, so a single draw can assert
    "effectively always" without becoming flaky.
    """
    frame = _frame(range(1, len(others) + 2), [80.0] + others)
    assert softmax_sample(frame, 1, np.random.default_rng(seed))[0] == 1


# --------------------------------------------------------------------------
# Constraints
# --------------------------------------------------------------------------


@pytest.mark.parametrize("constraint_cls", CONSTRAINT_CASES)
@PROPERTY_SETTINGS
@given(
    fixture=catalog_and_pool(),
    places=st.integers(-2, MAX_PLACES),
    seed=st.integers(0, 2**32 - 1),
)
def test_constraint_fill_is_always_a_valid_draw(constraint_cls, fixture, places, seed):
    """
    Whatever composition rule a constraint applies, it may only hand back
    distinct ids from the pool it was given: the slate is assembled from this
    list without re-validation.
    """
    catalog, scored, already_chosen, preferred_category = fixture
    picked = constraint_cls().fill(
        scored,
        catalog,
        already_chosen,
        places,
        np.random.default_rng(seed),
        preferred_category=preferred_category,
    )
    assert_is_a_valid_draw(picked, scored, places)


@pytest.mark.parametrize("constraint_cls", CONSTRAINT_CASES)
@PROPERTY_SETTINGS
@given(
    fixture=catalog_and_pool(),
    places=st.integers(0, MAX_PLACES),
    seed=st.integers(0, 2**32 - 1),
)
def test_constraint_fill_never_returns_a_short_slate(constraint_cls, fixture, places, seed):
    """
    A composition rule shapes the slate; it never shrinks it. Even when the
    quota cannot be met, or a coverage cell has no candidate, every place the
    pool can fill is filled.
    """
    catalog, scored, already_chosen, preferred_category = fixture
    picked = constraint_cls().fill(
        scored,
        catalog,
        already_chosen,
        places,
        np.random.default_rng(seed),
        preferred_category=preferred_category,
    )
    assert len(picked) == min(places, len(scored))


@pytest.mark.parametrize("constraint_cls", CONSTRAINT_CASES)
@PROPERTY_SETTINGS
@given(
    fixture=catalog_and_pool(),
    places=st.integers(-2, MAX_PLACES),
    seed=st.integers(0, 2**32 - 1),
)
def test_constraint_fill_is_reproducible_from_a_seed(constraint_cls, fixture, places, seed):
    """A request carrying a seed must replay exactly, constraint included."""
    catalog, scored, already_chosen, preferred_category = fixture
    first = constraint_cls().fill(
        scored,
        catalog,
        already_chosen,
        places,
        np.random.default_rng(seed),
        preferred_category=preferred_category,
    )
    second = constraint_cls().fill(
        scored,
        catalog,
        already_chosen,
        places,
        np.random.default_rng(seed),
        preferred_category=preferred_category,
    )
    assert first == second
