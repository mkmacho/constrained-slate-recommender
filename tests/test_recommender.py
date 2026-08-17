import pandas as pd
import pytest

from slate.recommender import SLATE_SIZE, Request, SlateBuilder
from slate.scoring import PopularityScorer


class StaticScorer:
    def __init__(self, output):
        self.output = output

    def score(self, catalog, request):
        return self.output


def composition_catalog():
    return pd.DataFrame(
        {
            "item_id": range(1, 9),
            "title": [f"Item {item}" for item in range(1, 9)],
            "category": [1, 1, 1, 1, 2, 2, 2, 2],
            "tier": [1, 1, 2, 2, 1, 1, 2, 2],
            "popularity": [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
        }
    )


def test_builder_rejects_catalog_missing_columns():
    with pytest.raises(ValueError, match="missing required column"):
        SlateBuilder(pd.DataFrame({"item_id": [1]}), PopularityScorer())


def test_builder_rejects_catalog_score_column():
    catalog = pd.DataFrame(
        {
            "item_id": [1],
            "category": [1],
            "tier": [1],
            "score": [0.5],
        }
    )
    with pytest.raises(ValueError, match="score.*reserved"):
        SlateBuilder(catalog, PopularityScorer())


@pytest.mark.parametrize(
    ("item_ids", "message"),
    [
        ([1, None], "must not be null"),
        ([1, 1], "must be unique"),
    ],
)
def test_builder_rejects_invalid_item_ids(item_ids, message):
    catalog = pd.DataFrame(
        {
            "item_id": item_ids,
            "category": [1, 2],
            "tier": [1, 2],
        }
    )
    with pytest.raises(ValueError, match=message):
        SlateBuilder(catalog, PopularityScorer())


@pytest.mark.parametrize("field", ["category", "tier"])
def test_builder_rejects_null_catalog_dimensions(field):
    catalog = composition_catalog()
    catalog[field] = catalog[field].astype(object)
    catalog.loc[0, field] = None

    with pytest.raises(ValueError, match=rf"Catalog {field}.*must not be null"):
        SlateBuilder(catalog, PopularityScorer())


@pytest.mark.parametrize("field", ["item_id", "category", "tier"])
@pytest.mark.parametrize("value", [True, 1.5, "1"])
def test_builder_rejects_non_integer_catalog_fields(field, value):
    catalog = composition_catalog()
    catalog[field] = catalog[field].astype(object)
    catalog.loc[0, field] = value

    with pytest.raises(ValueError, match=rf"Catalog {field}.*non-boolean integers"):
        SlateBuilder(catalog, PopularityScorer())


def test_slate_has_the_right_size_and_no_duplicates(builder):
    result = builder.build(Request(preferred_category=1, tier=1, seed=7))
    ids = [row["item_id"] for row in result["slate"]]
    assert len(ids) == SLATE_SIZE
    assert len(set(ids)) == SLATE_SIZE


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("not-dataframe", "DataFrame"),
        ("duplicate-column", "column names must be unique"),
        ("missing-item-column", "required column"),
        ("missing-score-column", "required column"),
        ("null-item", "must not be null"),
        ("duplicate-item", "must be unique"),
        ("missing-item", "cover exactly"),
        ("unknown-item", "cover exactly"),
        ("non-numeric-score", "real numeric"),
        ("boolean-score", "real numeric"),
    ],
)
def test_builder_rejects_invalid_scorer_output(catalog, case, message):
    scored = pd.DataFrame(
        {
            "item_id": catalog["item_id"].to_list(),
            "score": [0.0] * len(catalog),
        }
    )
    if case == "not-dataframe":
        output = []
    elif case == "duplicate-column":
        output = pd.concat([scored, scored[["score"]]], axis=1)
    elif case == "missing-item-column":
        output = scored.drop(columns="item_id")
    elif case == "missing-score-column":
        output = scored.drop(columns="score")
    elif case == "null-item":
        output = scored.copy()
        output["item_id"] = output["item_id"].astype(object)
        output.loc[0, "item_id"] = None
    elif case == "duplicate-item":
        output = scored.copy()
        output.loc[0, "item_id"] = output.loc[1, "item_id"]
    elif case == "missing-item":
        output = scored.iloc[:-1]
    elif case == "unknown-item":
        output = scored.copy()
        output.loc[0, "item_id"] = int(catalog["item_id"].max()) + 1
    elif case == "non-numeric-score":
        output = scored.assign(score="not-a-score")
    else:
        output = scored.assign(score=True)

    builder = SlateBuilder(catalog, StaticScorer(output))
    with pytest.raises(ValueError, match=message):
        builder.build(Request(preferred_category=1, tier=1, constraint="open", seed=1))


def test_builder_accepts_reordered_scorer_output(catalog):
    scored = pd.DataFrame(
        {
            "item_id": catalog["item_id"].iloc[::-1].to_list(),
            "score": [0.0] * len(catalog),
        }
    )
    builder = SlateBuilder(catalog, StaticScorer(scored))

    result = builder.build(Request(preferred_category=1, tier=1, constraint="open", seed=1))
    assert len(result["slate"]) == SLATE_SIZE


def test_builder_preserves_non_finite_scores_for_sampler_fallback(catalog):
    values = [float("nan"), float("inf"), float("-inf")]
    scored = pd.DataFrame(
        {
            "item_id": catalog["item_id"].to_list(),
            "score": [values[index % len(values)] for index in range(len(catalog))],
        }
    )
    builder = SlateBuilder(catalog, StaticScorer(scored))

    result = builder.build(Request(preferred_category=1, tier=1, constraint="open", seed=1))
    assert len(result["slate"]) == SLATE_SIZE


@pytest.mark.parametrize("constraint", ["open", "quota", "coverage"])
def test_every_constraint_produces_a_full_slate(builder, constraint):
    result = builder.build(
        Request(preferred_category=2, tier=1, constraint=constraint, seed=3)
    )
    assert result["constraint"] == constraint
    assert len(result["slate"]) == SLATE_SIZE


def test_quota_composition_is_applied_by_the_builder():
    builder = SlateBuilder(composition_catalog(), PopularityScorer())
    slate = builder.build(
        Request(preferred_category=1, tier=1, constraint="quota", seed=3)
    )["slate"]

    assert sum(row["category"] == 1 for row in slate) == 3


def test_coverage_composition_is_applied_by_the_builder():
    builder = SlateBuilder(composition_catalog(), PopularityScorer())
    slate = builder.build(
        Request(preferred_category=1, tier=1, constraint="coverage", seed=3)
    )["slate"]

    cells = {(row["category"] == 1, row["tier"]) for row in slate}
    assert cells == {(True, 1), (True, 2), (False, 1), (False, 2)}


def test_seed_makes_slates_reproducible(builder):
    a = builder.build(Request(preferred_category=1, tier=1, seed=42))
    b = builder.build(Request(preferred_category=1, tier=1, seed=42))
    assert [r["item_id"] for r in a["slate"]] == [r["item_id"] for r in b["slate"]]


def test_clicked_items_are_never_reshown(builder, catalog):
    clicked = list(catalog["item_id"][:6])
    result = builder.build(Request(preferred_category=1, tier=1, clicked=clicked, seed=1))
    assert not set(r["item_id"] for r in result["slate"]) & set(clicked)


def test_recently_seen_items_are_avoided(builder, catalog):
    seen = list(catalog["item_id"][:8])
    result = builder.build(Request(preferred_category=1, tier=1, seen=seen, seed=1))
    assert not set(r["item_id"] for r in result["slate"]) & set(seen)


def test_filters_relax_rather_than_empty_the_pool(builder, catalog):
    """A location nobody serves must not produce an empty slate."""
    result = builder.build(Request(preferred_category=1, tier=1, location=999, seed=5))
    assert len(result["slate"]) == SLATE_SIZE


def test_unknown_constraint_is_rejected(builder):
    with pytest.raises(ValueError, match="Unknown constraint"):
        builder.build(Request(preferred_category=1, tier=1, constraint="nope"))


def test_catalog_too_small_raises_rather_than_short_slate():
    tiny = pd.DataFrame(
        {
            "item_id": [1, 2],
            "category": [1, 2],
            "tier": [1, 2],
            "popularity": [0.5, 0.5],
        }
    )
    with pytest.raises(ValueError, match="at least 4 items; got 2"):
        SlateBuilder(tiny, PopularityScorer())


def test_hard_exclusions_raise_when_fewer_than_four_items_remain():
    catalog = pd.DataFrame(
        {
            "item_id": [1, 2, 3, 4, 5],
            "category": [1, 1, 1, 2, 2],
            "tier": [1, 2, 1, 2, 1],
            "popularity": [0.9, 0.8, 0.7, 0.6, 0.5],
        }
    )
    builder = SlateBuilder(catalog, PopularityScorer())

    with pytest.raises(ValueError, match="Only 3 eligible item"):
        builder.build(
            Request(preferred_category=1, tier=1, clicked=[1, 2], constraint="open", seed=1)
        )


def test_final_top_up_uses_only_filtered_candidates(monkeypatch, catalog):
    class EmptyConstraint:
        name = "open"

        def fill(self, scored, catalog, chosen, places, rng, *, preferred_category):
            return []

    class ClickedFirstScorer:
        def score(self, catalog, request):
            clicked = set(request.clicked)
            return pd.DataFrame(
                {
                    "item_id": catalog["item_id"],
                    "score": [
                        1000.0 if item in clicked else -1000.0
                        for item in catalog["item_id"]
                    ],
                }
            )

    monkeypatch.setattr(
        "slate.recommender.build_constraint", lambda name, rng: EmptyConstraint()
    )
    builder = SlateBuilder(catalog, ClickedFirstScorer())
    clicked = list(catalog["item_id"][:8])
    seen = list(catalog["item_id"][8:16])

    slate = builder.build(
        Request(preferred_category=1, tier=1, clicked=clicked, seen=seen, seed=4)
    )["slate"]
    slate_ids = {row["item_id"] for row in slate}

    assert len(slate_ids) == SLATE_SIZE
    assert slate_ids.isdisjoint(clicked)
    assert slate_ids.isdisjoint(seen)


def test_slate_rows_carry_catalog_detail(builder):
    row = builder.build(Request(preferred_category=1, tier=1, seed=2))["slate"][0]
    assert {"item_id", "title", "category", "tier"} <= set(row)


def test_many_requests_never_fail(builder):
    """Constraints are chosen at random when unspecified; exercise all paths."""
    for seed in range(60):
        result = builder.build(Request(preferred_category=1, tier=1, seed=seed))
        assert len(result["slate"]) == SLATE_SIZE
