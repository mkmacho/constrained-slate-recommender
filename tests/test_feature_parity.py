import pandas as pd
import pytest

from slate.cli import build_training_frame
from slate.features import Featurizer
from slate.recommender import Request, SlateBuilder
from slate.scoring import PopularityScorer
from slate.synth import make_catalog, make_events


def test_training_and_serving_match_when_last_click_is_not_shown():
    catalog = make_catalog()
    events = make_events(catalog, n_users=3, slates_per_user=3)
    featurizer = Featurizer()
    training, _, _ = build_training_frame(catalog, events, featurizer)

    offset = 0
    for _, rows in events.groupby(["user_id", "slate_id"], sort=False):
        prior = rows["prior_clicks"].iloc[0]
        if prior and prior[-1] not in set(rows["item_id"]):
            request = Request(
                preferred_category=int(rows["preferred_category"].iloc[0]),
                tier=int(rows["tier"].iloc[0]),
                clicked=list(prior),
            )
            serving = featurizer.transform(catalog, request)
            serving.index = pd.Index(catalog["item_id"], name="item_id")
            serving = serving.loc[rows["item_id"].tolist()].reset_index(drop=True)
            actual = training.iloc[offset : offset + len(rows)].reset_index(drop=True)
            pd.testing.assert_frame_equal(actual, serving)
            assert actual["same_category_as_last_click"].sum() > 0
            return
        offset += len(rows)

    pytest.fail("synthetic fixture produced no slate with unseen prior click")


def test_every_item_on_a_slate_has_the_same_prior_history():
    events = make_events(make_catalog(), n_users=5, slates_per_user=4)
    for _, rows in events.groupby(["user_id", "slate_id"], sort=False):
        histories = {tuple(value) for value in rows["prior_clicks"]}
        assert len(histories) == 1


def test_synthetic_exposures_respect_hard_and_recent_exclusions():
    events = make_events(make_catalog(), n_users=8, slates_per_user=10)

    for _, user_rows in events.groupby("user_id", sort=False):
        clicked: set[int] = set()
        seen: list[int] = []
        for _, rows in user_rows.groupby("slate_id", sort=False):
            shown = set(rows["item_id"])
            assert shown.isdisjoint(clicked)
            assert shown.isdisjoint(seen[-8:])
            clicked.update(rows.loc[rows["clicked"], "item_id"])
            seen.extend(int(item) for item in rows["item_id"])


def test_training_rejects_duplicate_catalog_ids(catalog, events):
    duplicate = pd.concat([catalog, catalog.iloc[[0]]], ignore_index=True)
    with pytest.raises(ValueError, match="must be unique"):
        build_training_frame(duplicate, events, Featurizer())


def test_training_rejects_null_catalog_ids(catalog, events):
    invalid = catalog.copy()
    invalid.loc[invalid.index[0], "item_id"] = None
    with pytest.raises(ValueError, match="must not be null"):
        build_training_frame(invalid, events, Featurizer())


@pytest.mark.parametrize("field", ["category", "tier"])
def test_training_rejects_null_catalog_dimensions(catalog, events, field):
    invalid = catalog.copy()
    invalid[field] = invalid[field].astype(object)
    invalid.loc[invalid.index[0], field] = None

    with pytest.raises(ValueError, match=rf"Catalog {field}.*must not be null"):
        build_training_frame(invalid, events, Featurizer())


@pytest.mark.parametrize("field", ["item_id", "category", "tier"])
@pytest.mark.parametrize("value", [True, 1.5, "1"])
def test_training_rejects_non_integer_catalog_fields(catalog, events, field, value):
    invalid = catalog.copy()
    invalid[field] = invalid[field].astype(object)
    invalid.loc[invalid.index[0], field] = value

    with pytest.raises(ValueError, match=rf"Catalog {field}.*non-boolean integers"):
        build_training_frame(invalid, events, Featurizer())


@pytest.mark.parametrize("field", ["item_id", "category", "tier"])
@pytest.mark.parametrize("value", [None, True, 1.5, "1"])
def test_training_and_serving_reject_the_same_malformed_catalog(
    catalog, events, field, value
):
    invalid = catalog.copy()
    invalid[field] = invalid[field].astype(object)
    invalid.loc[invalid.index[0], field] = value
    message = "must not be null" if value is None else "non-boolean integers"

    with pytest.raises(ValueError, match=message):
        SlateBuilder(invalid, PopularityScorer())
    with pytest.raises(ValueError, match=message):
        build_training_frame(invalid, events, Featurizer())


def test_training_rejects_events_for_unknown_items(catalog, events):
    invalid = events.copy()
    invalid.loc[invalid.index[0], "item_id"] = int(catalog["item_id"].max()) + 1
    with pytest.raises(ValueError, match="unknown item_id"):
        build_training_frame(catalog, invalid, Featurizer())


def test_training_rejects_empty_event_log(catalog, events):
    with pytest.raises(ValueError, match="No interaction rows"):
        build_training_frame(catalog, events.iloc[0:0], Featurizer())


@pytest.mark.parametrize("field", ["preferred_category", "tier"])
def test_training_rejects_inconsistent_request_context(catalog, events, field):
    invalid = events.copy()
    first_request = invalid.index[:4]
    invalid.loc[first_request[0], field] = 999

    with pytest.raises(ValueError, match=rf"{field!r}.*constant"):
        build_training_frame(catalog, invalid, Featurizer())


@pytest.mark.parametrize("field", ["preferred_category", "tier"])
@pytest.mark.parametrize("value", [True, 1.5, "1"])
def test_training_rejects_non_integer_request_context(catalog, events, field, value):
    invalid = events.copy()
    invalid[field] = invalid[field].astype(object)
    _, first_request = next(iter(invalid.groupby(["user_id", "slate_id"], sort=False)))
    invalid.loc[first_request.index, field] = value

    with pytest.raises(ValueError, match=rf"{field!r}.*non-boolean integer.*request"):
        build_training_frame(catalog, invalid, Featurizer())


def test_training_rejects_inconsistent_request_history(catalog, events):
    invalid = events.copy()
    invalid.at[invalid.index[0], "prior_clicks"] = [999]

    with pytest.raises(ValueError, match="prior_clicks.*constant"):
        build_training_frame(catalog, invalid, Featurizer())


@pytest.mark.parametrize("value", [True, 1.5, "1", None])
def test_training_rejects_non_integer_prior_clicks(catalog, events, value):
    invalid = events.copy()
    _, first_request = next(iter(invalid.groupby(["user_id", "slate_id"], sort=False)))
    for index in first_request.index:
        invalid.at[index, "prior_clicks"] = [value]

    with pytest.raises(
        ValueError, match="prior_clicks values.*non-boolean integers.*request"
    ):
        build_training_frame(catalog, invalid, Featurizer())


def test_training_accepts_prior_clicks_for_retired_items(catalog, events):
    with_retired_history = events.copy()
    unknown = int(catalog["item_id"].max()) + 1
    _, first_request = next(
        iter(with_retired_history.groupby(["user_id", "slate_id"], sort=False))
    )
    for index in first_request.index:
        with_retired_history.at[index, "prior_clicks"] = [unknown]

    features, _, _ = build_training_frame(catalog, with_retired_history, Featurizer())
    first_features = features.iloc[: len(first_request)]
    assert (first_features["follows_click"] == 1).all()
    assert (first_features["same_category_as_last_click"] == 0).all()
    assert (first_features["same_tier_as_last_click"] == 0).all()


@pytest.mark.parametrize("value", [True, 1.5, "1"])
def test_training_rejects_non_integer_shown_item_ids(catalog, events, value):
    invalid = events.copy()
    invalid["item_id"] = invalid["item_id"].astype(object)
    invalid.at[invalid.index[0], "item_id"] = value

    with pytest.raises(ValueError, match="item_id values.*non-boolean integers.*request"):
        build_training_frame(catalog, invalid, Featurizer())


def test_training_rejects_duplicate_item_inside_request(catalog, events):
    invalid = events.copy()
    invalid.loc[invalid.index[1], "item_id"] = invalid.loc[invalid.index[0], "item_id"]

    with pytest.raises(ValueError, match="distinct within request"):
        build_training_frame(catalog, invalid, Featurizer())


@pytest.mark.parametrize("clicked", [None, "yes", 2])
def test_training_rejects_invalid_click_labels(catalog, events, clicked):
    invalid = events.copy()
    invalid["clicked"] = invalid["clicked"].astype(object)
    invalid.loc[invalid.index[0], "clicked"] = clicked

    with pytest.raises(ValueError, match="clicked values"):
        build_training_frame(catalog, invalid, Featurizer())


def test_training_rejects_missing_event_columns(catalog, events):
    with pytest.raises(ValueError, match="missing required column.*prior_clicks"):
        build_training_frame(catalog, events.drop(columns="prior_clicks"), Featurizer())
