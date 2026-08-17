import numpy as np
import pandas as pd
import pytest

from slate.metrics import (
    ndcg,
    pointwise_metrics,
    reciprocal_rank,
    slate_metrics,
    top_1,
)


def slate(scores, clicks, items=None):
    n = len(scores)
    return pd.DataFrame(
        {
            "user_id": [1] * n,
            "slate_id": ["1-1"] * n,
            "item_id": items if items is not None else list(range(1, n + 1)),
            "score": scores,
            "clicked": clicks,
        }
    )


@pytest.mark.parametrize(
    "scores,clicks,expected",
    [
        ([4, 3, 2, 1], [True, False, False, False], 1.0),  # click ranked first
        ([4, 3, 2, 1], [False, True, False, False], 0.5),  # second
        ([4, 3, 2, 1], [False, False, True, False], 1 / 3),
        ([4, 3, 2, 1], [False, False, False, True], 0.25),  # last
    ],
)
def test_reciprocal_rank_tracks_position(scores, clicks, expected):
    assert reciprocal_rank(
        slate(scores, clicks), "score", "clicked", "item_id"
    ) == pytest.approx(expected)


def test_reciprocal_rank_is_none_without_a_click():
    assert (
        reciprocal_rank(slate([4, 3], [False, False]), "score", "clicked", "item_id")
        is None
    )


def test_top_1_rewards_only_the_first_position():
    assert top_1(slate([4, 3], [True, False]), "score", "clicked", "item_id") == 1.0
    assert top_1(slate([4, 3], [False, True]), "score", "clicked", "item_id") == 0.0


def test_ndcg_is_one_when_the_click_is_ranked_first():
    assert ndcg(
        slate([4, 3, 2, 1], [True, False, False, False]), "score", "clicked", "item_id"
    ) == pytest.approx(1.0)


def test_ndcg_decays_with_position():
    values = [
        ndcg(slate([4, 3, 2, 1], [c == i for c in range(4)]), "score", "clicked", "item_id")
        for i in range(4)
    ]
    assert values == sorted(values, reverse=True)


def test_ndcg_separates_second_from_last_where_top_1_cannot():
    second = slate([4, 3, 2, 1], [False, True, False, False])
    last = slate([4, 3, 2, 1], [False, False, False, True])
    assert top_1(second, "score", "clicked", "item_id") == top_1(
        last, "score", "clicked", "item_id"
    )
    assert ndcg(second, "score", "clicked", "item_id") > ndcg(
        last, "score", "clicked", "item_id"
    )


def test_ties_break_deterministically_by_item_id():
    """A metric whose value depends on row order cannot be reproduced."""
    scores, clicks = [1.0, 1.0, 1.0, 1.0], [False, False, True, False]
    forward = slate(scores, clicks, items=[1, 2, 3, 4])
    shuffled = forward.iloc[[3, 1, 0, 2]].reset_index(drop=True)
    assert reciprocal_rank(forward, "score", "clicked", "item_id") == reciprocal_rank(
        shuffled, "score", "clicked", "item_id"
    )


def test_slate_metrics_averages_over_slates():
    first = slate([4, 3], [True, False])
    second = slate([4, 3], [False, True])
    second["slate_id"] = "1-2"
    result = slate_metrics(pd.concat([first, second], ignore_index=True))
    assert result["mrr"] == pytest.approx(0.75)  # (1.0 + 0.5) / 2
    assert result["top_1"] == pytest.approx(0.5)
    assert result["slates"] == 2


def test_slate_metrics_excludes_slates_without_a_click():
    clicked = slate([4, 3], [True, False])
    empty = slate([4, 3], [False, False])
    empty["slate_id"] = "1-2"
    result = slate_metrics(pd.concat([clicked, empty], ignore_index=True))
    assert result["slates"] == 2
    assert result["slates_with_click"] == 1
    assert result["mrr"] == pytest.approx(1.0)


def test_slate_metrics_rejects_missing_columns():
    with pytest.raises(ValueError, match="missing column"):
        slate_metrics(pd.DataFrame({"user_id": [1]}))


def test_slate_metrics_rejects_data_with_no_clicks_at_all():
    with pytest.raises(ValueError, match="nothing to evaluate"):
        slate_metrics(slate([4, 3], [False, False]))


def test_pointwise_metrics_agree_with_a_known_case():
    result = pointwise_metrics([False, False, True, True], [0.1, 0.2, 0.8, 0.9])
    assert result["auc"] == pytest.approx(1.0)


def test_pointwise_metrics_reject_a_single_class():
    with pytest.raises(ValueError, match="single class"):
        pointwise_metrics([True, True], [0.1, 0.2])


def test_perfect_and_worst_rankings_bound_the_metrics():
    perfect = slate([4, 3, 2, 1], [True, False, False, False])
    worst = slate([4, 3, 2, 1], [False, False, False, True])
    best = slate_metrics(perfect)
    poor = slate_metrics(worst)
    assert best["mrr"] == 1.0 and best["ndcg"] == pytest.approx(1.0)
    assert poor["mrr"] == 0.25 and poor["ndcg"] < 0.6


def test_metrics_are_invariant_to_a_constant_score_shift():
    base = slate([4.0, 3.0, 2.0, 1.0], [False, True, False, False])
    shifted = base.copy()
    shifted["score"] = shifted["score"] + 1000.0
    assert slate_metrics(base) == slate_metrics(shifted)


def test_random_scores_land_near_the_chance_baseline():
    """With 4 items and one click, MRR by chance is ~0.52."""
    rng = np.random.default_rng(0)
    frames = []
    for i in range(600):
        clicks = [False] * 4
        clicks[int(rng.integers(0, 4))] = True
        frame = slate(list(rng.normal(size=4)), clicks)
        frame["slate_id"] = f"1-{i}"
        frames.append(frame)
    mrr = slate_metrics(pd.concat(frames, ignore_index=True))["mrr"]
    expected = np.mean([1, 1 / 2, 1 / 3, 1 / 4])
    assert mrr == pytest.approx(expected, abs=0.05)
