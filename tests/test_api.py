import json
import threading
import time

import pandas as pd
import pytest

BASE = {"preferred_category": 1, "tier": 1}


def post(client, path, payload):
    return client.post(path, data=json.dumps(payload), content_type="application/json")


def test_healthz(client):
    assert client.get("/healthz").status_code == 200


def test_constraints_are_advertised(client):
    body = client.get("/constraints").get_json()
    assert set(body["constraints"]) == {"open", "quota", "coverage"}


def test_slate_returns_four_items(client):
    response = post(client, "/slate", {**BASE, "seed": 1})
    assert response.status_code == 200, response.data
    body = response.get_json()
    assert len(body["slate"]) == 4
    assert body["constraint"] in {"open", "quota", "coverage"}


def test_slate_rejects_missing_fields(client):
    response = post(client, "/slate", {"tier": 1})
    assert response.status_code == 400
    assert "preferred_category" in response.get_json()["message"]


def test_slate_rejects_unknown_fields(client):
    """A silently-ignored typo looks like the server ignored a preference."""
    response = post(client, "/slate", {**BASE, "prefered_category": 2})
    assert response.status_code == 400
    assert "prefered_category" in response.get_json()["message"]


def test_slate_rejects_unknown_constraint(client):
    response = post(client, "/slate", {**BASE, "constraint": "nope"})
    assert response.status_code == 400


@pytest.mark.parametrize("payload", [None, [], 1, "request", True])
def test_slate_rejects_non_object_json(client, payload):
    response = post(client, "/slate", payload)
    assert response.status_code == 400
    assert "JSON object" in response.get_json()["message"]


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("preferred_category", "1"),
        ("preferred_category", 1.5),
        ("preferred_category", True),
        ("tier", None),
        ("tier", 1.5),
        ("seen", "1,2"),
        ("seen", [1, None]),
        ("clicked", {"item_id": 1}),
        ("clicked", [True]),
        ("location", False),
        ("location", "1"),
        ("constraint", []),
        ("seed", -1),
        ("seed", 1.5),
        ("seed", True),
    ],
)
def test_slate_rejects_invalid_field_types_and_values(client, field, value):
    payload = {**BASE, field: value}
    response = post(client, "/slate", payload)

    assert response.status_code == 400
    assert field in response.get_json()["message"]


def test_slate_accepts_valid_empty_and_null_optional_fields(client):
    response = post(
        client,
        "/slate",
        {
            **BASE,
            "seen": [],
            "clicked": [],
            "location": None,
            "constraint": None,
            "seed": 0,
        },
    )
    assert response.status_code == 200


def test_malformed_json_is_a_400(client):
    response = client.post("/slate", data="{not json", content_type="application/json")
    assert response.status_code == 400


def test_non_json_content_type_is_a_400(client):
    response = client.post("/slate", data=json.dumps(BASE), content_type="text/plain")
    assert response.status_code == 400


def test_insufficient_eligible_candidates_are_a_400():
    from slate.api import create_app
    from slate.recommender import SlateBuilder
    from slate.scoring import PopularityScorer

    catalog = pd.DataFrame(
        {
            "item_id": [1, 2, 3, 4, 5],
            "category": [1, 1, 1, 2, 2],
            "tier": [1, 2, 1, 2, 1],
            "popularity": [0.9, 0.8, 0.7, 0.6, 0.5],
        }
    )
    app = create_app(SlateBuilder(catalog, PopularityScorer()))
    response = post(
        app.test_client(),
        "/slate",
        {**BASE, "clicked": [1, 2], "constraint": "open", "seed": 1},
    )

    assert response.status_code == 400
    assert "Only 3 eligible" in response.get_json()["message"]


def test_internal_value_error_is_a_generic_500(catalog, caplog):
    from slate.api import create_app
    from slate.recommender import SlateBuilder

    class BrokenScorer:
        def score(self, catalog, request):
            raise ValueError("private scorer implementation detail")

    app = create_app(SlateBuilder(catalog, BrokenScorer()))
    response = post(app.test_client(), "/slate", BASE)
    body = response.get_json()

    assert response.status_code == 500
    assert body["message"] == "Internal error."
    assert body["detail"] == {"type": "InternalError"}
    assert "private scorer implementation detail" not in response.get_data(as_text=True)
    assert "ValueError" not in response.get_data(as_text=True)
    assert any(
        record.exc_info
        and str(record.exc_info[1]) == "private scorer implementation detail"
        for record in caplog.records
    )


def test_incomplete_scorer_output_is_a_generic_500_not_a_short_success(catalog):
    from slate.api import create_app
    from slate.recommender import SlateBuilder

    class IncompleteScorer:
        def score(self, catalog, request):
            return pd.DataFrame(
                {
                    "item_id": catalog["item_id"].iloc[:-1],
                    "score": 0.0,
                }
            )

    app = create_app(SlateBuilder(catalog, IncompleteScorer()))
    response = post(app.test_client(), "/slate", BASE)

    assert response.status_code == 500
    assert response.get_json()["message"] == "Internal error."
    assert response.get_json()["detail"] == {"type": "InternalError"}
    assert "cover exactly" not in response.get_data(as_text=True)
    assert "slate" not in response.get_json()


def test_unknown_route_is_a_json_404(client):
    response = client.get("/nope")
    assert response.status_code == 404
    assert response.get_json()["status"] == 404


def test_wrong_method_is_a_json_405(client):
    """Every framework error keeps its own status code."""
    response = client.get("/slate")
    assert response.status_code == 405
    assert response.get_json()["status"] == 405


def test_train_is_not_configured_by_default(client):
    assert post(client, "/train", {}).status_code == 404


@pytest.mark.parametrize("payload", [None, [], 1, "request", True])
def test_train_rejects_non_object_json(client, payload):
    assert post(client, "/train", payload).status_code == 400


def test_train_rejects_malformed_json(client):
    response = client.post("/train", data="{not json", content_type="application/json")
    assert response.status_code == 400


def test_train_returns_202_and_a_job(client, builder):
    from slate.api import create_app

    app = create_app(builder=builder)
    app.config["TRAIN_RUNNER"] = lambda **kw: {"auc": 0.9}
    test_client = app.test_client()

    response = post(test_client, "/train", {"dataset": "demo"})
    assert response.status_code == 202
    body = response.get_json()
    assert body["poll"] == f"/train/{body['job_id']}"

    for _ in range(500):
        status = test_client.get(body["poll"]).get_json()
        if status["status"] in ("succeeded", "failed"):
            break
        time.sleep(0.01)
    assert status["status"] == "succeeded"
    assert status["result"] == {"auc": 0.9}


def test_train_failure_status_does_not_expose_exception(builder):
    from slate.api import create_app

    def fail(**kwargs):
        raise RuntimeError("private training failure detail")

    app = create_app(builder=builder)
    app.config["TRAIN_RUNNER"] = fail
    test_client = app.test_client()

    accepted = post(test_client, "/train", {"dataset": "demo"}).get_json()
    for _ in range(500):
        response = test_client.get(accepted["poll"])
        status = response.get_json()
        if status["status"] == "failed":
            break
        time.sleep(0.01)

    assert status["status"] == "failed"
    assert status["error"] == "Job failed. See server logs for details."
    assert "private training failure detail" not in response.get_data(as_text=True)


def test_concurrent_train_conflicts_with_409(client, builder):
    from slate.api import create_app

    release = threading.Event()
    app = create_app(builder=builder)
    app.config["TRAIN_RUNNER"] = lambda **kw: release.wait(5)
    test_client = app.test_client()
    try:
        assert post(test_client, "/train", {"dataset": "d"}).status_code == 202
        second = post(test_client, "/train", {"dataset": "d"})
        assert second.status_code == 409
        assert "already in progress" in second.get_json()["message"]
    finally:
        release.set()


def test_unknown_job_is_404(client, builder):
    from slate.api import create_app

    app = create_app(builder=builder)
    app.config["TRAIN_RUNNER"] = lambda **kw: None
    assert app.test_client().get("/train/deadbeef").status_code == 404


@pytest.mark.parametrize("constraint", ["open", "quota", "coverage"])
def test_each_constraint_over_http(client, constraint):
    response = post(client, "/slate", {**BASE, "constraint": constraint, "seed": 2})
    assert response.status_code == 200
    assert response.get_json()["constraint"] == constraint


def test_quota_has_exact_composition_over_http(client):
    response = post(client, "/slate", {**BASE, "constraint": "quota", "seed": 2})
    slate = response.get_json()["slate"]

    assert response.status_code == 200
    assert sum(row["category"] == BASE["preferred_category"] for row in slate) == 3


def test_coverage_has_exact_composition_over_http(client):
    response = post(client, "/slate", {**BASE, "constraint": "coverage", "seed": 2})
    slate = response.get_json()["slate"]
    cells = {(row["category"] == BASE["preferred_category"], row["tier"]) for row in slate}

    assert response.status_code == 200
    assert cells == {(True, 1), (True, 2), (False, 1), (False, 2)}


def test_non_finite_catalog_detail_is_strict_json_null():
    from slate.api import create_app
    from slate.recommender import SlateBuilder
    from slate.scoring import PopularityScorer

    catalog = pd.DataFrame(
        {
            "item_id": [1, 2, 3, 4],
            "title": ["One", "Two", "Three", "Four"],
            "category": [1, 1, 2, 2],
            "tier": [1, 2, 1, 2],
            "popularity": [0.1, 0.2, 0.3, 0.4],
            "summary": ["one", "two", "three", "four"],
            "cost": [float("nan"), float("inf"), float("-inf"), 40.0],
            "duration": [1.0, 2.0, 3.0, 4.0],
        }
    )
    app = create_app(SlateBuilder(catalog, PopularityScorer()))
    response = post(app.test_client(), "/slate", {**BASE, "constraint": "open", "seed": 2})

    def reject_nonstandard_constant(value):
        raise AssertionError(f"Non-standard JSON constant: {value}")

    assert response.status_code == 200
    body = json.loads(
        response.get_data(as_text=True),
        parse_constant=reject_nonstandard_constant,
    )
    by_id = {row["item_id"]: row for row in body["slate"]}
    assert [by_id[item_id]["cost"] for item_id in (1, 2, 3)] == [None, None, None]


def test_repeated_requests_are_stable(client):
    for seed in range(30):
        assert post(client, "/slate", {**BASE, "seed": seed}).status_code == 200
