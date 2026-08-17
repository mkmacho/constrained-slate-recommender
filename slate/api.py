"""
HTTP interface.

Error handling is uniform: every failure — framework or application — comes
back as the same JSON envelope carrying its own status code. Getting that wrong
is easy and expensive; a handler that collapses every error onto one code makes
a client unable to tell "you sent bad input" from "we broke".
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path

from flask import Flask, jsonify, make_response, request
from werkzeug.exceptions import HTTPException, NotFound

from slate.constraints import CONSTRAINTS
from slate.features import Featurizer
from slate.jobs import JobConflict, JobRegistry
from slate.logging_config import get_logger
from slate.recommender import Request, RequestError, SlateBuilder
from slate.scoring import ModelScorer, PopularityScorer
from slate.storage import get_store

logger = get_logger(__name__)

CATALOG_TABLE = os.getenv("SLATE_CATALOG", "catalog")


def envelope(message: str, status: int, detail: dict | None = None):
    return make_response(
        jsonify({"message": message, "status": status, "detail": detail or {}}),
        status,
    )


def _json_object() -> dict:
    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        raise RequestError("Request body must be a JSON object.")
    return payload


def _integer(value: object, field_name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise RequestError(f"Field {field_name!r} must be an integer.")
    return value


def _item_ids(value: object, field_name: str) -> list[int]:
    if not isinstance(value, list):
        raise RequestError(f"Field {field_name!r} must be a JSON array of integers.")
    return [_integer(item, f"{field_name}[{index}]") for index, item in enumerate(value)]


def _slate_request(payload: dict) -> Request:
    known = {field.name for field in dataclasses.fields(Request)}
    unknown = set(payload) - known
    if unknown:
        # Reject rather than ignore: a misspelled field that is silently
        # dropped looks like the server ignored a preference.
        raise RequestError(
            f"Unknown field(s): {sorted(unknown)}. Expected: {sorted(known)}"
        )

    missing = {"preferred_category", "tier"} - set(payload)
    if missing:
        raise RequestError(f"Missing required field(s): {sorted(missing)}")

    preferred_category = _integer(payload["preferred_category"], "preferred_category")
    tier = _integer(payload["tier"], "tier")
    seen = _item_ids(payload.get("seen", []), "seen")
    clicked = _item_ids(payload.get("clicked", []), "clicked")

    location_value = payload.get("location")
    location = None if location_value is None else _integer(location_value, "location")

    constraint_value = payload.get("constraint")
    if constraint_value is not None and not isinstance(constraint_value, str):
        raise RequestError(
            "Field 'constraint' must be a string or null; "
            f"expected one of {sorted(CONSTRAINTS)}."
        )
    if constraint_value is not None and constraint_value not in CONSTRAINTS:
        raise RequestError(
            f"Unknown constraint {constraint_value!r}; "
            f"expected one of {sorted(CONSTRAINTS)}"
        )

    seed_value = payload.get("seed")
    if seed_value is not None and (
        isinstance(seed_value, bool) or not isinstance(seed_value, int) or seed_value < 0
    ):
        raise RequestError("Field 'seed' must be a non-negative integer or null.")

    return Request(
        preferred_category=preferred_category,
        tier=tier,
        seen=seen,
        clicked=clicked,
        location=location,
        constraint=constraint_value,
        seed=seed_value,
    )


def build_scorer(store, featurizer):
    """
    Prefer a trained model; fall back to popularity.

    A missing or unreadable artifact must not take the endpoint down — it
    should cost slate quality and say so loudly in the logs.
    """
    model_name = os.getenv("SLATE_MODEL")
    if not model_name:
        logger.info("SLATE_MODEL unset; scoring by popularity.")
        return PopularityScorer()
    try:
        model_path = Path(store.load_artifact(f"{model_name}.model"))
        schema_path = Path(store.load_artifact(f"{model_name}.schema"))
        return ModelScorer.load(model_path, schema_path, featurizer)
    except Exception:
        logger.exception("Could not load model %r; falling back to popularity.", model_name)
        return PopularityScorer()


def create_app(builder: SlateBuilder | None = None) -> Flask:
    app = Flask(__name__)
    jobs = JobRegistry()

    if builder is None:
        store = get_store()
        featurizer = Featurizer()
        catalog = store.load_table(CATALOG_TABLE)
        builder = SlateBuilder(catalog, build_scorer(store, featurizer))
        app.config["STORE"] = store
        app.config["FEATURIZER"] = featurizer

    app.config["BUILDER"] = builder
    app.config["JOBS"] = jobs

    @app.errorhandler(HTTPException)
    def on_http_error(exc: HTTPException):
        return envelope(
            exc.description or str(exc), exc.code or 500, {"type": type(exc).__name__}
        )

    @app.errorhandler(JobConflict)
    def on_conflict(exc: JobConflict):
        # An expected refusal: no traceback, and not logged as a server fault.
        logger.info("Rejected as conflicting: %s", exc)
        return envelope(str(exc), exc.status_code, {"type": "JobConflict"})

    @app.errorhandler(RequestError)
    def on_bad_request(exc: RequestError):
        logger.info("Rejected as invalid: %s", exc)
        return envelope(str(exc), 400, {"type": "RequestError"})

    @app.errorhandler(Exception)
    def on_unexpected(exc: Exception):
        logger.exception("Unhandled error")
        return envelope("Internal error.", 500, {"type": "InternalError"})

    @app.get("/healthz")
    def healthz():
        return jsonify({"status": "ok"})

    @app.get("/constraints")
    def constraints():
        return jsonify({"constraints": sorted(CONSTRAINTS)})

    @app.post("/slate")
    def slate():
        result = app.config["BUILDER"].build(_slate_request(_json_object()))
        return jsonify(result)

    @app.post("/train")
    def train():
        """Kick off training; returns 202 with a job id rather than blocking."""
        payload = _json_object()
        key = str(payload.get("dataset", "default"))
        runner = app.config.get("TRAIN_RUNNER")
        if runner is None:
            raise NotFound("Training is not configured on this instance.")

        job = jobs.start(key, runner, **payload)
        return make_response(
            jsonify(
                {
                    "job_id": job["job_id"],
                    "status": job["status"],
                    "poll": f"/train/{job['job_id']}",
                }
            ),
            202,
        )

    @app.get("/train/<job_id>")
    def train_status(job_id: str):
        job = jobs.get(job_id)
        if job is None:
            raise NotFound(
                f"No job {job_id!r} in this process. With more than one replica "
                "the job may belong to another instance."
            )
        return jsonify(job)

    return app


app = None  # built lazily by the WSGI entrypoint below


def wsgi():  # pragma: no cover - exercised by the container, not the tests
    global app
    if app is None:
        app = create_app()
    return app
