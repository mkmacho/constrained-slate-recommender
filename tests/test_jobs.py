import threading
import time

import pytest

from slate.jobs import JobConflict, JobRegistry


def wait_for(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


def test_accepted_job_is_reported_as_pending():
    """A fast job must not make the accepted status nondeterministic."""
    registry = JobRegistry()
    assert registry.start("a", lambda: "done")["status"] == "pending"


def test_job_runs_and_records_its_result():
    registry = JobRegistry()
    job = registry.start("a", lambda value: {"n": value}, value=3)
    assert wait_for(lambda: registry.get(job["job_id"])["status"] == "succeeded")
    finished = registry.get(job["job_id"])
    assert finished["result"] == {"n": 3}
    assert finished["error"] is None


def test_failure_is_logged_but_public_record_is_generic(caplog):
    registry = JobRegistry()

    def explode():
        raise RuntimeError("no data")

    job = registry.start("a", explode)
    assert wait_for(lambda: registry.get(job["job_id"])["status"] == "failed")
    finished = registry.get(job["job_id"])

    assert finished["error"] == "Job failed. See server logs for details."
    assert "no data" not in finished["error"]
    assert any(
        record.exc_info and str(record.exc_info[1]) == "no data"
        for record in caplog.records
    )


def test_same_key_conflicts_while_running():
    registry = JobRegistry()
    release = threading.Event()
    registry.start("a", release.wait)
    try:
        with pytest.raises(JobConflict):
            registry.start("a", lambda: None)
    finally:
        release.set()


def test_different_keys_run_concurrently():
    registry = JobRegistry()
    release = threading.Event()
    registry.start("a", release.wait)
    try:
        other = registry.start("b", lambda: "ok")
        assert wait_for(lambda: registry.get(other["job_id"])["status"] == "succeeded")
    finally:
        release.set()


@pytest.mark.parametrize("outcome", ["success", "failure"])
def test_key_is_released_when_the_job_ends(outcome):
    registry = JobRegistry()

    def body():
        if outcome == "failure":
            raise ValueError("boom")
        return "fine"

    first = registry.start("a", body)
    assert wait_for(
        lambda: registry.get(first["job_id"])["status"] in ("succeeded", "failed")
    )
    registry.start("a", lambda: None)  # must not raise


def test_check_available_reflects_running_work():
    registry = JobRegistry()
    release = threading.Event()
    registry.start("a", release.wait)
    try:
        with pytest.raises(JobConflict):
            registry.check_available("a")
        registry.check_available("b")
    finally:
        release.set()


def test_conflict_carries_a_409():
    assert JobConflict.status_code == 409


def test_unknown_job_is_none():
    assert JobRegistry().get("nope") is None


def test_records_are_copies():
    registry = JobRegistry()
    job = registry.start("a", lambda: None)
    job["status"] = "tampered"
    assert registry.get(job["job_id"])["status"] != "tampered"
