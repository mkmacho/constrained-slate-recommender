"""
In-process background jobs.

Deliberately small, and deliberately honest about its limits:

* Jobs live in this process's memory, so a status lookup only works against the
  process that started the job. Run a single worker per container and the
  guarantee holds inside a container; run several replicas and it does not.
* Nothing is persisted. A restart forgets running jobs.
* This is the right size for "kick off a training run from a console". It is
  not a distributed queue, and pretending otherwise by adding a file-backed
  store buys nothing — a container-local file is exactly as visible to another
  pod as a dict is.

For scheduled work, run the CLI entrypoint as a scheduled job instead.
"""

from __future__ import annotations

from collections.abc import Callable
from datetime import UTC, datetime
from threading import RLock, Thread
from uuid import uuid4

from slate.logging_config import get_logger

logger = get_logger(__name__)

PENDING, RUNNING, SUCCEEDED, FAILED = "pending", "running", "succeeded", "failed"
ACTIVE = (PENDING, RUNNING)
PUBLIC_FAILURE = "Job failed. See server logs for details."


class JobConflict(Exception):
    """Work is already in flight for this key. Rendered as HTTP 409."""

    status_code = 409


def _now() -> str:
    return datetime.now(UTC).isoformat()


class JobRegistry:
    def __init__(self):
        self._lock = RLock()
        self._jobs: dict[str, dict] = {}
        self._active: dict[str, str] = {}

    def start(self, key: str, target: Callable, **kwargs) -> dict:
        """
        Run ``target(**kwargs)`` on a background thread, single-flighted on
        ``key``. Returns the accepted job record.
        """
        with self._lock:
            self._raise_if_busy(key)
            job_id = uuid4().hex
            self._jobs[job_id] = {
                "job_id": job_id,
                "key": key,
                "status": PENDING,
                "submitted_at": _now(),
                "started_at": None,
                "finished_at": None,
                "result": None,
                "error": None,
            }
            self._active[key] = job_id
            # Snapshot before the thread starts: a fast job could otherwise
            # finish first and make the accepted status nondeterministic.
            accepted = dict(self._jobs[job_id])

        Thread(
            target=self._run, args=(job_id, target, kwargs), name=f"job-{key}", daemon=True
        ).start()
        return accepted

    def _raise_if_busy(self, key: str) -> None:
        """Caller holds the lock."""
        active = self._active.get(key)
        if active and self._jobs[active]["status"] in ACTIVE:
            raise JobConflict(f"Work is already in progress for {key!r} (job {active}).")

    def check_available(self, key: str) -> None:
        """
        Raise if ``key`` is busy. For endpoints that touch the same files a job
        writes and so must not interleave with it.
        """
        with self._lock:
            self._raise_if_busy(key)

    def _run(self, job_id: str, target: Callable, kwargs: dict) -> None:
        with self._lock:
            self._jobs[job_id].update(status=RUNNING, started_at=_now())
            key = self._jobs[job_id]["key"]
        logger.info("Job %s (%s) started.", job_id, key)
        try:
            result = target(**kwargs)
        except Exception:
            logger.exception("Job %s (%s) failed.", job_id, key)
            with self._lock:
                self._jobs[job_id].update(
                    status=FAILED, finished_at=_now(), error=PUBLIC_FAILURE
                )
        else:
            logger.info("Job %s (%s) succeeded.", job_id, key)
            with self._lock:
                self._jobs[job_id].update(
                    status=SUCCEEDED, finished_at=_now(), result=result
                )
        finally:
            with self._lock:
                if self._active.get(key) == job_id:
                    del self._active[key]

    def get(self, job_id: str) -> dict | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return dict(job) if job else None

    def list(self) -> list[dict]:
        with self._lock:
            return [dict(job) for job in self._jobs.values()]
