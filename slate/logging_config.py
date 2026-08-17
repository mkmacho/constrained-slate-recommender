"""
Logging setup.

Configured once at import, from the environment. Per-call configuration is
deliberately not offered: ``logging.basicConfig`` is a no-op after the first
call, so an API that appears to accept a level or a path per logger silently
ignores whichever call came second.
"""

import logging
import os
import sys


def _configure() -> None:
    handlers: list[logging.Handler] = [logging.StreamHandler(sys.stderr)]

    log_file = os.getenv("SLATE_LOG_FILE")
    if log_file:
        try:
            handlers.append(logging.FileHandler(log_file, mode="a"))
        except OSError as exc:  # pragma: no cover - depends on the filesystem
            print(
                f"Could not open {log_file} ({exc}); logging to stderr only.",
                file=sys.stderr,
            )

    logging.basicConfig(
        level=os.getenv("SLATE_LOG_LEVEL", "INFO").upper(),
        format="%(asctime)s %(name)-24s %(levelname)-8s %(message)s",
        handlers=handlers,
    )


_configure()


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
