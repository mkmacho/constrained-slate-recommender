"""
Reproducible experiments behind the three claims the README makes.

Each experiment is one measurement: the same data and estimator, with one
declared dimension changed. When fold construction is not itself the treatment,
both arms reuse the same materialized folds. The point is to show the *size* of
each effect rather than assert that it exists — including when the honest answer
is "smaller than you would expect", which is the outcome for one of the three.

Everything is seeded, so two runs print identical numbers. That is not a stylistic
preference: an experiment whose result moves between runs cannot be used to
attribute a difference to the thing that was changed.

This module holds only what the three experiments share — the generated dataset,
the estimator, and the printing helpers.
"""

from __future__ import annotations

import textwrap
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd
from sklearn.base import clone

from slate.cli import build_training_frame
from slate.features import Featurizer
from slate.metrics import compare
from slate.synth import make_catalog, make_events
from slate.training import MODELS

CATALOG_SEED = 0
EVENTS_SEED = 1
N_USERS = 400
SLATES_PER_USER = 4
N_SPLITS = 5

#: Columns carried alongside the model matrix so a slate can be reassembled.
KEY_COLUMNS = ["user_id", "slate_id", "item_id", "clicked"]

WIDTH = 88


@dataclass(frozen=True)
class Dataset:
    """
    A generated interaction log plus the model matrix built from it.

    ``keys`` is row-aligned with ``features``: ``features`` alone cannot be
    grouped back into slates, because the featurizer emits model columns only.
    Treat every field as read-only — instances are cached and shared between
    experiments.
    """

    catalog: pd.DataFrame
    events: pd.DataFrame
    features: pd.DataFrame
    labels: np.ndarray
    groups: np.ndarray
    keys: pd.DataFrame

    @property
    def n_rows(self) -> int:
        return len(self.features)

    @property
    def n_slates(self) -> int:
        return int(self.keys.groupby(["user_id", "slate_id"], sort=False).ngroups)

    @property
    def n_users(self) -> int:
        return int(self.keys["user_id"].nunique())

    @property
    def positive_rate(self) -> float:
        return float(self.labels.mean())


@lru_cache(maxsize=4)
def load_dataset(n_users: int = N_USERS, slates_per_user: int = SLATES_PER_USER) -> Dataset:
    """
    Generate a log and featurize it exactly as training does.

    Cached, because featurizing is the slow part and ``run_all`` would otherwise
    pay for it three times over.
    """
    catalog = make_catalog(seed=CATALOG_SEED)
    events = make_events(
        catalog, n_users=n_users, slates_per_user=slates_per_user, seed=EVENTS_SEED
    )
    features, labels, groups = build_training_frame(catalog, events, Featurizer())

    # build_training_frame drops the identifiers, so rebuild them by repeating its
    # iteration order — then verify rather than trust: a silent misalignment here
    # would attach every score to the wrong slate and still produce plausible
    # numbers.
    keys = pd.concat(
        [
            rows[KEY_COLUMNS]
            for _, rows in events.groupby(["user_id", "slate_id"], sort=False)
        ],
        ignore_index=True,
    )
    if len(keys) != len(features):
        raise RuntimeError("Key frame and feature matrix have different lengths.")
    if not np.array_equal(keys["clicked"].to_numpy().astype(bool), labels):
        raise RuntimeError("Key frame is not aligned with the training labels.")
    if not np.array_equal(keys["user_id"].to_numpy(), groups):
        raise RuntimeError("Key frame is not aligned with the training groups.")

    return Dataset(
        catalog=catalog,
        events=events,
        features=features,
        labels=labels,
        groups=groups,
        keys=keys,
    )


def estimator():
    """
    A fresh copy of the project's own logistic configuration.

    Cloned from ``slate.training.MODELS`` rather than re-specified here, so the
    experiments cannot quietly drift from the model the service ships.
    """
    return clone(MODELS["logistic"][0])


def section(title: str) -> None:
    print()
    print("=" * WIDTH)
    print(title)
    print("=" * WIDTH)


def paragraph(text: str) -> None:
    """
    Print prose wrapped to the table width.

    Blank lines in the source split paragraphs. Each block opens with a blank
    line and closes without one, so callers control what follows.
    """
    for block in textwrap.dedent(text).strip().split("\n\n"):
        print()
        print(textwrap.fill(" ".join(block.split()), WIDTH))


def table(rows: list[dict], keys: list[str], title: str = "") -> None:
    """Print a comparison table, rendered by the shared metrics helper."""
    print()
    print(compare(rows, keys, title))


def num(value: float, places: int = 4) -> str:
    return f"{value:.{places}f}"


def signed(value: float, places: int = 4) -> str:
    return f"{value:+.{places}f}"
