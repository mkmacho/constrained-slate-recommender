"""
Model training.

Three properties are non-negotiable here, because each one silently inflates a
score when it is missing:

1. Preprocessing is fit inside each CV fold, never on the full dataset. A
   scaler fit on all rows has already seen the validation set.
2. Folds are split by user, not by row. Interaction logs have many rows per
   user; a row-wise split puts the same person on both sides and measures
   memorisation.
3. Every stochastic step is seeded, so a reported number can be reproduced.

The label is per-item ("was this item clicked"), matching what the serving path
ranks. A per-slate label ("did this slate get any click") is available for
comparison but marks every item of a clicked slate positive, which trains the
model to predict engagement rather than choice.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from pickle import dump as pickle_dump
from tempfile import TemporaryDirectory

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, GroupKFold, GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from slate.logging_config import get_logger

logger = get_logger(__name__)

RANDOM_STATE = 20240115

MODELS = {
    "logistic": (
        LogisticRegression(
            random_state=RANDOM_STATE, class_weight="balanced", max_iter=2000
        ),
        {"classifier__C": [0.01, 0.1, 1.0, 10.0]},
    ),
    "forest": (
        RandomForestClassifier(random_state=RANDOM_STATE, class_weight="balanced"),
        {"classifier__n_estimators": [200], "classifier__max_depth": [4, 8, None]},
    ),
    "boosting": (
        GradientBoostingClassifier(random_state=RANDOM_STATE),
        {"classifier__n_estimators": [100, 300], "classifier__max_depth": [2, 3]},
    ),
}


@dataclass
class TrainingResult:
    name: str
    target: str
    # ``auc`` is the untouched grouped-holdout AUC used by the publication
    # gate. Keep the short name in the CLI JSON, but record the inner score
    # separately so the two estimands cannot be confused.
    auc: float
    selection_auc: float
    holdout_average_precision: float
    holdout_rows: int
    development_rows: int
    params: dict
    model_path: str
    schema_path: str
    n_rows: int
    positive_rate: float


def build_pipeline(estimator) -> Pipeline:
    """Preprocessing + estimator as one object, so CV fits the whole thing."""
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="mean")),
            ("scale", StandardScaler()),
            ("classifier", estimator),
        ]
    )


def _validated_groups(groups, n_rows: int | None = None) -> np.ndarray:
    """Return a one-dimensional, non-null group vector with at least two groups."""
    if groups is None:
        raise ValueError(
            "User groups are required: row-wise validation would mix a user's "
            "interactions across training and evaluation."
        )
    vector = np.asarray(groups)
    if vector.ndim != 1:
        raise ValueError("User groups must be a one-dimensional vector.")
    if n_rows is not None and len(vector) != n_rows:
        raise ValueError("Features, labels, and user groups must have the same length.")
    if pd.isna(vector).any():
        raise ValueError("User groups must not contain null values.")
    if len(pd.unique(vector)) < 2:
        raise ValueError("At least two user groups are required for grouped validation.")
    return vector


def make_cv(groups, n_splits: int = 5) -> GroupKFold:
    """Return grouped folds, reducing the fold count rather than splitting rows."""
    vector = _validated_groups(groups)
    if n_splits < 2:
        raise ValueError("Grouped cross-validation needs at least two folds.")
    n_groups = len(pd.unique(vector))
    actual_splits = min(n_splits, n_groups)
    logger.info("Splitting by group into %d folds over %d groups.", actual_splits, n_groups)
    return GroupKFold(n_splits=actual_splits)


def _group_holdout_indices(
    features: pd.DataFrame,
    labels: np.ndarray,
    groups: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Make one deterministic outer split whose users never enter selection."""
    n_groups = len(pd.unique(groups))
    if n_groups < 3:
        raise ValueError(
            "At least three user groups are required: one or more for the "
            "holdout and at least two for grouped model selection."
        )
    development, holdout = next(
        GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE).split(
            features, labels, groups
        )
    )
    for name, values in (
        ("development", labels[development]),
        ("holdout", labels[holdout]),
    ):
        if len(np.unique(values)) < 2:
            raise ValueError(
                f"The deterministic grouped {name} split contains a single class; "
                "collect more users before training."
            )
    return development, holdout


def label_per_slate(events: pd.DataFrame) -> pd.Series:
    """
    Alternative target: every item of a slate that drew any click is positive.

    Provided for comparison. It inflates the positive rate roughly by the slate
    size and makes the target constant within a slate, so within-slate feature
    variation carries no signal at all.
    """
    return events.groupby(["user_id", "slate_id"])["clicked"].transform("max")


def _publish_winner(model, schema: dict, model_path: Path, schema_path: Path) -> None:
    """Stage both artifacts, then publish each by atomic replace with rollback."""
    with TemporaryDirectory(prefix=".slate-training-", dir=model_path.parent) as staging:
        staging_dir = Path(staging)
        staged_model = staging_dir / model_path.name
        staged_schema = staging_dir / schema_path.name

        with staged_model.open("wb") as fh:
            pickle_dump(model, fh)
        joblib.dump(schema, staged_schema)

        os.replace(staged_model, model_path)
        try:
            os.replace(staged_schema, schema_path)
        except Exception:
            # The timestamped destinations are unique to this run. If the
            # second replace fails, do not leave a model without its schema.
            model_path.unlink(missing_ok=True)
            raise


def train(
    features: pd.DataFrame,
    labels: np.ndarray,
    groups: np.ndarray | None,
    out_dir: Path,
    models: tuple[str, ...] = ("logistic",),
    min_auc: float = 0.5,
    target: str = "clicked",
) -> TrainingResult:
    """
    Select on development users, evaluate once on held-out users, then refit
    the selected configuration on all rows and publish it with its schema.

    The outer holdout is never used for model-family or hyperparameter choice.
    Raises unless its AUC strictly exceeds ``min_auc``. This is a configurable
    deployment heuristic, not a statistical test of performance against chance.
    """
    if features.empty:
        raise ValueError("No training rows.")
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(features):
        raise ValueError("Features and labels must be one-dimensional and align.")
    if len(set(labels)) < 2:
        raise ValueError("Training labels contain a single class.")
    groups = _validated_groups(groups, len(features))
    if not np.isfinite(min_auc) or not 0 <= min_auc <= 1:
        raise ValueError("min_auc must be finite and between 0 and 1.")
    if not target or not isinstance(target, str):
        raise ValueError("target must be a non-empty string describing the label.")
    if not models:
        raise ValueError("No models requested.")
    unknown = sorted(set(models) - MODELS.keys())
    if unknown:
        raise ValueError(f"Unknown model(s) {unknown}; expected {sorted(MODELS)}")

    out_dir = Path(out_dir)
    development, holdout = _group_holdout_indices(features, labels, groups)
    development_groups = groups[development]
    cv = make_cv(development_groups)

    logger.info(
        "Selecting %s on %d development rows (%d total), %d features, positive rate %.4f.",
        list(models),
        len(development),
        len(features),
        features.shape[1],
        float(labels.mean()),
    )

    best_name: str | None = None
    best_auc = float("-inf")
    best_params: dict = {}
    best_estimator = None
    for name in models:
        estimator, grid = MODELS[name]
        search = GridSearchCV(
            build_pipeline(estimator), param_grid=grid, cv=cv, scoring="roc_auc", n_jobs=1
        )
        search.fit(
            features.iloc[development],
            labels[development],
            groups=development_groups,
        )
        logger.info(
            "  %s: selection AUC %.4f with %s",
            name,
            search.best_score_,
            search.best_params_,
        )

        score = float(search.best_score_)
        if not np.isfinite(score):
            logger.warning("  %s produced a non-finite AUC; ignoring it.", name)
            continue
        if score > best_auc:
            best_name = name
            best_auc = score
            best_params = search.best_params_
            best_estimator = search.best_estimator_

    if best_name is None or best_estimator is None:
        raise ValueError(
            "No model produced a finite cross-validated AUC; not publishing artifacts."
        )
    holdout_scores = best_estimator.predict_proba(features.iloc[holdout])[:, 1]
    holdout_auc = float(roc_auc_score(labels[holdout], holdout_scores))
    holdout_ap = float(average_precision_score(labels[holdout], holdout_scores))
    if not np.isfinite(holdout_auc):
        raise ValueError("The grouped holdout produced a non-finite AUC.")
    if holdout_auc <= min_auc:
        raise ValueError(
            f"Best model {best_name} scored {holdout_auc:.4f} on held-out users "
            f"and did not clear the {min_auc} threshold; not publishing it."
        )

    # ``best_estimator`` was fitted only on development users. Clone its chosen
    # configuration and refit on all rows only after the untouched evaluation
    # has passed; the holdout result therefore cannot influence selection.
    final_model = clone(best_estimator).fit(features, labels)

    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    model_path = out_dir / f"{stamp}-{best_name}.model"
    schema_path = out_dir / f"{stamp}-{best_name}.schema"
    out_dir.mkdir(parents=True, exist_ok=True)
    _publish_winner(
        final_model,
        {
            "feature_columns": list(features.columns),
            "target": target,
            "trained_at": stamp,
            "selection_cv": type(cv).__name__,
            "selection_auc": best_auc,
            "holdout_split": type(GroupShuffleSplit()).__name__,
            "holdout_auc": holdout_auc,
            "holdout_average_precision": holdout_ap,
            "random_state": RANDOM_STATE,
        },
        model_path,
        schema_path,
    )
    best = TrainingResult(
        name=best_name,
        target=target,
        auc=holdout_auc,
        selection_auc=best_auc,
        holdout_average_precision=holdout_ap,
        holdout_rows=int(len(holdout)),
        development_rows=int(len(development)),
        params=best_params,
        model_path=str(model_path),
        schema_path=str(schema_path),
        n_rows=len(features),
        positive_rate=float(labels.mean()),
    )
    logger.info(
        "Best model %s (selection AUC %.4f, held-out-user AUC %.4f) -> %s",
        best.name,
        best.selection_auc,
        best.auc,
        best.model_path,
    )
    return best
