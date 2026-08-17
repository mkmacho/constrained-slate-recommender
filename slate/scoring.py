"""
Scoring: turn a catalog plus a user context into a score per item.

Two implementations. ``PopularityScorer`` needs no model and is what the
service falls back to when none is loaded, so a missing artifact degrades the
quality of a slate rather than taking the endpoint down. ``ModelScorer`` runs a
trained pipeline.
"""

from __future__ import annotations

import pickle
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from slate.constraints import ITEM_ID, SCORE
from slate.logging_config import get_logger

logger = get_logger(__name__)


class Scorer:
    """Interface: score(catalog, request) -> DataFrame[item_id, score]."""

    def score(self, catalog: pd.DataFrame, request) -> pd.DataFrame:
        raise NotImplementedError


class PopularityScorer(Scorer):
    """
    Rank by a static popularity column, nudged toward the requested category.

    Deterministic and dependency-free — the point is that it always works.
    """

    def __init__(self, popularity_field: str = "popularity", boost: float = 0.5):
        self.popularity_field = popularity_field
        self.boost = boost

    def score(self, catalog, request):
        if self.popularity_field in catalog.columns:
            base = catalog[self.popularity_field].astype(float)
            # Rank-normalise so the scale cannot swamp the category boost.
            base = base.rank(pct=True).fillna(0.5)
        else:
            base = pd.Series(0.5, index=catalog.index)

        boost = np.where(catalog["category"] == request.preferred_category, self.boost, 0.0)
        return pd.DataFrame(
            {
                ITEM_ID: catalog[ITEM_ID].to_numpy(),
                SCORE: (base.to_numpy() + boost),
            }
        )


class ModelScorer(Scorer):
    """
    Score with a trained pipeline.

    The companion schema file records the exact feature columns the model was
    fit on. Prediction-time frames are reindexed onto that schema, so a request
    that happens to contain fewer categorical levels than training did gets
    zero-filled columns instead of a silently shifted feature matrix — the
    failure mode that produces confident nonsense rather than an error.
    """

    def __init__(self, model, feature_columns: list[str], featurizer):
        self.model = model
        self.feature_columns = feature_columns
        self.featurizer = featurizer

    @classmethod
    def load(cls, model_path: Path, schema_path: Path, featurizer) -> ModelScorer:
        with open(model_path, "rb") as fh:
            model = pickle.load(fh)
        schema = joblib.load(schema_path)
        columns = schema.get("feature_columns") if isinstance(schema, dict) else None
        if not columns:
            raise ValueError(
                f"{schema_path} carries no feature schema; refusing to score "
                "against unknown columns."
            )
        logger.info(
            "Loaded model with %d features (target %r).",
            len(columns),
            schema.get("target", "unknown"),
        )
        return cls(model, columns, featurizer)

    def score(self, catalog, request):
        features = self.featurizer.transform(catalog, request)
        aligned = features.reindex(columns=self.feature_columns, fill_value=0)

        unexpected = set(features.columns) - set(self.feature_columns)
        if unexpected:
            logger.warning(
                "Dropping %d column(s) the model never saw: %s",
                len(unexpected),
                sorted(unexpected)[:5],
            )

        probabilities = self.model.predict_proba(aligned)[:, 1]
        # Log-odds: softmax over a probability is nearly flat, over a log-odds
        # it preserves the model's separation between items.
        clipped = np.clip(probabilities, 1e-6, 1 - 1e-6)
        return pd.DataFrame(
            {
                ITEM_ID: catalog[ITEM_ID].to_numpy(),
                SCORE: np.log(clipped / (1 - clipped)),
            }
        )
