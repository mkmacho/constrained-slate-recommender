import pickle

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier

from slate.features import Featurizer
from slate.recommender import Request
from slate.scoring import ModelScorer, PopularityScorer


def test_popularity_scorer_has_a_baseline_without_popularity(catalog):
    scores = PopularityScorer().score(
        catalog.drop(columns="popularity"),
        Request(preferred_category=2, tier=1),
    )

    assert scores["score"].notna().all()
    assert scores.loc[catalog["category"] == 2, "score"].eq(1.0).all()


def test_model_scorer_aligns_schema_and_clips_extreme_probabilities(catalog):
    class RecordingModel:
        def predict_proba(self, features):
            self.columns = list(features.columns)
            self.values = features.copy()
            return np.column_stack(
                [
                    np.array([1.0, 0.0] * (len(features) // 2)),
                    np.array([0.0, 1.0] * (len(features) // 2)),
                ]
            )

    class SmallFeaturizer:
        def transform(self, catalog, request):
            return pd.DataFrame({"known": 2.0, "unexpected": 9.0}, index=catalog.index)

    model = RecordingModel()
    scorer = ModelScorer(model, ["missing", "known"], SmallFeaturizer())
    scores = scorer.score(catalog, Request(preferred_category=1, tier=1))

    assert model.columns == ["missing", "known"]
    assert model.values["missing"].eq(0).all()
    assert np.isfinite(scores["score"]).all()


def test_model_scorer_loads_a_trusted_model_schema_pair(catalog, tmp_path):
    featurizer = Featurizer()
    request = Request(preferred_category=1, tier=1)
    features = featurizer.transform(catalog, request)
    labels = np.resize([False, True], len(features))
    model = DummyClassifier(strategy="prior").fit(features, labels)
    model_path = tmp_path / "model.model"
    schema_path = tmp_path / "model.schema"
    with model_path.open("wb") as stream:
        pickle.dump(model, stream)
    joblib.dump(
        {"feature_columns": list(features.columns), "target": "clicked"},
        schema_path,
    )

    scorer = ModelScorer.load(model_path, schema_path, featurizer)

    assert len(scorer.score(catalog, request)) == len(catalog)


@pytest.mark.parametrize("schema", [{}, [], {"feature_columns": []}])
def test_model_scorer_rejects_schema_without_columns(tmp_path, schema):
    model_path = tmp_path / "model.model"
    schema_path = tmp_path / "model.schema"
    with model_path.open("wb") as stream:
        pickle.dump(DummyClassifier(), stream)
    joblib.dump(schema, schema_path)

    with pytest.raises(ValueError, match="no feature schema"):
        ModelScorer.load(model_path, schema_path, Featurizer())
