from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import slate.training as training_module
from slate.cli import build_training_frame, run_training
from slate.recommender import Request
from slate.training import (
    _group_holdout_indices,
    build_pipeline,
    label_per_slate,
    make_cv,
    train,
)


def test_pipeline_carries_its_own_preprocessing():
    """
    Scaling must live inside the estimator so cross-validation fits it per
    fold; fitting it beforehand leaks the validation rows into the scaler.
    """
    from sklearn.linear_model import LogisticRegression

    pipeline = build_pipeline(LogisticRegression())
    assert list(pipeline.named_steps) == ["impute", "scale", "classifier"]


def test_make_cv_groups_by_user_when_possible():
    assert isinstance(make_cv(np.repeat(np.arange(10), 3)), GroupKFold)


def test_make_cv_reduces_folds_but_stays_grouped():
    cv = make_cv(np.array([1, 1, 2, 2]))
    assert isinstance(cv, GroupKFold)
    assert cv.get_n_splits() == 2


@pytest.mark.parametrize("groups", [None, np.ones(5)])
def test_make_cv_refuses_when_grouped_evaluation_is_impossible(groups):
    with pytest.raises(ValueError, match="groups|required"):
        make_cv(groups)


def test_outer_holdout_has_disjoint_users(catalog, events, featurizer):
    features, labels, groups = build_training_frame(catalog, events, featurizer)
    development, holdout = _group_holdout_indices(features, labels, groups)

    assert set(groups[development]).isdisjoint(groups[holdout])
    assert len(development) + len(holdout) == len(features)


def test_slate_label_inflates_the_positive_rate(events):
    per_item = events["clicked"].mean()
    per_slate = label_per_slate(events).mean()
    assert per_slate > per_item
    # Every item of a clicked slate becomes positive.
    assert per_slate <= per_item * 4 + 1e-9


def test_training_frame_shapes_line_up(catalog, events, featurizer):
    features, labels, groups = build_training_frame(catalog, events, featurizer)
    assert len(features) == len(labels) == len(groups) == len(events)
    assert features.notna().all().all()


def test_features_are_identical_in_training_and_serving(catalog, featurizer):
    """
    The serving path must produce the same columns and values as training for
    the same context — otherwise the model is deployed against a different
    variable than it was scored on.
    """
    request = Request(preferred_category=2, tier=1, clicked=[int(catalog["item_id"][0])])
    serving = featurizer.transform(catalog, request)

    class Ctx:
        preferred_category, tier = 2, 1
        clicked = [int(catalog["item_id"][0])]

    training = featurizer.transform(catalog, Ctx())
    pd.testing.assert_frame_equal(serving, training)


def test_training_recovers_the_planted_signal(catalog, events, featurizer, tmp_path):
    """The synthetic click model favours matching category; the model should see it."""
    features, labels, groups = build_training_frame(catalog, events, featurizer)
    result = train(features, labels, groups, tmp_path, models=("logistic",))
    assert result.auc > 0.6, f"expected to learn the planted signal, got {result.auc}"
    assert result.n_rows == len(features)


def test_training_writes_model_and_schema(catalog, events, featurizer, tmp_path):
    import joblib

    features, labels, groups = build_training_frame(catalog, events, featurizer)
    result = train(features, labels, groups, tmp_path, models=("logistic",))
    schema = joblib.load(result.schema_path)
    assert schema["feature_columns"] == list(features.columns)
    assert schema["target"] == "clicked"
    assert schema["selection_cv"] == "GroupKFold"
    assert schema["holdout_auc"] == result.auc
    assert schema["selection_auc"] == result.selection_auc


def test_training_refuses_to_publish_a_chance_model(catalog, events, featurizer, tmp_path):
    features, labels, groups = build_training_frame(catalog, events, featurizer)
    out_dir = tmp_path / "artifacts"
    with pytest.raises(ValueError, match="did not clear"):
        train(features, labels, groups, out_dir, models=("logistic",), min_auc=0.999)
    assert not out_dir.exists()


def test_training_requires_auc_to_strictly_clear_floor(
    catalog, events, featurizer, tmp_path, monkeypatch
):
    features, labels, groups = build_training_frame(catalog, events, featurizer)
    monkeypatch.setattr(training_module, "roc_auc_score", lambda truth, scores: 0.5)
    out_dir = tmp_path / "artifacts"

    with pytest.raises(ValueError, match="did not clear"):
        train(features, labels, groups, out_dir, min_auc=0.5)

    assert not out_dir.exists()


def test_training_publishes_only_the_final_winner(
    catalog, events, featurizer, tmp_path, monkeypatch
):
    features, labels, groups = build_training_frame(catalog, events, featurizer)
    monkeypatch.setattr(
        training_module,
        "MODELS",
        {
            "dummy": (DummyClassifier(strategy="prior"), {}),
            "logistic": (
                LogisticRegression(random_state=7, class_weight="balanced", max_iter=2000),
                {"classifier__C": [0.1]},
            ),
        },
    )

    result = train(
        features,
        labels,
        groups,
        tmp_path,
        models=("dummy", "logistic"),
        min_auc=0.6,
    )

    assert result.name == "logistic"
    assert sorted(path.suffix for path in tmp_path.iterdir()) == [".model", ".schema"]
    assert Path(result.model_path).name.endswith("-logistic.model")
    assert Path(result.schema_path).name.endswith("-logistic.schema")


def test_artifact_publication_rolls_back_an_incomplete_pair(tmp_path, monkeypatch):
    model_path = tmp_path / "winner.model"
    schema_path = tmp_path / "winner.schema"
    real_replace = training_module.os.replace

    def fail_schema_replace(source, destination):
        if Path(destination) == schema_path:
            raise OSError("simulated schema publication failure")
        real_replace(source, destination)

    monkeypatch.setattr(training_module.os, "replace", fail_schema_replace)

    with pytest.raises(OSError, match="schema publication failure"):
        training_module._publish_winner(
            {"fitted": True},
            {"feature_columns": ["a"]},
            model_path,
            schema_path,
        )

    assert list(tmp_path.iterdir()) == []


def test_training_rejects_non_finite_cross_validated_auc(tmp_path, monkeypatch):
    features = pd.DataFrame({"a": np.arange(20, dtype=float)})
    labels = np.tile([False, True], 10)
    groups = np.repeat(np.arange(10), 2)
    out_dir = tmp_path / "artifacts"

    class NonFiniteSearch:
        best_score_ = np.nan
        best_params_ = {}
        best_estimator_ = None

        def fit(self, *args, **kwargs):
            return self

    monkeypatch.setattr(
        training_module, "GridSearchCV", lambda *args, **kwargs: NonFiniteSearch()
    )

    with pytest.raises(ValueError, match="finite cross-validated"):
        train(features, labels, groups, out_dir, models=("logistic",))

    assert not out_dir.exists()


def test_training_rejects_single_class(tmp_path):
    features = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    with pytest.raises(ValueError, match="single class"):
        train(features, np.array([True] * 4), None, tmp_path)


def test_training_rejects_unknown_model(catalog, events, featurizer, tmp_path):
    features, labels, groups = build_training_frame(catalog, events, featurizer)
    with pytest.raises(ValueError, match="Unknown model"):
        train(features, labels, groups, tmp_path, models=("magic",))


def test_run_training_end_to_end(store, tmp_path):
    summary = run_training(store, tmp_path, models=["logistic"])
    assert summary["auc"] > 0.6
    assert summary["holdout_rows"] > 0
    assert summary["selection_auc"] > 0.6


def test_run_training_rejects_unknown_label_scope(store, tmp_path):
    with pytest.raises(ValueError, match="Unknown label_scope"):
        run_training(store, tmp_path, label_scope="everything")


def test_run_training_passes_configurable_auc_floor(store, tmp_path):
    out_dir = tmp_path / "artifacts"
    with pytest.raises(ValueError, match="did not clear"):
        run_training(store, out_dir, min_auc=1.0)
    assert not out_dir.exists()


def test_slate_label_scope_is_recorded_in_artifact_schema(store, tmp_path):
    import joblib

    summary = run_training(store, tmp_path, models=["logistic"], label_scope="slate")
    schema = joblib.load(summary["schema_path"])

    assert summary["target"] == "slate_any_click"
    assert schema["target"] == "slate_any_click"
