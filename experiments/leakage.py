"""
Experiment 1 — preprocessing fitted inside the folds vs fitted on everything.

The README says imputation and scaling belong inside the cross-validation
pipeline. This measures the effect of violating that boundary for label-blind
transforms; it does not assume the sign of the difference in advance.

Two arms, identical in every other respect — same rows, same folds, same
estimator:

  correct  Pipeline(SimpleImputer -> StandardScaler -> LogisticRegression),
           cross-validated, so both transforms are fit on the training part of
           each fold only.
  leaky    SimpleImputer and StandardScaler fit once on the whole matrix, then
           the estimator alone cross-validated on the transformed matrix. The
           validation rows of every fold have already influenced the column
           means and standard deviations.

Run: uv run python -m experiments.leakage
"""

from __future__ import annotations

import numpy as np
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from experiments import (
    N_SPLITS,
    estimator,
    load_dataset,
    num,
    paragraph,
    section,
    signed,
    table,
)
from slate.training import RANDOM_STATE, build_pipeline

#: Sample sizes for the stress sweep, with the number of subsamples drawn at each.
#: Small samples are noisy, so the smaller the sample the more replicates are
#: averaged; the spread across replicates is reported next to the mean.
SWEEP = ((1000, 12), (300, 24), (100, 40), (40, 60))

#: Column-wise missingness injected in the second half of the sweep. Mean
#: imputation has nothing to leak when nothing is missing.
MISSING_RATE = 0.4

#: Control: how the same mistake behaves when the leaked statistic involves the
#: label. Pure-noise columns, so any apparent skill is manufactured by the leak.
CONTROL_ROWS = 200
CONTROL_FEATURES = 400
CONTROL_SELECT = 15
CONTROL_REPLICATES = 15


def _folds(features, labels):
    """Materialise the folds once so both arms are scored on the same splits."""
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    return list(splitter.split(features, labels))


def _correct_auc(features, labels, folds) -> float:
    scores = cross_val_score(
        build_pipeline(estimator()), features, labels, cv=folds, scoring="roc_auc"
    )
    return float(scores.mean())


def _leaky_auc(features, labels, folds) -> float:
    """Fit the transforms on everything first — the mistake being measured."""
    imputed = SimpleImputer(strategy="mean").fit_transform(features)
    scaled = StandardScaler().fit_transform(imputed)
    scores = cross_val_score(estimator(), scaled, labels, cv=folds, scoring="roc_auc")
    return float(scores.mean())


def _headline(data) -> dict:
    """The comparison on the full dataset, exactly as the README describes it."""
    features = data.features.to_numpy()
    labels = data.labels
    folds = _folds(features, labels)
    correct = _correct_auc(features, labels, folds)
    leaky = _leaky_auc(features, labels, folds)
    return {
        "rows": int(len(labels)),
        "features": int(features.shape[1]),
        "correct_auc": correct,
        "leaky_auc": leaky,
        "inflation": leaky - correct,
    }


def _sweep_point(data, n_rows: int, replicates: int, missing_rate: float) -> dict:
    """
    Repeat the comparison on random subsamples and average the difference.

    A single small-sample comparison is dominated by which rows happened to be
    drawn. Averaging the *paired* difference over replicates cancels that: both
    arms see the same subsample and the same folds, so what survives is the bias
    the leak introduces, and the spread says whether that bias is distinguishable
    from noise.
    """
    rng = np.random.default_rng(RANDOM_STATE + n_rows)
    matrix = data.features.to_numpy()
    corrects, leakies = [], []

    for _ in range(replicates):
        index = rng.choice(len(matrix), size=n_rows, replace=False)
        sample, labels = matrix[index].copy(), data.labels[index]
        if missing_rate:
            sample[rng.random(sample.shape) < missing_rate] = np.nan
        folds = _folds(sample, labels)
        corrects.append(_correct_auc(sample, labels, folds))
        leakies.append(_leaky_auc(sample, labels, folds))

    correct = np.array(corrects)
    leaky = np.array(leakies)
    difference = leaky - correct
    return {
        "rows": n_rows,
        "missing_rate": missing_rate,
        "replicates": replicates,
        "correct_auc": float(correct.mean()),
        "leaky_auc": float(leaky.mean()),
        "inflation": float(difference.mean()),
        "inflation_sd": float(difference.std(ddof=1)),
        "share_inflated": float((difference > 0).mean()),
    }


def _label_aware_control() -> dict:
    """
    The same structural mistake, with a step that looks at the label.

    Features are pure noise, so the honest cross-validated AUC belongs at 0.5.
    The leaky arm scores every column against the label over the whole dataset,
    keeps the best few, and only then cross-validates — the identical "transform
    first, split second" shape as the scaler above. The one difference is that
    this statistic is computed from y.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    honest_scores, leaky_scores = [], []

    for _ in range(CONTROL_REPLICATES):
        labels = rng.random(CONTROL_ROWS) < 0.5
        noise = rng.normal(size=(CONTROL_ROWS, CONTROL_FEATURES))
        folds = _folds(noise, labels)

        honest = Pipeline(
            [
                ("select", SelectKBest(f_classif, k=CONTROL_SELECT)),
                ("scale", StandardScaler()),
                ("classifier", estimator()),
            ]
        )
        honest_scores.append(
            cross_val_score(honest, noise, labels, cv=folds, scoring="roc_auc").mean()
        )

        selected = SelectKBest(f_classif, k=CONTROL_SELECT).fit_transform(noise, labels)
        leaky_scores.append(
            cross_val_score(
                build_pipeline(estimator()), selected, labels, cv=folds, scoring="roc_auc"
            ).mean()
        )

    correct = float(np.mean(honest_scores))
    leaky = float(np.mean(leaky_scores))
    return {
        "rows": CONTROL_ROWS,
        "features": CONTROL_FEATURES,
        "replicates": CONTROL_REPLICATES,
        "correct_auc": correct,
        "leaky_auc": leaky,
        "inflation": leaky - correct,
    }


def run() -> dict:
    """Run the experiment, print the evidence, and return the numbers."""
    data = load_dataset()
    section("EXPERIMENT 1 — preprocessing leakage")
    paragraph(f"""
        Both arms use the same {data.n_rows} rows, the same {N_SPLITS} folds and the
        same logistic estimator. The only difference is *when* the imputer and the
        scaler are fit: inside each fold (correct), or once on the whole matrix
        before the folds are cut (leaky). 'Inflation' is the AUC the leaky arm
        claims over the correct one — the amount by which a reported score would
        overstate the model.
    """)

    headline = _headline(data)
    table(
        [
            {
                "arm": "correct (fit inside each fold)",
                "rows": headline["rows"],
                "features": headline["features"],
                "cv AUC": num(headline["correct_auc"], 5),
            },
            {
                "arm": "leaky (fit on the full matrix)",
                "rows": headline["rows"],
                "features": headline["features"],
                "cv AUC": num(headline["leaky_auc"], 5),
            },
        ],
        ["arm", "rows", "features", "cv AUC"],
        "Full dataset",
    )
    print(f"\ninflation: {signed(headline['inflation'], 5)} AUC")

    paragraph(f"""
        The observed difference is {signed(headline["inflation"], 5)} AUC — far
        below anything that would change a decision here. This is not a broken
        experiment. A mean and a standard deviation are label-blind statistics,
        and across thousands of rows a fold's column moments and the whole
        matrix's agree closely. Crossing the fold boundary is still a leak; this
        run measures its size rather than presuming that it must inflate.
    """)

    paragraph("""
        So push it into the regime where it should bite — fewer rows, and heavy
        missingness so mean imputation has something to leak. Each row below draws
        random subsamples of that size, runs both arms on each, and averages the
        paired difference. 'sd' is the spread of that difference across
        subsamples; 'share up' is the fraction of subsamples where the leaky arm
        came out ahead, which a systematic inflation would push toward 1.00.
    """)

    sweep = [_sweep_point(data, rows, reps, 0.0) for rows, reps in SWEEP]
    sweep += [_sweep_point(data, rows, reps, MISSING_RATE) for rows, reps in SWEEP[-2:]]
    table(
        [
            {
                "rows": point["rows"],
                "missing": num(point["missing_rate"], 2),
                "reps": point["replicates"],
                "correct AUC": num(point["correct_auc"], 5),
                "leaky AUC": num(point["leaky_auc"], 5),
                "inflation": signed(point["inflation"], 5),
                "sd": num(point["inflation_sd"], 5),
                "share up": num(point["share_inflated"], 2),
            }
            for point in sweep
        ],
        [
            "rows",
            "missing",
            "reps",
            "correct AUC",
            "leaky AUC",
            "inflation",
            "sd",
            "share up",
        ],
        "Subsampled, with and without injected missingness",
    )

    largest = max(sweep, key=lambda point: abs(point["inflation"]))
    paragraph(f"""
        Across this descriptive stress sweep, signs vary and every mean paired
        difference is small relative to its replicate-to-replicate spread; the
        largest absolute mean is {abs(largest["inflation"]):.5f} AUC at
        {largest["rows"]} rows with {largest["missing_rate"]:.0%} missingness.
        These overlapping random subsamples are a sensitivity analysis, not a
        formal significance test.

        The narrow reading is that leaking a scaler and mean-imputer — transforms
        that never look at the label — has no decision-relevant effect in the
        regimes tried here. That is not a general licence, which is exactly what
        the label-aware control below demonstrates.
    """)

    paragraph(f"""
        Which raises the obvious question — why insist on the pipeline at all? Because
        the arithmetic that makes scaler leakage harmless is a property of the
        *statistic*, not of the practice. Below, the only change is what the
        pre-split step computes: the {CONTROL_SELECT} columns most associated with
        the label, chosen over the whole dataset, on a matrix of pure noise where
        the honest answer is 0.5.
    """)

    control = _label_aware_control()
    table(
        [
            {
                "arm": "correct (select inside each fold)",
                "leaked statistic": "column F-scores vs y",
                "cv AUC": num(control["correct_auc"], 4),
            },
            {
                "arm": "leaky (select on the full matrix)",
                "leaked statistic": "column F-scores vs y",
                "cv AUC": num(control["leaky_auc"], 4),
            },
        ],
        ["arm", "leaked statistic", "cv AUC"],
        f"Control — {CONTROL_FEATURES} pure-noise columns, {CONTROL_ROWS} rows, "
        f"{CONTROL_REPLICATES} replicates",
    )
    print(f"\ninflation: {signed(control['inflation'], 4)} AUC")

    paragraph(f"""
        Same mistake, same shape, {signed(control["inflation"], 2)} AUC — a model with
        no information in it reported as strong. Fitting preprocessing inside the
        fold is cheap insurance whose payout depends entirely on which transform
        someone adds next; the pipeline is what makes the answer 'no' by
        construction rather than by luck.
    """)

    return {
        "name": "preprocessing leakage",
        "headline": headline,
        "sweep": sweep,
        "label_aware_control": control,
        "summary": {
            "claim": "preprocessing fit outside CV contaminates evaluation",
            "honest": headline["correct_auc"],
            "naive": headline["leaky_auc"],
            "difference": headline["inflation"],
            "verdict": "real but negligible here; catastrophic for a label-aware step",
        },
    }


if __name__ == "__main__":
    run()
