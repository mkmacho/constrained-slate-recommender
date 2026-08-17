"""
Experiment 3 — a per-item target vs a per-slate target.

The README says: the per-item label ('was this item clicked') is what the
service ranks, and the per-slate label ('did this slate draw any click') marks
all four items of a clicked slate positive, so the target is constant inside a
slate and within-slate variation carries no signal.

Two models, same features, same training users, same estimator — only the target
column differs. Both are then scored on the *same* held-out rows against the
*same* per-item ground truth, because a model is only comparable to another
model when the yardstick does not move. The yardstick is
``slate.metrics``: rank each held-out slate and ask where a clicked item landed
(MRR, top-1, nDCG), plus AUC over all held-out rows for the pointwise
view.

The split is by user, for the reason experiment 2 gives.

Run: uv run python -m experiments.label_scope
"""

from __future__ import annotations

import numpy as np
from sklearn.model_selection import GroupShuffleSplit

from experiments import (
    estimator,
    load_dataset,
    num,
    paragraph,
    section,
    signed,
    table,
)
from slate.metrics import pointwise_metrics, slate_metrics
from slate.training import RANDOM_STATE, build_pipeline, label_per_slate

TEST_SIZE = 0.25
METRIC_KEYS = ("mrr", "top_1", "ndcg", "auc")
# One split gives one number with no error bar, and a single draw can easily be
# twice the typical effect. Repeating over held-out user sets is what turns
# "this happened once" into "this is how big the effect is".
N_SPLITS = 20


def _splits(data, n_splits=N_SPLITS):
    """Hold out whole users, so no test slate has a sibling in training."""
    splitter = GroupShuffleSplit(
        n_splits=n_splits, test_size=TEST_SIZE, random_state=RANDOM_STATE
    )
    return list(splitter.split(data.features, data.labels, data.groups))


def _random_floor(keys, truth) -> float:
    """
    Exact expected top-1 for a random ranking: averaged over slates that drew a
    click, the chance that a uniformly random ordering puts a clicked item
    first is (clicks in the slate) / (items in the slate).

    Computed rather than sampled — this value is the denominator of the
    headline, and estimating a denominator from one random draw is exactly the
    sloppiness this directory exists to argue against.
    """
    frame = keys.assign(_truth=np.asarray(truth, dtype=bool))
    per_slate = frame.groupby(["user_id", "slate_id"], sort=False)["_truth"].agg(
        ["sum", "size"]
    )
    clicked = per_slate[per_slate["sum"] > 0]
    return float((clicked["sum"] / clicked["size"]).mean())


def _evaluate(keys, scores, truth) -> dict:
    """Slate-level ranking metrics plus the pointwise ones, on one score vector."""
    frame = keys.assign(score=np.asarray(scores, dtype=float))
    return {**slate_metrics(frame), **pointwise_metrics(truth, scores)}


def _fit_and_score(data, train_index, test_index, target) -> np.ndarray:
    model = build_pipeline(estimator()).fit(
        data.features.iloc[train_index], target[train_index]
    )
    return model.predict_proba(data.features.iloc[test_index])[:, 1]


def run() -> dict:
    """Run the experiment, print the evidence, and return the numbers."""
    data = load_dataset()
    section("EXPERIMENT 3 — per-item label vs per-slate label")

    per_item = data.labels
    per_slate = label_per_slate(data.keys).to_numpy().astype(bool)
    inflation = float(per_slate.mean()) / float(per_item.mean())

    splits = _splits(data)
    train_index, test_index = splits[0]
    keys = data.keys.iloc[test_index].reset_index(drop=True)
    truth = per_item[test_index]

    paragraph(f"""
        {len(train_index)} training rows from users disjoint from the
        {len(test_index)} held-out rows. Relabelling changes nothing about the
        features and everything about what counts as a positive: an item is
        positive if it was clicked (per-item), or if anything in its slate was
        (per-slate). With slates of four, that turns every clicked slate's one
        or more item positives into four positives.
    """)

    table(
        [
            {
                "target": "per-item ('clicked')",
                "positives": int(per_item.sum()),
                "rows": int(len(per_item)),
                "positive rate": num(float(per_item.mean()), 4),
            },
            {
                "target": "per-slate (label_per_slate)",
                "positives": int(per_slate.sum()),
                "rows": int(len(per_slate)),
                "positive rate": num(float(per_slate.mean()), 4),
            },
        ],
        ["target", "positives", "rows", "positive rate"],
        "What the relabelling does to the target",
    )
    print(f"\npositive-rate inflation: x{inflation:.2f}")

    paragraph("""
        Now train on each target and score both models on the same held-out rows,
        against the per-item truth in both cases. MRR, top-1 and nDCG rank inside
        each slate and ask where a clicked item landed; AUC pools every held-out
        row. Two reference rows are included so the metrics have a floor and a
        cheap baseline to sit against: a seeded random score, and the raw
        popularity column the service falls back to when no model is loaded.
    """)

    scores = {
        "per-item label": _fit_and_score(data, train_index, test_index, per_item),
        "per-slate label": _fit_and_score(data, train_index, test_index, per_slate),
    }
    popularity = data.catalog.set_index("item_id")["popularity"]
    scores["popularity only"] = keys["item_id"].map(popularity).to_numpy()
    scores["random (seeded)"] = np.random.default_rng(RANDOM_STATE).random(len(keys))

    results = {name: _evaluate(keys, vector, truth) for name, vector in scores.items()}
    reference = results["random (seeded)"]
    floor = _random_floor(keys, truth)

    rows = []
    for name, metrics in results.items():
        row = {"scored by": name}
        row.update({key: num(metrics[key]) for key in METRIC_KEYS})
        row["top-1 over random"] = signed(metrics["top_1"] - reference["top_1"])
        rows.append(row)
    table(
        rows,
        ["scored by", *METRIC_KEYS, "top-1 over random"],
        f"Held-out: {reference['slates']} slates, "
        f"{reference['slates_with_click']} with a click",
    )

    item_result = results["per-item label"]
    slate_result = results["per-slate label"]
    lost = {key: item_result[key] - slate_result[key] for key in METRIC_KEYS}

    paragraph(f"""
        The table above is one held-out user set. A single split gives a number
        with no error bar, and this effect varies enough between splits that one
        draw can be twice the typical size — so the run below repeats the whole
        procedure over {len(splits)} random held-out user sets. Each is disjoint
        from its own training fold, but they resample one pool of users and so
        overlap each other: the spread below is variation across resamples, not a
        standard error over independent replicates. This is the headline; the
        single split is only an illustration.
    """)

    gaps, shares = [], []
    item_top1, slate_top1 = [], []
    for tr, te in splits:
        split_keys = data.keys.iloc[te].reset_index(drop=True)
        split_truth = per_item[te]
        split_floor = _random_floor(split_keys, split_truth)
        top1 = {}
        for name, target in (("item", per_item), ("slate", per_slate)):
            vector = _fit_and_score(data, tr, te, target)
            top1[name] = _evaluate(split_keys, vector, split_truth)["top_1"]
        item_top1.append(top1["item"])
        slate_top1.append(top1["slate"])
        gaps.append(top1["item"] - top1["slate"])
        # Share of this per-item model's gain over a random ranking that survives.
        headroom = top1["item"] - split_floor
        if headroom > 1e-9:
            shares.append((top1["slate"] - split_floor) / headroom)

    gaps_arr, shares_arr = np.asarray(gaps), np.asarray(shares)
    item_top1_mean = float(np.mean(item_top1))
    slate_top1_mean = float(np.mean(slate_top1))
    wins = int((gaps_arr > 0).sum())

    table(
        [
            {
                "quantity": "top-1 gap (per-item minus per-slate)",
                "mean": signed(float(gaps_arr.mean())),
                "sd": num(float(gaps_arr.std(ddof=1))),
                "min": signed(float(gaps_arr.min())),
                "max": signed(float(gaps_arr.max())),
            },
            {
                "quantity": "share of per-item model gain retained",
                "mean": f"{shares_arr.mean():.1%}",
                "sd": f"{shares_arr.std(ddof=1):.1%}",
                "min": f"{shares_arr.min():.1%}",
                "max": f"{shares_arr.max():.1%}",
            },
        ],
        ["quantity", "mean", "sd", "min", "max"],
        f"Across {len(splits)} random held-out user sets",
    )

    paragraph(f"""
        Per-item ranks better on {wins} of {len(splits)} seeded, overlapping
        held-out-user splits. The descriptive mean cost of relabelling is
        {gaps_arr.mean():.4f} of top-1 — the per-slate model keeps about
        {shares_arr.mean():.0%} of this per-item model's gain over a random
        ranking. Top-1 is conditional on the held-out slate containing at least
        one click. The resamples share one fixed synthetic dataset, so the spread
        is sensitivity across splits, not independent replication or a
        confidence interval.
    """)

    paragraph(f"""
        Why it is not worse: the per-slate target is not noise. A slate draws a
        click because it contained something the user liked, so 'this item matches
        the request' still moves the label — through the slate it sits in. What
        the relabelling removes is the within-slate contrast, which is the only
        thing the service is ever asked for: a slate's four items now share one
        label, so every difference between them is trained toward the same number.
        The model that should say 'this one out of these four' can only say 'this
        looks like a set that gets clicked'. Its exact random floor here is
        {floor:.4f}, computed rather than sampled.
    """)

    retained = float(shares_arr.mean())

    return {
        "name": "per-item vs per-slate label",
        "positive_rate": {
            "per_item": float(per_item.mean()),
            "per_slate": float(per_slate.mean()),
            "inflation": inflation,
        },
        "results": results,
        "lost": lost,
        "share_of_reference_gain_retained": retained,
        "repeated": {
            "n_splits": len(splits),
            "top1_gap_mean": float(gaps_arr.mean()),
            "top1_gap_sd": float(gaps_arr.std(ddof=1)),
            "per_item_top1_mean": item_top1_mean,
            "per_slate_top1_mean": slate_top1_mean,
            "share_retained_mean": float(shares_arr.mean()),
            "share_retained_sd": float(shares_arr.std(ddof=1)),
            "splits_favouring_per_item": wins,
        },
        "summary": {
            "claim": "a per-slate target changes the within-slate ranking estimand",
            "honest": item_top1_mean,
            "naive": slate_top1_mean,
            "difference": slate_top1_mean - item_top1_mean,
            "verdict": (
                f"top-1 gap {gaps_arr.mean():+.4f} +/- "
                f"{gaps_arr.std(ddof=1):.4f} over {len(splits)} splits; "
                f"positives x{inflation:.2f}"
            ),
        },
    }


if __name__ == "__main__":
    run()
