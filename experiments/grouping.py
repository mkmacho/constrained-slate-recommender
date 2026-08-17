"""
Experiment 2 — folds split by row vs folds split by user.

The README says: a row-wise split puts the same user on both sides of the fold
and measures memorisation. This measures the gap, and it takes two feature sets
to see it at all.

The generator gives every user a fixed preferred category and tier that persist
across all of their slates. That is the thing a row-wise split leaks: a user's
other rows sit in the training fold, so whatever is stable about that person is
learnable from them, and the held-out rows are no longer a test of anything but
recall.

Whether the model can exploit that depends on what its features look like:

  relational  The features the service actually ships. ``category_match`` and
              ``tier_match`` already state the relationship between the item and
              this request, so the user's preference is handed to the model
              directly. There is nothing left to memorise, and the gap collapses.
  personalised  Item attributes plus one indicator per (user, category) pair —
              the shape a system takes when it learns preferences per user
              instead of being told them. Here the user's other rows are the only
              source of their coefficients, and the split choice decides whether
              the score is reported against users the model has seen.

Run: uv run python -m experiments.grouping
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, KFold, cross_val_score

from experiments import (
    CATALOG_SEED,
    EVENTS_SEED,
    N_SPLITS,
    estimator,
    load_dataset,
    num,
    paragraph,
    section,
    signed,
    table,
)
from slate.synth import make_catalog, make_events
from slate.training import RANDOM_STATE, build_pipeline

#: Logs for the personalised feature set: users held fixed, history per user
#: varied. How much a row-wise split overstates depends on how much of each
#: user's behaviour is in the training fold.
HISTORY_SWEEP = (4, 12, 30)
HISTORY_USERS = 100

ITEM_FIELDS = ("popularity", "cost", "duration")


def _cross_val_auc(features, labels, folds) -> tuple[float, float]:
    """Mean AUC across the folds, and the spread between them."""
    scores = cross_val_score(
        build_pipeline(estimator()), features, labels, cv=folds, scoring="roc_auc"
    )
    return float(scores.mean()), float(scores.std(ddof=1))


def _row_folds(features, labels):
    """Invalid item-row shortcut: even sibling items from one slate can split."""
    splitter = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    return list(splitter.split(features, labels))


def _user_folds(features, labels, groups):
    """Grouped folds: every row of a user lands on the same side."""
    return list(GroupKFold(n_splits=N_SPLITS).split(features, labels, groups))


def _both_ways(features, labels, groups) -> dict:
    """Same matrix, same estimator, scored under both splitting rules."""
    row_wise, row_sd = _cross_val_auc(features, labels, _row_folds(features, labels))
    grouped, group_sd = _cross_val_auc(
        features, labels, _user_folds(features, labels, groups)
    )
    return {
        "rows": int(len(labels)),
        "columns": int(features.shape[1]),
        "users": int(len(set(groups))),
        "row_wise_auc": row_wise,
        "row_wise_fold_sd": row_sd,
        "grouped_auc": grouped,
        "grouped_fold_sd": group_sd,
        "gap": row_wise - grouped,
    }


def _item_features(events: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """Item attributes only — no user, no relationship to the request."""
    items = catalog.set_index("item_id")
    return pd.DataFrame(
        {field: events["item_id"].map(items[field]).to_numpy() for field in ITEM_FIELDS}
    )


def _personalised_features(events: pd.DataFrame, catalog: pd.DataFrame) -> pd.DataFrame:
    """
    Item attributes plus one indicator per (user, category) pair.

    Each user's taste has to be learned from their own rows, which is what makes
    the two splitting rules answer different questions: under a row-wise split
    the coefficient for (this user, this category) was fit on rows the model is
    now being scored against.
    """
    items = catalog.set_index("item_id")
    category = events["item_id"].map(items["category"]).to_numpy()
    pairs = pd.Series(
        [f"u{u}_c{c}" for u, c in zip(events["user_id"], category, strict=True)]
    )
    indicators = pd.get_dummies(pairs, prefix="pref").astype(np.float32)
    return pd.concat([_item_features(events, catalog), indicators], axis=1)


def _history_point(slates_per_user: int) -> dict:
    """One log with a given amount of history per user, scored both ways."""
    catalog = make_catalog(seed=CATALOG_SEED)
    events = make_events(
        catalog, n_users=HISTORY_USERS, slates_per_user=slates_per_user, seed=EVENTS_SEED
    )
    labels = events["clicked"].to_numpy().astype(bool)
    groups = events["user_id"].to_numpy()

    personalised = _both_ways(_personalised_features(events, catalog), labels, groups)
    items_only = _item_features(events, catalog)
    reference, _ = _cross_val_auc(
        items_only, labels, _user_folds(items_only, labels, groups)
    )
    return {
        "slates_per_user": slates_per_user,
        **personalised,
        "item_only_grouped_auc": reference,
    }


def run() -> dict:
    """Run the experiment, print the evidence, and return the numbers."""
    data = load_dataset()
    section("EXPERIMENT 2 — splitting by row vs by user")
    paragraph(f"""
        One dataset of {data.n_rows} rows from {data.n_users} users, one estimator,
        two ways of cutting {N_SPLITS} folds. KFold shuffles rows, so a user's
        slates are scattered across training and validation. GroupKFold keys on
        user_id, so every row of a user lands on the same side and each fold is
        scored on people the model has never seen. 'Gap' is what the row-wise
        number claims over the grouped one.
    """)

    relational = _both_ways(data.features.to_numpy(), data.labels, data.groups)
    table(
        [
            {
                "split": "KFold (by row, shuffled)",
                "rows": relational["rows"],
                "users": relational["users"],
                "cv AUC": num(relational["row_wise_auc"], 5),
                "fold sd": num(relational["row_wise_fold_sd"], 5),
            },
            {
                "split": "GroupKFold (by user_id)",
                "rows": relational["rows"],
                "users": relational["users"],
                "cv AUC": num(relational["grouped_auc"], 5),
                "fold sd": num(relational["grouped_fold_sd"], 5),
            },
        ],
        ["split", "rows", "users", "cv AUC", "fold sd"],
        "Relational features — the model the service ships",
    )
    print(f"\ngap: {signed(relational['gap'], 5)} AUC")

    paragraph(f"""
        The observed gap is {signed(relational["gap"], 5)} AUC, small relative to
        the {relational["grouped_fold_sd"]:.5f} spread across GroupKFold's folds.
        The reason is in the feature list
        rather than in the splitter. Every user in this generator has one
        preferred category and one tier for life — but the featurizer hands the
        model 'category_match' and 'tier_match', already computed against the
        request being served. The user's preference is an input, not something to
        be inferred from their history, so a training fold holding their other
        rows tells the model nothing it was not going to be told anyway.
        Splitting by user is still the correct default: it costs nothing here and
        it is the only thing standing between you and the table below.
    """)

    paragraph(f"""
        Now the same comparison on features that have to *learn* each person:
        item attributes plus one indicator per (user, category) pair, no
        relational shortcut. {HISTORY_USERS} users per log, with the amount of
        history per user swept — because what a row-wise split leaks is precisely
        the part of a user's behaviour that sits in the training fold. The last
        column is the same grouped evaluation with the per-user indicators removed
        altogether, i.e. what the personalisation is worth on a stranger.
    """)

    sweep = [_history_point(slates) for slates in HISTORY_SWEEP]
    table(
        [
            {
                "slates/user": point["slates_per_user"],
                "rows": point["rows"],
                "columns": point["columns"],
                "KFold AUC": num(point["row_wise_auc"], 4),
                "GroupKFold AUC": num(point["grouped_auc"], 4),
                "gap": signed(point["gap"], 4),
                "no-user AUC": num(point["item_only_grouped_auc"], 4),
            }
            for point in sweep
        ],
        [
            "slates/user",
            "rows",
            "columns",
            "KFold AUC",
            "GroupKFold AUC",
            "gap",
            "no-user AUC",
        ],
        f"Personalised features — {HISTORY_USERS} users, history per user swept",
    )

    widest = max(sweep, key=lambda point: point["gap"])
    thinnest = sweep[0]
    paragraph(f"""
        The gap tracks how much of each user is in the training fold. At
        {thinnest["slates_per_user"]} slates per user it is
        {signed(thinnest["gap"], 4)} — negative, because roughly three training
        rows per (user, category) cell produce coefficients that are mostly noise,
        and the row-wise split is the only one that applies that noise to the same
        user's held-out rows. By {widest["slates_per_user"]} slates the memorised
        preference is real and the gap is {signed(widest["gap"], 4)} AUC.
    """)

    paragraph(f"""
        The last column is the tell. Dropping the per-user indicators entirely and
        re-running the grouped evaluation lands within a whisker of the grouped
        number with them — {num(widest["item_only_grouped_auc"], 4)} against
        {num(widest["grouped_auc"], 4)}. For a user the model has never seen, all
        that personalisation is worth nothing, because their columns are zero. The
        row-wise split reports {num(widest["row_wise_auc"], 4)} for the same model.
    """)

    paragraph("""
        The row-wise number is an invalid shortcut, not a returning-user
        estimand: it can put sibling items from the *same slate* on opposite
        sides of a fold. To evaluate returning users honestly, hold out whole
        later slates (preferably by time) while keeping earlier slates for those
        users in training. Grouped CV answers a different, harder question — a
        user the model has never seen — and this experiment isolates how the row
        shortcut can be misquoted as that form of generalisation.
    """)

    return {
        "name": "row-wise vs grouped splitting",
        "relational": relational,
        "personalised_sweep": sweep,
        "summary": {
            "claim": "row-wise folds measure memorisation, not generalisation",
            "honest": widest["grouped_auc"],
            "naive": widest["row_wise_auc"],
            "difference": widest["gap"],
            "verdict": (
                f"nil on relational features; {signed(widest['gap'], 4)} once "
                "the model learns users"
            ),
        },
    }


if __name__ == "__main__":
    run()
