"""
Training entrypoint.

Training belongs here rather than behind an HTTP request: it takes minutes,
wants its own CPU budget, and a scheduler can run it directly. The HTTP
endpoint exists for convenience during development and hands off to the same
``run_training`` below.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from slate.features import Featurizer
from slate.logging_config import get_logger
from slate.training import label_per_slate, train

logger = get_logger(__name__)


def _is_non_bool_integer(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


class _Context:
    """Per-slate context, shaped like a Request for the Featurizer."""

    __slots__ = ("preferred_category", "tier", "clicked")

    def __init__(self, preferred_category, tier, clicked):
        self.preferred_category = preferred_category
        self.tier = tier
        self.clicked = clicked


def build_training_frame(
    catalog: pd.DataFrame, events: pd.DataFrame, featurizer: Featurizer
):
    """
    Featurize each slate with the context as it stood when that slate was
    shown, then stack. Building features per slate — rather than once over the
    whole log — is what keeps a later slate's clicks out of an earlier slate's
    features.
    """
    catalog_required = {"item_id", "category", "tier"}
    missing_catalog = catalog_required - set(catalog.columns)
    if missing_catalog:
        raise ValueError(
            f"Catalog is missing required column(s): {sorted(missing_catalog)}"
        )
    for field in ("item_id", "category", "tier"):
        if catalog[field].isna().any():
            raise ValueError(f"Catalog {field} values must not be null.")
        invalid = [value for value in catalog[field] if not _is_non_bool_integer(value)]
        if invalid:
            raise ValueError(
                f"Catalog {field} values must be non-boolean integers; got {invalid[:5]!r}."
            )
    if catalog["item_id"].duplicated().any():
        raise ValueError("Catalog item_id values must be unique.")

    event_required = {
        "user_id",
        "slate_id",
        "item_id",
        "preferred_category",
        "tier",
        "prior_clicks",
        "clicked",
    }
    missing_events = event_required - set(events.columns)
    if missing_events:
        raise ValueError(f"Events are missing required column(s): {sorted(missing_events)}")
    if events[["user_id", "slate_id", "item_id"]].isna().any().any():
        raise ValueError("Event user_id, slate_id, and item_id values must not be null.")
    if (
        events["clicked"].isna().any()
        or not events["clicked"]
        .map(
            lambda value: (
                isinstance(value, (bool, np.bool_))
                or (
                    isinstance(value, (int, np.integer))
                    and not isinstance(value, (bool, np.bool_))
                    and value in (0, 1)
                )
            )
        )
        .all()
    ):
        raise ValueError("Event clicked values must be booleans or the integers 0/1.")

    frames, labels, groups = [], [], []
    catalog_item_ids = set(catalog["item_id"])

    for (user, slate), rows in events.groupby(["user_id", "slate_id"], sort=False):
        group_name = f"(user_id={user!r}, slate_id={slate!r})"
        context_values = {}
        for field in ("preferred_category", "tier"):
            if rows[field].isna().any() or rows[field].nunique(dropna=False) != 1:
                raise ValueError(
                    f"Event field {field!r} must be constant and non-null within "
                    f"request {group_name}."
                )
            value = rows[field].iloc[0]
            if not _is_non_bool_integer(value):
                raise ValueError(
                    f"Event field {field!r} must be a non-boolean integer in "
                    f"request {group_name}; got {value!r}."
                )
            context_values[field] = value

        shown = rows["item_id"].tolist()
        invalid_shown = [item for item in shown if not _is_non_bool_integer(item)]
        if invalid_shown:
            raise ValueError(
                "Event item_id values must be non-boolean integers in request "
                f"{group_name}; got {invalid_shown!r}."
            )
        unknown_shown = list(
            dict.fromkeys(item for item in shown if item not in catalog_item_ids)
        )
        if unknown_shown:
            raise ValueError(
                f"Events reference unknown item_id value(s) in request "
                f"{group_name}: {unknown_shown!r}."
            )

        histories: list[list] = []
        for raw in rows["prior_clicks"]:
            try:
                parsed = json.loads(raw) if isinstance(raw, str) and raw.strip() else raw
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Event prior_clicks must be a JSON array in request {group_name}."
                ) from exc
            if parsed is None:
                raise ValueError(
                    f"Event prior_clicks must not be null in request {group_name}."
                )
            if isinstance(parsed, np.ndarray):
                parsed = parsed.tolist()
            if not isinstance(parsed, (list, tuple)):
                raise ValueError(
                    f"Event prior_clicks must be an array in request {group_name}."
                )
            invalid_prior = [item for item in parsed if not _is_non_bool_integer(item)]
            if invalid_prior:
                raise ValueError(
                    "Event prior_clicks values must be non-boolean integers in "
                    f"request {group_name}; got {invalid_prior!r}."
                )
            histories.append(list(parsed))
        if any(history != histories[0] for history in histories[1:]):
            raise ValueError(
                f"Event prior_clicks must be constant within request {group_name}."
            )
        prior = histories[0]
        if rows["item_id"].duplicated().any():
            raise ValueError(
                f"Event item_id values must be distinct within request {group_name}."
            )

        context = _Context(
            context_values["preferred_category"],
            context_values["tier"],
            list(prior),
        )

        # Serving featurizes the full catalog because history features need to
        # look up the last-clicked item even when it is not eligible for this
        # slate. Do exactly the same here, then select the items that were shown.
        # Featurizing only ``shown`` quietly zeroes every relationship to a
        # previous click that is not repeated in the current slate.
        full = featurizer.transform(catalog, context)
        full.index = pd.Index(catalog["item_id"], name="item_id")
        frames.append(full.loc[shown].reset_index(drop=True))
        labels.append(rows["clicked"].to_numpy())
        groups.append(rows["user_id"].to_numpy())

    if not frames:
        raise ValueError("No interaction rows to featurize.")
    features = pd.concat(frames, ignore_index=True)
    return features, np.concatenate(labels).astype(bool), np.concatenate(groups)


def run_training(
    store,
    out_dir: Path,
    models=("logistic",),
    label_scope="item",
    min_auc: float = 0.5,
    **_ignored,
) -> dict:
    """Load, featurize, train, and report. Returns a JSON-safe summary."""
    catalog = store.load_table("catalog")
    events = store.load_table("events")

    if label_scope == "slate":
        logger.warning(
            "label_scope='slate': every item of a slate that drew any click is "
            "marked positive, so the model predicts slate engagement rather "
            "than item-level choice."
        )
        events = events.copy()
        events["clicked"] = label_per_slate(events)
        target = "slate_any_click"
    elif label_scope != "item":
        raise ValueError(f"Unknown label_scope {label_scope!r}; use 'item' or 'slate'.")
    else:
        target = "clicked"

    features, labels, groups = build_training_frame(catalog, events, Featurizer())
    result = train(
        features,
        labels,
        groups,
        Path(out_dir),
        models=tuple(models),
        min_auc=min_auc,
        target=target,
    )
    summary = vars(result)
    logger.info("Training summary: %s", summary)
    return summary


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Train a slate scoring model.")
    parser.add_argument(
        "--store", required=True, help="Local store directory (tables/ and artifacts/)."
    )
    parser.add_argument(
        "--out", default=None, help="Artifact output directory (default <store>/artifacts)."
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["logistic"],
        choices=["logistic", "forest", "boosting"],
    )
    parser.add_argument("--label-scope", default="item", choices=["item", "slate"])
    parser.add_argument(
        "--min-auc",
        type=float,
        default=0.5,
        help="Require held-out-user AUC to strictly exceed this floor.",
    )
    args = parser.parse_args(argv)

    from slate.storage import LocalStore

    store = LocalStore(args.store)
    out = Path(args.out or Path(args.store) / "artifacts")
    summary = run_training(
        store,
        out,
        models=args.models,
        label_scope=args.label_scope,
        min_auc=args.min_auc,
    )
    print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
