"""
Feature construction, shared by training and serving.

Both paths call the same ``transform``. That is deliberate and it is the point
of the module: when training and serving each build their own version of a
feature, the two definitions drift, and the model is then scored on one
quantity and deployed against another. The bug is invisible — no error, no
alert, just a model that performs worse in production than in the notebook.
"""

from __future__ import annotations

import pandas as pd

from slate.logging_config import get_logger

logger = get_logger(__name__)

CATEGORICAL = ("category", "tier")


class Featurizer:
    """
    Builds the model matrix from a catalog plus a user context.

    ``numeric_fields`` are taken from the catalog as-is. Categoricals are
    one-hot encoded. Context features describe the relationship between the
    item and the request, and are computed identically in both paths.
    """

    def __init__(self, numeric_fields: list[str] | None = None):
        self.numeric_fields = list(numeric_fields or ["popularity", "cost", "duration"])

    def transform(self, catalog: pd.DataFrame, context) -> pd.DataFrame:
        """
        ``context`` needs ``preferred_category``, ``tier`` and ``clicked``.
        Both a Request and a row-wise training context satisfy that.
        """
        frame = pd.DataFrame(index=catalog.index)

        for field in self.numeric_fields:
            frame[field] = catalog[field] if field in catalog.columns else 0.0

        for field in CATEGORICAL:
            if field in catalog.columns:
                dummies = pd.get_dummies(catalog[field], prefix=field)
                frame = pd.concat([frame, dummies], axis=1)

        # Relationship between the item and what the user asked for.
        frame["category_match"] = (
            catalog["category"] == context.preferred_category
        ).astype(int)
        frame["tier_match"] = (catalog["tier"] == context.tier).astype(int)

        # Relationship between the item and what the user has already done.
        # Defined once, here, so the serving path cannot invent its own version.
        clicked = getattr(context, "clicked", None) or []
        last = clicked[-1] if clicked else None
        frame["follows_click"] = int(last is not None)
        if last is not None and last in set(catalog["item_id"]):
            row = catalog.loc[catalog["item_id"] == last].iloc[0]
            frame["same_category_as_last_click"] = (
                catalog["category"] == row["category"]
            ).astype(int)
            frame["same_tier_as_last_click"] = (catalog["tier"] == row["tier"]).astype(int)
        else:
            frame["same_category_as_last_click"] = 0
            frame["same_tier_as_last_click"] = 0

        frame["n_clicks"] = len(clicked)
        return frame.astype(float)
