"""
Slate assembly.

A request arrives with a user context; the service returns a slate of N items.
Getting there is: score every candidate, apply filters in order, then let a
constraint fill whatever places the filters did not decide.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from slate.constraints import ITEM_ID, SCORE, build_constraint
from slate.logging_config import get_logger
from slate.scoring import Scorer

logger = get_logger(__name__)

SLATE_SIZE = 4


class RequestError(ValueError):
    """A client request is malformed or cannot produce a valid slate."""


def _is_non_bool_integer(value) -> bool:
    return isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_))


@dataclass
class Request:
    """One slate request. Unknown fields are rejected at the API boundary."""

    preferred_category: int
    tier: int
    seen: list[int] = field(default_factory=list)
    clicked: list[int] = field(default_factory=list)
    location: int | None = None
    constraint: str | None = None
    seed: int | None = None


def _drop(candidates: pd.DataFrame, exclude) -> pd.DataFrame:
    return candidates[~candidates[ITEM_ID].isin(set(exclude))]


class Filters:
    """
    Ordered candidate filters.

    Clicked and recently seen items are hard exclusions: if too few unseen
    items remain, the request cannot produce a slate. Preference filters such
    as location and descriptive completeness are soft; one that would leave
    fewer than ``min_pool`` candidates is skipped with a log line.
    """

    def __init__(self, catalog: pd.DataFrame, min_pool: int = SLATE_SIZE):
        self.catalog = catalog
        self.min_pool = min_pool

    def _apply(self, candidates, mask, label):
        filtered = candidates[mask]
        if len(filtered) < self.min_pool:
            logger.info(
                "Filter %r would leave %d candidates (< %d); skipping it.",
                label,
                len(filtered),
                self.min_pool,
            )
            return candidates
        return filtered

    def apply(self, candidates: pd.DataFrame, request: Request) -> pd.DataFrame:
        # Never re-show something the user already clicked.
        candidates = _drop(candidates, request.clicked)
        # Nor anything from the last two slates.
        candidates = _drop(candidates, request.seen[-2 * SLATE_SIZE :])

        merged = candidates.merge(self.catalog, on=ITEM_ID, how="left")

        if request.location is not None and "location" in merged.columns:
            merged = self._apply(merged, merged["location"] == request.location, "location")

        # Items missing the descriptive fields a user needs in order to choose
        # between them are poor slate material.
        described = [c for c in ("summary", "cost", "duration") if c in merged.columns]
        if described:
            merged = self._apply(
                merged, merged[described].notna().sum(axis=1) >= 2, "described"
            )

        return merged


class SlateBuilder:
    """Holds the catalog and scorer; builds slates. Safe to share across threads."""

    def __init__(self, catalog: pd.DataFrame, scorer: Scorer):
        missing = {ITEM_ID, "category", "tier"} - set(catalog.columns)
        if missing:
            raise ValueError(f"Catalog is missing required column(s): {sorted(missing)}")
        if SCORE in catalog.columns:
            raise ValueError(f"Catalog column {SCORE!r} is reserved for scorer output.")
        for field_name in (ITEM_ID, "category", "tier"):
            values = catalog[field_name]
            if values.isna().any():
                raise ValueError(f"Catalog {field_name} values must not be null.")
            invalid = [value for value in values if not _is_non_bool_integer(value)]
            if invalid:
                raise ValueError(
                    f"Catalog {field_name} values must be non-boolean integers; "
                    f"got {invalid[:5]!r}."
                )
        if catalog[ITEM_ID].duplicated().any():
            raise ValueError("Catalog item_id values must be unique.")
        if len(catalog) < SLATE_SIZE:
            raise ValueError(
                f"Catalog must contain at least {SLATE_SIZE} items; got {len(catalog)}."
            )
        self.catalog = catalog.reset_index(drop=True)
        self.scorer = scorer
        self.filters = Filters(self.catalog)

    def _validate_scores(self, scored: object) -> pd.DataFrame:
        """Validate and normalize the scorer contract before filtering."""
        if not isinstance(scored, pd.DataFrame):
            raise ValueError("Scorer output must be a pandas DataFrame.")
        if scored.columns.duplicated().any():
            raise ValueError("Scorer output column names must be unique.")

        missing_columns = {ITEM_ID, SCORE} - set(scored.columns)
        if missing_columns:
            raise ValueError(
                f"Scorer output is missing required column(s): {sorted(missing_columns)}"
            )

        item_ids = scored[ITEM_ID]
        if item_ids.isna().any():
            raise ValueError("Scorer output item_id values must not be null.")
        if item_ids.duplicated().any():
            raise ValueError("Scorer output item_id values must be unique.")

        catalog_ids = self.catalog[ITEM_ID]
        unknown_count = int((~item_ids.isin(catalog_ids)).sum())
        missing_count = int((~catalog_ids.isin(item_ids)).sum())
        if unknown_count or missing_count:
            raise ValueError(
                "Scorer output must cover exactly the catalog item_ids; "
                f"missing={missing_count}, unknown={unknown_count}."
            )

        scores = scored[SCORE]
        if (
            not pd.api.types.is_numeric_dtype(scores.dtype)
            or pd.api.types.is_bool_dtype(scores.dtype)
            or pd.api.types.is_complex_dtype(scores.dtype)
        ):
            raise ValueError("Scorer output score values must be real numeric values.")

        validated = scored[[ITEM_ID, SCORE]].copy()
        try:
            validated[SCORE] = scores.to_numpy(dtype=float, na_value=np.nan)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(
                "Scorer output score values must be representable as floats."
            ) from exc

        # NaN and infinities remain deliberate inputs: softmax_sample gives
        # them no preference weight (or samples uniformly if none is finite).
        return validated

    def build(self, request: Request) -> dict:
        rng = np.random.default_rng(request.seed)
        constraint = build_constraint(request.constraint, rng)

        scored = self._validate_scores(self.scorer.score(self.catalog, request))
        candidates = self.filters.apply(scored[[ITEM_ID, SCORE]], request)
        if candidates.empty:
            raise RequestError("No candidates remain after filtering.")
        eligible = candidates[[ITEM_ID, SCORE]]

        chosen: list = []
        chosen += constraint.fill(
            eligible,
            self.catalog,
            chosen,
            SLATE_SIZE - len(chosen),
            rng,
            preferred_category=request.preferred_category,
        )

        slate = self._finalize(chosen, eligible, rng)
        return {
            "constraint": constraint.name,
            "slate": self._describe(slate),
        }

    def _finalize(self, chosen, eligible, rng) -> list:
        """Guarantee exactly ``SLATE_SIZE`` distinct items from the eligible pool."""
        eligible_ids = set(eligible[ITEM_ID])
        slate = [
            item
            for item in dict.fromkeys(chosen)
            if item is not None and item in eligible_ids
        ]

        if len(slate) > SLATE_SIZE:
            logger.error("Constraint produced %d items; truncating.", len(slate))
            slate = slate[:SLATE_SIZE]

        if len(slate) < SLATE_SIZE:
            logger.error("Slate short by %d; topping up.", SLATE_SIZE - len(slate))
            spare = eligible[~eligible[ITEM_ID].isin(set(slate))]
            from slate.constraints import softmax_sample

            slate += softmax_sample(spare, SLATE_SIZE - len(slate), rng)

        if len(slate) < SLATE_SIZE:
            raise RequestError(
                f"Only {len(eligible_ids)} eligible item(s) remain; "
                f"need {SLATE_SIZE} to build a slate."
            )
        return slate

    def _describe(self, item_ids: list) -> list[dict]:
        rows = self.catalog[self.catalog[ITEM_ID].isin(item_ids)]
        # Preserve the order the constraint chose.
        order = {item: i for i, item in enumerate(item_ids)}
        rows = rows.sort_values(by=ITEM_ID, key=lambda s: s.map(order))
        # Cast first: numeric columns cannot hold ``None`` and would otherwise
        # retain NaN or infinities, which Flask emits as non-standard JSON.
        rows = rows.astype(object).replace([np.inf, -np.inf], None)
        rows = rows.where(rows.notna(), None)
        records: list[dict] = rows.to_dict(orient="records")
        return records
