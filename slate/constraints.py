"""
Slate constraints.

A constraint decides *how* the remaining places on a slate are filled once
filtering has narrowed the candidates. Each one samples with weights derived
from a score column, so a constraint shapes the composition of a slate without
throwing away the ranking that the model produced.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Protocol

import numpy as np
import pandas as pd

from slate.logging_config import get_logger

logger = get_logger(__name__)

ITEM_ID = "item_id"
SCORE = "score"

# exp() of anything below this underflows to zero, which is the behaviour we
# want; clipping keeps numpy from warning about it.
_MIN_EXPONENT = -700.0


def softmax_sample(scored: pd.DataFrame, n: int, rng: np.random.Generator) -> list:
    """
    Draw ``n`` distinct item ids with softmax(score) weights.

    Numerically stable: scores are shifted by their maximum before
    exponentiation, so a large constant offset cannot overflow to ``inf`` and
    produce NaN probabilities. Non-finite scores start with no preference
    weight. A negligible floor is added only if a without-replacement draw
    needs otherwise weightless items; if nothing is finite, the draw is uniform.
    """
    items = scored[ITEM_ID].to_numpy()
    n = min(n, len(items))
    if n <= 0:
        return []

    scores = scored[SCORE].to_numpy(dtype=float)
    finite = np.isfinite(scores)

    if finite.any():
        if not finite.all():
            logger.warning(
                "%d of %d scores are not finite; assigning no preference weight.",
                int((~finite).sum()),
                len(scores),
            )
        shifted = np.where(finite, scores - scores[finite].max(), -np.inf)
        weights = np.exp(
            np.clip(shifted, _MIN_EXPONENT, 0.0), where=finite, out=np.zeros_like(scores)
        )
    else:
        logger.warning("No finite scores; sampling uniformly.")
        weights = np.ones_like(scores)

    # `replace=False` needs at least n strictly-positive weights.
    if int((weights > 0).sum()) < n:
        weights = weights + 1e-12

    return list(rng.choice(items, size=n, replace=False, p=weights / weights.sum()))


class Constraint(Protocol):
    name: str

    def fill(
        self,
        scored: pd.DataFrame,
        catalog: pd.DataFrame,
        chosen: list,
        places: int,
        rng: np.random.Generator,
        *,
        preferred_category: int,
    ) -> list:
        """Return up to ``places`` new item ids to add to the slate."""


class OpenConstraint:
    """No composition rule: sample purely by score."""

    name = "open"

    def fill(self, scored, catalog, chosen, places, rng, *, preferred_category):
        return softmax_sample(scored, places, rng)


class QuotaConstraint:
    """
    Reserve a share of the slate for a preferred category.

    ``quota`` places go to items whose ``category`` matches ``preferred``; the
    remainder is drawn from everything else, so the slate stays anchored to the
    user's stated interest without collapsing onto it. Places already filled by
    matching items count against the quota.
    """

    name = "quota"

    def __init__(self, quota: int = 3, category_field: str = "category"):
        self.quota = quota
        self.category_field = category_field

    def fill(self, scored, catalog, chosen, places, rng, *, preferred_category):
        by_id = catalog.set_index(ITEM_ID)[self.category_field]

        already = sum(
            1
            for item in chosen
            if item in by_id.index and by_id.loc[item] == preferred_category
        )
        want_matching = max(0, min(self.quota - already, places))

        matching_ids = set(
            catalog.loc[catalog[self.category_field] == preferred_category, ITEM_ID]
        )

        picked = softmax_sample(
            scored[scored[ITEM_ID].isin(matching_ids)], want_matching, rng
        )
        remaining = scored[~scored[ITEM_ID].isin(set(picked) | matching_ids)]
        picked += softmax_sample(remaining, places - len(picked), rng)

        # If one side ran dry, top up from whatever is left rather than
        # returning a short slate.
        if len(picked) < places:
            leftovers = scored[~scored[ITEM_ID].isin(set(picked))]
            picked += softmax_sample(leftovers, places - len(picked), rng)
        return picked


class CoverageConstraint:
    """
    Spread the slate across (category-match, tier) cells.

    Walks the uncovered cells in priority order, sampling a score-weighted
    candidate from each, then falls back to unconstrained sampling once every
    attainable cell is represented. Useful when the goal is breadth rather
    than depth.
    """

    name = "coverage"

    def __init__(self, category_field: str = "category", tier_field: str = "tier"):
        self.category_field = category_field
        self.tier_field = tier_field

    def _cells_present(self, catalog, chosen, preferred):
        present = set()
        rows = catalog[catalog[ITEM_ID].isin(chosen)]
        for _, row in rows.iterrows():
            present.add((row[self.category_field] == preferred, row[self.tier_field]))
        return present

    def fill(self, scored, catalog, chosen, places, rng, *, preferred_category):
        tiers = sorted(catalog[self.tier_field].unique())
        wanted = [(in_pref, tier) for in_pref in (True, False) for tier in tiers]
        uncovered = [
            c
            for c in wanted
            if c not in self._cells_present(catalog, chosen, preferred_category)
        ]

        picked: list = []
        available = scored
        for in_pref, tier in uncovered:
            if len(picked) >= places or available.empty:
                break
            match = catalog[
                ((catalog[self.category_field] == preferred_category) == in_pref)
                & (catalog[self.tier_field] == tier)
            ][ITEM_ID]
            pool = available[available[ITEM_ID].isin(set(match))]
            if pool.empty:
                logger.info(
                    "No eligible candidate for coverage cell (%s, %r); relaxing it.",
                    in_pref,
                    tier,
                )
                continue
            drawn = softmax_sample(pool, 1, rng)
            picked += drawn
            available = available[~available[ITEM_ID].isin(set(drawn))]

        # Missing cells relax into the remaining pool, but only after every
        # attainable uncovered cell has received a place.
        if len(picked) < places:
            picked += softmax_sample(available, places - len(picked), rng)
        return picked


CONSTRAINTS: dict[str, Callable[[], Constraint]] = {
    OpenConstraint.name: OpenConstraint,
    QuotaConstraint.name: QuotaConstraint,
    CoverageConstraint.name: CoverageConstraint,
}


def build_constraint(name: str | None, rng: np.random.Generator) -> Constraint:
    """
    Resolve a constraint by name. ``None`` picks one at random; an unknown
    name is an error rather than a silent fallback, because silently
    substituting a different rule makes the response impossible to interpret.
    """
    if name is None:
        name = str(rng.choice(sorted(CONSTRAINTS)))
        logger.info("No constraint requested; using %r.", name)
    elif name not in CONSTRAINTS:
        raise ValueError(
            f"Unknown constraint {name!r}; expected one of {sorted(CONSTRAINTS)}"
        )
    return CONSTRAINTS[name]()
