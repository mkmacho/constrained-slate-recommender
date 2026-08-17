"""
Synthetic catalog and interaction data.

Every test and the demo run on this. Generating data rather than committing a
fixture file keeps the repository free of anything derived from real users, and
makes the properties of the data explicit: the click model below is written
down, so a test can assert that a trained model detects its signal.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

SLATE_SIZE = 4


def make_catalog(
    n_items: int = 60, n_categories: int = 4, n_tiers: int = 2, seed: int = 0
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        {
            "item_id": np.arange(1, n_items + 1),
            "title": [f"Item {i}" for i in range(1, n_items + 1)],
            "category": rng.integers(1, n_categories + 1, n_items),
            "tier": rng.integers(1, n_tiers + 1, n_items),
            "location": rng.integers(1, 4, n_items),
            "popularity": rng.uniform(0, 1, n_items).round(4),
            "cost": rng.integers(100, 900, n_items).astype(float),
            "duration": rng.integers(1, 6, n_items).astype(float),
            "summary": [f"A short description of item {i}." for i in range(1, n_items + 1)],
        }
    )


def make_events(
    catalog: pd.DataFrame, n_users: int = 120, slates_per_user: int = 3, seed: int = 1
) -> pd.DataFrame:
    """
    Simulate users being shown slates and clicking.

    Exposure is randomized within the same hard eligibility boundary as serving:
    a clicked item is never shown again, and none of the eight most recently
    shown items is eligible. Generation refuses once fewer than four items
    remain. This is deliberately not a log of constrained production slates; it
    isolates scorer evaluation from the composition policy.

    The click model is simple: matching category, popularity, low cost, and
    matching tier increase an item's click probability. The training regression
    checks that the resulting data contain learnable signal; it does not claim
    to recover every planted coefficient.
    """
    rng = np.random.default_rng(seed)
    items = catalog.set_index("item_id")
    rows = []

    for user in range(1, n_users + 1):
        preferred = int(rng.integers(1, catalog["category"].max() + 1))
        tier = int(rng.integers(1, catalog["tier"].max() + 1))
        clicked_so_far: list[int] = []
        seen_so_far: list[int] = []

        for slate_no in range(1, slates_per_user + 1):
            never_clicked = catalog.loc[
                ~catalog["item_id"].isin(set(clicked_so_far)), "item_id"
            ].to_numpy()
            if len(never_clicked) < SLATE_SIZE:
                raise ValueError(
                    f"Only {len(never_clicked)} unclicked items remain for user "
                    f"{user}; cannot simulate another slate."
                )
            recent = set(seen_so_far[-2 * SLATE_SIZE :])
            eligible = np.array([item for item in never_clicked if item not in recent])
            if len(eligible) < SLATE_SIZE:
                raise ValueError(
                    f"Only {len(eligible)} eligible items remain after hard "
                    f"click/recent exclusions for user {user}; cannot simulate "
                    "another slate."
                )
            shown = rng.choice(eligible, size=SLATE_SIZE, replace=False)
            prior_clicks = list(clicked_so_far)
            clicks_on_slate: list[int] = []
            for item in shown:
                row = items.loc[item]
                utility = (
                    1.4 * (row["category"] == preferred)
                    + 1.0 * row["popularity"]
                    - 0.0015 * row["cost"]
                    + 0.4 * (row["tier"] == tier)
                    - 1.2
                )
                clicked = rng.random() < 1 / (1 + np.exp(-utility))
                rows.append(
                    {
                        "user_id": user,
                        "slate_id": f"{user}-{slate_no}",
                        "slate_no": slate_no,
                        "item_id": int(item),
                        "preferred_category": preferred,
                        "tier": tier,
                        "clicked": bool(clicked),
                        # Every item was shown in one request and therefore sees the
                        # same pre-request history. Clicks on this slate become
                        # history only for the next slate.
                        "prior_clicks": prior_clicks,
                    }
                )
                if clicked:
                    clicks_on_slate.append(int(item))
            clicked_so_far.extend(clicks_on_slate)
            seen_so_far.extend(int(item) for item in shown)

    return pd.DataFrame(rows)


def write_store(root, catalog: pd.DataFrame, events: pd.DataFrame | None = None):
    """Lay out a LocalStore directory: <root>/tables, <root>/artifacts."""
    from pathlib import Path

    root = Path(root)
    (root / "tables").mkdir(parents=True, exist_ok=True)
    (root / "artifacts").mkdir(parents=True, exist_ok=True)
    catalog.to_csv(root / "tables" / "catalog.csv", index=False)
    if events is not None:
        events.to_csv(root / "tables" / "events.csv", index=False)
    return root
