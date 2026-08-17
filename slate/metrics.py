"""
Evaluation metrics for slates.

AUC is a per-item metric on logged exposures whose presentation unit is the
slate. It answers "can the model separate clicked items from unclicked ones
across the whole dataset". The complementary offline ranking question is:
*within these four exposed items, did a clicked item come out on top?* The
metrics here answer that by ranking inside each logged slate. They diagnose the
scorer on randomized synthetic exposures; they do not evaluate the downstream
constraint policy or claim online lift.

Ties are broken deterministically by item id. Without that, two runs over the
same data can report different numbers purely because rows arrived in a
different order — a metric you cannot reproduce is not a measurement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_GROUP = ("user_id", "slate_id")


def _ranked(group: pd.DataFrame, score_col: str, item_col: str) -> pd.DataFrame:
    """Sort a slate best-first, breaking score ties by item id."""
    return group.sort_values(
        by=[score_col, item_col], ascending=[False, True], kind="mergesort"
    )


def reciprocal_rank(
    group: pd.DataFrame, score_col: str, label_col: str, item_col: str
) -> float | None:
    """1 / (rank of the first clicked item). None if the slate drew no click."""
    ordered = _ranked(group, score_col, item_col)
    positions = np.flatnonzero(ordered[label_col].to_numpy().astype(bool))
    if positions.size == 0:
        return None
    return 1.0 / (int(positions[0]) + 1)


def top_1(
    group: pd.DataFrame, score_col: str, label_col: str, item_col: str
) -> float | None:
    """1.0 if the highest-scored item was clicked. None if nothing was."""
    ordered = _ranked(group, score_col, item_col)
    labels = ordered[label_col].to_numpy().astype(bool)
    if not labels.any():
        return None
    return float(labels[0])


def ndcg(
    group: pd.DataFrame, score_col: str, label_col: str, item_col: str
) -> float | None:
    """
    Normalised discounted cumulative gain over the slate, binary relevance.

    With one click per slate this is a smooth version of top-1: full credit for
    rank 1, decaying with log position. It separates "second place" from "last
    place", which top-1 cannot.
    """
    ordered = _ranked(group, score_col, item_col)
    gains = ordered[label_col].to_numpy().astype(float)
    if not gains.any():
        return None
    discounts = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    ideal = np.sort(gains)[::-1]
    return float((gains * discounts).sum() / (ideal * discounts).sum())


def slate_metrics(
    frame: pd.DataFrame,
    group_cols=DEFAULT_GROUP,
    score_col: str = "score",
    label_col: str = "clicked",
    item_col: str = "item_id",
) -> dict:
    """
    Rank within each slate and average the per-slate metrics.

    Slates with no click are counted but excluded from the averages: there is
    no correct answer to have ranked first, so including them would just
    measure how many slates drew a click.
    """
    missing = {score_col, label_col, item_col, *group_cols} - set(frame.columns)
    if missing:
        raise ValueError(f"Frame is missing column(s): {sorted(missing)}")

    rrs: list[float] = []
    tops: list[float] = []
    ndcgs: list[float] = []
    total = 0
    for _, group in frame.groupby(list(group_cols), sort=False):
        total += 1
        rr = reciprocal_rank(group, score_col, label_col, item_col)
        if rr is None:
            # No click in this slate: there is no correct answer to have ranked
            # first, so the other two metrics are undefined here as well.
            continue
        top = top_1(group, score_col, label_col, item_col)
        gain = ndcg(group, score_col, label_col, item_col)
        assert top is not None and gain is not None  # implied by rr is not None
        rrs.append(rr)
        tops.append(top)
        ndcgs.append(gain)

    if not rrs:
        raise ValueError("No slate contains a click; nothing to evaluate.")

    return {
        "mrr": float(np.mean(rrs)),
        "top_1": float(np.mean(tops)),
        "ndcg": float(np.mean(ndcgs)),
        "slates": total,
        "slates_with_click": len(rrs),
    }


def pointwise_metrics(labels, scores) -> dict:
    """AUC and average precision, for comparison with the slate-level view."""
    from sklearn.metrics import average_precision_score, roc_auc_score

    labels = np.asarray(labels).astype(bool)
    if len(set(labels.tolist())) < 2:
        raise ValueError("Labels contain a single class; AUC is undefined.")
    return {
        "auc": float(roc_auc_score(labels, scores)),
        "average_precision": float(average_precision_score(labels, scores)),
    }


def compare(rows: list[dict], keys: list[str], title: str = "") -> str:
    """Render a small comparison table for experiment output."""
    widths = {k: max(len(k), *(len(f"{r.get(k, '')}") for r in rows)) for k in keys}
    line = "  ".join(k.ljust(widths[k]) for k in keys)
    out = (
        [title, "-" * len(line), line.rstrip(), "-" * len(line)]
        if title
        else [line.rstrip()]
    )
    for row in rows:
        rendered = "  ".join(f"{row.get(k, '')}".ljust(widths[k]) for k in keys)
        out.append(rendered.rstrip())
    return "\n".join(out)
