"""
Generate the documentation charts into ``docs/images``.

    uv run python scripts/make_charts.py

Everything is produced in-process from ``slate.synth`` — no store, credentials,
or network — and every random draw is seeded. A canonical refresh is
deterministic in a fixed environment. The generated manifest binds artifacts to
their source and lock file without assuming floating-point SVG output is
byte-identical across operating systems.

Two constraints shape the styling:

*Transparent background.* These SVGs are read on a page whose colour the chart
cannot know: a README renders light or dark depending on the reader. So the
figure paints no panel, and every colour has to clear 3:1 contrast against both
a white and a near-black page. That rules out the light and the dark end of a
normal palette and leaves the mid-tones — including for text, where the best
achievable ratio against both extremes at once is about 4.2:1.

*The three series colours are fixed and ordered.* Blue is always ``open``,
orange always ``quota``, green always ``coverage``, in every panel of every
figure. Colour follows the thing, never its rank; the worst pair of these three
stays 9.4 apart in OKLab (x100) under simulated deuteranopia, which is what
makes them separable without relying on the legend.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.patches import PathPatch
from matplotlib.path import Path as MplPath
from matplotlib.ticker import MultipleLocator, PercentFormatter
from sklearn.base import clone
from sklearn.model_selection import cross_val_predict

from slate.cli import build_training_frame
from slate.constraints import ITEM_ID, SCORE
from slate.features import Featurizer
from slate.metrics import pointwise_metrics, slate_metrics
from slate.recommender import SLATE_SIZE, Request, SlateBuilder
from slate.scoring import ModelScorer
from slate.synth import make_catalog, make_events
from slate.training import MODELS, build_pipeline, make_cv

# No pyplot anywhere in this file: figures are built through the object-oriented
# Figure API, so nothing depends on a global "current figure" and two charts can
# never scribble on each other. Agg is set for the same reason a headless job
# sets it — there is no display and none is wanted.
matplotlib.use("Agg")
# A fixed salt makes the internal SVG element ids deterministic; without it the
# same figure produces a different file on every run and every chart is a diff.
matplotlib.rcParams["svg.hashsalt"] = "slate-recommender"

ROOT = Path(__file__).resolve().parents[1]
DOCS_IMAGES = ROOT / "docs" / "images"
DEMO_PATH = ROOT / "demo" / "index.html"
GENERATED_MANIFEST = ROOT / "docs" / "generated-artifacts.json"
GENERATOR_INPUTS = (
    "pyproject.toml",
    "uv.lock",
    "scripts/make_charts.py",
    "slate/cli.py",
    "slate/constraints.py",
    "slate/features.py",
    "slate/metrics.py",
    "slate/recommender.py",
    "slate/scoring.py",
    "slate/synth.py",
    "slate/training.py",
)
GENERATED_ARTIFACTS = (
    "docs/images/model-calibration.svg",
    "docs/images/slate-composition.svg",
    "demo/index.html",
)

# Mid-tone inks. The number after each is (contrast on white, on near-black);
# both stay at or above 3:1, which is the whole reason they are this grey.
TITLE_INK = "#6e6e6a"  # 5.1 / 3.4 — headings only, which are large text
BODY_INK = "#7c7c78"  # 4.2 / 4.2 — the dual-background optimum
MUTED_INK = "#8e8e88"  # 3.3 / 5.3 — ticks, gridlines, reference lines

# Validated as a set for colour-vision deficiency separation and for 3:1
# contrast against both a white and a near-black surface.
SERIES = {"open": "#2a78d6", "quota": "#d95926", "coverage": "#199e70"}
CONSTRAINT_ORDER = ("open", "quota", "coverage")
CANONICAL_SLATES = 350
CANONICAL_USERS = 1000

BAR_CAP_PT = 17.0  # bars never fill their slot; the leftover is the spacer
CORNER_PT = 3.0  # rounded cap on the data end, square foot on the baseline


# --------------------------------------------------------------------------- #
# Drawing helpers
# --------------------------------------------------------------------------- #


def _points_to_data(ax, points: float) -> tuple[float, float]:
    """
    Length in typographic points -> (dx, dy) in data units.

    Axis limits must already be set. Converting separately per axis is the
    point: a corner radius that is constant in data units would be squashed
    into an oval by whatever aspect the axes happen to have.
    """
    pixels = points * ax.figure.dpi / 72.0
    (x0, y0), (x1, y1) = ax.transData.inverted().transform([(0.0, 0.0), (pixels, pixels)])
    return abs(x1 - x0), abs(y1 - y0)


def _rounded_column(ax, x: float, width: float, height: float, color: str) -> None:
    """A column with a rounded data end and a square foot on the baseline."""
    if height <= 0:
        return
    rx, ry = _points_to_data(ax, CORNER_PT)
    rx, ry = min(rx, width / 2.0), min(ry, height)
    left, right, top = x, x + width, height
    verts = [
        (left, 0.0),
        (left, top - ry),
        (left, top),
        (left + rx, top),
        (right - rx, top),
        (right, top),
        (right, top - ry),
        (right, 0.0),
        (left, 0.0),
    ]
    codes = [
        MplPath.MOVETO,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CURVE3,
        MplPath.CURVE3,
        MplPath.LINETO,
        MplPath.CLOSEPOLY,
    ]
    ax.add_patch(
        PathPatch(MplPath(verts, codes), facecolor=color, edgecolor="none", zorder=3)
    )


def _style(ax, *, ylabel: str = "", ymax: float | None = None) -> None:
    """Recessive chrome: hairline horizontal grid, one baseline, no box."""
    ax.set_facecolor("none")
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(MUTED_INK)
    ax.spines["bottom"].set_linewidth(1.0)
    ax.spines["bottom"].set_alpha(0.55)
    ax.tick_params(colors=BODY_INK, labelsize=8, length=0, pad=5)
    ax.yaxis.grid(True, color=MUTED_INK, linewidth=1.0, alpha=0.28)
    ax.set_axisbelow(True)
    if ylabel:
        ax.set_ylabel(ylabel, color=BODY_INK, fontsize=8.5, labelpad=8)
    if ymax is not None:
        ax.set_ylim(0.0, ymax)


def _grouped_columns(
    ax,
    labels: list[str],
    shares: dict[str, np.ndarray],
    *,
    ymax: float,
    highlight: tuple[str, int] | None = None,
    ylabel: str = "",
) -> None:
    """
    One group of columns per x label, one column per constraint.

    ``highlight`` direct-labels a single column — the one the panel is about.
    Labelling all fifteen would be unreadable, and the axis already carries the
    rest.
    """
    n = len(shares)
    ax.set_xlim(-0.5, len(labels) - 0.5)
    _style(ax, ylabel=ylabel, ymax=ymax)

    slot, _ = _points_to_data(ax, BAR_CAP_PT)
    gap, _ = _points_to_data(ax, 3.0)  # the spacer between touching columns
    width = min(slot, (0.78 - (n - 1) * gap) / n)
    for index, (name, values) in enumerate(shares.items()):
        offset = (index - (n - 1) / 2.0) * (width + gap)
        for position, value in enumerate(values):
            _rounded_column(ax, position + offset - width / 2.0, width, value, SERIES[name])
            if highlight == (name, position):
                ax.annotate(
                    f"{value:.0%}",
                    (position + offset, value),
                    textcoords="offset points",
                    xytext=(0, 5),
                    ha="center",
                    va="bottom",
                    fontsize=8.5,
                    color=BODY_INK,
                    fontweight="bold",
                )

    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels)
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))


def _panel_title(ax, title: str, note: str) -> None:
    ax.set_title(
        title, color=TITLE_INK, fontsize=10.5, fontweight="bold", loc="left", pad=18
    )
    ax.annotate(
        note,
        (0.0, 1.02),
        xycoords="axes fraction",
        ha="left",
        va="bottom",
        fontsize=8.5,
        color=BODY_INK,
    )


def _figure_header(fig: Figure, title: str, subtitle: str) -> None:
    fig.patch.set_alpha(0.0)
    fig.text(
        0.012, 0.955, title, fontsize=13.5, fontweight="bold", color=TITLE_INK, va="top"
    )
    fig.text(0.012, 0.895, subtitle, fontsize=9, color=BODY_INK, va="top")


def _series_legend(fig: Figure, names=CONSTRAINT_ORDER, y: float = 0.955) -> None:
    handles = [
        PathPatch(MplPath([(0, 0)]), facecolor=SERIES[n], edgecolor="none", label=n)
        for n in names
    ]
    legend = fig.legend(
        handles=handles,
        labels=list(names),
        loc="upper right",
        bbox_to_anchor=(0.988, y),
        ncols=len(names),
        frameon=False,
        handlelength=1.0,
        handleheight=1.0,
        columnspacing=1.4,
        handletextpad=0.5,
        fontsize=9,
    )
    for text in legend.get_texts():
        text.set_color(BODY_INK)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #


def fit_scorer(catalog: pd.DataFrame, events: pd.DataFrame):
    """
    Fit a reference class-weighted pipeline and wrap it in the serving scorer.

    This uses the same ``build_pipeline`` as the training entrypoint at the
    grid's default hyperparameters; unlike ``slate-train``, it does not run
    hyperparameter selection or the publication gate. The charts are about
    behaviour, not a production artifact. Passing the training frame's columns into
    ``ModelScorer`` is what the ``.schema`` file does in production.
    """
    featurizer = Featurizer()
    features, labels, groups = build_training_frame(catalog, events, featurizer)
    pipeline = build_pipeline(clone(MODELS["logistic"][0]))
    pipeline.fit(features, labels)
    scorer = ModelScorer(pipeline, list(features.columns), featurizer)
    return scorer, features, labels, groups


def make_builder(catalog: pd.DataFrame, scorer) -> SlateBuilder:
    """Build the exact service path used by ``create_app``."""
    return SlateBuilder(catalog, scorer)


def sweep_constraints(
    builder: SlateBuilder, catalog: pd.DataFrame, n_slates: int = 400, seed: int = 7
) -> pd.DataFrame:
    """
    Build the same request under each constraint and record what came back.

    Every constraint sees an identical (preferred category, tier, seed)
    sequence, so the three columns of every chart are paired: any difference
    between them is the constraint and nothing else.
    """
    rng = np.random.default_rng(seed)
    categories = sorted(catalog["category"].unique())
    tiers = sorted(catalog["tier"].unique())
    rows = []

    for trial in range(n_slates):
        preferred = int(rng.choice(categories))
        tier = int(rng.choice(tiers))

        # The score depends on the request, not on the constraint, so rank the
        # catalog once and let all three slates be read against the same ruler.
        probe = Request(preferred_category=preferred, tier=tier, seed=trial)
        scored = builder.scorer.score(catalog, probe)
        rank = dict(
            zip(
                scored[ITEM_ID],
                scored[SCORE].rank(ascending=False, method="first"),
                strict=True,
            )
        )

        for name in CONSTRAINT_ORDER:
            slate = builder.build(
                Request(
                    preferred_category=preferred, tier=tier, constraint=name, seed=trial
                )
            )["slate"]
            matching = [item for item in slate if item["category"] == preferred]
            cells = {(item["category"] == preferred, item["tier"]) for item in slate}
            rows.append(
                {
                    "constraint": name,
                    "trial": trial,
                    "n_preferred": len(matching),
                    "n_cells": len(cells),
                    "ranks": [rank[item[ITEM_ID]] for item in slate],
                }
            )

    frame = pd.DataFrame(rows)
    # Fail loudly rather than publish a chart of three identical constraints:
    # if quota is not holding more places for the preferred category than open,
    # the composition rule is not reaching the constraint at all.
    held = frame.groupby("constraint")["n_preferred"].mean()
    if held["quota"] <= held["open"]:
        raise RuntimeError(
            f"quota reserved no more places than open ({held['quota']:.2f} vs "
            f"{held['open']:.2f}); the preferred category is not reaching the "
            "constraint, so these charts would describe a degraded path."
        )
    return frame


def _share_by(frame: pd.DataFrame, column: str, values) -> dict[str, np.ndarray]:
    """Share of slates per value of ``column``, one row per constraint."""
    out = {}
    for name in CONSTRAINT_ORDER:
        counts = frame.loc[frame["constraint"] == name, column].value_counts()
        total = counts.sum()
        out[name] = np.array([counts.get(v, 0) / total for v in values])
    return out


def _rank_buckets(frame: pd.DataFrame, edges: list[int]) -> dict[str, np.ndarray]:
    """Share of slate places whose item fell in each score-rank bucket."""
    out = {}
    for name in CONSTRAINT_ORDER:
        ranks = np.concatenate(frame.loc[frame["constraint"] == name, "ranks"].to_numpy())
        counts = np.histogram(ranks, bins=edges)[0]
        out[name] = counts / counts.sum()
    return out


def out_of_fold_scores(
    features: pd.DataFrame,
    labels: np.ndarray,
    groups: np.ndarray,
    *,
    class_weight: str | None,
):
    """
    Cross-validated predictions, folds split by user.

    In-sample predicted probabilities would draw a calibration curve that is
    partly memory. These are out-of-fold, through the same group-aware splitter
    the training code uses, so no user contributes to the model that scores them.
    """
    pipeline = build_pipeline(clone(MODELS["logistic"][0]))
    pipeline.set_params(classifier__class_weight=class_weight)
    return cross_val_predict(
        pipeline,
        features,
        labels,
        groups=groups,
        cv=make_cv(groups),
        method="predict_proba",
    )[:, 1]


def _decile_table(scores: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """Mean predicted probability against observed click rate, by decile."""
    frame = pd.DataFrame({"score": scores, "clicked": labels.astype(float)})
    frame["decile"] = pd.qcut(frame["score"], 10, labels=False, duplicates="drop")
    return (
        frame.groupby("decile")
        .agg(
            predicted=("score", "mean"), observed=("clicked", "mean"), n=("clicked", "size")
        )
        .reset_index()
    )


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #


def figure_composition(sweep: pd.DataFrame, n_slates: int) -> Figure:
    """What each constraint does to the composition of a slate."""
    fig = Figure(figsize=(12.6, 4.35))
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.05, right=0.988, top=0.70, bottom=0.155, wspace=0.28)

    _figure_header(
        fig,
        "One request, three constraints",
        f"{n_slates:,} slates per constraint, identical requests and seeds across "
        "the three — the only difference is the composition rule.",
    )
    _series_legend(fig)

    # One scale across the three panels. Every panel is a share, and a reader
    # comparing a 100% guarantee against a 30% tendency should not have to check
    # the axis first.
    ymax = 1.12

    preferred = _share_by(sweep, "n_preferred", range(SLATE_SIZE + 1))
    _grouped_columns(
        axes[0],
        [str(i) for i in range(SLATE_SIZE + 1)],
        preferred,
        ymax=ymax,
        highlight=("quota", 3),
        ylabel="share of slates",
    )
    _panel_title(
        axes[0],
        "Items from the preferred category",
        "quota reserves three places; open only leans that way",
    )
    axes[0].set_xlabel("items out of 4", color=BODY_INK, fontsize=8.5, labelpad=6)

    cells = _share_by(sweep, "n_cells", range(1, SLATE_SIZE + 1))
    _grouped_columns(
        axes[1],
        [str(i) for i in range(1, SLATE_SIZE + 1)],
        cells,
        ymax=ymax,
        highlight=("coverage", 3),
        ylabel="share of slates",
    )
    _panel_title(
        axes[1],
        "Distinct (category-match × tier) cells",
        "coverage spends its places on breadth",
    )
    axes[1].set_xlabel("cells filled out of 4", color=BODY_INK, fontsize=8.5, labelpad=6)

    edges = [0, 5, 15, 30, 60]
    buckets = _rank_buckets(sweep, edges)
    _grouped_columns(
        axes[2],
        ["1-5", "6-15", "16-30", "31-60"],
        buckets,
        ymax=ymax,
        highlight=("open", 0),
        ylabel="share of slate places",
    )
    _panel_title(
        axes[2], "Rank of the chosen items", "no constraint simply takes the top four"
    )
    axes[2].set_xlabel(
        "score rank within the catalog", color=BODY_INK, fontsize=8.5, labelpad=6
    )
    return fig


def figure_calibration(
    shipped: np.ndarray,
    unweighted: np.ndarray,
    labels: np.ndarray,
    headline: str,
    curve_labels: tuple[str, str],
) -> Figure:
    """Does the score separate clicks, and does its level mean anything?"""
    fig = Figure(figsize=(11.0, 4.6))
    # The right panel is square (equal aspect is what makes distance from the
    # diagonal readable), so it is given a narrower slot than the left one.
    axes = fig.subplots(1, 2, width_ratios=[1.75, 1.0])
    fig.subplots_adjust(left=0.068, right=0.99, top=0.70, bottom=0.145, wspace=0.22)

    _figure_header(fig, "What the trained model's score is worth", headline)

    # Left: the separation itself.
    ax = axes[0]
    bins = np.linspace(0.0, 1.0, 21)
    peaks = []
    for name, mask, color in (
        ("clicked", labels, SERIES["open"]),
        ("not clicked", ~labels, SERIES["quota"]),
    ):
        counts = np.histogram(shipped[mask], bins=bins)[0]
        share = counts / counts.sum()
        ax.stairs(share, bins, fill=True, color=color, alpha=0.13, zorder=2)
        ax.stairs(share, bins, color=color, linewidth=2.0, zorder=3)
        peaks.append((name, int(np.argmax(share)), share))
    ax.set_xlim(0.0, 1.0)
    _style(ax, ylabel="share of the class", ymax=max(s.max() for _, _, s in peaks) * 1.3)
    ax.yaxis.set_major_locator(MultipleLocator(0.05))
    # Named on the curve as well as in the shape: two series, and the reader
    # should never have to match a colour to a key to read the panel.
    for name, peak, share in peaks:
        ax.annotate(
            name,
            ((bins[peak] + bins[peak + 1]) / 2.0, share[peak]),
            textcoords="offset points",
            xytext=(0, 8),
            ha="center",
            fontsize=9,
            color=BODY_INK,
            fontweight="bold",
        )
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    _panel_title(
        ax,
        "Score distribution by outcome",
        "where the two curves overlap, the score cannot separate them",
    )
    ax.set_xlabel(
        "predicted click probability, out of fold", color=BODY_INK, fontsize=8.5, labelpad=6
    )

    # Right: the level, decile by decile.
    ax = axes[1]
    ax.plot([0, 1], [0, 1], color=MUTED_INK, linewidth=1.0, alpha=0.7, zorder=1)
    ax.annotate(
        "perfectly calibrated",
        (0.99, 0.99),
        rotation=45,
        rotation_mode="anchor",
        ha="right",
        va="baseline",
        textcoords="offset points",
        xytext=(0, 4),
        fontsize=8,
        color=MUTED_INK,
    )
    for table, color, label in (
        (_decile_table(shipped, labels), SERIES["open"], curve_labels[0]),
        (_decile_table(unweighted, labels), SERIES["coverage"], curve_labels[1]),
    ):
        ax.plot(
            table["predicted"],
            table["observed"],
            color=color,
            linewidth=2.0,
            marker="o",
            markersize=7,
            markeredgewidth=0,
            zorder=3,
            label=label,
        )
    ax.set_xlim(0.0, 1.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_aspect("equal")
    _style(ax, ylabel="observed click rate")
    ax.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.set_yticks([0.0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    legend = ax.legend(
        loc="upper left",
        frameon=False,
        fontsize=8.5,
        handlelength=1.2,
        handletextpad=0.5,
        borderaxespad=0.0,
        labelspacing=0.35,
    )
    for text in legend.get_texts():
        text.set_color(BODY_INK)
    _panel_title(
        ax,
        "Predicted against observed",
        "weighting changes the level; discrimination is similar",
    )
    ax.set_xlabel(
        "mean predicted probability, by decile", color=BODY_INK, fontsize=8.5, labelpad=6
    )
    return fig


# --------------------------------------------------------------------------- #
# Entrypoint
# --------------------------------------------------------------------------- #


def save(fig: Figure, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    # metadata Date=None keeps a regenerated file byte-identical when nothing
    # about the data changed, so the diff means something.
    fig.savefig(path, format="svg", transparent=True, metadata={"Date": None})
    # Matplotlib emits trailing spaces on wrapped SVG path lines. Strip only
    # line-end whitespace so repository preflight checks remain meaningful.
    rendered = "\n".join(line.rstrip() for line in path.read_text().splitlines())
    path.write_text(f"{rendered}\n")
    return path


def demo_payload(builder: SlateBuilder, catalog: pd.DataFrame, request: Request) -> dict:
    """
    The JSON embedded in ``demo/index.html``: one request, three constraints.

    The demo page ships as a single file with no network access, so its example
    data has to be baked in — but baked-in data that was written by hand is a
    mock-up, not a demo. This is the recommender's own output, and the rank
    beside each item is the scorer's ranking of the whole catalog, which is
    what makes the constraint's job visible: none of the three simply takes the
    top four.
    """
    scored = builder.scorer.score(catalog, request)
    ranking = scored.sort_values(by=[SCORE, ITEM_ID], ascending=[False, True])
    rank = {int(item): i + 1 for i, item in enumerate(ranking[ITEM_ID])}
    score = dict(zip(scored[ITEM_ID], scored[SCORE], strict=True))

    slates = []
    for name in CONSTRAINT_ORDER:
        built = builder.build(Request(**{**vars(request), "constraint": name}))
        slates.append(
            {
                "constraint": built["constraint"],
                "items": [
                    {
                        "item_id": int(item[ITEM_ID]),
                        "title": item["title"],
                        "category": int(item["category"]),
                        "tier": int(item["tier"]),
                        "cost": int(item["cost"]),
                        "duration": int(item["duration"]),
                        "popularity": round(float(item["popularity"]), 3),
                        "rank": rank[int(item[ITEM_ID])],
                        "score": round(float(score[int(item[ITEM_ID])]), 3),
                    }
                    for item in built["slate"]
                ],
            }
        )

    return {
        "generated_by": "uv run python scripts/make_charts.py --refresh",
        "request": {k: v for k, v in vars(request).items() if v not in (None, [])},
        "catalog": {
            "items": int(len(catalog)),
            "categories": int(catalog["category"].nunique()),
            "tiers": int(catalog["tier"].nunique()),
        },
        "scorer": "ModelScorer (class-weighted logistic reference configuration)",
        "slates": slates,
    }


def write_demo_payload(path: Path, payload: dict) -> Path:
    """Replace only the generated JSON block in the self-contained demo."""
    opening = '<script type="application/json" id="demo-data">\n'
    closing = "\n</script>"
    document = path.read_text()
    before, separator, rest = document.partition(opening)
    if not separator:
        raise ValueError(f"No demo-data script tag found in {path}.")
    _old_payload, separator, after = rest.partition(closing)
    if not separator:
        raise ValueError(f"Demo-data script tag is not closed in {path}.")
    rendered = json.dumps(payload, indent=2)
    path.write_text(f"{before}{opening}{rendered}{closing}{after}")
    return path


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_fingerprint() -> str:
    digest = hashlib.sha256()
    for relative in GENERATOR_INPUTS:
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update((ROOT / relative).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def write_generated_manifest() -> Path:
    """Bind committed artifacts to their generator inputs without OS rendering."""
    payload = {
        "source_fingerprint": _source_fingerprint(),
        "generator_inputs": list(GENERATOR_INPUTS),
        "parameters": {
            "slates": CANONICAL_SLATES,
            "users": CANONICAL_USERS,
        },
        "artifacts": {
            relative: _sha256(ROOT / relative) for relative in GENERATED_ARTIFACTS
        },
    }
    GENERATED_MANIFEST.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return GENERATED_MANIFEST


def check_generated_manifest() -> None:
    """Fail when code or an artifact moved since the last canonical refresh."""
    try:
        manifest = json.loads(GENERATED_MANIFEST.read_text())
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            "Generated-artifact manifest is missing or invalid; run "
            "`uv run python scripts/make_charts.py --refresh`."
        ) from exc

    if manifest.get("source_fingerprint") != _source_fingerprint():
        raise RuntimeError(
            "Generator inputs changed; run `uv run python "
            "scripts/make_charts.py --refresh`."
        )
    if manifest.get("parameters") != {
        "slates": CANONICAL_SLATES,
        "users": CANONICAL_USERS,
    }:
        raise RuntimeError(
            "Generated-artifact parameters are not canonical; run `uv run python "
            "scripts/make_charts.py --refresh`."
        )
    expected = manifest.get("artifacts", {})
    for relative in GENERATED_ARTIFACTS:
        path = ROOT / relative
        if not path.is_file() or expected.get(relative) != _sha256(path):
            raise RuntimeError(
                f"Generated artifact {relative} is stale or modified; run "
                "`uv run python scripts/make_charts.py --refresh`."
            )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[1])
    parser.add_argument(
        "--out",
        default=str(DOCS_IMAGES),
        type=Path,
        help="Directory to write the SVGs into.",
    )
    parser.add_argument(
        "--slates",
        type=int,
        default=CANONICAL_SLATES,
        help="Slates per constraint for the composition chart.",
    )
    parser.add_argument(
        "--users",
        type=int,
        default=CANONICAL_USERS,
        help="Simulated users behind the model charts.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--demo-data",
        action="store_true",
        help="Print the demo/index.html payload as JSON and exit.",
    )
    modes.add_argument(
        "--write-demo",
        action="store_true",
        help="Refresh the generated JSON inside demo/index.html.",
    )
    modes.add_argument(
        "--refresh",
        action="store_true",
        help="Refresh canonical SVGs, demo JSON, and their manifest.",
    )
    modes.add_argument(
        "--check-generated",
        action="store_true",
        help="Verify canonical artifacts match their source fingerprint.",
    )
    args = parser.parse_args(argv)

    if args.check_generated:
        check_generated_manifest()
        print(f"{GENERATED_MANIFEST} is current")
        return 0
    if args.refresh and Path(args.out).resolve() != DOCS_IMAGES.resolve():
        parser.error(
            "--refresh writes canonical artifacts and cannot be combined with --out"
        )
    if args.refresh and (args.slates != CANONICAL_SLATES or args.users != CANONICAL_USERS):
        parser.error(
            "--refresh uses the canonical --slates/--users values; omit those options"
        )

    # The library logs its filter and fallback decisions at INFO, which is right
    # for a service and noise for a chart job.
    logging.getLogger("slate").setLevel(logging.WARNING)

    catalog = make_catalog()
    events = make_events(catalog, n_users=args.users)
    scorer, features, labels, groups = fit_scorer(catalog, events)
    builder = make_builder(catalog, scorer)

    if args.demo_data or args.write_demo:
        request = Request(preferred_category=2, tier=1, seed=4)
        payload = demo_payload(builder, catalog, request)
        if args.demo_data:
            print(json.dumps(payload, indent=2))
        else:
            print(write_demo_payload(DEMO_PATH, payload))
        return 0

    sweep = sweep_constraints(builder, catalog, n_slates=args.slates)
    written = [
        save(
            figure_composition(sweep, args.slates), Path(args.out) / "slate-composition.svg"
        )
    ]

    shipped = out_of_fold_scores(features, labels, groups, class_weight="balanced")
    unweighted = out_of_fold_scores(features, labels, groups, class_weight=None)

    # Scored with the project's own metrics module on the same rows: AUC is the
    # pointwise view; MRR and top-1 rank within each randomized logged slate.
    pointwise = pointwise_metrics(labels, shipped)
    ordered = pd.concat(
        [
            rows[["user_id", "slate_id", "item_id", "clicked"]]
            for _, rows in events.groupby(["user_id", "slate_id"], sort=False)
        ],
        ignore_index=True,
    )
    ordered["score"] = shipped
    ranked = slate_metrics(ordered)

    headline = (
        f"{len(labels):,} items over {ranked['slates']:,} simulated slates, scored "
        f"out of fold with folds split by user.   "
        f"AUC {pointwise['auc']:.3f}   ·   MRR {ranked['mrr']:.3f}   ·   "
        f"top-1 {ranked['top_1']:.3f}"
    )
    # The AUC of each curve rides in its own key entry. Four decimals here and
    # three in the headline: this pair compares nearly equal discrimination
    # values, and rounding to three would print the same value twice.
    curve_labels = (
        f"class-weighted reference · AUC {pointwise['auc']:.4f}",
        f"unweighted reference · AUC {pointwise_metrics(labels, unweighted)['auc']:.4f}",
    )
    written.append(
        save(
            figure_calibration(shipped, unweighted, labels, headline, curve_labels),
            Path(args.out) / "model-calibration.svg",
        )
    )

    for path in written:
        print(f"{path}  ({path.stat().st_size / 1024:.0f} kB)")
    if args.refresh:
        request = Request(preferred_category=2, tier=1, seed=4)
        print(write_demo_payload(DEMO_PATH, demo_payload(builder, catalog, request)))
        print(write_generated_manifest())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
