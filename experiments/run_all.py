"""
Run all three experiments and print a combined summary.

Order matters only for readability: the first call generates and featurizes the
shared dataset, and the other two reuse it from cache, so the whole suite costs
one featurization rather than three.

Run: uv run python -m experiments.run_all
"""

from __future__ import annotations

import time

from experiments import WIDTH, num, paragraph, section, signed, table
from experiments.grouping import run as run_grouping
from experiments.label_scope import run as run_label_scope
from experiments.leakage import run as run_leakage

EXPERIMENTS = (
    ("leakage", run_leakage, "cv AUC"),
    ("grouping", run_grouping, "cv AUC"),
    ("label_scope", run_label_scope, "slate top-1"),
)


def run() -> dict:
    """Run every experiment, print the combined table, and return all results."""
    results, timings = {}, {}

    for name, entry, _metric in EXPERIMENTS:
        mark = time.perf_counter()
        results[name] = entry()
        timings[name] = time.perf_counter() - mark

    section("SUMMARY — three claims, measured")
    paragraph("""
        Each row is one claim the README makes, reduced to the number it rests on.
        'Honest' is the disciplined choice, 'naive' the shortcut, and the
        difference is what the shortcut would have added to a reported score
        (naive minus honest — negative means the shortcut scores worse, not that
        it is safe).
    """)

    rows = []
    for name, _entry, metric in EXPERIMENTS:
        summary = results[name]["summary"]
        expected = summary["naive"] - summary["honest"]
        if abs(summary["difference"] - expected) > 1e-12:
            raise ValueError(
                f"Experiment {name!r} summary is inconsistent: difference must "
                "equal naive minus honest."
            )
        rows.append(
            {
                "experiment": name,
                "metric": metric,
                "honest": num(summary["honest"]),
                "naive": num(summary["naive"]),
                "difference": signed(summary["difference"], 5),
            }
        )
    table(
        rows,
        ["experiment", "metric", "honest", "naive", "difference"],
        "Headline numbers",
    )

    print()
    for name, _entry, _metric in EXPERIMENTS:
        summary = results[name]["summary"]
        print(f"  {name:12s} {summary['claim']}")
        print(f"  {'':12s} -> {summary['verdict']}")

    paragraph("""
        Read together: none of the three headline differences is large for this
        reference feature set and generator. Relabelling per slate changes the
        question and gives away a modest amount of this per-item model's top-1
        gain over random in the seeded splits. The adverse controls show where
        shortcuts become expensive: row-wise splitting when the model learns
        individual users, and preprocessing leakage when the leaked statistic
        looks at the label.
    """)
    print("\n" + "=" * WIDTH)

    return {"results": results, "seconds": timings}


if __name__ == "__main__":
    run()
