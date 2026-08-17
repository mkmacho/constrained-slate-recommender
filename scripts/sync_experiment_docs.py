"""Check or refresh the generated experiment transcripts in the README.

Run from the repository root:

    uv run python scripts/sync_experiment_docs.py --check
    uv run python scripts/sync_experiment_docs.py --write

``--write`` runs the experiment suite once, writes its four printed sections
into the marked regions of ``experiments/README.md``, and records a manifest.
``--check`` verifies that the committed regions still match that manifest and
that none of their generator inputs changed. This avoids assuming that fitted
floating-point output is byte-identical across operating systems and BLAS
implementations.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
README = ROOT / "experiments" / "README.md"
MANIFEST = ROOT / "experiments" / "generated-transcripts.json"
GENERATOR_INPUTS = (
    "pyproject.toml",
    "uv.lock",
    "scripts/sync_experiment_docs.py",
    "experiments/__init__.py",
    "experiments/grouping.py",
    "experiments/label_scope.py",
    "experiments/leakage.py",
    "experiments/run_all.py",
    "slate/cli.py",
    "slate/features.py",
    "slate/logging_config.py",
    "slate/metrics.py",
    "slate/synth.py",
    "slate/training.py",
)
TITLES = {
    "leakage": "EXPERIMENT 1 — preprocessing leakage",
    "grouping": "EXPERIMENT 2 — splitting by row vs by user",
    "label_scope": "EXPERIMENT 3 — per-item label vs per-slate label",
    "summary": "SUMMARY — three claims, measured",
}


def _run_sections() -> dict[str, str]:
    # Keep the numerical stack out of the platform-neutral manifest check. The
    # canonical write path is the only path that needs to fit the experiments.
    from experiments import WIDTH
    from experiments.run_all import run

    stream = io.StringIO()
    with contextlib.redirect_stdout(stream):
        run()
    output = stream.getvalue()
    keys = list(TITLES)
    sections: dict[str, str] = {}
    divider = "=" * WIDTH

    for index, key in enumerate(keys):
        title = TITLES[key]
        start = output.index(title)
        if index + 1 < len(keys):
            next_title = TITLES[keys[index + 1]]
            end = output.index(f"\n{divider}\n{next_title}", start)
        else:
            end = len(output)
        section = output[start:end].strip()
        final_divider = f"\n\n{divider}"
        if section.endswith(final_divider):
            section = section[: -len(final_divider)].rstrip()
        sections[key] = "\n".join(line.rstrip() for line in section.splitlines())
    return sections


def _region(key: str, transcript: str) -> str:
    return (
        f"<!-- BEGIN GENERATED: {key} -->\n\n"
        f"```text\n{transcript}\n```\n\n"
        f"<!-- END GENERATED: {key} -->"
    )


def _replace(document: str, key: str, transcript: str) -> str:
    opening = f"<!-- BEGIN GENERATED: {key} -->"
    closing = f"<!-- END GENERATED: {key} -->"
    if document.count(opening) != 1 or document.count(closing) != 1:
        raise ValueError(f"Expected exactly one marker pair for {key!r} in {README}.")
    before, found, rest = document.partition(opening)
    if not found:
        raise ValueError(f"Missing marker {opening!r} in {README}.")
    _old, found, after = rest.partition(closing)
    if not found:
        raise ValueError(f"Missing marker {closing!r} in {README}.")
    return f"{before}{_region(key, transcript)}{after}"


def _marked_region(document: str, key: str) -> str:
    opening = f"<!-- BEGIN GENERATED: {key} -->"
    closing = f"<!-- END GENERATED: {key} -->"
    if document.count(opening) != 1 or document.count(closing) != 1:
        raise ValueError(f"Expected exactly one marker pair for {key!r} in {README}.")
    _before, found, rest = document.partition(opening)
    if not found:
        raise ValueError(f"Missing marker {opening!r} in {README}.")
    body, found, _after = rest.partition(closing)
    if not found:
        raise ValueError(f"Missing marker {closing!r} in {README}.")
    return f"{opening}{body}{closing}"


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _source_fingerprint() -> str:
    digest = hashlib.sha256()
    for relative in GENERATOR_INPUTS:
        digest.update(relative.encode())
        digest.update(b"\0")
        digest.update((ROOT / relative).read_bytes())
        digest.update(b"\0")
    return digest.hexdigest()


def _region_hashes(document: str) -> dict[str, str]:
    return {key: _sha256_bytes(_marked_region(document, key).encode()) for key in TITLES}


def write_manifest(document: str) -> Path:
    """Bind canonical transcript regions to the code and locked environment."""
    payload = {
        "schema_version": 1,
        "generated_by": ("uv run python scripts/sync_experiment_docs.py --write"),
        "source_fingerprint": _source_fingerprint(),
        "generator_inputs": list(GENERATOR_INPUTS),
        "regions": _region_hashes(document),
    }
    MANIFEST.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return MANIFEST


def check_manifest() -> None:
    """Fail if a transcript region or any generator input changed."""
    refresh = "uv run python scripts/sync_experiment_docs.py --write"
    try:
        manifest = json.loads(MANIFEST.read_text())
    except (FileNotFoundError, json.JSONDecodeError) as exc:
        raise RuntimeError(
            f"Experiment transcript manifest is missing or invalid; run `{refresh}`."
        ) from exc

    if manifest.get("schema_version") != 1:
        raise RuntimeError(f"Experiment transcript manifest is outdated; run `{refresh}`.")
    if manifest.get("generator_inputs") != list(GENERATOR_INPUTS):
        raise RuntimeError(f"Experiment generator inputs changed; run `{refresh}`.")
    if manifest.get("source_fingerprint") != _source_fingerprint():
        raise RuntimeError(f"Experiment generator inputs changed; run `{refresh}`.")

    try:
        current_regions = _region_hashes(README.read_text())
    except (FileNotFoundError, ValueError) as exc:
        raise RuntimeError(
            f"Experiment transcript regions are invalid; run `{refresh}`."
        ) from exc
    if manifest.get("regions") != current_regions:
        raise RuntimeError(
            f"Experiment transcripts are stale or modified; run `{refresh}`."
        )


def rendered_readme() -> str:
    document = README.read_text()
    for key, transcript in _run_sections().items():
        document = _replace(document, key, transcript)
    return document


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument(
        "--check",
        action="store_true",
        help="Verify marked transcripts and their generator-input manifest.",
    )
    mode.add_argument(
        "--write",
        action="store_true",
        help="Refresh marked transcripts and their generator-input manifest.",
    )
    args = parser.parse_args(argv)

    if args.write:
        expected = rendered_readme()
        README.write_text(expected)
        print(README)
        print(write_manifest(expected))
        return 0
    check_manifest()
    print(f"{MANIFEST} and marked experiment transcripts are current")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
