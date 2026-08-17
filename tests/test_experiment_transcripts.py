from __future__ import annotations

import json

import pytest

from scripts import sync_experiment_docs as sync


def _document() -> str:
    regions = [sync._region(key, f"canonical output for {key}") for key in sync.TITLES]
    return "Authored introduction.\n\n" + "\n\n".join(regions) + "\n"


def _isolated_manifest(tmp_path, monkeypatch) -> str:
    document = _document()
    (tmp_path / "source.py").write_text("VALUE = 1\n")
    readme = tmp_path / "README.md"
    readme.write_text(document)
    monkeypatch.setattr(sync, "ROOT", tmp_path)
    monkeypatch.setattr(sync, "README", readme)
    monkeypatch.setattr(sync, "MANIFEST", tmp_path / "manifest.json")
    monkeypatch.setattr(sync, "GENERATOR_INPUTS", ("source.py",))
    sync.write_manifest(document)
    return document


def test_manifest_accepts_authored_prose_changes(tmp_path, monkeypatch) -> None:
    document = _isolated_manifest(tmp_path, monkeypatch)
    sync.README.write_text(document.replace("Authored introduction.", "Revised prose."))

    sync.check_manifest()


@pytest.mark.parametrize("change", ["source", "region"])
def test_manifest_rejects_generator_or_region_drift(tmp_path, monkeypatch, change) -> None:
    document = _isolated_manifest(tmp_path, monkeypatch)
    if change == "source":
        (tmp_path / "source.py").write_text("VALUE = 2\n")
    else:
        sync.README.write_text(document.replace("canonical output", "altered output", 1))

    with pytest.raises(RuntimeError, match="run `uv run python"):
        sync.check_manifest()


def test_manifest_rejects_invalid_json(tmp_path, monkeypatch) -> None:
    _isolated_manifest(tmp_path, monkeypatch)
    sync.MANIFEST.write_text("not json")

    with pytest.raises(RuntimeError, match="missing or invalid"):
        sync.check_manifest()


def test_region_hashes_reject_duplicate_markers() -> None:
    document = _document()
    duplicate = document + sync._region("leakage", "duplicate")

    with pytest.raises(ValueError, match="exactly one marker pair"):
        sync._region_hashes(duplicate)


def test_manifest_has_exact_region_keys(tmp_path, monkeypatch) -> None:
    _isolated_manifest(tmp_path, monkeypatch)
    payload = json.loads(sync.MANIFEST.read_text())
    payload["regions"]["unexpected"] = "0" * 64
    sync.MANIFEST.write_text(json.dumps(payload))

    with pytest.raises(RuntimeError, match="stale or modified"):
        sync.check_manifest()
