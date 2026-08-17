from pathlib import Path

import boto3
import pandas as pd
import pytest
from botocore.exceptions import ClientError

from slate.storage import LocalStore, S3Store, get_store


def test_local_store_reads_tables(store, catalog):
    assert len(store.load_table("catalog")) == len(catalog)


def test_missing_table_raises(store):
    with pytest.raises(FileNotFoundError, match="nope"):
        store.load_table("nope")


def test_missing_root_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        LocalStore(tmp_path / "absent")


def test_artifact_round_trip(store, tmp_path):
    source = tmp_path / "model.bin"
    source.write_bytes(b"weights")
    store.save_artifact(source, "model.bin")
    assert store.load_artifact("model.bin").read_bytes() == b"weights"


def test_missing_artifact_raises(store):
    with pytest.raises(FileNotFoundError):
        store.load_artifact("absent.model")


def test_get_store_prefers_local(monkeypatch, store_dir):
    """A developer must not reach production by forgetting to unset a variable."""
    monkeypatch.setenv("SLATE_STORE_DIR", str(store_dir))
    monkeypatch.setenv("SLATE_S3_BUCKET", "should-be-ignored")
    assert isinstance(get_store(), LocalStore)


def test_get_store_without_configuration_is_an_error(monkeypatch):
    monkeypatch.delenv("SLATE_STORE_DIR", raising=False)
    monkeypatch.delenv("SLATE_S3_BUCKET", raising=False)
    with pytest.raises(RuntimeError, match="No store configured"):
        get_store()


class _FakeClient:
    def __init__(self):
        self.headed = []
        self.uploads = []

    def head_bucket(self, *, Bucket):
        self.headed.append(Bucket)

    def upload_file(self, source, bucket, key):
        self.uploads.append((Path(source).read_bytes(), bucket, key))


class _FakeBucket:
    def __init__(self, downloads, failures):
        self.downloads = downloads
        self.failures = failures
        self.calls = []

    def download_file(self, key, destination):
        self.calls.append((key, destination))
        Path(destination).write_bytes(self.downloads.get(key, b"partial"))
        if key in self.failures:
            raise self.failures[key]


class _FakeS3:
    def __init__(self, downloads=None, failures=None):
        self.meta = type("Meta", (), {"client": _FakeClient()})()
        self.bucket = _FakeBucket(downloads or {}, failures or {})

    def Bucket(self, name):
        return self.bucket


def _client_error(code):
    return ClientError({"Error": {"Code": code, "Message": "failed"}}, "GetObject")


def _s3_store(monkeypatch, tmp_path, *, downloads=None, failures=None):
    fake = _FakeS3(downloads, failures)
    monkeypatch.setattr(boto3, "resource", lambda service: fake)
    return S3Store("demo-bucket", tmp_path / "cache", prefix="release/v1"), fake


def test_s3_store_loads_table_and_reuses_complete_cache(monkeypatch, tmp_path):
    key = "release/v1/tables/catalog.csv"
    store, fake = _s3_store(
        monkeypatch,
        tmp_path,
        downloads={key: b"item_id,category\n1,2\n"},
    )

    first = store.load_table("catalog")
    second = store.load_table("catalog")

    pd.testing.assert_frame_equal(first, second)
    assert fake.meta.client.headed == ["demo-bucket"]
    assert [call[0] for call in fake.bucket.calls] == [key]


@pytest.mark.parametrize("code", ["404", "NoSuchKey"])
def test_s3_store_maps_missing_objects_without_caching_partial_file(
    monkeypatch, tmp_path, code
):
    key = "release/v1/artifacts/missing.model"
    store, _ = _s3_store(monkeypatch, tmp_path, failures={key: _client_error(code)})

    with pytest.raises(FileNotFoundError, match="missing.model"):
        store.load_artifact("missing.model")

    assert not (tmp_path / "cache" / key).exists()


def test_s3_store_preserves_non_missing_client_errors(monkeypatch, tmp_path):
    key = "release/v1/artifacts/forbidden.model"
    store, _ = _s3_store(
        monkeypatch, tmp_path, failures={key: _client_error("AccessDenied")}
    )

    with pytest.raises(ClientError):
        store.load_artifact("forbidden.model")


def test_s3_store_uploads_artifact_to_prefixed_key(monkeypatch, tmp_path):
    store, fake = _s3_store(monkeypatch, tmp_path)
    source = tmp_path / "winner.model"
    source.write_bytes(b"trusted-model")

    address = store.save_artifact(source, "winner.model")

    assert address == "s3://demo-bucket/release/v1/artifacts/winner.model"
    assert fake.meta.client.uploads == [
        (b"trusted-model", "demo-bucket", "release/v1/artifacts/winner.model")
    ]


def test_s3_store_rejects_missing_upload(monkeypatch, tmp_path):
    store, _ = _s3_store(monkeypatch, tmp_path)
    with pytest.raises(FileNotFoundError, match="Nothing to upload"):
        store.save_artifact(tmp_path / "absent.model", "absent.model")
