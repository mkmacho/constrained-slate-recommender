"""
Storage backend for catalog tables and model artifacts.

The whole point of this module is that the backend is swappable. Production
reads from object storage; development and the entire test suite read from a
local directory through the same interface. That is what makes the service
testable offline, with no credentials and no network — a service whose tests
can only run against live infrastructure is a service whose tests do not run.
"""

from __future__ import annotations

import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Protocol

import pandas as pd

from slate.logging_config import get_logger

logger = get_logger(__name__)


class Store(Protocol):
    """What the rest of the application is allowed to assume about storage."""

    def load_table(self, name: str) -> pd.DataFrame:
        """Read a catalog table by logical name (without extension)."""

    def load_artifact(self, name: str) -> Path:
        """Fetch a model artifact locally and return its path."""

    def save_artifact(self, path: Path, name: str) -> str:
        """Publish a local artifact; returns its address in the backend."""


class LocalStore:
    """
    Filesystem-backed store. Layout:

        <root>/tables/<name>.csv
        <root>/artifacts/<name>
    """

    def __init__(self, root: Path | str):
        self.root = Path(root)
        if not self.root.is_dir():
            raise FileNotFoundError(f"Store root does not exist: {self.root}")

    def _table_path(self, name: str) -> Path:
        return self.root / "tables" / f"{name}.csv"

    def load_table(self, name: str) -> pd.DataFrame:
        path = self._table_path(name)
        if not path.is_file():
            raise FileNotFoundError(f"No table {name!r} at {path}")
        return pd.read_csv(path)

    def load_artifact(self, name: str) -> Path:
        path = self.root / "artifacts" / name
        if not path.is_file():
            raise FileNotFoundError(f"No artifact {name!r} at {path}")
        return path

    def save_artifact(self, path: Path, name: str) -> str:
        target = self.root / "artifacts" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, target)
        return str(target)


class S3Store:
    """
    Object-storage store with a local cache.

    Downloads are cached on disk so that repeated reads of a large catalog do
    not repeat the transfer; pass ``refresh=True`` to bypass the cache when you
    genuinely want the latest bytes.
    """

    def __init__(self, bucket: str, cache_dir: Path | str, prefix: str = ""):
        import boto3
        from botocore.exceptions import ClientError, NoCredentialsError

        self._ClientError = ClientError
        self.bucket = bucket
        self.prefix = prefix.strip("/")
        self.cache_dir = Path(cache_dir)

        try:
            self.s3 = boto3.resource("s3")
            self.s3.meta.client.head_bucket(Bucket=bucket)
        except NoCredentialsError:
            logger.error(
                "No credentials available. Set AWS_ACCESS_KEY_ID / "
                "AWS_SECRET_ACCESS_KEY, use a profile, or attach a role."
            )
            raise
        except ClientError as exc:
            logger.error("Cannot access bucket %s: %s", bucket, exc.response.get("Error"))
            raise

    def _key(self, *parts: str) -> str:
        return "/".join([p for p in (self.prefix, *parts) if p])

    def _fetch(self, key: str, refresh: bool = False) -> Path:
        local = self.cache_dir / key
        if local.is_file() and not refresh:
            logger.debug("Cache hit for %s", key)
            return local
        local.parent.mkdir(parents=True, exist_ok=True)
        try:
            # A failed transfer must not leave a partial file that the next
            # request mistakes for a cache hit.
            with TemporaryDirectory(prefix=".slate-s3-", dir=local.parent) as staging:
                staged = Path(staging) / local.name
                self.s3.Bucket(self.bucket).download_file(key, str(staged))
                os.replace(staged, local)
        except self._ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            if code in {"404", "NoSuchKey"}:
                raise FileNotFoundError(f"s3://{self.bucket}/{key}") from exc
            raise
        return local

    def load_table(self, name: str, refresh: bool = False) -> pd.DataFrame:
        return pd.read_csv(self._fetch(self._key("tables", f"{name}.csv"), refresh))

    def load_artifact(self, name: str, refresh: bool = False) -> Path:
        return self._fetch(self._key("artifacts", name), refresh)

    def save_artifact(self, path: Path, name: str) -> str:
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(f"Nothing to upload at {path}")
        key = self._key("artifacts", name)
        self.s3.meta.client.upload_file(str(path), self.bucket, key)
        return f"s3://{self.bucket}/{key}"


def get_store() -> Store:
    """
    Build the store described by the environment.

    ``SLATE_STORE_DIR``  -> LocalStore (development, tests)
    ``SLATE_S3_BUCKET``  -> S3Store

    Local wins when both are set, so a developer cannot reach production data
    by forgetting to unset a variable.
    """
    local_root = os.getenv("SLATE_STORE_DIR")
    if local_root:
        logger.info("Using local store at %s", local_root)
        return LocalStore(local_root)

    bucket = os.getenv("SLATE_S3_BUCKET")
    if bucket:
        cache = os.getenv("SLATE_CACHE_DIR", "/tmp/slate-cache")
        logger.info("Using S3 store s3://%s (cache %s)", bucket, cache)
        return S3Store(bucket, cache, prefix=os.getenv("SLATE_S3_PREFIX", ""))

    raise RuntimeError(
        "No store configured. Set SLATE_STORE_DIR for a local directory, "
        "or SLATE_S3_BUCKET for object storage."
    )
