"""Idempotent Harvard Dataverse downloader for the Sun & Zhang (2006-2025) dataset."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import httpx

from bwf_world_champ.config import (
    DATA_RAW_DIR,
    DATAVERSE_BASE_URL,
    DATAVERSE_FILES,
)


@dataclass(frozen=True)
class DownloadResult:
    """Summary of a single file ingestion operation."""

    filename: str
    path: Path
    status: str  # "downloaded" | "skipped"
    bytes_written: int


def build_dataverse_url(file_id: int) -> str:
    """Return the direct Harvard Dataverse download URL for a file ID."""
    return f"{DATAVERSE_BASE_URL.rstrip('/')}/{file_id}"


def download_file(
    url: str,
    dest: Path,
    *,
    force: bool = False,
    timeout: float = 120.0,
    client: httpx.Client | None = None,
) -> DownloadResult:
    """Download a single file atomically unless it already exists and ``force=False``."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not force:
        return DownloadResult(
            filename=dest.name,
            path=dest,
            status="skipped",
            bytes_written=dest.stat().st_size,
        )

    tmp_path = dest.with_suffix(dest.suffix + ".part")
    owns_client = client is None
    http_client = client or httpx.Client(follow_redirects=True, timeout=timeout)
    try:
        total_bytes = 0
        with http_client.stream("GET", url) as response:
            response.raise_for_status()
            with tmp_path.open("wb") as handle:
                for chunk in response.iter_bytes(chunk_size=65_536):
                    if chunk:
                        handle.write(chunk)
                        total_bytes += len(chunk)
        tmp_path.replace(dest)
        return DownloadResult(
            filename=dest.name,
            path=dest,
            status="downloaded",
            bytes_written=total_bytes,
        )
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    finally:
        if owns_client:
            http_client.close()


def ingest_dataverse(
    raw_dir: Path = DATA_RAW_DIR,
    *,
    force: bool = False,
    files: dict[str, int] | None = None,
    timeout: float = 120.0,
) -> list[DownloadResult]:
    """Download all Sun & Zhang dataset files into ``raw_dir`` idempotently.

    Parameters
    ----------
    raw_dir:
        Destination directory (defaults to ``DATA_RAW_DIR``).
    force:
        If ``True``, re-download and overwrite existing files.
    files:
        Optional mapping of ``filename -> dataverse_file_id``.
    timeout:
        Per-request HTTP timeout in seconds.
    """
    target_files = files if files is not None else DATAVERSE_FILES
    raw_dir.mkdir(parents=True, exist_ok=True)
    results: list[DownloadResult] = []
    with httpx.Client(follow_redirects=True, timeout=timeout) as client:
        for filename, file_id in target_files.items():
            url = build_dataverse_url(file_id)
            dest = raw_dir / filename
            results.append(
                download_file(url, dest, force=force, timeout=timeout, client=client)
            )
    return results
