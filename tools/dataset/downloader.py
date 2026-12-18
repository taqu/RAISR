"""Download manager with budget enforcement, retry, and atomic writes (Phase 9.5)."""
from __future__ import annotations

import hashlib
import logging
import random
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator

try:
    import httpx
except ImportError as e:
    raise ImportError("httpx is required: pip install httpx") from e

from .budget import BudgetExceeded, BudgetManager
from .config import DownloadConfig
from .state import ConstructionState, Status

log = logging.getLogger(__name__)

# HTTP status codes that are transient and should be retried with backoff.
_RETRYABLE_STATUSES = frozenset({429, 500, 502, 503, 504})


def _parse_retry_after(value: str | None) -> float | None:
    """Parse a Retry-After header value (integer seconds only)."""
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


@dataclass
class DownloadTask:
    """A single download job."""
    sample_id: str
    url: str
    dest_dir: Path
    expected_size: int | None = None
    expected_sha256: str | None = None
    extra: dict | None = None  # caller-supplied metadata passed through


class DownloadError(IOError):
    pass


class Downloader:
    """Manages HTTP downloads with budget gating, retry, and atomic rename."""

    def __init__(
        self,
        config: DownloadConfig,
        budget: BudgetManager,
        state: ConstructionState,
    ) -> None:
        self._cfg = config
        self._budget = budget
        self._state = state
        self._client = httpx.Client(
            timeout=httpx.Timeout(
                connect=config.connection_timeout_s,
                read=config.read_timeout_s,
                write=60.0,
                pool=10.0,
            ),
            follow_redirects=True,
        )

    def __del__(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ public API

    def download(
        self,
        url: str,
        dest_dir: Path | str,
        filename: str | None = None,
        expected_size: int | None = None,
        expected_sha256: str | None = None,
    ) -> Path:
        """Download url to dest_dir, writing atomically via a .part file.

        Args:
            url: Remote URL to fetch.
            dest_dir: Directory to write the file into.
            filename: Override filename (defaults to last URL path segment).
            expected_size: If provided, verify Content-Length/file size.
            expected_sha256: If provided, verify SHA-256 of downloaded bytes.

        Returns:
            Path to the downloaded file.

        Raises:
            BudgetExceeded: If the reservation would exceed the budget.
            DownloadError: On network failure after retries or checksum mismatch.
        """
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        if filename is None:
            filename = url.rstrip("/").split("/")[-1] or "download"
        dest = dest_dir / filename
        part = dest.with_suffix(dest.suffix + ".part")

        # Estimate size for budget reservation
        reserve_bytes = expected_size if expected_size else self._cfg.max_file_bytes

        with self._budget.reserve(reserve_bytes, label=url):
            self._download_with_retry(url, part, expected_size, expected_sha256)
            part.replace(dest)

        return dest

    def download_many(
        self,
        tasks: Iterable[DownloadTask],
        workers: int | None = None,
    ) -> Iterator[tuple[DownloadTask, Path | Exception]]:
        """Download multiple tasks concurrently.

        Yields (task, result_or_exception) for each completed task.
        """
        workers = workers or self._cfg.workers
        task_list = list(tasks)
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = {
                pool.submit(
                    self.download,
                    t.url,
                    t.dest_dir,
                    expected_size=t.expected_size,
                    expected_sha256=t.expected_sha256,
                ): t
                for t in task_list
            }
            for future in as_completed(futures):
                task = futures[future]
                try:
                    result = future.result()
                    yield task, result
                except Exception as exc:
                    yield task, exc

    # ------------------------------------------------------------------ internals

    def _download_with_retry(
        self,
        url: str,
        dest: Path,
        expected_size: int | None,
        expected_sha256: str | None,
    ) -> None:
        last_exc: Exception | None = None
        retry_after_delay = 0.0
        jitter_factor = getattr(self._cfg, "jitter_factor", 0.25)

        for attempt in range(self._cfg.retries + 1):
            if attempt > 0:
                backoff = self._cfg.retry_backoff_s * (2 ** (attempt - 1))
                jitter = backoff * jitter_factor * random.random()
                delay = max(backoff + jitter, retry_after_delay)
                retry_after_delay = 0.0
                log.debug("Retry %d/%d for %s (backoff %.1fs)", attempt, self._cfg.retries, url, delay)
                time.sleep(delay)
            dest.unlink(missing_ok=True)  # clean any partial from previous attempt

            try:
                self._do_download(url, dest, expected_size, expected_sha256)
                return
            except (httpx.TransportError, httpx.TimeoutException) as e:
                log.warning("Download attempt %d failed for %s: %s", attempt + 1, url, e)
                dest.unlink(missing_ok=True)
                last_exc = e
            except httpx.HTTPStatusError as e:
                status = e.response.status_code
                dest.unlink(missing_ok=True)
                if status in _RETRYABLE_STATUSES:
                    ra = _parse_retry_after(e.response.headers.get("Retry-After"))
                    if ra:
                        retry_after_delay = ra
                    log.warning("HTTP %d for %s (attempt %d)", status, url, attempt + 1)
                    last_exc = e
                else:
                    raise DownloadError(f"HTTP {status} for {url}") from e
            except DownloadError:
                raise  # checksum/size mismatch — no point retrying

        raise DownloadError(
            f"Failed to download {url} after {self._cfg.retries + 1} attempts"
        ) from last_exc

    def _do_download(
        self,
        url: str,
        dest: Path,
        expected_size: int | None,
        expected_sha256: str | None,
    ) -> None:
        dest.parent.mkdir(parents=True, exist_ok=True)
        sha = hashlib.sha256()
        written = 0
        with self._client.stream("GET", url) as resp:
            resp.raise_for_status()
            with open(dest, "wb") as fh:
                for chunk in resp.iter_bytes(chunk_size=1 << 16):
                    if written + len(chunk) > self._cfg.max_file_bytes:
                        raise DownloadError(
                            f"File exceeds max_file_bytes ({self._cfg.max_file_bytes}): {url}"
                        )
                    fh.write(chunk)
                    sha.update(chunk)
                    written += len(chunk)

        if expected_size is not None and written != expected_size:
            dest.unlink(missing_ok=True)
            raise DownloadError(
                f"Size mismatch for {url}: expected {expected_size}, got {written}"
            )

        if expected_sha256 is not None:
            digest = sha.hexdigest()
            if digest != expected_sha256:
                dest.unlink(missing_ok=True)
                raise DownloadError(
                    f"SHA-256 mismatch for {url}: expected {expected_sha256}, got {digest}"
                )
