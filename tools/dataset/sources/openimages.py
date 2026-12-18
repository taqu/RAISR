"""Open Images V7 source adapter (Phase 9.5 / 9.5.1).

Images are downloaded from the official Open Images public S3 distribution:
  https://open-images-dataset.s3.amazonaws.com/{split}/{image_id}.jpg

The original Flickr URL (OriginalURL from the metadata CSV) is preserved as
provenance metadata but is NOT used for downloading unless explicit fallback
is configured and the S3 object is absent.

No AWS credentials are required; the bucket is public.
Not every metadata record has a corresponding S3 object.  HTTP 404 from S3
is a known possibility and is treated as a permanent individual failure.
"""
from __future__ import annotations

import csv
import hashlib
import io
import logging
import random
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

try:
    import httpx
except ImportError as e:
    raise ImportError("httpx is required: pip install httpx") from e

from ..budget import BudgetManager
from ..state import ConstructionState

# Official metadata CSV URLs for Open Images V7 (V6 CSVs are compatible)
_METADATA_URLS = {
    "train": "https://storage.googleapis.com/openimages/2018_04/train/train-images-boxable-with-rotation.csv",
    "validation": "https://storage.googleapis.com/openimages/v5/validation-images-with-rotation.csv",
    "test": "https://storage.googleapis.com/openimages/v5/test-images-with-rotation.csv",
}

# S3 distribution base and available splits.
# Note: images from "train_mini" and other sub-splits are stored under "train/".
_S3_BASE = "https://open-images-dataset.s3.amazonaws.com"
_S3_AVAILABLE_SPLITS = frozenset({"train", "validation", "test"})

# HTTP status codes that are transient and warrant retry with backoff.
_RETRYABLE_STATUS = frozenset({429, 500, 502, 503, 504})

_LICENSE_MAP = {
    "https://creativecommons.org/licenses/by/2.0/": "CC-BY-2.0",
    "https://creativecommons.org/licenses/by/3.0/": "CC-BY-3.0",
    "https://creativecommons.org/licenses/by/4.0/": "CC-BY-4.0",
    "https://creativecommons.org/licenses/by-sa/2.0/": "CC-BY-SA-2.0",
    "https://creativecommons.org/licenses/by-sa/3.0/": "CC-BY-SA-3.0",
    "https://creativecommons.org/licenses/by-sa/4.0/": "CC-BY-SA-4.0",
    "https://creativecommons.org/publicdomain/zero/1.0/": "CC0-1.0",
}


class S3ObjectNotFound(IOError):
    """The Open Images S3 object does not exist (HTTP 404 from S3).

    This is a permanent failure — retrying will not help.  The caller should
    record the sample as failed and move on to the next candidate.
    """


def _s3_url(split: str, image_id: str) -> str:
    """Build the Open Images public S3 download URL."""
    s3_split = split if split in _S3_AVAILABLE_SPLITS else "train"
    return f"{_S3_BASE}/{s3_split}/{image_id}.jpg"


def _s3_split_for_subset(subset: str) -> str:
    """Map an Open Images subset label to the S3 split folder.

    The metadata CSV may contain "train_mini", "train_boxable", etc.
    All train-prefixed sub-splits are stored under "train/" in S3.
    """
    s = subset.lower().strip()
    if s.startswith("train"):
        return "train"
    if s in ("validation", "val"):
        return "validation"
    if s == "test":
        return "test"
    return "train"


def _parse_retry_after(value: str | None) -> float | None:
    """Parse a Retry-After header value (integer seconds).

    HTTP-date form is not supported; numeric seconds only.
    """
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


class OpenImagesSource:
    """Adapter for the Open Images V7 dataset."""

    SOURCE_NAME = "openimages"

    def __init__(
        self,
        config: Any,
        budget: BudgetManager,
        state: ConstructionState,
        root: Path,
        _test_metadata: list[dict] | None = None,
    ) -> None:
        self._cfg = config
        self._budget = budget
        self._state = state
        self._root = Path(root)
        self._test_metadata = _test_metadata
        self._client = httpx.Client(
            timeout=httpx.Timeout(connect=30.0, read=120.0, write=60.0, pool=10.0),
            follow_redirects=True,
        )

    def __del__(self) -> None:
        try:
            self._client.close()
        except Exception:
            pass

    # ------------------------------------------------------------------ metadata

    def get_metadata(
        self,
        split: str = "train",
        limit: int | None = None,
    ) -> list[dict]:
        """Return candidate record dicts from Open Images V7.

        In test mode (_test_metadata set), returns that list directly.

        Args:
            split: One of 'train', 'validation', 'test'.
            limit: Maximum number of records to return (None = all).
        """
        if self._test_metadata is not None:
            candidates = self._test_metadata
            return candidates[:limit] if limit else candidates

        url = _METADATA_URLS.get(split, _METADATA_URLS["train"])
        log.info("Downloading Open Images %s metadata from %s ...", split, url)

        try:
            resp = self._client.get(url)
            resp.raise_for_status()
            csv_text = resp.text
        except Exception as e:
            log.error("Failed to fetch Open Images metadata for split %s: %s", split, e)
            return []

        return self._parse_csv(csv_text, split, limit)

    def get_metadata_from_fixture(self, fixture_path: str | Path) -> list[dict]:
        """Load metadata from a local CSV fixture (for offline testing)."""
        text = Path(fixture_path).read_text(encoding="utf-8")
        return self._parse_csv(text, split="train", limit=None)

    def _parse_csv(
        self, csv_text: str, split: str, limit: int | None
    ) -> list[dict]:
        reader = csv.DictReader(io.StringIO(csv_text))
        candidates: list[dict] = []
        for row in reader:
            image_id = row.get("ImageID", "").strip()
            if not image_id:
                continue

            # Preserve the original Flickr/upstream URL as provenance metadata.
            flickr_url = row.get("OriginalURL", "").strip() or None

            # Use the Subset column to determine the upstream split.
            # This must NOT be confused with our locally assigned train/val/test split.
            subset = row.get("Subset", split).strip()
            upstream_split = _s3_split_for_subset(subset) if subset else _s3_split_for_subset(split)

            # Primary download URL is the Open Images public S3 endpoint.
            s3 = _s3_url(upstream_split, image_id)

            license_url = row.get("License", "").strip()
            license_id = _LICENSE_MAP.get(license_url, "custom")
            sample_id = f"openimages::{image_id}"

            candidates.append({
                "sample_id": sample_id,
                "source": self.SOURCE_NAME,
                "source_sample_id": image_id,
                "source_split": upstream_split,       # upstream split (train/validation/test)
                "source_locator": s3,                  # S3 distribution URL (primary)
                "download_url": s3,                    # actual URL used for downloading
                "flickr_url": flickr_url,              # OriginalURL provenance (do not download from here by default)
                "group_id": image_id,
                "license_id": license_id,
                "license_url": license_url,
                "author": row.get("Author", "").strip() or None,
                "attribution": row.get("AuthorProfileURL", "").strip() or None,
                "license_metadata_status": "verified",
                "original_landing_url": row.get("OriginalLandingURL", "").strip() or None,
                "thumbnail_url": row.get("Thumbnail300KURL", "").strip() or None,
                "original_size": _safe_int(row.get("OriginalSize", "")),
                "original_md5": row.get("OriginalMD5", "").strip() or None,
            })

            if limit and len(candidates) >= limit:
                break

        log.info("Open Images %s: parsed %d candidates", split, len(candidates))
        return candidates

    # ------------------------------------------------------------------ download

    def download_sample(self, record: dict, dest_dir: str | Path) -> Path:
        """Download an Open Images image, preferring the S3 distribution endpoint.

        Returns the local path to the downloaded file.

        Raises:
            S3ObjectNotFound: S3 object absent (HTTP 404); permanent failure.
            IOError: Network failure after retries exhausted.
        """
        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        image_id = record["source_sample_id"]
        upstream_split = record.get("source_split", "train")
        s3 = record.get("download_url") or record.get("source_locator") or _s3_url(upstream_split, image_id)

        dest = dest_dir / f"{image_id}.jpg"
        if dest.exists():
            return dest

        part = dest.with_suffix(".jpg.part")
        try:
            self._stream_to_file(s3, part)
            part.replace(dest)
            return dest
        except S3ObjectNotFound:
            part.unlink(missing_ok=True)
            flickr_url = record.get("flickr_url")
            if getattr(self._cfg, "allow_fallback_url", False) and flickr_url and flickr_url != s3:
                log.warning(
                    "S3 object absent for %s; retrying with OriginalURL (allow_fallback_url=true)",
                    image_id,
                )
                try:
                    self._stream_to_file(flickr_url, part)
                    part.replace(dest)
                    return dest
                except Exception:
                    part.unlink(missing_ok=True)
                    raise
            raise
        except Exception:
            part.unlink(missing_ok=True)
            raise

    def _stream_to_file(self, url: str, dest: Path) -> None:
        """Stream url to dest with exponential backoff + jitter retry.

        Retryable: HTTP 429, 500, 502, 503, 504, TransportError, TimeoutException.
        Permanent (not retried): HTTP 404 (S3ObjectNotFound) and other 4xx.
        Respects Retry-After header when present.
        """
        retries = 3
        backoff_base = 2.0
        jitter_factor = 0.25
        dest.parent.mkdir(parents=True, exist_ok=True)

        last_exc: Exception | None = None
        retry_after_delay = 0.0

        for attempt in range(retries + 1):
            if attempt > 0:
                delay = backoff_base * (2 ** (attempt - 1))
                delay += delay * jitter_factor * random.random()
                delay = max(delay, retry_after_delay)
                retry_after_delay = 0.0
                log.debug("Retry %d/%d for %s (%.1fs)", attempt, retries, url, delay)
                time.sleep(delay)
            dest.unlink(missing_ok=True)  # clean any partial from previous attempt

            try:
                with self._client.stream("GET", url) as resp:
                    if resp.status_code == 404:
                        raise S3ObjectNotFound(f"S3 object not found (HTTP 404): {url}")
                    if resp.status_code in _RETRYABLE_STATUS:
                        ra = _parse_retry_after(resp.headers.get("Retry-After"))
                        if ra:
                            retry_after_delay = ra
                        raise httpx.HTTPStatusError(
                            f"HTTP {resp.status_code}",
                            request=resp.request,
                            response=resp,
                        )
                    resp.raise_for_status()
                    with open(dest, "wb") as fh:
                        for chunk in resp.iter_bytes(chunk_size=1 << 16):
                            fh.write(chunk)
                return  # success
            except S3ObjectNotFound:
                raise  # permanent — do not retry
            except httpx.HTTPStatusError as e:
                if e.response.status_code not in _RETRYABLE_STATUS:
                    raise  # permanent HTTP error (e.g. 403)
                last_exc = e
            except (httpx.TransportError, httpx.TimeoutException) as e:
                last_exc = e

        raise IOError(
            f"Failed to download {url} after {retries + 1} attempts"
        ) from last_exc

    # ------------------------------------------------------------------ revision

    def get_source_revision(self) -> str:
        """Return 'v7:<hash of train metadata CSV first 4096 bytes>'."""
        url = _METADATA_URLS["train"]
        try:
            resp = self._client.get(url)
            resp.raise_for_status()
            digest = hashlib.sha256(resp.content[:4096]).hexdigest()[:16]
            return f"v7:{digest}"
        except Exception as e:
            log.warning("Could not get Open Images revision: %s", e)
            return "v7:unknown"


# ------------------------------------------------------------------ helpers

def _safe_int(s: str) -> int | None:
    try:
        return int(s)
    except (ValueError, TypeError):
        return None
