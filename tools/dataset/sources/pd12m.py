"""PD12M source adapter (Phase 9.5).

PD12M (Public Domain 12 Million) is a dataset of public-domain images hosted
at Spawning/PD12M on HuggingFace.  We stream only the metadata Parquet shards
to build a candidate list, then download individual images on demand.

The metadata shards contain at minimum: url, width, height, license, sha256
(field names may vary slightly across shard versions).
"""
from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

try:
    import huggingface_hub
except ImportError as e:
    raise ImportError("huggingface-hub is required: pip install huggingface-hub") from e

try:
    import pyarrow.parquet as pq
except ImportError as e:
    raise ImportError("pyarrow is required: pip install pyarrow") from e

from ..budget import BudgetManager
from ..state import ConstructionState

# PD12M-compatible license identifiers treated as public domain / zero-rights
_PD_LICENSES = frozenset({
    "cc0", "cc0-1.0", "public domain", "publicdomain",
    "creativecommons.org/publicdomain/zero/1.0",
    "creativecommons.org/licenses/publicdomain",
    "pdm",  # Public Domain Mark
})


class PD12MSource:
    """Adapter for the Spawning/PD12M dataset on HuggingFace Hub."""

    SOURCE_NAME = "pd12m"
    REPO_ID = "Spawning/PD12M"

    def __init__(
        self,
        config: Any,
        budget: BudgetManager,
        state: ConstructionState,
        root: Path,
        _test_metadata: list[dict] | None = None,
    ) -> None:
        """
        Args:
            config: PD12MSourceConfig from pipeline config.
            budget: Shared BudgetManager.
            state: Shared ConstructionState (SQLite).
            root: Dataset root directory.
            _test_metadata: If provided, skip HuggingFace and use this list (testing only).
        """
        self._cfg = config
        self._budget = budget
        self._state = state
        self._root = Path(root)
        self._test_metadata = _test_metadata

    # ------------------------------------------------------------------ metadata

    def get_metadata(self, limit: int | None = None) -> list[dict]:
        """Return candidate record dicts from PD12M metadata shards.

        Reads only the metadata Parquet files (not images) from HuggingFace.
        Filters to public-domain / CC0 records.

        In test mode (_test_metadata set), returns that list directly.
        """
        if self._test_metadata is not None:
            candidates = self._test_metadata
            return candidates[:limit] if limit else candidates

        repo_id = getattr(self._cfg, "repository", self.REPO_ID)
        log.info("Listing metadata files in %s ...", repo_id)

        try:
            all_files = list(huggingface_hub.list_repo_files(repo_id, repo_type="dataset"))
        except Exception as e:
            log.error("Failed to list files from %s: %s", repo_id, e)
            return []

        parquet_files = sorted(f for f in all_files if f.endswith(".parquet") and "metadata" in f.lower())
        if not parquet_files:
            # Fallback: any parquet file in the repo
            parquet_files = sorted(f for f in all_files if f.endswith(".parquet"))

        candidates: list[dict] = []
        for shard_path in parquet_files:
            if limit and len(candidates) >= limit:
                break
            try:
                shard_records = self._read_shard(repo_id, shard_path, limit)
                candidates.extend(shard_records)
                log.debug("PD12M shard %s: %d candidates (total so far: %d)",
                          shard_path, len(shard_records), len(candidates))
            except Exception as e:
                log.warning("Failed to read PD12M shard %s: %s", shard_path, e)

        if limit:
            candidates = candidates[:limit]
        log.info("PD12M: found %d candidates", len(candidates))
        return candidates

    def _read_shard(self, repo_id: str, shard_path: str, limit: int | None) -> list[dict]:
        """Download and parse a single metadata shard."""
        local = huggingface_hub.hf_hub_download(
            repo_id=repo_id,
            filename=shard_path,
            repo_type="dataset",
        )
        table = pq.read_table(local, columns=_detect_columns(local))
        candidates: list[dict] = []
        for i in range(table.num_rows):
            if limit and len(candidates) >= limit:
                break
            row = {col: table.column(col)[i].as_py() for col in table.schema.names}
            rec = self._row_to_candidate(row)
            if rec:
                candidates.append(rec)
        return candidates

    def _row_to_candidate(self, row: dict) -> dict | None:
        """Convert a raw shard row to a candidate record dict.

        Returns None if the row should be skipped (e.g. non-PD license).
        """
        url = row.get("url") or row.get("URL") or ""
        if not url:
            return None

        license_raw = str(row.get("license") or row.get("License") or "").strip().lower()
        # Accept public domain and CC0 only
        is_pd = any(pd in license_raw for pd in _PD_LICENSES)
        if not is_pd:
            return None

        width = _safe_int(row.get("width") or row.get("Width"))
        height = _safe_int(row.get("height") or row.get("Height"))
        sha256 = row.get("sha256") or row.get("file_hash") or None

        # Build a stable sample_id from the URL hash (URL is the natural key)
        import hashlib
        url_hash = hashlib.sha256(url.encode()).hexdigest()[:16]
        sample_id = f"pd12m::{url_hash}"

        return {
            "sample_id": sample_id,
            "source": self.SOURCE_NAME,
            "source_sample_id": url_hash,
            "source_split": None,
            "source_locator": url,
            "group_id": url_hash,
            "width": width,
            "height": height,
            "license_id": "CC0-1.0" if "cc0" in license_raw else "PDM",
            "license_url": row.get("license_url") or None,
            "file_sha256": sha256 if sha256 and len(sha256) == 64 else None,
            "license_metadata_status": "verified",
        }

    def get_metadata_from_fixture(self, fixture_path: str | Path) -> list[dict]:
        """Load metadata from a local JSON fixture (for offline testing)."""
        import json
        return json.loads(Path(fixture_path).read_text(encoding="utf-8"))

    # ------------------------------------------------------------------ download

    def download_sample(self, record: dict, dest_dir: str | Path) -> Path:
        """Download a PD12M image from its URL.

        Returns the local path to the downloaded file.
        """
        import httpx

        dest_dir = Path(dest_dir)
        dest_dir.mkdir(parents=True, exist_ok=True)

        url = record["source_locator"]
        filename = record["source_sample_id"] + _url_ext(url)
        dest = dest_dir / filename

        if dest.exists():
            return dest

        part = dest.with_suffix(dest.suffix + ".part")
        client = httpx.Client(
            timeout=httpx.Timeout(connect=30.0, read=120.0, write=60.0, pool=10.0),
            follow_redirects=True,
        )
        try:
            with client.stream("GET", url) as resp:
                resp.raise_for_status()
                with open(part, "wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1 << 16):
                        fh.write(chunk)
            part.replace(dest)
        except Exception:
            part.unlink(missing_ok=True)
            raise
        finally:
            client.close()

        return dest

    # ------------------------------------------------------------------ revision

    def get_source_revision(self, revision: str | None = None) -> str:
        """Return the HuggingFace commit hash for the PD12M repository."""
        repo_id = getattr(self._cfg, "repository", self.REPO_ID)
        try:
            info = huggingface_hub.repo_info(repo_id, repo_type="dataset", revision=revision)
            return str(info.sha or "unknown")
        except Exception as e:
            log.warning("Could not get PD12M revision: %s", e)
            return "unknown"


# ------------------------------------------------------------------ helpers

def _safe_int(v: Any) -> int | None:
    try:
        return int(v) if v is not None else None
    except (ValueError, TypeError):
        return None


def _url_ext(url: str) -> str:
    path = url.split("?")[0].split("#")[0]
    name = path.rstrip("/").split("/")[-1]
    dot = name.rfind(".")
    return name[dot:].lower() if dot >= 0 else ".jpg"


def _detect_columns(parquet_path: str) -> list[str]:
    """Return the column names we care about that exist in the shard."""
    schema = pq.read_schema(parquet_path)
    want = {
        "url", "URL", "width", "Width", "height", "Height",
        "license", "License", "license_url", "sha256", "file_hash",
    }
    return [name for name in schema.names if name in want]
