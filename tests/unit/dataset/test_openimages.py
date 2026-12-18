"""Tests for the Open Images V7 source adapter (Phase 9.5.1).

All tests are offline — no network access is used.  httpx responses are
mocked via unittest.mock.
"""
from __future__ import annotations

import io
import textwrap
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, call

import pytest


# ------------------------------------------------------------------ helpers

def _make_csv(rows: list[dict]) -> str:
    """Build a minimal Open Images CSV string from a list of row dicts."""
    fieldnames = [
        "ImageID", "Subset", "OriginalURL", "OriginalLandingURL",
        "License", "AuthorProfileURL", "Author", "Title",
        "OriginalSize", "OriginalMD5", "Thumbnail300KURL", "Rotation",
    ]
    lines = [",".join(fieldnames)]
    for row in rows:
        lines.append(",".join(row.get(f, "") for f in fieldnames))
    return "\n".join(lines)


def _default_row(image_id: str = "abc123", subset: str = "train") -> dict:
    return {
        "ImageID": image_id,
        "Subset": subset,
        "OriginalURL": f"https://farm1.staticflickr.com/123/{image_id}_o.jpg",
        "OriginalLandingURL": f"https://www.flickr.com/photos/user/{image_id}",
        "License": "https://creativecommons.org/licenses/by/4.0/",
        "AuthorProfileURL": "https://www.flickr.com/photos/user/",
        "Author": "Test Author",
        "Title": "Test Image",
        "OriginalSize": "500000",
        "OriginalMD5": "abc",
        "Thumbnail300KURL": "https://c1.staticflickr.com/thumb.jpg",
        "Rotation": "0.0",
    }


def _make_config(allow_fallback_url: bool = False):
    return SimpleNamespace(
        enabled=True,
        version="v7",
        ratio=0.3,
        preserve_official_splits=True,
        allow_fallback_url=allow_fallback_url,
    )


def _make_source(tmp_path, allow_fallback_url: bool = False):
    from tools.dataset.sources.openimages import OpenImagesSource
    from tools.dataset.budget import BudgetManager
    from tools.dataset.state import ConstructionState

    cfg = _make_config(allow_fallback_url=allow_fallback_url)
    budget = BudgetManager(1_000_000_000, 10_000_000, tmp_path)
    state = ConstructionState(tmp_path / "state.db")
    return OpenImagesSource(cfg, budget, state, tmp_path)


# ------------------------------------------------------------------ S3 URL construction

class TestS3UrlConstruction:
    def test_train_url(self):
        from tools.dataset.sources.openimages import _s3_url
        url = _s3_url("train", "abc123")
        assert url == "https://open-images-dataset.s3.amazonaws.com/train/abc123.jpg"

    def test_validation_url(self):
        from tools.dataset.sources.openimages import _s3_url
        url = _s3_url("validation", "xyz789")
        assert url == "https://open-images-dataset.s3.amazonaws.com/validation/xyz789.jpg"

    def test_test_url(self):
        from tools.dataset.sources.openimages import _s3_url
        url = _s3_url("test", "def456")
        assert url == "https://open-images-dataset.s3.amazonaws.com/test/def456.jpg"

    def test_unknown_split_falls_back_to_train(self):
        from tools.dataset.sources.openimages import _s3_url
        url = _s3_url("unknown_split", "abc123")
        assert url == "https://open-images-dataset.s3.amazonaws.com/train/abc123.jpg"

    def test_train_mini_subset_maps_to_train(self):
        from tools.dataset.sources.openimages import _s3_split_for_subset
        assert _s3_split_for_subset("train_mini") == "train"

    def test_train_boxable_maps_to_train(self):
        from tools.dataset.sources.openimages import _s3_split_for_subset
        assert _s3_split_for_subset("train_boxable") == "train"

    def test_validation_subset(self):
        from tools.dataset.sources.openimages import _s3_split_for_subset
        assert _s3_split_for_subset("validation") == "validation"

    def test_test_subset(self):
        from tools.dataset.sources.openimages import _s3_split_for_subset
        assert _s3_split_for_subset("test") == "test"


# ------------------------------------------------------------------ upstream split preservation

class TestUpstreamSplitPreservation:
    def test_validation_subset_in_csv_uses_validation_s3_url(self, tmp_path):
        """Subset='validation' in CSV must produce a validation/ S3 URL,
        even when get_metadata(split='train') is called."""
        src = _make_source(tmp_path)
        csv_text = _make_csv([_default_row("img001", subset="validation")])
        candidates = src._parse_csv(csv_text, split="train", limit=None)
        assert len(candidates) == 1
        c = candidates[0]
        assert c["source_split"] == "validation"
        assert "validation" in c["download_url"]
        assert "train" not in c["download_url"]

    def test_train_mini_subset_uses_train_s3_url(self, tmp_path):
        src = _make_source(tmp_path)
        csv_text = _make_csv([_default_row("img002", subset="train_mini")])
        candidates = src._parse_csv(csv_text, split="train", limit=None)
        assert candidates[0]["source_split"] == "train"
        assert "/train/" in candidates[0]["download_url"]

    def test_source_locator_is_s3_not_flickr(self, tmp_path):
        """source_locator must be the S3 URL, not the OriginalURL."""
        src = _make_source(tmp_path)
        csv_text = _make_csv([_default_row("img003")])
        candidates = src._parse_csv(csv_text, split="train", limit=None)
        c = candidates[0]
        assert "s3.amazonaws.com" in c["source_locator"]
        assert "flickr" not in c["source_locator"]

    def test_flickr_url_preserved_as_provenance(self, tmp_path):
        src = _make_source(tmp_path)
        csv_text = _make_csv([_default_row("img004")])
        candidates = src._parse_csv(csv_text, split="train", limit=None)
        c = candidates[0]
        assert c["flickr_url"] is not None
        assert "flickr" in c["flickr_url"]

    def test_download_url_equals_source_locator(self, tmp_path):
        src = _make_source(tmp_path)
        csv_text = _make_csv([_default_row("img005")])
        candidates = src._parse_csv(csv_text, split="train", limit=None)
        c = candidates[0]
        assert c["download_url"] == c["source_locator"]

    def test_missing_subset_column_falls_back_to_split_param(self, tmp_path):
        src = _make_source(tmp_path)
        # CSV row without Subset column
        csv_text = "ImageID,OriginalURL,License\nimg006,https://example.com/img.jpg,\n"
        candidates = src._parse_csv(csv_text, split="validation", limit=None)
        assert len(candidates) == 1
        assert candidates[0]["source_split"] == "validation"


# ------------------------------------------------------------------ S3 404 handling

class TestS3ObjectNotFound:
    def _mock_response(self, status_code: int, headers: dict | None = None):
        resp = MagicMock()
        resp.status_code = status_code
        resp.headers = headers or {}
        resp.request = MagicMock()
        resp.__enter__ = lambda s: s
        resp.__exit__ = MagicMock(return_value=False)
        return resp

    def test_404_raises_S3ObjectNotFound(self, tmp_path):
        from tools.dataset.sources.openimages import OpenImagesSource, S3ObjectNotFound
        src = _make_source(tmp_path)
        resp = self._mock_response(404)
        record = {
            "source_sample_id": "img_missing",
            "source_split": "train",
            "download_url": "https://open-images-dataset.s3.amazonaws.com/train/img_missing.jpg",
            "flickr_url": None,
        }
        with patch.object(src._client, "stream", return_value=resp):
            with pytest.raises(S3ObjectNotFound):
                src.download_sample(record, tmp_path / "images")

    def test_404_part_file_cleaned_up(self, tmp_path):
        from tools.dataset.sources.openimages import S3ObjectNotFound
        src = _make_source(tmp_path)
        dest_dir = tmp_path / "images"
        dest_dir.mkdir()
        resp = self._mock_response(404)
        record = {
            "source_sample_id": "img_404",
            "source_split": "train",
            "download_url": "https://open-images-dataset.s3.amazonaws.com/train/img_404.jpg",
            "flickr_url": None,
        }
        with patch.object(src._client, "stream", return_value=resp):
            with pytest.raises(S3ObjectNotFound):
                src.download_sample(record, dest_dir)
        # .part file must not remain
        assert not any(dest_dir.glob("*.part"))

    def test_fallback_disabled_by_default(self, tmp_path):
        """When allow_fallback_url=False, 404 raises S3ObjectNotFound even with flickr_url set."""
        from tools.dataset.sources.openimages import S3ObjectNotFound
        src = _make_source(tmp_path, allow_fallback_url=False)
        resp = self._mock_response(404)
        record = {
            "source_sample_id": "img_fb",
            "source_split": "train",
            "download_url": "https://open-images-dataset.s3.amazonaws.com/train/img_fb.jpg",
            "flickr_url": "https://farm1.staticflickr.com/123/img_fb_o.jpg",
        }
        with patch.object(src._client, "stream", return_value=resp):
            with pytest.raises(S3ObjectNotFound):
                src.download_sample(record, tmp_path / "images")


# ------------------------------------------------------------------ retry behavior

class TestRetryBehavior:
    def _make_stream_sequence(self, responses: list):
        """Build a side_effect list for client.stream() calls."""
        call_idx = [0]

        def stream_cm(method, url):
            idx = call_idx[0]
            call_idx[0] += 1
            resp = responses[idx] if idx < len(responses) else responses[-1]
            resp.__enter__ = lambda s: s
            resp.__exit__ = MagicMock(return_value=False)
            return resp

        return stream_cm

    def _mock_resp(self, status: int, body: bytes = b"IMG_DATA"):
        import httpx as _httpx
        resp = MagicMock()
        resp.status_code = status
        resp.headers = {}
        resp.request = MagicMock()
        resp.__enter__ = lambda s: s
        resp.__exit__ = MagicMock(return_value=False)
        if status >= 400:
            resp.raise_for_status = MagicMock(
                side_effect=_httpx.HTTPStatusError(
                    f"HTTP {status}", request=resp.request, response=resp
                )
            )
        else:
            resp.raise_for_status = MagicMock()
            resp.iter_bytes = MagicMock(return_value=iter([body]))
        return resp

    def test_502_followed_by_200_succeeds(self, tmp_path):
        """HTTP 502 on first attempt, 200 on second → download succeeds."""
        src = _make_source(tmp_path)
        dest_dir = tmp_path / "images"
        dest_dir.mkdir()
        record = {
            "source_sample_id": "img_retry",
            "source_split": "train",
            "download_url": "https://open-images-dataset.s3.amazonaws.com/train/img_retry.jpg",
            "flickr_url": None,
        }
        resp_502 = self._mock_resp(502)
        resp_200 = self._mock_resp(200)
        seq = self._make_stream_sequence([resp_502, resp_200])
        with patch.object(src._client, "stream", side_effect=seq):
            with patch("time.sleep"):  # skip actual sleep
                result = src.download_sample(record, dest_dir)
        assert result.exists()
        assert result.name == "img_retry.jpg"

    def test_retry_exhaustion_raises_ioerror(self, tmp_path):
        """All attempts return 503 → IOError after retries exhausted."""
        src = _make_source(tmp_path)
        resp_503 = self._mock_resp(503)
        record = {
            "source_sample_id": "img_exhaust",
            "source_split": "train",
            "download_url": "https://open-images-dataset.s3.amazonaws.com/train/img_exhaust.jpg",
            "flickr_url": None,
        }
        with patch.object(src._client, "stream", return_value=resp_503):
            with patch("time.sleep"):
                with pytest.raises(IOError):
                    src.download_sample(record, tmp_path / "images")

    def test_part_file_cleaned_after_retry_exhaustion(self, tmp_path):
        src = _make_source(tmp_path)
        dest_dir = tmp_path / "images"
        dest_dir.mkdir()
        resp_502 = self._mock_resp(502)
        record = {
            "source_sample_id": "img_clean",
            "source_split": "train",
            "download_url": "https://open-images-dataset.s3.amazonaws.com/train/img_clean.jpg",
            "flickr_url": None,
        }
        with patch.object(src._client, "stream", return_value=resp_502):
            with patch("time.sleep"):
                with pytest.raises(IOError):
                    src.download_sample(record, dest_dir)
        assert not any(dest_dir.glob("*.part"))

    def test_retry_after_header_respected(self, tmp_path):
        """Retry-After header value must be used as minimum sleep duration."""
        src = _make_source(tmp_path)
        dest_dir = tmp_path / "images"
        dest_dir.mkdir()
        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_429.headers = {"Retry-After": "5"}
        resp_429.request = MagicMock()
        resp_429.__enter__ = lambda s: s
        resp_429.__exit__ = MagicMock(return_value=False)
        resp_200 = self._mock_resp(200)
        seq = self._make_stream_sequence([resp_429, resp_200])
        sleep_calls = []
        with patch.object(src._client, "stream", side_effect=seq):
            with patch("tools.dataset.sources.openimages.time.sleep", side_effect=sleep_calls.append):
                record = {
                    "source_sample_id": "img_ra",
                    "source_split": "train",
                    "download_url": "https://open-images-dataset.s3.amazonaws.com/train/img_ra.jpg",
                    "flickr_url": None,
                }
                src.download_sample(record, dest_dir)
        # At least one sleep of >= 5 seconds must have been requested
        assert any(d >= 5.0 for d in sleep_calls)

    def test_404_not_retried(self, tmp_path):
        """HTTP 404 is permanent — only one attempt should be made."""
        from tools.dataset.sources.openimages import S3ObjectNotFound
        src = _make_source(tmp_path)
        call_count = [0]

        def stream_cm(method, url):
            call_count[0] += 1
            resp = MagicMock()
            resp.status_code = 404
            resp.headers = {}
            resp.request = MagicMock()
            resp.__enter__ = lambda s: s
            resp.__exit__ = MagicMock(return_value=False)
            return resp

        record = {
            "source_sample_id": "img_perm",
            "source_split": "train",
            "download_url": "https://open-images-dataset.s3.amazonaws.com/train/img_perm.jpg",
            "flickr_url": None,
        }
        with patch.object(src._client, "stream", side_effect=stream_cm):
            with pytest.raises(S3ObjectNotFound):
                src.download_sample(record, tmp_path / "images")
        assert call_count[0] == 1  # only one attempt

    def test_fallback_url_used_on_s3_404_when_enabled(self, tmp_path):
        """With allow_fallback_url=True, flickr_url is tried after S3 404."""
        src = _make_source(tmp_path, allow_fallback_url=True)
        dest_dir = tmp_path / "images"
        dest_dir.mkdir()

        resp_404 = MagicMock()
        resp_404.status_code = 404
        resp_404.headers = {}
        resp_404.request = MagicMock()
        resp_200 = self._mock_resp(200)

        call_urls = []

        def stream_cm(method, url):
            call_urls.append(url)
            r = resp_404 if "s3.amazonaws.com" in url else resp_200
            r.__enter__ = lambda s: s
            r.__exit__ = MagicMock(return_value=False)
            return r

        record = {
            "source_sample_id": "img_fallback",
            "source_split": "train",
            "download_url": "https://open-images-dataset.s3.amazonaws.com/train/img_fallback.jpg",
            "flickr_url": "https://farm1.staticflickr.com/123/img_fallback_o.jpg",
        }
        with patch.object(src._client, "stream", side_effect=stream_cm):
            result = src.download_sample(record, dest_dir)
        assert result.exists()
        assert any("flickr" in u for u in call_urls)


# ------------------------------------------------------------------ parse_csv metadata

class TestParseCsv:
    def test_license_mapped_correctly(self, tmp_path):
        src = _make_source(tmp_path)
        row = _default_row("lictest")
        row["License"] = "https://creativecommons.org/licenses/by/4.0/"
        csv_text = _make_csv([row])
        candidates = src._parse_csv(csv_text, "train", None)
        assert candidates[0]["license_id"] == "CC-BY-4.0"

    def test_unknown_license_becomes_custom(self, tmp_path):
        src = _make_source(tmp_path)
        row = _default_row("custlic")
        row["License"] = "https://example.com/some-license"
        csv_text = _make_csv([row])
        candidates = src._parse_csv(csv_text, "train", None)
        assert candidates[0]["license_id"] == "custom"

    def test_limit_respected(self, tmp_path):
        src = _make_source(tmp_path)
        rows = [_default_row(f"img{i:03d}") for i in range(10)]
        csv_text = _make_csv(rows)
        candidates = src._parse_csv(csv_text, "train", limit=3)
        assert len(candidates) == 3

    def test_sample_id_format(self, tmp_path):
        src = _make_source(tmp_path)
        csv_text = _make_csv([_default_row("myid")])
        candidates = src._parse_csv(csv_text, "train", None)
        assert candidates[0]["sample_id"] == "openimages::myid"

    def test_missing_image_id_skipped(self, tmp_path):
        src = _make_source(tmp_path)
        csv_text = "ImageID,Subset,OriginalURL,License\n,train,https://example.com/img.jpg,\n"
        candidates = src._parse_csv(csv_text, "train", None)
        assert candidates == []

    def test_original_size_parsed(self, tmp_path):
        src = _make_source(tmp_path)
        row = _default_row("sizetest")
        row["OriginalSize"] = "1234567"
        csv_text = _make_csv([row])
        candidates = src._parse_csv(csv_text, "train", None)
        assert candidates[0]["original_size"] == 1234567

    def test_original_size_missing_is_none(self, tmp_path):
        src = _make_source(tmp_path)
        row = _default_row("sizenone")
        row["OriginalSize"] = ""
        csv_text = _make_csv([row])
        candidates = src._parse_csv(csv_text, "train", None)
        assert candidates[0]["original_size"] is None
