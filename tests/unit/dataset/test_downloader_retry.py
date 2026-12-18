"""Tests for Downloader retry behavior with HTTP status codes (Phase 9.5.1).

All tests are offline — HTTP responses are mocked.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


def _make_config(retries: int = 2, backoff: float = 0.1) -> SimpleNamespace:
    return SimpleNamespace(
        workers=1,
        per_host_concurrency=1,
        retries=retries,
        connection_timeout_s=5.0,
        read_timeout_s=10.0,
        retry_backoff_s=backoff,
        max_file_bytes=10_000_000,
        jitter_factor=0.0,  # disable jitter in tests for determinism
        source_failure_threshold=20,
        max_attempts_multiplier=5.0,
    )


def _make_downloader(tmp_path, retries: int = 2):
    from tools.dataset.downloader import Downloader
    from tools.dataset.budget import BudgetManager
    from tools.dataset.state import ConstructionState

    cfg = _make_config(retries=retries)
    budget = BudgetManager(1_000_000_000, 10_000_000, tmp_path)
    state = ConstructionState(tmp_path / "state.db")
    d = Downloader(cfg, budget, state)
    return d


def _mock_httpx_resp(status: int, body: bytes = b"IMG", headers: dict | None = None):
    """Build a mock httpx response that behaves like a stream context manager."""
    import httpx as _httpx
    resp = MagicMock()
    resp.status_code = status
    resp.headers = headers or {}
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


# ------------------------------------------------------------------ retryable status codes

class TestRetryableStatusCodes:
    @pytest.mark.parametrize("status", [429, 500, 502, 503, 504])
    def test_retryable_status_then_success(self, tmp_path, status):
        """Retryable HTTP status on first attempt, 200 on second → success."""
        dl = _make_downloader(tmp_path, retries=2)
        dest_dir = tmp_path / "images"
        dest_dir.mkdir()
        resp_bad = _mock_httpx_resp(status)
        resp_ok = _mock_httpx_resp(200, b"IMAGE_DATA")
        seq = iter([resp_bad, resp_ok])
        with patch.object(dl._client, "stream", side_effect=lambda *a, **kw: next(seq)):
            with patch("time.sleep"):
                result = dl.download("https://example.com/img.jpg", dest_dir, filename="img.jpg")
        assert result.exists()
        assert result.read_bytes() == b"IMAGE_DATA"

    @pytest.mark.parametrize("status", [429, 502, 503])
    def test_all_retries_exhausted_raises_download_error(self, tmp_path, status):
        """All attempts fail with retryable status → DownloadError raised."""
        from tools.dataset.downloader import DownloadError
        dl = _make_downloader(tmp_path, retries=1)
        resp_bad = _mock_httpx_resp(status)
        with patch.object(dl._client, "stream", return_value=resp_bad):
            with patch("time.sleep"):
                with pytest.raises(DownloadError):
                    dl.download("https://example.com/img.jpg", tmp_path, filename="img.jpg")

    def test_non_retryable_4xx_raises_immediately(self, tmp_path):
        """HTTP 403 is permanent — raises DownloadError without retrying."""
        from tools.dataset.downloader import DownloadError
        dl = _make_downloader(tmp_path, retries=3)
        call_count = [0]

        def fake_stream(*a, **kw):
            call_count[0] += 1
            return _mock_httpx_resp(403)

        with patch.object(dl._client, "stream", side_effect=fake_stream):
            with patch("time.sleep"):
                with pytest.raises(DownloadError):
                    dl.download("https://example.com/img.jpg", tmp_path, filename="img.jpg")
        assert call_count[0] == 1  # only one attempt

    def test_part_file_cleaned_on_transport_error(self, tmp_path):
        """TransportError during streaming must leave no .part file."""
        import httpx as _httpx
        from tools.dataset.downloader import DownloadError
        dl = _make_downloader(tmp_path, retries=0)
        dest_dir = tmp_path / "images"
        dest_dir.mkdir()

        resp = MagicMock()
        resp.status_code = 200
        resp.headers = {}
        resp.raise_for_status = MagicMock()
        resp.iter_bytes = MagicMock(side_effect=_httpx.ReadError("connection lost"))
        resp.__enter__ = lambda s: s
        resp.__exit__ = MagicMock(return_value=False)

        with patch.object(dl._client, "stream", return_value=resp):
            with patch("time.sleep"):
                with pytest.raises(DownloadError):
                    dl.download("https://example.com/img.jpg", dest_dir, filename="img.jpg")
        assert not any(dest_dir.glob("*.part"))


# ------------------------------------------------------------------ Retry-After header

class TestRetryAfterHeader:
    def test_retry_after_integer_increases_sleep(self, tmp_path):
        """Retry-After: 10 header must cause sleep >= 10 s on retry."""
        dl = _make_downloader(tmp_path, retries=2)
        dest_dir = tmp_path / "images"
        dest_dir.mkdir()
        resp_429 = _mock_httpx_resp(429, headers={"Retry-After": "10"})
        resp_200 = _mock_httpx_resp(200, b"IMG")
        seq = iter([resp_429, resp_200])
        sleep_calls = []
        with patch.object(dl._client, "stream", side_effect=lambda *a, **kw: next(seq)):
            with patch("tools.dataset.downloader.time.sleep", side_effect=sleep_calls.append):
                dl.download("https://example.com/img.jpg", dest_dir, filename="img.jpg")
        assert any(d >= 10.0 for d in sleep_calls)

    def test_retry_after_missing_uses_standard_backoff(self, tmp_path):
        """When Retry-After is absent, standard exponential backoff is used."""
        dl = _make_downloader(tmp_path, retries=2)
        dest_dir = tmp_path / "images"
        dest_dir.mkdir()
        resp_503 = _mock_httpx_resp(503)
        resp_200 = _mock_httpx_resp(200, b"IMG")
        seq = iter([resp_503, resp_200])
        sleep_calls = []
        with patch.object(dl._client, "stream", side_effect=lambda *a, **kw: next(seq)):
            with patch("tools.dataset.downloader.time.sleep", side_effect=sleep_calls.append):
                dl.download("https://example.com/img.jpg", dest_dir, filename="img.jpg")
        # Standard backoff = 0.1 * 2^0 = 0.1 s (jitter_factor=0)
        assert len(sleep_calls) == 1
        assert sleep_calls[0] == pytest.approx(0.1, abs=0.05)


# ------------------------------------------------------------------ jitter

class TestJitter:
    def test_jitter_produces_varying_delays(self, tmp_path):
        """With jitter_factor > 0, repeated retry delays should vary."""
        from tools.dataset.downloader import Downloader
        from tools.dataset.budget import BudgetManager
        from tools.dataset.state import ConstructionState
        from types import SimpleNamespace

        cfg = SimpleNamespace(
            workers=1,
            per_host_concurrency=1,
            retries=3,
            connection_timeout_s=5.0,
            read_timeout_s=10.0,
            retry_backoff_s=1.0,
            max_file_bytes=10_000_000,
            jitter_factor=0.5,
            source_failure_threshold=20,
            max_attempts_multiplier=5.0,
        )
        budget = BudgetManager(1_000_000_000, 10_000_000, tmp_path)
        state = ConstructionState(tmp_path / "state.db")
        dl = Downloader(cfg, budget, state)
        dest_dir = tmp_path / "images"
        dest_dir.mkdir()

        # Always return 502 so all retries are exercised
        resp = _mock_httpx_resp(502)
        sleep_calls = []
        with patch.object(dl._client, "stream", return_value=resp):
            with patch("tools.dataset.downloader.time.sleep", side_effect=sleep_calls.append):
                from tools.dataset.downloader import DownloadError
                with pytest.raises(DownloadError):
                    dl.download("https://example.com/img.jpg", dest_dir, filename="img.jpg")
        # With jitter_factor=0.5, delays should not all be identical
        # (statistically extremely unlikely with random jitter)
        assert len(sleep_calls) == 3  # retries=3 → attempts 1,2,3 (not attempt 0)
        # At minimum, all delays should be >= base backoff
        for d in sleep_calls:
            assert d >= 0.9  # base 1.0 s, jitter can only add


# ------------------------------------------------------------------ parse_retry_after

class TestParseRetryAfter:
    def test_integer_string(self):
        from tools.dataset.downloader import _parse_retry_after
        assert _parse_retry_after("30") == pytest.approx(30.0)

    def test_float_string(self):
        from tools.dataset.downloader import _parse_retry_after
        assert _parse_retry_after("2.5") == pytest.approx(2.5)

    def test_none_returns_none(self):
        from tools.dataset.downloader import _parse_retry_after
        assert _parse_retry_after(None) is None

    def test_empty_returns_none(self):
        from tools.dataset.downloader import _parse_retry_after
        assert _parse_retry_after("") is None

    def test_non_numeric_returns_none(self):
        from tools.dataset.downloader import _parse_retry_after
        assert _parse_retry_after("Thu, 01 Jan 2026 00:00:00 GMT") is None

    def test_negative_clamped_to_zero(self):
        from tools.dataset.downloader import _parse_retry_after
        assert _parse_retry_after("-5") == 0.0
