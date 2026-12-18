"""Tests for tools/dataset/validation.py using synthetic images."""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def _write_png(path: Path, width: int, height: int, mode: str = "RGB") -> None:
    arr = np.zeros((height, width, 3 if mode == "RGB" else 1), dtype=np.uint8)
    arr[:, :, 0] = np.arange(width, dtype=np.uint8)  # some variation
    if mode == "RGB":
        im = Image.fromarray(arr, mode="RGB")
    elif mode == "L":
        im = Image.fromarray(arr[:, :, 0], mode="L")
    else:
        im = Image.fromarray(arr, mode="RGB")
    im.save(path)


class TestValidateImage:
    def test_valid_large_image(self, tmp_path: Path) -> None:
        from tools.dataset.validation import validate_image

        p = tmp_path / "ok.png"
        _write_png(p, 1920, 1080)
        result = validate_image(p, min_short_edge=720)
        assert result.valid is True
        assert result.width == 1920
        assert result.height == 1080
        assert result.image_format == "PNG"

    def test_too_small_rejected(self, tmp_path: Path) -> None:
        from tools.dataset.validation import validate_image

        p = tmp_path / "small.png"
        _write_png(p, 640, 480)
        result = validate_image(p, min_short_edge=720)
        assert result.valid is False
        assert "480" in result.reason or "short edge" in result.reason

    def test_exactly_at_minimum(self, tmp_path: Path) -> None:
        from tools.dataset.validation import validate_image

        p = tmp_path / "min.png"
        _write_png(p, 1280, 720)
        result = validate_image(p, min_short_edge=720)
        assert result.valid is True

    def test_missing_file(self, tmp_path: Path) -> None:
        from tools.dataset.validation import validate_image

        result = validate_image(tmp_path / "nonexistent.png", min_short_edge=0)
        assert result.valid is False
        assert "not found" in result.reason

    def test_corrupt_file(self, tmp_path: Path) -> None:
        from tools.dataset.validation import validate_image

        p = tmp_path / "corrupt.png"
        p.write_bytes(b"not an image at all")
        result = validate_image(p, min_short_edge=0)
        assert result.valid is False

    def test_greyscale_image_accepted(self, tmp_path: Path) -> None:
        from tools.dataset.validation import validate_image

        p = tmp_path / "grey.png"
        _write_png(p, 1024, 768, mode="L")
        result = validate_image(p, min_short_edge=720)
        assert result.valid is True

    def test_no_animated_check(self, tmp_path: Path) -> None:
        from tools.dataset.validation import validate_image

        # Static PNG should always pass animated check
        p = tmp_path / "static.png"
        _write_png(p, 1920, 1080)
        result = validate_image(p, min_short_edge=720, allow_animated=False)
        assert result.valid is True

    def test_allow_animated_flag(self, tmp_path: Path) -> None:
        """With allow_animated=True a static image should still pass."""
        from tools.dataset.validation import validate_image

        p = tmp_path / "static2.png"
        _write_png(p, 1920, 1080)
        result = validate_image(p, min_short_edge=720, allow_animated=True)
        assert result.valid is True


class TestComputeSHA256:
    def test_known_hash(self, tmp_path: Path) -> None:
        from tools.dataset.validation import compute_sha256

        p = tmp_path / "data.bin"
        data = b"hello world"
        p.write_bytes(data)
        expected = hashlib.sha256(data).hexdigest()
        assert compute_sha256(p) == expected

    def test_different_files_different_hash(self, tmp_path: Path) -> None:
        from tools.dataset.validation import compute_sha256

        a = tmp_path / "a.bin"
        b = tmp_path / "b.bin"
        a.write_bytes(b"aaaa")
        b.write_bytes(b"bbbb")
        assert compute_sha256(a) != compute_sha256(b)

    def test_same_content_same_hash(self, tmp_path: Path) -> None:
        from tools.dataset.validation import compute_sha256

        a = tmp_path / "a.bin"
        b = tmp_path / "b.bin"
        a.write_bytes(b"same content")
        b.write_bytes(b"same content")
        assert compute_sha256(a) == compute_sha256(b)


class TestComputePixelHash:
    def test_produces_hash_string(self, tmp_path: Path) -> None:
        from tools.dataset.validation import compute_pixel_hash

        p = tmp_path / "img.png"
        _write_png(p, 100, 100)
        h = compute_pixel_hash(p)
        assert isinstance(h, str)
        assert len(h) == 64

    def test_same_image_same_hash(self, tmp_path: Path) -> None:
        from tools.dataset.validation import compute_pixel_hash

        p1 = tmp_path / "a.png"
        p2 = tmp_path / "b.png"
        _write_png(p1, 100, 100)
        _write_png(p2, 100, 100)  # identical content
        assert compute_pixel_hash(p1) == compute_pixel_hash(p2)

    def test_different_images_different_hash(self, tmp_path: Path) -> None:
        from tools.dataset.validation import compute_pixel_hash

        p1 = tmp_path / "c.png"
        p2 = tmp_path / "d.png"
        _write_png(p1, 100, 100)
        # Slightly different image
        arr = np.ones((100, 100, 3), dtype=np.uint8) * 128
        Image.fromarray(arr).save(p2)
        assert compute_pixel_hash(p1) != compute_pixel_hash(p2)


class TestIsDecompressionBomb:
    def test_normal_image_is_not_bomb(self, tmp_path: Path) -> None:
        from tools.dataset.validation import is_decompression_bomb

        p = tmp_path / "ok.png"
        _write_png(p, 1920, 1080)
        assert is_decompression_bomb(p) is False

    def test_missing_file_returns_false(self, tmp_path: Path) -> None:
        from tools.dataset.validation import is_decompression_bomb

        assert is_decompression_bomb(tmp_path / "ghost.png") is False
