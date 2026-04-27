"""
Unit tests for the Gradio web UI helpers.

run_colorization and _example_paths are tested without launching a server.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from PIL import Image
import numpy as np


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture()
def grey_image() -> Image.Image:
    return Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))


@pytest.fixture()
def mock_colorize(grey_image: Image.Image):
    with patch("local_colorize.web.colorize_image", return_value=grey_image) as m:
        yield m


# ── run_colorization ──────────────────────────────────────────────────────────

class TestRunColorization:
    def test_ddcolor_returns_image_and_status(self, grey_image, mock_colorize):
        from local_colorize.web import run_colorization, PIPELINE_DDCOLOR

        result_img, status = run_colorization(grey_image, PIPELINE_DDCOLOR, "", 0.60, 0.75)

        assert isinstance(result_img, Image.Image)
        assert "complete" in status.lower()
        mock_colorize.assert_called_once_with(grey_image)

    def test_raises_on_none_image(self):
        import gradio as gr
        from local_colorize.web import run_colorization, PIPELINE_DDCOLOR

        with pytest.raises(gr.Error):
            run_colorization(None, PIPELINE_DDCOLOR, "", 0.60, 0.75)

    def test_sdxl_calls_colorize_sdxl(self, grey_image):
        from local_colorize.web import run_colorization, PIPELINE_SDXL

        mock_result = grey_image.copy()
        with patch(
            "local_colorize.sdxl_service.colorize_sdxl",
            return_value=mock_result,
        ) as m:
            # Import sdxl path — sdxl_service lazy-imported inside the function
            result_img, status = run_colorization(grey_image, PIPELINE_SDXL, "a prompt", 0.62, 0.75)

        m.assert_called_once_with(grey_image, positive_prompt="a prompt", denoise=0.62, controlnet_scale=0.75)
        assert isinstance(result_img, Image.Image)
        assert "SDXL" in status

    def test_sdxl_empty_prompt_passed_as_none(self, grey_image):
        from local_colorize.web import run_colorization, PIPELINE_SDXL

        with patch(
            "local_colorize.sdxl_service.colorize_sdxl",
            return_value=grey_image,
        ) as m:
            run_colorization(grey_image, PIPELINE_SDXL, "", 0.60, 0.75)

        _, kwargs = m.call_args
        assert kwargs["positive_prompt"] is None


# ── _example_paths ────────────────────────────────────────────────────────────

class TestExamplePaths:
    def test_returns_empty_when_no_inputs_dir(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        from local_colorize import web
        # Re-import so Path("inputs") resolves relative to tmp_path
        import importlib
        importlib.reload(web)
        assert web._example_paths() == []

    def test_returns_up_to_eight_paths(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        inputs = tmp_path / "inputs"
        inputs.mkdir()
        for i in range(10):
            (inputs / f"img{i:02d}.png").write_bytes(b"")

        import importlib
        from local_colorize import web
        importlib.reload(web)

        paths = web._example_paths()
        assert len(paths) <= 8
