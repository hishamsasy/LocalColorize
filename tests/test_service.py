"""Unit tests for DDColorService."""
from __future__ import annotations

from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image

from local_colorize.service import DDColorService


@pytest.fixture()
def grey_image() -> Image.Image:
    """64x64 grey RGB image with no model dependencies."""
    return Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))


@pytest.fixture()
def mock_run_model(grey_image: Image.Image):
    """Patch model execution so no checkpoint is downloaded during tests."""
    with patch.object(
        DDColorService,
        "_run_model",
        return_value=grey_image.copy(),
    ) as mock:
        yield mock


class TestDDColorServiceColorize:
    def test_returns_rgb_image(self, grey_image, mock_run_model):
        svc = DDColorService()
        result = svc.colorize(grey_image)

        assert isinstance(result, Image.Image)
        assert result.mode == "RGB"

    def test_output_size_matches_input(self, grey_image, mock_run_model):
        svc = DDColorService()
        result = svc.colorize(grey_image)

        assert result.size == grey_image.size

    def test_model_called_once_per_image(self, grey_image, mock_run_model):
        svc = DDColorService()

        svc.colorize(grey_image)
        svc.colorize(grey_image)

        assert mock_run_model.call_count == 2

    def test_lazy_load_creates_model_once(self):
        model = MagicMock()

        with patch(
            "modelscope.hub.snapshot_download.snapshot_download",
            return_value="fake-model-dir",
        ) as download:
            with patch(
                "modelscope.models.cv.image_colorization.DDColorForImageColorization",
                return_value=model,
            ) as factory:
                with patch("torch.cuda.is_available", return_value=False):
                    svc = DDColorService()
                    svc._get_model()
                    svc._get_model()

        download.assert_called_once_with("damo/cv_ddcolor_image-colorization")
        factory.assert_called_once_with(model_dir="fake-model-dir")
        model.to.assert_called_once()
        model.eval.assert_called_once()


class TestDDColorServiceNormalizeOutput:
    def _svc(self) -> DDColorService:
        return DDColorService()

    def test_accepts_pil_image(self, grey_image):
        result = self._svc()._normalize_output(grey_image)
        assert result.mode == "RGB"

    def test_accepts_dict_output_img(self, grey_image):
        result = self._svc()._normalize_output({"output_img": grey_image})
        assert result.mode == "RGB"

    def test_accepts_dict_output_image(self, grey_image):
        result = self._svc()._normalize_output({"output_image": grey_image})
        assert result.mode == "RGB"

    def test_accepts_numpy_uint8(self):
        arr = np.full((32, 32, 3), 200, dtype=np.uint8)
        result = DDColorService()._normalize_output(arr)

        assert result.mode == "RGB"
        assert result.size == (32, 32)

    def test_accepts_numpy_float32(self):
        arr = np.full((32, 32, 3), 0.8, dtype=np.float32) * 255
        result = DDColorService()._normalize_output(arr)

        assert result.mode == "RGB"

    def test_raises_on_unsupported_type(self):
        with pytest.raises(TypeError):
            DDColorService()._normalize_output("not_an_image")


class TestDDColorServiceColorizeFile:
    def test_creates_output_file(self, tmp_path, grey_image, mock_run_model):
        src = tmp_path / "source.png"
        grey_image.save(src)
        dst = tmp_path / "out" / "result.png"

        svc = DDColorService()
        saved = svc.colorize_file(src, dst)

        assert saved == dst
        assert dst.exists()

    def test_creates_parent_directories(
        self,
        tmp_path,
        grey_image,
        mock_run_model,
    ):
        src = tmp_path / "source.png"
        grey_image.save(src)
        dst = tmp_path / "deep" / "nested" / "result.png"

        svc = DDColorService()
        svc.colorize_file(src, dst)

        assert dst.exists()
