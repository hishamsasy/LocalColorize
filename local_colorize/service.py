from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


class DDColorService:
    def __init__(
        self,
        model_id: str = "damo/cv_ddcolor_image-colorization",
    ) -> None:
        self.model_id = model_id
        self._model = None
        self._device = None

    def _get_model(self):
        if self._model is None:
            try:
                import torch
                from modelscope.hub.snapshot_download import snapshot_download
                from modelscope.models.cv.image_colorization import (
                    DDColorForImageColorization,
                )
            except ModuleNotFoundError as exc:
                missing_package = exc.name or "a required package"
                raise RuntimeError(
                    "DDColor dependencies are incomplete. "
                    f"Missing package: {missing_package}. "
                    "Run: pip install -r requirements.txt"
                ) from exc

            model_dir = snapshot_download(self.model_id)
            self._device = torch.device(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            self._model = DDColorForImageColorization(model_dir=model_dir)
            self._model.to(self._device)
            self._model.eval()
        return self._model

    def _prepare_tensor(self, image: Image.Image):
        import torch

        rgb = np.asarray(image.convert("RGB"), dtype=np.float32) / 255.0
        original_l = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[:, :, :1]

        resized = cv2.resize(rgb, (512, 512))
        resized_l = cv2.cvtColor(resized, cv2.COLOR_RGB2LAB)[:, :, :1]
        gray_lab = np.concatenate(
            (resized_l, np.zeros_like(resized_l), np.zeros_like(resized_l)),
            axis=-1,
        )
        gray_rgb = cv2.cvtColor(gray_lab, cv2.COLOR_LAB2RGB)
        tensor = torch.from_numpy(gray_rgb.transpose((2, 0, 1))).float()
        tensor = tensor.unsqueeze(0).to(self._device)
        return tensor, original_l

    def _run_model(self, image: Image.Image) -> Image.Image:
        import torch
        import torch.nn.functional as F

        model = self._get_model()
        tensor, original_l = self._prepare_tensor(image)
        height, width = image.size[1], image.size[0]

        with torch.no_grad():
            output_ab = model({"img": tensor}).cpu()

        output_ab = F.interpolate(output_ab, size=(height, width))
        output_ab = output_ab[0].float().numpy().transpose(1, 2, 0)
        output_lab = np.concatenate((original_l, output_ab), axis=-1)
        output_rgb = cv2.cvtColor(output_lab, cv2.COLOR_LAB2RGB)
        output_rgb = np.clip(output_rgb * 255.0, 0, 255).astype(np.uint8)
        return Image.fromarray(output_rgb, mode="RGB")

    def colorize(self, image: Image.Image) -> Image.Image:
        result = self._run_model(image)
        return self._normalize_output(result)

    def colorize_file(self, source: Path, destination: Path) -> Path:
        image = Image.open(source).convert("RGB")
        output = self.colorize(image)
        destination.parent.mkdir(parents=True, exist_ok=True)
        output.save(destination)
        return destination

    def _normalize_output(self, result: Any) -> Image.Image:
        if isinstance(result, Image.Image):
            return result.convert("RGB")

        if isinstance(result, dict):
            for key in ("output_img", "output_image", "image", "result"):
                if key in result:
                    return self._normalize_output(result[key])

        if isinstance(result, np.ndarray):
            array = result
            if array.dtype != np.uint8:
                array = np.clip(array, 0, 255).astype(np.uint8)
            return Image.fromarray(array).convert("RGB")

        raise TypeError(f"Unsupported DDColor output type: {type(result)!r}")


_service = DDColorService()


def colorize_image(image: Image.Image) -> Image.Image:
    return _service.colorize(image)
