"""
Unit tests for the CLI argument parser.

The actual colorize calls are patched so no GPU is required.
"""
from __future__ import annotations

from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from local_colorize.cli import build_parser


# ── Parser tests ──────────────────────────────────────────────────────────────

class TestBuildParser:
    def test_defaults(self):
        args = build_parser().parse_args(["inputs/grey.png"])
        assert args.input == Path("inputs/grey.png")
        assert args.output is None
        assert args.pipeline == "ddcolor"
        assert args.denoise == pytest.approx(0.60)
        assert args.controlnet_scale == pytest.approx(0.75)
        assert args.seed == 42

    def test_sdxl_pipeline(self):
        args = build_parser().parse_args(["x.png", "--pipeline", "sdxl"])
        assert args.pipeline == "sdxl"

    def test_custom_denoise(self):
        args = build_parser().parse_args(["x.png", "--pipeline", "sdxl", "--denoise", "0.65"])
        assert args.denoise == pytest.approx(0.65)

    def test_custom_output(self, tmp_path):
        out = tmp_path / "result.png"
        args = build_parser().parse_args(["x.png", "-o", str(out)])
        assert args.output == out

    def test_invalid_pipeline_rejected(self):
        with pytest.raises(SystemExit):
            build_parser().parse_args(["x.png", "--pipeline", "unknown"])


# ── main() integration ────────────────────────────────────────────────────────

class TestMain:
    def test_ddcolor_path(self, tmp_path):
        src = tmp_path / "grey.png"
        src.write_bytes(b"")  # placeholder — service is patched
        dst = tmp_path / "out.png"

        with patch("local_colorize.cli.DDColorService") as MockSvc:
            instance = MockSvc.return_value
            instance.colorize_file.return_value = dst

            from local_colorize.cli import main
            import sys
            with patch.object(sys, "argv", ["cli", str(src), "-o", str(dst)]):
                code = main()

        assert code == 0
        instance.colorize_file.assert_called_once_with(src, dst)

    def test_sdxl_path(self, tmp_path):
        src = tmp_path / "grey.png"
        src.write_bytes(b"")
        dst = tmp_path / "out.png"

        with patch("local_colorize.cli.DDColorService"):
            with patch("local_colorize.sdxl_service.SDXLService") as MockSvc:
                instance = MockSvc.return_value
                instance.colorize_file.return_value = dst

                from local_colorize.cli import main
                import sys
                with patch.object(
                    sys, "argv",
                    ["cli", str(src), "-o", str(dst), "--pipeline", "sdxl"],
                ):
                    code = main()

        assert code == 0

    def test_missing_input_exits(self, tmp_path):
        from local_colorize.cli import main
        import sys
        with patch.object(sys, "argv", ["cli", str(tmp_path / "nonexistent.png")]):
            with pytest.raises(SystemExit):
                main()
