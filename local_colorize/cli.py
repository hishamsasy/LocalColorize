from __future__ import annotations

import argparse
from pathlib import Path

from .service import DDColorService


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Colorize a photo with DDColor or SDXL.")
    parser.add_argument("input", type=Path, help="Path to the source image.")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="Optional output path. Defaults to outputs/<name>_colorized.png",
    )
    parser.add_argument(
        "--pipeline",
        choices=["ddcolor", "sdxl"],
        default="ddcolor",
        help="Pipeline to use: ddcolor (fast) or sdxl (Grok-quality). Default: ddcolor",
    )

    # SDXL-specific options (ignored when --pipeline ddcolor)
    sdxl = parser.add_argument_group("SDXL options (--pipeline sdxl only)")
    sdxl.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Positive prompt for SDXL. Uses built-in default when omitted.",
    )
    sdxl.add_argument(
        "--denoise",
        type=float,
        default=0.60,
        help="SDXL denoise strength 0.45–0.80 (0.55=faithful, 0.65=cinematic). Default: 0.60",
    )
    sdxl.add_argument(
        "--controlnet-scale",
        type=float,
        default=0.75,
        dest="controlnet_scale",
        help="ControlNet conditioning scale 0.5–1.0. Default: 0.75",
    )
    sdxl.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible SDXL output. Default: 42",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.input.exists():
        raise SystemExit(f"Input file not found: {args.input}")

    suffix = args.pipeline
    output_path = args.output or Path("outputs") / f"{args.input.stem}_colorized_{suffix}.png"

    if args.pipeline == "sdxl":
        from .sdxl_service import SDXLService

        service = SDXLService()
        saved = service.colorize_file(
            args.input,
            output_path,
            positive_prompt=args.prompt,
            denoise=args.denoise,
            controlnet_scale=args.controlnet_scale,
            seed=args.seed,
        )
    else:
        service = DDColorService()
        saved = service.colorize_file(args.input, output_path)

    print(f"Saved colorized image to {saved}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
