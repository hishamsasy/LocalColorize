"""
batch_colorize.py — Run DDColor and/or SDXL on every image in inputs/

Usage examples:
    python batch_colorize.py                        # DDColor only (fast)
    python batch_colorize.py --pipeline sdxl        # SDXL only (3 variants)
    python batch_colorize.py --pipeline both        # DDColor + all 3 SDXL variants
    python batch_colorize.py --denoise 0.62 --pipeline sdxl  # single SDXL denoise
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

from PIL import Image

INPUT_DIR = Path("inputs")
OUTPUT_DIR = Path("outputs/batch")

SUPPORTED_GLOBS = ["*.png", "*.jpg", "*.jpeg", "*.webp"]

SDXL_VARIANTS = [
    {"denoise": 0.55, "label": "faithful"},
    {"denoise": 0.62, "label": "balanced"},
    {"denoise": 0.68, "label": "cinematic"},
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def collect_images(directory: Path) -> list[Path]:
    found: list[Path] = []
    for glob in SUPPORTED_GLOBS:
        found.extend(sorted(directory.glob(glob)))
    return found


def stamp(msg: str) -> None:
    print(f"  {msg}", flush=True)


# ── Pipelines ─────────────────────────────────────────────────────────────────

def run_ddcolor(images: list[Path], output_dir: Path) -> None:
    from local_colorize.service import DDColorService

    print("\n[DDColor] Loading model…")
    svc = DDColorService()
    out_dir = output_dir / "ddcolor"
    out_dir.mkdir(parents=True, exist_ok=True)

    for img_path in images:
        t0 = time.perf_counter()
        out = out_dir / f"{img_path.stem}_ddcolor.png"
        svc.colorize_file(img_path, out)
        elapsed = time.perf_counter() - t0
        stamp(f"{img_path.name}  →  {out.name}  ({elapsed:.1f}s)")

    print(f"[DDColor] Done — {len(images)} image(s) saved to {out_dir}")


def run_sdxl(
    images: list[Path],
    output_dir: Path,
    variants: list[dict] | None = None,
    prompt: str | None = None,
    controlnet_scale: float = 0.75,
    seed: int = 42,
) -> None:
    from local_colorize.sdxl_service import SDXLService

    print("\n[SDXL] Loading pipeline…")
    svc = SDXLService()
    out_dir = output_dir / "sdxl"
    out_dir.mkdir(parents=True, exist_ok=True)

    active_variants = variants or SDXL_VARIANTS

    for img_path in images:
        print(f"\n  {img_path.name}")
        image = Image.open(img_path).convert("RGB")

        for v in active_variants:
            t0 = time.perf_counter()
            result = svc.colorize(
                image,
                positive_prompt=prompt,
                denoise=v["denoise"],
                controlnet_scale=controlnet_scale,
                seed=seed,
            )
            out = out_dir / f"{img_path.stem}_sdxl_{v['label']}.png"
            result.save(out)
            elapsed = time.perf_counter() - t0
            stamp(f"[{v['label']}] denoise={v['denoise']}  →  {out.name}  ({elapsed:.1f}s)")

    total = len(images) * len(active_variants)
    print(f"\n[SDXL] Done — {total} image(s) saved to {out_dir}")


# ── CLI ───────────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Batch colorize all images in inputs/",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--pipeline",
        choices=["ddcolor", "sdxl", "both"],
        default="ddcolor",
        help="Which pipeline(s) to run. Default: ddcolor",
    )
    parser.add_argument(
        "--input-dir",
        type=Path,
        default=INPUT_DIR,
        dest="input_dir",
        help=f"Source directory. Default: {INPUT_DIR}",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
        dest="output_dir",
        help=f"Output directory. Default: {OUTPUT_DIR}",
    )
    # SDXL options
    sdxl = parser.add_argument_group("SDXL options")
    sdxl.add_argument(
        "--denoise",
        type=float,
        default=None,
        help=(
            "Single denoise value instead of the 3 preset variants "
            "(0.55=faithful, 0.62=balanced, 0.68=cinematic)."
        ),
    )
    sdxl.add_argument(
        "--prompt",
        type=str,
        default=None,
        help="Positive prompt override for SDXL. Uses built-in default when omitted.",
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
        help="Random seed for SDXL reproducibility. Default: 42",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()

    images = collect_images(args.input_dir)
    if not images:
        print(f"No images found in {args.input_dir}. Add .png/.jpg files and retry.")
        return 1

    print(f"Found {len(images)} image(s) in {args.input_dir}")

    # If a single denoise value was given, collapse to one SDXL variant
    sdxl_variants = None
    if args.denoise is not None:
        sdxl_variants = [{"denoise": args.denoise, "label": f"d{args.denoise:.2f}"}]

    if args.pipeline in ("ddcolor", "both"):
        run_ddcolor(images, args.output_dir)

    if args.pipeline in ("sdxl", "both"):
        run_sdxl(
            images,
            args.output_dir,
            variants=sdxl_variants,
            prompt=args.prompt,
            controlnet_scale=args.controlnet_scale,
            seed=args.seed,
        )

    return 0


if __name__ == "__main__":
    sys.exit(main())
