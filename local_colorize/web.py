from __future__ import annotations

from pathlib import Path
from typing import Tuple

import gradio as gr
from PIL import Image

from .service import colorize_image
from .sdxl_service import get_sdxl_status

PIPELINE_DDCOLOR = "DDColor  (fast · ~5 s)"
PIPELINE_SDXL = "SDXL + ControlNet  (Grok-quality · ~35 s)"


def run_colorization(
    image: Image.Image | None,
    pipeline: str,
    prompt: str,
    denoise: float,
    controlnet_scale: float,
    progress=gr.Progress(track_tqdm=True),
) -> Tuple[Image.Image, str]:
    if image is None:
        raise gr.Error("Upload a photo before running colorization.")

    if pipeline == PIPELINE_SDXL:
        from .sdxl_service import colorize_sdxl

        progress(0.0, desc="Preparing image…")
        progress(0.1, desc="Loading SDXL pipeline…")
        progress(0.2, desc="Encoding with ControlNet…")
        try:
            output = colorize_sdxl(
                image,
                positive_prompt=prompt or None,
                denoise=denoise,
                controlnet_scale=controlnet_scale,
            )
        except (FileNotFoundError, RuntimeError) as exc:
            raise gr.Error(str(exc)) from exc
        progress(1.0, desc="Done")
        return output, f"SDXL complete  (denoise={denoise}, cn={controlnet_scale}). Use Download to save."

    progress(0.0, desc="Preparing image…")
    progress(0.2, desc="Loading DDColor model…")
    progress(0.4, desc="Running colorization…")
    try:
        output = colorize_image(image)
    except RuntimeError as exc:
        raise gr.Error(str(exc)) from exc
    progress(1.0, desc="Done")
    return output, "DDColor complete. Use Download to save the result."


def _toggle_sdxl(pipeline: str):
    return gr.update(visible=(pipeline == PIPELINE_SDXL))


def create_app() -> gr.Blocks:
    sdxl_available, sdxl_status = get_sdxl_status()
    pipeline_choices = [PIPELINE_DDCOLOR]
    if sdxl_available:
        pipeline_choices.append(PIPELINE_SDXL)

    with gr.Blocks(title="Local Photo Colorizer") as demo:
        gr.Markdown(
            "# Local Photo Colorizer\n"
            "Upload a grayscale or faded photo and generate a colorized version."
        )

        if not sdxl_available:
            gr.Markdown(f"**Note:** {sdxl_status}")

        pipeline_radio = gr.Radio(
            choices=pipeline_choices,
            value=PIPELINE_DDCOLOR,
            label="Pipeline",
        )

        with gr.Accordion("SDXL Settings", open=False, visible=False) as sdxl_settings:
            prompt_box = gr.Textbox(
                label="Positive prompt (leave blank for default)",
                placeholder=(
                    "rich realistic color, vibrant but believable tones, "
                    "blue sky, green foliage, richly colored clothing, "
                    "cinematic, Kodachrome color grading"
                ),
                lines=2,
            )
            with gr.Row():
                denoise_slider = gr.Slider(
                    minimum=0.45,
                    maximum=0.85,
                    value=0.72,
                    step=0.01,
                    label="Denoise strength  (0.60 = subtle · 0.72 = vivid)",
                )
                cn_scale_slider = gr.Slider(
                    minimum=0.35,
                    maximum=1.00,
                    value=0.60,
                    step=0.05,
                    label="ControlNet scale  (lower = more color freedom)",
                )

        pipeline_radio.change(_toggle_sdxl, inputs=pipeline_radio, outputs=sdxl_settings)

        with gr.Row():
            input_image = gr.Image(label="Input Photo", type="pil")
            output_image = gr.Image(label="Colorized Photo", type="pil")

        status = gr.Textbox(label="Status", interactive=False)

        with gr.Row():
            submit = gr.Button("Colorize", variant="primary")
            clear = gr.Button("Clear")

        submit.click(
            run_colorization,
            inputs=[input_image, pipeline_radio, prompt_box, denoise_slider, cn_scale_slider],
            outputs=[output_image, status],
        )
        clear.click(
            lambda: (None, None, ""),
            outputs=[input_image, output_image, status],
        )

        gr.Examples(
            examples=_example_paths(),
            inputs=input_image,
            label="Drop sample images into inputs/ to see them here.",
        )

    return demo


def _example_paths() -> list[list[str]]:
    input_dir = Path("inputs")
    if not input_dir.exists():
        return []

    supported = ["*.png", "*.jpg", "*.jpeg", "*.webp"]
    paths: list[list[str]] = []
    for pattern in supported:
        for path in sorted(input_dir.glob(pattern)):
            paths.append([str(path)])
    return paths[:8]
