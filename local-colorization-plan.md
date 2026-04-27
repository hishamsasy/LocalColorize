# Local AI Image Colorization — Implementation Plan
**Target:** Grok-quality diffusion-based colorization on RTX A4500 (20GB VRAM)  
**Stack:** Python · ComfyUI · SDXL · ControlNet · VS Code

---

## Progress tracker

| Phase | Status |
|---|---|
| Pipeline A — DDColor | ✅ Complete |
| Pipeline B — SDXL service | ✅ Complete |
| Web UI with pipeline toggle | ✅ Complete |
| CLI with `--pipeline` flag | ✅ Complete |
| Batch processing script | ✅ Complete |
| VS Code workspace config | ✅ Complete |
| Tests | ✅ Complete |

---

## Current package structure

```
local_colorize/
├── __init__.py
├── service.py          # DDColorService  (Pipeline A)
├── sdxl_service.py     # SDXLService     (Pipeline B)
├── web.py              # Gradio UI — pipeline toggle + SDXL settings
└── cli.py              # CLI — --pipeline ddcolor|sdxl
app.py                  # Entry point: python app.py
batch_colorize.py       # Batch runner — --pipeline ddcolor|sdxl|both
tests/
├── __init__.py
├── test_service.py     # DDColorService unit tests
├── test_web.py         # Web UI helper tests
└── test_cli.py         # CLI parser + main() tests
.vscode/
├── extensions.json
├── settings.json
└── launch.json         # 7 debug configurations
inputs/                 # Drop source images here
outputs/                # Results land here (git-ignored)
requirements.txt



The Grok output is not simple colorization — it's a **diffusion-based guided re-render**. The model uses the grayscale image as a structural reference (via ControlNet) while a photorealistic SDXL checkpoint fills in plausible colors, textures, and cinematic lighting.

Two pipelines are covered here:

| Pipeline | Quality | Setup Time | Face Fidelity |
|---|---|---|---|
| **A — DDColor** | Good | ~15 min | ✅ Identical faces |
| **B — ComfyUI + SDXL** | Grok-level | ~2–3 hrs | ⚠️ Slight drift (more cinematic) |

Start with **Pipeline A** to validate everything works, then move to **Pipeline B** for Grok-quality output.

---

## Prerequisites

### System Requirements
- Windows 10/11 or Linux
- NVIDIA RTX A4500 (20GB VRAM) ✅
- CUDA 12.1+ (check: `nvidia-smi`)
- Python 3.10.x (not 3.11+ — some packages lag)
- Git
- VS Code with Python extension

### Check CUDA version
```bash
nvidia-smi
# Look for: CUDA Version: 12.x
```

### Install Python 3.10 (if not already)
```bash
# Windows — download from python.org/downloads/release/python-3100/
# Linux
sudo apt install python3.10 python3.10-venv python3.10-dev
```

---

## Project Structure

```
colorization-project/
├── .venv/                    # Virtual environment
├── inputs/                   # Your source greyscale images
├── outputs/                  # Results land here
├── models/                   # Downloaded model weights
│   ├── ddcolor/
│   └── comfyui/              # (symlink or copy of ComfyUI models)
├── pipeline_a_ddcolor.py     # Quick colorization script
├── pipeline_b_comfyui/       # ComfyUI workflow configs
│   └── workflow_colorize.json
├── batch_colorize.py         # Batch processing helper
└── requirements.txt
```

---

## Pipeline A — DDColor (15 minutes to first result)

### Step 1 — Create virtual environment

Open VS Code terminal (`Ctrl+\``) and run:

```bash
cd colorization-project
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate
```

### Step 2 — Install dependencies

```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install modelscope
pip install opencv-python pillow numpy
```

Verify GPU is detected:
```python
# In VS Code terminal
python -c "import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
# Expected: True  |  NVIDIA RTX A4500
```

### Step 3 — Create `pipeline_a_ddcolor.py`

```python
import os
from pathlib import Path
from modelscope.pipelines import pipeline
from modelscope.utils.constant import Tasks
from PIL import Image
import numpy as np
import cv2

# ── Config ──────────────────────────────────────────────────────────────────
INPUT_DIR  = Path("inputs")
OUTPUT_DIR = Path("outputs/ddcolor")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── Load model (downloads ~800MB on first run) ───────────────────────────────
print("Loading DDColor model...")
colorizer = pipeline(
    Tasks.image_colorization,
    model="damo/cv_ddcolor_image-colorization"
)
print("Model loaded ✓")

# ── Process images ───────────────────────────────────────────────────────────
def colorize(image_path: Path) -> Path:
    print(f"Colorizing: {image_path.name}")
    
    result = colorizer(str(image_path))
    output_img = result["output_img"]  # PIL Image
    
    output_path = OUTPUT_DIR / f"{image_path.stem}_colorized.png"
    output_img.save(output_path)
    print(f"  → Saved: {output_path}")
    return output_path

# ── Run ──────────────────────────────────────────────────────────────────────
image_files = list(INPUT_DIR.glob("*.png")) + list(INPUT_DIR.glob("*.jpg"))

if not image_files:
    print("No images found in inputs/ directory.")
else:
    for img_path in image_files:
        colorize(img_path)

print("\nDone ✓")
```

### Step 4 — Run it

```bash
# Put grey.png in inputs/ folder first
python pipeline_a_ddcolor.py
```

**Expected output:** `outputs/ddcolor/grey_colorized.png` — faithful colorization, faces unchanged.

---

## Pipeline B — ComfyUI + SDXL (Grok-quality)

This is the full diffusion pipeline. It re-renders the image using the greyscale as a structural guide, producing cinematic color, depth, and texture — exactly like your `colored.jpg`.

### Step 1 — Install ComfyUI

```bash
# In your project root
git clone https://github.com/comfyanonymous/ComfyUI
cd ComfyUI
pip install -r requirements.txt
```

### Step 2 — Install ComfyUI Manager (essential)

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/ltdrdata/ComfyUI-Manager
```

This gives you an in-browser install UI for nodes and models.

### Step 3 — Download required models

Create the folder structure:
```bash
mkdir -p ComfyUI/models/checkpoints
mkdir -p ComfyUI/models/controlnet
mkdir -p ComfyUI/models/vae
mkdir -p ComfyUI/models/upscale_models
```

**Download these models** (manual downloads from HuggingFace/CivitAI):

#### 3a. SDXL Base Checkpoint
Best for historical photo colorization:
- **juggernautXL v9** — [civitai.com/models/133005](https://civitai.com/models/133005)  
  → Place in: `ComfyUI/models/checkpoints/juggernautXL_v9.safetensors`

Alternative (more photorealistic):
- **RealVisXL v5** — [civitai.com/models/139562](https://civitai.com/models/139562)

#### 3b. ControlNet for SDXL
```bash
# Download via HuggingFace CLI or browser
pip install huggingface_hub

python -c "
from huggingface_hub import hf_hub_download
# Tile ControlNet — preserves structure
hf_hub_download(
    repo_id='xinsir/controlnet-tile-sdxl-1.0',
    filename='diffusion_pytorch_model.safetensors',
    local_dir='ComfyUI/models/controlnet/'
)
"
```

#### 3c. VAE (prevents washed-out colors)
```bash
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='stabilityai/sdxl-vae',
    filename='sdxl_vae.safetensors',
    local_dir='ComfyUI/models/vae/'
)
"
```

#### 3d. Optional — Upscaler (for final quality boost)
```bash
python -c "
from huggingface_hub import hf_hub_download
hf_hub_download(
    repo_id='Kim2091/4x-UltraSharp',
    filename='4x-UltraSharp.pth',
    local_dir='ComfyUI/models/upscale_models/'
)
"
```

### Step 4 — Launch ComfyUI

```bash
cd ComfyUI
python main.py --listen 0.0.0.0 --port 8188 --highvram
```

Open browser: [http://localhost:8188](http://localhost:8188)

`--highvram` tells ComfyUI to keep models loaded — important for your A4500.

### Step 5 — The Colorization Workflow

In ComfyUI, build or import this node graph:

```
[Load Image: grey.png]
        │
        ├──────────────────────────────────┐
        │                                  │
        ▼                                  ▼
[ControlNet Preprocessor]        [VAE Encode → Latent]
   (Tile Resample)                         │
        │                                  │
        ▼                                  │
[Apply ControlNet]◄────────────────────────┘
   strength: 0.75
        │
        ▼
[KSampler]
   checkpoint: juggernautXL_v9
   sampler: dpmpp_2m
   scheduler: karras
   steps: 28
   cfg: 6.5
   denoise: 0.60          ← KEY PARAMETER (see tuning guide below)
        │
        ▼
[VAE Decode]
        │
        ▼
[Save Image: outputs/sdxl/]
```

### Step 6 — Prompts for historical photo colorization

**Positive prompt:**
```
1940s Middle East, historical photograph, fez hats, military dress uniforms,
olive drab khaki, deep crimson red fez, warm skin tones, natural daylight,
photorealistic, cinematic, Kodachrome color grading, sharp detail
```

**Negative prompt:**
```
cartoon, anime, painting, illustration, oversaturated, neon colors,
modern clothing, CGI, unrealistic skin, washed out, blurry, deformed
```

### Step 7 — Critical tuning parameters

This is where you dial in the Grok look:

| Parameter | Value | Effect |
|---|---|---|
| `denoise` | `0.55` | More faithful to original faces |
| `denoise` | `0.65` | Richer colors, slight face drift (Grok-like) |
| `denoise` | `0.75+` | Heavy reinterpretation, avoid |
| ControlNet strength | `0.70` | More creative color |
| ControlNet strength | `0.85` | Tighter structural lock |
| CFG scale | `6.0–7.5` | Prompt adherence vs. creativity |
| Steps | `25–30` | Quality ceiling around 30 for this model |

**Start here:** `denoise=0.60`, `controlnet=0.75`, `cfg=6.5`

---

## Pipeline B — Python API version (no browser UI)

If you prefer scripted control over ComfyUI's browser interface:

```python
# pipeline_b_api.py
# Requires: pip install diffusers transformers accelerate controlnet-aux

import torch
from pathlib import Path
from PIL import Image
from diffusers import (
    StableDiffusionXLControlNetPipeline,
    ControlNetModel,
    AutoencoderKL,
)
from diffusers.utils import load_image
from controlnet_aux import TileDetector

# ── Config ────────────────────────────────────────────────────────────────────
GREY_IMAGE_PATH  = Path("inputs/grey.png")
OUTPUT_PATH      = Path("outputs/sdxl/result.png")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

CHECKPOINT = "ComfyUI/models/checkpoints/juggernautXL_v9.safetensors"
CONTROLNET = "xinsir/controlnet-tile-sdxl-1.0"
VAE        = "stabilityai/sdxl-vae"

POSITIVE_PROMPT = (
    "1940s Middle East, historical photograph, fez hats, military dress uniforms, "
    "olive drab khaki, crimson red fez, warm skin tones, natural daylight, "
    "photorealistic, cinematic, Kodachrome color grading, sharp detail"
)
NEGATIVE_PROMPT = (
    "cartoon, anime, painting, oversaturated, neon, modern clothing, "
    "CGI, washed out, blurry, deformed, illustration"
)

DENOISE_STRENGTH   = 0.60   # 0.55 = faithful | 0.65 = Grok-like
CONTROLNET_SCALE   = 0.75
GUIDANCE_SCALE     = 6.5
NUM_STEPS          = 28
SEED               = 42

# ── Load models ───────────────────────────────────────────────────────────────
print("Loading ControlNet...")
controlnet = ControlNetModel.from_pretrained(
    CONTROLNET,
    torch_dtype=torch.float16,
)

print("Loading VAE...")
vae = AutoencoderKL.from_pretrained(
    VAE,
    torch_dtype=torch.float16,
)

print("Loading SDXL pipeline...")
pipe = StableDiffusionXLControlNetPipeline.from_single_file(
    CHECKPOINT,
    controlnet=controlnet,
    vae=vae,
    torch_dtype=torch.float16,
)
pipe.to("cuda")
pipe.enable_model_cpu_offload()   # Helps if VRAM is tight (not needed on A4500)
print("Pipeline ready ✓")

# ── Preprocess ────────────────────────────────────────────────────────────────
print("Preprocessing image...")
grey_image = load_image(str(GREY_IMAGE_PATH)).convert("RGB")

tile_processor = TileDetector()
control_image = tile_processor(grey_image)

# ── Inference ─────────────────────────────────────────────────────────────────
print(f"Running inference (denoise={DENOISE_STRENGTH})...")
generator = torch.Generator("cuda").manual_seed(SEED)

result = pipe(
    prompt=POSITIVE_PROMPT,
    negative_prompt=NEGATIVE_PROMPT,
    image=grey_image,               # img2img source
    control_image=control_image,    # ControlNet guide
    strength=DENOISE_STRENGTH,
    controlnet_conditioning_scale=CONTROLNET_SCALE,
    guidance_scale=GUIDANCE_SCALE,
    num_inference_steps=NUM_STEPS,
    generator=generator,
).images[0]

result.save(OUTPUT_PATH)
print(f"Saved → {OUTPUT_PATH}")
```

Install the extra dependency:
```bash
pip install diffusers transformers accelerate controlnet-aux
```

Run:
```bash
python pipeline_b_api.py
```

---

## Batch Processing Script

```python
# batch_colorize.py — runs Pipeline B on all images in inputs/
import torch
from pathlib import Path
from pipeline_b_api import pipe, tile_processor, POSITIVE_PROMPT, NEGATIVE_PROMPT
from diffusers.utils import load_image

INPUT_DIR  = Path("inputs")
OUTPUT_DIR = Path("outputs/batch")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

configs = [
    {"denoise": 0.55, "label": "faithful"},
    {"denoise": 0.62, "label": "balanced"},   # ← usually the sweet spot
    {"denoise": 0.68, "label": "cinematic"},
]

images = list(INPUT_DIR.glob("*.png")) + list(INPUT_DIR.glob("*.jpg"))

for img_path in images:
    grey = load_image(str(img_path)).convert("RGB")
    control = tile_processor(grey)
    
    for cfg in configs:
        print(f"{img_path.name} | denoise={cfg['denoise']}")
        result = pipe(
            prompt=POSITIVE_PROMPT,
            negative_prompt=NEGATIVE_PROMPT,
            image=grey,
            control_image=control,
            strength=cfg["denoise"],
            controlnet_conditioning_scale=0.75,
            guidance_scale=6.5,
            num_inference_steps=28,
            generator=torch.Generator("cuda").manual_seed(42),
        ).images[0]
        
        out = OUTPUT_DIR / f"{img_path.stem}_{cfg['label']}.png"
        result.save(out)
        print(f"  → {out}")
```

---

## VS Code Workspace Setup

### Recommended extensions
```json
// .vscode/extensions.json
{
  "recommendations": [
    "ms-python.python",
    "ms-python.vscode-pylance",
    "ms-toolsai.jupyter",
    "njpwerner.autodocstring"
  ]
}
```

### Launch config for debugging
```json
// .vscode/launch.json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Run DDColor Pipeline",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/pipeline_a_ddcolor.py",
      "console": "integratedTerminal",
      "env": { "CUDA_VISIBLE_DEVICES": "0" }
    },
    {
      "name": "Run SDXL Pipeline",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/pipeline_b_api.py",
      "console": "integratedTerminal"
    }
  ]
}
```

### Workspace settings
```json
// .vscode/settings.json
{
  "python.defaultInterpreterPath": "${workspaceFolder}/.venv/Scripts/python.exe",
  "python.terminal.activateEnvironment": true,
  "editor.formatOnSave": true
}
```

---

## Execution Checklist

```
[ ] Python 3.10 installed
[ ] Virtual environment created and activated
[ ] CUDA detected (torch.cuda.is_available() == True)
[ ] grey.png placed in inputs/ folder

Pipeline A (DDColor):
[ ] pip install modelscope torch torchvision
[ ] python pipeline_a_ddcolor.py
[ ] Inspect outputs/ddcolor/grey_colorized.png

Pipeline B (SDXL):
[ ] ComfyUI cloned
[ ] pip install diffusers transformers accelerate controlnet-aux
[ ] juggernautXL checkpoint downloaded
[ ] xinsir ControlNet downloaded
[ ] sdxl_vae downloaded
[ ] python pipeline_b_api.py  (denoise=0.60 first run)
[ ] Compare results, tune denoise between 0.55–0.68
[ ] Run batch_colorize.py to generate all three variants
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `CUDA out of memory` | Add `pipe.enable_model_cpu_offload()` — not needed on A4500 but available |
| Colors too muted | Increase `denoise` to 0.65, lower ControlNet scale to 0.65 |
| Faces look different | Lower `denoise` to 0.50–0.55 |
| Clothes wrong color | Add color specifics to positive prompt: `"dark navy suit, white dress shirt"` |
| Slow inference | Normal — 28 steps on SDXL takes ~25–40s on A4500 |
| Model download fails | Use `huggingface-cli download` with `--resume-download` flag |

---

## Expected Results

| Pipeline | Time per image | VRAM used | Quality |
|---|---|---|---|
| DDColor | ~5s | ~4GB | Good — faithful faces |
| SDXL + ControlNet | ~35s | ~12–14GB | Grok-level — cinematic |
| SDXL + ControlNet + Upscale | ~60s | ~16GB | Best quality |

Your A4500's 20GB gives you comfortable headroom for the full SDXL pipeline with no compromises.

---

## Phase 3 — Batch processing

### `batch_colorize.py`

Run both pipelines across every image in `inputs/` and produce comparison variants.

```python
# batch_colorize.py
from __future__ import annotations

from pathlib import Path
from PIL import Image

INPUT_DIR = Path("inputs")
OUTPUT_DIR = Path("outputs/batch")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# ── DDColor pass ─────────────────────────────────────────────────────────────
from local_colorize.service import DDColorService

ddcolor = DDColorService()

for img_path in sorted(INPUT_DIR.glob("*.png")) + sorted(INPUT_DIR.glob("*.jpg")):
    out = OUTPUT_DIR / f"{img_path.stem}_ddcolor.png"
    ddcolor.colorize_file(img_path, out)
    print(f"DDColor → {out}")

# ── SDXL pass (three denoise variants) ───────────────────────────────────────
from local_colorize.sdxl_service import SDXLService

sdxl = SDXLService()
variants = [
    {"denoise": 0.55, "label": "faithful"},
    {"denoise": 0.62, "label": "balanced"},
    {"denoise": 0.68, "label": "cinematic"},
]

for img_path in sorted(INPUT_DIR.glob("*.png")) + sorted(INPUT_DIR.glob("*.jpg")):
    image = Image.open(img_path).convert("RGB")
    for v in variants:
        out = OUTPUT_DIR / f"{img_path.stem}_sdxl_{v['label']}.png"
        result = sdxl.colorize(image, denoise=v["denoise"])
        result.save(out)
        print(f"SDXL [{v['label']}] → {out}")
```

Run:
```bash
python batch_colorize.py
```

---

## Phase 4 — VS Code workspace configuration

### `.vscode/extensions.json`
```json
{
  "recommendations": [
    "ms-python.python",
    "ms-python.vscode-pylance",
    "ms-toolsai.jupyter"
  ]
}
```

### `.vscode/settings.json`
```json
{
  "python.defaultInterpreterPath": "${workspaceFolder}/.venv/Scripts/python.exe",
  "python.terminal.activateEnvironment": true,
  "editor.formatOnSave": true
}
```

### `.vscode/launch.json`
```json
{
  "version": "0.2.0",
  "configurations": [
    {
      "name": "Web UI",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/app.py",
      "console": "integratedTerminal"
    },
    {
      "name": "CLI — DDColor",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/local_colorize/cli.py",
      "args": ["inputs/grey.png", "--pipeline", "ddcolor"],
      "console": "integratedTerminal"
    },
    {
      "name": "CLI — SDXL",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/local_colorize/cli.py",
      "args": ["inputs/grey.png", "--pipeline", "sdxl", "--denoise", "0.62"],
      "console": "integratedTerminal"
    },
    {
      "name": "Batch",
      "type": "debugpy",
      "request": "launch",
      "program": "${workspaceFolder}/batch_colorize.py",
      "console": "integratedTerminal"
    }
  ]
}
```

---

## Phase 5 — Tests

### Install pytest
```bash
pip install pytest
```

### `tests/test_service.py`
```python
from pathlib import Path
import numpy as np
from PIL import Image
import pytest

from local_colorize.service import DDColorService


@pytest.fixture()
def grey_image() -> Image.Image:
    # 64×64 grey square — no real GPU needed for unit test
    return Image.fromarray(np.full((64, 64, 3), 128, dtype=np.uint8))


def test_colorize_returns_rgb(grey_image):
    svc = DDColorService()
    result = svc.colorize(grey_image)
    assert result.mode == "RGB"
    assert result.size == grey_image.size


def test_colorize_file_creates_output(tmp_path, grey_image):
    src = tmp_path / "test.png"
    grey_image.save(src)
    dst = tmp_path / "out.png"

    svc = DDColorService()
    saved = svc.colorize_file(src, dst)

    assert saved == dst
    assert dst.exists()
```

Run tests:
```bash
pytest tests/ -v
```

---

## Updated execution checklist

```
[ ] Python 3.10 installed and venv activated
[ ] CUDA detected  (python -c "import torch; print(torch.cuda.is_available())")
[ ] grey.png placed in inputs/ folder

Pipeline A (DDColor):
[ ] pip install -r requirements.txt
[ ] python -m local_colorize.cli inputs/grey.png
[ ] Inspect outputs/grey_colorized_ddcolor.png

Pipeline B (SDXL):
[ ] pip install diffusers>=0.25.0 transformers accelerate controlnet-aux
[ ] Download juggernautXL_v9.safetensors → ComfyUI/models/checkpoints/
[ ] python -m local_colorize.cli inputs/grey.png --pipeline sdxl --denoise 0.60
[ ] Compare results; tune --denoise between 0.55–0.68

Web UI:
[ ] python app.py
[ ] Open http://localhost:7860
[ ] Select DDColor or SDXL, upload image, click Colorize

Batch:
[ ] python batch_colorize.py
[ ] Review outputs/batch/ — 4 variants per image (1 DDColor + 3 SDXL)
```

