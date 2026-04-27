# Local Photo Colorizer

This workspace now includes a runnable local app that colorizes grayscale or faded photos with the DDColor model.

## What it includes

- A shared Python service for DDColor inference
- A Gradio web app for uploading and downloading photos
- A CLI entry point for one-off processing

## Setup

1. Create and activate a Python 3.10 virtual environment.
2. Install the GPU build of PyTorch that matches your CUDA runtime.
3. Install the app dependencies.

### Windows PowerShell

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
pip install -r requirements.txt
```

The first run downloads the DDColor model automatically.

## Run the web app

```powershell
python app.py
```

Then open the local Gradio URL shown in the terminal.

## Run the CLI

```powershell
python -m local_colorize.cli .\inputs\photo.png
```

To choose an output path:

```powershell
python -m local_colorize.cli .\inputs\photo.png --output .\outputs\photo_colorized.png
```

## Notes

- Put sample photos in `inputs/` if you want them to appear in the app's examples section.
- Generated images are saved wherever you choose in the CLI, or downloaded from the Gradio UI.
- If `torch.cuda.is_available()` is `False`, the model may still run on CPU but will be much slower.
