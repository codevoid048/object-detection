# Real-Time Object Detection in Adverse Weather Conditions

Production-ready Django application for object detection on uploaded images and videos using a local ONNX model and CPU-only inference.

## Features

- Landing page with project overview
- Upload page with drag-and-drop support
- Image and video object detection
- Side-by-side original vs processed results
- Metadata display: detections, timing, dimensions, file size
- Download processed output and copy shareable results link
- Temporary file cleanup for files older than one hour
- Render deployment support with Whitenoise + Gunicorn

## Tech Stack

- Django 5
- Bootstrap 5
- ONNX Runtime (CPUExecutionProvider only)
- OpenCV + Pillow
- UV for dependency management

## Project Layout

- `src/`: Django project root
- `src/detection/`: app containing views/forms/services/utils/templates
- `models/model.onnx`: local inference model
- `media/`: temp and processed files
- `static/`: CSS and JS assets

## Quick Start

1. Create and activate environment:

```bash
uv venv .venv
source .venv/bin/activate
```

2. Install dependencies:

```bash
uv sync
```

3. Create env file:

```bash
cp .env.example .env
```

4. Run migrations and start server:

```bash
python src/manage.py migrate
python src/manage.py runserver
```

5. Open app:

```text
http://127.0.0.1:8000/
```

## ONNX Inference Configuration

- Model path is configured with `MODEL_PATH=models/model.onnx`.
- Input size is `640x640`.
- Class names are configured in Django settings:
	- Bus
	- Car
	- Motorcycle
	- Pickup
	- Truck
- Runtime is CPU-only (`CPUExecutionProvider`).

## Routes

- `/` -> landing page
- `/upload/` -> upload form
- `/detect/` -> process upload (POST)
- `/results/<uuid>/` -> results view

## Render Deployment

- `Procfile`:
	- `web: gunicorn config.wsgi --chdir src --log-file -`
- `runtime.txt` pins Python version.
- Ensure `models/model.onnx` is included in deployment artifact.

## Notes

- No authentication and no custom database models are required.
- Results are stored in-memory per process for simplicity.
- For multi-instance deployment, replace in-memory cache with a shared cache backend.
