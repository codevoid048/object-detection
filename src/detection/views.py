from __future__ import annotations

import logging
import mimetypes
import uuid
from pathlib import Path
from typing import Any

from django.conf import settings
from django.contrib import messages
from django.http import HttpRequest, HttpResponse
from django.shortcuts import redirect, render
from django.urls import reverse

from .forms import FileUploadForm
from .services.onnx_predictor import get_predictor
from .utils.file_cleanup import cleanup_old_files
from .utils.image_processor import process_image
from .utils.video_processor import process_video

logger = logging.getLogger(__name__)

RESULTS_CACHE: dict[str, dict[str, Any]] = {}


def index(request: HttpRequest) -> HttpResponse:
	return render(request, "detection/index.html")


def upload(request: HttpRequest) -> HttpResponse:
	form = FileUploadForm()
	return render(request, "detection/upload.html", {"form": form})


def _save_uploaded_file(uploaded_file, destination_dir: Path) -> Path:
	destination_dir.mkdir(parents=True, exist_ok=True)
	suffix = Path(uploaded_file.name).suffix.lower()
	output_path = destination_dir / f"{uuid.uuid4().hex}_original{suffix}"
	with output_path.open("wb+") as dst:
		for chunk in uploaded_file.chunks():
			dst.write(chunk)
	return output_path


def detect(request: HttpRequest) -> HttpResponse:
	if request.method != "POST":
		return redirect("detection:upload")

	form = FileUploadForm(request.POST, request.FILES)
	if not form.is_valid():
		for _, errs in form.errors.items():
			for err in errs:
				messages.error(request, err)
		return redirect("detection:upload")

	cleanup_old_files([settings.MEDIA_ROOT / "temp", settings.MEDIA_ROOT / "processed"], max_age_seconds=3600)

	uploaded_file = form.cleaned_data["file"]
	file_type = form.cleaned_data["file_type"]

	try:
		predictor = get_predictor()
	except Exception as exc:
		logger.exception("Model failed to initialize: %s", exc)
		messages.error(request, "Model unavailable, contact admin.")
		return redirect("detection:upload")

	try:
		temp_input_path = _save_uploaded_file(uploaded_file, settings.MEDIA_ROOT / "temp")
		file_size_mb = round(temp_input_path.stat().st_size / (1024 * 1024), 2)

		if file_type == "image":
			processed_path, metadata = process_image(temp_input_path, predictor, settings.MEDIA_ROOT / "processed")
		else:
			processed_path, metadata = process_video(temp_input_path, predictor, settings.MEDIA_ROOT / "processed")

		result_id = str(uuid.uuid4())
		RESULTS_CACHE[result_id] = {
			"result_id": result_id,
			"file_type": file_type,
			"original_url": settings.MEDIA_URL + str(temp_input_path.relative_to(settings.MEDIA_ROOT)).replace("\\", "/"),
			"processed_url": settings.MEDIA_URL + str(processed_path.relative_to(settings.MEDIA_ROOT)).replace("\\", "/"),
			"download_name": processed_path.name,
			"metadata": {
				**metadata,
				"file_size_mb": file_size_mb,
			},
		}

		return redirect(reverse("detection:results", kwargs={"result_id": result_id}))
	except Exception as exc:
		logger.exception("Processing failed: %s", exc)
		messages.error(request, "Processing failed, try again.")
		return redirect("detection:upload")


def results(request: HttpRequest, result_id: uuid.UUID) -> HttpResponse:
	payload = RESULTS_CACHE.get(str(result_id))
	if payload is None:
		messages.error(request, "Result not found or expired.")
		return redirect("detection:upload")

	content_type, _ = mimetypes.guess_type(payload["processed_url"])
	return render(
		request,
		"detection/results.html",
		{
			**payload,
			"content_type": content_type or "application/octet-stream",
			"share_url": request.build_absolute_uri(),
		},
	)
