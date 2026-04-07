from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import cv2
from PIL import Image, ImageDraw, ImageFont

from detection.services.onnx_predictor import YOLOv11ONNXPredictor


def _draw_detections(
    image_path: Path,
    output_path: Path,
    boxes: list[list[int]],
    scores: list[float],
    class_ids: list[int],
    class_names: list[str],
) -> None:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image, "RGBA")
    font = ImageFont.load_default()

    for box, score, class_id in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = box
        label = f"{class_names[class_id]} {score:.2f}"

        draw.rectangle([(x1, y1), (x2, y2)], outline="#FF0000", width=3)

        text_bbox = draw.textbbox((x1, y1), label, font=font)
        text_w = text_bbox[2] - text_bbox[0]
        text_h = text_bbox[3] - text_bbox[1]

        label_x1 = x1
        label_y1 = max(0, y1 - text_h - 6)
        label_x2 = x1 + text_w + 8
        label_y2 = label_y1 + text_h + 6

        draw.rectangle([(label_x1, label_y1), (label_x2, label_y2)], fill=(0, 0, 0, 160))
        draw.text((label_x1 + 4, label_y1 + 3), label, fill="white", font=font)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    image.save(output_path)


def process_image(image_path: Path, predictor: YOLOv11ONNXPredictor, output_dir: Path) -> tuple[Path, dict[str, Any]]:
    start = time.perf_counter()

    image_bgr = cv2.imread(str(image_path))
    if image_bgr is None:
        raise ValueError("Could not decode image file.")

    prediction = predictor.predict(image_bgr)

    output_path = output_dir / f"processed_{uuid.uuid4().hex}.jpg"
    _draw_detections(
        image_path=image_path,
        output_path=output_path,
        boxes=prediction.boxes,
        scores=prediction.scores,
        class_ids=prediction.class_ids,
        class_names=predictor.class_names,
    )

    elapsed = time.perf_counter() - start
    h, w = image_bgr.shape[:2]

    detections = [
        {
            "label": predictor.class_names[class_id],
            "score": round(score, 4),
            "box": box,
        }
        for box, score, class_id in zip(prediction.boxes, prediction.scores, prediction.class_ids)
    ]

    metadata: dict[str, Any] = {
        "type": "image",
        "detections_count": len(detections),
        "detections": detections,
        "processing_time": round(elapsed, 3),
        "dimensions": f"{w}x{h}",
    }

    return output_path, metadata
