from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

import cv2

from detection.services.onnx_predictor import YOLOv11ONNXPredictor


def process_video(video_path: Path, predictor: YOLOv11ONNXPredictor, output_dir: Path) -> tuple[Path, dict[str, Any]]:
    start = time.perf_counter()

    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise ValueError("Could not open uploaded video.")

    fps = capture.get(cv2.CAP_PROP_FPS) or 24.0
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))

    output_path = output_dir / f"processed_{uuid.uuid4().hex}.mp4"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )

    class_hits: dict[str, int] = {}
    max_detections_in_frame = 0
    total_frames = 0

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            total_frames += 1
            prediction = predictor.predict(frame)
            max_detections_in_frame = max(max_detections_in_frame, len(prediction.boxes))

            for box, score, class_id in zip(prediction.boxes, prediction.scores, prediction.class_ids):
                x1, y1, x2, y2 = box
                class_name = predictor.class_names[class_id]
                class_hits[class_name] = class_hits.get(class_name, 0) + 1

                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                label = f"{class_name} {score:.2f}"
                cv2.rectangle(frame, (x1, max(0, y1 - 22)), (x1 + 160, y1), (0, 0, 0), -1)
                cv2.putText(
                    frame,
                    label,
                    (x1 + 4, max(10, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )

            writer.write(frame)
    finally:
        capture.release()
        writer.release()

    elapsed = time.perf_counter() - start

    detections = [
        {
            "label": label,
            "score": 1.0,
            "box": None,
            "hits": hits,
        }
        for label, hits in sorted(class_hits.items(), key=lambda item: item[1], reverse=True)
    ]

    metadata: dict[str, Any] = {
        "type": "video",
        "detections_count": max_detections_in_frame,
        "detections": detections,
        "processing_time": round(elapsed, 3),
        "dimensions": f"{width}x{height}",
        "fps": round(fps, 2),
        "total_frames": total_frames,
    }

    return output_path, metadata
