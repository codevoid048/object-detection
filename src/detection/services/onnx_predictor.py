from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from django.conf import settings

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:
    boxes: list[list[int]]
    scores: list[float]
    class_ids: list[int]


@dataclass
class PreprocessMeta:
    ratio: float
    pad_w: float
    pad_h: float
    orig_w: int
    orig_h: int


class YOLOv11ONNXPredictor:
    """CPU-only ONNX runtime predictor for YOLO-like object detection models."""

    def __init__(
        self,
        onnx_model_path: Path,
        img_size: int = settings.MODEL_INPUT_SIZE,
        class_names: list[str] | None = None,
        conf_threshold: float = settings.CONF_THRESHOLD,
        nms_threshold: float = settings.NMS_THRESHOLD,
    ) -> None:
        model_path = Path(onnx_model_path)
        if not model_path.exists():
            raise FileNotFoundError(f"ONNX model not found at {model_path}")

        self.session = ort.InferenceSession(
            str(model_path),
            providers=["CPUExecutionProvider"],
        )

        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.img_size = img_size
        self.class_names = class_names or settings.DETECTION_CLASS_NAMES
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

    def preprocess(self, image_bgr: np.ndarray) -> tuple[np.ndarray, PreprocessMeta]:
        orig_h, orig_w = image_bgr.shape[:2]

        ratio = min(self.img_size / orig_w, self.img_size / orig_h)
        new_w = int(round(orig_w * ratio))
        new_h = int(round(orig_h * ratio))

        resized = cv2.resize(image_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

        canvas = np.full((self.img_size, self.img_size, 3), 114, dtype=np.uint8)
        pad_w = (self.img_size - new_w) / 2
        pad_h = (self.img_size - new_h) / 2
        left = int(np.floor(pad_w))
        top = int(np.floor(pad_h))
        canvas[top : top + new_h, left : left + new_w] = resized

        img = canvas
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = img.astype(np.float32) / 255.0
        img = np.transpose(img, (2, 0, 1))
        img = np.expand_dims(img, axis=0)
        return img, PreprocessMeta(
            ratio=ratio,
            pad_w=pad_w,
            pad_h=pad_h,
            orig_w=orig_w,
            orig_h=orig_h,
        )

    def _xywh_to_xyxy_scaled(self, boxes_xywh: np.ndarray, meta: PreprocessMeta) -> np.ndarray:

        # YOLO exports can emit either normalized coordinates or 640-space pixel coordinates.
        # Detect normalized outputs heuristically and move them to model-space first.
        is_normalized = float(np.max(boxes_xywh)) <= 2.0
        if is_normalized:
            boxes_xywh = boxes_xywh * self.img_size

        x_center = boxes_xywh[:, 0]
        y_center = boxes_xywh[:, 1]
        width = boxes_xywh[:, 2]
        height = boxes_xywh[:, 3]

        # Convert from letterboxed model space back to original image space.
        x1 = (x_center - width / 2 - meta.pad_w) / meta.ratio
        y1 = (y_center - height / 2 - meta.pad_h) / meta.ratio
        x2 = (x_center + width / 2 - meta.pad_w) / meta.ratio
        y2 = (y_center + height / 2 - meta.pad_h) / meta.ratio

        boxes = np.stack([x1, y1, x2, y2], axis=1)
        boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, meta.orig_w - 1)
        boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, meta.orig_h - 1)
        return boxes

    def _parse_predictions(self, raw_output: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.array(raw_output)
        if arr.ndim == 3 and arr.shape[0] == 1:
            arr = arr[0]

        if arr.ndim != 2:
            raise ValueError(f"Unsupported output tensor shape: {np.array(raw_output).shape}")

        num_classes = len(self.class_names)
        expected_with_objectness = 5 + num_classes
        expected_without_objectness = 4 + num_classes

        # Common Ultralytics ONNX head formats:
        # - (N, 4 + classes) or (N, 5 + classes)
        # - (4 + classes, N) or (5 + classes, N)
        if arr.shape[1] in {expected_with_objectness, expected_without_objectness}:
            pred = arr
        elif arr.shape[0] in {expected_with_objectness, expected_without_objectness}:
            pred = arr.T
        else:
            # Fall back to the orientation with the smaller leading dimension.
            pred = arr.T if arr.shape[0] < arr.shape[1] else arr

        if pred.shape[1] == expected_without_objectness:
            boxes = pred[:, :4]
            class_probs = pred[:, 4 : 4 + num_classes]
            class_ids = np.argmax(class_probs, axis=1)
            scores = class_probs[np.arange(len(class_ids)), class_ids]
        elif pred.shape[1] >= expected_with_objectness:
            boxes = pred[:, :4]
            objectness = pred[:, 4]
            class_probs = pred[:, 5 : 5 + num_classes]
            class_ids = np.argmax(class_probs, axis=1)
            class_scores = class_probs[np.arange(len(class_ids)), class_ids]
            scores = objectness * class_scores
        else:
            raise ValueError(f"Could not parse output tensor shape: {np.array(raw_output).shape}")

        return boxes, scores, class_ids

    def postprocess(self, output: np.ndarray, meta: PreprocessMeta) -> PredictionResult:
        boxes_xywh, scores, class_ids = self._parse_predictions(output)

        keep_mask = scores >= self.conf_threshold
        boxes_xywh = boxes_xywh[keep_mask]
        scores = scores[keep_mask]
        class_ids = class_ids[keep_mask]

        if len(scores) == 0:
            return PredictionResult(boxes=[], scores=[], class_ids=[])

        boxes_xyxy = self._xywh_to_xyxy_scaled(boxes_xywh, meta)

        nms_boxes = []
        for box in boxes_xyxy:
            x1, y1, x2, y2 = box
            nms_boxes.append([int(x1), int(y1), int(max(1, x2 - x1)), int(max(1, y2 - y1))])

        indices = cv2.dnn.NMSBoxes(
            bboxes=nms_boxes,
            scores=scores.tolist(),
            score_threshold=self.conf_threshold,
            nms_threshold=self.nms_threshold,
        )

        if len(indices) == 0:
            return PredictionResult(boxes=[], scores=[], class_ids=[])

        flat_indices = np.array(indices).reshape(-1)

        final_boxes: list[list[int]] = []
        final_scores: list[float] = []
        final_class_ids: list[int] = []

        for idx in flat_indices:
            x1, y1, w, h = nms_boxes[int(idx)]
            final_boxes.append([x1, y1, x1 + w, y1 + h])
            final_scores.append(float(scores[int(idx)]))
            final_class_ids.append(int(class_ids[int(idx)]))

        return PredictionResult(
            boxes=final_boxes,
            scores=final_scores,
            class_ids=final_class_ids,
        )

    def predict(self, image_bgr: np.ndarray) -> PredictionResult:
        input_tensor, meta = self.preprocess(image_bgr)
        onnx_output = self.session.run([self.output_name], {self.input_name: input_tensor})
        return self.postprocess(onnx_output[0], meta)


_PREDICTOR_INSTANCE: YOLOv11ONNXPredictor | None = None


def get_predictor() -> YOLOv11ONNXPredictor:
    """Create and cache a singleton predictor for the running process."""
    global _PREDICTOR_INSTANCE

    if _PREDICTOR_INSTANCE is not None:
        return _PREDICTOR_INSTANCE

    model_path = (settings.PROJECT_ROOT / settings.MODEL_PATH).resolve()
    logger.info("Loading ONNX model from %s", model_path)
    _PREDICTOR_INSTANCE = YOLOv11ONNXPredictor(
        onnx_model_path=model_path,
        class_names=settings.DETECTION_CLASS_NAMES,
        conf_threshold=settings.CONF_THRESHOLD,
        nms_threshold=settings.NMS_THRESHOLD,
    )
    return _PREDICTOR_INSTANCE
