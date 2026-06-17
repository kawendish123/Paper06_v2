from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from PIL import Image


@dataclass
class DetectionResult:
    boxes_xyxy: np.ndarray
    scores: np.ndarray
    class_ids: np.ndarray


def empty_detection_result() -> DetectionResult:
    return DetectionResult(
        boxes_xyxy=np.zeros((0, 4), dtype=np.float32),
        scores=np.zeros((0,), dtype=np.float32),
        class_ids=np.zeros((0,), dtype=np.int64),
    )


class YOLODetector:
    """Small ultralytics YOLO wrapper with a runnable empty-prediction fallback."""

    def __init__(
        self,
        model_path: str,
        imgsz: int = 640,
        conf_thres: float = 0.25,
        iou_thres: float = 0.5,
        device: str = "cpu",
        name: Optional[str] = None,
        strict: bool = False,
    ) -> None:
        self.model_path = model_path
        self.imgsz = int(imgsz)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.device = device
        self.name = name or model_path
        self.strict = strict
        self.model = None
        self.disabled_reason: Optional[str] = None
        self._warned = False
        self._load()

    @property
    def available(self) -> bool:
        return self.model is not None

    def predict(self, image: Image.Image | np.ndarray) -> DetectionResult:
        if self.model is None:
            self._warn_once()
            return empty_detection_result()

        try:
            results = self.model.predict(
                source=image,
                imgsz=self.imgsz,
                conf=self.conf_thres,
                iou=self.iou_thres,
                device=self.device,
                verbose=False,
            )
            if not results:
                return empty_detection_result()
            boxes_obj = getattr(results[0], "boxes", None)
            if boxes_obj is None or len(boxes_obj) == 0:
                return empty_detection_result()
            boxes = boxes_obj.xyxy.detach().cpu().numpy().astype(np.float32)
            scores = boxes_obj.conf.detach().cpu().numpy().astype(np.float32)
            classes = boxes_obj.cls.detach().cpu().numpy().astype(np.int64)
            return DetectionResult(boxes_xyxy=boxes, scores=scores, class_ids=classes)
        except Exception as exc:  # noqa: BLE001 - keep long experiment runs alive.
            if self.strict:
                raise
            self.disabled_reason = f"{type(exc).__name__}: {exc}"
            self.model = None
            self._warn_once()
            return empty_detection_result()

    def _load(self) -> None:
        try:
            from ultralytics import YOLO  # type: ignore

            self.model = YOLO(self.model_path)
        except Exception as exc:  # noqa: BLE001 - dependency or weight download can fail.
            if self.strict:
                raise
            self.disabled_reason = f"{type(exc).__name__}: {exc}"
            self.model = None

    def _warn_once(self) -> None:
        if self._warned:
            return
        reason = self.disabled_reason or "detector is unavailable"
        print(f"[WARN] {self.name} is disabled; returning empty detections. Reason: {reason}")
        self._warned = True
