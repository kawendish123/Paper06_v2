from __future__ import annotations

from io import BytesIO
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from tile_utils import box_iou_matrix, count_gt_covered_by_tiles


def compute_detection_metrics(
    records: Sequence[Dict[str, np.ndarray]],
    iou_threshold: float = 0.5,
    class_agnostic: bool = False,
    small_area_threshold: float = 32.0 * 32.0,
) -> Dict[str, float]:
    ap, recall = _compute_ap_and_recall(
        records,
        iou_threshold=iou_threshold,
        class_agnostic=class_agnostic,
        gt_area_filter=None,
    )
    ap_small, recall_small = _compute_ap_and_recall(
        records,
        iou_threshold=iou_threshold,
        class_agnostic=class_agnostic,
        gt_area_filter=(0.0, float(small_area_threshold)),
    )
    return {
        "mAP@0.5": ap,
        "Recall@0.5": recall,
        "AP-small@0.5": ap_small,
        "SmallRecall@0.5": recall_small,
    }


def compute_tile_recall(
    gt_boxes: np.ndarray,
    selected_tiles: Sequence[Tuple[int, int, int, int]],
    cover_mode: str = "center",
) -> float:
    if len(gt_boxes) == 0:
        return 0.0
    return float(count_gt_covered_by_tiles(gt_boxes, selected_tiles, cover_mode=cover_mode)) / float(
        len(gt_boxes)
    )


def jpeg_size_bytes(image: Image.Image, quality: int = 95) -> int:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=int(quality))
    return len(buffer.getvalue())


def jpeg_size_for_crops(
    image: Image.Image,
    crops_xyxy: Sequence[Tuple[int, int, int, int]],
    quality: int = 95,
) -> int:
    total = 0
    for x1, y1, x2, y2 in crops_xyxy:
        crop = image.crop((int(x1), int(y1), int(x2), int(y2)))
        total += jpeg_size_bytes(crop, quality=quality)
    return total


def safe_mean(values: Iterable[float]) -> float:
    values = list(values)
    if not values:
        return 0.0
    return float(np.mean(np.asarray(values, dtype=np.float64)))


def _compute_ap_and_recall(
    records: Sequence[Dict[str, np.ndarray]],
    iou_threshold: float,
    class_agnostic: bool,
    gt_area_filter: Optional[Tuple[float, float]],
) -> Tuple[float, float]:
    normalized = [_normalize_record(r, class_agnostic, gt_area_filter) for r in records]
    classes = sorted(
        set(int(c) for record in normalized for c in record["gt_classes"].astype(int).tolist())
    )
    total_gt = int(sum(len(record["gt_boxes"]) for record in normalized))
    if total_gt == 0:
        return 0.0, 0.0

    aps: List[float] = []
    total_tp = 0
    for cls in classes:
        ap, tp = _compute_class_ap(normalized, cls, iou_threshold)
        aps.append(ap)
        total_tp += tp
    return float(np.mean(aps)) if aps else 0.0, float(total_tp) / float(total_gt)


def _compute_class_ap(
    records: Sequence[Dict[str, np.ndarray]],
    class_id: int,
    iou_threshold: float,
) -> Tuple[float, int]:
    gt_by_image: Dict[int, np.ndarray] = {}
    matched_by_image: Dict[int, np.ndarray] = {}
    total_gt = 0
    predictions: List[Tuple[int, float, np.ndarray]] = []

    for image_index, record in enumerate(records):
        gt_mask = record["gt_classes"] == class_id
        gt_boxes = record["gt_boxes"][gt_mask]
        gt_by_image[image_index] = gt_boxes
        matched_by_image[image_index] = np.zeros((len(gt_boxes),), dtype=bool)
        total_gt += len(gt_boxes)

        pred_mask = record["pred_classes"] == class_id
        for box, score in zip(record["pred_boxes"][pred_mask], record["pred_scores"][pred_mask]):
            predictions.append((image_index, float(score), box.astype(np.float32)))

    if total_gt == 0:
        return 0.0, 0
    if not predictions:
        return 0.0, 0

    predictions.sort(key=lambda x: x[1], reverse=True)
    tp = np.zeros((len(predictions),), dtype=np.float32)
    fp = np.zeros((len(predictions),), dtype=np.float32)

    for pred_index, (image_index, _score, pred_box) in enumerate(predictions):
        gt_boxes = gt_by_image[image_index]
        if len(gt_boxes) == 0:
            fp[pred_index] = 1.0
            continue
        ious = box_iou_matrix(pred_box.reshape(1, 4), gt_boxes)[0]
        best_gt = int(np.argmax(ious))
        if ious[best_gt] >= iou_threshold and not matched_by_image[image_index][best_gt]:
            tp[pred_index] = 1.0
            matched_by_image[image_index][best_gt] = True
        else:
            fp[pred_index] = 1.0

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recalls = tp_cum / max(float(total_gt), 1e-9)
    precisions = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    return _area_under_pr(recalls, precisions), int(tp_cum[-1])


def _area_under_pr(recalls: np.ndarray, precisions: np.ndarray) -> float:
    mrec = np.concatenate(([0.0], recalls, [1.0]))
    mpre = np.concatenate(([0.0], precisions, [0.0]))
    for i in range(len(mpre) - 2, -1, -1):
        mpre[i] = max(mpre[i], mpre[i + 1])
    changing = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[changing + 1] - mrec[changing]) * mpre[changing + 1]))


def _normalize_record(
    record: Dict[str, np.ndarray],
    class_agnostic: bool,
    gt_area_filter: Optional[Tuple[float, float]],
) -> Dict[str, np.ndarray]:
    gt_boxes = np.asarray(record["gt_boxes"], dtype=np.float32).reshape(-1, 4)
    gt_classes = np.asarray(record["gt_classes"], dtype=np.int64).reshape(-1)
    pred_boxes = np.asarray(record["pred_boxes"], dtype=np.float32).reshape(-1, 4)
    pred_scores = np.asarray(record["pred_scores"], dtype=np.float32).reshape(-1)
    pred_classes = np.asarray(record["pred_classes"], dtype=np.int64).reshape(-1)

    if gt_area_filter is not None and len(gt_boxes) > 0:
        lo, hi = gt_area_filter
        areas = np.maximum(0.0, gt_boxes[:, 2] - gt_boxes[:, 0]) * np.maximum(
            0.0, gt_boxes[:, 3] - gt_boxes[:, 1]
        )
        keep = (areas >= lo) & (areas < hi)
        gt_boxes = gt_boxes[keep]
        gt_classes = gt_classes[keep]

    if class_agnostic:
        gt_classes = np.zeros_like(gt_classes, dtype=np.int64)
        pred_classes = np.zeros_like(pred_classes, dtype=np.int64)

    return {
        "gt_boxes": gt_boxes,
        "gt_classes": gt_classes,
        "pred_boxes": pred_boxes,
        "pred_scores": pred_scores,
        "pred_classes": pred_classes,
    }
