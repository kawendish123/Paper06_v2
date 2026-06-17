from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np


Box = Tuple[int, int, int, int]


def generate_tiles(
    image_width: int,
    image_height: int,
    tile_size: int = 512,
    overlap: float = 0.0,
) -> List[Box]:
    """Generate an edge-covering tile grid with optional overlap."""

    if tile_size <= 0:
        raise ValueError("tile_size must be positive")
    if overlap < 0.0 or overlap >= 1.0:
        raise ValueError("overlap must be in [0, 1)")
    if image_width <= 0 or image_height <= 0:
        return []

    step = max(1, int(round(tile_size * (1.0 - overlap))))
    xs = _axis_starts(image_width, tile_size, step)
    ys = _axis_starts(image_height, tile_size, step)
    tiles: List[Box] = []
    for y in ys:
        for x in xs:
            tiles.append((x, y, min(x + tile_size, image_width), min(y + tile_size, image_height)))
    return tiles


def _axis_starts(length: int, tile_size: int, step: int) -> List[int]:
    if length <= tile_size:
        return [0]
    starts = list(range(0, length - tile_size + 1, step))
    last = length - tile_size
    if starts[-1] != last:
        starts.append(last)
    return starts


def tile_areas(tiles: Sequence[Box]) -> np.ndarray:
    if not tiles:
        return np.zeros((0,), dtype=np.float32)
    arr = np.asarray(tiles, dtype=np.float32)
    return np.maximum(0.0, arr[:, 2] - arr[:, 0]) * np.maximum(0.0, arr[:, 3] - arr[:, 1])


def box_intersection_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    boxes_a = _ensure_boxes(boxes_a)
    boxes_b = _ensure_boxes(boxes_b)
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)

    lt = np.maximum(boxes_a[:, None, :2], boxes_b[None, :, :2])
    rb = np.minimum(boxes_a[:, None, 2:], boxes_b[None, :, 2:])
    wh = np.maximum(0.0, rb - lt)
    return wh[:, :, 0] * wh[:, :, 1]


def box_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    inter = box_intersection_matrix(boxes_a, boxes_b)
    if inter.size == 0:
        return inter
    area_a = box_area(boxes_a)[:, None]
    area_b = box_area(boxes_b)[None, :]
    union = np.maximum(area_a + area_b - inter, 1e-9)
    return inter / union


def box_area(boxes: np.ndarray) -> np.ndarray:
    boxes = _ensure_boxes(boxes)
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.float32)
    return np.maximum(0.0, boxes[:, 2] - boxes[:, 0]) * np.maximum(0.0, boxes[:, 3] - boxes[:, 1])


def score_tiles_random(tiles: Sequence[Box], rng: np.random.Generator) -> np.ndarray:
    return rng.random(len(tiles), dtype=np.float32)


def score_tiles_oracle(
    tiles: Sequence[Box],
    gt_boxes: np.ndarray,
    cover_mode: str = "center",
) -> np.ndarray:
    tiles_arr = np.asarray(tiles, dtype=np.float32)
    gt_boxes = _ensure_boxes(gt_boxes)
    if len(tiles_arr) == 0 or len(gt_boxes) == 0:
        return np.zeros((len(tiles_arr),), dtype=np.float32)

    if cover_mode == "center":
        centers = np.stack(
            ((gt_boxes[:, 0] + gt_boxes[:, 2]) * 0.5, (gt_boxes[:, 1] + gt_boxes[:, 3]) * 0.5),
            axis=1,
        )
        inside_x = (centers[:, None, 0] >= tiles_arr[None, :, 0]) & (
            centers[:, None, 0] <= tiles_arr[None, :, 2]
        )
        inside_y = (centers[:, None, 1] >= tiles_arr[None, :, 1]) & (
            centers[:, None, 1] <= tiles_arr[None, :, 3]
        )
        return (inside_x & inside_y).sum(axis=0).astype(np.float32)
    if cover_mode == "intersection":
        inter = box_intersection_matrix(gt_boxes, tiles_arr)
        return (inter > 0).sum(axis=0).astype(np.float32)
    raise ValueError(f"Unsupported gt cover mode: {cover_mode}")


def score_tiles_lr_detector(
    tiles: Sequence[Box],
    pred_boxes_xyxy: np.ndarray,
    pred_scores: np.ndarray,
) -> np.ndarray:
    tiles_arr = np.asarray(tiles, dtype=np.float32)
    pred_boxes_xyxy = _ensure_boxes(pred_boxes_xyxy)
    pred_scores = np.asarray(pred_scores, dtype=np.float32)
    if len(tiles_arr) == 0 or len(pred_boxes_xyxy) == 0:
        return np.zeros((len(tiles_arr),), dtype=np.float32)
    inter = box_intersection_matrix(pred_boxes_xyxy, tiles_arr)
    hits = inter > 0
    return (hits * pred_scores[:, None]).sum(axis=0).astype(np.float32)


def score_tiles_density(
    tiles: Sequence[Box],
    image_width: int,
    image_height: int,
    pred_boxes_xyxy: np.ndarray,
    pred_scores: np.ndarray,
    small_weight: bool = True,
    heatmap_long_side: int = 160,
    eps: float = 1e-6,
) -> np.ndarray:
    """Score tiles by integrating a detector-derived Gaussian density map."""

    tiles_arr = np.asarray(tiles, dtype=np.float32)
    pred_boxes_xyxy = _ensure_boxes(pred_boxes_xyxy)
    pred_scores = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
    if len(tiles_arr) == 0 or len(pred_boxes_xyxy) == 0 or image_width <= 0 or image_height <= 0:
        return np.zeros((len(tiles_arr),), dtype=np.float32)

    if len(pred_scores) != len(pred_boxes_xyxy):
        raise ValueError("pred_scores length must match pred_boxes_xyxy length")

    long_side = max(int(image_width), int(image_height))
    scale = float(max(1, int(heatmap_long_side))) / float(long_side)
    heatmap_w = max(1, int(round(float(image_width) * scale)))
    heatmap_h = max(1, int(round(float(image_height) * scale)))
    scale_x = float(heatmap_w) / float(image_width)
    scale_y = float(heatmap_h) / float(image_height)
    heatmap = np.zeros((heatmap_h, heatmap_w), dtype=np.float32)
    areas = box_area(pred_boxes_xyxy)

    for box, confidence, area in zip(pred_boxes_xyxy, pred_scores, areas):
        if confidence <= 0.0:
            continue
        cx = float((box[0] + box[2]) * 0.5 * scale_x)
        cy = float((box[1] + box[3]) * 0.5 * scale_y)
        bw = max(1.0, float((box[2] - box[0]) * scale_x))
        bh = max(1.0, float((box[3] - box[1]) * scale_y))
        sigma = max(1.0, 0.25 * math.sqrt(max(bw * bh, 1.0)))
        radius = max(1, int(math.ceil(3.0 * sigma)))
        x1 = max(0, int(math.floor(cx)) - radius)
        x2 = min(heatmap_w - 1, int(math.floor(cx)) + radius)
        y1 = max(0, int(math.floor(cy)) - radius)
        y2 = min(heatmap_h - 1, int(math.floor(cy)) + radius)
        if x2 < x1 or y2 < y1:
            continue

        weight = float(confidence)
        if small_weight:
            weight /= math.sqrt(float(area) + eps)
        yy, xx = np.mgrid[y1 : y2 + 1, x1 : x2 + 1]
        gaussian = np.exp(-0.5 * (((xx - cx) ** 2 + (yy - cy) ** 2) / (sigma * sigma)))
        heatmap[y1 : y2 + 1, x1 : x2 + 1] += (weight * gaussian).astype(np.float32)

    integral = np.pad(heatmap.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)), mode="constant")
    scores = np.zeros((len(tiles_arr),), dtype=np.float32)
    for i, tile in enumerate(tiles_arr):
        x1 = int(np.clip(math.floor(float(tile[0]) * scale_x), 0, heatmap_w))
        y1 = int(np.clip(math.floor(float(tile[1]) * scale_y), 0, heatmap_h))
        x2 = int(np.clip(math.ceil(float(tile[2]) * scale_x), 0, heatmap_w))
        y2 = int(np.clip(math.ceil(float(tile[3]) * scale_y), 0, heatmap_h))
        if x2 <= x1 or y2 <= y1:
            continue
        scores[i] = float(integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1])
    return scores


def score_tiles_uncertainty(
    tiles: Sequence[Box],
    pred_boxes_xyxy: np.ndarray,
    pred_scores: np.ndarray,
    small_weight: bool = True,
    eps: float = 1e-6,
) -> np.ndarray:
    tiles_arr = np.asarray(tiles, dtype=np.float32)
    pred_boxes_xyxy = _ensure_boxes(pred_boxes_xyxy)
    pred_scores = np.asarray(pred_scores, dtype=np.float32).reshape(-1)
    if len(tiles_arr) == 0 or len(pred_boxes_xyxy) == 0:
        return np.zeros((len(tiles_arr),), dtype=np.float32)
    if len(pred_scores) != len(pred_boxes_xyxy):
        raise ValueError("pred_scores length must match pred_boxes_xyxy length")

    weights = pred_scores * (1.0 - pred_scores)
    if small_weight:
        weights = weights / np.sqrt(box_area(pred_boxes_xyxy) + eps)
    inter = box_intersection_matrix(pred_boxes_xyxy, tiles_arr)
    hits = inter > 0
    return (hits * weights[:, None]).sum(axis=0).astype(np.float32)


def score_tiles_from_heatmap(
    tiles: Sequence[Box],
    heatmap: np.ndarray,
    image_width: int,
    image_height: int,
) -> np.ndarray:
    tiles_arr = np.asarray(tiles, dtype=np.float32)
    heatmap = np.asarray(heatmap, dtype=np.float32)
    if heatmap.ndim != 2:
        raise ValueError("heatmap must be a 2D array")
    if len(tiles_arr) == 0 or image_width <= 0 or image_height <= 0:
        return np.zeros((len(tiles_arr),), dtype=np.float32)
    heatmap_h, heatmap_w = heatmap.shape
    if heatmap_w <= 0 or heatmap_h <= 0:
        return np.zeros((len(tiles_arr),), dtype=np.float32)

    scale_x = float(heatmap_w) / float(image_width)
    scale_y = float(heatmap_h) / float(image_height)
    integral = np.pad(heatmap.cumsum(axis=0).cumsum(axis=1), ((1, 0), (1, 0)), mode="constant")
    scores = np.zeros((len(tiles_arr),), dtype=np.float32)
    for i, tile in enumerate(tiles_arr):
        x1 = int(np.clip(math.floor(float(tile[0]) * scale_x), 0, heatmap_w))
        y1 = int(np.clip(math.floor(float(tile[1]) * scale_y), 0, heatmap_h))
        x2 = int(np.clip(math.ceil(float(tile[2]) * scale_x), 0, heatmap_w))
        y2 = int(np.clip(math.ceil(float(tile[3]) * scale_y), 0, heatmap_h))
        if x2 <= x1 or y2 <= y1:
            continue
        scores[i] = float(integral[y2, x2] - integral[y1, x2] - integral[y2, x1] + integral[y1, x1])
    return scores


def select_top_k_tiles(
    tiles: Sequence[Box],
    scores: np.ndarray,
    image_area: float,
    top_k: Optional[int] = None,
    upload_ratio: Optional[float] = None,
) -> Tuple[List[int], List[Box]]:
    if not tiles:
        return [], []
    if top_k is None:
        if upload_ratio is None:
            top_k = len(tiles)
        else:
            areas = tile_areas(tiles)
            mean_tile_area = float(areas.mean()) if len(areas) else float(image_area)
            desired_area = max(0.0, float(upload_ratio)) * float(image_area)
            top_k = int(math.ceil(desired_area / max(mean_tile_area, 1e-9)))
    top_k = max(0, min(int(top_k), len(tiles)))
    if top_k == 0:
        return [], []

    scores = np.asarray(scores, dtype=np.float32)
    if len(scores) != len(tiles):
        raise ValueError("scores length must match tiles length")
    order = np.lexsort((np.arange(len(scores)), -scores))
    selected_indices = [int(i) for i in order[:top_k]]
    return selected_indices, [tiles[i] for i in selected_indices]


def offset_boxes(boxes: np.ndarray, dx: float, dy: float) -> np.ndarray:
    boxes = _ensure_boxes(boxes).copy()
    if len(boxes) == 0:
        return boxes
    boxes[:, [0, 2]] += float(dx)
    boxes[:, [1, 3]] += float(dy)
    return boxes


def scale_boxes(boxes: np.ndarray, scale_x: float, scale_y: float) -> np.ndarray:
    boxes = _ensure_boxes(boxes).copy()
    if len(boxes) == 0:
        return boxes
    boxes[:, [0, 2]] *= float(scale_x)
    boxes[:, [1, 3]] *= float(scale_y)
    return boxes


def clip_boxes(boxes: np.ndarray, width: int, height: int) -> np.ndarray:
    boxes = _ensure_boxes(boxes).copy()
    if len(boxes) == 0:
        return boxes
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(width))
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(height))
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[valid]


def filter_detections_to_image(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    width: int,
    height: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    boxes = _ensure_boxes(boxes).copy()
    scores = np.asarray(scores, dtype=np.float32)
    classes = np.asarray(classes, dtype=np.int64)
    if len(boxes) == 0:
        return boxes, scores[:0], classes[:0]
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0.0, float(width))
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0.0, float(height))
    valid = (boxes[:, 2] > boxes[:, 0]) & (boxes[:, 3] > boxes[:, 1])
    return boxes[valid], scores[valid], classes[valid]


def global_nms(
    boxes: np.ndarray,
    scores: np.ndarray,
    classes: np.ndarray,
    iou_threshold: float = 0.5,
    class_agnostic: bool = False,
) -> np.ndarray:
    boxes = _ensure_boxes(boxes)
    scores = np.asarray(scores, dtype=np.float32)
    classes = np.asarray(classes, dtype=np.int64)
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    if len(boxes) != len(scores) or len(boxes) != len(classes):
        raise ValueError("boxes, scores, and classes must have the same length")

    keep: List[int] = []
    groups = [None] if class_agnostic else sorted(set(int(c) for c in classes.tolist()))
    for cls in groups:
        if cls is None:
            idxs = np.arange(len(boxes))
        else:
            idxs = np.where(classes == cls)[0]
        keep.extend(idxs[_nms_single_class(boxes[idxs], scores[idxs], iou_threshold)].tolist())

    keep_arr = np.asarray(keep, dtype=np.int64)
    if len(keep_arr) == 0:
        return keep_arr
    return keep_arr[np.argsort(-scores[keep_arr])]


def count_gt_covered_by_tiles(
    gt_boxes: np.ndarray,
    tiles: Sequence[Box],
    cover_mode: str = "center",
) -> int:
    if len(gt_boxes) == 0 or len(tiles) == 0:
        return 0
    scores = score_tiles_oracle(tiles, gt_boxes, cover_mode=cover_mode)
    if cover_mode == "intersection":
        inter = box_intersection_matrix(_ensure_boxes(gt_boxes), np.asarray(tiles, dtype=np.float32))
        return int((inter > 0).any(axis=1).sum())

    tiles_arr = np.asarray(tiles, dtype=np.float32)
    centers = np.stack(
        ((gt_boxes[:, 0] + gt_boxes[:, 2]) * 0.5, (gt_boxes[:, 1] + gt_boxes[:, 3]) * 0.5),
        axis=1,
    )
    inside_x = (centers[:, None, 0] >= tiles_arr[None, :, 0]) & (
        centers[:, None, 0] <= tiles_arr[None, :, 2]
    )
    inside_y = (centers[:, None, 1] >= tiles_arr[None, :, 1]) & (
        centers[:, None, 1] <= tiles_arr[None, :, 3]
    )
    _ = scores  # Keeps center/intersection validation in one place.
    return int((inside_x & inside_y).any(axis=1).sum())


def resize_long_side_size(width: int, height: int, target_long_side: int) -> Tuple[int, int]:
    if target_long_side <= 0:
        raise ValueError("target_long_side must be positive")
    long_side = max(width, height)
    if long_side == target_long_side:
        return width, height
    scale = float(target_long_side) / float(long_side)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _nms_single_class(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    if len(boxes) == 0:
        return np.zeros((0,), dtype=np.int64)
    order = np.argsort(-scores)
    keep: List[int] = []
    while len(order) > 0:
        current = int(order[0])
        keep.append(current)
        if len(order) == 1:
            break
        rest = order[1:]
        ious = box_iou_matrix(boxes[current : current + 1], boxes[rest])[0]
        order = rest[ious <= iou_threshold]
    return np.asarray(keep, dtype=np.int64)


def _ensure_boxes(boxes: np.ndarray) -> np.ndarray:
    arr = np.asarray(boxes, dtype=np.float32)
    if arr.size == 0:
        return np.zeros((0, 4), dtype=np.float32)
    return arr.reshape(-1, 4)
