from __future__ import annotations

from pathlib import Path
from typing import Iterable, Optional, Sequence, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFont


Box = Tuple[int, int, int, int]


def save_visualizations(
    image: Image.Image,
    output_dir: Path,
    prefix: str,
    all_tiles: Sequence[Box],
    selected_tiles: Sequence[Box],
    gt_boxes: np.ndarray,
    gt_classes: np.ndarray,
    pred_boxes: np.ndarray,
    pred_scores: np.ndarray,
    pred_classes: np.ndarray,
    lr_pred_boxes: Optional[np.ndarray] = None,
    lr_pred_scores: Optional[np.ndarray] = None,
    lr_pred_classes: Optional[np.ndarray] = None,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    grid = image.copy()
    draw_tiles(grid, all_tiles, color=(255, 215, 0), width=1)
    grid.save(output_dir / f"{prefix}_grid.jpg", quality=95)

    selected = image.copy()
    draw_tiles(selected, selected_tiles, color=(0, 200, 255), width=4)
    selected.save(output_dir / f"{prefix}_selected.jpg", quality=95)

    gt = image.copy()
    gt_labels = [f"gt:{int(c)}" for c in np.asarray(gt_classes).reshape(-1)]
    draw_boxes(gt, gt_boxes, labels=gt_labels, color=(0, 255, 0), width=3)
    gt.save(output_dir / f"{prefix}_gt.jpg", quality=95)

    pred = image.copy()
    pred_labels = [
        f"{int(c)} {float(s):.2f}"
        for c, s in zip(np.asarray(pred_classes).reshape(-1), np.asarray(pred_scores).reshape(-1))
    ]
    draw_boxes(pred, pred_boxes, labels=pred_labels, color=(255, 40, 40), width=3)
    pred.save(output_dir / f"{prefix}_pred.jpg", quality=95)

    if lr_pred_boxes is not None:
        lr_pred = image.copy()
        scores = (
            np.asarray(lr_pred_scores).reshape(-1)
            if lr_pred_scores is not None
            else np.ones((len(lr_pred_boxes),), dtype=np.float32)
        )
        classes = (
            np.asarray(lr_pred_classes).reshape(-1)
            if lr_pred_classes is not None
            else np.zeros((len(lr_pred_boxes),), dtype=np.int64)
        )
        labels = [f"{int(c)} {float(s):.2f}" for c, s in zip(classes, scores)]
        draw_boxes(lr_pred, lr_pred_boxes, labels=labels, color=(180, 80, 255), width=3)
        lr_pred.save(output_dir / f"{prefix}_lr_pred.jpg", quality=95)


def save_grad_cam_visualizations(
    low_image: Image.Image,
    original_image: Image.Image,
    selected_tiles: Sequence[Box],
    heatmap_low: np.ndarray,
    output_dir: Path,
    prefix: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    heatmap = _normalize_heatmap(heatmap_low)
    overlay = _heatmap_overlay(low_image.convert("RGB"), heatmap)
    overlay.save(output_dir / f"{prefix}_lowres_grad_cam_overlay.jpg", quality=95)

    selected = original_image.copy()
    draw_tiles(selected, selected_tiles, color=(0, 200, 255), width=4)
    selected.save(output_dir / f"{prefix}_selected_tiles.jpg", quality=95)
    np.save(output_dir / f"{prefix}_heatmap_low.npy", heatmap.astype(np.float32))


def draw_tiles(image: Image.Image, tiles: Sequence[Box], color: Tuple[int, int, int], width: int) -> None:
    draw = ImageDraw.Draw(image)
    for tile in tiles:
        x1, y1, x2, y2 = [int(round(v)) for v in tile]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)


def draw_boxes(
    image: Image.Image,
    boxes: np.ndarray,
    labels: Optional[Iterable[str]] = None,
    color: Tuple[int, int, int] = (255, 0, 0),
    width: int = 2,
) -> None:
    boxes = np.asarray(boxes, dtype=np.float32).reshape(-1, 4)
    labels_list = list(labels) if labels is not None else ["" for _ in range(len(boxes))]
    draw = ImageDraw.Draw(image)
    font = _default_font()
    for box, label in zip(boxes, labels_list):
        x1, y1, x2, y2 = [int(round(v)) for v in box]
        draw.rectangle((x1, y1, x2, y2), outline=color, width=width)
        if label:
            text_bbox = draw.textbbox((x1, y1), label, font=font)
            tx1, ty1, tx2, ty2 = text_bbox
            ty1 = max(0, ty1 - 2)
            draw.rectangle((tx1, ty1, tx2 + 2, ty2 + 2), fill=color)
            draw.text((x1 + 1, ty1), label, fill=(0, 0, 0), font=font)


def _default_font() -> ImageFont.ImageFont:
    try:
        return ImageFont.truetype("arial.ttf", 14)
    except OSError:
        return ImageFont.load_default()


def _normalize_heatmap(heatmap: np.ndarray) -> np.ndarray:
    arr = np.asarray(heatmap, dtype=np.float32)
    if arr.size == 0:
        return arr
    arr = arr - float(arr.min())
    denom = float(arr.max())
    if denom > 1e-12:
        arr = arr / denom
    return np.clip(arr, 0.0, 1.0)


def _heatmap_overlay(image: Image.Image, heatmap: np.ndarray) -> Image.Image:
    width, height = image.size
    heatmap_image = Image.fromarray((heatmap * 255.0).astype(np.uint8), mode="L")
    if heatmap_image.size != image.size:
        resampling = getattr(Image, "Resampling", Image).BILINEAR
        heatmap_image = heatmap_image.resize((width, height), resampling)
    heatmap_arr = np.asarray(heatmap_image, dtype=np.float32) / 255.0
    color = np.zeros((height, width, 3), dtype=np.float32)
    color[:, :, 0] = 255.0
    color[:, :, 1] = 192.0 * heatmap_arr
    color[:, :, 2] = 32.0 * (1.0 - heatmap_arr)
    alpha = 0.45 * heatmap_arr[:, :, None]
    base = np.asarray(image, dtype=np.float32)
    blended = base * (1.0 - alpha) + color * alpha
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), mode="RGB")
