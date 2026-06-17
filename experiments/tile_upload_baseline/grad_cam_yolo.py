from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from detector_wrapper import DetectionResult, YOLODetector, empty_detection_result
from tile_utils import Box, scale_boxes, score_tiles_density, score_tiles_from_heatmap


@dataclass
class GradCAMScoreResult:
    tile_scores: np.ndarray
    heatmap_low: Optional[np.ndarray]
    backend: str
    layer: str
    target: str
    topk: int
    failed: bool
    failure_reason: str
    elapsed_s: float
    lr_pred_result: DetectionResult


def score_tiles_grad_cam(
    low_detector: YOLODetector,
    low_image: Image.Image,
    tiles: Sequence[Box],
    original_width: int,
    original_height: int,
    cam_layer: str = "auto",
    cam_target: str = "topk_conf",
    cam_topk: int = 20,
    density_small_weight: bool = True,
) -> GradCAMScoreResult:
    start = time.perf_counter()
    if cam_target != "topk_conf":
        return _fallback_result(
            reason=f"unsupported cam target: {cam_target}",
            low_detector=low_detector,
            low_image=low_image,
            tiles=tiles,
            original_width=original_width,
            original_height=original_height,
            cam_target=cam_target,
            cam_topk=cam_topk,
            density_small_weight=density_small_weight,
            start=start,
            layer=cam_layer,
        )
    if cam_topk <= 0:
        return _fallback_result(
            reason="--cam-topk must be positive",
            low_detector=low_detector,
            low_image=low_image,
            tiles=tiles,
            original_width=original_width,
            original_height=original_height,
            cam_target=cam_target,
            cam_topk=cam_topk,
            density_small_weight=density_small_weight,
            start=start,
            layer=cam_layer,
        )

    try:
        import torch
        import torch.nn.functional as F
    except Exception as exc:  # noqa: BLE001 - keep experiments runnable.
        return _fallback_result(
            reason=f"torch unavailable: {type(exc).__name__}: {exc}",
            low_detector=low_detector,
            low_image=low_image,
            tiles=tiles,
            original_width=original_width,
            original_height=original_height,
            cam_target=cam_target,
            cam_topk=cam_topk,
            density_small_weight=density_small_weight,
            start=start,
            layer=cam_layer,
        )

    try:
        if low_detector.model is None:
            raise RuntimeError(low_detector.disabled_reason or "low detector is unavailable")
        raw_model = getattr(low_detector.model, "model", None)
        if raw_model is None:
            raise RuntimeError("ultralytics YOLO object has no raw .model")

        device = _resolve_device(torch, low_detector.device)
        raw_model.to(device)
        raw_model.eval()
        layer_index, layer_module, layer_name = _select_cam_layer(raw_model, cam_layer)
        saved = {}

        def forward_hook(_module, _inputs, output):
            tensor = _first_tensor(output)
            if tensor is None:
                return
            saved["activation"] = tensor
            if tensor.requires_grad:
                saved["gradient_handle"] = tensor.register_hook(lambda grad: saved.__setitem__("gradient", grad))

        forward_handle = layer_module.register_forward_hook(forward_hook)
        try:
            tensor, pad = _preprocess_low_image(low_image, torch, device)
            raw_model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                output = raw_model(tensor)
                pred = _prediction_tensor(output)
                confidence = _raw_detection_confidence(pred)
                flat = confidence.reshape(-1)
                topk = min(int(cam_topk), int(flat.numel()))
                if topk <= 0:
                    raise RuntimeError("raw prediction confidence tensor is empty")
                target = flat.topk(topk).values.sum()
                if not target.requires_grad:
                    raise RuntimeError("Grad-CAM target is not differentiable")
                target.backward()

            activation = saved.get("activation")
            gradient = saved.get("gradient")
            if activation is None or gradient is None:
                raise RuntimeError("CAM activation or gradient was not captured")
            heatmap_low = _build_heatmap_low(activation, gradient, low_image.size, pad, F)
            scores = score_tiles_from_heatmap(
                tiles,
                heatmap_low,
                image_width=original_width,
                image_height=original_height,
            )
            return GradCAMScoreResult(
                tile_scores=scores,
                heatmap_low=heatmap_low,
                backend="grad_cam",
                layer=f"{layer_index}:{layer_name}",
                target=cam_target,
                topk=int(cam_topk),
                failed=False,
                failure_reason="",
                elapsed_s=time.perf_counter() - start,
                lr_pred_result=empty_detection_result(),
            )
        finally:
            forward_handle.remove()
            gradient_handle = saved.get("gradient_handle")
            if gradient_handle is not None:
                gradient_handle.remove()
    except Exception as exc:  # noqa: BLE001 - explicit, recorded fallback.
        return _fallback_result(
            reason=f"{type(exc).__name__}: {exc}",
            low_detector=low_detector,
            low_image=low_image,
            tiles=tiles,
            original_width=original_width,
            original_height=original_height,
            cam_target=cam_target,
            cam_topk=cam_topk,
            density_small_weight=density_small_weight,
            start=start,
            layer=cam_layer,
        )


def _fallback_result(
    reason: str,
    low_detector: YOLODetector,
    low_image: Image.Image,
    tiles: Sequence[Box],
    original_width: int,
    original_height: int,
    cam_target: str,
    cam_topk: int,
    density_small_weight: bool,
    start: float,
    layer: str,
) -> GradCAMScoreResult:
    raw_low = low_detector.predict(low_image)
    low_w, low_h = low_image.size
    lr_pred_result = DetectionResult(
        boxes_xyxy=scale_boxes(raw_low.boxes_xyxy, original_width / float(low_w), original_height / float(low_h)),
        scores=raw_low.scores,
        class_ids=raw_low.class_ids,
    )
    scores = score_tiles_density(
        tiles,
        image_width=original_width,
        image_height=original_height,
        pred_boxes_xyxy=lr_pred_result.boxes_xyxy,
        pred_scores=lr_pred_result.scores,
        small_weight=density_small_weight,
    )
    return GradCAMScoreResult(
        tile_scores=scores,
        heatmap_low=None,
        backend="detector_density_fallback",
        layer=layer,
        target=cam_target,
        topk=int(cam_topk),
        failed=True,
        failure_reason=reason,
        elapsed_s=time.perf_counter() - start,
        lr_pred_result=lr_pred_result,
    )


def _resolve_device(torch_module, device_name: str):
    device_name = str(device_name or "cpu")
    if device_name.startswith("cuda") and not torch_module.cuda.is_available():
        return torch_module.device("cpu")
    return torch_module.device(device_name)


def _select_cam_layer(raw_model, requested: str):
    layers = list(getattr(raw_model, "model", []))
    if not layers:
        raise RuntimeError("raw model has no layer list")
    preferred = {
        "auto": [15, 12, 18, 21],
        "p3": [15, 14, 12],
        "p4": [18, 17, 12],
        "p5": [21, 20, 9],
    }
    for index in preferred.get(requested, preferred["auto"]):
        if 0 <= index < len(layers):
            return index, layers[index], type(layers[index]).__name__
    index = max(0, len(layers) - 2)
    return index, layers[index], type(layers[index]).__name__


def _preprocess_low_image(low_image: Image.Image, torch_module, device):
    image = low_image.convert("RGB")
    width, height = image.size
    stride = 32
    padded_w = int(math.ceil(width / stride) * stride)
    padded_h = int(math.ceil(height / stride) * stride)
    pad_left = (padded_w - width) // 2
    pad_top = (padded_h - height) // 2
    canvas = np.full((padded_h, padded_w, 3), 114, dtype=np.uint8)
    canvas[pad_top : pad_top + height, pad_left : pad_left + width] = np.asarray(image, dtype=np.uint8)
    array = np.ascontiguousarray(canvas.transpose(2, 0, 1))
    tensor = torch_module.from_numpy(array).to(device=device, dtype=torch_module.float32).unsqueeze(0) / 255.0
    tensor.requires_grad_(True)
    return tensor, (pad_left, pad_top, width, height, padded_w, padded_h)


def _prediction_tensor(output):
    tensor = _first_tensor(output)
    if tensor is None:
        raise RuntimeError("raw model output does not contain a tensor")
    if tensor.ndim != 3:
        raise RuntimeError(f"unsupported raw prediction tensor shape: {tuple(tensor.shape)}")
    return tensor


def _raw_detection_confidence(pred):
    if pred.shape[1] <= pred.shape[2]:
        channels = pred.shape[1]
        if channels > 5:
            return pred[:, 4:, :].amax(dim=1)
        if channels == 5:
            return pred[:, 4, :]
        return pred.amax(dim=1)

    channels = pred.shape[2]
    if channels > 5:
        return pred[:, :, 4:].amax(dim=2)
    if channels == 5:
        return pred[:, :, 4]
    return pred.amax(dim=2)


def _build_heatmap_low(activation, gradient, low_size: Tuple[int, int], pad, F_module) -> np.ndarray:
    width, height = low_size
    pad_left, pad_top, _width, _height, padded_w, padded_h = pad
    act = activation.detach()
    grad = gradient.detach()
    if act.ndim != 4 or grad.ndim != 4:
        raise RuntimeError("activation and gradient must be 4D tensors")
    weights = grad.mean(dim=(2, 3), keepdim=True)
    cam = (weights * act).sum(dim=1, keepdim=True).clamp(min=0.0)
    cam_min = cam.amin(dim=(2, 3), keepdim=True)
    cam_max = cam.amax(dim=(2, 3), keepdim=True)
    cam = (cam - cam_min) / (cam_max - cam_min + 1e-12)
    cam = F_module.interpolate(cam, size=(padded_h, padded_w), mode="bilinear", align_corners=False)
    cam = cam[..., pad_top : pad_top + height, pad_left : pad_left + width]
    return cam.squeeze().detach().cpu().numpy().astype(np.float32)


def _first_tensor(value):
    try:
        import torch
    except Exception:  # noqa: BLE001
        torch = None
    if torch is not None and isinstance(value, torch.Tensor):
        return value
    if isinstance(value, (list, tuple)):
        for item in value:
            tensor = _first_tensor(item)
            if tensor is not None:
                return tensor
    return None
