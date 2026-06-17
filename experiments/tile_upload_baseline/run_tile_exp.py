from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from dataset_visdrone import VisDroneDETDataset, VisDroneSample
from detector_wrapper import DetectionResult, YOLODetector, empty_detection_result
from grad_cam_yolo import GradCAMScoreResult, score_tiles_grad_cam
from metrics import (
    compute_detection_metrics,
    jpeg_size_bytes,
    jpeg_size_for_crops,
    safe_mean,
)
from tile_utils import (
    filter_detections_to_image,
    generate_tiles,
    global_nms,
    count_gt_covered_by_tiles,
    offset_boxes,
    resize_long_side_size,
    scale_boxes,
    score_tiles_density,
    score_tiles_lr_detector,
    score_tiles_oracle,
    score_tiles_random,
    score_tiles_uncertainty,
    select_top_k_tiles,
    tile_areas,
)
from visualization import save_grad_cam_visualizations, save_visualizations


METHODS = ("full", "lowres_full", "all_tiles", "random", "oracle", "lr_detector", "lowres_plus_tiles")
TILE_SCORE_METHODS = ("random", "detector", "density", "uncertainty", "cam_like_density", "grad_cam", "oracle")
LR_PRED_SCORE_METHODS = {"detector", "density", "uncertainty", "cam_like_density"}
CAM_LIKE_WARNED = False
GRAD_CAM_FALLBACK_WARNED = False
CSV_FIELDS = [
    "method",
    "tile_score_method",
    "cam_backend",
    "cam_layer",
    "cam_target",
    "cam_topk",
    "grad_cam_failed",
    "low_img_size",
    "edge_img_size",
    "low_device",
    "edge_device",
    "tile_size",
    "overlap",
    "upload_ratio_arg",
    "top_k_arg",
    "gt_cover_mode",
    "eval_mode",
    "upload_byte_baseline",
    "NumImages",
    "NumGT",
    "NumPred",
    "mAP@0.5",
    "Recall@0.5",
    "AP-small@0.5",
    "SmallRecall@0.5",
    "TileRecall",
    "GlobalCoverage",
    "UploadRatio_area",
    "UploadRatio_jpeg",
    "ActualUploadRatio_area",
    "ActualUploadRatio_jpeg",
    "OriginalFullJPEGBytes",
    "ReencodedFullJPEGBytes",
    "UploadBytes",
    "UploadRatio_origJPEG",
    "UploadRatio_reencodedFullJPEG",
    "Relative_mAP",
    "Relative_Recall",
    "Relative_Bytes",
    "AvgFullJPEGBytes",
    "AvgUploadBytes",
    "bandwidth_mbps",
    "T_tx_s",
    "T_e2e_s",
    "Relative_E2E",
    "Time_tx_s",
    "Time_e2e_s",
    "AvgSelectedTiles",
    "Time_low_pred_s",
    "Time_cam_s",
    "Time_tile_score_s",
    "ScoreTime_s",
    "Time_tile_select_s",
    "Time_edge_s",
    "Time_edge_lowres_s",
    "Time_edge_tiles_s",
    "Time_merge_nms_s",
    "T_compute_s",
    "T_encode_s",
    "ComputeTime_s",
    "Time_total_s",
    "edge_detector_available",
    "low_detector_available",
]
SUMMARY_TABLE_FIELDS = [
    "method",
    "tile_score_method",
    "cam_backend",
    "cam_layer",
    "cam_target",
    "cam_topk",
    "grad_cam_failed",
    "low_img_size",
    "edge_img_size",
    "low_device",
    "edge_device",
    "tile_size",
    "overlap",
    "upload_ratio_arg",
    "UploadRatio_area",
    "UploadRatio_jpeg",
    "UploadRatio_origJPEG",
    "UploadRatio_reencodedFullJPEG",
    "Relative_mAP",
    "Relative_Recall",
    "Relative_Bytes",
    "TileRecall",
    "GlobalCoverage",
    "Recall@0.5",
    "mAP@0.5",
    "AP-small@0.5",
    "SmallRecall@0.5",
    "OriginalFullJPEGBytes",
    "ReencodedFullJPEGBytes",
    "UploadBytes",
    "AvgFullJPEGBytes",
    "AvgUploadBytes",
    "bandwidth_mbps",
    "T_compute_s",
    "T_encode_s",
    "Time_cam_s",
    "Time_tile_score_s",
    "ScoreTime_s",
    "Time_edge_lowres_s",
    "Time_edge_tiles_s",
    "Time_total_s",
    "T_tx_s",
    "T_e2e_s",
    "Relative_E2E",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="VisDrone tile-upload baseline experiments")
    parser.add_argument("--data-root", default="data/VisDrone2019-DET")
    parser.add_argument("--split", default="val")
    parser.add_argument("--methods", nargs="+", default=list(METHODS), choices=METHODS)
    parser.add_argument("--low-model", default="yolov8n.pt")
    parser.add_argument("--edge-model", default="yolov8s.pt")
    parser.add_argument("--low-img-size", nargs="+", type=int, default=[640])
    parser.add_argument("--edge-img-size", type=int, default=640)
    parser.add_argument("--conf-thres", type=float, default=0.25)
    parser.add_argument("--iou-thres", type=float, default=0.5)
    parser.add_argument(
        "--device",
        default="cpu",
        help="Compatibility default for --edge-device when --edge-device is omitted.",
    )
    parser.add_argument("--low-device", default="cpu", help="Device for endpoint low-resolution prediction.")
    parser.add_argument(
        "--edge-device",
        default="cuda:0",
        help="Device for edge-side detection. Defaults to cuda:0; --device is used only if this is set to None.",
    )
    parser.add_argument("--tile-size", type=int, default=320)
    parser.add_argument("--overlap", type=float, default=0.1)
    parser.add_argument("--upload-ratios", nargs="+", type=float, default=[0.05, 0.10, 0.20])
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument(
        "--tile-score-method",
        nargs="+",
        choices=TILE_SCORE_METHODS,
        default=["detector"],
        help=(
            "High-resolution tile scoring strategy for lowres_plus_tiles. "
            "full and lowres_full ignore this argument and are not rerun per strategy."
        ),
    )
    parser.add_argument(
        "--density-small-weight",
        dest="density_small_weight",
        action="store_true",
        default=True,
        help="Use confidence / sqrt(box_area + eps) weighting for density-style scores.",
    )
    parser.add_argument(
        "--no-density-small-weight",
        dest="density_small_weight",
        action="store_false",
        help="Disable small-object weighting for density-style scores.",
    )
    parser.add_argument(
        "--uncertainty-mode",
        choices=["conf_entropy"],
        default="conf_entropy",
        help="Uncertainty scoring mode. The first implementation supports conf_entropy only.",
    )
    parser.add_argument(
        "--cam-target",
        choices=["topk_conf"],
        default="topk_conf",
        help="Grad-CAM target. topk_conf sums top-N raw detection confidence scores before NMS.",
    )
    parser.add_argument("--cam-topk", type=int, default=20, help="N for --cam-target topk_conf.")
    parser.add_argument(
        "--cam-layer",
        choices=["auto", "p3", "p4", "p5"],
        default="auto",
        help="YOLO feature layer for Grad-CAM. auto prefers the P3/stride-8 feature for small objects.",
    )
    parser.add_argument("--gt-cover-mode", choices=["center", "intersection"], default="center")
    parser.add_argument("--max-images", type=int, default=200)
    parser.add_argument("--vis-num", type=int, default=20)
    parser.add_argument("--output-dir", default="outputs/tile_exp")
    parser.add_argument("--seed", type=int, default=12345)
    parser.add_argument("--jpeg-quality", type=int, default=90)
    parser.add_argument(
        "--upload-byte-baseline",
        choices=["original_file", "reencoded_full", "both"],
        default="both",
        help=(
            "Compatibility selector for legacy UploadRatio_jpeg. Explicit fields "
            "UploadRatio_origJPEG and UploadRatio_reencodedFullJPEG are always written."
        ),
    )
    parser.add_argument("--bandwidth-mbps", nargs="+", type=float, default=[2, 5, 10, 20, 50])
    parser.add_argument("--small-area-thresh", type=float, default=32.0 * 32.0)
    parser.add_argument(
        "--eval-mode",
        choices=["class_agnostic", "class_aware"],
        default="class_agnostic",
        help=(
            "Evaluation matching mode. class_agnostic matches predictions to GT only by IoU; "
            "class_aware also requires matching category ids."
        ),
    )
    parser.add_argument(
        "--class-agnostic-metrics",
        action="store_true",
        help="Deprecated compatibility alias for --eval-mode class_agnostic.",
    )
    parser.add_argument(
        "--strict-detector",
        action="store_true",
        help="Raise detector load/inference errors instead of falling back to empty detections.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.class_agnostic_metrics:
        args.eval_mode = "class_agnostic"
    if args.edge_device is None:
        args.edge_device = args.device
    args.bandwidth_mbps = validate_bandwidths(args.bandwidth_mbps)
    if args.cam_topk <= 0:
        raise ValueError("--cam-topk must be positive")

    output_dir = Path(args.output_dir)
    vis_dir = output_dir / "vis"
    output_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    dataset = VisDroneDETDataset(args.data_root, split=args.split, max_images=args.max_images)
    samples = list(dataset)
    if not samples:
        raise RuntimeError("No images found for the requested dataset/split")
    print(f"[INFO] Loaded {len(samples)} images from {dataset.data_root}")
    print(f"[INFO] Evaluation mode: {args.eval_mode}")
    print(f"[INFO] Bandwidths (Mbps): {args.bandwidth_mbps}")
    print(f"[INFO] Endpoint low detector device: {args.low_device}")
    print(f"[INFO] Edge detector device: {args.edge_device}")

    edge_detector = YOLODetector(
        args.edge_model,
        imgsz=args.edge_img_size,
        conf_thres=args.conf_thres,
        iou_thres=args.iou_thres,
        device=args.edge_device,
        name="edge-detector",
        strict=args.strict_detector,
    )
    low_detectors: Dict[int, YOLODetector] = {}
    grad_cam_detectors: Dict[int, YOLODetector] = {}

    def get_low_detector(imgsz: int) -> YOLODetector:
        if imgsz not in low_detectors:
            low_detectors[imgsz] = YOLODetector(
                args.low_model,
                imgsz=imgsz,
                conf_thres=args.conf_thres,
                iou_thres=args.iou_thres,
                device=args.low_device,
                name=f"low-detector-{imgsz}",
                strict=args.strict_detector,
            )
        return low_detectors[imgsz]

    def get_grad_cam_detector(imgsz: int) -> YOLODetector:
        if imgsz not in grad_cam_detectors:
            grad_cam_detectors[imgsz] = YOLODetector(
                args.low_model,
                imgsz=imgsz,
                conf_thres=args.conf_thres,
                iou_thres=args.iou_thres,
                device=args.low_device,
                name=f"grad-cam-low-detector-{imgsz}",
                strict=args.strict_detector,
            )
        return grad_cam_detectors[imgsz]

    ratios = [None] if args.top_k is not None else list(args.upload_ratios)
    rows: List[Dict[str, object]] = []
    cache: Dict[Tuple[object, ...], Dict[str, object]] = {}
    methods_to_run = list(args.methods)
    if "full" not in methods_to_run:
        methods_to_run = ["full"] + methods_to_run

    for method in methods_to_run:
        score_methods = list(args.tile_score_method) if method == "lowres_plus_tiles" else [""]
        for low_img_size in args.low_img_size:
            for upload_ratio in ratios:
                for tile_score_method in score_methods:
                    key = config_cache_key(method, low_img_size, upload_ratio, args.top_k, tile_score_method)
                    if key not in cache:
                        effective_low = (
                            low_img_size if method in {"lowres_full", "lr_detector", "lowres_plus_tiles"} else None
                        )
                        effective_ratio = (
                            upload_ratio
                            if method in {"random", "oracle", "lr_detector", "lowres_plus_tiles"}
                            else None
                        )
                        effective_tile_score = tile_score_method if method == "lowres_plus_tiles" else ""
                        print(
                            "[INFO] Running "
                            f"method={method}, tile_score_method={effective_tile_score or '-'}, "
                            f"low_img_size={effective_low}, upload_ratio={effective_ratio}, "
                            f"top_k={args.top_k}"
                        )
                        cache[key] = run_config(
                            method=method,
                            tile_score_method=effective_tile_score,
                            low_img_size=effective_low,
                            upload_ratio=effective_ratio,
                            args=args,
                            dataset=dataset,
                            samples=samples,
                            edge_detector=edge_detector,
                            get_low_detector=get_low_detector,
                            get_grad_cam_detector=get_grad_cam_detector,
                            vis_dir=vis_dir,
                        )

                    row = dict(cache[key])
                    row.update(
                        {
                            "method": method,
                            "tile_score_method": tile_score_method if method == "lowres_plus_tiles" else "",
                            "low_img_size": low_img_size,
                            "edge_img_size": args.edge_img_size,
                            "low_device": args.low_device,
                            "edge_device": args.edge_device,
                            "tile_size": args.tile_size,
                            "overlap": args.overlap,
                            "upload_ratio_arg": "" if upload_ratio is None else upload_ratio,
                            "top_k_arg": "" if args.top_k is None else args.top_k,
                            "gt_cover_mode": args.gt_cover_mode,
                            "eval_mode": args.eval_mode,
                            "upload_byte_baseline": args.upload_byte_baseline,
                        }
                    )
                    rows.append(row)

    add_relative_metrics(rows)
    base_rows = rows
    rows = expand_rows_for_bandwidth(base_rows, args.bandwidth_mbps)

    results_csv = output_dir / "results.csv"
    with results_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        for row in rows:
            writer.writerow({field: _csv_value(row.get(field, "")) for field in CSV_FIELDS})

    summary_table_csv = output_dir / "summary_table.csv"
    summary_rows = build_summary_table_rows(rows)
    with summary_table_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=SUMMARY_TABLE_FIELDS)
        writer.writeheader()
        for row in summary_rows:
            writer.writerow({field: _csv_value(row.get(field, "")) for field in SUMMARY_TABLE_FIELDS})

    summary = {
        "num_images": len(samples),
        "data_root_resolved": str(dataset.data_root),
        "results_csv": str(results_csv),
        "summary_table_csv": str(summary_table_csv),
        "vis_dir": str(vis_dir),
        "edge_detector_available": edge_detector.available,
        "edge_detector_reason": edge_detector.disabled_reason,
        "low_detectors": {
            str(size): {
                "available": det.available,
                "disabled_reason": det.disabled_reason,
            }
            for size, det in low_detectors.items()
        },
        "grad_cam_detectors": {
            str(size): {
                "available": det.available,
                "disabled_reason": det.disabled_reason,
            }
            for size, det in grad_cam_detectors.items()
        },
        "args": vars(args),
        "base_rows": base_rows,
        "rows": rows,
        "summary_table_rows": summary_rows,
    }
    summary_json = output_dir / "summary.json"
    with summary_json.open("w", encoding="utf-8") as f:
        json.dump(_jsonable(summary), f, indent=2)

    print(f"[INFO] Wrote {results_csv}")
    print(f"[INFO] Wrote {summary_table_csv}")
    print(f"[INFO] Wrote {summary_json}")
    print(f"[INFO] Visualizations are under {vis_dir}")


def config_cache_key(
    method: str,
    low_img_size: int,
    upload_ratio: Optional[float],
    top_k: Optional[int],
    tile_score_method: str = "",
) -> Tuple[object, ...]:
    if method == "full":
        return (method,)
    if method == "lowres_full":
        return (method, int(low_img_size))
    if method == "all_tiles":
        return (method,)
    if method in {"random", "oracle"}:
        return (method, None if top_k is not None else float(upload_ratio or 0.0), top_k)
    if method == "lr_detector":
        return (method, int(low_img_size), None if top_k is not None else float(upload_ratio or 0.0), top_k)
    if method == "lowres_plus_tiles":
        return (
            method,
            str(tile_score_method or "detector"),
            int(low_img_size),
            None if top_k is not None else float(upload_ratio or 0.0),
            top_k,
        )
    raise ValueError(f"Unknown method: {method}")


def build_summary_table_rows(rows: Sequence[Dict[str, object]]) -> List[Dict[str, object]]:
    summary_rows: List[Dict[str, object]] = []
    full_added_bandwidths = set()
    lowres_added_keys = set()
    for row in rows:
        method = row.get("method")
        if method == "full":
            bandwidth = _safe_sort_float(row.get("bandwidth_mbps", ""))
            if bandwidth in full_added_bandwidths:
                continue
            summary_row = {field: row.get(field, "") for field in SUMMARY_TABLE_FIELDS}
            summary_row.update(
                {
                    "low_img_size": -1,
                    "upload_ratio_arg": 1.0,
                    "UploadRatio_area": 1.0,
                    "UploadRatio_reencodedFullJPEG": 1.0,
                    "Relative_mAP": 1.0,
                    "Relative_Recall": 1.0,
                    "Relative_Bytes": 1.0,
                    "TileRecall": 1.0,
                    "GlobalCoverage": 1.0,
                }
            )
            summary_rows.append(summary_row)
            full_added_bandwidths.add(bandwidth)
        elif method == "lowres_full":
            key = (row.get("low_img_size"), row.get("bandwidth_mbps"))
            if key in lowres_added_keys:
                continue
            summary_row = {field: row.get(field, "") for field in SUMMARY_TABLE_FIELDS}
            summary_row["upload_ratio_arg"] = ""
            summary_rows.append(summary_row)
            lowres_added_keys.add(key)
        elif method in {"random", "oracle", "lr_detector", "lowres_plus_tiles"}:
            summary_rows.append({field: row.get(field, "") for field in SUMMARY_TABLE_FIELDS})

    def sort_key(row: Dict[str, object]) -> Tuple[float, float, float, float, str, str]:
        bandwidth = _safe_sort_float(row.get("bandwidth_mbps", ""))
        if row.get("method") == "full":
            return (bandwidth, -1.0, -1.0, 1.0, "full", "")
        return (
            bandwidth,
            _safe_sort_float(row.get("UploadRatio_area", "")),
            _safe_sort_float(row.get("low_img_size", "")),
            _safe_sort_float(row.get("upload_ratio_arg", "")),
            str(row.get("method", "")),
            str(row.get("tile_score_method", "")),
        )

    return sorted(summary_rows, key=sort_key)


def add_relative_metrics(rows: Sequence[Dict[str, object]]) -> None:
    full_rows = [row for row in rows if row.get("method") == "full"]
    full_mAP = _first_positive_float(full_rows, "mAP@0.5")
    full_recall = _first_positive_float(full_rows, "Recall@0.5")

    for row in rows:
        row["Relative_mAP"] = _safe_ratio(_safe_sort_float(row.get("mAP@0.5", "")), full_mAP)
        row["Relative_Recall"] = _safe_ratio(
            _safe_sort_float(row.get("Recall@0.5", "")),
            full_recall,
        )
        row["Relative_Bytes"] = _safe_sort_float(row.get("UploadRatio_reencodedFullJPEG", ""))


def validate_bandwidths(bandwidths: Sequence[float]) -> List[float]:
    valid: List[float] = []
    for bandwidth in bandwidths:
        bandwidth = float(bandwidth)
        if bandwidth <= 0.0:
            raise ValueError("--bandwidth-mbps values must be positive")
        valid.append(bandwidth)
    if not valid:
        raise ValueError("--bandwidth-mbps must contain at least one value")
    return valid


def expand_rows_for_bandwidth(
    rows: Sequence[Dict[str, object]],
    bandwidths_mbps: Sequence[float],
) -> List[Dict[str, object]]:
    expanded: List[Dict[str, object]] = []
    for row in rows:
        upload_bytes = _safe_sort_float(row.get("UploadBytes", ""))
        compute_time_s = _safe_sort_float(row.get("T_compute_s", row.get("Time_total_s", "")))
        encode_time_s = _safe_sort_float(row.get("T_encode_s", ""))
        if upload_bytes < 0.0:
            upload_bytes = 0.0
        if compute_time_s < 0.0:
            compute_time_s = 0.0
        if encode_time_s < 0.0:
            encode_time_s = 0.0
        for bandwidth in bandwidths_mbps:
            time_tx_s = 8.0 * upload_bytes / (float(bandwidth) * 1e6)
            out = dict(row)
            out["bandwidth_mbps"] = float(bandwidth)
            out["T_tx_s"] = time_tx_s
            out["T_e2e_s"] = compute_time_s + encode_time_s + time_tx_s
            out["Time_tx_s"] = out["T_tx_s"]
            out["Time_e2e_s"] = out["T_e2e_s"]
            out["T_compute_s"] = compute_time_s
            out["ComputeTime_s"] = compute_time_s
            expanded.append(out)
    full_e2e_by_bandwidth: Dict[float, float] = {}
    for row in expanded:
        if row.get("method") != "full":
            continue
        bandwidth = _safe_sort_float(row.get("bandwidth_mbps", ""))
        e2e = _safe_sort_float(row.get("T_e2e_s", ""))
        if bandwidth > 0.0 and e2e > 0.0:
            full_e2e_by_bandwidth.setdefault(bandwidth, e2e)
    for row in expanded:
        bandwidth = _safe_sort_float(row.get("bandwidth_mbps", ""))
        e2e = _safe_sort_float(row.get("T_e2e_s", ""))
        row["Relative_E2E"] = _safe_ratio(e2e, full_e2e_by_bandwidth.get(bandwidth, 0.0))
    return expanded


def run_config(
    method: str,
    tile_score_method: str,
    low_img_size: Optional[int],
    upload_ratio: Optional[float],
    args: argparse.Namespace,
    dataset: VisDroneDETDataset,
    samples: Sequence[VisDroneSample],
    edge_detector: YOLODetector,
    get_low_detector: Callable[[int], YOLODetector],
    get_grad_cam_detector: Callable[[int], YOLODetector],
    vis_dir: Path,
) -> Dict[str, object]:
    records: List[Dict[str, np.ndarray]] = []
    covered_gt_total = 0
    tile_recall_gt_total = 0
    global_coverage_values: List[float] = []
    upload_area_ratios: List[float] = []
    upload_ratio_orig_jpeg_values: List[float] = []
    upload_ratio_reencoded_full_jpeg_values: List[float] = []
    original_full_jpeg_bytes_values: List[float] = []
    reencoded_full_jpeg_bytes_values: List[float] = []
    upload_bytes_values: List[float] = []
    upload_encode_times: List[float] = []
    selected_tile_counts: List[float] = []
    cam_backend_values: List[str] = []
    cam_layer_values: List[str] = []
    grad_cam_failure_values: List[bool] = []
    timers = {
        "low_pred": [],
        "cam": [],
        "tile_score": [],
        "tile_select": [],
        "edge": [],
        "edge_lowres": [],
        "edge_tiles": [],
        "merge_nms": [],
        "total": [],
    }
    num_gt = 0
    num_pred = 0
    rng = np.random.default_rng(
        _stable_seed(args.seed, method, low_img_size, upload_ratio, args.top_k, tile_score_method)
    )
    low_detector_available = ""

    for image_index, sample in enumerate(samples):
        image = dataset.load_image(sample)
        width, height = image.size
        image_area = float(width * height)
        original_jpeg_bytes = max(1, int(sample.image_path.stat().st_size))
        full_encode_start = time.perf_counter()
        reencoded_full_jpeg_bytes = max(1, jpeg_size_bytes(image, quality=args.jpeg_quality))
        full_encode_time = time.perf_counter() - full_encode_start
        original_full_jpeg_bytes = float(original_jpeg_bytes)
        reencoded_full_jpeg_bytes = float(reencoded_full_jpeg_bytes)
        gt_boxes = sample.boxes_xyxy
        gt_classes = sample.class_ids
        num_gt += len(gt_boxes)

        total_start = time.perf_counter()
        low_pred_time = 0.0
        cam_time = 0.0
        tile_score_time = 0.0
        tile_select_time = 0.0
        edge_time = 0.0
        edge_lowres_time = 0.0
        edge_tiles_time = 0.0
        merge_time = 0.0
        selected_tiles: List[Tuple[int, int, int, int]] = []
        all_tiles: List[Tuple[int, int, int, int]] = []
        low_image: Optional[Image.Image] = None
        low_w, low_h = width, height
        lr_pred_result = empty_detection_result()
        grad_cam_result: Optional[GradCAMScoreResult] = None
        pred_result = empty_detection_result()
        upload_encode_time = 0.0
        global_coverage = 0.0

        if method == "full":
            full_tile = [(0, 0, width, height)]
            selected_tiles = full_tile
            edge_start = time.perf_counter()
            raw = edge_detector.predict(image)
            edge_time += time.perf_counter() - edge_start
            merge_start = time.perf_counter()
            pred_result = merge_predictions(raw, width, height, args.iou_thres)
            merge_time += time.perf_counter() - merge_start
            upload_area_ratio = 1.0
            global_coverage = 1.0
            upload_bytes = reencoded_full_jpeg_bytes
            upload_encode_time = full_encode_time

        elif method == "lowres_full":
            if low_img_size is None:
                raise ValueError("lowres_full requires low_img_size")
            low_image = resize_image_long_side(image, low_img_size)
            low_w, low_h = low_image.size
            selected_tiles = [(0, 0, width, height)]
            edge_start = time.perf_counter()
            raw_low = edge_detector.predict(low_image)
            elapsed_edge = time.perf_counter() - edge_start
            edge_time += elapsed_edge
            edge_lowres_time += elapsed_edge
            mapped = DetectionResult(
                boxes_xyxy=scale_boxes(raw_low.boxes_xyxy, width / float(low_w), height / float(low_h)),
                scores=raw_low.scores,
                class_ids=raw_low.class_ids,
            )
            merge_start = time.perf_counter()
            pred_result = merge_predictions(mapped, width, height, args.iou_thres)
            merge_time += time.perf_counter() - merge_start
            upload_area_ratio = float(low_w * low_h) / image_area
            global_coverage = 1.0
            encode_start = time.perf_counter()
            upload_bytes = float(jpeg_size_bytes(low_image, quality=args.jpeg_quality))
            upload_encode_time = time.perf_counter() - encode_start

        elif method in {"all_tiles", "random", "oracle", "lr_detector", "lowres_plus_tiles"}:
            select_start = time.perf_counter()
            all_tiles = generate_tiles(width, height, tile_size=args.tile_size, overlap=args.overlap)

            if method == "all_tiles":
                selected_tiles = list(all_tiles)
            else:
                effective_score_method = (tile_score_method or "detector") if method == "lowres_plus_tiles" else method
                if method == "lr_detector":
                    effective_score_method = "detector"
                if method in {"lr_detector", "lowres_plus_tiles"}:
                    if low_img_size is None:
                        raise ValueError(f"{method} requires low_img_size")
                    low_image = resize_image_long_side(image, low_img_size)
                    low_w, low_h = low_image.size
                if effective_score_method in LR_PRED_SCORE_METHODS:
                    low_detector = get_low_detector(low_img_size or args.low_img_size[0])
                    low_detector_available = low_detector.available
                    if low_image is None:
                        low_image = resize_image_long_side(image, low_img_size or args.low_img_size[0])
                        low_w, low_h = low_image.size
                    low_start = time.perf_counter()
                    raw_lr = low_detector.predict(low_image)
                    low_pred_time += time.perf_counter() - low_start
                    lr_pred_result = DetectionResult(
                        boxes_xyxy=scale_boxes(raw_lr.boxes_xyxy, width / float(low_w), height / float(low_h)),
                        scores=raw_lr.scores,
                        class_ids=raw_lr.class_ids,
                    )
                score_start = time.perf_counter()
                if effective_score_method == "grad_cam":
                    grad_cam_detector = get_grad_cam_detector(low_img_size or args.low_img_size[0])
                    low_detector_available = grad_cam_detector.available
                    if low_image is None:
                        low_image = resize_image_long_side(image, low_img_size or args.low_img_size[0])
                        low_w, low_h = low_image.size
                    grad_cam_result = score_tiles_grad_cam(
                        low_detector=grad_cam_detector,
                        low_image=low_image,
                        tiles=all_tiles,
                        original_width=width,
                        original_height=height,
                        cam_layer=args.cam_layer,
                        cam_target=args.cam_target,
                        cam_topk=args.cam_topk,
                        density_small_weight=args.density_small_weight,
                    )
                    scores = grad_cam_result.tile_scores
                    cam_time += grad_cam_result.elapsed_s
                    lr_pred_result = grad_cam_result.lr_pred_result
                    cam_backend_values.append(grad_cam_result.backend)
                    cam_layer_values.append(grad_cam_result.layer)
                    grad_cam_failure_values.append(bool(grad_cam_result.failed))
                    if grad_cam_result.failed:
                        warn_grad_cam_fallback_once(grad_cam_result.failure_reason)
                else:
                    scores = score_tiles_by_method(
                        score_method=effective_score_method,
                        tiles=all_tiles,
                        image_width=width,
                        image_height=height,
                        gt_boxes=gt_boxes,
                        lr_pred_result=lr_pred_result,
                        rng=rng,
                        args=args,
                    )
                tile_score_time += time.perf_counter() - score_start
                _idxs, selected_tiles = select_top_k_tiles(
                    all_tiles,
                    scores,
                    image_area=image_area,
                    top_k=args.top_k,
                    upload_ratio=upload_ratio,
                )
            tile_select_time += time.perf_counter() - select_start

            if method == "lowres_plus_tiles":
                edge_start = time.perf_counter()
                raw_low_edge = edge_detector.predict(low_image)
                elapsed_edge_lowres = time.perf_counter() - edge_start
                edge_time += elapsed_edge_lowres
                edge_lowres_time += elapsed_edge_lowres
                lowres_edge_result = DetectionResult(
                    boxes_xyxy=scale_boxes(raw_low_edge.boxes_xyxy, width / float(low_w), height / float(low_h)),
                    scores=raw_low_edge.scores,
                    class_ids=raw_low_edge.class_ids,
                )
            else:
                lowres_edge_result = empty_detection_result()

            edge_start = time.perf_counter()
            raw_tiles = predict_tiles(edge_detector, image, selected_tiles)
            elapsed_edge_tiles = time.perf_counter() - edge_start
            edge_time += elapsed_edge_tiles
            edge_tiles_time += elapsed_edge_tiles
            merge_start = time.perf_counter()
            if method == "lowres_plus_tiles":
                pred_result = merge_predictions(
                    concat_detection_results([lowres_edge_result, raw_tiles]),
                    width,
                    height,
                    args.iou_thres,
                )
            else:
                pred_result = merge_predictions(raw_tiles, width, height, args.iou_thres)
            merge_time += time.perf_counter() - merge_start

            selected_area = float(tile_areas(selected_tiles).sum()) if selected_tiles else 0.0
            if method == "lowres_plus_tiles":
                upload_area_ratio = (float(low_w * low_h) + selected_area) / image_area
                global_coverage = 1.0
            elif method == "all_tiles":
                upload_area_ratio = selected_area / image_area
                global_coverage = 1.0
            else:
                upload_area_ratio = selected_area / image_area
                global_coverage = tile_union_area(selected_tiles) / image_area
            encode_start = time.perf_counter()
            if method == "lowres_plus_tiles":
                upload_bytes = float(
                    jpeg_size_bytes(low_image, quality=args.jpeg_quality)
                    + jpeg_size_for_crops(image, selected_tiles, quality=args.jpeg_quality)
                )
            else:
                upload_bytes = float(jpeg_size_for_crops(image, selected_tiles, quality=args.jpeg_quality))
            upload_encode_time = time.perf_counter() - encode_start
        else:
            raise ValueError(f"Unknown method: {method}")

        total_time = max(0.0, time.perf_counter() - total_start - (0.0 if method == "full" else upload_encode_time))
        upload_ratio_orig_jpeg = upload_bytes / original_full_jpeg_bytes
        upload_ratio_reencoded_full_jpeg = upload_bytes / reencoded_full_jpeg_bytes
        records.append(
            {
                "gt_boxes": gt_boxes,
                "gt_classes": gt_classes,
                "pred_boxes": pred_result.boxes_xyxy,
                "pred_scores": pred_result.scores,
                "pred_classes": pred_result.class_ids,
            }
        )
        num_pred += len(pred_result.boxes_xyxy)
        if len(gt_boxes) > 0:
            covered_gt_total += count_gt_covered_by_tiles(
                gt_boxes,
                selected_tiles,
                cover_mode=args.gt_cover_mode,
            )
            tile_recall_gt_total += len(gt_boxes)
        upload_area_ratios.append(upload_area_ratio)
        upload_ratio_orig_jpeg_values.append(upload_ratio_orig_jpeg)
        upload_ratio_reencoded_full_jpeg_values.append(upload_ratio_reencoded_full_jpeg)
        global_coverage_values.append(global_coverage)
        original_full_jpeg_bytes_values.append(original_full_jpeg_bytes)
        reencoded_full_jpeg_bytes_values.append(reencoded_full_jpeg_bytes)
        upload_bytes_values.append(upload_bytes)
        upload_encode_times.append(upload_encode_time)
        selected_tile_counts.append(float(len(selected_tiles)))
        timers["low_pred"].append(low_pred_time)
        timers["cam"].append(cam_time)
        timers["tile_score"].append(tile_score_time)
        timers["tile_select"].append(tile_select_time)
        timers["edge"].append(edge_time)
        timers["edge_lowres"].append(edge_lowres_time)
        timers["edge_tiles"].append(edge_tiles_time)
        timers["merge_nms"].append(merge_time)
        timers["total"].append(total_time)

        if image_index < args.vis_num:
            prefix = vis_prefix(sample.image_id, method, tile_score_method, low_img_size, upload_ratio, args.top_k)
            show_lr_pred = method == "lr_detector" or (
                method == "lowres_plus_tiles" and (tile_score_method or "detector") in LR_PRED_SCORE_METHODS
            ) or (
                method == "lowres_plus_tiles"
                and (tile_score_method or "detector") == "grad_cam"
                and grad_cam_result is not None
                and grad_cam_result.failed
            )
            save_visualizations(
                image=image,
                output_dir=vis_dir,
                prefix=prefix,
                all_tiles=all_tiles,
                selected_tiles=selected_tiles,
                gt_boxes=gt_boxes,
                gt_classes=gt_classes,
                pred_boxes=pred_result.boxes_xyxy,
                pred_scores=pred_result.scores,
                pred_classes=pred_result.class_ids,
                lr_pred_boxes=lr_pred_result.boxes_xyxy if show_lr_pred else None,
                lr_pred_scores=lr_pred_result.scores if show_lr_pred else None,
                lr_pred_classes=lr_pred_result.class_ids if show_lr_pred else None,
            )
            if (
                method == "lowres_plus_tiles"
                and (tile_score_method or "detector") == "grad_cam"
                and grad_cam_result is not None
                and grad_cam_result.heatmap_low is not None
                and low_image is not None
            ):
                save_grad_cam_visualizations(
                    low_image=low_image,
                    original_image=image,
                    selected_tiles=selected_tiles,
                    heatmap_low=grad_cam_result.heatmap_low,
                    output_dir=vis_dir / "grad_cam",
                    prefix=prefix,
                )

    det_metrics = compute_detection_metrics(
        records,
        iou_threshold=0.5,
        class_agnostic=args.eval_mode == "class_agnostic",
        small_area_threshold=args.small_area_thresh,
    )
    actual_upload_ratio_area = safe_mean(upload_area_ratios)
    upload_ratio_orig_jpeg = safe_mean(upload_ratio_orig_jpeg_values)
    upload_ratio_reencoded_full_jpeg = safe_mean(upload_ratio_reencoded_full_jpeg_values)
    legacy_upload_ratio_jpeg = select_legacy_upload_ratio(
        args.upload_byte_baseline,
        upload_ratio_orig_jpeg,
        upload_ratio_reencoded_full_jpeg,
    )
    compute_time_s = safe_mean(timers["total"])
    encode_time_s = safe_mean(upload_encode_times)
    cam_backend = summarize_cam_backend(cam_backend_values)
    if not cam_backend and tile_score_method == "cam_like_density":
        cam_backend = "cam_like_density"
    cam_layer = summarize_strings(cam_layer_values)
    is_grad_cam_row = tile_score_method == "grad_cam"
    grad_cam_failed = any(grad_cam_failure_values) if grad_cam_failure_values else (False if is_grad_cam_row else "")
    return {
        **det_metrics,
        "NumImages": len(samples),
        "NumGT": num_gt,
        "NumPred": num_pred,
        "TileRecall": float(covered_gt_total) / float(tile_recall_gt_total)
        if tile_recall_gt_total > 0
        else 0.0,
        "GlobalCoverage": safe_mean(global_coverage_values),
        "UploadRatio_area": actual_upload_ratio_area,
        "UploadRatio_jpeg": legacy_upload_ratio_jpeg,
        "ActualUploadRatio_area": actual_upload_ratio_area,
        "ActualUploadRatio_jpeg": legacy_upload_ratio_jpeg,
        "OriginalFullJPEGBytes": safe_mean(original_full_jpeg_bytes_values),
        "ReencodedFullJPEGBytes": safe_mean(reencoded_full_jpeg_bytes_values),
        "UploadBytes": safe_mean(upload_bytes_values),
        "UploadRatio_origJPEG": upload_ratio_orig_jpeg,
        "UploadRatio_reencodedFullJPEG": upload_ratio_reencoded_full_jpeg,
        "AvgFullJPEGBytes": safe_mean(original_full_jpeg_bytes_values),
        "AvgUploadBytes": safe_mean(upload_bytes_values),
        "AvgSelectedTiles": safe_mean(selected_tile_counts),
        "cam_backend": cam_backend,
        "cam_layer": cam_layer,
        "cam_target": args.cam_target if is_grad_cam_row else "",
        "cam_topk": args.cam_topk if is_grad_cam_row else "",
        "grad_cam_failed": grad_cam_failed,
        "Time_low_pred_s": safe_mean(timers["low_pred"]),
        "Time_cam_s": safe_mean(timers["cam"]),
        "Time_tile_score_s": safe_mean(timers["tile_score"]),
        "ScoreTime_s": safe_mean(timers["tile_score"]),
        "Time_tile_select_s": safe_mean(timers["tile_select"]),
        "Time_edge_s": safe_mean(timers["edge"]),
        "Time_edge_lowres_s": safe_mean(timers["edge_lowres"]),
        "Time_edge_tiles_s": safe_mean(timers["edge_tiles"]),
        "Time_merge_nms_s": safe_mean(timers["merge_nms"]),
        "T_compute_s": compute_time_s,
        "T_encode_s": encode_time_s,
        "ComputeTime_s": compute_time_s,
        "Time_total_s": compute_time_s,
        "edge_detector_available": edge_detector.available,
        "low_detector_available": low_detector_available,
    }


def score_tiles_by_method(
    score_method: str,
    tiles: Sequence[Tuple[int, int, int, int]],
    image_width: int,
    image_height: int,
    gt_boxes: np.ndarray,
    lr_pred_result: DetectionResult,
    rng: np.random.Generator,
    args: argparse.Namespace,
) -> np.ndarray:
    if score_method == "random":
        return score_tiles_random(tiles, rng)
    if score_method == "oracle":
        return score_tiles_oracle(tiles, gt_boxes, cover_mode=args.gt_cover_mode)
    if score_method == "detector":
        return score_tiles_lr_detector(tiles, lr_pred_result.boxes_xyxy, lr_pred_result.scores)
    if score_method == "density":
        return score_tiles_density(
            tiles,
            image_width=image_width,
            image_height=image_height,
            pred_boxes_xyxy=lr_pred_result.boxes_xyxy,
            pred_scores=lr_pred_result.scores,
            small_weight=args.density_small_weight,
        )
    if score_method == "uncertainty":
        if args.uncertainty_mode != "conf_entropy":
            raise ValueError(f"Unsupported uncertainty mode: {args.uncertainty_mode}")
        return score_tiles_uncertainty(
            tiles,
            lr_pred_result.boxes_xyxy,
            lr_pred_result.scores,
            small_weight=args.density_small_weight,
        )
    if score_method == "cam_like_density":
        warn_cam_fallback_once()
        return score_tiles_density(
            tiles,
            image_width=image_width,
            image_height=image_height,
            pred_boxes_xyxy=lr_pred_result.boxes_xyxy,
            pred_scores=lr_pred_result.scores,
            small_weight=args.density_small_weight,
        )
    raise ValueError(f"Unsupported tile_score_method: {score_method}")


def warn_cam_fallback_once() -> None:
    global CAM_LIKE_WARNED
    if CAM_LIKE_WARNED:
        return
    print(
        "[WARN] tile_score_method=cam_like_density uses detector-density heatmap approximation; "
        "use tile_score_method=grad_cam for the detection Grad-CAM baseline."
    )
    CAM_LIKE_WARNED = True


def warn_grad_cam_fallback_once(reason: str) -> None:
    global GRAD_CAM_FALLBACK_WARNED
    if GRAD_CAM_FALLBACK_WARNED:
        return
    print(
        "[WARN] tile_score_method=grad_cam failed and fell back to detector-density scoring. "
        f"Reason: {reason}"
    )
    GRAD_CAM_FALLBACK_WARNED = True


def summarize_cam_backend(values: Sequence[str]) -> str:
    unique = [value for value in dict.fromkeys(values) if value]
    if not unique:
        return ""
    if len(unique) == 1:
        return unique[0]
    if "detector_density_fallback" in unique:
        return "detector_density_fallback"
    return "|".join(unique)


def summarize_strings(values: Sequence[str]) -> str:
    unique = [value for value in dict.fromkeys(values) if value]
    if not unique:
        return ""
    return unique[0] if len(unique) == 1 else "|".join(unique)


def predict_tiles(
    detector: YOLODetector,
    image: Image.Image,
    selected_tiles: Sequence[Tuple[int, int, int, int]],
) -> DetectionResult:
    boxes: List[np.ndarray] = []
    scores: List[np.ndarray] = []
    classes: List[np.ndarray] = []
    for x1, y1, x2, y2 in selected_tiles:
        crop = image.crop((int(x1), int(y1), int(x2), int(y2)))
        det = detector.predict(crop)
        if len(det.boxes_xyxy) == 0:
            continue
        boxes.append(offset_boxes(det.boxes_xyxy, dx=x1, dy=y1))
        scores.append(det.scores)
        classes.append(det.class_ids)
    if not boxes:
        return empty_detection_result()
    return DetectionResult(
        boxes_xyxy=np.concatenate(boxes, axis=0).astype(np.float32),
        scores=np.concatenate(scores, axis=0).astype(np.float32),
        class_ids=np.concatenate(classes, axis=0).astype(np.int64),
    )


def concat_detection_results(results: Sequence[DetectionResult]) -> DetectionResult:
    non_empty = [result for result in results if len(result.boxes_xyxy) > 0]
    if not non_empty:
        return empty_detection_result()
    return DetectionResult(
        boxes_xyxy=np.concatenate([r.boxes_xyxy for r in non_empty], axis=0).astype(np.float32),
        scores=np.concatenate([r.scores for r in non_empty], axis=0).astype(np.float32),
        class_ids=np.concatenate([r.class_ids for r in non_empty], axis=0).astype(np.int64),
    )


def tile_union_area(tiles: Sequence[Tuple[int, int, int, int]]) -> float:
    if not tiles:
        return 0.0
    xs = sorted({int(x1) for x1, _, _, _ in tiles} | {int(x2) for _, _, x2, _ in tiles})
    total = 0.0
    for left, right in zip(xs, xs[1:]):
        if right <= left:
            continue
        intervals: List[Tuple[int, int]] = []
        for x1, y1, x2, y2 in tiles:
            if int(x1) <= left and int(x2) >= right:
                intervals.append((int(y1), int(y2)))
        if not intervals:
            continue
        intervals.sort()
        covered_y = 0
        cur_start, cur_end = intervals[0]
        for start, end in intervals[1:]:
            if start > cur_end:
                covered_y += max(0, cur_end - cur_start)
                cur_start, cur_end = start, end
            else:
                cur_end = max(cur_end, end)
        covered_y += max(0, cur_end - cur_start)
        total += float(right - left) * float(covered_y)
    return total


def merge_predictions(
    detections: DetectionResult,
    width: int,
    height: int,
    iou_thres: float,
) -> DetectionResult:
    boxes, scores, classes = filter_detections_to_image(
        detections.boxes_xyxy,
        detections.scores,
        detections.class_ids,
        width=width,
        height=height,
    )
    keep = global_nms(boxes, scores, classes, iou_threshold=iou_thres)
    return DetectionResult(
        boxes_xyxy=boxes[keep].astype(np.float32),
        scores=scores[keep].astype(np.float32),
        class_ids=classes[keep].astype(np.int64),
    )


def resize_image_long_side(image: Image.Image, target_long_side: int) -> Image.Image:
    width, height = image.size
    new_width, new_height = resize_long_side_size(width, height, target_long_side)
    if (new_width, new_height) == (width, height):
        return image.copy()
    resampling = getattr(Image, "Resampling", Image).BILINEAR
    return image.resize((new_width, new_height), resampling)


def vis_prefix(
    image_id: str,
    method: str,
    tile_score_method: str,
    low_img_size: Optional[int],
    upload_ratio: Optional[float],
    top_k: Optional[int],
) -> str:
    low_part = "na" if low_img_size is None else str(low_img_size)
    if top_k is not None:
        ratio_part = f"topk{top_k}"
    else:
        ratio_part = "na" if upload_ratio is None else str(upload_ratio).replace(".", "p")
    score_part = ""
    if method == "lowres_plus_tiles" and tile_score_method:
        score_part = f"_{tile_score_method}"
    return f"{image_id}_{method}{score_part}_low{low_part}_r{ratio_part}"


def _stable_seed(
    seed: int,
    method: str,
    low_img_size: Optional[int],
    upload_ratio: Optional[float],
    top_k: Optional[int],
    tile_score_method: str = "",
) -> int:
    text = f"{seed}|{method}|{low_img_size}|{upload_ratio}|{top_k}|{tile_score_method}"
    value = 2166136261
    for ch in text:
        value ^= ord(ch)
        value = (value * 16777619) & 0xFFFFFFFF
    return value


def _csv_value(value: object) -> object:
    if isinstance(value, float):
        return f"{value:.6g}"
    return value


def _safe_sort_float(value: object) -> float:
    if value == "" or value is None:
        return -1.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return -1.0


def _first_positive_float(rows: Sequence[Dict[str, object]], field: str) -> float:
    for row in rows:
        value = _safe_sort_float(row.get(field, ""))
        if value > 0.0:
            return value
    return 0.0


def _safe_ratio(value: float, denominator: float) -> float:
    if denominator <= 0.0 or value < 0.0:
        return 0.0
    return value / denominator


def select_legacy_upload_ratio(
    baseline: str,
    upload_ratio_orig_jpeg: float,
    upload_ratio_reencoded_full_jpeg: float,
) -> object:
    if baseline == "original_file":
        return upload_ratio_orig_jpeg
    if baseline == "reencoded_full":
        return upload_ratio_reencoded_full_jpeg
    return ""


def _jsonable(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


if __name__ == "__main__":
    main()
