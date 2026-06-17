from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


SMALL_METRIC_FIELDS = ["AP-small@0.5", "SmallRecall@0.5"]
MAIN_RATIOS = [0.05, 0.10, 0.20, 0.30]
MAIN_RESULT_FIELDS = [
    "method",
    "tile_score_method",
    "cam_backend",
    "cam_layer",
    "upload_ratio_arg",
    "bandwidth_mbps",
    "Relative_Bytes",
    "Relative_mAP",
    "Relative_Recall",
    "AP-small@0.5",
    "SmallRecall@0.5",
    "TileRecall",
    "GlobalCoverage",
    "T_e2e_s",
    "Relative_E2E",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot main figures for tile upload baselines.")
    parser.add_argument(
        "--input",
        default="outputs/tile_exp_main_A/summary_table.csv",
        help="Path to summary_table.csv.",
    )
    parser.add_argument(
        "--results",
        default=None,
        help="Optional path to results.csv. Defaults to results.csv next to --input.",
    )
    parser.add_argument(
        "--output-dir",
        default="outputs/tile_exp_main_A/figures",
        help="Directory for figures and plot-data CSV files.",
    )
    parser.add_argument("--bandwidth", type=float, default=10.0)
    parser.add_argument("--primary-low-img-size", type=float, default=640.0)
    parser.add_argument("--primary-tile-score-method", default="detector")
    parser.add_argument("--save-pdf", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    summary_path = Path(args.input)
    results_path = Path(args.results) if args.results else summary_path.with_name("results.csv")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows, fieldnames = ensure_small_metrics(summary_path, results_path)
    rows = add_relative_e2e(rows)

    plot_fig1(
        rows,
        output_dir,
        args.bandwidth,
        args.primary_low_img_size,
        args.primary_tile_score_method,
        args.save_pdf,
    )
    plot_fig2(
        rows,
        output_dir,
        args.bandwidth,
        args.primary_low_img_size,
        args.primary_tile_score_method,
        args.save_pdf,
    )
    plot_fig3(rows, output_dir, args.primary_low_img_size, args.primary_tile_score_method, args.save_pdf)
    write_main_result_table(rows, output_dir, args.bandwidth, args.primary_low_img_size, args.primary_tile_score_method)

    print(f"[INFO] Updated {summary_path}")
    print(f"[INFO] Wrote figures and plot data under {output_dir}")


def ensure_small_metrics(summary_path: Path, results_path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    rows, fieldnames = read_csv(summary_path)
    missing = [field for field in SMALL_METRIC_FIELDS if field not in fieldnames]
    if not missing:
        return rows, fieldnames

    if not results_path.exists():
        raise FileNotFoundError(
            f"{summary_path} is missing {missing}, and {results_path} was not found for enrichment."
        )

    result_rows, _ = read_csv(results_path)
    result_index = build_results_index(result_rows)

    for row in rows:
        source = find_matching_result(row, result_index)
        for field in SMALL_METRIC_FIELDS:
            row[field] = source.get(field, "") if source else ""

    fieldnames = insert_after(fieldnames, "mAP@0.5", missing)
    write_csv(summary_path, rows, fieldnames)
    return rows, fieldnames


def build_results_index(rows: Sequence[Dict[str, str]]) -> Dict[Tuple[str, str, str, str, str], Dict[str, str]]:
    index: Dict[Tuple[str, str, str, str, str], Dict[str, str]] = {}
    for row in rows:
        method = row.get("method", "")
        bandwidth = norm_number(row.get("bandwidth_mbps", ""))
        low = norm_number(row.get("low_img_size", ""))
        ratio = norm_number(row.get("upload_ratio_arg", ""))
        score = row.get("tile_score_method", "")

        keys: List[Tuple[str, str, str, str, str]] = []
        if method == "full":
            keys.append((method, "*", "*", bandwidth, "*"))
            keys.append((method, "*", "*", "*", "*"))
        elif method == "lowres_full":
            keys.append((method, low, "*", bandwidth, "*"))
            keys.append((method, low, "*", "*", "*"))
        else:
            keys.append((method, low, ratio, bandwidth, score))
            keys.append((method, low, ratio, bandwidth, "*"))
            keys.append((method, low, ratio, "*", score))
            keys.append((method, low, ratio, "*", "*"))

        for key in keys:
            index.setdefault(key, row)
    return index


def find_matching_result(
    summary_row: Dict[str, str],
    result_index: Dict[Tuple[str, str, str, str, str], Dict[str, str]],
) -> Optional[Dict[str, str]]:
    method = summary_row.get("method", "")
    bandwidth = norm_number(summary_row.get("bandwidth_mbps", ""))
    low = norm_number(summary_row.get("low_img_size", ""))
    ratio = norm_number(summary_row.get("upload_ratio_arg", ""))
    score = summary_row.get("tile_score_method", "")

    if method == "full":
        keys = [(method, "*", "*", bandwidth, "*"), (method, "*", "*", "*", "*")]
    elif method == "lowres_full":
        keys = [(method, low, "*", bandwidth, "*"), (method, low, "*", "*", "*")]
    else:
        keys = [
            (method, low, ratio, bandwidth, score),
            (method, low, ratio, bandwidth, "*"),
            (method, low, ratio, "*", score),
            (method, low, ratio, "*", "*"),
        ]

    for key in keys:
        if key in result_index:
            return result_index[key]
    return None


def plot_fig1(
    rows: Sequence[Dict[str, str]],
    output_dir: Path,
    bandwidth: float,
    primary_low: float,
    primary_tile_score: str,
    save_pdf: bool,
) -> None:
    plot_rows = filter_bandwidth(rows, bandwidth)
    fig_rows: List[Dict[str, str]] = []

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    full = first_row(plot_rows, "full")
    if full:
        point = plot_point(full, "full", 1.0, 1.0)
        fig_rows.append(point)
        ax.scatter([1.0], [1.0], marker="*", s=90, label="full")

    lowres_rows = prefer_low([r for r in plot_rows if r.get("method") == "lowres_full"], primary_low)
    lowres = first_unique(lowres_rows, ["method", "low_img_size", "bandwidth_mbps"])
    if lowres:
        x = metric_value(lowres, ["Relative_Bytes", "UploadRatio_reencodedFullJPEG"])
        y = metric_value(lowres, ["Relative_mAP", "mAP@0.5"])
        if x is not None and y is not None:
            fig_rows.append(plot_point(lowres, "lowres_full", x, y))
            ax.scatter([x], [y], marker="s", s=55, label="lowres_full")

    for method in ["lr_detector", "lowres_plus_tiles", "oracle"]:
        method_rows = [r for r in plot_rows if r.get("method") == method]
        if method in {"lr_detector", "lowres_plus_tiles"}:
            method_rows = prefer_low(method_rows, primary_low)
        if method == "lowres_plus_tiles":
            method_rows = prefer_tile_score(method_rows, primary_tile_score)
        method_rows = rows_for_ratios(method_rows, MAIN_RATIOS)
        points = points_from_rows(method_rows, "Relative_Bytes", "Relative_mAP")
        if not points:
            points = points_from_rows(method_rows, "UploadRatio_reencodedFullJPEG", "mAP@0.5")
        if not points:
            continue
        xs, ys = zip(*[(p[0], p[1]) for p in points])
        ax.plot(xs, ys, marker="o", label=method)
        for x, y, row in points:
            fig_rows.append(plot_point(row, method, x, y))
            if method in {"lr_detector", "lowres_plus_tiles"} and ratio_in(row, [0.20, 0.30]):
                ax.annotate(format_ratio(row.get("upload_ratio_arg", "")), (x, y), xytext=(4, 4), textcoords="offset points")

    ax.set_xlabel("Relative_Bytes")
    ax.set_ylabel("Relative_mAP")
    ax.set_title("Upload Bytes vs Relative mAP")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, output_dir / "fig1_bytes_vs_relative_map.png", save_pdf)
    plt.close(fig)

    write_plot_data(output_dir / "fig1_plot_data.csv", fig_rows)


def plot_fig2(
    rows: Sequence[Dict[str, str]],
    output_dir: Path,
    bandwidth: float,
    primary_low: float,
    primary_tile_score: str,
    save_pdf: bool,
) -> None:
    plot_rows = filter_bandwidth(rows, bandwidth)
    fig_rows: List[Dict[str, str]] = []

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    full = first_row(plot_rows, "full")
    if full:
        x = metric_value(full, ["Relative_Bytes", "UploadRatio_reencodedFullJPEG"])
        y = metric_value(full, ["SmallRecall@0.5"])
        if x is not None and y is not None:
            fig_rows.append(plot_point(full, "full", x, y))
            ax.scatter([x], [y], marker="*", s=90, label="full")

    lowres_rows = prefer_low([r for r in plot_rows if r.get("method") == "lowres_full"], primary_low)
    lowres = first_unique(lowres_rows, ["method", "low_img_size", "bandwidth_mbps"])
    if lowres:
        x = metric_value(lowres, ["Relative_Bytes", "UploadRatio_reencodedFullJPEG"])
        y = metric_value(lowres, ["SmallRecall@0.5"])
        if x is not None and y is not None:
            fig_rows.append(plot_point(lowres, "lowres_full", x, y))
            ax.scatter([x], [y], marker="s", s=55, label="lowres_full")

    for method in ["lr_detector", "lowres_plus_tiles", "oracle"]:
        method_rows = [r for r in plot_rows if r.get("method") == method]
        if method in {"lr_detector", "lowres_plus_tiles"}:
            method_rows = prefer_low(method_rows, primary_low)
        if method == "lowres_plus_tiles":
            method_rows = prefer_tile_score(method_rows, primary_tile_score)
        method_rows = rows_for_ratios(method_rows, MAIN_RATIOS)
        points = points_from_rows(method_rows, "Relative_Bytes", "SmallRecall@0.5")
        if not points:
            points = points_from_rows(method_rows, "UploadRatio_reencodedFullJPEG", "SmallRecall@0.5")
        if not points:
            continue
        xs, ys = zip(*[(p[0], p[1]) for p in points])
        ax.plot(xs, ys, marker="o", label=method)
        for x, y, row in points:
            fig_rows.append(plot_point(row, method, x, y))
            if method in {"lr_detector", "lowres_plus_tiles"} and ratio_in(row, [0.20, 0.30]):
                ax.annotate(format_ratio(row.get("upload_ratio_arg", "")), (x, y), xytext=(4, 4), textcoords="offset points")

    ax.set_xlabel("Relative_Bytes")
    ax.set_ylabel("SmallRecall@0.5")
    ax.set_title("Upload Bytes vs Small-Object Recall")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, output_dir / "fig2_bytes_vs_smallrecall.png", save_pdf)
    plt.close(fig)

    write_plot_data(output_dir / "fig2_plot_data.csv", fig_rows)


def plot_fig3(
    rows: Sequence[Dict[str, str]],
    output_dir: Path,
    primary_low: float,
    primary_tile_score: str,
    save_pdf: bool,
) -> None:
    fig_rows: List[Dict[str, str]] = []
    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    series_specs = [
        ("full", "full", None),
        ("lowres_full", "lowres_full", None),
        ("lr_detector (0.20)", "lr_detector", 0.20),
        ("lr_detector (0.30)", "lr_detector", 0.30),
        ("lowres_plus_tiles (0.05)", "lowres_plus_tiles", 0.05),
        ("lowres_plus_tiles (0.10)", "lowres_plus_tiles", 0.10),
        ("lowres_plus_tiles (0.20)", "lowres_plus_tiles", 0.20),
    ]

    for label, method, ratio in series_specs:
        method_rows = [r for r in rows if r.get("method") == method]
        if method in {"lowres_full", "lr_detector", "lowres_plus_tiles"}:
            method_rows = prefer_low(method_rows, primary_low)
        if method == "lowres_plus_tiles":
            method_rows = prefer_tile_score(method_rows, primary_tile_score)
        if ratio is not None:
            method_rows = [r for r in method_rows if same_float(to_float(r.get("upload_ratio_arg", "")), ratio)]
        method_rows = unique_rows(method_rows, ["method", "low_img_size", "upload_ratio_arg", "bandwidth_mbps"])
        points: List[Tuple[float, float, Dict[str, str]]] = []
        for row in method_rows:
            bandwidth = to_float(row.get("bandwidth_mbps", ""))
            relative = to_float(row.get("Relative_E2E", ""))
            if bandwidth is None or relative is None:
                continue
            points.append((bandwidth, relative, row))
        points.sort(key=lambda item: item[0])
        if not points:
            continue
        xs, ys = zip(*[(p[0], p[1]) for p in points])
        ax.plot(xs, ys, marker="o", label=label)
        for x, y, row in points:
            fig_rows.append(plot_point(row, label, x, y))

    ax.set_xlabel("bandwidth_mbps")
    ax.set_ylabel("Relative_E2E")
    ax.set_title("Bandwidth vs End-to-End Latency")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    save_figure(fig, output_dir / "fig3_bandwidth_vs_relative_e2e.png", save_pdf)
    plt.close(fig)

    write_plot_data(output_dir / "fig3_plot_data.csv", fig_rows)


def write_main_result_table(
    rows: Sequence[Dict[str, str]],
    output_dir: Path,
    bandwidth: float,
    primary_low: float,
    primary_tile_score: str,
) -> None:
    rows_at_bw = filter_bandwidth(rows, bandwidth)
    selected: List[Dict[str, str]] = []

    full = first_row(rows_at_bw, "full")
    if full:
        selected.append(full)

    lowres_rows = prefer_low([r for r in rows_at_bw if r.get("method") == "lowres_full"], primary_low)
    lowres = first_unique(lowres_rows, ["method", "low_img_size", "bandwidth_mbps"])
    if lowres:
        selected.append(lowres)

    lr_rows = prefer_low([r for r in rows_at_bw if r.get("method") == "lr_detector"], primary_low)
    for ratio in [0.20, 0.30]:
        row = first_ratio_row(lr_rows, ratio)
        if row:
            selected.append(row)

    plus_rows = prefer_low([r for r in rows_at_bw if r.get("method") == "lowres_plus_tiles"], primary_low)
    plus_rows = prefer_tile_score(plus_rows, primary_tile_score)
    for ratio in MAIN_RATIOS:
        row = first_ratio_row(plus_rows, ratio)
        if row:
            selected.append(row)

    oracle = first_ratio_row([r for r in rows_at_bw if r.get("method") == "oracle"], 0.20)
    if oracle:
        selected.append(oracle)

    table_rows: List[Dict[str, str]] = []
    for row in selected:
        table_rows.append({field: row.get(field, "") for field in MAIN_RESULT_FIELDS})

    write_csv(output_dir / "main_result_table.csv", table_rows, MAIN_RESULT_FIELDS)


def add_relative_e2e(rows: Sequence[Dict[str, str]]) -> List[Dict[str, str]]:
    full_by_bandwidth: Dict[str, float] = {}
    for row in rows:
        if row.get("method") != "full":
            continue
        bandwidth = norm_number(row.get("bandwidth_mbps", ""))
        e2e = to_float(row.get("T_e2e_s", ""))
        if bandwidth and e2e and e2e > 0:
            full_by_bandwidth.setdefault(bandwidth, e2e)

    out: List[Dict[str, str]] = []
    for row in rows:
        new_row = dict(row)
        if not new_row.get("Relative_E2E"):
            bandwidth = norm_number(new_row.get("bandwidth_mbps", ""))
            e2e = to_float(new_row.get("T_e2e_s", ""))
            base = full_by_bandwidth.get(bandwidth)
            if e2e is not None and base and base > 0:
                new_row["Relative_E2E"] = format_number(e2e / base)
            else:
                new_row["Relative_E2E"] = ""
        out.append(new_row)
    return out


def filter_bandwidth(rows: Sequence[Dict[str, str]], bandwidth: float) -> List[Dict[str, str]]:
    exact = [r for r in rows if same_float(to_float(r.get("bandwidth_mbps", "")), bandwidth)]
    return exact if exact else list(rows)


def prefer_low(rows: Sequence[Dict[str, str]], primary_low: float) -> List[Dict[str, str]]:
    exact = [r for r in rows if same_float(to_float(r.get("low_img_size", "")), primary_low)]
    return exact if exact else list(rows)


def prefer_tile_score(rows: Sequence[Dict[str, str]], primary_score: str) -> List[Dict[str, str]]:
    if not rows:
        return []
    if not any(r.get("tile_score_method", "") for r in rows):
        return list(rows)
    exact = [r for r in rows if r.get("tile_score_method", "") == primary_score]
    return exact if exact else list(rows)


def rows_for_ratios(rows: Sequence[Dict[str, str]], ratios: Sequence[float]) -> List[Dict[str, str]]:
    out: List[Dict[str, str]] = []
    for ratio in ratios:
        row = first_ratio_row(rows, ratio)
        if row:
            out.append(row)
    return out


def first_row(rows: Sequence[Dict[str, str]], method: str) -> Optional[Dict[str, str]]:
    for row in rows:
        if row.get("method") == method:
            return row
    return None


def first_ratio_row(rows: Sequence[Dict[str, str]], ratio: float) -> Optional[Dict[str, str]]:
    for row in rows:
        if same_float(to_float(row.get("upload_ratio_arg", "")), ratio):
            return row
    return None


def first_unique(rows: Sequence[Dict[str, str]], key_fields: Sequence[str]) -> Optional[Dict[str, str]]:
    unique = unique_rows(rows, key_fields)
    return unique[0] if unique else None


def unique_rows(rows: Sequence[Dict[str, str]], key_fields: Sequence[str]) -> List[Dict[str, str]]:
    seen = set()
    out: List[Dict[str, str]] = []
    for row in rows:
        key = tuple(norm_number(row.get(field, "")) or row.get(field, "") for field in key_fields)
        if key in seen:
            continue
        seen.add(key)
        out.append(row)
    return out


def points_from_rows(
    rows: Sequence[Dict[str, str]],
    x_field: str,
    y_field: str,
) -> List[Tuple[float, float, Dict[str, str]]]:
    points: List[Tuple[float, float, Dict[str, str]]] = []
    for row in rows:
        x = to_float(row.get(x_field, ""))
        y = to_float(row.get(y_field, ""))
        if x is None or y is None:
            continue
        points.append((x, y, row))
    points.sort(key=lambda item: (to_float(item[2].get("upload_ratio_arg", "")) or -1.0, item[0]))
    return points


def metric_value(row: Dict[str, str], fields: Sequence[str]) -> Optional[float]:
    for field in fields:
        value = to_float(row.get(field, ""))
        if value is not None:
            return value
    return None


def plot_point(row: Dict[str, str], series: str, x: float, y: float) -> Dict[str, str]:
    out = dict(row)
    out["series"] = series
    out["plot_x"] = format_number(x)
    out["plot_y"] = format_number(y)
    return out


def ratio_in(row: Dict[str, str], ratios: Sequence[float]) -> bool:
    value = to_float(row.get("upload_ratio_arg", ""))
    return any(same_float(value, ratio) for ratio in ratios)


def save_figure(fig: plt.Figure, png_path: Path, save_pdf: bool) -> None:
    fig.savefig(png_path, dpi=300)
    if save_pdf:
        fig.savefig(png_path.with_suffix(".pdf"))


def write_plot_data(path: Path, rows: Sequence[Dict[str, str]]) -> None:
    base_fields = ["series", "plot_x", "plot_y"]
    fieldnames: List[str] = []
    for field in base_fields:
        if field not in fieldnames:
            fieldnames.append(field)
    for row in rows:
        for field in row.keys():
            if field not in fieldnames:
                fieldnames.append(field)
    write_csv(path, rows, fieldnames)


def insert_after(fieldnames: Sequence[str], anchor: str, new_fields: Sequence[str]) -> List[str]:
    out = [field for field in fieldnames if field not in new_fields]
    insert_at = out.index(anchor) + 1 if anchor in out else len(out)
    for offset, field in enumerate(new_fields):
        out.insert(insert_at + offset, field)
    return out


def read_csv(path: Path) -> Tuple[List[Dict[str, str]], List[str]]:
    with path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        rows = [dict(row) for row in reader]
        return rows, list(reader.fieldnames or [])


def write_csv(path: Path, rows: Sequence[Dict[str, str]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, "") for field in fieldnames})


def to_float(value: object) -> Optional[float]:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        out = float(text)
    except ValueError:
        return None
    if not math.isfinite(out):
        return None
    return out


def same_float(value: Optional[float], target: float, tol: float = 1e-6) -> bool:
    return value is not None and abs(value - target) <= tol


def norm_number(value: object) -> str:
    number = to_float(value)
    if number is None:
        return ""
    return format_number(number)


def format_number(value: float) -> str:
    return f"{float(value):.10g}"


def format_ratio(value: object) -> str:
    number = to_float(value)
    return f"{number:.2f}" if number is not None else str(value)


if __name__ == "__main__":
    main()
