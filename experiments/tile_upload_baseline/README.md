# VisDrone Tile Upload Baselines

This folder implements runnable baselines for high-resolution tile upload experiments on
VisDrone2019-DET style data.

## Data Layout

The reader expects a DET split folder with:

```text
VisDrone2019-DET-test-dev/
  images/
  annotations/
```

Each annotation row is parsed as:

```text
bbox_left,bbox_top,bbox_width,bbox_height,score,object_category,truncation,occlusion
```

Category `0` ignored regions and invalid categories outside `1..10` are filtered. GT boxes are
converted to clipped `xyxy` coordinates and class ids are kept. The default evaluation mode is
`class_agnostic`, because COCO-pretrained YOLO class ids do not match VisDrone category ids.

`--data-root` may point either to the split folder itself, to a parent directory containing
`VisDrone2019-DET-{split}`, or to a base path such as `data/VisDrone2019-DET` where
`data/VisDrone2019-DET-val` exists.

## Methods

- `full`: upload and detect the original full image.
- `lowres_full`: resize the full image to `--low-img-size`, detect it, and map boxes back.
- `all_tiles`: upload every generated tile, detect per tile, map boxes back, and run global NMS.
- `random`: randomly select top-K tiles by random score.
- `oracle`: score tiles from GT coverage and select top-K.
- `lr_detector`: resize image, run `--low-model`, map low-res predictions back, score tiles, upload selected tiles, detect with `--edge-model`, and run global NMS.
- `lowres_plus_tiles`: A+ strategy. Resize the image, upload the low-resolution full image plus
  selected high-resolution tiles, detect both with `--edge-model`, map all boxes back to the
  original image, and run global NMS. The high-resolution tile scoring strategy is selected by
  `--tile-score-method`.

Tile selection uses `--top-k` if provided. Otherwise it chooses approximately
`--upload-ratios * original_image_area` worth of tiles. TileRecall uses `--gt-cover-mode center`
or `intersection`.

## A+ Tile Score Methods

`--tile-score-method` applies only to `method=lowres_plus_tiles`. `full` and `lowres_full` do not
depend on it and are not rerun for every strategy. The supported strategies are:

- `random`: assign a random score to each tile.
- `detector`: use the existing low-resolution detector-guided score,
  `sum(confidence of low-res predicted boxes intersecting the tile)`.
- `density`: build a detector-derived density heatmap from low-resolution predicted box centers.
  Each center places a Gaussian weighted by confidence. By default `--density-small-weight` uses
  `confidence / sqrt(box_area + eps)` to emphasize small objects; use `--no-density-small-weight`
  to disable it.
- `uncertainty`: score intersecting low-resolution predictions by `conf * (1 - conf)`. The current
  `--uncertainty-mode` implementation is `conf_entropy`.
- `cam_like_density`: the old CAM-like approximation, renamed explicitly. It is still based on the
  detector-density heatmap and does not use gradients.
- `grad_cam`: detection Grad-CAM baseline. It hooks the low-resolution YOLO model feature map,
  computes `target=sum(top-N raw detection confidence scores)` before NMS, backpropagates to the
  hooked feature map, and scores tiles by summing the Grad-CAM heatmap inside each tile. Use
  `--cam-target topk_conf`, `--cam-topk 20`, and `--cam-layer auto/p3/p4/p5`.
- `oracle`: score tiles from GT coverage. This is an upper bound for analysis and should not be
  treated as a deployable online method.

`--cam-layer auto` prefers the P3/stride-8 YOLOv8 feature layer because VisDrone contains many small
objects. The actual hooked layer is written to `cam_layer`; successful Grad-CAM rows write
`cam_backend=grad_cam`. If Grad-CAM fails, the script prints a warning, falls back to detector
density, and writes `cam_backend=detector_density_fallback` and `grad_cam_failed=True`.

For A+, uploaded content is always:

```text
low-resolution full image + selected high-resolution tiles
```

Edge-side fusion is always:

```text
lowres_full detections + tile detections + global NMS
```

`TileRecall` still measures only how many GT objects are covered by selected high-resolution tiles.
For A+, `GlobalCoverage=1.0` because the low-resolution full image is also uploaded, but that does
not mean the selected high-resolution tiles cover every object.

## Evaluation Mode

Use `--eval-mode class_agnostic` for the current tile-selection baseline analysis. In this mode,
predicted boxes and GT boxes are matched only by IoU, without comparing class ids.

Use `--eval-mode class_aware` only when the detector output class ids are aligned with VisDrone
category ids. COCO-pretrained YOLO ids are not aligned with VisDrone, so class-aware evaluation can
make full-image detection look incorrectly close to zero.

## Device Placement

The endpoint and edge detectors can run on different devices:

- `--low-device`: endpoint-side device for low-resolution prediction with `--low-model`.
- `--edge-device`: edge-side device for full-image, low-resolution-full, and tile detection with
  `--edge-model`.
- `--device`: compatibility fallback only if `--edge-device` is explicitly set to `None` in code.

The current default is endpoint CPU plus edge GPU:

```cmd
--low-device cpu ^
--edge-device cuda:0
```

For CPU-only debugging, override the edge device:

```cmd
--low-device cpu ^
--edge-device cpu
```

The default keeps the lightweight low-resolution tile-selection detector on CPU while running the
heavier edge-side detector on CUDA.

## Upload Ratios

The output separates the requested target ratio from the actual uploaded amount:

- `upload_ratio_arg`: target upload ratio passed by the user through `--upload-ratios`.
- `UploadRatio_area`: actual uploaded tile pixel area divided by original image area.
- `OriginalFullJPEGBytes`: average original dataset image file size from `os.path.getsize`.
- `ReencodedFullJPEGBytes`: average size after re-encoding the full original image with
  `--jpeg-quality`.
- `UploadBytes`: average bytes that the method actually uploads.
- `UploadRatio_origJPEG`: `UploadBytes / OriginalFullJPEGBytes`.
- `UploadRatio_reencodedFullJPEG`: `UploadBytes / ReencodedFullJPEGBytes`.
- `UploadRatio_jpeg`: deprecated compatibility field controlled by `--upload-byte-baseline`.
  Use `UploadRatio_origJPEG` and `UploadRatio_reencodedFullJPEG` for analysis.
- `ActualUploadRatio_area`: same value as `UploadRatio_area`, kept as an explicit actual-ratio field.
- `ActualUploadRatio_jpeg`: deprecated compatibility alias for `UploadRatio_jpeg`.
- `Relative_Bytes`: same value as `UploadRatio_reencodedFullJPEG`, because it is relative to the
  full-image upload baseline.
- `AvgFullJPEGBytes`: legacy alias for average original full-image JPEG file bytes.
- `AvgUploadBytes`: average uploaded bytes for the method. For `full`, this equals
  `ReencodedFullJPEGBytes`; for `lowres_full`, this is the low-resolution JPEG byte count; for tiled
  methods, this is the selected tile JPEG byte count. For `lowres_plus_tiles`, this is
  `JPEG_bytes(low-resolution full image) + sum(JPEG_bytes(selected high-resolution tiles))`.

The full-image baseline is normalized to:

- `UploadRatio_area = 1.0`
- `UploadRatio_reencodedFullJPEG = 1.0`
- `TileRecall = 1.0`
- `Relative_mAP = 1.0`
- `Relative_Recall = 1.0`
- `Relative_Bytes = 1.0`

`GlobalCoverage` records whether the uploaded content has full-image context. It is `1.0` for
`full`, `lowres_full`, `all_tiles`, and `lowres_plus_tiles`. For selective high-resolution tile
methods, it is the selected tile union coverage. `TileRecall` is still computed only from selected
high-resolution tiles for `lowres_plus_tiles`; it is not forced to `1.0` just because the low-res
full image is uploaded.

For tiled methods, actual area can be much larger than `upload_ratio_arg` because tile count is
integer and each selected tile has a fixed size. The current default uses `--tile-size 320` and
`--overlap 0.1` for lower upload ratios. With `tile-size=512`, one tile may already be close to
28.6% of an image, so a target such as `--upload-ratios 0.1` cannot be physically reached.

`Relative_mAP` and `Relative_Recall` are computed against the full-image baseline from the same
run:

```text
Relative_mAP = mAP@0.5 / full_mAP@0.5
Relative_Recall = Recall@0.5 / full_Recall@0.5
Relative_Bytes = UploadRatio_reencodedFullJPEG
```

If `full` is not listed in `--methods`, the script still runs it once internally so relative metrics
and `summary_table.csv` have a valid baseline.

`--upload-byte-baseline` controls only the deprecated compatibility fields `UploadRatio_jpeg` and
`ActualUploadRatio_jpeg`:

- `original_file`: compatibility ratio uses `UploadRatio_origJPEG`.
- `reencoded_full`: compatibility ratio uses `UploadRatio_reencodedFullJPEG`.
- `both`: compatibility ratio is left blank; use the explicit fields.

## Timing

`Time_total_s` is compute-only latency and does not include JPEG encoding or communication.
`T_compute_s` and `ComputeTime_s` are explicit aliases for the same value.

`Time_tile_score_s` and `ScoreTime_s` are the average time spent scoring high-resolution tiles
before Top-K selection. This is most useful for comparing `lowres_plus_tiles` strategies.
`Time_cam_s` is the Grad-CAM forward/backward time for `tile_score_method=grad_cam`; it is included
in `T_compute_s`, so `T_e2e_s = T_compute_s + T_encode_s + T_tx_s` remains comparable across
strategies.

`T_encode_s` is JPEG encoding latency:

- `full`: full original image re-encoded with `--jpeg-quality`.
- `lowres_full`: low-resolution full image encoded with `--jpeg-quality`.
- tile methods: selected tile crops encoded with `--jpeg-quality` and summed.
- `lowres_plus_tiles`: low-resolution full image encoding plus selected tile crop encoding.

Use `--bandwidth-mbps` to estimate transmission and end-to-end latency. The script writes one row
per bandwidth value:

```text
T_tx_s = 8 * UploadBytes / (bandwidth_mbps * 1e6)
T_e2e_s = T_compute_s + T_encode_s + T_tx_s
```

Default bandwidths are `2 5 10 20 50` Mbps.

## Run

The commands below are for Windows `cmd.exe` and this repository's current
`dataset/VisDrone2019-DET-test-dev` data.

First enter the project directory:

```cmd
cd /d D:\Program4Paper\Method4Image\Heatmap
```

Current experiment defaults:

```text
--low-img-size 640
--edge-img-size 640
--tile-size 320
--overlap 0.1
--upload-ratios 0.05 0.10 0.20
--conf-thres 0.25
--iou-thres 0.5
--low-model yolov8n.pt
--edge-model yolov8s.pt
--low-device cpu
--edge-device cuda:0
--max-images 200
--vis-num 20
--bandwidth-mbps 2 5 10 20 50
--jpeg-quality 90
--eval-mode class_agnostic
--upload-byte-baseline both
```

For a two-image debug run, explicitly add `--max-images 2`.

With these defaults, the A+ Grad-CAM strategy comparison can be launched with:

```cmd
D:\Program4Python\anaconda\envs\pytorch\python.exe -B experiments\tile_upload_baseline\run_tile_exp.py ^
  --data-root dataset ^
  --split test-dev ^
  --methods full lowres_full lowres_plus_tiles ^
  --tile-score-method random detector uncertainty density grad_cam oracle ^
  --cam-target topk_conf ^
  --cam-topk 20 ^
  --cam-layer auto ^
  --output-dir outputs\tile_exp_strategy_gradcam
```

CPU debug run:

```cmd
D:\Program4Python\anaconda\envs\pytorch\python.exe -B experiments\tile_upload_baseline\run_tile_exp.py ^
  --data-root dataset ^
  --split test-dev ^
  --methods oracle lr_detector random all_tiles ^
  --low-img-size 320 ^
  --tile-size 512 ^
  --overlap 0.2 ^
  --upload-ratios 0.2 ^
  --jpeg-quality 90 ^
  --upload-byte-baseline both ^
  --bandwidth-mbps 2 5 10 20 50 ^
  --eval-mode class_agnostic ^
  --max-images 10 ^
  --vis-num 5 ^
  --low-device cpu ^
  --edge-device cpu ^
  --output-dir outputs\tile_exp
```

All-baseline CPU smoke run:

```cmd
D:\Program4Python\anaconda\envs\pytorch\python.exe -B experiments\tile_upload_baseline\run_tile_exp.py ^
  --data-root dataset ^
  --split test-dev ^
  --methods full lowres_full all_tiles random oracle lr_detector ^
  --low-img-size 320 ^
  --edge-img-size 640 ^
  --tile-size 512 ^
  --overlap 0.2 ^
  --upload-ratios 0.2 ^
  --jpeg-quality 90 ^
  --upload-byte-baseline both ^
  --bandwidth-mbps 2 5 10 20 50 ^
  --eval-mode class_agnostic ^
  --max-images 20 ^
  --vis-num 5 ^
  --low-device cpu ^
  --edge-device cpu ^
  --output-dir outputs\tile_exp_all
```

Full experiment example on the current `test-dev` data:

```cmd
D:\Program4Python\anaconda\envs\pytorch\python.exe -B experiments\tile_upload_baseline\run_tile_exp.py ^
  --data-root dataset ^
  --split test-dev ^
  --methods full lowres_full all_tiles random oracle lr_detector ^
  --low-model yolov8n.pt ^
  --edge-model yolov8s.pt ^
  --low-img-size 320 416 640 ^
  --edge-img-size 640 ^
  --tile-size 512 ^
  --overlap 0.2 ^
  --upload-ratios 0.1 0.2 0.3 0.5 ^
  --jpeg-quality 90 ^
  --upload-byte-baseline both ^
  --bandwidth-mbps 2 5 10 20 50 ^
  --conf-thres 0.25 ^
  --iou-thres 0.5 ^
  --eval-mode class_agnostic ^
  --low-device cpu ^
  --edge-device cuda:0 ^
  --max-images 200 ^
  --vis-num 20 ^
  --output-dir outputs\tile_exp
```

Lower-upload experiment example:

```cmd
D:\Program4Python\anaconda\envs\pytorch\python.exe -B experiments\tile_upload_baseline\run_tile_exp.py ^
  --data-root dataset ^
  --split test-dev ^
  --methods random oracle lr_detector ^
  --low-model yolov8n.pt ^
  --edge-model yolov8s.pt ^
  --low-img-size 320 ^
  --edge-img-size 640 ^
  --tile-size 256 ^
  --overlap 0.0 ^
  --upload-ratios 0.1 0.2 ^
  --jpeg-quality 90 ^
  --upload-byte-baseline both ^
  --bandwidth-mbps 2 5 10 20 50 ^
  --conf-thres 0.25 ^
  --iou-thres 0.5 ^
  --eval-mode class_agnostic ^
  --low-device cpu ^
  --edge-device cuda:0 ^
  --max-images 50 ^
  --vis-num 10 ^
  --output-dir outputs\tile_exp_256
```

A+ strategy comparison example:

```cmd
D:\Program4Python\anaconda\envs\pytorch\python.exe -B experiments\tile_upload_baseline\run_tile_exp.py ^
  --data-root dataset ^
  --split test-dev ^
  --methods full lowres_full lowres_plus_tiles ^
  --tile-score-method random detector uncertainty density grad_cam oracle ^
  --low-model yolov8n.pt ^
  --edge-model yolov8s.pt ^
  --low-img-size 640 ^
  --edge-img-size 640 ^
  --tile-size 320 ^
  --overlap 0.1 ^
  --upload-ratios 0.05 0.10 0.20 ^
  --jpeg-quality 90 ^
  --upload-byte-baseline both ^
  --bandwidth-mbps 2 5 10 20 50 ^
  --conf-thres 0.25 ^
  --iou-thres 0.5 ^
  --eval-mode class_agnostic ^
  --cam-target topk_conf ^
  --cam-topk 20 ^
  --cam-layer auto ^
  --device cuda:0 ^
  --max-images 200 ^
  --vis-num 20 ^
  --output-dir outputs\tile_exp_strategy_gradcam
```

CPU quick check for all A+ scoring strategies:

```cmd
D:\Program4Python\anaconda\envs\pytorch\python.exe -B experiments\tile_upload_baseline\run_tile_exp.py ^
  --data-root dataset ^
  --split test-dev ^
  --methods full lowres_full lowres_plus_tiles ^
  --tile-score-method random detector uncertainty density grad_cam oracle ^
  --low-img-size 320 ^
  --edge-img-size 640 ^
  --tile-size 320 ^
  --overlap 0.1 ^
  --upload-ratios 0.10 ^
  --jpeg-quality 90 ^
  --upload-byte-baseline both ^
  --bandwidth-mbps 10 ^
  --conf-thres 0.25 ^
  --iou-thres 0.5 ^
  --eval-mode class_agnostic ^
  --cam-target topk_conf ^
  --cam-topk 20 ^
  --cam-layer auto ^
  --low-device cpu ^
  --edge-device cpu ^
  --max-images 10 ^
  --vis-num 2 ^
  --output-dir outputs\tile_exp_strategy_debug
```

## Plotting Main Figures

Generate the three main paper figures from an existing `summary_table.csv` without rerunning
detection:

```cmd
D:\Program4Python\anaconda\envs\pytorch\python.exe experiments\tile_upload_baseline\plot_main_figures.py ^
  --input outputs\tile_exp_main_A\summary_table.csv ^
  --output-dir outputs\tile_exp_main_A\figures ^
  --primary-tile-score-method detector
```

The script also looks for `results.csv` next to the input file. If `summary_table.csv` does not yet
contain `AP-small@0.5` and `SmallRecall@0.5`, it copies those fields from `results.csv` and
overwrites `summary_table.csv` with the enriched table. When `lowres_plus_tiles` contains multiple
strategies, `--primary-tile-score-method` selects which strategy is used as the A+ representative
in the main figures and `main_result_table.csv`.

Outputs:

- `fig1_bytes_vs_relative_map.png`: relative upload bytes versus relative mAP.
- `fig2_bytes_vs_smallrecall.png`: relative upload bytes versus `SmallRecall@0.5`.
- `fig3_bandwidth_vs_relative_e2e.png`: bandwidth versus end-to-end latency normalized by `full`,
  including the configured A+ rows when present.
- `fig1_plot_data.csv`, `fig2_plot_data.csv`, and `fig3_plot_data.csv`: exact rows used for each
  figure.
- `main_result_table.csv`: compact paper-table draft with bytes, accuracy, small-object metrics,
  TileRecall, and relative end-to-end latency.

## Outputs

- `outputs/tile_exp/results.csv`: one row per requested method/low-img-size/upload-ratio/bandwidth grid entry. Static baselines are cached internally and duplicated across irrelevant grid columns for easy comparison. For A+, `tile_score_method` identifies the selected tile scoring strategy.
- `outputs/tile_exp/summary_table.csv`: concise table for `full`, `lowres_full`, `random`, `oracle`, `lr_detector`, and `lowres_plus_tiles` with actual upload ratio, relative mAP/recall/bytes, TileRecall, GlobalCoverage, detection recall, mAP, AP-small, SmallRecall, compute time, CAM time, tile-score time, transmission time, and end-to-end time. The `full` row uses `low_img_size=-1` and `upload_ratio_arg=1.0`; `lowres_full` leaves `upload_ratio_arg` blank because it does not use tile upload ratios. For `lowres_plus_tiles`, each requested `tile_score_method` has separate rows. Grad-CAM rows include `cam_backend`, `cam_layer`, `cam_target`, `cam_topk`, and `grad_cam_failed`.
- `outputs/tile_exp/summary.json`: arguments, detector availability, and all result rows.
- `outputs/tile_exp/vis/`: per-image visualization files:
  - `_grid.jpg`: all tile grid
  - `_selected.jpg`: selected tiles
  - `_gt.jpg`: GT boxes
  - `_pred.jpg`: final predictions
  - `_lr_pred.jpg`: mapped low-resolution predictions for `lr_detector`
- `outputs/tile_exp/vis/grad_cam/`: Grad-CAM-specific visualizations for `tile_score_method=grad_cam`:
  - `_lowres_grad_cam_overlay.jpg`: low-resolution image with Grad-CAM heatmap overlay
  - `_selected_tiles.jpg`: original image with selected high-resolution tiles
  - `_heatmap_low.npy`: raw low-resolution Grad-CAM heatmap

## Dependencies

The code uses `Pillow` and `numpy` for I/O, geometry, visualization, and metrics. It prefers
`ultralytics` for YOLO inference. If `ultralytics` or model weights are unavailable, detector calls
fall back to empty predictions so tile generation, selection, coordinate mapping, NMS, metrics, CSV,
JSON, and visualization can still be smoke-tested. Use `--strict-detector` to fail instead.

For COCO-pretrained YOLO quick checks, keep the default `--eval-mode class_agnostic` because
VisDrone category ids do not match COCO category ids. `--class-agnostic-metrics` is still accepted
as a deprecated compatibility alias.
