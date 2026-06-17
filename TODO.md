请在现有 lowres_plus_tiles/A+ 框架上扩展端侧上传策略，不要改变主实验流程。

目标：
将 high-res tile 选择方式抽象为 tile_score_method，使 A+ 支持以下策略：
- random
- cam
- detector
- density
- uncertainty
- oracle

统一上传内容：
low-res full image + selected high-res tiles

统一边缘端融合：
lowres_full detections + tile detections + global NMS

请尽量复用已有 lowres_plus_tiles 代码，不要复制大量重复逻辑。

新增命令行参数：
--tile-score-method random detector density uncertainty cam oracle

当 method=lowres_plus_tiles 时，根据 --tile-score-method 决定 selected tiles 的打分方式。

具体打分方式：

1. random
score(tile) = random number

2. detector
使用现有 detector-guided 逻辑：
score(tile) = sum confidence of low-res predicted boxes intersecting tile

3. density
基于低分辨率检测器预测框生成 density heatmap。
对每个预测框中心放置 Gaussian，权重为 confidence。
可选小目标权重：
weight = confidence / sqrt(box_area + eps)
tile score = sum density values inside tile

新增参数：
--density-small-weight
默认 True

4. uncertainty
基于低分辨率检测器预测框置信度定义 uncertainty。
第一版使用：
uncertainty = conf * (1 - conf)
tile score = sum uncertainty of predicted boxes intersecting tile
也可以使用：
score = sum(conf * (1 - conf) * small_weight)

新增参数：
--uncertainty-mode conf_entropy
先只实现 conf_entropy。

5. cam
基于 low_model 或 edge_model 的 feature activation / CAM heatmap 选择区域。
如果 Grad-CAM 实现复杂，第一版可以先使用 feature activation map：
- 从低分辨率检测模型的最后一个 backbone/neck feature 获取 activation；
- 对通道求均值或 L2 norm 得到 heatmap；
- 上采样到原图尺度；
- tile score = sum heatmap values inside tile。
如果无法稳定 hook YOLO feature，请先提供 fallback：
使用 low-res prediction heatmap 或 detector density heatmap，并在 README 中说明 CAM 当前为 activation-based CAM approximation。

6. oracle
使用 GT 计算 tile score：
score(tile) = number or weighted number of GT boxes covered by tile
仅作为上限，不用于真实在线。

输出：
summary_table.csv 中新增字段：
- tile_score_method
- ScoreTime_s 或 Time_tile_score_s

对于每个策略，输出现有所有指标：
- Relative_Bytes
- Relative_mAP
- Relative_Recall
- AP-small@0.5
- SmallRecall@0.5
- TileRecall
- T_compute_s
- T_encode_s
- T_tx_s
- T_e2e_s
- Relative_E2E

主实验命令示例：
python.exe -B experiments\tile_upload_baseline\run_tile_exp.py ^
  --data-root dataset ^
  --split test-dev ^
  --methods full lowres_full lowres_plus_tiles ^
  --tile-score-method random detector density uncertainty cam oracle ^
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
  --device cuda:0 ^
  --max-images 200 ^
  --vis-num 20 ^
  --output-dir outputs\tile_exp_strategy_compare

请注意：
1. Full image 和 lowres_full 不依赖 tile_score_method，不要重复无意义运行。
2. lowres_plus_tiles 需要对每个 tile_score_method 和 upload_ratio_arg 运行。
3. oracle 只用于上限分析。
4. CAM 如果实现不稳定，不要让整个实验崩溃；给出明确 warning 并 fallback。