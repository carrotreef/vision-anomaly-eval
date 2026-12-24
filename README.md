# Vision Anomaly Eval

**Evaluate an anomaly detector before shipping it.** Compare image-level and pixel-level anomaly scores without loading the detector or its training data. Freeze the threshold on normal calibration samples, audit split leakage, report per-category errors and region-level localization, compare matched model releases with grouped uncertainty, and enforce acceptance criteria in CI.

**Python 3.10+ · Zero runtime dependencies · CPU only · JSONL / CSV · AUPRO@0.30**

[中文快速开始](#中文快速开始) · [Input format](#input-format) · [License](LICENSE)

## Quick start

Clone and run from the repository root. No installation or model download is needed:

```sh
python -m vision_anomaly_eval demo demo.jsonl
python -m vision_anomaly_eval evaluate demo.jsonl --require-groups --target-fpr 0.05 --json report.json --csv report.csv
```

The first command generates deterministic **synthetic scores**, not images or detector predictions. The second creates a machine-readable report and a compact metrics table. See [the example report](examples/demo-report.json).

Optional console command installation (setuptools ≥77 is needed for building):

```sh
python -m pip install .
vision-anomaly-eval --help
```

### A pipeline acceptance gate

Run the following on a fixed, independently labeled test set produced by your own detector:

```sh
vision-anomaly-eval evaluate detector-scores.jsonl --require-groups --target-fpr 0.05 --min-image-auroc 0.9 --min-image-ap 0.8 --min-image-recall 0.9 --max-test-fpr 0.08 --max-test-fn 3 --json report.json
```

If aligned test masks and score maps are available, add `--min-pixel-aupro 0.8 --connectivity 8` to enforce a localization gate. The AUPRO gate fails if localization is undefined or maps are missing. Select acceptance criteria before looking at the test results. Exit code **0** means all enabled checks passed, **1** means a metric gate failed (the report is still written), and **2** means an input or I/O error. Without configured gates, a valid run returns 0, with `gates.configured=false` and `gates.pass=null` (report schema v2). Recall and FN gates use the frozen image threshold. If the test set has no anomalous images, the recall/AP/FN gates fail instead of treating absent defects as successful detection.

### Compare two model releases

Use the original score files, not independently generated reports:

```sh
vision-anomaly-eval evaluate candidate.jsonl --baseline-scores baseline.jsonl --bootstrap-resamples 1000 --bootstrap-seed 42 --max-category-auroc-drop 0.02 --run-tag candidate-v3 --json comparison.json --csv comparison.csv
```

- Train, calibration and test IDs must match exactly, including labels, categories and groups when present. Test mask availability, native shapes and GT values must match. Record order and model predictions may differ. Each model derives its own image cutoff from the same normal calibration samples and the same target FPR. The test set never sets either cutoff.
- `comparison` gives candidate-minus-baseline deltas for image AUROC/AP and frozen-threshold confusion metrics, pixel AUROC/AP/AUPRO (same connectivity), categories, and their macro summaries. Missing or undefined metrics produce `null`, never fabricated zeros. Pixel operating-point deltas are excluded because pixel cutoffs must be model-specific. The CSV includes delta rows; JSON also includes baseline calibration and uncertainty. Positive FPR/FN deltas are worse.
- `--max-category-auroc-drop` measures the largest nonnegative reduction in single-category image AUROC. The gate fails when categories are absent or any category has undefined AUROC; the report shows defined-category counts.
- Grouped paired bootstrap draws G test groups with replacement, where G is the number of distinct test group IDs. All views from a drawn group appear together, with identical draws for candidate and baseline. Percentile 95% CIs (linear quantiles at 2.5% and 97.5%) are computed for pooled test image AUROC/AP deltas. Calibration and training rows are not sampled. AUROC needs both classes, AP needs positives; degenerate rounds are excluded per metric and valid/invalid counts are reported. CI is null for fewer than two groups or fewer than two valid rounds; fewer than 100 valid rounds is flagged. The interval is conditional on fixed models, observed test-group composition and representative independent groups; it does not capture training or calibration variance. Defaults: 1000 rounds, seed 42, maximum 10,000. Set 0 rounds for point comparison only if group IDs are unavailable.
- CLI reports contain SHA-256 of the exact original input bytes (also the baseline input hash). The optional run tag is a 1–64 character simple label (ASCII letters, digits, dot, underscore, hyphen; start alphanumeric), not an account/path. Use a public-safe label.
- The [synthetic example comparison](examples/compare-report.json) shows why aggregate scores alone cannot replace per-category gates. Reproduce it with:
  `vision-anomaly-eval evaluate examples/scores.csv --baseline-scores examples/baseline-scores.csv --bootstrap-resamples 1000 --bootstrap-seed 42 --run-tag synthetic-comparison --json compare.json --csv compare.csv`.
  Only four synthetic test groups are used here to exercise the contract; these are not detector quality results.

## Input format

One logical record per image, not per pixel. Assign views from the same object or source the same stable `group` ID. Include optional provenance-only training rows to audit all three splits. Example JSONL (one JSON object per line):

```json
{"id":"ref-1","split":"train","group":"object-1"}
{"id":"cal-1","split":"calibration","group":"object-2","label":0,"score":0.31}
{"id":"test-1","split":"test","group":"object-3","category":"surface","label":0,"score":0.2,"mask":[[0,0]],"score_map":[[0.1,0.2]]}
{"id":"test-2","split":"test","group":"object-4","category":"surface","label":1,"score":0.8,"mask":[[0,1]],"score_map":[[0.2,0.8]]}
```

Use the same score orientation throughout (**larger = more anomalous**). `label` is integer 0 for normal and 1 for anomaly. Calibration must contain only normal examples. IDs are unique across all splits. If supplied, groups must appear in every record and cannot cross train/calibration/test boundaries; use `--require-groups` to make their omission an error. Training rows are optional and contain only `id`, `split`, `group`.

- `category`: optional on every test row to get per-category image counts, ranking metrics and confusion matrices under the same threshold.
- `mask` / `score_map`: optional aligned, nonempty rectangular 2D arrays on every test row (or none). Masks contain integer 0/1; anomaly labels must agree with whether the mask contains any positive pixel. Shapes must match per image; different images may have different resolutions. No silent resizing or image-score aggregation.
- For image-only evaluation, CSV uses columns `id,split,group,label,score,category`. Omit optional columns or leave blank (train rows leave label/score blank). JSONL supports maps; CSV does not. See [example CSV](examples/scores.csv).
- Unknown fields, invalid scores (including NaN/infinity), malformed/ragged maps, duplicate IDs, mixed map coverage, and split leakage produce actionable errors.

## Metrics and threshold contract

1. The global image cutoff is the ascending normal calibration score at rank `n - floor(n × target_fpr)` (one-based). Alarm iff `score > threshold`. This bounds **observed calibration FPR**, including score ties. It is not a guarantee of held-out FPR; collect representative calibration samples and validate separately.
2. Image-level AUROC uses tie-aware pair ranking; average precision uses the precision-recall step integral at distinct score thresholds. The report includes TP/TN/FP/FN, precision, recall, F1 and FPR at the **frozen** cutoff.
3. **Pixel AUROC/AP** pools all labeled test pixels; larger maps carry more weight. AP is the sum of precision at each descending distinct-score threshold times the increase in recall (non-interpolated, not trapezoid PR-AUC). With both positive and negative pixels, a constant prediction has AUROC 0.5 and AP equal to positive prevalence. A heavily imbalanced test set may make AUROC look favorable even when precision is poor; AUROC is ranking discrimination, not accuracy.
4. **AUPRO@0.30** gives every connected positive region equal weight, rather than every positive pixel. See the exact definition below. The image cutoff and pixel localization ranking are separate.
5. The `image` / `pixel` report pools all samples / pixels and assumes comparable scores across categories. `by_category` and `pixel_by_category` give separate category metrics; `image_category_macro` and `pixel_category_macro` average defined metrics over categories, with `defined_categories` counts. They are not equivalent to global pooled metrics.
6. Metrics with undefined denominators are JSON `null` (CSV blank). AP requires positives, AUROC requires both classes, AUPRO requires positive regions and negative pixels. An undefined requested gate fails. Group audit checks identifiers, not physical identity or duplicate content. Keep correlated samples under one group; include training provenance to check train leakage. Pixel metrics use in-memory data.

### Exact region protocol: AUPRO@FPR ≤ 0.30

Let `C_i` range over all positive GT connected components (each image independently). For a thresholded map, compute:

- **PRO** = mean over regions of (predicted-positive pixels in `C_i` / pixels in `C_i`).
- **FPR** = false-positive pixels / all GT-negative test pixels, across both clean images and the background of defective images (micro FPR).

Use 8-connectivity by default (diagonals count), or set `--connectivity 4` (edge neighbors). Include the no-predictions point (0,0), then scan all distinct scores from high to low, activating each entire equal-score block. Integrate the resulting PRO–FPR polyline by trapezoids, linearly interpolating the crossing at FPR 0.30; divide the truncated area by 0.30. Equal-FPR vertical segments contribute zero area. This implementation does not subsample score thresholds, connect separate images, or resize masks. Compare reported connectivity, weighting, integration bound and interpolation conventions before comparing different implementations. The metric is a ranking benchmark, not a production false-positive budget.

`attainable_at_fpr_limit` records PRO, pixel recall and the actual FPR of the last complete score block not exceeding 0.30; this can differ from `pro_at_fpr_limit_interpolated` when tied scores jump across the limit. Neither is a deployable test-calibrated threshold. A constant map with both classes has normalized AUPRO 0.15 under this linear interpolation convention, while AUROC is 0.5.

### Deployable pixel cutoff: validate an external threshold

To diagnose actual error rates using a pixel threshold frozen on your separate calibration data, pass `--pixel-threshold 0.4` (example only). The report adds pixel TP/TN/FP/FN and FPR plus `normal_image_fpr`: number of clean test images, mean of their individual pixel false-positive fractions, maximum, pixel-weighted pooled FPR and count with any false-positive pixel. The per-image macro mean weights clean images equally; the pooled rate weights by pixel count. This CLI does not fit a pixel cutoff on test or reuse the image cutoff silently.

Reports contain aggregate values and supplied category names, not sample IDs, groups, image paths or masks. Data stays on your machine. Provide sanitized category labels if sharing reports.

## Python API & tests

```python
from pathlib import Path
from vision_anomaly_eval import read_rows, read_rows_with_sha256, evaluate, compare, gates

report = evaluate(read_rows(Path("detector-scores.jsonl")), target_fpr=0.05, require_groups=True)
decision = gates(report, min_image_auroc=0.9, min_pixel_aupro=0.8)
print(decision)

candidate, digest = read_rows_with_sha256(Path("candidate.jsonl"))
baseline = read_rows(Path("baseline.jsonl"))
result = compare(candidate, baseline, bootstrap_resamples=1000, bootstrap_seed=42)
print(result["comparison"]["bootstrap"])
```

```sh
python -m unittest discover -s tests -v
```

## 中文快速开始

这是一个面向视觉异常检测部署前验证的独立工具：将算法输出转成 JSONL 或 CSV，即可在不运行模型的情况下检查数据划分、基于正常样本校准阈值，计算图像级 AUROC/AP、误报率及像素级 AUROC/AP/AUPRO，并按类别排查误报和漏报。可通过 CI 命令设定验收门槛。

- 运行 `python -m vision_anomaly_eval demo demo.jsonl` 生成固定种子的**合成分数**。
- 运行 `python -m vision_anomaly_eval evaluate demo.jsonl --require-groups --target-fpr 0.05 --json report.json --csv report.csv`，生成 JSON 指标与 CSV 表。
- 实际使用时替换为自己的检测器预测和标注，正常校准集和测试集必须独立。多视角图像可共享物体 `group`，禁止跨集合。校准得到的是样本内经验阈值，不等同于真实生产误报保证。
- `--connectivity 4` 或 `8` 指定每张 GT 掩码的连通区域定义。AUPRO 对每个缺陷连通区域等权，用所有 GT 负像素计算微平均 FPR（含缺陷图背景），相同预测分数整组扫描、在 FPR=0.30 对曲线线性截断、梯形积分并除以 0.30。没有正区域或负像素时为 null。恒定预测的 AUROC 为 0.5（两类齐全时），AP 等于正像素比例；不把类别不平衡误作准确率。
- JSON 同时记录全局 pooled 与类别 macro 结果，宏平均注明每项有效类别数。可传入外部正常校准集预先确定的 `--pixel-threshold`，导出正常测试图像的逐图误报像素比例宏均值、最大值和像素 pooled FPR；不在测试集上选部署阈值。
- `--baseline-scores old.jsonl` 对比同一组训练/校准/测试样本的两套原始分数，严格按 ID 检查类别、标签、组和 GT 掩码形状与内容，报告图像/像素/类别差值（新减旧），两个模型各自在同一校准样本上冻结阈值。
- 默认按 test 的 group 成组配对 bootstrap 1000 次，同组视角一起重采样，同一轮两个模型使用相同样本；报告 AUROC/AP 差值的 95% 百分位区间与有效次数。退化轮次按指标略去，不够两组或两轮有效值时区间为 null。参数 `--bootstrap-resamples 0` 表示仅点估计；不把校准样本用于 bootstrap，也不把该区间等同训练不确定性。
- `--min-image-recall`、`--min-image-ap`、`--max-test-fn` 检查漏检/AP；`--max-category-auroc-drop` 防止类别退化被总均值掩盖，任何类别 AUROC 未定义则不放行。
- JSON 记录实际输入字节 SHA-256 和可选安全 `--run-tag`，无原始 ID、组名、分数列表或文件路径。
- 返回码 0/1/2 分别表示有效报告/门禁通过、指标门禁失败、输入或 IO 错误。可用 `--min-pixel-aupro` 设置定位门禁。未配置门禁为 `configured=false, pass=null`，统计未定义的指标保留空值，不自动填零；不会隐式缩放错位掩码。
- 项目不依赖模型权重、GPU、外部数据集或推理接口。

## Provenance and license

MIT for the included original implementation and synthetic examples, to the extent the respective contributors hold licensing rights. [Source notes](SOURCE_NOTES.md) describe the connection to the earlier engineering experiments and the scope of this distribution.
