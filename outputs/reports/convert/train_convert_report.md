# 标注转换报告（split=train）

> 由 `tools/visdrone2yolo.py` 生成。

## 1. 配置

| 项 | 值 |
|---|---|
| 标注目录 | `datasets\VisDrone\raw\VisDrone2019-DET-train\annotations` |
| 输出标签目录 | `datasets\VisDrone\processed\train\labels` |
| 尺寸来源 | **images** |
| 排除序列数 | 24 |

## 2. 转换计数（口径核对表）

| 计数器 | 数量 | 含义 |
|---|---|---|
| `kept` | **74844** | 成功写入的框 |
| `dropped_category` | 259198 | 非 pedestrian（含 ignored regions） |
| `dropped_score0` | 0 | score=0，官方按忽略处理 |
| `bad_geometry` | 0 | 宽或高 ≤ 0 |
| `out_of_bounds_clipped` | 0 | 越界被裁剪 |
| `dropped_after_clip` | 0 | 裁剪后小于 1px |
| `dropped_invalid_norm` | 0 | 归一化后越出 (0,1] |
| `images_with_labels` | 5092 | 有人 |
| `images_without_labels` | 1082 | 无人（保留空文件） |
| `files_written` | **6174** | 写出标签文件总数 |
| `skipped_by_exclusion` | 297 | 因泄漏排除而未写 |
| `missing_image` | 0 | images 模式下缺图 |
| `bad_lines_total` | 0 | 字段数异常的行 |

## 3. 使用的图像尺寸分布

| 尺寸 | 文件数 |
|---|---|
| 1400x1050 | 2498 |
| 1400x788 | 1299 |
| 2000x1500 | 772 |
| 1916x1078 | 537 |
| 1360x765 | 510 |
| 1920x1080 | 281 |
| 960x540 | 244 |
| 1398x1048 | 30 |
| 1344x756 | 1 |
| 1389x1042 | 1 |
| 480x360 | 1 |

尺寸置信度：

| 等级 | 文件数 | 含义 |
|---|---|---|
| MEASURED | 6174 | 读图实测（最可靠） |

## 4. 抽样核对

标签目录已有 6174 个 .txt。
**下一步必须做**：`python tools/overlay_check.py` 抽 20 张画框目检。
目检通过（框贴合人形）才允许进入训练。