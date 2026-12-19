# 运行指南（中文版）

> 项目：基于 YOLOv8 的无人机俯视行人检测与计数
> 本文只讲**怎么把项目跑起来、怎么验证它真的在工作**。
> 所有命令都在 `C:\Users\celle\Downloads\YOLO` 下执行，且已在本机实测通过。
>
> 环境版本：Python 3.11.9 · PyTorch 2.11.0+cu128 · Ultralytics 8.3.186 · OpenCV 5.0.0（WIN32UI 版）

---

## 0. 先记住一条：每次新开终端都要设这两行

```powershell
cd C:\Users\celle\Downloads\YOLO
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"
```

**为什么要设**：Ultralytics 默认把配置写到 `C:\Users\<你>\AppData\Roaming\Ultralytics`，在部分环境下会被拒绝读/写（`PermissionError`）。重定向到工作区内就不会报错。

> 本项目的 `tools/` 脚本大多已在内部自动设好；但直接敲 `python -c` 时必须手动设。

---

## 1. 项目已经训练好了，你不用再训练

| 模型 | 权重路径 | 说明 |
|---|---|---|
| **B1**（基线） | `outputs\runs\B1_640\weights\best.pt` | 640 输入，100 轮，mAP50 **0.4208** |
| **B2**（改进） | `outputs\runs\B2_h1_1280\weights\best.pt` | 1280 输入，100 轮，mAP50 **0.6341** |

数据集也已经在本地：

```
datasets\VisDrone\processed\train\images   6,174 张
datasets\VisDrone\processed\train\labels   6,174 个 .txt（含 1,082 个空文件）
datasets\VisDrone\processed\val\images     548 张
datasets\VisDrone\processed\val\labels     548 个 .txt（含 28 个空文件）
datasets\VisDrone\VID\val\...              120 帧连续视频（真实 VID 序列）
outputs\videos\                            9 个演示 mp4（已渲染好）
```

**所以从第 2 节开始就能直接看结果**；要重头训才看第 6 节。

---

## 2. 快速验证：确认环境没问题（秒级）

### 2.1 检查 Python 库

```powershell
python -c "import torch, ultralytics, cv2; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__, cv2.__version__)"
```

期望输出类似：

```
2.11.0+cu128 True 8.3.186 5.0.0
```

三项都正常就说明 GPU、Ultralytics、OpenCV 都装好了。

### 2.2 数据管线自检（18 项）

```powershell
python tools/verify_pipeline.py
```

期望结尾：

```
错误 0  警告 0
=> 可以进入训练前准备
```

这项检查包括：标签格式 5 字段、class_id 全为 0、归一化坐标范围、宽高比、空标签保留、泄漏序列已清理、`dataset.yaml` 的 SHA-256、分桶配置连续、图片是否存在。

### 2.3 跟踪器单元测试

```powershell
python tools/tracker.py --self-test
```

期望：

```
self-test 1 (translation compensation):
  frame0 id=1, frame1 id=1  -> PASS
  homography status: ok
  raw IoU without compensation = 0.000
```

这证明了运动补偿有效：人为平移 30px 后原始 IoU=0，但补偿后 ID 保持不变。

---

## 3. 看结果（最直观，推荐）

### 3.1 播放已经生成的视频

**UAV 连续视频（推荐，最清楚）**：

```powershell
python tools/show_demo.py --play outputs/videos/B2_vid_demo_vid_seq_uav0000137_tracked.mp4
```

**重建的"行走"序列**：

```powershell
python tools/show_demo.py --play outputs/videos/B2_demo_seq_0000289_tracked.mp4
```

> ⚠️ 这个视频是 5fps（35 帧），之前按 30ms 播会 1 秒放完，**现已修复**，默认按视频自身 fps 播放（约 7 秒）。
> 如果觉得还是快，加 `--speed 0.5`（14 秒）或 `--speed 0.25`（28 秒）：

```powershell
python tools/show_demo.py --play outputs/videos/B2_demo_seq_0000289_tracked.mp4 --speed 0.5
```

**窗口操作键**：

| 按键 | 作用 |
|---|---|
| `q` / `ESC` | 退出 |
| `空格` | 暂停 / 继续 |
| `n` 或 `d` | 暂停时，单步前进一帧 |
| `p` | 暂停时，单步后退一帧 |

启动时终端会打印会播多久：

```
playing outputs/videos/B2_demo_seq_0000289_tracked.mp4
  fps=5.0  frames=35  speed=1.0x  wait=200ms/frame  (~7.0s)
```

### 3.2 实时推理 + 窗口显示（演示用）

不用预渲染视频，让模型**边推理边出画面**：

```powershell
python tools/show_demo.py --weights outputs/runs/B2_h1_1280/weights/best.pt --video outputs/videos/demo_vid_seq_uav0000137.mp4 --imgsz 1280 --track
```

画面上会有：

- 红色框 + 置信度（0.82 这样）
- 青色 `#ID`（跟踪 ID）
- 左上角 `count=N`（**当前帧人数，不是累计**）
- 窗口标题显示实时 fps

### 3.3 单张图片

```powershell
python tools/show_demo.py --weights outputs/runs/B2_h1_1280/weights/best.pt --image datasets/VisDrone/processed/val/images/0000001_02999_d_0000005.jpg --imgsz 1280
```

弹窗显示检测结果，按任意键关闭。

---

## 3.4 网页版演示（上传图片/视频 → 看画框+人数）

想要“像网页应用一样上传文件就出结果”的，用这个本地网页版：

```powershell
cd C:\Users\celle\Downloads\YOLO
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"
python tools/web_demo.py
```

然后浏览器打开 **http://127.0.0.1:7860**

用法：
1. 点虚线框选择文件，或直接把图片/视频拖进去（jpg/png/mp4/avi）
2. 选模型（B2 1280 或 B1 640）、imgsz、置信度 conf
3. 点「开始检测」→ 页面直接显示带框结果 + 人数
   - 图片：显示 count=N
   - 视频：显示播放器，每帧有红框+置信度，左上角 count=N frame=i；下方显示 min/max/mean 人数
4. 视频输出会自动用 ffmpeg 转成 H.264，浏览器可以直接播放

说明：
- 纯本地推理（只监听 127.0.0.1），不上传外网
- 上传文件放在 \outputs/web/uploads/\，结果在 \outputs/web/results/\（已 gitignore）
- 处理是同步的：视频越长等越久（35 帧约 4 秒，120 帧约 30 秒）
- 框架用 Flask（本机已装），不需要额外安装

---

## 4. 跑检测/计数/跟踪流水线（生成新结果）

### 4.1 视频逐帧检测 + 计数（写 mp4 + 报告）

```powershell
python tools/demo_video.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2 --imgsz 1280 --conf 0.25 --video outputs/videos/demo_vid_seq_uav0000137.mp4
```

输出：

- `outputs/videos/B2_demo_vid_seq_uav0000137_pred.mp4`
- `outputs/reports/video_B2.json`、`video_B2.md`

### 4.2 视频逐帧检测 + 跟踪（贴 ID）

```powershell
python tools/demo_video_tracking.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2_vid --imgsz 1280 --conf 0.25 --video outputs/videos/demo_vid_seq_uav0000137.mp4
```

输出：`outputs/videos/B2_vid_demo_vid_seq_uav0000137_tracked.mp4` + `outputs/reports/tracking_B2_vid.json`

### 4.3 生成"从图片重建的视频"（可选）

```powershell
python tools/make_video_from_images.py --seq 0000289 --fps 5
```

把 val 里同一序列（seq 0000289）的 35 张图拼成一个视频。**注意**：这是重建序列，帧间隔 200，不能用来测跟踪。

---

## 5. 跑评测（指标都已有，重跑用）

| 目的 | 命令 |
|---|---|
| 分桶 AP（A1/A2/A3+） | `python tools/evaluate_buckets.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2 --imgsz 1280 --device 0` |
| 计数 MAE/ME（8 档 conf 扫描） | `python tools/evaluate_counting.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2 --imgsz 1280 --device 0` |
| 跟踪 ID switch（GT 框） | `python tools/evaluate_tracking.py --seq uav0000137_00458_v --frames 80` |
| 错误分析 4 张图 | `python tools/make_error_examples.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2 --imgsz 1280 --conf 0.20 --device 0` |

B1 同理，把权重换成 `outputs/runs/B1_640/weights/best.pt`、`--imgsz 640`、`--tag B1`。

---

## 6. 从头训练（可选，耗时很久）

### 6.1 准备数据（如果换机器）

```powershell
python tools/fetch_visdrone_annotations.py --splits val train
python tools/fetch_visdrone_images.py --split val --workers 8
python tools/fetch_visdrone_images.py --split train --workers 12

python tools/analyze_bbox_sizes.py --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-val/annotations --out outputs/reports/dataset_size_analysis/val
python tools/analyze_bbox_sizes.py --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-train/annotations --out outputs/reports/dataset_size_analysis/train
python tools/finalize_buckets.py --train-stats outputs/reports/dataset_size_analysis/train/stats.json --val-stats outputs/reports/dataset_size_analysis/val/stats.json --freeze

python tools/visdrone2yolo.py --split val --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-val/annotations --images datasets/VisDrone/processed/val/images --size-mode images
python tools/visdrone2yolo.py --split train --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-train/annotations --images datasets/VisDrone/processed/train/images --size-mode images --exclude-seqs outputs/reports/split_check/exclude_sequences.json
python tools/make_dataset_yaml.py
```

### 6.2 训练 B1（640，约 4 小时）

```powershell
python tools/train_b1.py --epochs 100
```

### 6.3 训练 B2（1280，约 20 小时）

```powershell
python tools/train_b2.py --epochs 100
```

> ⚠️ 两个 `best.pt` 保存后 Ultralytics 会**剥离优化器状态**（6MB 左右），所以不能 `--resume`；
> 想续训要重新从 `yolov8n.pt` 开始。训练中途若要续训，之前用 `--resume` 是可以的（那时还没剥离）。

### 6.4 监控训练进度

```powershell
python tools/check_training.py --run B2_h1_1280 --total 100
```

打印已完成轮数、ETA、当前/最佳 mAP50、NaN 检查。

---

## 7. 结果在哪里看

| 想看什么 | 路径 |
|---|---|
| **B1 vs B2 最终对比（最重要的报告）** | `outputs/reports/B1_vs_B2_final.md` |
| 分桶 AP | `outputs/reports/buckets_{B1,B2}.{json,md}` |
| 计数 MAE/ME | `outputs/reports/counting_{B1,B2}.{json,md}` |
| 错误分析 8 张图 | `outputs/reports/error_examples/` |
| 视频指标 | `outputs/reports/video_{B1,B2}.{json,md}` |
| 跟踪指标 | `outputs/reports/tracking_{B1_vid,B2_vid}.json` |
| 跟踪 ID switch 评测 | `outputs/reports/tracking_eval.{json,md}` |
| 数据规格书 | `outputs/reports/dataset_spec.md` |
| 分桶决策依据 | `outputs/reports/bucket_decision.md` |
| 泄漏检查 | `outputs/reports/split_check/leakage_report.md` |
| 目检拼图 | `outputs/reports/overlay/` |
| 演示视频（9 个） | `outputs/videos/` |

---

## 8. 最终结果数字（写报告直接用）

```
B0  COCO 零样本（域差异参照，不参与提升计算）   mAP50 = 0.0286
B1  640 / batch16, 100 轮                     mAP50 = 0.4208   mAP50-95 = 0.1853
B2  1280 / batch4, 100 轮                     mAP50 = 0.6341   mAP50-95 = 0.3216
                                             Δ = +21.33 pp  ✅ H1 通过（阈值 +5pp）

B2 计数:  MAE = 5.18   ME = +0.24   (conf 0.20)
B2 视频:  F1 = 41.27 fps  F2 = 17.74 fps  F3 = 1.774×（实时）
B2 跟踪:  ID switch 0.59%（带运动补偿） vs 0.74%（无补偿）
```

---

## 9. 常见报错

| 报错 | 原因 | 解决 |
|---|---|---|
| `PermissionError: AppData\Roaming\Ultralytics` | 配置目录不可写 | 设 `$env:YOLO_CONFIG_DIR` 到工作区 |
| `cv2.error ... not implemented ... namedWindow` | 装了 `opencv-python-headless`（GUI: NONE） | `pip uninstall -y opencv-python-headless`，重装 `opencv-python` |
| `pip ... 127.0.0.1:7890` | 系统代理没运行 | `$env:NO_PROXY = "*"` 后再 pip |
| `cuda.is_available() == False` | 装了 CPU 版 torch | 用 cu128 源重装 |
| `FileNotFoundError: dataset.yaml` | 没生成配置 | `python tools/make_dataset_yaml.py` |
| 训练 mAP 一直 0.00 | bbox 当成 xyxy 了 | 回 `visdrone2yolo.py` 检查 |
| 视频播放一闪而过 | 旧的 `waitKey(30)` 写死 | 已修（按 fps 播放）；用 `--speed 0.5` 慢放 |

---

## 10. 一句话总结

```powershell
cd C:\Users\celle\Downloads\YOLO
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"
python tools/verify_pipeline.py                                   # 18 项自检
python tools/show_demo.py --play outputs/videos/B2_vid_demo_vid_seq_uav0000137_tracked.mp4   # 看视频
```

数据、训练、评测、视频、跟踪都已完成；上面两条命令能验证一切正常。
