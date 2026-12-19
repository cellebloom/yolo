# 🚁 UAV 无人机俯视行人计数系统 — 运行与安装指南

> 基于 YOLOv8 的无人机俯拍行人检测 + 计数（课程项目）
>
> 环境已验证：Python 3.11.9 · PyTorch 2.11.0+cu128 · Ultralytics 8.3.186 · OpenCV 5.0.0（GUI 版）
> 仓库：https://github.com/cellebloom/yolo

---

## 目录

- [1. 项目是什么](#1-项目是什么)
- [2. 从零开始安装（新机器）](#2-从零开始安装新机器)
- [3. 快速验证（秒级）](#3-快速验证秒级)
- [4. 网页版演示（上传即出结果）⭐](#4-网页版演示上传即出结果-)
- [5. 命令行看视频 / 实时推理](#5-命令行看视频--实时推理)
- [6. 跑检测 / 计数 / 跟踪 / 评测](#6-跑检测--计数--跟踪--评测)
- [7. 从头训练（可选）](#7-从头训练可选)
- [8. 结果文件在哪里](#8-结果文件在哪里)
- [9. 常见问题](#9-常见问题)

---

## 1. 项目是什么

**功能**：输入无人机俯拍图片 / 视频 → 检测行人 → 画框 → **统计当前帧人数**。

**重要口径**：计数是**逐帧快照**（`count = 这一帧里有多少框`），不是"整个视频累计出现过多少人"。

**范围限制**：不做人脸识别、不做人员重识别、不识别个体身份；只用于学术研究。

**最终结果**（验证集 548 张 / 8,844 个行人框）：

| 模型 | 输入 | 轮数 | mAP@50 | mAP@50:95 | 说明 |
|---|---|---|---|---|---|
| B1（基线） | 640 | 100 | 0.4208 | 0.1853 | 受控基线 |
| **B2（改进）** | **1280** | **100** | **0.6341** | **0.3216** | **H1 通过（+21.33 pp）** |

其他：B0 零样本 0.0286（仅域差异参照）；B2 计数 MAE 5.18（conf 0.20）；UAV 视频 F1 41.27 / F2 17.74 fps；跟踪 ID switch 0.59%。

---

## 2. 从零开始安装（新机器）

### 2.1 先拿到代码

```powershell
git clone https://github.com/cellebloom/yolo.git
cd yolo
```

> 如果已经在本机 `C:\Users\celle\Downloads\YOLO`，跳过这一步，直接 `cd C:\Users\celle\Downloads\YOLO`。

### 2.2 安装依赖

```powershell
# 1) 先装 CUDA 版 torch（顺序很重要：先 torch 后 ultralytics，否则会装成 CPU 版）
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128

# 2) 再装其余依赖
python -m pip install -r requirements.txt
```

`requirements.txt` 内容：numpy、PyYAML、opencv-python、matplotlib、torch、torchvision、ultralytics、flask、imageio-ffmpeg。

**两个坑**：

- **不要**装 `opencv-python-headless`：它和 `opencv-python` 会互相覆盖，装成 headless 后 `cv2.namedWindow` 会报 "function is not implemented"（本项目遇到过）。如果不小心装了：`python -m pip uninstall -y opencv-python-headless` 然后重装 `opencv-python`。
- 如果 pip 报 `127.0.0.1:7890` 连接失败：说明系统代理没开，先 `$env:NO_PROXY = "*"` 再跑 pip。

### 2.3 设环境变量（每次新终端都要）

```powershell
cd C:\Users\celle\Downloads\YOLO
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"
```

**为什么**：Ultralytics 默认把配置写到 `AppData\Roaming\Ultralytics`，部分环境会 `PermissionError`。定向到工作区内就不会报错。

> `tools/` 下的脚本大多已内部自动设置；直接敲 `python -c` 时必须手动设。

### 2.4 拿模型权重和数据集

仓库 **不包含** 权重（`.pt`，每份 6MB）和数据集（1.5GB，第三方版权）。两种方式：

**A. 如果本机已有（你当前这台机器就是这种情况）** —— 直接可用，跳过：

```
outputs/runs/B1_640/weights/best.pt
outputs/runs/B2_h1_1280/weights/best.pt
datasets/VisDrone/processed/...
```

**B. 全新机器** —— 用脚本下载并生成：

```powershell
# 1) 下 VisDrone 标注（约 30 MB）
python tools/fetch_visdrone_annotations.py --splits val train

# 2) 下图片（val 约 77 MB，train 约 1.4 GB，支持断点续传）
python tools/fetch_visdrone_images.py --split val --workers 8
python tools/fetch_visdrone_images.py --split train --workers 12

# 3) 转换标注 → YOLO 格式
python tools/visdrone2yolo.py --split val --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-val/annotations --images datasets/VisDrone/processed/val/images --size-mode images
python tools/visdrone2yolo.py --split train --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-train/annotations --images datasets/VisDrone/processed/train/images --size-mode images --exclude-seqs outputs/reports/split_check/exclude_sequences.json
python tools/make_dataset_yaml.py
```

权重需要自己训练（见第 7 节），或找作者要。**光做演示不需要权重**——`outputs/videos/` 里已经有渲染好的视频（但视频也 gitignored，需要重新生成或向作者拿）。

---

## 3. 快速验证（秒级）

```powershell
python -c "import torch, ultralytics, cv2, flask; print(torch.__version__, torch.cuda.is_available(), ultralytics.__version__, cv2.__version__)"
# 期望：2.11.0+cu128 True 8.3.186 5.0.0

python tools/verify_pipeline.py          # 18 项数据自检，期望 "错误 0 警告 0"
python tools/tracker.py --self-test      # 跟踪器单测，期望 "PASS"
```

---

## 4. 网页版演示（上传即出结果）⭐

**这是最直观的用法**：浏览器里上传图片/视频，页面直接显示画框 + 人数。

### 启动

```powershell
cd C:\Users\celle\Downloads\YOLO
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"
python tools/web_demo.py
```

然后浏览器打开：**http://127.0.0.1:7860**

看到页面：「🚁 UAV 行人检测与计数 · 在线演示」

### 用法

1. **选择文件**：点虚线框，或把文件拖进去（支持 `jpg / png / mp4 / avi`）
2. **选项**：
   - 模型：`B2_h1_1280`（默认）或 `B1_640`
   - `imgsz`：1280（推荐）或 640
   - `conf`：置信度阈值，默认 0.25
3. 点 **「开始检测」**
4. 结果：
   - **图片**：显示带红框的图 + 置信度 + 左上角 `count=N`
   - **视频**：显示播放器，每帧有红框 + `count=N frame=i`；下方统计 `帧数 / 人数 min / max / mean / 耗时`

### 说明

- 纯本地推理（只监听 `127.0.0.1`），**不上传外网**
- 视频输出自动用 ffmpeg 转 H.264，浏览器可直接播放
- 上传文件存 `outputs/web/uploads/`，结果存 `outputs/web/results/`（均已 gitignore）
- 处理是同步的：35 帧约 4 秒、120 帧约 30 秒

### 想换端口 / 换默认权重

```powershell
python tools/web_demo.py --port 8000 --weights outputs/runs/B1_640/weights/best.pt --imgsz 640
```

---

## 5. 命令行看视频 / 实时推理

### 5.1 播放已渲染好的结果视频

```powershell
# UAV 连续视频（推荐）
python tools/show_demo.py --play outputs/videos/B2_vid_demo_vid_seq_uav0000137_tracked.mp4

# "行走"重建序列（默认按视频自身 fps 播放，约 7 秒）
python tools/show_demo.py --play outputs/videos/B2_demo_seq_0000289_tracked.mp4

# 慢放
python tools/show_demo.py --play outputs/videos/B2_demo_seq_0000289_tracked.mp4 --speed 0.5
```

窗口按键：`q`/`ESC` 退出，`空格` 暂停/继续，`n`/`d` 暂停时前进一帧，`p` 后退一帧。

### 5.2 实时推理（边跑模型边出画面）

```powershell
python tools/show_demo.py --weights outputs/runs/B2_h1_1280/weights/best.pt --video outputs/videos/demo_vid_seq_uav0000137.mp4 --imgsz 1280 --track
```

### 5.3 单张图片

```powershell
python tools/show_demo.py --weights outputs/runs/B2_h1_1280/weights/best.pt --image datasets/VisDrone/processed/val/images/0000001_02999_d_0000005.jpg --imgsz 1280
```

---

## 6. 跑检测 / 计数 / 跟踪 / 评测

### 6.1 视频逐帧检测 + 计数（写 mp4 + 报告）

```powershell
python tools/demo_video.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2 --imgsz 1280 --conf 0.25 --video outputs/videos/demo_vid_seq_uav0000137.mp4
```

### 6.2 视频检测 + 跟踪（贴 #ID）

```powershell
python tools/demo_video_tracking.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2_vid --imgsz 1280 --conf 0.25 --video outputs/videos/demo_vid_seq_uav0000137.mp4
```

### 6.3 评测命令

| 目的 | 命令 |
|---|---|
| 分桶 AP（A1/A2/A3+） | `python tools/evaluate_buckets.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2 --imgsz 1280 --device 0` |
| 计数 MAE/ME | `python tools/evaluate_counting.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2 --imgsz 1280 --device 0` |
| 跟踪 ID switch | `python tools/evaluate_tracking.py --seq uav0000137_00458_v --frames 80` |
| 错误分析 4 张图 | `python tools/make_error_examples.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2 --imgsz 1280 --conf 0.20 --device 0` |

B1 同理，把权重换成 `outputs/runs/B1_640/weights/best.pt`、`--imgsz 640`、`--tag B1`。

### 6.4 如果没有视频（新机器）

```powershell
# 从 val 同序列图重建一个"视频"（35 帧）
python tools/make_video_from_images.py --seq 0000289 --fps 5

# 或下载真实连续 VID 序列（120 帧）
python tools/fetch_vid_sequence.py --seq uav0000137_00458_v --max-frames 120
```

---

## 7. 从头训练（可选）

```powershell
python tools/train_b1.py --epochs 100      # B1 640，约 4 小时
python tools/train_b2.py --epochs 100      # B2 1280，约 20 小时
```

训练监控：

```powershell
python tools/check_training.py --run B2_h1_1280 --total 100
```

> 训练完成后 Ultralytics 会剥离优化器状态（best.pt 约 6MB），不能 `--resume`。

---

## 8. 结果文件在哪里

| 想看什么 | 路径 |
|---|---|
| **B1 vs B2 最终对比** | `outputs/reports/B1_vs_B2_final.md` |
| 分桶 AP | `outputs/reports/buckets_{B1,B2}.{json,md}` |
| 计数 MAE/ME | `outputs/reports/counting_{B1,B2}.{json,md}` |
| 错误分析 8 张图 | `outputs/reports/error_examples/` |
| 视频指标 | `outputs/reports/video_{B1,B2}.{json,md}` |
| 跟踪指标 | `outputs/reports/tracking_{B1_vid,B2_vid}.json` |
| 跟踪 ID switch | `outputs/reports/tracking_eval.{json,md}` |
| 目检拼图 | `outputs/reports/overlay/` |
| 演示视频（9 个） | `outputs/videos/` |
| 权重 | `outputs/runs/{B1_640,B2_h1_1280}/weights/best.pt` |

---

## 9. 常见问题

| 报错 | 原因 | 解决 |
|---|---|---|
| `PermissionError: AppData\Roaming\Ultralytics` | 配置目录不可写 | 设 `$env:YOLO_CONFIG_DIR` 到工作区 |
| `cv2.error ... namedWindow ... not implemented` | 装了 `opencv-python-headless` | `pip uninstall -y opencv-python-headless`，重装 `opencv-python` |
| `pip ... 127.0.0.1:7890` | 系统代理未运行 | `$env:NO_PROXY = "*"` 后再 pip |
| `cuda.is_available() == False` | 装了 CPU 版 torch | 用 cu128 源重装 torch |
| 网页打不开 / 端口占用 | 7860 被占用 | `python tools/web_demo.py --port 8000` |
| 视频播放一闪而过 | 旧版写死 30ms 已修 | 用 `--speed 0.5` 慢放 |
| 训练 mAP 一直是 0 | bbox 当成 xyxy | 回 `visdrone2yolo.py` 检查 |

---

## 10. 项目结构

```
tools/                  32 个脚本（见各节命令）
  ├─ 数据: fetch_*, analyze_*, visdrone2yolo, make_dataset_yaml, verify_pipeline
  ├─ 训练: train_b1, train_b2, train_smoke, check_training, resume_b2*
  ├─ 评测: evaluate_buckets, evaluate_counting, evaluate_tracking, make_error_examples
  ├─ 演示: show_demo, demo_video, demo_video_tracking, web_demo, make_video_from_images
  └─ 跟踪: tracker
configs/  dataset.yaml, size_buckets.json
docs/     PRD_v1.1.md, Phase1_Checklist.md, RUN.md
datasets/  VisDrone 原始标注 + 处理后 YOLO 数据（gitignore）
outputs/   reports/（证据）· runs/（权重与results.csv）· videos/（演示）
```

---

**最短路径**（本机数据已就绪）：

```powershell
cd C:\Users\celle\Downloads\YOLO
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"
python tools/verify_pipeline.py       # 自检通过
python tools/web_demo.py               # 打开 http://127.0.0.1:7860 上传图片/视频
```
