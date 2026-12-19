# UAV 无人机俯视行人计数系统

> 课程项目 · 基于 YOLOv8 的航拍行人检测与计数
> **状态：全部完成** — B1 / B2 均训满 100 轮；视频流水线、跟踪、网页演示均已实现。

🇨🇳 **完整中文安装/运行指南 → [`README_zh.md`](README_zh.md)**

---

## 这个项目做什么

在无人机俯拍图片/视频中检测行人、画框、**统计当前帧人数**（逐帧快照，非累计）。

**不做什么**：不做人脸识别、不做人员重识别、不识别个体身份。

---

## 最终结果（验证集 548 张 / 8,844 行人框，均 100 轮）

| 指标 | B1 (640) | B2 (1280) | Δ |
|---|---|---|---|
| **mAP@50** | 0.4208 | **0.6341** | **+21.33 pp** |
| mAP@50:95 | 0.1853 | 0.3216 | +13.63 pp |
| Precision | 0.5651 | 0.7038 | +13.87 pp |
| Recall | 0.3826 | 0.5591 | +17.65 pp |
| 计数 MAE（best conf） | 6.95 | **5.18** | −1.77 |
| 计数 ME | +1.10 | **+0.24** | |

分桶 mAP50（A1 <16px / A2 16–32px / A3+ ≥32px）：
B1 0.0032 / 0.1076 / 0.5430 → B2 0.0206 / 0.2517 / 0.5892

视频（UAV 连续序列 120 帧，2688×1512，10 fps，RTX 5050）：
B2 F1=41.27 fps, F2=17.74 fps, F3=1.774×；B1 F1=67.15, F2=18.71, F3=1.871×
跟踪：ID switch **0.59%**（带运动补偿） vs 0.74%（无补偿）
B0 零样本参照：mAP@50 = 0.0286（域差异证据，不参与提升计算）

---

## 快速开始（3 步）

```powershell
# 1. 进入项目 + 设环境变量（每个新终端都要）
cd C:\Users\celle\Downloads\YOLO
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"

# 2. 自检
python tools/verify_pipeline.py

# 3. 网页版演示 → 浏览器打开 http://127.0.0.1:7860
python tools/web_demo.py
```

网页里上传图片/视频 → 选模型 → 点「开始检测」→ 显示带框结果与人数。

### 命令行看视频

```powershell
python tools/show_demo.py --play outputs/videos/B2_vid_demo_vid_seq_uav0000137_tracked.mp4
python tools/show_demo.py --play outputs/videos/B2_demo_seq_0000289_tracked.mp4 --speed 0.5
```

### 实时推理（边跑边看）

```powershell
python tools/show_demo.py --weights outputs/runs/B2_h1_1280/weights/best.pt --video outputs/videos/demo_vid_seq_uav0000137.mp4 --imgsz 1280 --track
```

---

## 从零安装（新机器）

```powershell
git clone https://github.com/cellebloom/yolo.git
cd yolo

# 先 torch（CUDA 12.8）再 ultralytics
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt

# 设配置目录（每个新终端）
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"
```

数据/权重的获取、评测命令、常见报错 —— 见 [`README_zh.md`](README_zh.md)。

> 仓库不含权重（.pt）和数据（datasets，第三方版权）；用 `tools/fetch_*` 脚本或联系作者获取。

---

## 目录结构

```
UAV-Pedestrian-Counting/
├── README.md / README_zh.md      # 英文总览 / 中文完整指南
├── requirements.txt
├── configs/
│   ├── dataset.yaml              # Ultralytics 数据配置
│   └── size_buckets.json         # 尺寸分桶（frozen）
├── docs/
│   ├── PRD_v1.1.md               # 需求文档
│   ├── Phase1_Checklist.md       # Phase 1 验收
│   └── RUN.md                    # 运行手册（旧版）
├── tools/                        # 32 个脚本
│   ├── web_demo.py               # 网页版演示（上传→检测→显示）
│   ├── show_demo.py              # 播放/实时推理窗口
│   ├── demo_video.py             # 视频检测+计数
│   ├── demo_video_tracking.py    # 视频检测+跟踪
│   ├── tracker.py                # ORB 单应运动补偿 + IoU 跟踪
│   ├── evaluate_*.py             # 分桶/计数/跟踪评测
│   ├── train_b1.py / train_b2.py # 训练
│   └── verify_pipeline.py        # 18 项自检
├── outputs/
│   ├── reports/                  # 实验证据（79 个文件）
│   ├── runs/                     # 权重 + results.csv
│   └── videos/                   # 演示 mp4（gitignore）
└── datasets/                     # VisDrone（gitignore）
```

---

## 三个必须知道的坑（实测踩到的）

### 1. bbox 是 `左上角 + 宽高`，不是 `左上角 + 右下角`

```python
# ❌ 错：当 xyxy 用
x1, y1, x2, y2 = vals[:4]
w, h = x2 - x1, y2 - y1          # w/h 巨大 → mAP 掉到 0.0x

# ✅ 对：VisDrone = left, top, width, height
x_min, y_min, w, h = vals[:4]
xc = (x_min + w / 2) / img_w
```

### 2. `score == 0` 必须丢弃，`category == 0` 绝不当标签

`score=0` 官方按忽略处理；`category=0` 是 ignored regions（val 里有 1,378 个框）。

### 3. 官方 train/val 有 24 个共享序列

VisDrone 官方发布时就这样。已从 train 侧排除 297 张图消除泄漏。

---

## 交付物

| ID | 交付物 | 位置 |
|---|---|---|
| D-01 | 行人检测器 | `outputs/runs/B2_h1_1280/weights/best.pt` |
| D-02 | 图像检测 | `outputs/reports/overlay/`, `error_examples/` |
| D-03 | 视频检测 | `tools/demo_video.py` |
| D-04 | 计数流水线 | `tools/evaluate_counting.py` / `counting_B2.md` |
| D-05 | 跟踪模块 | `tools/tracker.py` / `tracking_eval.md` |
| D-06 | 模型对比 | `outputs/reports/B1_vs_B2_final.md` |
| D-07 | 评测报告 | `outputs/reports/` |
| D-08 | 错误分析 | `outputs/reports/error_examples/`（8 张） |
| D-09 | 演示 | `tools/web_demo.py`, `tools/show_demo.py`, `outputs/videos/` |

---

## 数据来源与许可

- 数据集：[VisDrone2019](https://github.com/VisDrone/VisDrone-Dataset)（天津大学 AISKYEYE 团队）
- 仅用于学术研究，遵守 VisDrone 使用条款
- 本项目不包含任何个人身份信息
