# 怎么运行这个项目

> 面向：第一次拿到这份代码的人。
> 读完这一页，应该能从头跑出所有结果，不需要猜。
>
> 工作目录：`C:\Users\celle\Downloads\YOLO`

---

## 0. 一句话总览

```
装依赖 → 下数据 → 转标签 → 自检 → 训练 → 评测
  (1)     (2)      (3)      (4)    (5)    (6)
```

已有数据的机器可以直接跳到 **(4) 自检**。

---

## 1. 环境准备

### 1.1 检查 Python

```powershell
python --version
# 需要 3.9+，本项目在 3.11.9 上验证
```

### 1.2 装依赖

```powershell
# 核心依赖（数据处理）
pip install numpy opencv-python matplotlib pyyaml

# 训练依赖（顺序重要：先装 CUDA 版 torch，再装 ultralytics）
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics
```

> **为什么顺序重要**：先装 ultralytics 会自动拉一个 CPU 版 torch，
> 之后你还得卸载重装。先装 torch 就不会。

### 1.3 验证 GPU 可用

```powershell
python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

期望输出类似：
```
2.11.0+cu128 True NVIDIA GeForce RTX 5050 Laptop GPU
```

如果 `cuda.is_available()` 是 `False`，说明装成了 CPU 版，回到 1.2 重装。

### 1.4 设一个环境变量（很重要，否则会报权限错）

Ultralytics 默认把配置写到 `C:\Users\<你>\AppData\Roaming\Ultralytics`，
在某些环境下会被拒绝。每个新开的 PowerShell 窗口都要设一次：

```powershell
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"
```

`tools/` 下的训练脚本已内置这一行，用脚本时可以不设；但**直接敲 `python -c` 时必须设**。

---

## 2. 下载数据

### 2.1 只要标注（快，约 30 MB，够做尺寸分析）

```powershell
python tools/fetch_visdrone_annotations.py --splits val train
```

### 2.2 下载图片（训练必需）

```powershell
# val：548 张，约 77 MB，3-4 分钟
python tools/fetch_visdrone_images.py --split val --workers 8

# train：6,174 张，约 1.4 GB，20-25 分钟
python tools/fetch_visdrone_images.py --split train --workers 12
```

> **断点续传**：已存在的文件自动跳过，中断后重跑同一条命令即可。
>
> **镜像**：脚本会自动尝试 `hf-mirror.com`（稳定）和 `huggingface.co`（时通时断）。

---

## 3. 数据转换与配置生成

这四步有严格顺序，**不要跳**。

### 3.1 统计尺寸分布

```powershell
python tools/analyze_bbox_sizes.py `
    --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-val/annotations `
    --out     outputs/reports/dataset_size_analysis/val

python tools/analyze_bbox_sizes.py `
    --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-train/annotations `
    --out     outputs/reports/dataset_size_analysis/train
```

产物：`stats.json` / `report.md` / `height_hist.png` / `per_image.csv`

### 3.2 决定并冻结尺寸分桶

```powershell
python tools/finalize_buckets.py `
    --train-stats outputs/reports/dataset_size_analysis/train/stats.json `
    --val-stats   outputs/reports/dataset_size_analysis/val/stats.json `
    --freeze
```

产物：`configs/size_buckets.json`（`frozen: true`）+ `outputs/reports/bucket_decision.md`

> `--freeze` 表示"我确认采用推荐方案"。不加则只生成 `pending_confirmation`。
> **一旦冻结，禁止在看到模型指标后回来改边界。**

### 3.3 检查序列泄漏

```powershell
python tools/check_sequence_split.py `
    --train datasets/VisDrone/raw/VisDrone2019-DET-train/annotations `
    --val   datasets/VisDrone/raw/VisDrone2019-DET-val/annotations

python tools/resolve_split_leakage.py `
    --train datasets/VisDrone/raw/VisDrone2019-DET-train/annotations `
    --val   datasets/VisDrone/raw/VisDrone2019-DET-val/annotations
```

第一条若输出 `FAIL`（官方 train/val 有 24 个共享序列），
第二条会算出两种修法的代价并生成 `exclude_sequences.json`。

### 3.4 转换标注为 YOLO 格式

```powershell
# val（不排除任何图，它是考卷）
python tools/visdrone2yolo.py --split val `
    --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-val/annotations `
    --images  datasets/VisDrone/processed/val/images `
    --size-mode images

# train（排除泄漏序列）
python tools/visdrone2yolo.py --split train `
    --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-train/annotations `
    --images  datasets/VisDrone/processed/train/images `
    --size-mode images `
    --exclude-seqs outputs/reports/split_check/exclude_sequences.json
```

**必须看输出的计数表**，期望：

| 计数器 | val | train |
|---|---|---|
| 写出标签文件 | 548 | 6,174 |
| 保留框 | 8,844 | 74,844 |
| 丢弃 score=0 | 0 | 0 |
| 排除（泄漏） | 0 | 297 |

### 3.5 生成 dataset.yaml

```powershell
python tools/make_dataset_yaml.py
```

产物：`configs/dataset.yaml` + SHA-256 记录。
**B1 和 B2 必须用同一份，对比时校验 hash 一致。**

---

## 4. 自检（训练前必做，18 项）

```powershell
python tools/verify_pipeline.py
```

期望最后两行：
```
错误 0  警告 0
=> 可以进入训练前准备
```

检查内容包括：标签格式、class_id、坐标范围、宽高比、空标签、泄漏序列是否清干净、
`dataset.yaml` hash、分桶是否连续、图片是否存在。

**任何一项 FAIL 都不要开始训练**——否则会训练几小时后才发现问题是数据错了。

### 4.1 目检（可选但强烈建议）

```powershell
# 整体：20 张图，看框在图里的位置对不对
python tools/overlay_check.py --split val --n 20 --images datasets/VisDrone/processed/val/images

# 放大：把每个框裁出来放大 8 倍，看框里到底是不是人
python tools/zoom_check.py --split val --n 12 --per-image 6
```

打开 `outputs/reports/overlay/val_zoom_grid.png`，**肉眼确认红框中央有人形**。
这一步能抓住"框套在车上/空地上"这类算术查不出的错误。

---

## 5. 跑实验（三档 baseline）

### 5.1 B0 零样本参照（1–2 分钟，不训练）

```powershell
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"
python tools/run_b0_baseline.py --device 0
```

**实测结果**（已跑过）：mAP@50 = **0.0286**

读法：COCO 是平视、VisDrone 是俯视，域差异巨大 → 必须用航拍数据微调。
**B0 不参与"提升倍数"计算**，只写在报告的"背景"一节。

### 5.2 Gate 2 冒烟测试（10 分钟，先验管线）

```powershell
python tools/train_smoke.py --epochs 10 --imgsz 640 --batch 8 --workers 0
```

**判据**：10 epoch 后 mAP@50 > **0.10**。
达不到就别往下走，回去查标签格式（90% 是 bbox 当成 x1y1x2y2 了）。

> 实测：**1 epoch 就到 0.124**，所以这个闸很容易过。

### 5.3 B1 受控基线（约 10 小时，640 输入）

```powershell
python tools/train_smoke.py --epochs 100 --imgsz 640 --batch 8 --workers 0
```

`train_smoke.py` 在这里当通用训练入口用（它会顺带打印 Gate 2 判定）。

### 5.4 B2 改进模型 H1（约 24.5 小时，1280 输入）

```powershell
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"
python -c "
from ultralytics import YOLO
YOLO('yolov8n.pt').train(
    data='configs/dataset.yaml', epochs=100, imgsz=1280,
    batch=4, device=0, workers=0, amp=True, seed=42,
    project='outputs/runs', name='B2_h1_1280')
"
```

**实测约束**（已探测）：1280/batch=4 峰值显存 **4.5 GB**，8 GB 卡余量充足。

---

## 6. 长任务怎么跑（10–25 小时）

训练必须**在后台跑**，否则关掉窗口就断了。

### 方式 A：本机后台（推荐）

```powershell
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"
Start-Process powershell -ArgumentList "-NoExit", "-Command",
  "cd 'C:\Users\celle\Downloads\YOLO'; `$env:YOLO_CONFIG_DIR='C:\Users\celle\Downloads\YOLO\outputs\.ultralytics'; python tools/train_smoke.py --epochs 100 --imgsz 640 --batch 8 --workers 0 *>&1 | Tee-Object outputs\logs\B1_640.log"
```

日志写到 `outputs\logs\`。**训练期间不要关电脑、不要让它睡眠。**

### 方式 B：随时查进度

```powershell
# 看 epoch 进度（最后一行的 time 是累计秒数）
Get-Content outputs/runs/smoke_test/results.csv -Tail 3

# 看 GPU 占用
nvidia-smi --query-gpu=utilization.gpu,memory.used,temperature.gpu --format=csv
```

### 方式 C：中断后恢复

Ultralytics 会在 `outputs/runs/<name>/weights/last.pt` 存最新权重：

```powershell
python -c "
from ultralytics import YOLO
YOLO('outputs/runs/smoke_test/weights/last.pt').train(
    data='configs/dataset.yaml', epochs=100, imgsz=640, batch=8,
    device=0, workers=0, amp=True, resume=True)
"
```

---

## 7. 跑完之后看什么

### 7.1 训练曲线

```powershell
# 训练日志（含 loss、mAP 随 epoch 变化）
Get-Content outputs/runs/smoke_test/results.csv
```

关键列：`train/box_loss`（应下降）、`metrics/mAP50(B)`（应上升）。

### 7.2 收敛判据

`results.csv` 最后 10 个 epoch 的 mAP50 波动 < 1% → 认为收敛。
否则继续训或调整。

### 7.3 对比 B1 vs B2

```powershell
# 两个模型必须用同一个 dataset.yaml（校验 hash）
python tools/verify_pipeline.py
```

分别记录：
- mAP@50
- A1 / A2 / A3+ 分桶 AP（需按桶筛 GT 重跑 val）
- Recall、Precision
- MAE、ME（逐图人头数误差）

**H1 判据**：val mAP@50 绝对提升 ≥ +5.0 pp，且 A1+A2 recall ≥ +8.0 pp。

---

## 8. 常见报错对照表

| 报错 | 原因 | 解法 |
|---|---|---|
| `PermissionError: AppData\Roaming\Ultralytics` | 配置目录不可写 | 设 `$env:YOLO_CONFIG_DIR` 到工作区 |
| `PermissionError: [WinError 5]` 在 `multiprocessing` | 标签缓存用命名管道被拒 | 加 `--workers 0` |
| `No module named 'ultralytics'` | 没装 | `pip install ultralytics` |
| `cuda.is_available() == False` | 装了 CPU 版 torch | 用 cu128 源重装 torch |
| `FileNotFoundError: dataset.yaml` | 没生成配置 | `python tools/make_dataset_yaml.py` |
| 训练 mAP 一直 0.00 | bbox 格式错（当成 xyxy） | 回 3.4 重转，用 zoom_check 目检 |
| `CUDA out of memory` | batch 太大 | 降 batch 或 imgsz |
| 下载超时 | huggingface.co 不通 | 脚本已优先用 hf-mirror，重跑即可 |

---

## 9. 完整命令清单（照着复制）

```powershell
# ---- 一次性环境 ----
pip install numpy opencv-python matplotlib pyyaml
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
pip install ultralytics
python -c "import torch; print(torch.cuda.is_available())"

# ---- 每个新窗口 ----
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"
cd C:\Users\celle\Downloads\YOLO

# ---- 数据（约 25 分钟）----
python tools/fetch_visdrone_annotations.py --splits val train
python tools/fetch_visdrone_images.py --split val --workers 8
python tools/fetch_visdrone_images.py --split train --workers 12

# ---- 转换（约 5 分钟）----
python tools/analyze_bbox_sizes.py --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-val/annotations --out outputs/reports/dataset_size_analysis/val
python tools/analyze_bbox_sizes.py --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-train/annotations --out outputs/reports/dataset_size_analysis/train
python tools/finalize_buckets.py --train-stats outputs/reports/dataset_size_analysis/train/stats.json --val-stats outputs/reports/dataset_size_analysis/val/stats.json --freeze
python tools/check_sequence_split.py --train datasets/VisDrone/raw/VisDrone2019-DET-train/annotations --val datasets/VisDrone/raw/VisDrone2019-DET-val/annotations
python tools/resolve_split_leakage.py --train datasets/VisDrone/raw/VisDrone2019-DET-train/annotations --val datasets/VisDrone/raw/VisDrone2019-DET-val/annotations
python tools/visdrone2yolo.py --split val --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-val/annotations --images datasets/VisDrone/processed/val/images --size-mode images
python tools/visdrone2yolo.py --split train --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-train/annotations --images datasets/VisDrone/processed/train/images --size-mode images --exclude-seqs outputs/reports/split_check/exclude_sequences.json
python tools/make_dataset_yaml.py

# ---- 自检 ----
python tools/verify_pipeline.py
python tools/overlay_check.py --split val --n 20 --images datasets/VisDrone/processed/val/images
python tools/zoom_check.py --split val --n 12 --per-image 6

# ---- 实验 ----
python tools/run_b0_baseline.py --device 0              # 2 分钟
python tools/train_smoke.py --epochs 10 --imgsz 640 --batch 8 --workers 0   # 10 分钟
python tools/train_smoke.py --epochs 100 --imgsz 640 --batch 8 --workers 0  # 10 小时
```

---

## 10. 目录速查

| 想看什么 | 去哪 |
|---|---|
| 需求文档 | `docs/PRD_v1.1.md` |
| Phase 1 完整结果 | `docs/Phase1_Checklist.md` |
| 数据集规格 | `outputs/reports/dataset_spec.md` |
| 分桶决策依据 | `outputs/reports/bucket_decision.md` |
| 序列泄漏处理 | `outputs/reports/split_check/leakage_resolution.md` |
| 显存/耗时实测 | `outputs/reports/vram_and_timing.md` |
| 目检图 | `outputs/reports/overlay/*_grid.png` |
| 训练产物 | `outputs/runs/<name>/` |
| 数据配置 | `configs/dataset.yaml` |
| 分桶配置 | `configs/size_buckets.json` |
