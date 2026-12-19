# UAV 无人机俯视行人计数系统

> 课程项目 · 基于 YOLOv8 的航拍行人检测与计数
> **当前状态：Phase 1–5 完成。B1 (640) 与 B2 (1280) 均训满 100/100 轮；视频流水线与跟踪已实现。**

📖 **怎么运行 → 看 [`docs/RUN.md`](docs/RUN.md)**（从装依赖到跑出结果的完整步骤）

---

## 这个项目做什么

在无人机俯拍图像/视频中检测行人、画框、**统计当前帧的人数**。

**不做什么**（明确的范围限制）：不做人脸识别、不做人员重识别、不识别个体身份。

---

## 当前进展（如实记录）

| 阶段 | 状态 | 说明 |
|---|---|---|
| Phase 1 数据地基 | ✅ **已完成** | 标注转换、分桶、泄漏检查、目检全部通过 |
| Phase 2 基线训练（B1 640） | ✅ **100/100 轮完成** | mAP50 **0.4208**；mAP50-95 0.1853 |
| Phase 4 H1（B2 1280） | ✅ **100/100 轮完成** | mAP50 **0.6341**；mAP50-95 0.3216 |
| Phase 3 视频流水线 | ✅ **已完成** | `demo_video.py` 逐帧检测+计数；F1/F2/F3 已报 |
| Phase 5 跟踪与评测 | ✅ **已完成** | ORB 单应运动补偿 + IoU 关联；VID 序列 ID switch 0.59% |

> 本仓库**不含**数据集、模型权重与 mp4（体积大 / 第三方版权），详见 `.gitignore`。
> `outputs/reports/` 保留了实验证据（数据规格、分桶决策、泄漏检查、目检图、指标）。

### 最终结果（val 548 张 / 8,844 行人框，两者均 100 轮）

| 指标 | B1 (640) | B2 (1280) | Δ |
|---|---|---|---|
| **mAP@50** | 0.4208 | **0.6341** | **+21.33 pp** |
| mAP@50:95 | 0.1853 | 0.3216 | +13.63 pp |
| Precision | 0.5651 | 0.7038 | +13.87 pp |
| Recall | 0.3826 | 0.5591 | +17.65 pp |
| 计数 MAE (best conf) | 6.95 | **5.18** | −1.77 |
| 计数 ME | +1.10 | **+0.24** | |

分桶 mAP50（A1<16px / A2 16–32 / A3+ ≥32）：
B1 0.0032 / 0.1076 / 0.5430 → B2 0.0206 / 0.2517 / 0.5892

视频流水线（35 帧重建序列，1360×765，RTX 5050）：
B2 F1=28.97 fps, F2=18.39 fps, F3=3.68×；B1 F1=46.20 fps, F2=25.37 fps, F3=5.08×


### 已完成的关键结论

| 项 | 结果 |
|---|---|
| VisDrone 标注格式 | 8 字段，`x_min,y_min,w,h,score,category,trunc,occ`（官方规范 + 实测双向确认） |
| val 标注 / 图片 | **548 / 548** ✅ |
| train 标注 / 图片 | **6,471 / 6,174** ✅（297 张因泄漏排除） |
| val 行人框数 | **8,844**（cat=1 且 score=1） |
| train 行人框数 | **74,844** |
| 原图高度中位数 | val **28 px** / train **25 px** |
| 原图分辨率 | val: 1360×765 (74.5%) / 960×540 (22.1%)；train: 1400×1050 (40.5%) / 1400×788 (21.0%) |
| 尺寸分桶 | A1(<16) / A2(16–32) / A3+(≥32)，**A4 因 val 仅 3.43% 被合并** |
| 序列泄漏 | 官方 train/val 共享 **24 个序列**（影响 val 28 图）→ 已从 train 侧排除 297 图 |
| 管线自检 | **18 项 PASS，0 错误 0 警告** |
| GPU | RTX 5050 Laptop，8 GB，CC 12.0 |
| torch | **2.11.0+cu128，CUDA 可用** ✅ |
| **B0 零样本参照** | mAP@50 = **0.0286**（域差异证据，不参与提升计算） |
| **Gate 2 冒烟测试** | mAP@50 = **0.124**（1 epoch，判据 >0.10）✅ |
| **1280 显存实测** | batch=4 峰值 **4.5 GB**，单 epoch 881.8 s |

---

## 网页版演示（上传即出结果）

`powershell
python tools/web_demo.py
# 浏览器打开 http://127.0.0.1:7860
`

上传图片/视频 → 选模型与 imgsz/conf → 页面显示带框结果和人数（视频自动转 H.264 可播放）。
详细用法见 [README_zh.md](README_zh.md) 第 3.4 节。

---

## 快速开始

**完整步骤见 [`docs/RUN.md`](docs/RUN.md)。** 最短路径（数据已就位的机器）：

```powershell
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"

# 自检（18 项，训练前必做）
python tools/verify_pipeline.py

# B0 零样本参照（约 2 分钟）
python tools/run_b0_baseline.py --device 0

# Gate 2 冒烟测试（约 10 分钟）
python tools/train_smoke.py --epochs 10 --imgsz 640 --batch 8 --workers 0

# B1 正式训练（约 10 小时）
python tools/train_smoke.py --epochs 100 --imgsz 640 --batch 8 --workers 0
```

从零开始（含下载数据）的完整流程，见 `docs/RUN.md` 第 9 节的命令清单。

---

## 目录结构

```
UAV-Pedestrian-Counting/
├── configs/
│   ├── dataset.yaml              # Ultralytics 数据配置（含 SHA-256 记录）
│   └── size_buckets.json         # 尺寸分桶定义（frozen: true）
├── datasets/
│   └── VisDrone/
│       ├── raw/                  # 官方标注（未改）
│       └── processed/            # YOLO 格式（labels + images 同名配对）
│           ├── train/            # 6,174 标签（1,082 空）+ 6,174 图
│           └── val/              # 548 标签（28 空）+ 548 图
├── docs/
│   ├── PRD_v1.1.md               # 需求文档（技术口径修订版）
│   ├── Phase1_Checklist.md       # Phase 1 结果 + Gate 1/2 验收
│   └── RUN.md                    # **怎么运行（从装依赖到出结果）**
├── outputs/
│   ├── reports/
│   │   ├── dataset_spec.md       # 标注格式规格书
│   │   ├── bucket_decision.md    # 分桶决策依据
│   │   ├── vram_and_timing.md    # 显存/耗时实测
│   │   ├── b0_zeroshot.md        # B0 零样本参照结果
│   │   ├── dataset_size_analysis/{val,train}/   # 尺寸统计 + 直方图
│   │   ├── split_check/          # 泄漏检查与处理方案
│   │   ├── effective_scale/      # 各 imgsz 下的目标尺度
│   │   ├── convert/              # 转换计数表
│   │   └── overlay/              # 目检拼图（整体 + 放大）
│   └── runs/                     # 训练产物（weights / results.csv）
├── tools/                        # 15 个脚本，见 docs/RUN.md
├── requirements.txt
└── README.md
```

---

## 三个必须知道的坑（都是实测踩到的）

### 1. bbox 是 `左上角 + 宽高`，不是 `左上角 + 右下角`

```python
# ❌ 错：把它当 xyxy
x1, y1, x2, y2 = vals[:4]
w, h = x2 - x1, y2 - y1          # w/h 巨大 → mAP 掉到 0.0x

# ✅ 对：VisDrone = left, top, width, height
x_min, y_min, w, h = vals[:4]
xc = (x_min + w / 2) / img_w
```

这类错误**代码不报错**，只会让 mAP 莫名其妙很低。

### 2. `score == 0` 必须丢弃，`category == 0` 绝不当标签

官方定义：`score=0` 表示该框在评测时按忽略处理；`category=0` 是 ignored regions。
val 里有 **1,378 个 ignored region 框**——不排除会被当成目标训练。

### 3. 官方 train/val 有 24 个共享序列

不是我们切错了，是 VisDrone 官方发布时就这样。已从 train 侧排除 297 图消除泄漏。
不处理的话，val 里 5.11% 的图可能出现在训练集，B1/B2 的差值会混入噪声。

---

## 进度

- [x] ~~实测原图分辨率~~ → val 1360×765 为主(74.5%)，train 1400×1050 为主(40.5%)
- [x] ~~下载全部图像~~ → train 6,174 张 / val 548 张，全部就位
- [x] ~~补齐 train 缺失的 133 个标注~~ → 已补齐
- [x] ~~有图片后重跑 overlay/zoom 目检~~ → 已通过（见 `outputs/reports/overlay/`）
- [x] ~~装 CUDA 版 torch~~ → torch 2.11.0+cu128，CUDA 可用
- [x] ~~Gate 2 冒烟测试~~ → 1 epoch mAP50 = 0.124 ✅
- [x] ~~B0 零样本参照~~ → mAP50 = 0.0286
- [x] ~~1280 显存实测~~ → batch=4 峰值 4.5 GB
- [ ] **B1 正式训练**（100 epoch，约 10 小时）← 下一步
- [ ] **B2 改进模型 H1**（1280 输入，约 24.5 小时）
- [ ] 分桶 AP 评测脚本（A1/A2/A3+ 分别报）
- [ ] 计数 MAE / ME 评测
- [ ] 视频流水线（Phase 3）
- [ ] 跟踪 + 相机运动补偿 + FI（Phase 5）
- [ ] 错误分析 4 张图（D-08）

---

## 三个实测数字，别记错

| 数字 | 含义 | 能不能写进报告当"模型效果" |
|---|---|---|
| **0.0286** | B0 零样本（COCO 权重直接推理） | ✅ 可写，但只能写在"域差异/背景"一节 |
| **0.124** | Gate 2 冒烟（1 epoch，640） | ❌ **不能**，只跑了 1 epoch |
| **0.340** | 1280 冒烟（1 epoch，batch=4） | ❌ **不能**，同上 |

**真正能写的是 B1 与 B2 训练到收敛后的数字。**

---

## 数据来源与许可

- 数据集：[VisDrone2019](https://github.com/VisDrone/VisDrone-Dataset)（天津大学 AISKYEYE 团队）
- 本项目实际取数：HuggingFace 镜像 `jeyanthangj2004/Visdrone-raw`
- 仅用于学术研究，遵守 [VisDrone 使用条款](https://github.com/VisDrone/VisDrone-Dataset)
