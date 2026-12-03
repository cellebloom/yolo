# 显存与耗时实测（Phase 2 前置）

> 目的：用真实训练步回答 PRD 遗留问题 **A-08（8GB 显存能跑多大 imgsz/batch）**，
> 并给 H1（1280 输入）的成本提供实测依据。
>
> ⚠️ **本文件中的 mAP 一律不可作为验收数据**：只跑了 1 epoch，模型远未收敛。
> 它只能说明"管线通了"和"1280 比 640 在起步阶段更快上升"，不能说明最终效果。

---

## 1. 硬件

| 项 | 值 |
|---|---|
| GPU | NVIDIA GeForce RTX 5050 Laptop GPU |
| 显存 | 8,151 MiB（约 8 GB） |
| Compute Capability | **12.0（Blackwell）** |
| 驱动 / CUDA | 592.15 / CUDA 13.1 |
| PyTorch | **2.11.0+cu128**（原为 2.13.0+cpu，已替换） |
| Ultralytics | 8.3.186 |
| 模型 | yolov8n.pt |
| AMP | 开启 |

---

## 2. 实测结果

| 配置 | batch | 单 epoch 墙钟 | 峰值显存 | 1 epoch 后 mAP50 |
|---|---|---|---|---|
| imgsz=640 | 8 | **355.6 s**（5.9 min） | 未记录 | 0.124 |
| **imgsz=1280** | **4** | **881.8 s**（14.7 min） | **4.5 GB** | **0.340** |

### 2.1 显存结论（A-08 关闭）

`imgsz=1280, batch=4, AMP=true` 峰值显存 **4.5 GB**，在 8 GB 卡上**余量充足**（约 3.5 GB）。

**因此 PRD 原来的估算偏保守**：原估"1280/batch=4 约 7 GB、接近上限"，实测只用了 4.5 GB。
可以尝试 `batch=8`（估算约 7–8 GB，需实测确认），或维持 batch=4 以保证稳定。

### 2.2 耗时结论

1280 的单 epoch 时间是 640 的 **2.48 倍**（881.8 / 355.6），低于 PRD 预估的 3.5–4 倍。

**按 100 epoch 估算整轮训练**：

| 配置 | 预估总时长 |
|---|---|
| B1（640/batch=8） | 约 **9.9 小时** |
| B2（1280/batch=4） | 约 **24.5 小时** |

> 这是等 epoch 比较。若改按实际样本吞吐，1280 每 epoch 处理量更少（batch 减半），
> 但 epoch 定义不变，所以上面的换算成立。

---

## 3. 1 epoch 的初步信号（**不可作验收数据**）

| imgsz | mAP50 | mAP50-95 | Precision | Recall |
|---|---|---|---|---|
| 640 | 0.1242 | 0.0408 | 0.230 | 0.197 |
| **1280** | **0.3396** | **0.1487** | **0.490** | **0.335** |

**观察**：1280 在第一轮就比 640 高出 **+21.6 pp mAP50**、Recall 高 **+13.8 pp**。

**这个方向与 §4-A 的像素账预测一致**（640 输入下 train 有 30.9% 的框落在 stride=8 以下，1280 降到 5.6%）。

**但必须严格限定解读**：

1. **只有 1 epoch**，两者都远未收敛。随着训练继续，640 的 mAP 会大幅上升，差距很可能缩小。
2. 未做多次重复，未固定随机波动范围。
3. 这可能只是"1280 起步学得更快"，**不等于最终精度更高**。
4. 因此：**H1 是否成立，必须等 B1 与 B2 都训练至收敛后用同一 val 集对比才能判定。**

---

## 4. 对 H1 判据的含义

PRD §A.1 的判据「val mAP@50 绝对提升 ≥ +5.0 pp」**保持不变**——因为这个初步信号远大于 5 pp，
说明判据不算苛刻；但**绝不能用 1 epoch 的数字去宣称达成**。

真正的判定流程：

```
B1（640, 100 epoch, 收敛）→ 记录 mAP50 / A1-A2 recall
B2（1280, 100 epoch, 同预算）→ 记录同指标
Δ = B2 - B1，按 §A.1 判据裁决
```

---

## 5. 副产品：环境问题与解法

训练时遇到两个非算法问题，已记录以免重复踩：

| 问题 | 现象 | 解法 |
|---|---|---|
| Ultralytics 配置目录被拒 | `PermissionError: AppData\Roaming\Ultralytics` | 设 `YOLO_CONFIG_DIR` 到工作区内 |
| 标签缓存用 multiprocessing 建命名管道 | `PermissionError: [WinError 5]` | 设 `workers=0`，或在完整权限下运行 |

`tools/train_smoke.py` 已内置第一条（自动设 `YOLO_CONFIG_DIR`）。

---

## 6. 复现命令

```powershell
$env:YOLO_CONFIG_DIR = "C:\Users\celle\Downloads\YOLO\outputs\.ultralytics"

# 640 基线冒烟（Gate 2）
python tools/train_smoke.py --epochs 10 --imgsz 640 --batch 8 --workers 0

# 1280 显存/耗时探测
python -c "from ultralytics import YOLO; YOLO('yolov8n.pt').train(data='configs/dataset.yaml', epochs=1, imgsz=1280, batch=4, device=0, workers=0, amp=True, project='outputs/runs', name='vram_test_1280')"
```
