"""
tools/run_b0_baseline.py
================================================================
【这个脚本干什么】

跑 **B0：COCO 预训练零样本参照**。

用官方 `yolov8n.pt`（在 COCO 上训练的 80 类模型）直接在我们的
VisDrone val 集上评估，只保留 COCO 的 `person` 类。

【为什么这一档很重要，又为什么它不算"实验组"】

COCO 是**平视**拍摄的行人（街道、室内），VisDrone 是**俯视**航拍。
同一个"人"，在两种视角下的像素特征差别极大。
B0 的价值是**量化这个域差异有多大**——通常是 mAP 接近 0。

但它**绝对不能用来算"提升倍数"**：
    ❌ "零样本 0.01 → 微调 0.35，提升 35 倍"   ← 这是误导
    ✅ 正确对照是 B1（同样微调、640 输入）
因为评委一定会问：为什么不拿一个在 VisDrone 上训过的同配置模型当基准？

【耗时】
548 张图、单模型，约 1–2 分钟（GPU）。不训练。

【用法】
  python tools/run_b0_baseline.py
  python tools/run_b0_baseline.py --imgsz 640 --device 0

【输出】
  outputs/runs/b0_zeroshot/          Ultralytics 原始结果
  outputs/reports/b0_zeroshot.md     摘要（含"不参与提升计算"的声明）
================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# Ultralytics 默认写 AppData\Roaming，受限环境下会被拒；重定向到工作区
_CFG = Path("outputs/.ultralytics").resolve()
_CFG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CFG))

DATASET_YAML = Path("configs/dataset.yaml")


def main() -> None:
    ap = argparse.ArgumentParser(description="B0: COCO 零样本参照评估")
    ap.add_argument("--weights", default="yolov8n.pt")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="", help="留空=自动；cpu；0")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out-md", default="outputs/reports/b0_zeroshot.md")
    args = ap.parse_args()

    if not DATASET_YAML.exists():
        raise SystemExit(f"[FATAL] 找不到 {DATASET_YAML}，先跑 tools/make_dataset_yaml.py")

    import torch
    from ultralytics import YOLO

    device = args.device or ("0" if torch.cuda.is_available() else "cpu")

    print("=" * 66)
    print("B0 — COCO 零样本参照（不训练）")
    print("=" * 66)
    print(f"权重: {args.weights}   imgsz={args.imgsz}   batch={args.batch}   device={device}")
    print("说明：COCO 是平视视角，VisDrone 是俯视航拍，预期 mAP 极低。")
    print("      这一档只用来量化域差异，不参与『提升』计算。\n")

    model = YOLO(args.weights)

    # classes=[0] → COCO 的 person 类，与我们的 pedestrian 索引恰好都是 0
    metrics = model.val(
        data=str(DATASET_YAML),
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        conf=0.001,
        iou=0.7,
        classes=[0],
        single_cls=True,          # 只用 0 类，避免与 COCO 80 类摩擦
        project="outputs/runs",
        name="b0_zeroshot",
        exist_ok=True,
        plots=True,
    )

    # 提取关键指标
    res = {}
    try:
        box = metrics.box
        res["mAP50"] = float(box.map50)
        res["mAP50_95"] = float(box.map)
        res["precision_mean"] = float(box.mp)
        res["recall_mean"] = float(box.mr)
    except Exception as e:
        print(f"(提取 box 指标失败: {e})")

    # 逐类别（此任务只有 1 类）
    try:
        res["per_class"] = {
            "names": list(metrics.names.values()) if isinstance(metrics.names, dict)
                     else list(metrics.names),
            "maps": [float(x) for x in np.ravel(metrics.box.maps)],
        }
    except Exception:
        pass

    payload = {
        "baseline": "B0",
        "config": {
            "weights": args.weights, "imgsz": args.imgsz,
            "batch": args.batch, "device": device,
            "conf": 0.001, "iou": 0.7, "classes": [0], "trained": False,
        },
        "metrics": res,
        "role": "域差异参照；不参与『提升百分比』计算",
        "caveat": "COCO 平视 vs VisDrone 俯视，mAP 低是域差异所致，不代表模型能力",
    }

    out_json = Path("outputs/reports/b0_zeroshot.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    m50 = res.get("mAP50", float("nan"))
    m5095 = res.get("mAP50_95", float("nan"))
    p = res.get("precision_mean", float("nan"))
    r = res.get("recall_mean", float("nan"))

    md = f"""# B0 — COCO 零样本参照

> 由 `tools/run_b0_baseline.py` 生成。**未训练**，直接推理官方 COCO 权重。

## 1. 配置

| 项 | 值 |
|---|---|
| 权重 | `{args.weights}`（COCO 预训练） |
| imgsz | {args.imgsz} |
| batch | {args.batch} |
| device | {device} |
| conf / iou | 0.001 / 0.7 |
| 类别 | 仅 COCO `person`（class 0） |
| 训练 | **无** |

## 2. 结果（VisDrone val，548 张 / 8,844 框）

| 指标 | 值 |
|---|---|
| mAP@50 | **{m50:.4f}** |
| mAP@50:95 | {m5095:.4f} |
| Precision | {p:.4f} |
| Recall | {r:.4f} |

## 3. 怎么解读

**这一档的作用是量化"域差异"，不是评价模型好坏。**

COCO 的行人是**平视**（街道、室内、行人站立高度）；
VisDrone 是**俯视航拍**（几十米高空，人只有 10–40 像素，只能看到头顶）。

同一个"人"，在两种视角下的像素特征几乎不重叠。所以 mAP 很低是**预期内的结果**，
它恰恰证明"必须用航拍数据微调"这件事是必要的。

## 4. ⚠️ 绝对不能这样用

```
❌ "零样本 mAP {m50:.3f} → 微调后 0.35，提升 {35/max(m50,1e-6):.0f} 倍"
```

这是**误导**。正确对照是 **B1**（同样微调、640 输入、同训练预算）。
评委一定会问："为什么不拿一个在 VisDrone 上训过的同配置模型当基准？"

**B0 只写在报告的"背景/域差异"一节，不写进"改进效果"一节。**

## 5. 局限

1. 仅单模型（yolov8n）、单输入尺寸，未做多尺度。
2. 未尝试 COCO 类别重映射（如把 bicycle 也当人）——那会污染指标。
3. 不能据此推断"YOLO 不适合航拍"，只能说"零样本迁移不行"。
"""
    Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out_md).write_text(md, encoding="utf-8")

    print("-" * 66)
    print(f"  mAP@50   : {m50:.4f}")
    print(f"  mAP@50:95: {m5095:.4f}")
    print(f"  Precision: {p:.4f}")
    print(f"  Recall   : {r:.4f}")
    print("-" * 66)
    print("提醒：此结果只用于说明域差异，不参与『提升』计算。")
    print(f"输出: {args.out_md}")


if __name__ == "__main__":
    import numpy as np  # 延迟导入，避免无谓启动开销
    main()
