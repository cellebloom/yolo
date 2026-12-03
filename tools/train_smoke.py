"""
tools/train_smoke.py
================================================================
【这个脚本干什么】

Phase 2 的第一道闸（Gate 2）：用极小配置跑 10 个 epoch，验证
"数据 + 标签 + 路径"三者接得上，而**不是**为了得到一个好模型。

【为什么必须先跑这个】
如果标签格式或路径有错，完整训练（100 epoch × 数小时）会跑完才暴露问题。
10 epoch 的冒烟测试只要十几分钟，就能回答：

    mAP@50 是否从 0 开始正常上升？

  - 若 10 epoch 后 mAP@50 > 0.10  → 数据管线正确，进入正式训练
  - 若仍 ≈ 0.00 且 loss 不降     → 标签格式/路径有错，回 Phase 1 复查
                                    （90% 的情况是 bbox 格式当成 x1y1x2y2）

【这个脚本不做什么】
  - 不做超参搜索
  - 不产生任何可写进报告的指标（epoch 数太少，mAP 没有意义）
  - 不自动开始完整训练（避免误触发长时间任务）

【前置条件】
  1. ultralytics + CUDA 版 torch 已装
  2. configs/dataset.yaml 已生成且图片齐全（跑 verify_pipeline.py 确认）

【用法】
  python tools/train_smoke.py                    # 自动检测设备
  python tools/train_smoke.py --device cpu       # 无 GPU 时（很慢，仅验证管线）
  python tools/train_smoke.py --epochs 3         # 更快的一轮验证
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

# Ultralytics 默认把配置/权重缓存写到 ~/AppData/Roaming/Ultralytics，
# 在受限沙箱下常被拒绝。统一重定向到工作区内，避免权限问题。
_CFG = Path("outputs/.ultralytics").resolve()
_CFG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CFG))

GATE_MAP50 = 0.10          # Gate 2 判据
DATASET_YAML = Path("configs/dataset.yaml")


def preflight() -> tuple[bool, str]:
    """开跑前的硬性检查。返回 (能否训练, 说明)。"""
    try:
        import torch
        import ultralytics
    except ImportError as e:
        return False, f"缺少依赖：{e}\n请先安装 ultralytics 与 CUDA 版 torch"

    if not DATASET_YAML.exists():
        return False, f"找不到 {DATASET_YAML}，先跑 tools/make_dataset_yaml.py"

    # 关键：图片必须真的在
    import yaml
    cfg = yaml.safe_load(DATASET_YAML.read_text(encoding="utf-8"))
    root = Path(cfg["path"])
    for split in ("train", "val"):
        d = root / cfg[split]
        n = len([p for p in d.glob("*.jpg")]) if d.exists() else 0
        if n == 0:
            return False, f"{split} 图片目录为空: {d}\n先跑 tools/fetch_visdrone_images.py"

    return True, f"torch {torch.__version__}, ultralytics {ultralytics.__version__}"


def main() -> None:
    ap = argparse.ArgumentParser(description="Gate 2 冒烟测试")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="", help="留空=自动；cpu；0")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out", default="outputs/reports/smoke_test.json")
    args = ap.parse_args()

    ok, msg = preflight()
    print("=" * 66)
    print("Gate 2 冒烟测试")
    print("=" * 66)
    print(f"环境: {msg}")
    if not ok:
        print("\n[不可开始] 上面的问题修完再跑。")
        raise SystemExit(1)

    import torch
    device = args.device or ("0" if torch.cuda.is_available() else "cpu")
    print(f"设备: {device}"
          + (f" ({torch.cuda.get_device_name(0)})" if device == "0" else ""))
    print(f"配置: model={args.model} epochs={args.epochs} imgsz={args.imgsz} "
          f"batch={args.batch}")
    print("\n注意：本测试的 mAP 数值不可写进报告（epoch 太少）。")
    print("     它只用来回答「数据管线通不通」。\n")

    from ultralytics import YOLO

    model = YOLO(args.model)
    results = model.train(
        data=str(DATASET_YAML),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        seed=42,
        deterministic=True,
        project="outputs/runs",
        name="smoke_test",
        exist_ok=True,
        verbose=True,
    )

    # 读结果
    metrics = {}
    try:
        rd = Path(results.save_dir) / "results.csv"
        if rd.exists():
            import csv
            rows = list(csv.DictReader(rd.open(encoding="utf-8")))
            if rows:
                last = rows[-1]
                for k, v in last.items():
                    kk = k.strip()
                    if kk.startswith("metrics/mAP50(B)"):
                        metrics["mAP50"] = float(v)
                    elif kk.startswith("metrics/mAP50-95(B)"):
                        metrics["mAP50_95"] = float(v)
                    elif kk.startswith("metrics/precision(B)"):
                        metrics["precision"] = float(v)
                    elif kk.startswith("metrics/recall(B)"):
                        metrics["recall"] = float(v)
    except Exception as e:
        print(f"(读取 results.csv 失败: {e})")

    passed = metrics.get("mAP50", 0.0) > GATE_MAP50

    payload = {
        "gate": "Gate 2 - smoke test",
        "config": {
            "model": args.model, "epochs": args.epochs,
            "imgsz": args.imgsz, "batch": args.batch, "device": device,
        },
        "metrics": metrics,
        "threshold": GATE_MAP50,
        "PASS": passed,
        "disclaimer": (
            "本结果仅用于验证数据管线，epoch 数远不足以收敛，"
            "mAP 数值不得作为模型性能写入报告"
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 66)
    for k, v in metrics.items():
        print(f"  {k}: {v:.4f}")
    print("-" * 66)
    if passed:
        print(f"✅ Gate 2 通过（mAP50 = {metrics.get('mAP50', 0):.4f} > {GATE_MAP50}）")
        print("   → 数据管线正确，可以开始正式训练 B1")
    else:
        print(f"❌ Gate 2 未通过（mAP50 = {metrics.get('mAP50', 0):.4f} ≤ {GATE_MAP50}）")
        print("   → 不要继续调参，先回 Phase 1 检查：")
        print("     1. bbox 是否误当成 x1,y1,x2,y2（应用 x_min,y_min,w,h）")
        print("     2. dataset.yaml 的 path / train / val 是否正确")
        print("     3. labels 与 images 是否同名配对")
    print(f"\n记录: {out}")


if __name__ == "__main__":
    main()
