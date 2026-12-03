"""
tools/train_b2.py
================================================================
【这个脚本干什么】

启动 **B2 改进模型（H1：1280 输入）** 训练。

和 B1 的唯一区别就是 `imgsz=1280`、`batch=4`。
其他所有超参（seed、epochs、patience、optimizer=auto、确定性）**必须与 B1 完全一致**，
否则对比就不公平——你无法分清提升是来自分辨率还是来自别的参数。

【为什么 batch 从 16 降到 4】
显存。640×batch16 与 1280×batch4 处理的像素总量几乎相同
（16×640² ≈ 6.55M px，4×1280² ≈ 6.55M px），所以显存占用接近。
实测：640/batch16 峰值 ~6.65 GB，1280/batch4 峰值 ~4.5 GB。

【公平性约束（PRD §8.2）】
  - 同一个 dataset.yaml（会比 SHA-256）
  - 同样的 epochs（等 epoch 预算，非等算力）
  - 同样的 seed / patience / 优化器选择策略
  - 报告里必须同时给出墙钟训练时间

【用法】
  python tools/train_b2.py                # 从头训练
  python tools/train_b2.py --resume       # 从 last.pt 续训
  python tools/train_b2.py --epochs 3     # 试跑

【输出】
  outputs/runs/B2_h1_1280/
  outputs/reports/B2_metrics.json
================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_CFG = Path("outputs/.ultralytics").resolve()
_CFG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CFG))

DATASET_YAML = Path("configs/dataset.yaml")
RUN_NAME = "B2_h1_1280"
B1_METRICS = Path("outputs/reports/B1_metrics.json")


def read_results(run_dir: Path) -> list[dict]:
    p = run_dir / "results.csv"
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(f)]


def summarize(rows: list[dict]) -> dict:
    if not rows:
        return {}
    last = rows[-1]

    def g(key):
        for k, v in last.items():
            if k.startswith(key):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return None
        return None

    maps = []
    for r in rows:
        for k, v in r.items():
            if k.startswith("metrics/mAP50(B)"):
                try:
                    maps.append(float(v))
                except (TypeError, ValueError):
                    pass

    out = {
        "epochs_done": len(rows),
        "mAP50": g("metrics/mAP50(B)"),
        "mAP50_95": g("metrics/mAP50-95(B)"),
        "precision": g("metrics/precision(B)"),
        "recall": g("metrics/recall(B)"),
        "val_box_loss": g("val/box_loss"),
        "elapsed_sec": g("time"),
    }
    if maps:
        out["best_mAP50"] = max(maps)
        out["best_epoch"] = maps.index(max(maps)) + 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="B2 改进模型（H1 1280）训练")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not DATASET_YAML.exists():
        raise SystemExit(f"[FATAL] 找不到 {DATASET_YAML}")

    run_dir = Path("outputs/runs") / RUN_NAME

    print("=" * 70)
    print(f"B2 改进模型（H1）—— {RUN_NAME}")
    print("=" * 70)
    print(f"model={args.model}  imgsz={args.imgsz}  batch={args.batch}  "
          f"epochs={args.epochs}  seed={args.seed}")
    print()

    import torch
    from ultralytics import YOLO

    start = time.time()

    if args.resume:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"[FATAL] 找不到断点: {last}")
        print(f"续训: {last}")
        YOLO(str(last)).train(resume=True)
    else:
        model = YOLO(args.model)
        model.train(
            data=str(DATASET_YAML),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            workers=args.workers,
            seed=args.seed,
            deterministic=True,
            patience=args.patience,
            project="outputs/runs",
            name=RUN_NAME,
            exist_ok=True,
            plots=True,
            verbose=True,
        )

    elapsed = time.time() - start
    rows = read_results(run_dir)
    s = summarize(rows)
    s["wall_clock_sec"] = round(elapsed, 1)
    s["config"] = {
        "model": args.model, "imgsz": args.imgsz, "batch": args.batch,
        "epochs_target": args.epochs, "seed": args.seed, "patience": args.patience,
    }
    s["run_dir"] = str(run_dir)

    # ---- 与 B1 的对比（如果 B1 已完成）----
    comparison = None
    if B1_METRICS.exists():
        b1 = json.loads(B1_METRICS.read_text(encoding="utf-8"))
        b1_map = b1.get("mAP50")
        b1_rec = b1.get("recall")
        b2_map = s.get("mAP50")
        b2_rec = s.get("recall")

        delta_map = None
        delta_rec = None
        verdict = "UNKNOWN"
        if b1_map is not None and b2_map is not None:
            delta_map = round((b2_map - b1_map) * 100, 2)
            verdict = "PASS" if delta_map >= 5.0 else "FAIL"
        if b1_rec is not None and b2_rec is not None:
            delta_rec = round((b2_rec - b1_rec) * 100, 2)

        comparison = {
            "B1_mAP50": b1_map,
            "B2_mAP50": b2_map,
            "delta_mAP50_pp": delta_map,
            "B1_recall": b1_rec,
            "B2_recall": b2_rec,
            "delta_recall_pp": delta_rec,
            "B1_wall_clock_h": round(b1.get("wall_clock_sec", 0) / 3600, 2),
            "B2_wall_clock_h": round(elapsed / 3600, 2),
            "H1_criterion": "delta_mAP50_pp >= +5.0 判定为达成（PRD §A.1）",
            "H1_verdict": verdict,
            "note": "等 epoch 预算比较，非等算力比较；须同时报告墙钟时间",
        }
    s["comparison_with_B1"] = comparison

    out = Path("outputs/reports/B2_metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n" + "=" * 70)
    print("B2 训练完成")
    print("=" * 70)
    for k in ("epochs_done", "mAP50", "mAP50_95", "precision", "recall",
              "best_mAP50", "best_epoch"):
        if k in s and s[k] is not None:
            print(f"  {k:<12}: {s[k]}")
    print(f"  wall_clock   : {elapsed/3600:.2f} 小时")
    if comparison:
        print("-" * 70)
        print(f"  B1 mAP50: {comparison['B1_mAP50']}")
        print(f"  B2 mAP50: {comparison['B2_mAP50']}")
        print(f"  Δ        : {comparison['delta_mAP50_pp']} pp")
        print(f"  H1 判定  : {comparison['H1_verdict']}（判据 ≥ +5.0 pp）")
    print(f"\n指标: {out}")


if __name__ == "__main__":
    main()
