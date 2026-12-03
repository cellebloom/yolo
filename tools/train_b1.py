"""
tools/train_b1.py
================================================================
【这个脚本干什么】

启动并管理 **B1 受控基线**训练：yolov8n + imgsz=640 + 单类 pedestrian。

B1 是整个实验的"分母"——所有改进模型（B2）都和它比。
所以它的配置必须**一次定死**、可复现：

    seed=42, deterministic=True, epochs=100, imgsz=640
    optimizer=auto（Ultralytics 会选 AdamW/SGD）
    patience=20（早停，防止白跑）

【为什么不用 train_smoke.py】
那个脚本是给 Gate 2 冒烟测试用的，带了"mAP<0.10 就判失败"的逻辑。
正式训练需要的是：
  - 能从 last.pt 续训
  - 每 epoch 写一行进度到 status.json（方便随时查）
  - 跑完自动导出指标到 outputs/reports/B1_metrics.json

【断点续训】
Ultralytics 会把最新权重存到 weights/last.pt。
中断后重跑本脚本，加 --resume 即可从断点继续，不会从头开始。

【用法】
  python tools/train_b1.py                 # 从头开始
  python tools/train_b1.py --resume        # 从 last.pt 续训
  python tools/train_b1.py --epochs 3      # 试跑（验证脚本本身）

【输出】
  outputs/runs/B1_640/             Ultralytics 标准产物（weights/results.csv/曲线）
  outputs/reports/B1_status.json   实时状态（当前 epoch、耗时、最佳 mAP）
  outputs/reports/B1_metrics.json  训练结束后的指标汇总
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

# 必须在 import ultralytics 之前设，否则它已经去写 AppData 了
_CFG = Path("outputs/.ultralytics").resolve()
_CFG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CFG))

DATASET_YAML = Path("configs/dataset.yaml")
RUN_NAME = "B1_640"
STATUS_JSON = Path("outputs/reports/B1_status.json")


def read_results(run_dir: Path) -> list[dict]:
    """读 results.csv，返回逐 epoch 记录。"""
    p = run_dir / "results.csv"
    if not p.exists():
        return []
    with p.open(encoding="utf-8") as f:
        return [{k.strip(): v for k, v in row.items()} for row in csv.DictReader(f)]


def summarize(rows: list[dict]) -> dict:
    """从 results.csv 行里抽取关键指标。"""
    if not rows:
        return {}
    last = rows[-1]

    def g(key, default=None):
        for k, v in last.items():
            if k.startswith(key):
                try:
                    return float(v)
                except (TypeError, ValueError):
                    return default
        return default

    out = {
        "epochs_done": len(rows),
        "mAP50": g("metrics/mAP50(B)"),
        "mAP50_95": g("metrics/mAP50-95(B)"),
        "precision": g("metrics/precision(B)"),
        "recall": g("metrics/recall(B)"),
        "train_box_loss": g("train/box_loss"),
        "val_box_loss": g("val/box_loss"),
        "elapsed_sec": g("time"),
    }
    # 历史最佳 mAP50
    vals = []
    for r in rows:
        for k, v in r.items():
            if k.startswith("metrics/mAP50(B)"):
                try:
                    vals.append(float(v))
                except (TypeError, ValueError):
                    pass
    if vals:
        out["best_mAP50"] = max(vals)
        out["best_epoch"] = vals.index(max(vals)) + 1
    return out


def write_status(payload: dict) -> None:
    STATUS_JSON.parent.mkdir(parents=True, exist_ok=True)
    STATUS_JSON.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="B1 受控基线训练")
    ap.add_argument("--model", default="yolov8n.pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0,
                    help="0 = 主进程加载，避免 Windows 下 multiprocessing 权限问题")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--patience", type=int, default=20)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if not DATASET_YAML.exists():
        raise SystemExit(f"[FATAL] 找不到 {DATASET_YAML}，先跑 tools/make_dataset_yaml.py")

    run_dir = Path("outputs/runs") / RUN_NAME

    print("=" * 70)
    print(f"B1 受控基线训练 —— {RUN_NAME}")
    print("=" * 70)
    print(f"model={args.model}  imgsz={args.imgsz}  batch={args.batch}  "
          f"epochs={args.epochs}  seed={args.seed}  device={args.device}")
    print(f"数据: {DATASET_YAML}")
    if args.resume:
        print("模式: 从 last.pt 续训")
    print()

    import torch
    from ultralytics import YOLO

    start = time.time()

    if args.resume:
        last = run_dir / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"[FATAL] 找不到断点权重: {last}\n去掉 --resume 从头训练")
        print(f"续训权重: {last}")
        model = YOLO(str(last))
        model.train(resume=True)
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

    # 读结果并落盘
    rows = read_results(run_dir)
    s = summarize(rows)
    s["wall_clock_sec"] = round(elapsed, 1)
    s["config"] = {
        "model": args.model, "imgsz": args.imgsz, "batch": args.batch,
        "epochs_target": args.epochs, "seed": args.seed,
        "patience": args.patience, "device": args.device,
        "dataset_yaml": str(DATASET_YAML),
    }
    s["run_dir"] = str(run_dir)
    s["gate"] = {
        "converged": bool(
            len(rows) >= 10
            and (max(float(r.get("metrics/mAP50(B)", 0)) for r in rows[-10:])
                 - min(float(r.get("metrics/mAP50(B)", 0)) for r in rows[-10:])) < 0.01
        ),
        "note": "最后 10 epoch 的 mAP50 波动 < 1% 视为收敛",
    }

    out = Path("outputs/reports/B1_metrics.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(s, ensure_ascii=False, indent=2), encoding="utf-8")
    write_status({**s, "finished": True})

    print("\n" + "=" * 70)
    print("B1 训练完成")
    print("=" * 70)
    for k in ("epochs_done", "mAP50", "mAP50_95", "precision", "recall",
              "best_mAP50", "best_epoch"):
        if k in s:
            print(f"  {k:<14}: {s[k]}")
    print(f"  wall_clock     : {elapsed/3600:.2f} 小时")
    print(f"  run_dir        : {run_dir}")
    print(f"  指标汇总       : {out}")


if __name__ == "__main__":
    main()
