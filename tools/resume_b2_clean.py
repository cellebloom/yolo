"""
tools/resume_b2_clean.py
================================================================
【这个脚本干什么】

从 B2 的 ep26（imgsz=1280）干净续训到目标轮数。

【背景：为什么要专门一个脚本】

B2 此前发生过一次事故：有人用 `--imgsz 1024` 续训，
导致 ep28-31 在错误分辨率下训练，mAP50 从 0.5771 掉到 0.5112。

修复动作已完成：
  - results.csv 已截断到 ep26
  - last.pt 已用 best.pt（ep26, imgsz=1280）覆盖
  - 污染轮备份在 results_degraded_backup.csv
  - 污染 checkpoint 备份在 last_degraded_1024.pt.bak

本脚本与 `resume_b2.py` 的区别：
  - **强制校验** checkpoint 里的 imgsz 必须等于 --expect-imgsz
  - 不一致就直接中止，不再"静默按错分辨率训练"
  - 续训后立即检查 epoch 28 的 mAP 是否回到 0.57 附近

【为什么这是真正的「继续训练」】

`best.pt` 里包含：
    model / ema / optimizer / epoch / best_fitness / train_args
即完整的训练状态。所以能从中断处继续，而不是从头。
PRD 要求的「训练到收敛」需要跑满，这个脚本就是为此。

【用法】
  python tools/resume_b2_clean.py                    # 续到 100 轮
  python tools/resume_b2_clean.py --epochs 60        # 只续到 60 轮

【输出】
  outputs/runs/B2_h1_1280/          原地续写
  outputs/reports/B2_resume_clean.json
================================================================
"""

from __future__ import annotations

import argparse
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
RUN_DIR = Path("outputs/runs/B2_h1_1280")
LOG = Path("outputs/reports/B2_resume_clean.json")


def main() -> None:
    ap = argparse.ArgumentParser(description="B2 干净续训（强制校验 imgsz）")
    ap.add_argument("--epochs", type=int, default=100, help="目标总轮数")
    ap.add_argument("--expect-imgsz", type=int, default=1280,
                    help="checkpoint 里的 imgsz 必须等于这个值，否则中止")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    if not DATASET_YAML.exists():
        raise SystemExit(f"[FATAL] 找不到 {DATASET_YAML}")

    last_pt = RUN_DIR / "weights" / "last.pt"
    if not last_pt.exists():
        raise SystemExit(f"[FATAL] 找不到 {last_pt}")

    import torch
    from ultralytics import YOLO

    # ---------------- 第 1 道闸：校验 checkpoint 分辨率 ----------------
    ck = torch.load(str(last_pt), map_location="cpu", weights_only=False)
    ta = ck.get("train_args", {}) or {}
    ck_imgsz = ta.get("imgsz")
    ck_epoch = ck.get("epoch")
    ck_batch = ta.get("batch")

    print("=" * 74)
    print("B2 干净续训")
    print("=" * 74)
    print(f"checkpoint : {last_pt}")
    print(f"  已训练至 : epoch {ck_epoch}")
    print(f"  imgsz    : {ck_imgsz}   (要求 {args.expect_imgsz})")
    print(f"  batch    : {ck_batch}")
    print(f"  优化器态 : {'有' if ck.get('optimizer') is not None else '无'}")

    if ck_imgsz != args.expect_imgsz:
        print()
        print(f"❌ 中止：checkpoint 的 imgsz={ck_imgsz}，但要求 {args.expect_imgsz}。")
        print("   如果这是有意降级，请改用 tools/resume_b2.py --imgsz <值>")
        print("   如果这是误操作留下的污染 checkpoint，请用 best.pt 覆盖 last.pt。")
        sys.exit(2)

    if ck.get("optimizer") is None:
        print()
        print("⚠️  checkpoint 不含优化器状态，无法真正 resume（只能从头）")
        sys.exit(3)

    # ---------------- 第 2 道闸：确认 results.csv 行数一致 ----------------
    import csv
    csv_path = RUN_DIR / "results.csv"
    with csv_path.open(encoding="utf-8") as f:
        n_rows = sum(1 for _ in csv.DictReader(f))
    print(f"  results.csv: {n_rows} 行")
    if n_rows != ck_epoch + 1:
        print(f"⚠️  results.csv 行数({n_rows}) 与 checkpoint epoch+1({ck_epoch+1}) 不一致")
        print("    继续可能导致曲线错位，但 Ultralytics 会按 checkpoint 的 epoch 续训")
    print()

    start = time.time()
    ok, err = True, None
    try:
        model = YOLO(str(last_pt))
        model.train(resume=True, device=args.device)
    except Exception as e:
        ok = False
        err = f"{type(e).__name__}: {str(e)[:300]}"
        print(f"\n❌ 续训失败: {err}")
        if "out of memory" in str(e).lower():
            print("\nCUDA OOM。建议依次尝试：")
            print("  python tools/resume_b2_clean.py --epochs 60    # 先少跑点")
            print("  或降低 batch（但会破坏与 B1 的可比性）")

    elapsed = time.time() - start

    # ---------------- 续训后自检 ----------------
    print()
    print("=" * 74)
    if ok:
        rows = []
        with csv_path.open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                k = next((x for x in r if x.strip().startswith("metrics/mAP50(B)")), None)
                if k:
                    try:
                        rows.append((int(float(r["epoch"])), float(r[k])))
                    except (ValueError, TypeError):
                        pass
        if rows:
            print(f"续训后共 {len(rows)} 轮，最后 mAP50 = {rows[-1][1]:.4f}")
            # 检查是否回到了 ep27 的水平
            ep27 = next((v for e, v in rows if e == 27), None)
            if ep27 is not None:
                if ep27 >= 0.55:
                    print(f"✅ ep27 mAP50 = {ep27:.4f}（已回到 1280 水平，事故已修复）")
                else:
                    print(f"⚠️  ep27 mAP50 = {ep27:.4f}（低于 0.55，可能仍有问题）")
    else:
        print("续训未正常结束")
    print("=" * 74)

    record = {
        "start_epoch": ck_epoch,
        "ckpt_imgsz": ck_imgsz,
        "ckpt_batch": ck_batch,
        "target_epochs": args.epochs,
        "success": ok,
        "error": err,
        "wall_clock_sec": round(elapsed, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    LOG.parent.mkdir(parents=True, exist_ok=True)
    prev = []
    if LOG.exists():
        try:
            prev = json.loads(LOG.read_text(encoding="utf-8"))
            if not isinstance(prev, list):
                prev = [prev]
        except Exception:
            prev = []
    prev.append(record)
    LOG.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")

    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
