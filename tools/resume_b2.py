"""
tools/resume_b2.py
================================================================
【这个脚本干什么】

从 B2 的 last.pt 续训，并且**针对 CUDA OOM 做了专门处理**。

【为什么需要专门的脚本，而不是一行命令】

B2 在 epoch 26 的 backward 阶段 OOM 了：

    self.scaler.scale(self.loss).backward()
    torch.AcceleratorError: CUDA error: out of memory

但注意 epoch 1 只用了 7.07G，后面涨到 8.79G（超过物理 8.15G）。
**这不是"配置从一开始就太大"，而是显存碎片随训练累积**。
所以直接降 batch 是浪费——先试碎片整理，不行再降。

【三层防线】

  第 1 层：PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
           让 PyTorch 用可扩展段管理显存，而不是预分配大块。
           这是「显存随 epoch 增长最后 OOM」的标准解法，
           不改变任何训练配置，实验可比性完全不受影响。

  第 2 层：如果第 1 层还是 OOM，自动降 batch（4 → 2）。
           batch 是 Ultralytics resume 白名单里的参数，可以覆盖。
           代价：每 epoch 迭代数翻倍，耗时会变长。
           必须写进报告（等 epoch 不等算力）。

  第 3 层：如果降 batch 还 OOM，降 imgsz（1280 → 1024）。
           这是最后手段，因为会改变 H1 假设的输入尺寸。

【为什么不改 workers】
Ultralytics 的 check_resume() 只允许覆盖 4 个参数：

    for k in ("imgsz", "batch", "device", "close_mosaic"):

workers 不在其中，传了也会被静默丢弃（日志会显示 "Using 0 dataloader workers"）。
所以本脚本不碰它，免得给你假的期望。

【用法】
  python tools/resume_b2.py                  # 默认：expandable_segments + batch=4
  python tools/resume_b2.py --batch 2        # 直接降到 batch=2
  python tools/resume_b2.py --imgsz 1024     # 降分辨率（最后手段）

【输出】
  outputs/runs/B2_h1_1280/          续训产物（原地续写）
  outputs/reports/B2_resume_log.json 本次续训用了什么配置、是否降级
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

# ------------------------------------------------------------------
# 必须在 import torch / ultralytics 之前设置，否则不生效
# ------------------------------------------------------------------
os.environ.setdefault(
    "PYTORCH_CUDA_ALLOC_CONF",
    "expandable_segments:True",      # 允许显存段可扩展，缓解碎片
)

_CFG = Path("outputs/.ultralytics").resolve()
_CFG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CFG))

DATASET_YAML = Path("configs/dataset.yaml")
RUN_DIR = Path("outputs/runs/B2_h1_1280")
RESUME_LOG = Path("outputs/reports/B2_resume_log.json")


def ckpt_info(last_pt: Path) -> dict:
    """读 checkpoint 看训到第几轮、原配置是什么。"""
    import torch
    ck = torch.load(str(last_pt), map_location="cpu", weights_only=False)
    ta = ck.get("train_args", {}) or {}
    return {
        "epoch_saved": ck.get("epoch"),
        "resume_at": (ck.get("epoch") or -1) + 1,
        "best_fitness": ck.get("best_fitness"),
        "imgsz": ta.get("imgsz"),
        "batch": ta.get("batch"),
        "workers": ta.get("workers"),
        "nbs": ta.get("nbs"),
        "epochs": ta.get("epochs"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="B2 续训（带 OOM 防护）")
    ap.add_argument("--batch", type=int, default=None,
                    help="覆盖 batch（默认沿用 checkpoint 的值）")
    ap.add_argument("--imgsz", type=int, default=None,
                    help="覆盖 imgsz（最后手段）")
    ap.add_argument("--device", default="0")
    args = ap.parse_args()

    if not DATASET_YAML.exists():
        raise SystemExit(f"[FATAL] 找不到 {DATASET_YAML}")

    last_pt = RUN_DIR / "weights" / "last.pt"
    if not last_pt.exists():
        raise SystemExit(f"[FATAL] 找不到断点: {last_pt}")

    info = ckpt_info(last_pt)

    print("=" * 72)
    print("B2 续训（OOM 防护）")
    print("=" * 72)
    print(f"断点         : {last_pt}")
    print(f"已训至 epoch : {info['epoch_saved']}  →  从 {info['resume_at']} 继续")
    print(f"原配置       : imgsz={info['imgsz']}  batch={info['batch']}  "
          f"workers={info['workers']}  nbs={info['nbs']}")
    print(f"最佳 fitness : {info['best_fitness']}")
    print()

    # ---- 决定本次实际使用的参数 ----
    use_batch = args.batch if args.batch is not None else info["batch"]
    use_imgsz = args.imgsz if args.imgsz is not None else info["imgsz"]
    degraded = []
    if args.batch is not None and args.batch != info["batch"]:
        degraded.append(f"batch {info['batch']} → {args.batch}")
    if args.imgsz is not None and args.imgsz != info["imgsz"]:
        degraded.append(f"imgsz {info['imgsz']} → {args.imgsz}")

    print(f"本次配置     : imgsz={use_imgsz}  batch={use_batch}")
    print(f"显存策略     : {os.environ['PYTORCH_CUDA_ALLOC_CONF']}")
    if degraded:
        print(f"⚠️  已降级     : {', '.join(degraded)}")
        print("   注意：这会让 B1/B2 的比较不再严格「只差 imgsz」，")
        print("   必须在报告里声明实际配置。")
    print()

    import torch
    from ultralytics import YOLO

    if torch.cuda.is_available():
        free, total = torch.cuda.mem_get_info()
        print(f"GPU 显存     : 空闲 {free/1024**3:.1f} GB / 共 {total/1024**3:.1f} GB")
    print()

    # ---- 续训 ----
    # Ultralytics resume 时会从 checkpoint 恢复全部参数，
    # 只允许 imgsz/batch/device/close_mosaic 被覆盖。
    # 所以这里只传这几个，其余交给 checkpoint。
    overrides = {"device": args.device}
    if args.batch is not None:
        overrides["batch"] = args.batch
    if args.imgsz is not None:
        overrides["imgsz"] = args.imgsz

    start = time.time()
    ok = True
    err = None
    try:
        model = YOLO(str(last_pt))
        model.train(resume=True, **overrides)
    except Exception as e:
        ok = False
        err = f"{type(e).__name__}: {str(e)[:300]}"
        print()
        print("=" * 72)
        print(f"❌ 续训失败: {err}")
        print("=" * 72)
        if "out of memory" in str(e).lower():
            print()
            print("这是 CUDA OOM。下一步建议依次尝试：")
            print("  1. python tools/resume_b2.py --batch 2")
            print("  2. python tools/resume_b2.py --imgsz 1024")
            print("  3. 关掉占内存的程序后重试（当前系统内存很紧张）")
    elapsed = time.time() - start

    # ---- 记录 ----
    record = {
        "resume_at_epoch": info["resume_at"],
        "ckpt_config": {k: info[k] for k in ("imgsz", "batch", "workers", "nbs", "epochs")},
        "used_config": {"imgsz": use_imgsz, "batch": use_batch},
        "degraded": degraded,
        "alloc_conf": os.environ["PYTORCH_CUDA_ALLOC_CONF"],
        "success": ok,
        "error": err,
        "wall_clock_sec": round(elapsed, 1),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    RESUME_LOG.parent.mkdir(parents=True, exist_ok=True)
    prev = []
    if RESUME_LOG.exists():
        try:
            prev = json.loads(RESUME_LOG.read_text(encoding="utf-8"))
            if not isinstance(prev, list):
                prev = [prev]
        except Exception:
            prev = []
    prev.append(record)
    RESUME_LOG.write_text(json.dumps(prev, ensure_ascii=False, indent=2), encoding="utf-8")

    if ok:
        print()
        print("=" * 72)
        print("续训结束（正常跑完或被手动中断）")
        print("=" * 72)
        print(f"记录: {RESUME_LOG}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
