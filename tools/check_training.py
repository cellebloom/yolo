"""
tools/check_training.py
================================================================
【这个脚本干什么】

随时查看 B1 / B2 训练的进度，不用去翻日志。

它读 `outputs/runs/<name>/results.csv`，回答四个问题：

  1. 跑到第几个 epoch 了？
  2. 现在 mAP50 多少？历史最佳是哪个 epoch？
  3. 还要多久？（按最近几个 epoch 的平均耗时估算）
  4. 训练是否正常？（loss 在降吗？mAP 在升吗？）

【用法】
  python tools/check_training.py                  # 默认看 B1_640
  python tools/check_training.py --run B2_h1_1280
  python tools/check_training.py --tail 5         # 只看最近 5 个 epoch 明细

【输出】
  控制台表格 + 一行判断（正常 / 可能有问题 / 已收敛）

【为什么单独写一个脚本】
训练要跑 7–25 小时，中途你会想看几十次。
与其每次都手敲 PowerShell 解析 csv，不如一条命令。
================================================================
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def load(run_dir: Path) -> tuple[list[str], list[list[float]]]:
    p = run_dir / "results.csv"
    if not p.exists():
        raise SystemExit(
            f"[FATAL] 找不到 {p}\n"
            f"  如果训练刚开始，等第一个 epoch 跑完（约 4 分钟）再查。\n"
            f"  如果长时间没有，检查后台进程是否还活着。"
        )
    lines = [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    header = [h.strip() for h in lines[0].split(",")]
    rows = []
    for ln in lines[1:]:
        try:
            rows.append([float(x) for x in ln.split(",")])
        except ValueError:
            continue
    return header, rows


def col(header: list[str], key: str) -> int | None:
    for i, h in enumerate(header):
        if h.startswith(key):
            return i
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="查看训练进度")
    ap.add_argument("--run", default="B1_640")
    ap.add_argument("--total", type=int, default=100, help="目标 epoch 数")
    ap.add_argument("--tail", type=int, default=8)
    args = ap.parse_args()

    run_dir = Path("outputs/runs") / args.run
    header, rows = load(run_dir)

    i_ep = col(header, "epoch")
    i_t = col(header, "time")
    i_map50 = col(header, "metrics/mAP50(B)")
    i_map = col(header, "metrics/mAP50-95(B)")
    i_bl = col(header, "train/box_loss")
    i_cl = col(header, "train/cls_loss")
    i_vl = col(header, "val/box_loss")
    i_p = col(header, "metrics/precision(B)")
    i_r = col(header, "metrics/recall(B)")

    n = len(rows)
    print("=" * 74)
    print(f"训练进度  {args.run}")
    print("=" * 74)
    print(f"已完成 {n} / {args.total} epoch")

    if n == 0:
        print("还没有完成的 epoch。")
        return

    last = rows[-1]
    elapsed = last[i_t] if i_t is not None else 0.0

    # 用最近 5 个 epoch 的平均耗时估算（比全程平均更贴近当前速度）
    recent = rows[-5:]
    if len(recent) >= 2 and i_t is not None:
        d_epochs = len(recent) - 1
        d_time = recent[-1][i_t] - recent[0][i_t]
        per = d_time / d_epochs if d_epochs else elapsed / n
    else:
        per = elapsed / n if n else 0

    remain = max(args.total - n, 0) * per

    def fmt_h(sec: float) -> str:
        h = int(sec // 3600)
        m = int((sec % 3600) // 60)
        return f"{h}h{m:02d}m"

    print(f"已用时间   : {fmt_h(elapsed)}")
    print(f"每 epoch   : {fmt_h(per)}（按最近 {len(recent)} 个）")
    print(f"预计还需   : {fmt_h(remain)}")
    print(f"预计总时长 : {fmt_h(elapsed + remain)}")
    print("-" * 74)

    print(f"{'ep':>4}{'mAP50':>9}{'mAP50-95':>10}{'P':>8}{'R':>8}{'box_loss':>10}{'val_loss':>10}")
    for r in rows[-args.tail:]:
        ep = int(r[i_ep]) if i_ep is not None else 0
        cells = [f"{ep:>4}"]
        for idx, width, prec in (
            (i_map50, 9, 4), (i_map, 10, 4), (i_p, 8, 4),
            (i_r, 8, 4), (i_bl, 10, 4), (i_vl, 10, 4),
        ):
            cells.append(f"{r[idx]:>{width}.{prec}f}" if idx is not None else " " * width)
        print("".join(cells))

    print("-" * 74)

    # 训练健康度：看 mAP 趋势与 cls_loss（比 box_loss 更灵敏）
    if i_map50 is not None and n >= 1:
        maps = [r[i_map50] for r in rows]
        best = max(maps)
        best_ep = maps.index(best) + 1
        print(f"当前 mAP50 : {maps[-1]:.4f}")
        print(f"最佳 mAP50 : {best:.4f}（epoch {best_ep}）")

        if len(maps) >= 10:
            spread = max(maps[-10:]) - min(maps[-10:])
            if spread < 0.01:
                print("判断：**已收敛**（最近 10 epoch 波动 < 1%）")
            elif best_ep >= len(maps) - 3:
                print("判断：**仍在上升**（最近还在刷新最佳）")
            else:
                print(f"判断：**平台期**（最佳在 epoch {best_ep}，已过 {len(maps)-best_ep} 轮）")
        else:
            print(f"判断：仍在初期（{n} epoch），趋势向上 ✓" if maps[-1] >= maps[0] else
                  "判断：⚠️ mAP 未上升，检查数据")

        if i_cl is not None:
            cls = [r[i_cl] for r in rows]
            print(f"cls_loss   : {cls[0]:.3f} → {cls[-1]:.3f}"
                  f"（{'在降 ✓' if cls[-1] < cls[0] else '⚠️ 未降'}）")
        if i_bl is not None:
            bl = [r[i_bl] for r in rows]
            print(f"box_loss   : {bl[0]:.3f} → {bl[-1]:.3f}"
                  f"（box_loss 早期就到平台是正常的，主要看 mAP 与 cls_loss）")


if __name__ == "__main__":
    main()
