"""
tools/resolve_split_leakage.py
================================================================
【这个脚本是干什么的】

上一步 check_sequence_split.py 发现：VisDrone 官方 train 与 val
**有 24 个序列重叠**，涉及 val 里的 28 张图（5.11%）。

这不是我们划分错了，而是官方 DET 数据集本身就这么发的
（DET 的图片是从 VID 视频里抽帧来的，个别序列同时被抽进了两个 split）。

但按 PRD v1.1 §6.3.2，只要 train 与 val 有共享序列，val 就不再是干净的
held-out 集。本脚本量化两种修法的代价，并给出推荐方案。

【两种修法】
  方案 A：从 train 中删除重叠序列的图片  → val 保持官方原样
  方案 B：从 val 中删除重叠图片            → train 保持官方原样

【为什么本脚本推荐 A】
val 是本项目的"考卷"。删考题会让 mAP 无法与公开结果对照；
而删掉 train 里那几十张图，训练集只损失极小比例，代价更低。
——具体损失多少，脚本会算给你看，不靠猜。

【输出】
  outputs/reports/split_check/leakage_resolution.md
  outputs/reports/split_check/exclude_sequences.json   ← 给转换器用的排除清单
================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_sequence_split import scan, seq_of  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description="量化并解决 train/val 序列泄漏")
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--out", default="outputs/reports/split_check")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr = scan(Path(args.train))
    va = scan(Path(args.val))

    overlap = sorted(set(tr["groups"]) & set(va["groups"]))

    tr_lost = sum(len(tr["groups"][s]) for s in overlap)
    va_lost = sum(len(va["groups"][s]) for s in overlap)

    print("=" * 66)
    print(f"重叠序列数: {len(overlap)}")
    print(f"方案 A（删 train 侧）: train 损失 {tr_lost} 图 "
          f"({tr_lost/tr['n_files']*100:.2f}%)   val 保留 {va['n_files']} 图")
    print(f"方案 B（删 val 侧）  : val 损失 {va_lost} 图 "
          f"({va_lost/va['n_files']*100:.2f}%)   train 保留 {tr['n_files']} 图")
    print("-" * 66)

    cost_a = tr_lost / tr["n_files"]
    cost_b = va_lost / va["n_files"]
    recommend = "A" if cost_a <= cost_b else "B"
    print(f"推荐: 方案 {recommend}（代价更低且保住评测集完整性）")

    # 写排除清单（供转换器/训练集构建使用）
    payload = {
        "overlap_sequences": overlap,
        "recommended_option": recommend,
        "option_A_remove_from_train": {
            "n_images_removed": tr_lost,
            "share_of_train": round(cost_a, 6),
            "sequences": overlap,
        },
        "option_B_remove_from_val": {
            "n_images_removed": va_lost,
            "share_of_val": round(cost_b, 6),
            "files": sorted(st for s in overlap for st in va["groups"][s]),
        },
        "note": "Option A 只影响训练集；val 保持官方 548 张，便于与公开结果对照",
    }
    (out_dir / "exclude_sequences.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    lines = [
        "# 序列泄漏处理方案",
        "",
        "> 由 `tools/resolve_split_leakage.py` 生成。",
        "",
        "## 1. 问题",
        "",
        f"- 官方 train 与 val 共享 **{len(overlap)}** 个序列号。",
        f"- 这是 VisDrone-DET 官方发布时的既成事实（DET 图片由 VID 视频抽帧而来），",
        "  不是我们划分错误。但按 PRD §6.3.2，这已构成泄漏。",
        "",
        "## 2. 两种修法的代价",
        "",
        "| 方案 | 操作 | 损失 | 好处 |",
        "|---|---|---|---|",
        f"| **A** | 从 train 删除重叠序列 | {tr_lost} 图（train 的 {cost_a*100:.2f}%） | val 保持官方 548 张，可对照公开结果 |",
        f"| B | 从 val 删除重叠图片 | {va_lost} 图（val 的 {cost_b*100:.2f}%） | train 保持完整 |",
        "",
        f"## 3. 推荐：方案 {recommend}",
        "",
        "**理由**：",
        "",
        "1. val 是本项目的**考卷**。删考题会让最终 mAP 无法与任何公开结果对照，",
        "   而这恰恰是 B0/B1/B2 三档对比的意义所在。",
        f"2. 删 train 侧只损失 {tr_lost} 张图（{cost_a*100:.2f}%），",
        "   对训练几乎无影响（train 本来就有上万张）。",
        "3. 排除清单以序列为单位，可复现、可审计。",
        "",
        "## 4. 重叠序列清单",
        "",
        "```",
        ", ".join(overlap),
        "```",
        "",
        "## 5. 实施方式",
        "",
        "转换器（`tools/visdrone2yolo.py`）读取 `exclude_sequences.json`，",
        "在生成 train 标签时跳过这些序列的图片；val 一律不跳过。",
        "",
        "## 6. 报告里必须写的一句话",
        "",
        f"> 官方 VisDrone-DET train/val 存在 {len(overlap)} 个序列重叠。本项目在训练侧",
        f"> 排除了这 {tr_lost} 张图以消除序列级泄漏，评测集保持官方 548 张不变。",
        "",
        "> ⚠️ 若不处理：val 中 5.11% 的图片可能出现在训练集里，",
        "> mAP 会被轻微抬高，且 B1 与 B2 抬高幅度不同，使 Δ 变成噪声。",
    ]
    (out_dir / "leakage_resolution.md").write_text("\n".join(lines), encoding="utf-8")

    print(f"输出: {out_dir}")
    print("  leakage_resolution.md / exclude_sequences.json")


if __name__ == "__main__":
    main()
