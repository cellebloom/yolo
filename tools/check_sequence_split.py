"""
tools/check_sequence_split.py
================================================================
【这个脚本是干什么的】

检查 VisDrone 的官方 train / val 划分之间，**是否存在同一视频序列**。

【为什么重要】
VisDrone 的图片是从视频里等间隔抽帧得到的，文件名前三段就是序列号：

    VisDrone2019-DET-val/annotations/0000001_02999_d_0000005.txt
                                    └─seq─┘ └帧┘

同一序列的相邻帧几乎是"孪生图"（同一条街、同一批人，只差几秒）。
如果 train 和 val 里出现同一个 seq，模型就等于**在测试集上训练过**，
mAP 会被抬高，而 B1 vs B2 的对比也变得不可信。

PRD v1.1 §6.3.2 要求：必须跑一次交集检查，并把结果作为证据入档。

【不涉及图片】
只按文件名判断，不读 jpg，秒级完成。

【用法】
  python tools/check_sequence_split.py ^
      --train datasets/VisDrone/raw/VisDrone2019-DET-train/annotations ^
      --val   datasets/VisDrone/raw/VisDrone2019-DET-val/annotations

【输出】
  outputs/reports/split_check/leakage_report.md
  outputs/reports/split_check/split_summary.json
================================================================
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# 文件名形如 0000001_02999_d_0000005
# 序列号 = 第一段（6 位）；第二段是帧号
NAME_RE = re.compile(r"^(\d+)_(\d+)_")


def seq_of(stem: str) -> str:
    """
    取序列前缀。

    注意：VisDrone 命名并不统一，少数文件是 0000009_00009_d_0000001 这种
    第二段只有 5 位。用正则取第一段是最稳的做法。
    取不到时返回 "__unknown__"，并在报告里单列——不要静默丢掉。
    """
    m = NAME_RE.match(stem)
    return m.group(1) if m else "__unknown__"


def scan(directory: Path) -> dict:
    """扫一个目录，返回 {seq: [stem, ...]} 和统计。"""
    if not directory.exists():
        raise SystemExit(f"[FATAL] 目录不存在: {directory}")
    files = sorted(directory.glob("*.txt"))
    if not files:
        raise SystemExit(f"[FATAL] 目录下没有 .txt: {directory}")

    groups: dict[str, list[str]] = defaultdict(list)
    for f in files:
        groups[seq_of(f.stem)].append(f.stem)

    return {
        "dir": str(directory),
        "n_files": len(files),
        "n_seqs": len(groups),
        "groups": groups,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="检查 VisDrone 官方划分的序列泄漏")
    ap.add_argument("--train", required=True, help="train 标注目录")
    ap.add_argument("--val", required=True, help="val（本项目的 held-out 评测集）标注目录")
    ap.add_argument("--test-dev", default=None, help="可选：test-dev 目录（无标签，仅供演示）")
    ap.add_argument("--out", default="outputs/reports/split_check")
    args = ap.parse_args()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    tr = scan(Path(args.train))
    va = scan(Path(args.val))
    te = scan(Path(args.test_dev)) if args.test_dev else None

    tr_seqs, va_seqs = set(tr["groups"]), set(va["groups"])
    overlap_tr_va = sorted(tr_seqs & va_seqs)
    overlap_tr_te = sorted(tr_seqs & set(te["groups"])) if te else []
    overlap_va_te = sorted(va_seqs & set(te["groups"])) if te else []

    # 序列重叠时，被"污染"的 val 图片数（直接决定结论严重程度）
    leaked_val_files = sum(len(va["groups"][s]) for s in overlap_tr_va)

    ok = len(overlap_tr_va) == 0

    summary = {
        "rule": "同一序列号不得同时出现在 train 与 val",
        "train": {"dir": tr["dir"], "n_files": tr["n_files"], "n_seqs": tr["n_seqs"]},
        "val": {"dir": va["dir"], "n_files": va["n_files"], "n_seqs": va["n_seqs"]},
        "test_dev": (
            {"dir": te["dir"], "n_files": te["n_files"], "n_seqs": te["n_seqs"]} if te else None
        ),
        "overlap_train_val_seqs": overlap_tr_va,
        "overlap_train_testdev_seqs": overlap_tr_te,
        "overlap_val_testdev_seqs": overlap_va_te,
        "leaked_val_files": leaked_val_files,
        "leak_rate_val": round(leaked_val_files / va["n_files"], 6) if va["n_files"] else 0.0,
        "PASS": ok,
    }
    (out_dir / "split_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 每序列图片数（用于判断"序列粒度"是否均匀）
    bucket = defaultdict(int)
    for s, stems in va["groups"].items():
        bucket[len(stems)] += 1

    lines = [
        "# 数据集划分与序列泄漏检查",
        "",
        "> 由 `tools/check_sequence_split.py` 生成。只依据文件名，不读取图片与标注内容。",
        "",
        "## 1. 划分结构",
        "",
        "| 集合 | 目录 | 图片数 | 序列数 |",
        "|---|---|---|---|",
        f"| train | `{tr['dir']}` | {tr['n_files']} | {tr['n_seqs']} |",
        f"| **val（held-out 评测集）** | `{va['dir']}` | {va['n_files']} | {va['n_seqs']} |",
    ]
    if te:
        lines.append(f"| test-dev（仅演示） | `{te['dir']}` | {te['n_files']} | {te['n_seqs']} |")
    lines += [
        "",
        "## 2. 泄漏检查结果",
        "",
        f"- **train ∩ val 的序列数：{len(overlap_tr_va)}**",
        f"- 受影响的 val 图片数：{leaked_val_files}（{summary['leak_rate_val']*100:.2f}%）",
        f"- **结论：{'✅ PASS —— 无序列级泄漏，可直接使用官方划分' if ok else '❌ FAIL —— 存在泄漏，必须改用按序列自建划分'}**",
        "",
    ]
    if overlap_tr_va:
        lines += [
            "重叠序列（最多列 20 个）：",
            "",
            "```",
            ", ".join(overlap_tr_va[:20]),
            "```",
            "",
            "> **处理方式（二选一，须在报告中声明选了哪个）**：",
            ">",
            "> - **方案 A（推荐）**：从 **train** 删除这些重叠序列的图片，val 保持官方原样。",
            ">   代价：train 损失少量图片；好处：评测集与公开结果可比。",
            "> - **方案 B**：从 **val** 删除重叠图片，train 保持完整。",
            ">   代价：考卷变短；好处：训练集不受影响。",
            ">",
            "> 具体代价由 `tools/resolve_split_leakage.py` 量化，不要凭感觉选。",
            "",
        ]
    if te:
        lines += [
            "## 3. test-dev 关系（仅演示用，不参与指标）",
            "",
            f"- train ∩ test-dev 序列数：{len(overlap_tr_te)}",
            f"- val ∩ test-dev 序列数：{len(overlap_va_te)}",
            "",
            "> 官方 test-dev 不含公开 GT，本项目**只用它做演示素材**，不产生任何指标数字。",
            "",
        ]

    lines += [
        "## 4. val 的序列规模分布",
        "",
        "| 该序列的图片数 | 这样的序列有几个 |",
        "|---|---|",
    ]
    for k in sorted(bucket):
        lines.append(f"| {k} | {bucket[k]} |")

    lines += [
        "",
        "## 5. 评测纪律（写入 PRD，须遵守）",
        "",
        "1. val 是 **held-out 评测集**：只看结果，不用它反复调参。",
        "2. 任何超参选择都在 train 内部（可再切一小块 dev）完成。",
        "3. 若确需二次调整，必须在报告里写明「调整了什么、依据哪次 val 结果」，",
        "   否则 mAP 数字构成**信息泄漏**，B1 vs B2 的对比失效。",
        "4. B1 与 B2 的评测必须用同一个 `dataset.yaml`（比 SHA-256 一致）。",
    ]
    (out_dir / "leakage_report.md").write_text("\n".join(lines), encoding="utf-8")

    print("=" * 62)
    print(f"train: {tr['n_files']} 图 / {tr['n_seqs']} 序列")
    print(f"val  : {va['n_files']} 图 / {va['n_seqs']} 序列")
    if te:
        print(f"test-dev: {te['n_files']} 图 / {te['n_seqs']} 序列")
    print("-" * 62)
    print(f"train ∩ val 序列数: {len(overlap_tr_va)}  ->  {'PASS' if ok else 'FAIL'}")
    if overlap_tr_va:
        print(f"受影响 val 图片: {leaked_val_files} ({summary['leak_rate_val']*100:.2f}%)")
    print(f"输出: {out_dir}")
    print("  leakage_report.md / split_summary.json")
    sys.exit(0 if ok else 2)


if __name__ == "__main__":
    main()
