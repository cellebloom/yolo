"""
tools/analyze_bbox_sizes.py
================================================================
【这个脚本是干什么的】

它只做一件事：把 VisDrone 的标注文件（.txt）读一遍，统计"每个行人框在
**原图像素尺度**下的高度 h 是多少"，然后回答三个问题：

  1. 这些框的高度分布长什么样（最小/中位/最大、分位数）？
  2. 按 PRD v1.1 §8.1.2 提出的 A1–A4 四个桶切分，每个桶占多少比例？
  3. 有没有哪个桶几乎没东西（< 5%）→ 需要合并？

【为什么必须先做这一步】

PRD 里的 A1–A4 桶边界（16 / 32 / 64 像素）在 v1.1 中只是**建议值**。
如果真实数据里 A1 占 70%、A4 只占 0.3%，那么"A4 large 桶的 mAP"就是个
由几十个框算出来的、抖动极大的数字，写进报告会误导评委。所以要先量，
再冻结。

【为什么不用图像就能算】

VisDrone 标注里的 bbox_width / bbox_height 本身就是**原图像素**单位，
不是归一化的。所以纯文本就能算出高度分布，不需要读取 jpg。
图像目录是可选项，只用来做"图片与标注是否配对"的健全性检查。

【重要：这个脚本不看模型】

输入只有 GT 标注，完全不涉及任何模型预测结果。所以它不可能"按模型
表现调桶边界"——这是 PRD 里明令禁止的。桶边界只由 GT 分布决定。

【输入】
  --ann-dir   标注目录（含若干 .txt），例如
              datasets/VisDrone/VisDrone2019-DET-val/annotations
  --images    可选，图片目录，用于配对检查

【输出】（默认写到 outputs/reports/dataset_size_analysis/）
  stats.json        机器可读的全部统计（给后面脚本/报告引用）
  report.md         人读的 Markdown 报告（可直接贴进实验报告）
  height_hist.png   高度分布直方图 + 累计分布（答辩插图）
  per_image.csv     每张图一个框数/高度摘要（用于找"异常图"）
  buckets.json      推荐的桶边界（依据 ≥5% 规则，冻结后不再改）

【用法示例】
  python tools/analyze_bbox_sizes.py ^
      --ann-dir datasets/VisDrone/VisDrone2019-DET-val/annotations ^
      --images  datasets/VisDrone/VisDrone2019-DET-val/images
================================================================
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys

# ADJUSTED 2026-12: Windows 控制台默认 GBK，中文会乱码。强制 stdout 用 UTF-8。
# Python 3.7+ 支持 reconfigure；失败时静默跳过（不影响统计结果）。
try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ------------------------------------------------------------------
# 常量区：可改，但改了要记进报告
# ------------------------------------------------------------------

# ADJUSTED 2026-12: 与 PRD v1.1 §8.1.2 保持一致。单位 = 原图像素高度。
DEFAULT_BUCKETS = [
    ("A1_tiny",   0.0,      16.0),
    ("A2_small",  16.0,     32.0),
    ("A3_medium", 32.0,     64.0),
    ("A4_large",  64.0,     1e18),
]

MIN_BUCKET_SHARE = 0.05   # 桶有效性下限：占比 < 5% 即视为无效桶

# VisDrone 类别枚举（对应 PRD §6.2.0 假设 A-02，需 Phase 1 用官方 readme 核对）
CAT_IGNORED    = 0
CAT_PEDESTRIAN = 1
CAT_PEOPLE     = 2
CAT_NAMES = {
    0: "ignored regions", 1: "pedestrian", 2: "people", 3: "bicycle",
    4: "car", 5: "van", 6: "truck", 7: "tricycle", 8: "awning-tricycle",
    9: "bus", 10: "motor", 11: "others",
}


# ------------------------------------------------------------------
# 解析层
# ------------------------------------------------------------------

@dataclass
class Box:
    """一个标注框。只保留分析需要的字段。"""
    stem: str          # 所属图片（标注文件名去后缀）
    x: float
    y: float
    w: float
    h: float
    score: int         # 1=有效标注, 0=官方按忽略处理
    cat: int
    frame: int | None = None   # 仅 VID 格式
    tid: int | None = None     # 仅 VID 格式（target_id）


def parse_file(path: Path, counters: Counter) -> tuple[list[Box], int | None]:
    """
    解析一个 .txt。返回 (框列表, 检测到的字段数)。

    VisDrone DET 是 8 字段：x, y, w, h, score, category, truncation, occlusion
    VisDrone VID 是 10 字段：frame, target_id, x, y, w, h, score, category, trunc, occ

    这里不硬编码"一定是 8 或 10"，而是先数一下第一行的字段数，再按行校验，
    这样万一官方格式有细小出入，脚本会**报出来**而不是悄悄算错。
    """
    boxes: list[Box] = []
    fmt_len: int | None = None
    text = path.read_text(encoding="utf-8", errors="replace")

    for lineno, raw in enumerate(text.splitlines(), 1):
        line = raw.strip()
        if not line:
            continue
        # 容忍行尾多余逗号（某些转换工具会留下）
        line = line.rstrip(",")
        parts = [p.strip() for p in line.split(",")]

        if fmt_len is None:
            fmt_len = len(parts)
            if fmt_len not in (8, 10):
                counters["unknown_format_files"] += 1
                return [], fmt_len
        if len(parts) != fmt_len:
            counters["bad_field_count_lines"] += 1
            continue

        try:
            if fmt_len == 8:
                x, y, w, h = (float(parts[i]) for i in range(4))
                score = int(float(parts[4]))
                cat = int(float(parts[5]))
                frame = tid = None
            else:
                frame = int(float(parts[0]))
                tid = int(float(parts[1]))
                x, y, w, h = (float(parts[i]) for i in range(2, 6))
                score = int(float(parts[6]))
                cat = int(float(parts[7]))
        except (ValueError, IndexError):
            counters["unparsable_lines"] += 1
            continue

        counters[f"raw_cat_{cat}"] += 1
        if w <= 0 or h <= 0:
            counters["bad_geometry_boxes"] += 1
            continue

        boxes.append(Box(path.stem, x, y, w, h, score, cat, frame, tid))

    return boxes, fmt_len


def collect(ann_dir: Path) -> tuple[list[Box], Counter, Counter]:
    """递归读目录下所有 .txt。返回 (全部框, 计数器, 每文件字段数分布)。"""
    counters: Counter = Counter()
    fmts: Counter = Counter()
    all_boxes: list[Box] = []

    files = sorted(ann_dir.rglob("*.txt"))
    if not files:
        raise SystemExit(f"[FATAL] {ann_dir} 下没有找到任何 .txt 文件")

    for f in files:
        boxes, fmt = parse_file(f, counters)
        if fmt:
            fmts[fmt] += 1
        if not boxes:
            counters["empty_or_unusable_files"] += 1
        all_boxes.extend(boxes)

    counters["files"] = len(files)
    return all_boxes, counters, fmts


# ------------------------------------------------------------------
# 统计层
# ------------------------------------------------------------------

def pct(values: list[float], q: float) -> float:
    """线性插值分位数（numpy 默认口径，写进报告便于复核）。"""
    return float(np.percentile(values, q)) if values else float("nan")


def summarize_heights(heights: list[float]) -> dict:
    arr = np.asarray(heights, dtype=float)
    return {
        "n": int(arr.size),
        "min": float(arr.min()),
        "max": float(arr.max()),
        "mean": float(arr.mean()),
        "std": float(arr.std(ddof=1)) if arr.size > 1 else 0.0,
        "p01": pct(heights, 1), "p05": pct(heights, 5),
        "p25": pct(heights, 25), "median": pct(heights, 50),
        "p75": pct(heights, 75), "p95": pct(heights, 95),
        "p99": pct(heights, 99),
    }


def assign_buckets(heights: list[float], buckets) -> dict:
    """按 [lo, hi) 半开区间分桶。返回每桶数量。"""
    counts = {name: 0 for name, _, _ in buckets}
    for h in heights:
        for name, lo, hi in buckets:
            if lo <= h < hi:
                counts[name] += 1
                break
    return counts


def recommend_buckets(heights: list[float], buckets, min_share: float):
    """
    只依据 GT 分布判断是否需要合并相邻的"过瘦"桶。

    算法（写死在代码里，避免事后按结果凑边界）：
      1. 统计各桶占比；
      2. 只要还存在占比 < min_share 的桶，且桶数 > 1：
         - 取**占比最小**的那个桶；
         - 优先与**左邻**合并（没有左邻则与右邻合并）；
         - 记录这一步合并，重新统计。
      3. 直到所有桶都 ≥ min_share，或只剩 1 个桶。

    为什么"优先与左邻"：小目标侧信息量最高（那是本项目难点所在），
    把低样本桶并到更"大"的一侧，比把大桶并进小桶更能保留小目标分辨率。
    这条规则同样与模型表现无关——本函数根本不读模型输出。
    """
    total = len(heights)
    if total == 0:
        return list(buckets), ["空数据，未做任何合并"], {}, {}

    counts = assign_buckets(heights, buckets)
    shares = {k: v / total for k, v in counts.items()}
    notes: list[str] = []
    merged = list(buckets)

    def recount(bs):
        c = assign_buckets(heights, bs)
        return c, {k: v / total for k, v in c.items()}

    guard = 0
    while len(merged) > 1 and guard < 10:
        guard += 1
        cur_counts, cur_shares = recount(merged)
        # 找出占比最小且低于阈值的桶
        below = [(s, i) for i, (n, _, _) in enumerate(merged)
                 if (s := cur_shares[n]) < min_share]
        if not below:
            break
        _, idx = min(below)                     # 占比最小的
        name, lo, hi = merged[idx]
        hi_disp = "∞" if hi >= 1e17 else f"{hi:.0f}"
        if idx > 0:                             # 与左邻合并
            lname, llo, _ = merged[idx - 1]
            notes.append(
                f"{name} 占比 {cur_shares[name]*100:.2f}% < {min_share*100:.0f}%，"
                f"并入左邻 {lname} → [{llo:.0f}, {hi_disp}) px"
                f"（合并后 {(cur_shares[lname] + cur_shares[name])*100:.2f}%）"
            )
            merged[idx - 1] = (f"{lname}+{name}", llo, hi)
            merged.pop(idx)
        else:                                   # 且为最左桶，与右邻合并
            rname, _, rhi = merged[idx + 1]
            rhi_disp = "∞" if rhi >= 1e17 else f"{rhi:.0f}"
            notes.append(
                f"{name} 占比 {cur_shares[name]*100:.2f}% < {min_share*100:.0f}%，"
                f"并入右邻 {rname} → [{lo:.0f}, {rhi_disp}) px"
                f"（合并后 {(cur_shares[name] + cur_shares[rname])*100:.2f}%）"
            )
            merged[idx + 1] = (f"{name}+{rname}", lo, rhi)
            merged.pop(idx)

    final_counts, final_shares = recount(merged)
    if not notes:
        notes.append(
            f"全部 {len(merged)} 个桶占比均 ≥ {min_share*100:.0f}%，"
            "无需合并，可按 PRD v1.1 原边界冻结"
        )
    low = [n for n, _, _ in merged if final_shares[n] < min_share]
    if low:
        notes.append(f"警告：合并后仍有低样本桶 {low}（总框数可能过少，请扩大样本）")

    return merged, notes, final_counts, final_shares


# ------------------------------------------------------------------
# 输出层
# ------------------------------------------------------------------

def write_histogram(heights: list[float], buckets, out_png: Path) -> None:
    """
    双面板图：
      左：高度直方图（0–160 px 截断显示，长尾单独说明），阴影标出桶边界
      右：累计分布（CDF），可一眼读出"多少比例的人 < 16 px"

    图注统一用英文，避免 Windows 上缺中文字体导致方框乱码。
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arr = np.asarray(heights, dtype=float)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.2), dpi=150)

    clip = 160
    shown = arr[arr <= clip]
    ax1.hist(shown, bins=np.arange(0, clip + 4, 4), color="#4C72B0", edgecolor="white", linewidth=0.4)
    for _, lo, hi in buckets:
        if lo > 0:
            ax1.axvline(lo, color="#C44E52", linestyle="--", linewidth=1)
        if hi < clip:
            ax1.axvline(hi, color="#C44E52", linestyle="--", linewidth=1)
    ax1.set_xlabel("bbox height in original image (px)")
    ax1.set_ylabel("number of boxes")
    ax1.set_title(f"Height distribution (shown <= {clip}px, {arr.size} boxes)")
    ax1.grid(alpha=0.25)

    ordered = np.sort(arr)
    cdf = np.arange(1, ordered.size + 1) / max(ordered.size, 1)
    ax2.plot(ordered[ordered <= clip], cdf[ordered <= clip], color="#55A868", linewidth=1.8)
    ax2.axhline(0.5, color="grey", linestyle=":", linewidth=1)
    for _, lo, _ in buckets:
        if lo <= 0:
            continue
        share = float((arr < lo).mean())
        ax2.axvline(lo, color="#C44E52", linestyle="--", linewidth=1)
        ax2.annotate(f"{share*100:.1f}% < {lo:.0f}px", xy=(lo, share),
                     xytext=(lo + 6, max(share - 0.12, 0.02)),
                     fontsize=8, color="#C44E52")
    ax2.set_xlabel("bbox height in original image (px)")
    ax2.set_ylabel("cumulative share of boxes")
    ax2.set_title("Cumulative distribution")
    ax2.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(out_png)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="VisDrone 行��框高度分布与 A1-A4 分桶统计")
    ap.add_argument("--ann-dir", required=True, help="标注目录（含 .txt）")
    ap.add_argument("--images", default=None, help="可选：图片目录，用于配对检查")
    ap.add_argument("--out", default="outputs/reports/dataset_size_analysis", help="输出目录")
    ap.add_argument("--min-share", type=float, default=MIN_BUCKET_SHARE, help="桶有效性下限（默认 0.05）")
    args = ap.parse_args()

    ann_dir = Path(args.ann_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 1. 读数据 ----------
    boxes, counters, fmts = collect(ann_dir)
    fmt_desc = ", ".join(f"{k} 字段: {v} 个文件" for k, v in sorted(fmts.items()))

    # ---------- 2. 按 PRD §6.1/§6.2 口径筛选 ----------
    # 主口径：category==1 且 score==1（这与后续训练用的正样本完全一致）
    ped_valid = [b for b in boxes if b.cat == CAT_PEDESTRIAN and b.score == 1]
    ped_score0 = [b for b in boxes if b.cat == CAT_PEDESTRIAN and b.score == 0]
    people = [b for b in boxes if b.cat == CAT_PEOPLE]

    heights = [b.h for b in ped_valid]
    if not heights:
        raise SystemExit(
            "[FATAL] 筛选后没有任何 pedestrian(1) 且 score==1 的框。\n"
            f"        原始类别计数：{ {k: v for k, v in counters.items() if k.startswith('raw_cat_')} }\n"
            "        请先确认类别枚举与 score 含义（PRD §6.2.0 门禁）。"
        )

    # ---------- 3. 统计 ----------
    h_stats = summarize_heights(heights)
    w_stats = summarize_heights([b.w for b in ped_valid])
    area_stats = summarize_heights([b.w * b.h for b in ped_valid])

    buckets = DEFAULT_BUCKETS
    # 提案桶的原始统计（用于展示"按 PRD 原边界切会怎样"）
    proposed_counts = assign_buckets(heights, buckets)
    proposed_shares = {k: v / len(heights) for k, v in proposed_counts.items()}
    # 按 ≥min_share 规则合并后的推荐桶
    merged_buckets, notes, counts, shares = recommend_buckets(heights, buckets, args.min_share)

    # A-01 开放项：people 类占比，决定是否需要单列覆盖率说明
    ped_like = len(ped_valid) + len(people)
    people_share = len(people) / ped_like if ped_like else 0.0

    # 每图摘要
    per_image: dict[str, list[float]] = defaultdict(list)
    for b in ped_valid:
        per_image[b.stem].append(b.h)

    total = len(heights)
    n_images = len(per_image)
    empty_images = counters["files"] - n_images

    # ---------- 4. 落盘 ----------
    stats = {
        "meta": {
            "ann_dir": str(ann_dir),
            "out_dir": str(out_dir),
            "files_scanned": counters["files"],
            "format": fmt_desc,
            "filters": "category==1(pedestrian) AND score==1 AND w>0 AND h>0",
            "measurement_scale": "原始图像像素，bbox 高度（非面积、非网络输入尺度）",
            "note": "本统计只使用 GT 标注，未使用任何模型预测，故不存在按模型表现调桶的可能",
        },
        "counters": {k: v for k, v in sorted(counters.items())},
        "boxes": {
            "kept_pedestrian_score1": total,
            "pedestrian_score0_dropped": len(ped_score0),
            "people_cat2_total": len(people),
            "people_share_of_person_like": round(people_share, 6),
        },
        "height_px": h_stats,
        "width_px": w_stats,
        "area_px2": area_stats,
        "buckets_proposed": [
            {"name": n, "lo": lo, "hi": (None if hi >= 1e17 else hi),
             "count": proposed_counts[n], "share": round(proposed_shares[n], 6)}
            for n, lo, hi in buckets
        ],
        "buckets_recommended": [
            {"name": n, "lo": lo, "hi": (None if hi >= 1e17 else hi),
             "count": counts[n], "share": round(shares[n], 6)}
            for n, lo, hi in merged_buckets
        ],
        "bucket_notes": notes,
        "per_image": {
            "images_with_boxes": n_images,
            "images_without_boxes": max(empty_images, 0),
            "boxes_per_image_mean": round(total / n_images, 2) if n_images else 0,
            "boxes_per_image_max": max((len(v) for v in per_image.values()), default=0),
        },
    }
    (out_dir / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    buckets_out = {
        "frozen": False,
        "frozen_note": "Phase 1 定稿后把 frozen 改为 true，此后任何改动都要在报告里说明原因",
        "buckets": stats["buckets_recommended"],
        "rule": "桶边界仅依据 GT 分布与 ≥5% 规则确定，禁止按模型表现调整",
    }
    (out_dir / "buckets.json").write_text(json.dumps(buckets_out, ensure_ascii=False, indent=2), encoding="utf-8")

    with (out_dir / "per_image.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.writer(f)
        wr.writerow(["image_stem", "n_boxes", "h_min", "h_median", "h_max"])
        for stem in sorted(per_image):
            hs = per_image[stem]
            wr.writerow([stem, len(hs), min(hs), statistics.median(hs), max(hs)])

    write_histogram(heights, buckets, out_dir / "height_hist.png")

    # ---------- 5. Markdown 报告 ----------
    def row(name, lo, hi, cnt, sh):
        return f"| {name} | {lo:.0f}–{'∞' if hi >= 1e17 else f'{hi:.0f}'} | {cnt} | {sh*100:.2f}% | {'✅' if sh >= args.min_share else '⚠️ 低样本'} |"

    lines = [
        "# 标注框尺寸分布分析（§8.1.2 分桶依据）",
        "",
        "> 本文件由 `tools/analyze_bbox_sizes.py` 自动生成。仅使用 GT 标注，未使用任何模型预测。",
        "",
        "## 1. 数据来源与口径",
        "",
        f"- 标注目录：`{ann_dir}`",
        f"- 扫描文件数：**{counters['files']}**（{fmt_desc}）",
        f"- 筛选规则：`category==1 (pedestrian)` **且** `score==1` **且** `w>0, h>0`",
        f"- 测量尺度：**原始图像像素**下的 bbox **高度**",
        "",
        "## 2. 框数构成（口径核对）",
        "",
        "| 项目 | 数量 |",
        "|---|---|",
        f"| 保留：pedestrian 且 score=1 | **{total}** |",
        f"| 丢弃：pedestrian 且 score=0（官方按忽略处理） | {len(ped_score0)} |",
        f"| 参考：people (category 2) | {len(people)} |",
        f"| bad_geometry（宽或高 ≤ 0） | {counters['bad_geometry_boxes']} |",
        f"| 字段数异常行 / 无法解析行 | {counters['bad_field_count_lines']} / {counters['unparsable_lines']} |",
        "",
        f"**people 类占 person-like 框（pedestrian+people）的 {people_share*100:.2f}%**"
        f"（PRD 开放项 A-01 阈值 30% → {'需在报告中单列覆盖率说明' if people_share > 0.30 else '暂不需要单列'}）",
        "",
        "## 3. bbox 高度分布（原图像素）",
        "",
        "| 统计量 | 值 (px) |",
        "|---|---|",
        f"| n | {h_stats['n']} |",
        f"| min / max | {h_stats['min']:.2f} / {h_stats['max']:.2f} |",
        f"| mean ± std | {h_stats['mean']:.2f} ± {h_stats['std']:.2f} |",
        f"| p01 / p05 | {h_stats['p01']:.2f} / {h_stats['p05']:.2f} |",
        f"| **median (p50)** | **{h_stats['median']:.2f}** |",
        f"| p75 / p95 / p99 | {h_stats['p75']:.2f} / {h_stats['p95']:.2f} / {h_stats['p99']:.2f} |",
        "",
        f"宽度中位数 {w_stats['median']:.2f} px，面积中位数 {area_stats['median']:.1f} px²。",
        "",
        "## 4. A1–A4 分桶占比（PRD 提案边界 16/32/64 px，未调整）",
        "",
        "| 桶 | 高度区间 (px) | 框数 | 占比 | 有效性 |",
        "|---|---|---|---|---|",
    ]
    lines += [row(n, lo, hi, proposed_counts[n], proposed_shares[n]) for n, lo, hi in buckets]
    lines += [
        "",
        "## 5. 合并判定（依据 ≥5% 规则，只看 GT 分布）",
        "",
    ]
    lines += [f"- {n}" for n in notes]
    lines += [
        "",
        "**推荐冻结边界**（合并后实测占比）：",
        "",
        "| 桶 | 高度区间 (px) | 框数 | 占比 |",
        "|---|---|---|---|",
    ]
    lines += [
        f"| {n} | {lo:.0f}–{'∞' if hi >= 1e17 else f'{hi:.0f}'} | {counts[n]} | {shares[n]*100:.2f}% |"
        for n, lo, hi in merged_buckets
    ]
    lines += [
        "",
        "> 该判定只依据 GT 分布。**不得**在看到 B1/B2 的模型指标后再回来改边界。",
        "",
        "## 6. 每图概况",
        "",
        f"- 含框图片数：{n_images}；空标注/无 pedestrian 图片数：{max(empty_images, 0)}",
        f"- 每图平均框数：{total / n_images:.2f}（最大 {max((len(v) for v in per_image.values()), default=0)}）",
        "",
        "## 7. 产物清单",
        "",
        "| 文件 | 用途 |",
        "|---|---|",
        "| `stats.json` | 全部统计，供后续脚本/报告引用 |",
        "| `buckets.json` | 推荐桶边界，Phase 1 定稿后置 `frozen: true` |",
        "| `height_hist.png` | 直方图 + CDF，答辩插图 |",
        "| `per_image.csv` | 每图框数摘要，用于排查异常图 |",
    ]
    (out_dir / "report.md").write_text("\n".join(lines), encoding="utf-8")

    # ---------- 6. 控制台摘要 ----------
    print("=" * 68)
    print("标注尺寸分析完成")
    print("=" * 68)
    print(f"文件数        : {counters['files']}  ({fmt_desc})")
    print(f"保留框数      : {total}   (pedestrian & score=1)")
    print(f"丢弃 score=0  : {len(ped_score0)}")
    print(f"高度中位数    : {h_stats['median']:.2f} px  (min {h_stats['min']:.1f}, max {h_stats['max']:.1f})")
    print("-" * 68)
    print("提案桶（PRD v1.1 原边界，未按结果调整）：")
    for n, lo, hi in buckets:
        hi_s = "inf" if hi >= 1e17 else f"{hi:.0f}"
        flag = "OK" if proposed_shares[n] >= args.min_share else "LOW(<5%)"
        print(f"{n:<12}{f'{lo:.0f}-{hi_s}':<18}{proposed_counts[n]:>8}{proposed_shares[n]*100:>9.2f}%  {flag}")
    print("-" * 68)
    print("推荐冻结桶（按 >=5% 规则合并后）：")
    for n, lo, hi in merged_buckets:
        hi_s = "inf" if hi >= 1e17 else f"{hi:.0f}"
        flag = "OK" if shares[n] >= args.min_share else "LOW"
        print(f"{n:<22}{f'{lo:.0f}-{hi_s}':<14}{counts[n]:>8}{shares[n]*100:>9.2f}%  {flag}")
    print("-" * 68)
    for n in notes:
        print("· " + n)
    print("-" * 68)
    print(f"输出目录: {out_dir.resolve()}")
    print("  stats.json / buckets.json / report.md / height_hist.png / per_image.csv")


if __name__ == "__main__":
    main()
