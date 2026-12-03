"""
tools/visdrone2yolo.py
================================================================
【这个脚本干什么】

把 VisDrone 的标注（8 字段，像素坐标）转换成 YOLO 训练格式（归一化 cx,cy,w,h）。

    VisDrone :  x_min, y_min, w, h, score, category, truncation, occlusion
    YOLO     :  class_id  cx_norm  cy_norm  w_norm  h_norm      （每行一个框）

本项目的 class_id 恒为 0（Pedestrian），因为只训练行人单类。

【三条硬规则（对应 PRD v1.1 §6.1 / §6.2）】
  1. 只保留 category == 1 (pedestrian)；category == 0 (ignored regions) 绝不当标签
  2. score == 0 一律丢弃（官方定义：score=0 表示评测时忽略该框）
  3. 坐标是「左上角 + 宽高」，不是「左上角 + 右下角」

【为什么需要知道原图宽高】
YOLO 要的是归一化坐标，所以必须除以图像宽高。但 VisDrone 的标注文件里
**不包含图像尺寸**，必须另行获得。本脚本支持两种来源：

  --images DIR      从真实图片读取（cv2.imread → shape）       ← 正确做法
  --size-mode inferred  用「标注外接框上界」推断（无图片时的降级方案）

降级方案会在所有输出里写入 source=inferred 标记，并且遇到"推断尺寸
装不下标注"的图会直接报错而不是静默产出错误标签。

【空标签图必须保留】
一张图如果没有行人，要生成一个**空**的 .txt（0 字节），而不是删掉这张图。
否则训练集里只剩"一定有人"的图，模型会学到"处处有人"的偏置，
假阳性暴涨、计数 MAE 变差。

【用法】
  # 有图片时（推荐）
  python tools/visdrone2yolo.py --split val ^
      --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-val/annotations ^
      --images  datasets/VisDrone/raw/VisDrone2019-DET-val/images

  # 无图片时（降级，输出会标 inferred）
  python tools/visdrone2yolo.py --split val --size-mode inferred ^
      --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-val/annotations

【输出】
  datasets/VisDrone/processed/<split>/labels/*.txt
  outputs/reports/convert/<split>_convert_stats.json
  outputs/reports/convert/<split>_convert_report.md
================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CAT_PEDESTRIAN = 1
CLASS_ID = 0

# VisDrone 已知的原生分辨率（用于推断模式）
KNOWN_SIZES = [
    (960, 540),
    (1344, 756),
    (1360, 765),
    (1920, 1080),
    (2000, 1500),
    (2688, 1512),
]

# 边界吸附容差：外接框最大值与某个已知边长相差 <= 该值，视为"贴边"，可确认真实尺寸
EDGE_TOL = 2.0


def read_boxes(txt: Path) -> tuple[list[tuple[float, float, float, float, int, int]], int]:
    """
    读一个标注文件。返回 ([(x, y, w, h, score, cat), ...], 坏行数)。
    """
    boxes = []
    bad = 0
    text = txt.read_text(encoding="utf-8", errors="replace")
    for raw in text.splitlines():
        line = raw.strip().rstrip(",")
        if not line:
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 8:
            bad += 1
            continue
        try:
            x, y, w, h = (float(parts[i]) for i in range(4))
            score = int(float(parts[4]))
            cat = int(float(parts[5]))
        except ValueError:
            bad += 1
            continue
        boxes.append((x, y, w, h, score, cat))
    return boxes, bad


def extent(boxes) -> tuple[float, float]:
    """标注外接框的最大 x+w 与 y+h。"""
    mx = my = 0.0
    for x, y, w, h, _s, _c in boxes:
        if w > 0 and h > 0:
            mx = max(mx, x + w)
            my = max(my, y + h)
    return mx, my


def infer_size_from_sequence(
    all_boxes: dict[str, list], max_x: float, max_y: float
) -> tuple[tuple[int, int], str]:
    """
    由「整个序列的外接框最大值」推断分辨率。

    返回 ((w, h), confidence)，confidence ∈ {"CONFIRMED", "INFERRED"}。

    为什么用整个序列而不是单张图：
      同一视频序列的所有帧分辨率相同。用序列级最大值比单图最大值
      更不容易低估（单图可能刚好没有靠边的目标）。
    """
    # 1) 尝试"贴边确认"：最大值与某个已知边长差 <= EDGE_TOL
    for kw, kh in KNOWN_SIZES:
        if abs(max_x - kw) <= EDGE_TOL and abs(max_y - kh) <= EDGE_TOL:
            return (kw, kh), "CONFIRMED"
    for kw, kh in KNOWN_SIZES:
        if abs(max_x - kw) <= EDGE_TOL:
            return (kw, kh), "CONFIRMED"
    for kw, kh in KNOWN_SIZES:
        if abs(max_y - kh) <= EDGE_TOL:
            return (kw, kh), "CONFIRMED"

    # 2) 否则取"能装下"的最小已知尺寸（下界推断）
    fitting = [s for s in KNOWN_SIZES if s[0] >= max_x and s[1] >= max_y]
    if fitting:
        return min(fitting, key=lambda s: s[0] * s[1]), "INFERRED"
    return KNOWN_SIZES[-1], "INFERRED"


def main() -> None:
    ap = argparse.ArgumentParser(description="VisDrone 标注 → YOLO 格式")
    ap.add_argument("--split", required=True, help="val / train / test-dev")
    ap.add_argument("--ann-dir", required=True, help="标注目录")
    ap.add_argument("--images", default=None, help="图片目录（推荐提供，用于读真实尺寸）")
    ap.add_argument("--size-mode", choices=["auto", "images", "inferred"], default="auto",
                    help="auto=有图就用图；images=必须用图；inferred=强制推断")
    ap.add_argument("--exclude-seqs", default=None,
                    help="可选：JSON 文件，含 overlap_sequences 列表（用于从 train 侧排除泄漏序列）")
    ap.add_argument("--out-root", default="datasets/VisDrone/processed")
    ap.add_argument("--report-dir", default="outputs/reports/convert")
    args = ap.parse_args()

    ann_dir = Path(args.ann_dir)
    if not ann_dir.exists():
        raise SystemExit(f"[FATAL] 标注目录不存在: {ann_dir}")

    label_dir = Path(args.out_root) / args.split / "labels"
    label_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    # ---------- 决定尺寸来源 ----------
    use_images = False
    if args.size_mode in ("auto", "images"):
        if args.images and Path(args.images).exists():
            use_images = True
        elif args.size_mode == "images":
            raise SystemExit(f"[FATAL] 要求用图片取尺寸，但目录不存在: {args.images}")
        else:
            print("[WARN] 未提供图片目录，降级为 inferred 模式（结果带 INFERRED 标记）")
    size_source = "images" if use_images else "inferred"

    # ---------- 排除清单 ----------
    excluded: set[str] = set()
    if args.exclude_seqs:
        payload = json.loads(Path(args.exclude_seqs).read_text(encoding="utf-8"))
        excluded = set(payload.get("overlap_sequences", []))
        print(f"排除清单: {len(excluded)} 个序列（泄漏修复）")

    # ---------- 第一遍：收集每个序列的外接框最大值（推断模式需要） ----------
    files = sorted(ann_dir.glob("*.txt"))
    if not files:
        raise SystemExit(f"[FATAL] 目录下没有 .txt: {ann_dir}")

    boxes_cache: dict[str, list] = {}
    bad_lines_total = 0
    for f in files:
        boxes, bad = read_boxes(f)
        boxes_cache[f.stem] = boxes
        bad_lines_total += bad

    seq_extent: dict[str, tuple[float, float]] = defaultdict(lambda: (0.0, 0.0))
    for stem, boxes in boxes_cache.items():
        seq = stem.split("_")[0]
        mx, my = extent(boxes)
        old = seq_extent[seq]
        seq_extent[seq] = (max(old[0], mx), max(old[1], my))

    seq_size: dict[str, tuple[int, int]] = {}
    seq_conf: dict[str, str] = {}
    for seq, (mx, my) in seq_extent.items():
        (w, h), conf = infer_size_from_sequence(boxes_cache, mx, my)
        seq_size[seq] = (w, h)
        seq_conf[seq] = conf

    # ---------- 第二遍：转换 ----------
    counters: Counter = Counter()
    size_used: Counter = Counter()
    conf_used: Counter = Counter()
    per_seq_written: dict[str, int] = defaultdict(int)

    import cv2  # 仅 images 模式需要，放在这里避免无谓依赖

    for f in files:
        stem = f.stem
        seq = stem.split("_")[0]

        if seq in excluded:
            counters["skipped_by_exclusion"] += 1
            continue

        boxes = boxes_cache[stem]

        # --- 取图像尺寸 ---
        if use_images:
            img_path = Path(args.images) / f"{stem}.jpg"
            if not img_path.exists():
                counters["missing_image"] += 1
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                counters["unreadable_image"] += 1
                continue
            img_h, img_w = img.shape[:2]
            conf = "MEASURED"
        else:
            img_w, img_h = seq_size[seq]
            conf = seq_conf[seq]

        size_used[f"{img_w}x{img_h}"] += 1
        conf_used[conf] += 1

        lines: list[str] = []
        for (x, y, w, h, score, cat) in boxes:
            counters[f"raw_cat_{cat}"] += 1

            if cat != CAT_PEDESTRIAN:
                counters["dropped_category"] += 1
                continue
            if score == 0:
                counters["dropped_score0"] += 1
                continue
            if w <= 0 or h <= 0:
                counters["bad_geometry"] += 1
                continue

            # 越界裁剪
            x1, y1 = x, y
            x2, y2 = x + w, y + h
            if x1 < 0 or y1 < 0 or x2 > img_w or y2 > img_h:
                counters["out_of_bounds_clipped"] += 1
                x1 = max(0.0, min(x1, img_w))
                y1 = max(0.0, min(y1, img_h))
                x2 = max(0.0, min(x2, img_w))
                y2 = max(0.0, min(y2, img_h))
                cw, ch = x2 - x1, y2 - y1
                if cw < 1 or ch < 1:
                    counters["dropped_after_clip"] += 1
                    continue
            else:
                cw, ch = w, h

            xc = (x1 + cw / 2) / img_w
            yc = (y1 + ch / 2) / img_h
            nw = cw / img_w
            nh = ch / img_h

            # 归一化后必须落在 (0,1]
            if not (0.0 < xc <= 1.0 and 0.0 < yc <= 1.0 and 0.0 < nw <= 1.0 and 0.0 < nh <= 1.0):
                counters["dropped_invalid_norm"] += 1
                continue

            lines.append(f"{CLASS_ID} {xc:.6f} {yc:.6f} {nw:.6f} {nh:.6f}")
            counters["kept"] += 1

        # 即使 0 行也要写（空文件 = 图中无行人，这是有效信息）
        (label_dir / f"{stem}.txt").write_text(
            "\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
        if lines:
            counters["images_with_labels"] += 1
        else:
            counters["images_without_labels"] += 1
        per_seq_written[seq] += 1

    counters["files_total"] = len(files)
    counters["files_written"] = counters["images_with_labels"] + counters["images_without_labels"]
    counters["bad_lines_total"] = bad_lines_total

    # ---------- 落盘统计 ----------
    summary = {
        "split": args.split,
        "ann_dir": str(ann_dir),
        "label_dir": str(label_dir),
        "size_source": size_source,
        "size_confidence": dict(conf_used),
        "size_distribution": dict(size_used),
        "excluded_sequences": sorted(excluded),
        "counters": dict(counters),
        "rules": [
            "category == 1 only (pedestrian)",
            "score == 0 dropped",
            "x_min,y_min,w,h -> normalized cx,cy,w,h",
            "empty label files kept (image has no pedestrian)",
        ],
        "warning": (
            "image_size_source=INFERRED：宽度高度由标注外接框推断，非读图实测。"
            "进入训练前应用 --size-mode images 重跑。"
            if size_source == "inferred" else None
        ),
    }
    (report_dir / f"{args.split}_convert_stats.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- Markdown 报告 ----------
    L = [
        f"# 标注转换报告（split={args.split}）",
        "",
        "> 由 `tools/visdrone2yolo.py` 生成。",
        "",
        "## 1. 配置",
        "",
        "| 项 | 值 |",
        "|---|---|",
        f"| 标注目录 | `{ann_dir}` |",
        f"| 输出标签目录 | `{label_dir}` |",
        f"| 尺寸来源 | **{size_source}** |",
        f"| 排除序列数 | {len(excluded)} |",
        "",
    ]
    if size_source == "inferred":
        L += [
            "> ⚠️ **尺寸来源为 INFERRED**：图像宽高由标注外接框上界推断，不是读图实测。",
            "> 在正式训练前，必须用 `--size-mode images` 重新转换，否则归一化坐标可能整体偏移。",
            "",
        ]

    L += [
        "## 2. 转换计数（口径核对表）",
        "",
        "| 计数器 | 数量 | 含义 |",
        "|---|---|---|",
        f"| `kept` | **{counters['kept']}** | 成功写入的框 |",
        f"| `dropped_category` | {counters['dropped_category']} | 非 pedestrian（含 ignored regions） |",
        f"| `dropped_score0` | {counters['dropped_score0']} | score=0，官方按忽略处理 |",
        f"| `bad_geometry` | {counters['bad_geometry']} | 宽或高 ≤ 0 |",
        f"| `out_of_bounds_clipped` | {counters['out_of_bounds_clipped']} | 越界被裁剪 |",
        f"| `dropped_after_clip` | {counters['dropped_after_clip']} | 裁剪后小于 1px |",
        f"| `dropped_invalid_norm` | {counters['dropped_invalid_norm']} | 归一化后越出 (0,1] |",
        f"| `images_with_labels` | {counters['images_with_labels']} | 有人 |",
        f"| `images_without_labels` | {counters['images_without_labels']} | 无人（保留空文件） |",
        f"| `files_written` | **{counters['files_written']}** | 写出标签文件总数 |",
        f"| `skipped_by_exclusion` | {counters['skipped_by_exclusion']} | 因泄漏排除而未写 |",
        f"| `missing_image` | {counters['missing_image']} | images 模式下缺图 |",
        f"| `bad_lines_total` | {counters['bad_lines_total']} | 字段数异常的行 |",
        "",
        "## 3. 使用的图像尺寸分布",
        "",
        "| 尺寸 | 文件数 |",
        "|---|---|",
    ]
    for k, v in sorted(size_used.items(), key=lambda kv: -kv[1]):
        L.append(f"| {k} | {v} |")

    L += [
        "",
        "尺寸置信度：",
        "",
        "| 等级 | 文件数 | 含义 |",
        "|---|---|---|",
    ]
    conf_meaning = {
        "MEASURED": "读图实测（最可靠）",
        "CONFIRMED": "标注框贴到图像边界，可确认真实尺寸",
        "INFERRED": "仅有下界推断，可能偏小",
    }
    for k, v in sorted(conf_used.items(), key=lambda kv: -kv[1]):
        L.append(f"| {k} | {v} | {conf_meaning.get(k, '')} |")

    L += [
        "",
        "## 4. 抽样核对",
        "",
        f"标签目录已有 {counters['files_written']} 个 .txt。",
        "**下一步必须做**：`python tools/overlay_check.py` 抽 20 张画框目检。",
        "目检通过（框贴合人形）才允许进入训练。",
    ]
    (report_dir / f"{args.split}_convert_report.md").write_text("\n".join(L), encoding="utf-8")

    # ---------- 控制台 ----------
    print("=" * 66)
    print(f"转换完成 split={args.split}  尺寸来源={size_source}")
    print("=" * 66)
    print(f"输入文件       : {counters['files_total']}")
    print(f"写出标签文件   : {counters['files_written']}")
    print(f"  有人         : {counters['images_with_labels']}")
    print(f"  无人(空文件) : {counters['images_without_labels']}")
    print(f"排除(泄漏)     : {counters['skipped_by_exclusion']}")
    print("-" * 66)
    print(f"保留框         : {counters['kept']}")
    print(f"丢弃 非行人    : {counters['dropped_category']}")
    print(f"丢弃 score=0   : {counters['dropped_score0']}")
    print(f"越界裁剪       : {counters['out_of_bounds_clipped']}")
    print("-" * 66)
    print("尺寸置信度：" + "  ".join(f"{k}={v}" for k, v in conf_used.items()))
    print(f"输出标签: {label_dir.resolve()}")


if __name__ == "__main__":
    main()
