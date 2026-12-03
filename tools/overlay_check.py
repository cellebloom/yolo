"""
tools/overlay_check.py
================================================================
【这个脚本干什么】—— 全项目最便宜的一道闸门

把**转换后的 YOLO 标签反算回像素坐标**，画到图上，让你用眼睛确认
"框真的套在人身上"，而不是套在空气中。

【为什么必须做这一步】
VisDrone 的 bbox 是 (x_min, y_min, w, h)。如果误当成 (x1,y1,x2,y2)，
**代码不会报错**，只会让 mAP 掉到 0.0x。你会以为"模型不行"，
然后花两天调超参。画一张图就能立刻发现。

【两种工作模式】

  A) --images DIR （推荐，真正的目检）
     在原图上画框 → 直接看框有没有套住人。

  B) 无图片时（降级）
     在 **空白画布** 上按推断的图像尺寸画框。
     这能验证：
       ✅ 框是否在图像范围内
       ✅ 框的宽高比是否像行人（细长，约 1:1.5~1:2.5）
       ✅ 框的分布是否贴着边界（说明尺寸推断是否合理）
       ❌ **不能**验证"框是否真的套在人身上" —— 这必须等有图再跑

     降级模式的输出图会印上 "NO IMAGE - GEOMETRY CHECK ONLY" 水印，
     防止被误当成有效目检。

【用法】
  python tools/overlay_check.py --split val --n 20
  python tools/overlay_check.py --split val --n 20 --images datasets/VisDrone/raw/VisDrone2019-DET-val/images

【输出】
  outputs/reports/overlay/val_overlay_grid.png    4x5 拼图
  outputs/reports/overlay/val_overlay_stats.json  几何统计
================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

# 与 visdrone2yolo.py 保持一致
KNOWN_SIZES = [(960, 540), (1344, 756), (1360, 765), (1920, 1080), (2000, 1500), (2688, 1512)]
EDGE_TOL = 2.0


def read_label(txt: Path) -> list[tuple[float, float, float, float]]:
    """读 YOLO 标签，返回 [(cx, cy, w, h), ...]（归一化）。"""
    out = []
    if not txt.exists():
        return out
    for line in txt.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        try:
            out.append((float(p[1]), float(p[2]), float(p[3]), float(p[4])))
        except ValueError:
            continue
    return out


def read_raw_ann(txt: Path) -> tuple[float, float]:
    """读原始 VisDrone 标注，返回外接框最大值（用于推断图像尺寸）。"""
    mx = my = 0.0
    for line in txt.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.strip().rstrip(",").split(",")
        if len(p) != 8:
            continue
        try:
            x, y, w, h = map(float, p[:4])
        except ValueError:
            continue
        if w > 0 and h > 0:
            mx, my = max(mx, x + w), max(my, y + h)
    return mx, my


def infer_size(mx: float, my: float) -> tuple[int, int]:
    for kw, kh in KNOWN_SIZES:
        if abs(mx - kw) <= EDGE_TOL or abs(my - kh) <= EDGE_TOL:
            return kw, kh
    fit = [s for s in KNOWN_SIZES if s[0] >= mx and s[1] >= my]
    return min(fit, key=lambda s: s[0] * s[1]) if fit else KNOWN_SIZES[-1]


def main() -> None:
    ap = argparse.ArgumentParser(description="抽图目检 YOLO 标签几何正确性")
    ap.add_argument("--split", required=True)
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--label-dir", default=None, help="默认 datasets/VisDrone/processed/<split>/labels")
    ap.add_argument("--ann-dir", default=None, help="原始标注目录（推断尺寸用）")
    ap.add_argument("--images", default=None, help="图片目录；不给则进入纯几何检查模式")
    ap.add_argument("--out", default="outputs/reports/overlay")
    ap.add_argument("--cols", type=int, default=5)
    args = ap.parse_args()

    label_dir = Path(args.label_dir or f"datasets/VisDrone/processed/{args.split}/labels")
    ann_dir = Path(args.ann_dir or f"datasets/VisDrone/raw/VisDrone2019-DET-{args.split}/annotations")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    labels = sorted(label_dir.glob("*.txt"))
    if not labels:
        raise SystemExit(f"[FATAL] 标签目录为空: {label_dir}\n先跑 tools/visdrone2yolo.py")

    # 优先挑"有行人的图"，否则目检看不出框
    with_boxes = [p for p in labels if read_label(p)]
    pool = with_boxes if len(with_boxes) >= args.n else labels
    step = max(1, len(pool) // args.n)
    picked = pool[::step][:args.n]

    use_images = bool(args.images) and Path(args.images).exists()
    mode = "IMAGE_OVERLAY" if use_images else "GEOMETRY_ONLY"

    tiles = []
    stats = {
        "split": args.split,
        "mode": mode,
        "n_checked": len(picked),
        "per_image": [],
        "aspect_ratios": [],
        "px_heights": [],
        "out_of_bounds": 0,
        "degenerate": 0,
    }

    for lp in picked:
        stem = lp.stem
        boxes = read_label(lp)

        if use_images:
            img_path = Path(args.images) / f"{stem}.jpg"
            img = cv2.imread(str(img_path)) if img_path.exists() else None
            if img is None:
                continue
            h, w = img.shape[:2]
            canvas = img.copy()
        else:
            mx, my = read_raw_ann(ann_dir / f"{stem}.txt")
            w, h = infer_size(mx, my)
            # 画个淡网格，便于看坐标是否正确
            canvas = np.full((h, w, 3), 235, dtype=np.uint8)
            for gx in range(0, w, 100):
                cv2.line(canvas, (gx, 0), (gx, h), (215, 215, 215), 1)
            for gy in range(0, h, 100):
                cv2.line(canvas, (0, gy), (w, gy), (215, 215, 215), 1)

        n_ok = 0
        for (cx, cy, bw, bh) in boxes:
            # YOLO 的 w/h 是分别除以 img_w / img_h 的，**不是等比例**。
            # 所以宽高比必须回到像素尺度再算，否则会被 W/H 比拉偏。
            px_w = bw * w
            px_h = bh * h
            x1 = int((cx - bw / 2) * w)
            y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w)
            y2 = int((cy + bh / 2) * h)
            if x2 <= x1 or y2 <= y1:
                stats["degenerate"] += 1
                continue
            if x1 < -1 or y1 < -1 or x2 > w + 1 or y2 > h + 1:
                stats["out_of_bounds"] += 1
            stats["aspect_ratios"].append(round(px_h / max(px_w, 1e-6), 2))
            stats["px_heights"].append(round(px_h, 1))
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (60, 76, 231), 1)
            n_ok += 1

        stats["per_image"].append({"stem": stem, "size": f"{w}x{h}", "boxes": n_ok})

        # 缩略图 + 标注
        tw = 400
        th = int(h * (tw / w))
        thumb = cv2.resize(canvas, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(thumb, (0, 0), (tw - 1, 22), (40, 40, 40), -1)
        cv2.putText(thumb, f"{stem[:22]}  {w}x{h}  n={n_ok}", (5, 16),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
        if not use_images:
            cv2.putText(thumb, "NO IMAGE - GEOMETRY CHECK ONLY", (8, th - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 200), 1, cv2.LINE_AA)
        tiles.append(thumb)

    if not tiles:
        raise SystemExit("[FATAL] 没有可绘制的样本")

    # 拼图
    cols = args.cols
    rows = (len(tiles) + cols - 1) // cols
    th = max(t.shape[0] for t in tiles)
    tw = max(t.shape[1] for t in tiles)
    grid = np.full((rows * th, cols * tw, 3), 255, dtype=np.uint8)
    for i, t in enumerate(tiles):
        r, c = i // cols, i % cols
        grid[r * th:r * th + t.shape[0], c * tw:c * tw + t.shape[1]] = t

    header = 34
    banner = np.full((header, grid.shape[1], 3), 30, dtype=np.uint8)
    title = (f"YOLO label overlay - split={args.split} - mode={mode} - n={len(tiles)}")
    if not use_images:
        title += "  (no images available)"
    cv2.putText(banner, title, (10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                (255, 255, 255), 1, cv2.LINE_AA)
    final = np.vstack([banner, grid])

    out_png = out_dir / f"{args.split}_overlay_grid.png"
    cv2.imwrite(str(out_png), final)

    # 几何统计
    ar = np.array(stats["aspect_ratios"]) if stats["aspect_ratios"] else np.array([0.0])
    ph = np.array(stats["px_heights"]) if stats["px_heights"] else np.array([0.0])
    stats["aspect_ratio_summary"] = {
        "median": round(float(np.median(ar)), 2),
        "p05": round(float(np.percentile(ar, 5)), 2),
        "p95": round(float(np.percentile(ar, 95)), 2),
        "expected_range": (
            "VisDrone 行人框实测 h/w 中位约 2.5（p05≈1.5, p95≈3.7）。"
            "若中位接近 1.0，说明 w/h 被误当成了等比例缩放；"
            "若 > 5，可能是把宽高写反了。"
        ),
    }
    stats["px_height_summary"] = {
        "median": round(float(np.median(ph)), 1),
        "p05": round(float(np.percentile(ph, 5)), 1),
        "p95": round(float(np.percentile(ph, 95)), 1),
    }
    stats["verdict"] = {
        "out_of_bounds": stats["out_of_bounds"],
        "degenerate": stats["degenerate"],
        "geometry_ok": stats["out_of_bounds"] == 0 and stats["degenerate"] == 0,
        "aspect_ok": 1.5 <= float(np.median(ar)) <= 3.7,
        "note": (
            "GEOMETRY_ONLY 模式只能证明坐标换算自洽，"
            "不能证明框套在人身上；需有图片后重跑 IMAGE_OVERLAY"
            if not use_images else "IMAGE_OVERLAY 模式，可直接目视确认"
        ),
    }
    (out_dir / f"{args.split}_overlay_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 62)
    print(f"抽样 {len(tiles)} 张  模式={mode}")
    print("=" * 62)
    print(f"越界框       : {stats['out_of_bounds']}")
    print(f"退化框       : {stats['degenerate']}")
    print(f"宽高比中位数 : {stats['aspect_ratio_summary']['median']} "
          f"(p05={stats['aspect_ratio_summary']['p05']}, "
          f"p95={stats['aspect_ratio_summary']['p95']})")
    print("-" * 62)
    print(f"几何自洽     : {'PASS' if stats['verdict']['geometry_ok'] else 'FAIL'}")
    print(f"宽高比合理   : {'PASS' if stats['verdict']['aspect_ok'] else 'CHECK'}")
    print(f"拼图: {out_png.resolve()}")
    if not use_images:
        print("\n注意：当前无图片，只做了几何自洽检查。")
        print("      '框是否套在人身上' 必须等有图后重跑。")


if __name__ == "__main__":
    main()
