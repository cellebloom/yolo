"""
tools/zoom_check.py
================================================================
【这个脚本干什么】

上一张 4×5 拼图解决了"框在图里位置对不对"，但**没解决最关键的疑问**：
框里到底是不是一个人？

因为 VisDrone 的行人只有 10–40 像素高，在一张 2000 宽的图缩成 400 宽之后，
框只剩下 2–8 像素——肉眼根本看不出里面是什么。

本脚本的做法：**把每个框周围裁一块出来，放大 8 倍，拼成"证件照墙"**。
每格显示：
    - 放大后的框内区域（框用红线描出）
    - 该框在原图里的 c 坐标与像素宽高

这样一眼就能判断：
    ✅ 框中心有一个人形
    ❌ 框套在空地上 / 套在车上 / 框比人大很多

【为什么这是 Gate 1 的核心证据】
"坐标换算对不对"可以用算术验证；但"框的语义对不对"（真的是人，不是车）
只能靠眼睛。这个脚本就是把这个"眼睛"做到看得清。

【用法】
  python tools/zoom_check.py --split val --n 12 --per-image 6 --zoom 8

【输出】
  outputs/reports/overlay/val_zoom_grid.png
  outputs/reports/overlay/val_zoom_stats.json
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


def read_label(txt: Path):
    out = []
    if not txt.exists():
        return out
    for line in txt.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        try:
            out.append(tuple(float(p[i]) for i in range(1, 5)))
        except ValueError:
            continue
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="放大裁剪，验证框内确实是人")
    ap.add_argument("--split", default="val")
    ap.add_argument("--images", default=None)
    ap.add_argument("--label-dir", default=None)
    ap.add_argument("--n", type=int, default=12, help="抽几张图")
    ap.add_argument("--per-image", type=int, default=6, help="每张图取几个框")
    ap.add_argument("--zoom", type=int, default=8)
    ap.add_argument("--cell", type=int, default=120, help="每格像素边长")
    ap.add_argument("--out", default="outputs/reports/overlay")
    args = ap.parse_args()

    img_dir = Path(args.images or f"datasets/VisDrone/processed/{args.split}/images")
    lbl_dir = Path(args.label_dir or f"datasets/VisDrone/processed/{args.split}/labels")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not img_dir.exists():
        raise SystemExit(f"[FATAL] 图片目录不存在: {img_dir}\n"
                         "先跑 tools/fetch_visdrone_images.py")

    labels = [p for p in sorted(lbl_dir.glob("*.txt")) if read_label(p)]
    if not labels:
        raise SystemExit(f"[FATAL] 没有含标注的标签文件: {lbl_dir}")

    step = max(1, len(labels) // args.n)
    picked = labels[::step][:args.n]

    cells = []
    stats = {"n_images": 0, "n_boxes": 0, "crops": []}

    for lp in picked:
        img_path = img_dir / f"{lp.stem}.jpg"
        img = cv2.imread(str(img_path)) if img_path.exists() else None
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = read_label(lp)
        stats["n_images"] += 1

        # 均匀取几个框（不取前几个，避免都在同一角落）
        k = min(args.per_image, len(boxes))
        idxs = [round(i * (len(boxes) - 1) / max(k - 1, 1)) for i in range(k)] if k > 1 else [0]

        for bi in idxs:
            cx, cy, bw, bh = boxes[bi]
            x1 = int((cx - bw / 2) * w); y1 = int((cy - bh / 2) * h)
            x2 = int((cx + bw / 2) * w); y2 = int((cy + bh / 2) * h)
            # 用框的中心与边长，向外扩一圈上下文
            ccx, ccy = (x1 + x2) // 2, (y1 + y2) // 2
            side = max(24, int(max(x2 - x1, y2 - y1) * 3))
            sx1 = max(0, ccx - side // 2); sy1 = max(0, ccy - side // 2)
            sx2 = min(w, sx1 + side); sy2 = min(h, sy1 + side)

            crop = img[sy1:sy2, sx1:sx2]
            if crop.size == 0:
                continue
            up = cv2.resize(crop, (args.cell, args.cell), interpolation=cv2.INTER_NEAREST)

            # 在放大图上把框描出来（坐标要按缩放比例映射）
            scale_x = args.cell / max(crop.shape[1], 1)
            scale_y = args.cell / max(crop.shape[0], 1)
            rx1 = int((x1 - sx1) * scale_x); ry1 = int((y1 - sy1) * scale_y)
            rx2 = int((x2 - sx1) * scale_x); ry2 = int((y2 - sy1) * scale_y)
            cv2.rectangle(up, (rx1, ry1), (rx2, ry2), (0, 0, 255), 1)

            label = f"{lp.stem[:10]} #{bi} {x2-x1}x{y2-y1}px"
            cv2.rectangle(up, (0, 0), (args.cell, 14), (30, 30, 30), -1)
            cv2.putText(up, label, (2, 11), cv2.FONT_HERSHEY_SIMPLEX, 0.32,
                        (255, 255, 255), 1, cv2.LINE_AA)

            cells.append(up)
            stats["n_boxes"] += 1
            stats["crops"].append({
                "stem": lp.stem, "box_index": bi,
                "px_w": x2 - x1, "px_h": y2 - y1,
                "norm_w": round(bw, 5), "norm_h": round(bh, 5),
            })

    if not cells:
        raise SystemExit("[FATAL] 没有生成任何裁剪")

    cols = args.per_image
    rows = (len(cells) + cols - 1) // cols
    cell = args.cell
    grid = np.full((rows * (cell + 2), cols * (cell + 2), 3), 255, dtype=np.uint8)
    for i, c in enumerate(cells):
        r, col = i // cols, i % cols
        y0 = r * (cell + 2) + 1
        x0 = col * (cell + 2) + 1
        grid[y0:y0 + c.shape[0], x0:x0 + c.shape[1]] = c

    header = 34
    banner = np.full((header, grid.shape[1], 3), 30, dtype=np.uint8)
    cv2.putText(banner, f"Zoom check - {args.split} - {len(cells)} boxes at {args.zoom}x-ish "
                        f"(each cell = one GT box + context, red = box)",
                (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    final = np.vstack([banner, grid])

    out_png = out_dir / f"{args.split}_zoom_grid.png"
    cv2.imwrite(str(out_png), final)

    sizes = [c["px_h"] for c in stats["crops"]]
    stats["px_height_summary"] = {
        "n": len(sizes),
        "min": min(sizes) if sizes else None,
        "median": float(np.median(sizes)) if sizes else None,
        "max": max(sizes) if sizes else None,
    }
    stats["how_to_read"] = (
        "每格是原图中该 GT 框周围约 3 倍边长的一小块，放大到 cell 像素。"
        "红线是框。看框中央是否有明显的人形（俯视：小椭圆/方块 + 影子）。"
        "若框套在车上、或明显偏离人 → 坐标或类别口径有问题。"
    )
    (out_dir / f"{args.split}_zoom_stats.json").write_text(
        json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 62)
    print(f"放大检查：{stats['n_images']} 张图，{stats['n_boxes']} 个框")
    print("=" * 62)
    print(f"框高分布（原图像素）：min={stats['px_height_summary']['min']}, "
          f"median={stats['px_height_summary']['median']}, "
          f"max={stats['px_height_summary']['max']}")
    print(f"拼图: {out_png.resolve()}")
    print("\n请打开图片确认：每个红框中央是否有明显的人形。")


if __name__ == "__main__":
    main()
