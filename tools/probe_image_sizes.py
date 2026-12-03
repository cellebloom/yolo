"""
tools/probe_image_sizes.py
================================================================
【这个脚本干什么】

抽样下载少量 VisDrone 原图，用 OpenCV 读出**真实像素尺寸**，
回答一个决定 H1 成败的问题：原图到底多大？

【为什么必须实测】
"1280 输入 vs 640 输入"的收益，完全取决于原生分辨率：
  - 原图 1920×1080，imgsz=1280 → scale 0.67（**缩小**，信息保留）
  - 原图  960×540 ，imgsz=1280 → scale 1.33（**放大**，无新信息）
同样是 1280，一个是有效改进，一个是纯浪费。

【镜像说明】
huggingface.co 时有连接超时，故优先用 hf-mirror.com（内容相同的镜像）。
两个地址都会试，哪个通用哪个。

【用法】
  python tools/probe_image_sizes.py --n 24
  python tools/probe_image_sizes.py --n 6 --split val

【输出】
  outputs/reports/image_size_probe.json
  datasets/VisDrone/_probe_images/*.jpg   （抽样图，约 0.4MB/张）
================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

REPO = "jeyanthangj2004/Visdrone-raw"
BASES = [
    f"https://hf-mirror.com/datasets/{REPO}/resolve/main",
    f"https://huggingface.co/datasets/{REPO}/resolve/main",
]
CACHE = Path("datasets/VisDrone/_probe_images")
KNOWN = [(960, 540), (1344, 756), (1360, 765), (1920, 1080), (2000, 1500), (2688, 1512)]
EDGE_TOL = 2.0


def ann_extent(ann: Path) -> tuple[float, float]:
    mx = my = 0.0
    if not ann.exists():
        return 0.0, 0.0
    for line in ann.read_text(encoding="utf-8", errors="replace").splitlines():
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


def pick(ann_dir: Path, n: int) -> list[str]:
    """
    分层抽样：按标注外接框的 max(x+w) 排序后等距取点，
    让样本覆盖不同分辨率族，而不是随机抽到一堆同尺寸的图。
    """
    entries = []
    for f in sorted(ann_dir.glob("*.txt")):
        mx, _ = ann_extent(f)
        entries.append((mx, f.stem))
    entries.sort()
    if not entries:
        return []
    n = min(n, len(entries))
    idxs = sorted({round(i * (len(entries) - 1) / max(n - 1, 1)) for i in range(n)})
    return [entries[i][1] for i in idxs]


def download(split: str, stem: str) -> Path | None:
    dest = CACHE / f"{stem}.jpg"
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    rel = f"VisDrone2019-DET-{split}/images/{stem}.jpg"
    for base in BASES:
        for attempt in range(2):
            try:
                req = urllib.request.Request(
                    f"{base}/{rel}", headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    dest.write_bytes(r.read())
                return dest
            except Exception:
                time.sleep(1.5)
    return None


def main() -> None:
    ap = argparse.ArgumentParser(description="抽样实测 VisDrone 原图分辨率")
    ap.add_argument("--split", default="val")
    ap.add_argument("--n", type=int, default=24)
    ap.add_argument("--out", default="outputs/reports/image_size_probe.json")
    args = ap.parse_args()

    ann_dir = Path(f"datasets/VisDrone/raw/VisDrone2019-DET-{args.split}/annotations")
    CACHE.mkdir(parents=True, exist_ok=True)
    if not ann_dir.exists():
        raise SystemExit(f"[FATAL] 标注目录不存在: {ann_dir}")

    stems = pick(ann_dir, args.n)
    print(f"抽样 {len(stems)} 张（split={args.split}）")

    results = []
    for i, stem in enumerate(stems, 1):
        p = download(args.split, stem)
        if not p:
            print(f"  [{i}/{len(stems)}] {stem}  下载失败")
            continue
        img = cv2.imread(str(p))
        if img is None:
            print(f"  [{i}/{len(stems)}] {stem}  无法解码")
            continue
        h, w = img.shape[:2]
        mx, my = ann_extent(ann_dir / f"{stem}.txt")
        results.append({
            "stem": stem, "width": w, "height": h,
            "ann_max_x_plus_w": round(mx, 1),
            "ann_max_y_plus_h": round(my, 1),
        })
        print(f"  [{i}/{len(stems)}] {stem}  ->  {w} x {h}   "
              f"(标注外接 {mx:.0f} x {my:.0f})")

    if not results:
        raise SystemExit("[FATAL] 没有成功读取任何图片（网络问题？）")

    counts = Counter(f"{r['width']}x{r['height']}" for r in results)
    # 校验：标注外接值必须 <= 实测尺寸
    violations = [
        r for r in results
        if r["ann_max_x_plus_w"] > r["width"] + EDGE_TOL
        or r["ann_max_y_plus_h"] > r["height"] + EDGE_TOL
    ]

    payload = {
        "split": args.split,
        "n_sampled": len(results),
        "resolution_counts": dict(counts),
        "details": results,
        "annotation_within_image": {
            "violations": len(violations),
            "ok": len(violations) == 0,
            "note": "标注外接值超过实测图像尺寸 = 之前推断的分辨率偏小",
        },
        "note": "抽样结果，非全量统计；用于确定量级与 scale",
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    print("-" * 62)
    for k, v in counts.most_common():
        print(f"  {k}: {v} 张 ({v/len(results)*100:.1f}%)")
    print("-" * 62)
    if violations:
        print(f"⚠️  {len(violations)} 张图的标注超出了实测尺寸 —— 说明旧推断偏小")
        for r in violations[:5]:
            print(f"    {r['stem']}: 图 {r['width']}x{r['height']}, "
                  f"标注 {r['ann_max_x_plus_w']}x{r['ann_max_y_plus_h']}")
    else:
        print("✅ 所有标注都落在实测图像范围内")
    print(f"输出: {out}")


if __name__ == "__main__":
    main()
