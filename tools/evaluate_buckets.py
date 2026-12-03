"""
tools/evaluate_buckets.py
================================================================
【这个脚本干什么】

按 **A1 / A2 / A3+** 三个尺寸桶分别报 AP 与 Recall。

`model.val()` 给的是**聚合 mAP**——它把所有人框混在一起算，看不出
"小目标检得怎么样"。而本项目最关心的恰恰是小目标。

【做法：为什么是"筛 GT 重跑 val"】

Ultralytics 没有内置的按尺寸分桶评测。所以这里用一种朴素的近似：

    对每个桶
        1. 生成一份临时标签目录，只保留该桶尺寸的 GT 框
        2. 把这份临时数据当成一个"只有该桶标注"的数据集
        3. 跑 model.val()，得到这个桶的 AP
        4. 删掉临时目录

**这是近似**，它忽略了"跨桶匹配"（一个预测框可能同时压到两个桶的 GT），
所以数值不会和官方 scale-aware AP 完全一致。
但它对**同口径下 B1 vs B2 的比较**依然有效——两边都用同一套近似。

【必须声明**
报告里要写：「分桶 AP 采用『筛 GT 重跑 val』近似，用于同口径模型对比，
不可与论文中的 scale-aware AP 直接比较。」

【桶定义来自哪里】
`configs/size_buckets.json`（frozen=true）。**脚本不硬编码边界**，
这样杜绝"事后按结果调桶"。

【用法】
  python tools/evaluate_buckets.py --weights outputs/runs/B1_640/weights/best.pt --tag B1
  python tools/evaluate_buckets.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2

【输出】
  outputs/reports/buckets_{tag}.json
  outputs/reports/buckets_{tag}.md
================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_CFG = Path("outputs/.ultralytics").resolve()
_CFG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CFG))

BUCKETS_JSON = Path("configs/size_buckets.json")


def load_buckets() -> list[dict]:
    if not BUCKETS_JSON.exists():
        raise SystemExit(f"[FATAL] 找不到 {BUCKETS_JSON}，先跑 tools/finalize_buckets.py")
    cfg = json.loads(BUCKETS_JSON.read_text(encoding="utf-8"))
    if not cfg.get("frozen"):
        print("[WARN] size_buckets.json 未冻结（frozen=false）。结果仅供参考。")
    return cfg["buckets"]


def in_bucket(h: float, lo: float, hi) -> bool:
    """高度 h 是否落在 [lo, hi) 内。hi=None 表示到无穷。"""
    if h < lo:
        return False
    if hi is None:
        return True
    return h < hi


def filter_labels(src_labels: Path, dst_labels: Path, images: dict[str, tuple[int, int]],
                  lo: float, hi) -> tuple[int, int]:
    """
    复制一份只含指定高度区间的标签。

    关键：YOLO 标签里的 h 是**归一化**的，要乘回图像高度才是像素值。
    所以需要每张图的尺寸。images 传 {stem: (w, h)}。

    返回 (写入文件数, 保留框数)。
    """
    dst_labels.mkdir(parents=True, exist_ok=True)
    n_files = n_kept = 0
    for f in sorted(src_labels.glob("*.txt")):
        stem = f.stem
        if stem not in images:
            continue
        _, img_h = images[stem]
        kept = []
        for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
            parts = line.split()
            if len(parts) != 5:
                continue
            try:
                c = parts[0]
                cx, cy, w, nh = (float(x) for x in parts[1:])
            except ValueError:
                continue
            h_px = nh * img_h
            if in_bucket(h_px, lo, hi):
                kept.append(f"{c} {cx:.6f} {cy:.6f} {w:.6f} {nh:.6f}")
                n_kept += 1
        # 空标签也要写（表示"这张图在该桶下没有目标"）
        (dst_labels / f"{stem}.txt").write_text(
            "\n".join(kept) + ("\n" if kept else ""), encoding="utf-8")
        n_files += 1
    return n_files, n_kept


def main() -> None:
    ap = argparse.ArgumentParser(description="按尺寸桶评测 AP")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True, help="用于命名的标签，如 B1 / B2")
    ap.add_argument("--val-root", default="datasets/VisDrone/processed/val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--device", default="0")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--out-dir", default="outputs/reports")
    args = ap.parse_args()

    import cv2
    from ultralytics import YOLO

    val_root = Path(args.val_root)
    src_labels = val_root / "labels"
    src_images = val_root / "images"
    if not src_labels.exists() or not src_images.exists():
        raise SystemExit(f"[FATAL] val 数据不全: {val_root}")

    buckets = load_buckets()

    # 1. 读所有图像尺寸（分桶需要把归一化 h 还原成像素）
    print("[1/3] 读取图像尺寸...")
    images: dict[str, tuple[int, int]] = {}
    for p in src_images.glob("*.jpg"):
        img = cv2.imread(str(p))
        if img is not None:
            h, w = img.shape[:2]
            images[p.stem] = (w, h)
    print(f"      {len(images)} 张")

    # 2. 基准：全部 GT（不筛桶），用于核对与 model.val 是否一致
    model = YOLO(args.weights)
    print("[2/3] 全量基线...")
    base = model.val(data="configs/dataset.yaml", imgsz=args.imgsz, batch=args.batch,
                     device=args.device, workers=args.workers,
                     conf=0.001, iou=0.7, plots=False, verbose=False)

    results = {
        "tag": args.tag,
        "weights": args.weights,
        "imgsz": args.imgsz,
        "overall": {
            "mAP50": round(float(base.box.map50), 4),
            "mAP50_95": round(float(base.box.map), 4),
            "precision": round(float(base.box.mp), 4),
            "recall": round(float(base.box.mr), 4),
        },
        "buckets": [],
        "method": "按桶筛选 GT 后重跑 val（近似，忽略跨桶匹配）",
        "caveat": "不可与论文 scale-aware AP 直接比较；仅用于同口径模型对比",
    }
    print(f"      全量 mAP50={results['overall']['mAP50']:.4f}")

    # 3. 逐桶
    print("[3/3] 逐桶评测...")
    tmp_root = Path("outputs/.tmp_buckets") / args.tag
    for b in buckets:
        name, lo, hi = b["name"], b["lo"], b["hi"]
        print(f"  -> {name} [{lo:.0f}, {'inf' if hi is None else f'{hi:.0f}'})")
        if tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)
        labels_dir = tmp_root / "labels"
        images_dir = tmp_root / "images"

        n_files, n_boxes = filter_labels(src_labels, labels_dir, images, lo, hi)
        if n_boxes == 0:
            print("     (该桶无 GT，跳过)")
            results["buckets"].append({"name": name, "lo": lo, "hi": hi,
                                       "gt_boxes": 0, "skipped": True})
            continue

        # 图片用软链接太麻烦，直接生成一个 yaml 指向原图 + 临时标签
        # Ultralytics 按 "同一父目录下的 labels/img 同名" 找标签，所以把图目录复制成结构
        # 更稳的做法：把 images 也建一个目录，里面放相对路径的 txt 列表
        images_dir.mkdir(parents=True, exist_ok=True)
        for stem in images:
            src = src_images / f"{stem}.jpg"
            dst = images_dir / f"{stem}.jpg"
            if not dst.exists():
                try:
                    dst.hardlink_to(src)
                except (OSError, AttributeError):
                    shutil.copy2(src, dst)

        yaml_path = tmp_root / "data.yaml"
        yaml_path.write_text(
            "path: {root}\ntrain: images\nval: images\nnames:\n  0: pedestrian\n".format(
                root=tmp_root.resolve().as_posix()),
            encoding="utf-8")

        try:
            m = model.val(data=str(yaml_path), imgsz=args.imgsz, batch=args.batch,
                          device=args.device, workers=args.workers,
                          conf=0.001, iou=0.7, plots=False, verbose=False)
            entry = {
                "name": name, "lo": lo, "hi": hi,
                "gt_boxes": n_boxes,
                "mAP50": round(float(m.box.map50), 4),
                "mAP50_95": round(float(m.box.map), 4),
                "precision": round(float(m.box.mp), 4),
                "recall": round(float(m.box.mr), 4),
            }
            print(f"     GT={n_boxes}  mAP50={entry['mAP50']:.4f}  R={entry['recall']:.4f}")
        except Exception as e:
            entry = {"name": name, "lo": lo, "hi": hi, "gt_boxes": n_boxes,
                     "error": f"{type(e).__name__}: {str(e)[:120]}"}
            print(f"     失败: {entry['error']}")
        results["buckets"].append(entry)

    if tmp_root.exists():
        shutil.rmtree(tmp_root, ignore_errors=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"buckets_{args.tag}.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    # Markdown
    L = [
        f"# 分桶评测结果（{args.tag}）",
        "",
        f"> 权重：`{args.weights}`  imgsz={args.imgsz}",
        "",
        "## 1. 全量基线",
        "",
        "| 指标 | 值 |",
        "|---|---|",
        f"| mAP@50 | {results['overall']['mAP50']} |",
        f"| mAP@50:95 | {results['overall']['mAP50_95']} |",
        f"| Precision | {results['overall']['precision']} |",
        f"| Recall | {results['overall']['recall']} |",
        "",
        "## 2. 分桶结果（原图像素高度）",
        "",
        "| 桶 | 区间 (px) | GT 框 | mAP@50 | mAP@50:95 | Recall |",
        "|---|---|---|---|---|---|",
    ]
    for b in results["buckets"]:
        hi_s = "∞" if b.get("hi") is None else f"{b['hi']:.0f}"
        if b.get("skipped"):
            L.append(f"| `{b['name']}` | {b['lo']:.0f}–{hi_s} | 0 | — | — | — |")
        elif "error" in b:
            L.append(f"| `{b['name']}` | {b['lo']:.0f}–{hi_s} | {b['gt_boxes']} | 失败 | — | — |")
        else:
            L.append(f"| `{b['name']}` | {b['lo']:.0f}–{hi_s} | {b['gt_boxes']} | "
                     f"**{b['mAP50']}** | {b['mAP50_95']} | {b['recall']} |")

    L += [
        "",
        "## 3. 方法说明与局限（必须随结果报告）",
        "",
        f"- 方法：{results['method']}",
        "- 每个桶生成一份只含该桶 GT 的临时标签，再跑 `model.val()`。",
        "- **忽略跨桶匹配**：一个预测框若同时压到两个桶的 GT，只会在各自桶内被计一次。",
        "- 因此数值与官方 scale-aware AP **不完全等价**。",
        "- 但同口径下比较 B1 与 B2 **有效**，因为两边用的是同一套近似。",
        "",
        f"> {results['caveat']}",
    ]
    (out_dir / f"buckets_{args.tag}.md").write_text("\n".join(L), encoding="utf-8")

    print("-" * 66)
    print("分桶结果：")
    for b in results["buckets"]:
        if "mAP50" in b:
            print(f"  {b['name']:<22} GT={b['gt_boxes']:>5}  "
                  f"mAP50={b['mAP50']:.4f}  R={b['recall']:.4f}")
    print(f"输出: {out_dir}/buckets_{args.tag}.json / .md")


if __name__ == "__main__":
    main()
