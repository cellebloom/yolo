"""
tools/make_error_examples.py
================================================================
【这个脚本干什么】

生成 PRD D-08 要求的 **4 张错误分析图**：

    01_fn_missed.jpg      漏检（GT 有框，模型没检出来）
    02_fp_false.jpg       误检（模型检出了，但那里没有 GT）
    03_overlap_crowd.jpg  密集/重叠场景（框挤在一起，难区分）
    04_tiny_hard.jpg      A1 极小目标（<16px，附局部放大）

【为什么这四类，而不是随便挑几张错图】

这四类对应的是本项目**四种不同的失效原因**：
    FN   → 小目标太小 / 遮挡 / 与背景同色
    FP   → 影子、车顶、路灯被误认成人
    重叠 → NMS 把相邻的人合并成一个
    极小 → 分辨率不足，物理上处于可检极限

答辩时按这个顺序讲，等于自动回答了"你的模型哪里不行、为什么不行"。

【怎么配对 GT 和预测】

用 IoU 匹配：
    - 每个 GT 找与之 IoU 最大的预测框
    - IoU >= 0.5 视为命中（TP）
    - GT 没找到匹配 → FN（漏检）
    - 预测没匹配到任何 GT → FP（误检）

这是目标检测标准的配对逻辑，与 mAP 计算一致。

【颜色约定】
    绿框 = GT（真值）
    红框 = 预测（模型）
    黄框 = 匹配成功的（TP）

【用法】
  python tools/make_error_examples.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2 --imgsz 1280 --conf 0.2 --device 0
  python tools/make_error_examples.py --weights outputs/runs/B1_640/weights/best.pt --tag B1 --imgsz 640 --conf 0.15 --device 0

  conf 建议用 counting 脚本给出的 best_by_MAE 那个值。

【输出】
  outputs/reports/error_examples/{tag}_01_fn_missed.jpg
  outputs/reports/error_examples/{tag}_02_fp_false.jpg
  outputs/reports/error_examples/{tag}_03_overlap_crowd.jpg
  outputs/reports/error_examples/{tag}_04_tiny_hard.jpg
  outputs/reports/error_examples/{tag}_summary.json
================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_CFG = Path("outputs/.ultralytics").resolve()
_CFG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CFG))


def iou(a, b) -> float:
    """两个 (x1,y1,x2,y2) 框的 IoU。"""
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def load_gt(label_path: Path, w: int, h: int):
    """读 YOLO 标签，返回 [(x1,y1,x2,y2), ...] 像素坐标。"""
    out = []
    if not label_path.exists():
        return out
    for line in label_path.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split()
        if len(p) != 5:
            continue
        try:
            cx, cy, bw, bh = (float(x) for x in p[1:])
        except ValueError:
            continue
        x1 = (cx - bw / 2) * w
        y1 = (cy - bh / 2) * h
        x2 = (cx + bw / 2) * w
        y2 = (cy + bh / 2) * h
        out.append((x1, y1, x2, y2))
    return out


def match(gt, pred, thr=0.5):
    """
    贪心匹配。返回 (tp_pairs, fn_list, fp_list)。

    对每个 GT 找 IoU 最大的**尚未被占用**的预测。
    简化版匹配：足够用于错误分析（不是严格的匈牙利算法）。
    """
    used = [False] * len(pred)
    tp, fn = [], []
    for g in gt:
        best_i, best_iou = -1, 0.0
        for j, p in enumerate(pred):
            if used[j]:
                continue
            v = iou(g, p)
            if v > best_iou:
                best_i, best_iou = j, v
        if best_i >= 0 and best_iou >= thr:
            used[best_i] = True
            tp.append((g, pred[best_i]))
        else:
            fn.append(g)
    fp = [p for j, p in enumerate(pred) if not used[j]]
    return tp, fn, fp


def draw(img, gt, pred, tp, fn, fp, title: str, footer: str):
    """把四类框画到图上并加标题条。"""
    import cv2

    canvas = img.copy()
    # 先画 GT（绿）
    for (x1, y1, x2, y2) in gt:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 0), 1)
    # 再画预测（红）
    for (x1, y1, x2, y2) in pred:
        cv2.rectangle(canvas, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), 1)
    # 匹配成功的用黄色加粗，突出"对的部分"
    for (g, p) in tp:
        cv2.rectangle(canvas, (int(p[0]), int(p[1])), (int(p[2]), int(p[3])), (0, 220, 220), 2)

    h, w = canvas.shape[:2]
    bar = 40
    out = cv2.copyMakeBorder(canvas, bar, bar, 0, 0, cv2.BORDER_CONSTANT, value=(30, 30, 30))
    cv2.putText(out, title, (10, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.62,
                (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(out, footer, (10, h + bar + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (200, 230, 200), 1, cv2.LINE_AA)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="生成 D-08 四类错误分析图")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--val-root", default="datasets/VisDrone/processed/val")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.2,
                    help="建议用 evaluate_counting.py 报的 best_by_MAE 阈值")
    ap.add_argument("--device", default="0")
    ap.add_argument("--out", default="outputs/reports/error_examples")
    args = ap.parse_args()

    import cv2
    import numpy as np
    from ultralytics import YOLO

    val_root = Path(args.val_root)
    img_dir = val_root / "images"
    lbl_dir = val_root / "labels"
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(args.weights)
    stems = sorted(p.stem for p in img_dir.glob("*.jpg"))
    print(f"扫描 {len(stems)} 张图，conf={args.conf} …")

    # 逐图统计，收集候选
    records = []
    for i, s in enumerate(stems, 1):
        img = cv2.imread(str(img_dir / f"{s}.jpg"))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = load_gt(lbl_dir / f"{s}.txt", w, h)
        r = model.predict(str(img_dir / f"{s}.jpg"), imgsz=args.imgsz,
                          conf=args.conf, device=args.device, verbose=False)[0]
        pred = []
        if r.boxes is not None:
            for xyxy in r.boxes.xyxy.cpu().numpy():
                pred.append(tuple(float(v) for v in xyxy))

        tp, fn, fp = match(gt, pred)
        # 极小目标数（GT 高度 < 16px）
        tiny = sum(1 for (x1, y1, x2, y2) in gt if (y2 - y1) < 16)
        # 拥挤度：GT 平均框面积 / 图面积
        gt_area = sum((x2 - x1) * (y2 - y1) for (x1, y1, x2, y2) in gt)
        crowd = gt_area / max(w * h, 1)

        records.append({
            "stem": s, "w": w, "h": h,
            "gt": len(gt), "pred": len(pred),
            "tp": len(tp), "fn": len(fn), "fp": len(fp),
            "tiny": tiny, "crowd": crowd,
            "boxes": (gt, pred, tp, fn, fp),
        })
        if i % 100 == 0:
            print(f"  {i}/{len(stems)}")

    def save(rec, fname, kind):
        gt, pred, tp, fn, fp = rec["boxes"]
        img = cv2.imread(str(img_dir / f"{rec['stem']}.jpg"))
        title = (f"{kind}  |  {rec['stem'][:24]}  {rec['w']}x{rec['h']}")
        footer = (f"GT={rec['gt']}  Pred={rec['pred']}  TP={rec['tp']}  "
                  f"FN={rec['fn']}  FP={rec['fp']}")
        out = draw(img, gt, pred, tp, fn, fp, title, footer)
        path = out_dir / fname
        cv2.imwrite(str(path), out)
        print(f"  -> {path.name}  ({rec['stem']})")
        return path.name

    produced = {}

    # ---- 01 漏检最多 ----
    if records:
        r = max(records, key=lambda x: x["fn"])
        produced["fn_missed"] = save(r, f"{args.tag}_01_fn_missed.jpg", "FALSE NEGATIVE (missed)")

    # ---- 02 误检最多 ----
    if records:
        r = max(records, key=lambda x: x["fp"])
        produced["fp_false"] = save(r, f"{args.tag}_02_fp_false.jpg", "FALSE POSITIVE (spurious)")

    # ---- 03 最拥挤 ----
    if records:
        r = max(records, key=lambda x: (x["crowd"], x["gt"]))
        produced["overlap_crowd"] = save(r, f"{args.tag}_03_overlap_crowd.jpg", "CROWDED / OVERLAPPING")

    # ---- 04 极小目标最多 ----
    if records:
        r = max(records, key=lambda x: x["tiny"])
        produced["tiny_hard"] = save(r, f"{args.tag}_04_tiny_hard.jpg", "TINY OBJECTS (<16px)")

    # 汇总
    tot_gt = sum(r["gt"] for r in records)
    tot_pred = sum(r["pred"] for r in records)
    tot_tp = sum(r["tp"] for r in records)
    tot_fn = sum(r["fn"] for r in records)
    tot_fp = sum(r["fp"] for r in records)

    summary = {
        "tag": args.tag,
        "weights": args.weights,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "n_images": len(records),
        "totals": {
            "gt": tot_gt, "pred": tot_pred,
            "tp": tot_tp, "fn": tot_fn, "fp": tot_fp,
            "recall": round(tot_tp / tot_gt, 4) if tot_gt else 0,
            "precision": round(tot_tp / tot_pred, 4) if tot_pred else 0,
        },
        "files": produced,
        "picked": {
            k: {"stem": r["stem"], "gt": r["gt"], "pred": r["pred"],
                "tp": r["tp"], "fn": r["fn"], "fp": r["fp"], "tiny": r["tiny"]}
            for k, r in zip(("fn_missed", "fp_false", "overlap_crowd", "tiny_hard"),
                            (max(records, key=lambda x: x["fn"]),
                             max(records, key=lambda x: x["fp"]),
                             max(records, key=lambda x: (x["crowd"], x["gt"])),
                             max(records, key=lambda x: x["tiny"])))
        },
        "color_legend": {"green": "GT", "red": "prediction", "yellow": "matched (TP)"},
        "note": "IoU>=0.5 greedy matching; same convention as mAP",
    }
    (out_dir / f"{args.tag}_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("-" * 70)
    print(f"conf={args.conf}  总计 GT={tot_gt}  Pred={tot_pred}  "
          f"TP={tot_tp}  FN={tot_fn}  FP={tot_fp}")
    print(f"  Recall={summary['totals']['recall']}  Precision={summary['totals']['precision']}")
    print(f"输出目录: {out_dir}")


if __name__ == "__main__":
    main()
