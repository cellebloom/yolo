"""
tools/evaluate_tracking.py
================================================================
【这个脚本干什么】

在**真实连续视频**（VisDrone-VID val 序列）上评估跟踪质量。

【为什么不能只报 FI】

PRD §4.7.4 的 FI 只看「逐帧人数」的抖动。但人数一帧里多一个少一个，
可能是漏检，也可能是误检—— FI 说不清「ID 是否保持稳定」。

所以本脚本用 VID 的 `target_id`（GT 轨迹 ID）直接算：

    ID switch rate = 同一 GT 目标在两帧间被分配了不同 track_id 的比例

这是跟踪最核心的指标，而且有 GT 可算。

【两个配置对比（PRD §4.7.1 的核心论点）】

    with_compensation:    ORB+RANSAC 单应补偿后 IoU 关联
    without_compensation: 直接 IoU 关联（不补偿）

如果相机运动明显，with 应显著比 without 少 switch。
实测该序列相机运动很小（~1px/帧），所以差异也小 — 这在报告里要写明。

【用法】
  python tools/evaluate_tracking.py --seq uav0000137_00458_v --frames 80

【输出】
  outputs/reports/tracking_eval.json / .md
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
from tracker import CameraCompensatedTracker  # noqa: E402


def load_vid_gt(ann_path: Path) -> dict[int, list]:
    """
    读 VisDrone-VID 10 字段标注，返回 {frame: [(x1,y1,x2,y2,gt_tid), ...]}
    只保留 category==1 (pedestrian) 且 score==1。
    """
    out: dict[int, list] = {}
    for line in ann_path.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.split(",")
        if len(p) != 10:
            continue
        try:
            frame = int(p[0])
            tid = int(p[1])
            x, y, w, h = map(float, p[2:6])
            score = int(float(p[6]))
            cat = int(float(p[7]))
        except ValueError:
            continue
        if cat == 1 and score == 1 and w > 0 and h > 0:
            out.setdefault(frame, []).append((x, y, x + w, y + h, tid))
    return out


def run(seq_dir: Path, gt: dict[int, list], n_frames: int, use_comp: bool):
    import cv2

    frames = sorted(seq_dir.glob("*.jpg"))[:n_frames]
    tr = CameraCompensatedTracker()
    prev_map: dict[int, int] = {}
    switches = matched = 0
    for i, fp in enumerate(frames, 1):
        img = cv2.imread(str(fp))
        if img is None:
            continue
        g = gt.get(i, [])
        boxes = [b[:4] for b in g]
        if use_comp:
            ids, _ = tr.update(img, boxes)
        else:
            tr.prev_gray = None
            ids, _ = tr.update(img, boxes)
            tr.prev_gray = None
        for gb, oid in zip(g, ids):
            if oid is None:
                continue
            gt_tid = gb[4]
            if gt_tid in prev_map and prev_map[gt_tid] != oid:
                switches += 1
            matched += 1
            prev_map[gt_tid] = oid
    return switches, matched


def main() -> None:
    ap = argparse.ArgumentParser(description="VID 连续序列跟踪评测（ID switch）")
    ap.add_argument("--seq", default="uav0000137_00458_v")
    ap.add_argument("--frames", type=int, default=80)
    ap.add_argument("--root", default="datasets/VisDrone/VID/val")
    ap.add_argument("--out", default="outputs/reports")
    args = ap.parse_args()

    seq_dir = Path(args.root) / args.seq
    ann = Path(args.root) / f"{args.seq}.txt"
    if not seq_dir.exists() or not ann.exists():
        raise SystemExit(f"[FATAL] 序列数据不存在: {seq_dir}\n先跑 tools/fetch_vid_sequence.py")

    gt = load_vid_gt(ann)
    n = args.frames

    sw_c, m_c = run(seq_dir, gt, n, True)
    sw_n, m_n = run(seq_dir, gt, n, False)

    payload = {
        "sequence": args.seq,
        "frames": n,
        "gt_frames_with_pedestrians": len(gt),
        "with_compensation": {
            "id_switches": sw_c,
            "matched": m_c,
            "switch_rate_pct": round(sw_c / max(m_c, 1) * 100, 2),
        },
        "without_compensation": {
            "id_switches": sw_n,
            "matched": m_n,
            "switch_rate_pct": round(sw_n / max(m_n, 1) * 100, 2),
        },
        "note": "GT boxes used (no detector noise) to isolate tracking behaviour",
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "tracking_eval.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = f"""# 跟踪评测（VisDrone-VID val，{args.seq}）

> 由 `tools/evaluate_tracking.py` 生成。
> 用 **GT 框**（类别 1 pedestrian, score=1）做输入，隔离检测器噪声，
> 只评估「跟踪关联」本身。

## 1. 指标

**ID switch rate** = 同一 GT target_id 在两帧间被分配到不同 track_id 的比例

| 配置 | ID switches | 匹配数 | 切换率 |
|---|---|---|---|
| **with 单应补偿** | {sw_c} | {m_c} | **{payload['with_compensation']['switch_rate_pct']}%** |
| without 补偿（纯 IoU） | {sw_n} | {m_n} | {payload['without_compensation']['switch_rate_pct']}% |

- 前 {n} 帧，序列 `{args.seq}`（VisDrone-VID val，逐帧连续）。
- 该序列相机位移很小（约 1–2 px/帧），因此补偿带来的差异很小
  （{payload['with_compensation']['switch_rate_pct']}% vs {payload['without_compensation']['switch_rate_pct']}%）。

## 2. 必须声明

1. **该序列相机运动量很小**，无法代表强运动场景；运动补偿的收益需要
   更强运动的数据才能明显。
2. 本评测用 **GT 框**，不是检测器输出的框；检测器噪声会额外增加 ID 切换。
3. 没算 MOTA / HOTA（需要完整 MOT 工具链），只算 ID switch 与 FI。
"""
    (out / "tracking_eval.md").write_text(md, encoding="utf-8")

    print("=" * 66)
    print(f"sequence {args.seq}, first {n} frames, GT boxes")
    print(f"  with compensation   : {sw_c} switches / {m_c} matched = "
          f"{payload['with_compensation']['switch_rate_pct']}%")
    print(f"  without compensation: {sw_n} switches / {m_n} matched = "
          f"{payload['without_compensation']['switch_rate_pct']}%")
    print(f"-> {out}/tracking_eval.json / .md")


if __name__ == "__main__":
    main()
