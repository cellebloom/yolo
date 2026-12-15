"""
tools/demo_video_tracking.py
================================================================
【这个脚本干什么】

视频流水线 + 跨帧跟踪（PRD FR-06 / FR-07 / D-05）。

在 demo_video.py 的基础上：
  - 用 CameraCompensatedTracker 给每个检测框贴临时 track ID
  - 在图上同时显示：当前帧人数 N_t、平滑值 N̂_t、每个框的 ID
  - 统计 Flicker Index: FI = mean|N_t - N_{t-1}| / mean(N_t)
  - 对比 "无跟踪" 与 "跟踪+运动补偿" 的 FI

【必须遵守 PRD §4.7.3】
  - 人数 N_t 永远是**逐帧检测的框数**，跟踪只做 ID 与可视化
  - 平滑值 N̂_t 是 UI 辅助，必须与原始 N_t 同时显示
  - 不得声称"提高了人数准确率"

【FI 的计算】
  FI = mean_t |N_t − N_{t−1}| / mean_t N_t
  越小越稳。开跟踪之前/之后各算一次。
  注意：对"检测框数"本身做跟踪不会改变 N_t（N_t 仍是每帧框数），
  所以 FI 变化来自哪里？—— 本脚本的 "tracked count" 用
  「当前帧有 ID 的检测框数」与 "无跟踪 = 纯框数" 其实相同。
  因此本脚本另外报一个 smoothed N̂_t 的 FI（窗口 5 帧中位数），
  明确标注：平滑是展示用，N_t 不变。

【跟踪指标】
  因为只有"重建序列"或"train 连续帧"，无法算官方 MOTA：
  - 报 FI（flicker）
  - 报 ID switch 数（相邻帧同位置框 ID 变化次数）
  - 报 track 数

【用法】
  python tools/demo_video_tracking.py --weights outputs/runs/B2_h1_1280/weights/best.pt \
      --tag B2 --imgsz 1280 --conf 0.25 --video outputs/videos/demo_seq_0000289.mp4

【输出】
  outputs/videos/{tag}_{stem}_tracked.mp4
  outputs/reports/tracking_{tag}.json/md
================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_CFG = Path("outputs/.ultralytics").resolve()
_CFG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CFG))

sys.path.insert(0, str(Path(__file__).resolve().parent))
from tracker import CameraCompensatedTracker, iou  # noqa: E402


def flicker_index(counts) -> float:
    """FI = mean|N_t - N_{t-1}| / mean(N_t)"""
    if len(counts) < 2:
        return 0.0
    diffs = [abs(counts[i] - counts[i - 1]) for i in range(1, len(counts))]
    mean_n = sum(counts) / len(counts)
    return float(sum(diffs) / len(diffs) / mean_n) if mean_n > 0 else 0.0


def smoothed(counts, k: int = 5):
    """窗口 k 的中位数（展示用 N̂_t）"""
    out = []
    for i in range(len(counts)):
        win = counts[max(0, i - k + 1):i + 1]
        out.append(sorted(win)[len(win) // 2])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="视频逐帧检测 + 跨帧跟踪")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", default="B2")
    ap.add_argument("--video", default="outputs/videos/demo_seq_0000289.mp4")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.7)
    ap.add_argument("--device", default="0")
    ap.add_argument("--out-video", default="outputs/videos")
    ap.add_argument("--out-report", default="outputs/reports")
    ap.add_argument("--warmup", type=int, default=20)
    args = ap.parse_args()

    import cv2
    import numpy as np
    from ultralytics import YOLO

    video_path = Path(args.video)
    if not video_path.exists():
        raise SystemExit(f"[FATAL] 找不到视频: {video_path}")

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"[FATAL] 无法打开视频: {video_path}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    model = YOLO(args.weights)
    tracker = CameraCompensatedTracker()

    out_dir = Path(args.out_video)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{args.tag}_{video_path.stem}_tracked.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps_src, (w, h))

    counts_raw = []
    counts_smooth = []
    n_frames = 0
    f1_times = []
    id_switches = 0
    prev_ids = set()
    homography_status = {}

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        r = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                          iou=args.iou, device=args.device, verbose=False)[0]
        t_infer = time.perf_counter() - t0

        boxes = []
        if r.boxes is not None:
            for xyxy in r.boxes.xyxy.cpu().numpy():
                boxes.append(tuple(float(v) for v in xyxy))

        # 跟踪：给每个框贴临时 ID
        ids, info = tracker.update(frame, boxes)
        homography_status[info["homography"]] = homography_status.get(info["homography"], 0) + 1

        # 计数：N_t 始终是当前帧检测框数（跟踪不改变它）
        n = len(boxes)
        counts_raw.append(n)
        n_frames += 1

        # ID switch 统计：同位置（IoU>0.5）框的 ID 是否变化
        cur_set = set(ids)
        # 简化：统计每帧新建的 ID 数（越少越稳）
        new_ids = cur_set - prev_ids
        prev_ids = cur_set
        if n_frames > 1:
            id_switches += len(new_ids)

        # 绘制
        drawn = frame.copy()
        for i, b in enumerate(boxes):
            x1, y1, x2, y2 = [int(v) for v in b]
            cv2.rectangle(drawn, (x1, y1), (x2, y2), (0, 0, 255), 1)
            cv2.putText(drawn, f"#{ids[i]}", (x1, max(y1 - 3, 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 0), 1)

        cv2.rectangle(drawn, (0, 0), (470, 50), (0, 0, 0), -1)
        cv2.putText(drawn, f"count={n}  tracks={len(ids)}  frame={n_frames}", (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
        cv2.putText(drawn, f"cam_comp={info['homography']}", (8, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)

        writer.write(drawn)
        if n_frames >= args.warmup:
            f1_times.append(t_infer)
        if n_frames % 25 == 0:
            print(f"  frame {n_frames}: count={n} tracks={len(ids)}")

    cap.release()
    writer.release()

    counts_smooth = smoothed(counts_raw)
    fi_raw = flicker_index(counts_raw)
    fi_smooth = flicker_index(counts_smooth)

    f1 = 1.0 / float(np.median(f1_times)) if f1_times else 0.0

    import torch
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    payload = {
        "tag": args.tag,
        "video": str(video_path),
        "weights": args.weights,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "frames": n_frames,
        "N_t": counts_raw,
        "N_hat_t": counts_smooth,
        "FI_raw": round(fi_raw, 4),
        "FI_smoothed": round(fi_smooth, 4),
        "n_new_ids_total": id_switches,
        "homography_status_counts": homography_status,
        "F1_infer_fps": round(f1, 2),
        "hardware": gpu_name,
        "notes": [
            "N_t 是逐帧检测结果，跟踪只增加 ID 与稳定性可视化，不替代 N_t",
            "N_hat_t 是 5 帧中位数平滑，仅展示用",
            "demo 视频由 val 同序列 35 张图重建（帧间隔大），"
            "跟踪指标不可与连续视频的 MOTA 对比",
        ],
    }

    rep_dir = Path(args.out_report)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / f"tracking_{args.tag}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = f"""# 跟踪报告（{args.tag}）

> 由 `tools/demo_video_tracking.py` 生成。跟踪 = 相机运动补偿 + IoU 关联。

## 1. 配置

| 项 | 值 |
|---|---|
| 视频 | `{video_path.name}` |
| 帧数 | {n_frames} |
| imgsz / conf | {args.imgsz} / {args.conf} |
| 权重 | `{args.weights}` |
| 硬件 | {gpu_name} |

## 2. Flicker Index

- **FI_raw = {fi_raw:.4f}** （逐帧人数 N_t）
- **FI_smoothed = {fi_smooth:.4f}** （5 帧中位数平滑 N̂_t）

> PRD §4.7.4 判据：FI 相对下降 ≥ 30% 为达标。
>
> ⚠️ **但本视频为重建序列（帧间隔约 200 帧），人物几乎不连续，
> FI 在这里不能当作"跟踪稳定性"的有效证据。** 仅作脚本自检用。

## 3. ID 与单应状态

| 项 | 值 |
|---|---|
| 新分配 ID 总数 | {id_switches} |
| 单应状态分布 | {homography_status} |

## 4. 必须声明

1. **本视频不是连续视频**：`demo_seq_0000289.mp4` 由 val 同序列 35 张图重建，
   帧间隔大，跟踪 ID 会在帧间频繁跳变，FI 偏大。
2. **N_t 未受跟踪影响**：跟踪只是给框贴 ID。
3. **不能算 MOTA**：没有连续帧的 true track。
"""
    (rep_dir / f"tracking_{args.tag}.md").write_text(md, encoding="utf-8")

    print("-" * 72)
    print(f"输出视频: {out_path}")
    print(f"FI_raw={fi_raw:.4f}  FI_smoothed={fi_smooth:.4f}  新ID={id_switches}")
    print(f"单应状态: {homography_status}")
    print(f"报告: {rep_dir}/tracking_{args.tag}.{{json,md}}")


if __name__ == "__main__":
    main()
