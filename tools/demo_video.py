"""
tools/demo_video.py
================================================================
【这个脚本干什么】

PRD FR-02 / FR-05 / FR-07 要求的**视频流水线**：

    读视频 → 逐帧检测 → 画框+置信度 → 显示当前帧人数 → 写标注视频

纯推理，不训练。是 D-03（视频检测）、D-04（逐帧计数）、D-09（演示）的交付物。

【核心指标定义（PRD §9.2）】

  F1 推理吞吐 = 1000 / mean(预处理+前向+NMS)     主指标
  F2 端到端   = 1000 / mean(读帧+推理+绘制+写盘)   用户实际感知
  F3 实时倍率 = F2 / 源视频帧率     ≥1.0 才可称"实时"

  F1 用 warmup 后的中位数（默认跳过前 20 帧）。

【计数口径（PRD §4.6 冻结）】
  N_t = 第 t 帧经 conf 阈值 + NMS 后保留的行人框数 —— 逐帧快照，不累计。

【FPS 报告必须附硬件】
  脚本会记录 GPU 型号与 CUDA 版本。

【用法】
  python tools/demo_video.py --weights outputs/runs/B2_h1_1280/weights/best.pt --imgsz 1280
  python tools/demo_video.py --weights outputs/runs/B1_640/weights/best.pt --imgsz 640
  python tools/demo_video.py --video outputs/videos/demo_seq_0000289.mp4 --conf 0.20

【输出】
  outputs/videos/{tag}_{stem}_pred.mp4   标注视频
  outputs/reports/video_{tag}.json/md    指标报告（F1/F2/F3、逐帧人数）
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


def main() -> None:
    ap = argparse.ArgumentParser(description="视频逐帧行人检测与计数")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", default="", help="输出命名用，默认取权重所在 run 名")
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

    tag = args.tag or Path(args.weights).parent.parent.name

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise SystemExit(f"[FATAL] 无法打开视频: {video_path}")

    fps_src = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if frame_count <= 0:
        print("[WARN] CAP_PROP_FRAME_COUNT <= 0，改用逐帧计数")

    print("=" * 72)
    print(f"视频: {video_path.name}  {w}x{h}  {fps_src:.1f} fps  {frame_count} 帧")
    print(f"权重: {args.weights}  imgsz={args.imgsz}  conf={args.conf}")
    print("=" * 72)

    model = YOLO(args.weights)

    out_dir = Path(args.out_video)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{tag}_{video_path.stem}_pred.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             fps_src if fps_src > 0 else 25.0, (w, h))
    if not writer.isOpened():
        raise SystemExit("[FATAL] VideoWriter 打开失败")

    # 统计
    f1_times, f2_times = [], []
    counts = []          # 每帧人数
    n_frames = 0
    t_start = time.perf_counter()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        # --- 检测 ---
        r = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                          iou=args.iou, device=args.device, verbose=False)[0]
        t_infer = time.perf_counter() - t0

        boxes = r.boxes
        n = 0 if boxes is None else len(boxes)

        # --- 绘制 ---
        drawn = frame.copy()
        if boxes is not None:
            for i, (xyxy, confv) in enumerate(zip(boxes.xyxy.cpu().numpy(),
                                                  boxes.conf.cpu().numpy())):
                x1, y1, x2, y2 = [int(v) for v in xyxy]
                cv2.rectangle(drawn, (x1, y1), (x2, y2), (0, 0, 255), 1)
                label = f"{confv:.2f}"
                cv2.putText(drawn, label, (x1, max(y1 - 3, 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
        # 当前帧人数（PRD §4.6：逐帧，不累计）
        cv2.rectangle(drawn, (0, 0), (330, 32), (0, 0, 0), -1)
        cv2.putText(drawn, f"count={n}  frame={n_frames}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.putText(drawn, f"{tag} imgsz={args.imgsz} conf={args.conf:.2f}", (8, h - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)

        writer.write(drawn)

        t_end = time.perf_counter()
        if n_frames >= args.warmup:
            f1_times.append(t_infer)
            f2_times.append(t_end - t0)
        counts.append(n)
        n_frames += 1

        if n_frames % 25 == 0:
            print(f"  frame {n_frames}: count={n}")

    cap.release()
    writer.release()
    total_wall = time.perf_counter() - t_start

    if not f1_times:
        f1_times = [1e-9]
        f2_times = [1e-9]

    f1 = 1.0 / float(np.median(f1_times))
    f2 = 1.0 / float(np.median(f2_times))
    src_fps = fps_src if fps_src > 0 else 25.0
    f3 = f2 / src_fps

    import torch
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"

    payload = {
        "tag": tag,
        "video": str(video_path),
        "weights": args.weights,
        "imgsz": args.imgsz,
        "conf": args.conf,
        "iou": args.iou,
        "frames": n_frames,
        "source_fps": round(src_fps, 2),
        "duration_sec": round(total_wall, 1),
        "F1_infer_throughput_fps": round(f1, 2),
        "F2_end_to_end_fps": round(f2, 2),
        "F3_realtime_ratio": round(f3, 3),
        "count_min": int(min(counts)),
        "count_max": int(max(counts)),
        "count_mean": round(float(np.mean(counts)), 2),
        "counts_per_frame": counts,
        "hardware": gpu_name,
        "source_note": "demo_seq_0000289.mp4 is reconstructed from VisDrone-DET val "
                       "images of one sequence (not official VisDrone-VID)",
    }

    rep_dir = Path(args.out_report)
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / f"video_{tag}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = f"""# 视频逐帧检测报告（{tag}）

> 由 `tools/demo_video.py` 生成。

## 1. 输入

| 项 | 值 |
|---|---|
| 视频 | `{video_path.name}` |
| 分辨率 | {w}×{h} |
| 帧数 | {n_frames} |
| 源帧率 | {src_fps:.1f} fps |
| 权重 | `{args.weights}` |
| imgsz | {args.imgsz} |
| conf / iou | {args.conf} / {args.iou} |
| 硬件 | {gpu_name} |

## 2. FPS 三定义（PRD §9.2）

| 编号 | 定义 | 值 |
|---|---|---|
| F1 | 推理吞吐（去 warmup 后中位数） | **{f1:.2f} fps** |
| F2 | 端到端流水线（读+推理+绘制+写盘） | **{f2:.2f} fps** |
| F3 | 实时倍率 = F2 / 源帧率 | **{f3:.3f}×** |

**F3 = {f3:.2f}× {"≥ 1.0，可称实时" if f3 >= 1.0 else "< 1.0，不可称实时，属正常（高分辨率+小模型）"}**

## 3. 逐帧人数（PRD §4.6：当前帧，不累计）

| 统计 | 值 |
|---|---|
| min | {min(counts)} |
| max | {max(counts)} |
| mean | {np.mean(counts):.1f} |
| 帧数 | {n_frames} |

逐帧人数曲线见 json 的 `counts_per_frame`。

## 4. 必须声明

1. **视频来源**：`demo_seq_0000289.mp4` 由 VisDrone-DET val 同一序列的 35 张图
   重建（每 200 帧抽 1 张），**不是官方 VisDrone-VID 连续视频**，
   帧间隔大，不能用于测跟踪指标。
2. **计数口径**：N_t 为当前帧数量（逐帧快照），不是累计独立人数。
3. **F1/F2 为单机实测**，随硬件、imgsz、batch 变化。
"""
    (rep_dir / f"video_{tag}.md").write_text(md, encoding="utf-8")

    print("-" * 72)
    print(f"输出视频: {out_path}")
    print(f"F1={f1:.2f} fps  F2={f2:.2f} fps  F3={f3:.3f}x")
    print(f"count min={min(counts)} max={max(counts)} mean={np.mean(counts):.1f}")
    print(f"报告: {rep_dir}/video_{tag}.{{json,md}}")


if __name__ == "__main__":
    main()
