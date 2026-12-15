"""
tools/make_video_from_images.py
================================================================
【这个脚本干什么】

本项目没有 VisDrone-VID 空拍视频（没下载，体积大）。
所以用 val 集里**同一个视频序列**的多张连拍图，拼成一个"视频"。

    seq=0000289: 35 张同序列图，帧号 1, 201, 401, ...（每 200 帧抽一张）
    按帧号排序 → 用 OpenCV VideoWriter 写成 MP4

【为什么合法/合理】
- 这些图本来就来自同一个真实航拍视频（VisDrone-DET 从 VID 抽帧得来）
- 同一序列的图具有时间连续性：同一路口、同一机位、人物在动
- 用它做"逐帧处理"的演示，能真实体现检测框和计数随帧变化

【必须诚实标注】
这不是 VisDrone-VID 官方视频，是**从 val 静态图重建的近似序列**：
- 帧间隔大（每 200 帧抽 1 张），所以不是 30fps 的连续视频
- 无真实时间戳
- 不能用来测跟踪指标（FI 等），只能演示"逐帧检测+计数"
在报告里要写清楚。

【用法】
  python tools/make_video_from_images.py --seq 0000289 --fps 5

【输出】
  outputs/videos/demo_seq_{seq}.mp4
  outputs/videos/demo_seq_{seq}_frames.json   （每帧的源图名）
================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def main() -> None:
    ap = argparse.ArgumentParser(description="用同序列 val 图重建演示视频")
    ap.add_argument("--seq", default="0000289", help="序列号前缀（文件名第一段）")
    ap.add_argument("--fps", type=float, default=5.0)
    ap.add_argument("--img-dir", default="datasets/VisDrone/processed/val/images")
    ap.add_argument("--out", default="outputs/videos")
    ap.add_argument("--max-frames", type=int, default=0, help="0=全部可用帧")
    args = ap.parse_args()

    img_dir = Path(args.img_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    files = sorted(img_dir.glob(f"{args.seq}_*.jpg"))
    if not files:
        raise SystemExit(f"[FATAL] 序列 {args.seq} 没有图片")

    # 按文件名第二段（帧号）排序
    def frame_no(p: Path) -> int:
        try:
            return int(p.stem.split("_")[1])
        except (IndexError, ValueError):
            return 0

    files.sort(key=frame_no)
    if args.max_frames:
        files = files[:args.max_frames]

    frames = []
    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            print(f"  ! 无法读取 {p.name}")
            continue
        frames.append(img)

    if not frames:
        raise SystemExit("[FATAL] 没有可读的帧")

    h, w = frames[0].shape[:2]
    # 用 mp4v 编码器（OpenCV 自带，兼容好）
    out_path = out_dir / f"demo_seq_{args.seq}.mp4"
    writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                             args.fps, (w, h))
    if not writer.isOpened():
        raise SystemExit("[FATAL] VideoWriter 打开失败")

    for img in frames:
        if img.shape[:2] != (h, w):
            img = cv2.resize(img, (w, h))
        writer.write(img)
    writer.release()

    meta = {
        "seq": args.seq,
        "n_frames": len(frames),
        "fps": args.fps,
        "width": w,
        "height": h,
        "source": "VisDrone-DET val images of one sequence (reconstructed, not VID)",
        "frames": [p.name for p in files],
    }
    (out_dir / f"demo_seq_{args.seq}_frames.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 66)
    print(f"合成视频: {out_path}")
    print(f"  {len(frames)} 帧, {w}x{h}, {args.fps} fps, "
          f"{len(frames)/args.fps:.1f} 秒")
    print(f"  seq={args.seq}  帧号范围 {frame_no(files[0])}..{frame_no(files[-1])}")
    print("注意：从 val 同序列图重建的近似视频，不是官方 VisDrone-VID。")


if __name__ == "__main__":
    main()
