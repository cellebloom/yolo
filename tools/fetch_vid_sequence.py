"""
tools/fetch_vid_sequence.py
================================================================
【这个脚本干什么】

从 HuggingFace 镜像下载 VisDrone-VID **单个验证序列**（图片 + 标注），
用于真正的「连续视频」跟踪测试。

【为什么需要真实的连续视频】

PRD §4.7 的跟踪（相机运动补偿 + IoU 关联 + FI 指标）需要一个
**帧间隔小的连续视频**。VisDrone-DET 的图是间隔抽取的（每 200 帧抽 1 张），
相邻两张之间人物位移太大，跟踪 ID 会乱跳 —— 不能用来测 FI。

VisDrone-VID val 序列是逐帧连续的（233 帧 / 3 秒），正好用来做
完整的跟踪评测（FI、ID switch）。

【字段格式（VID 10 字段）】
  frame_index, target_id, bbox_left, bbox_top, bbox_width, bbox_height,
  score, object_category, truncation, occlusion
  category: 0=ignored, 1=pedestrian, 2=people, ...

【用法】
  python tools/fetch_vid_sequence.py --seq uav0000137_00458_v
  python tools/fetch_vid_sequence.py --seq uav0000137_00458_v --max-frames 120

【输出】
  datasets/VisDrone/VID/val/{seq}/{frame}.jpg
  datasets/VisDrone/VID/val/{seq}.txt          (原始 10 字段标注)
  datasets/VisDrone/VID/val/{seq}_meta.json
================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

REPO = "huseyincavus/visdrone2019-vid"
REPO_API = f"https://hf-mirror.com/api/datasets/{REPO}"
RESOLVE = f"https://hf-mirror.com/datasets/{REPO}/resolve/main"


def main() -> None:
    ap = argparse.ArgumentParser(description="下载一个 VisDrone-VID val 序列")
    ap.add_argument("--seq", default="uav0000137_00458_v")
    ap.add_argument("--max-frames", type=int, default=120,
                    help="最多下多少帧（默认 120，够做跟踪演示）")
    ap.add_argument("--out", default="datasets/VisDrone/VID/val")
    args = ap.parse_args()

    base = f"VisDrone2019-VID-val/VisDrone2019-VID-val"
    seq_dir = Path(args.out) / args.seq
    seq_dir.mkdir(parents=True, exist_ok=True)

    # ---- 标注 ----
    ann_rel = f"{base}/annotations/{args.seq}.txt"
    ann_path = Path(args.out) / f"{args.seq}.txt"
    if not ann_path.exists():
        print("下载标注:", ann_rel)
        try:
            d = urllib.request.urlopen(
                urllib.request.Request(f"{RESOLVE}/{ann_rel}",
                                       headers={"User-Agent": "Mozilla/5.0"}),
                timeout=120).read()
            ann_path.write_bytes(d)
        except Exception as e:
            raise SystemExit(f"[FATAL] 下载标注失败: {e}")
    print(f"标注: {ann_path}  ({ann_path.stat().st_size//1024} KB)")

    # ---- 帧 ----
    n = args.max_frames
    print(f"下载 {n} 帧（seq={args.seq}）…")
    ok = skip = fail = 0
    for i in range(1, n + 1):
        name = f"{i:07d}.jpg"
        dest = seq_dir / name
        if dest.exists() and dest.stat().st_size > 0:
            skip += 1
            continue
        url = f"{RESOLVE}/{base}/sequences/{args.seq}/{name}"
        try:
            data = urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}),
                timeout=120).read()
            dest.write_bytes(data)
            ok += 1
        except Exception as e:
            fail += 1
            if fail <= 3:
                print(f"  ! {name}: {type(e).__name__}")
        if i % 20 == 0:
            print(f"  {i}/{n} new={ok} skip={skip} fail={fail}")
            time.sleep(0.3)

    meta = {
        "seq": args.seq,
        "frames_requested": n,
        "images_dir": str(seq_dir),
        "annotation": str(ann_path),
        "field_format": "frame_index,target_id,bbox_left,bbox_top,bbox_width,bbox_height,"
                        "score,object_category,truncation,occlusion",
        "note": "VisDrone-VID val sequence; frame indices are consecutive.",
    }
    (Path(args.out) / f"{args.seq}_meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")

    print("-" * 60)
    print(f"完成：new={ok} skip={skip} fail={fail}")
    print(f"目录: {seq_dir}")


if __name__ == "__main__":
    main()
