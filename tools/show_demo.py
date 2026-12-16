"""
tools/show_demo.py
================================================================
【这个脚本干什么】

**在屏幕上实时看**检测/跟踪结果 —— 解决"如何可视化看到项目在跑"。

直接用 OpenCV 窗口播放一个已经算好的结果视频，或者——更好——
跑模型推理并**边跑边显示**窗口。

两种模式：

  1) --play PATH        打开一个已有的 mp4 播放（不需要模型，最快）
  2) 不给 --play        实时跑模型 + 窗口显示（逐帧出结果，最直观）

【实时模式的显示内容】
  - 红色框 + 置信度（检测）
  - 青色 `#ID`（跟踪，如加了 --track）
  - 左上角 `count=N frame=t`（当前帧人数，非累计）
  - 左下角 模型配置
  - 按 q 退出，空格暂停

【为什么这解决了"怎么可视化看到"的问题】
之前的 demo_video.py 只写文件不显示（无人值守跑法）。这里用
cv2.imshow 让画面弹出来，一边跑一边看图。适合答辩/演示时让人看到
项目"真的在检测"。

【用法】
  # A. 直接看已生成的结果视频（最快）
  python tools/show_demo.py --play outputs/videos/B2_vid_demo_vid_seq_uav0000137_tracked.mp4

  # B. 实时推理显示（最直观）
  python tools/show_demo.py --weights outputs/runs/B2_h1_1280/weights/best.pt \
      --video outputs/videos/demo_vid_seq_uav0000137.mp4 --imgsz 1280 --track

  # C. 用一张图片看（单图检测）
  python tools/show_demo.py --weights outputs/runs/B2_h1_1280/weights/best.pt \
      --image datasets/VisDrone/processed/val/images/0000001_02999_d_0000005.jpg

键位：q/ESC 退出，空格 暂停/继续。
================================================================
"""

from __future__ import annotations

import argparse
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


def _resize_for_screen(img, max_w=1280):
    import cv2
    h, w = img.shape[:2]
    if w <= max_w:
        return img
    scale = max_w / w
    return cv2.resize(img, (max_w, int(h * scale)))


def play_video(path: str, speed: float = 1.0) -> None:
    """
    直接播放已有结果视频。

    【关键】等待时间必须按视频自身的 fps 计算：
        每帧等待 = 1000 / fps / speed  (ms)
    之前固定 waitKey(30) 会把 5 fps 的视频按 33 fps 播 -> 快 6 倍，
    35 帧 1 秒就放完了。

    键位：q/ESC 退出，空格 暂停/继续，←/→ 逐帧后退/前进（暂停时用）。
    """
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"[FATAL] 无法打开视频: {path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    wait_ms = max(1, int(round(1000.0 / src_fps / max(speed, 0.05))))

    win = "UAV Pedestrian Counting - q quit, space pause, <-/-> step"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    print(f"playing {path}")
    print(f"  fps={src_fps:.1f}  frames={n_frames}  speed={speed}x  "
          f"wait={wait_ms}ms/frame  (~{n_frames/src_fps/speed:.1f}s)")

    paused = False
    key = -1
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow(win, _resize_for_screen(frame))
            # 用 waitKey 控制节奏，同时读取按键
            key = cv2.waitKey(wait_ms) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == 32:
                paused = True
            continue

        # ---- paused: 只处理按键 ----
        key = cv2.waitKey(30) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == 32:
            paused = False
        elif key in (ord("n"), ord("d")):
            # 暂停时单步前进
            ok, frame = cap.read()
            if not ok:
                break
            cv2.imshow(win, _resize_for_screen(frame))
        elif key == ord("p"):
            # 暂停时单步后退
            pos = cap.get(cv2.CAP_PROP_POS_FRAMES)
            if pos > 1:
                cap.set(cv2.CAP_PROP_POS_FRAMES, pos - 2)
                ok, frame = cap.read()
                if ok:
                    cv2.imshow(win, _resize_for_screen(frame))

    cap.release()
    cv2.destroyAllWindows()
    print("playback finished")


def run_live(args) -> None:
    """实时推理 + 窗口显示（单图 或 视频）。"""
    import cv2
    import numpy as np
    from ultralytics import YOLO

    model = YOLO(args.weights)
    tracker = None
    if args.track:
        from tracker import CameraCompensatedTracker
        tracker = CameraCompensatedTracker()

    win = "UAV Pedestrian Counting (live) - press q to quit"

    def draw(frame, r):
        out = frame.copy()
        boxes = r.boxes
        ids = None
        if tracker is not None:
            bxy = []
            if boxes is not None:
                bxy = [tuple(float(v) for v in b) for b in boxes.xyxy.cpu().numpy()]
            ids, info = tracker.update(frame, bxy)
        if boxes is not None:
            for i, (xyxy, conf) in enumerate(zip(boxes.xyxy.cpu().numpy(),
                                                 boxes.conf.cpu().numpy())):
                x1, y1, x2, y2 = [int(v) for v in xyxy]
                cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
                cv2.putText(out, f"{conf:.2f}", (x1, max(y1 - 4, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
                if ids is not None:
                    cv2.putText(out, f"#{ids[i]}", (x1, y2 + 14),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        n = 0 if boxes is None else len(boxes)
        cv2.rectangle(out, (0, 0), (360, 30), (0, 0, 0), -1)
        cv2.putText(out, f"count={n}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 1)
        return out, n

    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"[FATAL] 无法读取图片: {args.image}")
        r = model.predict(img, imgsz=args.imgsz, conf=args.conf,
                          device=args.device, verbose=False)[0]
        drawn, n = draw(img, r)
        print(f"image: {args.image}  detections={n}")
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
        cv2.imshow(win, _resize_for_screen(drawn))
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        raise SystemExit(f"[FATAL] 无法打开视频: {args.video}")
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)
    paused = False
    n = 0
    while True:
        if not paused:
            ok, frame = cap.read()
            if not ok:
                break
            t0 = time.perf_counter()
            r = model.predict(frame, imgsz=args.imgsz, conf=args.conf, device=args.device,
                              verbose=False)[0]
            drawn, count = draw(frame, r)
            fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
            cv2.putText(drawn, f"fps={fps:.1f}", (8, 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1)
            cv2.imshow(win, _resize_for_screen(drawn))
        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == 32:
            paused = not paused
    cap.release()
    cv2.destroyAllWindows()


def main() -> None:
    ap = argparse.ArgumentParser(description="可视化播放 / 实时推理显示")
    ap.add_argument("--play", default=None, help="直接播放已有结果视频")
    ap.add_argument("--speed", type=float, default=1.0,
                    help="播放速度倍率，默认 1.0（按视频自身 fps）；0.5=慢放，2=快放")
    ap.add_argument("--weights", default="outputs/runs/B2_h1_1280/weights/best.pt")
    ap.add_argument("--video", default="outputs/videos/demo_vid_seq_uav0000137.mp4")
    ap.add_argument("--image", default=None, help="单图模式")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--device", default="0")
    ap.add_argument("--track", action="store_true")
    args = ap.parse_args()

    if args.play:
        play_video(args.play, speed=args.speed)
    else:
        run_live(args)


if __name__ == "__main__":
    main()
