"""
tools/tracker.py
================================================================
【这个脚本干什么】

跨帧跟踪模块（PRD §4.7 / FR-06 / D-05）。

核心问题：无人机俯视视频里**相机自己在动**。两帧之间同一个人
可能位移 40–80 px，IoU 直接归零，跟踪就断。

所以必须先做**运动补偿**（homography），再做 IoU 关联：

    1. ORB 特征 + BFMatcher + RANSAC 估计帧间单应矩阵 H
    2. 把上一帧的轨迹框角点用 H 透视变换到当前帧坐标
    3. 在补偿后坐标上算 IoU 匹配（阈值 0.3）
    4. 命中 → 继承 ID；未命中 → 新轨迹；连续 k 帧没匹配 → 删除

【关键约束（PRD §4.7.3）】
  - 跟踪只给轨迹贴临时 ID，**不得**拿轨迹总数替代 N_t（逐帧人数）
  - 平滑值 N̂_t 可以展示，但必须同时显示原始 N_t
  - 不得声称"提高了人数准确率"——MAE 是独立指标

【PRD §4.7.2 的失败回退】
  - 匹配点 < 20 或内点率 < 50%  → H=None，退回不补偿，轨迹标 unstable
  - 单应尺度跳变 > 30%          → 该帧 H 作废

【为什么参数这样定】
  行人框很小（高 10–40px），所以这里用 IoU 0.3 而非 0.5；
  轨迹保留 5 帧（miss_tolerance），避免瞬时漏检导致 ID 频繁切换。

【用法（作为模块）】
    from tools.tracker import CameraCompensatedTracker
    tr = CameraCompensatedTracker()
    ids = tr.update(frame, boxes)   # boxes: [(x1,y1,x2,y2), ...]
    # ids: [track_id, ...]  与 boxes 一一对应

【可独立运行的自检】
  python tools/tracker.py --self-test
================================================================
"""

from __future__ import annotations

import sys

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np


# ----------------------------------------------------------------
# IoU 工具
# ----------------------------------------------------------------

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


# ----------------------------------------------------------------
# 相机运动补偿
# ----------------------------------------------------------------

def estimate_homography(prev_gray, cur_gray, min_matches: int = 20,
                        min_inlier_ratio: float = 0.5):
    """
    估计 prev → cur 的帧间单应矩阵。

    返回 (H, status)，其中 status ∈ {"ok", "too_few_matches", "low_inliers", "fail"}
    H 为 None 表示估计失败，应按 PRD §4.7.2 回退到不补偿。
    """
    import cv2

    if prev_gray is None or cur_gray is None:
        return None, "fail"
    if prev_gray.shape != cur_gray.shape:
        return None, "shape_mismatch"

    orb = cv2.ORB_create(2000)
    kp1, des1 = orb.detectAndCompute(prev_gray, None)
    kp2, des2 = orb.detectAndCompute(cur_gray, None)
    if des1 is None or des2 is None or len(kp1) < 8 or len(kp2) < 8:
        return None, "too_few_matches"

    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    matches = matcher.match(des1, des2)
    if len(matches) < min_matches:
        return None, "too_few_matches"

    src = np.float32([kp1[m.queryIdx].pt for m in matches]).reshape(-1, 1, 2)
    dst = np.float32([kp2[m.trainIdx].pt for m in matches]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src, dst, cv2.RANSAC, 3.0)
    if H is None:
        return None, "fail"

    inlier_ratio = float(mask.sum()) / len(matches) if len(matches) else 0.0
    if inlier_ratio < min_inlier_ratio:
        return None, "low_inliers"

    # 尺度跳变检查（PRD §4.7.2）：分解左上角 2x2 的近似缩放
    try:
        h00, h01, h10, h11 = H[0, 0], H[0, 1], H[1, 0], H[1, 1]
        scale = float(np.sqrt(abs(h00 * h11 - h01 * h10)))
        if scale < 0.7 or scale > 1.3:
            return None, "scale_jump"
    except Exception:
        pass

    return H, "ok"


def warp_boxes(boxes, H, w: int, h: int):
    """用单应矩阵 H 把上帧框的 4 个角点变到当前帧，返回变换后的轴向框。"""
    import cv2

    if H is None or not boxes:
        return list(boxes)
    out = []
    for b in boxes:
        x1, y1, x2, y2 = b
        corners = np.float32([[[x1, y1]], [[x2, y1]], [[x2, y2]], [[x1, y2]]])
        tr = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        out.append((
            float(tr[:, 0].min()), float(tr[:, 1].min()),
            float(tr[:, 0].max()), float(tr[:, 1].max()),
        ))
    return out


# ----------------------------------------------------------------
# 跟踪器
# ----------------------------------------------------------------

class CameraCompensatedTracker:
    """带相机运动补偿的 IoU 跟踪器。"""

    def __init__(self, iou_threshold: float = 0.3, max_miss: int = 5):
        self.iou_threshold = iou_threshold
        self.max_miss = max_miss
        self.next_id = 1
        # track_id -> {"box": (x1,y1,x2,y2), "miss": int, "unstable": bool}
        self.tracks: dict[int, dict] = {}
        self.prev_gray = None
        self.last_h_status = "none"

    def update(self, frame_bgr, boxes):
        """
        处理一帧。返回 (ids, info)

        ids 与 boxes 一一对应，是每个检测框的临时 track id。
        info: {"homography": status, "n_tracks": ...}
        """
        import cv2

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        h, w = gray.shape[:2]

        # 1) 估计帧间单应
        H, status = (None, "first_frame") if self.prev_gray is None else \
            estimate_homography(self.prev_gray, gray)
        self.last_h_status = status

        # 2) 把上一帧轨迹框变换到当前帧坐标
        pred_boxes = {}
        for tid, tr in self.tracks.items():
            b = tr["box"]
            if H is not None:
                warped = warp_boxes([b], H, w, h)[0]
                pred_boxes[tid] = warped
            else:
                pred_boxes[tid] = b          # 不补偿（回退）

        # 3) 贪心 IoU 匹配（每个检测找最佳未占用轨迹）
        used = set()
        ids = [None] * len(boxes)
        for i, b in enumerate(boxes):
            best_tid, best_iou = None, 0.0
            for tid, pb in pred_boxes.items():
                if tid in used:
                    continue
                v = iou(b, pb)
                if v > best_iou:
                    best_tid, best_iou = tid, v
            if best_tid is not None and best_iou >= self.iou_threshold:
                used.add(best_tid)
                ids[i] = best_tid
                self.tracks[best_tid] = {
                    "box": b, "miss": 0,
                    "unstable": self.tracks[best_tid].get("unstable", False) or (H is None),
                }

        # 4) 未匹配的检测 → 新轨迹
        for i, b in enumerate(boxes):
            if ids[i] is None:
                tid = self.next_id
                self.next_id += 1
                ids[i] = tid
                self.tracks[tid] = {"box": b, "miss": 0, "unstable": (H is None)}

        # 5) 未命中的轨迹 miss+1，超过阈值删除
        matched = set(ids)
        to_del = []
        for tid, tr in self.tracks.items():
            if tid not in matched:
                tr["miss"] += 1
                if tr["miss"] > self.max_miss:
                    to_del.append(tid)
        for tid in to_del:
            del self.tracks[tid]

        self.prev_gray = gray
        return ids, {"homography": status, "n_tracks": len(self.tracks)}


# ----------------------------------------------------------------
# 自检
# ----------------------------------------------------------------

def _self_test():
    """不依赖视频的单元测试：平移补偿下应能保持 ID 不变。"""
    import cv2

    # 造一张带纹理的图
    rng = np.random.default_rng(0)
    img = rng.integers(0, 255, (480, 640, 3), dtype=np.uint8)
    frame0 = img.copy()

    # 模拟相机平移 30px：用 warpAffine 生成 frame1
    M = np.float32([[1, 0, 30], [0, 1, 25]])
    frame1 = cv2.warpAffine(frame0, M, (640, 480))

    tr = CameraCompensatedTracker()
    boxes0 = [(200, 200, 230, 260)]
    ids0, _ = tr.update(frame0, boxes0)
    # 同一物体在新帧中应平移 (30,25)
    boxes1 = [(230, 225, 260, 285)]
    ids1, info = tr.update(frame1, boxes1)

    ok = ids0[0] == ids1[0]
    print("self-test 1 (translation compensation):")
    print(f"  frame0 id={ids0[0]}, frame1 id={ids1[0]}  -> {'PASS' if ok else 'FAIL'}")
    print(f"  homography status: {info['homography']}")

    # 无补偿时 IoU=0
    raw_iou = iou(boxes0[0], boxes1[0])
    print(f"  raw IoU without compensation = {raw_iou:.3f}")

    return ok


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        ok = _self_test()
        sys.exit(0 if ok else 1)
    else:
        print("Use --self-test, or import CameraCompensatedTracker")
