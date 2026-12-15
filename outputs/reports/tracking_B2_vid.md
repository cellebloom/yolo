# 跟踪报告（B2_vid）

> 由 `tools/demo_video_tracking.py` 生成。跟踪 = 相机运动补偿 + IoU 关联。

## 1. 配置

| 项 | 值 |
|---|---|
| 视频 | `demo_vid_seq_uav0000137.mp4` |
| 帧数 | 120 |
| imgsz / conf | 1280 / 0.25 |
| 权重 | `outputs/runs/B2_h1_1280/weights/best.pt` |
| 硬件 | NVIDIA GeForce RTX 5050 Laptop GPU |

## 2. Flicker Index

- **FI_raw = 0.1057** （逐帧人数 N_t）
- **FI_smoothed = 0.0337** （5 帧中位数平滑 N̂_t）

> PRD §4.7.4 判据：FI 相对下降 ≥ 30% 为达标。
>
> ⚠️ **但本视频为重建序列（帧间隔约 200 帧），人物几乎不连续，
> FI 在这里不能当作"跟踪稳定性"的有效证据。** 仅作脚本自检用。

## 3. ID 与单应状态

| 项 | 值 |
|---|---|
| 新分配 ID 总数 | 548 |
| 单应状态分布 | {'first_frame': 1, 'ok': 119} |

## 4. 必须声明

1. **本视频为真实连续视频**：`demo_vid_seq_uav0000137.mp4` 由 VisDrone-VID val 序列 uav0000137_00458_v 的 120 帧连续图重建，
   帧间隔为真实连续帧。
2. **N_t 未受跟踪影响**：跟踪只是给框贴 ID。
3. **不能算 MOTA/HOTA**：未接入完整 MOT 工具链，只算了 ID switch 与 FI。
