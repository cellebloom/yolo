# 跟踪评测（VisDrone-VID val，uav0000137_00458_v）

> 由 `tools/evaluate_tracking.py` 生成。
> 用 **GT 框**（类别 1 pedestrian, score=1）做输入，隔离检测器噪声，
> 只评估「跟踪关联」本身。

## 1. 指标

**ID switch rate** = 同一 GT target_id 在两帧间被分配到不同 track_id 的比例

| 配置 | ID switches | 匹配数 | 切换率 |
|---|---|---|---|
| **with 单应补偿** | 8 | 1350 | **0.59%** |
| without 补偿（纯 IoU） | 10 | 1350 | 0.74% |

- 前 80 帧，序列 `uav0000137_00458_v`（VisDrone-VID val，逐帧连续）。
- 该序列相机位移很小（约 1–2 px/帧），因此补偿带来的差异很小
  （0.59% vs 0.74%）。

## 2. 必须声明

1. **该序列相机运动量很小**，无法代表强运动场景；运动补偿的收益需要
   更强运动的数据才能明显。
2. 本评测用 **GT 框**，不是检测器输出的框；检测器噪声会额外增加 ID 切换。
3. 没算 MOTA / HOTA（需要完整 MOT 工具链），只算 ID switch 与 FI。
