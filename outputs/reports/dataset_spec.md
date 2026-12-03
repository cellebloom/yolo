# 数据集规格书（dataset_spec.md）

> **PRD v1.1 §6.2.0 门禁产物。**
> 本文档记录"官方怎么规定的"与"我们实测到的一致"。两者都齐，才允许写转换器。
> 编制日期：2026-12-01

---

## 1. 数据来源

| 项 | 内容 |
|---|---|
| 数据集 | VisDrone2019-DET（Task 1：图像目标检测） |
| 官方主页 | https://github.com/VisDrone/VisDrone-Dataset |
| 官方标注规范 | https://github.com/VisDrone/VisDrone2018-DET-toolkit （README 的 "DET Submission Format" 段） |
| 本项目实际取数 | Hugging Face 镜像 `jeyanthangj2004/Visdrone-raw`（与原版目录结构一致） |

---

## 2. 官方标注格式（V1 验证：逐字段抄录）

来源：`VisDrone2018-DET-toolkit/README.md`，原文如下。

> ```
> <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>
> ```

| 字段 | 官方原文要点 | 本项目的处理 |
|---|---|---|
| `bbox_left` | "The x coordinate of the top-left corner" | 左上角 x，**像素** |
| `bbox_top` | "The y coordinate of the top-left corner" | 左上角 y，**像素** |
| `bbox_width` | "The width **in pixels**" | 宽，**像素**（不是右下角 x！） |
| `bbox_height` | "The height **in pixels**" | 高，**像素**（不是右下角 y！） |
| `score` | "The score in GROUNDTRUTH file is set to 1 or 0. **1 indicates the bounding box is considered in evaluation, while 0 indicates the bounding box will be ignored.**" | **`score==0` 必须丢弃** |
| `object_category` | "ignored regions(0), pedestrian(1), people(2), bicycle(3), car(4), van(5), truck(6), tricycle(7), awning-tricycle(8), bus(9), motor(10), others(11)" | **只保留 `1`** |
| `truncation` | 0=无截断, 1=截断 1%~50% | 本项目**不使用**（保留原值即可） |
| `occlusion` | 0=无, 1=部分(1%~50%), 2=严重(50%~100%) | 本项目**不使用**（但可在错误分析里用它筛"遮挡例"） |

**官方关于忽略区域的关键一句**：

> "The detections in the ignored regions or labeled as 'others' will be not considered in evaluation."

——即：落在 ignored region（`category==0`）内的预测框**不计入 FP**。这一条在评测阶段实现。

---

## 3. 实测验证（V2：抽样核对）

| 检查项 | 方法 | 结果 |
|---|---|---|
| 字段数 | 统计所有 val 文件的每行字段数 | **548/548 文件均为 8 字段**，无异常行 |
| 坐标单位 | 抽样 `871,572,54,92,1,4,0,0`：图像约 2000×1500，`left+w=925 ≤ 2000`，`top+h=664 ≤ 1500` | 通过：确为左上角 + 宽高，像素单位 |
| 类别枚举 | 统计 val 全部行 | 出现 `0,1,2,3,4,5,6,7,8,9,10,11` 全部 12 类，与官方枚举一致 |
| `score` 取值 | 统计 val 全部行 | 全部为 `1`（本项目实测 val 中无 `score=0` 的框） |

### val 各类别框数（实测）

| category | 名称 | 框数 |
|---|---|---|
| 0 | ignored regions | 1,378 |
| **1** | **pedestrian（本项目唯一保留）** | **8,844** |
| 2 | people | 5,125 |
| 3 | bicycle | 1,287 |
| 4 | car | 14,064 |
| 5 | van | 1,975 |
| 6 | truck | 750 |
| 7 | tricycle | 1,045 |
| 8 | awning-tricycle | 532 |
| 9 | bus | 251 |
| 10 | motor | 4,886 |
| 11 | others | 32 |

> **注意**：`category==0`（ignored regions）在 GT 文件里是**以框的形式出现**的。
> 转换 YOLO 标签时必须显式排除，否则会被当成"目标"训练——这是 §6.2.2 的要求。

### 4.1 图像分辨率（已实测，非推断）

**val（548 张全量）**，逐张 `cv2.imread` 读取真实尺寸：

| 分辨率 | 张数 | 占比 |
|---|---|---|
| 1360 × 765 | 408 | 74.5% |
| 960 × 540 | 121 | 22.1% |
| 1920 × 1080 | 19 | 3.5% |

**train（6,174 张全量）**：

| 分辨率 | 张数 | 占比 |
|---|---|---|
| 1400 × 1050 | 2,498 | 40.5% |
| 1400 × 788 | 1,299 | 21.0% |
| 2000 × 1500 | 772 | 12.5% |
| 1916 × 1078 | 537 | 8.7% |
| 1360 × 765 | 510 | 8.3% |
| 1920 × 1080 | 281 | 4.6% |
| 960 × 540 | 244 | 4.0% |
| 其他（1398×1048 / 1344×756 / 1389×1042 / 480×360） | 33 | 0.5% |

**结论**：

1. VisDrone-DET **不是**单一 2000×1500，而是**多分辨率混用**。
2. **val 与 train 分布差异很大**（val 以 1360×765 为主 74.5%，train 以 1400×1050 为主 40.5%）。
   这意味着 train 内部验证 mAP 与 held-out val mAP **不可直接比较**，报告中须分开陈述。
3. 该事实直接决定 H1（1280 输入）的收益，详见
   `outputs/reports/effective_scale/{val,train}_effective_scale.md`。

**校验**：所有标注外接值均 ≤ 实测图像尺寸（0 例违例），说明标注坐标与图像尺度一致。

---

## 4. 由实测确认的事实（关闭 PRD 假设 A-02、部分 A-09）

| 原假设 | 结论 |
|---|---|
| A-02：DET 为 8 字段，VID 为 10 字段 | ✅ **确认**。val 全部 8 字段。VID 的 10 字段格式本文档未实测（本项目不使用 VID 标注），不作为已验证事实 |
| A-02：类别枚举 0–11 | ✅ **确认**，与官方 README 完全一致 |
| `score==0` 需丢弃 | ✅ 规范确认；**实测 val 中 pedestrian 无 score=0**（train 另测） |
| bbox 为 `x_min,y_min,w,h` | ✅ **确认**（抽样算术核对通过） |

---

## 5. 对转换器的强制要求（由此规格书派生）

```text
1. 只保留 category == 1
2. score == 0 一律丢弃（含 category 1 且 score 0 的情形）
3. category == 0（ignored regions）绝不可当标签
4. 坐标转换：xc=(left+w/2)/W, yc=(top+h/2)/H, w_norm=w/W, h_norm=h/H
5. 越界框裁剪到图像边界；裁剪后 w<1 或 h<1 则丢弃
6. 无行人的图保留空 label 文件（不可删图）
```

---

## 6. 未验证 / 未处理的项（诚实登记）

| 项 | 状态 |
|---|---|
| VisDrone-VID 的 10 字段格式 | **未实测**（本项目未下载 VID 标注），若后续做跟踪需另行验证 |
| test-dev 的 GT 是否与 val 同格式 | **未实测**（不参与指标，仅演示） |
| `truncation` / `occlusion` 字段的统计利用 | 本期未使用，错误分析时可召回 |
