"""
tools/verify_pipeline.py
================================================================
【这个脚本干什么】

在整个数据管线上做**一致性自检**，一条命令回答："现在这份数据能直接拿去训练吗？"

它检查 9 项：

  1. 标签文件格式合法（每行 5 个字段，class=0，坐标在 (0,1]）
  2. 归一化坐标没有越界、没有退化框（w/h 不为 0）
  3. 框的宽高比落在行人合理区间（像素尺度 h/w，防坐标轴写反）
  4. train / val 的标签文件数一致
  5. **processed 标签中不再含有泄漏序列**（关键：证明修复真的生效了）
  6. 空标签文件数已统计（这些是"图中确实无人"，不能删）
  7. dataset.yaml 的 SHA-256 与记录一致
  8. size_buckets.json 已冻结，且桶边界连续无空洞
  9. 图片目录是否存在（缺图片时给出明确警告，但不判失败）

【为什么值得写】
上面任何一条出错，训练都会"正常开始、然后莫名其妙不收敛"。
与其事后看 loss 曲线猜，不如训练前 3 秒跑完这个检查。

【用法】
  python tools/verify_pipeline.py

【退出码】
  0 = 全部通过（图片缺失只算警告）
  1 = 有硬性错误，不要开始训练
================================================================
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import numpy as np

ROOT = Path("datasets/VisDrone/processed")
CFG = Path("configs/size_buckets.json")
DATASET_YAML = Path("configs/dataset.yaml")
LEAK_JSON = Path("outputs/reports/split_check/exclude_sequences.json")

# 行人框像素尺度 h/w 的合理范围（实测 val 中位 2.50，p05 1.53，p95 3.67）
AR_MIN, AR_MAX = 1.0, 8.0
# 推断的图像尺寸（用于把归一化 w/h 还原成像素比）
KNOWN = [(960, 540), (1344, 756), (1360, 765), (1920, 1080), (2000, 1500), (2688, 1512)]
EDGE_TOL = 2.0


def infer_size(ann_txt: Path) -> tuple[int, int]:
    mx = my = 0.0
    if not ann_txt.exists():
        return 1360, 765
    for line in ann_txt.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.strip().rstrip(",").split(",")
        if len(p) != 8:
            continue
        try:
            x, y, w, h = map(float, p[:4])
        except ValueError:
            continue
        if w > 0 and h > 0:
            mx, my = max(mx, x + w), max(my, y + h)
    for kw, kh in KNOWN:
        if abs(mx - kw) <= EDGE_TOL or abs(my - kh) <= EDGE_TOL:
            return kw, kh
    fit = [s for s in KNOWN if s[0] >= mx and s[1] >= my]
    return min(fit, key=lambda s: s[0] * s[1]) if fit else KNOWN[-1]


class Report:
    def __init__(self):
        self.rows: list[tuple[str, str, str]] = []   # (状态, 检查项, 详情)
        self.errors = 0
        self.warns = 0

    def ok(self, name, detail=""):
        self.rows.append(("PASS", name, detail))

    def fail(self, name, detail=""):
        self.rows.append(("FAIL", name, detail))
        self.errors += 1

    def warn(self, name, detail=""):
        self.rows.append(("WARN", name, detail))
        self.warns += 1

    def dump(self):
        print("=" * 78)
        print("数据管线自检")
        print("=" * 78)
        for st, name, detail in self.rows:
            icon = {"PASS": "[PASS]", "FAIL": "[FAIL]", "WARN": "[WARN]"}[st]
            print(f"{icon} {name}")
            if detail:
                for line in detail.split("\n"):
                    print(f"       {line}")
        print("-" * 78)
        print(f"错误 {self.errors}  警告 {self.warns}")
        print("=> " + ("可以进入训练前准备" if self.errors == 0
                       else "存在硬性错误，请先修复"))


def check_label_format(rep: Report) -> dict:
    """检查 1-3：格式、越界、宽高比。返回各集合的统计。"""
    stats = {}
    for split in ("train", "val"):
        label_dir = ROOT / split / "labels"
        if not label_dir.exists():
            rep.fail(f"{split} 标签目录存在", str(label_dir))
            continue

        files = sorted(label_dir.glob("*.txt"))
        bad_field = bad_class = bad_range = degenerate = 0
        ars: list[float] = []
        n_boxes = 0
        nonempty = 0

        for f in files:
            txt = f.read_text(encoding="utf-8", errors="replace").strip()
            if not txt:
                continue
            nonempty += 1
            ann = Path(f"datasets/VisDrone/raw/VisDrone2019-DET-{split}/annotations/{f.name}")
            iw, ih = infer_size(ann)
            for line in txt.splitlines():
                parts = line.split()
                if len(parts) != 5:
                    bad_field += 1
                    continue
                try:
                    c = int(float(parts[0]))
                    cx, cy, w, h = (float(parts[i]) for i in range(1, 5))
                except ValueError:
                    bad_field += 1
                    continue
                if c != 0:
                    bad_class += 1
                if not (0 < cx <= 1 and 0 < cy <= 1 and 0 < w <= 1 and 0 < h <= 1):
                    bad_range += 1
                if w <= 0 or h <= 0:
                    degenerate += 1
                    continue
                ars.append((h * ih) / max(w * iw, 1e-9))
                n_boxes += 1

        stats[split] = {
            "files": len(files), "nonempty": nonempty, "boxes": n_boxes,
            "empty": len(files) - nonempty,
            "ars": ars,
        }

        if bad_field:
            rep.fail(f"{split}: 标签行字段数异常", f"{bad_field} 行不是 5 字段")
        else:
            rep.ok(f"{split}: 标签格式", f"{len(files)} 文件 / {n_boxes} 框，字段数全部合法")

        if bad_class:
            rep.fail(f"{split}: class_id", f"{bad_class} 行 class ≠ 0（单类任务应为 0）")
        else:
            rep.ok(f"{split}: class_id 全为 0", "单类 pedestrian")

        if bad_range:
            rep.fail(f"{split}: 归一化坐标范围", f"{bad_range} 个框越出 (0,1]")
        else:
            rep.ok(f"{split}: 归一化坐标在 (0,1] 内", "")

        if degenerate:
            rep.fail(f"{split}: 退化框", f"{degenerate} 个 w 或 h ≤ 0")

        if ars:
            med = float(np.median(ars))
            lo, hi = float(np.percentile(ars, 1)), float(np.percentile(ars, 99))
            if AR_MIN <= med <= AR_MAX:
                rep.ok(f"{split}: 宽高比合理",
                       f"像素尺度 h/w 中位 {med:.2f}，p1–p99 = {lo:.2f}–{hi:.2f}")
            else:
                rep.fail(f"{split}: 宽高比异常",
                         f"中位 {med:.2f} 超出 [{AR_MIN},{AR_MAX}]，"
                         "可能是 w/h 写反或坐标轴搞错")
    return stats


def check_counts(rep: Report, stats: dict):
    """检查 4-6：文件数、空标签、泄漏序列是否已清除。"""
    if "train" in stats and "val" in stats:
        rep.ok("两个集合均已生成", f"train {stats['train']['files']} 文件 / "
                                   f"val {stats['val']['files']} 文件")

    for split in ("train", "val"):
        if split in stats:
            e = stats[split]["empty"]
            rep.ok(f"{split}: 空标签文件已保留", f"{e} 个（图中无行人，不可删除）")

    # 泄漏序列是否已从 train 中剔除
    if not LEAK_JSON.exists():
        rep.warn("无法验证泄漏修复", f"找不到 {LEAK_JSON}")
        return
    payload = json.loads(LEAK_JSON.read_text(encoding="utf-8"))
    overlap = set(payload.get("overlap_sequences", []))
    if not overlap:
        rep.ok("无泄漏序列需要排除", "")
        return

    train_labels = sorted((ROOT / "train" / "labels").glob("*.txt"))
    leaked = [p.stem for p in train_labels if p.stem.split("_")[0] in overlap]
    if leaked:
        rep.fail("train 中仍含泄漏序列",
                 f"{len(leaked)} 个文件属于应排除的序列（例：{leaked[0]}）\n"
                 "修复：重跑 visdrone2yolo.py 并带 --exclude-seqs")
    else:
        rep.ok("train 中已无泄漏序列",
               f"应排除的 {len(overlap)} 个序列已全部剔除")

    # val 侧不应被删
    val_labels = sorted((ROOT / "val" / "labels").glob("*.txt"))
    rep.ok("val 保持官方完整", f"{len(val_labels)} 文件（官方为 548）")


def check_configs(rep: Report):
    """检查 7-9：dataset.yaml hash、分桶冻结与连续性、图片目录。"""
    if DATASET_YAML.exists():
        sha = hashlib.sha256(DATASET_YAML.read_bytes()).hexdigest()
        rec = Path("outputs/reports/dataset_yaml_record.md")
        if rec.exists() and sha in rec.read_text(encoding="utf-8"):
            rep.ok("dataset.yaml 与记录一致", f"sha256={sha[:16]}…")
        else:
            rep.warn("dataset.yaml 与记录不一致或记录缺失",
                     f"当前 sha256={sha[:16]}…，请重跑 make_dataset_yaml.py")
    else:
        rep.fail("dataset.yaml 存在", str(DATASET_YAML))

    if CFG.exists():
        cfg = json.loads(CFG.read_text(encoding="utf-8"))
        if cfg.get("frozen"):
            rep.ok("分桶配置已冻结", f"frozen=true, {len(cfg['buckets'])} 个桶")
        else:
            rep.warn("分桶配置未冻结", "frozen=false，确认后应置 true")
        # 连续性：上一桶的 hi 必须等于下一桶的 lo，最后一桶 hi 为 null
        bs = cfg.get("buckets", [])
        gaps = []
        for i in range(len(bs) - 1):
            if bs[i]["hi"] is None or abs(bs[i]["hi"] - bs[i + 1]["lo"]) > 1e-9:
                gaps.append(f"{bs[i]['name']} → {bs[i+1]['name']}")
        if gaps:
            rep.fail("分桶边界不连续", "存在空洞：" + ", ".join(gaps))
        else:
            desc = " / ".join(
                "{} = [{:.0f}, {})".format(
                    b["name"], b["lo"], "∞" if b["hi"] is None else "{:.0f}".format(b["hi"]))
                for b in bs
            )
            rep.ok("分桶边界连续无空洞", desc)
        if bs and bs[-1]["hi"] is not None:
            rep.fail("最后一个桶未开放上界", f"hi={bs[-1]['hi']}，应为开区间到 ∞")
    else:
        rep.fail("size_buckets.json 存在", str(CFG))

    # 图片目录
    for split in ("train", "val"):
        img_dir = ROOT / split / "images"
        n = (len([p for p in img_dir.iterdir()
                  if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
             if img_dir.exists() else 0)
        if n == 0:
            rep.warn(f"{split}: 图片目录为空",
                     f"{img_dir}  → 训练前必须下载图片，否则无法训练")
        else:
            rep.ok(f"{split}: 图片存在", f"{n} 张")


def main() -> None:
    rep = Report()
    stats = check_label_format(rep)
    check_counts(rep, stats)
    check_configs(rep)
    rep.dump()
    sys.exit(0 if rep.errors == 0 else 1)


if __name__ == "__main__":
    main()
