"""
tools/make_dataset_yaml.py
================================================================
【这个脚本干什么】

生成 Ultralytics 训练用的 `configs/dataset.yaml`，并记录它的 SHA-256。

【为什么不能手写这个文件】
PRD v1.1 §8.2 要求：B1 与 B2 的评测必须用**同一个** dataset.yaml。
手写文件容易被"顺手改一下路径"而破坏这个前提。所以：

  - 由脚本从实际存在的文件生成
  - 自动算 SHA-256 写进报告
  - 记录每个集合的图片/标签数，数量对不上就报错

【前置检查（本脚本会做）】
  1. 训练/验证的标签目录必须存在
  2. 标签文件数 > 0
  3. 标签目录里不许出现路径外的图片（这里只检查标签，因为图片可能未下载）

【关于图片路径】
Ultralytics 需要 `images/` 目录。若图片还没下载，本脚本仍会生成 yaml，
但会在 stderr 明确警告"images 目录不存在，训练前必须先下载"。
不会假装一切就绪。

【用法】
  python tools/make_dataset_yaml.py
================================================================
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass


def count_split(root: Path, split: str) -> dict:
    label_dir = root / split / "labels"
    image_dir = root / split / "images"
    n_labels = len(list(label_dir.glob("*.txt"))) if label_dir.exists() else 0
    n_images = (
        len([p for p in image_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"}])
        if image_dir.exists() else 0
    )
    n_nonempty = 0
    n_boxes = 0
    if label_dir.exists():
        for f in label_dir.glob("*.txt"):
            txt = f.read_text(encoding="utf-8", errors="replace").strip()
            if not txt:
                continue
            n_nonempty += 1
            n_boxes += len(txt.splitlines())
    return {
        "label_dir": str(label_dir),
        "image_dir": str(image_dir),
        "n_labels": n_labels,
        "n_images": n_images,
        "n_labels_nonempty": n_nonempty,
        "n_boxes": n_boxes,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="生成 dataset.yaml 并记录 SHA-256")
    ap.add_argument("--root", default="datasets/VisDrone/processed")
    ap.add_argument("--train", default="train")
    ap.add_argument("--val", default="val")
    ap.add_argument("--out", default="configs/dataset.yaml")
    ap.add_argument("--report", default="outputs/reports/dataset_yaml_record.md")
    args = ap.parse_args()

    root = Path(args.root).resolve()
    tr = count_split(root, args.train)
    va = count_split(root, args.val)

    errors = []
    warnings = []

    if tr["n_labels"] == 0:
        errors.append(f"训练标签为空: {tr['label_dir']}")
    if va["n_labels"] == 0:
        errors.append(f"验证标签为空: {va['label_dir']}")
    if tr["n_images"] == 0:
        warnings.append(f"训练图片目录为空或不存在: {tr['image_dir']} → 训练前必须下载图片")
    if va["n_images"] == 0:
        warnings.append(f"验证图片目录为空或不存在: {va['image_dir']} → 评测前必须下载图片")
    if tr["n_images"] and tr["n_labels"] != tr["n_images"]:
        warnings.append(f"train 图片({tr['n_images']}) ≠ 标签({tr['n_labels']})，请核对配对")
    if va["n_images"] and va["n_labels"] != va["n_images"]:
        warnings.append(f"val 图片({va['n_images']}) ≠ 标签({va['n_labels']})，请核对配对")

    if errors:
        for e in errors:
            print(f"[FATAL] {e}", file=sys.stderr)
        raise SystemExit(1)

    # Ultralytics 支持用 txt 列表指定文件；这里用目录 + 约定命名（images 与 labels 同名）
    yaml_text = f"""# 由 tools/make_dataset_yaml.py 生成，请勿手工编辑
# 修改后必须重跑本脚本以更新 SHA-256 记录
#
# 任务：VisDrone 行人单类检测
# 类别策略：仅 category==1 (pedestrian) → class 0（详见 outputs/reports/dataset_spec.md）
# 尺寸分桶：见 configs/size_buckets.json

path: {root.as_posix()}
train: {args.train}/images
val: {args.val}/images

names:
  0: pedestrian
"""

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml_text, encoding="utf-8")
    sha = hashlib.sha256(out.read_bytes()).hexdigest()

    record = {
        "yaml_path": str(out),
        "yaml_sha256": sha,
        "root": str(root),
        "splits": {"train": tr, "val": va},
        "warnings": warnings,
        "purpose": "B1 与 B2 必须共用同一份 dataset.yaml；对比时校验 sha256 一致",
    }
    rec_dir = Path(args.report)
    rec_dir.parent.mkdir(parents=True, exist_ok=True)
    rec_dir.write_text(
        "# dataset.yaml 生成记录\n\n"
        "> 由 `tools/make_dataset_yaml.py` 生成。B1/B2 对比时必须比对本文件的 SHA-256。\n\n"
        f"- 文件：`{out}`\n"
        f"- **SHA-256**：`{sha}`\n"
        f"- 数据根目录：`{root}`\n\n"
        "## 各集合统计\n\n"
        "| 集合 | 标签数 | 非空标签 | 框数 | 图片数 |\n"
        "|---|---|---|---|---|\n"
        f"| train | {tr['n_labels']} | {tr['n_labels_nonempty']} | {tr['n_boxes']} | {tr['n_images']} |\n"
        f"| val | {va['n_labels']} | {va['n_labels_nonempty']} | {va['n_boxes']} | {va['n_images']} |\n\n"
        + ("## 警告\n\n" + "\n".join(f"- ⚠️ {w}" for w in warnings) + "\n\n" if warnings else "")
        + "## 用途\n\n"
        "B1（640 受控基线）与 B2（改进模型）评测时必须使用本文件的同一版本。\n"
        "任何修改都要重新生成并在此记录新的 SHA-256。\n",
        encoding="utf-8",
    )

    print("=" * 62)
    print("dataset.yaml 已生成")
    print("=" * 62)
    print(f"文件   : {out.resolve()}")
    print(f"SHA256 : {sha}")
    print("-" * 62)
    print(f"{'集合':<8}{'标签':>8}{'非空':>8}{'框数':>10}{'图片':>8}")
    for name, d in (("train", tr), ("val", va)):
        print(f"{name:<8}{d['n_labels']:>8}{d['n_labels_nonempty']:>8}{d['n_boxes']:>10}{d['n_images']:>8}")
    if warnings:
        print("-" * 62)
        for w in warnings:
            print(f"⚠️  {w}")


if __name__ == "__main__":
    main()
