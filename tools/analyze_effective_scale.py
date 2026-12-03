"""
tools/analyze_effective_scale.py
================================================================
【这个脚本干什么】—— 决定 H1（1280 输入）值不值做的算术核对

回答一个问题：**在不同 imgsz 下，一个行人会被缩放成多少个像素？**

【关键：现在有真实数据了】
早期版本因为没有图片，只能用"假设原图是 2000×1500"做情景推演。
现在 val 的 548 张图已全部下载，可以**逐图读真实分辨率**，算出精确值。

如果 `--images` 目录存在，脚本用实测尺寸（MEASURED）；
否则退回情景表（SCENARIO），并在输出里明确标注。

【为什么要这个数】
YOLOv8 最细检测层 stride=8。目标在**网络输入**上的高度若不足 8px，
在那层特征图上不到一格——不是"模型不够强"，是信息已经没了。
所以要问：640 输入下有多少框落在这道门槛以下？1280 能救回多少？

【用法】
  python tools/analyze_effective_scale.py ^
      --ann-dir datasets/VisDrone/raw/VisDrone2019-DET-val/annotations ^
      --images  datasets/VisDrone/processed/val/images ^
      --split-name val

【输出】
  outputs/reports/effective_scale/<split>_effective_scale.{json,md}
================================================================
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

CANDIDATE_IMGSZ = [640, 960, 1280, 1920]
MIN_STRIDE = 8
CAT_PEDESTRIAN = 1

# 仅在没有图片时使用的情景
SCENARIOS = [(1360, 765), (960, 540), (1920, 1080), (2000, 1500)]


def letterbox_scale(native_w: int, native_h: int, imgsz: int) -> float:
    """Ultralytics letterbox 默认：长边缩放到 imgsz，保持长宽比。"""
    return imgsz / max(native_w, native_h)


def read_heights(ann_txt: Path) -> list[float]:
    out = []
    for line in ann_txt.read_text(encoding="utf-8", errors="replace").splitlines():
        p = line.strip().rstrip(",").split(",")
        if len(p) != 8:
            continue
        try:
            x, y, w, h = map(float, p[:4])
            score = int(float(p[4]))
            cat = int(float(p[5]))
        except ValueError:
            continue
        if cat == CAT_PEDESTRIAN and score == 1 and w > 0 and h > 0:
            out.append(h)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="目标在网络输入尺度上的大小")
    ap.add_argument("--ann-dir", required=True)
    ap.add_argument("--images", default=None, help="图片目录（给了就用实测尺寸）")
    ap.add_argument("--split-name", default="val")
    ap.add_argument("--out", default="outputs/reports/effective_scale")
    args = ap.parse_args()

    ann_dir = Path(args.ann_dir)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    img_dir = Path(args.images) if args.images and Path(args.images).exists() else None
    mode = "MEASURED" if img_dir else "SCENARIO"
    if img_dir:
        print(f"图片目录: {img_dir}  → 使用实测分辨率")
    else:
        print("未提供图片目录  → 退回情景表（结果标注为推演，不是测量）")

    # ---------- 1. 逐图：得到 (原生宽, 原生高, 该图的框高列表) ----------
    per_file: list[tuple[int, int, list[float]]] = []
    size_counter: Counter = Counter()
    missing_img = 0

    for f in sorted(ann_dir.glob("*.txt")):
        hs = read_heights(f)
        if img_dir:
            p = img_dir / f"{f.stem}.jpg"
            img = cv2.imread(str(p)) if p.exists() else None
            if img is None:
                missing_img += 1
                continue
            ih, iw = img.shape[:2]
        else:
            # 情景模式：用标注外接值推断（下界）
            mx = my = 0.0
            for line in f.read_text(encoding="utf-8", errors="replace").splitlines():
                pp = line.strip().rstrip(",").split(",")
                if len(pp) != 8:
                    continue
                try:
                    x, y, w, h = map(float, pp[:4])
                except ValueError:
                    continue
                if w > 0 and h > 0:
                    mx, my = max(mx, x + w), max(my, y + h)
            iw = min([s[0] for s in SCENARIOS if s[0] >= mx] or [SCENARIOS[-1][0]])
            ih = min([s[1] for s in SCENARIOS if s[1] >= my] or [SCENARIOS[-1][1]])
        per_file.append((iw, ih, hs))
        size_counter[f"{iw}x{ih}"] += 1

    all_h = np.array([h for _, _, hs in per_file for h in hs], dtype=float)
    if all_h.size == 0:
        raise SystemExit("[FATAL] 没有 pedestrian & score=1 的框")

    # ---------- 2. 按分辨率族分组的精确统计 ----------
    by_size: dict[str, list[float]] = defaultdict(list)
    for iw, ih, hs in per_file:
        by_size[f"{iw}x{ih}"].extend(hs)

    families = []
    for size, hs in sorted(by_size.items(), key=lambda kv: -len(kv[1])):
        w_s, h_s = size.split("x")
        nw, nh = int(w_s), int(h_s)
        fam = {
            "native": size,
            "boxes": len(hs),
            "share_boxes": round(len(hs) / all_h.size, 4),
            "images": size_counter[size],
            "median_raw_h": round(float(np.median(hs)), 1),
            "imgsz": {},
        }
        for imgsz in CANDIDATE_IMGSZ:
            s = letterbox_scale(nw, nh, imgsz)
            scaled = np.array(hs) * s
            fam["imgsz"][str(imgsz)] = {
                "scale": round(s, 3),
                "upsampling": s > 1.0,
                "median_h": round(float(np.median(scaled)), 1),
                "below_stride8": round(float((scaled < MIN_STRIDE).mean()), 4),
                "below_10": round(float((scaled < 10).mean()), 4),
            }
        families.append(fam)

    # ---------- 3. 整体（每张图用自己的 scale） ----------
    overall = {}
    for imgsz in CANDIDATE_IMGSZ:
        scaled = []
        for iw, ih, hs in per_file:
            s = letterbox_scale(iw, ih, imgsz)
            scaled.extend(h * s for h in hs)
        a = np.array(scaled)
        overall[str(imgsz)] = {
            "median_h": round(float(np.median(a)), 2),
            "p25_h": round(float(np.percentile(a, 25)), 2),
            "p75_h": round(float(np.percentile(a, 75)), 2),
            "below_stride8": round(float((a < MIN_STRIDE).mean()), 4),
            "below_10": round(float((a < 10).mean()), 4),
            "n": int(a.size),
        }

    payload = {
        "split": args.split_name,
        "mode": mode,
        "ann_dir": str(ann_dir),
        "images_dir": str(img_dir) if img_dir else None,
        "n_images": len(per_file),
        "n_boxes": int(all_h.size),
        "missing_images": missing_img,
        "raw_height_px": {
            "median": round(float(np.median(all_h)), 2),
            "p05": round(float(np.percentile(all_h, 5)), 2),
            "p25": round(float(np.percentile(all_h, 25)), 2),
            "p75": round(float(np.percentile(all_h, 75)), 2),
            "p95": round(float(np.percentile(all_h, 95)), 2),
            "min": float(all_h.min()),
            "max": float(all_h.max()),
        },
        "resolution_distribution": dict(size_counter),
        "families": families,
        "overall_by_imgsz": overall,
        "caveat": [
            "letterbox 按长边缩放、保持长宽比（Ultralytics 默认），未计 padding",
            "below_stride8 是信息量下界估计，不等于一定检不出",
            "本表不含任何模型实验结果，纯算术核对",
        ] + ([] if img_dir else ["分辨率未实测，为情景推演"]),
    }
    (out_dir / f"{args.split_name}_effective_scale.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    # ---------- 4. Markdown ----------
    L = [
        f"# 各 imgsz 下的目标尺度（split={args.split_name}）",
        "",
        f"> 由 `tools/analyze_effective_scale.py` 生成。**分辨率来源：{mode}**",
        "> 不含任何模型实验结果，纯算术核对。",
        "",
        "## 1. 原始数据（实测）",
        "",
        f"- 图片：{len(per_file)} 张{'' if img_dir else '（推断）'}；行人框：**{all_h.size}** 个",
        f"- 原图像素高度：中位 **{payload['raw_height_px']['median']} px**，"
        f"p05={payload['raw_height_px']['p05']}，p95={payload['raw_height_px']['p95']}",
        "",
        "## 2. 分辨率分布（实测）",
        "",
        "| 分辨率 | 图片数 | 占比 |",
        "|---|---|---|",
    ]
    total_imgs = sum(size_counter.values())
    for k, v in sorted(size_counter.items(), key=lambda kv: -kv[1]):
        L.append(f"| {k} | {v} | {v/total_imgs*100:.1f}% |")

    L += [
        "",
        "## 3. 整体：目标在网络输入尺度上的高度",
        "",
        "| imgsz | 中位高度 | 25–75 分位 | **<8px 比例** | <10px 比例 |",
        "|---|---|---|---|---|",
    ]
    for imgsz in CANDIDATE_IMGSZ:
        d = overall[str(imgsz)]
        L.append(
            f"| {imgsz} | **{d['median_h']} px** | {d['p25_h']}–{d['p75_h']} | "
            f"**{d['below_stride8']*100:.1f}%** | {d['below_10']*100:.1f}% |"
        )

    L += [
        "",
        "## 4. 按分辨率族拆分（关键在于：每族的 scale 不同）",
        "",
        "| 原生分辨率 | 框占比 | " + " | ".join(f"imgsz={i} 中位/scale" for i in CANDIDATE_IMGSZ) + " |",
        "|---|---|" + "---|" * len(CANDIDATE_IMGSZ),
    ]
    for fam in families:
        cells = []
        for imgsz in CANDIDATE_IMGSZ:
            d = fam["imgsz"][str(imgsz)]
            mark = "⬆" if d["upsampling"] else ""
            cells.append(f"{d['median_h']}px / {d['scale']}{mark}")
        L.append(f"| {fam['native']} | {fam['share_boxes']*100:.1f}% | " + " | ".join(cells) + " |")

    L += [
        "",
        "（⬆ = **上采样**：不产生新信息，只增加计算）",
        "",
        "## 5. H1 的直接结论",
        "",
    ]
    b640 = overall["640"]
    b1280 = overall["1280"]
    drop = b640["below_stride8"] - b1280["below_stride8"]
    L += [
        f"- 中位目标在 640 输入下为 **{b640['median_h']} px**，1280 下为 "
        f"**{b1280['median_h']} px**。",
        f"- 低于 stride=8 的比例：**{b640['below_stride8']*100:.1f}% → "
        f"{b1280['below_stride8']*100:.1f}%**（减少 {drop*100:.1f} 个百分点）。",
        "",
    ]
    ups = [f["native"] for f in families if f["imgsz"]["1280"]["upsampling"]]
    if ups:
        share_up = sum(f["share_boxes"] for f in families if f["imgsz"]["1280"]["upsampling"])
        L += [
            f"> ⚠️ 这些分辨率族在 1280 下是**上采样**：{', '.join(ups)}"
            f"（合计占框数 {share_up*100:.1f}%）。",
            "> 对它们 H1 只增加成本、不增加信息。",
            "",
        ]
    if drop > 0.10:
        L.append(f"> **H1 有明确空间**：能让 {drop*100:.1f}% 的框跨过 stride 门槛。")
    elif drop > 0.03:
        L.append(f"> **H1 有中等空间**：{drop*100:.1f}% 的框跨过门槛，预期提升有限但存在。")
    else:
        L.append(f"> **H1 空间有限**：仅 {drop*100:.1f}% 的框跨过门槛，H1 可能收益很小——"
                 "这可以提前预告，避免后期把合理结果判成失败。")

    L += [
        "",
        "## 6. 局限",
        "",
        "1. letterbox 未计入 padding 带来的有效分辨率下降。",
        "2. `below_stride8` 是下界估计，不等于「必检不出」。",
        "3. 未考虑上下文、纹理、多尺度、切片推理的影响。",
    ]
    (out_dir / f"{args.split_name}_effective_scale.md").write_text(
        "\n".join(L), encoding="utf-8")

    # ---------- 5. 控制台 ----------
    print("=" * 74)
    print(f"目标尺度分析  split={args.split_name}  模式={mode}")
    print("=" * 74)
    print(f"图片 {len(per_file)}  框 {all_h.size}  原图中位高度 {payload['raw_height_px']['median']} px")
    print("-" * 74)
    print("分辨率分布：" + "  ".join(
        f"{k}={v}" for k, v in sorted(size_counter.items(), key=lambda kv: -kv[1])))
    print("-" * 74)
    print(f"{'imgsz':>6}{'中位(px)':>12}{'<8px':>10}{'<10px':>10}")
    for imgsz in CANDIDATE_IMGSZ:
        d = overall[str(imgsz)]
        print(f"{imgsz:>6}{d['median_h']:>12.1f}{d['below_stride8']*100:>9.1f}%"
              f"{d['below_10']*100:>9.1f}%")
    print("-" * 74)
    print(f"<8px 比例 640→1280：{b640['below_stride8']*100:.1f}% → {b1280['below_stride8']*100:.1f}%"
          f"  (减少 {drop*100:.1f} pp)")
    print(f"输出: {out_dir}")


if __name__ == "__main__":
    main()
