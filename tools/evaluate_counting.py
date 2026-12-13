"""
tools/evaluate_counting.py
================================================================
【这个脚本干什么】

评测「行人计数」准不准——不是检测框准不准，而是**数出来的人数**准不准。

PRD §8 要求两个指标：

    MAE = (1/N) * Σ |C_i - Ĉ_i|          平均绝对误差（人数偏差多大）
    ME  = (1/N) * Σ (C_i - Ĉ_i)          有符号偏差（是系统性多算还是少算）

其中 C_i 是第 i 张图的真实人数，Ĉ_i 是模型数出来的人数，N 是图片数。

【为什么必须同时报 MAE 和 ME】

只报 MAE 会掩盖一种致命失效：假设模型在**每一张图**上都少数 10 个人，
MAE 会显示 10（看着不大），但 ME 会显示 -10 —— 说明它系统性漏检。

而如果误差是随机正负抵消的，MAE 大、ME 接近 0，那是另一回事。

本项目最可能出现的就是「系统性少算」（小目标漏检），所以 ME 是必需的。

【一个关键细节：conF 阈值会同时改变检测和计数】

置信度阈值调低 → 检出更多框 → 人数变多
置信度阈值调高 → 检出更少框 → 人数变少

所以本脚本对**多个 conf 阈值**分别算 MAE/ME，让你看到：
    - 哪个阈值下人数量最准
    - 准的那个阈值，检测 mAP 是不是也还行

若只看某一个阈值，等于偷偷调参。必须给曲线。

【真值从哪来】

直接从 val 的 YOLO 标签数行数：
    每张图的真值人数 = 该图 .txt 里的非空行数

这与训练用的是同一份标注，口径完全一致。

【用法】
  python tools/evaluate_counting.py --weights outputs/runs/B2_h1_1280/weights/best.pt --tag B2 --imgsz 1280
  python tools/evaluate_counting.py --weights outputs/runs/B1_640/weights/best.pt --tag B1 --imgsz 640

【输出】
  outputs/reports/counting_{tag}.json
  outputs/reports/counting_{tag}.md
================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_CFG = Path("outputs/.ultralytics").resolve()
_CFG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CFG))

# 要扫描的置信度阈值。0.25 是 Ultralytics 默认，0.001 是 mAP 评测用
CONF_SWEEP = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]


def true_counts(label_dir: Path) -> dict[str, int]:
    """
    从 YOLO 标签读每张图的真实人数。

    空文件 = 0 人，必须计入（不能跳过），
    否则「无人图」不会参与 MAE 计算，会低估误差。
    """
    out = {}
    for f in sorted(label_dir.glob("*.txt")):
        text = f.read_text(encoding="utf-8", errors="replace").strip()
        out[f.stem] = len([ln for ln in text.splitlines() if ln.strip()]) if text else 0
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="行人计数评测（MAE / ME）")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--tag", required=True, help="命名用，如 B1 / B2")
    ap.add_argument("--val-root", default="datasets/VisDrone/processed/val")
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="0")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out-dir", default="outputs/reports")
    args = ap.parse_args()

    import numpy as np
    from ultralytics import YOLO

    val_root = Path(args.val_root)
    img_dir = val_root / "images"
    lbl_dir = val_root / "labels"
    if not img_dir.exists() or not lbl_dir.exists():
        raise SystemExit(f"[FATAL] val 数据不全: {val_root}")

    gt = true_counts(lbl_dir)
    print(f"[1/2] 真值：{len(gt)} 张图，共 {sum(gt.values())} 人")

    model = YOLO(args.weights)
    stems = sorted(gt)

    results = []
    print(f"[2/2] 对 {len(CONF_SWEEP)} 个 conf 阈值分别推理…")

    for conf in CONF_SWEEP:
        pred_counts = []
        for s in stems:
            p = img_dir / f"{s}.jpg"
            if not p.exists():
                pred_counts.append(0)
                continue
            # 单张推理：verbose=False 关掉进度条，避免刷屏
            r = model.predict(str(p), imgsz=args.imgsz, conf=conf,
                              device=args.device, verbose=False)[0]
            # r.boxes 是该图的检出框数 = 模型数出的人数
            pred_counts.append(0 if r.boxes is None else len(r.boxes))

        gt_arr = np.array([gt[s] for s in stems], dtype=float)
        pr_arr = np.array(pred_counts, dtype=float)

        diff = gt_arr - pr_arr              # 正 = 少算，负 = 多算
        mae = float(np.mean(np.abs(diff)))
        me = float(np.mean(diff))
        # 相对误差：避免"人多时误差自然大"的错觉
        rel = float(np.mean(np.abs(diff) / np.maximum(gt_arr, 1)) * 100)
        # 完全数对的图片占比
        exact = float(np.mean(diff == 0) * 100)

        results.append({
            "conf": conf,
            "MAE": round(mae, 3),
            "ME": round(me, 3),
            "rel_MAE_pct": round(rel, 2),
            "exact_match_pct": round(exact, 2),
            "total_pred": int(pr_arr.sum()),
            "total_gt": int(gt_arr.sum()),
        })
        print(f"       conf={conf:.2f}  MAE={mae:6.2f}  ME={me:+6.2f}  "
              f"rel={rel:5.1f}%  完全数对={exact:5.1f}%  "
              f"(预测{int(pr_arr.sum())} vs 真值{int(gt_arr.sum())})")

    # 选 MAE 最小的阈值作为「报告主值」
    best = min(results, key=lambda r: r["MAE"])

    payload = {
        "tag": args.tag,
        "weights": args.weights,
        "imgsz": args.imgsz,
        "n_images": len(stems),
        "total_gt": int(sum(gt.values())),
        "sweep": results,
        "best_by_MAE": best,
        "note": (
            "MAE/ME 为逐图人数误差；空标签图（无人）也计入。"
            "conf 阈值会同时影响计数与检测，故给出全扫描曲线而非单点。"
        ),
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"counting_{args.tag}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    L = [
        f"# 行人计数评测（{args.tag}）",
        "",
        f"> 权重：`{args.weights}`　imgsz={args.imgsz}",
        f"> 评测集：val {len(stems)} 张，真值共 {sum(gt.values())} 人",
        "",
        "## 1. 指标定义",
        "",
        "| 指标 | 公式 | 读法 |",
        "|---|---|---|",
        "| **MAE** | `(1/N)Σ|C_i − Ĉ_i|` | 平均每张图数错几个人 |",
        "| **ME** | `(1/N)Σ(C_i − Ĉ_i)` | 正=系统性少算，负=系统性多算 |",
        "| rel_MAE | `(1/N)Σ|C_i − Ĉ_i|/C_i` | 相对误差，消除人数规模影响 |",
        "",
        "## 2. 各置信度阈值下的结果",
        "",
        "| conf | MAE | ME | rel_MAE | 完全数对 | 总预测 | 总真值 |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in results:
        mark = " ★" if r["conf"] == best["conf"] else ""
        L.append(
            f"| {r['conf']:.2f}{mark} | {r['MAE']} | {r['ME']:+.2f} | "
            f"{r['rel_MAE_pct']}% | {r['exact_match_pct']}% | "
            f"{r['total_pred']} | {r['total_gt']} |")

    L += [
        "",
        f"★ = MAE 最小的阈值（conf={best['conf']}，MAE={best['MAE']}）",
        "",
        "## 3. 怎么读这张表",
        "",
        f"- **ME = {best['ME']:+.2f}** 表示在该阈值下，模型平均{'少算' if best['ME'] > 0 else '多算'} "
        f"{abs(best['ME']):.2f} 人/图。",
        f"- 总预测 {best['total_pred']} vs 总真值 {best['total_gt']}："
        f"{'少' if best['total_pred'] < best['total_gt'] else '多'}了 "
        f"{abs(best['total_pred'] - best['total_gt'])} 人。",
        f"- 完全数对（误差为 0）的图占 **{best['exact_match_pct']}%**。",
        "",
        "## 4. 局限（必须随结果报告）",
        "",
        "1. **计数评测与检测评测是两回事**：MAE 小不代表框准，反之亦然。",
        "2. **conf 阈值是自由参数**：本表给出全扫描，避免「挑一个好看的阈值」；",
        "   正式报告应说明最终采用哪个阈值以及选择理由。",
        "3. 真值口径为 `category==1 且 score==1` 的行人，不含 `people` 类，",
        "   因此在极端拥挤场景会低估真实人数（这是 §6.1 类别策略的已知代价）。",
        "4. 未区分「漏检」和「重复检测」——两者都体现为计数偏差。",
    ]
    (out_dir / f"counting_{args.tag}.md").write_text("\n".join(L), encoding="utf-8")

    print("-" * 70)
    print(f"最佳 conf={best['conf']}：MAE={best['MAE']}  ME={best['ME']:+.2f}  "
          f"完全数对={best['exact_match_pct']}%")
    print(f"输出: {out_dir}/counting_{args.tag}.{{json,md}}")


if __name__ == "__main__":
    main()
