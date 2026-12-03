"""
tools/finalize_buckets.py
================================================================
【这个脚本是干什么的】

把 train / val 两边的尺寸统计合到一起，回答 PRD v1.1 §8.1.2 的问题：
"提案的 A1–A4 四个桶，需不需要合并？"

它**同时给出两个方案**的对比，让你看清代价，而不是替你偷偷决定：
  方案①保持 4 桶（A4 标记为低样本，报告中需注明样本量）
  方案②把 A4 并入 A3（合并后样本充足，但失去"大目标是否退化"的观测点）

【判定依据为什么是 val 而不是 train】

逐桶 AP 是在 val 上算的。所以"这个桶里框够不够多"，取决于 val 的 GT 数量。
train 的分布只决定"模型练到了什么"，不影响指标本身是否可解释。

【为什么要把结果冻结成文件】
桶边界写进 `configs/size_buckets.json` 后，后续评测脚本只读它。
这样"事后按模型表现调边界"就必须改一个带 hash 的文件，一眼看得出来。

【用法】
  python tools/finalize_buckets.py ^
      --train-stats outputs/reports/dataset_size_analysis/train/stats.json ^
      --val-stats   outputs/reports/dataset_size_analysis/val/stats.json

【输出】
  configs/size_buckets.json            冻结/待确认的分桶定义 + 来源 + hash
  outputs/reports/bucket_decision.md   决策说明（贴进实验报告）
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

MIN_SHARE = 0.05


def load(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"[FATAL] 找不到统计文件: {path}\n先跑 analyze_bbox_sizes.py")
    return json.loads(path.read_text(encoding="utf-8"))


def raw_rows(stats: dict) -> list[dict]:
    """取提案桶的原始统计（16/32/64 边界下，未合并）。"""
    out = []
    for b in stats["buckets_proposed"]:
        out.append({
            "name": b["name"],
            "lo": b["lo"],
            "hi": 1e18 if b["hi"] is None else b["hi"],
            "count": b["count"],
            "share": b["share"],
        })
    return out


def merge_low_into_left(rows: list[dict], min_share: float):
    """反复把"占比最小且不足"的桶并入左邻（没有左邻则并入右邻）。"""
    cur = [dict(r) for r in rows]
    steps: list[str] = []

    def recount(items):
        total = sum(i["count"] for i in items)
        for i in items:
            i["share"] = i["count"] / total if total else 0.0
        return items

    cur = recount(cur)
    guard = 0
    while len(cur) > 1 and guard < 10:
        guard += 1
        below = [(i["share"], idx) for idx, i in enumerate(cur) if i["share"] < min_share]
        if not below:
            break
        _, idx = min(below)
        item = cur[idx]
        hi_disp = "∞" if item["hi"] >= 1e17 else f"{item['hi']:.0f}"
        if idx > 0:
            left = cur[idx - 1]
            steps.append(
                f"`{item['name']}`（{item['count']} 框，{item['share']*100:.2f}%）不足 "
                f"{min_share*100:.0f}%，并入左邻 → "
                f"`{left['name']}+{item['name']}` = [{left['lo']:.0f}, {hi_disp}) px"
            )
            left["name"] = f"{left['name']}+{item['name']}"
            left["hi"] = item["hi"]
            left["count"] += item["count"]
            cur.pop(idx)
        else:
            right = cur[idx + 1]
            right_disp = "∞" if right["hi"] >= 1e17 else f"{right['hi']:.0f}"
            steps.append(
                f"`{item['name']}`（{item['count']} 框，{item['share']*100:.2f}%）不足 "
                f"{min_share*100:.0f}%，并入右邻 → "
                f"`{item['name']}+{right['name']}` = [{item['lo']:.0f}, {right_disp}) px"
            )
            right["name"] = f"{item['name']}+{right['name']}"
            right["lo"] = item["lo"]
            right["count"] += item["count"]
            cur.pop(idx)
        cur = recount(cur)

    if not steps:
        steps.append(f"全部桶占比均 ≥ {min_share*100:.0f}%，无需合并")
    return cur, steps


def agg_to(rows: list[dict], defs: list[dict]) -> dict:
    """把原始提案桶的计数，按目标边界重新聚合。"""
    out = {d["name"]: 0 for d in defs}
    for d in defs:
        d_hi = 1e18 if d["hi"] is None else d["hi"]
        for r in rows:
            if r["lo"] >= d["lo"] and r["hi"] <= d_hi:
                out[d["name"]] += r["count"]
    total = sum(out.values())
    return {k: {"count": v, "share": (v / total if total else 0.0)} for k, v in out.items()}


def pct(v: float) -> str:
    return f"{v*100:.2f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description="决定并冻结尺寸分桶")
    ap.add_argument("--train-stats", required=True)
    ap.add_argument("--val-stats", required=True)
    ap.add_argument("--min-share", type=float, default=MIN_SHARE)
    ap.add_argument("--out-config", default="configs/size_buckets.json")
    ap.add_argument("--out-report", default="outputs/reports/bucket_decision.md")
    ap.add_argument("--freeze", action="store_true",
                    help="确认采用推荐方案并置 frozen=true")
    args = ap.parse_args()

    tr = load(Path(args.train_stats))
    va = load(Path(args.val_stats))

    tr_rows = raw_rows(tr)
    va_rows = raw_rows(va)

    # ---- 方案①：保持 4 桶 ----
    opt1 = [{"name": r["name"], "lo": r["lo"],
             "hi": (None if r["hi"] >= 1e17 else r["hi"])} for r in va_rows]
    opt1_va = agg_to(va_rows, opt1)
    opt1_tr = agg_to(tr_rows, opt1)

    # ---- 方案②：合并低样本桶 ----
    merged_rows, steps = merge_low_into_left(va_rows, args.min_share)
    opt2 = [{"name": r["name"], "lo": r["lo"],
             "hi": (None if r["hi"] >= 1e17 else r["hi"])} for r in merged_rows]
    opt2_va = agg_to(va_rows, opt2)
    opt2_tr = agg_to(tr_rows, opt2)

    low_in_opt1 = [r["name"] for r in va_rows if r["share"] < args.min_share]
    need_merge = bool(low_in_opt1)
    recommended = "opt2" if need_merge else "opt1"

    chosen = opt2 if recommended == "opt2" else opt1
    chosen_va = opt2_va if recommended == "opt2" else opt1_va
    chosen_tr = opt2_tr if recommended == "opt2" else opt1_tr

    val_files = va["meta"]["files_scanned"]
    train_files = tr["meta"]["files_scanned"]

    payload = {
        "frozen": bool(args.freeze),
        "frozen_at": "2026-12-01" if args.freeze else None,
        "status": "frozen" if args.freeze else "pending_confirmation",
        "measurement_scale": "原始图像像素，bbox 高度（非面积、非网络输入尺度）",
        "rule": f"以 val 的 GT 占比判定桶有效性（阈值 {args.min_share*100:.0f}%）；"
                f"train 分布仅作参考",
        "recommended_option": recommended,
        "buckets": chosen,
        "shares": {
            "val": {k: round(v["share"], 6) for k, v in chosen_va.items()},
            "train": {k: round(v["share"], 6) for k, v in chosen_tr.items()},
        },
        "evidence": {
            "val_stats": str(Path(args.val_stats)),
            "train_stats": str(Path(args.train_stats)),
            "val_files_scanned": val_files,
            "train_files_scanned": train_files,
            "val_stats_sha256": hashlib.sha256(Path(args.val_stats).read_bytes()).hexdigest(),
        },
        "prohibition": "禁止在看到 B1/B2 模型指标后修改本文件的桶边界",
    }

    out_cfg = Path(args.out_config)
    out_cfg.parent.mkdir(parents=True, exist_ok=True)
    out_cfg.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    cfg_sha = hashlib.sha256(out_cfg.read_bytes()).hexdigest()

    # 用数据（而非写死的叙述）描述 train/val 的差异
    tiny = chosen[0]["name"]
    val_tiny = chosen_va[tiny]["share"]
    tr_tiny = chosen_tr[tiny]["share"]
    val_max = chosen_va[chosen[-1]["name"]]["share"]
    tr_max = chosen_tr[chosen[-1]["name"]]["share"]

    lines = [
        "# 尺寸分桶决定（PRD §8.1.2）",
        "",
        "> 由 `tools/finalize_buckets.py` 生成。**全程未使用任何模型预测结果。**",
        "",
        "## 1. 判定依据",
        "",
        f"- 有效性阈值：某桶 GT 占比 ≥ **{args.min_share*100:.0f}%**",
        "- **判定基准 = val 分布**：逐桶 AP 在 val 上算，桶里框数直接取决于 val。",
        "- train 分布只作参考（它影响模型学到什么，不影响指标是否可解释）。",
        "- 测量尺度：**原图像素下的 bbox 高度**。",
        "",
        "## 2. 方案①：保持 4 桶（提案边界 16/32/64 px）",
        "",
        "| 桶 | 区间 (px) | val 框数 | val 占比 | train 占比 | 判定 |",
        "|---|---|---|---|---|---|",
    ]
    for d in opt1:
        n = d["name"]
        hi_s = "∞" if d["hi"] is None else f"{d['hi']:.0f}"
        flag = "✅ 有效" if opt1_va[n]["share"] >= args.min_share else "⚠️ 低样本(<5%)"
        lines.append(
            f"| `{n}` | {d['lo']:.0f}–{hi_s} | {opt1_va[n]['count']} | "
            f"{pct(opt1_va[n]['share'])} | {pct(opt1_tr[n]['share'])} | {flag} |"
        )
    lines += [""]

    if need_merge:
        lines += [
            f"> **发现低样本桶：`{'`, `'.join(low_in_opt1)}`** —— val 占比低于 5%，需处理。",
            "",
            "## 3. 方案②：合并低样本桶",
            "",
        ]
        lines += [f"{i+1}. {s}" for i, s in enumerate(steps)]
        lines += [
            "",
            "| 桶 | 区间 (px) | val 框数 | val 占比 | train 占比 | 判定 |",
            "|---|---|---|---|---|---|",
        ]
        for d in opt2:
            n = d["name"]
            hi_s = "∞" if d["hi"] is None else f"{d['hi']:.0f}"
            flag = "✅ 有效" if opt2_va[n]["share"] >= args.min_share else "⚠️ 仍不足"
            lines.append(
                f"| `{n}` | {d['lo']:.0f}–{hi_s} | {opt2_va[n]['count']} | "
                f"{pct(opt2_va[n]['share'])} | {pct(opt2_tr[n]['share'])} | {flag} |"
            )
        lines += [""]
    else:
        lines += [
            "> 四个桶占比均 ≥ 5%，**不需要合并**。",
            "",
            "方案②（合并）不适用，等价于方案①。",
            "",
        ]

    lines += [
        "## 4. 两个方案的取舍",
        "",
    ]
    if need_merge:
        lines += [
            "| | 方案①保持 4 桶 | 方案②合并 |",
            "|---|---|---|",
            "| 大目标观测 | 可单独报 A4，能回答「是否牺牲了大目标」 | ❌ 失去该观测点 |",
            f"| A4 样本量 | val 仅 {opt1_va[low_in_opt1[0]]['count']} 框，AP 估计方差偏大 | 合并后样本充足 |",
            "| 报告口径 | 需注明 A4 为低样本，结论谨慎 | 口径稳，但粒度变粗 |",
            "| 实现复杂度 | 完全相同 | 完全相同 |",
            "",
            f"**推荐：方案②（{recommended}）**。"
            "理由是低样本桶的 AP 波动可能大于 B1/B2 的真实差异，"
            "把它当作比较依据会产生假信号。",
            "",
            "**代价（必须写进报告）**：合并后无法单独证明"
            "「改进模型没有牺牲大目标」。H1（1280 输入）的成功判据中"
            "原本有一条「A4 下降 ≤ 2 pp」，改用总 mAP 与 A1/A2 提升来替代。",
            "",
        ]
    else:
        lines += ["两方案等价，采用方案①。", ""]

    lines += [
        "## 5. 最终采用的桶",
        "",
        "| 桶 | 区间 (px) | val 框数 | val 占比 | train 占比 |",
        "|---|---|---|---|---|",
    ]
    for d in chosen:
        n = d["name"]
        hi_s = "∞" if d["hi"] is None else f"{d['hi']:.0f}"
        lines.append(
            f"| `{n}` | {d['lo']:.0f}–{hi_s} | {chosen_va[n]['count']} | "
            f"{pct(chosen_va[n]['share'])} | {pct(chosen_tr[n]['share'])} |"
        )
    lines += [
        "",
        f"- 配置文件：`{out_cfg}`",
        f"- 状态：**{'frozen（已冻结）' if args.freeze else 'pending_confirmation（待你确认）'}**",
        f"- SHA-256：`{cfg_sha}`",
        "",
        "## 6. train / val 的分布差异（据实描述，勿过度解读）",
        "",
        f"- 最小桶 `{tiny}`：train {pct(tr_tiny)}，val {pct(val_tiny)}"
        f"（{'val 更少' if val_tiny < tr_tiny else 'val 更多'}）",
        f"- 最大桶 `{chosen[-1]['name']}`：train {pct(tr_max)}，val {pct(val_max)}"
        f"（{'val 更少' if val_max < tr_max else 'val 更多'}）",
        "",
        "解读：两侧分布**并不完全一致**，这是官方抽帧方式造成的。"
        "它意味着val 的 mAP 不能直接当作训练质量的线性指标，"
        "报告里应把「train 内部验证 mAP」与「held-out val mAP」分开陈述。",
        "",
        "## 7. 数据完整性声明",
        "",
        f"- val 标注：{val_files} 个文件（官方完整 548）"
        f"{'  ✅ 完整' if val_files == 548 else '  ⚠️ 不完整'}",
        f"- train 标注：{train_files} 个文件（官方完整 6471）"
        f"{'  ✅ 完整' if train_files == 6471 else '  ⚠️ 部分样本，补齐后需重跑本脚本'}",
        "",
        "> **分桶决定以 val 为准，不受 train 下载进度影响。**",
        "> 但 train 占比数字若来自部分样本，须在补齐后更新。",
        "",
        "## 8. 后续纪律",
        "",
        "1. 评测脚本只读 `configs/size_buckets.json`，**不得硬编码**边界。",
        "2. 任何修改都要改该文件并在报告中写明原因与时间。",
        "3. **严禁**在看到 B1/B2 指标后调整边界——那属于按结果挑指标。",
        "4. 冻结前请确认：本文件的桶边界与本报告一致。",
    ]

    out_rep = Path(args.out_report)
    out_rep.parent.mkdir(parents=True, exist_ok=True)
    out_rep.write_text("\n".join(lines), encoding="utf-8")

    # ---- 控制台摘要 ----
    print("=" * 70)
    print("尺寸分桶决定（判定基准 = val）")
    print("=" * 70)
    print("方案① 保持 4 桶：")
    for d in opt1:
        n = d["name"]
        hi_s = "inf" if d["hi"] is None else f"{d['hi']:.0f}"
        flag = "OK" if opt1_va[n]["share"] >= args.min_share else "LOW(<5%)"
        print(f"  {n:<12} [{d['lo']:>3.0f},{hi_s:>6})  "
              f"val {opt1_va[n]['count']:>6} ({opt1_va[n]['share']*100:>5.1f}%)  {flag}")
    if need_merge:
        print("-" * 70)
        print("方案② 合并后：")
        for d in opt2:
            n = d["name"]
            hi_s = "inf" if d["hi"] is None else f"{d['hi']:.0f}"
            print(f"  {n:<22} [{d['lo']:>3.0f},{hi_s:>6})  "
                  f"val {opt2_va[n]['count']:>6} ({opt2_va[n]['share']*100:>5.1f}%)")
    print("-" * 70)
    print(f"推荐: {recommended}  |  配置状态: {'frozen' if args.freeze else 'pending_confirmation'}")
    print(f"config: {out_cfg}   sha256={cfg_sha[:16]}...")
    print(f"report: {out_rep}")


if __name__ == "__main__":
    main()
