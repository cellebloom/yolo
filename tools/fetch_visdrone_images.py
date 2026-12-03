"""
tools/fetch_visdrone_images.py
================================================================
【这个脚本干什么】

按需下载 VisDrone 的**图像文件**（之前只下了标注）。

【为什么分 split 提供】
  val   ：548 张，约 70 MB  —— 下完就能做「真实目检」和「精确分辨率统计」
  train ：6,471 张，约 1.4 GB —— 训练必需，但可以晚点下
  test-dev：仅演示用（无 GT）

【镜像】
huggingface.co 在本机经常超时，hf-mirror.com 稳定，两个都会试。

【断点续传】
存在且非空的文件直接跳过，所以中断后重跑即可继续。

【用法】
  python tools/fetch_visdrone_images.py --split val
  python tools/fetch_visdrone_images.py --split train --workers 8

【输出】
  datasets/VisDrone/processed/<split>/images/*.jpg
  （与 labels/ 同名配对，Ultralytics 按同名找标签）
================================================================
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

REPO = "jeyanthangj2004/Visdrone-raw"
BASES = [
    f"https://hf-mirror.com/datasets/{REPO}/resolve/main",
    f"https://huggingface.co/datasets/{REPO}/resolve/main",
]


def fetch_one(rel: str, dest: Path, retries: int = 3) -> tuple[str, bool, str]:
    if dest.exists() and dest.stat().st_size > 0:
        return rel, True, "skip"
    for base in BASES:
        for attempt in range(retries):
            try:
                req = urllib.request.Request(
                    f"{base}/{rel}", headers={"User-Agent": "Mozilla/5.0"})
                with urllib.request.urlopen(req, timeout=90) as r:
                    payload = r.read()
                if len(payload) < 200:      # 防止把错误页写成 jpg
                    raise ValueError("payload too small")
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)
                return rel, True, f"ok {len(payload)//1024}KB"
            except Exception as e:
                last = f"{type(e).__name__}: {str(e)[:60]}"
                time.sleep(1.0 * (attempt + 1))
    return rel, False, last


def main() -> None:
    ap = argparse.ArgumentParser(description="下载 VisDrone 图像")
    ap.add_argument("--split", required=True, choices=["val", "train", "test-dev"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0, help="只下前 N 张（调试用）")
    ap.add_argument("--label-dir", default=None)
    args = ap.parse_args()

    # 只下「已转换的标签」对应的图片，避免下了用不上的（比如被排除的泄漏序列）
    label_dir = Path(args.label_dir or f"datasets/VisDrone/processed/{args.split}/labels")
    if label_dir.exists():
        stems = sorted(p.stem for p in label_dir.glob("*.txt"))
        src = f"标签目录 {label_dir}（{len(stems)} 张）"
    else:
        raw = Path(f"datasets/VisDrone/raw/VisDrone2019-DET-{args.split}/annotations")
        stems = sorted(p.stem for p in raw.glob("*.txt"))
        src = f"原始标注 {raw}（{len(stems)} 张）"

    if args.limit:
        stems = stems[:args.limit]

    dest_dir = Path(f"datasets/VisDrone/processed/{args.split}/images")
    dest_dir.mkdir(parents=True, exist_ok=True)

    print(f"来源: {src}")
    print(f"目标: {dest_dir}")
    print(f"并发: {args.workers}\n")

    ok = skip = fail = 0
    failures: list[tuple[str, str]] = []
    t0 = time.time()

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(fetch_one, f"VisDrone2019-DET-{args.split}/images/{s}.jpg",
                      dest_dir / f"{s}.jpg"): s
            for s in stems
        }
        done = 0
        for fut in as_completed(futures):
            rel, success, note = fut.result()
            done += 1
            if success and note == "skip":
                skip += 1
            elif success:
                ok += 1
            else:
                fail += 1
                failures.append((rel, note))
            if done % 100 == 0 or done == len(stems):
                el = time.time() - t0
                print(f"  {done}/{len(stems)}  新下载 {ok}  跳过 {skip}  失败 {fail}  "
                      f"({el:.0f}s, {done/max(el,1):.1f} 张/秒)")

    total = len(list(dest_dir.glob("*.jpg")))
    print("-" * 62)
    print(f"完成：新下载 {ok} / 跳过 {skip} / 失败 {fail}")
    print(f"目录中共 {total} 张  ({total/ max(len(stems),1) *100:.1f}% 覆盖)")

    if failures:
        print("失败样例：")
        for rel, note in failures[:8]:
            print(f"  - {Path(rel).name}  {note}")
        print("→ 直接重跑本脚本即可续传")

    # 顺手统计真实分辨率（顺便产出证据）
    try:
        import cv2
        from collections import Counter
        cnt = Counter()
        for p in dest_dir.glob("*.jpg"):
            img = cv2.imread(str(p))
            if img is not None:
                h, w = img.shape[:2]
                cnt[f"{w}x{h}"] += 1
        if cnt:
            out = Path("outputs/reports") / f"image_size_measured_{args.split}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps({
                "split": args.split,
                "n_images": sum(cnt.values()),
                "resolution_counts": dict(cnt),
                "source": "MEASURED（读取实际 jpg 的 shape）",
            }, ensure_ascii=False, indent=2), encoding="utf-8")
            print("-" * 62)
            print("实测分辨率分布：")
            for k, v in cnt.most_common():
                print(f"  {k}: {v} 张 ({v/sum(cnt.values())*100:.1f}%)")
            print(f"→ {out}")
    except Exception as e:
        print(f"(分辨率统计跳过: {e})")


if __name__ == "__main__":
    main()
