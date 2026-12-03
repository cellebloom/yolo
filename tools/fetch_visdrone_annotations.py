"""
tools/fetch_visdrone_annotations.py
================================================================
【这个脚本是干什么的】

从 Hugging Face 镜像仓库只下载 VisDrone2019-DET 的**标注文件(.txt)**，
不下载图片（图片好几 GB，而尺寸统计只需要标注）。

仓库：jeyanthangj2004/Visdrone-raw（HF 上的 VisDrone2019-DET 镜像）
目录结构：
  VisDrone2019-DET-train/annotations/*.txt   (6471 个)
  VisDrone2019-DET-val/annotations/*.txt     (548 个)
  VisDrone2019-DET-test-dev/annotations/*.txt(1610 个)

【为什么只下标注】
VisDrone 的 bbox 是**原图像素**单位，不是归一化值。
所以"框有多高"这个问题，纯文本就能答，不用碰图片。
这也让脚本能在几分钟内跑完，而不是等一天的下载。

【下载到哪】
datasets/VisDrone/raw/<split>/annotations/*.txt

【用法】
  python tools/fetch_visdrone_annotations.py --splits val train
  python tools/fetch_visdrone_annotations.py --splits val          # 只下 val（最快）
================================================================
"""

from __future__ import annotations

import argparse
import json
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
API = f"https://huggingface.co/api/datasets/{REPO}"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main"

DEST_ROOT = Path("datasets/VisDrone/raw")


def list_files(timeout: int = 60) -> list[str]:
    req = urllib.request.Request(API, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read().decode("utf-8"))
    return [s["rfilename"] for s in data.get("siblings", [])]


def download_one(rel_path: str, dest: Path, retries: int = 3) -> tuple[str, bool, str]:
    """下载单个文件。返回 (相对路径, 是否成功, 说明)。已存在则跳过。"""
    if dest.exists() and dest.stat().st_size > 0:
        return rel_path, True, "skip"
    url = f"{RESOLVE}/{rel_path}"
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                payload = r.read()
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payload)
            return rel_path, True, f"ok {len(payload)}B"
        except Exception as e:
            if attempt == retries - 1:
                return rel_path, False, f"{type(e).__name__}: {str(e)[:80]}"
            time.sleep(1.5 * (attempt + 1))
    return rel_path, False, "unreachable"


def main() -> None:
    ap = argparse.ArgumentParser(description="下载 VisDrone2019-DET 标注文件（不下图片）")
    ap.add_argument("--splits", nargs="+", default=["val"], help="要下载的 split，如 val train test-dev")
    ap.add_argument("--workers", type=int, default=16, help="并发数")
    args = ap.parse_args()

    print(f"[1/3] 读取仓库文件列表: {REPO}")
    all_files = list_files()
    print(f"      仓库共 {len(all_files)} 个文件")

    wanted: list[str] = []
    for split in args.splits:
        prefix = f"VisDrone2019-DET-{split}/annotations/"
        picked = [f for f in all_files if f.startswith(prefix) and f.endswith(".txt")]
        print(f"      split={split}: {len(picked)} 个标注文件")
        wanted.extend(picked)

    if not wanted:
        raise SystemExit("[FATAL] 没有匹配到任何标注文件，请检查 --splits 拼写")

    print(f"[2/3] 开始下载 {len(wanted)} 个文件（并发 {args.workers}）")
    ok = fail = skip = 0
    failures: list[tuple[str, str]] = []

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futures = {
            ex.submit(download_one, rel, DEST_ROOT / rel): rel for rel in wanted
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
            if done % 200 == 0 or done == len(wanted):
                print(f"      进度 {done}/{len(wanted)}  新下载 {ok}  跳过 {skip}  失败 {fail}")

    print("[3/3] 完成")
    print(f"      新下载 {ok} / 跳过(已存在) {skip} / 失败 {fail}")
    if failures:
        print("      失败样例：")
        for rel, note in failures[:10]:
            print(f"        - {rel}  {note}")

    # 目录核对
    for split in args.splits:
        d = DEST_ROOT / f"VisDrone2019-DET-{split}" / "annotations"
        n = len(list(d.glob("*.txt"))) if d.exists() else 0
        print(f"      {split}: 本地 {n} 个 .txt  -> {d}")


if __name__ == "__main__":
    main()
