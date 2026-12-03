"""用 hf-mirror 补齐 train 标注缺失的 133 个文件。"""
import sys, time, urllib.request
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
SPLIT = "VisDrone2019-DET-train"
DEST = Path("datasets/VisDrone/raw") / SPLIT / "annotations"
EXPECTED = 6471

have = {p.stem for p in DEST.glob("*.txt")}
print(f"已有 {len(have)} / {EXPECTED}，缺 {EXPECTED - len(have)}")

# 列出镜像上的全部标注文件，取差集（比盲猜编号可靠）
import json
api = f"https://hf-mirror.com/api/datasets/{REPO}"
req = urllib.request.Request(api, headers={"User-Agent": "Mozilla/5.0"})
files = [s["rfilename"] for s in json.loads(urllib.request.urlopen(req, timeout=60).read())["siblings"]]
all_stems = [Path(f).stem for f in files
             if f.startswith(SPLIT + "/annotations/") and f.endswith(".txt")]
print(f"镜像上有 {len(all_stems)} 个 train 标注")

missing = [s for s in all_stems if s not in have]
print(f"实际缺失 {len(missing)} 个")

ok = fail = 0
for i, stem in enumerate(missing, 1):
    rel = f"{SPLIT}/annotations/{stem}.txt"
    dest = DEST / f"{stem}.txt"
    done = False
    for base in BASES:
        try:
            req = urllib.request.Request(f"{base}/{rel}", headers={"User-Agent": "Mozilla/5.0"})
            data = urllib.request.urlopen(req, timeout=45).read()
            dest.write_bytes(data)
            ok += 1
            done = True
            break
        except Exception:
            time.sleep(0.8)
    if not done:
        fail += 1
        print(f"  ! {stem}")
    if i % 25 == 0:
        print(f"  {i}/{len(missing)}  ok={ok} fail={fail}")
    time.sleep(0.25)

total = len(list(DEST.glob("*.txt")))
print(f"完成：补 {ok} / 失败 {fail} → 本地 {total} / {EXPECTED}")
