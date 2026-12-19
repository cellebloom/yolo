"""
tools/web_demo.py
================================================================
【这个脚本干什么】

给项目加一个**本地网页界面**：浏览器里上传图片/视频 → 模型跑 YOLO →
页面显示带框 + 人数的结果（图片直接显示，视频播标注后的 mp4）。

【为什么用 Flask 而不是 FastAPI】
- 本机已装 Flask 3.0.3（不需要再 pip install 任何东西）
- FastAPI 需要 python-multipart 才能处理文件上传，本机没装
- Flask 的 request.files 直接就能收上传，零依赖

【功能】
  GET  /             上传页面（拖拽选择图片/视频 + 参数）
  POST /api/upload   表单上传 file + imgsz + conf + mode(image/video)
                     返回 JSON: {ok, kind, preview_url, video_url, count, ...}
  GET  /results/<f>  查看结果文件（图片/视频）
  GET  /api/weights  列出可用权重

【使用】
  python tools/web_demo.py
  → 浏览器打开 http://127.0.0.1:7860
  python tools/web_demo.py --port 8000 --weights outputs/runs/B2_h1_1280/weights/best.pt

【说明】
- 处理在后台同步执行（课程演示足够；不追求多用户并发）
- 视频输出用 mp4v 编码，浏览器可能能播（Chromium 支持 mp4v 的很少）。
  为兼容性，上传结果会用 ffmpeg 转成 H.264（imageio_ffmpeg 自带）。
  若 ffmpeg 不可用则退回 mp4v，并告知用户下载后本地播放。
================================================================
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import uuid
from pathlib import Path

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

_CFG = Path("outputs/.ultralytics").resolve()
_CFG.mkdir(parents=True, exist_ok=True)
os.environ.setdefault("YOLO_CONFIG_DIR", str(_CFG))

ROOT = Path(__file__).resolve().parent.parent
WEB_DIR = ROOT / "outputs" / "web"
UPLOAD_DIR = WEB_DIR / "uploads"
RESULT_DIR = WEB_DIR / "results"

ALLOWED_IMAGE = {".jpg", ".jpeg", ".png", ".bmp"}
ALLOWED_VIDEO = {".mp4", ".avi", ".mov", ".mkv"}


# ------------------------------------------------------------------
# 工具函数
# ------------------------------------------------------------------

def transcode_h264(src: Path, dst: Path) -> bool:
    """用 imageio_ffmpeg 自带的 ffmpeg 转 H.264，浏览器才能播。"""
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [exe, "-y", "-i", str(src), "-c:v", "libx264", "-pix_fmt", "yuv420p",
             "-movflags", "+faststart", str(dst)],
            capture_output=True, timeout=600, check=True)
        return dst.exists() and dst.stat().st_size > 0
    except Exception as e:
        print(f"[warn] h264 transcode failed: {type(e).__name__}: {e}")
        return False


def out_url(name: str) -> str:
    return f"/results/{name}"


# ------------------------------------------------------------------
# YOLO 推理
# ------------------------------------------------------------------

_model_cache = {}


def get_model(weights: str):
    from ultralytics import YOLO
    if weights not in _model_cache:
        _model_cache[weights] = YOLO(weights)
    return _model_cache[weights]


def process_image(src: Path, weights: str, imgsz: int, conf: float, tag: str):
    import cv2
    model = get_model(weights)
    img = cv2.imread(str(src))
    if img is None:
        raise ValueError("无法读取图片（可能已损坏）")
    r = model.predict(img, imgsz=imgsz, conf=conf, device="0", verbose=False)[0]
    out = img.copy()
    n = 0
    if r.boxes is not None:
        for xyxy, cf in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy()):
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            cv2.rectangle(out, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.putText(out, f"{cf:.2f}", (x1, max(y1 - 4, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
            n += 1
    cv2.rectangle(out, (0, 0), (260, 30), (0, 0, 0), -1)
    cv2.putText(out, f"count={n}", (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                0.65, (255, 255, 255), 1)
    name = f"{tag}_pred.jpg"
    cv2.imwrite(str(RESULT_DIR / name), out)
    return {"kind": "image", "count": n, "preview_url": out_url(name)}


def process_video(src: Path, weights: str, imgsz: int, conf: float, tag: str,
                  progress=None):
    """逐帧检测 → 写 mp4 → 转 H.264，返回统计。"""
    import cv2
    import numpy as np
    from ultralytics import YOLO

    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise ValueError("无法打开视频（编码不支持或文件损坏）")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    model = get_model(weights)
    tmp_raw = RESULT_DIR / f"{tag}_raw.mp4"
    writer = cv2.VideoWriter(str(tmp_raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

    counts = []
    i = 0
    t0 = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, imgsz=imgsz, conf=conf, device="0", verbose=False)[0]
        boxes = r.boxes
        n = 0 if boxes is None else len(boxes)
        if boxes is not None:
            for xyxy, cf in zip(boxes.xyxy.cpu().numpy(), boxes.conf.cpu().numpy()):
                x1, y1, x2, y2 = [int(v) for v in xyxy]
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 1)
                cv2.putText(frame, f"{cf:.2f}", (x1, max(y1 - 3, 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 255), 1)
        cv2.rectangle(frame, (0, 0), (280, 30), (0, 0, 0), -1)
        cv2.putText(frame, f"count={n} frame={i}", (8, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        writer.write(frame)
        counts.append(n)
        i += 1
        if progress is not None and total and i % 10 == 0:
            progress["frames_done"] = i
            progress["frames_total"] = total
    cap.release()
    writer.release()

    out_mp4 = RESULT_DIR / f"{tag}_pred.mp4"
    if transcode_h264(tmp_raw, out_mp4):
        tmp_raw.unlink(missing_ok=True)
        codec = "h264"
    else:
        os.replace(tmp_raw, out_mp4)
        codec = "mp4v"

    arr = np.array(counts) if counts else np.array([0])
    return {
        "kind": "video", "frames": i, "codec": codec,
        "count_min": int(arr.min()), "count_max": int(arr.max()),
        "count_mean": round(float(arr.mean()), 2),
        "counts": counts[:200],
        "preview_url": out_url(out_mp4.name),
        "elapsed_sec": round(time.time() - t0, 1),
    }


# ------------------------------------------------------------------
# Flask app
# ------------------------------------------------------------------

def create_app(default_weights: str, default_imgsz: int):
    from flask import Flask, request, jsonify, send_from_directory, Response

    app = Flask(__name__)
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    @app.route("/")
    def index():
        return Response(INDEX_HTML, mimetype="text/html; charset=utf-8")

    @app.route("/api/weights")
    def api_weights():
        ws = []
        for p in (ROOT / "outputs" / "runs").glob("*/weights/best.pt"):
            rel = str(p.relative_to(ROOT)).replace("\\", "/")
            ws.append({"path": rel, "label": p.parent.parent.name})
        return jsonify({"default": default_weights, "weights": ws})

    @app.route("/api/upload", methods=["POST"])
    def api_upload():
        t0 = time.time()
        f = request.files.get("file")
        if f is None or not f.filename:
            return jsonify({"ok": False, "error": "没有上传文件"}), 400
        ext = Path(f.filename).suffix.lower()
        if ext in ALLOWED_IMAGE:
            kind = "image"
        elif ext in ALLOWED_VIDEO:
            kind = "video"
        else:
            return jsonify({"ok": False,
                            "error": f"不支持的文件类型：{ext}（支持 jpg/png/mp4/avi）"}), 400

        weights = request.form.get("weights", default_weights)
        try:
            imgsz = int(request.form.get("imgsz", default_imgsz))
            conf = float(request.form.get("conf", 0.25))
        except ValueError:
            return jsonify({"ok": False, "error": "imgsz/conf 参数不合法"}), 400

        tag = uuid.uuid4().hex[:8]
        src_name = f"{tag}{ext}"
        src_path = UPLOAD_DIR / src_name
        f.save(str(src_path))

        try:
            if kind == "image":
                res = process_image(src_path, weights, imgsz, conf, tag)
            else:
                res = process_video(src_path, weights, imgsz, conf, tag)
        except Exception as e:
            return jsonify({"ok": False, "error": f"{type(e).__name__}: {str(e)[:300]}"}), 500

        res["ok"] = True
        res["upload_name"] = f.filename
        res["weights"] = weights
        res["imgsz"] = imgsz
        res["conf"] = conf
        res["server_elapsed_sec"] = round(time.time() - t0, 1)
        return jsonify(res)

    @app.route("/results/<path:name>")
    def results(name):
        return send_from_directory(str(RESULT_DIR), name)

    return app


# ------------------------------------------------------------------
# 页面（单文件 HTML）
# ------------------------------------------------------------------

INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>UAV 行人计数 · 在线演示</title>
<style>
  :root { --bg:#0f1117; --card:#171a23; --fg:#e9ecf1; --muted:#8b93a7; --acc:#4dd0e1; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:system-ui,"Segoe UI","Microsoft YaHei",sans-serif;
         background:var(--bg); color:var(--fg); min-height:100vh; }
  header { padding:20px 28px 8px; }
  h1 { margin:0; font-size:22px; }
  .sub { color:var(--muted); font-size:13px; margin-top:4px; }
  .wrap { display:grid; grid-template-columns:380px 1fr; gap:20px; padding:20px 28px; }
  @media (max-width:900px){ .wrap{ grid-template-columns:1fr; } }
  .card { background:var(--card); border:1px solid #232838; border-radius:12px; padding:18px; }
  .drop { border:2px dashed #33405a; border-radius:10px; padding:28px 16px; text-align:center;
          cursor:pointer; transition:.15s; }
  .drop:hover,.drop.over { border-color:var(--acc); background:#0d2a30; }
  .drop b { color:var(--acc); }
  input[type=file]{ display:none; }
  .row { display:flex; gap:10px; margin-top:14px; }
  .row > div { flex:1; }
  label { display:block; font-size:12px; color:var(--muted); margin-bottom:4px; }
  select,input[type=number]{ width:100%; padding:8px; border-radius:8px; border:1px solid #2a3348;
       background:#0e1220; color:var(--fg); }
  button { width:100%; margin-top:16px; padding:11px; border:0; border-radius:9px;
           background:linear-gradient(135deg,#3aa9c7,#4dd0e1); color:#04202a;
           font-weight:700; font-size:15px; cursor:pointer; }
  button:disabled { opacity:.5; cursor:not-allowed; }
  .status { margin-top:12px; font-size:13px; color:var(--muted); min-height:18px; }
  .err { color:#ff6b6b; }
  .badge { display:inline-block; padding:2px 9px; border-radius:999px; font-size:12px;
           background:#0d2a30; color:var(--acc); margin-right:6px; }
  .stat { display:flex; gap:18px; margin-top:12px; flex-wrap:wrap; }
  .stat div { font-size:13px; color:var(--muted); }
  .stat b { display:block; font-size:20px; color:var(--fg); }
  img.result, video.result { max-width:100%; border-radius:10px; margin-top:12px; display:block; }
  .placeholder { color:#5a6478; text-align:center; padding:70px 10px; font-size:14px; }
  .hint { font-size:12px; color:var(--muted); margin-top:10px; line-height:1.6; }
</style>
</head>
<body>
<header>
  <h1>🚁 UAV 行人检测与计数 · 在线演示</h1>
  <div class="sub">上传航拍图片或视频 → YOLO 检测 → 画框 + 统计当前帧人数（本地推理，不上传外网）</div>
</header>

<div class="wrap">
  <div class="card">
    <div class="drop" id="drop">
      <b>点击选择</b> 或把图片/视频拖到这里<br>
      <span class="hint">支持 jpg / png / mp4 / avi</span>
    </div>
    <input type="file" id="file" accept=".jpg,.jpeg,.png,.bmp,.mp4,.avi,.mov,.mkv">

    <div class="row">
      <div>
        <label>模型</label>
        <select id="weights"></select>
      </div>
    </div>
    <div class="row">
      <div>
        <label>输入尺寸 imgsz</label>
        <select id="imgsz">
          <option value="640">640</option>
          <option value="1280" selected>1280 (推荐)</option>
        </select>
      </div>
      <div>
        <label>置信度 conf</label>
        <input type="number" id="conf" min="0.01" max="0.95" step="0.05" value="0.25">
      </div>
    </div>

    <button id="go" disabled>开始检测</button>
    <div class="status" id="status"></div>
  </div>

  <div class="card" id="panel">
    <div class="placeholder" id="placeholder">结果会显示在这里</div>
    <div id="out" style="display:none">
      <div id="meta"></div>
      <div class="stat" id="stat"></div>
      <div id="media"></div>
      <div class="hint" id="hint"></div>
    </div>
  </div>
</div>

<script>
const $ = id => document.getElementById(id);
let picked = null;

$("drop").onclick = () => $("file").click();
$("file").onchange = e => pick(e.target.files[0]);
["dragover","dragenter"].forEach(ev => $("drop").addEventListener(ev, e => {
  e.preventDefault(); $("drop").classList.add("over");
}));
["dragleave","drop"].forEach(ev => $("drop").addEventListener(ev, e => {
  e.preventDefault(); $("drop").classList.remove("over");
}));
$("drop").addEventListener("drop", e => {
  if (e.dataTransfer.files.length) pick(e.dataTransfer.files[0]);
});

function pick(f){
  if(!f) return;
  picked = f;
  $("drop").innerHTML = `<b>${f.name}</b><br><span class="hint">${(f.size/1024/1024).toFixed(1)} MB — 点击更换</span>`;
  $("go").disabled = false;
  $("status").textContent = "";
}

fetch("/api/weights").then(r=>r.json()).then(j=>{
  const sel = $("weights");
  j.weights.forEach(w=>{
    const o = document.createElement("option");
    o.value = w.path; o.textContent = w.label;
    if (w.path === j.default || w.label === "B2_h1_1280") o.selected = true;
    sel.appendChild(o);
  });
  const w = sel.value;
  if (w.includes("1280")) $("imgsz").value = "1280";
  else if (w.includes("640")) $("imgsz").value = "640";
});

$("go").onclick = async () => {
  if(!picked) return;
  $("go").disabled = true;
  $("status").textContent = "上传并推理中…（视频可能需要几十秒）";
  $("status").className = "status";
  const fd = new FormData();
  fd.append("file", picked);
  fd.append("weights", $("weights").value);
  fd.append("imgsz", $("imgsz").value);
  fd.append("conf", $("conf").value);
  const t0 = performance.now();
  try{
    const r = await fetch("/api/upload", { method:"POST", body: fd });
    const j = await r.json();
    if(!j.ok){ throw new Error(j.error || "失败"); }
    render(j, (performance.now()-t0)/1000);
    $("status").textContent = "";
  }catch(e){
    $("status").className = "status err";
    $("status").textContent = "错误：" + e.message;
  }finally{
    $("go").disabled = false;
  }
};

function render(j, sec){
  $("placeholder").style.display = "none";
  $("out").style.display = "block";
  $("meta").innerHTML = `<span class="badge">${j.kind}</span>
    <span class="badge">${j.weights.split("/").slice(-3,-1).join("/")}</span>
    <span class="badge">imgsz ${j.imgsz}</span>
    <span class="badge">conf ${j.conf}</span>
    <span class="badge">${sec.toFixed(1)}s</span>`;
  if(j.kind === "image"){
    $("stat").innerHTML = `<div>当前人数<b>${j.count}</b></div>`;
    $("media").innerHTML = `<img class="result" src="${j.preview_url}?t=${Date.now()}">`;
    $("hint").textContent = "红框 = 检测到的行人，数字 = 置信度；左上角 count = 本图人数。";
  }else{
    $("stat").innerHTML = `<div>帧数<b>${j.frames}</b></div>
      <div>人数 min<b>${j.count_min}</b></div>
      <div>人数 max<b>${j.count_max}</b></div>
      <div>人数均值<b>${j.count_mean}</b></div>
      <div>耗时<b>${j.elapsed_sec}s</b></div>`;
    $("media").innerHTML = `<video class="result" controls autoplay playsinline src="${j.preview_url}?t=${Date.now()}"></video>`;
    $("hint").textContent = "红框 = 检测到的行人；左上角 count/frame = 当前帧人数与帧号（逐帧计数，不累计）。" +
      (j.codec === "h264" ? "" : "（当前浏览器可能不支持播放该编码，可下载后用本地播放器打开）");
  }
  $("out").scrollIntoView({behavior:"smooth", block:"nearest"});
}
</script>
</body>
</html>
"""


# ------------------------------------------------------------------
# main
# ------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="网页版演示：上传图片/视频 → YOLO 检测 → 显示")
    ap.add_argument("--weights", default="outputs/runs/B2_h1_1280/weights/best.pt")
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--debug", action="store_true")
    args = ap.parse_args()

    weights = str(Path(args.weights).resolve())
    if not Path(weights).exists():
        raise SystemExit(f"[FATAL] 权重不存在: {weights}")

    app = create_app(weights, args.imgsz)
    print("=" * 72)
    print("UAV 行人计数 · 网页演示")
    print("=" * 72)
    print(f"权重: {weights}")
    print(f"打开浏览器: http://{args.host}:{args.port}")
    print("Ctrl+C 退出")
    print("=" * 72)
    app.run(host=args.host, port=args.port, debug=args.debug, threaded=True)


if __name__ == "__main__":
    main()
