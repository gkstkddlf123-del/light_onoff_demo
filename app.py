"""
천장 조명 ON/OFF 판별 로컬 웹앱 (Flask)

 - 사진 업로드 / 스마트폰으로 바로 촬영 (같은 Wi-Fi에서 접속)
 - 영상 업로드 → 프레임별 판정 + 타임라인
 - 노트북 웹캠 실시간 판정
 - Grad-CAM 으로 판단 근거 표시, 판정 기록을 logs/predictions.csv 에 저장

실행)  python app.py --ckpt checkpoints/best.pth
       브라우저에서 http://localhost:5001
       휴대폰: python app.py --host 0.0.0.0 후 http://<노트북IP>:5001
"""
import argparse
import base64
import csv
import io
import os
import tempfile
import threading
import time
from datetime import datetime

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request
import torch
from PIL import Image, ImageOps

try:  # 아이폰 HEIC 사진 업로드 지원
    from pillow_heif import register_heif_opener
    register_heif_opener()
except ImportError:
    pass

from common import (GradCAM, cam_overlay, get_cam_layer, get_device, get_transforms,
                    load_checkpoint, predict_probs)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 300 * 1024 * 1024   # 영상 최대 300MB

STATE = {}
LOCK = threading.Lock()   # 여러 요청이 동시에 모델/Grad-CAM을 쓰지 않도록
UNCERTAIN = (0.35, 0.65)   # 이 구간이면 '불확실' 로 표시
LOG_PATH = os.path.join("logs", "predictions.csv")


def verdict(p_on):
    if UNCERTAIN[0] < p_on < UNCERTAIN[1]:
        return "uncertain"
    return "on" if p_on >= 0.5 else "off"


def to_b64(pil):
    buf = io.BytesIO()
    pil.save(buf, format="JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def log(source, location, label, p_on):
    os.makedirs("logs", exist_ok=True)
    new = not os.path.exists(LOG_PATH)
    with open(LOG_PATH, "a", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["time", "source", "location", "result", "prob_on"])
        w.writerow([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), source, location, label, f"{p_on:.4f}"])


def analyze_image(pil, with_cam=True):
    with LOCK:
        return _analyze_image(pil, with_cam)


def _analyze_image(pil, with_cam):
    net, device = STATE["net"], STATE["device"]
    p_on = float(predict_probs(net, [pil], device)[0])
    out = {"prob_on": p_on, "label": verdict(p_on)}
    if with_cam:
        x = get_transforms(False)(pil.convert("RGB")).unsqueeze(0).to(device)
        heat = STATE["cam"](x, 1 if p_on >= 0.5 else 0)
        out["cam"] = to_b64(cam_overlay(pil, heat))
    return out


@app.route("/")
def index():
    c = STATE["ckpt"]
    return render_template("index.html", model=f"{c['arch']} ({c['mode']})")


@app.post("/api/image")
def api_image():
    f = request.files.get("file")
    if not f:
        return jsonify(error="파일이 없습니다"), 400
    t0 = time.perf_counter()
    pil = ImageOps.exif_transpose(Image.open(f.stream)).convert("RGB")
    pil.thumbnail((1024, 1024))   # 폰 원본(1200만 화소)을 줄여서 처리 속도 향상
    res = analyze_image(pil)
    res["ms"] = round((time.perf_counter() - t0) * 1000)
    log("image", request.form.get("location", ""), res["label"], res["prob_on"])
    return jsonify(res)


@app.post("/api/frame")
def api_frame():
    """웹캠 프레임 (dataURL)"""
    data = request.json.get("image", "")
    pil = Image.open(io.BytesIO(base64.b64decode(data.split(",")[-1]))).convert("RGB")
    res = analyze_image(pil, with_cam=request.json.get("cam", False))
    return jsonify(res)


@app.post("/api/video")
def api_video():
    f = request.files.get("file")
    if not f:
        return jsonify(error="파일이 없습니다"), 400
    every = float(request.form.get("every_sec", 0.5))
    suffix = os.path.splitext(f.filename)[1] or ".mp4"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        f.save(tmp.name)
        path = tmp.name
    try:
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        step = max(int(round(fps * every)), 1)
        frames, times, idx = [], [], 0
        while len(frames) < 240:
            ok, fr = cap.read()
            if not ok:
                break
            if idx % step == 0:
                im = Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                im.thumbnail((640, 640))
                frames.append(im)
                times.append(round(idx / fps, 2))
            idx += 1
        cap.release()
    finally:
        os.remove(path)
    if not frames:
        return jsonify(error="영상을 읽지 못했습니다 (코덱 확인)"), 400

    probs = []
    for i in range(0, len(frames), 16):
        with LOCK:
            probs.extend(predict_probs(STATE["net"], frames[i:i + 16], STATE["device"]).tolist())
    probs = np.array(probs)
    on_ratio = float((probs >= 0.5).mean())
    mean_p = float(probs.mean())
    # 대표 프레임(가장 확신 높은 프레임)에 Grad-CAM
    k = int(np.argmax(np.abs(probs - 0.5)))
    rep = analyze_image(frames[k])
    log("video", request.form.get("location", ""), verdict(mean_p), mean_p)
    return jsonify(label=verdict(mean_p), prob_on=mean_p, on_ratio=on_ratio,
                   times=times, probs=probs.round(4).tolist(),
                   rep_time=times[k], rep_cam=rep["cam"], n_frames=len(frames))


@app.get("/api/logs")
def api_logs():
    if not os.path.exists(LOG_PATH):
        return jsonify(rows=[])
    with open(LOG_PATH, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    return jsonify(rows=rows[-20:][::-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best.pth")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=5001)  # 맥은 5000번을 AirPlay가 사용
    ap.add_argument("--device", choices=["cpu", "auto"], default="cpu",
                    help="cpu(기본) 또는 auto(GPU/MPS 자동 선택)")
    args = ap.parse_args()

    # 사진 1장씩 판정할 때는 CPU가 더 빠른 경우가 많음 (특히 인텔 맥의 MPS)
    device = get_device() if args.device == "auto" else torch.device("cpu")
    net, ckpt = load_checkpoint(args.ckpt, device)
    STATE.update(net=net, ckpt=ckpt, device=device, cam=GradCAM(net, get_cam_layer(ckpt["arch"], net)))
    print(f"모델 로드: {ckpt['arch']} ({ckpt['mode']}) on {device}")
    app.run(host=args.host, port=args.port, debug=False)


if __name__ == "__main__":
    main()
