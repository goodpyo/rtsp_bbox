import os
import time
import threading
import subprocess
import json

import numpy as np
import cv2
from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from ultralytics import YOLO

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

MTX_RTSP_PUB = os.getenv("MTX_RTSP_PUB", "rtsp://mediamtx:8554").rstrip("/")
MTX_HLS_BASE = os.getenv("MTX_HLS_BASE", "http://localhost:8888").rstrip("/")
RTSP_TRANSPORT = os.getenv("RTSP_TRANSPORT", "tcp")

MAX_WIDTH = int(os.getenv("MAX_WIDTH", "960"))
DISPLAY_FPS = int(os.getenv("DISPLAY_FPS", "15"))
DETECT_FPS = int(os.getenv("DETECT_FPS", "5"))
CONF_THRES = float(os.getenv("CONF_THRES", "0.3"))
HOLD_SEC = float(os.getenv("HOLD_SEC", "0.7"))
MODEL_NAME = os.getenv("MODEL_NAME", "yolov8n.pt")

# ---- single stream controller (simple) ----
passthrough_proc = None
boxed_in_proc = None
boxed_out_proc = None
boxed_thread = None
stop_flag = False

model = YOLO(MODEL_NAME)


class StartReq(BaseModel):
    rtsp_url: str


@app.get("/", response_class=HTMLResponse)
def index():
    with open("static/index.html", "r", encoding="utf-8") as f:
        return f.read()


def _log(prefix: str, proc: subprocess.Popen):
    if proc.stderr is None:
        return
    for line in iter(proc.stderr.readline, b""):
        t = line.decode(errors="ignore").rstrip()
        if t:
            print(f"[{prefix}] {t}")


def stop_all():
    global passthrough_proc, boxed_in_proc, boxed_out_proc, boxed_thread, stop_flag
    stop_flag = True
    time.sleep(0.05)

    for p in [passthrough_proc, boxed_in_proc, boxed_out_proc]:
        if p:
            try:
                p.terminate()
            except Exception:
                pass

    passthrough_proc = None
    boxed_in_proc = None
    boxed_out_proc = None
    boxed_thread = None
    stop_flag = False


def start_passthrough(src_rtsp: str):
    global passthrough_proc
    dst = f"{MTX_RTSP_PUB}/raw"
    # pass-through (codec copy) -> RTSP publish to MediaMTX
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning",
        "-rtsp_transport", RTSP_TRANSPORT,
        "-i", src_rtsp,
        "-c", "copy",
        "-f", "rtsp",
        dst
    ]
    passthrough_proc = subprocess.Popen(cmd, stderr=subprocess.PIPE)
    threading.Thread(target=_log, args=("passthrough", passthrough_proc), daemon=True).start()


def _probe_wh(src_rtsp: str):
    # Use ffprobe to get original size, then compute scaled size keeping aspect ratio.
    p = subprocess.run(
        [
            "ffprobe",
            "-rtsp_transport", RTSP_TRANSPORT,
            "-v", "error",
            "-select_streams", "v:0",
            "-show_entries", "stream=width,height",
            "-of", "json",
            src_rtsp
        ],
        capture_output=True,
        text=True
    )
    if p.returncode != 0:
        raise RuntimeError(f"ffprobe failed\n{p.stderr}\n{p.stdout}")
    info = json.loads(p.stdout)
    s = info["streams"][0]
    ow, oh = int(s["width"]), int(s["height"])
    pw = min(MAX_WIDTH, ow)
    ph = int(oh * (pw / ow))
    # Ensure even height for yuv420p/h264
    if ph % 2 == 1:
        ph -= 1
    return pw, ph


def start_boxed(src_rtsp: str):
    global boxed_in_proc, boxed_out_proc, boxed_thread

    dst = f"{MTX_RTSP_PUB}/boxed"

    # Determine scaled dimensions
    pw, ph = _probe_wh(src_rtsp)
    frame_size = pw * ph * 3

    # 1) Input: RTSP -> raw BGR frames (scaled + fps)
    vf_in = f"scale={pw}:{ph},fps={DISPLAY_FPS}"
    in_cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning",
        "-rtsp_transport", RTSP_TRANSPORT,
        "-fflags", "nobuffer",
        "-flags", "low_delay",
        "-probesize", "32",
        "-analyzeduration", "0",
        "-i", src_rtsp,
        "-an",
        "-vf", vf_in,
        "-pix_fmt", "bgr24",
        "-f", "rawvideo",
        "pipe:1",
    ]
    boxed_in_proc = subprocess.Popen(in_cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=10**8)
    threading.Thread(target=_log, args=("boxed_in", boxed_in_proc), daemon=True).start()

    # 2) Output: raw BGR -> H264 -> RTSP publish
    out_cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "warning",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-s", f"{pw}x{ph}",
        "-r", str(DISPLAY_FPS),
        "-i", "pipe:0",
        "-an",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-tune", "zerolatency",
        "-pix_fmt", "yuv420p",
        "-f", "rtsp",
        dst
    ]
    boxed_out_proc = subprocess.Popen(out_cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    threading.Thread(target=_log, args=("boxed_out", boxed_out_proc), daemon=True).start()

    def loop():
        last_boxes = []
        last_seen = 0.0
        last_detect = 0.0
        detect_interval = 1.0 / max(1, int(DETECT_FPS))

        while not stop_flag:
            if boxed_in_proc.stdout is None:
                time.sleep(0.01)
                continue

            raw = boxed_in_proc.stdout.read(frame_size)
            if len(raw) != frame_size:
                time.sleep(0.001)
                continue

            frame = np.frombuffer(raw, np.uint8).reshape((ph, pw, 3)).copy()
            now = time.time()

            if now - last_detect >= detect_interval:
                last_detect = now
                res = model.predict(frame, classes=[0], conf=CONF_THRES, verbose=False)

                if res and res[0].boxes is not None and len(res[0].boxes) > 0:
                    xyxy = res[0].boxes.xyxy.cpu().numpy()
                    confs = res[0].boxes.conf.cpu().numpy()
                    last_boxes = [
                        (int(x1), int(y1), int(x2), int(y2), float(c))
                        for (x1, y1, x2, y2), c in zip(xyxy, confs)
                    ]
                    last_seen = now

            if last_boxes and (now - last_seen) > HOLD_SEC:
                last_boxes = []

            for x1, y1, x2, y2, c in last_boxes:
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    frame,
                    f"person {c:.2f}",
                    (x1, max(0, y1 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2,
                    cv2.LINE_AA,
                )

            if boxed_out_proc.stdin is not None:
                boxed_out_proc.stdin.write(frame.tobytes())

    boxed_thread = threading.Thread(target=loop, daemon=True)
    boxed_thread.start()


@app.post("/start")
def start(req: StartReq):
    stop_all()

    src = req.rtsp_url.strip()
    start_passthrough(src)
    start_boxed(src)

    return {
        "raw_hls": f"{MTX_HLS_BASE}/raw/index.m3u8",
        "boxed_hls": f"{MTX_HLS_BASE}/boxed/index.m3u8",
        "raw_rtsp": f"{MTX_RTSP_PUB}/raw",
        "boxed_rtsp": f"{MTX_RTSP_PUB}/boxed",
    }


@app.post("/stop")
def stop():
    stop_all()
    return {"ok": True}
