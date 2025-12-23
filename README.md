# RTSP → (원본 / YOLO BBox) → HLS Web UI (Docker Compose)

## 실행
1) 이 폴더에서:
   docker compose up --build

2) 브라우저:
   http://localhost:8000

3) RTSP URL 입력 후 Start.

- MediaMTX RTSP: rtsp://localhost:8554/raw , rtsp://localhost:8554/boxed
- MediaMTX HLS:  http://localhost:8888/raw/index.m3u8 , http://localhost:8888/boxed/index.m3u8

## 주의
- 브라우저는 RTSP 직접 재생이 불가해서 HLS로 변환해서 봅니다.
- RTSP 주소는 Docker host(PC)에서 접근 가능해야 합니다.
