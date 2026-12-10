# SCT Camera — Real-Time Multi-Camera AI Analytics & Alert Platform

Real-time multi-camera video analytics system built with **Python, FastAPI, YOLO11, ByteTrack, and OpenCV** for live detection, multi-object tracking, interactive ROI/line rules, and asynchronous Telegram/Discord alerting from RTSP streams, webcams, or local videos.

![SCT Camera realtime dashboard demo](media/sct-camera-demo.gif)

[Watch High-Resolution MP4 Demo](media/sct-camera-demo.mp4)

> The demo showcases the multi-camera Live Security Wall, YOLO11 + ByteTrack tracking overlays, pose/activity classification, fall detection & escalation, ROI/line rules, asset-watch monitoring, and async alerting.

---

## Key Engineering Highlights

- **Verified GPU Throughput (RTX 3050 Laptop GPU, 1280x720, YOLO11s + Pose):**
  - **26.5 FPS** on 1 stream (35.2 ms median / 42.8 ms p95 AI latency).
  - **27.6 aggregate FPS** across 2 streams (**13.8 FPS/cam**).
  - **27.6 aggregate FPS** across 4 concurrent streams (**6.9 FPS/cam**).
- **208+ Automated Tests:** Unit and integration coverage across tracking stability, behavior rules, SQLite migrations, authentication, and FastAPI endpoints.
- **Low-Latency RTSP Architecture:** Dedicated per-camera latest-frame capture drainer (`rtsp_transport;tcp`), isolated AI analysis worker threads, and exponential-backoff auto-reconnect.
- **Browser-Based Configuration:** FastAPI dashboard with live MJPEG streams, interactive HTML5 Canvas ROI polygon & directional counting-line editors, live telemetry (`capture fps`, `stream fps`, `AI fps`, `AI ms`), and session login.
- **Async Notification & Audit Pipeline:** Non-blocking `asyncio` queue dispatching annotated JPEG snapshots to **Telegram** and **Discord** with per-target cooldown deduplication, retries, and persistent **SQLite (WAL)** storage.
- **YAML & Docker Ready:** Global and per-camera YAML configuration with environment-variable credential overrides (`SCT_CAMERA_*`) and ready-to-run Docker support.

```text
RTSP / Video / Webcam
  -> Latest-Frame Capture Thread
  -> YOLO11 Detection + ByteTrack Tracking (+ Optional CMC / Pose)
  -> Behavior Engine (Line Counting, ROI Intrusion, Loitering, Asset Watch, Fall)
  -> Async Alert Worker (Cooldown + Retry -> Telegram / Discord + SQLite WAL)
  -> FastAPI Security Console (MJPEG Live Wall + ROI/Line Editor + REST API)
```

---

## Benchmarks & Evaluation Evidence

All benchmark numbers are backed by CSV logs in [`evidence/`](evidence/README.md).

### Runtime Throughput ([`evidence/runtime_benchmark.csv`](evidence/runtime_benchmark.csv))

Measured on local 1280x720 footage with YOLO11s + Pose on an NVIDIA RTX 3050 Laptop GPU (3 runs x 15s per stream tier after 30-frame warm-up):

| Concurrent Streams | Aggregate FPS (Mean) | FPS / Camera (Mean) | AI Latency p50 | AI Latency p95 |
| ---: | ---: | ---: | ---: | ---: |
| 1 | **26.5** | **26.5** | 35.2 ms | 42.8 ms |
| 2 | **27.7** | **13.8** | 68.0 ms | 85.6 ms |
| 4 | **27.6** | **6.9** | 138.7 ms | 172.8 ms |

> Throughput measures pipeline execution speed, not detector accuracy. Multi-stream inference shares one synchronized GPU detector instance; workloads beyond 4 concurrent streams benefit from batched ONNX/TensorRT workers.

### Behavior Analytics Pilot (Experimental)

Complex behavior modules (`intrusion`, `loitering`, `suspicious_behavior`, `theft`, `line_crossing`) were evaluated on a 40-clip pilot split across two subjects (P01 v2 and P02 v3; 10 held-out test clips each: 1 positive event + 1 negative clip per behavior). Results are reported separately in [`evidence/p01_test_metrics.csv`](evidence/p01_test_metrics.csv) and [`evidence/p02_test_metrics.csv`](evidence/p02_test_metrics.csv) — see [`evidence/README.md`](evidence/README.md) for methodology, definitions of alert-level FP counts, and limitations. Experimental behavior modules should be calibrated on target site footage before security-critical use.

### Automated Test Suite

Run the suite with:

```powershell
.\.venv\Scripts\python.exe -m pytest tests -q
node tests/test_line_editor.js
```

---

## Core Capabilities

- **Detection & Tracking:** Ultralytics YOLO11 (`yolo11n/s/m`) + ByteTrack with per-camera tracker state, duplicate suppression, class smoothing, optional lost-track position re-ID, and optional sparse optical-flow camera motion compensation (CMC).
- **Interactive Zones & Lines:**
  - **Directional Counting Lines (`IN`/`OUT`)** with line-crossing alerts and live overlay counters.
  - **Polygon ROI Zones:** Configurable restricted-zone intrusion (`behavior.intrusion_zone_enabled`), loitering dwell timers with identity/time-of-day multipliers & escalation tiers, stranger-watch zones, and asset-watch / experimental theft scoring.
- **Pose & Safety Monitoring:** Optional YOLO11-Pose skeleton attachment, posture classification (`standing_still`, `walking_slow`, `running`, `sitting`, `lying`), and staged fall-detection alerts (`en` / `vi` locale support).
- **Optional Identity Module (Research Only):** InsightFace embedding matching cached per track ID (`identity.enabled: false` by default — see Third-Party Licensing below).
- **Dashboard & Security:** Signed HMAC session cookies, environment-variable auth overrides, public `/api/health` endpoint, Pydantic-validated runtime settings updates, and masked notification secrets in the settings UI.

---

## Quick Start

### Option 1: Docker (Recommended for Linux / VPS)

```bash
cp .env.example .env
# Edit .env with a strong password and session secret
docker compose up --build -d
```

Open `http://localhost:8000` (health check: `http://localhost:8000/api/health`).

To build with CUDA PyTorch wheels instead of CPU wheels:

```bash
docker compose build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu124
```

### Option 2: Local Python (Windows + CUDA or CPU)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# Install PyTorch (CUDA 12.4 example; omit --index-url for CPU)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124

# Install application dependencies
pip install -r requirements.txt
```

Start the application:

```powershell
$env:SCT_CAMERA_USERNAME="admin"
$env:SCT_CAMERA_PASSWORD="your-strong-password"
$env:SCT_CAMERA_SESSION_SECRET="replace-with-32-byte-random-secret"
python main.py
```

On first launch, `main.py` automatically creates local Git-ignored configs from `config/settings.example.yaml` and `config/camera.example.yaml`.

---

## Configuration Overview

- **Global settings:** `config/settings.yaml` (template: [`config/settings.example.yaml`](config/settings.example.yaml))
  - `locale`: `en` (default) or `vi` for alert templates.
  - `detection`: model weights (`yolo11n.pt`, `yolo11s.pt`, `yolo11m.pt`), `device` (`cuda:0` or `cpu`), `confidence`, `classes`, bbox filters.
  - `tracking`: ByteTrack thresholds, `track_buffer`, `track_grace_frames`, optional `camera_motion_compensation`.
  - `behavior`: `intrusion_zone_enabled`, `loitering_threshold_seconds`, `stranger_watch_seconds`, `asset_missing_seconds`.
  - `pipeline`: `frame_skip`, `ai_max_fps`, `processing_max_height`, `auto_apply_max_quality_profile`, reconnect settings.
  - `telegram` / `discord`: credentials, cooldown seconds, retry counts.
- **Per-camera configs:** `config/cameras/*.yaml` (template: [`config/camera.example.yaml`](config/camera.example.yaml))
  - `source`: webcam index (`0`), local video path (`videos/sample.mp4`), or RTSP URL (`rtsp://user:pass@192.168.1.100:554/stream1`).
  - `notification_channels`: `telegram`, `discord`, or both.
  - `zones` & `lines`: editable via YAML or directly through `/camera/{cam_id}`.
- **Environment overrides:** `SCT_CAMERA_USERNAME`, `SCT_CAMERA_PASSWORD`, `SCT_CAMERA_SESSION_SECRET`, `SCT_CAMERA_HOST`, `SCT_CAMERA_PORT`.

---

## REST API & Web Routes

| Endpoint | Description |
| --- | --- |
| `GET /` | Multi-camera Live Security Wall |
| `GET /camera/{cam_id}` | Single-camera stream, ROI/Line editor, recent alerts |
| `GET /settings` | Runtime configuration & notification setup |
| `GET /api/health` | Public health check (`status`, `cameras_total`, `cameras_online`, `alert_manager_running`) |
| `GET /api/stream/{cam_id}` | Live MJPEG stream (bounded concurrent slots, no intermediary buffering) |
| `GET /api/snapshot/{cam_id}` | Single JPEG frame snapshot |
| `GET/POST/DELETE /api/cameras` | Manage camera definitions & lifecycle |
| `GET/POST/DELETE /api/cameras/{cam_id}/zones` | Manage polygon ROI zones |
| `GET/POST/DELETE /api/cameras/{cam_id}/lines` | Manage directional counting lines |
| `PUT /api/settings` | Validated runtime settings update |
| `POST /api/settings/telegram/test` | Send Telegram connectivity test |
| `POST /api/settings/discord/test` | Send Discord connectivity test |
| `GET /api/alerts/{cam_id}` | Query paginated SQLite alert history |

---

## License & Third-Party Notices

- **Repository License:** `Copyright (c) 2026 Anh Tuan. All Rights Reserved.` See [`LICENSE`](LICENSE). This public repository is published for portfolio, technical review, and academic reference only; commercial use requires a separate written license.
- **Ultralytics YOLO11:** Licensed under **AGPL-3.0** by Ultralytics. Closed-source commercial deployments require either an Ultralytics Enterprise license or swapping the detector backend to a permissively licensed model (e.g., ONNX Runtime with Apache-2.0 weights).
- **InsightFace Pretrained Weights:** Code is MIT-licensed, but InsightFace pretrained models (`buffalo_l`, `buffalo_sc`) are restricted to **non-commercial research only**. Identity recognition is disabled by default (`identity.enabled: false`) and must not be deployed commercially with research weights.
