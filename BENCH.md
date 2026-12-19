# Apple Silicon M4 Hardware & Metal GPU Benchmark Record

Measured on `outliers` (`10.0.0.253`, macOS 26.5.1 arm64, Apple M4, active Aqua session) with the connected **Arducam OV9281 USB Camera** (`VID:PID 0x0c45:0x6366`, serial `"UC599"`).

---

## 1. Live OV9281 Hardware Verification (Pre-Identity Swap)

Tested against the live `vision_server` instance at `http://10.0.0.253:5805` (bundle `20261207-234801-53d66b44add0`, active Camera TCC grant prior to `.app` signing identity swap):

- **`1280x720@120 Gray8`:**
  - Sustained `120.60 fps` (`603` frames over `5.00 s`, `0` drops / `0.0%` drop rate)
  - `actual_fps = 120.98`
  - `gpu_us = 527.5 us`, `latency_ms = 1.483 ms`
- **`1280x800@120 Gray8`:**
  - `348` frames / `4.0 s` = `87.0 fps` aggregate across the post-switch settle window; post-settle rolling `actual_fps = 121.91 fps`
  - `gpu_us = 322.8 us`, `latency_ms = 1.256 ms`
  - Steady-state post-recovery: `120.41 fps`
- **Direct macOS IOKit UVC CT/PU Control Sweeps:**
  - Manual exposure (`0.5 / 2.0 / 5.0 / 8.0 ms`) and manual gain (`0 / 25 / 60 / 100`): exact readback match on `actual_controls` with `exposure_ignored = false`, `gain_ignored = false`.
- **Live `VIS2` WebSocket Stream (`ws://10.0.0.253:5805/ws`):**
  - `10` binary `VIS2` packets (`magic = 0x32534956`) + `2` JSON state/text frames received cleanly in `3.75 s`.

### Repeat Commands

```sh
# Read current /api/state and camera modes/capabilities
curl -fsS http://10.0.0.253:5805/api/state | python3 -m json.tool

# Measure sustained frames_processed / frames_dropped over a 5.00 s window (produced 603 frames / 5.00 s = 120.60 fps)
python3 - <<'PY'
import json, time, urllib.request
def snap():
    return json.loads(urllib.request.urlopen("http://10.0.0.253:5805/api/state").read())["cameras"][0]
a = snap(); time.sleep(5.0); b = snap()
print("frames_processed:", b["frames_processed"] - a["frames_processed"],
      "frames_dropped:", b["frames_dropped"] - a["frames_dropped"],
      "actual_fps:", b["actual_fps"])
PY

# Capture VIS2 binary packets (magic 0x32534956 = b"VIS2") and JSON text frames on /ws
python3 - <<'PY'
import base64, os, socket, struct, time
s = socket.create_connection(("10.0.0.253", 5805), timeout=5.0)
key = base64.b64encode(os.urandom(16)).decode()
s.sendall(f"GET /ws HTTP/1.1\r\nHost: 10.0.0.253:5805\r\nUpgrade: websocket\r\nConnection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n".encode())
buf = b""
while b"\r\n\r\n" not in buf:
    buf += s.recv(4096)
buf = buf.split(b"\r\n\r\n", 1)[1]
vis2 = text = 0; t0 = time.monotonic()
def read_exact(n):
    global buf
    while len(buf) < n:
        buf += s.recv(4096)
    out, buf = buf[:n], buf[n:]
    return out
while time.monotonic() - t0 < 3.75 and vis2 < 10:
    b0, b1 = read_exact(2)
    op = b0 & 0x0F; ln = b1 & 0x7F
    if ln == 126: ln = struct.unpack(">H", read_exact(2))[0]
    elif ln == 127: ln = struct.unpack(">Q", read_exact(8))[0]
    payload = read_exact(ln)
    if op == 2 and len(payload) >= 4 and struct.unpack("<I", payload[:4])[0] == 0x32534956: vis2 += 1
    elif op == 1: text += 1
print(f"VIS2={vis2}, text={text}, elapsed={time.monotonic()-t0:.2f}s")
PY

# Switch mode / sweep manual UVC controls (example: 1280x720@120, 2.0 ms exposure, gain 25)
curl -fsS -X POST http://10.0.0.253:5805/api/cameras/<stable_key>/config \
  -H 'Content-Type: application/json' \
  -d '{"requested_mode":{"width":1280,"height":720,"fps":120,"format":"gray8"},"controls":{"auto_exposure":false,"exposure_ms":2.0,"auto_gain":false,"gain":25}}'
```

---

## 2. Native Apple Silicon Metal GPU Benchmarks (`third_party/gpu-apriltags/benchmarks`)

Run natively on `outliers` (arm64, `-c opt`):

### `metal_roi_auto_dec2.0`

| Resolution | Sparse / Dense / Challenging Median Wall (ms) | GPU Time (ms) | Recall | FP | Corner RMS (px) | Speedup vs 1T CPU |
|---|---|---|---|---|---|---|
| `640x480` | `0.48 / 0.55 / 0.51` | `0.26 / 0.32 / 0.28` | `100.0%` | `0` | `0.032 / 0.033 / 0.088` | `5.69x / 3.88x / 7.19x` |
| `1280x720` | `0.72 / 0.92 / 0.82` | `0.41 / 0.64 / 0.51` | `100.0%` | `0` | `0.030 / 0.033 / 0.098` | `11.80x / 8.16x / 16.79x` |
| `1920x1080` | `1.13 / 1.27 / 1.06` | `0.83 / 0.96 / 0.76` | `100.0%` | `0` | `0.014 / 0.030 / 0.096` | — |
| `3840x2160` | `2.27 / 2.53 / 1.89` | `1.94 / 2.22 / 1.58` | `100.0%` | `0` | — | — |

### Additional `1280x720` Modes (`dec2.0`)

- **`metal_roi_off_dec2.0` (`1280x720`):** `0.97 / 0.99 / 1.17 ms` median wall (`1027.0 / 1007.4 / 856.1` FPS), `100.0%` recall, `0` FP.
- **`metal_temporal_dec2.0` (`1280x720`):** `0.60 ms` median (`1653.8` FPS), `100.0%` recall, `0` FP, `0.027 px` RMS.
- **`metal_async_auto_dec2.0` (depth=3, `1280x720`):** `0.35 ms/frame` (`2849.6` sustained FPS) sparse / `0.53 ms/frame` (`1873.9` FPS) dense.

### Repeat Commands

```sh
bazel run -c opt @gpu_apriltags//benchmarks:bench_gpu_apriltag
bazel run -c opt @gpu_apriltags//benchmarks:bench_realworld
```

---

## 3. Native Arm64 Bazel Suite & Isolated M4 Metal `--demo`

- **Root + `@gpu_apriltags` test suite (`outliers` arm64):**
  - `bazel test //... @gpu_apriltags//:test_pose_estimator @gpu_apriltags//:test_realworld --nocache_test_results`: **`9/9 PASSED`** in `7.90s`.
- **Isolated `--demo` + NT4.1 loopback (`vision_server --demo --port 5815` + `nt4_mock_robot --port 5819 --clock-offset-us 75000`):**
  - `3` demo cameras active on `gpu-metal-dense` (`283.6 / 310.0 / 425.8 us` GPU, `0.870 / 0.995 / 1.213 ms` pipeline latency)
  - `fusion.valid = true` (`x_std = 0.015 m, y_std = 0.015 m`)
  - `nt4.clock_synced = true` (`server_offset_us = 75031`), `frames_published = 14`
  - HTTP `/` returned `200`, `VIS2` WebSocket + heartbeat streaming verified, `roll_deg = 180` extrinsics config update verified.

### Repeat Commands

```sh
bazel test //... @gpu_apriltags//:test_pose_estimator @gpu_apriltags//:test_realworld --nocache_test_results

# In separate terminals on the Mac mini:
bazel run -c opt //adapters/networktables:nt4_mock_robot -- --port 5819 --clock-offset-us 75000
bazel run -c opt //server:vision_server -- --demo --port 5815 --nt-host 127.0.0.1 --nt-port 5819
```

---

## 4. Final `.app` Bundle & Signing Deployment on `outliers`

- **Deployed bundle:** `20261208-032401-53d66b44add0`
- **Bundle path & symlink:** `/opt/frc-vision/FRCVisionServer.app -> current/FRCVisionServer.app`
- **Signing identity & verification:**
  - `Identifier=com.frc.vision.server`
  - `Authority=FRC Vision Local Signer`
  - `flags=0x10000(runtime)`
  - `com.apple.security.device.camera=true`
  - `codesign --verify --deep --strict` valid on disk
- **Runtime state:** LaunchAgent running (`pid=6474`, `binary_sha256=620b217dd5a576209191d62bafeabb9f8fc6ed5165188685a5900bf2501047a2`).
- **TCC status:** Prior deploy ran with `--allow-no-camera --force --allow-dirty` before the single initial user **Allow** click at the screen on `outliers` for the new `"FRC Vision Local Signer"` `.app` identity (`com.frc.vision.server`). Camera frame capture (`frames_captured > 0`, `frames_processed > 0`) under the new signing identity awaits that one-time TCC Allow click, after which future deploys persist Camera TCC without re-prompting.

### Repeat Commands

```sh
./vision setup-signing outliers
./vision deploy outliers --allow-dirty --force --allow-no-camera --allow-no-nt
ssh outliers 'codesign --verify --deep --strict --verbose=2 /opt/frc-vision/FRCVisionServer.app && codesign -d --entitlements :- /opt/frc-vision/FRCVisionServer.app'
./vision status outliers
```

---

## 5. End-to-End Performance Overhaul Benchmark (2026-12-19, `perf/2027-upgrades`)

Measured natively on **Apple M3 Max** (`macOS 15.7.4` arm64, `-c opt` build) with **zero-copy 16 KiB page-aligned `FrameMailbox` → Metal `ImageView::backing_bytes`**, **Stage 6.5 photometric interior enabled by default (`refine_photometric_interior = true`)**, **event-driven `WakeFusionLoopForFrame()`**, **NT4-first callback ordering**, and **`nt4_mock_robot` (`--clock-offset-us 125000`)** over a 5-second steady-state window at `1280x720@120fps`:

### 2-Camera `1280x720@120fps` + NT4.1 Loopback (`--demo --demo-cameras 2`)
- **Cameras (`gpu-metal-dense`, Stage 6.5 ON, `0` drops):**
  - `front-left`: `118.1 fps`, `1.482 ms` GPU, `2.24 ms` pipeline proc
  - `front-right`: `82.4 fps` *(synthetic 3D PBR field renderer sharing GPU)*, `1.337 ms` GPU, `1.85 ms` pipeline proc
- **Event-Driven Multi-Camera Fusion & NT4:**
  - **`fusion_hz = 199.2 Hz`** (up from legacy `33 Hz` 30 ms timer cap)
  - **`fusion_compute_us = 211 µs`**
  - **`capture_to_fusion_ms = 12.78 ms`** (includes synthetic frame render + exposure midpoint)
  - `nt4.clock_synced = true` (`server_offset_us = 125005` vs `125000` injected), `1526` frames published in 5 s
- **Process Resources:** `195.6%` CPU (of 14 cores), `42.2 MB` RSS.

### 4-Camera `1280x720@120fps` + NT4.1 Loopback (`--demo --demo-cameras 4`)
- **Cameras (`gpu-metal-dense`, Stage 6.5 ON, `0` drops):**
  - `front-left`: `118.6 fps`, `0.979 ms` GPU, `1.51 ms` pipeline proc
  - `front-right`: `80.8 fps`, `0.885 ms` GPU, `1.40 ms` pipeline proc
  - `rear-left`: `108.1 fps`, `1.054 ms` GPU, `1.50 ms` pipeline proc
  - `rear-right`: `119.5 fps`, `0.842 ms` GPU, `1.50 ms` pipeline proc
- **Event-Driven Multi-Camera Fusion & NT4:**
  - **`fusion_hz = 418.5 Hz`** (**12.7×** higher than legacy `33 Hz` cap)
  - **`fusion_compute_us = 401 µs`**
  - **`capture_to_fusion_ms = 12.57 ms`**
  - `nt4.clock_synced = true` (`server_offset_us = 125002`), `3234` frames published in 5 s
- **Process Resources:** `392.7%` CPU (of 14 cores), `54.0 MB` RSS.

### Repeat Commands

```sh
bazel build -c opt //server:vision_server //adapters/networktables:nt4_mock_robot
bazel-bin/adapters/networktables/nt4_mock_robot --port 5819 --clock-offset-us 125000 &
bazel-bin/server/vision_server --demo --demo-cameras 4 --width 1280 --height 720 --fps 120 --port 5815 --nt-host 127.0.0.1 --nt-port 5819
```
