# Open Work & Parked Items

Tracked follow-ups deferred out of the current push. Each item names the exact
file(s) and evidence so a later session can pick it up cold.

## Parked Performance / macOS CI

- **In-process Metal shader/PSO cache in `gpu-apriltags` (parked; local branch
  `parked/metal-shader-cache` at `6eff605` in `gpu-apriltags`, not pushed):**
  - Evidence: `third_party/gpu-apriltags/src/metal_context.mm:160-261` compiles
    both MSL 3.2 libraries (`library_fast_` and `library_safe_`) from source and
    builds all 39 compute PSOs inside every `MetalContext` constructor. On
    GitHub's hosted `macos-26-arm64` runner (job `147639109170`), each detector
    construction cost ~4.5 s (linear across `nt4_e2e_test`: 0 detectors = 0.39 s,
    1 = 4.4–6.5 s, 2 = 9.8–11.5 s, 3 = 14.9 s; `server_test` timed out at
    `DoHttp`'s 3 s socket timeout on routes that rebuilt detectors).
  - `vision`'s double-build on config import (`server/vision_server.cc:3881`
    pre-validation + `:3969` unconditional rebuild) is already fixed in commit
    `99e5cd4`.
  - Measured on Apple M4 Pro (macOS 26.3, warm OS `MTLCompilerService`,
    `gpu-apriltags @ 3618122` + `vision @ cb5d012` vs `6eff605` + `99e5cd4`):
    - Cold `TMPDIR` (no disk binary archive): `detector[0]` 87.04 ms ->
      99.51 ms; `detector[1..3]` 3.37–3.55 ms -> 0.15–0.27 ms each; 4-camera
      `VisionServer::Start()` 107.49 ms -> 98.27 ms.
    - Warm `TMPDIR` (disk binary archive present): `detector[0]` 5.71 ms ->
      5.92 ms; `detector[1..3]` 3.30–3.46 ms (total 15.82 ms) -> 0.14–0.17 ms
      (total 6.37 ms); 4-camera `VisionServer::Start()` 25.26 ms -> 16.08 ms.
  - Note: in-place `AprilTagStage` reuse on stage swap remains intentionally
    omitted unless profiling later requires it (fresh rebuild avoids stale
    buffer/threshold state).

## Open Lower-Priority Items (From Reviews)

- **Runtime USB unplug health & heartbeat reporting (`server/vision_server.cc`,
  `adapters/networktables/README.md` §5):** Runtime USB unplug currently leaves
  `/vision/healthy`, per-camera `healthy`, and `pose_trust` true (heartbeat
  stops if it was the only camera, or keeps advancing if another unmounted
  camera is running). Align runtime unplug health propagation and update the
  README §5 caveat.
- **NT4 startup-order & stickiness mutation tests (`server/vision_server.cc`,
  `adapters/networktables/nt4_adapter.cc`, `adapters/networktables/nt4_e2e_test.cc`):**
  Add focused unit/E2E mutation tests guarding `VisionServer::Start()` starting
  `nt4_adapter_` after `SyncNt4HealthLocked()` and `camera_health_sets_known_`
  stickiness across `Reconfigure()`.
- **CLI flag rejection tests (`server/vision_daemon_main.cc`):** Add test
  coverage for invalid `--width` / `--height` values (non-integer, out-of-range,
  missing argument).
- **On-disk calibration edge cases (`core/persistence.cc`, `server/vision_server.cc`):**
  - On-disk `reproj_error_px = -1.0` paired with `quality_label = "Good"` is
    currently dropped on save rather than normalized cleanly.
  - On-disk `"Poor"` calibration can still display `"Good"` in snapshot metadata
    while the camera remains uncalibrated.
- **Deploy guard & Web UI / replay mock parity (`deploy/downstream_module_guard_test.py`,
  `web/src/api/replayTransport.ts`, `web/src/components/CalibrationTab.tsx`):**
  - Harden `downstream_module_guard_test.py` runfiles glob discovery.
  - Align replay mock layout SHA-256 float formatting (`toFixed(9)` half-away-from-zero
    vs C++ `%.9f` half-to-even) or drop the hash claim in replay mock.
  - Add a `CalibrationTab` unit test covering unknown RMS (`reproj_error_px < 0`).
  - Mirror `"Poor"` / bounds rejection checks in replay mock calibration import.

## Deferred Physical Bench Verification (`outliers` Mac Mini)

Explicitly deferred by owner while moving `outliers` to the robot:
- macOS TCC camera permission Allow + persistence across redeploy.
- Printed AprilGrid calibration sweep and RMS verification.
- LED end-to-end latency measurement.
- Power-cut-during-config-save resilience test.
- 10-minute 4-camera thermal/stability soak.
