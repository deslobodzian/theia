# AGENTS.md — Engineering Guidelines for Theia

Standalone C++23/ObjC++23 FRC robotics vision stack (`core/`, `server/`, `adapters/`, `deploy/`, `web/`, GitHub repo `deslobodzian/theia`) built with Bazel/Bzlmod (Bazel modules `vision` / `talos_vision`, C++ namespace `vision::`).
Production target is **Apple Silicon macOS 15+** (Metal `@gpu_apriltags`, AVFoundation, IOKit UVC); Linux V4L2 (`core/capture/v4l2_source.cc`) and CPU AprilTag3 (`@apriltag`) are experimental and CI-tested.

---

## 1. Style Guides & Language Conventions

The Google Style Guides for **C++**, **Python**, **Shell**, and **TypeScript** take precedence, with these repo-specific conventions:

- **C++23 & Objective-C++23**: Compiled with `-std=c++23 -O3` and `--experimental_cc_implementation_deps` (`.bazelrc`); macOS targets `--macos_minimum_os=15.0` with `-fexperimental-library`. Keep root `MODULE.bazel` runtime dependencies strictly minimal (`apple_support`, `rules_cc`, `platforms`, `nlohmann_json`, `@gpu_apriltags`, `@apriltag`) — **zero OpenCV** and no extra C++ utility frameworks. Objective-C++ targets (`core/BUILD.bazel`, `core/capture/BUILD.bazel`, `server/BUILD.bazel`) use `objc_library` with `copts = ["-std=c++23", "-fobjc-arc"]`, `target_compatible_with = ["@platforms//os:macos"]`, and `@autoreleasepool` in callbacks/worker threads.
- **Python (`MODULE.bazel`, `deploy/`) — 3.14+ laptop/Bazel vs 3.9+ remote agent**:
  - **Bazel hermetic Python toolchain & laptop CLI (`MODULE.bazel`, `./vision`, `deploy/vision_cli.py`, `deploy/local_dev.py`)**: Target **Python 3.14+** stdlib-only (`python_version = "3.14"` / `@python_3_14` as `dev_dependency = True`; `adapters/talos/MODULE.bazel` remains aligned with sibling `../talOS`). `./vision` discovers a Python `>= 3.14` interpreter via `deploy/find_python314.sh` (`VISION_PYTHON`, `PATH`, Homebrew/local paths). AST gates in `//deploy:vision_cli_test` and `//deploy:local_dev_test` verify runtime `sys.version_info >= (3, 14)` and enforce **allowlisted stdlib imports only**, permitting idiomatic Python 3.14 features (`X | Y` unions, built-in generics, `collections.abc`, `tomllib`).
  - **Remote coprocessor agent (`deploy/vision_agent.py`)**: Kept strictly **Python 3.9+ stdlib-only** so it runs unmodified on stock macOS `/usr/bin/python3` (3.9.6) on headless Mac minis. Streamed standalone over stdin (zero third-party imports, fixed-argv `subprocess`, never shell interpolation). `//deploy:vision_agent_test` runs on system `/usr/bin/python3` and enforces **allowlisted stdlib imports only**, **no `match`**, **no `except*`**, and **no `X | Y` union type annotations**.
  - **Downstream module guard**: Public `BUILD.bazel` files must never `load()` `dev_dependency` repos (`@rules_python`, `@vision_pip`, `@googletest`, `@python_3_14`) — enforced by `//deploy:downstream_module_guard_test` (`deploy/BUILD.bazel` uses `sh_test` via `deploy/run_py314_test.sh` for CLI/local-dev tests and system `python3` for agent/guard tests; only `adapters/networktables/interop`, `adapters/talos`, and `third_party/gpu-apriltags` are excluded).
- **TypeScript / React (`web/`)**: React 19, Vite 6, Vitest 3, TypeScript 5.8 (`strict`, `noUnusedLocals`, `noUnusedParameters` in `web/tsconfig.json`), pnpm 9 / Node 22. Keep the UI **zero-CDN and fully offline-capable** (no external URLs in `web/index.html` or `web/src/`). Keep high-rate pixel/JPEG buffers outside React state in `web/src/store/visionStore.ts` with single-in-flight `ImageBitmap` decode and explicit `.close()`.
- **Shell (`./vision`)**: Use `set -euo pipefail`, `BASH_SOURCE[0]` path resolution, and double-quoted expansions.

---

## 2. No Magic Numbers & Explicit Physical Units

Avoid unlabeled numeric literals anywhere in production code (only universal `0`, `1`, `-1`, or `2` for halving/indexing are acceptable inline). Every domain value must have a descriptive constant name, explicit units, and a single source of truth.

### Naming, Units & Math Constants
- **C++**: Use `inline constexpr` (headers) or `constexpr` (`.cc` anonymous namespaces) in `kPascalCase` with explicit PascalCase unit suffixes (`Ns`, `Ms`, `S`, `M`, `Rad`, `Deg`, `Px`, `Kbps`, `Bytes`, `Mps`, `RadS`), and matching `_ns`, `_ms`, `_s`, `_m`, `_rad`, `_deg`, `_px`, `_kbps`, `_bytes`, `_mps`, `_rad_s` suffixes on `snake_case` variables, fields, and parameters. Use C++23 `std::numbers::pi` from `<numbers>` instead of local `kPi` definitions or raw `3.14159...`.
- **Python & TypeScript**: Use module-level `UPPER_SNAKE_CASE` constants with explicit unit suffixes (`_S`, `_MS`, `_PX`, `_M`, `_BYTES`, `_KBPS`).
- **Document derivation**: Add a brief comment explaining *why* a constant has its value (physical sensor limit, FRC field spec, IPv4 octet math, binary wire spec, or stability margin). Use `static_assert` for wire struct sizes and byte offsets (model: `adapters/networktables/nt4_wire.hpp`).

```cpp
// Bad: bare literals, implicit units, duplicated bounds that drift across layers.
if (age_ms > 500.0) return false;
const double lat = std::clamp(latency_offset_ms, -500.0, 500.0);
const double sigma = std::max(raw_sigma, 0.02);

// Good: named constexpr constants with explicit units and rationale.
// Maximum frame age before health, fusion, and UI mark a camera feed stale.
inline constexpr double kStaleFrameThresholdMs = 500.0;
// Symmetric manual latency calibration bound (covers <= 0.5 s transport skew).
inline constexpr double kMaxLatencyOffsetMs = 500.0;
// Minimum per-axis translation uncertainty floor for multi-tag fusion.
constexpr double kMinTranslationSigmaM = 0.02;
```

```python
# Good (deploy/): module-level UPPER_SNAKE_CASE with unit suffixes.
DEFAULT_HTTP_PORT = 5805
DEFAULT_NT4_PORT = 5810
SSH_CONNECT_TIMEOUT_S = 10
MAX_FRC_TEAM_NUMBER = 25599  # 10.TE.AM.2 IPv4 octet limit (TE <= 255, AM <= 99)
```

### Single Source of Truth (Active Drift Categories to Consolidate)
When modifying these areas, pull duplicated literals into a shared constant rather than copying numbers across config, validation, server, adapters, deploy, and UI:
- **Timing, watchdogs & backoff**: Stale-frame threshold (`kStaleFrameThresholdMs = 500.0` in `server/vision_server.cc`), camera stop/poll clamps (`20..60000 ms`), capture/NT4/WebSocket heartbeat & retry intervals (`kDeadPeerRttTimeoutNs`, `kWsHeartbeatIntervalNs`), and SSH/deploy timeouts.
- **Validation bounds & clamps**: Latency offset (`[-500, 500] ms`, drifted to `[0, 500]` in `adapters/talos/camera_node_impl.cc`), fusion disagreement limits (`core/persistence.cc` vs `server/vision_server.cc`), stream `max_fps`/`scale`/`quality`, FRC team range (`1..25599` IPv4 limit vs `0..99999`), resolution caps (`16384` vs CLI bounds), and calibration RMS thresholds (`0.35 px` Good, `kPoorCalibrationRmsThresholdPx = 0.80 px` in `core/persistence.hpp`).
- **Camera, fusion & field physics**: Fusion covariance/stddev floors and single-tag scaling (`server/fusion_engine.cc`), `GyroHistoryBuffer` age/extrapolation/drift priors (`core/gyro_history.hpp`), fallback pinhole intrinsics, exposure/gain readback tolerances, and FRC AprilTag size (`0.1651 m` = 6.5 in).
- **Wire layouts, ports & buffer caps**: `VIS2` framing (`kVis2Magic`, `kVis2HeaderBytes` in `server/stream_utils.hpp`; `VIS2_MAGIC`, `VIS2_HEADER_BYTES` in `web/src/types.ts`), `VisionObservation` byte offsets (`kVisionObservationWireBytes` + `static_assert` offsets in `adapters/networktables/nt4_wire.hpp`; `VisionObservation::kWireBytes` and hardcoded byte offsets in `deploy/wpilib_2027/VisionNt4Consumer.hpp`), BMP headers, default ports (`5805` HTTP/WS, `5810` NT4, `5173` Vite), and queue/body limits (`kMaxPendingFrames`, `kMaxHttpBodyBytes`, `4000 kbps`).

---

## 3. Ownership, Nullable References & Idiomatic C++23

- **Required non-owning inputs**: Pass by `const T&` (or by value for small trivially copyable types).
- **Contiguous views**: Prefer `std::span<const T>` and `std::string_view` over raw `(ptr, len)` pairs (e.g., binary decoders in `deploy/wpilib_2027/VisionNt4Consumer.hpp`).
- **Optional owned values**: Return and store `std::optional<T>` (e.g., `std::optional<CameraExtrinsics>`, `std::optional<gpu_apriltags::ImuPrior>`, `std::optional<Pose2d>`).
- **Optional non-owning inputs & out-parameters**: Use nullable `const T*` / `T*` with an explicit non-owning contract (e.g., `const gpu_apriltags::ImuPrior* imu = nullptr`, `std::string* error = nullptr`). **Never** use `std::optional<T*>` or `std::optional<const T*>`.
- **Ownership**: Use `std::unique_ptr<T>` for single ownership and `std::shared_ptr<T>` only for genuinely shared cross-thread lifetimes (`Frame` pixel buffers, `CameraSlot`, `PipelineStage`).

```cpp
// Idiomatic signature: required const&, contiguous view, optional non-owning input,
// and nullable out-parameter for structured error reporting.
bool DecodeAndSolve(const FieldLayout& layout, std::span<const uint8_t> packet,
                    const gpu_apriltags::ImuPrior* imu_prior,
                    Pose3d* out_pose, std::string* error = nullptr);
```

- **Time & camera identity**: All host monotonic timestamps live in `vision::steady_now_ns()` (`core/time.hpp`). Apply `CaptureMidpoint()` / `ComputeEffectiveCaptureNs()` (`core/frame.hpp`) once per frame. Key cameras strictly by `CameraConfigEntry::stable_key` (`core/persistence.hpp`), never by transient device index.

---

## 4. Conceptual Simplicity, Reuse & Modularity

- **Fix root causes**: Solve bugs at the authoritative layer (`core/`, `nt4_wire`, `persistence`) instead of patching individual callers.
- **Reuse core primitives**: Build on `FrameMailbox`, `CameraRunner`, `FieldLayout`, `GyroHistoryBuffer`, `VisionPipeline`, `FrameRecorder`, `vision::server::ResolveInputPath`, `core/persistence.hpp` JSON/atomic-save helpers (`CameraModelToJson`, `SaveToFile`), and `@gpu_apriltags//:pose` (`gpu_apriltags::` SE(3)/PnP math).
- **Stop cross-layer duplication**: Share implementations across `core/`, `server/`, `adapters/talos/`, `deploy/`, and `web/src/mock/replayTransport.ts` rather than copying distortion-model parsers, intrinsics serializers, atomic file writes, `kR_nwu_opt`, BT.601 luma conversion, PnP/LM solvers, or Mach-O/ELF inspection.
- **Prevent monolith growth**: When adding non-trivial logic to large files (`server/vision_server.cc`, `core/persistence.cc`, `core/calibration_session.cc`, `deploy/vision_agent.py`, `deploy/vision_cli.py`, `adapters/talos/camera_node_impl.cc`, `web/src/mock/replayTransport.ts`), factor cohesive helpers or sub-modules instead of expanding deep lambdas or sprawling switch/route blocks.

---

## 5. Error Handling, Concurrency & Fail-Closed Robotics Safety

- **Fail closed on broken invariants**: Never silently saturate, clamp past safety bounds, default unknown enum strings (e.g., unknown distortion models), or ignore invalid CLI flags, config fields, calibration records, or pose states. Reject explicitly via `bool Fn(..., T* out, std::string* error = nullptr)` or `std::optional<T>`; restrict exceptions (`std::invalid_argument`) to constructor/`Configure()` boundaries caught at pipeline/HTTP edges.
- **Safety-critical boundaries**: Fail closed on NT4 connection/health propagation, Match Lock enforcement, Poor/invalid calibration rejection (`FindUsableCalibration` / `kPoorCalibrationRmsThresholdPx`), replay-mode NT lockout, and atomic config/deploy rollback.
- **Numeric hygiene**: Validate `std::isfinite` on every geometry, extrinsics, pose, covariance, gyro, and parsed JSON floating-point value before use or publication.
- **Locking discipline**:
  - Never hold mutexes across blocking I/O, full-frame pixel scans/BFS loops, GPU detector rebuilds, or `Detect()`/pose solves (model: `VisionPipeline::config_mu_` in `core/detector.hpp`; snapshot config under lock before processing).
  - Preserve `VisionServer`'s strict lock hierarchy: `http_workers_mu_ -> ws_mu_ -> match_lock_gate_mu_ -> rescan_mu_ -> config_save_mu_ -> fault_mu_ -> nt4_health_mu_ -> config_mu_ -> cam->mu -> CalibrationSession::mu_` (`server/vision_server.hpp`, `core/calibration_session.hpp`).
  - Never issue IOKit EP0 UVC control transfers during periodic macOS camera enumeration (`core/capture/avfoundation_source.mm`).

---

## 6. Platform, Protocol & Module Boundaries

- **Apple Silicon primary, portable fallback**: Gate macOS-only frameworks (`AVFoundation`, `IOKit`, `ImageIO`, Metal `@gpu_apriltags`) behind `select({"@platforms//os:macos": ...})` and `implementation_deps` so Linux CI builds cleanly without macOS SDKs.
- **Strict module isolation**: Root `vision` must have **zero `talOS` dependencies** and **zero OpenCV dependencies**. `adapters/talos` (`@talos_vision`) and `third_party/gpu-apriltags` stay isolated via `.bazelignore`.
- **Wire protocol (`VIS2`)**: Live browser frame/detection streaming uses `VIS2` binary WebSocket framing (`server/stream_utils.hpp`, `web/src/types.ts`), not legacy `VIS1`. Keep C++ and TypeScript header constants and offsets synchronized.

---

## 7. Verification, CI & Hermetic Tests

### Build & Test Commands
Run via `bazel` (using `bazelisk`) and `pnpm`:

```sh
# Core, NT4 adapter, deploy CLI/agent/guards, and server (server_test runs 4 shards)
bazel test --test_output=errors //...

# Sanitizers (.bazelrc defines --config=asan and --config=tsan)
bazel test --config=asan --test_output=errors //...
bazel test --config=tsan --test_output=errors //core/... //server:server_test //adapters/networktables:nt4_adapter_test
bazel test --config=tsan --runs_per_test=20 --test_output=errors //adapters/networktables:nt4_e2e_test

# Apple Silicon Metal (routine local verification; .github/workflows/ci.yaml is manual workflow_dispatch only;
# //core:metal_backend_required_test is tagged manual so //... skips it)
bazel test --nocache_test_results --test_output=errors //... //core:metal_backend_required_test @gpu_apriltags//tests:all

# Linux / non-Metal CPU pose & reference tests
bazel test --test_output=errors @gpu_apriltags//tests:test_pose_estimator @gpu_apriltags//tests:test_cpu_reference

# Public BUILD dev-dependency guard & stock macOS Python 3.9.6 remote agent check
bazel test --test_output=errors //deploy:downstream_module_guard_test
NO_PROXY=127.0.0.1,localhost /usr/bin/python3 deploy/vision_agent_test.py

# Web UI tests, TypeScript check, and production bundle
pnpm --dir web test && pnpm --dir web build

# talOS nested sub-module (requires sibling ../talOS checkout; CI also runs //... //macro_test/... + ASan/TSan)
(cd adapters/talos && bazel test --test_output=errors //:node_test)
```

### Verification Discipline
- **Single logical concern & fail-on-base**: Keep each change focused on one concern and add regression tests in the same change. Verify every new regression test **fails without the fix** and **passes with it**.
- **Never weaken tests**: Preserve strict safety, ambiguity, finiteness, sanitizer, and invalid-input rejection assertions — never loosen assertions to turn a test green.
- **Hermetic & fast tests**: Use synthetic/in-memory fixtures — `SyntheticCameraSource`, `RenderFieldTagsGray8`, ephemeral loopback sockets (`port = 0`), `//adapters/networktables:nt4_mock_robot`, injectable clocks, and `FrameRecorder` temp directories. Use small resolutions (e.g., `640x360` or `640x480`) when testing server/NT4/pipeline wiring. Never depend on physical cameras, external network access, blind sleeps, or inflated timeouts to mask races or slowness.

---

## 8. Comments & Benchmarks

- **Concise "why" comments**: Explain non-obvious coordinate frames (WPILib NWU `+X forward, +Y left, +Z up` vs optical `+X right, +Y down, +Z forward`), physical assumptions, lock ordering, and wire contracts. Skip comments that restate the code.
- **Keep benchmarks out of code**: Put hardware timing tables, thermal/latency measurements, and reproduction commands in `BENCH.md` or commit messages — never clutter source files or `BUILD.bazel` with transient benchmark dumps.
