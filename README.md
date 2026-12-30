# Theia

**Theia** is the standalone, reusable C++23 FRC robotics vision stack (GitHub repo [`deslobodzian/theia`](https://github.com/deslobodzian/theia); Bazel modules `vision` / `talos_vision`, C++ namespace `vision::`, paired with [`talOS`](https://github.com/deslobodzian/talOS)). Powered by [`gpu-apriltags`](https://github.com/deslobodzian/gpu-apriltags) (Apple Silicon Metal + FP64 pose engine), it provides native camera capture (**macOS Apple Silicon AVFoundation + IOKit UVC** as the supported production target; **Linux V4L2 is experimental** — CI/unit-tested only and not hardware-verified on physical cameras), a modular swappable pipeline stage & ML inference backend API, **NetworkTables 4.1** (with a WPILib 2027 SystemCore C++23 consumer helper) and **`talOS`** communication adapters, and a modern live Web UI.

## Architecture

```text
gpu-apriltags (submodule: Metal GPU detector + zero-dep C++20 FP64 pose engine)
      ▲
      │
   theia/ (Bazel module vision; zero talOS deps at root! builds in seconds with zero OpenCV)
   ├── core/              Frame, FrameMailbox, V4L2/AVF/Synthetic capture,
   │                      VisionPipeline (GPU Metal + CPU AprilTag3 fallback +
   │                      extensible custom object detector hooks), WPILib field
   │                      layouts, 3D tag rasterizer, v2 frame recorder
   ├── adapters/
   │   ├── networktables/ Pure C++20 WPILib NT4.1 client (struct:Pose3d/Pose2d,
   │   │                  RTT clock sync, inbound gyro yaw -> MegaTag2 IMU MAP)
   │   └── talos/         Nested Bzlmod sub-module (@talos_vision): reusable
   │                      talos::Node camera node + Starlark macro (invisible
   │                      to non-talOS consumers via .bazelignore)
   ├── server/            Embedded HTTP/1.1 + WebSocket server (synchronized
   │                      VIS2 binary frame + detection streaming + REST API)
   └── web/               Modern React + TypeScript + Vite live detection console
```

## Quick Start

### 1. Clone

Both `deslobodzian/theia` and its `third_party/gpu-apriltags` submodule are public repositories:

```sh
git clone --recurse-submodules https://github.com/deslobodzian/theia.git
```

### 2. Build & Test Core, NetworkTables 4.1, and Server

```sh
bazel test //...
```

### 3. Launch the Live Detection Console Locally (`./vision` or `bazel run`)

For the fastest local loop, use `./vision dev` (fastbuild C++ + Vite HMR UI on `:5173`, with optional `--mock-nt`) or `./vision run` (`-c opt` C++ + built `web/dist` on `:5805`):

```sh
./vision dev                      # Synthetic demo rig + Vite HMR UI (http://localhost:5173)
./vision dev --mock-nt            # Also launch local mock NT4 robot server (:5810)
./vision run                      # Production-like -c opt server + built web/dist (http://localhost:5805)
```

#### Closed-Loop Robot Simulation (`./vision run --sim`)

To run Theia's synthetic multi-camera rig driven by your WPILib desktop robot simulator's live ground-truth pose over NetworkTables 4.1 (real AprilTag rasterization, GPU/CPU detection, PnP/fusion, and NT4 observations back to the robot):

```sh
./vision run --sim                                         # Connect to local WPILib sim (127.0.0.1:5810)
./vision dev --sim --sim-cameras 2                         # Fastbuild + Vite HMR UI with 2 synthetic cameras
./vision run --sim --sim-pose-topic /SmartDashboard/Pose   # Subscribe to a custom struct:Pose3d/Pose2d topic
```

- Automatically loads the default field layout (`core/data/2026-rebuilt-welded.json`, override with `--layout`) and connects NT4 to `127.0.0.1:5810` (override with `--nt-host`, `--nt-port`, or `--nt-team`).
- Subscribes to `/vision/sim/robot_pose` by default (`struct:Pose3d` or `struct:Pose2d`, matching `theia::TheiaVision::PublishSimRobotPose(...)` in `clients/wpilib/`). In robot simulation code, publish your simulated drivetrain pose in `SimulationPeriodic()` (and enable `allow_demo_source = true` only while simulating so live matches remain fail-closed).

Or build the Web UI and launch `vision_server` directly via Bazel:

```sh
(cd web && pnpm install && pnpm build)
bazel run //server:vision_server -- --demo --port 5805 --web-dir "$PWD/web/dist"
# Open http://localhost:5805
```

To open a physical camera and stream poses to an FRC RoboRIO via NetworkTables 4.1:

```sh
bazel run //server:vision_server -- \
  --camera /dev/video0 \
  --layout "$PWD/core/data/2026-rebuilt-welded.json" \
  --nt-team 5687 \
  --port 5805 \
  --web-dir "$PWD/web/dist"
```

### 4. Standalone Mac mini / Coprocessor Deployment (`./vision`)

To run `vision_server` standalone on a Mac mini (publishing over NetworkTables 4.1 to WPILib 2027 SystemCore or RoboRIO). Primary distribution is native remote-build via `./vision deploy` (builds `web/dist` locally and compiles `-c opt` `arm64` `vision_server` natively on the Mac mini, offline-capable in the pit via `--nofetch`; prebuilt release bundles are intentionally deferred):

```sh
./vision provision <user>@<mini-ip>            # Harden Mac mini, SSH key, Bazelisk, offline build proof
./vision deploy <user>@<mini-ip> --enable-boot # Build web UI + arm64 vision_server, install atomically, verify
./vision status <user>@<mini-ip>               # Live GPU, cameras, NT4 sync, Match Lock, host checks
```

Configure static team/IP/signing facts once in `deploy.toml`. Full runbook: [deploy/README_ROBOT_DEPLOY.md](deploy/README_ROBOT_DEPLOY.md).

### 5. Using in a `talOS` Robot Repo (`2027-robot`, `2025-talos-robot`)

Add `theia` (`https://github.com/deslobodzian/theia.git`) as a submodule (e.g., at `theia/` or `vision/`), then wire the root overrides in `MODULE.bazel` (the Bazel module names remain `vision` and `talos_vision`, and the C++ namespace remains `vision::`):

```starlark
bazel_dep(name = "talos", version = "0.1.0")
local_path_override(module_name = "talos", path = "talos")

bazel_dep(name = "vision", version = "0.1.0")
local_path_override(module_name = "vision", path = "theia")

bazel_dep(name = "talos_vision", version = "0.1.0")
local_path_override(module_name = "talos_vision", path = "theia/adapters/talos")

bazel_dep(name = "gpu_apriltags", version = "0.1.0")
local_path_override(module_name = "gpu_apriltags", path = "theia/third_party/gpu-apriltags")
```

#### Prebuilt Web UI & Native Binaries (Default for Students)

GitHub Actions ([.github/workflows/publish-theia.yml](.github/workflows/publish-theia.yml)) automatically publishes prebuilt artifacts to public GitHub Releases on pushes to `main` (and via manual `workflow_dispatch`):

- **`theia-web` Release (`theia-web-<sha256>.tar.gz`)**: Vite frontend stamped by `web/stamp.py` (rebuilt only on `web/**` changes). `robot sim` and `robot deploy` compute the local `web/` SHA-256 and fetch/verify it into `~/.cache/talos-web/theia/<sha256>/` automatically (zero Node/pnpm required).
- **Per-commit `theia-talos-<commit>` Releases (`theia-talos-<commit>-{darwin-arm64,linux-x86_64,windows-x86_64}.tar.gz`)**: `-O3`/`-O2` native `theia` and `vision` talOS server binaries, published atomically as one release per commit **only after all 3 platform builds succeed** (with a ready-to-paste `theia_prebuilt(...)` snippet in the release notes). Robot repos pin `commit` + the 3 platform SHA-256 digests in `MODULE.bazel` so students skip compiling ~208 `@vision` / `@gpu_apriltags` / Metal targets locally.

To roll a new Theia release out to robot repos:
1. Push your changes to `deslobodzian/theia` `main` (or trigger `Publish Theia Prebuilt Bundles` via Actions) and wait for `release-binaries` to publish the `theia-talos-<commit>` release.
2. Copy the `theia_prebuilt(...)` snippet from the release notes into the robot repo's `MODULE.bazel` (and update the `theia/` or `vision/` submodule commit if `web/` or shared headers changed).

#### Developing Theia Locally Against a Robot Repo

You don't need to publish a release to test local Theia edits in a robot repo. Toggle the source build flag and override the 3 Bazel modules from the robot repo directory:

```sh
# 2027-robot (sub-target //main_processor/theia:from_source):
bazel run \
  --//main_processor/theia:from_source \
  --override_module=vision=/path/to/theia \
  --override_module=talos_vision=/path/to/theia/adapters/talos \
  --override_module=gpu_apriltags=/path/to/theia/third_party/gpu-apriltags \
  //:sim -- --start-studio-bridge

# 2025-talos-robot (sub-target //main_processor/vision:from_source):
bazel run \
  --//main_processor/vision:from_source \
  --override_module=vision=/path/to/theia \
  --override_module=talos_vision=/path/to/theia/adapters/talos \
  --override_module=gpu_apriltags=/path/to/theia/third_party/gpu-apriltags \
  //:sim -- --start-studio-bridge
```

For local `web/` edits, any uncommitted change produces an unpublished SHA-256 stamp so `robot sim` automatically falls back to `pnpm build` (or run `(cd web && pnpm build)` / set `TALOS_NO_PREBUILT_WEB=1`).

Test the `talOS` adapter standalone (expects a sibling `../talOS` checkout):

```sh
(cd adapters/talos && bazel test //:node_test)
```

## Platform Support & License

- **Production target:** macOS 15+ on Apple Silicon (Metal GPU AprilTag detector, AVFoundation camera capture, IOKit UVC manual exposure/gain readback, `.app` bundle + Aqua LaunchAgent).
- **Experimental target:** Linux V4L2 capture (`core/capture/v4l2_source.cc`) is built and unit/mock-tested in CI, but has **not** been hardware-verified on a physical USB camera.
- **License:** Theia (`deslobodzian/theia`, Bazel module `vision`) is licensed under the [MIT License](LICENSE). See `third_party/gpu-apriltags/LICENSE` for the `third_party/gpu-apriltags` submodule license.

## CI & Local macOS Verification

- **Release publishing (`.github/workflows/publish-theia.yml`):** runs automatically on pushes to `main` touching `core/`, `server/`, `adapters/`, `web/`, `third_party/`, `MODULE.bazel`, or `BUILD.bazel` (and via manual `workflow_dispatch`), publishing SHA-256-verified `theia-web` and atomic per-commit `theia-talos-<commit>` (`darwin-arm64`, `linux-x86_64`, `windows-x86_64`) GitHub Releases.
- **Full CI (`.github/workflows/ci.yaml`, manual `workflow_dispatch`):** runs `linux` (plain, `gpu-apriltags` CPU tests, ASan/UBSan, TSan, and 20x TSan `nt4_e2e_test`), `web` (`pnpm test` + `pnpm build`), `talos-adapter` (plain + ASan + TSan against pinned `TALOS_REF`, overridable via repository variables `TALOS_REPO` / `TALOS_REF`), plus `macos` and self-hosted `macos-metal`.
- **Local macOS & Metal verification:** routine Apple Silicon Metal verification runs locally (`bazel test --nocache_test_results //... //core:metal_backend_required_test @gpu_apriltags//tests:all`), with the tested commit hash, host, command, and result recorded on each push/PR.
