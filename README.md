# vision

Standalone, reusable C++23 robotics vision stack powered by [`gpu-apriltags`](https://github.com/deslobodzian/gpu-apriltags) (Apple Silicon Metal + FP64 pose engine), with native camera capture (**macOS Apple Silicon AVFoundation + IOKit UVC** as the supported production target; **Linux V4L2 is experimental** — CI/unit-tested only and not hardware-verified on physical cameras), a modular swappable pipeline stage & ML inference backend API, **NetworkTables 4.1** (with a WPILib 2027 SystemCore C++23 consumer helper) and **`talOS`** communication adapters, and a modern live Web UI.

## Architecture

```text
gpu-apriltags (submodule: Metal GPU detector + zero-dep C++20 FP64 pose engine)
      ▲
      │
   vision/ (zero talOS deps at root! builds in seconds with zero OpenCV)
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
   │                      VIS1 binary frame + detection streaming + REST API)
   └── web/               Modern React + TypeScript + Vite live detection console
```

## Quick Start

### 1. Clone (requires access to private `gpu-apriltags` submodule)

> **`gpu-apriltags` is currently a private repository.** A plain `git clone --recurse-submodules` will fail unless your GitHub account/SSH key or token has read access to `deslobodzian/gpu-apriltags`.

```sh
git clone --recurse-submodules https://github.com/deslobodzian/vision.git
```

### 2. Build & Test Core, NetworkTables 4.1, and Server

```sh
bazel test //...
```

### 3. Build the Web UI & Launch Live Detection Console (Demo Mode)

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

### 5. Using in a `talOS` Robot Repo (e.g., `2026-robot`)

Add `vision` as a submodule, then wire the root overrides in `MODULE.bazel`:

```starlark
bazel_dep(name = "talos", version = "0.1.0")
local_path_override(module_name = "talos", path = "talos")

bazel_dep(name = "vision", version = "0.1.0")
local_path_override(module_name = "vision", path = "vision")

bazel_dep(name = "talos_vision", version = "0.1.0")
local_path_override(module_name = "talos_vision", path = "vision/adapters/talos")

bazel_dep(name = "gpu_apriltags", version = "0.1.0")
local_path_override(module_name = "gpu_apriltags", path = "vision/third_party/gpu-apriltags")
```

Declare camera nodes in `main_processor/vision/BUILD`:

```starlark
load("@talos_vision//:vision_node.bzl", "talos_vision_cameras")

talos_vision_cameras(
    name = "messages",
    cameras = ["front_left_camera", "front_right_camera"],
)
```

Test the `talOS` adapter standalone (expects a sibling `../talOS` checkout):

```sh
(cd adapters/talos && bazel test //:node_test)
```

## Platform Support & License

- **Production target:** macOS 15+ on Apple Silicon (Metal GPU AprilTag detector, AVFoundation camera capture, IOKit UVC manual exposure/gain readback, `.app` bundle + Aqua LaunchAgent).
- **Experimental target:** Linux V4L2 capture (`core/capture/v4l2_camera_source.cc`) is built and unit/mock-tested in CI, but has **not** been hardware-verified on a physical USB camera.
- **License:** `vision` is licensed under the [MIT License](LICENSE). Its `third_party/gpu-apriltags` submodule is currently **private / All Rights Reserved** (see `third_party/gpu-apriltags/LICENSE`).

## CI & Local macOS Verification

- **Automatic GitHub Actions CI (`.github/workflows/ci.yaml`):** runs `linux` (plain, `gpu-apriltags` CPU tests, ASan/UBSan, TSan, and 20x TSan `nt4_e2e_test`), `web` (`pnpm test` + `pnpm build`), and `talos-adapter` (plain + ASan + TSan against pinned `TALOS_REF`, overridable via repository variables `TALOS_REPO` / `TALOS_REF`).
- **macOS & Metal verification:** `macos` and `macos-metal` remain defined in `.github/workflows/ci.yaml` under manual `workflow_dispatch` only. Routine macOS/Metal verification runs locally on an Apple Silicon Mac (`bazel test --nocache_test_results //... //core:metal_backend_required_test @gpu_apriltags//tests:all`), with the tested commit hash, host, command, and result recorded on each push/PR.
- **Private submodule token:** In GitHub repo/org secrets, add a fine-grained PAT (or GitHub App token) named `SUBMODULE_READ_TOKEN` with **`Contents: Read`** on `deslobodzian/gpu-apriltags` (and `vision`/`talOS` if private). `.github/workflows/ci.yaml` checks that `SUBMODULE_READ_TOKEN` is non-empty before `actions/checkout` and fails immediately if missing.
