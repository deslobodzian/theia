# Theia — Headless Mac mini Deployment Runbook

Production deployment runbook for running **Theia** (standalone `vision_server` from `deslobodzian/theia`; Bazel module `vision`) on a headless Apple Silicon Mac mini (the supported production target: Metal GPU + AVFoundation + IOKit UVC) with Arducam OV9281 / UVC global-shutter USB cameras, publishing AprilTag poses over **NetworkTables 4.1** to **WPILib 2027 (SystemCore) C++23** or **RoboRIO**. Linux V4L2 capture is experimental (CI/unit-tested only; not hardware-verified on physical cameras). Primary distribution is native remote-build via `./vision deploy` (offline-capable via `--nofetch`); prebuilt release bundles are deferred.

Designed to coexist cleanly with future [`talOS`](https://github.com/deslobodzian/talOS) robot deployments on the same Mac mini: standalone vision lives strictly under `/opt/frc-vision` and uses the same competition-hardened macOS `pmset` / update / storage rules as `talOS`. Measured M4 hardware, Metal GPU, and `.app` deployment verification results are recorded in [BENCH.md](../BENCH.md).

## 1. Network & FMS Port Plan

| Service | Host / IP | Port | FMS Allowed (`5800–5810`) |
|---|---|---|---|
| Mac mini Ethernet | `10.TE.AM.11/24` (GW `10.TE.AM.1`) | — | Static IP, **Wi-Fi & Bluetooth OFF** |
| Theia Vision Dashboard & `VIS2` WS | `http://10.TE.AM.11:5805` | TCP `5805` | Yes |
| SystemCore / RoboRIO NT4.1 Server | `10.TE.AM.2` | TCP `5810` | Yes |

## 2. One-Time Manual macOS Setup (Apple-Enforced)

Complete these four clicks once on a freshly unboxed Mac mini:

1. **Setup Assistant**: create **one** standard non-root Administrator account (e.g. `outliers` or `robot`) and connect to the shop network with internet.
2. **FileVault OFF**: `System Settings > Privacy & Security > FileVault > Turn Off` (wait for decryption and reboot) so power loss / breaker trips boot straight into macOS without a password prompt.
3. **Remote Login (SSH) ON**: `System Settings > General > Sharing > Remote Login`.
4. **Auto-Login ON**: `System Settings > Users & Groups > Automatically log in as: <user>` so `~/Library/LaunchAgents/com.frc.vision.plist` runs inside an **Aqua GUI user session**.
   > Do **not** install `vision_server` as a root `LaunchDaemon` in `/Library/LaunchDaemons/` — macOS TCC blocks `AVFoundation` camera capture outside an Aqua user session.

### Laptop Prerequisites

On your Linux, WSL2, or macOS operator laptop:
- Git checkout of `theia` (`https://github.com/deslobodzian/theia.git`) with `third_party/gpu-apriltags` initialized (`git submodule update --init --recursive`)
- `python3` (3.14+, e.g. `brew install python@3.14` on macOS; override via `VISION_PYTHON`), `ssh`, and `rsync`
- `pnpm` (builds the zero-CDN `web/dist` locally; no Node.js is installed on the Mini)
- `bazel` / `bazelisk` (only needed if deploying from matching OS/arch via `--mode push`; Linux/WSL2 automatically compiles natively on the Mac mini via `--mode remote-build`)

Set your FRC team number in [deploy.toml](../deploy.toml) (`[robot] team = 5687` or `[vision_host] nt_host = "10.TE.AM.2"`) before your first deploy so NT4 publishes to your robot instead of `127.0.0.1`.

## 3. Universal Provisioning & Deployment (`./vision`)

All provisioning, building, deployment, rollback, and operations run from your Linux, WSL2, or macOS laptop via **`./vision`** (Python 3.14+ stdlib-only [deploy/vision_cli.py](vision_cli.py) + [deploy/local_dev.py](local_dev.py) on the laptop, streaming Python 3.9+ stdlib-only [deploy/vision_agent.py](vision_agent.py) over stdin to stock macOS `/usr/bin/python3` on the coprocessor), reading static host facts from [deploy.toml](../deploy.toml) (separate from live `/opt/frc-vision/config/vision_config.json`, which is **never** overwritten):

```sh
# 1. Provision over shop network with internet (preview first)
./vision provision <user>@<mini-ip> --dry-run
./vision provision <user>@<mini-ip>

# 2. Build web UI locally (no Node/pnpm needed on Mini), compile -c opt arm64
#    vision_server on the Mini, package & sign FRCVisionServer.app, enable Aqua
#    LaunchAgent, and verify live /api/state (auto-rolls back on failure):
./vision deploy <user>@<mini-ip> --enable-boot

# 3. Pit offline rebuild (no internet) & status checks:
./vision deploy <user>@<mini-ip> --nofetch
./vision status <user>@<mini-ip>
./vision check <user>@<mini-ip>
```

### What `./vision provision` does
- **Stage 0 (preflight):** Verifies macOS/arm64 and Xcode Command Line Tools (offers headless `softwareupdate` install if CLT is missing), and warns if FileVault is still enabled.
- **Stage 1 (user TTY):** Installs **only** Homebrew + Bazelisk on the Mini (no Node.js, pnpm, or JDK needed on the coprocessor). When run interactively on a TTY, `./vision` runs Stage 1 over `ssh -tt` (without piping stdin) so Homebrew's `sudo -v` prompt has a real controlling terminal.
- **Stage 2 (`sudo` hardening):** Installs your SSH public key, applies deterministic `pmset` (`autorestart 1`, `sleep 0`, `displaysleep 0`, `disksleep 0`, `powernap 0`, `standby 0`, `womp 0`, `tcpkeepalive 0`, `ttyskeepawake 1`, `lowpowermode 0`), disables automatic macOS updates (`AutomaticDownload`, `AutomaticallyInstallMacOSUpdates`, `CriticalUpdateInstall`, `SplatEnabled`, `AutomaticCheckEnabled`, `ConfigDataInstall`), disables Spotlight, Time Machine, App Nap, and CrashReporter dialogs, checks/allows `FRCVisionServer` in the macOS Application Firewall (`socketfilterfw`, cleanly deferring bundle registration on fresh pre-deploy hosts until `./vision deploy` installs `FRCVisionServer.app`), creates the isolated `0600` local `"FRC Vision Local Signer"` codesigning keychain in `~/Library/Keychains/frc-vision-signing.keychain-db` (without mutating `/Library/Keychains/System.keychain` and without shadowing custom Apple Developer ID certificates in the user's login keychain), provisions a `0600` Match Lock unlock token at `~/.config/frc-vision/unlock.token`, creates `/opt/frc-vision/{bundles,config,logs,recordings}` owned by the robot user, and checks Auto-Login & USB cameras.
- **Stage 3 (offline proof):** Syncs the `theia` checkout (with `gpu-apriltags`), warms the 20 GB-capped Bazel cache (`~/.cache/frc-vision-bazel-disk`), and verifies an offline `bazel build --nofetch -c opt //server:vision_server` succeeds.
- **Stage 4 (opt-in `--network`):** Once your laptop is on the robot subnet and `deploy.toml` holds your static `address`/`router`/`hostname`, run `./vision provision <user>@<dhcp-ip> --network --radios-off`. Verifies your laptop reaches the target subnet (set `VISION_SKIP_SUBNET_CHECK=1` to bypass on WSL2 NAT or routed setups), stores a `0600` root-owned rollback transaction in `/var/db/frc-vision` (`0700` root-owned), applies the static Ethernet IP with a 45 s detached auto-rollback timer, installs a boot-time recovery `LaunchDaemon` (`com.frc.vision.net-recover`) so a power loss inside the 45 s window still rolls back on reboot, restores DHCP even if prior mode was `unknown`, and confirms over `HostKeyAlias` via `<user_home>/.cache/frc-vision/net_ack` without `sudo`.

### What `./vision deploy` does
- **Auto-selects build mode (`--mode auto|push|remote-build`):** Compiles locally and pushes when laptop OS/arch matches the coprocessor; automatically builds natively on the Mac mini when deploying from Linux/WSL2/Intel macOS. Pass `--nofetch` in competition pits with no internet (propagated to both `bazel build --nofetch` and `pnpm install --frozen-lockfile --offline`).
- **Safety gate:** Queries `http://127.0.0.1:5805/api/state` before build, install, and restart — refuses when **Match Lock** is ON or **unsaved Web UI edits** exist in RAM (override with `--force`).
- **`.app` bundle & offline codesigning:** On macOS, packages `bundles/<id>/FRCVisionServer.app` (`CFBundleIdentifier = com.frc.vision.server`, `Info.plist`, `Resources/{web/dist,layouts}`), maintains `/opt/frc-vision/FRCVisionServer.app -> current/FRCVisionServer.app`, and signs the `.app` bundle offline with Hardened Runtime + `com.apple.security.device.camera` (never passes `--timestamp`). With `sign_identity = "auto"` in `deploy.toml` (or `./vision setup-signing`), unlocks `~/Library/Keychains/frc-vision-signing.keychain-db` via `security -i` and passes `--keychain` explicitly so macOS TCC Camera approval persists across future deploys. Custom Apple Developer ID identities are resolved from the user's login keychain without being shadowed by the local signing keychain.
- **Atomic bundles & functional verify with auto-rollback:** Installs read-only `/opt/frc-vision/bundles/<stamp>-<rev>/`, warms `--help`, swaps `current`/`previous` atomically, passes `--unlock-token-file ~/.config/frc-vision/unlock.token` and `VISION_BUNDLE_ID` in `run.sh`, rotates oversized log files (`>= 50 MiB`) safely in-place before restarting the Aqua LaunchAgent **without `sudo`**, and verifies `/api/state` (`bundle_id`, running executable `binary_sha256`, fresh PID, active camera `frames_captured > 0` & `frames_processed > 0` unless `--allow-no-camera`, and `nt4.connected` matching the configured target unless `--allow-no-nt`). If `--allow-no-nt` or `--allow-no-camera` bypasses an unready check (or `--skip-verify` / `--no-rollback` is used), `./vision deploy` clearly reports `installed_unverified` instead of claiming verified. Otherwise, if `gate-and-restart` or post-deploy verification fails, it automatically rolls back to `previous`, restarts it (unless blocked by Match Lock/safety gate), and verifies the rolled-back service comes back healthy.
- **Zero state loss:** `/opt/frc-vision/config/vision_config.json`, `/opt/frc-vision/logs/`, and `/opt/frc-vision/recordings/` are never overwritten or deleted by `deploy`, `rollback`, or `clean`. Offline remote-build and Bazel disk caches (`~/.cache/frc-vision-remote-build`, `~/.cache/frc-vision-bazel-disk`) are also preserved by default during `./vision clean` so offline `--nofetch` pit deploys keep working.

### Named Host Profiles (`--profile <name>`)
Define optional `[profiles.<name>]` sections in [deploy.toml](../deploy.toml) (for example `[profiles.comp]` and `[profiles.bench]`) to override any `[vision_host]` or `[robot]` (`team`) key per robot or bench Mac mini without editing `deploy.toml` between deploys:

```sh
./vision deploy --profile comp --nofetch
./vision status --profile bench
./vision --profile comp logs --lines 120
```

### Day-to-Day Operations
```sh
./vision deploy                     # Build & deploy (uses deploy.toml host)
./vision deploy --profile comp      # Build & deploy using [profiles.comp] from deploy.toml
./vision deploy --nofetch           # Offline pit build & deploy (Bazel --nofetch + pnpm --offline)
./vision deploy --allow-dirty       # Deploy with uncommitted local edits
./vision deploy --allow-no-nt       # Pit/bench deploy without powered robot NT4 server (reports installed_unverified)
./vision deploy --no-rollback       # Keep new bundle as installed_unverified on verify failure for inspection
./vision setup-signing              # Create/unlock local macOS codesign cert in isolated keychain
./vision rollback                   # Instant pre-gated atomic rollback to previous bundle
./vision status                     # Live service, GPU, cameras, NT4 sync, Match Lock
./vision logs --lines 120           # Read bounded tail of vision_server stdout/stderr logs
./vision logs --rotate              # Safely rotate & truncate oversized vision_server logs in-place
./vision fetch ./backup             # Backup logs + vision_config.json (+ --recordings)
./vision clean                      # Prune old bundles (preserves offline build/Bazel caches by default)
./vision clean --bundles-only       # Prune old bundles only (preserve all cache directories)
./vision clean --keep-cache         # Explicitly keep offline build/Bazel caches safe
./vision clean --include-cache      # Also remove offline build/Bazel caches (requires internet to rebuild)
```

### Unlocking Match Lock from a Pit Laptop
Deployed bundles pass `--unlock-token-file ~/.config/frc-vision/unlock.token` (`0600`, owned by the robot user) so non-loopback browsers cannot accidentally disable **Match Lock** without the token. To read the token and unlock from a pit laptop:

```sh
# 1. Read the token over SSH from your pit laptop (or locally on the Mini: cat ~/.config/frc-vision/unlock.token)
ssh <user>@<mini-ip> 'cat ~/.config/frc-vision/unlock.token'

# 2. Paste the token into the Web UI Match Lock unlock prompt at http://<mini-ip>:5805,
#    OR unlock from the terminal:
TOKEN=$(ssh <user>@<mini-ip> 'cat ~/.config/frc-vision/unlock.token')
curl -fsS -X POST "http://<mini-ip>:5805/api/config/match-lock" \
  -H 'Content-Type: application/json' \
  -d "{\"locked\":false,\"unlock_token\":\"$TOKEN\"}"
```

### First-Time Camera Permission (TCC) on macOS
When deploying `FRCVisionServer.app` for the first time (or after switching to a new signing identity such as `"FRC Vision Local Signer"`), open a screen/Screen Sharing session on the Mini **once** and click **Allow** when macOS prompts for Camera access for `FRCVisionServer` (`com.frc.vision.server`). Verify it is toggled ON under `System Settings > Privacy & Security > Camera`. Because `FRCVisionServer.app` keeps a consistent `CFBundleIdentifier` and signing identity, subsequent `./vision deploy` updates preserve the TCC grant without re-prompting.

### Troubleshooting
- **Camera `permission_denied` / dark stream after changing signing identity:** Connect to the Mini's screen/Screen Sharing and click **Allow** once for `FRCVisionServer` (or toggle it ON in `System Settings > Privacy & Security > Camera`), then restart (`launchctl kickstart -k gui/$(id -u)/com.frc.vision`). Never bypass TCC or edit TCC databases.
- **Static IP lockout or WSL2 NAT subnet error during `--network`:** If you lose connectivity after `--network`, wait 45 seconds (or power-cycle the Mini) for automatic rollback to the prior IP/DHCP configuration. On WSL2 in NAT mode where the Linux VM only sees `172.x`, verify your Windows host is on the robot subnet and run `VISION_SKIP_SUBNET_CHECK=1 ./vision provision --network`.

## 4. Pre-Match Pit Checklist

1. Open `http://10.TE.AM.11:5805` from the Driver Station.
2. Confirm every camera shows green `OK`, negotiated resolution/FPS matches requested, manual exposure readback matches on OV9281 (typically `1.5–4.0 ms`), and `calibrated_for_resolution` is green (`Good < 0.35 px` AprilGrid calibration).
3. Confirm `NT4 Connected` + `Clock Synced` + `Publishing` to `10.TE.AM.2:5810` (SystemCore / RoboRIO).
4. Confirm the active field layout and fused multi-camera disagreement `< 0.05 m`.
5. Click **Save to Mac mini** (verify `Saved`), pause video streams if desired for minimum radio usage, and flip **MATCH LOCK ON**.

## 5. WPILib 2027 (SystemCore) C++23 `SwerveDrivePoseEstimator` Consumer (NT4.1)

`vision_server` publishes atomic WPILib binary `struct:VisionObservation` (134-byte packed wire struct) topics alongside retained `/.schema/struct:*` schemas (compatible with AdvantageScope and `.wpilog`), monotonic liveness heartbeats, non-retained source-mode markers (`/vision/demo`, `/vision/replay`, `/vision/source`), field layout identity/hash topics, and gates pose publication until NT4 RTT clock synchronization completes. Legacy split topics (`pose3d`, `pose2d`, `stddevs`, `has_target`, `tag_ids`, `timestamp_us`) are retained for 1 season alongside `struct:VisionObservation`. `--replay` keeps NT4 publishing disabled by default unless `--replay-publish-nt` is explicitly passed.

### Published NT4 Topics (default prefix `/vision`)

| Topic | NT4 Type | Notes |
|---|---|---|
| `/vision/healthy` | `boolean` | Overall vision server readiness (`true` when the field layout loaded cleanly and at least one enabled, attached camera has valid extrinsics, valid pipeline stages, an active fault-free connection, and fresh frames; `false` on a failed field layout or when zero enabled, mounted cameras are live and healthy — including boot-time offline/disabled cameras and mid-run USB unplugs, driver faults, or stalled feeds) |
| `/vision/layout_error` | `string` | Empty `""` when all enabled, attached cameras and the layout are valid; diagnostic string describing a failed field layout load, zero enabled connected cameras, and/or any enabled, attached camera with invalid extrinsics or invalid pipeline stages |
| `/vision/heartbeat` | `int` | Monotonic counter advancing only when at least one enabled, connected camera with valid extrinsics, valid pipeline stages, and fresh frames succeeds on a new frame (stops if all mounted cameras wedge, fault, or drop off USB — unmounted or faulted siblings cannot keep advancing the heartbeat); robot code gates vision updates off if it fails to change within **250 ms** |
| `/vision/demo` | `boolean` | Non-retained `true` when `vision_server` is running in `--demo` synthetic mode (`false` in live/replay; cleared on disconnect and republished periodically so a departed demo server never blocks a live server) |
| `/vision/replay` | `boolean` | Non-retained `true` when `vision_server` is running in `--replay --replay-publish-nt` mode (cleared on disconnect and republished periodically) |
| `/vision/source` | `string` | Non-retained observation source tag: `"live"`, `"demo"`, or `"replay"` (cleared on disconnect and republished periodically) |
| `/vision/field_layout_name` | `string` | Retained active field layout name |
| `/vision/field_layout_version` | `string` | Retained active field layout version |
| `/vision/field_layout_hash` | `string` | Retained 16-char lowercase hex SHA-256 prefix of the canonical field layout (`FieldLayout::layout_hash_short()`) |
| `/vision/fused/observation` | `struct:VisionObservation` | Atomic 134-byte fused robot observation (`capture_time_us`, `pose_*`, `std_*`, `ambiguity`, `tag_count`, `tag_ids[8]`, `valid`, `source`). This 134-byte layout (ending with `uint8 source`) is the **first published layout**; any future incompatible layout change will publish under a new versioned struct type name (e.g., `VisionObservationV2`) rather than mutating `VisionObservation` in place. |
| `/vision/fused/timestamp_us` | `int` | Legacy (1 season): true synchronized microsecond capture timestamp for legacy split topics |
| `/vision/fused/has_target` | `boolean` | Legacy (1 season): true when ≥ 1 calibrated fresh camera contributes |
| `/vision/fused/pose3d` | `struct:Pose3d` | Legacy (1 season): fused robot pose (WPILib 2027 NWU field-center origin: +X toward Blue alliance wall, +Y left, +Z up) |
| `/vision/fused/pose2d` | `struct:Pose2d` | Legacy (1 season): planar fused robot pose |
| `/vision/fused/stddevs` | `double[]` | Legacy (1 season): `[x_std_m, y_std_m, yaw_std_rad]` |
| `/vision/fused/contributing_cameras` | `string[]` | Active camera names contributing to this pose |
| `/vision/fused/disagreement_m` | `double` | Max pairwise camera disagreement (meters) |
| `/vision/fused/disagreement_alert` | `boolean` | True when disagreement exceeds configured threshold |
| `/vision/<cam_slug>/observation` | `struct:VisionObservation` | Atomic 134-byte per-camera observation |
| `/vision/<cam_slug>/heartbeat` | `int` | Per-camera monotonic frame publish counter |
| `/vision/<cam_slug>/healthy` | `boolean` | Per-camera health (`false` on runtime USB unplug/driver fault/disconnect, stale/wedged feed, failed pipeline stages, failed field layout, or invalid camera extrinsics; runtime disconnects also immediately publish `has_target = false`, `pose_trust = "invalid"`, and `observation.valid = false`) |
| `/vision/<cam_slug>/has_target` | `boolean` | Legacy (1 season): true when this camera has a usable pose (gated `false` on invalid layout, invalid extrinsics, or high ambiguity) |
| `/vision/<cam_slug>/pose_trust` | `string` | `"multi_tag"`, `"single_tag_low_trust"`, `"high_ambiguity"`, `"uncalibrated"`, `"invalid_extrinsics"`, or `"invalid"` |
| `/vision/<cam_slug>/pose3d` | `struct:Pose3d` | Legacy (1 season): per-camera robot pose estimate |
| `/vision/<cam_slug>/stddevs` | `double[]` | Legacy (1 season): per-camera `[x_std_m, y_std_m, yaw_std_rad]` |
| `/vision/<cam_slug>/tag_ids` | `int[]` | Legacy (1 season): visible valid AprilTag IDs |

### Timestamp, Versioning & Liveness Contract (`µs -> ns` & `250 ms` Heartbeat Rule)

- `struct:VisionObservation` carries the exact `capture_time_us` synchronized to the NT4 server FPGA clock in **microseconds** (`int64`) inside the struct payload. Its 134-byte layout (ending with `uint8 source`) is the **first published layout**; any future incompatible layout change will publish under a new versioned struct type name (e.g., `VisionObservationV2`) rather than mutating `VisionObservation` in place.
- **Legacy topic timestamps (`pose3d`, `pose2d`, `stddevs`):** NT4 wire timestamps on fused topics are clamped monotonic (`max(capture_ts, prev_wire_ts)`) so `ntcore` delivers multi-camera weighted-average frames whose capture timestamp steps back slightly; therefore **legacy topic consumers (`pose3d`, `pose2d`, `stddevs`) MUST use `/vision/fused/timestamp_us` (never the NT4 entry value timestamp)**, while `struct:VisionObservation` consumers use the exact `capture_time_us` inside the struct payload.
- **Frame tearing on legacy split topics:** reading multiple legacy topics (`pose3d`, `pose2d`, `stddevs`, `has_target`, `timestamp_us`) via separate `Get()` calls can **tear across frames**; use atomic `struct:VisionObservation` (`/vision/fused/observation`) to avoid tearing.
- In WPILib 2027 (SystemCore) C++23, convert wire timestamps to nanosecond units via `obs.CaptureTimeNs()` (`capture_time_us * 1'000LL` as `wpi::units::nanosecond_t`) or `obs.CaptureTimeSec()` (`wpi::units::second_t`) before passing measurements into `wpi::math::SwerveDrivePoseEstimator`.
- Reject observations when `/vision/heartbeat` has not changed within **250 ms** (any change to a positive counter counts as alive, so mid-match `vision_server` restarts that reset `/vision/heartbeat` back to `1` recover immediately), when `capture_time_us` is older than **500 ms** or > 50 ms in the future, when `/vision/healthy` is `false`, when `/vision/demo` or `/vision/replay` is `true`, when `/vision/source` is not `"live"` (or `obs.source != ObservationSource::kLive`), or when `/vision/fused/disagreement_alert` is `true`.

### Inbound Gyro Heading Topics (Optional IMU-Constrained MegaTag2 Solves)

> **Off by default:** IMU-aided pose estimation (`nt4.use_imu_prior`) defaults to `false` so an uncalibrated, mis-zeroed, or drifted robot IMU cannot bias AprilTag pose solves. Opt in explicitly via the Setup UI (**Use robot IMU heading prior for pose estimation**), `POST /api/nt4` (`{"use_imu_prior": true}`), persisted `nt4.use_imu_prior`, or `--use-imu` only when the robot gyro heading is accurately zeroed and low-drift.

When enabled, publish either topic from robot code at 50–100 Hz (with `keepDuplicates = true` and `Flush()`):
- `/vision/gyro_rotation2d` (`struct:Rotation2d`, recommended; or custom `nt4.gyro_rotation2d_topic`) **or**
- `/vision/gyro_yaw_rad` (`double`, CCW+ radians in the active WPILib field frame; WPILib 2027 field-center origin has +X toward Blue alliance wall, +Y left, +Z up).

### WPILib 2027 C++23 Client (`clients/wpilib/` — `TheiaLib`)

Use **`TheiaLib`** ([clients/wpilib/README.md](../clients/wpilib/README.md)) as the primary header-only WPILib 2027 (SystemCore) C++23 client (`namespace theia`). It supports all standard WPILib pose estimators (`SwerveDrivePoseEstimator<N>`, `SwerveDrivePoseEstimator3d<N>`, `DifferentialDrivePoseEstimator`, `MecanumDrivePoseEstimator`), exposes per-camera diagnostics (`theia::TheiaCamera`), and is distributed as a WPILib vendordep (`TheiaLib.json`):

```cpp
#include <theia/TheiaVision.hpp>
#include <wpi/math/estimator/SwerveDrivePoseEstimator.hpp>

class VisionSubsystem {
 public:
  VisionSubsystem()
      : vision_(theia::Config{
            .table_prefix = "/vision",
            // Optional 16-char hex prefix matching `/vision/field_layout_hash`
            // (from `/api/state` field.layout_hash — NOT the full 64-char layout_sha256).
            .expected_layout_hash = "",
        }) {}

  void Periodic(wpi::math::SwerveDrivePoseEstimator<4>& pose_estimator,
                const wpi::math::Rotation2d& field_heading) {
    vision_.UpdatePoseEstimator(pose_estimator, field_heading);
  }

 private:
  theia::TheiaVision vision_;
};
```

> **Legacy single-file helper (`deploy/wpilib_2027/VisionNt4Consumer.hpp`):** [deploy/wpilib_2027/VisionNt4Consumer.hpp](wpilib_2027/VisionNt4Consumer.hpp) is kept as a legacy single-file consumer for backwards compatibility. New robot code should integrate **`TheiaLib`** from [clients/wpilib/](../clients/wpilib/) instead. Both target the published WPILib 2027 (SystemCore) C++23 `wpi::*` namespace layout and are tested in CI against the in-repo `VISION_WPILIB_2027_SHIM` plus real `pyntcore` wire bytes — double-check header paths against your installed WPILib 2027 toolchain when integrating.
