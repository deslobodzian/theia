# Headless Mac mini Vision Deployment Runbook

Production deployment guide for running standalone `vision_server` on a headless Apple Silicon Mac mini (or Linux coprocessor) with Arducam OV9281 / UVC global-shutter USB cameras, publishing AprilTag poses over **NetworkTables 4.1** to **WPILib SystemCore** or **RoboRIO**.

Designed to coexist cleanly with future [`talOS`](https://github.com/deslobodzian/talOS) robot deployments on the same Mac mini: standalone vision lives strictly under `/opt/frc-vision` and uses the same competition-hardened macOS `pmset` / update / storage rules as `talOS`.

## 1. Network & FMS Port Plan

| Service | Host / IP | Port | FMS Allowed (`5800–5810`) |
|---|---|---|---|
| Mac mini Ethernet | `10.TE.AM.11/24` (GW `10.TE.AM.1`) | — | Static IP, **Wi-Fi & Bluetooth OFF** |
| Vision Dashboard & `VIS2` WS | `http://10.TE.AM.11:5805` | TCP `5805` | Yes |
| SystemCore / RoboRIO NT4.1 Server | `10.TE.AM.2` | TCP `5810` | Yes |

## 2. One-Time Manual macOS Setup (Apple-Enforced)

Complete these four clicks once on a freshly unboxed Mac mini:

1. **Setup Assistant**: create **one** standard non-root Administrator account (e.g. `outlies` or `robot`) and connect to the shop network with internet.
2. **FileVault OFF**: `System Settings > Privacy & Security > FileVault > Turn Off` (wait for decryption and reboot) so power loss / breaker trips boot straight into macOS without a password prompt.
3. **Remote Login (SSH) ON**: `System Settings > General > Sharing > Remote Login`.
4. **Auto-Login ON**: `System Settings > Users & Groups > Automatically log in as: <user>` so `~/Library/LaunchAgents/com.frc.vision.plist` runs inside an **Aqua GUI user session**.
   > Do **not** install `vision_server` as a root `LaunchDaemon` in `/Library/LaunchDaemons/` — macOS TCC blocks `AVFoundation` camera capture outside an Aqua user session.

## 3. Universal Provisioning & Deployment (`./vision`)

All provisioning, building, deployment, rollback, and operations run from your Linux, WSL2, or macOS laptop via **`./vision`** ([deploy/vision_cli.py](vision_cli.py) + stdlib Python 3.9+ [deploy/vision_agent.py](vision_agent.py)), reading static host facts from [deploy.toml](../deploy.toml) (separate from live `/opt/frc-vision/config/vision_config.json`, which is **never** overwritten):

```sh
# 1. Provision over shop network with internet (preview first)
./vision provision <user>@<mini-ip> --dry-run
./vision provision <user>@<mini-ip>

# 2. Build web UI locally (no Node/pnpm needed on Mini), compile -c opt arm64
#    vision_server on the Mini, install atomically, enable Aqua LaunchAgent,
#    and verify live /api/state:
./vision deploy <user>@<mini-ip> --enable-boot

# 3. Inspect live GPU backend, cameras, NT4 sync, Match Lock, and host health
./vision status <user>@<mini-ip>
./vision check <user>@<mini-ip>
```

### What `./vision provision` does
- **Stage 0 (preflight):** Verifies macOS/arm64, FileVault off, and Xcode Command Line Tools (offers headless `softwareupdate` install if CLT is missing).
- **Stage 1 (user TTY):** Installs **only** Homebrew + Bazelisk on the Mini (no Node.js, pnpm, or JDK needed on the coprocessor).
- **Stage 2 (`sudo` hardening):** Installs your SSH public key, applies deterministic `pmset` (`autorestart 1`, `sleep 0`, `displaysleep 0`, `disksleep 0`, `powernap 0`, `standby 0`, `womp 0`, `tcpkeepalive 0`, `ttyskeepawake 1`, `lowpowermode 0`), disables automatic macOS updates (including `SplatEnabled`), Spotlight, Time Machine, App Nap, and CrashReporter dialogs, creates `/opt/frc-vision/{bundles,config,logs,recordings}` owned by the robot user, and checks Auto-Login & USB cameras.
- **Stage 3 (offline proof):** Syncs `vision` (with `gpu-apriltags`), warms the 20 GB-capped Bazel cache (`~/.cache/frc-vision-bazel-disk`), and verifies an offline `bazel build --nofetch -c opt //server:vision_server` succeeds.
- **Stage 4 (opt-in `--network`):** Once your laptop is on the robot subnet and `deploy.toml` holds your static `address`/`router`/`hostname`, run `./vision provision <user>@<dhcp-ip> --network --radios-off`. Applies the static Ethernet IP with a 45 s detached auto-rollback timer and non-root confirmation over `HostKeyAlias`.

### What `./vision deploy` does
- **Auto-selects build mode (`--mode auto|push|remote-build`):** Compiles locally and pushes when laptop OS/arch matches the coprocessor; automatically builds natively on the Mac mini when deploying from Linux/WSL2/Intel macOS.
- **Safety gate:** Queries `http://127.0.0.1:5805/api/state` before build, install, and restart — refuses when **Match Lock** is ON or **unsaved Web UI edits** exist in RAM (override with `--force`).
- **Offline codesigning:** Signs `vision_server` offline (never passes `--timestamp`, which fails without internet in competition pits). Configure `sign_identity` in `deploy.toml` (e.g. a local self-signed Keychain cert or Developer ID) to preserve macOS TCC Camera approval across rebuilds without clicking **Allow** again.
- **Atomic versioned bundles:** Installs read-only `/opt/frc-vision/bundles/<stamp>-<rev>/`, warms `--help`, swaps `current`/`previous` atomically, restarts the Aqua LaunchAgent **without `sudo`**, and verifies `/api/state` live.
- **Zero state loss:** `/opt/frc-vision/config/vision_config.json`, `/opt/frc-vision/logs/`, and `/opt/frc-vision/recordings/` are never overwritten or deleted by `deploy`, `rollback`, or `clean`.

### Day-to-Day Operations
```sh
./vision deploy                     # Build & deploy (uses deploy.toml host)
./vision deploy --allow-dirty       # Deploy with uncommitted local edits
./vision rollback                   # Instant pre-gated atomic rollback to previous bundle
./vision status                     # Live service, GPU, cameras, NT4 sync, Match Lock
./vision logs --lines 120           # Read vision_server stdout/stderr logs
./vision fetch ./backup             # Backup logs + vision_config.json (+ --recordings)
./vision clean                      # Preview & prune old bundles + caches (never config/logs/recordings)
```

### First-Time Camera Permission (TCC) on macOS
After the first `./vision deploy --enable-boot`, open a screen/Screen Sharing session on the Mini once and click **Allow** if macOS prompts for Camera access for `FRCVisionServer` (`com.frc.vision.server`). Verify it is toggled ON under `System Settings > Privacy & Security > Camera`.

## 4. Pre-Match Pit Checklist

1. Open `http://10.TE.AM.11:5805` from the Driver Station.
2. Confirm every camera shows green `OK`, negotiated resolution/FPS matches requested, manual exposure readback matches on OV9281 (typically `1.5–4.0 ms`), and `calibrated_for_resolution` is green (`Good < 0.35 px` AprilGrid calibration).
3. Confirm `NT4 Connected` + `Clock Synced` + `Publishing` to `10.TE.AM.2:5810` (SystemCore / RoboRIO).
4. Confirm the active field layout and fused multi-camera disagreement `< 0.05 m`.
5. Click **Save to Mac mini** (verify `Saved`), pause video streams if desired for minimum radio usage, and flip **MATCH LOCK ON**.

## 5. WPILib Java `SwerveDrivePoseEstimator` Consumer (NT4.1)

`vision_server` publishes WPILib binary `struct:Pose3d` / `struct:Pose2d` topics along with retained `/.schema/struct:*` schemas (compatible with AdvantageScope and `.wpilog`) and gates pose publication until NT4 RTT clock synchronization completes.

### Published NT4 Topics (default prefix `/vision`)

| Topic | NT4 Type | Notes |
|---|---|---|
| `/vision/fused/has_target` | `boolean` | True when ≥ 1 calibrated fresh camera contributes |
| `/vision/fused/pose3d` | `struct:Pose3d` | Fused robot pose (WPILib NWU Blue origin) |
| `/vision/fused/pose2d` | `struct:Pose2d` | Planar fused robot pose |
| `/vision/fused/stddevs` | `double[]` | `[x_std_m, y_std_m, yaw_std_rad]` |
| `/vision/fused/contributing_cameras` | `string[]` | Active camera names contributing to this pose |
| `/vision/fused/disagreement_m` | `double` | Max pairwise camera disagreement (meters) |
| `/vision/fused/disagreement_alert` | `boolean` | True when disagreement exceeds configured threshold |
| `/vision/<cam_slug>/pose3d` | `struct:Pose3d` | Per-camera robot pose estimate |
| `/vision/<cam_slug>/stddevs` | `double[]` | Per-camera `[x_std_m, y_std_m, yaw_std_rad]` |
| `/vision/<cam_slug>/tag_ids` | `int[]` | Visible valid AprilTag IDs |

### Inbound Gyro Heading Topics (for IMU-Constrained MegaTag2 Solves)

Publish either topic from robot code at 50–100 Hz:
- `/vision/gyro_rotation2d` (`struct:Rotation2d`, recommended) **or**
- `/vision/gyro_yaw_rad` (`double`, CCW+ radians in WPILib Blue field frame).

### Copy-Paste Java Snippet

```java
package frc.robot.subsystems.vision;

import edu.wpi.first.math.VecBuilder;
import edu.wpi.first.math.estimator.SwerveDrivePoseEstimator;
import edu.wpi.first.math.geometry.Pose3d;
import edu.wpi.first.math.geometry.Rotation2d;
import edu.wpi.first.networktables.*;

public class MacMiniVisionConsumer {
  private final StructSubscriber<Pose3d> fusedPoseSub;
  private final DoubleArraySubscriber fusedStdDevsSub;
  private final BooleanSubscriber hasTargetSub;
  private final BooleanSubscriber disagreementAlertSub;
  private final StructPublisher<Rotation2d> gyroPub;
  private long lastTimestampUs = 0;

  public MacMiniVisionConsumer() {
    NetworkTable table = NetworkTableInstance.getDefault().getTable("vision");
    NetworkTable fused = table.getSubTable("fused");

    fusedPoseSub = fused.getStructTopic("pose3d", Pose3d.struct)
        .subscribe(new Pose3d(), PubSubOption.pollStorage(4));
    fusedStdDevsSub = fused.getDoubleArrayTopic("stddevs")
        .subscribe(new double[] {0.08, 0.08, 0.05});
    hasTargetSub = fused.getBooleanTopic("has_target").subscribe(false);
    disagreementAlertSub = fused.getBooleanTopic("disagreement_alert").subscribe(false);

    // Stream field-relative robot heading back to vision_server for GyroHistory IMU priors
    gyroPub = table.getStructTopic("gyro_rotation2d", Rotation2d.struct).publish();
  }

  public void periodic(SwerveDrivePoseEstimator estimator, Rotation2d fieldHeading) {
    gyroPub.set(fieldHeading);

    if (!hasTargetSub.get()) return;
    double[] stddevs = fusedStdDevsSub.get();
    boolean disagree = disagreementAlertSub.get();
    double scale = disagree ? 4.0 : 1.0;

    for (TimestampedObject<Pose3d> sample : fusedPoseSub.readQueue()) {
      if (sample.timestamp <= lastTimestampUs) continue;
      lastTimestampUs = sample.timestamp;

      // NT4 server timestamp is already synchronized to SystemCore / RoboRIO FPGA microseconds
      double fpgaTimeSeconds = sample.timestamp * 1e-6;
      double sx = stddevs.length >= 3 ? stddevs[0] * scale : 0.10;
      double sy = stddevs.length >= 3 ? stddevs[1] * scale : 0.10;
      double syaw = stddevs.length >= 3 ? stddevs[2] * scale : 0.08;

      estimator.addVisionMeasurement(
          sample.value.toPose2d(),
          fpgaTimeSeconds,
          VecBuilder.fill(sx, sy, syaw));
    }
  }
}
```
