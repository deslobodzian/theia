# Headless Mac mini Robot Deployment Runbook

Production deployment guide for running `vision_server` on a headless Apple Silicon Mac mini with Arducam OV9281 (or compatible UVC global-shutter) USB cameras and a WPILib RoboRIO over NetworkTables 4.1.

## 1. Network & FMS Port Plan

| Service | Host / IP | Port | FMS Allowed (`5800–5810`) |
|---|---|---|---|
| Mac mini Ethernet | `10.TE.AM.11/24` (GW `10.TE.AM.1`) | — | Static IP, **Wi-Fi OFF** |
| Vision Dashboard & `VIS2` WS | `http://10.TE.AM.11:5805` | TCP `5805` | Yes |
| RoboRIO NT4.1 Server | `10.TE.AM.2` | TCP `5810` | Yes |

## 2. One-Time Mac mini Provisioning

```bash
./deploy/setup_mac_mini.sh --team 5687 --eth-service "Ethernet"
```

Then complete the one-time interactive macOS setup (via monitor or Screen Sharing):
1. **Disable FileVault** so power loss / breaker trips boot straight into macOS without a pre-boot password prompt.
2. **Enable Auto-Login** (`System Settings -> Users & Groups -> Automatically log in as: robot`) so `~/Library/LaunchAgents/com.frc.vision.plist` launches inside an **Aqua GUI session**.
   > Do **not** install `vision_server` as a root `LaunchDaemon` in `/Library/LaunchDaemons/` — macOS TCC blocks `AVFoundation` camera capture outside an Aqua user session.
3. **Grant Camera Permission (TCC)**: run `/opt/frc-vision/vision_server --live` once interactively and click **Allow**. Always sign rebuilds with a stable identity (`--sign`) so macOS TCC does not revoke camera access after redeploying.

## 3. Build, Sign & Deploy Release Bundle

```bash
# Build -c opt binary + local zero-CDN web/dist + 2026 field layout + plist,
# sign with your consistent identity, and rsync + kickstart LaunchAgent:
./deploy/package_and_deploy.sh \
  --sign "Developer ID Application: Your Team" \
  --host robot@10.56.87.11
```

Inspect logs on the Mac mini:
```bash
tail -f /opt/frc-vision/logs/vision_server.out.log /opt/frc-vision/logs/vision_server.err.log
```

## 4. Pre-Match Pit Checklist

1. Open `http://10.TE.AM.11:5805` from the Driver Station.
2. Confirm every camera shows green `OK`, negotiated resolution/FPS matches requested, manual exposure readback matches on OV9281 (typically `1.5–4.0 ms`), and `calibrated_for_resolution` is green (`Good < 0.35 px` AprilGrid calibration).
3. Confirm `NT4 Connected` + `Clock Synced` + `Publishing` to `10.TE.AM.2:5810`.
4. Confirm `2026 FRC Rebuilt Welded` layout is active and fused multi-camera disagreement is `< 0.05 m`.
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

      // NT4 server timestamp is already synchronized to RoboRIO FPGA microseconds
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
