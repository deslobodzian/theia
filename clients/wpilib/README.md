# TheiaLib — WPILib 2027 C++23 Vision Client

Header-only C++23 client library (`namespace theia`) for consuming AprilTag robot pose estimates and camera diagnostics from a **Theia** vision coprocessor over **NetworkTables 4.1** on **WPILib 2027 (SystemCore)**.

- **Zero dependencies** beyond C++23 standard library + WPILib 2027 (`ntcore`, `wpimath`, `wpiunits`, `wpiutil`).
- **Fail-closed safety gates** built in for competition robots: heartbeat watchdog with mid-match server restart recovery, retained-health crash guard, multi-camera disagreement lockout, optional field layout SHA-256 hash lock, demo/replay source lockout, timestamp age/skew bounds, airborne Z-height gate, single-tag IPPE ambiguity gate, and stddev floors.
- **Drivetrain-agnostic `UpdatePoseEstimator(...)`**: works out of the box with `wpi::math::SwerveDrivePoseEstimator<N>`, `wpi::math::SwerveDrivePoseEstimator3d<N>`, `wpi::math::DifferentialDrivePoseEstimator`, `wpi::math::MecanumDrivePoseEstimator`, or any custom estimator exposing `AddVisionMeasurement(...)`.

---

## Quick Start

Install via WPILib Vendor Libraries using the `TheiaLib.json` URL from `deslobodzian/theia-vendordep` (see `packaging/PUBLISHING.md`), then include `<theia/TheiaVision.hpp>`:

```cpp
#include <theia/TheiaVision.hpp>
#include <wpi/math/estimator/SwerveDrivePoseEstimator.hpp>

class DriveSubsystem {
 public:
  DriveSubsystem(/* ... */)
      : vision_(theia::Config{
            .table_prefix = "/vision",
            .expected_layout_hash = "0123456789abcdef",  // optional 16-char hash
        }),
        front_left_cam_(vision_.GetCamera("Front Left")) {}

  void Periodic() {
    // 1. Update odometry as usual ...
    // 2. Send gyro heading + robot-relative chassis velocities (for SE(2)
    //    multi-camera shutter-skew compensation) and fuse all safe vision poses.
    //    (You can also omit the third argument if only sending gyro heading.)
    vision_.UpdatePoseEstimator(pose_estimator_, gyro_.GetRotation2d(),
                                GetRobotRelativeChassisVelocities());

    // Optional pit diagnostics:
    const theia::SystemStatus status = vision_.GetStatus();
    if (!status.healthy) {
      // Inspect status.connected, status.disagreement_alert,
      // status.layout_matches_expected, and
      // theia::RejectionReasonToString(status.last_rejection_reason)
    }
  }

 private:
  wpi::math::SwerveDrivePoseEstimator<4> pose_estimator_;
  theia::TheiaVision vision_;
  theia::TheiaCamera front_left_cam_;
};
```

For a full example including closed-loop simulation (`PublishSimRobotPose`) and per-camera telemetry, see `examples/SwerveVisionSubsystem.hpp`.

---

## Headers (`include/theia/`)

| Header | Contents |
| --- | --- |
| `<theia/Version.hpp>` | Semantic version (`kVersionMajor`, `kVersionMinor`, `kVersionPatch`, `kVersionString`) and `kWireProtocolVersion`. |
| `<theia/WireCodec.hpp>` | Endian-safe little-endian binary helpers, `NormalizeTablePrefix`, and `SanitizeTopicSegment`. |
| `<theia/VisionObservation.hpp>` | 134-byte packed `theia::VisionObservation` wire struct, `theia::ObservationSource`, conversion helpers (`ToPose3d()`, `ToPose2d()`, `CaptureTimeSec()`, `CaptureTimeNs()`, `StdDevs()`, `StdDevs3d()`, `ActiveTagIds()`, `IsMultiTag()`), and `wpi::util::Struct<theia::VisionObservation>`. |
| `<theia/Types.hpp>` | `theia::Config`, `theia::RejectionReason` + `RejectionReasonToString(...)`, `theia::PoseEstimate`, `theia::CameraStatus`, and `theia::SystemStatus`. |
| `<theia/TheiaCamera.hpp>` | Move-only `theia::TheiaCamera` per-camera NT4 telemetry & observation reader. |
| `<theia/TheiaVision.hpp>` | Main move-only `theia::TheiaVision` client (includes all headers above). |

---

## Configuration (`theia::Config`)

All fields have fail-closed competition defaults and support C++23 designated initializers:

| Field | Default | Description |
| --- | --- | --- |
| `table_prefix` | `"/vision"` | NT4 table prefix published by Theia (normalized to a single leading `/`). |
| `heartbeat_timeout_ms` | `250` | Maximum ms since last `<prefix>/heartbeat` increment before vision is marked disconnected. |
| `max_observation_age_ms` | `500` | Maximum observation age relative to local WPILib NT4 clock (`wpi::nt::Now()`). |
| `max_future_skew_ms` | `50` | Maximum tolerated future capture timestamp skew from NT4 clock-sync jitter. |
| `expected_layout_hash` | `""` | Optional 16-char lowercase hex prefix matching `<prefix>/field_layout_hash`. Empty disables layout lock. |
| `min_xy_std_m` | `0.01` | Minimum X/Y translation standard deviation floor (meters). |
| `min_yaw_std_rad` | `0.005` | Minimum heading standard deviation floor (radians). |
| `z_std_scale` | `1.0` | Multiplier applied to `max(std_x_m, std_y_m)` when synthesizing the Z standard deviation for 3D pose estimators (`PoseEstimate::StdDevs3d()`). |
| `min_z_std_m` | `0.01` | Minimum Z translation standard deviation floor (meters) for 3D pose estimators. |
| `clamp_std_devs` | `false` | When `false`, observations below the floor are rejected (`kStdDevBelowFloor`). When `true`, positive finite stddevs below the floor are clamped up to the floor. Non-positive or non-finite stddevs are always rejected. |
| `max_single_tag_ambiguity` | `0.25` | Maximum accepted IPPE pose ambiguity ratio for single-tag observations (`tag_count == 1`). |
| `max_pose_z_m` | `0.75` | Maximum accepted `|pose_z_m|` (meters) to reject airborne/flipped 3D solves. Set `<= 0.0` to disable. |
| `allow_demo_source` | `false` | Refuse synthetic demo observations (`kDemo` / `/demo=true`) unless explicitly enabled. |
| `allow_replay_source` | `false` | Refuse recorded replay observations (`kReplay` / `/replay=true`) unless explicitly enabled. |
| `poll_storage` | `8` | NT4 subscriber `pollStorage` queue depth for `VisionObservation` topics. |

---

## Main API (`theia::TheiaVision`)

`TheiaVision` is non-copyable and movable:

- `TheiaVision(Config config = {})` / `TheiaVision(wpi::nt::NetworkTableInstance inst, Config config = {})`
- `void SendGyroHeading(const wpi::math::Rotation2d& field_heading)` — publishes `<prefix>/gyro_rotation2d` (`keepDuplicates = true`) and flushes immediately.
- `void SendChassisVelocities(const theia::ChassisVelocities& robot_relative_velocities)` (plus `wpi::units` and `(double vx_mps, double vy_mps, double omega_rad_s)` overloads, and `SendChassisSpeeds(...)` aliases) — lazily publishes robot-relative velocities (`+X` forward m/s, `+Y` left m/s, `+omega` CCW rad/s) on `<prefix>/chassis_speeds` (`keepDuplicates = true`) for SE(2) multi-camera shutter-skew compensation and motion-safe quarantine. Non-finite inputs are ignored.
- `void PublishSimRobotPose(const wpi::math::Pose2d& pose)` & `void PublishSimRobotPose(const wpi::math::Pose3d& pose)` — lazily publishes `<prefix>/sim/robot_pose` (`struct:Pose3d`) for closed-loop simulation.
- `void RefreshHeartbeat([wpi::units::nanosecond_t now_ns])` — updates the heartbeat liveness watchdog without sending gyro headings or draining observations (useful for disabled-mode pit checks).
- `std::vector<PoseEstimate> PollEstimates(const wpi::math::Rotation2d& field_heading [, const theia::ChassisVelocities& robot_relative_velocities] [, wpi::units::nanosecond_t now_ns])` — sends gyro heading (and optional robot-relative chassis velocities in a single NT4 flush), updates heartbeat watchdog (automatically recovering from mid-match server restarts when the counter resets), drains the observation queue unconditionally, applies all fail-closed safety gates, and returns accepted estimates.
- `size_t UpdatePoseEstimator(Estimator& estimator, const wpi::math::Rotation2d& field_heading [, const theia::ChassisVelocities& robot_relative_velocities] [, wpi::units::nanosecond_t now_ns])` — calls `PollEstimates(...)` and feeds each accepted estimate into `estimator.AddVisionMeasurement(...)` (supporting 2D with 3 stddevs, 3D with 4 stddevs, or 2-argument 2D/3D estimators).
- `TheiaCamera GetCamera(std::string_view camera_name) const` — returns a per-camera reader for `<prefix>/<sanitized_camera_name>` inheriting this client's `Config` safety gates. Store it as a member variable rather than calling `GetCamera(...)` inside `Periodic()`.
- Health & diagnostics: `RefreshHeartbeat([now_ns])`, `GetStatus([now_ns])`, `IsConnected([now_ns])`, `IsHealthy([now_ns])`, `IsServerHealthy()`, `HasDisagreementAlert()`, `LayoutMatchesExpected()`, `LastRejectionReason()`, `AcceptedCount()`, `RejectedCount()`, `LatestHeartbeat()`, `ResetDiagnostics()`.

### Per-Camera Reader (`theia::TheiaCamera`)

Subscribes to `<prefix>/<sanitized_slug>/*`:
`observation` (`struct:VisionObservation`), `heartbeat` (`int`), `healthy` (`boolean`), `has_target` (`boolean`), `pose_trust` (`string`), `tag_count` (`int`), `fps` (`double`), `latency_ms` (`double`), `reproj_rms_px` (`double`), `ambiguity` (`double`), plus global source/layout safety topics (`<prefix>/{demo,replay,source,field_layout_hash}`).

Methods: `GetStatus()`, `IsHealthy()`, `IsConnected([now_ns])`, `IsHeartbeatAlive(now_ns)`, `RefreshHeartbeat([now_ns])`, `LayoutMatchesExpected()`, `HasTarget()`, `PoseTrust()`, `TagCount()`, `Fps()`, `LatencyMs()`, `ReprojRmsPx()`, `Ambiguity()`, `Heartbeat()`, `LatestObservation()`, `LatestValidObservation([now_ns])`, `ReadObservationQueue()`, `PollEstimates([now_ns])`, `UpdatePoseEstimator(estimator [, now_ns])`, `LastRejectionReason()`, `AcceptedCount()`, `RejectedCount()`, `ResetDiagnostics()`.

> **Fused vs. per-camera fusion:** Feed **either** `TheiaVision::UpdatePoseEstimator(...)` (multi-camera joint SE(3) fusion + disagreement/outlier rejection) **or** per-camera `TheiaCamera::UpdatePoseEstimator(...)` into a pose estimator — never both, to avoid double-counting vision observations.

---

## NT4 Topic Map

| Topic | NT4 Type | Direction |
| --- | --- | --- |
| `<prefix>/gyro_rotation2d` | `struct:Rotation2d` | Robot -> Theia |
| `<prefix>/chassis_speeds` | `struct:ChassisVelocities` (or `struct:ChassisSpeeds`) | Robot -> Theia (lazy) |
| `<prefix>/sim/robot_pose` | `struct:Pose3d` | Robot -> Theia (sim only, lazy) |
| `<prefix>/heartbeat` | `int` | Theia -> Robot |
| `<prefix>/healthy` | `boolean` (retained) | Theia -> Robot |
| `<prefix>/demo`, `<prefix>/replay` | `boolean` | Theia -> Robot |
| `<prefix>/source` | `string` (`"live"` / `"demo"` / `"replay"`) | Theia -> Robot |
| `<prefix>/field_layout_name`, `field_layout_version`, `field_layout_hash`, `layout_error` | `string` (retained) | Theia -> Robot |
| `<prefix>/fused/observation` | `struct:VisionObservation` | Theia -> Robot |
| `<prefix>/fused/disagreement_alert` | `boolean` | Theia -> Robot |
| `<prefix>/fused/disagreement_m`, `disagreement_deg` | `double` | Theia -> Robot |
| `<prefix>/fused/contributing_cameras` | `string[]` | Theia -> Robot |
| `<prefix>/<camera_slug>/{observation,heartbeat,healthy,has_target,pose_trust,tag_count,fps,latency_ms,reproj_rms_px,ambiguity}` | Typed NT4 topics | Theia -> Robot |

---

## Coordinate Frame & Clock Epoch Notes (WPILib 2027)

- **Field coordinate frame (WPILib 2027):** Official WPILib 2027 field layouts place the origin `(0, 0, 0)` at the **field center** with `+X` pointing toward the Blue alliance wall, `+Y` left when facing `+X`, and `+Z` up (bounds `[-L/2, +L/2] x [-W/2, +W/2]`). All published `VisionObservation` poses and inbound `SendGyroHeading` / `PublishSimRobotPose` inputs use the active field layout's coordinate frame.
- **Clock epoch:** In WPILib 2027 (SystemCore), `wpi::nt::Now()` returns monotonic **nanoseconds** on the same `wpi::util::Now()` clock epoch used by `PoseEstimator::Update()` (`MathSharedStore::GetTimestamp()`), while the NT4.1 wire protocol carries **microseconds**. `VisionObservation::capture_time_us` stores robot-clock microseconds synced via RTT, and `CaptureTimeSec()` converts directly to `wpi::units::second_t` in the `PoseEstimator` clock domain.

---

## In-Repo Testing

```sh
bazel test --nocache_test_results --test_output=errors //clients/wpilib/... //deploy:vision_nt4_consumer_test //deploy:downstream_module_guard_test
bazel test --config=asan --nocache_test_results --test_output=errors //clients/wpilib/...
bazel test --config=tsan --nocache_test_results --test_output=errors //clients/wpilib/...
```
