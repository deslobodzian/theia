# `@talos_vision` (`adapters/talos`)

Reusable talOS AprilTag camera node (`talos_vision::CameraNode`) built on `@vision//core`.

Publishes `geometry::PoseObservation` on `/<camera>/state` and `vision::VisionStatus` (112 bytes) on `/<camera>/status`. Live capture, recorded playback (`recording:<dir>`), and rasterized simulation run on a dedicated background worker so `update()` stays bounded and allocation-free.

In simulation (`--sim`, when not playing back `recording:<dir>`), `CameraNode` subscribes optionally (`optional = true`) to:

- `/sim/state` (`geometry::OdometrySample`): 2D planar robot pose fallback `Trans(x, y, 0) * Rz(yaw)`.
- `/sim/state/chassis` (`sim::ChassisPose`): full 6-DoF chassis pose `Trans(x, y, z) * Rz(yaw) * Ry(pitch) * Rx(roll)` from physics-backed gateways (e.g. MuJoCo). When absent or stale, `CameraNode` falls back cleanly to `/sim/state`.
- `/sim/state/vision` (`sim::VisionVisibility`): per-camera 64-bit AprilTag occlusion bitmasks (`bit (tag_id - 1)` for tag IDs `1..64`), matched by the deterministic 32-bit FNV-1a hash of the node's talOS name (e.g. `"front_left_camera"`). Cleared bits (and tag IDs outside `1..64`) are dropped in both `rasterize = false` (direct projection) and `rasterize = true` (`SyntheticRenderOptions::visible_tag_mask`). When absent, stale, or unlisted for this camera, all tags render unobstructed.

## Bazel usage

```starlark
load("@talos_vision//:vision_node.bzl", "talos_vision_cameras")

talos_vision_cameras(
    name = "messages",
    cameras = ["front_left_camera", "front_right_camera"],
    data = ["//main_processor/vision/data:all"],
)
```

`vision.fbs` (`namespace vision;`) is compiled once in `@talos_vision//:messages` with `include_prefix = "vision"`. `talos_vision_cameras` emits a topics-only `talos_messages` target (defaulting `include_prefix = "vision_topics"`, and rejecting `"vision"` so downstream `topics.py` never splits the Python `vision` package) depending on `@talos_vision//:messages` and `@talos//talOS/msgs:geometry`, plus one `talos_cc_node` per camera:

- C++: `#include "vision/vision_generated.h"` and `#include "vision_topics/topics.h"` (`vision_topics::topics::k...`).
- Python: `from vision import VisionStatus` and `from vision_topics import topics`. Pass a custom `include_prefix` (other than `"vision"`) to `talos_vision_cameras` if a different topics prefix is needed.

## Configuration keys

Construction fails closed (`std::invalid_argument` naming the offending key) on missing required keys, invalid values, or unsupported features (including under `--describe`).

### Required keys

| Key | Type | Contract |
|---|---|---|
| `field_layout_path` | `string` | Path to a WPILib AprilTag layout JSON file (unless a `vision::FieldLayout` is injected via the C++ constructor). File must declare finite positive `field-dimensions` (or legacy `field`) `length` and `width` and at least one tag. |
| `camera.id` | `int` | Camera ID in `[0, 31]`. |
| `camera.fx`, `camera.fy` | `double` | Finite focal lengths, `> 0`. |
| `camera.cx`, `camera.cy` | `double` | Finite principal point strictly inside `(0, width)` and `(0, height)`. |
| `camera.x_m`, `y_m`, `z_m`, `roll_rad`, `pitch_rad`, `yaw_rad` **or** `mount.*` | `double` | Finite camera mount extrinsics in robot NWU frame (+X forward, +Y left, +Z up; intrinsic Z-Y'-X''). |

### Optional keys & defaults

| Key | Default | Bounds / notes |
|---|---|---|
| `rasterize` | `false` | `false`: zero-allocation direct projection in `update()`. `true`: synthetic Gray8 render + AprilTag detection on background `SimWork`. |
| `tag_size_m` | `0.1651` | Finite, `> 0`. Default AprilTag size when omitted per tag in layout JSON. |
| `camera.device` | `""` | Stable OS device ID (`/dev/v4l/by-id/...` on Linux, AVFoundation `uniqueID` on macOS), or `recording:<dir>` for zero-OpenCV BMP/`timestamps.csv`/`FrameRecorder` playback. |
| `recording_camera_name`, `camera.recording_camera_name` | `""` | Optional sidecar `camera_name` selector for multi-camera `recording:<dir>` directories. If omitted and no sidecar matches `camera.id` / node name, single-camera directories auto-fallback while multi-camera directories fail closed listing found cameras. |
| `use_imu_prior` | `imu_yaw_topic != ""` (`false` by default) | Boolean toggle for IMU heading-aided pose solving. Set `false` to disable IMU aiding even when `imu_yaw_topic` is configured; setting `true` with an empty `imu_yaw_topic` fails closed. |
| `imu_yaw_topic` | `""` | Optional `geometry::OdometrySample` topic feeding `vision::GyroHistoryBuffer` for exposure-midpoint `ImuPrior` pose solving when `use_imu_prior` is enabled (`use_floor_constraint_without_imu` fallback when disabled, unconfigured, or stale). |
| `imu_yaw_std_rad` | `0.02` | Finite, `> 0`. Base 1-sigma heading prior uncertainty (rad) when `imu_yaw_topic` is active. |
| `imu_max_age_ms` | `200.0` | Finite, `> 0`. Maximum gyro interpolation age/extrapolation window (ms). |
| `camera.width`, `camera.height` | `1280`, `720` | `[160, 4096]` × `[120, 2160]`. Live frames at any other size are dropped and counted. |
| `camera.fps` | `60.0` | Finite, `> 0`. Bounded by max 256 queued frames with `period_us` and `sim_timestamp_lag_us`. |
| `camera.distortion_model` | `"brown_conrady"` | One of `brown_conrady`, `pinhole`, `none`, `kannala_brandt`, `fisheye`. |
| `camera.k1`, `k2`, `k3`, `k4`, `p1`, `p2` | `0.0` | Finite distortion coefficients (`k4` used by `kannala_brandt`/`fisheye`). |
| `camera.max_range_m` | `8.0` | Finite, `> 0`. Detections beyond this range increment `range_rejected_count`. |
| `camera.min_tag_px` | `12.0` | Finite, `>= 0`. |
| `camera.facing_min` | `0.2` | Finite in `[0, 1]`. |
| `camera.exposure_ms` | `0.0` | Finite in `[0, 214748364)`. |
| `camera.gain` | `0.0` | Finite in `[0, 2147483647)`. |
| `camera.auto_exposure` | `exposure_ms == 0.0` | `true` by default when `exposure_ms` is `0.0`. |
| `camera.auto_gain` | `gain == 0.0` | `true` by default when `gain` is `0.0`. |
| `camera.latency_offset_us` | `0.0` | Finite in `[0, 1e6)`. Subtracted from capture timestamp (live and sim). |
| `camera.readout_us` | `0.0` | Finite in `[0, 1e6)`. Used for `ComputeEffectiveCaptureNs` on live frames. |
| `camera.frame_timeout_us` | `500000.0` | Finite in `(0, 1e7]`. Live stall threshold (after first frame) and stale-timestamp gate. Initial connect and first-frame window use `max(frame_timeout_us, 3 s)`. |
| `camera.mount_angle_std_rad` | `0.0175` | Finite, `>= 0`. Added to published observation covariance. |
| `camera.mount_translation_std_m` | `0.01` | Finite, `>= 0`. Added to published observation covariance. |
| `camera.rng_seed` | `0` | `>= 0`. |
| `camera.pixel_noise_std` | `0.0` | Finite, `>= 0` (sim corner noise). |
| `camera.sensor_noise_std_gray` | `0.0` | Finite, `>= 0` (raster sim Gaussian image noise). |
| `camera.exposure_gain_std` | `0.0` | Finite, `>= 0` (raster sim frame gain jitter). |
| `camera.sim_timestamp_lag_us` | `0.0` | Finite in `[0, 1e6)` (sim FIFO delay queue). |
| `camera.sim_mount_error_{x,y,z}_m`, `sim_mount_error_{roll,pitch,yaw}_rad` | `0.0` | Declared always; validated finite and applied only in simulation (`--sim`). |
| `pixel_std_px` | `0.33` | Finite, `> 0`. |
| `floor_z_std_m`, `floor_tilt_std_rad` | `0.05`, `0.05` | Finite, `> 0`. |
| `huber_delta_px` | `2.0` | Finite, `> 0`. |
| `min_xy_std_m`, `min_yaw_std_rad` | `0.02`, `0.035` | Finite, `>= 0`. |
| `detector.backend`, `backend` | `"auto"` | One of `auto`, `cpu`, `metal`, `sparse`, `esm`. |
| `detector.family` | `"tag36h11"` | Non-empty AprilTag family name. |
| `detector.decimate` | `1.0` | Finite in `[1, 8]`. |
| `detector.sigma` | `0.0` | Finite in `[0, 5)`. |
| `detector.threads` | `1` | Integer in `[1, 16]`. |
| `detector.refine_edges` | `true` | Boolean. |
| `detector.refine_photometric_interior` | `false` | Boolean. |
| `detector.hamming_threshold` | `1` | Integer in `[0, 2]`. |
| `detector.min_decision_margin` | `30.0` | Finite, `>= 0`. |
| `pipeline_stages_json` | `""` | Optional non-empty JSON array of `vision::PipelineStageSpec` objects (`apriltag`, `color`, `ml_object`, or registered custom stages); empty uses `[apriltag]`. |
| `recording.enabled` | `false` | Setting `true` throws `std::invalid_argument` until `FrameRecorder` lands. |
| `recording.sample_hz`, `recording.rejected_hz` | `1.0`, `1.0` | Finite, `>= 0`. |
| `recording.max_bytes` | `268435456` | `>= 0`. |

## Schema precedence

- **Extrinsics:** `camera.{x_m,y_m,z_m,roll_rad,pitch_rad,yaw_rad}` takes precedence over `mount.{x_m,y_m,z_m,roll_rad,pitch_rad,yaw_rad}`. Both tables are declared to `--describe` and validated finite if present; omitting a key from both tables throws `std::invalid_argument`.
- **Detector backend:** `detector.backend` takes precedence over top-level `backend`. Both are declared and validated if present.

## `field_layout_path` resolution

Relative paths (for both `field_layout_path` and `recording:<dir>`) are resolved in order:
1. Absolute path as given.
2. Relative to `fs::absolute(config_path).lexically_normal().parent_path()`, then its `subsystems/` child, then up to 4 ancestor directories (supporting repo-root-relative paths such as `main_processor/vision/data/field.json` even when invoked with `--config robot.toml` or `--config ./robot.toml`).
3. Current working directory.
4. `RUNFILES_DIR` and `TEST_SRCDIR` (direct and under `_main/`).

## Intentional differences from `2026-robot/main_processor/vision/vision.h`

1. **`rasterize` defaults to `false`** (fast, allocation-free direct projection) rather than `true`; robot configs wanting rasterized simulation set `rasterize = true` explicitly.
2. **Fail-closed calibration and layout loading:** `camera.id`, `camera.{fx,fy,cx,cy}`, all 6 mount extrinsics (`camera.*` or `mount.*`), and `field_layout_path` (with explicit positive `field-dimensions` / `field` `length` and `width`) are required with no silent uncalibrated defaults or embedded demo layout fallback.
3. **`recording.enabled` defaults to `false` and fails closed when `true`:** `FrameRecorder` wiring is deferred; setting `recording.enabled = true` throws `std::invalid_argument` instead of silently recording nothing.
4. **Extended camera/detector schema:** accepts `[mount]` extrinsics as fallback to `[camera]`, `detector.backend`, `detector.family`, `detector.refine_photometric_interior`, and `camera.distortion_model` (`kannala_brandt`/`fisheye` with `k4`).
5. **Async V4L2 connect lifecycle:** `CameraRunner` (`manage_source_reconnect = true`) succeeds on `Start() && IsRunning()` and tracks `IsConnected()` and `controls_applied()` asynchronously with a bounded connect timeout (`max(frame_timeout_us, 3 s)`), supporting Linux `V4L2CameraSource::Start()`.
6. **Frame sequence numbers start at `1`:** raster simulation (`captured_ + 1`) and `RecordedCameraSource` (`idx + 1`) emit 1-based `sequence_number` values rather than 0-based.
7. **Recorded playback under `--sim`:** when `camera.device` starts with `recording:<dir>`, `--sim` replays recorded footage (manually paced to the simulated clock) instead of simulating from `/sim/state`.
8. **Non-latching `alert_warning_stale_timestamps`:** invalid, future, or underflowing capture timestamps (`!timestamp_valid`) clear `alert_warning_stale_timestamps` rather than leaving a previous stale alert latched.

## Status, alerts & safety hardening

`vision::VisionStatus` (112 bytes, `alert_<level>_<name>` schema) publishes:

- `healthy`: `true` only when frame processing succeeded, the live source is connected (or simulation is active), `camera.device` is configured in non-sim mode, and the live worker heartbeat is active.
- `alert_warning_stale_timestamps`: `true` (non-latching) when a live frame's corrected midpoint timestamp exceeds `camera.frame_timeout_us`.
- `alert_error_empty_device`: `true` when running outside simulation without a custom `SourceFactory` and `camera.device` is empty.
- `alert_error_worker_stalled`: `true` (non-latching) when the live worker has not pulsed its heartbeat within `max(camera.frame_timeout_us, 3 s)` while a frame, open, or stop is pending.

Additional runtime guarantees:

- **Single timestamp correction:** `CameraNode` keeps `PipelineConfig::correct_capture_midpoint = true` so `VisionPipeline::ProcessFrame` owns the single `vision::ComputeEffectiveCaptureNs` / `CaptureMidpoint` calculation across all capture timestamp kinds (`kStartOfExposure`, `kEndOfFrame`, `kExposure`, `kDelivery`, `kPresentation`), and `CameraNode` calls `vision::ComputeEffectiveCaptureNs` only for pre-`ProcessFrame` gyro-prior lookup (`imu_yaw_topic`).
- **High-ambiguity gating:** Single-tag poses exceeding `max_single_tag_ambiguity` (`0.25`) and high-ambiguity multi-tag solves publish `PoseObservation.valid = false` across both `VisionPipeline` and zero-allocation `SimulateDirect`, while `0.15 < ambiguity <= 0.25` surfaces `high_ambiguity_warning` without changing the closed 5-value `pose_trust` enum.
- **Startup & recovery grace:** `CameraNode` suppresses `frame_timeout_us` preemption while `source_->IsRecovering()` is true (e.g. AVFoundation 3–4 s internal recovery) and applies `>= 5 s` startup grace while `source_->IsStarting()` is active.
- **Bounded shutdown:** `CameraNode::~CameraNode()` bounds its worker join wait (`1.5 s`) and holds `shared_ptr<Core>` (`shared_from_this()`) on worker threads until they exit, so destroying a node with a wedged `CameraSource` never hangs or triggers a shutdown UAF.

## Mock robot / consumer example (`mock_robot_consumer`)

`//:mock_robot_consumer` (`mock_robot_consumer.cc`) is a standalone `talos_cc_node` demonstrating end-to-end simulation truth publishing (`/sim/state`, `/sim/state/chassis`, `/sim/state/vision` when `publish_sim_truth = true` under `--sim`; defaults to `false` so running beside `sim_gateway` never causes a two-writer topic conflict) and vision consumption (`/<camera>/state`, `/<camera>/status` -> `/mock_robot_consumer/state` `geometry::PoseEstimate`) with allocation-free `update()`. `//:mock_robot_e2e_test` exercises real two-process POSIX shared-memory IPC (`//:node` + `//:mock_robot_consumer`), upside-down `roll_rad = pi` (`180°`) camera mounting, `VisionVisibility` occlusion masking, and `AllocationProbe` zero-allocation invariants.

## Standalone testing

`MODULE.bazel` defaults its `@talos` `local_path_override` to `../../../talOS` (a sibling checkout beside the `vision` repo), and `.bazelrc` `try-import`s `talos.bazelrc` from `../../../talOS` or `../../../talos`. When `@talos` lives at any non-sibling path (`<path/to/talos>`), pass `--bazelrc` and override the module directly:

```sh
cd adapters/talos
bazel --bazelrc=<path/to/talos>/talos.bazelrc test \
  --override_module=talos=<path/to/talos> \
  --experimental_cc_implementation_deps \
  --nocache_test_results --test_output=errors //... //macro_test/...
```

Pass `--override_module=gpu_apriltags=...` as well if the nested submodule is absent.
