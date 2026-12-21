#include "core/capture/camera_factory.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <numbers>
#include <random>
#include <thread>

#include "core/capture/gltf_loader.hpp"
#include "core/capture/metal_field_renderer.hpp"
#include "core/pose_history.hpp"
#include "core/time.hpp"

namespace vision {
namespace {

constexpr double kTwoPi = 2.0 * std::numbers::pi;
// Steep-angle synthetic ambiguity scene geometry (4.6 m, 58 deg oblique tilt).
constexpr double kSteepTagTiltDeg = 58.0;
constexpr double kSteepTagDistanceM = 4.6;
constexpr double kSteepTagMinFacingCos = 0.05;
constexpr double kSteepTagMinEdgePx = 10.0;
constexpr double kSteepTagMinNoiseSigma = 2.0;
// Keep shifted unknown tag IDs inside valid tag36h11 ID range [0, 586].
constexpr int32_t kTag36h11SafeIdModulo = 580;

constexpr double kFpsMultiplierEps = 1e-3;
constexpr double kDefaultSyntheticFps = 30.0;
constexpr double kMinSyntheticFps = 1.0;
constexpr double kMaxSyntheticFps = 120.0;
constexpr int kSuppressedPollWaitMs = 20;
// Maximum lag (in frame periods) before resetting the monotonic pacing
// deadline after a pause, cold .glb upload, or stall (prevents catch-up bursts).
constexpr int64_t kMaxPacingCatchupPeriods = 2;

// Pixel packing & fixed-point BT.601 luma weights (Q8: 77*R + 150*G + 29*B).
constexpr size_t kBgraBytesPerPixel = 4u;
constexpr size_t kRgbBytesPerPixel = 3u;
constexpr uint8_t kOpaqueAlphaByte = 255u;
constexpr uint32_t kBt601WeightR = 77u;
constexpr uint32_t kBt601WeightG = 150u;
constexpr uint32_t kBt601WeightB = 29u;
constexpr unsigned kBt601ShiftBits = 8u;

bool IsSupportedSyntheticFormat(PixelFormat fmt) noexcept {
  return fmt == PixelFormat::kGray8 || fmt == PixelFormat::kBgra8 ||
         fmt == PixelFormat::kRgb8;
}

// Demo multi-camera rig defaults (wide-FOV OV9281-like Brown-Conrady model).
constexpr int kMaxDemoRigCameras = 4;
constexpr double kDemoRigRefFocalPx = 680.0;
constexpr double kDemoRigRefWidthPx = 1280.0;
constexpr double kDemoRigRefHeightPx = 720.0;
constexpr double kDemoRigCyclePeriodS = 12.0;

// Signature AprilTag IDs (Blue Hub + Blue Wall) identifying 2026 FRC Rebuilt.
constexpr int32_t kRebuilt2026BlueHubTagId = 25;
constexpr int32_t kRebuilt2026BlueWallTagId = 31;

// Demo orbit parameters per field layout & origin convention:
// - 2026 Rebuilt (WPILib 2027 field-center origin): Red alliance zone facing
//   Red Hub tags 9/10 (+X, z=1.124 m) with front cameras (-12 deg pitch) and
//   Red Wall tags 15/16 (-X, z=0.552 m) with rear cameras (-2 deg pitch).
constexpr double kRebuilt2026CenterOrbitXM = -6.22;
constexpr double kRebuilt2026CenterOrbitYM = -0.06;
// - 2026 Rebuilt (legacy Blue-wall origin).
constexpr double kRebuilt2026BlueWallOrbitXM = 2.05;
constexpr double kRebuilt2026BlueWallOrbitYM = 4.10;
constexpr double kRebuilt2026OrbitRadiusXM = 0.35;
constexpr double kRebuilt2026OrbitRadiusYM = 0.30;
constexpr double kRebuilt2026YawSweepRad = 0.12;
// - Built-in Demo Arena (legacy Blue-wall origin).
constexpr double kDemoArenaOrbitXM = 2.8;
constexpr double kDemoArenaOrbitYM = 4.0;
constexpr double kDemoArenaOrbitRadiusXM = 0.55;
constexpr double kDemoArenaOrbitRadiusYM = 0.45;
constexpr double kDemoArenaYawSweepRad = 0.16;

struct DemoOrbitParams {
  double center_x_m{kDemoArenaOrbitXM};
  double center_y_m{kDemoArenaOrbitYM};
  double orbit_radius_x_m{kDemoArenaOrbitRadiusXM};
  double orbit_radius_y_m{kDemoArenaOrbitRadiusYM};
  double yaw_sweep_rad{kDemoArenaYawSweepRad};
};

bool Is2026RebuiltLayout(const FieldLayout& layout) noexcept {
  return layout.FindTag(kRebuilt2026BlueHubTagId) != nullptr &&
         layout.FindTag(kRebuilt2026BlueWallTagId) != nullptr;
}

DemoOrbitParams ComputeDemoOrbitForLayout(const FieldLayout& layout) noexcept {
  if (Is2026RebuiltLayout(layout)) {
    if (layout.origin_convention == FieldOriginConvention::kFieldCenter2027) {
      return DemoOrbitParams{
          .center_x_m = kRebuilt2026CenterOrbitXM,
          .center_y_m = kRebuilt2026CenterOrbitYM,
          .orbit_radius_x_m = kRebuilt2026OrbitRadiusXM,
          .orbit_radius_y_m = kRebuilt2026OrbitRadiusYM,
          .yaw_sweep_rad = kRebuilt2026YawSweepRad,
      };
    }
    return DemoOrbitParams{
        .center_x_m = kRebuilt2026BlueWallOrbitXM,
        .center_y_m = kRebuilt2026BlueWallOrbitYM,
        .orbit_radius_x_m = kRebuilt2026OrbitRadiusXM,
        .orbit_radius_y_m = kRebuilt2026OrbitRadiusYM,
        .yaw_sweep_rad = kRebuilt2026YawSweepRad,
    };
  }
  return DemoOrbitParams{};
}

CameraExtrinsics CombineExtrinsics(const CameraExtrinsics& base,
                                   const CameraExtrinsics& delta) {
  return CameraExtrinsics{
      base.x_m + delta.x_m,
      base.y_m + delta.y_m,
      base.z_m + delta.z_m,
      base.roll_rad + delta.roll_rad,
      base.pitch_rad + delta.pitch_rad,
      base.yaw_rad + delta.yaw_rad,
  };
}

// Builds a single-tag FieldLayout positioned at a steep oblique angle and
// medium-far range in front of the camera so IPPE exhibits genuine high
// pose ambiguity while remaining reliably decodable.
FieldLayout MakeSteepAngleTagLayout(const FieldLayout& base_layout,
                                    const gpu_apriltags::SE3& T_field_robot,
                                    const CameraExtrinsics& extrinsics) {
  FieldLayout steep;
  steep.name = "Steep Ambiguity Scene";
  steep.length_m = base_layout.length_m;
  steep.width_m = base_layout.width_m;
  steep.default_tag_size_m = base_layout.default_tag_size_m;
  steep.origin_convention = base_layout.origin_convention;
  steep.field_image = base_layout.field_image;

  const int32_t tag_id =
      base_layout.tags.empty() ? 1 : base_layout.tags.front().id;
  const double tag_size = base_layout.tags.empty()
                              ? base_layout.default_tag_size_m
                              : base_layout.tags.front().tag_size_m;

  // Place tag 4.6 m along camera optical +Z, tilted 58 deg around tag Y so it
  // appears at a steep oblique angle with high IPPE dual-mode ambiguity.
  const auto T_field_cam = T_field_robot.compose(extrinsics.ToRobotFromCamera());
  const double tilt_rad = kSteepTagTiltDeg * kDegToRad;
  const double c = std::cos(tilt_rad);
  const double s = std::sin(tilt_rad);
  gpu_apriltags::SE3 T_cam_at;
  T_cam_at.R = {
      c,   0.0, s,
      0.0, 1.0, 0.0,
      -s,  0.0, c,
  };
  T_cam_at.t = {0.0, 0.0, kSteepTagDistanceM};

  const gpu_apriltags::SE3 T_field_at = T_field_cam.compose(T_cam_at);
  const auto R_at_wpi =
      gpu_apriltags::mat3_transpose(WpilibTagFromAprilTagFrame());
  gpu_apriltags::SE3 T_field_wpi;
  T_field_wpi.R = gpu_apriltags::mat3_mul(T_field_at.R, R_at_wpi);
  T_field_wpi.t = T_field_at.t;

  FieldTag ft;
  ft.id = tag_id;
  ft.tag_size_m = tag_size;
  ft.wpi_pose = Pose3d::FromSE3(T_field_wpi);
  ft.T_field_tag_at = T_field_at;
  steep.tags.push_back(ft);
  steep.solver_layout.add_tag(tag_id, T_field_at, tag_size);
  return steep;
}

FieldLayout ShiftTagIds(const FieldLayout& base, int32_t offset) {
  FieldLayout shifted;
  shifted.name = base.name + " (shifted IDs)";
  shifted.length_m = base.length_m;
  shifted.width_m = base.width_m;
  shifted.default_tag_size_m = base.default_tag_size_m;
  shifted.origin_convention = base.origin_convention;
  shifted.field_image = base.field_image;
  for (const auto& t : base.tags) {
    FieldTag ft = t;
    // Keep ID within valid tag36h11 range [0, 586].
    ft.id = (t.id + offset) % kTag36h11SafeIdModulo;
    if (ft.id < 0) ft.id += kTag36h11SafeIdModulo;
    shifted.tags.push_back(ft);
    shifted.solver_layout.add_tag(ft.id, ft.T_field_tag_at, ft.tag_size_m);
  }
  return shifted;
}

}  // namespace

SyntheticCameraSource::SyntheticCameraSource(Options options)
    : options_(std::move(options)),
      requested_mode_{options_.source.width, options_.source.height,
                      options_.source.fps,
                      IsSupportedSyntheticFormat(options_.source.format)
                          ? options_.source.format
                          : PixelFormat::kGray8},
      negotiated_mode_{requested_mode_},
      controls_(options_.source.controls) {
  options_.camera_model.width = static_cast<int>(requested_mode_.width);
  options_.camera_model.height = static_cast<int>(requested_mode_.height);
}

SyntheticCameraSource::~SyntheticCameraSource() { Stop(); }

std::vector<CameraMode> SyntheticCameraSource::SupportedModes() const {
  return {
      {640, 480, 60.0, PixelFormat::kGray8},
      {1280, 720, 60.0, PixelFormat::kGray8},
      {1280, 720, 30.0, PixelFormat::kGray8},
      {1280, 800, 60.0, PixelFormat::kGray8},
      {1920, 1080, 30.0, PixelFormat::kGray8},
      {640, 480, 60.0, PixelFormat::kBgra8},
      {1280, 720, 60.0, PixelFormat::kBgra8},
      {1280, 720, 30.0, PixelFormat::kBgra8},
      {1280, 800, 60.0, PixelFormat::kBgra8},
      {1920, 1080, 30.0, PixelFormat::kBgra8},
  };
}

CameraMode SyntheticCameraSource::CurrentMode() const {
  return NegotiatedMode();
}

CameraMode SyntheticCameraSource::RequestedMode() const {
  std::lock_guard lock(mutex_);
  return requested_mode_;
}

CameraMode SyntheticCameraSource::NegotiatedMode() const {
  std::lock_guard lock(mutex_);
  if (fault_.forced_negotiated_mode.has_value()) {
    return *fault_.forced_negotiated_mode;
  }
  CameraMode neg = negotiated_mode_;
  if (fault_.fps_multiplier > 0.0 &&
      std::abs(fault_.fps_multiplier - 1.0) > kFpsMultiplierEps) {
    neg.fps = std::max(kMinSyntheticFps, requested_mode_.fps * fault_.fps_multiplier);
  }
  return neg;
}

bool SyntheticCameraSource::SetMode(const CameraMode& mode) {
  if (mode.width == 0 || mode.height == 0 ||
      mode.width > kMaxFrameDimensionPx || mode.height > kMaxFrameDimensionPx ||
      !std::isfinite(mode.fps) || mode.fps <= 0.0 ||
      !IsSupportedSyntheticFormat(mode.format)) {
    return false;
  }
  {
    std::lock_guard lock(mutex_);
    const double sx = (requested_mode_.width > 0)
                          ? (static_cast<double>(mode.width) /
                             static_cast<double>(requested_mode_.width))
                          : 1.0;
    const double sy = (requested_mode_.height > 0)
                          ? (static_cast<double>(mode.height) /
                             static_cast<double>(requested_mode_.height))
                          : 1.0;
    requested_mode_ = mode;
    negotiated_mode_ = mode;
    options_.camera_model.width = static_cast<int>(mode.width);
    options_.camera_model.height = static_cast<int>(mode.height);
    options_.camera_model.fx *= sx;
    options_.camera_model.fy *= sy;
    options_.camera_model.cx *= sx;
    options_.camera_model.cy *= sy;
  }
  stop_cv_.notify_all();
  return true;
}

CameraControls SyntheticCameraSource::GetControls() const {
  std::lock_guard lock(mutex_);
  return controls_;
}

bool SyntheticCameraSource::SetControls(const CameraControls& controls) {
  std::lock_guard lock(mutex_);
  controls_ = controls;
  return true;
}

ControlCapabilities SyntheticCameraSource::GetControlCapabilities() const {
  std::lock_guard lock(mutex_);
  ControlCapabilities caps;
  caps.manual_exposure_supported = fault_.manual_exposure_supported;
  caps.manual_gain_supported = fault_.manual_gain_supported;
  if (!caps.manual_exposure_supported) {
    caps.notes =
        "Manual exposure is not supported by this capture backend (simulated "
        "macOS AVFoundation UVC limitation).";
  }
  return caps;
}

ControlReadback SyntheticCameraSource::GetActualControls() const {
  std::lock_guard lock(mutex_);
  ControlReadback rb;
  rb.requested = controls_;
  rb.actual = controls_;
  const bool exp_ignored =
      !controls_.auto_exposure &&
      (fault_.ignore_manual_exposure || !fault_.manual_exposure_supported);
  const bool gain_ignored =
      !controls_.auto_gain && !fault_.manual_gain_supported;

  if (exp_ignored) {
    rb.actual.auto_exposure = true;
    rb.actual.exposure_ms = fault_.forced_actual_exposure_ms;
    rb.exposure_mismatch = true;
    rb.warning = fault_.manual_exposure_supported
                     ? "Camera silently ignored requested manual exposure; "
                       "actual exposure differs from requested."
                     : "Manual exposure unsupported by OS camera driver; "
                       "camera remains in auto-exposure.";
  }
  if (gain_ignored) {
    rb.actual.auto_gain = true;
    rb.actual.gain = 0.0;
    rb.gain_mismatch = true;
    if (rb.warning.empty()) {
      rb.warning = "Manual gain unsupported by OS camera driver.";
    }
  }
  return rb;
}

void SyntheticCameraSource::SetFrameCallback(FrameCallback callback) {
  std::lock_guard lock(mutex_);
  frame_cb_ = std::move(callback);
}

void SyntheticCameraSource::SetConnectionCallback(ConnectionCallback callback) {
  std::lock_guard lock(mutex_);
  conn_cb_ = std::move(callback);
}

bool SyntheticCameraSource::Start() {
  bool notify_connected = false;
  ConnectionState notify_state = ConnectionState::kConnected;
  std::string notify_msg;
  {
    std::lock_guard life_lock(lifecycle_mu_);
    if (running_.exchange(true, std::memory_order_acq_rel)) return true;
    if (thread_.joinable()) thread_.join();
    CameraFault current_fault = CameraFault::kNone;
    {
      std::lock_guard lock(mutex_);
      current_fault = fault_.os_fault;
      notify_msg = fault_.fault_message.empty()
                       ? std::string(CameraFaultDescription(current_fault))
                       : fault_.fault_message;
    }
    if (current_fault == CameraFault::kNone) {
      connected_.store(true, std::memory_order_release);
      notify_connected = true;
      notify_state = ConnectionState::kConnected;
      notify_msg = "synthetic source started";
    } else {
      connected_.store(false, std::memory_order_release);
      notify_connected = true;
      notify_state = (current_fault == CameraFault::kBusDropped)
                         ? ConnectionState::kDisconnected
                         : ConnectionState::kError;
    }
    thread_ = std::thread([this]() { RunLoop(); });
  }
  if (notify_connected) {
    NotifyConn(notify_state, notify_msg);
  }
  return true;
}

void SyntheticCameraSource::Stop() {
  bool was_running = false;
  {
    std::lock_guard life_lock(lifecycle_mu_);
    {
      std::lock_guard lock(mutex_);
      was_running = running_.exchange(false, std::memory_order_acq_rel);
    }
    if (!was_running) return;
    stop_cv_.notify_all();
    if (thread_.joinable()) thread_.join();
    connected_.store(false, std::memory_order_release);
  }
  NotifyConn(ConnectionState::kDisconnected, "synthetic source stopped");
}

bool SyntheticCameraSource::IsRunning() const {
  return running_.load(std::memory_order_acquire);
}

bool SyntheticCameraSource::IsConnected() const {
  return running_.load(std::memory_order_acquire) &&
         connected_.load(std::memory_order_acquire);
}

CameraFault SyntheticCameraSource::fault() const {
  std::lock_guard lock(mutex_);
  return fault_.os_fault;
}

std::string SyntheticCameraSource::fault_message() const {
  std::lock_guard lock(mutex_);
  if (fault_.os_fault == CameraFault::kNone) return "";
  if (!fault_.fault_message.empty()) return fault_.fault_message;
  return std::string(CameraFaultDescription(fault_.os_fault));
}

ClockDomain SyntheticCameraSource::clock_domain() const {
  std::lock_guard lock(mutex_);
  return fault_.clock_domain;
}

bool SyntheticCameraSource::shared_clock() const {
  std::lock_guard lock(mutex_);
  return fault_.clock_domain == ClockDomain::kHostMonotonic &&
         fault_.timestamp_offset_ns == 0;
}

Pose2d SyntheticCameraSource::LatestGroundTruthPose() const {
  std::lock_guard lock(mutex_);
  return latest_truth_;
}

std::optional<Pose2d> SyntheticCameraSource::GroundTruthPoseAt(
    int64_t capture_time_ns, int64_t max_age_ns) const {
  if (capture_time_ns <= 0) return std::nullopt;
  const auto pose_3d = truth_history_.Interpolate(capture_time_ns, max_age_ns);
  if (!pose_3d.has_value()) return std::nullopt;
  return pose_3d->ToPose2d();
}

std::vector<RenderedTagGroundTruth> SyntheticCameraSource::LatestProjectedTags()
    const {
  std::lock_guard lock(mutex_);
  return latest_projected_tags_;
}

void SyntheticCameraSource::SetExternalPoseProvider(
    Options::ExternalPoseProvider provider) {
  std::lock_guard lock(mutex_);
  options_.external_pose_provider = std::move(provider);
}

void SyntheticCameraSource::SetSimTruthProvider(
    Options::SimTruthProvider provider) {
  std::lock_guard lock(mutex_);
  options_.sim_truth_provider = std::move(provider);
}

void SyntheticCameraSource::UpdateCameraModel(
    const gpu_apriltags::CameraModel& model) {
  std::lock_guard lock(mutex_);
  options_.camera_model = model;
}

void SyntheticCameraSource::UpdateFieldLayout(const FieldLayout& layout) {
  std::lock_guard lock(mutex_);
  options_.layout = layout;
  if (options_.auto_recenter_on_layout_change) {
    const DemoOrbitParams orbit = ComputeDemoOrbitForLayout(layout);
    options_.center_x_m = orbit.center_x_m;
    options_.center_y_m = orbit.center_y_m;
    options_.orbit_radius_x_m = orbit.orbit_radius_x_m;
    options_.orbit_radius_y_m = orbit.orbit_radius_y_m;
    options_.yaw_sweep_rad = orbit.yaw_sweep_rad;
  }
}

void SyntheticCameraSource::UpdateExtrinsics(
    const CameraExtrinsics& extrinsics) {
  std::lock_guard lock(mutex_);
  options_.extrinsics = extrinsics;
}

CameraExtrinsics SyntheticCameraSource::GetExtrinsics() const {
  std::lock_guard lock(mutex_);
  return options_.extrinsics;
}

void SyntheticCameraSource::SetTrajectoryEpochNs(int64_t epoch_ns) {
  std::lock_guard lock(mutex_);
  options_.trajectory_epoch_ns = epoch_ns;
}

bool SyntheticCameraSource::UpdateFieldGlbPath(const std::string& path,
                                               std::string* error,
                                               bool validate_file) {
  if (validate_file && !path.empty()) {
    FieldLayout layout_snap;
    {
      std::lock_guard lock(mutex_);
      layout_snap = options_.layout;
    }
    GlbLoadOptions load_opts;
    load_opts.align_layout = &layout_snap;
    FieldSceneMesh probe;
    if (!LoadGlbFromFile(path, load_opts, &probe, error)) {
      return false;
    }
  }
  {
    std::lock_guard lock(mutex_);
    options_.field_glb_path = path;
    ++field_glb_epoch_;
  }
  stop_cv_.notify_all();
  return true;
}

std::string SyntheticCameraSource::ActiveFieldGlbPath() const {
  std::lock_guard lock(mutex_);
  return options_.field_glb_path;
}

void SyntheticCameraSource::SetFaultInjection(
    const SyntheticFaultInjection& fault) {
  bool notify = false;
  ConnectionState next_state = ConnectionState::kConnected;
  std::string next_msg;
  {
    std::lock_guard lock(mutex_);
    const bool was_faulted = (fault_.os_fault != CameraFault::kNone);
    fault_ = fault;
    ++fault_epoch_;
    const bool now_faulted = (fault_.os_fault != CameraFault::kNone);
    if (running_.load(std::memory_order_acquire)) {
      if (now_faulted) {
        connected_.store(false, std::memory_order_release);
        notify = true;
        next_state = (fault_.os_fault == CameraFault::kBusDropped)
                         ? ConnectionState::kDisconnected
                         : ConnectionState::kError;
        next_msg = fault_.fault_message.empty()
                       ? std::string(CameraFaultDescription(fault_.os_fault))
                       : fault_.fault_message;
      } else if (was_faulted) {
        connected_.store(true, std::memory_order_release);
        notify = true;
        next_state = ConnectionState::kConnected;
        next_msg = "synthetic fault cleared";
      }
    }
  }
  stop_cv_.notify_all();
  if (notify) NotifyConn(next_state, next_msg);
}

SyntheticFaultInjection SyntheticCameraSource::GetFaultInjection() const {
  std::lock_guard lock(mutex_);
  return fault_;
}

void SyntheticCameraSource::ClearFaultInjection() {
  SetFaultInjection(SyntheticFaultInjection{});
}

void SyntheticCameraSource::NotifyConn(ConnectionState st,
                                       const std::string& msg) {
  ConnectionCallback cb;
  {
    std::lock_guard lock(mutex_);
    cb = conn_cb_;
  }
  if (cb) cb(st, msg);
}

void SyntheticCameraSource::RunLoop() {
  if (options_.source.on_thread_start) {
    options_.source.on_thread_start("vision_synthetic_capture");
  }
  uint64_t seq = 0;
  const int64_t fallback_t0_ns = steady_now_ns();
  std::vector<uint8_t> pixels;
  std::vector<uint8_t> metal_bgra_scratch;
  std::vector<uint8_t> gray_scratch;
  std::unique_ptr<MetalFieldRenderer> metal_renderer;
  uint64_t synced_glb_epoch = std::numeric_limits<uint64_t>::max();
  std::mt19937_64 direct_rng(options_.render.rng_seed);
  // Monotonic deadline accumulator so OS timer-coalescing wake slack (e.g.
  // ~1-3 ms on macOS) stays a constant phase offset instead of drifting FPS,
  // phase-locked to `options_.trajectory_epoch_ns` when configured so all
  // cameras in a multi-camera synthetic rig capture synchronously.
  auto next_aligned_tick = [](std::chrono::steady_clock::time_point now_tp,
                              int64_t shared_epoch_ns,
                              int64_t period_ns) noexcept
      -> std::chrono::steady_clock::time_point {
    const int64_t safe_period_ns = std::max<int64_t>(1, period_ns);
    if (shared_epoch_ns <= 0) {
      return now_tp + std::chrono::nanoseconds(safe_period_ns);
    }
    const int64_t now_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                               now_tp.time_since_epoch())
                               .count();
    int64_t target_ns = shared_epoch_ns;
    if (now_ns >= shared_epoch_ns) {
      const int64_t k = ((now_ns - shared_epoch_ns) / safe_period_ns) + 1;
      target_ns = shared_epoch_ns + k * safe_period_ns;
    }
    return std::chrono::steady_clock::time_point(
        std::chrono::nanoseconds(target_ns));
  };
  bool has_pacing_deadline = false;
  std::chrono::steady_clock::time_point next_frame_tp{};
  int64_t pacing_period_ns = 0;
  int64_t pacing_epoch_ns = 0;

  while (running_.load(std::memory_order_acquire)) {
    const int64_t wall_now_ns = steady_now_ns();
    const int64_t frame_start =
        options_.clock_fn ? options_.clock_fn() : wall_now_ns;
    double base_fps = kDefaultSyntheticFps;
    double fps = kDefaultSyntheticFps;
    PixelFormat emit_format = PixelFormat::kGray8;
    gpu_apriltags::CameraModel cam;
    CameraExtrinsics ext;
    FieldLayout layout;
    FrameCallback cb;
    SyntheticRenderOptions render_opts;
    SyntheticFaultInjection fault;
    Options::ExternalPoseProvider ext_pose_provider;
    Options::SimTruthProvider sim_truth_provider;
    bool rasterize = true;
    double direct_pixel_noise_std = 0.0;
    bool require_external_truth = false;
    bool use_metal_3d = true;
    std::string field_glb_path;
    uint64_t glb_epoch = 0;
    DemoOrbitParams orbit{};
    double cycle_period_s = kDemoRigCyclePeriodS;
    uint64_t expected_epoch = 0;
    int64_t epoch_ns = fallback_t0_ns;
    int64_t shared_epoch_ns = 0;
    {
      std::lock_guard lock(mutex_);
      fault = fault_;
      expected_epoch = fault_epoch_;
      base_fps = fault.forced_negotiated_mode.has_value()
                     ? fault.forced_negotiated_mode->fps
                     : requested_mode_.fps;
      emit_format = fault.forced_negotiated_mode.has_value()
                        ? fault.forced_negotiated_mode->format
                        : requested_mode_.format;
      if (!IsSupportedSyntheticFormat(emit_format)) {
        emit_format = PixelFormat::kGray8;
      }
      const double mult = (fault.fps_multiplier > 0.0) ? fault.fps_multiplier : 1.0;
      fps = std::clamp(base_fps * mult, kMinSyntheticFps, kMaxSyntheticFps);
      cam = options_.camera_model;
      if (fault.forced_negotiated_mode.has_value() &&
          (static_cast<int>(fault.forced_negotiated_mode->width) != cam.width ||
           static_cast<int>(fault.forced_negotiated_mode->height) != cam.height)) {
        const double sx =
            static_cast<double>(fault.forced_negotiated_mode->width) /
            std::max(1, cam.width);
        const double sy =
            static_cast<double>(fault.forced_negotiated_mode->height) /
            std::max(1, cam.height);
        cam.width = static_cast<int>(fault.forced_negotiated_mode->width);
        cam.height = static_cast<int>(fault.forced_negotiated_mode->height);
        cam.fx *= sx;
        cam.fy *= sy;
        cam.cx *= sx;
        cam.cy *= sy;
      }
      ext = fault.render_extrinsics_override.has_value()
                ? *fault.render_extrinsics_override
                : options_.extrinsics;
      if (options_.sim_mount_error.has_value()) {
        ext = CombineExtrinsics(ext, *options_.sim_mount_error);
      }
      if (fault.inject_extrinsics_offset) {
        ext = CombineExtrinsics(ext, fault.extrinsics_offset);
      }
      layout = options_.layout;
      cb = frame_cb_;
      ext_pose_provider = options_.external_pose_provider;
      sim_truth_provider = options_.sim_truth_provider;
      rasterize = options_.rasterize;
      direct_pixel_noise_std = options_.direct_pixel_noise_std;
      require_external_truth = options_.require_external_truth;
      use_metal_3d = options_.use_metal_3d_renderer;
      field_glb_path = options_.field_glb_path;
      glb_epoch = field_glb_epoch_;
      orbit.center_x_m = options_.center_x_m;
      orbit.center_y_m = options_.center_y_m;
      orbit.orbit_radius_x_m = options_.orbit_radius_x_m;
      orbit.orbit_radius_y_m = options_.orbit_radius_y_m;
      orbit.yaw_sweep_rad = options_.yaw_sweep_rad;
      cycle_period_s = options_.cycle_period_s;
      render_opts = options_.render;
      render_opts.rng_seed = options_.render.rng_seed + seq;
      if (options_.trajectory_epoch_ns > 0) {
        epoch_ns = options_.trajectory_epoch_ns;
        shared_epoch_ns = options_.trajectory_epoch_ns;
      }
    }

    const bool suppress_output =
        fault.freeze_frames || fault.os_fault != CameraFault::kNone;
    if (suppress_output) {
      has_pacing_deadline = false;
      std::unique_lock lock(mutex_);
      stop_cv_.wait_for(
          lock, std::chrono::milliseconds(kSuppressedPollWaitMs), [&]() {
            return !running_.load(std::memory_order_acquire) ||
                   fault_epoch_ != expected_epoch ||
                   (!fault_.freeze_frames &&
                    fault_.os_fault == CameraFault::kNone);
          });
      continue;
    }

    gpu_apriltags::SE3 T_field_robot{};
    Pose2d truth_2d{};
    bool used_external_pose = false;
    int64_t capture_stamp_ns = frame_start;
    if (sim_truth_provider) {
      const SyntheticSimTruth truth = sim_truth_provider(frame_start);
      if (truth.active && IsValidPose3d(truth.robot_pose)) {
        T_field_robot = truth.robot_pose.ToSE3();
        truth_2d = truth.robot_pose.ToPose2d();
        used_external_pose = true;
        if (truth.occlusion_active) {
          render_opts.visible_tag_mask = truth.visible_tag_mask;
        }
        if (truth.truth_time_ns > 0) {
          capture_stamp_ns = truth.truth_time_ns;
        }
      }
    } else if (ext_pose_provider) {
      if (const auto ext_pose = ext_pose_provider(frame_start);
          ext_pose.has_value() && IsValidPose3d(*ext_pose)) {
        T_field_robot = ext_pose->ToSE3();
        truth_2d = ext_pose->ToPose2d();
        used_external_pose = true;
      }
    }
    if (!used_external_pose && require_external_truth) {
      has_pacing_deadline = false;
      using_external_pose_.store(false, std::memory_order_release);
      std::unique_lock lock(mutex_);
      stop_cv_.wait_for(
          lock, std::chrono::milliseconds(kSuppressedPollWaitMs), [&]() {
            return !running_.load(std::memory_order_acquire) ||
                   fault_epoch_ != expected_epoch;
          });
      continue;
    }

    const int64_t period_ns =
        std::llround(static_cast<double>(kNsPerS) / fps);
    if (!has_pacing_deadline || period_ns != pacing_period_ns ||
        shared_epoch_ns != pacing_epoch_ns) {
      next_frame_tp = next_aligned_tick(std::chrono::steady_clock::now(),
                                        shared_epoch_ns, period_ns);
      pacing_period_ns = period_ns;
      pacing_epoch_ns = shared_epoch_ns;
      has_pacing_deadline = true;
    } else {
      next_frame_tp += std::chrono::nanoseconds(period_ns);
    }
    if (!used_external_pose) {
      const double elapsed_s =
          static_cast<double>(wall_now_ns - epoch_ns) * kSecondsPerNs;
      const double phase =
          kTwoPi * elapsed_s / std::max(1.0, cycle_period_s);
      const double rx =
          orbit.center_x_m + orbit.orbit_radius_x_m * std::sin(phase);
      const double ry = orbit.center_y_m +
                        orbit.orbit_radius_y_m * std::sin(2.0 * phase) * 0.5;
      const double ryaw = orbit.yaw_sweep_rad * std::cos(phase);
      truth_2d = Pose2d{rx, ry, ryaw};
      T_field_robot = MakeFieldRobotPose(rx, ry, ryaw, 0.0);
    }

    using_external_pose_.store(used_external_pose, std::memory_order_release);
    const int64_t emitted_capture_ns =
        capture_stamp_ns + fault.timestamp_offset_ns;
    truth_history_.AddSample(emitted_capture_ns,
                             Pose3d::FromSE3(T_field_robot));
    {
      std::lock_guard lock(mutex_);
      latest_truth_ = truth_2d;
    }

    FieldLayout render_layout = layout;
    if (fault.inject_steep_angle_tag) {
      render_layout = MakeSteepAngleTagLayout(layout, T_field_robot, ext);
      render_opts.min_facing_cos = kSteepTagMinFacingCos;
      render_opts.min_tag_edge_px = kSteepTagMinEdgePx;
      render_opts.noise_sigma =
          std::max(render_opts.noise_sigma, kSteepTagMinNoiseSigma);
      render_opts.render_3d_field = false;
    } else if (fault.inject_unknown_tags) {
      render_layout = ShiftTagIds(layout, fault.unknown_tag_id_offset);
      render_opts.render_3d_field =
          (render_layout.length_m > 0.0 && render_layout.width_m > 0.0);
    } else {
      render_opts.render_3d_field =
          (render_layout.length_m > 0.0 && render_layout.width_m > 0.0);
    }

    const size_t bytes_per_px =
        (emit_format == PixelFormat::kBgra8)
            ? kBgraBytesPerPixel
            : ((emit_format == PixelFormat::kRgb8) ? kRgbBytesPerPixel : 1u);
    const size_t pixel_count = static_cast<size_t>(std::max(1, cam.width)) *
                               static_cast<size_t>(std::max(1, cam.height));

    const bool want_metal_for_color =
        (emit_format == PixelFormat::kBgra8 || emit_format == PixelFormat::kRgb8) &&
        render_opts.render_3d_field && use_metal_3d &&
        IsMetalFieldRendererAvailable();
    const bool want_metal_for_glb_gray =
        (emit_format == PixelFormat::kGray8) && !field_glb_path.empty() &&
        render_opts.render_3d_field && use_metal_3d &&
        IsMetalFieldRendererAvailable();
    const bool use_metal_this_frame =
        want_metal_for_color || want_metal_for_glb_gray;

    if (rasterize) {
      if (use_metal_this_frame) {
        if (!metal_renderer) {
          metal_renderer = std::make_unique<MetalFieldRenderer>();
          synced_glb_epoch = std::numeric_limits<uint64_t>::max();
        }
        metal_renderer->SetFieldLayout(render_layout);
        if (synced_glb_epoch != glb_epoch) {
          if (field_glb_path.empty()) {
            metal_renderer->ClearGlbFile();
          } else {
            (void)metal_renderer->LoadGlbFile(field_glb_path);
          }
          synced_glb_epoch = glb_epoch;
        }
        if (emit_format == PixelFormat::kBgra8) {
          metal_renderer->RenderFrame(render_layout, cam, ext, T_field_robot,
                                      render_opts, pixels);
        } else {
          metal_renderer->RenderFrame(render_layout, cam, ext, T_field_robot,
                                      render_opts, metal_bgra_scratch);
          pixels.resize(pixel_count * bytes_per_px);
          if (emit_format == PixelFormat::kRgb8) {
            for (size_t i = 0; i < pixel_count; ++i) {
              const uint8_t* src =
                  metal_bgra_scratch.data() + i * kBgraBytesPerPixel;
              uint8_t* dst = pixels.data() + i * kRgbBytesPerPixel;
              dst[0] = src[2];
              dst[1] = src[1];
              dst[2] = src[0];
            }
          } else {
            for (size_t i = 0; i < pixel_count; ++i) {
              const uint8_t* src =
                  metal_bgra_scratch.data() + i * kBgraBytesPerPixel;
              pixels[i] = static_cast<uint8_t>(
                  (kBt601WeightR * static_cast<uint32_t>(src[2]) +
                   kBt601WeightG * static_cast<uint32_t>(src[1]) +
                   kBt601WeightB * static_cast<uint32_t>(src[0])) >>
                  kBt601ShiftBits);
            }
          }
        }
      } else if (emit_format == PixelFormat::kGray8) {
        RenderFieldTagsGray8(render_layout, cam, ext, T_field_robot, pixels,
                             render_opts);
      } else {
        RenderFieldTagsGray8(render_layout, cam, ext, T_field_robot,
                             gray_scratch, render_opts);
        pixels.resize(pixel_count * bytes_per_px);
        if (emit_format == PixelFormat::kBgra8) {
          for (size_t i = 0; i < pixel_count; ++i) {
            const uint8_t v = gray_scratch[i];
            uint8_t* dst = pixels.data() + i * kBgraBytesPerPixel;
            dst[0] = v;
            dst[1] = v;
            dst[2] = v;
            dst[3] = kOpaqueAlphaByte;
          }
        } else {
          for (size_t i = 0; i < pixel_count; ++i) {
            const uint8_t v = gray_scratch[i];
            uint8_t* dst = pixels.data() + i * kRgbBytesPerPixel;
            dst[0] = v;
            dst[1] = v;
            dst[2] = v;
          }
        }
      }
    } else {
      const size_t expected_bytes = pixel_count * bytes_per_px;
      if (pixels.size() != expected_bytes) {
        pixels.assign(expected_bytes, render_opts.background_gray);
      }
      auto projected = ProjectFieldTags(render_layout, cam, ext, T_field_robot,
                                        render_opts);
      if (direct_pixel_noise_std > 0.0 && std::isfinite(direct_pixel_noise_std)) {
        std::normal_distribution<double> px_noise(0.0, direct_pixel_noise_std);
        for (auto& tag : projected) {
          for (auto& corner : tag.corners_px) {
            corner[0] += px_noise(direct_rng);
            corner[1] += px_noise(direct_rng);
          }
        }
      }
      std::lock_guard lock(mutex_);
      latest_projected_tags_ = std::move(projected);
    }

    bool drop_stale = false;
    {
      std::lock_guard lock(mutex_);
      drop_stale = !running_.load(std::memory_order_acquire) ||
                   fault_.freeze_frames ||
                   fault_.os_fault != CameraFault::kNone ||
                   fault_epoch_ != expected_epoch;
      cb = frame_cb_;
    }

    if (!drop_stale && cb) {
      FrameMetadata meta;
      meta.camera_id = options_.source.camera_id;
      meta.session_id = 1;
      meta.sequence_number = ++seq;
      // Stamp capture_time_ns with capture_stamp_ns so the timestamp matches
      // the exact trajectory/sim instant rendered into the frame.
      const int64_t ts = capture_stamp_ns + fault.timestamp_offset_ns;
      meta.capture_time_ns = ts;
      meta.raw_timestamp_ns = ts;
      meta.clock_domain = fault.clock_domain;
      meta.timestamp_kind = TimestampKind::kExposure;
      meta.mapping_quality = (fault.clock_domain == ClockDomain::kHostMonotonic &&
                              fault.timestamp_offset_ns == 0)
                                 ? TimestampMappingQuality::kExact
                                 : TimestampMappingQuality::kUnsynchronized;
      meta.width = static_cast<uint32_t>(cam.width);
      meta.height = static_cast<uint32_t>(cam.height);
      meta.stride =
          static_cast<uint32_t>(static_cast<size_t>(cam.width) * bytes_per_px);
      meta.format = emit_format;
      cb(Frame::Borrowed(meta, pixels.data(), pixels.size()));
    }

    const auto now_tp = std::chrono::steady_clock::now();
    const auto max_lag =
        std::chrono::nanoseconds(kMaxPacingCatchupPeriods * period_ns);
    if (now_tp > next_frame_tp + max_lag) {
      // Large overrun (e.g. cold .glb load or OS pause): resync onto the shared
      // tick grid instead of emitting a burst of back-to-back catch-up frames.
      next_frame_tp = next_aligned_tick(now_tp, shared_epoch_ns, period_ns);
    } else if (now_tp < next_frame_tp) {
      std::unique_lock lock(mutex_);
      stop_cv_.wait_until(lock, next_frame_tp, [&]() {
        return !running_.load(std::memory_order_acquire) ||
               fault_epoch_ != expected_epoch ||
               (!fault_.forced_negotiated_mode.has_value() &&
                requested_mode_.fps != base_fps);
      });
    }
  }
}

std::vector<SyntheticCameraSource::Options> MakeDemoRigOptions(
    const FieldLayout& layout, uint32_t width, uint32_t height, double fps,
    int camera_count, int64_t trajectory_epoch_ns) {
  const int count = std::clamp(camera_count, 1, kMaxDemoRigCameras);
  const int64_t epoch =
      (trajectory_epoch_ns > 0) ? trajectory_epoch_ns : steady_now_ns();

  // Detect 2026 FRC Rebuilt layout vs built-in Demo Arena so all front & rear
  // cameras have bright multi-tag sightlines on either field!
  const bool is_2026_field = Is2026RebuiltLayout(layout);
  const DemoOrbitParams orbit = ComputeDemoOrbitForLayout(layout);

  // Wide-FOV (~86 deg H-FOV) calibrated Brown-Conrady model typical of FRC OV9281.
  const double fx =
      kDemoRigRefFocalPx * (static_cast<double>(width) / kDemoRigRefWidthPx);
  const double fy =
      kDemoRigRefFocalPx * (static_cast<double>(height) / kDemoRigRefHeightPx);
  const double cx = 0.5 * static_cast<double>(width);
  const double cy = 0.5 * static_cast<double>(height);

  struct CamSpec {
    uint32_t id;
    const char* name;
    const char* stable_key;
    const char* usb_port;
    CameraExtrinsics extrinsics;
    double k1;
    double k2;
  };

  const double rear_yaw_left = is_2026_field ? 172.0 : 152.0;
  const double rear_yaw_right = is_2026_field ? -172.0 : -152.0;
  const double front_pitch = is_2026_field ? -12.0 : -8.0;
  const double rear_pitch = is_2026_field ? -2.0 : -8.0;

  const std::array<CamSpec, 4> specs = {{
      {0, "front-left", "usb-macmini-port1", "USB-C Port 1",
       CameraExtrinsics::FromXyzYprDeg(0.26, 0.22, 0.48, 8.0, front_pitch, 0.0),
       -0.06, 0.015},
      {1, "front-right", "usb-macmini-port2", "USB-C Port 2",
       CameraExtrinsics::FromXyzYprDeg(0.26, -0.22, 0.48, -8.0, front_pitch,
                                       0.0),
       -0.055, 0.012},
      {2, "rear-left", "usb-macmini-port3", "USB-C Port 3",
       CameraExtrinsics::FromXyzYprDeg(-0.26, 0.20, 0.50, rear_yaw_left,
                                       rear_pitch, 0.0),
       -0.065, 0.018},
      {3, "rear-right", "usb-macmini-port4", "USB-C Port 4",
       CameraExtrinsics::FromXyzYprDeg(-0.26, -0.20, 0.50, rear_yaw_right,
                                       rear_pitch, 0.0),
       -0.058, 0.014},
  }};

  std::vector<SyntheticCameraSource::Options> rig;
  rig.reserve(static_cast<size_t>(count));
  for (int i = 0; i < count; ++i) {
    const auto& sp = specs[static_cast<size_t>(i)];
    SyntheticCameraSource::Options opts;
    opts.source.camera_id = sp.id;
    opts.source.name = sp.name;
    opts.source.device_path = std::string("synthetic://") + sp.stable_key;
    opts.source.stable_key = sp.stable_key;
    opts.source.usb_port = sp.usb_port;
    opts.source.width = width;
    opts.source.height = height;
    opts.source.fps = fps;
    opts.source.format = PixelFormat::kGray8;
    opts.source.controls = CameraControls{4.0, 12.0, false, false};

    opts.camera_model = gpu_apriltags::CameraModel::make_brown_conrady(
        fx, fy, cx, cy, static_cast<int>(width), static_cast<int>(height),
        sp.k1, sp.k2, 0.0002, -0.0001);
    opts.extrinsics = sp.extrinsics;
    opts.layout = layout;
    opts.center_x_m = orbit.center_x_m;
    opts.center_y_m = orbit.center_y_m;
    opts.orbit_radius_x_m = orbit.orbit_radius_x_m;
    opts.orbit_radius_y_m = orbit.orbit_radius_y_m;
    opts.yaw_sweep_rad = orbit.yaw_sweep_rad;
    opts.cycle_period_s = kDemoRigCyclePeriodS;
    opts.auto_recenter_on_layout_change = true;
    opts.trajectory_epoch_ns = epoch;
    rig.push_back(std::move(opts));
  }
  return rig;
}

}  // namespace vision
