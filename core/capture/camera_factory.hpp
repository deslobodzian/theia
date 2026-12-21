#pragma once

#include <atomic>
#include <condition_variable>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include "core/camera_source.hpp"
#include "core/field_layout.hpp"
#include "core/pose_history.hpp"

namespace vision {

// Enumerates native OS capture devices (AVFoundation on macOS, V4L2 on Linux).
std::vector<CaptureDevice> EnumerateCaptureDevices();

// Creates a native OS camera source for the given configuration.
std::unique_ptr<CameraSource> CreatePlatformCameraSource(
    const CameraSourceConfig& config);

// Clean, deterministic fault-injection configuration for SyntheticCameraSource
// supporting all production FRC vision failure scenarios in tests & live demo.
struct SyntheticFaultInjection {
  CameraFault os_fault{CameraFault::kNone};
  std::string fault_message;
  bool freeze_frames{false};  // Simulates unplug / bus drop / stalled pipeline
  double fps_multiplier{1.0};  // e.g. 0.5 for half requested FPS
  std::optional<CameraMode> forced_negotiated_mode;
  bool ignore_manual_exposure{false};
  bool manual_exposure_supported{true};
  bool manual_gain_supported{true};
  double forced_actual_exposure_ms{kDefaultFallbackExposureMs};
  // Simulates bumped mount / multi-camera pose disagreement.
  bool inject_extrinsics_offset{false};
  CameraExtrinsics extrinsics_offset{};
  // Simulates two identical cameras swapped onto different physical USB ports.
  std::optional<CameraExtrinsics> render_extrinsics_override;
  // Simulates single tag observed at steep oblique angle (high IPPE ambiguity).
  bool inject_steep_angle_tag{false};
  // Simulates wrong field layout by shifting rendered tag IDs outside layout.
  bool inject_unknown_tags{false};
  int32_t unknown_tag_id_offset{50};
  // Clock domain / cross-camera timestamp skew simulation.
  ClockDomain clock_domain{ClockDomain::kHostMonotonic};
  int64_t timestamp_offset_ns{0};
};

// Optional external simulation truth sample (6-DoF chassis pose + MuJoCo
// 64-bit AprilTag visibility bitmask) provided by host frameworks like talOS.
struct SyntheticSimTruth {
  bool active{false};
  Pose3d robot_pose{};
  uint64_t visible_tag_mask{0};
  bool occlusion_active{false};
  // Optional host-monotonic sample timestamp (ns); when > 0, stamped directly
  // onto the synthetic frame so observations align with the exact truth tick.
  int64_t truth_time_ns{0};
};

// Synthetic animated 3D AprilTag camera source for testing and live demo mode.
class SyntheticCameraSource final : public CameraSource {
 public:
  struct Options {
    CameraSourceConfig source{};
    gpu_apriltags::CameraModel camera_model =
        gpu_apriltags::CameraModel::make_pinhole(820.0, 820.0, 640.0, 360.0,
                                                 1280, 720);
    CameraExtrinsics extrinsics =
        CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.45, 0.0, -5.0, 0.0);
    FieldLayout layout = MakeDefaultDemoFieldLayout();
    SyntheticRenderOptions render{};
    // Optional glTF 2.0 .glb 3D field model path rendered by MetalFieldRenderer
    // (empty uses the built-in procedural 3D PBR FRC field mesh).
    std::string field_glb_path;
    // Use Apple Silicon Metal PBR 3D renderer when emitting color frames
    // (BGRA8/RGB8) or when an explicit .glb field mesh is active.
    bool use_metal_3d_renderer{true};
    // When false, skips full pixel rasterization and populates lightweight
    // projected tag ground truth (for headless/CI direct-projection solving).
    bool rasterize{true};
    // Optional Gaussian pixel jitter (px) applied to corners when rasterize=false.
    double direct_pixel_noise_std{0.0};
    // Optional physical mount error applied only to simulated rendering/projection
    // (while the solver uses believed `extrinsics`).
    std::optional<CameraExtrinsics> sim_mount_error;
    // When true, pauses frame emission instead of falling back to the built-in
    // demo orbit whenever sim_truth_provider / external_pose_provider is inactive.
    bool require_external_truth{false};
    // Center of smooth demo motion on the field (meters).
    double center_x_m{2.8};
    double center_y_m{4.0};
    double orbit_radius_x_m{0.85};
    double orbit_radius_y_m{0.75};
    double yaw_sweep_rad{0.28};
    double cycle_period_s{12.0};
    // When true, UpdateFieldLayout() automatically updates the built-in orbit
    // center/radii/sweep to match the new layout's origin convention and tags.
    bool auto_recenter_on_layout_change{false};
    // Optional shared monotonic epoch (ns) so multi-camera synthetic rigs move
    // in lockstep on the exact same robot trajectory.
    int64_t trajectory_epoch_ns{0};
    // Optional external ground-truth robot pose provider (host monotonic
    // capture_time_ns -> field-relative robot Pose3d), e.g. driven by WPILib
    // desktop sim over NT4 `<prefix>/sim/robot_pose`. Falls back to the
    // built-in demo orbit whenever unset or returning std::nullopt.
    using ExternalPoseProvider =
        std::function<std::optional<Pose3d>(int64_t capture_time_ns)>;
    ExternalPoseProvider external_pose_provider;
    // Richer external sim truth provider carrying 6-DoF Pose3d + optional
    // 64-bit tag occlusion mask + truth timestamp (supersedes
    // external_pose_provider when set).
    using SimTruthProvider =
        std::function<SyntheticSimTruth(int64_t capture_time_ns)>;
    SimTruthProvider sim_truth_provider;
    // Optional injectable host monotonic clock (ns) for frame capture
    // timestamps (defaults to steady_now_ns()). Keeps synthetic capture
    // timestamps aligned with injectable test clocks.
    std::function<int64_t()> clock_fn;
  };

  explicit SyntheticCameraSource(Options options);
  ~SyntheticCameraSource() override;

  uint32_t camera_id() const override { return options_.source.camera_id; }
  std::string device_id() const override {
    return options_.source.device_path.empty() ? "synthetic"
                                               : options_.source.device_path;
  }
  std::string name() const override { return options_.source.name; }
  std::string stable_key() const override {
    if (!options_.source.stable_key.empty()) return options_.source.stable_key;
    return device_id();
  }
  std::string usb_port() const override { return options_.source.usb_port; }

  std::vector<CameraMode> SupportedModes() const override;
  CameraMode CurrentMode() const override;
  CameraMode RequestedMode() const override;
  CameraMode NegotiatedMode() const override;
  bool SetMode(const CameraMode& mode) override;

  CameraControls GetControls() const override;
  bool SetControls(const CameraControls& controls) override;
  ControlCapabilities GetControlCapabilities() const override;
  ControlReadback GetActualControls() const override;

  void SetFrameCallback(FrameCallback callback) override;
  void SetConnectionCallback(ConnectionCallback callback) override;

  bool Start() override;
  void Stop() override;
  bool IsRunning() const override;
  bool IsConnected() const override;

  CameraFault fault() const override;
  std::string fault_message() const override;
  ClockDomain clock_domain() const override;
  bool shared_clock() const override;

  // Returns the synthetic ground-truth robot pose at the latest emitted frame.
  Pose2d LatestGroundTruthPose() const;
  // Returns the synthetic ground-truth robot pose matched/interpolated at
  // `capture_time_ns` from the bounded timestamped truth ring buffer.
  std::optional<Pose2d> GroundTruthPoseAt(
      int64_t capture_time_ns,
      int64_t max_age_ns = kDefaultSimPoseMaxAgeNs) const;
  // Returns the projected AprilTags computed on the latest non-rasterized frame.
  std::vector<RenderedTagGroundTruth> LatestProjectedTags() const;
  bool UsingExternalPose() const noexcept {
    return using_external_pose_.load(std::memory_order_acquire);
  }
  void SetExternalPoseProvider(Options::ExternalPoseProvider provider);
  void SetSimTruthProvider(Options::SimTruthProvider provider);
  void UpdateCameraModel(const gpu_apriltags::CameraModel& model);
  void UpdateFieldLayout(const FieldLayout& layout);
  void UpdateExtrinsics(const CameraExtrinsics& extrinsics);
  CameraExtrinsics GetExtrinsics() const;
  void SetTrajectoryEpochNs(int64_t epoch_ns);
  // Loads/switches the active 3D .glb field model path (empty string reverts
  // to the built-in procedural 3D PBR field). When `validate_file` is true,
  // validates the .glb off-lock and fails closed without mutating state if the
  // file is missing or malformed. Callers that already validated the file
  // off-lock (e.g. before entering a source-holder lock) may pass
  // `validate_file = false` to avoid blocking disk I/O under an outer mutex.
  bool UpdateFieldGlbPath(const std::string& path,
                          std::string* error = nullptr,
                          bool validate_file = true);
  std::string ActiveFieldGlbPath() const;

  // Clean fault injection controls for tests and live demo scenarios.
  void SetFaultInjection(const SyntheticFaultInjection& fault);
  SyntheticFaultInjection GetFaultInjection() const;
  void ClearFaultInjection();

 private:
  void RunLoop();
  void NotifyConn(ConnectionState st, const std::string& msg);

  Options options_;
  std::mutex lifecycle_mu_;
  mutable std::mutex mutex_;
  std::condition_variable stop_cv_;
  uint64_t fault_epoch_{0};
  uint64_t field_glb_epoch_{0};
  CameraMode requested_mode_;
  CameraMode negotiated_mode_;
  CameraControls controls_;
  SyntheticFaultInjection fault_{};
  FrameCallback frame_cb_;
  ConnectionCallback conn_cb_;
  Pose2d latest_truth_{};
  PoseHistoryBuffer truth_history_{kDefaultSimPoseHistoryCapacity};
  std::vector<RenderedTagGroundTruth> latest_projected_tags_;
  std::atomic<bool> using_external_pose_{false};
  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  std::thread thread_;
};

// Builds a synchronized 2–4 camera synthetic FRC rig ("front-left",
// "front-right", "rear-left", "rear-right") with stable keys
// "usb-macmini-port1".."usb-macmini-port4" and distinct mounts.
std::vector<SyntheticCameraSource::Options> MakeDemoRigOptions(
    const FieldLayout& layout = MakeDefaultDemoFieldLayout(),
    uint32_t width = kDefaultCameraWidthPx,
    uint32_t height = kDefaultCameraHeightPx, double fps = 30.0,
    int camera_count = 4, int64_t trajectory_epoch_ns = 0);

}  // namespace vision
