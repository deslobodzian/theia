#pragma once

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "core/time.hpp"
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"
#include "gpu_apriltags/types.hpp"

namespace vision {

enum class DetectionKind : uint32_t {
  kAprilTag = 0,
  kObject2D = 1,
  kKeypoints = 2,
  kCustom = 3,
  kColorBlob = 4,
};

struct TagDetection {
  int32_t tag_id{-1};
  std::string family{"tag36h11"};
  int32_t hamming{0};
  double decision_margin{0.0};
  // CCW corners: [0] BL, [1] BR, [2] TR, [3] TL in distorted pixel coordinates.
  std::array<std::array<double, 2>, 4> corners_px{};
  std::array<double, 2> center_px{};
  // Optional anisotropic 2x2 per-corner covariance [sxx, sxy, syy].
  std::array<std::array<double, 3>, 4> corner_cov{};
  bool has_corner_cov{false};

  bool valid{true};
  std::string reject_reason;
  double reprojection_error_px{0.0};
  double ambiguity{0.0};
  double range_m{0.0};
  std::optional<gpu_apriltags::SE3> T_cam_tag;
};

// Extensible non-tag detection (e.g. game piece, neural bbox, color blob, keypoints).
struct GenericDetection {
  DetectionKind kind{DetectionKind::kObject2D};
  int32_t id{-1};
  std::string label;
  double confidence{1.0};
  // Axis-aligned bounding box [x, y, width, height] in pixels.
  std::array<double, 4> bbox_px{};
  // Normalized axis-aligned bounding box [x, y, width, height] in [0, 1].
  std::array<double, 4> bbox_norm{};
  // Optional polygon / keypoint coordinates.
  std::vector<std::array<double, 2>> points_px;
  std::map<std::string, double> metrics;
};

struct PoseEstimateResult {
  bool valid{false};
  int64_t timestamp_ns{0};
  Pose3d pose_3d{};
  Pose2d pose_2d{};
  gpu_apriltags::Mat6 cov_6x6 = gpu_apriltags::mat6_zero();
  double x_std_m{0.0};
  double y_std_m{0.0};
  double yaw_std_rad{0.0};
  double reproj_rms_px{0.0};
  double ambiguity_ratio{0.0};
  double log_likelihood_gap{0.0};
  uint32_t tag_count{0};
  uint32_t rejected_tag_count{0};
  bool used_imu_prior{false};
  // Exact yaw Fisher information H_rot[2,2] (rad^-2) contributed by the
  // external IMU prior at the solved pose when `used_imu_prior` is true.
  // Stored per-frame so downstream fusion strips the exact information that
  // was applied rather than re-querying a later gyro interpolation bracket.
  std::optional<double> imu_yaw_info_rad_inv2;
};

// Computes the exact yaw Fisher information H_rot[2, 2] (rad^-2) contributed by
// `prior` at solved pose `T_field_robot`, matching
// gpu_apriltags::refine_robot_pose_lm. Returns std::nullopt if prior parameters
// are invalid or non-finite.
inline std::optional<double> ComputeImuPriorYawInfo(
    const gpu_apriltags::ImuPrior& prior,
    const gpu_apriltags::SE3& T_field_robot) noexcept {
  constexpr double kMinPriorVarianceRad2 = 1e-12;
  constexpr size_t kMat3IdxR22 = 8;
  if (prior.mode == gpu_apriltags::ImuPriorMode::None) return 0.0;

  gpu_apriltags::Mat3 R_prior = gpu_apriltags::mat3_identity();
  gpu_apriltags::Mat3 rot_info = gpu_apriltags::mat3_zero();

  if (prior.mode == gpu_apriltags::ImuPriorMode::OrientationPrior) {
    for (double v : prior.R_field_robot_prior) {
      if (!std::isfinite(v)) return std::nullopt;
    }
    for (double v : prior.rot_cov) {
      if (!std::isfinite(v)) return std::nullopt;
    }
    R_prior = prior.R_field_robot_prior;
    if (!gpu_apriltags::invert_spd_3x3(prior.rot_cov, rot_info)) {
      return std::nullopt;
    }
  } else {
    // ImuPriorMode::PlanarFloorHeadingPrior
    if (!std::isfinite(prior.yaw_rad) ||
        !std::isfinite(prior.sigma_roll_pitch_rad) ||
        !std::isfinite(prior.sigma_yaw_rad) || prior.sigma_yaw_rad <= 0.0 ||
        prior.sigma_roll_pitch_rad <= 0.0) {
      return std::nullopt;
    }
    const gpu_apriltags::Mat3 Rz =
        gpu_apriltags::exp_so3(gpu_apriltags::Vec3{0.0, 0.0, prior.yaw_rad});
    R_prior = gpu_apriltags::mat3_mul(Rz, prior.R_level_reference);
    const double srp2 = std::max(
        prior.sigma_roll_pitch_rad * prior.sigma_roll_pitch_rad,
        kMinPriorVarianceRad2);
    const double syaw2 =
        std::max(prior.sigma_yaw_rad * prior.sigma_yaw_rad,
                 kMinPriorVarianceRad2);
    rot_info[0] = 1.0 / srp2;
    rot_info[4] = 1.0 / srp2;
    rot_info[8] = 1.0 / syaw2;
  }

  const gpu_apriltags::Mat3 dR = gpu_apriltags::mat3_mul(
      gpu_apriltags::mat3_transpose(R_prior), T_field_robot.R);
  const gpu_apriltags::Vec3 e_rot = gpu_apriltags::log_so3(dR);
  const gpu_apriltags::Vec3 neg_e{-e_rot[0], -e_rot[1], -e_rot[2]};
  const gpu_apriltags::Mat3 Jr_inv = gpu_apriltags::left_jacobian_inv_so3(neg_e);
  const gpu_apriltags::Mat3 Jrot = gpu_apriltags::mat3_mul(
      Jr_inv, gpu_apriltags::mat3_transpose(T_field_robot.R));
  const gpu_apriltags::Mat3 IJ = gpu_apriltags::mat3_mul(rot_info, Jrot);
  const gpu_apriltags::Mat3 H_rot =
      gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(Jrot), IJ);
  const double yaw_info = H_rot[kMat3IdxR22];
  if (!std::isfinite(yaw_info) || yaw_info < 0.0) return std::nullopt;
  return yaw_info;
}

// Chi-squared / sigma consistency check between a multi-tag visual yaw estimate
// and an external IMU prior. Returns false when |wrap(visual_yaw - imu_yaw)|
// exceeds `max_sigma * sqrt(visual_yaw_var + imu_yaw_var)`, gating out biased
// gyro priors so they cannot lever-arm robot XY at long range.
inline bool IsImuPriorYawConsistent(
    const gpu_apriltags::ImuPrior& prior,
    const gpu_apriltags::SE3& T_visual,
    double visual_yaw_var_rad2,
    double max_sigma = 3.0) noexcept {
  if (prior.mode == gpu_apriltags::ImuPriorMode::None) return true;
  if (!std::isfinite(visual_yaw_var_rad2) || !(visual_yaw_var_rad2 > 0.0) ||
      !std::isfinite(max_sigma) || !(max_sigma > 0.0)) {
    return true;
  }

  double imu_yaw_rad = 0.0;
  double imu_yaw_var_rad2 = 0.0;
  if (prior.mode == gpu_apriltags::ImuPriorMode::PlanarFloorHeadingPrior) {
    if (!std::isfinite(prior.yaw_rad) || !std::isfinite(prior.sigma_yaw_rad) ||
        !(prior.sigma_yaw_rad > 0.0)) {
      return false;
    }
    imu_yaw_rad = prior.yaw_rad;
    imu_yaw_var_rad2 = prior.sigma_yaw_rad * prior.sigma_yaw_rad;
  } else {
    // OrientationPrior: extract field-frame yaw from R_field_robot_prior and
    // effective yaw variance from ComputeImuPriorYawInfo.
    const double r00 = prior.R_field_robot_prior[0];
    const double r10 = prior.R_field_robot_prior[3];
    if (!std::isfinite(r00) || !std::isfinite(r10)) return false;
    imu_yaw_rad = std::atan2(r10, r00);
    const auto info = ComputeImuPriorYawInfo(prior, T_visual);
    if (!info.has_value() || !(*info > 0.0)) return true;
    imu_yaw_var_rad2 = 1.0 / *info;
  }

  const double vis_yaw_rad = Pose3d::FromSE3(T_visual).ToPose2d().yaw_rad;
  if (!std::isfinite(vis_yaw_rad) || !std::isfinite(imu_yaw_rad)) return true;

  const double d_yaw = std::atan2(std::sin(vis_yaw_rad - imu_yaw_rad),
                                  std::cos(vis_yaw_rad - imu_yaw_rad));
  const double combined_var = visual_yaw_var_rad2 + imu_yaw_var_rad2;
  if (!std::isfinite(combined_var) || !(combined_var > 0.0)) return true;
  return std::abs(d_yaw) <= max_sigma * std::sqrt(combined_var);
}

struct DepthMapResult {
  bool valid{false};
  std::string stage_id;
  std::string runtime;
  uint64_t source_sequence_number{0};
  int64_t source_capture_time_ns{0};
  double infer_time_us{0.0};
  uint32_t width{0};
  uint32_t height{0};
  // "inverse_depth", "meters", or "relative"
  std::string unit{"relative"};
  float min_value{0.0f};
  float max_value{0.0f};
  float center_value{0.0f};
  float p10_value{0.0f};
  float p50_value{0.0f};
  float p90_value{0.0f};
  // Full-resolution row-major float32 depth values shared across copies.
  std::shared_ptr<const std::vector<float>> values;
  // Normalized [x, y, w, h] active image region inside the depth map
  // (un-letterboxing ROI in [0, 1]; [0, 0, 1, 1] when unpadded/stretched).
  double valid_roi_x{0.0};
  double valid_roi_y{0.0};
  double valid_roi_w{1.0};
  double valid_roi_h{1.0};
  uint32_t preview_width{0};
  uint32_t preview_height{0};
  // Compact row-major uint8 heatmap [0..255] (255 = nearest, 0 = farthest).
  std::vector<uint8_t> preview_grid;
};

struct StageExecutionTelemetry {
  std::string stage_id;
  std::string kind;
  std::string execution_mode{"sync"};
  bool success{true};
  std::string error;
  double process_us{0.0};
  double actual_fps{0.0};
  uint64_t source_sequence_number{0};
  int64_t source_capture_time_ns{0};
  uint32_t output_count{0};
};

struct FrameResult {
  uint32_t camera_id{0};
  std::string camera_name{"camera"};
  uint64_t sequence_number{0};
  int64_t capture_time_ns{0};
  double process_time_us{0.0};
  double gpu_time_us{0.0};
  uint32_t width{0};
  uint32_t height{0};
  std::string backend_name;
  bool tracked_with_esm{false};
  bool success{false};
  std::string error_message;

  double frame_age_ms{0.0};
  std::vector<int32_t> unknown_tag_ids;
  bool is_single_tag{false};
  // One of: "multi_tag", "single_tag_low_trust", "single_tag_rejected",
  // "high_ambiguity", "uncalibrated", "no_apriltag", "invalid".
  std::string pose_trust{"invalid"};
  bool high_ambiguity_warning{false};
  bool calibrated_for_resolution{true};

  std::vector<TagDetection> tags;
  std::vector<GenericDetection> objects;
  PoseEstimateResult pose;
  // Optional dense monocular depth map from an enabled ml_depth stage.
  std::optional<DepthMapResult> depth;
  // Per-stage execution latency, mode, error, and time-sync telemetry.
  std::vector<StageExecutionTelemetry> stage_results;

  nlohmann::json ToJson() const;
};

struct BackendDetectionOutput {
  std::vector<TagDetection> tags;
  double gpu_time_us{0.0};
  bool tracked_with_esm{false};
};

// Runtime-tunable detector defaults and validation clamp bounds.
inline constexpr float kMinQuadDecimate = 1.0f;
inline constexpr float kMaxQuadDecimate = 8.0f;
inline constexpr float kDefaultQuadDecimate = 1.0f;
inline constexpr float kMinQuadSigma = 0.0f;
inline constexpr float kMaxQuadSigma = 5.0f;
inline constexpr float kDefaultQuadSigma = 0.0f;
inline constexpr int kMinCpuThreads = 1;
inline constexpr int kMaxCpuThreads = 16;
inline constexpr int kDefaultCpuThreads = 2;
inline constexpr int kMinHamming = 0;
inline constexpr int kMaxHamming = 3;
inline constexpr int kDefaultMaxHamming = 1;
inline constexpr double kMinDecisionMargin = 0.0;
inline constexpr double kMaxDecisionMargin = 200.0;
inline constexpr double kDefaultMinDecisionMargin = 25.0;
inline constexpr uint32_t kMinTagPx = 6u;
inline constexpr uint32_t kMaxTagPx = 200u;
inline constexpr uint32_t kDefaultMinTagPx = 14u;

// Default pose-validation gates, validation bounds, covariance floors, and
// planar floor priors.
inline constexpr double kMinMaxTagRangeM = 0.5;
inline constexpr double kMaxMaxTagRangeM = 20.0;
inline constexpr double kDefaultMaxTagRangeM = 8.0;
inline constexpr double kMinSingleTagAmbiguity = 0.01;
inline constexpr double kMaxSingleTagAmbiguity = 1.0;
inline constexpr double kDefaultMaxSingleTagAmbiguity = 0.25;
inline constexpr double kMinHighAmbiguityWarningThreshold = 0.0;
inline constexpr double kMaxHighAmbiguityWarningThreshold = 1.0;
inline constexpr double kDefaultHighAmbiguityWarningThreshold = 0.15;
inline constexpr double kMinSingleTagTrustScale = 0.05;
inline constexpr double kMaxSingleTagTrustScale = 1.0;
inline constexpr double kDefaultSingleTagTrustScale = 0.35;
inline constexpr double kMinMaxReprojErrorPx = 0.5;
inline constexpr double kMaxMaxReprojErrorPx = 25.0;
inline constexpr double kDefaultMaxReprojErrorPx = 3.5;
inline constexpr double kDefaultCornerSigmaPx = 0.5;
// Systematic corner-error floor (px) folded in quadrature into GPU Fisher
// corner covariances to account for residual lens distortion and real FRC
// field tag placement tolerances (~3-6 mm). Keeps multi-tag chi2 outlier gating
// (threshold 25.0, 8 DOF) from rejecting valid ~0.5 px edge tags while still
// rejecting genuinely corrupted >= 2.5 px tags (chi2 >= 123).
inline constexpr double kCornerSystematicSigmaPx = 0.45;
inline constexpr double kCornerSystematicVarPx2 =
    kCornerSystematicSigmaPx * kCornerSystematicSigmaPx;
// Upper cap on calibration-RMS-informed corner floor (matches Poor cal ceiling).
inline constexpr double kMaxEffectiveCornerSigmaFloorPx = 0.80;

inline double EffectiveCornerSystematicSigmaPx(
    double calibration_reproj_error_px) noexcept {
  if (!std::isfinite(calibration_reproj_error_px) ||
      calibration_reproj_error_px <= 0.0) {
    return kCornerSystematicSigmaPx;
  }
  return std::clamp(calibration_reproj_error_px, kCornerSystematicSigmaPx,
                    kMaxEffectiveCornerSigmaFloorPx);
}
// ~1.0 deg camera mount angular uncertainty and 1 cm translational uncertainty.
inline constexpr double kDefaultMountAngleStdRad = 0.0175;
inline constexpr double kDefaultMountTranslationStdM = 0.01;
// Minimum per-axis pose uncertainty floors for downstream robot fusion.
inline constexpr double kDefaultMinXyStdM = 0.02;
inline constexpr double kDefaultMinYawStdRad = 0.02;
inline constexpr double kDefaultFloorZM = 0.0;
inline constexpr double kDefaultFloorZStdM = 0.05;
inline constexpr double kDefaultFloorTiltStdRad = 0.05;
// Field-bounds margin, airborne Z limit, and max robot tilt sanity gates.
inline constexpr double kDefaultFieldMarginM = 0.5;
inline constexpr double kDefaultMaxRobotZM = 0.35;
inline constexpr double kDefaultMaxRobotTiltRad = 0.35;

// Runtime-tunable detector parameters shared across GPU and CPU backends.
struct DetectorSettings {
  // "auto" (Metal Dense on macOS, CPU on Linux), "metal", "dense", "sparse",
  // "esm", "cpu"
  std::string backend{"auto"};
  std::string family{"tag36h11"};
  float quad_decimate{kDefaultQuadDecimate};
  float quad_sigma{kDefaultQuadSigma};
  int cpu_threads{kDefaultCpuThreads};
  bool refine_edges{true};
  bool refine_photometric_interior{true};
  bool allow_contiguous_3bit{true};
  int max_hamming{kDefaultMaxHamming};
  double min_decision_margin{kDefaultMinDecisionMargin};
  uint32_t min_tag_px{kDefaultMinTagPx};
  // GPU pipeline execution modes (ignored on CPU backend).
  gpu_apriltags::PipelineMode gpu_pipeline_mode{
      gpu_apriltags::PipelineMode::DenseAprilTag3};
  gpu_apriltags::RoiMode gpu_roi_mode{
      gpu_apriltags::RoiMode::AutoTileFilter};
  // Pose-validation and single-tag trust gates (applied in AprilTagStage and
  // FusionEngine; changing these never triggers a detector backend rebuild).
  double max_single_tag_ambiguity{kDefaultMaxSingleTagAmbiguity};
  double high_ambiguity_warning_threshold{
      kDefaultHighAmbiguityWarningThreshold};
  bool reject_single_tag_poses{false};
  double single_tag_trust_scale{kDefaultSingleTagTrustScale};
  double max_tag_range_m{kDefaultMaxTagRangeM};
  double max_reproj_error_px{kDefaultMaxReprojErrorPx};

  nlohmann::json ToJson() const;
  void ApplyJsonPatch(const nlohmann::json& j);
  bool operator==(const DetectorSettings&) const = default;
};

// Compares only AprilTag detector engine parameters (ignoring pose-validation
// and single-tag trust gates) so pose-gate edits skip GPU/CPU backend rebuilds.
inline bool DetectorEngineSettingsEqual(const DetectorSettings& a,
                                        const DetectorSettings& b) noexcept {
  return a.backend == b.backend && a.family == b.family &&
         a.quad_decimate == b.quad_decimate && a.quad_sigma == b.quad_sigma &&
         a.cpu_threads == b.cpu_threads && a.refine_edges == b.refine_edges &&
         a.refine_photometric_interior == b.refine_photometric_interior &&
         a.allow_contiguous_3bit == b.allow_contiguous_3bit &&
         a.max_hamming == b.max_hamming &&
         a.min_decision_margin == b.min_decision_margin &&
         a.min_tag_px == b.min_tag_px &&
         a.gpu_pipeline_mode == b.gpu_pipeline_mode &&
         a.gpu_roi_mode == b.gpu_roi_mode;
}

// Abstract tag detector backend (Metal GPU via gpu-apriltags, or CPU AprilTag).
class DetectorBackend {
 public:
  virtual ~DetectorBackend() = default;
  virtual std::string name() const = 0;
  virtual bool is_gpu() const = 0;
  virtual BackendDetectionOutput Detect(
      const uint8_t* gray, uint32_t width, uint32_t height, uint32_t stride,
      const gpu_apriltags::CameraModel& camera) = 0;
  // Zero-copy entry point carrying the page-rounded backing allocation capacity
  // of `gray` in bytes (0 when unknown/unaligned). Backends supporting
  // zero-copy GPU wrapping override DetectWithBacking().
  BackendDetectionOutput Detect(const uint8_t* gray, uint32_t width,
                                uint32_t height, uint32_t stride,
                                const gpu_apriltags::CameraModel& camera,
                                size_t backing_bytes) {
    return DetectWithBacking(gray, width, height, stride, camera,
                             backing_bytes);
  }
  virtual BackendDetectionOutput DetectWithBacking(
      const uint8_t* gray, uint32_t width, uint32_t height, uint32_t stride,
      const gpu_apriltags::CameraModel& camera, size_t /*backing_bytes*/) {
    return Detect(gray, width, height, stride, camera);
  }
  virtual void UpdateSettings(const DetectorSettings& settings) = 0;
};

class PipelineStage;

inline constexpr size_t kMaxPipelineStages = 16;

// Async stage cache expiration defaults and validation bounds (milliseconds).
inline constexpr double kDefaultStageMaxResultAgeMs = 1000.0;
inline constexpr double kMinStageMaxResultAgeMs = 10.0;
inline constexpr double kMaxStageMaxResultAgeMs = 60'000.0;
// Per-stage rate limiting bounds (Hz; 0.0 = unlimited / full camera FPS).
// Non-zero rate limits must be >= 0.01 Hz so 1e9 / target_fps never overflows
// int64_t nanoseconds.
inline constexpr double kDefaultStageTargetFps = 0.0;
inline constexpr double kMinStageTargetFps = 0.0;
inline constexpr double kMinPositiveStageTargetFps = 0.01;
inline constexpr double kMaxStageTargetFps = 240.0;

inline bool IsValidStageExecutionMode(std::string_view mode) noexcept {
  return mode == "sync" || mode == "async";
}

inline bool IsValidStageMaxResultAgeMs(double age_ms) noexcept {
  return std::isfinite(age_ms) && age_ms >= kMinStageMaxResultAgeMs &&
         age_ms <= kMaxStageMaxResultAgeMs;
}

inline bool IsValidStageTargetFps(double target_fps) noexcept {
  if (!std::isfinite(target_fps)) return false;
  if (target_fps == kMinStageTargetFps) return true;
  return target_fps >= kMinPositiveStageTargetFps &&
         target_fps <= kMaxStageTargetFps;
}

struct PipelineStageSpec {
  std::string id;
  std::string kind;  // "apriltag" | "ml_object" | "ml_depth" | "color" | "custom"
  bool enabled{true};
  // "sync" (fork/join per frame) or "async" (non-blocking newest-wins lane).
  std::string execution_mode{"sync"};
  // Maximum age (ms) before a cached async/throttled output expires as stale.
  double max_result_age_ms{kDefaultStageMaxResultAgeMs};
  // Optional per-stage dispatch rate cap in Hz (0.0 = unlimited / full FPS).
  double target_fps{kDefaultStageTargetFps};
  nlohmann::json config = nlohmann::json::object();

  bool operator==(const PipelineStageSpec&) const = default;
  nlohmann::json ToJson() const;
};

using StageFactory =
    std::function<std::shared_ptr<PipelineStage>(const PipelineStageSpec&)>;

inline std::vector<PipelineStageSpec> DefaultPipelineStageSpecs() {
  return {PipelineStageSpec{
      .id = "apriltag",
      .kind = "apriltag",
      .enabled = true,
      .config = nlohmann::json::object(),
  }};
}

// Custom object / ML detector hook users can register on VisionPipeline.
using CustomDetectorHook = std::function<std::vector<GenericDetection>(
    const Frame& frame, const uint8_t* gray)>;

struct PipelineConfig {
  uint32_t camera_id{0};
  std::string camera_name{"camera"};
  DetectorSettings detector{};
  std::vector<PipelineStageSpec> pipeline_stages = DefaultPipelineStageSpecs();
  gpu_apriltags::CameraModel camera_model{};
  std::optional<CameraExtrinsics> extrinsics{std::nullopt};
  FieldLayout layout{};

  [[nodiscard]] bool HasValidExtrinsics() const noexcept {
    return vision::HasValidExtrinsics(extrinsics);
  }

  // Validation & covariance floors
  double max_tag_range_m{kDefaultMaxTagRangeM};
  double max_single_tag_ambiguity{kDefaultMaxSingleTagAmbiguity};
  double high_ambiguity_warning_threshold{kDefaultHighAmbiguityWarningThreshold};
  double max_reproj_error_px{kDefaultMaxReprojErrorPx};
  double default_corner_sigma_px{kDefaultCornerSigmaPx};
  double mount_angle_std_rad{kDefaultMountAngleStdRad};
  double mount_translation_std_m{kDefaultMountTranslationStdM};
  double min_xy_std_m{kDefaultMinXyStdM};
  double min_yaw_std_rad{kDefaultMinYawStdRad};
  bool enforce_calibrated_size{true};
  // Set false when no calibration exists for the active camera resolution.
  // 2D tag detection still runs (enabling guided calibration capture), while
  // 3D pose output is suppressed with pose_trust = "uncalibrated".
  bool calibrated{true};
  // Active per-resolution calibration RMS (px); <= 0 uses
  // kCornerSystematicSigmaPx as the systematic corner-error floor.
  double calibration_reproj_error_px{0.0};

  // Optional planar floor prior when no external IMU prior is provided.
  bool use_floor_constraint_without_imu{true};
  double floor_z_m{kDefaultFloorZM};
  double floor_z_std_m{kDefaultFloorZStdM};
  double floor_tilt_std_rad{kDefaultFloorTiltStdRad};

  // Field-bounds, airborne Z, and robot tilt sanity rejection gates.
  bool enable_pose_sanity_gates{true};
  double field_margin_m{kDefaultFieldMarginM};
  double max_robot_z_m{kDefaultMaxRobotZM};
  double max_robot_tilt_rad{kDefaultMaxRobotTiltRad};

  // Exposure-midpoint & latency bias correction applied in ProcessFrame().
  // Consumers that perform their own CaptureMidpoint() (e.g. talOS CameraNode)
  // set correct_capture_midpoint = false to avoid double-subtraction.
  bool correct_capture_midpoint{true};
  double latency_offset_ms{0.0};

  ThreadInitHook on_thread_start{};
};

// Unified, thread-safe, modern vision pipeline:
//   Frame -> Backend (gpu-apriltags Metal or CPU AprilTag) -> Filter ->
//   FP64 Pose Solver (IPPE / SQPnP / IMU MAP / Rolling Shutter) -> FrameResult
class VisionPipeline {
 public:
  explicit VisionPipeline(PipelineConfig config,
                          std::shared_ptr<DetectorBackend> custom_backend = nullptr);
  ~VisionPipeline();

  VisionPipeline(const VisionPipeline&) = delete;
  VisionPipeline& operator=(const VisionPipeline&) = delete;

  // Processes one frame through detection, tag validation, and pose solving.
  // When `config.correct_capture_midpoint` is true, computes
  // `effective_capture_ns = CaptureMidpoint(...)` once and stores it in both
  // `FrameResult::capture_time_ns` and `FrameResult::pose.timestamp_ns`.
  // Any `imu_prior` (e.g. from `GyroHistoryBuffer::Interpolate`) passed to
  // ProcessFrame must be queried at this exact exposure-midpoint timestamp in
  // the host monotonic `steady_now_ns()` domain.
  FrameResult ProcessFrame(
      const Frame& frame,
      const gpu_apriltags::ImuPrior* imu_prior = nullptr,
      const gpu_apriltags::RollingShutterMotion* rolling_shutter = nullptr);

  // Register an additional detector (e.g. game-piece / color / ONNX detector)
  // whose GenericDetections are fused into FrameResult::objects.
  void AddCustomDetector(std::string name, CustomDetectorHook hook);

  // Runtime swappable pipeline stage API (thread-safe; never blocks on
  // ProcessFrame()).
  void SetStages(std::vector<std::shared_ptr<PipelineStage>> stages);
  bool ConfigureStagesFromSpecs(const std::vector<PipelineStageSpec>& specs,
                                std::string* error = nullptr);
  void RegisterStageFactory(std::string kind, StageFactory factory);
  std::vector<std::shared_ptr<PipelineStage>> GetStagesSnapshot() const;

  // Runtime reconfiguration (safe to call from HTTP/WebSocket control thread).
  void UpdateDetectorSettings(const DetectorSettings& settings);
  void UpdateCameraModel(const gpu_apriltags::CameraModel& camera_model);
  void UpdateCalibration(const gpu_apriltags::CameraModel& camera_model,
                         bool calibrated,
                         double calibration_reproj_error_px = 0.0);
  void SetCalibrated(bool calibrated);
  void UpdateExtrinsics(std::optional<CameraExtrinsics> extrinsics);
  void UpdateFieldLayout(const FieldLayout& layout);
  void UpdateLatencyOffsetMs(double latency_offset_ms);

  PipelineConfig GetConfigSnapshot() const;
  std::string ActiveBackendName() const;
  uint64_t frame_size_rejected_count() const noexcept;

  static bool IsGpuBackendAvailable() noexcept;

 private:
  struct AsyncStageLane;
  struct StageRuntimeState;
  class SyncStagePool;

  struct StageSlot {
    std::shared_ptr<PipelineStage> stage;
    std::string stage_id;
    std::string kind;
    std::string execution_mode{"sync"};
    double max_result_age_ms{kDefaultStageMaxResultAgeMs};
    double target_fps{kDefaultStageTargetFps};
    std::shared_ptr<AsyncStageLane> async_lane;
    std::shared_ptr<StageRuntimeState> runtime_state;
  };

  void InitializeStagesLocked(const PipelineConfig& cfg,
                              std::shared_ptr<DetectorBackend> custom_backend);
  std::shared_ptr<PipelineStage> CreateStageForSpecLocked(
      const PipelineStageSpec& spec, std::string* error) const;
  static void StopAsyncLanes(std::vector<StageSlot>& slots);

  // config_mu_ protects configuration, stage slots, custom detector hooks, and
  // cached backend metadata and is NEVER held across Detect(), ML inference,
  // model Load(), or AsyncStageLane worker thread joins.
  mutable std::mutex config_mu_;
  PipelineConfig config_;
  std::vector<StageSlot> stage_slots_;
  std::vector<std::pair<std::string, CustomDetectorHook>> custom_detectors_;
  std::map<std::string, StageFactory, std::less<>> stage_factories_;
  std::string active_backend_name_{"none"};
  bool custom_backend_injected_{false};
  std::shared_ptr<DetectorBackend> injected_backend_;
  uint64_t detector_settings_version_{0};

  // process_mu_ serializes ProcessFrame() execution, sync worker pool access,
  // and grayscale scratch buffer access.
  mutable std::mutex process_mu_;
  std::unique_ptr<SyncStagePool> sync_pool_;
  AlignedByteBuffer gray_scratch_;
  std::atomic<uint64_t> frame_size_rejected_count_{0};
};

}  // namespace vision
