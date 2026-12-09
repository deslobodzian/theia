#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/camera_source.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/persistence.hpp"
#include "gpu_apriltags/camera_model.hpp"

namespace vision {

// Calibration board geometry defaults and clamping bounds.
inline constexpr int kDefaultAprilGridCols = 6;
inline constexpr int kDefaultAprilGridRows = 4;
inline constexpr int kMinAprilGridDim = 1;
inline constexpr int kMaxAprilGridDim = 20;
inline constexpr double kDefaultAprilGridTagSizeM = 0.10;
inline constexpr double kDefaultAprilGridSpacingRatio = 0.3;
inline constexpr double kMinAprilGridSpacingRatio = 0.05;
inline constexpr double kMaxAprilGridSpacingRatio = 2.0;

// Guided calibration coverage grid (3x3) and sample-diversity defaults.
inline constexpr int kCalibrationCoverageGridDim = 3;
inline constexpr uint32_t kDefaultMinCalibrationSamples = 12;
inline constexpr uint32_t kDefaultMinSolveSamples = 6;
inline constexpr uint32_t kHardMinSolveSamples = 4;
inline constexpr uint32_t kDefaultMinSkewedSamples = 3;
inline constexpr uint32_t kDefaultMinCellsCovered = 7;
inline constexpr uint32_t kMinScaleBucketsRequired = 2;

// Single 2D-3D planar correspondence on the calibration board (board Z = 0).
struct CalibrationPoint {
  double obj_x_m{0.0};
  double obj_y_m{0.0};
  double img_u_px{0.0};
  double img_v_px{0.0};
};

// Describes a known tag mounted on a planar calibration target (Z = 0).
struct CalibrationBoardTag {
  int32_t tag_id{-1};
  double center_x_m{0.0};
  double center_y_m{0.0};
  double tag_size_m{kFrcAprilTagSizeM};
};

// Planar calibration board layout (multi-tag AprilGrid or single AprilTag).
struct CalibrationBoardSpec {
  std::string name{"aprilgrid_6x4"};
  // "aprilgrid" or "single_tag"
  std::string board_type{"aprilgrid"};
  int cols{kDefaultAprilGridCols};
  int rows{kDefaultAprilGridRows};
  double tag_size_m{kDefaultAprilGridTagSizeM};
  double tag_spacing_ratio{kDefaultAprilGridSpacingRatio};
  int32_t first_tag_id{0};
  double default_tag_size_m{kFrcAprilTagSizeM};
  // If empty (single_tag), treats the largest valid detected tag as target.
  std::vector<CalibrationBoardTag> tags;

  static CalibrationBoardSpec MakeSingleTag(
      double tag_size_m = kFrcAprilTagSizeM);
  static CalibrationBoardSpec MakeAprilGrid(int cols, int rows,
                                            double tag_size_m,
                                            double tag_spacing_m,
                                            int32_t first_id = 0);
  static CalibrationBoardSpec MakeAprilGridByRatio(int cols, int rows,
                                                   double tag_size_m,
                                                   double tag_spacing_ratio,
                                                   int32_t first_id = 0);
  nlohmann::json ToJson() const;
};

struct CalibrationFrameSample {
  std::vector<CalibrationPoint> points;
  int64_t timestamp_ns{0};
};

struct CalibrationSessionOptions {
  std::string camera_key;
  uint32_t width{kDefaultCameraWidthPx};
  uint32_t height{kDefaultCameraHeightPx};
  gpu_apriltags::DistortionModel distortion_model{
      gpu_apriltags::DistortionModel::BrownConrady};
  // Calibration target geometry (defaults to 6x4 tag36h11 AprilGrid).
  std::string board_type{"aprilgrid"};
  int cols{kDefaultAprilGridCols};
  int rows{kDefaultAprilGridRows};
  double tag_size_m{kDefaultAprilGridTagSizeM};
  double tag_spacing_ratio{kDefaultAprilGridSpacingRatio};
  int32_t first_tag_id{0};

  uint32_t min_samples{kDefaultMinCalibrationSamples};
  uint32_t min_solve_samples{kDefaultMinSolveSamples};
  uint32_t min_skewed_samples{kDefaultMinSkewedSamples};
  uint32_t min_cells_covered{kDefaultMinCellsCovered};

  CalibrationBoardSpec BuildBoardSpec() const;
};

enum class CalibrationSessionState : uint32_t {
  kIdle = 0,
  kCapturing = 1,
  kSolved = 2,
  kFailed = 3,
};

constexpr std::string_view CalibrationSessionStateToString(
    CalibrationSessionState s) noexcept {
  switch (s) {
    case CalibrationSessionState::kIdle:
      return "idle";
    case CalibrationSessionState::kCapturing:
      return "capturing";
    case CalibrationSessionState::kSolved:
      return "solved";
    case CalibrationSessionState::kFailed:
      return "failed";
  }
  return "idle";
}

struct CalibrationSampleResult {
  bool accepted{false};
  uint64_t sample_id{0};
  std::string reason;
  int cell_row{-1};
  int cell_col{-1};
  std::string scale_bucket;
  bool skewed{false};
  double skew_score{0.0};
  std::string guidance;
};

struct CalibrationSolveResult {
  bool success{false};
  std::string error;
  CalibrationRecord record{};
  uint32_t samples_used{0};
  uint32_t outliers_rejected{0};
  uint32_t total_corners{0};
  std::vector<double> per_view_reproj_error_px;
  bool applied_to_config{false};
  std::string apply_rejected_reason;
};

// Step-by-step guided intrinsic calibration state machine per camera &
// resolution. Tracks 3x3 spatial coverage, scale diversity (near/mid/far),
// and skew/tilt diversity, then solves intrinsics via Zhang (2000) planar
// initialization + Huber-IRLS Schur-complement Levenberg-Marquardt BA
// (supporting Brown-Conrady k1,k2,p1,p2,k3 and Kannala-Brandt fisheye).
class CalibrationSession {
 public:
  CalibrationSession() = default;

  void Start(const CalibrationSessionOptions& options);
  void Start(std::string camera_key, uint32_t width, uint32_t height,
             gpu_apriltags::DistortionModel model =
                 gpu_apriltags::DistortionModel::BrownConrady);

  // Updates real-time board detection feedback for live UI preview without
  // recording a sample.
  void UpdateLivePreview(const std::vector<TagDetection>& tags);

  CalibrationSampleResult AddFrameSample(const CalibrationFrameSample& sample);
  // Uses the session's configured board_spec (AprilGrid or Single Tag).
  CalibrationSampleResult AddTagDetectionsSample(
      const std::vector<TagDetection>& tags, int64_t timestamp_ns = 0);
  // Uses an explicit CalibrationBoardSpec override.
  CalibrationSampleResult AddTagDetectionsSample(
      const std::vector<TagDetection>& tags, const CalibrationBoardSpec& board,
      int64_t timestamp_ns = 0);

  // Computes calibrated CameraModel, reproj_error_px, and Good/Fair/Poor
  // quality label. If `save_target` is non-null, Solve succeeds, and the result
  // is neither "Poor" quality nor from a single-tag board, persists the record
  // into `save_target->calibrations["<width>x<height>"]` and sets
  // `applied_to_config = true`; otherwise leaves `save_target->calibrations`
  // untouched and sets `apply_rejected_reason`.
  CalibrationSolveResult Solve(CameraConfigEntry* save_target = nullptr);

  // Removes a previously accepted sample by stable ID, recomputes coverage grid,
  // scale buckets, and skew counts, clears stale solve results / per-view
  // errors, and transitions state to kIdle (if empty) or kCapturing (if
  // non-empty). Returns false if sample_id was not found.
  bool RemoveSample(uint64_t sample_id);

  void Cancel();

  bool IsActive() const noexcept {
    return state_ == CalibrationSessionState::kCapturing;
  }
  CalibrationSessionState state() const noexcept { return state_; }
  const CalibrationSessionOptions& options() const noexcept { return options_; }
  const CalibrationBoardSpec& board_spec() const noexcept { return board_spec_; }
  uint32_t sample_count() const noexcept {
    return static_cast<uint32_t>(samples_.size());
  }
  const std::array<std::array<uint32_t, kCalibrationCoverageGridDim>,
                   kCalibrationCoverageGridDim>&
  coverage_grid() const noexcept {
    return coverage_grid_;
  }
  uint32_t cells_covered() const noexcept;
  uint32_t scale_near_count() const noexcept { return scale_near_; }
  uint32_t scale_mid_count() const noexcept { return scale_mid_; }
  uint32_t scale_far_count() const noexcept { return scale_far_; }
  uint32_t skewed_count() const noexcept { return skewed_count_; }
  uint32_t flat_count() const noexcept { return flat_count_; }
  bool live_board_detected() const noexcept { return live_board_detected_; }
  uint32_t live_matched_tags() const noexcept { return live_matched_tags_; }
  uint32_t live_matched_corners() const noexcept {
    return live_matched_corners_;
  }
  bool ready_to_solve() const noexcept;
  std::string guidance() const;

  const std::optional<CalibrationSolveResult>& last_result() const noexcept {
    return last_result_;
  }

  nlohmann::json StatusJson() const;

 private:
  struct RecordedSample {
    uint64_t id{0};
    CalibrationFrameSample sample;
    int cell_row{-1};
    int cell_col{-1};
    std::string scale_bucket;
    bool skewed{false};
    double skew_score{0.0};
    double reproj_error_px{kUnknownReprojErrorPx};
  };

  void RecomputeCoverageStats();

  CalibrationSessionOptions options_{};
  CalibrationBoardSpec board_spec_{};
  CalibrationSessionState state_{CalibrationSessionState::kIdle};
  std::vector<RecordedSample> samples_;
  uint64_t next_sample_id_{1};
  std::array<std::array<uint32_t, kCalibrationCoverageGridDim>,
             kCalibrationCoverageGridDim>
      coverage_grid_{};
  uint32_t scale_near_{0};
  uint32_t scale_mid_{0};
  uint32_t scale_far_{0};
  uint32_t skewed_count_{0};
  uint32_t flat_count_{0};
  bool live_board_detected_{false};
  uint32_t live_matched_tags_{0};
  uint32_t live_matched_corners_{0};
  std::optional<CalibrationSolveResult> last_result_;
};

}  // namespace vision
