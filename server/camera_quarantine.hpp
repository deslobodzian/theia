#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include "core/field_layout.hpp"

namespace vision::server {

// Sustained pose-residual thresholds for online bumped-camera quarantine.
inline constexpr double kQuarantineResidualThresholdM = 0.15;    // 15 cm
inline constexpr double kQuarantineResidualThresholdDeg = 4.0;   // 4.0 deg
// Consecutive disagreeing frames required before latching quarantine so a
// single transient false tag decode never quarantines a healthy camera.
inline constexpr uint32_t kQuarantineMinConsecutiveFrames = 15u;
// Exponential moving average smoothing factor for reported quarantine bias.
inline constexpr double kQuarantineEwmaAlpha = 0.25;
// Field-aligned gyro disambiguation bounds for 2-camera disagreement: one
// camera must track the robot gyro within kQuarantineGyroGoodTolDeg while the
// bumped sibling diverges by at least kQuarantineGyroBadTolDeg.
inline constexpr double kQuarantineGyroGoodTolDeg = 2.0;
inline constexpr double kQuarantineGyroBadTolDeg = 6.0;

// Maximum uncompensated inter-camera capture spread (ms) allowed before
// failing closed on quarantine evaluation during potential robot motion
// (at 4 m/s, 25 ms produces <= 0.10 m < 0.15 m residual threshold).
inline constexpr double kQuarantineMaxUncompensatedSpreadMs = 25.0;

struct QuarantineCameraSample {
  std::string stable_key;
  Pose2d pose_2d{};
  uint64_t sequence_number{0};
  bool valid{false};
  int64_t capture_time_ns{0};
  // Optional field-aligned robot gyro yaw interpolated at THIS camera's own
  // capture_time_ns (eliminates rotational lag error in 2-camera tie-breaking).
  std::optional<double> aligned_gyro_yaw_rad{std::nullopt};
  // True when pose_2d has already been SE(2) motion-compensated to a common
  // reference timestamp using chassis velocity + gyro history.
  bool motion_compensated{false};
};

struct CameraQuarantineState {
  bool quarantined{false};
  std::string reason;
  uint32_t consecutive_bad_frames{0};
  double ewma_residual_m{0.0};
  double ewma_residual_deg{0.0};
  bool has_ewma{false};
  uint64_t last_evaluated_seq{0};
};

// Stateful online detector for physically bumped / misaligned cameras.
// Fails closed against ambiguous 2-camera disagreements (never guesses without
// a field-aligned gyro tie-breaker) and ties between disjoint sibling clusters.
// Latched quarantines persist until explicitly cleared or the camera's
// extrinsics are updated.
class CameraQuarantineMonitor {
 public:
  // Evaluates fresh valid per-camera poses for one fusion tick and returns the
  // stable keys of any cameras that newly transitioned into quarantine on this
  // tick. Pass `aligned_gyro_yaw_rad` ONLY when the robot gyro prior is enabled
  // and field-aligned.
  std::vector<std::string> Update(
      const std::vector<QuarantineCameraSample>& samples,
      std::optional<double> aligned_gyro_yaw_rad = std::nullopt,
      double cluster_threshold_m = kQuarantineResidualThresholdM,
      double cluster_threshold_deg = kQuarantineResidualThresholdDeg);

  [[nodiscard]] bool IsQuarantined(const std::string& stable_key) const;
  [[nodiscard]] CameraQuarantineState GetState(
      const std::string& stable_key) const;
  [[nodiscard]] std::unordered_map<std::string, CameraQuarantineState>
  SnapshotStates() const {
    return states_;
  }

  // Clears a latched quarantine and resets streak counters for `stable_key`.
  // Returns true if `stable_key` was previously quarantined.
  bool Clear(const std::string& stable_key);

  // Resets non-quarantined bad-frame streak and sequence watermark for
  // `stable_key` (e.g. across USB drop/reconnect where sequence numbers restart
  // at 1) WITHOUT clearing an already-latched quarantine.
  void ResetStreak(const std::string& stable_key);

  // Erases all tracking state for a removed or replaced camera slot.
  void Remove(const std::string& stable_key);

  void ClearAll();

 private:
  std::unordered_map<std::string, CameraQuarantineState> states_;
};

}  // namespace vision::server
