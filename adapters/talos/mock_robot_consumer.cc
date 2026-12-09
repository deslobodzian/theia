#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

#include "geometry/geometry_generated.h"
#include "sim/sim_generated.h"
#include "sim/topics.h"
#include "talOS/node/node.h"
#include "vision/vision_generated.h"

namespace talos_vision {
namespace {

// FNV-1a 32-bit standard offset basis and prime for camera name hashing.
constexpr std::uint32_t kFnv1a32OffsetBasis = 2166136261u;
constexpr std::uint32_t kFnv1a32Prime = 16777619u;
constexpr double kSecondsPerNs = 1e-9;
constexpr double kDefaultStartXM = 2.7;
constexpr double kDefaultStartYM = 4.0;
constexpr std::uint32_t kMockVisibilityTagCount = 10;

constexpr std::uint32_t Fnv1a32(std::string_view text) noexcept {
  std::uint32_t h = kFnv1a32OffsetBasis;
  for (const char c : text) {
    h ^= static_cast<unsigned char>(c);
    h *= kFnv1a32Prime;
  }
  return h;
}

}  // namespace

// Real talOS mock robot simulator + vision consumer node.
//
// Consumes /<camera>/state (geometry::PoseObservation) and /<camera>/status
// (vision::VisionStatus) to emit geometry::PoseEstimate on /<name>/state.
//
// When `publish_sim_truth = true` (default false) and running under `--sim`,
// also publishes robot ground-truth on /sim/state (geometry::OdometrySample),
// /sim/state/chassis (sim::ChassisPose), and optionally /sim/state/vision
// (sim::VisionVisibility). Leave `publish_sim_truth = false` whenever running
// alongside `sim_gateway` so the two nodes never create a two-writer conflict
// on /sim/state* topics.
//
// update() performs strictly bounded, allocation-free work (RULES.md 3).
class MockRobotConsumer {
 public:
  explicit MockRobotConsumer(talos::Node& node)
      : node_(node),
        publish_sim_truth_(node.param<bool>("publish_sim_truth", false)),
        camera_name_(node.param<std::string>("camera_name", "front_left_camera")),
        camera_id_hash_(Fnv1a32(camera_name_)),
        x_m_(node.param<double>("x_m", kDefaultStartXM)),
        y_m_(node.param<double>("y_m", kDefaultStartYM)),
        z_m_(node.param<double>("z_m", 0.0)),
        roll_rad_(node.param<double>("roll_rad", 0.0)),
        pitch_rad_(node.param<double>("pitch_rad", 0.0)),
        yaw_rad_(node.param<double>("yaw_rad", 0.0)),
        vx_mps_(node.param<double>("vx_mps", 0.0)),
        vy_mps_(node.param<double>("vy_mps", 0.0)),
        wz_radps_(node.param<double>("wz_radps", 0.0)),
        visible_tag_mask_(node.param<std::int64_t>("visible_tag_mask", -1)),
        cam_state_(node.subscribe<geometry::PoseObservation>(
            "/" + camera_name_ + "/state")),
        cam_status_(node.subscribe<vision::VisionStatus>(
            "/" + camera_name_ + "/status")),
        estimate_pub_(node.publish<geometry::PoseEstimate>("state")) {
    if (publish_sim_truth_ && node.simulation()) {
      sim_state_pub_.emplace(
          node.publish<geometry::OdometrySample>(sim::topics::kState));
      chassis_pub_.emplace(node.publish<sim::ChassisPose>(sim::topics::kChassis));
      visibility_pub_.emplace(
          node.publish<sim::VisionVisibility>(sim::topics::kVision));
    }
  }

  void update() {
    const std::uint64_t now_ns = static_cast<std::uint64_t>(node_.now().nanos());
    if (!start_ns_.has_value()) {
      start_ns_ = now_ns;
    }
    const double dt_s = static_cast<double>(now_ns - *start_ns_) * kSecondsPerNs;
    const double cur_x = x_m_ + vx_mps_ * dt_s;
    const double cur_y = y_m_ + vy_mps_ * dt_s;
    const double cur_yaw = yaw_rad_ + wz_radps_ * dt_s;

    if (publish_sim_truth_ && node_.simulation()) {
      sim_state_pub_->send(geometry::OdometrySample{
          now_ns, geometry::Pose2d{cur_x, cur_y, cur_yaw},
          geometry::Twist2d{vx_mps_, vy_mps_, wz_radps_}});
      chassis_pub_->send(sim::ChassisPose{
          now_ns, cur_x, cur_y, z_m_, roll_rad_, pitch_rad_, cur_yaw, vx_mps_,
          vy_mps_, 0.0, 0.0, 0.0, wz_radps_});
      if (visible_tag_mask_ >= 0) {
        sim::VisionVisibility vis{};
        vis.mutate_sample_time_ns(now_ns);
        vis.mutate_camera_count(1);
        vis.mutate_tag_count(kMockVisibilityTagCount);
        vis.mutable_camera_id()->Mutate(0, camera_id_hash_);
        vis.mutable_visible_tag_mask()->Mutate(
            0, static_cast<std::uint64_t>(visible_tag_mask_));
        visibility_pub_->send(vis);
      }
    }

    const bool status_fresh = cam_status_.has_value() && cam_status_.fresh();
    const bool status_ok = status_fresh && cam_status_->healthy() &&
                           !cam_status_->alert_error_empty_device() &&
                           !cam_status_->alert_error_worker_stalled();

    if (cam_state_.updated()) {
      const auto& obs = cam_state_.value();
      const bool finite_pose = std::isfinite(obs.pose().x_m()) &&
                               std::isfinite(obs.pose().y_m()) &&
                               std::isfinite(obs.pose().yaw_rad());
      if (obs.valid() && finite_pose && obs.tag_count() > 0 && status_ok) {
        ++accepted_count_;
        localized_ = true;
        last_pose_ = obs.pose();
        last_sample_ns_ = obs.sample_time_ns();
      } else {
        ++rejected_count_;
      }
    }

    const bool valid_now = cam_state_.has_value() && cam_state_.fresh() &&
                           cam_state_->valid() && status_ok;
    estimate_pub_.send(geometry::PoseEstimate{
        last_sample_ns_,
        last_pose_,
        geometry::Twist2d{vx_mps_, vy_mps_, wz_radps_},
        valid_now,
        localized_,
        accepted_count_,
        rejected_count_,
    });
  }

 private:
  talos::Node& node_;
  bool publish_sim_truth_{false};
  std::string camera_name_;
  std::uint32_t camera_id_hash_{0};
  double x_m_{kDefaultStartXM};
  double y_m_{kDefaultStartYM};
  double z_m_{0.0};
  double roll_rad_{0.0};
  double pitch_rad_{0.0};
  double yaw_rad_{0.0};
  double vx_mps_{0.0};
  double vy_mps_{0.0};
  double wz_radps_{0.0};
  std::int64_t visible_tag_mask_{-1};
  std::optional<std::uint64_t> start_ns_;

  std::optional<talos::Publisher<geometry::OdometrySample>> sim_state_pub_;
  std::optional<talos::Publisher<sim::ChassisPose>> chassis_pub_;
  std::optional<talos::Publisher<sim::VisionVisibility>> visibility_pub_;
  talos::Subscription<geometry::PoseObservation> cam_state_;
  talos::Subscription<vision::VisionStatus> cam_status_;
  talos::Publisher<geometry::PoseEstimate> estimate_pub_;

  geometry::Pose2d last_pose_{};
  std::uint64_t last_sample_ns_{0};
  bool localized_{false};
  std::uint32_t accepted_count_{0};
  std::uint32_t rejected_count_{0};
};

}  // namespace talos_vision

TALOS_NODE(talos_vision::MockRobotConsumer)
