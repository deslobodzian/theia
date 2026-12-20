#include "talos_vision/vision_server_node.hpp"

#include <unistd.h>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "adapters/transport.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/gyro_history.hpp"
#include "core/persistence.hpp"
#include "core/time.hpp"
#include "geometry/geometry_generated.h"
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"
#include "server/vision_server.hpp"
#include "sim/sim_generated.h"
#include "sim/topics.h"
#include "talOS/hardware/sim_vision_id.h"
#include "talOS/node/node.h"
#include "vision/vision_generated.h"
#include "world/world_generated.h"

namespace talos_vision {
namespace {

constexpr std::size_t kMaxCameras = 8;
constexpr std::size_t kMaxTopicNameBytes = 31;
constexpr std::size_t kMaxQueuedObservationsPerCamera = 64;
constexpr std::size_t kMaxQueuedDetectionFrames = 64;
constexpr std::size_t kMaxWorldDetections = 32;
constexpr int kMaxAncestorSearchDepth = 5;
constexpr std::int64_t kDefaultTalosHttpPort = 5806;
constexpr std::int64_t kSimTruthFreshnessWallNs = 1'500'000'000LL;  // 1.5 s
constexpr std::uint64_t kStatusPublishIntervalNs =
    static_cast<std::uint64_t>(50LL * vision::kNsPerMs);
constexpr std::int64_t kMinCameraWidthPx = 160;
constexpr std::int64_t kMaxCameraWidthPx = 4096;
constexpr std::int64_t kMinCameraHeightPx = 120;
constexpr std::int64_t kMaxCameraHeightPx = 2160;
constexpr double kDefaultImuMaxAgeMs = 200.0;
constexpr double kDefaultPixelStdPx = 0.33;
constexpr double kDefaultHuberDeltaPx = 2.0;
constexpr double kDefaultMinYawStdRad = 0.035;
constexpr double kDefaultCameraFps = 30.0;
constexpr double kDefaultMinTagPx = 12.0;
constexpr double kDefaultFacingMinCos = 0.2;
constexpr double kDefaultMinDecisionMargin = 30.0;
constexpr std::int64_t kDefaultRngSeedBase = 1000;
// Clamp telemetry latency_ms before std::llround to avoid signed overflow.
constexpr double kMaxTelemetryLatencyMs = 60'000.0;
constexpr double kMaxLatencyOffsetUs =
    vision::kMaxLatencyOffsetMs * vision::kUsPerMs;
constexpr double kMaxSimLagUs = vision::kUsPerS;

bool IsAllowedPoseTrust(std::string_view trust) noexcept {
  return trust == "multi_tag" || trust == "single_tag_low_trust";
}

std::atomic<std::uint64_t> g_sim_temp_counter{0};

gpu_apriltags::Mat3 RotationX(double a) noexcept {
  const double c = std::cos(a);
  const double s = std::sin(a);
  return {1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c};
}

gpu_apriltags::Mat3 RotationY(double a) noexcept {
  const double c = std::cos(a);
  const double s = std::sin(a);
  return {c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c};
}

gpu_apriltags::Mat3 RotationZ(double a) noexcept {
  const double c = std::cos(a);
  const double s = std::sin(a);
  return {c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0};
}

bool IsFiniteChassis(const sim::ChassisPose& pose) noexcept {
  return std::isfinite(pose.x_m()) && std::isfinite(pose.y_m()) &&
         std::isfinite(pose.z_m()) && std::isfinite(pose.roll_rad()) &&
         std::isfinite(pose.pitch_rad()) && std::isfinite(pose.yaw_rad());
}

bool IsFiniteOdom(const geometry::OdometrySample& odom) noexcept {
  const auto& p = odom.pose();
  return std::isfinite(p.x_m()) && std::isfinite(p.y_m()) &&
         std::isfinite(p.yaw_rad());
}

vision::Pose3d Pose3dFromChassis(const sim::ChassisPose& pose) noexcept {
  gpu_apriltags::SE3 T;
  T.R = gpu_apriltags::mat3_mul(
      RotationZ(pose.yaw_rad()),
      gpu_apriltags::mat3_mul(RotationY(pose.pitch_rad()),
                              RotationX(pose.roll_rad())));
  T.t = {pose.x_m(), pose.y_m(), pose.z_m()};
  return vision::Pose3d::FromSE3(T);
}

vision::Pose3d Pose3dFromOdom(const geometry::OdometrySample& odom) noexcept {
  const auto& p = odom.pose();
  return vision::Pose3d::FromSE3(
      vision::MakeFieldRobotPose(p.x_m(), p.y_m(), p.yaw_rad(), 0.0));
}

bool IsValidCameraShortName(std::string_view name) noexcept {
  if (name.empty()) return false;
  for (unsigned char c : name) {
    const bool ok =
        (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
    if (!ok) return false;
  }
  return name.front() != '_' && name.back() != '_';
}

std::string ToLowerAscii(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return out;
}

world::ObjectClass MapObjectClass(const vision::GenericDetection& det) noexcept {
  const std::string lbl = ToLowerAscii(det.label);
  if (lbl.find("robot_blue") != std::string::npos ||
      lbl.find("blue_robot") != std::string::npos ||
      lbl == "ally" || lbl == "blue") {
    return world::ObjectClass::RobotBlue;
  }
  if (lbl.find("robot_red") != std::string::npos ||
      lbl.find("red_robot") != std::string::npos ||
      lbl == "opponent" || lbl == "red") {
    return world::ObjectClass::RobotRed;
  }
  if (lbl.find("objective") != std::string::npos ||
      lbl.find("hub") != std::string::npos ||
      lbl.find("goal") != std::string::npos) {
    return world::ObjectClass::FieldObjective;
  }
  if (det.kind == vision::DetectionKind::kObject2D ||
      det.kind == vision::DetectionKind::kColorBlob ||
      lbl.find("piece") != std::string::npos ||
      lbl.find("fuel") != std::string::npos ||
      lbl.find("note") != std::string::npos ||
      lbl.find("coral") != std::string::npos ||
      lbl.find("algae") != std::string::npos) {
    return world::ObjectClass::GamePiece;
  }
  return world::ObjectClass::Unknown;
}

std::filesystem::path CurrentExecutablePath() {
  std::error_code ec;
#if defined(__linux__)
  const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
  if (!ec && !exe.empty()) return exe;
#elif defined(__APPLE__)
  std::uint32_t size = 0;
  (void)::_NSGetExecutablePath(nullptr, &size);
  if (size > 0) {
    std::string buf(size, '\0');
    if (::_NSGetExecutablePath(buf.data(), &size) == 0) {
      return std::filesystem::weakly_canonical(
          std::filesystem::path(buf.c_str()), ec);
    }
  }
#endif
  return {};
}

std::filesystem::path ResolveRelativeAsset(
    const std::string& raw, const std::string& config_path,
    const std::filesystem::path& expected_child = {}) {
  if (raw.empty()) return {};
  const std::filesystem::path p(raw);
  std::error_code ec;
  auto matches = [&](const std::filesystem::path& cand) -> bool {
    if (expected_child.empty()) {
      return std::filesystem::exists(cand, ec);
    }
    return std::filesystem::exists(cand / expected_child, ec);
  };
  auto try_root = [&](const std::filesystem::path& root)
      -> std::optional<std::filesystem::path> {
    if (root.empty()) return std::nullopt;
    const auto cand = root / p;
    if (matches(cand)) {
      const auto canon = std::filesystem::weakly_canonical(cand, ec);
      return (!ec && !canon.empty()) ? canon : cand;
    }
    return std::nullopt;
  };
  if (p.is_absolute()) {
    return p;
  }
  if (matches(p)) {
    const auto canon = std::filesystem::weakly_canonical(p, ec);
    return (!ec && !canon.empty()) ? canon : p;
  }
  for (const char* env_var : {"RUNFILES_DIR", "TEST_SRCDIR"}) {
    if (const char* base = std::getenv(env_var);
        base != nullptr && *base != '\0') {
      const std::filesystem::path root(base);
      if (auto hit = try_root(root / "_main")) return *hit;
      if (auto hit = try_root(root)) return *hit;
    }
  }
  if (const auto exe = CurrentExecutablePath(); !exe.empty()) {
    const std::filesystem::path rf(exe.string() + ".runfiles");
    if (auto hit = try_root(rf / "_main")) return *hit;
    if (auto hit = try_root(rf)) return *hit;
    std::filesystem::path dir = exe.parent_path();
    for (int depth = 0; depth < kMaxAncestorSearchDepth && !dir.empty();
         ++depth) {
      if (auto hit = try_root(dir)) return *hit;
      const auto parent = dir.parent_path();
      if (parent == dir) break;
      dir = parent;
    }
  }
  if (const char* bwd = std::getenv("BUILD_WORKSPACE_DIRECTORY");
      bwd != nullptr && *bwd != '\0') {
    if (auto hit = try_root(std::filesystem::path(bwd))) return *hit;
  }
  if (const char* bwd = std::getenv("BUILD_WORKING_DIRECTORY");
      bwd != nullptr && *bwd != '\0') {
    if (auto hit = try_root(std::filesystem::path(bwd))) return *hit;
  }
  if (!config_path.empty()) {
    std::filesystem::path dir = std::filesystem::path(config_path).parent_path();
    for (int depth = 0; depth < kMaxAncestorSearchDepth && !dir.empty();
         ++depth) {
      if (auto hit = try_root(dir)) return *hit;
      const auto parent = dir.parent_path();
      if (parent == dir) break;
      dir = parent;
    }
  }
  return vision::server::ResolveInputPath(p, expected_child);
}

std::filesystem::path ResolveWebDir(const std::string& raw_web_dir,
                                    const std::string& config_path) {
  if (!raw_web_dir.empty()) {
    return ResolveRelativeAsset(raw_web_dir, config_path, "index.html");
  }
  for (const char* candidate : {"vision/web/dist", "web/dist"}) {
    const auto resolved =
        ResolveRelativeAsset(candidate, config_path, "index.html");
    std::error_code ec;
    if (!resolved.empty() &&
        std::filesystem::exists(resolved / "index.html", ec)) {
      return resolved;
    }
  }
  return vision::server::ResolveInputPath("web/dist", "index.html");
}

double RequireFinite(double v, std::string_view key) {
  if (!std::isfinite(v)) {
    throw std::invalid_argument("vision: " + std::string(key) +
                                " must be finite");
  }
  return v;
}

double RequirePositive(double v, std::string_view key) {
  if (!std::isfinite(v) || v <= 0.0) {
    throw std::invalid_argument("vision: " + std::string(key) +
                                " must be finite and positive");
  }
  return v;
}

double RequireNonNegative(double v, std::string_view key) {
  if (!std::isfinite(v) || v < 0.0) {
    throw std::invalid_argument("vision: " + std::string(key) +
                                " must be finite and nonnegative");
  }
  return v;
}

struct QueuedPoseObs {
  std::uint64_t capture_ns{0};
  std::uint64_t delivery_ns{0};
  geometry::PoseObservation obs{};
};

struct PerCameraTelemetryState {
  bool healthy{false};
  std::uint64_t frames_captured{0};
  std::uint64_t frames_processed{0};
  std::uint64_t frames_dropped{0};
  std::uint64_t last_latency_us{0};
  std::uint32_t visible_tag_count{0};
  bool controls_applied{true};
  std::uint64_t first_capture_ns{0};
  std::uint64_t last_capture_ns{0};
  std::uint64_t period_samples{0};
  std::uint64_t frame_period_us{0};
};

struct SharedBridgeState {
  std::string node_name{"vision"};
  bool sim_mode{false};
  std::string status_topic{"/vision/status"};
  std::string detections_topic{"/vision/event/detections"};
  std::string imu_yaw_topic;
  double imu_max_age_ms{200.0};
  std::vector<std::string> camera_names;
  std::vector<std::string> published_topics;
  std::vector<std::uint32_t> camera_ids;
  std::vector<std::uint64_t> latency_offset_ns;
  std::vector<std::uint64_t> sim_timestamp_lag_ns;
  std::unordered_map<std::string, std::size_t> cam_index_by_name;

  std::atomic<bool> connected{true};
  std::atomic<bool> use_imu_prior{false};
  std::atomic<std::uint64_t> frames_published{0};
  std::atomic<std::int64_t> last_publish_wall_ns{0};

  mutable std::mutex sim_mu;
  bool has_sim_pose{false};
  vision::Pose3d latest_sim_pose{};
  std::int64_t latest_sim_pose_sample_ns{0};
  std::int64_t latest_sim_pose_wall_ns{0};
  bool has_sim_visibility{false};
  std::int64_t latest_sim_vis_wall_ns{0};
  std::unordered_map<std::uint32_t, std::uint64_t> visible_mask_by_cam_id;

  mutable std::mutex imu_mu;
  vision::GyroHistoryBuffer gyro_history;

  mutable std::mutex out_mu;
  std::vector<std::deque<QueuedPoseObs>> pending_obs;
  std::deque<world::ObjectDetectionFrame> pending_detections;
  std::uint32_t detection_seq{0};
  std::vector<PerCameraTelemetryState> cam_telemetry;
  bool telemetry_dirty{false};
};

class TalosVisionTransport final : public vision::VisionTransportAdapter {
 public:
  explicit TalosVisionTransport(std::shared_ptr<SharedBridgeState> shared)
      : shared_(std::move(shared)) {}

  std::string name() const override { return "talos"; }

  bool is_connected() const override {
    return shared_ && shared_->connected.load(std::memory_order_acquire);
  }

  void PublishFrame(const vision::FrameResult& result,
                    const vision::CameraTelemetry& status) override {
    if (!shared_) return;
    const auto it = shared_->cam_index_by_name.find(result.camera_name);
    if (it == shared_->cam_index_by_name.end()) return;
    const std::size_t cam_idx = it->second;

    const std::uint64_t base_cap_ns =
        result.capture_time_ns > 0
            ? static_cast<std::uint64_t>(result.capture_time_ns)
            : 0ULL;
    const std::uint64_t lat_ns =
        (cam_idx < shared_->latency_offset_ns.size())
            ? shared_->latency_offset_ns[cam_idx]
            : 0ULL;
    const std::uint64_t lag_ns =
        (shared_->sim_mode && cam_idx < shared_->sim_timestamp_lag_ns.size())
            ? shared_->sim_timestamp_lag_ns[cam_idx]
            : 0ULL;
    const std::uint64_t stamped_ns = base_cap_ns + lag_ns;
    const std::uint64_t delivery_ns = base_cap_ns + lat_ns + lag_ns;

    const bool pose_valid =
        result.success && result.pose.valid &&
        result.pose.tag_count > 0 &&
        IsAllowedPoseTrust(result.pose_trust) &&
        std::isfinite(result.pose.pose_2d.x_m) &&
        std::isfinite(result.pose.pose_2d.y_m) &&
        std::isfinite(result.pose.pose_2d.yaw_rad) &&
        std::isfinite(result.pose.x_std_m) && result.pose.x_std_m > 0.0 &&
        std::isfinite(result.pose.y_std_m) && result.pose.y_std_m > 0.0 &&
        std::isfinite(result.pose.yaw_std_rad) &&
        result.pose.yaw_std_rad > 0.0;

    geometry::Pose2d p2{
        pose_valid ? result.pose.pose_2d.x_m : 0.0,
        pose_valid ? result.pose.pose_2d.y_m : 0.0,
        pose_valid ? result.pose.pose_2d.yaw_rad : 0.0,
    };
    geometry::PoseObservation obs{
        stamped_ns,
        p2,
        pose_valid ? result.pose.x_std_m : 0.0,
        pose_valid ? result.pose.y_std_m : 0.0,
        pose_valid ? result.pose.yaw_std_rad : 0.0,
        pose_valid ? result.pose.tag_count : 0U,
        pose_valid,
    };

    std::lock_guard lk(shared_->out_mu);
    auto& q = shared_->pending_obs[cam_idx];
    if (q.size() >= kMaxQueuedObservationsPerCamera) {
      q.pop_front();
    }
    q.push_back(QueuedPoseObs{
        .capture_ns = base_cap_ns,
        .delivery_ns = delivery_ns,
        .obs = obs,
    });

    auto& tel = shared_->cam_telemetry[cam_idx];
    tel.healthy = status.healthy;
    tel.frames_captured = status.frames_captured;
    tel.frames_processed = status.frames_processed;
    tel.frames_dropped = status.frames_dropped;
    tel.last_latency_us =
        std::isfinite(status.latency_ms)
            ? static_cast<std::uint64_t>(std::llround(
                  std::clamp(status.latency_ms, 0.0, kMaxTelemetryLatencyMs) *
                  vision::kUsPerMs))
            : 0ULL;
    tel.visible_tag_count = status.visible_tag_count;
    tel.controls_applied = status.controls_applied;
    if (base_cap_ns > 0) {
      if (tel.period_samples == 0) {
        tel.first_capture_ns = base_cap_ns;
      }
      ++tel.period_samples;
      tel.last_capture_ns = base_cap_ns;
      if (tel.period_samples > 1 && base_cap_ns > tel.first_capture_ns) {
        tel.frame_period_us =
            (base_cap_ns - tel.first_capture_ns) / (tel.period_samples - 1) /
            static_cast<std::uint64_t>(vision::kNsPerUs);
      }
    }
    shared_->telemetry_dirty = true;

    if (!result.objects.empty()) {
      world::ObjectDetectionFrame frame{};
      frame.mutate_sample_time_ns(base_cap_ns);
      frame.mutate_camera_id(shared_->camera_ids[cam_idx]);
      frame.mutate_sequence_count(++shared_->detection_seq);
      auto* out_dets = frame.mutable_detections();
      std::size_t count = 0;
      for (const auto& obj : result.objects) {
        if (count >= kMaxWorldDetections) break;
        const double bw = obj.bbox_px[2];
        const double bh = obj.bbox_px[3];
        const double u_center = obj.bbox_px[0] + 0.5 * bw;
        const double v_center = obj.bbox_px[1] + 0.5 * bh;
        if (!std::isfinite(u_center) || !std::isfinite(v_center) ||
            !std::isfinite(bw) || !std::isfinite(bh) ||
            !std::isfinite(obj.confidence)) {
          continue;
        }
        world::ObjectDetection det{};
        det.mutate_confidence_frac(
            static_cast<float>(std::clamp(obj.confidence, 0.0, 1.0)));
        det.mutate_u_center_px(static_cast<float>(u_center));
        det.mutate_v_center_px(static_cast<float>(v_center));
        det.mutate_bbox_width_px(static_cast<float>(std::max(0.0, bw)));
        det.mutate_bbox_height_px(static_cast<float>(std::max(0.0, bh)));
        det.mutate_class_id(
            obj.id >= 0 ? static_cast<std::uint32_t>(obj.id) : 0U);
        det.mutate_object_class(MapObjectClass(obj));

        bool has_depth = false;
        double depth_m = 0.0;
        double depth_std_m = 0.0;
        if (auto dit = obj.metrics.find("depth_m"); dit != obj.metrics.end()) {
          if (auto sit = obj.metrics.find("depth_std_m");
              sit != obj.metrics.end()) {
            if (std::isfinite(dit->second) && dit->second > 0.0 &&
                std::isfinite(sit->second) && sit->second > 0.0) {
              has_depth = true;
              depth_m = dit->second;
              depth_std_m = sit->second;
            }
          }
        }
        det.mutate_has_depth(has_depth);
        det.mutate_depth_m(static_cast<float>(depth_m));
        det.mutate_depth_std_m(static_cast<float>(depth_std_m));
        det.mutate_has_bearing(false);
        det.mutate_bearing_yaw_rad(0.0f);
        det.mutate_bearing_pitch_rad(0.0f);
        det.mutate_valid(true);
        out_dets->Mutate(static_cast<flatbuffers::uoffset_t>(count), det);
        ++count;
      }
      if (count > 0) {
        frame.mutate_detection_count(static_cast<std::uint32_t>(count));
        frame.mutate_valid(true);
        if (shared_->pending_detections.size() >= kMaxQueuedDetectionFrames) {
          shared_->pending_detections.pop_front();
        }
        shared_->pending_detections.push_back(frame);
      }
    }
  }

  std::optional<gpu_apriltags::ImuPrior> LatestImuPriorAt(
      int64_t effective_capture_ns) const override {
    if (!shared_ || !shared_->use_imu_prior.load(std::memory_order_acquire)) {
      return std::nullopt;
    }
    const int64_t max_age_ns = static_cast<int64_t>(
        std::llround(shared_->imu_max_age_ms * vision::kNsPerMs));
    std::lock_guard lk(shared_->imu_mu);
    return shared_->gyro_history.Interpolate(effective_capture_ns, max_age_ns);
  }

 private:
  std::shared_ptr<SharedBridgeState> shared_;
};

}  // namespace

struct VisionServerNode::Impl {
  talos::Node& node;
  std::shared_ptr<SharedBridgeState> shared;
  std::shared_ptr<TalosVisionTransport> transport;
  std::unique_ptr<vision::server::VisionServer> server;

  std::vector<talos::Publisher<geometry::PoseObservation>> pose_pubs;
  std::optional<talos::Publisher<vision::VisionStatus>> status_pub;
  std::optional<talos::Publisher<world::ObjectDetectionFrame>> detections_pub;

  std::optional<talos::Subscription<geometry::OdometrySample>> imu_sub;
  std::optional<talos::Subscription<sim::ChassisPose>> chassis_sub;
  std::optional<talos::Subscription<geometry::OdometrySample>> odom_truth_sub;
  std::optional<talos::Subscription<sim::VisionVisibility>> visibility_sub;

  std::filesystem::path effective_config_path;
  bool delete_temp_config_on_exit{false};
  bool started{false};
  std::uint64_t last_status_publish_ns{0};

  explicit Impl(talos::Node& n)
      : node(n), shared(std::make_shared<SharedBridgeState>()) {
    shared->node_name = std::string(node.name());
    shared->sim_mode = node.simulation();
    shared->status_topic = "/" + shared->node_name + "/status";
    shared->detections_topic = "/" + shared->node_name + "/event/detections";

    // 1. Parse and validate all subsystem-level parameters in constructor so
    //    `--describe` declares every key and catches bad config up front.
    const auto cam_names = node.param<std::vector<std::string>>("camera_names");
    if (cam_names.empty() || cam_names.size() > kMaxCameras) {
      throw std::invalid_argument(
          "vision: camera_names must contain between 1 and 8 camera names");
    }
    std::unordered_set<std::string> seen_cams;
    for (const auto& cam : cam_names) {
      if (!IsValidCameraShortName(cam)) {
        throw std::invalid_argument("vision: invalid camera name '" + cam +
                                    "' (use lowercase [a-z0-9_])");
      }
      if (!seen_cams.insert(cam).second) {
        throw std::invalid_argument("vision: duplicate camera name '" + cam +
                                    "'");
      }
      const std::string full_topic = "/" + shared->node_name + "/state/" + cam;
      if (full_topic.size() > kMaxTopicNameBytes) {
        throw std::invalid_argument("vision: topic '" + full_topic +
                                    "' exceeds 31-byte talOS limit");
      }
    }
    shared->camera_names = cam_names;

    const std::string raw_layout_path =
        node.param<std::string>("field_layout_path", "");
    const std::int64_t http_port =
        node.param<std::int64_t>("http_port", kDefaultTalosHttpPort);
    if (http_port < 0 || http_port > vision::kMaxTcpPort) {
      throw std::invalid_argument("vision: http_port must be in [0, 65535]");
    }
    const std::string bind_address =
        node.param<std::string>("bind_address", "0.0.0.0");
    const bool enable_http = node.param<bool>("enable_http", true);
    const std::string raw_web_dir = node.param<std::string>("web_dir", "");
    const std::string raw_runtime_config_path =
        node.param<std::string>("runtime_config_path", "");
    const bool rasterize = node.param<bool>("rasterize", true);
    const bool use_imu_prior = node.param<bool>("use_imu_prior", false);
    const std::string imu_yaw_topic =
        node.param<std::string>("imu_yaw_topic", "");
    if (!imu_yaw_topic.empty() && imu_yaw_topic.front() != '/') {
      throw std::invalid_argument(
          "vision: imu_yaw_topic must be empty or an absolute topic starting "
          "with '/'");
    }
    const double imu_max_age_ms =
        RequirePositive(node.param<double>("imu_max_age_ms", kDefaultImuMaxAgeMs),
                        "imu_max_age_ms");

    shared->use_imu_prior.store(use_imu_prior, std::memory_order_release);
    shared->imu_yaw_topic = imu_yaw_topic;
    shared->imu_max_age_ms = imu_max_age_ms;

    // Shared solver, detector, and sim defaults (matching vision.toml).
    const double tag_size_m = RequirePositive(
        node.param<double>("tag_size_m", vision::kFrcAprilTagSizeM),
        "tag_size_m");
    const double pixel_std_px = RequirePositive(
        node.param<double>("pixel_std_px", kDefaultPixelStdPx), "pixel_std_px");
    const double floor_z_std_m = RequirePositive(
        node.param<double>("floor_z_std_m", vision::kDefaultFloorZStdM),
        "floor_z_std_m");
    const double floor_tilt_std_rad = RequirePositive(
        node.param<double>("floor_tilt_std_rad",
                           vision::kDefaultFloorTiltStdRad),
        "floor_tilt_std_rad");
    // Declared for accuracy/vision.toml schema compatibility.
    (void)RequirePositive(node.param<double>("huber_delta_px", kDefaultHuberDeltaPx),
                          "huber_delta_px");
    const double min_xy_std_m = RequireNonNegative(
        node.param<double>("min_xy_std_m", vision::kDefaultMinXyStdM),
        "min_xy_std_m");
    const double min_yaw_std_rad = RequireNonNegative(
        node.param<double>("min_yaw_std_rad", kDefaultMinYawStdRad),
        "min_yaw_std_rad");
    const double max_reproj_error_px = RequirePositive(
        node.param<double>("max_reproj_error_px",
                           vision::kDefaultMaxReprojErrorPx),
        "max_reproj_error_px");
    const double default_max_range_m = RequirePositive(
        node.param<double>("max_range_m", vision::kDefaultMaxTagRangeM),
        "max_range_m");
    const double default_fps =
        RequirePositive(node.param<double>("fps", kDefaultCameraFps), "fps");
    const double default_mount_angle_std_rad = RequireNonNegative(
        node.param<double>("mount_angle_std_rad",
                           vision::kDefaultMountAngleStdRad),
        "mount_angle_std_rad");
    const double default_mount_translation_std_m = RequireNonNegative(
        node.param<double>("mount_translation_std_m",
                           vision::kDefaultMountTranslationStdM),
        "mount_translation_std_m");
    const double default_latency_offset_us = RequireNonNegative(
        node.param<double>("latency_offset_us", 0.0), "latency_offset_us");
    const double default_sim_lag_us = RequireNonNegative(
        node.param<double>("sim_timestamp_lag_us", 0.0), "sim_timestamp_lag_us");
    const double default_min_tag_px = RequirePositive(
        node.param<double>("min_tag_px", kDefaultMinTagPx), "min_tag_px");
    const double default_facing_min = RequireNonNegative(
        node.param<double>("facing_min", kDefaultFacingMinCos), "facing_min");
    const double default_pixel_noise_std = RequireNonNegative(
        node.param<double>("pixel_noise_std", 0.0), "pixel_noise_std");
    const double default_sensor_noise_std = RequireNonNegative(
        node.param<double>("sensor_noise_std_gray", 0.0),
        "sensor_noise_std_gray");

    vision::DetectorSettings base_det;
    base_det.backend = node.param<std::string>("detector.backend", "auto");
    if (base_det.backend != "auto" && base_det.backend != "cpu" &&
        base_det.backend != "metal") {
      throw std::invalid_argument(
          "vision: detector.backend must be one of auto, cpu, metal");
    }
    const double raw_decimate = RequirePositive(
        node.param<double>("detector.decimate", 2.0), "detector.decimate");
    if (raw_decimate < static_cast<double>(vision::kMinQuadDecimate) ||
        raw_decimate > static_cast<double>(vision::kMaxQuadDecimate)) {
      throw std::invalid_argument(
          "vision: detector.decimate out of valid range");
    }
    base_det.quad_decimate = static_cast<float>(raw_decimate);
    const std::int64_t raw_threads =
        node.param<std::int64_t>("detector.threads", 1);
    if (raw_threads < vision::kMinCpuThreads ||
        raw_threads > vision::kMaxCpuThreads) {
      throw std::invalid_argument(
          "vision: detector.threads out of valid range");
    }
    base_det.cpu_threads = static_cast<int>(raw_threads);
    const double raw_sigma = RequireNonNegative(
        node.param<double>("detector.sigma", 0.0), "detector.sigma");
    if (raw_sigma > static_cast<double>(vision::kMaxQuadSigma)) {
      throw std::invalid_argument(
          "vision: detector.sigma out of valid range");
    }
    base_det.quad_sigma = static_cast<float>(raw_sigma);
    base_det.refine_edges = node.param<bool>("detector.refine_edges", true);
    const std::int64_t raw_hamming =
        node.param<std::int64_t>("detector.hamming_threshold", 1);
    if (raw_hamming < vision::kMinHamming ||
        raw_hamming > vision::kMaxHamming) {
      throw std::invalid_argument(
          "vision: detector.hamming_threshold out of valid range");
    }
    base_det.max_hamming = static_cast<int>(raw_hamming);
    const double raw_margin = RequireNonNegative(
        node.param<double>("detector.min_decision_margin",
                           kDefaultMinDecisionMargin),
        "detector.min_decision_margin");
    if (raw_margin > vision::kMaxDecisionMargin) {
      throw std::invalid_argument(
          "vision: detector.min_decision_margin out of valid range");
    }
    base_det.min_decision_margin = raw_margin;

    // 2. Parse per-camera [cameras.<name>] tables.
    std::vector<vision::server::SeededCameraConfig> seeded;
    seeded.reserve(cam_names.size());
    shared->camera_ids.reserve(cam_names.size());
    shared->latency_offset_ns.reserve(cam_names.size());
    shared->sim_timestamp_lag_ns.reserve(cam_names.size());
    shared->published_topics.reserve(cam_names.size());
    shared->pending_obs.resize(cam_names.size());
    shared->cam_telemetry.resize(cam_names.size());

    for (std::size_t i = 0; i < cam_names.size(); ++i) {
      const std::string& cam = cam_names[i];
      const std::string p = "cameras." + cam + ".";

      (void)node.param<std::int64_t>(p + "id", static_cast<std::int64_t>(i));
      const std::string device = node.param<std::string>(p + "device", "");
      const double x_m = RequireFinite(node.param<double>(p + "x_m"), p + "x_m");
      const double y_m = RequireFinite(node.param<double>(p + "y_m"), p + "y_m");
      const double z_m = RequireFinite(node.param<double>(p + "z_m"), p + "z_m");
      const double roll_rad =
          RequireFinite(node.param<double>(p + "roll_rad"), p + "roll_rad");
      const double pitch_rad =
          RequireFinite(node.param<double>(p + "pitch_rad"), p + "pitch_rad");
      const double yaw_rad =
          RequireFinite(node.param<double>(p + "yaw_rad"), p + "yaw_rad");

      const std::int64_t width =
          node.param<std::int64_t>(p + "width", vision::kDefaultCameraWidthPx);
      const std::int64_t height =
          node.param<std::int64_t>(p + "height", vision::kDefaultCameraHeightPx);
      if (width < kMinCameraWidthPx || width > kMaxCameraWidthPx ||
          height < kMinCameraHeightPx || height > kMaxCameraHeightPx) {
        throw std::invalid_argument("vision: " + p +
                                    "width/height out of valid range");
      }
      const double cam_fps = RequirePositive(
          node.param<double>(p + "fps", default_fps), p + "fps");

      const double fx = RequireNonNegative(
          node.param<double>(p + "fx", 0.0), p + "fx");
      const double fy = RequireNonNegative(
          node.param<double>(p + "fy", 0.0), p + "fy");
      const double cx = RequireFinite(
          node.param<double>(p + "cx", 0.5 * static_cast<double>(width)),
          p + "cx");
      const double cy = RequireFinite(
          node.param<double>(p + "cy", 0.5 * static_cast<double>(height)),
          p + "cy");
      const double k1 = RequireFinite(node.param<double>(p + "k1", 0.0), p + "k1");
      const double k2 = RequireFinite(node.param<double>(p + "k2", 0.0), p + "k2");
      const double p1 = RequireFinite(node.param<double>(p + "p1", 0.0), p + "p1");
      const double p2 = RequireFinite(node.param<double>(p + "p2", 0.0), p + "p2");
      const double k3 = RequireFinite(node.param<double>(p + "k3", 0.0), p + "k3");

      const double cam_max_range_m = RequirePositive(
          node.param<double>(p + "max_range_m", default_max_range_m),
          p + "max_range_m");
      const double cam_mount_angle_std = RequireNonNegative(
          node.param<double>(p + "mount_angle_std_rad",
                             default_mount_angle_std_rad),
          p + "mount_angle_std_rad");
      const double cam_mount_trans_std = RequireNonNegative(
          node.param<double>(p + "mount_translation_std_m",
                             default_mount_translation_std_m),
          p + "mount_translation_std_m");
      const double cam_latency_us = RequireNonNegative(
          node.param<double>(p + "latency_offset_us", default_latency_offset_us),
          p + "latency_offset_us");
      if (cam_latency_us > kMaxLatencyOffsetUs) {
        throw std::invalid_argument("vision: " + p +
                                    "latency_offset_us exceeds maximum");
      }
      const double cam_sim_lag_us = RequireNonNegative(
          node.param<double>(p + "sim_timestamp_lag_us", default_sim_lag_us),
          p + "sim_timestamp_lag_us");
      if (cam_sim_lag_us > kMaxSimLagUs) {
        throw std::invalid_argument("vision: " + p +
                                    "sim_timestamp_lag_us exceeds maximum");
      }
      const double cam_min_tag_px = RequirePositive(
          node.param<double>(p + "min_tag_px", default_min_tag_px),
          p + "min_tag_px");
      if (cam_min_tag_px < static_cast<double>(vision::kMinTagPx) ||
          cam_min_tag_px > static_cast<double>(vision::kMaxTagPx)) {
        throw std::invalid_argument("vision: " + p +
                                    "min_tag_px out of valid range");
      }
      const double cam_facing_min = RequireNonNegative(
          node.param<double>(p + "facing_min", default_facing_min),
          p + "facing_min");
      if (cam_facing_min > 1.0) {
        throw std::invalid_argument("vision: " + p +
                                    "facing_min must be in [0, 1]");
      }
      const double cam_pixel_noise_std = RequireNonNegative(
          node.param<double>(p + "pixel_noise_std", default_pixel_noise_std),
          p + "pixel_noise_std");
      const double cam_sensor_noise_std = RequireNonNegative(
          node.param<double>(p + "sensor_noise_std_gray",
                             default_sensor_noise_std),
          p + "sensor_noise_std_gray");
      const std::int64_t rng_seed = node.param<std::int64_t>(
          p + "rng_seed", kDefaultRngSeedBase + static_cast<std::int64_t>(i));

      // Always read sim_mount_error_* so `--describe` accepts accuracy overrides.
      const double err_x = RequireFinite(
          node.param<double>(p + "sim_mount_error_x_m", 0.0),
          p + "sim_mount_error_x_m");
      const double err_y = RequireFinite(
          node.param<double>(p + "sim_mount_error_y_m", 0.0),
          p + "sim_mount_error_y_m");
      const double err_z = RequireFinite(
          node.param<double>(p + "sim_mount_error_z_m", 0.0),
          p + "sim_mount_error_z_m");
      const double err_roll = RequireFinite(
          node.param<double>(p + "sim_mount_error_roll_rad", 0.0),
          p + "sim_mount_error_roll_rad");
      const double err_pitch = RequireFinite(
          node.param<double>(p + "sim_mount_error_pitch_rad", 0.0),
          p + "sim_mount_error_pitch_rad");
      const double err_yaw = RequireFinite(
          node.param<double>(p + "sim_mount_error_yaw_rad", 0.0),
          p + "sim_mount_error_yaw_rad");

      vision::server::SeededCameraConfig sc;
      sc.stable_key = "talos:" + cam;
      sc.name = cam;
      sc.device = device;
      sc.width = static_cast<std::uint32_t>(width);
      sc.height = static_cast<std::uint32_t>(height);
      sc.fps = cam_fps;
      if (fx > 0.0 && fy > 0.0) {
        sc.has_camera_model = true;
        if (k1 != 0.0 || k2 != 0.0 || p1 != 0.0 || p2 != 0.0 || k3 != 0.0) {
          sc.camera_model = gpu_apriltags::CameraModel::make_brown_conrady(
              fx, fy, cx, cy, static_cast<int>(width), static_cast<int>(height),
              k1, k2, p1, p2, k3);
        } else {
          sc.camera_model = gpu_apriltags::CameraModel::make_pinhole(
              fx, fy, cx, cy, static_cast<int>(width), static_cast<int>(height));
        }
      }
      sc.extrinsics = vision::CameraExtrinsics{
          x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad,
      };
      if (err_x != 0.0 || err_y != 0.0 || err_z != 0.0 || err_roll != 0.0 ||
          err_pitch != 0.0 || err_yaw != 0.0) {
        sc.sim_mount_error = vision::CameraExtrinsics{
            err_x, err_y, err_z, err_roll, err_pitch, err_yaw,
        };
      }
      sc.latency_offset_ms = cam_latency_us / vision::kUsPerMs;
      sc.sim_timestamp_lag_ns =
          static_cast<std::int64_t>(std::llround(cam_sim_lag_us * vision::kNsPerUs));
      sc.detector = base_det;
      sc.detector.min_tag_px = static_cast<std::uint32_t>(std::clamp(
          std::llround(cam_min_tag_px),
          static_cast<long long>(vision::kMinTagPx),
          static_cast<long long>(vision::kMaxTagPx)));
      sc.max_tag_range_m = cam_max_range_m;
      sc.max_reproj_error_px = max_reproj_error_px;
      sc.default_corner_sigma_px = pixel_std_px;
      sc.floor_z_std_m = floor_z_std_m;
      sc.floor_tilt_std_rad = floor_tilt_std_rad;
      sc.mount_angle_std_rad = cam_mount_angle_std;
      sc.mount_translation_std_m = cam_mount_trans_std;
      sc.min_xy_std_m = min_xy_std_m;
      sc.min_yaw_std_rad = min_yaw_std_rad;
      sc.sim_facing_min = cam_facing_min;
      sc.sim_min_tag_px = cam_min_tag_px;
      sc.sim_pixel_noise_std = cam_pixel_noise_std;
      sc.sim_sensor_noise_std = cam_sensor_noise_std;
      sc.sim_rng_seed = static_cast<std::uint64_t>(rng_seed);

      shared->cam_index_by_name[cam] = i;
      shared->camera_ids.push_back(talos::hardware::sim::VisionCameraId(cam));
      shared->latency_offset_ns.push_back(static_cast<std::uint64_t>(
          std::max<long long>(0LL, std::llround(cam_latency_us * vision::kNsPerUs))));
      shared->sim_timestamp_lag_ns.push_back(
          static_cast<std::uint64_t>(std::max<std::int64_t>(0, sc.sim_timestamp_lag_ns)));
      shared->published_topics.push_back("/" + shared->node_name + "/state/" +
                                         cam);
      seeded.push_back(std::move(sc));
    }

    // 3. Register all talOS publishers and subscriptions in deterministic order
    //    BEFORE checking `node.describing()`.
    pose_pubs.reserve(cam_names.size());
    for (const auto& cam : cam_names) {
      pose_pubs.push_back(
          node.publish<geometry::PoseObservation>("state/" + cam));
    }
    status_pub.emplace(node.publish<vision::VisionStatus>("status"));
    detections_pub.emplace(
        node.publish<world::ObjectDetectionFrame>("event/detections"));

    if (!imu_yaw_topic.empty()) {
      imu_sub.emplace(node.subscribe<geometry::OdometrySample>(
          imu_yaw_topic, {.optional = true}));
    }
    if (shared->sim_mode) {
      chassis_sub.emplace(node.subscribe<sim::ChassisPose>(
          sim::topics::kChassis, {.optional = true}));
      odom_truth_sub.emplace(node.subscribe<geometry::OdometrySample>(
          sim::topics::kState, {.optional = true}));
      visibility_sub.emplace(node.subscribe<sim::VisionVisibility>(
          sim::topics::kVision, {.optional = true}));
    }

    // Under `--describe`, NEVER open cameras, bind sockets, or create files.
    if (node.describing()) {
      return;
    }

    // 4. Split config ownership: runtime_config_path for live calibrations &
    //    UI tuning, isolated ephemeral temp copy in --sim so git-tracked files
    //    and talOS config_sha256 are never mutated.
    if (shared->sim_mode) {
      const std::uint64_t seq =
          g_sim_temp_counter.fetch_add(1, std::memory_order_relaxed);
      effective_config_path =
          std::filesystem::temp_directory_path() /
          ("theia_talos_sim_" + std::to_string(static_cast<long>(::getpid())) +
           "_" + std::to_string(seq) + ".json");
      delete_temp_config_on_exit = true;
      if (!raw_runtime_config_path.empty()) {
        const auto src_cfg =
            ResolveRelativeAsset(raw_runtime_config_path, node.config_path());
        std::error_code ec;
        if (!src_cfg.empty() && std::filesystem::is_regular_file(src_cfg, ec)) {
          std::filesystem::copy_file(
              src_cfg, effective_config_path,
              std::filesystem::copy_options::overwrite_existing, ec);
        }
      }
    } else if (!raw_runtime_config_path.empty()) {
      effective_config_path = std::filesystem::path(raw_runtime_config_path);
    } else {
      effective_config_path = vision::DefaultConfigPath();
    }

    // 5. Build and start embedded Theia VisionServer in "talos" transport mode.
    transport = std::make_shared<TalosVisionTransport>(shared);

    // Under Bazel test (`TEST_TMPDIR` set), avoid colliding on default port
    // 5806 across concurrent parallel test processes unless explicitly opted in.
    const bool in_bazel_test = (std::getenv("TEST_TMPDIR") != nullptr);
    const bool keep_test_port =
        (std::getenv("THEIA_TALOS_KEEP_HTTP_PORT") != nullptr);
    const std::uint16_t effective_http_port =
        (in_bazel_test && !keep_test_port && http_port == kDefaultTalosHttpPort)
            ? 0
            : static_cast<std::uint16_t>(http_port);

    vision::server::ServerConfig scfg;
    scfg.bind_address = bind_address;
    scfg.port = effective_http_port;
    scfg.enable_http_server = enable_http;
    scfg.web_dir = ResolveWebDir(raw_web_dir, node.config_path());
    scfg.config_path = effective_config_path;
    scfg.load_persisted_config = true;
    scfg.demo_mode = shared->sim_mode;
    scfg.sim_mode = shared->sim_mode;
    scfg.sim_rasterize = rasterize;
    scfg.sim_require_external_truth = shared->sim_mode;
    scfg.robot_transport = "talos";
    scfg.external_transport = transport;
    scfg.default_tag_size_m = tag_size_m;
    scfg.nt4_config.enabled = false;
    scfg.nt4_enabled_override = true;
    if (!raw_layout_path.empty()) {
      const auto resolved_layout =
          ResolveRelativeAsset(raw_layout_path, node.config_path());
      scfg.field_layout_path = resolved_layout.empty()
                                   ? raw_layout_path
                                   : resolved_layout.string();
    }
    scfg.seeded_cameras = std::move(seeded);

    std::shared_ptr<SharedBridgeState> st = shared;
    scfg.talos_status_fn = [st]() -> nlohmann::json {
      const std::int64_t wall_now = vision::steady_now_ns();
      const std::uint64_t frames =
          st->frames_published.load(std::memory_order_acquire);
      const std::int64_t last_pub =
          st->last_publish_wall_ns.load(std::memory_order_acquire);
      nlohmann::json age_ms = nullptr;
      if (frames > 0 && last_pub > 0 && wall_now >= last_pub) {
        age_ms = static_cast<std::int64_t>((wall_now - last_pub) /
                                           vision::kNsPerMs);
      }
      bool pose_active = false;
      bool occlusion_active = false;
      {
        std::lock_guard lk(st->sim_mu);
        pose_active =
            st->sim_mode && st->has_sim_pose &&
            (wall_now - st->latest_sim_pose_wall_ns) <= kSimTruthFreshnessWallNs;
        occlusion_active =
            st->sim_mode && st->has_sim_visibility &&
            (wall_now - st->latest_sim_vis_wall_ns) <= kSimTruthFreshnessWallNs;
      }
      return {
          {"node_name", st->node_name},
          {"connected", st->connected.load(std::memory_order_acquire)},
          {"published_topics", st->published_topics},
          {"status_topic", st->status_topic},
          {"detections_topic", st->detections_topic},
          {"frames_published", frames},
          {"last_publish_age_ms", std::move(age_ms)},
          {"sim_mode", st->sim_mode},
          {"sim_pose_active", pose_active},
          {"sim_occlusion_active", occlusion_active},
          {"use_imu_prior", st->use_imu_prior.load(std::memory_order_acquire)},
          {"imu_yaw_topic", st->imu_yaw_topic},
      };
    };

    scfg.on_talos_imu_toggle = [st](bool enabled,
                                    std::string* /*error*/) -> bool {
      st->use_imu_prior.store(enabled, std::memory_order_release);
      return true;
    };

    if (shared->sim_mode) {
      scfg.sim_truth_provider =
          [st](const std::string& cam_name,
               std::int64_t /*capture_time_ns*/) -> vision::server::SimTruthSample {
        vision::server::SimTruthSample sample;
        const std::uint32_t cam_id =
            talos::hardware::sim::VisionCameraId(cam_name);
        const std::int64_t wall_now = vision::steady_now_ns();
        std::lock_guard lk(st->sim_mu);
        if (!st->has_sim_pose || wall_now < st->latest_sim_pose_wall_ns ||
            (wall_now - st->latest_sim_pose_wall_ns) >
                kSimTruthFreshnessWallNs) {
          return sample;
        }
        sample.active = true;
        sample.robot_pose = st->latest_sim_pose;
        sample.truth_time_ns = st->latest_sim_pose_sample_ns;
        if (st->has_sim_visibility && wall_now >= st->latest_sim_vis_wall_ns &&
            (wall_now - st->latest_sim_vis_wall_ns) <=
                kSimTruthFreshnessWallNs) {
          if (auto vit = st->visible_mask_by_cam_id.find(cam_id);
              vit != st->visible_mask_by_cam_id.end()) {
            sample.occlusion_active = true;
            sample.visible_tag_mask = vit->second;
          }
        }
        return sample;
      };
    }

    server = std::make_unique<vision::server::VisionServer>(std::move(scfg));
    started = server->Start();
    if (!started) {
      CleanupTempConfig();
      throw std::runtime_error("vision: failed to start Theia VisionServer");
    }
  }

  ~Impl() {
    if (shared) {
      shared->connected.store(false, std::memory_order_release);
    }
    if (server) {
      server->Stop();
      server.reset();
    }
    CleanupTempConfig();
  }

  void CleanupTempConfig() noexcept {
    if (!delete_temp_config_on_exit || effective_config_path.empty()) return;
    std::error_code ec;
    std::filesystem::remove(effective_config_path, ec);
    std::filesystem::remove(
        std::filesystem::path(effective_config_path.string() + ".tmp"), ec);
    std::filesystem::remove(
        std::filesystem::path(effective_config_path.string() + ".bak"), ec);
  }

  void Update() {
    if (!started) return;
    const std::uint64_t now_ns = static_cast<std::uint64_t>(node.now().nanos());
    const std::int64_t wall_now_ns = vision::steady_now_ns();

    // 1. Drain optional IMU heading subscription into GyroHistoryBuffer.
    if (imu_sub.has_value() && imu_sub->updated() &&
        IsFiniteOdom(imu_sub->value())) {
      const auto& odom = imu_sub->value();
      const std::int64_t sample_ns =
          odom.sample_time_ns() > 0
              ? static_cast<std::int64_t>(odom.sample_time_ns())
              : static_cast<std::int64_t>(now_ns);
      const double omega_rad_s =
          std::isfinite(odom.velocity().omega_radps())
              ? odom.velocity().omega_radps()
              : 0.0;
      std::lock_guard lk(shared->imu_mu);
      shared->gyro_history.AddSample(sample_ns, odom.pose().yaw_rad(),
                                     omega_rad_s);
    }

    // 2. Drain --sim ground truth (/sim/state/chassis preferred, /sim/state
    //    fallback) and MuJoCo /sim/state/vision 64-bit tag occlusion bitmask.
    if (shared->sim_mode) {
      const bool chassis_fresh = chassis_sub.has_value() &&
                                 chassis_sub->fresh() &&
                                 IsFiniteChassis(chassis_sub->value());
      const bool odom_fresh = odom_truth_sub.has_value() &&
                              odom_truth_sub->fresh() &&
                              IsFiniteOdom(odom_truth_sub->value());
      const bool vis_fresh =
          visibility_sub.has_value() && visibility_sub->fresh();

      if (chassis_fresh || odom_fresh || vis_fresh) {
        std::lock_guard lk(shared->sim_mu);
        if (chassis_fresh) {
          const auto& c = chassis_sub->value();
          shared->has_sim_pose = true;
          shared->latest_sim_pose = Pose3dFromChassis(c);
          shared->latest_sim_pose_sample_ns =
              c.sample_time_ns() > 0
                  ? static_cast<std::int64_t>(c.sample_time_ns())
                  : static_cast<std::int64_t>(now_ns);
          shared->latest_sim_pose_wall_ns = wall_now_ns;
        } else if (odom_fresh) {
          const auto& o = odom_truth_sub->value();
          shared->has_sim_pose = true;
          shared->latest_sim_pose = Pose3dFromOdom(o);
          shared->latest_sim_pose_sample_ns =
              o.sample_time_ns() > 0
                  ? static_cast<std::int64_t>(o.sample_time_ns())
                  : static_cast<std::int64_t>(now_ns);
          shared->latest_sim_pose_wall_ns = wall_now_ns;
        }

        if (vis_fresh) {
          const auto& v = visibility_sub->value();
          const auto* ids = v.camera_id();
          const auto* masks = v.visible_tag_mask();
          const std::size_t count = std::min<std::size_t>(
              v.camera_count(), ids && masks ? ids->size() : 0U);
          bool matched_any = false;
          for (std::size_t i = 0; i < count; ++i) {
            const std::uint32_t cid = ids->Get(static_cast<flatbuffers::uoffset_t>(i));
            const std::uint64_t mask =
                masks->Get(static_cast<flatbuffers::uoffset_t>(i));
            shared->visible_mask_by_cam_id[cid] = mask;
            if (std::find(shared->camera_ids.begin(), shared->camera_ids.end(),
                          cid) != shared->camera_ids.end()) {
              matched_any = true;
            }
          }
          if (matched_any) {
            shared->has_sim_visibility = true;
            shared->latest_sim_vis_wall_ns = wall_now_ns;
          }
        }
      }
    }

    // 3. Drain outbound per-camera PoseObservations, ObjectDetectionFrames, and
    //    aggregate VisionStatus strictly on the talOS node thread.
    std::vector<std::vector<geometry::PoseObservation>> ready_obs(
        pose_pubs.size());
    std::vector<world::ObjectDetectionFrame> ready_dets;
    bool emit_status = false;
    vision::VisionStatus agg_status{};

    {
      std::lock_guard lk(shared->out_mu);
      for (std::size_t i = 0; i < shared->pending_obs.size(); ++i) {
        auto& q = shared->pending_obs[i];
        while (!q.empty()) {
          const auto& front = q.front();
          if (shared->sim_mode && shared->sim_timestamp_lag_ns[i] > 0 &&
              front.delivery_ns > now_ns) {
            break;
          }
          ready_obs[i].push_back(front.obs);
          q.pop_front();
        }
      }
      while (!shared->pending_detections.empty()) {
        ready_dets.push_back(shared->pending_detections.front());
        shared->pending_detections.pop_front();
      }

      const bool periodic_due =
          (last_status_publish_ns == 0) ||
          (now_ns >= last_status_publish_ns &&
           (now_ns - last_status_publish_ns) >= kStatusPublishIntervalNs);
      if (shared->telemetry_dirty || periodic_due) {
        shared->telemetry_dirty = false;
        emit_status = true;
        std::uint64_t total_cap = 0;
        std::uint64_t total_proc = 0;
        std::uint64_t total_drop = 0;
        std::uint64_t max_latency_us = 0;
        std::uint64_t min_period_us = std::numeric_limits<std::uint64_t>::max();
        std::uint32_t total_tags = 0;
        bool any_healthy = false;
        bool all_controls_applied = true;
        for (const auto& t : shared->cam_telemetry) {
          total_cap += t.frames_captured;
          total_proc += t.frames_processed;
          total_drop += t.frames_dropped;
          max_latency_us = std::max(max_latency_us, t.last_latency_us);
          if (t.frame_period_us > 0) {
            min_period_us = std::min(min_period_us, t.frame_period_us);
          }
          total_tags += t.visible_tag_count;
          any_healthy = any_healthy || t.healthy;
          all_controls_applied = all_controls_applied && t.controls_applied;
        }
        const std::uint64_t effective_period_us =
            (min_period_us == std::numeric_limits<std::uint64_t>::max())
                ? 0ULL
                : min_period_us;
        agg_status = vision::VisionStatus{
            total_cap,
            total_proc,
            total_drop,
            effective_period_us,
            max_latency_us,
            0ULL,  // range_rejected_count
            total_tags,
            any_healthy,
            0ULL,  // reconnect_count
            0ULL,  // stall_count
            0ULL,  // control_failure_count
            all_controls_applied,
            0ULL,   // sim_truth_outage_count
            0ULL,   // stale_timestamp_count
            false,  // alert_warning_stale_timestamps
            false,  // alert_error_empty_device
            false,  // alert_error_worker_stalled
        };
      }
    }

    std::uint64_t published_now = 0;
    for (std::size_t i = 0; i < ready_obs.size(); ++i) {
      for (const auto& obs : ready_obs[i]) {
        pose_pubs[i].send(obs);
        ++published_now;
      }
    }
    if (published_now > 0) {
      shared->frames_published.fetch_add(published_now,
                                         std::memory_order_release);
      shared->last_publish_wall_ns.store(wall_now_ns,
                                         std::memory_order_release);
    }
    if (detections_pub.has_value()) {
      for (const auto& det_frame : ready_dets) {
        detections_pub->send(det_frame);
      }
    }
    if (emit_status && status_pub.has_value()) {
      status_pub->send(agg_status);
      last_status_publish_ns = now_ns;
    }
  }
};

VisionServerNode::VisionServerNode(talos::Node& node)
    : impl_(std::make_unique<Impl>(node)) {}

VisionServerNode::~VisionServerNode() = default;

void VisionServerNode::update() { impl_->Update(); }

std::uint16_t VisionServerNode::http_port() const noexcept {
  return (impl_ && impl_->server) ? impl_->server->bound_port() : 0;
}

bool VisionServerNode::server_started() const noexcept {
  return impl_ && impl_->started;
}

const std::vector<std::string>& VisionServerNode::camera_names()
    const noexcept {
  return impl_->shared->camera_names;
}

std::filesystem::path VisionServerNode::effective_runtime_config_path() const {
  return impl_ ? impl_->effective_config_path : std::filesystem::path{};
}

}  // namespace talos_vision
