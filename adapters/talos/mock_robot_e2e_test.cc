#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <numbers>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "geometry/geometry_generated.h"
#include "rules_cc/cc/runfiles/runfiles.h"
#include "sim/sim_generated.h"
#include "sim/topics.h"
#include "talOS/events/log/log_reader.h"
#include "talOS/node/allocation_probe.h"
#include "talOS/node/testing.h"
#include "talos_vision/camera_node.hpp"
#include "vision/vision_generated.h"

namespace talos_vision {
namespace {

using namespace std::chrono_literals;

std::string Runfile(const char* env) {
  std::string error;
  std::unique_ptr<rules_cc::cc::runfiles::Runfiles> runfiles(
      rules_cc::cc::runfiles::Runfiles::CreateForTest(BAZEL_CURRENT_REPOSITORY,
                                                      &error));
  const char* location = std::getenv(env);
  if (!runfiles || location == nullptr) {
    throw std::runtime_error(std::string("runfile unavailable: ") + env + " " +
                             error);
  }
  return runfiles->Rlocation(location);
}

std::filesystem::path MakeTempDir(const std::string& tag) {
  const auto dir =
      std::filesystem::path(::testing::TempDir()) / ("talos_vision_e2e_" + tag);
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

constexpr std::uint32_t TestFnv1a32(std::string_view text) noexcept {
  std::uint32_t h = 2166136261u;
  for (const char c : text) {
    h ^= static_cast<unsigned char>(c);
    h *= 16777619u;
  }
  return h;
}

struct ProcessResult {
  int exit_code{-1};
  std::string output;
};

pid_t SpawnBinary(const std::string& bin, const std::vector<std::string>& args,
                  const std::string& log_stdout_path) {
  const pid_t pid = ::fork();
  if (pid == 0) {
    FILE* f = std::fopen(log_stdout_path.c_str(), "w");
    if (f != nullptr) {
      ::dup2(fileno(f), STDOUT_FILENO);
      ::dup2(fileno(f), STDERR_FILENO);
      std::fclose(f);
    }
    std::vector<char*> argv;
    argv.reserve(args.size() + 2);
    argv.push_back(const_cast<char*>(bin.c_str()));
    for (const auto& a : args) {
      argv.push_back(const_cast<char*>(a.c_str()));
    }
    argv.push_back(nullptr);
    ::execv(bin.c_str(), argv.data());
    ::_exit(127);
  }
  return pid;
}

ProcessResult WaitProcess(pid_t pid, const std::string& log_stdout_path) {
  int status = 0;
  ::waitpid(pid, &status, 0);
  ProcessResult res;
  res.exit_code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  std::ifstream in(log_stdout_path);
  std::ostringstream ss;
  ss << in.rdbuf();
  res.output = ss.str();
  return res;
}

template <typename T>
std::vector<T> ReadAcceptedTopicRecords(const std::string& tlog_path,
                                        std::string_view topic_name) {
  talos::event::log::LogReader reader(tlog_path);
  std::optional<std::uint16_t> source_id;
  for (const auto& entry : reader.manifest()) {
    if (entry.name == topic_name &&
        entry.kind == talos::event::SourceKind::SENDER) {
      source_id = entry.id;
      break;
    }
  }
  if (!source_id.has_value()) return {};
  std::vector<T> out;
  talos::event::log::LogReader::Record rec;
  while (reader.next(rec)) {
    if (rec.header.source_id == *source_id &&
        talos::event::log::IsAcceptedSend(rec.header) &&
        rec.payload.size() >= sizeof(T)) {
      T msg{};
      std::memcpy(&msg, rec.payload.data(), sizeof(T));
      out.push_back(msg);
    }
  }
  return out;
}

// Multi-process real POSIX shared-memory IPC test:
// Runs `//:node` (`front_left_camera`) and `//:mock_robot_consumer`
// (`mock_robot_consumer`) as separate OS processes exchanging FlatBuffers
// structs (/sim/state, /sim/state/chassis, /front_left_camera/state,
// /front_left_camera/status, /mock_robot_consumer/state) over RTMS shm rings.
// Sets `publish_sim_truth = true` explicitly for standalone runs without
// `sim_gateway`, and verifies `publish_sim_truth = false` omits /sim/state*
// publishers so running beside `sim_gateway` never causes a two-writer conflict.
TEST(MockRobotE2ETest, MultiProcessPosixShmIpcAndDescribe) {
  const auto cam_bin =
      std::filesystem::absolute(Runfile("TALOS_TEST_NODE")).string();
  const auto consumer_bin =
      std::filesystem::absolute(Runfile("TALOS_MOCK_CONSUMER")).string();
  const auto layout_path =
      std::filesystem::absolute(Runfile("TALOS_TEST_LAYOUT")).string();

  const auto tmp = MakeTempDir("multiprocess_shm");
  const auto cfg_path = (tmp / "robot.toml").string();
  {
    std::ofstream cfg(cfg_path);
    cfg << "[robot]\n"
        << "name = \"mock_robot_e2e\"\n"
        << "period_us = 10000\n"
        << "command_timeout_us = 200000\n"
        << "status_hz = 100.0\n"
        << "commissioned = false\n\n"
        << "[subsystems.front_left_camera]\n"
        << "node = \"//:node\"\n"
        << "period_us = 10000\n"
        << "rasterize = true\n"
        << "backend = \"cpu\"\n"
        << "field_layout_path = " << std::quoted(layout_path) << "\n"
        << "[subsystems.front_left_camera.camera]\n"
        << "id = 0\n"
        << "width = 1280\nheight = 720\nfps = 30.0\n"
        << "fx = 820.0\nfy = 820.0\ncx = 640.0\ncy = 360.0\n"
        << "distortion_model = \"pinhole\"\n"
        << "x_m = 0.25\ny_m = 0.0\nz_m = 0.50\n"
        << "roll_rad = 0.0\npitch_rad = -0.05\nyaw_rad = 0.0\n\n"
        << "[subsystems.mock_robot_consumer]\n"
        << "node = \"//:mock_robot_consumer\"\n"
        << "period_us = 10000\n"
        << "publish_sim_truth = true\n"
        << "camera_name = \"front_left_camera\"\n"
        << "x_m = 2.7\ny_m = 4.0\nz_m = 0.08\n"
        << "roll_rad = 0.03\npitch_rad = -0.02\nyaw_rad = 0.06\n"
        << "visible_tag_mask = 7\n";
  }

  // 1. Verify --describe succeeds cleanly on mock_robot_consumer:
  //    - with --sim and publish_sim_truth = true, /sim/state* is declared;
  //    - without --sim (even with publish_sim_truth = true), /sim/state* is
  //      omitted;
  //    - with --sim and publish_sim_truth = false (or omitted, default false),
  //      /sim/state* is omitted (no two-writer collision with sim_gateway).
  {
    const auto desc_out = (tmp / "describe.log").string();
    const pid_t pid = SpawnBinary(
        consumer_bin, {"--describe", "--sim", "--config", cfg_path}, desc_out);
    ASSERT_GT(pid, 0);
    const auto res = WaitProcess(pid, desc_out);
    EXPECT_EQ(res.exit_code, 0) << res.output;
    EXPECT_NE(res.output.find("/sim/state/chassis"), std::string::npos)
        << res.output;
    EXPECT_NE(res.output.find("/front_left_camera/state"), std::string::npos)
        << res.output;
  }
  {
    const auto desc_out = (tmp / "describe_nonsim.log").string();
    const pid_t pid =
        SpawnBinary(consumer_bin, {"--describe", "--config", cfg_path},
                    desc_out);
    ASSERT_GT(pid, 0);
    const auto res = WaitProcess(pid, desc_out);
    EXPECT_EQ(res.exit_code, 0) << res.output;
    EXPECT_EQ(res.output.find("/sim/state"), std::string::npos) << res.output;
  }
  {
    const auto no_truth_cfg = (tmp / "robot_with_gateway.toml").string();
    {
      std::ifstream src(cfg_path);
      std::ostringstream content;
      content << src.rdbuf();
      std::string text = content.str();
      const auto pos = text.find("publish_sim_truth = true");
      ASSERT_NE(pos, std::string::npos);
      text.replace(pos, std::string_view("publish_sim_truth = true").size(),
                   "publish_sim_truth = false");
      std::ofstream dst(no_truth_cfg);
      dst << text;
    }
    const auto desc_out = (tmp / "describe_no_truth.log").string();
    const pid_t pid = SpawnBinary(
        consumer_bin, {"--describe", "--sim", "--config", no_truth_cfg},
        desc_out);
    ASSERT_GT(pid, 0);
    const auto res = WaitProcess(pid, desc_out);
    EXPECT_EQ(res.exit_code, 0) << res.output;
    EXPECT_EQ(res.output.find("/sim/state"), std::string::npos) << res.output;
    EXPECT_NE(res.output.find("/front_left_camera/state"), std::string::npos)
        << res.output;
    EXPECT_NE(res.output.find("/mock_robot_consumer/state"), std::string::npos)
        << res.output;
  }
  {
    const auto default_cfg = (tmp / "robot_default_truth.toml").string();
    {
      std::ifstream src(cfg_path);
      std::ostringstream content;
      content << src.rdbuf();
      std::string text = content.str();
      const auto pos = text.find("publish_sim_truth = true\n");
      ASSERT_NE(pos, std::string::npos);
      text.erase(pos, std::string_view("publish_sim_truth = true\n").size());
      std::ofstream dst(default_cfg);
      dst << text;
    }
    const auto desc_out = (tmp / "describe_default.log").string();
    const pid_t pid = SpawnBinary(
        consumer_bin, {"--describe", "--sim", "--config", default_cfg},
        desc_out);
    ASSERT_GT(pid, 0);
    const auto res = WaitProcess(pid, desc_out);
    EXPECT_EQ(res.exit_code, 0) << res.output;
    EXPECT_EQ(res.output.find("/sim/state"), std::string::npos) << res.output;
  }

  // 2. Run front_left_camera + mock_robot_consumer concurrently over real SHM.
  const auto cam_tlog = (tmp / "cam.tlog").string();
  const auto consumer_tlog = (tmp / "consumer.tlog").string();
  const auto cam_stdout = (tmp / "cam.stdout").string();
  const auto consumer_stdout = (tmp / "consumer.stdout").string();

  const pid_t cam_pid = SpawnBinary(
      cam_bin, {"--sim", "--duration-s", "2", "--log", cam_tlog, "--config",
                cfg_path},
      cam_stdout);
  const pid_t consumer_pid = SpawnBinary(
      consumer_bin,
      {"--sim", "--duration-s", "2", "--log", consumer_tlog, "--config",
       cfg_path},
      consumer_stdout);
  ASSERT_GT(cam_pid, 0);
  ASSERT_GT(consumer_pid, 0);

  const auto cam_res = WaitProcess(cam_pid, cam_stdout);
  const auto consumer_res = WaitProcess(consumer_pid, consumer_stdout);
  EXPECT_EQ(cam_res.exit_code, 0) << cam_res.output;
  EXPECT_EQ(consumer_res.exit_code, 0) << consumer_res.output;

  const auto obs_list = ReadAcceptedTopicRecords<geometry::PoseObservation>(
      cam_tlog, "/front_left_camera/state");
  const auto status_list = ReadAcceptedTopicRecords<vision::VisionStatus>(
      cam_tlog, "/front_left_camera/status");
  const auto est_list = ReadAcceptedTopicRecords<geometry::PoseEstimate>(
      consumer_tlog, "/mock_robot_consumer/state");

  ASSERT_FALSE(obs_list.empty());
  ASSERT_FALSE(status_list.empty());
  ASSERT_FALSE(est_list.empty());

  bool saw_valid_obs = false;
  for (const auto& obs : obs_list) {
    if (obs.valid()) {
      saw_valid_obs = true;
      EXPECT_GE(obs.tag_count(), 2u);
      EXPECT_NEAR(obs.pose().x_m(), 2.7, 0.05);
      EXPECT_NEAR(obs.pose().y_m(), 4.0, 0.05);
      EXPECT_NEAR(obs.pose().yaw_rad(), 0.06, 0.03);
    }
  }
  EXPECT_TRUE(saw_valid_obs);

  bool saw_healthy = false;
  for (const auto& st : status_list) {
    EXPECT_FALSE(st.alert_error_empty_device());
    EXPECT_FALSE(st.alert_error_worker_stalled());
    if (st.healthy() && st.frames_processed_count() >= 1 &&
        st.visible_tag_count() >= 2) {
      saw_healthy = true;
    }
  }
  EXPECT_TRUE(saw_healthy);

  const auto& last_est = est_list.back();
  EXPECT_TRUE(last_est.localized());
  EXPECT_TRUE(last_est.valid());
  EXPECT_GE(last_est.observation_accepted_count(), 1u);
  EXPECT_NEAR(last_est.pose().x_m(), 2.7, 0.05);
  EXPECT_NEAR(last_est.pose().y_m(), 4.0, 0.05);
  EXPECT_NEAR(last_est.pose().yaw_rad(), 0.06, 0.03);

  std::filesystem::remove_all(tmp);
}

class MockRobotSimAndConsumer {
 public:
  explicit MockRobotSimAndConsumer(talos::Node& node)
      : node_(node),
        sim_state_(node.publish<geometry::OdometrySample>(sim::topics::kState)),
        chassis_(node.publish<sim::ChassisPose>(sim::topics::kChassis)),
        visibility_(node.publish<sim::VisionVisibility>(sim::topics::kVision)),
        cam_state_(node.subscribe<geometry::PoseObservation>(
            "/front_left_camera/state")),
        cam_status_(
            node.subscribe<vision::VisionStatus>("/front_left_camera/status")),
        estimate_(node.publish<geometry::PoseEstimate>("state")) {}

  void SetChassis(double x, double y, double z, double roll, double pitch,
                  double yaw) {
    x_ = x;
    y_ = y;
    z_ = z;
    roll_ = roll;
    pitch_ = pitch;
    yaw_ = yaw;
  }

  void SetVisibleMask(std::optional<std::uint64_t> mask) { mask_ = mask; }

  void update() {
    const auto now_ns = static_cast<std::uint64_t>(node_.now().nanos());
    sim_state_.send(geometry::OdometrySample{
        now_ns, geometry::Pose2d{x_, y_, yaw_}, geometry::Twist2d{0, 0, 0}});
    chassis_.send(sim::ChassisPose{now_ns, x_, y_, z_, roll_, pitch_, yaw_, 0.0,
                                   0.0, 0.0, 0.0, 0.0, 0.0});
    if (mask_.has_value()) {
      sim::VisionVisibility vis{};
      vis.mutate_sample_time_ns(now_ns);
      vis.mutate_camera_count(1);
      vis.mutate_tag_count(10);
      vis.mutable_camera_id()->Mutate(0, TestFnv1a32("front_left_camera"));
      vis.mutable_visible_tag_mask()->Mutate(0, *mask_);
      visibility_.send(vis);
    }

    const bool status_ok = cam_status_.has_value() && cam_status_.fresh() &&
                           cam_status_->healthy() &&
                           !cam_status_->alert_error_empty_device() &&
                           !cam_status_->alert_error_worker_stalled();
    if (cam_state_.updated()) {
      if (cam_state_->valid() && status_ok) {
        ++accepted_;
        localized_ = true;
        last_pose_ = cam_state_->pose();
        last_ns_ = cam_state_->sample_time_ns();
      } else {
        ++rejected_;
      }
    }
    estimate_.send(geometry::PoseEstimate{
        last_ns_, last_pose_, geometry::Twist2d{0, 0, 0},
        cam_state_.has_value() && cam_state_.fresh() && cam_state_->valid() &&
            status_ok,
        localized_, accepted_, rejected_});
  }

 private:
  talos::Node& node_;
  double x_{2.7}, y_{4.0}, z_{0.0}, roll_{0.0}, pitch_{0.0}, yaw_{0.0};
  std::optional<std::uint64_t> mask_;
  talos::Publisher<geometry::OdometrySample> sim_state_;
  talos::Publisher<sim::ChassisPose> chassis_;
  talos::Publisher<sim::VisionVisibility> visibility_;
  talos::Subscription<geometry::PoseObservation> cam_state_;
  talos::Subscription<vision::VisionStatus> cam_status_;
  talos::Publisher<geometry::PoseEstimate> estimate_;
  geometry::Pose2d last_pose_{};
  std::uint64_t last_ns_{0};
  bool localized_{false};
  std::uint32_t accepted_{0};
  std::uint32_t rejected_{0};
};

// R2 + REQ-DEV-54: Upside-down camera mount (roll = 180 deg) localizes 6-DoF
// robot poses end-to-end across both direct projection and rasterized
// AprilTag3 detection + VisionPipeline without mutating raw pixels.
TEST(MockRobotE2ETest, UpsideDownRoll180DegCameraMountEndToEnd) {
  const auto base_cfg =
      std::filesystem::absolute(Runfile("TALOS_TEST_CONFIG")).string();
  for (bool rasterize : {false, true}) {
    SCOPED_TRACE(rasterize ? "rasterize=true" : "rasterize=false");
    std::ostringstream toml;
    toml << "include = " << std::quoted(base_cfg) << "\n"
         << "[subsystems.front_left_camera]\n"
         << "rasterize = " << (rasterize ? "true" : "false") << "\n"
         << "backend = \"cpu\"\n"
         << "period_us = 10000\n"
         << "[subsystems.front_left_camera.camera]\n"
         << "roll_rad = " << std::setprecision(17) << std::numbers::pi << "\n"
         << "pitch_rad = 0.0\n"
         << "yaw_rad = 0.0\n"
         << "[subsystems.mock_robot]\n"
         << "node = \"//:mock_robot_consumer\"\n"
         << "period_us = 10000\n";

    auto sim = talos::testing::Sim::FromToml(toml.str());
    auto& mock = sim.add<MockRobotSimAndConsumer>("mock_robot");
    auto& cam = sim.add<CameraNode>("front_left_camera");

    const double tx = 2.7;
    const double ty = 4.0;
    const double tz = 0.10;
    const double troll = 0.05;
    const double tpitch = -0.04;
    const double tyaw = 0.06;
    mock.SetChassis(tx, ty, tz, troll, tpitch, tyaw);

    for (int i = 0; i < 10; ++i) {
      sim.step(10ms);
      if (rasterize) {
        ASSERT_TRUE(cam.WaitForSimWorker(60s));
      }
      const auto est = sim.latest<geometry::PoseEstimate>("/mock_robot/state");
      if (est && est->valid() && est->localized()) break;
    }

    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    const auto est = sim.latest<geometry::PoseEstimate>("/mock_robot/state");
    ASSERT_TRUE(obs.has_value());
    ASSERT_TRUE(st.has_value());
    ASSERT_TRUE(est.has_value());

    EXPECT_TRUE(obs->valid());
    EXPECT_GE(obs->tag_count(), 2u);
    EXPECT_NEAR(obs->pose().x_m(), tx, 0.05);
    EXPECT_NEAR(obs->pose().y_m(), ty, 0.05);
    EXPECT_NEAR(obs->pose().yaw_rad(), tyaw, 0.03);

    EXPECT_TRUE(st->healthy());
    EXPECT_GE(st->visible_tag_count(), 2u);
    EXPECT_FALSE(st->alert_error_empty_device());
    EXPECT_FALSE(st->alert_error_worker_stalled());

    EXPECT_TRUE(est->localized());
    EXPECT_TRUE(est->valid());
    EXPECT_GE(est->observation_accepted_count(), 1u);
    EXPECT_NEAR(est->pose().x_m(), tx, 0.05);
    EXPECT_NEAR(est->pose().y_m(), ty, 0.05);
    EXPECT_NEAR(est->pose().yaw_rad(), tyaw, 0.03);
  }
}

// REQ-DEV-54 + REQ-RT-06: Verifies VisionVisibility occlusion masking,
// VisionStatus health/alerts, and zero-allocation steady-state update().
TEST(MockRobotE2ETest, OcclusionMaskStatusAndZeroAllocationConsumer) {
  const auto base_cfg =
      std::filesystem::absolute(Runfile("TALOS_TEST_CONFIG")).string();
  std::ostringstream toml;
  toml << "include = " << std::quoted(base_cfg) << "\n"
       << "[subsystems.front_left_camera]\n"
       << "rasterize = false\n"
       << "backend = \"cpu\"\n"
       << "period_us = 10000\n"
       << "[subsystems.front_left_camera.camera]\n"
       << "pitch_rad = 0.0\n"
       << "[subsystems.mock_robot]\n"
       << "node = \"//:mock_robot_consumer\"\n"
       << "period_us = 10000\n";

  auto sim = talos::testing::Sim::FromToml(toml.str());
  auto& mock = sim.add<MockRobotSimAndConsumer>("mock_robot");
  sim.add<CameraNode>("front_left_camera");

  mock.SetChassis(2.7, 4.0, 0.08, 0.02, 0.03, 0.0);

  // 1. All 3 front tags visible.
  mock.SetVisibleMask(0x7ULL);
  sim.step(30ms);
  auto st = sim.latest<vision::VisionStatus>("/front_left_camera/status");
  auto est = sim.latest<geometry::PoseEstimate>("/mock_robot/state");
  ASSERT_TRUE(st.has_value());
  ASSERT_TRUE(est.has_value());
  EXPECT_TRUE(st->healthy());
  EXPECT_EQ(st->visible_tag_count(), 3u);
  EXPECT_TRUE(est->valid());
  EXPECT_TRUE(est->localized());

  // 2. Occlude tag 2 -> 2 tags remain, pose still valid and accurate.
  mock.SetVisibleMask((1ULL << 0) | (1ULL << 2));
  sim.step(30ms);
  st = sim.latest<vision::VisionStatus>("/front_left_camera/status");
  est = sim.latest<geometry::PoseEstimate>("/mock_robot/state");
  ASSERT_TRUE(st.has_value());
  ASSERT_TRUE(est.has_value());
  EXPECT_TRUE(st->healthy());
  EXPECT_EQ(st->visible_tag_count(), 2u);
  EXPECT_TRUE(est->valid());
  EXPECT_NEAR(est->pose().x_m(), 2.7, 0.04);
  EXPECT_NEAR(est->pose().y_m(), 4.0, 0.04);

  // 3. Full occlusion (mask = 0) -> healthy = true, valid = false.
  mock.SetVisibleMask(0ULL);
  sim.step(30ms);
  st = sim.latest<vision::VisionStatus>("/front_left_camera/status");
  est = sim.latest<geometry::PoseEstimate>("/mock_robot/state");
  ASSERT_TRUE(st.has_value());
  ASSERT_TRUE(est.has_value());
  EXPECT_TRUE(st->healthy());
  EXPECT_EQ(st->visible_tag_count(), 0u);
  EXPECT_FALSE(est->valid());
  EXPECT_TRUE(est->localized());

  // 4. Restore visibility -> zero allocations during steady-state multi-node
  // updates.
  mock.SetVisibleMask(0x7ULL);
  sim.step(30ms);
  if (const auto why = talos::testing::AllocationProbe::Unsupported();
      why.empty()) {
    talos::testing::AllocationProbe probe;
    probe.start();
    sim.step(50ms);
    EXPECT_EQ(probe.stop(), 0u) << probe.sites();
  }
  est = sim.latest<geometry::PoseEstimate>("/mock_robot/state");
  ASSERT_TRUE(est.has_value());
  EXPECT_TRUE(est->valid());
  EXPECT_GE(est->observation_accepted_count(), 2u);
}

}  // namespace
}  // namespace talos_vision
