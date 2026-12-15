#include "talos_vision/vision_server_node.hpp"

#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <nlohmann/json.hpp>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

#include "geometry/geometry_generated.h"
#include "rules_cc/cc/runfiles/runfiles.h"
#include "sim/sim_generated.h"
#include "sim/topics.h"
#include "talOS/hardware/sim_vision_id.h"
#include "talOS/node/testing.h"
#include "vision/vision_generated.h"
#include "world/world_generated.h"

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

struct HttpResp {
  int status{0};
  std::string body;
};

HttpResp DoHttp(std::uint16_t port, const std::string& method,
                const std::string& path, const std::string& body = "") {
  HttpResp res;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return res;
  timeval tv{.tv_sec = 3, .tv_usec = 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return res;
  }
  std::string req = method + " " + path + " HTTP/1.1\r\n" +
                    "Host: 127.0.0.1:" + std::to_string(port) + "\r\n" +
                    "Origin: http://127.0.0.1:" + std::to_string(port) +
                    "\r\nConnection: close\r\n";
  if (!body.empty()) {
    req += "Content-Type: application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n";
  }
  req += "\r\n" + body;
  (void)::send(fd, req.data(), req.size(), 0);
  std::string raw;
  char buf[4096];
  for (;;) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n > 0) {
      raw.append(buf, static_cast<std::size_t>(n));
    } else {
      break;
    }
  }
  ::close(fd);
  const auto sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) return res;
  const std::string hdrs = raw.substr(0, sep);
  res.body = raw.substr(sep + 4);
  const auto sp = hdrs.find(' ');
  if (sp != std::string::npos) {
    res.status = std::stoi(hdrs.substr(sp + 1, 3));
  }
  return res;
}

std::filesystem::path WriteTestRobotConfig(const std::filesystem::path& dir,
                                           const std::string& layout_path,
                                           bool rasterize,
                                           std::uint16_t http_port) {
  std::filesystem::create_directories(dir / "subsystems");
  const auto vision_toml = dir / "subsystems" / "vision.toml";
  {
    std::ofstream f(vision_toml);
    f << "[subsystem]\n"
      << "name = \"vision\"\n"
      << "node = \"//:vision_server\"\n"
      << "critical = false\n"
      << "period_us = 10000\n"
      << "field_layout_path = " << std::quoted(layout_path) << "\n"
      << "http_port = " << http_port << "\n"
      << "bind_address = \"127.0.0.1\"\n"
      << "rasterize = " << (rasterize ? "true" : "false") << "\n"
      << "use_imu_prior = false\n"
      << "imu_yaw_topic = \"/drivetrain/state/odometry\"\n"
      << "fps = 50.0\n"
      << "camera_names = [\"front_left\", \"front_right\"]\n\n"
      << "[cameras.front_left]\n"
      << "x_m = 0.25\n"
      << "y_m = 0.18\n"
      << "z_m = 0.45\n"
      << "roll_rad = 0.0\n"
      << "pitch_rad = 0.0\n"
      << "yaw_rad = 0.0\n"
      << "fx = 520.0\n"
      << "fy = 520.0\n"
      << "cx = 320.0\n"
      << "cy = 180.0\n"
      << "width = 640\n"
      << "height = 360\n\n"
      << "[cameras.front_right]\n"
      << "x_m = 0.25\n"
      << "y_m = -0.18\n"
      << "z_m = 0.45\n"
      << "roll_rad = 0.0\n"
      << "pitch_rad = 0.0\n"
      << "yaw_rad = 0.0\n"
      << "fx = 520.0\n"
      << "fy = 520.0\n"
      << "cx = 320.0\n"
      << "cy = 180.0\n"
      << "width = 640\n"
      << "height = 360\n";
  }

  const auto robot_toml = dir / "robot.toml";
  {
    std::ofstream f(robot_toml);
    f << "[robot]\n"
      << "name = \"vision_server_node_test\"\n"
      << "period_us = 10000\n"
      << "command_timeout_us = 100000\n"
      << "status_hz = 200.0\n"
      << "commissioned = false\n\n"
      << "[[subsystems]]\n"
      << "name = \"vision\"\n"
      << "path = \"subsystems/vision.toml\"\n";
  }
  return robot_toml;
}

TEST(VisionServerNodeTest, DescribeSucceedsWithoutBindingHttpOrCameras) {
  const auto tmp = std::filesystem::path(::testing::TempDir()) /
                   ("talos_vision_srv_describe_" + std::to_string(::getpid()));
  std::filesystem::remove_all(tmp);
  const auto layout_path =
      std::filesystem::absolute(Runfile("TALOS_TEST_LAYOUT")).string();
  const auto robot_toml = WriteTestRobotConfig(tmp, layout_path, false, 5806);
  const auto bin =
      std::filesystem::absolute(Runfile("TALOS_VISION_SERVER_NODE")).string();

  const std::string cmd =
      "'" + bin + "' --describe --sim --config '" + robot_toml.string() +
      "' 2>&1";
  FILE* pipe = ::popen(cmd.c_str(), "r");
  ASSERT_NE(pipe, nullptr);
  std::string out;
  char buf[4096];
  while (const auto n = std::fread(buf, 1, sizeof(buf), pipe)) {
    out.append(buf, n);
  }
  const int st = ::pclose(pipe);
  ASSERT_TRUE(WIFEXITED(st));
  ASSERT_EQ(WEXITSTATUS(st), 0) << out;
  EXPECT_NE(out.find("/vision/state/front_left"), std::string::npos) << out;
  EXPECT_NE(out.find("/vision/state/front_right"), std::string::npos) << out;
  EXPECT_NE(out.find("/vision/status"), std::string::npos) << out;
  EXPECT_NE(out.find("/vision/event/detections"), std::string::npos) << out;

  std::filesystem::remove_all(tmp);
}

TEST(VisionServerNodeTest,
     SimPublishesPerCameraPosesRespectsOcclusionTogglesImuAndCleansTempConfig) {
  const auto tmp = std::filesystem::path(::testing::TempDir()) /
                   ("talos_vision_srv_sim_" + std::to_string(::getpid()));
  std::filesystem::remove_all(tmp);
  const auto layout_path =
      std::filesystem::absolute(Runfile("TALOS_TEST_LAYOUT")).string();
  const auto robot_toml = WriteTestRobotConfig(tmp, layout_path, false, 0);

  std::filesystem::path sim_temp_cfg;
  {
    talos::testing::Sim sim(robot_toml.string());
    auto& node = sim.add<VisionServerNode>("vision");
    ASSERT_TRUE(node.server_started());
    const std::uint16_t port = node.http_port();
    ASSERT_GT(port, 0u);
    sim_temp_cfg = node.effective_runtime_config_path();
    ASSERT_FALSE(sim_temp_cfg.empty());

    const auto fl_id = talos::hardware::sim::VisionCameraId("front_left");
    const auto fr_id = talos::hardware::sim::VisionCameraId("front_right");

    auto send_truth = [&](double x_m, double y_m, std::uint64_t fl_mask,
                          std::uint64_t fr_mask) {
      const std::uint64_t t_ns = static_cast<std::uint64_t>(sim.now().nanos());
      sim::ChassisPose chassis{t_ns, x_m, y_m, 0.0, 0.0, 0.0, 0.0,
                               0.0,  0.0, 0.0, 0.0, 0.0, 0.0};
      sim.publish(sim::topics::kChassis, chassis);

      sim::VisionVisibility vis{};
      vis.mutate_sample_time_ns(t_ns);
      vis.mutate_camera_count(2);
      vis.mutate_tag_count(10);
      vis.mutable_camera_id()->Mutate(0, fl_id);
      vis.mutable_camera_id()->Mutate(1, fr_id);
      vis.mutable_visible_tag_mask()->Mutate(0, fl_mask);
      vis.mutable_visible_tag_mask()->Mutate(1, fr_mask);
      sim.publish(sim::topics::kVision, vis);
    };

    // 1. Place robot at (2.5, 4.0) facing tags 1, 2, 3 at x=6.0 -> valid poses
    //    on BOTH /vision/state/front_left and /vision/state/front_right.
    bool got_fl = false;
    bool got_fr = false;
    bool got_status = false;
    geometry::PoseObservation fl_obs{};
    geometry::PoseObservation fr_obs{};
    for (int i = 0; i < 60 && !(got_fl && got_fr && got_status); ++i) {
      send_truth(2.5, 4.0, ~0ULL, ~0ULL);
      sim.step(10ms);
      std::this_thread::sleep_for(15ms);
      if (const auto fl =
              sim.latest<geometry::PoseObservation>("/vision/state/front_left");
          fl.has_value() && fl->valid()) {
        got_fl = true;
        fl_obs = *fl;
      }
      if (const auto fr =
              sim.latest<geometry::PoseObservation>("/vision/state/front_right");
          fr.has_value() && fr->valid()) {
        got_fr = true;
        fr_obs = *fr;
      }
      if (const auto st = sim.latest<vision::VisionStatus>("/vision/status");
          st.has_value() && st->frames_processed_count() > 0) {
        got_status = true;
      }
    }
    ASSERT_TRUE(got_fl);
    ASSERT_TRUE(got_fr);
    ASSERT_TRUE(got_status);
    EXPECT_NEAR(fl_obs.pose().x_m(), 2.5, 0.08);
    EXPECT_NEAR(fl_obs.pose().y_m(), 4.0, 0.08);
    EXPECT_GT(fl_obs.tag_count(), 0u);
    EXPECT_NEAR(fr_obs.pose().x_m(), 2.5, 0.08);
    EXPECT_NEAR(fr_obs.pose().y_m(), 4.0, 0.08);

    // 2. Occlude front_left (mask=0) while keeping front_right unobstructed.
    bool fl_occluded = false;
    for (int i = 0; i < 60 && !fl_occluded; ++i) {
      send_truth(2.5, 4.0, 0ULL, ~0ULL);
      sim.step(10ms);
      std::this_thread::sleep_for(15ms);
      if (const auto fl =
              sim.latest<geometry::PoseObservation>("/vision/state/front_left");
          fl.has_value() && !fl->valid() && fl->tag_count() == 0) {
        fl_occluded = true;
      }
    }
    EXPECT_TRUE(fl_occluded);
    const auto fr_still_valid =
        sim.latest<geometry::PoseObservation>("/vision/state/front_right");
    ASSERT_TRUE(fr_still_valid.has_value());
    EXPECT_TRUE(fr_still_valid->valid());

    // 3. Check GET /api/state and POST /api/talos IMU toggle over HTTP.
    const auto state_resp = DoHttp(port, "GET", "/api/state");
    ASSERT_EQ(state_resp.status, 200) << state_resp.body;
    const auto state_json = nlohmann::json::parse(state_resp.body);
    EXPECT_EQ(state_json["robot_transport"].get<std::string>(), "talos");
    EXPECT_TRUE(state_json["nt4"].is_null());
    ASSERT_TRUE(state_json["talos"].is_object());
    EXPECT_EQ(state_json["talos"]["node_name"].get<std::string>(), "vision");
    EXPECT_TRUE(state_json["talos"]["connected"].get<bool>());
    EXPECT_TRUE(state_json["talos"]["sim_mode"].get<bool>());
    EXPECT_TRUE(state_json["talos"]["sim_pose_active"].get<bool>());
    EXPECT_TRUE(state_json["talos"]["sim_occlusion_active"].get<bool>());
    EXPECT_FALSE(state_json["talos"]["use_imu_prior"].get<bool>());
    EXPECT_GT(state_json["talos"]["frames_published"].get<std::uint64_t>(), 0u);

    const auto toggle_resp =
        DoHttp(port, "POST", "/api/talos", R"({"use_imu_prior":true})");
    ASSERT_EQ(toggle_resp.status, 200) << toggle_resp.body;
    const auto toggle_json = nlohmann::json::parse(toggle_resp.body);
    EXPECT_TRUE(toggle_json["talos"]["use_imu_prior"].get<bool>());

    // Trigger Save in sim mode -> writes only to temp config, which must be
    // deleted on shutdown.
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
    EXPECT_TRUE(std::filesystem::exists(sim_temp_cfg));
  }

  // 4. Clean shutdown removes ephemeral sim temp config file.
  EXPECT_FALSE(std::filesystem::exists(sim_temp_cfg));
  std::filesystem::remove_all(tmp);
}

TEST(VisionServerNodeTest, RasterizedSimTracksMovingChassisOverIpc) {
  const auto tmp = std::filesystem::path(::testing::TempDir()) /
                   ("talos_vision_srv_raster_" + std::to_string(::getpid()));
  std::filesystem::remove_all(tmp);
  const auto layout_path =
      std::filesystem::absolute(Runfile("TALOS_TEST_LAYOUT")).string();
  const auto robot_toml = WriteTestRobotConfig(tmp, layout_path, true, 0);

  talos::testing::Sim sim(robot_toml.string());
  auto& node = sim.add<VisionServerNode>("vision");
  ASSERT_TRUE(node.server_started());

  // Place robot at (2.0, 4.0) facing tags 1, 2, 3 at x=6.0 -> rasterized AprilTag
  // detection + pose solve publishes accurate PoseObservation on /vision/state/front_left.
  bool got_pos1 = false;
  geometry::PoseObservation obs1{};
  for (int i = 0; i < 80 && !got_pos1; ++i) {
    const std::uint64_t t_ns = static_cast<std::uint64_t>(sim.now().nanos());
    sim.publish(sim::topics::kChassis,
                sim::ChassisPose{t_ns, 2.0, 4.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0,  0.0, 0.0, 0.0, 0.0, 0.0});
    sim.step(10ms);
    std::this_thread::sleep_for(20ms);
    if (const auto fl =
            sim.latest<geometry::PoseObservation>("/vision/state/front_left");
        fl.has_value() && fl->valid() &&
        std::abs(fl->pose().x_m() - 2.0) < 0.15) {
      got_pos1 = true;
      obs1 = *fl;
    }
  }
  ASSERT_TRUE(got_pos1);
  EXPECT_NEAR(obs1.pose().x_m(), 2.0, 0.15);
  EXPECT_NEAR(obs1.pose().y_m(), 4.0, 0.15);

  // Move chassis +1.1 m forward to (3.1, 4.0) -> rasterized pose tracks the move.
  bool got_pos2 = false;
  geometry::PoseObservation obs2{};
  for (int i = 0; i < 80 && !got_pos2; ++i) {
    const std::uint64_t t_ns = static_cast<std::uint64_t>(sim.now().nanos());
    sim.publish(sim::topics::kChassis,
                sim::ChassisPose{t_ns, 3.1, 4.0, 0.0, 0.0, 0.0, 0.0,
                                 0.0,  0.0, 0.0, 0.0, 0.0, 0.0});
    sim.step(10ms);
    std::this_thread::sleep_for(20ms);
    if (const auto fl =
            sim.latest<geometry::PoseObservation>("/vision/state/front_left");
        fl.has_value() && fl->valid() &&
        std::abs(fl->pose().x_m() - 3.1) < 0.15) {
      got_pos2 = true;
      obs2 = *fl;
    }
  }
  ASSERT_TRUE(got_pos2);
  EXPECT_NEAR(obs2.pose().x_m(), 3.1, 0.15);
  EXPECT_NEAR(obs2.pose().y_m(), 4.0, 0.15);

  std::filesystem::remove_all(tmp);
}

TEST(VisionServerNodeTest,
     ResolvesRelativeLayoutViaRunfilesAndAvoidsPort5806CollisionUnderBazelTest) {
  const auto tmp = std::filesystem::path(::testing::TempDir()) /
                   ("talos_vision_srv_rf_" + std::to_string(::getpid()));
  std::filesystem::remove_all(tmp);
  // Relative path resolved via RUNFILES_DIR / TEST_SRCDIR even when config lives
  // in an unrelated temp dir.
  const auto robot_toml = WriteTestRobotConfig(
      tmp, "testdata/test_field_layout.json", false, 5806);

  // Two concurrent nodes configured with default http_port = 5806 both succeed
  // under Bazel test (TEST_TMPDIR set) by binding distinct ephemeral ports, and
  // resolve the relative field layout via Bazel runfiles.
  talos::testing::Sim sim1(robot_toml.string());
  auto& n1 = sim1.add<VisionServerNode>("vision");
  ASSERT_TRUE(n1.server_started());
  ASSERT_GT(n1.http_port(), 0u);
  EXPECT_NE(n1.http_port(), 5806u);

  talos::testing::Sim sim2(robot_toml.string());
  auto& n2 = sim2.add<VisionServerNode>("vision");
  ASSERT_TRUE(n2.server_started());
  ASSERT_GT(n2.http_port(), 0u);
  EXPECT_NE(n2.http_port(), n1.http_port());

  const auto st_resp = DoHttp(n1.http_port(), "GET", "/api/state");
  ASSERT_EQ(st_resp.status, 200) << st_resp.body;
  const auto st = nlohmann::json::parse(st_resp.body);
  EXPECT_FALSE(st["field"]["tags"].empty()) << st["field"].dump();
  EXPECT_FALSE(st.contains("layout_load_error")) << st.dump();

  std::filesystem::remove_all(tmp);
}

}  // namespace
}  // namespace talos_vision
