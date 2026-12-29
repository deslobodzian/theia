#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>

#include "rules_cc/cc/runfiles/runfiles.h"
#include "talOS/events/log/log_reader.h"
#include "talos_vision/camera_node.hpp"
#include "vision/vision_generated.h"

namespace talos_vision {
namespace {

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
      std::filesystem::path(::testing::TempDir()) /
      ("talos_vision_cli_" + tag + "_" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

std::pair<int, std::string> RunNode(const std::string& args,
                                    const std::string& cfg,
                                    const std::string& cwd = {}) {
  const std::string bin =
      std::filesystem::absolute(Runfile("TALOS_TEST_NODE")).string();
  std::string cmd;
  if (!cwd.empty()) {
    cmd += "cd '" + cwd + "' && ";
  }
  cmd += "'" + bin + "' " + args + " --config '" + cfg + "' 2>&1";
  FILE* pipe = popen(cmd.c_str(), "r");
  if (!pipe) throw std::runtime_error("popen failed");
  std::string out;
  char buf[4096];
  while (const auto n = std::fread(buf, 1, sizeof buf, pipe)) {
    out.append(buf, n);
  }
  const int status = pclose(pipe);
  return {WIFEXITED(status) ? WEXITSTATUS(status) : -1, out};
}

TEST(TalosCameraCliTest,
     DescribeSucceedsIgnoresLiveSimKeysAndRefusesUnsupportedRecording) {
  const auto base_cfg =
      std::filesystem::absolute(Runfile("TALOS_TEST_CONFIG")).string();
  const auto [code, desc] = RunNode("--describe", base_cfg);
  ASSERT_EQ(code, 0) << desc;

  const auto tmp = MakeTempDir("describe");
  // Live --describe accepts finite sim_mount_error_* keys in shared configs
  // while rejecting non-finite (nan/inf) parameter values fail-closed.
  const auto live_cfg = (tmp / "live.toml").string();
  {
    std::ofstream f(live_cfg);
    f << "include = " << std::quoted(base_cfg)
      << "\n[subsystems.front_left_camera.camera]\n"
      << "sim_mount_error_x_m = 0.05\n"
      << "sim_mount_error_yaw_rad = 0.1\n";
  }
  const auto [live_code, live_out] = RunNode("--describe", live_cfg);
  EXPECT_EQ(live_code, 0) << live_out;

  const auto nan_cfg = (tmp / "live_nan.toml").string();
  {
    std::ofstream f(nan_cfg);
    f << "include = " << std::quoted(base_cfg)
      << "\n[subsystems.front_left_camera.camera]\n"
      << "sim_mount_error_x_m = nan\n"
      << "sim_mount_error_yaw_rad = inf\n";
  }
  const auto [nan_code, nan_out] = RunNode("--describe", nan_cfg);
  EXPECT_NE(nan_code, 0) << nan_out;
  EXPECT_NE(nan_out.find("must be a finite number"), std::string::npos)
      << nan_out;

  // recording.enabled = true fails closed even on --describe.
  const auto rec_cfg = (tmp / "recording_enabled.toml").string();
  {
    std::ofstream f(rec_cfg);
    f << "include = " << std::quoted(base_cfg)
      << "\n[subsystems.front_left_camera.recording]\n"
      << "enabled = true\n";
  }
  const auto [rec_code, rec_out] = RunNode("--describe", rec_cfg);
  EXPECT_NE(rec_code, 0) << rec_out;
  EXPECT_NE(rec_out.find("recording.enabled"), std::string::npos) << rec_out;

  // Relative --config paths (robot.toml and ./robot.toml) resolve ancestor
  // repo-root-relative field_layout_path cleanly via fs::absolute().
  const auto cfg_dir = tmp / "main_processor/configuration";
  const auto data_dir = tmp / "main_processor/vision/data";
  std::filesystem::create_directories(cfg_dir);
  std::filesystem::create_directories(data_dir);
  {
    std::ofstream f(data_dir / "rel_layout.json");
    f << "{\n"
      << "  \"origin\": \"blue_wall\",\n"
      << "  \"field-dimensions\": {\"length\": 16.541, \"width\": 8.069},\n"
      << "  \"field-tags\": [\n"
      << "    {\"ID\": 1, \"pose\": {\"translation\": {\"x\": 6.0, \"y\": 4.0, "
         "\"z\": 0.9}, \"rotation\": {\"quaternion\": {\"W\": 0.0, \"X\": 0.0, "
         "\"Y\": 0.0, \"Z\": 1.0}}}}\n"
      << "  ]\n"
      << "}\n";
    std::ofstream r(cfg_dir / "robot.toml");
    r << "[robot]\nname = \"rel_test\"\nperiod_us = 10000\n"
         "command_timeout_us = 100000\nstatus_hz = 200.0\n"
         "commissioned = false\n\n[[subsystems]]\n"
         "name = \"front_left_camera\"\npath = \"cam.toml\"\n";
    std::ofstream c(cfg_dir / "cam.toml");
    c << "[subsystem]\nname = \"front_left_camera\"\nnode = \"//:node\"\n"
         "period_us = 10000\ncritical = false\n"
         "field_layout_path = \"main_processor/vision/data/rel_layout.json\"\n"
         "[camera]\nid = 0\nwidth = 1280\nheight = 720\nfx = 820.0\n"
         "fy = 820.0\ncx = 640.0\ncy = 360.0\nx_m = 0.25\ny_m = 0.0\n"
         "z_m = 0.50\nroll_rad = 0.0\npitch_rad = 0.0\nyaw_rad = 0.0\n";
  }
  for (const char* rel_cfg : {"robot.toml", "./robot.toml"}) {
    SCOPED_TRACE(rel_cfg);
    const auto [rel_code, rel_out] =
        RunNode("--describe", rel_cfg, cfg_dir.string());
    EXPECT_EQ(rel_code, 0) << rel_out;
  }

  std::filesystem::remove_all(tmp);
}

TEST(TalosCameraCliTest, SimulationLogsAndReplaysCleanly) {
  const auto base_cfg =
      std::filesystem::absolute(Runfile("TALOS_TEST_CONFIG")).string();
  const auto tmp = MakeTempDir("replay");
  const auto log = (tmp / "camera.tlog").string();

  const auto [sim_code, sim_out] =
      RunNode("--sim --duration-s 1 --log '" + log + "'", base_cfg);
  ASSERT_EQ(sim_code, 0) << sim_out;

  const auto [rep_code, rep_out] =
      RunNode("--sim --replay '" + log + "'", base_cfg);
  EXPECT_EQ(rep_code, 0) << rep_out;
  EXPECT_NE(rep_out.find("diverged=0 clean_exit=1"), std::string::npos)
      << rep_out;

  std::filesystem::remove_all(tmp);
}

TEST(TalosCameraCliTest, NonSimEmptyDevicePublishesAlertErrorAndUnhealthy) {
  const auto base_cfg =
      std::filesystem::absolute(Runfile("TALOS_TEST_CONFIG")).string();
  const auto tmp = MakeTempDir("empty_device");
  const auto log = (tmp / "camera_nonsim.tlog").string();

  const auto [code, out] =
      RunNode("--duration-s 1 --log '" + log + "'", base_cfg);
  ASSERT_EQ(code, 0) << out;
  EXPECT_NE(out.find("camera.device must be set"), std::string::npos) << out;

  talos::event::log::LogReader reader(log);
  std::optional<std::uint16_t> status_id;
  for (const auto& entry : reader.manifest()) {
    if (entry.name == "/front_left_camera/status" &&
        entry.kind == talos::event::SourceKind::SENDER) {
      status_id = entry.id;
      break;
    }
  }
  ASSERT_TRUE(status_id.has_value());

  std::size_t status_count = 0;
  talos::event::log::LogReader::Record rec;
  while (reader.next(rec)) {
    if (rec.header.source_id == *status_id &&
        talos::event::log::IsAcceptedSend(rec.header) &&
        rec.payload.size() >= sizeof(vision::VisionStatus)) {
      vision::VisionStatus st{};
      std::memcpy(&st, rec.payload.data(), sizeof(st));
      EXPECT_FALSE(st.healthy());
      EXPECT_TRUE(st.alert_error_empty_device());
      EXPECT_FALSE(st.alert_error_worker_stalled());
      ++status_count;
    }
  }
  EXPECT_GE(status_count, 1u);

  std::filesystem::remove_all(tmp);
}

}  // namespace
}  // namespace talos_vision
