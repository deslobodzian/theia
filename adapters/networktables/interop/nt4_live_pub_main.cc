// Testonly helper binary that connects a live NetworkTablesAdapter
// (demo_mode=false, replay_mode=false) to an NT4 server and publishes
// FusedPoseUpdate frames on stdin commands for real pyntcore interop tests.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <iostream>
#include <string>
#include <thread>

#include "adapters/networktables/nt4_adapter.hpp"
#include "core/time.hpp"

namespace {

constexpr int kInteropReconnectIntervalMs = 50;
constexpr int kRttSyncTimeoutS = 10;
constexpr int kRttSyncPollSleepMs = 10;
constexpr int64_t kMinTimestampStepNs = 2LL * vision::kNsPerMs;
constexpr double kBasePoseXM = 2.5;
constexpr double kPoseStepXM = 0.01;
constexpr double kBasePoseYM = 3.0;
constexpr double kTestStdXM = 0.03;
constexpr double kTestStdYM = 0.04;
constexpr double kTestStdYawRad = 0.02;
constexpr double kTestAmbiguity = 0.04;

}  // namespace

int main(int argc, char** argv) {
  vision::nt4::NetworkTablesConfig cfg;
  cfg.client_name = "vision-live-interop";
  cfg.server_host = "127.0.0.1";
  cfg.server_port = vision::nt4::kDefaultNt4Port;
  cfg.reconnect_interval_ms = kInteropReconnectIntervalMs;
  cfg.demo_mode = false;
  cfg.replay_mode = false;
  cfg.layout_valid = true;
  cfg.layout_name = "demo-arena";
  cfg.layout_version = "2026";

  for (int i = 1; i + 1 < argc; i += 2) {
    const std::string flag = argv[i];
    const std::string val = argv[i + 1];
    if (flag == "--nt-host") {
      cfg.server_host = val;
    } else if (flag == "--nt-port") {
      cfg.server_port = static_cast<uint16_t>(std::stoi(val));
    } else if (flag == "--layout-sha256") {
      cfg.layout_sha256 = val;
    }
  }

  vision::nt4::NetworkTablesAdapter adapter(cfg);
  adapter.Start();

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(kRttSyncTimeoutS);
  while (!adapter.clock_synced() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(
        std::chrono::milliseconds(kRttSyncPollSleepMs));
  }
  if (!adapter.clock_synced()) {
    std::fprintf(stderr, "nt4_live_pub timed out waiting for RTT sync\n");
    adapter.Stop();
    return 1;
  }

  std::printf("ready\n");
  std::fflush(stdout);

  int64_t prev_ts_ns = 0;
  int seq = 0;
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line == "quit") break;
    if (line == "pub") {
      const int64_t ts_ns = std::max<int64_t>(vision::steady_now_ns(),
                                              prev_ts_ns + kMinTimestampStepNs);
      prev_ts_ns = ts_ns;
      ++seq;

      vision::nt4::FusedPoseUpdate up;
      up.valid = true;
      up.timestamp_ns = ts_ns;
      const double pose_x_m = kBasePoseXM + kPoseStepXM * seq;
      up.pose_3d =
          vision::Pose3d{pose_x_m, kBasePoseYM, 0.0, 1.0, 0.0, 0.0, 0.0};
      up.pose_2d = vision::Pose2d{pose_x_m, kBasePoseYM, 0.0};
      up.x_std_m = kTestStdXM;
      up.y_std_m = kTestStdYM;
      up.yaw_std_rad = kTestStdYawRad;
      up.ambiguity = kTestAmbiguity;
      up.tag_count = 2;
      up.tag_ids = {1, 2};
      up.contributing_cameras = {"front-left"};
      up.advance_heartbeat = true;
      adapter.PublishFusedPose(up);

      const int64_t cap_us =
          (ts_ns / vision::kNsPerUs) + adapter.server_time_offset_us();
      std::printf("published %lld\n", static_cast<long long>(cap_us));
      std::fflush(stdout);
    }
  }

  adapter.Stop();
  return 0;
}
