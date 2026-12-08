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

int main(int argc, char** argv) {
  vision::nt4::NetworkTablesConfig cfg;
  cfg.client_name = "vision-live-interop";
  cfg.server_host = "127.0.0.1";
  cfg.server_port = 5810;
  cfg.reconnect_interval_ms = 50;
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
      std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (!adapter.clock_synced() &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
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
                                              prev_ts_ns + 2'000'000LL);
      prev_ts_ns = ts_ns;
      ++seq;

      vision::nt4::FusedPoseUpdate up;
      up.valid = true;
      up.timestamp_ns = ts_ns;
      up.pose_3d = vision::Pose3d{
          2.5 + 0.01 * seq, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0};
      up.pose_2d = vision::Pose2d{2.5 + 0.01 * seq, 3.0, 0.0};
      up.x_std_m = 0.03;
      up.y_std_m = 0.04;
      up.yaw_std_rad = 0.02;
      up.ambiguity = 0.04;
      up.tag_count = 2;
      up.tag_ids = {1, 2};
      up.contributing_cameras = {"front-left"};
      up.advance_heartbeat = true;
      adapter.PublishFusedPose(up);

      const int64_t cap_us =
          (ts_ns / 1000LL) + adapter.server_time_offset_us();
      std::printf("published %lld\n", static_cast<long long>(cap_us));
      std::fflush(stdout);
    }
  }

  adapter.Stop();
  return 0;
}
