#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>

#include "server/vision_server.hpp"

namespace {
std::atomic<bool> g_stop{false};
void HandleSignal(int) { g_stop.store(true, std::memory_order_release); }
}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, HandleSignal);
  std::signal(SIGTERM, HandleSignal);
#ifdef SIGPIPE
  std::signal(SIGPIPE, SIG_IGN);
#endif

  vision::server::ServerConfig cfg;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&]() -> std::string {
      return (i + 1 < argc) ? std::string(argv[++i]) : std::string();
    };
    if (arg == "--port") {
      cfg.port = static_cast<uint16_t>(std::stoi(next()));
    } else if (arg == "--camera") {
      cfg.camera_device = next();
      cfg.demo_mode = (cfg.camera_device == "synthetic" || cfg.camera_device.empty());
    } else if (arg == "--demo") {
      cfg.demo_mode = true;
    } else if (arg == "--layout") {
      cfg.field_layout_path = next();
    } else if (arg == "--web-dir") {
      cfg.web_dir = next();
    } else if (arg == "--record-dir") {
      cfg.record_dir = next();
    } else if (arg == "--nt-host") {
      cfg.nt4_config.server_host = next();
    } else if (arg == "--nt-port") {
      cfg.nt4_config.server_port = static_cast<uint16_t>(std::stoi(next()));
    } else if (arg == "--nt-team") {
      cfg.nt4_config.team_number = std::stoi(next());
      cfg.nt4_config.server_host.clear();
    } else if (arg == "--no-nt") {
      cfg.nt4_config.enabled = false;
    } else if (arg == "--fps") {
      cfg.fps = std::stod(next());
    } else if (arg == "--help" || arg == "-h") {
      std::printf(
          "Usage: vision_server [options]\n"
          "  --port <N>          HTTP/WebSocket port (default 5805)\n"
          "  --demo              Run synthetic 3D AprilTag camera (default)\n"
          "  --camera <device>   Open native OS camera (AVFoundation ID or /dev/videoX)\n"
          "  --layout <file>     WPILib AprilTag field JSON\n"
          "  --web-dir <dir>     Built frontend directory (default web/dist)\n"
          "  --record-dir <dir>  Snapshot/recording output directory\n"
          "  --nt-host <ip>      NetworkTables 4 server IP (default 127.0.0.1)\n"
          "  --nt-team <N>       FRC team number (resolves 10.TE.AM.2)\n"
          "  --nt-port <N>       NetworkTables 4 port (default 5810)\n"
          "  --no-nt             Disable NetworkTables 4 adapter\n");
      return 0;
    }
  }

  vision::server::VisionServer srv(cfg);
  if (!srv.Start()) {
    std::fprintf(stderr, "Failed to start vision server on port %u\n", cfg.port);
    return 1;
  }
  std::printf("Vision server listening at http://localhost:%u (mode=%s, gpu=%s)\n",
              srv.bound_port(), cfg.demo_mode ? "synthetic-demo" : "live-camera",
              vision::VisionPipeline::IsGpuBackendAvailable() ? "metal" : "cpu");
  std::fflush(stdout);

  while (!g_stop.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  srv.Stop();
  return 0;
}
