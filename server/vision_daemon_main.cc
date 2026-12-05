#include <atomic>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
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
      cfg.demo_mode = (cfg.camera_device == "synthetic");
    } else if (arg == "--live") {
      cfg.demo_mode = false;
    } else if (arg == "--demo") {
      cfg.demo_mode = true;
    } else if (arg == "--demo-cameras") {
      cfg.demo_camera_count = std::stoi(next());
    } else if (arg == "--config") {
      cfg.config_path = next();
    } else if (arg == "--no-load-config") {
      cfg.load_persisted_config = false;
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
          "  --demo              Run synthetic multi-camera 3D AprilTag rig (default)\n"
          "  --demo-cameras <N>  Number of synthetic demo cameras 1..4 (default 3)\n"
          "  --live              Enumerate and open all native OS cameras\n"
          "  --camera <device>   Open single native OS camera (AVFoundation ID or /dev/videoX)\n"
          "  --config <file>     Persistent JSON config path\n"
          "  --no-load-config    Do not load persisted config on startup\n"
          "  --layout <file>     WPILib AprilTag field JSON or preset\n"
          "  --web-dir <dir>     Built frontend directory (default web/dist)\n"
          "  --record-dir <dir>  Snapshot/recording output directory\n"
          "  --nt-host <ip>      NetworkTables 4 server IP (default 127.0.0.1)\n"
          "  --nt-team <N>       FRC team number (resolves 10.TE.AM.2)\n"
          "  --nt-port <N>       NetworkTables 4 port (default 5810)\n"
          "  --no-nt             Disable NetworkTables 4 adapter\n");
      return 0;
    }
  }

  // Resolve relative paths cleanly under both direct execution and `bazel run`
  // (where CWD is Bazel runfiles and BUILD_WORKING_DIRECTORY /
  // BUILD_WORKSPACE_DIRECTORY hold the user's invocation and repo paths).
  cfg.web_dir = vision::server::ResolveInputPath(cfg.web_dir, "index.html");
  if (!cfg.field_layout_path.empty() &&
      cfg.field_layout_path != "demo-arena" &&
      cfg.field_layout_path != "demo" &&
      cfg.field_layout_path != "2026-rebuilt-welded" &&
      cfg.field_layout_path != "2026-rebuilt-welded.json") {
    cfg.field_layout_path =
        vision::server::ResolveInputPath(cfg.field_layout_path).string();
  }
  if (!cfg.config_path.empty()) {
    cfg.config_path = vision::server::ResolveOutputPath(cfg.config_path);
  }
  if (!cfg.record_dir.empty()) {
    cfg.record_dir = vision::server::ResolveOutputPath(cfg.record_dir);
  }

  vision::server::VisionServer srv(cfg);
  if (!srv.Start()) {
    std::fprintf(stderr, "Failed to start vision server on port %u\n", cfg.port);
    return 1;
  }
  std::printf(
      "Vision server listening at http://localhost:%u (mode=%s, gpu=%s, web_dir=%s, config=%s)\n",
      srv.bound_port(), cfg.demo_mode ? "synthetic-demo" : "live-camera",
      vision::VisionPipeline::IsGpuBackendAvailable() ? "metal" : "cpu",
      srv.web_dir().string().c_str(), srv.config_path().string().c_str());
  std::fflush(stdout);

  std::error_code ec;
  if (!std::filesystem::is_regular_file(srv.web_dir() / "index.html", ec)) {
    std::fprintf(
        stderr,
        "WARNING: Web UI entry file not found at %s (build the frontend with "
        "`cd web && pnpm build` or pass `--web-dir <dir>`)\n",
        (srv.web_dir() / "index.html").string().c_str());
    std::fflush(stderr);
  }

  while (!g_stop.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }
  srv.Stop();
  return 0;
}
