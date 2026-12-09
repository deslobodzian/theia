#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>

#include "core/camera_source.hpp"
#include "core/persistence.hpp"
#include "server/vision_server.hpp"

namespace {
constexpr int kDecimalRadix = 10;

// CLI validation bounds (preserving existing daemon CLI contract).
constexpr int kMinListenPort = 0;  // 0 requests OS ephemeral port binding
constexpr int kMinTcpPort = static_cast<int>(vision::kMinTcpPort);
constexpr int kMaxTcpPort = static_cast<int>(vision::kMaxTcpPort);
constexpr int kMinFrcTeamNumber = 0;  // 0 = unset
constexpr int kMaxFrcTeamNumber =
    static_cast<int>(vision::kMaxConfigFrcTeamNumber);
constexpr int kMinDemoCameras = vision::server::kMinDemoCameraCount;
constexpr int kMaxDemoCameras = vision::server::kMaxDemoCameraCount;
constexpr int kMinCliWidthPx = 160;
constexpr int kMaxCliWidthPx = 4096;
constexpr int kMinCliHeightPx = 120;
constexpr int kMaxCliHeightPx = 3072;
constexpr double kMinReplayFps = 0.0;
constexpr double kMinCliFps = 1.0;
constexpr double kMaxCliFps = vision::kMaxCameraModeFps;
constexpr int kMainLoopPollMs = 100;

std::atomic<bool> g_stop{false};
void HandleSignal(int) { g_stop.store(true, std::memory_order_release); }

void PrintUsage() {
  std::printf(
      "Usage: vision_server [options]\n"
      "  --port <N>          HTTP/WebSocket port (default %u)\n"
      "  --demo              Run synthetic multi-camera 3D AprilTag rig (default)\n"
      "  --demo-cameras <N>  Number of synthetic demo cameras %d..%d (default %d)\n"
      "  --live              Enumerate and open all native OS cameras\n"
      "  --camera <device>   Open single native OS camera (AVFoundation ID or /dev/videoX)\n"
      "  --replay <dir>      Replay recorded FrameRecorder / BMP directory\n"
      "  --replay-fps <N>    Override replay FPS (default: recorded timestamps)\n"
      "  --replay-loop       Loop match-recording playback continuously\n"
      "  --replay-publish-nt Allow NT4 publishing during --replay (off by default)\n"
      "  --config <file>     Persistent JSON config path\n"
      "  --no-load-config    Do not load persisted config on startup\n"
      "  --layout <file>     WPILib AprilTag field JSON or preset\n"
      "  --web-dir <dir>     Built frontend directory (default web/dist)\n"
      "  --record-dir <dir>  Snapshot/recording output directory\n"
      "  --nt-host <ip>      NetworkTables 4 server IP (default 127.0.0.1)\n"
      "  --nt-team <N>       FRC team number (resolves 10.TE.AM.2)\n"
      "  --nt-port <N>       NetworkTables 4 port (default %u)\n"
      "  --no-nt             Disable NetworkTables 4 adapter\n"
      "  --width <N>         Requested camera width in pixels (default %u)\n"
      "  --height <N>        Requested camera height in pixels (default %u)\n"
      "  --fps <N>           Requested camera FPS\n"
      "  --bundle-id <id>    Bundle identifier (default $VISION_BUNDLE_ID)\n"
      "  --binary-sha256 <h> Override binary SHA-256 hex (default: running executable)\n"
      "  --unlock-token-file <path> Token file guarding remote Match Lock unlock\n",
      static_cast<unsigned>(vision::kDefaultHttpPort), kMinDemoCameras,
      kMaxDemoCameras, vision::server::kDefaultDemoCameraCount,
      static_cast<unsigned>(vision::kDefaultNt4Port),
      static_cast<unsigned>(vision::kDefaultCameraWidthPx),
      static_cast<unsigned>(vision::kDefaultCameraHeightPx));
}

bool ParseIntStrict(const std::string& val, int min_v, int max_v, int& out,
                    const char* flag) {
  if (val.empty()) {
    std::fprintf(stderr, "Missing value for %s\n", flag);
    return false;
  }
  try {
    size_t idx = 0;
    const int v = std::stoi(val, &idx, kDecimalRadix);
    if (idx != val.size() || v < min_v || v > max_v) {
      std::fprintf(stderr, "Invalid value '%s' for %s (expected [%d, %d])\n",
                   val.c_str(), flag, min_v, max_v);
      return false;
    }
    out = v;
    return true;
  } catch (const std::exception&) {
    std::fprintf(stderr, "Invalid integer '%s' for %s\n", val.c_str(), flag);
    return false;
  }
}

bool ParseDoubleStrict(const std::string& val, double min_v, double max_v,
                       double& out, const char* flag) {
  if (val.empty()) {
    std::fprintf(stderr, "Missing value for %s\n", flag);
    return false;
  }
  try {
    size_t idx = 0;
    const double v = std::stod(val, &idx);
    if (idx != val.size() || !std::isfinite(v) || v < min_v || v > max_v) {
      std::fprintf(stderr, "Invalid value '%s' for %s (expected [%g, %g])\n",
                   val.c_str(), flag, min_v, max_v);
      return false;
    }
    out = v;
    return true;
  } catch (const std::exception&) {
    std::fprintf(stderr, "Invalid number '%s' for %s\n", val.c_str(), flag);
    return false;
  }
}
}  // namespace

int main(int argc, char** argv) {
  for (int i = 1; i < argc; ++i) {
    const std::string_view arg = argv[i];
    if (arg == "--help" || arg == "-h") {
      PrintUsage();
      return 0;
    }
  }

  std::signal(SIGINT, HandleSignal);
  std::signal(SIGTERM, HandleSignal);
#ifdef SIGPIPE
  std::signal(SIGPIPE, SIG_IGN);
#endif

  vision::server::ServerConfig cfg;
  if (const char* bid = std::getenv("VISION_BUNDLE_ID"); bid && *bid) {
    cfg.bundle_id = bid;
  }

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&](const char* flag, std::string& out) -> bool {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing argument for %s\n", flag);
        return false;
      }
      out = argv[++i];
      return true;
    };
    if (arg == "--port") {
      std::string v;
      int p = 0;
      if (!next("--port", v) ||
          !ParseIntStrict(v, kMinListenPort, kMaxTcpPort, p, "--port")) {
        PrintUsage();
        return 1;
      }
      cfg.port = static_cast<uint16_t>(p);
    } else if (arg == "--camera") {
      if (!next("--camera", cfg.camera_device)) {
        PrintUsage();
        return 1;
      }
      cfg.demo_mode = (cfg.camera_device == "synthetic");
    } else if (arg == "--live") {
      cfg.demo_mode = false;
    } else if (arg == "--demo") {
      cfg.demo_mode = true;
    } else if (arg == "--replay") {
      std::string v;
      if (!next("--replay", v)) {
        PrintUsage();
        return 1;
      }
      cfg.replay_dir = v;
      cfg.demo_mode = false;
    } else if (arg == "--replay-fps") {
      std::string v;
      if (!next("--replay-fps", v) ||
          !ParseDoubleStrict(v, kMinReplayFps, kMaxCliFps, cfg.replay_fps,
                             "--replay-fps")) {
        PrintUsage();
        return 1;
      }
    } else if (arg == "--replay-loop") {
      cfg.replay_loop = true;
    } else if (arg == "--replay-publish-nt") {
      cfg.replay_publish_nt = true;
    } else if (arg == "--demo-cameras") {
      std::string v;
      if (!next("--demo-cameras", v) ||
          !ParseIntStrict(v, kMinDemoCameras, kMaxDemoCameras,
                          cfg.demo_camera_count, "--demo-cameras")) {
        PrintUsage();
        return 1;
      }
    } else if (arg == "--config") {
      std::string v;
      if (!next("--config", v)) {
        PrintUsage();
        return 1;
      }
      cfg.config_path = v;
    } else if (arg == "--no-load-config") {
      cfg.load_persisted_config = false;
    } else if (arg == "--layout") {
      if (!next("--layout", cfg.field_layout_path)) {
        PrintUsage();
        return 1;
      }
    } else if (arg == "--web-dir") {
      std::string v;
      if (!next("--web-dir", v)) {
        PrintUsage();
        return 1;
      }
      cfg.web_dir = v;
    } else if (arg == "--record-dir") {
      std::string v;
      if (!next("--record-dir", v)) {
        PrintUsage();
        return 1;
      }
      cfg.record_dir = v;
    } else if (arg == "--nt-host") {
      if (!next("--nt-host", cfg.nt4_config.server_host)) {
        PrintUsage();
        return 1;
      }
      cfg.nt4_host_override = true;
    } else if (arg == "--nt-port") {
      std::string v;
      int p = 0;
      if (!next("--nt-port", v) ||
          !ParseIntStrict(v, kMinTcpPort, kMaxTcpPort, p, "--nt-port")) {
        PrintUsage();
        return 1;
      }
      cfg.nt4_config.server_port = static_cast<uint16_t>(p);
      cfg.nt4_port_override = true;
    } else if (arg == "--nt-team") {
      std::string v;
      if (!next("--nt-team", v) ||
          !ParseIntStrict(v, kMinFrcTeamNumber, kMaxFrcTeamNumber,
                          cfg.nt4_config.team_number, "--nt-team")) {
        PrintUsage();
        return 1;
      }
      cfg.nt4_config.server_host.clear();
      cfg.nt4_team_override = true;
    } else if (arg == "--no-nt") {
      cfg.nt4_config.enabled = false;
      cfg.nt4_enabled_override = true;
    } else if (arg == "--width") {
      std::string v;
      int w = 0;
      if (!next("--width", v) ||
          !ParseIntStrict(v, kMinCliWidthPx, kMaxCliWidthPx, w, "--width")) {
        PrintUsage();
        return 1;
      }
      cfg.width = static_cast<uint32_t>(w);
    } else if (arg == "--height") {
      std::string v;
      int h = 0;
      if (!next("--height", v) ||
          !ParseIntStrict(v, kMinCliHeightPx, kMaxCliHeightPx, h,
                          "--height")) {
        PrintUsage();
        return 1;
      }
      cfg.height = static_cast<uint32_t>(h);
    } else if (arg == "--fps") {
      std::string v;
      if (!next("--fps", v) ||
          !ParseDoubleStrict(v, kMinCliFps, kMaxCliFps, cfg.fps, "--fps")) {
        PrintUsage();
        return 1;
      }
    } else if (arg == "--bundle-id") {
      if (!next("--bundle-id", cfg.bundle_id)) {
        PrintUsage();
        return 1;
      }
    } else if (arg == "--binary-sha256") {
      if (!next("--binary-sha256", cfg.binary_sha256)) {
        PrintUsage();
        return 1;
      }
    } else if (arg == "--unlock-token-file") {
      std::string v;
      if (!next("--unlock-token-file", v)) {
        PrintUsage();
        return 1;
      }
      cfg.unlock_token_file = v;
    } else if (arg == "--help" || arg == "-h") {
      PrintUsage();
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
  if (!cfg.replay_dir.empty()) {
    cfg.replay_dir = vision::server::ResolveInputPath(cfg.replay_dir);
  }
  if (!cfg.config_path.empty()) {
    cfg.config_path = vision::server::ResolveOutputPath(cfg.config_path);
  }
  if (!cfg.record_dir.empty()) {
    cfg.record_dir = vision::server::ResolveOutputPath(cfg.record_dir);
  }
  if (!cfg.unlock_token_file.empty()) {
    cfg.unlock_token_file = vision::server::ResolveInputPath(cfg.unlock_token_file);
  }
  if (cfg.binary_sha256.empty()) {
    cfg.binary_sha256 = vision::server::ComputeRunningExecutableSha256();
  }

  vision::server::VisionServer srv(cfg);
  if (!srv.Start()) {
    std::fprintf(stderr, "Failed to start vision server on port %u\n", cfg.port);
    return 1;
  }
  const char* mode_str = !cfg.replay_dir.empty()
                             ? "replay"
                             : (cfg.demo_mode ? "synthetic-demo" : "live-camera");
  std::printf(
      "Vision server listening at http://localhost:%u (mode=%s, gpu=%s, web_dir=%s, config=%s)\n",
      srv.bound_port(), mode_str,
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
    std::this_thread::sleep_for(std::chrono::milliseconds(kMainLoopPollMs));
  }
  srv.Stop();
  return 0;
}
