#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <string>
#include <thread>
#include <utility>

#include "core/detector.hpp"
#include "server/cli_args.hpp"
#include "server/vision_server.hpp"

namespace {
// Main signal-wait loop polling interval for graceful SIGINT/SIGTERM shutdown.
constexpr int kMainLoopPollMs = 100;

std::atomic<bool> g_stop{false};
void HandleSignal(int) { g_stop.store(true, std::memory_order_release); }
}  // namespace

int main(int argc, char** argv) {
  vision::server::ServerConfig cfg;
  std::string parse_error;
  const auto status = vision::server::ParseServerArgs(
      argc, argv, &cfg, &parse_error, std::getenv("VISION_BUNDLE_ID"));
  if (status == vision::server::CliParseStatus::kHelp) {
    const std::string usage = vision::server::FormatServerUsage();
    std::fwrite(usage.data(), 1, usage.size(), stdout);
    return 0;
  }
  if (status == vision::server::CliParseStatus::kError) {
    std::fprintf(stderr, "Error: %s\n\n%s", parse_error.c_str(),
                 vision::server::FormatServerUsage().c_str());
    return 1;
  }

  std::signal(SIGINT, HandleSignal);
  std::signal(SIGTERM, HandleSignal);
#ifdef SIGPIPE
  std::signal(SIGPIPE, SIG_IGN);
#endif

  const std::string bind_host =
      (cfg.bind_address.empty() || cfg.bind_address == "0.0.0.0")
          ? "localhost"
          : cfg.bind_address;
  const uint16_t requested_port = cfg.port;
  const char* const mode_str =
      !cfg.replay_dir.empty()
          ? "replay"
          : (cfg.demo_mode ? "synthetic-demo" : "live-camera");

  // Ensure GPU_APRILTAGS_CACHE_DIR points to a persistent directory before any
  // Metal detector or backend probe runs so PSO binary archives survive reboot.
  vision::server::EnsurePersistentMetalCacheEnv(cfg.config_path);

  // VisionServer resolves relative input/output paths (web_dir, replay_dir,
  // config_path, record_dir, unlock_token_file, field layout) and computes the
  // running executable SHA-256 on construction / Start().
  vision::server::VisionServer srv(std::move(cfg));
  if (!srv.Start()) {
    std::fprintf(stderr, "Failed to start vision server on %s:%u\n",
                 bind_host.c_str(), requested_port);
    return 1;
  }
  std::printf(
      "Vision server listening at http://%s:%u (mode=%s, gpu=%s, web_dir=%s, config=%s)\n",
      bind_host.c_str(), srv.bound_port(), mode_str,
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
