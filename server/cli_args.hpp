#pragma once

#include <span>
#include <string>
#include <string_view>

#include "core/camera_source.hpp"
#include "core/persistence.hpp"
#include "server/vision_server.hpp"

namespace vision::server {

// Daemon CLI validation bounds (single source of truth for parser, usage, and
// unit tests).
// Port 0 requests OS ephemeral port binding for the HTTP/WebSocket listener.
inline constexpr int kMinCliListenPort = 0;
inline constexpr int kMinCliTcpPort = static_cast<int>(vision::kMinTcpPort);
inline constexpr int kMaxCliTcpPort = static_cast<int>(vision::kMaxTcpPort);
// 0 = unset FRC team number; upper bound matches core persistence ceiling.
inline constexpr int kMinCliFrcTeamNumber = 0;
inline constexpr int kMaxCliFrcTeamNumber =
    static_cast<int>(vision::kMaxConfigFrcTeamNumber);
// Capture mode bounds for daemon CLI overrides (QVGA minimum through 4K).
inline constexpr int kMinCliWidthPx = 160;
inline constexpr int kMaxCliWidthPx = 4096;
inline constexpr int kMinCliHeightPx = 120;
inline constexpr int kMaxCliHeightPx = 3072;
// 0.0 replay FPS preserves recorded inter-frame deltas; live capture >= 1 FPS.
inline constexpr double kMinCliReplayFps = 0.0;
inline constexpr double kMinCliCameraFps = 1.0;
inline constexpr double kMaxCliCameraFps = vision::kMaxCameraModeFps;
// Aggregate browser VIS2 stream bitrate cap bounds (strictly positive to 1 Gbps).
inline constexpr double kMinCliBandwidthCapKbps = 1.0;
inline constexpr double kMaxCliBandwidthCapKbps = 1'000'000.0;

enum class CliParseStatus {
  kOk,
  kHelp,
  kError,
};

// Formats human-readable usage/help text for vision_server.
std::string FormatServerUsage();

// Parses vision_server CLI arguments (args[0] is program name) into *out_cfg.
// Fails closed on unknown options, positional arguments, missing values,
// `--flag=value` syntax, and out-of-range parameters. On kError or kHelp,
// *out_cfg is left unmodified. When env_bundle_id is non-empty, it populates
// bundle_id unless overridden by --bundle-id.
CliParseStatus ParseServerArgs(std::span<const char* const> args,
                               ServerConfig* out_cfg,
                               std::string* error = nullptr,
                               std::string_view env_bundle_id = {});

// Convenience overload accepting main(argc, argv) and an optional nullable
// env_bundle_id (e.g. std::getenv("VISION_BUNDLE_ID")).
CliParseStatus ParseServerArgs(int argc, const char* const* argv,
                               ServerConfig* out_cfg,
                               std::string* error = nullptr,
                               const char* env_bundle_id = nullptr);

}  // namespace vision::server
