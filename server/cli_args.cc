#include "server/cli_args.hpp"

#include <cctype>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>

#include "core/socket_compat.hpp"

namespace vision::server {
namespace {

constexpr int kDecimalRadix = 10;
constexpr double kKbpsPerMbps = 1000.0;

void SetError(std::string* error, std::string message) {
  if (error != nullptr) {
    *error = std::move(message);
  }
}

bool IsAllowedDecimalFloatChar(char ch) noexcept {
  return (ch >= '0' && ch <= '9') || ch == '.' || ch == '-' || ch == '+' ||
         ch == 'e' || ch == 'E';
}

bool IsValidIpv4Address(std::string_view value) noexcept {
  if (value.empty()) return false;
  in_addr addr{};
  const std::string copy(value);
  return ::inet_pton(AF_INET, copy.c_str(), &addr) == 1;
}

bool IsValidNonEmptyNtTopic(std::string_view value) noexcept {
  if (value.empty()) return false;
  if (std::isspace(static_cast<unsigned char>(value.front())) != 0 ||
      std::isspace(static_cast<unsigned char>(value.back())) != 0) {
    return false;
  }
  for (const char ch : value) {
    if (std::iscntrl(static_cast<unsigned char>(ch)) != 0) {
      return false;
    }
  }
  return true;
}

bool ParseIntStrict(std::string_view val, int min_v, int max_v, int* out,
                    std::string_view flag, std::string* error) {
  if (val.empty()) {
    SetError(error, "Missing value for " + std::string(flag));
    return false;
  }
  int parsed = 0;
  const char* const begin = val.data();
  const char* const end = val.data() + val.size();
  const auto [ptr, ec] = std::from_chars(begin, end, parsed, kDecimalRadix);
  if (ptr != end || ec == std::errc::invalid_argument) {
    SetError(error, "Invalid integer '" + std::string(val) + "' for " +
                        std::string(flag));
    return false;
  }
  if (ec == std::errc::result_out_of_range || parsed < min_v ||
      parsed > max_v) {
    SetError(error, "Invalid value '" + std::string(val) + "' for " +
                        std::string(flag) + " (expected [" +
                        std::to_string(min_v) + ", " + std::to_string(max_v) +
                        "])");
    return false;
  }
  *out = parsed;
  return true;
}

bool ParseDoubleStrict(std::string_view val, double min_v, double max_v,
                       double* out, std::string_view flag, std::string* error) {
  if (val.empty()) {
    SetError(error, "Missing value for " + std::string(flag));
    return false;
  }
  if (val.front() == '+') {
    SetError(error, "Invalid number '" + std::string(val) + "' for " +
                        std::string(flag));
    return false;
  }
  for (const char ch : val) {
    if (!IsAllowedDecimalFloatChar(ch)) {
      SetError(error, "Invalid number '" + std::string(val) + "' for " +
                          std::string(flag));
      return false;
    }
  }
  const std::string copy(val);
  char* end = nullptr;
  errno = 0;
  double parsed = std::strtod(copy.c_str(), &end);
  if (end != copy.c_str() + copy.size()) {
    SetError(error, "Invalid number '" + std::string(val) + "' for " +
                        std::string(flag));
    return false;
  }
  if (errno == ERANGE || !std::isfinite(parsed) || parsed < min_v ||
      parsed > max_v) {
    std::ostringstream oss;
    oss << "Invalid value '" << val << "' for " << flag << " (expected ["
        << min_v << ", " << max_v << "])";
    SetError(error, oss.str());
    return false;
  }
  if (parsed == 0.0) {
    parsed = 0.0;  // Normalize -0.0 to +0.0.
  }
  *out = parsed;
  return true;
}

}  // namespace

std::string FormatServerUsage() {
  std::ostringstream radio_mbps;
  radio_mbps << std::fixed << std::setprecision(1)
             << (vision::kFrcVh109RadioLimitKbps / kKbpsPerMbps);
  std::ostringstream out;
  out << "Usage: vision_server [options]\n"
      << "  --bind <ipv4>             IPv4 bind address (default 0.0.0.0)\n"
      << "  --port <N>                HTTP/WebSocket port (default "
      << vision::kDefaultHttpPort << ")\n"
      << "  --bandwidth-cap-kbps <N>  Aggregate browser stream cap in kbps (default "
      << static_cast<int>(kDefaultBandwidthCapKbps) << ", within "
      << radio_mbps.str() << " Mbps VH-109 radio cap)\n"
      << "  --demo                    Run synthetic multi-camera 3D AprilTag rig (default)\n"
      << "  --sim                     Run synthetic multi-camera rig driven by inbound NT4 robot pose (enables NT4)\n"
      << "  --demo-cameras <N>        Number of synthetic demo cameras "
      << kMinDemoCameraCount << ".." << kMaxDemoCameraCount << " (default "
      << kDefaultDemoCameraCount << ")\n"
      << "  --live                    Enumerate and open all native OS cameras\n"
      << "  --camera <device>         Open single native OS camera (AVFoundation ID or /dev/videoX)\n"
      << "  --replay <dir>            Replay recorded FrameRecorder / BMP directory\n"
      << "  --replay-fps <N>          Override replay FPS (default: recorded timestamps)\n"
      << "  --replay-loop             Loop match-recording playback continuously\n"
      << "  --replay-publish-nt       Allow NT4 publishing during --replay (off by default)\n"
      << "  --config <file>           Persistent JSON config path\n"
      << "  --no-load-config          Do not load persisted config on startup\n"
      << "  --layout <file>           WPILib AprilTag field JSON or preset\n"
      << "  --web-dir <dir>           Built frontend directory (default web/dist)\n"
      << "  --record-dir <dir>        Snapshot/recording output directory\n"
      << "  --models-dir <dir>        ML models directory (default ~/.config/frc-vision/models)\n"
      << "  --fields-dir <dir>        3D field CAD (.glb) directory (default ~/.config/frc-vision/fields)\n"
      << "  --field-3d <path.glb>     Initial 3D field CAD (.glb) mesh for sim/demo rendering\n"
      << "  --nt-host <ip>            NetworkTables 4 server IP (default 127.0.0.1)\n"
      << "  --nt-team <N>             FRC team number (resolves 10.TE.AM.2)\n"
      << "  --nt-port <N>             NetworkTables 4 port (default "
      << vision::kDefaultNt4Port << ")\n"
      << "  --sim-pose-topic <topic>  NT4 struct:Pose3d/Pose2d topic driving --sim/--demo cameras (default <prefix>/sim/robot_pose)\n"
      << "  --use-imu                 Enable robot IMU/gyro heading prior for pose estimation (off by default)\n"
      << "  --no-imu                  Disable robot IMU/gyro heading prior (overrides persisted config)\n"
      << "  --no-nt                   Disable NetworkTables 4 adapter\n"
      << "  --width <N>               Requested camera width in pixels (default "
      << vision::kDefaultCameraWidthPx << ")\n"
      << "  --height <N>              Requested camera height in pixels (default "
      << vision::kDefaultCameraHeightPx << ")\n"
      << "  --fps <N>                 Requested camera FPS\n"
      << "  --bundle-id <id>          Bundle identifier (default $VISION_BUNDLE_ID)\n"
      << "  --binary-sha256 <h>       Override binary SHA-256 hex (default: running executable)\n"
      << "  --unlock-token-file <p>   Token file guarding remote Match Lock unlock\n"
      << "  --help, -h                Show this usage message and exit\n";
  return out.str();
}

CliParseStatus ParseServerArgs(std::span<const char* const> args,
                               ServerConfig* out_cfg,
                               std::string* error,
                               std::string_view env_bundle_id) {
  if (error != nullptr) {
    error->clear();
  }
  if (out_cfg == nullptr) {
    SetError(error, "Null ServerConfig output pointer");
    return CliParseStatus::kError;
  }
  for (const char* entry : args) {
    if (entry == nullptr) {
      SetError(error, "Null argument entry in argv");
      return CliParseStatus::kError;
    }
  }

  ServerConfig parsed = *out_cfg;
  if (!env_bundle_id.empty()) {
    parsed.bundle_id.assign(env_bundle_id);
  }

  bool saw_sim = false;
  bool saw_no_nt = false;
  bool saw_use_imu = false;
  bool saw_no_imu = false;
  bool saw_live = false;
  bool saw_camera = false;
  bool saw_replay = false;
  bool saw_demo = false;
  bool saw_sim_pose_topic = false;
  bool saw_config = false;
  bool saw_no_load_config = false;

  for (size_t i = 1; i < args.size(); ++i) {
    const std::string_view arg(args[i]);
    auto next = [&](std::string_view flag, std::string& out) -> bool {
      if (i + 1 >= args.size()) {
        SetError(error, "Missing value for " + std::string(flag));
        return false;
      }
      const std::string_view value(args[i + 1]);
      if (value.empty()) {
        SetError(error, "Empty value for " + std::string(flag));
        return false;
      }
      if (value.starts_with("--") || value == "-h") {
        SetError(error, "Missing value for " + std::string(flag) +
                            " (got flag '" + std::string(value) + "')");
        return false;
      }
      ++i;
      out.assign(value);
      return true;
    };

    if (arg == "--help" || arg == "-h") {
      return CliParseStatus::kHelp;
    } else if (arg == "--bind") {
      std::string v;
      if (!next("--bind", v)) {
        return CliParseStatus::kError;
      }
      if (!IsValidIpv4Address(v)) {
        SetError(error,
                 "Invalid IPv4 address '" + v + "' for --bind (expected dotted-quad IPv4, e.g. 0.0.0.0 or 127.0.0.1)");
        return CliParseStatus::kError;
      }
      parsed.bind_address = std::move(v);
    } else if (arg == "--port") {
      std::string v;
      int p = 0;
      if (!next("--port", v) ||
          !ParseIntStrict(v, kMinCliListenPort, kMaxCliTcpPort, &p, "--port",
                          error)) {
        return CliParseStatus::kError;
      }
      parsed.port = static_cast<uint16_t>(p);
    } else if (arg == "--bandwidth-cap-kbps") {
      std::string v;
      if (!next("--bandwidth-cap-kbps", v) ||
          !ParseDoubleStrict(v, kMinCliBandwidthCapKbps,
                             kMaxCliBandwidthCapKbps,
                             &parsed.bandwidth_cap_kbps,
                             "--bandwidth-cap-kbps", error)) {
        return CliParseStatus::kError;
      }
    } else if (arg == "--camera") {
      if (!next("--camera", parsed.camera_device)) {
        return CliParseStatus::kError;
      }
      saw_camera = true;
      parsed.demo_mode = (parsed.camera_device == "synthetic");
      parsed.replay_dir.clear();
    } else if (arg == "--live") {
      saw_live = true;
      parsed.demo_mode = false;
      parsed.replay_dir.clear();
      parsed.camera_device.clear();
    } else if (arg == "--demo") {
      saw_demo = true;
      parsed.demo_mode = true;
      parsed.replay_dir.clear();
      parsed.camera_device.clear();
    } else if (arg == "--sim") {
      saw_sim = true;
      parsed.demo_mode = true;
      parsed.replay_dir.clear();
      parsed.camera_device.clear();
      parsed.nt4_config.enabled = true;
      parsed.nt4_enabled_override = true;
    } else if (arg == "--replay") {
      std::string v;
      if (!next("--replay", v)) {
        return CliParseStatus::kError;
      }
      saw_replay = true;
      parsed.replay_dir = std::move(v);
      parsed.demo_mode = false;
      parsed.camera_device.clear();
    } else if (arg == "--replay-fps") {
      std::string v;
      if (!next("--replay-fps", v) ||
          !ParseDoubleStrict(v, kMinCliReplayFps, kMaxCliCameraFps,
                             &parsed.replay_fps, "--replay-fps", error)) {
        return CliParseStatus::kError;
      }
    } else if (arg == "--replay-loop") {
      parsed.replay_loop = true;
    } else if (arg == "--replay-publish-nt") {
      parsed.replay_publish_nt = true;
    } else if (arg == "--demo-cameras") {
      std::string v;
      if (!next("--demo-cameras", v) ||
          !ParseIntStrict(v, kMinDemoCameraCount, kMaxDemoCameraCount,
                          &parsed.demo_camera_count, "--demo-cameras", error)) {
        return CliParseStatus::kError;
      }
    } else if (arg == "--config") {
      std::string v;
      if (!next("--config", v)) {
        return CliParseStatus::kError;
      }
      parsed.config_path = std::move(v);
      saw_config = true;
    } else if (arg == "--no-load-config") {
      parsed.load_persisted_config = false;
      saw_no_load_config = true;
    } else if (arg == "--layout") {
      if (!next("--layout", parsed.field_layout_path)) {
        return CliParseStatus::kError;
      }
    } else if (arg == "--web-dir") {
      std::string v;
      if (!next("--web-dir", v)) {
        return CliParseStatus::kError;
      }
      parsed.web_dir = std::move(v);
    } else if (arg == "--record-dir") {
      std::string v;
      if (!next("--record-dir", v)) {
        return CliParseStatus::kError;
      }
      parsed.record_dir = std::move(v);
    } else if (arg == "--models-dir") {
      std::string v;
      if (!next("--models-dir", v)) {
        return CliParseStatus::kError;
      }
      parsed.models_dir = std::move(v);
    } else if (arg == "--fields-dir") {
      std::string v;
      if (!next("--fields-dir", v)) {
        return CliParseStatus::kError;
      }
      parsed.fields_dir = std::move(v);
    } else if (arg == "--field-3d") {
      std::string v;
      if (!next("--field-3d", v)) {
        return CliParseStatus::kError;
      }
      parsed.field_3d_path = std::move(v);
    } else if (arg == "--nt-host") {
      std::string v;
      if (!next("--nt-host", v)) {
        return CliParseStatus::kError;
      }
      if (!v.empty()) {
        constexpr unsigned char kMinPrintableAscii = 0x20u;
        constexpr unsigned char kAsciiDel = 0x7Fu;
        for (unsigned char ch : v) {
          if (ch <= kMinPrintableAscii || ch == kAsciiDel || ch == '/' ||
              ch == '?' || ch == '#') {
            SetError(error,
                     "Invalid host '" + v +
                         "' for --nt-host (must not contain whitespace, "
                         "control characters, or URI delimiters)");
            return CliParseStatus::kError;
          }
        }
      }
      parsed.nt4_config.server_host = std::move(v);
      parsed.nt4_host_override = true;
    } else if (arg == "--nt-port") {
      std::string v;
      int p = 0;
      if (!next("--nt-port", v) ||
          !ParseIntStrict(v, kMinCliTcpPort, kMaxCliTcpPort, &p, "--nt-port",
                          error)) {
        return CliParseStatus::kError;
      }
      parsed.nt4_config.server_port = static_cast<uint16_t>(p);
      parsed.nt4_port_override = true;
    } else if (arg == "--nt-team") {
      std::string v;
      if (!next("--nt-team", v) ||
          !ParseIntStrict(v, kMinCliFrcTeamNumber, kMaxCliFrcTeamNumber,
                          &parsed.nt4_config.team_number, "--nt-team", error)) {
        return CliParseStatus::kError;
      }
      parsed.nt4_config.server_host.clear();
      parsed.nt4_team_override = true;
      parsed.nt4_host_override = false;
    } else if (arg == "--sim-pose-topic") {
      std::string v;
      if (!next("--sim-pose-topic", v)) {
        return CliParseStatus::kError;
      }
      if (!IsValidNonEmptyNtTopic(v)) {
        SetError(error,
                 "Invalid topic '" + v +
                     "' for --sim-pose-topic (must be non-blank without "
                     "leading/trailing whitespace or control characters)");
        return CliParseStatus::kError;
      }
      parsed.nt4_config.sim_robot_pose_topic = std::move(v);
      saw_sim_pose_topic = true;
    } else if (arg == "--use-imu") {
      saw_use_imu = true;
      parsed.nt4_config.use_imu_prior = true;
      parsed.nt4_use_imu_override = true;
    } else if (arg == "--no-imu") {
      saw_no_imu = true;
      parsed.nt4_config.use_imu_prior = false;
      parsed.nt4_use_imu_override = true;
    } else if (arg == "--no-nt") {
      saw_no_nt = true;
      parsed.nt4_config.enabled = false;
      parsed.nt4_enabled_override = true;
    } else if (arg == "--width") {
      std::string v;
      int w = 0;
      if (!next("--width", v) ||
          !ParseIntStrict(v, kMinCliWidthPx, kMaxCliWidthPx, &w, "--width",
                          error)) {
        return CliParseStatus::kError;
      }
      parsed.width = static_cast<uint32_t>(w);
    } else if (arg == "--height") {
      std::string v;
      int h = 0;
      if (!next("--height", v) ||
          !ParseIntStrict(v, kMinCliHeightPx, kMaxCliHeightPx, &h, "--height",
                          error)) {
        return CliParseStatus::kError;
      }
      parsed.height = static_cast<uint32_t>(h);
    } else if (arg == "--fps") {
      std::string v;
      if (!next("--fps", v) ||
          !ParseDoubleStrict(v, kMinCliCameraFps, kMaxCliCameraFps, &parsed.fps,
                             "--fps", error)) {
        return CliParseStatus::kError;
      }
    } else if (arg == "--bundle-id") {
      if (!next("--bundle-id", parsed.bundle_id)) {
        return CliParseStatus::kError;
      }
    } else if (arg == "--binary-sha256") {
      std::string v;
      if (!next("--binary-sha256", v)) {
        return CliParseStatus::kError;
      }
      constexpr size_t kMaxSha256HexLen = 128u;
      if (v.empty() || v.size() > kMaxSha256HexLen) {
        SetError(error, "Invalid --binary-sha256: must be non-empty hex");
        return CliParseStatus::kError;
      }
      for (char ch : v) {
        const bool is_hex = (ch >= '0' && ch <= '9') ||
                            (ch >= 'a' && ch <= 'f') ||
                            (ch >= 'A' && ch <= 'F');
        if (!is_hex) {
          SetError(error,
                   "Invalid --binary-sha256 '" + v +
                       "': must contain hexadecimal characters only");
          return CliParseStatus::kError;
        }
      }
      parsed.binary_sha256 = std::move(v);
    } else if (arg == "--unlock-token-file") {
      std::string v;
      if (!next("--unlock-token-file", v)) {
        return CliParseStatus::kError;
      }
      parsed.unlock_token_file = std::move(v);
    } else if (arg.starts_with("--") &&
               arg.find('=') != std::string_view::npos) {
      SetError(error,
               "Invalid option syntax '" + std::string(arg) +
                   "': use '--flag value' syntax instead of '--flag=value'");
      return CliParseStatus::kError;
    } else if (arg.starts_with("-")) {
      SetError(error, "Unknown option '" + std::string(arg) + "'");
      return CliParseStatus::kError;
    } else {
      SetError(error, "Unexpected positional argument '" + std::string(arg) +
                          "'");
      return CliParseStatus::kError;
    }
  }

  if (saw_use_imu && saw_no_imu) {
    SetError(error, "--use-imu cannot be combined with --no-imu");
    return CliParseStatus::kError;
  }
  if (saw_sim) {
    if (saw_no_nt) {
      SetError(error, "--sim cannot be combined with --no-nt");
      return CliParseStatus::kError;
    }
    if (saw_live) {
      SetError(error, "--sim cannot be combined with --live");
      return CliParseStatus::kError;
    }
    if (saw_camera) {
      SetError(error, "--sim cannot be combined with --camera");
      return CliParseStatus::kError;
    }
    if (saw_replay) {
      SetError(error, "--sim cannot be combined with --replay");
      return CliParseStatus::kError;
    }
    if (saw_demo) {
      SetError(error, "--sim cannot be combined with --demo");
      return CliParseStatus::kError;
    }
  }
  if (parsed.replay_loop && parsed.replay_dir.empty()) {
    SetError(error, "--replay-loop requires --replay");
    return CliParseStatus::kError;
  }
  if (saw_sim_pose_topic && (!parsed.demo_mode || !parsed.replay_dir.empty())) {
    SetError(
        error,
        "--sim-pose-topic is only valid in synthetic --sim or --demo mode");
    return CliParseStatus::kError;
  }

  if (saw_sim || saw_demo || saw_live || saw_camera || saw_replay) {
    parsed.sim_mode = saw_sim;
  }
  if (saw_sim) {
    // In --sim mode, wait for external NT4 robot pose rather than silently
    // falling back to the figure-8 demo orbit, and ignore stale user-home
    // persisted configs unless --config was explicitly provided.
    parsed.sim_require_external_truth = true;
    if (!saw_config) {
      parsed.load_persisted_config = false;
    } else if (!saw_no_load_config) {
      parsed.load_persisted_config = true;
    }
  }
  *out_cfg = std::move(parsed);
  return CliParseStatus::kOk;
}

CliParseStatus ParseServerArgs(int argc, const char* const* argv,
                               ServerConfig* out_cfg, std::string* error,
                               const char* env_bundle_id) {
  if (argc < 0) {
    SetError(error, "Invalid negative argument count");
    return CliParseStatus::kError;
  }
  if (argc > 0 && argv == nullptr) {
    SetError(error, "Null argv pointer");
    return CliParseStatus::kError;
  }
  const std::span<const char* const> span_args =
      (argc == 0) ? std::span<const char* const>{}
                  : std::span<const char* const>(argv,
                                                 static_cast<size_t>(argc));
  const std::string_view bundle_sv =
      (env_bundle_id != nullptr) ? std::string_view(env_bundle_id)
                                 : std::string_view{};
  return ParseServerArgs(span_args, out_cfg, error, bundle_sv);
}

}  // namespace vision::server
