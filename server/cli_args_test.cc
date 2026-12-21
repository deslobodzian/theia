#include "server/cli_args.hpp"

#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "core/camera_source.hpp"
#include "core/persistence.hpp"
#include "server/vision_server.hpp"

namespace vision::server {
namespace {

constexpr uint16_t kTestHttpPort = 5806;
constexpr uint16_t kTestNt4Port = 5811;
constexpr int kTestFrcTeamNumber = 5687;
constexpr uint32_t kTestWidthPx = 1280;
constexpr uint32_t kTestHeightPx = 800;
constexpr double kTestCameraFps = 120.0;
constexpr double kTestNtscCameraFps = 59.94;
constexpr double kTestReplayFps = 60.0;
constexpr double kTestBandwidthCapKbps = 2500.0;

CliParseStatus ParseVec(const std::vector<const char*>& args,
                        ServerConfig* cfg, std::string* error,
                        const char* env_bundle_id = nullptr) {
  return ParseServerArgs(static_cast<int>(args.size()), args.data(), cfg, error,
                         env_bundle_id);
}

TEST(CliArgsTest, DefaultsWithNoFlags) {
  ServerConfig cfg;
  std::string err = "stale error";
  const auto status = ParseVec({"vision_server"}, &cfg, &err);
  EXPECT_EQ(status, CliParseStatus::kOk);
  EXPECT_TRUE(err.empty());
  EXPECT_EQ(cfg.bind_address, "0.0.0.0");
  EXPECT_EQ(cfg.port, vision::kDefaultHttpPort);
  EXPECT_DOUBLE_EQ(kDefaultBandwidthCapKbps,
                   vision::kDefaultVisionBandwidthCapKbps);
  EXPECT_DOUBLE_EQ(cfg.bandwidth_cap_kbps, kDefaultBandwidthCapKbps);
  EXPECT_TRUE(cfg.demo_mode);
  EXPECT_EQ(cfg.demo_camera_count, kDefaultDemoCameraCount);
  EXPECT_TRUE(cfg.camera_device.empty());
  EXPECT_TRUE(cfg.replay_dir.empty());
  EXPECT_TRUE(cfg.models_dir.empty());
  EXPECT_TRUE(cfg.fields_dir.empty());
  EXPECT_TRUE(cfg.field_3d_path.empty());
  EXPECT_EQ(cfg.width, vision::kDefaultCameraWidthPx);
  EXPECT_EQ(cfg.height, vision::kDefaultCameraHeightPx);
  EXPECT_DOUBLE_EQ(cfg.fps, kDefaultServerCameraFps);
  EXPECT_TRUE(cfg.load_persisted_config);
  EXPECT_TRUE(cfg.nt4_config.enabled);
  EXPECT_FALSE(cfg.nt4_team_override);
  EXPECT_FALSE(cfg.nt4_host_override);
  EXPECT_FALSE(cfg.nt4_port_override);
  EXPECT_FALSE(cfg.nt4_enabled_override);
  EXPECT_TRUE(cfg.bundle_id.empty());
}

TEST(CliArgsTest, SpanOverloadAndEmptyArgc) {
  ServerConfig cfg;
  std::string err;
  EXPECT_EQ(ParseServerArgs(0, nullptr, &cfg, &err), CliParseStatus::kOk);
  EXPECT_TRUE(err.empty());

  const char* const argv[] = {"vision_server", "--port", "5806", "--live"};
  EXPECT_EQ(ParseServerArgs(std::span<const char* const>(argv), &cfg, &err,
                            "span-bundle"),
            CliParseStatus::kOk);
  EXPECT_EQ(cfg.port, kTestHttpPort);
  EXPECT_FALSE(cfg.demo_mode);
  EXPECT_EQ(cfg.bundle_id, "span-bundle");
}

TEST(CliArgsTest, FailsClosedOnInvalidPointerArguments) {
  ServerConfig cfg;
  std::string err;

  EXPECT_EQ(ParseServerArgs(1, nullptr, &cfg, &err), CliParseStatus::kError);
  EXPECT_FALSE(err.empty());

  EXPECT_EQ(ParseServerArgs(-1, nullptr, &cfg, &err), CliParseStatus::kError);
  EXPECT_FALSE(err.empty());

  const char* const valid_argv[] = {"vision_server"};
  EXPECT_EQ(ParseServerArgs(1, valid_argv, nullptr, &err),
            CliParseStatus::kError);
  EXPECT_FALSE(err.empty());

  const char* const null_entry_argv[] = {"vision_server", nullptr};
  EXPECT_EQ(ParseServerArgs(2, null_entry_argv, &cfg, &err),
            CliParseStatus::kError);
  EXPECT_FALSE(err.empty());
}

TEST(CliArgsTest, HelpReturnsKHelpWithoutMutatingConfig) {
  ServerConfig cfg;
  cfg.port = kTestHttpPort;
  std::string err = "stale";

  EXPECT_EQ(ParseVec({"vision_server", "--help"}, &cfg, &err),
            CliParseStatus::kHelp);
  EXPECT_TRUE(err.empty());
  EXPECT_EQ(cfg.port, kTestHttpPort);

  EXPECT_EQ(ParseVec({"vision_server", "-h"}, &cfg, &err),
            CliParseStatus::kHelp);
  EXPECT_EQ(cfg.port, kTestHttpPort);

  EXPECT_EQ(
      ParseVec({"vision_server", "--live", "--port", "5809", "--help"}, &cfg,
               &err),
      CliParseStatus::kHelp);
  EXPECT_TRUE(cfg.demo_mode);
  EXPECT_EQ(cfg.port, kTestHttpPort);

  const std::string usage = FormatServerUsage();
  EXPECT_NE(usage.find("--port"), std::string::npos);
  EXPECT_NE(usage.find("--bind"), std::string::npos);
  EXPECT_NE(usage.find("--bandwidth-cap-kbps"), std::string::npos);
  EXPECT_NE(usage.find("5000"), std::string::npos);
  EXPECT_NE(usage.find("7.0 Mbps"), std::string::npos);
  EXPECT_NE(usage.find("VH-109"), std::string::npos);
  EXPECT_NE(usage.find("--sim "), std::string::npos);
  EXPECT_NE(usage.find("--sim-pose-topic"), std::string::npos);
  EXPECT_NE(usage.find("--width"), std::string::npos);
  EXPECT_NE(usage.find("--height"), std::string::npos);
  EXPECT_NE(usage.find("--models-dir"), std::string::npos);
  EXPECT_NE(usage.find("--fields-dir"), std::string::npos);
  EXPECT_NE(usage.find("--field-3d"), std::string::npos);
  EXPECT_NE(usage.find("--help"), std::string::npos);
}

TEST(CliArgsTest, InvalidWidthAndHeightFailClosed) {
  const std::vector<std::vector<const char*>> bad_width_cases = {
      {"vision_server", "--width"},
      {"vision_server", "--width", ""},
      {"vision_server", "--width", "abc"},
      {"vision_server", "--width", "1280px"},
      {"vision_server", "--width", "1280.5"},
      {"vision_server", "--width", " 1280"},
      {"vision_server", "--width", "1280 "},
      {"vision_server", "--width", "+1280"},
      {"vision_server", "--width", "0"},
      {"vision_server", "--width", "-1"},
      {"vision_server", "--width", "159"},
      {"vision_server", "--width", "4097"},
      {"vision_server", "--width", "999999999999999999999"},
      {"vision_server", "--width", "--height", "720"},
      {"vision_server", "--width", "-h"},
  };
  for (const auto& args : bad_width_cases) {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec(args, &cfg, &err), CliParseStatus::kError)
        << "Expected --width rejection for case size=" << args.size();
    EXPECT_NE(err.find("--width"), std::string::npos) << "err=" << err;
    EXPECT_EQ(cfg.width, vision::kDefaultCameraWidthPx);
  }

  const std::vector<std::vector<const char*>> bad_height_cases = {
      {"vision_server", "--height"},
      {"vision_server", "--height", ""},
      {"vision_server", "--height", "xyz"},
      {"vision_server", "--height", "720px"},
      {"vision_server", "--height", "720.0"},
      {"vision_server", "--height", " 720"},
      {"vision_server", "--height", "720 "},
      {"vision_server", "--height", "+720"},
      {"vision_server", "--height", "0"},
      {"vision_server", "--height", "-720"},
      {"vision_server", "--height", "119"},
      {"vision_server", "--height", "3073"},
      {"vision_server", "--height", "999999999999999999999"},
      {"vision_server", "--height", "--fps", "60"},
      {"vision_server", "--height", "-h"},
  };
  for (const auto& args : bad_height_cases) {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec(args, &cfg, &err), CliParseStatus::kError)
        << "Expected --height rejection for case size=" << args.size();
    EXPECT_NE(err.find("--height"), std::string::npos) << "err=" << err;
    EXPECT_EQ(cfg.height, vision::kDefaultCameraHeightPx);
  }
}

TEST(CliArgsTest, WidthAndHeightExactBoundsAccepted) {
  ServerConfig min_cfg;
  std::string err;
  EXPECT_EQ(ParseVec({"vision_server", "--width", "160", "--height", "120"},
                     &min_cfg, &err),
            CliParseStatus::kOk)
      << err;
  EXPECT_EQ(min_cfg.width, static_cast<uint32_t>(kMinCliWidthPx));
  EXPECT_EQ(min_cfg.height, static_cast<uint32_t>(kMinCliHeightPx));

  ServerConfig max_cfg;
  EXPECT_EQ(ParseVec({"vision_server", "--width", "4096", "--height", "3072"},
                     &max_cfg, &err),
            CliParseStatus::kOk)
      << err;
  EXPECT_EQ(max_cfg.width, static_cast<uint32_t>(kMaxCliWidthPx));
  EXPECT_EQ(max_cfg.height, static_cast<uint32_t>(kMaxCliHeightPx));
}

TEST(CliArgsTest, RejectsUnknownFlagsPositionalArgsAndEqualsSyntax) {
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--bogus"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_NE(err.find("--bogus"), std::string::npos);
  }
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--prot", "5805"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_NE(err.find("--prot"), std::string::npos);
  }
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "-x"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_NE(err.find("-x"), std::string::npos);
  }
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--demo", "extra"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_NE(err.find("extra"), std::string::npos);
  }
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "-"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", ""}, &cfg, &err),
              CliParseStatus::kError);
  }
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--nt-team=5687"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_NE(err.find("--flag value"), std::string::npos) << err;
    EXPECT_NE(err.find("--flag=value"), std::string::npos) << err;
  }
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--port=5805"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_NE(err.find("--flag value"), std::string::npos) << err;
  }
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--bogus", "--help"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_NE(err.find("--bogus"), std::string::npos);
  }
}

TEST(CliArgsTest, RejectsMissingValuesAndConsumingNextFlag) {
  const std::vector<std::vector<const char*>> cases = {
      {"vision_server", "--nt-host", "--live"},
      {"vision_server", "--replay", "--live"},
      {"vision_server", "--camera", "--demo"},
      {"vision_server", "--config", "--no-load-config"},
      {"vision_server", "--layout", "--port", "5805"},
      {"vision_server", "--web-dir", "--port", "5805"},
      {"vision_server", "--record-dir", "--port", "5805"},
      {"vision_server", "--models-dir", "--port", "5805"},
      {"vision_server", "--models-dir"},
      {"vision_server", "--models-dir", ""},
      {"vision_server", "--fields-dir", "--port", "5805"},
      {"vision_server", "--fields-dir"},
      {"vision_server", "--fields-dir", ""},
      {"vision_server", "--field-3d", "--port", "5805"},
      {"vision_server", "--field-3d"},
      {"vision_server", "--field-3d", ""},
      {"vision_server", "--bundle-id", "--binary-sha256", "abc"},
      {"vision_server", "--binary-sha256", "--live"},
      {"vision_server", "--unlock-token-file", "--live"},
      {"vision_server", "--bind", "--port", "5805"},
      {"vision_server", "--bandwidth-cap-kbps", "--port", "5805"},
      {"vision_server", "--port"},
      {"vision_server", "--nt-port"},
      {"vision_server", "--nt-team"},
      {"vision_server", "--nt-host"},
      {"vision_server", "--demo-cameras"},
      {"vision_server", "--fps"},
      {"vision_server", "--replay-fps"},
      {"vision_server", "--replay", ""},
      {"vision_server", "--nt-host", ""},
      {"vision_server", "--camera", ""},
      {"vision_server", "--bind", ""},
  };
  for (const auto& args : cases) {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec(args, &cfg, &err), CliParseStatus::kError)
        << "Expected rejection for flag " << args[1];
    EXPECT_FALSE(err.empty());
  }
}

TEST(CliArgsTest, ValidatesNumericAndBindFlagBounds) {
  // --port: [0, 65535]
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--port", "0"}, &cfg, &err),
              CliParseStatus::kOk);
    EXPECT_EQ(cfg.port, 0);
    EXPECT_EQ(ParseVec({"vision_server", "--port", "65535"}, &cfg, &err),
              CliParseStatus::kOk);
    EXPECT_EQ(cfg.port, static_cast<uint16_t>(kMaxCliTcpPort));
    EXPECT_EQ(ParseVec({"vision_server", "--port", "-1"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--port", "65536"}, &cfg, &err),
              CliParseStatus::kError);
  }
  // --nt-port: [1, 65535]
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--nt-port", "1"}, &cfg, &err),
              CliParseStatus::kOk);
    EXPECT_EQ(ParseVec({"vision_server", "--nt-port", "0"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--nt-port", "65536"}, &cfg, &err),
              CliParseStatus::kError);
  }
  // --nt-team: [kMinCliFrcTeamNumber, kMaxCliFrcTeamNumber]
  {
    ServerConfig cfg;
    std::string err;
    const std::string max_team = std::to_string(kMaxCliFrcTeamNumber);
    const std::string over_team = std::to_string(kMaxCliFrcTeamNumber + 1);
    EXPECT_EQ(ParseVec({"vision_server", "--nt-team", "0"}, &cfg, &err),
              CliParseStatus::kOk);
    EXPECT_EQ(
        ParseVec({"vision_server", "--nt-team", max_team.c_str()}, &cfg, &err),
        CliParseStatus::kOk);
    EXPECT_EQ(ParseVec({"vision_server", "--nt-team", "-1"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(
        ParseVec({"vision_server", "--nt-team", over_team.c_str()}, &cfg, &err),
        CliParseStatus::kError);
  }
  // --demo-cameras: [1, 4]
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--demo-cameras", "1"}, &cfg, &err),
              CliParseStatus::kOk);
    EXPECT_EQ(ParseVec({"vision_server", "--demo-cameras", "4"}, &cfg, &err),
              CliParseStatus::kOk);
    EXPECT_EQ(ParseVec({"vision_server", "--demo-cameras", "0"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--demo-cameras", "5"}, &cfg, &err),
              CliParseStatus::kError);
  }
  // --fps & --replay-fps
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--fps", "59.94"}, &cfg, &err),
              CliParseStatus::kOk);
    EXPECT_DOUBLE_EQ(cfg.fps, kTestNtscCameraFps);
    EXPECT_EQ(ParseVec({"vision_server", "--fps", "0"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--fps", "1000.1"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--fps", "nan"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--fps", "inf"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--fps", "0x1p4"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--fps", "30fps"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--fps", "1e400"}, &cfg, &err),
              CliParseStatus::kError);

    EXPECT_EQ(ParseVec({"vision_server", "--replay-fps", "0"}, &cfg, &err),
              CliParseStatus::kOk);
    EXPECT_DOUBLE_EQ(cfg.replay_fps, 0.0);
    EXPECT_EQ(ParseVec({"vision_server", "--replay-fps", "-0.1"}, &cfg, &err),
              CliParseStatus::kError);
  }
  // --bind IPv4 validation
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--bind", "127.0.0.1"}, &cfg, &err),
              CliParseStatus::kOk);
    EXPECT_EQ(cfg.bind_address, "127.0.0.1");
    EXPECT_EQ(ParseVec({"vision_server", "--bind", "0.0.0.0"}, &cfg, &err),
              CliParseStatus::kOk);
    EXPECT_EQ(ParseVec({"vision_server", "--bind", "localhost"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--bind", "::1"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--bind", "999.0.0.1"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(
        ParseVec({"vision_server", "--bind", "127.0.0.1:5805"}, &cfg, &err),
        CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--bind", "127.1"}, &cfg, &err),
              CliParseStatus::kError);
  }
  // --bandwidth-cap-kbps
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(
        ParseVec({"vision_server", "--bandwidth-cap-kbps", "2500"}, &cfg, &err),
        CliParseStatus::kOk);
    EXPECT_DOUBLE_EQ(cfg.bandwidth_cap_kbps, kTestBandwidthCapKbps);
    EXPECT_EQ(
        ParseVec({"vision_server", "--bandwidth-cap-kbps", "0"}, &cfg, &err),
        CliParseStatus::kError);
    EXPECT_EQ(
        ParseVec({"vision_server", "--bandwidth-cap-kbps", "-50"}, &cfg, &err),
        CliParseStatus::kError);
    EXPECT_EQ(ParseVec({"vision_server", "--bandwidth-cap-kbps", "1000001"},
                       &cfg, &err),
              CliParseStatus::kError);
    EXPECT_EQ(
        ParseVec({"vision_server", "--bandwidth-cap-kbps", "nan"}, &cfg, &err),
        CliParseStatus::kError);
  }
}

TEST(CliArgsTest, FlagOrderInteractionsClearStaleModeFields) {
  std::string err;

  // --replay followed by --live clears replay_dir.
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--replay", "/tmp/x", "--live"}, &cfg,
                       &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_FALSE(cfg.demo_mode);
    EXPECT_TRUE(cfg.replay_dir.empty());
    EXPECT_TRUE(cfg.camera_device.empty());
  }
  // --replay followed by --demo clears replay_dir.
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--replay", "/tmp/x", "--demo"}, &cfg,
                       &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_TRUE(cfg.demo_mode);
    EXPECT_TRUE(cfg.replay_dir.empty());
    EXPECT_TRUE(cfg.camera_device.empty());
  }
  // --replay followed by --camera clears replay_dir.
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--replay", "/tmp/x", "--camera",
                        "/dev/video0"},
                       &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_FALSE(cfg.demo_mode);
    EXPECT_TRUE(cfg.replay_dir.empty());
    EXPECT_EQ(cfg.camera_device, "/dev/video0");
  }
  // --camera followed by --demo clears camera_device.
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--camera", "/dev/video0", "--demo"},
                       &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_TRUE(cfg.demo_mode);
    EXPECT_TRUE(cfg.camera_device.empty());
    EXPECT_TRUE(cfg.replay_dir.empty());
  }
  // --camera followed by --live clears camera_device.
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--camera", "/dev/video0", "--live"},
                       &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_FALSE(cfg.demo_mode);
    EXPECT_TRUE(cfg.camera_device.empty());
    EXPECT_TRUE(cfg.replay_dir.empty());
  }
  // --camera followed by --replay clears camera_device.
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--camera", "/dev/video0", "--replay",
                        "/tmp/rec"},
                       &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_FALSE(cfg.demo_mode);
    EXPECT_TRUE(cfg.camera_device.empty());
    EXPECT_EQ(cfg.replay_dir, "/tmp/rec");
  }
  // --camera synthetic enables demo_mode and clears replay_dir.
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--replay", "/tmp/x", "--camera",
                        "synthetic"},
                       &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_TRUE(cfg.demo_mode);
    EXPECT_TRUE(cfg.replay_dir.empty());
    EXPECT_EQ(cfg.camera_device, "synthetic");
  }
  // --nt-host followed by --nt-team clears host and host override.
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--nt-host", "10.56.87.2", "--nt-team",
                        "5687"},
                       &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_EQ(cfg.nt4_config.team_number, kTestFrcTeamNumber);
    EXPECT_TRUE(cfg.nt4_config.server_host.empty());
    EXPECT_TRUE(cfg.nt4_team_override);
    EXPECT_FALSE(cfg.nt4_host_override);
  }
  // --nt-team followed by --nt-host preserves explicit host override.
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--nt-team", "5687", "--nt-host",
                        "127.0.0.1"},
                       &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_EQ(cfg.nt4_config.team_number, kTestFrcTeamNumber);
    EXPECT_EQ(cfg.nt4_config.server_host, "127.0.0.1");
    EXPECT_TRUE(cfg.nt4_team_override);
    EXPECT_TRUE(cfg.nt4_host_override);
  }
}

TEST(CliArgsTest, FullValidFlagCombinationsAndBundleIdFallback) {
  std::string err;

  // Full demo flag set + VISION_BUNDLE_ID fallback.
  {
    ServerConfig cfg;
    const std::vector<const char*> args = {
        "vision_server",
        "--bind",
        "127.0.0.1",
        "--port",
        "5806",
        "--bandwidth-cap-kbps",
        "2500",
        "--demo",
        "--demo-cameras",
        "4",
        "--config",
        "/tmp/vision_cfg.json",
        "--no-load-config",
        "--layout",
        "2026-rebuilt-welded",
        "--web-dir",
        "/tmp/web_dist",
        "--record-dir",
        "/tmp/recordings",
        "--models-dir",
        "/tmp/models",
        "--fields-dir",
        "/tmp/fields",
        "--field-3d",
        "/tmp/fields/2026_rebuilt.glb",
        "--nt-team",
        "5687",
        "--nt-port",
        "5811",
        "--sim-pose-topic",
        "/Robot/SimPose",
        "--width",
        "1280",
        "--height",
        "800",
        "--fps",
        "120",
        "--binary-sha256",
        "deadbeef1234",
        "--unlock-token-file",
        "/tmp/unlock.token",
    };
    EXPECT_EQ(ParseVec(args, &cfg, &err, "env-bundle-2026"),
              CliParseStatus::kOk)
        << err;
    EXPECT_EQ(cfg.bind_address, "127.0.0.1");
    EXPECT_EQ(cfg.port, kTestHttpPort);
    EXPECT_DOUBLE_EQ(cfg.bandwidth_cap_kbps, kTestBandwidthCapKbps);
    EXPECT_TRUE(cfg.demo_mode);
    EXPECT_EQ(cfg.demo_camera_count, kMaxDemoCameraCount);
    EXPECT_EQ(cfg.config_path, "/tmp/vision_cfg.json");
    EXPECT_FALSE(cfg.load_persisted_config);
    EXPECT_EQ(cfg.field_layout_path, "2026-rebuilt-welded");
    EXPECT_EQ(cfg.web_dir, "/tmp/web_dist");
    EXPECT_EQ(cfg.record_dir, "/tmp/recordings");
    EXPECT_EQ(cfg.models_dir, "/tmp/models");
    EXPECT_EQ(cfg.fields_dir, "/tmp/fields");
    EXPECT_EQ(cfg.field_3d_path, "/tmp/fields/2026_rebuilt.glb");
    EXPECT_EQ(cfg.nt4_config.team_number, kTestFrcTeamNumber);
    EXPECT_TRUE(cfg.nt4_config.server_host.empty());
    EXPECT_EQ(cfg.nt4_config.server_port, kTestNt4Port);
    EXPECT_EQ(cfg.nt4_config.sim_robot_pose_topic, "/Robot/SimPose");
    EXPECT_TRUE(cfg.nt4_team_override);
    EXPECT_TRUE(cfg.nt4_port_override);
    EXPECT_EQ(cfg.width, kTestWidthPx);
    EXPECT_EQ(cfg.height, kTestHeightPx);
    EXPECT_DOUBLE_EQ(cfg.fps, kTestCameraFps);
    EXPECT_EQ(cfg.bundle_id, "env-bundle-2026");
    EXPECT_EQ(cfg.binary_sha256, "deadbeef1234");
    EXPECT_EQ(cfg.unlock_token_file, "/tmp/unlock.token");
  }

  // --bundle-id overrides VISION_BUNDLE_ID; full replay flags + --nt-host +
  // --no-nt.
  {
    ServerConfig cfg;
    const std::vector<const char*> args = {
        "vision_server",
        "--replay",
        "/tmp/match_recording",
        "--replay-fps",
        "60",
        "--replay-loop",
        "--replay-publish-nt",
        "--nt-host",
        "10.56.87.2",
        "--no-nt",
        "--bundle-id",
        "cli-bundle-override",
    };
    EXPECT_EQ(ParseVec(args, &cfg, &err, "env-bundle-ignored"),
              CliParseStatus::kOk)
        << err;
    EXPECT_FALSE(cfg.demo_mode);
    EXPECT_EQ(cfg.replay_dir, "/tmp/match_recording");
    EXPECT_DOUBLE_EQ(cfg.replay_fps, kTestReplayFps);
    EXPECT_TRUE(cfg.replay_loop);
    EXPECT_TRUE(cfg.replay_publish_nt);
    EXPECT_EQ(cfg.nt4_config.server_host, "10.56.87.2");
    EXPECT_TRUE(cfg.nt4_host_override);
    EXPECT_FALSE(cfg.nt4_config.enabled);
    EXPECT_TRUE(cfg.nt4_enabled_override);
    EXPECT_EQ(cfg.bundle_id, "cli-bundle-override");
  }
}

TEST(CliArgsTest, SimFlagConfiguresSyntheticModeWithForcedNt4AndDefaults) {
  std::string err;

  // Bare --sim enables synthetic rig with forced NT4 and preserves default
  // 127.0.0.1:5810 target, clearing any stale non-synthetic fields.
  {
    ServerConfig cfg;
    cfg.demo_mode = false;
    cfg.replay_dir = "/tmp/stale_replay";
    cfg.camera_device = "/dev/video0";
    cfg.nt4_config.enabled = false;
    cfg.nt4_enabled_override = false;

    EXPECT_EQ(ParseVec({"vision_server", "--sim"}, &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_TRUE(err.empty());
    EXPECT_TRUE(cfg.demo_mode);
    EXPECT_TRUE(cfg.sim_mode);
    EXPECT_TRUE(cfg.sim_require_external_truth);
    EXPECT_FALSE(cfg.load_persisted_config);
    EXPECT_TRUE(cfg.replay_dir.empty());
    EXPECT_TRUE(cfg.camera_device.empty());
    EXPECT_TRUE(cfg.nt4_config.enabled);
    EXPECT_TRUE(cfg.nt4_enabled_override);
    EXPECT_EQ(cfg.nt4_config.server_host, "127.0.0.1");
    EXPECT_EQ(cfg.nt4_config.server_port, vision::kDefaultNt4Port);
    EXPECT_EQ(cfg.nt4_config.team_number, 0);
    EXPECT_FALSE(cfg.nt4_host_override);
    EXPECT_FALSE(cfg.nt4_team_override);
    EXPECT_FALSE(cfg.nt4_port_override);
  }

  // --sim with explicit --config loads that config (unless --no-load-config is
  // also supplied), while --demo keeps default persisted config loading and
  // optional external truth.
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--sim", "--config", "/tmp/sim.json"},
                       &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_TRUE(cfg.sim_mode);
    EXPECT_TRUE(cfg.sim_require_external_truth);
    EXPECT_TRUE(cfg.load_persisted_config);
    EXPECT_EQ(cfg.config_path, "/tmp/sim.json");
  }
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--sim", "--config", "/tmp/sim.json",
                        "--no-load-config"},
                       &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_TRUE(cfg.sim_mode);
    EXPECT_TRUE(cfg.sim_require_external_truth);
    EXPECT_FALSE(cfg.load_persisted_config);
  }
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--demo"}, &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_TRUE(cfg.demo_mode);
    EXPECT_FALSE(cfg.sim_mode);
    EXPECT_FALSE(cfg.sim_require_external_truth);
    EXPECT_TRUE(cfg.load_persisted_config);
  }

  // --sim combined with --sim-pose-topic, --demo-cameras, and NT4 overrides.
  {
    ServerConfig cfg;
    const std::vector<const char*> args = {
        "vision_server",
        "--sim",
        "--sim-pose-topic",
        "/SmartDashboard/RobotPose",
        "--demo-cameras",
        "2",
        "--nt-host",
        "127.0.0.1",
        "--nt-port",
        "5811",
        "--layout",
        "core/data/2026-rebuilt-welded.json",
    };
    EXPECT_EQ(ParseVec(args, &cfg, &err), CliParseStatus::kOk) << err;
    EXPECT_TRUE(cfg.demo_mode);
    EXPECT_EQ(cfg.demo_camera_count, 2);
    EXPECT_EQ(cfg.nt4_config.sim_robot_pose_topic, "/SmartDashboard/RobotPose");
    EXPECT_TRUE(cfg.nt4_config.enabled);
    EXPECT_TRUE(cfg.nt4_enabled_override);
    EXPECT_EQ(cfg.nt4_config.server_host, "127.0.0.1");
    EXPECT_EQ(cfg.nt4_config.server_port, kTestNt4Port);
    EXPECT_TRUE(cfg.nt4_host_override);
    EXPECT_TRUE(cfg.nt4_port_override);
    EXPECT_EQ(cfg.field_layout_path, "core/data/2026-rebuilt-welded.json");
  }

  // NT4 overrides placed before --sim are preserved (not reset to 127.0.0.1).
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--nt-team", "5687", "--nt-port",
                        "5811", "--sim"},
                       &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_TRUE(cfg.demo_mode);
    EXPECT_TRUE(cfg.nt4_config.enabled);
    EXPECT_TRUE(cfg.nt4_enabled_override);
    EXPECT_EQ(cfg.nt4_config.team_number, kTestFrcTeamNumber);
    EXPECT_TRUE(cfg.nt4_config.server_host.empty());
    EXPECT_EQ(cfg.nt4_config.server_port, kTestNt4Port);
    EXPECT_TRUE(cfg.nt4_team_override);
    EXPECT_TRUE(cfg.nt4_port_override);
  }

  // --sim-pose-topic is also allowed in default synthetic mode and --camera
  // synthetic.
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--sim-pose-topic",
                        "/SmartDashboard/Robot Pose"},
                       &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_TRUE(cfg.demo_mode);
    EXPECT_EQ(cfg.nt4_config.sim_robot_pose_topic,
              "/SmartDashboard/Robot Pose");
  }
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--camera", "synthetic",
                        "--sim-pose-topic", "/Robot/Pose"},
                       &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_TRUE(cfg.demo_mode);
    EXPECT_EQ(cfg.nt4_config.sim_robot_pose_topic, "/Robot/Pose");
  }
}

TEST(CliArgsTest, SimAndSimPoseTopicFailClosedOnInvalidCombinations) {
  // --sim cannot be combined with --no-nt in either order.
  for (const std::vector<const char*>& args :
       std::vector<std::vector<const char*>>{
           {"vision_server", "--sim", "--no-nt"},
           {"vision_server", "--no-nt", "--sim"},
       }) {
    ServerConfig cfg;
    cfg.port = kTestHttpPort;
    std::string err;
    EXPECT_EQ(ParseVec(args, &cfg, &err), CliParseStatus::kError);
    EXPECT_NE(err.find("--sim cannot be combined with --no-nt"),
              std::string::npos)
        << "err=" << err;
    EXPECT_EQ(cfg.port, kTestHttpPort);
    EXPECT_FALSE(cfg.nt4_enabled_override);
  }

  // --sim is mutually exclusive with --live, --demo, --camera, and --replay in
  // either argument order.
  const std::vector<std::pair<std::vector<const char*>, const char*>>
      mode_conflicts = {
          {{"vision_server", "--sim", "--live"}, "--live"},
          {{"vision_server", "--live", "--sim"}, "--live"},
          {{"vision_server", "--sim", "--demo"}, "--demo"},
          {{"vision_server", "--demo", "--sim"}, "--demo"},
          {{"vision_server", "--sim", "--camera", "/dev/video0"}, "--camera"},
          {{"vision_server", "--camera", "synthetic", "--sim"}, "--camera"},
          {{"vision_server", "--sim", "--replay", "/tmp/rec"}, "--replay"},
          {{"vision_server", "--replay", "/tmp/rec", "--sim"}, "--replay"},
      };
  for (const auto& [args, expected_flag] : mode_conflicts) {
    ServerConfig cfg;
    cfg.port = kTestHttpPort;
    std::string err;
    EXPECT_EQ(ParseVec(args, &cfg, &err), CliParseStatus::kError)
        << "Expected conflict with " << expected_flag;
    EXPECT_NE(err.find("--sim"), std::string::npos) << "err=" << err;
    EXPECT_NE(err.find(expected_flag), std::string::npos) << "err=" << err;
    EXPECT_EQ(cfg.port, kTestHttpPort);
  }

  // --sim-pose-topic is rejected whenever the final mode is not synthetic.
  const std::vector<std::vector<const char*>> non_synthetic_topic_cases = {
      {"vision_server", "--live", "--sim-pose-topic", "/Robot/SimPose"},
      {"vision_server", "--sim-pose-topic", "/Robot/SimPose", "--live"},
      {"vision_server", "--camera", "/dev/video0", "--sim-pose-topic",
       "/Robot/SimPose"},
      {"vision_server", "--replay", "/tmp/rec", "--sim-pose-topic",
       "/Robot/SimPose"},
      {"vision_server", "--demo", "--sim-pose-topic", "/Robot/SimPose",
       "--replay", "/tmp/rec"},
  };
  for (const auto& args : non_synthetic_topic_cases) {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec(args, &cfg, &err), CliParseStatus::kError);
    EXPECT_NE(err.find("--sim-pose-topic"), std::string::npos) << "err=" << err;
    EXPECT_TRUE(cfg.nt4_config.sim_robot_pose_topic.empty());
  }

  // Empty, whitespace-only, leading/trailing-whitespace, control-character, and
  // missing --sim-pose-topic values fail closed.
  const std::vector<std::vector<const char*>> bad_topic_cases = {
      {"vision_server", "--sim", "--sim-pose-topic"},
      {"vision_server", "--sim", "--sim-pose-topic", ""},
      {"vision_server", "--sim", "--sim-pose-topic", " "},
      {"vision_server", "--sim", "--sim-pose-topic", "   \t\n  "},
      {"vision_server", "--sim", "--sim-pose-topic", " /vision/sim/robot_pose"},
      {"vision_server", "--sim", "--sim-pose-topic", "/vision/sim/robot_pose "},
      {"vision_server", "--sim", "--sim-pose-topic", "/vision/sim\npose"},
      {"vision_server", "--sim", "--sim-pose-topic", "--demo-cameras", "2"},
  };
  for (const auto& args : bad_topic_cases) {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec(args, &cfg, &err), CliParseStatus::kError);
    EXPECT_NE(err.find("--sim-pose-topic"), std::string::npos) << "err=" << err;
    EXPECT_TRUE(cfg.nt4_config.sim_robot_pose_topic.empty());
  }
}

TEST(CliArgsTest, UseImuAndNoImuFlagsAndConflict) {
  // Default: IMU prior is disabled and not CLI-overridden.
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server"}, &cfg, &err), CliParseStatus::kOk);
    EXPECT_FALSE(cfg.nt4_config.use_imu_prior);
    EXPECT_FALSE(cfg.nt4_use_imu_override);
  }
  // --use-imu opts in and marks CLI override.
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--use-imu"}, &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_TRUE(cfg.nt4_config.use_imu_prior);
    EXPECT_TRUE(cfg.nt4_use_imu_override);
  }
  // --no-imu disables and marks CLI override (overrides persisted config).
  {
    ServerConfig cfg;
    cfg.nt4_config.use_imu_prior = true;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--no-imu"}, &cfg, &err),
              CliParseStatus::kOk)
        << err;
    EXPECT_FALSE(cfg.nt4_config.use_imu_prior);
    EXPECT_TRUE(cfg.nt4_use_imu_override);
  }
  // Conflicting --use-imu + --no-imu fails closed.
  {
    ServerConfig cfg;
    std::string err;
    EXPECT_EQ(ParseVec({"vision_server", "--use-imu", "--no-imu"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_NE(err.find("--use-imu"), std::string::npos) << err;
    EXPECT_NE(err.find("--no-imu"), std::string::npos) << err;
  }
  const std::string usage = FormatServerUsage();
  EXPECT_NE(usage.find("--use-imu"), std::string::npos);
  EXPECT_NE(usage.find("--no-imu"), std::string::npos);
}

TEST(CliArgsTest, RejectsInvalidNtHostNonHexSha256AndOrphanReplayLoop) {
  std::string err;

  // Invalid --nt-host (whitespace / control chars) fails closed.
  for (const char* bad_host : {"bad host", "10.0.0.2\r\n", "\t127.0.0.1"}) {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--nt-host", bad_host}, &cfg, &err),
              CliParseStatus::kError)
        << "host=" << bad_host;
  }

  // Invalid --binary-sha256 (empty, non-hex, or > 128 chars) fails closed.
  const std::string too_long_hex(129, 'a');
  for (const std::string& bad_sha :
       {std::string(""), std::string("not-hex-xyz!"),
        std::string("dead beef"), too_long_hex}) {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--binary-sha256", bad_sha.c_str()},
                       &cfg, &err),
              CliParseStatus::kError)
        << "sha=" << bad_sha;
  }

  // --replay-loop without active --replay fails closed.
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--replay-loop"}, &cfg, &err),
              CliParseStatus::kError);
    EXPECT_NE(err.find("--replay-loop"), std::string::npos) << err;
  }
  {
    ServerConfig cfg;
    EXPECT_EQ(ParseVec({"vision_server", "--replay", "/tmp/rec",
                        "--replay-loop", "--live"},
                       &cfg, &err),
              CliParseStatus::kError);
    EXPECT_NE(err.find("--replay-loop"), std::string::npos) << err;
  }
}

TEST(CliArgsTest, ErrorLeavesExistingConfigUnmodified) {
  ServerConfig cfg;
  cfg.port = kTestHttpPort;
  cfg.demo_mode = false;
  cfg.bundle_id = "existing-bundle";

  std::string err;
  EXPECT_EQ(
      ParseVec({"vision_server", "--demo", "--port", "5809", "--bogus"}, &cfg,
               &err, "new-env-bundle"),
      CliParseStatus::kError);
  EXPECT_EQ(cfg.port, kTestHttpPort);
  EXPECT_FALSE(cfg.demo_mode);
  EXPECT_EQ(cfg.bundle_id, "existing-bundle");
}

}  // namespace
}  // namespace vision::server
