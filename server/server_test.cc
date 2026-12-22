#include <arpa/inet.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <nlohmann/json.hpp>
#include <numbers>
#include <random>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "adapters/networktables/nt4_wire.hpp"
#include "core/ml_backend.hpp"
#include "core/model_catalog.hpp"
#include "core/pipeline_stage.hpp"
#include "core/sha256.hpp"
#include "core/slam_mapper.hpp"
#include "server/catalog_downloader.hpp"
#include "server/field_mesh_store.hpp"
#include "server/fusion_engine.hpp"
#include "server/jpeg_encoder.hpp"
#include "server/macos_hostname.hpp"
#include "server/model_store.hpp"
#include "server/stream_utils.hpp"
#include "server/vision_server.hpp"

namespace vision::server {
namespace {

// Prevent test client/mock sockets from aborting shards with SIGPIPE on macOS
// when the server intentionally closes a connection early (e.g. 400/413/close).
const bool kIgnoreSigpipe = []() {
#ifdef SIGPIPE
  std::signal(SIGPIPE, SIG_IGN);
#endif
  return true;
}();

// Process-unique temp root (preferring Bazel's TEST_TMPDIR) so parallel
// --runs_per_test shards never collide on shared temp subdirectories.
std::filesystem::path TestTempBaseDir() {
  static const std::filesystem::path kBase = []() {
    const char* td = std::getenv("TEST_TMPDIR");
    std::filesystem::path root = (td && *td != '\0')
                                     ? std::filesystem::path(td)
                                     : std::filesystem::temp_directory_path();
    const auto p = root / ("theia_srv_test_" + std::to_string(::getpid()) +
                           "_" + std::to_string(vision::steady_now_ns()));
    std::error_code ec;
    std::filesystem::create_directories(p, ec);
    return p;
  }();
  return kBase;
}

struct HttpResponse {
  int status{0};
  std::string headers;
  std::string body;
};

HttpResponse DoHttp(uint16_t port, const std::string& method,
                    const std::string& path, const std::string& body = "",
                    const std::string& extra_headers = "") {
  HttpResponse res;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return res;
  timeval tv{.tv_sec = 3, .tv_usec = 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return res;
  }

  std::string req =
      method + " " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n";
  if (!extra_headers.empty()) {
    req += extra_headers;
  }
  if (method == "POST") {
    req += "Content-Type: application/json\r\nContent-Length: " +
           std::to_string(body.size()) + "\r\n";
  }
  req += "\r\n" + body;
  size_t sent = 0;
  while (sent < req.size()) {
    const ssize_t n = ::send(fd, req.data() + sent, req.size() - sent, 0);
    if (n > 0) {
      sent += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    ::close(fd);
    return res;
  }

  std::string raw;
  char buf[8192];
  for (;;) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n > 0) {
      raw.append(buf, static_cast<size_t>(n));
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    break;
  }
  ::close(fd);

  const auto sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) return res;
  res.headers = raw.substr(0, sep);
  res.body = raw.substr(sep + 4);
  const auto sp1 = res.headers.find(' ');
  if (sp1 != std::string::npos) {
    try {
      res.status = std::stoi(res.headers.substr(sp1 + 1, 3));
    } catch (...) {
    }
  }
  return res;
}

const nlohmann::json* FindCameraJson(const nlohmann::json& snap,
                                     const std::string& key) {
  if (!snap.contains("cameras") || !snap["cameras"].is_array()) return nullptr;
  for (const auto& c : snap["cameras"]) {
    if (c.value("stable_key", "") == key) return &c;
  }
  return nullptr;
}

TEST(StreamUtilsTest, AdaptiveJpegQualitySettlesBelowCapAndRecovers) {
  constexpr double kCapKbps = 5000.0;
  constexpr int kMaxQuality = 72;
  constexpr int kMinQuality = 25;
  constexpr int64_t kStepNs = 500LL * vision::kNsPerMs;
  AdaptiveJpegQuality q(kCapKbps, kMaxQuality, kMinQuality);
  int64_t now_ns = kStepNs;
  int limit = q.Update(0.0, now_ns);
  EXPECT_EQ(limit, 0);

  // Bitrate proportional to quality; uncapped demand is 20% over the cap.
  const auto kbps = [&] {
    return kCapKbps * 1.2 * (limit == 0 ? kMaxQuality : limit) / kMaxQuality;
  };
  for (int i = 0; i < 20; ++i) limit = q.Update(kbps(), now_ns += kStepNs);
  EXPECT_LE(kbps(), kCapKbps * 0.76);
  EXPECT_GE(kbps(), kCapKbps * 0.55);
  const int settled = limit;
  limit = q.Update(kbps(), now_ns += kStepNs);
  EXPECT_EQ(limit, settled) << "quality oscillates at steady state";

  // Overwhelming demand stops at the floor; idle restores configured quality.
  for (int i = 0; i < 20; ++i) limit = q.Update(50000.0, now_ns += kStepNs);
  EXPECT_EQ(limit, kMinQuality);
  for (int i = 0; i < 40; ++i) limit = q.Update(100.0, now_ns += kStepNs);
  EXPECT_EQ(limit, 0);

  // Degenerate/invalid constructor bounds and non-finite inputs stay safe.
  AdaptiveJpegQuality disabled(0.0, kMaxQuality, kMinQuality);
  EXPECT_EQ(disabled.Update(10000.0, now_ns += kStepNs), 0);
  AdaptiveJpegQuality inverted(200.0, 20, 40);
  EXPECT_EQ(inverted.Update(std::numeric_limits<double>::quiet_NaN(),
                            now_ns += kStepNs),
            0);
}

TEST(StreamUtilsTest, JpegEncodeVis2DownsampleUrlDecodeAndTrueBitrate) {
  // Build a realistic 640x360 synthetic grayscale pattern with edges + gradients
  std::vector<uint8_t> src(640 * 360);
  for (uint32_t y = 0; y < 360; ++y) {
    for (uint32_t x = 0; x < 640; ++x) {
      src[y * 640 + x] = static_cast<uint8_t>(
          (((x / 40) ^ (y / 40)) & 1) ? 210 : (50 + (y * 120) / 360));
    }
  }

  std::vector<uint8_t> jpeg_hi, jpeg_lo;
  ASSERT_TRUE(EncodeGray8Jpeg(src.data(), 640, 360, 85, jpeg_hi));
  ASSERT_TRUE(EncodeGray8Jpeg(src.data(), 640, 360, 25, jpeg_lo));
  ASSERT_GE(jpeg_hi.size(), 100u);
  EXPECT_EQ(jpeg_hi[0], 0xFFu);
  EXPECT_EQ(jpeg_hi[1], 0xD8u);
  EXPECT_EQ(jpeg_hi[jpeg_hi.size() - 2], 0xFFu);
  EXPECT_EQ(jpeg_hi[jpeg_hi.size() - 1], 0xD9u);
  // Real JPEG compression must be dramatically smaller than raw 230,400 bytes
  EXPECT_LT(jpeg_hi.size(), src.size() / 6);
  EXPECT_LT(jpeg_lo.size(), jpeg_hi.size());

  std::vector<uint8_t> dst;
  DownsampleGray8(src.data(), 640, 360, 320, 180, dst);
  ASSERT_EQ(dst.size(), 320u * 180u);

  const std::string meta = R"({"stable_key":"usb-1","is_thumb":true,"is_jpeg":true})";
  auto pkt = EncodeVis2Packet(kVis2FlagThumb | kVis2FlagJpeg, 320, 180, meta,
                              jpeg_lo.data(), jpeg_lo.size());
  ASSERT_EQ(pkt.size(), kVis2HeaderBytes + meta.size() + jpeg_lo.size());
  uint32_t magic = 0, flags = 0, w = 0, h = 0, jlen = 0, plen = 0;
  std::memcpy(&magic, pkt.data() + 0, 4);
  std::memcpy(&flags, pkt.data() + 4, 4);
  std::memcpy(&w, pkt.data() + 8, 4);
  std::memcpy(&h, pkt.data() + 12, 4);
  std::memcpy(&jlen, pkt.data() + 16, 4);
  std::memcpy(&plen, pkt.data() + 20, 4);
  EXPECT_EQ(magic, kVis2Magic);
  EXPECT_EQ(flags, kVis2FlagThumb | kVis2FlagJpeg);
  EXPECT_EQ(w, 320u);
  EXPECT_EQ(h, 180u);
  EXPECT_EQ(jlen, meta.size());
  EXPECT_EQ(plen, jpeg_lo.size());

  EXPECT_EQ(UrlDecode("usb%3A1%2F2%20cam"), "usb:1/2 cam");
  EXPECT_EQ(UrlDecodePath("usb+cam%201%2B2"), "usb+cam 1+2");
  EXPECT_EQ(UrlDecodeQuery("usb+cam%201%2B2"), "usb cam 1+2");
  {
    std::string ck, cs;
    ASSERT_TRUE(ParseCameraRoutePath("/api/cameras/usb+cam%2B1/config", ck, cs));
    EXPECT_EQ(ck, "usb+cam+1");
    EXPECT_EQ(cs, "/config");
  }

  // True wire byte bitrate measurement (no artificial scaling)
  RollingBitrateTracker bt(2'000'000'000LL);
  bt.RecordBytes(1'000'000'000LL, 5000);
  bt.RecordBytes(1'500'000'000LL, 5000);
  bt.RecordBytes(2'000'000'000LL, 5000);
  // 15,000 bytes over 1.0s = 120 kbps
  EXPECT_NEAR(bt.EstimateKbps(2'000'000'000LL), 120.0, 10.0);
}

TEST(PathResolutionTest, ResolvesRelativePathsForBazelRun) {
  const auto root =
      TestTempBaseDir() / "vision_path_resolve_test";
  std::filesystem::remove_all(root);
  const auto bwd = root / "invocation_dir";
  const auto bws = root / "workspace_dir";
  std::filesystem::create_directories(bwd / "sub_web");
  std::filesystem::create_directories(bws / "web" / "dist");
  {
    std::ofstream(bwd / "sub_web" / "index.html") << "<html>inv</html>";
    std::ofstream(bws / "web" / "dist" / "index.html") << "<html>ws</html>";
  }

  auto save_env = [](const char* k) -> std::optional<std::string> {
    if (const char* v = std::getenv(k)) return std::string(v);
    return std::nullopt;
  };
  auto restore_env = [](const char* k, const std::optional<std::string>& v) {
    if (v.has_value()) {
      ::setenv(k, v->c_str(), 1);
    } else {
      ::unsetenv(k);
    }
  };
  const auto orig_bwd = save_env("BUILD_WORKING_DIRECTORY");
  const auto orig_bws = save_env("BUILD_WORKSPACE_DIRECTORY");
  ::setenv("BUILD_WORKING_DIRECTORY", bwd.string().c_str(), 1);
  ::setenv("BUILD_WORKSPACE_DIRECTORY", bws.string().c_str(), 1);

  EXPECT_EQ(ResolveInputPath("sub_web", "index.html"),
            std::filesystem::weakly_canonical(bwd / "sub_web"));
  EXPECT_EQ(ResolveInputPath("web/dist", "index.html"),
            std::filesystem::weakly_canonical(bws / "web" / "dist"));
  EXPECT_EQ(ResolveOutputPath("cfg.json"), bwd / "cfg.json");
  EXPECT_EQ(ResolveOutputPath("/tmp/abs_cfg.json"),
            std::filesystem::path("/tmp/abs_cfg.json"));

  restore_env("BUILD_WORKING_DIRECTORY", orig_bwd);
  restore_env("BUILD_WORKSPACE_DIRECTORY", orig_bws);
  std::filesystem::remove_all(root);
}

TEST(FusionEngineTest, MultiCamFusionDisagreementAndExclusions) {
  FieldLayout empty_layout;

  PerCameraFusionInput default_in;
  EXPECT_FALSE(default_in.extrinsics.has_value());
  EXPECT_FALSE(HasValidExtrinsics(default_in.extrinsics));

  auto make_cam = [](const std::string& key, const std::string& name, double x,
                     double y, double yaw, bool cal = true, double age = 10.0) {
    PerCameraFusionInput in;
    in.stable_key = key;
    in.name = name;
    in.enabled = true;
    in.calibrated_for_resolution = cal;
    in.extrinsics = CameraExtrinsics{};
    in.frame_age_ms = age;
    in.capture_time_ns = 1'000'000'000LL;
    in.pose_trust = cal ? "multi_tag" : "uncalibrated";
    in.result.pose.valid = true;
    in.result.pose.tag_count = 2;
    in.result.pose.pose_2d = Pose2d{x, y, yaw};
    in.result.pose.pose_3d = Pose3d::FromSE3(MakeFieldRobotPose(x, y, yaw));
    in.result.pose.x_std_m = 0.04;
    in.result.pose.y_std_m = 0.04;
    in.result.pose.yaw_std_rad = 0.02;
    return in;
  };

  std::vector<PerCameraFusionInput> agreeing = {
      make_cam("k1", "front-left", 3.00, 4.00, 0.10, true, 10.0),
      make_cam("k2", "front-right", 3.02, 4.01, 0.11, true, 14.0),
      make_cam("k3", "rear-left", 8.00, 1.00, 1.50, false, 10.0),
  };
  auto f_ok =
      ComputeMultiCameraFusion(agreeing, empty_layout, 0.25, 8.0, nullptr);
  ASSERT_TRUE(f_ok.valid);
  EXPECT_FALSE(f_ok.disagreement_alert);
  EXPECT_EQ(f_ok.contributing_cameras.size(), 2u);
  EXPECT_NEAR(f_ok.pose_2d.x_m, 3.01, 0.02);
  EXPECT_NEAR(f_ok.pose_2d.y_m, 4.005, 0.02);
  EXPECT_EQ(f_ok.per_camera_poses[2].exclude_reason, "uncalibrated_resolution");

  std::vector<PerCameraFusionInput> disagree = {
      make_cam("k1", "front-left", 3.00, 4.00, 0.00),
      make_cam("k2", "front-right", 3.60, 4.00, 0.35),
  };
  auto f_bad =
      ComputeMultiCameraFusion(disagree, empty_layout, 0.25, 8.0, nullptr);
  EXPECT_FALSE(f_bad.valid);
  EXPECT_TRUE(f_bad.disagreement_alert);
  EXPECT_GT(f_bad.max_disagreement_m, 0.5);
  EXPECT_GT(f_bad.max_disagreement_deg, 15.0);

  // Exclude high_ambiguity unconditionally and exclude stale/lagging frames
  // outside the 50 ms inter-camera sync window.
  std::vector<PerCameraFusionInput> mixed = {
      make_cam("k1", "front-left", 3.00, 4.00, 0.10, true, 10.0),
      make_cam("k2", "front-right", 9.00, 1.00, 2.00, true, 15.0),
      make_cam("k3", "rear-left", 7.00, 2.00, 1.00, true, 140.0),
  };
  mixed[1].pose_trust = "high_ambiguity";
  mixed[1].result.pose.ambiguity_ratio = 0.18;
  mixed[0].capture_time_ns = 1'000'000'000LL;
  mixed[1].capture_time_ns = 1'000'000'000LL;
  mixed[2].capture_time_ns = 870'000'000LL;  // 130 ms older -> outside 50 ms window
  auto f_mixed =
      ComputeMultiCameraFusion(mixed, empty_layout, 0.25, 8.0, nullptr);
  ASSERT_TRUE(f_mixed.valid);
  EXPECT_EQ(f_mixed.contributing_cameras.size(), 1u);
  EXPECT_EQ(f_mixed.contributing_cameras[0], "front-left");
  EXPECT_EQ(f_mixed.per_camera_poses[1].exclude_reason, "high_ambiguity");
  EXPECT_EQ(f_mixed.per_camera_poses[2].exclude_reason, "timestamp_spread");

  // Exclude invalid_extrinsics unconditionally.
  std::vector<PerCameraFusionInput> bad_ext = {
      make_cam("k1", "front-left", 3.00, 4.00, 0.10, true, 10.0),
      make_cam("k2", "front-right", 3.01, 4.01, 0.11, true, 10.0),
  };
  bad_ext[1].extrinsics = std::nullopt;
  auto f_ext =
      ComputeMultiCameraFusion(bad_ext, empty_layout, 0.25, 8.0, nullptr);
  ASSERT_TRUE(f_ext.valid);
  EXPECT_EQ(f_ext.contributing_cameras.size(), 1u);
  EXPECT_EQ(f_ext.per_camera_poses[1].exclude_reason, "invalid_extrinsics");
  EXPECT_FALSE(f_ext.per_camera_poses[1].valid);

  // Frame-period-scaled sync window: 15 FPS -> 66.67 ms period -> 100 ms window
  // allows 80 ms spread when frame_period_ms is provided, while explicit
  // 50 ms default without frame_period_ms excludes 80 ms spread.
  std::vector<PerCameraFusionInput> period_cams = {
      make_cam("k1", "front-left", 3.00, 4.00, 0.10, true, 10.0),
      make_cam("k2", "front-right", 3.01, 4.01, 0.11, true, 10.0),
  };
  period_cams[0].capture_time_ns = 1'000'000'000LL;
  period_cams[1].capture_time_ns = 920'000'000LL;  // 80 ms spread
  auto f_no_period =
      ComputeMultiCameraFusion(period_cams, empty_layout, 0.25, 8.0, nullptr);
  ASSERT_TRUE(f_no_period.valid);
  EXPECT_EQ(f_no_period.per_camera_poses[1].exclude_reason, "timestamp_spread");
  period_cams[0].frame_period_ms = 1000.0 / 15.0;
  period_cams[1].frame_period_ms = 1000.0 / 15.0;
  auto f_with_period =
      ComputeMultiCameraFusion(period_cams, empty_layout, 0.25, 8.0, nullptr);
  ASSERT_TRUE(f_with_period.valid);
  EXPECT_EQ(f_with_period.contributing_cameras.size(), 2u);
  // ClockSync aligns with EffectiveSyncSpreadMs(50.0, 66.67) == 100.0 ms so
  // an 80 ms spread accepted by 15 FPS fusion does not emit a false warning!
  auto cs_with_period =
      ComputeClockSync(period_cams, true, "host_monotonic");
  EXPECT_TRUE(cs_with_period.warning.empty());

  // Weighted-mean timestamp & spread covariance inflation on separated cameras:
  // cam0 has tighter stddevs (0.02 m) at t=1.060s; cam1 has looser stddevs
  // (0.06 m) at t=1.000s (spread = 60 ms, weights ~ 1/0.02^2 : 1/0.06^2 = 9:1).
  std::vector<PerCameraFusionInput> weighted_cams = {
      make_cam("k1", "front-left", 3.00, 4.00, 0.10, true, 10.0),
      make_cam("k2", "front-right", 3.02, 4.01, 0.11, true, 10.0),
  };
  weighted_cams[0].capture_time_ns = 1'060'000'000LL;
  weighted_cams[0].result.pose.x_std_m = 0.02;
  weighted_cams[0].result.pose.y_std_m = 0.02;
  weighted_cams[0].result.pose.yaw_std_rad = 0.02;
  weighted_cams[0].frame_period_ms = 1000.0 / 15.0;
  weighted_cams[1].capture_time_ns = 1'000'000'000LL;
  weighted_cams[1].result.pose.x_std_m = 0.06;
  weighted_cams[1].result.pose.y_std_m = 0.06;
  weighted_cams[1].result.pose.yaw_std_rad = 0.06;
  weighted_cams[1].frame_period_ms = 1000.0 / 15.0;

  auto f_weighted =
      ComputeMultiCameraFusion(weighted_cams, empty_layout, 0.25, 8.0, nullptr);
  ASSERT_TRUE(f_weighted.valid);
  // Weighted mean = 1.000s + 0.9 * 60 ms = 1.054s (NOT newest 1.060s!).
  EXPECT_EQ(f_weighted.timestamp_ns, 1'054'000'000LL);
  // Zero-spread baseline stddevs vs 60 ms spread-inflated stddevs:
  weighted_cams[1].capture_time_ns = 1'060'000'000LL;
  auto f_sync =
      ComputeMultiCameraFusion(weighted_cams, empty_layout, 0.25, 8.0, nullptr);
  ASSERT_TRUE(f_sync.valid);
  EXPECT_GT(f_weighted.x_std_m, f_sync.x_std_m + 0.05);
  EXPECT_GT(f_weighted.y_std_m, f_sync.y_std_m + 0.05);
  EXPECT_GT(f_weighted.yaw_std_rad, f_sync.yaw_std_rad + 0.05);
  // EffectiveSyncSpreadMs caps slow-camera auto-widening at 100 ms unless
  // max_sync_spread_ms itself is explicitly widened.
  weighted_cams[1].frame_period_ms = 250.0;  // 4 FPS -> 1.5*250 = 375 ms raw
  weighted_cams[0].frame_period_ms = 250.0;
  weighted_cams[1].capture_time_ns = 940'000'000LL;  // 120 ms spread > 100 ms cap
  auto f_capped =
      ComputeMultiCameraFusion(weighted_cams, empty_layout, 0.25, 8.0, nullptr);
  ASSERT_TRUE(f_capped.valid);
  EXPECT_EQ(f_capped.per_camera_poses[1].exclude_reason, "timestamp_spread");
  auto cs_capped =
      ComputeClockSync(weighted_cams, true, "host_monotonic");
  EXPECT_FALSE(cs_capped.warning.empty());

  disagree[0].capture_time_ns = 1'000'000'000LL;
  disagree[1].capture_time_ns = 1'003'500'000LL;
  auto cs = ComputeClockSync(disagree, true, "host_monotonic");
  EXPECT_TRUE(cs.shared_clock);
  EXPECT_NEAR(cs.spread_ms, 3.5, 0.05);
  EXPECT_TRUE(cs.warning.empty());
}

TEST(VisionServerTest, MultiCamJpegVis2PersistenceHotplugAndFaults) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_prod_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  std::atomic<int64_t> fake_now_ns{1'000'000'000LL};
  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;  // ephemeral
  cfg.demo_mode = true;
  cfg.demo_camera_count = 2;
  cfg.fps = 15.0;
  cfg.record_dir = tmp_root / "recordings";
  cfg.config_path = tmp_root / "vision_config.json";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;
  cfg.clock_fn = [&fake_now_ns]() {
    return fake_now_ns.load(std::memory_order_acquire);
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  ASSERT_GT(port, 0u);

  nlohmann::json state;
  for (int i = 0; i < 200; ++i) {
    auto r = DoHttp(port, "GET", "/api/state");
    ASSERT_EQ(r.status, 200);
    state = nlohmann::json::parse(r.body);
    size_t processed_cams = 0;
    for (const auto& c : state["cameras"]) {
      if (c["frames_processed"].get<uint64_t>() >= 1u) ++processed_cams;
    }
    if (state["fusion"]["valid"].get<bool>() &&
        state["fusion"]["contributing_cameras"].size() >= 2u &&
        !state["cameras"].empty() &&
        processed_cams == state["cameras"].size()) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
  }

  ASSERT_EQ(state["cameras"].size(), 2u);
  EXPECT_TRUE(state["demo_mode"].get<bool>());
  ASSERT_TRUE(state.contains("sim_mode"));
  EXPECT_FALSE(state.at("sim_mode").get<bool>());
  EXPECT_FALSE(state.contains("demo_objects_enabled"));
  for (const auto& cam : state["cameras"]) {
    ASSERT_FALSE(cam["latest_result"].is_null());
    ASSERT_TRUE(cam["latest_result"]["objects"].is_array());
    EXPECT_TRUE(cam["latest_result"]["objects"].empty());
  }
  {
    auto legacy_resp = DoHttp(port, "GET", "/api/status");
    ASSERT_EQ(legacy_resp.status, 200);
    const auto legacy = nlohmann::json::parse(legacy_resp.body);
    EXPECT_FALSE(legacy.contains("demo_objects_enabled"));
  }
  EXPECT_FALSE(state["match_lock"].get<bool>());
  EXPECT_FALSE(state["unsaved_changes"].get<bool>());
  EXPECT_TRUE(state["fusion"]["valid"].get<bool>());
  EXPECT_GE(state["fusion"]["contributing_cameras"].size(), 2u);
  EXPECT_FALSE(state["fusion"]["disagreement_alert"].get<bool>());
  EXPECT_TRUE(state["clock_sync"]["shared_clock"].get<bool>());
  EXPECT_GT(state["system_health"]["os_uptime_s"].get<double>(), 0.0);
  EXPECT_TRUE(state["nt4"].contains("clock_synced"));
  EXPECT_FALSE(state["nt4"]["publish_detections_json"].get<bool>());
  EXPECT_TRUE(state["recording"].contains("dir"));
  EXPECT_GT(state["recording"]["max_bytes"].get<uint64_t>(), 0u);

  const std::string key0 = state["cameras"][0]["stable_key"].get<std::string>();
  const std::string key1 = state["cameras"][1]["stable_key"].get<std::string>();
  EXPECT_EQ(key0, "usb-macmini-port1");
  EXPECT_EQ(key1, "usb-macmini-port2");
  EXPECT_FALSE(state["cameras"][0]["supported_modes"].empty());
  EXPECT_FALSE(state["cameras"][0]["persisted_offline"].get<bool>());
  EXPECT_TRUE(state["cameras"][0]["stream"]["enabled"].get<bool>());
  ASSERT_TRUE(state["cameras"][0]["capabilities"].contains("min_exposure_ms"));
  ASSERT_TRUE(state["cameras"][0]["capabilities"].contains("max_exposure_ms"));
  ASSERT_TRUE(state["cameras"][0]["capabilities"].contains("min_gain"));
  ASSERT_TRUE(state["cameras"][0]["capabilities"].contains("max_gain"));
  EXPECT_GT(state["cameras"][0]["capabilities"]["min_exposure_ms"].get<double>(), 0.0);
  EXPECT_GT(state["cameras"][0]["capabilities"]["max_exposure_ms"].get<double>(),
            state["cameras"][0]["capabilities"]["min_exposure_ms"].get<double>());
  EXPECT_GE(state["cameras"][0]["capabilities"]["max_gain"].get<double>(),
            state["cameras"][0]["capabilities"]["min_gain"].get<double>());

  // 1. Frame BMP + Snapshot + Recordings list + DELETE recording (423 when locked, 200 unlocked)
  auto bmp_resp = DoHttp(port, "GET", "/api/cameras/" + key0 + "/frame.bmp");
  EXPECT_EQ(bmp_resp.status, 200);
  EXPECT_GT(bmp_resp.body.size(), 1000u);

  auto snap_resp = DoHttp(port, "POST", "/api/cameras/" + key0 + "/snapshot", "{}");
  ASSERT_EQ(snap_resp.status, 200);
  auto recs_resp = DoHttp(port, "GET", "/api/recordings");
  ASSERT_EQ(recs_resp.status, 200);
  auto recs_json = nlohmann::json::parse(recs_resp.body);
  ASSERT_GE(recs_json.size(), 1u);
  const std::string rec_id = recs_json[0]["id"].get<std::string>();

  // 2. Rescan endpoint & DELETE live camera returns 409 Conflict
  EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/rescan", "{}").status, 200);
  EXPECT_EQ(DoHttp(port, "DELETE", "/api/cameras/" + key0).status, 409);

  // 3. Identify pulse (URL-encoded key) + enable/disable without unplugging
  auto id_resp =
      DoHttp(port, "POST", "/api/cameras/usb%2Dmacmini%2Dport1/identify", "{}");
  ASSERT_EQ(id_resp.status, 200);
  EXPECT_TRUE((*FindCameraJson(nlohmann::json::parse(id_resp.body), key0))
                  ["identify_active"]
                      .get<bool>());

  auto dis_resp = DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
                         R"({"enabled":false})");
  ASSERT_EQ(dis_resp.status, 200);
  EXPECT_EQ((*FindCameraJson(nlohmann::json::parse(dis_resp.body), key0))
                ["status"]
                    .get<std::string>(),
            "disabled");
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
                   R"({"enabled":true})")
                .status,
            200);

  // 4. Copy-from calibration safeguard
  const std::string copy_refuse_body =
      R"({"source_key":")" + key0 +
      R"(","copy_detector":true,"copy_stream":false,"copy_controls":false,"copy_calibration":true,"confirm_calibration_warning":false})";
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/" + key1 + "/copy-from", copy_refuse_body)
          .status,
      400);
  const std::string copy_ok_body =
      R"({"source_key":")" + key0 +
      R"(","copy_detector":true,"copy_stream":true,"copy_controls":false,"copy_calibration":true,"confirm_calibration_warning":true})";
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/" + key1 + "/copy-from", copy_ok_body)
          .status,
      200);

  // 5. Config mutation -> save -> export -> import
  auto mod_resp = DoHttp(
      port, "POST", "/api/cameras/" + key0 + "/config",
      R"({"name":"intake-left","stream":{"enabled":true,"max_fps":18,"scale":0.5,"quality":75}})");
  ASSERT_EQ(mod_resp.status, 200);
  EXPECT_TRUE(nlohmann::json::parse(mod_resp.body)["unsaved_changes"].get<bool>());

  auto save_resp = DoHttp(port, "POST", "/api/config/save", "{}");
  ASSERT_EQ(save_resp.status, 200);
  EXPECT_FALSE(
      nlohmann::json::parse(save_resp.body)["unsaved_changes"].get<bool>());

  auto exp_resp = DoHttp(port, "GET", "/api/config/export");
  ASSERT_EQ(exp_resp.status, 200);
  const std::string exported_json = exp_resp.body;

  // 6. AprilGrid Guided Calibration endpoints: start with board_spec -> capture -> solve -> cancel
  const std::string cal_start_body =
      R"({"board_type":"aprilgrid","cols":5,"rows":4,"tag_size_m":0.08,"tag_spacing_ratio":0.25,"first_tag_id":0,"distortion_model":"brown_conrady"})";
  auto cstart = DoHttp(port, "POST",
                       "/api/cameras/" + key0 + "/calibrate/start",
                       cal_start_body);
  ASSERT_EQ(cstart.status, 200);
  auto cstart_json = nlohmann::json::parse(cstart.body);
  const auto* cs_cam = FindCameraJson(cstart_json, key0);
  ASSERT_NE(cs_cam, nullptr);
  EXPECT_EQ((*cs_cam)["calibration_session"]["board_spec"]["board_type"]
                .get<std::string>(),
            "aprilgrid");
  EXPECT_EQ((*cs_cam)["calibration_session"]["board_spec"]["cols"].get<int>(), 5);
  EXPECT_TRUE(
      (*cs_cam)["calibration_session"].contains("live_board_detected"));

  nlohmann::json cal_snap;
  for (int i = 0; i < 12; ++i) {
    auto cap = DoHttp(port, "POST",
                      "/api/cameras/" + key0 + "/calibrate/capture", "{}");
    ASSERT_EQ(cap.status, 200);
    cal_snap = nlohmann::json::parse(cap.body);
  }
  const auto* cal_cam = FindCameraJson(cal_snap, key0);
  ASSERT_NE(cal_cam, nullptr);
  EXPECT_TRUE((*cal_cam)["calibration_session"]["ready_to_solve"].get<bool>());

  auto solve_resp =
      DoHttp(port, "POST", "/api/cameras/" + key0 + "/calibrate/solve", "{}");
  ASSERT_EQ(solve_resp.status, 200);
  auto solve_json = nlohmann::json::parse(solve_resp.body);
  const auto* solved_cam = FindCameraJson(solve_json, key0);
  ASSERT_NE(solved_cam, nullptr);
  ASSERT_TRUE((*solved_cam)["calibrations"].contains("1280x720"));
  EXPECT_LT(
      (*solved_cam)["calibrations"]["1280x720"]["reproj_error_px"].get<double>(),
      0.8);
  ASSERT_TRUE(
      (*solved_cam)["calibration_session"].contains("per_view_errors_px"));
  EXPECT_FALSE(
      (*solved_cam)["calibration_session"]["per_view_errors_px"].empty());

  // 7. Match Lock returns HTTP 423 Locked on ALL mutating endpoints (including sim/fault & DELETE recording!)
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
          .status,
      200);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/" + key0 + "/config", R"({"name":"x"})")
          .status,
      423);
  EXPECT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 423);
  EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/rescan", "{}").status, 423);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/" + key0 + "/snapshot", "{}").status,
      423);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/sim/fault", R"({"scenario":"unplug"})").status,
      423);
  EXPECT_EQ(DoHttp(port, "DELETE", "/api/recordings/" + rec_id).status, 423);
  EXPECT_EQ(DoHttp(port, "POST", "/api/nt4", R"({"team_number":1234})").status,
            423);
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})")
          .status,
      200);
  // Delete recording now succeeds when unlocked!
  EXPECT_EQ(DoHttp(port, "DELETE", "/api/recordings/" + rec_id).status, 200);

  // 8. Real JPEG VIS2 WebSocket streaming & true wire bandwidth check (< 4 Mbps FMS cap!)
  {
    const int ws_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_GE(ws_fd, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ASSERT_EQ(::connect(ws_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
              0);
    const std::string ws_req =
        "GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
        "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n";
    ::send(ws_fd, ws_req.data(), ws_req.size(), 0);

    timeval tv{.tv_sec = 2, .tv_usec = 0};
    ::setsockopt(ws_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    std::vector<uint8_t> raw;
    uint8_t tmp[65536];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
      ssize_t n = ::recv(ws_fd, tmp, sizeof(tmp), 0);
      ASSERT_GT(n, 0);
      raw.insert(raw.end(), tmp, tmp + n);
      std::string s(raw.begin(), raw.end());
      hdr_end = s.find("\r\n\r\n");
    }
    raw.erase(raw.begin(),
              raw.begin() + static_cast<std::ptrdiff_t>(hdr_end + 4));

    auto read_next_vis2 = [&](uint32_t& flags_out, uint32_t& w_out,
                              uint32_t& h_out, nlohmann::json& meta_out,
                              std::vector<uint8_t>& payload_out) -> bool {
      for (int tries = 0; tries < 80; ++tries) {
        nt4::WsFrame wf;
        while (nt4::TryDecodeWsFrame(raw, wf)) {
          if (wf.opcode == nt4::WsOpcode::kBinary &&
              wf.payload.size() >= kVis2HeaderBytes) {
            uint32_t magic = 0, jlen = 0, plen = 0;
            std::memcpy(&magic, wf.payload.data() + 0, 4);
            std::memcpy(&flags_out, wf.payload.data() + 4, 4);
            std::memcpy(&w_out, wf.payload.data() + 8, 4);
            std::memcpy(&h_out, wf.payload.data() + 12, 4);
            std::memcpy(&jlen, wf.payload.data() + 16, 4);
            std::memcpy(&plen, wf.payload.data() + 20, 4);
            EXPECT_EQ(magic, kVis2Magic);
            EXPECT_EQ(wf.payload.size(), kVis2HeaderBytes + jlen + plen);
            meta_out = nlohmann::json::parse(
                wf.payload.data() + kVis2HeaderBytes,
                wf.payload.data() + kVis2HeaderBytes + jlen);
            payload_out.assign(wf.payload.data() + kVis2HeaderBytes + jlen,
                               wf.payload.data() + kVis2HeaderBytes + jlen + plen);
            return true;
          }
        }
        fake_now_ns.fetch_add(100'000'000LL, std::memory_order_acq_rel);
        ssize_t n = ::recv(ws_fd, tmp, sizeof(tmp), 0);
        if (n <= 0) {
          if (n < 0 &&
              (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
            continue;
          }
          return false;
        }
        raw.insert(raw.end(), tmp, tmp + n);
      }
      return false;
    };

    // Overview thumbnails must be REAL JPEG (VIS2_FLAG_THUMB | VIS2_FLAG_JPEG, SOI 0xFF 0xD8)
    uint32_t fl = 0, w = 0, h = 0;
    nlohmann::json meta;
    std::vector<uint8_t> img_payload;
    ASSERT_TRUE(read_next_vis2(fl, w, h, meta, img_payload));
    EXPECT_NE(fl & kVis2FlagThumb, 0u);
    EXPECT_NE(fl & kVis2FlagJpeg, 0u);
    EXPECT_EQ(w, 320u);
    EXPECT_EQ(h, 180u);
    ASSERT_GT(img_payload.size(), 100u);
    EXPECT_EQ(img_payload[0], 0xFFu);
    EXPECT_EQ(img_payload[1], 0xD8u);
    EXPECT_LT(img_payload.size(), 25000u);  // Much smaller than raw 57,600 B!

    // Switch to detail view selecting key0 -> primary JPEG (640x360, is_thumb=0, is_jpeg=1)
    const std::string ctrl =
        R"({"select_camera":")" + key0 + R"(","view":"detail"})";
    auto ctrl_ws = nt4::EncodeWsFrame(
        nt4::WsOpcode::kText, reinterpret_cast<const uint8_t*>(ctrl.data()),
        ctrl.size(), /*masked=*/true);
    ::send(ws_fd, ctrl_ws.data(), ctrl_ws.size(), 0);

    bool saw_primary_jpeg = false;
    bool saw_thumb_other = false;
    for (int k = 0; k < 80 && !(saw_primary_jpeg && saw_thumb_other); ++k) {
      ASSERT_TRUE(read_next_vis2(fl, w, h, meta, img_payload));
      const std::string sk = meta["stable_key"].get<std::string>();
      if (sk == key0 && (fl & kVis2FlagThumb) == 0u &&
          (fl & kVis2FlagJpeg) != 0u && w == 640u && h == 360u) {
        EXPECT_EQ(img_payload[0], 0xFFu);
        EXPECT_EQ(img_payload[1], 0xD8u);
        EXPECT_LT(img_payload.size(), 60000u);  // Much smaller than raw 230,400 B!
        saw_primary_jpeg = true;
      } else if (sk != key0 && (fl & kVis2FlagThumb) != 0u &&
                 (fl & kVis2FlagJpeg) != 0u && w == 320u) {
        saw_thumb_other = true;
      }
    }
    EXPECT_TRUE(saw_primary_jpeg);
    EXPECT_TRUE(saw_thumb_other);

    // True wire bitrate must be > 0 and genuinely well under the 4000 kbps FMS cap!
    auto bw_json = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    const double bw_kbps = bw_json["bandwidth_kbps"].get<double>();
    EXPECT_GT(bw_kbps, 0.0);
    EXPECT_LT(bw_kbps, 2500.0);

    // Pause stream on key0 -> estimated_bitrate_kbps drops to 0.0!
    auto pause_resp = DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
                             R"({"stream":{"enabled":false}})");
    ASSERT_EQ(pause_resp.status, 200);
    EXPECT_DOUBLE_EQ((*FindCameraJson(nlohmann::json::parse(pause_resp.body),
                                      key0))["estimated_bitrate_kbps"]
                         .get<double>(),
                     0.0);
    // Both map views must keep receiving poses when camera zero has no video.
    for (const std::string view : {"field", "match"}) {
      const auto request = nlohmann::json{{"view", view}}.dump();
      const auto frame = nt4::EncodeWsFrame(
          nt4::WsOpcode::kText,
          reinterpret_cast<const uint8_t*>(request.data()), request.size(),
          /*masked=*/true);
      ASSERT_EQ(::send(ws_fd, frame.data(), frame.size(), 0),
                static_cast<ssize_t>(frame.size()));
      int updates = 0;
      for (int attempt = 0; attempt < 12 && updates < 2; ++attempt) {
        fake_now_ns.fetch_add(500'000'000LL, std::memory_order_acq_rel);
        const ssize_t n = ::recv(ws_fd, tmp, sizeof(tmp), 0);
        ASSERT_GT(n, 0);
        raw.insert(raw.end(), tmp, tmp + n);
        nt4::WsFrame wf;
        while (nt4::TryDecodeWsFrame(raw, wf)) {
          if (wf.opcode != nt4::WsOpcode::kText) continue;
          const auto msg = nlohmann::json::parse(wf.payload);
          if (msg.value("type", "") != "fusion") continue;
          EXPECT_TRUE(msg.at("fusion").at("valid").is_boolean());
          EXPECT_GE(msg.at("age_ms").get<double>(), 0.0);
          ++updates;
        }
      }
      EXPECT_GE(updates, 2) << view;
    }

    ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
                     R"({"stream":{"enabled":true}})")
                  .status,
              200);

    // Clean RFC 6455 Close handshake
    const uint8_t close_code[2] = {0x03u, 0xE8u};
    auto close_ws = nt4::EncodeWsFrame(nt4::WsOpcode::kClose, close_code, 2,
                                       /*masked=*/true);
    ::send(ws_fd, close_ws.data(), close_ws.size(), 0);
    bool got_close_reply = false;
    for (int tries = 0; tries < 30 && !got_close_reply; ++tries) {
      nt4::WsFrame wf;
      while (nt4::TryDecodeWsFrame(raw, wf)) {
        if (wf.opcode == nt4::WsOpcode::kClose) {
          got_close_reply = true;
          break;
        }
      }
      if (got_close_reply) break;
      ssize_t n = ::recv(ws_fd, tmp, sizeof(tmp), 0);
      if (n <= 0) break;
      raw.insert(raw.end(), tmp, tmp + n);
    }
    EXPECT_TRUE(got_close_reply);
    ::close(ws_fd);
  }

  // 9. Fault injection scenarios in demo mode
  auto trigger_fault = [&](const std::string& scenario,
                           const std::string& cam = "") -> nlohmann::json {
    nlohmann::json body = {{"scenario", scenario}};
    if (!cam.empty()) body["camera_key"] = cam;
    auto r = DoHttp(port, "POST", "/api/sim/fault", body.dump());
    EXPECT_EQ(r.status, 200) << "scenario=" << scenario << " body=" << r.body;
    return nlohmann::json::parse(r.body);
  };

  EXPECT_EQ((*FindCameraJson(trigger_fault("unplug", key0), key0))["os_fault"]
                .get<std::string>(),
            "bus_dropped");
  EXPECT_TRUE((*FindCameraJson(trigger_fault("swap_ports"), key0))["port_swapped"]
                  .get<bool>());
  EXPECT_TRUE((*FindCameraJson(trigger_fault("half_fps", key0), key0))
                  ["fps_degraded"]
                      .get<bool>());
  EXPECT_TRUE((*FindCameraJson(trigger_fault("ignore_exposure", key0), key0))
                  ["exposure_ignored"]
                      .get<bool>());
  EXPECT_EQ(
      (*FindCameraJson(trigger_fault("permission_denied", key0), key0))["os_fault"]
          .get<std::string>(),
      "permission_denied");
  EXPECT_EQ(
      (*FindCameraJson(trigger_fault("device_in_use", key0), key0))["os_fault"]
          .get<std::string>(),
      "device_in_use");
  EXPECT_FALSE(trigger_fault("robot_offline")["nt4"]["connected"].get<bool>());
  EXPECT_EQ(trigger_fault("wrong_team")["nt4"]["resolved_address"].get<std::string>(),
            "10.99.99.2:5810");
  EXPECT_FALSE((*FindCameraJson(trigger_fault("no_calibration", key0), key0))
                   ["calibrated_for_resolution"]
                       .get<bool>());
  EXPECT_TRUE(trigger_fault("reboot_mid_match")["system_health"]["rebooted_recently"]
                  .get<bool>());
  EXPECT_EQ(trigger_fault("none")["active_fault_scenario"].get<std::string>(),
            "none");

  // 10. Persisted offline camera preservation across restart + DELETE offline camera
  {
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
    srv.Stop();

    // Inject an additional offline camera entry into persisted config.json
    VisionConfig vc;
    std::string err;
    ASSERT_TRUE(LoadFromFile(cfg.config_path, &vc, &err)) << err;
    CameraConfigEntry offline_cam;
    offline_cam.stable_key = "usb-offline-cam9";
    offline_cam.name = "shooter-rear";
    offline_cam.usb_port = "USB-C Port 9";
    offline_cam.enabled = true;
    offline_cam.requested_mode = CameraMode{1280, 720, 60.0, PixelFormat::kGray8};
    offline_cam.extrinsics =
        CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.45, 0.0, -5.0, 0.0);
    CalibrationRecord rec;
    rec.camera_model = gpu_apriltags::CameraModel::make_pinhole(
        700.0, 700.0, 640.0, 360.0, 1280, 720);
    rec.reproj_error_px = 0.22;
    rec.quality_label = "Good";
    rec.timestamp_iso = CurrentUtcIso8601();
    offline_cam.calibrations["1280x720"] = rec;
    vc.cameras["usb-offline-cam9"] = offline_cam;
    ASSERT_TRUE(SaveToFile(cfg.config_path, vc, &err)) << err;

    ServerConfig cfg2 = cfg;
    cfg2.load_persisted_config = true;
    VisionServer srv2(cfg2);
    ASSERT_TRUE(srv2.Start());
    const uint16_t port2 = srv2.bound_port();

    auto r2 = DoHttp(port2, "GET", "/api/state");
    ASSERT_EQ(r2.status, 200);
    auto j2 = nlohmann::json::parse(r2.body);
    const auto* off = FindCameraJson(j2, "usb-offline-cam9");
    ASSERT_NE(off, nullptr);
    EXPECT_TRUE((*off)["persisted_offline"].get<bool>());
    EXPECT_EQ((*off)["status"].get<std::string>(), "disconnected");
    EXPECT_EQ((*off)["os_fault"].get<std::string>(), "bus_dropped");
    EXPECT_TRUE((*off)["calibrations"].contains("1280x720"));

    // Save MUST preserve offline camera's calibration on disk!
    ASSERT_EQ(DoHttp(port2, "POST", "/api/config/save", "{}").status, 200);
    VisionConfig reloaded;
    ASSERT_TRUE(LoadFromFile(cfg.config_path, &reloaded, &err)) << err;
    ASSERT_TRUE(reloaded.cameras.count("usb-offline-cam9") == 1);
    EXPECT_TRUE(reloaded.cameras["usb-offline-cam9"].calibrations.count("1280x720") == 1);

    // DELETE offline camera blocked under Match Lock (423), allowed when unlocked (200)
    ASSERT_EQ(
        DoHttp(port2, "POST", "/api/config/match-lock", R"({"locked":true})")
            .status,
        200);
    EXPECT_EQ(DoHttp(port2, "DELETE", "/api/cameras/usb-offline-cam9").status, 423);
    ASSERT_EQ(
        DoHttp(port2, "POST", "/api/config/match-lock", R"({"locked":false})")
            .status,
        200);
    auto del_ok = DoHttp(port2, "DELETE", "/api/cameras/usb-offline-cam9");
    ASSERT_EQ(del_ok.status, 200);
    EXPECT_EQ(FindCameraJson(nlohmann::json::parse(del_ok.body),
                             "usb-offline-cam9"),
              nullptr);
    srv2.Stop();
  }

  // 11. Verify /api/sim/fault returns 403 Forbidden in --live mode!
  {
    ServerConfig live_cfg;
    live_cfg.bind_address = "127.0.0.1";
    live_cfg.port = 0;
    live_cfg.demo_mode = false;
    live_cfg.camera_device = "nonexistent_device_for_test";
    live_cfg.config_path = tmp_root / "live_cfg.json";
    live_cfg.record_dir = tmp_root / "live_rec";
    live_cfg.load_persisted_config = false;
    live_cfg.nt4_config.enabled = false;
    VisionServer live_srv(live_cfg);
    ASSERT_TRUE(live_srv.Start());
    EXPECT_EQ(DoHttp(live_srv.bound_port(), "POST", "/api/sim/fault",
                     R"({"scenario":"unplug"})")
                  .status,
              403);
    live_srv.Stop();
  }

  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest, HttpWsSecurityPersistenceValidationAndSlowClients) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_hardening_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root / "web");
  std::filesystem::create_directories(tmp_root / "web-old");
  {
    std::ofstream(tmp_root / "web" / "index.html") << "<html>ok</html>";
    std::ofstream(tmp_root / "web-old" / "secret.txt") << "secret-old";
    std::ofstream(tmp_root / "outside.txt") << "outside-secret";
    std::error_code sym_ec;
    std::filesystem::create_symlink(tmp_root / "outside.txt",
                                    tmp_root / "web" / "escape.txt", sym_ec);
  }

  // 1. Corrupt config file on startup -> renamed to .corrupt.*, error surfaced,
  //    unsaved_changes = true.
  const auto cfg_path = tmp_root / "vision_config.json";
  { std::ofstream(cfg_path) << "{corrupt json"; }

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.web_dir = tmp_root / "web";
  cfg.record_dir = tmp_root / "recordings";
  cfg.config_path = cfg_path;
  cfg.load_persisted_config = true;
  cfg.nt4_config.enabled = false;
  cfg.bundle_id = "20261208-test-bundle";
  cfg.binary_sha256 = "deadbeef1234";

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  ASSERT_GT(port, 0u);

  auto st_resp = DoHttp(port, "GET", "/api/state");
  ASSERT_EQ(st_resp.status, 200);
  // No wildcard Access-Control-Allow-Origin: *
  EXPECT_EQ(st_resp.headers.find("Access-Control-Allow-Origin: *"),
            std::string::npos);
  const auto st_json = nlohmann::json::parse(st_resp.body);
  EXPECT_EQ(st_json["bundle_id"].get<std::string>(), "20261208-test-bundle");
  EXPECT_EQ(st_json["binary_sha256"].get<std::string>(), "deadbeef1234");
  EXPECT_TRUE(st_json.contains("config_load_error"));
  EXPECT_TRUE(st_json["unsaved_changes"].get<bool>());
  // Default demo detector is DenseAprilTag3 + AutoTileFilter
  ASSERT_EQ(st_json["cameras"].size(), 1u);
  const std::string key0 = st_json["cameras"][0]["stable_key"].get<std::string>();
  EXPECT_EQ(st_json["cameras"][0]["detector"]["gpu_pipeline_mode"], "dense");
  EXPECT_EQ(st_json["cameras"][0]["detector"]["gpu_roi_mode"], "auto_tile");

  bool found_corrupt_backup = false;
  for (const auto& entry : std::filesystem::directory_iterator(tmp_root)) {
    if (entry.path().filename().string().find("vision_config.json.corrupt.") ==
        0) {
      found_corrupt_backup = true;
    }
  }
  EXPECT_TRUE(found_corrupt_backup);

  // 2. Static path traversal checks (404, never serving outside web_dir!)
  EXPECT_EQ(DoHttp(port, "GET", "//etc/passwd").status, 404);
  EXPECT_EQ(DoHttp(port, "GET", "/../outside.txt").status, 404);
  EXPECT_EQ(DoHttp(port, "GET", "/%2e%2e/outside.txt").status, 404);
  EXPECT_EQ(DoHttp(port, "GET", "/../web-old/secret.txt").status, 404);
  EXPECT_EQ(DoHttp(port, "GET", "/escape.txt").status, 404);
  auto ok_web = DoHttp(port, "GET", "/index.html");
  EXPECT_EQ(ok_web.status, 200);
  EXPECT_EQ(ok_web.body, "<html>ok</html>");

  // 3. Invalid UTF-8 & malformed JSON return 400 JSON without aborting server
  auto utf8_resp = DoHttp(port, "GET", "/api/cameras/%FF");
  EXPECT_EQ(utf8_resp.status, 400);
  auto bad_json_resp =
      DoHttp(port, "POST", "/api/cameras/" + key0 + "/config", "{bad-json");
  EXPECT_EQ(bad_json_resp.status, 400);

  // 4. Cross-origin Origin rejected with 403 on mutating routes & WS upgrade;
  //    same-origin and Origin-less requests allowed.
  EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
                   R"({"name":"evil"})", "Origin: https://evil.com\r\n")
                .status,
            403);
  EXPECT_EQ(DoHttp(port, "GET", "/ws", "",
                   "Origin: https://evil.com\r\nUpgrade: websocket\r\n"
                   "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                   "Sec-WebSocket-Version: 13\r\n")
                .status,
            403);
  EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
                   R"({"name":"same-orig","latency_offset_ms":12.5})",
                   "Origin: http://localhost\r\n")
                .status,
            200);
  auto after_lat = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  EXPECT_DOUBLE_EQ(after_lat["cameras"][0]["latency_offset_ms"].get<double>(),
                   12.5);

  // 5. REST validation parity & calibration guards
  EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
                   R"({"distortion_model":"pinhole"})")
                .status,
            400);
  EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
                   R"({"controls":{"exposure_ms":-5.0}})")
                .status,
            400);
  // Start calibration -> requested_mode change returns 409 Conflict!
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/cameras/" + key0 + "/calibrate/start", "{}")
          .status,
      200);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
             R"({"requested_mode":{"width":640,"height":480,"fps":60.0}})")
          .status,
      409);
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/cameras/" + key0 + "/calibrate/cancel", "{}")
          .status,
      200);

  // 6. 33 slow clients holding incomplete HTTP requests MUST NOT block /api/state
  std::vector<int> slow_fds;
  for (int i = 0; i < 33; ++i) {
    const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_GE(sfd, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0) {
      const char partial[] = "GET /api/state HTTP/1.1\r\nHost: localhost\r\n";
      ::send(sfd, partial, sizeof(partial) - 1, 0);
      slow_fds.push_back(sfd);
    } else {
      ::close(sfd);
    }
  }
  const auto t0 = std::chrono::steady_clock::now();
  auto fast_state = DoHttp(port, "GET", "/api/state");
  const auto dt_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                         std::chrono::steady_clock::now() - t0)
                         .count();
  EXPECT_EQ(fast_state.status, 200);
  EXPECT_LT(dt_ms, 800);
  for (int sfd : slow_fds) ::close(sfd);

  // 7. WebSocket 500 ms JSON heartbeat (even with stream paused) + malformed
  //    overflow frame closes only the offending client cleanly
  {
    ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
                     R"({"stream":{"enabled":false}})")
                  .status,
              200);
    auto open_ws = [&]() -> std::pair<int, std::vector<uint8_t>> {
      const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
      EXPECT_GE(fd, 0);
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons(port);
      addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      EXPECT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
                0);
      const std::string ws_req =
          "GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
          "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
          "Sec-WebSocket-Version: 13\r\n\r\n";
      ::send(fd, ws_req.data(), ws_req.size(), 0);
      timeval tv{.tv_sec = 2, .tv_usec = 0};
      ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      std::vector<uint8_t> raw;
      uint8_t tmp[8192];
      size_t hdr_end = std::string::npos;
      while (hdr_end == std::string::npos) {
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
        EXPECT_GT(n, 0);
        if (n <= 0) break;
        raw.insert(raw.end(), tmp, tmp + n);
        hdr_end = std::string(raw.begin(), raw.end()).find("\r\n\r\n");
      }
      if (hdr_end != std::string::npos) {
        raw.erase(raw.begin(),
                  raw.begin() + static_cast<std::ptrdiff_t>(hdr_end + 4));
      }
      return {fd, std::move(raw)};
    };

    auto [bad_ws_fd, bad_raw] = open_ws();
    ASSERT_GE(bad_ws_fd, 0);
    // Send malformed 2^64-14 masked WS length header -> server must close
    // the offending client cleanly (Close frame + EOF) without aborting!
    const uint8_t overflow_ws[14] = {0x82u, 0xFFu, 0xFFu, 0xFFu, 0xFFu,
                                     0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xF2u,
                                     0x01u, 0x02u, 0x03u, 0x04u};
    ::send(bad_ws_fd, overflow_ws, sizeof(overflow_ws), 0);
    bool bad_closed = false;
    uint8_t tmp[8192];
    for (int tries = 0; tries < 25; ++tries) {
      ssize_t n = ::recv(bad_ws_fd, tmp, sizeof(tmp), 0);
      if (n == 0) {
        bad_closed = true;
        break;
      }
      if (n < 0) break;
      bad_raw.insert(bad_raw.end(), tmp, tmp + n);
      nt4::WsFrame wf;
      while (nt4::TryDecodeWsFrame(bad_raw, wf)) {
        if (wf.opcode == nt4::WsOpcode::kClose) {
          bad_closed = true;
        }
      }
      if (bad_closed) break;
    }
    EXPECT_TRUE(bad_closed);
    ::close(bad_ws_fd);

    // Valid WS client continues receiving 500 ms JSON heartbeats normally.
    auto [ws_fd, raw] = open_ws();
    ASSERT_GE(ws_fd, 0);
    bool saw_heartbeat = false;
    for (int tries = 0; tries < 25 && !saw_heartbeat; ++tries) {
      nt4::WsFrame wf;
      while (nt4::TryDecodeWsFrame(raw, wf)) {
        if (wf.opcode == nt4::WsOpcode::kText) {
          const auto msg =
              nlohmann::json::parse(wf.payload.begin(), wf.payload.end());
          if (msg.value("type", "") == "heartbeat" &&
              msg.contains("timestamp_ms")) {
            saw_heartbeat = true;
            break;
          }
        }
      }
      if (saw_heartbeat) break;
      ssize_t n = ::recv(ws_fd, tmp, sizeof(tmp), 0);
      if (n <= 0) break;
      raw.insert(raw.end(), tmp, tmp + n);
    }
    EXPECT_TRUE(saw_heartbeat);
    ::close(ws_fd);
  }

  // 8. Custom layout persists across restart + CLI NT4 overrides persisted NT4
  {
    const std::string custom_layout_json = R"({
      "name": "Custom Test Field",
      "field": {"length": 16.54, "width": 8.07},
      "tags": [
        {"ID": 99, "pose": {"translation": {"x": 5.0, "y": 4.0, "z": 1.0}, "rotation": {"quaternion": {"W": 0.0, "X": 0.0, "Y": 0.0, "Z": 1.0}}}}
      ]
    })";
    auto lay_resp =
        DoHttp(port, "POST", "/api/layout",
               nlohmann::json({{"json", custom_layout_json}}).dump());
    ASSERT_EQ(lay_resp.status, 200);
    ASSERT_EQ(DoHttp(port, "POST", "/api/nt4", R"({"team_number":1234,"server_host":""})").status, 200);
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
    srv.Stop();

    // Restart with explicit CLI team override -> must override persisted 1234,
    // and custom layout must reload from <config_dir>/custom_layout.json!
    ServerConfig cfg2 = cfg;
    cfg2.nt4_config.team_number = 5687;
    cfg2.nt4_config.server_host.clear();
    cfg2.nt4_team_override = true;
    VisionServer srv2(cfg2);
    ASSERT_TRUE(srv2.Start());
    const auto st2 =
        nlohmann::json::parse(DoHttp(srv2.bound_port(), "GET", "/api/state").body);
    EXPECT_EQ(st2["nt4"]["team_number"].get<int>(), 5687);
    ASSERT_EQ(st2["field"]["tags"].size(), 1u);
    EXPECT_EQ(st2["field"]["tags"][0]["id"].get<int>(), 99);
    EXPECT_FALSE(st2.contains("config_load_error"));
    srv2.Stop();
  }

  // 9. --live mode with missing layout does NOT fall back to 2026 or demo layout
  {
    ServerConfig live_cfg;
    live_cfg.bind_address = "127.0.0.1";
    live_cfg.port = 0;
    live_cfg.demo_mode = false;
    live_cfg.camera_device = "nonexistent_device_for_test";
    live_cfg.field_layout_path = (tmp_root / "missing_layout.json").string();
    live_cfg.config_path = tmp_root / "live_cfg.json";
    live_cfg.record_dir = tmp_root / "live_rec";
    live_cfg.load_persisted_config = false;
    live_cfg.nt4_config.enabled = false;
    VisionServer live_srv(live_cfg);
    ASSERT_TRUE(live_srv.Start());
    const auto lst = nlohmann::json::parse(
        DoHttp(live_srv.bound_port(), "GET", "/api/state").body);
    EXPECT_TRUE(lst.contains("layout_load_error"));
    EXPECT_TRUE(lst["field"]["tags"].empty());
    EXPECT_FALSE(lst["fusion"]["valid"].get<bool>());
    live_srv.Stop();
  }

  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest, SlowStalledHttpReaderDuringStopUnblocksCleanly) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_stop_uaf_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 1920;
  cfg.height = 1080;
  cfg.fps = 30.0;
  cfg.http_send_buf_bytes = 4096;
  cfg.record_dir = tmp_root / "rec";
  cfg.config_path = tmp_root / "cfg.json";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  std::string key0;
  for (int i = 0; i < 120; ++i) {
    auto r = DoHttp(port, "GET", "/api/state");
    if (r.status == 200) {
      auto j = nlohmann::json::parse(r.body);
      if (!j["cameras"].empty() &&
          j["cameras"][0]["frames_processed"].get<uint64_t>() >= 1u) {
        key0 = j["cameras"][0]["stable_key"].get<std::string>();
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  ASSERT_FALSE(key0.empty());

  // Open multiple stalled /frame.bmp readers with tiny SO_RCVBUF (and 4 KB
  // server SO_SNDBUF) that never drain the socket so worker threads genuinely
  // block inside SendAllFd (whose timeout is 5000 ms) until Stop() calls
  // ::shutdown(cfd, SHUT_RDWR).
  std::vector<int> stalled_fds;
  for (int i = 0; i < 4; ++i) {
    const int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_GE(sfd, 0);
    int small_rcv = 1024;
    ::setsockopt(sfd, SOL_SOCKET, SO_RCVBUF, &small_rcv, sizeof(small_rcv));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ASSERT_EQ(::connect(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
              0);
    const std::string req = "GET /api/cameras/" + key0 +
                            "/frame.bmp HTTP/1.1\r\nHost: localhost\r\n\r\n";
    ASSERT_GT(::send(sfd, req.data(), req.size(), 0), 0);
    stalled_fds.push_back(sfd);
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(100));

  const auto t0 = std::chrono::steady_clock::now();
  srv.Stop();
  const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - t0)
                           .count();
  EXPECT_LT(stop_ms, 1500);

  for (int sfd : stalled_fds) ::close(sfd);
  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest, RunningExecutableSha256AndHostAndMatchLockGuards) {
  // 1. RFC 6234 SHA-256 test vectors
  EXPECT_EQ(
      Sha256Hex(nullptr, 0),
      "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  const uint8_t abc[] = {'a', 'b', 'c'};
  EXPECT_EQ(
      Sha256Hex(abc, sizeof(abc)),
      "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

  const std::string exe_sha = ComputeRunningExecutableSha256();
  ASSERT_EQ(exe_sha.size(), 64u);
  for (unsigned char c : exe_sha) {
    EXPECT_TRUE((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f'));
  }

  const auto tmp_root =
      TestTempBaseDir() / "vision_server_sec_guards_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);
  const auto token_file = tmp_root / "unlock.token";
  { std::ofstream(token_file) << "  super-secret-token-42 \n"; }

  const char* prev_env = std::getenv("VISION_BINARY_SHA256");
  std::optional<std::string> orig_sha_env =
      prev_env ? std::optional<std::string>(prev_env) : std::nullopt;
  ::setenv("VISION_BINARY_SHA256", "forged-env-sha256", 1);

  std::atomic<bool> treat_peer_as_loopback{true};
  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.record_dir = tmp_root / "rec";
  cfg.config_path = tmp_root / "cfg.json";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;
  cfg.unlock_token_file = token_file;
  cfg.peer_is_loopback = [&](int) { return treat_peer_as_loopback.load(); };

  {
    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    auto st_r = DoHttp(port, "GET", "/api/state");
    ASSERT_EQ(st_r.status, 200);
    auto st = nlohmann::json::parse(st_r.body);
    // Must report real executable SHA-256, ignoring VISION_BINARY_SHA256 env var!
    EXPECT_EQ(st["binary_sha256"].get<std::string>(), exe_sha);
    EXPECT_NE(st["binary_sha256"].get<std::string>(), "forged-env-sha256");
    EXPECT_TRUE(st["match_lock_unlock_requires_token"].get<bool>());
    ASSERT_TRUE(st["config_warnings"].is_array());
    EXPECT_TRUE(st["config_warnings"].empty());

    // Helper sending custom Host + Origin headers over raw TCP socket
    auto do_custom_host = [&](const std::string& method,
                              const std::string& path,
                              const std::string& host_hdr,
                              const std::string& extra_hdrs,
                              const std::string& body = "") -> HttpResponse {
      HttpResponse res;
      const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
      if (fd < 0) return res;
      timeval tv{.tv_sec = 2, .tv_usec = 0};
      ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons(port);
      addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) !=
          0) {
        ::close(fd);
        return res;
      }
      std::string req = method + " " + path + " HTTP/1.1\r\nHost: " +
                        host_hdr + "\r\nConnection: close\r\n" + extra_hdrs;
      if (method == "POST") {
        req += "Content-Type: application/json\r\nContent-Length: " +
               std::to_string(body.size()) + "\r\n";
      }
      req += "\r\n" + body;
      ::send(fd, req.data(), req.size(), 0);
      std::string raw;
      char buf[4096];
      for (;;) {
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
      }
      ::close(fd);
      const auto sep = raw.find("\r\n\r\n");
      if (sep == std::string::npos) return res;
      res.headers = raw.substr(0, sep);
      res.body = raw.substr(sep + 4);
      const auto sp1 = res.headers.find(' ');
      if (sp1 != std::string::npos) {
        res.status = std::stoi(res.headers.substr(sp1 + 1, 3));
      }
      return res;
    };

    const std::string key0 =
        st["cameras"][0]["stable_key"].get<std::string>();

    // DNS-rebinding Host guard: matching evil Origin + evil Host MUST be 403!
    EXPECT_EQ(
        do_custom_host("POST", "/api/cameras/" + key0 + "/config",
                       "evil.example:5891",
                       "Origin: http://evil.example:5891\r\n",
                       R"({"name":"rebound"})")
            .status,
        403);
    EXPECT_EQ(
        do_custom_host("GET", "/ws", "evil.example:5891",
                       "Origin: http://evil.example:5891\r\n"
                       "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                       "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                       "Sec-WebSocket-Version: 13\r\n")
            .status,
        403);
    EXPECT_EQ(do_custom_host("GET", "/api/state", "evil.example:5891", "").status,
              403);
    // Valid Host literals (127.0.0.1:port, [::1]:port) succeed
    EXPECT_EQ(do_custom_host("GET", "/api/state",
                             "127.0.0.1:" + std::to_string(port), "")
                  .status,
              200);
    EXPECT_EQ(
        do_custom_host("GET", "/api/state", "[::1]:" + std::to_string(port), "")
            .status,
        200);

    // Match Lock auth guard (both lock and unlock) with configured token file:
    // Loopback lock and unlock succeed without token
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
            .status,
        200);
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})")
            .status,
        200);

    // Remote peer lock AND unlock require valid token
    treat_peer_as_loopback.store(false);
    auto r_lock_missing =
        DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})");
    EXPECT_EQ(r_lock_missing.status, 403);
    EXPECT_EQ(nlohmann::json::parse(r_lock_missing.body)["error"],
              "unlock_token_required");

    auto r_lock_wrong = DoHttp(port, "POST", "/api/config/match-lock",
                               R"({"locked":true,"unlock_token":"wrong"})");
    EXPECT_EQ(r_lock_wrong.status, 403);
    EXPECT_EQ(nlohmann::json::parse(r_lock_wrong.body)["error"],
              "invalid_unlock_token");

    // Valid token in X-Vision-Unlock-Token header locks from remote peer
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/match-lock",
                     R"({"locked":true})",
                     "X-Vision-Unlock-Token: super-secret-token-42\r\n")
                  .status,
              200);

    auto r_missing =
        DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})");
    EXPECT_EQ(r_missing.status, 403);
    EXPECT_EQ(nlohmann::json::parse(r_missing.body)["error"],
              "unlock_token_required");

    auto r_wrong = DoHttp(port, "POST", "/api/config/match-lock",
                          R"({"locked":false,"unlock_token":"wrong"})");
    EXPECT_EQ(r_wrong.status, 403);
    EXPECT_EQ(nlohmann::json::parse(r_wrong.body)["error"],
              "invalid_unlock_token");

    // Valid token in X-Vision-Unlock-Token header unlocks
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/match-lock",
                     R"({"locked":false})",
                     "X-Vision-Unlock-Token: super-secret-token-42\r\n")
                  .status,
              200);

    // Valid token in JSON body locks and unlocks from remote peer
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/config/match-lock",
               R"({"locked":true,"unlock_token":"super-secret-token-42"})")
            .status,
        200);
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/config/match-lock",
               R"({"locked":false,"unlock_token":"super-secret-token-42"})")
            .status,
        200);
    srv.Stop();
  }

  // Remote peer lock/unlock WITHOUT token file is always forbidden (no confirm
  // bypass!) while loopback lock/unlock remains permitted.
  {
    ServerConfig no_tok_cfg = cfg;
    no_tok_cfg.unlock_token_file.clear();
    treat_peer_as_loopback.store(false);
    VisionServer srv2(no_tok_cfg);
    ASSERT_TRUE(srv2.Start());
    const uint16_t p2 = srv2.bound_port();
    auto s2 = nlohmann::json::parse(DoHttp(p2, "GET", "/api/state").body);
    EXPECT_FALSE(s2["match_lock_unlock_requires_token"].get<bool>());

    auto r_lock_no_tok =
        DoHttp(p2, "POST", "/api/config/match-lock", R"({"locked":true})");
    EXPECT_EQ(r_lock_no_tok.status, 403);
    EXPECT_EQ(nlohmann::json::parse(r_lock_no_tok.body)["error"],
              "unlock_token_required");

    treat_peer_as_loopback.store(true);
    ASSERT_EQ(
        DoHttp(p2, "POST", "/api/config/match-lock", R"({"locked":true})")
            .status,
        200);
    treat_peer_as_loopback.store(false);
    auto r_noconf =
        DoHttp(p2, "POST", "/api/config/match-lock", R"({"locked":false})");
    EXPECT_EQ(r_noconf.status, 403);
    EXPECT_EQ(nlohmann::json::parse(r_noconf.body)["error"],
              "unlock_token_required");

    auto r_confirm_bypass = DoHttp(p2, "POST", "/api/config/match-lock",
                                   R"({"locked":false,"confirm":true})");
    EXPECT_EQ(r_confirm_bypass.status, 403);
    EXPECT_EQ(nlohmann::json::parse(r_confirm_bypass.body)["error"],
              "unlock_token_required");

    auto r_tok_ignored = DoHttp(p2, "POST", "/api/config/match-lock",
                                R"({"locked":false,"unlock_token":"anything"})");
    EXPECT_EQ(r_tok_ignored.status, 403);
    EXPECT_EQ(nlohmann::json::parse(r_tok_ignored.body)["error"],
              "unlock_token_required");

    treat_peer_as_loopback.store(true);
    ASSERT_EQ(
        DoHttp(p2, "POST", "/api/config/match-lock", R"({"locked":false})")
            .status,
        200);
    srv2.Stop();
  }

  if (orig_sha_env.has_value()) {
    ::setenv("VISION_BINARY_SHA256", orig_sha_env->c_str(), 1);
  } else {
    ::unsetenv("VISION_BINARY_SHA256");
  }
  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest, PartialConfigWarningsFailedExplicitLayoutAndCliNt4Overrides) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_partial_cfg_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  // 1. Write config with ONE out-of-range extrinsics field (x_m = 999.0),
  //    valid y_m = 0.25, valid calibration, and persisted NT4 settings.
  const auto cfg_path = tmp_root / "vision_config.json";
  nlohmann::json raw_cfg = {
      {"schema_version", 1},
      {"match_lock", false},
      {"nt4",
       {{"enabled", true},
        {"server_host", "10.12.34.2"},
        {"server_port", 5810},
        {"team_number", 1234}}},
      {"cameras",
       {{"usb-macmini-port1",
         {{"stable_key", "usb-macmini-port1"},
          {"name", "preserved-cam"},
          {"requested_mode", {{"width", 640}, {"height", 360}, {"fps", 15.0}}},
          {"extrinsics", {{"x_m", 999.0}, {"y_m", 0.25}, {"z_m", 0.5}}},
          {"calibrations",
           {{"640x360",
             {{"distortion_model", "pinhole"},
              {"width", 640},
              {"height", 360},
              {"fx", 350.0},
              {"fy", 350.0},
              {"cx", 320.0},
              {"cy", 180.0},
              {"reproj_error_px", 0.19}}},
            {"1280x720",
             {{"distortion_model", "pinhole"},
              {"width", 1280},
              {"height", 720},
              {"fx", 700.0},
              {"fy", 700.0},
              {"cx", 640.0},
              {"cy", 360.0},
              {"reproj_error_px", 0.19}}}}}}}}},
  };
  { std::ofstream(cfg_path) << raw_cfg.dump(2); }

  // CLI overrides for --nt-host, --nt-port, --nt-team, --no-nt
  {
    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = true;
    cfg.demo_camera_count = 1;
    cfg.width = 640;
    cfg.height = 360;
    cfg.fps = 15.0;
    cfg.config_path = cfg_path;
    cfg.record_dir = tmp_root / "rec1";
    cfg.load_persisted_config = true;
    cfg.nt4_config.enabled = false;  // --no-nt
    cfg.nt4_enabled_override = true;
    cfg.nt4_config.server_host = "10.77.88.2";
    cfg.nt4_host_override = true;
    cfg.nt4_config.server_port = 5819;
    cfg.nt4_port_override = true;

    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    nlohmann::json st;
    for (int i = 0; i < 80; ++i) {
      st = nlohmann::json::parse(
          DoHttp(srv.bound_port(), "GET", "/api/state").body);
      if (!st["cameras"].empty() &&
          st["cameras"][0]["frames_processed"].get<uint64_t>() >= 1u &&
          !st["fusion"]["per_camera_poses"].empty()) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }

    // Partial load kept valid fields, populated config_warnings, marked
    // extrinsics absent (null) with extrinsics_valid = false, and preserved
    // raw_invalid_extrinsics so no poses are published!
    EXPECT_FALSE(st.contains("config_load_error"));
    ASSERT_TRUE(st["config_warnings"].is_array());
    EXPECT_FALSE(st["config_warnings"].empty());
    EXPECT_EQ(st["cameras"][0]["name"].get<std::string>(), "preserved-cam");
    EXPECT_TRUE(st["cameras"][0]["extrinsics"].is_null());
    ASSERT_TRUE(st["cameras"][0].contains("raw_invalid_extrinsics"));
    EXPECT_DOUBLE_EQ(
        st["cameras"][0]["raw_invalid_extrinsics"]["x_m"].get<double>(), 999.0);
    EXPECT_DOUBLE_EQ(
        st["cameras"][0]["raw_invalid_extrinsics"]["y_m"].get<double>(), 0.25);
    EXPECT_FALSE(st["cameras"][0]["extrinsics_error"].get<std::string>().empty());
    EXPECT_FALSE(st["cameras"][0]["extrinsics_valid"].get<bool>());
    EXPECT_TRUE(st["cameras"][0]["calibrations"].contains("1280x720"));
    ASSERT_FALSE(st["cameras"][0]["latest_result"].is_null());
    EXPECT_FALSE(st["cameras"][0]["latest_result"]["pose"]["valid"].get<bool>());
    EXPECT_FALSE(st["fusion"]["valid"].get<bool>());
    ASSERT_FALSE(st["fusion"]["per_camera_poses"].empty());
    EXPECT_EQ(st["fusion"]["per_camera_poses"][0]["exclude_reason"],
              "invalid_extrinsics");

    // Partial mount edits while extrinsics_valid=false must be rejected on BOTH
    // /extrinsics and /config routes so default-substituted fields are never
    // silently promoted to valid.
    for (const auto& [route, payload] : std::vector<std::pair<std::string, std::string>>{
             {"/api/cameras/usb-macmini-port1/extrinsics", R"({"yaw_deg":5.0})"},
             {"/api/cameras/usb-macmini-port1/extrinsics", R"({})"},
             {"/api/cameras/usb-macmini-port1/config", R"({"extrinsics":{"yaw_deg":5.0}})"},
             {"/api/cameras/usb-macmini-port1/config", R"({"extrinsics":{}})"},
         }) {
      auto bad_patch = DoHttp(srv.bound_port(), "POST", route, payload);
      EXPECT_EQ(bad_patch.status, 400) << route << " " << payload;
      auto check_st = nlohmann::json::parse(
          DoHttp(srv.bound_port(), "GET", "/api/state").body);
      EXPECT_FALSE(check_st["cameras"][0]["extrinsics_valid"].get<bool>())
          << route << " " << payload;
    }

    // Saving valid finite extrinsics via /api/cameras/<key>/extrinsics sets
    // extrinsics_valid = true and re-enables pose solving & fusion!
    auto ext_resp = DoHttp(
        srv.bound_port(), "POST", "/api/cameras/usb-macmini-port1/extrinsics",
        R"({"x_m":0.25,"y_m":0.25,"z_m":0.48,"roll_deg":0.0,"pitch_deg":-8.0,"yaw_deg":0.0})");
    ASSERT_EQ(ext_resp.status, 200);
    auto ext_st = nlohmann::json::parse(ext_resp.body);
    EXPECT_TRUE(ext_st["cameras"][0]["extrinsics_valid"].get<bool>());
    // Wait on processed frames rather than a fixed 2 s wall-clock loop so
    // sanitizer CPU slowdowns on CI runners do not flake: require valid fusion
    // recovery within 10 processed frames after the mount POST.
    const uint64_t frames_at_repair =
        ext_st["cameras"][0]["frames_processed"].get<uint64_t>();
    const auto recovery_deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(15);
    bool recovered = false;
    uint64_t last_frames = frames_at_repair;
    std::string last_diag;
    while (std::chrono::steady_clock::now() < recovery_deadline) {
      auto r_st = nlohmann::json::parse(
          DoHttp(srv.bound_port(), "GET", "/api/state").body);
      last_frames = r_st["cameras"][0]["frames_processed"].get<uint64_t>();
      if (r_st["fusion"]["valid"].get<bool>()) {
        recovered = true;
        break;
      }
      if (!r_st["fusion"]["per_camera_poses"].empty()) {
        const auto& pc = r_st["fusion"]["per_camera_poses"][0];
        last_diag = "exclude=" + pc.value("exclude_reason", "") +
                    " age_ms=" + std::to_string(pc.value("frame_age_ms", -1.0));
      }
      if (last_frames >= frames_at_repair + 10u) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    EXPECT_TRUE(recovered)
        << "did not recover valid fusion within 10 processed frames (at_repair="
        << frames_at_repair << ", last=" << last_frames << ", " << last_diag
        << ")";

    // CLI NT4 overrides beat persisted NT4 settings
    EXPECT_FALSE(st["nt4"]["enabled"].get<bool>());
    EXPECT_EQ(st["nt4"]["server_host"].get<std::string>(), "10.77.88.2");
    EXPECT_EQ(st["nt4"]["server_port"].get<uint16_t>(), 5819u);
    srv.Stop();
  }

  // CLI --nt-team override beats persisted server_host
  {
    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = true;
    cfg.demo_camera_count = 1;
    cfg.config_path = cfg_path;
    cfg.record_dir = tmp_root / "rec2";
    cfg.load_persisted_config = true;
    cfg.nt4_config.team_number = 5687;
    cfg.nt4_config.server_host.clear();
    cfg.nt4_team_override = true;
    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const auto st =
        nlohmann::json::parse(DoHttp(srv.bound_port(), "GET", "/api/state").body);
    EXPECT_EQ(st["nt4"]["team_number"].get<int>(), 5687);
    EXPECT_EQ(st["nt4"]["resolved_address"].get<std::string>(), "10.56.87.2:5810");
    srv.Stop();
  }

  // 2. Explicit --layout missing file in demo mode MUST NOT fall back to 2026 or
  //    Demo Arena; layout stays empty and poses remain invalid!
  {
    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = true;
    cfg.demo_camera_count = 1;
    cfg.width = 640;
    cfg.height = 360;
    cfg.fps = 15.0;
    cfg.field_layout_path = (tmp_root / "nonexistent_layout.json").string();
    cfg.config_path = tmp_root / "cfg_bad_layout.json";
    cfg.record_dir = tmp_root / "rec3";
    cfg.load_persisted_config = false;
    cfg.nt4_config.enabled = false;

    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    nlohmann::json st;
    for (int i = 0; i < 40; ++i) {
      st = nlohmann::json::parse(
          DoHttp(srv.bound_port(), "GET", "/api/state").body);
      if (!st["cameras"].empty() &&
          st["cameras"][0]["frames_processed"].get<uint64_t>() >= 2u) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    EXPECT_TRUE(st.contains("layout_load_error"));
    EXPECT_TRUE(st["field"]["tags"].empty());
    EXPECT_FALSE(st["fusion"]["valid"].get<bool>());
    ASSERT_FALSE(st["cameras"].empty());
    EXPECT_GT(st["cameras"][0]["frames_processed"].get<uint64_t>(), 0u);
    ASSERT_FALSE(st["cameras"][0]["latest_result"].is_null());
    EXPECT_FALSE(st["cameras"][0]["latest_result"]["pose"]["valid"].get<bool>());
    srv.Stop();
  }

  std::filesystem::remove_all(tmp_root);
}

TEST(FusionEngineTest, ClockInjectionWindowAndPositionYawCovarianceInvariance) {
  auto build_shifted = [](double shift_x, double shift_y) {
    FieldLayout layout;
    layout.name = "Shifted Rig Wall";
    layout.length_m = 30.0;
    layout.width_m = 20.0;
    const auto R_wpi_at = WpilibTagFromAprilTagFrame();
    struct TagDef {
      int32_t id;
      double x, y, z;
    };
    const TagDef defs[3] = {
        {1, 4.5 + shift_x, 3.3 + shift_y, 0.90},
        {2, 4.5 + shift_x, 4.0 + shift_y, 1.05},
        {3, 4.5 + shift_x, 4.7 + shift_y, 0.90},
    };
    for (const auto& d : defs) {
      const auto T_wpi = MakeFieldRobotPose(d.x, d.y, 3.14159265358979323846, d.z);
      FieldTag ft;
      ft.id = d.id;
      ft.tag_size_m = 0.1651;
      ft.wpi_pose = Pose3d::FromSE3(T_wpi);
      ft.T_field_tag_at.R = gpu_apriltags::mat3_mul(T_wpi.R, R_wpi_at);
      ft.T_field_tag_at.t = T_wpi.t;
      layout.tags.push_back(ft);
      layout.solver_layout.add_tag(d.id, ft.T_field_tag_at, 0.1651);
    }

    const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
        760.0, 760.0, 640.0, 360.0, 1280, 720);
    const auto ext0 =
        CameraExtrinsics::FromXyzYprDeg(0.25, 0.18, 0.45, 5.0, -5.0, 0.0);
    const auto ext1 =
        CameraExtrinsics::FromXyzYprDeg(0.25, -0.18, 0.45, -5.0, -5.0, 0.0);
    const double rx = 1.8 + shift_x;
    const double ry = 4.0 + shift_y;
    const auto T_robot = MakeFieldRobotPose(rx, ry, 0.15, 0.0);

    auto make_cam_input = [&](uint32_t cid, const std::string& key,
                              const CameraExtrinsics& ext,
                              int64_t cap_ns) -> PerCameraFusionInput {
      std::vector<uint8_t> gray;
      auto gt = RenderFieldTagsGray8(layout, cam_model, ext, T_robot, gray);
      PerCameraFusionInput in;
      in.stable_key = key;
      in.name = key;
      in.camera_id = cid;
      in.enabled = true;
      in.calibrated_for_resolution = true;
      in.capture_time_ns = cap_ns;
      in.pose_trust = "multi_tag";
      in.camera_model = cam_model;
      in.extrinsics = ext;
      in.result.pose.valid = true;
      in.result.pose.tag_count = static_cast<uint32_t>(gt.size());
      in.result.pose.pose_2d = Pose2d{rx, ry, 0.15};
      in.result.pose.pose_3d = Pose3d::FromSE3(T_robot);
      in.result.pose.x_std_m = 0.04;
      in.result.pose.y_std_m = 0.04;
      in.result.pose.yaw_std_rad = 0.02;
      for (const auto& g : gt) {
        TagDetection td;
        td.tag_id = g.tag_id;
        td.valid = true;
        td.corners_px = g.corners_px;
        td.decision_margin = 60.0;
        in.result.tags.push_back(td);
      }
      return in;
    };

    const int64_t ref_now_ns = 10'000'000'000LL;
    std::vector<PerCameraFusionInput> ins = {
        make_cam_input(0, "cam0", ext0, ref_now_ns - 10'000'000LL),
        make_cam_input(1, "cam1", ext1, ref_now_ns - 20'000'000LL),
    };
    return ComputeMultiCameraFusion(ins, layout, 0.25, 8.0, nullptr, 500.0,
                                    50.0, ref_now_ns);
  };

  const auto f_near = build_shifted(0.0, 0.0);
  const auto f_far = build_shifted(12.0, 6.0);
  ASSERT_TRUE(f_near.valid);
  ASSERT_TRUE(f_far.valid);
  EXPECT_EQ(f_near.contributing_cameras.size(), 2u);
  EXPECT_EQ(f_far.contributing_cameras.size(), 2u);
  // position_yaw_covariance() is invariant to field shift (raw cov[0] would
  // grow enormously with y_field^2 * sigma_yaw^2 at (13.8, 10.0)!).
  EXPECT_NEAR(f_near.x_std_m, f_far.x_std_m, 1e-4);
  EXPECT_NEAR(f_near.y_std_m, f_far.y_std_m, 1e-4);
  EXPECT_NEAR(f_near.yaw_std_rad, f_far.yaw_std_rad, 1e-4);
  EXPECT_LT(f_far.x_std_m, 0.15);

  // Clock injection: reference_now_ns computes frame_age_ms and enforces 50 ms
  // sync window and 500 ms freshness threshold.
  FieldLayout empty_layout;
  PerCameraFusionInput c0, c1, c2;
  c0.stable_key = "k0";
  c0.name = "c0";
  c0.extrinsics = CameraExtrinsics{};
  c0.capture_time_ns = 2'000'000'000LL;
  c0.pose_trust = "multi_tag";
  c0.result.pose.valid = true;
  c0.result.pose.tag_count = 2;
  c0.result.pose.pose_2d = {1.0, 2.0, 0.0};
  c0.result.pose.pose_3d = Pose3d::FromSE3(MakeFieldRobotPose(1.0, 2.0, 0.0));
  c0.result.pose.x_std_m = 0.03;
  c0.result.pose.y_std_m = 0.03;
  c0.result.pose.yaw_std_rad = 0.02;

  c1 = c0;
  c1.stable_key = "k1";
  c1.name = "c1";
  c1.capture_time_ns = 1'940'000'000LL;  // 60 ms older -> timestamp_spread

  c2 = c0;
  c2.stable_key = "k2";
  c2.name = "c2";
  c2.capture_time_ns = 1'400'000'000LL;  // 610 ms old at ref=2010 ms -> stale_frame

  const int64_t ref_ns = 2'010'000'000LL;
  auto f_win = ComputeMultiCameraFusion({c0, c1, c2}, empty_layout, 0.25, 8.0,
                                        nullptr, 500.0, 50.0, ref_ns);
  ASSERT_TRUE(f_win.valid);
  EXPECT_NEAR(f_win.per_camera_poses[0].frame_age_ms, 10.0, 1e-6);
  EXPECT_EQ(f_win.per_camera_poses[1].exclude_reason, "timestamp_spread");
  EXPECT_EQ(f_win.per_camera_poses[2].exclude_reason, "stale_frame");
}

TEST(VisionServerTest, HttpHeaderHostOriginPathAndMatchLockFuzzPropertyTest) {
  std::mt19937_64 rng(0xBADC0FFEE2026ULL);
  auto rand_str = [&](size_t max_len) {
    const size_t n = static_cast<size_t>(rng() % (max_len + 1));
    std::string s(n, '\0');
    for (size_t i = 0; i < n; ++i) {
      s[i] = static_cast<char>(rng() & 0xFFu);
    }
    return s;
  };

  // Property checks
  EXPECT_TRUE(IsAllowedHostHeader("localhost:5805"));
  EXPECT_TRUE(IsAllowedHostHeader("127.0.0.1:5805"));
  EXPECT_TRUE(IsAllowedHostHeader("[::1]:5805"));
  EXPECT_FALSE(IsAllowedHostHeader("evil.example:5891"));
  EXPECT_FALSE(IsAllowedHostHeader("0.0.0.0:5805"));
  EXPECT_FALSE(IsAllowedHostHeader(""));
  EXPECT_EQ(ExtractHostHostname("[::1]:5805"), "[::1]");
  EXPECT_EQ(ExtractHostHostname("LocalHost:5805"), "localhost");
  EXPECT_EQ(ExtractHostHostname("evil.com/path"), "");
  EXPECT_EQ(ExtractHostHostname("user@localhost"), "");
  EXPECT_TRUE(IsSameOrigin("http://localhost:5805", "localhost:5805"));
  EXPECT_FALSE(IsSameOrigin("null", "localhost:5805"));
  EXPECT_FALSE(IsSameOrigin("http://evil.com@localhost", "localhost"));

  // Randomized fuzzing across 600 mutated/malformed HTTP parser inputs
  const std::string sample_hdrs =
      "GET /api/cameras/usb%2D1/config HTTP/1.1\r\n"
      "Host: localhost:5805\r\n"
      "Origin: http://localhost:5805\r\n"
      "X-Vision-Unlock-Token: tok\r\n\r\n";
  for (int i = 0; i < 600; ++i) {
    std::string hdr = (i % 2 == 0) ? rand_str(128) : sample_hdrs;
    if (i % 2 == 1 && !hdr.empty()) {
      for (int k = 0; k < 4; ++k) {
        hdr[rng() % hdr.size()] ^= static_cast<char>(1u << (rng() % 8));
      }
    }
    const bool hdr_valid_utf8 = IsValidUtf8String(hdr);
    if (!hdr_valid_utf8) {
      // Malformed UTF-8 bytes must never crash header extraction.
      EXPECT_TRUE(ExtractHttpHeader(hdr, "Host").size() <= hdr.size());
    }
    const std::string h = ExtractHttpHeader(hdr, "Host");
    const std::string h_lower = ExtractHttpHeader(hdr, "host");
    EXPECT_EQ(h, h_lower);
    EXPECT_EQ(h.find('\r'), std::string::npos);
    EXPECT_EQ(h.find('\n'), std::string::npos);
    const std::string o = ExtractHttpHeader(hdr, "Origin");
    EXPECT_EQ(o, ExtractHttpHeader(hdr, "ORIGIN"));

    const std::string hn = ExtractHostHostname(h);
    if (IsAllowedHostHeader(h)) {
      EXPECT_FALSE(hn.empty());
    }
    if (IsSameOrigin(o, h) && !o.empty()) {
      EXPECT_FALSE(h.empty());
      EXPECT_TRUE(o.rfind("http://", 0) == 0 || o.rfind("https://", 0) == 0);
    }

    const std::string p = rand_str(64);
    const std::string decoded_p = UrlDecode(p);
    if (IsValidUtf8String(decoded_p)) {
      // Valid UTF-8 round-trips idempotently through IsValidUtf8String.
      EXPECT_TRUE(IsValidUtf8String(decoded_p));
    }
    std::string ck, cs;
    if (ParseCameraRoutePath("/api/cameras/" + p, ck, cs)) {
      EXPECT_FALSE(ck.empty());
      EXPECT_TRUE(cs.empty() || cs.front() == '/');
    }

    int st = 0;
    std::string err;
    nlohmann::json bj = nlohmann::json::object();
    const std::string body_tok = rand_str(32);
    const std::string hdr_tok = rand_str(32);
    if (i % 3 == 0) bj["unlock_token"] = body_tok;
    if (i % 5 == 0) bj["confirm"] = (i % 2 == 0);
    const bool is_lb = (i % 7 == 0);
    const std::string cfg_tok = (i % 4 == 0) ? "" : "fixed-secret";
    const bool ok =
        EvaluateMatchLockAuth(is_lb, cfg_tok, hdr_tok, bj, &st, &err);
    if (is_lb) {
      EXPECT_TRUE(ok);
      EXPECT_EQ(st, 200);
      EXPECT_TRUE(err.empty());
    } else if (cfg_tok.empty()) {
      EXPECT_FALSE(ok);
      EXPECT_EQ(st, 403);
      EXPECT_EQ(err, "unlock_token_required");
    } else if (ok) {
      EXPECT_EQ(st, 200);
      EXPECT_TRUE(err.empty());
    } else {
      EXPECT_EQ(st, 403);
      EXPECT_TRUE(err == "unlock_token_required" ||
                  err == "invalid_unlock_token");
    }
  }
}

TEST(VisionServerTest, StopJoinsHttpRescanWorkersBeforeSnapshottingCameras) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_rescan_stop_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  class StubCameraSource final : public CameraSource {
   public:
    explicit StubCameraSource(CameraSourceConfig cfg) : cfg_(std::move(cfg)) {}
    ~StubCameraSource() override { Stop(); }
    uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string device_id() const override { return cfg_.device_path; }
    std::string name() const override { return cfg_.name; }
    std::string stable_key() const override { return cfg_.stable_key; }
    std::vector<CameraMode> SupportedModes() const override {
      return {{640, 360, 30.0, PixelFormat::kGray8}};
    }
    CameraMode CurrentMode() const override {
      return {640, 360, 30.0, PixelFormat::kGray8};
    }
    bool SetMode(const CameraMode&) override { return true; }
    CameraControls GetControls() const override { return cfg_.controls; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback cb) override { cb_ = std::move(cb); }
    void SetConnectionCallback(ConnectionCallback) override {}
    bool Start() override {
      running_.store(true, std::memory_order_release);
      return true;
    }
    void Stop() override { running_.store(false, std::memory_order_release); }
    bool IsRunning() const override {
      return running_.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return running_.load(std::memory_order_acquire);
    }

   private:
    CameraSourceConfig cfg_;
    FrameCallback cb_;
    std::atomic<bool> running_{false};
  };

  std::atomic<int> enum_calls{0};
  std::atomic<bool> rescan_in_progress{false};
  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 30.0;
  cfg.record_dir = tmp_root / "rec";
  cfg.config_path = tmp_root / "cfg.json";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;
  cfg.enumerate_devices_fn = [&]() -> std::vector<CaptureDevice> {
    const int n = enum_calls.fetch_add(1, std::memory_order_acq_rel);
    if (n == 0) {
      return {};  // Boot with 0 cameras
    }
    rescan_in_progress.store(true, std::memory_order_release);
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    CaptureDevice d;
    d.id = "stub-dev-1";
    d.stable_key = "stub-hotplug-cam1";
    d.name = "hotplug-cam";
    return {d};
  };
  cfg.camera_source_factory = [](const CameraSourceConfig& scfg) {
    return std::make_unique<StubCameraSource>(scfg);
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Trigger /api/cameras/rescan concurrently with Stop(): Stop() MUST join the
  // rescan HTTP worker FIRST before snapshotting/joining CameraSlots so no
  // newly inserted CameraSlot worker_thread can trigger std::terminate.
  std::thread req_thread([port]() {
    (void)DoHttp(port, "POST", "/api/cameras/rescan", "{}");
  });
  for (int i = 0; i < 100 && !rescan_in_progress.load(std::memory_order_acquire);
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  srv.Stop();
  req_thread.join();
  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest, GyroPriorMidpointLookupWithExposureAndLatencyOffset) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_midpoint_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  // Build a single-tag field layout so pose yaw relies strongly on IMU prior.
  FieldLayout layout;
  layout.name = "Single Tag Midpoint Field";
  layout.length_m = 16.54;
  layout.width_m = 8.07;
  layout.origin_convention = FieldOriginConvention::kBlueWallLegacy;
  {
    const auto R_wpi_at = WpilibTagFromAprilTagFrame();
    const auto T_wpi =
        MakeFieldRobotPose(5.5, 4.0, 3.14159265358979323846, 0.90);
    FieldTag ft;
    ft.id = 1;
    ft.tag_size_m = 0.1651;
    ft.wpi_pose = Pose3d::FromSE3(T_wpi);
    ft.T_field_tag_at.R = gpu_apriltags::mat3_mul(T_wpi.R, R_wpi_at);
    ft.T_field_tag_at.t = T_wpi.t;
    layout.tags.push_back(ft);
    layout.solver_layout.add_tag(1, ft.T_field_tag_at, 0.1651);
  }
  const std::string layout_json = R"({
    "name": "Single Tag Midpoint Field",
    "origin": "blue_wall",
    "field": {"length": 16.54, "width": 8.07},
    "tags": [
      {"ID": 1, "pose": {"translation": {"x": 5.5, "y": 4.0, "z": 0.90}, "rotation": {"quaternion": {"W": 0.0, "X": 0.0, "Y": 0.0, "Z": 1.0}}}}
    ]
  })";
  const auto layout_path = tmp_root / "single_tag_layout.json";
  { std::ofstream(layout_path) << layout_json; }

  // Inject deterministic clock so RTT sync and GyroHistory interpolation have
  // zero wall-clock jitter.
  std::atomic<int64_t> fake_now_ns{1'000'000'000'000LL};
  ClockFn clock_fn = [&fake_now_ns]() -> int64_t {
    return fake_now_ns.load(std::memory_order_acquire);
  };

  // Minimal local NT4 mock server replying to RTT pings and pushing rotating
  // gyro samples at 4.0 rad/s.
  int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(lfd, 0);
  int one = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen), 0);
  const uint16_t nt_port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(lfd, 2), 0);
  {
    const int fl = ::fcntl(lfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(lfd, F_SETFL, fl | O_NONBLOCK);
  }

  std::atomic<bool> nt_stop{false};
  std::atomic<int> rtt_answered{0};
  std::mutex gyro_q_mu;
  std::vector<std::pair<int64_t, double>> gyro_to_send;
  std::thread nt_thread;
  struct NtCleanupGuard {
    std::atomic<bool>& stop;
    int& fd;
    std::thread& th;
    std::filesystem::path dir;
    ~NtCleanupGuard() {
      stop.store(true, std::memory_order_release);
      if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
        fd = -1;
      }
      if (th.joinable()) th.join();
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } nt_guard{nt_stop, lfd, nt_thread, tmp_root};
  nt_thread = std::thread([&]() {
    int cfd = -1;
    while (!nt_stop.load(std::memory_order_acquire)) {
      pollfd pfd{.fd = lfd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 20) > 0) {
        cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd >= 0) break;
      }
    }
    if (cfd < 0) return;
    {
      const int fl = ::fcntl(cfd, F_GETFL, 0);
      if (fl >= 0) ::fcntl(cfd, F_SETFL, fl & ~O_NONBLOCK);
    }
    timeval tv{.tv_sec = 0, .tv_usec = 15000};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string req;
    char hbuf[1024];
    while (!nt_stop.load(std::memory_order_acquire) &&
           req.find("\r\n\r\n") == std::string::npos) {
      const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
      if (n > 0) req.append(hbuf, static_cast<size_t>(n));
      else if (n == 0) { ::close(cfd); return; }
    }
    const auto kpos = req.find("Sec-WebSocket-Key: ");
    const auto kend = req.find("\r\n", kpos);
    const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
        "Connection: Upgrade\r\nSec-WebSocket-Accept: " +
        nt4::ComputeWebSocketAcceptKey(key) +
        "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
    ::send(cfd, resp.data(), resp.size(), 0);

    const std::string ann = nlohmann::json::array({{
        {"method", "announce"},
        {"params", {{"name", "/vision/gyro_yaw_rad"}, {"id", 42}, {"type", "double"}}},
    }}).dump();
    auto ann_ws = nt4::EncodeWsFrame(
        nt4::WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann.data()),
        ann.size(), false);
    ::send(cfd, ann_ws.data(), ann_ws.size(), 0);

    std::vector<uint8_t> rx;
    while (!nt_stop.load(std::memory_order_acquire)) {
      std::vector<std::pair<int64_t, double>> batch;
      {
        std::lock_guard lk(gyro_q_mu);
        batch.swap(gyro_to_send);
      }
      if (!batch.empty()) {
        std::vector<uint8_t> mp;
        for (const auto& [ts_ns, yaw] : batch) {
          auto df = nt4::EncodeNt4DataFrame(nt4::Nt4BinaryFrame{
              42, ts_ns / 1000LL, static_cast<int32_t>(nt4::Nt4TypeId::kDouble),
              yaw});
          mp.insert(mp.end(), df.begin(), df.end());
        }
        auto ws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, mp.data(),
                                     mp.size(), false);
        ::send(cfd, ws.data(), ws.size(), 0);
      }
      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      nt4::WsFrame wf;
      while (nt4::TryDecodeWsFrame(rx, wf)) {
        if (wf.opcode == nt4::WsOpcode::kBinary) {
          std::vector<nt4::Nt4BinaryFrame> dfs;
          if (nt4::DecodeNt4DataFrames(wf.payload.data(), wf.payload.size(),
                                       dfs)) {
            for (const auto& df : dfs) {
              if (df.topic_id == -1 &&
                  std::holds_alternative<int64_t>(df.value)) {
                const int64_t tx_us = std::get<int64_t>(df.value);
                const int64_t srv_us = clock_fn() / 1000LL;
                auto rmp = nt4::EncodeNt4DataFrame(nt4::Nt4BinaryFrame{
                    -1, srv_us, static_cast<int32_t>(nt4::Nt4TypeId::kInt),
                    tx_us});
                auto rws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, rmp.data(),
                                              rmp.size(), false);
                ::send(cfd, rws.data(), rws.size(), 0);
                rtt_answered.fetch_add(1, std::memory_order_release);
              }
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  // Custom camera source allowing us to emit frames with 40 ms exposure and
  // kEndOfFrame timestamps on demand.
  class MidpointTestCameraSource final : public CameraSource {
   public:
    explicit MidpointTestCameraSource(CameraSourceConfig cfg)
        : cfg_(std::move(cfg)) {}
    ~MidpointTestCameraSource() override { Stop(); }
    uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string device_id() const override { return cfg_.device_path; }
    std::string name() const override { return cfg_.name; }
    std::string stable_key() const override { return cfg_.stable_key; }
    std::vector<CameraMode> SupportedModes() const override {
      return {{1280, 720, 30.0, PixelFormat::kGray8}};
    }
    CameraMode CurrentMode() const override {
      return {1280, 720, 30.0, PixelFormat::kGray8};
    }
    bool SetMode(const CameraMode&) override { return true; }
    CameraControls GetControls() const override { return cfg_.controls; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback cb) override {
      std::lock_guard lk(mu_);
      cb_ = std::move(cb);
    }
    void SetConnectionCallback(ConnectionCallback) override {}
    bool Start() override {
      running_.store(true, std::memory_order_release);
      return true;
    }
    void Stop() override { running_.store(false, std::memory_order_release); }
    bool IsRunning() const override {
      return running_.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return running_.load(std::memory_order_acquire);
    }
    void EmitFrame(const Frame& f) {
      FrameCallback cb;
      {
        std::lock_guard lk(mu_);
        cb = cb_;
      }
      if (cb) cb(f);
    }

   private:
    CameraSourceConfig cfg_;
    std::mutex mu_;
    FrameCallback cb_;
    std::atomic<bool> running_{false};
  };

  MidpointTestCameraSource* raw_src_ptr = nullptr;
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      760.0, 760.0, 640.0, 360.0, 1280, 720);
  const auto extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -5.0, 0.0);

  // Persist calibration (1280x720) and latency_offset_ms = 10.0 ms so
  // VisionPipeline is calibrated and total midpoint shift is 40/2 + 10 = 30 ms.
  const auto cfg_path = tmp_root / "vision_cfg.json";
  {
    VisionConfig vc;
    CameraConfigEntry cam;
    cam.stable_key = "midpoint-cam1";
    cam.name = "midpoint-cam";
    cam.requested_mode = {1280, 720, 30.0, PixelFormat::kGray8};
    cam.extrinsics = extrinsics;
    cam.latency_offset_ms = 10.0;
    CalibrationRecord rec;
    rec.camera_model = cam_model;
    rec.reproj_error_px = 0.1;
    rec.quality_label = "Good";
    rec.timestamp_iso = CurrentUtcIso8601();
    cam.calibrations["1280x720"] = rec;
    vc.cameras["midpoint-cam1"] = cam;
    std::string err;
    ASSERT_TRUE(SaveToFile(cfg_path, vc, &err)) << err;
  }

  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.width = 1280;
  scfg.height = 720;
  scfg.fps = 30.0;
  scfg.field_layout_path = layout_path.string();
  scfg.config_path = cfg_path;
  scfg.record_dir = tmp_root / "rec";
  scfg.load_persisted_config = true;
  scfg.nt4_config.enabled = true;
  scfg.nt4_config.use_imu_prior = true;
  scfg.nt4_config.server_host = "127.0.0.1";
  scfg.nt4_config.server_port = nt_port;
  scfg.nt4_config.reconnect_interval_ms = 50;
  scfg.nt4_enabled_override = true;
  scfg.nt4_use_imu_override = true;
  scfg.nt4_host_override = true;
  scfg.nt4_port_override = true;
  scfg.clock_fn = clock_fn;
  scfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    CaptureDevice d;
    d.id = "midpoint-dev-1";
    d.stable_key = "midpoint-cam1";
    d.name = "midpoint-cam";
    return {d};
  };
  scfg.camera_source_factory = [&](const CameraSourceConfig& c) {
    auto s = std::make_unique<MidpointTestCameraSource>(c);
    raw_src_ptr = s.get();
    return s;
  };

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  ASSERT_NE(raw_src_ptr, nullptr);

  // Step fake_now_ns until 5-sample RTT clock sync completes.
  int expected_pongs = 1;
  bool nt_synced = false;
  for (int i = 0; i < 120; ++i) {
    const int answered = rtt_answered.load(std::memory_order_acquire);
    if (answered >= expected_pongs) {
      expected_pongs = answered + 1;
      fake_now_ns.fetch_add(20'000'000LL, std::memory_order_acq_rel);
    }
    auto r = DoHttp(srv.bound_port(), "GET", "/api/state");
    if (r.status == 200) {
      auto j = nlohmann::json::parse(r.body);
      if (j["nt4"]["clock_synced"].get<bool>()) {
        nt_synced = true;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(nt_synced);

  // Frame parameters:
  //   exposure_ns = 40 ms (kEndOfFrame -> -20 ms) + latency_offset = 10 ms -> -30 ms
  //   raw_capture_ns - effective_capture_ns == 30 ms (>= 20 ms!)
  //   Rotating gyro at 4.0 rad/s:
  //     yaw(midpoint_ns)    = 0.20 rad
  //     yaw(raw_capture_ns) = 0.20 + 4.0 * 0.030 = 0.32 rad
  constexpr double kMidpointYawRad = 0.20;
  constexpr double kYawRateRadPerS = 4.0;
  const int64_t raw_capture_ns =
      fake_now_ns.load(std::memory_order_acquire) + 50'000'000LL;
  const int64_t midpoint_ns = raw_capture_ns - 30'000'000LL;
  fake_now_ns.store(raw_capture_ns, std::memory_order_release);

  {
    std::lock_guard lk(gyro_q_mu);
    for (int dt_ms = -50; dt_ms <= 20; dt_ms += 10) {
      const int64_t ts = midpoint_ns + static_cast<int64_t>(dt_ms) * 1'000'000LL;
      const double yaw = kMidpointYawRad + kYawRateRadPerS * (dt_ms * 1e-3);
      gyro_to_send.emplace_back(ts, yaw);
    }
  }
  // Allow NT4 adapter IoLoop to ingest the gyro samples before emitting frame.
  std::this_thread::sleep_for(std::chrono::milliseconds(80));

  // Render the single AprilTag from the robot's pose at the midpoint yaw (0.20 rad).
  std::vector<uint8_t> gray;
  const auto T_robot_mid = MakeFieldRobotPose(1.8, 4.0, kMidpointYawRad, 0.0);
  RenderFieldTagsGray8(layout, cam_model, extrinsics, T_robot_mid, gray);

  FrameMetadata meta;
  meta.camera_id = 0;
  meta.sequence_number = 1;
  meta.capture_time_ns = raw_capture_ns;
  meta.raw_timestamp_ns = raw_capture_ns;
  meta.timestamp_kind = TimestampKind::kEndOfFrame;
  meta.exposure_ns = 40'000'000ULL;  // 40 ms exposure
  meta.readout_ns = 0ULL;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  meta.format = PixelFormat::kGray8;
  raw_src_ptr->EmitFrame(Frame::Borrowed(meta, gray.data(), gray.size()));

  nlohmann::json st;
  bool got_frame = false;
  for (int i = 0; i < 120; ++i) {
    auto r = DoHttp(srv.bound_port(), "GET", "/api/state");
    ASSERT_EQ(r.status, 200);
    st = nlohmann::json::parse(r.body);
    if (!st["cameras"].empty() &&
        st["cameras"][0]["frames_processed"].get<uint64_t>() >= 1u) {
      got_frame = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(got_frame);

  const auto& res = st["cameras"][0]["latest_result"];
  EXPECT_EQ(res["capture_ns"].get<int64_t>(), midpoint_ns);
  EXPECT_GE(raw_capture_ns - res["capture_ns"].get<int64_t>(), 20'000'000LL);
  ASSERT_TRUE(res["pose"]["valid"].get<bool>());
  EXPECT_TRUE(res["pose"]["used_imu_prior"].get<bool>());
  const double solved_yaw = res["pose"]["yaw_rad"].get<double>();
  EXPECT_NEAR(solved_yaw, kMidpointYawRad, 0.03);
  EXPECT_GT(std::abs(solved_yaw - 0.32), 0.08);

  srv.Stop();
}

TEST(VisionServerTest, InvalidExtrinsicsPersistAcrossUnrelatedSaveAndRestart) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_bad_ext_save_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  const auto cfg_path = tmp_root / "vision_config.json";
  const nlohmann::json raw_cfg = {
      {"schema_version", 1},
      {"match_lock", false},
      {"cameras",
       {{"usb-macmini-port1",
         {{"stable_key", "usb-macmini-port1"},
          {"name", "bad-ext-cam"},
          {"extrinsics", {{"x_m", 99.0}, {"y_m", 0.2}, {"z_m", 0.5}}}}}}},
  };
  { std::ofstream(cfg_path) << raw_cfg.dump(2); }

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_root / "rec1";
  cfg.load_persisted_config = true;
  cfg.nt4_config.enabled = false;

  {
    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    // Unrelated change (fusion threshold) + POST /api/config/save MUST NOT
    // wipe config_warnings for still-invalid extrinsics or mark them valid.
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/fusion", R"({"disagreement_threshold_m":0.35})")
            .status,
        200);
    auto save_resp = DoHttp(port, "POST", "/api/config/save", "{}");
    ASSERT_EQ(save_resp.status, 200);
    const auto save_st = nlohmann::json::parse(save_resp.body);
    EXPECT_FALSE(save_st["cameras"][0]["extrinsics_valid"].get<bool>());
    ASSERT_TRUE(save_st["config_warnings"].is_array());
    EXPECT_FALSE(save_st["config_warnings"].empty());
    srv.Stop();
  }

  // Restart VisionServer on the saved file: extrinsics_valid MUST still be false
  // and no valid pose may be published.
  {
    cfg.record_dir = tmp_root / "rec2";
    VisionServer srv2(cfg);
    ASSERT_TRUE(srv2.Start());
    const uint16_t port2 = srv2.bound_port();
    nlohmann::json st2;
    for (int i = 0; i < 80; ++i) {
      st2 = nlohmann::json::parse(DoHttp(port2, "GET", "/api/state").body);
      if (!st2["cameras"].empty() &&
          st2["cameras"][0]["frames_processed"].get<uint64_t>() >= 1u &&
          !st2["fusion"]["per_camera_poses"].empty()) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_FALSE(st2["cameras"][0]["extrinsics_valid"].get<bool>());
    ASSERT_TRUE(st2["config_warnings"].is_array());
    EXPECT_FALSE(st2["config_warnings"].empty());
    ASSERT_FALSE(st2["cameras"][0]["latest_result"].is_null());
    EXPECT_FALSE(st2["cameras"][0]["latest_result"]["pose"]["valid"].get<bool>());
    EXPECT_FALSE(st2["fusion"]["valid"].get<bool>());
    EXPECT_EQ(st2["fusion"]["per_camera_poses"][0]["exclude_reason"],
              "invalid_extrinsics");
    srv2.Stop();
  }

  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest, FailedExplicitLayoutRecoversViaPostLayoutAndUpdatesNt4Health) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_layout_rec_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(lfd, 0);
  int one = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen), 0);
  const uint16_t nt_port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(lfd, 2), 0);
  {
    const int fl = ::fcntl(lfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(lfd, F_SETFL, fl | O_NONBLOCK);
  }

  std::atomic<bool> nt_stop{false};
  std::mutex nt_mu;
  std::optional<bool> nt_healthy;
  std::optional<std::string> nt_layout_error;
  std::thread nt_thread;
  struct NtCleanupGuard {
    std::atomic<bool>& stop;
    int& fd;
    std::thread& th;
    std::filesystem::path dir;
    ~NtCleanupGuard() {
      stop.store(true, std::memory_order_release);
      if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
        fd = -1;
      }
      if (th.joinable()) th.join();
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } nt_guard{nt_stop, lfd, nt_thread, tmp_root};

  nt_thread = std::thread([&]() {
    int cfd = -1;
    while (!nt_stop.load(std::memory_order_acquire)) {
      pollfd pfd{.fd = lfd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 20) > 0) {
        cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd >= 0) break;
      }
    }
    if (cfd < 0) return;
    const int fl = ::fcntl(cfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(cfd, F_SETFL, fl & ~O_NONBLOCK);
    timeval tv{.tv_sec = 0, .tv_usec = 15000};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string req;
    char hbuf[1024];
    while (!nt_stop.load(std::memory_order_acquire) &&
           req.find("\r\n\r\n") == std::string::npos) {
      const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
      if (n > 0) req.append(hbuf, static_cast<size_t>(n));
      else if (n == 0) { ::close(cfd); return; }
    }
    const auto kpos = req.find("Sec-WebSocket-Key: ");
    const auto kend = req.find("\r\n", kpos);
    const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
        "Connection: Upgrade\r\nSec-WebSocket-Accept: " +
        nt4::ComputeWebSocketAcceptKey(key) +
        "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
    ::send(cfd, resp.data(), resp.size(), 0);

    std::unordered_map<int32_t, std::string> pubuid_to_name;
    std::vector<uint8_t> rx;
    while (!nt_stop.load(std::memory_order_acquire)) {
      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      nt4::WsFrame wf;
      while (nt4::TryDecodeWsFrame(rx, wf)) {
        if (wf.opcode == nt4::WsOpcode::kText) {
          auto j = nlohmann::json::parse(wf.payload.begin(), wf.payload.end());
          for (const auto& m : j) {
            if (m.value("method", "") == "publish") {
              const auto& p = m["params"];
              pubuid_to_name[p["pubuid"].get<int32_t>()] =
                  p["name"].get<std::string>();
            }
          }
        } else if (wf.opcode == nt4::WsOpcode::kBinary) {
          std::vector<nt4::Nt4BinaryFrame> dfs;
          if (!nt4::DecodeNt4DataFrames(wf.payload.data(), wf.payload.size(),
                                        dfs)) {
            continue;
          }
          for (const auto& df : dfs) {
            if (df.topic_id == -1 && std::holds_alternative<int64_t>(df.value)) {
              const int64_t tx_us = std::get<int64_t>(df.value);
              const int64_t srv_us = steady_now_ns() / 1000LL;
              auto rmp = nt4::EncodeNt4DataFrame(nt4::Nt4BinaryFrame{
                  -1, srv_us, static_cast<int32_t>(nt4::Nt4TypeId::kInt),
                  tx_us});
              auto rws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, rmp.data(),
                                            rmp.size(), false);
              ::send(cfd, rws.data(), rws.size(), 0);
              continue;
            }
            auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
            if (it == pubuid_to_name.end()) continue;
            std::lock_guard lk(nt_mu);
            if (it->second == "/vision/healthy" &&
                std::holds_alternative<bool>(df.value)) {
              nt_healthy = std::get<bool>(df.value);
            } else if (it->second == "/vision/layout_error" &&
                       std::holds_alternative<std::string>(df.value)) {
              nt_layout_error = std::get<std::string>(df.value);
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.fps = 15.0;
  cfg.field_layout_path = (tmp_root / "missing_layout.json").string();
  cfg.config_path = tmp_root / "cfg.json";
  cfg.record_dir = tmp_root / "rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = nt_port;
  cfg.nt4_config.reconnect_interval_ms = 50;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  const auto st_bad = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  ASSERT_TRUE(st_bad.contains("layout_load_error"));
  EXPECT_FALSE(st_bad["layout_load_error"].get<std::string>().empty());

  bool saw_unhealthy = false;
  for (int i = 0; i < 120; ++i) {
    {
      std::lock_guard lk(nt_mu);
      if (nt_healthy.has_value() && !*nt_healthy &&
          nt_layout_error.has_value() && !nt_layout_error->empty()) {
        saw_unhealthy = true;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(saw_unhealthy);

  // Upload valid layout via POST /api/layout -> layout_load_error clears and
  // NT4 /vision/healthy recovers to true!
  const std::string valid_layout_json = R"({
    "name": "Recovered Field",
    "field": {"length": 16.54, "width": 8.07},
    "tags": [
      {"ID": 1, "pose": {"translation": {"x": 5.5, "y": 4.0, "z": 0.90}, "rotation": {"quaternion": {"W": 0.0, "X": 0.0, "Y": 0.0, "Z": 1.0}}}}
    ]
  })";
  auto lay_resp =
      DoHttp(port, "POST", "/api/layout",
             nlohmann::json({{"json", valid_layout_json}}).dump());
  ASSERT_EQ(lay_resp.status, 200);
  const auto st_ok = nlohmann::json::parse(lay_resp.body);
  EXPECT_FALSE(st_ok.contains("layout_load_error"));

  bool saw_recovered = false;
  for (int i = 0; i < 120; ++i) {
    {
      std::lock_guard lk(nt_mu);
      if (nt_healthy.has_value() && *nt_healthy &&
          nt_layout_error.has_value() && nt_layout_error->empty()) {
        saw_recovered = true;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(saw_recovered);

  srv.Stop();
}

TEST(VisionServerTest, StopTimeoutDetachesHungCameraDriverWithoutDeadlockOrUaf) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_hung_stop_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  struct HangGate {
    std::mutex mu;
    std::condition_variable cv;
    bool release{false};
    std::atomic<bool> stop_entered{false};
  };
  auto gate = std::make_shared<HangGate>();

  class HungStopCameraSource final : public CameraSource {
   public:
    HungStopCameraSource(CameraSourceConfig cfg, std::shared_ptr<HangGate> g)
        : cfg_(std::move(cfg)), gate_(std::move(g)) {}
    ~HungStopCameraSource() override = default;
    uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string device_id() const override { return cfg_.device_path; }
    std::string name() const override { return cfg_.name; }
    std::string stable_key() const override { return cfg_.stable_key; }
    std::vector<CameraMode> SupportedModes() const override {
      return {{640, 360, 30.0, PixelFormat::kGray8}};
    }
    CameraMode CurrentMode() const override {
      return {640, 360, 30.0, PixelFormat::kGray8};
    }
    bool SetMode(const CameraMode&) override { return true; }
    CameraControls GetControls() const override { return cfg_.controls; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback) override {}
    void SetConnectionCallback(ConnectionCallback) override {}
    bool Start() override {
      running_.store(true, std::memory_order_release);
      return true;
    }
    void Stop() override {
      if (!running_.exchange(false, std::memory_order_acq_rel)) return;
      gate_->stop_entered.store(true, std::memory_order_release);
      std::unique_lock lk(gate_->mu);
      gate_->cv.wait(lk, [&]() { return gate_->release; });
    }
    bool IsRunning() const override {
      return running_.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return running_.load(std::memory_order_acquire);
    }

   private:
    CameraSourceConfig cfg_;
    std::shared_ptr<HangGate> gate_;
    std::atomic<bool> running_{false};
  };

  {
    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = false;
    cfg.width = 640;
    cfg.height = 360;
    cfg.fps = 30.0;
    cfg.record_dir = tmp_root / "rec";
    cfg.config_path = tmp_root / "cfg.json";
    cfg.load_persisted_config = false;
    cfg.nt4_config.enabled = false;
    cfg.camera_stop_timeout_ms = 120;
    cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
      CaptureDevice d;
      d.id = "hung-dev-1";
      d.stable_key = "hung-cam-1";
      d.name = "hung-cam";
      return {d};
    };
    cfg.camera_source_factory = [gate](const CameraSourceConfig& scfg) {
      return std::make_unique<HungStopCameraSource>(scfg, gate);
    };

    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const auto t0 = std::chrono::steady_clock::now();
    srv.Stop();
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0)
            .count();
    EXPECT_TRUE(gate->stop_entered.load(std::memory_order_acquire));
    EXPECT_GE(elapsed_ms, 80);
    EXPECT_LT(elapsed_ms, 2000);
  }

  // Release the hung driver after VisionServer has already been destroyed;
  // detached CameraSlot/source holder must exit cleanly without touching freed
  // VisionServer members or leaking under ASan/TSan.
  {
    std::lock_guard lk(gate->mu);
    gate->release = true;
  }
  gate->cv.notify_all();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest,
     CalibrationSnapshotDeleteOpenCvPhotonVisionRoutesAndFieldHash) {
  const auto tmp_root = TestTempBaseDir() /
                        "vision_server_cal_routes_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 1280;
  cfg.height = 720;
  cfg.fps = 15.0;
  cfg.record_dir = tmp_root / "rec";
  cfg.config_path = tmp_root / "cfg.json";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  ASSERT_NE(port, 0);

  // 1. /api/state exposes field.layout_sha256, field.layout_hash (16-char),
  //    and field.layout_version
  auto st_resp = DoHttp(port, "GET", "/api/state");
  ASSERT_EQ(st_resp.status, 200);
  auto st = nlohmann::json::parse(st_resp.body);
  ASSERT_TRUE(st.contains("field"));
  const std::string sha = st["field"].value("layout_sha256", "");
  const std::string short_hash = st["field"].value("layout_hash", "");
  const std::string layout_ver = st["field"].value("layout_version", "");
  EXPECT_EQ(sha.size(), 64u);
  EXPECT_EQ(short_hash.size(), 16u);
  EXPECT_EQ(short_hash, sha.substr(0, 16));
  EXPECT_FALSE(layout_ver.empty());

  ASSERT_TRUE(st.contains("cameras") && !st["cameras"].empty());
  const std::string cam_key = st["cameras"][0]["stable_key"].get<std::string>();

  // 2. Guided calibration capture + DELETE /calibrate/samples/<id>
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/cameras/" + cam_key + "/calibrate/start", "{}")
          .status,
      200);
  auto cap1 = DoHttp(port, "POST",
                     "/api/cameras/" + cam_key + "/calibrate/capture", "{}");
  ASSERT_EQ(cap1.status, 200);
  auto cap2 = DoHttp(port, "POST",
                     "/api/cameras/" + cam_key + "/calibrate/capture", "{}");
  ASSERT_EQ(cap2.status, 200);
  auto cap2_j = nlohmann::json::parse(cap2.body);
  const auto* cam2 = FindCameraJson(cap2_j, cam_key);
  ASSERT_NE(cam2, nullptr);
  const auto& samples = (*cam2)["calibration_session"]["samples"];
  ASSERT_EQ(samples.size(), 2u);
  const uint64_t id_to_delete = samples[0]["id"].get<uint64_t>();
  const uint64_t id_remaining = samples[1]["id"].get<uint64_t>();

  // Unknown sample ID returns 404
  EXPECT_EQ(
      DoHttp(port, "DELETE",
             "/api/cameras/" + cam_key + "/calibrate/samples/999999")
          .status,
      404);
  // Unknown camera returns 404
  EXPECT_EQ(
      DoHttp(port, "DELETE", "/api/cameras/no-such-cam/calibrate/samples/1")
          .status,
      404);

  auto del_resp = DoHttp(port, "DELETE",
                         "/api/cameras/" + cam_key + "/calibrate/samples/" +
                             std::to_string(id_to_delete));
  ASSERT_EQ(del_resp.status, 200);
  auto del_j = nlohmann::json::parse(del_resp.body);
  EXPECT_TRUE(del_j.value("ok", false));
  ASSERT_EQ(del_j["calibration"]["samples"].size(), 1u);
  EXPECT_EQ(del_j["calibration"]["samples"][0]["id"].get<uint64_t>(),
            id_remaining);
  EXPECT_EQ(del_j["calibration"]["sample_count"].get<uint32_t>(), 1u);

  ASSERT_EQ(
      DoHttp(port, "POST", "/api/cameras/" + cam_key + "/calibrate/cancel",
             "{}")
          .status,
      200);

  // 3. Export OpenCV & PhotonVision for calibrated resolution + 404 for uncalibrated
  EXPECT_EQ(DoHttp(port, "GET",
                   "/api/cameras/" + cam_key +
                       "/calibrate/export?format=opencv&width=320&height=240")
                .status,
            404);

  auto exp_cv = DoHttp(port, "GET",
                       "/api/cameras/" + cam_key +
                           "/calibrate/export?format=opencv");
  ASSERT_EQ(exp_cv.status, 200);
  auto cv_json = nlohmann::json::parse(exp_cv.body);
  EXPECT_EQ(cv_json["image_width"].get<int>(), 1280);
  EXPECT_EQ(cv_json["image_height"].get<int>(), 720);
  ASSERT_TRUE(cv_json.contains("camera_matrix"));

  auto exp_pv = DoHttp(port, "GET",
                       "/api/cameras/" + cam_key +
                           "/calibrate/export?format=photonvision");
  ASSERT_EQ(exp_pv.status, 200);
  auto pv_json = nlohmann::json::parse(exp_pv.body);
  EXPECT_EQ(pv_json["resolution"]["width"].get<int>(), 1280);
  EXPECT_EQ(pv_json["resolution"]["height"].get<int>(), 720);
  ASSERT_TRUE(pv_json.contains("cameraIntrinsics"));

  // 4. Import OpenCV (wrapped) for 640x480 & PhotonVision (raw) for 1280x720,
  //    confirming active pipeline & disk persistence!
  nlohmann::json custom_cv = cv_json;
  custom_cv["image_width"] = 640;
  custom_cv["image_height"] = 480;
  custom_cv["camera_matrix"]["data"] = {
      512.0, 0.0, 320.0, 0.0, 515.0, 240.0, 0.0, 0.0, 1.0};
  const nlohmann::json wrapped_import = {
      {"format", "opencv"},
      {"data", custom_cv},
  };
  auto imp_cv = DoHttp(port, "POST",
                       "/api/cameras/" + cam_key + "/calibrate/import",
                       wrapped_import.dump());
  ASSERT_EQ(imp_cv.status, 200);
  auto imp_cv_j = nlohmann::json::parse(imp_cv.body);
  EXPECT_TRUE(imp_cv_j.value("ok", false));
  EXPECT_EQ(imp_cv_j.value("resolution", ""), "640x480");
  EXPECT_DOUBLE_EQ(imp_cv_j["calibration_record"]["fx"].get<double>(), 512.0);
  EXPECT_TRUE(std::filesystem::is_regular_file(cfg.config_path));

  nlohmann::json custom_pv = pv_json;
  custom_pv["cameraIntrinsics"]["data"] = {
      812.5, 0.0, 641.0, 0.0, 813.5, 361.0, 0.0, 0.0, 1.0};
  custom_pv["calRMSE"] = 0.14;
  auto imp_pv = DoHttp(port, "POST",
                       "/api/cameras/" + cam_key + "/calibrate/import",
                       custom_pv.dump());
  ASSERT_EQ(imp_pv.status, 200);
  auto imp_pv_j = nlohmann::json::parse(imp_pv.body);
  EXPECT_TRUE(imp_pv_j.value("ok", false));
  EXPECT_EQ(imp_pv_j.value("resolution", ""), "1280x720");
  EXPECT_DOUBLE_EQ(imp_pv_j["calibration_record"]["fx"].get<double>(), 812.5);
  EXPECT_FALSE(imp_pv_j.contains("quality_warning"));

  // Poor calibration imports (>= 0.80 px RMS) MUST be refused on both
  // /calibrate/import (OpenCV + PhotonVision) and /api/config/import without
  // overwriting the active calibration.
  nlohmann::json poor_pv = custom_pv;
  poor_pv["cameraIntrinsics"]["data"] = {
      777.0, 0.0, 640.0, 0.0, 777.0, 360.0, 0.0, 0.0, 1.0};
  poor_pv["calRMSE"] = 5.0;
  EXPECT_EQ(DoHttp(port, "POST",
                   "/api/cameras/" + cam_key + "/calibrate/import",
                   poor_pv.dump())
                .status,
            400);

  nlohmann::json poor_cv = custom_cv;
  poor_cv["reproj_error_px"] = 0.80;
  EXPECT_EQ(DoHttp(port, "POST",
                   "/api/cameras/" + cam_key + "/calibrate/import",
                   nlohmann::json{{"format", "opencv"}, {"data", poor_cv}}.dump())
                .status,
            400);

  nlohmann::json exported_cfg =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/config/export").body);
  nlohmann::json poor_cfg_imp = exported_cfg;
  poor_cfg_imp["cameras"][cam_key]["calibrations"]["1280x720"]["reproj_error_px"] =
      5.0;
  poor_cfg_imp["cameras"][cam_key]["calibrations"]["1280x720"]["quality_label"] =
      "Good";  // even a spoofed Good label with 5.0 px RMS must be refused!
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/config/import", poor_cfg_imp.dump()).status,
      400);

  // Config import with reproj_error_px=-1.0 spoofed as Good must be refused (400).
  nlohmann::json neg_one_cfg_imp = exported_cfg;
  neg_one_cfg_imp["cameras"][cam_key]["calibrations"]["1280x720"]["imported"] =
      true;
  neg_one_cfg_imp["cameras"][cam_key]["calibrations"]["1280x720"]
                 ["reproj_error_px"] = -1.0;
  neg_one_cfg_imp["cameras"][cam_key]["calibrations"]["1280x720"]
                 ["quality_label"] = "Good";
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/config/import", neg_one_cfg_imp.dump()).status,
      400);

  // Config import with missing reproj_error_px (even claiming Good) is loaded
  // as Unknown (-1.0 px) with a config_warnings entry, never Good at 0.0 px.
  {
    nlohmann::json missing_rms_cfg = exported_cfg;
    auto& cal720 = missing_rms_cfg["cameras"][cam_key]["calibrations"]["1280x720"];
    cal720.erase("reproj_error_px");
    cal720["quality_label"] = "Good";
    auto imp_resp =
        DoHttp(port, "POST", "/api/config/import", missing_rms_cfg.dump());
    ASSERT_EQ(imp_resp.status, 200) << imp_resp.body;
    const auto st_missing = nlohmann::json::parse(imp_resp.body);
    const auto& cal_after =
        st_missing["cameras"][0]["calibrations"]["1280x720"];
    EXPECT_DOUBLE_EQ(cal_after["reproj_error_px"].get<double>(), -1.0);
    EXPECT_EQ(cal_after["quality_label"], "Unknown");
    bool has_unknown_warn = false;
    for (const auto& w : st_missing["config_warnings"]) {
      if (w.get<std::string>().find("unknown RMS") != std::string::npos) {
        has_unknown_warn = true;
      }
    }
    EXPECT_TRUE(has_unknown_warn) << st_missing["config_warnings"].dump();
    // Restore original known-RMS config for subsequent assertions.
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/config/import", exported_cfg.dump()).status,
        200);
  }

  // Unknown RMS import (missing calRMSE) is allowed with explicit quality_warning.
  nlohmann::json unknown_pv = custom_pv;
  unknown_pv.erase("calRMSE");
  unknown_pv["resolution"] = {{"width", 800}, {"height", 600}};
  unknown_pv["cameraIntrinsics"]["data"] = {
      600.0, 0.0, 400.0, 0.0, 600.0, 300.0, 0.0, 0.0, 1.0};
  auto imp_unknown = DoHttp(port, "POST",
                            "/api/cameras/" + cam_key + "/calibrate/import",
                            unknown_pv.dump());
  ASSERT_EQ(imp_unknown.status, 200) << imp_unknown.body;
  auto imp_unknown_j = nlohmann::json::parse(imp_unknown.body);
  EXPECT_EQ(imp_unknown_j["calibration_record"]["quality_label"], "Unknown");
  EXPECT_TRUE(imp_unknown_j.contains("quality_warning"));

  VisionConfig persisted_cfg;
  std::string perr;
  ASSERT_TRUE(LoadFromFile(cfg.config_path, &persisted_cfg, &perr)) << perr;
  ASSERT_TRUE(persisted_cfg.cameras.count(cam_key) == 1);
  ASSERT_TRUE(persisted_cfg.cameras[cam_key].calibrations.count("640x480") == 1);
  ASSERT_TRUE(persisted_cfg.cameras[cam_key].calibrations.count("1280x720") == 1);
  ASSERT_TRUE(persisted_cfg.cameras[cam_key].calibrations.count("800x600") == 1);
  EXPECT_DOUBLE_EQ(
      persisted_cfg.cameras[cam_key].calibrations["1280x720"].camera_model.fx,
      812.5);

  // 5. Host header & Match Lock enforcement on delete/import
  EXPECT_EQ(DoHttp(port, "DELETE",
                   "/api/cameras/" + cam_key + "/calibrate/samples/1", "",
                   "Origin: http://evil.example\r\n")
                .status,
            403);
  EXPECT_EQ(DoHttp(port, "POST",
                   "/api/cameras/" + cam_key + "/calibrate/import",
                   custom_pv.dump(), "Origin: http://evil.example\r\n")
                .status,
            403);

  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
          .status,
      200);
  EXPECT_EQ(
      DoHttp(port, "DELETE",
             "/api/cameras/" + cam_key + "/calibrate/samples/1")
          .status,
      423);
  EXPECT_EQ(DoHttp(port, "POST",
                   "/api/cameras/" + cam_key + "/calibrate/import",
                   custom_pv.dump())
                .status,
            423);
  // Read-only export still succeeds under Match Lock
  EXPECT_EQ(DoHttp(port, "GET",
                   "/api/cameras/" + cam_key +
                       "/calibrate/export?format=opencv")
                .status,
            200);

  srv.Stop();

  // 6. Hand-edited disk config with a Poor calibration (5.0 px RMS) MUST boot
  //    with calibrated_for_resolution=false and publish NO valid poses.
  {
    nlohmann::json disk_poor;
    {
      std::ifstream in(cfg.config_path);
      in >> disk_poor;
    }
    disk_poor["cameras"][cam_key]["calibrations"]["1280x720"]["reproj_error_px"] =
        5.0;
    disk_poor["cameras"][cam_key]["calibrations"]["1280x720"]["quality_label"] =
        "Poor";
    {
      std::ofstream out(cfg.config_path);
      out << disk_poor.dump(2);
    }

    ServerConfig cfg2 = cfg;
    cfg2.record_dir = tmp_root / "rec_poor_disk";
    cfg2.load_persisted_config = true;
    VisionServer srv2(cfg2);
    ASSERT_TRUE(srv2.Start());
    const uint16_t port2 = srv2.bound_port();
    nlohmann::json st2;
    for (int i = 0; i < 60; ++i) {
      st2 = nlohmann::json::parse(DoHttp(port2, "GET", "/api/state").body);
      if (!st2["cameras"].empty() &&
          st2["cameras"][0]["frames_processed"].get<uint64_t>() >= 1u) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ASSERT_FALSE(st2["cameras"].empty());
    EXPECT_FALSE(st2["cameras"][0]["calibrated_for_resolution"].get<bool>());
    EXPECT_FALSE(st2["fusion"]["valid"].get<bool>());
    srv2.Stop();
  }

  // 7. Hand-edited disk config with missing reproj_error_px boots as Unknown
  //    (-1.0 px) with a config_warnings entry, never Good at 0.0 px.
  {
    nlohmann::json disk_missing;
    {
      std::ifstream in(cfg.config_path);
      in >> disk_missing;
    }
    auto& cal720 = disk_missing["cameras"][cam_key]["calibrations"]["1280x720"];
    cal720.erase("reproj_error_px");
    cal720.erase("quality_label");
    {
      std::ofstream out(cfg.config_path);
      out << disk_missing.dump(2);
    }

    ServerConfig cfg3 = cfg;
    cfg3.record_dir = tmp_root / "rec_unknown_disk";
    cfg3.load_persisted_config = true;
    VisionServer srv3(cfg3);
    ASSERT_TRUE(srv3.Start());
    const uint16_t port3 = srv3.bound_port();
    const auto st3 = nlohmann::json::parse(DoHttp(port3, "GET", "/api/state").body);
    ASSERT_FALSE(st3["cameras"].empty());
    const auto& cal_loaded = st3["cameras"][0]["calibrations"]["1280x720"];
    EXPECT_DOUBLE_EQ(cal_loaded["reproj_error_px"].get<double>(), -1.0);
    EXPECT_EQ(cal_loaded["quality_label"], "Unknown");
    bool has_unknown_warn = false;
    for (const auto& w : st3["config_warnings"]) {
      if (w.get<std::string>().find("unknown RMS") != std::string::npos) {
        has_unknown_warn = true;
      }
    }
    EXPECT_TRUE(has_unknown_warn) << st3["config_warnings"].dump();
    srv3.Stop();
  }

  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest, ReplayDirectoryRunsPipelineFusionNt4AndWsStreaming) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_replay_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  // 1. Missing or empty replay_dir fails Start() cleanly without leaking threads.
  {
    ServerConfig bad_cfg;
    bad_cfg.bind_address = "127.0.0.1";
    bad_cfg.port = 0;
    bad_cfg.replay_dir = tmp_root / "nonexistent_replay_dir";
    bad_cfg.config_path = tmp_root / "bad_cfg.json";
    bad_cfg.record_dir = tmp_root / "bad_rec";
    bad_cfg.load_persisted_config = false;
    bad_cfg.nt4_config.enabled = false;
    VisionServer bad_srv(bad_cfg);
    EXPECT_FALSE(bad_srv.Start());
    EXPECT_FALSE(bad_srv.IsRunning());
  }

  // 2. Record a 2-camera, multi-frame FrameRecorder dataset with known tags,
  //    intrinsics, and extrinsics on the demo-arena layout.
  const auto replay_dir = tmp_root / "match_recording";
  std::filesystem::create_directories(replay_dir);
  const FieldLayout layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 240.0, 640, 480);
  const auto ext_fl =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.18, 0.48, 0.0, -5.0, 3.0);
  const auto ext_fr =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.18, 0.48, 0.0, -5.0, -3.0);
  const auto T_robot = MakeFieldRobotPose(2.2, 4.0, 0.04, 0.0);

  {
    FrameRecorder rec({.output_dir = replay_dir});
    auto write_cam_frames = [&](const std::string& name, uint32_t cid,
                                const CameraExtrinsics& ext) {
      std::vector<uint8_t> gray;
      const auto gt = RenderFieldTagsGray8(layout, cam_model, ext, T_robot, gray);
      ASSERT_GE(gt.size(), 2u);
      PipelineConfig pcfg;
      pcfg.camera_id = cid;
      pcfg.camera_name = name;
      pcfg.camera_model = cam_model;
      pcfg.extrinsics = ext;
      pcfg.layout = layout;
      for (int f_idx = 0; f_idx < 3; ++f_idx) {
        const int64_t ts_ns = 10'000'000'000LL + f_idx * 40'000'000LL;
        FrameMetadata meta;
        meta.camera_id = cid;
        meta.sequence_number = static_cast<uint64_t>(f_idx + 1);
        meta.capture_time_ns = ts_ns;
        meta.width = 640;
        meta.height = 480;
        meta.stride = 640;
        meta.format = PixelFormat::kGray8;
        FrameResult res;
        res.camera_id = cid;
        res.camera_name = name;
        res.sequence_number = meta.sequence_number;
        res.capture_time_ns = ts_ns;
        res.width = 640;
        res.height = 480;
        res.success = true;
        ASSERT_TRUE(rec.WriteNow(Frame::Borrowed(meta, gray.data(), gray.size()),
                                 res, pcfg, "sampled"));
      }
    };
    ASSERT_NO_FATAL_FAILURE(write_cam_frames("front-left", 0, ext_fl));
    ASSERT_NO_FATAL_FAILURE(write_cam_frames("front-right", 1, ext_fr));
    rec.Flush();
  }

  // 3. Mock NT4 server verifying clock-synced fused & per-camera publishing.
  int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(lfd, 0);
  int one = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen), 0);
  const uint16_t nt_port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(lfd, 2), 0);
  {
    const int fl = ::fcntl(lfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(lfd, F_SETFL, fl | O_NONBLOCK);
  }

  std::atomic<bool> nt_stop{false};
  std::atomic<int> nt_connections{0};
  std::atomic<int> fused_updates{0};
  std::mutex nt_mu;
  std::optional<bool> received_demo;
  std::optional<bool> received_replay;
  std::optional<std::string> received_source;
  std::optional<nt4::VisionObservationWire> received_fused_obs;
  std::thread nt_thread;
  struct NtGuard {
    std::atomic<bool>& stop;
    int& fd;
    std::thread& th;
    ~NtGuard() {
      stop.store(true, std::memory_order_release);
      if (th.joinable()) th.join();
      if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
        fd = -1;
      }
    }
  } nt_guard{nt_stop, lfd, nt_thread};

  nt_thread = std::thread([&]() {
    while (!nt_stop.load(std::memory_order_acquire)) {
      int cfd = -1;
      while (!nt_stop.load(std::memory_order_acquire)) {
        pollfd pfd{.fd = lfd, .events = POLLIN, .revents = 0};
        if (::poll(&pfd, 1, 20) > 0) {
          cfd = ::accept(lfd, nullptr, nullptr);
          if (cfd >= 0) break;
        }
      }
      if (cfd < 0) return;
      nt_connections.fetch_add(1, std::memory_order_relaxed);
      const int fl = ::fcntl(cfd, F_GETFL, 0);
      if (fl >= 0) ::fcntl(cfd, F_SETFL, fl & ~O_NONBLOCK);
      timeval tv{.tv_sec = 0, .tv_usec = 15000};
      ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

      std::string req;
      char hbuf[1024];
      while (!nt_stop.load(std::memory_order_acquire) &&
             req.find("\r\n\r\n") == std::string::npos) {
        const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
        if (n > 0) req.append(hbuf, static_cast<size_t>(n));
        else if (n == 0) { ::close(cfd); cfd = -1; break; }
      }
      if (cfd < 0) continue;
      const auto kpos = req.find("Sec-WebSocket-Key: ");
      if (kpos == std::string::npos) { ::close(cfd); continue; }
      const auto kend = req.find("\r\n", kpos);
      const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
      const std::string resp =
          "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
          "Connection: Upgrade\r\nSec-WebSocket-Accept: " +
          nt4::ComputeWebSocketAcceptKey(key) +
          "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
      ::send(cfd, resp.data(), resp.size(), 0);

      std::unordered_map<int32_t, std::string> pubuid_to_name;
      std::vector<uint8_t> rx;
      while (!nt_stop.load(std::memory_order_acquire)) {
        uint8_t buf[4096];
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0) {
          if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
          break;
        }
        rx.insert(rx.end(), buf, buf + n);
        nt4::WsFrame wf;
        while (nt4::TryDecodeWsFrame(rx, wf)) {
          if (wf.opcode == nt4::WsOpcode::kText) {
            auto j = nlohmann::json::parse(wf.payload.begin(), wf.payload.end());
            for (const auto& m : j) {
              if (m.value("method", "") == "publish") {
                const auto& p = m["params"];
                pubuid_to_name[p["pubuid"].get<int32_t>()] =
                    p["name"].get<std::string>();
              }
            }
          } else if (wf.opcode == nt4::WsOpcode::kBinary) {
            std::vector<nt4::Nt4BinaryFrame> dfs;
            if (!nt4::DecodeNt4DataFrames(wf.payload.data(), wf.payload.size(),
                                          dfs)) {
              continue;
            }
            for (const auto& df : dfs) {
              if (df.topic_id == -1 && std::holds_alternative<int64_t>(df.value)) {
                const int64_t tx_us = std::get<int64_t>(df.value);
                const int64_t srv_us = steady_now_ns() / 1000LL;
                auto rmp = nt4::EncodeNt4DataFrame(nt4::Nt4BinaryFrame{
                    -1, srv_us, static_cast<int32_t>(nt4::Nt4TypeId::kInt),
                    tx_us});
                auto rws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, rmp.data(),
                                              rmp.size(), false);
                ::send(cfd, rws.data(), rws.size(), 0);
                continue;
              }
              auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
              if (it == pubuid_to_name.end()) continue;
              if (it->second == "/vision/demo" &&
                  std::holds_alternative<bool>(df.value)) {
                std::lock_guard lk(nt_mu);
                received_demo = std::get<bool>(df.value);
              } else if (it->second == "/vision/replay" &&
                         std::holds_alternative<bool>(df.value)) {
                std::lock_guard lk(nt_mu);
                received_replay = std::get<bool>(df.value);
              } else if (it->second == "/vision/source" &&
                         std::holds_alternative<std::string>(df.value)) {
                std::lock_guard lk(nt_mu);
                received_source = std::get<std::string>(df.value);
              } else if (it->second == "/vision/fused/observation" &&
                         std::holds_alternative<std::vector<uint8_t>>(df.value)) {
                const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                if (auto dec = nt4::DecodeWpilibVisionObservationStruct(
                        raw.data(), raw.size())) {
                  if (dec->valid) {
                    std::lock_guard lk(nt_mu);
                    received_fused_obs = *dec;
                  }
                }
              } else if (it->second == "/vision/fused/has_target" &&
                         std::holds_alternative<bool>(df.value) &&
                         std::get<bool>(df.value)) {
                fused_updates.fetch_add(1, std::memory_order_relaxed);
              }
            }
          }
        }
      }
      ::close(cfd);
    }
  });

  // 4a. Default --replay MUST keep NT4 disabled (even if persisted/default
  //     nt4_config.enabled=true) and reject POST /api/nt4 {"enabled":true}.
  {
    ServerConfig def_cfg;
    def_cfg.bind_address = "127.0.0.1";
    def_cfg.port = 0;
    def_cfg.replay_dir = replay_dir;
    def_cfg.replay_fps = 25.0;
    def_cfg.replay_loop = true;
    def_cfg.replay_publish_nt = false;
    def_cfg.field_layout_path = "demo-arena";
    def_cfg.config_path = tmp_root / "replay_default_cfg.json";
    def_cfg.record_dir = tmp_root / "out_rec_default";
    def_cfg.load_persisted_config = false;
    def_cfg.nt4_config.enabled = true;
    def_cfg.nt4_config.server_host = "127.0.0.1";
    def_cfg.nt4_config.server_port = nt_port;
    def_cfg.nt4_config.reconnect_interval_ms = 50;

    VisionServer def_srv(def_cfg);
    ASSERT_TRUE(def_srv.Start());
    const uint16_t def_port = def_srv.bound_port();
    bool def_ready = false;
    nlohmann::json def_st;
    for (int i = 0; i < 120; ++i) {
      auto r = DoHttp(def_port, "GET", "/api/state");
      ASSERT_EQ(r.status, 200);
      def_st = nlohmann::json::parse(r.body);
      if (def_st["cameras"].size() == 2u &&
          def_st["fusion"]["valid"].get<bool>()) {
        def_ready = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    ASSERT_TRUE(def_ready) << def_st.dump(2);
    EXPECT_TRUE(def_st["replay_mode"].get<bool>());
    EXPECT_FALSE(def_st["nt4"]["enabled"].get<bool>());
    EXPECT_FALSE(def_st["nt4"]["connected"].get<bool>());
    EXPECT_EQ(nt_connections.load(std::memory_order_relaxed), 0);
    EXPECT_EQ(fused_updates.load(std::memory_order_relaxed), 0);

    auto enable_nt =
        DoHttp(def_port, "POST", "/api/nt4", R"({"enabled":true})");
    EXPECT_EQ(enable_nt.status, 400);
    EXPECT_NE(enable_nt.body.find("--replay-publish-nt"), std::string::npos);
    EXPECT_EQ(nt_connections.load(std::memory_order_relaxed), 0);
    def_srv.Stop();
  }

  // 4b. Explicit replay_publish_nt=true (--replay-publish-nt) publishes to NT4
  //     tagged as source="replay" / ObservationSource::kReplay.
  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.replay_dir = replay_dir;
  cfg.replay_fps = 25.0;
  cfg.replay_loop = true;
  cfg.replay_publish_nt = true;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = tmp_root / "replay_cfg.json";
  cfg.record_dir = tmp_root / "out_rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = nt_port;
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    CaptureDevice d;
    d.id = "unexpected-usb";
    d.stable_key = "unexpected-usb";
    d.name = "unexpected-usb";
    return {d};
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  ASSERT_GT(port, 0u);

  nlohmann::json st;
  bool ready = false;
  for (int i = 0; i < 160; ++i) {
    auto r = DoHttp(port, "GET", "/api/state");
    ASSERT_EQ(r.status, 200);
    st = nlohmann::json::parse(r.body);
    bool have_obs = false;
    {
      std::lock_guard lk(nt_mu);
      have_obs = received_fused_obs.has_value() && received_replay.has_value() &&
                 received_source.has_value();
    }
    if (st["cameras"].size() == 2u &&
        st["cameras"][0]["frames_processed"].get<uint64_t>() >= 1u &&
        st["cameras"][1]["frames_processed"].get<uint64_t>() >= 1u &&
        st["fusion"]["valid"].get<bool>() &&
        st["fusion"]["contributing_cameras"].size() == 2u &&
        fused_updates.load(std::memory_order_relaxed) >= 1 && have_obs) {
      ready = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(30));
  }
  ASSERT_TRUE(ready) << "state=" << st.dump(2);

  {
    std::lock_guard lk(nt_mu);
    ASSERT_TRUE(received_demo.has_value());
    EXPECT_FALSE(*received_demo);
    ASSERT_TRUE(received_replay.has_value());
    EXPECT_TRUE(*received_replay);
    ASSERT_TRUE(received_source.has_value());
    EXPECT_EQ(*received_source, "replay");
    ASSERT_TRUE(received_fused_obs.has_value());
    EXPECT_TRUE(received_fused_obs->valid);
    EXPECT_EQ(received_fused_obs->source, nt4::ObservationSource::kReplay);
  }

  EXPECT_TRUE(st["replay_mode"].get<bool>());
  EXPECT_FALSE(st["demo_mode"].get<bool>());
  EXPECT_EQ(st["cameras"].size(), 2u);
  EXPECT_TRUE(st["cameras"][0]["calibrated_for_resolution"].get<bool>());
  EXPECT_TRUE(st["cameras"][1]["calibrated_for_resolution"].get<bool>());
  EXPECT_NEAR(st["fusion"]["pose_2d"]["x_m"].get<double>(), 2.2, 0.20);
  EXPECT_NEAR(st["fusion"]["pose_2d"]["y_m"].get<double>(), 4.0, 0.20);
  // FrameRecorder auto-recording stays disabled during replay.
  EXPECT_EQ(st["recording"]["frames_written"].get<uint64_t>(), 0u);

  // Hotplug rescan and fault simulation must not add live devices or enable sim faults.
  auto rescan_r = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
  ASSERT_EQ(rescan_r.status, 200);
  EXPECT_EQ(nlohmann::json::parse(rescan_r.body)["cameras"].size(), 2u);
  EXPECT_EQ(DoHttp(port, "POST", "/api/sim/fault", R"({"scenario":"unplug"})").status,
            403);

  // WebSocket VIS2 binary streaming delivers real JPEG frames from replay.
  {
    const int ws_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    ASSERT_GE(ws_fd, 0);
    sockaddr_in waddr{};
    waddr.sin_family = AF_INET;
    waddr.sin_port = htons(port);
    waddr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    ASSERT_EQ(::connect(ws_fd, reinterpret_cast<sockaddr*>(&waddr), sizeof(waddr)),
              0);
    const std::string ws_req =
        "GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
        "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n";
    ::send(ws_fd, ws_req.data(), ws_req.size(), 0);
    timeval tv{.tv_sec = 2, .tv_usec = 0};
    ::setsockopt(ws_fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    std::vector<uint8_t> raw;
    uint8_t tmp[65536];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
      const ssize_t n = ::recv(ws_fd, tmp, sizeof(tmp), 0);
      ASSERT_GT(n, 0);
      raw.insert(raw.end(), tmp, tmp + n);
      hdr_end = std::string(raw.begin(), raw.end()).find("\r\n\r\n");
    }
    raw.erase(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(hdr_end + 4));

    bool got_vis2_jpeg = false;
    for (int tries = 0; tries < 60 && !got_vis2_jpeg; ++tries) {
      nt4::WsFrame wf;
      while (nt4::TryDecodeWsFrame(raw, wf)) {
        if (wf.opcode == nt4::WsOpcode::kBinary &&
            wf.payload.size() >= kVis2HeaderBytes) {
          uint32_t magic = 0, flags = 0, jlen = 0, plen = 0;
          std::memcpy(&magic, wf.payload.data() + 0, 4);
          std::memcpy(&flags, wf.payload.data() + 4, 4);
          std::memcpy(&jlen, wf.payload.data() + 16, 4);
          std::memcpy(&plen, wf.payload.data() + 20, 4);
          if (magic == kVis2Magic && (flags & kVis2FlagJpeg) != 0 && plen > 100) {
            EXPECT_EQ(wf.payload[kVis2HeaderBytes + jlen], 0xFFu);
            EXPECT_EQ(wf.payload[kVis2HeaderBytes + jlen + 1], 0xD8u);
            got_vis2_jpeg = true;
            break;
          }
        }
      }
      if (got_vis2_jpeg) break;
      const ssize_t n = ::recv(ws_fd, tmp, sizeof(tmp), 0);
      if (n <= 0) break;
      raw.insert(raw.end(), tmp, tmp + n);
    }
    EXPECT_TRUE(got_vis2_jpeg);
    ::close(ws_fd);
  }

  srv.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest, SwapPipelineStagesViaHttpConfigEmitsColorAndMlObjectsAndPersists) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_stages_swap_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.fps = 30.0;
  cfg.config_path = tmp_root / "cfg.json";
  cfg.record_dir = tmp_root / "rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  {
    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();
    ASSERT_GT(port, 0u);

    nlohmann::json st;
    for (int i = 0; i < 80; ++i) {
      auto r = DoHttp(port, "GET", "/api/state");
      ASSERT_EQ(r.status, 200);
      st = nlohmann::json::parse(r.body);
      if (!st["cameras"].empty() &&
          st["cameras"][0]["frames_processed"].get<uint64_t>() >= 1u) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    ASSERT_EQ(st["cameras"].size(), 1u);
    ASSERT_GE(st["cameras"][0]["frames_processed"].get<uint64_t>(), 1u);
    EXPECT_FALSE(st["replay_mode"].get<bool>());
    EXPECT_FALSE(st.contains("demo_objects_enabled"));
    {
      auto legacy_resp = DoHttp(port, "GET", "/api/status");
      ASSERT_EQ(legacy_resp.status, 200);
      const auto legacy = nlohmann::json::parse(legacy_resp.body);
      EXPECT_FALSE(legacy.contains("demo_objects_enabled"));
    }
    const std::string key0 = st["cameras"][0]["stable_key"].get<std::string>();
    ASSERT_EQ(st["cameras"][0]["pipeline_stages"].size(), 1u);
    EXPECT_EQ(st["cameras"][0]["pipeline_stages"][0]["kind"], "apriltag");
    ASSERT_FALSE(st["cameras"][0]["latest_result"].is_null());
    ASSERT_TRUE(st["cameras"][0]["latest_result"]["objects"].is_array());
    EXPECT_TRUE(st["cameras"][0]["latest_result"]["objects"].empty());

    // Invalid pipeline_stages payloads must fail closed with HTTP 400.
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
                     R"({"pipeline_stages":"not-an-array"})")
                  .status,
              400);
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
                     R"({"pipeline_stages":[{"id":"bad","kind":"unknown_kind"}]})")
                  .status,
              400);
    EXPECT_EQ(
        DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
               R"({"pipeline_stages":[{"id":"ml","kind":"ml_object","config":{"runtime":"missing_rt"}}]})")
            .status,
        400);

    const uint64_t seq_before =
        st["cameras"][0]["latest_result"]["sequence"].get<uint64_t>();

    // Swap in color (luma) + ml_object (stub) + apriltag stages on running server.
    const nlohmann::json swap_patch = {
        {"pipeline_stages",
         {
             {{"id", "apriltag"}, {"kind", "apriltag"}, {"enabled", true}},
             {{"id", "bright_blobs"},
              {"kind", "color"},
              {"enabled", true},
              {"config",
               {{"label", "bright_blob"},
                {"color_space", "luma"},
                {"luma_min", 200},
                {"luma_max", 255},
                {"min_area_px", 16},
                {"decimate", 2},
                {"max_detections", 4}}}},
             {{"id", "ml_stub"},
              {"kind", "ml_object"},
              {"enabled", true},
              {"config",
               {{"runtime", "stub"},
                {"confidence_threshold", 0.5},
                {"options",
                 {{"detections",
                   nlohmann::json::array({{
                       {"class_id", 7},
                       {"label", "coral_stub"},
                       {"confidence", 0.93},
                       {"bbox_norm", {0.25, 0.4, 0.15, 0.2}},
                   }})}}}}}},
         }},
    };
    auto swap_resp = DoHttp(port, "POST", "/api/cameras/" + key0 + "/config",
                            swap_patch.dump());
    ASSERT_EQ(swap_resp.status, 200) << swap_resp.body;
    auto swap_st = nlohmann::json::parse(swap_resp.body);
    ASSERT_EQ(swap_st["cameras"][0]["pipeline_stages"].size(), 3u);
    EXPECT_EQ(swap_st["cameras"][0]["pipeline_stages"][1]["kind"], "color");
    EXPECT_EQ(swap_st["cameras"][0]["pipeline_stages"][2]["kind"], "ml_object");

    nlohmann::json after;
    bool saw_objects = false;
    for (int i = 0; i < 80; ++i) {
      auto r = DoHttp(port, "GET", "/api/state");
      ASSERT_EQ(r.status, 200);
      after = nlohmann::json::parse(r.body);
      const auto& res = after["cameras"][0]["latest_result"];
      if (!res.is_null() && res["sequence"].get<uint64_t>() > seq_before &&
          res["objects"].size() >= 2u) {
        bool has_blob = false;
        bool has_ml = false;
        for (const auto& obj : res["objects"]) {
          if (obj["label"] == "bright_blob" &&
              obj["kind"].get<uint32_t>() ==
                  static_cast<uint32_t>(DetectionKind::kColorBlob)) {
            has_blob = true;
          }
          if (obj["label"] == "coral_stub" &&
              obj["kind"].get<uint32_t>() ==
                  static_cast<uint32_t>(DetectionKind::kObject2D)) {
            has_ml = true;
          }
        }
        if (has_blob && has_ml) {
          saw_objects = true;
          break;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    ASSERT_TRUE(saw_objects) << after["cameras"][0]["latest_result"].dump(2);
    EXPECT_TRUE(after["cameras"][0]["latest_result"]["pose"]["valid"].get<bool>());

    // Save config and verify pipeline_stages persist across restart.
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
    srv.Stop();
  }

  {
    ServerConfig cfg2 = cfg;
    cfg2.load_persisted_config = true;
    VisionServer srv2(cfg2);
    ASSERT_TRUE(srv2.Start());
    const uint16_t port2 = srv2.bound_port();
    nlohmann::json st2;
    bool saw_after_restart = false;
    for (int i = 0; i < 80; ++i) {
      auto r = DoHttp(port2, "GET", "/api/state");
      ASSERT_EQ(r.status, 200);
      st2 = nlohmann::json::parse(r.body);
      const auto& res = st2["cameras"][0]["latest_result"];
      if (!res.is_null() && res["objects"].size() >= 2u) {
        saw_after_restart = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    ASSERT_TRUE(saw_after_restart);
    EXPECT_EQ(st2["cameras"][0]["pipeline_stages"].size(), 3u);
    srv2.Stop();
  }

  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest,
     UnknownStageKindFaultsCameraWithoutCrashingBootAndStageCapEnforced) {
  const auto tmp_dir =
      TestTempBaseDir() / "vision_bad_stage_boot_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto cfg_path = tmp_dir / "vision_config.json";

  // Config file contains an unknown stage kind ("colour") on demo camera 0.
  // VisionServer must still start cleanly, mark that camera status="fault"
  // with a clear reason, and keep sibling cameras healthy.
  {
    std::ofstream out(cfg_path);
    out << R"({
      "schema_version": 1,
      "cameras": {
        "usb-macmini-port1": {
          "stable_key": "usb-macmini-port1",
          "name": "front-left",
          "extrinsics": {
            "x_m": 0.26, "y_m": 0.22, "z_m": 0.48,
            "roll_deg": 0.0, "pitch_deg": -8.0, "yaw_deg": 8.0
          },
          "pipeline_stages": [
            {"id": "bad", "kind": "colour", "enabled": true}
          ]
        }
      }
    })";
  }

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 2;
  cfg.nt4_config.enabled = false;
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = true;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  auto st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  ASSERT_EQ(st["cameras"].size(), 2u);
  EXPECT_EQ(st["cameras"][0]["status"], "fault");
  EXPECT_NE(st["cameras"][0]["fault_message"].get<std::string>().find("colour"),
            std::string::npos);
  EXPECT_NE(st["cameras"][1]["status"], "fault");

  // Stage count cap (> kMaxPipelineStages) must be rejected with HTTP 400.
  nlohmann::json too_many = nlohmann::json::array();
  for (size_t i = 0; i <= kMaxPipelineStages; ++i) {
    too_many.push_back({{"id", "s" + std::to_string(i)},
                        {"kind", "apriltag"},
                        {"enabled", true}});
  }
  auto cap_resp = DoHttp(
      port, "POST", "/api/cameras/usb-macmini-port1/config",
      nlohmann::json{{"pipeline_stages", too_many}}.dump());
  EXPECT_EQ(cap_resp.status, 400);

  // Config import with unknown stage kind must fail with HTTP 400.
  auto bad_imp = DoHttp(
      port, "POST", "/api/config/import",
      R"({"schema_version":1,"cameras":{"usb-macmini-port1":{"name":"front-left","pipeline_stages":[{"id":"bad","kind":"colour","enabled":true}]}}})");
  EXPECT_EQ(bad_imp.status, 400);

  // Repairing the faulted camera via valid HTTP /config restores normal status.
  auto fix_resp = DoHttp(
      port, "POST", "/api/cameras/usb-macmini-port1/config",
      R"({"pipeline_stages":[{"id":"apriltag","kind":"apriltag","enabled":true}]})");
  ASSERT_EQ(fix_resp.status, 200) << fix_resp.body;
  auto fixed_st = nlohmann::json::parse(fix_resp.body);
  EXPECT_NE(fixed_st["cameras"][0]["status"], "fault");

  // Empty stage list or all-disabled stage list must be rejected with HTTP 400.
  for (const std::string& bad_stages : {
           std::string(R"({"pipeline_stages":[]})"),
           std::string(R"({"pipeline_stages":[{"id":"at","kind":"apriltag","enabled":false}]})"),
           std::string(R"({"pipeline_stages":[{"id":"at","kind":"apriltag","enabled":false},{"id":"c","kind":"color","enabled":false}]})"),
       }) {
    auto resp = DoHttp(port, "POST", "/api/cameras/usb-macmini-port1/config",
                       bad_stages);
    EXPECT_EQ(resp.status, 400) << bad_stages;
  }

  // Non-AprilTag color-only camera must be accepted, run cleanly with
  // pose_capable=false and pose.valid=false (pose_trust="no_apriltag").
  auto color_resp = DoHttp(
      port, "POST", "/api/cameras/usb-macmini-port1/config",
      R"({"pipeline_stages":[{"id":"c","kind":"color","enabled":true}]})");
  ASSERT_EQ(color_resp.status, 200) << color_resp.body;
  auto color_st = nlohmann::json::parse(color_resp.body);
  ASSERT_FALSE(color_st["cameras"].empty());
  EXPECT_EQ(color_st["cameras"][0]["pose_capable"], false);
  EXPECT_NE(color_st["cameras"][0]["status"], "fault");
  const auto color_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  nlohmann::json color_cam;
  while (std::chrono::steady_clock::now() < color_deadline) {
    auto st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    color_cam = st["cameras"][0];
    if (color_cam.contains("latest_result") &&
        color_cam["latest_result"].is_object() &&
        color_cam["latest_result"].value("pose_trust", "") == "no_apriltag") {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_EQ(color_cam["pose_capable"], false);
  EXPECT_EQ(color_cam["status"], "ok");
  ASSERT_TRUE(color_cam["latest_result"].is_object());
  EXPECT_EQ(color_cam["latest_result"]["pose"]["valid"], false);
  EXPECT_EQ(color_cam["latest_result"]["pose_trust"], "no_apriltag");

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, AbsentMountSurvivesAllRoutesUntilSixValidFieldsSupplied) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_absent_mount_prop";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  const auto cfg_path = tmp_root / "vision_config.json";
  const nlohmann::json raw_cfg = {
      {"schema_version", 1},
      {"match_lock", false},
      {"cameras",
       {{"usb-macmini-port1",
         {{"stable_key", "usb-macmini-port1"},
          {"name", "front-left"},
          {"requested_mode", {{"width", 640}, {"height", 360}, {"fps", 15.0}}},
          {"extrinsics", {{"x_m", 99.0}, {"y_m", 0.2}, {"z_m", 0.5}}},
          {"calibrations",
           {{"640x360",
             {{"distortion_model", "brown_conrady"},
              {"width", 640},
              {"height", 360},
              {"fx", 340.0},
              {"fy", 340.0},
              {"cx", 320.0},
              {"cy", 180.0},
              {"k1", -0.06},
              {"k2", 0.015},
              {"reproj_error_px", 0.15}}}}}}}}},
  };
  { std::ofstream(cfg_path) << raw_cfg.dump(2); }

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_root / "rec1";
  cfg.load_persisted_config = true;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  uint16_t port = srv.bound_port();

  auto wait_for_frame = [&](uint16_t p) {
    nlohmann::json st;
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(15);
    while (std::chrono::steady_clock::now() < deadline) {
      st = nlohmann::json::parse(DoHttp(p, "GET", "/api/state").body);
      if (!st["cameras"].empty() &&
          st["cameras"][0]["frames_processed"].get<uint64_t>() >= 1u &&
          !st["fusion"]["per_camera_poses"].empty()) {
        return st;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return st;
  };

  auto assert_absent_and_no_pose = [&](uint16_t p, const std::string& label) {
    const auto st = nlohmann::json::parse(DoHttp(p, "GET", "/api/state").body);
    ASSERT_EQ(st["cameras"].size(), 1u) << label;
    const auto& cam = st["cameras"][0];
    EXPECT_TRUE(cam["extrinsics"].is_null()) << label;
    EXPECT_FALSE(cam["extrinsics_valid"].get<bool>()) << label;
    EXPECT_FALSE(cam["extrinsics_error"].get<std::string>().empty()) << label;
    if (!cam["latest_result"].is_null()) {
      EXPECT_FALSE(cam["latest_result"]["pose"]["valid"].get<bool>()) << label;
    }
    EXPECT_FALSE(st["fusion"]["valid"].get<bool>()) << label;
    ASSERT_FALSE(st["fusion"]["per_camera_poses"].empty()) << label;
    EXPECT_EQ(st["fusion"]["per_camera_poses"][0]["exclude_reason"],
              "invalid_extrinsics")
        << label;
  };

  (void)wait_for_frame(port);
  assert_absent_and_no_pose(port, "initial");

  // Matrix of incomplete / out-of-range / non-finite / flag-spoofing payloads.
  std::vector<std::pair<std::string, nlohmann::json>> bad_ext_objs = {
      {"empty", nlohmann::json::object()},
      {"single_yaw", {{"yaw_deg", 5.0}}},
      {"null_ext", nullptr},
      {"flag_only_true", {{"extrinsics_valid", true}}},
      {"flag_true_partial",
       {{"extrinsics_valid", true}, {"x_m", 0.25}, {"y_m", 0.1}, {"z_m", 0.5}}},
      {"out_of_range_x",
       {{"x_m", 20.5},
        {"y_m", 0.1},
        {"z_m", 0.45},
        {"roll_deg", 0.0},
        {"pitch_deg", -5.0},
        {"yaw_deg", 0.0}}},
      {"out_of_range_z",
       {{"x_m", 0.25},
        {"y_m", 0.1},
        {"z_m", -21.0},
        {"roll_deg", 0.0},
        {"pitch_deg", -5.0},
        {"yaw_deg", 0.0}}},
      {"nan_string",
       {{"x_m", 0.25},
        {"y_m", 0.1},
        {"z_m", 0.45},
        {"roll_deg", 0.0},
        {"pitch_deg", -5.0},
        {"yaw_rad", "NaN"}}},
      {"null_field",
       {{"x_m", 0.25},
        {"y_m", 0.1},
        {"z_m", 0.45},
        {"roll_deg", nullptr},
        {"pitch_deg", -5.0},
        {"yaw_deg", 0.0}}},
      {"string_y",
       {{"x_m", 0.25},
        {"y_m", "0.1"},
        {"z_m", 0.45},
        {"roll_deg", 0.0},
        {"pitch_deg", -5.0},
        {"yaw_deg", 0.0}}},
  };
  for (const char* missing_key :
       {"x_m", "y_m", "z_m", "roll_deg", "pitch_deg", "yaw_deg"}) {
    nlohmann::json subset = {
        {"x_m", 0.25},     {"y_m", 0.1},      {"z_m", 0.45},
        {"roll_deg", 0.0}, {"pitch_deg", -5.0}, {"yaw_deg", 10.0},
    };
    subset.erase(missing_key);
    bad_ext_objs.emplace_back(std::string("missing_") + missing_key,
                              std::move(subset));
  }

  // Snapshot exported base config so /api/config/import tests keep the
  // camera's calibration intact when testing absent/null/omitted extrinsics.
  const nlohmann::json base_export =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/config/export").body);
  const nlohmann::json base_cam_export =
      base_export.at("cameras").at("usb-macmini-port1");

  for (const auto& [label, ext_payload] : bad_ext_objs) {
    // 1. POST /api/cameras/<key>/extrinsics
    nlohmann::json ext_route_body =
        (ext_payload.is_object() && ext_payload.contains("extrinsics_valid"))
            ? ext_payload
            : nlohmann::json{{"extrinsics", ext_payload}};
    auto r_ext = DoHttp(port, "POST",
                        "/api/cameras/usb-macmini-port1/extrinsics",
                        ext_route_body.dump());
    EXPECT_EQ(r_ext.status, 400) << "extrinsics " << label << ": " << r_ext.body;
    assert_absent_and_no_pose(port, "after /extrinsics " + label);

    // 2. POST /api/cameras/<key>/config
    nlohmann::json cfg_route_body =
        (ext_payload.is_object() && ext_payload.contains("extrinsics_valid") &&
         !ext_payload.contains("x_m"))
            ? ext_payload
            : nlohmann::json{{"extrinsics", ext_payload}};
    if (ext_payload.is_object() && ext_payload.contains("extrinsics_valid") &&
        ext_payload.contains("x_m")) {
      nlohmann::json stripped = ext_payload;
      stripped.erase("extrinsics_valid");
      cfg_route_body = {{"extrinsics", stripped}, {"extrinsics_valid", true}};
    }
    auto r_cfg = DoHttp(port, "POST", "/api/cameras/usb-macmini-port1/config",
                        cfg_route_body.dump());
    EXPECT_EQ(r_cfg.status, 400) << "config " << label << ": " << r_cfg.body;
    assert_absent_and_no_pose(port, "after /config " + label);

    // 3. POST /api/config/import
    nlohmann::json import_cam = base_cam_export;
    import_cam.erase("extrinsics");
    import_cam.erase("extrinsics_valid");
    if (ext_payload.is_object() && ext_payload.contains("extrinsics_valid") &&
        !ext_payload.contains("x_m")) {
      import_cam["extrinsics_valid"] = true;
    } else if (ext_payload.is_object() &&
               ext_payload.contains("extrinsics_valid") &&
               ext_payload.contains("x_m")) {
      nlohmann::json stripped = ext_payload;
      stripped.erase("extrinsics_valid");
      import_cam["extrinsics"] = stripped;
      import_cam["extrinsics_valid"] = true;
    } else {
      import_cam["extrinsics"] = ext_payload;
    }
    nlohmann::json imp_body = base_export;
    imp_body["cameras"]["usb-macmini-port1"] = import_cam;
    auto r_imp = DoHttp(port, "POST", "/api/config/import", imp_body.dump());
    if (ext_payload.is_null()) {
      // Explicit "extrinsics": null imports cleanly as absent mount.
      EXPECT_EQ(r_imp.status, 200) << "import null: " << r_imp.body;
    } else {
      EXPECT_EQ(r_imp.status, 400) << "import " << label << ": " << r_imp.body;
    }
    assert_absent_and_no_pose(port, "after /import " + label);
  }

  // Omitting "extrinsics" in /config and /api/config/import also leaves absent
  // mount absent!
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/usb-macmini-port1/config",
                   R"({"name":"front-left-renamed"})")
                .status,
            200);
  assert_absent_and_no_pose(port, "after /config omitting extrinsics");
  {
    nlohmann::json omitted_imp = base_export;
    omitted_imp["cameras"]["usb-macmini-port1"].erase("extrinsics");
    omitted_imp["cameras"]["usb-macmini-port1"].erase("extrinsics_valid");
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/config/import", omitted_imp.dump()).status,
        200);
  }
  assert_absent_and_no_pose(port, "after /import omitting extrinsics");

  // Save + restart preserves absent mount and blocks pose publishing.
  ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
  srv.Stop();

  cfg.record_dir = tmp_root / "rec2";
  VisionServer srv2(cfg);
  ASSERT_TRUE(srv2.Start());
  const uint16_t port2 = srv2.bound_port();
  (void)wait_for_frame(port2);
  assert_absent_and_no_pose(port2, "after save + restart");

  // ONLY supplying all 6 finite in-range values (including mixed rad/deg) clears
  // the absent mount and restores valid pose publishing & fusion.
  auto repair_resp = DoHttp(
      port2, "POST", "/api/cameras/usb-macmini-port1/extrinsics",
      R"({"x_m":0.26,"y_m":0.22,"z_m":0.48,"roll_rad":0.0,"pitch_deg":-12.0,"yaw_rad":0.13962634})");
  ASSERT_EQ(repair_resp.status, 200) << repair_resp.body;
  const auto repaired_st = nlohmann::json::parse(repair_resp.body);
  EXPECT_TRUE(repaired_st["cameras"][0]["extrinsics_valid"].get<bool>());
  EXPECT_FALSE(repaired_st["cameras"][0]["extrinsics"].is_null());
  EXPECT_FALSE(repaired_st["cameras"][0].contains("raw_invalid_extrinsics"));

  // Wait on processed frames rather than a tight 1.6 s wall-clock loop so
  // sanitizer slowdowns do not flake: require valid pose + fusion recovery
  // within 10 further processed frames after the mount POST (with a generous
  // outer safety deadline to prevent hangs).
  const uint64_t frames_at_repair =
      repaired_st["cameras"][0]["frames_processed"].get<uint64_t>();
  const auto recovery_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(15);
  bool recovered = false;
  uint64_t last_frames = frames_at_repair;
  std::string last_diag;
  while (std::chrono::steady_clock::now() < recovery_deadline) {
    const auto st =
        nlohmann::json::parse(DoHttp(port2, "GET", "/api/state").body);
    last_frames = st["cameras"][0]["frames_processed"].get<uint64_t>();
    if (st["fusion"]["valid"].get<bool>() &&
        !st["cameras"][0]["latest_result"].is_null() &&
        st["cameras"][0]["latest_result"]["pose"]["valid"].get<bool>()) {
      recovered = true;
      break;
    }
    if (!st["fusion"]["per_camera_poses"].empty()) {
      const auto& pc = st["fusion"]["per_camera_poses"][0];
      last_diag = "exclude=" + pc.value("exclude_reason", "") +
                  " age_ms=" + std::to_string(pc.value("frame_age_ms", -1.0));
    }
    if (last_frames >= frames_at_repair + 10u) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(recovered)
      << "did not recover valid pose within 10 processed frames (at_repair="
      << frames_at_repair << ", last=" << last_frames << ", " << last_diag
      << ")";

  srv2.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest, InvalidPipelineStagesPreservedAcrossSaveAndRestart) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_stage_save_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);
  const auto cfg_path = tmp_root / "vision_config.json";

  const nlohmann::json raw_cfg = {
      {"schema_version", 1},
      {"match_lock", false},
      {"cameras",
       {{"usb-macmini-port1",
         {{"stable_key", "usb-macmini-port1"},
          {"name", "front-left"},
          {"extrinsics",
           {{"x_m", 0.26},
            {"y_m", 0.22},
            {"z_m", 0.48},
            {"roll_deg", 0.0},
            {"pitch_deg", -8.0},
            {"yaw_deg", 8.0}}},
          {"pipeline_stages",
           {{{"id", "apriltag"}, {"kind", "apriltag"}, {"enabled", true}},
            {{"id", "bad_color"}, {"kind", "colour"}, {"enabled", true}}}}}}}},
  };
  { std::ofstream(cfg_path) << raw_cfg.dump(2); }

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_root / "rec1";
  cfg.load_persisted_config = true;
  cfg.nt4_config.enabled = false;

  {
    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    ASSERT_EQ(st["cameras"].size(), 1u);
    EXPECT_EQ(st["cameras"][0]["status"], "fault");
    EXPECT_NE(st["cameras"][0]["fault_message"].get<std::string>().find("colour"),
              std::string::npos);

    // Unrelated fusion update + save MUST preserve the exact invalid
    // pipeline_stages array on disk (NOT overwrite with []) and retain warning.
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/fusion", R"({"disagreement_threshold_m":0.4})")
            .status,
        200);
    auto save_r = DoHttp(port, "POST", "/api/config/save", "{}");
    ASSERT_EQ(save_r.status, 200);
    const auto save_st = nlohmann::json::parse(save_r.body);
    ASSERT_TRUE(save_st["config_warnings"].is_array());
    EXPECT_FALSE(save_st["config_warnings"].empty());

    nlohmann::json disk_json;
    { std::ifstream(cfg_path) >> disk_json; }
    const auto& disk_stages =
        disk_json.at("cameras").at("usb-macmini-port1").at("pipeline_stages");
    ASSERT_TRUE(disk_stages.is_array());
    ASSERT_EQ(disk_stages.size(), 2u);
    EXPECT_EQ(disk_stages[0].at("kind"), "apriltag");
    EXPECT_EQ(disk_stages[1].at("kind"), "colour");
    srv.Stop();
  }

  // Restart on saved file preserves fault and entries until repaired.
  {
    cfg.record_dir = tmp_root / "rec2";
    VisionServer srv2(cfg);
    ASSERT_TRUE(srv2.Start());
    const uint16_t port2 = srv2.bound_port();
    const auto st2 =
        nlohmann::json::parse(DoHttp(port2, "GET", "/api/state").body);
    EXPECT_EQ(st2["cameras"][0]["status"], "fault");
    EXPECT_NE(
        st2["cameras"][0]["fault_message"].get<std::string>().find("colour"),
        std::string::npos);

    auto fix_r = DoHttp(
        port2, "POST", "/api/cameras/usb-macmini-port1/config",
        R"({"pipeline_stages":[{"id":"apriltag","kind":"apriltag","enabled":true}]})");
    ASSERT_EQ(fix_r.status, 200) << fix_r.body;
    const auto fixed_st = nlohmann::json::parse(fix_r.body);
    EXPECT_NE(fixed_st["cameras"][0]["status"], "fault");
    EXPECT_TRUE(fixed_st["config_warnings"].empty());
    srv2.Stop();
  }

  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest,
     StageFaultedCameraDoesNotAdvanceFusedHeartbeatAndUpdatesNt4Health) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_stage_nt4_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);
  const auto cfg_path = tmp_root / "vision_config.json";

  const nlohmann::json raw_cfg = {
      {"schema_version", 1},
      {"match_lock", false},
      {"cameras",
       {{"usb-macmini-port1",
         {{"stable_key", "usb-macmini-port1"},
          {"name", "front-left"},
          {"extrinsics",
           {{"x_m", 0.26},
            {"y_m", 0.22},
            {"z_m", 0.48},
            {"roll_deg", 0.0},
            {"pitch_deg", -8.0},
            {"yaw_deg", 8.0}}},
          {"pipeline_stages",
           {{{"id", "bad"}, {"kind", "colour"}, {"enabled", true}}}},
          {"calibrations",
           {{"1280x720",
             {{"distortion_model", "brown_conrady"},
              {"width", 1280},
              {"height", 720},
              {"fx", 680.0},
              {"fy", 680.0},
              {"cx", 640.0},
              {"cy", 360.0},
              {"k1", -0.06},
              {"k2", 0.015},
              {"reproj_error_px", 0.15}}}}}}}}},
  };
  { std::ofstream(cfg_path) << raw_cfg.dump(2); }

  // Minimal local NT4 mock server recording /vision/healthy, /vision/layout_error,
  // and /vision/heartbeat.
  int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(lfd, 0);
  int one = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen), 0);
  const uint16_t nt_port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(lfd, 2), 0);
  {
    const int fl = ::fcntl(lfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(lfd, F_SETFL, fl | O_NONBLOCK);
  }

  std::atomic<bool> nt_stop{false};
  std::mutex nt_mu;
  std::optional<bool> healthy_val;
  std::optional<std::string> layout_err_val;
  std::atomic<int> heartbeat_count{0};
  std::thread nt_thread;
  struct NtGuard {
    std::atomic<bool>& stop;
    int& fd;
    std::thread& th;
    ~NtGuard() {
      stop.store(true, std::memory_order_release);
      if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
        fd = -1;
      }
      if (th.joinable()) th.join();
    }
  } nt_guard{nt_stop, lfd, nt_thread};

  nt_thread = std::thread([&]() {
    int cfd = -1;
    while (!nt_stop.load(std::memory_order_acquire)) {
      pollfd pfd{.fd = lfd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 20) > 0) {
        cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd >= 0) break;
      }
    }
    if (cfd < 0) return;
    const int fl = ::fcntl(cfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(cfd, F_SETFL, fl & ~O_NONBLOCK);
    timeval tv{.tv_sec = 0, .tv_usec = 15000};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string req;
    char hbuf[1024];
    while (!nt_stop.load(std::memory_order_acquire) &&
           req.find("\r\n\r\n") == std::string::npos) {
      const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
      if (n > 0) req.append(hbuf, static_cast<size_t>(n));
      else if (n == 0) { ::close(cfd); return; }
    }
    const auto kpos = req.find("Sec-WebSocket-Key: ");
    const auto kend = req.find("\r\n", kpos);
    const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
        "Connection: Upgrade\r\nSec-WebSocket-Accept: " +
        nt4::ComputeWebSocketAcceptKey(key) +
        "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
    ::send(cfd, resp.data(), resp.size(), 0);

    std::unordered_map<int32_t, std::string> pubuid_to_name;
    std::vector<uint8_t> rx;
    while (!nt_stop.load(std::memory_order_acquire)) {
      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      nt4::WsFrame wf;
      while (nt4::TryDecodeWsFrame(rx, wf)) {
        if (wf.opcode == nt4::WsOpcode::kText) {
          try {
            const auto arr = nlohmann::json::parse(wf.payload.begin(),
                                                   wf.payload.end());
            if (arr.is_array()) {
              for (const auto& msg : arr) {
                if (msg.value("method", "") == "publish" &&
                    msg.contains("params")) {
                  const auto& p = msg["params"];
                  pubuid_to_name[p.value("pubuid", 0)] = p.value("name", "");
                }
              }
            }
          } catch (...) {
          }
        } else if (wf.opcode == nt4::WsOpcode::kBinary) {
          std::vector<nt4::Nt4BinaryFrame> dfs;
          if (nt4::DecodeNt4DataFrames(wf.payload.data(), wf.payload.size(),
                                       dfs)) {
            for (const auto& df : dfs) {
              if (df.topic_id == -1 &&
                  std::holds_alternative<int64_t>(df.value)) {
                const int64_t tx_us = std::get<int64_t>(df.value);
                const int64_t srv_us = steady_now_ns() / 1000LL;
                auto rmp = nt4::EncodeNt4DataFrame(nt4::Nt4BinaryFrame{
                    -1, srv_us, static_cast<int32_t>(nt4::Nt4TypeId::kInt),
                    tx_us});
                auto rws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, rmp.data(),
                                              rmp.size(), false);
                ::send(cfd, rws.data(), rws.size(), 0);
                continue;
              }
              auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
              if (it == pubuid_to_name.end()) continue;
              if (it->second == "/vision/healthy" &&
                  std::holds_alternative<bool>(df.value)) {
                std::lock_guard lk(nt_mu);
                healthy_val = std::get<bool>(df.value);
              } else if (it->second == "/vision/layout_error" &&
                         std::holds_alternative<std::string>(df.value)) {
                std::lock_guard lk(nt_mu);
                layout_err_val = std::get<std::string>(df.value);
              } else if (it->second == "/vision/heartbeat" &&
                         std::holds_alternative<int64_t>(df.value)) {
                heartbeat_count.fetch_add(1, std::memory_order_relaxed);
              }
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.fps = 25.0;
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_root / "rec";
  cfg.load_persisted_config = true;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = nt_port;
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.nt4_enabled_override = true;
  cfg.nt4_host_override = true;
  cfg.nt4_port_override = true;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Wait until RTT sync completes and the stage-faulted camera processes >= 3
  // frames.
  bool fault_observed = false;
  for (int i = 0; i < 150; ++i) {
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    bool have_health = false;
    {
      std::lock_guard lk(nt_mu);
      have_health = healthy_val.has_value() && layout_err_val.has_value();
    }
    if (st["nt4"]["clock_synced"].get<bool>() && !st["cameras"].empty() &&
        st["cameras"][0]["frames_processed"].get<uint64_t>() >= 3u &&
        have_health) {
      fault_observed = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(fault_observed);
  // Allow an extra fusion cycle to verify heartbeat still does not advance.
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  {
    std::lock_guard lk(nt_mu);
    EXPECT_FALSE(healthy_val.value_or(true));
    EXPECT_FALSE(layout_err_val.value_or("").empty());
  }
  EXPECT_EQ(heartbeat_count.load(std::memory_order_relaxed), 0);

  // Repair stages via HTTP /config -> global health, fusion, and fused heartbeat
  // all recover!
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/cameras/usb-macmini-port1/config",
             R"({"pipeline_stages":[{"id":"apriltag","kind":"apriltag","enabled":true}]})")
          .status,
      200);
  bool recovered = false;
  for (int i = 0; i < 150; ++i) {
    std::lock_guard lk(nt_mu);
    if (healthy_val.value_or(false) &&
        layout_err_val.value_or("err").empty() &&
        heartbeat_count.load(std::memory_order_relaxed) >= 2) {
      recovered = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(recovered);

  srv.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest,
     InvalidFusedTickTimestampTracksCaptureDomainNotWallClockNow) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_invalid_ts_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  const FieldLayout layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      760.0, 760.0, 640.0, 360.0, 1280, 720);
  const auto extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -5.0, 0.0);

  std::atomic<int64_t> fake_now_ns{1'000'000'000'000LL};
  ClockFn clock_fn = [&fake_now_ns]() -> int64_t {
    return fake_now_ns.load(std::memory_order_acquire);
  };

  int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(lfd, 0);
  int one = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen), 0);
  const uint16_t nt_port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(lfd, 2), 0);
  {
    const int fl = ::fcntl(lfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(lfd, F_SETFL, fl | O_NONBLOCK);
  }

  std::atomic<bool> nt_stop{false};
  std::atomic<int> rtt_answered{0};
  std::mutex nt_mu;
  struct HasTargetEvent {
    bool valid;
    int64_t wire_ts_us;
  };
  std::vector<HasTargetEvent> has_target_events;
  std::thread nt_thread;
  struct NtGuard {
    std::atomic<bool>& stop;
    int& fd;
    std::thread& th;
    ~NtGuard() {
      stop.store(true, std::memory_order_release);
      if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
        fd = -1;
      }
      if (th.joinable()) th.join();
    }
  } nt_guard{nt_stop, lfd, nt_thread};

  nt_thread = std::thread([&]() {
    int cfd = -1;
    while (!nt_stop.load(std::memory_order_acquire)) {
      pollfd pfd{.fd = lfd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 20) > 0) {
        cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd >= 0) break;
      }
    }
    if (cfd < 0) return;
    const int fl = ::fcntl(cfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(cfd, F_SETFL, fl & ~O_NONBLOCK);
    timeval tv{.tv_sec = 0, .tv_usec = 15000};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string req;
    char hbuf[1024];
    while (!nt_stop.load(std::memory_order_acquire) &&
           req.find("\r\n\r\n") == std::string::npos) {
      const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
      if (n > 0) req.append(hbuf, static_cast<size_t>(n));
      else if (n == 0) { ::close(cfd); return; }
    }
    const auto kpos = req.find("Sec-WebSocket-Key: ");
    const auto kend = req.find("\r\n", kpos);
    const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
        "Connection: Upgrade\r\nSec-WebSocket-Accept: " +
        nt4::ComputeWebSocketAcceptKey(key) +
        "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
    ::send(cfd, resp.data(), resp.size(), 0);

    std::unordered_map<int32_t, std::string> pubuid_to_name;
    std::vector<uint8_t> rx;
    while (!nt_stop.load(std::memory_order_acquire)) {
      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      nt4::WsFrame wf;
      while (nt4::TryDecodeWsFrame(rx, wf)) {
        if (wf.opcode == nt4::WsOpcode::kText) {
          try {
            const auto arr = nlohmann::json::parse(wf.payload.begin(),
                                                   wf.payload.end());
            if (arr.is_array()) {
              for (const auto& msg : arr) {
                if (msg.value("method", "") == "publish" &&
                    msg.contains("params")) {
                  const auto& p = msg["params"];
                  pubuid_to_name[p.value("pubuid", 0)] = p.value("name", "");
                }
              }
            }
          } catch (...) {
          }
        } else if (wf.opcode == nt4::WsOpcode::kBinary) {
          std::vector<nt4::Nt4BinaryFrame> dfs;
          if (nt4::DecodeNt4DataFrames(wf.payload.data(), wf.payload.size(),
                                       dfs)) {
            for (const auto& df : dfs) {
              if (df.topic_id == -1 &&
                  std::holds_alternative<int64_t>(df.value)) {
                const int64_t tx_us = std::get<int64_t>(df.value);
                const int64_t srv_us = clock_fn() / 1000LL;
                auto rmp = nt4::EncodeNt4DataFrame(nt4::Nt4BinaryFrame{
                    -1, srv_us, static_cast<int32_t>(nt4::Nt4TypeId::kInt),
                    tx_us});
                auto rws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, rmp.data(),
                                              rmp.size(), false);
                ::send(cfd, rws.data(), rws.size(), 0);
                rtt_answered.fetch_add(1, std::memory_order_release);
                continue;
              }
              auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
              if (it != pubuid_to_name.end() &&
                  it->second == "/vision/fused/has_target" &&
                  std::holds_alternative<bool>(df.value)) {
                std::lock_guard lk(nt_mu);
                has_target_events.push_back(
                    {std::get<bool>(df.value), df.timestamp_us});
              }
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  class ManualFrameSource final : public CameraSource {
   public:
    explicit ManualFrameSource(CameraSourceConfig cfg) : cfg_(std::move(cfg)) {}
    ~ManualFrameSource() override { Stop(); }
    uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string device_id() const override { return cfg_.device_path; }
    std::string name() const override { return cfg_.name; }
    std::string stable_key() const override { return cfg_.stable_key; }
    std::vector<CameraMode> SupportedModes() const override {
      return {{1280, 720, 30.0, PixelFormat::kGray8}};
    }
    CameraMode CurrentMode() const override {
      return {1280, 720, 30.0, PixelFormat::kGray8};
    }
    bool SetMode(const CameraMode&) override { return true; }
    CameraControls GetControls() const override { return cfg_.controls; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback cb) override {
      std::lock_guard lk(mu_);
      cb_ = std::move(cb);
    }
    void SetConnectionCallback(ConnectionCallback) override {}
    bool Start() override {
      running_.store(true, std::memory_order_release);
      return true;
    }
    void Stop() override { running_.store(false, std::memory_order_release); }
    bool IsRunning() const override {
      return running_.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return running_.load(std::memory_order_acquire);
    }
    void EmitFrame(const Frame& f) {
      FrameCallback cb;
      {
        std::lock_guard lk(mu_);
        cb = cb_;
      }
      if (cb) cb(f);
    }

   private:
    CameraSourceConfig cfg_;
    std::mutex mu_;
    FrameCallback cb_;
    std::atomic<bool> running_{false};
  };

  ManualFrameSource* raw_src = nullptr;
  const auto cfg_path = tmp_root / "cfg.json";
  {
    VisionConfig vc;
    CameraConfigEntry cam;
    cam.stable_key = "ts-cam1";
    cam.name = "ts-cam";
    cam.requested_mode = {1280, 720, 30.0, PixelFormat::kGray8};
    cam.extrinsics = extrinsics;
    CalibrationRecord rec;
    rec.camera_model = cam_model;
    rec.reproj_error_px = 0.1;
    rec.quality_label = "Good";
    rec.timestamp_iso = CurrentUtcIso8601();
    cam.calibrations["1280x720"] = rec;
    vc.cameras["ts-cam1"] = cam;
    std::string err;
    ASSERT_TRUE(SaveToFile(cfg_path, vc, &err)) << err;
  }

  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.width = 1280;
  scfg.height = 720;
  scfg.fps = 30.0;
  scfg.field_layout_path = "demo-arena";
  scfg.config_path = cfg_path;
  scfg.record_dir = tmp_root / "rec";
  scfg.load_persisted_config = true;
  scfg.nt4_config.enabled = true;
  scfg.nt4_config.server_host = "127.0.0.1";
  scfg.nt4_config.server_port = nt_port;
  scfg.nt4_config.reconnect_interval_ms = 50;
  scfg.nt4_enabled_override = true;
  scfg.nt4_host_override = true;
  scfg.nt4_port_override = true;
  scfg.clock_fn = clock_fn;
  scfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    CaptureDevice d;
    d.id = "ts-dev-1";
    d.stable_key = "ts-cam1";
    d.name = "ts-cam";
    return {d};
  };
  scfg.camera_source_factory = [&](const CameraSourceConfig& c) {
    auto s = std::make_unique<ManualFrameSource>(c);
    raw_src = s.get();
    return s;
  };

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  ASSERT_NE(raw_src, nullptr);

  // Complete 5-sample RTT clock sync.
  int expected_pongs = 1;
  bool nt_synced = false;
  for (int i = 0; i < 120; ++i) {
    const int answered = rtt_answered.load(std::memory_order_acquire);
    if (answered >= expected_pongs) {
      expected_pongs = answered + 1;
      fake_now_ns.fetch_add(20'000'000LL, std::memory_order_acq_rel);
    }
    auto r = DoHttp(srv.bound_port(), "GET", "/api/state");
    if (r.status == 200 &&
        nlohmann::json::parse(r.body)["nt4"]["clock_synced"].get<bool>()) {
      nt_synced = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(nt_synced);

  // Emit Valid (T1) at current clock, THEN advance wall clock 180 ms ahead of
  // capture time (still inside the 500 ms freshness threshold) so a pre-frame
  // invalid tick cannot clamp T1/T2/T3 before T1 is observed. Then emit
  // Invalid (T2) -> Valid (T3) in capture time while wall clock stays at T_wall.
  const int64_t t1_cap_ns = fake_now_ns.load(std::memory_order_acquire);
  const int64_t t2_invalid_cap_ns = t1_cap_ns + 20'000'000LL;
  const int64_t t3_valid_cap_ns = t1_cap_ns + 40'000'000LL;
  const int64_t t_wall_ns = t1_cap_ns + 180'000'000LL;

  std::vector<uint8_t> tag_gray;
  RenderFieldTagsGray8(layout, cam_model, extrinsics,
                       MakeFieldRobotPose(2.7, 4.0, 0.05, 0.0), tag_gray);
  std::vector<uint8_t> blank_gray(1280 * 720, 128u);

  auto emit_frame = [&](uint64_t seq, int64_t cap_ns,
                        const std::vector<uint8_t>& buf) {
    FrameMetadata meta;
    meta.camera_id = 0;
    meta.sequence_number = seq;
    meta.capture_time_ns = cap_ns;
    meta.raw_timestamp_ns = cap_ns;
    meta.timestamp_kind = TimestampKind::kExposure;
    meta.width = 1280;
    meta.height = 720;
    meta.stride = 1280;
    meta.format = PixelFormat::kGray8;
    raw_src->EmitFrame(Frame::Borrowed(meta, buf.data(), buf.size()));
  };

  auto wait_event_since = [&](size_t start_idx, bool want_valid) {
    std::optional<size_t> found_idx;
    for (int i = 0; i < 120; ++i) {
      {
        std::lock_guard lk(nt_mu);
        for (size_t idx = start_idx; idx < has_target_events.size(); ++idx) {
          if (has_target_events[idx].valid == want_valid) {
            found_idx = idx;
            break;
          }
        }
      }
      if (found_idx.has_value()) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    return found_idx;
  };

  // 1. Valid frame at T1.
  emit_frame(1, t1_cap_ns, tag_gray);
  const auto idx_t1 = wait_event_since(0, true);
  ASSERT_TRUE(idx_t1.has_value());

  // Advance wall clock to T_wall = T1 + 180 ms before emitting invalid T2.
  fake_now_ns.store(t_wall_ns, std::memory_order_release);

  // 2. Invalid (blank) frame at T2: fused transitions valid -> invalid and MUST
  // stamp the invalid wire frame at capture-time T2, never wall-clock T_wall.
  emit_frame(2, t2_invalid_cap_ns, blank_gray);
  const auto idx_f2 = wait_event_since(*idx_t1 + 1, false);
  ASSERT_TRUE(idx_f2.has_value());

  // 3. Subsequent valid frame at T3 (< T_wall): MUST still succeed monotonically
  // past F2 on real ntcore because F2 was stamped at T2 < T3 < T_wall.
  emit_frame(3, t3_valid_cap_ns, tag_gray);
  const auto idx_t3 = wait_event_since(*idx_f2 + 1, true);
  ASSERT_TRUE(idx_t3.has_value());

  {
    std::lock_guard lk(nt_mu);
    const int64_t t1_us = has_target_events[*idx_t1].wire_ts_us;
    const int64_t f2_us = has_target_events[*idx_f2].wire_ts_us;
    const int64_t t3_us = has_target_events[*idx_t3].wire_ts_us;
    const int64_t t_wall_us = t_wall_ns / 1000LL;
    EXPECT_EQ(t1_us, t1_cap_ns / 1000LL);
    EXPECT_EQ(f2_us, t2_invalid_cap_ns / 1000LL);
    EXPECT_EQ(t3_us, t3_valid_cap_ns / 1000LL);
    EXPECT_LT(t1_us, f2_us);
    EXPECT_LT(f2_us, t3_us);
    EXPECT_LT(f2_us, t_wall_us);
    EXPECT_LT(t3_us, t_wall_us);
  }

  srv.Stop();
  std::filesystem::remove_all(tmp_root);
}

class TagEmittingLiveSource final : public CameraSource {
 public:
  TagEmittingLiveSource(CameraSourceConfig cfg, std::vector<uint8_t> frame_gray,
                        std::shared_ptr<std::atomic<bool>> emit_enabled = nullptr)
      : cfg_(std::move(cfg)),
        frame_gray_(std::move(frame_gray)),
        emit_enabled_(std::move(emit_enabled)) {
    mode_.width = cfg_.width > 0 ? cfg_.width : 1280;
    mode_.height = cfg_.height > 0 ? cfg_.height : 720;
    mode_.fps = cfg_.fps > 0.0 ? cfg_.fps : 30.0;
    mode_.format = PixelFormat::kGray8;
  }
  ~TagEmittingLiveSource() override { Stop(); }

  uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string device_id() const override { return cfg_.device_path; }
  std::string name() const override { return cfg_.name; }
  std::string stable_key() const override { return cfg_.stable_key; }
  std::vector<CameraMode> SupportedModes() const override { return {mode_}; }
  CameraMode CurrentMode() const override { return mode_; }
  bool SetMode(const CameraMode& m) override {
    mode_ = m;
    return true;
  }
  CameraControls GetControls() const override { return cfg_.controls; }
  bool SetControls(const CameraControls& c) override {
    cfg_.controls = c;
    return true;
  }
  void SetFrameCallback(FrameCallback cb) override {
    std::lock_guard lk(cb_mu_);
    cb_ = std::move(cb);
  }
  void SetConnectionCallback(ConnectionCallback) override {}
  bool Start() override {
    if (running_.exchange(true, std::memory_order_acq_rel)) return true;
    worker_ = std::thread([this]() {
      uint64_t seq = 0;
      while (running_.load(std::memory_order_acquire)) {
        if (!emit_enabled_ || emit_enabled_->load(std::memory_order_acquire)) {
          FrameCallback cb;
          {
            std::lock_guard lk(cb_mu_);
            cb = cb_;
          }
          if (cb) {
            FrameMetadata meta;
            meta.camera_id = cfg_.camera_id;
            meta.sequence_number = ++seq;
            meta.capture_time_ns = steady_now_ns();
            meta.raw_timestamp_ns = meta.capture_time_ns;
            meta.timestamp_kind = TimestampKind::kExposure;
            meta.width = mode_.width;
            meta.height = mode_.height;
            meta.stride = mode_.width;
            meta.format = PixelFormat::kGray8;
            cb(Frame::Borrowed(meta, frame_gray_.data(), frame_gray_.size()));
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
      }
    });
    return true;
  }
  void Stop() override {
    if (!running_.exchange(false, std::memory_order_acq_rel)) return;
    if (worker_.joinable()) worker_.join();
  }
  bool IsRunning() const override {
    return running_.load(std::memory_order_acquire);
  }
  bool IsConnected() const override {
    return running_.load(std::memory_order_acquire);
  }

 private:
  CameraSourceConfig cfg_;
  std::vector<uint8_t> frame_gray_;
  std::shared_ptr<std::atomic<bool>> emit_enabled_;
  CameraMode mode_;
  std::mutex cb_mu_;
  FrameCallback cb_;
  std::atomic<bool> running_{false};
  std::thread worker_;
};

nlohmann::json BuildOpenCvImportPayload(const gpu_apriltags::CameraModel& cm) {
  return {
      {"format", "opencv"},
      {"data",
       {{"image_width", cm.width},
        {"image_height", cm.height},
        {"distortion_model", "brown_conrady"},
        {"camera_matrix",
         {{"rows", 3},
          {"cols", 3},
          {"data",
           {cm.fx, 0.0, cm.cx, 0.0, cm.fy, cm.cy, 0.0, 0.0, 1.0}}}},
        {"dist_coeffs",
         {{"rows", 1}, {"cols", 5}, {"data", {0.0, 0.0, 0.0, 0.0, 0.0}}}},
        {"reproj_error_px", 0.12}}},
  };
}

TEST(VisionServerTest,
     LiveNewCameraWithoutSavedEntryStartsAbsentMountAndPersistsNullAcrossRestart) {
  const auto tmp_root = TestTempBaseDir() /
                        "vision_server_live_absent_mount_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  const FieldLayout layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      760.0, 760.0, 640.0, 360.0, 1280, 720);
  const auto true_ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -5.0, 0.0);
  std::vector<uint8_t> tag_gray;
  ASSERT_GE(RenderFieldTagsGray8(layout, cam_model, true_ext,
                                 MakeFieldRobotPose(2.5, 4.0, 0.04, 0.0),
                                 tag_gray)
                .size(),
            2u);

  const auto cfg_path = tmp_root / "vision_config.json";
  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.width = 1280;
  cfg.height = 720;
  cfg.fps = 30.0;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_root / "rec1";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;
  cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    CaptureDevice d;
    d.id = "live-dev-1";
    d.stable_key = "usb-live-unmounted";
    d.name = "front-left";
    d.usb_port = "USB-C Port 1";
    return {d};
  };
  cfg.camera_source_factory = [tag_gray](const CameraSourceConfig& scfg) {
    return std::make_unique<TagEmittingLiveSource>(scfg, tag_gray);
  };

  auto wait_state_frames = [](uint16_t port, uint64_t min_frames,
                              bool require_calibrated) {
    nlohmann::json st;
    for (int i = 0; i < 120; ++i) {
      auto r = DoHttp(port, "GET", "/api/state");
      if (r.status == 200) {
        st = nlohmann::json::parse(r.body);
        if (st["cameras"].size() == 1u &&
            st["cameras"][0]["frames_processed"].get<uint64_t>() >=
                min_frames &&
            (!require_calibrated ||
             st["cameras"][0]["calibrated_for_resolution"].get<bool>()) &&
            !st["fusion"]["per_camera_poses"].empty()) {
          return st;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return st;
  };

  auto assert_absent_mount_state = [](const nlohmann::json& st,
                                      const std::string& phase) {
    ASSERT_EQ(st["cameras"].size(), 1u) << phase;
    const auto& cam = st["cameras"][0];
    EXPECT_TRUE(cam["extrinsics"].is_null()) << phase;
    EXPECT_FALSE(cam["extrinsics_valid"].get<bool>()) << phase;
    EXPECT_FALSE(cam["extrinsics_error"].get<std::string>().empty()) << phase;
    ASSERT_FALSE(cam["latest_result"].is_null()) << phase;
    EXPECT_FALSE(cam["latest_result"]["pose"]["valid"].get<bool>()) << phase;
    EXPECT_EQ(cam["latest_result"].value("error", ""), "invalid_extrinsics")
        << phase;
    EXPECT_FALSE(st["fusion"]["valid"].get<bool>()) << phase;
    ASSERT_FALSE(st["fusion"]["per_camera_poses"].empty()) << phase;
    EXPECT_EQ(st["fusion"]["per_camera_poses"][0]["exclude_reason"],
              "invalid_extrinsics")
        << phase;
  };

  {
    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    const auto boot_st = wait_state_frames(port, 1u, false);
    assert_absent_mount_state(boot_st, "live boot without saved entry");

    // Save before calibration too: disk JSON must never invent a mount.
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
    {
      nlohmann::json disk_before_cal;
      std::ifstream(cfg_path) >> disk_before_cal;
      const auto& dcam =
          disk_before_cal.at("cameras").at("usb-live-unmounted");
      EXPECT_TRUE(dcam.at("extrinsics").is_null());
      EXPECT_FALSE(dcam.at("extrinsics_valid").get<bool>());
    }

    // Import valid intrinsics so calibration is active and the ONLY thing
    // blocking pose solving/fusion is the absent camera mount.
    auto imp = DoHttp(port, "POST",
                      "/api/cameras/usb-live-unmounted/calibrate/import",
                      BuildOpenCvImportPayload(cam_model).dump());
    ASSERT_EQ(imp.status, 200) << imp.body;

    const uint64_t prev_frames =
        boot_st["cameras"][0]["frames_processed"].get<uint64_t>();
    const auto cal_st = wait_state_frames(port, prev_frames + 2u, true);
    EXPECT_TRUE(cal_st["cameras"][0]["calibrated_for_resolution"].get<bool>());
    assert_absent_mount_state(cal_st, "live after calibration import");

    auto save_r = DoHttp(port, "POST", "/api/config/save", "{}");
    ASSERT_EQ(save_r.status, 200);
    const auto save_st = nlohmann::json::parse(save_r.body);
    ASSERT_TRUE(save_st["config_warnings"].is_array());
    EXPECT_FALSE(save_st["config_warnings"].empty());

    nlohmann::json disk_json;
    { std::ifstream(cfg_path) >> disk_json; }
    const auto& dcam = disk_json.at("cameras").at("usb-live-unmounted");
    EXPECT_TRUE(dcam.at("extrinsics").is_null());
    EXPECT_FALSE(dcam.at("extrinsics_valid").get<bool>());

    srv.Stop();
  }

  // Restart on the saved file: STILL extrinsics == null, extrinsics_valid == false,
  // and no valid pose published.
  {
    cfg.load_persisted_config = true;
    cfg.record_dir = tmp_root / "rec2";
    VisionServer srv2(cfg);
    ASSERT_TRUE(srv2.Start());
    const uint16_t port2 = srv2.bound_port();

    const auto st2 = wait_state_frames(port2, 1u, true);
    EXPECT_TRUE(st2["cameras"][0]["calibrated_for_resolution"].get<bool>());
    ASSERT_TRUE(st2["config_warnings"].is_array());
    EXPECT_FALSE(st2["config_warnings"].empty());
    assert_absent_mount_state(st2, "live restart on saved config");

    srv2.Stop();
  }

  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest,
     HotpluggedLiveCameraStartsAbsentMountSyncsNt4HealthAndPersistsNull) {
  const auto tmp_root = TestTempBaseDir() /
                        "vision_server_hotplug_absent_mount_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  // Minimal local NT4 mock server recording /vision/healthy, /vision/layout_error,
  // and /vision/hotplug-cam/healthy to confirm SyncNt4HealthLocked() fires on
  // hot-plug insertion before frames arrive.
  int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(lfd, 0);
  int one = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen), 0);
  const uint16_t nt_port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(lfd, 2), 0);
  {
    const int fl = ::fcntl(lfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(lfd, F_SETFL, fl | O_NONBLOCK);
  }

  std::atomic<bool> nt_stop{false};
  std::mutex nt_mu;
  std::optional<bool> healthy_val;
  std::optional<std::string> layout_err_val;
  std::optional<bool> cam_healthy_val;
  std::thread nt_thread;
  struct NtGuard {
    std::atomic<bool>& stop;
    int& fd;
    std::thread& th;
    ~NtGuard() {
      stop.store(true, std::memory_order_release);
      if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
        ::close(fd);
        fd = -1;
      }
      if (th.joinable()) th.join();
    }
  } nt_guard{nt_stop, lfd, nt_thread};

  nt_thread = std::thread([&]() {
    int cfd = -1;
    while (!nt_stop.load(std::memory_order_acquire)) {
      pollfd pfd{.fd = lfd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 20) > 0) {
        cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd >= 0) break;
      }
    }
    if (cfd < 0) return;
    const int fl = ::fcntl(cfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(cfd, F_SETFL, fl & ~O_NONBLOCK);
    timeval tv{.tv_sec = 0, .tv_usec = 15000};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string req;
    char hbuf[1024];
    while (!nt_stop.load(std::memory_order_acquire) &&
           req.find("\r\n\r\n") == std::string::npos) {
      const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
      if (n > 0) req.append(hbuf, static_cast<size_t>(n));
      else if (n == 0) { ::close(cfd); return; }
    }
    const auto kpos = req.find("Sec-WebSocket-Key: ");
    if (kpos == std::string::npos) { ::close(cfd); return; }
    const auto kend = req.find("\r\n", kpos);
    const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
        "Connection: Upgrade\r\nSec-WebSocket-Accept: " +
        nt4::ComputeWebSocketAcceptKey(key) +
        "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
    ::send(cfd, resp.data(), resp.size(), 0);

    std::unordered_map<int32_t, std::string> pubuid_to_name;
    std::vector<uint8_t> rx;
    while (!nt_stop.load(std::memory_order_acquire)) {
      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      nt4::WsFrame wf;
      while (nt4::TryDecodeWsFrame(rx, wf)) {
        if (wf.opcode == nt4::WsOpcode::kText) {
          try {
            const auto arr =
                nlohmann::json::parse(wf.payload.begin(), wf.payload.end());
            if (arr.is_array()) {
              for (const auto& msg : arr) {
                if (msg.value("method", "") == "publish" &&
                    msg.contains("params")) {
                  const auto& p = msg["params"];
                  pubuid_to_name[p.value("pubuid", 0)] = p.value("name", "");
                }
              }
            }
          } catch (...) {
          }
        } else if (wf.opcode == nt4::WsOpcode::kBinary) {
          std::vector<nt4::Nt4BinaryFrame> dfs;
          if (nt4::DecodeNt4DataFrames(wf.payload.data(), wf.payload.size(),
                                       dfs)) {
            for (const auto& df : dfs) {
              if (df.topic_id == -1 &&
                  std::holds_alternative<int64_t>(df.value)) {
                const int64_t tx_us = std::get<int64_t>(df.value);
                const int64_t srv_us = steady_now_ns() / 1000LL;
                auto rmp = nt4::EncodeNt4DataFrame(nt4::Nt4BinaryFrame{
                    -1, srv_us, static_cast<int32_t>(nt4::Nt4TypeId::kInt),
                    tx_us});
                auto rws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, rmp.data(),
                                              rmp.size(), false);
                ::send(cfd, rws.data(), rws.size(), 0);
                continue;
              }
              auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
              if (it == pubuid_to_name.end()) continue;
              if (it->second == "/vision/healthy" &&
                  std::holds_alternative<bool>(df.value)) {
                std::lock_guard lk(nt_mu);
                healthy_val = std::get<bool>(df.value);
              } else if (it->second == "/vision/layout_error" &&
                         std::holds_alternative<std::string>(df.value)) {
                std::lock_guard lk(nt_mu);
                layout_err_val = std::get<std::string>(df.value);
              } else if (it->second == "/vision/hotplug-cam/healthy" &&
                         std::holds_alternative<bool>(df.value)) {
                std::lock_guard lk(nt_mu);
                cam_healthy_val = std::get<bool>(df.value);
              }
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  const FieldLayout layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      760.0, 760.0, 640.0, 360.0, 1280, 720);
  const auto true_ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -5.0, 0.0);
  std::vector<uint8_t> tag_gray;
  ASSERT_GE(RenderFieldTagsGray8(layout, cam_model, true_ext,
                                 MakeFieldRobotPose(2.5, 4.0, 0.04, 0.0),
                                 tag_gray)
                .size(),
            2u);

  std::atomic<bool> hotplug_plugged{false};
  auto emit_frames = std::make_shared<std::atomic<bool>>(false);
  const auto cfg_path = tmp_root / "vision_config.json";
  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.width = 1280;
  cfg.height = 720;
  cfg.fps = 30.0;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_root / "rec1";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = nt_port;
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.nt4_enabled_override = true;
  cfg.nt4_host_override = true;
  cfg.nt4_port_override = true;
  cfg.enumerate_devices_fn = [&]() -> std::vector<CaptureDevice> {
    if (!hotplug_plugged.load(std::memory_order_acquire)) return {};
    CaptureDevice d;
    d.id = "hotplug-dev-1";
    d.stable_key = "usb-hotplug-cam1";
    d.name = "hotplug-cam";
    d.usb_port = "USB-C Port 2";
    return {d};
  };
  cfg.camera_source_factory =
      [tag_gray, emit_frames](const CameraSourceConfig& scfg) {
        return std::make_unique<TagEmittingLiveSource>(scfg, tag_gray,
                                                       emit_frames);
      };

  {
    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    bool nt_synced = false;
    for (int i = 0; i < 120; ++i) {
      auto r = DoHttp(port, "GET", "/api/state");
      if (r.status == 200) {
        const auto j = nlohmann::json::parse(r.body);
        if (j["nt4"]["clock_synced"].get<bool>() && j["cameras"].empty()) {
          nt_synced = true;
          break;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ASSERT_TRUE(nt_synced);

    // Hot-plug camera with frame emission still disabled so we specifically
    // observe SyncNt4HealthLocked() firing at hot-plug insertion time.
    hotplug_plugged.store(true, std::memory_order_release);
    auto rescan_r = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
    ASSERT_EQ(rescan_r.status, 200);
    const auto rescan_st = nlohmann::json::parse(rescan_r.body);
    ASSERT_EQ(rescan_st["cameras"].size(), 1u);
    EXPECT_TRUE(rescan_st["cameras"][0]["extrinsics"].is_null());
    EXPECT_FALSE(rescan_st["cameras"][0]["extrinsics_valid"].get<bool>());
    EXPECT_FALSE(
        rescan_st["cameras"][0]["extrinsics_error"].get<std::string>().empty());
    EXPECT_EQ(rescan_st["cameras"][0]["frames_processed"].get<uint64_t>(), 0u);

    bool saw_nt_health = false;
    for (int i = 0; i < 100; ++i) {
      {
        std::lock_guard lk(nt_mu);
        if (healthy_val.has_value() && !*healthy_val &&
            layout_err_val.has_value() &&
            layout_err_val->find("hotplug-cam") != std::string::npos) {
          saw_nt_health = true;
          break;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_TRUE(saw_nt_health);

    // Enable AprilTag frames and import valid calibration: mount must stay
    // absent and produce NO valid pose or fusion, and per-camera NT4 health
    // reports false.
    emit_frames->store(true, std::memory_order_release);
    ASSERT_EQ(DoHttp(port, "POST",
                     "/api/cameras/usb-hotplug-cam1/calibrate/import",
                     BuildOpenCvImportPayload(cam_model).dump())
                  .status,
              200);

    nlohmann::json st;
    for (int i = 0; i < 120; ++i) {
      st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
      if (st["cameras"].size() == 1u &&
          st["cameras"][0]["frames_processed"].get<uint64_t>() >= 2u &&
          st["cameras"][0]["calibrated_for_resolution"].get<bool>() &&
          !st["fusion"]["per_camera_poses"].empty()) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    bool saw_cam_unhealthy = false;
    for (int i = 0; i < 100; ++i) {
      {
        std::lock_guard lk(nt_mu);
        if (cam_healthy_val.has_value() && !*cam_healthy_val) {
          saw_cam_unhealthy = true;
          break;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_TRUE(saw_cam_unhealthy);
    ASSERT_EQ(st["cameras"].size(), 1u);
    EXPECT_TRUE(st["cameras"][0]["calibrated_for_resolution"].get<bool>());
    EXPECT_TRUE(st["cameras"][0]["extrinsics"].is_null());
    EXPECT_FALSE(st["cameras"][0]["extrinsics_valid"].get<bool>());
    ASSERT_FALSE(st["cameras"][0]["latest_result"].is_null());
    EXPECT_FALSE(st["cameras"][0]["latest_result"]["pose"]["valid"].get<bool>());
    EXPECT_FALSE(st["fusion"]["valid"].get<bool>());
    EXPECT_EQ(st["fusion"]["per_camera_poses"][0]["exclude_reason"],
              "invalid_extrinsics");

    ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
    nlohmann::json disk_json;
    { std::ifstream(cfg_path) >> disk_json; }
    EXPECT_TRUE(
        disk_json.at("cameras").at("usb-hotplug-cam1").at("extrinsics").is_null());
    EXPECT_FALSE(disk_json.at("cameras")
                     .at("usb-hotplug-cam1")
                     .at("extrinsics_valid")
                     .get<bool>());
    srv.Stop();
  }

  // Restart on saved file: STILL extrinsics == null and publishes nothing.
  {
    cfg.load_persisted_config = true;
    cfg.nt4_config.enabled = false;
    cfg.record_dir = tmp_root / "rec2";
    VisionServer srv2(cfg);
    ASSERT_TRUE(srv2.Start());
    nlohmann::json st2;
    for (int i = 0; i < 120; ++i) {
      st2 = nlohmann::json::parse(
          DoHttp(srv2.bound_port(), "GET", "/api/state").body);
      if (st2["cameras"].size() == 1u &&
          st2["cameras"][0]["frames_processed"].get<uint64_t>() >= 1u &&
          st2["cameras"][0]["calibrated_for_resolution"].get<bool>() &&
          !st2["fusion"]["per_camera_poses"].empty()) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ASSERT_EQ(st2["cameras"].size(), 1u);
    EXPECT_TRUE(st2["cameras"][0]["extrinsics"].is_null());
    EXPECT_FALSE(st2["cameras"][0]["extrinsics_valid"].get<bool>());
    EXPECT_FALSE(st2["cameras"][0]["latest_result"]["pose"]["valid"].get<bool>());
    EXPECT_FALSE(st2["fusion"]["valid"].get<bool>());
    srv2.Stop();
  }

  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest,
     ReplayWithNullMountingStartsAbsentMountAndPersistsNullAcrossRestart) {
  const auto tmp_root = TestTempBaseDir() /
                        "vision_server_replay_null_mount_test";
  std::filesystem::remove_all(tmp_root);
  const auto replay_dir = tmp_root / "rec";
  std::filesystem::create_directories(replay_dir);

  const FieldLayout layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 240.0, 640, 480);
  const auto true_ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -5.0, 0.0);
  std::vector<uint8_t> gray;
  ASSERT_GE(RenderFieldTagsGray8(layout, cam_model, true_ext,
                                 MakeFieldRobotPose(2.2, 4.0, 0.04, 0.0), gray)
                .size(),
            2u);
  {
    FrameRecorder rec({.output_dir = replay_dir});
    PipelineConfig pcfg;
    pcfg.camera_id = 0;
    pcfg.camera_name = "front-left";
    pcfg.camera_model = cam_model;
    pcfg.layout = layout;
    ASSERT_FALSE(pcfg.extrinsics.has_value());
    for (int i = 0; i < 3; ++i) {
      const int64_t ts_ns = 10'000'000'000LL + i * 40'000'000LL;
      FrameMetadata meta;
      meta.camera_id = 0;
      meta.sequence_number = static_cast<uint64_t>(i + 1);
      meta.capture_time_ns = ts_ns;
      meta.width = 640;
      meta.height = 480;
      meta.stride = 640;
      meta.format = PixelFormat::kGray8;
      FrameResult res;
      res.camera_id = 0;
      res.camera_name = "front-left";
      res.sequence_number = meta.sequence_number;
      res.capture_time_ns = ts_ns;
      res.width = 640;
      res.height = 480;
      res.success = true;
      ASSERT_TRUE(rec.WriteNow(Frame::Borrowed(meta, gray.data(), gray.size()),
                               res, pcfg, "sampled"));
    }
    rec.Flush();
  }
  const auto recorded = LoadRecordedFrames(replay_dir);
  ASSERT_EQ(recorded.size(), 3u);
  ASSERT_TRUE(recorded[0].metadata.at("mounting").is_null());

  const auto cfg_path = tmp_root / "replay_cfg.json";
  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.replay_dir = replay_dir;
  cfg.replay_fps = 25.0;
  cfg.replay_loop = true;
  cfg.replay_publish_nt = false;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_root / "out_rec1";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  auto wait_replay_frames = [](uint16_t port) {
    nlohmann::json st;
    for (int i = 0; i < 120; ++i) {
      auto r = DoHttp(port, "GET", "/api/state");
      if (r.status == 200) {
        st = nlohmann::json::parse(r.body);
        if (st["cameras"].size() == 1u &&
            st["cameras"][0]["frames_processed"].get<uint64_t>() >= 1u &&
            !st["fusion"]["per_camera_poses"].empty()) {
          return st;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return st;
  };

  auto assert_replay_absent = [](const nlohmann::json& st,
                                 const std::string& phase) {
    ASSERT_EQ(st["cameras"].size(), 1u) << phase;
    const auto& cam = st["cameras"][0];
    EXPECT_TRUE(cam["calibrated_for_resolution"].get<bool>()) << phase;
    EXPECT_TRUE(cam["extrinsics"].is_null()) << phase;
    EXPECT_FALSE(cam["extrinsics_valid"].get<bool>()) << phase;
    EXPECT_FALSE(cam["extrinsics_error"].get<std::string>().empty()) << phase;
    ASSERT_FALSE(cam["latest_result"].is_null()) << phase;
    EXPECT_FALSE(cam["latest_result"]["pose"]["valid"].get<bool>()) << phase;
    EXPECT_EQ(cam["latest_result"].value("error", ""), "invalid_extrinsics")
        << phase;
    EXPECT_FALSE(st["fusion"]["valid"].get<bool>()) << phase;
    ASSERT_FALSE(st["fusion"]["per_camera_poses"].empty()) << phase;
    EXPECT_EQ(st["fusion"]["per_camera_poses"][0]["exclude_reason"],
              "invalid_extrinsics")
        << phase;
  };

  {
    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();
    const auto st = wait_replay_frames(port);
    assert_replay_absent(st, "initial replay mounting:null");

    auto save_r = DoHttp(port, "POST", "/api/config/save", "{}");
    ASSERT_EQ(save_r.status, 200);
    const auto save_st = nlohmann::json::parse(save_r.body);
    ASSERT_TRUE(save_st["config_warnings"].is_array());
    EXPECT_FALSE(save_st["config_warnings"].empty());

    nlohmann::json disk_json;
    { std::ifstream(cfg_path) >> disk_json; }
    const auto& dcam = disk_json.at("cameras").at("replay-front-left");
    EXPECT_TRUE(dcam.at("extrinsics").is_null());
    EXPECT_FALSE(dcam.at("extrinsics_valid").get<bool>());
    srv.Stop();
  }

  {
    cfg.load_persisted_config = true;
    cfg.record_dir = tmp_root / "out_rec2";
    VisionServer srv2(cfg);
    ASSERT_TRUE(srv2.Start());
    const auto st2 = wait_replay_frames(srv2.bound_port());
    ASSERT_TRUE(st2["config_warnings"].is_array());
    EXPECT_FALSE(st2["config_warnings"].empty());
    assert_replay_absent(st2, "replay restart on saved config");
    srv2.Stop();
  }

  std::filesystem::remove_all(tmp_root);
}

TEST(VisionServerTest,
     ConfigImportAndPatchValidateStagesWithoutExtraDetectorBuilds) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_stage_build_count_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 2;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.nt4_config.enabled = false;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  auto exp_r = DoHttp(port, "GET", "/api/config/export");
  ASSERT_EQ(exp_r.status, 200);
  const auto base_export = nlohmann::json::parse(exp_r.body);
  ASSERT_TRUE(base_export["cameras"].contains("usb-macmini-port1"));
  ASSERT_TRUE(base_export["cameras"].contains("usb-macmini-port2"));

  // 1. Refused import (unknown stage kind on cam 0 after valid apriltag) must
  //    construct 0 AprilTag detector backends.
  {
    nlohmann::json bad_imp = base_export;
    bad_imp["cameras"]["usb-macmini-port1"]["pipeline_stages"] =
        nlohmann::json::array({
            {{"id", "apriltag"}, {"kind", "apriltag"}, {"enabled", true}},
            {{"id", "bad"}, {"kind", "colour"}, {"enabled", true}},
        });
    const uint64_t before = AprilTagBackendBuildCountForTesting();
    auto r = DoHttp(port, "POST", "/api/config/import", bad_imp.dump());
    EXPECT_EQ(r.status, 400);
    EXPECT_EQ(AprilTagBackendBuildCountForTesting() - before, 0u);
  }

  // 2. Refused import (valid cam 0 + invalid apriltag config on cam 1) must
  //    construct 0 AprilTag detector backends.
  {
    nlohmann::json bad_imp = base_export;
    bad_imp["cameras"]["usb-macmini-port2"]["pipeline_stages"] =
        nlohmann::json::array({
            {{"id", "apriltag"},
             {"kind", "apriltag"},
             {"enabled", true},
             {"config", {{"quad_decimate", "not_a_number"}}}},
        });
    const uint64_t before = AprilTagBackendBuildCountForTesting();
    auto r = DoHttp(port, "POST", "/api/config/import", bad_imp.dump());
    EXPECT_EQ(r.status, 400);
    EXPECT_EQ(AprilTagBackendBuildCountForTesting() - before, 0u);
  }

  // 3. Refused per-camera /config (valid apriltag followed by invalid color
  //    stage config) must construct 0 AprilTag detector backends.
  {
    const nlohmann::json bad_patch = {
        {"pipeline_stages",
         nlohmann::json::array({
             {{"id", "apriltag"}, {"kind", "apriltag"}, {"enabled", true}},
             {{"id", "bad_color"},
              {"kind", "color"},
              {"enabled", true},
              {"config", {{"luma_min", "not_an_int"}}}},
         })},
    };
    const uint64_t before = AprilTagBackendBuildCountForTesting();
    auto r = DoHttp(port, "POST", "/api/cameras/usb-macmini-port1/config",
                    bad_patch.dump());
    EXPECT_EQ(r.status, 400);
    EXPECT_EQ(AprilTagBackendBuildCountForTesting() - before, 0u);
  }

  // 4. Accepted import where neither camera's pipeline_stages changed must
  //    construct 0 AprilTag detector backends.
  {
    nlohmann::json same_stages = base_export;
    same_stages["cameras"]["usb-macmini-port1"]["name"] = "front-left-v2";
    const uint64_t before = AprilTagBackendBuildCountForTesting();
    auto r = DoHttp(port, "POST", "/api/config/import", same_stages.dump());
    ASSERT_EQ(r.status, 200) << r.body;
    EXPECT_EQ(AprilTagBackendBuildCountForTesting() - before, 0u);
  }

  // 5. Accepted import changing pipeline_stages on cam 0 only (leaving cam 1
  //    unchanged) must construct exactly 1 AprilTag detector backend.
  {
    nlohmann::json one_changed = base_export;
    one_changed["cameras"]["usb-macmini-port1"]["pipeline_stages"] =
        nlohmann::json::array({
            {{"id", "apriltag"}, {"kind", "apriltag"}, {"enabled", true}},
            {{"id", "blob"},
             {"kind", "color"},
             {"enabled", true},
             {"config", {{"luma_min", 200}, {"luma_max", 255}}}},
        });
    const uint64_t before = AprilTagBackendBuildCountForTesting();
    auto r = DoHttp(port, "POST", "/api/config/import", one_changed.dump());
    ASSERT_EQ(r.status, 200) << r.body;
    EXPECT_EQ(AprilTagBackendBuildCountForTesting() - before, 1u);
  }

  // 6. Accepted import changing pipeline_stages on both cameras must construct
  //    exactly 2 AprilTag detector backends (one per changed camera).
  {
    nlohmann::json both_changed = base_export;
    both_changed["cameras"]["usb-macmini-port1"]["pipeline_stages"] =
        nlohmann::json::array({
            {{"id", "apriltag"}, {"kind", "apriltag"}, {"enabled", true}},
        });
    both_changed["cameras"]["usb-macmini-port2"]["pipeline_stages"] =
        nlohmann::json::array({
            {{"id", "apriltag"}, {"kind", "apriltag"}, {"enabled", true}},
            {{"id", "blob2"},
             {"kind", "color"},
             {"enabled", true},
             {"config", {{"luma_min", 210}, {"luma_max", 255}}}},
        });
    const uint64_t before = AprilTagBackendBuildCountForTesting();
    auto r = DoHttp(port, "POST", "/api/config/import", both_changed.dump());
    ASSERT_EQ(r.status, 200) << r.body;
    EXPECT_EQ(AprilTagBackendBuildCountForTesting() - before, 2u);
  }

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     ConcurrentRescanAndDeleteCameraSlotNeverDuplicatesOrLeaksRunners) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_rescan_delete_race_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  auto cam_a_present = std::make_shared<std::atomic<bool>>(true);
  auto cam_b_present = std::make_shared<std::atomic<bool>>(true);
  auto active_sources = std::make_shared<std::atomic<int>>(0);
  auto created_sources = std::make_shared<std::atomic<int>>(0);

  class CountingCameraSource final : public CameraSource {
   public:
    CountingCameraSource(const CameraSourceConfig& cfg,
                         std::shared_ptr<std::atomic<bool>> present_flag,
                         std::shared_ptr<std::atomic<int>> active_counter)
        : cfg_(cfg),
          present_(std::move(present_flag)),
          active_(std::move(active_counter)) {
      mode_.width = 320;
      mode_.height = 240;
      mode_.fps = 15.0;
      mode_.format = PixelFormat::kGray8;
    }
    ~CountingCameraSource() override { Stop(); }

    uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string device_id() const override { return cfg_.device_path; }
    std::string name() const override { return cfg_.name; }
    std::vector<CameraMode> SupportedModes() const override { return {mode_}; }
    CameraMode CurrentMode() const override { return mode_; }
    bool SetMode(const CameraMode& m) override {
      mode_ = m;
      return true;
    }
    CameraControls GetControls() const override { return {}; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback) override {}
    void SetConnectionCallback(ConnectionCallback) override {}
    bool Start() override {
      if (!running_.exchange(true, std::memory_order_acq_rel)) {
        active_->fetch_add(1, std::memory_order_acq_rel);
      }
      return true;
    }
    void Stop() override {
      if (running_.exchange(false, std::memory_order_acq_rel)) {
        active_->fetch_sub(1, std::memory_order_acq_rel);
      }
    }
    bool IsRunning() const override {
      return running_.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return running_.load(std::memory_order_acquire) &&
             present_->load(std::memory_order_acquire);
    }
    CameraFault fault() const override {
      return present_->load(std::memory_order_acquire)
                 ? CameraFault::kNone
                 : CameraFault::kBusDropped;
    }

   private:
    CameraSourceConfig cfg_;
    std::shared_ptr<std::atomic<bool>> present_;
    std::shared_ptr<std::atomic<int>> active_;
    CameraMode mode_;
    std::atomic<bool> running_{false};
  };

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.field_layout_path = "demo-arena";
  cfg.width = 320;
  cfg.height = 240;
  cfg.fps = 15.0;
  cfg.nt4_config.enabled = false;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = false;
  cfg.enumerate_devices_fn =
      [cam_a_present, cam_b_present]() -> std::vector<CaptureDevice> {
    std::vector<CaptureDevice> out;
    if (cam_a_present->load(std::memory_order_acquire)) {
      CaptureDevice d;
      d.id = "/dev/video-a";
      d.stable_key = "usb-race-cam-a";
      d.name = "race-cam-a";
      d.usb_port = "Port-A";
      out.push_back(std::move(d));
    }
    if (cam_b_present->load(std::memory_order_acquire)) {
      CaptureDevice d;
      d.id = "/dev/video-b";
      d.stable_key = "usb-race-cam-b";
      d.name = "race-cam-b";
      d.usb_port = "Port-B";
      out.push_back(std::move(d));
    }
    return out;
  };
  cfg.camera_source_factory =
      [cam_a_present, cam_b_present, active_sources, created_sources](
          const CameraSourceConfig& scfg) -> std::unique_ptr<CameraSource> {
    created_sources->fetch_add(1, std::memory_order_relaxed);
    auto flag = (scfg.stable_key == "usb-race-cam-a") ? cam_a_present
                                                      : cam_b_present;
    return std::make_unique<CountingCameraSource>(scfg, flag, active_sources);
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  std::atomic<bool> done{false};
  std::atomic<bool> saw_duplicate{false};
  std::atomic<int> successful_deletes{0};

  auto check_no_dups = [&]() {
    auto r = DoHttp(port, "GET", "/api/state");
    if (r.status != 200) return;
    const auto st = nlohmann::json::parse(r.body);
    std::set<std::string> keys;
    for (const auto& c : st["cameras"]) {
      const std::string k = c.value("stable_key", "");
      if (!keys.insert(k).second) {
        saw_duplicate.store(true, std::memory_order_release);
      }
    }
  };

  std::vector<std::thread> workers;
  // Two concurrent rescan threads hammering /api/cameras/rescan.
  for (int t = 0; t < 2; ++t) {
    workers.emplace_back([&]() {
      while (!done.load(std::memory_order_acquire)) {
        auto r = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
        EXPECT_EQ(r.status, 200);
        check_no_dups();
      }
    });
  }
  // Two concurrent plug/unplug + delete threads racing against rescans.
  workers.emplace_back([&]() {
    int iter = 0;
    while (!done.load(std::memory_order_acquire)) {
      const bool present = ((iter++ % 2) == 0);
      cam_a_present->store(present, std::memory_order_release);
      if (!present) {
        auto r = DoHttp(port, "DELETE", "/api/cameras/usb-race-cam-a");
        if (r.status == 200) {
          successful_deletes.fetch_add(1, std::memory_order_relaxed);
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });
  workers.emplace_back([&]() {
    int iter = 0;
    while (!done.load(std::memory_order_acquire)) {
      const bool present = ((iter++ % 2) == 1);
      cam_b_present->store(present, std::memory_order_release);
      if (!present) {
        auto r = DoHttp(port, "DELETE", "/api/cameras/usb-race-cam-b");
        if (r.status == 200) {
          successful_deletes.fetch_add(1, std::memory_order_relaxed);
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
  });

  std::this_thread::sleep_for(std::chrono::milliseconds(350));
  done.store(true, std::memory_order_release);
  for (auto& w : workers) w.join();

  check_no_dups();
  EXPECT_FALSE(saw_duplicate.load(std::memory_order_acquire))
      << "Concurrent rescan/delete created duplicate CameraSlots";
  EXPECT_GT(created_sources->load(std::memory_order_relaxed), 0);
  EXPECT_GT(successful_deletes.load(std::memory_order_relaxed), 0);

  srv.Stop();
  // Every created CameraSource must have been cleanly stopped (zero leaked
  // capture threads / orphaned runners).
  EXPECT_EQ(active_sources->load(std::memory_order_acquire), 0);
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     WebSocketOversizedControlFrameClosesClientAndBandwidthCapThrottlesVideo) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_ws_cap_and_bounds_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  auto open_ws_client = [](uint16_t port, int rcvbuf_bytes = 0)
      -> std::pair<int, std::vector<uint8_t>> {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_GE(fd, 0);
    if (fd < 0) return {-1, {}};
    if (rcvbuf_bytes > 0) {
      ::setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &rcvbuf_bytes,
                   sizeof(rcvbuf_bytes));
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      ::close(fd);
      return {-1, {}};
    }
    const std::string req =
        "GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
        "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n";
    ::send(fd, req.data(), req.size(), 0);
    timeval tv{.tv_sec = 2, .tv_usec = 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    std::vector<uint8_t> raw;
    uint8_t tmp[8192];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
      const ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
      if (n <= 0) break;
      raw.insert(raw.end(), tmp, tmp + n);
      hdr_end = std::string(raw.begin(), raw.end()).find("\r\n\r\n");
    }
    if (hdr_end != std::string::npos) {
      raw.erase(raw.begin(),
                raw.begin() + static_cast<std::ptrdiff_t>(hdr_end + 4));
    }
    return {fd, std::move(raw)};
  };

  auto measure_detail_video_bytes = [&](double cap_kbps) -> std::pair<int, size_t> {
    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = true;
    cfg.demo_camera_count = 1;
    cfg.width = 640;
    cfg.height = 360;
    cfg.fps = 30.0;
    cfg.bandwidth_cap_kbps = cap_kbps;
    cfg.nt4_config.enabled = false;
    cfg.config_path = tmp_dir / "cfg_bw.json";
    cfg.record_dir = tmp_dir / "rec_bw";
    cfg.load_persisted_config = false;

    VisionServer srv(cfg);
    EXPECT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/usb-macmini-port1/config",
                     R"({"stream":{"enabled":true,"max_fps":30.0,"scale":1.0,"quality":90}})")
                  .status,
              200);

    auto [ws_fd, raw] = open_ws_client(port);
    EXPECT_GE(ws_fd, 0);
    if (ws_fd < 0) {
      srv.Stop();
      return {0, 0};
    }

    // Select detail view for camera 0.
    const std::string sub =
        R"({"view":"detail","select_camera":"usb-macmini-port1"})";
    const auto sub_ws = nt4::EncodeWsFrame(
        nt4::WsOpcode::kText, reinterpret_cast<const uint8_t*>(sub.data()),
        sub.size(), /*masked=*/true);
    ::send(ws_fd, sub_ws.data(), sub_ws.size(), 0);

    // Subtest A (run on uncapped pass): verify oversized >64 KiB inbound WS
    // control frame closes ONLY the offending client with Close/EOF while
    // `ws_fd` stays alive.
    if (cap_kbps == 0.0) {
      auto [bad_fd, bad_raw] = open_ws_client(port);
      EXPECT_GE(bad_fd, 0);
      constexpr size_t kOversizedControlBytes = 70u * 1024u;
      const std::string big_payload(kOversizedControlBytes, 'x');
      const auto big_ws = nt4::EncodeWsFrame(
          nt4::WsOpcode::kText,
          reinterpret_cast<const uint8_t*>(big_payload.data()),
          big_payload.size(), /*masked=*/true);
      ::send(bad_fd, big_ws.data(), big_ws.size(), 0);

      bool saw_close_or_eof = false;
      uint16_t close_code = 0;
      uint8_t btmp[4096];
      for (int tries = 0; tries < 25; ++tries) {
        const ssize_t n = ::recv(bad_fd, btmp, sizeof(btmp), 0);
        if (n == 0) {
          saw_close_or_eof = true;
          break;
        }
        if (n < 0) break;
        bad_raw.insert(bad_raw.end(), btmp, btmp + n);
        nt4::WsFrame wf;
        while (nt4::TryDecodeWsFrame(bad_raw, wf)) {
          if (wf.opcode == nt4::WsOpcode::kClose) {
            saw_close_or_eof = true;
            if (wf.payload.size() >= 2) {
              close_code = static_cast<uint16_t>(
                  (static_cast<uint16_t>(wf.payload[0]) << 8u) |
                  static_cast<uint16_t>(wf.payload[1]));
            }
          }
        }
        if (saw_close_or_eof) break;
      }
      EXPECT_TRUE(saw_close_or_eof)
          << "Oversized >64 KiB WS control frame was not closed by server";
      if (close_code != 0) {
        EXPECT_EQ(close_code, 1009u);
      }
      ::close(bad_fd);
    }

    // Measure VIS2 binary frames delivered over an 850 ms window.
    timeval short_tv{.tv_sec = 0, .tv_usec = 80000};
    ::setsockopt(ws_fd, SOL_SOCKET, SO_RCVTIMEO, &short_tv, sizeof(short_tv));
    const auto start = std::chrono::steady_clock::now();
    const auto end = start + std::chrono::milliseconds(850);
    int vis2_frames = 0;
    size_t vis2_bytes = 0;
    uint8_t tmp[16384];
    while (std::chrono::steady_clock::now() < end) {
      nt4::WsFrame wf;
      while (nt4::TryDecodeWsFrame(raw, wf)) {
        if (wf.opcode == nt4::WsOpcode::kBinary &&
            wf.payload.size() >= kVis2HeaderBytes) {
          uint32_t magic = 0;
          std::memcpy(&magic, wf.payload.data(), sizeof(magic));
          if (magic == kVis2Magic) {
            ++vis2_frames;
            vis2_bytes += wf.payload.size();
          }
        }
      }
      const ssize_t n = ::recv(ws_fd, tmp, sizeof(tmp), 0);
      if (n > 0) {
        raw.insert(raw.end(), tmp, tmp + n);
      } else if (n == 0) {
        break;
      }
    }
    ::close(ws_fd);
    srv.Stop();
    return {vis2_frames, vis2_bytes};
  };

  // Subtest B: Compare uncapped vs 50 kbps capped VIS2 delivery.
  const auto [uncapped_frames, uncapped_bytes] =
      measure_detail_video_bytes(0.0);
  const auto [capped_frames, capped_bytes] = measure_detail_video_bytes(50.0);

  EXPECT_GE(uncapped_frames, 5);
  EXPECT_GT(uncapped_bytes, 40000u);
  EXPECT_GE(capped_frames, 1) << "Bandwidth cap starved all video frames";
  EXPECT_LT(capped_bytes, uncapped_bytes / 3u)
      << "bandwidth_cap_kbps=50 failed to throttle video bytes (capped="
      << capped_bytes << ", uncapped=" << uncapped_bytes << ")";
  EXPECT_LT(capped_frames, uncapped_frames)
      << "bandwidth_cap_kbps=50 failed to reduce frame count (capped="
      << capped_frames << ", uncapped=" << uncapped_frames << ")";

  // Subtest C: Trickle WS reader (reads small chunks <1 frame per stall window
  // so legacy tx_stalled_since_ns keeps resetting, yet never finishes a frame
  // within kWsFrameSendDeadlineNs = 5 s) must be cleanly evicted!
  {
    class NoisyFrameSource final : public CameraSource {
     public:
      explicit NoisyFrameSource(const CameraSourceConfig& scfg) : cfg_(scfg) {
        mode_.width = 640;
        mode_.height = 360;
        mode_.fps = 30.0;
        mode_.format = PixelFormat::kGray8;
        // High-entropy noise guarantees large (~100-180 KB) q=95 JPEG frames
        // that saturate loopback TCP buffers within a few ticks.
        pixels_.resize(static_cast<size_t>(mode_.width) * mode_.height);
        uint32_t rng = 0x12345678u;
        for (uint8_t& px : pixels_) {
          rng = rng * 1664525u + 1013904223u;
          px = static_cast<uint8_t>(rng >> 24u);
        }
      }
      ~NoisyFrameSource() override { Stop(); }
      uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string device_id() const override { return cfg_.device_path; }
      std::string name() const override { return cfg_.name; }
      std::vector<CameraMode> SupportedModes() const override { return {mode_}; }
      CameraMode CurrentMode() const override { return mode_; }
      bool SetMode(const CameraMode& m) override {
        mode_ = m;
        return true;
      }
      CameraControls GetControls() const override { return {}; }
      bool SetControls(const CameraControls&) override { return true; }
      void SetFrameCallback(FrameCallback cb) override {
        std::lock_guard lk(mu_);
        cb_ = std::move(cb);
      }
      void SetConnectionCallback(ConnectionCallback) override {}
      bool Start() override {
        if (running_.exchange(true, std::memory_order_acq_rel)) return true;
        worker_ = std::thread([this]() {
          uint64_t seq = 0;
          while (running_.load(std::memory_order_acquire)) {
            FrameCallback cb;
            {
              std::lock_guard lk(mu_);
              cb = cb_;
            }
            if (cb) {
              FrameMetadata meta;
              meta.camera_id = cfg_.camera_id;
              meta.sequence_number = ++seq;
              meta.capture_time_ns = steady_now_ns();
              meta.width = mode_.width;
              meta.height = mode_.height;
              meta.stride = mode_.width;
              meta.format = PixelFormat::kGray8;
              cb(Frame::Borrowed(meta, pixels_.data(), pixels_.size()));
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
          }
        });
        return true;
      }
      void Stop() override {
        if (!running_.exchange(false, std::memory_order_acq_rel)) return;
        if (worker_.joinable()) worker_.join();
      }
      bool IsRunning() const override {
        return running_.load(std::memory_order_acquire);
      }
      bool IsConnected() const override {
        return running_.load(std::memory_order_acquire);
      }

     private:
      CameraSourceConfig cfg_;
      CameraMode mode_;
      std::vector<uint8_t> pixels_;
      std::mutex mu_;
      FrameCallback cb_;
      std::atomic<bool> running_{false};
      std::thread worker_;
    };

    auto fake_now_ns =
        std::make_shared<std::atomic<int64_t>>(steady_now_ns());
    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = false;
    cfg.field_layout_path = "demo-arena";
    cfg.width = 640;
    cfg.height = 360;
    cfg.fps = 30.0;
    cfg.bandwidth_cap_kbps = 0.0;
    cfg.http_send_buf_bytes = 4096;
    cfg.nt4_config.enabled = false;
    cfg.config_path = tmp_dir / "cfg_trickle.json";
    cfg.record_dir = tmp_dir / "rec_trickle";
    cfg.load_persisted_config = false;
    cfg.clock_fn = [fake_now_ns]() {
      return fake_now_ns->load(std::memory_order_acquire);
    };
    cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
      CaptureDevice d;
      d.id = "/dev/noisy0";
      d.stable_key = "usb-noisy-cam0";
      d.name = "noisy-cam";
      return {d};
    };
    cfg.camera_source_factory =
        [](const CameraSourceConfig& scfg) -> std::unique_ptr<CameraSource> {
      return std::make_unique<NoisyFrameSource>(scfg);
    };

    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();
    ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/usb-noisy-cam0/config",
                     R"({"stream":{"enabled":true,"max_fps":60.0,"scale":1.0,"quality":95}})")
                  .status,
              200);

    auto [slow_fd, slow_raw] = open_ws_client(port, /*rcvbuf_bytes=*/4096);
    ASSERT_GE(slow_fd, 0);
    const std::string sub =
        R"({"view":"detail","select_camera":"usb-noisy-cam0"})";
    const auto sub_ws = nt4::EncodeWsFrame(
        nt4::WsOpcode::kText, reinterpret_cast<const uint8_t*>(sub.data()),
        sub.size(), /*masked=*/true);
    ::send(slow_fd, sub_ws.data(), sub_ws.size(), 0);

    // Wait until the camera pipeline has actually processed at least 2 frames
    // (under TSan + parallel shards, initial pipeline warmup can exceed 500 ms)
    // so BroadcastLoop definitely has noisy JPEG frames to flood slow_fd.
    bool cam_warmed_up = false;
    for (int i = 0; i < 200; ++i) {
      const auto st = DoHttp(port, "GET", "/api/state");
      if (st.status == 200) {
        const auto sj = nlohmann::json::parse(st.body, nullptr, false);
        if (sj.is_object() && sj.contains("cameras") &&
            sj["cameras"].is_array()) {
          for (const auto& cam : sj["cameras"]) {
            if (cam.value("stable_key", "") == "usb-noisy-cam0" &&
                cam.value("frames_processed", 0ULL) >= 2ULL) {
              cam_warmed_up = true;
              break;
            }
          }
        }
      }
      if (cam_warmed_up) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    ASSERT_TRUE(cam_warmed_up) << "usb-noisy-cam0 did not process frames";

    // Step mock clock by +600 ms per tick without reading so BroadcastLoop
    // rapidly saturates the loopback TCP send buffer with ~150 KB frames.
    for (int i = 0; i < 30; ++i) {
      fake_now_ns->fetch_add(600LL * kNsPerMs, std::memory_order_acq_rel);
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }

    // Trickle-read 256 B per +900 ms step (< 1.5 s send-stall window) across
    // > 13 s of mock time so kWsFrameSendDeadlineNs (5 s) evicts the client.
    uint8_t trickle_buf[256];
    for (int step = 0; step < 15; ++step) {
      fake_now_ns->fetch_add(900LL * kNsPerMs, std::memory_order_acq_rel);
      (void)::recv(slow_fd, trickle_buf, sizeof(trickle_buf), MSG_DONTWAIT);
      std::this_thread::sleep_for(std::chrono::milliseconds(30));
    }

    // Drain any already-buffered bytes; the server must have closed slow_fd!
    timeval drain_tv{.tv_sec = 0, .tv_usec = 100000};
    ::setsockopt(slow_fd, SOL_SOCKET, SO_RCVTIMEO, &drain_tv, sizeof(drain_tv));
    uint8_t drain_buf[16384];
    bool saw_eof = false;
    for (int i = 0; i < 200; ++i) {
      const ssize_t n = ::recv(slow_fd, drain_buf, sizeof(drain_buf), 0);
      if (n == 0) {
        saw_eof = true;
        break;
      }
      if (n < 0) {
        fake_now_ns->fetch_add(1'000LL * kNsPerMs, std::memory_order_acq_rel);
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
    }
    EXPECT_TRUE(saw_eof) << "Stalled/trickle WS reader was not evicted";
    ::close(slow_fd);
    srv.Stop();
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     FusionLoopComputesLiveClockSyncBeforeHistoricalFramePairing) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_live_clock_sync_pairing_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  static constexpr uint32_t kWidthPx = 640u;
  static constexpr uint32_t kHeightPx = 360u;
  const FieldLayout layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 180.0, kWidthPx, kHeightPx);
  const auto ext0 =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.15, 0.48, 0.0, -5.0, 0.0);
  const auto ext1 =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.15, 0.48, 0.0, -5.0, 0.0);
  const auto robot_pose = MakeFieldRobotPose(2.2, 4.0, 0.04, 0.0);
  std::vector<uint8_t> gray0, gray1;
  ASSERT_GE(
      RenderFieldTagsGray8(layout, cam_model, ext0, robot_pose, gray0).size(),
      2u);
  ASSERT_GE(
      RenderFieldTagsGray8(layout, cam_model, ext1, robot_pose, gray1).size(),
      2u);

  const auto cfg_path = tmp_dir / "vision_config.json";
  auto make_cam_cfg = [&](const std::string& key, const std::string& name,
                          double y_m) -> nlohmann::json {
    return {
        {"stable_key", key},
        {"name", name},
        {"enabled", true},
        {"requested_mode",
         {{"width", kWidthPx}, {"height", kHeightPx}, {"fps", 30.0}}},
        {"extrinsics",
         {{"x_m", 0.25},
          {"y_m", y_m},
          {"z_m", 0.48},
          {"roll_deg", 0.0},
          {"pitch_deg", -5.0},
          {"yaw_deg", 0.0}}},
        {"calibrations",
         {{"640x360",
           {{"width", kWidthPx},
            {"height", kHeightPx},
            {"fx", 520.0},
            {"fy", 520.0},
            {"cx", 320.0},
            {"cy", 180.0},
            {"distortion_model", "brown_conrady"},
            {"dist_coeffs", {0.0, 0.0, 0.0, 0.0, 0.0}},
            {"reproj_error_px", 0.15},
            {"quality_label", "Good"}}}}},
    };
  };
  {
    const nlohmann::json raw_cfg = {
        {"schema_version", 1},
        {"match_lock", false},
        {"cameras",
         {{"usb-sync-cam0", make_cam_cfg("usb-sync-cam0", "cam-left", 0.15)},
          {"usb-sync-cam1", make_cam_cfg("usb-sync-cam1", "cam-right", -0.15)}}},
    };
    std::ofstream ofs(cfg_path);
    ASSERT_TRUE(ofs.good());
    ofs << raw_cfg.dump(2);
  }

  class ScriptedTimestampSource final : public CameraSource {
   public:
    ScriptedTimestampSource(const CameraSourceConfig& cfg,
                            std::vector<uint8_t> gray,
                            std::vector<int64_t> capture_times_ns)
        : cfg_(cfg),
          gray_(std::move(gray)),
          times_(std::move(capture_times_ns)) {
      mode_.width = kWidthPx;
      mode_.height = kHeightPx;
      mode_.fps = 30.0;
      mode_.format = PixelFormat::kGray8;
    }
    ~ScriptedTimestampSource() override { Stop(); }

    uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string device_id() const override { return cfg_.device_path; }
    std::string name() const override { return cfg_.name; }
    std::vector<CameraMode> SupportedModes() const override { return {mode_}; }
    CameraMode CurrentMode() const override { return mode_; }
    bool SetMode(const CameraMode& m) override {
      mode_ = m;
      return true;
    }
    CameraControls GetControls() const override { return {}; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback cb) override {
      std::lock_guard lk(mu_);
      cb_ = std::move(cb);
    }
    void SetConnectionCallback(ConnectionCallback) override {}
    bool Start() override {
      if (running_.exchange(true, std::memory_order_acq_rel)) return true;
      worker_ = std::thread([this]() {
        uint64_t seq = 0;
        for (int64_t ts_ns : times_) {
          if (!running_.load(std::memory_order_acquire)) break;
          FrameCallback cb;
          {
            std::lock_guard lk(mu_);
            cb = cb_;
          }
          if (cb) {
            FrameMetadata meta;
            meta.camera_id = cfg_.camera_id;
            meta.sequence_number = ++seq;
            meta.capture_time_ns = ts_ns;
            meta.width = mode_.width;
            meta.height = mode_.height;
            meta.stride = mode_.width;
            meta.format = PixelFormat::kGray8;
            cb(Frame::Borrowed(meta, gray_.data(), gray_.size()));
          }
          // Give CameraRunner time to process each frame into recent_results
          // so the mailbox never overwrites the earlier frame before it runs.
          std::this_thread::sleep_for(std::chrono::milliseconds(40));
        }
      });
      return true;
    }
    void Stop() override {
      if (!running_.exchange(false, std::memory_order_acq_rel)) return;
      if (worker_.joinable()) worker_.join();
    }
    bool IsRunning() const override {
      return running_.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return running_.load(std::memory_order_acquire);
    }

   private:
    CameraSourceConfig cfg_;
    std::vector<uint8_t> gray_;
    std::vector<int64_t> times_;
    CameraMode mode_;
    std::mutex mu_;
    FrameCallback cb_;
    std::atomic<bool> running_{false};
    std::thread worker_;
  };

  constexpr int64_t kBaseTimeNs = 100'000'000'000LL;
  constexpr int64_t kSkewNs = 20LL * kNsPerMs;
  const int64_t t_common_ns = kBaseTimeNs;
  const int64_t t_newer_ns = kBaseTimeNs + kSkewNs;
  const int64_t t_now_ns = t_newer_ns + 5LL * kNsPerMs;

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.field_layout_path = "demo-arena";
  cfg.width = kWidthPx;
  cfg.height = kHeightPx;
  cfg.fps = 30.0;
  cfg.nt4_config.enabled = false;
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = true;
  cfg.clock_fn = []() { return t_now_ns; };
  cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    CaptureDevice d0;
    d0.id = "/dev/sync0";
    d0.stable_key = "usb-sync-cam0";
    d0.name = "cam-left";
    CaptureDevice d1;
    d1.id = "/dev/sync1";
    d1.stable_key = "usb-sync-cam1";
    d1.name = "cam-right";
    return {d0, d1};
  };
  cfg.camera_source_factory =
      [gray0, gray1](
          const CameraSourceConfig& scfg) -> std::unique_ptr<CameraSource> {
    if (scfg.stable_key == "usb-sync-cam0") {
      // cam0 has a historical frame at t_common_ns AND a live frame 20 ms newer.
      return std::make_unique<ScriptedTimestampSource>(
          scfg, gray0, std::vector<int64_t>{t_common_ns, t_newer_ns});
    }
    // cam1's live frame is at t_common_ns -> pairing matches cam0's historical
    // t_common_ns (0 ms paired skew), while LIVE skew is 20 ms!
    return std::make_unique<ScriptedTimestampSource>(
        scfg, gray1, std::vector<int64_t>{t_common_ns});
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  bool verified = false;
  double observed_spread_ms = -1.0;
  size_t contrib_count = 0;
  for (int i = 0; i < 80; ++i) {
    auto r = DoHttp(port, "GET", "/api/state");
    if (r.status == 200) {
      const auto st = nlohmann::json::parse(r.body);
      const bool fusion_valid = st["fusion"].value("valid", false);
      contrib_count = st["fusion"]["contributing_cameras"].size();
      observed_spread_ms = st["clock_sync"].value("spread_ms", -1.0);
      // Wait until cam0 has processed frame #2 (capture_time_ns == t_newer_ns)
      // and both cameras are contributing to fusion.
      bool cam0_on_second = false;
      for (const auto& c : st["cameras"]) {
        if (c.value("stable_key", "") == "usb-sync-cam0" &&
            c.value("frames_processed", 0) >= 2) {
          cam0_on_second = true;
        }
      }
      if (cam0_on_second && fusion_valid && contrib_count == 2u &&
          observed_spread_ms >= 15.0) {
        verified = true;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  EXPECT_TRUE(verified)
      << "Expected live clock_sync.spread_ms ~20ms (not masked to 0ms by "
         "historical pairing); got spread_ms="
      << observed_spread_ms << " contributing_cameras=" << contrib_count;

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, OnDiskPoorCalibrationReportsPoorInSnapshotMetadata) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_poor_cal_snapshot_meta_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  const std::string cam_key = "usb-macmini-port1";
  const auto cfg_path = tmp_dir / "vision_config.json";
  {
    const nlohmann::json disk_cfg = {
        {"schema_version", 1},
        {"match_lock", false},
        {"cameras",
         {{cam_key,
           {{"stable_key", cam_key},
            {"name", "front-left"},
            {"enabled", true},
            {"requested_mode", {{"width", 640}, {"height", 360}, {"fps", 30.0}}},
            {"extrinsics",
             {{"x_m", 0.25},
              {"y_m", 0.15},
              {"z_m", 0.48},
              {"roll_deg", 0.0},
              {"pitch_deg", -5.0},
              {"yaw_deg", 0.0}}},
            {"calibrations",
             {{"640x360",
               {{"width", 640},
                {"height", 360},
                {"fx", 520.0},
                {"fy", 520.0},
                {"cx", 320.0},
                {"cy", 180.0},
                {"distortion_model", "brown_conrady"},
                {"k1", -0.05},
                {"k2", 0.01},
                {"p1", 0.0},
                {"p2", 0.0},
                {"k3", 0.0},
                {"reproj_error_px", 5.0},
                {"quality_label", "Good"}}},
              {"800x600",
               {{"width", 800},
                {"height", 600},
                {"fx", 650.0},
                {"fy", 650.0},
                {"cx", 400.0},
                {"cy", 300.0},
                {"distortion_model", "brown_conrady"},
                {"k1", -0.04},
                {"k2", 0.01},
                {"p1", 0.0},
                {"p2", 0.0},
                {"k3", 0.0},
                {"reproj_error_px", 0.20},
                {"held_out_reproj_error_px", 1.25},
                {"quality_label", "Good"}}},
              {"1280x720",
               {{"width", 1280},
                {"height", 720},
                {"fx", 900.0},
                {"fy", 900.0},
                {"cx", 640.0},
                {"cy", 360.0},
                {"distortion_model", "brown_conrady"},
                {"k1", -0.03},
                {"k2", 0.01},
                {"p1", 0.0},
                {"p2", 0.0},
                {"k3", 0.0},
                {"reproj_error_px", -1.0},
                {"quality_label", "Good"}}}}}}}}},
    };
    std::ofstream ofs(cfg_path);
    ASSERT_TRUE(ofs.good());
    ofs << disk_cfg.dump(2);
  }

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 30.0;
  cfg.field_layout_path = "demo-arena";
  cfg.nt4_config.enabled = false;
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = true;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  nlohmann::json st;
  for (int i = 0; i < 60; ++i) {
    auto r = DoHttp(port, "GET", "/api/state");
    ASSERT_EQ(r.status, 200);
    st = nlohmann::json::parse(r.body);
    if (!st["cameras"].empty() &&
        st["cameras"][0].value("frames_processed", 0ULL) >= 1u) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  const auto* cam = FindCameraJson(st, cam_key);
  ASSERT_NE(cam, nullptr);
  EXPECT_FALSE((*cam)["calibrated_for_resolution"].get<bool>());
  EXPECT_FALSE(st["fusion"]["valid"].get<bool>());
  ASSERT_TRUE((*cam)["calibrations"].contains("640x360"));
  EXPECT_EQ((*cam)["calibrations"]["640x360"]["quality_label"], "Poor");
  ASSERT_TRUE((*cam)["calibrations"].contains("800x600"));
  EXPECT_EQ((*cam)["calibrations"]["800x600"]["quality_label"], "Poor");
  ASSERT_TRUE((*cam)["calibrations"].contains("1280x720"));
  EXPECT_EQ((*cam)["calibrations"]["1280x720"]["quality_label"], "Unknown");
  EXPECT_NE((*cam)["fault_message"].get<std::string>().find("Poor"),
            std::string::npos);

  auto exp_r = DoHttp(port, "GET", "/api/config/export");
  ASSERT_EQ(exp_r.status, 200);
  const auto exp_j = nlohmann::json::parse(exp_r.body);
  EXPECT_EQ(exp_j["cameras"][cam_key]["calibrations"]["640x360"]["quality_label"],
            "Poor");
  EXPECT_EQ(exp_j["cameras"][cam_key]["calibrations"]["800x600"]["quality_label"],
            "Poor");
  EXPECT_EQ(
      exp_j["cameras"][cam_key]["calibrations"]["1280x720"]["quality_label"],
      "Unknown");

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     MatchLockImportAuthProtectionAndConcurrentMutationToctouGuard) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_match_lock_toctou_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  const auto tok_path = tmp_dir / "unlock.token";
  {
    std::ofstream ofs(tok_path);
    ofs << "match-lock-secret-99\n";
  }

  // Subtest A: /api/config/import must reject unauthenticated match_lock
  // transitions with HTTP 403 when unlocked, and fail closed with HTTP 423
  // when Match Lock is active (even with a valid unlock token or loopback).
  {
    std::atomic<bool> treat_as_loopback{true};
    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = true;
    cfg.demo_camera_count = 1;
    cfg.width = 640;
    cfg.height = 360;
    cfg.fps = 20.0;
    cfg.field_layout_path = "demo-arena";
    cfg.nt4_config.enabled = false;
    cfg.config_path = tmp_dir / "cfg_import_auth.json";
    cfg.record_dir = tmp_dir / "rec_import_auth";
    cfg.load_persisted_config = false;
    cfg.unlock_token_file = tok_path;
    cfg.peer_is_loopback = [&treat_as_loopback](int) {
      return treat_as_loopback.load(std::memory_order_acquire);
    };

    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    nlohmann::json base_cfg =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/config/export").body);
    nlohmann::json lock_imp = base_cfg;
    lock_imp["match_lock"] = true;
    lock_imp["disagreement_threshold_m"] = 0.42;

    // Remote unauthenticated import attempting to enable match_lock -> 403!
    treat_as_loopback.store(false, std::memory_order_release);
    auto r_no_tok =
        DoHttp(port, "POST", "/api/config/import", lock_imp.dump());
    EXPECT_EQ(r_no_tok.status, 403) << r_no_tok.body;
    EXPECT_EQ(nlohmann::json::parse(r_no_tok.body)["error"],
              "unlock_token_required");

    // Remote wrong token attempting to enable match_lock -> 403!
    auto r_bad_tok = DoHttp(port, "POST", "/api/config/import", lock_imp.dump(),
                            "X-Vision-Unlock-Token: wrong-token\r\n");
    EXPECT_EQ(r_bad_tok.status, 403) << r_bad_tok.body;
    EXPECT_EQ(nlohmann::json::parse(r_bad_tok.body)["error"],
              "invalid_unlock_token");

    // State must be completely untouched after rejected imports.
    auto st_after_reject =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_FALSE(st_after_reject["match_lock"].get<bool>());
    EXPECT_NEAR(st_after_reject["fusion"]["disagreement_threshold_m"]
                    .get<double>(),
                0.25, 1e-6);

    // Remote authorized import (valid X-Vision-Unlock-Token) may enable lock.
    auto r_auth_lock =
        DoHttp(port, "POST", "/api/config/import", lock_imp.dump(),
               "X-Vision-Unlock-Token: match-lock-secret-99\r\n");
    ASSERT_EQ(r_auth_lock.status, 200) << r_auth_lock.body;
    EXPECT_TRUE(
        nlohmann::json::parse(r_auth_lock.body)["match_lock"].get<bool>());

    // While Match Lock is active, /api/config/import MUST fail closed with 423
    // even if the JSON sets match_lock=false AND even from loopback or with a
    // valid unlock token!
    nlohmann::json unlock_imp = base_cfg;
    unlock_imp["match_lock"] = false;
    unlock_imp["disagreement_threshold_m"] = 0.77;

    auto r_remote_unlock_imp =
        DoHttp(port, "POST", "/api/config/import", unlock_imp.dump(),
               "X-Vision-Unlock-Token: match-lock-secret-99\r\n");
    EXPECT_EQ(r_remote_unlock_imp.status, 423) << r_remote_unlock_imp.body;

    treat_as_loopback.store(true, std::memory_order_release);
    auto r_local_unlock_imp =
        DoHttp(port, "POST", "/api/config/import", unlock_imp.dump());
    EXPECT_EQ(r_local_unlock_imp.status, 423) << r_local_unlock_imp.body;

    auto st_still_locked =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_TRUE(st_still_locked["match_lock"].get<bool>());
    EXPECT_NEAR(st_still_locked["fusion"]["disagreement_threshold_m"]
                    .get<double>(),
                0.42, 1e-6);

    srv.Stop();
  }

  // Subtest B: Deterministic Match Lock TOCTOU gate verification.
  // An in-flight mutating route (POST /api/cameras/rescan paused inside
  // enumerate_devices_fn) must finish BEFORE POST /api/config/match-lock
  // {"locked":true} returns HTTP 200, so zero mutations can land after Match
  // Lock is reported active.
  {
    class DummyLiveSource final : public CameraSource {
     public:
      explicit DummyLiveSource(const CameraSourceConfig& scfg) : cfg_(scfg) {
        mode_.width = 320;
        mode_.height = 240;
        mode_.fps = 15.0;
        mode_.format = PixelFormat::kGray8;
      }
      ~DummyLiveSource() override { Stop(); }
      uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string device_id() const override { return cfg_.device_path; }
      std::string name() const override { return cfg_.name; }
      std::vector<CameraMode> SupportedModes() const override { return {mode_}; }
      CameraMode CurrentMode() const override { return mode_; }
      bool SetMode(const CameraMode& m) override {
        mode_ = m;
        return true;
      }
      CameraControls GetControls() const override { return {}; }
      bool SetControls(const CameraControls&) override { return true; }
      void SetFrameCallback(FrameCallback) override {}
      void SetConnectionCallback(ConnectionCallback) override {}
      bool Start() override {
        running_.store(true, std::memory_order_release);
        return true;
      }
      void Stop() override {
        running_.store(false, std::memory_order_release);
      }
      bool IsRunning() const override {
        return running_.load(std::memory_order_acquire);
      }
      bool IsConnected() const override {
        return running_.load(std::memory_order_acquire);
      }

     private:
      CameraSourceConfig cfg_;
      CameraMode mode_;
      std::atomic<bool> running_{false};
    };

    auto plug_cam1 = std::make_shared<std::atomic<bool>>(false);
    auto pause_enum = std::make_shared<std::atomic<bool>>(false);
    auto in_enum = std::make_shared<std::atomic<bool>>(false);
    auto release_enum = std::make_shared<std::atomic<bool>>(false);

    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = false;
    cfg.width = 320;
    cfg.height = 240;
    cfg.fps = 15.0;
    cfg.field_layout_path = "demo-arena";
    cfg.nt4_config.enabled = false;
    cfg.config_path = tmp_dir / "cfg_toctou.json";
    cfg.record_dir = tmp_dir / "rec_toctou";
    cfg.load_persisted_config = false;
    cfg.enumerate_devices_fn =
        [plug_cam1, pause_enum, in_enum, release_enum]()
        -> std::vector<CaptureDevice> {
      if (pause_enum->exchange(false, std::memory_order_acq_rel)) {
        in_enum->store(true, std::memory_order_release);
        for (int i = 0;
             i < 150 && !release_enum->load(std::memory_order_acquire); ++i) {
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
      }
      std::vector<CaptureDevice> out;
      CaptureDevice d0;
      d0.id = "/dev/toctou0";
      d0.stable_key = "usb-toctou-0";
      d0.name = "cam0";
      out.push_back(std::move(d0));
      if (plug_cam1->load(std::memory_order_acquire)) {
        CaptureDevice d1;
        d1.id = "/dev/toctou1";
        d1.stable_key = "usb-toctou-1";
        d1.name = "cam1";
        out.push_back(std::move(d1));
      }
      return out;
    };
    cfg.camera_source_factory =
        [](const CameraSourceConfig& scfg) -> std::unique_ptr<CameraSource> {
      return std::make_unique<DummyLiveSource>(scfg);
    };

    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    plug_cam1->store(true, std::memory_order_release);
    pause_enum->store(true, std::memory_order_release);

    HttpResponse rescan_resp;
    std::thread rescan_th([&]() {
      rescan_resp = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
    });

    for (int i = 0; i < 100 && !in_enum->load(std::memory_order_acquire); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    ASSERT_TRUE(in_enum->load(std::memory_order_acquire));

    std::atomic<bool> lock_returned{false};
    HttpResponse lock_resp;
    std::thread lock_th([&]() {
      lock_resp =
          DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})");
      lock_returned.store(true, std::memory_order_release);
    });

    // Give match-lock request plenty of time to arrive; it MUST wait for the
    // in-flight rescan to finish instead of returning 200 while rescan is
    // still mutating topology.
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    const bool locked_prematurely =
        lock_returned.load(std::memory_order_acquire);
    release_enum->store(true, std::memory_order_release);

    rescan_th.join();
    lock_th.join();

    EXPECT_FALSE(locked_prematurely)
        << "Match Lock returned 200 while an in-flight POST /api/cameras/rescan "
           "was still mutating server state (TOCTOU gap)";
    ASSERT_EQ(rescan_resp.status, 200);
    ASSERT_EQ(lock_resp.status, 200);
    const auto lock_st = nlohmann::json::parse(lock_resp.body);
    EXPECT_TRUE(lock_st["match_lock"].get<bool>());
    EXPECT_EQ(lock_st["cameras"].size(), 2u);

    srv.Stop();
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     CameraRenameUpdatesPipelineRecorderAndReplayBlocksAutoRecord) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_rename_and_replay_autorecord_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  // 1. Camera rename must update CameraRunner::SetPipelineCameraName() so
  //    auto-recorded frames and manual snapshots carry the new camera name.
  const auto rec_dir = tmp_dir / "live_rec";
  {
    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = true;
    cfg.demo_camera_count = 1;
    cfg.width = 640;
    cfg.height = 360;
    cfg.fps = 30.0;
    cfg.field_layout_path = "demo-arena";
    cfg.nt4_config.enabled = false;
    cfg.config_path = tmp_dir / "cfg_rename.json";
    cfg.record_dir = rec_dir;
    cfg.load_persisted_config = false;

    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();
    const std::string key = "usb-macmini-port1";

    // Rename camera BEFORE enabling auto_record.
    ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/" + key + "/config",
                     R"({"name":"turret-renamed"})")
                  .status,
              200);
    ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/" + key + "/config",
                     R"({"auto_record":true})")
                  .status,
              200);

    bool saw_renamed_recording = false;
    std::string observed_cam_name;
    for (int i = 0; i < 80; ++i) {
      auto r = DoHttp(port, "GET", "/api/recordings");
      ASSERT_EQ(r.status, 200);
      const auto recs = nlohmann::json::parse(r.body);
      if (recs.is_array() && !recs.empty()) {
        for (const auto& entry : recs) {
          observed_cam_name =
              entry["metadata"].value("camera_name", std::string());
          if (observed_cam_name == "turret-renamed") {
            saw_renamed_recording = true;
            break;
          }
        }
        if (saw_renamed_recording) break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_TRUE(saw_renamed_recording)
        << "Auto-recorded frame after rename had camera_name='"
        << observed_cam_name << "' instead of 'turret-renamed'";

    // Also verify rename via /api/config/import updates pipeline camera name.
    nlohmann::json imp =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/config/export").body);
    imp["cameras"][key]["name"] = "imported-cam-name";
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/import", imp.dump()).status,
              200);
    bool saw_imported_name = false;
    for (int i = 0; i < 80; ++i) {
      auto r = DoHttp(port, "GET", "/api/recordings");
      ASSERT_EQ(r.status, 200);
      const auto recs = nlohmann::json::parse(r.body);
      for (const auto& entry : recs) {
        if (entry["metadata"].value("camera_name", std::string()) ==
            "imported-cam-name") {
          saw_imported_name = true;
          break;
        }
      }
      if (saw_imported_name) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_TRUE(saw_imported_name)
        << "Auto-recorded frame after /api/config/import rename missed "
           "SetPipelineCameraName()";

    srv.Stop();
  }

  // 2. --replay mode MUST fail closed on auto_record=true and NEVER write
  //    replayed frames back to disk.
  {
    const auto replay_out_dir = tmp_dir / "replay_should_stay_empty";
    ServerConfig rcfg;
    rcfg.bind_address = "127.0.0.1";
    rcfg.port = 0;
    rcfg.demo_mode = false;
    rcfg.replay_dir = rec_dir;
    rcfg.replay_fps = 30.0;
    rcfg.replay_loop = true;
    rcfg.replay_publish_nt = false;
    rcfg.field_layout_path = "demo-arena";
    rcfg.nt4_config.enabled = false;
    rcfg.config_path = tmp_dir / "cfg_replay_ar.json";
    rcfg.record_dir = replay_out_dir;
    rcfg.load_persisted_config = false;

    VisionServer rsrv(rcfg);
    ASSERT_TRUE(rsrv.Start());
    const uint16_t rport = rsrv.bound_port();

    nlohmann::json st;
    std::string replay_key;
    for (int i = 0; i < 80; ++i) {
      auto r = DoHttp(rport, "GET", "/api/state");
      ASSERT_EQ(r.status, 200);
      st = nlohmann::json::parse(r.body);
      if (!st["cameras"].empty() &&
          st["cameras"][0].value("frames_processed", 0ULL) >= 1u) {
        replay_key = st["cameras"][0]["stable_key"].get<std::string>();
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    ASSERT_FALSE(replay_key.empty());

    auto ar_resp = DoHttp(rport, "POST", "/api/cameras/" + replay_key + "/config",
                          R"({"auto_record":true})");
    EXPECT_EQ(ar_resp.status, 400)
        << "auto_record=true in --replay mode must fail closed with HTTP 400; "
           "body="
        << ar_resp.body;

    // Wait across multiple replay frames to verify nothing is written to disk.
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    auto legacy_st =
        nlohmann::json::parse(DoHttp(rport, "GET", "/api/status").body);
    EXPECT_FALSE(legacy_st["auto_record"].get<bool>());
    EXPECT_EQ(legacy_st["recording"]["frames_written"].get<uint64_t>(), 0u);
    auto recs_resp =
        nlohmann::json::parse(DoHttp(rport, "GET", "/api/recordings").body);
    EXPECT_TRUE(recs_resp.empty());

    rsrv.Stop();
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, WsCapacityLimitReturns503AndCalibrationSolveDoesNotDeadlock) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_ws503_and_calsolve_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 30.0;
  cfg.field_layout_path = "demo-arena";
  cfg.nt4_config.enabled = false;
  cfg.config_path = tmp_dir / "cfg_ws_cal.json";
  cfg.record_dir = tmp_dir / "rec_ws_cal";
  cfg.load_persisted_config = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  const std::string key = "usb-macmini-port1";

  // 1. Fill all 32 WebSocket slots and verify 33rd client receives HTTP 503
  //    without blocking BroadcastLoop or existing clients.
  constexpr size_t kMaxClients = 32;
  std::vector<int> ws_fds;
  ws_fds.reserve(kMaxClients);
  auto open_ws = [&]() -> std::pair<int, std::string> {
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return {-1, ""};
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      ::close(fd);
      return {-1, ""};
    }
    const std::string req =
        "GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
        "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
        "Sec-WebSocket-Version: 13\r\n\r\n";
    ::send(fd, req.data(), req.size(), 0);
    timeval tv{.tv_sec = 2, .tv_usec = 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    std::string resp;
    char buf[1024];
    while (resp.find("\r\n\r\n") == std::string::npos) {
      const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) break;
      resp.append(buf, static_cast<size_t>(n));
    }
    return {fd, resp};
  };

  for (size_t i = 0; i < kMaxClients; ++i) {
    auto [fd, resp] = open_ws();
    ASSERT_GE(fd, 0) << "client " << i;
    ASSERT_NE(resp.find("101 Switching Protocols"), std::string::npos)
        << "client " << i << ": " << resp;
    ws_fds.push_back(fd);
  }
  {
    auto [fd33, resp33] = open_ws();
    EXPECT_NE(resp33.find("503 Service Unavailable"), std::string::npos)
        << resp33;
    if (fd33 >= 0) ::close(fd33);
  }
  for (int fd : ws_fds) ::close(fd);

  // 2. Run CalibrationSession::Solve() concurrently with GET /api/state and
  //    POST /identify to verify lock-free solve execution with no races/stalls,
  //    and verify Match Lock fails closed with HTTP 423 on /calibrate/solve.
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/start",
                   R"({"board_type":"aprilgrid","cols":5,"rows":4,"min_samples":12})")
                .status,
            200);
  for (int i = 0; i < 12; ++i) {
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/capture", "{}")
            .status,
        200);
  }

  ASSERT_EQ(DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
                .status,
            200);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/solve", "{}")
          .status,
      423);
  ASSERT_EQ(DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})")
                .status,
            200);

  std::atomic<bool> solve_done{false};
  std::atomic<int> state_polls_ok{0};
  HttpResponse solve_resp;
  std::thread poll_th([&]() {
    while (!solve_done.load(std::memory_order_acquire)) {
      if (DoHttp(port, "GET", "/api/state").status == 200) {
        state_polls_ok.fetch_add(1, std::memory_order_relaxed);
      }
      (void)DoHttp(port, "POST", "/api/cameras/" + key + "/identify", "{}");
    }
  });
  solve_resp =
      DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/solve", "{}");
  solve_done.store(true, std::memory_order_release);
  poll_th.join();

  ASSERT_EQ(solve_resp.status, 200) << solve_resp.body;
  const auto solved_st = nlohmann::json::parse(solve_resp.body);
  const auto* cam = FindCameraJson(solved_st, key);
  ASSERT_NE(cam, nullptr);
  EXPECT_TRUE((*cam)["calibrated_for_resolution"].get<bool>());
  EXPECT_GT(state_polls_ok.load(std::memory_order_relaxed), 0);

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

struct PrecomputedUnprojectGrid {
  int width{0};
  int height{0};
  // Stores normalized ray (xn, yn) for integer coordinates (x, y) in
  // [0..width] x [0..height] so subpixel samples interpolate in O(1).
  std::vector<std::array<double, 2>> rays;

  static PrecomputedUnprojectGrid Build(const gpu_apriltags::CameraModel& cam) {
    PrecomputedUnprojectGrid g;
    g.width = cam.width;
    g.height = cam.height;
    const int gw = g.width + 1;
    const int gh = g.height + 1;
    g.rays.resize(static_cast<size_t>(gw) * static_cast<size_t>(gh));
    for (int y = 0; y < gh; ++y) {
      for (int x = 0; x < gw; ++x) {
        const auto ray =
            cam.unproject(static_cast<double>(x), static_cast<double>(y));
        g.rays[static_cast<size_t>(y) * static_cast<size_t>(gw) +
               static_cast<size_t>(x)] = {ray[0], ray[1]};
      }
    }
    return g;
  }

  std::array<double, 3> SampleRay(double u, double v) const noexcept {
    const double uc = std::clamp(u, 0.0, static_cast<double>(width));
    const double vc = std::clamp(v, 0.0, static_cast<double>(height));
    const int x0 = std::min(static_cast<int>(std::floor(uc)), width - 1);
    const int y0 = std::min(static_cast<int>(std::floor(vc)), height - 1);
    const double fx = uc - static_cast<double>(x0);
    const double fy = vc - static_cast<double>(y0);
    const int gw = width + 1;
    const auto& r00 = rays[static_cast<size_t>(y0) * gw + x0];
    const auto& r10 = rays[static_cast<size_t>(y0) * gw + (x0 + 1)];
    const auto& r01 = rays[static_cast<size_t>(y0 + 1) * gw + x0];
    const auto& r11 = rays[static_cast<size_t>(y0 + 1) * gw + (x0 + 1)];
    const double xn = (1.0 - fx) * (1.0 - fy) * r00[0] +
                      fx * (1.0 - fy) * r10[0] +
                      (1.0 - fx) * fy * r01[0] + fx * fy * r11[0];
    const double yn = (1.0 - fx) * (1.0 - fy) * r00[1] +
                      fx * (1.0 - fy) * r10[1] +
                      (1.0 - fx) * fy * r01[1] + fx * fy * r11[1];
    return {xn, yn, 1.0};
  }
};

struct SyntheticCheckerboardPose {
  double u_frac{0.5};
  double v_frac{0.5};
  double depth_m{0.36};
  double rx_rad{0.0};
  double ry_rad{0.0};
  double rz_rad{0.0};
};

// Renders a distorted, anti-aliased Gray8 checkerboard image for the given
// CameraModel, inner-corner dimensions (cols x rows), square size, and pose.
std::vector<uint8_t> RenderDistortedCheckerboardGray8(
    const gpu_apriltags::CameraModel& cam,
    const PrecomputedUnprojectGrid& ray_grid,
    int cols,
    int rows,
    double square_size_m,
    const SyntheticCheckerboardPose& pose) {
  constexpr uint8_t kBackgroundGray = 118u;
  constexpr uint8_t kDarkSquareGray = 22u;
  constexpr uint8_t kLightSquareGray = 236u;
  constexpr double kQuietBorderSquares = 0.9;
  constexpr double kRayPlaneEps = 1e-9;
  constexpr std::array<double, 2> kSubOffsets = {-0.25, 0.25};

  const int W = cam.width;
  const int H = cam.height;
  std::vector<uint8_t> img(static_cast<size_t>(W) * static_cast<size_t>(H),
                           kBackgroundGray);

  const double cx_m =
      (pose.u_frac * static_cast<double>(W) - cam.cx) * pose.depth_m / cam.fx;
  const double cy_m =
      (pose.v_frac * static_cast<double>(H) - cam.cy) * pose.depth_m / cam.fy;
  const std::array<double, 3> t_center = {cx_m, cy_m, pose.depth_m};

  const double crx = std::cos(pose.rx_rad), srx = std::sin(pose.rx_rad);
  const double cry = std::cos(pose.ry_rad), sry = std::sin(pose.ry_rad);
  const double crz = std::cos(pose.rz_rad), srz = std::sin(pose.rz_rad);
  // R = Rz * Ry * Rx (columns are board X, Y, Z axes in camera frame).
  const std::array<double, 3> axis_x = {crz * cry, srz * cry, -sry};
  const std::array<double, 3> axis_y = {
      crz * sry * srx - srz * crx, srz * sry * srx + crz * crx, cry * srx};
  const std::array<double, 3> axis_z = {
      crz * sry * crx + srz * srx, srz * sry * crx - crz * srx, cry * crx};

  auto dot3 = [](const std::array<double, 3>& a,
                 const std::array<double, 3>& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  };

  const double board_center_x_m = static_cast<double>(cols - 1) * 0.5 * square_size_m;
  const double board_center_y_m = static_cast<double>(rows - 1) * 0.5 * square_size_m;
  const double min_sq_x_m = -square_size_m;
  const double max_sq_x_m = static_cast<double>(cols) * square_size_m;
  const double min_sq_y_m = -square_size_m;
  const double max_sq_y_m = static_cast<double>(rows) * square_size_m;
  const double min_paper_x_m = min_sq_x_m - kQuietBorderSquares * square_size_m;
  const double max_paper_x_m = max_sq_x_m + kQuietBorderSquares * square_size_m;
  const double min_paper_y_m = min_sq_y_m - kQuietBorderSquares * square_size_m;
  const double max_paper_y_m = max_sq_y_m + kQuietBorderSquares * square_size_m;
  const double n_dot_t = dot3(axis_z, t_center);

  for (int py = 0; py < H; ++py) {
    uint8_t* row_ptr = img.data() + static_cast<size_t>(py) * W;
    for (int px = 0; px < W; ++px) {
      double accum = 0.0;
      for (double dy : kSubOffsets) {
        for (double dx : kSubOffsets) {
          const auto ray = ray_grid.SampleRay(
              static_cast<double>(px) + dx, static_cast<double>(py) + dy);
          const double denom = dot3(axis_z, ray);
          double val = static_cast<double>(kBackgroundGray);
          if (std::abs(denom) > kRayPlaneEps) {
            const double s = n_dot_t / denom;
            if (s > 0.0) {
              const std::array<double, 3> d_cam = {
                  s * ray[0] - t_center[0],
                  s * ray[1] - t_center[1],
                  s * ray[2] - t_center[2]};
              const double bx = dot3(axis_x, d_cam) + board_center_x_m;
              const double by = dot3(axis_y, d_cam) + board_center_y_m;
              if (bx >= min_paper_x_m && bx <= max_paper_x_m &&
                  by >= min_paper_y_m && by <= max_paper_y_m) {
                if (bx >= min_sq_x_m && bx < max_sq_x_m &&
                    by >= min_sq_y_m && by < max_sq_y_m) {
                  const int ix = static_cast<int>(std::floor(bx / square_size_m));
                  const int iy = static_cast<int>(std::floor(by / square_size_m));
                  const bool is_black = (((ix + iy) & 1) == 0);
                  val = static_cast<double>(
                      is_black ? kDarkSquareGray : kLightSquareGray);
                } else {
                  val = static_cast<double>(kLightSquareGray);
                }
              }
            }
          }
          accum += val;
        }
      }
      row_ptr[px] = static_cast<uint8_t>(std::lround(accum * 0.25));
    }
  }
  return img;
}

std::vector<uint8_t> Gray8ToYuyv(const std::vector<uint8_t>& gray) {
  constexpr uint8_t kNeutralChroma = 128u;
  std::vector<uint8_t> yuyv(gray.size() * 2u, kNeutralChroma);
  for (size_t i = 0; i < gray.size(); ++i) {
    yuyv[i * 2u] = gray[i];
  }
  return yuyv;
}

struct CheckerboardFeedState {
  std::mutex mu;
  std::mutex emit_mu;
  std::condition_variable cv;
  std::shared_ptr<const std::vector<uint8_t>> pixels;
  PixelFormat format{PixelFormat::kGray8};
  uint32_t width{0};
  uint32_t height{0};
  uint32_t stride{0};
  bool emit_enabled{false};
  uint64_t generation{0};
  uint64_t first_seq_for_gen{0};
  uint64_t last_emitted_seq{0};

  void SetFrame(std::vector<uint8_t> data, PixelFormat fmt, uint32_t w,
                uint32_t h, uint32_t stride_bytes = 0) {
    {
      std::lock_guard lk(mu);
      pixels = std::make_shared<std::vector<uint8_t>>(std::move(data));
      format = fmt;
      width = w;
      height = h;
      stride = stride_bytes > 0
                   ? stride_bytes
                   : w * static_cast<uint32_t>(BytesPerPixel(fmt));
      ++generation;
      first_seq_for_gen = 0;
      emit_enabled = true;
    }
    cv.notify_all();
  }

  uint64_t PauseEmissionAndGetLastSeq() {
    std::lock_guard elk(emit_mu);
    std::lock_guard lk(mu);
    emit_enabled = false;
    cv.notify_all();
    return last_emitted_seq;
  }

  uint64_t WaitForFirstEmittedSeq(int timeout_ms = 2000) {
    std::unique_lock lk(mu);
    cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                [&]() { return first_seq_for_gen > 0; });
    return first_seq_for_gen;
  }
};

class CheckerboardEmittingLiveSource final : public CameraSource {
 public:
  CheckerboardEmittingLiveSource(CameraSourceConfig cfg,
                                 std::shared_ptr<CheckerboardFeedState> state)
      : cfg_(std::move(cfg)), state_(std::move(state)) {
    mode_.width = cfg_.width > 0 ? cfg_.width : 640;
    mode_.height = cfg_.height > 0 ? cfg_.height : 480;
    mode_.fps = cfg_.fps > 0.0 ? cfg_.fps : 30.0;
    mode_.format = PixelFormat::kGray8;
  }
  ~CheckerboardEmittingLiveSource() override { Stop(); }

  uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string device_id() const override { return cfg_.device_path; }
  std::string name() const override { return cfg_.name; }
  std::string stable_key() const override { return cfg_.stable_key; }
  std::vector<CameraMode> SupportedModes() const override { return {mode_}; }
  CameraMode CurrentMode() const override { return mode_; }
  bool SetMode(const CameraMode& m) override {
    mode_ = m;
    return true;
  }
  CameraControls GetControls() const override { return cfg_.controls; }
  bool SetControls(const CameraControls& c) override {
    cfg_.controls = c;
    return true;
  }
  void SetFrameCallback(FrameCallback cb) override {
    std::lock_guard lk(cb_mu_);
    cb_ = std::move(cb);
  }
  void SetConnectionCallback(ConnectionCallback) override {}

  bool Start() override {
    if (running_.exchange(true, std::memory_order_acq_rel)) return true;
    worker_ = std::thread([this]() {
      constexpr int kEmitStepMs = 15;
      uint64_t seq = 0;
      while (running_.load(std::memory_order_acquire)) {
        {
          std::lock_guard elk(state_->emit_mu);
          std::shared_ptr<const std::vector<uint8_t>> pix;
          PixelFormat fmt = PixelFormat::kGray8;
          uint32_t w = 0;
          uint32_t h = 0;
          uint32_t stride = 0;
          uint64_t gen = 0;
          {
            std::lock_guard lk(state_->mu);
            if (state_->emit_enabled && state_->pixels &&
                !state_->pixels->empty()) {
              pix = state_->pixels;
              fmt = state_->format;
              w = state_->width;
              h = state_->height;
              stride = state_->stride;
              gen = state_->generation;
            }
          }
          if (pix) {
            FrameCallback cb;
            {
              std::lock_guard lk(cb_mu_);
              cb = cb_;
            }
            if (cb) {
              const uint64_t cur_seq = ++seq;
              FrameMetadata meta;
              meta.camera_id = cfg_.camera_id;
              meta.sequence_number = cur_seq;
              meta.capture_time_ns = steady_now_ns();
              meta.raw_timestamp_ns = meta.capture_time_ns;
              meta.timestamp_kind = TimestampKind::kExposure;
              meta.width = w;
              meta.height = h;
              meta.stride = stride;
              meta.format = fmt;
              cb(Frame::Borrowed(meta, pix->data(), pix->size()));
              {
                std::lock_guard lk(state_->mu);
                state_->last_emitted_seq = cur_seq;
                if (state_->generation == gen &&
                    state_->first_seq_for_gen == 0) {
                  state_->first_seq_for_gen = cur_seq;
                }
              }
              state_->cv.notify_all();
            }
          }
        }
        std::unique_lock lk(state_->mu);
        state_->cv.wait_for(lk, std::chrono::milliseconds(kEmitStepMs), [&]() {
          return !running_.load(std::memory_order_acquire);
        });
      }
    });
    return true;
  }

  void Stop() override {
    if (!running_.exchange(false, std::memory_order_acq_rel)) return;
    if (state_) state_->cv.notify_all();
    if (worker_.joinable()) worker_.join();
  }

  bool IsRunning() const override {
    return running_.load(std::memory_order_acquire);
  }
  bool IsConnected() const override {
    return running_.load(std::memory_order_acquire);
  }

 private:
  CameraSourceConfig cfg_;
  std::shared_ptr<CheckerboardFeedState> state_;
  CameraMode mode_;
  std::mutex cb_mu_;
  FrameCallback cb_;
  std::atomic<bool> running_{false};
  std::thread worker_;
};

TEST(VisionServerTest, CheckerboardCalibrateStartValidationAndDefaults) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_cb_start_validation_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 480;
  cfg.fps = 30.0;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  const auto init_st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  ASSERT_EQ(init_st["cameras"].size(), 1u);
  const std::string key = init_st["cameras"][0]["stable_key"].get<std::string>();
  const std::string start_url = "/api/cameras/" + key + "/calibrate/start";

  // 1. Checkerboard defaults (9x6 inner corners, 24 mm square size).
  {
    const auto resp = DoHttp(port, "POST", start_url, R"({"board_type":"checkerboard"})");
    ASSERT_EQ(resp.status, 200) << resp.body;
    const auto st = nlohmann::json::parse(resp.body);
    const auto* cam = FindCameraJson(st, key);
    ASSERT_NE(cam, nullptr);
    const auto& cs = (*cam)["calibration_session"];
    EXPECT_TRUE(cs["active"].get<bool>());
    EXPECT_EQ(cs["board_spec"]["board_type"].get<std::string>(), "checkerboard");
    EXPECT_EQ(cs["board_spec"]["cols"].get<int>(), vision::kDefaultCheckerboardCols);
    EXPECT_EQ(cs["board_spec"]["rows"].get<int>(), vision::kDefaultCheckerboardRows);
    EXPECT_DOUBLE_EQ(cs["board_spec"]["square_size_m"].get<double>(),
                     vision::kDefaultCheckerboardSquareSizeM);
    ASSERT_TRUE(cs.contains("live_preview_corners"));
    EXPECT_TRUE(cs["live_preview_corners"].is_array());
    EXPECT_TRUE(cs["live_preview_corners"].empty());
  }

  // 2. Custom cols / rows / square_size_m + precedence over tag_size_m.
  {
    const auto resp = DoHttp(
        port, "POST", start_url,
        R"({"board_type":"checkerboard","cols":7,"rows":5,"square_size_m":0.03,"tag_size_m":0.09,"distortion_model":"kannala_brandt"})");
    ASSERT_EQ(resp.status, 200) << resp.body;
    const auto st = nlohmann::json::parse(resp.body);
    const auto* cam = FindCameraJson(st, key);
    ASSERT_NE(cam, nullptr);
    const auto& cs = (*cam)["calibration_session"];
    EXPECT_EQ(cs["board_spec"]["cols"].get<int>(), 7);
    EXPECT_EQ(cs["board_spec"]["rows"].get<int>(), 5);
    EXPECT_DOUBLE_EQ(cs["board_spec"]["square_size_m"].get<double>(), 0.03);
    EXPECT_EQ(cs["distortion_model"].get<std::string>(), "kannala_brandt");
  }

  // 3. tag_size_m fallback when square_size_m is omitted.
  {
    const auto resp = DoHttp(
        port, "POST", start_url,
        R"({"board_type":"checkerboard","cols":8,"rows":5,"tag_size_m":0.025})");
    ASSERT_EQ(resp.status, 200) << resp.body;
    const auto st = nlohmann::json::parse(resp.body);
    const auto* cam = FindCameraJson(st, key);
    ASSERT_NE(cam, nullptr);
    const auto& bs = (*cam)["calibration_session"]["board_spec"];
    EXPECT_EQ(bs["cols"].get<int>(), 8);
    EXPECT_EQ(bs["rows"].get<int>(), 5);
    EXPECT_DOUBLE_EQ(bs["square_size_m"].get<double>(), 0.025);
  }

  // 4. Fail closed with HTTP 400 on unknown board_type, out-of-range, non-integer,
  //    or non-finite / wrong-type inputs.
  const std::vector<std::string> invalid_payloads = {
      R"([1,2,3])",
      R"({"board_type":"unknown_board"})",
      R"({"board_type":""})",
      R"({"board_type":42})",
      R"({"board_type":"checkerboard","cols":2,"rows":6})",
      R"({"board_type":"checkerboard","cols":21,"rows":6})",
      R"({"board_type":"checkerboard","cols":18446744073709551615,"rows":6})",
      R"({"board_type":"checkerboard","cols":9,"rows":2})",
      R"({"board_type":"checkerboard","cols":9,"rows":21})",
      R"({"board_type":"checkerboard","cols":7.5,"rows":5})",
      R"({"board_type":"checkerboard","cols":"9","rows":6})",
      R"({"board_type":"checkerboard","cols":9,"rows":true})",
      R"({"board_type":"checkerboard","square_size_m":0.004})",
      R"({"board_type":"checkerboard","square_size_m":1.01})",
      R"({"board_type":"checkerboard","square_size_m":0.0})",
      R"({"board_type":"checkerboard","square_size_m":-0.024})",
      R"({"board_type":"checkerboard","square_size_m":"0.024"})",
      R"({"board_type":"checkerboard","square_size_m":null})",
      R"({"board_type":"checkerboard","square_size_m":1e309})",
      R"({"board_type":"checkerboard","tag_size_m":0.001})",
      R"({"board_type":"checkerboard","tag_size_m":2.5})",
      R"({"board_type":"checkerboard","distortion_model":"bogus_model"})",
  };
  for (const auto& payload : invalid_payloads) {
    const auto resp = DoHttp(port, "POST", start_url, payload);
    EXPECT_EQ(resp.status, 400) << "Expected HTTP 400 for payload: " << payload
                                << " got: " << resp.status << " " << resp.body;
  }

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     LiveCheckerboardCalibrationPreviewCaptureAndSolveEndToEnd) {
  constexpr uint32_t kWidthPx = 640u;
  constexpr uint32_t kHeightPx = 480u;
  constexpr int kBoardCols = 7;
  constexpr int kBoardRows = 5;
  constexpr double kSquareSizeM = 0.025;
  constexpr size_t kExpectedCorners =
      static_cast<size_t>(kBoardCols) * static_cast<size_t>(kBoardRows);
  constexpr double kTrueFxPx = 520.0;
  constexpr double kTrueFyPx = 520.0;
  constexpr double kTrueCxPx = 320.0;
  constexpr double kTrueCyPx = 240.0;
  constexpr double kTrueK1 = -0.14;
  constexpr double kTrueK2 = 0.04;

  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_cb_e2e_calibration_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  const auto gt_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      kTrueFxPx, kTrueFyPx, kTrueCxPx, kTrueCyPx, static_cast<int>(kWidthPx),
      static_cast<int>(kHeightPx), kTrueK1, kTrueK2, 0.0, 0.0);
  const auto ray_grid = PrecomputedUnprojectGrid::Build(gt_cam);

  // 12 diverse poses spanning all 9 grid cells, near/mid/far scale buckets,
  // and multiple tilted orientations so guided calibration reaches ready_to_solve.
  const std::vector<SyntheticCheckerboardPose> poses = {
      // Near poses (span >= 0.42)
      {0.48, 0.48, 0.25,  0.34,  0.26,  0.04},
      {0.52, 0.50, 0.26, -0.32,  0.30, -0.06},
      // Mid poses across corners & edges (0.22 <= span < 0.42)
      {0.28, 0.27, 0.36,  0.36, -0.28,  0.05},
      {0.50, 0.27, 0.35, -0.35,  0.22, -0.04},
      {0.72, 0.27, 0.36,  0.28,  0.35,  0.08},
      {0.28, 0.50, 0.36, -0.26, -0.36, -0.07},
      {0.72, 0.50, 0.35,  0.38, -0.24,  0.06},
      {0.28, 0.73, 0.36, -0.34,  0.32, -0.05},
      {0.50, 0.73, 0.35,  0.30,  0.34,  0.03},
      {0.72, 0.73, 0.36, -0.36, -0.28, -0.08},
      // Far poses (span < 0.22)
      {0.34, 0.36, 0.62,  0.22, -0.30,  0.04},
      {0.66, 0.64, 0.62, -0.24,  0.28, -0.05},
  };

  auto feed_state = std::make_shared<CheckerboardFeedState>();

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.width = kWidthPx;
  cfg.height = kHeightPx;
  cfg.fps = 30.0;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;
  cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    CaptureDevice d;
    d.id = "live-cb-dev";
    d.stable_key = "usb-cb-cam";
    d.name = "cb-front";
    d.usb_port = "USB-C Port 2";
    return {d};
  };
  cfg.camera_source_factory = [feed_state](const CameraSourceConfig& scfg) {
    return std::make_unique<CheckerboardEmittingLiveSource>(scfg, feed_state);
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  const std::string key = "usb-cb-cam";

  // Start checkerboard calibration session before any frame has arrived.
  {
    const std::string start_body = nlohmann::json{
        {"board_type", "checkerboard"},
        {"cols", kBoardCols},
        {"rows", kBoardRows},
        {"square_size_m", kSquareSizeM},
        {"distortion_model", "brown_conrady"},
        {"min_samples", static_cast<uint32_t>(poses.size())},
    }.dump();
    const auto r = DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/start",
                          start_body);
    ASSERT_EQ(r.status, 200) << r.body;
  }

  // Capture with no frame processed yet must fail closed with HTTP 400.
  {
    const auto r =
        DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/capture", "{}");
    EXPECT_EQ(r.status, 400) << r.body;
  }

  auto wait_for_seq = [&](uint64_t min_seq) -> nlohmann::json {
    nlohmann::json st;
    for (int attempt = 0; attempt < 200; ++attempt) {
      const auto r = DoHttp(port, "GET", "/api/state");
      if (r.status == 200) {
        st = nlohmann::json::parse(r.body);
        const auto* cam = FindCameraJson(st, key);
        if (cam != nullptr && !(*cam)["latest_result"].is_null() &&
            (*cam)["latest_result"].value("sequence", uint64_t{0}) >=
                min_seq) {
          return st;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    return st;
  };

  // Blank gray frame: live preview must report not detected and capture fails closed.
  {
    feed_state->SetFrame(
        std::vector<uint8_t>(static_cast<size_t>(kWidthPx) * kHeightPx, 128u),
        PixelFormat::kGray8, kWidthPx, kHeightPx);
    const uint64_t blank_seq = feed_state->WaitForFirstEmittedSeq();
    ASSERT_GT(blank_seq, 0u);
    const auto st = wait_for_seq(blank_seq);
    const auto* cam = FindCameraJson(st, key);
    ASSERT_NE(cam, nullptr);
    EXPECT_FALSE((*cam)["calibration_session"]["live_board_detected"].get<bool>());
    EXPECT_TRUE((*cam)["calibration_session"]["live_preview_corners"].empty());
    const auto cap_r =
        DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/capture", "{}");
    EXPECT_EQ(cap_r.status, 400) << cap_r.body;
  }

  // Stream all 12 diverse distorted checkerboard frames (including a YUYV frame
  // on pose index 1 to exercise non-Gray8 conversion via Frame::AsGray8) while
  // concurrently polling GET /api/state to verify lock-free preview/capture
  // safety under TSan.
  std::atomic<bool> stop_state_poller{false};
  std::atomic<int> concurrent_state_ok{0};
  std::thread state_poller([&]() {
    while (!stop_state_poller.load(std::memory_order_acquire)) {
      const auto r = DoHttp(port, "GET", "/api/state");
      if (r.status == 200) {
        concurrent_state_ok.fetch_add(1, std::memory_order_relaxed);
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
  });

  nlohmann::json last_capture_snap;
  for (size_t i = 0; i < poses.size(); ++i) {
    const auto gray = RenderDistortedCheckerboardGray8(
        gt_cam, ray_grid, kBoardCols, kBoardRows, kSquareSizeM, poses[i]);
    if (i == 1u) {
      feed_state->SetFrame(Gray8ToYuyv(gray), PixelFormat::kYuyv, kWidthPx,
                           kHeightPx, kWidthPx * 2u);
    } else {
      feed_state->SetFrame(gray, PixelFormat::kGray8, kWidthPx, kHeightPx);
    }
    const uint64_t pose_seq = feed_state->WaitForFirstEmittedSeq();
    ASSERT_GT(pose_seq, 0u) << "pose " << i;
    (void)wait_for_seq(pose_seq);

    // On poses 0 (Gray8) and 1 (YUYV), wait for the throttled live preview
    // (<= 100 ms interval) to report live_board_detected and all cols*rows corners.
    if (i <= 1u) {
      bool preview_ok = false;
      nlohmann::json preview_cs;
      for (int attempt = 0; attempt < 80; ++attempt) {
        const auto st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
        const auto* cam = FindCameraJson(st, key);
        if (cam != nullptr) {
          preview_cs = (*cam)["calibration_session"];
          if (preview_cs["live_board_detected"].get<bool>() &&
              preview_cs["live_preview_corners"].size() == kExpectedCorners) {
            preview_ok = true;
            break;
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      ASSERT_TRUE(preview_ok)
          << "Live checkerboard preview did not detect pose " << i << ": "
          << preview_cs.dump();
      EXPECT_EQ(preview_cs["live_matched_corners"].get<uint32_t>(),
                static_cast<uint32_t>(kExpectedCorners));
      for (const auto& corner : preview_cs["live_preview_corners"]) {
        ASSERT_TRUE(corner.is_array());
        ASSERT_EQ(corner.size(), 2u);
        EXPECT_GE(corner[0].get<double>(), 0.0);
        EXPECT_LT(corner[0].get<double>(), static_cast<double>(kWidthPx));
        EXPECT_GE(corner[1].get<double>(), 0.0);
        EXPECT_LT(corner[1].get<double>(), static_cast<double>(kHeightPx));
      }
    }

    // Pause frame emission on pose 0 and wait for the last emitted sequence to
    // finish processing so we deterministically verify HTTP 409 deduplication
    // when capturing the exact same frame twice.
    if (i == 0u) {
      const uint64_t settled_seq = feed_state->PauseEmissionAndGetLastSeq();
      ASSERT_GT(settled_seq, 0u);
      (void)wait_for_seq(settled_seq);
    }
    const auto cap_r =
        DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/capture", "{}");
    ASSERT_EQ(cap_r.status, 200)
        << "Capture failed on pose " << i << ": " << cap_r.body;
    last_capture_snap = nlohmann::json::parse(cap_r.body);
    const auto* cam = FindCameraJson(last_capture_snap, key);
    ASSERT_NE(cam, nullptr);
    EXPECT_EQ((*cam)["calibration_session"]["samples_captured"].get<uint32_t>(),
              static_cast<uint32_t>(i + 1u));
    if (i == 0u) {
      const auto dup_r = DoHttp(
          port, "POST", "/api/cameras/" + key + "/calibrate/capture", "{}");
      EXPECT_EQ(dup_r.status, 409) << dup_r.body;
    }
  }
  stop_state_poller.store(true, std::memory_order_release);
  state_poller.join();
  EXPECT_GT(concurrent_state_ok.load(std::memory_order_relaxed), 0);

  // Verify Match Lock fails closed on /calibrate/solve.
  ASSERT_EQ(DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
                .status,
            200);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/solve", "{}")
          .status,
      423);
  ASSERT_EQ(DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})")
                .status,
            200);

  {
    const auto* cam = FindCameraJson(last_capture_snap, key);
    ASSERT_NE(cam, nullptr);
    EXPECT_TRUE((*cam)["calibration_session"]["ready_to_solve"].get<bool>())
        << (*cam)["calibration_session"].dump();
  }

  // Solve end-to-end and verify calibrated intrinsics persisted and applied!
  const auto solve_r =
      DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/solve", "{}");
  ASSERT_EQ(solve_r.status, 200) << solve_r.body;
  const auto solve_st = nlohmann::json::parse(solve_r.body);
  const auto* solved_cam = FindCameraJson(solve_st, key);
  ASSERT_NE(solved_cam, nullptr);
  EXPECT_TRUE((*solved_cam)["calibrated_for_resolution"].get<bool>());
  EXPECT_TRUE(
      (*solved_cam)["calibration_session"].value("applied_to_config", false));
  ASSERT_TRUE((*solved_cam)["calibrations"].contains("640x480"));
  const auto& cal = (*solved_cam)["calibrations"]["640x480"];
  EXPECT_LT(cal["reproj_error_px"].get<double>(), 0.35);
  EXPECT_EQ(cal["quality_label"].get<std::string>(), "Good");
  EXPECT_NEAR(cal["fx"].get<double>(), kTrueFxPx, kTrueFxPx * 0.04);
  EXPECT_NEAR(cal["fy"].get<double>(), kTrueFyPx, kTrueFyPx * 0.04);
  EXPECT_NEAR(cal["cx"].get<double>(), kTrueCxPx, 12.0);
  EXPECT_NEAR(cal["cy"].get<double>(), kTrueCyPx, 12.0);

  // Persist to disk and verify the checkerboard calibration round-trips.
  ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
  nlohmann::json disk_json;
  { std::ifstream(cfg.config_path) >> disk_json; }
  ASSERT_TRUE(disk_json.at("cameras").at(key).at("calibrations").contains("640x480"));

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

// Renders a distorted, anti-aliased Gray8 ChArUco board matching OpenCV 4.11
// and vision::DetectCharucoBoard() for any CameraModel and board pose.
std::vector<uint8_t> RenderDistortedCharucoGray8(
    const gpu_apriltags::CameraModel& cam,
    const PrecomputedUnprojectGrid& ray_grid,
    const vision::CharucoBoardConfig& cfg,
    const SyntheticCheckerboardPose& pose) {
  constexpr uint8_t kBackgroundGray = 118u;
  constexpr uint8_t kDarkGray = 22u;
  constexpr uint8_t kLightGray = 236u;
  constexpr double kQuietBorderSquares = 0.6;
  constexpr double kRayPlaneEps = 1e-9;
  constexpr std::array<double, 2> kSubOffsets = {-0.25, 0.25};

  const int W = cam.width;
  const int H = cam.height;
  std::vector<uint8_t> img(static_cast<size_t>(W) * static_cast<size_t>(H),
                           kBackgroundGray);

  const auto dict_spec = vision::GetArucoDictionarySpec(cfg.dictionary);
  const auto layouts = vision::BuildCharucoMarkerLayout(cfg);
  std::vector<int32_t> sq_to_marker(
      static_cast<size_t>(cfg.squares_x) * static_cast<size_t>(cfg.squares_y),
      -1);
  std::vector<std::vector<uint8_t>> marker_bits(layouts.size());
  for (const auto& ml : layouts) {
    sq_to_marker[static_cast<size_t>(ml.square_row) * cfg.squares_x +
                 ml.square_col] = ml.marker_id;
    const auto bits = vision::GetArucoMarkerBits(cfg.dictionary, ml.marker_id);
    if (bits.has_value() && ml.marker_id >= 0 &&
        static_cast<size_t>(ml.marker_id) < marker_bits.size()) {
      marker_bits[static_cast<size_t>(ml.marker_id)] = *bits;
    }
  }

  const double cx_m =
      (pose.u_frac * static_cast<double>(W) - cam.cx) * pose.depth_m / cam.fx;
  const double cy_m =
      (pose.v_frac * static_cast<double>(H) - cam.cy) * pose.depth_m / cam.fy;
  const std::array<double, 3> t_center = {cx_m, cy_m, pose.depth_m};

  const double crx = std::cos(pose.rx_rad), srx = std::sin(pose.rx_rad);
  const double cry = std::cos(pose.ry_rad), sry = std::sin(pose.ry_rad);
  const double crz = std::cos(pose.rz_rad), srz = std::sin(pose.rz_rad);
  const std::array<double, 3> axis_x = {crz * cry, srz * cry, -sry};
  const std::array<double, 3> axis_y = {
      crz * sry * srx - srz * crx, srz * sry * srx + crz * crx, cry * srx};
  const std::array<double, 3> axis_z = {
      crz * sry * crx + srz * srx, srz * sry * crx - crz * srx, cry * crx};

  auto dot3 = [](const std::array<double, 3>& a,
                 const std::array<double, 3>& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  };

  const double sq = cfg.square_size_m;
  const double board_w_m = static_cast<double>(cfg.squares_x) * sq;
  const double board_h_m = static_cast<double>(cfg.squares_y) * sq;
  const double board_cx_m = 0.5 * board_w_m;
  const double board_cy_m = 0.5 * board_h_m;
  const double quiet_m = kQuietBorderSquares * sq;
  const double marker_pad_m = 0.5 * (sq - cfg.marker_size_m);
  const double cell_m =
      cfg.marker_size_m / static_cast<double>(dict_spec.total_cells);
  const double n_dot_t = dot3(axis_z, t_center);

  for (int py = 0; py < H; ++py) {
    uint8_t* row_ptr = img.data() + static_cast<size_t>(py) * W;
    for (int px = 0; px < W; ++px) {
      double accum = 0.0;
      for (double dy : kSubOffsets) {
        for (double dx : kSubOffsets) {
          const auto ray = ray_grid.SampleRay(
              static_cast<double>(px) + dx, static_cast<double>(py) + dy);
          const double denom = dot3(axis_z, ray);
          double val = static_cast<double>(kBackgroundGray);
          if (std::abs(denom) > kRayPlaneEps) {
            const double s = n_dot_t / denom;
            if (s > 0.0) {
              const std::array<double, 3> d_cam = {
                  s * ray[0] - t_center[0],
                  s * ray[1] - t_center[1],
                  s * ray[2] - t_center[2]};
              const double bx = dot3(axis_x, d_cam) + board_cx_m;
              const double by = dot3(axis_y, d_cam) + board_cy_m;
              if (bx >= -quiet_m && bx <= board_w_m + quiet_m &&
                  by >= -quiet_m && by <= board_h_m + quiet_m) {
                if (bx >= 0.0 && bx < board_w_m &&
                    by >= 0.0 && by < board_h_m) {
                  const int sc = std::clamp(
                      static_cast<int>(std::floor(bx / sq)), 0,
                      cfg.squares_x - 1);
                  const int sr = std::clamp(
                      static_cast<int>(std::floor(by / sq)), 0,
                      cfg.squares_y - 1);
                  const int32_t mid =
                      sq_to_marker[static_cast<size_t>(sr) * cfg.squares_x + sc];
                  if (mid < 0) {
                    val = static_cast<double>(kDarkGray);
                  } else {
                    val = static_cast<double>(kLightGray);
                    const double lx = bx - static_cast<double>(sc) * sq;
                    const double ly = by - static_cast<double>(sr) * sq;
                    if (lx >= marker_pad_m && lx < sq - marker_pad_m &&
                        ly >= marker_pad_m && ly < sq - marker_pad_m) {
                      const int ci = std::clamp(
                          static_cast<int>(
                              std::floor((lx - marker_pad_m) / cell_m)),
                          0, dict_spec.total_cells - 1);
                      const int ri = std::clamp(
                          static_cast<int>(
                              std::floor((ly - marker_pad_m) / cell_m)),
                          0, dict_spec.total_cells - 1);
                      if (ci == 0 || ci == dict_spec.total_cells - 1 ||
                          ri == 0 || ri == dict_spec.total_cells - 1) {
                        val = static_cast<double>(kDarkGray);
                      } else {
                        const auto& bits =
                            marker_bits[static_cast<size_t>(mid)];
                        const uint8_t b =
                            bits[static_cast<size_t>(ri - 1) *
                                     static_cast<size_t>(dict_spec.marker_bits) +
                                 static_cast<size_t>(ci - 1)];
                        val = static_cast<double>(b ? kLightGray : kDarkGray);
                      }
                    }
                  }
                } else {
                  val = static_cast<double>(kLightGray);
                }
              }
            }
          }
          accum += val;
        }
      }
      row_ptr[px] = static_cast<uint8_t>(std::lround(accum * 0.25));
    }
  }
  return img;
}

// Renders a distorted, anti-aliased Gray8 OpenCV CALIB_CB_ASYMMETRIC_GRID board.
std::vector<uint8_t> RenderDistortedAsymmetricCirclesGray8(
    const gpu_apriltags::CameraModel& cam,
    const PrecomputedUnprojectGrid& ray_grid,
    int cols,
    int rows,
    double spacing_m,
    double diameter_m,
    const SyntheticCheckerboardPose& pose) {
  constexpr uint8_t kBackgroundGray = 118u;
  constexpr uint8_t kDarkCircleGray = 20u;
  constexpr uint8_t kPaperWhiteGray = 238u;
  constexpr double kQuietBorderSpacings = 2.0;
  constexpr double kRayPlaneEps = 1e-9;
  constexpr std::array<double, 2> kSubOffsets = {-0.25, 0.25};

  const int W = cam.width;
  const int H = cam.height;
  std::vector<uint8_t> img(static_cast<size_t>(W) * static_cast<size_t>(H),
                           kBackgroundGray);

  const double cx_m =
      (pose.u_frac * static_cast<double>(W) - cam.cx) * pose.depth_m / cam.fx;
  const double cy_m =
      (pose.v_frac * static_cast<double>(H) - cam.cy) * pose.depth_m / cam.fy;
  const std::array<double, 3> t_center = {cx_m, cy_m, pose.depth_m};

  const double crx = std::cos(pose.rx_rad), srx = std::sin(pose.rx_rad);
  const double cry = std::cos(pose.ry_rad), sry = std::sin(pose.ry_rad);
  const double crz = std::cos(pose.rz_rad), srz = std::sin(pose.rz_rad);
  const std::array<double, 3> axis_x = {crz * cry, srz * cry, -sry};
  const std::array<double, 3> axis_y = {
      crz * sry * srx - srz * crx, srz * sry * srx + crz * crx, cry * srx};
  const std::array<double, 3> axis_z = {
      crz * sry * crx + srz * srx, srz * sry * crx - crz * srx, cry * crx};

  auto dot3 = [](const std::array<double, 3>& a,
                 const std::array<double, 3>& b) noexcept {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
  };

  const double max_x_m =
      static_cast<double>(2 * (cols - 1) + (rows > 1 ? 1 : 0)) * spacing_m;
  const double max_y_m = static_cast<double>(rows - 1) * spacing_m;
  const double board_cx_m = 0.5 * max_x_m;
  const double board_cy_m = 0.5 * max_y_m;
  const double quiet_m = kQuietBorderSpacings * spacing_m;
  const double radius_m = 0.5 * diameter_m;
  const double radius_sq_m2 = radius_m * radius_m;
  const double n_dot_t = dot3(axis_z, t_center);

  for (int py = 0; py < H; ++py) {
    uint8_t* row_ptr = img.data() + static_cast<size_t>(py) * W;
    for (int px = 0; px < W; ++px) {
      double accum = 0.0;
      for (double dy : kSubOffsets) {
        for (double dx : kSubOffsets) {
          const auto ray = ray_grid.SampleRay(
              static_cast<double>(px) + dx, static_cast<double>(py) + dy);
          const double denom = dot3(axis_z, ray);
          double val = static_cast<double>(kBackgroundGray);
          if (std::abs(denom) > kRayPlaneEps) {
            const double s = n_dot_t / denom;
            if (s > 0.0) {
              const std::array<double, 3> d_cam = {
                  s * ray[0] - t_center[0],
                  s * ray[1] - t_center[1],
                  s * ray[2] - t_center[2]};
              const double bx = dot3(axis_x, d_cam) + board_cx_m;
              const double by = dot3(axis_y, d_cam) + board_cy_m;
              if (bx >= -quiet_m && bx <= max_x_m + quiet_m &&
                  by >= -quiet_m && by <= max_y_m + quiet_m) {
                val = static_cast<double>(kPaperWhiteGray);
                const int r_est = static_cast<int>(std::llround(by / spacing_m));
                const int r0 = std::max(0, r_est - 1);
                const int r1 = std::min(rows - 1, r_est + 1);
                for (int r = r0; r <= r1; ++r) {
                  const double c_est =
                      (bx / spacing_m - static_cast<double>(r & 1)) * 0.5;
                  const int c = std::clamp(
                      static_cast<int>(std::llround(c_est)), 0, cols - 1);
                  const auto pt =
                      vision::AsymmetricCirclesGridObjectPointM(c, r, spacing_m);
                  const double ddx = bx - pt[0];
                  const double ddy = by - pt[1];
                  if (ddx * ddx + ddy * ddy <= radius_sq_m2) {
                    val = static_cast<double>(kDarkCircleGray);
                    break;
                  }
                }
              }
            }
          }
          accum += val;
        }
      }
      row_ptr[px] = static_cast<uint8_t>(std::lround(accum * 0.25));
    }
  }
  return img;
}

TEST(VisionServerTest, CharucoAndCirclesCalibrateStartValidationAndDefaults) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_charuco_circles_start_val_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 480;
  cfg.fps = 30.0;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  const auto init_st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  ASSERT_EQ(init_st["cameras"].size(), 1u);
  const std::string key = init_st["cameras"][0]["stable_key"].get<std::string>();
  const std::string start_url = "/api/cameras/" + key + "/calibrate/start";

  // 1. ChArUco defaults (9x6, 25 mm square, 18.75 mm marker, 5x5_100, standard).
  {
    const auto resp = DoHttp(port, "POST", start_url, R"({"board_type":"charuco"})");
    ASSERT_EQ(resp.status, 200) << resp.body;
    const auto st = nlohmann::json::parse(resp.body);
    const auto* cam = FindCameraJson(st, key);
    ASSERT_NE(cam, nullptr);
    const auto& cs = (*cam)["calibration_session"];
    const auto& bs = cs["board_spec"];
    EXPECT_TRUE(cs["active"].get<bool>());
    EXPECT_EQ(bs["board_type"].get<std::string>(), "charuco");
    EXPECT_EQ(bs["cols"].get<int>(), vision::kDefaultCharucoSquaresX);
    EXPECT_EQ(bs["rows"].get<int>(), vision::kDefaultCharucoSquaresY);
    EXPECT_DOUBLE_EQ(bs["square_size_m"].get<double>(),
                     vision::kDefaultCharucoSquareSizeM);
    EXPECT_DOUBLE_EQ(bs["marker_size_m"].get<double>(),
                     vision::kDefaultCharucoMarkerSizeM);
    EXPECT_EQ(bs["aruco_dictionary"].get<std::string>(), "5x5_100");
    EXPECT_FALSE(bs["legacy_pattern"].get<bool>());
    ASSERT_TRUE(cs.contains("live_preview_corners"));
    ASSERT_TRUE(cs.contains("live_preview_corner_ids"));
    EXPECT_TRUE(cs["live_preview_corners"].empty());
    EXPECT_TRUE(cs["live_preview_corner_ids"].empty());
  }

  // 2. ChArUco custom params + default marker_size_m scaling when omitted.
  {
    const auto resp = DoHttp(
        port, "POST", start_url,
        R"({"board_type":"charuco","cols":7,"rows":5,"square_size_m":0.03,"aruco_dictionary":"4x4_50","legacy_pattern":true})");
    ASSERT_EQ(resp.status, 200) << resp.body;
    const auto st = nlohmann::json::parse(resp.body);
    const auto* cam = FindCameraJson(st, key);
    ASSERT_NE(cam, nullptr);
    const auto& bs = (*cam)["calibration_session"]["board_spec"];
    EXPECT_EQ(bs["cols"].get<int>(), 7);
    EXPECT_EQ(bs["rows"].get<int>(), 5);
    EXPECT_DOUBLE_EQ(bs["square_size_m"].get<double>(), 0.03);
    EXPECT_NEAR(bs["marker_size_m"].get<double>(), 0.0225, 1e-9);
    EXPECT_EQ(bs["aruco_dictionary"].get<std::string>(), "4x4_50");
    EXPECT_TRUE(bs["legacy_pattern"].get<bool>());
  }

  // 3. Asymmetric Circles defaults (4x11, 18 mm spacing, 11 mm diameter).
  {
    const auto resp = DoHttp(port, "POST", start_url,
                             R"({"board_type":"asymmetric_circles"})");
    ASSERT_EQ(resp.status, 200) << resp.body;
    const auto st = nlohmann::json::parse(resp.body);
    const auto* cam = FindCameraJson(st, key);
    ASSERT_NE(cam, nullptr);
    const auto& cs = (*cam)["calibration_session"];
    const auto& bs = cs["board_spec"];
    EXPECT_TRUE(cs["active"].get<bool>());
    EXPECT_EQ(bs["board_type"].get<std::string>(), "asymmetric_circles");
    EXPECT_EQ(bs["cols"].get<int>(), vision::kDefaultCirclesGridCols);
    EXPECT_EQ(bs["rows"].get<int>(), vision::kDefaultCirclesGridRows);
    EXPECT_DOUBLE_EQ(bs["spacing_m"].get<double>(),
                     vision::kDefaultCirclesGridSpacingM);
    EXPECT_DOUBLE_EQ(bs["circle_diameter_m"].get<double>(),
                     vision::kDefaultCirclesGridDiameterM);
    ASSERT_TRUE(cs.contains("live_preview_corner_ids"));
    EXPECT_TRUE(cs["live_preview_corner_ids"].empty());
  }

  // 4. Asymmetric Circles custom params + proportional default diameter.
  {
    const auto resp = DoHttp(
        port, "POST", start_url,
        R"({"board_type":"asymmetric_circles","cols":5,"rows":9,"spacing_m":0.024})");
    ASSERT_EQ(resp.status, 200) << resp.body;
    const auto st = nlohmann::json::parse(resp.body);
    const auto* cam = FindCameraJson(st, key);
    ASSERT_NE(cam, nullptr);
    const auto& bs = (*cam)["calibration_session"]["board_spec"];
    EXPECT_EQ(bs["cols"].get<int>(), 5);
    EXPECT_EQ(bs["rows"].get<int>(), 9);
    EXPECT_DOUBLE_EQ(bs["spacing_m"].get<double>(), 0.024);
    EXPECT_GE(bs["circle_diameter_m"].get<double>(), 0.024 * 0.25);
    EXPECT_LE(bs["circle_diameter_m"].get<double>(), 0.024 * 0.85);
  }

  // 5. Fail closed with HTTP 400 on invalid ChArUco and Asymmetric Circles inputs.
  const std::vector<std::string> invalid_payloads = {
      // ChArUco dimension / physical / dictionary / legacy / capacity violations
      R"({"board_type":"charuco","cols":2,"rows":6})",
      R"({"board_type":"charuco","cols":21,"rows":6})",
      R"({"board_type":"charuco","cols":18446744073709551615,"rows":6})",
      R"({"board_type":"charuco","cols":9,"rows":2})",
      R"({"board_type":"charuco","cols":9,"rows":21})",
      R"({"board_type":"charuco","square_size_m":0.004})",
      R"({"board_type":"charuco","square_size_m":1.01})",
      R"({"board_type":"charuco","square_size_m":0.025,"marker_size_m":0.0})",
      R"({"board_type":"charuco","square_size_m":0.025,"marker_size_m":-0.01})",
      R"({"board_type":"charuco","square_size_m":0.025,"marker_size_m":0.024})",
      R"({"board_type":"charuco","square_size_m":0.025,"marker_size_m":0.025})",
      R"({"board_type":"charuco","square_size_m":0.025,"marker_size_m":"0.018"})",
      R"({"board_type":"charuco","aruco_dictionary":"unknown_dict"})",
      R"({"board_type":"charuco","aruco_dictionary":5})",
      R"({"board_type":"charuco","legacy_pattern":"true"})",
      R"({"board_type":"charuco","legacy_pattern":1})",
      R"({"board_type":"charuco","legacy_pattern":null})",
      // 12x10 needs 60 markers > 4x4_50 capacity (50)
      R"({"board_type":"charuco","cols":12,"rows":10,"aruco_dictionary":"4x4_50"})",
      // 15x15 needs 112 markers > 5x5_100 capacity (100)
      R"({"board_type":"charuco","cols":15,"rows":15,"aruco_dictionary":"5x5_100"})",
      // Asymmetric Circles dimension / spacing / diameter ratio violations
      R"({"board_type":"asymmetric_circles","cols":2,"rows":11})",
      R"({"board_type":"asymmetric_circles","cols":16,"rows":11})",
      R"({"board_type":"asymmetric_circles","cols":18446744073709551615,"rows":11})",
      R"({"board_type":"asymmetric_circles","cols":4,"rows":2})",
      R"({"board_type":"asymmetric_circles","cols":4,"rows":21})",
      R"({"board_type":"asymmetric_circles","spacing_m":0.004})",
      R"({"board_type":"asymmetric_circles","spacing_m":1.01})",
      R"({"board_type":"asymmetric_circles","spacing_m":0.0})",
      R"({"board_type":"asymmetric_circles","spacing_m":-0.018})",
      // Default spacing_m=0.018 -> diameter bounds [0.0045, 0.0153]
      R"({"board_type":"asymmetric_circles","spacing_m":0.018,"circle_diameter_m":0.004})",
      R"({"board_type":"asymmetric_circles","spacing_m":0.018,"circle_diameter_m":0.016})",
      R"({"board_type":"asymmetric_circles","spacing_m":0.018,"circle_diameter_m":0.0})",
      R"({"board_type":"asymmetric_circles","spacing_m":0.018,"circle_diameter_m":"0.011"})",
  };
  for (const auto& payload : invalid_payloads) {
    const auto resp = DoHttp(port, "POST", start_url, payload);
    EXPECT_EQ(resp.status, 400) << "Expected HTTP 400 for payload: " << payload
                                << " got: " << resp.status << " " << resp.body;
  }

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     LiveCharucoCalibrationPreviewPartialOcclusionAndSolveEndToEnd) {
  constexpr uint32_t kWidthPx = 640u;
  constexpr uint32_t kHeightPx = 480u;
  constexpr int kSquaresX = 7;
  constexpr int kSquaresY = 5;
  constexpr double kSquareSizeM = 0.025;
  constexpr double kMarkerSizeM = 0.01875;
  constexpr size_t kFullInnerCorners =
      static_cast<size_t>(kSquaresX - 1) * static_cast<size_t>(kSquaresY - 1);
  constexpr double kTrueFxPx = 520.0;
  constexpr double kTrueFyPx = 520.0;
  constexpr double kTrueCxPx = 320.0;
  constexpr double kTrueCyPx = 240.0;
  constexpr double kTrueK1 = -0.14;
  constexpr double kTrueK2 = 0.04;

  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_charuco_e2e_calibration_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  const auto gt_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      kTrueFxPx, kTrueFyPx, kTrueCxPx, kTrueCyPx, static_cast<int>(kWidthPx),
      static_cast<int>(kHeightPx), kTrueK1, kTrueK2, 0.0, 0.0);
  const auto ray_grid = PrecomputedUnprojectGrid::Build(gt_cam);

  vision::CharucoBoardConfig board_cfg;
  board_cfg.squares_x = kSquaresX;
  board_cfg.squares_y = kSquaresY;
  board_cfg.square_size_m = kSquareSizeM;
  board_cfg.marker_size_m = kMarkerSizeM;
  board_cfg.dictionary = vision::ArucoDictionaryId::k5x5_100;
  board_cfg.legacy_pattern = false;

  // 12 diverse poses including 2 partial-occlusion edge-of-frame crops (poses 1
  // & 2) alongside full near/mid/far tilted views spanning all 9 coverage cells.
  const std::vector<SyntheticCheckerboardPose> poses = {
      // Pose 0: Full near view
      {0.50, 0.50, 0.22,  0.32,  0.26,  0.04},
      // Pose 1: Partial-occlusion left edge crop (board extends past u < 0)
      {0.15, 0.50, 0.23, -0.28,  0.28, -0.05},
      // Pose 2: Partial-occlusion right edge crop (board extends past u > W)
      {0.85, 0.50, 0.23,  0.26, -0.30,  0.06},
      // Mid views across corners & top/bottom edges
      {0.28, 0.27, 0.34,  0.34, -0.26,  0.05},
      {0.50, 0.27, 0.33, -0.34,  0.22, -0.04},
      {0.72, 0.27, 0.34,  0.28,  0.34,  0.07},
      {0.28, 0.73, 0.34, -0.32,  0.30, -0.06},
      {0.50, 0.73, 0.33,  0.30,  0.32,  0.03},
      {0.72, 0.73, 0.34, -0.34, -0.26, -0.07},
      {0.50, 0.50, 0.32,  0.36, -0.32,  0.10},
      // Far views
      {0.34, 0.36, 0.50,  0.22, -0.28,  0.04},
      {0.66, 0.64, 0.50, -0.24,  0.26, -0.05},
  };

  auto feed_state = std::make_shared<CheckerboardFeedState>();

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.width = kWidthPx;
  cfg.height = kHeightPx;
  cfg.fps = 30.0;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;
  cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    CaptureDevice d;
    d.id = "live-charuco-dev";
    d.stable_key = "usb-charuco-cam";
    d.name = "charuco-front";
    d.usb_port = "USB-C Port 3";
    return {d};
  };
  cfg.camera_source_factory = [feed_state](const CameraSourceConfig& scfg) {
    return std::make_unique<CheckerboardEmittingLiveSource>(scfg, feed_state);
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  const std::string key = "usb-charuco-cam";

  {
    const std::string start_body = nlohmann::json{
        {"board_type", "charuco"},
        {"cols", kSquaresX},
        {"rows", kSquaresY},
        {"square_size_m", kSquareSizeM},
        {"marker_size_m", kMarkerSizeM},
        {"aruco_dictionary", "5x5_100"},
        {"legacy_pattern", false},
        {"distortion_model", "brown_conrady"},
        {"min_samples", static_cast<uint32_t>(poses.size())},
    }.dump();
    const auto r = DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/start",
                          start_body);
    ASSERT_EQ(r.status, 200) << r.body;
  }

  auto wait_for_seq = [&](uint64_t min_seq) -> nlohmann::json {
    nlohmann::json st;
    for (int attempt = 0; attempt < 200; ++attempt) {
      const auto r = DoHttp(port, "GET", "/api/state");
      if (r.status == 200) {
        st = nlohmann::json::parse(r.body);
        const auto* cam = FindCameraJson(st, key);
        if (cam != nullptr && !(*cam)["latest_result"].is_null() &&
            (*cam)["latest_result"].value("sequence", uint64_t{0}) >= min_seq) {
          return st;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    return st;
  };

  // Blank frame fails closed and clears live_preview_corners + live_preview_corner_ids.
  {
    feed_state->SetFrame(
        std::vector<uint8_t>(static_cast<size_t>(kWidthPx) * kHeightPx, 128u),
        PixelFormat::kGray8, kWidthPx, kHeightPx);
    const uint64_t blank_seq = feed_state->WaitForFirstEmittedSeq();
    ASSERT_GT(blank_seq, 0u);
    const auto st = wait_for_seq(blank_seq);
    const auto* cam = FindCameraJson(st, key);
    ASSERT_NE(cam, nullptr);
    EXPECT_FALSE((*cam)["calibration_session"]["live_board_detected"].get<bool>());
    EXPECT_TRUE((*cam)["calibration_session"]["live_preview_corners"].empty());
    EXPECT_TRUE((*cam)["calibration_session"]["live_preview_corner_ids"].empty());
    EXPECT_EQ(
        DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/capture", "{}")
            .status,
        400);
  }

  bool saw_partial_occlusion_preview = false;
  nlohmann::json last_capture_snap;
  for (size_t i = 0; i < poses.size(); ++i) {
    const auto gray =
        RenderDistortedCharucoGray8(gt_cam, ray_grid, board_cfg, poses[i]);
    feed_state->SetFrame(gray, PixelFormat::kGray8, kWidthPx, kHeightPx);
    const uint64_t pose_seq = feed_state->WaitForFirstEmittedSeq();
    ASSERT_GT(pose_seq, 0u) << "pose " << i;
    (void)wait_for_seq(pose_seq);

    if (i <= 1u) {
      bool preview_ok = false;
      nlohmann::json preview_cs;
      for (int attempt = 0; attempt < 80; ++attempt) {
        const auto st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
        const auto* cam = FindCameraJson(st, key);
        if (cam != nullptr) {
          preview_cs = (*cam)["calibration_session"];
          const size_t n_corners = preview_cs["live_preview_corners"].size();
          const size_t n_ids = preview_cs["live_preview_corner_ids"].size();
          const bool count_matches =
              (i == 0u) ? (n_corners == kFullInnerCorners)
                        : (n_corners >= vision::kMinCharucoDetectedCorners &&
                           n_corners < kFullInnerCorners);
          if (preview_cs["live_board_detected"].get<bool>() &&
              preview_cs["live_matched_tags"].get<uint32_t>() > 0u &&
              n_corners == n_ids && count_matches) {
            preview_ok = true;
            break;
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      ASSERT_TRUE(preview_ok)
          << "Live ChArUco preview failed on pose " << i << ": "
          << preview_cs.dump();
      EXPECT_GT(preview_cs["live_matched_tags"].get<uint32_t>(), 0u);
      int32_t prev_id = -1;
      for (const auto& id_val : preview_cs["live_preview_corner_ids"]) {
        const int32_t cid = id_val.get<int32_t>();
        EXPECT_GT(cid, prev_id);
        EXPECT_LT(cid, static_cast<int32_t>(kFullInnerCorners));
        prev_id = cid;
      }
      if (i == 1u) saw_partial_occlusion_preview = true;
    }

    const auto cap_r =
        DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/capture", "{}");
    ASSERT_EQ(cap_r.status, 200)
        << "ChArUco capture failed on pose " << i << ": " << cap_r.body;
    last_capture_snap = nlohmann::json::parse(cap_r.body);
    const auto* cam = FindCameraJson(last_capture_snap, key);
    ASSERT_NE(cam, nullptr);
    EXPECT_EQ((*cam)["calibration_session"]["samples_captured"].get<uint32_t>(),
              static_cast<uint32_t>(i + 1u));
  }
  EXPECT_TRUE(saw_partial_occlusion_preview);

  {
    const auto* cam = FindCameraJson(last_capture_snap, key);
    ASSERT_NE(cam, nullptr);
    EXPECT_TRUE((*cam)["calibration_session"]["ready_to_solve"].get<bool>())
        << (*cam)["calibration_session"].dump();
  }

  const auto solve_r =
      DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/solve", "{}");
  ASSERT_EQ(solve_r.status, 200) << solve_r.body;
  const auto solve_st = nlohmann::json::parse(solve_r.body);
  const auto* solved_cam = FindCameraJson(solve_st, key);
  ASSERT_NE(solved_cam, nullptr);
  EXPECT_TRUE((*solved_cam)["calibrated_for_resolution"].get<bool>());
  EXPECT_TRUE(
      (*solved_cam)["calibration_session"].value("applied_to_config", false));
  ASSERT_TRUE((*solved_cam)["calibrations"].contains("640x480"));
  const auto& cal = (*solved_cam)["calibrations"]["640x480"];
  EXPECT_LT(cal["reproj_error_px"].get<double>(), 0.35);
  EXPECT_EQ(cal["quality_label"].get<std::string>(), "Good");
  EXPECT_NEAR(cal["fx"].get<double>(), kTrueFxPx, kTrueFxPx * 0.04);
  EXPECT_NEAR(cal["fy"].get<double>(), kTrueFyPx, kTrueFyPx * 0.04);
  EXPECT_NEAR(cal["cx"].get<double>(), kTrueCxPx, 12.0);
  EXPECT_NEAR(cal["cy"].get<double>(), kTrueCyPx, 12.0);

  ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
  nlohmann::json disk_json;
  { std::ifstream(cfg.config_path) >> disk_json; }
  ASSERT_TRUE(disk_json.at("cameras").at(key).at("calibrations").contains("640x480"));

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     LiveAsymmetricCirclesCalibrationPreviewCaptureAndSolveEndToEnd) {
  constexpr uint32_t kWidthPx = 640u;
  constexpr uint32_t kHeightPx = 480u;
  constexpr int kGridCols = vision::kDefaultCirclesGridCols;
  constexpr int kGridRows = vision::kDefaultCirclesGridRows;
  constexpr double kSpacingM = vision::kDefaultCirclesGridSpacingM;
  constexpr double kDiameterM = vision::kDefaultCirclesGridDiameterM;
  constexpr size_t kExpectedCircles =
      static_cast<size_t>(kGridCols) * static_cast<size_t>(kGridRows);
  constexpr double kTrueFxPx = 520.0;
  constexpr double kTrueFyPx = 520.0;
  constexpr double kTrueCxPx = 320.0;
  constexpr double kTrueCyPx = 240.0;
  constexpr double kTrueK1 = -0.14;
  constexpr double kTrueK2 = 0.04;
  constexpr double kLandscapeRollRad = 0.5 * std::numbers::pi;

  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_circles_e2e_calibration_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  const auto gt_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      kTrueFxPx, kTrueFyPx, kTrueCxPx, kTrueCyPx, static_cast<int>(kWidthPx),
      static_cast<int>(kHeightPx), kTrueK1, kTrueK2, 0.0, 0.0);
  const auto ray_grid = PrecomputedUnprojectGrid::Build(gt_cam);

  // 12 diverse landscape-oriented 4x11 asymmetric circles poses covering all 9
  // coverage cells, near/mid/far depths, and tilted planes.
  const std::vector<SyntheticCheckerboardPose> poses = {
      // Near poses (span >= 0.42)
      {0.48, 0.48, 0.32,  0.32,  0.26, kLandscapeRollRad + 0.04},
      {0.52, 0.52, 0.33, -0.30,  0.28, kLandscapeRollRad - 0.05},
      // Mid poses across corners & edges (0.22 <= span < 0.42)
      {0.28, 0.27, 0.48,  0.34, -0.26, kLandscapeRollRad + 0.06},
      {0.50, 0.27, 0.46, -0.32,  0.22, kLandscapeRollRad - 0.04},
      {0.72, 0.27, 0.48,  0.26,  0.32, kLandscapeRollRad + 0.07},
      {0.28, 0.50, 0.47, -0.26, -0.34, kLandscapeRollRad - 0.06},
      {0.72, 0.50, 0.47,  0.36, -0.24, kLandscapeRollRad + 0.05},
      {0.28, 0.73, 0.48, -0.32,  0.30, kLandscapeRollRad - 0.05},
      {0.50, 0.73, 0.46,  0.28,  0.32, kLandscapeRollRad + 0.03},
      {0.72, 0.73, 0.48, -0.34, -0.26, kLandscapeRollRad - 0.07},
      // Far poses (span < 0.22)
      {0.34, 0.36, 0.72,  0.22, -0.28, kLandscapeRollRad + 0.04},
      {0.66, 0.64, 0.72, -0.24,  0.26, kLandscapeRollRad - 0.05},
  };

  auto feed_state = std::make_shared<CheckerboardFeedState>();

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.width = kWidthPx;
  cfg.height = kHeightPx;
  cfg.fps = 30.0;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;
  cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    CaptureDevice d;
    d.id = "live-circles-dev";
    d.stable_key = "usb-circles-cam";
    d.name = "circles-front";
    d.usb_port = "USB-C Port 4";
    return {d};
  };
  cfg.camera_source_factory = [feed_state](const CameraSourceConfig& scfg) {
    return std::make_unique<CheckerboardEmittingLiveSource>(scfg, feed_state);
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  const std::string key = "usb-circles-cam";

  {
    const std::string start_body = nlohmann::json{
        {"board_type", "asymmetric_circles"},
        {"cols", kGridCols},
        {"rows", kGridRows},
        {"spacing_m", kSpacingM},
        {"circle_diameter_m", kDiameterM},
        {"distortion_model", "brown_conrady"},
        {"min_samples", static_cast<uint32_t>(poses.size())},
    }.dump();
    const auto r = DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/start",
                          start_body);
    ASSERT_EQ(r.status, 200) << r.body;
  }

  auto wait_for_seq = [&](uint64_t min_seq) -> nlohmann::json {
    nlohmann::json st;
    for (int attempt = 0; attempt < 200; ++attempt) {
      const auto r = DoHttp(port, "GET", "/api/state");
      if (r.status == 200) {
        st = nlohmann::json::parse(r.body);
        const auto* cam = FindCameraJson(st, key);
        if (cam != nullptr && !(*cam)["latest_result"].is_null() &&
            (*cam)["latest_result"].value("sequence", uint64_t{0}) >= min_seq) {
          return st;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    return st;
  };

  // Blank frame fails closed and keeps preview empty.
  {
    feed_state->SetFrame(
        std::vector<uint8_t>(static_cast<size_t>(kWidthPx) * kHeightPx, 128u),
        PixelFormat::kGray8, kWidthPx, kHeightPx);
    const uint64_t blank_seq = feed_state->WaitForFirstEmittedSeq();
    ASSERT_GT(blank_seq, 0u);
    const auto st = wait_for_seq(blank_seq);
    const auto* cam = FindCameraJson(st, key);
    ASSERT_NE(cam, nullptr);
    EXPECT_FALSE((*cam)["calibration_session"]["live_board_detected"].get<bool>());
    EXPECT_TRUE((*cam)["calibration_session"]["live_preview_corners"].empty());
    EXPECT_EQ(
        DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/capture", "{}")
            .status,
        400);
  }

  nlohmann::json last_capture_snap;
  for (size_t i = 0; i < poses.size(); ++i) {
    const auto gray = RenderDistortedAsymmetricCirclesGray8(
        gt_cam, ray_grid, kGridCols, kGridRows, kSpacingM, kDiameterM, poses[i]);
    feed_state->SetFrame(gray, PixelFormat::kGray8, kWidthPx, kHeightPx);
    const uint64_t pose_seq = feed_state->WaitForFirstEmittedSeq();
    ASSERT_GT(pose_seq, 0u) << "pose " << i;
    (void)wait_for_seq(pose_seq);

    if (i == 0u) {
      bool preview_ok = false;
      nlohmann::json preview_cs;
      for (int attempt = 0; attempt < 80; ++attempt) {
        const auto st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
        const auto* cam = FindCameraJson(st, key);
        if (cam != nullptr) {
          preview_cs = (*cam)["calibration_session"];
          if (preview_cs["live_board_detected"].get<bool>() &&
              preview_cs["live_preview_corners"].size() == kExpectedCircles) {
            preview_ok = true;
            break;
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(20));
      }
      ASSERT_TRUE(preview_ok)
          << "Live Asymmetric Circles preview failed on pose 0: "
          << preview_cs.dump();
      EXPECT_EQ(preview_cs["live_matched_corners"].get<uint32_t>(),
                static_cast<uint32_t>(kExpectedCircles));
      EXPECT_TRUE(preview_cs["live_preview_corner_ids"].empty());
      for (const auto& pt : preview_cs["live_preview_corners"]) {
        ASSERT_TRUE(pt.is_array());
        ASSERT_EQ(pt.size(), 2u);
        EXPECT_GE(pt[0].get<double>(), 0.0);
        EXPECT_LT(pt[0].get<double>(), static_cast<double>(kWidthPx));
        EXPECT_GE(pt[1].get<double>(), 0.0);
        EXPECT_LT(pt[1].get<double>(), static_cast<double>(kHeightPx));
      }
    }

    const auto cap_r =
        DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/capture", "{}");
    ASSERT_EQ(cap_r.status, 200)
        << "Asymmetric Circles capture failed on pose " << i << ": "
        << cap_r.body;
    last_capture_snap = nlohmann::json::parse(cap_r.body);
    const auto* cam = FindCameraJson(last_capture_snap, key);
    ASSERT_NE(cam, nullptr);
    EXPECT_EQ((*cam)["calibration_session"]["samples_captured"].get<uint32_t>(),
              static_cast<uint32_t>(i + 1u));
  }

  {
    const auto* cam = FindCameraJson(last_capture_snap, key);
    ASSERT_NE(cam, nullptr);
    EXPECT_TRUE((*cam)["calibration_session"]["ready_to_solve"].get<bool>())
        << (*cam)["calibration_session"].dump();
  }

  const auto solve_r =
      DoHttp(port, "POST", "/api/cameras/" + key + "/calibrate/solve", "{}");
  ASSERT_EQ(solve_r.status, 200) << solve_r.body;
  const auto solve_st = nlohmann::json::parse(solve_r.body);
  const auto* solved_cam = FindCameraJson(solve_st, key);
  ASSERT_NE(solved_cam, nullptr);
  EXPECT_TRUE((*solved_cam)["calibrated_for_resolution"].get<bool>());
  EXPECT_TRUE(
      (*solved_cam)["calibration_session"].value("applied_to_config", false));
  ASSERT_TRUE((*solved_cam)["calibrations"].contains("640x480"));
  const auto& cal = (*solved_cam)["calibrations"]["640x480"];
  EXPECT_LT(cal["reproj_error_px"].get<double>(), 0.35);
  EXPECT_EQ(cal["quality_label"].get<std::string>(), "Good");
  EXPECT_NEAR(cal["fx"].get<double>(), kTrueFxPx, kTrueFxPx * 0.04);
  EXPECT_NEAR(cal["fy"].get<double>(), kTrueFyPx, kTrueFyPx * 0.04);
  EXPECT_NEAR(cal["cx"].get<double>(), kTrueCxPx, 12.0);
  EXPECT_NEAR(cal["cy"].get<double>(), kTrueCyPx, 12.0);

  ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
  nlohmann::json disk_json;
  { std::ifstream(cfg.config_path) >> disk_json; }
  ASSERT_TRUE(disk_json.at("cameras").at(key).at("calibrations").contains("640x480"));

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, LayoutPresetsAndFieldOriginImageMetadata) {
  const auto tmp_dir =
      TestTempBaseDir() /
      ("vision_server_layout_2027_test_" +
       std::to_string(static_cast<long>(::getpid())));
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  const auto web_dir = tmp_dir / "web";
  std::filesystem::create_directories(web_dir / "assets");
  {
    std::ofstream(web_dir / "assets" / "2026-rebuilt.webp", std::ios::binary)
        << "RIFF\x00\x00\x00\x00WEBP";
  }

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 2;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 20.0;
  cfg.web_dir = web_dir;
  cfg.record_dir = tmp_dir / "rec";
  cfg.config_path = tmp_dir / "cfg.json";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  ASSERT_NE(port, 0);

  // 1. Default demo layout is 2026 Rebuilt Welded (WPILib 2027 field-center).
  const auto st0_resp = DoHttp(port, "GET", "/api/state");
  ASSERT_EQ(st0_resp.status, 200);
  const auto st0 = nlohmann::json::parse(st0_resp.body);
  ASSERT_TRUE(st0.contains("field"));
  const auto& f0 = st0["field"];
  EXPECT_EQ(f0.at("origin_convention").get<std::string>(), "field_center");
  EXPECT_NEAR(f0.at("length_m").get<double>(), 16.541, 1e-4);
  EXPECT_NEAR(f0.at("width_m").get<double>(), 8.069, 1e-4);
  ASSERT_TRUE(f0.at("field_image").is_object());
  EXPECT_EQ(f0["field_image"].at("path").get<std::string>(),
            "2026-rebuilt.png");
  EXPECT_EQ(f0["field_image"].at("top_px").get<int>(), 121);
  EXPECT_EQ(f0["field_image"].at("left_px").get<int>(), 254);
  EXPECT_EQ(f0["field_image"].at("bottom_px").get<int>(), 1917);
  EXPECT_EQ(f0["field_image"].at("right_px").get<int>(), 3951);
  const std::string welded_sha = f0.at("layout_sha256").get<std::string>();
  EXPECT_EQ(welded_sha,
            "4c4c06762ae2bf86d5c0cd476f19bd0ee736b00d666c774a89b3f29dde4814bb");

  // 1b. Static .webp field graphic is served with Content-Type: image/webp.
  const auto webp_resp = DoHttp(port, "GET", "/assets/2026-rebuilt.webp");
  ASSERT_EQ(webp_resp.status, 200);
  EXPECT_NE(webp_resp.headers.find("Content-Type: image/webp"),
            std::string::npos)
      << webp_resp.headers;

  // 2. Switch to 2026-rebuilt-andymark preset via POST /api/layout.
  const auto am_resp = DoHttp(port, "POST", "/api/layout",
                              R"({"preset":"2026-rebuilt-andymark"})");
  ASSERT_EQ(am_resp.status, 200) << am_resp.body;
  const auto am = nlohmann::json::parse(am_resp.body);
  const auto& f_am = am.at("field");
  EXPECT_EQ(f_am.at("name").get<std::string>(), "2026 FRC Rebuilt AndyMark");
  EXPECT_EQ(f_am.at("origin_convention").get<std::string>(), "field_center");
  EXPECT_NEAR(f_am.at("length_m").get<double>(), 16.518, 1e-4);
  EXPECT_NEAR(f_am.at("width_m").get<double>(), 8.043, 1e-4);
  ASSERT_TRUE(f_am.at("field_image").is_object());
  EXPECT_EQ(f_am["field_image"].at("path").get<std::string>(),
            "2026-rebuilt.png");
  EXPECT_EQ(f_am["field_image"].at("top_px").get<int>(), 121);
  EXPECT_EQ(f_am["field_image"].at("left_px").get<int>(), 254);
  EXPECT_EQ(f_am["field_image"].at("bottom_px").get<int>(), 1917);
  EXPECT_EQ(f_am["field_image"].at("right_px").get<int>(), 3951);
  const std::string andymark_sha = f_am.at("layout_sha256").get<std::string>();
  EXPECT_EQ(andymark_sha,
            "8e2f4e9809b668ac58515ebf2c1252f6b311e6b8fcd12300358201554570de19");
  EXPECT_NE(andymark_sha, welded_sha);

  // Confirm GET /api/state persists the active AndyMark layout & metadata.
  const auto st1_resp = DoHttp(port, "GET", "/api/state");
  ASSERT_EQ(st1_resp.status, 200);
  const auto st1 = nlohmann::json::parse(st1_resp.body);
  EXPECT_EQ(st1["field"].at("layout_sha256").get<std::string>(), andymark_sha);
  EXPECT_EQ(st1["field"].at("origin_convention").get<std::string>(),
            "field_center");
  ASSERT_TRUE(st1["field"].at("field_image").is_object());

  // 3. Switch to demo-arena -> legacy blue_wall origin & null field_image.
  const auto demo_resp =
      DoHttp(port, "POST", "/api/layout", R"({"preset":"demo-arena"})");
  ASSERT_EQ(demo_resp.status, 200) << demo_resp.body;
  const auto demo = nlohmann::json::parse(demo_resp.body);
  EXPECT_EQ(demo["field"].at("origin_convention").get<std::string>(),
            "blue_wall");
  EXPECT_TRUE(demo["field"].at("field_image").is_null());

  // 4. Invalid origin or malformed field-image fails closed with HTTP 400.
  const auto bad_origin_resp = DoHttp(
      port, "POST", "/api/layout",
      R"({"origin":"invalid_origin","field-dimensions":{"length":16.5,"width":8.0},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})");
  EXPECT_EQ(bad_origin_resp.status, 400);

  const auto bad_img_resp = DoHttp(
      port, "POST", "/api/layout",
      R"({"field-image":{"path":"bad.png","top":500,"left":100,"bottom":200,"right":300},"field-dimensions":{"length":16.5,"width":8.0},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})");
  EXPECT_EQ(bad_img_resp.status, 400);

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     Nt4GyroTopicRoundtripStrictValidationAndSerializedReconfigure) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_nt4_validation_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 20.0;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = tmp_dir / "cfg.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // 1. use_imu_prior defaults false and gyro_rotation2d_topic round-trips via POST /api/nt4,
  //    export, import, and disk persistence.
  {
    const auto st0 = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    ASSERT_TRUE(st0["nt4"].contains("use_imu_prior"));
    EXPECT_FALSE(st0["nt4"]["use_imu_prior"].get<bool>());
    ASSERT_TRUE(st0["nt4"].contains("gyro_rotation2d_topic"));
    EXPECT_EQ(st0["nt4"]["gyro_rotation2d_topic"].get<std::string>(), "");

    const auto r_set = DoHttp(
        port, "POST", "/api/nt4",
        R"({"use_imu_prior":true,"gyro_rotation2d_topic":"/SmartDashboard/Gyro","team_number":5687,"table_prefix":"/vision_alt"})");
    ASSERT_EQ(r_set.status, 200) << r_set.body;
    const auto st1 = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_TRUE(st1["nt4"]["use_imu_prior"].get<bool>());
    EXPECT_EQ(st1["nt4"]["gyro_rotation2d_topic"].get<std::string>(),
              "/SmartDashboard/Gyro");
    EXPECT_EQ(st1["nt4"]["team_number"].get<int>(), 5687);
    EXPECT_EQ(st1["nt4"]["table_prefix"].get<std::string>(), "/vision_alt");

    // Exported config carries both use_imu_prior and gyro_rotation2d_topic.
    const auto exp =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/config/export").body);
    EXPECT_TRUE(exp["nt4"]["use_imu_prior"].get<bool>());
    EXPECT_EQ(exp["nt4"]["gyro_rotation2d_topic"].get<std::string>(),
              "/SmartDashboard/Gyro");

    // Empty string resets custom gyro topic override and false disables IMU prior.
    const auto r_clr = DoHttp(port, "POST", "/api/nt4",
                              R"({"use_imu_prior":false,"gyro_rotation2d_topic":""})");
    ASSERT_EQ(r_clr.status, 200) << r_clr.body;
    const auto st2 = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_FALSE(st2["nt4"]["use_imu_prior"].get<bool>());
    EXPECT_EQ(st2["nt4"]["gyro_rotation2d_topic"].get<std::string>(), "");
  }

  // 2. Strict POST /api/nt4 validation rejects malformed / out-of-range payloads.
  const std::vector<std::string> invalid_nt4_payloads = {
      R"([1,2,3])",
      R"("not-an-object")",
      R"({"enabled":"true"})",
      R"({"publish_detections_json":1})",
      R"({"use_imu_prior":"true"})",
      R"({"use_imu_prior":1})",
      R"({"server_port":0})",
      R"({"server_port":-1})",
      R"({"server_port":65536})",
      R"({"server_port":5810.5})",
      R"({"server_port":"5810"})",
      R"({"server_port":true})",
      R"({"team_number":-1})",
      R"({"team_number":25600})",
      R"({"team_number":99999})",
      R"({"team_number":1234.5})",
      R"({"team_number":"1234"})",
      R"({"table_prefix":""})",
      R"({"table_prefix":"/"})",
      R"({"table_prefix":"///"})",
      R"({"table_prefix":"vision"})",
      R"({"table_prefix":"/vision/"})",
      R"({"table_prefix":"/vis//ion"})",
      R"({"table_prefix":"/vis ion"})",
      R"({"table_prefix":123})",
      R"({"gyro_rotation2d_topic":"SmartDashboard/Gyro"})",
      R"({"gyro_rotation2d_topic":"/a//b"})",
      R"({"gyro_rotation2d_topic":"/a/"})",
      R"({"gyro_rotation2d_topic":42})",
      R"({"server_host":"bad host"})",
  };
  for (const auto& payload : invalid_nt4_payloads) {
    const auto resp = DoHttp(port, "POST", "/api/nt4", payload);
    EXPECT_EQ(resp.status, 400) << "Expected 400 for /api/nt4 payload: "
                                << payload << ", got " << resp.status << " "
                                << resp.body;
  }

  // 3. Concurrent POST /api/nt4 and POST /api/sim/fault serialize cleanly under nt4_reconfig_mu_.
  std::atomic<bool> stop_stress{false};
  std::atomic<int> failures{0};
  std::thread t_nt4([&]() {
    for (int i = 0; i < 8 && !stop_stress.load(); ++i) {
      const std::string body =
          (i % 2 == 0)
              ? R"({"enabled":false,"team_number":1234,"server_host":"127.0.0.1"})"
              : R"({"enabled":false,"team_number":5687,"server_host":"127.0.0.1"})";
      if (DoHttp(port, "POST", "/api/nt4", body).status != 200) {
        failures.fetch_add(1);
      }
    }
  });
  std::thread t_fault([&]() {
    for (int i = 0; i < 8 && !stop_stress.load(); ++i) {
      const std::string body =
          (i % 2 == 0) ? R"({"scenario":"wrong_team"})"
                       : R"({"scenario":"none"})";
      if (DoHttp(port, "POST", "/api/sim/fault", body).status != 200) {
        failures.fetch_add(1);
      }
    }
  });
  t_nt4.join();
  t_fault.join();
  stop_stress.store(true);
  EXPECT_EQ(failures.load(), 0);

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     AtomicConfigImportLayoutFailClosedAndCalibrateImportRollback) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_atomic_import_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  // Create a directory at config_path so SaveToFile rename fails deterministically
  // with EISDIR (even when running as root).
  const auto unwritable_cfg_dir = tmp_dir / "config_is_a_dir";
  std::filesystem::create_directories(unwritable_cfg_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 20.0;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = unwritable_cfg_dir;
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  const auto init_st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  ASSERT_EQ(init_st["cameras"].size(), 1u);
  const std::string key = init_st["cameras"][0]["stable_key"].get<std::string>();
  const std::string orig_layout_name = init_st["field"]["name"].get<std::string>();
  const double orig_fx =
      init_st["cameras"][0]["calibrations"]["640x360"]["fx"].get<double>();

  // 1. ApplyImportedConfig must fail closed (HTTP 400) if an explicit non-empty
  //    field_layout_path fails to load, leaving live state completely intact.
  {
    auto exp = nlohmann::json::parse(
        DoHttp(port, "GET", "/api/config/export").body);
    exp["field_layout_path"] =
        (tmp_dir / "definitely_missing_layout.json").string();
    exp["disagreement_threshold_m"] = 0.88;
    const auto r_bad = DoHttp(port, "POST", "/api/config/import", exp.dump());
    EXPECT_EQ(r_bad.status, 400) << r_bad.body;

    const auto after_st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_EQ(after_st["field"]["name"].get<std::string>(), orig_layout_name);
    EXPECT_NE(after_st["fusion"]["disagreement_threshold_m"].get<double>(),
              0.88);
  }

  // 2. POST /calibrate/import must roll back both overwriting an existing
  //    resolution and inserting a brand-new resolution when SaveConfig fails.
  {
    const nlohmann::json overwrite_cal = {
        {"format", "opencv"},
        {"data",
         {
             {"image_width", 640},
             {"image_height", 360},
             {"distortion_model", "brown_conrady"},
             {"camera_matrix",
              {{"rows", 3},
               {"cols", 3},
               {"data", {912.0, 0.0, 320.0, 0.0, 912.0, 180.0, 0.0, 0.0, 1.0}}}},
             {"dist_coeffs",
              {{"rows", 1}, {"cols", 5}, {"data", {-0.05, 0.01, 0.0, 0.0, 0.0}}}},
             {"reproj_error_px", 0.25},
         }},
    };
    const auto r_ow = DoHttp(port, "POST",
                             "/api/cameras/" + key + "/calibrate/import",
                             overwrite_cal.dump());
    EXPECT_EQ(r_ow.status, 500) << r_ow.body;
    const auto st_after_ow =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_DOUBLE_EQ(
        st_after_ow["cameras"][0]["calibrations"]["640x360"]["fx"].get<double>(),
        orig_fx);

    const nlohmann::json new_res_cal = {
        {"format", "opencv"},
        {"data",
         {
             {"image_width", 800},
             {"image_height", 600},
             {"distortion_model", "brown_conrady"},
             {"camera_matrix",
              {{"rows", 3},
               {"cols", 3},
               {"data", {700.0, 0.0, 400.0, 0.0, 700.0, 300.0, 0.0, 0.0, 1.0}}}},
             {"dist_coeffs",
              {{"rows", 1}, {"cols", 5}, {"data", {-0.04, 0.01, 0.0, 0.0, 0.0}}}},
             {"reproj_error_px", 0.25},
         }},
    };
    const auto r_new = DoHttp(port, "POST",
                              "/api/cameras/" + key + "/calibrate/import",
                              new_res_cal.dump());
    EXPECT_EQ(r_new.status, 500) << r_new.body;
    const auto st_after_new =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_FALSE(st_after_new["cameras"][0]["calibrations"].contains("800x600"));
  }

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, StrictHttpFramingAndTruncatedBodyRejection) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_http_framing_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 20.0;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = tmp_dir / "cfg.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  auto send_raw_http = [&](const std::string& raw_req,
                           bool half_close = false) -> HttpResponse {
    HttpResponse res;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return res;
    timeval tv{.tv_sec = 3, .tv_usec = 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      ::close(fd);
      return res;
    }
    size_t sent = 0;
    while (sent < raw_req.size()) {
      const ssize_t n = ::send(fd, raw_req.data() + sent, raw_req.size() - sent, 0);
      if (n > 0) {
        sent += static_cast<size_t>(n);
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else {
        break;
      }
    }
    if (half_close) {
      ::shutdown(fd, SHUT_WR);
    }
    std::string raw;
    char buf[4096];
    for (;;) {
      const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n > 0) {
        raw.append(buf, static_cast<size_t>(n));
      } else if (n < 0 && errno == EINTR) {
        continue;
      } else {
        break;
      }
    }
    ::close(fd);
    const auto sep = raw.find("\r\n\r\n");
    if (sep == std::string::npos) return res;
    res.headers = raw.substr(0, sep);
    res.body = raw.substr(sep + 4);
    const auto sp1 = res.headers.find(' ');
    if (sp1 != std::string::npos) {
      try {
        res.status = std::stoi(res.headers.substr(sp1 + 1, 3));
      } catch (...) {
      }
    }
    return res;
  };

  // Negative Content-Length -> 400
  EXPECT_EQ(
      send_raw_http("POST /api/fusion HTTP/1.1\r\nHost: localhost\r\n"
                    "Content-Length: -5\r\n\r\n")
          .status,
      400);
  // Trailing garbage Content-Length -> 400
  EXPECT_EQ(
      send_raw_http("POST /api/fusion HTTP/1.1\r\nHost: localhost\r\n"
                    "Content-Length: 2abc\r\n\r\n{}")
          .status,
      400);
  // Duplicate Content-Length -> 400
  EXPECT_EQ(
      send_raw_http("POST /api/fusion HTTP/1.1\r\nHost: localhost\r\n"
                    "Content-Length: 2\r\nContent-Length: 2\r\n\r\n{}")
          .status,
      400);
  // Oversized Content-Length (> 2 MiB) -> 413
  EXPECT_EQ(
      send_raw_http("POST /api/fusion HTTP/1.1\r\nHost: localhost\r\n"
                    "Content-Length: 3000000\r\n\r\n")
          .status,
      413);
  // Transfer-Encoding: chunked -> 501
  EXPECT_EQ(
      send_raw_http("POST /api/fusion HTTP/1.1\r\nHost: localhost\r\n"
                    "Transfer-Encoding: chunked\r\n\r\n0\r\n\r\n")
          .status,
      501);
  // Truncated body (EOF before Content-Length bytes) -> 400, never routed!
  EXPECT_EQ(
      send_raw_http("POST /api/fusion HTTP/1.1\r\nHost: localhost\r\n"
                    "Content-Length: 50\r\n\r\n{\"disagreement",
                    /*half_close=*/true)
          .status,
      400);

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     LiveStartupDedupBadBindPlusRoutesFragmentedWsAndFailClosedClamps) {
  const auto tmp_dir = TestTempBaseDir() /
                       "vision_server_hardening_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  // 1. Invalid bind_address fails closed instead of binding INADDR_ANY.
  {
    ServerConfig bad_cfg;
    bad_cfg.bind_address = "not-an-ip-address";
    bad_cfg.port = 0;
    bad_cfg.demo_mode = true;
    bad_cfg.demo_camera_count = 1;
    bad_cfg.config_path = tmp_dir / "bad_bind.json";
    bad_cfg.record_dir = tmp_dir / "bad_rec";
    bad_cfg.load_persisted_config = false;
    bad_cfg.nt4_config.enabled = false;
    VisionServer bad_srv(bad_cfg);
    EXPECT_FALSE(bad_srv.Start());
  }

  // 2. Live startup deduplicates exact duplicates and disambiguates colliding
  //    stable_keys BEFORE AttachLiveSource; '+' in stable_key routes cleanly.
  {
    ServerConfig live_cfg;
    live_cfg.bind_address = "127.0.0.1";
    live_cfg.port = 0;
    live_cfg.demo_mode = false;
    live_cfg.width = 640;
    live_cfg.height = 360;
    live_cfg.fps = 20.0;
    live_cfg.field_layout_path = "demo-arena";
    live_cfg.config_path = tmp_dir / "live_dedup.json";
    live_cfg.record_dir = tmp_dir / "live_rec";
    live_cfg.load_persisted_config = false;
    live_cfg.nt4_config.enabled = false;
    live_cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
      CaptureDevice d0;
      d0.id = "/dev/video0";
      d0.stable_key = "usb+dup";
      d0.name = "cam-a";
      CaptureDevice d0_dup = d0;
      CaptureDevice d1;
      d1.id = "/dev/video2";
      d1.stable_key = "usb+dup";
      d1.name = "cam-b";
      return {d0, d0_dup, d1};
    };
    live_cfg.camera_source_factory =
        [](const CameraSourceConfig& scfg) -> std::unique_ptr<CameraSource> {
      SyntheticCameraSource::Options opts;
      opts.source = scfg;
      opts.layout = MakeDefaultDemoFieldLayout(vision::kFrcAprilTagSizeM);
      opts.camera_model = gpu_apriltags::CameraModel::make_pinhole(
          520.0, 520.0, 320.0, 180.0, 640, 360);
      return std::make_unique<SyntheticCameraSource>(opts);
    };

    VisionServer live_srv(live_cfg);
    ASSERT_TRUE(live_srv.Start());
    const uint16_t port = live_srv.bound_port();
    const auto st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    ASSERT_EQ(st["cameras"].size(), 2u);
    EXPECT_NE(FindCameraJson(st, "usb+dup"), nullptr);
    EXPECT_NE(FindCameraJson(st, "usb+dup-2"), nullptr);

    // Literal '+' in URI path must NOT be turned into a space by UrlDecodePath.
    const auto r_plus = DoHttp(port, "POST", "/api/cameras/usb+dup/config",
                               R"({"name":"plus-renamed"})");
    EXPECT_EQ(r_plus.status, 200) << r_plus.body;

    // 3. Reject fragmented inbound WS frame (FIN=0, opcode=0x1) with Close 1002.
    {
      const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
      ASSERT_GE(fd, 0);
      timeval tv{.tv_sec = 3, .tv_usec = 0};
      ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons(port);
      addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
                0);
      const std::string upg =
          "GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
          "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
          "Sec-WebSocket-Version: 13\r\n\r\n";
      ASSERT_EQ(::send(fd, upg.data(), upg.size(), 0),
                static_cast<ssize_t>(upg.size()));
      std::vector<uint8_t> rx;
      char hbuf[1024];
      while (true) {
        const ssize_t n = ::recv(fd, hbuf, sizeof(hbuf), 0);
        ASSERT_GT(n, 0);
        rx.insert(rx.end(), hbuf, hbuf + n);
        std::string_view sv(reinterpret_cast<const char*>(rx.data()), rx.size());
        const auto pos = sv.find("\r\n\r\n");
        if (pos != std::string_view::npos) {
          rx.erase(rx.begin(), rx.begin() + static_cast<std::ptrdiff_t>(pos + 4));
          break;
        }
      }
      // Send a masked fragmented text frame (FIN=0, opcode=0x1, payload="{}").
      const uint8_t frag_frame[] = {
          0x01u, 0x82u, 0x11u, 0x22u, 0x33u, 0x44u,
          static_cast<uint8_t>('{' ^ 0x11u),
          static_cast<uint8_t>('}' ^ 0x22u),
      };
      ASSERT_EQ(::send(fd, frag_frame, sizeof(frag_frame), 0),
                static_cast<ssize_t>(sizeof(frag_frame)));

      bool saw_close_1002 = false;
      for (int attempt = 0; attempt < 50 && !saw_close_1002; ++attempt) {
        nt4::WsFrame f;
        while (nt4::TryDecodeWsFrame(rx, f)) {
          if (f.opcode == nt4::WsOpcode::kClose && f.payload.size() >= 2) {
            const uint16_t code =
                (static_cast<uint16_t>(f.payload[0]) << 8u) | f.payload[1];
            if (code == 1002u) {
              saw_close_1002 = true;
              break;
            }
          }
        }
        if (saw_close_1002) break;
        const ssize_t n = ::recv(fd, hbuf, sizeof(hbuf), 0);
        if (n <= 0) break;
        rx.insert(rx.end(), hbuf, hbuf + n);
      }
      EXPECT_TRUE(saw_close_1002);
      ::close(fd);
    }

    // 4. Fail-closed range rejection on /api/fusion, /config latency_offset_ms,
    //    /calibrate/start (aprilgrid & single_tag), and /calibrate/capture points.
    EXPECT_EQ(DoHttp(port, "POST", "/api/fusion",
                     R"({"disagreement_threshold_m":0.001})")
                  .status,
              400);
    EXPECT_EQ(DoHttp(port, "POST", "/api/fusion",
                     R"({"disagreement_threshold_m":99.0})")
                  .status,
              400);
    EXPECT_EQ(DoHttp(port, "POST", "/api/fusion",
                     R"({"disagreement_threshold_deg":180.0})")
                  .status,
              400);
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/usb+dup/config",
                     R"({"latency_offset_ms":999.0})")
                  .status,
              400);
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/usb+dup/config",
                     R"({"latency_offset_ms":-600.0})")
                  .status,
              400);
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/usb+dup/calibrate/start",
                     R"({"board_type":"aprilgrid","cols":1})")
                  .status,
              400);
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/usb+dup/calibrate/start",
                     R"({"board_type":"aprilgrid","tag_size_m":5.0})")
                  .status,
              400);
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/usb+dup/calibrate/start",
                     R"({"board_type":"aprilgrid","first_tag_id":-1})")
                  .status,
              400);
    // Web UI single_tag payload (cols=1, rows=1, tag_spacing_ratio=0) succeeds.
    EXPECT_EQ(
        DoHttp(port, "POST", "/api/cameras/usb+dup/calibrate/start",
               R"({"board_type":"single_tag","cols":1,"rows":1,"tag_size_m":0.1651,"tag_spacing_ratio":0,"first_tag_id":0})")
            .status,
        200);
    // Malformed / non-array / oversized manual calibration points rejected 400.
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/usb+dup/calibrate/capture",
                     R"({"points":"not-an-array"})")
                  .status,
              400);
    EXPECT_EQ(
        DoHttp(port, "POST", "/api/cameras/usb+dup/calibrate/capture",
               R"({"points":[{"obj_x_m":0.0,"obj_y_m":0.0,"img_u_px":"bad","img_v_px":0.0}]})")
            .status,
        400);
    {
      nlohmann::json too_many = nlohmann::json::array();
      for (int i = 0; i < 4097; ++i) {
        too_many.push_back(
            {{"obj_x_m", 0.0}, {"obj_y_m", 0.0}, {"img_u_px", 0.0}, {"img_v_px", 0.0}});
      }
      EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/usb+dup/calibrate/capture",
                       nlohmann::json{{"points", std::move(too_many)}}.dump())
                    .status,
                400);
    }

    // 5. Disabling a camera clears stale latest_result.pose.valid and tags.
    ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/usb+dup/config",
                     R"({"enabled":false})")
                  .status,
              200);
    const auto st_dis =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    const auto* dis_cam = FindCameraJson(st_dis, "usb+dup");
    ASSERT_NE(dis_cam, nullptr);
    EXPECT_EQ((*dis_cam)["status"].get<std::string>(), "disabled");
    if (!(*dis_cam)["latest_result"].is_null()) {
      EXPECT_FALSE((*dis_cam)["latest_result"]["pose"]["valid"].get<bool>());
      EXPECT_TRUE((*dis_cam)["latest_result"]["tags"].empty());
    }

    live_srv.Stop();
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, SingleCameraModeFiltersHotplugAndPreservesPersistedConfigs) {
  const auto tmp_dir =
      TestTempBaseDir() / "vision_server_single_camera_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  auto make_source_factory =
      [](std::mutex& mu, std::vector<std::string>& opened_ids) {
        return [&mu, &opened_ids](const CameraSourceConfig& scfg)
                   -> std::unique_ptr<CameraSource> {
          {
            std::lock_guard lk(mu);
            opened_ids.push_back(scfg.device_path);
          }
          SyntheticCameraSource::Options opts;
          opts.source = scfg;
          opts.layout = MakeDefaultDemoFieldLayout(vision::kFrcAprilTagSizeM);
          opts.camera_model = gpu_apriltags::CameraModel::make_pinhole(
              520.0, 520.0, 320.0, 180.0, 640, 360);
          return std::make_unique<SyntheticCameraSource>(opts);
        };
      };

  CaptureDevice facetime;
  facetime.id = "1F06D5FF-4C76-410E-9770-C04C467C1317";
  facetime.stable_key = facetime.id;
  facetime.name = "FaceTime HD Camera";
  facetime.usb_port = facetime.id;

  CaptureDevice arducam;
  arducam.id = "0x11400000c456366";
  arducam.stable_key = arducam.id;
  arducam.name = "Arducam OV9281 USB Camera";
  arducam.usb_port = "macOS-USB-0x11400000";

  CaptureDevice continuity;
  continuity.id = "FC35660C-D899-4D43-98EE-699300000001";
  continuity.stable_key = continuity.id;
  continuity.name = "DS Camera";
  continuity.usb_port = continuity.id;

  // 1. Pin by exact uniqueID: ignores other OS cameras at boot & rescan,
  //    handles unplug/replug of the pinned camera, and preserves other saved
  //    cameras in vision_config.json without surfacing or opening them.
  {
    const auto cfg_path = tmp_dir / "pinned_id_config.json";
    VisionConfig initial_cfg;
    initial_cfg.field_layout_path = "demo-arena";
    {
      CameraConfigEntry e;
      e.stable_key = arducam.stable_key;
      e.name = "arducam-front";
      e.usb_port = arducam.usb_port;
      e.enabled = true;
      e.requested_mode = CameraMode{640, 360, 20.0, PixelFormat::kGray8};
      initial_cfg.cameras[e.stable_key] = e;
    }
    {
      CameraConfigEntry e;
      e.stable_key = facetime.stable_key;
      e.name = "facetime-saved";
      e.usb_port = facetime.usb_port;
      e.enabled = true;
      e.requested_mode = CameraMode{640, 360, 20.0, PixelFormat::kGray8};
      initial_cfg.cameras[e.stable_key] = e;
    }
    ASSERT_TRUE(SaveToFile(cfg_path, initial_cfg));

    std::atomic<bool> arducam_present{true};
    std::mutex open_mu;
    std::vector<std::string> opened_ids;

    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = false;
    cfg.camera_device = arducam.id;
    cfg.width = 640;
    cfg.height = 360;
    cfg.fps = 20.0;
    cfg.field_layout_path = "demo-arena";
    cfg.config_path = cfg_path;
    cfg.record_dir = tmp_dir / "rec1";
    cfg.load_persisted_config = true;
    cfg.nt4_config.enabled = false;
    cfg.enumerate_devices_fn = [&]() -> std::vector<CaptureDevice> {
      std::vector<CaptureDevice> out = {facetime, continuity};
      if (arducam_present.load(std::memory_order_acquire)) {
        out.push_back(arducam);
      }
      return out;
    };
    cfg.camera_source_factory = make_source_factory(open_mu, opened_ids);

    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    const auto st0 = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    ASSERT_EQ(st0["cameras"].size(), 1u) << st0["cameras"].dump();
    EXPECT_EQ(st0["cameras"][0]["stable_key"].get<std::string>(), arducam.stable_key);
    EXPECT_EQ(st0["cameras"][0]["name"].get<std::string>(), "arducam-front");

    // Trigger rescan: must NOT adopt FaceTime or Continuity cameras.
    const auto r_rescan = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
    ASSERT_EQ(r_rescan.status, 200);
    const auto st_rescan = nlohmann::json::parse(r_rescan.body);
    ASSERT_EQ(st_rescan["cameras"].size(), 1u) << st_rescan["cameras"].dump();
    EXPECT_EQ(st_rescan["cameras"][0]["stable_key"].get<std::string>(),
              arducam.stable_key);

    // Unplug pinned camera -> disconnects cleanly; sibling cameras stay ignored.
    arducam_present.store(false, std::memory_order_release);
    const auto r_unplug = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
    ASSERT_EQ(r_unplug.status, 200);
    const auto st_unplug = nlohmann::json::parse(r_unplug.body);
    ASSERT_EQ(st_unplug["cameras"].size(), 1u);
    EXPECT_EQ(st_unplug["cameras"][0]["status"].get<std::string>(),
              "disconnected");

    // Replug pinned camera -> reconnects cleanly; sibling cameras stay ignored.
    arducam_present.store(true, std::memory_order_release);
    const auto r_replug = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
    ASSERT_EQ(r_replug.status, 200);
    const auto st_replug = nlohmann::json::parse(r_replug.body);
    ASSERT_EQ(st_replug["cameras"].size(), 1u);
    EXPECT_NE(st_replug["cameras"][0]["status"].get<std::string>(),
              "disconnected");
    EXPECT_EQ(st_replug["cameras"][0]["device_id"].get<std::string>(),
              arducam.id);

    // Mutate pinned camera and Save -> must preserve unselected persisted cameras.
    ASSERT_EQ(DoHttp(port, "POST",
                     "/api/cameras/" + arducam.stable_key + "/config",
                     R"({"name":"arducam-renamed"})")
                  .status,
              200);
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);

    {
      std::lock_guard lk(open_mu);
      ASSERT_FALSE(opened_ids.empty());
      for (const auto& id : opened_ids) {
        EXPECT_EQ(id, arducam.id) << "Unexpected camera opened: " << id;
      }
    }

    srv.Stop();

    VisionConfig reloaded;
    ASSERT_TRUE(LoadFromFile(cfg_path, &reloaded));
    ASSERT_EQ(reloaded.cameras.count(arducam.stable_key), 1u);
    EXPECT_EQ(reloaded.cameras.at(arducam.stable_key).name, "arducam-renamed");
    ASSERT_EQ(reloaded.cameras.count(facetime.stable_key), 1u);
    EXPECT_EQ(reloaded.cameras.at(facetime.stable_key).name, "facetime-saved");
  }

  // 2. Pin by localizedName: resolves canonical stable_key & usb_port at boot
  //    and never creates duplicate slots or opens siblings on rescan.
  {
    std::mutex open_mu;
    std::vector<std::string> opened_ids;

    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = false;
    cfg.camera_device = arducam.name;
    cfg.width = 640;
    cfg.height = 360;
    cfg.fps = 20.0;
    cfg.field_layout_path = "demo-arena";
    cfg.config_path = tmp_dir / "pinned_name_config.json";
    cfg.record_dir = tmp_dir / "rec2";
    cfg.load_persisted_config = false;
    cfg.nt4_config.enabled = false;
    cfg.enumerate_devices_fn = [&]() -> std::vector<CaptureDevice> {
      return {facetime, arducam, continuity};
    };
    cfg.camera_source_factory = make_source_factory(open_mu, opened_ids);

    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    const auto r_rescan = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
    ASSERT_EQ(r_rescan.status, 200);
    const auto st = nlohmann::json::parse(r_rescan.body);
    ASSERT_EQ(st["cameras"].size(), 1u) << st["cameras"].dump();
    EXPECT_EQ(st["cameras"][0]["stable_key"].get<std::string>(), arducam.stable_key);
    EXPECT_EQ(st["cameras"][0]["usb_port"].get<std::string>(), arducam.usb_port);
    EXPECT_EQ(st["cameras"][0]["name"].get<std::string>(), arducam.name);

    {
      std::lock_guard lk(open_mu);
      ASSERT_FALSE(opened_ids.empty());
      for (const auto& id : opened_ids) {
        EXPECT_EQ(id, arducam.id) << "Unexpected camera opened: " << id;
      }
    }
    srv.Stop();
  }

  // 3. Pin by localizedName when camera is unplugged at startup and plugged in
  //    later: reuses the single slot without creating a duplicate or opening siblings.
  {
    std::atomic<bool> arducam_present{false};
    std::mutex open_mu;
    std::vector<std::string> opened_ids;

    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = false;
    cfg.camera_device = arducam.name;
    cfg.width = 640;
    cfg.height = 360;
    cfg.fps = 20.0;
    cfg.field_layout_path = "demo-arena";
    cfg.config_path = tmp_dir / "pinned_late_plug_config.json";
    cfg.record_dir = tmp_dir / "rec3";
    cfg.load_persisted_config = false;
    cfg.nt4_config.enabled = false;
    cfg.enumerate_devices_fn = [&]() -> std::vector<CaptureDevice> {
      std::vector<CaptureDevice> out = {facetime};
      if (arducam_present.load(std::memory_order_acquire)) {
        out.push_back(arducam);
      }
      return out;
    };
    cfg.camera_source_factory = make_source_factory(open_mu, opened_ids);

    VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    // Rescan while still unplugged: FaceTime stays ignored; 1 slot only.
    const auto r0 = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
    ASSERT_EQ(r0.status, 200);
    ASSERT_EQ(nlohmann::json::parse(r0.body)["cameras"].size(), 1u);

    // Plug in Arducam -> single slot attaches without duplicates.
    arducam_present.store(true, std::memory_order_release);
    const auto r1 = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
    ASSERT_EQ(r1.status, 200);
    const auto st1 = nlohmann::json::parse(r1.body);
    ASSERT_EQ(st1["cameras"].size(), 1u) << st1["cameras"].dump();
    EXPECT_NE(st1["cameras"][0]["status"].get<std::string>(), "disconnected");
    EXPECT_EQ(st1["cameras"][0]["device_id"].get<std::string>(), arducam.id);

    {
      std::lock_guard lk(open_mu);
      for (const auto& id : opened_ids) {
        EXPECT_NE(id, facetime.id) << "FaceTime should never be opened";
      }
    }
    srv.Stop();
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     ImuPriorDisabledByDefaultProtectsAgainstBiasedGyroAndTogglesAtRuntime) {
  const auto tmp_root =
      TestTempBaseDir() / "vision_server_imu_toggle_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  // Single-tag layout where a wildly biased IMU heading (+1.2 rad error)
  // would severely corrupt pose estimation if erroneously enabled.
  FieldLayout layout;
  layout.name = "Single Tag IMU Toggle Field";
  layout.length_m = 16.54;
  layout.width_m = 8.07;
  layout.origin_convention = FieldOriginConvention::kBlueWallLegacy;
  {
    const auto R_wpi_at = WpilibTagFromAprilTagFrame();
    const auto T_wpi =
        MakeFieldRobotPose(4.5, 4.0, 3.14159265358979323846, 0.90);
    FieldTag ft;
    ft.id = 1;
    ft.tag_size_m = 0.1651;
    ft.wpi_pose = Pose3d::FromSE3(T_wpi);
    ft.T_field_tag_at.R = gpu_apriltags::mat3_mul(T_wpi.R, R_wpi_at);
    ft.T_field_tag_at.t = T_wpi.t;
    layout.tags.push_back(ft);
    layout.solver_layout.add_tag(1, ft.T_field_tag_at, 0.1651);
  }
  const auto layout_path = tmp_root / "single_tag_layout.json";
  {
    std::ofstream(layout_path) << R"({
      "name": "Single Tag IMU Toggle Field",
      "origin": "blue_wall",
      "field": {"length": 16.54, "width": 8.07},
      "tags": [
        {"ID": 1, "pose": {"translation": {"x": 4.5, "y": 4.0, "z": 0.90}, "rotation": {"quaternion": {"W": 0.0, "X": 0.0, "Y": 0.0, "Z": 1.0}}}}
      ]
    })";
  }

  // Multi-session mock NT4 server that replies to RTT pings and immediately
  // pushes a wildly biased gyro heading (+1.25 rad vs true 0.05 rad).
  constexpr double kTrueYawRad = 0.05;
  constexpr double kBiasedGyroYawRad = 1.25;
  int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(lfd, 0);
  int one = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen), 0);
  const uint16_t nt_port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(lfd, 4), 0);
  {
    const int fl = ::fcntl(lfd, F_GETFL, 0);
    if (fl >= 0) ::fcntl(lfd, F_SETFL, fl | O_NONBLOCK);
  }

  std::atomic<bool> nt_stop{false};
  std::atomic<int> nt_sessions{0};
  std::thread nt_thread;
  struct Cleanup {
    std::atomic<bool>& stop;
    int& fd;
    std::thread& th;
    std::filesystem::path dir;
    ~Cleanup() {
      stop.store(true, std::memory_order_release);
      if (fd >= 0) {
        ::shutdown(fd, SHUT_RDWR);
      }
      if (th.joinable()) th.join();
      if (fd >= 0) {
        ::close(fd);
        fd = -1;
      }
      std::error_code ec;
      std::filesystem::remove_all(dir, ec);
    }
  } guard{nt_stop, lfd, nt_thread, tmp_root};

  nt_thread = std::thread([&]() {
    while (!nt_stop.load(std::memory_order_acquire)) {
      pollfd pfd{.fd = lfd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 20) <= 0) continue;
      const int cfd = ::accept(lfd, nullptr, nullptr);
      if (cfd < 0) continue;
      {
        const int fl = ::fcntl(cfd, F_GETFL, 0);
        if (fl >= 0) ::fcntl(cfd, F_SETFL, fl & ~O_NONBLOCK);
      }
      timeval tv{.tv_sec = 0, .tv_usec = 15000};
      ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

      std::string req;
      char hbuf[1024];
      while (!nt_stop.load(std::memory_order_acquire) &&
             req.find("\r\n\r\n") == std::string::npos) {
        const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
        if (n > 0) req.append(hbuf, static_cast<size_t>(n));
        else if (n == 0) break;
      }
      const auto kpos = req.find("Sec-WebSocket-Key: ");
      if (kpos == std::string::npos) {
        ::close(cfd);
        continue;
      }
      const auto kend = req.find("\r\n", kpos);
      const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
      const std::string resp =
          "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
          "Connection: Upgrade\r\nSec-WebSocket-Accept: " +
          nt4::ComputeWebSocketAcceptKey(key) +
          "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
      ::send(cfd, resp.data(), resp.size(), 0);
      nt_sessions.fetch_add(1, std::memory_order_acq_rel);

      const std::string ann = nlohmann::json::array({{
          {"method", "announce"},
          {"params",
           {{"name", "/vision/gyro_yaw_rad"}, {"id", 42}, {"type", "double"}}},
      }}).dump();
      auto ann_ws = nt4::EncodeWsFrame(
          nt4::WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann.data()),
          ann.size(), false);
      ::send(cfd, ann_ws.data(), ann_ws.size(), 0);

      std::vector<uint8_t> rx;
      int64_t last_gyro_push_ns = 0;
      while (!nt_stop.load(std::memory_order_acquire)) {
        const int64_t now_ns = steady_now_ns();
        if (now_ns - last_gyro_push_ns >= 15'000'000LL) {
          auto df = nt4::EncodeNt4DataFrame(nt4::Nt4BinaryFrame{
              42, now_ns / 1000LL, static_cast<int32_t>(nt4::Nt4TypeId::kDouble),
              kBiasedGyroYawRad});
          auto ws =
              nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, df.data(), df.size(), false);
          ::send(cfd, ws.data(), ws.size(), 0);
          last_gyro_push_ns = now_ns;
        }
        uint8_t buf[4096];
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0) {
          if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
          break;
        }
        rx.insert(rx.end(), buf, buf + n);
        nt4::WsFrame wf;
        while (nt4::TryDecodeWsFrame(rx, wf)) {
          if (wf.opcode == nt4::WsOpcode::kBinary) {
            std::vector<nt4::Nt4BinaryFrame> dfs;
            if (nt4::DecodeNt4DataFrames(wf.payload.data(), wf.payload.size(),
                                         dfs)) {
              for (const auto& df : dfs) {
                if (df.topic_id == -1 &&
                    std::holds_alternative<int64_t>(df.value)) {
                  const int64_t tx_us = std::get<int64_t>(df.value);
                  const int64_t srv_us = steady_now_ns() / 1000LL;
                  auto rmp = nt4::EncodeNt4DataFrame(nt4::Nt4BinaryFrame{
                      -1, srv_us, static_cast<int32_t>(nt4::Nt4TypeId::kInt),
                      tx_us});
                  auto rws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary,
                                                rmp.data(), rmp.size(), false);
                  ::send(cfd, rws.data(), rws.size(), 0);
                }
              }
            }
          }
        }
      }
      ::close(cfd);
    }
  });

  class ManualFrameSource final : public CameraSource {
   public:
    explicit ManualFrameSource(CameraSourceConfig c) : cfg_(std::move(c)) {}
    ~ManualFrameSource() override { Stop(); }
    uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string device_id() const override { return cfg_.device_path; }
    std::string name() const override { return cfg_.name; }
    std::string stable_key() const override { return cfg_.stable_key; }
    std::vector<CameraMode> SupportedModes() const override {
      return {{1280, 720, 30.0, PixelFormat::kGray8}};
    }
    CameraMode CurrentMode() const override {
      return {1280, 720, 30.0, PixelFormat::kGray8};
    }
    bool SetMode(const CameraMode&) override { return true; }
    CameraControls GetControls() const override { return cfg_.controls; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback cb) override {
      std::lock_guard lk(mu_);
      cb_ = std::move(cb);
    }
    void SetConnectionCallback(ConnectionCallback) override {}
    bool Start() override {
      running_.store(true, std::memory_order_release);
      return true;
    }
    void Stop() override { running_.store(false, std::memory_order_release); }
    bool IsRunning() const override {
      return running_.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return running_.load(std::memory_order_acquire);
    }
    void EmitFrame(const Frame& f) {
      FrameCallback cb;
      {
        std::lock_guard lk(mu_);
        cb = cb_;
      }
      if (cb) cb(f);
    }

   private:
    CameraSourceConfig cfg_;
    mutable std::mutex mu_;
    FrameCallback cb_;
    std::atomic<bool> running_{false};
  };

  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      760.0, 760.0, 640.0, 360.0, 1280, 720);
  const auto extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.45, 0.0, 0.0, 0.0);
  const auto cfg_path = tmp_root / "vision_config.json";
  {
    VisionConfig vc;
    vc.field_layout_path = layout_path.string();
    CameraConfigEntry cam;
    cam.stable_key = "imu-toggle-cam1";
    cam.name = "imu-toggle-cam";
    cam.enabled = true;
    cam.requested_mode = CameraMode{1280, 720, 30.0, PixelFormat::kGray8};
    cam.detector.backend = "cpu";
    cam.extrinsics = extrinsics;
    CalibrationRecord rec;
    rec.camera_model = cam_model;
    rec.reproj_error_px = 0.1;
    rec.quality_label = "Good";
    rec.timestamp_iso = CurrentUtcIso8601();
    cam.calibrations["1280x720"] = rec;
    vc.cameras["imu-toggle-cam1"] = cam;
    std::string err;
    ASSERT_TRUE(SaveToFile(cfg_path, vc, &err)) << err;
  }

  std::vector<uint8_t> gray;
  const auto T_robot_true = MakeFieldRobotPose(2.7, 4.0, kTrueYawRad, 0.0);
  ASSERT_EQ(RenderFieldTagsGray8(layout, cam_model, extrinsics, T_robot_true, gray)
                .size(),
            1u);

  ManualFrameSource* raw_src = nullptr;
  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.width = 1280;
  scfg.height = 720;
  scfg.fps = 30.0;
  scfg.field_layout_path = layout_path.string();
  scfg.config_path = cfg_path;
  scfg.record_dir = tmp_root / "rec";
  scfg.load_persisted_config = true;
  scfg.nt4_config.enabled = true;
  scfg.nt4_config.server_host = "127.0.0.1";
  scfg.nt4_config.server_port = nt_port;
  scfg.nt4_config.reconnect_interval_ms = 50;
  scfg.nt4_enabled_override = true;
  scfg.nt4_host_override = true;
  scfg.nt4_port_override = true;
  scfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    CaptureDevice d;
    d.id = "imu-toggle-dev";
    d.stable_key = "imu-toggle-cam1";
    d.name = "imu-toggle-cam";
    return {d};
  };
  scfg.camera_source_factory = [&](const CameraSourceConfig& c) {
    auto s = std::make_unique<ManualFrameSource>(c);
    raw_src = s.get();
    return s;
  };

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  ASSERT_NE(raw_src, nullptr);
  const uint16_t port = srv.bound_port();

  auto wait_for_nt_sync = [&]() {
    for (int i = 0; i < 150; ++i) {
      const auto r = DoHttp(port, "GET", "/api/state");
      if (r.status == 200) {
        const auto j = nlohmann::json::parse(r.body);
        if (j["nt4"]["clock_synced"].get<bool>()) return true;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    return false;
  };
  auto emit_and_wait = [&](uint64_t seq) -> nlohmann::json {
    const int64_t ts = steady_now_ns();
    FrameMetadata meta;
    meta.camera_id = 0;
    meta.sequence_number = seq;
    meta.capture_time_ns = ts;
    meta.raw_timestamp_ns = ts;
    meta.timestamp_kind = TimestampKind::kExposure;
    meta.width = 1280;
    meta.height = 720;
    meta.stride = 1280;
    meta.format = PixelFormat::kGray8;
    raw_src->EmitFrame(Frame::Borrowed(meta, gray.data(), gray.size()));
    for (int i = 0; i < 120; ++i) {
      const auto r = DoHttp(port, "GET", "/api/state");
      if (r.status == 200) {
        const auto st = nlohmann::json::parse(r.body);
        if (!st["cameras"].empty() &&
            st["cameras"][0]["frames_processed"].get<uint64_t>() >= seq) {
          return st;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    return nlohmann::json{};
  };

  ASSERT_TRUE(wait_for_nt_sync());
  std::this_thread::sleep_for(std::chrono::milliseconds(60));

  // 1. Default OFF: biased +1.25 rad gyro MUST be ignored -> pure visual pose
  //    stays accurate to ground truth (2.7, 4.0, 0.05).
  {
    const auto st = emit_and_wait(1);
    ASSERT_TRUE(st.is_object() && !st.empty());
    EXPECT_FALSE(st["nt4"]["use_imu_prior"].get<bool>());
    const auto& pose = st["cameras"][0]["latest_result"]["pose"];
    ASSERT_TRUE(pose["valid"].get<bool>());
    EXPECT_FALSE(pose["used_imu_prior"].get<bool>());
    EXPECT_NEAR(pose["x_m"].get<double>(), 2.7, 0.08);
    EXPECT_NEAR(pose["y_m"].get<double>(), 4.0, 0.08);
    EXPECT_NEAR(pose["yaw_rad"].get<double>(), kTrueYawRad, 0.06);
  }

  // 2. Opt in live via POST /api/nt4 -> server uses IMU heading prior.
  {
    const int prev_sessions = nt_sessions.load(std::memory_order_acquire);
    const auto r = DoHttp(port, "POST", "/api/nt4", R"({"use_imu_prior":true})");
    ASSERT_EQ(r.status, 200) << r.body;
    for (int i = 0; i < 120 && nt_sessions.load(std::memory_order_acquire) <= prev_sessions; ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    ASSERT_TRUE(wait_for_nt_sync());
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    const auto st = emit_and_wait(2);
    ASSERT_TRUE(st.is_object() && !st.empty());
    EXPECT_TRUE(st["nt4"]["use_imu_prior"].get<bool>());
    const auto& pose = st["cameras"][0]["latest_result"]["pose"];
    ASSERT_TRUE(pose["valid"].get<bool>());
    EXPECT_TRUE(pose["used_imu_prior"].get<bool>());
    // Confirm the biased gyro actually pulled the solve away from true yaw
    // when enabled (proving our test's Frame 1 & Frame 3 assertions are real).
    EXPECT_GT(std::abs(pose["yaw_rad"].get<double>() - kTrueYawRad), 0.3);
  }

  // 3. Save with use_imu_prior=true, then disable live via POST /api/nt4 ->
  //    immediately reverts to unbiased visual pose.
  ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
  {
    const auto r = DoHttp(port, "POST", "/api/nt4", R"({"use_imu_prior":false})");
    ASSERT_EQ(r.status, 200) << r.body;
    const auto st = emit_and_wait(3);
    ASSERT_TRUE(st.is_object() && !st.empty());
    EXPECT_FALSE(st["nt4"]["use_imu_prior"].get<bool>());
    const auto& pose = st["cameras"][0]["latest_result"]["pose"];
    ASSERT_TRUE(pose["valid"].get<bool>());
    EXPECT_FALSE(pose["used_imu_prior"].get<bool>());
    EXPECT_NEAR(pose["x_m"].get<double>(), 2.7, 0.08);
    EXPECT_NEAR(pose["y_m"].get<double>(), 4.0, 0.08);
    EXPECT_NEAR(pose["yaw_rad"].get<double>(), kTrueYawRad, 0.06);
  }
  srv.Stop();

  // 4. Restart loading persisted config -> restores saved use_imu_prior=true.
  {
    ServerConfig reload_cfg = scfg;
    reload_cfg.nt4_config.enabled = false;
    reload_cfg.nt4_enabled_override = true;
    reload_cfg.nt4_use_imu_override = false;
    VisionServer srv_reloaded(reload_cfg);
    ASSERT_TRUE(srv_reloaded.Start());
    const auto st =
        nlohmann::json::parse(DoHttp(srv_reloaded.bound_port(), "GET", "/api/state").body);
    EXPECT_TRUE(st["nt4"]["use_imu_prior"].get<bool>());
    srv_reloaded.Stop();
  }

  // 5. Restart with CLI --no-imu override -> overrides persisted true back to false.
  {
    ServerConfig cli_off_cfg = scfg;
    cli_off_cfg.nt4_config.enabled = false;
    cli_off_cfg.nt4_enabled_override = true;
    cli_off_cfg.nt4_config.use_imu_prior = false;
    cli_off_cfg.nt4_use_imu_override = true;
    VisionServer srv_cli_off(cli_off_cfg);
    ASSERT_TRUE(srv_cli_off.Start());
    const auto st =
        nlohmann::json::parse(DoHttp(srv_cli_off.bound_port(), "GET", "/api/state").body);
    EXPECT_FALSE(st["nt4"]["use_imu_prior"].get<bool>());
    EXPECT_EQ(st["robot_transport"].get<std::string>(), "nt4");
    EXPECT_TRUE(st["talos"].is_null());
    srv_cli_off.Stop();
  }
}

TEST(VisionServerTest,
     TalosTransportHooksDirectSimOcclusionImuToggleAndLocalInterfaceHost) {
  const auto tmp_dir =
      TestTempBaseDir() / "vision_server_talos_hooks_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  class RecordingTransport final : public VisionTransportAdapter {
   public:
    std::string name() const override { return "talos"; }
    bool is_connected() const override { return true; }
    void PublishFrame(const FrameResult& result,
                      const CameraTelemetry& status) override {
      std::lock_guard lk(mu_);
      ++frames_published_;
      last_result_ = result;
      last_status_ = status;
    }
    uint64_t frames_published() const {
      std::lock_guard lk(mu_);
      return frames_published_;
    }
    FrameResult last_result() const {
      std::lock_guard lk(mu_);
      return last_result_;
    }

   private:
    mutable std::mutex mu_;
    uint64_t frames_published_{0};
    FrameResult last_result_;
    CameraTelemetry last_status_;
  };

  auto ext_transport = std::make_shared<RecordingTransport>();
  std::atomic<bool> use_imu_prior{false};
  std::atomic<uint64_t> visible_mask{~0ULL};
  std::atomic<double> sim_x_m{2.5};

  SeededCameraConfig cam;
  cam.stable_key = "talos:front_left";
  cam.name = "front_left";
  cam.width = 640;
  cam.height = 360;
  cam.fps = 40.0;
  cam.has_camera_model = true;
  cam.camera_model = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 180.0, 640, 360);
  cam.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.45, 0.0, -5.0, 0.0);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.sim_mode = true;
  cfg.sim_rasterize = false;  // Direct-projection path without pixel rasterization
  cfg.sim_require_external_truth = true;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = tmp_dir / "talos_runtime.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = false;
  cfg.robot_transport = "talos";
  cfg.external_transport = ext_transport;
  cfg.seeded_cameras = {cam};
  cfg.talos_status_fn = [&]() -> nlohmann::json {
    return {
        {"node_name", "vision"},
        {"connected", true},
        {"published_topics", nlohmann::json::array({"/vision/state/front_left"})},
        {"status_topic", "/vision/status"},
        {"detections_topic", "/vision/event/detections"},
        {"frames_published", ext_transport->frames_published()},
        {"last_publish_age_ms", 5},
        {"sim_mode", true},
        {"sim_pose_active", true},
        {"sim_occlusion_active", true},
        {"use_imu_prior", use_imu_prior.load(std::memory_order_acquire)},
        {"imu_yaw_topic", "/drivetrain/state/odometry"},
    };
  };
  cfg.on_talos_imu_toggle = [&](bool enabled, std::string* /*err*/) -> bool {
    use_imu_prior.store(enabled, std::memory_order_release);
    return true;
  };
  cfg.sim_truth_provider = [&](const std::string& /*cam_name*/,
                               int64_t capture_ns) -> SimTruthSample {
    SimTruthSample s;
    s.active = true;
    s.robot_pose = Pose3d::FromSE3(
        MakeFieldRobotPose(sim_x_m.load(std::memory_order_acquire), 4.0, 0.0, 0.0));
    s.visible_tag_mask = visible_mask.load(std::memory_order_acquire);
    s.occlusion_active = true;
    s.truth_time_ns = capture_ns;
    return s;
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Wait for direct-projection frames to reach external_transport and fusion.
  nlohmann::json st;
  for (int i = 0; i < 100; ++i) {
    if (ext_transport->frames_published() >= 2) {
      st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
      if (st["fusion"]["valid"].get<bool>()) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_GE(ext_transport->frames_published(), 2u);
  EXPECT_EQ(st["robot_transport"].get<std::string>(), "talos");
  EXPECT_TRUE(st["nt4"].is_null());
  ASSERT_TRUE(st["talos"].is_object());
  EXPECT_EQ(st["talos"]["node_name"].get<std::string>(), "vision");
  EXPECT_TRUE(st["talos"]["connected"].get<bool>());
  EXPECT_TRUE(st["talos"]["sim_pose_active"].get<bool>());
  EXPECT_TRUE(st["talos"]["sim_occlusion_active"].get<bool>());
  EXPECT_FALSE(st["talos"]["use_imu_prior"].get<bool>());
  EXPECT_TRUE(st["fusion"]["valid"].get<bool>());
  EXPECT_NEAR(st["fusion"]["pose_2d"]["x_m"].get<double>(), 2.5, 0.05);
  EXPECT_EQ(st["cameras"][0]["name"].get<std::string>(), "front_left");
  EXPECT_EQ(st["cameras"][0]["active_backend"].get<std::string>(), "sim-direct");

  // Occlusion mask == 0 suppresses all tags on direct-projection path.
  visible_mask.store(0ULL, std::memory_order_release);
  const uint64_t before_occ = ext_transport->frames_published();
  bool saw_occluded = false;
  for (int i = 0; i < 60; ++i) {
    if (ext_transport->frames_published() >= before_occ + 2 &&
        ext_transport->last_result().tags.empty() &&
        !ext_transport->last_result().pose.valid) {
      saw_occluded = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(saw_occluded);

  // POST /api/talos toggles IMU prior, rejects malformed input, and respects Match Lock.
  const auto r_on =
      DoHttp(port, "POST", "/api/talos", R"({"use_imu_prior":true})");
  ASSERT_EQ(r_on.status, 200) << r_on.body;
  EXPECT_TRUE(nlohmann::json::parse(r_on.body)["talos"]["use_imu_prior"].get<bool>());
  EXPECT_TRUE(use_imu_prior.load(std::memory_order_acquire));

  EXPECT_EQ(DoHttp(port, "POST", "/api/talos", R"({"use_imu_prior":"yes"})").status,
            400);
  EXPECT_EQ(DoHttp(port, "POST", "/api/nt4", R"({"enabled":true})").status, 400);

  // Match Lock blocks POST /api/talos with 423 Locked.
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})").status,
      200);
  EXPECT_EQ(DoHttp(port, "POST", "/api/talos", R"({"use_imu_prior":false})").status,
            423);
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})").status,
      200);
  ASSERT_EQ(DoHttp(port, "POST", "/api/talos", R"({"use_imu_prior":false})").status,
            200);
  EXPECT_FALSE(use_imu_prior.load(std::memory_order_acquire));

  // Verify local non-loopback host interface IPs (e.g. Tailscale 100.x.y.z) pass
  // IsAllowedHostHeader and IsSameOrigin while arbitrary remote IPs are blocked.
  EXPECT_FALSE(IsAllowedHostHeader("203.0.113.99:5806"));
  EXPECT_TRUE(IsSameOrigin("http://100.105.58.37:5806", "100.105.58.37:5806"));
  EXPECT_FALSE(IsSameOrigin("http://evil.example:5806", "100.105.58.37:5806"));

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     OverviewFourCameraVis2StreamsAllFourWithoutEvictionOrStarvation) {
  const auto tmp_dir =
      TestTempBaseDir() / "vision_server_overview_4cam_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.sim_mode = true;
  cfg.sim_rasterize = false;
  cfg.demo_camera_count = 4;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 30.0;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = tmp_dir / "overview_4cam.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Open a raw WS client on /ws and set view="overview".
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(fd, 0);
  timeval tv{.tv_sec = 0, .tv_usec = 100000};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);

  const std::string upg =
      "GET /ws HTTP/1.1\r\nHost: 127.0.0.1:" + std::to_string(port) +
      "\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
      "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
      "Sec-WebSocket-Version: 13\r\n\r\n";
  ASSERT_EQ(::send(fd, upg.data(), upg.size(), 0),
            static_cast<ssize_t>(upg.size()));
  std::vector<uint8_t> rx;
  char hbuf[4096];
  while (true) {
    const ssize_t n = ::recv(fd, hbuf, sizeof(hbuf), 0);
    ASSERT_GT(n, 0);
    rx.insert(rx.end(), hbuf, hbuf + n);
    std::string_view sv(reinterpret_cast<const char*>(rx.data()), rx.size());
    const auto pos = sv.find("\r\n\r\n");
    if (pos != std::string_view::npos) {
      rx.erase(rx.begin(), rx.begin() + static_cast<std::ptrdiff_t>(pos + 4));
      break;
    }
  }

  const std::string view_cmd = R"({"view":"overview"})";
  auto ws_cmd = nt4::EncodeWsFrame(
      nt4::WsOpcode::kText, reinterpret_cast<const uint8_t*>(view_cmd.data()),
      view_cmd.size(), /*masked=*/true);
  ASSERT_EQ(::send(fd, ws_cmd.data(), ws_cmd.size(), 0),
            static_cast<ssize_t>(ws_cmd.size()));

  std::map<std::string, int> cam_frame_counts;
  std::map<std::string, int64_t> cam_last_rx_ns;
  std::map<std::string, int64_t> cam_max_gap_ns;
  const int64_t deadline_ns = steady_now_ns() + 900LL * vision::kNsPerMs;
  while (steady_now_ns() < deadline_ns) {
    const ssize_t n = ::recv(fd, hbuf, sizeof(hbuf), 0);
    if (n > 0) {
      rx.insert(rx.end(), hbuf, hbuf + n);
      nt4::WsFrame wf;
      while (nt4::TryDecodeWsFrame(rx, wf)) {
        if (wf.opcode == nt4::WsOpcode::kBinary && wf.payload.size() >= 24 &&
            std::memcmp(wf.payload.data(), "VIS2", 4) == 0) {
          uint32_t meta_len = 0;
          std::memcpy(&meta_len, wf.payload.data() + 16, 4);
          if (24u + meta_len <= wf.payload.size()) {
            const auto mj = nlohmann::json::parse(
                wf.payload.begin() + 24, wf.payload.begin() + 24 + meta_len);
            const std::string key = mj.value("stable_key", "");
            if (!key.empty()) {
              const int64_t now_ns = steady_now_ns();
              if (auto it = cam_last_rx_ns.find(key);
                  it != cam_last_rx_ns.end()) {
                cam_max_gap_ns[key] =
                    std::max(cam_max_gap_ns[key], now_ns - it->second);
              }
              cam_last_rx_ns[key] = now_ns;
              ++cam_frame_counts[key];
            }
          }
        }
      }
    }
  }
  ::close(fd);
  srv.Stop();
  std::filesystem::remove_all(tmp_dir);

  // All 4 cameras must receive responsive Overview thumbnails (~10 Hz) with
  // zero eviction/starvation (previously 1 of 4 cameras dropped every tick ->
  // 800 ms gaps and <= 1 frame per 800 ms).
  ASSERT_EQ(cam_frame_counts.size(), 4u);
  for (const auto& [key, count] : cam_frame_counts) {
    EXPECT_GE(count, 4) << "camera " << key << " starved on Overview";
    EXPECT_LT(cam_max_gap_ns[key], 450LL * vision::kNsPerMs)
        << "camera " << key << " had excessive gap "
        << (cam_max_gap_ns[key] / vision::kNsPerMs) << " ms";
  }
}

struct TestZipEntry {
  std::string name;
  std::string data;
  // Unix mode shifted into upper 16 bits of external_attr (e.g. 0100644,
  // 0040755, 0120777 for symlink).
  uint32_t unix_mode{0100644u};
};

uint32_t ComputeTestCrc32(std::span<const uint8_t> data) noexcept {
  constexpr uint32_t kCrc32Poly = 0xEDB88320u;
  uint32_t crc = 0xFFFFFFFFu;
  for (uint8_t b : data) {
    crc ^= b;
    for (int i = 0; i < 8; ++i) {
      crc = (crc & 1u) ? ((crc >> 1) ^ kCrc32Poly) : (crc >> 1);
    }
  }
  return ~crc;
}

void AppendLe16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
}

void AppendLe32(std::vector<uint8_t>& out, uint32_t v) {
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFu));
  out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFu));
}

std::vector<uint8_t> BuildTestZipBytes(const std::vector<TestZipEntry>& entries) {
  std::vector<uint8_t> out;
  struct CentralEntry {
    std::string name;
    uint32_t crc32{0};
    uint32_t size{0};
    uint32_t local_offset{0};
    uint32_t external_attr{0};
  };
  std::vector<CentralEntry> central;
  central.reserve(entries.size());

  for (const auto& e : entries) {
    const auto* bytes = reinterpret_cast<const uint8_t*>(e.data.data());
    const uint32_t sz = static_cast<uint32_t>(e.data.size());
    const uint32_t crc = ComputeTestCrc32(std::span<const uint8_t>(bytes, sz));
    const uint32_t local_off = static_cast<uint32_t>(out.size());
    AppendLe32(out, 0x04034b50u);  // Local file header signature
    AppendLe16(out, 20u);          // Version needed (2.0)
    AppendLe16(out, 0u);           // General purpose bit flag
    AppendLe16(out, 0u);           // Compression method (0 = store)
    AppendLe16(out, 0u);           // Mod time
    AppendLe16(out, 0x5421u);      // Mod date
    AppendLe32(out, crc);
    AppendLe32(out, sz);
    AppendLe32(out, sz);
    AppendLe16(out, static_cast<uint16_t>(e.name.size()));
    AppendLe16(out, 0u);  // Extra field length
    out.insert(out.end(), e.name.begin(), e.name.end());
    out.insert(out.end(), bytes, bytes + sz);

    central.push_back(CentralEntry{
        .name = e.name,
        .crc32 = crc,
        .size = sz,
        .local_offset = local_off,
        .external_attr = (e.unix_mode << 16),
    });
  }

  const uint32_t cd_offset = static_cast<uint32_t>(out.size());
  for (const auto& c : central) {
    AppendLe32(out, 0x02014b50u);       // Central directory signature
    AppendLe16(out, (3u << 8) | 20u);   // Version made by: Unix (3), 2.0
    AppendLe16(out, 20u);               // Version needed
    AppendLe16(out, 0u);                // Flags
    AppendLe16(out, 0u);                // Compression method (store)
    AppendLe16(out, 0u);                // Mod time
    AppendLe16(out, 0x5421u);           // Mod date
    AppendLe32(out, c.crc32);
    AppendLe32(out, c.size);
    AppendLe32(out, c.size);
    AppendLe16(out, static_cast<uint16_t>(c.name.size()));
    AppendLe16(out, 0u);  // Extra length
    AppendLe16(out, 0u);  // Comment length
    AppendLe16(out, 0u);  // Disk number start
    AppendLe16(out, 0u);  // Internal attrs
    AppendLe32(out, c.external_attr);
    AppendLe32(out, c.local_offset);
    out.insert(out.end(), c.name.begin(), c.name.end());
  }
  const uint32_t cd_size = static_cast<uint32_t>(out.size()) - cd_offset;

  AppendLe32(out, 0x06054b50u);  // EOCD signature
  AppendLe16(out, 0u);           // Disk number
  AppendLe16(out, 0u);           // Start disk
  AppendLe16(out, static_cast<uint16_t>(central.size()));
  AppendLe16(out, static_cast<uint16_t>(central.size()));
  AppendLe32(out, cd_size);
  AppendLe32(out, cd_offset);
  AppendLe16(out, 0u);  // Comment length
  return out;
}

TEST(ModelStoreTest, ListsSingleFilesAndBundlesAndSkipsHiddenAndSymlinks) {
  const auto tmp_dir =
      TestTempBaseDir() / "theia_model_store_list_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  // Missing directory returns empty without throwing.
  EXPECT_TRUE(ListModelsInDirectory(tmp_dir / "nonexistent").empty());

  // Valid single files (.mlmodel, .onnx).
  { std::ofstream(tmp_dir / "detector.onnx") << "12345"; }
  { std::ofstream(tmp_dir / "classifier.mlmodel") << "abcdef"; }
  // Valid bundle directories (.mlpackage, .mlmodelc).
  std::filesystem::create_directories(tmp_dir / "yolo.mlpackage" / "Data");
  { std::ofstream(tmp_dir / "yolo.mlpackage" / "Manifest.json") << "{}"; }
  { std::ofstream(tmp_dir / "yolo.mlpackage" / "Data" / "weights.bin") << "0123456789"; }
  std::filesystem::create_directories(tmp_dir / "depth.mlmodelc");
  { std::ofstream(tmp_dir / "depth.mlmodelc" / "coremldata.bin") << "abcd"; }
  // Ignored entries: hidden dotfile, unsupported extension, top-level symlink.
  { std::ofstream(tmp_dir / ".hidden.onnx") << "secret"; }
  { std::ofstream(tmp_dir / "notes.txt") << "ignored"; }
  std::error_code ec;
  std::filesystem::create_symlink(tmp_dir / "detector.onnx",
                                  tmp_dir / "symlinked.onnx", ec);

  const auto models = ListModelsInDirectory(tmp_dir);
  ASSERT_EQ(models.size(), 4u);

  EXPECT_EQ(models[0].name, "classifier.mlmodel");
  EXPECT_EQ(models[0].path, "classifier.mlmodel");
  EXPECT_EQ(models[0].runtime, "coreml");
  EXPECT_EQ(models[0].format, "mlmodel");
  EXPECT_EQ(models[0].size_bytes, 6u);
  EXPECT_FALSE(models[0].modified_iso.empty());

  EXPECT_EQ(models[1].name, "depth.mlmodelc");
  EXPECT_EQ(models[1].runtime, "coreml");
  EXPECT_EQ(models[1].format, "mlmodelc");
  EXPECT_EQ(models[1].size_bytes, 4u);

  EXPECT_EQ(models[2].name, "detector.onnx");
  EXPECT_EQ(models[2].runtime, "onnx");
  EXPECT_EQ(models[2].format, "onnx");
  EXPECT_EQ(models[2].size_bytes, 5u);

  EXPECT_EQ(models[3].name, "yolo.mlpackage");
  EXPECT_EQ(models[3].runtime, "coreml");
  EXPECT_EQ(models[3].format, "mlpackage");
  EXPECT_EQ(models[3].size_bytes, 12u);

  std::filesystem::remove_all(tmp_dir);
}

TEST(ModelStoreTest, SaveUploadedModelHandlesSingleFilesBundlesAndRejectsUnsafeInputs) {
  const auto tmp_dir =
      TestTempBaseDir() / "theia_model_store_save_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  const std::vector<uint8_t> dummy_bytes = {'O', 'N', 'N', 'X', 1, 2, 3, 4};

  // Valid single-file upload and atomic overwrite.
  auto r1 = SaveUploadedModel(tmp_dir, "gamepiece.onnx", dummy_bytes);
  ASSERT_EQ(r1.status, ModelUploadStatus::kOk) << r1.error;
  EXPECT_EQ(r1.model.name, "gamepiece.onnx");
  EXPECT_EQ(r1.model.runtime, "onnx");
  EXPECT_EQ(r1.model.format, "onnx");
  EXPECT_EQ(r1.model.size_bytes, dummy_bytes.size());

  const std::vector<uint8_t> updated_bytes = {'O', 'N', 'N', 'X', 9, 9};
  auto r1_overwrite =
      SaveUploadedModel(tmp_dir, "gamepiece.onnx", updated_bytes);
  ASSERT_EQ(r1_overwrite.status, ModelUploadStatus::kOk) << r1_overwrite.error;
  EXPECT_EQ(r1_overwrite.model.size_bytes, updated_bytes.size());

  // Valid .mlpackage.zip (Finder-style with __MACOSX metadata) + overwrite.
  const auto pkg_zip = BuildTestZipBytes({
      {.name = "yolov8n.mlpackage/", .data = "", .unix_mode = 0040755u},
      {.name = "yolov8n.mlpackage/Manifest.json", .data = R"({"v":1})"},
      {.name = "yolov8n.mlpackage/Data/", .data = "", .unix_mode = 0040755u},
      {.name = "yolov8n.mlpackage/Data/weights.bin", .data = "12345678"},
      {.name = "__MACOSX/", .data = "", .unix_mode = 0040755u},
      {.name = "__MACOSX/._Manifest.json", .data = "junk"},
  });
  auto r_pkg = SaveUploadedModel(tmp_dir, "yolov8n.mlpackage.zip", pkg_zip);
  ASSERT_EQ(r_pkg.status, ModelUploadStatus::kOk) << r_pkg.error;
  EXPECT_EQ(r_pkg.model.name, "yolov8n.mlpackage");
  EXPECT_EQ(r_pkg.model.runtime, "coreml");
  EXPECT_EQ(r_pkg.model.format, "mlpackage");
  EXPECT_EQ(r_pkg.model.size_bytes, 15u);  // 7 + 8, excluding __MACOSX
  EXPECT_TRUE(std::filesystem::is_regular_file(
      tmp_dir / "yolov8n.mlpackage" / "Manifest.json"));
  EXPECT_FALSE(std::filesystem::exists(tmp_dir / "yolov8n.mlpackage" / "__MACOSX"));

  // Valid flat .mlmodelc.zip (entries directly at root) + atomic bundle replace.
  const auto flat_zip = BuildTestZipBytes({
      {.name = "coremldata.bin", .data = "abcd"},
      {.name = "model.espresso.net", .data = "{}"},
  });
  auto r_flat = SaveUploadedModel(tmp_dir, "depth.mlmodelc.zip", flat_zip);
  ASSERT_EQ(r_flat.status, ModelUploadStatus::kOk) << r_flat.error;
  EXPECT_EQ(r_flat.model.name, "depth.mlmodelc");
  EXPECT_EQ(r_flat.model.format, "mlmodelc");
  EXPECT_EQ(r_flat.model.size_bytes, 6u);
  EXPECT_TRUE(std::filesystem::is_regular_file(
      tmp_dir / "depth.mlmodelc" / "coremldata.bin"));

  // Re-uploading same .mlmodelc.zip replaces directory cleanly.
  const auto flat_zip_v2 = BuildTestZipBytes({
      {.name = "coremldata.bin", .data = "abcdefghij"},
  });
  auto r_flat_v2 =
      SaveUploadedModel(tmp_dir, "depth.mlmodelc.zip", flat_zip_v2);
  ASSERT_EQ(r_flat_v2.status, ModelUploadStatus::kOk) << r_flat_v2.error;
  EXPECT_EQ(r_flat_v2.model.size_bytes, 10u);
  EXPECT_FALSE(std::filesystem::exists(
      tmp_dir / "depth.mlmodelc" / "model.espresso.net"));

  // Reject empty payload and unsafe filenames / bad extensions.
  EXPECT_EQ(SaveUploadedModel(tmp_dir, "empty.onnx", {}).status,
            ModelUploadStatus::kInvalidRequest);
  for (std::string_view bad_name : {
           std::string_view(""),
           std::string_view("../escape.onnx"),
           std::string_view("sub/model.onnx"),
           std::string_view("sub\\model.onnx"),
           std::string_view("a..b.onnx"),
           std::string_view(".hidden.onnx"),
           std::string_view("bad\nname.onnx"),
           std::string_view("notes.txt"),
           std::string_view("archive.zip"),
           std::string_view("raw.mlpackage"),
       }) {
    auto res = SaveUploadedModel(tmp_dir, bad_name, dummy_bytes);
    EXPECT_EQ(res.status, ModelUploadStatus::kInvalidRequest)
        << "Expected rejection for filename: " << bad_name;
  }

  // Reject malicious zip archives: zip-slip '..', absolute path, symlink,
  // backslash separator, corrupt bytes.
  const auto zip_slip = BuildTestZipBytes({
      {.name = "../escaped.txt", .data = "evil"},
  });
  EXPECT_EQ(SaveUploadedModel(tmp_dir, "evil1.mlpackage.zip", zip_slip).status,
            ModelUploadStatus::kInvalidRequest);
  EXPECT_FALSE(std::filesystem::exists(tmp_dir.parent_path() / "escaped.txt"));

  const auto zip_abs = BuildTestZipBytes({
      {.name = "/tmp/escaped_abs.txt", .data = "evil"},
  });
  EXPECT_EQ(SaveUploadedModel(tmp_dir, "evil2.mlpackage.zip", zip_abs).status,
            ModelUploadStatus::kInvalidRequest);

  const auto zip_symlink = BuildTestZipBytes({
      {.name = "evil.mlpackage/Manifest.json", .data = "{}"},
      {.name = "evil.mlpackage/link",
       .data = "/etc/passwd",
       .unix_mode = 0120777u},
  });
  EXPECT_EQ(
      SaveUploadedModel(tmp_dir, "evil3.mlpackage.zip", zip_symlink).status,
      ModelUploadStatus::kInvalidRequest);
  EXPECT_FALSE(std::filesystem::exists(tmp_dir / "evil3.mlpackage"));

  const auto zip_backslash = BuildTestZipBytes({
      {.name = "evil\\..\\escape.txt", .data = "evil"},
  });
  EXPECT_EQ(
      SaveUploadedModel(tmp_dir, "evil4.mlpackage.zip", zip_backslash).status,
      ModelUploadStatus::kInvalidRequest);

  EXPECT_EQ(SaveUploadedModel(tmp_dir, "corrupt.mlpackage.zip", dummy_bytes)
                .status,
            ModelUploadStatus::kInvalidRequest);

  // Aborting inside commit_gate (simulating Match Lock toggled mid-upload)
  // leaves existing files untouched and cleans up all staged temp artifacts.
  auto abort_single = SaveUploadedModel(
      tmp_dir, "aborted.onnx", dummy_bytes,
      [](std::function<bool()> /*commit_fn*/) { return false; });
  EXPECT_EQ(abort_single.status, ModelUploadStatus::kAborted);
  EXPECT_FALSE(std::filesystem::exists(tmp_dir / "aborted.onnx"));

  auto abort_bundle = SaveUploadedModel(
      tmp_dir, "aborted.mlpackage.zip", pkg_zip,
      [](std::function<bool()> /*commit_fn*/) { return false; });
  EXPECT_EQ(abort_bundle.status, ModelUploadStatus::kAborted);
  EXPECT_FALSE(std::filesystem::exists(tmp_dir / "aborted.mlpackage"));

  for (const auto& entry : std::filesystem::directory_iterator(tmp_dir)) {
    EXPECT_FALSE(entry.path().filename().string().starts_with('.'))
        << "Leaked staged artifact: " << entry.path();
  }

  std::filesystem::remove_all(tmp_dir);
}

HttpResponse DoBinaryPost(uint16_t port,
                          const std::string& path,
                          std::span<const uint8_t> body,
                          const std::string& extra_headers = "",
                          std::optional<size_t> declared_content_length =
                              std::nullopt) {
  HttpResponse res;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return res;
  timeval tv{.tv_sec = 5, .tv_usec = 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return res;
  }

  const size_t content_len = declared_content_length.value_or(body.size());
  std::string hdr = "POST " + path +
                    " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n"
                    "Content-Type: application/octet-stream\r\n"
                    "Content-Length: " +
                    std::to_string(content_len) + "\r\n" + extra_headers +
                    "\r\n";
  auto send_all = [&](const uint8_t* ptr, size_t len) -> bool {
    size_t sent = 0;
    while (sent < len) {
      const ssize_t n = ::send(fd, ptr + sent, len - sent, 0);
      if (n > 0) {
        sent += static_cast<size_t>(n);
        continue;
      }
      if (n < 0 && errno == EINTR) continue;
      return false;
    }
    return true;
  };
  if (!send_all(reinterpret_cast<const uint8_t*>(hdr.data()), hdr.size())) {
    ::close(fd);
    return res;
  }
  if (!body.empty()) {
    (void)send_all(body.data(), body.size());
  }

  std::string raw;
  char buf[8192];
  for (;;) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n > 0) {
      raw.append(buf, static_cast<size_t>(n));
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    break;
  }
  ::close(fd);

  const auto sep = raw.find("\r\n\r\n");
  if (sep == std::string::npos) return res;
  res.headers = raw.substr(0, sep);
  res.body = raw.substr(sep + 4);
  const auto sp1 = res.headers.find(' ');
  if (sp1 != std::string::npos) {
    try {
      res.status = std::stoi(res.headers.substr(sp1 + 1, 3));
    } catch (...) {
    }
  }
  return res;
}

TEST(VisionServerTest, ModelsApiUploadSecurityAndStateCapabilities) {
  const auto tmp_dir =
      TestTempBaseDir() / "theia_models_api_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto models_dir = tmp_dir / "custom_models";

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = models_dir;
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  EXPECT_EQ(srv.models_dir(), models_dir);
  EXPECT_EQ(vision::GetDefaultModelsDirectory(), models_dir);

  // GET /api/models returns capabilities schema and empty model list.
  auto models_resp = DoHttp(port, "GET", "/api/models");
  ASSERT_EQ(models_resp.status, 200) << models_resp.body;
  auto models_json = nlohmann::json::parse(models_resp.body);
  EXPECT_EQ(models_json["models_dir"], models_dir.string());
  ASSERT_TRUE(models_json["runtimes"].is_array());
  EXPECT_GE(models_json["runtimes"].size(), 2u);
  EXPECT_EQ(models_json["compute_units"],
            nlohmann::json::array(
                {"all", "cpu_and_ne", "cpu_and_gpu", "cpu_only"}));
  ASSERT_TRUE(models_json["models"].is_array());
  EXPECT_TRUE(models_json["models"].empty());

  // GET /api/state includes identical ml_capabilities block.
  auto state_resp = DoHttp(port, "GET", "/api/state");
  ASSERT_EQ(state_resp.status, 200);
  auto state_json = nlohmann::json::parse(state_resp.body);
  ASSERT_TRUE(state_json.contains("ml_capabilities"));
  EXPECT_EQ(state_json["ml_capabilities"]["models_dir"], models_dir.string());
  EXPECT_EQ(state_json["ml_capabilities"]["compute_units"],
            models_json["compute_units"]);

  // Valid single-file upload (.onnx).
  const std::vector<uint8_t> onnx_bytes = {'O', 'N', 'N', 'X', 0x10, 0x20};
  auto up_ok = DoBinaryPost(port, "/api/models/upload?filename=coral.onnx",
                            onnx_bytes);
  ASSERT_EQ(up_ok.status, 200) << up_ok.body;
  auto up_json = nlohmann::json::parse(up_ok.body);
  EXPECT_EQ(up_json["model"]["name"], "coral.onnx");
  EXPECT_EQ(up_json["model"]["runtime"], "onnx");
  EXPECT_EQ(up_json["model"]["format"], "onnx");
  EXPECT_EQ(up_json["model"]["size_bytes"], onnx_bytes.size());
  ASSERT_EQ(up_json["models"].size(), 1u);

  // Valid zipped CoreML bundle upload (.mlpackage.zip).
  const auto pkg_zip = BuildTestZipBytes({
      {.name = "algae.mlpackage/", .data = "", .unix_mode = 0040755u},
      {.name = "algae.mlpackage/Manifest.json", .data = R"({"v":1})"},
  });
  auto up_zip = DoBinaryPost(
      port, "/api/models/upload?filename=algae.mlpackage.zip", pkg_zip);
  ASSERT_EQ(up_zip.status, 200) << up_zip.body;
  auto up_zip_json = nlohmann::json::parse(up_zip.body);
  EXPECT_EQ(up_zip_json["model"]["name"], "algae.mlpackage");
  EXPECT_EQ(up_zip_json["model"]["runtime"], "coreml");
  EXPECT_EQ(up_zip_json["model"]["format"], "mlpackage");
  EXPECT_EQ(up_zip_json["models"].size(), 2u);

  // Upload > 2 MiB (normal JSON body limit) succeeds on /api/models/upload,
  // while > 256 MiB fails with 413 and normal routes still cap at 2 MiB.
  constexpr size_t kLargeUploadBytes = 2u * 1024u * 1024u + 65536u;
  const std::vector<uint8_t> large_onnx(kLargeUploadBytes, 0x42u);
  auto up_large = DoBinaryPost(port, "/api/models/upload?filename=large.onnx",
                               large_onnx);
  ASSERT_EQ(up_large.status, 200) << up_large.body;
  EXPECT_EQ(nlohmann::json::parse(up_large.body)["model"]["size_bytes"],
            kLargeUploadBytes);

  auto up_too_large = DoBinaryPost(
      port, "/api/models/upload?filename=huge.onnx", {}, "",
      kMaxModelUploadBytes + 1u);
  EXPECT_EQ(up_too_large.status, 413);

  auto normal_too_large =
      DoBinaryPost(port, "/api/fusion", {}, "", 3u * 1024u * 1024u);
  EXPECT_EQ(normal_too_large.status, 413);

  // Traversal, unsupported extensions, missing filename, zip-slip, symlink -> 400.
  EXPECT_EQ(DoBinaryPost(port, "/api/models/upload", onnx_bytes).status, 400);
  EXPECT_EQ(
      DoBinaryPost(port, "/api/models/upload?filename=..%2Fevil.onnx",
                   onnx_bytes)
          .status,
      400);
  EXPECT_EQ(
      DoBinaryPost(port, "/api/models/upload?filename=.hidden.onnx", onnx_bytes)
          .status,
      400);
  EXPECT_EQ(
      DoBinaryPost(port, "/api/models/upload?filename=readme.txt", onnx_bytes)
          .status,
      400);
  const auto evil_zip = BuildTestZipBytes({
      {.name = "../escape.txt", .data = "nope"},
  });
  EXPECT_EQ(DoBinaryPost(port, "/api/models/upload?filename=bad.mlpackage.zip",
                         evil_zip)
                .status,
            400);

  // Cross-origin upload rejected with 403.
  EXPECT_EQ(DoBinaryPost(port, "/api/models/upload?filename=xorigin.onnx",
                         onnx_bytes, "Origin: https://evil.example\r\n")
                .status,
            403);
  EXPECT_FALSE(std::filesystem::exists(models_dir / "xorigin.onnx"));

  // Match Lock blocks uploads with 423.
  auto lock_resp =
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})");
  ASSERT_EQ(lock_resp.status, 200);
  auto up_locked = DoBinaryPost(
      port, "/api/models/upload?filename=blocked.onnx", onnx_bytes);
  EXPECT_EQ(up_locked.status, 423);
  EXPECT_FALSE(std::filesystem::exists(models_dir / "blocked.onnx"));

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

class FormatTrackingFakeCameraSource final : public CameraSource {
 public:
  explicit FormatTrackingFakeCameraSource(
      const CameraSourceConfig& cfg,
      std::shared_ptr<std::mutex> log_mu,
      std::shared_ptr<std::vector<PixelFormat>> format_log)
      : cfg_(cfg),
        mode_(CameraMode{cfg.width, cfg.height, cfg.fps, cfg.format}),
        controls_(cfg.controls),
        log_mu_(std::move(log_mu)),
        format_log_(std::move(format_log)) {
    std::lock_guard lk(*log_mu_);
    format_log_->push_back(cfg.format);
  }

  ~FormatTrackingFakeCameraSource() override { Stop(); }

  bool Start() override {
    if (running_.exchange(true)) return true;
    connected_.store(true);
    worker_ = std::thread([this]() { Run(); });
    return true;
  }

  void Stop() override {
    if (!running_.exchange(false)) return;
    if (worker_.joinable()) worker_.join();
    connected_.store(false);
  }

  bool IsRunning() const override { return running_.load(); }
  bool IsConnected() const override { return connected_.load(); }
  uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string name() const override { return cfg_.name; }
  std::string device_id() const override { return cfg_.device_path; }
  std::string stable_key() const override { return cfg_.stable_key; }
  std::string usb_port() const override { return cfg_.usb_port; }

  CameraMode CurrentMode() const override {
    std::lock_guard lk(mu_);
    return mode_;
  }
  CameraMode RequestedMode() const override {
    std::lock_guard lk(mu_);
    return mode_;
  }
  CameraMode NegotiatedMode() const override {
    std::lock_guard lk(mu_);
    return mode_;
  }
  bool SetMode(const CameraMode& mode) override {
    {
      std::lock_guard lk(mu_);
      mode_ = mode;
    }
    {
      std::lock_guard lk(*log_mu_);
      format_log_->push_back(mode.format);
    }
    return true;
  }
  std::vector<CameraMode> SupportedModes() const override {
    std::lock_guard lk(mu_);
    return {
        CameraMode{mode_.width, mode_.height, mode_.fps, PixelFormat::kGray8},
        CameraMode{mode_.width, mode_.height, mode_.fps, PixelFormat::kBgra8},
    };
  }
  ControlCapabilities GetControlCapabilities() const override {
    return ControlCapabilities{
        .manual_exposure_supported = true,
        .manual_gain_supported = true,
        .min_exposure_ms = 0.5,
        .max_exposure_ms = 50.0,
        .min_gain = 0.0,
        .max_gain = 20.0,
    };
  }
  ControlReadback GetActualControls() const override {
    std::lock_guard lk(mu_);
    return ControlReadback{
        .requested = controls_,
        .actual = controls_,
        .exposure_mismatch = false,
        .gain_mismatch = false,
    };
  }
  CameraControls GetControls() const override {
    std::lock_guard lk(mu_);
    return controls_;
  }
  bool SetControls(const CameraControls& controls) override {
    std::lock_guard lk(mu_);
    controls_ = controls;
    return true;
  }
  void SetFrameCallback(FrameCallback cb) override {
    std::lock_guard lk(cb_mu_);
    cb_ = std::move(cb);
  }
  void SetConnectionCallback(ConnectionCallback cb) override {
    std::lock_guard lk(cb_mu_);
    conn_cb_ = std::move(cb);
  }

 private:
  void Run() {
    uint64_t seq = 1;
    while (running_.load()) {
      CameraMode cur;
      {
        std::lock_guard lk(mu_);
        cur = mode_;
      }
      const uint32_t bpp = (cur.format == PixelFormat::kBgra8) ? 4u : 1u;
      const uint32_t stride = cur.width * bpp;
      auto pixels = std::make_shared<std::vector<uint8_t>>(
          static_cast<size_t>(stride) * cur.height, 128u);
      const int64_t now = steady_now_ns();
      Frame frame(cfg_.camera_id, /*session_id=*/1u, seq++, now, cur.width,
                  cur.height, stride, cur.format, std::move(pixels));
      FrameCallback cb;
      {
        std::lock_guard lk(cb_mu_);
        cb = cb_;
      }
      if (cb) cb(std::move(frame));
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
  }

  CameraSourceConfig cfg_;
  mutable std::mutex mu_;
  CameraMode mode_;
  CameraControls controls_;
  mutable std::mutex cb_mu_;
  FrameCallback cb_;
  ConnectionCallback conn_cb_;
  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  std::thread worker_;
  std::shared_ptr<std::mutex> log_mu_;
  std::shared_ptr<std::vector<PixelFormat>> format_log_;
};

TEST(VisionServerTest,
     NonAprilTagLiveCameraIsHealthyWithoutExtrinsicsAndUpgradesColorCapture) {
  const auto tmp_dir =
      TestTempBaseDir() / "theia_live_ml_color_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  auto log_mu = std::make_shared<std::mutex>();
  auto format_log = std::make_shared<std::vector<PixelFormat>>();

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 20.0;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = tmp_dir / "models";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;
  cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    return {CaptureDevice{
        .id = "live-cam-1",
        .name = "ml-intake",
        .stable_key = "usb-port-ml",
        .usb_port = "usb-port-ml",
    }};
  };
  cfg.camera_source_factory =
      [log_mu, format_log](
          const CameraSourceConfig& scfg) -> std::unique_ptr<CameraSource> {
    return std::make_unique<FormatTrackingFakeCameraSource>(scfg, log_mu,
                                                            format_log);
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Live camera starts with default AprilTag-only stage -> Gray8 capture,
  // pose_capable=true, degraded due to missing extrinsics/calibration.
  {
    std::lock_guard lk(*log_mu);
    ASSERT_FALSE(format_log->empty());
    EXPECT_EQ(format_log->back(), PixelFormat::kGray8);
  }

  // Reconfigure to ML-only stub stage (no AprilTag, no extrinsics, no calibration).
  const nlohmann::json ml_only_patch = {
      {"pipeline_stages",
       nlohmann::json::array({
           {{"id", "gamepiece"},
            {"kind", "ml_object"},
            {"enabled", true},
            {"execution_mode", "sync"},
            {"config",
             {{"runtime", "stub"},
              {"confidence_threshold", 0.4},
              {"options",
               {{"detections",
                 nlohmann::json::array({{{"class_id", 0},
                                         {"label", "coral"},
                                         {"confidence", 0.92},
                                         {"bbox_norm", {0.2, 0.2, 0.3, 0.3}}}})}}}}}},
       })},
  };
  auto ml_resp = DoHttp(port, "POST", "/api/cameras/usb-port-ml/config",
                        ml_only_patch.dump());
  ASSERT_EQ(ml_resp.status, 200) << ml_resp.body;

  // Live source must have been upgraded to BGRA8 for ML color frames.
  {
    std::lock_guard lk(*log_mu);
    ASSERT_GE(format_log->size(), 2u);
    EXPECT_EQ(format_log->back(), PixelFormat::kBgra8);
  }

  // Wait for ML frames to run and verify healthy status without extrinsics/cal
  // and fail-closed pose publication.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  nlohmann::json snap;
  while (std::chrono::steady_clock::now() < deadline) {
    snap = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    const auto& cam = snap["cameras"][0];
    if (cam["latest_result"].is_object() &&
        cam["latest_result"].value("pose_trust", "") == "no_apriltag" &&
        cam["latest_result"].contains("objects") &&
        !cam["latest_result"]["objects"].empty()) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  const auto& cam = snap["cameras"][0];
  EXPECT_EQ(cam["pose_capable"], false);
  EXPECT_EQ(cam["extrinsics_valid"], false);
  EXPECT_EQ(cam["calibrated_for_resolution"], false);
  EXPECT_EQ(cam["status"], "ok");
  EXPECT_EQ(cam["latest_result"]["pose"]["valid"], false);
  EXPECT_EQ(cam["latest_result"]["pose_trust"], "no_apriltag");
  EXPECT_NE(cam["latest_result"].value("error", ""), "invalid_extrinsics");
  ASSERT_EQ(cam["latest_result"]["objects"].size(), 1u);
  EXPECT_EQ(cam["latest_result"]["objects"][0]["label"], "coral");
  EXPECT_EQ(snap["fusion"]["valid"], false);
  EXPECT_TRUE(snap["fusion"]["contributing_cameras"].empty());

  // Switching back to AprilTag-only reverts live capture format to Gray8.
  auto back_resp = DoHttp(
      port, "POST", "/api/cameras/usb-port-ml/config",
      R"({"pipeline_stages":[{"id":"apriltag","kind":"apriltag","enabled":true}]})");
  ASSERT_EQ(back_resp.status, 200) << back_resp.body;
  {
    std::lock_guard lk(*log_mu);
    EXPECT_EQ(format_log->back(), PixelFormat::kGray8);
  }

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, ParallelAprilTagMlObjectAndMlDepthStagesOverHttpConfig) {
  const auto tmp_dir =
      TestTempBaseDir() / "theia_parallel_ml_stages_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 20.0;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = tmp_dir / "models";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  const nlohmann::json full_stack_patch = {
      {"pipeline_stages",
       nlohmann::json::array({
           {{"id", "apriltag"},
            {"kind", "apriltag"},
            {"enabled", true},
            {"execution_mode", "sync"}},
           {{"id", "obj_det"},
            {"kind", "ml_object"},
            {"enabled", true},
            {"execution_mode", "sync"},
            {"config",
             {{"runtime", "stub"},
              {"confidence_threshold", 0.3},
              {"options",
               {{"detections",
                 nlohmann::json::array({{{"class_id", 1},
                                         {"label", "algae"},
                                         {"confidence", 0.88},
                                         {"bbox_norm", {0.4, 0.3, 0.2, 0.2}}}})}}}}}},
           {{"id", "depth_est"},
            {"kind", "ml_depth"},
            {"enabled", true},
            {"execution_mode", "async"},
            {"max_result_age_ms", 1500.0},
            {"config",
             {{"runtime", "stub"},
              {"output_format", "metric_m"},
              {"generate_preview", true},
              {"preview_width", 16},
              {"preview_height", 12},
              {"options",
               {{"depth_gradient", true},
                {"depth_width", 32},
                {"depth_height", 24}}}}}},
       })},
  };
  auto resp = DoHttp(port, "POST", "/api/cameras/usb-macmini-port1/config",
                     full_stack_patch.dump());
  ASSERT_EQ(resp.status, 200) << resp.body;

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(8);
  nlohmann::json cam;
  while (std::chrono::steady_clock::now() < deadline) {
    auto st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    cam = st["cameras"][0];
    if (cam["latest_result"].is_object() &&
        cam["latest_result"].contains("objects") &&
        !cam["latest_result"]["objects"].empty() &&
        cam["latest_result"].contains("depth") &&
        cam["latest_result"]["depth"].is_object() &&
        cam["latest_result"]["depth"].value("valid", false) &&
        cam["latest_result"].contains("stage_results") &&
        cam["latest_result"]["stage_results"].size() == 3u) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }

  EXPECT_EQ(cam["pose_capable"], true);
  ASSERT_TRUE(cam["latest_result"].is_object());
  ASSERT_EQ(cam["latest_result"]["objects"].size(), 1u);
  EXPECT_EQ(cam["latest_result"]["objects"][0]["label"], "algae");
  ASSERT_TRUE(cam["latest_result"]["depth"].is_object());
  EXPECT_EQ(cam["latest_result"]["depth"]["valid"], true);
  EXPECT_EQ(cam["latest_result"]["depth"]["stage_id"], "depth_est");
  EXPECT_EQ(cam["latest_result"]["depth"]["preview_width"], 16);
  EXPECT_EQ(cam["latest_result"]["depth"]["preview_height"], 12);
  ASSERT_TRUE(cam["latest_result"]["depth"]["preview_grid"].is_array());
  EXPECT_EQ(cam["latest_result"]["depth"]["preview_grid"].size(), 16u * 12u);
  ASSERT_EQ(cam["latest_result"]["stage_results"].size(), 3u);

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, SlamEndpointsIntegrateDepthAndRespectConfigResetAndMatchLock) {
  const auto tmp_dir =
      TestTempBaseDir() / "theia_slam_endpoints_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 20.0;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = tmp_dir / "models";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // With only AprilTag enabled, SLAM must report no depth pipeline and inactive.
  {
    const auto st_resp = DoHttp(port, "GET", "/api/state");
    ASSERT_EQ(st_resp.status, 200) << st_resp.body;
    const auto st = nlohmann::json::parse(st_resp.body);
    ASSERT_TRUE(st.contains("slam"));
    EXPECT_EQ(st["slam"]["has_depth_pipeline"], false);
    EXPECT_EQ(st["slam"]["active"], false);
    EXPECT_EQ(st["slam"]["frame_mode"], "inactive");
    ASSERT_TRUE(st["slam"]["enabled_depth_cameras"].is_array());
    EXPECT_TRUE(st["slam"]["enabled_depth_cameras"].empty());
  }

  // Enable ml_depth alongside apriltag via HTTP camera config.
  const nlohmann::json depth_patch = {
      {"pipeline_stages",
       nlohmann::json::array({
           {{"id", "apriltag"},
            {"kind", "apriltag"},
            {"enabled", true},
            {"execution_mode", "sync"}},
           {{"id", "depth_slam"},
            {"kind", "ml_depth"},
            {"enabled", true},
            {"execution_mode", "sync"},
            {"config",
             {{"runtime", "stub"},
              {"output_format", "metric_m"},
              {"generate_preview", true},
              {"preview_width", 16},
              {"preview_height", 12},
              {"options",
               {{"depth_plane_m", 2.0},
                {"depth_width", 32},
                {"depth_height", 24}}}}}},
       })},
  };
  const auto patch_resp = DoHttp(
      port, "POST", "/api/cameras/usb-macmini-port1/config", depth_patch.dump());
  ASSERT_EQ(patch_resp.status, 200) << patch_resp.body;

  // Wait until at least one depth frame has been integrated into SLAM.
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(8);
  nlohmann::json slam_state;
  while (std::chrono::steady_clock::now() < deadline) {
    const auto st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    slam_state = st["slam"];
    if (slam_state.value("has_depth_pipeline", false) &&
        slam_state.value("active", false) &&
        slam_state.value("integrated_frames", uint64_t{0}) >= 1u &&
        slam_state.value("voxel_count", uint32_t{0}) > 0u) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  EXPECT_EQ(slam_state["has_depth_pipeline"], true);
  EXPECT_EQ(slam_state["active"], true);
  ASSERT_EQ(slam_state["enabled_depth_cameras"],
            nlohmann::json::array({"usb-macmini-port1"}));
  EXPECT_GE(slam_state["integrated_frames"].get<uint64_t>(), 1u);
  EXPECT_GT(slam_state["voxel_count"].get<uint32_t>(), 0u);
  EXPECT_EQ(slam_state["scale_method"], "metric");

  // GET /api/slam/grid returns valid occupancy grid + base64 cells.
  {
    const auto grid_resp = DoHttp(port, "GET", "/api/slam/grid");
    ASSERT_EQ(grid_resp.status, 200) << grid_resp.body;
    const auto grid = nlohmann::json::parse(grid_resp.body);
    EXPECT_EQ(grid["active"], true);
    EXPECT_GT(grid["width"].get<uint32_t>(), 0u);
    EXPECT_GT(grid["height"].get<uint32_t>(), 0u);
    EXPECT_GT(grid["resolution_m"].get<double>(), 0.0);
    EXPECT_GT(grid["voxel_count"].get<uint32_t>(), 0u);
    ASSERT_TRUE(grid["cells_b64"].is_string());
    EXPECT_FALSE(grid["cells_b64"].get<std::string>().empty());
  }

  // GET /api/slam/cloud returns valid SLM1 binary header + finite points.
  {
    const auto cloud_resp = DoHttp(port, "GET", "/api/slam/cloud");
    ASSERT_EQ(cloud_resp.status, 200);
    EXPECT_NE(cloud_resp.headers.find("application/octet-stream"),
              std::string::npos);
    EXPECT_NE(cloud_resp.headers.find("Cache-Control: no-store"),
              std::string::npos);
    ASSERT_GE(cloud_resp.body.size(), vision::kSlamCloudHeaderBytes);
    const auto* raw = reinterpret_cast<const uint8_t*>(cloud_resp.body.data());
    EXPECT_EQ(std::memcmp(raw + vision::kSlamCloudOffsetMagic,
                          vision::kSlamCloudMagic.data(),
                          vision::kSlamCloudMagic.size()),
              0);
    uint32_t frame_mode_id = 0;
    uint32_t point_count = 0;
    std::memcpy(&frame_mode_id, raw + vision::kSlamCloudOffsetFrameModeId,
                sizeof(frame_mode_id));
    std::memcpy(&point_count, raw + vision::kSlamCloudOffsetPointCount,
                sizeof(point_count));
    EXPECT_NE(frame_mode_id, vision::kSlamFrameModeIdInactive);
    EXPECT_GT(point_count, 0u);
    ASSERT_EQ(cloud_resp.body.size(),
              vision::kSlamCloudHeaderBytes +
                  static_cast<size_t>(point_count) * vision::kSlamCloudPointBytes);
    for (uint32_t i = 0; i < point_count; ++i) {
      const uint8_t* pt = raw + vision::kSlamCloudHeaderBytes +
                          static_cast<size_t>(i) * vision::kSlamCloudPointBytes;
      float x = 0.0f;
      float y = 0.0f;
      float z = 0.0f;
      std::memcpy(&x, pt + vision::kSlamPointOffsetXM, sizeof(x));
      std::memcpy(&y, pt + vision::kSlamPointOffsetYM, sizeof(y));
      std::memcpy(&z, pt + vision::kSlamPointOffsetZM, sizeof(z));
      ASSERT_TRUE(std::isfinite(x) && std::isfinite(y) && std::isfinite(z));
    }
  }

  // POST /api/slam/config rejects invalid values with 400 and applies valid patch.
  EXPECT_EQ(DoHttp(port, "POST", "/api/slam/config", "[]").status, 400);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/slam/config", R"({"grid_resolution_m":99.0})")
          .status,
      400);
  EXPECT_EQ(DoHttp(port, "POST", "/api/slam/config",
                   R"({"min_obstacle_z_m":2.0,"max_obstacle_z_m":1.0})")
                .status,
            400);
  const auto cfg_ok = DoHttp(
      port, "POST", "/api/slam/config",
      R"({"voxel_size_m":0.12,"max_range_m":5.0,"decay_half_life_s":12.0})");
  ASSERT_EQ(cfg_ok.status, 200) << cfg_ok.body;
  const auto cfg_summary = nlohmann::json::parse(cfg_ok.body);
  EXPECT_DOUBLE_EQ(cfg_summary["config"]["voxel_size_m"].get<double>(), 0.12);
  EXPECT_DOUBLE_EQ(cfg_summary["config"]["max_range_m"].get<double>(), 5.0);
  EXPECT_DOUBLE_EQ(cfg_summary["config"]["decay_half_life_s"].get<double>(),
                   12.0);

  // Cross-origin POSTs to SLAM endpoints are forbidden (403).
  EXPECT_EQ(DoHttp(port, "POST", "/api/slam/reset", "{}",
                   "Origin: https://evil.example\r\n")
                .status,
            403);
  EXPECT_EQ(DoHttp(port, "POST", "/api/slam/config", R"({"voxel_size_m":0.10})",
                   "Origin: https://evil.example\r\n")
                .status,
            403);

  // Switch depth stage to slow async delay before reset so we deterministically
  // observe the cleared zero-voxel state immediately after POST /api/slam/reset.
  const nlohmann::json slow_depth_patch = {
      {"pipeline_stages",
       nlohmann::json::array({
           {{"id", "apriltag"},
            {"kind", "apriltag"},
            {"enabled", true},
            {"execution_mode", "sync"}},
           {{"id", "depth_slam"},
            {"kind", "ml_depth"},
            {"enabled", true},
            {"execution_mode", "async"},
            {"max_result_age_ms", 2000.0},
            {"config",
             {{"runtime", "stub"},
              {"output_format", "metric_m"},
              {"options",
               {{"depth_plane_m", 2.0},
                {"depth_width", 16},
                {"depth_height", 12},
                {"delay_ms", 600}}}}}},
       })},
  };
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/usb-macmini-port1/config",
                   slow_depth_patch.dump())
                .status,
            200);

  const auto reset_resp = DoHttp(port, "POST", "/api/slam/reset", "{}");
  ASSERT_EQ(reset_resp.status, 200) << reset_resp.body;
  const auto reset_json = nlohmann::json::parse(reset_resp.body);
  EXPECT_EQ(reset_json["has_depth_pipeline"], true);
  EXPECT_EQ(reset_json["voxel_count"].get<uint32_t>(), 0u);
  EXPECT_EQ(reset_json["integrated_frames"].get<uint64_t>(), 0u);

  // Match Lock blocks POST /api/slam/reset and POST /api/slam/config with 423.
  ASSERT_EQ(DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
                .status,
            200);
  EXPECT_EQ(DoHttp(port, "POST", "/api/slam/reset", "{}").status, 423);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/slam/config", R"({"voxel_size_m":0.10})")
          .status,
      423);

  // Unlock and disable ml_depth -> has_depth_pipeline drops back to false.
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})")
          .status,
      200);
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/cameras/usb-macmini-port1/config",
             R"({"pipeline_stages":[{"id":"apriltag","kind":"apriltag","enabled":true}]})")
          .status,
      200);
  const auto after_disable =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  EXPECT_EQ(after_disable["slam"]["has_depth_pipeline"], false);
  EXPECT_EQ(after_disable["slam"]["active"], false);
  EXPECT_TRUE(after_disable["slam"]["enabled_depth_cameras"].empty());

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

std::vector<uint8_t> BuildMinimalValidGlbBytes(size_t extra_bin_padding = 0) {
  // Valid glTF 2.0 binary container with 1 triangle mesh (3 VEC3 float vertices
  // + 3 uint16 indices) so both header validation and full gltf_loader /
  // MetalFieldRenderer parsing succeed.
  const std::array<float, 9> verts = {
      0.0f, 0.0f, 0.0f,
      1.0f, 0.0f, 0.0f,
      0.0f, 1.0f, 0.0f,
  };
  const std::array<uint16_t, 3> indices = {0u, 1u, 2u};
  std::vector<uint8_t> bin;
  const auto* vbytes = reinterpret_cast<const uint8_t*>(verts.data());
  bin.insert(bin.end(), vbytes, vbytes + verts.size() * sizeof(float));  // 36 B
  const auto* ibytes = reinterpret_cast<const uint8_t*>(indices.data());
  bin.insert(bin.end(), ibytes,
             ibytes + indices.size() * sizeof(uint16_t));  // 6 B
  bin.resize(bin.size() + extra_bin_padding, 0u);
  while ((bin.size() % 4u) != 0u) {
    bin.push_back(0u);
  }

  std::string json =
      R"({"asset":{"version":"2.0"},"scene":0,"scenes":[{"nodes":[0]}],)"
      R"("nodes":[{"mesh":0}],"meshes":[{"primitives":[{"attributes":{"POSITION":0},"indices":1}]}],)"
      R"("buffers":[{"byteLength":)" +
      std::to_string(bin.size()) +
      R"(}],"bufferViews":[{"buffer":0,"byteOffset":0,"byteLength":36},{"buffer":0,"byteOffset":36,"byteLength":6}],)"
      R"("accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]},)"
      R"({"bufferView":1,"componentType":5123,"count":3,"type":"SCALAR"}]})";
  while ((json.size() % 4u) != 0u) {
    json.push_back(' ');
  }

  const uint32_t json_len = static_cast<uint32_t>(json.size());
  const uint32_t bin_len = static_cast<uint32_t>(bin.size());
  const uint32_t total_len = static_cast<uint32_t>(kGlbHeaderBytes) + 8u +
                             json_len + 8u + bin_len;
  std::vector<uint8_t> out;
  out.reserve(total_len);
  AppendLe32(out, kGlbMagic);
  AppendLe32(out, kGlbVersion2);
  AppendLe32(out, total_len);
  AppendLe32(out, json_len);
  AppendLe32(out, 0x4E4F534Au);  // "JSON"
  out.insert(out.end(), json.begin(), json.end());
  AppendLe32(out, bin_len);
  AppendLe32(out, 0x004E4942u);  // "BIN\0"
  out.insert(out.end(), bin.begin(), bin.end());
  return out;
}

TEST(FieldMeshStoreTest, ListsSavesResolvesAndRejectsInvalidGlbAndTraversal) {
  const auto tmp_dir =
      TestTempBaseDir() / "theia_field_mesh_store_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  EXPECT_TRUE(ListFieldMeshesInDirectory(tmp_dir / "missing").empty());

  const std::vector<uint8_t> valid_glb = BuildMinimalValidGlbBytes();
  auto r1 = SaveUploadedFieldMesh(tmp_dir, "2026_rebuilt.glb", valid_glb);
  ASSERT_EQ(r1.status, FieldMeshUploadStatus::kOk) << r1.error;
  EXPECT_EQ(r1.mesh.name, "2026_rebuilt.glb");
  EXPECT_EQ(r1.mesh.path, "2026_rebuilt.glb");
  EXPECT_EQ(r1.mesh.size_bytes, valid_glb.size());
  EXPECT_FALSE(r1.mesh.modified_iso.empty());

  // Atomic overwrite succeeds.
  auto r1_again = SaveUploadedFieldMesh(tmp_dir, "2026_rebuilt.glb", valid_glb);
  ASSERT_EQ(r1_again.status, FieldMeshUploadStatus::kOk) << r1_again.error;

  // Ignored dotfiles, non-.glb files, and symlinks are excluded from listing
  // and rejected by ResolveFieldMeshPath.
  { std::ofstream(tmp_dir / ".hidden.glb") << "glTF"; }
  { std::ofstream(tmp_dir / "notes.txt") << "ignored"; }
  std::error_code ec;
  std::filesystem::create_symlink(tmp_dir / "2026_rebuilt.glb",
                                  tmp_dir / "linked.glb", ec);

  const auto listed = ListFieldMeshesInDirectory(tmp_dir);
  ASSERT_EQ(listed.size(), 1u);
  EXPECT_EQ(listed[0].name, "2026_rebuilt.glb");

  std::filesystem::path resolved;
  std::string err;
  ASSERT_TRUE(
      ResolveFieldMeshPath(tmp_dir, "2026_rebuilt.glb", &resolved, &err))
      << err;
  EXPECT_EQ(resolved.filename(), "2026_rebuilt.glb");
  EXPECT_FALSE(ResolveFieldMeshPath(tmp_dir, "linked.glb", &resolved, &err));
  EXPECT_FALSE(ResolveFieldMeshPath(tmp_dir, "../escape.glb", &resolved, &err));
  EXPECT_FALSE(ResolveFieldMeshPath(tmp_dir, "missing.glb", &resolved, &err));

  // Reject bad magic, bad version, truncated length, empty payload, bad names.
  std::vector<uint8_t> bad_magic = valid_glb;
  bad_magic[0] = 'X';
  EXPECT_EQ(SaveUploadedFieldMesh(tmp_dir, "bad_magic.glb", bad_magic).status,
            FieldMeshUploadStatus::kInvalidRequest);

  std::vector<uint8_t> bad_version = valid_glb;
  bad_version[4] = 1u;
  EXPECT_EQ(SaveUploadedFieldMesh(tmp_dir, "bad_ver.glb", bad_version).status,
            FieldMeshUploadStatus::kInvalidRequest);

  std::vector<uint8_t> truncated = valid_glb;
  truncated.pop_back();
  EXPECT_EQ(SaveUploadedFieldMesh(tmp_dir, "trunc.glb", truncated).status,
            FieldMeshUploadStatus::kInvalidRequest);

  EXPECT_EQ(SaveUploadedFieldMesh(tmp_dir, "empty.glb", {}).status,
            FieldMeshUploadStatus::kInvalidRequest);

  for (std::string_view bad_name : {
           std::string_view(""),
           std::string_view("../evil.glb"),
           std::string_view("dir/field.glb"),
           std::string_view("dir\\field.glb"),
           std::string_view("a..b.glb"),
           std::string_view(".dot.glb"),
           std::string_view("bad\n.glb"),
           std::string_view("field.obj"),
           std::string_view("field.gltf"),
       }) {
    EXPECT_EQ(SaveUploadedFieldMesh(tmp_dir, bad_name, valid_glb).status,
              FieldMeshUploadStatus::kInvalidRequest)
        << "Expected rejection for: " << bad_name;
  }

  // commit_gate abort leaves directory untouched and leaks zero temp files.
  auto aborted = SaveUploadedFieldMesh(
      tmp_dir, "aborted.glb", valid_glb,
      [](std::function<bool()> /*commit_fn*/) { return false; });
  EXPECT_EQ(aborted.status, FieldMeshUploadStatus::kAborted);
  EXPECT_FALSE(std::filesystem::exists(tmp_dir / "aborted.glb"));
  for (const auto& entry : std::filesystem::directory_iterator(tmp_dir)) {
    EXPECT_FALSE(entry.path().filename().string().starts_with(".upload."))
        << "Leaked temp file: " << entry.path();
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, Field3dMeshEndpointsUploadSelectServeAndDemoColorUpgrade) {
  const auto tmp_dir =
      TestTempBaseDir() / "theia_field3d_api_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto fields_dir = tmp_dir / "fields";

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = tmp_dir / "models";
  cfg.fields_dir = fields_dir;
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  EXPECT_EQ(srv.fields_dir(), fields_dir);

  // Initial state: procedural 3D field active, empty mesh list, GET mesh.glb -> 404.
  {
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    ASSERT_TRUE(st.contains("field_3d"));
    EXPECT_EQ(st["field_3d"]["fields_dir"], fields_dir.string());
    EXPECT_EQ(st["field_3d"]["active_mesh"], "");
    EXPECT_TRUE(st["field_3d"]["metal_renderer_available"].is_boolean());
    ASSERT_TRUE(st["field_3d"]["meshes"].is_array());
    EXPECT_TRUE(st["field_3d"]["meshes"].empty());

    const auto meshes_resp = DoHttp(port, "GET", "/api/field/meshes");
    ASSERT_EQ(meshes_resp.status, 200);
    EXPECT_EQ(nlohmann::json::parse(meshes_resp.body), st["field_3d"]);

    EXPECT_EQ(DoHttp(port, "GET", "/api/field/mesh.glb").status, 404);
  }

  // Upload a valid 1-triangle .glb with activate=1 and verify GET /api/field/mesh.glb.
  const std::vector<uint8_t> glb = BuildMinimalValidGlbBytes();
  {
    const auto up = DoBinaryPost(
        port, "/api/field/mesh/upload?filename=arena2026.glb&activate=1", glb);
    ASSERT_EQ(up.status, 200) << up.body;
    const auto j = nlohmann::json::parse(up.body);
    EXPECT_EQ(j["mesh"]["name"], "arena2026.glb");
    EXPECT_EQ(j["mesh"]["size_bytes"], glb.size());
    EXPECT_EQ(j["field_3d"]["active_mesh"], "arena2026.glb");
    ASSERT_EQ(j["field_3d"]["meshes"].size(), 1u);

    const auto dl = DoHttp(port, "GET", "/api/field/mesh.glb");
    ASSERT_EQ(dl.status, 200);
    EXPECT_NE(dl.headers.find("model/gltf-binary"), std::string::npos);
    EXPECT_NE(dl.headers.find("Cache-Control: no-store"), std::string::npos);
    ASSERT_EQ(dl.body.size(), glb.size());
    EXPECT_EQ(std::memcmp(dl.body.data(), glb.data(), glb.size()), 0);
  }

  // Upload > 2 MiB valid .glb succeeds on /api/field/mesh/upload while > 128 MiB -> 413.
  constexpr size_t kLargeGlbExtraPaddingBytes = 2u * 1024u * 1024u + 16384u;
  const std::vector<uint8_t> large_glb =
      BuildMinimalValidGlbBytes(kLargeGlbExtraPaddingBytes);
  {
    const auto up_large = DoBinaryPost(
        port, "/api/field/mesh/upload?filename=large_arena.glb", large_glb);
    ASSERT_EQ(up_large.status, 200) << up_large.body;
    EXPECT_EQ(nlohmann::json::parse(up_large.body)["mesh"]["size_bytes"],
              large_glb.size());
    // activate was not set, so active_mesh stays arena2026.glb.
    EXPECT_EQ(
        nlohmann::json::parse(up_large.body)["field_3d"]["active_mesh"],
        "arena2026.glb");
  }
  EXPECT_EQ(DoBinaryPost(port, "/api/field/mesh/upload?filename=huge.glb", {},
                         "", kMaxFieldMeshUploadBytes + 1u)
                .status,
            413);

  // Select "" reverts to built-in procedural 3D field; mesh.glb returns 404.
  {
    const auto sel_clear =
        DoHttp(port, "POST", "/api/field/mesh/select", R"({"mesh":""})");
    ASSERT_EQ(sel_clear.status, 200) << sel_clear.body;
    EXPECT_EQ(nlohmann::json::parse(sel_clear.body)["active_mesh"], "");
    EXPECT_EQ(DoHttp(port, "GET", "/api/field/mesh.glb").status, 404);
  }

  // Re-select arena2026.glb and verify active again.
  {
    const auto sel_ok = DoHttp(port, "POST", "/api/field/mesh/select",
                               R"({"mesh":"arena2026.glb"})");
    ASSERT_EQ(sel_ok.status, 200) << sel_ok.body;
    EXPECT_EQ(nlohmann::json::parse(sel_ok.body)["active_mesh"],
              "arena2026.glb");
    EXPECT_EQ(DoHttp(port, "GET", "/api/field/mesh.glb").status, 200);
  }

  // A .glb with a valid 12-byte GLB header but corrupt JSON chunk must fail
  // closed with HTTP 400 on both activate=1 upload and explicit select without
  // disturbing the active mesh.
  {
    std::string bad_json = "{corrupt_json";
    while ((bad_json.size() % 4u) != 0u) bad_json.push_back(' ');
    const uint32_t jlen = static_cast<uint32_t>(bad_json.size());
    const uint32_t tlen = static_cast<uint32_t>(kGlbHeaderBytes) + 8u + jlen;
    std::vector<uint8_t> corrupt_glb;
    AppendLe32(corrupt_glb, kGlbMagic);
    AppendLe32(corrupt_glb, kGlbVersion2);
    AppendLe32(corrupt_glb, tlen);
    AppendLe32(corrupt_glb, jlen);
    AppendLe32(corrupt_glb, 0x4E4F534Au);  // "JSON"
    corrupt_glb.insert(corrupt_glb.end(), bad_json.begin(), bad_json.end());

    EXPECT_EQ(DoBinaryPost(port,
                           "/api/field/mesh/upload?filename=corrupt_json.glb&activate=1",
                           corrupt_glb)
                  .status,
              400);
    EXPECT_EQ(DoHttp(port, "POST", "/api/field/mesh/select",
                     R"({"mesh":"corrupt_json.glb"})")
                  .status,
              400);
    const auto st_after =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/field/meshes").body);
    EXPECT_EQ(st_after["active_mesh"], "arena2026.glb");
  }

  // Reject invalid uploads, traversal, missing mesh select, and cross-origin.
  const std::vector<uint8_t> bad_glb = {'N', 'O', 'P', 'E', 1, 2, 3, 4,
                                        5,   6,   7,   8};
  EXPECT_EQ(
      DoBinaryPost(port, "/api/field/mesh/upload?filename=bad.glb", bad_glb)
          .status,
      400);
  EXPECT_EQ(DoBinaryPost(port, "/api/field/mesh/upload?filename=..%2Fevil.glb",
                         glb)
                .status,
            400);
  EXPECT_EQ(
      DoBinaryPost(port, "/api/field/mesh/upload?filename=bad.obj", glb).status,
      400);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/field/mesh/select", R"({"mesh":"missing.glb"})")
          .status,
      404);
  EXPECT_EQ(DoHttp(port, "POST", "/api/field/mesh/select",
                   R"({"mesh":"../escape.glb"})")
                .status,
            400);
  EXPECT_EQ(DoBinaryPost(port, "/api/field/mesh/upload?filename=xorigin.glb",
                         glb, "Origin: https://evil.example\r\n")
                .status,
            403);
  EXPECT_EQ(DoHttp(port, "POST", "/api/field/mesh/select", R"({"mesh":""})",
                   "Origin: https://evil.example\r\n")
                .status,
            403);

  // Demo SyntheticCameraSource starts in Gray8 for AprilTag-only, upgrades to
  // Bgra8 when ml_depth is enabled, and reverts to Gray8 when disabled.
  {
    const auto st_gray =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_EQ(st_gray["cameras"][0]["negotiated_mode"]["format"], "Gray8");

    const nlohmann::json depth_patch = {
        {"pipeline_stages",
         nlohmann::json::array({
             {{"id", "apriltag"}, {"kind", "apriltag"}, {"enabled", true}},
             {{"id", "depth"},
              {"kind", "ml_depth"},
              {"enabled", true},
              {"config",
               {{"runtime", "stub"},
                {"output_format", "metric_m"},
                {"options",
                 {{"depth_plane_m", 2.0},
                  {"depth_width", 16},
                  {"depth_height", 12}}}}}},
         })},
    };
    const auto up_depth =
        DoHttp(port, "POST", "/api/cameras/usb-macmini-port1/config",
               depth_patch.dump());
    ASSERT_EQ(up_depth.status, 200) << up_depth.body;
    const auto st_bgra = nlohmann::json::parse(up_depth.body);
    EXPECT_EQ(st_bgra["cameras"][0]["negotiated_mode"]["format"], "Bgra8");

    const auto back_gray = DoHttp(
        port, "POST", "/api/cameras/usb-macmini-port1/config",
        R"({"pipeline_stages":[{"id":"apriltag","kind":"apriltag","enabled":true}]})");
    ASSERT_EQ(back_gray.status, 200) << back_gray.body;
    EXPECT_EQ(
        nlohmann::json::parse(back_gray.body)["cameras"][0]["negotiated_mode"]
                                             ["format"],
        "Gray8");
  }

  // Match Lock blocks upload and select with HTTP 423.
  ASSERT_EQ(DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
                .status,
            200);
  EXPECT_EQ(DoBinaryPost(port, "/api/field/mesh/upload?filename=locked.glb",
                         glb)
                .status,
            423);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/field/mesh/select", R"({"mesh":""})").status,
      423);
  EXPECT_FALSE(std::filesystem::exists(fields_dir / "locked.glb"));

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, StageTargetFpsValidationAndSlamQualityConfigEndpoints) {
  const auto tmp_dir =
      TestTempBaseDir() / "theia_target_fps_slam_cfg_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 20.0;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = tmp_dir / "models";
  cfg.fields_dir = tmp_dir / "fields";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Verify crisp SLAM defaults surface in /api/state.
  {
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    const auto& scfg = st["slam"]["config"];
    EXPECT_DOUBLE_EQ(scfg["voxel_size_m"].get<double>(),
                     vision::kDefaultSlamVoxelSizeM);
    EXPECT_EQ(scfg["sample_stride_px"].get<int>(),
              vision::kDefaultSlamSampleStridePx);
    EXPECT_DOUBLE_EQ(scfg["max_depth_edge_grad"].get<double>(),
                     vision::kDefaultSlamMaxDepthEdgeGrad);
    EXPECT_EQ(scfg["min_voxel_hits"].get<uint32_t>(),
              vision::kDefaultSlamMinVoxelHits);
  }

  // Reject out-of-range and non-numeric pipeline_stages[].target_fps with 400.
  for (const std::string& bad_body : {
           std::string(
               R"({"pipeline_stages":[{"id":"at","kind":"apriltag","enabled":true,"target_fps":-1.0}]})"),
           std::string(
               R"({"pipeline_stages":[{"id":"at","kind":"apriltag","enabled":true,"target_fps":241.0}]})"),
           std::string(
               R"({"pipeline_stages":[{"id":"at","kind":"apriltag","enabled":true,"target_fps":"15"}]})"),
           std::string(
               R"({"pipeline_stages":[{"id":"at","kind":"apriltag","enabled":true,"target_fps":true}]})"),
       }) {
    EXPECT_EQ(
        DoHttp(port, "POST", "/api/cameras/usb-macmini-port1/config", bad_body)
            .status,
        400)
        << bad_body;
  }

  // Valid target_fps on async ml_depth alongside full-rate apriltag succeeds
  // and surfaces target_fps, stage_results[].actual_fps, and depth.valid_roi.
  const nlohmann::json valid_stages = {
      {"pipeline_stages",
       nlohmann::json::array({
           {{"id", "apriltag"},
            {"kind", "apriltag"},
            {"enabled", true},
            {"execution_mode", "sync"},
            {"target_fps", 0.0}},
           {{"id", "depth_throttled"},
            {"kind", "ml_depth"},
            {"enabled", true},
            {"execution_mode", "async"},
            {"max_result_age_ms", 2000.0},
            {"target_fps", 10.0},
            {"config",
             {{"runtime", "stub"},
              {"output_format", "metric_m"},
              {"options",
               {{"depth_plane_m", 2.0},
                {"depth_width", 16},
                {"depth_height", 12}}}}}},
       })},
  };
  const auto ok_resp = DoHttp(
      port, "POST", "/api/cameras/usb-macmini-port1/config", valid_stages.dump());
  ASSERT_EQ(ok_resp.status, 200) << ok_resp.body;
  const auto ok_st = nlohmann::json::parse(ok_resp.body);
  ASSERT_EQ(ok_st["cameras"][0]["pipeline_stages"].size(), 2u);
  EXPECT_DOUBLE_EQ(
      ok_st["cameras"][0]["pipeline_stages"][1]["target_fps"].get<double>(),
      10.0);

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(8);
  nlohmann::json cam;
  while (std::chrono::steady_clock::now() < deadline) {
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    cam = st["cameras"][0];
    if (cam["latest_result"].is_object() &&
        cam["latest_result"]["depth"].is_object() &&
        cam["latest_result"]["depth"].value("valid", false) &&
        cam["latest_result"]["stage_results"].is_array() &&
        cam["latest_result"]["stage_results"].size() == 2u) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  ASSERT_TRUE(cam["latest_result"]["depth"].is_object());
  ASSERT_TRUE(cam["latest_result"]["depth"]["valid_roi"].is_array());
  EXPECT_EQ(cam["latest_result"]["depth"]["valid_roi"].size(), 4u);
  ASSERT_EQ(cam["latest_result"]["stage_results"].size(), 2u);
  for (const auto& sr : cam["latest_result"]["stage_results"]) {
    ASSERT_TRUE(sr.contains("actual_fps"));
    EXPECT_TRUE(sr["actual_fps"].is_number());
    EXPECT_GE(sr["actual_fps"].get<double>(), 0.0);
  }

  // POST /api/slam/config validates max_depth_edge_grad and min_voxel_hits.
  for (const std::string& bad_slam : {
           std::string(R"({"max_depth_edge_grad":-0.01})"),
           std::string(R"({"max_depth_edge_grad":1.5})"),
           std::string(R"({"max_depth_edge_grad":"0.1"})"),
           std::string(R"({"min_voxel_hits":0})"),
           std::string(R"({"min_voxel_hits":21})"),
           std::string(R"({"min_voxel_hits":2.5})"),
           std::string(R"({"min_voxel_hits":"2"})"),
       }) {
    EXPECT_EQ(DoHttp(port, "POST", "/api/slam/config", bad_slam).status, 400)
        << bad_slam;
  }
  const auto slam_ok = DoHttp(
      port, "POST", "/api/slam/config",
      R"({"max_depth_edge_grad":0.15,"min_voxel_hits":3})");
  ASSERT_EQ(slam_ok.status, 200) << slam_ok.body;
  const auto slam_j = nlohmann::json::parse(slam_ok.body);
  EXPECT_DOUBLE_EQ(slam_j["config"]["max_depth_edge_grad"].get<double>(), 0.15);
  EXPECT_EQ(slam_j["config"]["min_voxel_hits"].get<uint32_t>(), 3u);

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

class SequenceColorFakeCameraSource final : public CameraSource {
 public:
  explicit SequenceColorFakeCameraSource(const CameraSourceConfig& cfg)
      : cfg_(cfg),
        mode_(CameraMode{cfg.width, cfg.height, cfg.fps, cfg.format}),
        controls_(cfg.controls) {}

  ~SequenceColorFakeCameraSource() override { Stop(); }

  bool Start() override {
    if (running_.exchange(true)) return true;
    connected_.store(true);
    worker_ = std::thread([this]() { Run(); });
    return true;
  }

  void Stop() override {
    if (!running_.exchange(false)) return;
    if (worker_.joinable()) worker_.join();
    connected_.store(false);
  }

  bool IsRunning() const override { return running_.load(); }
  bool IsConnected() const override { return connected_.load(); }
  uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string name() const override { return cfg_.name; }
  std::string device_id() const override { return cfg_.device_path; }
  std::string stable_key() const override { return cfg_.stable_key; }
  std::string usb_port() const override { return cfg_.usb_port; }

  CameraMode CurrentMode() const override {
    std::lock_guard lk(mu_);
    return mode_;
  }
  CameraMode RequestedMode() const override {
    std::lock_guard lk(mu_);
    return mode_;
  }
  CameraMode NegotiatedMode() const override {
    std::lock_guard lk(mu_);
    return mode_;
  }
  bool SetMode(const CameraMode& mode) override {
    std::lock_guard lk(mu_);
    mode_ = mode;
    return true;
  }
  std::vector<CameraMode> SupportedModes() const override {
    std::lock_guard lk(mu_);
    return {
        CameraMode{mode_.width, mode_.height, mode_.fps, PixelFormat::kBgra8},
    };
  }
  CameraControls GetControls() const override {
    std::lock_guard lk(mu_);
    return controls_;
  }
  bool SetControls(const CameraControls& controls) override {
    std::lock_guard lk(mu_);
    controls_ = controls;
    return true;
  }
  void SetFrameCallback(FrameCallback cb) override {
    std::lock_guard lk(cb_mu_);
    cb_ = std::move(cb);
  }
  void SetConnectionCallback(ConnectionCallback cb) override {
    std::lock_guard lk(cb_mu_);
    conn_cb_ = std::move(cb);
  }

 private:
  void EmitFrame(uint64_t seq, uint8_t b, uint8_t g, uint8_t r) {
    CameraMode cur;
    {
      std::lock_guard lk(mu_);
      cur = mode_;
    }
    const uint32_t stride = cur.width * 4u;
    auto pixels = std::make_shared<std::vector<uint8_t>>(
        static_cast<size_t>(stride) * cur.height, 255u);
    for (size_t off = 0; off + 3u < pixels->size(); off += 4u) {
      (*pixels)[off + 0u] = b;
      (*pixels)[off + 1u] = g;
      (*pixels)[off + 2u] = r;
      (*pixels)[off + 3u] = 255u;
    }
    const int64_t now = steady_now_ns();
    Frame frame(cfg_.camera_id, /*session_id=*/1u, seq, now, cur.width,
                cur.height, stride, PixelFormat::kBgra8, std::move(pixels));
    FrameCallback cb;
    {
      std::lock_guard lk(cb_mu_);
      cb = cb_;
    }
    if (cb) cb(std::move(frame));
  }

  void SleepInterruptibleMs(int ms) {
    constexpr int kStepMs = 10;
    for (int elapsed = 0; elapsed < ms && running_.load(); elapsed += kStepMs) {
      std::this_thread::sleep_for(std::chrono::milliseconds(kStepMs));
    }
  }

  void Run() {
    // Emit Frame 1 (pure RED) -> dispatched to async ml_depth (delay_ms=70),
    // then Frames 2 and 3 (pure BLUE) while async ml_depth is still running so
    // latest_frame becomes BLUE before Frame 1's depth finishes. Then pause
    // until Frame 1's depth completes and emit Frame 4 (pure BLUE) so the
    // server integrates source_sequence_number=1 while latest_frame is BLUE.
    EmitFrame(1u, /*b=*/0u, /*g=*/0u, /*r=*/255u);
    SleepInterruptibleMs(20);
    if (!running_.load()) return;
    EmitFrame(2u, /*b=*/255u, /*g=*/0u, /*r=*/0u);
    SleepInterruptibleMs(20);
    if (!running_.load()) return;
    EmitFrame(3u, /*b=*/255u, /*g=*/0u, /*r=*/0u);
    SleepInterruptibleMs(180);
    if (!running_.load()) return;
    EmitFrame(4u, /*b=*/255u, /*g=*/0u, /*r=*/0u);
    while (running_.load()) {
      SleepInterruptibleMs(50);
    }
  }

  CameraSourceConfig cfg_;
  mutable std::mutex mu_;
  CameraMode mode_;
  CameraControls controls_;
  mutable std::mutex cb_mu_;
  FrameCallback cb_;
  ConnectionCallback conn_cb_;
  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  std::thread worker_;
};

TEST(VisionServerTest, AsyncDepthSlamMatchesExactSourceSequenceColorFrame) {
  const auto tmp_dir =
      TestTempBaseDir() / "theia_exact_seq_rgb_slam_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  // Persist an async ml_depth stage with target_fps=0.5 (so only Frame 1 is
  // dispatched) and delay_ms=70 (so Frames 2-4 overwrite latest_frame with
  // pure BLUE before Frame 1's RED depth map integrates).
  const auto cfg_path = tmp_dir / "vision_config.json";
  const nlohmann::json persisted_cfg = {
      {"schema_version", 1},
      {"match_lock", false},
      {"cameras",
       {{"usb-seq-rgb",
         {{"stable_key", "usb-seq-rgb"},
          {"name", "depth-cam"},
          {"enabled", true},
          {"requested_mode",
           {{"width", 320},
            {"height", 240},
            {"fps", 30.0},
            {"format", "Bgra8"}}},
          {"pipeline_stages",
           nlohmann::json::array({
               {{"id", "depth_async"},
                {"kind", "ml_depth"},
                {"enabled", true},
                {"execution_mode", "async"},
                {"max_result_age_ms", 2000.0},
                {"target_fps", 0.5},
                {"config",
                 {{"runtime", "stub"},
                  {"output_format", "metric_m"},
                  {"options",
                   {{"depth_plane_m", 2.0},
                    {"depth_width", 16},
                    {"depth_height", 12},
                    {"delay_ms", 70}}}}}},
           })}}}}},
  };
  { std::ofstream(cfg_path) << persisted_cfg.dump(2); }

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.width = 320;
  cfg.height = 240;
  cfg.fps = 30.0;
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = tmp_dir / "models";
  cfg.fields_dir = tmp_dir / "fields";
  cfg.load_persisted_config = true;
  cfg.nt4_config.enabled = false;
  cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    return {CaptureDevice{
        .id = "seq-rgb-cam",
        .name = "depth-cam",
        .stable_key = "usb-seq-rgb",
        .usb_port = "usb-seq-rgb",
    }};
  };
  cfg.camera_source_factory =
      [](const CameraSourceConfig& scfg) -> std::unique_ptr<CameraSource> {
    return std::make_unique<SequenceColorFakeCameraSource>(scfg);
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Wait until Frame 1's depth has integrated into SLAM while latest_frame is
  // already Frame 4 (BLUE).
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(8);
  nlohmann::json st;
  while (std::chrono::steady_clock::now() < deadline) {
    st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    if (st["slam"].value("integrated_frames", uint64_t{0}) >= 1u &&
        st["slam"].value("voxel_count", uint32_t{0}) > 0u &&
        st["cameras"][0].value("frames_processed", uint64_t{0}) >= 4u) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_GE(st["slam"]["integrated_frames"].get<uint64_t>(), 1u);
  ASSERT_GT(st["slam"]["voxel_count"].get<uint32_t>(), 0u);
  EXPECT_GE(st["cameras"][0]["frames_processed"].get<uint64_t>(), 4u);

  const auto cloud_resp = DoHttp(port, "GET", "/api/slam/cloud");
  ASSERT_EQ(cloud_resp.status, 200);
  ASSERT_GE(cloud_resp.body.size(), vision::kSlamCloudHeaderBytes);
  const auto* raw = reinterpret_cast<const uint8_t*>(cloud_resp.body.data());
  uint32_t point_count = 0;
  std::memcpy(&point_count, raw + vision::kSlamCloudOffsetPointCount,
              sizeof(point_count));
  ASSERT_GT(point_count, 0u);
  for (uint32_t i = 0; i < point_count; ++i) {
    const uint8_t* pt = raw + vision::kSlamCloudHeaderBytes +
                        static_cast<size_t>(i) * vision::kSlamCloudPointBytes;
    const uint8_t r = pt[vision::kSlamPointOffsetR];
    const uint8_t g = pt[vision::kSlamPointOffsetG];
    const uint8_t b = pt[vision::kSlamPointOffsetB];
    // Points must carry Frame 1's exact RED color, NOT Frame 4's BLUE!
    EXPECT_GE(r, 200u) << "point " << i << " rgb=(" << int(r) << "," << int(g)
                       << "," << int(b) << ")";
    EXPECT_LE(b, 30u) << "point " << i << " rgb=(" << int(r) << "," << int(g)
                      << "," << int(b) << ")";
  }

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

std::vector<uint8_t> BuildCorruptJsonGlbBytes() {
  constexpr uint32_t kGlbChunkHeaderBytes = 8u;
  constexpr uint32_t kGlbJsonChunkType = 0x4E4F534Au;  // "JSON"
  std::string bad_json = "{corrupt_json";
  while ((bad_json.size() % 4u) != 0u) bad_json.push_back(' ');
  const uint32_t jlen = static_cast<uint32_t>(bad_json.size());
  const uint32_t tlen =
      static_cast<uint32_t>(kGlbHeaderBytes) + kGlbChunkHeaderBytes + jlen;
  std::vector<uint8_t> corrupt_glb;
  AppendLe32(corrupt_glb, kGlbMagic);
  AppendLe32(corrupt_glb, kGlbVersion2);
  AppendLe32(corrupt_glb, tlen);
  AppendLe32(corrupt_glb, jlen);
  AppendLe32(corrupt_glb, kGlbJsonChunkType);
  corrupt_glb.insert(corrupt_glb.end(), bad_json.begin(), bad_json.end());
  return corrupt_glb;
}

TEST(FieldMeshStoreTest,
     RankFieldMeshesForLayoutPrefersMatchingTokensAndFallsBackAlphabetically) {
  auto make_entry = [](std::string name) {
    return FieldMeshEntry{.name = std::move(name)};
  };

  const std::vector<FieldMeshEntry> entries = {
      make_entry("2025_reefscape.glb"),
      make_entry("2026_arena.glb"),
      make_entry("2026_rebuilt_practice.glb"),
      make_entry("2026_rebuilt.glb"),
  };
  const auto ranked = RankFieldMeshesForLayout(
      entries, "2026 FRC Rebuilt Welded", "2026-rebuilt-welded.json");
  ASSERT_EQ(ranked.size(), 4u);
  EXPECT_EQ(ranked[0].name, "2026_rebuilt.glb");
  EXPECT_EQ(ranked[1].name, "2026_rebuilt_practice.glb");
  EXPECT_EQ(ranked[2].name, "2026_arena.glb");
  EXPECT_EQ(ranked[3].name, "2025_reefscape.glb");

  // Alpha<->digit splitting matches "2026Rebuilt.glb" against layout_path stem
  // even when layout_name is empty.
  const std::vector<FieldMeshEntry> camel = {
      make_entry("aaa_other.glb"),
      make_entry("2026Rebuilt.glb"),
  };
  const auto ranked_camel =
      RankFieldMeshesForLayout(camel, "", "/fields/2026-rebuilt-andymark.json");
  ASSERT_EQ(ranked_camel.size(), 2u);
  EXPECT_EQ(ranked_camel[0].name, "2026Rebuilt.glb");

  // When no mesh matches any layout token, preserve deterministic alphabetical
  // order.
  const std::vector<FieldMeshEntry> non_matching = {
      make_entry("zzz_practice.glb"),
      make_entry("2025_reefscape.glb"),
      make_entry("alpha_arena.glb"),
  };
  const auto ranked_fallback = RankFieldMeshesForLayout(
      non_matching, "2026 FRC Rebuilt Welded", "2026-rebuilt-welded.json");
  ASSERT_EQ(ranked_fallback.size(), 3u);
  EXPECT_EQ(ranked_fallback[0].name, "2025_reefscape.glb");
  EXPECT_EQ(ranked_fallback[1].name, "alpha_arena.glb");
  EXPECT_EQ(ranked_fallback[2].name, "zzz_practice.glb");
}

TEST(VisionServerTest,
     AutoSelectsBestValidFieldGlbOnStartupSkipsCorruptAndHonorsExplicitDisable) {
  const auto tmp_dir = TestTempBaseDir() /
                       "theia_auto_default_field_glb_test";
  std::filesystem::remove_all(tmp_dir);
  const auto fields_dir = tmp_dir / "fields";
  std::filesystem::create_directories(fields_dir);

  constexpr size_t kReefscapeExtraPadBytes = 16u;
  constexpr size_t kRebuiltExtraPadBytes = 48u;
  const std::vector<uint8_t> reefscape_glb =
      BuildMinimalValidGlbBytes(kReefscapeExtraPadBytes);
  const std::vector<uint8_t> rebuilt_glb =
      BuildMinimalValidGlbBytes(kRebuiltExtraPadBytes);
  const std::vector<uint8_t> corrupt_json_glb = BuildCorruptJsonGlbBytes();
  const std::vector<uint8_t> bad_magic_glb = {'N', 'O', 'P', 'E', 1, 2,
                                              3,   4,   5,   6,   7, 8};

  auto write_bytes = [](const std::filesystem::path& p,
                        const std::vector<uint8_t>& data) {
    std::ofstream out(p, std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out.is_open()) << p;
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size()));
    ASSERT_TRUE(out.good()) << p;
  };
  // `2026_rebuilt_welded.glb` scores highest (3 tokens: 2026+rebuilt+welded)
  // so startup MUST try it first, reject it cleanly as corrupt, and fall
  // through to `2026_rebuilt.glb` (2 tokens) ahead of `2025_reefscape.glb`.
  write_bytes(fields_dir / "2026_rebuilt_welded.glb", corrupt_json_glb);
  write_bytes(fields_dir / "2026_rebuilt_bad_magic.glb", bad_magic_glb);
  write_bytes(fields_dir / "2025_reefscape.glb", reefscape_glb);
  write_bytes(fields_dir / "2026_rebuilt.glb", rebuilt_glb);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 2;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = tmp_dir / "models";
  cfg.fields_dir = fields_dir;
  // Intentionally leave `cfg.field_3d_path` empty to test zero-flag auto default.
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Startup automatically selected `2026_rebuilt.glb`, serves it at 200, and
  // wired it onto every demo SyntheticCameraSource before starting capture.
  const auto st =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  ASSERT_TRUE(st.contains("field_3d"));
  EXPECT_EQ(st["field_3d"]["active_mesh"], "2026_rebuilt.glb");

  const auto dl = DoHttp(port, "GET", "/api/field/mesh.glb");
  ASSERT_EQ(dl.status, 200);
  EXPECT_NE(dl.headers.find("model/gltf-binary"), std::string::npos);
  ASSERT_EQ(dl.body.size(), rebuilt_glb.size());
  EXPECT_EQ(std::memcmp(dl.body.data(), rebuilt_glb.data(), rebuilt_glb.size()),
            0);

  std::error_code ec;
  const std::string expected_canon_path =
      std::filesystem::weakly_canonical(fields_dir / "2026_rebuilt.glb", ec)
          .string();
  ASSERT_FALSE(ec);
  const auto syn_paths = srv.ActiveSyntheticFieldGlbPathsForTesting();
  ASSERT_EQ(syn_paths.size(), 2u);
  for (const auto& p : syn_paths) {
    EXPECT_EQ(p, expected_canon_path);
  }

  // Explicit `POST /api/field/mesh/select` with `{"mesh":""}` turns the 3D CAD
  // model off cleanly across HTTP and every SyntheticCameraSource.
  const auto clear_resp =
      DoHttp(port, "POST", "/api/field/mesh/select", R"({"mesh":""})");
  ASSERT_EQ(clear_resp.status, 200) << clear_resp.body;
  EXPECT_EQ(nlohmann::json::parse(clear_resp.body)["active_mesh"], "");
  EXPECT_EQ(DoHttp(port, "GET", "/api/field/mesh.glb").status, 404);
  for (const auto& p : srv.ActiveSyntheticFieldGlbPathsForTesting()) {
    EXPECT_TRUE(p.empty()) << "Expected empty GLB path after disable, got " << p;
  }

  // Subsequent `POST /api/layout` (ApplyFieldLayout) must respect the user's
  // explicit off selection and must NOT re-enable a `.glb` mesh.
  const auto layout_resp = DoHttp(port, "POST", "/api/layout",
                                  R"({"preset":"2026-rebuilt-andymark"})");
  ASSERT_EQ(layout_resp.status, 200) << layout_resp.body;
  EXPECT_EQ(
      nlohmann::json::parse(layout_resp.body)["field_3d"]["active_mesh"], "");
  EXPECT_EQ(DoHttp(port, "GET", "/api/field/mesh.glb").status, 404);
  for (const auto& p : srv.ActiveSyntheticFieldGlbPathsForTesting()) {
    EXPECT_TRUE(p.empty());
  }

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, AutoSelectFieldGlbFallbackAndAllCorruptFailClosed) {
  const auto tmp_dir = TestTempBaseDir() /
                       "theia_auto_default_field_glb_corrupt_test";
  std::filesystem::remove_all(tmp_dir);
  const auto fields_dir = tmp_dir / "fields";
  std::filesystem::create_directories(fields_dir);

  const std::vector<uint8_t> corrupt_json_glb = BuildCorruptJsonGlbBytes();
  const std::vector<uint8_t> bad_magic_glb = {'B', 'A', 'D', '!', 0, 1,
                                              2,   3,   4,   5,   6, 7};
  {
    std::ofstream out1(fields_dir / "corrupt_json.glb",
                       std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out1.is_open());
    out1.write(reinterpret_cast<const char*>(corrupt_json_glb.data()),
               static_cast<std::streamsize>(corrupt_json_glb.size()));
    std::ofstream out2(fields_dir / "bad_magic.glb",
                       std::ios::binary | std::ios::trunc);
    ASSERT_TRUE(out2.is_open());
    out2.write(reinterpret_cast<const char*>(bad_magic_glb.data()),
               static_cast<std::streamsize>(bad_magic_glb.size()));
  }

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = tmp_dir / "models";
  cfg.fields_dir = fields_dir;
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // With only corrupt .glb files, startup succeeds cleanly and fails closed to
  // active_mesh == "" (404 on GET /api/field/mesh.glb).
  const auto st0 =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  EXPECT_EQ(st0["field_3d"]["active_mesh"], "");
  EXPECT_EQ(DoHttp(port, "GET", "/api/field/mesh.glb").status, 404);
  ASSERT_EQ(srv.ActiveSyntheticFieldGlbPathsForTesting().size(), 1u);
  EXPECT_TRUE(srv.ActiveSyntheticFieldGlbPathsForTesting()[0].empty());

  // Upload a valid non-matching .glb (without activate=1); because the user has
  // NOT explicitly turned 3D CAD off, ApplyFieldLayout() auto-selects the first
  // valid .glb as a clean fallback.
  const std::vector<uint8_t> valid_glb = BuildMinimalValidGlbBytes();
  ASSERT_EQ(
      DoBinaryPost(port, "/api/field/mesh/upload?filename=2025_reefscape.glb",
                   valid_glb)
          .status,
      200);
  const auto layout_resp = DoHttp(port, "POST", "/api/layout",
                                  R"({"preset":"2026-rebuilt-andymark"})");
  ASSERT_EQ(layout_resp.status, 200) << layout_resp.body;
  EXPECT_EQ(
      nlohmann::json::parse(layout_resp.body)["field_3d"]["active_mesh"],
      "2025_reefscape.glb");
  EXPECT_EQ(DoHttp(port, "GET", "/api/field/mesh.glb").status, 200);
  std::error_code ec;
  const std::string expected_canon_path =
      std::filesystem::weakly_canonical(fields_dir / "2025_reefscape.glb", ec)
          .string();
  ASSERT_FALSE(ec);
  ASSERT_EQ(srv.ActiveSyntheticFieldGlbPathsForTesting().size(), 1u);
  EXPECT_EQ(srv.ActiveSyntheticFieldGlbPathsForTesting()[0],
            expected_canon_path);

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, BundledCatalogLoadsIntoGetApiCatalogAndState) {
  const auto tmp_dir =
      TestTempBaseDir() / "theia_bundled_catalog_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = tmp_dir / "models";
  cfg.fields_dir = tmp_dir / "fields";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  const auto cat_resp = DoHttp(port, "GET", "/api/catalog");
  ASSERT_EQ(cat_resp.status, 200) << cat_resp.body;
  const auto cat_json = nlohmann::json::parse(cat_resp.body);
  ASSERT_TRUE(cat_json.contains("assets"));
  ASSERT_TRUE(cat_json["assets"].is_array());
  EXPECT_GE(cat_json["assets"].size(), 7u);

  bool saw_depth = false;
  bool saw_field = false;
  for (const auto& item : cat_json["assets"]) {
    ASSERT_TRUE(item.is_object());
    EXPECT_TRUE(item["id"].is_string());
    EXPECT_TRUE(item["name"].is_string());
    EXPECT_TRUE(item["display_name"].is_string());
    EXPECT_TRUE(item["description"].is_string());
    EXPECT_TRUE(item["kind"].is_string());
    EXPECT_TRUE(item["runtime"].is_string());
    EXPECT_TRUE(item["target_dir"].is_string());
    EXPECT_TRUE(item["default_sync"].is_boolean());
    EXPECT_TRUE(item["size_bytes"].is_number_unsigned());
    EXPECT_EQ(item["installed"], false);
    EXPECT_EQ(item["state"], "not_installed");
    EXPECT_EQ(item["progress_pct"], 0);
    EXPECT_EQ(item["error"], "");
    EXPECT_TRUE(item["recommended_config"].is_object());
    if (item["id"] == "depth-anything-v2-small-f16p6") saw_depth = true;
    if (item["id"] == "2026-rebuilt-field-glb") saw_field = true;
  }
  EXPECT_TRUE(saw_depth);
  EXPECT_TRUE(saw_field);

  const auto state_json =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  ASSERT_TRUE(state_json.contains("asset_catalog"));
  EXPECT_EQ(state_json["asset_catalog"], cat_json["assets"]);

  srv.Stop();

  // Missing catalog file fails soft cleanly with empty catalog array.
  ServerConfig missing_cfg = cfg;
  missing_cfg.catalog_path = tmp_dir / "nonexistent_catalog.json";
  VisionServer srv2(missing_cfg);
  ASSERT_TRUE(srv2.Start());
  const auto empty_cat = nlohmann::json::parse(
      DoHttp(srv2.bound_port(), "GET", "/api/catalog").body);
  ASSERT_TRUE(empty_cat["assets"].is_array());
  EXPECT_TRUE(empty_cat["assets"].empty());
  srv2.Stop();

  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     CatalogDownloadDirectZipMultiFileAutoActivateAndDeduplicate) {
  const auto tmp_dir =
      TestTempBaseDir() / "theia_catalog_download_ok_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto models_dir = tmp_dir / "models";
  const auto fields_dir = tmp_dir / "fields";

  const std::vector<uint8_t> field_glb = BuildMinimalValidGlbBytes(32u);
  const std::vector<uint8_t> zip_model = BuildTestZipBytes({
      TestZipEntry{"zip_depth.mlpackage/Manifest.json", R"({"root":"m"})"},
      TestZipEntry{"zip_depth.mlpackage/Data/com.apple.CoreML/model.mlmodel",
                   "FAKE_COREML_BYTES_ZIP"},
  });
  const std::string mf_manifest = R"({"fileFormatVersion":"1.0.0"})";
  const std::string mf_model = "FAKE_COREML_MULTIFILE_WEIGHTS_DATA";

  const std::string url_field = "https://example.invalid/assets/2026_rebuilt.glb";
  const std::string url_zip =
      "https://example.invalid/assets/zip_depth.mlpackage.zip";
  const std::string url_mf_manifest =
      "https://example.invalid/assets/multi_depth.mlpackage/Manifest.json";
  const std::string url_mf_model =
      "https://example.invalid/assets/multi_depth.mlpackage/Data/com.apple.CoreML/model.mlmodel";

  const nlohmann::json catalog_doc = {
      {"schema_version", 1},
      {"assets",
       nlohmann::json::array({
           {
               {"id", "test-field-glb"},
               {"name", "2026_rebuilt.glb"},
               {"display_name", "Test 2026 Field"},
               {"description", "Hermetic test field GLB"},
               {"kind", "field_3d"},
               {"runtime", "metal"},
               {"target_dir", "fields"},
               {"default_sync", true},
               {"size_bytes", field_glb.size()},
               {"url", url_field},
               {"sha256", vision::Sha256Hex(field_glb.data(), field_glb.size())},
               {"recommended_config", {{"field_layout", "2026-rebuilt-welded"}}},
           },
           {
               {"id", "test-zip-model"},
               {"name", "zip_depth.mlpackage"},
               {"display_name", "Test Zip Depth"},
               {"description", "Hermetic zipped mlpackage"},
               {"kind", "ml_depth"},
               {"runtime", "coreml"},
               {"target_dir", "models"},
               {"default_sync", true},
               {"size_bytes", zip_model.size()},
               {"archive_url", url_zip},
               {"archive_sha256",
                vision::Sha256Hex(zip_model.data(), zip_model.size())},
               {"archive_size_bytes", zip_model.size()},
               {"recommended_config", {{"runtime", "coreml"}}},
           },
           {
               {"id", "test-multifile-model"},
               {"name", "multi_depth.mlpackage"},
               {"display_name", "Test MultiFile Depth"},
               {"description", "Hermetic multi-file mlpackage"},
               {"kind", "ml_depth"},
               {"runtime", "coreml"},
               {"target_dir", "models"},
               {"default_sync", false},
               {"size_bytes", mf_manifest.size() + mf_model.size()},
               {"recommended_config", {{"runtime", "coreml"}}},
               {"files",
                nlohmann::json::array({
                    {
                        {"rel_path", "Manifest.json"},
                        {"url", url_mf_manifest},
                        {"sha256", vision::Sha256Hex(mf_manifest)},
                        {"size_bytes", mf_manifest.size()},
                    },
                    {
                        {"rel_path", "Data/com.apple.CoreML/model.mlmodel"},
                        {"url", url_mf_model},
                        {"sha256", vision::Sha256Hex(mf_model)},
                        {"size_bytes", mf_model.size()},
                    },
                })},
           },
       })},
  };
  const auto catalog_path = tmp_dir / "catalog.json";
  {
    std::ofstream out(catalog_path, std::ios::trunc);
    ASSERT_TRUE(out.is_open());
    out << catalog_doc.dump(2);
  }

  std::unordered_map<std::string, std::vector<uint8_t>> mock_blobs = {
      {url_field, field_glb},
      {url_zip, zip_model},
      {url_mf_manifest,
       std::vector<uint8_t>(mf_manifest.begin(), mf_manifest.end())},
      {url_mf_model, std::vector<uint8_t>(mf_model.begin(), mf_model.end())},
  };

  // Synchronization barrier to pause the first field download so we can verify
  // concurrent deduplication (HTTP 200) while downloading.
  std::mutex gate_mu;
  std::condition_variable gate_cv;
  bool field_fetch_started = false;
  bool release_field_fetch = false;
  std::atomic<int> field_fetch_count{0};

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = models_dir;
  cfg.fields_dir = fields_dir;
  cfg.catalog_path = catalog_path;
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;
  cfg.catalog_fetch_fn =
      [&](std::string_view url, const std::filesystem::path& dest,
          uint64_t /*expected_size*/, const std::atomic<bool>& cancel_flag,
          const std::function<void(uint64_t)>& on_progress,
          std::string* error) -> bool {
    if (url == url_field) {
      field_fetch_count.fetch_add(1, std::memory_order_relaxed);
      std::unique_lock lk(gate_mu);
      field_fetch_started = true;
      gate_cv.notify_all();
      gate_cv.wait(lk, [&]() {
        return release_field_fetch || cancel_flag.load(std::memory_order_acquire);
      });
      if (cancel_flag.load(std::memory_order_acquire)) {
        if (error) *error = "cancelled";
        return false;
      }
    }
    const auto it = mock_blobs.find(std::string(url));
    if (it == mock_blobs.end()) {
      if (error) *error = "404 mock url not found";
      return false;
    }
    std::ofstream out(dest, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) {
      if (error) *error = "failed opening dest";
      return false;
    }
    out.write(reinterpret_cast<const char*>(it->second.data()),
              static_cast<std::streamsize>(it->second.size()));
    if (!out.good()) {
      if (error) *error = "failed writing dest";
      return false;
    }
    if (on_progress) on_progress(it->second.size());
    return true;
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  auto find_asset = [](const nlohmann::json& assets,
                       std::string_view id) -> nlohmann::json {
    for (const auto& item : assets) {
      if (item.value("id", "") == id) return item;
    }
    return nlohmann::json();
  };
  auto wait_for_asset_state = [&](std::string_view id,
                                  std::string_view expected_state) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(8);
    nlohmann::json item;
    while (std::chrono::steady_clock::now() < deadline) {
      const auto j =
          nlohmann::json::parse(DoHttp(port, "GET", "/api/catalog").body);
      item = find_asset(j["assets"], id);
      if (item.is_object() && item.value("state", "") == expected_state) {
        return item;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    return item;
  };

  // 1. Direct field .glb download: starts with 202, deduplicates with 200 while
  // in-flight, completes to installed, and auto-activates when no mesh active.
  const auto dl1 = DoHttp(port, "POST", "/api/catalog/download",
                          R"({"id":"test-field-glb"})");
  ASSERT_EQ(dl1.status, 202) << dl1.body;
  {
    const auto j1 = nlohmann::json::parse(dl1.body);
    EXPECT_EQ(j1["accepted"], true);
    EXPECT_EQ(j1["asset"]["id"], "test-field-glb");
    EXPECT_EQ(j1["asset"]["state"], "downloading");
  }
  {
    std::unique_lock lk(gate_mu);
    ASSERT_TRUE(gate_cv.wait_for(lk, std::chrono::seconds(5),
                                 [&]() { return field_fetch_started; }));
  }

  // Concurrent duplicate request for same ID returns 200 and does NOT re-fetch.
  const auto dup = DoHttp(port, "POST", "/api/catalog/download",
                          R"({"id":"test-field-glb"})");
  ASSERT_EQ(dup.status, 200) << dup.body;
  EXPECT_EQ(nlohmann::json::parse(dup.body)["asset"]["state"], "downloading");

  {
    std::lock_guard lk(gate_mu);
    release_field_fetch = true;
  }
  gate_cv.notify_all();

  const auto field_done = wait_for_asset_state("test-field-glb", "installed");
  ASSERT_EQ(field_done.value("state", ""), "installed") << field_done.dump();
  EXPECT_EQ(field_done["installed"], true);
  EXPECT_EQ(field_done["progress_pct"], 100);
  EXPECT_EQ(field_done["error"], "");
  EXPECT_EQ(field_fetch_count.load(), 1);

  // Auto-activation runs right after install; wait briefly for active_mesh.
  {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    std::string active_mesh;
    while (std::chrono::steady_clock::now() < deadline) {
      const auto st =
          nlohmann::json::parse(DoHttp(port, "GET", "/api/field/meshes").body);
      active_mesh = st.value("active_mesh", "");
      if (active_mesh == "2026_rebuilt.glb") break;
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    EXPECT_EQ(active_mesh, "2026_rebuilt.glb");
    EXPECT_EQ(DoHttp(port, "GET", "/api/field/mesh.glb").status, 200);
    std::error_code ec;
    const std::string canon_field =
        std::filesystem::weakly_canonical(fields_dir / "2026_rebuilt.glb", ec)
            .string();
    ASSERT_FALSE(ec);
    const auto syn_paths = srv.ActiveSyntheticFieldGlbPathsForTesting();
    ASSERT_EQ(syn_paths.size(), 1u);
    EXPECT_EQ(syn_paths[0], canon_field);
  }

  // Already-installed single download returns 200 without re-fetching.
  const auto already = DoHttp(port, "POST", "/api/catalog/download",
                              R"({"id":"test-field-glb"})");
  ASSERT_EQ(already.status, 200) << already.body;
  EXPECT_EQ(nlohmann::json::parse(already.body)["asset"]["state"], "installed");
  EXPECT_EQ(field_fetch_count.load(), 1);

  // 2. sync_defaults queues ONLY missing default_sync asset (`test-zip-model`),
  // returns 202, and installs the zipped .mlpackage cleanly.
  const auto sync_resp = DoHttp(port, "POST", "/api/catalog/download",
                                R"({"sync_defaults":true})");
  ASSERT_EQ(sync_resp.status, 202) << sync_resp.body;
  const auto zip_done = wait_for_asset_state("test-zip-model", "installed");
  ASSERT_EQ(zip_done.value("state", ""), "installed") << zip_done.dump();
  EXPECT_EQ(zip_done["installed"], true);
  EXPECT_EQ(zip_done["progress_pct"], 100);
  EXPECT_TRUE(std::filesystem::is_regular_file(
      models_dir / "zip_depth.mlpackage" / "Manifest.json"));
  // Non-default asset remains not_installed after sync_defaults.
  const auto cat_after_sync =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/catalog").body);
  EXPECT_EQ(find_asset(cat_after_sync["assets"], "test-multifile-model")
                .value("state", ""),
            "not_installed");
  // Second sync_defaults when all defaults are installed returns 200.
  EXPECT_EQ(DoHttp(port, "POST", "/api/catalog/download",
                   R"({"sync_defaults":true})")
                .status,
            200);

  // 3. Multi-file bundle download (`kMultiFile`): downloads all files, verifies
  // SHA-256 of each, atomically installs bundle, and exposes it in /api/models.
  const auto mf_resp = DoHttp(port, "POST", "/api/catalog/download",
                              R"({"id":"test-multifile-model"})");
  ASSERT_EQ(mf_resp.status, 202) << mf_resp.body;
  const auto mf_done =
      wait_for_asset_state("test-multifile-model", "installed");
  ASSERT_EQ(mf_done.value("state", ""), "installed") << mf_done.dump();
  EXPECT_EQ(mf_done["installed"], true);
  EXPECT_EQ(mf_done["progress_pct"], 100);
  EXPECT_TRUE(std::filesystem::is_regular_file(
      models_dir / "multi_depth.mlpackage" / "Manifest.json"));
  EXPECT_TRUE(std::filesystem::is_regular_file(
      models_dir / "multi_depth.mlpackage" / "Data" / "com.apple.CoreML" /
      "model.mlmodel"));

  const auto models_json =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/models").body);
  bool saw_zip_model = false;
  bool saw_multi_model = false;
  for (const auto& m : models_json["models"]) {
    if (m["name"] == "zip_depth.mlpackage") saw_zip_model = true;
    if (m["name"] == "multi_depth.mlpackage") saw_multi_model = true;
  }
  EXPECT_TRUE(saw_zip_model);
  EXPECT_TRUE(saw_multi_model);

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     CatalogDownloadFailClosedSha256OfflineMatchLockAndInvalidRequests) {
  const auto tmp_dir = TestTempBaseDir() /
                       "theia_catalog_download_fail_closed_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto models_dir = tmp_dir / "models";
  const auto fields_dir = tmp_dir / "fields";

  const std::string good_onnx = "ONNX_MODEL_PAYLOAD_VALID";
  const std::string tampered_onnx = "ONNX_MODEL_PAYLOAD_TAMPERED";
  const std::string url_sha = "https://example.invalid/assets/sha_check.onnx";
  const std::string url_offline =
      "https://example.invalid/assets/offline_retry.onnx";
  const std::string url_lock =
      "https://example.invalid/assets/mid_lock.onnx";

  const nlohmann::json catalog_doc = {
      {"schema_version", 1},
      {"assets",
       nlohmann::json::array({
           {
               {"id", "sha-mismatch-asset"},
               {"name", "sha_check.onnx"},
               {"display_name", "SHA Check"},
               {"description", "Tests fail-closed SHA-256 verification"},
               {"kind", "ml_object"},
               {"runtime", "onnx"},
               {"target_dir", "models"},
               {"default_sync", false},
               {"size_bytes", good_onnx.size()},
               {"url", url_sha},
               {"sha256", vision::Sha256Hex(good_onnx)},
               {"recommended_config", nlohmann::json::object()},
           },
           {
               {"id", "offline-asset"},
               {"name", "offline_retry.onnx"},
               {"display_name", "Offline Retry"},
               {"description", "Tests offline error and retry recovery"},
               {"kind", "ml_object"},
               {"runtime", "onnx"},
               {"target_dir", "models"},
               {"default_sync", true},
               {"size_bytes", good_onnx.size()},
               {"url", url_offline},
               {"sha256", vision::Sha256Hex(good_onnx)},
               {"recommended_config", nlohmann::json::object()},
           },
           {
               {"id", "mid-lock-asset"},
               {"name", "mid_lock.onnx"},
               {"display_name", "Mid Lock"},
               {"description", "Tests commit_gate Match Lock abort"},
               {"kind", "ml_object"},
               {"runtime", "onnx"},
               {"target_dir", "models"},
               {"default_sync", false},
               {"size_bytes", good_onnx.size()},
               {"url", url_lock},
               {"sha256", vision::Sha256Hex(good_onnx)},
               {"recommended_config", nlohmann::json::object()},
           },
       })},
  };
  const auto catalog_path = tmp_dir / "catalog.json";
  {
    std::ofstream out(catalog_path, std::ios::trunc);
    ASSERT_TRUE(out.is_open());
    out << catalog_doc.dump(2);
  }

  std::atomic<bool> offline_mode{true};
  std::mutex lock_gate_mu;
  std::condition_variable lock_gate_cv;
  bool mid_lock_started = false;
  bool mid_lock_release = false;

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = models_dir;
  cfg.fields_dir = fields_dir;
  cfg.catalog_path = catalog_path;
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;
  cfg.catalog_fetch_fn =
      [&](std::string_view url, const std::filesystem::path& dest,
          uint64_t /*expected_size*/, const std::atomic<bool>& cancel_flag,
          const std::function<void(uint64_t)>& /*on_progress*/,
          std::string* error) -> bool {
    if (url == url_offline && offline_mode.load(std::memory_order_acquire)) {
      if (error) *error = "curl: (6) Could not resolve host: example.invalid";
      return false;
    }
    if (url == url_lock) {
      std::unique_lock lk(lock_gate_mu);
      mid_lock_started = true;
      lock_gate_cv.notify_all();
      lock_gate_cv.wait(lk, [&]() {
        return mid_lock_release || cancel_flag.load(std::memory_order_acquire);
      });
      if (cancel_flag.load(std::memory_order_acquire)) {
        if (error) *error = "cancelled";
        return false;
      }
    }
    const std::string& payload =
        (url == url_sha) ? tampered_onnx : good_onnx;
    std::ofstream out(dest, std::ios::binary | std::ios::trunc);
    if (!out.is_open()) return false;
    out.write(payload.data(), static_cast<std::streamsize>(payload.size()));
    return out.good();
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  auto wait_for_asset_state = [&](std::string_view id,
                                  std::string_view expected_state) {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(8);
    nlohmann::json item;
    while (std::chrono::steady_clock::now() < deadline) {
      const auto j =
          nlohmann::json::parse(DoHttp(port, "GET", "/api/catalog").body);
      for (const auto& a : j["assets"]) {
        if (a.value("id", "") == id) {
          item = a;
          break;
        }
      }
      if (item.is_object() && item.value("state", "") == expected_state) {
        return item;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    return item;
  };

  // 1. Invalid requests -> 400, unknown ID -> 404, cross-origin -> 403.
  EXPECT_EQ(DoHttp(port, "POST", "/api/catalog/download", "not-json").status,
            400);
  EXPECT_EQ(DoHttp(port, "POST", "/api/catalog/download", "[]").status, 400);
  EXPECT_EQ(DoHttp(port, "POST", "/api/catalog/download", "{}").status, 400);
  EXPECT_EQ(DoHttp(port, "POST", "/api/catalog/download", R"({"id":""})").status,
            400);
  EXPECT_EQ(DoHttp(port, "POST", "/api/catalog/download",
                   R"({"sync_defaults":false})")
                .status,
            400);
  EXPECT_EQ(DoHttp(port, "POST", "/api/catalog/download",
                   R"({"id":"offline-asset","sync_defaults":true})")
                .status,
            400);
  EXPECT_EQ(DoHttp(port, "POST", "/api/catalog/download",
                   R"({"id":"does-not-exist"})")
                .status,
            404);
  EXPECT_EQ(DoHttp(port, "POST", "/api/catalog/download",
                   R"({"id":"offline-asset"})",
                   "Origin: https://evil.example\r\n")
                .status,
            403);

  // 2. SHA-256 mismatch fails closed: state == "error", nothing installed,
  // zero leaked staging files.
  ASSERT_EQ(DoHttp(port, "POST", "/api/catalog/download",
                   R"({"id":"sha-mismatch-asset"})")
                .status,
            202);
  const auto sha_err = wait_for_asset_state("sha-mismatch-asset", "error");
  ASSERT_EQ(sha_err.value("state", ""), "error") << sha_err.dump();
  EXPECT_EQ(sha_err["installed"], false);
  EXPECT_EQ(sha_err["progress_pct"], 0);
  EXPECT_FALSE(sha_err.value("error", "").empty());
  EXPECT_FALSE(std::filesystem::exists(models_dir / "sha_check.onnx"));
  if (std::filesystem::exists(models_dir)) {
    for (const auto& entry : std::filesystem::directory_iterator(models_dir)) {
      EXPECT_FALSE(entry.path().filename().string().starts_with(".catalog-"))
          << "Leaked staging artifact: " << entry.path();
    }
  }

  // 3. Offline error surfaces clearly and recovers cleanly on retry.
  ASSERT_EQ(DoHttp(port, "POST", "/api/catalog/download",
                   R"({"id":"offline-asset"})")
                .status,
            202);
  const auto off_err = wait_for_asset_state("offline-asset", "error");
  ASSERT_EQ(off_err.value("state", ""), "error") << off_err.dump();
  EXPECT_NE(off_err.value("error", "").find("Could not resolve host"),
            std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(models_dir / "offline_retry.onnx"));

  offline_mode.store(false, std::memory_order_release);
  ASSERT_EQ(DoHttp(port, "POST", "/api/catalog/download",
                   R"({"id":"offline-asset"})")
                .status,
            202);
  const auto off_ok = wait_for_asset_state("offline-asset", "installed");
  ASSERT_EQ(off_ok.value("state", ""), "installed") << off_ok.dump();
  EXPECT_EQ(off_ok["installed"], true);
  EXPECT_EQ(off_ok["error"], "");
  EXPECT_TRUE(std::filesystem::is_regular_file(models_dir / "offline_retry.onnx"));

  // 4. Match Lock enabled mid-download aborts commit atomically, and Match Lock
  // rejects new download requests with HTTP 423.
  ASSERT_EQ(DoHttp(port, "POST", "/api/catalog/download",
                   R"({"id":"mid-lock-asset"})")
                .status,
            202);
  {
    std::unique_lock lk(lock_gate_mu);
    ASSERT_TRUE(lock_gate_cv.wait_for(lk, std::chrono::seconds(5),
                                      [&]() { return mid_lock_started; }));
  }
  ASSERT_EQ(DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
                .status,
            200);
  EXPECT_EQ(DoHttp(port, "POST", "/api/catalog/download",
                   R"({"id":"sha-mismatch-asset"})")
                .status,
            423);
  EXPECT_EQ(DoHttp(port, "POST", "/api/catalog/download",
                   R"({"sync_defaults":true})")
                .status,
            423);
  {
    std::lock_guard lk(lock_gate_mu);
    mid_lock_release = true;
  }
  lock_gate_cv.notify_all();

  const auto lock_aborted = wait_for_asset_state("mid-lock-asset", "error");
  ASSERT_EQ(lock_aborted.value("state", ""), "error") << lock_aborted.dump();
  EXPECT_EQ(lock_aborted["installed"], false);
  EXPECT_NE(lock_aborted.value("error", "").find("Match Lock"),
            std::string::npos);
  EXPECT_FALSE(std::filesystem::exists(models_dir / "mid_lock.onnx"));

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     ConfigurablePoseValidationAndSingleTagTrustHttpPersistenceAndRejection) {
  const auto tmp_dir = TestTempBaseDir() /
                       "theia_pose_validation_trust_http_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto cfg_path = tmp_dir / "vision_config.json";

  SeededCameraConfig cam;
  cam.stable_key = "sim:front";
  cam.name = "front";
  cam.width = 640;
  cam.height = 360;
  cam.fps = 40.0;
  cam.has_camera_model = true;
  cam.camera_model = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 180.0, 640, 360);
  cam.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.45, 0.0, -5.0, 0.0);

  auto make_server_cfg = [&](bool load_persisted) {
    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = true;
    cfg.sim_mode = true;
    cfg.sim_rasterize = false;
    cfg.sim_require_external_truth = true;
    cfg.field_layout_path = "demo-arena";
    cfg.config_path = cfg_path;
    cfg.record_dir = tmp_dir / "rec";
    cfg.models_dir = tmp_dir / "models";
    cfg.fields_dir = tmp_dir / "fields";
    cfg.load_persisted_config = load_persisted;
    cfg.nt4_config.enabled = false;
    cfg.seeded_cameras = {cam};
    // Expose only Tag #2 (directly ahead at x=6.0, y=4.0, z=1.05) so every
    // frame is deterministically a clean single-tag detection.
    cfg.sim_truth_provider = [](const std::string& /*cam_name*/,
                                int64_t capture_ns) -> SimTruthSample {
      SimTruthSample s;
      s.active = true;
      s.robot_pose = Pose3d::FromSE3(MakeFieldRobotPose(2.5, 4.0, 0.0, 0.0));
      s.visible_tag_mask = (1ULL << 2);
      s.occlusion_active = true;
      s.truth_time_ns = capture_ns;
      return s;
    };
    return cfg;
  };

  {
    VisionServer srv(make_server_cfg(/*load_persisted=*/false));
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();
    const std::string cam_cfg_url = "/api/cameras/sim%3Afront/config";

    auto wait_for_camera_trust = [&](std::string_view expected_trust,
                                     bool expected_valid,
                                     uint64_t min_seq = 0) {
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(8);
      nlohmann::json st;
      while (std::chrono::steady_clock::now() < deadline) {
        st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
        const auto& res = st["cameras"][0]["latest_result"];
        if (res.is_object() && res.contains("pose") && res["pose"].is_object()) {
          const uint64_t seq = res.value("sequence", uint64_t{0});
          if (seq > min_seq && res.value("pose_trust", "") == expected_trust &&
              res["pose"].value("valid", !expected_valid) == expected_valid) {
            return st;
          }
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(15));
      }
      return st;
    };

    // 1. Initial single-tag pose succeeds with default pose-gate values.
    const auto st0 = wait_for_camera_trust("single_tag_low_trust", true);
    ASSERT_EQ(st0["cameras"][0]["latest_result"]["pose_trust"],
              "single_tag_low_trust");
    ASSERT_EQ(st0["cameras"][0]["latest_result"]["pose"]["valid"], true);
    ASSERT_EQ(st0["cameras"][0]["latest_result"]["pose"]["tag_count"], 1);
    const auto& det0 = st0["cameras"][0]["detector"];
    EXPECT_DOUBLE_EQ(det0["max_single_tag_ambiguity"].get<double>(),
                     vision::kDefaultMaxSingleTagAmbiguity);
    EXPECT_DOUBLE_EQ(det0["high_ambiguity_warning_threshold"].get<double>(),
                     vision::kDefaultHighAmbiguityWarningThreshold);
    EXPECT_EQ(det0["reject_single_tag_poses"].get<bool>(), false);
    EXPECT_DOUBLE_EQ(det0["single_tag_trust_scale"].get<double>(),
                     vision::kDefaultSingleTagTrustScale);
    EXPECT_DOUBLE_EQ(det0["max_tag_range_m"].get<double>(),
                     vision::kDefaultMaxTagRangeM);
    EXPECT_DOUBLE_EQ(det0["max_reproj_error_px"].get<double>(),
                     vision::kDefaultMaxReprojErrorPx);

    // 2. Fail closed with HTTP 400 on out-of-range or wrong-typed patches
    // (both in `detector` and in `pipeline_stages` apriltag config).
    for (const char* bad_body : {
             R"({"detector":{"max_single_tag_ambiguity":0.005}})",
             R"({"detector":{"max_single_tag_ambiguity":1.5}})",
             R"({"detector":{"max_single_tag_ambiguity":"bad"}})",
             R"({"detector":{"high_ambiguity_warning_threshold":-0.1}})",
             R"({"detector":{"high_ambiguity_warning_threshold":1.2}})",
             R"({"detector":{"reject_single_tag_poses":"yes"}})",
             R"({"detector":{"single_tag_trust_scale":0.01}})",
             R"({"detector":{"single_tag_trust_scale":1.5}})",
             R"({"detector":{"max_tag_range_m":0.2}})",
             R"({"detector":{"max_tag_range_m":25.0}})",
             R"({"detector":{"max_reproj_error_px":0.1}})",
             R"({"detector":{"max_reproj_error_px":30.0}})",
             R"({"pipeline_stages":[{"id":"apriltag","kind":"apriltag","enabled":true,"config":{"single_tag_trust_scale":2.0}}]})",
             R"({"pipeline_stages":[{"id":"apriltag","kind":"apriltag","enabled":true,"config":{"max_tag_range_m":0.1}}]})",
         }) {
      EXPECT_EQ(DoHttp(port, "POST", cam_cfg_url, bad_body).status, 400)
          << "Expected 400 for body: " << bad_body;
    }

    // 3. Patch all 6 pose-validation & single-tag trust fields cleanly and
    // verify `reject_single_tag_poses: true` produces `pose.valid == false`
    // and `pose_trust == "single_tag_rejected"` on the single-tag scene.
    const uint64_t seq_before_reject =
        st0["cameras"][0]["latest_result"].value("sequence", uint64_t{0});
    const nlohmann::json valid_patch = {
        {"detector",
         {
             {"max_single_tag_ambiguity", 0.42},
             {"high_ambiguity_warning_threshold", 0.22},
             {"reject_single_tag_poses", true},
             {"single_tag_trust_scale", 0.75},
             {"max_tag_range_m", 12.0},
             {"max_reproj_error_px", 6.5},
         }},
    };
    const auto patch_resp =
        DoHttp(port, "POST", cam_cfg_url, valid_patch.dump());
    ASSERT_EQ(patch_resp.status, 200) << patch_resp.body;

    const auto st_rej =
        wait_for_camera_trust("single_tag_rejected", false, seq_before_reject);
    const auto& det1 = st_rej["cameras"][0]["detector"];
    EXPECT_DOUBLE_EQ(det1["max_single_tag_ambiguity"].get<double>(), 0.42);
    EXPECT_DOUBLE_EQ(det1["high_ambiguity_warning_threshold"].get<double>(),
                     0.22);
    EXPECT_EQ(det1["reject_single_tag_poses"].get<bool>(), true);
    EXPECT_DOUBLE_EQ(det1["single_tag_trust_scale"].get<double>(), 0.75);
    EXPECT_DOUBLE_EQ(det1["max_tag_range_m"].get<double>(), 12.0);
    EXPECT_DOUBLE_EQ(det1["max_reproj_error_px"].get<double>(), 6.5);

    EXPECT_EQ(st_rej["cameras"][0]["latest_result"]["pose_trust"],
              "single_tag_rejected");
    EXPECT_EQ(st_rej["cameras"][0]["latest_result"]["pose"]["valid"], false);
    EXPECT_EQ(st_rej["cameras"][0]["latest_result"]["is_single_tag"], true);
    // Fusion must also fail closed when the sole camera is single_tag_rejected.
    const auto deadline_f =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    bool fusion_invalid = false;
    while (std::chrono::steady_clock::now() < deadline_f) {
      const auto sf =
          nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
      if (!sf["fusion"].value("valid", true)) {
        fusion_invalid = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    EXPECT_TRUE(fusion_invalid);

    // 4. Per-stage `apriltag` config override can re-enable single-tag poses
    // and override `single_tag_trust_scale` independently of camera detector.
    const uint64_t seq_before_stage =
        st_rej["cameras"][0]["latest_result"].value("sequence", uint64_t{0});
    const nlohmann::json stage_override = {
        {"pipeline_stages",
         nlohmann::json::array({
             {{"id", "apriltag"},
              {"kind", "apriltag"},
              {"enabled", true},
              {"config",
               {{"reject_single_tag_poses", false},
                {"single_tag_trust_scale", 0.85}}}},
         })},
    };
    ASSERT_EQ(DoHttp(port, "POST", cam_cfg_url, stage_override.dump()).status,
              200);
    const auto st_stage =
        wait_for_camera_trust("single_tag_low_trust", true, seq_before_stage);
    EXPECT_EQ(st_stage["cameras"][0]["latest_result"]["pose_trust"],
              "single_tag_low_trust");
    EXPECT_EQ(st_stage["cameras"][0]["latest_result"]["pose"]["valid"], true);

    // 5. Save config to disk and verify round-trip persistence across restart.
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
    srv.Stop();
  }

  {
    VisionServer srv_restarted(make_server_cfg(/*load_persisted=*/true));
    ASSERT_TRUE(srv_restarted.Start());
    const auto st_reloaded = nlohmann::json::parse(
        DoHttp(srv_restarted.bound_port(), "GET", "/api/state").body);
    const auto& det = st_reloaded["cameras"][0]["detector"];
    EXPECT_DOUBLE_EQ(det["max_single_tag_ambiguity"].get<double>(), 0.42);
    EXPECT_DOUBLE_EQ(det["high_ambiguity_warning_threshold"].get<double>(),
                     0.22);
    EXPECT_EQ(det["reject_single_tag_poses"].get<bool>(), true);
    EXPECT_DOUBLE_EQ(det["single_tag_trust_scale"].get<double>(), 0.75);
    EXPECT_DOUBLE_EQ(det["max_tag_range_m"].get<double>(), 12.0);
    EXPECT_DOUBLE_EQ(det["max_reproj_error_px"].get<double>(), 6.5);
    ASSERT_EQ(st_reloaded["cameras"][0]["pipeline_stages"].size(), 1u);
    const auto& stage_cfg =
        st_reloaded["cameras"][0]["pipeline_stages"][0]["config"];
    EXPECT_EQ(stage_cfg["reject_single_tag_poses"].get<bool>(), false);
    EXPECT_DOUBLE_EQ(stage_cfg["single_tag_trust_scale"].get<double>(), 0.85);
    srv_restarted.Stop();
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST(MacOsHostnameAndNt4DiagnosticsTest,
     HostnameCandidatesAndBonjourHostHeader) {
  const std::array<std::string_view, 2> dhcp_and_bonjour = {
      "outlierss-Mini.lan",
      "outlierss-Mac-mini",
  };
  // Bonjour LocalHostName forms are accepted case-insensitively even when
  // DHCP overrides kernel gethostname() to `.lan`.
  EXPECT_TRUE(IsAllowedHostnameForCandidates("outlierss-mac-mini.local",
                                             dhcp_and_bonjour));
  EXPECT_TRUE(IsAllowedHostnameForCandidates("outlierss-mac-mini",
                                             dhcp_and_bonjour));
  EXPECT_TRUE(IsAllowedHostnameForCandidates("OUTLIERSS-MAC-MINI.LOCAL.",
                                             dhcp_and_bonjour));
  // Kernel DHCP hostname forms (FQDN, short label, short.local) remain valid.
  EXPECT_TRUE(IsAllowedHostnameForCandidates("outlierss-mini.lan",
                                             dhcp_and_bonjour));
  EXPECT_TRUE(
      IsAllowedHostnameForCandidates("outlierss-mini", dhcp_and_bonjour));
  EXPECT_TRUE(IsAllowedHostnameForCandidates("outlierss-mini.local",
                                             dhcp_and_bonjour));
  // Unrelated / adversarial / malformed hosts still fail closed.
  EXPECT_FALSE(IsAllowedHostnameForCandidates("evil.com", dhcp_and_bonjour));
  EXPECT_FALSE(
      IsAllowedHostnameForCandidates("other-mini.local", dhcp_and_bonjour));
  EXPECT_FALSE(IsAllowedHostnameForCandidates(
      "outlierss-mac-mini.local.evil.com", dhcp_and_bonjour));
  EXPECT_FALSE(IsAllowedHostnameForCandidates("", dhcp_and_bonjour));
  EXPECT_FALSE(IsAllowedHostnameForCandidates(".", dhcp_and_bonjour));
  EXPECT_FALSE(IsAllowedHostnameForCandidates("localhost.local", {}));

  // Verify live VisionServer Host header enforcement with Bonjour hostname.
  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = false;
  scfg.enumerate_devices_fn = []() { return std::vector<CaptureDevice>{}; };
  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  ASSERT_GT(port, 0);

  auto get_with_host = [&](const std::string& host_hdr) {
    HttpResponse res;
    const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return res;
    timeval tv{.tv_sec = 2, .tv_usec = 0};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      ::close(fd);
      return res;
    }
    const std::string req = "GET /api/state HTTP/1.1\r\nHost: " + host_hdr +
                            "\r\nConnection: close\r\n\r\n";
    ::send(fd, req.data(), req.size(), 0);
    std::string raw;
    char buf[4096];
    for (;;) {
      const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
      if (n <= 0) break;
      raw.append(buf, static_cast<size_t>(n));
    }
    ::close(fd);
    const auto sep = raw.find("\r\n\r\n");
    if (sep == std::string::npos) return res;
    res.headers = raw.substr(0, sep);
    res.body = raw.substr(sep + 4);
    const auto sp1 = res.headers.find(' ');
    if (sp1 != std::string::npos) {
      res.status = std::stoi(res.headers.substr(sp1 + 1, 3));
    }
    return res;
  };

  EXPECT_EQ(get_with_host("evil.com:" + std::to_string(port)).status, 403);
  EXPECT_EQ(get_with_host("other-mini.local:" + std::to_string(port)).status,
            403);

  const std::string bonjour_name = GetMacOsLocalHostName();
  if (!bonjour_name.empty()) {
    EXPECT_EQ(get_with_host(bonjour_name + ".local:" + std::to_string(port))
                  .status,
              200);
    EXPECT_EQ(get_with_host(bonjour_name + ":" + std::to_string(port)).status,
              200);
  }
  srv.Stop();
}

TEST(MacOsHostnameAndNt4DiagnosticsTest,
     Nt4DisconnectedWarningLocalNetworkPrivacyHint) {
  constexpr std::string_view kPrivacyHint =
      "System Settings → Privacy & Security → Local Network → FRCVisionServer";
  for (int err : {EHOSTUNREACH, EPERM, EACCES}) {
    const std::string w =
        BuildNt4DisconnectedWarning("10.56.87.2:5810", err, /*is_macos=*/true);
    EXPECT_NE(w.find("10.56.87.2:5810"), std::string::npos);
    EXPECT_NE(w.find("check robot power/network"), std::string::npos);
    EXPECT_NE(w.find(kPrivacyHint), std::string::npos)
        << "Expected macOS Local Network privacy hint for errno=" << err;
  }

  // Non-privacy errors, loopback targets, and non-macOS hosts emit standard
  // offline warning without the macOS Local Network privacy hint.
  for (int err : {0, ECONNREFUSED, ETIMEDOUT}) {
    const std::string w =
        BuildNt4DisconnectedWarning("10.56.87.2:5810", err, /*is_macos=*/true);
    EXPECT_EQ(w.find(kPrivacyHint), std::string::npos);
    EXPECT_NE(w.find("robot code offline or network disconnected"),
              std::string::npos);
  }
  for (std::string_view loopback_addr :
       {"127.0.0.1:5810", "localhost:5810", "[::1]:5810"}) {
    const std::string w = BuildNt4DisconnectedWarning(
        loopback_addr, EHOSTUNREACH, /*is_macos=*/true);
    EXPECT_EQ(w.find(kPrivacyHint), std::string::npos) << loopback_addr;
  }
  const std::string linux_w = BuildNt4DisconnectedWarning(
      "10.56.87.2:5810", EHOSTUNREACH, /*is_macos=*/false);
  EXPECT_EQ(linux_w.find(kPrivacyHint), std::string::npos);
}

TEST(MacOsHostnameAndNt4DiagnosticsTest,
     PostApiNt4AutoClearsDefaultLoopbackHostOnTeamPatch) {
  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = false;
  scfg.nt4_config.server_host = "127.0.0.1";
  scfg.nt4_config.server_port = 5810;
  scfg.nt4_config.team_number = 0;
  scfg.enumerate_devices_fn = []() { return std::vector<CaptureDevice>{}; };

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  ASSERT_GT(port, 0);

  // Initial state starts pinned to default loopback.
  const auto st0 = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  EXPECT_EQ(st0["nt4"]["server_host"], "127.0.0.1");
  EXPECT_EQ(st0["nt4"]["resolved_address"], "127.0.0.1:5810");

  // Team-only patch with default 127.0.0.1 clears server_host so team resolves
  // immediately to 10.TE.AM.2.
  const auto r1 = DoHttp(port, "POST", "/api/nt4", R"({"team_number":5687})");
  ASSERT_EQ(r1.status, 200) << r1.body;
  const auto st1 = nlohmann::json::parse(r1.body);
  EXPECT_EQ(st1["nt4"]["server_host"], "");
  EXPECT_EQ(st1["nt4"]["team_number"], 5687);
  EXPECT_EQ(st1["nt4"]["resolved_address"], "10.56.87.2:5810");

  // Team-only patch with "LOCALHOST" also clears server_host case-insensitively.
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/nt4", R"({"server_host":"LOCALHOST"})").status,
      200);
  const auto r2 = DoHttp(port, "POST", "/api/nt4", R"({"team_number":254})");
  ASSERT_EQ(r2.status, 200) << r2.body;
  const auto st2 = nlohmann::json::parse(r2.body);
  EXPECT_EQ(st2["nt4"]["server_host"], "");
  EXPECT_EQ(st2["nt4"]["team_number"], 254);
  EXPECT_EQ(st2["nt4"]["resolved_address"], "10.2.54.2:5810");

  // Explicit loopback override sent alongside team_number is preserved.
  const auto r3 = DoHttp(
      port, "POST", "/api/nt4",
      R"({"team_number":5687,"server_host":"127.0.0.1"})");
  ASSERT_EQ(r3.status, 200) << r3.body;
  const auto st3 = nlohmann::json::parse(r3.body);
  EXPECT_EQ(st3["nt4"]["server_host"], "127.0.0.1");
  EXPECT_EQ(st3["nt4"]["team_number"], 5687);
  EXPECT_EQ(st3["nt4"]["resolved_address"], "127.0.0.1:5810");

  // Setting team_number to 0 does not clear loopback server_host.
  const auto r4 = DoHttp(port, "POST", "/api/nt4", R"({"team_number":0})");
  ASSERT_EQ(r4.status, 200) << r4.body;
  const auto st4 = nlohmann::json::parse(r4.body);
  EXPECT_EQ(st4["nt4"]["server_host"], "127.0.0.1");

  // Non-loopback explicit server_host is preserved on team-only patches.
  ASSERT_EQ(DoHttp(port, "POST", "/api/nt4",
                   R"({"server_host":"192.168.1.50"})")
                .status,
            200);
  const auto r5 = DoHttp(port, "POST", "/api/nt4", R"({"team_number":1114})");
  ASSERT_EQ(r5.status, 200) << r5.body;
  const auto st5 = nlohmann::json::parse(r5.body);
  EXPECT_EQ(st5["nt4"]["server_host"], "192.168.1.50");
  EXPECT_EQ(st5["nt4"]["team_number"], 1114);
  EXPECT_EQ(st5["nt4"]["resolved_address"], "192.168.1.50:5810");

  srv.Stop();
}

namespace {

class StubLiveCameraSource final : public CameraSource {
 public:
  StubLiveCameraSource(CameraSourceConfig cfg,
                       std::shared_ptr<std::atomic<int>> active_counter)
      : cfg_(std::move(cfg)),
        active_(std::move(active_counter)),
        mode_{cfg_.width, cfg_.height, cfg_.fps, cfg_.format} {}
  ~StubLiveCameraSource() override { Stop(); }

  uint32_t camera_id() const override { return cfg_.camera_id; }
  std::string device_id() const override { return cfg_.device_path; }
  std::string name() const override { return cfg_.name; }
  std::string stable_key() const override { return cfg_.stable_key; }
  std::string usb_port() const override { return cfg_.usb_port; }
  std::vector<CameraMode> SupportedModes() const override { return {mode_}; }
  CameraMode CurrentMode() const override { return mode_; }
  bool SetMode(const CameraMode& m) override {
    mode_ = m;
    return true;
  }
  CameraControls GetControls() const override { return cfg_.controls; }
  bool SetControls(const CameraControls& c) override {
    cfg_.controls = c;
    return true;
  }
  void SetFrameCallback(FrameCallback) override {}
  void SetConnectionCallback(ConnectionCallback) override {}
  bool Start() override {
    if (!running_.exchange(true, std::memory_order_acq_rel) && active_) {
      active_->fetch_add(1, std::memory_order_acq_rel);
    }
    return true;
  }
  void Stop() override {
    if (running_.exchange(false, std::memory_order_acq_rel) && active_) {
      active_->fetch_sub(1, std::memory_order_acq_rel);
    }
  }
  bool IsRunning() const override {
    return running_.load(std::memory_order_acquire);
  }
  bool IsConnected() const override {
    return running_.load(std::memory_order_acquire);
  }
  CameraFault fault() const override { return CameraFault::kNone; }

 private:
  CameraSourceConfig cfg_;
  std::shared_ptr<std::atomic<int>> active_;
  CameraMode mode_;
  std::atomic<bool> running_{false};
};

CalibrationRecord MakeTestCalibrationRecord(uint32_t w, uint32_t h) {
  CalibrationRecord rec;
  rec.camera_model = gpu_apriltags::CameraModel::make_pinhole(
      700.0, 700.0, static_cast<double>(w) * 0.5, static_cast<double>(h) * 0.5,
      w, h);
  rec.reproj_error_px = 0.21;
  rec.quality_label = "Good";
  rec.timestamp_iso = CurrentUtcIso8601();
  rec.sample_count = 24;
  return rec;
}

}  // namespace

TEST(CameraRebindAndOfflinePruningTest,
     StartupAndHotplugOneToOnePortMoveRebind) {
  const auto tmp_dir =
      TestTempBaseDir() /
      ("theia_rebind_1to1_" + std::to_string(steady_now_ns()));
  std::filesystem::create_directories(tmp_dir);

  VisionConfig initial_cfg;
  initial_cfg.nt4.enabled = false;

  // Legacy saved Front_Right without explicit hardware_id (derived from key).
  CameraConfigEntry front_right;
  front_right.stable_key = "0x21140000af12076";
  front_right.name = "Front_Right";
  front_right.usb_port = "USB-A";
  front_right.enabled = true;
  front_right.requested_mode = CameraMode{1280, 720, 60.0, PixelFormat::kGray8};
  front_right.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.31, -0.22, 0.55, 0.0, -10.0, -25.0);
  front_right.calibrations["1280x720"] = MakeTestCalibrationRecord(1280, 720);
  front_right.controls.exposure_ms = 3.5;
  front_right.latency_offset_ms = 12.5;
  front_right.detector.quad_decimate = 2.0f;
  front_right.stream.max_fps = 12.0;
  initial_cfg.cameras[front_right.stable_key] = front_right;

  // Configured Front_Left (absent at boot, hotplugged later to a new port).
  CameraConfigEntry front_left;
  front_left.stable_key = "0x21210000edc2076";
  front_left.name = "Front_Left";
  front_left.usb_port = "USB-L1";
  front_left.enabled = true;
  front_left.requested_mode = CameraMode{1280, 720, 60.0, PixelFormat::kGray8};
  front_left.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.28, 0.24, 0.52, 0.0, -8.0, 22.0);
  front_left.calibrations["1280x720"] = MakeTestCalibrationRecord(1280, 720);
  initial_cfg.cameras[front_left.stable_key] = front_left;

  // Unconfigured bench camera (no extrinsics, no calibrations) -> auto-pruned.
  CameraConfigEntry bench_cam;
  bench_cam.stable_key = "0x1111000012345678";
  bench_cam.name = "BenchTestCam";
  bench_cam.usb_port = "USB-Bench";
  bench_cam.enabled = true;
  bench_cam.extrinsics = std::nullopt;
  initial_cfg.cameras[bench_cam.stable_key] = bench_cam;

  const auto cfg_path = tmp_dir / "vision_config.json";
  std::string save_err;
  ASSERT_TRUE(SaveToFile(cfg_path, initial_cfg, &save_err)) << save_err;

  std::mutex devs_mu;
  std::vector<CaptureDevice> current_devs;
  {
    CaptureDevice fr_moved;
    fr_moved.id = "0x21240000af12076";
    fr_moved.stable_key = "0x21240000af12076";
    fr_moved.name = "OV9281";
    fr_moved.usb_port = "USB-B";
    fr_moved.hardware_id = "usb:0af1:2076";
    current_devs.push_back(std::move(fr_moved));
  }
  auto active_sources = std::make_shared<std::atomic<int>>(0);

  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.load_persisted_config = true;
  scfg.config_path = cfg_path;
  scfg.record_dir = tmp_dir / "rec";
  scfg.nt4_config.enabled = false;
  scfg.enumerate_devices_fn = [&]() {
    std::lock_guard lk(devs_mu);
    return current_devs;
  };
  scfg.camera_source_factory = [active_sources](const CameraSourceConfig& c) {
    return std::make_unique<StubLiveCameraSource>(c, active_sources);
  };

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  ASSERT_GT(port, 0);

  // 1. Boot-time 1-to-1 rebind + unconfigured bench pruning.
  const auto st0 = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  ASSERT_EQ(st0["cameras"].size(), 2u) << st0["cameras"].dump();
  EXPECT_EQ(FindCameraJson(st0, "0x21140000af12076"), nullptr);
  EXPECT_EQ(FindCameraJson(st0, "0x1111000012345678"), nullptr);
  for (const auto& w : st0["config_warnings"]) {
    EXPECT_EQ(w.get<std::string>().find("0x1111000012345678"),
              std::string::npos)
        << "Auto-pruned bench camera should not leave stale config_warnings";
  }

  const auto* fr0 = FindCameraJson(st0, "0x21240000af12076");
  ASSERT_NE(fr0, nullptr);
  EXPECT_EQ((*fr0)["name"], "Front_Right");
  EXPECT_EQ((*fr0)["usb_port"], "USB-B");
  EXPECT_EQ((*fr0)["hardware_id"], "usb:0af1:2076");
  EXPECT_FALSE((*fr0)["persisted_offline"].get<bool>());
  EXPECT_TRUE((*fr0)["port_swapped"].get<bool>());
  EXPECT_TRUE((*fr0)["extrinsics_valid"].get<bool>());
  EXPECT_NEAR((*fr0)["extrinsics"]["x_m"].get<double>(), 0.31, 1e-6);
  EXPECT_TRUE((*fr0)["calibrations"].contains("1280x720"));
  EXPECT_DOUBLE_EQ((*fr0)["latency_offset_ms"].get<double>(), 12.5);
  EXPECT_DOUBLE_EQ((*fr0)["detector"]["quad_decimate"].get<double>(), 2.0);
  EXPECT_DOUBLE_EQ((*fr0)["stream"]["max_fps"].get<double>(), 12.0);

  const auto* fl0 = FindCameraJson(st0, "0x21210000edc2076");
  ASSERT_NE(fl0, nullptr);
  EXPECT_EQ((*fl0)["name"], "Front_Left");
  EXPECT_EQ((*fl0)["hardware_id"], "usb:0edc:2076");
  EXPECT_TRUE((*fl0)["persisted_offline"].get<bool>());
  EXPECT_TRUE((*fl0)["extrinsics_valid"].get<bool>());
  EXPECT_TRUE((*fl0)["calibrations"].contains("1280x720"));

  // 2. Hotplug offline Front_Left into a different USB port -> 1-to-1 rebind.
  {
    std::lock_guard lk(devs_mu);
    CaptureDevice fl_moved;
    fl_moved.id = "0x21990000edc2076";
    fl_moved.stable_key = "0x21990000edc2076";
    fl_moved.name = "OV9281";
    fl_moved.usb_port = "USB-C";
    fl_moved.hardware_id = "usb:0edc:2076";
    current_devs.push_back(std::move(fl_moved));
  }
  const auto rescan1 = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
  ASSERT_EQ(rescan1.status, 200) << rescan1.body;
  const auto st1 = nlohmann::json::parse(rescan1.body);
  ASSERT_EQ(st1["cameras"].size(), 2u) << st1["cameras"].dump();
  EXPECT_EQ(FindCameraJson(st1, "0x21210000edc2076"), nullptr);

  const auto* fl1 = FindCameraJson(st1, "0x21990000edc2076");
  ASSERT_NE(fl1, nullptr);
  EXPECT_EQ((*fl1)["name"], "Front_Left");
  EXPECT_EQ((*fl1)["usb_port"], "USB-C");
  EXPECT_EQ((*fl1)["hardware_id"], "usb:0edc:2076");
  EXPECT_FALSE((*fl1)["persisted_offline"].get<bool>());
  EXPECT_TRUE((*fl1)["port_swapped"].get<bool>());
  EXPECT_TRUE((*fl1)["extrinsics_valid"].get<bool>());
  EXPECT_TRUE((*fl1)["calibrations"].contains("1280x720"));
  EXPECT_EQ(active_sources->load(std::memory_order_acquire), 2);

  // 3. Single-tick live port move (Front_Right moves USB-B -> USB-D while live).
  {
    std::lock_guard lk(devs_mu);
    current_devs[0].id = "0x21880000af12076";
    current_devs[0].stable_key = "0x21880000af12076";
    current_devs[0].usb_port = "USB-D";
  }
  const auto rescan2 = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
  ASSERT_EQ(rescan2.status, 200) << rescan2.body;
  const auto st2 = nlohmann::json::parse(rescan2.body);
  ASSERT_EQ(st2["cameras"].size(), 2u) << st2["cameras"].dump();
  EXPECT_EQ(FindCameraJson(st2, "0x21240000af12076"), nullptr);
  const auto* fr2 = FindCameraJson(st2, "0x21880000af12076");
  ASSERT_NE(fr2, nullptr);
  EXPECT_EQ((*fr2)["name"], "Front_Right");
  EXPECT_EQ((*fr2)["usb_port"], "USB-D");
  EXPECT_TRUE((*fr2)["port_swapped"].get<bool>());
  EXPECT_EQ(active_sources->load(std::memory_order_acquire), 2);

  // 4. Save persists only the two rebound keys with hardware_id and no ghosts.
  ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
  VisionConfig saved;
  std::string load_err;
  ASSERT_TRUE(LoadFromFile(cfg_path, &saved, &load_err)) << load_err;
  EXPECT_EQ(saved.cameras.size(), 2u);
  ASSERT_EQ(saved.cameras.count("0x21880000af12076"), 1u);
  ASSERT_EQ(saved.cameras.count("0x21990000edc2076"), 1u);
  EXPECT_EQ(saved.cameras["0x21880000af12076"].hardware_id, "usb:0af1:2076");
  EXPECT_EQ(saved.cameras["0x21990000edc2076"].hardware_id, "usb:0edc:2076");

  srv.Stop();
  EXPECT_EQ(active_sources->load(std::memory_order_acquire), 0);
  std::filesystem::remove_all(tmp_dir);
}

TEST(CameraRebindAndOfflinePruningTest,
     IdenticalCamerasFailClosedWithoutStealingConfig) {
  const auto tmp_dir =
      TestTempBaseDir() /
      ("theia_rebind_ambig_" + std::to_string(steady_now_ns()));
  std::filesystem::create_directories(tmp_dir);

  VisionConfig initial_cfg;
  initial_cfg.nt4.enabled = false;

  CameraConfigEntry left_cam;
  left_cam.stable_key = "0x21110000c456366";
  left_cam.name = "Left_OV9281";
  left_cam.usb_port = "USB-L";
  left_cam.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.20, 0.25, 0.50, 0.0, 0.0, 15.0);
  initial_cfg.cameras[left_cam.stable_key] = left_cam;

  CameraConfigEntry right_cam;
  right_cam.stable_key = "0x21120000c456366";
  right_cam.name = "Right_OV9281";
  right_cam.usb_port = "USB-R";
  right_cam.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.20, -0.25, 0.50, 0.0, 0.0, -15.0);
  initial_cfg.cameras[right_cam.stable_key] = right_cam;

  const auto cfg_path = tmp_dir / "vision_config.json";
  std::string save_err;
  ASSERT_TRUE(SaveToFile(cfg_path, initial_cfg, &save_err)) << save_err;

  // Subcase A: 2 identical offline entries + 1 live camera on an unknown port
  // MUST fail closed (never guess between Left_OV9281 and Right_OV9281).
  {
    auto active_sources = std::make_shared<std::atomic<int>>(0);
    ServerConfig scfg;
    scfg.bind_address = "127.0.0.1";
    scfg.port = 0;
    scfg.demo_mode = false;
    scfg.load_persisted_config = true;
    scfg.config_path = cfg_path;
    scfg.record_dir = tmp_dir / "rec_a";
    scfg.nt4_config.enabled = false;
    scfg.enumerate_devices_fn = []() {
      CaptureDevice d;
      d.id = "0x21220000c456366";
      d.stable_key = "0x21220000c456366";
      d.name = "OV9281";
      d.usb_port = "USB-New";
      d.hardware_id = "usb:0c45:6366";
      return std::vector<CaptureDevice>{d};
    };
    scfg.camera_source_factory = [active_sources](const CameraSourceConfig& c) {
      return std::make_unique<StubLiveCameraSource>(c, active_sources);
    };

    VisionServer srv(scfg);
    ASSERT_TRUE(srv.Start());
    const auto st =
        nlohmann::json::parse(DoHttp(srv.bound_port(), "GET", "/api/state").body);
    ASSERT_EQ(st["cameras"].size(), 3u) << st["cameras"].dump();

    const auto* fresh = FindCameraJson(st, "0x21220000c456366");
    ASSERT_NE(fresh, nullptr);
    EXPECT_EQ((*fresh)["name"], "OV9281");
    EXPECT_EQ((*fresh)["hardware_id"], "usb:0c45:6366");
    EXPECT_FALSE((*fresh)["port_swapped"].get<bool>());
    EXPECT_FALSE((*fresh)["extrinsics_valid"].get<bool>());

    const auto* left_j = FindCameraJson(st, "0x21110000c456366");
    const auto* right_j = FindCameraJson(st, "0x21120000c456366");
    ASSERT_NE(left_j, nullptr);
    ASSERT_NE(right_j, nullptr);
    EXPECT_TRUE((*left_j)["persisted_offline"].get<bool>());
    EXPECT_TRUE((*right_j)["persisted_offline"].get<bool>());
    srv.Stop();
    EXPECT_EQ(active_sources->load(std::memory_order_acquire), 0);
  }

  // Subcase B: 1 identical camera exact-matched live + 1 offline, then a 2nd
  // identical camera hotplugged on a new port MUST still fail closed (2 live
  // cameras share 0c45:6366 and 1 live slot already owns 0c45:6366).
  {
    std::mutex devs_mu;
    std::vector<CaptureDevice> current_devs;
    {
      CaptureDevice d;
      d.id = "0x21110000c456366";
      d.stable_key = "0x21110000c456366";
      d.name = "OV9281";
      d.usb_port = "USB-L";
      d.hardware_id = "usb:0c45:6366";
      current_devs.push_back(std::move(d));
    }
    auto active_sources = std::make_shared<std::atomic<int>>(0);

    ServerConfig scfg;
    scfg.bind_address = "127.0.0.1";
    scfg.port = 0;
    scfg.demo_mode = false;
    scfg.load_persisted_config = true;
    scfg.config_path = cfg_path;
    scfg.record_dir = tmp_dir / "rec_b";
    scfg.nt4_config.enabled = false;
    scfg.enumerate_devices_fn = [&]() {
      std::lock_guard lk(devs_mu);
      return current_devs;
    };
    scfg.camera_source_factory = [active_sources](const CameraSourceConfig& c) {
      return std::make_unique<StubLiveCameraSource>(c, active_sources);
    };

    VisionServer srv(scfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();
    {
      std::lock_guard lk(devs_mu);
      CaptureDevice d2;
      d2.id = "0x21290000c456366";
      d2.stable_key = "0x21290000c456366";
      d2.name = "OV9281";
      d2.usb_port = "USB-Extra";
      d2.hardware_id = "usb:0c45:6366";
      current_devs.push_back(std::move(d2));
    }
    const auto rescan = DoHttp(port, "POST", "/api/cameras/rescan", "{}");
    ASSERT_EQ(rescan.status, 200) << rescan.body;
    const auto st = nlohmann::json::parse(rescan.body);
    ASSERT_EQ(st["cameras"].size(), 3u) << st["cameras"].dump();

    const auto* left_j = FindCameraJson(st, "0x21110000c456366");
    const auto* right_j = FindCameraJson(st, "0x21120000c456366");
    const auto* extra_j = FindCameraJson(st, "0x21290000c456366");
    ASSERT_NE(left_j, nullptr);
    ASSERT_NE(right_j, nullptr);
    ASSERT_NE(extra_j, nullptr);
    EXPECT_FALSE((*left_j)["persisted_offline"].get<bool>());
    EXPECT_TRUE((*right_j)["persisted_offline"].get<bool>());
    EXPECT_FALSE((*extra_j)["port_swapped"].get<bool>());
    EXPECT_FALSE((*extra_j)["extrinsics_valid"].get<bool>());
    srv.Stop();
    EXPECT_EQ(active_sources->load(std::memory_order_acquire), 0);
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST(CameraRebindAndOfflinePruningTest,
     DeleteAllOfflineCamerasRouteAndMatchLock) {
  const auto tmp_dir =
      TestTempBaseDir() /
      ("theia_clear_offline_" + std::to_string(steady_now_ns()));
  std::filesystem::create_directories(tmp_dir);

  VisionConfig initial_cfg;
  initial_cfg.nt4.enabled = false;

  CameraConfigEntry live_cam;
  live_cam.stable_key = "0x21110000af12076";
  live_cam.name = "LiveCam";
  live_cam.usb_port = "USB-1";
  live_cam.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.45, 0.0, 0.0, 0.0);
  initial_cfg.cameras[live_cam.stable_key] = live_cam;

  CameraConfigEntry off1;
  off1.stable_key = "0x21210000edc2076";
  off1.name = "OfflineCam1";
  off1.usb_port = "USB-2";
  off1.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.30, 0.20, 0.50, 0.0, -5.0, 10.0);
  initial_cfg.cameras[off1.stable_key] = off1;

  CameraConfigEntry off2;
  off2.stable_key = "0x21220000bbbb1111";
  off2.name = "OfflineCam2";
  off2.usb_port = "USB-3";
  off2.calibrations["1280x720"] = MakeTestCalibrationRecord(1280, 720);
  initial_cfg.cameras[off2.stable_key] = off2;

  CameraConfigEntry bench_off;
  bench_off.stable_key = "0x21230000cccc2222";
  bench_off.name = "UnconfiguredBench";
  bench_off.usb_port = "USB-4";
  initial_cfg.cameras[bench_off.stable_key] = bench_off;

  const auto cfg_path = tmp_dir / "vision_config.json";
  std::string save_err;
  ASSERT_TRUE(SaveToFile(cfg_path, initial_cfg, &save_err)) << save_err;

  auto active_sources = std::make_shared<std::atomic<int>>(0);
  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.load_persisted_config = true;
  scfg.config_path = cfg_path;
  scfg.record_dir = tmp_dir / "rec";
  scfg.nt4_config.enabled = false;
  scfg.enumerate_devices_fn = []() {
    CaptureDevice d;
    d.id = "0x21110000af12076";
    d.stable_key = "0x21110000af12076";
    d.name = "LiveCam";
    d.usb_port = "USB-1";
    d.hardware_id = "usb:0af1:2076";
    return std::vector<CaptureDevice>{d};
  };
  scfg.camera_source_factory = [active_sources](const CameraSourceConfig& c) {
    return std::make_unique<StubLiveCameraSource>(c, active_sources);
  };

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Boot state: live + 2 configured offline cameras; unconfigured bench pruned.
  const auto st0 = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  ASSERT_EQ(st0["cameras"].size(), 3u) << st0["cameras"].dump();
  EXPECT_EQ(FindCameraJson(st0, "0x21230000cccc2222"), nullptr);
  for (const auto& w : st0["config_warnings"]) {
    EXPECT_EQ(w.get<std::string>().find("0x21230000cccc2222"),
              std::string::npos);
  }
  ASSERT_NE(FindCameraJson(st0, "0x21110000af12076"), nullptr);
  ASSERT_NE(FindCameraJson(st0, "0x21210000edc2076"), nullptr);
  ASSERT_NE(FindCameraJson(st0, "0x21220000bbbb1111"), nullptr);

  // Match Lock MUST block DELETE /api/cameras/offline with HTTP 423.
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
          .status,
      200);
  EXPECT_EQ(DoHttp(port, "DELETE", "/api/cameras/offline").status, 423);
  const auto st_locked =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  EXPECT_EQ(st_locked["cameras"].size(), 3u);

  // Unlock -> DELETE /api/cameras/offline removes ONLY persisted_offline slots.
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})")
          .status,
      200);
  const auto del_resp = DoHttp(port, "DELETE", "/api/cameras/offline");
  ASSERT_EQ(del_resp.status, 200) << del_resp.body;
  const auto st1 = nlohmann::json::parse(del_resp.body);
  ASSERT_EQ(st1["cameras"].size(), 1u) << st1["cameras"].dump();
  const auto* live_j = FindCameraJson(st1, "0x21110000af12076");
  ASSERT_NE(live_j, nullptr);
  EXPECT_FALSE((*live_j)["persisted_offline"].get<bool>());
  EXPECT_EQ(active_sources->load(std::memory_order_acquire), 1);
  for (const auto& w : st1["config_warnings"]) {
    EXPECT_EQ(w.get<std::string>().find("0x21220000bbbb1111"),
              std::string::npos);
  }

  // Idempotent when zero offline slots remain.
  const auto del_again = DoHttp(port, "DELETE", "/api/cameras/offline");
  ASSERT_EQ(del_again.status, 200) << del_again.body;
  EXPECT_EQ(nlohmann::json::parse(del_again.body)["cameras"].size(), 1u);

  // Save writes only the live camera to disk.
  ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
  VisionConfig saved;
  std::string load_err;
  ASSERT_TRUE(LoadFromFile(cfg_path, &saved, &load_err)) << load_err;
  EXPECT_EQ(saved.cameras.size(), 1u);
  EXPECT_EQ(saved.cameras.count("0x21110000af12076"), 1u);

  srv.Stop();
  EXPECT_EQ(active_sources->load(std::memory_order_acquire), 0);
  std::filesystem::remove_all(tmp_dir);
}

TEST(CameraRebindAndOfflinePruningTest,
     RebindMovesOfflineCameraConfigToLiveBusIdAndPersists) {
  const auto tmp_dir =
      TestTempBaseDir() /
      ("theia_rebind_move_offline_" + std::to_string(steady_now_ns()));
  std::filesystem::create_directories(tmp_dir);

  VisionConfig initial_cfg;
  initial_cfg.nt4.enabled = false;

  // Offline saved Front_Left with full calibration, extrinsics, exposure, and
  // latency offset.
  CameraConfigEntry off_left;
  off_left.stable_key = "0x31110000aaaa1111";
  off_left.name = "Front_Left";
  off_left.usb_port = "USB-OLD-L";
  off_left.hardware_id = "usb:0aaa:1111";
  off_left.enabled = true;
  off_left.requested_mode = CameraMode{1280, 720, 60.0, PixelFormat::kGray8};
  off_left.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.32, 0.21, 0.54, 10.0, -8.0, 0.0);
  off_left.calibrations["1280x720"] = MakeTestCalibrationRecord(1280, 720);
  off_left.controls.exposure_ms = 4.2;
  off_left.latency_offset_ms = 14.5;
  off_left.detector.quad_decimate = 2.0f;
  off_left.stream.max_fps = 18.0;
  initial_cfg.cameras[off_left.stable_key] = off_left;

  // Second offline saved Rear_Cam (also used to test offline-target rejection
  // and include_calibrations=false).
  CameraConfigEntry off_rear;
  off_rear.stable_key = "0x31120000bbbb2222";
  off_rear.name = "Rear_Cam";
  off_rear.usb_port = "USB-OLD-R";
  off_rear.hardware_id = "usb:0bbb:2222";
  off_rear.enabled = true;
  off_rear.requested_mode = CameraMode{1280, 720, 60.0, PixelFormat::kGray8};
  off_rear.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(-0.35, 0.0, 0.48, 180.0, -12.0, 0.0);
  off_rear.calibrations["1280x720"] = MakeTestCalibrationRecord(1280, 720);
  off_rear.controls.exposure_ms = 3.1;
  off_rear.latency_offset_ms = 9.0;
  initial_cfg.cameras[off_rear.stable_key] = off_rear;

  // Existing live camera #2 with its own 640x480 calibration (verifies
  // include_calibrations=false preserves target's own calibrations).
  CameraConfigEntry live2_cfg;
  live2_cfg.stable_key = "0x32120000dddd4444";
  live2_cfg.name = "NewUsbCam2";
  live2_cfg.usb_port = "USB-NEW-2";
  live2_cfg.hardware_id = "usb:0ddd:4444";
  live2_cfg.enabled = true;
  live2_cfg.requested_mode = CameraMode{640, 480, 30.0, PixelFormat::kGray8};
  live2_cfg.calibrations["640x480"] = MakeTestCalibrationRecord(640, 480);
  initial_cfg.cameras[live2_cfg.stable_key] = live2_cfg;

  const auto cfg_path = tmp_dir / "vision_config.json";
  std::string save_err;
  ASSERT_TRUE(SaveToFile(cfg_path, initial_cfg, &save_err)) << save_err;

  auto active_sources = std::make_shared<std::atomic<int>>(0);
  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.load_persisted_config = true;
  scfg.config_path = cfg_path;
  scfg.record_dir = tmp_dir / "rec";
  scfg.nt4_config.enabled = false;
  scfg.enumerate_devices_fn = []() {
    CaptureDevice d1;
    d1.id = "0x32110000cccc3333";
    d1.stable_key = "0x32110000cccc3333";
    d1.name = "OV9281-New1";
    d1.usb_port = "USB-NEW-1";
    d1.hardware_id = "usb:0ccc:3333";
    CaptureDevice d2;
    d2.id = "0x32120000dddd4444";
    d2.stable_key = "0x32120000dddd4444";
    d2.name = "OV9281-New2";
    d2.usb_port = "USB-NEW-2";
    d2.hardware_id = "usb:0ddd:4444";
    return std::vector<CaptureDevice>{d1, d2};
  };
  scfg.camera_source_factory = [active_sources](const CameraSourceConfig& c) {
    return std::make_unique<StubLiveCameraSource>(c, active_sources);
  };

  {
    VisionServer srv(scfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    // Fail-closed validation checks: 400 (malformed / self / offline target /
    // non-bool include_calibrations), 404 (unknown source/target), 423 (Match
    // Lock).
    EXPECT_EQ(
        DoHttp(port, "POST", "/api/cameras/0x31110000aaaa1111/rebind", "bad")
            .status,
        400);
    EXPECT_EQ(
        DoHttp(port, "POST", "/api/cameras/0x31110000aaaa1111/rebind", "{}")
            .status,
        400);
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/0x31110000aaaa1111/rebind",
                     R"({"target_stable_key":""})")
                  .status,
              400);
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/0x31110000aaaa1111/rebind",
                     R"({"target_stable_key":"0x31110000aaaa1111"})")
                  .status,
              400);
    EXPECT_EQ(
        DoHttp(
            port, "POST", "/api/cameras/0x31110000aaaa1111/rebind",
            R"({"target_stable_key":"0x32110000cccc3333","include_calibrations":"yes"})")
            .status,
        400);
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/0x31110000aaaa1111/rebind",
                     R"({"target_stable_key":"0x31120000bbbb2222"})")
                  .status,
              400)
        << "Offline target camera must be rejected with HTTP 400";
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/no-such-src/rebind",
                     R"({"target_stable_key":"0x32110000cccc3333"})")
                  .status,
              404);
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/0x31110000aaaa1111/rebind",
                     R"({"target_stable_key":"no-such-dst"})")
                  .status,
              404);

    // Match Lock must block rebind with HTTP 423.
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
            .status,
        200);
    EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/0x31110000aaaa1111/rebind",
                     R"({"target_stable_key":"0x32110000cccc3333"})")
                  .status,
              423);
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})")
            .status,
        200);

    // Mode A (include_calibrations default true): move offline Front_Left onto
    // live bus ID 0x32110000cccc3333.
    const auto move1 =
        DoHttp(port, "POST", "/api/cameras/0x31110000aaaa1111/rebind",
               R"({"target_stable_key":"0x32110000cccc3333"})");
    ASSERT_EQ(move1.status, 200) << move1.body;
    const auto move1_j = nlohmann::json::parse(move1.body);
    EXPECT_TRUE(move1_j.value("ok", false));
    EXPECT_EQ(move1_j.value("action", ""), "moved");
    EXPECT_EQ(move1_j.value("source_stable_key", ""), "0x31110000aaaa1111");
    EXPECT_EQ(move1_j.value("target_stable_key", ""), "0x32110000cccc3333");
    EXPECT_EQ(move1_j.value("camera_name", ""), "Front_Left");
    EXPECT_EQ(move1_j.value("calibrations_copied", 0u), 1u);

    const auto st1 =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_TRUE(st1.value("unsaved_changes", false));
    EXPECT_EQ(FindCameraJson(st1, "0x31110000aaaa1111"), nullptr);
    const auto* dst1 = FindCameraJson(st1, "0x32110000cccc3333");
    ASSERT_NE(dst1, nullptr);
    EXPECT_FALSE((*dst1)["persisted_offline"].get<bool>());
    EXPECT_EQ((*dst1)["name"].get<std::string>(), "Front_Left");
    EXPECT_EQ((*dst1)["usb_port"].get<std::string>(), "USB-NEW-1");
    EXPECT_NEAR((*dst1)["extrinsics"]["x_m"].get<double>(), 0.32, 1e-6);
    EXPECT_NEAR((*dst1)["requested_controls"]["exposure_ms"].get<double>(), 4.2,
                1e-6);
    EXPECT_NEAR((*dst1)["latency_offset_ms"].get<double>(), 14.5, 1e-6);
    EXPECT_TRUE((*dst1)["calibrations"].contains("1280x720"));

    // Mode A (include_calibrations: false): move offline Rear_Cam onto live
    // bus ID 0x32120000dddd4444 while preserving target's own 640x480 cal.
    const auto move2 = DoHttp(
        port, "POST", "/api/cameras/0x31120000bbbb2222/rebind",
        R"({"target_stable_key":"0x32120000dddd4444","include_calibrations":false})");
    ASSERT_EQ(move2.status, 200) << move2.body;
    const auto move2_j = nlohmann::json::parse(move2.body);
    EXPECT_EQ(move2_j.value("action", ""), "moved");
    EXPECT_EQ(move2_j.value("camera_name", ""), "Rear_Cam");
    EXPECT_EQ(move2_j.value("calibrations_copied", 99u), 0u);

    const auto st2 =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_EQ(FindCameraJson(st2, "0x31120000bbbb2222"), nullptr);
    const auto* dst2 = FindCameraJson(st2, "0x32120000dddd4444");
    ASSERT_NE(dst2, nullptr);
    EXPECT_EQ((*dst2)["name"].get<std::string>(), "Rear_Cam");
    EXPECT_EQ((*dst2)["usb_port"].get<std::string>(), "USB-NEW-2");
    EXPECT_NEAR((*dst2)["extrinsics"]["x_m"].get<double>(), -0.35, 1e-6);
    EXPECT_NEAR((*dst2)["latency_offset_ms"].get<double>(), 9.0, 1e-6);
    EXPECT_TRUE((*dst2)["calibrations"].contains("640x480"));
    EXPECT_FALSE((*dst2)["calibrations"].contains("1280x720"));

    // Save config and verify reload persistence.
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
    EXPECT_FALSE(
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body)
            .value("unsaved_changes", true));
    srv.Stop();
  }

  // Reload from disk and verify moved configs persist cleanly.
  {
    VisionServer srv2(scfg);
    ASSERT_TRUE(srv2.Start());
    const auto st_reloaded = nlohmann::json::parse(
        DoHttp(srv2.bound_port(), "GET", "/api/state").body);
    ASSERT_EQ(st_reloaded["cameras"].size(), 2u);
    EXPECT_EQ(FindCameraJson(st_reloaded, "0x31110000aaaa1111"), nullptr);
    EXPECT_EQ(FindCameraJson(st_reloaded, "0x31120000bbbb2222"), nullptr);
    const auto* fl = FindCameraJson(st_reloaded, "0x32110000cccc3333");
    ASSERT_NE(fl, nullptr);
    EXPECT_EQ((*fl)["name"].get<std::string>(), "Front_Left");
    EXPECT_NEAR((*fl)["extrinsics"]["x_m"].get<double>(), 0.32, 1e-6);
    EXPECT_NEAR((*fl)["latency_offset_ms"].get<double>(), 14.5, 1e-6);
    EXPECT_TRUE((*fl)["calibrations"].contains("1280x720"));
    const auto* rc = FindCameraJson(st_reloaded, "0x32120000dddd4444");
    ASSERT_NE(rc, nullptr);
    EXPECT_EQ((*rc)["name"].get<std::string>(), "Rear_Cam");
    EXPECT_TRUE((*rc)["calibrations"].contains("640x480"));
    EXPECT_FALSE((*rc)["calibrations"].contains("1280x720"));
    srv2.Stop();
  }

  EXPECT_EQ(active_sources->load(std::memory_order_acquire), 0);
  std::filesystem::remove_all(tmp_dir);
}

TEST(CameraRebindAndOfflinePruningTest,
     RebindSwapsTwoLiveCamerasPreservingPhysicalBusIds) {
  const auto tmp_dir =
      TestTempBaseDir() /
      ("theia_rebind_swap_live_" + std::to_string(steady_now_ns()));
  std::filesystem::create_directories(tmp_dir);

  VisionConfig initial_cfg;
  initial_cfg.nt4.enabled = false;

  CameraConfigEntry cam_a;
  cam_a.stable_key = "0x411100001111aaaa";
  cam_a.name = "Front_Left";
  cam_a.usb_port = "USB-PORT-1";
  cam_a.hardware_id = "usb:1111:aaaa";
  cam_a.enabled = true;
  cam_a.requested_mode = CameraMode{1280, 720, 60.0, PixelFormat::kGray8};
  cam_a.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.30, 0.25, 0.50, 15.0, -5.0, 0.0);
  auto cal_a = MakeTestCalibrationRecord(1280, 720);
  cal_a.camera_model.fx = 905.0;
  cam_a.calibrations["1280x720"] = cal_a;
  cam_a.controls.exposure_ms = 2.5;
  cam_a.latency_offset_ms = 6.0;
  initial_cfg.cameras[cam_a.stable_key] = cam_a;

  CameraConfigEntry cam_b;
  cam_b.stable_key = "0x411200002222bbbb";
  cam_b.name = "Front_Right";
  cam_b.usb_port = "USB-PORT-2";
  cam_b.hardware_id = "usb:2222:bbbb";
  cam_b.enabled = true;
  cam_b.requested_mode = CameraMode{1280, 720, 60.0, PixelFormat::kGray8};
  cam_b.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.30, -0.25, 0.50, -15.0, -5.0, 0.0);
  auto cal_b = MakeTestCalibrationRecord(1280, 720);
  cal_b.camera_model.fx = 925.0;
  cam_b.calibrations["1280x720"] = cal_b;
  cam_b.controls.exposure_ms = 5.5;
  cam_b.latency_offset_ms = 11.0;
  initial_cfg.cameras[cam_b.stable_key] = cam_b;

  const auto cfg_path = tmp_dir / "vision_config.json";
  std::string save_err;
  ASSERT_TRUE(SaveToFile(cfg_path, initial_cfg, &save_err)) << save_err;

  auto active_sources = std::make_shared<std::atomic<int>>(0);
  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.load_persisted_config = true;
  scfg.config_path = cfg_path;
  scfg.record_dir = tmp_dir / "rec";
  scfg.nt4_config.enabled = false;
  scfg.enumerate_devices_fn = []() {
    CaptureDevice d1;
    d1.id = "0x411100001111aaaa";
    d1.stable_key = "0x411100001111aaaa";
    d1.name = "OV9281-A";
    d1.usb_port = "USB-PORT-1";
    d1.hardware_id = "usb:1111:aaaa";
    CaptureDevice d2;
    d2.id = "0x411200002222bbbb";
    d2.stable_key = "0x411200002222bbbb";
    d2.name = "OV9281-B";
    d2.usb_port = "USB-PORT-2";
    d2.hardware_id = "usb:2222:bbbb";
    return std::vector<CaptureDevice>{d1, d2};
  };
  scfg.camera_source_factory = [active_sources](const CameraSourceConfig& c) {
    return std::make_unique<StubLiveCameraSource>(c, active_sources);
  };

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // 1. Swap live cameras WITH calibrations (default true).
  const auto swap1 =
      DoHttp(port, "POST", "/api/cameras/0x411100001111aaaa/rebind",
             R"({"target_stable_key":"0x411200002222bbbb"})");
  ASSERT_EQ(swap1.status, 200) << swap1.body;
  const auto swap1_j = nlohmann::json::parse(swap1.body);
  EXPECT_TRUE(swap1_j.value("ok", false));
  EXPECT_EQ(swap1_j.value("action", ""), "swapped");
  EXPECT_EQ(swap1_j.value("source_stable_key", ""), "0x411100001111aaaa");
  EXPECT_EQ(swap1_j.value("target_stable_key", ""), "0x411200002222bbbb");
  EXPECT_EQ(swap1_j.value("source_camera_name", ""), "Front_Right");
  EXPECT_EQ(swap1_j.value("target_camera_name", ""), "Front_Left");
  EXPECT_TRUE(swap1_j.value("calibrations_swapped", false));

  const auto st1 =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  const auto* a1 = FindCameraJson(st1, "0x411100001111aaaa");
  const auto* b1 = FindCameraJson(st1, "0x411200002222bbbb");
  ASSERT_NE(a1, nullptr);
  ASSERT_NE(b1, nullptr);
  // Physical bus ports remain fixed while names, extrinsics, controls, latency,
  // and calibrations swapped cleanly.
  EXPECT_EQ((*a1)["usb_port"].get<std::string>(), "USB-PORT-1");
  EXPECT_EQ((*b1)["usb_port"].get<std::string>(), "USB-PORT-2");
  EXPECT_EQ((*a1)["name"].get<std::string>(), "Front_Right");
  EXPECT_EQ((*b1)["name"].get<std::string>(), "Front_Left");
  EXPECT_NEAR((*a1)["extrinsics"]["y_m"].get<double>(), -0.25, 1e-6);
  EXPECT_NEAR((*b1)["extrinsics"]["y_m"].get<double>(), 0.25, 1e-6);
  EXPECT_NEAR((*a1)["requested_controls"]["exposure_ms"].get<double>(), 5.5,
              1e-6);
  EXPECT_NEAR((*b1)["requested_controls"]["exposure_ms"].get<double>(), 2.5,
              1e-6);
  EXPECT_NEAR((*a1)["latency_offset_ms"].get<double>(), 11.0, 1e-6);
  EXPECT_NEAR((*b1)["latency_offset_ms"].get<double>(), 6.0, 1e-6);
  EXPECT_NEAR((*a1)["calibrations"]["1280x720"]["fx"].get<double>(), 925.0,
              1e-6);
  EXPECT_NEAR((*b1)["calibrations"]["1280x720"]["fx"].get<double>(), 905.0,
              1e-6);

  // 2. Swap live cameras WITHOUT calibrations (include_calibrations: false):
  //    names/extrinsics/controls swap back while each physical camera keeps its
  //    current calibration.
  const auto swap2 = DoHttp(
      port, "POST", "/api/cameras/0x411100001111aaaa/rebind",
      R"({"target_stable_key":"0x411200002222bbbb","include_calibrations":false})");
  ASSERT_EQ(swap2.status, 200) << swap2.body;
  const auto swap2_j = nlohmann::json::parse(swap2.body);
  EXPECT_EQ(swap2_j.value("action", ""), "swapped");
  EXPECT_FALSE(swap2_j.value("calibrations_swapped", true));

  const auto st2 =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  const auto* a2 = FindCameraJson(st2, "0x411100001111aaaa");
  const auto* b2 = FindCameraJson(st2, "0x411200002222bbbb");
  ASSERT_NE(a2, nullptr);
  ASSERT_NE(b2, nullptr);
  EXPECT_EQ((*a2)["name"].get<std::string>(), "Front_Left");
  EXPECT_EQ((*b2)["name"].get<std::string>(), "Front_Right");
  EXPECT_NEAR((*a2)["extrinsics"]["y_m"].get<double>(), 0.25, 1e-6);
  EXPECT_NEAR((*b2)["extrinsics"]["y_m"].get<double>(), -0.25, 1e-6);
  EXPECT_NEAR((*a2)["calibrations"]["1280x720"]["fx"].get<double>(), 925.0,
              1e-6);
  EXPECT_NEAR((*b2)["calibrations"]["1280x720"]["fx"].get<double>(), 905.0,
              1e-6);

  srv.Stop();
  EXPECT_EQ(active_sources->load(std::memory_order_acquire), 0);
  std::filesystem::remove_all(tmp_dir);
}

TEST(Perf2027UpgradesTest, PersistentMetalCacheEnvAndSystemHealthCpuLoad) {
  // RAII guard to restore GPU_APRILTAGS_CACHE_DIR and HOME cleanly.
  struct EnvRestorer {
    std::string key;
    std::optional<std::string> prev;
    explicit EnvRestorer(std::string k) : key(std::move(k)) {
      if (const char* v = std::getenv(key.c_str()); v != nullptr) {
        prev = std::string(v);
      }
    }
    ~EnvRestorer() {
      if (prev.has_value()) {
        ::setenv(key.c_str(), prev->c_str(), /*overwrite=*/1);
      } else {
        ::unsetenv(key.c_str());
      }
    }
  };

  {
    EnvRestorer restore_cache("GPU_APRILTAGS_CACHE_DIR");
    EnvRestorer restore_home("HOME");
    EnvRestorer restore_test_tmpdir("TEST_TMPDIR");

    // 1. Explicit GPU_APRILTAGS_CACHE_DIR is NEVER overwritten.
    ::setenv("GPU_APRILTAGS_CACHE_DIR", "/custom/explicit/metal_cache", 1);
    const auto p1 = EnsurePersistentMetalCacheEnv("/tmp/cfg/vision.json");
    EXPECT_EQ(p1, std::filesystem::path("/custom/explicit/metal_cache"));
    EXPECT_STREQ(std::getenv("GPU_APRILTAGS_CACHE_DIR"),
                 "/custom/explicit/metal_cache");

    // 2. When unset and HOME is set -> $HOME/.cache/frc-vision/metal.
    ::unsetenv("GPU_APRILTAGS_CACHE_DIR");
    ::setenv("HOME", "/tmp/theia_fake_home", 1);
    const auto p2 = EnsurePersistentMetalCacheEnv("/tmp/cfg/vision.json");
    EXPECT_EQ(p2, std::filesystem::path(
                      "/tmp/theia_fake_home/.cache/frc-vision/metal"));
    EXPECT_STREQ(std::getenv("GPU_APRILTAGS_CACHE_DIR"),
                 "/tmp/theia_fake_home/.cache/frc-vision/metal");

    // 3. When HOME unset and TEST_TMPDIR set -> $TEST_TMPDIR/frc-vision-metal.
    ::unsetenv("GPU_APRILTAGS_CACHE_DIR");
    ::unsetenv("HOME");
    ::setenv("TEST_TMPDIR", "/tmp/theia_fake_test_tmpdir", 1);
    const auto p3_test = EnsurePersistentMetalCacheEnv("/tmp/cfg/vision.json");
    EXPECT_EQ(p3_test,
              std::filesystem::path("/tmp/theia_fake_test_tmpdir/frc-vision-metal"));
    EXPECT_STREQ(std::getenv("GPU_APRILTAGS_CACHE_DIR"),
                 "/tmp/theia_fake_test_tmpdir/frc-vision-metal");

    // 4. When all unset -> <config_dir>/cache/metal.
    ::unsetenv("GPU_APRILTAGS_CACHE_DIR");
    ::unsetenv("HOME");
    ::unsetenv("TEST_TMPDIR");
    const auto p4 = EnsurePersistentMetalCacheEnv("/tmp/cfg/vision.json");
    EXPECT_EQ(p4, std::filesystem::path("/tmp/cfg/cache/metal"));
    EXPECT_STREQ(std::getenv("GPU_APRILTAGS_CACHE_DIR"),
                 "/tmp/cfg/cache/metal");
  }

  // Verify /api/state exposes finite process_cpu_pct, load_avg_1m,
  // stream_shed_for_fms, and fusion.quarantined_cameras*.
  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = false;
  scfg.enumerate_devices_fn = []() { return std::vector<CaptureDevice>{}; };
  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());

  const auto resp = DoHttp(srv.bound_port(), "GET", "/api/state");
  ASSERT_EQ(resp.status, 200);
  const auto st = nlohmann::json::parse(resp.body);
  ASSERT_TRUE(st.contains("system_health"));
  ASSERT_TRUE(st["system_health"].contains("process_cpu_pct"));
  ASSERT_TRUE(st["system_health"].contains("load_avg_1m"));
  EXPECT_TRUE(
      std::isfinite(st["system_health"]["process_cpu_pct"].get<double>()));
  EXPECT_TRUE(std::isfinite(st["system_health"]["load_avg_1m"].get<double>()));
  EXPECT_DOUBLE_EQ(st.value("bandwidth_cap_kbps", 0.0),
                   vision::kDefaultVisionBandwidthCapKbps);
  EXPECT_DOUBLE_EQ(st.value("radio_bandwidth_limit_kbps", 0.0),
                   vision::kFrcVh109RadioLimitKbps);
  EXPECT_EQ(st.value("fms_stream_policy", ""),
            std::string(vision::kDefaultFmsStreamPolicy));
  EXPECT_EQ(st.value("fms_stream_mode_active", ""),
            std::string(kFmsStreamModeNone));
  EXPECT_FALSE(st.value("stream_shed_for_fms", true));
  ASSERT_TRUE(st["fusion"].contains("quarantined_cameras"));
  ASSERT_TRUE(st["fusion"].contains("quarantined_camera_keys"));
  EXPECT_TRUE(st["fusion"]["quarantined_cameras"].is_array());
  EXPECT_TRUE(st["fusion"]["quarantined_camera_keys"].is_array());
  srv.Stop();
}

TEST(Perf2027UpgradesTest,
     FmsStreamPolicyRestApiValidationMatchLockAndPersistence) {
  const auto tmp_dir = TestTempBaseDir() /
                       ("theia_fms_policy_rest_" +
                        std::to_string(vision::steady_now_ns()));
  std::error_code dir_ec;
  std::filesystem::create_directories(tmp_dir, dir_ec);
  ASSERT_FALSE(dir_ec);
  const auto cfg_path = tmp_dir / "vision_config.json";

  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.config_path = cfg_path;
  scfg.load_persisted_config = true;
  scfg.nt4_config.enabled = false;
  scfg.enumerate_devices_fn = []() { return std::vector<CaptureDevice>{}; };

  {
    VisionServer srv(scfg);
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    // 1. Default state reports VH-109 7000 kbps radio limit, 5000 kbps default
    //    budget, and default "low_bw" policy (inactive outside FMS match).
    const auto st0 =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_DOUBLE_EQ(st0.value("bandwidth_cap_kbps", 0.0),
                     vision::kDefaultVisionBandwidthCapKbps);
    EXPECT_DOUBLE_EQ(st0.value("radio_bandwidth_limit_kbps", 0.0),
                     vision::kFrcVh109RadioLimitKbps);
    EXPECT_EQ(st0.value("fms_stream_policy", ""), "low_bw");
    EXPECT_EQ(st0.value("fms_stream_mode_active", ""), "none");
    EXPECT_FALSE(st0.value("stream_shed_for_fms", true));
    EXPECT_FALSE(st0.value("unsaved_changes", true));

    // 2. Fail-closed 400 on malformed/missing/non-string/unknown policy values.
    const std::vector<std::string> bad_bodies = {
        "not json",
        "[]",
        "{}",
        R"({"fms_stream_policy": 123})",
        R"({"fms_stream_policy": true})",
        R"({"fms_stream_policy": ""})",
        R"({"fms_stream_policy": "turbo"})",
        R"({"fms_stream_policy": "SHED"})",
    };
    for (const auto& body : bad_bodies) {
      const auto r = DoHttp(port, "POST", "/api/fms/stream-policy", body);
      EXPECT_EQ(r.status, 400) << "Expected 400 for body: " << body;
    }
    const auto st_after_bad =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_EQ(st_after_bad.value("fms_stream_policy", ""), "low_bw");
    EXPECT_FALSE(st_after_bad.value("unsaved_changes", true));

    // 3. Valid policy transitions update state and mark unsaved_changes.
    const auto r_shed = DoHttp(port, "POST", "/api/fms/stream-policy",
                               R"({"fms_stream_policy":"shed"})");
    ASSERT_EQ(r_shed.status, 200) << r_shed.body;
    const auto j_shed = nlohmann::json::parse(r_shed.body);
    EXPECT_TRUE(j_shed.value("ok", false));
    EXPECT_EQ(j_shed.value("fms_stream_policy", ""), "shed");
    EXPECT_EQ(j_shed.value("fms_stream_mode_active", ""), "none");
    EXPECT_FALSE(j_shed.value("stream_shed_for_fms", true));

    const auto st_shed =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_EQ(st_shed.value("fms_stream_policy", ""), "shed");
    EXPECT_TRUE(st_shed.value("unsaved_changes", false));

    const auto r_norm = DoHttp(port, "POST", "/api/fms/stream-policy",
                               R"({"fms_stream_policy":"normal"})");
    ASSERT_EQ(r_norm.status, 200) << r_norm.body;
    EXPECT_EQ(nlohmann::json::parse(r_norm.body).value("fms_stream_policy", ""),
              "normal");

    // 4. Match Lock enforces HTTP 423 fail-closed.
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/match-lock",
                     R"({"locked":true})")
                  .status,
              200);
    const auto r_locked = DoHttp(port, "POST", "/api/fms/stream-policy",
                                 R"({"fms_stream_policy":"shed"})");
    EXPECT_EQ(r_locked.status, 423);
    EXPECT_EQ(
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body)
            .value("fms_stream_policy", ""),
        "normal");
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/match-lock",
                     R"({"locked":false})")
                  .status,
              200);

    // 5. /api/config/export and /api/config/import round-trip & fail-closed.
    const auto exp_resp = DoHttp(port, "GET", "/api/config/export");
    ASSERT_EQ(exp_resp.status, 200);
    auto exp_json = nlohmann::json::parse(exp_resp.body);
    EXPECT_EQ(exp_json.value("fms_stream_policy", ""), "normal");

    auto bad_import = exp_json;
    bad_import["fms_stream_policy"] = "bogus";
    EXPECT_EQ(
        DoHttp(port, "POST", "/api/config/import", bad_import.dump()).status,
        400);

    exp_json["fms_stream_policy"] = "shed";
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/config/import", exp_json.dump()).status,
        200);
    EXPECT_EQ(
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body)
            .value("fms_stream_policy", ""),
        "shed");

    // 6. Save config clears unsaved_changes and persists across restart.
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
    EXPECT_FALSE(
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body)
            .value("unsaved_changes", true));

    srv.Stop();
  }

  // Restart server and verify "shed" policy persisted cleanly.
  {
    VisionServer srv2(scfg);
    ASSERT_TRUE(srv2.Start());
    const auto st_reloaded = nlohmann::json::parse(
        DoHttp(srv2.bound_port(), "GET", "/api/state").body);
    EXPECT_EQ(st_reloaded.value("fms_stream_policy", ""), "shed");
    EXPECT_FALSE(st_reloaded.value("unsaved_changes", true));
    srv2.Stop();
  }

  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
}

TEST(Perf2027UpgradesTest, FmsStreamSheddingHelperAndLiveWsBinarySuppression) {
  // Pure predicate unit checks across all 3 policies: ONLY real FMS-attached
  // enabled matches trigger low_bw or shed.
  vision::FmsState fms;
  EXPECT_EQ(ActiveFmsStreamMode(fms, vision::kFmsStreamPolicyLowBw),
            kFmsStreamModeNone);
  EXPECT_EQ(ActiveFmsStreamMode(fms, vision::kFmsStreamPolicyShed),
            kFmsStreamModeNone);
  EXPECT_EQ(ActiveFmsStreamMode(fms, vision::kFmsStreamPolicyNormal),
            kFmsStreamModeNone);
  EXPECT_FALSE(ShouldShedBrowserVideoForFms(fms));

  fms.connected = true;
  fms.control_word =
      vision::kFmsControlDsAttachedBit | vision::kFmsControlEnabledBit;
  EXPECT_EQ(ActiveFmsStreamMode(fms, vision::kFmsStreamPolicyLowBw),
            kFmsStreamModeNone)
      << "Shop/pit DS-only practice must NOT throttle video";
  EXPECT_FALSE(ShouldShedBrowserVideoForFms(fms))
      << "Shop/pit DS-only practice must NOT shed video";

  fms.control_word = vision::kFmsControlFmsAttachedBit;
  EXPECT_EQ(ActiveFmsStreamMode(fms, vision::kFmsStreamPolicyLowBw),
            kFmsStreamModeNone)
      << "Disabled pre-match on FMS must NOT throttle video";
  EXPECT_FALSE(ShouldShedBrowserVideoForFms(fms))
      << "Disabled pre-match on FMS must NOT shed video";

  fms.control_word =
      vision::kFmsControlFmsAttachedBit | vision::kFmsControlEnabledBit;
  EXPECT_EQ(ActiveFmsStreamMode(fms, vision::kFmsStreamPolicyLowBw),
            vision::kFmsStreamPolicyLowBw);
  EXPECT_FALSE(
      ShouldShedBrowserVideoForFms(fms, vision::kFmsStreamPolicyLowBw));
  EXPECT_EQ(ActiveFmsStreamMode(fms, vision::kFmsStreamPolicyShed),
            vision::kFmsStreamPolicyShed);
  EXPECT_TRUE(ShouldShedBrowserVideoForFms(fms, vision::kFmsStreamPolicyShed));
  EXPECT_TRUE(ShouldShedBrowserVideoForFms(fms));
  EXPECT_EQ(ActiveFmsStreamMode(fms, vision::kFmsStreamPolicyNormal),
            kFmsStreamModeNone);
  EXPECT_FALSE(
      ShouldShedBrowserVideoForFms(fms, vision::kFmsStreamPolicyNormal));

  fms.connected = false;
  EXPECT_EQ(ActiveFmsStreamMode(fms, vision::kFmsStreamPolicyLowBw),
            kFmsStreamModeNone);
  EXPECT_FALSE(ShouldShedBrowserVideoForFms(fms));

  // Live E2E check with an in-process mock NT4 server toggling FMSControlData
  // across all three policies: low_bw (default), shed, and normal.
  int nt_listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(nt_listen_fd, 0);
  int one = 1;
  ::setsockopt(nt_listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in nt_addr{};
  nt_addr.sin_family = AF_INET;
  nt_addr.sin_port = htons(0);
  nt_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::bind(nt_listen_fd, reinterpret_cast<sockaddr*>(&nt_addr),
                   sizeof(nt_addr)),
            0);
  socklen_t nt_len = sizeof(nt_addr);
  ASSERT_EQ(::getsockname(nt_listen_fd, reinterpret_cast<sockaddr*>(&nt_addr),
                          &nt_len),
            0);
  const uint16_t nt_port = ntohs(nt_addr.sin_port);
  ASSERT_EQ(::listen(nt_listen_fd, 4), 0);

  std::atomic<bool> stop_nt{false};
  std::atomic<int32_t> control_word{vision::kFmsControlFmsAttachedBit};
  std::thread nt_thread([&]() {
    while (!stop_nt.load(std::memory_order_acquire)) {
      pollfd pfd{.fd = nt_listen_fd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 20) <= 0) continue;
      const int cfd = ::accept(nt_listen_fd, nullptr, nullptr);
      if (cfd < 0) continue;
      timeval tv{.tv_sec = 0, .tv_usec = 20000};
      ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      std::string req;
      char hbuf[1024];
      while (!stop_nt.load(std::memory_order_acquire) &&
             req.find("\r\n\r\n") == std::string::npos) {
        const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
        if (n > 0) req.append(hbuf, static_cast<size_t>(n));
        if (n == 0) break;
      }
      const auto kpos = req.find("Sec-WebSocket-Key: ");
      if (kpos == std::string::npos) {
        ::close(cfd);
        continue;
      }
      const auto kend = req.find("\r\n", kpos);
      const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
      const std::string resp =
          "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
          "Connection: Upgrade\r\nSec-WebSocket-Accept: " +
          nt4::ComputeWebSocketAcceptKey(key) +
          "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
      ::send(cfd, resp.data(), resp.size(), 0);

      // Announce /FMSInfo/FMSControlData (id=77, int).
      const std::string ann =
          nlohmann::json::array(
              {{{"method", "announce"},
                {"params",
                 {{"name", "/FMSInfo/FMSControlData"},
                  {"id", 77},
                  {"type", "int"}}}}})
              .dump();
      const auto ann_ws = nt4::EncodeWsFrame(
          nt4::WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann.data()),
          ann.size(), false);
      ::send(cfd, ann_ws.data(), ann_ws.size(), 0);

      int32_t last_sent = -1;
      int64_t ts_us = 100000;
      uint8_t rx_tmp[1024];
      while (!stop_nt.load(std::memory_order_acquire)) {
        const int32_t cw = control_word.load(std::memory_order_acquire);
        if (cw != last_sent) {
          ts_us += 20000;
          auto mp = nt4::EncodeNt4DataFrame(nt4::Nt4BinaryFrame{
              77, ts_us, static_cast<int32_t>(nt4::Nt4TypeId::kInt),
              static_cast<int64_t>(cw)});
          auto ws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, mp.data(),
                                       mp.size(), false);
          if (::send(cfd, ws.data(), ws.size(), 0) <= 0) break;
          last_sent = cw;
        }
        const ssize_t n = ::recv(cfd, rx_tmp, sizeof(rx_tmp), 0);
        if (n == 0) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      ::close(cfd);
    }
  });

  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = true;
  scfg.demo_camera_count = 1;
  scfg.width = 640;
  scfg.height = 360;
  scfg.fps = 30.0;
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = true;
  scfg.nt4_config.server_host = "127.0.0.1";
  scfg.nt4_config.server_port = nt_port;
  scfg.nt4_config.reconnect_interval_ms = 50;

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t http_port = srv.bound_port();

  // Discover the demo camera stable_key and configure full-scale (640x360)
  // primary stream at 20 fps so primary vs forced low_bw thumbnail (<=320 px,
  // <=4 fps) is unambiguously distinguishable.
  const auto init_state =
      nlohmann::json::parse(DoHttp(http_port, "GET", "/api/state").body);
  ASSERT_TRUE(init_state.contains("cameras"));
  ASSERT_GE(init_state["cameras"].size(), 1u);
  const std::string cam_key =
      init_state["cameras"][0]["stable_key"].get<std::string>();
  ASSERT_EQ(
      DoHttp(http_port, "POST", "/api/cameras/" + cam_key + "/config",
             R"({"stream":{"enabled":true,"scale":1.0,"max_fps":20.0,"quality":85}})")
          .status,
      200);

  // Open a /ws client in "detail" view selecting `cam_key` (full primary stream).
  const int ws_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(ws_fd, 0);
  timeval ws_tv{.tv_sec = 0, .tv_usec = 80000};
  ::setsockopt(ws_fd, SOL_SOCKET, SO_RCVTIMEO, &ws_tv, sizeof(ws_tv));
  sockaddr_in http_addr{};
  http_addr.sin_family = AF_INET;
  http_addr.sin_port = htons(http_port);
  http_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::connect(ws_fd, reinterpret_cast<sockaddr*>(&http_addr),
                      sizeof(http_addr)),
            0);
  const std::string ws_req =
      "GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
      "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
      "Sec-WebSocket-Version: 13\r\n\r\n";
  ASSERT_GT(::send(ws_fd, ws_req.data(), ws_req.size(), 0), 0);

  struct Vis2HeaderInfo {
    uint32_t flags{0};
    uint32_t width{0};
    uint32_t height{0};
  };
  std::vector<uint8_t> ws_rx;
  bool handshake_done = false;
  auto pump_ws = [&](int duration_ms, std::vector<Vis2HeaderInfo>& out_vis2,
                     int& out_text_or_pong) {
    const auto deadline = std::chrono::steady_clock::now() +
                          std::chrono::milliseconds(duration_ms);
    uint8_t buf[16384];
    while (std::chrono::steady_clock::now() < deadline) {
      const ssize_t n = ::recv(ws_fd, buf, sizeof(buf), 0);
      if (n > 0) {
        ws_rx.insert(ws_rx.end(), buf, buf + n);
        if (!handshake_done) {
          const std::string_view sv(
              reinterpret_cast<const char*>(ws_rx.data()), ws_rx.size());
          const size_t sep = sv.find("\r\n\r\n");
          if (sep != std::string_view::npos) {
            ws_rx.erase(ws_rx.begin(),
                        ws_rx.begin() + static_cast<std::ptrdiff_t>(sep + 4));
            handshake_done = true;
          }
        }
        if (handshake_done) {
          nt4::WsFrame f;
          while (nt4::TryDecodeWsFrame(ws_rx, f)) {
            if (f.opcode == nt4::WsOpcode::kBinary &&
                f.payload.size() >= kVis2HeaderBytes) {
              uint32_t magic = 0;
              Vis2HeaderInfo info;
              std::memcpy(&magic, f.payload.data() + kVis2OffsetMagic,
                          sizeof(magic));
              std::memcpy(&info.flags, f.payload.data() + kVis2OffsetFlags,
                          sizeof(info.flags));
              std::memcpy(&info.width, f.payload.data() + kVis2OffsetWidth,
                          sizeof(info.width));
              std::memcpy(&info.height, f.payload.data() + kVis2OffsetHeight,
                          sizeof(info.height));
              EXPECT_EQ(magic, kVis2Magic);
              out_vis2.push_back(info);
            } else if (f.opcode == nt4::WsOpcode::kText ||
                       f.opcode == nt4::WsOpcode::kPong) {
              ++out_text_or_pong;
            }
          }
        }
      }
    }
  };

  // Complete the 101 Switching Protocols handshake before sending control
  // frames (and still verify pipelined frames in a dedicated test below).
  {
    const auto hs_deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
    std::vector<Vis2HeaderInfo> hs_vis2;
    int hs_text = 0;
    while (!handshake_done && std::chrono::steady_clock::now() < hs_deadline) {
      pump_ws(25, hs_vis2, hs_text);
    }
    ASSERT_TRUE(handshake_done) << "WS 101 Switching Protocols handshake timed out";
  }

  // Switch client into "detail" view on `cam_key` (requests full primary VIS2).
  const std::string detail_ctrl =
      nlohmann::json{{"view", "detail"}, {"select_camera", cam_key}}.dump();
  const auto detail_ws = nt4::EncodeWsFrame(
      nt4::WsOpcode::kText,
      reinterpret_cast<const uint8_t*>(detail_ctrl.data()), detail_ctrl.size(),
      /*masked=*/true);
  ASSERT_GT(::send(ws_fd, detail_ws.data(), detail_ws.size(), 0), 0);

  // 1. Pre-match disabled on FMS: full-res primary VIS2 frames (>320 px,
  //    non-thumb) MUST arrive.
  std::vector<Vis2HeaderInfo> vis2_before;
  int text_before = 0;
  pump_ws(600, vis2_before, text_before);
  bool saw_primary_before = false;
  for (const auto& v : vis2_before) {
    if ((v.flags & kVis2FlagThumb) == 0u && v.width > 320u) {
      saw_primary_before = true;
    }
  }
  EXPECT_TRUE(saw_primary_before)
      << "Expected full-res primary VIS2 frames before FMS match enable (got "
      << vis2_before.size() << " binary frames)";

  // 2. Enable FMS match under default "low_bw" policy:
  //    /api/state reports fms_stream_mode_active == "low_bw" and
  //    stream_shed_for_fms == false; even the "detail" primary WS client must
  //    receive ONLY compact <= 320 px thumbnail VIS2 frames throttled to <= 4 fps.
  control_word.store(
      vision::kFmsControlFmsAttachedBit | vision::kFmsControlEnabledBit,
      std::memory_order_release);
  bool low_bw_active = false;
  for (int i = 0; i < 120; ++i) {
    const auto st =
        nlohmann::json::parse(DoHttp(http_port, "GET", "/api/state").body);
    if (st.value("fms_stream_mode_active", "") == "low_bw") {
      EXPECT_EQ(st.value("fms_stream_policy", ""), "low_bw");
      EXPECT_FALSE(st.value("stream_shed_for_fms", true));
      low_bw_active = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(low_bw_active);

  // Drain any in-flight primary frame enqueued before FMS low_bw engaged.
  std::vector<Vis2HeaderInfo> drain_low_bw;
  int drain_text = 0;
  pump_ws(150, drain_low_bw, drain_text);

  std::vector<Vis2HeaderInfo> vis2_low_bw;
  int text_low_bw = 0;
  pump_ws(1100, vis2_low_bw, text_low_bw);
  EXPECT_GE(vis2_low_bw.size(), 2u)
      << "Expected compact thumbnail VIS2 frames during FMS low_bw mode";
  EXPECT_LE(vis2_low_bw.size(), 6u)
      << "Expected FMS low_bw mode to throttle browser video to <= 4 fps "
         "(got " << vis2_low_bw.size() << " frames in 1100 ms)";
  for (const auto& v : vis2_low_bw) {
    EXPECT_NE(v.flags & kVis2FlagThumb, 0u)
        << "FMS low_bw mode must force thumbnail flag even for detail view";
    EXPECT_LE(v.width, 320u)
        << "FMS low_bw mode must cap width to <= 320 px thumbnail";
  }

  // 3. Switch policy to "shed" during the live FMS match: ZERO binary VIS2
  //    frames while JSON state / WS pong heartbeats remain alive.
  const auto shed_resp = DoHttp(http_port, "POST", "/api/fms/stream-policy",
                                R"({"fms_stream_policy":"shed"})");
  ASSERT_EQ(shed_resp.status, 200) << shed_resp.body;
  const auto shed_json = nlohmann::json::parse(shed_resp.body);
  EXPECT_EQ(shed_json.value("fms_stream_mode_active", ""), "shed");
  EXPECT_TRUE(shed_json.value("stream_shed_for_fms", false));

  // Drain any in-flight binary frame enqueued before shedding engaged.
  std::vector<Vis2HeaderInfo> drain_shed;
  int drain_shed_text = 0;
  pump_ws(100, drain_shed, drain_shed_text);

  const std::string ping_payload = "fms-alive";
  const auto ping_ws = nt4::EncodeWsFrame(
      nt4::WsOpcode::kPing,
      reinterpret_cast<const uint8_t*>(ping_payload.data()),
      ping_payload.size(), /*masked=*/true);
  ASSERT_GT(::send(ws_fd, ping_ws.data(), ping_ws.size(), 0), 0);

  std::vector<Vis2HeaderInfo> vis2_shed;
  int text_or_pong_shed = 0;
  pump_ws(350, vis2_shed, text_or_pong_shed);
  EXPECT_EQ(vis2_shed.size(), 0u)
      << "Binary VIS2 frames must be shed during FMS enabled match under 'shed' policy";
  EXPECT_GT(text_or_pong_shed, 0)
      << "JSON state / pong heartbeats must remain alive during FMS shedding";

  // 4. Switch policy to "normal" while FMS match is still enabled:
  //    fms_stream_mode_active returns to "none" and full-res primary VIS2
  //    frames (> 320 px, non-thumb) resume immediately.
  const auto norm_resp = DoHttp(http_port, "POST", "/api/fms/stream-policy",
                                R"({"fms_stream_policy":"normal"})");
  ASSERT_EQ(norm_resp.status, 200) << norm_resp.body;
  const auto norm_json = nlohmann::json::parse(norm_resp.body);
  EXPECT_EQ(norm_json.value("fms_stream_mode_active", ""), "none");
  EXPECT_FALSE(norm_json.value("stream_shed_for_fms", true));

  std::vector<Vis2HeaderInfo> vis2_normal;
  int text_normal = 0;
  pump_ws(500, vis2_normal, text_normal);
  bool saw_primary_normal = false;
  for (const auto& v : vis2_normal) {
    if ((v.flags & kVis2FlagThumb) == 0u && v.width > 320u) {
      saw_primary_normal = true;
    }
  }
  EXPECT_TRUE(saw_primary_normal)
      << "Expected full-res primary VIS2 frames to resume under 'normal' FMS policy "
         "(got " << vis2_normal.size() << " binary frames)";

  ::close(ws_fd);
  srv.Stop();
  stop_nt.store(true, std::memory_order_release);
  ::shutdown(nt_listen_fd, SHUT_RDWR);
  if (nt_thread.joinable()) nt_thread.join();
  ::close(nt_listen_fd);
}

TEST(Perf2027UpgradesTest, WsUpgradePreservesPipelinedControlFrame) {
  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = false;
  scfg.enumerate_devices_fn = []() { return std::vector<CaptureDevice>{}; };
  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());

  const int ws_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(ws_fd, 0);
  timeval ws_tv{.tv_sec = 0, .tv_usec = 80000};
  ::setsockopt(ws_fd, SOL_SOCKET, SO_RCVTIMEO, &ws_tv, sizeof(ws_tv));
  sockaddr_in http_addr{};
  http_addr.sin_family = AF_INET;
  http_addr.sin_port = htons(srv.bound_port());
  http_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::connect(ws_fd, reinterpret_cast<sockaddr*>(&http_addr),
                      sizeof(http_addr)),
            0);

  // Coalesce HTTP Upgrade and an immediate masked WS Ping into ONE send() call
  // so the server reads both in its initial HTTP recv() buffer.
  const std::string ws_req =
      "GET /ws HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\n"
      "Connection: Upgrade\r\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
      "Sec-WebSocket-Version: 13\r\n\r\n";
  const std::string ping_body = "pipelined-ping";
  const auto ping_ws = nt4::EncodeWsFrame(
      nt4::WsOpcode::kPing,
      reinterpret_cast<const uint8_t*>(ping_body.data()), ping_body.size(),
      /*masked=*/true);
  std::vector<uint8_t> combined(ws_req.begin(), ws_req.end());
  combined.insert(combined.end(), ping_ws.begin(), ping_ws.end());
  ASSERT_EQ(::send(ws_fd, combined.data(), combined.size(), 0),
            static_cast<ssize_t>(combined.size()));

  std::vector<uint8_t> rx;
  bool handshake_done = false;
  bool got_pong = false;
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(1500);
  uint8_t buf[4096];
  while (!got_pong && std::chrono::steady_clock::now() < deadline) {
    const ssize_t n = ::recv(ws_fd, buf, sizeof(buf), 0);
    if (n > 0) {
      rx.insert(rx.end(), buf, buf + n);
      if (!handshake_done) {
        const std::string_view sv(reinterpret_cast<const char*>(rx.data()),
                                  rx.size());
        const size_t sep = sv.find("\r\n\r\n");
        if (sep != std::string_view::npos) {
          rx.erase(rx.begin(),
                   rx.begin() + static_cast<std::ptrdiff_t>(sep + 4));
          handshake_done = true;
        }
      }
      if (handshake_done) {
        nt4::WsFrame f;
        while (nt4::TryDecodeWsFrame(rx, f)) {
          if (f.opcode == nt4::WsOpcode::kPong &&
              std::string(f.payload.begin(), f.payload.end()) == ping_body) {
            got_pong = true;
          }
        }
      }
    }
  }
  EXPECT_TRUE(handshake_done);
  EXPECT_TRUE(got_pong)
      << "Server dropped WS control frame pipelined with HTTP Upgrade request";

  ::close(ws_fd);
  srv.Stop();
}

TEST(Perf2027UpgradesTest,
     OnlineQuarantineClearAutoClearOnExtrinsicsAndMatchLock) {
  const auto tmp_dir =
      TestTempBaseDir() /
      ("theia_quarantine_e2e_" + std::to_string(steady_now_ns()));
  std::filesystem::create_directories(tmp_dir);

  auto make_cam = [](const std::string& key, const std::string& name,
                     double y_m,
                     std::optional<CameraExtrinsics> mount_err = std::nullopt) {
    SeededCameraConfig c;
    c.stable_key = key;
    c.name = name;
    c.width = 640;
    c.height = 360;
    c.fps = 60.0;
    c.has_camera_model = true;
    c.camera_model = gpu_apriltags::CameraModel::make_pinhole(
        520.0, 520.0, 320.0, 180.0, 640, 360);
    c.extrinsics =
        CameraExtrinsics::FromXyzYprDeg(0.25, y_m, 0.45, 0.0, -5.0, 0.0);
    c.sim_mount_error = mount_err;
    return c;
  };

  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = true;
  scfg.sim_mode = true;
  scfg.sim_rasterize = false;
  scfg.sim_require_external_truth = true;
  scfg.field_layout_path = "demo-arena";
  scfg.config_path = tmp_dir / "vision_config.json";
  scfg.record_dir = tmp_dir / "rec";
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = false;
  scfg.seeded_cameras = {
      make_cam("sim-good-a", "front-left", 0.20),
      make_cam("sim-good-b", "front-right", -0.20),
      make_cam("sim-bumped", "front-bumped", 0.0,
               CameraExtrinsics::FromXyzYprDeg(0.0, 0.0, 0.0, 14.0, 0.0, 0.0)),
  };
  scfg.sim_truth_provider = [](const std::string& /*cam_name*/,
                               int64_t capture_ns) -> SimTruthSample {
    SimTruthSample s;
    s.active = true;
    s.robot_pose = Pose3d::FromSE3(MakeFieldRobotPose(2.5, 4.0, 0.0, 0.0));
    s.visible_tag_mask = 0;
    s.occlusion_active = false;
    s.truth_time_ns = capture_ns;
    return s;
  };

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  auto wait_for_quarantine = [&](bool expected) -> nlohmann::json {
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(6);
    nlohmann::json last;
    while (std::chrono::steady_clock::now() < deadline) {
      last = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
      const auto* bumped = FindCameraJson(last, "sim-bumped");
      if (bumped && bumped->value("quarantined", !expected) == expected) {
        return last;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    return last;
  };

  // 1. Wait for front-bumped to latch quarantine automatically after >= 15 bad frames.
  const auto st_q = wait_for_quarantine(true);
  const auto* bumped = FindCameraJson(st_q, "sim-bumped");
  const auto* good_a = FindCameraJson(st_q, "sim-good-a");
  const auto* good_b = FindCameraJson(st_q, "sim-good-b");
  ASSERT_NE(bumped, nullptr);
  ASSERT_NE(good_a, nullptr);
  ASSERT_NE(good_b, nullptr);
  EXPECT_TRUE((*bumped)["quarantined"].get<bool>())
      << "fusion=" << st_q["fusion"].dump()
      << " cameras=" << st_q["cameras"].dump();
  EXPECT_EQ((*bumped)["quarantine_reason"], "sustained_pose_bias");
  EXPECT_TRUE((*bumped)["quarantine_residual_m"].get<double>() >
                  kQuarantineResidualThresholdM ||
              (*bumped)["quarantine_residual_deg"].get<double>() >
                  kQuarantineResidualThresholdDeg);
  EXPECT_FALSE((*good_a)["quarantined"].get<bool>());
  EXPECT_FALSE((*good_b)["quarantined"].get<bool>());

  // Fusion excludes sim-bumped with exclude_reason == "quarantined" and reports
  // accurate pose from the 2 healthy siblings.
  EXPECT_TRUE(st_q["fusion"]["valid"].get<bool>());
  EXPECT_NEAR(st_q["fusion"]["pose_2d"]["x_m"].get<double>(), 2.5, 0.08);
  EXPECT_EQ(st_q["fusion"]["quarantined_cameras"],
            nlohmann::json::array({"front-bumped"}));
  EXPECT_EQ(st_q["fusion"]["quarantined_camera_keys"],
            nlohmann::json::array({"sim-bumped"}));
  bool found_bumped_pose = false;
  for (const auto& pp : st_q["fusion"]["per_camera_poses"]) {
    if (pp["stable_key"] == "sim-bumped") {
      found_bumped_pose = true;
      EXPECT_FALSE(pp["included_in_fusion"].get<bool>());
      EXPECT_EQ(pp["exclude_reason"], "quarantined");
    }
  }
  EXPECT_TRUE(found_bumped_pose);

  // 2. Unknown camera returns 404; Match Lock returns 423.
  EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/no-such-cam/quarantine/clear", "{}")
                .status,
            404);
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
          .status,
      200);
  EXPECT_EQ(DoHttp(port, "POST", "/api/cameras/sim-bumped/quarantine/clear", "{}")
                .status,
            423);
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})")
          .status,
      200);

  // 3. Explicit POST /quarantine/clear returns 200 and clears the latch.
  const auto clr =
      DoHttp(port, "POST", "/api/cameras/sim-bumped/quarantine/clear", "{}");
  ASSERT_EQ(clr.status, 200) << clr.body;
  const auto clr_j = nlohmann::json::parse(clr.body);
  EXPECT_TRUE(clr_j["ok"].get<bool>());
  EXPECT_EQ(clr_j["stable_key"], "sim-bumped");
  EXPECT_FALSE(clr_j["quarantined"].get<bool>());

  // 4. After re-latching, POST /extrinsics auto-clears quarantine immediately.
  const auto st_relatch = wait_for_quarantine(true);
  ASSERT_TRUE((*FindCameraJson(st_relatch, "sim-bumped"))["quarantined"]
                  .get<bool>());
  const auto ext_resp = DoHttp(
      port, "POST", "/api/cameras/sim-bumped/extrinsics",
      R"({"x_m":0.25,"y_m":0.0,"z_m":0.45,"roll_deg":0.0,"pitch_deg":-5.0,"yaw_deg":0.0})");
  ASSERT_EQ(ext_resp.status, 200) << ext_resp.body;
  const auto ext_j = nlohmann::json::parse(ext_resp.body);
  EXPECT_FALSE((*FindCameraJson(ext_j, "sim-bumped"))["quarantined"].get<bool>());

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(Perf2027UpgradesTest, BlurCappedAutoExposureValidationAndRoundTrip) {
  const auto tmp_dir =
      TestTempBaseDir() /
      ("theia_blur_ae_http_" + std::to_string(steady_now_ns()));
  std::filesystem::create_directories(tmp_dir);
  const auto cfg_path = tmp_dir / "vision_config.json";

  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = true;
  scfg.demo_camera_count = 1;
  scfg.config_path = cfg_path;
  scfg.record_dir = tmp_dir / "rec";
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = false;
  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  const auto st0 = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  ASSERT_GE(st0["cameras"].size(), 1u);
  const std::string key0 = st0["cameras"][0]["stable_key"].get<std::string>();
  const std::string ctrl_url = "/api/cameras/" + key0 + "/controls";

  // 1. Reject invalid blur_capped_ae / max_auto_exposure_ms fail-closed (400).
  for (const char* bad_body : {
           R"({"blur_capped_ae":"yes"})",
           R"({"blur_capped_ae":true,"max_auto_exposure_ms":0.1})",
           R"({"blur_capped_ae":true,"max_auto_exposure_ms":25.0})",
           R"({"blur_capped_ae":true,"max_auto_exposure_ms":-1.0})",
           R"({"max_auto_exposure_ms":"fast"})",
       }) {
    EXPECT_EQ(DoHttp(port, "POST", ctrl_url, bad_body).status, 400)
        << "Expected 400 for body: " << bad_body;
  }

  // 2. Match Lock blocks POST /controls with 423.
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
          .status,
      200);
  EXPECT_EQ(
      DoHttp(port, "POST", ctrl_url,
             R"({"blur_capped_ae":true,"max_auto_exposure_ms":2.5})")
          .status,
      423);
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})")
          .status,
      200);

  // 3. Enabling blur_capped_ae forces hardware auto_exposure=false & auto_gain=false
  //    and round-trips through /api/state and /api/config/save.
  const auto ok_resp = DoHttp(
      port, "POST", ctrl_url,
      R"({"blur_capped_ae":true,"max_auto_exposure_ms":2.5,"auto_exposure":true,"auto_gain":true})");
  ASSERT_EQ(ok_resp.status, 200) << ok_resp.body;
  const auto st1 = nlohmann::json::parse(ok_resp.body);
  const auto* c1 = FindCameraJson(st1, key0);
  ASSERT_NE(c1, nullptr);
  EXPECT_TRUE((*c1)["requested_controls"]["blur_capped_ae"].get<bool>());
  EXPECT_DOUBLE_EQ(
      (*c1)["requested_controls"]["max_auto_exposure_ms"].get<double>(), 2.5);
  EXPECT_FALSE((*c1)["requested_controls"]["auto_exposure"].get<bool>());
  EXPECT_FALSE((*c1)["requested_controls"]["auto_gain"].get<bool>());
  EXPECT_TRUE((*c1)["actual_controls"]["blur_capped_ae"].get<bool>());
  EXPECT_DOUBLE_EQ(
      (*c1)["actual_controls"]["max_auto_exposure_ms"].get<double>(), 2.5);

  ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);
  VisionConfig saved;
  std::string err;
  ASSERT_TRUE(LoadFromFile(cfg_path, &saved, &err)) << err;
  ASSERT_EQ(saved.cameras.count(key0), 1u);
  EXPECT_TRUE(saved.cameras[key0].controls.blur_capped_ae);
  EXPECT_DOUBLE_EQ(saved.cameras[key0].controls.max_auto_exposure_ms, 2.5);
  EXPECT_FALSE(saved.cameras[key0].controls.auto_exposure);
  EXPECT_FALSE(saved.cameras[key0].controls.auto_gain);

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(Perf2027UpgradesTest, SpinTestLatencyCalibrationEndToEndAndFailClosed) {
  const auto tmp_dir =
      TestTempBaseDir() /
      ("theia_latency_cal_e2e_" + std::to_string(steady_now_ns()));
  std::filesystem::create_directories(tmp_dir);

  // Spin up an in-process mock NT4 server streaming sinusoidal gyro yaw
  // (A=0.22 rad, f=0.8 Hz -> peak omega ~63 deg/s) synchronized via RTT.
  int nt_listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(nt_listen_fd, 0);
  int one = 1;
  ::setsockopt(nt_listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in nt_addr{};
  nt_addr.sin_family = AF_INET;
  nt_addr.sin_port = htons(0);
  nt_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::bind(nt_listen_fd, reinterpret_cast<sockaddr*>(&nt_addr),
                   sizeof(nt_addr)),
            0);
  socklen_t nt_len = sizeof(nt_addr);
  ASSERT_EQ(::getsockname(nt_listen_fd, reinterpret_cast<sockaddr*>(&nt_addr),
                          &nt_len),
            0);
  const uint16_t nt_port = ntohs(nt_addr.sin_port);
  ASSERT_EQ(::listen(nt_listen_fd, 4), 0);

  constexpr double kSpinAmpRad = 0.22;
  constexpr double kSpinFreqHz = 0.8;
  constexpr double kSimulatedLagMs = 30.0;
  constexpr int64_t kSimulatedLagNs = 30'000'000LL;
  const int64_t epoch_ns = steady_now_ns();
  auto yaw_at_ns = [&](int64_t t_ns) noexcept -> double {
    const double t_s = static_cast<double>(t_ns - epoch_ns) * vision::kSecondsPerNs;
    return kSpinAmpRad * std::sin(2.0 * std::numbers::pi * kSpinFreqHz * t_s);
  };

  std::atomic<bool> stop_nt{false};
  std::atomic<bool> publish_gyro{false};
  std::thread nt_thread([&]() {
    while (!stop_nt.load(std::memory_order_acquire)) {
      pollfd pfd{.fd = nt_listen_fd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 20) <= 0) continue;
      const int cfd = ::accept(nt_listen_fd, nullptr, nullptr);
      if (cfd < 0) continue;
      timeval tv{.tv_sec = 0, .tv_usec = 10000};
      ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      std::string req;
      char hbuf[1024];
      while (!stop_nt.load(std::memory_order_acquire) &&
             req.find("\r\n\r\n") == std::string::npos) {
        const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
        if (n > 0) req.append(hbuf, static_cast<size_t>(n));
        if (n == 0) break;
      }
      const auto kpos = req.find("Sec-WebSocket-Key: ");
      if (kpos == std::string::npos) {
        ::close(cfd);
        continue;
      }
      const auto kend = req.find("\r\n", kpos);
      const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
      const std::string resp =
          "HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\n"
          "Connection: Upgrade\r\nSec-WebSocket-Accept: " +
          nt4::ComputeWebSocketAcceptKey(key) +
          "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
      ::send(cfd, resp.data(), resp.size(), 0);

      const std::string ann =
          nlohmann::json::array(
              {{{"method", "announce"},
                {"params",
                 {{"name", "/vision/gyro_yaw_rad"},
                  {"id", 42},
                  {"type", "double"}}}}})
              .dump();
      const auto ann_ws = nt4::EncodeWsFrame(
          nt4::WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann.data()),
          ann.size(), false);
      ::send(cfd, ann_ws.data(), ann_ws.size(), 0);

      std::vector<uint8_t> rx;
      uint8_t tmp[2048];
      while (!stop_nt.load(std::memory_order_acquire)) {
        const ssize_t n = ::recv(cfd, tmp, sizeof(tmp), 0);
        if (n == 0) break;
        if (n > 0) {
          rx.insert(rx.end(), tmp, tmp + n);
          nt4::WsFrame f;
          while (nt4::TryDecodeWsFrame(rx, f)) {
            if (f.opcode == nt4::WsOpcode::kBinary) {
              std::vector<nt4::Nt4BinaryFrame> frames;
              nt4::DecodeNt4DataFrames(f.payload.data(), f.payload.size(),
                                       frames);
              for (const auto& df : frames) {
                if (df.topic_id == -1) {
                  const int64_t tx_us =
                      std::holds_alternative<int64_t>(df.value)
                          ? std::get<int64_t>(df.value)
                          : 0;
                  const int64_t srv_us = steady_now_ns() / 1000LL;
                  auto rmp = nt4::EncodeNt4DataFrame(nt4::Nt4BinaryFrame{
                      -1, srv_us, static_cast<int32_t>(nt4::Nt4TypeId::kInt),
                      tx_us});
                  auto rws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary,
                                                rmp.data(), rmp.size(), false);
                  ::send(cfd, rws.data(), rws.size(), 0);
                }
              }
            }
          }
        }
        if (publish_gyro.load(std::memory_order_acquire)) {
          const int64_t now_ns = steady_now_ns();
          const double gyro_yaw = yaw_at_ns(now_ns);
          auto mp = nt4::EncodeNt4DataFrame(nt4::Nt4BinaryFrame{
              42, now_ns / 1000LL,
              static_cast<int32_t>(nt4::Nt4TypeId::kDouble), gyro_yaw});
          auto ws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, mp.data(),
                                       mp.size(), false);
          if (::send(cfd, ws.data(), ws.size(), 0) <= 0) break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
      }
      ::close(cfd);
    }
  });

  SeededCameraConfig cam;
  cam.stable_key = "sim-spin";
  cam.name = "front";
  cam.width = 640;
  cam.height = 360;
  cam.fps = 50.0;
  cam.has_camera_model = true;
  cam.camera_model = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 180.0, 640, 360);
  cam.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.45, 0.0, -5.0, 0.0);

  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = true;
  scfg.sim_mode = true;
  scfg.sim_rasterize = false;
  scfg.sim_require_external_truth = true;
  scfg.field_layout_path = "demo-arena";
  scfg.config_path = tmp_dir / "vision_config.json";
  scfg.record_dir = tmp_dir / "rec";
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = true;
  scfg.nt4_config.server_host = "127.0.0.1";
  scfg.nt4_config.server_port = nt_port;
  scfg.nt4_config.use_imu_prior = true;
  scfg.nt4_config.reconnect_interval_ms = 50;
  scfg.seeded_cameras = {cam};
  scfg.sim_truth_provider = [&](const std::string& /*cam_name*/,
                                int64_t capture_ns) -> SimTruthSample {
    SimTruthSample s;
    s.active = true;
    // Camera sees the robot pose from 30 ms earlier than its reported
    // capture_ns timestamp (simulating +30 ms uncompensated transport lag).
    const double yaw = yaw_at_ns(capture_ns - kSimulatedLagNs);
    s.robot_pose = Pose3d::FromSE3(MakeFieldRobotPose(2.5, 4.0, yaw, 0.0));
    s.visible_tag_mask = 0;
    s.occlusion_active = false;
    s.truth_time_ns = capture_ns;
    return s;
  };

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Wait for NT4 RTT sync so gyro timestamps align cleanly.
  for (int i = 0; i < 120; ++i) {
    const auto st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    if (st["nt4"].value("clock_synced", false)) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }

  // 1. Finish without active session -> 400.
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/sim-spin/latency-calibration/finish",
             "{}")
          .status,
      400);

  // 2. Match Lock blocks start/finish/cancel with 423.
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
          .status,
      200);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/sim-spin/latency-calibration/start",
             "{}")
          .status,
      423);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/sim-spin/latency-calibration/finish",
             "{}")
          .status,
      423);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/sim-spin/latency-calibration/cancel",
             "{}")
          .status,
      423);
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})")
          .status,
      200);

  // 3. Start + cancel transitions active cleanly; finish with 0 gyro -> 422.
  const auto r_start0 = DoHttp(
      port, "POST", "/api/cameras/sim-spin/latency-calibration/start", "{}");
  ASSERT_EQ(r_start0.status, 200) << r_start0.body;
  EXPECT_TRUE(nlohmann::json::parse(r_start0.body)["active"].get<bool>());
  const auto r_cancel = DoHttp(
      port, "POST", "/api/cameras/sim-spin/latency-calibration/cancel", "{}");
  ASSERT_EQ(r_cancel.status, 200) << r_cancel.body;
  EXPECT_FALSE(nlohmann::json::parse(r_cancel.body)["active"].get<bool>());

  ASSERT_EQ(
      DoHttp(port, "POST", "/api/cameras/sim-spin/latency-calibration/start",
             "{}")
          .status,
      200);
  const auto r_no_gyro = DoHttp(
      port, "POST", "/api/cameras/sim-spin/latency-calibration/finish", "{}");
  ASSERT_EQ(r_no_gyro.status, 422) << r_no_gyro.body;
  EXPECT_FALSE(nlohmann::json::parse(r_no_gyro.body)["ok"].get<bool>());

  // 4. Enable live spinning NT4 gyro stream, run spin test >= 1.2s, solve & apply.
  publish_gyro.store(true, std::memory_order_release);
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/cameras/sim-spin/latency-calibration/start",
             "{}")
          .status,
      200);

  const auto spin_deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(6);
  bool enough_samples = false;
  while (std::chrono::steady_clock::now() < spin_deadline) {
    const auto st = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    const auto* c = FindCameraJson(st, "sim-spin");
    if (c && c->contains("latency_calibration")) {
      const auto& lc = (*c)["latency_calibration"];
      if (lc.value("active", false) && lc.value("sample_count", 0u) >= 35u &&
          lc.value("gyro_sample_count", 0u) >= 60u &&
          lc.value("elapsed_s", 0.0) >= 1.2) {
        enough_samples = true;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  ASSERT_TRUE(enough_samples);

  const auto r_fin = DoHttp(
      port, "POST", "/api/cameras/sim-spin/latency-calibration/finish",
      R"({"apply":true})");
  ASSERT_EQ(r_fin.status, 200) << r_fin.body;
  const auto fin_j = nlohmann::json::parse(r_fin.body);
  EXPECT_TRUE(fin_j["ok"].get<bool>());
  EXPECT_TRUE(fin_j["applied"].get<bool>());
  EXPECT_NEAR(fin_j["solved_latency_offset_ms"].get<double>(), kSimulatedLagMs,
              8.0);
  EXPECT_GT(fin_j["r_squared"].get<double>(), 0.85);
  EXPECT_GT(fin_j["peak_omega_deg_s"].get<double>(), 30.0);

  const auto st_after =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
  const auto* c_after = FindCameraJson(st_after, "sim-spin");
  ASSERT_NE(c_after, nullptr);
  EXPECT_FALSE((*c_after)["latency_calibration"]["active"].get<bool>());
  EXPECT_NEAR((*c_after)["latency_offset_ms"].get<double>(),
              fin_j["solved_latency_offset_ms"].get<double>(), 1e-6);
  EXPECT_TRUE(st_after["unsaved_changes"].get<bool>());

  srv.Stop();
  stop_nt.store(true, std::memory_order_release);
  ::shutdown(nt_listen_fd, SHUT_RDWR);
  if (nt_thread.joinable()) nt_thread.join();
  ::close(nt_listen_fd);
  std::filesystem::remove_all(tmp_dir);
}

TEST(Perf2027UpgradesTest, EventDrivenFusionRateAndLowCaptureToFusionLatency) {
  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = true;
  scfg.sim_mode = true;
  scfg.sim_rasterize = false;
  scfg.demo_camera_count = 1;
  scfg.width = 640;
  scfg.height = 360;
  scfg.fps = 100.0;
  scfg.field_layout_path = "demo-arena";
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = false;

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Wait up to 2.5 s for the event-driven FusionAndNtLoop to settle well above
  // the legacy 33.3 Hz (30 ms polling) cap.
  double best_hz = 0.0;
  double last_compute_us = -1.0;
  double last_cap_to_fusion_ms = -1.0;
  bool reached_high_rate = false;
  for (int i = 0; i < 100; ++i) {
    const auto resp = DoHttp(port, "GET", "/api/state");
    ASSERT_EQ(resp.status, 200);
    const auto st = nlohmann::json::parse(resp.body);
    if (st.contains("fusion") && st["fusion"].is_object() &&
        st["fusion"].value("valid", false)) {
      const double hz = st["fusion"].value("fusion_hz", 0.0);
      const double comp_us = st["fusion"].value("fusion_compute_us", -1.0);
      const double lat_ms = st["fusion"].value("capture_to_fusion_ms", -1.0);
      if (hz > best_hz) {
        best_hz = hz;
        last_compute_us = comp_us;
        last_cap_to_fusion_ms = lat_ms;
      }
      if (hz > 50.0 && lat_ms >= 0.0 && lat_ms < 15.0) {
        reached_high_rate = true;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }

  EXPECT_TRUE(reached_high_rate)
      << "Expected event-driven fusion_hz > 50 Hz and capture_to_fusion_ms < 15 ms "
         "(best_hz=" << best_hz << ", compute_us=" << last_compute_us
      << ", capture_to_fusion_ms=" << last_cap_to_fusion_ms << ")";
  EXPECT_GT(best_hz, 50.0);
  EXPECT_GE(last_compute_us, 0.0);
  EXPECT_TRUE(std::isfinite(last_compute_us));
  EXPECT_GE(last_cap_to_fusion_ms, 0.0);
  EXPECT_LT(last_cap_to_fusion_ms, 15.0);

  srv.Stop();
}

std::filesystem::path MakeUniqueHardeningTempDir(const std::string& prefix) {
  std::filesystem::path base = std::filesystem::temp_directory_path();
  if (const char* td = std::getenv("TEST_TMPDIR"); td && *td) {
    base = std::filesystem::path(td);
  }
  const auto dir = base / (prefix + "_" + std::to_string(::getpid()) + "_" +
                           std::to_string(vision::steady_now_ns()));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  return dir;
}

TEST(UsbReliabilityHardeningTest,
     BlockedUvcSetControlsNeverStallsSiblingFusionOrServerStop) {
  struct BlockGate {
    std::mutex mu;
    std::condition_variable cv;
    bool entered{false};
    bool released{false};
  };
  auto gate = std::make_shared<BlockGate>();

  class WedgedUvcSource final : public CameraSource {
   public:
    WedgedUvcSource(CameraSourceConfig cfg, std::shared_ptr<BlockGate> gate)
        : cfg_(std::move(cfg)),
          mode_{cfg_.width, cfg_.height, cfg_.fps, cfg_.format},
          controls_(cfg_.controls),
          gate_(std::move(gate)) {}
    uint32_t camera_id() const override { return cfg_.camera_id; }
    std::string device_id() const override { return cfg_.device_path; }
    std::string name() const override { return cfg_.name; }
    std::string stable_key() const override { return cfg_.stable_key; }
    std::string usb_port() const override { return cfg_.usb_port; }
    std::vector<CameraMode> SupportedModes() const override { return {mode_}; }
    CameraMode CurrentMode() const override { return mode_; }
    CameraMode RequestedMode() const override { return mode_; }
    CameraMode NegotiatedMode() const override { return mode_; }
    bool SetMode(const CameraMode& m) override {
      mode_ = m;
      return true;
    }
    CameraControls GetControls() const override {
      std::lock_guard lk(mu_);
      return controls_;
    }
    bool SetControls(const CameraControls& c) override {
      {
        std::lock_guard lk(gate_->mu);
        gate_->entered = true;
      }
      gate_->cv.notify_all();
      {
        std::unique_lock lk(gate_->mu);
        gate_->cv.wait(lk, [&]() { return gate_->released; });
      }
      std::lock_guard lk(mu_);
      controls_ = c;
      return true;
    }
    void SetFrameCallback(FrameCallback cb) override {
      std::lock_guard lk(mu_);
      frame_cb_ = std::move(cb);
    }
    void SetConnectionCallback(ConnectionCallback cb) override {
      std::lock_guard lk(mu_);
      conn_cb_ = std::move(cb);
    }
    bool Start() override {
      running_.store(true, std::memory_order_release);
      connected_.store(true, std::memory_order_release);
      return true;
    }
    void Stop() override {
      running_.store(false, std::memory_order_release);
      connected_.store(false, std::memory_order_release);
    }
    bool IsRunning() const override {
      return running_.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return connected_.load(std::memory_order_acquire);
    }

   private:
    CameraSourceConfig cfg_;
    mutable std::mutex mu_;
    CameraMode mode_;
    CameraControls controls_;
    FrameCallback frame_cb_;
    ConnectionCallback conn_cb_;
    std::shared_ptr<BlockGate> gate_;
    std::atomic<bool> running_{false};
    std::atomic<bool> connected_{false};
  };

  const auto tmp_dir = MakeUniqueHardeningTempDir("usb_wedged_uvc_test");
  std::filesystem::create_directories(tmp_dir);
  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.width = 320;
  scfg.height = 240;
  scfg.fps = 30.0;
  scfg.camera_stop_timeout_ms = 250;
  scfg.config_path = tmp_dir / "vision_config.json";
  scfg.record_dir = tmp_dir / "rec";
  scfg.models_dir = tmp_dir / "models";
  scfg.fields_dir = tmp_dir / "fields";
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = false;
  scfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    return {
        CaptureDevice{.id = "dev-wedged",
                      .name = "WedgedCam",
                      .stable_key = "0x11110000aaaa1111",
                      .usb_port = "macOS-USB-0x11110000"},
        CaptureDevice{.id = "dev-healthy",
                      .name = "HealthyCam",
                      .stable_key = "0x22220000bbbb2222",
                      .usb_port = "macOS-USB-0x22220000"},
    };
  };
  scfg.camera_source_factory =
      [gate](const CameraSourceConfig& c) -> std::unique_ptr<CameraSource> {
    if (c.stable_key == "0x11110000aaaa1111") {
      return std::make_unique<WedgedUvcSource>(c, gate);
    }
    SyntheticCameraSource::Options sopts;
    sopts.source = c;
    sopts.source.fps = 30.0;
    sopts.rasterize = false;
    return std::make_unique<SyntheticCameraSource>(sopts);
  };

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Wedge WedgedCam::SetControls() in a background HTTP worker thread.
  std::thread blocked_req([port]() {
    (void)DoHttp(port, "POST", "/api/cameras/0x11110000aaaa1111/controls",
                 R"({"auto_exposure":false,"exposure_ms":2.0})");
  });
  {
    std::unique_lock lk(gate->mu);
    ASSERT_TRUE(gate->cv.wait_for(lk, std::chrono::seconds(5),
                                  [&]() { return gate->entered; }));
  }

  // While WedgedCam is blocked inside SetControls(), /api/state must still
  // respond promptly and HealthyCam must continue processing frames!
  const auto t_start = std::chrono::steady_clock::now();
  const auto st_resp = DoHttp(port, "GET", "/api/state");
  const auto elapsed_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                              std::chrono::steady_clock::now() - t_start)
                              .count();
  ASSERT_EQ(st_resp.status, 200);
  EXPECT_LT(elapsed_ms, 1000);
  const auto st_j = nlohmann::json::parse(st_resp.body);
  const auto* healthy_j = FindCameraJson(st_j, "0x22220000bbbb2222");
  ASSERT_NE(healthy_j, nullptr);
  EXPECT_EQ((*healthy_j).value("os_fault", ""), "none");
  EXPECT_NE((*healthy_j).value("status", ""), "fault");

  // Release gate right after verifying non-blocking behavior so worker thread
  // can finish cleanly during shutdown.
  {
    std::lock_guard lk(gate->mu);
    gate->released = true;
  }
  gate->cv.notify_all();
  blocked_req.join();
  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(UsbReliabilityHardeningTest,
     MidSessionUnplugRebindMoveRejectDeadTargetDeleteOfflineAndProtectDisabledLive) {
  std::mutex dev_mu;
  std::vector<CaptureDevice> active_devs = {
      CaptureDevice{.id = "dev-a",
                    .name = "CamA",
                    .stable_key = "0x31110000aaaa1111",
                    .usb_port = "macOS-USB-0x31110000",
                    .hardware_id = "usb:aaaa:1111"},
      CaptureDevice{.id = "dev-b",
                    .name = "CamB",
                    .stable_key = "0x32220000bbbb2222",
                    .usb_port = "macOS-USB-0x32220000",
                    .hardware_id = "usb:bbbb:2222"},
  };

  const auto tmp_dir = MakeUniqueHardeningTempDir("usb_midsession_rebind_test");
  std::filesystem::create_directories(tmp_dir);
  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.width = 320;
  scfg.height = 240;
  scfg.fps = 20.0;
  scfg.config_path = tmp_dir / "vision_config.json";
  scfg.record_dir = tmp_dir / "rec";
  scfg.models_dir = tmp_dir / "models";
  scfg.fields_dir = tmp_dir / "fields";
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = false;
  scfg.enumerate_devices_fn = [&]() {
    std::lock_guard lk(dev_mu);
    return active_devs;
  };
  scfg.camera_source_factory =
      [](const CameraSourceConfig& c) -> std::unique_ptr<CameraSource> {
    SyntheticCameraSource::Options sopts;
    sopts.source = c;
    sopts.source.fps = 20.0;
    sopts.rasterize = false;
    return std::make_unique<SyntheticCameraSource>(sopts);
  };

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Give CamA a custom name and disable CamB while still physically plugged in.
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/0x31110000aaaa1111/config",
                   R"({"name":"Front_Left"})")
                .status,
            200);
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/0x32220000bbbb2222/config",
                   R"({"enabled":false})")
                .status,
            200);

  // Disabled physically plugged-in camera MUST be protected from DELETE (409).
  EXPECT_EQ(DoHttp(port, "DELETE", "/api/cameras/0x32220000bbbb2222").status,
            409);

  // Mid-session unplug CamA and rescan.
  {
    std::lock_guard lk(dev_mu);
    active_devs.erase(active_devs.begin());
  }
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/rescan", "{}").status, 200);

  // Attempting to rebind CamB ONTO mid-session unplugged CamA MUST fail closed.
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/0x32220000bbbb2222/rebind",
             R"({"target_stable_key":"0x31110000aaaa1111"})")
          .status,
      400);

  // Plug in a spare camera with a different VID:PID (adopted as fresh slot).
  {
    std::lock_guard lk(dev_mu);
    active_devs.push_back(CaptureDevice{.id = "dev-spare",
                                        .name = "SpareCam",
                                        .stable_key = "0x33330000cccc3333",
                                        .usb_port = "macOS-USB-0x33330000",
                                        .hardware_id = "usb:cccc:3333"});
  }
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/rescan", "{}").status, 200);

  // Rebind mid-session unplugged CamA onto live SpareCam -> MUST take Mode A
  // ("moved"), moving "Front_Left" onto SpareCam and removing dead CamA slot!
  const auto rebind_resp =
      DoHttp(port, "POST", "/api/cameras/0x31110000aaaa1111/rebind",
             R"({"target_stable_key":"0x33330000cccc3333"})");
  ASSERT_EQ(rebind_resp.status, 200) << rebind_resp.body;
  const auto rebind_j = nlohmann::json::parse(rebind_resp.body);
  EXPECT_EQ(rebind_j.value("action", ""), "moved");
  EXPECT_EQ(rebind_j.value("camera_name", ""), "Front_Left");
  {
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_EQ(FindCameraJson(st, "0x31110000aaaa1111"), nullptr);
    const auto* spare = FindCameraJson(st, "0x33330000cccc3333");
    ASSERT_NE(spare, nullptr);
    EXPECT_EQ((*spare)["name"].get<std::string>(), "Front_Left");
  }

  // Unplug CamB mid-session -> rescan -> DELETE /api/cameras/offline MUST prune
  // the mid-session unplugged slot!
  {
    std::lock_guard lk(dev_mu);
    active_devs.erase(active_devs.begin());  // removes dev-b, keeps dev-spare
  }
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/rescan", "{}").status, 200);
  ASSERT_EQ(DoHttp(port, "DELETE", "/api/cameras/offline").status, 200);
  {
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_EQ(FindCameraJson(st, "0x32220000bbbb2222"), nullptr);
    EXPECT_NE(FindCameraJson(st, "0x33330000cccc3333"), nullptr);
  }

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(UsbReliabilityHardeningTest,
     DuplicateStableKeyRescanPermissionDeniedNoStormAndBootRebindUnsaved) {
  std::mutex dev_mu;
  std::vector<CaptureDevice> active_devs = {
      CaptureDevice{.id = "/dev/video0",
                    .name = "LeftDup",
                    .stable_key = "usb-dup-bus",
                    .usb_port = "usb-dup-bus"},
      CaptureDevice{.id = "/dev/video2",
                    .name = "RightDup",
                    .stable_key = "usb-dup-bus",
                    .usb_port = "usb-dup-bus"},
      CaptureDevice{.id = "/dev/video4",
                    .name = "PermDeniedCam",
                    .stable_key = "0x44440000dddd4444",
                    .usb_port = "macOS-USB-0x44440000"},
  };
  std::atomic<int> perm_open_count{0};
  std::atomic<int64_t> fake_clock_ns{100LL * vision::kNsPerS};

  const auto tmp_dir = MakeUniqueHardeningTempDir("usb_dup_perm_test");
  std::filesystem::create_directories(tmp_dir);
  ServerConfig scfg;
  scfg.bind_address = "127.0.0.1";
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.width = 320;
  scfg.height = 240;
  scfg.fps = 20.0;
  scfg.clock_fn = [&]() { return fake_clock_ns.load(std::memory_order_acquire); };
  scfg.config_path = tmp_dir / "vision_config.json";
  scfg.record_dir = tmp_dir / "rec";
  scfg.models_dir = tmp_dir / "models";
  scfg.fields_dir = tmp_dir / "fields";
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = false;
  scfg.enumerate_devices_fn = [&]() {
    std::lock_guard lk(dev_mu);
    return active_devs;
  };
  scfg.camera_source_factory =
      [&](const CameraSourceConfig& c) -> std::unique_ptr<CameraSource> {
    SyntheticCameraSource::Options sopts;
    sopts.source = c;
    sopts.source.fps = 20.0;
    sopts.rasterize = false;
    auto src = std::make_unique<SyntheticCameraSource>(sopts);
    if (c.stable_key == "0x44440000dddd4444") {
      perm_open_count.fetch_add(1, std::memory_order_relaxed);
      SyntheticFaultInjection fi;
      fi.os_fault = CameraFault::kPermissionDenied;
      src->SetFaultInjection(fi);
    }
    return src;
  };

  VisionServer srv(scfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // 1. Both disambiguated duplicate-key cameras must exist ("usb-dup-bus" and
  //    "usb-dup-bus-2") and survive unplug + replug of the second camera!
  {
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    ASSERT_NE(FindCameraJson(st, "usb-dup-bus"), nullptr);
    ASSERT_NE(FindCameraJson(st, "usb-dup-bus-2"), nullptr);
  }
  // Unplug video2, rescan, then replug video2 and rescan.
  {
    std::lock_guard lk(dev_mu);
    active_devs.erase(active_devs.begin() + 1);
  }
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/rescan", "{}").status, 200);
  {
    std::lock_guard lk(dev_mu);
    active_devs.insert(active_devs.begin() + 1,
                       CaptureDevice{.id = "/dev/video2",
                                     .name = "RightDup",
                                     .stable_key = "usb-dup-bus",
                                     .usb_port = "usb-dup-bus"});
  }
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/rescan", "{}").status, 200);
  {
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    const auto* dup2 = FindCameraJson(st, "usb-dup-bus-2");
    ASSERT_NE(dup2, nullptr);
    EXPECT_EQ((*dup2).value("os_fault", ""), "none");
    EXPECT_FALSE((*dup2).value("persisted_offline", true));
  }

  // 2. Permanent kPermissionDenied fault MUST NOT spin-reopen across rescans
  //    even after advancing past reopen cooldown (10 s).
  const int opens_before = perm_open_count.load(std::memory_order_relaxed);
  fake_clock_ns.fetch_add(15LL * vision::kNsPerS, std::memory_order_acq_rel);
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/rescan", "{}").status, 200);
  fake_clock_ns.fetch_add(15LL * vision::kNsPerS, std::memory_order_acq_rel);
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/rescan", "{}").status, 200);
  EXPECT_EQ(perm_open_count.load(std::memory_order_relaxed), opens_before);

  srv.Stop();

  // 3. Boot-time USB port auto-rebind MUST report unsaved_changes: true and
  //    POST /api/config/save MUST clear both port_swapped and unsaved_changes!
  const auto rebind_cfg_path = tmp_dir / "boot_rebind_config.json";
  {
    VisionConfig vc;
    CameraConfigEntry ce;
    ce.stable_key = "0x51110000eeee5555";
    ce.name = "PortMovedCam";
    ce.usb_port = "macOS-USB-0x51110000";
    ce.hardware_id = "usb:eeee:5555";
    ce.enabled = true;
    vc.cameras[ce.stable_key] = ce;
    std::string serr;
    ASSERT_TRUE(SaveToFile(rebind_cfg_path, vc, &serr)) << serr;
  }
  ServerConfig bcfg;
  bcfg.bind_address = "127.0.0.1";
  bcfg.port = 0;
  bcfg.demo_mode = false;
  bcfg.width = 320;
  bcfg.height = 240;
  bcfg.fps = 20.0;
  bcfg.config_path = rebind_cfg_path;
  bcfg.record_dir = tmp_dir / "rec2";
  bcfg.models_dir = tmp_dir / "models2";
  bcfg.fields_dir = tmp_dir / "fields2";
  bcfg.load_persisted_config = true;
  bcfg.nt4_config.enabled = false;
  bcfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    return {CaptureDevice{.id = "dev-moved",
                          .name = "USB Camera",
                          .stable_key = "0x52220000eeee5555",
                          .usb_port = "macOS-USB-0x52220000",
                          .hardware_id = "usb:eeee:5555"}};
  };
  bcfg.camera_source_factory =
      [](const CameraSourceConfig& c) -> std::unique_ptr<CameraSource> {
    SyntheticCameraSource::Options sopts;
    sopts.source = c;
    sopts.source.fps = 20.0;
    sopts.rasterize = false;
    return std::make_unique<SyntheticCameraSource>(sopts);
  };
  VisionServer bsrv(bcfg);
  ASSERT_TRUE(bsrv.Start());
  const uint16_t bport = bsrv.bound_port();
  {
    const auto st =
        nlohmann::json::parse(DoHttp(bport, "GET", "/api/state").body);
    EXPECT_TRUE(st.value("unsaved_changes", false));
    const auto* moved = FindCameraJson(st, "0x52220000eeee5555");
    ASSERT_NE(moved, nullptr);
    EXPECT_EQ((*moved)["name"].get<std::string>(), "PortMovedCam");
    EXPECT_TRUE((*moved)["port_swapped"].get<bool>());
  }
  ASSERT_EQ(DoHttp(bport, "POST", "/api/config/save", "{}").status, 200);
  {
    const auto st =
        nlohmann::json::parse(DoHttp(bport, "GET", "/api/state").body);
    EXPECT_FALSE(st.value("unsaved_changes", true));
    const auto* moved = FindCameraJson(st, "0x52220000eeee5555");
    ASSERT_NE(moved, nullptr);
    EXPECT_FALSE((*moved)["port_swapped"].get<bool>());
  }
  bsrv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest, Wave3HttpFramingLayoutPresetsUploadsAndChunkedServing) {
  const auto tmp_dir = MakeUniqueHardeningTempDir("wave3_http_sec_test");
  std::filesystem::create_directories(tmp_dir / "rec" / "matches");
  std::filesystem::create_directories(tmp_dir / "models");
  std::filesystem::create_directories(tmp_dir / "fields");
  {
    std::ofstream sf(tmp_dir / "rec" / "secret.txt");
    sf << "secret";
    std::ofstream hf(tmp_dir / "rec" / ".hidden.bmp");
    hf << "hidden";
    std::ofstream okf(tmp_dir / "rec" / "valid_meta.json");
    okf << R"({"ok":true})";
  }

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 320;
  cfg.height = 240;
  cfg.fps = 15.0;
  cfg.config_path = tmp_dir / "vision_config.json";
  cfg.record_dir = tmp_dir / "rec";
  cfg.models_dir = tmp_dir / "models";
  cfg.fields_dir = tmp_dir / "fields";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // 1. POST /api/layout rejects arbitrary filesystem paths (/dev/zero, /etc/passwd,
  //    external JSON paths) while permitting known presets.
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/layout", R"({"preset":"/dev/zero"})").status,
      400);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/layout", R"({"preset":"/etc/passwd"})").status,
      400);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/layout", R"({"preset":"demo-arena"})").status,
      200);

  // 2. GET /api/recordings/<fname> rejects directories, dotfiles, and
  //    non-allowlisted extensions while serving valid .json/.bmp recordings.
  EXPECT_EQ(DoHttp(port, "GET", "/api/recordings/matches").status, 404);
  EXPECT_EQ(DoHttp(port, "GET", "/api/recordings/.hidden.bmp").status, 404);
  EXPECT_EQ(DoHttp(port, "GET", "/api/recordings/secret.txt").status, 404);
  {
    const auto ok_rec = DoHttp(port, "GET", "/api/recordings/valid_meta.json");
    ASSERT_EQ(ok_rec.status, 200);
    EXPECT_EQ(ok_rec.body, R"({"ok":true})");
  }

  // 3. Duplicate Host / Origin headers fail closed with HTTP 400.
  EXPECT_EQ(
      DoHttp(port, "GET", "/api/state", "",
             "Host: 127.0.0.1:" + std::to_string(port) + "\r\n")
          .status,
      400);
  EXPECT_EQ(DoHttp(port, "GET", "/api/state", "",
                   "Origin: http://127.0.0.1\r\nOrigin: http://127.0.0.1\r\n")
                .status,
            400);

  // 4. WebSocket upgrade requires GET, Upgrade: websocket, and Version 13.
  EXPECT_EQ(DoHttp(port, "POST", "/ws", "",
                   "Upgrade: websocket\r\nConnection: Upgrade\r\n"
                   "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
                   "Sec-WebSocket-Version: 13\r\n")
                .status,
            400);
  EXPECT_EQ(DoHttp(port, "GET", "/ws", "",
                   "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n")
                .status,
            400);

  // 5. Invalid upload filename is rejected BEFORE reading a declared large body.
  {
    auto send_raw_headers_only = [&](const std::string& req_str) -> int {
      const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
      if (fd < 0) return -1;
      timeval tv{.tv_sec = 2, .tv_usec = 0};
      ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      sockaddr_in addr{};
      addr.sin_family = AF_INET;
      addr.sin_port = htons(port);
      addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
      if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        ::close(fd);
        return -1;
      }
      (void)::send(fd, req_str.data(), req_str.size(), 0);
      char rbuf[512]{};
      const ssize_t n = ::recv(fd, rbuf, sizeof(rbuf) - 1, 0);
      ::close(fd);
      if (n <= 0) return -1;
      int code = 0;
      std::sscanf(rbuf, "HTTP/1.1 %d", &code);
      return code;
    };
    const std::string bad_model_hdr =
        "POST /api/models/upload?filename=..%2Fevil.onnx HTTP/1.1\r\n"
        "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
        "Content-Length: 50000000\r\n\r\n";
    EXPECT_EQ(send_raw_headers_only(bad_model_hdr), 400);
    const std::string bad_mesh_hdr =
        "POST /api/field/mesh/upload?filename=evil.txt HTTP/1.1\r\n"
        "Host: 127.0.0.1:" + std::to_string(port) + "\r\n"
        "Content-Length: 50000000\r\n\r\n";
    EXPECT_EQ(send_raw_headers_only(bad_mesh_hdr), 400);
  }

  // 6. Chunked GET /api/field/mesh.glb serves multi-chunk (> 256 KiB) GLB
  //    byte-for-byte without full-file buffering.
  {
    std::vector<uint8_t> big_glb = BuildMinimalValidGlbBytes();
    // Pad the trailing BIN chunk to > 300 KiB while keeping a valid GLB header.
    const size_t pad_bytes = 300u * 1024u;
    const uint32_t pad_u32 = static_cast<uint32_t>(pad_bytes);
    big_glb.push_back(static_cast<uint8_t>(pad_u32 & 0xFFu));
    big_glb.push_back(static_cast<uint8_t>((pad_u32 >> 8) & 0xFFu));
    big_glb.push_back(static_cast<uint8_t>((pad_u32 >> 16) & 0xFFu));
    big_glb.push_back(static_cast<uint8_t>((pad_u32 >> 24) & 0xFFu));
    // BIN chunk type 0x004E4942 ("BIN\0")
    big_glb.push_back(0x42u);
    big_glb.push_back(0x49u);
    big_glb.push_back(0x4Eu);
    big_glb.push_back(0x00u);
    big_glb.resize(big_glb.size() + pad_bytes, 0x5Au);
    const uint32_t total_len = static_cast<uint32_t>(big_glb.size());
    big_glb[8] = static_cast<uint8_t>(total_len & 0xFFu);
    big_glb[9] = static_cast<uint8_t>((total_len >> 8) & 0xFFu);
    big_glb[10] = static_cast<uint8_t>((total_len >> 16) & 0xFFu);
    big_glb[11] = static_cast<uint8_t>((total_len >> 24) & 0xFFu);

    const auto up = DoBinaryPost(
        port, "/api/field/mesh/upload?filename=chunked_arena.glb&activate=1",
        big_glb);
    ASSERT_EQ(up.status, 200) << up.body;
    const auto dl = DoHttp(port, "GET", "/api/field/mesh.glb");
    ASSERT_EQ(dl.status, 200);
    ASSERT_EQ(dl.body.size(), big_glb.size());
    EXPECT_EQ(std::memcmp(dl.body.data(), big_glb.data(), big_glb.size()), 0);
  }

  srv.Stop();
  std::filesystem::remove_all(tmp_dir);
}

TEST(VisionServerTest,
     Wave6DisableUnpublishesNt4DuplicateStagesRejectedAndWedgedRecoveryReopens) {
  // 1. Minimal loopback NT4 WebSocket server recording publish/unpublish frames.
  const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(lfd, 0);
  int one = 1;
  ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen), 0);
  const uint16_t nt_port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(lfd, 4), 0);
  const int lflags = ::fcntl(lfd, F_GETFL, 0);
  if (lflags >= 0) ::fcntl(lfd, F_SETFL, lflags | O_NONBLOCK);

  std::atomic<bool> stop_nt{false};
  std::mutex nt_mu;
  std::unordered_map<int32_t, std::string> pub_uid_to_name;
  std::vector<std::string> unpublished_topics;
  std::thread nt_thread([&]() {
    while (!stop_nt.load(std::memory_order_acquire)) {
      int cfd = ::accept(lfd, nullptr, nullptr);
      if (cfd < 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }
      timeval tv{.tv_sec = 0, .tv_usec = 50000};
      ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      std::string req;
      char hbuf[1024];
      while (!stop_nt.load(std::memory_order_acquire) &&
             req.find("\r\n\r\n") == std::string::npos) {
        const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
        if (n <= 0) {
          if (n < 0 && (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK)) {
            continue;
          }
          break;
        }
        req.append(hbuf, static_cast<size_t>(n));
      }
      const auto kpos = req.find("Sec-WebSocket-Key: ");
      if (kpos == std::string::npos) {
        ::close(cfd);
        continue;
      }
      const auto kend = req.find("\r\n", kpos);
      const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
      const std::string resp =
          "HTTP/1.1 101 Switching Protocols\r\n"
          "Upgrade: websocket\r\n"
          "Connection: Upgrade\r\n"
          "Sec-WebSocket-Accept: " +
          vision::nt4::ComputeWebSocketAcceptKey(key) + "\r\n\r\n";
      (void)::send(cfd, resp.data(), resp.size(), 0);

      std::vector<uint8_t> rx;
      uint8_t buf[4096];
      while (!stop_nt.load(std::memory_order_acquire)) {
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0) {
          if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
            continue;
          }
          break;
        }
        rx.insert(rx.end(), buf, buf + n);
        vision::nt4::WsFrame wf;
        while (vision::nt4::TryDecodeWsFrame(rx, wf)) {
          if (wf.opcode == vision::nt4::WsOpcode::kText) {
            auto arr = nlohmann::json::parse(
                std::string(wf.payload.begin(), wf.payload.end()), nullptr,
                false);
            if (!arr.is_array()) continue;
            std::lock_guard lk(nt_mu);
            for (const auto& item : arr) {
              if (!item.is_object() || !item.contains("params") ||
                  !item["params"].is_object()) {
                continue;
              }
              const std::string m = item.value("method", "");
              const auto& p = item["params"];
              if (m == "publish") {
                pub_uid_to_name[p.value("pubuid", 0)] = p.value("name", "");
              } else if (m == "unpublish") {
                const int32_t uid = p.value("pubuid", 0);
                if (auto it = pub_uid_to_name.find(uid);
                    it != pub_uid_to_name.end()) {
                  unpublished_topics.push_back(it->second);
                }
              }
            }
          } else if (wf.opcode == vision::nt4::WsOpcode::kBinary) {
            std::vector<vision::nt4::Nt4BinaryFrame> dfs;
            if (!vision::nt4::DecodeNt4DataFrames(wf.payload.data(),
                                                  wf.payload.size(), dfs)) {
              continue;
            }
            for (const auto& df : dfs) {
              if (df.topic_id == vision::nt4::kNt4RttSyncTopicId &&
                  std::holds_alternative<int64_t>(df.value)) {
                const int64_t tx_us = std::get<int64_t>(df.value);
                vision::nt4::Nt4BinaryFrame pong{
                    vision::nt4::kNt4RttSyncTopicId, tx_us + 5'000LL,
                    static_cast<int32_t>(vision::nt4::Nt4TypeId::kInt), tx_us};
                const auto mp = vision::nt4::EncodeNt4DataFrame(pong);
                const auto ws = vision::nt4::EncodeWsFrame(
                    vision::nt4::WsOpcode::kBinary, mp.data(), mp.size(),
                    false);
                (void)::send(cfd, ws.data(), ws.size(), 0);
              }
            }
          }
        }
      }
      ::close(cfd);
    }
  });

  // 2. Live server with custom wedged-recovering source to test Findings #1, #2, #5.
  class RecoveringStuckSource final : public CameraSource {
   public:
    RecoveringStuckSource(const CameraSourceConfig& cfg,
                          std::atomic<int>* open_count,
                          std::atomic<bool>* recover_forever)
        : cfg_(cfg),
          open_count_(open_count),
          recover_forever_(recover_forever) {
      open_count_->fetch_add(1, std::memory_order_acq_rel);
    }
    uint32_t camera_id() const override { return cfg_.camera_id; }
    std::string device_id() const override { return cfg_.device_path; }
    std::string name() const override { return cfg_.name; }
    std::string stable_key() const override { return cfg_.stable_key; }
    std::string usb_port() const override { return cfg_.usb_port; }
    std::vector<CameraMode> SupportedModes() const override {
      return {CurrentMode()};
    }
    CameraMode CurrentMode() const override {
      return {cfg_.width, cfg_.height, cfg_.fps, PixelFormat::kGray8};
    }
    bool SetMode(const CameraMode&) override { return true; }
    CameraControls GetControls() const override { return cfg_.controls; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback cb) override {
      std::lock_guard lk(mu_);
      cb_ = std::move(cb);
    }
    void SetConnectionCallback(ConnectionCallback cb) override {
      std::lock_guard lk(mu_);
      ccb_ = std::move(cb);
    }
    bool Start() override {
      running_.store(true, std::memory_order_release);
      if (!recover_forever_->load(std::memory_order_acquire)) {
        connected_.store(true, std::memory_order_release);
        // Push one valid frame so NT4 publishes topics for this camera.
        FrameMetadata meta;
        meta.camera_id = cfg_.camera_id;
        meta.width = 64;
        meta.height = 64;
        meta.stride = 64;
        meta.format = PixelFormat::kGray8;
        meta.capture_time_ns = vision::steady_now_ns();
        meta.sequence_number = 1;
        std::vector<uint8_t> px(64u * 64u, 128u);
        FrameCallback cb;
        {
          std::lock_guard lk(mu_);
          cb = cb_;
        }
        if (cb) cb(Frame::Borrowed(meta, px.data(), px.size()));
      }
      return true;
    }
    void Stop() override {
      running_.store(false, std::memory_order_release);
      connected_.store(false, std::memory_order_release);
    }
    bool IsRunning() const override {
      return running_.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return connected_.load(std::memory_order_acquire);
    }
    bool IsRecovering() const override {
      return running_.load(std::memory_order_acquire) &&
             recover_forever_->load(std::memory_order_acquire);
    }

   private:
    CameraSourceConfig cfg_;
    std::atomic<int>* open_count_;
    std::atomic<bool>* recover_forever_;
    std::atomic<bool> running_{false};
    std::atomic<bool> connected_{false};
    mutable std::mutex mu_;
    FrameCallback cb_;
    ConnectionCallback ccb_;
  };

  const auto tmp_dir = MakeUniqueHardeningTempDir("wave6_server_audit");
  std::atomic<int> open_count{0};
  std::atomic<bool> recover_forever{false};
  std::atomic<int64_t> fake_now_ns{10'000'000'000LL};

  ServerConfig scfg;
  scfg.port = 0;
  scfg.demo_mode = false;
  scfg.config_path = tmp_dir / "vision_config.json";
  scfg.record_dir = tmp_dir / "recordings";
  scfg.load_persisted_config = false;
  scfg.nt4_config.enabled = true;
  scfg.nt4_config.server_host = "127.0.0.1";
  scfg.nt4_config.server_port = nt_port;
  scfg.nt4_config.reconnect_interval_ms = 50;
  scfg.clock_fn = [&]() { return fake_now_ns.load(std::memory_order_acquire); };
  scfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    CaptureDevice d;
    d.id = "cam-wave6-dev";
    d.name = "FrontCam";
    d.stable_key = "cam-wave6-key";
    d.usb_port = "usb-wave6-port";
    return {d};
  };
  scfg.camera_source_factory = [&](const CameraSourceConfig& c) {
    return std::make_unique<RecoveringStuckSource>(c, &open_count,
                                                   &recover_forever);
  };

  VisionServer srv(std::move(scfg));
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Wait for NT4 to connect, RTT-sync, and publish at least one FrontCam topic.
  bool saw_cam_pub = false;
  for (int i = 0; i < 120; ++i) {
    fake_now_ns.fetch_add(25'000'000LL, std::memory_order_acq_rel);
    {
      std::lock_guard lk(nt_mu);
      for (const auto& [uid, name] : pub_uid_to_name) {
        if (name.rfind("/vision/FrontCam/", 0) == 0) {
          saw_cam_pub = true;
          break;
        }
      }
    }
    if (saw_cam_pub) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(saw_cam_pub);

  // Finding #5: POST /api/cameras/<key>/config rejects duplicate pipeline_stages[].id.
  const std::string dup_stages_body = nlohmann::json({
      {"pipeline_stages",
       nlohmann::json::array({
           {{"id", "dup_stage"}, {"kind", "apriltag"}, {"enabled", true}, {"config", nlohmann::json::object()}},
           {{"id", "dup_stage"}, {"kind", "color"}, {"enabled", true}, {"config", nlohmann::json::object()}},
       })},
  }).dump();
  const auto dup_resp = DoHttp(port, "POST", "/api/cameras/cam-wave6-key/config",
                               dup_stages_body);
  EXPECT_EQ(dup_resp.status, 400) << dup_resp.body;
  EXPECT_NE(dup_resp.body.find("duplicate pipeline stage id"), std::string::npos);

  // Finding #1: Disabling the camera MUST emit NT4 "unpublish" for /vision/FrontCam/*.
  const auto dis_resp = DoHttp(port, "POST", "/api/cameras/cam-wave6-key/config",
                               R"({"enabled":false})");
  ASSERT_EQ(dis_resp.status, 200) << dis_resp.body;
  bool saw_cam_unpub = false;
  for (int i = 0; i < 80; ++i) {
    {
      std::lock_guard lk(nt_mu);
      for (const auto& name : unpublished_topics) {
        if (name.rfind("/vision/FrontCam/", 0) == 0) {
          saw_cam_unpub = true;
          break;
        }
      }
    }
    if (saw_cam_unpub) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_TRUE(saw_cam_unpub);

  // Finding #2: Re-enable camera in wedged IsRecovering() state; once fake_now_ns
  // advances past kDefaultMaxRecoveryGraceNs (15 s), RescanLiveCameras() must
  // break through backend_busy_recovering and recreate the source.
  recover_forever.store(true, std::memory_order_release);
  const auto en_resp = DoHttp(port, "POST", "/api/cameras/cam-wave6-key/config",
                              R"({"enabled":true})");
  ASSERT_EQ(en_resp.status, 200) << en_resp.body;
  // Trigger a rescan to attach a fresh RecoveringStuckSource that stays wedged.
  ASSERT_EQ(DoHttp(port, "POST", "/api/cameras/rescan", "{}").status, 200);
  const int opens_before_grace = open_count.load(std::memory_order_acquire);
  // Advance clock by 20 s (> kDefaultMaxRecoveryGraceNs = 15 s) and wait for
  // background HotplugLoop (which calls RescanLiveCameras(force_reopen=false)).
  fake_now_ns.fetch_add(20LL * vision::kNsPerS, std::memory_order_acq_rel);
  for (int i = 0; i < 120 &&
                  open_count.load(std::memory_order_acquire) == opens_before_grace;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  EXPECT_GT(open_count.load(std::memory_order_acquire), opens_before_grace);

  srv.Stop();
  stop_nt.store(true, std::memory_order_release);
  if (nt_thread.joinable()) nt_thread.join();
  ::close(lfd);
  std::filesystem::remove_all(tmp_dir);
}

}  // namespace
}  // namespace vision::server
