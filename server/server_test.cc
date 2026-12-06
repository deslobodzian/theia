#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "adapters/networktables/nt4_wire.hpp"
#include "server/fusion_engine.hpp"
#include "server/jpeg_encoder.hpp"
#include "server/stream_utils.hpp"
#include "server/vision_server.hpp"

namespace vision::server {
namespace {

struct HttpResponse {
  int status{0};
  std::string headers;
  std::string body;
};

HttpResponse DoHttp(uint16_t port, const std::string& method,
                    const std::string& path, const std::string& body = "") {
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
      std::filesystem::temp_directory_path() / "vision_path_resolve_test";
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

  auto make_cam = [](const std::string& key, const std::string& name, double x,
                     double y, double yaw, bool cal = true, double age = 10.0) {
    PerCameraFusionInput in;
    in.stable_key = key;
    in.name = name;
    in.enabled = true;
    in.calibrated_for_resolution = cal;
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
  ASSERT_TRUE(f_bad.valid);
  EXPECT_TRUE(f_bad.disagreement_alert);
  EXPECT_GT(f_bad.max_disagreement_m, 0.5);
  EXPECT_GT(f_bad.max_disagreement_deg, 15.0);

  disagree[0].capture_time_ns = 1'000'000'000LL;
  disagree[1].capture_time_ns = 1'003'500'000LL;
  auto cs = ComputeClockSync(disagree, true, "host_monotonic");
  EXPECT_TRUE(cs.shared_clock);
  EXPECT_NEAR(cs.spread_ms, 3.5, 0.05);
  EXPECT_TRUE(cs.warning.empty());
}

TEST(VisionServerTest, MultiCamJpegVis2PersistenceHotplugAndFaults) {
  const auto tmp_root =
      std::filesystem::temp_directory_path() / "vision_server_prod_test";
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;  // ephemeral
  cfg.demo_mode = true;
  cfg.demo_camera_count = 3;
  cfg.fps = 30.0;
  cfg.record_dir = tmp_root / "recordings";
  cfg.config_path = tmp_root / "vision_config.json";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  ASSERT_GT(port, 0u);

  nlohmann::json state;
  for (int i = 0; i < 40; ++i) {
    auto r = DoHttp(port, "GET", "/api/state");
    ASSERT_EQ(r.status, 200);
    state = nlohmann::json::parse(r.body);
    if (state["fusion"]["valid"].get<bool>() &&
        state["fusion"]["contributing_cameras"].size() >= 2u &&
        !state["cameras"].empty() &&
        state["cameras"][0]["frames_processed"].get<uint64_t>() >= 1u) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
  }

  ASSERT_EQ(state["cameras"].size(), 3u);
  EXPECT_TRUE(state["demo_mode"].get<bool>());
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

  // 7. Match Lock returns HTTP 423 Locked on ALL mutating endpoints (including sim/fault & DELETE recording!)
  ASSERT_EQ(
      DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
          .status,
      200);
  EXPECT_EQ(
      DoHttp(port, "POST", "/api/cameras/" + key0 + "/config", R"({"name":"x"})")
          .status,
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
      for (int tries = 0; tries < 40; ++tries) {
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
        ssize_t n = ::recv(ws_fd, tmp, sizeof(tmp), 0);
        if (n <= 0) return false;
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
    for (int k = 0; k < 25 && !(saw_primary_jpeg && saw_thumb_other); ++k) {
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

}  // namespace
}  // namespace vision::server
