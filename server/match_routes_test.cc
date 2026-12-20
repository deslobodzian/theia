#include "server/match_routes.hpp"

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
#include <csignal>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "adapters/networktables/nt4_wire.hpp"
#include "core/fms_state.hpp"
#include "core/match_recorder.hpp"
#include "core/persistence.hpp"
#include "core/time.hpp"
#include "server/vision_server.hpp"

namespace vision::server {
namespace {

const bool kIgnoreSigpipe = []() {
#ifdef SIGPIPE
  std::signal(SIGPIPE, SIG_IGN);
#endif
  return true;
}();

constexpr int kHttpTestTimeoutMs = 5000;
constexpr size_t kHttpTestRecvChunkBytes = 4096u;

struct HttpResp {
  int status{0};
  std::string headers;
  std::string body;
};

HttpResp DoHttp(uint16_t port,
                std::string_view method,
                std::string_view path,
                std::string_view body = "",
                std::string_view extra_headers = "") {
  HttpResp resp;
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return resp;
  timeval tv{.tv_sec = kHttpTestTimeoutMs / 1000, .tv_usec = 0};
  ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return resp;
  }

  std::ostringstream req;
  req << method << " " << path << " HTTP/1.1\r\n"
      << "Host: 127.0.0.1:" << port << "\r\n";
  if (!extra_headers.empty()) {
    req << extra_headers;
  }
  if (!body.empty() || method == "POST" || method == "PUT") {
    req << "Content-Type: application/json\r\n"
        << "Content-Length: " << body.size() << "\r\n";
  }
  req << "Connection: close\r\n\r\n";
  std::string raw_req = req.str();
  raw_req.append(body.data(), body.size());

  size_t off = 0;
  while (off < raw_req.size()) {
    const ssize_t n = ::send(fd, raw_req.data() + off, raw_req.size() - off, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) {
      ::close(fd);
      return resp;
    }
    off += static_cast<size_t>(n);
  }

  std::string raw_resp;
  char buf[kHttpTestRecvChunkBytes];
  for (;;) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    raw_resp.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);

  const size_t sep = raw_resp.find("\r\n\r\n");
  if (sep == std::string::npos) return resp;
  resp.headers = raw_resp.substr(0, sep);
  resp.body = raw_resp.substr(sep + 4u);
  const size_t sp1 = resp.headers.find(' ');
  if (sp1 != std::string::npos) {
    resp.status = std::atoi(resp.headers.c_str() + sp1 + 1u);
  }
  return resp;
}

bool CreateLoopbackListener(int& listen_fd_out, uint16_t& port_out) {
  listen_fd_out = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_out < 0) return false;
  int one = 1;
  ::setsockopt(listen_fd_out, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(listen_fd_out, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) !=
          0 ||
      ::listen(listen_fd_out, 8) != 0) {
    ::close(listen_fd_out);
    listen_fd_out = -1;
    return false;
  }
  socklen_t len = sizeof(addr);
  if (::getsockname(listen_fd_out, reinterpret_cast<sockaddr*>(&addr), &len) !=
      0) {
    ::close(listen_fd_out);
    listen_fd_out = -1;
    return false;
  }
  port_out = ntohs(addr.sin_port);
  return true;
}

bool SendAllFd(int fd, const uint8_t* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::send(fd, data + off, len - off, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

int AcceptAndUpgradeNt4Ws(int listen_fd, const std::atomic<bool>& stop) {
  while (!stop.load(std::memory_order_acquire)) {
    pollfd pfd{.fd = listen_fd, .events = POLLIN, .revents = 0};
    const int pr = ::poll(&pfd, 1, 20);
    if (pr <= 0) continue;
    const int cfd = ::accept(listen_fd, nullptr, nullptr);
    if (cfd < 0) continue;
    timeval tv{.tv_sec = 0, .tv_usec = 30000};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string req;
    char buf[2048];
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(3);
    while (req.find("\r\n\r\n") == std::string::npos &&
           std::chrono::steady_clock::now() < deadline &&
           !stop.load(std::memory_order_acquire)) {
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n > 0) req.append(buf, static_cast<size_t>(n));
    }
    std::string key;
    std::istringstream iss(req);
    std::string line;
    while (std::getline(iss, line)) {
      if (!line.empty() && line.back() == '\r') line.pop_back();
      constexpr std::string_view kPrefix = "Sec-WebSocket-Key:";
      if (line.size() >= kPrefix.size() &&
          strncasecmp(line.c_str(), kPrefix.data(), kPrefix.size()) == 0) {
        key = line.substr(kPrefix.size());
        while (!key.empty() && key.front() == ' ') key.erase(key.begin());
      }
    }
    if (key.empty()) {
      ::close(cfd);
      continue;
    }
    const std::string accept_key = nt4::ComputeWebSocketAcceptKey(key);
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " +
        accept_key +
        "\r\n"
        "Sec-WebSocket-Protocol: networktables.first.wpi.edu\r\n\r\n";
    if (!SendAllFd(cfd, reinterpret_cast<const uint8_t*>(resp.data()),
                   resp.size())) {
      ::close(cfd);
      continue;
    }
    return cfd;
  }
  return -1;
}

TEST(MatchRoutesUnitTest, ParseHttpByteRangeHandlesValidAndUnsatisfiableSpecs) {
  constexpr uint64_t kTotal = 1000u;

  EXPECT_EQ(ParseHttpByteRange("", kTotal).status,
            HttpRangeParseStatus::kNoRange);
  EXPECT_EQ(ParseHttpByteRange("   ", kTotal).status,
            HttpRangeParseStatus::kNoRange);

  {
    const auto r = ParseHttpByteRange("bytes=0-99", kTotal);
    EXPECT_EQ(r.status, HttpRangeParseStatus::kSatisfiable);
    EXPECT_EQ(r.start, 0u);
    EXPECT_EQ(r.end, 99u);
  }
  {
    const auto r = ParseHttpByteRange("BYTES=250-", kTotal);
    EXPECT_EQ(r.status, HttpRangeParseStatus::kSatisfiable);
    EXPECT_EQ(r.start, 250u);
    EXPECT_EQ(r.end, 999u);
  }
  {
    // End beyond total clamps to total - 1 per RFC 9110.
    const auto r = ParseHttpByteRange("bytes=900-5000", kTotal);
    EXPECT_EQ(r.status, HttpRangeParseStatus::kSatisfiable);
    EXPECT_EQ(r.start, 900u);
    EXPECT_EQ(r.end, 999u);
  }
  {
    const auto r = ParseHttpByteRange("bytes=-128", kTotal);
    EXPECT_EQ(r.status, HttpRangeParseStatus::kSatisfiable);
    EXPECT_EQ(r.start, 872u);
    EXPECT_EQ(r.end, 999u);
  }
  {
    // Suffix larger than file clamps to [0, total - 1].
    const auto r = ParseHttpByteRange("bytes=-5000", kTotal);
    EXPECT_EQ(r.status, HttpRangeParseStatus::kSatisfiable);
    EXPECT_EQ(r.start, 0u);
    EXPECT_EQ(r.end, 999u);
  }

  for (std::string_view bad : {
           std::string_view("bytes=1000-"),
           std::string_view("bytes=1500-2000"),
           std::string_view("bytes=500-200"),
           std::string_view("bytes=-0"),
           std::string_view("bytes=-"),
           std::string_view("bytes=0-10,20-30"),
           std::string_view("items=0-10"),
           std::string_view("bytes=abc-def"),
       }) {
    EXPECT_EQ(ParseHttpByteRange(bad, kTotal).status,
              HttpRangeParseStatus::kUnsatisfiable)
        << "Expected unsatisfiable for: " << bad;
  }
  EXPECT_EQ(ParseHttpByteRange("bytes=0-0", 0u).status,
            HttpRangeParseStatus::kUnsatisfiable);
}

TEST(MatchRoutesIntegrationTest,
     ConfigValidationPersistenceManualLifecycleRangeStreamingAndSecurity) {
  std::filesystem::path base = std::filesystem::temp_directory_path();
  if (const char* test_tmpdir = std::getenv("TEST_TMPDIR");
      test_tmpdir && *test_tmpdir) {
    base = std::filesystem::path(test_tmpdir);
  }
  const auto tmp_dir =
      base / ("theia_match_routes_integration_test_" +
              std::to_string(::getpid()) + "_" +
              std::to_string(vision::steady_now_ns()));
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto cfg_path = tmp_dir / "vision_config.json";
  const auto rec_dir = tmp_dir / "rec";

  auto make_cfg = [&](bool load_persisted) {
    ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = true;
    cfg.demo_camera_count = 1;
    cfg.width = 640;
    cfg.height = 360;
    cfg.fps = 20.0;
    cfg.config_path = cfg_path;
    cfg.record_dir = rec_dir;
    cfg.models_dir = tmp_dir / "models";
    cfg.fields_dir = tmp_dir / "fields";
    cfg.load_persisted_config = load_persisted;
    cfg.nt4_config.enabled = false;
    return cfg;
  };

  std::string recorded_match_id;
  std::string recorded_filename;
  std::filesystem::path recorded_video_path;

  {
    VisionServer srv(make_cfg(/*load_persisted=*/false));
    ASSERT_TRUE(srv.Start());
    const uint16_t port = srv.bound_port();

    // 1. /api/state exposes `fms` and `match_recording` cleanly.
    const auto st0 =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    ASSERT_TRUE(st0.contains("fms"));
    ASSERT_TRUE(st0.contains("match_recording"));
    EXPECT_EQ(st0["fms"]["connected"], false);
    EXPECT_EQ(st0["match_recording"]["active"], false);
    EXPECT_EQ(st0["match_recording"]["config"]["trigger_mode"], "fms_match");

    // 2. /api/matches/config rejects invalid payloads fail-closed (HTTP 400).
    for (const char* bad_cfg : {
             "not-json",
             "[]",
             R"({"trigger_mode":"invalid_mode"})",
             R"({"target_fps":1.0})",
             R"({"target_fps":120.0})",
             R"({"bitrate_kbps":100})",
             R"({"max_dimension_px":100})",
             R"({"stop_grace_s":-1.0})",
             R"({"max_duration_s":10.0})",
             R"({"fragment_interval_s":10.0})",
             R"({"max_disk_bytes":1024})",
             R"({"record_telemetry":"yes"})",
         }) {
      EXPECT_EQ(DoHttp(port, "POST", "/api/matches/config", bad_cfg).status,
                400)
          << "Expected 400 for: " << bad_cfg;
    }

    // Valid config update returns updated AppSnapshot and persists on Save.
    const auto cfg_ok = DoHttp(
        port, "POST", "/api/matches/config",
        R"({"trigger_mode":"any_enabled","target_fps":25.0,"bitrate_kbps":3200,"stop_grace_s":8.0,"fragment_interval_s":1.0})");
    ASSERT_EQ(cfg_ok.status, 200) << cfg_ok.body;
    const auto cfg_snap = nlohmann::json::parse(cfg_ok.body);
    EXPECT_EQ(cfg_snap["match_recording"]["config"]["trigger_mode"],
              "any_enabled");
    EXPECT_DOUBLE_EQ(
        cfg_snap["match_recording"]["config"]["target_fps"].get<double>(),
        25.0);
    EXPECT_EQ(cfg_snap["match_recording"]["config"]["bitrate_kbps"].get<int>(),
              3200);
    EXPECT_DOUBLE_EQ(
        cfg_snap["match_recording"]["config"]["stop_grace_s"].get<double>(),
        8.0);
    ASSERT_EQ(DoHttp(port, "POST", "/api/config/save", "{}").status, 200);

    // 3. Stopping when idle returns 409 Conflict.
    EXPECT_EQ(DoHttp(port, "POST", "/api/matches/stop", "{}").status, 409);

    // 4. Manual Start -> live frames recorded -> duplicate Start 409 ->
    //    DELETE active 409 -> Stop -> duplicate Stop 409.
    const auto start_resp = DoHttp(port, "POST", "/api/matches/start",
                                   R"({"label":"Practice Test 1"})");
    ASSERT_EQ(start_resp.status, 200) << start_resp.body;
    const auto start_json = nlohmann::json::parse(start_resp.body);
    EXPECT_EQ(start_json["ok"], true);
    recorded_match_id = start_json["match"]["match_id"].get<std::string>();
    ASSERT_FALSE(recorded_match_id.empty());
    EXPECT_EQ(start_json["match_recording"]["active"], true);

    EXPECT_EQ(DoHttp(port, "POST", "/api/matches/start", "{}").status, 409);
    EXPECT_EQ(
        DoHttp(port, "DELETE", "/api/matches/" + recorded_match_id).status,
        409);

    // Wait for live demo frames and telemetry to be written.
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(8);
    while (std::chrono::steady_clock::now() < deadline) {
      const auto st =
          nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
      if (st["match_recording"].value("frames_written", uint64_t{0}) >= 6u) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }

    const auto stop_resp = DoHttp(port, "POST", "/api/matches/stop", "{}");
    ASSERT_EQ(stop_resp.status, 200) << stop_resp.body;
    const auto stop_json = nlohmann::json::parse(stop_resp.body);
    EXPECT_EQ(stop_json["ok"], true);
    EXPECT_EQ(stop_json["match"]["status"], "complete");
    EXPECT_EQ(stop_json["match_recording"]["active"], false);
    ASSERT_FALSE(stop_json["match"]["tracks"].empty());
    recorded_filename =
        stop_json["match"]["tracks"][0]["filename"].get<std::string>();
    EXPECT_EQ(stop_json["match"]["tracks"][0]["video_url"].get<std::string>(),
              "/api/matches/" + recorded_match_id + "/video/" +
                  recorded_filename);
    EXPECT_GT(
        stop_json["match"]["tracks"][0]["frames_written"].get<uint64_t>(), 0u);
    EXPECT_GT(
        stop_json["match"]["tracks"][0]["bytes_written"].get<uint64_t>(), 0u);
    EXPECT_EQ(DoHttp(port, "POST", "/api/matches/stop", "{}").status, 409);

    // 5. GET /api/matches, GET /api/matches/<id>, GET /api/matches/<id>/telemetry
    const auto list_resp = DoHttp(port, "GET", "/api/matches");
    ASSERT_EQ(list_resp.status, 200) << list_resp.body;
    const auto list_json = nlohmann::json::parse(list_resp.body);
    ASSERT_EQ(list_json["matches"].size(), 1u);
    EXPECT_EQ(list_json["matches"][0]["match_id"], recorded_match_id);
    EXPECT_GT(list_json["disk_used_bytes"].get<uint64_t>(), 0u);
    EXPECT_EQ(list_json["active_match_id"], "");

    const auto one_resp =
        DoHttp(port, "GET", "/api/matches/" + recorded_match_id);
    ASSERT_EQ(one_resp.status, 200);
    EXPECT_EQ(nlohmann::json::parse(one_resp.body)["match_id"],
              recorded_match_id);
    EXPECT_EQ(DoHttp(port, "GET", "/api/matches/nonexistent_match").status,
              404);

    const auto tel_resp =
        DoHttp(port, "GET", "/api/matches/" + recorded_match_id + "/telemetry");
    ASSERT_EQ(tel_resp.status, 200) << tel_resp.body;
    const auto tel_json = nlohmann::json::parse(tel_resp.body);
    EXPECT_EQ(tel_json["match_id"], recorded_match_id);
    ASSERT_TRUE(tel_json["samples"].is_array());
    ASSERT_FALSE(tel_json["samples"].empty());
    ASSERT_TRUE(tel_json["samples"][0].contains("fusion"));
    EXPECT_TRUE(
        tel_json["samples"][0]["fusion"]["contributing_cameras"].is_array());

    // 5b. GET /api/matches/<id>/overlays returns frame-synced AprilTag quads
    //     aligned to [0, duration_s], plus 404/400/legacy empty-cameras checks.
    EXPECT_EQ(stop_json["match"].value("has_overlays", false), true);
    EXPECT_GT(stop_json["match"].value("overlay_frames", uint64_t{0}), 0u);
    const double recorded_duration_s =
        stop_json["match"].value("duration_s", 0.0);

    const auto ov_resp =
        DoHttp(port, "GET", "/api/matches/" + recorded_match_id + "/overlays");
    ASSERT_EQ(ov_resp.status, 200) << ov_resp.body;
    const auto ov_json = nlohmann::json::parse(ov_resp.body);
    EXPECT_EQ(ov_json["match_id"], recorded_match_id);
    ASSERT_TRUE(ov_json.contains("cameras"));
    ASSERT_TRUE(ov_json["cameras"].is_object());
    ASSERT_FALSE(ov_json["cameras"].empty());

    bool saw_real_tag = false;
    for (const auto& [cam_key, frames] : ov_json["cameras"].items()) {
      (void)cam_key;
      ASSERT_TRUE(frames.is_array());
      ASSERT_FALSE(frames.empty());
      double prev_t = -1.0;
      for (const auto& f : frames) {
        const double t_s = f.at("t_s").get<double>();
        EXPECT_GE(t_s, 0.0);
        EXPECT_LE(t_s, recorded_duration_s + 0.5);
        EXPECT_GE(t_s, prev_t);
        prev_t = t_s;
        EXPECT_GT(f.at("width").get<uint32_t>(), 0u);
        EXPECT_GT(f.at("height").get<uint32_t>(), 0u);
        ASSERT_TRUE(f.at("tags").is_array());
        ASSERT_TRUE(f.at("objects").is_array());
        for (const auto& tag : f["tags"]) {
          EXPECT_GE(tag.at("id").get<int32_t>(), 0);
          ASSERT_TRUE(tag.at("corners").is_array());
          ASSERT_EQ(tag["corners"].size(), 4u);
          for (const auto& c : tag["corners"]) {
            ASSERT_TRUE(c.is_array());
            ASSERT_EQ(c.size(), 2u);
            EXPECT_TRUE(std::isfinite(c[0].get<double>()));
            EXPECT_TRUE(std::isfinite(c[1].get<double>()));
          }
          saw_real_tag = true;
        }
      }
    }
    EXPECT_TRUE(saw_real_tag)
        << "Expected at least one AprilTag quad in live demo overlays";

    EXPECT_EQ(
        DoHttp(port, "GET", "/api/matches/nonexistent_match/overlays").status,
        404);
    EXPECT_EQ(
        DoHttp(port, "GET", "/api/matches/..%2Fsecret/overlays").status, 400);

    // Legacy match directory without overlays.jsonl returns 200 with cameras={}.
    {
      const auto legacy_dir = rec_dir / "matches" / "legacy_no_overlays";
      std::filesystem::create_directories(legacy_dir);
      std::ofstream mf(legacy_dir / "manifest.json", std::ios::trunc);
      mf << R"({"match_id":"legacy_no_overlays","label":"Legacy","status":"complete","tracks":[]})";
      mf.close();
      const auto legacy_ov =
          DoHttp(port, "GET", "/api/matches/legacy_no_overlays/overlays");
      ASSERT_EQ(legacy_ov.status, 200) << legacy_ov.body;
      const auto legacy_json = nlohmann::json::parse(legacy_ov.body);
      EXPECT_EQ(legacy_json["match_id"], "legacy_no_overlays");
      ASSERT_TRUE(legacy_json["cameras"].is_object());
      EXPECT_TRUE(legacy_json["cameras"].empty());
      std::filesystem::remove_all(legacy_dir);
    }

    // 6. Chunked HTTP 200, HEAD, 206 (start-end, open-ended, suffix), and 416.
    recorded_video_path = rec_dir / "matches" / recorded_match_id /
                          recorded_filename;
    ASSERT_TRUE(std::filesystem::is_regular_file(recorded_video_path));
    std::ifstream vf(recorded_video_path, std::ios::binary);
    const std::string disk_bytes((std::istreambuf_iterator<char>(vf)),
                                 std::istreambuf_iterator<char>());
    ASSERT_GT(disk_bytes.size(), 64u);

    const std::string video_url =
        "/api/matches/" + recorded_match_id + "/video/" + recorded_filename;

    const auto full_resp = DoHttp(port, "GET", video_url);
    ASSERT_EQ(full_resp.status, 200);
    EXPECT_NE(full_resp.headers.find("Accept-Ranges: bytes"),
              std::string::npos);
    EXPECT_NE(full_resp.headers.find("Cache-Control: no-store"),
              std::string::npos);
    if (recorded_filename.ends_with(".mp4")) {
      EXPECT_NE(full_resp.headers.find("Content-Type: video/mp4"),
                std::string::npos);
      EXPECT_NE(full_resp.body.find("ftyp"), std::string::npos);
    }
    EXPECT_EQ(full_resp.body, disk_bytes);

    const auto head_resp = DoHttp(port, "HEAD", video_url);
    ASSERT_EQ(head_resp.status, 200);
    EXPECT_NE(head_resp.headers.find("Accept-Ranges: bytes"),
              std::string::npos);
    EXPECT_NE(head_resp.headers.find("Content-Length: " +
                                     std::to_string(disk_bytes.size())),
              std::string::npos);
    EXPECT_TRUE(head_resp.body.empty());

    const auto r_mid =
        DoHttp(port, "GET", video_url, "", "Range: bytes=0-63\r\n");
    ASSERT_EQ(r_mid.status, 206);
    EXPECT_NE(r_mid.headers.find("Content-Range: bytes 0-63/" +
                                 std::to_string(disk_bytes.size())),
              std::string::npos);
    EXPECT_EQ(r_mid.body, disk_bytes.substr(0u, 64u));

    const auto r_open =
        DoHttp(port, "GET", video_url, "", "Range: bytes=16-\r\n");
    ASSERT_EQ(r_open.status, 206);
    EXPECT_NE(r_open.headers.find(
                  "Content-Range: bytes 16-" +
                  std::to_string(disk_bytes.size() - 1u) + "/" +
                  std::to_string(disk_bytes.size())),
              std::string::npos);
    EXPECT_EQ(r_open.body, disk_bytes.substr(16u));

    const auto r_suffix =
        DoHttp(port, "GET", video_url, "", "Range: bytes=-32\r\n");
    ASSERT_EQ(r_suffix.status, 206);
    EXPECT_NE(r_suffix.headers.find(
                  "Content-Range: bytes " +
                  std::to_string(disk_bytes.size() - 32u) + "-" +
                  std::to_string(disk_bytes.size() - 1u) + "/" +
                  std::to_string(disk_bytes.size())),
              std::string::npos);
    EXPECT_EQ(r_suffix.body, disk_bytes.substr(disk_bytes.size() - 32u));

    const auto r_oob =
        DoHttp(port, "GET", video_url, "", "Range: bytes=999999999-\r\n");
    ASSERT_EQ(r_oob.status, 416);
    EXPECT_NE(r_oob.headers.find("Content-Range: bytes */" +
                                 std::to_string(disk_bytes.size())),
              std::string::npos);

    const auto r_multi =
        DoHttp(port, "GET", video_url, "", "Range: bytes=0-10,20-30\r\n");
    ASSERT_EQ(r_multi.status, 416);

    // 7. Path traversal attempts fail closed with HTTP 400.
    EXPECT_EQ(DoHttp(port, "GET", "/api/matches/..%2Fsecret").status, 400);
    EXPECT_EQ(
        DoHttp(port, "GET",
               "/api/matches/" + recorded_match_id + "/video/..%2Fmanifest.json")
            .status,
        400);
    EXPECT_EQ(
        DoHttp(port, "GET",
               "/api/matches/" + recorded_match_id + "/video/../manifest.json")
            .status,
        400);
    EXPECT_EQ(DoHttp(port, "DELETE", "/api/matches/..%2Fsecret").status, 400);

    // 8. Match Lock blocks POST /api/matches/{config,start,stop} and
    //    DELETE /api/matches/<id>.
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":true})")
            .status,
        200);
    EXPECT_EQ(DoHttp(port, "POST", "/api/matches/config",
                     R"({"trigger_mode":"off"})")
                  .status,
              423);
    EXPECT_EQ(DoHttp(port, "POST", "/api/matches/start", "{}").status, 423);
    EXPECT_EQ(DoHttp(port, "POST", "/api/matches/stop", "{}").status, 423);
    EXPECT_EQ(
        DoHttp(port, "DELETE", "/api/matches/" + recorded_match_id).status,
        423);
    ASSERT_EQ(
        DoHttp(port, "POST", "/api/config/match-lock", R"({"locked":false})")
            .status,
        200);

    // 8b. Symlinked video file inside a match directory fails closed (O_NOFOLLOW).
    {
      const auto secret_file = tmp_dir / "outside_secret.mp4";
      {
        std::ofstream sf(secret_file, std::ios::binary);
        sf << "TOP_SECRET_DATA";
      }
      const auto symlink_mp4 =
          rec_dir / "matches" / recorded_match_id / "evil_link.mp4";
      std::error_code sym_ec;
      std::filesystem::create_symlink(secret_file, symlink_mp4, sym_ec);
      if (!sym_ec) {
        const auto sym_resp =
            DoHttp(port, "GET",
                   "/api/matches/" + recorded_match_id + "/video/evil_link.mp4");
        EXPECT_EQ(sym_resp.status, 404) << sym_resp.body;
        std::filesystem::remove(symlink_mp4, sym_ec);
      }
      std::filesystem::remove(secret_file, sym_ec);
    }

    // 9. DELETE succeeds once unlocked; subsequent GET returns 404.
    const auto del_resp =
        DoHttp(port, "DELETE", "/api/matches/" + recorded_match_id);
    ASSERT_EQ(del_resp.status, 200) << del_resp.body;
    const auto del_json = nlohmann::json::parse(del_resp.body);
    EXPECT_EQ(del_json["ok"], true);
    EXPECT_EQ(del_json["deleted"], recorded_match_id);
    EXPECT_EQ(
        DoHttp(port, "GET", "/api/matches/" + recorded_match_id).status, 404);

    srv.Stop();
  }

  // 10. Restart with persisted config and verify match_recording settings loaded.
  {
    VisionServer srv_reloaded(make_cfg(/*load_persisted=*/true));
    ASSERT_TRUE(srv_reloaded.Start());
    const auto st = nlohmann::json::parse(
        DoHttp(srv_reloaded.bound_port(), "GET", "/api/state").body);
    EXPECT_EQ(st["match_recording"]["config"]["trigger_mode"], "any_enabled");
    EXPECT_DOUBLE_EQ(
        st["match_recording"]["config"]["target_fps"].get<double>(), 25.0);
    EXPECT_EQ(st["match_recording"]["config"]["bitrate_kbps"].get<int>(), 3200);
    EXPECT_DOUBLE_EQ(
        st["match_recording"]["config"]["stop_grace_s"].get<double>(), 8.0);
    srv_reloaded.Stop();
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST(MatchRoutesIntegrationTest,
     Nt4FmsInfoAutoStartsBridgesAutoTeleopGapAndAutoStopsMatch) {
  std::filesystem::path base = std::filesystem::temp_directory_path();
  if (const char* test_tmpdir = std::getenv("TEST_TMPDIR");
      test_tmpdir && *test_tmpdir) {
    base = std::filesystem::path(test_tmpdir);
  }
  const auto tmp_dir =
      base / ("theia_nt4_fms_match_auto_test_" + std::to_string(::getpid()) +
              "_" + std::to_string(vision::steady_now_ns()));
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  int listen_fd = -1;
  uint16_t nt_port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, nt_port));

  std::atomic<bool> stop_nt{false};
  std::atomic<int32_t> desired_control_word{0};
  std::atomic<uint64_t> cw_version{0};

  std::thread nt_thread([&]() {
    const int cfd = AcceptAndUpgradeNt4Ws(listen_fd, stop_nt);
    if (cfd < 0) return;

    const nlohmann::json ann = nlohmann::json::array({
        {{"method", "announce"},
         {"params", {{"name", "/FMSInfo/FMSControlData"}, {"id", 301}, {"type", "int"}}}},
        {{"method", "announce"},
         {"params", {{"name", "/FMSInfo/EventName"}, {"id", 302}, {"type", "string"}}}},
        {{"method", "announce"},
         {"params", {{"name", "/FMSInfo/MatchType"}, {"id", 303}, {"type", "int"}}}},
        {{"method", "announce"},
         {"params", {{"name", "/FMSInfo/MatchNumber"}, {"id", 304}, {"type", "int"}}}},
        {{"method", "announce"},
         {"params", {{"name", "/FMSInfo/ReplayNumber"}, {"id", 305}, {"type", "int"}}}},
        {{"method", "announce"},
         {"params", {{"name", "/FMSInfo/IsRedAlliance"}, {"id", 306}, {"type", "boolean"}}}},
    });
    const std::string ann_str = ann.dump();
    const auto ann_ws = nt4::EncodeWsFrame(
        nt4::WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann_str.data()),
        ann_str.size(), false);
    (void)SendAllFd(cfd, ann_ws.data(), ann_ws.size());

    auto send_fms = [&](int32_t cw, bool include_meta) {
      std::vector<uint8_t> batch;
      auto append = [&](const nt4::Nt4BinaryFrame& df) {
        const auto enc = nt4::EncodeNt4DataFrame(df);
        batch.insert(batch.end(), enc.begin(), enc.end());
      };
      if (include_meta) {
        append(nt4::Nt4BinaryFrame{302, 1000,
                                   static_cast<int32_t>(nt4::Nt4TypeId::kString),
                                   std::string("2026onwin")});
        append(nt4::Nt4BinaryFrame{303, 1000,
                                   static_cast<int32_t>(nt4::Nt4TypeId::kInt),
                                   int64_t{vision::kFmsMatchTypeQualification}});
        append(nt4::Nt4BinaryFrame{304, 1000,
                                   static_cast<int32_t>(nt4::Nt4TypeId::kInt),
                                   int64_t{42}});
        append(nt4::Nt4BinaryFrame{305, 1000,
                                   static_cast<int32_t>(nt4::Nt4TypeId::kInt),
                                   int64_t{0}});
        append(nt4::Nt4BinaryFrame{306, 1000,
                                   static_cast<int32_t>(nt4::Nt4TypeId::kBoolean),
                                   true});
      }
      append(nt4::Nt4BinaryFrame{301, 2000,
                                 static_cast<int32_t>(nt4::Nt4TypeId::kInt),
                                 static_cast<int64_t>(cw)});
      const auto ws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, batch.data(),
                                         batch.size(), false);
      (void)SendAllFd(cfd, ws.data(), ws.size());
    };

    uint64_t sent_ver = 0;
    uint8_t buf[2048];
    while (!stop_nt.load(std::memory_order_acquire)) {
      const uint64_t cur_ver = cw_version.load(std::memory_order_acquire);
      if (cur_ver != sent_ver) {
        send_fms(desired_control_word.load(std::memory_order_acquire),
                 sent_ver == 0u);
        sent_ver = cur_ver;
      }
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
        break;
      }
    }
    ::close(cfd);
  });

  // Injectable monotonic clock so we can advance past stop_grace_s without
  // sleeping in real time.
  const int64_t base_ns = vision::steady_now_ns();
  std::atomic<int64_t> clock_offset_ns{0};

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
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = nt_port;
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.clock_fn = [&]() {
    return base_ns + (vision::steady_now_ns() - base_ns) +
           clock_offset_ns.load(std::memory_order_acquire);
  };

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();

  // Configure a short 4.0 s stop grace window so our bridge & stop assertions
  // are crisp.
  ASSERT_EQ(DoHttp(port, "POST", "/api/matches/config",
                   R"({"trigger_mode":"fms_match","stop_grace_s":4.0})")
                .status,
            200);

  auto set_cw = [&](int32_t cw) {
    desired_control_word.store(cw, std::memory_order_release);
    cw_version.fetch_add(1, std::memory_order_acq_rel);
  };

  // 1. FMS attached + Auto Enabled -> recording auto-starts with match label!
  set_cw(vision::kFmsControlFmsAttachedBit | vision::kFmsControlDsAttachedBit |
         vision::kFmsControlEnabledBit | vision::kFmsControlAutonomousBit);

  nlohmann::json st_active;
  const auto dl_start =
      std::chrono::steady_clock::now() + std::chrono::seconds(8);
  while (std::chrono::steady_clock::now() < dl_start) {
    st_active = nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    if (st_active["match_recording"].value("active", false) &&
        st_active["fms"].value("match_label", "") == "2026onwin Q42") {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_EQ(st_active["fms"]["connected"], true);
  EXPECT_EQ(st_active["fms"]["match_label"], "2026onwin Q42");
  EXPECT_EQ(st_active["fms"]["fms_attached"], true);
  EXPECT_EQ(st_active["fms"]["enabled"], true);
  EXPECT_EQ(st_active["fms"]["autonomous"], true);
  ASSERT_EQ(st_active["match_recording"]["active"], true);
  const std::string auto_match_id =
      st_active["match_recording"]["active_match_id"].get<std::string>();
  EXPECT_EQ(st_active["match_recording"]["active_match_label"],
            "2026onwin Q42");

  // 2. Auto -> Teleop disabled gap (2.0 s < 4.0 s stop_grace_s): must stay
  //    active on the SAME match_id and bridge seamlessly into Teleop!
  set_cw(vision::kFmsControlFmsAttachedBit | vision::kFmsControlDsAttachedBit);
  const auto dl_dis =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < dl_dis) {
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    if (!st["fms"].value("enabled", true)) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  clock_offset_ns.fetch_add(2LL * vision::kNsPerS, std::memory_order_acq_rel);
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  {
    const auto st_gap =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    EXPECT_EQ(st_gap["match_recording"]["active"], true);
    EXPECT_EQ(st_gap["match_recording"]["active_match_id"], auto_match_id);
  }

  // Teleop Enabled resets grace timer cleanly.
  set_cw(vision::kFmsControlFmsAttachedBit | vision::kFmsControlDsAttachedBit |
         vision::kFmsControlEnabledBit);
  const auto dl_tele =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < dl_tele) {
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    if (st["fms"].value("enabled", false) &&
        !st["fms"].value("autonomous", true)) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_EQ(nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body)
                ["match_recording"]["active_match_id"],
            auto_match_id);

  // 3. End of match: FMS attached + Disabled, advance clock past stop_grace_s
  //    (4.0 s) -> recording auto-stops and finalizes match cleanly!
  set_cw(vision::kFmsControlFmsAttachedBit | vision::kFmsControlDsAttachedBit);
  const auto dl_end_dis =
      std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (std::chrono::steady_clock::now() < dl_end_dis) {
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    if (!st["fms"].value("enabled", true)) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  clock_offset_ns.fetch_add(5LL * vision::kNsPerS, std::memory_order_acq_rel);

  bool stopped = false;
  const auto dl_stop =
      std::chrono::steady_clock::now() + std::chrono::seconds(8);
  while (std::chrono::steady_clock::now() < dl_stop) {
    const auto st =
        nlohmann::json::parse(DoHttp(port, "GET", "/api/state").body);
    if (!st["match_recording"].value("active", true)) {
      stopped = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(stopped);

  const auto list_json =
      nlohmann::json::parse(DoHttp(port, "GET", "/api/matches").body);
  ASSERT_EQ(list_json["matches"].size(), 1u);
  EXPECT_EQ(list_json["matches"][0]["match_id"], auto_match_id);
  EXPECT_EQ(list_json["matches"][0]["status"], "complete");
  EXPECT_EQ(list_json["matches"][0]["label"], "2026onwin Q42");

  srv.Stop();
  stop_nt.store(true, std::memory_order_release);
  ::shutdown(listen_fd, SHUT_RDWR);
  if (nt_thread.joinable()) nt_thread.join();
  ::close(listen_fd);
  std::filesystem::remove_all(tmp_dir);
}

}  // namespace
}  // namespace vision::server
