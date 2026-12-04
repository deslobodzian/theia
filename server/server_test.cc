#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <filesystem>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

#include "adapters/networktables/nt4_wire.hpp"
#include "server/vision_server.hpp"

namespace vision::server {
namespace {

std::string HttpRequest(uint16_t port, const std::string& raw_req) {
  const int fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return "";
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(fd);
    return "";
  }
  ::send(fd, raw_req.data(), raw_req.size(), 0);
  std::string out;
  char buf[4096];
  ssize_t n = 0;
  while ((n = ::recv(fd, buf, sizeof(buf), 0)) > 0) {
    out.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  return out;
}

TEST(VisionServerTest, RestAndWebSocketStreamLiveDetections) {
  const auto rec_dir =
      std::filesystem::temp_directory_path() / "vision_server_test_rec";
  std::filesystem::remove_all(rec_dir);

  ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;  // ephemeral
  cfg.demo_mode = true;
  cfg.fps = 30.0;
  cfg.record_dir = rec_dir;
  cfg.nt4_config.enabled = false;

  VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());
  const uint16_t port = srv.bound_port();
  ASSERT_GT(port, 0u);

  // Give synthetic demo + pipeline time to produce frames
  std::this_thread::sleep_for(std::chrono::milliseconds(350));

  // 1. GET /api/status
  auto status_resp = HttpRequest(
      port, "GET /api/status HTTP/1.1\r\nHost: localhost\r\n\r\n");
  ASSERT_NE(status_resp.find("200 OK"), std::string::npos);
  const auto sep = status_resp.find("\r\n\r\n");
  ASSERT_NE(sep, std::string::npos);
  auto status_json = nlohmann::json::parse(status_resp.substr(sep + 4));
  EXPECT_TRUE(status_json["demo_mode"].get<bool>());
  EXPECT_GE(status_json["field"]["tags"].size(), 4u);

  // 2. POST /api/cameras/0/config (live hot-update)
  const std::string cfg_body =
      R"({"detector":{"min_decision_margin":12.0,"refine_photometric_interior":true}})";
  auto cfg_resp = HttpRequest(
      port,
      "POST /api/cameras/0/config HTTP/1.1\r\nHost: localhost\r\n"
      "Content-Type: application/json\r\nContent-Length: " +
          std::to_string(cfg_body.size()) + "\r\n\r\n" + cfg_body);
  ASSERT_NE(cfg_resp.find("200 OK"), std::string::npos);

  // 3. POST /api/cameras/0/snapshot -> GET /api/recordings
  auto snap_resp = HttpRequest(
      port,
      "POST /api/cameras/0/snapshot HTTP/1.1\r\nHost: localhost\r\nContent-Length: 0\r\n\r\n");
  ASSERT_NE(snap_resp.find("200 OK"), std::string::npos);
  auto recs_resp = HttpRequest(
      port, "GET /api/recordings HTTP/1.1\r\nHost: localhost\r\n\r\n");
  ASSERT_NE(recs_resp.find("200 OK"), std::string::npos);
  auto recs = nlohmann::json::parse(recs_resp.substr(recs_resp.find("\r\n\r\n") + 4));
  ASSERT_EQ(recs.size(), 1u);

  // 4. WebSocket /ws binary VIS1 synchronized frame + detections!
  const int ws_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(ws_fd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::connect(ws_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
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
  raw.erase(raw.begin(), raw.begin() + static_cast<std::ptrdiff_t>(hdr_end + 4));

  nt4::WsFrame ws_frame;
  while (!nt4::TryDecodeWsFrame(raw, ws_frame)) {
    ssize_t n = ::recv(ws_fd, tmp, sizeof(tmp), 0);
    ASSERT_GT(n, 0);
    raw.insert(raw.end(), tmp, tmp + n);
  }
  ASSERT_EQ(ws_frame.opcode, nt4::WsOpcode::kBinary);
  ASSERT_GE(ws_frame.payload.size(), 20u);
  uint32_t magic = 0, w = 0, h = 0, jlen = 0;
  std::memcpy(&magic, ws_frame.payload.data() + 0, 4);
  std::memcpy(&w, ws_frame.payload.data() + 8, 4);
  std::memcpy(&h, ws_frame.payload.data() + 12, 4);
  std::memcpy(&jlen, ws_frame.payload.data() + 16, 4);
  EXPECT_EQ(magic, 0x31534956u);  // "VIS1"
  EXPECT_EQ(w, 1280u);
  EXPECT_EQ(h, 720u);
  ASSERT_EQ(ws_frame.payload.size(), 20u + jlen + static_cast<size_t>(w) * h);
  auto meta = nlohmann::json::parse(ws_frame.payload.data() + 20,
                                    ws_frame.payload.data() + 20 + jlen);
  EXPECT_TRUE(meta["result"]["success"].get<bool>());
  EXPECT_GE(meta["result"]["tags"].size(), 2u);
  EXPECT_TRUE(meta["result"]["pose"]["valid"].get<bool>());

  ::close(ws_fd);
  srv.Stop();
  std::filesystem::remove_all(rec_dir);
}

}  // namespace
}  // namespace vision::server
