#include "adapters/networktables/nt4_adapter.hpp"
#include "adapters/networktables/nt4_wire.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <map>
#include <new>
#include <nlohmann/json.hpp>
#include <random>
#include <set>
#include <string>
#include <thread>
#include <vector>

#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
#define VISION_TEST_UNDER_SANITIZER 1
#elif defined(__has_feature)
#if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
#define VISION_TEST_UNDER_SANITIZER 1
#endif
#endif

namespace {
thread_local size_t g_test_alloc_cap_bytes = 0;
thread_local size_t g_test_alloc_peak_bytes = 0;

struct ScopedAllocCap {
  explicit ScopedAllocCap(size_t cap_bytes) {
    g_test_alloc_peak_bytes = 0;
    g_test_alloc_cap_bytes = cap_bytes;
  }
  ~ScopedAllocCap() { g_test_alloc_cap_bytes = 0; }
};
}  // namespace

#if !defined(VISION_TEST_UNDER_SANITIZER)
void* operator new(size_t size) {
  if (size > g_test_alloc_peak_bytes) {
    g_test_alloc_peak_bytes = size;
  }
  if (g_test_alloc_cap_bytes > 0 && size > g_test_alloc_cap_bytes) {
    throw std::bad_alloc();
  }
  void* ptr = std::malloc(size == 0 ? 1 : size);
  if (!ptr) throw std::bad_alloc();
  return ptr;
}
void operator delete(void* ptr) noexcept { std::free(ptr); }
void operator delete(void* ptr, size_t) noexcept { std::free(ptr); }
#endif

namespace vision::nt4 {
namespace {

struct MockServerGuard {
  std::atomic<bool>& stop;
  int& listen_fd;
  std::thread& thread;
  NetworkTablesAdapter* adapter{nullptr};

  ~MockServerGuard() {
    if (adapter) adapter->Stop();
    stop.store(true, std::memory_order_release);
    if (listen_fd >= 0) {
      ::shutdown(listen_fd, SHUT_RDWR);
    }
    if (thread.joinable()) thread.join();
    if (listen_fd >= 0) {
      ::close(listen_fd);
      listen_fd = -1;
    }
  }
};

void MakeNonBlocking(int fd) {
  const int fl = ::fcntl(fd, F_GETFL, 0);
  if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
}

int AcceptWithStop(int listen_fd, const std::atomic<bool>& stop) {
  while (!stop.load(std::memory_order_acquire)) {
    pollfd pfd{.fd = listen_fd, .events = POLLIN, .revents = 0};
    const int pr = ::poll(&pfd, 1, 20);
    if (pr < 0) {
      if (errno == EINTR) continue;
      return -1;
    }
    if (pr == 0) continue;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) return -1;
    const int cfd = ::accept(listen_fd, nullptr, nullptr);
    if (cfd >= 0) {
      const int cfl = ::fcntl(cfd, F_GETFL, 0);
      if (cfl >= 0 && (cfl & O_NONBLOCK)) {
        ::fcntl(cfd, F_SETFL, cfl & ~O_NONBLOCK);
      }
#ifdef SO_NOSIGPIPE
      int one = 1;
      ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
      timeval tv{.tv_sec = 0, .tv_usec = 20000};
      ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      return cfd;
    }
    if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
    return -1;
  }
  return -1;
}

bool RecvHttpHeaders(int cfd, const std::atomic<bool>& stop, std::string& req) {
  char tmp[1024];
  int timeouts = 0;
  while (!stop.load(std::memory_order_acquire) &&
         req.find("\r\n\r\n") == std::string::npos && req.size() < 8192) {
    const ssize_t n = ::recv(cfd, tmp, sizeof(tmp), 0);
    if (n > 0) {
      req.append(tmp, static_cast<size_t>(n));
      continue;
    }
    if (n == 0) return false;
    if (errno == EINTR) continue;
    if ((errno == EAGAIN || errno == EWOULDBLOCK) && ++timeouts < 100) {
      continue;
    }
    return false;
  }
  return req.find("\r\n\r\n") != std::string::npos;
}

TEST(Nt4WireTest, Rfc6455AcceptKeyTeamIpAndSanitizer) {
  EXPECT_EQ(ComputeWebSocketAcceptKey("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
  EXPECT_EQ(TeamNumberToRoboRioIp(5687), "10.56.87.2");
  EXPECT_EQ(TeamNumberToRoboRioIp(254), "10.2.54.2");
  EXPECT_EQ(TeamNumberToRoboRioIp(0), "127.0.0.1");

  EXPECT_EQ(SanitizeNt4TopicSegment("front-left"), "front-left");
  EXPECT_EQ(SanitizeNt4TopicSegment("Arducam OV9281 / USB 1"),
            "Arducam_OV9281_USB_1");
  EXPECT_EQ(SanitizeNt4TopicSegment("///   "), "camera");
}

TEST(Nt4WireTest, WpilibStructAndMessagePackRoundTrip) {
  auto r2b = EncodeWpilibRotation2dStruct(-1.2345);
  ASSERT_EQ(r2b.size(), 8u);
  auto r2d = DecodeWpilibRotation2dStruct(r2b.data(), r2b.size());
  ASSERT_TRUE(r2d.has_value());
  EXPECT_DOUBLE_EQ(*r2d, -1.2345);

  const Pose2d p2{4.25, 2.75, -0.5};
  auto b2 = EncodeWpilibPose2dStruct(p2);
  ASSERT_EQ(b2.size(), 24u);
  auto d2 = DecodeWpilibPose2dStruct(b2.data(), b2.size());
  ASSERT_TRUE(d2.has_value());
  EXPECT_DOUBLE_EQ(d2->x_m, p2.x_m);
  EXPECT_DOUBLE_EQ(d2->y_m, p2.y_m);
  EXPECT_DOUBLE_EQ(d2->yaw_rad, p2.yaw_rad);

  const Pose3d p3{1.5, 2.5, 0.5, 0.99, 0.01, -0.02, 0.14};
  auto b3 = EncodeWpilibPose3dStruct(p3);
  ASSERT_EQ(b3.size(), 56u);
  auto d3 = DecodeWpilibPose3dStruct(b3.data(), b3.size());
  ASSERT_TRUE(d3.has_value());
  EXPECT_DOUBLE_EQ(d3->z_m, p3.z_m);
  EXPECT_DOUBLE_EQ(d3->qw, p3.qw);
  EXPECT_DOUBLE_EQ(d3->qz, p3.qz);

  VisionObservationWire obs;
  obs.capture_time_us = 9876543210123LL;
  obs.pose_x_m = 4.5;
  obs.pose_y_m = 3.25;
  obs.pose_z_m = 0.12;
  obs.pose_qw = 0.9238795325112867;
  obs.pose_qx = 0.01;
  obs.pose_qy = -0.02;
  obs.pose_qz = 0.3826834323650898;
  obs.std_x_m = 0.03;
  obs.std_y_m = 0.04;
  obs.std_yaw_rad = 0.02;
  obs.ambiguity = 0.07;
  obs.tag_count = 3;
  obs.tag_ids = {1, 4, 7, 0, 0, 0, 0, 0};
  obs.valid = true;
  obs.source = ObservationSource::kReplay;

  const auto obs_bytes = EncodeWpilibVisionObservationStruct(obs);
  ASSERT_EQ(obs_bytes.size(), 134u);
  EXPECT_EQ(obs_bytes.size(), kVisionObservationWireBytes);
  EXPECT_EQ(obs_bytes[132], 1u);
  EXPECT_EQ(obs_bytes[133], 2u);
  EXPECT_FALSE(
      DecodeWpilibVisionObservationStruct(obs_bytes.data(), 133u).has_value());
  EXPECT_FALSE(DecodeWpilibVisionObservationStruct(nullptr, 134u).has_value());

  const auto obs_dec =
      DecodeWpilibVisionObservationStruct(obs_bytes.data(), obs_bytes.size());
  ASSERT_TRUE(obs_dec.has_value());
  EXPECT_EQ(obs_dec->capture_time_us, obs.capture_time_us);
  EXPECT_DOUBLE_EQ(obs_dec->pose_x_m, obs.pose_x_m);
  EXPECT_DOUBLE_EQ(obs_dec->pose_y_m, obs.pose_y_m);
  EXPECT_DOUBLE_EQ(obs_dec->pose_z_m, obs.pose_z_m);
  EXPECT_DOUBLE_EQ(obs_dec->pose_qw, obs.pose_qw);
  EXPECT_DOUBLE_EQ(obs_dec->pose_qx, obs.pose_qx);
  EXPECT_DOUBLE_EQ(obs_dec->pose_qy, obs.pose_qy);
  EXPECT_DOUBLE_EQ(obs_dec->pose_qz, obs.pose_qz);
  EXPECT_DOUBLE_EQ(obs_dec->std_x_m, obs.std_x_m);
  EXPECT_DOUBLE_EQ(obs_dec->std_y_m, obs.std_y_m);
  EXPECT_DOUBLE_EQ(obs_dec->std_yaw_rad, obs.std_yaw_rad);
  EXPECT_DOUBLE_EQ(obs_dec->ambiguity, obs.ambiguity);
  EXPECT_EQ(obs_dec->tag_count, 3);
  EXPECT_EQ(obs_dec->tag_ids, obs.tag_ids);
  EXPECT_TRUE(obs_dec->valid);
  EXPECT_EQ(obs_dec->source, ObservationSource::kReplay);

  // Also test negative capture_time_us, valid=false, and kDemo wire encoding
  obs.capture_time_us = -42;
  obs.valid = false;
  obs.source = ObservationSource::kDemo;
  const auto obs_false_bytes = EncodeWpilibVisionObservationStruct(obs);
  ASSERT_EQ(obs_false_bytes.size(), 134u);
  EXPECT_EQ(obs_false_bytes[132], 0u);
  EXPECT_EQ(obs_false_bytes[133], 1u);
  const auto obs_false_dec = DecodeWpilibVisionObservationStruct(
      obs_false_bytes.data(), obs_false_bytes.size());
  ASSERT_TRUE(obs_false_dec.has_value());
  EXPECT_EQ(obs_false_dec->capture_time_us, -42);
  EXPECT_FALSE(obs_false_dec->valid);
  EXPECT_EQ(obs_false_dec->source, ObservationSource::kDemo);

  // WPILib struct:ChassisSpeeds (exact 24-byte LE [vx_mps, vy_mps, omega_rad_s])
  const WpilibChassisSpeeds sp{3.75, -1.25, 2.5};
  const auto sp_bytes = EncodeWpilibChassisSpeedsStruct(sp);
  ASSERT_EQ(sp_bytes.size(), kWpilibChassisSpeedsBytes);
  const auto sp_dec =
      DecodeWpilibChassisSpeedsStruct(sp_bytes.data(), sp_bytes.size());
  ASSERT_TRUE(sp_dec.has_value());
  EXPECT_DOUBLE_EQ(sp_dec->vx_mps, sp.vx_mps);
  EXPECT_DOUBLE_EQ(sp_dec->vy_mps, sp.vy_mps);
  EXPECT_DOUBLE_EQ(sp_dec->omega_rad_s, sp.omega_rad_s);
  EXPECT_FALSE(DecodeWpilibChassisSpeedsStruct(nullptr, 24u).has_value());
  EXPECT_FALSE(
      DecodeWpilibChassisSpeedsStruct(sp_bytes.data(), 23u).has_value());
  std::vector<uint8_t> sp_oversized = sp_bytes;
  sp_oversized.push_back(0u);
  EXPECT_FALSE(
      DecodeWpilibChassisSpeedsStruct(sp_oversized.data(), sp_oversized.size())
          .has_value());
  const auto sp_nan = EncodeWpilibChassisSpeedsStruct(
      WpilibChassisSpeeds{std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0});
  EXPECT_FALSE(
      DecodeWpilibChassisSpeedsStruct(sp_nan.data(), sp_nan.size()).has_value());
  const auto sp_inf = EncodeWpilibChassisSpeedsStruct(
      WpilibChassisSpeeds{0.0, std::numeric_limits<double>::infinity(), 0.0});
  EXPECT_FALSE(
      DecodeWpilibChassisSpeedsStruct(sp_inf.data(), sp_inf.size()).has_value());

  Nt4BinaryFrame f1{7, 12345678LL, static_cast<int32_t>(Nt4TypeId::kRaw), b3};
  Nt4BinaryFrame f2{8, 12345678LL, static_cast<int32_t>(Nt4TypeId::kDoubleArray),
                    std::vector<double>{0.03, 0.04, 0.02}};
  auto enc1 = EncodeNt4DataFrame(f1);
  auto enc2 = EncodeNt4DataFrame(f2);
  std::vector<uint8_t> combined;
  combined.insert(combined.end(), enc1.begin(), enc1.end());
  combined.insert(combined.end(), enc2.begin(), enc2.end());

  std::vector<Nt4BinaryFrame> decoded;
  ASSERT_TRUE(DecodeNt4DataFrames(combined.data(), combined.size(), decoded));
  ASSERT_EQ(decoded.size(), 2u);
  EXPECT_EQ(decoded[0].topic_id, 7);
  EXPECT_EQ(decoded[0].timestamp_us, 12345678LL);
  ASSERT_TRUE(std::holds_alternative<std::vector<uint8_t>>(decoded[0].value));
  EXPECT_EQ(std::get<std::vector<uint8_t>>(decoded[0].value), b3);

  ASSERT_TRUE(std::holds_alternative<std::vector<double>>(decoded[1].value));
  const auto& arr = std::get<std::vector<double>>(decoded[1].value);
  ASSERT_EQ(arr.size(), 3u);
  EXPECT_DOUBLE_EQ(arr[0], 0.03);

  Nt4BinaryFrame f3{9, 12345679LL, static_cast<int32_t>(Nt4TypeId::kStringArray),
                    std::vector<std::string>{"front-left", "front-right"}};
  Nt4BinaryFrame f4{10, 12345680LL,
                    static_cast<int32_t>(Nt4TypeId::kStringArray),
                    std::vector<std::string>{}};
  auto enc3 = EncodeNt4DataFrame(f3);
  auto enc4 = EncodeNt4DataFrame(f4);
  std::vector<uint8_t> sc;
  sc.insert(sc.end(), enc3.begin(), enc3.end());
  sc.insert(sc.end(), enc4.begin(), enc4.end());
  std::vector<Nt4BinaryFrame> sdec;
  ASSERT_TRUE(DecodeNt4DataFrames(sc.data(), sc.size(), sdec));
  ASSERT_EQ(sdec.size(), 2u);
  ASSERT_TRUE(std::holds_alternative<std::vector<std::string>>(sdec[0].value));
  const auto& cams = std::get<std::vector<std::string>>(sdec[0].value);
  ASSERT_EQ(cams.size(), 2u);
  EXPECT_EQ(cams[0], "front-left");
  EXPECT_EQ(cams[1], "front-right");
  ASSERT_TRUE(std::holds_alternative<std::vector<std::string>>(sdec[1].value));
  EXPECT_TRUE(std::get<std::vector<std::string>>(sdec[1].value).empty());
}

TEST(Nt4AdapterTest, ResolvedAddressAndPublishingActive) {
  NetworkTablesConfig cfg;
  cfg.server_host.clear();
  cfg.team_number = 5687;
  cfg.server_port = 5810;
  cfg.enabled = false;
  NetworkTablesAdapter adapter(cfg);
  EXPECT_EQ(adapter.resolved_address(), "10.56.87.2:5810");
  EXPECT_FALSE(adapter.publishing_active());
  EXPECT_FALSE(adapter.clock_synced());
  EXPECT_EQ(adapter.last_publish_age_ms(), -1);

  cfg.server_host = "192.168.1.50";
  cfg.server_port = 5812;
  adapter.Reconfigure(cfg);
  EXPECT_EQ(adapter.resolved_address(), "192.168.1.50:5812");
}

TEST(Nt4AdapterTest, RealLoopbackSchemasRttGateRotation2dDedupAndUnpublish) {
  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(listen_fd, 0);
  int one = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen), 0);
  const uint16_t port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(listen_fd, 1), 0);
  MakeNonBlocking(listen_fd);

  std::atomic<bool> stop_server{false};
  std::atomic<bool> allow_rtt_reply{false};
  std::atomic<bool> send_gyro_update{false};
  std::atomic<bool> got_rtt_ping{false};
  std::atomic<bool> got_pose3d{false};
  std::atomic<bool> got_fused_pose3d{false};
  std::atomic<bool> got_fused_pose2d{false};
  std::atomic<bool> got_fused_cams{false};
  std::atomic<int> fused_pose3d_count{0};
  std::atomic<int> detections_json_count{0};
  std::atomic<int> unpublish_count{0};

  std::string received_req_line;
  std::map<std::string, std::string> received_schemas;
  std::set<std::string> retained_topics;
  std::set<std::string> unpublished_topics;
  Pose3d received_pose3d{};
  int64_t received_pose3d_ts_us{0};
  int64_t received_tag_count{-1};
  std::string received_pose_trust;
  bool last_front_left_has_target{true};
  std::atomic<int> front_left_pose3d_count{0};
  Pose3d received_fused_pose3d{};
  Pose2d received_fused_pose2d{};
  std::vector<std::string> received_fused_cams;
  std::optional<VisionObservationWire> received_cam_obs;
  std::optional<VisionObservationWire> received_fused_obs;
  int64_t last_cam_heartbeat{0};
  int cam_heartbeat_count{0};
  int64_t last_fused_heartbeat{0};
  int fused_heartbeat_count{0};
  std::string received_layout_name;
  std::string received_layout_version;
  std::string received_layout_hash;
  std::mutex srv_mu;

  constexpr int64_t kServerClockOffsetUs = 50'000LL;

  std::thread server_thread([&]() {
    const int cfd = AcceptWithStop(listen_fd, stop_server);
    if (cfd < 0) return;

    std::string req;
    if (!RecvHttpHeaders(cfd, stop_server, req)) {
      ::close(cfd);
      return;
    }
    {
      std::lock_guard lk(srv_mu);
      received_req_line = req.substr(0, req.find("\r\n"));
    }
    const auto kpos = req.find("Sec-WebSocket-Key: ");
    if (kpos == std::string::npos) {
      ::close(cfd);
      return;
    }
    const auto kend = req.find("\r\n", kpos);
    const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " +
        ComputeWebSocketAcceptKey(key) +
        "\r\n"
        "Sec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
    ::send(cfd, resp.data(), resp.size(), 0);

    // Announce BOTH double gyro_yaw_rad (id=42) and struct:Rotation2d (id=43).
    nlohmann::json ann = nlohmann::json::array({
        {{"method", "announce"},
         {"params", {{"name", "/vision/gyro_yaw_rad"}, {"id", 42}, {"type", "double"}}}},
        {{"method", "announce"},
         {"params",
          {{"name", "/vision/gyro_rotation2d"},
           {"id", 43},
           {"type", "struct:Rotation2d"}}}},
    });
    auto ann_ws = EncodeWsFrame(
        WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann.dump().data()),
        ann.dump().size(), false);
    ::send(cfd, ann_ws.data(), ann_ws.size(), 0);

    // Send Rotation2d struct yaw = 1.25 rad
    Nt4BinaryFrame gyro_msg{43, 0, static_cast<int32_t>(Nt4TypeId::kRaw),
                            EncodeWpilibRotation2dStruct(1.25)};
    auto g_mp = EncodeNt4DataFrame(gyro_msg);
    auto g_ws = EncodeWsFrame(WsOpcode::kBinary, g_mp.data(), g_mp.size(), false);
    ::send(cfd, g_ws.data(), g_ws.size(), 0);

    std::unordered_map<int32_t, std::string> pubuid_to_name;
    std::vector<uint8_t> rx;
    timeval tv{.tv_sec = 0, .tv_usec = 10000};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    while (!stop_server.load()) {
      if (send_gyro_update.exchange(false)) {
        const int64_t srv_ts = steady_now_ns() / 1000LL + kServerClockOffsetUs;
        Nt4BinaryFrame fresh_gyro{43, srv_ts,
                                  static_cast<int32_t>(Nt4TypeId::kRaw),
                                  EncodeWpilibRotation2dStruct(1.25)};
        auto fg_mp = EncodeNt4DataFrame(fresh_gyro);
        auto fg_ws =
            EncodeWsFrame(WsOpcode::kBinary, fg_mp.data(), fg_mp.size(), false);
        ::send(cfd, fg_ws.data(), fg_ws.size(), 0);
      }
      uint8_t buf[4096];
      ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      WsFrame f;
      while (TryDecodeWsFrame(rx, f)) {
        if (f.opcode == WsOpcode::kText) {
          auto j = nlohmann::json::parse(f.payload.begin(), f.payload.end());
          for (const auto& m : j) {
            const auto method = m.value("method", "");
            if (method == "publish") {
              const auto& p = m["params"];
              const int32_t uid = p["pubuid"].get<int32_t>();
              const std::string name = p["name"].get<std::string>();
              pubuid_to_name[uid] = name;
              if (p.contains("properties") &&
                  p["properties"].value("retained", false)) {
                std::lock_guard lk(srv_mu);
                retained_topics.insert(name);
              }
            } else if (method == "unpublish") {
              unpublish_count.fetch_add(1);
              if (m.contains("params") && m["params"].contains("pubuid")) {
                const int32_t uid = m["params"]["pubuid"].get<int32_t>();
                auto uit = pubuid_to_name.find(uid);
                if (uit != pubuid_to_name.end()) {
                  std::lock_guard lk(srv_mu);
                  unpublished_topics.insert(uit->second);
                }
              }
            }
          }
        } else if (f.opcode == WsOpcode::kBinary) {
          std::vector<Nt4BinaryFrame> dfs;
          if (DecodeNt4DataFrames(f.payload.data(), f.payload.size(), dfs)) {
            for (const auto& df : dfs) {
              if (df.topic_id == -1) {
                got_rtt_ping.store(true);
                if (allow_rtt_reply.load()) {
                  const int64_t tx_us = std::get<int64_t>(df.value);
                  const int64_t srv_ts =
                      (steady_now_ns() / 1000LL) + kServerClockOffsetUs;
                  Nt4BinaryFrame rtt_reply{
                      -1, srv_ts, static_cast<int32_t>(Nt4TypeId::kInt), tx_us};
                  auto rmp = EncodeNt4DataFrame(rtt_reply);
                  auto rws = EncodeWsFrame(WsOpcode::kBinary, rmp.data(),
                                           rmp.size(), false);
                  ::send(cfd, rws.data(), rws.size(), 0);
                }
                continue;
              }
              auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
              if (it == pubuid_to_name.end()) continue;
              const std::string& tname = it->second;
              if (tname.rfind("/.schema/struct:", 0) == 0 &&
                  std::holds_alternative<std::vector<uint8_t>>(df.value)) {
                const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                std::lock_guard lk(srv_mu);
                received_schemas[tname] =
                    std::string(raw.begin(), raw.end());
              } else if (tname.find("/detections_json") != std::string::npos) {
                detections_json_count.fetch_add(1);
              } else if (tname == "/vision/front_left/pose3d") {
                const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                auto p = DecodeWpilibPose3dStruct(raw.data(), raw.size());
                if (p.has_value()) {
                  std::lock_guard lk(srv_mu);
                  received_pose3d = *p;
                  received_pose3d_ts_us = df.timestamp_us;
                  front_left_pose3d_count.fetch_add(1);
                  got_pose3d.store(true);
                }
              } else if (tname == "/vision/front_left/tag_count") {
                if (std::holds_alternative<int64_t>(df.value)) {
                  std::lock_guard lk(srv_mu);
                  received_tag_count = std::get<int64_t>(df.value);
                }
              } else if (tname == "/vision/front_left/pose_trust") {
                if (std::holds_alternative<std::string>(df.value)) {
                  std::lock_guard lk(srv_mu);
                  received_pose_trust = std::get<std::string>(df.value);
                }
              } else if (tname == "/vision/front_left/has_target") {
                if (std::holds_alternative<bool>(df.value)) {
                  std::lock_guard lk(srv_mu);
                  last_front_left_has_target = std::get<bool>(df.value);
                }
              } else if (tname == "/vision/fused/pose3d") {
                const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                auto p = DecodeWpilibPose3dStruct(raw.data(), raw.size());
                if (p.has_value()) {
                  std::lock_guard lk(srv_mu);
                  received_fused_pose3d = *p;
                  got_fused_pose3d.store(true);
                  fused_pose3d_count.fetch_add(1);
                }
              } else if (tname == "/vision/fused/pose2d") {
                const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                auto p = DecodeWpilibPose2dStruct(raw.data(), raw.size());
                if (p.has_value()) {
                  std::lock_guard lk(srv_mu);
                  received_fused_pose2d = *p;
                  got_fused_pose2d.store(true);
                }
              } else if (tname == "/vision/fused/contributing_cameras") {
                if (std::holds_alternative<std::vector<std::string>>(df.value)) {
                  std::lock_guard lk(srv_mu);
                  received_fused_cams =
                      std::get<std::vector<std::string>>(df.value);
                  got_fused_cams.store(true);
                }
              } else if (tname == "/vision/front_left/observation") {
                const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                auto obs =
                    DecodeWpilibVisionObservationStruct(raw.data(), raw.size());
                if (obs.has_value()) {
                  std::lock_guard lk(srv_mu);
                  received_cam_obs = *obs;
                }
              } else if (tname == "/vision/front_left/heartbeat") {
                if (std::holds_alternative<int64_t>(df.value)) {
                  std::lock_guard lk(srv_mu);
                  last_cam_heartbeat = std::get<int64_t>(df.value);
                  ++cam_heartbeat_count;
                }
              } else if (tname == "/vision/fused/observation") {
                const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                auto obs =
                    DecodeWpilibVisionObservationStruct(raw.data(), raw.size());
                if (obs.has_value()) {
                  std::lock_guard lk(srv_mu);
                  received_fused_obs = *obs;
                }
              } else if (tname == "/vision/heartbeat") {
                if (std::holds_alternative<int64_t>(df.value)) {
                  std::lock_guard lk(srv_mu);
                  last_fused_heartbeat = std::get<int64_t>(df.value);
                  ++fused_heartbeat_count;
                }
              } else if (tname == "/vision/field_layout_name") {
                if (std::holds_alternative<std::string>(df.value)) {
                  std::lock_guard lk(srv_mu);
                  received_layout_name = std::get<std::string>(df.value);
                }
              } else if (tname == "/vision/field_layout_version") {
                if (std::holds_alternative<std::string>(df.value)) {
                  std::lock_guard lk(srv_mu);
                  received_layout_version = std::get<std::string>(df.value);
                }
              } else if (tname == "/vision/field_layout_hash") {
                if (std::holds_alternative<std::string>(df.value)) {
                  std::lock_guard lk(srv_mu);
                  received_layout_hash = std::get<std::string>(df.value);
                }
              }
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.publish_detections_json = false;  // Verify default OFF
  cfg.use_imu_prior = true;             // Opt in to test gyro Rotation2d decode
  cfg.layout_name = "2026-rebuilt-welded";
  cfg.layout_version = "2026.1";
  cfg.layout_sha256 =
      "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef";
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  // Wait for connection + initial RTT ping (server hasn't replied yet!)
  for (int i = 0; i < 60 && !(adapter.is_connected() && got_rtt_ping.load());
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(adapter.is_connected());
  EXPECT_FALSE(adapter.clock_synced());

  // 1. Verify unique client suffix + retained WPILib struct schemas arrived!
  for (int i = 0; i < 30; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (received_schemas.size() >= 8u && !received_layout_hash.empty()) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  {
    std::lock_guard lk(srv_mu);
    EXPECT_NE(received_req_line.find("GET /nt/vision-"), std::string::npos);
    EXPECT_EQ(received_schemas["/.schema/struct:Pose3d"],
              "Translation3d translation;Rotation3d rotation");
    EXPECT_EQ(received_schemas["/.schema/struct:Pose2d"],
              "Translation2d translation;Rotation2d rotation");
    EXPECT_EQ(received_schemas["/.schema/struct:Quaternion"],
              "double w;double x;double y;double z");
    EXPECT_EQ(received_schemas["/.schema/struct:VisionObservation"],
              kVisionObservationStructSchema);
    EXPECT_TRUE(retained_topics.count("/.schema/struct:Pose3d") == 1);
    EXPECT_TRUE(retained_topics.count("/.schema/struct:VisionObservation") == 1);
    EXPECT_EQ(retained_topics.count("/vision/demo"), 0u);
    EXPECT_EQ(retained_topics.count("/vision/replay"), 0u);
    EXPECT_EQ(retained_topics.count("/vision/source"), 0u);
    EXPECT_EQ(retained_topics.count("/vision/healthy"), 1u);
    EXPECT_EQ(retained_topics.count("/vision/layout_error"), 1u);
    EXPECT_TRUE(retained_topics.count("/vision/field_layout_name") == 1);
    EXPECT_TRUE(retained_topics.count("/vision/field_layout_version") == 1);
    EXPECT_TRUE(retained_topics.count("/vision/field_layout_hash") == 1);
    EXPECT_EQ(received_layout_name, "2026-rebuilt-welded");
    EXPECT_EQ(received_layout_version, "2026.1");
    EXPECT_EQ(received_layout_hash, "0123456789abcdef");
  }

  // 2. Verify RTT gate blocks unsynced pose publishing before clock sync!
  FrameResult fr;
  fr.camera_name = "front left";  // Space sanitized to front_left
  fr.capture_time_ns = steady_now_ns();
  fr.success = true;
  fr.pose.valid = true;
  fr.pose.pose_3d = Pose3d{3.25, 4.10, 0.02, 1.0, 0.0, 0.0, 0.0};
  fr.pose.pose_2d = Pose2d{3.25, 4.10, 0.0};
  fr.pose.x_std_m = 0.04;
  fr.pose.y_std_m = 0.05;
  fr.pose.yaw_std_rad = 0.02;
  fr.pose.tag_count = 2;
  CameraTelemetry st;
  st.healthy = true;
  st.fps = 60.0;
  st.latency_ms = 1.2;

  fr.pose_trust = "multi_tag";
  adapter.PublishFrame(fr, st);
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  EXPECT_FALSE(got_pose3d.load());  // Gated until RTT sync completes!
  EXPECT_FALSE(adapter.publishing_active());

  // 3. Release RTT reply -> clock_synced() becomes true!
  allow_rtt_reply.store(true);
  for (int i = 0; i < 60 && !adapter.clock_synced(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(adapter.clock_synced());
  EXPECT_NE(adapter.server_time_offset_us(), 0);
  EXPECT_NEAR(static_cast<double>(adapter.server_time_offset_us()),
              static_cast<double>(kServerClockOffsetUs), 2000.0);

  // 4. Verify inbound struct:Rotation2d populated GyroHistory + ImuPriorAt!
  // Trigger a fresh Rotation2d frame after RTT sync so the sample is within
  // GyroHistory's 200 ms staleness window even on slow CI runners.
  send_gyro_update.store(true);
  std::optional<gpu_apriltags::ImuPrior> prior;
  for (int i = 0; i < 40 && !prior.has_value(); ++i) {
    prior = adapter.ImuPriorAt(steady_now_ns());
    if (!prior) std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(prior.has_value());
  EXPECT_NEAR(prior->yaw_rad, 1.25, 1e-6);

  // 5. Publish frame + duplicate fused poses -> verify sanitized topic, no JSON,
  //    and fused dedup!
  fr.pose_trust = "multi_tag";
  adapter.PublishFrame(fr, st);
  EXPECT_TRUE(adapter.publishing_active());

  const int64_t fused_ts = steady_now_ns();
  FusedPoseUpdate fused;
  fused.valid = true;
  fused.timestamp_ns = fused_ts;
  fused.pose_3d = Pose3d{3.30, 4.15, 0.0, 1.0, 0.0, 0.0, 0.0};
  fused.pose_2d = Pose2d{3.30, 4.15, 0.12};
  fused.x_std_m = 0.02;
  fused.y_std_m = 0.02;
  fused.yaw_std_rad = 0.01;
  fused.ambiguity = 0.05;
  fused.tag_count = 2;
  fused.tag_ids = {4, 7};
  fused.contributing_cameras = {"front-left", "front-right"};
  EXPECT_GE(adapter.connect_generation(), 1u);
  EXPECT_TRUE(adapter.PublishFusedPose(fused));
  EXPECT_FALSE(adapter.PublishFusedPose(fused));  // Duplicate pose skipped, heartbeat still advances!

  for (int i = 0;
       i < 60 && !(got_pose3d.load() && got_fused_pose3d.load() &&
                   got_fused_pose2d.load() && got_fused_cams.load());
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(60));

  ASSERT_TRUE(got_pose3d.load());
  ASSERT_TRUE(got_fused_pose3d.load());
  ASSERT_TRUE(got_fused_pose2d.load());
  ASSERT_TRUE(got_fused_cams.load());
  EXPECT_EQ(fused_pose3d_count.load(), 1);
  EXPECT_EQ(detections_json_count.load(), 0);  // Disabled by default!

  {
    std::lock_guard lk(srv_mu);
    EXPECT_DOUBLE_EQ(received_pose3d.x_m, 3.25);
    const int64_t expected_ts_us =
        (fr.capture_time_ns / 1000LL) + kServerClockOffsetUs;
    EXPECT_NEAR(static_cast<double>(received_pose3d_ts_us - expected_ts_us),
                0.0, 2000.0);
    EXPECT_EQ(received_tag_count, 2);
    EXPECT_EQ(received_pose_trust, "multi_tag");
    EXPECT_TRUE(last_front_left_has_target);
    EXPECT_DOUBLE_EQ(received_fused_pose3d.x_m, 3.30);
    EXPECT_DOUBLE_EQ(received_fused_pose2d.yaw_rad, 0.12);
    ASSERT_EQ(received_fused_cams.size(), 2u);

    ASSERT_TRUE(received_cam_obs.has_value());
    EXPECT_TRUE(received_cam_obs->valid);
    EXPECT_EQ(received_cam_obs->source, ObservationSource::kLive);
    EXPECT_DOUBLE_EQ(received_cam_obs->pose_x_m, 3.25);
    EXPECT_EQ(received_cam_obs->tag_count, 2);
    EXPECT_GE(cam_heartbeat_count, 1);
    EXPECT_GE(last_cam_heartbeat, 1);

    ASSERT_TRUE(received_fused_obs.has_value());
    EXPECT_TRUE(received_fused_obs->valid);
    EXPECT_EQ(received_fused_obs->source, ObservationSource::kLive);
    EXPECT_DOUBLE_EQ(received_fused_obs->pose_x_m, 3.30);
    EXPECT_DOUBLE_EQ(received_fused_obs->ambiguity, 0.05);
    EXPECT_EQ(received_fused_obs->tag_count, 2);
    EXPECT_EQ(received_fused_obs->tag_ids[0], 4);
    EXPECT_EQ(received_fused_obs->tag_ids[1], 7);
    EXPECT_EQ(fused_heartbeat_count, 2);
    EXPECT_EQ(last_fused_heartbeat, 2);
  }

  // 5b. High-ambiguity frame must publish has_target=false, valid=false observation, and suppress pose3d!
  const int count_before_amb = front_left_pose3d_count.load();
  FrameResult fr_amb = fr;
  fr_amb.capture_time_ns = steady_now_ns();
  fr_amb.pose.valid = true;
  fr_amb.pose.tag_count = 1;
  fr_amb.pose_trust = "high_ambiguity";
  adapter.PublishFrame(fr_amb, st);
  for (int i = 0; i < 40; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (!last_front_left_has_target &&
          received_pose_trust == "high_ambiguity" &&
          received_cam_obs.has_value() && !received_cam_obs->valid &&
          last_cam_heartbeat >= 2) {
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  {
    std::lock_guard lk(srv_mu);
    EXPECT_FALSE(last_front_left_has_target);
    EXPECT_EQ(received_pose_trust, "high_ambiguity");
    ASSERT_TRUE(received_cam_obs.has_value());
    EXPECT_FALSE(received_cam_obs->valid);
    EXPECT_GE(last_cam_heartbeat, 2);
  }
  EXPECT_EQ(front_left_pose3d_count.load(), count_before_amb);

  // 6. Unpublish camera sends NT4 unpublish messages!
  adapter.UnpublishCamera("front left");
  for (int i = 0; i < 40 && unpublish_count.load() == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_GT(unpublish_count.load(), 0);

  adapter.Stop();
  EXPECT_FALSE(adapter.publishing_active());
  EXPECT_FALSE(adapter.clock_synced());

  for (int i = 0; i < 40; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (unpublished_topics.count("/vision/demo") == 1 &&
          unpublished_topics.count("/vision/replay") == 1 &&
          unpublished_topics.count("/vision/source") == 1) {
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  {
    std::lock_guard lk(srv_mu);
    EXPECT_EQ(unpublished_topics.count("/vision/demo"), 1u);
    EXPECT_EQ(unpublished_topics.count("/vision/replay"), 1u);
    EXPECT_EQ(unpublished_topics.count("/vision/source"), 1u);
    EXPECT_EQ(unpublished_topics.count("/vision/healthy"), 0u);
    EXPECT_EQ(unpublished_topics.count("/vision/layout_error"), 0u);
    EXPECT_EQ(unpublished_topics.count("/vision/field_layout_name"), 0u);
    EXPECT_EQ(unpublished_topics.count("/vision/field_layout_version"), 0u);
    EXPECT_EQ(unpublished_topics.count("/vision/field_layout_hash"), 0u);
  }
}

TEST(Nt4AdapterTest, ConnectOncePreservesCoalescedWebSocketFrames) {
  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(listen_fd, 0);
  int one = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
            0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen),
            0);
  const uint16_t port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(listen_fd, 1), 0);
  MakeNonBlocking(listen_fd);

  std::atomic<bool> stop_server{false};
  std::thread server_thread([&]() {
    const int cfd = AcceptWithStop(listen_fd, stop_server);
    if (cfd < 0) return;

    std::string req;
    if (!RecvHttpHeaders(cfd, stop_server, req)) {
      ::close(cfd);
      return;
    }
    const auto kpos = req.find("Sec-WebSocket-Key: ");
    if (kpos == std::string::npos) {
      ::close(cfd);
      return;
    }
    const auto kend = req.find("\r\n", kpos);
    const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " +
        ComputeWebSocketAcceptKey(key) +
        "\r\n"
        "Sec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";

    nlohmann::json ann = nlohmann::json::array({{
        {"method", "announce"},
        {"params",
         {{"name", "/vision/gyro_rotation2d"},
          {"id", 43},
          {"type", "struct:Rotation2d"}}},
    }});
    const std::string ann_str = ann.dump();
    auto ann_ws = EncodeWsFrame(
        WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann_str.data()),
        ann_str.size(), false);

    Nt4BinaryFrame gyro_msg{43, 0, static_cast<int32_t>(Nt4TypeId::kRaw),
                            EncodeWpilibRotation2dStruct(1.25)};
    auto g_mp = EncodeNt4DataFrame(gyro_msg);
    auto g_ws =
        EncodeWsFrame(WsOpcode::kBinary, g_mp.data(), g_mp.size(), false);

    // Coalesce HTTP 101 upgrade headers + announce + Rotation2d frame into a
    // single TCP send() so ConnectOnce()'s recv() reads all of them together.
    std::vector<uint8_t> combined;
    combined.insert(combined.end(), resp.begin(), resp.end());
    combined.insert(combined.end(), ann_ws.begin(), ann_ws.end());
    combined.insert(combined.end(), g_ws.begin(), g_ws.end());
    ::send(cfd, combined.data(), combined.size(), 0);

    // Hold connection open without sending any more bytes so IoLoop must decode
    // the buffered initial_rx frames without waiting for another POLLIN wakeup.
    timeval tv{.tv_sec = 0, .tv_usec = 25000};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    uint8_t buf[1024];
    while (!stop_server.load()) {
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
        break;
      }
    }
    ::close(cfd);
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.use_imu_prior = true;
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  std::optional<gpu_apriltags::ImuPrior> prior;
  for (int i = 0; i < 40 && !prior.has_value(); ++i) {
    prior = adapter.ImuPriorAt(steady_now_ns());
    if (!prior) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(prior.has_value());
  EXPECT_NEAR(prior->yaw_rad, 1.25, 1e-6);
}

TEST(Nt4WireTest, RejectsOverflowWsFramesAndTruncatedMessagePackArrays) {
  // 1. WebSocket frame claiming payload length = 2^64 - 14 (0xFFFFFFFFFFFFFFF2)
  std::vector<uint8_t> overflow_ws = {0x82u, 0x7Fu, 0xFFu, 0xFFu, 0xFFu,
                                      0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xF2u,
                                      0x00u, 0x01u, 0x02u, 0x03u};
  WsFrame ws_out;
  EXPECT_FALSE(TryDecodeWsFrame(overflow_ws, ws_out));
  EXPECT_TRUE(overflow_ws.empty());

  // Just above kMaxWsPayloadBytes (16 MiB + 1)
  const uint64_t over_cap = kMaxWsPayloadBytes + 1;
  std::vector<uint8_t> over_cap_ws = {0x82u, 0x7Fu};
  for (int i = 7; i >= 0; --i) {
    over_cap_ws.push_back(static_cast<uint8_t>((over_cap >> (i * 8)) & 0xFFu));
  }
  EXPECT_FALSE(TryDecodeWsFrame(over_cap_ws, ws_out));

  // 2. Truncated MessagePack arrays claiming huge element counts (4-byte length)
  //    [topic_id=1, ts=0, type_id=20 (string[]), array32(0xFFFFFFFF), "a"]
  const std::vector<uint8_t> trunc_str_arr = {
      0x94u, 0x01u, 0x00u, 0x14u,
      0xDDu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xA1u, 'a'};
  std::vector<Nt4BinaryFrame> dfs;
  EXPECT_FALSE(DecodeNt4DataFrames(trunc_str_arr.data(), trunc_str_arr.size(),
                                   dfs));

  // Truncated string[] array32 claiming 2^31 elements in a 5-byte payload
  // ([0xdd, 0x80, 0x00, 0x00, 0x00] and with 1 trailing fixstr byte 0xa0 so
  // mutating `Has(n)` -> `Has(1)` at nt4_wire.cc:393 would attempt
  // sarr.reserve(2^31) and throw/crash instead of returning false).
  const std::vector<uint8_t> trunc_str_arr_2p31_hdr_only = {
      0x94u, 0x01u, 0x00u, 0x14u, 0xDDu, 0x80u, 0x00u, 0x00u, 0x00u};
  dfs.clear();
  EXPECT_FALSE(DecodeNt4DataFrames(trunc_str_arr_2p31_hdr_only.data(),
                                   trunc_str_arr_2p31_hdr_only.size(), dfs));

  const std::vector<uint8_t> trunc_str_arr_2p31 = {
      0x94u, 0x01u, 0x00u, 0x14u, 0xDDu, 0x80u, 0x00u, 0x00u, 0x00u, 0xA0u};
  dfs.clear();
  EXPECT_FALSE(DecodeNt4DataFrames(trunc_str_arr_2p31.data(),
                                   trunc_str_arr_2p31.size(), dfs));

  // Truncated string[] array32 claiming 0xFFFFFFFF elements (~137 GB for
  // std::string reserve) with trailing 1-byte empty fixstr 0xA0. Enforce a
  // 64 MiB single-allocation cap via global operator new so mutating `Has(n)`
  // -> `Has(1)` fails deterministically even on hosts with swap overcommit.
  constexpr size_t kAllocCapBytes = 64ULL * 1024ULL * 1024ULL;
  const std::vector<uint8_t> trunc_str_arr_max_u32 = {
      0x94u, 0x01u, 0x00u, 0x14u, 0xDDu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xA0u};
  {
    ScopedAllocCap cap(kAllocCapBytes);
    dfs.clear();
    EXPECT_FALSE(DecodeNt4DataFrames(trunc_str_arr_max_u32.data(),
                                     trunc_str_arr_max_u32.size(), dfs));
#if !defined(VISION_TEST_UNDER_SANITIZER)
    EXPECT_LE(g_test_alloc_peak_bytes, 1024ULL * 1024ULL);
#endif
  }

  // Truncated double array32(0x7FFFFFFF)
  const std::vector<uint8_t> trunc_dbl_arr = {
      0x94u, 0x01u, 0x00u, 0x11u,
      0xDDu, 0x7Fu, 0xFFu, 0xFFu, 0xFFu, 0xCBu, 0x00u, 0x00u,
      0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u};
  {
    ScopedAllocCap cap(kAllocCapBytes);
    dfs.clear();
    EXPECT_FALSE(DecodeNt4DataFrames(trunc_dbl_arr.data(), trunc_dbl_arr.size(),
                                     dfs));
#if !defined(VISION_TEST_UNDER_SANITIZER)
    EXPECT_LE(g_test_alloc_peak_bytes, 1024ULL * 1024ULL);
#endif
  }

  // Truncated bin32(0xFFFFFFFF)
  const std::vector<uint8_t> trunc_bin = {
      0x94u, 0x01u, 0x00u, 0x05u,
      0xC6u, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0x01u, 0x02u};
  dfs.clear();
  EXPECT_FALSE(DecodeNt4DataFrames(trunc_bin.data(), trunc_bin.size(), dfs));

  // 3. Masked WebSocket frame where off == 14 and plen == UINT64_MAX - 10
  //    (0xFFFFFFFFFFFFFFF5): in unguarded uint64_t arithmetic, off + plen wraps
  //    to 4 < buf.size() (16 bytes). Must fail closed and clear buffer.
  static_assert(std::numeric_limits<uint64_t>::max() - 10ULL ==
                0xFFFFFFFFFFFFFFF5ULL);
  std::vector<uint8_t> masked_wrap_ws = {
      0x82u, 0xFFu,                                      // FIN+Binary, masked, len127
      0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xFFu, 0xF5u,  // UINT64_MAX - 10
      0x11u, 0x22u, 0x33u, 0x44u,                        // 4-byte masking key (off=14)
      0xAAu, 0xBBu,                                      // buf.size() == 16 > 4
  };
  EXPECT_FALSE(TryDecodeWsFrame(masked_wrap_ws, ws_out));
  EXPECT_TRUE(masked_wrap_ws.empty());

  // 4. MpReader::Has(n) boundary: direct 2-byte buffer check AND
  //    DecodeNt4DataFrames check where Has(3) on 2 remaining bytes MUST fail
  //    (mutating Has(size_t n) to Has(1) fails both!).
  const uint8_t two_bytes[2] = {0x93u, 0x01u};
  MpReader mp_reader{two_bytes, sizeof(two_bytes), 0};
  EXPECT_TRUE(mp_reader.Has(1));
  EXPECT_TRUE(mp_reader.Has(2));
  EXPECT_FALSE(mp_reader.Has(3));
  const std::array<uint8_t, 2> buf = {0x93u, 0x01u};
  EXPECT_FALSE(MpReader(buf.data(), buf.size()).Has(3));

  const std::vector<uint8_t> fixstr3_two_bytes = {
      0x94u, 0x01u, 0x00u, 0x04u, 0xA3u, 'a', 'b'};
  dfs.clear();
  EXPECT_FALSE(DecodeNt4DataFrames(fixstr3_two_bytes.data(),
                                   fixstr3_two_bytes.size(), dfs));

  const std::vector<uint8_t> bin3_two_bytes = {
      0x94u, 0x01u, 0x00u, 0x05u, 0xC4u, 0x03u, 0x01u, 0x02u};
  dfs.clear();
  EXPECT_FALSE(DecodeNt4DataFrames(bin3_two_bytes.data(),
                                   bin3_two_bytes.size(), dfs));

  //    fixarray(n = 3) precedes only 2 items
  //    [topic_id=1, ts=0, type_id=18 (int[]), fixarray(3)=0x93, 0x01, 0x02]
  const std::vector<uint8_t> fixarray3_two_items = {
      0x94u, 0x01u, 0x00u, 0x12u, 0x93u, 0x01u, 0x02u};
  dfs.clear();
  EXPECT_FALSE(DecodeNt4DataFrames(fixarray3_two_items.data(),
                                   fixarray3_two_items.size(), dfs));

  //    fixarray(3) followed by only 2 float64 items (16 bytes > 3, so Has(3)
  //    passes, element 3 ReadDouble must still fail cleanly).
  const std::vector<uint8_t> fixarray3_two_doubles = {
      0x94u, 0x01u, 0x00u, 0x11u, 0x93u,
      0xCBu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u,
      0xCBu, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u};
  dfs.clear();
  EXPECT_FALSE(DecodeNt4DataFrames(fixarray3_two_doubles.data(),
                                   fixarray3_two_doubles.size(), dfs));
}

TEST(Nt4WireTest, PropertyAndFuzzTestsWsAndMessagePack) {
  std::mt19937_64 rng(0x51F2026DCAFE1234ULL);

  // 1. Property test: arbitrary valid WsFrame encode/decode round-trip (masked
  //    and unmasked, covering len <= 125, len == 126..65535, and split chunks).
  const std::vector<size_t> lengths = {0, 1, 125, 126, 127, 255, 1024, 70000};
  for (size_t len : lengths) {
    for (bool masked : {false, true}) {
      std::vector<uint8_t> payload(len);
      for (size_t i = 0; i < len; ++i) {
        payload[i] = static_cast<uint8_t>(rng() & 0xFFu);
      }
      const WsOpcode op = (len % 2 == 0) ? WsOpcode::kBinary : WsOpcode::kText;
      auto wire = EncodeWsFrame(op, payload.data(), payload.size(), masked);

      // Feed in random chunks to verify incremental framing robustness.
      std::vector<uint8_t> stream_buf;
      WsFrame decoded;
      bool got = false;
      size_t off = 0;
      while (off < wire.size()) {
        const size_t step =
            std::min(wire.size() - off, static_cast<size_t>(1 + (rng() % 512)));
        stream_buf.insert(stream_buf.end(), wire.begin() + off,
                          wire.begin() + off + step);
        off += step;
        if (TryDecodeWsFrame(stream_buf, decoded)) {
          got = true;
          break;
        }
      }
      ASSERT_TRUE(got);
      EXPECT_TRUE(stream_buf.empty());
      EXPECT_EQ(decoded.opcode, op);
      EXPECT_EQ(decoded.payload, payload);
    }
  }

  // 2. Property test: valid Nt4BinaryFrame round-trips across all value types
  //    with full structural equality (topic_id, timestamp_us, type_id, value).
  const std::vector<Nt4BinaryFrame> seed_frames = {
      {1, 1000LL, static_cast<int32_t>(Nt4TypeId::kBoolean), true},
      {2, -42LL, static_cast<int32_t>(Nt4TypeId::kDouble), 3.1415926535},
      {3, 9876543210LL, static_cast<int32_t>(Nt4TypeId::kInt), -123456789LL},
      {4, 0LL, static_cast<int32_t>(Nt4TypeId::kFloat), 2.5f},
      {5, 123LL, static_cast<int32_t>(Nt4TypeId::kString), std::string("hello-nt4")},
      {6, 456LL, static_cast<int32_t>(Nt4TypeId::kRaw),
       std::vector<uint8_t>{0x01u, 0x02u, 0xFEu, 0xFFu}},
      {7, 789LL, static_cast<int32_t>(Nt4TypeId::kDoubleArray),
       std::vector<double>{0.1, 0.2, 0.3}},
      {8, 1011LL, static_cast<int32_t>(Nt4TypeId::kIntArray),
       std::vector<int64_t>{10, -20, 300000}},
      {9, 1213LL, static_cast<int32_t>(Nt4TypeId::kStringArray),
       std::vector<std::string>{"camA", "camB"}},
  };
  auto assert_frames_equal = [](const Nt4BinaryFrame& a,
                                const Nt4BinaryFrame& b) {
    EXPECT_EQ(a.topic_id, b.topic_id);
    EXPECT_EQ(a.timestamp_us, b.timestamp_us);
    EXPECT_EQ(a.type_id, b.type_id);
    ASSERT_EQ(a.value.index(), b.value.index());
    if (std::holds_alternative<bool>(a.value)) {
      EXPECT_EQ(std::get<bool>(a.value), std::get<bool>(b.value));
    } else if (std::holds_alternative<double>(a.value)) {
      EXPECT_DOUBLE_EQ(std::get<double>(a.value), std::get<double>(b.value));
    } else if (std::holds_alternative<int64_t>(a.value)) {
      EXPECT_EQ(std::get<int64_t>(a.value), std::get<int64_t>(b.value));
    } else if (std::holds_alternative<float>(a.value)) {
      EXPECT_FLOAT_EQ(std::get<float>(a.value), std::get<float>(b.value));
    } else if (std::holds_alternative<std::string>(a.value)) {
      EXPECT_EQ(std::get<std::string>(a.value), std::get<std::string>(b.value));
    } else if (std::holds_alternative<std::vector<uint8_t>>(a.value)) {
      EXPECT_EQ(std::get<std::vector<uint8_t>>(a.value),
                std::get<std::vector<uint8_t>>(b.value));
    } else if (std::holds_alternative<std::vector<double>>(a.value)) {
      EXPECT_EQ(std::get<std::vector<double>>(a.value),
                std::get<std::vector<double>>(b.value));
    } else if (std::holds_alternative<std::vector<int64_t>>(a.value)) {
      EXPECT_EQ(std::get<std::vector<int64_t>>(a.value),
                std::get<std::vector<int64_t>>(b.value));
    } else if (std::holds_alternative<std::vector<std::string>>(a.value)) {
      EXPECT_EQ(std::get<std::vector<std::string>>(a.value),
                std::get<std::vector<std::string>>(b.value));
    }
  };
  std::vector<uint8_t> valid_mp;
  std::vector<size_t> mp_frame_ends;
  for (const auto& f : seed_frames) {
    const auto enc = EncodeNt4DataFrame(f);
    valid_mp.insert(valid_mp.end(), enc.begin(), enc.end());
    mp_frame_ends.push_back(valid_mp.size());
  }
  {
    std::vector<Nt4BinaryFrame> out;
    ASSERT_TRUE(DecodeNt4DataFrames(valid_mp.data(), valid_mp.size(), out));
    ASSERT_EQ(out.size(), seed_frames.size());
    for (size_t i = 0; i < seed_frames.size(); ++i) {
      assert_frames_equal(out[i], seed_frames[i]);
    }
  }

  // 2b. Explicit WS length code 127 (0x7f unmasked & 0xff masked) overflow
  //     boundaries: plen >= UINT64_MAX - 14 and kMaxWsPayloadBytes + 1 must
  //     fail closed and clear the buffer, while kMaxWsPayloadBytes waits cleanly.
  const std::vector<uint64_t> overflow_lens = {
      std::numeric_limits<uint64_t>::max(),
      std::numeric_limits<uint64_t>::max() - 1ULL,
      std::numeric_limits<uint64_t>::max() - 10ULL,
      std::numeric_limits<uint64_t>::max() - 14ULL,
      kMaxWsPayloadBytes + 1ULL,
  };
  for (uint64_t plen : overflow_lens) {
    for (bool masked : {false, true}) {
      std::vector<uint8_t> buf = {0x82u, static_cast<uint8_t>((masked ? 0x80u : 0x00u) | 127u)};
      for (int i = 7; i >= 0; --i) {
        buf.push_back(static_cast<uint8_t>((plen >> (i * 8)) & 0xFFu));
      }
      if (masked) {
        buf.insert(buf.end(), {0x11u, 0x22u, 0x33u, 0x44u});
      }
      buf.insert(buf.end(), {0xAAu, 0xBBu, 0xCCu, 0xDDu});
      WsFrame ws_out;
      EXPECT_FALSE(TryDecodeWsFrame(buf, ws_out));
      EXPECT_TRUE(buf.empty());
    }
  }
  {
    std::vector<uint8_t> at_cap = {0x82u, 0x7Fu};
    for (int i = 7; i >= 0; --i) {
      at_cap.push_back(
          static_cast<uint8_t>((kMaxWsPayloadBytes >> (i * 8)) & 0xFFu));
    }
    at_cap.push_back(0x01u);
    const size_t orig_sz = at_cap.size();
    WsFrame ws_out;
    EXPECT_FALSE(TryDecodeWsFrame(at_cap, ws_out));
    EXPECT_EQ(at_cap.size(), orig_sz);
  }

  // 3. Deterministic randomized fuzzing: 600 mutated/truncated/malformed inputs
  //    for TryDecodeWsFrame and DecodeNt4DataFrames asserting structural
  //    invariants (not merely "didn't crash").
  const auto valid_ws =
      EncodeWsFrame(WsOpcode::kBinary, valid_mp.data(), valid_mp.size(), true);
  for (int iter = 0; iter < 600; ++iter) {
    std::vector<uint8_t> fuzz_ws;
    std::vector<uint8_t> fuzz_mp;
    if (iter % 3 == 0) {
      // Pure random bytes
      const size_t n = static_cast<size_t>(rng() % 256);
      fuzz_ws.resize(n);
      fuzz_mp.resize(n);
      for (size_t i = 0; i < n; ++i) {
        fuzz_ws[i] = static_cast<uint8_t>(rng() & 0xFFu);
        fuzz_mp[i] = static_cast<uint8_t>(rng() & 0xFFu);
      }
      const size_t orig_ws_sz = fuzz_ws.size();
      WsFrame ws_out;
      if (TryDecodeWsFrame(fuzz_ws, ws_out)) {
        EXPECT_LE(ws_out.payload.size(), kMaxWsPayloadBytes);
        EXPECT_LE(fuzz_ws.size(), orig_ws_sz - 2 - ws_out.payload.size());
      } else {
        EXPECT_TRUE(fuzz_ws.empty() || fuzz_ws.size() == orig_ws_sz);
      }
      std::vector<Nt4BinaryFrame> mp_out;
      if (DecodeNt4DataFrames(fuzz_mp.data(), fuzz_mp.size(), mp_out)) {
        if (fuzz_mp.empty()) {
          EXPECT_TRUE(mp_out.empty());
        } else {
          EXPECT_FALSE(mp_out.empty());
        }
      }
    } else if (iter % 3 == 1) {
      // Truncated prefix of valid frame: WS must leave buffer untouched and
      // succeed once the remaining suffix is appended; MP must fail unless on
      // an exact frame boundary.
      const size_t ws_cut =
          valid_ws.empty() ? 0 : static_cast<size_t>(rng() % valid_ws.size());
      const size_t mp_cut =
          valid_mp.empty() ? 0 : static_cast<size_t>(rng() % valid_mp.size());
      fuzz_ws.assign(valid_ws.begin(), valid_ws.begin() + ws_cut);
      fuzz_mp.assign(valid_mp.begin(), valid_mp.begin() + mp_cut);

      WsFrame ws_out;
      EXPECT_FALSE(TryDecodeWsFrame(fuzz_ws, ws_out));
      EXPECT_EQ(fuzz_ws.size(), ws_cut);
      fuzz_ws.insert(fuzz_ws.end(), valid_ws.begin() + ws_cut, valid_ws.end());
      ASSERT_TRUE(TryDecodeWsFrame(fuzz_ws, ws_out));
      EXPECT_TRUE(fuzz_ws.empty());
      EXPECT_EQ(ws_out.payload, valid_mp);

      std::vector<Nt4BinaryFrame> mp_out;
      const bool on_boundary =
          (mp_cut == 0) ||
          (std::find(mp_frame_ends.begin(), mp_frame_ends.end(), mp_cut) !=
           mp_frame_ends.end());
      const bool mp_ok =
          DecodeNt4DataFrames(fuzz_mp.data(), fuzz_mp.size(), mp_out);
      EXPECT_EQ(mp_ok, on_boundary);
      if (mp_ok) {
        ASSERT_LE(mp_out.size(), seed_frames.size());
        for (size_t k = 0; k < mp_out.size(); ++k) {
          assert_frames_equal(mp_out[k], seed_frames[k]);
        }
      }
    } else {
      // Bit-flipped valid frame
      fuzz_ws = valid_ws;
      fuzz_mp = valid_mp;
      const int flips = 1 + static_cast<int>(rng() % 5);
      for (int k = 0; k < flips; ++k) {
        if (!fuzz_ws.empty()) {
          fuzz_ws[rng() % fuzz_ws.size()] ^=
              static_cast<uint8_t>(1u << (rng() % 8));
        }
        if (!fuzz_mp.empty()) {
          fuzz_mp[rng() % fuzz_mp.size()] ^=
              static_cast<uint8_t>(1u << (rng() % 8));
        }
      }
      const size_t orig_ws_sz = fuzz_ws.size();
      WsFrame ws_out;
      if (TryDecodeWsFrame(fuzz_ws, ws_out)) {
        EXPECT_LE(ws_out.payload.size(), kMaxWsPayloadBytes);
        EXPECT_LE(fuzz_ws.size(), orig_ws_sz - 2 - ws_out.payload.size());
      } else {
        EXPECT_TRUE(fuzz_ws.empty() || fuzz_ws.size() == orig_ws_sz);
      }
      std::vector<Nt4BinaryFrame> mp_out;
      (void)DecodeNt4DataFrames(fuzz_mp.data(), fuzz_mp.size(), mp_out);
    }
  }
}

TEST(Nt4AdapterTest, RttGateRequiresFiveSampleMedian) {
  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(listen_fd, 0);
  int one = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
            0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen),
            0);
  const uint16_t port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(listen_fd, 1), 0);
  MakeNonBlocking(listen_fd);

  std::atomic<bool> stop_server{false};
  std::atomic<int> max_replies_allowed{4};
  std::atomic<int> replies_sent{0};

  std::thread server_thread([&]() {
    const int cfd = AcceptWithStop(listen_fd, stop_server);
    if (cfd < 0) return;
    std::string req;
    if (!RecvHttpHeaders(cfd, stop_server, req)) {
      ::close(cfd);
      return;
    }
    const auto kpos = req.find("Sec-WebSocket-Key: ");
    const auto kend = req.find("\r\n", kpos);
    const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " +
        ComputeWebSocketAcceptKey(key) +
        "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
    ::send(cfd, resp.data(), resp.size(), 0);

    std::vector<uint8_t> rx;
    std::vector<int64_t> pending_pings;
    timeval tv{.tv_sec = 0, .tv_usec = 20000};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    while (!stop_server.load()) {
      while (!pending_pings.empty() &&
             replies_sent.load() < max_replies_allowed.load()) {
        const int64_t tx_us = pending_pings.front();
        pending_pings.erase(pending_pings.begin());
        const int64_t srv_ts = steady_now_ns() / 1000LL + 75'000LL;
        Nt4BinaryFrame rtt_reply{-1, srv_ts,
                                 static_cast<int32_t>(Nt4TypeId::kInt), tx_us};
        auto rmp = EncodeNt4DataFrame(rtt_reply);
        auto rws =
            EncodeWsFrame(WsOpcode::kBinary, rmp.data(), rmp.size(), false);
        ::send(cfd, rws.data(), rws.size(), 0);
        replies_sent.fetch_add(1);
      }
      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      WsFrame f;
      while (TryDecodeWsFrame(rx, f)) {
        if (f.opcode == WsOpcode::kBinary) {
          std::vector<Nt4BinaryFrame> dfs;
          if (DecodeNt4DataFrames(f.payload.data(), f.payload.size(), dfs)) {
            for (const auto& df : dfs) {
              if (df.topic_id == -1 && std::holds_alternative<int64_t>(df.value)) {
                pending_pings.push_back(std::get<int64_t>(df.value));
              }
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  // Wait until 4 RTT replies have been delivered; clock_synced() MUST still be false!
  for (int i = 0; i < 60 && replies_sent.load() < 4; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_EQ(replies_sent.load(), 4);
  std::this_thread::sleep_for(std::chrono::milliseconds(40));
  EXPECT_FALSE(adapter.clock_synced());

  // Allow the 5th RTT reply -> clock_synced() settles rapidly!
  max_replies_allowed.store(5);
  for (int i = 0; i < 40 && !adapter.clock_synced(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_TRUE(adapter.clock_synced());
  EXPECT_NEAR(static_cast<double>(adapter.server_time_offset_us()), 75000.0,
              2000.0);
}

TEST(Nt4AdapterTest,
     InvalidFusedTickNeverLandsAheadOfReacquiredCaptureAndRespectsHeartbeatFlag) {
  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(listen_fd, 0);
  int one = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
            0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen),
            0);
  const uint16_t port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(listen_fd, 1), 0);
  MakeNonBlocking(listen_fd);

  std::atomic<bool> stop_server{false};
  std::mutex srv_mu;
  std::vector<std::pair<int64_t, VisionObservationWire>> obs_frames;
  std::vector<int64_t> hb_values;

  std::thread server_thread([&]() {
    const int cfd = AcceptWithStop(listen_fd, stop_server);
    if (cfd < 0) return;
    std::string req;
    if (!RecvHttpHeaders(cfd, stop_server, req)) {
      ::close(cfd);
      return;
    }
    const auto kpos = req.find("Sec-WebSocket-Key: ");
    const auto kend = req.find("\r\n", kpos);
    const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " +
        ComputeWebSocketAcceptKey(key) +
        "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
    ::send(cfd, resp.data(), resp.size(), 0);

    std::unordered_map<int32_t, std::string> pubuid_to_name;
    std::vector<uint8_t> rx;
    timeval tv{.tv_sec = 0, .tv_usec = 20000};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    while (!stop_server.load()) {
      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      WsFrame f;
      while (TryDecodeWsFrame(rx, f)) {
        if (f.opcode == WsOpcode::kText) {
          auto j = nlohmann::json::parse(f.payload.begin(), f.payload.end());
          for (const auto& m : j) {
            if (m.value("method", "") == "publish") {
              const auto& p = m["params"];
              pubuid_to_name[p["pubuid"].get<int32_t>()] =
                  p["name"].get<std::string>();
            }
          }
        } else if (f.opcode == WsOpcode::kBinary) {
          std::vector<Nt4BinaryFrame> dfs;
          if (!DecodeNt4DataFrames(f.payload.data(), f.payload.size(), dfs)) {
            continue;
          }
          for (const auto& df : dfs) {
            if (df.topic_id == -1 && std::holds_alternative<int64_t>(df.value)) {
              const int64_t tx_us = std::get<int64_t>(df.value);
              auto rmp = EncodeNt4DataFrame(Nt4BinaryFrame{
                  -1, tx_us, static_cast<int32_t>(Nt4TypeId::kInt), tx_us});
              auto rws = EncodeWsFrame(WsOpcode::kBinary, rmp.data(), rmp.size(),
                                       false);
              ::send(cfd, rws.data(), rws.size(), 0);
              continue;
            }
            auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
            if (it == pubuid_to_name.end()) continue;
            std::lock_guard lk(srv_mu);
            if (it->second == "/vision/fused/observation" &&
                std::holds_alternative<std::vector<uint8_t>>(df.value)) {
              const auto& raw = std::get<std::vector<uint8_t>>(df.value);
              if (auto dec =
                      DecodeWpilibVisionObservationStruct(raw.data(), raw.size())) {
                obs_frames.emplace_back(df.timestamp_us, *dec);
              }
            } else if (it->second == "/vision/heartbeat" &&
                       std::holds_alternative<int64_t>(df.value)) {
              hb_values.push_back(std::get<int64_t>(df.value));
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  std::atomic<int64_t> fake_now_ns{10'000'000'000LL};  // 10.000 s
  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.clock_fn = [&]() { return fake_now_ns.load(std::memory_order_relaxed); };
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  for (int i = 0; i < 100 && !adapter.clock_synced(); ++i) {
    fake_now_ns.fetch_add(20'000'000LL, std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(adapter.clock_synced());

  // 1. Invalid tick at now = T with no capture yet (timestamp_ns = 0) and
  //    advance_heartbeat = false (e.g. wedged camera) must NOT advance heartbeat
  //    and must stamp wire_ts safely behind T so an in-flight capture at
  //    T - 15 ms is strictly newer!
  const int64_t t_now = fake_now_ns.load(std::memory_order_relaxed);
  FusedPoseUpdate invalid_up;
  invalid_up.valid = false;
  invalid_up.timestamp_ns = 0;
  invalid_up.advance_heartbeat = false;
  adapter.PublishFusedPose(invalid_up);

  // 2. Reacquired valid frame captured 15 ms BEFORE t_now finishes 5 ms later.
  fake_now_ns.store(t_now + 5'000'000LL, std::memory_order_relaxed);
  FusedPoseUpdate valid_up;
  valid_up.valid = true;
  valid_up.timestamp_ns = t_now - 15'000'000LL;
  valid_up.pose_3d = Pose3d{3.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0};
  valid_up.pose_2d = Pose2d{3.0, 2.0, 0.0};
  valid_up.x_std_m = 0.03;
  valid_up.y_std_m = 0.04;
  valid_up.yaw_std_rad = 0.02;
  valid_up.tag_count = 2;
  valid_up.advance_heartbeat = true;
  adapter.PublishFusedPose(valid_up);

  // 3. Subsequent wedged tick (advance_heartbeat = false) must NOT increment hb.
  fake_now_ns.fetch_add(30'000'000LL, std::memory_order_relaxed);
  FusedPoseUpdate wedged_dup = valid_up;
  wedged_dup.advance_heartbeat = false;
  adapter.PublishFusedPose(wedged_dup);

  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (obs_frames.size() >= 2u && hb_values.size() >= 1u) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  std::lock_guard lk(srv_mu);
  ASSERT_EQ(obs_frames.size(), 2u);
  EXPECT_FALSE(obs_frames[0].second.valid);
  EXPECT_TRUE(obs_frames[1].second.valid);
  // Real ntcore monotonicity: valid reacquired observation's wire timestamp
  // MUST be >= the preceding invalid tick's wire timestamp!
  EXPECT_GE(obs_frames[1].first, obs_frames[0].first);
  // Exact capture timestamp preserved inside struct:VisionObservation!
  EXPECT_EQ(obs_frames[1].second.capture_time_us,
            (valid_up.timestamp_ns / 1000LL) + adapter.server_time_offset_us());
  // Only the single tick with advance_heartbeat=true incremented /vision/heartbeat!
  ASSERT_EQ(hb_values.size(), 1u);
  EXPECT_EQ(hb_values[0], 1);
}

bool CreateLoopbackListener(int& listen_fd, uint16_t& port) {
  listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd < 0) return false;
  int one = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(listen_fd);
    listen_fd = -1;
    return false;
  }
  socklen_t alen = sizeof(addr);
  if (::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) {
    ::close(listen_fd);
    listen_fd = -1;
    return false;
  }
  port = ntohs(addr.sin_port);
  if (::listen(listen_fd, 4) != 0) {
    ::close(listen_fd);
    listen_fd = -1;
    return false;
  }
  MakeNonBlocking(listen_fd);
  return true;
}

int AcceptAndUpgradeWs(int listen_fd, const std::atomic<bool>& stop) {
  const int cfd = AcceptWithStop(listen_fd, stop);
  if (cfd < 0) return -1;
  std::string req;
  if (!RecvHttpHeaders(cfd, stop, req)) {
    ::close(cfd);
    return -1;
  }
  const auto kpos = req.find("Sec-WebSocket-Key: ");
  if (kpos == std::string::npos) {
    ::close(cfd);
    return -1;
  }
  const auto kend = req.find("\r\n", kpos);
  const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
  const std::string resp =
      "HTTP/1.1 101 Switching Protocols\r\n"
      "Upgrade: websocket\r\n"
      "Connection: Upgrade\r\n"
      "Sec-WebSocket-Accept: " +
      ComputeWebSocketAcceptKey(key) +
      "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
  ::send(cfd, resp.data(), resp.size(), 0);
  timeval tv{.tv_sec = 0, .tv_usec = 15000};
  ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  return cfd;
}

TEST(Nt4AdapterTest,
     BackwardSteppingFusedTimestampClampsWireTimestampPreservingCaptureTs) {
  int listen_fd = -1;
  uint16_t port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

  constexpr int64_t kServerOffsetUs = 50'000LL;
  std::atomic<int64_t> fake_now_ns{10'000'000'000LL};
  std::atomic<bool> stop_server{false};
  std::mutex srv_mu;
  std::vector<std::pair<int64_t, VisionObservationWire>> obs_frames;
  std::vector<std::pair<int64_t, int64_t>> ts_frames;
  std::vector<int64_t> pose3d_wire_ts;
  std::vector<bool> disagree_alert_frames;

  std::thread server_thread([&]() {
    const int cfd = AcceptAndUpgradeWs(listen_fd, stop_server);
    if (cfd < 0) return;

    std::unordered_map<int32_t, std::string> pubuid_to_name;
    std::vector<uint8_t> rx;
    while (!stop_server.load()) {
      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      WsFrame f;
      while (TryDecodeWsFrame(rx, f)) {
        if (f.opcode == WsOpcode::kText) {
          auto j = nlohmann::json::parse(f.payload.begin(), f.payload.end());
          for (const auto& m : j) {
            if (m.value("method", "") == "publish") {
              const auto& p = m["params"];
              pubuid_to_name[p["pubuid"].get<int32_t>()] =
                  p["name"].get<std::string>();
            }
          }
        } else if (f.opcode == WsOpcode::kBinary) {
          std::vector<Nt4BinaryFrame> dfs;
          if (!DecodeNt4DataFrames(f.payload.data(), f.payload.size(), dfs)) {
            continue;
          }
          for (const auto& df : dfs) {
            if (df.topic_id == -1 && std::holds_alternative<int64_t>(df.value)) {
              const int64_t tx_us = std::get<int64_t>(df.value);
              const int64_t srv_us =
                  (fake_now_ns.load(std::memory_order_relaxed) / 1000LL) +
                  kServerOffsetUs;
              auto rmp = EncodeNt4DataFrame(Nt4BinaryFrame{
                  -1, srv_us, static_cast<int32_t>(Nt4TypeId::kInt), tx_us});
              auto rws =
                  EncodeWsFrame(WsOpcode::kBinary, rmp.data(), rmp.size(), false);
              ::send(cfd, rws.data(), rws.size(), 0);
              continue;
            }
            auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
            if (it == pubuid_to_name.end()) continue;
            std::lock_guard lk(srv_mu);
            if (it->second == "/vision/fused/observation" &&
                std::holds_alternative<std::vector<uint8_t>>(df.value)) {
              const auto& raw = std::get<std::vector<uint8_t>>(df.value);
              if (auto dec =
                      DecodeWpilibVisionObservationStruct(raw.data(), raw.size())) {
                obs_frames.emplace_back(df.timestamp_us, *dec);
              }
            } else if (it->second == "/vision/fused/timestamp_us" &&
                       std::holds_alternative<int64_t>(df.value)) {
              ts_frames.emplace_back(df.timestamp_us,
                                     std::get<int64_t>(df.value));
            } else if (it->second == "/vision/fused/pose3d") {
              pose3d_wire_ts.push_back(df.timestamp_us);
            } else if (it->second == "/vision/fused/disagreement_alert" &&
                       std::holds_alternative<bool>(df.value)) {
              disagree_alert_frames.push_back(std::get<bool>(df.value));
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.clock_fn = [&]() { return fake_now_ns.load(std::memory_order_relaxed); };
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  for (int i = 0; i < 100 && !adapter.clock_synced(); ++i) {
    fake_now_ns.fetch_add(20'000'000LL, std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(adapter.clock_synced());
  EXPECT_EQ(adapter.server_time_offset_us(), kServerOffsetUs);

  auto make_valid_fused = [](int64_t ts_ns, double x_m) {
    FusedPoseUpdate up;
    up.valid = true;
    up.timestamp_ns = ts_ns;
    up.pose_3d = Pose3d{x_m, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    up.pose_2d = Pose2d{x_m, 2.0, 0.0};
    up.x_std_m = 0.03;
    up.y_std_m = 0.04;
    up.yaw_std_rad = 0.02;
    up.tag_count = 2;
    return up;
  };

  // 1. Valid fused frame at t2.
  const int64_t t2_ns = fake_now_ns.load(std::memory_order_relaxed) + 100'000'000LL;
  const int64_t cap2_srv_us = (t2_ns / 1000LL) + kServerOffsetUs;
  adapter.PublishFusedPose(make_valid_fused(t2_ns, 3.1));

  // 2. Subsequent valid fused frame whose timestamp steps backward to t1 < t2:
  //    MUST be rejected so an older pose never publishes over a newer pose.
  const int64_t t1_ns = t2_ns - 15'000'000LL;
  adapter.PublishFusedPose(make_valid_fused(t1_ns, 3.2));

  // 3. Invalid tick after a valid tick (last_fused_wire_ts_us_ > 0, ts == 0).
  FusedPoseUpdate inv_zero;
  inv_zero.valid = false;
  inv_zero.timestamp_ns = 0;
  inv_zero.disagreement_alert = false;
  adapter.PublishFusedPose(inv_zero);

  // 4. Disagreement alert rising & falling transitions while staying invalid
  //    (!fused_valid && !last_fused_valid_): MUST NOT be dropped!
  FusedPoseUpdate inv_alert_on = inv_zero;
  inv_alert_on.disagreement_alert = true;
  inv_alert_on.max_disagreement_m = 0.65;
  adapter.PublishFusedPose(inv_alert_on);

  FusedPoseUpdate inv_alert_off = inv_zero;
  inv_alert_off.disagreement_alert = false;
  adapter.PublishFusedPose(inv_alert_off);

  // 5. Valid frame at t3 > t2, then invalid tick with backward timestamp < t3.
  const int64_t t3_ns = t2_ns + 20'000'000LL;
  const int64_t cap3_srv_us = (t3_ns / 1000LL) + kServerOffsetUs;
  adapter.PublishFusedPose(make_valid_fused(t3_ns, 3.3));
  FusedPoseUpdate inv_back;
  inv_back.valid = false;
  inv_back.timestamp_ns = t3_ns - 5'000'000LL;
  adapter.PublishFusedPose(inv_back);

  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (obs_frames.size() >= 6u && ts_frames.size() >= 6u &&
          pose3d_wire_ts.size() >= 2u && disagree_alert_frames.size() >= 6u) {
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }

  std::lock_guard lk(srv_mu);
  ASSERT_EQ(obs_frames.size(), 6u);
  ASSERT_EQ(ts_frames.size(), 6u);
  ASSERT_EQ(pose3d_wire_ts.size(), 2u);
  ASSERT_EQ(disagree_alert_frames.size(), 6u);

  // Frame 0: valid at t2 (backward valid frame t1 was rejected).
  EXPECT_EQ(obs_frames[0].first, cap2_srv_us);
  EXPECT_EQ(obs_frames[0].second.capture_time_us, cap2_srv_us);
  EXPECT_EQ(ts_frames[0].second, cap2_srv_us);
  EXPECT_FALSE(disagree_alert_frames[0]);

  // Frame 1: invalid tick after valid tick (timestamp_ns == 0).
  EXPECT_GE(obs_frames[1].first, obs_frames[0].first);
  EXPECT_FALSE(obs_frames[1].second.valid);
  EXPECT_EQ(obs_frames[1].second.capture_time_us, 0);
  EXPECT_EQ(ts_frames[1].second, obs_frames[1].first);
  EXPECT_FALSE(disagree_alert_frames[1]);

  // Frames 2-3: disagreement_alert rising (true) and falling (false) while
  // invalid.
  EXPECT_FALSE(obs_frames[2].second.valid);
  EXPECT_TRUE(disagree_alert_frames[2]);
  EXPECT_FALSE(obs_frames[3].second.valid);
  EXPECT_FALSE(disagree_alert_frames[3]);

  // Frame 4: valid frame at t3 > t2; Frame 5: invalid tick with backward ts.
  EXPECT_EQ(obs_frames[4].first, cap3_srv_us);
  EXPECT_EQ(obs_frames[4].second.capture_time_us, cap3_srv_us);
  EXPECT_GE(obs_frames[5].first, obs_frames[4].first);
  EXPECT_FALSE(obs_frames[5].second.valid);
  EXPECT_EQ(obs_frames[5].second.capture_time_us, 0);
}

TEST(Nt4AdapterTest, StageFaultedCameraPropagatesToGlobalHealthyAndLayoutError) {
  int listen_fd = -1;
  uint16_t port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

  std::atomic<int64_t> fake_now_ns{20'000'000'000LL};
  std::atomic<bool> stop_server{false};
  std::mutex srv_mu;
  bool latest_healthy{true};
  std::string latest_layout_error;
  int health_updates{0};
  std::map<std::string, bool> cam_healthy;
  std::map<std::string, VisionObservationWire> cam_obs;

  std::thread server_thread([&]() {
    const int cfd = AcceptAndUpgradeWs(listen_fd, stop_server);
    if (cfd < 0) return;

    std::unordered_map<int32_t, std::string> pubuid_to_name;
    std::vector<uint8_t> rx;
    while (!stop_server.load()) {
      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      WsFrame f;
      while (TryDecodeWsFrame(rx, f)) {
        if (f.opcode == WsOpcode::kText) {
          auto j = nlohmann::json::parse(f.payload.begin(), f.payload.end());
          for (const auto& m : j) {
            if (m.value("method", "") == "publish") {
              const auto& p = m["params"];
              pubuid_to_name[p["pubuid"].get<int32_t>()] =
                  p["name"].get<std::string>();
            }
          }
        } else if (f.opcode == WsOpcode::kBinary) {
          std::vector<Nt4BinaryFrame> dfs;
          if (!DecodeNt4DataFrames(f.payload.data(), f.payload.size(), dfs)) {
            continue;
          }
          for (const auto& df : dfs) {
            if (df.topic_id == -1 && std::holds_alternative<int64_t>(df.value)) {
              const int64_t tx_us = std::get<int64_t>(df.value);
              const int64_t srv_us =
                  fake_now_ns.load(std::memory_order_relaxed) / 1000LL;
              auto rmp = EncodeNt4DataFrame(Nt4BinaryFrame{
                  -1, srv_us, static_cast<int32_t>(Nt4TypeId::kInt), tx_us});
              auto rws =
                  EncodeWsFrame(WsOpcode::kBinary, rmp.data(), rmp.size(), false);
              ::send(cfd, rws.data(), rws.size(), 0);
              continue;
            }
            auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
            if (it == pubuid_to_name.end()) continue;
            const std::string& tname = it->second;
            std::lock_guard lk(srv_mu);
            if (tname == "/vision/healthy" &&
                std::holds_alternative<bool>(df.value)) {
              latest_healthy = std::get<bool>(df.value);
              ++health_updates;
            } else if (tname == "/vision/layout_error" &&
                       std::holds_alternative<std::string>(df.value)) {
              latest_layout_error = std::get<std::string>(df.value);
            } else if (tname == "/vision/front-left/healthy" &&
                       std::holds_alternative<bool>(df.value)) {
              cam_healthy["front-left"] = std::get<bool>(df.value);
            } else if (tname == "/vision/front-left/observation" &&
                       std::holds_alternative<std::vector<uint8_t>>(df.value)) {
              const auto& raw = std::get<std::vector<uint8_t>>(df.value);
              if (auto dec = DecodeWpilibVisionObservationStruct(raw.data(),
                                                                 raw.size())) {
                cam_obs["front-left"] = *dec;
              }
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.clock_fn = [&]() { return fake_now_ns.load(std::memory_order_relaxed); };
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  for (int i = 0; i < 100 && !adapter.clock_synced(); ++i) {
    fake_now_ns.fetch_add(20'000'000LL, std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(adapter.clock_synced());

  auto wait_health = [&](bool expected_healthy,
                         const std::string& expected_err) {
    for (int i = 0; i < 60; ++i) {
      {
        std::lock_guard lk(srv_mu);
        if (health_updates > 0 && latest_healthy == expected_healthy &&
            latest_layout_error == expected_err) {
          return true;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    return false;
  };

  // 1. SetCameraHealthSets: single camera stage fault -> /vision/healthy = false
  adapter.SetCameraHealthSets({}, {"front-left"}, {});
  EXPECT_TRUE(wait_health(false, "Invalid camera pipeline stages for front-left"));

  // 2. Healthy sibling present -> /vision/healthy = true while layout_error retains fault
  adapter.SetCameraHealthSets({}, {"front-left"}, {"front-right"});
  EXPECT_TRUE(wait_health(true, "Invalid camera pipeline stages for front-left"));

  // 3. Both invalid extrinsics & stage fault + overlap deduplication
  adapter.SetCameraHealthSets({"cam-a"}, {"cam-a", "front-left"},
                              {"cam-a", "front-left"});
  EXPECT_TRUE(wait_health(
      false,
      "Invalid camera extrinsics for cam-a; Invalid camera pipeline stages for front-left"));

  // 4. Clear faults -> healthy = true, layout_error = ""
  adapter.SetCameraHealthSets({}, {}, {"front-left", "front-right"});
  EXPECT_TRUE(wait_health(true, ""));

  // 5. PublishFrame(!result.success) must NOT insert into healthy set and must
  //    mark single camera unhealthy globally & per-camera!
  adapter.SetCameraHealthSets({}, {}, {});
  FrameResult bad_stage;
  bad_stage.camera_name = "front-left";
  bad_stage.capture_time_ns = fake_now_ns.load(std::memory_order_relaxed);
  bad_stage.success = false;
  bad_stage.pose.valid = false;
  bad_stage.error_message = "no enabled pipeline stages configured";
  CameraTelemetry st_ok;
  st_ok.healthy = true;
  adapter.PublishFrame(bad_stage, st_ok);
  EXPECT_TRUE(wait_health(false, "Invalid camera pipeline stages for front-left"));
  {
    std::lock_guard lk(srv_mu);
    ASSERT_EQ(cam_healthy.count("front-left"), 1u);
    EXPECT_FALSE(cam_healthy["front-left"]);
    ASSERT_EQ(cam_obs.count("front-left"), 1u);
    EXPECT_FALSE(cam_obs["front-left"].valid);
  }

  // 6. Healthy sibling frame keeps global /vision/healthy = true while fault remains
  FrameResult sibling_ok;
  sibling_ok.camera_name = "front-right";
  sibling_ok.capture_time_ns = fake_now_ns.load(std::memory_order_relaxed);
  sibling_ok.success = true;
  sibling_ok.pose.valid = true;
  sibling_ok.pose_trust = "multi_tag";
  adapter.PublishFrame(sibling_ok, st_ok);
  EXPECT_TRUE(wait_health(true, "Invalid camera pipeline stages for front-left"));

  // 7. Repaired front-left frame clears fault
  FrameResult fixed_fl = sibling_ok;
  fixed_fl.camera_name = "front-left";
  adapter.PublishFrame(fixed_fl, st_ok);
  EXPECT_TRUE(wait_health(true, ""));

  // 8. Stage fault cleared via UnpublishCamera: with healthy sibling kept ->
  //    healthy=true, error=""; unpublishing the last healthy camera ->
  //    healthy=false ("No enabled connected cameras available").
  adapter.SetCameraHealthSets({}, {}, {"front-right"});
  adapter.PublishFrame(bad_stage, st_ok);
  EXPECT_TRUE(wait_health(true, "Invalid camera pipeline stages for front-left"));
  adapter.UnpublishCamera("front-left");
  EXPECT_TRUE(wait_health(true, ""));
  adapter.UnpublishCamera("front-right");
  EXPECT_TRUE(wait_health(false, "No enabled connected cameras available"));

  // 9. Empty authoritative health sets (all cameras offline or disabled) ->
  //    healthy=false with diagnostic error.
  adapter.SetCameraHealthSets({}, {}, {"front-right"});
  EXPECT_TRUE(wait_health(true, ""));
  adapter.SetCameraHealthSets({}, {}, {});
  EXPECT_TRUE(wait_health(false, "No enabled connected cameras available"));
}

TEST(Nt4AdapterTest, DepartedDemoServerDoesNotLockOutRunningLiveServer) {
  int listen_fd = -1;
  uint16_t port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

  std::atomic<int64_t> fake_now_ns{30'000'000'000LL};
  std::atomic<bool> stop_server{false};

  struct TopicState {
    bool retained{false};
    int64_t last_ts_us{0};
    Nt4Value value;
    std::set<int> publishers;
  };
  struct ClientState {
    int fd{-1};
    bool upgraded{false};
    std::string http_req;
    std::vector<uint8_t> rx;
    std::unordered_map<int32_t, std::string> pubuid_to_name;
  };

  std::mutex srv_mu;
  std::map<std::string, TopicState> topics;
  std::set<int> upgraded_clients;

  std::thread server_thread([&]() {
    std::vector<ClientState> clients;
    auto drop_client = [&](size_t idx) {
      const int cfd = clients[idx].fd;
      {
        std::lock_guard lk(srv_mu);
        upgraded_clients.erase(cfd);
        for (const auto& [uid, tname] : clients[idx].pubuid_to_name) {
          (void)uid;
          auto tit = topics.find(tname);
          if (tit != topics.end()) {
            tit->second.publishers.erase(cfd);
            if (!tit->second.retained && tit->second.publishers.empty()) {
              topics.erase(tit);
            }
          }
        }
      }
      ::close(cfd);
      clients.erase(clients.begin() + static_cast<std::ptrdiff_t>(idx));
    };

    while (!stop_server.load(std::memory_order_acquire)) {
      std::vector<pollfd> pfds;
      pfds.push_back({.fd = listen_fd, .events = POLLIN, .revents = 0});
      for (const auto& c : clients) {
        pfds.push_back({.fd = c.fd, .events = POLLIN, .revents = 0});
      }
      const int pr = ::poll(pfds.data(), pfds.size(), 15);
      if (pr <= 0) continue;

      const size_t polled_clients = clients.size();
      if (pfds[0].revents & POLLIN) {
        for (;;) {
          const int cfd = ::accept(listen_fd, nullptr, nullptr);
          if (cfd < 0) break;
          MakeNonBlocking(cfd);
          clients.push_back(ClientState{cfd});
        }
      }

      for (size_t i = polled_clients; i-- > 0;) {
        if (!(pfds[i + 1].revents & (POLLIN | POLLERR | POLLHUP))) continue;
        uint8_t buf[4096];
        const ssize_t n = ::recv(clients[i].fd, buf, sizeof(buf), 0);
        if (n == 0 || (n < 0 && errno != EINTR && errno != EAGAIN &&
                       errno != EWOULDBLOCK)) {
          drop_client(i);
          continue;
        }
        if (n < 0) continue;

        if (!clients[i].upgraded) {
          clients[i].http_req.append(reinterpret_cast<const char*>(buf),
                                     static_cast<size_t>(n));
          const auto hdr_end = clients[i].http_req.find("\r\n\r\n");
          if (hdr_end == std::string::npos) continue;
          const auto kpos = clients[i].http_req.find("Sec-WebSocket-Key: ");
          if (kpos == std::string::npos) {
            drop_client(i);
            continue;
          }
          const auto kend = clients[i].http_req.find("\r\n", kpos);
          const std::string key =
              clients[i].http_req.substr(kpos + 19, kend - (kpos + 19));
          const std::string resp =
              "HTTP/1.1 101 Switching Protocols\r\n"
              "Upgrade: websocket\r\n"
              "Connection: Upgrade\r\n"
              "Sec-WebSocket-Accept: " +
              ComputeWebSocketAcceptKey(key) +
              "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
          ::send(clients[i].fd, resp.data(), resp.size(), 0);
          clients[i].upgraded = true;
          const size_t trailing = hdr_end + 4;
          if (trailing < clients[i].http_req.size()) {
            clients[i].rx.assign(clients[i].http_req.begin() + trailing,
                                 clients[i].http_req.end());
          }
          clients[i].http_req.clear();
          {
            std::lock_guard lk(srv_mu);
            upgraded_clients.insert(clients[i].fd);
          }
        } else {
          clients[i].rx.insert(clients[i].rx.end(), buf, buf + n);
        }

        WsFrame f;
        while (TryDecodeWsFrame(clients[i].rx, f)) {
          if (f.opcode == WsOpcode::kText) {
            auto j = nlohmann::json::parse(f.payload.begin(), f.payload.end());
            std::lock_guard lk(srv_mu);
            for (const auto& m : j) {
              const auto method = m.value("method", "");
              if (method == "publish") {
                const auto& p = m["params"];
                const int32_t uid = p["pubuid"].get<int32_t>();
                const std::string name = p["name"].get<std::string>();
                const bool ret = p.contains("properties") &&
                                 p["properties"].value("retained", false);
                clients[i].pubuid_to_name[uid] = name;
                auto& ts = topics[name];
                ts.retained = ts.retained || ret;
                ts.publishers.insert(clients[i].fd);
              } else if (method == "unpublish") {
                const int32_t uid = m["params"].value("pubuid", -1);
                auto uit = clients[i].pubuid_to_name.find(uid);
                if (uit != clients[i].pubuid_to_name.end()) {
                  auto tit = topics.find(uit->second);
                  if (tit != topics.end()) {
                    tit->second.publishers.erase(clients[i].fd);
                    if (!tit->second.retained &&
                        tit->second.publishers.empty()) {
                      topics.erase(tit);
                    }
                  }
                  clients[i].pubuid_to_name.erase(uit);
                }
              }
            }
          } else if (f.opcode == WsOpcode::kBinary) {
            std::vector<Nt4BinaryFrame> dfs;
            if (!DecodeNt4DataFrames(f.payload.data(), f.payload.size(), dfs)) {
              continue;
            }
            for (const auto& df : dfs) {
              if (df.topic_id == -1 &&
                  std::holds_alternative<int64_t>(df.value)) {
                const int64_t tx_us = std::get<int64_t>(df.value);
                const int64_t srv_us =
                    fake_now_ns.load(std::memory_order_relaxed) / 1000LL;
                auto rmp = EncodeNt4DataFrame(Nt4BinaryFrame{
                    -1, srv_us, static_cast<int32_t>(Nt4TypeId::kInt), tx_us});
                auto rws = EncodeWsFrame(WsOpcode::kBinary, rmp.data(),
                                         rmp.size(), false);
                ::send(clients[i].fd, rws.data(), rws.size(), 0);
                continue;
              }
              std::lock_guard lk(srv_mu);
              auto uit = clients[i].pubuid_to_name.find(
                  static_cast<int32_t>(df.topic_id));
              if (uit == clients[i].pubuid_to_name.end()) continue;
              auto& ts = topics[uit->second];
              const int64_t now_us =
                  fake_now_ns.load(std::memory_order_relaxed) / 1000LL;
              const int64_t eff_ts =
                  (df.timestamp_us > 0) ? df.timestamp_us : now_us;
              // Simulate real ntcore dropping out-of-order updates.
              if (df.timestamp_us > 0 && ts.last_ts_us > 0 &&
                  df.timestamp_us < ts.last_ts_us) {
                continue;
              }
              ts.last_ts_us = eff_ts;
              ts.value = df.value;
            }
          }
        }
      }
    }
    for (auto& c : clients) ::close(c.fd);
  });

  NetworkTablesConfig live_cfg;
  live_cfg.server_host = "127.0.0.1";
  live_cfg.server_port = port;
  live_cfg.reconnect_interval_ms = 50;
  live_cfg.demo_mode = false;
  live_cfg.replay_mode = false;
  live_cfg.clock_fn = [&]() {
    return fake_now_ns.load(std::memory_order_relaxed);
  };
  NetworkTablesAdapter live_adapter(live_cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &live_adapter};
  live_adapter.Start();

  for (int i = 0; i < 100 && !live_adapter.clock_synced(); ++i) {
    fake_now_ns.fetch_add(20'000'000LL, std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(live_adapter.clock_synced());

  auto make_fused = [](int64_t ts_ns, double x_m) {
    FusedPoseUpdate up;
    up.valid = true;
    up.timestamp_ns = ts_ns;
    up.pose_3d = Pose3d{x_m, 1.5, 0.0, 1.0, 0.0, 0.0, 0.0};
    up.pose_2d = Pose2d{x_m, 1.5, 0.0};
    up.x_std_m = 0.03;
    up.y_std_m = 0.04;
    up.yaw_std_rad = 0.02;
    up.tag_count = 2;
    return up;
  };

  // 1. Live adapter publishes first fused pose.
  live_adapter.PublishFusedPose(
      make_fused(fake_now_ns.load(std::memory_order_relaxed), 2.0));
  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (topics.count("/vision/demo") && topics.count("/vision/replay") &&
          topics.count("/vision/source") &&
          std::holds_alternative<std::string>(topics["/vision/source"].value) &&
          std::get<std::string>(topics["/vision/source"].value) == "live" &&
          topics["/vision/source"].last_ts_us > 0) {
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  {
    std::lock_guard lk(srv_mu);
    ASSERT_TRUE(topics.count("/vision/demo") == 1);
    ASSERT_TRUE(topics.count("/vision/replay") == 1);
    ASSERT_TRUE(topics.count("/vision/source") == 1);
    EXPECT_FALSE(topics["/vision/demo"].retained);
    EXPECT_FALSE(topics["/vision/replay"].retained);
    EXPECT_FALSE(topics["/vision/source"].retained);
    EXPECT_FALSE(std::get<bool>(topics["/vision/demo"].value));
    EXPECT_FALSE(std::get<bool>(topics["/vision/replay"].value));
    EXPECT_EQ(std::get<std::string>(topics["/vision/source"].value), "live");
  }

  // 2. Demo server briefly connects, publishes demo=true & source="demo", then exits.
  NetworkTablesConfig demo_cfg = live_cfg;
  demo_cfg.client_name = "vision-demo";
  demo_cfg.demo_mode = true;
  NetworkTablesAdapter demo_adapter(demo_cfg);
  demo_adapter.Start();
  for (int i = 0; i < 100 && !demo_adapter.clock_synced(); ++i) {
    fake_now_ns.fetch_add(20'000'000LL, std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(demo_adapter.clock_synced());

  fake_now_ns.fetch_add(20'000'000LL, std::memory_order_relaxed);
  demo_adapter.PublishFusedPose(
      make_fused(fake_now_ns.load(std::memory_order_relaxed), 4.0));
  int64_t demo_ts_us = 0;
  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard lk(srv_mu);
      const auto dit = topics.find("/vision/demo");
      const auto sit = topics.find("/vision/source");
      if (dit != topics.end() && sit != topics.end() &&
          std::holds_alternative<bool>(dit->second.value) &&
          std::get<bool>(dit->second.value) &&
          std::holds_alternative<std::string>(sit->second.value) &&
          std::get<std::string>(sit->second.value) == "demo") {
        demo_ts_us = sit->second.last_ts_us;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_GT(demo_ts_us, 0);

  demo_adapter.Stop();
  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (upgraded_clients.size() == 1u) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }

  // 3. Running live server's next fused publish re-asserts demo=false,
  //    replay=false, source="live" with monotonic server timestamp!
  fake_now_ns.fetch_add(20'000'000LL, std::memory_order_relaxed);
  live_adapter.PublishFusedPose(
      make_fused(fake_now_ns.load(std::memory_order_relaxed), 2.5));
  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard lk(srv_mu);
      const auto dit = topics.find("/vision/demo");
      const auto sit = topics.find("/vision/source");
      if (dit != topics.end() && sit != topics.end() &&
          std::holds_alternative<bool>(dit->second.value) &&
          !std::get<bool>(dit->second.value) &&
          std::holds_alternative<std::string>(sit->second.value) &&
          std::get<std::string>(sit->second.value) == "live" &&
          sit->second.last_ts_us >= demo_ts_us) {
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  {
    std::lock_guard lk(srv_mu);
    EXPECT_FALSE(std::get<bool>(topics["/vision/demo"].value));
    EXPECT_FALSE(std::get<bool>(topics["/vision/replay"].value));
    EXPECT_EQ(std::get<std::string>(topics["/vision/source"].value), "live");
    EXPECT_GE(topics["/vision/demo"].last_ts_us, demo_ts_us);
    EXPECT_GE(topics["/vision/source"].last_ts_us, demo_ts_us);
    ASSERT_TRUE(topics.count("/vision/fused/observation") == 1);
    const auto& raw =
        std::get<std::vector<uint8_t>>(topics["/vision/fused/observation"].value);
    auto obs = DecodeWpilibVisionObservationStruct(raw.data(), raw.size());
    ASSERT_TRUE(obs.has_value());
    EXPECT_EQ(obs->source, ObservationSource::kLive);
    EXPECT_DOUBLE_EQ(obs->pose_x_m, 2.5);
  }

  // 4. When live server stops, non-retained /demo, /replay, /source are deleted
  //    while retained /healthy stays on the server.
  live_adapter.Stop();
  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (upgraded_clients.empty() && !topics.count("/vision/demo") &&
          !topics.count("/vision/replay") && !topics.count("/vision/source")) {
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  std::lock_guard lk(srv_mu);
  EXPECT_EQ(topics.count("/vision/demo"), 0u);
  EXPECT_EQ(topics.count("/vision/replay"), 0u);
  EXPECT_EQ(topics.count("/vision/source"), 0u);
  EXPECT_EQ(topics.count("/vision/healthy"), 1u);
}

TEST(Nt4AdapterTest, DualGyroTopicsSameTimestampPreserveYawRate) {
  int listen_fd = -1;
  uint16_t port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

  constexpr int64_t kServerOffsetUs = 50'000LL;
  std::atomic<int64_t> fake_now_ns{10'000'000'000LL};
  std::atomic<bool> stop_server{false};
  std::atomic<int> send_stage{0};
  std::atomic<int> acked_stage{0};

  std::thread server_thread([&]() {
    const int cfd = AcceptAndUpgradeWs(listen_fd, stop_server);
    if (cfd < 0) return;

    // Announce both /vision/gyro_yaw_rad (id=42) and /vision/gyro_rotation2d (id=43).
    const std::string ann =
        nlohmann::json::array({
            {{"method", "announce"},
             {"params",
              {{"name", "/vision/gyro_yaw_rad"}, {"id", 42}, {"type", "double"}}}},
            {{"method", "announce"},
             {"params",
              {{"name", "/vision/gyro_rotation2d"},
               {"id", 43},
               {"type", "struct:Rotation2d"}}}},
        })
            .dump();
    auto ann_ws = EncodeWsFrame(
        WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann.data()),
        ann.size(), false);
    ::send(cfd, ann_ws.data(), ann_ws.size(), 0);

    auto send_dual_gyro = [&](int64_t host_ns, double yaw_rad) {
      const int64_t srv_us = (host_ns / 1000LL) + kServerOffsetUs;
      auto d_mp = EncodeNt4DataFrame(Nt4BinaryFrame{
          42, srv_us, static_cast<int32_t>(Nt4TypeId::kDouble), yaw_rad});
      auto r_mp = EncodeNt4DataFrame(Nt4BinaryFrame{
          43, srv_us, static_cast<int32_t>(Nt4TypeId::kRaw),
          EncodeWpilibRotation2dStruct(yaw_rad)});
      d_mp.insert(d_mp.end(), r_mp.begin(), r_mp.end());
      auto ws = EncodeWsFrame(WsOpcode::kBinary, d_mp.data(), d_mp.size(), false);
      ::send(cfd, ws.data(), ws.size(), 0);
    };
    auto send_ws_ping = [&](uint8_t tag) {
      auto ping = EncodeWsFrame(WsOpcode::kPing, &tag, 1, false);
      ::send(cfd, ping.data(), ping.size(), 0);
    };

    int last_sent_stage = 0;
    int64_t t0_ns = 0;
    std::vector<uint8_t> rx;
    while (!stop_server.load(std::memory_order_acquire)) {
      const int stage = send_stage.load(std::memory_order_acquire);
      if (stage > last_sent_stage) {
        if (stage == 1) {
          t0_ns = fake_now_ns.load(std::memory_order_acquire);
          send_dual_gyro(t0_ns, 0.0);
          // 20 ms later: +0.04 rad -> yaw_rate = +2.0 rad/s on both topics.
          send_dual_gyro(t0_ns + 20'000'000LL, 0.04);
          send_ws_ping(1u);
        } else if (stage == 2) {
          // Out-of-order delayed sample at t0_ns must NOT roll back prev_gyro_ts_ns_
          // or overwrite yaw_rate.
          send_dual_gyro(t0_ns, 0.0);
          send_ws_ping(2u);
        } else if (stage == 3) {
          // Next in-order sample 20 ms after t1_ns: +0.06 rad -> yaw_rate = +3.0 rad/s
          // (if prev_gyro_ts_ns_ had rolled back to t0_ns, rate would be 2.5 rad/s).
          send_dual_gyro(t0_ns + 40'000'000LL, 0.10);
          send_ws_ping(3u);
        }
        last_sent_stage = stage;
      }

      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      WsFrame f;
      while (TryDecodeWsFrame(rx, f)) {
        if (f.opcode == WsOpcode::kPong && f.payload.size() == 1u) {
          acked_stage.store(static_cast<int>(f.payload[0]),
                            std::memory_order_release);
        } else if (f.opcode == WsOpcode::kBinary) {
          std::vector<Nt4BinaryFrame> dfs;
          if (!DecodeNt4DataFrames(f.payload.data(), f.payload.size(), dfs)) {
            continue;
          }
          for (const auto& df : dfs) {
            if (df.topic_id == -1 && std::holds_alternative<int64_t>(df.value)) {
              const int64_t tx_us = std::get<int64_t>(df.value);
              const int64_t srv_us =
                  (fake_now_ns.load(std::memory_order_acquire) / 1000LL) +
                  kServerOffsetUs;
              auto rmp = EncodeNt4DataFrame(Nt4BinaryFrame{
                  -1, srv_us, static_cast<int32_t>(Nt4TypeId::kInt), tx_us});
              auto rws = EncodeWsFrame(WsOpcode::kBinary, rmp.data(), rmp.size(),
                                       false);
              ::send(cfd, rws.data(), rws.size(), 0);
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.use_imu_prior = true;
  cfg.clock_fn = [&]() { return fake_now_ns.load(std::memory_order_acquire); };
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  for (int i = 0; i < 100 && !adapter.clock_synced(); ++i) {
    fake_now_ns.fetch_add(20'000'000LL, std::memory_order_acq_rel);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(adapter.clock_synced());
  EXPECT_EQ(adapter.server_time_offset_us(), kServerOffsetUs);

  const int64_t t0_ns = fake_now_ns.load(std::memory_order_acquire);
  const int64_t t1_ns = t0_ns + 20'000'000LL;
  const int64_t t2_ns = t0_ns + 40'000'000LL;

  auto wait_stage = [&](int stage) {
    send_stage.store(stage, std::memory_order_release);
    for (int i = 0; i < 100 && acked_stage.load(std::memory_order_acquire) < stage;
         ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    return acked_stage.load(std::memory_order_acquire) >= stage;
  };

  // Stage 1: Dual topics at t0 and t1 -> forward extrapolation 25 ms past t1
  // MUST reflect yaw_rate = +2.0 rad/s (0.04 + 2.0 * 0.025 = 0.09 rad).
  ASSERT_TRUE(wait_stage(1));
  const auto prior_1 = adapter.ImuPriorAt(t1_ns + 25'000'000LL);
  ASSERT_TRUE(prior_1.has_value());
  EXPECT_NEAR(prior_1->yaw_rad, 0.09, 1e-4);

  // Stage 2: Out-of-order sample at t0 must NOT zero out t1's yaw_rate.
  ASSERT_TRUE(wait_stage(2));
  const auto prior_2 = adapter.ImuPriorAt(t1_ns + 25'000'000LL);
  ASSERT_TRUE(prior_2.has_value());
  EXPECT_NEAR(prior_2->yaw_rad, 0.09, 1e-4);

  // Stage 3: Next sample at t2 (yaw=0.10) computes rate from t1 (3.0 rad/s),
  // extrapolating 20 ms past t2 to 0.10 + 3.0 * 0.02 = 0.16 rad.
  ASSERT_TRUE(wait_stage(3));
  const auto prior_3 = adapter.ImuPriorAt(t2_ns + 20'000'000LL);
  ASSERT_TRUE(prior_3.has_value());
  EXPECT_NEAR(prior_3->yaw_rad, 0.16, 1e-4);
}

TEST(Nt4AdapterTest,
     PublishFrameClampsPerCameraWireTimestampAcrossDownwardOffsetShift) {
  int listen_fd = -1;
  uint16_t port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

  std::atomic<int64_t> fake_now_ns{20'000'000'000LL};
  std::atomic<int64_t> server_offset_us{2'000'000LL};
  std::atomic<bool> stop_server{false};

  std::mutex srv_mu;
  std::vector<std::pair<int64_t, VisionObservationWire>> fl_obs_frames;
  std::vector<int64_t> fl_pose3d_wire_ts;
  std::vector<std::pair<int64_t, int64_t>> fl_ts_frames;
  std::vector<int64_t> fr_obs_wire_ts;
  int fl_unpublish_count{0};

  std::thread server_thread([&]() {
    const int cfd = AcceptAndUpgradeWs(listen_fd, stop_server);
    if (cfd < 0) return;

    std::unordered_map<int32_t, std::string> pubuid_to_name;
    std::vector<uint8_t> rx;
    while (!stop_server.load(std::memory_order_acquire)) {
      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      WsFrame f;
      while (TryDecodeWsFrame(rx, f)) {
        if (f.opcode == WsOpcode::kText) {
          auto j = nlohmann::json::parse(f.payload.begin(), f.payload.end());
          for (const auto& m : j) {
            const auto method = m.value("method", "");
            if (method == "publish") {
              const auto& p = m["params"];
              pubuid_to_name[p["pubuid"].get<int32_t>()] =
                  p["name"].get<std::string>();
            } else if (method == "unpublish") {
              const int32_t uid = m["params"].value("pubuid", -1);
              auto uit = pubuid_to_name.find(uid);
              if (uit != pubuid_to_name.end() &&
                  uit->second.rfind("/vision/front_left/", 0) == 0) {
                std::lock_guard lk(srv_mu);
                ++fl_unpublish_count;
              }
            }
          }
        } else if (f.opcode == WsOpcode::kBinary) {
          std::vector<Nt4BinaryFrame> dfs;
          if (!DecodeNt4DataFrames(f.payload.data(), f.payload.size(), dfs)) {
            continue;
          }
          for (const auto& df : dfs) {
            if (df.topic_id == -1 && std::holds_alternative<int64_t>(df.value)) {
              const int64_t tx_us = std::get<int64_t>(df.value);
              const int64_t srv_us =
                  (fake_now_ns.load(std::memory_order_acquire) / 1000LL) +
                  server_offset_us.load(std::memory_order_acquire);
              auto rmp = EncodeNt4DataFrame(Nt4BinaryFrame{
                  -1, srv_us, static_cast<int32_t>(Nt4TypeId::kInt), tx_us});
              auto rws = EncodeWsFrame(WsOpcode::kBinary, rmp.data(), rmp.size(),
                                       false);
              ::send(cfd, rws.data(), rws.size(), 0);
              continue;
            }
            auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
            if (it == pubuid_to_name.end()) continue;
            std::lock_guard lk(srv_mu);
            if (it->second == "/vision/front_left/observation" &&
                std::holds_alternative<std::vector<uint8_t>>(df.value)) {
              const auto& raw = std::get<std::vector<uint8_t>>(df.value);
              if (auto dec = DecodeWpilibVisionObservationStruct(raw.data(),
                                                                 raw.size())) {
                fl_obs_frames.emplace_back(df.timestamp_us, *dec);
              }
            } else if (it->second == "/vision/front_left/pose3d") {
              fl_pose3d_wire_ts.push_back(df.timestamp_us);
            } else if (it->second == "/vision/front_left/timestamp_us" &&
                       std::holds_alternative<int64_t>(df.value)) {
              fl_ts_frames.emplace_back(df.timestamp_us,
                                        std::get<int64_t>(df.value));
            } else if (it->second == "/vision/front_right/observation") {
              fr_obs_wire_ts.push_back(df.timestamp_us);
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.rtt_sync_interval_ms = 200;
  cfg.clock_fn = [&]() { return fake_now_ns.load(std::memory_order_acquire); };
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  for (int i = 0; i < 100 && !adapter.clock_synced(); ++i) {
    fake_now_ns.fetch_add(20'000'000LL, std::memory_order_acq_rel);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(adapter.clock_synced());
  ASSERT_EQ(adapter.server_time_offset_us(), 2'000'000LL);

  auto make_frame = [](const std::string& name, int64_t cap_ns, double x_m) {
    FrameResult fr;
    fr.camera_name = name;
    fr.capture_time_ns = cap_ns;
    fr.success = true;
    fr.pose.valid = true;
    fr.pose.pose_3d = Pose3d{x_m, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    fr.pose.pose_2d = Pose2d{x_m, 2.0, 0.0};
    fr.pose.x_std_m = 0.03;
    fr.pose.y_std_m = 0.04;
    fr.pose.yaw_std_rad = 0.02;
    fr.pose.tag_count = 2;
    fr.pose_trust = "multi_tag";
    return fr;
  };
  CameraTelemetry tel;
  tel.healthy = true;
  tel.fps = 60.0;
  tel.latency_ms = 1.5;

  // Frame 1 for front_left at high server offset (+2.0 s).
  const int64_t cap1_ns = fake_now_ns.load(std::memory_order_acquire);
  const int64_t cap1_srv_us = (cap1_ns / 1000LL) + 2'000'000LL;
  adapter.PublishFrame(make_frame("front left", cap1_ns, 3.1), tel);
  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (fl_obs_frames.size() >= 1u) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_EQ(fl_obs_frames.size(), 1u);
  EXPECT_EQ(fl_obs_frames[0].first, cap1_srv_us);

  // Shift server clock offset downward by 1.0 s (to +1.0 s) and drive RTT pings
  // so the 5-sample median steps down to +1.0 s.
  server_offset_us.store(1'000'000LL, std::memory_order_release);
  for (int i = 0; i < 100 && adapter.server_time_offset_us() != 1'000'000LL;
       ++i) {
    fake_now_ns.fetch_add(210'000'000LL, std::memory_order_acq_rel);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_EQ(adapter.server_time_offset_us(), 1'000'000LL);

  // Frame 2 captured shortly after Frame 1 has a lower server timestamp than
  // Frame 1 due to the downward RTT offset shift. Wire timestamps MUST clamp
  // monotonically >= Frame 1 while preserving true capture_time_us.
  const int64_t cap2_ns = cap1_ns + 50'000'000LL;
  const int64_t cap2_srv_us = (cap2_ns / 1000LL) + 1'000'000LL;
  ASSERT_LT(cap2_srv_us, cap1_srv_us);
  adapter.PublishFrame(make_frame("front left", cap2_ns, 3.2), tel);
  // Independent camera front_right has no prior watermark -> uses cap2_srv_us.
  adapter.PublishFrame(make_frame("front right", cap2_ns, 3.3), tel);

  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (fl_obs_frames.size() >= 2u && fl_pose3d_wire_ts.size() >= 2u &&
          fl_ts_frames.size() >= 2u && fr_obs_wire_ts.size() >= 1u) {
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  {
    std::lock_guard lk(srv_mu);
    ASSERT_EQ(fl_obs_frames.size(), 2u);
    ASSERT_EQ(fl_pose3d_wire_ts.size(), 2u);
    ASSERT_EQ(fl_ts_frames.size(), 2u);
    ASSERT_EQ(fr_obs_wire_ts.size(), 1u);

    EXPECT_GE(fl_obs_frames[1].first, fl_obs_frames[0].first);
    EXPECT_GE(fl_pose3d_wire_ts[1], fl_pose3d_wire_ts[0]);
    EXPECT_GE(fl_ts_frames[1].first, fl_ts_frames[0].first);
    EXPECT_EQ(fl_obs_frames[1].second.capture_time_us, cap2_srv_us);
    EXPECT_EQ(fl_ts_frames[1].second, cap2_srv_us);
    EXPECT_EQ(fr_obs_wire_ts[0], cap2_srv_us);
  }

  // UnpublishCamera clears per-camera watermark so re-published camera starts fresh.
  adapter.UnpublishCamera("front left");
  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (fl_unpublish_count > 0) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const int64_t cap3_ns = cap2_ns + 10'000'000LL;
  const int64_t cap3_srv_us = (cap3_ns / 1000LL) + 1'000'000LL;
  ASSERT_LT(cap3_srv_us, cap1_srv_us);
  adapter.PublishFrame(make_frame("front left", cap3_ns, 3.4), tel);
  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (fl_obs_frames.size() >= 3u) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  std::lock_guard lk(srv_mu);
  ASSERT_EQ(fl_obs_frames.size(), 3u);
  EXPECT_EQ(fl_obs_frames[2].first, cap3_srv_us);
}

TEST(Nt4AdapterTest, MalformedNonIntegerRttPongIgnored) {
  int listen_fd = -1;
  uint16_t port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

  constexpr int64_t kExpectedOffsetUs = 75'000LL;
  std::atomic<int64_t> fake_now_ns{10'000'000'000LL};
  std::atomic<bool> stop_server{false};
  std::atomic<bool> send_malformed{true};
  std::atomic<int> malformed_sent{0};
  std::atomic<bool> send_barrier_ping{false};
  std::atomic<int> barrier_pongs{0};

  std::thread server_thread([&]() {
    const int cfd = AcceptAndUpgradeWs(listen_fd, stop_server);
    if (cfd < 0) return;

    std::vector<uint8_t> rx;
    while (!stop_server.load(std::memory_order_acquire)) {
      if (send_barrier_ping.exchange(false, std::memory_order_acq_rel)) {
        const uint8_t tag = 0x5Au;
        auto ping = EncodeWsFrame(WsOpcode::kPing, &tag, 1, false);
        ::send(cfd, ping.data(), ping.size(), 0);
      }
      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      WsFrame f;
      while (TryDecodeWsFrame(rx, f)) {
        if (f.opcode == WsOpcode::kPong) {
          barrier_pongs.fetch_add(1, std::memory_order_acq_rel);
        } else if (f.opcode == WsOpcode::kBinary) {
          std::vector<Nt4BinaryFrame> dfs;
          if (!DecodeNt4DataFrames(f.payload.data(), f.payload.size(), dfs)) {
            continue;
          }
          for (const auto& df : dfs) {
            if (df.topic_id != -1 || !std::holds_alternative<int64_t>(df.value)) {
              continue;
            }
            if (send_malformed.load(std::memory_order_acquire)) {
              const int count = malformed_sent.fetch_add(1, std::memory_order_acq_rel);
              Nt4BinaryFrame bad;
              bad.topic_id = -1;
              bad.timestamp_us = 999'999'999'999LL;
              if (count % 3 == 0) {
                bad.type_id = static_cast<int32_t>(Nt4TypeId::kString);
                bad.value = std::string("not-an-int");
              } else if (count % 3 == 1) {
                bad.type_id = static_cast<int32_t>(Nt4TypeId::kDouble);
                bad.value = 12345.678;
              } else {
                bad.type_id = static_cast<int32_t>(Nt4TypeId::kBoolean);
                bad.value = true;
              }
              auto rmp = EncodeNt4DataFrame(bad);
              auto rws = EncodeWsFrame(WsOpcode::kBinary, rmp.data(), rmp.size(),
                                       false);
              ::send(cfd, rws.data(), rws.size(), 0);
            } else {
              const int64_t tx_us = std::get<int64_t>(df.value);
              const int64_t srv_us =
                  (fake_now_ns.load(std::memory_order_acquire) / 1000LL) +
                  kExpectedOffsetUs;
              auto rmp = EncodeNt4DataFrame(Nt4BinaryFrame{
                  -1, srv_us, static_cast<int32_t>(Nt4TypeId::kInt), tx_us});
              auto rws = EncodeWsFrame(WsOpcode::kBinary, rmp.data(), rmp.size(),
                                       false);
              ::send(cfd, rws.data(), rws.size(), 0);
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.rtt_sync_interval_ms = 200;
  cfg.clock_fn = [&]() { return fake_now_ns.load(std::memory_order_acquire); };
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  // Drive >= 6 malformed non-integer RTT pongs (more than the 5-sample window).
  for (int i = 0; i < 100 && malformed_sent.load(std::memory_order_acquire) < 6;
       ++i) {
    fake_now_ns.fetch_add(20'000'000LL, std::memory_order_acq_rel);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_GE(malformed_sent.load(std::memory_order_acquire), 6);
  send_barrier_ping.store(true, std::memory_order_release);
  for (int i = 0; i < 100 && barrier_pongs.load(std::memory_order_acquire) < 1;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_GE(barrier_pongs.load(std::memory_order_acquire), 1);

  EXPECT_FALSE(adapter.clock_synced());
  EXPECT_EQ(adapter.server_time_offset_us(), 0);

  // Switch to valid integer RTT pongs -> clock_synced() succeeds cleanly.
  send_malformed.store(false, std::memory_order_release);
  for (int i = 0; i < 100 && !adapter.clock_synced(); ++i) {
    fake_now_ns.fetch_add(20'000'000LL, std::memory_order_acq_rel);
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(adapter.clock_synced());
  EXPECT_EQ(adapter.server_time_offset_us(), kExpectedOffsetUs);

  // Subsequent malformed pongs must NOT pollute server_time_offset_us().
  const int before_bad = malformed_sent.load(std::memory_order_acquire);
  send_malformed.store(true, std::memory_order_release);
  for (int i = 0;
       i < 100 && malformed_sent.load(std::memory_order_acquire) < before_bad + 4;
       ++i) {
    fake_now_ns.fetch_add(210'000'000LL, std::memory_order_acq_rel);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_GE(malformed_sent.load(std::memory_order_acquire), before_bad + 4);
  const int before_pong = barrier_pongs.load(std::memory_order_acquire);
  send_barrier_ping.store(true, std::memory_order_release);
  for (int i = 0;
       i < 100 && barrier_pongs.load(std::memory_order_acquire) <= before_pong;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_EQ(adapter.server_time_offset_us(), kExpectedOffsetUs);
}

TEST(Nt4AdapterTest, GyroHistoryClearedOnDisconnectAndReconfigure) {
  int listen_a = -1;
  uint16_t port_a = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_a, port_a));
  int listen_b = -1;
  uint16_t port_b = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_b, port_b));

  std::atomic<int64_t> fake_now_ns{30'000'000'000LL};
  std::atomic<bool> stop_a{false};
  std::atomic<bool> stop_b{false};
  std::atomic<bool> send_b_gyro{false};
  std::atomic<bool> close_b_client{false};
  std::atomic<bool> b_allow_accept{true};
  std::atomic<int> b_connections{0};
  std::atomic<double> b_gyro_yaw{0.0};
  std::atomic<int> b_barrier_pongs{0};

  std::thread server_a([&]() {
    const int cfd = AcceptAndUpgradeWs(listen_a, stop_a);
    if (cfd < 0) return;
    const std::string ann =
        nlohmann::json::array({{
            {"method", "announce"},
            {"params",
             {{"name", "/vision/gyro_rotation2d"},
              {"id", 43},
              {"type", "struct:Rotation2d"}}},
        }})
            .dump();
    auto ann_ws = EncodeWsFrame(
        WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann.data()),
        ann.size(), false);
    ::send(cfd, ann_ws.data(), ann_ws.size(), 0);
    Nt4BinaryFrame gm{43, 0, static_cast<int32_t>(Nt4TypeId::kRaw),
                      EncodeWpilibRotation2dStruct(1.23)};
    auto g_mp = EncodeNt4DataFrame(gm);
    auto g_ws = EncodeWsFrame(WsOpcode::kBinary, g_mp.data(), g_mp.size(), false);
    ::send(cfd, g_ws.data(), g_ws.size(), 0);
    uint8_t buf[1024];
    while (!stop_a.load(std::memory_order_acquire)) {
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0 && errno != EINTR && errno != EAGAIN && errno != EWOULDBLOCK) {
        break;
      }
    }
    ::close(cfd);
  });

  std::thread server_b([&]() {
    while (!stop_b.load(std::memory_order_acquire)) {
      if (!b_allow_accept.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }
      const int cfd = AcceptAndUpgradeWs(listen_b, stop_b);
      if (cfd < 0) break;
      b_connections.fetch_add(1, std::memory_order_acq_rel);
      const std::string ann =
          nlohmann::json::array({{
              {"method", "announce"},
              {"params",
               {{"name", "/vision/gyro_rotation2d"},
                {"id", 43},
                {"type", "struct:Rotation2d"}}},
          }})
              .dump();
      auto ann_ws = EncodeWsFrame(
          WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann.data()),
          ann.size(), false);
      ::send(cfd, ann_ws.data(), ann_ws.size(), 0);

      std::vector<uint8_t> rx;
      while (!stop_b.load(std::memory_order_acquire)) {
        if (close_b_client.exchange(false, std::memory_order_acq_rel)) {
          auto cf = EncodeWsFrame(WsOpcode::kClose, nullptr, 0, false);
          ::send(cfd, cf.data(), cf.size(), 0);
          break;
        }
        if (send_b_gyro.exchange(false, std::memory_order_acq_rel)) {
          Nt4BinaryFrame gm{43, 0, static_cast<int32_t>(Nt4TypeId::kRaw),
                            EncodeWpilibRotation2dStruct(
                                b_gyro_yaw.load(std::memory_order_acquire))};
          auto g_mp = EncodeNt4DataFrame(gm);
          auto g_ws =
              EncodeWsFrame(WsOpcode::kBinary, g_mp.data(), g_mp.size(), false);
          ::send(cfd, g_ws.data(), g_ws.size(), 0);
          const uint8_t tag = 1u;
          auto ping = EncodeWsFrame(WsOpcode::kPing, &tag, 1, false);
          ::send(cfd, ping.data(), ping.size(), 0);
        }
        uint8_t buf[4096];
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0) {
          if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
          break;
        }
        rx.insert(rx.end(), buf, buf + n);
        WsFrame f;
        while (TryDecodeWsFrame(rx, f)) {
          if (f.opcode == WsOpcode::kPong) {
            b_barrier_pongs.fetch_add(1, std::memory_order_acq_rel);
          }
        }
      }
      ::close(cfd);
    }
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port_a;
  cfg.reconnect_interval_ms = 50;
  cfg.use_imu_prior = true;
  cfg.clock_fn = [&]() { return fake_now_ns.load(std::memory_order_acquire); };
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard_a{stop_a, listen_a, server_a, &adapter};
  MockServerGuard guard_b{stop_b, listen_b, server_b, nullptr};
  adapter.Start();

  // 1. Robot A populates gyro_history_ with yaw = 1.23 rad.
  const int64_t t_a = fake_now_ns.load(std::memory_order_acquire);
  std::optional<gpu_apriltags::ImuPrior> prior_a;
  for (int i = 0; i < 60 && !prior_a.has_value(); ++i) {
    prior_a = adapter.ImuPriorAt(t_a);
    if (!prior_a) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(prior_a.has_value());
  EXPECT_NEAR(prior_a->yaw_rad, 1.23, 1e-6);

  // 2. Reconfigure() to Robot B MUST immediately clear gyro_history_ and
  //    has_prev_gyro_ so Robot A's heading can never be served on Robot B.
  cfg.server_port = port_b;
  adapter.Reconfigure(cfg);
  EXPECT_TRUE(adapter.gyro_history().empty());
  EXPECT_FALSE(adapter.ImuPriorAt(t_a).has_value());

  for (int i = 0; i < 80 && b_connections.load(std::memory_order_acquire) < 1;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_GE(b_connections.load(std::memory_order_acquire), 1);
  EXPECT_FALSE(adapter.ImuPriorAt(t_a).has_value());

  // 3. Robot B sends yaw = -0.80 rad; then Robot B disconnects -> disconnect
  //    MUST clear gyro_history_ and reset has_prev_gyro_.
  b_gyro_yaw.store(-0.80, std::memory_order_release);
  send_b_gyro.store(true, std::memory_order_release);
  for (int i = 0; i < 60 && b_barrier_pongs.load(std::memory_order_acquire) < 1;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_GE(b_barrier_pongs.load(std::memory_order_acquire), 1);
  const auto prior_b1 = adapter.ImuPriorAt(t_a);
  ASSERT_TRUE(prior_b1.has_value());
  EXPECT_NEAR(prior_b1->yaw_rad, -0.80, 1e-6);

  b_allow_accept.store(false, std::memory_order_release);
  close_b_client.store(true, std::memory_order_release);
  for (int i = 0; i < 80 && adapter.is_connected(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_FALSE(adapter.is_connected());
  EXPECT_TRUE(adapter.gyro_history().empty());
  EXPECT_FALSE(adapter.ImuPriorAt(t_a).has_value());

  // 4. Reconnect to Robot B 20 ms later and send a single sample yaw = 0.0:
  //    because has_prev_gyro_ was reset on disconnect, yaw_rate must be 0.0
  //    (not +20 rad/s from pre-disconnect -0.80 rad!).
  const int64_t t_b2 = t_a + 20'000'000LL;
  fake_now_ns.store(t_b2, std::memory_order_release);
  b_allow_accept.store(true, std::memory_order_release);
  for (int i = 0; i < 100 && b_connections.load(std::memory_order_acquire) < 2;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_GE(b_connections.load(std::memory_order_acquire), 2);
  b_gyro_yaw.store(0.0, std::memory_order_release);
  send_b_gyro.store(true, std::memory_order_release);
  for (int i = 0; i < 60 && b_barrier_pongs.load(std::memory_order_acquire) < 2;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_GE(b_barrier_pongs.load(std::memory_order_acquire), 2);
  const auto prior_b2 = adapter.ImuPriorAt(t_b2 + 20'000'000LL);
  ASSERT_TRUE(prior_b2.has_value());
  EXPECT_NEAR(prior_b2->yaw_rad, 0.0, 1e-6);
}

TEST(Nt4AdapterTest, NoDuplicatePublishFramesForSamePubuidOnConnect) {
  int listen_fd = -1;
  uint16_t port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

  std::atomic<bool> stop_server{false};
  std::atomic<int> connections_seen{0};
  std::atomic<int> total_publishes{0};
  std::mutex srv_mu;
  std::vector<std::pair<int32_t, std::string>> duplicate_publishes;

  std::thread server_thread([&]() {
    while (!stop_server.load(std::memory_order_acquire)) {
      const int cfd = AcceptAndUpgradeWs(listen_fd, stop_server);
      if (cfd < 0) break;
      connections_seen.fetch_add(1, std::memory_order_acq_rel);

      std::set<int32_t> active_pubuids;
      std::vector<uint8_t> rx;
      while (!stop_server.load(std::memory_order_acquire)) {
        uint8_t buf[4096];
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0) {
          if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
          break;
        }
        rx.insert(rx.end(), buf, buf + n);
        WsFrame f;
        while (TryDecodeWsFrame(rx, f)) {
          if (f.opcode == WsOpcode::kText) {
            auto j = nlohmann::json::parse(f.payload.begin(), f.payload.end());
            for (const auto& m : j) {
              const auto method = m.value("method", "");
              if (method == "publish") {
                const auto& p = m["params"];
                const int32_t uid = p["pubuid"].get<int32_t>();
                const std::string name = p["name"].get<std::string>();
                total_publishes.fetch_add(1, std::memory_order_relaxed);
                if (!active_pubuids.insert(uid).second) {
                  std::lock_guard lk(srv_mu);
                  duplicate_publishes.emplace_back(uid, name);
                }
              } else if (method == "unpublish") {
                const int32_t uid = m["params"].value("pubuid", -1);
                active_pubuids.erase(uid);
              }
            }
          } else if (f.opcode == WsOpcode::kClose) {
            break;
          }
        }
      }
      ::close(cfd);
    }
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};

  // Hammer PublishFrame with new camera topics from a concurrent thread across
  // multiple connect/Reconfigure cycles to exercise the connect-time publish
  // announcement window.
  std::atomic<bool> stop_hammer{false};
  std::atomic<int> cam_seq{0};
  std::thread hammer([&]() {
    CameraTelemetry tel;
    tel.healthy = true;
    while (!stop_hammer.load(std::memory_order_acquire)) {
      const int idx = cam_seq.fetch_add(1, std::memory_order_relaxed) % 64;
      FrameResult fr;
      fr.camera_name = "cam_" + std::to_string(idx);
      fr.capture_time_ns = steady_now_ns();
      fr.success = true;
      adapter.PublishFrame(fr, tel);
      std::this_thread::yield();
    }
  });

  adapter.Start();
  constexpr int kReconnectCycles = 6;
  for (int cycle = 1; cycle <= kReconnectCycles; ++cycle) {
    for (int i = 0;
         i < 100 && connections_seen.load(std::memory_order_acquire) < cycle;
         ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    ASSERT_GE(connections_seen.load(std::memory_order_acquire), cycle);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
    if (cycle < kReconnectCycles) {
      adapter.Reconfigure(cfg);
    }
  }

  stop_hammer.store(true, std::memory_order_release);
  hammer.join();
  std::this_thread::sleep_for(std::chrono::milliseconds(30));

  EXPECT_GT(total_publishes.load(std::memory_order_relaxed), 0);
  std::lock_guard lk(srv_mu);
  EXPECT_TRUE(duplicate_publishes.empty())
      << "observed " << duplicate_publishes.size()
      << " duplicate NT4 publish frame(s), first pubuid="
      << duplicate_publishes[0].first << " name="
      << duplicate_publishes[0].second;
}

std::vector<uint8_t> EncodeRawServerWsFrame(bool fin, uint8_t opcode,
                                            const uint8_t* payload,
                                            size_t len) {
  std::vector<uint8_t> out;
  out.reserve(len + 10u);
  out.push_back(static_cast<uint8_t>((fin ? 0x80u : 0x00u) | (opcode & 0x0Fu)));
  if (len <= 125u) {
    out.push_back(static_cast<uint8_t>(len));
  } else if (len <= std::numeric_limits<uint16_t>::max()) {
    out.push_back(126u);
    out.push_back(static_cast<uint8_t>((len >> 8u) & 0xFFu));
    out.push_back(static_cast<uint8_t>(len & 0xFFu));
  } else {
    out.push_back(127u);
    for (int i = 7; i >= 0; --i) {
      out.push_back(static_cast<uint8_t>((static_cast<uint64_t>(len) >> (i * 8)) &
                                         0xFFu));
    }
  }
  if (len > 0 && payload != nullptr) {
    out.insert(out.end(), payload, payload + len);
  }
  return out;
}

bool SendAllTestSocket(int fd, const uint8_t* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::send(fd, data + off, len - off,
#ifdef MSG_NOSIGNAL
                             MSG_NOSIGNAL
#else
                             0
#endif
    );
    if (n > 0) {
      off += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

TEST(Nt4AdapterTest, ReassemblesFragmentedTextAndBinaryMessagesWithInterleavedPing) {
  int listen_fd = -1;
  uint16_t port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

  std::atomic<bool> stop_server{false};
  std::atomic<int> connections_seen{0};
  std::atomic<bool> got_pong{false};
  std::mutex pong_mu;
  std::string pong_payload;

  std::thread server_thread([&]() {
    const int cfd = AcceptAndUpgradeWs(listen_fd, stop_server);
    if (cfd < 0) return;
    connections_seen.fetch_add(1, std::memory_order_acq_rel);

    // 1. Send NT4 announce JSON split into 4 fragments with an interleaved Ping
    //    control frame (RFC 6455 §5.4 allows control frames mid-fragmentation)
    //    and an empty middle continuation fragment.
    const std::string ann = nlohmann::json::array({{
        {"method", "announce"},
        {"params",
         {{"name", "/vision/gyro_rotation2d"},
          {"id", 77},
          {"type", "struct:Rotation2d"}}},
    }}).dump();
    ASSERT_GT(ann.size(), 30u);
    const size_t cut1 = ann.size() / 3u;
    const size_t cut2 = (2u * ann.size()) / 3u;

    const auto f_t1 = EncodeRawServerWsFrame(
        /*fin=*/false, static_cast<uint8_t>(WsOpcode::kText),
        reinterpret_cast<const uint8_t*>(ann.data()), cut1);
    const auto f_t2 = EncodeRawServerWsFrame(
        /*fin=*/false, static_cast<uint8_t>(WsOpcode::kContinuation),
        reinterpret_cast<const uint8_t*>(ann.data() + cut1), cut2 - cut1);
    const std::string ping_data = "mid-frag";
    const auto f_ping = EncodeRawServerWsFrame(
        /*fin=*/true, static_cast<uint8_t>(WsOpcode::kPing),
        reinterpret_cast<const uint8_t*>(ping_data.data()), ping_data.size());
    const auto f_t3_empty = EncodeRawServerWsFrame(
        /*fin=*/false, static_cast<uint8_t>(WsOpcode::kContinuation), nullptr, 0);
    const auto f_t4 = EncodeRawServerWsFrame(
        /*fin=*/true, static_cast<uint8_t>(WsOpcode::kContinuation),
        reinterpret_cast<const uint8_t*>(ann.data() + cut2), ann.size() - cut2);

    ASSERT_TRUE(SendAllTestSocket(cfd, f_t1.data(), f_t1.size()));
    ASSERT_TRUE(SendAllTestSocket(cfd, f_t2.data(), f_t2.size()));
    ASSERT_TRUE(SendAllTestSocket(cfd, f_ping.data(), f_ping.size()));
    ASSERT_TRUE(SendAllTestSocket(cfd, f_t3_empty.data(), f_t3_empty.size()));
    ASSERT_TRUE(SendAllTestSocket(cfd, f_t4.data(), f_t4.size()));

    // 2. Send binary Rotation2d gyro update (1.75 rad) split across 3 frames.
    const Nt4BinaryFrame gyro_msg{77, 0, static_cast<int32_t>(Nt4TypeId::kRaw),
                                  EncodeWpilibRotation2dStruct(1.75)};
    const auto mp = EncodeNt4DataFrame(gyro_msg);
    ASSERT_GT(mp.size(), 6u);
    const size_t bcut1 = mp.size() / 3u;
    const size_t bcut2 = (2u * mp.size()) / 3u;
    const auto f_b1 = EncodeRawServerWsFrame(
        /*fin=*/false, static_cast<uint8_t>(WsOpcode::kBinary), mp.data(), bcut1);
    const auto f_b2 = EncodeRawServerWsFrame(
        /*fin=*/false, static_cast<uint8_t>(WsOpcode::kContinuation),
        mp.data() + bcut1, bcut2 - bcut1);
    const auto f_b3 = EncodeRawServerWsFrame(
        /*fin=*/true, static_cast<uint8_t>(WsOpcode::kContinuation),
        mp.data() + bcut2, mp.size() - bcut2);

    ASSERT_TRUE(SendAllTestSocket(cfd, f_b1.data(), f_b1.size()));
    ASSERT_TRUE(SendAllTestSocket(cfd, f_b2.data(), f_b2.size()));
    ASSERT_TRUE(SendAllTestSocket(cfd, f_b3.data(), f_b3.size()));

    std::vector<uint8_t> rx;
    while (!stop_server.load(std::memory_order_acquire)) {
      uint8_t buf[4096];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      WsFrame f;
      while (TryDecodeWsFrame(rx, f)) {
        if (f.opcode == WsOpcode::kPong) {
          std::lock_guard lk(pong_mu);
          pong_payload.assign(f.payload.begin(), f.payload.end());
          got_pong.store(true, std::memory_order_release);
        }
      }
    }
    ::close(cfd);
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.use_imu_prior = true;
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  std::optional<gpu_apriltags::ImuPrior> prior;
  for (int i = 0; i < 80 && !(prior.has_value() && got_pong.load()); ++i) {
    prior = adapter.ImuPriorAt(steady_now_ns());
    if (!prior || !got_pong.load()) {
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
  }
  ASSERT_TRUE(prior.has_value())
      << "Fragmented announce + binary gyro frames were not reassembled";
  EXPECT_NEAR(prior->yaw_rad, 1.75, 1e-6);
  EXPECT_TRUE(got_pong.load());
  {
    std::lock_guard lk(pong_mu);
    EXPECT_EQ(pong_payload, "mid-frag");
  }
  EXPECT_EQ(connections_seen.load(std::memory_order_acquire), 1);
}

TEST(Nt4AdapterTest, MalformedAndOversizedFragmentedStreamsFailClosedAndReconnect) {
  int listen_fd = -1;
  uint16_t port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

  // Each bad connection sends one RFC 6455 fragmentation/size violation; the
  // adapter must disconnect immediately (never process corrupted frames) and
  // reconnect cleanly until the final valid session delivers a gyro sample.
  constexpr int kBadScenarios = 7;
  std::atomic<bool> stop_server{false};
  std::atomic<int> connections_seen{0};
  std::atomic<int> closed_bad_connections{0};

  std::thread server_thread([&]() {
    int conn_idx = 0;
    while (!stop_server.load(std::memory_order_acquire)) {
      const int cfd = AcceptAndUpgradeWs(listen_fd, stop_server);
      if (cfd < 0) break;
      const int idx = conn_idx++;
      connections_seen.fetch_add(1, std::memory_order_acq_rel);

      if (idx == 0) {
        // Unexpected continuation frame with no active fragmented message.
        const std::string body = "orphan";
        const auto f = EncodeRawServerWsFrame(
            /*fin=*/true, static_cast<uint8_t>(WsOpcode::kContinuation),
            reinterpret_cast<const uint8_t*>(body.data()), body.size());
        (void)SendAllTestSocket(cfd, f.data(), f.size());
      } else if (idx == 1) {
        // Interleaved binary frame while fragmented text message is in flight.
        const std::string part = "[{\"method\":";
        const auto f1 = EncodeRawServerWsFrame(
            /*fin=*/false, static_cast<uint8_t>(WsOpcode::kText),
            reinterpret_cast<const uint8_t*>(part.data()), part.size());
        const uint8_t b = 0x01u;
        const auto f2 = EncodeRawServerWsFrame(
            /*fin=*/true, static_cast<uint8_t>(WsOpcode::kBinary), &b, 1u);
        (void)SendAllTestSocket(cfd, f1.data(), f1.size());
        (void)SendAllTestSocket(cfd, f2.data(), f2.size());
      } else if (idx == 2) {
        // Interleaved text frame while fragmented binary message is in flight.
        const uint8_t b = 0x94u;
        const auto f1 = EncodeRawServerWsFrame(
            /*fin=*/false, static_cast<uint8_t>(WsOpcode::kBinary), &b, 1u);
        const std::string t = "[]";
        const auto f2 = EncodeRawServerWsFrame(
            /*fin=*/true, static_cast<uint8_t>(WsOpcode::kText),
            reinterpret_cast<const uint8_t*>(t.data()), t.size());
        (void)SendAllTestSocket(cfd, f1.data(), f1.size());
        (void)SendAllTestSocket(cfd, f2.data(), f2.size());
      } else if (idx == 3) {
        // Fragmented Ping control frame (FIN must be true per RFC 6455 §5.5).
        const std::string p = "bad";
        const auto f = EncodeRawServerWsFrame(
            /*fin=*/false, static_cast<uint8_t>(WsOpcode::kPing),
            reinterpret_cast<const uint8_t*>(p.data()), p.size());
        (void)SendAllTestSocket(cfd, f.data(), f.size());
      } else if (idx == 4) {
        // Fragmented Pong control frame.
        const std::string p = "bad";
        const auto f = EncodeRawServerWsFrame(
            /*fin=*/false, static_cast<uint8_t>(WsOpcode::kPong),
            reinterpret_cast<const uint8_t*>(p.data()), p.size());
        (void)SendAllTestSocket(cfd, f.data(), f.size());
      } else if (idx == 5) {
        // Fragmented Close control frame.
        const auto f = EncodeRawServerWsFrame(
            /*fin=*/false, static_cast<uint8_t>(WsOpcode::kClose), nullptr, 0u);
        (void)SendAllTestSocket(cfd, f.data(), f.size());
      } else if (idx == 6) {
        // Oversized fragmented message exceeding kMaxReassembledWsMessageBytes.
        const size_t half = kMaxReassembledWsMessageBytes / 2u;
        const size_t overflow_chunk =
            kMaxReassembledWsMessageBytes - half + 1u;
        std::vector<uint8_t> part1(half, static_cast<uint8_t>('a'));
        std::vector<uint8_t> part2(overflow_chunk, static_cast<uint8_t>('b'));
        const auto f1 = EncodeRawServerWsFrame(
            /*fin=*/false, static_cast<uint8_t>(WsOpcode::kText), part1.data(),
            part1.size());
        const auto f2 = EncodeRawServerWsFrame(
            /*fin=*/true, static_cast<uint8_t>(WsOpcode::kContinuation),
            part2.data(), part2.size());
        (void)SendAllTestSocket(cfd, f1.data(), f1.size());
        (void)SendAllTestSocket(cfd, f2.data(), f2.size());
      } else {
        // Clean recovery session: valid announce + gyro sample must succeed
        // with zero residual fragment state from prior broken sessions.
        const std::string ann = nlohmann::json::array({{
            {"method", "announce"},
            {"params",
             {{"name", "/vision/gyro_rotation2d"},
              {"id", 88},
              {"type", "struct:Rotation2d"}}},
        }}).dump();
        const auto ann_ws = EncodeRawServerWsFrame(
            /*fin=*/true, static_cast<uint8_t>(WsOpcode::kText),
            reinterpret_cast<const uint8_t*>(ann.data()), ann.size());
        const Nt4BinaryFrame gyro_msg{
            88, 0, static_cast<int32_t>(Nt4TypeId::kRaw),
            EncodeWpilibRotation2dStruct(0.85)};
        const auto g_mp = EncodeNt4DataFrame(gyro_msg);
        const auto g_ws = EncodeRawServerWsFrame(
            /*fin=*/true, static_cast<uint8_t>(WsOpcode::kBinary), g_mp.data(),
            g_mp.size());
        (void)SendAllTestSocket(cfd, ann_ws.data(), ann_ws.size());
        (void)SendAllTestSocket(cfd, g_ws.data(), g_ws.size());
      }

      // Wait until the client closes the bad connection (or stop_server fires).
      uint8_t buf[4096];
      bool client_closed = false;
      while (!stop_server.load(std::memory_order_acquire)) {
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) {
          client_closed = true;
          break;
        }
        if (n < 0) {
          if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
            continue;
          }
          client_closed = true;
          break;
        }
      }
      if (idx < kBadScenarios && client_closed) {
        closed_bad_connections.fetch_add(1, std::memory_order_acq_rel);
      }
      ::close(cfd);
    }
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.use_imu_prior = true;
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  std::optional<gpu_apriltags::ImuPrior> prior;
  for (int i = 0; i < 200; ++i) {
    if (connections_seen.load(std::memory_order_acquire) >=
        kBadScenarios + 1) {
      prior = adapter.ImuPriorAt(steady_now_ns());
      if (prior.has_value()) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_EQ(closed_bad_connections.load(std::memory_order_acquire),
            kBadScenarios)
      << "Every malformed/oversized WS stream must fail closed and disconnect";
  EXPECT_GE(connections_seen.load(std::memory_order_acquire),
            kBadScenarios + 1);
  ASSERT_TRUE(prior.has_value())
      << "Adapter failed to recover cleanly after malformed WS disconnects";
  EXPECT_NEAR(prior->yaw_rad, 0.85, 1e-6);
}

TEST(Nt4AdapterTest, SimRobotPoseSubscribesOnlyInDemoModeAndDecodesPose3dAnd2d) {
  auto run_scenario = [](bool demo_mode, bool replay_mode,
                         const std::string& custom_topic, bool send_pose2d,
                         bool& saw_sim_sub_out,
                         std::optional<Pose3d>& decoded_out) {
    saw_sim_sub_out = false;
    decoded_out.reset();
    const std::string expected_topic =
        custom_topic.empty() ? "/vision/sim/robot_pose" : custom_topic;

    int listen_fd = -1;
    uint16_t port = 0;
    ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

    std::atomic<bool> stop_server{false};
    std::atomic<bool> saw_sim_sub{false};
    std::thread server_thread([&]() {
      const int cfd = AcceptAndUpgradeWs(listen_fd, stop_server);
      if (cfd < 0) return;
      timeval tv{.tv_sec = 0, .tv_usec = 50000};
      ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

      // Announce sim pose topic unconditionally so we verify that live/replay
      // mode ignores even unsolicited inbound pose packets fail-closed.
      const std::string topic_type =
          send_pose2d ? "struct:Pose2d" : "struct:Pose3d";
      const std::string ann = nlohmann::json::array({
          {{"method", "announce"},
           {"params",
            {{"name", expected_topic}, {"id", 77}, {"type", topic_type}}}},
      }).dump();
      const auto ann_ws = EncodeRawServerWsFrame(
          true, static_cast<uint8_t>(WsOpcode::kText),
          reinterpret_cast<const uint8_t*>(ann.data()), ann.size());
      (void)SendAllTestSocket(cfd, ann_ws.data(), ann_ws.size());

      // Send a bad NaN pose first, then a valid pose.
      Pose3d bad_pose{};
      bad_pose.x_m = std::numeric_limits<double>::quiet_NaN();
      const auto bad_bytes = EncodeWpilibPose3dStruct(bad_pose);
      const auto bad_mp = EncodeNt4DataFrame(Nt4BinaryFrame{
          77, 0, static_cast<int32_t>(Nt4TypeId::kRaw), bad_bytes});
      const auto bad_ws = EncodeRawServerWsFrame(
          true, static_cast<uint8_t>(WsOpcode::kBinary), bad_mp.data(),
          bad_mp.size());
      (void)SendAllTestSocket(cfd, bad_ws.data(), bad_ws.size());

      const std::vector<uint8_t> good_bytes =
          send_pose2d
              ? EncodeWpilibPose2dStruct(Pose2d{3.4, 2.75, 0.35})
              : EncodeWpilibPose3dStruct(
                    Pose3d::FromSE3(MakeFieldRobotPose(3.4, 2.75, 0.35, 0.12)));
      const auto good_mp = EncodeNt4DataFrame(Nt4BinaryFrame{
          77, 0, static_cast<int32_t>(Nt4TypeId::kRaw), good_bytes});
      const auto good_ws = EncodeRawServerWsFrame(
          true, static_cast<uint8_t>(WsOpcode::kBinary), good_mp.data(),
          good_mp.size());
      (void)SendAllTestSocket(cfd, good_ws.data(), good_ws.size());

      std::vector<uint8_t> rx;
      uint8_t buf[4096];
      while (!stop_server.load(std::memory_order_acquire)) {
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0) {
          if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
            continue;
          }
          break;
        }
        rx.insert(rx.end(), buf, buf + n);
        WsFrame wf;
        while (TryDecodeWsFrame(rx, wf)) {
          if (wf.opcode == WsOpcode::kText) {
            auto j = nlohmann::json::parse(wf.payload.begin(), wf.payload.end(),
                                           nullptr, false);
            if (!j.is_array()) continue;
            for (const auto& item : j) {
              if (item.value("method", "") == "subscribe" &&
                  item.contains("params") &&
                  item["params"].contains("topics")) {
                for (const auto& t : item["params"]["topics"]) {
                  if (t.is_string() && t.get<std::string>() == expected_topic) {
                    saw_sim_sub.store(true, std::memory_order_release);
                  }
                }
              }
            }
          }
        }
      }
      ::close(cfd);
    });

    NetworkTablesConfig cfg;
    cfg.server_host = "127.0.0.1";
    cfg.server_port = port;
    cfg.demo_mode = demo_mode;
    cfg.replay_mode = replay_mode;
    cfg.sim_robot_pose_topic = custom_topic;
    cfg.reconnect_interval_ms = 50;
    NetworkTablesAdapter adapter(cfg);
    MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
    adapter.Start();

    for (int i = 0; i < 80; ++i) {
      if (demo_mode && !replay_mode) {
        decoded_out = adapter.SimRobotPoseAt(steady_now_ns());
        if (decoded_out.has_value() && saw_sim_sub.load(std::memory_order_acquire)) {
          break;
        }
      } else if (adapter.is_connected() && i >= 12) {
        decoded_out = adapter.SimRobotPoseAt(steady_now_ns());
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    saw_sim_sub_out = saw_sim_sub.load(std::memory_order_acquire);
  };

  // 1. Demo mode subscribes to default /vision/sim/robot_pose and decodes Pose3d.
  {
    bool saw_sub = false;
    std::optional<Pose3d> pose;
    run_scenario(/*demo_mode=*/true, /*replay_mode=*/false, "", false, saw_sub,
                 pose);
    EXPECT_TRUE(saw_sub);
    ASSERT_TRUE(pose.has_value());
    EXPECT_NEAR(pose->x_m, 3.4, 1e-6);
    EXPECT_NEAR(pose->y_m, 2.75, 1e-6);
    EXPECT_NEAR(pose->z_m, 0.12, 1e-6);
    EXPECT_NEAR(pose->ToPose2d().yaw_rad, 0.35, 1e-5);
  }

  // 2. Custom topic override with struct:Pose2d promotes cleanly to Pose3d.
  {
    bool saw_sub = false;
    std::optional<Pose3d> pose;
    run_scenario(/*demo_mode=*/true, /*replay_mode=*/false,
                 "/AdvantageKit/Sim/TruePose", true, saw_sub, pose);
    EXPECT_TRUE(saw_sub);
    ASSERT_TRUE(pose.has_value());
    EXPECT_NEAR(pose->x_m, 3.4, 1e-6);
    EXPECT_NEAR(pose->y_m, 2.75, 1e-6);
    EXPECT_NEAR(pose->z_m, 0.0, 1e-6);
    EXPECT_NEAR(pose->ToPose2d().yaw_rad, 0.35, 1e-5);
  }

  // 3. Live competition mode NEVER subscribes and rejects unsolicited sim poses.
  {
    bool saw_sub = false;
    std::optional<Pose3d> pose;
    run_scenario(/*demo_mode=*/false, /*replay_mode=*/false, "", false, saw_sub,
                 pose);
    EXPECT_FALSE(saw_sub);
    EXPECT_FALSE(pose.has_value());
  }

  // 4. Replay mode NEVER subscribes even if demo_mode is set.
  {
    bool saw_sub = false;
    std::optional<Pose3d> pose;
    run_scenario(/*demo_mode=*/true, /*replay_mode=*/true, "", false, saw_sub,
                 pose);
    EXPECT_FALSE(saw_sub);
    EXPECT_FALSE(pose.has_value());
  }
}


TEST(Nt4WireTest, TeamNumberBoundsPrefixNormalizationAndArrayHints) {
  EXPECT_EQ(TeamNumberToRoboRioIp(1), "10.0.1.2");
  EXPECT_EQ(TeamNumberToRoboRioIp(25599), "10.255.99.2");
  EXPECT_EQ(TeamNumberToRoboRioIp(25600), "127.0.0.1");
  EXPECT_EQ(TeamNumberToRoboRioIp(99999), "127.0.0.1");
  EXPECT_EQ(TeamNumberToRoboRioIp(-5), "127.0.0.1");

  EXPECT_EQ(NormalizeNt4TablePrefix(""), "/vision");
  EXPECT_EQ(NormalizeNt4TablePrefix("/"), "/vision");
  EXPECT_EQ(NormalizeNt4TablePrefix("///"), "/vision");
  EXPECT_EQ(NormalizeNt4TablePrefix("vision/"), "/vision");
  EXPECT_EQ(NormalizeNt4TablePrefix("//custom/sub///"), "/custom/sub");

  NetworkTablesConfig cfg;
  cfg.enabled = false;
  cfg.table_prefix = "///custom///";
  NetworkTablesAdapter adapter(cfg);
  EXPECT_EQ(adapter.GetConfig().table_prefix, "/custom");

  cfg.table_prefix = "///";
  adapter.Reconfigure(cfg);
  EXPECT_EQ(adapter.GetConfig().table_prefix, "/vision");

  // MpReader respects hint_type_id for kBooleanArray (empty & non-empty) and
  // kDoubleArray even when elements are msgpack integers.
  {
    Nt4BinaryFrame bframe{7, 100, static_cast<int32_t>(Nt4TypeId::kBooleanArray),
                          std::vector<bool>{true, false, true}};
    Nt4BinaryFrame bempty{8, 101, static_cast<int32_t>(Nt4TypeId::kBooleanArray),
                          std::vector<bool>{}};
    auto raw = EncodeNt4DataFrame(bframe);
    auto raw2 = EncodeNt4DataFrame(bempty);
    raw.insert(raw.end(), raw2.begin(), raw2.end());

    std::vector<Nt4BinaryFrame> decoded;
    ASSERT_TRUE(DecodeNt4DataFrames(raw.data(), raw.size(), decoded));
    ASSERT_EQ(decoded.size(), 2u);
    ASSERT_TRUE(std::holds_alternative<std::vector<bool>>(decoded[0].value));
    EXPECT_EQ(std::get<std::vector<bool>>(decoded[0].value),
              (std::vector<bool>{true, false, true}));
    ASSERT_TRUE(std::holds_alternative<std::vector<bool>>(decoded[1].value));
    EXPECT_TRUE(std::get<std::vector<bool>>(decoded[1].value).empty());
  }
  {
    // Hand-craft a kDoubleArray frame whose msgpack array elements are fixints
    // [1, 2]: MpReader must decode them as std::vector<double> via hint_type_id.
    std::vector<uint8_t> mp = {
        0x94u,  // 4-element frame
        0x09u,  // topic_id = 9
        0x64u,  // timestamp_us = 100
        static_cast<uint8_t>(Nt4TypeId::kDoubleArray),
        0x92u,  // 2-element array
        0x01u,  // fixint 1
        0x02u,  // fixint 2
    };
    std::vector<Nt4BinaryFrame> decoded;
    ASSERT_TRUE(DecodeNt4DataFrames(mp.data(), mp.size(), decoded));
    ASSERT_EQ(decoded.size(), 1u);
    ASSERT_TRUE(std::holds_alternative<std::vector<double>>(decoded[0].value));
    const auto& vals = std::get<std::vector<double>>(decoded[0].value);
    ASSERT_EQ(vals.size(), 2u);
    EXPECT_DOUBLE_EQ(vals[0], 1.0);
    EXPECT_DOUBLE_EQ(vals[1], 2.0);
  }
}

TEST(Nt4AdapterTest, ReconfigureSendsGracefulUnpublishAndFreshWsKey) {
  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(listen_fd, 0);
  int one = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
            0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen),
            0);
  const uint16_t port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(listen_fd, 4), 0);
  MakeNonBlocking(listen_fd);

  std::atomic<bool> stop_server{false};
  std::mutex mu;
  std::vector<std::string> seen_ws_keys;
  int first_conn_unpublishes = 0;
  int connections = 0;
  bool first_conn_ready = false;

  std::thread server_thread([&]() {
    while (!stop_server.load(std::memory_order_acquire)) {
      int cfd = ::accept(listen_fd, nullptr, nullptr);
      if (cfd < 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }
      timeval tv{.tv_sec = 0, .tv_usec = 100000};
      ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      std::string req;
      char hbuf[1024];
      while (req.find("\r\n\r\n") == std::string::npos) {
        const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
        if (n <= 0) break;
        req.append(hbuf, static_cast<size_t>(n));
      }
      const auto kpos = req.find("Sec-WebSocket-Key: ");
      if (kpos == std::string::npos) {
        ::close(cfd);
        continue;
      }
      const auto kend = req.find("\r\n", kpos);
      const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
      int conn_idx = 0;
      {
        std::lock_guard lk(mu);
        seen_ws_keys.push_back(key);
        conn_idx = connections++;
      }
      const std::string accept_key = ComputeWebSocketAcceptKey(key);
      const std::string resp =
          "HTTP/1.1 101 Switching Protocols\r\n"
          "Upgrade: websocket\r\n"
          "Connection: Upgrade\r\n"
          "Sec-WebSocket-Accept: " +
          accept_key + "\r\n\r\n";
      (void)SendAllTestSocket(cfd, reinterpret_cast<const uint8_t*>(resp.data()),
                              resp.size());

      std::vector<uint8_t> rx;
      uint8_t buf[4096];
      while (!stop_server.load(std::memory_order_acquire)) {
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0) {
          if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
            continue;
          }
          break;
        }
        rx.insert(rx.end(), buf, buf + n);
        WsFrame wf;
        while (TryDecodeWsFrame(rx, wf)) {
          if (wf.opcode == WsOpcode::kText) {
            auto arr = nlohmann::json::parse(
                std::string(wf.payload.begin(), wf.payload.end()), nullptr,
                false);
            if (arr.is_array()) {
              std::lock_guard lk(mu);
              for (const auto& item : arr) {
                const auto method = item.value("method", std::string());
                if (conn_idx == 0 && method == "publish") {
                  first_conn_ready = true;
                } else if (conn_idx == 0 && method == "unpublish") {
                  first_conn_unpublishes++;
                }
              }
            }
          } else if (wf.opcode == WsOpcode::kClose) {
            goto close_conn;
          }
        }
      }
    close_conn:
      ::close(cfd);
    }
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  for (int i = 0; i < 100; ++i) {
    {
      std::lock_guard lk(mu);
      if (first_conn_ready) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  {
    std::lock_guard lk(mu);
    ASSERT_TRUE(first_conn_ready);
  }

  // Reconfigure must emit graceful "unpublish" for non-retained topics
  // (/demo, /replay, /source) before closing socket, and reconnect with a
  // newly generated random Sec-WebSocket-Key.
  cfg.table_prefix = "/vision2";
  adapter.Reconfigure(cfg);

  for (int i = 0; i < 100; ++i) {
    {
      std::lock_guard lk(mu);
      if (connections >= 2 && first_conn_unpublishes > 0) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  std::lock_guard lk(mu);
  EXPECT_GE(first_conn_unpublishes, 3)
      << "Reconfigure() must unpublish active non-retained topics before drop";
  ASSERT_GE(seen_ws_keys.size(), 2u);
  EXPECT_NE(seen_ws_keys[0], seen_ws_keys[1])
      << "Each WebSocket handshake must use a fresh random Sec-WebSocket-Key";
  EXPECT_NE(seen_ws_keys[0], "dmlzaW9uLW50NC1jbGllbnQ=");
}

TEST(Nt4AdapterTest, HealthLeakNumericTrustGatesAndRfc6455RttValidation) {
  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(listen_fd, 0);
  int one = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  ASSERT_EQ(::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
            0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen),
            0);
  const uint16_t port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(listen_fd, 4), 0);
  MakeNonBlocking(listen_fd);

  std::atomic<bool> stop_server{false};
  std::atomic<int64_t> fake_now_ns{10'000'000'000LL};
  std::atomic<bool> send_bad_rtt{true};
  std::mutex mu;
  int conn_attempt = 0;
  int masked_disconnects = 0;
  std::map<int32_t, std::string> pub_names;
  bool latest_healthy = true;
  int healthy_updates = 0;
  std::vector<VisionObservationWire> cam_obs;
  std::vector<VisionObservationWire> fused_obs;

  std::thread server_thread([&]() {
    while (!stop_server.load(std::memory_order_acquire)) {
      int cfd = ::accept(listen_fd, nullptr, nullptr);
      if (cfd < 0) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        continue;
      }
      timeval tv{.tv_sec = 0, .tv_usec = 80000};
      ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      std::string req;
      char hbuf[1024];
      while (req.find("\r\n\r\n") == std::string::npos) {
        const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
        if (n <= 0) break;
        req.append(hbuf, static_cast<size_t>(n));
      }
      const auto kpos = req.find("Sec-WebSocket-Key: ");
      if (kpos == std::string::npos) {
        ::close(cfd);
        continue;
      }
      const auto kend = req.find("\r\n", kpos);
      const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
      const std::string accept_key = ComputeWebSocketAcceptKey(key);
      int idx = 0;
      {
        std::lock_guard lk(mu);
        idx = conn_attempt++;
      }

      if (idx == 0) {
        // Attempt 0: HTTP 200 containing "101" in an unrelated header MUST be
        // rejected (only HTTP/1.1 101 status line is valid).
        const std::string bad_resp =
            "HTTP/1.1 200 OK\r\n"
            "X-Fake-Code: 101\r\n"
            "Sec-WebSocket-Accept: " +
            accept_key + "\r\n\r\n";
        (void)SendAllTestSocket(
            cfd, reinterpret_cast<const uint8_t*>(bad_resp.data()),
            bad_resp.size());
        ::close(cfd);
        continue;
      }

      const std::string resp =
          "HTTP/1.1 101 Switching Protocols\r\n"
          "Upgrade: websocket\r\n"
          "Connection: Upgrade\r\n"
          "Sec-WebSocket-Accept: " +
          accept_key + "\r\n\r\n";
      (void)SendAllTestSocket(cfd, reinterpret_cast<const uint8_t*>(resp.data()),
                              resp.size());

      if (idx == 1) {
        // Attempt 1: RFC 6455 §5.1 masked server-to-client frame MUST be
        // rejected with immediate disconnect.
        const std::string txt = "[]";
        auto masked_ws = EncodeWsFrame(
            WsOpcode::kText, reinterpret_cast<const uint8_t*>(txt.data()),
            txt.size(), /*masked=*/true);
        (void)SendAllTestSocket(cfd, masked_ws.data(), masked_ws.size());
        uint8_t buf[256];
        while (!stop_server.load(std::memory_order_acquire)) {
          const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
          if (n == 0) {
            std::lock_guard lk(mu);
            masked_disconnects++;
            break;
          }
          if (n < 0 && errno != EINTR && errno != EAGAIN &&
              errno != EWOULDBLOCK) {
            std::lock_guard lk(mu);
            masked_disconnects++;
            break;
          }
        }
        ::close(cfd);
        continue;
      }

      // Attempt 2: normal connection verifying malformed RTT pongs, health
      // leak, numeric/trust gates, and Tag 0 padding.
      std::vector<uint8_t> rx;
      uint8_t buf[4096];
      while (!stop_server.load(std::memory_order_acquire)) {
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0) {
          if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
            continue;
          }
          break;
        }
        rx.insert(rx.end(), buf, buf + n);
        WsFrame wf;
        while (TryDecodeWsFrame(rx, wf)) {
          if (wf.opcode == WsOpcode::kText) {
            auto arr = nlohmann::json::parse(
                std::string(wf.payload.begin(), wf.payload.end()), nullptr,
                false);
            if (arr.is_array()) {
              std::lock_guard lk(mu);
              for (const auto& item : arr) {
                if (item.value("method", "") == "publish" &&
                    item.contains("params")) {
                  pub_names[item["params"].value("pubuid", 0)] =
                      item["params"].value("name", "");
                }
              }
            }
          } else if (wf.opcode == WsOpcode::kBinary) {
            std::vector<Nt4BinaryFrame> dfs;
            if (!DecodeNt4DataFrames(wf.payload.data(), wf.payload.size(), dfs)) {
              continue;
            }
            for (const auto& df : dfs) {
              if (df.topic_id == kNt4RttSyncTopicId &&
                  std::holds_alternative<int64_t>(df.value)) {
                const int64_t client_tx = std::get<int64_t>(df.value);
                Nt4BinaryFrame pong;
                pong.topic_id = kNt4RttSyncTopicId;
                pong.type_id = static_cast<int32_t>(Nt4TypeId::kInt);
                if (send_bad_rtt.load(std::memory_order_acquire)) {
                  // Malformed future client_tx_us (> rx_us) & non-positive
                  // server timestamp MUST be discarded.
                  pong.timestamp_us = 500'000LL;
                  pong.value = client_tx + 5'000'000LL;
                } else {
                  pong.timestamp_us = client_tx + 1'000'000LL;
                  pong.value = client_tx;
                }
                auto mp = EncodeNt4DataFrame(pong);
                auto ws = EncodeWsFrame(WsOpcode::kBinary, mp.data(), mp.size(),
                                        false);
                (void)SendAllTestSocket(cfd, ws.data(), ws.size());
              } else {
                std::lock_guard lk(mu);
                const auto it = pub_names.find(static_cast<int32_t>(df.topic_id));
                if (it == pub_names.end()) continue;
                if (it->second == "/vision/healthy" &&
                    std::holds_alternative<bool>(df.value)) {
                  latest_healthy = std::get<bool>(df.value);
                  healthy_updates++;
                } else if (it->second == "/vision/cam0/observation" &&
                           std::holds_alternative<std::vector<uint8_t>>(
                               df.value)) {
                  const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                  if (auto o = DecodeWpilibVisionObservationStruct(raw.data(),
                                                                   raw.size())) {
                    cam_obs.push_back(*o);
                  }
                } else if (it->second == "/vision/fused/observation" &&
                           std::holds_alternative<std::vector<uint8_t>>(
                               df.value)) {
                  const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                  if (auto o = DecodeWpilibVisionObservationStruct(raw.data(),
                                                                   raw.size())) {
                    fused_obs.push_back(*o);
                  }
                }
              }
            }
          }
        }
      }
      ::close(cfd);
    }
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.clock_fn = [&]() { return fake_now_ns.load(std::memory_order_acquire); };
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  // Wait until attempt 2 connects (proving attempt 0's HTTP 200 and attempt 1's
  // masked server frame were both rejected).
  for (int i = 0; i < 120; ++i) {
    fake_now_ns.fetch_add(20'000'000LL, std::memory_order_acq_rel);
    {
      std::lock_guard lk(mu);
      if (conn_attempt >= 3 && adapter.is_connected()) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  {
    std::lock_guard lk(mu);
    ASSERT_GE(conn_attempt, 3);
    EXPECT_EQ(masked_disconnects, 1);
  }
  // While server replies with malformed RTT pongs, clock_synced() MUST stay false.
  for (int i = 0; i < 10; ++i) {
    fake_now_ns.fetch_add(25'000'000LL, std::memory_order_acq_rel);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_FALSE(adapter.clock_synced());

  // Switch to valid RTT replies -> clock_synced() becomes true.
  send_bad_rtt.store(false, std::memory_order_release);
  for (int i = 0; i < 100 && !adapter.clock_synced(); ++i) {
    fake_now_ns.fetch_add(25'000'000LL, std::memory_order_acq_rel);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(adapter.clock_synced());

  // 1. Health leak check: establish healthy roster with cam0, then publish a
  //    frame with result.success=true and status.healthy=false -> /vision/healthy
  //    MUST transition to false.
  adapter.SetCameraHealthSets({}, {}, {"cam0"});
  FrameResult fr_unhealthy;
  fr_unhealthy.camera_name = "cam0";
  fr_unhealthy.capture_time_ns = fake_now_ns.load(std::memory_order_acquire);
  fr_unhealthy.success = true;
  CameraTelemetry tel_bad;
  tel_bad.healthy = false;
  adapter.PublishFrame(fr_unhealthy, tel_bad);
  for (int i = 0; i < 60; ++i) {
    {
      std::lock_guard lk(mu);
      if (!latest_healthy) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  {
    std::lock_guard lk(mu);
    EXPECT_FALSE(latest_healthy)
        << "status.healthy=false must erase camera from valid_extrinsics_cameras_";
  }

  // 2. Numeric & pose_trust publication gates + Tag 0 padding (-1 trailing).
  CameraTelemetry tel_ok;
  tel_ok.healthy = true;

  // 2a. Untrusted pose_trust ("uncalibrated") MUST gate obs.valid = false.
  FrameResult fr_untrusted;
  fr_untrusted.camera_name = "cam0";
  fr_untrusted.capture_time_ns = fake_now_ns.fetch_add(10'000'000LL);
  fr_untrusted.success = true;
  fr_untrusted.pose.valid = true;
  fr_untrusted.pose.pose_3d = Pose3d{1.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0};
  fr_untrusted.pose.x_std_m = 0.05;
  fr_untrusted.pose.y_std_m = 0.05;
  fr_untrusted.pose.yaw_std_rad = 0.02;
  fr_untrusted.pose.tag_count = 1;
  fr_untrusted.pose_trust = "uncalibrated";
  adapter.PublishFrame(fr_untrusted, tel_ok);

  // 2b. NaN pose / non-positive stddev MUST gate obs.valid = false.
  FrameResult fr_nan = fr_untrusted;
  fr_nan.capture_time_ns = fake_now_ns.fetch_add(10'000'000LL);
  fr_nan.pose_trust = "multi_tag";
  fr_nan.pose.pose_3d.x_m = std::numeric_limits<double>::quiet_NaN();
  adapter.PublishFrame(fr_nan, tel_ok);

  // 2c. Valid Tag 0 observation MUST publish obs.valid = true with tag_ids[0]=0
  //     and trailing unused slots padded with -1.
  FrameResult fr_tag0 = fr_untrusted;
  fr_tag0.capture_time_ns = fake_now_ns.fetch_add(10'000'000LL);
  fr_tag0.pose_trust = "single_tag_low_trust";
  TagDetection td0;
  td0.tag_id = 0;
  td0.valid = true;
  fr_tag0.tags.push_back(td0);
  adapter.PublishFrame(fr_tag0, tel_ok);

  // 2d. Fused pose with NaN stddev MUST gate obs.valid = false; valid Tag 0
  //     fused pose MUST publish valid = true with -1 padding.
  FusedPoseUpdate fused_bad;
  fused_bad.valid = true;
  fused_bad.timestamp_ns = fake_now_ns.fetch_add(10'000'000LL);
  fused_bad.pose_3d = Pose3d{2.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0};
  fused_bad.x_std_m = 0.0;  // Non-positive stddev
  fused_bad.y_std_m = 0.05;
  fused_bad.yaw_std_rad = 0.02;
  fused_bad.tag_count = 1;
  fused_bad.tag_ids = {0};
  adapter.PublishFusedPose(fused_bad);

  FusedPoseUpdate fused_ok = fused_bad;
  fused_ok.timestamp_ns = fake_now_ns.fetch_add(10'000'000LL);
  fused_ok.x_std_m = 0.04;
  adapter.PublishFusedPose(fused_ok);

  for (int i = 0; i < 80; ++i) {
    {
      std::lock_guard lk(mu);
      if (cam_obs.size() >= 4u && fused_obs.size() >= 2u) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }

  std::lock_guard lk(mu);
  ASSERT_GE(cam_obs.size(), 4u);
  EXPECT_FALSE(cam_obs[1].valid) << "uncalibrated pose_trust must not be valid";
  EXPECT_FALSE(cam_obs[2].valid) << "NaN pose must not be valid";
  EXPECT_TRUE(cam_obs[3].valid);
  EXPECT_EQ(cam_obs[3].tag_ids[0], 0);
  EXPECT_EQ(cam_obs[3].tag_ids[1], -1);

  ASSERT_GE(fused_obs.size(), 2u);
  EXPECT_FALSE(fused_obs[0].valid) << "non-positive stddev must not be valid";
  EXPECT_TRUE(fused_obs[1].valid);
  EXPECT_EQ(fused_obs[1].tag_ids[0], 0);
  EXPECT_EQ(fused_obs[1].tag_ids[1], -1);
}

TEST(Nt4AdapterTest, ImuPriorDisabledByDefaultIgnoresGyroAndTogglesViaReconfigure) {
  int listen_fd = -1;
  uint16_t port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

  std::atomic<bool> stop_server{false};
  std::atomic<int> connections{0};
  std::mutex mu;
  std::vector<bool> conn_saw_gyro_sub;

  std::thread server_thread([&]() {
    while (!stop_server.load(std::memory_order_acquire)) {
      const int cfd = AcceptAndUpgradeWs(listen_fd, stop_server);
      if (cfd < 0) break;
      const int conn_idx = connections.fetch_add(1, std::memory_order_acq_rel);

      // Push unsolicited gyro announce + sample immediately on every session
      // to verify fail-closed ignoring when use_imu_prior == false.
      const std::string ann = nlohmann::json::array({{
          {"method", "announce"},
          {"params",
           {{"name", "/vision/gyro_rotation2d"},
            {"id", 91},
            {"type", "struct:Rotation2d"}}},
      }}).dump();
      const auto ann_ws = EncodeWsFrame(
          WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann.data()),
          ann.size(), false);
      const Nt4BinaryFrame gyro_msg{91, 0, static_cast<int32_t>(Nt4TypeId::kRaw),
                                    EncodeWpilibRotation2dStruct(1.45)};
      const auto g_mp = EncodeNt4DataFrame(gyro_msg);
      const auto g_ws =
          EncodeWsFrame(WsOpcode::kBinary, g_mp.data(), g_mp.size(), false);
      (void)SendAllTestSocket(cfd, ann_ws.data(), ann_ws.size());
      (void)SendAllTestSocket(cfd, g_ws.data(), g_ws.size());

      bool saw_gyro_sub = false;
      std::vector<uint8_t> rx;
      uint8_t buf[4096];
      while (!stop_server.load(std::memory_order_acquire)) {
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0) {
          if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
            continue;
          }
          break;
        }
        rx.insert(rx.end(), buf, buf + n);
        WsFrame f;
        while (TryDecodeWsFrame(rx, f)) {
          if (f.opcode == WsOpcode::kText) {
            try {
              const auto arr = nlohmann::json::parse(f.payload.begin(),
                                                     f.payload.end());
              if (arr.is_array()) {
                for (const auto& msg : arr) {
                  if (msg.value("method", "") == "subscribe" &&
                      msg.contains("params") &&
                      msg["params"].contains("topics")) {
                    for (const auto& t : msg["params"]["topics"]) {
                      const std::string name = t.get<std::string>();
                      if (name.find("gyro") != std::string::npos) {
                        saw_gyro_sub = true;
                      }
                    }
                  }
                }
              }
            } catch (...) {
            }
          }
        }
      }
      {
        std::lock_guard lk(mu);
        if (static_cast<size_t>(conn_idx) >= conn_saw_gyro_sub.size()) {
          conn_saw_gyro_sub.resize(static_cast<size_t>(conn_idx) + 1, false);
        }
        conn_saw_gyro_sub[static_cast<size_t>(conn_idx)] = saw_gyro_sub;
      }
      ::close(cfd);
    }
  });

  // 1. Default NetworkTablesConfig MUST have use_imu_prior == false.
  NetworkTablesConfig cfg;
  EXPECT_FALSE(cfg.use_imu_prior);
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  EXPECT_FALSE(adapter.imu_prior_enabled());
  adapter.Start();

  for (int i = 0; i < 60 && !adapter.is_connected(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(adapter.is_connected());
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  EXPECT_TRUE(adapter.gyro_history().empty());
  EXPECT_FALSE(adapter.ImuPriorAt(steady_now_ns()).has_value());
  EXPECT_FALSE(adapter.LatestImuPrior().has_value());

  // 2. Reconfigure with use_imu_prior = true -> subscribes and serves prior.
  cfg.use_imu_prior = true;
  adapter.Reconfigure(cfg);
  EXPECT_TRUE(adapter.imu_prior_enabled());
  std::optional<gpu_apriltags::ImuPrior> prior;
  for (int i = 0; i < 80 && !prior.has_value(); ++i) {
    prior = adapter.ImuPriorAt(steady_now_ns());
    if (!prior) std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(prior.has_value());
  EXPECT_NEAR(prior->yaw_rad, 1.45, 1e-6);

  // 3. Reconfigure back to use_imu_prior = false -> immediately clears history
  //    and stops subscribing/serving priors.
  cfg.use_imu_prior = false;
  adapter.Reconfigure(cfg);
  EXPECT_FALSE(adapter.imu_prior_enabled());
  EXPECT_TRUE(adapter.gyro_history().empty());
  EXPECT_FALSE(adapter.ImuPriorAt(steady_now_ns()).has_value());
  for (int i = 0; i < 80 && connections.load(std::memory_order_acquire) < 3;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(80));
  EXPECT_TRUE(adapter.gyro_history().empty());
  EXPECT_FALSE(adapter.ImuPriorAt(steady_now_ns()).has_value());

  adapter.Stop();
  stop_server.store(true, std::memory_order_release);
  ::shutdown(listen_fd, SHUT_RDWR);
  if (server_thread.joinable()) server_thread.join();

  std::lock_guard lk(mu);
  ASSERT_GE(conn_saw_gyro_sub.size(), 3u);
  EXPECT_FALSE(conn_saw_gyro_sub[0])
      << "Default config must not subscribe to gyro topics";
  EXPECT_TRUE(conn_saw_gyro_sub[1])
      << "Enabled use_imu_prior must subscribe to gyro topics";
  EXPECT_FALSE(conn_saw_gyro_sub[2])
      << "Disabled use_imu_prior must stop subscribing to gyro topics";
}

TEST(Nt4AdapterTest, SubscribesFmsInfoTopicsParsesControlWordAndResetsOnDisconnect) {
  int listen_fd = -1;
  uint16_t port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

  std::atomic<bool> stop_server{false};
  std::atomic<bool> force_close_client{false};
  std::mutex mu;
  std::set<std::string> subscribed_fms_topics;
  int fms_subuid = -1;

  std::thread server_thread([&]() {
    while (!stop_server.load(std::memory_order_acquire)) {
      const int cfd = AcceptAndUpgradeWs(listen_fd, stop_server);
      if (cfd < 0) break;

      // Announce all 6 standard WPILib /FMSInfo/* topics and push values.
      const nlohmann::json ann = nlohmann::json::array({
          {{"method", "announce"},
           {"params", {{"name", "/FMSInfo/FMSControlData"}, {"id", 201}, {"type", "int"}}}},
          {{"method", "announce"},
           {"params", {{"name", "/FMSInfo/EventName"}, {"id", 202}, {"type", "string"}}}},
          {{"method", "announce"},
           {"params", {{"name", "/FMSInfo/MatchType"}, {"id", 203}, {"type", "int"}}}},
          {{"method", "announce"},
           {"params", {{"name", "/FMSInfo/MatchNumber"}, {"id", 204}, {"type", "int"}}}},
          {{"method", "announce"},
           {"params", {{"name", "/FMSInfo/ReplayNumber"}, {"id", 205}, {"type", "int"}}}},
          {{"method", "announce"},
           {"params", {{"name", "/FMSInfo/IsRedAlliance"}, {"id", 206}, {"type", "boolean"}}}},
      });
      const std::string ann_str = ann.dump();
      const auto ann_ws = EncodeWsFrame(
          WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann_str.data()),
          ann_str.size(), false);
      (void)SendAllTestSocket(cfd, ann_ws.data(), ann_ws.size());

      const int64_t cw = static_cast<int64_t>(
          vision::kFmsControlEnabledBit | vision::kFmsControlAutonomousBit |
          vision::kFmsControlFmsAttachedBit | vision::kFmsControlDsAttachedBit);
      std::vector<uint8_t> batch;
      auto append = [&](const Nt4BinaryFrame& df) {
        const auto enc = EncodeNt4DataFrame(df);
        batch.insert(batch.end(), enc.begin(), enc.end());
      };
      append(Nt4BinaryFrame{201, 1000, static_cast<int32_t>(Nt4TypeId::kInt), cw});
      append(Nt4BinaryFrame{202, 1000, static_cast<int32_t>(Nt4TypeId::kString),
                            std::string("2026onwin")});
      append(Nt4BinaryFrame{203, 1000, static_cast<int32_t>(Nt4TypeId::kInt),
                            int64_t{vision::kFmsMatchTypeQualification}});
      append(Nt4BinaryFrame{204, 1000, static_cast<int32_t>(Nt4TypeId::kInt),
                            int64_t{42}});
      append(Nt4BinaryFrame{205, 1000, static_cast<int32_t>(Nt4TypeId::kInt),
                            int64_t{1}});
      append(Nt4BinaryFrame{206, 1000, static_cast<int32_t>(Nt4TypeId::kBoolean),
                            true});
      const auto bin_ws =
          EncodeWsFrame(WsOpcode::kBinary, batch.data(), batch.size(), false);
      (void)SendAllTestSocket(cfd, bin_ws.data(), bin_ws.size());

      std::vector<uint8_t> rx;
      uint8_t buf[4096];
      while (!stop_server.load(std::memory_order_acquire) &&
             !force_close_client.load(std::memory_order_acquire)) {
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0) {
          if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) {
            continue;
          }
          break;
        }
        rx.insert(rx.end(), buf, buf + n);
        WsFrame f;
        while (TryDecodeWsFrame(rx, f)) {
          if (f.opcode == WsOpcode::kText) {
            try {
              const auto arr = nlohmann::json::parse(f.payload.begin(),
                                                     f.payload.end());
              if (arr.is_array()) {
                std::lock_guard lk(mu);
                for (const auto& msg : arr) {
                  if (msg.value("method", "") == "subscribe" &&
                      msg.contains("params") &&
                      msg["params"].contains("topics")) {
                    const int suid = msg["params"].value("subuid", -1);
                    for (const auto& t : msg["params"]["topics"]) {
                      const std::string name = t.get<std::string>();
                      if (name.rfind("/FMSInfo/", 0) == 0) {
                        subscribed_fms_topics.insert(name);
                        fms_subuid = suid;
                      }
                    }
                  }
                }
              }
            } catch (...) {
            }
          }
        }
      }
      ::close(cfd);
      if (force_close_client.load(std::memory_order_acquire)) {
        break;
      }
    }
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.use_imu_prior = false;  // FMSInfo must work even with IMU prior disabled.
  cfg.reconnect_interval_ms = 2000;
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  vision::FmsState st;
  for (int i = 0; i < 120; ++i) {
    st = adapter.LatestFmsState();
    if (st.connected && st.match_number == 42 && !st.event_name.empty()) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }

  ASSERT_TRUE(st.connected);
  EXPECT_TRUE(st.enabled());
  EXPECT_TRUE(st.autonomous());
  EXPECT_FALSE(st.test_mode());
  EXPECT_FALSE(st.e_stopped());
  EXPECT_TRUE(st.fms_attached());
  EXPECT_TRUE(st.ds_attached());
  EXPECT_EQ(st.event_name, "2026onwin");
  EXPECT_EQ(st.match_type, vision::kFmsMatchTypeQualification);
  EXPECT_EQ(st.match_number, 42);
  EXPECT_EQ(st.replay_number, 1);
  EXPECT_TRUE(st.is_red_alliance);
  EXPECT_EQ(st.MatchLabel(), "2026onwin Q42 r1");

  {
    std::lock_guard lk(mu);
    EXPECT_EQ(fms_subuid, 3);
    EXPECT_EQ(subscribed_fms_topics.size(), 6u);
    EXPECT_TRUE(subscribed_fms_topics.count("/FMSInfo/FMSControlData"));
    EXPECT_TRUE(subscribed_fms_topics.count("/FMSInfo/EventName"));
    EXPECT_TRUE(subscribed_fms_topics.count("/FMSInfo/MatchType"));
    EXPECT_TRUE(subscribed_fms_topics.count("/FMSInfo/MatchNumber"));
    EXPECT_TRUE(subscribed_fms_topics.count("/FMSInfo/ReplayNumber"));
    EXPECT_TRUE(subscribed_fms_topics.count("/FMSInfo/IsRedAlliance"));
  }

  // Force socket disconnect and verify LatestFmsState() resets cleanly.
  force_close_client.store(true, std::memory_order_release);
  ::shutdown(listen_fd, SHUT_RDWR);
  vision::FmsState disconnected_st = st;
  for (int i = 0; i < 120; ++i) {
    disconnected_st = adapter.LatestFmsState();
    if (!disconnected_st.connected) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_FALSE(disconnected_st.connected);
  EXPECT_EQ(disconnected_st.control_word, 0);
  EXPECT_FALSE(disconnected_st.enabled());
  EXPECT_FALSE(disconnected_st.fms_attached());
}

TEST(Nt4AdapterTest, LastConnectErrnoTracksFailureAndClearsOnConnectReconfigureStop) {
  // Reserve and immediately close an ephemeral loopback port so TCP connect()
  // deterministically fails with ECONNREFUSED without touching external nets.
  const int probe_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(probe_fd, 0);
  sockaddr_in probe_addr{};
  probe_addr.sin_family = AF_INET;
  probe_addr.sin_port = htons(0);
  probe_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::bind(probe_fd, reinterpret_cast<sockaddr*>(&probe_addr),
                   sizeof(probe_addr)),
            0);
  socklen_t probe_len = sizeof(probe_addr);
  ASSERT_EQ(::getsockname(probe_fd, reinterpret_cast<sockaddr*>(&probe_addr),
                          &probe_len),
            0);
  const uint16_t closed_port = ntohs(probe_addr.sin_port);
  ::close(probe_fd);

  // Spin up a minimal in-process loopback mock NT4 server on an ephemeral port.
  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(listen_fd, 0);
  int one = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in srv_addr{};
  srv_addr.sin_family = AF_INET;
  srv_addr.sin_port = htons(0);
  srv_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::bind(listen_fd, reinterpret_cast<sockaddr*>(&srv_addr),
                   sizeof(srv_addr)),
            0);
  socklen_t srv_len = sizeof(srv_addr);
  ASSERT_EQ(::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&srv_addr),
                          &srv_len),
            0);
  const uint16_t live_port = ntohs(srv_addr.sin_port);
  ASSERT_EQ(::listen(listen_fd, 4), 0);
  MakeNonBlocking(listen_fd);

  std::atomic<bool> stop_server{false};
  std::thread server_thread([&]() {
    while (!stop_server.load(std::memory_order_acquire)) {
      const int cfd = AcceptWithStop(listen_fd, stop_server);
      if (cfd < 0) break;
      std::string req;
      if (!RecvHttpHeaders(cfd, stop_server, req)) {
        ::close(cfd);
        continue;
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
          ComputeWebSocketAcceptKey(key) +
          "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
      ::send(cfd, resp.data(), resp.size(), 0);
      while (!stop_server.load(std::memory_order_acquire)) {
        char buf[256];
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK &&
            errno != EINTR) {
          break;
        }
      }
      ::close(cfd);
    }
  });

  NetworkTablesConfig cfg;
  cfg.enabled = true;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = closed_port;
  cfg.reconnect_interval_ms = 30;
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  EXPECT_EQ(adapter.last_connect_errno(), 0);

  // 1. Connecting to a closed port records ECONNREFUSED.
  adapter.Start();
  for (int i = 0; i < 150 && adapter.last_connect_errno() == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_EQ(adapter.last_connect_errno(), ECONNREFUSED);

  // 2. Reconfigure() clears last_connect_errno() and keeps it 0 while disabled.
  NetworkTablesConfig disabled_cfg = cfg;
  disabled_cfg.enabled = false;
  adapter.Reconfigure(disabled_cfg);
  EXPECT_EQ(adapter.last_connect_errno(), 0);
  std::this_thread::sleep_for(std::chrono::milliseconds(60));
  EXPECT_EQ(adapter.last_connect_errno(), 0);

  // 3. Re-enable against the closed port, observe ECONNREFUSED, then connect
  //    to the live mock server and verify last_connect_errno() resets to 0.
  adapter.Reconfigure(cfg);
  for (int i = 0; i < 150 && adapter.last_connect_errno() == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_EQ(adapter.last_connect_errno(), ECONNREFUSED);

  NetworkTablesConfig live_cfg = cfg;
  live_cfg.server_port = live_port;
  adapter.Reconfigure(live_cfg);
  for (int i = 0; i < 150 && !adapter.is_connected(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(adapter.is_connected());
  EXPECT_EQ(adapter.last_connect_errno(), 0);

  // 4. Reconnect to closed port and verify Stop() clears last_connect_errno().
  adapter.Reconfigure(cfg);
  for (int i = 0; i < 150 && adapter.last_connect_errno() == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_EQ(adapter.last_connect_errno(), ECONNREFUSED);
  adapter.Stop();
  EXPECT_EQ(adapter.last_connect_errno(), 0);
}

TEST(Nt4AdapterTest, QuarantinedCamerasTopicAndPerCameraPoseSuppression) {
  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(listen_fd, 0);
  int one = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in srv_addr{};
  srv_addr.sin_family = AF_INET;
  srv_addr.sin_port = htons(0);
  srv_addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::bind(listen_fd, reinterpret_cast<sockaddr*>(&srv_addr),
                   sizeof(srv_addr)),
            0);
  socklen_t srv_len = sizeof(srv_addr);
  ASSERT_EQ(::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&srv_addr),
                          &srv_len),
            0);
  const uint16_t port = ntohs(srv_addr.sin_port);
  ASSERT_EQ(::listen(listen_fd, 4), 0);
  MakeNonBlocking(listen_fd);

  std::atomic<bool> stop_server{false};
  std::mutex srv_mu;
  std::map<int32_t, std::string> pubuid_to_name;
  std::map<std::string, bool> topic_retained;
  std::vector<std::vector<std::string>> quarantined_updates;
  std::vector<bool> healthy_updates;
  int cam_a_obs_count = 0;
  int cam_b_obs_count = 0;

  std::thread server_thread([&]() {
    const int cfd = AcceptWithStop(listen_fd, stop_server);
    if (cfd < 0) return;
    std::string req;
    if (!RecvHttpHeaders(cfd, stop_server, req)) {
      ::close(cfd);
      return;
    }
    const auto kpos = req.find("Sec-WebSocket-Key: ");
    if (kpos == std::string::npos) {
      ::close(cfd);
      return;
    }
    const auto kend = req.find("\r\n", kpos);
    const std::string key = req.substr(kpos + 19, kend - (kpos + 19));
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " +
        ComputeWebSocketAcceptKey(key) +
        "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
    ::send(cfd, resp.data(), resp.size(), 0);

    std::vector<uint8_t> rx;
    uint8_t tmp[4096];
    while (!stop_server.load(std::memory_order_acquire)) {
      const ssize_t n = ::recv(cfd, tmp, sizeof(tmp), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), tmp, tmp + n);
      WsFrame ws;
      while (TryDecodeWsFrame(rx, ws)) {
        if (ws.opcode == WsOpcode::kText) {
          try {
            const auto arr =
                nlohmann::json::parse(ws.payload.begin(), ws.payload.end());
            if (arr.is_array()) {
              std::lock_guard lk(srv_mu);
              for (const auto& msg : arr) {
                if (msg.value("method", "") == "publish" &&
                    msg.contains("params")) {
                  const auto& p = msg["params"];
                  const int32_t uid = p.value("pubuid", 0);
                  const std::string tname = p.value("name", "");
                  pubuid_to_name[uid] = tname;
                  topic_retained[tname] =
                      p.contains("properties") &&
                      p["properties"].value("retained", false);
                }
              }
            }
          } catch (...) {
          }
        } else if (ws.opcode == WsOpcode::kBinary) {
          std::vector<Nt4BinaryFrame> frames;
          DecodeNt4DataFrames(ws.payload.data(), ws.payload.size(), frames);
          for (const auto& df : frames) {
            if (df.topic_id == -1) {
              const int64_t tx_us = std::holds_alternative<int64_t>(df.value)
                                        ? std::get<int64_t>(df.value)
                                        : 0;
              auto rmp = EncodeNt4DataFrame(Nt4BinaryFrame{
                  -1, tx_us + 1000, static_cast<int32_t>(Nt4TypeId::kInt),
                  tx_us});
              auto rws =
                  EncodeWsFrame(WsOpcode::kBinary, rmp.data(), rmp.size(), false);
              ::send(cfd, rws.data(), rws.size(), 0);
              continue;
            }
            std::lock_guard lk(srv_mu);
            auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
            if (it == pubuid_to_name.end()) continue;
            if (it->second == "/vision/quarantined_cameras" &&
                std::holds_alternative<std::vector<std::string>>(df.value)) {
              quarantined_updates.push_back(
                  std::get<std::vector<std::string>>(df.value));
            } else if (it->second == "/vision/healthy" &&
                       std::holds_alternative<bool>(df.value)) {
              healthy_updates.push_back(std::get<bool>(df.value));
            } else if (it->second == "/vision/cam-a/observation") {
              ++cam_a_obs_count;
            } else if (it->second == "/vision/cam-b/observation") {
              ++cam_b_obs_count;
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  NetworkTablesConfig cfg;
  cfg.enabled = true;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  for (int i = 0; i < 120 && !adapter.clock_synced(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(adapter.clock_synced());

  // 1. Quarantine cam-b while cam-a remains healthy.
  adapter.SetCameraHealthSets({}, {}, {"cam-a", "cam-b"}, {"cam-b"});

  auto make_valid_frame = [](const std::string& cam_name, int64_t ts_ns) {
    FrameResult res;
    res.camera_name = cam_name;
    res.success = true;
    res.capture_time_ns = ts_ns;
    res.pose.valid = true;
    res.pose.tag_count = 2;
    res.pose.pose_2d = Pose2d{2.0, 3.0, 0.0};
    res.pose.pose_3d = Pose3d{2.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0};
    res.pose.x_std_m = 0.03;
    res.pose.y_std_m = 0.03;
    res.pose.yaw_std_rad = 0.02;
    res.pose_trust = "multi_tag";
    CameraTelemetry tel;
    tel.camera_name = cam_name;
    tel.healthy = true;
    return std::make_pair(res, tel);
  };

  const int64_t t1 = steady_now_ns();
  auto [ra1, ta1] = make_valid_frame("cam-a", t1);
  auto [rb1, tb1] = make_valid_frame("cam-b", t1);
  adapter.PublishFrame(ra1, ta1);
  adapter.PublishFrame(rb1, tb1);

  for (int i = 0; i < 100; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (cam_a_obs_count >= 1 && !quarantined_updates.empty() &&
          quarantined_updates.back() == std::vector<std::string>{"cam-b"}) {
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }

  {
    std::lock_guard lk(srv_mu);
    EXPECT_TRUE(topic_retained["/vision/quarantined_cameras"]);
    ASSERT_FALSE(quarantined_updates.empty());
    EXPECT_EQ(quarantined_updates.back(), std::vector<std::string>{"cam-b"});
    ASSERT_FALSE(healthy_updates.empty());
    EXPECT_TRUE(healthy_updates.back());
    EXPECT_GE(cam_a_obs_count, 1);
    EXPECT_EQ(cam_b_obs_count, 0)
        << "Quarantined camera per-camera pose must be suppressed";
  }

  // 2. Clearing quarantine publishes [] and resumes cam-b pose publication.
  adapter.SetCameraHealthSets({}, {}, {"cam-a", "cam-b"}, {});
  auto [rb2, tb2] = make_valid_frame("cam-b", t1 + 50'000'000LL);
  adapter.PublishFrame(rb2, tb2);
  for (int i = 0; i < 100; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (cam_b_obs_count >= 1 && !quarantined_updates.empty() &&
          quarantined_updates.back().empty()) {
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  {
    std::lock_guard lk(srv_mu);
    EXPECT_TRUE(quarantined_updates.back().empty());
    EXPECT_GE(cam_b_obs_count, 1);
  }

  // 3. If ALL cameras are quarantined, /vision/healthy fails closed to false.
  adapter.SetCameraHealthSets({}, {}, {}, {"cam-a", "cam-b"});
  for (int i = 0; i < 100; ++i) {
    {
      std::lock_guard lk(srv_mu);
      if (!healthy_updates.empty() && !healthy_updates.back()) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  {
    std::lock_guard lk(srv_mu);
    EXPECT_FALSE(healthy_updates.back());
    EXPECT_EQ(quarantined_updates.back(),
              (std::vector<std::string>{"cam-a", "cam-b"}));
  }
}

TEST(Nt4AdapterTest, SubscribesToChassisSpeedsAndRejectsMalformedPayloads) {
  int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(listen_fd, 0);
  int one = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(0);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
            0);
  socklen_t alen = sizeof(addr);
  ASSERT_EQ(::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen),
            0);
  const uint16_t port = ntohs(addr.sin_port);
  ASSERT_EQ(::listen(listen_fd, 4), 0);

  std::atomic<bool> stop_server{false};
  std::atomic<bool> saw_chassis_sub{false};
  std::atomic<bool> send_samples_now{false};
  std::thread server_thread([&]() {
    while (!stop_server.load(std::memory_order_acquire)) {
      pollfd pfd{.fd = listen_fd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 20) <= 0) continue;
      const int cfd = ::accept(listen_fd, nullptr, nullptr);
      if (cfd < 0) continue;
      timeval tv{.tv_sec = 0, .tv_usec = 20000};
      ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
      std::string req;
      char hbuf[1024];
      while (!stop_server.load(std::memory_order_acquire) &&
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
          ComputeWebSocketAcceptKey(key) +
          "\r\nSec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu\r\n\r\n";
      ::send(cfd, resp.data(), resp.size(), 0);

      bool announced_and_sent = false;
      std::vector<uint8_t> rx;
      uint8_t buf[4096];
      while (!stop_server.load(std::memory_order_acquire)) {
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n > 0) {
          rx.insert(rx.end(), buf, buf + n);
          WsFrame f;
          while (TryDecodeWsFrame(rx, f)) {
            if (f.opcode == WsOpcode::kText) {
              const auto arr =
                  nlohmann::json::parse(f.payload.begin(), f.payload.end());
              for (const auto& msg : arr) {
                if (msg.value("method", "") == "subscribe") {
                  const auto& topics = msg["params"]["topics"];
                  for (const auto& t : topics) {
                    if (t.is_string() &&
                        t.get<std::string>() == "/vision/chassis_speeds") {
                      saw_chassis_sub.store(true, std::memory_order_release);
                    }
                  }
                }
              }
            } else if (f.opcode == WsOpcode::kBinary) {
              std::vector<Nt4BinaryFrame> decoded;
              if (DecodeNt4DataFrames(f.payload.data(), f.payload.size(),
                                      decoded)) {
                for (const auto& df : decoded) {
                  if (df.topic_id == kNt4RttSyncTopicId &&
                      std::holds_alternative<int64_t>(df.value)) {
                    const int64_t srv_us = steady_now_ns() / kNsPerUs;
                    const auto pong_mp = EncodeNt4DataFrame(Nt4BinaryFrame{
                        kNt4RttSyncTopicId, srv_us,
                        static_cast<int32_t>(Nt4TypeId::kInt), df.value});
                    const auto pong_ws = EncodeWsFrame(
                        WsOpcode::kBinary, pong_mp.data(), pong_mp.size(), false);
                    ::send(cfd, pong_ws.data(), pong_ws.size(), 0);
                  }
                }
              }
            }
          }
        }
        if (saw_chassis_sub.load(std::memory_order_acquire) &&
            send_samples_now.load(std::memory_order_acquire) &&
            !announced_and_sent) {
          announced_and_sent = true;
          const std::string ann =
              nlohmann::json::array(
                  {{{"method", "announce"},
                    {"params",
                     {{"name", "/vision/chassis_speeds"},
                      {"id", 88},
                      {"type", "struct:ChassisSpeeds"}}}}})
                  .dump();
          const auto ann_ws = EncodeWsFrame(
              WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann.data()),
              ann.size(), false);
          ::send(cfd, ann_ws.data(), ann_ws.size(), 0);

          const int64_t base_us = steady_now_ns() / kNsPerUs;
          const auto good1 = EncodeWpilibChassisSpeedsStruct(
              WpilibChassisSpeeds{4.0, -0.5, 1.25});
          const auto good2 = EncodeWpilibChassisSpeedsStruct(
              WpilibChassisSpeeds{4.0, -0.5, 1.25});
          std::vector<uint8_t> truncated = good1;
          truncated.pop_back();
          const auto bad_nan = EncodeWpilibChassisSpeedsStruct(
              WpilibChassisSpeeds{std::numeric_limits<double>::quiet_NaN(), 0.0,
                                  0.0});

          auto send_raw = [&](int64_t ts_us, const std::vector<uint8_t>& raw) {
            const auto mp = EncodeNt4DataFrame(Nt4BinaryFrame{
                88, ts_us, static_cast<int32_t>(Nt4TypeId::kRaw), raw});
            const auto ws = EncodeWsFrame(WsOpcode::kBinary, mp.data(),
                                          mp.size(), false);
            ::send(cfd, ws.data(), ws.size(), 0);
          };
          send_raw(base_us, good1);
          send_raw(base_us + 5000, truncated);
          send_raw(base_us + 7000, bad_nan);
          send_raw(base_us + 10000, good2);

          // Also verify WPILib 2027 renamed `struct:ChassisVelocities` type.
          const std::string ann2 =
              nlohmann::json::array(
                  {{{"method", "announce"},
                    {"params",
                     {{"name", "/vision/chassis_speeds"},
                      {"id", 89},
                      {"type", "struct:ChassisVelocities"}}}}})
                  .dump();
          const auto ann2_ws = EncodeWsFrame(
              WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann2.data()),
              ann2.size(), false);
          ::send(cfd, ann2_ws.data(), ann2_ws.size(), 0);
          const auto good3 = EncodeWpilibChassisSpeedsStruct(
              WpilibChassisSpeeds{2.5, 1.0, -0.75});
          const auto mp3 = EncodeNt4DataFrame(Nt4BinaryFrame{
              89, base_us + 20000, static_cast<int32_t>(Nt4TypeId::kRaw),
              good3});
          const auto ws3 = EncodeWsFrame(WsOpcode::kBinary, mp3.data(),
                                         mp3.size(), false);
          ::send(cfd, ws3.data(), ws3.size(), 0);
        }
      }
      ::close(cfd);
    }
  });

  NetworkTablesConfig cfg;
  cfg.enabled = true;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.use_imu_prior = false;  // ChassisSpeeds must work without IMU prior!
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  // Wait for 5-sample RTT clock sync before pushing server-timestamped
  // ChassisSpeeds packets so ServerUsToHostNs converts exact server timestamps.
  for (int i = 0; i < 120 && !adapter.clock_synced(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(adapter.clock_synced());
  send_samples_now.store(true, std::memory_order_release);

  for (int i = 0;
       i < 120 && adapter.chassis_velocity_history().size() < 3u; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_TRUE(saw_chassis_sub.load(std::memory_order_acquire));
  ASSERT_EQ(adapter.chassis_velocity_history().size(), 3u);
  const auto t_old = adapter.chassis_velocity_history().OldestTimestampNs();
  const auto t_new = adapter.chassis_velocity_history().LatestTimestampNs();
  ASSERT_TRUE(t_old.has_value());
  ASSERT_TRUE(t_new.has_value());
  const auto interp = adapter.chassis_velocity_history().Interpolate(*t_old);
  ASSERT_TRUE(interp.has_value());
  EXPECT_DOUBLE_EQ(interp->vx_mps, 4.0);
  EXPECT_DOUBLE_EQ(interp->vy_mps, -0.5);
  EXPECT_DOUBLE_EQ(interp->omega_rad_s, 1.25);

  const auto interp_new = adapter.chassis_velocity_history().Interpolate(*t_new);
  ASSERT_TRUE(interp_new.has_value());
  EXPECT_DOUBLE_EQ(interp_new->vx_mps, 2.5);
  EXPECT_DOUBLE_EQ(interp_new->vy_mps, 1.0);
  EXPECT_DOUBLE_EQ(interp_new->omega_rad_s, -0.75);

  // Over [t_old, t_old + 10 ms] velocity is constant (4.0 m/s) -> dx = 0.04 m.
  const auto disp = adapter.chassis_velocity_history().IntegrateDisplacement(
      *t_old, *t_old + 10LL * kNsPerMs);
  ASSERT_TRUE(disp.has_value());
  EXPECT_NEAR(disp->dx_m, 0.04, 1e-3);
}

TEST(Nt4WireTest, DecodersRejectTrailingBytesNonFiniteInvalidSourceAndBounds) {
  auto r2 = EncodeWpilibRotation2dStruct(1.25);
  r2.push_back(0x00u);
  EXPECT_FALSE(DecodeWpilibRotation2dStruct(r2.data(), r2.size()).has_value());
  auto r2_nan =
      EncodeWpilibRotation2dStruct(std::numeric_limits<double>::quiet_NaN());
  EXPECT_FALSE(
      DecodeWpilibRotation2dStruct(r2_nan.data(), r2_nan.size()).has_value());

  auto p2 = EncodeWpilibPose2dStruct(Pose2d{1.0, 2.0, 0.5});
  p2.push_back(0x00u);
  EXPECT_FALSE(DecodeWpilibPose2dStruct(p2.data(), p2.size()).has_value());
  auto p2_inf = EncodeWpilibPose2dStruct(
      Pose2d{1.0, std::numeric_limits<double>::infinity(), 0.5});
  EXPECT_FALSE(
      DecodeWpilibPose2dStruct(p2_inf.data(), p2_inf.size()).has_value());

  auto p3 = EncodeWpilibPose3dStruct(Pose3d{1.0, 2.0, 0.3, 1.0, 0.0, 0.0, 0.0});
  p3.push_back(0x00u);
  EXPECT_FALSE(DecodeWpilibPose3dStruct(p3.data(), p3.size()).has_value());
  auto p3_nan = EncodeWpilibPose3dStruct(
      Pose3d{1.0, 2.0, std::numeric_limits<double>::quiet_NaN(), 1.0, 0.0, 0.0,
             0.0});
  EXPECT_FALSE(
      DecodeWpilibPose3dStruct(p3_nan.data(), p3_nan.size()).has_value());

  VisionObservationWire obs{};
  obs.capture_time_us = 1000;
  obs.valid = true;
  obs.source = ObservationSource::kLive;
  auto ob = EncodeWpilibVisionObservationStruct(obs);
  auto ob_trailing = ob;
  ob_trailing.push_back(0x00u);
  EXPECT_FALSE(DecodeWpilibVisionObservationStruct(ob_trailing.data(),
                                                   ob_trailing.size())
                   .has_value());
  auto ob_bad_src = ob;
  ob_bad_src[kVisionObservationSourceOffset] = 99u;
  EXPECT_FALSE(
      DecodeWpilibVisionObservationStruct(ob_bad_src.data(), ob_bad_src.size())
          .has_value());
  VisionObservationWire obs_nan = obs;
  obs_nan.ambiguity = std::numeric_limits<double>::quiet_NaN();
  auto ob_nan = EncodeWpilibVisionObservationStruct(obs_nan);
  EXPECT_FALSE(
      DecodeWpilibVisionObservationStruct(ob_nan.data(), ob_nan.size())
          .has_value());

  // MessagePack uint64 > INT64_MAX must fail instead of wrapping negative.
  const std::vector<uint8_t> uint64_overflow = {
      0xCFu, 0x80u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u, 0x00u};
  MpReader mr{uint64_overflow.data(), uint64_overflow.size(), 0};
  int64_t decoded_int = 0;
  EXPECT_FALSE(mr.ReadInt(decoded_int));

  // type_id outside int32_t range must fail closed.
  std::vector<uint8_t> bad_type_frame = {
      0x94u,  // 4-element array
      0x01u,  // topic_id = 1
      0x01u,  // timestamp_us = 1
      0xCEu, 0xFFu, 0xFFu, 0xFFu, 0xFFu,  // uint32 0xFFFFFFFF > INT32_MAX
      0xC3u,  // true
  };
  std::vector<Nt4BinaryFrame> decoded_frames;
  EXPECT_FALSE(DecodeNt4DataFrames(bad_type_frame.data(),
                                   bad_type_frame.size(), decoded_frames));

  // Excessively large array header > kMaxNt4ArrayElements must be rejected.
  const size_t over_elems = kMaxNt4ArrayElements + 1u;
  std::vector<uint8_t> huge_arr;
  huge_arr.reserve(over_elems + 16u);
  huge_arr.push_back(0x94u);
  huge_arr.push_back(0x01u);
  huge_arr.push_back(0x01u);
  huge_arr.push_back(static_cast<uint8_t>(Nt4TypeId::kBooleanArray));
  huge_arr.push_back(0xDCu);
  huge_arr.push_back(static_cast<uint8_t>((over_elems >> 8u) & 0xFFu));
  huge_arr.push_back(static_cast<uint8_t>(over_elems & 0xFFu));
  huge_arr.insert(huge_arr.end(), over_elems, 0xC3u);
  decoded_frames.clear();
  EXPECT_FALSE(
      DecodeNt4DataFrames(huge_arr.data(), huge_arr.size(), decoded_frames));

  // Excessively many concatenated frames > kMaxNt4FramesPerMessage rejected.
  std::vector<uint8_t> many_frames;
  const auto single = EncodeNt4DataFrame(Nt4BinaryFrame{
      1, 1, static_cast<int32_t>(Nt4TypeId::kBoolean), true});
  many_frames.reserve(single.size() * (kMaxNt4FramesPerMessage + 1u));
  for (size_t i = 0; i <= kMaxNt4FramesPerMessage; ++i) {
    many_frames.insert(many_frames.end(), single.begin(), single.end());
  }
  decoded_frames.clear();
  EXPECT_FALSE(DecodeNt4DataFrames(many_frames.data(), many_frames.size(),
                                   decoded_frames));
}

TEST(Nt4AdapterTest,
     UnsolicitedRttPongIsolatedAnnounceFmsUnannounceAndSanitizedTelemetry) {
  int listen_fd = -1;
  uint16_t port = 0;
  ASSERT_TRUE(CreateLoopbackListener(listen_fd, port));

  std::atomic<bool> stop_server{false};
  std::atomic<int64_t> fake_now_ns{50'000'000'000LL};
  std::atomic<bool> echo_real_rtt{false};
  std::atomic<bool> send_fms_phase{false};
  std::atomic<bool> send_unannounce_fms{false};
  std::mutex mu;
  std::map<int32_t, std::string> pub_names;
  std::vector<double> rx_fps;
  std::vector<double> rx_disagree_m;
  std::vector<VisionObservationWire> rx_cam_obs;

  std::thread server_thread([&]() {
    const int cfd = AcceptAndUpgradeWs(listen_fd, stop_server);
    if (cfd < 0) return;

    // Immediately spam 8 unsolicited RTT pongs with fabricated client_tx_us
    // values that the client never sent -> must NOT synchronize the clock!
    for (int i = 0; i < 8; ++i) {
      const int64_t bogus_tx_us = 123'456LL + i;
      const auto mp = EncodeNt4DataFrame(Nt4BinaryFrame{
          kNt4RttSyncTopicId, bogus_tx_us + 50'000LL,
          static_cast<int32_t>(Nt4TypeId::kInt), bogus_tx_us});
      const auto ws =
          EncodeWsFrame(WsOpcode::kBinary, mp.data(), mp.size(), false);
      (void)SendAllTestSocket(cfd, ws.data(), ws.size());
    }

    bool sent_fms = false;
    bool sent_unann = false;
    std::vector<uint8_t> rx;
    uint8_t buf[4096];
    while (!stop_server.load(std::memory_order_acquire)) {
      if (send_fms_phase.load(std::memory_order_acquire) && !sent_fms) {
        sent_fms = true;
        // Mix malformed announce items with a valid /FMSInfo/FMSControlData
        // announce in the SAME JSON array to prove per-item isolation.
        const std::string mixed_ann = nlohmann::json::array({
            {{"method", 123}, {"params", "bad"}},
            {{"method", "announce"},
             {"params", {{"id", "not_int"}, {"name", "/bad"}}}},
            {{"method", "announce"},
             {"params",
              {{"id", 77},
               {"name", "/FMSInfo/FMSControlData"},
               {"type", "int"}}}},
        }).dump();
        const auto ann_ws = EncodeWsFrame(
            WsOpcode::kText,
            reinterpret_cast<const uint8_t*>(mixed_ann.data()),
            mixed_ann.size(), false);
        (void)SendAllTestSocket(cfd, ann_ws.data(), ann_ws.size());
        const auto fms_mp = EncodeNt4DataFrame(Nt4BinaryFrame{
            77, 50'000'000LL, static_cast<int32_t>(Nt4TypeId::kInt),
            static_cast<int64_t>(0x31)});
        const auto fms_ws = EncodeWsFrame(WsOpcode::kBinary, fms_mp.data(),
                                          fms_mp.size(), false);
        (void)SendAllTestSocket(cfd, fms_ws.data(), fms_ws.size());
      }
      if (send_unannounce_fms.load(std::memory_order_acquire) && !sent_unann) {
        sent_unann = true;
        const std::string unann = nlohmann::json::array({
            {{"method", "unannounce"}, {"params", {{"id", 77}}}},
        }).dump();
        const auto unann_ws = EncodeWsFrame(
            WsOpcode::kText, reinterpret_cast<const uint8_t*>(unann.data()),
            unann.size(), false);
        (void)SendAllTestSocket(cfd, unann_ws.data(), unann_ws.size());
      }

      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n < 0) {
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      rx.insert(rx.end(), buf, buf + n);
      WsFrame f;
      while (TryDecodeWsFrame(rx, f)) {
        if (f.opcode == WsOpcode::kText) {
          auto arr = nlohmann::json::parse(
              std::string(f.payload.begin(), f.payload.end()), nullptr, false);
          if (arr.is_array()) {
            std::lock_guard lk(mu);
            for (const auto& item : arr) {
              if (item.is_object() && item.value("method", "") == "publish" &&
                  item.contains("params") && item["params"].is_object()) {
                pub_names[item["params"].value("pubuid", 0)] =
                    item["params"].value("name", "");
              }
            }
          }
        } else if (f.opcode == WsOpcode::kBinary) {
          std::vector<Nt4BinaryFrame> dfs;
          if (!DecodeNt4DataFrames(f.payload.data(), f.payload.size(), dfs)) {
            continue;
          }
          for (const auto& df : dfs) {
            if (df.topic_id == kNt4RttSyncTopicId &&
                std::holds_alternative<int64_t>(df.value)) {
              if (echo_real_rtt.load(std::memory_order_acquire)) {
                const int64_t tx_us = std::get<int64_t>(df.value);
                const auto pong_mp = EncodeNt4DataFrame(Nt4BinaryFrame{
                    kNt4RttSyncTopicId, tx_us + 25'000LL,
                    static_cast<int32_t>(Nt4TypeId::kInt), tx_us});
                const auto pong_ws = EncodeWsFrame(
                    WsOpcode::kBinary, pong_mp.data(), pong_mp.size(), false);
                (void)SendAllTestSocket(cfd, pong_ws.data(), pong_ws.size());
              }
            } else {
              std::lock_guard lk(mu);
              const auto it = pub_names.find(static_cast<int32_t>(df.topic_id));
              if (it == pub_names.end()) continue;
              if (it->second == "/vision/cam0/fps" &&
                  std::holds_alternative<double>(df.value)) {
                rx_fps.push_back(std::get<double>(df.value));
              } else if (it->second == "/vision/fused/disagreement_m" &&
                         std::holds_alternative<double>(df.value)) {
                rx_disagree_m.push_back(std::get<double>(df.value));
              } else if (it->second == "/vision/cam0/observation" &&
                         std::holds_alternative<std::vector<uint8_t>>(
                             df.value)) {
                const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                if (auto o = DecodeWpilibVisionObservationStruct(raw.data(),
                                                                 raw.size())) {
                  rx_cam_obs.push_back(*o);
                }
              }
            }
          }
        }
      }
    }
    ::close(cfd);
  });

  NetworkTablesConfig cfg;
  cfg.server_host = "127.0.0.1";
  cfg.server_port = port;
  cfg.reconnect_interval_ms = 50;
  cfg.clock_fn = [&]() { return fake_now_ns.load(std::memory_order_acquire); };
  NetworkTablesAdapter adapter(cfg);
  MockServerGuard guard{stop_server, listen_fd, server_thread, &adapter};
  adapter.Start();

  for (int i = 0; i < 60 && !adapter.is_connected(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(adapter.is_connected());
  // Unsolicited RTT pongs alone MUST NOT establish clock sync.
  for (int i = 0; i < 8; ++i) {
    fake_now_ns.fetch_add(20'000'000LL, std::memory_order_acq_rel);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_FALSE(adapter.clock_synced());

  // Now allow real echoed RTT pongs -> clock sync succeeds.
  echo_real_rtt.store(true, std::memory_order_release);
  for (int i = 0; i < 100 && !adapter.clock_synced(); ++i) {
    fake_now_ns.fetch_add(20'000'000LL, std::memory_order_acq_rel);
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(adapter.clock_synced());

  // Mixed malformed + valid FMS announce succeeds, then unannounce clears FMS.
  send_fms_phase.store(true, std::memory_order_release);
  for (int i = 0; i < 80 && !adapter.LatestFmsState().connected; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(adapter.LatestFmsState().connected);
  EXPECT_EQ(adapter.LatestFmsState().control_word, 0x31);

  send_unannounce_fms.store(true, std::memory_order_release);
  for (int i = 0; i < 80 && adapter.LatestFmsState().connected; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_FALSE(adapter.LatestFmsState().connected);
  EXPECT_EQ(adapter.LatestFmsState().control_word, 0);

  // PublishFrame with NaN pose_2d and NaN fps must publish obs.valid=false and
  // finite sanitized fps=0.0; PublishFusedPose with NaN disagreement_m -> 0.0.
  FrameResult fr;
  fr.camera_name = "cam0";
  fr.success = true;
  fr.capture_time_ns = fake_now_ns.load(std::memory_order_acquire);
  fr.pose_trust = "multi_tag";
  fr.pose.valid = true;
  fr.pose.tag_count = 2;
  fr.pose.pose_3d = Pose3d{1.0, 2.0, 0.0, 1.0, 0.0, 0.0, 0.0};
  fr.pose.pose_2d = Pose2d{std::numeric_limits<double>::quiet_NaN(), 2.0, 0.0};
  fr.pose.x_std_m = 0.05;
  fr.pose.y_std_m = 0.05;
  fr.pose.yaw_std_rad = 0.02;
  fr.pose.ambiguity_ratio = 0.0;
  CameraTelemetry tel;
  tel.healthy = true;
  tel.fps = std::numeric_limits<double>::quiet_NaN();
  tel.latency_ms = std::numeric_limits<double>::infinity();
  adapter.PublishFrame(fr, tel);

  FusedPoseUpdate fused;
  fused.valid = false;
  fused.timestamp_ns = fake_now_ns.load(std::memory_order_acquire);
  fused.max_disagreement_m = std::numeric_limits<double>::quiet_NaN();
  fused.max_disagreement_deg = std::numeric_limits<double>::infinity();
  adapter.PublishFusedPose(fused);

  for (int i = 0; i < 80; ++i) {
    {
      std::lock_guard lk(mu);
      if (!rx_fps.empty() && !rx_disagree_m.empty() && !rx_cam_obs.empty()) {
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  {
    std::lock_guard lk(mu);
    ASSERT_FALSE(rx_fps.empty());
    ASSERT_FALSE(rx_disagree_m.empty());
    ASSERT_FALSE(rx_cam_obs.empty());
    EXPECT_DOUBLE_EQ(rx_fps.back(), 0.0);
    EXPECT_DOUBLE_EQ(rx_disagree_m.back(), 0.0);
    EXPECT_FALSE(rx_cam_obs.back().valid);
  }
}

}  // namespace
}  // namespace vision::nt4
