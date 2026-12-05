#include "adapters/networktables/nt4_adapter.hpp"
#include "adapters/networktables/nt4_wire.hpp"

#include <arpa/inet.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstring>
#include <map>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <thread>
#include <vector>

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
      ::close(listen_fd);
      listen_fd = -1;
    }
    if (thread.joinable()) thread.join();
  }
};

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
  Pose3d received_pose3d{};
  Pose3d received_fused_pose3d{};
  Pose2d received_fused_pose2d{};
  std::vector<std::string> received_fused_cams;
  std::mutex srv_mu;

  std::thread server_thread([&]() {
    const int cfd = ::accept(listen_fd, nullptr, nullptr);
    if (cfd < 0) return;

    std::string req;
    char tmp[1024];
    while (req.find("\r\n\r\n") == std::string::npos) {
      ssize_t n = ::recv(cfd, tmp, sizeof(tmp), 0);
      if (n <= 0) {
        ::close(cfd);
        return;
      }
      req.append(tmp, static_cast<size_t>(n));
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
    std::vector<int64_t> held_rtt_pings;
    timeval tv{.tv_sec = 0, .tv_usec = 25000};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    auto flush_rtt = [&]() {
      if (!allow_rtt_reply.load()) return;
      const int64_t now_us = steady_now_ns() / 1000LL;
      for (int64_t tx_us : held_rtt_pings) {
        // Symmetric-delay server midpoint timestamp + 5000 us true clock offset.
        const int64_t srv_ts = (tx_us + now_us) / 2 + 5000LL;
        Nt4BinaryFrame rtt_reply{-1, srv_ts,
                                 static_cast<int32_t>(Nt4TypeId::kInt), tx_us};
        auto rmp = EncodeNt4DataFrame(rtt_reply);
        auto rws =
            EncodeWsFrame(WsOpcode::kBinary, rmp.data(), rmp.size(), false);
        ::send(cfd, rws.data(), rws.size(), 0);
      }
      held_rtt_pings.clear();
    };

    while (!stop_server.load()) {
      flush_rtt();
      if (send_gyro_update.exchange(false)) {
        const int64_t srv_ts = steady_now_ns() / 1000LL + 5000LL;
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
      if (n < 0) continue;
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
            }
          }
        } else if (f.opcode == WsOpcode::kBinary) {
          std::vector<Nt4BinaryFrame> dfs;
          if (DecodeNt4DataFrames(f.payload.data(), f.payload.size(), dfs)) {
            for (const auto& df : dfs) {
              if (df.topic_id == -1) {
                held_rtt_pings.push_back(std::get<int64_t>(df.value));
                got_rtt_ping.store(true);
                flush_rtt();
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
                  got_pose3d.store(true);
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
      if (received_schemas.size() >= 7u) break;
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
    EXPECT_TRUE(retained_topics.count("/.schema/struct:Pose3d") == 1);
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
  EXPECT_NEAR(static_cast<double>(adapter.server_time_offset_us()), 5000.0,
              5000.0);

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
  fused.contributing_cameras = {"front-left", "front-right"};
  adapter.PublishFusedPose(fused);
  adapter.PublishFusedPose(fused);  // Duplicate timestamp -> must be skipped!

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
    EXPECT_DOUBLE_EQ(received_fused_pose3d.x_m, 3.30);
    EXPECT_DOUBLE_EQ(received_fused_pose2d.yaw_rad, 0.12);
    ASSERT_EQ(received_fused_cams.size(), 2u);
  }

  // 6. Unpublish camera sends NT4 unpublish messages!
  adapter.UnpublishCamera("front left");
  for (int i = 0; i < 40 && unpublish_count.load() == 0; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  EXPECT_GT(unpublish_count.load(), 0);

  adapter.Stop();
  EXPECT_FALSE(adapter.publishing_active());
  EXPECT_FALSE(adapter.clock_synced());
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

  std::atomic<bool> stop_server{false};
  std::thread server_thread([&]() {
    const int cfd = ::accept(listen_fd, nullptr, nullptr);
    if (cfd < 0) return;

    std::string req;
    char tmp[1024];
    while (req.find("\r\n\r\n") == std::string::npos) {
      const ssize_t n = ::recv(cfd, tmp, sizeof(tmp), 0);
      if (n <= 0) {
        ::close(cfd);
        return;
      }
      req.append(tmp, static_cast<size_t>(n));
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

  std::optional<gpu_apriltags::ImuPrior> prior;
  for (int i = 0; i < 40 && !prior.has_value(); ++i) {
    prior = adapter.ImuPriorAt(steady_now_ns());
    if (!prior) std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(prior.has_value());
  EXPECT_NEAR(prior->yaw_rad, 1.25, 1e-6);
}

}  // namespace
}  // namespace vision::nt4
