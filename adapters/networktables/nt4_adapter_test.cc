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
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <vector>

namespace vision::nt4 {
namespace {

TEST(Nt4WireTest, Rfc6455AcceptKeyAndTeamIp) {
  // Official RFC 6455 Section 1.3 test vector
  EXPECT_EQ(ComputeWebSocketAcceptKey("dGhlIHNhbXBsZSBub25jZQ=="),
            "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");
  EXPECT_EQ(TeamNumberToRoboRioIp(5687), "10.56.87.2");
  EXPECT_EQ(TeamNumberToRoboRioIp(254), "10.2.54.2");
  EXPECT_EQ(TeamNumberToRoboRioIp(0), "127.0.0.1");
}

TEST(Nt4WireTest, WpilibStructAndMessagePackRoundTrip) {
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
}

TEST(Nt4AdapterTest, RealLoopbackWebSocketPublishAndImuReceive) {
  // Bind an ephemeral loopback mock NT4.1 server.
  const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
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
  std::atomic<bool> got_pose3d{false};
  std::atomic<bool> got_rtt{false};
  Pose3d received_pose3d{};
  std::mutex srv_mu;

  std::thread server_thread([&]() {
    const int cfd = ::accept(listen_fd, nullptr, nullptr);
    if (cfd < 0) return;

    // Read HTTP Upgrade request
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
    // Extract Sec-WebSocket-Key
    const auto kpos = req.find("Sec-WebSocket-Key: ");
    ASSERT_NE(kpos, std::string::npos);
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

    // Announce gyro topic (id=42) and send yaw = 1.25 rad to the vision client!
    nlohmann::json ann = nlohmann::json::array({{
        {"method", "announce"},
        {"params", {{"name", "/vision/gyro_yaw_rad"}, {"id", 42}, {"type", "double"}}},
    }});
    auto ann_ws = EncodeWsFrame(
        WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann.dump().data()),
        ann.dump().size(), false);
    ::send(cfd, ann_ws.data(), ann_ws.size(), 0);

    Nt4BinaryFrame gyro_msg{42, 500000LL, static_cast<int32_t>(Nt4TypeId::kDouble),
                            1.25};
    auto g_mp = EncodeNt4DataFrame(gyro_msg);
    auto g_ws = EncodeWsFrame(WsOpcode::kBinary, g_mp.data(), g_mp.size(), false);
    ::send(cfd, g_ws.data(), g_ws.size(), 0);

    std::unordered_map<int32_t, std::string> pubuid_to_name;
    std::vector<uint8_t> rx;
    timeval tv{.tv_sec = 0, .tv_usec = 50000};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    while (!stop_server.load()) {
      uint8_t buf[4096];
      ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n <= 0) continue;
      rx.insert(rx.end(), buf, buf + n);
      WsFrame f;
      while (TryDecodeWsFrame(rx, f)) {
        if (f.opcode == WsOpcode::kText) {
          auto j = nlohmann::json::parse(f.payload.begin(), f.payload.end());
          for (const auto& m : j) {
            if (m.value("method", "") == "publish") {
              pubuid_to_name[m["params"]["pubuid"].get<int32_t>()] =
                  m["params"]["name"].get<std::string>();
            }
          }
        } else if (f.opcode == WsOpcode::kBinary) {
          std::vector<Nt4BinaryFrame> dfs;
          if (DecodeNt4DataFrames(f.payload.data(), f.payload.size(), dfs)) {
            for (const auto& df : dfs) {
              if (df.topic_id == -1) {
                // Reply with synthetic +5000 us server clock offset
                int64_t tx_us = std::get<int64_t>(df.value);
                Nt4BinaryFrame rtt_reply{
                    -1, tx_us + 5000LL, static_cast<int32_t>(Nt4TypeId::kInt),
                    tx_us};
                auto rmp = EncodeNt4DataFrame(rtt_reply);
                auto rws =
                    EncodeWsFrame(WsOpcode::kBinary, rmp.data(), rmp.size(), false);
                ::send(cfd, rws.data(), rws.size(), 0);
                got_rtt.store(true);
              } else {
                auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
                if (it != pubuid_to_name.end() &&
                    it->second == "/vision/front_left/pose3d") {
                  const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                  auto p = DecodeWpilibPose3dStruct(raw.data(), raw.size());
                  if (p.has_value()) {
                    std::lock_guard lk(srv_mu);
                    received_pose3d = *p;
                    got_pose3d.store(true);
                  }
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
  NetworkTablesAdapter adapter(cfg);
  adapter.Start();

  // Wait for connection + RTT sync
  for (int i = 0; i < 60 && !(adapter.is_connected() && got_rtt.load()); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(adapter.is_connected());
  EXPECT_TRUE(got_rtt.load());

  // Verify inbound gyro yaw became a valid IMU prior!
  std::optional<gpu_apriltags::ImuPrior> prior;
  for (int i = 0; i < 40 && !prior.has_value(); ++i) {
    prior = adapter.LatestImuPrior();
    if (!prior) std::this_thread::sleep_for(std::chrono::milliseconds(15));
  }
  ASSERT_TRUE(prior.has_value());
  EXPECT_NEAR(prior->yaw_rad, 1.25, 1e-6);

  // Publish a vision frame and verify the server receives exact WPILib Pose3d struct!
  FrameResult fr;
  fr.camera_name = "front_left";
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

  for (int i = 0; i < 60 && !got_pose3d.load(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(got_pose3d.load());
  {
    std::lock_guard lk(srv_mu);
    EXPECT_DOUBLE_EQ(received_pose3d.x_m, 3.25);
    EXPECT_DOUBLE_EQ(received_pose3d.y_m, 4.10);
    EXPECT_DOUBLE_EQ(received_pose3d.z_m, 0.02);
  }

  adapter.Stop();
  stop_server.store(true);
  if (server_thread.joinable()) server_thread.join();
  ::close(listen_fd);
}

}  // namespace
}  // namespace vision::nt4
