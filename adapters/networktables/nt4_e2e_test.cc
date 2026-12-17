#include <arpa/inet.h>
#include <fcntl.h>
#include <gtest/gtest.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <set>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "adapters/networktables/nt4_adapter.hpp"
#include "adapters/networktables/nt4_wire.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/recording.hpp"
#include "core/time.hpp"
#include "server/vision_server.hpp"

namespace vision::nt4 {
namespace {

bool SendAllFd(int fd, const uint8_t* data, size_t len) {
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

class MockRobotNt4Server {
 public:
  explicit MockRobotNt4Server(int64_t fpga_offset_us,
                              double initial_gyro_yaw_rad = 0.0,
                              ClockFn clock_fn = {})
      : fpga_offset_us_(fpga_offset_us),
        gyro_yaw_rad_(initial_gyro_yaw_rad),
        clock_fn_(std::move(clock_fn)) {}

  ~MockRobotNt4Server() { Stop(); }

  bool Start() {
    const int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (lfd < 0) return false;
    int one = 1;
    ::setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    {
      const int lfl = ::fcntl(lfd, F_GETFL, 0);
      if (lfl >= 0) ::fcntl(lfd, F_SETFL, lfl | O_NONBLOCK);
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = 0;
    if (::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(lfd, 4) != 0) {
      ::close(lfd);
      return false;
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) != 0) {
      ::close(lfd);
      return false;
    }
    {
      std::lock_guard lk(fd_mu_);
      listen_fd_ = lfd;
    }
    port_ = ntohs(addr.sin_port);
    stop_.store(false, std::memory_order_release);
    thread_ = std::thread([this]() { Run(); });
    return true;
  }

  void Stop() {
    stop_.store(true, std::memory_order_release);
    {
      std::lock_guard lk(fd_mu_);
      if (listen_fd_ >= 0) ::shutdown(listen_fd_, SHUT_RDWR);
      if (active_cfd_ >= 0) ::shutdown(active_cfd_, SHUT_RDWR);
    }
    if (thread_.joinable()) thread_.join();
    std::lock_guard lk(fd_mu_);
    if (listen_fd_ >= 0) {
      ::close(listen_fd_);
      listen_fd_ = -1;
    }
  }

  void SetGyroYaw(double yaw_rad) {
    gyro_yaw_rad_.store(yaw_rad, std::memory_order_release);
    force_gyro_push_.store(true, std::memory_order_release);
  }

  void SetSimRobotPose(std::optional<Pose3d> pose) {
    {
      std::lock_guard lk(sim_pose_mu_);
      sim_robot_pose_ = pose;
    }
    force_sim_pose_push_.store(true, std::memory_order_release);
  }

  uint16_t port() const noexcept { return port_; }
  int64_t fpga_offset_us() const noexcept { return fpga_offset_us_; }

  struct Snapshot {
    std::map<std::string, std::string> schemas;
    std::set<std::string> retained_topics;
    std::set<std::string> subscribed_topics;
    std::optional<bool> demo_mode;
    std::optional<bool> healthy;
    std::vector<bool> healthy_history;
    std::optional<std::string> layout_error;
    int client_connect_count{0};
    int64_t latest_heartbeat{0};
    int heartbeat_updates{0};
    bool fused_has_target{false};
    std::optional<Pose3d> fused_pose3d;
    int64_t fused_pose3d_ts_us{0};
    std::optional<Pose2d> fused_pose2d;
    std::optional<VisionObservationWire> fused_observation;
    std::vector<double> fused_stddevs;
    std::vector<std::string> fused_contributing_cameras;
    std::map<std::string, Pose3d> cam_pose3d;
    std::map<std::string, int64_t> cam_pose3d_ts_us;
    std::map<std::string, Pose2d> cam_pose2d;
    std::map<std::string, VisionObservationWire> cam_observation;
    std::map<std::string, std::vector<double>> cam_stddevs;
    std::map<std::string, std::vector<int64_t>> cam_tag_ids;
    std::map<std::string, bool> cam_has_target;
    std::map<std::string, bool> cam_healthy;
    std::map<std::string, std::string> cam_pose_trust;
    int rtt_pings_answered{0};
  };

  Snapshot GetSnapshot() const {
    std::lock_guard lk(mu_);
    return snap_;
  }

 private:
  int64_t NowNs() const noexcept {
    return clock_fn_ ? clock_fn_() : steady_now_ns();
  }

  void Run() {
    while (!stop_.load(std::memory_order_acquire)) {
      int lfd = -1;
      {
        std::lock_guard lk(fd_mu_);
        lfd = listen_fd_;
      }
      if (lfd < 0) break;
      int cfd = -1;
      while (!stop_.load(std::memory_order_acquire)) {
        pollfd pfd{.fd = lfd, .events = POLLIN, .revents = 0};
        const int pr = ::poll(&pfd, 1, 20);
        if (pr < 0) {
          if (errno == EINTR) continue;
          break;
        }
        if (pr == 0) continue;
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) break;
        cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd >= 0) break;
        if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
        break;
      }
      if (cfd < 0) break;
      {
        const int cfl = ::fcntl(cfd, F_GETFL, 0);
        if (cfl >= 0 && (cfl & O_NONBLOCK)) {
          ::fcntl(cfd, F_SETFL, cfl & ~O_NONBLOCK);
        }
      }
      {
        std::lock_guard lk(fd_mu_);
        if (stop_.load(std::memory_order_acquire)) {
          ::close(cfd);
          break;
        }
        active_cfd_ = cfd;
      }
      auto close_client = [&]() {
        {
          std::lock_guard lk(fd_mu_);
          if (active_cfd_ == cfd) active_cfd_ = -1;
        }
        ::close(cfd);
      };

      int one = 1;
      ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
      ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
      timeval tv{.tv_sec = 0, .tv_usec = 15000};
      ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

      std::string req;
      char hbuf[2048];
      int hdr_timeouts = 0;
      while (!stop_.load(std::memory_order_acquire) &&
             req.find("\r\n\r\n") == std::string::npos && req.size() < 8192) {
        const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
        if (n > 0) {
          req.append(hbuf, static_cast<size_t>(n));
          continue;
        }
        if (n == 0) break;
        if (errno == EINTR) continue;
        if ((errno == EAGAIN || errno == EWOULDBLOCK) && ++hdr_timeouts < 100) {
          continue;
        }
        break;
      }
      const auto kpos = req.find("Sec-WebSocket-Key: ");
      if (kpos == std::string::npos) {
        close_client();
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
      if (!SendAllFd(cfd, reinterpret_cast<const uint8_t*>(resp.data()),
                     resp.size())) {
        close_client();
        continue;
      }
      {
        std::lock_guard lk(mu_);
        ++snap_.client_connect_count;
      }

      const std::string ann = nlohmann::json::array({
          {{"method", "announce"},
           {"params",
            {{"name", "/vision/gyro_yaw_rad"}, {"id", 42}, {"type", "double"}}}},
          {{"method", "announce"},
           {"params",
            {{"name", "/vision/gyro_rotation2d"},
             {"id", 43},
             {"type", "struct:Rotation2d"}}}},
          {{"method", "announce"},
           {"params",
            {{"name", "/vision/sim/robot_pose"},
             {"id", 44},
             {"type", "struct:Pose3d"}}}},
      }).dump();
      auto ann_ws = EncodeWsFrame(
          WsOpcode::kText, reinterpret_cast<const uint8_t*>(ann.data()),
          ann.size(), false);
      SendAllFd(cfd, ann_ws.data(), ann_ws.size());

      std::unordered_map<int32_t, std::string> pubuid_to_name;
      std::vector<uint8_t> rx;
      int64_t last_gyro_ns = 0;
      int64_t last_sim_pose_ns = 0;

      while (!stop_.load(std::memory_order_acquire)) {
        const int64_t now_ns = NowNs();
        if (force_gyro_push_.exchange(false, std::memory_order_acq_rel) ||
            now_ns - last_gyro_ns >= 15'000'000LL) {
          const double yaw = gyro_yaw_rad_.load(std::memory_order_acquire);
          const int64_t srv_us = (now_ns / 1000LL) + fpga_offset_us_;
          auto d_mp = EncodeNt4DataFrame(Nt4BinaryFrame{
              42, srv_us, static_cast<int32_t>(Nt4TypeId::kDouble), yaw});
          auto r_mp = EncodeNt4DataFrame(Nt4BinaryFrame{
              43, srv_us, static_cast<int32_t>(Nt4TypeId::kRaw),
              EncodeWpilibRotation2dStruct(yaw)});
          d_mp.insert(d_mp.end(), r_mp.begin(), r_mp.end());
          auto g_ws = EncodeWsFrame(WsOpcode::kBinary, d_mp.data(), d_mp.size(),
                                    false);
          if (!SendAllFd(cfd, g_ws.data(), g_ws.size())) break;
          last_gyro_ns = now_ns;
        }
        if (force_sim_pose_push_.exchange(false, std::memory_order_acq_rel) ||
            now_ns - last_sim_pose_ns >= 20'000'000LL) {
          std::optional<Pose3d> sp;
          {
            std::lock_guard lk(sim_pose_mu_);
            sp = sim_robot_pose_;
          }
          if (sp.has_value()) {
            const int64_t srv_us = (now_ns / 1000LL) + fpga_offset_us_;
            auto p_mp = EncodeNt4DataFrame(Nt4BinaryFrame{
                44, srv_us, static_cast<int32_t>(Nt4TypeId::kRaw),
                EncodeWpilibPose3dStruct(*sp)});
            auto p_ws = EncodeWsFrame(WsOpcode::kBinary, p_mp.data(),
                                      p_mp.size(), false);
            if (!SendAllFd(cfd, p_ws.data(), p_ws.size())) break;
            last_sim_pose_ns = now_ns;
          }
        }

        uint8_t buf[8192];
        const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
        if (n == 0) break;
        if (n < 0) {
          if (errno == EINTR || errno == EAGAIN || errno == EWOULDBLOCK) continue;
          break;
        }
        rx.insert(rx.end(), buf, buf + n);
        WsFrame wf;
        while (TryDecodeWsFrame(rx, wf)) {
          if (wf.opcode == WsOpcode::kText) {
            auto j = nlohmann::json::parse(wf.payload.begin(), wf.payload.end());
            for (const auto& m : j) {
              const auto method = m.value("method", "");
              if (method == "publish") {
                const auto& p = m["params"];
                const int32_t uid = p["pubuid"].get<int32_t>();
                const std::string name = p["name"].get<std::string>();
                {
                  std::lock_guard lk(mu_);
                  pubuid_to_name[uid] = name;
                  if (p.contains("properties") &&
                      p["properties"].value("retained", false)) {
                    snap_.retained_topics.insert(name);
                  }
                }
              } else if (method == "subscribe" && m.contains("params") &&
                         m["params"].contains("topics")) {
                std::lock_guard lk(mu_);
                for (const auto& t : m["params"]["topics"]) {
                  if (t.is_string()) {
                    snap_.subscribed_topics.insert(t.get<std::string>());
                  }
                }
              }
            }
          } else if (wf.opcode == WsOpcode::kBinary) {
            std::vector<Nt4BinaryFrame> dfs;
            if (!DecodeNt4DataFrames(wf.payload.data(), wf.payload.size(),
                                     dfs)) {
              continue;
            }
            for (const auto& df : dfs) {
              if (df.topic_id == -1) {
                const int64_t tx_us = std::get<int64_t>(df.value);
                const int64_t srv_us = (NowNs() / 1000LL) + fpga_offset_us_;
                auto rmp = EncodeNt4DataFrame(Nt4BinaryFrame{
                    -1, srv_us, static_cast<int32_t>(Nt4TypeId::kInt), tx_us});
                auto rws = EncodeWsFrame(WsOpcode::kBinary, rmp.data(),
                                         rmp.size(), false);
                SendAllFd(cfd, rws.data(), rws.size());
                std::lock_guard lk(mu_);
                ++snap_.rtt_pings_answered;
                continue;
              }
              std::lock_guard lk(mu_);
              auto it = pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
              if (it == pubuid_to_name.end()) continue;
              const std::string& tname = it->second;

              if (tname.rfind("/.schema/struct:", 0) == 0 &&
                  std::holds_alternative<std::vector<uint8_t>>(df.value)) {
                const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                snap_.schemas[tname] = std::string(raw.begin(), raw.end());
              } else if (tname == "/vision/demo" &&
                         std::holds_alternative<bool>(df.value)) {
                snap_.demo_mode = std::get<bool>(df.value);
              } else if (tname == "/vision/healthy" &&
                         std::holds_alternative<bool>(df.value)) {
                const bool h = std::get<bool>(df.value);
                snap_.healthy = h;
                snap_.healthy_history.push_back(h);
              } else if (tname == "/vision/layout_error" &&
                         std::holds_alternative<std::string>(df.value)) {
                snap_.layout_error = std::get<std::string>(df.value);
              } else if (tname == "/vision/heartbeat" &&
                         std::holds_alternative<int64_t>(df.value)) {
                snap_.latest_heartbeat = std::get<int64_t>(df.value);
                ++snap_.heartbeat_updates;
              } else if (tname == "/vision/fused/has_target" &&
                         std::holds_alternative<bool>(df.value)) {
                snap_.fused_has_target = std::get<bool>(df.value);
              } else if (tname == "/vision/fused/observation" &&
                         std::holds_alternative<std::vector<uint8_t>>(
                             df.value)) {
                const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                if (auto obs = DecodeWpilibVisionObservationStruct(raw.data(),
                                                                  raw.size())) {
                  snap_.fused_observation = *obs;
                }
              } else if (tname == "/vision/fused/pose3d" &&
                         std::holds_alternative<std::vector<uint8_t>>(
                             df.value)) {
                const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                EXPECT_EQ(raw.size(), 56u);
                if (auto p = DecodeWpilibPose3dStruct(raw.data(), raw.size())) {
                  snap_.fused_pose3d = *p;
                  snap_.fused_pose3d_ts_us = df.timestamp_us;
                }
              } else if (tname == "/vision/fused/pose2d" &&
                         std::holds_alternative<std::vector<uint8_t>>(
                             df.value)) {
                const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                EXPECT_EQ(raw.size(), 24u);
                if (auto p = DecodeWpilibPose2dStruct(raw.data(), raw.size())) {
                  snap_.fused_pose2d = *p;
                }
              } else if (tname == "/vision/fused/stddevs" &&
                         std::holds_alternative<std::vector<double>>(
                             df.value)) {
                snap_.fused_stddevs = std::get<std::vector<double>>(df.value);
              } else if (tname == "/vision/fused/contributing_cameras" &&
                         std::holds_alternative<std::vector<std::string>>(
                             df.value)) {
                snap_.fused_contributing_cameras =
                    std::get<std::vector<std::string>>(df.value);
              } else if (tname.rfind("/vision/", 0) == 0) {
                const auto rest = tname.substr(8);
                const auto sl = rest.find('/');
                if (sl != std::string::npos) {
                  const std::string cam = rest.substr(0, sl);
                  const std::string leaf = rest.substr(sl + 1);
                  if (leaf == "pose3d" &&
                      std::holds_alternative<std::vector<uint8_t>>(df.value)) {
                    const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                    if (auto p =
                            DecodeWpilibPose3dStruct(raw.data(), raw.size())) {
                      snap_.cam_pose3d[cam] = *p;
                      snap_.cam_pose3d_ts_us[cam] = df.timestamp_us;
                    }
                  } else if (leaf == "pose2d" &&
                             std::holds_alternative<std::vector<uint8_t>>(
                                 df.value)) {
                    const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                    if (auto p =
                            DecodeWpilibPose2dStruct(raw.data(), raw.size())) {
                      snap_.cam_pose2d[cam] = *p;
                    }
                  } else if (leaf == "stddevs" &&
                             std::holds_alternative<std::vector<double>>(
                                 df.value)) {
                    snap_.cam_stddevs[cam] =
                        std::get<std::vector<double>>(df.value);
                  } else if (leaf == "tag_ids" &&
                             std::holds_alternative<std::vector<int64_t>>(
                                 df.value)) {
                    snap_.cam_tag_ids[cam] =
                        std::get<std::vector<int64_t>>(df.value);
                  } else if (leaf == "has_target" &&
                             std::holds_alternative<bool>(df.value)) {
                    snap_.cam_has_target[cam] = std::get<bool>(df.value);
                  } else if (leaf == "healthy" &&
                             std::holds_alternative<bool>(df.value)) {
                    snap_.cam_healthy[cam] = std::get<bool>(df.value);
                  } else if (leaf == "pose_trust" &&
                             std::holds_alternative<std::string>(df.value)) {
                    snap_.cam_pose_trust[cam] =
                        std::get<std::string>(df.value);
                  } else if (leaf == "observation" &&
                             std::holds_alternative<std::vector<uint8_t>>(
                                 df.value)) {
                    const auto& raw = std::get<std::vector<uint8_t>>(df.value);
                    if (auto obs = DecodeWpilibVisionObservationStruct(
                            raw.data(), raw.size())) {
                      snap_.cam_observation[cam] = *obs;
                    }
                  }
                }
              }
            }
          }
        }
      }
      close_client();
    }
  }

  const int64_t fpga_offset_us_{0};
  std::atomic<double> gyro_yaw_rad_{0.0};
  std::atomic<bool> force_gyro_push_{false};
  mutable std::mutex sim_pose_mu_;
  std::optional<Pose3d> sim_robot_pose_;
  std::atomic<bool> force_sim_pose_push_{false};
  const ClockFn clock_fn_;
  mutable std::mutex fd_mu_;
  int listen_fd_{-1};
  int active_cfd_{-1};
  uint16_t port_{0};
  std::atomic<bool> stop_{false};
  std::thread thread_;
  mutable std::mutex mu_;
  Snapshot snap_;
};

std::filesystem::path UniqueTestTempDir(const std::string& name) {
  if (const char* bazel_tmp = std::getenv("TEST_TMPDIR");
      bazel_tmp && bazel_tmp[0] != '\0') {
    return std::filesystem::path(bazel_tmp) / name;
  }
  return std::filesystem::temp_directory_path() /
         (name + "_" + std::to_string(static_cast<long>(::getpid())));
}

std::string DoHttpGet(uint16_t port, const std::string& path) {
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
  const std::string req =
      "GET " + path + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
  SendAllFd(fd, reinterpret_cast<const uint8_t*>(req.data()), req.size());
  std::string raw;
  char buf[4096];
  for (;;) {
    const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    raw.append(buf, static_cast<size_t>(n));
  }
  ::close(fd);
  const auto sep = raw.find("\r\n\r\n");
  return sep == std::string::npos ? "" : raw.substr(sep + 4);
}

TEST(Nt4E2eTest, FullDemoLoopSchemasRttClockSyncGyroAndFusedPose) {
  constexpr int64_t kRobotOffsetUs = 250'000LL;
  MockRobotNt4Server mock_robot(kRobotOffsetUs, /*initial_gyro_yaw_rad=*/0.05);
  ASSERT_TRUE(mock_robot.Start());

  const auto tmp_root = UniqueTestTempDir("vision_nt4_e2e_test");
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  server::ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 2;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.record_dir = tmp_root / "rec";
  cfg.config_path = tmp_root / "cfg.json";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = mock_robot.port();
  cfg.nt4_config.reconnect_interval_ms = 50;

  server::VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());

  // Wait for rapid 5-sample RTT sync + live fused pose publishing over NT4.1
  MockRobotNt4Server::Snapshot snap;
  nlohmann::json http_state;
  for (int i = 0; i < 200; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.fused_has_target && snap.fused_pose3d.has_value() &&
        snap.fused_pose2d.has_value() && snap.fused_stddevs.size() == 3 &&
        snap.fused_contributing_cameras.size() >= 2u &&
        snap.cam_pose3d.count("front-left") == 1) {
      const std::string body = DoHttpGet(srv.bound_port(), "/api/state");
      if (!body.empty()) {
        http_state = nlohmann::json::parse(body);
        if (http_state.contains("nt4") &&
            http_state["nt4"].value("clock_synced", false)) {
          break;
        }
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(40));
  }
  if (!http_state.contains("nt4")) {
    const std::string body = DoHttpGet(srv.bound_port(), "/api/state");
    if (!body.empty()) http_state = nlohmann::json::parse(body);
  }

  ASSERT_TRUE(http_state.contains("nt4"));
  EXPECT_TRUE(http_state["nt4"]["connected"].get<bool>());
  EXPECT_TRUE(http_state["nt4"]["clock_synced"].get<bool>());
  EXPECT_NEAR(http_state["nt4"]["server_offset_us"].get<double>(),
              static_cast<double>(kRobotOffsetUs), 15000.0);

  // Retained WPILib struct schemas + /vision/demo boolean
  EXPECT_EQ(snap.schemas["/.schema/struct:Pose3d"],
            "Translation3d translation;Rotation3d rotation");
  EXPECT_EQ(snap.schemas["/.schema/struct:Pose2d"],
            "Translation2d translation;Rotation2d rotation");
  EXPECT_EQ(snap.schemas["/.schema/struct:Rotation2d"], "double value");
  EXPECT_TRUE(snap.retained_topics.count("/.schema/struct:Pose3d") == 1);
  EXPECT_TRUE(snap.retained_topics.count("/.schema/struct:Pose2d") == 1);
  EXPECT_TRUE(snap.retained_topics.count("/.schema/struct:Rotation2d") == 1);
  ASSERT_TRUE(snap.demo_mode.has_value());
  EXPECT_TRUE(*snap.demo_mode);

  // Fused pose + stddevs + per-camera Pose3d + tag_ids + RTT clock-offset timestamp
  EXPECT_TRUE(snap.fused_has_target);
  ASSERT_TRUE(snap.fused_pose3d.has_value());
  ASSERT_TRUE(snap.fused_pose2d.has_value());
  ASSERT_EQ(snap.fused_stddevs.size(), 3u);
  EXPECT_GT(snap.fused_stddevs[0], 0.0);
  EXPECT_GT(snap.fused_stddevs[1], 0.0);
  EXPECT_GT(snap.fused_stddevs[2], 0.0);
  EXPECT_GE(snap.fused_contributing_cameras.size(), 2u);
  ASSERT_TRUE(snap.cam_tag_ids.count("front-left") == 1);
  EXPECT_FALSE(snap.cam_tag_ids["front-left"].empty());

  const int64_t host_now_us = steady_now_ns() / 1000LL;
  const int64_t converted_host_us = snap.fused_pose3d_ts_us - kRobotOffsetUs;
  // Must be within 1.5s of host monotonic steady clock (definitely NOT offset!)
  EXPECT_LT(std::abs(host_now_us - converted_host_us), 1'500'000LL);

  if (http_state["fusion"].contains("truth")) {
    const auto& tr = http_state["fusion"]["truth"];
    const double dx = snap.fused_pose2d->x_m - tr["x_m"].get<double>();
    const double dy = snap.fused_pose2d->y_m - tr["y_m"].get<double>();
    EXPECT_LT(std::hypot(dx, dy), 0.35);
  }

  srv.Stop();
  mock_robot.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(Nt4E2eTest, UpsideDownRoll180AndPositionInvariantStddevsAndGyroRoundTrip) {
  constexpr int64_t kRobotOffsetUs = -180'000LL;
  constexpr double kGyroYawRad = 0.42;
  std::atomic<int64_t> fake_now_ns{1'000'000'000'000LL};
  ClockFn test_clock = [&fake_now_ns]() -> int64_t {
    return fake_now_ns.load(std::memory_order_acquire);
  };

  MockRobotNt4Server mock_robot(kRobotOffsetUs, kGyroYawRad, test_clock);
  ASSERT_TRUE(mock_robot.Start());

  NetworkTablesConfig ncfg;
  ncfg.enabled = true;
  ncfg.use_imu_prior = true;
  ncfg.server_host = "127.0.0.1";
  ncfg.server_port = mock_robot.port();
  ncfg.reconnect_interval_ms = 50;
  ncfg.clock_fn = test_clock;
  NetworkTablesAdapter adapter(ncfg);
  adapter.Start();

  // Deterministically step fake_now_ns after each RTT reply so RTT == 0 us
  // and 5-sample RTT sync completes with zero wall-clock jitter.
  int expected_pongs = 1;
  for (int i = 0; i < 200 && !adapter.clock_synced(); ++i) {
    const int answered = mock_robot.GetSnapshot().rtt_pings_answered;
    if (answered >= expected_pongs) {
      expected_pongs = answered + 1;
      fake_now_ns.fetch_add(20'000'000LL, std::memory_order_acq_rel);
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(adapter.clock_synced());
  EXPECT_EQ(adapter.server_time_offset_us(), kRobotOffsetUs);

  // Trigger a gyro sample at the deterministic timestamp and wait for it.
  mock_robot.SetGyroYaw(kGyroYawRad);
  const int64_t shared_capture_ns = fake_now_ns.load(std::memory_order_acquire);
  std::optional<gpu_apriltags::ImuPrior> prior;
  for (int i = 0; i < 100; ++i) {
    prior = adapter.ImuPriorAt(shared_capture_ns);
    if (prior.has_value()) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(prior.has_value());
  EXPECT_NEAR(prior->yaw_rad, kGyroYawRad, 1e-4);

  auto run_pose_and_publish = [&](double shift_x, double shift_y,
                                  const std::string& cam_name,
                                  double roll_deg) -> std::vector<double> {
    // Build a 3-tag planar wall shifted by (shift_x, shift_y) so relative
    // camera-to-tag geometry is identical across field positions.
    FieldLayout layout;
    layout.name = "Shifted Test Wall";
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
    const auto extrinsics =
        CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.45, 0.0, -5.0, roll_deg);

    PipelineConfig pcfg;
    pcfg.camera_id = 0;
    pcfg.camera_name = cam_name;
    pcfg.camera_model = cam_model;
    pcfg.extrinsics = extrinsics;
    pcfg.layout = layout;
    pcfg.calibrated = true;
    pcfg.detector.backend = "cpu";
    VisionPipeline pipeline(pcfg);

    const double robot_x = 1.8 + shift_x;
    const double robot_y = 4.0 + shift_y;
    const auto T_field_robot =
        MakeFieldRobotPose(robot_x, robot_y, kGyroYawRad, 0.0);

    std::vector<uint8_t> gray;
    RenderFieldTagsGray8(layout, cam_model, extrinsics, T_field_robot, gray);

    FrameMetadata meta;
    meta.camera_id = 0;
    meta.sequence_number = 1;
    meta.capture_time_ns = shared_capture_ns;
    meta.timestamp_kind = TimestampKind::kExposure;
    meta.width = 1280;
    meta.height = 720;
    meta.stride = 1280;
    meta.format = PixelFormat::kGray8;
    Frame frame = Frame::Borrowed(meta, gray.data(), gray.size());

    const FrameResult res = pipeline.ProcessFrame(frame, &(*prior));
    EXPECT_TRUE(res.success);
    EXPECT_TRUE(res.pose.valid);
    EXPECT_TRUE(res.pose.used_imu_prior);
    EXPECT_NEAR(res.pose.pose_2d.x_m, robot_x, 0.05);
    EXPECT_NEAR(res.pose.pose_2d.y_m, robot_y, 0.05);
    EXPECT_NEAR(res.pose.pose_2d.yaw_rad, kGyroYawRad, 0.03);

    CameraTelemetry tel;
    tel.healthy = true;
    tel.fps = 30.0;
    tel.latency_ms = res.process_time_us / 1000.0;
    adapter.PublishFrame(res, tel);

    const std::string slug = SanitizeNt4TopicSegment(cam_name);
    MockRobotNt4Server::Snapshot s;
    for (int i = 0; i < 40; ++i) {
      s = mock_robot.GetSnapshot();
      if (s.cam_pose3d.count(slug) == 1 && s.cam_stddevs.count(slug) == 1) {
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(15));
    }
    EXPECT_TRUE(s.cam_has_target[slug]);
    EXPECT_NEAR(s.cam_pose3d[slug].x_m, robot_x, 0.05);
    EXPECT_NEAR(s.cam_pose3d[slug].y_m, robot_y, 0.05);
    const int64_t expected_ts_us =
        (res.capture_time_ns / 1000LL) + kRobotOffsetUs;
    EXPECT_EQ(s.cam_pose3d_ts_us[slug], expected_ts_us);
    return s.cam_stddevs[slug];
  };

  // Upside-down mounted camera (roll_deg = 180) at near-origin vs far field
  const auto std_near = run_pose_and_publish(0.0, 0.0, "cam-near", 180.0);
  const auto std_far = run_pose_and_publish(12.0, 6.0, "cam-far", 180.0);
  ASSERT_EQ(std_near.size(), 3u);
  ASSERT_EQ(std_far.size(), 3u);
  EXPECT_NEAR(std_near[0], std_far[0], 1e-4);
  EXPECT_NEAR(std_near[1], std_far[1], 1e-4);
  EXPECT_NEAR(std_near[2], std_far[2], 1e-4);

  adapter.Stop();
  mock_robot.Stop();
}

TEST(Nt4E2eTest, FailedExplicitLayoutPublishesUnhealthyAndLayoutError) {
  MockRobotNt4Server mock_robot(0LL, 0.0);
  ASSERT_TRUE(mock_robot.Start());

  const auto tmp_root = UniqueTestTempDir("vision_nt4_bad_layout_test");
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  server::ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.field_layout_path = (tmp_root / "missing_layout.json").string();
  cfg.record_dir = tmp_root / "rec";
  cfg.config_path = tmp_root / "cfg.json";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = mock_robot.port();
  cfg.nt4_config.reconnect_interval_ms = 50;

  server::VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());

  MockRobotNt4Server::Snapshot snap;
  for (int i = 0; i < 120; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.has_value() && snap.layout_error.has_value()) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(snap.healthy.has_value());
  EXPECT_FALSE(*snap.healthy);
  ASSERT_TRUE(snap.layout_error.has_value());
  EXPECT_NE(snap.layout_error->find("missing_layout.json"), std::string::npos);
  EXPECT_FALSE(snap.fused_has_target);
  EXPECT_TRUE(snap.fused_pose3d == std::nullopt);

  srv.Stop();
  mock_robot.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(Nt4E2eTest, InvalidCameraExtrinsicsPublishesUnhealthyAndRecovers) {
  MockRobotNt4Server mock_robot(0LL, 0.0);
  ASSERT_TRUE(mock_robot.Start());

  const auto tmp_root = UniqueTestTempDir("vision_nt4_bad_extrinsics_test");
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
          {"enabled", true},
          {"extrinsics", {{"x_m", 99.0}, {"y_m", 0.1}, {"z_m", 0.5}}},
          {"calibrations",
           {{"1280x720",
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

  server::ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 1280;
  cfg.height = 720;
  cfg.fps = 15.0;
  cfg.record_dir = tmp_root / "rec";
  cfg.config_path = cfg_path;
  cfg.load_persisted_config = true;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = mock_robot.port();
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.nt4_enabled_override = true;
  cfg.nt4_host_override = true;
  cfg.nt4_port_override = true;

  server::VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());

  MockRobotNt4Server::Snapshot snap;
  for (int i = 0; i < 150; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.has_value() && snap.layout_error.has_value() &&
        snap.cam_healthy.count("front-left") == 1 &&
        snap.cam_has_target.count("front-left") == 1 &&
        snap.cam_pose_trust.count("front-left") == 1) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(snap.healthy.has_value());
  EXPECT_FALSE(*snap.healthy);
  ASSERT_TRUE(snap.layout_error.has_value());
  EXPECT_NE(snap.layout_error->find("extrinsics"), std::string::npos);
  ASSERT_EQ(snap.cam_healthy.count("front-left"), 1u);
  EXPECT_FALSE(snap.cam_healthy["front-left"]);
  ASSERT_EQ(snap.cam_has_target.count("front-left"), 1u);
  EXPECT_FALSE(snap.cam_has_target["front-left"]);
  EXPECT_EQ(snap.cam_pose_trust["front-left"], "invalid_extrinsics");
  EXPECT_FALSE(snap.fused_has_target);
  EXPECT_TRUE(snap.cam_pose3d.count("front-left") == 0);

  // Repair extrinsics via HTTP POST /api/cameras/<key>/extrinsics and verify
  // NT4 per-camera healthy, global healthy, layout_error, and target recover!
  const int hfd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(hfd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(srv.bound_port());
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::connect(hfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  const std::string ext_body =
      R"({"x_m":0.25,"y_m":0.18,"z_m":0.45,"roll_deg":0.0,"pitch_deg":-5.0,"yaw_deg":0.0})";
  const std::string req =
      "POST /api/cameras/usb-macmini-port1/extrinsics HTTP/1.1\r\n"
      "Host: localhost\r\nContent-Type: application/json\r\n"
      "Content-Length: " +
      std::to_string(ext_body.size()) + "\r\nConnection: close\r\n\r\n" +
      ext_body;
  SendAllFd(hfd, reinterpret_cast<const uint8_t*>(req.data()), req.size());
  std::string resp;
  char rbuf[4096];
  for (;;) {
    const ssize_t n = ::recv(hfd, rbuf, sizeof(rbuf), 0);
    if (n <= 0) break;
    resp.append(rbuf, static_cast<size_t>(n));
  }
  ::close(hfd);
  ASSERT_NE(resp.find("200 OK"), std::string::npos) << resp;

  for (int i = 0; i < 150; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.has_value() && *snap.healthy &&
        snap.layout_error.has_value() && snap.layout_error->empty() &&
        snap.cam_healthy["front-left"] && snap.cam_has_target["front-left"]) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(snap.healthy.value_or(false));
  EXPECT_TRUE(snap.layout_error.has_value() && snap.layout_error->empty());
  EXPECT_TRUE(snap.cam_healthy["front-left"]);
  EXPECT_TRUE(snap.cam_has_target["front-left"]);

  srv.Stop();
  mock_robot.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(Nt4E2eTest,
     OneBadCameraExtrinsicsKeepsGlobalHealthyTrueWhileHealthySiblingFuses) {
  MockRobotNt4Server mock_robot(0LL, 0.0);
  ASSERT_TRUE(mock_robot.Start());

  const auto tmp_root =
      UniqueTestTempDir("vision_nt4_partial_bad_extrinsics_test");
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
          {"enabled", true},
          {"requested_mode", {{"width", 640}, {"height", 360}, {"fps", 15.0}}},
          {"extrinsics", {{"x_m", 99.0}, {"y_m", 0.1}, {"z_m", 0.5}}},
          {"calibrations",
           {{"640x360",
             {{"distortion_model", "pinhole"},
              {"width", 640},
              {"height", 360},
              {"fx", 350.0},
              {"fy", 350.0},
              {"cx", 320.0},
              {"cy", 180.0},
              {"reproj_error_px", 0.19}}}}}}}}},
  };
  { std::ofstream(cfg_path) << raw_cfg.dump(2); }

  server::ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 2;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 15.0;
  cfg.field_layout_path = "demo-arena";
  cfg.record_dir = tmp_root / "rec";
  cfg.config_path = cfg_path;
  cfg.load_persisted_config = true;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = mock_robot.port();
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.nt4_enabled_override = true;
  cfg.nt4_host_override = true;
  cfg.nt4_port_override = true;

  server::VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());

  MockRobotNt4Server::Snapshot snap;
  for (int i = 0; i < 150; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.has_value() && snap.layout_error.has_value() &&
        snap.cam_healthy.count("front-left") == 1 &&
        snap.cam_healthy.count("front-right") == 1 &&
        snap.fused_has_target && snap.fused_pose3d.has_value()) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  // Global /vision/healthy stays true because healthy sibling front-right is
  // producing valid fused poses, while front-left is flagged unhealthy and
  // named in /vision/layout_error.
  EXPECT_TRUE(snap.healthy.value_or(false));
  ASSERT_TRUE(snap.layout_error.has_value());
  EXPECT_NE(snap.layout_error->find("front-left"), std::string::npos);
  ASSERT_EQ(snap.cam_healthy.count("front-left"), 1u);
  EXPECT_FALSE(snap.cam_healthy["front-left"]);
  ASSERT_EQ(snap.cam_healthy.count("front-right"), 1u);
  EXPECT_TRUE(snap.cam_healthy["front-right"]);
  EXPECT_TRUE(snap.fused_has_target);
  ASSERT_TRUE(snap.fused_pose3d.has_value());

  srv.Stop();
  mock_robot.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(Nt4E2eTest, WedgedCamerasStopFusedHeartbeat) {
  MockRobotNt4Server mock_robot(0LL, 0.0);
  ASSERT_TRUE(mock_robot.Start());

  const auto tmp_root = UniqueTestTempDir("vision_nt4_wedged_hb_test");
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  class WedgingCameraSource final : public CameraSource {
   public:
    WedgingCameraSource(const CameraSourceConfig& cfg,
                        std::shared_ptr<std::atomic<bool>> wedge,
                        std::shared_ptr<std::atomic<bool>> wedged_ack)
        : cfg_(cfg),
          wedge_(std::move(wedge)),
          wedged_ack_(std::move(wedged_ack)) {
      mode_.width = 320;
      mode_.height = 240;
      mode_.fps = 30.0;
      mode_.format = PixelFormat::kGray8;
    }
    ~WedgingCameraSource() override { Stop(); }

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
      std::lock_guard lk(cb_mu_);
      cb_ = std::move(cb);
    }
    void SetConnectionCallback(ConnectionCallback) override {}
    bool Start() override {
      if (running_.exchange(true)) return true;
      worker_ = std::thread([this]() {
        uint64_t seq = 0;
        std::vector<uint8_t> gray(mode_.width * mode_.height, 128u);
        while (running_.load(std::memory_order_acquire)) {
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          if (wedge_->load(std::memory_order_acquire)) {
            wedged_ack_->store(true, std::memory_order_release);
            continue;
          }
          FrameCallback cb;
          {
            std::lock_guard lk(cb_mu_);
            cb = cb_;
          }
          if (!cb) continue;
          FrameMetadata meta;
          meta.camera_id = cfg_.camera_id;
          meta.sequence_number = ++seq;
          meta.capture_time_ns = steady_now_ns();
          meta.width = mode_.width;
          meta.height = mode_.height;
          meta.stride = mode_.width;
          meta.format = PixelFormat::kGray8;
          cb(Frame::Borrowed(meta, gray.data(), gray.size()));
        }
      });
      return true;
    }
    void Stop() override {
      if (!running_.exchange(false)) return;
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
    std::shared_ptr<std::atomic<bool>> wedge_;
    std::shared_ptr<std::atomic<bool>> wedged_ack_;
    CameraMode mode_;
    std::mutex cb_mu_;
    FrameCallback cb_;
    std::atomic<bool> running_{false};
    std::thread worker_;
  };

  auto wedge = std::make_shared<std::atomic<bool>>(false);
  auto wedged_ack = std::make_shared<std::atomic<bool>>(false);

  const auto cfg_path = tmp_root / "cfg.json";
  const nlohmann::json raw_cfg = {
      {"schema_version", 1},
      {"match_lock", false},
      {"cameras",
       {{"wedge-cam",
         {{"stable_key", "wedge-cam"},
          {"name", "wedge-cam"},
          {"enabled", true},
          {"extrinsics",
           {{"x_m", 0.30},
            {"y_m", 0.0},
            {"z_m", 0.45},
            {"roll_rad", 0.0},
            {"pitch_rad", 0.0},
            {"yaw_rad", 0.0}}}}}}},
  };
  {
    std::ofstream ofs(cfg_path);
    ASSERT_TRUE(ofs.good());
    ofs << raw_cfg.dump(2);
  }

  server::ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.field_layout_path = "demo-arena";
  cfg.record_dir = tmp_root / "rec";
  cfg.config_path = cfg_path;
  cfg.load_persisted_config = true;
  cfg.nt4_config.enabled = true;
  cfg.nt4_enabled_override = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_host_override = true;
  cfg.nt4_config.server_port = mock_robot.port();
  cfg.nt4_port_override = true;
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    CaptureDevice d;
    d.id = "wedge-cam";
    d.stable_key = "wedge-cam";
    d.name = "wedge-cam";
    return {d};
  };
  cfg.camera_source_factory =
      [wedge, wedged_ack](
          const CameraSourceConfig& scfg) -> std::unique_ptr<CameraSource> {
    return std::make_unique<WedgingCameraSource>(scfg, wedge, wedged_ack);
  };

  server::VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());

  MockRobotNt4Server::Snapshot snap;
  for (int i = 0; i < 150; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.latest_heartbeat >= 2) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_GE(snap.latest_heartbeat, 2);

  // Wedge the camera and wait until the source thread acknowledges it has
  // stopped emitting frames, then verify /vision/heartbeat stops advancing
  // for a full 350 ms quiet window (past the 250 ms consumer watchdog).
  wedge->store(true, std::memory_order_release);
  for (int i = 0; i < 100 && !wedged_ack->load(std::memory_order_acquire);
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_TRUE(wedged_ack->load(std::memory_order_acquire));

  int64_t stable_hb = mock_robot.GetSnapshot().latest_heartbeat;
  auto stable_since = std::chrono::steady_clock::now();
  const auto deadline = stable_since + std::chrono::milliseconds(1500);
  bool heartbeat_stopped = false;
  while (std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    const int64_t cur_hb = mock_robot.GetSnapshot().latest_heartbeat;
    if (cur_hb != stable_hb) {
      stable_hb = cur_hb;
      stable_since = std::chrono::steady_clock::now();
    } else if (std::chrono::steady_clock::now() - stable_since >=
               std::chrono::milliseconds(350)) {
      heartbeat_stopped = true;
      break;
    }
  }
  EXPECT_TRUE(heartbeat_stopped)
      << "heartbeat kept advancing while camera was wedged (latest="
      << mock_robot.GetSnapshot().latest_heartbeat << ")";

  srv.Stop();
  mock_robot.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(Nt4E2eTest,
     StageFaultedSingleCameraPublishesUnhealthyAndFreezesHeartbeatAndRecovers) {
  MockRobotNt4Server mock_robot(0LL, 0.0);
  ASSERT_TRUE(mock_robot.Start());

  const auto tmp_root = UniqueTestTempDir("vision_nt4_stage_faulted_test");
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
          {"enabled", true},
          {"requested_mode", {{"width", 1280}, {"height", 720}, {"fps", 15.0}}},
          {"extrinsics",
           {{"x_m", 0.25},
            {"y_m", 0.18},
            {"z_m", 0.45},
            {"roll_deg", 0.0},
            {"pitch_deg", -5.0},
            {"yaw_deg", 0.0}}},
          {"pipeline_stages",
           nlohmann::json::array({{{"id", "disabled_stage"},
                                   {"kind", "color"},
                                   {"enabled", false}}})},
          {"calibrations",
           {{"1280x720",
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

  server::ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 1;
  cfg.width = 1280;
  cfg.height = 720;
  cfg.fps = 15.0;
  cfg.field_layout_path = "demo-arena";
  cfg.record_dir = tmp_root / "rec";
  cfg.config_path = cfg_path;
  cfg.load_persisted_config = true;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = mock_robot.port();
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.nt4_enabled_override = true;
  cfg.nt4_host_override = true;
  cfg.nt4_port_override = true;

  server::VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());

  MockRobotNt4Server::Snapshot snap;
  for (int i = 0; i < 150; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.has_value() && snap.layout_error.has_value() &&
        snap.cam_healthy.count("front-left") == 1 &&
        snap.cam_has_target.count("front-left") == 1) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(snap.healthy.has_value());
  EXPECT_FALSE(*snap.healthy);
  ASSERT_TRUE(snap.layout_error.has_value());
  EXPECT_NE(snap.layout_error->find("front-left"), std::string::npos);
  ASSERT_EQ(snap.cam_healthy.count("front-left"), 1u);
  EXPECT_FALSE(snap.cam_healthy["front-left"]);
  ASSERT_EQ(snap.cam_has_target.count("front-left"), 1u);
  EXPECT_FALSE(snap.cam_has_target["front-left"]);
  EXPECT_FALSE(snap.fused_has_target);
  EXPECT_TRUE(snap.cam_pose3d.count("front-left") == 0);

  // Heartbeat must stay frozen while the only enabled camera is stage-faulted.
  int64_t stable_hb = mock_robot.GetSnapshot().latest_heartbeat;
  auto stable_since = std::chrono::steady_clock::now();
  const auto freeze_deadline = stable_since + std::chrono::milliseconds(1500);
  bool heartbeat_stopped = false;
  while (std::chrono::steady_clock::now() < freeze_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    const int64_t cur_hb = mock_robot.GetSnapshot().latest_heartbeat;
    if (cur_hb != stable_hb) {
      stable_hb = cur_hb;
      stable_since = std::chrono::steady_clock::now();
    } else if (std::chrono::steady_clock::now() - stable_since >=
               std::chrono::milliseconds(350)) {
      heartbeat_stopped = true;
      break;
    }
  }
  EXPECT_TRUE(heartbeat_stopped)
      << "heartbeat kept advancing while single camera was stage-faulted (latest="
      << mock_robot.GetSnapshot().latest_heartbeat << ")";

  // Repair pipeline_stages via HTTP POST /api/cameras/<key>/config and verify
  // /vision/healthy, /vision/layout_error, per-camera health, heartbeat, and
  // fused pose all recover!
  const int hfd = ::socket(AF_INET, SOCK_STREAM, 0);
  ASSERT_GE(hfd, 0);
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(srv.bound_port());
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  ASSERT_EQ(::connect(hfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)), 0);
  const std::string cfg_body =
      R"({"pipeline_stages":[{"id":"apriltag","kind":"apriltag","enabled":true}]})";
  const std::string req =
      "POST /api/cameras/usb-macmini-port1/config HTTP/1.1\r\n"
      "Host: localhost\r\nContent-Type: application/json\r\n"
      "Content-Length: " +
      std::to_string(cfg_body.size()) + "\r\nConnection: close\r\n\r\n" +
      cfg_body;
  SendAllFd(hfd, reinterpret_cast<const uint8_t*>(req.data()), req.size());
  std::string resp;
  char rbuf[4096];
  for (;;) {
    const ssize_t n = ::recv(hfd, rbuf, sizeof(rbuf), 0);
    if (n <= 0) break;
    resp.append(rbuf, static_cast<size_t>(n));
  }
  ::close(hfd);
  ASSERT_NE(resp.find("200 OK"), std::string::npos) << resp;

  for (int i = 0; i < 150; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.has_value() && *snap.healthy &&
        snap.layout_error.has_value() && snap.layout_error->empty() &&
        snap.cam_healthy["front-left"] && snap.cam_has_target["front-left"] &&
        snap.fused_has_target && snap.fused_pose3d.has_value() &&
        snap.latest_heartbeat > stable_hb) {
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(snap.healthy.value_or(false));
  EXPECT_TRUE(snap.layout_error.has_value() && snap.layout_error->empty());
  EXPECT_TRUE(snap.cam_healthy["front-left"]);
  EXPECT_TRUE(snap.cam_has_target["front-left"]);
  EXPECT_TRUE(snap.fused_has_target);
  ASSERT_TRUE(snap.fused_pose3d.has_value());
  EXPECT_GT(snap.latest_heartbeat, stable_hb);

  srv.Stop();
  mock_robot.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(Nt4E2eTest,
     ReplayWithNullMountingPublishesInvalidExtrinsicsAndUnhealthyToNt4) {
  MockRobotNt4Server mock_robot(0LL, 0.0);
  ASSERT_TRUE(mock_robot.Start());

  const auto tmp_root = UniqueTestTempDir("vision_nt4_null_mount_replay");
  std::filesystem::remove_all(tmp_root);
  const auto replay_dir = tmp_root / "rec";
  std::filesystem::create_directories(replay_dir);

  // Record a session from an absent-mount camera so sidecars write
  // "mounting": null alongside valid intrinsics and visible AprilTags.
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

  server::ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.replay_dir = replay_dir;
  cfg.replay_fps = 25.0;
  cfg.replay_loop = true;
  cfg.replay_publish_nt = true;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = tmp_root / "cfg.json";
  cfg.record_dir = tmp_root / "out_rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = mock_robot.port();
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.nt4_enabled_override = true;
  cfg.nt4_host_override = true;
  cfg.nt4_port_override = true;

  server::VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());

  MockRobotNt4Server::Snapshot snap;
  bool observed = false;
  for (int i = 0; i < 160; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.has_value() && snap.layout_error.has_value() &&
        snap.cam_healthy.count("front-left") == 1 &&
        snap.cam_has_target.count("front-left") == 1 &&
        snap.cam_pose_trust.count("front-left") == 1 &&
        snap.cam_observation.count("front-left") == 1) {
      observed = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  ASSERT_TRUE(observed);
  ASSERT_TRUE(snap.healthy.has_value());
  EXPECT_FALSE(*snap.healthy);
  ASSERT_TRUE(snap.layout_error.has_value());
  EXPECT_NE(snap.layout_error->find("extrinsics"), std::string::npos);
  EXPECT_FALSE(snap.cam_healthy["front-left"]);
  EXPECT_FALSE(snap.cam_has_target["front-left"]);
  EXPECT_EQ(snap.cam_pose_trust["front-left"], "invalid_extrinsics");
  EXPECT_FALSE(snap.cam_observation["front-left"].valid);
  EXPECT_FALSE(snap.fused_has_target);
  if (snap.fused_observation.has_value()) {
    EXPECT_FALSE(snap.fused_observation->valid);
  }
  EXPECT_TRUE(snap.cam_pose3d.count("front-left") == 0);

  srv.Stop();
  mock_robot.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(Nt4E2eTest,
     OfflineConfiguredCameraDoesNotKeepNt4HealthyWhenConnectedCameraUnmounted) {
  MockRobotNt4Server mock_robot(0LL, 0.0);
  ASSERT_TRUE(mock_robot.Start());

  const auto tmp_root =
      UniqueTestTempDir("vision_nt4_offline_cam_health_test");
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  // Persisted config has one offline camera with a valid mount, while the only
  // physically connected camera is unconfigured (absent mount).
  const auto cfg_path = tmp_root / "vision_config.json";
  {
    const nlohmann::json raw_cfg = {
        {"schema_version", 1},
        {"match_lock", false},
        {"cameras",
         {{"usb-offline-valid",
           {{"stable_key", "usb-offline-valid"},
            {"name", "offline-cam"},
            {"enabled", true},
            {"requested_mode", {{"width", 640}, {"height", 480}, {"fps", 20.0}}},
            {"extrinsics",
             {{"x_m", 0.25},
              {"y_m", 0.0},
              {"z_m", 0.48},
              {"roll_deg", 0.0},
              {"pitch_deg", -5.0},
              {"yaw_deg", 0.0}}}}}}},
    };
    std::ofstream out(cfg_path);
    out << raw_cfg.dump(2);
  }

  server::ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_root / "rec";
  cfg.load_persisted_config = true;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = mock_robot.port();
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.nt4_enabled_override = true;
  cfg.nt4_host_override = true;
  cfg.nt4_port_override = true;
  cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
    CaptureDevice d;
    d.id = "/dev/video98";
    d.stable_key = "usb-connected-unmounted";
    d.name = "live-unmounted";
    d.usb_port = "USB-C Port 2";
    return {d};
  };
  cfg.camera_source_factory =
      [](const CameraSourceConfig& scfg) -> std::unique_ptr<CameraSource> {
    const auto layout = MakeDefaultDemoFieldLayout(0.1651);
    auto rig = MakeDemoRigOptions(layout, 640, 480, 20.0, 1);
    rig[0].source = scfg;
    rig[0].source.width = 640;
    rig[0].source.height = 480;
    rig[0].source.fps = 20.0;
    return std::make_unique<SyntheticCameraSource>(rig[0]);
  };

  server::VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());

  MockRobotNt4Server::Snapshot snap;
  bool observed = false;
  for (int i = 0; i < 160; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.has_value() && snap.layout_error.has_value() &&
        snap.cam_healthy.count("live-unmounted") == 1 &&
        snap.cam_pose_trust.count("live-unmounted") == 1) {
      observed = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
  }
  ASSERT_TRUE(observed);
  ASSERT_TRUE(snap.healthy.has_value());
  EXPECT_FALSE(*snap.healthy)
      << "Offline configured camera must not keep /vision/healthy true when "
         "no connected camera is healthy";
  ASSERT_TRUE(snap.layout_error.has_value());
  EXPECT_NE(snap.layout_error->find("live-unmounted"), std::string::npos);
  EXPECT_FALSE(snap.cam_healthy["live-unmounted"]);
  EXPECT_EQ(snap.cam_pose_trust["live-unmounted"], "invalid_extrinsics");
  EXPECT_FALSE(snap.fused_has_target);

  srv.Stop();
  mock_robot.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(Nt4E2eTest,
     AllCamerasOfflineOrDisabledPublishesUnhealthyAndRecoversOnAttach) {
  MockRobotNt4Server mock_robot(0LL, 0.0);
  ASSERT_TRUE(mock_robot.Start());

  const auto tmp_root =
      UniqueTestTempDir("vision_nt4_all_offline_attach_test");
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  // Silent connected source that emits zero frames: proves recovery of
  // /vision/healthy on re-attach comes directly from SyncNt4HealthLocked()
  // in RescanLiveCameras, not from PublishFrame().
  class SilentCameraSource final : public CameraSource {
   public:
    explicit SilentCameraSource(CameraSourceConfig cfg)
        : cfg_(std::move(cfg)),
          mode_{cfg_.width > 0 ? cfg_.width : 640u,
                cfg_.height > 0 ? cfg_.height : 480u,
                cfg_.fps > 0.0 ? cfg_.fps : 20.0, PixelFormat::kGray8} {}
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
    CameraMode mode_;
    std::atomic<bool> running_{false};
  };

  const auto cfg_path = tmp_root / "vision_config.json";
  {
    const nlohmann::json raw_cfg = {
        {"schema_version", 1},
        {"match_lock", false},
        {"cameras",
         {{"usb-offline-only",
           {{"stable_key", "usb-offline-only"},
            {"name", "front-left"},
            {"enabled", true},
            {"requested_mode", {{"width", 640}, {"height", 480}, {"fps", 20.0}}},
            {"extrinsics",
             {{"x_m", 0.25},
              {"y_m", 0.0},
              {"z_m", 0.48},
              {"roll_deg", 0.0},
              {"pitch_deg", -5.0},
              {"yaw_deg", 0.0}}}}}}},
    };
    std::ofstream out(cfg_path);
    out << raw_cfg.dump(2);
  }

  auto attached = std::make_shared<std::atomic<bool>>(false);
  server::ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_root / "rec";
  cfg.load_persisted_config = true;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = mock_robot.port();
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.nt4_enabled_override = true;
  cfg.nt4_host_override = true;
  cfg.nt4_port_override = true;
  cfg.enumerate_devices_fn = [attached]() -> std::vector<CaptureDevice> {
    if (!attached->load(std::memory_order_acquire)) return {};
    CaptureDevice d;
    d.id = "/dev/video99";
    d.stable_key = "usb-offline-only";
    d.name = "front-left";
    d.usb_port = "USB-C Port 1";
    return {d};
  };
  cfg.camera_source_factory =
      [](const CameraSourceConfig& scfg) -> std::unique_ptr<CameraSource> {
    return std::make_unique<SilentCameraSource>(scfg);
  };

  auto post_http = [&](uint16_t port, const std::string& path,
                       const std::string& body) {
    const int hfd = ::socket(AF_INET, SOCK_STREAM, 0);
    EXPECT_GE(hfd, 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(port);
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    EXPECT_EQ(::connect(hfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)),
              0);
    const std::string req =
        "POST " + path +
        " HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\n"
        "Content-Length: " +
        std::to_string(body.size()) + "\r\nConnection: close\r\n\r\n" + body;
    SendAllFd(hfd, reinterpret_cast<const uint8_t*>(req.data()), req.size());
    std::string resp;
    char rbuf[4096];
    for (;;) {
      const ssize_t n = ::recv(hfd, rbuf, sizeof(rbuf), 0);
      if (n <= 0) break;
      resp.append(rbuf, static_cast<size_t>(n));
    }
    ::close(hfd);
    return resp;
  };

  server::VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());

  // 1. Only configured camera is offline at boot -> /vision/healthy MUST be false.
  MockRobotNt4Server::Snapshot snap;
  bool observed_unhealthy = false;
  for (int i = 0; i < 150; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.has_value() && snap.layout_error.has_value()) {
      observed_unhealthy = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(observed_unhealthy);
  EXPECT_FALSE(*snap.healthy);
  EXPECT_NE(snap.layout_error->find("No enabled connected cameras"),
            std::string::npos)
      << *snap.layout_error;

  // 2. Camera attaches via rescan (with zero frames emitted) -> SyncNt4HealthLocked
  //    immediately transitions /vision/healthy to true and clears layout_error.
  attached->store(true, std::memory_order_release);
  const std::string rescan_resp =
      post_http(srv.bound_port(), "/api/cameras/rescan", "{}");
  ASSERT_NE(rescan_resp.find("200 OK"), std::string::npos) << rescan_resp;

  bool observed_healthy = false;
  for (int i = 0; i < 150; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.has_value() && *snap.healthy &&
        snap.layout_error.has_value() && snap.layout_error->empty()) {
      observed_healthy = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(observed_healthy)
      << "healthy=" << (snap.healthy ? (*snap.healthy ? "true" : "false") : "unset")
      << " err=" << snap.layout_error.value_or("<unset>");

  // 3. Disabling the sole connected camera transitions /vision/healthy back to false.
  const std::string disable_resp = post_http(
      srv.bound_port(), "/api/cameras/usb-offline-only/config",
      R"({"enabled":false})");
  ASSERT_NE(disable_resp.find("200 OK"), std::string::npos) << disable_resp;

  bool observed_disabled_unhealthy = false;
  for (int i = 0; i < 150; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.has_value() && !*snap.healthy &&
        snap.layout_error.has_value() &&
        snap.layout_error->find("No enabled connected cameras") !=
            std::string::npos) {
      observed_disabled_unhealthy = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(observed_disabled_unhealthy)
      << "healthy=" << (snap.healthy ? (*snap.healthy ? "true" : "false") : "unset")
      << " err=" << snap.layout_error.value_or("<unset>");

  srv.Stop();
  mock_robot.Stop();
  std::filesystem::remove_all(tmp_root);
}

namespace {

std::string DoSimpleHttp(uint16_t port, const std::string& method,
                         const std::string& path,
                         const std::string& body = "") {
  const int hfd = ::socket(AF_INET, SOCK_STREAM, 0);
  EXPECT_GE(hfd, 0);
  if (hfd < 0) return {};
  timeval tv{.tv_sec = 3, .tv_usec = 0};
  ::setsockopt(hfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(hfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  if (::connect(hfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
    ::close(hfd);
    return {};
  }
  std::string req = method + " " + path +
                    " HTTP/1.1\r\nHost: localhost\r\n"
                    "Content-Type: application/json\r\nContent-Length: " +
                    std::to_string(body.size()) +
                    "\r\nConnection: close\r\n\r\n" + body;
  SendAllFd(hfd, reinterpret_cast<const uint8_t*>(req.data()), req.size());
  std::string resp;
  char rbuf[4096];
  for (;;) {
    const ssize_t n = ::recv(hfd, rbuf, sizeof(rbuf), 0);
    if (n <= 0) break;
    resp.append(rbuf, static_cast<size_t>(n));
  }
  ::close(hfd);
  return resp;
}

std::string HttpBody(const std::string& raw_resp) {
  const auto sep = raw_resp.find("\r\n\r\n");
  return (sep == std::string::npos) ? std::string{} : raw_resp.substr(sep + 4);
}

class ControllableTagCameraSource final : public CameraSource {
 public:
  ControllableTagCameraSource(const CameraSourceConfig& cfg,
                              std::vector<uint8_t> gray_frame,
                              uint32_t width_px, uint32_t height_px,
                              double fps)
      : cfg_(cfg), gray_(std::move(gray_frame)) {
    mode_.width = width_px;
    mode_.height = height_px;
    mode_.fps = fps;
    mode_.format = PixelFormat::kGray8;
  }
  ~ControllableTagCameraSource() override { Stop(); }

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
    std::lock_guard lk(cb_mu_);
    frame_cb_ = std::move(cb);
  }
  void SetConnectionCallback(ConnectionCallback cb) override {
    std::lock_guard lk(cb_mu_);
    conn_cb_ = std::move(cb);
  }
  bool Start() override {
    if (running_.exchange(true, std::memory_order_acq_rel)) return true;
    connected_.store(true, std::memory_order_release);
    fault_.store(CameraFault::kNone, std::memory_order_release);
    worker_ = std::thread([this]() {
      uint64_t seq = 0;
      const auto period = std::chrono::milliseconds(
          std::max(10, static_cast<int>(1000.0 / std::max(1.0, mode_.fps))));
      while (running_.load(std::memory_order_acquire)) {
        if (!connected_.load(std::memory_order_acquire) ||
            fault_.load(std::memory_order_acquire) != CameraFault::kNone) {
          std::this_thread::sleep_for(std::chrono::milliseconds(10));
          continue;
        }
        FrameCallback cb;
        {
          std::lock_guard lk(cb_mu_);
          cb = frame_cb_;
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
          cb(Frame::Borrowed(meta, gray_.data(), gray_.size()));
        }
        std::this_thread::sleep_for(period);
      }
    });
    return true;
  }
  void Stop() override {
    if (!running_.exchange(false, std::memory_order_acq_rel)) return;
    connected_.store(false, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
  }
  bool IsRunning() const override {
    return running_.load(std::memory_order_acquire);
  }
  bool IsConnected() const override {
    return running_.load(std::memory_order_acquire) &&
           connected_.load(std::memory_order_acquire);
  }
  CameraFault fault() const override {
    return fault_.load(std::memory_order_acquire);
  }
  std::string fault_message() const override {
    std::lock_guard lk(cb_mu_);
    return fault_msg_;
  }

  void SimulateRuntimeUnplug(bool fire_callback) {
    connected_.store(false, std::memory_order_release);
    fault_.store(CameraFault::kBusDropped, std::memory_order_release);
    ConnectionCallback cb;
    {
      std::lock_guard lk(cb_mu_);
      fault_msg_ = "USB camera unplugged / dropped off the bus.";
      cb = conn_cb_;
    }
    if (fire_callback && cb) {
      cb(ConnectionState::kDisconnected,
         "USB camera unplugged / dropped off the bus.");
    }
  }

 private:
  CameraSourceConfig cfg_;
  std::vector<uint8_t> gray_;
  CameraMode mode_;
  mutable std::mutex cb_mu_;
  FrameCallback frame_cb_;
  ConnectionCallback conn_cb_;
  std::string fault_msg_;
  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  std::atomic<CameraFault> fault_{CameraFault::kNone};
  std::thread worker_;
};

}  // namespace

TEST(Nt4E2eTest,
     RuntimeUsbUnplugMarksNt4UnhealthyClearsTargetAndUnmountedSiblingDoesNotAdvanceHeartbeat) {
  MockRobotNt4Server mock_robot(0LL, 0.0);
  ASSERT_TRUE(mock_robot.Start());

  const auto tmp_root = UniqueTestTempDir("vision_nt4_runtime_unplug_test");
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  static constexpr uint32_t kTestWidthPx = 640u;
  static constexpr uint32_t kTestHeightPx = 360u;
  static constexpr double kTestFps = 25.0;
  const FieldLayout layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 180.0, kTestWidthPx, kTestHeightPx);
  const auto mount_ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -5.0, 0.0);
  std::vector<uint8_t> tag_gray;
  ASSERT_GE(RenderFieldTagsGray8(layout, cam_model, mount_ext,
                                 MakeFieldRobotPose(2.2, 4.0, 0.04, 0.0),
                                 tag_gray)
                .size(),
            2u);
  const std::vector<uint8_t> blank_gray(
      static_cast<size_t>(kTestWidthPx) * kTestHeightPx, 128u);

  const auto cfg_path = tmp_root / "vision_config.json";
  {
    const nlohmann::json raw_cfg = {
        {"schema_version", 1},
        {"match_lock", false},
        {"cameras",
         {{"usb-mounted-cam",
           {{"stable_key", "usb-mounted-cam"},
            {"name", "front-left"},
            {"enabled", true},
            {"requested_mode",
             {{"width", kTestWidthPx},
              {"height", kTestHeightPx},
              {"fps", kTestFps}}},
            {"extrinsics",
             {{"x_m", 0.25},
              {"y_m", 0.0},
              {"z_m", 0.48},
              {"roll_deg", 0.0},
              {"pitch_deg", -5.0},
              {"yaw_deg", 0.0}}},
            {"calibrations",
             {{"640x360",
               {{"width", kTestWidthPx},
                {"height", kTestHeightPx},
                {"fx", 520.0},
                {"fy", 520.0},
                {"cx", 320.0},
                {"cy", 180.0},
                {"distortion_model", "brown_conrady"},
                {"dist_coeffs", {0.0, 0.0, 0.0, 0.0, 0.0}},
                {"reproj_error_px", 0.15},
                {"quality_label", "Good"}}}}}}}}},
    };
    std::ofstream out(cfg_path);
    ASSERT_TRUE(out.good());
    out << raw_cfg.dump(2);
  }

  auto mounted_present = std::make_shared<std::atomic<bool>>(true);
  auto active_mounted_mu = std::make_shared<std::mutex>();
  auto active_mounted_ptr =
      std::make_shared<ControllableTagCameraSource*>(nullptr);

  server::ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_root / "rec";
  cfg.load_persisted_config = true;
  cfg.width = kTestWidthPx;
  cfg.height = kTestHeightPx;
  cfg.fps = kTestFps;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = mock_robot.port();
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.nt4_enabled_override = true;
  cfg.nt4_host_override = true;
  cfg.nt4_port_override = true;
  cfg.enumerate_devices_fn =
      [mounted_present]() -> std::vector<CaptureDevice> {
    std::vector<CaptureDevice> devs;
    if (mounted_present->load(std::memory_order_acquire)) {
      CaptureDevice d0;
      d0.id = "/dev/video10";
      d0.stable_key = "usb-mounted-cam";
      d0.name = "front-left";
      d0.usb_port = "USB-C Port 1";
      devs.push_back(std::move(d0));
    }
    CaptureDevice d1;
    d1.id = "/dev/video11";
    d1.stable_key = "usb-unmounted-sibling";
    d1.name = "unmounted-sibling";
    d1.usb_port = "USB-C Port 2";
    devs.push_back(std::move(d1));
    return devs;
  };
  cfg.camera_source_factory =
      [tag_gray, blank_gray, active_mounted_mu, active_mounted_ptr](
          const CameraSourceConfig& scfg) -> std::unique_ptr<CameraSource> {
    if (scfg.stable_key == "usb-mounted-cam") {
      auto src = std::make_unique<ControllableTagCameraSource>(
          scfg, tag_gray, kTestWidthPx, kTestHeightPx, kTestFps);
      std::lock_guard lk(*active_mounted_mu);
      *active_mounted_ptr = src.get();
      return src;
    }
    return std::make_unique<ControllableTagCameraSource>(
        scfg, blank_gray, kTestWidthPx, kTestHeightPx, kTestFps);
  };

  server::VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());

  // 1. Wait for initial healthy detection + valid target + advancing heartbeat.
  MockRobotNt4Server::Snapshot snap;
  bool initial_ready = false;
  for (int i = 0; i < 150; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.value_or(false) && snap.fused_has_target &&
        snap.fused_observation.has_value() && snap.fused_observation->valid &&
        snap.cam_healthy.count("front-left") == 1 &&
        snap.cam_healthy["front-left"] &&
        snap.cam_has_target.count("front-left") == 1 &&
        snap.cam_has_target["front-left"] &&
        snap.cam_observation.count("front-left") == 1 &&
        snap.cam_observation["front-left"].valid &&
        snap.latest_heartbeat >= 2) {
      initial_ready = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(initial_ready)
      << "healthy=" << snap.healthy.value_or(false)
      << " fused_has_target=" << snap.fused_has_target
      << " hb=" << snap.latest_heartbeat;

  // 2. Runtime USB unplug of the sole mounted camera (while unmounted-sibling
  //    continues streaming at 25 FPS). Do NOT invoke /api/cameras/rescan yet.
  mounted_present->store(false, std::memory_order_release);
  {
    std::lock_guard lk(*active_mounted_mu);
    ASSERT_NE(*active_mounted_ptr, nullptr);
    (*active_mounted_ptr)->SimulateRuntimeUnplug(/*fire_callback=*/true);
  }

  // 3. Per-camera healthy/has_target/pose_trust/observation AND overall
  //    /vision/healthy + fused observation must promptly transition invalid.
  bool unplug_propagated = false;
  for (int i = 0; i < 100; ++i) {
    snap = mock_robot.GetSnapshot();
    const bool cam_bad =
        snap.cam_healthy.count("front-left") == 1 &&
        !snap.cam_healthy["front-left"] &&
        snap.cam_has_target.count("front-left") == 1 &&
        !snap.cam_has_target["front-left"] &&
        snap.cam_pose_trust.count("front-left") == 1 &&
        snap.cam_pose_trust["front-left"] == "invalid" &&
        snap.cam_observation.count("front-left") == 1 &&
        !snap.cam_observation["front-left"].valid;
    const bool global_bad =
        snap.healthy.has_value() && !*snap.healthy && !snap.fused_has_target &&
        snap.fused_observation.has_value() && !snap.fused_observation->valid;
    if (cam_bad && global_bad) {
      unplug_propagated = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(unplug_propagated)
      << "global_healthy=" << snap.healthy.value_or(true)
      << " cam_healthy=" << snap.cam_healthy["front-left"]
      << " cam_has_target=" << snap.cam_has_target["front-left"]
      << " cam_trust=" << snap.cam_pose_trust["front-left"]
      << " fused_has_target=" << snap.fused_has_target;

  // 4. Unmounted streaming sibling MUST NOT keep advancing /vision/heartbeat!
  int64_t stable_hb = mock_robot.GetSnapshot().latest_heartbeat;
  auto stable_since = std::chrono::steady_clock::now();
  const auto quiet_deadline = stable_since + std::chrono::milliseconds(1500);
  bool heartbeat_stopped = false;
  while (std::chrono::steady_clock::now() < quiet_deadline) {
    std::this_thread::sleep_for(std::chrono::milliseconds(25));
    const int64_t cur_hb = mock_robot.GetSnapshot().latest_heartbeat;
    if (cur_hb != stable_hb) {
      stable_hb = cur_hb;
      stable_since = std::chrono::steady_clock::now();
    } else if (std::chrono::steady_clock::now() - stable_since >=
               std::chrono::milliseconds(350)) {
      heartbeat_stopped = true;
      break;
    }
  }
  EXPECT_TRUE(heartbeat_stopped)
      << "unmounted sibling kept advancing /vision/heartbeat after mounted "
         "camera unplugged (latest="
      << mock_robot.GetSnapshot().latest_heartbeat << ")";

  // 5. Replug mounted camera + rescan -> full recovery!
  {
    std::lock_guard lk(*active_mounted_mu);
    *active_mounted_ptr = nullptr;
  }
  mounted_present->store(true, std::memory_order_release);
  const std::string rescan_resp =
      DoSimpleHttp(srv.bound_port(), "POST", "/api/cameras/rescan", "{}");
  ASSERT_NE(rescan_resp.find("200 OK"), std::string::npos) << rescan_resp;

  bool recovered = false;
  for (int i = 0; i < 150; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.value_or(false) &&
        snap.cam_healthy["front-left"] &&
        snap.cam_has_target["front-left"] &&
        snap.cam_observation["front-left"].valid &&
        snap.fused_has_target &&
        snap.latest_heartbeat > stable_hb) {
      recovered = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(recovered)
      << "healthy=" << snap.healthy.value_or(false)
      << " cam_healthy=" << snap.cam_healthy["front-left"]
      << " hb=" << snap.latest_heartbeat << " vs " << stable_hb;

  srv.Stop();
  mock_robot.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(Nt4E2eTest,
     VanishedUsbDeviceOnRescanMarksNt4UnhealthyEvenWithoutDisconnectCallback) {
  MockRobotNt4Server mock_robot(0LL, 0.0);
  ASSERT_TRUE(mock_robot.Start());

  const auto tmp_root = UniqueTestTempDir("vision_nt4_vanish_rescan_test");
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  static constexpr uint32_t kTestWidthPx = 640u;
  static constexpr uint32_t kTestHeightPx = 360u;
  static constexpr double kTestFps = 25.0;
  const FieldLayout layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 180.0, kTestWidthPx, kTestHeightPx);
  const auto mount_ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -5.0, 0.0);
  std::vector<uint8_t> tag_gray;
  ASSERT_GE(RenderFieldTagsGray8(layout, cam_model, mount_ext,
                                 MakeFieldRobotPose(2.2, 4.0, 0.04, 0.0),
                                 tag_gray)
                .size(),
            2u);

  const auto cfg_path = tmp_root / "vision_config.json";
  {
    const nlohmann::json raw_cfg = {
        {"schema_version", 1},
        {"match_lock", false},
        {"cameras",
         {{"usb-vanish-cam",
           {{"stable_key", "usb-vanish-cam"},
            {"name", "front-left"},
            {"enabled", true},
            {"requested_mode",
             {{"width", kTestWidthPx},
              {"height", kTestHeightPx},
              {"fps", kTestFps}}},
            {"extrinsics",
             {{"x_m", 0.25},
              {"y_m", 0.0},
              {"z_m", 0.48},
              {"roll_deg", 0.0},
              {"pitch_deg", -5.0},
              {"yaw_deg", 0.0}}},
            {"calibrations",
             {{"640x360",
               {{"width", kTestWidthPx},
                {"height", kTestHeightPx},
                {"fx", 520.0},
                {"fy", 520.0},
                {"cx", 320.0},
                {"cy", 180.0},
                {"distortion_model", "brown_conrady"},
                {"dist_coeffs", {0.0, 0.0, 0.0, 0.0, 0.0}},
                {"reproj_error_px", 0.15},
                {"quality_label", "Good"}}}}}}}}},
    };
    std::ofstream out(cfg_path);
    ASSERT_TRUE(out.good());
    out << raw_cfg.dump(2);
  }

  auto present = std::make_shared<std::atomic<bool>>(true);
  server::ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = false;
  cfg.field_layout_path = "demo-arena";
  cfg.config_path = cfg_path;
  cfg.record_dir = tmp_root / "rec";
  cfg.load_persisted_config = true;
  cfg.width = kTestWidthPx;
  cfg.height = kTestHeightPx;
  cfg.fps = kTestFps;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = mock_robot.port();
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.nt4_enabled_override = true;
  cfg.nt4_host_override = true;
  cfg.nt4_port_override = true;
  cfg.enumerate_devices_fn = [present]() -> std::vector<CaptureDevice> {
    if (!present->load(std::memory_order_acquire)) return {};
    CaptureDevice d;
    d.id = "/dev/video20";
    d.stable_key = "usb-vanish-cam";
    d.name = "front-left";
    d.usb_port = "USB-C Port 1";
    return {d};
  };
  cfg.camera_source_factory =
      [tag_gray](
          const CameraSourceConfig& scfg) -> std::unique_ptr<CameraSource> {
    return std::make_unique<ControllableTagCameraSource>(
        scfg, tag_gray, kTestWidthPx, kTestHeightPx, kTestFps);
  };

  server::VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());

  MockRobotNt4Server::Snapshot snap;
  bool healthy_first = false;
  for (int i = 0; i < 150; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.value_or(false) && snap.cam_healthy["front-left"] &&
        snap.cam_has_target["front-left"]) {
      healthy_first = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(healthy_first);

  // Device disappears from bus enumeration WITHOUT firing ConnectionCallback.
  present->store(false, std::memory_order_release);
  const std::string rescan_resp =
      DoSimpleHttp(srv.bound_port(), "POST", "/api/cameras/rescan", "{}");
  ASSERT_NE(rescan_resp.find("200 OK"), std::string::npos) << rescan_resp;

  bool vanished_unhealthy = false;
  for (int i = 0; i < 100; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.healthy.has_value() && !*snap.healthy &&
        snap.cam_healthy.count("front-left") == 1 &&
        !snap.cam_healthy["front-left"] &&
        !snap.cam_has_target["front-left"]) {
      vanished_unhealthy = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(vanished_unhealthy)
      << "global_healthy=" << snap.healthy.value_or(true)
      << " cam_healthy=" << snap.cam_healthy["front-left"]
      << " cam_has_target=" << snap.cam_has_target["front-left"];

  srv.Stop();
  mock_robot.Stop();
  std::filesystem::remove_all(tmp_root);
}

TEST(Nt4E2eTest, Nt4StartupOrderAndHealthSetsStickinessAcrossReconfigure) {
  // Part A: VisionServer::Start() must sync NT4 health sets BEFORE calling
  // nt4_adapter_->Start(), so booting with 0 connected cameras NEVER emits a
  // transient /vision/healthy = true pulse.
  {
    MockRobotNt4Server mock_robot(0LL, 0.0);
    ASSERT_TRUE(mock_robot.Start());
    const auto tmp_root = UniqueTestTempDir("vision_nt4_start_order_test");
    std::filesystem::remove_all(tmp_root);
    std::filesystem::create_directories(tmp_root);

    const auto cfg_path = tmp_root / "vision_config.json";
    {
      const nlohmann::json raw_cfg = {
          {"schema_version", 1},
          {"match_lock", false},
          {"cameras",
           {{"usb-boot-offline",
             {{"stable_key", "usb-boot-offline"},
              {"name", "front-left"},
              {"enabled", true},
              {"extrinsics",
               {{"x_m", 0.25},
                {"y_m", 0.0},
                {"z_m", 0.48},
                {"roll_deg", 0.0},
                {"pitch_deg", -5.0},
                {"yaw_deg", 0.0}}}}}}},
      };
      std::ofstream out(cfg_path);
      ASSERT_TRUE(out.good());
      out << raw_cfg.dump(2);
    }

    server::ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = false;
    cfg.field_layout_path = "demo-arena";
    cfg.config_path = cfg_path;
    cfg.record_dir = tmp_root / "rec";
    cfg.load_persisted_config = true;
    cfg.nt4_config.enabled = true;
    cfg.nt4_config.server_host = "127.0.0.1";
    cfg.nt4_config.server_port = mock_robot.port();
    cfg.nt4_config.reconnect_interval_ms = 50;
    cfg.nt4_enabled_override = true;
    cfg.nt4_host_override = true;
    cfg.nt4_port_override = true;
    cfg.enumerate_devices_fn = []() -> std::vector<CaptureDevice> {
      return {};
    };

    server::VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());

    MockRobotNt4Server::Snapshot snap;
    for (int i = 0; i < 150; ++i) {
      snap = mock_robot.GetSnapshot();
      if (!snap.healthy_history.empty() && snap.rtt_pings_answered >= 1) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ASSERT_FALSE(snap.healthy_history.empty());
    for (size_t idx = 0; idx < snap.healthy_history.size(); ++idx) {
      EXPECT_FALSE(snap.healthy_history[idx])
          << "Saw spurious /vision/healthy=true pulse at startup update #"
          << idx;
    }

    srv.Stop();
    mock_robot.Stop();
    std::filesystem::remove_all(tmp_root);
  }

  // Part B: NetworkTablesAdapter::Reconfigure() must keep
  // camera_health_sets_known_ sticky (true) across reconnects so an empty
  // camera set after Reconfigure() fails closed (/vision/healthy = false)
  // until SetCameraHealthSets repopulates healthy cameras.
  {
    MockRobotNt4Server mock_robot(0LL, 0.0);
    ASSERT_TRUE(mock_robot.Start());

    NetworkTablesConfig ncfg;
    ncfg.enabled = true;
    ncfg.server_host = "127.0.0.1";
    ncfg.server_port = mock_robot.port();
    ncfg.reconnect_interval_ms = 50;
    ncfg.layout_valid = true;
    ncfg.layout_name = "demo-arena";

    NetworkTablesAdapter adapter(ncfg);
    adapter.SetCameraHealthSets({}, {}, {"front-left"});
    adapter.Start();

    MockRobotNt4Server::Snapshot snap;
    for (int i = 0; i < 150; ++i) {
      snap = mock_robot.GetSnapshot();
      if (snap.healthy.value_or(false)) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ASSERT_TRUE(snap.healthy.value_or(false));
    const int connects_before = snap.client_connect_count;

    // Reconfigure clears healthy_cameras_ while keeping
    // camera_health_sets_known_ = true -> reconnect MUST publish false!
    adapter.Reconfigure(ncfg);
    adapter.Start();

    bool failed_closed_after_reconf = false;
    for (int i = 0; i < 150; ++i) {
      snap = mock_robot.GetSnapshot();
      if (snap.client_connect_count > connects_before &&
          snap.healthy.has_value() && !*snap.healthy) {
        failed_closed_after_reconf = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_TRUE(failed_closed_after_reconf)
        << "connects=" << snap.client_connect_count
        << " healthy=" << snap.healthy.value_or(true);

    adapter.SetCameraHealthSets({}, {}, {"front-left"});
    bool recovered_after_sync = false;
    for (int i = 0; i < 150; ++i) {
      snap = mock_robot.GetSnapshot();
      if (snap.healthy.value_or(false)) {
        recovered_after_sync = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    EXPECT_TRUE(recovered_after_sync);

    adapter.Stop();
    mock_robot.Stop();
  }

  // Part C: POST /api/config/import reconfiguring NT4 on a live VisionServer
  // must call SyncNt4Health() after Reconfigure() and before Start(), keeping
  // /vision/healthy = true cleanly with zero false-negative stall.
  {
    MockRobotNt4Server mock_robot(0LL, 0.0);
    ASSERT_TRUE(mock_robot.Start());
    const auto tmp_root = UniqueTestTempDir("vision_nt4_import_reconf_test");
    std::filesystem::remove_all(tmp_root);
    std::filesystem::create_directories(tmp_root);

    server::ServerConfig cfg;
    cfg.bind_address = "127.0.0.1";
    cfg.port = 0;
    cfg.demo_mode = true;
    cfg.demo_camera_count = 1;
    cfg.width = 640;
    cfg.height = 360;
    cfg.fps = 20.0;
    cfg.config_path = tmp_root / "vision_config.json";
    cfg.record_dir = tmp_root / "rec";
    cfg.load_persisted_config = false;
    cfg.nt4_config.enabled = true;
    cfg.nt4_config.server_host = "127.0.0.1";
    cfg.nt4_config.server_port = mock_robot.port();
    cfg.nt4_config.reconnect_interval_ms = 50;
    cfg.nt4_enabled_override = true;
    cfg.nt4_host_override = true;
    cfg.nt4_port_override = true;

    server::VisionServer srv(cfg);
    ASSERT_TRUE(srv.Start());

    MockRobotNt4Server::Snapshot snap;
    for (int i = 0; i < 150; ++i) {
      snap = mock_robot.GetSnapshot();
      if (snap.healthy.value_or(false) && snap.latest_heartbeat >= 1) break;
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ASSERT_TRUE(snap.healthy.value_or(false));
    const int connects_before = snap.client_connect_count;
    const size_t hist_before = snap.healthy_history.size();

    const std::string exp_raw =
        DoSimpleHttp(srv.bound_port(), "GET", "/api/config/export");
    ASSERT_NE(exp_raw.find("200 OK"), std::string::npos);
    auto imported = nlohmann::json::parse(HttpBody(exp_raw));
    imported["nt4"]["enabled"] = true;
    imported["nt4"]["server_host"] = "127.0.0.1";
    imported["nt4"]["server_port"] = mock_robot.port();

    const std::string imp_raw = DoSimpleHttp(
        srv.bound_port(), "POST", "/api/config/import", imported.dump());
    ASSERT_NE(imp_raw.find("200 OK"), std::string::npos) << imp_raw;

    bool reconnected_healthy = false;
    for (int i = 0; i < 150; ++i) {
      snap = mock_robot.GetSnapshot();
      if (snap.client_connect_count > connects_before &&
          snap.healthy_history.size() > hist_before &&
          snap.healthy.value_or(false)) {
        reconnected_healthy = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
    }
    ASSERT_TRUE(reconnected_healthy);
    for (size_t idx = hist_before; idx < snap.healthy_history.size(); ++idx) {
      EXPECT_TRUE(snap.healthy_history[idx])
          << "POST /api/config/import emitted transient /vision/healthy=false "
             "pulse after Reconfigure() at index "
          << idx;
    }

    srv.Stop();
    mock_robot.Stop();
    std::filesystem::remove_all(tmp_root);
  }
}

TEST(Nt4E2eTest, ClosedLoopSimRobotPoseDrivesSyntheticCamerasAndFusedOutput) {
  // WPILib 2027 field-center origin poses in the Red alliance zone
  // (facing Red Hub tags 9/10 and backed by Red Wall tags 15/16).
  const Pose3d pose_a =
      Pose3d::FromSE3(MakeFieldRobotPose(-6.12, -0.02, 0.08, 0.0));
  const Pose3d pose_b =
      Pose3d::FromSE3(MakeFieldRobotPose(-5.62, 0.23, -0.10, 0.0));

  MockRobotNt4Server mock_robot(0LL, 0.08);
  mock_robot.SetSimRobotPose(pose_a);
  ASSERT_TRUE(mock_robot.Start());

  const auto tmp_root = UniqueTestTempDir("vision_nt4_closed_loop_sim_test");
  std::filesystem::remove_all(tmp_root);
  std::filesystem::create_directories(tmp_root);

  server::ServerConfig cfg;
  cfg.bind_address = "127.0.0.1";
  cfg.port = 0;
  cfg.demo_mode = true;
  cfg.demo_camera_count = 2;
  cfg.width = 640;
  cfg.height = 360;
  cfg.fps = 25.0;
  cfg.field_layout_path = "core/data/2026-rebuilt-welded.json";
  cfg.config_path = tmp_root / "vision_config.json";
  cfg.record_dir = tmp_root / "rec";
  cfg.load_persisted_config = false;
  cfg.nt4_config.enabled = true;
  cfg.nt4_config.server_host = "127.0.0.1";
  cfg.nt4_config.server_port = mock_robot.port();
  cfg.nt4_config.reconnect_interval_ms = 50;
  cfg.nt4_enabled_override = true;
  cfg.nt4_host_override = true;
  cfg.nt4_port_override = true;

  server::VisionServer srv(cfg);
  ASSERT_TRUE(srv.Start());

  // 1. Wait for fused VisionObservation to converge on Pose A.
  MockRobotNt4Server::Snapshot snap;
  bool converged_a = false;
  for (int i = 0; i < 200; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.fused_observation.has_value() && snap.fused_observation->valid &&
        snap.fused_observation->tag_count >= 1) {
      const double err = std::hypot(snap.fused_observation->pose_x_m - pose_a.x_m,
                                    snap.fused_observation->pose_y_m - pose_a.y_m);
      if (err < 0.12) {
        converged_a = true;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  EXPECT_TRUE(snap.subscribed_topics.count("/vision/sim/robot_pose") > 0);
  ASSERT_TRUE(converged_a)
      << "Fused vision pose did not converge to NT4 sim Pose A";
  EXPECT_EQ(snap.fused_observation->source, ObservationSource::kDemo);

  const std::string status_raw =
      DoSimpleHttp(srv.bound_port(), "GET", "/api/state");
  ASSERT_NE(status_raw.find("200 OK"), std::string::npos);
  const auto status_json = nlohmann::json::parse(HttpBody(status_raw));
  EXPECT_TRUE(status_json["nt4"]["sim_pose_active"].get<bool>());

  // 2. Move simulated robot to Pose B + update gyro heading -> verify fused
  //    vision output follows the new simulated ground-truth pose!
  mock_robot.SetGyroYaw(-0.10);
  mock_robot.SetSimRobotPose(pose_b);
  bool converged_b = false;
  for (int i = 0; i < 200; ++i) {
    snap = mock_robot.GetSnapshot();
    if (snap.fused_observation.has_value() && snap.fused_observation->valid &&
        snap.fused_observation->tag_count >= 1) {
      const double err = std::hypot(snap.fused_observation->pose_x_m - pose_b.x_m,
                                    snap.fused_observation->pose_y_m - pose_b.y_m);
      if (err < 0.12) {
        converged_b = true;
        break;
      }
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(20));
  }
  ASSERT_TRUE(converged_b)
      << "Fused vision pose did not track updated NT4 sim Pose B";

  srv.Stop();
  mock_robot.Stop();
  std::filesystem::remove_all(tmp_root);
}

}  // namespace
}  // namespace vision::nt4
