#include "adapters/networktables/nt4_adapter.hpp"

#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <chrono>
#include <cstring>
#include <nlohmann/json.hpp>

#include "core/time.hpp"

namespace vision::nt4 {
namespace {

constexpr int kMaxPendingFrames = 256;

std::string ResolveHost(const NetworkTablesConfig& cfg) {
  if (!cfg.server_host.empty()) return cfg.server_host;
  if (cfg.team_number > 0) return TeamNumberToRoboRioIp(cfg.team_number);
  return "127.0.0.1";
}

}  // namespace

NetworkTablesAdapter::NetworkTablesAdapter(NetworkTablesConfig config)
    : config_(std::move(config)) {}

NetworkTablesAdapter::~NetworkTablesAdapter() { Stop(); }

void NetworkTablesAdapter::Start() {
  if (running_.exchange(true)) return;
  io_thread_ = std::thread([this]() { IoLoop(); });
}

void NetworkTablesAdapter::Stop() {
  if (!running_.exchange(false)) return;
  if (io_thread_.joinable()) io_thread_.join();
  connected_.store(false, std::memory_order_release);
}

void NetworkTablesAdapter::Reconfigure(NetworkTablesConfig config) {
  {
    std::lock_guard lock(mutex_);
    config_ = std::move(config);
    pub_by_name_.clear();
    sub_topic_id_to_name_.clear();
    pending_tx_.clear();
    pending_text_tx_.clear();
  }
  reconnect_requested_.store(true, std::memory_order_release);
}

NetworkTablesConfig NetworkTablesAdapter::GetConfig() const {
  std::lock_guard lock(mutex_);
  return config_;
}

int64_t NetworkTablesAdapter::HostNsToServerUs(int64_t host_ns) const noexcept {
  return (host_ns / 1000LL) + server_offset_us_.load(std::memory_order_relaxed);
}

int32_t NetworkTablesAdapter::EnsureTopicLocked(const std::string& name,
                                                const std::string& type) {
  auto it = pub_by_name_.find(name);
  if (it != pub_by_name_.end()) {
    return it->second.pubuid;
  }
  const int32_t uid = next_pubuid_++;
  pub_by_name_[name] = PublishedTopic{uid, name, type, false};
  if (connected_.load(std::memory_order_acquire)) {
    nlohmann::json msg = nlohmann::json::array({{
        {"method", "publish"},
        {"params",
         {{"name", name}, {"pubuid", uid}, {"type", type}, {"properties", nlohmann::json::object()}}},
    }});
    pending_text_tx_.push_back(msg.dump());
    pub_by_name_[name].announced = true;
  }
  return uid;
}

void NetworkTablesAdapter::QueueBinaryLocked(int32_t pubuid, int64_t ts_us,
                                             Nt4TypeId type_id,
                                             Nt4Value value) {
  if (!connected_.load(std::memory_order_acquire)) return;
  if (pending_tx_.size() >= kMaxPendingFrames) {
    pending_tx_.erase(pending_tx_.begin());
  }
  Nt4BinaryFrame f;
  f.topic_id = pubuid;
  f.timestamp_us = ts_us;
  f.type_id = static_cast<int32_t>(type_id);
  f.value = std::move(value);
  pending_tx_.push_back(EncodeNt4DataFrame(f));
}

void NetworkTablesAdapter::PublishFrame(const FrameResult& result,
                                        const CameraTelemetry& status) {
  std::lock_guard lock(mutex_);
  if (!config_.enabled) return;

  const std::string base = config_.table_prefix + "/" + result.camera_name;
  const int64_t ts_us = HostNsToServerUs(
      result.capture_time_ns > 0 ? result.capture_time_ns : steady_now_ns());

  const int32_t uid_pose3d = EnsureTopicLocked(base + "/pose3d", "struct:Pose3d");
  const int32_t uid_pose2d = EnsureTopicLocked(base + "/pose2d", "struct:Pose2d");
  const int32_t uid_stddevs = EnsureTopicLocked(base + "/stddevs", "double[]");
  const int32_t uid_tags = EnsureTopicLocked(base + "/tag_ids", "int[]");
  const int32_t uid_has_target = EnsureTopicLocked(base + "/has_target", "boolean");
  const int32_t uid_healthy = EnsureTopicLocked(base + "/healthy", "boolean");
  const int32_t uid_fps = EnsureTopicLocked(base + "/fps", "double");
  const int32_t uid_lat = EnsureTopicLocked(base + "/latency_ms", "double");
  const int32_t uid_rms = EnsureTopicLocked(base + "/reproj_rms_px", "double");
  const int32_t uid_amb = EnsureTopicLocked(base + "/ambiguity", "double");
  const int32_t uid_ts = EnsureTopicLocked(base + "/timestamp_us", "int");
  const int32_t uid_json = EnsureTopicLocked(base + "/detections_json", "string");

  std::vector<int64_t> valid_ids;
  for (const auto& t : result.tags) {
    if (t.valid) valid_ids.push_back(t.tag_id);
  }

  QueueBinaryLocked(uid_has_target, ts_us, Nt4TypeId::kBoolean, result.pose.valid);
  QueueBinaryLocked(uid_healthy, ts_us, Nt4TypeId::kBoolean, status.healthy);
  QueueBinaryLocked(uid_fps, ts_us, Nt4TypeId::kDouble, status.fps);
  QueueBinaryLocked(uid_lat, ts_us, Nt4TypeId::kDouble, status.latency_ms);
  QueueBinaryLocked(uid_tags, ts_us, Nt4TypeId::kIntArray, std::move(valid_ids));
  QueueBinaryLocked(uid_ts, ts_us, Nt4TypeId::kInt, ts_us);

  if (result.pose.valid) {
    QueueBinaryLocked(uid_pose3d, ts_us, Nt4TypeId::kRaw,
                      EncodeWpilibPose3dStruct(result.pose.pose_3d));
    QueueBinaryLocked(uid_pose2d, ts_us, Nt4TypeId::kRaw,
                      EncodeWpilibPose2dStruct(result.pose.pose_2d));
    QueueBinaryLocked(uid_stddevs, ts_us, Nt4TypeId::kDoubleArray,
                      std::vector<double>{result.pose.x_std_m,
                                          result.pose.y_std_m,
                                          result.pose.yaw_std_rad});
    QueueBinaryLocked(uid_rms, ts_us, Nt4TypeId::kDouble,
                      result.pose.reproj_rms_px);
    QueueBinaryLocked(uid_amb, ts_us, Nt4TypeId::kDouble,
                      result.pose.ambiguity_ratio);
  }

  QueueBinaryLocked(uid_json, ts_us, Nt4TypeId::kString,
                    result.ToJson().dump());

  if (connected_.load(std::memory_order_acquire)) {
    frames_published_.fetch_add(1, std::memory_order_relaxed);
  }
}

std::optional<gpu_apriltags::ImuPrior> NetworkTablesAdapter::LatestImuPrior()
    const {
  std::lock_guard lock(mutex_);
  if (!has_gyro_yaw_) return std::nullopt;
  // Expire stale gyro headings older than 250 ms
  if (steady_now_ns() - latest_gyro_rx_ns_ > 250'000'000LL) {
    return std::nullopt;
  }
  return gpu_apriltags::ImuPrior::make_planar_floor_heading(
      latest_gyro_yaw_rad_, 0.02, 0.01, 0.0, 0.01);
}

bool NetworkTablesAdapter::SendAll(int sock, const uint8_t* data, size_t len) {
  size_t sent = 0;
  while (sent < len) {
    const ssize_t n = ::send(sock, data + sent, len - sent, 0);
    if (n <= 0) return false;
    sent += static_cast<size_t>(n);
  }
  return true;
}

void NetworkTablesAdapter::SendText(int sock, const std::string& json_text) {
  auto frame = EncodeWsFrame(
      WsOpcode::kText, reinterpret_cast<const uint8_t*>(json_text.data()),
      json_text.size(), /*masked=*/true);
  SendAll(sock, frame.data(), frame.size());
}

void NetworkTablesAdapter::SendBinary(int sock,
                                      const std::vector<uint8_t>& mp_bytes) {
  auto frame = EncodeWsFrame(WsOpcode::kBinary, mp_bytes.data(),
                             mp_bytes.size(), /*masked=*/true);
  SendAll(sock, frame.data(), frame.size());
}

bool NetworkTablesAdapter::ConnectOnce(int& sock_out) {
  NetworkTablesConfig cfg;
  {
    std::lock_guard lock(mutex_);
    cfg = config_;
  }
  if (!cfg.enabled) return false;

  const std::string host = ResolveHost(cfg);
  const std::string port_str = std::to_string(cfg.server_port);

  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  addrinfo* res = nullptr;
  if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 ||
      !res) {
    return false;
  }

  int sock = -1;
  for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
    sock = ::socket(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (sock < 0) continue;
    timeval tv{.tv_sec = 1, .tv_usec = 0};
    ::setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));
    int one = 1;
    ::setsockopt(sock, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    if (::connect(sock, p->ai_addr, p->ai_addrlen) == 0) break;
    ::close(sock);
    sock = -1;
  }
  ::freeaddrinfo(res);
  if (sock < 0) return false;

  // Send RFC 6455 HTTP Upgrade request for WPILib NT4.1
  const std::string ws_key = "dmlzaW9uLW50NC1jbGllbnQ=";
  const std::string expected_accept = ComputeWebSocketAcceptKey(ws_key);
  const std::string req =
      "GET /nt/" + cfg.client_name + " HTTP/1.1\r\n" +
      "Host: " + host + ":" + port_str + "\r\n" +
      "Upgrade: websocket\r\n" +
      "Connection: Upgrade\r\n" +
      "Sec-WebSocket-Key: " + ws_key + "\r\n" +
      "Sec-WebSocket-Version: 13\r\n" +
      "Sec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu, networktables.first.wpi.edu\r\n\r\n";

  if (!SendAll(sock, reinterpret_cast<const uint8_t*>(req.data()), req.size())) {
    ::close(sock);
    return false;
  }

  std::string resp;
  char buf[1024];
  while (resp.find("\r\n\r\n") == std::string::npos && resp.size() < 8192) {
    const ssize_t n = ::recv(sock, buf, sizeof(buf), 0);
    if (n <= 0) {
      ::close(sock);
      return false;
    }
    resp.append(buf, static_cast<size_t>(n));
  }
  if (resp.find("101") == std::string::npos ||
      resp.find(expected_accept) == std::string::npos) {
    ::close(sock);
    return false;
  }

  sock_out = sock;
  return true;
}

void NetworkTablesAdapter::DisconnectSocket(int& sock) {
  if (sock >= 0) {
    ::close(sock);
    sock = -1;
  }
  connected_.store(false, std::memory_order_release);
}

void NetworkTablesAdapter::HandleIncomingText(const std::string& text) {
  try {
    auto arr = nlohmann::json::parse(text);
    if (!arr.is_array()) return;
    std::lock_guard lock(mutex_);
    for (const auto& item : arr) {
      if (!item.is_object()) continue;
      const auto method = item.value("method", std::string());
      if (method == "announce" && item.contains("params")) {
        const auto& p = item["params"];
        const int64_t id = p.value("id", -1LL);
        const std::string name = p.value("name", std::string());
        if (id >= 0 && !name.empty()) {
          sub_topic_id_to_name_[id] = name;
        }
      } else if (method == "unannounce" && item.contains("params")) {
        const int64_t id = item["params"].value("id", -1LL);
        sub_topic_id_to_name_.erase(id);
      }
    }
  } catch (...) {
  }
}

void NetworkTablesAdapter::HandleIncomingBinary(
    const std::vector<uint8_t>& payload) {
  std::vector<Nt4BinaryFrame> frames;
  if (!DecodeNt4DataFrames(payload.data(), payload.size(), frames)) return;
  const int64_t rx_ns = steady_now_ns();
  const int64_t rx_us = rx_ns / 1000LL;

  std::lock_guard lock(mutex_);
  for (const auto& f : frames) {
    if (f.topic_id == -1) {
      // RTT sync response: timestamp_us = server_time_us, value = client_tx_us
      int64_t client_tx_us = 0;
      if (std::holds_alternative<int64_t>(f.value)) {
        client_tx_us = std::get<int64_t>(f.value);
      }
      const int64_t rtt_us = std::max<int64_t>(0, rx_us - client_tx_us);
      const int64_t offset = f.timestamp_us - (client_tx_us + rtt_us / 2);
      server_offset_us_.store(offset, std::memory_order_relaxed);
      continue;
    }

    auto it = sub_topic_id_to_name_.find(f.topic_id);
    if (it == sub_topic_id_to_name_.end()) continue;
    const std::string gyro_topic = config_.table_prefix + "/gyro_yaw_rad";
    if (it->second == gyro_topic) {
      double yaw = 0.0;
      if (std::holds_alternative<double>(f.value)) {
        yaw = std::get<double>(f.value);
      } else if (std::holds_alternative<float>(f.value)) {
        yaw = static_cast<double>(std::get<float>(f.value));
      } else {
        continue;
      }
      latest_gyro_yaw_rad_ = yaw;
      latest_gyro_rx_ns_ = rx_ns;
      has_gyro_yaw_ = true;
    }
  }
}

void NetworkTablesAdapter::IoLoop() {
  int sock = -1;
  std::vector<uint8_t> rx_buf;
  int64_t last_rtt_sync_ns = 0;

  while (running_.load(std::memory_order_acquire)) {
    if (reconnect_requested_.exchange(false, std::memory_order_acq_rel)) {
      DisconnectSocket(sock);
      rx_buf.clear();
    }

    if (sock < 0) {
      if (!ConnectOnce(sock)) {
        int sleep_ms = 500;
        {
          std::lock_guard lock(mutex_);
          sleep_ms = std::clamp(config_.reconnect_interval_ms, 50, 5000);
        }
        const int steps = std::max(1, sleep_ms / 50);
        for (int i = 0; i < steps && running_.load(std::memory_order_acquire);
             ++i) {
          std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        continue;
      }

      connected_.store(true, std::memory_order_release);
      rx_buf.clear();

      // Announce all existing topics + subscribe to robot gyro yaw
      nlohmann::json ctrl = nlohmann::json::array();
      {
        std::lock_guard lock(mutex_);
        ctrl.push_back({
            {"method", "subscribe"},
            {"params",
             {{"topics", {config_.table_prefix + "/gyro_yaw_rad"}},
              {"subuid", 1},
              {"options", {{"periodic", 0.01}}}}},
        });
        for (auto& [k, topic] : pub_by_name_) {
          ctrl.push_back({
              {"method", "publish"},
              {"params",
               {{"name", topic.name},
                {"pubuid", topic.pubuid},
                {"type", topic.type},
                {"properties", nlohmann::json::object()}}},
          });
          topic.announced = true;
        }
      }
      SendText(sock, ctrl.dump());

      // Immediate initial RTT sync ping
      const int64_t now_us = steady_now_ns() / 1000LL;
      Nt4BinaryFrame sync_ping{-1, 0, static_cast<int32_t>(Nt4TypeId::kInt),
                               now_us};
      SendBinary(sock, EncodeNt4DataFrame(sync_ping));
      last_rtt_sync_ns = steady_now_ns();
    }

    // Drain outgoing control + binary frames
    std::vector<std::string> text_batch;
    std::vector<std::vector<uint8_t>> bin_batch;
    {
      std::lock_guard lock(mutex_);
      text_batch.swap(pending_text_tx_);
      bin_batch.swap(pending_tx_);
    }
    for (const auto& t : text_batch) {
      SendText(sock, t);
    }
    if (!bin_batch.empty()) {
      // Coalesce pending MessagePack frames into one WebSocket binary message!
      std::vector<uint8_t> combined;
      for (const auto& b : bin_batch) {
        combined.insert(combined.end(), b.begin(), b.end());
      }
      SendBinary(sock, combined);
    }

    // Periodic RTT timestamp sync
    const int64_t now_ns = steady_now_ns();
    int rtt_interval_ms = 2000;
    {
      std::lock_guard lock(mutex_);
      rtt_interval_ms = std::max(200, config_.rtt_sync_interval_ms);
    }
    if (now_ns - last_rtt_sync_ns >=
        static_cast<int64_t>(rtt_interval_ms) * 1'000'000LL) {
      Nt4BinaryFrame ping{-1, 0, static_cast<int32_t>(Nt4TypeId::kInt),
                          now_ns / 1000LL};
      SendBinary(sock, EncodeNt4DataFrame(ping));
      last_rtt_sync_ns = now_ns;
    }

    // Poll for incoming WebSocket messages
    pollfd pfd{.fd = sock, .events = POLLIN, .revents = 0};
    const int pr = ::poll(&pfd, 1, 15);
    if (pr < 0) {
      DisconnectSocket(sock);
      continue;
    }
    if (pr > 0 && (pfd.revents & (POLLIN | POLLERR | POLLHUP))) {
      uint8_t tmp[4096];
      const ssize_t n = ::recv(sock, tmp, sizeof(tmp), 0);
      if (n <= 0) {
        DisconnectSocket(sock);
        continue;
      }
      rx_buf.insert(rx_buf.end(), tmp, tmp + n);
      WsFrame frame;
      while (TryDecodeWsFrame(rx_buf, frame)) {
        if (frame.opcode == WsOpcode::kText) {
          HandleIncomingText(
              std::string(frame.payload.begin(), frame.payload.end()));
        } else if (frame.opcode == WsOpcode::kBinary) {
          HandleIncomingBinary(frame.payload);
        } else if (frame.opcode == WsOpcode::kPing) {
          auto pong = EncodeWsFrame(WsOpcode::kPong, frame.payload.data(),
                                    frame.payload.size(), /*masked=*/true);
          SendAll(sock, pong.data(), pong.size());
        } else if (frame.opcode == WsOpcode::kClose) {
          DisconnectSocket(sock);
          break;
        }
      }
    }
  }
  DisconnectSocket(sock);
}

}  // namespace vision::nt4
