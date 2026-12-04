#pragma once

#include <atomic>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>

#include "adapters/networktables/nt4_wire.hpp"
#include "adapters/transport.hpp"

namespace vision::nt4 {

struct NetworkTablesConfig {
  std::string server_host{"127.0.0.1"};
  uint16_t server_port{5810};
  int team_number{0};  // If > 0 and server_host is empty, resolves to 10.TE.AM.2
  std::string client_name{"vision"};
  std::string table_prefix{"/vision"};
  bool enabled{true};
  int reconnect_interval_ms{1000};
  int rtt_sync_interval_ms{2000};
};

// Pure C++20 WPILib NetworkTables 4.1 communication adapter.
// Publishes WPILib struct:Pose3d / struct:Pose2d, standard deviations, tag IDs,
// full detections JSON, and camera health; subscribes to robot gyro yaw for
// MegaTag2-style IMU-constrained pose solving with automatic RTT clock sync.
class NetworkTablesAdapter final : public VisionTransportAdapter {
 public:
  explicit NetworkTablesAdapter(NetworkTablesConfig config);
  ~NetworkTablesAdapter() override;

  NetworkTablesAdapter(const NetworkTablesAdapter&) = delete;
  NetworkTablesAdapter& operator=(const NetworkTablesAdapter&) = delete;

  void Start();
  void Stop();

  // Reconfigure target server/team at runtime (e.g. from the Web UI).
  void Reconfigure(NetworkTablesConfig config);
  NetworkTablesConfig GetConfig() const;

  std::string name() const override { return "networktables-v4"; }
  bool is_connected() const override {
    return connected_.load(std::memory_order_acquire);
  }
  int64_t server_time_offset_us() const noexcept {
    return server_offset_us_.load(std::memory_order_relaxed);
  }
  uint64_t frames_published() const noexcept {
    return frames_published_.load(std::memory_order_relaxed);
  }

  void PublishFrame(const FrameResult& result,
                    const CameraTelemetry& status) override;
  std::optional<gpu_apriltags::ImuPrior> LatestImuPrior() const override;

 private:
  struct PublishedTopic {
    int32_t pubuid{0};
    std::string name;
    std::string type;
    bool announced{false};
  };

  void IoLoop();
  bool ConnectOnce(int& sock_out);
  void DisconnectSocket(int& sock);
  bool SendAll(int sock, const uint8_t* data, size_t len);
  void SendText(int sock, const std::string& json_text);
  void SendBinary(int sock, const std::vector<uint8_t>& mp_bytes);
  void HandleIncomingText(const std::string& text);
  void HandleIncomingBinary(const std::vector<uint8_t>& payload);
  int32_t EnsureTopicLocked(const std::string& name, const std::string& type);
  void QueueBinaryLocked(int32_t pubuid, int64_t ts_us, Nt4TypeId type_id,
                         Nt4Value value);
  int64_t HostNsToServerUs(int64_t host_ns) const noexcept;

  mutable std::mutex mutex_;
  NetworkTablesConfig config_;
  std::unordered_map<std::string, PublishedTopic> pub_by_name_;
  std::unordered_map<int64_t, std::string> sub_topic_id_to_name_;
  int32_t next_pubuid_{1};
  std::vector<std::vector<uint8_t>> pending_tx_;
  std::vector<std::string> pending_text_tx_;

  // Latest inbound robot gyro yaw for MegaTag2-style IMU prior
  bool has_gyro_yaw_{false};
  double latest_gyro_yaw_rad_{0.0};
  int64_t latest_gyro_rx_ns_{0};

  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  std::atomic<bool> reconnect_requested_{false};
  std::atomic<int64_t> server_offset_us_{0};
  std::atomic<uint64_t> frames_published_{0};
  std::thread io_thread_;
};

}  // namespace vision::nt4
