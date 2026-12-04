#pragma once

#include <atomic>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "adapters/networktables/nt4_adapter.hpp"
#include "adapters/transport.hpp"
#include "core/capture/camera_factory.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "core/recording.hpp"

namespace vision::server {

struct ServerConfig {
  std::string bind_address{"0.0.0.0"};
  uint16_t port{5805};
  std::filesystem::path web_dir{"web/dist"};
  std::filesystem::path record_dir{"/tmp/vision_recordings"};
  bool demo_mode{true};
  bool demo_objects_enabled{true};
  std::string camera_device;  // Empty in demo mode
  std::string camera_name{"front_left"};
  uint32_t width{1280};
  uint32_t height{720};
  double fps{30.0};
  std::string field_layout_path;
  nt4::NetworkTablesConfig nt4_config{};
};

// Embedded HTTP/1.1 + RFC 6455 WebSocket server hosting the modern Web UI,
// REST control endpoints, live synchronized binary frame+detection streaming,
// FrameRecorder snapshots, and NetworkTables 4.1 transport.
class VisionServer {
 public:
  explicit VisionServer(ServerConfig config);
  ~VisionServer();

  VisionServer(const VisionServer&) = delete;
  VisionServer& operator=(const VisionServer&) = delete;

  bool Start();
  void Stop();
  bool IsRunning() const noexcept {
    return running_.load(std::memory_order_acquire);
  }
  uint16_t bound_port() const noexcept {
    return bound_port_.load(std::memory_order_acquire);
  }

 private:
  struct WsClient {
    int fd{-1};
    uint32_t camera_id{0};
    uint64_t last_seq_sent{0};
  };

  void PipelineLoop();
  void AcceptLoop();
  void BroadcastLoop();
  void HandleHttpClient(int cfd);
  std::string BuildStatusJson() const;
  std::string BuildCamerasJson() const;
  std::vector<uint8_t> BuildWsBinaryPacket(uint32_t cam_id, uint64_t& seq_out);

  ServerConfig config_;
  std::atomic<bool> running_{false};
  std::atomic<uint16_t> bound_port_{0};
  int listen_fd_{-1};
  int64_t start_time_ns_{0};

  // Camera + Pipeline + Recorder + NT4 adapter
  FieldLayout layout_;
  std::unique_ptr<CameraSource> source_;
  SyntheticCameraSource* synthetic_source_{nullptr};
  FrameMailbox mailbox_;
  std::unique_ptr<VisionPipeline> pipeline_;
  std::unique_ptr<FrameRecorder> recorder_;
  std::unique_ptr<nt4::NetworkTablesAdapter> nt4_adapter_;
  std::atomic<bool> demo_objects_enabled_{true};
  std::atomic<bool> auto_record_{false};

  mutable std::mutex state_mu_;
  FrameResult latest_result_;
  CameraTelemetry latest_telemetry_;
  std::vector<uint8_t> latest_gray_;
  uint32_t latest_w_{0};
  uint32_t latest_h_{0};
  std::optional<Pose2d> latest_truth_;
  uint64_t frames_captured_{0};
  uint64_t frames_processed_{0};
  int64_t last_fps_ns_{0};
  uint64_t last_fps_frames_{0};

  std::mutex ws_mu_;
  std::vector<WsClient> ws_clients_;

  std::thread pipeline_thread_;
  std::thread accept_thread_;
  std::thread broadcast_thread_;
};

}  // namespace vision::server
