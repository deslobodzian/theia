#pragma once

#include <atomic>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#include "adapters/networktables/nt4_wire.hpp"
#include "adapters/transport.hpp"
#include "core/chassis_velocity_history.hpp"
#include "core/fms_state.hpp"
#include "core/gyro_history.hpp"
#include "core/pose_history.hpp"

namespace vision::nt4 {

// Default NetworkTables adapter reconnect, RTT clock-sync, and socket send timeouts.
inline constexpr int kDefaultReconnectIntervalMs = 1000;
inline constexpr int kDefaultRttSyncIntervalMs = 1500;
inline constexpr int kDefaultSocketSendTimeoutMs = 1000;
// Maximum reassembled inbound WebSocket message payload (1 MiB). Real NT4
// server announce/gyro frames are < 1 KiB; this cap bounds memory against
// runaway or malicious fragmented streams while leaving > 100x headroom.
inline constexpr size_t kMaxReassembledWsMessageBytes = 1024u * 1024u;

using ClockFn = std::function<int64_t()>;

struct NetworkTablesConfig {
  std::string server_host{"127.0.0.1"};
  uint16_t server_port{kDefaultNt4Port};
  int team_number{0};  // If > 0 and server_host is empty, resolves to 10.TE.AM.2
  std::string client_name{"vision"};
  std::string table_prefix{"/vision"};
  bool enabled{true};
  int reconnect_interval_ms{kDefaultReconnectIntervalMs};
  int rtt_sync_interval_ms{kDefaultRttSyncIntervalMs};
  // Disabled by default on competition robots to avoid flooding FMS radio;
  // when enabled, throttled to <= 1 Hz per camera.
  bool publish_detections_json{false};
  // Disabled by default: an uncalibrated or drifted robot IMU heading biases
  // AprilTag pose estimation. Opt in explicitly only when the robot gyro is
  // accurately zeroed and low-drift.
  bool use_imu_prior{false};
  // Optional explicit struct:Rotation2d gyro topic (empty -> <prefix>/gyro_rotation2d
  // when use_imu_prior is true).
  std::string gyro_rotation2d_topic;
  // Optional explicit struct:ChassisVelocities / struct:ChassisSpeeds robot
  // velocity topic for SE(2) multi-camera shutter-skew compensation
  // (empty -> <prefix>/chassis_speeds).
  std::string chassis_speeds_topic;
  // Optional explicit struct:Pose3d or struct:Pose2d ground-truth robot pose
  // topic for closed-loop desktop simulation (empty -> <prefix>/sim/robot_pose).
  // Subscribed ONLY when demo_mode is true and replay_mode is false so real
  // competition cameras can never be driven by inbound NT4 pose topics.
  std::string sim_robot_pose_topic;
  // Publishes <table_prefix>/demo, <table_prefix>/replay, and
  // <table_prefix>/source ("live" | "demo" | "replay") as non-retained NT4
  // topics (republished on fused updates and periodically so a departed
  // demo/replay server never blocks a live server), and tags every
  // VisionObservation struct with ObservationSource.
  bool demo_mode{false};
  bool replay_mode{false};
  // Field layout health & identity published as retained topics under
  // <table_prefix>/healthy, <table_prefix>/layout_error,
  // <table_prefix>/field_layout_name, <table_prefix>/field_layout_version,
  // and <table_prefix>/field_layout_hash (16-char short SHA-256 prefix).
  bool layout_valid{true};
  std::string layout_load_error;
  std::string layout_name;
  std::string layout_version;
  std::string layout_sha256;
  // Optional monotonic clock source (defaults to steady_now_ns).
  ClockFn clock_fn;
};

struct FusedPoseUpdate {
  bool valid{false};
  int64_t timestamp_ns{0};
  Pose3d pose_3d{};
  Pose2d pose_2d{};
  double x_std_m{0.0};
  double y_std_m{0.0};
  double yaw_std_rad{0.0};
  double ambiguity{0.0};
  int32_t tag_count{0};
  std::vector<int32_t> tag_ids;
  double max_disagreement_m{0.0};
  double max_disagreement_deg{0.0};
  bool disagreement_alert{false};
  std::vector<std::string> contributing_cameras;
  // Set false when no camera has produced a new frame since the previous tick
  // so <prefix>/heartbeat stops advancing if all camera capture threads wedge.
  bool advance_heartbeat{true};
};

// Pure C++20 WPILib NetworkTables 4.1 communication adapter.
// Publishes retained WPILib struct schemas, WPILib struct:Pose3d / struct:Pose2d,
// standard deviations, tag IDs, camera health, and multi-camera fused poses
// gated by 5-sample median RTT clock synchronization; subscribes to robot gyro
// yaw (double and struct:Rotation2d) into GyroHistory for timestamp-interpolated
// MegaTag2-style IMU priors.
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
  bool clock_synced() const noexcept {
    return connected_.load(std::memory_order_acquire) &&
           has_rtt_sync_.load(std::memory_order_acquire);
  }
  // Monotonic counter incremented on every completed NT4 session handshake so
  // callers can reset per-session deduplication state across reconnects.
  uint64_t connect_generation() const noexcept {
    return connect_generation_.load(std::memory_order_acquire);
  }
  std::string resolved_address() const;
  bool publishing_active() const noexcept;
  int64_t last_publish_age_ms() const noexcept;
  int64_t server_time_offset_us() const noexcept {
    return server_offset_us_.load(std::memory_order_relaxed);
  }
  uint64_t frames_published() const noexcept {
    return frames_published_.load(std::memory_order_relaxed);
  }
  // Last errno observed on a failed TCP connect() / SO_ERROR check (0 when
  // connected, idle, or cleared by Reconfigure/Stop).
  int last_connect_errno() const noexcept {
    return last_connect_errno_.load(std::memory_order_acquire);
  }

  void PublishFrame(const FrameResult& result,
                    const CameraTelemetry& status) override;
  // Returns true iff a valid fused pose observation was queued to a connected,
  // clock-synced NT4 peer (false when disconnected, invalid, layout-invalid,
  // or suppressed as a duplicate/non-advancing timestamp).
  bool PublishFusedPose(const FusedPoseUpdate& fused);
  void PublishDemoMode(bool demo_mode);
  void SetLayoutStatus(bool layout_valid, std::string layout_load_error = {},
                       std::string layout_name = {},
                       std::string layout_version = {},
                       std::string layout_sha256 = {});
  void SetInvalidExtrinsicsCameras(
      std::vector<std::string> camera_names_or_slugs,
      std::vector<std::string> valid_camera_names_or_slugs = {});
  void SetCameraHealthSets(
      std::vector<std::string> invalid_extrinsics_cameras,
      std::vector<std::string> stage_faulted_cameras,
      std::vector<std::string> healthy_cameras,
      std::vector<std::string> quarantined_cameras = {});
  // Sends NT4 unpublish for all topics belonging to a renamed/disabled camera.
  void UnpublishCamera(std::string_view camera_name_or_slug);

  bool imu_prior_enabled() const noexcept {
    return imu_prior_enabled_.load(std::memory_order_acquire);
  }
  std::optional<gpu_apriltags::ImuPrior> LatestImuPrior() const override;
  std::optional<gpu_apriltags::ImuPrior> ImuPriorAt(
      int64_t capture_time_ns,
      int64_t max_age_ns = kDefaultGyroMaxAgeNs) const;
  const GyroHistory& gyro_history() const noexcept { return gyro_history_; }
  const ChassisVelocityHistoryBuffer& chassis_velocity_history() const noexcept {
    return chassis_velocity_history_;
  }

  // Interpolates inbound closed-loop simulation ground-truth robot pose from
  // `<prefix>/sim/robot_pose` (or `config.sim_robot_pose_topic`) at explicit
  // host monotonic `capture_time_ns`. Always returns std::nullopt unless
  // `demo_mode && !replay_mode` and a fresh valid pose has been received.
  std::optional<Pose3d> SimRobotPoseAt(
      int64_t capture_time_ns,
      int64_t max_age_ns = kDefaultSimPoseMaxAgeNs) const;
  bool HasActiveSimRobotPose(
      int64_t max_age_ns = kDefaultSimPoseMaxAgeNs) const;
  const PoseHistoryBuffer& sim_pose_history() const noexcept {
    return sim_pose_history_;
  }

  // Returns the latest parsed WPILib `/FMSInfo/*` state (returns disconnected
  // default state whenever the NT4 connection is down).
  vision::FmsState LatestFmsState() const;

 private:
  struct PublishedTopic {
    int32_t pubuid{0};
    std::string name;
    std::string type;
    bool retained{false};
    bool announced{false};
  };

  void IoLoop();
  bool ConnectOnce(int& sock_out, std::vector<uint8_t>& initial_rx_out);
  bool ProcessRxFrames(int& sock, std::vector<uint8_t>& rx_buf);
  void DisconnectSocket(int& sock, bool send_graceful_unpublish = false,
                        bool clear_topics = false);
  bool SendAll(int sock, const uint8_t* data, size_t len,
               int timeout_ms = kDefaultSocketSendTimeoutMs,
               bool allow_when_stopping = false);
  bool SendText(int sock, const std::string& json_text,
                int timeout_ms = kDefaultSocketSendTimeoutMs,
                bool allow_when_stopping = false);
  bool SendBinary(int sock, const std::vector<uint8_t>& mp_bytes,
                  int timeout_ms = kDefaultSocketSendTimeoutMs,
                  bool allow_when_stopping = false);
  void HandleIncomingText(const std::string& text);
  void HandleIncomingBinary(const std::vector<uint8_t>& payload);
  int32_t EnsureTopicLocked(const std::string& name, const std::string& type,
                            bool retained = false);
  void QueueBinaryLocked(int32_t pubuid, int64_t ts_us, Nt4TypeId type_id,
                         Nt4Value value);
  void QueueBinaryBatchLocked(const std::vector<Nt4BinaryFrame>& frames);
  void AppendSourceStatusFramesLocked(std::vector<Nt4BinaryFrame>& batch,
                                      int64_t ts_us);
  void ComputeEffectiveHealthLocked(bool& healthy_out,
                                    std::string& error_out) const;
  void PublishHealthLocked(bool force_publish);
  void ResetGyroStateLocked();
  bool PublishWpilibSchemas(int sock);
  int64_t HostNsToServerUs(int64_t host_ns) const noexcept;
  int64_t ServerUsToHostNs(int64_t server_us, int64_t fallback_rx_ns) const noexcept;
  int64_t NowNs() const noexcept;

  const ClockFn clock_fn_;
  mutable std::mutex mutex_;
  NetworkTablesConfig config_;
  std::unordered_map<std::string, PublishedTopic> pub_by_name_;
  std::unordered_map<int64_t, std::string> sub_topic_id_to_name_;
  std::unordered_map<int64_t, std::string> sub_topic_id_to_type_;
  std::unordered_map<std::string, int64_t> last_json_pub_ns_;
  int32_t next_pubuid_{1};
  std::vector<std::vector<uint8_t>> pending_tx_;
  std::vector<std::string> pending_text_tx_;

  // 5-sample median RTT offset filter & dead-peer watchdog
  struct RttSample {
    int64_t offset_us{0};
    int64_t rtt_us{0};
  };
  std::deque<RttSample> rtt_offsets_;
  std::deque<int64_t> pending_rtt_pings_;
  int64_t last_rtt_rx_ns_{0};

  // Deduplication and monotonic wire-timestamp tracking for PublishFusedPose
  // and PublishFrame.
  int64_t last_fused_ts_ns_{0};
  int64_t last_fused_wire_ts_us_{0};
  int64_t last_hb_wire_ts_us_{0};
  int64_t last_source_wire_ts_us_{0};
  int64_t last_source_pub_ns_{0};
  std::unordered_map<std::string, int64_t> last_camera_wire_ts_us_;
  bool has_published_source_since_sync_{false};
  bool last_fused_valid_{false};
  bool last_disagreement_alert_{false};
  bool has_published_fused_since_connect_{false};

  // Per-camera extrinsics and pipeline-stage health tracking for
  // <prefix>/healthy and <prefix>/layout_error, plus layout metadata &
  // monotonic heartbeats.
  std::set<std::string> invalid_extrinsics_cameras_;
  std::set<std::string> stage_faulted_cameras_;
  std::set<std::string> valid_extrinsics_cameras_;
  std::set<std::string> quarantined_cameras_;
  bool camera_health_sets_known_{false};
  bool last_overall_healthy_{true};
  std::string last_overall_error_;
  std::string last_layout_name_;
  std::string last_layout_version_;
  std::string last_layout_hash_;
  std::vector<std::string> last_quarantined_cameras_;
  int64_t fused_heartbeat_{0};
  std::unordered_map<std::string, int64_t> camera_heartbeats_;

  // Inbound robot gyro history for timestamp-interpolated IMU priors
  GyroHistory gyro_history_{kDefaultGyroHistoryCapacity};
  // Inbound robot chassis velocity history (struct:ChassisSpeeds) for SE(2)
  // multi-camera shutter-skew compensation.
  ChassisVelocityHistoryBuffer chassis_velocity_history_{
      kDefaultChassisVelCapacity};
  std::atomic<bool> imu_prior_enabled_{false};
  bool has_prev_gyro_{false};
  // Inbound WPILib /FMSInfo/* state (protected by mutex_, cleared on disconnect).
  vision::FmsState fms_state_{};
  double prev_gyro_yaw_rad_{0.0};
  int64_t prev_gyro_ts_ns_{0};
  double prev_gyro_yaw_rate_rad_s_{0.0};

  // Inbound closed-loop simulation ground-truth pose history (demo mode only)
  PoseHistoryBuffer sim_pose_history_{kDefaultSimPoseHistoryCapacity};
  std::atomic<bool> sim_pose_enabled_{false};

  void WakeIoLoop() noexcept;
  void DrainWakeupPipe() noexcept;

  // RFC 6455 fragmented inbound message reassembly state (io_thread_ only).
  struct WsFragmentState {
    bool active{false};
    WsOpcode opcode{WsOpcode::kText};
    std::vector<uint8_t> payload;

    void Reset() {
      active = false;
      payload.clear();
    }
  };
  WsFragmentState rx_frag_;

  int wakeup_fds_[2]{-1, -1};
  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  std::atomic<bool> has_rtt_sync_{false};
  std::atomic<uint64_t> connect_generation_{0};
  std::atomic<bool> reconnect_requested_{false};
  std::atomic<int64_t> server_offset_us_{0};
  std::atomic<uint64_t> frames_published_{0};
  std::atomic<int64_t> last_publish_ns_{0};
  std::atomic<int> last_connect_errno_{0};
  std::thread io_thread_;
};

}  // namespace vision::nt4
