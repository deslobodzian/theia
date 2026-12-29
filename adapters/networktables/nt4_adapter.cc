#include "adapters/networktables/nt4_adapter.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <nlohmann/json.hpp>
#include <random>
#include <vector>

#include "core/os_compat.hpp"
#include "core/socket_compat.hpp"
#include "core/time.hpp"

namespace vision::nt4 {
namespace {

constexpr int kMaxPendingFrames = 512;
constexpr size_t kRttMedianWindow = 5;
constexpr size_t kMaxPendingRttPings = 16;
constexpr size_t kMaxTrackedSubTopics = 4096;
// Dead-peer watchdog: disconnect if no RTT reply arrives within 4 s.
constexpr int64_t kDeadPeerRttTimeoutNs = 4LL * kNsPerS;
// Raw JSON debug topic throttle (<= 1 Hz per camera).
constexpr int64_t kJsonDebugMinIntervalNs = 1LL * kNsPerS;
// Activity window for publishing_active() UI/health reporting (2 s).
constexpr int64_t kPublishingActiveTimeoutNs = 2LL * kNsPerS;
// Maximum remote-to-host clock skew before falling back to local RX time (1 s).
constexpr int64_t kMaxRemoteClockSkewNs = 1LL * kNsPerS;
// Backdate initial invalid fused frame behind wall clock (100 ms) so the first
// real capture timestamp is strictly newer on ntcore.
constexpr int64_t kInitialInvalidBackdateUs = 100'000LL;
// LatestImuPrior() staleness window (250 ms) and source-topic re-assert cadence.
constexpr int64_t kLatestImuMaxAgeNs = 250LL * kNsPerMs;
constexpr int64_t kSourceStatusReassertIntervalNs = 250LL * kNsPerMs;

// TCP connect, socket I/O, reconnect backoff, and RTT sync timing bounds.
constexpr int kConnectTimeoutMs = 400;
constexpr int kConnectPollSliceMs = 50;
constexpr int kHttpHandshakeTimeoutMs = 1000;
constexpr int kDisconnectSendTimeoutMs = 100;
constexpr int kDefaultReconnectSleepFallbackMs = 500;
constexpr int kMinReconnectIntervalMs = 50;
constexpr int kMaxReconnectIntervalMs = 5000;
constexpr int kReconnectFallbackPollStepMs = 50;
constexpr int kMinRttSyncIntervalMs = 200;
constexpr int kMaxRttSyncIntervalMs = 1500;
// Rapid initial RTT ping cadence until the 5-sample median settles (15 ms).
constexpr int kInitialRttPingIntervalMs = 15;
constexpr int kIoPollSyncedMs = 15;
constexpr int kIoPollUnsyncedMs = 5;
// RTT outlier rejection: retain samples <= max(4 ms, 3 * min_rtt).
constexpr int64_t kRttOutlierMinCutoffUs = 4000;
constexpr int64_t kRttOutlierMinMultiplier = 3;

// Socket, HTTP handshake, wakeup pipe, and batch reservation sizes.
constexpr size_t kHttpHandshakeReadChunkBytes = 1024;
constexpr size_t kMaxHttpHandshakeHeaderBytes = 8192;
constexpr size_t kHttpHeaderTerminatorBytes = 4;  // "\r\n\r\n"
constexpr size_t kSocketRxChunkBytes = 4096;
constexpr size_t kClientIdSuffixBufBytes = 32;
constexpr uint32_t kKnuthHashMultiplier = 2654435761u;
constexpr uint32_t kClientIdRandomMask = 0xFFFFu;
constexpr size_t kLayoutHashShortChars = 16;
constexpr size_t kEstimatedFrameBytes = 48;
constexpr size_t kSourceStatusFrameCount = 3;
constexpr size_t kCameraBatchReserveFrames = 16;
constexpr size_t kHeartbeatBatchReserveFrames = 4;
constexpr size_t kFusedBatchReserveFrames = 15;

// RFC 6455 WebSocket header constants for fail-closed server frame inspection.
constexpr size_t kWsMinHeaderBytes = 2u;
constexpr size_t kWsKeyRandomBytes = 16u;
constexpr uint8_t kWsFinBit = 0x80u;
constexpr uint8_t kWsMaskBit = 0x80u;
constexpr uint8_t kWsRsvBitsMask = 0x70u;
constexpr uint8_t kWsOpcodeMask = 0x0Fu;
constexpr uint8_t kWsControlOpcodeBit = 0x08u;
constexpr uint8_t kWsPayloadLenMask = 0x7Fu;
constexpr uint8_t kWsLen16Marker = 126u;
constexpr uint8_t kWsLen64Marker = 127u;
constexpr uint64_t kWsLen64MsbBit = uint64_t{1} << 63;
constexpr size_t kWsMaxControlPayloadBytes = 125u;
constexpr unsigned kBitsPerByte = 8u;
// Minimum squared quaternion norm below which published orientation is degenerate.
constexpr double kMinQuaternionNormSq = 1e-12;

enum class ServerWsHeaderStatus : uint8_t {
  kIncomplete = 0,
  kOk = 1,
  kProtocolError = 2,
};

// Fail-closed RFC 6455 header pre-check so masked server-to-client, oversized,
// fragmented control, interleaved data, or unexpected continuation frames
// disconnect immediately before buffering unbounded payloads.
ServerWsHeaderStatus InspectServerWsFrameHeader(
    const std::vector<uint8_t>& buf, bool frag_active,
    size_t frag_bytes) noexcept {
  if (buf.size() < kWsMinHeaderBytes) return ServerWsHeaderStatus::kIncomplete;
  const uint8_t b0 = buf[0];
  const uint8_t b1 = buf[1];
  // RFC 6455 §5.1: server-to-client frames MUST NOT be masked; RSV bits MUST be 0.
  if ((b0 & kWsRsvBitsMask) != 0 || (b1 & kWsMaskBit) != 0) {
    return ServerWsHeaderStatus::kProtocolError;
  }
  const uint8_t raw_op = b0 & kWsOpcodeMask;
  const WsOpcode op = static_cast<WsOpcode>(raw_op);
  const bool valid_op =
      (op == WsOpcode::kContinuation || op == WsOpcode::kText ||
       op == WsOpcode::kBinary || op == WsOpcode::kClose ||
       op == WsOpcode::kPing || op == WsOpcode::kPong);
  if (!valid_op) {
    return ServerWsHeaderStatus::kProtocolError;
  }
  const bool fin = (b0 & kWsFinBit) != 0;
  const bool is_control = (raw_op & kWsControlOpcodeBit) != 0;

  uint64_t plen = b1 & kWsPayloadLenMask;
  size_t off = kWsMinHeaderBytes;
  if (plen == kWsLen16Marker) {
    if (buf.size() - off < sizeof(uint16_t)) {
      return ServerWsHeaderStatus::kIncomplete;
    }
    plen = (static_cast<uint64_t>(buf[off]) << kBitsPerByte) | buf[off + 1];
    off += sizeof(uint16_t);
  } else if (plen == kWsLen64Marker) {
    if (buf.size() - off < sizeof(uint64_t)) {
      return ServerWsHeaderStatus::kIncomplete;
    }
    plen = 0;
    for (size_t i = 0; i < sizeof(uint64_t); ++i) {
      plen = (plen << kBitsPerByte) | buf[off + i];
    }
    off += sizeof(uint64_t);
    if ((plen & kWsLen64MsbBit) != 0) {
      return ServerWsHeaderStatus::kProtocolError;
    }
  }

  if (is_control) {
    if (!fin || plen > kWsMaxControlPayloadBytes) {
      return ServerWsHeaderStatus::kProtocolError;
    }
    return ServerWsHeaderStatus::kOk;
  }

  if (op == WsOpcode::kContinuation) {
    if (!frag_active) {
      return ServerWsHeaderStatus::kProtocolError;
    }
    if (frag_bytes > kMaxReassembledWsMessageBytes ||
        plen > kMaxReassembledWsMessageBytes - frag_bytes) {
      return ServerWsHeaderStatus::kProtocolError;
    }
    return ServerWsHeaderStatus::kOk;
  }

  // Text or Binary data frame.
  if (frag_active || plen > kMaxReassembledWsMessageBytes) {
    return ServerWsHeaderStatus::kProtocolError;
  }
  return ServerWsHeaderStatus::kOk;
}

// Inbound gyro, closed-loop sim pose, WPILib /FMSInfo/*, and ChassisSpeeds
// subscriptions.
constexpr int kGyroSubUid = 1;
constexpr int kSimPoseSubUid = 2;
constexpr int kFmsInfoSubUid = 3;
constexpr int kChassisSpeedsSubUid = 4;
constexpr double kGyroSubscribePeriodicS = 0.01;     // 100 Hz NT4 subscription
constexpr double kSimPoseSubscribePeriodicS = 0.01;  // 100 Hz NT4 subscription
constexpr double kFmsInfoSubscribePeriodicS = 0.1;   // 10 Hz NT4 FMS subscription
constexpr double kChassisSpeedsSubscribePeriodicS =
    0.01;  // 100 Hz NT4 ChassisSpeeds subscription
constexpr size_t kMaxFmsEventNameBytes = 128u;
constexpr std::string_view kFmsControlDataTopic = "/FMSInfo/FMSControlData";
constexpr std::string_view kFmsEventNameTopic = "/FMSInfo/EventName";
constexpr std::string_view kFmsMatchTypeTopic = "/FMSInfo/MatchType";
constexpr std::string_view kFmsMatchNumberTopic = "/FMSInfo/MatchNumber";
constexpr std::string_view kFmsReplayNumberTopic = "/FMSInfo/ReplayNumber";
constexpr std::string_view kFmsIsRedAllianceTopic = "/FMSInfo/IsRedAlliance";
constexpr double kMinGyroRateDtS = 1e-4;
constexpr double kMaxGyroRateDtS = 0.25;
constexpr double kMaxGyroYawRateRadS = 20.0;

bool ExtractNt4Int32(const Nt4Value& v, int32_t* out) noexcept {
  if (!out) return false;
  if (std::holds_alternative<int64_t>(v)) {
    const int64_t raw = std::get<int64_t>(v);
    if (raw < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        raw > static_cast<int64_t>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    *out = static_cast<int32_t>(raw);
    return true;
  }
  if (std::holds_alternative<double>(v)) {
    const double raw = std::get<double>(v);
    if (!std::isfinite(raw) ||
        raw < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
        raw > static_cast<double>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    *out = static_cast<int32_t>(std::llround(raw));
    return true;
  }
  if (std::holds_alternative<float>(v)) {
    const float raw = std::get<float>(v);
    if (!std::isfinite(raw)) return false;
    const double d = static_cast<double>(raw);
    if (d < static_cast<double>(std::numeric_limits<int32_t>::min()) ||
        d > static_cast<double>(std::numeric_limits<int32_t>::max())) {
      return false;
    }
    *out = static_cast<int32_t>(std::llround(d));
    return true;
  }
  return false;
}

// Planar-floor IMU prior standard deviations for NT4-sourced robot gyro.
constexpr double kNt4ImuSigmaYawRad = kDefaultGyroSigmaYawRad;  // 0.02 rad
constexpr double kNt4ImuSigmaRollPitchRad = 0.01;
constexpr double kNt4ImuFloorZM = kDefaultGyroFloorZM;  // 0.0 m
constexpr double kNt4ImuSigmaZM = 0.01;

struct SchemaSpec {
  const char* topic;
  std::string_view schema;
};

// Exact WPILib struct schema strings (edu.wpi.first.math.geometry.* +
// vision::VisionObservation).
constexpr SchemaSpec kWpilibStructSchemas[] = {
    {"/.schema/struct:Translation2d", "double x;double y"},
    {"/.schema/struct:Rotation2d", "double value"},
    {"/.schema/struct:Pose2d",
     "Translation2d translation;Rotation2d rotation"},
    {"/.schema/struct:Translation3d", "double x;double y;double z"},
    {"/.schema/struct:Quaternion", "double w;double x;double y;double z"},
    {"/.schema/struct:Rotation3d", "Quaternion q"},
    {"/.schema/struct:Pose3d",
     "Translation3d translation;Rotation3d rotation"},
    {"/.schema/struct:VisionObservation", kVisionObservationStructSchema},
};

std::string LayoutHashShort(std::string_view sha256) {
  if (sha256.size() <= kLayoutHashShortChars) return std::string(sha256);
  return std::string(sha256.substr(0, kLayoutHashShortChars));
}

ObservationSource EffectiveObservationSource(
    const NetworkTablesConfig& cfg) noexcept {
  if (cfg.replay_mode) return ObservationSource::kReplay;
  if (cfg.demo_mode) return ObservationSource::kDemo;
  return ObservationSource::kLive;
}

std::string ObservationSourceName(ObservationSource src) {
  switch (src) {
    case ObservationSource::kReplay:
      return "replay";
    case ObservationSource::kDemo:
      return "demo";
    case ObservationSource::kLive:
    default:
      return "live";
  }
}

std::string ResolveHost(const NetworkTablesConfig& cfg) {
  if (!cfg.server_host.empty()) return cfg.server_host;
  if (cfg.team_number > 0) return TeamNumberToRoboRioIp(cfg.team_number);
  return "127.0.0.1";
}

std::string ResolveGyroRot2dTopic(const NetworkTablesConfig& cfg) {
  if (!cfg.gyro_rotation2d_topic.empty()) return cfg.gyro_rotation2d_topic;
  return cfg.table_prefix + "/gyro_rotation2d";
}

std::string ResolveSimRobotPoseTopic(const NetworkTablesConfig& cfg) {
  if (!cfg.sim_robot_pose_topic.empty()) return cfg.sim_robot_pose_topic;
  return cfg.table_prefix + "/sim/robot_pose";
}

std::string ResolveChassisSpeedsTopic(const NetworkTablesConfig& cfg) {
  if (!cfg.chassis_speeds_topic.empty()) return cfg.chassis_speeds_topic;
  return cfg.table_prefix + "/chassis_speeds";
}

// Fail-closed gate: closed-loop sim ground-truth pose subscription is strictly
// limited to synthetic demo mode (never live competition cameras or replay).
bool ShouldSubscribeSimRobotPose(const NetworkTablesConfig& cfg) noexcept {
  return cfg.demo_mode && !cfg.replay_mode;
}

std::optional<Pose3d> DecodeSimRobotPosePayload(
    const std::vector<uint8_t>& raw, std::string_view topic_type) {
  auto decode_pose3d = [&]() -> std::optional<Pose3d> {
    if (raw.size() != kWpilibPose3dBytes) return std::nullopt;
    auto p = DecodeWpilibPose3dStruct(raw.data(), raw.size());
    if (!p.has_value() || !IsValidPose3d(*p)) return std::nullopt;
    return p;
  };
  auto decode_pose2d = [&]() -> std::optional<Pose3d> {
    if (raw.size() != kWpilibPose2dBytes) return std::nullopt;
    auto p2 = DecodeWpilibPose2dStruct(raw.data(), raw.size());
    if (!p2.has_value() || !std::isfinite(p2->x_m) || !std::isfinite(p2->y_m) ||
        !std::isfinite(p2->yaw_rad)) {
      return std::nullopt;
    }
    return Pose3d::FromSE3(
        MakeFieldRobotPose(p2->x_m, p2->y_m, p2->yaw_rad, 0.0));
  };

  if (topic_type == "struct:Pose3d") return decode_pose3d();
  if (topic_type == "struct:Pose2d") return decode_pose2d();
  if (topic_type.empty() || topic_type == "raw") {
    if (raw.size() == kWpilibPose3dBytes) return decode_pose3d();
    if (raw.size() == kWpilibPose2dBytes) return decode_pose2d();
  }
  return std::nullopt;
}

std::string MakeUniqueClientId(const std::string& base_name) {
  static std::atomic<uint32_t> counter{0};
  const uint32_t pid = static_cast<uint32_t>(os::CurrentProcessId());
  std::random_device rd;
  const uint32_t rnd =
      (rd() ^ (counter.fetch_add(1) * kKnuthHashMultiplier)) &
      kClientIdRandomMask;
  char suffix[kClientIdSuffixBufBytes];
  std::snprintf(suffix, sizeof(suffix), "-%u-%04x", pid, rnd);
  return SanitizeNt4TopicSegment(base_name) + suffix;
}

std::string GenerateWebSocketKey() {
  uint8_t raw[kWsKeyRandomBytes];
  std::random_device rd;
  for (size_t i = 0; i < kWsKeyRandomBytes; i += sizeof(uint32_t)) {
    const uint32_t v = rd();
    const size_t n = std::min(sizeof(uint32_t), kWsKeyRandomBytes - i);
    std::memcpy(raw + i, &v, n);
  }
  return Base64Encode(raw, kWsKeyRandomBytes);
}

bool IsAllowedPoseTrust(std::string_view trust) noexcept {
  return trust == "multi_tag" || trust == "single_tag_low_trust";
}

bool IsFinitePose2d(const Pose2d& p) noexcept {
  return std::isfinite(p.x_m) && std::isfinite(p.y_m) &&
         std::isfinite(p.yaw_rad);
}

double SanitizeFiniteDouble(double v, double fallback = 0.0) noexcept {
  return std::isfinite(v) ? v : fallback;
}

bool IsFiniteValidObservation(const Pose3d& pose, double std_x_m,
                              double std_y_m, double std_yaw_rad,
                              double ambiguity, int32_t tag_count) noexcept {
  if (tag_count <= 0) return false;
  if (!std::isfinite(pose.x_m) || !std::isfinite(pose.y_m) ||
      !std::isfinite(pose.z_m) || !std::isfinite(pose.qw) ||
      !std::isfinite(pose.qx) || !std::isfinite(pose.qy) ||
      !std::isfinite(pose.qz) || !std::isfinite(std_x_m) ||
      !std::isfinite(std_y_m) || !std::isfinite(std_yaw_rad) ||
      !std::isfinite(ambiguity)) {
    return false;
  }
  if (std_x_m <= 0.0 || std_y_m <= 0.0 || std_yaw_rad <= 0.0 ||
      ambiguity < 0.0) {
    return false;
  }
  const double qnorm_sq = pose.qw * pose.qw + pose.qx * pose.qx +
                          pose.qy * pose.qy + pose.qz * pose.qz;
  return std::isfinite(qnorm_sq) && qnorm_sq >= kMinQuaternionNormSq;
}

double WrapAngleRad(double a) noexcept {
  return std::atan2(std::sin(a), std::cos(a));
}

}  // namespace

NetworkTablesAdapter::NetworkTablesAdapter(NetworkTablesConfig config)
    : clock_fn_(config.clock_fn),
      config_(std::move(config)),
      imu_prior_enabled_(config_.use_imu_prior),
      sim_pose_enabled_(ShouldSubscribeSimRobotPose(config_)) {
  config_.table_prefix = NormalizeNt4TablePrefix(config_.table_prefix);
  (void)net::CreateWakeupPair(wakeup_fds_);
}

NetworkTablesAdapter::~NetworkTablesAdapter() {
  Stop();
  net::CloseWakeupPair(wakeup_fds_);
}

void NetworkTablesAdapter::WakeIoLoop() noexcept {
  net::SignalWakeupPair(wakeup_fds_[1]);
}

void NetworkTablesAdapter::DrainWakeupPipe() noexcept {
  net::DrainWakeupPair(wakeup_fds_[0]);
}

void NetworkTablesAdapter::Start() {
  if (running_.exchange(true)) return;
  io_thread_ = std::thread([this]() { IoLoop(); });
}

void NetworkTablesAdapter::Stop() {
  if (!running_.exchange(false)) return;
  WakeIoLoop();
  if (io_thread_.joinable()) io_thread_.join();
  connected_.store(false, std::memory_order_release);
  has_rtt_sync_.store(false, std::memory_order_release);
  last_connect_errno_.store(0, std::memory_order_release);
}

void NetworkTablesAdapter::ResetGyroStateLocked() {
  gyro_history_.Clear();
  has_prev_gyro_ = false;
  prev_gyro_yaw_rad_ = 0.0;
  prev_gyro_ts_ns_ = 0;
  prev_gyro_yaw_rate_rad_s_ = 0.0;
  sim_pose_history_.Clear();
  chassis_velocity_history_.Clear();
}

void NetworkTablesAdapter::Reconfigure(NetworkTablesConfig config) {
  {
    std::lock_guard lock(mutex_);
    config.clock_fn = clock_fn_;
    config.table_prefix = NormalizeNt4TablePrefix(config.table_prefix);
    config_ = std::move(config);
    imu_prior_enabled_.store(config_.use_imu_prior, std::memory_order_release);
    sim_pose_enabled_.store(ShouldSubscribeSimRobotPose(config_),
                            std::memory_order_release);
    // Keep pub_by_name_ intact while IoLoop is running so DisconnectSocket
    // can send graceful "unpublish" messages for previously announced
    // non-retained topics before clearing pub_by_name_ and watermarks.
    if (!running_.load(std::memory_order_acquire)) {
      pub_by_name_.clear();
      last_json_pub_ns_.clear();
    }
    sub_topic_id_to_name_.clear();
    sub_topic_id_to_type_.clear();
    last_camera_wire_ts_us_.clear();
    pending_tx_.clear();
    pending_text_tx_.clear();
    rtt_offsets_.clear();
    pending_rtt_pings_.clear();
    last_fused_ts_ns_ = 0;
    last_fused_wire_ts_us_ = 0;
    last_hb_wire_ts_us_ = 0;
    last_source_wire_ts_us_ = 0;
    last_source_pub_ns_ = 0;
    has_published_source_since_sync_ = false;
    last_fused_valid_ = false;
    last_disagreement_alert_ = false;
    has_published_fused_since_connect_ = false;
    invalid_extrinsics_cameras_.clear();
    stage_faulted_cameras_.clear();
    valid_extrinsics_cameras_.clear();
    quarantined_cameras_.clear();
    last_quarantined_cameras_.clear();
    ResetGyroStateLocked();
    // Keep camera_health_sets_known_ sticky across Reconfigure so a reconnect
    // before the caller's next SyncNt4HealthLocked fails closed (unhealthy).
    connected_.store(false, std::memory_order_release);
    has_rtt_sync_.store(false, std::memory_order_release);
    reconnect_requested_.store(true, std::memory_order_release);
    last_connect_errno_.store(0, std::memory_order_release);
  }
  WakeIoLoop();
}

NetworkTablesConfig NetworkTablesAdapter::GetConfig() const {
  std::lock_guard lock(mutex_);
  return config_;
}

std::string NetworkTablesAdapter::resolved_address() const {
  std::lock_guard lock(mutex_);
  return ResolveHost(config_) + ":" + std::to_string(config_.server_port);
}

int64_t NetworkTablesAdapter::NowNs() const noexcept {
  return clock_fn_ ? clock_fn_() : steady_now_ns();
}

bool NetworkTablesAdapter::publishing_active() const noexcept {
  if (!connected_.load(std::memory_order_acquire)) return false;
  const int64_t last_ns = last_publish_ns_.load(std::memory_order_acquire);
  if (last_ns <= 0) return false;
  return (NowNs() - last_ns) <= kPublishingActiveTimeoutNs;
}

int64_t NetworkTablesAdapter::last_publish_age_ms() const noexcept {
  if (!connected_.load(std::memory_order_acquire)) return -1;
  const int64_t last_ns = last_publish_ns_.load(std::memory_order_acquire);
  if (last_ns <= 0) return -1;
  const int64_t delta_ns = NowNs() - last_ns;
  return delta_ns > 0 ? (delta_ns / kNsPerMs) : 0;
}

int64_t NetworkTablesAdapter::HostNsToServerUs(int64_t host_ns) const noexcept {
  const int64_t host_us = host_ns / kNsPerUs;
  const int64_t offset_us = server_offset_us_.load(std::memory_order_relaxed);
  if (offset_us > 0 &&
      host_us > std::numeric_limits<int64_t>::max() - offset_us) {
    return std::numeric_limits<int64_t>::max();
  }
  if (offset_us < 0 &&
      host_us < std::numeric_limits<int64_t>::min() - offset_us) {
    return std::numeric_limits<int64_t>::min();
  }
  return host_us + offset_us;
}

int64_t NetworkTablesAdapter::ServerUsToHostNs(
    int64_t server_us, int64_t fallback_rx_ns) const noexcept {
  if (!has_rtt_sync_.load(std::memory_order_acquire) || server_us <= 0) {
    return fallback_rx_ns;
  }
  const int64_t offset_us = server_offset_us_.load(std::memory_order_relaxed);
  if ((offset_us < 0 &&
       server_us > std::numeric_limits<int64_t>::max() + offset_us) ||
      (offset_us > 0 &&
       server_us < std::numeric_limits<int64_t>::min() + offset_us)) {
    return fallback_rx_ns;
  }
  const int64_t est_us = server_us - offset_us;
  if (est_us > std::numeric_limits<int64_t>::max() / kNsPerUs ||
      est_us < std::numeric_limits<int64_t>::min() / kNsPerUs) {
    return fallback_rx_ns;
  }
  const int64_t est_ns = est_us * kNsPerUs;
  // Sanity-clamp within +/- 1 second of actual receive timestamp so a bogus
  // remote clock value can never poison GyroHistory interpolation or overflow.
  const bool within_skew =
      (est_ns >= fallback_rx_ns)
          ? (static_cast<uint64_t>(est_ns) -
                 static_cast<uint64_t>(fallback_rx_ns) <=
             static_cast<uint64_t>(kMaxRemoteClockSkewNs))
          : (static_cast<uint64_t>(fallback_rx_ns) -
                 static_cast<uint64_t>(est_ns) <=
             static_cast<uint64_t>(kMaxRemoteClockSkewNs));
  return within_skew ? est_ns : fallback_rx_ns;
}

int32_t NetworkTablesAdapter::EnsureTopicLocked(const std::string& name,
                                                const std::string& type,
                                                bool retained) {
  auto it = pub_by_name_.find(name);
  int32_t uid = 0;
  if (it == pub_by_name_.end()) {
    uid = next_pubuid_++;
    it = pub_by_name_
             .emplace(name, PublishedTopic{uid, name, type, retained, false})
             .first;
  } else {
    uid = it->second.pubuid;
  }
  if (!it->second.announced && connected_.load(std::memory_order_acquire)) {
    nlohmann::json props = nlohmann::json::object();
    if (it->second.retained) props["retained"] = true;
    nlohmann::json msg = nlohmann::json::array({{
        {"method", "publish"},
        {"params",
         {{"name", it->second.name},
          {"pubuid", uid},
          {"type", it->second.type},
          {"properties", props}}},
    }});
    pending_text_tx_.push_back(msg.dump());
    it->second.announced = true;
    WakeIoLoop();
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
  WakeIoLoop();
}

void NetworkTablesAdapter::QueueBinaryBatchLocked(
    const std::vector<Nt4BinaryFrame>& frames) {
  if (!connected_.load(std::memory_order_acquire) || frames.empty()) return;
  std::vector<uint8_t> combined;
  combined.reserve(frames.size() * kEstimatedFrameBytes);
  for (const auto& f : frames) {
    auto enc = EncodeNt4DataFrame(f);
    combined.insert(combined.end(), enc.begin(), enc.end());
  }
  if (pending_tx_.size() >= kMaxPendingFrames) {
    pending_tx_.erase(pending_tx_.begin());
  }
  pending_tx_.push_back(std::move(combined));
  WakeIoLoop();
}

void NetworkTablesAdapter::UnpublishCamera(std::string_view camera_name_or_slug) {
  std::lock_guard lock(mutex_);
  const std::string slug = SanitizeNt4TopicSegment(camera_name_or_slug);
  const std::string prefix = config_.table_prefix + "/" + slug + "/";
  nlohmann::json unpubs = nlohmann::json::array();
  for (auto it = pub_by_name_.begin(); it != pub_by_name_.end();) {
    if (it->first.rfind(prefix, 0) == 0) {
      if (it->second.announced && connected_.load(std::memory_order_acquire)) {
        unpubs.push_back({
            {"method", "unpublish"},
            {"params", {{"pubuid", it->second.pubuid}}},
        });
      }
      it = pub_by_name_.erase(it);
    } else {
      ++it;
    }
  }
  last_json_pub_ns_.erase(slug);
  last_camera_wire_ts_us_.erase(slug);
  const bool had_ext_err = invalid_extrinsics_cameras_.erase(slug) > 0;
  const bool had_stage_err = stage_faulted_cameras_.erase(slug) > 0;
  const bool had_ext_ok = valid_extrinsics_cameras_.erase(slug) > 0;
  const bool had_quarantined = quarantined_cameras_.erase(slug) > 0;
  if ((had_ext_err || had_stage_err || had_ext_ok || had_quarantined) &&
      config_.enabled) {
    PublishHealthLocked(/*force_publish=*/false);
  }
  if (!unpubs.empty()) {
    pending_text_tx_.push_back(unpubs.dump());
    WakeIoLoop();
  }
}

void NetworkTablesAdapter::ComputeEffectiveHealthLocked(
    bool& healthy_out, std::string& error_out) const {
  // Global /vision/healthy stays true while the field layout is valid and at
  // least one enabled, connected camera is healthy (valid extrinsics and
  // pipeline stages), so one bad sibling camera does not cause robot consumers
  // to discard valid fused poses from healthy cameras. Once SetCameraHealthSets
  // has been called (authoritative camera roster from VisionServer), zero
  // healthy cameras (e.g. all offline or disabled) publishes healthy = false.
  healthy_out = config_.layout_valid &&
                (camera_health_sets_known_
                     ? !valid_extrinsics_cameras_.empty()
                     : ((invalid_extrinsics_cameras_.empty() &&
                         stage_faulted_cameras_.empty()) ||
                        !valid_extrinsics_cameras_.empty()));
  error_out = config_.layout_load_error;
  auto append_msg = [&](std::string msg) {
    if (error_out.empty()) {
      error_out = std::move(msg);
    } else {
      error_out += "; " + msg;
    }
  };
  auto append_cam_list = [&](const char* prefix,
                             const std::set<std::string>& cams) {
    if (cams.empty()) return;
    std::string msg = prefix;
    bool first = true;
    for (const auto& cam_slug : cams) {
      if (!first) msg += ", ";
      msg += cam_slug;
      first = false;
    }
    append_msg(std::move(msg));
  };
  append_cam_list("Invalid camera extrinsics for ",
                  invalid_extrinsics_cameras_);
  append_cam_list("Invalid camera pipeline stages for ",
                  stage_faulted_cameras_);
  append_cam_list("Quarantined cameras: ", quarantined_cameras_);
  if (camera_health_sets_known_ && valid_extrinsics_cameras_.empty() &&
      invalid_extrinsics_cameras_.empty() && stage_faulted_cameras_.empty() &&
      quarantined_cameras_.empty()) {
    append_msg("No enabled connected cameras available");
  }
}

void NetworkTablesAdapter::PublishHealthLocked(bool force_publish) {
  if (!config_.enabled) return;
  bool healthy_val = true;
  std::string err_val;
  ComputeEffectiveHealthLocked(healthy_val, err_val);
  const std::string layout_hash = LayoutHashShort(config_.layout_sha256);
  const std::vector<std::string> quarantined_vec(quarantined_cameras_.begin(),
                                                 quarantined_cameras_.end());
  const bool changed =
      force_publish || (healthy_val != last_overall_healthy_) ||
      (err_val != last_overall_error_) ||
      (config_.layout_name != last_layout_name_) ||
      (config_.layout_version != last_layout_version_) ||
      (layout_hash != last_layout_hash_) ||
      (quarantined_vec != last_quarantined_cameras_);
  if (!changed) {
    return;
  }
  last_overall_healthy_ = healthy_val;
  last_overall_error_ = err_val;
  last_layout_name_ = config_.layout_name;
  last_layout_version_ = config_.layout_version;
  last_layout_hash_ = layout_hash;
  last_quarantined_cameras_ = quarantined_vec;
  const int32_t uid_healthy =
      EnsureTopicLocked(config_.table_prefix + "/healthy", "boolean", true);
  const int32_t uid_layout_err =
      EnsureTopicLocked(config_.table_prefix + "/layout_error", "string", true);
  const int32_t uid_layout_name = EnsureTopicLocked(
      config_.table_prefix + "/field_layout_name", "string", true);
  const int32_t uid_layout_ver = EnsureTopicLocked(
      config_.table_prefix + "/field_layout_version", "string", true);
  const int32_t uid_layout_hash = EnsureTopicLocked(
      config_.table_prefix + "/field_layout_hash", "string", true);
  const int32_t uid_quarantined = EnsureTopicLocked(
      config_.table_prefix + "/quarantined_cameras", "string[]", true);
  if (connected_.load(std::memory_order_acquire)) {
    QueueBinaryBatchLocked({
        Nt4BinaryFrame{uid_healthy, 0, static_cast<int32_t>(Nt4TypeId::kBoolean),
                       healthy_val},
        Nt4BinaryFrame{uid_layout_err, 0,
                       static_cast<int32_t>(Nt4TypeId::kString), err_val},
        Nt4BinaryFrame{uid_layout_name, 0,
                       static_cast<int32_t>(Nt4TypeId::kString),
                       config_.layout_name},
        Nt4BinaryFrame{uid_layout_ver, 0,
                       static_cast<int32_t>(Nt4TypeId::kString),
                       config_.layout_version},
        Nt4BinaryFrame{uid_layout_hash, 0,
                       static_cast<int32_t>(Nt4TypeId::kString), layout_hash},
        Nt4BinaryFrame{uid_quarantined, 0,
                       static_cast<int32_t>(Nt4TypeId::kStringArray),
                       quarantined_vec},
    });
  }
}

void NetworkTablesAdapter::AppendSourceStatusFramesLocked(
    std::vector<Nt4BinaryFrame>& batch, int64_t ts_us) {
  const int32_t uid_demo =
      EnsureTopicLocked(config_.table_prefix + "/demo", "boolean", false);
  const int32_t uid_replay =
      EnsureTopicLocked(config_.table_prefix + "/replay", "boolean", false);
  const int32_t uid_source =
      EnsureTopicLocked(config_.table_prefix + "/source", "string", false);
  const ObservationSource src = EffectiveObservationSource(config_);
  batch.push_back(Nt4BinaryFrame{uid_demo, ts_us,
                                 static_cast<int32_t>(Nt4TypeId::kBoolean),
                                 src == ObservationSource::kDemo});
  batch.push_back(Nt4BinaryFrame{uid_replay, ts_us,
                                 static_cast<int32_t>(Nt4TypeId::kBoolean),
                                 src == ObservationSource::kReplay});
  batch.push_back(Nt4BinaryFrame{uid_source, ts_us,
                                 static_cast<int32_t>(Nt4TypeId::kString),
                                 ObservationSourceName(src)});
}

void NetworkTablesAdapter::PublishDemoMode(bool demo_mode) {
  bool wake = false;
  {
    std::lock_guard lock(mutex_);
    const bool prev_sim_sub = ShouldSubscribeSimRobotPose(config_);
    config_.demo_mode = demo_mode;
    const bool next_sim_sub = ShouldSubscribeSimRobotPose(config_);
    sim_pose_enabled_.store(next_sim_sub, std::memory_order_release);
    if (!next_sim_sub) {
      sim_pose_history_.Clear();
    }
    if (!config_.enabled) return;
    if (connected_.load(std::memory_order_acquire)) {
      if (prev_sim_sub != next_sim_sub) {
        nlohmann::json ctrl = nlohmann::json::array();
        if (next_sim_sub) {
          ctrl.push_back({
              {"method", "subscribe"},
              {"params",
               {{"topics", {ResolveSimRobotPoseTopic(config_)}},
                {"subuid", kSimPoseSubUid},
                {"options",
                 {{"periodic", kSimPoseSubscribePeriodicS}, {"all", true}}}}},
          });
        } else {
          ctrl.push_back({
              {"method", "unsubscribe"},
              {"params", {{"subuid", kSimPoseSubUid}}},
          });
        }
        pending_text_tx_.push_back(ctrl.dump());
        wake = true;
      }
      const int64_t now_ns = NowNs();
      int64_t ts_us = 0;
      if (has_rtt_sync_.load(std::memory_order_acquire)) {
        ts_us = std::max<int64_t>(
            1, std::max(HostNsToServerUs(now_ns), last_source_wire_ts_us_));
        last_source_wire_ts_us_ = ts_us;
        last_source_pub_ns_ = now_ns;
        has_published_source_since_sync_ = true;
      }
      std::vector<Nt4BinaryFrame> batch;
      batch.reserve(kSourceStatusFrameCount);
      AppendSourceStatusFramesLocked(batch, ts_us);
      QueueBinaryBatchLocked(batch);
    } else {
      EnsureTopicLocked(config_.table_prefix + "/demo", "boolean", false);
      EnsureTopicLocked(config_.table_prefix + "/replay", "boolean", false);
      EnsureTopicLocked(config_.table_prefix + "/source", "string", false);
    }
  }
  if (wake) WakeIoLoop();
}

void NetworkTablesAdapter::SetLayoutStatus(bool layout_valid,
                                           std::string layout_load_error,
                                           std::string layout_name,
                                           std::string layout_version,
                                           std::string layout_sha256) {
  std::lock_guard lock(mutex_);
  config_.layout_valid = layout_valid;
  config_.layout_load_error = std::move(layout_load_error);
  config_.layout_name = std::move(layout_name);
  config_.layout_version = std::move(layout_version);
  config_.layout_sha256 = std::move(layout_sha256);
  PublishHealthLocked(/*force_publish=*/true);
}

void NetworkTablesAdapter::SetCameraHealthSets(
    std::vector<std::string> invalid_extrinsics_cameras,
    std::vector<std::string> stage_faulted_cameras,
    std::vector<std::string> healthy_cameras,
    std::vector<std::string> quarantined_cameras) {
  std::lock_guard lock(mutex_);
  camera_health_sets_known_ = true;
  invalid_extrinsics_cameras_.clear();
  stage_faulted_cameras_.clear();
  valid_extrinsics_cameras_.clear();
  quarantined_cameras_.clear();
  for (const auto& name : invalid_extrinsics_cameras) {
    invalid_extrinsics_cameras_.insert(SanitizeNt4TopicSegment(name));
  }
  for (const auto& name : stage_faulted_cameras) {
    const std::string slug = SanitizeNt4TopicSegment(name);
    if (!invalid_extrinsics_cameras_.count(slug)) {
      stage_faulted_cameras_.insert(slug);
    }
  }
  for (const auto& name : quarantined_cameras) {
    quarantined_cameras_.insert(SanitizeNt4TopicSegment(name));
  }
  for (const auto& name : healthy_cameras) {
    const std::string slug = SanitizeNt4TopicSegment(name);
    if (!invalid_extrinsics_cameras_.count(slug) &&
        !stage_faulted_cameras_.count(slug) &&
        !quarantined_cameras_.count(slug)) {
      valid_extrinsics_cameras_.insert(slug);
    }
  }
  PublishHealthLocked(/*force_publish=*/false);
}

void NetworkTablesAdapter::SetInvalidExtrinsicsCameras(
    std::vector<std::string> camera_names_or_slugs,
    std::vector<std::string> valid_camera_names_or_slugs) {
  SetCameraHealthSets(std::move(camera_names_or_slugs), {},
                      std::move(valid_camera_names_or_slugs));
}

void NetworkTablesAdapter::PublishFrame(const FrameResult& result,
                                        const CameraTelemetry& status) {
  std::lock_guard lock(mutex_);
  if (!config_.enabled) return;

  const std::string slug = SanitizeNt4TopicSegment(result.camera_name);
  if (quarantined_cameras_.count(slug) > 0 ||
      result.pose_trust == "quarantined") {
    valid_extrinsics_cameras_.erase(slug);
    PublishHealthLocked(/*force_publish=*/false);
    return;
  }
  const std::string base = config_.table_prefix + "/" + slug;

  const int32_t uid_observation =
      EnsureTopicLocked(base + "/observation", "struct:VisionObservation");
  const int32_t uid_cam_heartbeat =
      EnsureTopicLocked(base + "/heartbeat", "int");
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
  const int32_t uid_tag_count = EnsureTopicLocked(base + "/tag_count", "int");
  const int32_t uid_pose_trust =
      EnsureTopicLocked(base + "/pose_trust", "string");
  const int32_t uid_ts = EnsureTopicLocked(base + "/timestamp_us", "int");

  const bool extrinsics_invalid =
      (result.error_message == "invalid_extrinsics") ||
      (result.pose_trust == "invalid_extrinsics");
  if (extrinsics_invalid) {
    invalid_extrinsics_cameras_.insert(slug);
    stage_faulted_cameras_.erase(slug);
    valid_extrinsics_cameras_.erase(slug);
  } else if (!result.success) {
    stage_faulted_cameras_.insert(slug);
    valid_extrinsics_cameras_.erase(slug);
  } else if (status.healthy) {
    invalid_extrinsics_cameras_.erase(slug);
    stage_faulted_cameras_.erase(slug);
    valid_extrinsics_cameras_.insert(slug);
  } else {
    invalid_extrinsics_cameras_.erase(slug);
    stage_faulted_cameras_.erase(slug);
    valid_extrinsics_cameras_.erase(slug);
  }
  PublishHealthLocked(/*force_publish=*/false);

  // Gate timestamped vision frames until RTT clock synchronization completes
  // so raw Mac mini uptime microseconds never poison SwerveDrivePoseEstimator.
  if (!connected_.load(std::memory_order_acquire) ||
      !has_rtt_sync_.load(std::memory_order_acquire)) {
    return;
  }

  const int64_t now_ns = NowNs();
  const int64_t cap_ts_us = HostNsToServerUs(
      result.capture_time_ns > 0 ? result.capture_time_ns : now_ns);
  // Enforce per-camera monotonic server wire timestamps (matching
  // PublishFusedPose) so a downward step in the discrete median
  // server_offset_us_ never causes real ntcore to drop per-camera frames.
  const int64_t prev_cam_wire_ts_us = last_camera_wire_ts_us_[slug];
  int64_t wire_ts_us = 0;
  if (cap_ts_us > 0) {
    wire_ts_us = (prev_cam_wire_ts_us > 0)
                     ? std::max(cap_ts_us, prev_cam_wire_ts_us)
                     : cap_ts_us;
  } else if (prev_cam_wire_ts_us > 0) {
    wire_ts_us = prev_cam_wire_ts_us;
  } else {
    wire_ts_us = std::max<int64_t>(1, HostNsToServerUs(now_ns));
  }
  last_camera_wire_ts_us_[slug] = wire_ts_us;

  std::vector<int64_t> valid_ids;
  for (const auto& t : result.tags) {
    if (t.valid) valid_ids.push_back(t.tag_id);
  }

  const bool pose_usable =
      config_.layout_valid && !extrinsics_invalid && result.success &&
      result.pose.valid && IsAllowedPoseTrust(result.pose_trust) &&
      IsFinitePose2d(result.pose.pose_2d) &&
      IsFiniteValidObservation(result.pose.pose_3d, result.pose.x_std_m,
                               result.pose.y_std_m, result.pose.yaw_std_rad,
                               result.pose.ambiguity_ratio,
                               static_cast<int32_t>(result.pose.tag_count));
  const bool cam_healthy = status.healthy && config_.layout_valid &&
                           !extrinsics_invalid && result.success;
  const std::string nt_pose_trust = extrinsics_invalid
                                        ? std::string("invalid_extrinsics")
                                        : result.pose_trust;
  const int64_t cam_hb = ++camera_heartbeats_[slug];

  VisionObservationWire obs;
  obs.capture_time_us = cap_ts_us;
  obs.valid = pose_usable;
  obs.source = EffectiveObservationSource(config_);
  obs.tag_ids.fill(-1);
  if (pose_usable) {
    obs.pose_x_m = result.pose.pose_3d.x_m;
    obs.pose_y_m = result.pose.pose_3d.y_m;
    obs.pose_z_m = result.pose.pose_3d.z_m;
    obs.pose_qw = result.pose.pose_3d.qw;
    obs.pose_qx = result.pose.pose_3d.qx;
    obs.pose_qy = result.pose.pose_3d.qy;
    obs.pose_qz = result.pose.pose_3d.qz;
    obs.std_x_m = result.pose.x_std_m;
    obs.std_y_m = result.pose.y_std_m;
    obs.std_yaw_rad = result.pose.yaw_std_rad;
    obs.ambiguity = result.pose.ambiguity_ratio;
    obs.tag_count = static_cast<int32_t>(result.pose.tag_count);
    const size_t copy_n = std::min(valid_ids.size(), kVisionObservationMaxTags);
    for (size_t i = 0; i < copy_n; ++i) {
      obs.tag_ids[i] = static_cast<int32_t>(valid_ids[i]);
    }
  }

  std::vector<Nt4BinaryFrame> batch;
  batch.reserve(kCameraBatchReserveFrames);
  batch.push_back(Nt4BinaryFrame{
      uid_observation, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kRaw),
      EncodeWpilibVisionObservationStruct(obs)});
  batch.push_back(Nt4BinaryFrame{
      uid_cam_heartbeat, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kInt),
      cam_hb});
  batch.push_back(Nt4BinaryFrame{
      uid_has_target, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kBoolean),
      pose_usable});
  batch.push_back(Nt4BinaryFrame{
      uid_healthy, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kBoolean),
      cam_healthy});
  batch.push_back(Nt4BinaryFrame{
      uid_fps, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kDouble),
      SanitizeFiniteDouble(status.fps)});
  batch.push_back(Nt4BinaryFrame{
      uid_lat, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kDouble),
      SanitizeFiniteDouble(status.latency_ms)});
  batch.push_back(Nt4BinaryFrame{
      uid_tags, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kIntArray),
      std::move(valid_ids)});
  batch.push_back(Nt4BinaryFrame{
      uid_tag_count, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kInt),
      static_cast<int64_t>(result.pose.tag_count)});
  batch.push_back(Nt4BinaryFrame{
      uid_pose_trust, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kString),
      nt_pose_trust});
  batch.push_back(Nt4BinaryFrame{
      uid_ts, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kInt),
      cap_ts_us > 0 ? cap_ts_us : wire_ts_us});

  if (pose_usable) {
    batch.push_back(Nt4BinaryFrame{
        uid_pose3d, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kRaw),
        EncodeWpilibPose3dStruct(result.pose.pose_3d)});
    batch.push_back(Nt4BinaryFrame{
        uid_pose2d, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kRaw),
        EncodeWpilibPose2dStruct(result.pose.pose_2d)});
    batch.push_back(Nt4BinaryFrame{
        uid_stddevs, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kDoubleArray),
        std::vector<double>{result.pose.x_std_m, result.pose.y_std_m,
                            result.pose.yaw_std_rad}});
    batch.push_back(Nt4BinaryFrame{
        uid_rms, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kDouble),
        SanitizeFiniteDouble(result.pose.reproj_rms_px)});
    batch.push_back(Nt4BinaryFrame{
        uid_amb, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kDouble),
        result.pose.ambiguity_ratio});
  }

  // Raw JSON debug topic is OFF by default and strictly throttled <= 1 Hz.
  if (config_.publish_detections_json) {
    const int64_t last_j = last_json_pub_ns_[slug];
    if (last_j == 0 || (now_ns - last_j) >= kJsonDebugMinIntervalNs) {
      const int32_t uid_json =
          EnsureTopicLocked(base + "/detections_json", "string");
      batch.push_back(Nt4BinaryFrame{
          uid_json, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kString),
          result.ToJson().dump()});
      last_json_pub_ns_[slug] = now_ns;
    }
  }

  QueueBinaryBatchLocked(batch);

  frames_published_.fetch_add(1, std::memory_order_relaxed);
  last_publish_ns_.store(now_ns, std::memory_order_release);
}

bool NetworkTablesAdapter::PublishFusedPose(const FusedPoseUpdate& fused) {
  std::lock_guard lock(mutex_);
  if (!config_.enabled) return false;

  const std::string base = config_.table_prefix + "/fused";

  const int32_t uid_heartbeat =
      EnsureTopicLocked(config_.table_prefix + "/heartbeat", "int");
  const int32_t uid_observation =
      EnsureTopicLocked(base + "/observation", "struct:VisionObservation");
  const int32_t uid_has_target = EnsureTopicLocked(base + "/has_target", "boolean");
  const int32_t uid_pose3d = EnsureTopicLocked(base + "/pose3d", "struct:Pose3d");
  const int32_t uid_pose2d = EnsureTopicLocked(base + "/pose2d", "struct:Pose2d");
  const int32_t uid_stddevs = EnsureTopicLocked(base + "/stddevs", "double[]");
  const int32_t uid_contrib =
      EnsureTopicLocked(base + "/contributing_cameras", "string[]");
  const int32_t uid_disagree_m =
      EnsureTopicLocked(base + "/disagreement_m", "double");
  const int32_t uid_disagree_deg =
      EnsureTopicLocked(base + "/disagreement_deg", "double");
  const int32_t uid_disagree_alert =
      EnsureTopicLocked(base + "/disagreement_alert", "boolean");
  const int32_t uid_ts = EnsureTopicLocked(base + "/timestamp_us", "int");

  if (!connected_.load(std::memory_order_acquire) ||
      !has_rtt_sync_.load(std::memory_order_acquire)) {
    return false;
  }

  const int64_t now_ns = NowNs();
  const int64_t now_srv_us = HostNsToServerUs(now_ns);
  const bool fused_valid =
      config_.layout_valid && fused.valid &&
      IsFinitePose2d(fused.pose_2d) &&
      IsFiniteValidObservation(fused.pose_3d, fused.x_std_m, fused.y_std_m,
                               fused.yaw_std_rad, fused.ambiguity,
                               fused.tag_count);
  const int64_t cap_ts_us =
      (fused.timestamp_ns > 0) ? HostNsToServerUs(fused.timestamp_ns) : 0;

  // Keep heartbeat wire timestamps monotonically non-decreasing on its own
  // topic so NT4 never drops a liveness tick.
  const int64_t hb_ts_us = std::max(now_srv_us, last_hb_wire_ts_us_);
  const int64_t src_ts_us = std::max<int64_t>(
      1, std::max(now_srv_us, last_source_wire_ts_us_));

  // Skip duplicate/backward valid fused pose publishes and unchanged invalid
  // ticks (never dropping disagreement_alert transitions), advancing
  // <prefix>/heartbeat only when camera frame progress occurred.
  const bool disagreement_changed =
      (fused.disagreement_alert != last_disagreement_alert_);
  const bool stale_or_dup_valid_ts =
      fused_valid && fused.timestamp_ns > 0 && last_fused_ts_ns_ > 0 &&
      fused.timestamp_ns <= last_fused_ts_ns_;
  const bool dup_invalid_state =
      !fused_valid && !last_fused_valid_ && !disagreement_changed;
  if (has_published_fused_since_connect_ &&
      (stale_or_dup_valid_ts || dup_invalid_state)) {
    if (fused.advance_heartbeat) {
      const int64_t hb = ++fused_heartbeat_;
      last_hb_wire_ts_us_ = hb_ts_us;
      last_source_wire_ts_us_ = src_ts_us;
      last_source_pub_ns_ = now_ns;
      has_published_source_since_sync_ = true;
      std::vector<Nt4BinaryFrame> hb_batch;
      hb_batch.reserve(kHeartbeatBatchReserveFrames);
      hb_batch.push_back(Nt4BinaryFrame{
          uid_heartbeat, hb_ts_us, static_cast<int32_t>(Nt4TypeId::kInt), hb});
      AppendSourceStatusFramesLocked(hb_batch, src_ts_us);
      QueueBinaryBatchLocked(hb_batch);
      last_publish_ns_.store(now_ns, std::memory_order_release);
    }
    return false;
  }

  // Never stamp invalid fused ticks with wall-clock `now_ns` ahead of an
  // in-flight camera capture timestamp: real ntcore drops out-of-order updates
  // whose wire timestamp is older than the last published frame on the topic.
  int64_t wire_ts_us = 0;
  if (fused_valid && cap_ts_us > 0) {
    wire_ts_us = (last_fused_wire_ts_us_ > 0)
                     ? std::max(cap_ts_us, last_fused_wire_ts_us_)
                     : cap_ts_us;
  } else if (cap_ts_us > 0) {
    wire_ts_us = (last_fused_wire_ts_us_ > 0)
                     ? std::max(cap_ts_us, last_fused_wire_ts_us_)
                     : cap_ts_us;
  } else if (last_fused_wire_ts_us_ > 0) {
    wire_ts_us = last_fused_wire_ts_us_;
  } else {
    // First invalid tick before any capture has completed: stamp safely behind
    // wall-clock now so the first reacquired capture is strictly newer.
    wire_ts_us = std::max<int64_t>(1, now_srv_us - kInitialInvalidBackdateUs);
  }
  const int64_t obs_cap_us = fused_valid ? cap_ts_us : 0;

  VisionObservationWire obs;
  obs.capture_time_us = obs_cap_us;
  obs.valid = fused_valid;
  obs.source = EffectiveObservationSource(config_);
  obs.tag_ids.fill(-1);
  if (fused_valid) {
    obs.pose_x_m = fused.pose_3d.x_m;
    obs.pose_y_m = fused.pose_3d.y_m;
    obs.pose_z_m = fused.pose_3d.z_m;
    obs.pose_qw = fused.pose_3d.qw;
    obs.pose_qx = fused.pose_3d.qx;
    obs.pose_qy = fused.pose_3d.qy;
    obs.pose_qz = fused.pose_3d.qz;
    obs.std_x_m = fused.x_std_m;
    obs.std_y_m = fused.y_std_m;
    obs.std_yaw_rad = fused.yaw_std_rad;
    obs.ambiguity = fused.ambiguity;
    obs.tag_count = fused.tag_count;
    const size_t copy_n = std::min(fused.tag_ids.size(), kVisionObservationMaxTags);
    for (size_t i = 0; i < copy_n; ++i) {
      obs.tag_ids[i] = fused.tag_ids[i];
    }
  }

  std::vector<Nt4BinaryFrame> batch;
  batch.reserve(kFusedBatchReserveFrames);
  if (fused.advance_heartbeat) {
    const int64_t hb = ++fused_heartbeat_;
    last_hb_wire_ts_us_ = hb_ts_us;
    batch.push_back(Nt4BinaryFrame{
        uid_heartbeat, hb_ts_us, static_cast<int32_t>(Nt4TypeId::kInt), hb});
  }
  last_source_wire_ts_us_ = src_ts_us;
  last_source_pub_ns_ = now_ns;
  has_published_source_since_sync_ = true;
  AppendSourceStatusFramesLocked(batch, src_ts_us);
  batch.push_back(Nt4BinaryFrame{
      uid_observation, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kRaw),
      EncodeWpilibVisionObservationStruct(obs)});
  batch.push_back(Nt4BinaryFrame{
      uid_has_target, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kBoolean),
      fused_valid});
  batch.push_back(Nt4BinaryFrame{
      uid_contrib, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kStringArray),
      fused.contributing_cameras});
  batch.push_back(Nt4BinaryFrame{
      uid_disagree_m, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kDouble),
      SanitizeFiniteDouble(fused.max_disagreement_m)});
  batch.push_back(Nt4BinaryFrame{
      uid_disagree_deg, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kDouble),
      SanitizeFiniteDouble(fused.max_disagreement_deg)});
  batch.push_back(Nt4BinaryFrame{
      uid_disagree_alert, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kBoolean),
      fused.disagreement_alert});
  batch.push_back(Nt4BinaryFrame{
      uid_ts, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kInt),
      obs_cap_us > 0 ? obs_cap_us : wire_ts_us});

  if (fused_valid) {
    batch.push_back(Nt4BinaryFrame{
        uid_pose3d, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kRaw),
        EncodeWpilibPose3dStruct(fused.pose_3d)});
    batch.push_back(Nt4BinaryFrame{
        uid_pose2d, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kRaw),
        EncodeWpilibPose2dStruct(fused.pose_2d)});
    batch.push_back(Nt4BinaryFrame{
        uid_stddevs, wire_ts_us, static_cast<int32_t>(Nt4TypeId::kDoubleArray),
        std::vector<double>{fused.x_std_m, fused.y_std_m,
                            fused.yaw_std_rad}});
  }

  QueueBinaryBatchLocked(batch);

  if (fused.timestamp_ns > last_fused_ts_ns_) {
    last_fused_ts_ns_ = fused.timestamp_ns;
  }
  last_fused_wire_ts_us_ = wire_ts_us;
  last_fused_valid_ = fused_valid;
  last_disagreement_alert_ = fused.disagreement_alert;
  has_published_fused_since_connect_ = true;
  last_publish_ns_.store(now_ns, std::memory_order_release);
  return fused_valid;
}

std::optional<gpu_apriltags::ImuPrior> NetworkTablesAdapter::LatestImuPrior()
    const {
  return ImuPriorAt(NowNs(), kLatestImuMaxAgeNs);
}

std::optional<gpu_apriltags::ImuPrior> NetworkTablesAdapter::ImuPriorAt(
    int64_t capture_time_ns, int64_t max_age_ns) const {
  if (!imu_prior_enabled_.load(std::memory_order_acquire)) {
    return std::nullopt;
  }
  return gyro_history_.Interpolate(capture_time_ns, max_age_ns,
                                   kNt4ImuSigmaYawRad, kNt4ImuSigmaRollPitchRad,
                                   kNt4ImuFloorZM, kNt4ImuSigmaZM);
}

std::optional<Pose3d> NetworkTablesAdapter::SimRobotPoseAt(
    int64_t capture_time_ns, int64_t max_age_ns) const {
  if (!sim_pose_enabled_.load(std::memory_order_acquire)) {
    return std::nullopt;
  }
  return sim_pose_history_.Interpolate(capture_time_ns, max_age_ns);
}

bool NetworkTablesAdapter::HasActiveSimRobotPose(int64_t max_age_ns) const {
  return SimRobotPoseAt(NowNs(), max_age_ns).has_value();
}

vision::FmsState NetworkTablesAdapter::LatestFmsState() const {
  if (!connected_.load(std::memory_order_acquire)) {
    return vision::FmsState{};
  }
  std::lock_guard lock(mutex_);
  if (!connected_.load(std::memory_order_acquire)) {
    return vision::FmsState{};
  }
  return fms_state_;
}

bool NetworkTablesAdapter::SendAll(int sock, const uint8_t* data, size_t len,
                                   int timeout_ms, bool allow_when_stopping) {
  const auto deadline =
      std::chrono::steady_clock::now() +
      std::chrono::milliseconds(std::max(1, timeout_ms));
  size_t sent = 0;
  while (sent < len) {
    if (!allow_when_stopping &&
        (!running_.load(std::memory_order_acquire) ||
         reconnect_requested_.load(std::memory_order_acquire))) {
      return false;
    }
    const int64_t n = net::SocketSend(sock, data + sent, len - sent);
    if (n > 0) {
      sent += static_cast<size_t>(n);
      continue;
    }
    const int err = net::LastSocketError();
    if (n < 0 && net::IsSocketInterrupted(err)) continue;
    if (n < 0 && net::IsSocketWouldBlock(err)) {
      const auto now = std::chrono::steady_clock::now();
      if (now >= deadline) return false;
      const int rem_ms = static_cast<int>(
          std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
              .count());
      const int wait_ms = std::clamp(rem_ms, 1, kConnectPollSliceMs);
      net::SocketPollFd pfd = net::MakePollFd(sock, POLLOUT);
      const int pr = net::SocketPoll(&pfd, 1, wait_ms);
      if (pr < 0 && !net::IsSocketInterrupted(net::LastSocketError())) {
        return false;
      }
      if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return false;
      }
      continue;
    }
    return false;
  }
  return true;
}

bool NetworkTablesAdapter::SendText(int sock, const std::string& json_text,
                                    int timeout_ms, bool allow_when_stopping) {
  auto frame = EncodeWsFrame(
      WsOpcode::kText, reinterpret_cast<const uint8_t*>(json_text.data()),
      json_text.size(), /*masked=*/true);
  return SendAll(sock, frame.data(), frame.size(), timeout_ms,
                 allow_when_stopping);
}

bool NetworkTablesAdapter::SendBinary(int sock,
                                      const std::vector<uint8_t>& mp_bytes,
                                      int timeout_ms,
                                      bool allow_when_stopping) {
  auto frame = EncodeWsFrame(WsOpcode::kBinary, mp_bytes.data(),
                             mp_bytes.size(), /*masked=*/true);
  return SendAll(sock, frame.data(), frame.size(), timeout_ms,
                 allow_when_stopping);
}

bool NetworkTablesAdapter::PublishWpilibSchemas(int sock) {
  nlohmann::json ctrl = nlohmann::json::array();
  std::vector<uint8_t> bin_payload;
  {
    std::lock_guard lock(mutex_);
    for (const auto& s : kWpilibStructSchemas) {
      auto it = pub_by_name_.find(s.topic);
      int32_t uid = 0;
      if (it == pub_by_name_.end()) {
        uid = next_pubuid_++;
        pub_by_name_[s.topic] =
            PublishedTopic{uid, s.topic, "structschema", true, true};
      } else {
        uid = it->second.pubuid;
        it->second.retained = true;
        it->second.announced = true;
      }
      ctrl.push_back({
          {"method", "publish"},
          {"params",
           {{"name", s.topic},
            {"pubuid", uid},
            {"type", "structschema"},
            {"properties", {{"retained", true}}}}},
      });
      const std::string_view sv = s.schema;
      std::vector<uint8_t> raw(sv.begin(), sv.end());
      Nt4BinaryFrame df{uid, 0, static_cast<int32_t>(Nt4TypeId::kRaw),
                        std::move(raw)};
      auto enc = EncodeNt4DataFrame(df);
      bin_payload.insert(bin_payload.end(), enc.begin(), enc.end());
    }
  }
  if (!SendText(sock, ctrl.dump())) return false;
  if (!bin_payload.empty() && !SendBinary(sock, bin_payload)) return false;
  return true;
}

bool NetworkTablesAdapter::ConnectOnce(int& sock_out,
                                       std::vector<uint8_t>& initial_rx_out) {
  initial_rx_out.clear();
  NetworkTablesConfig cfg;
  {
    std::lock_guard lock(mutex_);
    cfg = config_;
  }
  if (!cfg.enabled) {
    last_connect_errno_.store(0, std::memory_order_release);
    return false;
  }

  net::EnsureWinsockInitialized();
  const std::string host = ResolveHost(cfg);
  const std::string port_str = std::to_string(cfg.server_port);

  addrinfo hints{};
  hints.ai_family = AF_UNSPEC;
  hints.ai_socktype = SOCK_STREAM;
  hints.ai_flags = AI_NUMERICHOST;
  addrinfo* res = nullptr;
  int gai_rc = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
  if (gai_rc != 0 || !res) {
    if (res) {
      ::freeaddrinfo(res);
      res = nullptr;
    }
    hints.ai_flags = 0;
    gai_rc = ::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res);
  }
  if (gai_rc != 0 || !res) {
    last_connect_errno_.store(0, std::memory_order_release);
    return false;
  }

  int sock = -1;
  int last_err = 0;
  for (addrinfo* p = res; p != nullptr; p = p->ai_next) {
    sock = net::SocketCreate(p->ai_family, p->ai_socktype, p->ai_protocol);
    if (sock < 0) {
      if (last_err == 0) last_err = net::LastSocketError();
      continue;
    }
    net::SetSocketNoDelay(sock);
    net::SetSocketNoSigpipe(sock);
    (void)net::SetSocketNonBlocking(sock, true);
    const int rc = ::connect(net::ToNativeSocket(sock), p->ai_addr,
                             static_cast<net::SockLen>(p->ai_addrlen));
    bool connected_ok = (rc == 0);
    if (rc < 0) {
      const int connect_err = net::LastSocketError();
      if (net::IsSocketInProgress(connect_err)) {
        const auto connect_deadline =
            std::chrono::steady_clock::now() +
            std::chrono::milliseconds(kConnectTimeoutMs);
        bool timed_out = true;
        while (running_.load(std::memory_order_acquire) &&
               !reconnect_requested_.load(std::memory_order_acquire)) {
          const auto now = std::chrono::steady_clock::now();
          if (now >= connect_deadline) break;
          const int rem_ms = static_cast<int>(
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  connect_deadline - now)
                  .count());
          const int wait_ms = std::clamp(rem_ms, 1, kConnectPollSliceMs);
          net::SocketPollFd pfd = net::MakePollFd(sock, POLLOUT);
          const int pr = net::SocketPoll(&pfd, 1, wait_ms);
          if (pr > 0) {
            timed_out = false;
            int so_err = 0;
            if (net::GetSocketErrorOpt(sock, &so_err)) {
              if (so_err == 0) {
                connected_ok = true;
              } else {
                last_err = so_err;
              }
            } else {
              last_err = net::LastSocketError();
            }
            break;
          } else if (pr < 0) {
            const int perr = net::LastSocketError();
            if (net::IsSocketInterrupted(perr)) continue;
            timed_out = false;
            last_err = perr;
            break;
          }
        }
        if (!connected_ok && timed_out &&
            running_.load(std::memory_order_acquire) &&
            !reconnect_requested_.load(std::memory_order_acquire)) {
          last_err = net::SocketTimeoutErrorCode();
        }
      } else {
        last_err = connect_err;
      }
    }
    if (connected_ok) {
      last_connect_errno_.store(0, std::memory_order_release);
      // Keep socket O_NONBLOCK so SendAll, HTTP handshake, and IoLoop never
      // stall shutdown/reconnect on a wedged peer.
      break;
    }
    net::SocketClose(sock);
    sock = -1;
  }
  ::freeaddrinfo(res);
  if (sock < 0) {
    if (last_err != 0 && running_.load(std::memory_order_acquire) &&
        !reconnect_requested_.load(std::memory_order_acquire)) {
      last_connect_errno_.store(last_err, std::memory_order_release);
    }
    return false;
  }

  // RFC 6455 HTTP Upgrade for WPILib NT4.1 with unique client suffix so
  // rapid reconnects never collide with stale half-open server sessions.
  const std::string unique_client = MakeUniqueClientId(cfg.client_name);
  const std::string ws_key = GenerateWebSocketKey();
  const std::string expected_accept = ComputeWebSocketAcceptKey(ws_key);
  const std::string req =
      "GET /nt/" + unique_client + " HTTP/1.1\r\n" +
      "Host: " + host + ":" + port_str + "\r\n" +
      "Upgrade: websocket\r\n" +
      "Connection: Upgrade\r\n" +
      "Sec-WebSocket-Key: " + ws_key + "\r\n" +
      "Sec-WebSocket-Version: 13\r\n" +
      "Sec-WebSocket-Protocol: v4.1.networktables.first.wpi.edu, "
      "networktables.first.wpi.edu\r\n\r\n";

  if (!SendAll(sock, reinterpret_cast<const uint8_t*>(req.data()), req.size())) {
    net::SocketClose(sock);
    return false;
  }

  std::string resp;
  char buf[kHttpHandshakeReadChunkBytes];
  size_t hdr_end = std::string::npos;
  const auto hs_deadline =
      std::chrono::steady_clock::now() +
      std::chrono::milliseconds(kHttpHandshakeTimeoutMs);
  while (hdr_end == std::string::npos &&
         resp.size() < kMaxHttpHandshakeHeaderBytes) {
    if (!running_.load(std::memory_order_acquire) ||
        reconnect_requested_.load(std::memory_order_acquire)) {
      net::SocketClose(sock);
      return false;
    }
    const auto now = std::chrono::steady_clock::now();
    if (now >= hs_deadline) {
      net::SocketClose(sock);
      return false;
    }
    const int rem_ms = static_cast<int>(
        std::chrono::duration_cast<std::chrono::milliseconds>(hs_deadline - now)
            .count());
    net::SocketPollFd pfd = net::MakePollFd(sock, POLLIN);
    const int pr = net::SocketPoll(&pfd, 1, std::clamp(rem_ms, 1, kConnectPollSliceMs));
    if (pr == 0) continue;
    if (pr < 0) {
      if (net::IsSocketInterrupted(net::LastSocketError())) continue;
      net::SocketClose(sock);
      return false;
    }
    const int64_t n = net::SocketRecv(sock, buf, sizeof(buf));
    if (n < 0) {
      const int rerr = net::LastSocketError();
      if (net::IsSocketInterrupted(rerr) || net::IsSocketWouldBlock(rerr)) {
        continue;
      }
      net::SocketClose(sock);
      return false;
    }
    if (n == 0) {
      net::SocketClose(sock);
      return false;
    }
    resp.append(buf, static_cast<size_t>(n));
    hdr_end = resp.find("\r\n\r\n");
  }
  if (hdr_end == std::string::npos) {
    net::SocketClose(sock);
    return false;
  }
  const std::string_view hdr_view(resp.data(), hdr_end);
  const size_t status_end = hdr_view.find("\r\n");
  const std::string_view status_line =
      status_end == std::string_view::npos ? hdr_view
                                           : hdr_view.substr(0, status_end);
  const bool status_ok =
      status_line == "HTTP/1.1 101" ||
      status_line.starts_with("HTTP/1.1 101 ");
  if (!status_ok ||
      hdr_view.find(expected_accept) == std::string_view::npos) {
    net::SocketClose(sock);
    return false;
  }

  // Preserve any WebSocket frame bytes that arrived coalesced with the HTTP 101
  // upgrade response so initial announce/value frames are never dropped.
  const size_t trailing_off = hdr_end + kHttpHeaderTerminatorBytes;
  if (trailing_off < resp.size()) {
    initial_rx_out.assign(
        reinterpret_cast<const uint8_t*>(resp.data() + trailing_off),
        reinterpret_cast<const uint8_t*>(resp.data() + resp.size()));
  }

  sock_out = sock;
  return true;
}

bool NetworkTablesAdapter::ProcessRxFrames(int& sock,
                                           std::vector<uint8_t>& rx_buf) {
  auto fail_closed = [&]() -> bool {
    rx_buf.clear();
    rx_frag_.Reset();
    DisconnectSocket(sock);
    return false;
  };

  while (!rx_buf.empty()) {
    const ServerWsHeaderStatus hdr = InspectServerWsFrameHeader(
        rx_buf, rx_frag_.active, rx_frag_.payload.size());
    if (hdr == ServerWsHeaderStatus::kIncomplete) {
      break;
    }
    if (hdr == ServerWsHeaderStatus::kProtocolError) {
      return fail_closed();
    }

    const size_t before_sz = rx_buf.size();
    WsFrame frame;
    if (!TryDecodeWsFrame(rx_buf, frame)) {
      if (before_sz > 0 && rx_buf.empty()) {
        return fail_closed();
      }
      break;
    }

    const uint8_t raw_op = static_cast<uint8_t>(frame.opcode);
    const bool is_control = (raw_op & kWsControlOpcodeBit) != 0;
    if (is_control) {
      if (!frame.fin || frame.payload.size() > kWsMaxControlPayloadBytes) {
        return fail_closed();
      }
      if (frame.opcode == WsOpcode::kPing) {
        auto pong = EncodeWsFrame(WsOpcode::kPong, frame.payload.data(),
                                  frame.payload.size(), /*masked=*/true);
        if (!SendAll(sock, pong.data(), pong.size())) {
          return fail_closed();
        }
      } else if (frame.opcode == WsOpcode::kPong) {
        // Control frames may be interleaved mid-fragmentation (RFC 6455 §5.4).
      } else if (frame.opcode == WsOpcode::kClose) {
        return fail_closed();
      } else {
        return fail_closed();
      }
      continue;
    }

    if (frame.opcode == WsOpcode::kContinuation) {
      if (!rx_frag_.active) {
        return fail_closed();
      }
      if (rx_frag_.payload.size() > kMaxReassembledWsMessageBytes ||
          frame.payload.size() >
              kMaxReassembledWsMessageBytes - rx_frag_.payload.size()) {
        return fail_closed();
      }
      rx_frag_.payload.insert(rx_frag_.payload.end(), frame.payload.begin(),
                              frame.payload.end());
      if (frame.fin) {
        const WsOpcode msg_op = rx_frag_.opcode;
        std::vector<uint8_t> assembled = std::move(rx_frag_.payload);
        rx_frag_.Reset();
        if (msg_op == WsOpcode::kText) {
          HandleIncomingText(std::string(assembled.begin(), assembled.end()));
        } else {
          HandleIncomingBinary(assembled);
        }
      }
    } else if (frame.opcode == WsOpcode::kText ||
               frame.opcode == WsOpcode::kBinary) {
      if (rx_frag_.active ||
          frame.payload.size() > kMaxReassembledWsMessageBytes) {
        return fail_closed();
      }
      if (frame.fin) {
        if (frame.opcode == WsOpcode::kText) {
          HandleIncomingText(
              std::string(frame.payload.begin(), frame.payload.end()));
        } else {
          HandleIncomingBinary(frame.payload);
        }
      } else {
        rx_frag_.active = true;
        rx_frag_.opcode = frame.opcode;
        rx_frag_.payload = std::move(frame.payload);
      }
    } else {
      return fail_closed();
    }
  }
  return true;
}

void NetworkTablesAdapter::DisconnectSocket(int& sock,
                                            bool send_graceful_unpublish,
                                            bool clear_topics) {
  rx_frag_.Reset();
  if (sock >= 0) {
    if (send_graceful_unpublish) {
      nlohmann::json unpubs = nlohmann::json::array();
      {
        std::lock_guard lock(mutex_);
        for (auto& [k, topic] : pub_by_name_) {
          if (topic.announced && !topic.retained) {
            unpubs.push_back({
                {"method", "unpublish"},
                {"params", {{"pubuid", topic.pubuid}}},
            });
            topic.announced = false;
          }
        }
      }
      if (!unpubs.empty()) {
        SendText(sock, unpubs.dump(), kDisconnectSendTimeoutMs,
                 /*allow_when_stopping=*/true);
      }
      auto close_f = EncodeWsFrame(WsOpcode::kClose, nullptr, 0, /*masked=*/true);
      SendAll(sock, close_f.data(), close_f.size(), kDisconnectSendTimeoutMs,
              /*allow_when_stopping=*/true);
    }
    net::SocketClose(sock);
    sock = -1;
  }
  connected_.store(false, std::memory_order_release);
  has_rtt_sync_.store(false, std::memory_order_release);
  std::lock_guard lock(mutex_);
  pending_tx_.clear();
  pending_text_tx_.clear();
  if (clear_topics) {
    pub_by_name_.clear();
    last_json_pub_ns_.clear();
  } else {
    for (auto& [k, topic] : pub_by_name_) {
      topic.announced = false;
    }
  }
  rtt_offsets_.clear();
  pending_rtt_pings_.clear();
  sub_topic_id_to_name_.clear();
  sub_topic_id_to_type_.clear();
  last_camera_wire_ts_us_.clear();
  has_published_fused_since_connect_ = false;
  last_fused_ts_ns_ = 0;
  last_fused_valid_ = false;
  last_disagreement_alert_ = false;
  last_fused_wire_ts_us_ = 0;
  last_hb_wire_ts_us_ = 0;
  last_source_wire_ts_us_ = 0;
  last_source_pub_ns_ = 0;
  has_published_source_since_sync_ = false;
  fms_state_ = vision::FmsState{};
  ResetGyroStateLocked();
}

void NetworkTablesAdapter::HandleIncomingText(const std::string& text) {
  nlohmann::json arr;
  try {
    arr = nlohmann::json::parse(text);
  } catch (...) {
    return;
  }
  if (!arr.is_array()) return;
  std::lock_guard lock(mutex_);
  for (const auto& item : arr) {
    if (!item.is_object()) continue;
    const auto m_it = item.find("method");
    if (m_it == item.end() || !m_it->is_string()) continue;
    const std::string& method = m_it->get_ref<const std::string&>();
    const auto p_it = item.find("params");
    if (p_it == item.end() || !p_it->is_object()) continue;
    const auto& p = *p_it;
    if (method == "announce") {
      const auto id_it = p.find("id");
      const auto name_it = p.find("name");
      if (id_it == p.end() || !id_it->is_number_integer() ||
          name_it == p.end() || !name_it->is_string()) {
        continue;
      }
      const int64_t id = id_it->get<int64_t>();
      const std::string& name = name_it->get_ref<const std::string&>();
      if (id < 0 || name.empty()) continue;
      if (sub_topic_id_to_name_.find(id) == sub_topic_id_to_name_.end() &&
          sub_topic_id_to_name_.size() >= kMaxTrackedSubTopics) {
        continue;
      }
      std::string type;
      if (const auto t_it = p.find("type");
          t_it != p.end() && t_it->is_string()) {
        type = t_it->get_ref<const std::string&>();
      }
      sub_topic_id_to_name_[id] = name;
      sub_topic_id_to_type_[id] = std::move(type);
    } else if (method == "unannounce") {
      const auto id_it = p.find("id");
      if (id_it == p.end() || !id_it->is_number_integer()) continue;
      const int64_t id = id_it->get<int64_t>();
      if (const auto nit = sub_topic_id_to_name_.find(id);
          nit != sub_topic_id_to_name_.end()) {
        if (nit->second == kFmsControlDataTopic) {
          fms_state_.control_word = 0;
          fms_state_.connected = false;
        } else if (nit->second == kFmsEventNameTopic) {
          fms_state_.event_name.clear();
        } else if (nit->second == kFmsMatchTypeTopic) {
          fms_state_.match_type = 0;
        } else if (nit->second == kFmsMatchNumberTopic) {
          fms_state_.match_number = 0;
        } else if (nit->second == kFmsReplayNumberTopic) {
          fms_state_.replay_number = 0;
        } else if (nit->second == kFmsIsRedAllianceTopic) {
          fms_state_.is_red_alliance = false;
        }
        sub_topic_id_to_name_.erase(nit);
      }
      sub_topic_id_to_type_.erase(id);
    }
  }
}

void NetworkTablesAdapter::HandleIncomingBinary(
    const std::vector<uint8_t>& payload) {
  std::vector<Nt4BinaryFrame> frames;
  if (!DecodeNt4DataFrames(payload.data(), payload.size(), frames)) return;
  const int64_t rx_ns = NowNs();
  const int64_t rx_us = rx_ns / kNsPerUs;

  std::lock_guard lock(mutex_);
  if (reconnect_requested_.load(std::memory_order_acquire)) return;
  const bool imu_prior_allowed = config_.use_imu_prior;
  const std::string gyro_double_topic =
      imu_prior_allowed ? (config_.table_prefix + "/gyro_yaw_rad")
                        : std::string();
  const std::string gyro_rot2d_topic =
      imu_prior_allowed ? ResolveGyroRot2dTopic(config_) : std::string();
  const bool sim_pose_allowed = ShouldSubscribeSimRobotPose(config_);
  const std::string sim_pose_topic =
      sim_pose_allowed ? ResolveSimRobotPoseTopic(config_) : std::string();
  const std::string chassis_speeds_topic = ResolveChassisSpeedsTopic(config_);

  for (const auto& f : frames) {
    if (f.topic_id == kNt4RttSyncTopicId) {
      // RTT sync response: timestamp_us = server_time_us, value = client_tx_us.
      // Reject malformed non-integer pongs instead of defaulting client_tx_us
      // to 0 and polluting rtt_offsets_.
      if (f.type_id != static_cast<int32_t>(Nt4TypeId::kInt) ||
          !std::holds_alternative<int64_t>(f.value)) {
        continue;
      }
      const int64_t client_tx_us = std::get<int64_t>(f.value);
      if (f.timestamp_us <= 0 || client_tx_us <= 0 || rx_us < client_tx_us) {
        continue;
      }
      const auto ping_it = std::find(pending_rtt_pings_.begin(),
                                     pending_rtt_pings_.end(), client_tx_us);
      if (ping_it == pending_rtt_pings_.end()) {
        continue;
      }
      pending_rtt_pings_.erase(ping_it);
      const int64_t rtt_us = rx_us - client_tx_us;
      if (rtt_us > kDeadPeerRttTimeoutNs / kNsPerUs) {
        continue;
      }
      const int64_t half_rtt_us = rtt_us / 2;
      if (client_tx_us > std::numeric_limits<int64_t>::max() - half_rtt_us) {
        continue;
      }
      const int64_t client_mid_us = client_tx_us + half_rtt_us;
      if (f.timestamp_us <
          std::numeric_limits<int64_t>::min() + client_mid_us) {
        continue;
      }
      const int64_t sample_offset = f.timestamp_us - client_mid_us;

      rtt_offsets_.push_back(RttSample{sample_offset, rtt_us});
      while (rtt_offsets_.size() > kRttMedianWindow) {
        rtt_offsets_.pop_front();
      }
      int64_t min_rtt = rtt_offsets_.front().rtt_us;
      for (const auto& s : rtt_offsets_) {
        min_rtt = std::min(min_rtt, s.rtt_us);
      }
      const int64_t rtt_cutoff =
          std::max<int64_t>(kRttOutlierMinCutoffUs,
                            min_rtt * kRttOutlierMinMultiplier);
      std::vector<int64_t> filtered;
      filtered.reserve(rtt_offsets_.size());
      for (const auto& s : rtt_offsets_) {
        if (s.rtt_us <= rtt_cutoff) {
          filtered.push_back(s.offset_us);
        }
      }
      if (filtered.empty()) {
        for (const auto& s : rtt_offsets_) filtered.push_back(s.offset_us);
      }
      std::sort(filtered.begin(), filtered.end());
      const int64_t median_offset = filtered[filtered.size() / 2];

      server_offset_us_.store(median_offset, std::memory_order_relaxed);
      if (rtt_offsets_.size() >= kRttMedianWindow) {
        has_rtt_sync_.store(true, std::memory_order_release);
      }
      last_rtt_rx_ns_ = rx_ns;
      continue;
    }

    auto it = sub_topic_id_to_name_.find(f.topic_id);
    if (it == sub_topic_id_to_name_.end()) continue;

    if (it->second == kFmsControlDataTopic) {
      int32_t cw = 0;
      if (ExtractNt4Int32(f.value, &cw)) {
        fms_state_.connected = true;
        fms_state_.control_word = cw;
        fms_state_.last_update_ns = rx_ns;
      }
      continue;
    }
    if (it->second == kFmsEventNameTopic) {
      if (std::holds_alternative<std::string>(f.value)) {
        std::string ev = std::get<std::string>(f.value);
        if (ev.size() > kMaxFmsEventNameBytes) {
          ev.resize(kMaxFmsEventNameBytes);
        }
        fms_state_.connected = true;
        fms_state_.event_name = std::move(ev);
        fms_state_.last_update_ns = rx_ns;
      }
      continue;
    }
    if (it->second == kFmsMatchTypeTopic) {
      int32_t mt = 0;
      if (ExtractNt4Int32(f.value, &mt)) {
        fms_state_.connected = true;
        fms_state_.match_type = mt;
        fms_state_.last_update_ns = rx_ns;
      }
      continue;
    }
    if (it->second == kFmsMatchNumberTopic) {
      int32_t mn = 0;
      if (ExtractNt4Int32(f.value, &mn)) {
        fms_state_.connected = true;
        fms_state_.match_number = std::max<int32_t>(0, mn);
        fms_state_.last_update_ns = rx_ns;
      }
      continue;
    }
    if (it->second == kFmsReplayNumberTopic) {
      int32_t rn = 0;
      if (ExtractNt4Int32(f.value, &rn)) {
        fms_state_.connected = true;
        fms_state_.replay_number = std::max<int32_t>(0, rn);
        fms_state_.last_update_ns = rx_ns;
      }
      continue;
    }
    if (it->second == kFmsIsRedAllianceTopic) {
      if (std::holds_alternative<bool>(f.value)) {
        fms_state_.connected = true;
        fms_state_.is_red_alliance = std::get<bool>(f.value);
        fms_state_.last_update_ns = rx_ns;
      }
      continue;
    }

    if (sim_pose_allowed && it->second == sim_pose_topic) {
      if (std::holds_alternative<std::vector<uint8_t>>(f.value)) {
        const auto& raw = std::get<std::vector<uint8_t>>(f.value);
        std::string_view topic_type;
        if (const auto tit = sub_topic_id_to_type_.find(f.topic_id);
            tit != sub_topic_id_to_type_.end()) {
          topic_type = tit->second;
        }
        if (const auto pose_opt = DecodeSimRobotPosePayload(raw, topic_type);
            pose_opt.has_value()) {
          const int64_t sample_ns = ServerUsToHostNs(f.timestamp_us, rx_ns);
          sim_pose_history_.AddSample(sample_ns, *pose_opt);
        }
      }
      continue;
    }

    if (it->second == chassis_speeds_topic) {
      if (std::holds_alternative<std::vector<uint8_t>>(f.value)) {
        const auto& raw = std::get<std::vector<uint8_t>>(f.value);
        std::string_view topic_type;
        if (const auto tit = sub_topic_id_to_type_.find(f.topic_id);
            tit != sub_topic_id_to_type_.end()) {
          topic_type = tit->second;
        }
        // WPILib 2027 renamed ChassisSpeeds -> ChassisVelocities with the exact
        // same 24-byte LE layout (double vx; double vy; double omega); accept
        // both struct type names.
        if (topic_type.empty() || topic_type == "raw" ||
            topic_type == "struct:ChassisSpeeds" ||
            topic_type == "struct:ChassisVelocities") {
          if (const auto sp =
                  DecodeWpilibChassisSpeedsStruct(raw.data(), raw.size());
              sp.has_value()) {
            const int64_t sample_ns = ServerUsToHostNs(f.timestamp_us, rx_ns);
            chassis_velocity_history_.AddSample(sample_ns, sp->vx_mps,
                                                sp->vy_mps, sp->omega_rad_s);
          }
        }
      }
      continue;
    }

    if (!imu_prior_allowed) continue;

    std::optional<double> yaw_opt;
    std::string_view gyro_topic_type;
    if (const auto tit = sub_topic_id_to_type_.find(f.topic_id);
        tit != sub_topic_id_to_type_.end()) {
      gyro_topic_type = tit->second;
    }
    if (it->second == gyro_double_topic) {
      if (gyro_topic_type.empty() || gyro_topic_type == "double" ||
          gyro_topic_type == "float") {
        if (std::holds_alternative<double>(f.value)) {
          yaw_opt = std::get<double>(f.value);
        } else if (std::holds_alternative<float>(f.value)) {
          yaw_opt = static_cast<double>(std::get<float>(f.value));
        }
      }
    } else if (it->second == gyro_rot2d_topic) {
      if ((gyro_topic_type.empty() || gyro_topic_type == "raw" ||
           gyro_topic_type == "struct:Rotation2d") &&
          std::holds_alternative<std::vector<uint8_t>>(f.value)) {
        const auto& raw = std::get<std::vector<uint8_t>>(f.value);
        yaw_opt = DecodeWpilibRotation2dStruct(raw.data(), raw.size());
      }
    }
    if (!yaw_opt.has_value() || !std::isfinite(*yaw_opt)) continue;

    const int64_t sample_ns = ServerUsToHostNs(f.timestamp_us, rx_ns);
    if (has_prev_gyro_ && sample_ns < prev_gyro_ts_ns_) {
      // Ignore out-of-order gyro samples so we never roll back prev_gyro_ts_ns_
      // or clobber an earlier sample's yaw rate.
      continue;
    }
    double yaw_rate = 0.0;
    if (has_prev_gyro_) {
      if (sample_ns == prev_gyro_ts_ns_) {
        // Dual gyro topics (/gyro_yaw_rad and /gyro_rotation2d) often emit the
        // same timestamp; preserve the already-computed yaw rate instead of
        // overwriting samples_.back() with 0.0.
        yaw_rate = prev_gyro_yaw_rate_rad_s_;
      } else {
        const double dt_s =
            static_cast<double>(sample_ns - prev_gyro_ts_ns_) * kSecondsPerNs;
        if (dt_s < kMinGyroRateDtS) {
          yaw_rate = prev_gyro_yaw_rate_rad_s_;
        } else if (dt_s <= kMaxGyroRateDtS) {
          yaw_rate = std::clamp(
              WrapAngleRad(*yaw_opt - prev_gyro_yaw_rad_) / dt_s,
              -kMaxGyroYawRateRadS, kMaxGyroYawRateRadS);
        }
      }
    }
    prev_gyro_yaw_rad_ = *yaw_opt;
    prev_gyro_ts_ns_ = sample_ns;
    prev_gyro_yaw_rate_rad_s_ = yaw_rate;
    has_prev_gyro_ = true;
    gyro_history_.AddSample(sample_ns, *yaw_opt, yaw_rate);
  }
}

void NetworkTablesAdapter::IoLoop() {
  int sock = -1;
  std::vector<uint8_t> rx_buf;
  int64_t last_rtt_ping_ns = 0;

  while (running_.load(std::memory_order_acquire)) {
    if (reconnect_requested_.exchange(false, std::memory_order_acq_rel)) {
      DisconnectSocket(sock, /*send_graceful_unpublish=*/true,
                       /*clear_topics=*/true);
      last_connect_errno_.store(0, std::memory_order_release);
      rx_buf.clear();
    }

    if (sock < 0) {
      std::vector<uint8_t> initial_rx;
      if (!ConnectOnce(sock, initial_rx)) {
        int sleep_ms = kDefaultReconnectSleepFallbackMs;
        {
          std::lock_guard lock(mutex_);
          sleep_ms = std::clamp(config_.reconnect_interval_ms,
                                kMinReconnectIntervalMs,
                                kMaxReconnectIntervalMs);
        }
        if (wakeup_fds_[0] >= 0) {
          net::SocketPollFd wpfd = net::MakePollFd(wakeup_fds_[0], POLLIN);
          const int wpr = net::SocketPoll(&wpfd, 1, sleep_ms);
          if (wpr > 0) DrainWakeupPipe();
        } else {
          const int steps = std::max(1, sleep_ms / kReconnectFallbackPollStepMs);
          for (int i = 0; i < steps && running_.load(std::memory_order_acquire);
               ++i) {
            std::this_thread::sleep_for(
                std::chrono::milliseconds(kReconnectFallbackPollStepMs));
          }
        }
        continue;
      }

      // Keep connected_ false until step-2 initial topic announcements finish
      // locking pub_by_name_ so concurrent EnsureTopicLocked() calls cannot
      // emit a duplicate "publish" JSON frame for the same pubuid.
      has_rtt_sync_.store(false, std::memory_order_release);
      rx_frag_.Reset();
      rx_buf = std::move(initial_rx);
      const int64_t connect_ns = NowNs();
      {
        std::lock_guard lock(mutex_);
        rtt_offsets_.clear();
        pending_rtt_pings_.clear();
        last_rtt_rx_ns_ = connect_ns;
        last_camera_wire_ts_us_.clear();
        has_published_fused_since_connect_ = false;
        last_fused_ts_ns_ = 0;
        last_fused_valid_ = false;
        last_disagreement_alert_ = false;
        last_fused_wire_ts_us_ = 0;
        last_hb_wire_ts_us_ = 0;
        last_source_wire_ts_us_ = 0;
        last_source_pub_ns_ = 0;
        has_published_source_since_sync_ = false;
        fms_state_ = vision::FmsState{};
      }

      // 1. Publish retained WPILib struct schemas for AdvantageScope / DataLog
      if (!PublishWpilibSchemas(sock)) {
        DisconnectSocket(sock);
        continue;
      }

      // 2. Subscribe to inbound robot gyro topics + announce existing topics
      //    (non-retained <prefix>/demo, <prefix>/replay, <prefix>/source;
      //    retained <prefix>/healthy, <prefix>/layout_error,
      //    <prefix>/field_layout_name, <prefix>/field_layout_version, and
      //    <prefix>/field_layout_hash).
      nlohmann::json ctrl = nlohmann::json::array();
      bool demo_val = false;
      bool replay_val = false;
      std::string source_val;
      bool healthy_val = true;
      std::string layout_err_val;
      std::string layout_name_val;
      std::string layout_ver_val;
      std::string layout_hash_val;
      std::vector<std::string> quarantined_val;
      int32_t demo_uid = 0;
      int32_t replay_uid = 0;
      int32_t source_uid = 0;
      int32_t healthy_uid = 0;
      int32_t layout_err_uid = 0;
      int32_t layout_name_uid = 0;
      int32_t layout_ver_uid = 0;
      int32_t layout_hash_uid = 0;
      int32_t quarantined_uid = 0;
      bool aborted_for_reconnect = false;
      {
        std::lock_guard lock(mutex_);
        if (reconnect_requested_.load(std::memory_order_acquire) ||
            !running_.load(std::memory_order_acquire)) {
          aborted_for_reconnect = true;
        } else {
          const ObservationSource obs_src = EffectiveObservationSource(config_);
          demo_val = (obs_src == ObservationSource::kDemo);
          replay_val = (obs_src == ObservationSource::kReplay);
          source_val = ObservationSourceName(obs_src);
          ComputeEffectiveHealthLocked(healthy_val, layout_err_val);
          layout_name_val = config_.layout_name;
          layout_ver_val = config_.layout_version;
          layout_hash_val = LayoutHashShort(config_.layout_sha256);
          quarantined_val.assign(quarantined_cameras_.begin(),
                                 quarantined_cameras_.end());
          last_overall_healthy_ = healthy_val;
          last_overall_error_ = layout_err_val;
          last_layout_name_ = layout_name_val;
          last_layout_version_ = layout_ver_val;
          last_layout_hash_ = layout_hash_val;
          last_quarantined_cameras_ = quarantined_val;
          auto ensure_topic_uid = [&](const std::string& tname,
                                      const std::string& ttype,
                                      bool retained) -> int32_t {
            auto it = pub_by_name_.find(tname);
            if (it == pub_by_name_.end()) {
              const int32_t uid = next_pubuid_++;
              pub_by_name_[tname] =
                  PublishedTopic{uid, tname, ttype, retained, false};
              return uid;
            }
            it->second.retained = retained;
            return it->second.pubuid;
          };
          demo_uid =
              ensure_topic_uid(config_.table_prefix + "/demo", "boolean", false);
          replay_uid = ensure_topic_uid(config_.table_prefix + "/replay",
                                        "boolean", false);
          source_uid =
              ensure_topic_uid(config_.table_prefix + "/source", "string", false);
          healthy_uid = ensure_topic_uid(config_.table_prefix + "/healthy",
                                         "boolean", true);
          layout_err_uid = ensure_topic_uid(
              config_.table_prefix + "/layout_error", "string", true);
          layout_name_uid = ensure_topic_uid(
              config_.table_prefix + "/field_layout_name", "string", true);
          layout_ver_uid = ensure_topic_uid(
              config_.table_prefix + "/field_layout_version", "string", true);
          layout_hash_uid = ensure_topic_uid(
              config_.table_prefix + "/field_layout_hash", "string", true);
          quarantined_uid = ensure_topic_uid(
              config_.table_prefix + "/quarantined_cameras", "string[]", true);
          if (config_.use_imu_prior) {
            ctrl.push_back({
                {"method", "subscribe"},
                {"params",
                 {{"topics",
                   {config_.table_prefix + "/gyro_yaw_rad",
                    ResolveGyroRot2dTopic(config_)}},
                  {"subuid", kGyroSubUid},
                  {"options",
                   {{"periodic", kGyroSubscribePeriodicS}, {"all", true}}}}},
            });
          }
          if (ShouldSubscribeSimRobotPose(config_)) {
            ctrl.push_back({
                {"method", "subscribe"},
                {"params",
                 {{"topics", {ResolveSimRobotPoseTopic(config_)}},
                  {"subuid", kSimPoseSubUid},
                  {"options",
                   {{"periodic", kSimPoseSubscribePeriodicS}, {"all", true}}}}},
            });
          }
          ctrl.push_back({
              {"method", "subscribe"},
              {"params",
               {{"topics",
                 {std::string(kFmsControlDataTopic),
                  std::string(kFmsEventNameTopic),
                  std::string(kFmsMatchTypeTopic),
                  std::string(kFmsMatchNumberTopic),
                  std::string(kFmsReplayNumberTopic),
                  std::string(kFmsIsRedAllianceTopic)}},
                {"subuid", kFmsInfoSubUid},
                {"options",
                 {{"periodic", kFmsInfoSubscribePeriodicS}, {"all", true}}}}},
          });
          ctrl.push_back({
              {"method", "subscribe"},
              {"params",
               {{"topics", {ResolveChassisSpeedsTopic(config_)}},
                {"subuid", kChassisSpeedsSubUid},
                {"options",
                 {{"periodic", kChassisSpeedsSubscribePeriodicS},
                  {"all", true}}}}},
          });
          for (auto& [k, topic] : pub_by_name_) {
            if (topic.announced) continue;
            nlohmann::json props = nlohmann::json::object();
            if (topic.retained) props["retained"] = true;
            ctrl.push_back({
                {"method", "publish"},
                {"params",
                 {{"name", topic.name},
                  {"pubuid", topic.pubuid},
                  {"type", topic.type},
                  {"properties", props}}},
            });
            topic.announced = true;
          }
          connect_generation_.fetch_add(1, std::memory_order_release);
          connected_.store(true, std::memory_order_release);
        }
      }
      if (aborted_for_reconnect) {
        DisconnectSocket(sock);
        continue;
      }
      if (!SendText(sock, ctrl.dump())) {
        DisconnectSocket(sock);
        continue;
      }
      {
        std::vector<uint8_t> init_bin;
        auto append_frame = [&](const Nt4BinaryFrame& df) {
          auto enc = EncodeNt4DataFrame(df);
          init_bin.insert(init_bin.end(), enc.begin(), enc.end());
        };
        append_frame(Nt4BinaryFrame{
            demo_uid, 0, static_cast<int32_t>(Nt4TypeId::kBoolean), demo_val});
        append_frame(Nt4BinaryFrame{replay_uid, 0,
                                    static_cast<int32_t>(Nt4TypeId::kBoolean),
                                    replay_val});
        append_frame(Nt4BinaryFrame{source_uid, 0,
                                    static_cast<int32_t>(Nt4TypeId::kString),
                                    source_val});
        append_frame(Nt4BinaryFrame{healthy_uid, 0,
                                    static_cast<int32_t>(Nt4TypeId::kBoolean),
                                    healthy_val});
        append_frame(Nt4BinaryFrame{layout_err_uid, 0,
                                    static_cast<int32_t>(Nt4TypeId::kString),
                                    layout_err_val});
        append_frame(Nt4BinaryFrame{layout_name_uid, 0,
                                    static_cast<int32_t>(Nt4TypeId::kString),
                                    layout_name_val});
        append_frame(Nt4BinaryFrame{layout_ver_uid, 0,
                                    static_cast<int32_t>(Nt4TypeId::kString),
                                    layout_ver_val});
        append_frame(Nt4BinaryFrame{layout_hash_uid, 0,
                                    static_cast<int32_t>(Nt4TypeId::kString),
                                    layout_hash_val});
        append_frame(Nt4BinaryFrame{
            quarantined_uid, 0, static_cast<int32_t>(Nt4TypeId::kStringArray),
            quarantined_val});
        if (!SendBinary(sock, init_bin)) {
          DisconnectSocket(sock);
          continue;
        }
      }

      // 3. Immediate initial RTT sync ping
      const int64_t now_us = connect_ns / kNsPerUs;
      Nt4BinaryFrame sync_ping{kNt4RttSyncTopicId, 0,
                               static_cast<int32_t>(Nt4TypeId::kInt), now_us};
      if (!SendBinary(sock, EncodeNt4DataFrame(sync_ping))) {
        DisconnectSocket(sock);
        continue;
      }
      {
        std::lock_guard lock(mutex_);
        pending_rtt_pings_.push_back(now_us);
        while (pending_rtt_pings_.size() > kMaxPendingRttPings) {
          pending_rtt_pings_.pop_front();
        }
      }
      last_rtt_ping_ns = connect_ns;

      // Process any WebSocket frames that arrived coalesced with HTTP 101
      // without waiting for another POLLIN wakeup.
      if (!rx_buf.empty() && !ProcessRxFrames(sock, rx_buf)) {
        continue;
      }
    }

    // Periodically re-assert non-retained <prefix>/demo, /replay, /source with
    // real monotonic server timestamps once RTT sync completes so any departed
    // demo/replay client can never leave stale source markers on the NT4 server.
    if (has_rtt_sync_.load(std::memory_order_acquire)) {
      const int64_t src_now_ns = NowNs();
      std::lock_guard lock(mutex_);
      if (config_.enabled &&
          (!has_published_source_since_sync_ ||
           src_now_ns - last_source_pub_ns_ >=
               kSourceStatusReassertIntervalNs)) {
        const int64_t src_ts_us = std::max<int64_t>(
            1, std::max(HostNsToServerUs(src_now_ns), last_source_wire_ts_us_));
        last_source_wire_ts_us_ = src_ts_us;
        last_source_pub_ns_ = src_now_ns;
        has_published_source_since_sync_ = true;
        std::vector<Nt4BinaryFrame> src_batch;
        src_batch.reserve(kSourceStatusFrameCount);
        AppendSourceStatusFramesLocked(src_batch, src_ts_us);
        QueueBinaryBatchLocked(src_batch);
      }
    }

    if (reconnect_requested_.load(std::memory_order_acquire)) {
      continue;
    }

    // Drain outgoing control + binary frames (fail-fast disconnect on TX error)
    std::vector<std::string> text_batch;
    std::vector<std::vector<uint8_t>> bin_batch;
    {
      std::lock_guard lock(mutex_);
      text_batch.swap(pending_text_tx_);
      bin_batch.swap(pending_tx_);
    }
    bool tx_ok = true;
    for (const auto& t : text_batch) {
      if (!SendText(sock, t)) {
        tx_ok = false;
        break;
      }
    }
    if (tx_ok && !bin_batch.empty()) {
      std::vector<uint8_t> combined;
      for (const auto& b : bin_batch) {
        combined.insert(combined.end(), b.begin(), b.end());
      }
      if (!SendBinary(sock, combined)) {
        tx_ok = false;
      }
    }
    if (!tx_ok) {
      DisconnectSocket(sock);
      continue;
    }

    // Periodic RTT timestamp sync (rapid 15 ms pings until 5-sample median settles)
    // + 4s dead-peer watchdog
    const int64_t now_ns = NowNs();
    int rtt_interval_ms = kDefaultRttSyncIntervalMs;
    int64_t last_rtt_rx = 0;
    {
      std::lock_guard lock(mutex_);
      rtt_interval_ms = std::clamp(config_.rtt_sync_interval_ms,
                                   kMinRttSyncIntervalMs,
                                   kMaxRttSyncIntervalMs);
      last_rtt_rx = last_rtt_rx_ns_;
    }
    if (!has_rtt_sync_.load(std::memory_order_acquire)) {
      rtt_interval_ms = kInitialRttPingIntervalMs;
    }
    if (now_ns - last_rtt_rx > kDeadPeerRttTimeoutNs) {
      DisconnectSocket(sock);
      continue;
    }
    if (now_ns - last_rtt_ping_ns >=
        static_cast<int64_t>(rtt_interval_ms) * kNsPerMs) {
      const int64_t ping_tx_us = now_ns / kNsPerUs;
      Nt4BinaryFrame ping{kNt4RttSyncTopicId, 0,
                          static_cast<int32_t>(Nt4TypeId::kInt), ping_tx_us};
      if (!SendBinary(sock, EncodeNt4DataFrame(ping))) {
        DisconnectSocket(sock);
        continue;
      }
      {
        std::lock_guard lock(mutex_);
        pending_rtt_pings_.push_back(ping_tx_us);
        while (pending_rtt_pings_.size() > kMaxPendingRttPings) {
          pending_rtt_pings_.pop_front();
        }
      }
      last_rtt_ping_ns = now_ns;
    }

    // Poll for incoming WebSocket messages or self-pipe wakeup
    net::SocketPollFd pfds[2] = {
        net::MakePollFd(sock, POLLIN),
        net::MakePollFd(wakeup_fds_[0], POLLIN),
    };
    const size_t nfds = (wakeup_fds_[0] >= 0) ? 2u : 1u;
    const int poll_ms = has_rtt_sync_.load(std::memory_order_acquire)
                            ? kIoPollSyncedMs
                            : kIoPollUnsyncedMs;
    const int pr = net::SocketPoll(pfds, nfds, poll_ms);
    if (pr < 0) {
      if (net::IsSocketInterrupted(net::LastSocketError())) continue;
      DisconnectSocket(sock);
      continue;
    }
    if (nfds == 2u && (pfds[1].revents & POLLIN)) {
      DrainWakeupPipe();
    }
    if (pr > 0 && (pfds[0].revents & (POLLIN | POLLERR | POLLHUP))) {
      uint8_t tmp[kSocketRxChunkBytes];
      const int64_t n = net::SocketRecv(sock, tmp, sizeof(tmp));
      if (n < 0) {
        const int rerr = net::LastSocketError();
        if (net::IsSocketInterrupted(rerr) || net::IsSocketWouldBlock(rerr)) {
          continue;
        }
        DisconnectSocket(sock);
        continue;
      }
      if (n == 0) {
        DisconnectSocket(sock);
        continue;
      }
      rx_buf.insert(rx_buf.end(), tmp, tmp + n);
      if (!ProcessRxFrames(sock, rx_buf)) {
        continue;
      }
    }
  }
  DisconnectSocket(sock, /*send_graceful_unpublish=*/true);
}

}  // namespace vision::nt4
