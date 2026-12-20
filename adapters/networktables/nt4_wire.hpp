#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

#include "core/field_layout.hpp"

namespace vision::nt4 {

// Default WPILib NetworkTables 4 TCP/WebSocket port (matches vision::kDefaultNt4Port).
inline constexpr uint16_t kDefaultNt4Port = 5810;
// NT4.1 binary RTT timestamp sync frame uses sentinel topic ID -1.
inline constexpr int64_t kNt4RttSyncTopicId = -1;
// NT4.1 MessagePack binary data frame arity: [topic_id, timestamp_us, type_id, value].
inline constexpr size_t kNt4DataFrameElements = 4;
// Upper bounds on decoded MessagePack arrays and frames per WebSocket message
// so malformed or hostile streams cannot trigger unbounded memory growth.
inline constexpr size_t kMaxNt4ArrayElements = 4096;
inline constexpr size_t kMaxNt4FramesPerMessage = 4096;

// WPILib NetworkTables 4.1 binary data type IDs.
enum class Nt4TypeId : int32_t {
  kBoolean = 0,
  kDouble = 1,
  kInt = 2,
  kFloat = 3,
  kString = 4,
  kRaw = 5,  // Also used for struct:Pose2d, struct:Pose3d, protobuf, etc.
  kBooleanArray = 16,
  kDoubleArray = 17,
  kIntArray = 18,
  kFloatArray = 19,
  kStringArray = 20,
};

using Nt4Value =
    std::variant<bool, double, int64_t, float, std::string,
                 std::vector<uint8_t>, std::vector<bool>, std::vector<double>,
                 std::vector<int64_t>, std::vector<std::string>>;

struct Nt4BinaryFrame {
  int64_t topic_id{0};  // -1 for RTT timestamp sync
  int64_t timestamp_us{0};
  int32_t type_id{0};
  Nt4Value value{false};
};

// RFC 6455 WebSocket handshake helpers (pure C++20 SHA-1 + Base64).
std::string ComputeWebSocketAcceptKey(std::string_view client_key);
std::string Base64Encode(const uint8_t* data, size_t len);

// Maximum valid FRC team number representable in 10.TE.AM.2 IPv4 octets
// (TE <= 255, AM <= 99).
inline constexpr int kMaxFrcTeamNumber = 25599;

// Converts FRC team number (1..25599, e.g. 5687) to RoboRIO IP ("10.56.87.2").
// Out-of-range values fail closed to "127.0.0.1".
std::string TeamNumberToRoboRioIp(int team_number);

// Normalizes an NT4 table prefix to a single leading '/' and no trailing '/'.
// Empty or slash-only inputs fall back to "/vision".
std::string NormalizeNt4TablePrefix(std::string_view raw);

// Sanitizes a camera name or identifier into a safe NT4 topic path segment
// containing only [a-zA-Z0-9_-] (no spaces or slashes).
std::string SanitizeNt4TopicSegment(std::string_view raw);

// Exact WPILib struct binary encoders (little-endian IEEE 754 doubles):
//   struct:Rotation2d         ->   8 bytes: [yaw_rad]
//   struct:Pose2d             ->  24 bytes: [x_m, y_m, yaw_rad]
//   struct:ChassisSpeeds      ->  24 bytes: [vx_mps, vy_mps, omega_rad_s]
//   struct:Pose3d             ->  56 bytes: [x_m, y_m, z_m, qw, qx, qy, qz]
//   struct:VisionObservation  -> 134 bytes: packed little-endian struct
inline constexpr size_t kWpilibRotation2dBytes = sizeof(double);

inline constexpr size_t kWpilibPose2dXOffset = 0;
inline constexpr size_t kWpilibPose2dYOffset = sizeof(double);
inline constexpr size_t kWpilibPose2dYawOffset = 2 * sizeof(double);
inline constexpr size_t kWpilibPose2dBytes = 3 * sizeof(double);

inline constexpr size_t kWpilibChassisSpeedsVxOffset = 0;
inline constexpr size_t kWpilibChassisSpeedsVyOffset = sizeof(double);
inline constexpr size_t kWpilibChassisSpeedsOmegaOffset = 2 * sizeof(double);
inline constexpr size_t kWpilibChassisSpeedsBytes = 3 * sizeof(double);

inline constexpr size_t kWpilibPose3dXOffset = 0;
inline constexpr size_t kWpilibPose3dYOffset = sizeof(double);
inline constexpr size_t kWpilibPose3dZOffset = 2 * sizeof(double);
inline constexpr size_t kWpilibPose3dQwOffset = 3 * sizeof(double);
inline constexpr size_t kWpilibPose3dQxOffset = 4 * sizeof(double);
inline constexpr size_t kWpilibPose3dQyOffset = 5 * sizeof(double);
inline constexpr size_t kWpilibPose3dQzOffset = 6 * sizeof(double);
inline constexpr size_t kWpilibPose3dBytes = 7 * sizeof(double);

static_assert(kWpilibRotation2dBytes == 8);
static_assert(kWpilibPose2dBytes == 24);
static_assert(kWpilibChassisSpeedsVxOffset == 0);
static_assert(kWpilibChassisSpeedsVyOffset == 8);
static_assert(kWpilibChassisSpeedsOmegaOffset == 16);
static_assert(kWpilibChassisSpeedsBytes == 24);
static_assert(kWpilibPose3dBytes == 56);

struct WpilibChassisSpeeds {
  double vx_mps{0.0};
  double vy_mps{0.0};
  double omega_rad_s{0.0};
};

inline constexpr size_t kVisionObservationMaxTags = 8;
inline constexpr size_t kVisionObservationStdDevCount = 3;

enum class ObservationSource : uint8_t {
  kLive = 0,
  kDemo = 1,
  kReplay = 2,
};

struct VisionObservationWire {
  int64_t capture_time_us{0};
  double pose_x_m{0.0};
  double pose_y_m{0.0};
  double pose_z_m{0.0};
  double pose_qw{1.0};
  double pose_qx{0.0};
  double pose_qy{0.0};
  double pose_qz{0.0};
  double std_x_m{0.0};
  double std_y_m{0.0};
  double std_yaw_rad{0.0};
  double ambiguity{0.0};
  int32_t tag_count{0};
  // Unused trailing slots are padded with -1 so valid AprilTag ID 0 is unambiguous.
  std::array<int32_t, kVisionObservationMaxTags> tag_ids{-1, -1, -1, -1,
                                                         -1, -1, -1, -1};
  bool valid{false};
  ObservationSource source{ObservationSource::kLive};
};

inline constexpr size_t kVisionObservationCaptureTimeOffset = 0;
inline constexpr size_t kVisionObservationPoseOffset =
    kVisionObservationCaptureTimeOffset + sizeof(int64_t);
inline constexpr size_t kVisionObservationStdDevsOffset =
    kVisionObservationPoseOffset + kWpilibPose3dBytes;
inline constexpr size_t kVisionObservationStdXOffset =
    kVisionObservationStdDevsOffset;
inline constexpr size_t kVisionObservationStdYOffset =
    kVisionObservationStdXOffset + sizeof(double);
inline constexpr size_t kVisionObservationStdYawOffset =
    kVisionObservationStdYOffset + sizeof(double);
inline constexpr size_t kVisionObservationAmbiguityOffset =
    kVisionObservationStdDevsOffset +
    kVisionObservationStdDevCount * sizeof(double);
inline constexpr size_t kVisionObservationTagCountOffset =
    kVisionObservationAmbiguityOffset + sizeof(double);
inline constexpr size_t kVisionObservationTagIdsOffset =
    kVisionObservationTagCountOffset + sizeof(int32_t);
inline constexpr size_t kVisionObservationValidOffset =
    kVisionObservationTagIdsOffset +
    kVisionObservationMaxTags * sizeof(int32_t);
inline constexpr size_t kVisionObservationSourceOffset =
    kVisionObservationValidOffset + sizeof(uint8_t);
inline constexpr size_t kVisionObservationWireBytes =
    kVisionObservationSourceOffset + sizeof(uint8_t);

static_assert(sizeof(int64_t) + kWpilibPose3dBytes +
                  kVisionObservationStdDevCount * sizeof(double) +
                  sizeof(double) + sizeof(int32_t) +
                  kVisionObservationMaxTags * sizeof(int32_t) +
                  sizeof(uint8_t) + sizeof(uint8_t) ==
              134);
static_assert(kVisionObservationCaptureTimeOffset == 0);
static_assert(kVisionObservationPoseOffset == 8);
static_assert(kVisionObservationStdDevsOffset == 64);
static_assert(kVisionObservationStdXOffset == 64);
static_assert(kVisionObservationStdYOffset == 72);
static_assert(kVisionObservationStdYawOffset == 80);
static_assert(kVisionObservationAmbiguityOffset == 88);
static_assert(kVisionObservationTagCountOffset == 96);
static_assert(kVisionObservationTagIdsOffset == 100);
static_assert(kVisionObservationValidOffset == 132);
static_assert(kVisionObservationSourceOffset == 133);
static_assert(kVisionObservationWireBytes == 134);

inline constexpr std::string_view kVisionObservationStructSchema =
    "int64 capture_time_us;double pose_x_m;double pose_y_m;double pose_z_m;"
    "double pose_qw;double pose_qx;double pose_qy;double pose_qz;"
    "double std_x_m;double std_y_m;double std_yaw_rad;double ambiguity;"
    "int32 tag_count;int32 tag_ids[8];bool valid;uint8 source";

std::vector<uint8_t> EncodeWpilibRotation2dStruct(double yaw_rad);
std::optional<double> DecodeWpilibRotation2dStruct(const uint8_t* data,
                                                   size_t len);
std::vector<uint8_t> EncodeWpilibPose2dStruct(const Pose2d& p);
std::vector<uint8_t> EncodeWpilibPose3dStruct(const Pose3d& p);
std::optional<Pose2d> DecodeWpilibPose2dStruct(const uint8_t* data, size_t len);
std::optional<Pose3d> DecodeWpilibPose3dStruct(const uint8_t* data, size_t len);
std::vector<uint8_t> EncodeWpilibChassisSpeedsStruct(
    const WpilibChassisSpeeds& speeds);
std::optional<WpilibChassisSpeeds> DecodeWpilibChassisSpeedsStruct(
    const uint8_t* data, size_t len);
std::vector<uint8_t> EncodeWpilibVisionObservationStruct(
    const VisionObservationWire& obs);
std::optional<VisionObservationWire> DecodeWpilibVisionObservationStruct(
    const uint8_t* data, size_t len);

// Minimal MessagePack codec for NT4 4-element binary data frames:
//   [topic_id, timestamp_us, type_id, value]
struct MpReader {
  static constexpr unsigned kBitsPerByte = 8u;

  const uint8_t* data{nullptr};
  size_t len{0};
  size_t pos{0};

  bool Has(size_t n) const noexcept { return n <= len && pos <= len - n; }
  uint8_t U8() noexcept { return data[pos++]; }
  uint16_t U16() noexcept {
    const uint16_t v = static_cast<uint16_t>(
        (static_cast<uint16_t>(data[pos]) << kBitsPerByte) | data[pos + 1]);
    pos += sizeof(uint16_t);
    return v;
  }
  uint32_t U32() noexcept {
    uint32_t v = 0;
    for (size_t i = 0; i < sizeof(uint32_t); ++i) {
      v = (v << kBitsPerByte) | data[pos++];
    }
    return v;
  }
  uint64_t U64() noexcept {
    uint64_t v = 0;
    for (size_t i = 0; i < sizeof(uint64_t); ++i) {
      v = (v << kBitsPerByte) | data[pos++];
    }
    return v;
  }

  bool ReadArrayLen(size_t& n);
  bool ReadInt(int64_t& out);
  bool ReadDouble(double& out);
  bool ReadString(std::string& out);
  bool ReadValue(Nt4Value& out, int32_t hint_type_id = -1);
};

std::vector<uint8_t> EncodeNt4DataFrame(const Nt4BinaryFrame& frame);
bool DecodeNt4DataFrames(const uint8_t* data, size_t len,
                         std::vector<Nt4BinaryFrame>& out);

// RFC 6455 WebSocket framing (text opcode=0x1, binary opcode=0x2, ping/pong/close).
enum class WsOpcode : uint8_t {
  kContinuation = 0x0,
  kText = 0x1,
  kBinary = 0x2,
  kClose = 0x8,
  kPing = 0x9,
  kPong = 0xA,
};

struct WsFrame {
  bool fin{true};
  WsOpcode opcode{WsOpcode::kText};
  std::vector<uint8_t> payload;
};

inline constexpr uint64_t kMaxWsPayloadBytes = 16ULL * 1024ULL * 1024ULL;

std::vector<uint8_t> EncodeWsFrame(WsOpcode opcode, const uint8_t* payload,
                                   size_t len, bool masked);
// Attempts to parse one complete WebSocket frame from `buffer`.
// On success, erases consumed bytes from `buffer` and returns true.
bool TryDecodeWsFrame(std::vector<uint8_t>& buffer, WsFrame& out);

}  // namespace vision::nt4
