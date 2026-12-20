#pragma once

#include <cstdint>
#include <filesystem>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/camera_source.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "gpu_apriltags/camera_model.hpp"

namespace vision {

inline constexpr uint32_t kConfigSchemaVersion = 1;

// Default network ports (FRC robot port allocation range 5800-5810) and TCP bounds.
inline constexpr uint16_t kDefaultHttpPort = 5805;
inline constexpr uint16_t kDefaultNt4Port = 5810;
inline constexpr int64_t kMinTcpPort = 1;
inline constexpr int64_t kMaxTcpPort = 65535;
// FRC team number upper bound matching 10.TE.AM.2 IPv4 octet limit
// (TE <= 255, AM <= 99; 0 = unset).
inline constexpr int64_t kMaxConfigFrcTeamNumber = 25599;

// Maximum accepted image width/height (pixels) for camera modes and calibrations.
inline constexpr int64_t kMaxImageDimensionPx = 16384;
// Config validation bounds for camera mode FPS and manual exposure/gain controls.
inline constexpr double kMaxCameraModeFps = 1000.0;
inline constexpr double kMaxControlExposureMs = 2000.0;
inline constexpr double kMaxControlGain = 1000.0;

// Stream settings defaults and config validation bounds.
inline constexpr double kDefaultStreamMaxFps = 30.0;
inline constexpr double kDefaultStreamScale = 1.0;
inline constexpr int kDefaultStreamQuality = 80;
inline constexpr double kMaxStreamFps = 240.0;
inline constexpr double kMinStreamScaleExclusive = 0.05;
inline constexpr double kMaxStreamScale = 1.0;
inline constexpr int kMinStreamQuality = 1;
inline constexpr int kMaxStreamQuality = 100;

// 2026 FRC Game Manual Rule R704(A): Vivid-Hosting VH-109 total wireless
// bridge bandwidth cap (7.0 Mbps).
inline constexpr double kFrcVh109RadioLimitKbps = 7000.0;
// Default aggregate Theia browser video budget (5.0 Mbps), leaving ~2.0 Mbps
// headroom inside the VH-109 cap for DS control, NT4/AdvantageKit, and an
// optional driver camera.
inline constexpr double kDefaultVisionBandwidthCapKbps = 5000.0;

// FMS match-mode browser video policy identifiers and fail-closed validator.
inline constexpr std::string_view kFmsStreamPolicyLowBw = "low_bw";
inline constexpr std::string_view kFmsStreamPolicyShed = "shed";
inline constexpr std::string_view kFmsStreamPolicyNormal = "normal";
inline constexpr std::string_view kDefaultFmsStreamPolicy =
    kFmsStreamPolicyLowBw;

constexpr bool IsValidFmsStreamPolicy(std::string_view policy) noexcept {
  return policy == kFmsStreamPolicyLowBw || policy == kFmsStreamPolicyShed ||
         policy == kFmsStreamPolicyNormal;
}

// NT4 connection defaults and validation interval bounds (ms).
inline constexpr int kDefaultNt4ReconnectIntervalMs = 1000;
inline constexpr int kDefaultNt4RttSyncIntervalMs = 2000;
inline constexpr int kMinNt4ReconnectIntervalMs = 50;
inline constexpr int kMaxNt4ReconnectIntervalMs = 600'000;
inline constexpr int kMinNt4RttSyncIntervalMs = 100;
inline constexpr int kMaxNt4RttSyncIntervalMs = 600'000;

// Multi-camera fusion disagreement defaults and config validation upper bounds.
inline constexpr double kDefaultDisagreementThresholdM = 0.25;
inline constexpr double kDefaultDisagreementThresholdDeg = 8.0;
inline constexpr double kMaxDisagreementThresholdM = 20.0;
inline constexpr double kMaxDisagreementThresholdDeg = 180.0;

// FMS match video recording defaults and fail-closed validation bounds.
inline constexpr double kMinMatchRecTargetFps = 5.0;
inline constexpr double kMaxMatchRecTargetFps = 60.0;
inline constexpr double kDefaultMatchRecTargetFps = 30.0;
inline constexpr int kMinMatchRecBitrateKbps = 500;
inline constexpr int kMaxMatchRecBitrateKbps = 12000;
inline constexpr int kDefaultMatchRecBitrateKbps = 2500;
inline constexpr int kMinMatchRecMaxDimensionPx = 320;
inline constexpr int kMaxMatchRecMaxDimensionPx = 1920;
inline constexpr int kDefaultMatchRecMaxDimensionPx = 1280;
inline constexpr double kMinMatchRecStopGraceS = 0.0;
inline constexpr double kMaxMatchRecStopGraceS = 60.0;
inline constexpr double kDefaultMatchRecStopGraceS = 12.0;
inline constexpr double kMinMatchRecMaxDurationS = 30.0;
inline constexpr double kMaxMatchRecMaxDurationS = 1800.0;
inline constexpr double kDefaultMatchRecMaxDurationS = 300.0;
inline constexpr double kMinMatchRecFragmentIntervalS = 0.5;
inline constexpr double kMaxMatchRecFragmentIntervalS = 5.0;
inline constexpr double kDefaultMatchRecFragmentIntervalS = 2.0;
inline constexpr uint64_t kMinMatchRecMaxDiskBytes =
    64ULL * 1024ULL * 1024ULL;  // 64 MiB
inline constexpr uint64_t kMaxMatchRecMaxDiskBytes =
    512ULL * 1024ULL * 1024ULL * 1024ULL;  // 512 GiB
inline constexpr uint64_t kDefaultMatchRecMaxDiskBytes =
    10ULL * 1024ULL * 1024ULL * 1024ULL;  // 10 GiB = 10737418240 B

inline bool IsValidMatchRecTriggerMode(std::string_view mode) noexcept {
  return mode == "off" || mode == "fms_match" || mode == "fms_attached" ||
         mode == "any_enabled";
}

struct MatchRecordingSettings {
  // "off" | "fms_match" | "fms_attached" | "any_enabled"
  std::string trigger_mode{"fms_match"};
  double target_fps{kDefaultMatchRecTargetFps};
  int bitrate_kbps{kDefaultMatchRecBitrateKbps};
  int max_dimension_px{kDefaultMatchRecMaxDimensionPx};
  double stop_grace_s{kDefaultMatchRecStopGraceS};
  double max_duration_s{kDefaultMatchRecMaxDurationS};
  double fragment_interval_s{kDefaultMatchRecFragmentIntervalS};
  uint64_t max_disk_bytes{kDefaultMatchRecMaxDiskBytes};
  bool record_telemetry{true};

  bool operator==(const MatchRecordingSettings&) const = default;
  nlohmann::json ToJson() const;
};

// Sentinel value indicating a calibration record has no recorded reprojection RMS.
inline constexpr double kUnknownReprojErrorPx = -1.0;

struct StreamSettings {
  double max_fps{kDefaultStreamMaxFps};
  double scale{kDefaultStreamScale};
  int quality{kDefaultStreamQuality};
  bool enabled{true};

  bool operator==(const StreamSettings&) const = default;
  nlohmann::json ToJson() const;
};

struct CalibrationRecord {
  gpu_apriltags::CameraModel camera_model{};
  double reproj_error_px{kUnknownReprojErrorPx};
  double held_out_reproj_error_px{kUnknownReprojErrorPx};
  double max_corner_uncertainty_px{0.0};
  double fx_uncertainty_px{0.0};
  double fy_uncertainty_px{0.0};
  double cx_uncertainty_px{0.0};
  double cy_uncertainty_px{0.0};
  // "Good" (< 0.35 px), "Fair" (< 0.80 px), "Poor" (>= 0.80 px),
  // "Unknown" (imported without RMSE), or "Uncalibrated"
  std::string quality_label{"Uncalibrated"};
  std::string timestamp_iso;
  uint32_t sample_count{0};
  bool imported{false};

  nlohmann::json ToJson() const;
};

struct CameraConfigEntry {
  // Stable device key (AVFoundation uniqueID or USB port path — NEVER index).
  std::string stable_key;
  std::string name{"camera"};
  std::string usb_port;
  std::string hardware_id;
  bool enabled{true};
  CameraMode requested_mode{};
  CameraControls controls{};
  DetectorSettings detector{};
  StreamSettings stream{};
  std::optional<CameraExtrinsics> extrinsics{std::nullopt};
  std::optional<nlohmann::json> raw_invalid_extrinsics;
  std::string extrinsics_error;
  double latency_offset_ms{0.0};
  std::vector<PipelineStageSpec> pipeline_stages = DefaultPipelineStageSpecs();
  bool pipeline_stages_valid{true};
  std::string pipeline_stages_error;
  std::optional<nlohmann::json> raw_invalid_pipeline_stages;
  // Per-resolution calibrations keyed by "<width>x<height>" (e.g. "1280x720").
  std::map<std::string, CalibrationRecord> calibrations;

  [[nodiscard]] bool HasValidExtrinsics() const noexcept {
    return vision::HasValidExtrinsics(extrinsics);
  }

  static std::string ResolutionKey(uint32_t width, uint32_t height);
  const CalibrationRecord* FindCalibration(uint32_t width,
                                           uint32_t height) const noexcept;
  // Returns the calibration for (width, height) only when present and not
  // classified as Poor/Uncalibrated (reproj/held-out RMS >= 0.80 px or Poor
  // label). "Unknown" imported records (reproj_error_px < 0) are usable.
  const CalibrationRecord* FindUsableCalibration(
      uint32_t width, uint32_t height) const noexcept;
  nlohmann::json ToJson() const;
};

struct Nt4Settings {
  bool enabled{true};
  std::string server_host{"127.0.0.1"};
  uint16_t server_port{kDefaultNt4Port};
  int team_number{0};
  std::string client_name{"vision"};
  std::string table_prefix{"/vision"};
  int reconnect_interval_ms{kDefaultNt4ReconnectIntervalMs};
  int rtt_sync_interval_ms{kDefaultNt4RttSyncIntervalMs};
  bool publish_detections_json{false};
  // Disabled by default: an uncalibrated or drifted robot IMU heading prior
  // biases AprilTag pose estimation. Opt in explicitly only when the robot
  // gyro is accurately zeroed and low-drift.
  bool use_imu_prior{false};
  // Optional explicit struct:Rotation2d gyro topic (empty -> <prefix>/gyro_rotation2d
  // when use_imu_prior is enabled).
  std::string gyro_rotation2d_topic;

  bool operator==(const Nt4Settings&) const = default;
  nlohmann::json ToJson() const;
};

struct VisionConfig {
  uint32_t schema_version{kConfigSchemaVersion};
  bool match_lock{false};
  std::string fms_stream_policy{std::string(kDefaultFmsStreamPolicy)};
  double disagreement_threshold_m{kDefaultDisagreementThresholdM};
  double disagreement_threshold_deg{kDefaultDisagreementThresholdDeg};
  std::string field_layout_path;
  Nt4Settings nt4{};
  MatchRecordingSettings match_recording{};
  // Keyed strictly by CameraConfigEntry::stable_key.
  std::map<std::string, CameraConfigEntry> cameras;
};

// Calibration quality classification helper:
//   < 0.35 px -> "Good", < 0.80 px -> "Fair", >= 0.80 px -> "Poor".
std::string QualityLabelFromReprojError(double reproj_error_px);
std::string CurrentUtcIso8601();

// PixelFormat string conversions for JSON persistence.
std::string PixelFormatToConfigString(PixelFormat format);
bool PixelFormatFromString(std::string_view s, PixelFormat* out);

// Individual component JSON serialization / validated deserialization helpers.
nlohmann::json CameraModelToJson(const gpu_apriltags::CameraModel& cam);
bool CameraModelFromJson(const nlohmann::json& j,
                         gpu_apriltags::CameraModel* out,
                         std::string* error = nullptr);

nlohmann::json CameraModeToJson(const CameraMode& mode);
bool CameraModeFromJson(const nlohmann::json& j, CameraMode* out,
                        std::string* error = nullptr);

nlohmann::json CameraControlsToJson(const CameraControls& controls);
bool CameraControlsFromJson(const nlohmann::json& j, CameraControls* out,
                            std::string* error = nullptr);

nlohmann::json CameraExtrinsicsToJson(const CameraExtrinsics& ext);
// Single parse/merge validator for camera extrinsics JSON. When `base` is
// absent or invalid, all six fields (`x_m`, `y_m`, `z_m`, and roll/pitch/yaw
// in rad or deg) must be explicitly present; when `base` is valid, omitted
// fields inherit from `*base`. Never substitutes 0.0s for missing/invalid input.
std::optional<CameraExtrinsics> ParseOrMergeCameraExtrinsicsJson(
    const nlohmann::json& j, const std::optional<CameraExtrinsics>& base,
    std::string* error = nullptr);
bool CameraExtrinsicsFromJson(const nlohmann::json& j, CameraExtrinsics* out,
                              std::string* error = nullptr);
// Updates a camera's extrinsics from JSON via ParseOrMergeCameraExtrinsicsJson.
// When `!entry->HasValidExtrinsics()`, all six fields must be supplied before
// replacing the absent mount and clearing `raw_invalid_extrinsics`.
bool ApplyCameraExtrinsicsUpdate(const nlohmann::json& j,
                                 CameraConfigEntry* entry,
                                 std::string* error = nullptr);

bool StreamSettingsFromJson(const nlohmann::json& j, StreamSettings* out,
                            std::string* error = nullptr);

bool PipelineStageSpecFromJson(const nlohmann::json& j, PipelineStageSpec* out,
                               std::string* error = nullptr);
bool HasEnabledAprilTagStage(
    const std::vector<PipelineStageSpec>& specs) noexcept;
bool HasAnyEnabledStage(
    const std::vector<PipelineStageSpec>& specs) noexcept;
bool PipelineNeedsColorFrames(
    const std::vector<PipelineStageSpec>& specs) noexcept;

// Resolves the effective AprilTag DetectorSettings by layering the active
// enabled `apriltag` stage's config patch (if any) on top of `base`.
DetectorSettings EffectiveAprilTagDetectorSettings(
    const DetectorSettings& base,
    const std::vector<PipelineStageSpec>& stages);
DetectorSettings EffectiveAprilTagDetectorSettings(
    const CameraConfigEntry& entry);

// Validates that a CameraModel has physically plausible focal lengths and
// principal point, does not fold inside the image/FOV, and passes unproject +
// reproject round-trip checks. Used by both CalibrationSession and calibration
// JSON importers.
bool ValidateNonFoldingCameraModel(
    const gpu_apriltags::CameraModel& cam,
    const std::vector<std::array<double, 2>>& extra_check_points,
    std::string* error = nullptr);

// Reprojection RMS thresholds (px):
//   < kGoodCalibrationRmsThresholdPx -> "Good"
//   < kPoorCalibrationRmsThresholdPx -> "Fair"
//   >= kPoorCalibrationRmsThresholdPx -> "Poor" (refused for active pose
//   estimation, matching QualityLabelFromReprojError and CalibrationSession::Solve).
inline constexpr double kGoodCalibrationRmsThresholdPx = 0.35;
inline constexpr double kPoorCalibrationRmsThresholdPx = 0.80;

// Returns true iff `rec` is "Poor"/"Uncalibrated" or reports a train or
// held-out reprojection RMS >= kPoorCalibrationRmsThresholdPx. "Unknown"
// imported records (reproj_error_px < 0) return false and are allowed with a
// UI warning badge.
[[nodiscard]] bool IsPoorCalibrationQuality(
    const CalibrationRecord& rec) noexcept;

bool CalibrationRecordFromJson(const nlohmann::json& j, CalibrationRecord* out,
                               std::string* error = nullptr);

// OpenCV & PhotonVision JSON calibration import/export (Brown-Conrady and
// Kannala-Brandt fisheye).
nlohmann::json ExportOpenCvCalibrationJson(const CalibrationRecord& rec);
bool ImportOpenCvCalibrationJson(const nlohmann::json& j,
                                 CalibrationRecord* out,
                                 std::string* error = nullptr);
nlohmann::json ExportPhotonVisionCalibrationJson(const CalibrationRecord& rec);
bool ImportPhotonVisionCalibrationJson(const nlohmann::json& j,
                                       CalibrationRecord* out,
                                       std::string* error = nullptr);

bool CameraConfigEntryFromJson(const nlohmann::json& j, CameraConfigEntry* out,
                               std::string* error = nullptr);

// Returns `entry.hardware_id` when non-empty, otherwise falls back to
// ExtractMacOsUsbVidPidFromUniqueId(entry.stable_key) so legacy saved entries
// gain USB VID:PID fingerprinting automatically without re-saving.
std::string EffectiveCameraHardwareId(const CameraConfigEntry& entry);

// Returns true iff `entry` holds persistent calibration or extrinsics state
// (valid extrinsics, >= 1 calibration record, or preserved invalid extrinsics).
// Unconfigured bench-test camera entries return false.
[[nodiscard]] bool IsCameraEntryConfigured(
    const CameraConfigEntry& entry) noexcept;

struct RebindCandidateDevice {
  std::string stable_key;
  std::string hardware_id;
};

// Fail-closed 1-to-1 USB port-move rebind matcher. Returns the unique offline
// saved slot's `stable_key` iff `incoming_hardware_id` is non-empty, appears
// exactly once in `live_devices`, zero times in `matched_live_slots`, and
// exactly once in `offline_saved_slots`; otherwise returns std::nullopt.
[[nodiscard]] std::optional<std::string> FindUniqueRebindCandidate(
    std::string_view incoming_hardware_id,
    const std::vector<RebindCandidateDevice>& live_devices,
    const std::vector<RebindCandidateDevice>& matched_live_slots,
    const std::vector<RebindCandidateDevice>& offline_saved_slots);

// Validates an optional NT4 topic path: empty clears override (uses default);
// non-empty must begin with '/', not end with '/', contain no "//", and
// contain only printable ASCII characters.
bool IsValidNt4TopicPath(std::string_view topic) noexcept;

bool Nt4SettingsFromJson(const nlohmann::json& j, Nt4Settings* out,
                         std::string* error = nullptr);

bool MatchRecordingSettingsFromJson(const nlohmann::json& j,
                                    MatchRecordingSettings* out,
                                    std::string* error = nullptr);

// Full configuration serialization, validated import, and atomic persistence.
nlohmann::json ExportJson(const VisionConfig& config);
std::string ExportJsonString(const VisionConfig& config, int indent = 2);

bool ImportJson(const nlohmann::json& j, VisionConfig* out,
                std::string* error = nullptr);
bool ImportJsonString(std::string_view json_text, VisionConfig* out,
                      std::string* error = nullptr);

// Atomically persists config to `path` (write temp file + fsync + rename).
bool SaveToFile(const std::filesystem::path& path, const VisionConfig& config,
                std::string* error = nullptr);
bool LoadFromFile(const std::filesystem::path& path, VisionConfig* out,
                  std::string* error = nullptr);
// Lenient disk load: rejects only unreadable files, invalid JSON syntax, or a
// non-object root. Out-of-range or malformed optional fields (such as controls,
// stream, or an individual invalid calibration entry) are clamped or reset to
// defaults with a diagnostic appended to `*warnings`, while invalid or
// missing camera extrinsics mark `cam.extrinsics = std::nullopt` with a
// warning (refusing pose publication), preserving valid calibrations, NT4
// settings, and sibling cameras.
bool LoadFromFileWithWarnings(const std::filesystem::path& path,
                              VisionConfig* out,
                              std::vector<std::string>* warnings,
                              std::string* error = nullptr);

// Deterministic content hash (FNV-1a 64-bit over canonical JSON) for tracking
// unsaved/dirty state against the last saved snapshot.
uint64_t ConfigContentHash(const VisionConfig& config);
bool IsConfigDirty(const VisionConfig& current, uint64_t saved_hash);

// Default Mac mini / Linux persistent configuration file location.
std::filesystem::path DefaultConfigPath();

}  // namespace vision
