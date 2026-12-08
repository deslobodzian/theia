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

struct StreamSettings {
  double max_fps{30.0};
  double scale{1.0};
  int quality{80};
  bool enabled{true};

  bool operator==(const StreamSettings&) const = default;
  nlohmann::json ToJson() const;
};

struct CalibrationRecord {
  gpu_apriltags::CameraModel camera_model{};
  double reproj_error_px{0.0};
  double held_out_reproj_error_px{-1.0};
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
  bool enabled{true};
  CameraMode requested_mode{};
  CameraControls controls{};
  DetectorSettings detector{};
  StreamSettings stream{};
  std::optional<CameraExtrinsics> extrinsics{CameraExtrinsics{}};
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
  uint16_t server_port{5810};
  int team_number{0};
  std::string client_name{"vision"};
  std::string table_prefix{"/vision"};
  int reconnect_interval_ms{1000};
  int rtt_sync_interval_ms{2000};
  bool publish_detections_json{false};

  bool operator==(const Nt4Settings&) const = default;
  nlohmann::json ToJson() const;
};

struct VisionConfig {
  uint32_t schema_version{kConfigSchemaVersion};
  bool match_lock{false};
  double disagreement_threshold_m{0.25};
  double disagreement_threshold_deg{8.0};
  std::string field_layout_path;
  Nt4Settings nt4{};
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

// Validates that a CameraModel has physically plausible focal lengths and
// principal point, does not fold inside the image/FOV, and passes unproject +
// reproject round-trip checks. Used by both CalibrationSession and calibration
// JSON importers.
bool ValidateNonFoldingCameraModel(
    const gpu_apriltags::CameraModel& cam,
    const std::vector<std::array<double, 2>>& extra_check_points,
    std::string* error = nullptr);

// Reprojection RMS threshold (px) at or above which a calibration is
// classified as "Poor" and refused for active pose estimation (matching
// QualityLabelFromReprojError and CalibrationSession::Solve).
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

bool Nt4SettingsFromJson(const nlohmann::json& j, Nt4Settings* out,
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
