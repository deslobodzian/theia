#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "gpu_apriltags/camera_model.hpp"

namespace vision {

// Default FRC field dimensions and validation bounds for SLAM mapping (meters).
inline constexpr double kDefaultSlamFieldLengthM = 16.54;
inline constexpr double kDefaultSlamFieldWidthM = 8.21;
inline constexpr double kMinSlamFieldDimensionM = 1.0;
inline constexpr double kMaxSlamFieldDimensionM = 100.0;

// 2D occupancy grid cell resolution defaults and bounds (meters).
inline constexpr double kDefaultSlamGridResolutionM = 0.10;
inline constexpr double kMinSlamGridResolutionM = 0.05;
inline constexpr double kMaxSlamGridResolutionM = 0.50;

// 3D voxel hash map leaf size and capacity bounds.
inline constexpr double kDefaultSlamVoxelSizeM = 0.05;
inline constexpr double kMinSlamVoxelSizeM = 0.04;
inline constexpr double kMaxSlamVoxelSizeM = 0.50;
inline constexpr uint32_t kDefaultSlamMaxVoxels = 24'000u;
inline constexpr uint32_t kMinSlamMaxVoxels = 500u;
inline constexpr uint32_t kMaxSlamMaxVoxels = 100'000u;

// Vertical obstacle slice bounds in NWU +Z up coordinates (meters).
inline constexpr double kDefaultSlamMinObstacleZM = 0.10;
inline constexpr double kMinSlamMinObstacleZM = -0.50;
inline constexpr double kMaxSlamMinObstacleZM = 2.00;
inline constexpr double kDefaultSlamMaxObstacleZM = 1.85;
inline constexpr double kMinSlamMaxObstacleZM = 0.20;
inline constexpr double kMaxSlamMaxObstacleZM = 5.00;

// Sensor depth range gating bounds (meters).
inline constexpr double kDefaultSlamMinRangeM = 0.35;
inline constexpr double kMinSlamMinRangeM = 0.05;
inline constexpr double kMaxSlamMinRangeM = 5.00;
inline constexpr double kDefaultSlamMaxRangeM = 6.50;
inline constexpr double kMinSlamMaxRangeM = 0.50;
inline constexpr double kMaxSlamMaxRangeM = 20.00;

// Exponential decay half-life (seconds; 0 disables decay).
inline constexpr double kDefaultSlamDecayHalfLifeS = 8.0;
inline constexpr double kMinSlamDecayHalfLifeS = 0.0;
inline constexpr double kMaxSlamDecayHalfLifeS = 300.0;

// Depth grid subsampling stride (pixels), flying-pixel edge filter, multi-hit
// transient suppression, and uncalibrated fallback depth scale (m).
inline constexpr int kDefaultSlamSampleStridePx = 4;
inline constexpr int kMinSlamSampleStridePx = 1;
inline constexpr int kMaxSlamSampleStridePx = 32;
inline constexpr double kDefaultSlamMaxDepthEdgeGrad = 0.10;
inline constexpr double kMinSlamMaxDepthEdgeGrad = 0.0;
inline constexpr double kMaxSlamMaxDepthEdgeGrad = 1.0;
inline constexpr uint32_t kDefaultSlamMinVoxelHits = 2u;
inline constexpr uint32_t kMinSlamMinVoxelHits = 1u;
inline constexpr uint32_t kMaxSlamMinVoxelHits = 20u;
inline constexpr double kDefaultSlamFallbackDepthScaleM = 2.5;
inline constexpr double kMinSlamFallbackDepthScaleM = 0.2;
inline constexpr double kMaxSlamFallbackDepthScaleM = 20.0;

// Local-camera fallback grid geometry (8 m x 8 m centered on camera forward).
inline constexpr double kLocalSlamGridLengthM = 8.0;
inline constexpr double kLocalSlamGridWidthM = 8.0;
inline constexpr double kLocalSlamGridOriginXM = -1.0;
inline constexpr double kLocalSlamGridOriginYM = -4.0;

// Robot trajectory trail ring capacity and minimum point spacing.
inline constexpr size_t kSlamMaxTrailPoints = 200u;
inline constexpr double kSlamTrailMinSpacingM = 0.10;

// SLM1 little-endian binary point-cloud wire layout:
//   Header (32 B):
//     [0..3]   magic "SLM1"
//     [4..7]   uint32 frame_mode_id (0=inactive, 1=field, 2=local_camera)
//     [8..15]  uint64 version
//     [16..19] uint32 point_count
//     [20..23] float32 voxel_size_m
//     [24..27] float32 min_z_m
//     [28..31] float32 max_z_m
//   Point record (16 B each):
//     [0..3]   float32 x_m
//     [4..7]   float32 y_m
//     [8..11]  float32 z_m
//     [12]     uint8 r
//     [13]     uint8 g
//     [14]     uint8 b
//     [15]     uint8 confidence
inline constexpr std::array<uint8_t, 4> kSlamCloudMagic = {'S', 'L', 'M', '1'};
inline constexpr size_t kSlamCloudHeaderBytes = 32u;
inline constexpr size_t kSlamCloudPointBytes = 16u;

inline constexpr size_t kSlamCloudOffsetMagic = 0u;
inline constexpr size_t kSlamCloudOffsetFrameModeId = 4u;
inline constexpr size_t kSlamCloudOffsetVersion = 8u;
inline constexpr size_t kSlamCloudOffsetPointCount = 16u;
inline constexpr size_t kSlamCloudOffsetVoxelSizeM = 20u;
inline constexpr size_t kSlamCloudOffsetMinZM = 24u;
inline constexpr size_t kSlamCloudOffsetMaxZM = 28u;

inline constexpr size_t kSlamPointOffsetXM = 0u;
inline constexpr size_t kSlamPointOffsetYM = 4u;
inline constexpr size_t kSlamPointOffsetZM = 8u;
inline constexpr size_t kSlamPointOffsetR = 12u;
inline constexpr size_t kSlamPointOffsetG = 13u;
inline constexpr size_t kSlamPointOffsetB = 14u;
inline constexpr size_t kSlamPointOffsetConfidence = 15u;

inline constexpr uint32_t kSlamFrameModeIdInactive = 0u;
inline constexpr uint32_t kSlamFrameModeIdField = 1u;
inline constexpr uint32_t kSlamFrameModeIdLocalCamera = 2u;

static_assert(kSlamCloudOffsetFrameModeId == 4u);
static_assert(kSlamCloudOffsetVersion == 8u);
static_assert(kSlamCloudOffsetPointCount == 16u);
static_assert(kSlamCloudOffsetVoxelSizeM == 20u);
static_assert(kSlamCloudOffsetMinZM == 24u);
static_assert(kSlamCloudOffsetMaxZM == 28u);
static_assert(kSlamCloudOffsetMaxZM + sizeof(float) == kSlamCloudHeaderBytes);
static_assert(kSlamPointOffsetXM == 0u);
static_assert(kSlamPointOffsetYM == 4u);
static_assert(kSlamPointOffsetZM == 8u);
static_assert(kSlamPointOffsetR == 12u);
static_assert(kSlamPointOffsetG == 13u);
static_assert(kSlamPointOffsetB == 14u);
static_assert(kSlamPointOffsetConfidence == 15u);
static_assert(kSlamPointOffsetConfidence + sizeof(uint8_t) ==
              kSlamCloudPointBytes);

struct SlamMapConfig {
  double field_length_m{kDefaultSlamFieldLengthM};
  double field_width_m{kDefaultSlamFieldWidthM};
  double grid_resolution_m{kDefaultSlamGridResolutionM};
  double voxel_size_m{kDefaultSlamVoxelSizeM};
  uint32_t max_voxels{kDefaultSlamMaxVoxels};
  double min_obstacle_z_m{kDefaultSlamMinObstacleZM};
  double max_obstacle_z_m{kDefaultSlamMaxObstacleZM};
  double min_range_m{kDefaultSlamMinRangeM};
  double max_range_m{kDefaultSlamMaxRangeM};
  double decay_half_life_s{kDefaultSlamDecayHalfLifeS};
  int sample_stride_px{kDefaultSlamSampleStridePx};
  double max_depth_edge_grad{kDefaultSlamMaxDepthEdgeGrad};
  uint32_t min_voxel_hits{kDefaultSlamMinVoxelHits};
  double fallback_depth_scale_m{kDefaultSlamFallbackDepthScaleM};

  bool operator==(const SlamMapConfig&) const = default;
  nlohmann::json ToJson() const;
  bool ApplyJsonPatch(const nlohmann::json& j, std::string* error = nullptr);
};

struct SlamDepthInput {
  std::string camera_key;
  DepthMapResult depth;
  // Optional non-owning color frame for RGB voxel tinting (may be nullptr).
  const Frame* color_frame{nullptr};
  gpu_apriltags::CameraModel camera_model{};
  bool calibrated{false};
  std::optional<CameraExtrinsics> extrinsics{std::nullopt};
  std::vector<TagDetection> tags;
  // Optional robot pose in WPILib field NWU frame at depth capture timestamp.
  std::optional<Pose3d> robot_pose_field{std::nullopt};
  int64_t now_ns{0};
};

struct SlamSummary {
  bool active{false};
  // "inactive" | "field" | "local_camera"
  std::string frame_mode{"inactive"};
  // "metric" | "apriltag" | "apriltag_floor" | "floor_plane" |
  // "uncalibrated_relative"
  std::string scale_method{"uncalibrated_relative"};
  double scale_confidence{0.0};
  double scale_factor{1.0};
  double scale_shift{0.0};
  uint64_t integrated_frames{0};
  uint32_t voxel_count{0};
  uint32_t occupied_cells{0};
  uint64_t version{0};
  int64_t last_update_ns{0};
  SlamMapConfig config{};

  nlohmann::json ToJson() const;
};

// Thread-safe hybrid 2D log-odds occupancy grid + 3D RGB voxel hash mapper
// backed by monocular depth maps with online AprilTag / floor-plane metric
// scale calibration.
class SlamMapper {
 public:
  explicit SlamMapper(SlamMapConfig config = {});
  ~SlamMapper() = default;

  SlamMapper(const SlamMapper&) = delete;
  SlamMapper& operator=(const SlamMapper&) = delete;

  void IntegrateDepth(const SlamDepthInput& input);

  SlamSummary GetSummary(int64_t now_ns) const;
  nlohmann::json GetGridJson(int64_t now_ns) const;
  std::vector<uint8_t> EncodeCloudBinary(int64_t now_ns) const;

  void Reset();
  void SetFieldBounds(double length_m, double width_m,
                      double origin_x_m = 0.0, double origin_y_m = 0.0);
  void SetFieldLayout(const FieldLayout& layout);
  bool UpdateConfig(const nlohmann::json& patch, std::string* error = nullptr);
  SlamMapConfig GetConfig() const;

 private:
  struct VoxelKey {
    int32_t ix{0};
    int32_t iy{0};
    int32_t iz{0};
    bool operator==(const VoxelKey&) const = default;
  };

  struct VoxelKeyHash {
    static constexpr uint64_t kSpatialHashPrimeX = 73856093ULL;
    static constexpr uint64_t kSpatialHashPrimeY = 19349663ULL;
    static constexpr uint64_t kSpatialHashPrimeZ = 83492791ULL;
    static constexpr uint64_t kMurmurFinalizerMul = 0xff51afd7ed558ccdULL;
    static constexpr unsigned kMurmurFinalizerShift = 33u;

    size_t operator()(const VoxelKey& k) const noexcept {
      // Teschner spatial hash + Murmur3 finalizer avalanche.
      uint64_t h = static_cast<uint64_t>(static_cast<uint32_t>(k.ix)) *
                   kSpatialHashPrimeX;
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.iy)) *
           kSpatialHashPrimeY;
      h ^= static_cast<uint64_t>(static_cast<uint32_t>(k.iz)) *
           kSpatialHashPrimeZ;
      h ^= (h >> kMurmurFinalizerShift);
      h *= kMurmurFinalizerMul;
      h ^= (h >> kMurmurFinalizerShift);
      return static_cast<size_t>(h);
    }
  };

  struct VoxelEntry {
    static constexpr float kDefaultChannel = 128.0f;
    float x_m{0.0f};
    float y_m{0.0f};
    float z_m{0.0f};
    float r{kDefaultChannel};
    float g{kDefaultChannel};
    float b{kDefaultChannel};
    float weight{0.0f};
    int64_t last_seen_ns{0};
  };

  struct CameraScaleState {
    std::string unit;
    std::string method{"uncalibrated_relative"};
    double scale{1.0};
    double shift{0.0};
    double confidence{0.0};
    bool has_apriltag_scale{false};
    bool has_floor_scale{false};
    int64_t last_apriltag_ns{0};
  };

  void AllocateGridForModeLocked(const std::string& mode);
  void ClearMapDataLocked();
  void ApplyGridDecayLocked(int64_t now_ns);
  void PruneAndCapVoxelsLocked(int64_t now_ns);
  uint32_t CountOccupiedCellsLocked(float decay_factor) const noexcept;
  float ComputeDecayFactorLocked(int64_t from_ns, int64_t to_ns) const noexcept;
  bool IsVoxelEmittableLocked(const VoxelEntry& v,
                              int64_t eff_now) const noexcept;

  mutable std::mutex mu_;
  SlamMapConfig config_{};
  double field_origin_x_m_{0.0};
  double field_origin_y_m_{0.0};

  // Active map coordinate mode: "inactive", "field", or "local_camera".
  std::string frame_mode_{"inactive"};
  double grid_origin_x_m_{0.0};
  double grid_origin_y_m_{0.0};
  uint32_t grid_width_{0};
  uint32_t grid_height_{0};
  std::vector<float> grid_log_odds_;
  std::vector<uint8_t> grid_observed_;
  std::vector<uint8_t> frame_cell_marks_;
  int64_t last_grid_decay_ns_{0};

  std::unordered_map<VoxelKey, VoxelEntry, VoxelKeyHash> voxels_;
  std::deque<std::array<double, 3>> trail_;
  std::map<std::string, CameraScaleState, std::less<>> camera_scales_;

  // Last reported scale calibration telemetry across cameras.
  std::string last_scale_method_{"uncalibrated_relative"};
  double last_scale_confidence_{0.0};
  double last_scale_factor_{1.0};
  double last_scale_shift_{0.0};

  uint64_t integrated_frames_{0};
  uint64_t mode_integrated_frames_{0};
  uint64_t version_{0};
  uint64_t reset_epoch_{0};
  int64_t last_update_ns_{0};
};

}  // namespace vision
