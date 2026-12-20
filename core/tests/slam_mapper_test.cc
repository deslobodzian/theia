#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "core/slam_mapper.hpp"
#include "core/time.hpp"

namespace vision {
namespace {

constexpr int64_t kTestBaseNs = 10'000'000'000LL;
constexpr uint32_t kTestDepthW = 64u;
constexpr uint32_t kTestDepthH = 48u;

uint32_t ReadLeU32(const std::vector<uint8_t>& buf, size_t off) {
  return static_cast<uint32_t>(buf[off + 0]) |
         (static_cast<uint32_t>(buf[off + 1]) << 8) |
         (static_cast<uint32_t>(buf[off + 2]) << 16) |
         (static_cast<uint32_t>(buf[off + 3]) << 24);
}

uint64_t ReadLeU64(const std::vector<uint8_t>& buf, size_t off) {
  uint64_t v = 0;
  for (int i = 0; i < 8; ++i) {
    v |= static_cast<uint64_t>(buf[off + static_cast<size_t>(i)]) << (i * 8);
  }
  return v;
}

float ReadLeF32(const std::vector<uint8_t>& buf, size_t off) {
  const uint32_t bits = ReadLeU32(buf, off);
  float v = 0.0f;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

std::vector<uint8_t> DecodeBase64(std::string_view b64) {
  auto val = [](char c) -> int {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
  };
  std::vector<uint8_t> out;
  out.reserve((b64.size() / 4u) * 3u);
  int acc = 0;
  int bits = -8;
  for (char c : b64) {
    if (c == '=') break;
    const int d = val(c);
    if (d < 0) continue;
    acc = (acc << 6) | d;
    bits += 6;
    if (bits >= 0) {
      out.push_back(static_cast<uint8_t>((acc >> bits) & 0xFF));
      bits -= 8;
    }
  }
  return out;
}

DepthMapResult MakeDepthMap(uint32_t w, uint32_t h, std::string unit,
                            std::vector<float> vals, uint64_t seq = 1u) {
  DepthMapResult d;
  d.valid = true;
  d.stage_id = "depth";
  d.runtime = "stub";
  d.source_sequence_number = seq;
  d.source_capture_time_ns = kTestBaseNs;
  d.width = w;
  d.height = h;
  d.unit = std::move(unit);
  std::vector<float> finite;
  finite.reserve(vals.size());
  for (float v : vals) {
    if (std::isfinite(v)) finite.push_back(v);
  }
  if (!finite.empty()) {
    std::sort(finite.begin(), finite.end());
    d.min_value = finite.front();
    d.max_value = finite.back();
    d.p10_value = finite[static_cast<size_t>(0.10 * (finite.size() - 1))];
    d.p50_value = finite[finite.size() / 2];
    d.p90_value = finite[static_cast<size_t>(0.90 * (finite.size() - 1))];
    d.center_value = vals[static_cast<size_t>(h / 2) * w + (w / 2)];
  }
  d.values = std::make_shared<const std::vector<float>>(std::move(vals));
  return d;
}

Frame MakeSolidRgb(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b) {
  FrameMetadata m;
  m.width = w;
  m.height = h;
  m.stride = w * 3u;
  m.format = PixelFormat::kRgb8;
  std::vector<uint8_t> buf(static_cast<size_t>(w) * h * 3u);
  for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
    buf[i * 3u + 0u] = r;
    buf[i * 3u + 1u] = g;
    buf[i * 3u + 2u] = b;
  }
  return Frame::Owned(m, std::move(buf));
}

struct DecodedCloudPoint {
  float x_m;
  float y_m;
  float z_m;
  uint8_t r;
  uint8_t g;
  uint8_t b;
  uint8_t confidence;
};

struct DecodedCloud {
  uint32_t frame_mode_id{0};
  uint64_t version{0};
  uint32_t point_count{0};
  float voxel_size_m{0.0f};
  float min_z_m{0.0f};
  float max_z_m{0.0f};
  std::vector<DecodedCloudPoint> points;
};

DecodedCloud ParseSlm1(const std::vector<uint8_t>& bin) {
  EXPECT_GE(bin.size(), kSlamCloudHeaderBytes);
  EXPECT_EQ(bin[0], 'S');
  EXPECT_EQ(bin[1], 'L');
  EXPECT_EQ(bin[2], 'M');
  EXPECT_EQ(bin[3], '1');
  DecodedCloud c;
  c.frame_mode_id = ReadLeU32(bin, kSlamCloudOffsetFrameModeId);
  c.version = ReadLeU64(bin, kSlamCloudOffsetVersion);
  c.point_count = ReadLeU32(bin, kSlamCloudOffsetPointCount);
  c.voxel_size_m = ReadLeF32(bin, kSlamCloudOffsetVoxelSizeM);
  c.min_z_m = ReadLeF32(bin, kSlamCloudOffsetMinZM);
  c.max_z_m = ReadLeF32(bin, kSlamCloudOffsetMaxZM);
  EXPECT_EQ(bin.size(),
            kSlamCloudHeaderBytes + c.point_count * kSlamCloudPointBytes);
  c.points.reserve(c.point_count);
  for (uint32_t i = 0; i < c.point_count; ++i) {
    const size_t base = kSlamCloudHeaderBytes + i * kSlamCloudPointBytes;
    c.points.push_back(DecodedCloudPoint{
        .x_m = ReadLeF32(bin, base + kSlamPointOffsetXM),
        .y_m = ReadLeF32(bin, base + kSlamPointOffsetYM),
        .z_m = ReadLeF32(bin, base + kSlamPointOffsetZM),
        .r = bin[base + kSlamPointOffsetR],
        .g = bin[base + kSlamPointOffsetG],
        .b = bin[base + kSlamPointOffsetB],
        .confidence = bin[base + kSlamPointOffsetConfidence],
    });
  }
  return c;
}

// ============================================================================
// 1. Config Validation
// ============================================================================

TEST(SlamMapperTest, ConfigValidationAndJsonPatchFailClosed) {
  SlamMapConfig cfg;
  const nlohmann::json j = cfg.ToJson();
  EXPECT_DOUBLE_EQ(j["grid_resolution_m"].get<double>(), 0.10);
  EXPECT_DOUBLE_EQ(j["voxel_size_m"].get<double>(), 0.05);
  EXPECT_EQ(j["max_voxels"].get<uint32_t>(), 24000u);
  EXPECT_EQ(j["sample_stride_px"].get<int>(), 4);
  EXPECT_DOUBLE_EQ(j["max_depth_edge_grad"].get<double>(), 0.10);
  EXPECT_EQ(j["min_voxel_hits"].get<uint32_t>(), 2u);

  std::string err;
  ASSERT_TRUE(cfg.ApplyJsonPatch(
      {{"grid_resolution_m", 0.20},
       {"voxel_size_m", 0.12},
       {"max_voxels", 5000},
       {"min_obstacle_z_m", 0.15},
       {"max_obstacle_z_m", 2.0},
       {"min_range_m", 0.4},
       {"max_range_m", 8.0},
       {"decay_half_life_s", 12.0},
       {"sample_stride_px", 4},
       {"max_depth_edge_grad", 0.18},
       {"min_voxel_hits", 3},
       {"fallback_depth_scale_m", 3.5}},
      &err))
      << err;
  EXPECT_DOUBLE_EQ(cfg.grid_resolution_m, 0.20);
  EXPECT_EQ(cfg.max_voxels, 5000u);
  EXPECT_EQ(cfg.sample_stride_px, 4);
  EXPECT_DOUBLE_EQ(cfg.max_depth_edge_grad, 0.18);
  EXPECT_EQ(cfg.min_voxel_hits, 3u);

  const SlamMapConfig snapshot = cfg;
  // Reject non-object, out-of-range, and cross-field violations without mutating.
  EXPECT_FALSE(cfg.ApplyJsonPatch(nlohmann::json::array(), &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch({{"grid_resolution_m", 0.01}}, &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch({{"voxel_size_m", 1.0}}, &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch({{"max_voxels", 100}}, &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch({{"max_voxels", 200000}}, &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch({{"sample_stride_px", 0}}, &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch({{"max_depth_edge_grad", -0.05}}, &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch({{"max_depth_edge_grad", 1.5}}, &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch({{"min_voxel_hits", 0}}, &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch({{"min_voxel_hits", 25}}, &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch({{"min_voxel_hits", 2.5}}, &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch({{"decay_half_life_s", -1.0}}, &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch({{"fallback_depth_scale_m", 0.05}}, &err));
  EXPECT_FALSE(cfg.ApplyJsonPatch(
      {{"min_obstacle_z_m", 1.5}, {"max_obstacle_z_m", 1.0}}, &err));
  EXPECT_FALSE(
      cfg.ApplyJsonPatch({{"min_range_m", 4.0}, {"max_range_m", 2.0}}, &err));
  EXPECT_EQ(cfg, snapshot);

  // Constructor also fails closed on invalid invariants (e.g., zero voxel size / NaN).
  SlamMapConfig invalid_cfg;
  invalid_cfg.voxel_size_m = 0.0;
  EXPECT_THROW((void)SlamMapper(invalid_cfg), std::invalid_argument);
  invalid_cfg = SlamMapConfig{};
  invalid_cfg.grid_resolution_m = std::numeric_limits<double>::quiet_NaN();
  EXPECT_THROW((void)SlamMapper(invalid_cfg), std::invalid_argument);
  invalid_cfg = SlamMapConfig{};
  invalid_cfg.min_voxel_hits = 0u;
  EXPECT_THROW((void)SlamMapper(invalid_cfg), std::invalid_argument);
}

// ============================================================================
// 2. Metric Depth & Exact WPILib Field NWU Transform Math
// ============================================================================

TEST(SlamMapperTest, MetricDepthFieldNwuTransformAndRgbColoring) {
  SlamMapConfig cfg;
  cfg.sample_stride_px = 1;
  cfg.voxel_size_m = 0.05;
  cfg.grid_resolution_m = 0.10;
  cfg.decay_half_life_s = 0.0;
  SlamMapper mapper(cfg);

  // Pinhole camera: center pixel (32, 24) maps straight along optical +Z.
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      400.0, 400.0, 32.0, 24.0, static_cast<int>(kTestDepthW),
      static_cast<int>(kTestDepthH));
  // Camera mounted forward +0.25m, right -0.10m, height +0.50m on robot.
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.10, 0.50, 0.0, 0.0, 0.0);
  // Robot at (3.0, 2.0, 0.0) facing +Y (yaw = +90 deg).
  const Pose3d robot_pose =
      Pose3d::FromSE3(MakeFieldRobotPose(3.0, 2.0, 90.0 * kDegToRad, 0.0));

  // Single finite center pixel at Z = 2.0 m (all others NaN so exact point is isolated).
  std::vector<float> vals(kTestDepthW * kTestDepthH,
                          std::numeric_limits<float>::quiet_NaN());
  vals[24u * kTestDepthW + 32u] = 2.0f;

  const Frame color = MakeSolidRgb(kTestDepthW, kTestDepthH, 220, 80, 40);

  SlamDepthInput in;
  in.camera_key = "front";
  in.depth = MakeDepthMap(kTestDepthW, kTestDepthH, "meters", std::move(vals));
  in.color_frame = &color;
  in.camera_model = cam;
  in.calibrated = true;
  in.extrinsics = ext;
  in.robot_pose_field = robot_pose;
  in.now_ns = kTestBaseNs;

  mapper.IntegrateDepth(in);

  const SlamSummary sum = mapper.GetSummary(kTestBaseNs);
  EXPECT_TRUE(sum.active);
  EXPECT_EQ(sum.frame_mode, "field");
  EXPECT_EQ(sum.scale_method, "metric");
  EXPECT_DOUBLE_EQ(sum.scale_confidence, 1.0);
  EXPECT_EQ(sum.integrated_frames, 1u);
  EXPECT_EQ(sum.voxel_count, 1u);
  EXPECT_EQ(sum.occupied_cells, 1u);

  // Expected point:
  //   pixel center (32.5, 24.5) -> ray_cam = (0.5/400, 0.5/400, 1.0)
  //   p_cam = (0.0025, 0.0025, 2.0)
  //   p_robot = (0.25 + 2.0, -0.10 - 0.0025, 0.50 - 0.0025) = (2.25, -0.1025, 0.4975)
  //   Rz(+90 deg) * p_robot + (3.0, 2.0, 0) = (3.1025, 4.25, 0.4975)
  const auto cloud = ParseSlm1(mapper.EncodeCloudBinary(kTestBaseNs));
  EXPECT_EQ(cloud.frame_mode_id, kSlamFrameModeIdField);
  ASSERT_EQ(cloud.point_count, 1u);
  EXPECT_NEAR(cloud.points[0].x_m, 3.1025f, 0.01f);
  EXPECT_NEAR(cloud.points[0].y_m, 4.25f, 0.01f);
  EXPECT_NEAR(cloud.points[0].z_m, 0.4975f, 0.01f);
  EXPECT_EQ(cloud.points[0].r, 220u);
  EXPECT_EQ(cloud.points[0].g, 80u);
  EXPECT_EQ(cloud.points[0].b, 40u);
  EXPECT_GT(cloud.points[0].confidence, 0u);
}

// ============================================================================
// 3. Online Scale Calibration: AprilTag Single-Tag & Multi-Tag Affine Fit
// ============================================================================

TEST(SlamMapperTest, AprilTagScaleCalibrationSingleAndMultiTagInverseDepth) {
  SlamMapConfig cfg;
  cfg.sample_stride_px = 4;
  cfg.decay_half_life_s = 0.0;
  SlamMapper mapper(cfg);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      400.0, 400.0, 32.0, 24.0, static_cast<int>(kTestDepthW),
      static_cast<int>(kTestDepthH));
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.0, 0.0, 0.50, 0.0, 0.0, 0.0);
  const Pose3d robot_pose = Pose3d::FromSE3(MakeFieldRobotPose(1.0, 4.0, 0.0));

  // Part A: Single-tag inverse depth d = 0.5 / Z (true scale = 2.0, shift = 0.0).
  {
    std::vector<float> inv_d(kTestDepthW * kTestDepthH, 0.5f / 2.0f);
    TagDetection tag;
    tag.tag_id = 1;
    tag.valid = true;
    tag.center_px = {32.0, 24.0};
    gpu_apriltags::SE3 T_cam_tag;
    T_cam_tag.t = {0.0, 0.0, 2.0};
    tag.T_cam_tag = T_cam_tag;

    SlamDepthInput in;
    in.camera_key = "cam_single";
    in.depth = MakeDepthMap(kTestDepthW, kTestDepthH, "inverse_depth",
                            std::move(inv_d));
    in.camera_model = cam;
    in.calibrated = true;
    in.extrinsics = ext;
    in.tags = {tag};
    in.robot_pose_field = robot_pose;
    in.now_ns = kTestBaseNs;

    mapper.IntegrateDepth(in);
    const SlamSummary sum = mapper.GetSummary(kTestBaseNs);
    EXPECT_EQ(sum.scale_method, "apriltag");
    EXPECT_NEAR(sum.scale_factor, 2.0, 1e-4);
    EXPECT_NEAR(sum.scale_shift, 0.0, 1e-4);
  }

  // Part B: Multi-tag affine inverse depth d = 0.4 / Z + 0.15 => 1/Z = 2.5*d - 0.375.
  // Left half of image is Z = 1.0 m (d = 0.55); right half is Z = 4.0 m (d = 0.25).
  {
    std::vector<float> inv_d(kTestDepthW * kTestDepthH, 0.0f);
    for (uint32_t y = 0; y < kTestDepthH; ++y) {
      for (uint32_t x = 0; x < kTestDepthW; ++x) {
        inv_d[y * kTestDepthW + x] = (x < kTestDepthW / 2u) ? 0.55f : 0.25f;
      }
    }
    TagDetection t1;
    t1.tag_id = 2;
    t1.valid = true;
    t1.center_px = {16.0, 24.0};
    t1.T_cam_tag = gpu_apriltags::SE3{.t = {-0.04, 0.0, 1.0}};

    TagDetection t2;
    t2.tag_id = 3;
    t2.valid = true;
    t2.center_px = {48.0, 24.0};
    t2.T_cam_tag = gpu_apriltags::SE3{.t = {0.16, 0.0, 4.0}};

    SlamDepthInput in;
    in.camera_key = "cam_multi";
    in.depth = MakeDepthMap(kTestDepthW, kTestDepthH, "inverse_depth",
                            std::move(inv_d));
    in.camera_model = cam;
    in.calibrated = true;
    in.extrinsics = ext;
    in.tags = {t1, t2};
    in.robot_pose_field = robot_pose;
    in.now_ns = kTestBaseNs + kNsPerS;

    mapper.IntegrateDepth(in);
    const SlamSummary sum = mapper.GetSummary(kTestBaseNs + kNsPerS);
    EXPECT_EQ(sum.scale_method, "apriltag");
    EXPECT_NEAR(sum.scale_factor, 2.5, 1e-3);
    EXPECT_NEAR(sum.scale_shift, -0.375, 1e-3);
    EXPECT_GE(sum.scale_confidence, 0.90);
  }
}

// ============================================================================
// 4. Online Scale Calibration: Floor-Plane Anchor (No Tags Visible)
// ============================================================================

TEST(SlamMapperTest, FloorPlaneScaleCalibrationRecoversMetricScaleWithoutTags) {
  SlamMapConfig cfg;
  cfg.sample_stride_px = 2;
  cfg.decay_half_life_s = 0.0;
  SlamMapper mapper(cfg);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      120.0, 120.0, 32.0, 24.0, static_cast<int>(kTestDepthW),
      static_cast<int>(kTestDepthH));
  // Camera at z = 0.60 m pitched down 10 degrees.
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.20, 0.0, 0.60, 0.0, 10.0, 0.0);
  const auto T_robot_cam = ext.ToRobotFromCamera();

  // Populate exact floor depth d = 0.5 / Z_floor (true scale = 2.0), plus
  // inject a foreground obstacle in a small corner of the lower 25% to verify
  // 30-70% trimmed robustness.
  std::vector<float> inv_d(kTestDepthW * kTestDepthH, 0.25f);
  for (uint32_t y = 0; y < kTestDepthH; ++y) {
    for (uint32_t x = 0; x < kTestDepthW; ++x) {
      const auto ray_cam = cam.unproject(x + 0.5, y + 0.5);
      const auto ray_robot = gpu_apriltags::mat3_vec(T_robot_cam.R, ray_cam);
      if (ray_robot[2] < -0.05) {
        const double z_floor = -T_robot_cam.t[2] / ray_robot[2];
        if (z_floor > 0.3 && z_floor < 10.0) {
          inv_d[y * kTestDepthW + x] = static_cast<float>(0.5 / z_floor);
        }
      }
      // Small closer obstacle outlier in bottom-left 10x10 patch.
      if (x < 10u && y >= kTestDepthH - 10u) {
        inv_d[y * kTestDepthW + x] = 2.0f;
      }
    }
  }

  SlamDepthInput in;
  in.camera_key = "front_depth";
  in.depth = MakeDepthMap(kTestDepthW, kTestDepthH, "inverse_depth",
                          std::move(inv_d));
  in.camera_model = cam;
  in.calibrated = true;
  in.extrinsics = ext;
  in.robot_pose_field = Pose3d::FromSE3(MakeFieldRobotPose(2.0, 4.0, 0.0));
  in.now_ns = kTestBaseNs;

  mapper.IntegrateDepth(in);
  const SlamSummary sum = mapper.GetSummary(kTestBaseNs);
  EXPECT_EQ(sum.scale_method, "floor_plane");
  EXPECT_NEAR(sum.scale_factor, 2.0, 0.05);
  EXPECT_NEAR(sum.scale_shift, 0.0, 1e-3);
  EXPECT_GT(sum.scale_confidence, 0.5);
}

// ============================================================================
// 5. 2D Occupancy Raycast (Free/Occupied), Z-Slicing, Decay, and Robot Trail
// ============================================================================

TEST(SlamMapperTest, OccupancyGridRaycastZSlicingDecayAndTrail) {
  SlamMapConfig cfg;
  cfg.grid_resolution_m = 0.20;
  cfg.sample_stride_px = 1;
  cfg.min_obstacle_z_m = 0.15;
  cfg.max_obstacle_z_m = 1.50;
  cfg.decay_half_life_s = 2.0;
  SlamMapper mapper(cfg);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      120.0, 120.0, 32.0, 24.0, static_cast<int>(kTestDepthW),
      static_cast<int>(kTestDepthH));
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.0, 0.0, 0.50, 0.0, 0.0, 0.0);

  // Place robot at cell center (1.10, 4.10) with 0.20 m grid cells:
  //   - Obstacle at (gx=32, gy=24, Z=3.0m) -> world (4.10, 4.0875, 0.4875) in cell (20,20)
  //   - Ceiling at (gx=32, gy=0, Z=6.0m) -> world (7.10, 4.075, ~1.675) > max_obstacle_z_m
  //   - Floor at (gx=56, gy=47, Z=2.4m) -> world (3.50, 3.61, ~0.03) < min_obstacle_z_m
  std::vector<float> vals(kTestDepthW * kTestDepthH,
                          std::numeric_limits<float>::quiet_NaN());
  vals[24u * kTestDepthW + 32u] = 3.0f;  // obstacle at (4.10, 4.0875, 0.4875)
  vals[0u * kTestDepthW + 32u] = 6.0f;   // ceiling at (7.10, 4.075, ~1.675) > max_z
  vals[47u * kTestDepthW + 56u] = 2.4f;  // floor at (3.50, 3.61, ~0.03) < min_z

  SlamDepthInput in;
  in.camera_key = "front";
  in.depth = MakeDepthMap(kTestDepthW, kTestDepthH, "meters", std::move(vals));
  in.camera_model = cam;
  in.calibrated = true;
  in.extrinsics = ext;
  in.robot_pose_field = Pose3d::FromSE3(MakeFieldRobotPose(1.10, 4.10, 0.0));
  in.now_ns = kTestBaseNs;

  mapper.IntegrateDepth(in);
  // Second observation reinforces hit log-odds clearly into occupied band.
  in.now_ns = kTestBaseNs + 50LL * kNsPerMs;
  mapper.IntegrateDepth(in);

  const nlohmann::json grid = mapper.GetGridJson(in.now_ns);
  EXPECT_TRUE(grid["active"].get<bool>());
  EXPECT_EQ(grid["frame_mode"].get<std::string>(), "field");
  const uint32_t gw = grid["width"].get<uint32_t>();
  const uint32_t gh = grid["height"].get<uint32_t>();
  const double ox = grid["origin_x_m"].get<double>();
  const double oy = grid["origin_y_m"].get<double>();
  const double res = grid["resolution_m"].get<double>();
  const auto cells = DecodeBase64(grid["cells_b64"].get<std::string>());
  ASSERT_EQ(cells.size(), static_cast<size_t>(gw) * gh);

  auto cell_at = [&](double x_m, double y_m) -> uint8_t {
    const uint32_t cx = static_cast<uint32_t>(std::floor((x_m - ox) / res));
    const uint32_t cy = static_cast<uint32_t>(std::floor((y_m - oy) / res));
    return cells[static_cast<size_t>(cy) * gw + cx];
  };

  // Hit at (4.10, 4.10) is strongly occupied (>= 165).
  EXPECT_GE(cell_at(4.10, 4.10), 165u);
  // Raycast cells between camera (1.10, 4.10) and hit (4.10, 4.10) are free (1..90).
  const uint8_t mid_cell = cell_at(2.50, 4.10);
  EXPECT_GE(mid_cell, 1u);
  EXPECT_LE(mid_cell, 90u);
  // Floor observation at (3.50, 3.61) marks its endpoint cell free, not occupied.
  const uint8_t floor_cell = cell_at(3.50, 3.61);
  EXPECT_GE(floor_cell, 1u);
  EXPECT_LE(floor_cell, 90u);
  // Behind the wall at (5.50, 4.10) stays unknown (0).
  EXPECT_EQ(cell_at(5.50, 4.10), 0u);
  // Ceiling hit at (7.10, 4.10) above max_obstacle_z_m must NOT mark occupied!
  EXPECT_EQ(cell_at(7.10, 4.10), 0u);

  // Trail spacing: same pose does not add duplicate; moving >= 0.15 m appends.
  EXPECT_EQ(grid["trail"].size(), 1u);
  in.robot_pose_field = Pose3d::FromSE3(MakeFieldRobotPose(1.15, 4.10, 0.0));
  in.now_ns += 50LL * kNsPerMs;
  mapper.IntegrateDepth(in);
  EXPECT_EQ(mapper.GetGridJson(in.now_ns)["trail"].size(), 1u);

  in.robot_pose_field = Pose3d::FromSE3(MakeFieldRobotPose(1.35, 4.10, 0.1));
  in.now_ns += 50LL * kNsPerMs;
  mapper.IntegrateDepth(in);
  EXPECT_EQ(mapper.GetGridJson(in.now_ns)["trail"].size(), 2u);

  // Exponential decay: after 20 s (10 half-lives), obstacle cells & voxels expire.
  const int64_t far_future_ns = in.now_ns + 20LL * kNsPerS;
  const SlamSummary decayed = mapper.GetSummary(far_future_ns);
  EXPECT_EQ(decayed.occupied_cells, 0u);
  EXPECT_EQ(decayed.voxel_count, 0u);
}

// ============================================================================
// 6. Voxel Merging, max_voxels Cap & Oldest Eviction, SLM1 Binary Round-Trip
// ============================================================================

TEST(SlamMapperTest, VoxelCapEvictionAndSlm1BinaryIntegrity) {
  SlamMapConfig cfg;
  cfg.voxel_size_m = 0.04;
  cfg.max_voxels = 500u;
  cfg.sample_stride_px = 1;
  cfg.decay_half_life_s = 0.0;
  SlamMapper mapper(cfg);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      80.0, 80.0, 32.0, 24.0, static_cast<int>(kTestDepthW),
      static_cast<int>(kTestDepthH));
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.0, 0.0, 0.50, 0.0, 0.0, 0.0);

  // Dense 64x48 metric plane at Z = 2.0 m spans > 1000 distinct 4cm voxels.
  SlamDepthInput in;
  in.camera_key = "front";
  in.depth = MakeDepthMap(kTestDepthW, kTestDepthH, "meters",
                          std::vector<float>(kTestDepthW * kTestDepthH, 2.0f));
  in.camera_model = cam;
  in.calibrated = true;
  in.extrinsics = ext;
  in.robot_pose_field = Pose3d::FromSE3(MakeFieldRobotPose(2.0, 4.0, 0.0));
  in.now_ns = kTestBaseNs;

  mapper.IntegrateDepth(in);

  const auto cloud = ParseSlm1(mapper.EncodeCloudBinary(kTestBaseNs));
  EXPECT_EQ(cloud.frame_mode_id, kSlamFrameModeIdField);
  EXPECT_LE(cloud.point_count, 500u);
  EXPECT_GT(cloud.point_count, 100u);
  EXPECT_NEAR(cloud.voxel_size_m, 0.04f, 1e-5f);
  EXPECT_LE(cloud.min_z_m, cloud.max_z_m);
  for (const auto& pt : cloud.points) {
    EXPECT_TRUE(std::isfinite(pt.x_m));
    EXPECT_TRUE(std::isfinite(pt.y_m));
    EXPECT_TRUE(std::isfinite(pt.z_m));
    EXPECT_GE(pt.z_m, cloud.min_z_m - 1e-5f);
    EXPECT_LE(pt.z_m, cloud.max_z_m + 1e-5f);
    EXPECT_GE(pt.confidence, 1u);
  }
}

// ============================================================================
// 7. Local-Camera Fallback Mode & Auto-Clear on Field Transition + Reset
// ============================================================================

TEST(SlamMapperTest, LocalCameraFallbackTransitionClearAndReset) {
  SlamMapConfig cfg;
  cfg.sample_stride_px = 4;
  cfg.decay_half_life_s = 0.0;
  SlamMapper mapper(cfg);

  // 1. Unlocalized + uncalibrated inverse depth -> local_camera mode (8x8m at -1,-4).
  std::vector<float> grad(kTestDepthW * kTestDepthH);
  for (uint32_t y = 0; y < kTestDepthH; ++y) {
    for (uint32_t x = 0; x < kTestDepthW; ++x) {
      grad[y * kTestDepthW + x] =
          0.2f + 0.8f * static_cast<float>(y) / static_cast<float>(kTestDepthH);
    }
  }
  SlamDepthInput local_in;
  local_in.camera_key = "uncal_cam";
  local_in.depth =
      MakeDepthMap(kTestDepthW, kTestDepthH, "inverse_depth", std::move(grad));
  local_in.calibrated = false;
  local_in.now_ns = kTestBaseNs;

  mapper.IntegrateDepth(local_in);
  const nlohmann::json local_grid = mapper.GetGridJson(kTestBaseNs);
  EXPECT_TRUE(local_grid["active"].get<bool>());
  EXPECT_EQ(local_grid["frame_mode"].get<std::string>(), "local_camera");
  EXPECT_EQ(local_grid["scale_method"].get<std::string>(),
            "uncalibrated_relative");
  EXPECT_DOUBLE_EQ(local_grid["origin_x_m"].get<double>(), kLocalSlamGridOriginXM);
  EXPECT_DOUBLE_EQ(local_grid["origin_y_m"].get<double>(), kLocalSlamGridOriginYM);
  EXPECT_GT(local_grid["voxel_count"].get<uint32_t>(), 0u);
  EXPECT_GT(local_grid["occupied_cells"].get<uint32_t>(), 0u);
  const auto local_cloud = ParseSlm1(mapper.EncodeCloudBinary(kTestBaseNs));
  EXPECT_EQ(local_cloud.frame_mode_id, kSlamFrameModeIdLocalCamera);

  // 2. Switch to localized field mode -> must auto-clear local_camera voxels!
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      400.0, 400.0, 32.0, 24.0, static_cast<int>(kTestDepthW),
      static_cast<int>(kTestDepthH));
  std::vector<float> single_pt(kTestDepthW * kTestDepthH,
                               std::numeric_limits<float>::quiet_NaN());
  single_pt[24u * kTestDepthW + 32u] = 2.0f;

  SlamDepthInput field_in;
  field_in.camera_key = "field_cam";
  field_in.depth = MakeDepthMap(kTestDepthW, kTestDepthH, "meters",
                                std::move(single_pt));
  field_in.camera_model = cam;
  field_in.calibrated = true;
  field_in.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.0, 0.0, 0.5, 0.0, 0.0, 0.0);
  field_in.robot_pose_field =
      Pose3d::FromSE3(MakeFieldRobotPose(5.0, 3.0, 0.0));
  field_in.now_ns = kTestBaseNs + kNsPerS;

  mapper.IntegrateDepth(field_in);
  const SlamSummary field_sum = mapper.GetSummary(field_in.now_ns);
  EXPECT_EQ(field_sum.frame_mode, "field");
  // Old local_camera voxels were auto-cleared; only the single new point exists.
  EXPECT_EQ(field_sum.voxel_count, 1u);

  // 3. SetFieldBounds with centered field origin (2026/2027 WPILib convention).
  mapper.SetFieldBounds(16.541, 8.069, -8.2705, -4.0345);
  field_in.robot_pose_field =
      Pose3d::FromSE3(MakeFieldRobotPose(-3.0, -2.0, 0.0));
  field_in.now_ns += kNsPerS;
  mapper.IntegrateDepth(field_in);
  const nlohmann::json centered_grid = mapper.GetGridJson(field_in.now_ns);
  EXPECT_NEAR(centered_grid["origin_x_m"].get<double>(), -8.2705, 1e-4);
  EXPECT_NEAR(centered_grid["origin_y_m"].get<double>(), -4.0345, 1e-4);
  EXPECT_EQ(centered_grid["occupied_cells"].get<uint32_t>(), 1u);

  // 4. Reset clears all state and marks inactive.
  const uint64_t ver_before_reset = field_sum.version;
  mapper.Reset();
  const SlamSummary after_reset = mapper.GetSummary(field_in.now_ns);
  EXPECT_FALSE(after_reset.active);
  EXPECT_EQ(after_reset.frame_mode, "inactive");
  EXPECT_EQ(after_reset.voxel_count, 0u);
  EXPECT_EQ(after_reset.occupied_cells, 0u);
  EXPECT_EQ(after_reset.integrated_frames, 0u);
  EXPECT_GT(after_reset.version, ver_before_reset);
  const auto reset_cloud = ParseSlm1(mapper.EncodeCloudBinary(field_in.now_ns));
  EXPECT_EQ(reset_cloud.frame_mode_id, kSlamFrameModeIdInactive);
  EXPECT_EQ(reset_cloud.point_count, 0u);
}

// ============================================================================
// 8. Concurrent Integrate / Read / Reconfigure TSan Stress Test
// ============================================================================

TEST(SlamMapperTest, ConcurrentIntegrateReadAndConfigIsTsanClean) {
  SlamMapper mapper;
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      200.0, 200.0, 32.0, 24.0, static_cast<int>(kTestDepthW),
      static_cast<int>(kTestDepthH));
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.2, 0.0, 0.5, 0.0, 0.0, 0.0);
  const Frame color = MakeSolidRgb(kTestDepthW, kTestDepthH, 100, 150, 200);

  std::atomic<bool> stop{false};

  std::thread reader_summary([&]() {
    while (!stop.load(std::memory_order_acquire)) {
      const auto s = mapper.GetSummary(kTestBaseNs + kNsPerS);
      EXPECT_TRUE(s.ToJson().is_object());
    }
  });
  std::thread reader_grid([&]() {
    while (!stop.load(std::memory_order_acquire)) {
      const auto g = mapper.GetGridJson(kTestBaseNs + kNsPerS);
      EXPECT_TRUE(g.contains("cells_b64"));
    }
  });
  std::thread reader_cloud([&]() {
    while (!stop.load(std::memory_order_acquire)) {
      const auto bin = mapper.EncodeCloudBinary(kTestBaseNs + kNsPerS);
      const auto decoded = ParseSlm1(bin);
      EXPECT_LE(decoded.point_count, kMaxSlamMaxVoxels);
    }
  });

  for (int i = 0; i < 40; ++i) {
    SlamDepthInput in;
    in.camera_key = "cam0";
    in.depth = MakeDepthMap(
        kTestDepthW, kTestDepthH, "meters",
        std::vector<float>(kTestDepthW * kTestDepthH, 1.5f + 0.02f * i),
        static_cast<uint64_t>(i + 1));
    in.color_frame = &color;
    in.camera_model = cam;
    in.calibrated = true;
    in.extrinsics = ext;
    in.robot_pose_field = Pose3d::FromSE3(
        MakeFieldRobotPose(2.0 + 0.05 * i, 4.0, 0.02 * i));
    in.now_ns = kTestBaseNs + static_cast<int64_t>(i) * 30LL * kNsPerMs;
    mapper.IntegrateDepth(in);

    if (i == 15) {
      std::string err;
      EXPECT_TRUE(mapper.UpdateConfig({{"voxel_size_m", 0.12}}, &err)) << err;
    } else if (i == 25) {
      mapper.Reset();
    }
  }

  stop.store(true, std::memory_order_release);
  reader_summary.join();
  reader_grid.join();
  reader_cloud.join();
}

// ============================================================================
// 9. Round-6 Geometry Fixes: Joint Tag+Floor Affine, Un-Letterbox ROI,
//    Flying-Pixel Edge Filter, Sky/Void Z-Clip & Multi-Hit Suppression
// ============================================================================

TEST(SlamMapperTest, JointCoRangeAprilTagAndFloorPlaneSolvesAffineScaleAndShift) {
  // True affine inverse depth model: 1/Z = a*d + b with a = 1.8, b = -0.35
  // => d = (1/Z + 0.35) / 1.8.
  // Two co-range AprilTags sit at Z = 1.95 m (zero depth spread between tags),
  // while the calibrated floor spans Z in [0.9 m, 3.8 m] in the lower frame.
  // Joint tag+floor MUST recover both a and b != 0, keeping the floor flat
  // within < 5 cm AND matching tag range exactly!
  constexpr double kTrueA = 1.8;
  constexpr double kTrueB = -0.35;
  constexpr double kTagRangeM = 1.95;

  SlamMapConfig cfg;
  cfg.sample_stride_px = 2;
  cfg.voxel_size_m = 0.05;
  cfg.decay_half_life_s = 0.0;
  cfg.min_voxel_hits = 1u;
  SlamMapper mapper(cfg);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      120.0, 120.0, 32.0, 24.0, static_cast<int>(kTestDepthW),
      static_cast<int>(kTestDepthH));
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.20, 0.0, 0.60, 0.0, 10.0, 0.0);
  const auto T_robot_cam = ext.ToRobotFromCamera();
  const Pose3d robot_pose = Pose3d::FromSE3(MakeFieldRobotPose(2.0, 4.0, 0.0));

  std::vector<float> inv_d(kTestDepthW * kTestDepthH, 0.0f);
  const float d_tag = static_cast<float>((1.0 / kTagRangeM - kTrueB) / kTrueA);
  for (uint32_t y = 0; y < kTestDepthH; ++y) {
    for (uint32_t x = 0; x < kTestDepthW; ++x) {
      if (y < kTestDepthH / 2u) {
        // Upper half: flat wall holding co-range AprilTags at 1.95 m.
        inv_d[y * kTestDepthW + x] = d_tag;
      } else {
        const auto ray_cam = cam.unproject(x + 0.5, y + 0.5);
        const auto ray_robot = gpu_apriltags::mat3_vec(T_robot_cam.R, ray_cam);
        if (ray_robot[2] < -0.05) {
          const double z_floor = -T_robot_cam.t[2] / ray_robot[2];
          inv_d[y * kTestDepthW + x] =
              static_cast<float>((1.0 / z_floor - kTrueB) / kTrueA);
        } else {
          inv_d[y * kTestDepthW + x] = d_tag;
        }
      }
    }
  }

  TagDetection t9;
  t9.tag_id = 9;
  t9.valid = true;
  t9.center_px = {22.0, 14.0};
  t9.T_cam_tag = gpu_apriltags::SE3{.t = {-0.15, -0.15, kTagRangeM}};

  TagDetection t10;
  t10.tag_id = 10;
  t10.valid = true;
  t10.center_px = {42.0, 14.0};
  t10.T_cam_tag = gpu_apriltags::SE3{.t = {0.15, -0.15, kTagRangeM}};

  SlamDepthInput in;
  in.camera_key = "front_joint";
  in.depth = MakeDepthMap(kTestDepthW, kTestDepthH, "inverse_depth", inv_d);
  in.camera_model = cam;
  in.calibrated = true;
  in.extrinsics = ext;
  in.tags = {t9, t10};
  in.robot_pose_field = robot_pose;
  in.now_ns = kTestBaseNs;

  mapper.IntegrateDepth(in);
  const SlamSummary sum = mapper.GetSummary(kTestBaseNs);
  EXPECT_EQ(sum.scale_method, "apriltag_floor");
  EXPECT_NEAR(sum.scale_factor, kTrueA, 0.03);
  EXPECT_NEAR(sum.scale_shift, kTrueB, 0.02);
  EXPECT_GE(sum.scale_confidence, 0.90);

  // Verify exact tag range and sub-5 cm floor flatness on emitted cloud.
  const double pred_tag_z = 1.0 / (sum.scale_factor * d_tag + sum.scale_shift);
  EXPECT_NEAR(pred_tag_z, kTagRangeM, 0.02);

  const auto cloud = ParseSlm1(mapper.EncodeCloudBinary(kTestBaseNs));
  ASSERT_GT(cloud.point_count, 20u);
  double floor_z_sq_sum = 0.0;
  size_t floor_pts = 0;
  for (const auto& pt : cloud.points) {
    if (pt.z_m < 0.15f) {
      floor_z_sq_sum += static_cast<double>(pt.z_m) * pt.z_m;
      ++floor_pts;
    }
  }
  ASSERT_GT(floor_pts, 10u);
  const double floor_rms_m =
      std::sqrt(floor_z_sq_sum / static_cast<double>(floor_pts));
  EXPECT_LT(floor_rms_m, 0.05);

  // Part B: Floor-plane alone (no tags) ALSO solves 2-parameter affine (a, b).
  SlamMapper floor_only_mapper(cfg);
  SlamDepthInput floor_in = in;
  floor_in.camera_key = "floor_only_affine";
  floor_in.tags.clear();
  floor_only_mapper.IntegrateDepth(floor_in);
  const SlamSummary fsum = floor_only_mapper.GetSummary(kTestBaseNs);
  EXPECT_EQ(fsum.scale_method, "floor_plane");
  EXPECT_NEAR(fsum.scale_factor, kTrueA, 0.05);
  EXPECT_NEAR(fsum.scale_shift, kTrueB, 0.03);
}

TEST(SlamMapperTest, LetterboxedDepthMapSkipsPaddingAndUnprojectsExactCoords) {
  // 16:9 camera (64x36) letterboxed into 4:3 depth map (64x48):
  //   top 6 rows (0..5) and bottom 6 rows (42..47) are letterbox padding!
  //   valid_roi = [0.0, 0.125, 1.0, 0.75].
  SlamMapConfig cfg;
  cfg.sample_stride_px = 1;
  cfg.voxel_size_m = 0.05;
  cfg.decay_half_life_s = 0.0;
  cfg.max_depth_edge_grad = 0.0;
  cfg.min_voxel_hits = 1u;
  SlamMapper mapper(cfg);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      100.0, 100.0, 32.0, 18.0, 64, 36);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.0, 0.0, 0.50, 0.0, 0.0, 0.0);
  const Pose3d robot_pose = Pose3d::FromSE3(MakeFieldRobotPose(2.0, 4.0, 0.0));

  std::vector<float> vals(kTestDepthW * kTestDepthH,
                          std::numeric_limits<float>::quiet_NaN());
  // Put bogus close points inside top/bottom letterbox padding bars (must be skipped!).
  vals[2u * kTestDepthW + 32u] = 1.0f;
  vals[45u * kTestDepthW + 32u] = 1.0f;
  // Put a single real point at top edge of active ROI: gy = 6 -> dy_norm = 6.5/48
  // -> ny = (6.5/48 - 6/48) / (36/48) = 0.5/36 -> v = 0.5 px!
  // Without un-letterboxing, v would wrongly be (6.5/48)*36 = 4.875 px!
  vals[6u * kTestDepthW + 32u] = 2.0f;

  DepthMapResult depth = MakeDepthMap(kTestDepthW, kTestDepthH, "meters", vals);
  depth.valid_roi_x = 0.0;
  depth.valid_roi_y = 6.0 / 48.0;
  depth.valid_roi_w = 1.0;
  depth.valid_roi_h = 36.0 / 48.0;

  SlamDepthInput in;
  in.camera_key = "wide_16_9";
  in.depth = std::move(depth);
  in.camera_model = cam;
  in.calibrated = true;
  in.extrinsics = ext;
  in.robot_pose_field = robot_pose;
  in.now_ns = kTestBaseNs;

  mapper.IntegrateDepth(in);
  const auto cloud = ParseSlm1(mapper.EncodeCloudBinary(kTestBaseNs));
  // Padding bar points at gy=2 and gy=45 must be skipped -> exactly 1 voxel!
  ASSERT_EQ(cloud.point_count, 1u);
  // Exact expected Z: cam_z (0.50) - ((v - cy) / fy) * Z = 0.50 - ((0.5 - 18) / 100) * 2.0 = 0.85 m.
  // (Broken stretched projection without ROI would give 0.50 - ((4.875 - 18) / 100) * 2.0 = 0.7625 m!)
  EXPECT_NEAR(cloud.points[0].x_m, 4.0f, 0.02f);
  EXPECT_NEAR(cloud.points[0].z_m, 0.85f, 0.015f);
}

TEST(SlamMapperTest, FlyingPixelEdgeFilterRejectsDiscontinuitiesKeepsFlatWalls) {
  SlamMapConfig cfg;
  cfg.sample_stride_px = 1;
  cfg.voxel_size_m = 0.05;
  cfg.decay_half_life_s = 0.0;
  cfg.max_depth_edge_grad = 0.10;
  cfg.min_voxel_hits = 1u;

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      200.0, 200.0, 32.0, 24.0, static_cast<int>(kTestDepthW),
      static_cast<int>(kTestDepthH));
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.0, 0.0, 0.50, 0.0, 0.0, 0.0);
  const Pose3d robot_pose = Pose3d::FromSE3(MakeFieldRobotPose(2.0, 4.0, 0.0));

  // Left half = flat foreground wall at 1.5 m; column 32 = flying-pixel comet
  // tail interpolated at 2.75 m; right half = background wall at 4.0 m.
  std::vector<float> vals(kTestDepthW * kTestDepthH, 4.0f);
  for (uint32_t y = 0; y < kTestDepthH; ++y) {
    for (uint32_t x = 0; x < 32u; ++x) {
      vals[y * kTestDepthW + x] = 1.5f;
    }
    vals[y * kTestDepthW + 32u] = 2.75f;  // flying silhouette pixel!
  }

  SlamDepthInput in;
  in.camera_key = "edge_cam";
  in.depth = MakeDepthMap(kTestDepthW, kTestDepthH, "meters", vals);
  in.camera_model = cam;
  in.calibrated = true;
  in.extrinsics = ext;
  in.robot_pose_field = robot_pose;
  in.now_ns = kTestBaseNs;

  SlamMapper filtered_mapper(cfg);
  filtered_mapper.IntegrateDepth(in);
  const auto filtered_cloud =
      ParseSlm1(filtered_mapper.EncodeCloudBinary(kTestBaseNs));
  ASSERT_GT(filtered_cloud.point_count, 50u);

  // Verify NO flying-pixel voxels exist in the mid-gap X in [4.2 m, 5.3 m]
  // (foreground is at X=3.5 m, background at X=6.0 m, comet tail at X=4.75 m).
  size_t fg_count = 0;
  size_t bg_count = 0;
  size_t flying_count = 0;
  for (const auto& pt : filtered_cloud.points) {
    if (std::abs(pt.x_m - 3.5f) < 0.25f) ++fg_count;
    if (std::abs(pt.x_m - 6.0f) < 0.25f) ++bg_count;
    if (pt.x_m > 4.2f && pt.x_m < 5.3f) ++flying_count;
  }
  EXPECT_GT(fg_count, 20u);
  EXPECT_GT(bg_count, 20u);
  EXPECT_EQ(flying_count, 0u);

  // Disabling the edge filter (max_depth_edge_grad = 0.0) admits the comet tail.
  cfg.max_depth_edge_grad = 0.0;
  SlamMapper unfiltered_mapper(cfg);
  unfiltered_mapper.IntegrateDepth(in);
  const auto unfiltered_cloud =
      ParseSlm1(unfiltered_mapper.EncodeCloudBinary(kTestBaseNs));
  size_t unfiltered_flying = 0;
  for (const auto& pt : unfiltered_cloud.points) {
    if (pt.x_m > 4.2f && pt.x_m < 5.3f) ++unfiltered_flying;
  }
  EXPECT_GT(unfiltered_flying, 0u);
}

TEST(SlamMapperTest, SkyVoidZClippingFieldBoundsAndMultiHitSuppression) {
  SlamMapConfig cfg;
  cfg.sample_stride_px = 1;
  cfg.voxel_size_m = 0.05;
  cfg.max_obstacle_z_m = 1.80;
  cfg.max_depth_edge_grad = 0.0;
  cfg.min_voxel_hits = 2u;
  cfg.decay_half_life_s = 8.0;
  SlamMapper mapper(cfg);
  mapper.SetFieldBounds(16.0, 8.0, 0.0, 0.0);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      100.0, 100.0, 32.0, 24.0, static_cast<int>(kTestDepthW),
      static_cast<int>(kTestDepthH));
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.0, 0.0, 0.50, 0.0, 0.0, 0.0);
  // Robot near east perimeter looking +X so a 4 m point projects outside field.
  const Pose3d robot_pose = Pose3d::FromSE3(MakeFieldRobotPose(14.5, 4.0, 0.0));

  // Frame 1:
  //   - (32, 24) Z=1.5m -> X=16.0 (inside field), Z=0.50m (persistent wall)
  //   - (20, 24) Z=1.5m -> X=16.0, Y=4.18, Z=0.50m (1-frame transient outlier)
  //   - (32, 0)  Z=8.0m -> Z ~ 2.42m > max_obstacle_z_m + 0.45m (ceiling/sky, clipped!)
  //   - (32, 47) Z=3.0m -> Z ~ -0.19m < -0.05m (underground ghost, clipped!)
  //   - (44, 24) Z=4.0m -> X=18.5m > field_max_x + 0.5m (out-of-bounds, clipped!)
  auto make_frame_vals = [&](bool include_transient) {
    std::vector<float> v(kTestDepthW * kTestDepthH,
                         std::numeric_limits<float>::quiet_NaN());
    v[24u * kTestDepthW + 32u] = 1.5f;  // persistent wall
    if (include_transient) {
      v[24u * kTestDepthW + 20u] = 1.5f;  // 1-frame transient
    }
    v[0u * kTestDepthW + 32u] = 8.0f;   // high ceiling (> 2.25m)
    v[47u * kTestDepthW + 32u] = 3.0f;  // underground (< -0.05m)
    v[24u * kTestDepthW + 44u] = 4.0f;  // outside field XY perimeter
    return v;
  };

  SlamDepthInput in;
  in.camera_key = "bounds_cam";
  in.depth = MakeDepthMap(kTestDepthW, kTestDepthH, "meters",
                          make_frame_vals(/*include_transient=*/true), 1u);
  in.camera_model = cam;
  in.calibrated = true;
  in.extrinsics = ext;
  in.robot_pose_field = robot_pose;
  in.now_ns = kTestBaseNs;

  // Frame 1: ceiling, underground, and out-of-field clipped; persistent +
  // transient both emitted so frame 1 is never blank (2 voxels).
  mapper.IntegrateDepth(in);
  const SlamSummary sum1 = mapper.GetSummary(in.now_ns);
  EXPECT_EQ(sum1.voxel_count, 2u);
  const auto cloud1 = ParseSlm1(mapper.EncodeCloudBinary(in.now_ns));
  EXPECT_EQ(cloud1.point_count, 2u);

  // Frame 2 (50 ms later): only persistent wall repeats; transient is absent.
  // Now mode_integrated_frames == 2 >= min_voxel_hits (2), so the 1-frame
  // transient MUST be suppressed and ONLY the 2-hit persistent wall emitted!
  in.depth = MakeDepthMap(kTestDepthW, kTestDepthH, "meters",
                          make_frame_vals(/*include_transient=*/false), 2u);
  in.now_ns = kTestBaseNs + 50LL * kNsPerMs;
  mapper.IntegrateDepth(in);

  const SlamSummary sum2 = mapper.GetSummary(in.now_ns);
  EXPECT_EQ(sum2.voxel_count, 1u);
  const auto cloud2 = ParseSlm1(mapper.EncodeCloudBinary(in.now_ns));
  ASSERT_EQ(cloud2.point_count, 1u);
  EXPECT_NEAR(cloud2.points[0].x_m, 16.0f, 0.05f);
  EXPECT_NEAR(cloud2.points[0].y_m, 4.0f, 0.05f);
  EXPECT_NEAR(cloud2.points[0].z_m, 0.50f, 0.05f);
}

TEST(SlamMapperTest, Wave4OddWidthYuyvExtremeRayCoordsAndOutOfOrderTimestamps) {
  SlamMapConfig cfg;
  cfg.sample_stride_px = 1;
  cfg.voxel_size_m = 0.05;
  cfg.min_voxel_hits = 1u;
  cfg.decay_half_life_s = 0.0;
  SlamMapper mapper(cfg);
  mapper.SetFieldBounds(16.0, 8.0, 0.0, 0.0);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      100.0, 100.0, 16.0, 12.0, 32, 24);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.0, 0.0, 0.50, 0.0, 0.0, 0.0);

  // 1. Odd-width YUYV color frame samples cleanly under ASan with no OOB read.
  FrameMetadata cmeta;
  cmeta.width = 5;
  cmeta.height = 4;
  cmeta.stride = 10;
  cmeta.format = PixelFormat::kYuyv;
  auto color_frame = std::make_shared<Frame>(
      Frame::Owned(cmeta, std::vector<uint8_t>(40, 128u)));

  std::vector<float> vals(32u * 24u, 2.0f);
  SlamDepthInput in;
  in.camera_key = "odd_yuyv_cam";
  in.depth = MakeDepthMap(32u, 24u, "meters", vals, 1u);
  in.color_frame = color_frame.get();
  in.camera_model = cam;
  in.calibrated = true;
  in.extrinsics = ext;
  // Extreme off-field camera pose (-1e6 m) exercises Liang-Barsky ray clipping
  // and voxel coordinate clamping without int overflow or hang.
  in.robot_pose_field =
      Pose3d::FromSE3(MakeFieldRobotPose(-1.0e6, -1.0e6, 0.0));
  in.now_ns = kTestBaseNs + 5LL * kNsPerS;
  mapper.IntegrateDepth(in);

  // 2. Normal in-field frame followed by out-of-order earlier timestamp must
  //    NOT regress `last_update_ns`.
  in.robot_pose_field = Pose3d::FromSE3(MakeFieldRobotPose(2.0, 4.0, 0.0));
  in.now_ns = kTestBaseNs + 10LL * kNsPerS;
  mapper.IntegrateDepth(in);
  const int64_t ts_after_newer = mapper.GetSummary(0).last_update_ns;
  EXPECT_EQ(ts_after_newer, kTestBaseNs + 10LL * kNsPerS);

  in.now_ns = kTestBaseNs + 1LL * kNsPerS;  // earlier out-of-order frame
  mapper.IntegrateDepth(in);
  EXPECT_EQ(mapper.GetSummary(0).last_update_ns, ts_after_newer);
}

}  // namespace
}  // namespace vision
