#pragma once

#include <array>
#include <cstdint>
#include <numbers>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"
#include "gpu_apriltags/tag_families.hpp"

namespace vision {

// Camera mounting transform relative to the robot NWU frame (+X forward, +Y left, +Z up).
// Optical frame is +X right, +Y down, +Z forward.
// Angles follow intrinsic Z-Y'-X'' (Rz(yaw) * Ry(pitch) * Rx(roll)); positive pitch tilts down.
struct CameraExtrinsics {
  double x_m{0.0};
  double y_m{0.0};
  double z_m{0.0};
  double roll_rad{0.0};
  double pitch_rad{0.0};
  double yaw_rad{0.0};

  // Returns T_robot_cam mapping points from camera optical frame into robot NWU frame.
  gpu_apriltags::SE3 ToRobotFromCamera() const noexcept;

  static CameraExtrinsics FromXyzYprDeg(double x, double y, double z,
                                        double yaw_deg, double pitch_deg,
                                        double roll_deg) noexcept;
};

inline constexpr double kMaxExtrinsicsTranslationM = 20.0;

// Official FRC AprilTag size (6.5 in = 0.1651 m, 2024+ FRC game manual).
inline constexpr double kFrcAprilTagSizeM = 0.1651;
// Default WPILib FRC field dimensions (meters).
inline constexpr double kDefaultFieldLengthM = 16.541;
inline constexpr double kDefaultFieldWidthM = 8.069;
// Tolerance (meters) for inferring FieldOriginConvention from tag coordinates
// when a field layout JSON omits an explicit "origin" field.
inline constexpr double kOriginInferEpsM = 1e-6;

// Coordinate-frame origin convention for WPILib AprilTag field layouts.
// - kFieldCenter2027: Official WPILib 2027+ convention (allwpilib PR #9590):
//   origin (0, 0, 0) at field center, +X toward Blue alliance wall,
//   +Y left when facing +X, +Z up; bounds [-L/2, +L/2] x [-W/2, +W/2].
// - kBlueWallLegacy: Pre-2027 WPILib Blue-alliance-wall origin:
//   origin (0, 0, 0) at Blue alliance corner, +X toward Red wall, +Y left,
//   +Z up; bounds [0, L] x [0, W].
enum class FieldOriginConvention {
  kFieldCenter2027,
  kBlueWallLegacy,
};

[[nodiscard]] constexpr std::string_view FieldOriginConventionToString(
    FieldOriginConvention convention) noexcept {
  switch (convention) {
    case FieldOriginConvention::kFieldCenter2027:
      return "field_center";
    case FieldOriginConvention::kBlueWallLegacy:
      return "blue_wall";
  }
  return "field_center";
}

[[nodiscard]] bool ParseFieldOriginConvention(
    std::string_view text, FieldOriginConvention* out) noexcept;

// Optional WPILib `field-image` pixel crop specification aligning a top-down
// field image (pixel origin at top-left) with the physical field bounds.
struct FieldImageSpec {
  std::string path;
  int32_t top_px{0};
  int32_t left_px{0};
  int32_t bottom_px{0};
  int32_t right_px{0};

  [[nodiscard]] bool valid() const noexcept;
};

// Angle conversion factors derived from C++23 std::numbers::pi.
inline constexpr double kDegPerHalfTurn = 180.0;
inline constexpr double kDegToRad = std::numbers::pi / kDegPerHalfTurn;
inline constexpr double kRadToDeg = kDegPerHalfTurn / std::numbers::pi;

// Rotation mapping camera optical frame (+X right, +Y down, +Z forward) to
// WPILib robot NWU frame (+X forward, +Y left, +Z up).
inline constexpr gpu_apriltags::Mat3 kRotationNwuFromOptical = {
    0.0,  0.0, 1.0,
   -1.0,  0.0, 0.0,
    0.0, -1.0, 0.0,
};

[[nodiscard]] bool IsValidExtrinsics(const CameraExtrinsics& e) noexcept;
[[nodiscard]] bool HasValidExtrinsics(
    const std::optional<CameraExtrinsics>& e) noexcept;

// Planar robot pose (WPILib NWU: x forward m, y left m, yaw CCW+ rad).
struct Pose2d {
  double x_m{0.0};
  double y_m{0.0};
  double yaw_rad{0.0};
};

// Full 3D pose in WPILib NWU coordinates (translation m + unit quaternion W,X,Y,Z).
struct Pose3d {
  double x_m{0.0};
  double y_m{0.0};
  double z_m{0.0};
  double qw{1.0};
  double qx{0.0};
  double qy{0.0};
  double qz{0.0};

  static Pose3d FromSE3(const gpu_apriltags::SE3& T) noexcept;
  gpu_apriltags::SE3 ToSE3() const noexcept;
  Pose2d ToPose2d() const noexcept;
};

// Converts a flat-floor (x, y, yaw) robot pose to SE3 T_field_robot.
gpu_apriltags::SE3 MakeFieldRobotPose(double x_m, double y_m,
                                      double yaw_rad,
                                      double z_m = 0.0) noexcept;

// Rotation converting gpu_apriltags tag frame (+X right, +Y down, +Z into tag)
// to WPILib tag frame (+X out of tag face, +Y left looking out, +Z up).
gpu_apriltags::Mat3 WpilibTagFromAprilTagFrame() noexcept;

struct FieldTag {
  int32_t id{-1};
  double tag_size_m{kFrcAprilTagSizeM};
  // WPILib field-frame pose (tag +X out of face, +Z up).
  Pose3d wpi_pose{};
  // Pose in gpu_apriltags tag convention (+X right, +Y down, +Z into tag).
  gpu_apriltags::SE3 T_field_tag_at{};
};

struct FieldLayout {
  std::string name;
  std::string layout_version{"1"};
  double length_m{kDefaultFieldLengthM};
  double width_m{kDefaultFieldWidthM};
  double default_tag_size_m{kFrcAprilTagSizeM};
  FieldOriginConvention origin_convention{
      FieldOriginConvention::kFieldCenter2027};
  std::optional<FieldImageSpec> field_image;
  std::vector<FieldTag> tags;
  gpu_apriltags::TagFieldLayout solver_layout;

  [[nodiscard]] double min_x_m() const noexcept;
  [[nodiscard]] double max_x_m() const noexcept;
  [[nodiscard]] double min_y_m() const noexcept;
  [[nodiscard]] double max_y_m() const noexcept;
  // Returns false for non-finite coordinates, margin, or dimensions; returns
  // true when length_m <= 0 || width_m <= 0 (bounds disabled); otherwise checks
  // [min_x_m() - max(0, margin_m), max_x_m() + max(0, margin_m)] x
  // [min_y_m() - max(0, margin_m), max_y_m() + max(0, margin_m)].
  [[nodiscard]] bool IsPointInsideField(double x_m, double y_m,
                                        double margin_m = 0.0) const noexcept;

  const FieldTag* FindTag(int32_t id) const noexcept;
  // Deterministic 64-char lowercase hex SHA-256 over field dimensions and
  // canonical sorted tags (ID, tag_size_m, 3D position, canonical unit
  // quaternion).
  std::string layout_sha256() const;
  // 16-char lowercase hex prefix of layout_sha256().
  std::string layout_hash_short() const;
};

// Loads a WPILib AprilTag layout JSON (both "field-tags" 2026+ and "tags" schemas).
bool LoadFieldLayoutFromJson(std::string_view json_text,
                             double default_tag_size_m, FieldLayout* out,
                             std::string* error = nullptr);

bool LoadFieldLayoutFromFile(const std::string& path,
                             double default_tag_size_m, FieldLayout* out,
                             std::string* error = nullptr);

// Built-in minimal 4-tag test/demo field wall if no JSON file is supplied.
FieldLayout MakeDefaultDemoFieldLayout(double tag_size_m = kFrcAprilTagSizeM);

// Builds the (total_width x total_width) binary pattern grid for a tag id
// (0 = black, 1 = white) in standard AprilTag coordinates (u=col right, v=row down).
std::vector<uint8_t> BuildAprilTagGrid(const gpu_apriltags::TagFamilySpec& spec,
                                       int32_t tag_id);

// Renders realistic 3D-projected AprilTags from `layout` as seen by `camera` at
// `T_field_robot` * `extrinsics` into a tightly-packed Gray8 image buffer.
// Supports Pinhole, Brown-Conrady, and Kannala-Brandt fisheye distortion models!
struct RenderedTagGroundTruth {
  int32_t tag_id{-1};
  std::array<std::array<double, 2>, 4> corners_px{};
  double range_m{0.0};
};

struct SyntheticRenderOptions {
  uint8_t background_gray{155};
  uint8_t black_level{22};
  uint8_t white_level{238};
  double noise_sigma{0.0};
  uint64_t rng_seed{42};
  double min_range_m{0.35};
  double max_range_m{10.0};
  double min_facing_cos{0.20};
  double min_tag_edge_px{14.0};
  gpu_apriltags::TagFamilyId family{gpu_apriltags::TagFamilyId::Tag36h11};
  // Optional 64-bit visibility mask for AprilTag IDs 1..64: bit (tag_id - 1)
  // is 1 iff tag_id is unobstructed. When set, tags outside 1..64 or with a
  // cleared bit are skipped; std::nullopt renders all tags unconditionally.
  std::optional<uint64_t> visible_tag_mask{std::nullopt};
  // When true, renders a fast 3D perspective FRC field (carpet, zone markings,
  // perimeter alliance/guardrail walls, hubs, trench arches, and tag mounts)
  // behind the AprilTags instead of a flat 2D checkerboard.
  bool render_3d_field{false};
};

std::vector<RenderedTagGroundTruth> ProjectFieldTags(
    const FieldLayout& layout, const gpu_apriltags::CameraModel& camera,
    const CameraExtrinsics& extrinsics,
    const gpu_apriltags::SE3& T_field_robot,
    const SyntheticRenderOptions& opts = {});

std::vector<RenderedTagGroundTruth> RenderFieldTagsGray8(
    const FieldLayout& layout, const gpu_apriltags::CameraModel& camera,
    const CameraExtrinsics& extrinsics,
    const gpu_apriltags::SE3& T_field_robot, std::vector<uint8_t>& gray_out,
    const SyntheticRenderOptions& opts = {});

}  // namespace vision
