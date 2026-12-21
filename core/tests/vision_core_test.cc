#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <limits>
#include <thread>
#include <unistd.h>
#include <vector>

#include "core/backends/apriltag_stage.hpp"
#include "core/backends/color_blob_stage.hpp"
#include "core/backends/gpu_apriltag_backend.hpp"
#include "core/backends/ml_object_stage.hpp"
#include "core/backends/ml_stub_backend.hpp"
#include "core/capture/camera_factory.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "core/ml_backend.hpp"
#include "core/pipeline_stage.hpp"
#include "core/recording.hpp"

namespace vision {
namespace {

TEST(FrameTest, CaptureMidpointAndOverflow) {
  auto mid = CaptureMidpoint(1000000ULL, TimestampKind::kStartOfExposure,
                             400000ULL, 0ULL, 50000ULL);
  ASSERT_TRUE(mid.has_value());
  EXPECT_EQ(*mid, 1150000ULL);

  auto eof = CaptureMidpoint(1000000ULL, TimestampKind::kEndOfFrame, 400000ULL,
                             100000ULL, 50000ULL);
  ASSERT_TRUE(eof.has_value());
  EXPECT_EQ(*eof, 700000ULL);

  auto underflow = CaptureMidpoint(100ULL, TimestampKind::kDelivery, 0ULL, 0ULL,
                                   200ULL);
  EXPECT_FALSE(underflow.has_value());
}

TEST(FrameTest, FormatConversionAndMailbox) {
  // 2x2 YUYV frame
  std::vector<uint8_t> yuyv = {10, 128, 20, 128, 30, 128, 40, 128};
  FrameMetadata meta;
  meta.width = 2;
  meta.height = 2;
  meta.stride = 4;
  meta.format = PixelFormat::kYuyv;
  auto frame = Frame::Owned(meta, yuyv);

  std::vector<uint8_t> gray;
  const uint8_t* ptr = frame.AsGray8(gray);
  ASSERT_NE(ptr, nullptr);
  ASSERT_EQ(gray.size(), 4u);
  EXPECT_EQ(ptr[0], 10);
  EXPECT_EQ(ptr[1], 20);
  EXPECT_EQ(ptr[2], 30);
  EXPECT_EQ(ptr[3], 40);

  FrameMailbox mailbox;
  EXPECT_TRUE(mailbox.Publish(frame));
  EXPECT_TRUE(mailbox.Publish(frame));  // drops previous unconsumed ready frame
  EXPECT_EQ(mailbox.dropped(), 1u);
  const Frame* latest = mailbox.TakeNewest();
  ASSERT_NE(latest, nullptr);
  EXPECT_EQ(latest->width(), 2u);
}

TEST(FieldLayoutTest, Loads2026WeldedAndAndyMark2027FieldCenterAndBounds) {
  FieldLayout welded;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-welded.json",
                                      kFrcAprilTagSizeM, &welded, &err))
      << err;
  EXPECT_EQ(welded.tags.size(), 32u);
  EXPECT_NEAR(welded.length_m, 16.541, 1e-6);
  EXPECT_NEAR(welded.width_m, 8.069, 1e-6);
  EXPECT_EQ(welded.origin_convention, FieldOriginConvention::kFieldCenter2027);
  EXPECT_EQ(FieldOriginConventionToString(welded.origin_convention),
            "field_center");
  EXPECT_NEAR(welded.min_x_m(), -0.5 * 16.541, 1e-9);
  EXPECT_NEAR(welded.max_x_m(), 0.5 * 16.541, 1e-9);
  EXPECT_NEAR(welded.min_y_m(), -0.5 * 8.069, 1e-9);
  EXPECT_NEAR(welded.max_y_m(), 0.5 * 8.069, 1e-9);
  ASSERT_TRUE(welded.field_image.has_value());
  EXPECT_TRUE(welded.field_image->valid());
  EXPECT_EQ(welded.field_image->path, "2026-rebuilt.png");
  EXPECT_EQ(welded.field_image->top_px, 121);
  EXPECT_EQ(welded.field_image->left_px, 254);
  EXPECT_EQ(welded.field_image->bottom_px, 1917);
  EXPECT_EQ(welded.field_image->right_px, 3951);

  const FieldTag* welded_tag1 = welded.FindTag(1);
  const FieldTag* welded_tag15 = welded.FindTag(15);
  const FieldTag* welded_tag31 = welded.FindTag(31);
  ASSERT_NE(welded_tag1, nullptr);
  ASSERT_NE(welded_tag15, nullptr);
  ASSERT_NE(welded_tag31, nullptr);
  EXPECT_LT(welded_tag1->wpi_pose.x_m, 0.0);
  EXPECT_LT(welded_tag1->wpi_pose.y_m, 0.0);
  EXPECT_LT(welded_tag15->wpi_pose.x_m, -8.0);
  EXPECT_GT(welded_tag31->wpi_pose.x_m, 8.0);
  for (const auto& tag : welded.tags) {
    EXPECT_TRUE(welded.IsPointInsideField(tag.wpi_pose.x_m, tag.wpi_pose.y_m))
        << "tag " << tag.id << " outside welded field bounds";
  }

  FieldLayout andymark;
  err.clear();
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-andymark.json",
                                      kFrcAprilTagSizeM, &andymark, &err))
      << err;
  EXPECT_EQ(andymark.tags.size(), 32u);
  EXPECT_NEAR(andymark.length_m, 16.518, 1e-6);
  EXPECT_NEAR(andymark.width_m, 8.043, 1e-6);
  EXPECT_EQ(andymark.origin_convention,
            FieldOriginConvention::kFieldCenter2027);
  ASSERT_TRUE(andymark.field_image.has_value());
  EXPECT_TRUE(andymark.field_image->valid());
  EXPECT_EQ(andymark.field_image->path, "2026-rebuilt.png");
  EXPECT_EQ(andymark.field_image->top_px, 121);
  EXPECT_EQ(andymark.field_image->left_px, 254);
  EXPECT_EQ(andymark.field_image->bottom_px, 1917);
  EXPECT_EQ(andymark.field_image->right_px, 3951);
  EXPECT_NE(andymark.layout_sha256(), welded.layout_sha256());

  const FieldTag* am_tag15 = andymark.FindTag(15);
  const FieldTag* am_tag31 = andymark.FindTag(31);
  ASSERT_NE(am_tag15, nullptr);
  ASSERT_NE(am_tag31, nullptr);
  EXPECT_LT(am_tag15->wpi_pose.x_m, -8.0);
  EXPECT_GT(am_tag31->wpi_pose.x_m, 8.0);
  for (const auto& tag : andymark.tags) {
    EXPECT_TRUE(
        andymark.IsPointInsideField(tag.wpi_pose.x_m, tag.wpi_pose.y_m))
        << "tag " << tag.id << " outside andymark field bounds";
  }

  // IsPointInsideField bounds, margin, non-finite, and disabled-dims checks.
  EXPECT_TRUE(welded.IsPointInsideField(-6.22, -0.06, 0.0));
  EXPECT_TRUE(welded.IsPointInsideField(0.0, 0.0, 0.0));
  EXPECT_FALSE(welded.IsPointInsideField(-8.30, 0.0, 0.0));
  EXPECT_TRUE(welded.IsPointInsideField(-8.30, 0.0, 0.5));
  EXPECT_FALSE(welded.IsPointInsideField(-8.80, 0.0, 0.5));
  EXPECT_FALSE(welded.IsPointInsideField(8.80, 0.0, 0.5));
  EXPECT_FALSE(welded.IsPointInsideField(0.0, -4.60, 0.5));
  EXPECT_FALSE(welded.IsPointInsideField(0.0, 4.60, 0.5));
  EXPECT_FALSE(welded.IsPointInsideField(
      std::numeric_limits<double>::quiet_NaN(), 0.0, 0.5));
  EXPECT_FALSE(welded.IsPointInsideField(
      0.0, std::numeric_limits<double>::infinity(), 0.5));
  EXPECT_FALSE(welded.IsPointInsideField(
      0.0, 0.0, std::numeric_limits<double>::quiet_NaN()));
  // Negative margin is clamped to 0.0 (never shrinks inside exact bounds).
  EXPECT_TRUE(welded.IsPointInsideField(welded.min_x_m(), welded.min_y_m(),
                                        -1.0));

  FieldLayout disabled_bounds = welded;
  disabled_bounds.length_m = 0.0;
  EXPECT_TRUE(disabled_bounds.IsPointInsideField(1000.0, -1000.0, 0.0));
  EXPECT_FALSE(disabled_bounds.IsPointInsideField(
      std::numeric_limits<double>::quiet_NaN(), 0.0, 0.0));
}

TEST(FieldLayoutTest, OriginConventionParsingInferenceAndFieldImageFailClosed) {
  FieldOriginConvention parsed_conv = FieldOriginConvention::kBlueWallLegacy;
  EXPECT_TRUE(ParseFieldOriginConvention("field_center", &parsed_conv));
  EXPECT_EQ(parsed_conv, FieldOriginConvention::kFieldCenter2027);
  EXPECT_TRUE(ParseFieldOriginConvention("blue_wall", &parsed_conv));
  EXPECT_EQ(parsed_conv, FieldOriginConvention::kBlueWallLegacy);
  EXPECT_FALSE(ParseFieldOriginConvention("", &parsed_conv));
  EXPECT_FALSE(ParseFieldOriginConvention("red_wall", &parsed_conv));
  EXPECT_FALSE(ParseFieldOriginConvention("FIELD_CENTER", &parsed_conv));
  EXPECT_FALSE(ParseFieldOriginConvention("field_center", nullptr));

  // Built-in Demo Arena explicitly uses legacy Blue-Wall origin.
  const FieldLayout demo = MakeDefaultDemoFieldLayout(kFrcAprilTagSizeM);
  EXPECT_EQ(demo.origin_convention, FieldOriginConvention::kBlueWallLegacy);
  EXPECT_EQ(FieldOriginConventionToString(demo.origin_convention), "blue_wall");
  EXPECT_DOUBLE_EQ(demo.min_x_m(), 0.0);
  EXPECT_DOUBLE_EQ(demo.max_x_m(), demo.length_m);
  EXPECT_DOUBLE_EQ(demo.min_y_m(), 0.0);
  EXPECT_DOUBLE_EQ(demo.max_y_m(), demo.width_m);
  EXPECT_FALSE(demo.field_image.has_value());

  // Legacy Blue-Wall layout auto-detected when tags exceed half-extents.
  const std::string legacy_blue_wall_json = R"({
    "name": "Legacy Blue Wall",
    "field-dimensions": {"length": 16.541, "width": 8.069},
    "field-tags": [
      {"ID": 1, "pose": {"translation": {"x": 15.0, "y": 5.5, "z": 1.0},
                         "rotation": {"quaternion": {"W": 1.0, "X": 0.0, "Y": 0.0, "Z": 0.0}}}}
    ]
  })";
  FieldLayout out;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromJson(legacy_blue_wall_json, kFrcAprilTagSizeM,
                                      &out, &err))
      << err;
  EXPECT_EQ(out.origin_convention, FieldOriginConvention::kBlueWallLegacy);
  EXPECT_FALSE(out.field_image.has_value());

  // Explicit "origin" overrides tag-based inference in both directions.
  const std::string explicit_center_json = R"({
    "name": "Explicit Center",
    "origin": "field_center",
    "field-dimensions": {"length": 16.541, "width": 8.069},
    "field-tags": [
      {"ID": 1, "pose": {"translation": {"x": 10.0, "y": 5.0, "z": 1.0},
                         "rotation": {"quaternion": {"W": 1.0, "X": 0.0, "Y": 0.0, "Z": 0.0}}}}
    ]
  })";
  ASSERT_TRUE(LoadFieldLayoutFromJson(explicit_center_json, kFrcAprilTagSizeM,
                                      &out, &err))
      << err;
  EXPECT_EQ(out.origin_convention, FieldOriginConvention::kFieldCenter2027);

  const std::string explicit_blue_json = R"({
    "name": "Explicit Blue",
    "origin": "blue_wall",
    "field-dimensions": {"length": 16.541, "width": 8.069},
    "field-tags": [
      {"ID": 1, "pose": {"translation": {"x": 1.0, "y": 1.0, "z": 1.0},
                         "rotation": {"quaternion": {"W": 1.0, "X": 0.0, "Y": 0.0, "Z": 0.0}}}}
    ]
  })";
  ASSERT_TRUE(
      LoadFieldLayoutFromJson(explicit_blue_json, kFrcAprilTagSizeM, &out, &err))
      << err;
  EXPECT_EQ(out.origin_convention, FieldOriginConvention::kBlueWallLegacy);

  // Ambiguous positive-only tags inside [-L/2, L/2] x [-W/2, W/2] default to 2027.
  const std::string positive_center_json = R"({
    "name": "Positive Inside Center",
    "field-dimensions": {"length": 16.541, "width": 8.069},
    "field-tags": [
      {"ID": 1, "pose": {"translation": {"x": 2.0, "y": 1.0, "z": 1.0},
                         "rotation": {"quaternion": {"W": 1.0, "X": 0.0, "Y": 0.0, "Z": 0.0}}}}
    ]
  })";
  ASSERT_TRUE(LoadFieldLayoutFromJson(positive_center_json, kFrcAprilTagSizeM,
                                      &out, &err))
      << err;
  EXPECT_EQ(out.origin_convention, FieldOriginConvention::kFieldCenter2027);

  // Fail-closed on invalid "origin" values.
  const std::vector<std::string> bad_origin_jsons = {
      R"({"origin":"red_wall","field-dimensions":{"length":16.5,"width":8.0},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"origin":"","field-dimensions":{"length":16.5,"width":8.0},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"origin":2027,"field-dimensions":{"length":16.5,"width":8.0},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"origin":null,"field-dimensions":{"length":16.5,"width":8.0},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
  };
  for (const auto& j : bad_origin_jsons) {
    err.clear();
    EXPECT_FALSE(LoadFieldLayoutFromJson(j, kFrcAprilTagSizeM, &out, &err))
        << "Expected rejection for: " << j;
    EXPECT_FALSE(err.empty());
  }

  // Fail-closed on malformed "field-image" payloads.
  const std::vector<std::string> bad_image_jsons = {
      R"({"field-image":"2026-rebuilt.png","field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"field-image":null,"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"field-image":{"path":"","top":10,"left":10,"bottom":20,"right":30},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"field-image":{"top":10,"left":10,"bottom":20,"right":30},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"field-image":{"path":"f.png","top":10,"left":10,"bottom":20},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"field-image":{"path":"f.png","top":10.5,"left":10,"bottom":20,"right":30},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"field-image":{"path":"f.png","top":-1,"left":10,"bottom":20,"right":30},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"field-image":{"path":"f.png","top":10,"left":-1,"bottom":20,"right":30},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"field-image":{"path":"f.png","top":10,"left":30,"bottom":20,"right":30},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"field-image":{"path":"f.png","top":20,"left":10,"bottom":20,"right":30},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
      R"({"field-image":{"path":"f.png","top":25,"left":10,"bottom":20,"right":30},"field-tags":[{"ID":1,"pose":{"translation":{"x":0,"y":0,"z":1},"rotation":{"quaternion":{"W":1,"X":0,"Y":0,"Z":0}}}}]})",
  };
  for (const auto& j : bad_image_jsons) {
    err.clear();
    EXPECT_FALSE(LoadFieldLayoutFromJson(j, kFrcAprilTagSizeM, &out, &err))
        << "Expected rejection for: " << j;
    EXPECT_FALSE(err.empty());
  }
}

TEST(PipelineTest, RenderDetectAndLocalizeEndToEndGpuAndCpu) {
  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_brown_conrady(
      820.0, 820.0, 640.0, 360.0, 1280, 720, -0.08, 0.02, 0.0005, -0.0003);
  const auto extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.05, 0.50, 0.0, -4.0, 0.0);

  const double true_x = 2.6;
  const double true_y = 3.9;
  const double true_yaw = 0.12;
  const auto T_true = MakeFieldRobotPose(true_x, true_y, true_yaw, 0.0);

  std::vector<uint8_t> gray;
  const auto gt_tags =
      RenderFieldTagsGray8(layout, cam_model, extrinsics, T_true, gray);
  ASSERT_GE(gt_tags.size(), 2u);

  FrameMetadata meta;
  meta.camera_id = 0;
  meta.sequence_number = 1;
  meta.capture_time_ns = 123456789LL;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  meta.format = PixelFormat::kGray8;
  Frame frame = Frame::Owned(meta, gray);

  // Test both CPU and auto (Apple Metal GPU on macOS) backends!
  for (const std::string backend_mode : {"cpu", "auto"}) {
    PipelineConfig cfg;
    cfg.camera_name = "front_left";
    cfg.detector.backend = backend_mode;
    cfg.detector.gpu_pipeline_mode =
        gpu_apriltags::PipelineMode::SparseMegakernel;
    cfg.detector.gpu_roi_mode = gpu_apriltags::RoiMode::AutoTileFilter;
    cfg.detector.min_decision_margin = 15.0;
    cfg.camera_model = cam_model;
    cfg.extrinsics = extrinsics;
    cfg.layout = layout;

    VisionPipeline pipeline(cfg);
    // Register a custom object detector hook to verify extensible detections!
    pipeline.AddCustomDetector("demo_gamepiece", [](const Frame&, const uint8_t*) {
      GenericDetection d;
      d.kind = DetectionKind::kObject2D;
      d.id = 7;
      d.label = "coral";
      d.confidence = 0.94;
      d.bbox_px = {100.0, 200.0, 64.0, 64.0};
      return std::vector<GenericDetection>{d};
    });

    const auto res = pipeline.ProcessFrame(frame);
    ASSERT_TRUE(res.success) << backend_mode << ": " << res.error_message;
    EXPECT_GE(res.tags.size(), 2u) << "backend=" << res.backend_name;
    EXPECT_EQ(res.objects.size(), 1u);
    EXPECT_EQ(res.objects[0].label, "coral");

    ASSERT_TRUE(res.pose.valid) << "backend=" << res.backend_name;
    EXPECT_NEAR(res.pose.pose_2d.x_m, true_x, 0.02) << res.backend_name;
    EXPECT_NEAR(res.pose.pose_2d.y_m, true_y, 0.02) << res.backend_name;
    EXPECT_NEAR(res.pose.pose_2d.yaw_rad, true_yaw, 0.02) << res.backend_name;
    EXPECT_GE(res.pose.tag_count, 2u)
        << "backend=" << res.backend_name << " tags=" << res.tags.size()
        << " rejected=" << res.pose.rejected_tag_count
        << " json=" << res.ToJson().dump();
  }
}

TEST(PipelineTest, FisheyeKannalaBrandtPoseRecoveryAndRecording) {
  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto fisheye = gpu_apriltags::CameraModel::make_kannala_brandt(
      520.0, 520.0, 640.0, 360.0, 1280, 720, -0.04, 0.008, -0.001, 0.0002);
  const auto extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.20, 0.0, 0.55, 0.0, 0.0, 0.0);

  const double true_x = 3.1;
  const double true_y = 4.1;
  const double true_yaw = -0.08;
  std::vector<uint8_t> gray;
  const auto gt_tags = RenderFieldTagsGray8(
      layout, fisheye, extrinsics, MakeFieldRobotPose(true_x, true_y, true_yaw),
      gray);
  ASSERT_GE(gt_tags.size(), 2u);

  FrameMetadata meta;
  meta.capture_time_ns = 999000111LL;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  meta.format = PixelFormat::kGray8;
  Frame frame = Frame::Owned(meta, gray);

  PipelineConfig cfg;
  cfg.camera_name = "fisheye_cam";
  cfg.detector.backend = "auto";
  cfg.detector.refine_photometric_interior = true;
  cfg.detector.min_decision_margin = 10.0;
  cfg.camera_model = fisheye;
  cfg.extrinsics = extrinsics;
  cfg.layout = layout;

  VisionPipeline pipeline(cfg);
  const auto res = pipeline.ProcessFrame(frame);
  ASSERT_TRUE(res.success);
  ASSERT_TRUE(res.pose.valid);
  EXPECT_NEAR(res.pose.pose_2d.x_m, true_x, 0.03);
  EXPECT_NEAR(res.pose.pose_2d.y_m, true_y, 0.03);
  EXPECT_NEAR(res.pose.pose_2d.yaw_rad, true_yaw, 0.03);

  // Verify v2 detector-agnostic / fisheye-aware recording round trip
  const char* test_tmpdir = std::getenv("TEST_TMPDIR");
  const std::filesystem::path tmp_base =
      (test_tmpdir && *test_tmpdir != '\0')
          ? std::filesystem::path(test_tmpdir)
          : std::filesystem::temp_directory_path();
  const auto tmp_dir =
      tmp_base / ("vision_core_rec_test_" + std::to_string(::getpid()) + "_" +
                  std::to_string(steady_now_ns()));
  std::filesystem::remove_all(tmp_dir);
  FrameRecorder recorder({.output_dir = tmp_dir});
  ASSERT_TRUE(
      recorder.WriteNow(frame, res, cfg, "sampled", Pose2d{true_x, true_y, true_yaw}));
  auto entries = LoadRecordedFrames(tmp_dir);
  ASSERT_EQ(entries.size(), 1u);
  EXPECT_EQ(entries[0].metadata["format_version"], kRecordingFormatVersion);
  EXPECT_EQ(entries[0].metadata["intrinsics"]["model"], "kannala_brandt");
  std::filesystem::remove_all(tmp_dir);
}

TEST(PipelineTest, RejectsUncalibratedResolutionMismatch) {
  PipelineConfig cfg;
  cfg.camera_model =
      gpu_apriltags::CameraModel::make_pinhole(800.0, 800.0, 640.0, 360.0, 1280, 720);
  cfg.detector.backend = "cpu";
  cfg.enforce_calibrated_size = true;

  VisionPipeline pipeline(cfg);
  FrameMetadata meta;
  meta.width = 640;
  meta.height = 480;
  meta.stride = 640;
  Frame wrong_size = Frame::Owned(meta, std::vector<uint8_t>(640 * 480, 128));
  const auto res = pipeline.ProcessFrame(wrong_size);
  EXPECT_FALSE(res.success);
  EXPECT_EQ(pipeline.frame_size_rejected_count(), 1u);
}

TEST(PipelineTest, ControlAndStatusCallsNeverBlockOnProcessFrame) {
  struct BlockingBackend final : public DetectorBackend {
    std::promise<void> entered_detect;
    std::promise<void> release_detect;
    std::shared_future<void> release_future{release_detect.get_future().share()};
    std::atomic<int> detect_calls{0};
    std::atomic<int> update_calls{0};
    std::atomic<double> last_min_margin{0.0};

    std::string name() const override { return "blocking-mock"; }
    bool is_gpu() const override { return false; }
    BackendDetectionOutput Detect(const uint8_t*, uint32_t, uint32_t, uint32_t,
                                  const gpu_apriltags::CameraModel&) override {
      if (detect_calls.fetch_add(1) == 0) {
        entered_detect.set_value();
        release_future.wait();
      }
      return {};
    }
    void UpdateSettings(const DetectorSettings& s) override {
      last_min_margin.store(s.min_decision_margin);
      update_calls.fetch_add(1);
    }
  };

  auto backend = std::make_shared<BlockingBackend>();
  PipelineConfig cfg;
  cfg.camera_model = gpu_apriltags::CameraModel::make_pinhole(
      800.0, 800.0, 640.0, 360.0, 640, 480);
  cfg.calibrated = true;
  VisionPipeline pipeline(cfg, backend);

  FrameMetadata meta;
  meta.width = 640;
  meta.height = 480;
  meta.stride = 640;
  meta.format = PixelFormat::kGray8;
  Frame frame = Frame::Owned(meta, std::vector<uint8_t>(640 * 480, 128));

  auto entered_future = backend->entered_detect.get_future();
  std::thread worker([&]() { (void)pipeline.ProcessFrame(frame); });
  entered_future.wait();

  // While ProcessFrame() is blocked inside Detect(), every status read and
  // control mutation must complete immediately without blocking or deadlocking.
  EXPECT_EQ(pipeline.ActiveBackendName(), "blocking-mock");
  EXPECT_EQ(pipeline.GetConfigSnapshot().camera_model.width, 640);

  DetectorSettings updated_det = cfg.detector;
  updated_det.min_decision_margin = 42.0;
  pipeline.UpdateDetectorSettings(updated_det);
  pipeline.UpdateCalibration(cfg.camera_model, false);
  pipeline.UpdateExtrinsics(
      CameraExtrinsics::FromXyzYprDeg(0.1, 0.2, 0.3, 0.0, 0.0, 0.0));
  pipeline.UpdateFieldLayout(MakeDefaultDemoFieldLayout(0.1651));

  EXPECT_DOUBLE_EQ(pipeline.GetConfigSnapshot().detector.min_decision_margin,
                   42.0);
  EXPECT_FALSE(pipeline.GetConfigSnapshot().calibrated);

  // Release first ProcessFrame and confirm deferred detector settings apply on
  // the next frame.
  backend->release_detect.set_value();
  worker.join();
  EXPECT_EQ(backend->update_calls.load(), 0);

  (void)pipeline.ProcessFrame(frame);
  EXPECT_EQ(backend->update_calls.load(), 1);
  EXPECT_DOUBLE_EQ(backend->last_min_margin.load(), 42.0);
}

TEST(FieldLayoutTest, RenderFieldTagsRespectsVisibleTagMask) {
  auto layout = MakeDefaultDemoFieldLayout(0.1651);
  // Add edge-case tags: ID 0 (below 1..64), ID 64 (highest valid mask bit 63),
  // and ID 65 (above 1..64), all placed on the front wall facing the camera.
  const auto R_wpi_at = WpilibTagFromAprilTagFrame();
  auto add_front_tag = [&](int32_t id, double y_m, double z_m) {
    const gpu_apriltags::SE3 T_field_wpi =
        MakeFieldRobotPose(6.0, y_m, 3.14159265358979323846, z_m);
    FieldTag ft;
    ft.id = id;
    ft.tag_size_m = 0.1651;
    ft.wpi_pose = Pose3d::FromSE3(T_field_wpi);
    ft.T_field_tag_at.R = gpu_apriltags::mat3_mul(T_field_wpi.R, R_wpi_at);
    ft.T_field_tag_at.t = T_field_wpi.t;
    layout.tags.push_back(ft);
    layout.solver_layout.add_tag(id, ft.T_field_tag_at, ft.tag_size_m);
  };
  add_front_tag(0, 3.25, 0.55);
  add_front_tag(64, 4.00, 0.55);
  add_front_tag(65, 4.75, 0.55);

  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  const auto extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.50, 0.0, -4.0, 0.0);
  const auto T_true = MakeFieldRobotPose(2.6, 4.0, 0.0, 0.0);

  auto rendered_ids = [](const std::vector<RenderedTagGroundTruth>& tags) {
    std::vector<int32_t> ids;
    ids.reserve(tags.size());
    for (const auto& t : tags) ids.push_back(t.tag_id);
    std::sort(ids.begin(), ids.end());
    return ids;
  };

  PipelineConfig pcfg;
  pcfg.camera_name = "mask_test";
  pcfg.detector.backend = "cpu";
  pcfg.detector.min_decision_margin = 15.0;
  pcfg.camera_model = cam_model;
  pcfg.extrinsics = extrinsics;
  pcfg.layout = layout;
  VisionPipeline pipeline(pcfg);

  auto detect_ids = [&](const std::vector<uint8_t>& gray) {
    FrameMetadata meta;
    meta.width = 1280;
    meta.height = 720;
    meta.stride = 1280;
    meta.format = PixelFormat::kGray8;
    const auto res = pipeline.ProcessFrame(
        Frame::Borrowed(meta, gray.data(), gray.size()));
    EXPECT_TRUE(res.success);
    std::vector<int32_t> ids;
    for (const auto& td : res.tags) {
      if (td.valid) ids.push_back(td.tag_id);
    }
    std::sort(ids.begin(), ids.end());
    return ids;
  };

  // 1. std::nullopt renders every geometrically visible tag (including 0 & 65).
  std::vector<uint8_t> gray_all;
  SyntheticRenderOptions opts_all;
  ASSERT_FALSE(opts_all.visible_tag_mask.has_value());
  const auto gt_all = RenderFieldTagsGray8(layout, cam_model, extrinsics,
                                           T_true, gray_all, opts_all);
  const std::vector<int32_t> expected_all = {0, 1, 2, 3, 64, 65};
  EXPECT_EQ(rendered_ids(gt_all), expected_all);
  EXPECT_EQ(detect_ids(gray_all), expected_all);

  // 2. Mask allowing only tags 1, 3, and 64 hides tag 2 plus out-of-range
  //    IDs 0 and 65 both in returned ground truth and in rendered pixels.
  std::vector<uint8_t> gray_masked;
  SyntheticRenderOptions opts_masked;
  opts_masked.visible_tag_mask = (1ULL << 0) | (1ULL << 2) | (1ULL << 63);
  const auto gt_masked = RenderFieldTagsGray8(layout, cam_model, extrinsics,
                                              T_true, gray_masked, opts_masked);
  const std::vector<int32_t> expected_masked = {1, 3, 64};
  EXPECT_EQ(rendered_ids(gt_masked), expected_masked);
  EXPECT_EQ(detect_ids(gray_masked), expected_masked);

  // 3. All-zero mask hides every tag cleanly.
  std::vector<uint8_t> gray_none;
  SyntheticRenderOptions opts_none;
  opts_none.visible_tag_mask = 0ULL;
  const auto gt_none = RenderFieldTagsGray8(layout, cam_model, extrinsics,
                                            T_true, gray_none, opts_none);
  EXPECT_TRUE(gt_none.empty());
  EXPECT_TRUE(detect_ids(gray_none).empty());
}

TEST(PipelineTest, DefaultsUseDenseAutoTileAndValidModes) {
  DetectorSettings defaults;
  EXPECT_EQ(defaults.backend, "auto");
  EXPECT_EQ(defaults.gpu_pipeline_mode,
            gpu_apriltags::PipelineMode::DenseAprilTag3);
  EXPECT_EQ(defaults.gpu_roi_mode, gpu_apriltags::RoiMode::AutoTileFilter);

  PipelineConfig cfg;
  cfg.camera_model = gpu_apriltags::CameraModel::make_pinhole(
      800.0, 800.0, 640.0, 360.0, 1280, 720);
  VisionPipeline pipe(cfg);
  for (const char* mode : {"auto", "metal", "dense", "sparse", "esm", "cpu"}) {
    DetectorSettings s = defaults;
    s.backend = mode;
    pipe.UpdateDetectorSettings(s);
    EXPECT_FALSE(pipe.ActiveBackendName().empty());
  }
}

TEST(PipelineTest, GpuBackendExceptionFallsBackCleanlyToCpu) {
  struct ThrowingGpuBackend final : public DetectorBackend {
    bool throw_on_update{false};
    std::string name() const override { return "gpu-metal-dense"; }
    bool is_gpu() const override { return true; }
    BackendDetectionOutput Detect(const uint8_t*, uint32_t, uint32_t, uint32_t,
                                  const gpu_apriltags::CameraModel&) override {
      throw std::runtime_error("simulated Metal command buffer failure");
    }
    void UpdateSettings(const DetectorSettings&) override {
      if (throw_on_update) {
        throw std::runtime_error("simulated Metal shader compile failure");
      }
    }
  };

  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.50, 0.0, -4.0, 0.0);
  const auto T_true = MakeFieldRobotPose(2.6, 4.0, 0.1, 0.0);
  std::vector<uint8_t> gray;
  ASSERT_GE(RenderFieldTagsGray8(layout, cam, ext, T_true, gray).size(), 2u);

  FrameMetadata meta;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  meta.capture_time_ns = 1'000'000'000LL;
  Frame frame = Frame::Owned(meta, gray);

  // 1. Exception during Detect() falls back to CPU and completes the frame.
  {
    PipelineConfig cfg;
    cfg.camera_model = cam;
    cfg.extrinsics = ext;
    cfg.layout = layout;
    cfg.detector.min_decision_margin = 15.0;
    VisionPipeline pipe(cfg, std::make_shared<ThrowingGpuBackend>());
    const auto res = pipe.ProcessFrame(frame);
    ASSERT_TRUE(res.success) << res.error_message;
    EXPECT_EQ(res.backend_name, "cpu-apriltag-fallback");
    EXPECT_EQ(pipe.ActiveBackendName(), "cpu-apriltag-fallback");
    EXPECT_TRUE(res.pose.valid);
    EXPECT_NEAR(res.pose.pose_2d.x_m, 2.6, 0.03);
  }

  // 2. Exception during UpdateSettings() falls back to CPU cleanly.
  {
    auto gpu_mock = std::make_shared<ThrowingGpuBackend>();
    gpu_mock->throw_on_update = true;
    PipelineConfig cfg;
    cfg.camera_model = cam;
    cfg.extrinsics = ext;
    cfg.layout = layout;
    cfg.detector.min_decision_margin = 15.0;
    VisionPipeline pipe(cfg, gpu_mock);
    DetectorSettings s = cfg.detector;
    s.min_decision_margin = 20.0;
    pipe.UpdateDetectorSettings(s);
    const auto res = pipe.ProcessFrame(frame);
    ASSERT_TRUE(res.success) << res.error_message;
    EXPECT_EQ(res.backend_name, "cpu-apriltag-fallback");
    EXPECT_TRUE(res.pose.valid);
  }
}

TEST(PipelineTest, UpsideDownRoll180EndToEndPoseAndPositionInvariance) {
  const auto cam = gpu_apriltags::CameraModel::make_brown_conrady(
      820.0, 820.0, 640.0, 360.0, 1280, 720, -0.08, 0.02, 0.0004, -0.0003);
  const auto ext_inverted =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.05, 0.50, 0.0, -4.0, 180.0);

  auto run_at_shift = [&](double sx, double sy) {
    FieldLayout layout = MakeDefaultDemoFieldLayout(0.1651);
    const auto R_wpi_at = WpilibTagFromAprilTagFrame();
    for (auto& ft : layout.tags) {
      ft.wpi_pose.x_m += sx;
      ft.wpi_pose.y_m += sy;
      ft.T_field_tag_at.t[0] += sx;
      ft.T_field_tag_at.t[1] += sy;
      (void)R_wpi_at;
    }
    layout.solver_layout.clear();
    for (const auto& ft : layout.tags) {
      layout.solver_layout.add_tag(ft.id, ft.T_field_tag_at, ft.tag_size_m);
    }
    layout.length_m = 200.0;
    layout.width_m = 200.0;

    const double true_x = 2.6 + sx;
    const double true_y = 3.9 + sy;
    const double true_yaw = 0.14;
    const auto T_true = MakeFieldRobotPose(true_x, true_y, true_yaw, 0.0);

    std::vector<uint8_t> gray;
    const auto gt = RenderFieldTagsGray8(layout, cam, ext_inverted, T_true, gray);
    EXPECT_GE(gt.size(), 2u);

    PipelineConfig cfg;
    cfg.detector.backend = "cpu";
    cfg.detector.min_decision_margin = 15.0;
    cfg.camera_model = cam;
    cfg.extrinsics = ext_inverted;
    cfg.layout = layout;
    VisionPipeline pipe(cfg);

    FrameMetadata meta;
    meta.width = 1280;
    meta.height = 720;
    meta.stride = 1280;
    meta.capture_time_ns = 2'000'000'000LL;
    const auto res = pipe.ProcessFrame(Frame::Owned(meta, gray));
    EXPECT_TRUE(res.success);
    EXPECT_TRUE(res.pose.valid);
    EXPECT_NEAR(res.pose.pose_2d.x_m, true_x, 0.03);
    EXPECT_NEAR(res.pose.pose_2d.y_m, true_y, 0.03);
    EXPECT_NEAR(res.pose.pose_2d.yaw_rad, true_yaw, 0.03);
    return res;
  };

  const auto r_near = run_at_shift(0.0, 0.0);
  const auto r_far = run_at_shift(80.0, 40.0);
  EXPECT_NEAR(r_near.pose.x_std_m, r_far.pose.x_std_m, 1e-4);
  EXPECT_NEAR(r_near.pose.y_std_m, r_far.pose.y_std_m, 1e-4);
  EXPECT_NEAR(r_near.pose.yaw_std_rad, r_far.pose.yaw_std_rad, 1e-4);
}

TEST(PipelineTest, CaptureMidpointAndLatencyOffsetInProcessFrame) {
  PipelineConfig cfg;
  cfg.detector.backend = "cpu";
  cfg.camera_model = gpu_apriltags::CameraModel::make_pinhole(
      800.0, 800.0, 640.0, 360.0, 640, 480);
  cfg.correct_capture_midpoint = true;
  cfg.latency_offset_ms = 2.0;

  FrameMetadata meta;
  meta.width = 640;
  meta.height = 480;
  meta.stride = 640;
  meta.capture_time_ns = 100'000'000LL;
  meta.timestamp_kind = TimestampKind::kStartOfExposure;
  meta.exposure_ns = 6'000'000ULL;
  Frame frame = Frame::Owned(meta, std::vector<uint8_t>(640 * 480, 128));

  {
    VisionPipeline pipe(cfg);
    const auto res = pipe.ProcessFrame(frame);
    ASSERT_TRUE(res.success);
    // +6ms/2 (+3ms) - 2ms latency_offset = +1ms -> 101'000'000 ns
    EXPECT_EQ(res.capture_time_ns, 101'000'000LL);
    EXPECT_EQ(res.pose.timestamp_ns, 101'000'000LL);
  }

  {
    cfg.correct_capture_midpoint = true;
    FrameMetadata eof_meta = meta;
    eof_meta.timestamp_kind = TimestampKind::kEndOfFrame;
    eof_meta.readout_ns = 4'000'000ULL;
    Frame eof_frame =
        Frame::Owned(eof_meta, std::vector<uint8_t>(640 * 480, 128));
    VisionPipeline pipe(cfg);
    const auto res = pipe.ProcessFrame(eof_frame);
    ASSERT_TRUE(res.success);
    // -4ms/2 (-2ms readout center) - 6ms/2 (-3ms) - 2ms latency_offset = -7ms
    EXPECT_EQ(res.capture_time_ns, 93'000'000LL);
    EXPECT_EQ(res.pose.timestamp_ns, 93'000'000LL);
  }

  {
    cfg.correct_capture_midpoint = false;
    VisionPipeline pipe(cfg);
    const auto res = pipe.ProcessFrame(frame);
    ASSERT_TRUE(res.success);
    EXPECT_EQ(res.capture_time_ns, 100'000'000LL);
    EXPECT_EQ(res.pose.timestamp_ns, 100'000'000LL);
  }
}

TEST(PipelineStageTest, ColorBlobStageDetectsHsvRedWrapRgbAndLuma) {
  // 160x120 RGB8 frame with:
  //   - A 30x20 orange rectangle at (20, 30) (HSV H~25, S~255, V~255)
  //   - A 20x20 red rectangle at (100, 50) (HSV H=0 / 355 wrap-around)
  //   - A tiny 2x2 orange speck at (5, 5) below min_area_px
  const uint32_t w = 160;
  const uint32_t h = 120;
  std::vector<uint8_t> rgb(static_cast<size_t>(w) * h * 3, 20);
  auto paint_rect = [&](uint32_t rx, uint32_t ry, uint32_t rw, uint32_t rh,
                        uint8_t r, uint8_t g, uint8_t b) {
    for (uint32_t y = ry; y < ry + rh; ++y) {
      for (uint32_t x = rx; x < rx + rw; ++x) {
        const size_t idx = (static_cast<size_t>(y) * w + x) * 3;
        rgb[idx + 0] = r;
        rgb[idx + 1] = g;
        rgb[idx + 2] = b;
      }
    }
  };
  paint_rect(20, 30, 30, 20, 255, 110, 0);
  paint_rect(5, 5, 2, 2, 255, 110, 0);
  paint_rect(100, 50, 20, 20, 250, 10, 20);

  FrameMetadata meta;
  meta.width = w;
  meta.height = h;
  meta.stride = w * 3;
  meta.format = PixelFormat::kRgb8;
  meta.capture_time_ns = 1'000'000LL;
  Frame frame = Frame::Owned(meta, std::move(rgb));

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      400.0, 400.0, 80.0, 60.0, 160, 120);
  const CameraExtrinsics ext{};
  const FieldLayout layout{};
  std::vector<uint8_t> gray_scratch;
  const uint8_t* gray = frame.AsGray8(gray_scratch);
  StageContext ctx{
      .frame = frame,
      .gray8 = gray,
      .gray_stride = w,
      .camera_model = cam,
      .extrinsics = ext,
      .layout = layout,
      .calibrated = false,
      .effective_capture_ns = 1'000'000LL,
  };

  // Orange HSV stage filters out the 2x2 speck and finds the 30x20 blob.
  ColorBlobStage orange_stage("orange_note");
  orange_stage.Configure({
      {"label", "note"},
      {"class_id", 2},
      {"color_space", "hsv"},
      {"h_min", 15.0},
      {"h_max", 40.0},
      {"s_min", 180},
      {"v_min", 150},
      {"min_area_px", 100},
  });
  FrameResult res;
  orange_stage.Process(ctx, res);
  ASSERT_EQ(res.objects.size(), 1u);
  const auto& det = res.objects[0];
  EXPECT_EQ(det.kind, DetectionKind::kColorBlob);
  EXPECT_EQ(det.id, 2);
  EXPECT_EQ(det.label, "note");
  EXPECT_DOUBLE_EQ(det.bbox_px[0], 20.0);
  EXPECT_DOUBLE_EQ(det.bbox_px[1], 30.0);
  EXPECT_DOUBLE_EQ(det.bbox_px[2], 30.0);
  EXPECT_DOUBLE_EQ(det.bbox_px[3], 20.0);
  EXPECT_NEAR(det.bbox_norm[0], 20.0 / 160.0, 1e-6);
  EXPECT_NEAR(det.bbox_norm[1], 30.0 / 120.0, 1e-6);
  EXPECT_NEAR(det.bbox_norm[2], 30.0 / 160.0, 1e-6);
  EXPECT_NEAR(det.bbox_norm[3], 20.0 / 120.0, 1e-6);
  EXPECT_DOUBLE_EQ(det.metrics.at("area_px"), 600.0);
  EXPECT_NEAR(det.confidence, 1.0, 1e-6);
  ASSERT_EQ(det.points_px.size(), 1u);
  EXPECT_NEAR(det.points_px[0][0], 35.0, 1e-6);
  EXPECT_NEAR(det.points_px[0][1], 40.0, 1e-6);

  // Red HSV wrap-around stage (h_min > h_max).
  ColorBlobStage red_stage("red_target");
  red_stage.Configure({
      {"label", "red_zone"},
      {"color_space", "hsv"},
      {"h_min", 340.0},
      {"h_max", 15.0},
      {"s_min", 150},
      {"v_min", 150},
      {"min_area_px", 100},
  });
  FrameResult red_res;
  red_stage.Process(ctx, red_res);
  ASSERT_EQ(red_res.objects.size(), 1u);
  EXPECT_EQ(red_res.objects[0].label, "red_zone");
  EXPECT_DOUBLE_EQ(red_res.objects[0].bbox_px[0], 100.0);
  EXPECT_DOUBLE_EQ(red_res.objects[0].bbox_px[1], 50.0);

  // Luma stage on Gray8 frame.
  FrameMetadata gmeta = meta;
  gmeta.format = PixelFormat::kGray8;
  gmeta.stride = w;
  std::vector<uint8_t> gpx(w * h, 10);
  for (uint32_t y = 10; y < 30; ++y) {
    for (uint32_t x = 40; x < 70; ++x) {
      gpx[y * w + x] = 240;
    }
  }
  Frame gframe = Frame::Owned(gmeta, std::move(gpx));
  StageContext gctx{
      .frame = gframe,
      .gray8 = gframe.data(),
      .gray_stride = w,
      .camera_model = cam,
      .extrinsics = ext,
      .layout = layout,
      .calibrated = false,
      .effective_capture_ns = 1'000'000LL,
  };
  ColorBlobStage luma_stage("bright");
  luma_stage.Configure({
      {"label", "retroreflective"},
      {"color_space", "luma"},
      {"luma_min", 200},
      {"min_area_px", 100},
  });
  FrameResult lres;
  luma_stage.Process(gctx, lres);
  ASSERT_EQ(lres.objects.size(), 1u);
  EXPECT_EQ(lres.objects[0].label, "retroreflective");
  EXPECT_DOUBLE_EQ(lres.objects[0].metrics.at("area_px"), 600.0);
}

TEST(PipelineStageTest, MlBackendRegistryStubAndMlObjectStage) {
  // Unregistered runtime fails closed with nullptr.
  EXPECT_EQ(CreateMlBackend("nonexistent_ml_runtime"), nullptr);

  // Stub backend creates cleanly and filters by confidence_threshold.
  auto stub = CreateMlBackend("stub");
  ASSERT_NE(stub, nullptr);
  EXPECT_EQ(stub->name(), "stub-ml");

  MlObjectStage ml_stage("gamepiece_ml");
  ml_stage.Configure({
      {"runtime", "stub"},
      {"model_path", "models/note.mlpackage"},
      {"input_width", 320},
      {"input_height", 320},
      {"labels", {"coral", "algae"}},
      {"confidence_threshold", 0.6},
      {"options",
       {{"detections",
         {{{"class_id", 0},
           {"confidence", 0.45},
           {"bbox_norm", {0.1, 0.1, 0.1, 0.1}}},
          {{"class_id", 1},
           {"confidence", 0.85},
           {"bbox_norm", {0.25, 0.5, 0.2, 0.25}}},
          {{"class_id", 0},
           {"label", "coral_kp"},
           {"confidence", 0.92},
           {"bbox_norm", {0.5, 0.25, 0.1, 0.2}},
           {"keypoints_norm", {{0.55, 0.35}}}}}}}},
  });

  FrameMetadata meta;
  meta.width = 640;
  meta.height = 480;
  meta.stride = 640;
  meta.format = PixelFormat::kGray8;
  Frame frame = Frame::Owned(meta, std::vector<uint8_t>(640 * 480, 64));
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      500.0, 500.0, 320.0, 240.0, 640, 480);
  const CameraExtrinsics ext{};
  const FieldLayout layout{};
  StageContext ctx{
      .frame = frame,
      .gray8 = frame.data(),
      .gray_stride = 640,
      .camera_model = cam,
      .extrinsics = ext,
      .layout = layout,
      .calibrated = false,
      .effective_capture_ns = 2'000'000LL,
  };

  FrameResult res;
  ml_stage.Process(ctx, res);
  ASSERT_EQ(res.objects.size(), 2u);
  EXPECT_EQ(res.objects[0].kind, DetectionKind::kObject2D);
  EXPECT_EQ(res.objects[0].label, "algae");
  EXPECT_NEAR(res.objects[0].bbox_px[0], 160.0, 1e-6);
  EXPECT_NEAR(res.objects[0].bbox_px[1], 240.0, 1e-6);
  EXPECT_NEAR(res.objects[0].bbox_px[2], 128.0, 1e-6);
  EXPECT_NEAR(res.objects[0].bbox_px[3], 120.0, 1e-6);
  EXPECT_NEAR(res.objects[0].bbox_norm[0], 0.25, 1e-6);

  EXPECT_EQ(res.objects[1].kind, DetectionKind::kKeypoints);
  EXPECT_EQ(res.objects[1].label, "coral_kp");
  ASSERT_EQ(res.objects[1].points_px.size(), 1u);
  EXPECT_NEAR(res.objects[1].points_px[0][0], 0.55 * 640.0, 1e-6);
  EXPECT_NEAR(res.objects[1].points_px[0][1], 0.35 * 480.0, 1e-6);

  const auto json = res.ToJson();
  ASSERT_EQ(json["objects"].size(), 2u);
  EXPECT_NEAR(json["objects"][0]["bbox_norm"][0].get<double>(), 0.25, 1e-6);

  // Custom backend registration via RegisterMlBackendFactory.
  struct CustomMlBackend final : public MlInferenceBackend {
    std::string name() const override { return "custom-onnx-mock"; }
    bool Load(const MlModelSpec&, std::string*) override { return true; }
    bool Infer(const Frame&, std::vector<MlRawDetection>& out,
               std::string*) override {
      out.push_back(MlRawDetection{
          .class_id = 3,
          .label = "custom_obj",
          .confidence = 0.99,
          .bbox_norm = {0.1, 0.2, 0.3, 0.4},
      });
      return true;
    }
  };
  RegisterMlBackendFactory("onnx_mock", []() {
    return std::make_unique<CustomMlBackend>();
  });
  auto custom_backend = CreateMlBackend("onnx_mock");
  ASSERT_NE(custom_backend, nullptr);
  EXPECT_EQ(custom_backend->name(), "custom-onnx-mock");
}

TEST(PipelineStageTest, LiveStageSwappingAndCustomStageFactory) {
  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.05, 0.50, 0.0, -4.0, 0.0);
  const auto T_true = MakeFieldRobotPose(2.6, 3.9, 0.12, 0.0);

  std::vector<uint8_t> gray;
  ASSERT_GE(RenderFieldTagsGray8(layout, cam, ext, T_true, gray).size(), 2u);
  // Paint a bright 40x40 region in the bottom corner for luma ColorBlobStage.
  for (uint32_t y = 640; y < 680; ++y) {
    for (uint32_t x = 40; x < 80; ++x) {
      gray[y * 1280 + x] = 250;
    }
  }

  FrameMetadata meta;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  meta.format = PixelFormat::kGray8;
  meta.capture_time_ns = 500'000'000LL;
  Frame frame = Frame::Owned(meta, std::move(gray));

  PipelineConfig cfg;
  cfg.detector.backend = "cpu";
  cfg.detector.min_decision_margin = 15.0;
  cfg.camera_model = cam;
  cfg.extrinsics = ext;
  cfg.layout = layout;
  VisionPipeline pipeline(cfg);

  // Register a custom stage factory on this pipeline instance.
  class CustomRingStage final : public PipelineStage {
   public:
    explicit CustomRingStage(std::string id) : id_(std::move(id)) {}
    std::string id() const override { return id_; }
    std::string kind() const override { return "custom_ring"; }
    void Configure(const nlohmann::json& c) override {
      if (c.contains("tag")) tag_ = c["tag"].get<std::string>();
    }
    void Process(const StageContext&, FrameResult& in_out) override {
      GenericDetection d;
      d.kind = DetectionKind::kCustom;
      d.label = tag_;
      d.confidence = 0.77;
      in_out.objects.push_back(std::move(d));
    }
   private:
    std::string id_;
    std::string tag_{"ring"};
  };

  pipeline.RegisterStageFactory(
      "custom_ring", [](const PipelineStageSpec& spec) {
        auto s = std::make_shared<CustomRingStage>(spec.id);
        s->Configure(spec.config);
        return s;
      });

  // 1. Default [apriltag] stage runs tags + pose only.
  const auto r1 = pipeline.ProcessFrame(frame);
  ASSERT_TRUE(r1.success);
  ASSERT_TRUE(r1.pose.valid);
  EXPECT_GE(r1.tags.size(), 2u);
  EXPECT_TRUE(r1.objects.empty());

  // 2. Swap to [apriltag, color, ml_object, custom_ring].
  std::string err;
  ASSERT_TRUE(pipeline.ConfigureStagesFromSpecs(
      {
          PipelineStageSpec{.id = "apriltag", .kind = "apriltag", .enabled = true},
          PipelineStageSpec{.id = "bright_blob",
                            .kind = "color",
                            .enabled = true,
                            .config = {{"color_space", "luma"},
                                       {"luma_min", 245},
                                       {"min_area_px", 500},
                                       {"label", "bright_patch"}}},
          PipelineStageSpec{.id = "ml",
                            .kind = "ml_object",
                            .enabled = true,
                            .config = {{"runtime", "stub"},
                                       {"options",
                                        {{"detections",
                                          nlohmann::json::array({{
                                              {"class_id", 0},
                                              {"label", "stub_gp"},
                                              {"confidence", 0.9},
                                              {"bbox_norm", {0.1, 0.2, 0.1, 0.1}},
                                          }})}}}}},
          PipelineStageSpec{.id = "ring",
                            .kind = "custom_ring",
                            .enabled = true,
                            .config = {{"tag", "custom_ring_hit"}}},
      },
      &err))
      << err;

  const auto r2 = pipeline.ProcessFrame(frame);
  ASSERT_TRUE(r2.success);
  ASSERT_TRUE(r2.pose.valid);
  EXPECT_GE(r2.tags.size(), 2u);
  ASSERT_GE(r2.objects.size(), 3u);
  bool saw_blob = false, saw_ml = false, saw_custom = false;
  for (const auto& o : r2.objects) {
    if (o.kind == DetectionKind::kColorBlob && o.label == "bright_patch") {
      saw_blob = true;
    } else if (o.kind == DetectionKind::kObject2D && o.label == "stub_gp") {
      saw_ml = true;
    } else if (o.kind == DetectionKind::kCustom &&
               o.label == "custom_ring_hit") {
      saw_custom = true;
    }
  }
  EXPECT_TRUE(saw_blob);
  EXPECT_TRUE(saw_ml);
  EXPECT_TRUE(saw_custom);

  // 3. Invalid stage spec fails closed without dropping active stages.
  EXPECT_FALSE(pipeline.ConfigureStagesFromSpecs(
      {PipelineStageSpec{.id = "bad", .kind = "unknown_stage_kind"}}, &err));
  EXPECT_FALSE(err.empty());
  EXPECT_EQ(pipeline.GetStagesSnapshot().size(), 4u);

  // 4. Swap via SetStages to [color] only (no apriltag stage).
  auto color_only = std::make_shared<ColorBlobStage>("color_only");
  color_only->Configure({{"color_space", "luma"},
                         {"luma_min", 245},
                         {"min_area_px", 500},
                         {"label", "only_blob"}});
  pipeline.SetStages({color_only});
  EXPECT_EQ(pipeline.ActiveBackendName(), "none");

  const auto r3 = pipeline.ProcessFrame(frame);
  ASSERT_TRUE(r3.success);
  EXPECT_TRUE(r3.tags.empty());
  EXPECT_FALSE(r3.pose.valid);
  ASSERT_GE(r3.objects.size(), 1u);
  EXPECT_EQ(r3.objects[0].label, "only_blob");
}

TEST(PipelineStageTest, MlObjectStageConcurrentConfigureAndProcessHasNoRace) {
  // Custom unsynchronized backend that detects any concurrent overlap between
  // Load() and Infer() on the same backend instance (both logically via atomic
  // counters and under TSan via an unsynchronized std::string field).
  struct OverlapDetectingBackend final : public MlInferenceBackend {
    std::atomic<int> in_load{0};
    std::atomic<int> in_infer{0};
    std::atomic<bool> overlap_detected{false};
    std::string unsync_model_path;

    std::string name() const override { return "overlap-detect-ml"; }
    bool Load(const MlModelSpec& spec, std::string*) override {
      in_load.fetch_add(1, std::memory_order_acq_rel);
      if (in_infer.load(std::memory_order_acquire) > 0) {
        overlap_detected.store(true, std::memory_order_release);
      }
      unsync_model_path = spec.model_path;
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      if (in_infer.load(std::memory_order_acquire) > 0) {
        overlap_detected.store(true, std::memory_order_release);
      }
      in_load.fetch_sub(1, std::memory_order_acq_rel);
      return true;
    }
    bool Infer(const Frame&, std::vector<MlRawDetection>& out,
               std::string*) override {
      in_infer.fetch_add(1, std::memory_order_acq_rel);
      if (in_load.load(std::memory_order_acquire) > 0) {
        overlap_detected.store(true, std::memory_order_release);
      }
      const bool non_empty = !unsync_model_path.empty();
      std::this_thread::sleep_for(std::chrono::microseconds(200));
      if (in_load.load(std::memory_order_acquire) > 0) {
        overlap_detected.store(true, std::memory_order_release);
      }
      if (non_empty) {
        out.push_back(MlRawDetection{
            .class_id = 0,
            .label = "obj",
            .confidence = 0.9,
            .bbox_norm = {0.1, 0.1, 0.2, 0.2},
        });
      }
      in_infer.fetch_sub(1, std::memory_order_acq_rel);
      return true;
    }
  };

  FrameMetadata meta;
  meta.width = 64;
  meta.height = 64;
  meta.stride = 64;
  meta.format = PixelFormat::kGray8;
  Frame frame = Frame::Owned(meta, std::vector<uint8_t>(64 * 64, 128));
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      100.0, 100.0, 32.0, 32.0, 64, 64);
  const CameraExtrinsics ext{};
  const FieldLayout layout{};
  StageContext ctx{
      .frame = frame,
      .gray8 = frame.data(),
      .gray_stride = 64,
      .camera_model = cam,
      .extrinsics = ext,
      .layout = layout,
      .calibrated = false,
      .effective_capture_ns = 1'000'000LL,
  };

  // 1. Injected backend: Configure() + Process() concurrently must never
  //    overlap Load() and Infer() on the same backend instance.
  {
    auto injected = std::make_shared<OverlapDetectingBackend>();
    MlObjectStage stage("ml_injected", injected);
    stage.Configure({{"model_path", "m0.mlpackage"}});

    std::atomic<bool> stop{false};
    std::thread proc_thread([&]() {
      while (!stop.load(std::memory_order_acquire)) {
        FrameResult res;
        stage.Process(ctx, res);
      }
    });
    for (int i = 1; i <= 40; ++i) {
      stage.Configure({{"model_path", "m" + std::to_string(i) + ".mlpackage"}});
    }
    stop.store(true, std::memory_order_release);
    proc_thread.join();
    EXPECT_FALSE(injected->overlap_detected.load(std::memory_order_acquire));
  }

  // 2. Factory-created (non-injected) backend with same runtime re-configured
  //    concurrently with Process() must never call Load() on an in-use backend.
  {
    auto shared_overlap = std::make_shared<std::atomic<bool>>(false);
    RegisterMlBackendFactory("overlap_detect_runtime", [shared_overlap]() {
      struct FactoryBackend final : public MlInferenceBackend {
        explicit FactoryBackend(std::shared_ptr<std::atomic<bool>> flag)
            : overlap_flag(std::move(flag)) {}
        std::shared_ptr<std::atomic<bool>> overlap_flag;
        std::atomic<int> in_load{0};
        std::atomic<int> in_infer{0};
        std::string unsync_path;

        std::string name() const override { return "factory-overlap-ml"; }
        bool Load(const MlModelSpec& spec, std::string*) override {
          in_load.fetch_add(1, std::memory_order_acq_rel);
          if (in_infer.load(std::memory_order_acquire) > 0) {
            overlap_flag->store(true, std::memory_order_release);
          }
          unsync_path = spec.model_path;
          std::this_thread::sleep_for(std::chrono::microseconds(200));
          if (in_infer.load(std::memory_order_acquire) > 0) {
            overlap_flag->store(true, std::memory_order_release);
          }
          in_load.fetch_sub(1, std::memory_order_acq_rel);
          return true;
        }
        bool Infer(const Frame&, std::vector<MlRawDetection>& out,
                   std::string*) override {
          in_infer.fetch_add(1, std::memory_order_acq_rel);
          if (in_load.load(std::memory_order_acquire) > 0) {
            overlap_flag->store(true, std::memory_order_release);
          }
          const bool ok = !unsync_path.empty();
          std::this_thread::sleep_for(std::chrono::microseconds(200));
          if (in_load.load(std::memory_order_acquire) > 0) {
            overlap_flag->store(true, std::memory_order_release);
          }
          if (ok) {
            out.push_back(MlRawDetection{
                .class_id = 1,
                .label = "f_obj",
                .confidence = 0.95,
                .bbox_norm = {0.2, 0.2, 0.2, 0.2},
            });
          }
          in_infer.fetch_sub(1, std::memory_order_acq_rel);
          return true;
        }
      };
      return std::make_unique<FactoryBackend>(shared_overlap);
    });

    MlObjectStage stage("ml_factory");
    stage.Configure(
        {{"runtime", "overlap_detect_runtime"}, {"model_path", "v0"}});

    std::atomic<bool> stop{false};
    std::thread proc_thread([&]() {
      while (!stop.load(std::memory_order_acquire)) {
        FrameResult res;
        stage.Process(ctx, res);
      }
    });
    for (int i = 1; i <= 40; ++i) {
      stage.Configure({{"runtime", "overlap_detect_runtime"},
                       {"model_path", "v" + std::to_string(i)}});
    }
    stop.store(true, std::memory_order_release);
    proc_thread.join();
    EXPECT_FALSE(shared_overlap->load(std::memory_order_acquire));
  }
}

TEST(PipelineStageTest, ColorBlobStageDoesNotHoldMutexAcrossPixelScan) {
  // Large enough RGB8 HSV frame (1024x1024, decimate=1) that pixel scan + BFS
  // takes multiple milliseconds, so holding mu_ across Process() stalls
  // concurrent config() readers until Process() exits.
  constexpr uint32_t kW = 1024;
  constexpr uint32_t kH = 1024;
  std::vector<uint8_t> rgb(static_cast<size_t>(kW) * kH * 3u, 0u);
  // Fill entire frame with saturated red pixels (huge single BFS component).
  for (size_t i = 0; i < static_cast<size_t>(kW) * kH; ++i) {
    rgb[i * 3u + 0u] = 240u;
    rgb[i * 3u + 1u] = 20u;
    rgb[i * 3u + 2u] = 20u;
  }
  FrameMetadata meta;
  meta.width = kW;
  meta.height = kH;
  meta.stride = kW * 3u;
  meta.format = PixelFormat::kRgb8;
  Frame frame = Frame::Owned(meta, std::move(rgb));

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      600.0, 600.0, 512.0, 512.0, static_cast<int>(kW), static_cast<int>(kH));
  const CameraExtrinsics ext{};
  const FieldLayout layout{};
  StageContext ctx{
      .frame = frame,
      .gray8 = nullptr,
      .gray_stride = 0,
      .camera_model = cam,
      .extrinsics = ext,
      .layout = layout,
      .calibrated = false,
      .effective_capture_ns = 1'000'000LL,
  };

  ColorBlobStage stage("color_concurrency");
  stage.Configure({{"color_space", "hsv"},
                   {"h_min", 340.0},
                   {"h_max", 20.0},
                   {"s_min", 100},
                   {"v_min", 100},
                   {"decimate", 1},
                   {"min_area_px", 100}});

  // Warm up allocations once.
  {
    FrameResult warm;
    stage.Process(ctx, warm);
    ASSERT_EQ(warm.objects.size(), 1u);
  }

  std::atomic<bool> in_scan{false};
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> config_reads_during_scan{0};

  std::thread reader([&]() {
    while (!stop.load(std::memory_order_acquire)) {
      if (in_scan.load(std::memory_order_acquire)) {
        const auto cfg = stage.config();
        if (in_scan.load(std::memory_order_acquire) &&
            cfg.color_space == "hsv") {
          config_reads_during_scan.fetch_add(1, std::memory_order_relaxed);
        }
      } else {
        std::this_thread::yield();
      }
    }
  });

  for (int iter = 0; iter < 5; ++iter) {
    FrameResult res;
    in_scan.store(true, std::memory_order_release);
    stage.Process(ctx, res);
    in_scan.store(false, std::memory_order_release);
    ASSERT_EQ(res.objects.size(), 1u);
  }
  stop.store(true, std::memory_order_release);
  reader.join();

  // If mu_ is held across Process(), reader blocks until Process() returns and
  // observes in_scan == false, yielding ~0 reads during scan. When mu_ is
  // released before scanning, reader completes thousands of reads mid-scan.
  EXPECT_GT(config_reads_during_scan.load(std::memory_order_acquire), 100u);
}

TEST(GpuAprilTagBackendTest, PreservesExplicitRoiModeForMetalDenseAndSparse) {
  // 1. Defaults preserve AutoTileFilter across auto/metal/dense/sparse and
  //    DirectEsmTracking for esm.
  {
    DetectorSettings s;
    EXPECT_EQ(s.gpu_roi_mode, gpu_apriltags::RoiMode::AutoTileFilter);

    s.backend = "auto";
    auto m = ResolveGpuDetectorModes(s);
    EXPECT_EQ(m.pipeline_mode, gpu_apriltags::PipelineMode::DenseAprilTag3);
    EXPECT_EQ(m.roi_mode, gpu_apriltags::RoiMode::AutoTileFilter);

    s.backend = "metal";
    m = ResolveGpuDetectorModes(s);
    EXPECT_EQ(m.pipeline_mode, gpu_apriltags::PipelineMode::DenseAprilTag3);
    EXPECT_EQ(m.roi_mode, gpu_apriltags::RoiMode::AutoTileFilter);

    s.backend = "dense";
    m = ResolveGpuDetectorModes(s);
    EXPECT_EQ(m.pipeline_mode, gpu_apriltags::PipelineMode::DenseAprilTag3);
    EXPECT_EQ(m.roi_mode, gpu_apriltags::RoiMode::AutoTileFilter);

    s.backend = "sparse";
    m = ResolveGpuDetectorModes(s);
    EXPECT_EQ(m.pipeline_mode, gpu_apriltags::PipelineMode::SparseMegakernel);
    EXPECT_EQ(m.roi_mode, gpu_apriltags::RoiMode::AutoTileFilter);

    s.backend = "esm";
    m = ResolveGpuDetectorModes(s);
    EXPECT_EQ(m.pipeline_mode, gpu_apriltags::PipelineMode::SparseMegakernel);
    EXPECT_EQ(m.roi_mode, gpu_apriltags::RoiMode::DirectEsmTracking);
  }

  // 2. Explicit TemporalTracking and Disabled ROI modes must NOT be clobbered
  //    to AutoTileFilter for "metal", "dense", or "sparse".
  for (const std::string& backend : {"auto", "metal", "dense", "sparse"}) {
    for (const auto roi_mode : {gpu_apriltags::RoiMode::TemporalTracking,
                                gpu_apriltags::RoiMode::Disabled,
                                gpu_apriltags::RoiMode::ExternalMask}) {
      DetectorSettings s;
      s.backend = backend;
      s.gpu_roi_mode = roi_mode;
      const auto m = ResolveGpuDetectorModes(s);
      EXPECT_EQ(m.roi_mode, roi_mode) << "backend=" << backend;
      if (backend == "sparse") {
        EXPECT_EQ(m.pipeline_mode,
                  gpu_apriltags::PipelineMode::SparseMegakernel);
      } else if (backend == "metal" || backend == "dense") {
        EXPECT_EQ(m.pipeline_mode, gpu_apriltags::PipelineMode::DenseAprilTag3);
      }
    }
  }

  // 3. Explicit "esm" backend preset still forces SparseMegakernel +
  //    DirectEsmTracking regardless of gpu_roi_mode.
  {
    DetectorSettings s;
    s.backend = "esm";
    s.gpu_roi_mode = gpu_apriltags::RoiMode::Disabled;
    const auto m = ResolveGpuDetectorModes(s);
    EXPECT_EQ(m.pipeline_mode, gpu_apriltags::PipelineMode::SparseMegakernel);
    EXPECT_EQ(m.roi_mode, gpu_apriltags::RoiMode::DirectEsmTracking);
  }
}

TEST(PipelineStageTest, ColorBlobStageOddWidthYuyvDoesNotReadOutOfBounds) {
  ColorBlobStage stage("odd_yuyv");
  stage.Configure(nlohmann::json{
      {"color_space", "luma"},
      {"luma_min", 180},
      {"luma_max", 255},
      {"min_area_px", 1},
      {"decimate", 1},
  });

  // Exercise odd widths (1, 3, 5, 7) with tightly packed YUYV buffers (2 bytes/px)
  // so any 2-byte OOB chroma read on the trailing odd pixel triggers ASan.
  for (const uint32_t w : {1u, 3u, 5u, 7u}) {
    const uint32_t h = 4u;
    std::vector<uint8_t> yuyv(static_cast<size_t>(w) * h * 2u, 128u);
    for (uint32_t y = 0; y < h; ++y) {
      for (uint32_t x = 0; x < w; ++x) {
        yuyv[(static_cast<size_t>(y) * w + x) * 2u] = 220u;  // bright Y
      }
    }
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.stride = w * 2u;
    meta.format = PixelFormat::kYuyv;
    Frame frame = Frame::Owned(meta, std::move(yuyv));
    ASSERT_TRUE(frame.holds_image());

    gpu_apriltags::CameraModel cam;
    FieldLayout layout;
    StageContext ctx{
        .frame = frame,
        .camera_model = cam,
        .layout = layout,
    };
    FrameResult res;
    stage.Process(ctx, res);
    ASSERT_EQ(res.objects.size(), 1u) << "width=" << w;
    EXPECT_EQ(res.objects[0].kind, DetectionKind::kColorBlob);
  }
}

TEST(FieldLayout3DRenderTest,
     RendersPerspectiveFieldStructuresAndPreservesAprilTagPoseAccuracy) {
  FieldLayout layout;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-welded.json",
                                      kFrcAprilTagSizeM, &layout, &err))
      << err;

  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      910.5, 910.5, 640.0, 360.0, 1280, 720);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.305, 0.0, 0.34, 0.0, -10.0, 0.0);
  // Robot in Red alliance zone facing Red Hub tags 9/10 (+X in field_center2027)
  // so ceiling/venue, perspective carpet, Hub walls, and AprilTags are all visible.
  const double robot_x = layout.min_x_m() + 1.8;
  const double robot_y = 0.5 * (layout.min_y_m() + layout.max_y_m());
  const auto T_true = MakeFieldRobotPose(robot_x, robot_y, 0.0, 0.0);

  SyntheticRenderOptions opts;
  opts.render_3d_field = true;
  opts.noise_sigma = 0.0;
  std::vector<uint8_t> gray;
  const auto gt_tags =
      RenderFieldTagsGray8(layout, cam_model, ext, T_true, gray, opts);
  ASSERT_EQ(gray.size(), static_cast<size_t>(1280) * 720u);
  ASSERT_GE(gt_tags.size(), 2u);

  // Verify 3D perspective scene contrast: dark venue ceiling at top, richer
  // perspective carpet/markings at bottom, and crisp AprilTag borders on top.
  uint64_t top_sum = 0;
  uint64_t bot_sum = 0;
  uint8_t min_px = 255;
  uint8_t max_px = 0;
  for (int x = 0; x < 1280; ++x) {
    top_sum += gray[static_cast<size_t>(20) * 1280u + static_cast<size_t>(x)];
    bot_sum += gray[static_cast<size_t>(690) * 1280u + static_cast<size_t>(x)];
  }
  for (uint8_t px : gray) {
    min_px = std::min(min_px, px);
    max_px = std::max(max_px, px);
  }
  EXPECT_LT(top_sum / 1280.0, 75.0);
  EXPECT_GT(bot_sum / 1280.0, 70.0);
  EXPECT_LE(min_px, 30u);
  EXPECT_GE(max_px, 230u);

  // Run full VisionPipeline (CPU AprilTag detector + FP64 pose solver) on the
  // 3D rendered frame and verify high pose accuracy with zero false detections.
  PipelineConfig pcfg;
  pcfg.camera_model = cam_model;
  pcfg.extrinsics = ext;
  pcfg.layout = layout;
  pcfg.detector.backend = "cpu";
  pcfg.detector.quad_decimate = 2.0f;
  VisionPipeline pipe(pcfg);

  FrameMetadata meta;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  meta.format = PixelFormat::kGray8;
  meta.capture_time_ns = steady_now_ns();
  const auto res = pipe.ProcessFrame(Frame::Borrowed(meta, gray.data(), gray.size()));
  ASSERT_TRUE(res.success);
  ASSERT_TRUE(res.pose.valid) << res.error_message;
  EXPECT_GE(res.pose.tag_count, 2u);
  EXPECT_NEAR(res.pose.pose_2d.x_m, robot_x, 0.03);
  EXPECT_NEAR(res.pose.pose_2d.y_m, robot_y, 0.03);
  EXPECT_NEAR(res.pose.pose_2d.yaw_rad, 0.0, 0.02);

  // Depth-buffer occlusion check: far-side Blue Hub tags (19/20 at x=+3.041) sit
  // directly behind the opaque Red Hub (x=-4.249..-3.041) along the +X line of
  // sight and MUST be occluded rather than X-rayed through the Red Hub.
  bool saw_near_hub_tag = false;
  bool saw_occluded_far_hub_tag = false;
  for (const auto& gt : gt_tags) {
    if (gt.tag_id == 9 || gt.tag_id == 10) saw_near_hub_tag = true;
    if (gt.tag_id == 19 || gt.tag_id == 20) saw_occluded_far_hub_tag = true;
  }
  EXPECT_TRUE(saw_near_hub_tag);
  EXPECT_FALSE(saw_occluded_far_hub_tag);
  for (const auto& det : res.tags) {
    if (det.valid) {
      EXPECT_NE(det.tag_id, 19);
      EXPECT_NE(det.tag_id, 20);
    }
  }
}

}  // namespace
}  // namespace vision
