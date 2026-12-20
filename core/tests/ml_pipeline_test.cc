#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/backends/coreml_ml_backend.hpp"
#include "core/backends/ml_depth_stage.hpp"
#include "core/backends/ml_object_stage.hpp"
#include "core/backends/ml_postprocess.hpp"
#include "core/backends/ml_stub_backend.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "core/ml_backend.hpp"
#include "core/persistence.hpp"
#include "core/pipeline_stage.hpp"
#include "core/time.hpp"

namespace vision {
namespace {

constexpr uint32_t kTestFrameWidthPx = 64;
constexpr uint32_t kTestFrameHeightPx = 48;
constexpr int64_t kBaseCaptureTimeNs = 1'000'000'000LL;
constexpr double kFloatTol = 1e-4;
constexpr double kDoubleTol = 1e-5;

std::filesystem::path UniqueTempDir(const std::string& tag) {
  static std::atomic<uint64_t> counter{0};
  const uint64_t id = counter.fetch_add(1, std::memory_order_relaxed);
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() /
      ("theia_" + tag + "_" + std::to_string(steady_now_ns()) + "_" +
       std::to_string(id));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

Frame MakeSolidRgbFrame(uint32_t w, uint32_t h, uint8_t r, uint8_t g, uint8_t b,
                        uint64_t seq = 1, int64_t capture_ns = kBaseCaptureTimeNs) {
  FrameMetadata meta;
  meta.width = w;
  meta.height = h;
  meta.stride = w * 3u;
  meta.format = PixelFormat::kRgb8;
  meta.sequence_number = seq;
  meta.capture_time_ns = capture_ns;
  std::vector<uint8_t> pixels(static_cast<size_t>(w) * h * 3u);
  for (size_t i = 0; i < static_cast<size_t>(w) * h; ++i) {
    pixels[i * 3u + 0u] = r;
    pixels[i * 3u + 1u] = g;
    pixels[i * 3u + 2u] = b;
  }
  return Frame::Owned(meta, std::move(pixels));
}

Frame MakeSolidGrayFrame(uint32_t w, uint32_t h, uint8_t luma, uint64_t seq = 1,
                         int64_t capture_ns = kBaseCaptureTimeNs) {
  FrameMetadata meta;
  meta.width = w;
  meta.height = h;
  meta.stride = w;
  meta.format = PixelFormat::kGray8;
  meta.sequence_number = seq;
  meta.capture_time_ns = capture_ns;
  return Frame::Owned(meta, std::vector<uint8_t>(static_cast<size_t>(w) * h, luma));
}

StageContext MakeStageContext(const Frame& frame,
                              const gpu_apriltags::CameraModel& cam,
                              const FieldLayout& layout) {
  return StageContext{
      .frame = frame,
      .gray8 = (frame.format() == PixelFormat::kGray8) ? frame.data() : nullptr,
      .gray_stride =
          (frame.format() == PixelFormat::kGray8) ? frame.stride() : 0u,
      .camera_model = cam,
      .extrinsics = std::nullopt,
      .layout = layout,
      .calibrated = false,
      .effective_capture_ns = frame.capture_time_ns(),
  };
}

// ============================================================================
// Preprocessing & Letterbox Geometry Tests
// ============================================================================

TEST(MlPostprocessTest, LetterboxTransformAndBoxMappingRoundTrip) {
  // 1280x720 (16:9) letterboxed into 640x640 square:
  // scale = 0.5, scaled_h = 360, pad_x = 0, pad_y = 140.
  const auto tf = ComputeMlLetterboxTransform(1280, 720, 640, 640,
                                              MlResizeMode::kLetterbox);
  EXPECT_TRUE(tf.is_letterbox);
  EXPECT_NEAR(tf.scale_x, 0.5, kDoubleTol);
  EXPECT_NEAR(tf.scale_y, 0.5, kDoubleTol);
  EXPECT_NEAR(tf.pad_x_px, 0.0, kDoubleTol);
  EXPECT_NEAR(tf.pad_y_px, 140.0, kDoubleTol);

  // Source box [0.25, 0.25, 0.50, 0.50] in 1280x720 -> pixels [320, 180]..[960, 540]
  // -> letterbox input pixels [160, 230]..[480, 410].
  const auto mapped_px =
      MapMlBoxToSourceNorm(160.0, 230.0, 480.0, 410.0, false, tf);
  EXPECT_NEAR(mapped_px[0], 0.25, kDoubleTol);
  EXPECT_NEAR(mapped_px[1], 0.25, kDoubleTol);
  EXPECT_NEAR(mapped_px[2], 0.50, kDoubleTol);
  EXPECT_NEAR(mapped_px[3], 0.50, kDoubleTol);

  // Normalized input coordinates produce the exact same source box.
  const auto mapped_norm = MapMlBoxToSourceNorm(
      160.0 / 640.0, 230.0 / 640.0, 480.0 / 640.0, 410.0 / 640.0, true, tf);
  EXPECT_NEAR(mapped_norm[0], 0.25, kDoubleTol);
  EXPECT_NEAR(mapped_norm[1], 0.25, kDoubleTol);
  EXPECT_NEAR(mapped_norm[2], 0.50, kDoubleTol);
  EXPECT_NEAR(mapped_norm[3], 0.50, kDoubleTol);

  // Stretch mode has zero padding and independent scale_x / scale_y.
  const auto stretch_tf = ComputeMlLetterboxTransform(1280, 720, 640, 640,
                                                      MlResizeMode::kStretch);
  EXPECT_FALSE(stretch_tf.is_letterbox);
  EXPECT_NEAR(stretch_tf.pad_x_px, 0.0, kDoubleTol);
  EXPECT_NEAR(stretch_tf.pad_y_px, 0.0, kDoubleTol);
  const auto stretch_box =
      MapMlBoxToSourceNorm(0.1, 0.2, 0.5, 0.8, true, stretch_tf);
  EXPECT_NEAR(stretch_box[0], 0.1, kDoubleTol);
  EXPECT_NEAR(stretch_box[1], 0.2, kDoubleTol);
  EXPECT_NEAR(stretch_box[2], 0.4, kDoubleTol);
  EXPECT_NEAR(stretch_box[3], 0.6, kDoubleTol);

  // Non-finite input fails closed to zero box.
  const auto nan_box = MapMlBoxToSourceNorm(
      std::numeric_limits<double>::quiet_NaN(), 0.0, 1.0, 1.0, true, tf);
  EXPECT_DOUBLE_EQ(nan_box[2], 0.0);
  EXPECT_DOUBLE_EQ(nan_box[3], 0.0);
}

TEST(MlPostprocessTest, PreprocessFloatTensorAndBgra8AllFormats) {
  // 64x32 (2:1) RGB8 -> 32x32 letterbox has 8px pad top and 8px pad bottom.
  const Frame rgb = MakeSolidRgbFrame(64, 32, 200, 100, 50);
  std::vector<float> tensor_nchw;
  MlLetterboxTransform tf;
  std::string err;
  ASSERT_TRUE(PreprocessFrameToFloatTensor(
      rgb, 32, 32, MlResizeMode::kLetterbox, {0.5, 0.5, 0.5}, {0.5, 0.5, 0.5},
      /*bgr_input=*/false, /*nchw=*/true, &tensor_nchw, &tf, &err))
      << err;
  ASSERT_EQ(tensor_nchw.size(), 3u * 32u * 32u);

  const size_t plane = 32u * 32u;
  const float expected_pad =
      static_cast<float>((static_cast<double>(kMlLetterboxPadValue) / 255.0 - 0.5) / 0.5);
  // Row 0 is in top letterbox padding.
  EXPECT_NEAR(tensor_nchw[0], expected_pad, kFloatTol);
  // Row 16 is in the active image region.
  const size_t mid = 16u * 32u + 16u;
  EXPECT_NEAR(tensor_nchw[mid], (200.0f / 255.0f - 0.5f) / 0.5f, kFloatTol);
  EXPECT_NEAR(tensor_nchw[plane + mid], (100.0f / 255.0f - 0.5f) / 0.5f,
              kFloatTol);
  EXPECT_NEAR(tensor_nchw[2u * plane + mid], (50.0f / 255.0f - 0.5f) / 0.5f,
              kFloatTol);

  // BGR + NHWC reverses R and B channels.
  std::vector<float> tensor_nhwc;
  ASSERT_TRUE(PreprocessFrameToFloatTensor(
      rgb, 32, 32, MlResizeMode::kStretch, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0},
      /*bgr_input=*/true, /*nchw=*/false, &tensor_nhwc, &tf, &err))
      << err;
  ASSERT_EQ(tensor_nhwc.size(), 3u * 32u * 32u);
  EXPECT_NEAR(tensor_nhwc[0], 50.0f / 255.0f, kFloatTol);
  EXPECT_NEAR(tensor_nhwc[1], 100.0f / 255.0f, kFloatTol);
  EXPECT_NEAR(tensor_nhwc[2], 200.0f / 255.0f, kFloatTol);

  // BGRA8 preprocessing fills alpha=255, letterbox padding=114, active pixels=BGR.
  std::vector<uint8_t> bgra;
  ASSERT_TRUE(PreprocessFrameToBgra8(rgb, 32, 32, MlResizeMode::kLetterbox,
                                     &bgra, &tf, &err))
      << err;
  ASSERT_EQ(bgra.size(), 32u * 32u * 4u);
  EXPECT_EQ(bgra[0], kMlLetterboxPadValue);
  EXPECT_EQ(bgra[3], 255u);
  const size_t active_off = (16u * 32u + 16u) * 4u;
  EXPECT_EQ(bgra[active_off + 0], 50u);
  EXPECT_EQ(bgra[active_off + 1], 100u);
  EXPECT_EQ(bgra[active_off + 2], 200u);
  EXPECT_EQ(bgra[active_off + 3], 255u);

  // Invalid norm_std == 0 fails closed.
  EXPECT_FALSE(PreprocessFrameToFloatTensor(
      rgb, 32, 32, MlResizeMode::kStretch, {0.0, 0.0, 0.0}, {0.0, 1.0, 1.0},
      false, true, &tensor_nchw, &tf, &err));
}

TEST(MlPostprocessTest, PreprocessBgra8LutAllFormatsAndLetterboxPadding) {
  constexpr uint32_t kSrcW = 64;
  constexpr uint32_t kSrcH = 32;
  constexpr int kDstSize = 32;
  constexpr uint8_t kRed = 210;
  constexpr uint8_t kGreen = 120;
  constexpr uint8_t kBlue = 40;
  constexpr uint8_t kGray = 145;
  const size_t active_off = (16u * kDstSize + 16u) * 4u;

  std::vector<uint8_t> out;
  MlLetterboxTransform tf;
  std::string err;

  // BGRA8 input.
  {
    FrameMetadata meta;
    meta.width = kSrcW;
    meta.height = kSrcH;
    meta.stride = kSrcW * 4u;
    meta.format = PixelFormat::kBgra8;
    std::vector<uint8_t> buf(kSrcW * kSrcH * 4u);
    for (size_t i = 0; i < kSrcW * kSrcH; ++i) {
      buf[i * 4u + 0u] = kBlue;
      buf[i * 4u + 1u] = kGreen;
      buf[i * 4u + 2u] = kRed;
      buf[i * 4u + 3u] = 255u;
    }
    const Frame f = Frame::Owned(meta, std::move(buf));
    ASSERT_TRUE(PreprocessFrameToBgra8(f, kDstSize, kDstSize,
                                       MlResizeMode::kLetterbox, &out, &tf,
                                       &err))
        << err;
    EXPECT_EQ(out[0], kMlLetterboxPadValue);
    EXPECT_EQ(out[3], 255u);
    EXPECT_EQ(out[active_off + 0u], kBlue);
    EXPECT_EQ(out[active_off + 1u], kGreen);
    EXPECT_EQ(out[active_off + 2u], kRed);
    EXPECT_EQ(out[active_off + 3u], 255u);
  }

  // BGR8 input.
  {
    FrameMetadata meta;
    meta.width = kSrcW;
    meta.height = kSrcH;
    meta.stride = kSrcW * 3u;
    meta.format = PixelFormat::kBgr8;
    std::vector<uint8_t> buf(kSrcW * kSrcH * 3u);
    for (size_t i = 0; i < kSrcW * kSrcH; ++i) {
      buf[i * 3u + 0u] = kBlue;
      buf[i * 3u + 1u] = kGreen;
      buf[i * 3u + 2u] = kRed;
    }
    const Frame f = Frame::Owned(meta, std::move(buf));
    ASSERT_TRUE(PreprocessFrameToBgra8(f, kDstSize, kDstSize,
                                       MlResizeMode::kStretch, &out, &tf, &err))
        << err;
    EXPECT_EQ(out[active_off + 0u], kBlue);
    EXPECT_EQ(out[active_off + 1u], kGreen);
    EXPECT_EQ(out[active_off + 2u], kRed);
    EXPECT_EQ(out[active_off + 3u], 255u);
  }

  // GRAY8 input.
  {
    const Frame f = MakeSolidGrayFrame(kSrcW, kSrcH, kGray);
    ASSERT_TRUE(PreprocessFrameToBgra8(f, kDstSize, kDstSize,
                                       MlResizeMode::kLetterbox, &out, &tf,
                                       &err))
        << err;
    EXPECT_EQ(out[0], kMlLetterboxPadValue);
    EXPECT_EQ(out[active_off + 0u], kGray);
    EXPECT_EQ(out[active_off + 1u], kGray);
    EXPECT_EQ(out[active_off + 2u], kGray);
    EXPECT_EQ(out[active_off + 3u], 255u);
  }

  // YUYV neutral gray (Y=128, U=128, V=128 -> B=G=R=128).
  {
    FrameMetadata meta;
    meta.width = kSrcW;
    meta.height = kSrcH;
    meta.stride = kSrcW * 2u;
    meta.format = PixelFormat::kYuyv;
    std::vector<uint8_t> buf(kSrcW * kSrcH * 2u, 128u);
    const Frame f = Frame::Owned(meta, std::move(buf));
    ASSERT_TRUE(PreprocessFrameToBgra8(f, kDstSize, kDstSize,
                                       MlResizeMode::kStretch, &out, &tf, &err))
        << err;
    EXPECT_EQ(out[active_off + 0u], 128u);
    EXPECT_EQ(out[active_off + 1u], 128u);
    EXPECT_EQ(out[active_off + 2u], 128u);
    EXPECT_EQ(out[active_off + 3u], 255u);
  }
}

// ============================================================================
// Object Detection Decoders (CoreML NMS, YOLOv8, YOLOv5, RT-DETR)
// ============================================================================

TEST(MlPostprocessTest, DecodeCoreMlNmsPairedTensorsAndZeroBoxes) {
  MlModelSpec spec;
  spec.output_format = "auto";
  spec.confidence_threshold = 0.5;
  spec.max_detections = 10;

  MlTensorOutput out;
  out.transform = ComputeMlLetterboxTransform(640, 480, 640, 640,
                                              MlResizeMode::kStretch);

  // 3 proposals: valid class 1, below-threshold class 0, NaN box (filtered).
  MlTensor coords;
  coords.name = "coordinates";
  coords.shape = {3, 4};
  coords.float_data = {
      0.50f, 0.50f, 0.20f, 0.40f,
      0.20f, 0.20f, 0.10f, 0.10f,
      std::numeric_limits<float>::quiet_NaN(), 0.50f, 0.10f, 0.10f,
  };
  MlTensor conf;
  conf.name = "confidence";
  conf.shape = {3, 2};
  conf.float_data = {
      0.10f, 0.92f,
      0.30f, 0.20f,
      0.99f, 0.01f,
  };
  out.tensors = {coords, conf};

  std::vector<MlRawDetection> dets;
  std::string err;
  ASSERT_TRUE(DecodeMlObjectDetections(out, spec, {"coral", "algae"}, &dets,
                                       &err))
      << err;
  ASSERT_EQ(dets.size(), 1u);
  EXPECT_EQ(dets[0].class_id, 1);
  EXPECT_EQ(dets[0].label, "algae");
  EXPECT_NEAR(dets[0].confidence, 0.92, kFloatTol);
  EXPECT_NEAR(dets[0].bbox_norm[0], 0.40, kDoubleTol);
  EXPECT_NEAR(dets[0].bbox_norm[1], 0.30, kDoubleTol);
  EXPECT_NEAR(dets[0].bbox_norm[2], 0.20, kDoubleTol);
  EXPECT_NEAR(dets[0].bbox_norm[3], 0.40, kDoubleTol);

  // Zero-box CoreML NMS output succeeds cleanly with empty vector.
  MlTensorOutput empty_nms;
  empty_nms.tensors = {
      MlTensor{.name = "coordinates", .shape = {0, 4}, .float_data = {}},
      MlTensor{.name = "confidence", .shape = {0, 2}, .float_data = {}},
  };
  ASSERT_TRUE(
      DecodeMlObjectDetections(empty_nms, spec, {"coral", "algae"}, &dets, &err))
      << err;
  EXPECT_TRUE(dets.empty());
}

TEST(MlPostprocessTest, DecodeYolov8ClassAwareNmsAndLayouts) {
  MlModelSpec spec;
  spec.output_format = "yolov8";
  spec.confidence_threshold = 0.5;
  spec.nms_iou_threshold = 0.45;
  spec.max_detections = 10;
  spec.labels = {"coral", "algae"};

  // Channel-first [1, 4+2, 3]:
  //   anchor 0: class 0 conf 0.90 at pixel center (320, 320), size (128, 128)
  //   anchor 1: class 0 conf 0.75 nearly identical box (should be suppressed by NMS!)
  //   anchor 2: class 1 conf 0.80 same box (different class -> must NOT be suppressed!)
  MlTensor t;
  t.name = "output0";
  t.shape = {1, 6, 3};
  t.float_data = {
      320.0f, 324.0f, 320.0f,  // cx
      320.0f, 322.0f, 320.0f,  // cy
      128.0f, 128.0f, 128.0f,  // w
      128.0f, 128.0f, 128.0f,  // h
      0.90f,  0.75f,  0.10f,   // class 0
      0.05f,  0.05f,  0.80f,   // class 1
  };
  MlTensorOutput out;
  out.transform = ComputeMlLetterboxTransform(640, 640, 640, 640,
                                              MlResizeMode::kLetterbox);
  out.tensors = {t};

  std::vector<MlRawDetection> dets;
  std::string err;
  ASSERT_TRUE(DecodeMlObjectDetections(out, spec, {}, &dets, &err)) << err;
  ASSERT_EQ(dets.size(), 2u);
  EXPECT_EQ(dets[0].class_id, 0);
  EXPECT_EQ(dets[0].label, "coral");
  EXPECT_NEAR(dets[0].confidence, 0.90, kFloatTol);
  EXPECT_NEAR(dets[0].bbox_norm[0], 0.40, kDoubleTol);
  EXPECT_NEAR(dets[0].bbox_norm[1], 0.40, kDoubleTol);
  EXPECT_NEAR(dets[0].bbox_norm[2], 0.20, kDoubleTol);
  EXPECT_NEAR(dets[0].bbox_norm[3], 0.20, kDoubleTol);
  EXPECT_EQ(dets[1].class_id, 1);
  EXPECT_EQ(dets[1].label, "algae");
  EXPECT_NEAR(dets[1].confidence, 0.80, kFloatTol);

  // Small single-anchor channel-first tensor [1, 6, 1] without labels must
  // still orient cleanly as 6 channels x 1 anchor.
  MlModelSpec no_label_spec = spec;
  no_label_spec.labels.clear();
  MlTensorOutput small_out;
  small_out.transform = out.transform;
  small_out.tensors = {MlTensor{
      .name = "output0",
      .shape = {1, 6, 1},
      .float_data = {320.0f, 320.0f, 64.0f, 64.0f, 0.1f, 0.85f},
  }};
  ASSERT_TRUE(DecodeMlObjectDetections(small_out, no_label_spec, {}, &dets, &err))
      << err;
  ASSERT_EQ(dets.size(), 1u);
  EXPECT_EQ(dets[0].class_id, 1);
  EXPECT_EQ(dets[0].label, "class_1");
}

TEST(MlPostprocessTest, DecodeYolov5WithObjectnessAndRtDetrLogits) {
  // YOLOv5 [1, 2, 7] (cx, cy, w, h, obj, cls0, cls1).
  MlModelSpec y5_spec;
  y5_spec.output_format = "yolov5";
  y5_spec.confidence_threshold = 0.5;
  y5_spec.labels = {"note", "robot"};

  MlTensorOutput y5_out;
  y5_out.transform = ComputeMlLetterboxTransform(640, 640, 640, 640,
                                                 MlResizeMode::kStretch);
  y5_out.tensors = {MlTensor{
      .name = "output",
      .shape = {1, 2, 7},
      .float_data = {
          // obj=0.9 * cls0=0.8 = 0.72 -> kept
          160.0f, 320.0f, 64.0f, 64.0f, 0.90f, 0.80f, 0.10f,
          // obj=0.6 * cls1=0.5 = 0.30 -> filtered
          480.0f, 320.0f, 64.0f, 64.0f, 0.60f, 0.10f, 0.50f,
      },
  }};

  std::vector<MlRawDetection> dets;
  std::string err;
  ASSERT_TRUE(DecodeMlObjectDetections(y5_out, y5_spec, {}, &dets, &err)) << err;
  ASSERT_EQ(dets.size(), 1u);
  EXPECT_EQ(dets[0].label, "note");
  EXPECT_NEAR(dets[0].confidence, 0.72, kFloatTol);

  // RT-DETR with raw logits (negative & >1 -> triggers sigmoid).
  MlModelSpec rtdetr_spec;
  rtdetr_spec.output_format = "rtdetr";
  rtdetr_spec.confidence_threshold = 0.7;
  rtdetr_spec.labels = {"cube", "cone"};

  MlTensorOutput rtdetr_out;
  rtdetr_out.transform = y5_out.transform;
  rtdetr_out.tensors = {
      MlTensor{.name = "boxes",
               .shape = {1, 2, 4},
               .float_data = {0.5f, 0.5f, 0.2f, 0.2f, 0.2f, 0.2f, 0.1f, 0.1f}},
      MlTensor{.name = "logits",
               .shape = {1, 2, 2},
               // sigmoid(3.0) ~= 0.9526 -> kept; sigmoid(-2.0) ~= 0.119 -> dropped
               .float_data = {-2.0f, 3.0f, -2.0f, -1.5f}},
  };
  ASSERT_TRUE(
      DecodeMlObjectDetections(rtdetr_out, rtdetr_spec, {}, &dets, &err))
      << err;
  ASSERT_EQ(dets.size(), 1u);
  EXPECT_EQ(dets[0].class_id, 1);
  EXPECT_EQ(dets[0].label, "cone");
  EXPECT_NEAR(dets[0].confidence, 1.0 / (1.0 + std::exp(-3.0)), kFloatTol);
}

TEST(MlPostprocessTest, TensorObjectBackendAdapterEndToEndWithStubSession) {
  auto session = CreateMlTensorSession("stub");
  ASSERT_NE(session, nullptr);
  TensorObjectBackendAdapter adapter(std::move(session));

  MlModelSpec spec;
  spec.runtime = "stub";
  spec.output_format = "yolov8";
  spec.input_width = 640;
  spec.input_height = 640;
  spec.labels = {"fuel"};
  spec.confidence_threshold = 0.5;
  spec.options = {
      {"tensors",
       nlohmann::json::array({{
           {"name", "output0"},
           {"shape", {1, 5, 1}},
           {"data", {320.0, 320.0, 128.0, 128.0, 0.88}},
       }})},
  };

  std::string err;
  ASSERT_TRUE(adapter.Load(spec, &err)) << err;
  const Frame frame = MakeSolidRgbFrame(640, 640, 120, 120, 120);
  std::vector<MlRawDetection> dets;
  ASSERT_TRUE(adapter.Infer(frame, dets, &err)) << err;
  ASSERT_EQ(dets.size(), 1u);
  EXPECT_EQ(dets[0].label, "fuel");
  EXPECT_NEAR(dets[0].confidence, 0.88, kFloatTol);
}

// ============================================================================
// Depth Map Decoder & MlDepthStage Tests
// ============================================================================

TEST(MlPostprocessTest, DecodeMlDepthMapModesQuantilesNanAndTinyPreview) {
  // 1. Metric depth map [1, 8, 8] with row gradient 1.0m .. 8.0m and a NaN at center.
  MlTensorOutput out;
  MlTensor depth_t;
  depth_t.name = "depth";
  depth_t.shape = {1, 8, 8};
  depth_t.float_data.resize(64);
  for (uint32_t y = 0; y < 8; ++y) {
    for (uint32_t x = 0; x < 8; ++x) {
      depth_t.float_data[y * 8 + x] = static_cast<float>(y + 1);
    }
  }
  // Inject NaN at center (4, 4) -> center_value must fall back to finite p50!
  depth_t.float_data[4 * 8 + 4] = std::numeric_limits<float>::quiet_NaN();
  out.tensors = {depth_t};

  DepthDecodeOptions opts;
  opts.interpretation = "metric_m";
  opts.min_depth_clamp = 0.5;
  opts.max_depth_clamp = 10.0;
  opts.generate_preview = true;
  opts.preview_width = 8;
  opts.preview_height = 8;

  DecodedDepthMap decoded;
  std::string err;
  ASSERT_TRUE(DecodeMlDepthMap(out, opts, &decoded, &err)) << err;
  EXPECT_EQ(decoded.width, 8u);
  EXPECT_EQ(decoded.height, 8u);
  EXPECT_EQ(decoded.unit, "meters");
  EXPECT_NEAR(decoded.min_value, 1.0f, kFloatTol);
  EXPECT_NEAR(decoded.max_value, 8.0f, kFloatTol);
  EXPECT_TRUE(std::isfinite(decoded.center_value));
  EXPECT_FLOAT_EQ(decoded.center_value, decoded.p50_value);
  EXPECT_LT(decoded.p10_value, decoded.p50_value);
  EXPECT_LT(decoded.p50_value, decoded.p90_value);
  ASSERT_EQ(decoded.preview_grid.size(), 64u);
  // Metric depth: row 0 (1.0m, nearest) must map brighter (255) than row 7 (8.0m, farthest = 0).
  EXPECT_GT(decoded.preview_grid[0], decoded.preview_grid[7 * 8]);

  // 2. Inverse depth polarity: larger value = closer = brighter (255).
  DepthDecodeOptions inv_opts;
  inv_opts.interpretation = "inverse_depth";
  inv_opts.preview_width = 8;
  inv_opts.preview_height = 8;
  ASSERT_TRUE(DecodeMlDepthMap(out, inv_opts, &decoded, &err)) << err;
  EXPECT_EQ(decoded.unit, "inverse_depth");
  EXPECT_GT(decoded.preview_grid[7 * 8], decoded.preview_grid[0]);

  // 3. Inverse depth to meters conversion: meters = scale / (val + shift).
  DepthDecodeOptions inv_to_m;
  inv_to_m.inverse_depth_to_meters = true;
  inv_to_m.depth_scale = 10.0;
  inv_to_m.depth_shift = 0.0;
  ASSERT_TRUE(DecodeMlDepthMap(out, inv_to_m, &decoded, &err)) << err;
  EXPECT_EQ(decoded.unit, "meters");
  EXPECT_NEAR(decoded.min_value, 10.0f / 8.0f, kFloatTol);
  EXPECT_NEAR(decoded.max_value, 10.0f / 1.0f, kFloatTol);

  // 4. Tiny 2x2 depth map (smaller than kMinDepthPreviewDimensionPx = 4) must
  //    not invoke std::clamp UB and must produce a 2x2 preview cleanly.
  MlTensorOutput tiny;
  tiny.tensors = {MlTensor{
      .name = "depth",
      .shape = {1, 2, 2},
      .float_data = {1.0f, 2.0f, 3.0f, 4.0f},
  }};
  ASSERT_TRUE(DecodeMlDepthMap(tiny, opts, &decoded, &err)) << err;
  EXPECT_EQ(decoded.preview_width, 2u);
  EXPECT_EQ(decoded.preview_height, 2u);
  EXPECT_EQ(decoded.preview_grid.size(), 4u);

  // 5. All-NaN depth map fails closed.
  MlTensorOutput all_nan;
  all_nan.tensors = {MlTensor{
      .name = "depth",
      .shape = {1, 2, 2},
      .float_data = {
          std::numeric_limits<float>::quiet_NaN(),
          std::numeric_limits<float>::infinity(),
          -std::numeric_limits<float>::infinity(),
          std::numeric_limits<float>::quiet_NaN(),
      },
  }};
  EXPECT_FALSE(DecodeMlDepthMap(all_nan, opts, &decoded, &err));
}

TEST(MlPostprocessTest, DecodeLargeDepthMapStridedQuantilesAndSparseNanFallback) {
  // Exercises the > 8,192 pixel O(N) strided nth_element quantile fast path
  // and identity-pass copy optimization.
  constexpr uint32_t kLargeW = 160;
  constexpr uint32_t kLargeH = 120;
  constexpr size_t kLargeN = static_cast<size_t>(kLargeW) * kLargeH;

  MlTensorOutput large_out;
  MlTensor depth_t;
  depth_t.name = "depth";
  depth_t.shape = {1, static_cast<int64_t>(kLargeH),
                   static_cast<int64_t>(kLargeW)};
  depth_t.float_data.resize(kLargeN);
  for (size_t i = 0; i < kLargeN; ++i) {
    depth_t.float_data[i] = static_cast<float>(i) / static_cast<float>(kLargeN - 1);
  }
  large_out.tensors = {depth_t};

  DepthDecodeOptions opts;
  opts.interpretation = "relative";
  opts.min_depth_clamp = 0.0;
  opts.max_depth_clamp = 0.0;
  opts.generate_preview = true;
  opts.preview_width = 64;
  opts.preview_height = 48;

  DecodedDepthMap decoded;
  std::string err;
  ASSERT_TRUE(DecodeMlDepthMap(large_out, opts, &decoded, &err)) << err;
  EXPECT_EQ(decoded.width, kLargeW);
  EXPECT_EQ(decoded.height, kLargeH);
  EXPECT_FLOAT_EQ(decoded.min_value, 0.0f);
  EXPECT_FLOAT_EQ(decoded.max_value, 1.0f);
  EXPECT_NEAR(decoded.p10_value, 0.10f, 0.01f);
  EXPECT_NEAR(decoded.p50_value, 0.50f, 0.01f);
  EXPECT_NEAR(decoded.p90_value, 0.90f, 0.01f);
  ASSERT_EQ(decoded.preview_grid.size(), 64u * 48u);
  EXPECT_GT(decoded.preview_grid.front(), decoded.preview_grid.back());

  // Sparse-finite fallback: only 1 finite pixel at an off-stride index.
  MlTensorOutput sparse_out;
  MlTensor sparse_t;
  sparse_t.name = "depth";
  sparse_t.shape = {1, static_cast<int64_t>(kLargeH),
                    static_cast<int64_t>(kLargeW)};
  sparse_t.float_data.assign(kLargeN, std::numeric_limits<float>::quiet_NaN());
  sparse_t.float_data[1] = 4.25f;  // index 1 is skipped by stride > 1
  sparse_out.tensors = {sparse_t};

  ASSERT_TRUE(DecodeMlDepthMap(sparse_out, opts, &decoded, &err)) << err;
  EXPECT_FLOAT_EQ(decoded.min_value, 4.25f);
  EXPECT_FLOAT_EQ(decoded.max_value, 4.25f);
  EXPECT_FLOAT_EQ(decoded.p10_value, 4.25f);
  EXPECT_FLOAT_EQ(decoded.p50_value, 4.25f);
  EXPECT_FLOAT_EQ(decoded.p90_value, 4.25f);
  EXPECT_FLOAT_EQ(decoded.center_value, 4.25f);
}

TEST(MlDepthStageTest, PlaneGradientConfigValidationAndJsonSerialization) {
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      500.0, 500.0, 32.0, 24.0, static_cast<int>(kTestFrameWidthPx),
      static_cast<int>(kTestFrameHeightPx));
  const FieldLayout layout{};
  const Frame frame =
      MakeSolidRgbFrame(kTestFrameWidthPx, kTestFrameHeightPx, 100, 120, 140,
                        /*seq=*/42, /*capture_ns=*/2'500'000'000LL);
  const StageContext ctx = MakeStageContext(frame, cam, layout);

  // Constant plane depth via stub options.depth_plane_m.
  MlDepthStage stage("mono_depth");
  stage.Configure({
      {"runtime", "stub"},
      {"output_format", "metric_m"},
      {"preview_width", 16},
      {"preview_height", 12},
      {"options",
       {{"depth_plane_m", 2.75}, {"depth_width", 32}, {"depth_height", 24}}},
  });

  FrameResult res;
  stage.Process(ctx, res);
  ASSERT_TRUE(res.depth.has_value());
  EXPECT_TRUE(res.depth->valid);
  EXPECT_EQ(res.depth->stage_id, "mono_depth");
  EXPECT_EQ(res.depth->runtime, "stub");
  EXPECT_EQ(res.depth->source_sequence_number, 42u);
  EXPECT_EQ(res.depth->source_capture_time_ns, 2'500'000'000LL);
  EXPECT_EQ(res.depth->width, 32u);
  EXPECT_EQ(res.depth->height, 24u);
  EXPECT_EQ(res.depth->unit, "meters");
  EXPECT_NEAR(res.depth->center_value, 2.75f, kFloatTol);
  EXPECT_NEAR(res.depth->min_value, 2.75f, kFloatTol);
  EXPECT_NEAR(res.depth->max_value, 2.75f, kFloatTol);
  ASSERT_NE(res.depth->values, nullptr);
  EXPECT_EQ(res.depth->values->size(), 32u * 24u);
  EXPECT_EQ(res.depth->preview_width, 16u);
  EXPECT_EQ(res.depth->preview_height, 12u);
  EXPECT_EQ(res.depth->preview_grid.size(), 16u * 12u);

  const nlohmann::json j = res.ToJson();
  ASSERT_TRUE(j.contains("depth"));
  ASSERT_TRUE(j["depth"].is_object());
  EXPECT_EQ(j["depth"]["source_sequence"].get<uint64_t>(), 42u);
  EXPECT_EQ(j["depth"]["source_capture_ns"].get<int64_t>(), 2'500'000'000LL);
  ASSERT_TRUE(j["depth"]["preview_grid"].is_array());
  EXPECT_EQ(j["depth"]["preview_grid"].size(), 16u * 12u);

  // Absent depth serializes as explicit JSON null.
  FrameResult no_depth_res;
  const nlohmann::json j_empty = no_depth_res.ToJson();
  ASSERT_TRUE(j_empty.contains("depth"));
  EXPECT_TRUE(j_empty["depth"].is_null());

  // Invalid configurations fail closed.
  EXPECT_THROW(stage.Configure({{"output_format", "yolov8"}}),
               std::invalid_argument);
  EXPECT_THROW(stage.Configure({{"depth_scale", 0.0}}), std::invalid_argument);
  EXPECT_THROW(
      stage.Configure({{"min_depth_clamp", 5.0}, {"max_depth_clamp", 2.0}}),
      std::invalid_argument);
  EXPECT_THROW(stage.Configure({{"preview_width", 2}}), std::invalid_argument);
  EXPECT_THROW(stage.Configure({{"runtime", "nonexistent_runtime"}}),
               std::invalid_argument);
  EXPECT_THROW(
      stage.Configure({{"runtime", "stub"}, {"options", {{"fail_load", true}}}}),
      std::runtime_error);
}

TEST(MlDepthStageTest, ConcurrentConfigureAndProcessIsRaceFree) {
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      200.0, 200.0, 32.0, 24.0, static_cast<int>(kTestFrameWidthPx),
      static_cast<int>(kTestFrameHeightPx));
  const FieldLayout layout{};
  const Frame frame =
      MakeSolidRgbFrame(kTestFrameWidthPx, kTestFrameHeightPx, 64, 128, 192);
  const StageContext ctx = MakeStageContext(frame, cam, layout);

  MlDepthStage stage("race_depth");
  stage.Configure({{"runtime", "stub"},
                   {"output_format", "metric_m"},
                   {"options", {{"depth_plane_m", 1.5}}}});

  std::atomic<bool> stop{false};
  std::thread reader([&]() {
    while (!stop.load(std::memory_order_acquire)) {
      FrameResult res;
      stage.Process(ctx, res);
    }
  });
  for (int i = 1; i <= 30; ++i) {
    stage.Configure({
        {"runtime", "stub"},
        {"output_format", "metric_m"},
        {"options", {{"depth_plane_m", 1.0 + 0.1 * static_cast<double>(i)}}},
    });
  }
  stop.store(true, std::memory_order_release);
  reader.join();

  FrameResult final_res;
  stage.Process(ctx, final_res);
  ASSERT_TRUE(final_res.depth.has_value());
  EXPECT_NEAR(final_res.depth->center_value, 4.0f, kFloatTol);
}

// ============================================================================
// MlObjectStage Extended Spec & Path / Runtime Security Tests
// ============================================================================

TEST(MlBackendRegistryTest, ParseMlModelSpecAndPathTraversalSecurity) {
  // Extended spec parsing round-trip.
  MlModelSpec spec;
  std::string err;
  ASSERT_TRUE(ParseMlModelSpecFromJson(
      {
          {"runtime", "coreml"},
          {"model_path", "yolo11n.mlpackage"},
          {"compute_units", "cpu_and_ne"},
          {"resize_mode", "stretch"},
          {"output_format", "yolov8"},
          {"input_width", 512},
          {"input_height", 384},
          {"input_name", "images"},
          {"output_name", "output0"},
          {"confidence_threshold", 0.35},
          {"nms_iou_threshold", 0.55},
          {"max_detections", 64},
          {"labels", {"coral", "algae"}},
          {"norm_mean", {0.485, 0.456, 0.406}},
          {"norm_std", {0.229, 0.224, 0.225}},
          {"bgr_input", true},
      },
      &spec, &err))
      << err;
  EXPECT_EQ(spec.compute_units, "cpu_and_ne");
  EXPECT_EQ(spec.resize_mode, "stretch");
  EXPECT_EQ(spec.output_format, "yolov8");
  EXPECT_EQ(spec.input_width, 512);
  EXPECT_EQ(spec.input_height, 384);
  EXPECT_EQ(spec.input_name, "images");
  EXPECT_EQ(spec.output_name, "output0");
  EXPECT_DOUBLE_EQ(spec.nms_iou_threshold, 0.55);
  EXPECT_EQ(spec.max_detections, 64);
  EXPECT_TRUE(spec.bgr_input);

  // Fail closed on invalid enums/bounds.
  EXPECT_FALSE(ParseMlModelSpecFromJson({{"compute_units", "tpu"}}, &spec, &err));
  EXPECT_FALSE(ParseMlModelSpecFromJson({{"resize_mode", "crop"}}, &spec, &err));
  EXPECT_FALSE(
      ParseMlModelSpecFromJson({{"output_format", "unknown"}}, &spec, &err));
  EXPECT_FALSE(ParseMlModelSpecFromJson({{"norm_std", {0.0, 1.0, 1.0}}}, &spec,
                                        &err));
  EXPECT_FALSE(ParseMlModelSpecFromJson({{"input_width", 8}}, &spec, &err));
  EXPECT_FALSE(
      ParseMlModelSpecFromJson({{"max_detections", 9999}}, &spec, &err));

  // MlObjectStage rejects depth-only output formats.
  MlObjectStage obj_stage("obj_check");
  EXPECT_THROW(obj_stage.Configure({{"output_format", "inverse_depth"}}),
               std::invalid_argument);

  // Extension allowlist checks (including directory bundles with trailing '/').
  EXPECT_TRUE(HasAllowedMlModelExtension("model.mlpackage"));
  EXPECT_TRUE(HasAllowedMlModelExtension("model.mlpackage/"));
  EXPECT_TRUE(HasAllowedMlModelExtension("MODEL.MLMODELC"));
  EXPECT_TRUE(HasAllowedMlModelExtension("weights.mlmodel"));
  EXPECT_TRUE(HasAllowedMlModelExtension("net.onnx"));
  EXPECT_FALSE(HasAllowedMlModelExtension("evil.dylib"));
  EXPECT_FALSE(HasAllowedMlModelExtension("notes.txt"));
  EXPECT_FALSE(HasAllowedMlModelExtension("no_extension"));

  // Safe path resolution & traversal / symlink-escape rejection.
  const std::filesystem::path saved_dir = GetDefaultModelsDirectory();
  const std::filesystem::path tmp_root = UniqueTempDir("ml_models_security");
  const std::filesystem::path models_dir = tmp_root / "models";
  const std::filesystem::path outside_file = tmp_root / "outside.mlmodel";
  std::filesystem::create_directories(models_dir);
  {
    std::ofstream ofs(outside_file);
    ofs << "dummy";
  }
  SetDefaultModelsDirectory(models_dir);

  std::filesystem::path resolved;
  ASSERT_TRUE(ResolveMlModelPath("detector.mlpackage", &resolved, &err)) << err;
  EXPECT_EQ(resolved, (models_dir / "detector.mlpackage").lexically_normal());

  ASSERT_TRUE(ResolveMlModelPath("sub/depth.mlmodelc/", &resolved, &err))
      << err;
  EXPECT_EQ(resolved, (models_dir / "sub" / "depth.mlmodelc").lexically_normal());

  ASSERT_TRUE(ResolveMlModelPath(outside_file.string(), &resolved, &err))
      << err;
  EXPECT_EQ(resolved, outside_file.lexically_normal());

  // Path traversal MUST be rejected.
  EXPECT_FALSE(ResolveMlModelPath("../outside.mlmodel", &resolved, &err));
  EXPECT_FALSE(ResolveMlModelPath("sub/../../outside.mlmodel", &resolved, &err));
  EXPECT_FALSE(
      ResolveMlModelPath((models_dir / ".." / "outside.mlmodel").string(),
                         &resolved, &err));
  EXPECT_FALSE(ResolveMlModelPath("bad\\path.mlmodel", &resolved, &err));
  EXPECT_FALSE(ResolveMlModelPath("bad.txt", &resolved, &err));
  EXPECT_FALSE(ResolveMlModelPath("", &resolved, &err));

  // Symlink escaping models_dir MUST be rejected.
  std::error_code ec;
  const std::filesystem::path escape_link = models_dir / "escape.mlmodel";
  std::filesystem::create_symlink(outside_file, escape_link, ec);
  if (!ec) {
    EXPECT_FALSE(ResolveMlModelPath("escape.mlmodel", &resolved, &err));
  }

  SetDefaultModelsDirectory(saved_dir);
  std::filesystem::remove_all(tmp_root, ec);

  // Runtime catalog reports coreml, onnx (planned), and stub.
  const auto runtimes = ListMlRuntimes();
  bool saw_coreml = false, saw_onnx = false, saw_stub = false;
  for (const auto& info : runtimes) {
    const auto rj = info.ToJson();
    EXPECT_TRUE(rj.contains("runtime"));
    EXPECT_TRUE(rj.contains("available"));
    EXPECT_TRUE(rj.contains("supported_extensions"));
    if (info.runtime == "coreml") {
      saw_coreml = true;
      EXPECT_EQ(info.available, IsCoreMlBackendAvailable());
    } else if (info.runtime == "onnx") {
      saw_onnx = true;
      EXPECT_FALSE(info.available);
    } else if (info.runtime == "stub") {
      saw_stub = true;
      EXPECT_TRUE(info.available);
    }
  }
  EXPECT_TRUE(saw_coreml);
  EXPECT_TRUE(saw_onnx);
  EXPECT_TRUE(saw_stub);
}

// ============================================================================
// VisionPipeline Parallel Sync Fork/Join & Async Newest-Wins Lane Tests
// ============================================================================

TEST(VisionPipelineParallelTest, NonAprilTagCameraSetsNoApriltagTrust) {
  PipelineConfig cfg;
  cfg.calibrated = false;
  cfg.enforce_calibrated_size = false;
  cfg.pipeline_stages = {
      PipelineStageSpec{
          .id = "depth_only",
          .kind = "ml_depth",
          .enabled = true,
          .execution_mode = "sync",
          .config = {{"runtime", "stub"},
                     {"output_format", "metric_m"},
                     {"options", {{"depth_plane_m", 3.25}}}},
      },
  };

  VisionPipeline pipeline(cfg);
  const Frame frame =
      MakeSolidRgbFrame(kTestFrameWidthPx, kTestFrameHeightPx, 80, 90, 100, 7);
  const FrameResult res = pipeline.ProcessFrame(frame);

  EXPECT_TRUE(res.success);
  EXPECT_FALSE(res.pose.valid);
  EXPECT_EQ(res.pose_trust, "no_apriltag");
  ASSERT_TRUE(res.depth.has_value());
  EXPECT_TRUE(res.depth->valid);
  EXPECT_NEAR(res.depth->center_value, 3.25f, kFloatTol);
  ASSERT_EQ(res.stage_results.size(), 1u);
  EXPECT_EQ(res.stage_results[0].stage_id, "depth_only");
  EXPECT_EQ(res.stage_results[0].kind, "ml_depth");
  EXPECT_EQ(res.stage_results[0].execution_mode, "sync");
  EXPECT_TRUE(res.stage_results[0].success);
  EXPECT_EQ(res.stage_results[0].output_count, 1u);
  EXPECT_EQ(res.stage_results[0].source_sequence_number, 7u);
}

TEST(VisionPipelineParallelTest, SyncStagesForkJoinSpeedupAndDeterministicOrder) {
  // Three sync stages with staggered delays (60ms, 15ms, 45ms):
  //   - Serial execution would take >= 120ms.
  //   - Parallel fork/join takes ~60ms (max of the three).
  //   - Output objects MUST appear in configured stage order [first, second, third]
  //     even though 'second' finishes first and 'first' finishes last.
  constexpr double kStage0DelayMs = 60.0;
  constexpr double kStage1DelayMs = 15.0;
  constexpr double kStage2DelayMs = 45.0;
  constexpr double kMaxParallelElapsedMs = 110.0;

  PipelineConfig cfg;
  cfg.calibrated = false;
  cfg.enforce_calibrated_size = false;
  cfg.pipeline_stages = {
      PipelineStageSpec{
          .id = "stage_0",
          .kind = "ml_object",
          .enabled = true,
          .execution_mode = "sync",
          .config = {{"runtime", "stub"},
                     {"options",
                      {{"delay_ms", kStage0DelayMs},
                       {"detections",
                        nlohmann::json::array({{
                            {"class_id", 0},
                            {"label", "first"},
                            {"confidence", 0.9},
                            {"bbox_norm", {0.1, 0.1, 0.1, 0.1}},
                        }})}}}},
      },
      PipelineStageSpec{
          .id = "stage_1",
          .kind = "ml_object",
          .enabled = true,
          .execution_mode = "sync",
          .config = {{"runtime", "stub"},
                     {"options",
                      {{"delay_ms", kStage1DelayMs},
                       {"detections",
                        nlohmann::json::array({{
                            {"class_id", 1},
                            {"label", "second"},
                            {"confidence", 0.9},
                            {"bbox_norm", {0.2, 0.2, 0.1, 0.1}},
                        }})}}}},
      },
      PipelineStageSpec{
          .id = "stage_2",
          .kind = "ml_object",
          .enabled = true,
          .execution_mode = "sync",
          .config = {{"runtime", "stub"},
                     {"options",
                      {{"delay_ms", kStage2DelayMs},
                       {"detections",
                        nlohmann::json::array({{
                            {"class_id", 2},
                            {"label", "third"},
                            {"confidence", 0.9},
                            {"bbox_norm", {0.3, 0.3, 0.1, 0.1}},
                        }})}}}},
      },
  };

  VisionPipeline pipeline(cfg);
  const Frame frame =
      MakeSolidRgbFrame(kTestFrameWidthPx, kTestFrameHeightPx, 100, 100, 100, 3);

  // Warm up worker threads once, then time the second parallel pass.
  (void)pipeline.ProcessFrame(frame);

  const int64_t t0 = steady_now_ns();
  const FrameResult res = pipeline.ProcessFrame(frame);
  const double elapsed_ms =
      static_cast<double>(steady_now_ns() - t0) * kMsPerNs;

  ASSERT_TRUE(res.success);
  EXPECT_EQ(res.pose_trust, "no_apriltag");
  EXPECT_LT(elapsed_ms, kMaxParallelElapsedMs)
      << "expected parallel sync fork/join (< 110 ms vs 120 ms serial), got "
      << elapsed_ms << " ms";

  ASSERT_EQ(res.objects.size(), 3u);
  EXPECT_EQ(res.objects[0].label, "first");
  EXPECT_EQ(res.objects[1].label, "second");
  EXPECT_EQ(res.objects[2].label, "third");

  ASSERT_EQ(res.stage_results.size(), 3u);
  EXPECT_EQ(res.stage_results[0].stage_id, "stage_0");
  EXPECT_EQ(res.stage_results[1].stage_id, "stage_1");
  EXPECT_EQ(res.stage_results[2].stage_id, "stage_2");
}

TEST(VisionPipelineParallelTest,
     AsyncLaneNonBlockingTimeSyncNewestWinsAndStaleness) {
  // Custom controllable stage to deterministically verify newest-wins drop,
  // exact source_sequence / source_capture_ns stamping, and Borrowed frame clone.
  struct GatedSeqStage final : public PipelineStage {
    std::string id() const override { return "gated_async"; }
    std::string kind() const override { return "gated_async"; }
    void Configure(const nlohmann::json&) override {}
    void Process(const StageContext& ctx, FrameResult& in_out) override {
      {
        std::unique_lock lock(mu);
        ++started_count;
        cv_started.notify_all();
        cv_release.wait(lock, [&]() { return release_gate; });
      }
      {
        std::lock_guard lock(mu);
        processed_sequences.push_back(ctx.frame.sequence_number());
        observed_first_pixels.push_back(ctx.frame.data()[0]);
      }
      GenericDetection d;
      d.kind = DetectionKind::kObject2D;
      d.id = static_cast<int32_t>(ctx.frame.sequence_number());
      d.label = "seq_" + std::to_string(ctx.frame.sequence_number());
      d.confidence = 0.95;
      d.bbox_norm = {0.1, 0.1, 0.2, 0.2};
      in_out.objects.push_back(std::move(d));

      DepthMapResult depth;
      depth.valid = true;
      depth.stage_id = "gated_async";
      depth.runtime = "stub";
      depth.source_sequence_number = ctx.frame.sequence_number();
      depth.source_capture_time_ns = ctx.effective_capture_ns;
      depth.width = 4;
      depth.height = 4;
      depth.unit = "meters";
      depth.center_value = static_cast<float>(ctx.frame.sequence_number());
      depth.min_value = depth.center_value;
      depth.max_value = depth.center_value;
      in_out.depth = std::move(depth);
    }

    std::mutex mu;
    std::condition_variable cv_started;
    std::condition_variable cv_release;
    bool release_gate{false};
    int started_count{0};
    std::vector<uint64_t> processed_sequences;
    std::vector<uint8_t> observed_first_pixels;
  };

  auto gated = std::make_shared<GatedSeqStage>();

  PipelineConfig cfg;
  cfg.calibrated = false;
  cfg.enforce_calibrated_size = false;
  cfg.pipeline_stages = {
      PipelineStageSpec{
          .id = "sync_obj",
          .kind = "ml_object",
          .enabled = true,
          .execution_mode = "sync",
          .config = {{"runtime", "stub"},
                     {"options",
                      {{"detections",
                        nlohmann::json::array({{
                            {"class_id", 0},
                            {"label", "sync_hit"},
                            {"confidence", 0.9},
                            {"bbox_norm", {0.2, 0.2, 0.1, 0.1}},
                        }})}}}},
      },
  };

  VisionPipeline pipeline(cfg);
  pipeline.RegisterStageFactory(
      "gated_async", [gated](const PipelineStageSpec&) { return gated; });

  std::string err;
  ASSERT_TRUE(pipeline.ConfigureStagesFromSpecs(
      {
          cfg.pipeline_stages[0],
          PipelineStageSpec{
              .id = "gated_async",
              .kind = "gated_async",
              .enabled = true,
              .execution_mode = "async",
              .max_result_age_ms = 200.0,
          },
      },
      &err))
      << err;

  // 1. Submit borrowed frame #1 while async worker is blocked on the gate.
  //    ProcessFrame MUST return immediately (non-blocking) and immediately
  //    mutating the caller's borrowed buffer afterwards must NOT race!
  std::vector<uint8_t> borrowed_buf(
      static_cast<size_t>(kTestFrameWidthPx) * kTestFrameHeightPx, 77u);
  FrameMetadata bmeta;
  bmeta.width = kTestFrameWidthPx;
  bmeta.height = kTestFrameHeightPx;
  bmeta.stride = kTestFrameWidthPx;
  bmeta.format = PixelFormat::kGray8;
  bmeta.sequence_number = 1;
  bmeta.capture_time_ns = kBaseCaptureTimeNs;

  const int64_t t0 = steady_now_ns();
  const FrameResult r1 = pipeline.ProcessFrame(
      Frame::Borrowed(bmeta, borrowed_buf.data(), borrowed_buf.size()));
  const double r1_ms = static_cast<double>(steady_now_ns() - t0) * kMsPerNs;
  // Mutate borrowed buffer right away to verify Frame::Borrowed was cloned.
  std::fill(borrowed_buf.begin(), borrowed_buf.end(), 13u);

  EXPECT_TRUE(r1.success);
  EXPECT_LT(r1_ms, 50.0);
  ASSERT_EQ(r1.objects.size(), 1u);
  EXPECT_EQ(r1.objects[0].label, "sync_hit");
  EXPECT_FALSE(r1.depth.has_value());

  // Wait for async worker to begin frame #1 (still held on gate).
  {
    std::unique_lock lock(gated->mu);
    ASSERT_TRUE(gated->cv_started.wait_for(
        lock, std::chrono::seconds(2), [&]() { return gated->started_count >= 1; }));
  }

  // 2. Flood frames #2 .. #8 while worker is still busy on frame #1.
  //    Newest-wins mailbox MUST overwrite pending jobs so intermediate frames
  //    are dropped and frame #8 is processed next.
  for (uint64_t seq = 2; seq <= 8; ++seq) {
    const Frame f = MakeSolidGrayFrame(
        kTestFrameWidthPx, kTestFrameHeightPx, static_cast<uint8_t>(seq), seq,
        kBaseCaptureTimeNs + static_cast<int64_t>(seq) * 10LL * kNsPerMs);
    const FrameResult rf = pipeline.ProcessFrame(f);
    EXPECT_TRUE(rf.success);
  }

  // Release the gate so frame #1 finishes and the worker picks up newest (#8).
  {
    std::lock_guard lock(gated->mu);
    gated->release_gate = true;
  }
  gated->cv_release.notify_all();

  // Wait for worker to finish both frame #1 and frame #8.
  const int64_t deadline = steady_now_ns() + 2LL * kNsPerS;
  while (steady_now_ns() < deadline) {
    {
      std::lock_guard lock(gated->mu);
      if (gated->processed_sequences.size() >= 2u) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }

  {
    std::lock_guard lock(gated->mu);
    ASSERT_EQ(gated->processed_sequences.size(), 2u);
    EXPECT_EQ(gated->processed_sequences[0], 1u);
    EXPECT_EQ(gated->processed_sequences[1], 8u);
    // Borrowed frame #1 was cloned before caller mutated it to 13!
    EXPECT_EQ(gated->observed_first_pixels[0], 77u);
  }

  // 3. Re-close the gate so frame #9 blocks in the async worker while frame #8
  //    publishes its completed output; ProcessFrame(f9) MUST attach frame #8's
  //    exact source_sequence_number and source_capture_time_ns without blocking.
  {
    std::lock_guard lock(gated->mu);
    gated->release_gate = false;
  }
  const int64_t frame8_cap_ns = kBaseCaptureTimeNs + 8LL * 10LL * kNsPerMs;
  FrameResult r9;
  const int64_t attach_deadline = steady_now_ns() + 2LL * kNsPerS;
  while (steady_now_ns() < attach_deadline) {
    const Frame f9 = MakeSolidGrayFrame(
        kTestFrameWidthPx, kTestFrameHeightPx, 99u, 9,
        kBaseCaptureTimeNs + 9LL * 10LL * kNsPerMs);
    r9 = pipeline.ProcessFrame(f9);
    if (r9.depth.has_value() && r9.depth->source_sequence_number == 8u) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_TRUE(r9.depth.has_value());
  EXPECT_EQ(r9.depth->source_sequence_number, 8u);
  EXPECT_EQ(r9.depth->source_capture_time_ns, frame8_cap_ns);
  ASSERT_EQ(r9.objects.size(), 2u);
  EXPECT_EQ(r9.objects[0].label, "sync_hit");
  EXPECT_EQ(r9.objects[1].label, "seq_8");
  ASSERT_EQ(r9.stage_results.size(), 2u);
  EXPECT_EQ(r9.stage_results[1].execution_mode, "async");
  EXPECT_EQ(r9.stage_results[1].source_sequence_number, 8u);
  EXPECT_EQ(r9.stage_results[1].source_capture_time_ns, frame8_cap_ns);

  // 4. Staleness expiration: jump capture timestamp forward by +920ms (> 200ms
  //    max_result_age_ms) while gate stays closed so cached frame #8 expires.
  const Frame stale_f = MakeSolidGrayFrame(
      kTestFrameWidthPx, kTestFrameHeightPx, 100u, 10,
      kBaseCaptureTimeNs + 1000LL * kNsPerMs);
  const FrameResult r_stale = pipeline.ProcessFrame(stale_f);
  EXPECT_TRUE(r_stale.success);
  EXPECT_FALSE(r_stale.depth.has_value());
  ASSERT_EQ(r_stale.objects.size(), 1u);
  EXPECT_EQ(r_stale.objects[0].label, "sync_hit");
  ASSERT_EQ(r_stale.stage_results.size(), 2u);
  EXPECT_EQ(r_stale.stage_results[1].error, "stale");

  // Unblock gate before reconfigure/destructor joins the async worker thread.
  {
    std::lock_guard lock(gated->mu);
    gated->release_gate = true;
  }
  gated->cv_release.notify_all();

  // 5. Live reconfigure from async back to sync cleanly stops & joins lane.
  ASSERT_TRUE(pipeline.ConfigureStagesFromSpecs({cfg.pipeline_stages[0]}, &err))
      << err;
}

TEST(VisionPipelineParallelTest,
     SingleCaptureBgra8SharedAcrossAprilTagMlObjectAndMlDepth) {
  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      520.0, 520.0, 320.0, 180.0, 640, 360);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.05, 0.50, 0.0, -4.0, 0.0);
  const auto T_true = MakeFieldRobotPose(2.6, 3.9, 0.12, 0.0);

  std::vector<uint8_t> gray;
  ASSERT_GE(RenderFieldTagsGray8(layout, cam, ext, T_true, gray).size(), 2u);

  // Pack the rendered AprilTag image into BGRA8 (single-capture color format).
  std::vector<uint8_t> bgra(static_cast<size_t>(640u * 360u * 4u));
  for (size_t i = 0; i < 640u * 360u; ++i) {
    bgra[i * 4u + 0u] = gray[i];
    bgra[i * 4u + 1u] = gray[i];
    bgra[i * 4u + 2u] = gray[i];
    bgra[i * 4u + 3u] = 255u;
  }
  FrameMetadata meta;
  meta.width = 640;
  meta.height = 360;
  meta.stride = 640u * 4u;
  meta.format = PixelFormat::kBgra8;
  meta.sequence_number = 15;
  meta.capture_time_ns = kBaseCaptureTimeNs;
  const Frame bgra_frame = Frame::Owned(meta, std::move(bgra));

  PipelineConfig cfg;
  cfg.detector.backend = "cpu";
  cfg.detector.min_decision_margin = 15.0;
  cfg.camera_model = cam;
  cfg.extrinsics = ext;
  cfg.layout = layout;
  cfg.pipeline_stages = {
      PipelineStageSpec{
          .id = "apriltag",
          .kind = "apriltag",
          .enabled = true,
          .execution_mode = "sync",
      },
      PipelineStageSpec{
          .id = "gamepieces",
          .kind = "ml_object",
          .enabled = true,
          .execution_mode = "sync",
          .config = {{"runtime", "stub"},
                     {"options",
                      {{"detections",
                        nlohmann::json::array({{
                            {"class_id", 0},
                            {"label", "coral"},
                            {"confidence", 0.91},
                            {"bbox_norm", {0.3, 0.4, 0.1, 0.1}},
                        }})}}}},
      },
      PipelineStageSpec{
          .id = "depth_map",
          .kind = "ml_depth",
          .enabled = true,
          .execution_mode = "sync",
          .config = {{"runtime", "stub"},
                     {"output_format", "metric_m"},
                     {"options", {{"depth_gradient", true}}}},
      },
  };

  VisionPipeline pipeline(cfg);
  const FrameResult res = pipeline.ProcessFrame(bgra_frame);
  ASSERT_TRUE(res.success) << res.error_message;
  ASSERT_TRUE(res.pose.valid);
  EXPECT_EQ(res.pose_trust, "multi_tag");
  EXPECT_GE(res.tags.size(), 2u);
  ASSERT_EQ(res.objects.size(), 1u);
  EXPECT_EQ(res.objects[0].label, "coral");
  ASSERT_TRUE(res.depth.has_value());
  EXPECT_TRUE(res.depth->valid);
  EXPECT_EQ(res.depth->source_sequence_number, 15u);
  EXPECT_EQ(res.depth->source_capture_time_ns, res.capture_time_ns);
  ASSERT_EQ(res.stage_results.size(), 3u);
  EXPECT_EQ(res.stage_results[0].stage_id, "apriltag");
  EXPECT_EQ(res.stage_results[1].stage_id, "gamepieces");
  EXPECT_EQ(res.stage_results[2].stage_id, "depth_map");

  const nlohmann::json j = res.ToJson();
  EXPECT_TRUE(j["pose"]["valid"].get<bool>());
  EXPECT_EQ(j["objects"].size(), 1u);
  EXPECT_TRUE(j["depth"].is_object());
  EXPECT_EQ(j["stage_results"].size(), 3u);
}

TEST(VisionPipelineParallelTest,
     ConcurrentProcessFrameAndStageReconfigureIsTsanClean) {
  PipelineConfig cfg;
  cfg.calibrated = false;
  cfg.enforce_calibrated_size = false;
  cfg.pipeline_stages = {
      PipelineStageSpec{
          .id = "depth_sync",
          .kind = "ml_depth",
          .enabled = true,
          .execution_mode = "sync",
          .config = {{"runtime", "stub"},
                     {"options", {{"depth_plane_m", 2.0}}}},
      },
  };
  VisionPipeline pipeline(cfg);

  const std::vector<PipelineStageSpec> async_specs = {
      PipelineStageSpec{
          .id = "obj_sync",
          .kind = "ml_object",
          .enabled = true,
          .execution_mode = "sync",
          .config = {{"runtime", "stub"},
                     {"options",
                      {{"detections",
                        nlohmann::json::array({{
                            {"class_id", 0},
                            {"label", "note"},
                            {"confidence", 0.85},
                            {"bbox_norm", {0.1, 0.1, 0.2, 0.2}},
                        }})}}}},
      },
      PipelineStageSpec{
          .id = "depth_async",
          .kind = "ml_depth",
          .enabled = true,
          .execution_mode = "async",
          .max_result_age_ms = 500.0,
          .config = {{"runtime", "stub"},
                     {"options", {{"depth_plane_m", 3.5}}}},
      },
  };

  std::atomic<bool> stop{false};
  std::thread proc([&]() {
    uint64_t seq = 1;
    while (!stop.load(std::memory_order_acquire)) {
      const uint64_t cur_seq = seq++;
      const Frame f = MakeSolidRgbFrame(
          kTestFrameWidthPx, kTestFrameHeightPx, 100, 110, 120, cur_seq,
          kBaseCaptureTimeNs + static_cast<int64_t>(cur_seq) * kNsPerMs);
      const FrameResult r = pipeline.ProcessFrame(f);
      EXPECT_TRUE(r.success);
    }
  });

  std::string err;
  for (int i = 0; i < 12; ++i) {
    ASSERT_TRUE(pipeline.ConfigureStagesFromSpecs(
        (i % 2 == 0) ? async_specs : cfg.pipeline_stages, &err))
        << err;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  stop.store(true, std::memory_order_release);
  proc.join();
}

// ============================================================================
// Native Apple Silicon CoreML Runtime Tests (macOS only)
// ============================================================================

#if defined(__APPLE__)
namespace {

// Minimal hermetic protobuf wire-format writer for synthesizing a valid CoreML
// v1 .mlmodel file in-memory without external Python/protobuf dependencies.
void AppendVarint(std::vector<uint8_t>& buf, uint64_t val) {
  while (val >= 0x80u) {
    buf.push_back(static_cast<uint8_t>((val & 0x7Fu) | 0x80u));
    val >>= 7;
  }
  buf.push_back(static_cast<uint8_t>(val));
}

void AppendTag(std::vector<uint8_t>& buf, uint32_t field_num,
               uint32_t wire_type) {
  AppendVarint(buf, (static_cast<uint64_t>(field_num) << 3) | wire_type);
}

void AppendBytesField(std::vector<uint8_t>& buf, uint32_t field_num,
                      const std::vector<uint8_t>& data) {
  AppendTag(buf, field_num, /*length_delimited=*/2u);
  AppendVarint(buf, data.size());
  buf.insert(buf.end(), data.begin(), data.end());
}

void AppendStringField(std::vector<uint8_t>& buf, uint32_t field_num,
                       std::string_view s) {
  AppendTag(buf, field_num, /*length_delimited=*/2u);
  AppendVarint(buf, s.size());
  buf.insert(buf.end(), s.begin(), s.end());
}

void AppendFloatField(std::vector<uint8_t>& buf, uint32_t field_num, float v) {
  AppendTag(buf, field_num, /*fixed32=*/5u);
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (int i = 0; i < 4; ++i) {
    buf.push_back(static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu));
  }
}

std::vector<uint8_t> BuildImageFeatureDesc(std::string_view name, int64_t width,
                                           int64_t height,
                                           uint64_t color_space) {
  // ImageFeatureType: width=1, height=2, colorSpace=3 (GRAYSCALE=10, RGB=20,
  // BGR=30, GRAYSCALE_FLOAT16=40).
  std::vector<uint8_t> img_type;
  AppendTag(img_type, 1u, 0u);
  AppendVarint(img_type, static_cast<uint64_t>(width));
  AppendTag(img_type, 2u, 0u);
  AppendVarint(img_type, static_cast<uint64_t>(height));
  AppendTag(img_type, 3u, 0u);
  AppendVarint(img_type, color_space);

  std::vector<uint8_t> feat_type;
  AppendBytesField(feat_type, 4u, img_type);  // FeatureType.imageType

  std::vector<uint8_t> feat_desc;
  AppendStringField(feat_desc, 1u, name);
  AppendBytesField(feat_desc, 3u, feat_type);
  return feat_desc;
}

// Synthesizes a valid CoreML v5 NeuralNetwork .mlmodel matching Apple's
// DepthAnythingV2 image-in (BGRA/RGB) -> image-out (GRAYSCALE_FLOAT16 L00h)
// contract so image constraint metadata & CVPixelBuffer I/O are unit-tested
// hermetically without downloaded weights.
std::vector<uint8_t> SynthesizeCoreMlImageDepthModel(int h, int w,
                                                     uint64_t in_color_space,
                                                     float scale) {
  constexpr uint64_t kCoreMlColorSpaceGrayscaleFloat16 = 40ULL;
  std::vector<uint8_t> model_desc;
  AppendBytesField(model_desc, 1u,
                   BuildImageFeatureDesc("image", w, h, in_color_space));
  AppendBytesField(
      model_desc, 10u,
      BuildImageFeatureDesc("depth", w, h, kCoreMlColorSpaceGrayscaleFloat16));

  std::vector<uint8_t> slice_params;
  AppendTag(slice_params, 1u, 0u);
  AppendVarint(slice_params, 0u);
  AppendTag(slice_params, 2u, 0u);
  AppendVarint(slice_params, 1u);
  AppendTag(slice_params, 3u, 0u);
  AppendVarint(slice_params, 1u);
  AppendTag(slice_params, 4u, 0u);
  AppendVarint(slice_params, 0u);

  std::vector<uint8_t> layer1;
  AppendStringField(layer1, 1u, "slice_c0");
  AppendStringField(layer1, 2u, "image");
  AppendStringField(layer1, 3u, "c0");
  AppendBytesField(layer1, 350u, slice_params);

  std::vector<uint8_t> linear_params;
  AppendFloatField(linear_params, 1u, scale);
  AppendFloatField(linear_params, 2u, 0.0f);
  std::vector<uint8_t> activation_params;
  AppendBytesField(activation_params, 5u, linear_params);

  std::vector<uint8_t> layer2;
  AppendStringField(layer2, 1u, "scale_depth");
  AppendStringField(layer2, 2u, "c0");
  AppendStringField(layer2, 3u, "depth");
  AppendBytesField(layer2, 130u, activation_params);

  std::vector<uint8_t> nn;
  AppendBytesField(nn, 1u, layer1);
  AppendBytesField(nn, 1u, layer2);

  std::vector<uint8_t> model;
  AppendTag(model, 1u, 0u);
  AppendVarint(model, 7u);  // specificationVersion = 7 (GRAYSCALE_FLOAT16)
  AppendBytesField(model, 2u, model_desc);
  AppendBytesField(model, 500u, nn);
  return model;
}

std::vector<uint8_t> BuildMultiArrayFeatureDesc(
    std::string_view name, const std::vector<int64_t>& shape) {
  constexpr uint64_t kCoreMlArrayDataTypeFloat32 = 65568ULL;  // 0x10020
  std::vector<uint8_t> array_type;
  for (int64_t dim : shape) {
    AppendTag(array_type, 1u, /*varint=*/0u);
    AppendVarint(array_type, static_cast<uint64_t>(dim));
  }
  AppendTag(array_type, 2u, /*varint=*/0u);
  AppendVarint(array_type, kCoreMlArrayDataTypeFloat32);

  std::vector<uint8_t> feat_type;
  AppendBytesField(feat_type, 5u, array_type);  // FeatureType.multiArrayType

  std::vector<uint8_t> feat_desc;
  AppendStringField(feat_desc, 1u, name);
  AppendBytesField(feat_desc, 3u, feat_type);
  return feat_desc;
}

// Synthesizes a valid CoreML v1 NeuralNetwork .mlmodel with a single
// ActivationLinear layer: out = alpha * in + beta over shape [3, H, W].
std::vector<uint8_t> SynthesizeCoreMlLinearModel(int h, int w, float alpha,
                                                 float beta) {
  std::vector<uint8_t> model_desc;
  AppendBytesField(model_desc, 1u,
                   BuildMultiArrayFeatureDesc("image", {3, h, w}));
  AppendBytesField(model_desc, 10u,
                   BuildMultiArrayFeatureDesc("output", {3, h, w}));

  std::vector<uint8_t> linear_params;
  AppendFloatField(linear_params, 1u, alpha);
  AppendFloatField(linear_params, 2u, beta);

  std::vector<uint8_t> activation_params;
  AppendBytesField(activation_params, 5u, linear_params);  // linear = 5

  std::vector<uint8_t> layer;
  AppendStringField(layer, 1u, "linear_scale");
  AppendStringField(layer, 2u, "image");
  AppendStringField(layer, 3u, "output");
  AppendBytesField(layer, 130u, activation_params);  // activation = 130

  std::vector<uint8_t> nn;
  AppendBytesField(nn, 1u, layer);

  std::vector<uint8_t> model;
  AppendTag(model, 1u, /*varint=*/0u);
  AppendVarint(model, 1u);  // specificationVersion = 1
  AppendBytesField(model, 2u, model_desc);
  AppendBytesField(model, 500u, nn);  // neuralNetwork = 500
  return model;
}

// Synthesizes a valid CoreML v1 NeuralNetwork .mlmodel mapping [3, H, W] RGB
// -> [1, H, W] depth via Slice(channel 0) + ActivationLinear(alpha=1, beta=bias).
std::vector<uint8_t> SynthesizeCoreMlDepthModel(int h, int w, float bias) {
  std::vector<uint8_t> model_desc;
  AppendBytesField(model_desc, 1u,
                   BuildMultiArrayFeatureDesc("image", {3, h, w}));
  AppendBytesField(model_desc, 10u,
                   BuildMultiArrayFeatureDesc("depth", {1, h, w}));

  // Layer 1: SliceLayerParams (field 350): channel 0..1, stride 1, axis=CHANNEL(0).
  std::vector<uint8_t> slice_params;
  AppendTag(slice_params, 1u, 0u);
  AppendVarint(slice_params, 0u);  // startIndex = 0
  AppendTag(slice_params, 2u, 0u);
  AppendVarint(slice_params, 1u);  // endIndex = 1
  AppendTag(slice_params, 3u, 0u);
  AppendVarint(slice_params, 1u);  // stride = 1
  AppendTag(slice_params, 4u, 0u);
  AppendVarint(slice_params, 0u);  // axis = CHANNEL_AXIS (0)

  std::vector<uint8_t> layer1;
  AppendStringField(layer1, 1u, "slice_r");
  AppendStringField(layer1, 2u, "image");
  AppendStringField(layer1, 3u, "r_plane");
  AppendBytesField(layer1, 350u, slice_params);  // slice = 350

  // Layer 2: ActivationLinear (field 130): depth = 1.0 * r_plane + bias.
  std::vector<uint8_t> linear_params;
  AppendFloatField(linear_params, 1u, 1.0f);
  AppendFloatField(linear_params, 2u, bias);
  std::vector<uint8_t> activation_params;
  AppendBytesField(activation_params, 5u, linear_params);

  std::vector<uint8_t> layer2;
  AppendStringField(layer2, 1u, "depth_bias");
  AppendStringField(layer2, 2u, "r_plane");
  AppendStringField(layer2, 3u, "depth");
  AppendBytesField(layer2, 130u, activation_params);

  std::vector<uint8_t> nn;
  AppendBytesField(nn, 1u, layer1);
  AppendBytesField(nn, 1u, layer2);

  std::vector<uint8_t> model;
  AppendTag(model, 1u, 0u);
  AppendVarint(model, 1u);  // specificationVersion = 1
  AppendBytesField(model, 2u, model_desc);
  AppendBytesField(model, 500u, nn);
  return model;
}

}  // namespace

TEST(CoreMlBackendMacOsTest, ErrorHandlingAndRealSynthesizedModelInference) {
  EXPECT_TRUE(IsCoreMlBackendAvailable());
  auto session = CreateMlTensorSession("coreml");
  ASSERT_NE(session, nullptr);
  EXPECT_EQ(session->runtime(), "coreml");
  EXPECT_NE(CreateMlBackend("coreml"), nullptr);

  // Nonexistent / traversal / corrupt models fail closed cleanly.
  MlModelSpec bad_spec;
  bad_spec.runtime = "coreml";
  bad_spec.model_path = "/nonexistent/path/model.mlpackage";
  std::string err;
  EXPECT_FALSE(session->Load(bad_spec, &err));
  EXPECT_FALSE(err.empty());

  bad_spec.model_path = "../escape.mlmodel";
  EXPECT_FALSE(session->Load(bad_spec, &err));

  const std::filesystem::path tmp_dir = UniqueTempDir("coreml_real_test");
  const std::filesystem::path corrupt_path = tmp_dir / "corrupt.mlmodel";
  {
    std::ofstream ofs(corrupt_path, std::ios::binary);
    ofs << "not a valid coreml protobuf";
  }
  bad_spec.model_path = corrupt_path.string();
  EXPECT_FALSE(session->Load(bad_spec, &err));
  EXPECT_FALSE(err.empty());

  // 1. Write synthesized valid CoreML v1 .mlmodel: out = 2.0 * in + 0.5.
  constexpr int kModelDimPx = 16;
  constexpr float kAlpha = 2.0f;
  constexpr float kBeta = 0.5f;
  const std::filesystem::path model_path = tmp_dir / "linear_scale.mlmodel";
  {
    const auto bytes =
        SynthesizeCoreMlLinearModel(kModelDimPx, kModelDimPx, kAlpha, kBeta);
    std::ofstream ofs(model_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(ofs.good());
  }

  MlModelSpec spec;
  spec.runtime = "coreml";
  spec.model_path = model_path.string();
  spec.compute_units = "cpu_only";
  spec.resize_mode = "stretch";
  spec.input_width = kModelDimPx;
  spec.input_height = kModelDimPx;

  ASSERT_TRUE(session->Load(spec, &err)) << err;
  const MlModelMeta meta = session->Metadata();
  EXPECT_EQ(meta.active_compute_units, "cpu_only");
  EXPECT_EQ(meta.resolved_model_path, model_path.lexically_normal().string());
  ASSERT_EQ(meta.inputs.size(), 1u);
  ASSERT_EQ(meta.outputs.size(), 1u);
  EXPECT_EQ(meta.inputs[0].name, "image");
  EXPECT_EQ(meta.outputs[0].name, "output");

  // Run real Apple CoreML inference on a solid RGB8 frame (255, 128, 0).
  const Frame frame = MakeSolidRgbFrame(kModelDimPx, kModelDimPx, 255, 128, 0);
  MlTensorOutput out;
  ASSERT_TRUE(session->Run(frame, &out, &err)) << err;
  EXPECT_GT(out.infer_time_us, 0.0);
  ASSERT_EQ(out.tensors.size(), 1u);
  EXPECT_EQ(out.tensors[0].name, "output");
  const size_t plane = static_cast<size_t>(kModelDimPx * kModelDimPx);
  ASSERT_EQ(out.tensors[0].float_data.size(), 3u * plane);

  // Expected: alpha * (pixel / 255.0) + beta.
  EXPECT_NEAR(out.tensors[0].float_data[0], kAlpha * 1.0f + kBeta, 1e-3f);
  EXPECT_NEAR(out.tensors[0].float_data[plane],
              kAlpha * (128.0f / 255.0f) + kBeta, 2e-3f);
  EXPECT_NEAR(out.tensors[0].float_data[2u * plane], kBeta, 1e-3f);

  // 2. End-to-end VisionPipeline + MlDepthStage on real CoreML .mlmodel
  //    (depth = R/255.0 + 1.5 -> for R=255, depth == 2.5 m).
  const std::filesystem::path depth_model_path = tmp_dir / "conv_depth.mlmodel";
  {
    const auto bytes =
        SynthesizeCoreMlDepthModel(kModelDimPx, kModelDimPx, 1.5f);
    std::ofstream ofs(depth_model_path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(bytes.data()),
              static_cast<std::streamsize>(bytes.size()));
    ASSERT_TRUE(ofs.good());
  }

  PipelineConfig pcfg;
  pcfg.calibrated = false;
  pcfg.enforce_calibrated_size = false;
  pcfg.pipeline_stages = {
      PipelineStageSpec{
          .id = "coreml_depth",
          .kind = "ml_depth",
          .enabled = true,
          .execution_mode = "sync",
          .config = {{"runtime", "coreml"},
                     {"model_path", depth_model_path.string()},
                     {"compute_units", "all"},
                     {"resize_mode", "stretch"},
                     {"output_format", "metric_m"},
                     {"preview_width", 8},
                     {"preview_height", 8}},
      },
  };

  VisionPipeline depth_pipeline(pcfg);
  const FrameResult dres = depth_pipeline.ProcessFrame(frame);
  ASSERT_TRUE(dres.success) << dres.error_message;
  EXPECT_EQ(dres.pose_trust, "no_apriltag");
  EXPECT_FALSE(dres.pose.valid);
  ASSERT_TRUE(dres.depth.has_value())
      << (dres.stage_results.empty() ? "no stage_results"
                                     : dres.stage_results[0].error);
  EXPECT_TRUE(dres.depth->valid);
  EXPECT_EQ(dres.depth->runtime, "coreml");
  EXPECT_EQ(dres.depth->width, static_cast<uint32_t>(kModelDimPx));
  EXPECT_EQ(dres.depth->height, static_cast<uint32_t>(kModelDimPx));
  EXPECT_EQ(dres.depth->unit, "meters");
  EXPECT_NEAR(dres.depth->center_value, 2.5f, 1e-2f);
  EXPECT_EQ(dres.depth->preview_width, 8u);
  EXPECT_EQ(dres.depth->preview_height, 8u);
  EXPECT_EQ(dres.depth->preview_grid.size(), 64u);

  // 3. Hermetic regression test for DepthAnythingV2-style Image-in (BGRA & RGB)
  //    -> Image-out (GRAYSCALE_FLOAT16 / L00h CVPixelBuffer) + output image
  //    Metadata() shape/dtype population.
  constexpr uint64_t kCoreMlColorSpaceRgb = 20ULL;
  constexpr uint64_t kCoreMlColorSpaceBgr = 30ULL;
  for (const uint64_t color_space :
       {kCoreMlColorSpaceBgr, kCoreMlColorSpaceRgb}) {
    const std::filesystem::path img_depth_path =
        tmp_dir / ("img_depth_" + std::to_string(color_space) + ".mlmodel");
    {
      const auto bytes = SynthesizeCoreMlImageDepthModel(
          kModelDimPx, kModelDimPx, color_space, 1.0f / 255.0f);
      std::ofstream ofs(img_depth_path, std::ios::binary);
      ofs.write(reinterpret_cast<const char*>(bytes.data()),
                static_cast<std::streamsize>(bytes.size()));
      ASSERT_TRUE(ofs.good());
    }
    auto img_session = CreateMlTensorSession("coreml");
    ASSERT_NE(img_session, nullptr);
    MlModelSpec img_spec;
    img_spec.runtime = "coreml";
    img_spec.model_path = img_depth_path.string();
    img_spec.compute_units = "cpu_only";
    img_spec.resize_mode = "stretch";
    ASSERT_TRUE(img_session->Load(img_spec, &err)) << err;

    const MlModelMeta img_meta = img_session->Metadata();
    ASSERT_EQ(img_meta.inputs.size(), 1u);
    ASSERT_EQ(img_meta.outputs.size(), 1u);
    EXPECT_TRUE(img_meta.inputs[0].is_image);
    EXPECT_EQ(img_meta.inputs[0].dtype, MlDType::kUInt8);
    EXPECT_EQ(img_meta.inputs[0].shape,
              (std::vector<int64_t>{1, 3, kModelDimPx, kModelDimPx}));
    EXPECT_TRUE(img_meta.outputs[0].is_image);
    EXPECT_EQ(img_meta.outputs[0].dtype, MlDType::kFloat16);
    EXPECT_EQ(img_meta.outputs[0].shape,
              (std::vector<int64_t>{1, 1, kModelDimPx, kModelDimPx}));

    // Frame has R=255, G=128, B=0:
    //   BGR model channel 0 = B (0/255 = 0.0); RGB model channel 0 = R (255/255 = 1.0).
    MlTensorOutput img_out;
    ASSERT_TRUE(img_session->Run(frame, &img_out, &err)) << err;
    ASSERT_EQ(img_out.tensors.size(), 1u);
    EXPECT_EQ(img_out.tensors[0].name, "depth");
    EXPECT_EQ(img_out.tensors[0].shape,
              (std::vector<int64_t>{1, kModelDimPx, kModelDimPx}));
    ASSERT_EQ(img_out.tensors[0].float_data.size(),
              static_cast<size_t>(kModelDimPx * kModelDimPx));
    const float expected_c0 =
        (color_space == kCoreMlColorSpaceRgb) ? 1.0f : 0.0f;
    EXPECT_NEAR(img_out.tensors[0].float_data[0], expected_c0, 2e-2f);
  }

  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
}

// Optional real-model smoke test gated by THEIA_REAL_DEPTH_MODEL_PATH so
// standard `bazel test //...` remains 100% hermetic and never requires
// downloaded weights on disk.
TEST(CoreMlBackendMacOsTest, RealDepthAnythingV2SmokeTestIfEnvSet) {
  const char* model_env = std::getenv("THEIA_REAL_DEPTH_MODEL_PATH");
  if (!model_env || model_env[0] == '\0') {
    GTEST_SKIP() << "THEIA_REAL_DEPTH_MODEL_PATH not set (hermetic default)";
  }

  const std::filesystem::path model_path(model_env);
  ASSERT_TRUE(std::filesystem::exists(model_path))
      << "model not found: " << model_path;

  // Build a non-trivial 640x480 RGB8 synthetic scene (bright close foreground
  // block in lower half + darker distant background in upper half).
  constexpr uint32_t kSceneW = 640u;
  constexpr uint32_t kSceneH = 480u;
  FrameMetadata meta;
  meta.width = kSceneW;
  meta.height = kSceneH;
  meta.stride = kSceneW * 3u;
  meta.format = PixelFormat::kRgb8;
  meta.sequence_number = 1u;
  meta.capture_time_ns = kBaseCaptureTimeNs;
  std::vector<uint8_t> pixels(static_cast<size_t>(kSceneW) * kSceneH * 3u, 0u);
  for (uint32_t y = 0; y < kSceneH; ++y) {
    for (uint32_t x = 0; x < kSceneW; ++x) {
      const size_t off = (static_cast<size_t>(y) * kSceneW + x) * 3u;
      const bool in_box = (x >= 200u && x < 440u && y >= 220u && y < 440u);
      pixels[off + 0u] = in_box ? 210u : static_cast<uint8_t>(40u + y / 4u);
      pixels[off + 1u] = in_box ? 140u : static_cast<uint8_t>(60u + y / 5u);
      pixels[off + 2u] = in_box ? 70u : static_cast<uint8_t>(110u + y / 6u);
    }
  }
  const Frame scene = Frame::Owned(meta, std::move(pixels));

  for (const std::string& cu : {"all", "cpu_and_ne"}) {
    auto session = CreateMlTensorSession("coreml");
    ASSERT_NE(session, nullptr);

    MlModelSpec spec;
    spec.runtime = "coreml";
    spec.model_path = model_path.string();
    spec.compute_units = cu;
    spec.resize_mode = "stretch";
    spec.output_format = "inverse_depth";

    std::string err;
    const int64_t t_load0 = steady_now_ns();
    ASSERT_TRUE(session->Load(spec, &err))
        << "compute_units=" << cu << " err=" << err;
    const double load_ms =
        static_cast<double>(steady_now_ns() - t_load0) * kMsPerNs;

    const MlModelMeta m = session->Metadata();
    std::fprintf(stderr,
                 "[CoreML Smoke] cu=%s load_ms=%.2f path=%s inputs=%zu outputs=%zu\n",
                 cu.c_str(), load_ms, m.resolved_model_path.c_str(),
                 m.inputs.size(), m.outputs.size());
    for (const auto& inp : m.inputs) {
      std::fprintf(stderr, "  input: name=%s is_image=%d dtype=%u shape=[",
                   inp.name.c_str(), inp.is_image ? 1 : 0,
                   static_cast<unsigned>(inp.dtype));
      for (size_t i = 0; i < inp.shape.size(); ++i) {
        std::fprintf(stderr, "%s%lld", i ? "," : "",
                     static_cast<long long>(inp.shape[i]));
      }
      std::fprintf(stderr, "]\n");
    }
    for (const auto& outd : m.outputs) {
      std::fprintf(stderr, "  output: name=%s is_image=%d dtype=%u shape=[",
                   outd.name.c_str(), outd.is_image ? 1 : 0,
                   static_cast<unsigned>(outd.dtype));
      for (size_t i = 0; i < outd.shape.size(); ++i) {
        std::fprintf(stderr, "%s%lld", i ? "," : "",
                     static_cast<long long>(outd.shape[i]));
      }
      std::fprintf(stderr, "]\n");
    }

    // Warm up 1 run, then benchmark 5 runs.
    MlTensorOutput warm_out;
    ASSERT_TRUE(session->Run(scene, &warm_out, &err))
        << "warmup failed cu=" << cu << " err=" << err;
    ASSERT_FALSE(warm_out.tensors.empty());

    double sum_ms = 0.0;
    double min_ms = 1e9;
    constexpr int kBenchRuns = 5;
    for (int i = 0; i < kBenchRuns; ++i) {
      MlTensorOutput run_out;
      ASSERT_TRUE(session->Run(scene, &run_out, &err)) << err;
      const double ms = run_out.infer_time_us / kUsPerMs;
      sum_ms += ms;
      min_ms = std::min(min_ms, ms);
    }
    std::fprintf(stderr,
                 "  session->Run: warm=%.2f ms avg(%d)=%.2f ms min=%.2f ms "
                 "out_tensor=%s shape=[",
                 warm_out.infer_time_us / kUsPerMs, kBenchRuns,
                 sum_ms / kBenchRuns, min_ms,
                 warm_out.tensors[0].name.c_str());
    for (size_t i = 0; i < warm_out.tensors[0].shape.size(); ++i) {
      std::fprintf(stderr, "%s%lld", i ? "," : "",
                   static_cast<long long>(warm_out.tensors[0].shape[i]));
    }
    std::fprintf(stderr, "] elems=%zu\n", warm_out.tensors[0].float_data.size());
  }

  // End-to-end VisionPipeline + MlDepthStage test with the real model.
  PipelineConfig pcfg;
  pcfg.calibrated = false;
  pcfg.enforce_calibrated_size = false;
  pcfg.pipeline_stages = {
      PipelineStageSpec{
          .id = "depth_anything_v2",
          .kind = "ml_depth",
          .enabled = true,
          .execution_mode = "sync",
          .config = {{"runtime", "coreml"},
                     {"model_path", model_path.string()},
                     {"compute_units", "cpu_and_ne"},
                     {"resize_mode", "stretch"},
                     {"output_format", "inverse_depth"},
                     {"preview_width", 48},
                     {"preview_height", 27}},
      },
  };
  VisionPipeline pipeline(pcfg);
  const FrameResult res = pipeline.ProcessFrame(scene);
  ASSERT_TRUE(res.success) << res.error_message;
  ASSERT_TRUE(res.depth.has_value())
      << (res.stage_results.empty() ? "no stage_results"
                                    : res.stage_results[0].error);
  EXPECT_TRUE(res.depth->valid);
  EXPECT_EQ(res.depth->runtime, "coreml");
  EXPECT_EQ(res.depth->unit, "inverse_depth");
  EXPECT_GT(res.depth->width, 0u);
  EXPECT_GT(res.depth->height, 0u);
  EXPECT_TRUE(std::isfinite(res.depth->min_value));
  EXPECT_TRUE(std::isfinite(res.depth->max_value));
  EXPECT_TRUE(std::isfinite(res.depth->center_value));
  EXPECT_GT(res.depth->max_value, res.depth->min_value);
  EXPECT_EQ(res.depth->preview_grid.size(), 48u * 27u);
  std::fprintf(stderr,
               "[MlDepthStage Smoke] %ux%u unit=%s min=%.4f p10=%.4f p50=%.4f "
               "p90=%.4f max=%.4f center=%.4f infer=%.2f ms total=%.2f ms\n",
               res.depth->width, res.depth->height, res.depth->unit.c_str(),
               res.depth->min_value, res.depth->p10_value, res.depth->p50_value,
               res.depth->p90_value, res.depth->max_value,
               res.depth->center_value, res.depth->infer_time_us / kUsPerMs,
               res.process_time_us / kUsPerMs);
}
#endif

// ============================================================================
// Per-Stage target_fps Rate Limiting, actual_fps Telemetry & Depth valid_roi
// ============================================================================

TEST(VisionPipelineRateLimitTest, StageSpecTargetFpsPersistenceAndValidation) {
  // Omitted target_fps defaults cleanly to 0.0 (unlimited / full camera FPS).
  PipelineStageSpec parsed;
  std::string err;
  ASSERT_TRUE(PipelineStageSpecFromJson(
      {{"id", "depth"}, {"kind", "ml_depth"}, {"execution_mode", "async"}},
      &parsed, &err))
      << err;
  EXPECT_DOUBLE_EQ(parsed.target_fps, 0.0);
  EXPECT_DOUBLE_EQ(parsed.ToJson()["target_fps"].get<double>(), 0.0);

  // Valid target_fps round-trips through ToJson / FromJson.
  ASSERT_TRUE(PipelineStageSpecFromJson(
      {{"id", "depth"},
       {"kind", "ml_depth"},
       {"execution_mode", "async"},
       {"target_fps", 15.0}},
      &parsed, &err))
      << err;
  EXPECT_DOUBLE_EQ(parsed.target_fps, 15.0);
  EXPECT_DOUBLE_EQ(parsed.ToJson()["target_fps"].get<double>(), 15.0);

  // Out-of-range / non-finite / wrong-type target_fps fails closed.
  EXPECT_FALSE(PipelineStageSpecFromJson(
      {{"id", "d"}, {"kind", "ml_depth"}, {"target_fps", -1.0}}, &parsed, &err));
  EXPECT_FALSE(PipelineStageSpecFromJson(
      {{"id", "d"}, {"kind", "ml_depth"}, {"target_fps", 241.0}}, &parsed, &err));
  EXPECT_FALSE(PipelineStageSpecFromJson(
      {{"id", "d"}, {"kind", "ml_depth"}, {"target_fps", "fast"}}, &parsed, &err));

  PipelineStageSpec bad_spec;
  bad_spec.id = "d";
  bad_spec.kind = "ml_depth";
  bad_spec.target_fps = 500.0;
  EXPECT_FALSE(ValidatePipelineStageSpec(bad_spec, &err));
}

TEST(VisionPipelineRateLimitTest,
     PerStageTargetFpsThrottlesAsyncAndSyncWithoutBlockingFastStage) {
  struct CountingStage final : public PipelineStage {
    CountingStage(std::string sid, std::string skind, bool emit_depth)
        : sid_(std::move(sid)),
          skind_(std::move(skind)),
          emit_depth_(emit_depth) {}
    std::string id() const override { return sid_; }
    std::string kind() const override { return skind_; }
    void Configure(const nlohmann::json&) override {}
    void Process(const StageContext& ctx, FrameResult& in_out) override {
      const uint64_t n = calls.fetch_add(1, std::memory_order_acq_rel) + 1u;
      if (emit_depth_) {
        DepthMapResult d;
        d.valid = true;
        d.stage_id = sid_;
        d.runtime = "stub";
        d.source_sequence_number = ctx.frame.sequence_number();
        d.source_capture_time_ns = ctx.effective_capture_ns;
        d.width = 16;
        d.height = 12;
        d.unit = "inverse_depth";
        d.valid_roi_x = 0.0;
        d.valid_roi_y = 0.125;
        d.valid_roi_w = 1.0;
        d.valid_roi_h = 0.75;
        d.values = std::make_shared<const std::vector<float>>(16u * 12u, 0.5f);
        in_out.depth = std::move(d);
      } else {
        GenericDetection det;
        det.kind = DetectionKind::kObject2D;
        det.id = static_cast<int32_t>(n);
        det.label = sid_;
        det.confidence = 0.9;
        in_out.objects.push_back(std::move(det));
      }
      {
        std::lock_guard lock(mu);
        seen_seqs.push_back(ctx.frame.sequence_number());
      }
      cv.notify_all();
    }

    std::atomic<uint64_t> calls{0};
    mutable std::mutex mu;
    std::condition_variable cv;
    std::vector<uint64_t> seen_seqs;

   private:
    std::string sid_;
    std::string skind_;
    bool emit_depth_{false};
  };

  auto fast_sync = std::make_shared<CountingStage>("fast_sync", "fast_sync", false);
  auto slow_sync = std::make_shared<CountingStage>("slow_sync", "slow_sync", false);
  auto slow_async =
      std::make_shared<CountingStage>("slow_async", "slow_async", true);

  PipelineConfig cfg;
  cfg.calibrated = false;
  cfg.enforce_calibrated_size = false;
  cfg.correct_capture_midpoint = false;
  cfg.pipeline_stages = {
      PipelineStageSpec{
          .id = "init_stub",
          .kind = "ml_depth",
          .enabled = true,
          .config = {{"runtime", "stub"}},
      },
  };

  VisionPipeline pipeline(cfg);
  pipeline.RegisterStageFactory(
      "fast_sync", [&](const PipelineStageSpec&) { return fast_sync; });
  pipeline.RegisterStageFactory(
      "slow_sync", [&](const PipelineStageSpec&) { return slow_sync; });
  pipeline.RegisterStageFactory(
      "slow_async", [&](const PipelineStageSpec&) { return slow_async; });

  const std::vector<PipelineStageSpec> rate_specs = {
      PipelineStageSpec{
          .id = "fast_sync",
          .kind = "fast_sync",
          .enabled = true,
          .execution_mode = "sync",
          .target_fps = 0.0,  // full camera FPS
      },
      PipelineStageSpec{
          .id = "slow_sync",
          .kind = "slow_sync",
          .enabled = true,
          .execution_mode = "sync",
          .max_result_age_ms = 500.0,
          .target_fps = 10.0,  // 100 ms min interval
      },
      PipelineStageSpec{
          .id = "slow_async",
          .kind = "slow_async",
          .enabled = true,
          .execution_mode = "async",
          .max_result_age_ms = 500.0,
          .target_fps = 10.0,  // 100 ms min interval
      },
  };
  std::string err;
  ASSERT_TRUE(pipeline.ConfigureStagesFromSpecs(rate_specs, &err)) << err;

  // Push 20 frames spaced 20 ms apart (50 Hz capture rate -> 380 ms total):
  //   - fast_sync (target_fps=0): MUST execute all 20 frames!
  //   - slow_sync (target_fps=10, 100 ms): executes at t=0, 100, 200, 300 ms = 4 times!
  //   - slow_async (target_fps=10, 100 ms): dispatches at t=0, 100, 200, 300 ms = 4 times!
  constexpr int kTotalFrames = 20;
  constexpr int64_t kFrameStepNs = 20LL * kNsPerMs;
  FrameResult last_res;
  for (int i = 0; i < kTotalFrames; ++i) {
    const Frame f = MakeSolidRgbFrame(
        kTestFrameWidthPx, kTestFrameHeightPx, 80, 90, 100,
        static_cast<uint64_t>(i + 1),
        kBaseCaptureTimeNs + static_cast<int64_t>(i) * kFrameStepNs);
    last_res = pipeline.ProcessFrame(f);
    ASSERT_TRUE(last_res.success);
    // Both fast_sync AND slow_sync (fresh or cached within 500 ms) must appear
    // in objects on every single frame!
    EXPECT_EQ(last_res.objects.size(), 2u);
    if (i == 0 || i == 5 || i == 10 || i == 15) {
      // Wait for async dispatch to complete so newest-wins doesn't coalesce
      // dispatched jobs before we count them.
      const uint64_t expected_calls = static_cast<uint64_t>(i / 5 + 1);
      std::unique_lock lock(slow_async->mu);
      ASSERT_TRUE(slow_async->cv.wait_for(
          lock, std::chrono::seconds(2),
          [&]() { return slow_async->calls.load() >= expected_calls; }));
    }
  }

  EXPECT_EQ(fast_sync->calls.load(), static_cast<uint64_t>(kTotalFrames));
  EXPECT_EQ(slow_sync->calls.load(), 4u);
  EXPECT_EQ(slow_async->calls.load(), 4u);

  // Verify JSON serialization of actual_fps and valid_roi.
  const nlohmann::json rj = last_res.ToJson();
  ASSERT_TRUE(rj["stage_results"].is_array());
  ASSERT_EQ(rj["stage_results"].size(), 3u);
  for (const auto& sr : rj["stage_results"]) {
    EXPECT_TRUE(sr.contains("actual_fps"));
    EXPECT_GT(sr["actual_fps"].get<double>(), 0.0);
  }
  ASSERT_TRUE(rj["depth"].is_object());
  ASSERT_TRUE(rj["depth"]["valid_roi"].is_array());
  ASSERT_EQ(rj["depth"]["valid_roi"].size(), 4u);
  EXPECT_DOUBLE_EQ(rj["depth"]["valid_roi"][0].get<double>(), 0.0);
  EXPECT_DOUBLE_EQ(rj["depth"]["valid_roi"][1].get<double>(), 0.125);
  EXPECT_DOUBLE_EQ(rj["depth"]["valid_roi"][2].get<double>(), 1.0);
  EXPECT_DOUBLE_EQ(rj["depth"]["valid_roi"][3].get<double>(), 0.75);
}

TEST(MlDepthStageTest, PopulatesValidRoiAndAutoResolvesDepthAnythingPolarity) {
  struct LetterboxMockSession final : public MlTensorSession {
    std::string name() const override { return "mock-letterbox"; }
    std::string runtime() const override { return "stub"; }
    bool Load(const MlModelSpec&, std::string*) override { return true; }
    bool Run(const Frame& frame, MlTensorOutput* out, std::string*) override {
      out->transform = ComputeMlLetterboxTransform(
          frame.width(), frame.height(), 64, 48, MlResizeMode::kLetterbox);
      MlTensor t;
      t.name = "depth";
      t.shape = {1, 48, 64};
      t.float_data.assign(64u * 48u, 0.5f);
      out->tensors = {std::move(t)};
      return true;
    }
    MlModelMeta Metadata() const override { return {}; }
  };

  auto mock = std::make_shared<LetterboxMockSession>();
  MlDepthStage stage("depth_roi", mock);
  // Leaving output_format="auto" with a DepthAnythingV2 model_path must
  // auto-resolve unit="inverse_depth" so SLAM & 2D heatmaps have right polarity!
  stage.Configure({
      {"runtime", "stub"},
      {"model_path", "DepthAnythingV2SmallF16.mlpackage"},
      {"output_format", "auto"},
  });

  // 64x36 (16:9) letterboxed into 64x48 (4:3): pad_y = 6 px => valid_roi_y = 0.125, valid_roi_h = 0.75.
  const Frame frame = MakeSolidRgbFrame(64, 36, 100, 120, 140, 11);
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      100.0, 100.0, 32.0, 18.0, 64, 36);
  const FieldLayout layout{};
  FrameResult res;
  stage.Process(MakeStageContext(frame, cam, layout), res);

  ASSERT_TRUE(res.depth.has_value());
  EXPECT_TRUE(res.depth->valid);
  EXPECT_EQ(res.depth->unit, "inverse_depth");
  EXPECT_NEAR(res.depth->valid_roi_x, 0.0, kDoubleTol);
  EXPECT_NEAR(res.depth->valid_roi_y, 0.125, kDoubleTol);
  EXPECT_NEAR(res.depth->valid_roi_w, 1.0, kDoubleTol);
  EXPECT_NEAR(res.depth->valid_roi_h, 0.75, kDoubleTol);

  // Leaving output_format="auto" with a YOLO26-depth metric checkpoint must
  // auto-resolve unit="meters" so SlamMapper uses metric depth directly.
  MlDepthStage metric_stage("yolo26_depth_auto", mock);
  metric_stage.Configure({
      {"runtime", "stub"},
      {"model_path", "yolo26n-depth-768x576-f16.mlpackage"},
      {"output_format", "auto"},
  });
  FrameResult metric_res;
  metric_stage.Process(MakeStageContext(frame, cam, layout), metric_res);
  ASSERT_TRUE(metric_res.depth.has_value());
  EXPECT_TRUE(metric_res.depth->valid);
  EXPECT_EQ(metric_res.depth->unit, "meters");

  // Ancestor-directory immunity: parent directories containing "yolo"/"midas"/
  // "dpt" (and trailing slashes on .mlpackage/) must NOT confuse basename
  // auto-polarity detection.
  MlDepthStage path_stage("path_basename_check", mock);
  path_stage.Configure({
      {"runtime", "stub"},
      {"model_path",
       "/Users/yolo_dev/models/DepthAnythingV2SmallF16.mlpackage/"},
  });
  FrameResult dir_res;
  path_stage.Process(MakeStageContext(frame, cam, layout), dir_res);
  ASSERT_TRUE(dir_res.depth.has_value());
  EXPECT_EQ(dir_res.depth->unit, "inverse_depth");

  // Partial Configure() hot-swap with output_format="auto" must re-evaluate
  // auto-polarity cleanly: DepthAnythingV2 -> yolo26n-depth -> unknown!
  path_stage.Configure({
      {"model_path",
       "/Users/midas/dpt/models/yolo26n-depth-768x576-f16.mlpackage/"},
  });
  FrameResult swap_metric_res;
  path_stage.Process(MakeStageContext(frame, cam, layout), swap_metric_res);
  ASSERT_TRUE(swap_metric_res.depth.has_value());
  EXPECT_EQ(swap_metric_res.depth->unit, "meters");

  path_stage.Configure({
      {"model_path", "/Users/yolo_dev/midas/custom_unknown.mlpackage"},
  });
  FrameResult swap_unknown_res;
  path_stage.Process(MakeStageContext(frame, cam, layout), swap_unknown_res);
  ASSERT_TRUE(swap_unknown_res.depth.has_value());
  EXPECT_EQ(swap_unknown_res.depth->unit, "relative");

  // Explicit output_format override MUST remain sticky across partial swaps.
  path_stage.Configure({
      {"output_format", "metric_m"},
  });
  path_stage.Configure({
      {"model_path", "DepthAnythingV2SmallF16.mlpackage"},
  });
  FrameResult explicit_res;
  path_stage.Process(MakeStageContext(frame, cam, layout), explicit_res);
  ASSERT_TRUE(explicit_res.depth.has_value());
  EXPECT_EQ(explicit_res.depth->unit, "meters");
}

TEST(MlPostprocessTest, Wave4OddWidthYuyvOverflowRtDetrAliasingAndZeroDetections) {
  // 1. Odd-width YUYV frame preprocesses safely without OOB chroma read.
  {
    FrameMetadata meta;
    meta.width = 5;
    meta.height = 4;
    meta.stride = 10;
    meta.format = PixelFormat::kYuyv;
    std::vector<uint8_t> buf(40, 128u);
    const Frame f = Frame::Owned(meta, std::move(buf));
    std::vector<uint8_t> bgra;
    std::vector<float> tensor;
    MlLetterboxTransform tf;
    std::string err;
    ASSERT_TRUE(PreprocessFrameToBgra8(f, 16, 16, MlResizeMode::kStretch, &bgra,
                                       &tf, &err))
        << err;
    ASSERT_TRUE(PreprocessFrameToFloatTensor(
        f, 16, 16, MlResizeMode::kStretch, {0.0, 0.0, 0.0}, {1.0, 1.0, 1.0},
        /*bgr_input=*/false, /*nchw=*/true, &tensor, &tf, &err))
        << err;
    EXPECT_EQ(bgra[0], 128u);
    EXPECT_EQ(bgra[1], 128u);
    EXPECT_EQ(bgra[2], 128u);
  }

  // 2. MlTensor::ElementCount() returns 0 on multiplication overflow.
  {
    MlTensor huge;
    huge.shape = {int64_t{1} << 40, int64_t{1} << 40};
    EXPECT_EQ(huge.ElementCount(), 0u);
  }

  // 3. RT-DETR with only a "boxes" tensor MUST NOT alias scores = boxes.
  {
    MlModelSpec spec;
    spec.output_format = "rtdetr";
    MlTensorOutput out;
    MlTensor boxes;
    boxes.name = "boxes";
    boxes.shape = {1, 2, 4};
    boxes.float_data = {0.5f, 0.5f, 0.2f, 0.2f, 0.2f, 0.2f, 0.1f, 0.1f};
    out.tensors.push_back(boxes);
    std::vector<MlRawDetection> dets;
    std::string err;
    EXPECT_FALSE(DecodeMlObjectDetections(out, spec, {}, &dets, &err));
  }

  // 4. Valid 0-detection dynamic tensors succeed with empty detections.
  {
    MlModelSpec rt_spec;
    rt_spec.output_format = "rtdetr";
    MlTensorOutput rt_out;
    rt_out.tensors.push_back(MlTensor{.name = "boxes", .shape = {1, 0, 4}});
    rt_out.tensors.push_back(MlTensor{.name = "scores", .shape = {1, 0, 80}});
    std::vector<MlRawDetection> dets;
    std::string err;
    ASSERT_TRUE(DecodeMlObjectDetections(rt_out, rt_spec, {}, &dets, &err))
        << err;
    EXPECT_TRUE(dets.empty());

    MlModelSpec y8_spec;
    y8_spec.output_format = "yolov8";
    MlTensorOutput y8_out;
    y8_out.tensors.push_back(MlTensor{.name = "out", .shape = {1, 84, 0}});
    ASSERT_TRUE(DecodeMlObjectDetections(y8_out, y8_spec, {}, &dets, &err))
        << err;
    EXPECT_TRUE(dets.empty());

    MlModelSpec y5_spec;
    y5_spec.output_format = "yolov5";
    MlTensorOutput y5_out;
    y5_out.tensors.push_back(MlTensor{.name = "out", .shape = {1, 0, 85}});
    ASSERT_TRUE(DecodeMlObjectDetections(y5_out, y5_spec, {}, &dets, &err))
        << err;
    EXPECT_TRUE(dets.empty());
  }

  // 5. Subnormal positive target_fps (< 0.01 Hz) is rejected fail-closed.
  EXPECT_TRUE(IsValidStageTargetFps(0.0));
  EXPECT_TRUE(IsValidStageTargetFps(0.01));
  EXPECT_FALSE(IsValidStageTargetFps(1e-9));
  EXPECT_FALSE(IsValidStageTargetFps(-1.0));
}

}  // namespace
}  // namespace vision
