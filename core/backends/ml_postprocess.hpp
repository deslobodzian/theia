#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include "core/frame.hpp"
#include "core/ml_backend.hpp"

namespace vision {

// Computes letterbox or stretch coordinate mapping between source frame and
// model input dimensions.
MlLetterboxTransform ComputeMlLetterboxTransform(uint32_t src_w, uint32_t src_h,
                                                 int dst_w, int dst_h,
                                                 MlResizeMode mode) noexcept;

// Maps a bounding box [x1, y1, x2, y2] in model input space (either pixels or
// normalized [0, 1]) back to normalized [x, y, w, h] in source frame space.
std::array<double, 4> MapMlBoxToSourceNorm(
    double x1, double y1, double x2, double y2, bool coords_normalized,
    const MlLetterboxTransform& tf) noexcept;

// Converts any supported Frame pixel format (Gray8, RGB8, BGR8, BGRA8, YUYV)
// into a resized RGB (or BGR) float32 tensor in NCHW or NHWC layout with
// per-channel (pixel/255.0 - mean) / std normalization.
bool PreprocessFrameToFloatTensor(const Frame& frame, int dst_w, int dst_h,
                                  MlResizeMode mode,
                                  const std::array<double, 3>& mean,
                                  const std::array<double, 3>& std_dev,
                                  bool bgr_input, bool nchw,
                                  std::vector<float>* out,
                                  MlLetterboxTransform* tf_out,
                                  std::string* error = nullptr);

// Converts any supported Frame pixel format to contiguous 32-bit BGRA8 bytes
// of size (dst_w * dst_h * 4) using bilinear interpolation and letterbox/stretch.
bool PreprocessFrameToBgra8(const Frame& frame, int dst_w, int dst_h,
                            MlResizeMode mode, std::vector<uint8_t>* out,
                            MlLetterboxTransform* tf_out,
                            std::string* error = nullptr);

// Decodes 2D object detections from raw ML tensor outputs (CoreML NMS,
// YOLOv8/v11, YOLOv5, RT-DETR, or pre-decoded native detections) and applies
// class-aware greedy NMS + confidence/finiteness filtering.
bool DecodeMlObjectDetections(const MlTensorOutput& output,
                              const MlModelSpec& spec,
                              const std::vector<std::string>& embedded_labels,
                              std::vector<MlRawDetection>* out,
                              std::string* error = nullptr);

struct DecodedDepthMap {
  uint32_t width{0};
  uint32_t height{0};
  std::string unit{"relative"};
  float min_value{0.0f};
  float max_value{0.0f};
  float center_value{0.0f};
  float p10_value{0.0f};
  float p50_value{0.0f};
  float p90_value{0.0f};
  std::vector<float> values;
  uint32_t preview_width{0};
  uint32_t preview_height{0};
  // Row-major uint8 values in [0, 255] where 255 = nearest, 0 = farthest.
  std::vector<uint8_t> preview_grid;
};

struct DepthDecodeOptions {
  // "auto", "inverse_depth", "metric_m", "relative"
  std::string interpretation{"auto"};
  std::string output_name;
  // Optional affine mapping: out = value * scale + shift (or metric conversion
  // when inverse_depth_to_meters is true: meters = scale / (value + shift)).
  double depth_scale{1.0};
  double depth_shift{0.0};
  bool inverse_depth_to_meters{false};
  // Clamping range for finite depth outputs.
  double min_depth_clamp{0.0};
  double max_depth_clamp{0.0};  // <= 0 disables upper clamp
  bool generate_preview{true};
  uint32_t preview_width{kDefaultDepthPreviewWidthPx};
  uint32_t preview_height{kDefaultDepthPreviewHeightPx};
};

// Resizes a contiguous float tensor output buffer in a C++ -O3 translation unit
// (avoids slow element-by-element libc++ zero-init loops in fastbuild ObjC++).
void ResizeMlFloatBuffer(std::vector<float>* out, size_t count);

// Decodes a dense 2D monocular depth map from raw ML tensor outputs, computes
// robust summary quantiles, and optionally builds a compact preview grid.
bool DecodeMlDepthMap(const MlTensorOutput& output,
                      const DepthDecodeOptions& opts,
                      DecodedDepthMap* out,
                      std::string* error = nullptr);

// Adapts any MlTensorSession (CoreML, future ONNX, custom) into the
// MlInferenceBackend interface used by MlObjectStage.
class TensorObjectBackendAdapter final : public MlInferenceBackend {
 public:
  explicit TensorObjectBackendAdapter(std::unique_ptr<MlTensorSession> session);
  ~TensorObjectBackendAdapter() override = default;

  std::string name() const override;
  bool Load(const MlModelSpec& spec, std::string* error) override;
  bool Infer(const Frame& frame, std::vector<MlRawDetection>& out,
             std::string* error) override;

 private:
  std::unique_ptr<MlTensorSession> session_;
  MlModelSpec spec_{};
  MlModelMeta meta_{};
};

}  // namespace vision
