#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/frame.hpp"

namespace vision {

// Default ML model input dimensions, thresholds, and safety caps.
inline constexpr int kDefaultMlInputWidthPx = 640;
inline constexpr int kDefaultMlInputHeightPx = 640;
inline constexpr int kMinMlInputDimensionPx = 16;
inline constexpr int kMaxMlInputDimensionPx = 4096;
inline constexpr double kDefaultMlConfidenceThreshold = 0.5;
inline constexpr double kDefaultMlNmsIouThreshold = 0.45;
inline constexpr int kDefaultMlMaxDetections = 32;
inline constexpr int kMaxMlDetections = 512;

// Monocular depth preview grid bounds (kept compact for low-bandwidth VIS2 JSON).
inline constexpr uint32_t kDefaultDepthPreviewWidthPx = 48;
inline constexpr uint32_t kDefaultDepthPreviewHeightPx = 27;
inline constexpr uint32_t kMinDepthPreviewDimensionPx = 4;
inline constexpr uint32_t kMaxDepthPreviewDimensionPx = 128;

// Default letterbox fill intensity (Ultralytics / YOLO standard 114/255).
inline constexpr uint8_t kMlLetterboxPadValue = 114;

enum class MlComputeUnits : uint32_t {
  kAll = 0,
  kCpuAndNeuralEngine = 1,
  kCpuAndGpu = 2,
  kCpuOnly = 3,
};

enum class MlResizeMode : uint32_t {
  kLetterbox = 0,
  kStretch = 1,
};

enum class MlDType : uint32_t {
  kFloat32 = 0,
  kFloat16 = 1,
  kInt32 = 2,
  kInt64 = 3,
  kUInt8 = 4,
};

bool ParseMlComputeUnits(std::string_view s, MlComputeUnits* out) noexcept;
std::string_view MlComputeUnitsToString(MlComputeUnits units) noexcept;

bool ParseMlResizeMode(std::string_view s, MlResizeMode* out) noexcept;
std::string_view MlResizeModeToString(MlResizeMode mode) noexcept;

struct MlModelSpec {
  std::string model_path;
  // Canonical runtimes: "coreml", "onnx", "stub" (plus custom registered).
  std::string runtime{"stub"};
  int input_width{kDefaultMlInputWidthPx};
  int input_height{kDefaultMlInputHeightPx};
  std::vector<std::string> labels;
  double confidence_threshold{kDefaultMlConfidenceThreshold};
  nlohmann::json options = nlohmann::json::object();

  // Compute device preference: "all", "cpu_and_ne", "cpu_and_gpu", "cpu_only".
  std::string compute_units{"all"};
  // Preprocessing resize strategy: "letterbox" or "stretch".
  std::string resize_mode{"letterbox"};
  // Output decoder hint:
  //   Object detection: "auto", "coreml_nms", "yolov8", "yolov5", "rtdetr"
  //   Monocular depth:  "auto", "inverse_depth", "metric_m", "relative"
  std::string output_format{"auto"};
  // Optional explicit tensor/feature name overrides (auto-detected when empty).
  std::string input_name;
  std::string output_name;
  // Object detection NMS IoU threshold in [0, 1] and output cap.
  double nms_iou_threshold{kDefaultMlNmsIouThreshold};
  int max_detections{kDefaultMlMaxDetections};
  // Per-channel tensor normalization applied as (pixel/255.0 - mean) / std
  // when feeding floating-point tensor inputs.
  std::array<double, 3> norm_mean{0.0, 0.0, 0.0};
  std::array<double, 3> norm_std{1.0, 1.0, 1.0};
  // Set true for models trained with BGR channel ordering.
  bool bgr_input{false};

  bool operator==(const MlModelSpec&) const = default;
};

struct MlRawDetection {
  int class_id{0};
  std::string label;
  double confidence{0.0};
  // Normalized [x, y, width, height] in [0.0, 1.0].
  std::array<double, 4> bbox_norm{};
  std::vector<std::array<double, 2>> keypoints_norm;
};

struct MlTensorDescriptor {
  std::string name;
  MlDType dtype{MlDType::kFloat32};
  std::vector<int64_t> shape;
  bool is_image{false};
};

struct MlTensor {
  std::string name;
  MlDType dtype{MlDType::kFloat32};
  std::vector<int64_t> shape;
  // Contiguous row-major FP32 view of the tensor values.
  std::vector<float> float_data;

  [[nodiscard]] size_t ElementCount() const noexcept {
    if (shape.empty()) return float_data.size();
    size_t count = 1;
    for (int64_t dim : shape) {
      if (dim <= 0) return 0;
      const size_t udim = static_cast<size_t>(dim);
      if (udim > std::numeric_limits<size_t>::max() / count) return 0;
      count *= udim;
    }
    return count;
  }
};

struct MlLetterboxTransform {
  double scale_x{1.0};
  double scale_y{1.0};
  double pad_x_px{0.0};
  double pad_y_px{0.0};
  int input_width_px{0};
  int input_height_px{0};
  uint32_t source_width_px{0};
  uint32_t source_height_px{0};
  bool is_letterbox{true};
};

struct MlModelMeta {
  std::vector<MlTensorDescriptor> inputs;
  std::vector<MlTensorDescriptor> outputs;
  std::string active_compute_units;
  std::vector<std::string> embedded_labels;
  std::string resolved_model_path;
};

struct MlTensorOutput {
  std::vector<MlTensor> tensors;
  std::vector<MlRawDetection> native_detections;
  MlLetterboxTransform transform{};
  double infer_time_us{0.0};
};

struct MlRuntimeInfo {
  std::string runtime;
  std::string display_name;
  bool available{false};
  std::vector<std::string> supported_extensions;
  std::string status_note;

  nlohmann::json ToJson() const;
};

// Shared low-level ML runtime session (implemented by CoreML, future ONNX
// Runtime, and deterministic test stubs) used by both object detection and
// dense-prediction stages such as monocular depth estimation.
class MlTensorSession {
 public:
  virtual ~MlTensorSession() = default;

  virtual std::string name() const = 0;
  virtual std::string runtime() const = 0;
  virtual bool Load(const MlModelSpec& spec, std::string* error) = 0;
  virtual bool Run(const Frame& frame, MlTensorOutput* out,
                   std::string* error) = 0;
  virtual MlModelMeta Metadata() const = 0;
};

// High-level 2D object detection backend interface (kept backward-compatible
// with existing custom backends and tests; tensor runtimes adapt into this
// interface automatically via TensorObjectBackendAdapter).
class MlInferenceBackend {
 public:
  virtual ~MlInferenceBackend() = default;

  virtual std::string name() const = 0;
  virtual bool Load(const MlModelSpec& spec, std::string* error) = 0;
  virtual bool Infer(const Frame& frame, std::vector<MlRawDetection>& out,
                     std::string* error) = 0;
};

using MlBackendFactory = std::function<std::unique_ptr<MlInferenceBackend>()>;
using MlTensorSessionFactory =
    std::function<std::unique_ptr<MlTensorSession>()>;

void RegisterMlBackendFactory(std::string runtime, MlBackendFactory factory);
std::unique_ptr<MlInferenceBackend> CreateMlBackend(std::string_view runtime);

void RegisterMlTensorSessionFactory(std::string runtime,
                                    MlTensorSessionFactory factory);
std::unique_ptr<MlTensorSession> CreateMlTensorSession(
    std::string_view runtime);
std::vector<MlRuntimeInfo> ListMlRuntimes();

// Parses and validates common ML stage config fields into `*in_out`.
bool ParseMlModelSpecFromJson(const nlohmann::json& config,
                              MlModelSpec* in_out,
                              std::string* error = nullptr);

// Thread-safe model directory configuration and safe path resolution.
// Relative paths are resolved inside the configured models directory with
// strict path-traversal rejection.
void SetDefaultModelsDirectory(std::filesystem::path dir);
std::filesystem::path GetDefaultModelsDirectory();
bool HasAllowedMlModelExtension(const std::filesystem::path& path) noexcept;
bool ResolveMlModelPath(std::string_view raw_path,
                        std::filesystem::path* resolved_out,
                        std::string* error = nullptr);

}  // namespace vision
