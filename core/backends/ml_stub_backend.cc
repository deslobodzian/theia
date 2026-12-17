#include "core/backends/ml_stub_backend.hpp"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <map>
#include <set>
#include <thread>
#include <utility>

#include "core/backends/coreml_ml_backend.hpp"
#include "core/backends/ml_postprocess.hpp"
#include "core/time.hpp"

namespace vision {
namespace {

// Upper bound on synthetic stub sleep latency for tests (prevents hangs).
constexpr double kMaxStubDelayMs = 5'000.0;
// Safety cap on synthetic stub tensor element count.
constexpr size_t kMaxStubTensorElements = 16u * 1024u * 1024u;
// Default synthetic 2D depth map dimensions and metric range (meters).
constexpr uint32_t kMinStubDepthDimensionPx = 2u;
constexpr uint32_t kDefaultStubDepthWidthPx = 64u;
constexpr uint32_t kDefaultStubDepthHeightPx = 48u;
constexpr float kDefaultStubDepthNearM = 0.5f;
constexpr float kDefaultStubDepthFarM = 5.0f;
// Lower bound on per-channel tensor normalization standard deviation.
constexpr double kMinMlNormStd = 1e-9;
// Printable ASCII bounds for model path validation.
constexpr unsigned char kMinPrintableAscii = 0x20;
constexpr unsigned char kAsciiDel = 0x7f;

std::string ToLowerCopy(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return out;
}

bool IsKnownMlOutputFormat(std::string_view fmt) noexcept {
  return fmt == "auto" || fmt == "coreml_nms" || fmt == "yolov8" ||
         fmt == "yolov5" || fmt == "rtdetr" || fmt == "inverse_depth" ||
         fmt == "metric_m" || fmt == "relative";
}

bool IsDepthOutputFormat(std::string_view fmt) noexcept {
  return fmt == "inverse_depth" || fmt == "metric_m" || fmt == "relative";
}

std::filesystem::path StripTrailingSeparators(
    const std::filesystem::path& path) {
  std::filesystem::path p = path;
  while (p.filename().empty() && p.has_parent_path() && p != p.parent_path()) {
    p = p.parent_path();
  }
  return p;
}

bool IsPathWithinBase(const std::filesystem::path& candidate,
                      const std::filesystem::path& base) {
  auto b_it = base.begin();
  auto c_it = candidate.begin();
  for (; b_it != base.end(); ++b_it, ++c_it) {
    if (c_it == candidate.end() || *c_it != *b_it) return false;
  }
  return c_it != candidate.end();
}

std::filesystem::path ComputeFallbackModelsDirectory() {
  const char* home = std::getenv("HOME");
  std::filesystem::path base =
      (home && home[0] != '\0') ? std::filesystem::path(home)
                                : std::filesystem::temp_directory_path();
  return base / ".config" / "frc-vision" / "models";
}

struct ModelsDirState {
  std::mutex mu;
  std::filesystem::path dir;
};

ModelsDirState& GetModelsDirState() {
  static ModelsDirState* state = new ModelsDirState();
  return *state;
}

struct MlRegistry {
  std::mutex mu;
  std::map<std::string, MlBackendFactory, std::less<>> backend_factories;
  std::map<std::string, MlTensorSessionFactory, std::less<>> tensor_factories;

  MlRegistry() {
    backend_factories.emplace("stub", []() -> std::unique_ptr<MlInferenceBackend> {
      return std::make_unique<StubMlBackend>();
    });
    backend_factories.emplace(
        "coreml", []() -> std::unique_ptr<MlInferenceBackend> {
          return std::make_unique<TensorObjectBackendAdapter>(
              CreateCoreMlTensorSession());
        });

    tensor_factories.emplace("stub", []() -> std::unique_ptr<MlTensorSession> {
      return std::make_unique<StubMlTensorSession>();
    });
    tensor_factories.emplace("coreml", []() -> std::unique_ptr<MlTensorSession> {
      return CreateCoreMlTensorSession();
    });
  }
};

MlRegistry& GetMlRegistry() {
  static MlRegistry* registry = new MlRegistry();
  return *registry;
}

bool ParseRawDetectionFromJson(const nlohmann::json& j, MlRawDetection* out,
                               std::string* error) {
  if (!j.is_object()) {
    if (error) *error = "stub detection entry must be an object";
    return false;
  }
  MlRawDetection d;
  if (j.contains("class_id")) {
    if (!j["class_id"].is_number_integer()) {
      if (error) *error = "stub detection class_id must be integer";
      return false;
    }
    d.class_id = j["class_id"].get<int>();
  }
  if (j.contains("label")) {
    if (!j["label"].is_string()) {
      if (error) *error = "stub detection label must be string";
      return false;
    }
    d.label = j["label"].get<std::string>();
  }
  if (j.contains("confidence")) {
    if (!j["confidence"].is_number() ||
        !std::isfinite(j["confidence"].get<double>())) {
      if (error) *error = "stub detection confidence must be finite number";
      return false;
    }
    d.confidence = j["confidence"].get<double>();
  } else {
    d.confidence = 1.0;
  }
  if (j.contains("bbox_norm")) {
    if (!j["bbox_norm"].is_array() || j["bbox_norm"].size() != 4) {
      if (error) *error = "stub detection bbox_norm must be 4-element array";
      return false;
    }
    for (size_t i = 0; i < 4; ++i) {
      if (!j["bbox_norm"][i].is_number() ||
          !std::isfinite(j["bbox_norm"][i].get<double>())) {
        if (error) {
          *error = "stub detection bbox_norm must contain finite numbers";
        }
        return false;
      }
      d.bbox_norm[i] = j["bbox_norm"][i].get<double>();
    }
  }
  if (j.contains("keypoints_norm")) {
    if (!j["keypoints_norm"].is_array()) {
      if (error) *error = "stub detection keypoints_norm must be array";
      return false;
    }
    for (const auto& kp : j["keypoints_norm"]) {
      if (!kp.is_array() || kp.size() != 2 || !kp[0].is_number() ||
          !kp[1].is_number() || !std::isfinite(kp[0].get<double>()) ||
          !std::isfinite(kp[1].get<double>())) {
        if (error) *error = "stub detection keypoint must be finite [x, y]";
        return false;
      }
      d.keypoints_norm.push_back({kp[0].get<double>(), kp[1].get<double>()});
    }
  }
  *out = std::move(d);
  return true;
}

bool ParseStubTensorFromJson(const nlohmann::json& j, MlTensor* out,
                             std::string* error) {
  if (!j.is_object()) {
    if (error) *error = "stub tensor entry must be an object";
    return false;
  }
  MlTensor t;
  t.dtype = MlDType::kFloat32;
  if (j.contains("name")) {
    if (!j["name"].is_string()) {
      if (error) *error = "stub tensor name must be a string";
      return false;
    }
    t.name = j["name"].get<std::string>();
  }
  if (!j.contains("shape") || !j["shape"].is_array() || j["shape"].empty()) {
    if (error) *error = "stub tensor requires non-empty integer shape array";
    return false;
  }
  size_t expected_elems = 1;
  for (const auto& dim_j : j["shape"]) {
    if (!dim_j.is_number_integer()) {
      if (error) *error = "stub tensor shape dimensions must be integers";
      return false;
    }
    const int64_t dim = dim_j.get<int64_t>();
    if (dim < 0) {
      if (error) *error = "stub tensor shape dimensions must be non-negative";
      return false;
    }
    t.shape.push_back(dim);
    if (dim == 0) {
      expected_elems = 0;
    } else if (expected_elems > 0) {
      if (expected_elems > kMaxStubTensorElements / static_cast<size_t>(dim)) {
        if (error) *error = "stub tensor exceeds element safety cap";
        return false;
      }
      expected_elems *= static_cast<size_t>(dim);
    }
  }
  if (!j.contains("data") || !j["data"].is_array()) {
    if (error) *error = "stub tensor requires numeric data array";
    return false;
  }
  if (j["data"].size() < expected_elems) {
    if (error) *error = "stub tensor data size is smaller than shape product";
    return false;
  }
  if (j["data"].size() > kMaxStubTensorElements) {
    if (error) *error = "stub tensor data exceeds element safety cap";
    return false;
  }
  t.float_data.reserve(j["data"].size());
  for (const auto& v : j["data"]) {
    if (!v.is_number()) {
      if (error) *error = "stub tensor data elements must be numbers";
      return false;
    }
    t.float_data.push_back(static_cast<float>(v.get<double>()));
  }
  *out = std::move(t);
  return true;
}

bool ParseDelayAndFaultOptions(const nlohmann::json& options,
                               double* delay_ms_out, bool* fail_infer_out,
                               std::string* error) {
  *delay_ms_out = 0.0;
  *fail_infer_out = false;
  if (!options.is_object()) return true;
  if (options.contains("delay_ms")) {
    if (!options["delay_ms"].is_number()) {
      if (error) *error = "options.delay_ms must be a number";
      return false;
    }
    const double d = options["delay_ms"].get<double>();
    if (!std::isfinite(d) || d < 0.0 || d > kMaxStubDelayMs) {
      if (error) {
        *error = "options.delay_ms must be finite in [0, 5000]";
      }
      return false;
    }
    *delay_ms_out = d;
  }
  if (options.contains("fail_infer")) {
    if (!options["fail_infer"].is_boolean()) {
      if (error) *error = "options.fail_infer must be a boolean";
      return false;
    }
    *fail_infer_out = options["fail_infer"].get<bool>();
  }
  return true;
}

MlTensor MakeSyntheticDepthPlaneTensor(std::string name, uint32_t width,
                                       uint32_t height, float plane_val) {
  MlTensor t;
  t.name = std::move(name);
  t.dtype = MlDType::kFloat32;
  t.shape = {1, static_cast<int64_t>(height), static_cast<int64_t>(width)};
  t.float_data.assign(static_cast<size_t>(width) * static_cast<size_t>(height),
                      plane_val);
  return t;
}

MlTensor MakeSyntheticDepthGradientTensor(std::string name, uint32_t width,
                                          uint32_t height, float near_val,
                                          float far_val) {
  MlTensor t;
  t.name = std::move(name);
  t.dtype = MlDType::kFloat32;
  t.shape = {1, static_cast<int64_t>(height), static_cast<int64_t>(width)};
  t.float_data.resize(static_cast<size_t>(width) * static_cast<size_t>(height));
  // Bottom row (y = height - 1) is near_val; top row (y = 0) is far_val.
  for (uint32_t y = 0; y < height; ++y) {
    const float ty = (height > 1)
                         ? static_cast<float>(height - 1u - y) /
                               static_cast<float>(height - 1u)
                         : 0.0f;
    const float row_val = near_val + (far_val - near_val) * ty;
    for (uint32_t x = 0; x < width; ++x) {
      t.float_data[static_cast<size_t>(y) * width + x] = row_val;
    }
  }
  return t;
}

}  // namespace

bool ParseMlComputeUnits(std::string_view s, MlComputeUnits* out) noexcept {
  if (!out) return false;
  if (s == "all") {
    *out = MlComputeUnits::kAll;
    return true;
  }
  if (s == "cpu_and_ne") {
    *out = MlComputeUnits::kCpuAndNeuralEngine;
    return true;
  }
  if (s == "cpu_and_gpu") {
    *out = MlComputeUnits::kCpuAndGpu;
    return true;
  }
  if (s == "cpu_only") {
    *out = MlComputeUnits::kCpuOnly;
    return true;
  }
  return false;
}

std::string_view MlComputeUnitsToString(MlComputeUnits units) noexcept {
  switch (units) {
    case MlComputeUnits::kAll:
      return "all";
    case MlComputeUnits::kCpuAndNeuralEngine:
      return "cpu_and_ne";
    case MlComputeUnits::kCpuAndGpu:
      return "cpu_and_gpu";
    case MlComputeUnits::kCpuOnly:
      return "cpu_only";
  }
  return "all";
}

bool ParseMlResizeMode(std::string_view s, MlResizeMode* out) noexcept {
  if (!out) return false;
  if (s == "letterbox") {
    *out = MlResizeMode::kLetterbox;
    return true;
  }
  if (s == "stretch") {
    *out = MlResizeMode::kStretch;
    return true;
  }
  return false;
}

std::string_view MlResizeModeToString(MlResizeMode mode) noexcept {
  switch (mode) {
    case MlResizeMode::kLetterbox:
      return "letterbox";
    case MlResizeMode::kStretch:
      return "stretch";
  }
  return "letterbox";
}

nlohmann::json MlRuntimeInfo::ToJson() const {
  return {
      {"runtime", runtime},
      {"display_name", display_name},
      {"available", available},
      {"supported_extensions", supported_extensions},
      {"status_note", status_note},
  };
}

bool ParseMlModelSpecFromJson(const nlohmann::json& config,
                              MlModelSpec* in_out, std::string* error) {
  if (!in_out) return false;
  if (!config.is_object()) {
    if (error) *error = "ML model config must be a JSON object";
    return false;
  }

  MlModelSpec next = *in_out;

  if (config.contains("runtime")) {
    if (!config["runtime"].is_string() ||
        config["runtime"].get<std::string>().empty()) {
      if (error) *error = "ml.runtime must be a non-empty string";
      return false;
    }
    next.runtime = config["runtime"].get<std::string>();
  }

  if (config.contains("model_path")) {
    if (!config["model_path"].is_string()) {
      if (error) *error = "ml.model_path must be a string";
      return false;
    }
    const std::string p = config["model_path"].get<std::string>();
    if (p.find('\0') != std::string::npos) {
      if (error) *error = "ml.model_path must not contain NUL bytes";
      return false;
    }
    next.model_path = p;
  }

  if (config.contains("input_width")) {
    if (!config["input_width"].is_number_integer()) {
      if (error) *error = "ml.input_width must be an integer";
      return false;
    }
    const int64_t w = config["input_width"].get<int64_t>();
    if (w < kMinMlInputDimensionPx || w > kMaxMlInputDimensionPx) {
      if (error) {
        *error = "ml.input_width must be in [" +
                 std::to_string(kMinMlInputDimensionPx) + ", " +
                 std::to_string(kMaxMlInputDimensionPx) + "]";
      }
      return false;
    }
    next.input_width = static_cast<int>(w);
  }

  if (config.contains("input_height")) {
    if (!config["input_height"].is_number_integer()) {
      if (error) *error = "ml.input_height must be an integer";
      return false;
    }
    const int64_t h = config["input_height"].get<int64_t>();
    if (h < kMinMlInputDimensionPx || h > kMaxMlInputDimensionPx) {
      if (error) {
        *error = "ml.input_height must be in [" +
                 std::to_string(kMinMlInputDimensionPx) + ", " +
                 std::to_string(kMaxMlInputDimensionPx) + "]";
      }
      return false;
    }
    next.input_height = static_cast<int>(h);
  }

  if (config.contains("confidence_threshold")) {
    if (!config["confidence_threshold"].is_number()) {
      if (error) *error = "ml.confidence_threshold must be a finite number";
      return false;
    }
    const double c = config["confidence_threshold"].get<double>();
    if (!std::isfinite(c) || c < 0.0 || c > 1.0) {
      if (error) *error = "ml.confidence_threshold must be in [0, 1]";
      return false;
    }
    next.confidence_threshold = c;
  }

  if (config.contains("labels")) {
    if (!config["labels"].is_array()) {
      if (error) *error = "ml.labels must be an array";
      return false;
    }
    next.labels.clear();
    next.labels.reserve(config["labels"].size());
    for (const auto& l : config["labels"]) {
      if (!l.is_string()) {
        if (error) *error = "ml.labels elements must be strings";
        return false;
      }
      next.labels.push_back(l.get<std::string>());
    }
  }

  if (config.contains("options")) {
    if (!config["options"].is_object()) {
      if (error) *error = "ml.options must be a JSON object";
      return false;
    }
    next.options = config["options"];
  }

  if (config.contains("compute_units")) {
    if (!config["compute_units"].is_string()) {
      if (error) *error = "ml.compute_units must be a string";
      return false;
    }
    const std::string cu = config["compute_units"].get<std::string>();
    MlComputeUnits parsed_cu = MlComputeUnits::kAll;
    if (!ParseMlComputeUnits(cu, &parsed_cu)) {
      if (error) {
        *error =
            "ml.compute_units must be one of all, cpu_and_ne, cpu_and_gpu, "
            "cpu_only";
      }
      return false;
    }
    next.compute_units = cu;
  }

  if (config.contains("resize_mode")) {
    if (!config["resize_mode"].is_string()) {
      if (error) *error = "ml.resize_mode must be a string";
      return false;
    }
    const std::string rm = config["resize_mode"].get<std::string>();
    MlResizeMode parsed_rm = MlResizeMode::kLetterbox;
    if (!ParseMlResizeMode(rm, &parsed_rm)) {
      if (error) *error = "ml.resize_mode must be 'letterbox' or 'stretch'";
      return false;
    }
    next.resize_mode = rm;
  }

  if (config.contains("output_format")) {
    if (!config["output_format"].is_string()) {
      if (error) *error = "ml.output_format must be a string";
      return false;
    }
    const std::string fmt = config["output_format"].get<std::string>();
    if (!IsKnownMlOutputFormat(fmt)) {
      if (error) *error = "unsupported ml.output_format: " + fmt;
      return false;
    }
    next.output_format = fmt;
  }

  if (config.contains("input_name")) {
    if (!config["input_name"].is_string()) {
      if (error) *error = "ml.input_name must be a string";
      return false;
    }
    next.input_name = config["input_name"].get<std::string>();
  }

  if (config.contains("output_name")) {
    if (!config["output_name"].is_string()) {
      if (error) *error = "ml.output_name must be a string";
      return false;
    }
    next.output_name = config["output_name"].get<std::string>();
  }

  if (config.contains("nms_iou_threshold")) {
    if (!config["nms_iou_threshold"].is_number()) {
      if (error) *error = "ml.nms_iou_threshold must be a finite number";
      return false;
    }
    const double iou = config["nms_iou_threshold"].get<double>();
    if (!std::isfinite(iou) || iou < 0.0 || iou > 1.0) {
      if (error) *error = "ml.nms_iou_threshold must be in [0, 1]";
      return false;
    }
    next.nms_iou_threshold = iou;
  }

  if (config.contains("max_detections")) {
    if (!config["max_detections"].is_number_integer()) {
      if (error) *error = "ml.max_detections must be an integer";
      return false;
    }
    const int64_t md = config["max_detections"].get<int64_t>();
    if (md < 1 || md > kMaxMlDetections) {
      if (error) {
        *error = "ml.max_detections must be in [1, " +
                 std::to_string(kMaxMlDetections) + "]";
      }
      return false;
    }
    next.max_detections = static_cast<int>(md);
  }

  if (config.contains("norm_mean")) {
    if (!config["norm_mean"].is_array() || config["norm_mean"].size() != 3) {
      if (error) *error = "ml.norm_mean must be a 3-element numeric array";
      return false;
    }
    for (size_t i = 0; i < 3; ++i) {
      if (!config["norm_mean"][i].is_number()) {
        if (error) *error = "ml.norm_mean elements must be finite numbers";
        return false;
      }
      const double v = config["norm_mean"][i].get<double>();
      if (!std::isfinite(v)) {
        if (error) *error = "ml.norm_mean elements must be finite numbers";
        return false;
      }
      next.norm_mean[i] = v;
    }
  }

  if (config.contains("norm_std")) {
    if (!config["norm_std"].is_array() || config["norm_std"].size() != 3) {
      if (error) *error = "ml.norm_std must be a 3-element numeric array";
      return false;
    }
    for (size_t i = 0; i < 3; ++i) {
      if (!config["norm_std"][i].is_number()) {
        if (error) *error = "ml.norm_std elements must be positive finite numbers";
        return false;
      }
      const double v = config["norm_std"][i].get<double>();
      if (!std::isfinite(v) || v < kMinMlNormStd) {
        if (error) *error = "ml.norm_std elements must be positive finite numbers";
        return false;
      }
      next.norm_std[i] = v;
    }
  }

  if (config.contains("bgr_input")) {
    if (!config["bgr_input"].is_boolean()) {
      if (error) *error = "ml.bgr_input must be a boolean";
      return false;
    }
    next.bgr_input = config["bgr_input"].get<bool>();
  }

  *in_out = std::move(next);
  return true;
}

void SetDefaultModelsDirectory(std::filesystem::path dir) {
  auto& state = GetModelsDirState();
  std::lock_guard lock(state.mu);
  state.dir = std::move(dir);
}

std::filesystem::path GetDefaultModelsDirectory() {
  auto& state = GetModelsDirState();
  std::lock_guard lock(state.mu);
  if (state.dir.empty()) {
    return ComputeFallbackModelsDirectory();
  }
  return state.dir;
}

bool HasAllowedMlModelExtension(const std::filesystem::path& path) noexcept {
  const std::filesystem::path clean = StripTrailingSeparators(path);
  const std::string ext = ToLowerCopy(clean.extension().string());
  return ext == ".mlpackage" || ext == ".mlmodelc" || ext == ".mlmodel" ||
         ext == ".onnx";
}

bool ResolveMlModelPath(std::string_view raw_path,
                        std::filesystem::path* resolved_out,
                        std::string* error) {
  if (!resolved_out) return false;
  if (raw_path.empty()) {
    if (error) *error = "ML model path must not be empty";
    return false;
  }
  for (unsigned char c : raw_path) {
    if (c < kMinPrintableAscii || c == kAsciiDel || c == '\\') {
      if (error) *error = "ML model path contains forbidden characters";
      return false;
    }
  }

  const std::filesystem::path parsed(raw_path);
  for (const auto& part : parsed) {
    if (part == "..") {
      if (error) {
        *error = "ML model path must not contain '..' path traversal";
      }
      return false;
    }
  }

  const std::filesystem::path clean = StripTrailingSeparators(parsed);
  if (clean.empty() || clean.filename().empty() || clean.filename() == "." ||
      clean.filename() == "..") {
    if (error) *error = "ML model path must name a model file or bundle";
    return false;
  }
  if (!HasAllowedMlModelExtension(clean)) {
    if (error) {
      *error = "ML model path '" + std::string(raw_path) +
               "' has unsupported extension (expected .mlpackage, .mlmodelc, "
               ".mlmodel, or .onnx)";
    }
    return false;
  }

  std::filesystem::path resolved;
  if (clean.is_relative()) {
    const std::filesystem::path base =
        GetDefaultModelsDirectory().lexically_normal();
    if (base.empty()) {
      if (error) *error = "default ML models directory is not configured";
      return false;
    }
    resolved = (base / clean).lexically_normal();
    if (!IsPathWithinBase(resolved, base)) {
      if (error) {
        *error = "relative ML model path escapes configured models directory";
      }
      return false;
    }
    // If both base and target (or its parent) exist on disk, verify symlink
    // resolution cannot escape the configured models directory either.
    std::error_code ec;
    if (std::filesystem::exists(base, ec) && !ec) {
      const std::filesystem::path canon_base =
          std::filesystem::weakly_canonical(base, ec);
      if (!ec && !canon_base.empty()) {
        std::error_code ec2;
        if (std::filesystem::exists(resolved, ec2) && !ec2) {
          const std::filesystem::path canon_target =
              std::filesystem::weakly_canonical(resolved, ec2);
          if (!ec2 && !IsPathWithinBase(canon_target, canon_base)) {
            if (error) {
              *error =
                  "ML model symlink escapes configured models directory";
            }
            return false;
          }
        }
      }
    }
  } else {
    resolved = clean.lexically_normal();
  }

  *resolved_out = std::move(resolved);
  return true;
}

void RegisterMlBackendFactory(std::string runtime, MlBackendFactory factory) {
  if (runtime.empty() || !factory) return;
  auto& reg = GetMlRegistry();
  std::lock_guard lock(reg.mu);
  reg.backend_factories[std::move(runtime)] = std::move(factory);
}

std::unique_ptr<MlInferenceBackend> CreateMlBackend(std::string_view runtime) {
  MlBackendFactory backend_factory;
  MlTensorSessionFactory tensor_factory;
  {
    auto& reg = GetMlRegistry();
    std::lock_guard lock(reg.mu);
    if (auto it = reg.backend_factories.find(runtime);
        it != reg.backend_factories.end() && it->second) {
      backend_factory = it->second;
    } else if (auto tit = reg.tensor_factories.find(runtime);
               tit != reg.tensor_factories.end() && tit->second) {
      tensor_factory = tit->second;
    }
  }
  if (backend_factory) return backend_factory();
  if (tensor_factory) {
    auto session = tensor_factory();
    if (!session) return nullptr;
    return std::make_unique<TensorObjectBackendAdapter>(std::move(session));
  }
  return nullptr;
}

void RegisterMlTensorSessionFactory(std::string runtime,
                                    MlTensorSessionFactory factory) {
  if (runtime.empty() || !factory) return;
  auto& reg = GetMlRegistry();
  std::lock_guard lock(reg.mu);
  reg.tensor_factories[std::move(runtime)] = std::move(factory);
}

std::unique_ptr<MlTensorSession> CreateMlTensorSession(
    std::string_view runtime) {
  MlTensorSessionFactory factory;
  {
    auto& reg = GetMlRegistry();
    std::lock_guard lock(reg.mu);
    auto it = reg.tensor_factories.find(runtime);
    if (it != reg.tensor_factories.end()) factory = it->second;
  }
  if (!factory) return nullptr;
  return factory();
}

std::vector<MlRuntimeInfo> ListMlRuntimes() {
  std::vector<MlRuntimeInfo> out;
  const bool coreml_avail = IsCoreMlBackendAvailable();
  out.push_back(MlRuntimeInfo{
      .runtime = "coreml",
      .display_name = "CoreML (Apple Silicon ANE/GPU)",
      .available = coreml_avail,
      .supported_extensions = {".mlpackage", ".mlmodelc", ".mlmodel"},
      .status_note =
          coreml_avail
              ? "Native Apple Silicon Neural Engine, Metal GPU, and CPU"
              : "Unavailable on this platform (requires Apple Silicon macOS)",
  });
  out.push_back(MlRuntimeInfo{
      .runtime = "onnx",
      .display_name = "ONNX Runtime",
      .available = false,
      .supported_extensions = {".onnx"},
      .status_note =
          "Planned runtime; convert models to CoreML (.mlpackage) on macOS",
  });
  out.push_back(MlRuntimeInfo{
      .runtime = "stub",
      .display_name = "Stub (Synthetic / Test)",
      .available = true,
      .supported_extensions = {},
      .status_note =
          "Deterministic synthetic backend for testing and pipeline validation",
  });

  // Include any custom runtimes registered at runtime beyond the built-ins.
  std::set<std::string> extras;
  {
    auto& reg = GetMlRegistry();
    std::lock_guard lock(reg.mu);
    for (const auto& [name, fn] : reg.tensor_factories) {
      if (fn && name != "coreml" && name != "onnx" && name != "stub") {
        extras.insert(name);
      }
    }
  }
  for (const auto& name : extras) {
    out.push_back(MlRuntimeInfo{
        .runtime = name,
        .display_name = name,
        .available = true,
        .supported_extensions = {},
        .status_note = "Custom registered tensor runtime",
    });
  }
  return out;
}

bool StubMlBackend::Load(const MlModelSpec& spec, std::string* error) {
  if (spec.input_width <= 0 || spec.input_height <= 0) {
    if (error) {
      *error = "StubMlBackend: input_width and input_height must be > 0";
    }
    return false;
  }
  if (!std::isfinite(spec.confidence_threshold) ||
      spec.confidence_threshold < 0.0 || spec.confidence_threshold > 1.0) {
    if (error) {
      *error = "StubMlBackend: confidence_threshold must be in [0, 1]";
    }
    return false;
  }
  if (spec.options.is_object() && spec.options.contains("fail_load") &&
      spec.options["fail_load"].is_boolean() &&
      spec.options["fail_load"].get<bool>()) {
    if (error) *error = "StubMlBackend: simulated load failure";
    return false;
  }

  double delay_ms = 0.0;
  bool fail_infer = false;
  if (!ParseDelayAndFaultOptions(spec.options, &delay_ms, &fail_infer, error)) {
    return false;
  }

  std::vector<MlRawDetection> parsed_dets;
  bool has_json_dets = false;
  if (spec.options.is_object() && spec.options.contains("detections")) {
    if (!spec.options["detections"].is_array()) {
      if (error) *error = "StubMlBackend: options.detections must be an array";
      return false;
    }
    has_json_dets = true;
    for (const auto& item : spec.options["detections"]) {
      MlRawDetection d;
      if (!ParseRawDetectionFromJson(item, &d, error)) return false;
      parsed_dets.push_back(std::move(d));
    }
  }

  std::lock_guard lock(mu_);
  spec_ = spec;
  if (has_json_dets) {
    detections_ = std::move(parsed_dets);
  }
  delay_ms_ = delay_ms;
  fail_infer_ = fail_infer;
  loaded_ = true;
  return true;
}

bool StubMlBackend::Infer(const Frame& frame, std::vector<MlRawDetection>& out,
                          std::string* error) {
  out.clear();
  if (!frame.holds_image()) {
    if (error) *error = "StubMlBackend: invalid frame";
    return false;
  }

  MlModelSpec spec_copy;
  std::vector<MlRawDetection> dets_copy;
  DetectionGenerator gen_copy;
  double delay_ms = 0.0;
  bool fail_infer = false;
  {
    std::lock_guard lock(mu_);
    if (!loaded_) {
      if (error) *error = "StubMlBackend: model not loaded";
      return false;
    }
    spec_copy = spec_;
    dets_copy = detections_;
    gen_copy = generator_;
    delay_ms = delay_ms_;
    fail_infer = fail_infer_;
  }

  if (delay_ms > 0.0) {
    const auto delay_us =
        static_cast<int64_t>(std::llround(delay_ms * kUsPerMs));
    std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
  }
  if (fail_infer) {
    if (error) *error = "StubMlBackend: simulated inference failure";
    return false;
  }

  std::vector<MlRawDetection> candidates =
      gen_copy ? gen_copy(frame) : std::move(dets_copy);
  for (auto& d : candidates) {
    if (!std::isfinite(d.confidence) ||
        d.confidence < spec_copy.confidence_threshold) {
      continue;
    }
    if (d.label.empty() && d.class_id >= 0 &&
        static_cast<size_t>(d.class_id) < spec_copy.labels.size()) {
      d.label = spec_copy.labels[static_cast<size_t>(d.class_id)];
    }
    out.push_back(std::move(d));
  }
  return true;
}

void StubMlBackend::SetDetections(std::vector<MlRawDetection> detections) {
  std::lock_guard lock(mu_);
  detections_ = std::move(detections);
}

void StubMlBackend::SetDetectionGenerator(DetectionGenerator generator) {
  std::lock_guard lock(mu_);
  generator_ = std::move(generator);
}

MlModelSpec StubMlBackend::spec() const {
  std::lock_guard lock(mu_);
  return spec_;
}

bool StubMlBackend::is_loaded() const {
  std::lock_guard lock(mu_);
  return loaded_;
}

bool StubMlTensorSession::Load(const MlModelSpec& spec, std::string* error) {
  if (spec.input_width <= 0 || spec.input_height <= 0 ||
      spec.input_width > kMaxMlInputDimensionPx ||
      spec.input_height > kMaxMlInputDimensionPx) {
    if (error) {
      *error = "StubMlTensorSession: input dimensions out of valid range";
    }
    return false;
  }
  if (!std::isfinite(spec.confidence_threshold) ||
      spec.confidence_threshold < 0.0 || spec.confidence_threshold > 1.0) {
    if (error) {
      *error = "StubMlTensorSession: confidence_threshold must be in [0, 1]";
    }
    return false;
  }
  MlComputeUnits units = MlComputeUnits::kAll;
  if (!ParseMlComputeUnits(spec.compute_units, &units)) {
    if (error) {
      *error =
          "StubMlTensorSession: invalid compute_units '" + spec.compute_units +
          "'";
    }
    return false;
  }
  MlResizeMode resize_mode = MlResizeMode::kLetterbox;
  if (!ParseMlResizeMode(spec.resize_mode, &resize_mode)) {
    if (error) {
      *error =
          "StubMlTensorSession: invalid resize_mode '" + spec.resize_mode + "'";
    }
    return false;
  }

  if (spec.options.is_object() && spec.options.contains("fail_load") &&
      spec.options["fail_load"].is_boolean() &&
      spec.options["fail_load"].get<bool>()) {
    if (error) *error = "StubMlTensorSession: simulated load failure";
    return false;
  }

  double delay_ms = 0.0;
  bool fail_infer = false;
  if (!ParseDelayAndFaultOptions(spec.options, &delay_ms, &fail_infer, error)) {
    return false;
  }

  std::vector<MlRawDetection> parsed_dets;
  bool has_json_dets = false;
  std::vector<MlTensor> parsed_tensors;
  bool has_json_tensors = false;

  if (spec.options.is_object()) {
    const auto& opts = spec.options;
    if (opts.contains("detections")) {
      if (!opts["detections"].is_array()) {
        if (error) {
          *error = "StubMlTensorSession: options.detections must be an array";
        }
        return false;
      }
      has_json_dets = true;
      for (const auto& item : opts["detections"]) {
        MlRawDetection d;
        if (!ParseRawDetectionFromJson(item, &d, error)) return false;
        parsed_dets.push_back(std::move(d));
      }
    }

    if (opts.contains("tensors")) {
      if (!opts["tensors"].is_array()) {
        if (error) {
          *error = "StubMlTensorSession: options.tensors must be an array";
        }
        return false;
      }
      has_json_tensors = true;
      for (const auto& item : opts["tensors"]) {
        MlTensor t;
        if (!ParseStubTensorFromJson(item, &t, error)) return false;
        parsed_tensors.push_back(std::move(t));
      }
    }

    uint32_t depth_w = kDefaultStubDepthWidthPx;
    uint32_t depth_h = kDefaultStubDepthHeightPx;
    bool has_depth_dims = false;
    if (opts.contains("depth_width")) {
      if (!opts["depth_width"].is_number_integer()) {
        if (error) {
          *error = "StubMlTensorSession: options.depth_width must be integer";
        }
        return false;
      }
      const int64_t dw = opts["depth_width"].get<int64_t>();
      if (dw < static_cast<int64_t>(kMinStubDepthDimensionPx) ||
          dw > kMaxMlInputDimensionPx) {
        if (error) {
          *error = "StubMlTensorSession: options.depth_width out of range";
        }
        return false;
      }
      depth_w = static_cast<uint32_t>(dw);
      has_depth_dims = true;
    }
    if (opts.contains("depth_height")) {
      if (!opts["depth_height"].is_number_integer()) {
        if (error) {
          *error = "StubMlTensorSession: options.depth_height must be integer";
        }
        return false;
      }
      const int64_t dh = opts["depth_height"].get<int64_t>();
      if (dh < static_cast<int64_t>(kMinStubDepthDimensionPx) ||
          dh > kMaxMlInputDimensionPx) {
        if (error) {
          *error = "StubMlTensorSession: options.depth_height out of range";
        }
        return false;
      }
      depth_h = static_cast<uint32_t>(dh);
      has_depth_dims = true;
    }

    const std::string depth_tensor_name =
        spec.output_name.empty() ? "depth" : spec.output_name;
    const bool empty_output =
        opts.contains("empty_output") && opts["empty_output"].is_boolean() &&
        opts["empty_output"].get<bool>();

    if (!empty_output && opts.contains("depth_plane_m")) {
      if (!opts["depth_plane_m"].is_number() ||
          !std::isfinite(opts["depth_plane_m"].get<double>())) {
        if (error) {
          *error =
              "StubMlTensorSession: options.depth_plane_m must be finite "
              "number";
        }
        return false;
      }
      const float plane_m =
          static_cast<float>(opts["depth_plane_m"].get<double>());
      parsed_tensors.push_back(MakeSyntheticDepthPlaneTensor(
          depth_tensor_name, depth_w, depth_h, plane_m));
      has_json_tensors = true;
    } else if (!empty_output && opts.contains("depth_gradient")) {
      const auto& dg = opts["depth_gradient"];
      bool enabled = false;
      float near_val = kDefaultStubDepthNearM;
      float far_val = kDefaultStubDepthFarM;
      if (dg.is_boolean()) {
        enabled = dg.get<bool>();
      } else if (dg.is_object()) {
        enabled = true;
        auto read_opt = [&](const char* k1, const char* k2,
                            float* dst) -> bool {
          const char* key = dg.contains(k1) ? k1 : (dg.contains(k2) ? k2 : nullptr);
          if (!key) return true;
          if (!dg[key].is_number() || !std::isfinite(dg[key].get<double>())) {
            if (error) {
              *error = std::string("StubMlTensorSession: depth_gradient.") +
                       key + " must be finite number";
            }
            return false;
          }
          *dst = static_cast<float>(dg[key].get<double>());
          return true;
        };
        if (!read_opt("near_m", "min", &near_val) ||
            !read_opt("far_m", "max", &far_val)) {
          return false;
        }
      } else {
        if (error) {
          *error =
              "StubMlTensorSession: options.depth_gradient must be boolean or "
              "object";
        }
        return false;
      }
      if (enabled) {
        parsed_tensors.push_back(MakeSyntheticDepthGradientTensor(
            depth_tensor_name, depth_w, depth_h, near_val, far_val));
        has_json_tensors = true;
      }
    } else if (!empty_output && !has_json_tensors && !has_json_dets &&
               (has_depth_dims || IsDepthOutputFormat(spec.output_format))) {
      parsed_tensors.push_back(MakeSyntheticDepthGradientTensor(
          depth_tensor_name, depth_w, depth_h, kDefaultStubDepthNearM,
          kDefaultStubDepthFarM));
      has_json_tensors = true;
    }
  } else if (IsDepthOutputFormat(spec.output_format)) {
    const std::string depth_tensor_name =
        spec.output_name.empty() ? "depth" : spec.output_name;
    parsed_tensors.push_back(MakeSyntheticDepthGradientTensor(
        depth_tensor_name, kDefaultStubDepthWidthPx, kDefaultStubDepthHeightPx,
        kDefaultStubDepthNearM, kDefaultStubDepthFarM));
    has_json_tensors = true;
  }

  MlModelMeta meta;
  meta.active_compute_units = std::string(MlComputeUnitsToString(units));
  meta.embedded_labels = spec.labels;
  meta.resolved_model_path = spec.model_path;
  meta.inputs.push_back(MlTensorDescriptor{
      .name = spec.input_name.empty() ? "image" : spec.input_name,
      .dtype = MlDType::kFloat32,
      .shape = {1, 3, static_cast<int64_t>(spec.input_height),
                static_cast<int64_t>(spec.input_width)},
      .is_image = true,
  });
  for (const auto& t : parsed_tensors) {
    meta.outputs.push_back(MlTensorDescriptor{
        .name = t.name,
        .dtype = t.dtype,
        .shape = t.shape,
        .is_image = false,
    });
  }

  std::lock_guard lock(mu_);
  spec_ = spec;
  meta_ = std::move(meta);
  if (has_json_dets) {
    detections_ = std::move(parsed_dets);
  }
  if (has_json_tensors) {
    tensors_ = std::move(parsed_tensors);
  }
  delay_ms_ = delay_ms;
  fail_infer_ = fail_infer;
  loaded_ = true;
  return true;
}

bool StubMlTensorSession::Run(const Frame& frame, MlTensorOutput* out,
                              std::string* error) {
  if (!out) return false;
  out->tensors.clear();
  out->native_detections.clear();
  out->infer_time_us = 0.0;
  if (!frame.holds_image()) {
    if (error) *error = "StubMlTensorSession: invalid frame";
    return false;
  }

  MlModelSpec spec_copy;
  std::vector<MlRawDetection> dets_copy;
  std::vector<MlTensor> tensors_copy;
  OutputGenerator gen_copy;
  double delay_ms = 0.0;
  bool fail_infer = false;
  {
    std::lock_guard lock(mu_);
    if (!loaded_) {
      if (error) *error = "StubMlTensorSession: model not loaded";
      return false;
    }
    spec_copy = spec_;
    dets_copy = detections_;
    tensors_copy = tensors_;
    gen_copy = generator_;
    delay_ms = delay_ms_;
    fail_infer = fail_infer_;
  }

  const int64_t t0 = steady_now_ns();
  if (delay_ms > 0.0) {
    const auto delay_us =
        static_cast<int64_t>(std::llround(delay_ms * kUsPerMs));
    std::this_thread::sleep_for(std::chrono::microseconds(delay_us));
  }
  if (fail_infer) {
    if (error) *error = "StubMlTensorSession: simulated inference failure";
    return false;
  }

  MlResizeMode resize_mode = MlResizeMode::kLetterbox;
  (void)ParseMlResizeMode(spec_copy.resize_mode, &resize_mode);
  out->transform = ComputeMlLetterboxTransform(
      frame.width(), frame.height(), spec_copy.input_width,
      spec_copy.input_height, resize_mode);

  if (gen_copy) {
    if (!gen_copy(frame, out, error)) return false;
  } else {
    out->native_detections = std::move(dets_copy);
    out->tensors = std::move(tensors_copy);
  }

  const int64_t t1 = steady_now_ns();
  out->infer_time_us =
      static_cast<double>(std::max<int64_t>(0, t1 - t0)) /
      static_cast<double>(kNsPerUs);
  return true;
}

MlModelMeta StubMlTensorSession::Metadata() const {
  std::lock_guard lock(mu_);
  return meta_;
}

void StubMlTensorSession::SetDetections(
    std::vector<MlRawDetection> detections) {
  std::lock_guard lock(mu_);
  detections_ = std::move(detections);
}

void StubMlTensorSession::SetTensors(std::vector<MlTensor> tensors) {
  std::lock_guard lock(mu_);
  tensors_ = std::move(tensors);
}

void StubMlTensorSession::SetOutputGenerator(OutputGenerator generator) {
  std::lock_guard lock(mu_);
  generator_ = std::move(generator);
}

MlModelSpec StubMlTensorSession::spec() const {
  std::lock_guard lock(mu_);
  return spec_;
}

bool StubMlTensorSession::is_loaded() const {
  std::lock_guard lock(mu_);
  return loaded_;
}

}  // namespace vision
