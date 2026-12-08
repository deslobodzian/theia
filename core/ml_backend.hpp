#pragma once

#include <array>
#include <functional>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/frame.hpp"

namespace vision {

struct MlModelSpec {
  std::string model_path;
  // Canonical runtimes: "coreml", "onnx", "stub" (plus custom registered).
  std::string runtime{"stub"};
  int input_width{640};
  int input_height{640};
  std::vector<std::string> labels;
  double confidence_threshold{0.5};
  nlohmann::json options = nlohmann::json::object();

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

class MlInferenceBackend {
 public:
  virtual ~MlInferenceBackend() = default;

  virtual std::string name() const = 0;
  virtual bool Load(const MlModelSpec& spec, std::string* error) = 0;
  virtual bool Infer(const Frame& frame, std::vector<MlRawDetection>& out,
                     std::string* error) = 0;
};

using MlBackendFactory = std::function<std::unique_ptr<MlInferenceBackend>()>;

void RegisterMlBackendFactory(std::string runtime, MlBackendFactory factory);
std::unique_ptr<MlInferenceBackend> CreateMlBackend(std::string_view runtime);

}  // namespace vision
