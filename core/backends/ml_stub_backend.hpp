#pragma once

#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include "core/ml_backend.hpp"

namespace vision {

// Deterministic ML inference backend for tests and schema validation without
// external CoreML / ONNX Runtime dependencies.
class StubMlBackend final : public MlInferenceBackend {
 public:
  using DetectionGenerator =
      std::function<std::vector<MlRawDetection>(const Frame&)>;

  StubMlBackend() = default;
  ~StubMlBackend() override = default;

  std::string name() const override { return "stub-ml"; }
  bool Load(const MlModelSpec& spec, std::string* error) override;
  bool Infer(const Frame& frame, std::vector<MlRawDetection>& out,
             std::string* error) override;

  void SetDetections(std::vector<MlRawDetection> detections);
  void SetDetectionGenerator(DetectionGenerator generator);
  MlModelSpec spec() const;
  bool is_loaded() const;

 private:
  mutable std::mutex mu_;
  bool loaded_{false};
  MlModelSpec spec_{};
  std::vector<MlRawDetection> detections_;
  DetectionGenerator generator_;
};

}  // namespace vision
