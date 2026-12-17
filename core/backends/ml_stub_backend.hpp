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
  double delay_ms_{0.0};
  bool fail_infer_{false};
};

// Deterministic tensor-level ML session for testing both object detection and
// dense-prediction stages (e.g. monocular depth) without native model files.
class StubMlTensorSession final : public MlTensorSession {
 public:
  using OutputGenerator =
      std::function<bool(const Frame&, MlTensorOutput*, std::string*)>;

  StubMlTensorSession() = default;
  ~StubMlTensorSession() override = default;

  std::string name() const override { return "stub-ml-tensor"; }
  std::string runtime() const override { return "stub"; }
  bool Load(const MlModelSpec& spec, std::string* error) override;
  bool Run(const Frame& frame, MlTensorOutput* out,
           std::string* error) override;
  MlModelMeta Metadata() const override;

  void SetDetections(std::vector<MlRawDetection> detections);
  void SetTensors(std::vector<MlTensor> tensors);
  void SetOutputGenerator(OutputGenerator generator);
  MlModelSpec spec() const;
  bool is_loaded() const;

 private:
  mutable std::mutex mu_;
  bool loaded_{false};
  MlModelSpec spec_{};
  MlModelMeta meta_{};
  std::vector<MlRawDetection> detections_;
  std::vector<MlTensor> tensors_;
  OutputGenerator generator_;
  double delay_ms_{0.0};
  bool fail_infer_{false};
};

}  // namespace vision
