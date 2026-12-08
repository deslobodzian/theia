#pragma once

#include <memory>
#include <mutex>
#include <string>

#include <nlohmann/json.hpp>

#include "core/ml_backend.hpp"
#include "core/pipeline_stage.hpp"

namespace vision {

// PipelineStage wrapping a pluggable MlInferenceBackend and converting
// MlRawDetection outputs into FrameResult::objects (GenericDetection).
class MlObjectStage final : public PipelineStage {
 public:
  explicit MlObjectStage(std::string id = "ml_object",
                         std::shared_ptr<MlInferenceBackend> backend = nullptr);
  ~MlObjectStage() override = default;

  std::string id() const override { return id_; }
  std::string kind() const override { return "ml_object"; }

  void Configure(const nlohmann::json& config) override;
  void Process(const StageContext& ctx, FrameResult& in_out) override;
  std::string last_error() const override;

  std::shared_ptr<MlInferenceBackend> backend() const;
  MlModelSpec model_spec() const;

 private:
  const std::string id_;
  mutable std::mutex mu_;
  std::shared_ptr<MlInferenceBackend> backend_;
  bool backend_injected_{false};
  MlModelSpec spec_{};
  bool loaded_{false};
  std::string last_error_;
};

}  // namespace vision
