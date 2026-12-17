#pragma once

#include <atomic>
#include <memory>
#include <mutex>
#include <string>

#include <nlohmann/json.hpp>

#include "core/backends/ml_postprocess.hpp"
#include "core/ml_backend.hpp"
#include "core/pipeline_stage.hpp"

namespace vision {

// PipelineStage wrapping a pluggable MlTensorSession (e.g. CoreML Depth
// Anything v2 or deterministic test stub) to produce a dense 2D monocular
// depth map on FrameResult::depth.
class MlDepthStage final : public PipelineStage {
 public:
  explicit MlDepthStage(std::string id = "ml_depth",
                        std::shared_ptr<MlTensorSession> session = nullptr);
  ~MlDepthStage() override = default;

  std::string id() const override { return id_; }
  std::string kind() const override { return "ml_depth"; }

  void Configure(const nlohmann::json& config) override;
  void Process(const StageContext& ctx, FrameResult& in_out) override;
  std::string last_error() const override;

  std::shared_ptr<MlTensorSession> session() const;
  MlModelSpec model_spec() const;
  DepthDecodeOptions decode_options() const;

 private:
  const std::string id_;
  // Protects metadata/pointers (`session_`, `spec_`, `decode_opts_`,
  // `loaded_`, `last_error_`). Never held across Load(), Run(), or decode.
  mutable std::mutex mu_;
  // Serializes Load() and Run() solely when a caller injected a shared
  // session instance that cannot be replaced with a fresh factory instance.
  // Lock order: injected_session_mu_ -> mu_ (never reversed).
  std::mutex injected_session_mu_;
  std::shared_ptr<MlTensorSession> session_;
  const bool session_injected_{false};
  MlModelSpec spec_{};
  DepthDecodeOptions decode_opts_{};
  bool loaded_{false};
  std::string last_error_;
  std::atomic<bool> has_error_{false};
};

}  // namespace vision
