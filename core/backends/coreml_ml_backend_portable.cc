#include "core/backends/coreml_ml_backend.hpp"

namespace vision {
namespace {

class UnavailableCoreMlTensorSession final : public MlTensorSession {
 public:
  std::string name() const override { return "coreml-unavailable"; }
  std::string runtime() const override { return "coreml"; }

  bool Load(const MlModelSpec& /*spec*/, std::string* error) override {
    if (error) {
      *error = "CoreML runtime is only available on macOS (Apple Silicon)";
    }
    return false;
  }

  bool Run(const Frame& /*frame*/, MlTensorOutput* /*out*/,
           std::string* error) override {
    if (error) {
      *error = "CoreML runtime is only available on macOS (Apple Silicon)";
    }
    return false;
  }

  MlModelMeta Metadata() const override { return {}; }
};

}  // namespace

bool IsCoreMlBackendAvailable() noexcept { return false; }

std::unique_ptr<MlTensorSession> CreateCoreMlTensorSession() {
  return std::make_unique<UnavailableCoreMlTensorSession>();
}

}  // namespace vision
