#include "core/backends/ml_object_stage.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace vision {
namespace {

bool IsSupportedObjectOutputFormat(std::string_view fmt) noexcept {
  return fmt == "auto" || fmt == "coreml_nms" || fmt == "yolov8" ||
         fmt == "yolov5" || fmt == "rtdetr";
}

}  // namespace

MlObjectStage::MlObjectStage(std::string id,
                             std::shared_ptr<MlInferenceBackend> backend)
    : id_(id.empty() ? "ml_object" : std::move(id)),
      backend_(std::move(backend)),
      backend_injected_(backend_ != nullptr) {}

void MlObjectStage::Configure(const nlohmann::json& config) {
  if (!config.is_object()) {
    throw std::invalid_argument("MlObjectStage config must be a JSON object");
  }

  MlModelSpec next;
  {
    std::lock_guard lock(mu_);
    next = spec_;
  }

  std::string parse_err;
  if (!ParseMlModelSpecFromJson(config, &next, &parse_err)) {
    throw std::invalid_argument(parse_err.empty() ? "invalid ml_object config"
                                                  : parse_err);
  }
  if (!IsSupportedObjectOutputFormat(next.output_format)) {
    throw std::invalid_argument(
        "ml_object.output_format must be one of auto, coreml_nms, yolov8, "
        "yolov5, rtdetr");
  }

  std::shared_ptr<MlInferenceBackend> target_backend;
  if (backend_injected_) {
    {
      std::lock_guard lock(mu_);
      target_backend = backend_;
    }
    // Serialize Load() against concurrent Infer() on the shared injected
    // backend without holding mu_.
    std::lock_guard io_lock(injected_backend_mu_);
    std::string load_err;
    if (!target_backend->Load(next, &load_err)) {
      {
        std::lock_guard lock(mu_);
        last_error_ = load_err;
        has_error_.store(!last_error_.empty(), std::memory_order_release);
      }
      throw std::runtime_error(load_err.empty() ? "failed to load ML model"
                                                : load_err);
    }
    std::lock_guard lock(mu_);
    spec_ = std::move(next);
    loaded_ = true;
    last_error_.clear();
    has_error_.store(false, std::memory_order_release);
    return;
  }

  // Non-injected backend: always build and load a fresh private instance
  // off-lock so concurrent Process() calls continue running Infer() safely on
  // the previous shared_ptr until the atomic swap succeeds.
  target_backend = std::shared_ptr<MlInferenceBackend>(
      CreateMlBackend(next.runtime).release());
  if (!target_backend) {
    std::string err = "unknown ML backend runtime: " + next.runtime;
    {
      std::lock_guard lock(mu_);
      last_error_ = err;
      has_error_.store(true, std::memory_order_release);
    }
    throw std::invalid_argument(err);
  }

  std::string load_err;
  if (!target_backend->Load(next, &load_err)) {
    {
      std::lock_guard lock(mu_);
      last_error_ = load_err;
      has_error_.store(!last_error_.empty(), std::memory_order_release);
    }
    throw std::runtime_error(load_err.empty() ? "failed to load ML model"
                                              : load_err);
  }

  std::lock_guard lock(mu_);
  backend_ = std::move(target_backend);
  spec_ = std::move(next);
  loaded_ = true;
  last_error_.clear();
  has_error_.store(false, std::memory_order_release);
}

void MlObjectStage::Process(const StageContext& ctx, FrameResult& in_out) {
  if (!ctx.frame.holds_image()) return;

  std::shared_ptr<MlInferenceBackend> backend;
  MlModelSpec spec_copy;
  {
    std::lock_guard lock(mu_);
    backend = backend_;
    spec_copy = spec_;
    if (!backend || (!loaded_ && !backend_injected_)) return;
  }

  std::vector<MlRawDetection> raw;
  std::string infer_err;
  bool ok = false;
  if (backend_injected_) {
    std::lock_guard io_lock(injected_backend_mu_);
    ok = backend->Infer(ctx.frame, raw, &infer_err);
  } else {
    ok = backend->Infer(ctx.frame, raw, &infer_err);
  }
  if (!ok) {
    std::lock_guard lock(mu_);
    last_error_ =
        infer_err.empty() ? "ML object inference failed" : std::move(infer_err);
    has_error_.store(true, std::memory_order_release);
    return;
  }
  if (has_error_.load(std::memory_order_acquire)) {
    std::lock_guard lock(mu_);
    last_error_.clear();
    has_error_.store(false, std::memory_order_release);
  }

  const double w = static_cast<double>(ctx.frame.width());
  const double h = static_cast<double>(ctx.frame.height());
  for (const auto& r : raw) {
    if (!std::isfinite(r.confidence)) continue;
    bool box_finite = true;
    for (double v : r.bbox_norm) {
      if (!std::isfinite(v)) box_finite = false;
    }
    if (!box_finite) continue;

    GenericDetection d;
    d.id = r.class_id;
    d.label = r.label;
    if (d.label.empty() && r.class_id >= 0 &&
        static_cast<size_t>(r.class_id) < spec_copy.labels.size()) {
      d.label = spec_copy.labels[static_cast<size_t>(r.class_id)];
    }
    d.confidence = r.confidence;
    d.bbox_norm = r.bbox_norm;
    d.bbox_px = {
        r.bbox_norm[0] * w,
        r.bbox_norm[1] * h,
        r.bbox_norm[2] * w,
        r.bbox_norm[3] * h,
    };
    d.points_px.reserve(r.keypoints_norm.size());
    for (const auto& kp : r.keypoints_norm) {
      if (std::isfinite(kp[0]) && std::isfinite(kp[1])) {
        d.points_px.push_back({kp[0] * w, kp[1] * h});
      }
    }
    d.kind = d.points_px.empty() ? DetectionKind::kObject2D
                                 : DetectionKind::kKeypoints;
    d.metrics["area_px"] =
        std::max(0.0, d.bbox_px[2]) * std::max(0.0, d.bbox_px[3]);
    d.metrics["class_id"] = static_cast<double>(r.class_id);
    in_out.objects.push_back(std::move(d));
  }
}

std::string MlObjectStage::last_error() const {
  std::lock_guard lock(mu_);
  return last_error_;
}

std::shared_ptr<MlInferenceBackend> MlObjectStage::backend() const {
  std::lock_guard lock(mu_);
  return backend_;
}

MlModelSpec MlObjectStage::model_spec() const {
  std::lock_guard lock(mu_);
  return spec_;
}

}  // namespace vision
