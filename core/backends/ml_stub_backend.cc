#include "core/backends/ml_stub_backend.hpp"

#include <algorithm>
#include <cmath>
#include <map>
#include <utility>

namespace vision {
namespace {

struct MlRegistry {
  std::mutex mu;
  std::map<std::string, MlBackendFactory, std::less<>> factories;

  MlRegistry() {
    factories.emplace("stub", []() -> std::unique_ptr<MlInferenceBackend> {
      return std::make_unique<StubMlBackend>();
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
        if (error) *error = "stub detection bbox_norm must contain finite numbers";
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
          !kp[1].is_number()) {
        if (error) *error = "stub detection keypoint must be [x, y]";
        return false;
      }
      d.keypoints_norm.push_back({kp[0].get<double>(), kp[1].get<double>()});
    }
  }
  *out = std::move(d);
  return true;
}

}  // namespace

void RegisterMlBackendFactory(std::string runtime, MlBackendFactory factory) {
  if (runtime.empty() || !factory) return;
  auto& reg = GetMlRegistry();
  std::lock_guard lock(reg.mu);
  reg.factories[std::move(runtime)] = std::move(factory);
}

std::unique_ptr<MlInferenceBackend> CreateMlBackend(std::string_view runtime) {
  auto& reg = GetMlRegistry();
  std::lock_guard lock(reg.mu);
  auto it = reg.factories.find(runtime);
  if (it == reg.factories.end() || !it->second) return nullptr;
  return it->second();
}

bool StubMlBackend::Load(const MlModelSpec& spec, std::string* error) {
  if (spec.input_width <= 0 || spec.input_height <= 0) {
    if (error) *error = "StubMlBackend: input_width and input_height must be > 0";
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
  {
    std::lock_guard lock(mu_);
    if (!loaded_) {
      if (error) *error = "StubMlBackend: model not loaded";
      return false;
    }
    spec_copy = spec_;
    dets_copy = detections_;
    gen_copy = generator_;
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

}  // namespace vision
