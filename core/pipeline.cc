#include "core/detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <utility>

#include "core/backends/apriltag_stage.hpp"
#include "core/backends/color_blob_stage.hpp"
#include "core/backends/gpu_apriltag_backend.hpp"
#include "core/backends/ml_object_stage.hpp"
#include "core/pipeline_stage.hpp"

namespace vision {
namespace {

std::string PipelineModeToString(gpu_apriltags::PipelineMode m) {
  return (m == gpu_apriltags::PipelineMode::SparseMegakernel) ? "sparse"
                                                              : "dense";
}

std::string RoiModeToString(gpu_apriltags::RoiMode m) {
  switch (m) {
    case gpu_apriltags::RoiMode::Disabled:
      return "disabled";
    case gpu_apriltags::RoiMode::AutoTileFilter:
      return "auto_tile";
    case gpu_apriltags::RoiMode::TemporalTracking:
      return "temporal";
    case gpu_apriltags::RoiMode::ExternalMask:
      return "external";
    case gpu_apriltags::RoiMode::DirectEsmTracking:
      return "direct_esm";
  }
  return "auto_tile";
}

struct StageRegistry {
  std::mutex mu;
  std::map<std::string, StageFactory, std::less<>> factories;

  StageRegistry() {
    factories.emplace("apriltag", [](const PipelineStageSpec& spec)
                                      -> std::shared_ptr<PipelineStage> {
      auto stage = std::make_shared<AprilTagStage>(
          spec.id.empty() ? "apriltag" : spec.id);
      if (spec.config.is_object() && !spec.config.empty()) {
        stage->Configure(spec.config);
      }
      return stage;
    });
    factories.emplace("color", [](const PipelineStageSpec& spec)
                                   -> std::shared_ptr<PipelineStage> {
      auto stage =
          std::make_shared<ColorBlobStage>(spec.id.empty() ? "color" : spec.id);
      if (spec.config.is_object() && !spec.config.empty()) {
        stage->Configure(spec.config);
      }
      return stage;
    });
    factories.emplace("ml_object", [](const PipelineStageSpec& spec)
                                       -> std::shared_ptr<PipelineStage> {
      auto stage = std::make_shared<MlObjectStage>(
          spec.id.empty() ? "ml_object" : spec.id);
      if (spec.config.is_object() && !spec.config.empty()) {
        stage->Configure(spec.config);
      }
      return stage;
    });
  }
};

StageRegistry& GetStageRegistry() {
  static StageRegistry* reg = new StageRegistry();
  return *reg;
}

}  // namespace

void RegisterStageFactory(std::string kind, StageFactory factory) {
  if (kind.empty() || !factory) return;
  auto& reg = GetStageRegistry();
  std::lock_guard lock(reg.mu);
  reg.factories[std::move(kind)] = std::move(factory);
}

bool IsRegisteredPipelineStageKind(std::string_view kind) {
  if (kind.empty()) return false;
  auto& reg = GetStageRegistry();
  std::lock_guard lock(reg.mu);
  return reg.factories.find(kind) != reg.factories.end();
}

bool ValidatePipelineStageSpec(const PipelineStageSpec& spec,
                               std::string* error) {
  if (spec.kind.empty()) {
    if (error) *error = "pipeline stage kind must not be empty";
    return false;
  }
  if (spec.kind == "apriltag") {
    if (!IsRegisteredPipelineStageKind(spec.kind)) {
      if (error) *error = "unknown pipeline stage kind: " + spec.kind;
      return false;
    }
    return AprilTagStage::ValidateConfig(
        spec.config.is_null() ? nlohmann::json::object() : spec.config, error);
  }
  return CreatePipelineStage(spec, error) != nullptr;
}

uint64_t AprilTagBackendBuildCountForTesting() noexcept {
  return AprilTagStage::BackendBuildCountForTesting();
}

std::shared_ptr<PipelineStage> CreatePipelineStage(const PipelineStageSpec& spec,
                                                   std::string* error) {
  if (spec.kind.empty()) {
    if (error) *error = "pipeline stage kind must not be empty";
    return nullptr;
  }
  StageFactory factory;
  {
    auto& reg = GetStageRegistry();
    std::lock_guard lock(reg.mu);
    auto it = reg.factories.find(spec.kind);
    if (it != reg.factories.end()) factory = it->second;
  }
  if (!factory) {
    if (error) *error = "unknown pipeline stage kind: " + spec.kind;
    return nullptr;
  }
  try {
    auto stage = factory(spec);
    if (!stage) {
      if (error) *error = "stage factory returned null for kind: " + spec.kind;
      return nullptr;
    }
    return stage;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return nullptr;
  } catch (...) {
    if (error) *error = "unknown error creating stage of kind: " + spec.kind;
    return nullptr;
  }
}

nlohmann::json PipelineStageSpec::ToJson() const {
  return {
      {"id", id},
      {"kind", kind},
      {"enabled", enabled},
      {"config", config.is_object() ? config : nlohmann::json::object()},
  };
}

nlohmann::json DetectorSettings::ToJson() const {
  return {
      {"backend", backend},
      {"family", family},
      {"quad_decimate", quad_decimate},
      {"quad_sigma", quad_sigma},
      {"cpu_threads", cpu_threads},
      {"refine_edges", refine_edges},
      {"refine_photometric_interior", refine_photometric_interior},
      {"allow_contiguous_3bit", allow_contiguous_3bit},
      {"max_hamming", max_hamming},
      {"min_decision_margin", min_decision_margin},
      {"min_tag_px", min_tag_px},
      {"gpu_pipeline_mode", PipelineModeToString(gpu_pipeline_mode)},
      {"gpu_roi_mode", RoiModeToString(gpu_roi_mode)},
  };
}

void DetectorSettings::ApplyJsonPatch(const nlohmann::json& j) {
  if (!j.is_object()) return;
  DetectorSettings next = *this;
  if (j.contains("backend")) {
    if (!j["backend"].is_string()) {
      throw std::invalid_argument("detector.backend must be a string");
    }
    const auto s = j["backend"].get<std::string>();
    if (s != "auto" && s != "metal" && s != "dense" && s != "sparse" &&
        s != "esm" && s != "cpu") {
      throw std::invalid_argument(
          "detector.backend must be one of auto, metal, dense, sparse, esm, "
          "cpu");
    }
    next.backend = s;
  }
  if (j.contains("family")) {
    if (!j["family"].is_string()) {
      throw std::invalid_argument("detector.family must be a string");
    }
    const auto s = j["family"].get<std::string>();
    if (s != "tag36h11" && s != "tag25h9" && s != "tag16h5" &&
        s != "tagStandard41h12") {
      throw std::invalid_argument(
          "detector.family must be one of tag36h11, tag25h9, tag16h5, "
          "tagStandard41h12");
    }
    next.family = s;
  }
  if (j.contains("quad_decimate")) {
    if (!j["quad_decimate"].is_number()) {
      throw std::invalid_argument("detector.quad_decimate must be a number");
    }
    const float v = j["quad_decimate"].get<float>();
    if (!std::isfinite(v)) {
      throw std::invalid_argument("detector.quad_decimate must be finite");
    }
    next.quad_decimate = std::clamp(v, kMinQuadDecimate, kMaxQuadDecimate);
  }
  if (j.contains("quad_sigma")) {
    if (!j["quad_sigma"].is_number()) {
      throw std::invalid_argument("detector.quad_sigma must be a number");
    }
    const float v = j["quad_sigma"].get<float>();
    if (!std::isfinite(v)) {
      throw std::invalid_argument("detector.quad_sigma must be finite");
    }
    next.quad_sigma = std::clamp(v, kMinQuadSigma, kMaxQuadSigma);
  }
  if (j.contains("cpu_threads")) {
    if (!j["cpu_threads"].is_number_integer()) {
      throw std::invalid_argument("detector.cpu_threads must be an integer");
    }
    next.cpu_threads = std::clamp(j["cpu_threads"].get<int>(), kMinCpuThreads,
                                  kMaxCpuThreads);
  }
  if (j.contains("refine_edges")) {
    if (!j["refine_edges"].is_boolean()) {
      throw std::invalid_argument("detector.refine_edges must be boolean");
    }
    next.refine_edges = j["refine_edges"].get<bool>();
  }
  if (j.contains("refine_photometric_interior")) {
    if (!j["refine_photometric_interior"].is_boolean()) {
      throw std::invalid_argument(
          "detector.refine_photometric_interior must be boolean");
    }
    next.refine_photometric_interior =
        j["refine_photometric_interior"].get<bool>();
  }
  if (j.contains("allow_contiguous_3bit")) {
    if (!j["allow_contiguous_3bit"].is_boolean()) {
      throw std::invalid_argument(
          "detector.allow_contiguous_3bit must be boolean");
    }
    next.allow_contiguous_3bit = j["allow_contiguous_3bit"].get<bool>();
  }
  if (j.contains("max_hamming")) {
    if (!j["max_hamming"].is_number_integer()) {
      throw std::invalid_argument("detector.max_hamming must be an integer");
    }
    next.max_hamming =
        std::clamp(j["max_hamming"].get<int>(), kMinHamming, kMaxHamming);
  }
  if (j.contains("min_decision_margin")) {
    if (!j["min_decision_margin"].is_number()) {
      throw std::invalid_argument(
          "detector.min_decision_margin must be a number");
    }
    const double v = j["min_decision_margin"].get<double>();
    if (!std::isfinite(v)) {
      throw std::invalid_argument(
          "detector.min_decision_margin must be finite");
    }
    next.min_decision_margin =
        std::clamp(v, kMinDecisionMargin, kMaxDecisionMargin);
  }
  if (j.contains("min_tag_px")) {
    if (!j["min_tag_px"].is_number_integer()) {
      throw std::invalid_argument("detector.min_tag_px must be an integer");
    }
    const int64_t raw = j["min_tag_px"].get<int64_t>();
    next.min_tag_px = static_cast<uint32_t>(std::clamp<int64_t>(
        raw, static_cast<int64_t>(kMinTagPx), static_cast<int64_t>(kMaxTagPx)));
  }
  if (j.contains("gpu_pipeline_mode")) {
    if (!j["gpu_pipeline_mode"].is_string()) {
      throw std::invalid_argument(
          "detector.gpu_pipeline_mode must be a string");
    }
    const auto s = j["gpu_pipeline_mode"].get<std::string>();
    if (s == "dense") {
      next.gpu_pipeline_mode = gpu_apriltags::PipelineMode::DenseAprilTag3;
    } else if (s == "sparse") {
      next.gpu_pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
    } else {
      throw std::invalid_argument(
          "detector.gpu_pipeline_mode must be 'dense' or 'sparse'");
    }
  }
  if (j.contains("gpu_roi_mode")) {
    if (!j["gpu_roi_mode"].is_string()) {
      throw std::invalid_argument("detector.gpu_roi_mode must be a string");
    }
    const auto s = j["gpu_roi_mode"].get<std::string>();
    if (s == "disabled") {
      next.gpu_roi_mode = gpu_apriltags::RoiMode::Disabled;
    } else if (s == "auto_tile") {
      next.gpu_roi_mode = gpu_apriltags::RoiMode::AutoTileFilter;
    } else if (s == "temporal") {
      next.gpu_roi_mode = gpu_apriltags::RoiMode::TemporalTracking;
    } else if (s == "external") {
      next.gpu_roi_mode = gpu_apriltags::RoiMode::ExternalMask;
    } else if (s == "direct_esm") {
      next.gpu_roi_mode = gpu_apriltags::RoiMode::DirectEsmTracking;
    } else {
      throw std::invalid_argument(
          "detector.gpu_roi_mode must be one of disabled, auto_tile, temporal, "
          "external, direct_esm");
    }
  }
  *this = std::move(next);
}

nlohmann::json FrameResult::ToJson() const {
  nlohmann::json tags_arr = nlohmann::json::array();
  for (const auto& t : tags) {
    nlohmann::json corners = nlohmann::json::array();
    for (const auto& c : t.corners_px) {
      corners.push_back(c[0]);
      corners.push_back(c[1]);
    }
    nlohmann::json tj = {
        {"tag_id", t.tag_id},
        {"family", t.family},
        {"hamming", t.hamming},
        {"decision_margin", t.decision_margin},
        {"corners_px", corners},
        {"center_px", {t.center_px[0], t.center_px[1]}},
        {"valid", t.valid},
        {"reject_reason",
         t.reject_reason.empty() ? nlohmann::json(nullptr)
                                 : nlohmann::json(t.reject_reason)},
        {"reprojection_error_px", t.reprojection_error_px},
        {"ambiguity", t.ambiguity},
        {"range_m", t.range_m},
    };
    if (t.T_cam_tag.has_value()) {
      const auto p = Pose3d::FromSE3(*t.T_cam_tag);
      tj["t_cam_tag"] = {p.x_m, p.y_m, p.z_m};
    }
    tags_arr.push_back(std::move(tj));
  }

  nlohmann::json objs_arr = nlohmann::json::array();
  for (const auto& o : objects) {
    nlohmann::json pts = nlohmann::json::array();
    for (const auto& p : o.points_px) pts.push_back({p[0], p[1]});
    objs_arr.push_back({
        {"kind", static_cast<uint32_t>(o.kind)},
        {"id", o.id},
        {"label", o.label},
        {"confidence", o.confidence},
        {"bbox_px", o.bbox_px},
        {"bbox_norm", o.bbox_norm},
        {"points_px", pts},
        {"metrics", o.metrics},
    });
  }

  return {
      {"camera_id", camera_id},
      {"camera_name", camera_name},
      {"sequence", sequence_number},
      {"capture_ns", capture_time_ns},
      {"frame_age_ms", frame_age_ms},
      {"process_us", process_time_us},
      {"gpu_us", gpu_time_us},
      {"width", width},
      {"height", height},
      {"backend", backend_name},
      {"tracked_with_esm", tracked_with_esm},
      {"success", success},
      {"error", error_message},
      {"calibrated_for_resolution", calibrated_for_resolution},
      {"unknown_tag_ids", unknown_tag_ids},
      {"is_single_tag", is_single_tag},
      {"pose_trust", pose_trust},
      {"high_ambiguity_warning", high_ambiguity_warning},
      {"tags", std::move(tags_arr)},
      {"objects", std::move(objs_arr)},
      {"pose",
       {
           {"valid", pose.valid},
           {"timestamp_ns", pose.timestamp_ns},
           {"x_m", pose.pose_2d.x_m},
           {"y_m", pose.pose_2d.y_m},
           {"z_m", pose.pose_3d.z_m},
           {"yaw_rad", pose.pose_2d.yaw_rad},
           {"qw", pose.pose_3d.qw},
           {"qx", pose.pose_3d.qx},
           {"qy", pose.pose_3d.qy},
           {"qz", pose.pose_3d.qz},
           {"x_std_m", pose.x_std_m},
           {"y_std_m", pose.y_std_m},
           {"yaw_std_rad", pose.yaw_std_rad},
           {"reproj_rms_px", pose.reproj_rms_px},
           {"ambiguity_ratio", pose.ambiguity_ratio},
           {"tag_count", pose.tag_count},
           {"rejected_tag_count", pose.rejected_tag_count},
           {"used_imu_prior", pose.used_imu_prior},
       }},
  };
}

VisionPipeline::VisionPipeline(PipelineConfig config,
                               std::shared_ptr<DetectorBackend> custom_backend)
    : config_(std::move(config)),
      custom_backend_injected_(custom_backend != nullptr),
      injected_backend_(std::move(custom_backend)) {
  if (config_.calibrated && config_.enforce_calibrated_size &&
      (config_.camera_model.width <= 0 || config_.camera_model.height <= 0)) {
    throw std::invalid_argument(
        "VisionPipeline: camera_model image_width and image_height must be "
        "positive when enforce_calibrated_size is true");
  }
  std::lock_guard lock(config_mu_);
  InitializeStagesLocked(config_, injected_backend_);
}

VisionPipeline::~VisionPipeline() = default;

bool VisionPipeline::IsGpuBackendAvailable() noexcept {
  return IsMetalGpuDetectorAvailable();
}

std::shared_ptr<PipelineStage> VisionPipeline::CreateStageForSpecLocked(
    const PipelineStageSpec& spec, std::string* error) const {
  if (spec.kind.empty()) {
    if (error) *error = "pipeline stage kind must not be empty";
    return nullptr;
  }
  auto it = stage_factories_.find(spec.kind);
  if (it != stage_factories_.end() && it->second) {
    try {
      auto stage = it->second(spec);
      if (!stage) {
        if (error) *error = "stage factory returned null for kind: " + spec.kind;
        return nullptr;
      }
      return stage;
    } catch (const std::exception& e) {
      if (error) *error = e.what();
      return nullptr;
    } catch (...) {
      if (error) *error = "unknown error creating stage: " + spec.kind;
      return nullptr;
    }
  }
  if (spec.kind == "apriltag") {
    try {
      auto stage = std::make_shared<AprilTagStage>(
          spec.id.empty() ? "apriltag" : spec.id, injected_backend_,
          config_.detector, config_.camera_model, config_.on_thread_start);
      if (spec.config.is_object() && !spec.config.empty()) {
        stage->Configure(spec.config);
      }
      return stage;
    } catch (const std::exception& e) {
      if (error) *error = e.what();
      return nullptr;
    }
  }
  return CreatePipelineStage(spec, error);
}

void VisionPipeline::InitializeStagesLocked(
    const PipelineConfig& cfg,
    std::shared_ptr<DetectorBackend> custom_backend) {
  stages_.clear();
  active_backend_name_ = "none";
  bool passed_custom_backend = false;

  for (const auto& spec : cfg.pipeline_stages) {
    if (!spec.enabled) continue;
    std::shared_ptr<PipelineStage> stage;
    std::string err;
    if (spec.kind == "apriltag" && !passed_custom_backend) {
      passed_custom_backend = true;
      stage = std::make_shared<AprilTagStage>(
          spec.id.empty() ? "apriltag" : spec.id, custom_backend, cfg.detector,
          cfg.camera_model, cfg.on_thread_start);
      if (spec.config.is_object() && !spec.config.empty()) {
        stage->Configure(spec.config);
      }
    } else {
      stage = CreateStageForSpecLocked(spec, &err);
      if (!stage) {
        throw std::invalid_argument(
            err.empty() ? ("failed to initialize stage: " + spec.kind) : err);
      }
    }
    if (active_backend_name_ == "none") {
      if (auto at = std::dynamic_pointer_cast<AprilTagStage>(stage)) {
        active_backend_name_ = at->ActiveBackendName();
      }
    }
    stages_.push_back(std::move(stage));
  }
}

void VisionPipeline::AddCustomDetector(std::string name,
                                       CustomDetectorHook hook) {
  std::lock_guard lock(config_mu_);
  custom_detectors_.emplace_back(std::move(name), std::move(hook));
}

void VisionPipeline::SetStages(
    std::vector<std::shared_ptr<PipelineStage>> stages) {
  std::vector<std::shared_ptr<PipelineStage>> filtered;
  std::vector<PipelineStageSpec> specs;
  std::string backend_name = "none";
  filtered.reserve(stages.size());
  specs.reserve(stages.size());
  for (auto& s : stages) {
    if (!s) continue;
    if (backend_name == "none") {
      if (auto at = std::dynamic_pointer_cast<AprilTagStage>(s)) {
        backend_name = at->ActiveBackendName();
      }
    }
    specs.push_back(PipelineStageSpec{
        .id = s->id(),
        .kind = s->kind(),
        .enabled = true,
        .config = nlohmann::json::object(),
    });
    filtered.push_back(std::move(s));
  }
  std::lock_guard lock(config_mu_);
  stages_ = std::move(filtered);
  config_.pipeline_stages = std::move(specs);
  active_backend_name_ = std::move(backend_name);
}

bool VisionPipeline::ConfigureStagesFromSpecs(
    const std::vector<PipelineStageSpec>& specs, std::string* error) {
  if (specs.size() > kMaxPipelineStages) {
    if (error) {
      *error = "pipeline_stages exceeds maximum of " +
               std::to_string(kMaxPipelineStages) + " stages";
    }
    return false;
  }
  std::map<std::string, StageFactory, std::less<>> local_factories;
  DetectorSettings det;
  gpu_apriltags::CameraModel cam_model;
  ThreadInitHook thread_hook;
  std::shared_ptr<DetectorBackend> custom_backend;
  {
    std::lock_guard lock(config_mu_);
    local_factories = stage_factories_;
    det = config_.detector;
    cam_model = config_.camera_model;
    thread_hook = config_.on_thread_start;
    custom_backend = injected_backend_;
  }

  // Pass 1: validate every spec and build lightweight/custom stages before
  // constructing any heavy AprilTag detector backend so refused configurations
  // never construct and discard a detector.
  std::vector<std::shared_ptr<PipelineStage>> built(specs.size());
  std::vector<size_t> apriltag_indices;
  apriltag_indices.reserve(specs.size());

  for (size_t i = 0; i < specs.size(); ++i) {
    const auto& spec = specs[i];
    if (spec.kind.empty()) {
      if (error) *error = "pipeline stage kind must not be empty";
      return false;
    }
    if (!spec.enabled) continue;

    auto fit = local_factories.find(spec.kind);
    if (fit != local_factories.end() && fit->second) {
      try {
        built[i] = fit->second(spec);
      } catch (const std::exception& e) {
        if (error) *error = e.what();
        return false;
      } catch (...) {
        if (error) *error = "unknown error creating stage: " + spec.kind;
        return false;
      }
      if (!built[i]) {
        if (error) *error = "stage factory returned null for kind: " + spec.kind;
        return false;
      }
    } else if (spec.kind == "apriltag") {
      if (!AprilTagStage::ValidateConfig(
              spec.config.is_null() ? nlohmann::json::object() : spec.config,
              error)) {
        return false;
      }
      apriltag_indices.push_back(i);
    } else {
      built[i] = CreatePipelineStage(spec, error);
      if (!built[i]) return false;
    }
  }

  // Pass 2: construct AprilTag stages now that all specs are validated.
  bool passed_custom = false;
  for (size_t idx : apriltag_indices) {
    const auto& spec = specs[idx];
    try {
      auto stage = std::make_shared<AprilTagStage>(
          spec.id.empty() ? "apriltag" : spec.id,
          passed_custom ? nullptr : custom_backend, det, cam_model,
          thread_hook);
      passed_custom = true;
      if (spec.config.is_object() && !spec.config.empty()) {
        stage->Configure(spec.config);
      }
      built[idx] = std::move(stage);
    } catch (const std::exception& e) {
      if (error) *error = e.what();
      return false;
    }
  }

  std::vector<std::shared_ptr<PipelineStage>> next_stages;
  next_stages.reserve(specs.size());
  std::string next_backend_name = "none";
  for (auto& stage : built) {
    if (!stage) continue;
    if (next_backend_name == "none") {
      if (auto at = std::dynamic_pointer_cast<AprilTagStage>(stage)) {
        next_backend_name = at->ActiveBackendName();
      }
    }
    next_stages.push_back(std::move(stage));
  }

  std::lock_guard lock(config_mu_);
  stages_ = std::move(next_stages);
  config_.pipeline_stages = specs;
  active_backend_name_ = std::move(next_backend_name);
  return true;
}

void VisionPipeline::RegisterStageFactory(std::string kind,
                                          StageFactory factory) {
  if (kind.empty() || !factory) return;
  std::lock_guard lock(config_mu_);
  stage_factories_[std::move(kind)] = std::move(factory);
}

std::vector<std::shared_ptr<PipelineStage>>
VisionPipeline::GetStagesSnapshot() const {
  std::lock_guard lock(config_mu_);
  return stages_;
}

void VisionPipeline::UpdateDetectorSettings(const DetectorSettings& settings) {
  std::lock_guard lock(config_mu_);
  if (settings == config_.detector) return;
  config_.detector = settings;
  ++detector_settings_version_;
  bool has_apriltag = false;
  bool custom = custom_backend_injected_;
  for (const auto& s : stages_) {
    if (auto at = std::dynamic_pointer_cast<AprilTagStage>(s)) {
      has_apriltag = true;
      custom = at->custom_backend_injected();
      break;
    }
  }
  if (has_apriltag && !custom) {
    active_backend_name_ = AprilTagStage::PredictBackendName(settings);
  }
}

void VisionPipeline::UpdateCameraModel(
    const gpu_apriltags::CameraModel& camera_model) {
  std::lock_guard lock(config_mu_);
  config_.camera_model = camera_model;
}

void VisionPipeline::UpdateCalibration(
    const gpu_apriltags::CameraModel& camera_model, bool calibrated) {
  std::lock_guard lock(config_mu_);
  config_.camera_model = camera_model;
  config_.calibrated = calibrated;
}

void VisionPipeline::SetCalibrated(bool calibrated) {
  std::lock_guard lock(config_mu_);
  config_.calibrated = calibrated;
}

void VisionPipeline::UpdateExtrinsics(
    std::optional<CameraExtrinsics> extrinsics) {
  std::lock_guard lock(config_mu_);
  config_.extrinsics = (extrinsics && IsValidExtrinsics(*extrinsics))
                           ? std::move(extrinsics)
                           : std::nullopt;
}

void VisionPipeline::UpdateFieldLayout(const FieldLayout& layout) {
  std::lock_guard lock(config_mu_);
  config_.layout = layout;
}

void VisionPipeline::UpdateLatencyOffsetMs(double latency_offset_ms) {
  if (!std::isfinite(latency_offset_ms)) return;
  std::lock_guard lock(config_mu_);
  config_.latency_offset_ms = std::clamp(
      latency_offset_ms, -kMaxLatencyOffsetMs, kMaxLatencyOffsetMs);
}

PipelineConfig VisionPipeline::GetConfigSnapshot() const {
  std::lock_guard lock(config_mu_);
  return config_;
}

std::string VisionPipeline::ActiveBackendName() const {
  std::lock_guard lock(config_mu_);
  return active_backend_name_;
}

uint64_t VisionPipeline::frame_size_rejected_count() const noexcept {
  return frame_size_rejected_count_.load(std::memory_order_relaxed);
}

FrameResult VisionPipeline::ProcessFrame(
    const Frame& frame, const gpu_apriltags::ImuPrior* imu_prior,
    const gpu_apriltags::RollingShutterMotion* rolling_shutter) {
  const int64_t t_start = steady_now_ns();

  std::lock_guard proc_lock(process_mu_);
  PipelineConfig cfg;
  std::vector<std::shared_ptr<PipelineStage>> stages_copy;
  std::vector<std::pair<std::string, CustomDetectorHook>> custom_hooks;
  uint64_t det_ver = 0;
  {
    std::lock_guard cfg_lock(config_mu_);
    cfg = config_;
    stages_copy = stages_;
    custom_hooks = custom_detectors_;
    det_ver = detector_settings_version_;
  }

  const int64_t effective_capture_ns = ComputeEffectiveCaptureNs(
      frame, cfg.camera_model.readout_time_s, cfg.latency_offset_ms,
      cfg.correct_capture_midpoint);

  FrameResult result;
  result.camera_id = cfg.camera_id;
  result.camera_name = cfg.camera_name;
  result.sequence_number = frame.sequence_number();
  result.capture_time_ns = effective_capture_ns;
  result.width = frame.width();
  result.height = frame.height();
  result.backend_name = "none";
  result.pose.timestamp_ns = effective_capture_ns;
  result.pose_trust = "invalid";

  auto finalize_timing = [&]() {
    const int64_t t_end = steady_now_ns();
    result.process_time_us =
        static_cast<double>(t_end - t_start) / static_cast<double>(kNsPerUs);
    if (effective_capture_ns > 0 && t_end >= effective_capture_ns) {
      result.frame_age_ms =
          static_cast<double>(t_end - effective_capture_ns) * kMsPerNs;
    } else {
      result.frame_age_ms = 0.0;
    }
  };

  if (!frame.holds_image()) {
    result.success = false;
    result.calibrated_for_resolution = false;
    result.error_message = "empty or invalid frame buffer";
    finalize_timing();
    return result;
  }

  const bool size_matches =
      (static_cast<int>(frame.width()) == cfg.camera_model.width &&
       static_cast<int>(frame.height()) == cfg.camera_model.height &&
       cfg.camera_model.fx > 0.0 && cfg.camera_model.fy > 0.0);
  const bool is_calibrated_for_res = cfg.calibrated && size_matches;
  result.calibrated_for_resolution = is_calibrated_for_res;

  if (cfg.calibrated && cfg.enforce_calibrated_size && !size_matches) {
    frame_size_rejected_count_.fetch_add(1, std::memory_order_relaxed);
    result.success = false;
    result.pose_trust = "uncalibrated";
    result.error_message =
        "frame size " + std::to_string(frame.width()) + "x" +
        std::to_string(frame.height()) + " does not match calibrated size " +
        std::to_string(cfg.camera_model.width) + "x" +
        std::to_string(cfg.camera_model.height);
    finalize_timing();
    return result;
  }

  const uint8_t* gray = frame.AsGray8(gray_scratch_);
  if (!gray) {
    result.success = false;
    result.error_message = "failed to convert frame to Gray8";
    finalize_timing();
    return result;
  }

  const uint32_t gray_stride =
      (frame.format() == PixelFormat::kGray8 && frame.stride() == frame.width())
          ? frame.stride()
          : frame.width();

  StageContext ctx{
      .frame = frame,
      .gray8 = gray,
      .gray_stride = gray_stride,
      .camera_model = cfg.camera_model,
      .extrinsics = cfg.extrinsics,
      .layout = cfg.layout,
      .imu_prior = imu_prior,
      .rolling_shutter = rolling_shutter,
      .calibrated = is_calibrated_for_res,
      .effective_capture_ns = effective_capture_ns,
      .pipeline_config = &cfg,
  };

  if (stages_copy.empty()) {
    result.success = false;
    result.pose.valid = false;
    result.pose_trust = "invalid";
    result.error_message = "no enabled pipeline stages configured";
    finalize_timing();
    return result;
  }

  bool ran_apriltag = false;
  for (const auto& stage : stages_copy) {
    if (!stage) continue;
    result.success = true;
    try {
      stage->Process(ctx, result);
    } catch (const std::exception& e) {
      result.success = false;
      result.pose.valid = false;
      result.pose_trust = "invalid";
      result.error_message =
          "pipeline stage '" + stage->id() + "' threw: " + e.what();
      finalize_timing();
      return result;
    } catch (...) {
      result.success = false;
      result.pose.valid = false;
      result.pose_trust = "invalid";
      result.error_message =
          "pipeline stage '" + stage->id() + "' threw unknown exception";
      finalize_timing();
      return result;
    }
    if (auto at = std::dynamic_pointer_cast<AprilTagStage>(stage)) {
      ran_apriltag = true;
      const std::string bname = at->ActiveBackendName();
      std::lock_guard cfg_lock(config_mu_);
      if (detector_settings_version_ == det_ver) {
        active_backend_name_ = bname;
      }
    }
    if (!result.success && !result.error_message.empty()) {
      finalize_timing();
      return result;
    }
  }

  for (const auto& [name, hook] : custom_hooks) {
    if (!hook) continue;
    try {
      auto extra = hook(frame, gray);
      result.objects.insert(result.objects.end(),
                            std::make_move_iterator(extra.begin()),
                            std::make_move_iterator(extra.end()));
    } catch (const std::exception& e) {
      result.success = false;
      result.pose.valid = false;
      result.pose_trust = "invalid";
      result.error_message =
          "pipeline hook '" + name + "' threw: " + e.what();
      finalize_timing();
      return result;
    } catch (...) {
      result.success = false;
      result.pose.valid = false;
      result.pose_trust = "invalid";
      result.error_message =
          "pipeline hook '" + name + "' threw unknown exception";
      finalize_timing();
      return result;
    }
  }

  if (!ran_apriltag) {
    result.success = true;
    if (result.backend_name == "none" && !stages_copy.empty()) {
      result.backend_name =
          (stages_copy.size() == 1) ? stages_copy[0]->kind() : "stages";
    }
  }

  finalize_timing();
  return result;
}

}  // namespace vision
