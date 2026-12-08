#include "core/detector.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>

#include "core/backends/cpu_apriltag_backend.hpp"
#include "core/backends/gpu_apriltag_backend.hpp"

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

bool WantsGpuBackend(const std::string& requested) {
  return requested == "auto" || requested == "metal" || requested == "dense" ||
         requested == "sparse" || requested == "esm";
}

std::string PredictBackendName(const DetectorSettings& settings) {
  const std::string& requested = settings.backend;
  if (WantsGpuBackend(requested) && IsMetalGpuDetectorAvailable()) {
    if (requested == "esm") return "gpu-metal-esm";
    if (requested == "sparse") return "gpu-metal-sparse";
    if (requested == "metal" || requested == "dense") return "gpu-metal-dense";
    if (settings.gpu_roi_mode == gpu_apriltags::RoiMode::DirectEsmTracking) {
      return "gpu-metal-esm";
    }
    if (settings.gpu_pipeline_mode ==
        gpu_apriltags::PipelineMode::SparseMegakernel) {
      return "gpu-metal-sparse";
    }
    return "gpu-metal-dense";
  }
  return "cpu-apriltag3";
}

gpu_apriltags::CameraModel SafeDetectionCameraModel(
    const gpu_apriltags::CameraModel& cam, uint32_t width, uint32_t height) {
  if (cam.width == static_cast<int>(width) &&
      cam.height == static_cast<int>(height) && cam.fx > 0.0 && cam.fy > 0.0) {
    return cam;
  }
  const double f = static_cast<double>(std::max(width, height)) * 0.8;
  return gpu_apriltags::CameraModel::make_pinhole(
      f, f, static_cast<double>(width) * 0.5, static_cast<double>(height) * 0.5,
      static_cast<int>(width), static_cast<int>(height));
}

bool AreExtrinsicsValid(const CameraExtrinsics& ext) noexcept {
  return std::isfinite(ext.x_m) && std::isfinite(ext.y_m) &&
         std::isfinite(ext.z_m) && std::isfinite(ext.roll_rad) &&
         std::isfinite(ext.pitch_rad) && std::isfinite(ext.yaw_rad) &&
         std::abs(ext.x_m) <= 20.0 && std::abs(ext.y_m) <= 20.0 &&
         std::abs(ext.z_m) <= 20.0;
}

}  // namespace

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
  if (j.contains("backend")) backend = j["backend"].get<std::string>();
  if (j.contains("family")) family = j["family"].get<std::string>();
  if (j.contains("quad_decimate")) {
    quad_decimate = std::clamp(j["quad_decimate"].get<float>(), 1.0f, 8.0f);
  }
  if (j.contains("quad_sigma")) {
    quad_sigma = std::clamp(j["quad_sigma"].get<float>(), 0.0f, 5.0f);
  }
  if (j.contains("cpu_threads")) {
    cpu_threads = std::clamp(j["cpu_threads"].get<int>(), 1, 16);
  }
  if (j.contains("refine_edges")) refine_edges = j["refine_edges"].get<bool>();
  if (j.contains("refine_photometric_interior")) {
    refine_photometric_interior = j["refine_photometric_interior"].get<bool>();
  }
  if (j.contains("allow_contiguous_3bit")) {
    allow_contiguous_3bit = j["allow_contiguous_3bit"].get<bool>();
  }
  if (j.contains("max_hamming")) {
    max_hamming = std::clamp(j["max_hamming"].get<int>(), 0, 3);
  }
  if (j.contains("min_decision_margin")) {
    min_decision_margin =
        std::clamp(j["min_decision_margin"].get<double>(), 0.0, 200.0);
  }
  if (j.contains("min_tag_px")) {
    min_tag_px = std::clamp(j["min_tag_px"].get<uint32_t>(), 6u, 200u);
  }
  if (j.contains("gpu_pipeline_mode")) {
    const auto s = j["gpu_pipeline_mode"].get<std::string>();
    gpu_pipeline_mode = (s == "dense")
                            ? gpu_apriltags::PipelineMode::DenseAprilTag3
                            : gpu_apriltags::PipelineMode::SparseMegakernel;
  }
  if (j.contains("gpu_roi_mode")) {
    const auto s = j["gpu_roi_mode"].get<std::string>();
    if (s == "disabled") {
      gpu_roi_mode = gpu_apriltags::RoiMode::Disabled;
    } else if (s == "direct_esm") {
      gpu_roi_mode = gpu_apriltags::RoiMode::DirectEsmTracking;
    } else if (s == "temporal") {
      gpu_roi_mode = gpu_apriltags::RoiMode::TemporalTracking;
    } else {
      gpu_roi_mode = gpu_apriltags::RoiMode::AutoTileFilter;
    }
  }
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
      backend_(std::move(custom_backend)),
      custom_backend_injected_(backend_ != nullptr),
      applied_backend_mode_(config_.detector.backend) {
  if (config_.calibrated && config_.enforce_calibrated_size &&
      (config_.camera_model.width <= 0 || config_.camera_model.height <= 0)) {
    throw std::invalid_argument(
        "VisionPipeline: camera_model image_width and image_height must be "
        "positive when enforce_calibrated_size is true");
  }
  if (!backend_) {
    RebuildBackendLocked(config_);
  }
  active_backend_name_ =
      gpu_fallback_active_ ? "cpu-apriltag-fallback"
                           : (backend_ ? backend_->name() : "none");
}

VisionPipeline::~VisionPipeline() = default;

bool VisionPipeline::IsGpuBackendAvailable() noexcept {
  return IsMetalGpuDetectorAvailable();
}

void VisionPipeline::RebuildBackendLocked(const PipelineConfig& cfg) {
  if (custom_backend_injected_) return;
  gpu_fallback_active_ = false;
  const std::string& requested = cfg.detector.backend;
  const bool wants_gpu = WantsGpuBackend(requested);
  if (wants_gpu && IsMetalGpuDetectorAvailable()) {
    const auto safe_cam =
        (cfg.camera_model.width > 0 && cfg.camera_model.height > 0 &&
         cfg.camera_model.fx > 0.0 && cfg.camera_model.fy > 0.0)
            ? cfg.camera_model
            : gpu_apriltags::CameraModel::make_pinhole(800.0, 800.0, 640.0,
                                                       360.0, 1280, 720);
    try {
      backend_ = CreateGpuAprilTagBackend(cfg.detector, safe_cam);
      if (backend_) return;
    } catch (const std::exception& e) {
      std::fprintf(stderr,
                   "VisionPipeline: GPU backend init failed (%s); falling back to CPU\n",
                   e.what());
      gpu_fallback_active_ = true;
    } catch (...) {
      std::fprintf(stderr,
                   "VisionPipeline: GPU backend init failed (unknown error); falling back to CPU\n");
      gpu_fallback_active_ = true;
    }
  }
  backend_ = CreateCpuAprilTagBackend(cfg.detector, cfg.on_thread_start);
}

void VisionPipeline::AddCustomDetector(std::string name,
                                       CustomDetectorHook hook) {
  std::lock_guard lock(config_mu_);
  custom_detectors_.emplace_back(std::move(name), std::move(hook));
}

void VisionPipeline::UpdateDetectorSettings(const DetectorSettings& settings) {
  std::lock_guard lock(config_mu_);
  if (settings == config_.detector) return;
  config_.detector = settings;
  ++detector_settings_version_;
  if (!custom_backend_injected_) {
    active_backend_name_ = PredictBackendName(settings);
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

void VisionPipeline::UpdateExtrinsics(const CameraExtrinsics& extrinsics) {
  std::lock_guard lock(config_mu_);
  config_.extrinsics = extrinsics;
  config_.extrinsics_valid = AreExtrinsicsValid(extrinsics);
}

void VisionPipeline::UpdateFieldLayout(const FieldLayout& layout) {
  std::lock_guard lock(config_mu_);
  config_.layout = layout;
}

void VisionPipeline::UpdateLatencyOffsetMs(double latency_offset_ms) {
  if (!std::isfinite(latency_offset_ms)) return;
  std::lock_guard lock(config_mu_);
  config_.latency_offset_ms = std::clamp(latency_offset_ms, -500.0, 500.0);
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
  std::vector<std::pair<std::string, CustomDetectorHook>> custom_hooks;
  uint64_t det_ver = 0;
  {
    std::lock_guard cfg_lock(config_mu_);
    cfg = config_;
    custom_hooks = custom_detectors_;
    det_ver = detector_settings_version_;
  }

  if (det_ver != applied_detector_version_) {
    const bool backend_switched =
        (cfg.detector.backend != applied_backend_mode_);
    if (backend_switched && !custom_backend_injected_) {
      RebuildBackendLocked(cfg);
    } else if (backend_) {
      try {
        backend_->UpdateSettings(cfg.detector);
      } catch (const std::exception& e) {
        if (backend_->is_gpu()) {
          std::fprintf(stderr,
                       "VisionPipeline: GPU UpdateSettings failed (%s); falling back to CPU\n",
                       e.what());
          backend_ = CreateCpuAprilTagBackend(cfg.detector, cfg.on_thread_start);
          custom_backend_injected_ = false;
          gpu_fallback_active_ = true;
        } else {
          std::fprintf(stderr,
                       "VisionPipeline: UpdateSettings failed (%s)\n",
                       e.what());
        }
      } catch (...) {
        if (backend_->is_gpu()) {
          std::fprintf(stderr,
                       "VisionPipeline: GPU UpdateSettings failed (unknown error); falling back to CPU\n");
          backend_ = CreateCpuAprilTagBackend(cfg.detector, cfg.on_thread_start);
          custom_backend_injected_ = false;
          gpu_fallback_active_ = true;
        }
      }
    }
    applied_detector_version_ = det_ver;
    applied_backend_mode_ = cfg.detector.backend;
    const std::string bname =
        gpu_fallback_active_ ? "cpu-apriltag-fallback"
                             : (backend_ ? backend_->name() : "none");
    std::lock_guard cfg_lock(config_mu_);
    if (detector_settings_version_ == det_ver) {
      active_backend_name_ = bname;
    }
  }

  // Compute the exposure-midpoint timestamp once in the host monotonic
  // steady_now_ns() domain. Returned in FrameResult::capture_time_ns and
  // FrameResult::pose.timestamp_ns; any IMU / GyroHistoryBuffer lookup for
  // this frame must query this exact midpoint timestamp.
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
  result.backend_name =
      gpu_fallback_active_ ? "cpu-apriltag-fallback"
                           : (backend_ ? backend_->name() : "none");
  result.pose.timestamp_ns = effective_capture_ns;
  result.pose_trust = "invalid";

  auto finalize_timing = [&]() {
    const int64_t t_end = steady_now_ns();
    result.process_time_us = static_cast<double>(t_end - t_start) / 1000.0;
    if (effective_capture_ns > 0 && t_end >= effective_capture_ns) {
      result.frame_age_ms =
          static_cast<double>(t_end - effective_capture_ns) * 1e-6;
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

  const uint32_t stride =
      (frame.format() == PixelFormat::kGray8 && frame.stride() == frame.width())
          ? frame.stride()
          : frame.width();

  const auto detect_cam =
      SafeDetectionCameraModel(cfg.camera_model, frame.width(), frame.height());

  // 1. Run AprilTag detector backend (Metal GPU or CPU fallback)
  if (backend_) {
    auto run_detect = [&]() {
      auto det_out = backend_->Detect(gray, frame.width(), frame.height(),
                                      stride, detect_cam);
      result.tags = std::move(det_out.tags);
      result.gpu_time_us = det_out.gpu_time_us;
      result.tracked_with_esm = det_out.tracked_with_esm;
    };
    try {
      run_detect();
    } catch (const std::exception& e) {
      if (backend_->is_gpu()) {
        std::fprintf(stderr,
                     "VisionPipeline: GPU Detect failed (%s); falling back to CPU\n",
                     e.what());
        backend_ = CreateCpuAprilTagBackend(cfg.detector, cfg.on_thread_start);
        custom_backend_injected_ = false;
        gpu_fallback_active_ = true;
        result.backend_name = "cpu-apriltag-fallback";
        {
          std::lock_guard cfg_lock(config_mu_);
          active_backend_name_ = "cpu-apriltag-fallback";
        }
        if (backend_) {
          try {
            run_detect();
          } catch (const std::exception& fallback_e) {
            result.success = false;
            result.error_message =
                std::string("CPU fallback detect failed: ") + fallback_e.what();
            finalize_timing();
            return result;
          }
        }
      } else {
        result.success = false;
        result.error_message =
            std::string("detector backend error: ") + e.what();
        finalize_timing();
        return result;
      }
    } catch (...) {
      if (backend_->is_gpu()) {
        std::fprintf(stderr,
                     "VisionPipeline: GPU Detect failed (unknown error); falling back to CPU\n");
        backend_ = CreateCpuAprilTagBackend(cfg.detector, cfg.on_thread_start);
        custom_backend_injected_ = false;
        gpu_fallback_active_ = true;
        result.backend_name = "cpu-apriltag-fallback";
        {
          std::lock_guard cfg_lock(config_mu_);
          active_backend_name_ = "cpu-apriltag-fallback";
        }
        if (backend_) {
          try {
            run_detect();
          } catch (...) {
            result.success = false;
            result.error_message = "CPU fallback detect failed";
            finalize_timing();
            return result;
          }
        }
      } else {
        result.success = false;
        result.error_message = "detector backend error: unknown exception";
        finalize_timing();
        return result;
      }
    }
  }

  // 2. Run any registered custom / neural / color object detectors
  for (const auto& [name, hook] : custom_hooks) {
    if (!hook) continue;
    auto extra = hook(frame, gray);
    result.objects.insert(result.objects.end(),
                          std::make_move_iterator(extra.begin()),
                          std::make_move_iterator(extra.end()));
  }

  // Track unknown tag IDs even when uncalibrated so wrong field layout is
  // always surfaced.
  auto record_unknown_tag = [&](int32_t tag_id) {
    if (std::find(result.unknown_tag_ids.begin(), result.unknown_tag_ids.end(),
                  tag_id) == result.unknown_tag_ids.end()) {
      result.unknown_tag_ids.push_back(tag_id);
    }
  };

  const int effective_max_hamming = std::clamp(cfg.detector.max_hamming, 0, 3);

  if (!is_calibrated_for_res) {
    // Still filter basic decode quality and surface unknown tags, but suppress
    // 3D pose solving until this resolution has a valid calibration.
    uint32_t rejected = 0;
    for (auto& td : result.tags) {
      if (td.hamming > effective_max_hamming) {
        td.valid = false;
        td.reject_reason = "hamming";
        ++rejected;
      } else if (td.decision_margin < cfg.detector.min_decision_margin) {
        td.valid = false;
        td.reject_reason = "decision_margin";
        ++rejected;
      } else if (!cfg.layout.FindTag(td.tag_id)) {
        td.valid = false;
        td.reject_reason = "not_in_layout";
        record_unknown_tag(td.tag_id);
        ++rejected;
      } else {
        td.valid = false;
        td.reject_reason = "uncalibrated";
        ++rejected;
      }
    }
    std::sort(result.unknown_tag_ids.begin(), result.unknown_tag_ids.end());
    result.pose.valid = false;
    result.pose.rejected_tag_count = rejected;
    result.is_single_tag = false;
    result.pose_trust = "uncalibrated";
    result.success = true;
    finalize_timing();
    return result;
  }

  if (!cfg.extrinsics_valid || !AreExtrinsicsValid(cfg.extrinsics)) {
    uint32_t rejected = 0;
    for (auto& td : result.tags) {
      if (td.hamming > effective_max_hamming) {
        td.valid = false;
        td.reject_reason = "hamming";
      } else if (td.decision_margin < cfg.detector.min_decision_margin) {
        td.valid = false;
        td.reject_reason = "decision_margin";
      } else if (!cfg.layout.FindTag(td.tag_id)) {
        td.valid = false;
        td.reject_reason = "not_in_layout";
        record_unknown_tag(td.tag_id);
      } else {
        td.valid = false;
        td.reject_reason = "invalid_extrinsics";
      }
      ++rejected;
    }
    std::sort(result.unknown_tag_ids.begin(), result.unknown_tag_ids.end());
    result.pose.valid = false;
    result.pose.rejected_tag_count = rejected;
    result.is_single_tag = false;
    result.pose_trust = "invalid";
    result.error_message = "invalid_extrinsics";
    result.success = true;
    finalize_timing();
    return result;
  }

  // 3. Validate each tag detection and build FP64 TagObservations
  std::vector<gpu_apriltags::TagObservation> valid_obs;
  std::vector<size_t> valid_indices;
  uint32_t rejected = 0;
  bool rejected_for_ambiguity = false;
  double rejected_ambiguity_ratio = 0.0;

  const auto T_robot_cam = cfg.extrinsics.ToRobotFromCamera();
  const auto T_cam_robot = T_robot_cam.inverse();

  gpu_apriltags::SingleTagPoseOptions single_opts;
  if (rolling_shutter) single_opts.rolling_shutter = *rolling_shutter;

  for (size_t i = 0; i < result.tags.size(); ++i) {
    auto& td = result.tags[i];
    if (td.hamming > effective_max_hamming) {
      td.valid = false;
      td.reject_reason = "hamming";
      ++rejected;
      continue;
    }
    if (td.decision_margin < cfg.detector.min_decision_margin) {
      td.valid = false;
      td.reject_reason = "decision_margin";
      ++rejected;
      continue;
    }
    if (cfg.detector.min_tag_px > 0) {
      double max_edge = 0.0;
      for (int c = 0; c < 4; ++c) {
        const int nxt = (c + 1) % 4;
        const double dx = td.corners_px[static_cast<size_t>(nxt)][0] -
                          td.corners_px[static_cast<size_t>(c)][0];
        const double dy = td.corners_px[static_cast<size_t>(nxt)][1] -
                          td.corners_px[static_cast<size_t>(c)][1];
        max_edge = std::max(max_edge, std::hypot(dx, dy));
      }
      if (max_edge < static_cast<double>(cfg.detector.min_tag_px)) {
        td.valid = false;
        td.reject_reason = "min_tag_px";
        ++rejected;
        continue;
      }
    }
    const FieldTag* layout_tag = cfg.layout.FindTag(td.tag_id);
    if (!layout_tag) {
      td.valid = false;
      td.reject_reason = "not_in_layout";
      record_unknown_tag(td.tag_id);
      ++rejected;
      continue;
    }

    gpu_apriltags::TagObservation obs;
    obs.tag_id = td.tag_id;
    obs.tag_size_m = layout_tag->tag_size_m;
    obs.corners = td.corners_px;
    obs.decision_margin = td.decision_margin;
    obs.hamming = td.hamming;
    obs.timestamp_s = static_cast<double>(effective_capture_ns) * 1e-9;
    obs.camera_id = static_cast<int32_t>(cfg.camera_id);
    if (td.has_corner_cov) {
      // Add a small systematic floor (lens calibration / print / discretization)
      // while preserving gpu-apriltags's anisotropic covariance structure.
      constexpr double kSysVar = 0.15 * 0.15;
      auto cov = td.corner_cov;
      for (auto& c : cov) {
        c[0] += kSysVar;
        c[2] += kSysVar;
      }
      obs.set_corner_covariances(cov);
    } else {
      obs.set_isotropic_sigma(cfg.default_corner_sigma_px);
    }

    const auto single_pose =
        gpu_apriltags::solve_single_tag(obs, cfg.camera_model, single_opts);
    if (!single_pose.valid) {
      td.valid = false;
      td.reject_reason = "pnp_failed";
      ++rejected;
      continue;
    }

    td.T_cam_tag = single_pose.pose;
    td.range_m = gpu_apriltags::vec3_norm(single_pose.pose.t);
    td.reprojection_error_px = single_pose.reproj_rms_px;
    td.ambiguity = single_pose.ambiguity_ratio;

    if (td.range_m > cfg.max_tag_range_m) {
      td.valid = false;
      td.reject_reason = "range";
      ++rejected;
      continue;
    }
    if (td.reprojection_error_px > cfg.max_reproj_error_px) {
      td.valid = false;
      td.reject_reason = "reprojection";
      ++rejected;
      continue;
    }

    valid_obs.push_back(obs);
    valid_indices.push_back(i);
  }

  std::sort(result.unknown_tag_ids.begin(), result.unknown_tag_ids.end());

  // 4. Solve field-frame robot pose T_field_robot using gpu-apriltags FP64 solver
  result.pose.rejected_tag_count = rejected;
  if (!valid_obs.empty()) {
    gpu_apriltags::MultiTagPoseOptions multi_opts;
    if (rolling_shutter) multi_opts.rolling_shutter = *rolling_shutter;

    gpu_apriltags::PoseWithCovariance solved;
    bool used_imu = false;

    if (imu_prior && imu_prior->mode != gpu_apriltags::ImuPriorMode::None) {
      solved = gpu_apriltags::solve_with_imu_prior(
          valid_obs, cfg.layout.solver_layout, cfg.camera_model,
          T_robot_cam, *imu_prior, multi_opts);
      used_imu = true;
    } else if (valid_obs.size() >= 2) {
      const auto T_cam_field_cov = gpu_apriltags::solve_multi_tag(
          valid_obs, cfg.layout.solver_layout, cfg.camera_model,
          multi_opts);
      if (T_cam_field_cov.valid) {
        // T_field_robot = T_field_cam * T_cam_robot = (T_cam_field)^-1 * T_cam_robot
        solved = T_cam_field_cov.inverse().compose(T_cam_robot);
      }
    } else {
      // Single-tag solve without external IMU prior:
      const auto& td = result.tags[valid_indices[0]];
      const auto* layout_tag = cfg.layout.FindTag(td.tag_id);
      if (td.ambiguity > cfg.max_single_tag_ambiguity) {
        result.tags[valid_indices[0]].valid = false;
        result.tags[valid_indices[0]].reject_reason = "ambiguity";
        result.pose.rejected_tag_count += 1;
        rejected_for_ambiguity = true;
        rejected_ambiguity_ratio = td.ambiguity;
      } else if (layout_tag) {
        if (cfg.use_floor_constraint_without_imu) {
          // Ground single-tag solve with planar floor Z & roll/pitch prior
          // while leaving yaw unconstrained (sigma_yaw = 1e3 rad).
          const auto floor_prior =
              gpu_apriltags::ImuPrior::make_planar_floor_heading(
                  0.0, 1e3, std::max(1e-3, cfg.floor_tilt_std_rad),
                  cfg.floor_z_m, std::max(1e-3, cfg.floor_z_std_m));
          solved = gpu_apriltags::solve_with_imu_prior(
              valid_obs, cfg.layout.solver_layout, cfg.camera_model,
              T_robot_cam, floor_prior, multi_opts);
          if (solved.valid) {
            solved.ambiguity_ratio = td.ambiguity;
          }
        }
        if (!solved.valid) {
          const auto single_cov = gpu_apriltags::solve_single_tag(
              valid_obs[0], cfg.camera_model, single_opts);
          if (single_cov.valid) {
            // T_field_robot = T_field_tag * (T_cam_tag)^-1 * T_cam_robot
            solved = single_cov.inverse()
                         .transform_by(layout_tag->T_field_tag_at)
                         .compose(T_cam_robot);
          }
        }
      }
    }

    // Apply physical pose sanity rejection gates (field bounds, airborne Z, tilt).
    if (solved.valid && cfg.enable_pose_sanity_gates) {
      const double px = solved.pose.t[0];
      const double py = solved.pose.t[1];
      const double pz = solved.pose.t[2];
      // Robot +Z axis expressed in field frame is column 2 of R; its dot with
      // field +Z (0,0,1) is R[8].
      const double cos_tilt = std::clamp(solved.pose.R[8], -1.0, 1.0);
      const double tilt_rad = std::acos(cos_tilt);

      bool sane = std::isfinite(px) && std::isfinite(py) && std::isfinite(pz) &&
                  std::isfinite(tilt_rad);
      std::string gate_reason;
      if (!sane) {
        gate_reason = "pose rejected: non-finite pose";
      } else if (cfg.layout.length_m > 0.0 && cfg.layout.width_m > 0.0 &&
                 (px < -cfg.field_margin_m ||
                  px > cfg.layout.length_m + cfg.field_margin_m ||
                  py < -cfg.field_margin_m ||
                  py > cfg.layout.width_m + cfg.field_margin_m)) {
        sane = false;
        gate_reason = "pose rejected: outside field bounds";
      } else if (cfg.max_robot_z_m > 0.0 &&
                 std::abs(pz - cfg.floor_z_m) > cfg.max_robot_z_m) {
        sane = false;
        gate_reason = "pose rejected: airborne Z";
      } else if (cfg.max_robot_tilt_rad > 0.0 &&
                 tilt_rad > cfg.max_robot_tilt_rad) {
        sane = false;
        gate_reason = "pose rejected: excessive robot tilt";
      }
      if (!sane) {
        solved.valid = false;
        result.error_message = std::move(gate_reason);
      }
    }

    if (solved.valid) {
      // Compute mean range for extrinsic mount calibration uncertainty floor.
      double mean_range = 0.0;
      for (size_t idx : valid_indices) {
        mean_range += result.tags[idx].range_m;
      }
      mean_range /= static_cast<double>(valid_indices.size());

      const double mount_xy_var =
          cfg.mount_translation_std_m * cfg.mount_translation_std_m +
          (mean_range * cfg.mount_angle_std_rad) *
              (mean_range * cfg.mount_angle_std_rad);
      const double mount_yaw_var =
          cfg.mount_angle_std_rad * cfg.mount_angle_std_rad;

      // Transform left-tangent 6x6 covariance to field-frame (x, y, yaw)
      // covariance at robot pose t (invariant to field translation).
      const auto py_cov = solved.position_yaw_covariance();
      const double var_x = std::max(0.0, py_cov[0 * 3 + 0]) + mount_xy_var;
      const double var_y = std::max(0.0, py_cov[1 * 3 + 1]) + mount_xy_var;
      const double var_yaw = std::max(0.0, py_cov[2 * 3 + 2]) + mount_yaw_var;

      result.pose.valid = true;
      result.pose.pose_3d = Pose3d::FromSE3(solved.pose);
      result.pose.pose_2d = result.pose.pose_3d.ToPose2d();
      result.pose.cov_6x6 = solved.cov;
      result.pose.x_std_m = std::max(cfg.min_xy_std_m, std::sqrt(var_x));
      result.pose.y_std_m = std::max(cfg.min_xy_std_m, std::sqrt(var_y));
      result.pose.yaw_std_rad =
          std::max(cfg.min_yaw_std_rad, std::sqrt(var_yaw));
      result.pose.reproj_rms_px = solved.reproj_rms_px;
      result.pose.ambiguity_ratio = solved.ambiguity_ratio;
      result.pose.log_likelihood_gap = solved.log_likelihood_gap;
      result.pose.tag_count = static_cast<uint32_t>(
          solved.inlier_tags > 0 ? solved.inlier_tags : valid_obs.size());
      result.pose.rejected_tag_count +=
          static_cast<uint32_t>(std::max(0, solved.rejected_tags));
      result.pose.used_imu_prior = used_imu;
    } else if (rejected_for_ambiguity) {
      result.pose.ambiguity_ratio = rejected_ambiguity_ratio;
    }
  }

  // Classify pose trust and single-tag flag cleanly for operators & fusion.
  // Keep pose_trust strictly within the 5 canonical values:
  // "multi_tag", "single_tag_low_trust", "high_ambiguity", "uncalibrated",
  // "invalid".
  if (result.pose.valid) {
    result.is_single_tag = (result.pose.tag_count == 1);
    if (result.pose.tag_count >= 2) {
      if (result.pose.ambiguity_ratio > cfg.max_single_tag_ambiguity) {
        result.pose_trust = "high_ambiguity";
        result.high_ambiguity_warning = true;
      } else {
        result.pose_trust = "multi_tag";
        result.high_ambiguity_warning =
            (result.pose.ambiguity_ratio > cfg.high_ambiguity_warning_threshold);
      }
    } else {
      if (result.pose.ambiguity_ratio > cfg.max_single_tag_ambiguity) {
        result.pose_trust = "high_ambiguity";
        result.high_ambiguity_warning = true;
      } else {
        result.pose_trust = "single_tag_low_trust";
        result.high_ambiguity_warning =
            (result.pose.ambiguity_ratio > cfg.high_ambiguity_warning_threshold);
      }
    }
  } else {
    result.is_single_tag = rejected_for_ambiguity;
    result.pose_trust = rejected_for_ambiguity ? "high_ambiguity" : "invalid";
    result.high_ambiguity_warning = rejected_for_ambiguity;
  }

  // Gate high-ambiguity poses closed: force pose.valid = false while preserving
  // pose_trust = "high_ambiguity", ambiguity_ratio, and is_single_tag.
  if (result.pose_trust == "high_ambiguity") {
    result.pose.valid = false;
  }

  result.success = true;
  finalize_timing();
  return result;
}

}  // namespace vision
