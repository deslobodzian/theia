#include "core/backends/apriltag_stage.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/backends/cpu_apriltag_backend.hpp"
#include "core/backends/gpu_apriltag_backend.hpp"
#include "core/time.hpp"

namespace vision {
namespace {

// Fallback pinhole focal-length ratio (~64 deg H-FOV) when uncalibrated or
// frame resolution mismatches the stored calibration.
constexpr double kFallbackPinholeFocalScale = 0.8;
// Default nominal resolution used to bootstrap Metal GPU buffers when the
// initial CameraModel has no dimensions yet.
constexpr int kDefaultGpuInitWidthPx = 1280;
constexpr int kDefaultGpuInitHeightPx = 720;
// Effectively unconstrained yaw prior sigma (rad) when enforcing only the
// planar floor constraint without an external gyro heading.
constexpr double kUnconstrainedHeadingSigmaRad = 1e3;
// Numerical floor on floor-constraint sigmas to keep MAP information SPD.
constexpr double kMinFloorPriorSigma = 1e-3;

std::atomic<uint64_t> g_apriltag_backend_builds{0};

bool WantsGpuBackend(const std::string& requested) {
  return requested == "auto" || requested == "metal" || requested == "dense" ||
         requested == "sparse" || requested == "esm";
}

gpu_apriltags::CameraModel SafeDetectionCameraModel(
    const gpu_apriltags::CameraModel& cam, uint32_t width, uint32_t height) {
  auto dist_finite = [&]() noexcept -> bool {
    if (!std::isfinite(cam.k1) || !std::isfinite(cam.k2) ||
        !std::isfinite(cam.p1) || !std::isfinite(cam.p2) ||
        !std::isfinite(cam.k3) || !std::isfinite(cam.k4) ||
        !std::isfinite(cam.k5) || !std::isfinite(cam.k6)) {
      return false;
    }
    for (double fk : cam.fisheye_k) {
      if (!std::isfinite(fk)) return false;
    }
    return true;
  };
  if (cam.width == static_cast<int>(width) &&
      cam.height == static_cast<int>(height) && std::isfinite(cam.fx) &&
      std::isfinite(cam.fy) && std::isfinite(cam.cx) && std::isfinite(cam.cy) &&
      cam.fx > 0.0 && cam.fy > 0.0 && dist_finite()) {
    return cam;
  }
  const double f = static_cast<double>(std::max(width, height)) *
                   kFallbackPinholeFocalScale;
  return gpu_apriltags::CameraModel::make_pinhole(
      f, f, static_cast<double>(width) * 0.5, static_cast<double>(height) * 0.5,
      static_cast<int>(width), static_cast<int>(height));
}

bool IsFiniteSE3(const gpu_apriltags::SE3& pose) noexcept {
  for (double v : pose.R) {
    if (!std::isfinite(v)) return false;
  }
  for (double v : pose.t) {
    if (!std::isfinite(v)) return false;
  }
  return true;
}

bool IsFinitePoseAndCovariance(const gpu_apriltags::PoseWithCovariance& solved,
                               const gpu_apriltags::Mat3& py_cov) noexcept {
  if (!IsFiniteSE3(solved.pose)) return false;
  for (double c : solved.cov) {
    if (!std::isfinite(c)) return false;
  }
  for (double c : py_cov) {
    if (!std::isfinite(c)) return false;
  }
  if (!std::isfinite(solved.reproj_rms_px) || solved.reproj_rms_px < 0.0) {
    return false;
  }
  if (!std::isfinite(solved.ambiguity_ratio) || solved.ambiguity_ratio < 0.0) {
    return false;
  }
  // log_likelihood_gap is +infinity for unambiguous multi-tag solves; reject
  // NaN only.
  if (std::isnan(solved.log_likelihood_gap)) return false;
  return true;
}

}  // namespace

std::string AprilTagStage::PredictBackendName(
    const DetectorSettings& settings) {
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

AprilTagStage::AprilTagStage(
    std::string id, std::shared_ptr<DetectorBackend> custom_backend,
    const DetectorSettings& initial_settings,
    const gpu_apriltags::CameraModel& initial_camera,
    ThreadInitHook on_thread_start)
    : id_(id.empty() ? "apriltag" : std::move(id)),
      backend_(std::move(custom_backend)),
      custom_backend_injected_(backend_ != nullptr),
      applied_settings_(initial_settings),
      on_thread_start_(std::move(on_thread_start)) {
  if (!backend_) {
    RebuildBackendLocked(initial_settings, initial_camera, on_thread_start_);
  }
  has_applied_settings_ = true;
  active_backend_name_ =
      gpu_fallback_active_ ? "cpu-apriltag-fallback"
                           : (backend_ ? backend_->name() : "none");
}

bool AprilTagStage::ValidateConfig(const nlohmann::json& config,
                                   std::string* error) {
  if (!config.is_object()) {
    if (error) *error = "AprilTagStage config must be a JSON object";
    return false;
  }
  const nlohmann::json& patch =
      (config.contains("detector") && config["detector"].is_object())
          ? config["detector"]
          : config;
  try {
    DetectorSettings test_settings;
    test_settings.ApplyJsonPatch(patch);
    return true;
  } catch (const std::exception& e) {
    if (error) *error = e.what();
    return false;
  } catch (...) {
    if (error) *error = "invalid AprilTagStage config";
    return false;
  }
}

uint64_t AprilTagStage::BackendBuildCountForTesting() noexcept {
  return g_apriltag_backend_builds.load(std::memory_order_relaxed);
}

void AprilTagStage::Configure(const nlohmann::json& config) {
  std::string err;
  if (!ValidateConfig(config, &err)) {
    throw std::invalid_argument(err);
  }
  nlohmann::json patch =
      (config.contains("detector") && config["detector"].is_object())
          ? config["detector"]
          : config;
  std::lock_guard lock(config_mu_);
  stage_patch_ = std::move(patch);
  last_error_.clear();
}

std::string AprilTagStage::last_error() const {
  std::lock_guard lock(config_mu_);
  return last_error_;
}

std::string AprilTagStage::ActiveBackendName() const {
  std::lock_guard lock(config_mu_);
  return active_backend_name_;
}

bool AprilTagStage::custom_backend_injected() const {
  return custom_backend_injected_.load(std::memory_order_acquire);
}

void AprilTagStage::RebuildBackendLocked(
    const DetectorSettings& settings,
    const gpu_apriltags::CameraModel& camera_model,
    const ThreadInitHook& on_thread_start) {
  if (custom_backend_injected_.load(std::memory_order_acquire)) return;
  g_apriltag_backend_builds.fetch_add(1, std::memory_order_relaxed);
  gpu_fallback_active_ = false;
  const std::string& requested = settings.backend;
  const bool wants_gpu = WantsGpuBackend(requested);
  if (wants_gpu && IsMetalGpuDetectorAvailable()) {
    const uint32_t init_w =
        camera_model.width > 0
            ? static_cast<uint32_t>(camera_model.width)
            : static_cast<uint32_t>(kDefaultGpuInitWidthPx);
    const uint32_t init_h =
        camera_model.height > 0
            ? static_cast<uint32_t>(camera_model.height)
            : static_cast<uint32_t>(kDefaultGpuInitHeightPx);
    const auto safe_cam =
        SafeDetectionCameraModel(camera_model, init_w, init_h);
    try {
      backend_ = CreateGpuAprilTagBackend(settings, safe_cam);
      if (backend_) return;
    } catch (const std::exception& e) {
      std::fprintf(stderr,
                   "AprilTagStage: GPU backend init failed (%s); falling back to CPU\n",
                   e.what());
      gpu_fallback_active_ = true;
    } catch (...) {
      std::fprintf(stderr,
                   "AprilTagStage: GPU backend init failed (unknown error); falling back to CPU\n");
      gpu_fallback_active_ = true;
    }
  }
  backend_ = CreateCpuAprilTagBackend(settings, on_thread_start);
}

void AprilTagStage::Process(const StageContext& ctx, FrameResult& result) {
  PipelineConfig default_cfg;
  const PipelineConfig& cfg =
      ctx.pipeline_config ? *ctx.pipeline_config : default_cfg;

  nlohmann::json patch;
  {
    std::lock_guard lock(config_mu_);
    patch = stage_patch_;
  }
  DetectorSettings effective_det = cfg.detector;
  if (patch.is_object() && !patch.empty()) {
    effective_det.ApplyJsonPatch(patch);
  }

  auto resolve_pose_gate = [](double det_val, double cfg_val,
                              double default_val, bool stage_has_key) -> double {
    const double chosen =
        (stage_has_key || det_val != default_val) ? det_val : cfg_val;
    return std::isfinite(chosen) ? chosen : default_val;
  };
  const bool stage_has_max_range =
      patch.is_object() && patch.contains("max_tag_range_m");
  const bool stage_has_max_reproj =
      patch.is_object() && patch.contains("max_reproj_error_px");
  const bool stage_has_max_amb =
      patch.is_object() && patch.contains("max_single_tag_ambiguity");
  const bool stage_has_warn_amb =
      patch.is_object() && patch.contains("high_ambiguity_warning_threshold");

  const double eff_max_tag_range_m =
      resolve_pose_gate(effective_det.max_tag_range_m, cfg.max_tag_range_m,
                        kDefaultMaxTagRangeM, stage_has_max_range);
  const double eff_max_reproj_error_px = resolve_pose_gate(
      effective_det.max_reproj_error_px, cfg.max_reproj_error_px,
      kDefaultMaxReprojErrorPx, stage_has_max_reproj);
  const double eff_max_single_tag_ambiguity = resolve_pose_gate(
      effective_det.max_single_tag_ambiguity, cfg.max_single_tag_ambiguity,
      kDefaultMaxSingleTagAmbiguity, stage_has_max_amb);
  const double eff_raw_warn_threshold = resolve_pose_gate(
      effective_det.high_ambiguity_warning_threshold,
      cfg.high_ambiguity_warning_threshold,
      kDefaultHighAmbiguityWarningThreshold, stage_has_warn_amb);
  // Clamp runtime warning threshold to <= max ambiguity so lowering max
  // ambiguity independently never creates an inverted warning band.
  const double eff_high_ambiguity_warn =
      std::min(eff_raw_warn_threshold, eff_max_single_tag_ambiguity);
  const bool eff_reject_single_tag = effective_det.reject_single_tag_poses;

  // Gate Stage 6.5 photometric interior refinement on valid per-resolution
  // calibration without altering the user's stored DetectorSettings.
  DetectorSettings backend_det = effective_det;
  backend_det.refine_photometric_interior =
      effective_det.refine_photometric_interior && ctx.calibrated;

  std::lock_guard proc_lock(process_mu_);
  const ThreadInitHook& thread_hook =
      cfg.on_thread_start ? cfg.on_thread_start : on_thread_start_;

  if (!backend_ || !has_applied_settings_ ||
      !DetectorEngineSettingsEqual(backend_det, applied_settings_)) {
    const bool backend_switched =
        !backend_ || !has_applied_settings_ ||
        (backend_det.backend != applied_settings_.backend);
    if (backend_switched &&
        !custom_backend_injected_.load(std::memory_order_acquire)) {
      RebuildBackendLocked(backend_det, ctx.camera_model, thread_hook);
    } else if (backend_) {
      try {
        backend_->UpdateSettings(backend_det);
      } catch (const std::exception& e) {
        if (backend_->is_gpu()) {
          std::fprintf(stderr,
                       "AprilTagStage: GPU UpdateSettings failed (%s); falling back to CPU\n",
                       e.what());
          backend_ = CreateCpuAprilTagBackend(backend_det, thread_hook);
          custom_backend_injected_.store(false, std::memory_order_release);
          gpu_fallback_active_ = true;
        } else {
          std::fprintf(stderr, "AprilTagStage: UpdateSettings failed (%s)\n",
                       e.what());
        }
      } catch (...) {
        if (backend_->is_gpu()) {
          std::fprintf(stderr,
                       "AprilTagStage: GPU UpdateSettings failed (unknown error); falling back to CPU\n");
          backend_ = CreateCpuAprilTagBackend(backend_det, thread_hook);
          custom_backend_injected_.store(false, std::memory_order_release);
          gpu_fallback_active_ = true;
        }
      }
    }
    applied_settings_ = backend_det;
    has_applied_settings_ = true;
    const std::string bname =
        gpu_fallback_active_ ? "cpu-apriltag-fallback"
                             : (backend_ ? backend_->name() : "none");
    std::lock_guard lock(config_mu_);
    active_backend_name_ = bname;
  }

  result.backend_name =
      gpu_fallback_active_ ? "cpu-apriltag-fallback"
                           : (backend_ ? backend_->name() : "none");

  const uint32_t stride =
      ctx.gray_stride > 0 ? ctx.gray_stride : ctx.frame.width();
  const auto detect_cam =
      SafeDetectionCameraModel(ctx.camera_model, ctx.frame.width(),
                               ctx.frame.height());

  // 1. Run AprilTag detector backend (Metal GPU or CPU fallback)
  if (backend_) {
    auto run_detect = [&]() {
      auto det_out = backend_->Detect(ctx.gray8, ctx.frame.width(),
                                      ctx.frame.height(), stride, detect_cam,
                                      ctx.gray_backing_bytes);
      result.tags = std::move(det_out.tags);
      result.gpu_time_us = det_out.gpu_time_us;
      result.tracked_with_esm = det_out.tracked_with_esm;
    };
    try {
      run_detect();
    } catch (const std::exception& e) {
      if (backend_->is_gpu()) {
        std::fprintf(stderr,
                     "AprilTagStage: GPU Detect failed (%s); falling back to CPU\n",
                     e.what());
        backend_ = CreateCpuAprilTagBackend(effective_det, thread_hook);
        custom_backend_injected_.store(false, std::memory_order_release);
        gpu_fallback_active_ = true;
        result.backend_name = "cpu-apriltag-fallback";
        {
          std::lock_guard lock(config_mu_);
          active_backend_name_ = "cpu-apriltag-fallback";
        }
        if (backend_) {
          try {
            run_detect();
          } catch (const std::exception& fallback_e) {
            result.success = false;
            result.error_message =
                std::string("CPU fallback detect failed: ") + fallback_e.what();
            std::lock_guard lock(config_mu_);
            last_error_ = result.error_message;
            return;
          }
        }
      } else {
        result.success = false;
        result.error_message =
            std::string("detector backend error: ") + e.what();
        std::lock_guard lock(config_mu_);
        last_error_ = result.error_message;
        return;
      }
    } catch (...) {
      if (backend_->is_gpu()) {
        std::fprintf(stderr,
                     "AprilTagStage: GPU Detect failed (unknown error); falling back to CPU\n");
        backend_ = CreateCpuAprilTagBackend(effective_det, thread_hook);
        custom_backend_injected_.store(false, std::memory_order_release);
        gpu_fallback_active_ = true;
        result.backend_name = "cpu-apriltag-fallback";
        {
          std::lock_guard lock(config_mu_);
          active_backend_name_ = "cpu-apriltag-fallback";
        }
        if (backend_) {
          try {
            run_detect();
          } catch (...) {
            result.success = false;
            result.error_message = "CPU fallback detect failed";
            std::lock_guard lock(config_mu_);
            last_error_ = result.error_message;
            return;
          }
        }
      } else {
        result.success = false;
        result.error_message = "detector backend error: unknown exception";
        std::lock_guard lock(config_mu_);
        last_error_ = result.error_message;
        return;
      }
    }
  }

  auto record_unknown_tag = [&](int32_t tag_id) {
    if (std::find(result.unknown_tag_ids.begin(), result.unknown_tag_ids.end(),
                  tag_id) == result.unknown_tag_ids.end()) {
      result.unknown_tag_ids.push_back(tag_id);
    }
  };

  const int effective_max_hamming =
      std::clamp(effective_det.max_hamming, kMinHamming, kMaxHamming);

  if (!ctx.calibrated) {
    uint32_t rejected = 0;
    for (auto& td : result.tags) {
      if (td.hamming > effective_max_hamming) {
        td.valid = false;
        td.reject_reason = "hamming";
        ++rejected;
      } else if (!std::isfinite(td.decision_margin) ||
                 td.decision_margin < effective_det.min_decision_margin) {
        td.valid = false;
        td.reject_reason = "decision_margin";
        ++rejected;
      } else if (!ctx.layout.FindTag(td.tag_id)) {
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
    return;
  }

  if (!HasValidExtrinsics(ctx.extrinsics)) {
    uint32_t rejected = 0;
    for (auto& td : result.tags) {
      if (td.hamming > effective_max_hamming) {
        td.valid = false;
        td.reject_reason = "hamming";
      } else if (!std::isfinite(td.decision_margin) ||
                 td.decision_margin < effective_det.min_decision_margin) {
        td.valid = false;
        td.reject_reason = "decision_margin";
      } else if (!ctx.layout.FindTag(td.tag_id)) {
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
    return;
  }

  // 2. Validate each tag detection and build FP64 TagObservations
  std::vector<gpu_apriltags::TagObservation> valid_obs;
  std::vector<size_t> valid_indices;
  uint32_t rejected = 0;
  bool rejected_for_ambiguity = false;
  double rejected_ambiguity_ratio = 0.0;

  const auto T_robot_cam = ctx.extrinsics->ToRobotFromCamera();
  const auto T_cam_robot = T_robot_cam.inverse();

  gpu_apriltags::SingleTagPoseOptions single_opts;
  if (ctx.rolling_shutter) single_opts.rolling_shutter = *ctx.rolling_shutter;

  for (size_t i = 0; i < result.tags.size(); ++i) {
    auto& td = result.tags[i];
    if (td.hamming > effective_max_hamming) {
      td.valid = false;
      td.reject_reason = "hamming";
      ++rejected;
      continue;
    }
    if (!std::isfinite(td.decision_margin) ||
        td.decision_margin < effective_det.min_decision_margin) {
      td.valid = false;
      td.reject_reason = "decision_margin";
      ++rejected;
      continue;
    }
    bool corners_finite = true;
    for (const auto& c : td.corners_px) {
      if (!std::isfinite(c[0]) || !std::isfinite(c[1])) {
        corners_finite = false;
        break;
      }
    }
    if (!corners_finite) {
      td.valid = false;
      td.reject_reason = "non_finite";
      ++rejected;
      continue;
    }
    if (td.has_corner_cov) {
      bool cov_finite = true;
      for (const auto& c : td.corner_cov) {
        if (!std::isfinite(c[0]) || !std::isfinite(c[1]) ||
            !std::isfinite(c[2])) {
          cov_finite = false;
          break;
        }
      }
      if (!cov_finite) {
        td.valid = false;
        td.reject_reason = "non_finite";
        ++rejected;
        continue;
      }
    }
    if (effective_det.min_tag_px > 0) {
      double max_edge = 0.0;
      for (int c = 0; c < 4; ++c) {
        const int nxt = (c + 1) % 4;
        const double dx = td.corners_px[static_cast<size_t>(nxt)][0] -
                          td.corners_px[static_cast<size_t>(c)][0];
        const double dy = td.corners_px[static_cast<size_t>(nxt)][1] -
                          td.corners_px[static_cast<size_t>(c)][1];
        max_edge = std::max(max_edge, std::hypot(dx, dy));
      }
      if (!std::isfinite(max_edge) ||
          max_edge < static_cast<double>(effective_det.min_tag_px)) {
        td.valid = false;
        td.reject_reason = "min_tag_px";
        ++rejected;
        continue;
      }
    }
    const FieldTag* layout_tag = ctx.layout.FindTag(td.tag_id);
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
    obs.timestamp_s =
        static_cast<double>(ctx.effective_capture_ns) * kSecondsPerNs;
    obs.camera_id = static_cast<int32_t>(cfg.camera_id);
    if (td.has_corner_cov) {
      const double sys_sigma_px =
          EffectiveCornerSystematicSigmaPx(ctx.calibration_reproj_error_px);
      const double sys_var_px2 = sys_sigma_px * sys_sigma_px;
      auto cov = td.corner_cov;
      for (auto& c : cov) {
        c[0] += sys_var_px2;
        c[2] += sys_var_px2;
      }
      obs.set_corner_covariances(cov);
    } else {
      obs.set_isotropic_sigma(cfg.default_corner_sigma_px);
    }

    const auto single_pose =
        gpu_apriltags::solve_single_tag(obs, ctx.camera_model, single_opts);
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

    if (!IsFiniteSE3(single_pose.pose) || !std::isfinite(td.range_m) ||
        !std::isfinite(td.reprojection_error_px) ||
        !std::isfinite(td.ambiguity) || td.range_m < 0.0 ||
        td.reprojection_error_px < 0.0 || td.ambiguity < 0.0) {
      td.valid = false;
      td.reject_reason = "non_finite";
      ++rejected;
      continue;
    }

    if (td.range_m > eff_max_tag_range_m) {
      td.valid = false;
      td.reject_reason = "range";
      ++rejected;
      continue;
    }
    if (td.reprojection_error_px > eff_max_reproj_error_px) {
      td.valid = false;
      td.reject_reason = "reprojection";
      ++rejected;
      continue;
    }

    valid_obs.push_back(obs);
    valid_indices.push_back(i);
  }

  // Deduplicate surviving observations by tag_id so a duplicate detection of
  // the same physical tag can never bypass single-tag rejection or double
  // Fisher information in multi-tag pose solving. Keep the best observation
  // (lowest hamming -> highest decision_margin -> lowest reprojection error).
  if (valid_obs.size() > 1u) {
    auto is_better_obs = [&](size_t lhs_tag_idx, size_t rhs_tag_idx) -> bool {
      const auto& a = result.tags[lhs_tag_idx];
      const auto& b = result.tags[rhs_tag_idx];
      if (a.hamming != b.hamming) return a.hamming < b.hamming;
      if (a.decision_margin != b.decision_margin) {
        return a.decision_margin > b.decision_margin;
      }
      return a.reprojection_error_px < b.reprojection_error_px;
    };
    std::unordered_map<int32_t, size_t> best_slot_by_tag;
    best_slot_by_tag.reserve(valid_obs.size());
    std::vector<bool> keep(valid_obs.size(), true);
    for (size_t k = 0; k < valid_obs.size(); ++k) {
      const int32_t tid = valid_obs[k].tag_id;
      auto [it, inserted] = best_slot_by_tag.emplace(tid, k);
      if (!inserted) {
        const size_t prev_k = it->second;
        if (is_better_obs(valid_indices[k], valid_indices[prev_k])) {
          keep[prev_k] = false;
          result.tags[valid_indices[prev_k]].valid = false;
          result.tags[valid_indices[prev_k]].reject_reason = "duplicate_tag_id";
          ++rejected;
          it->second = k;
        } else {
          keep[k] = false;
          result.tags[valid_indices[k]].valid = false;
          result.tags[valid_indices[k]].reject_reason = "duplicate_tag_id";
          ++rejected;
        }
      }
    }
    std::vector<gpu_apriltags::TagObservation> dedup_obs;
    std::vector<size_t> dedup_indices;
    dedup_obs.reserve(best_slot_by_tag.size());
    dedup_indices.reserve(best_slot_by_tag.size());
    for (size_t k = 0; k < valid_obs.size(); ++k) {
      if (keep[k]) {
        dedup_obs.push_back(std::move(valid_obs[k]));
        dedup_indices.push_back(valid_indices[k]);
      }
    }
    valid_obs = std::move(dedup_obs);
    valid_indices = std::move(dedup_indices);
  }

  std::sort(result.unknown_tag_ids.begin(), result.unknown_tag_ids.end());

  // 3. Solve field-frame robot pose T_field_robot using gpu-apriltags FP64 solver
  result.pose.rejected_tag_count = rejected;
  if (!valid_obs.empty()) {
    gpu_apriltags::MultiTagPoseOptions multi_opts;
    if (ctx.rolling_shutter) multi_opts.rolling_shutter = *ctx.rolling_shutter;

    gpu_apriltags::PoseWithCovariance solved;
    bool used_imu = false;
    std::optional<double> applied_imu_yaw_info;

    if (ctx.imu_prior &&
        ctx.imu_prior->mode != gpu_apriltags::ImuPriorMode::None) {
      bool allow_imu = true;
      gpu_apriltags::PoseWithCovariance visual_multi_solved;
      if (valid_obs.size() >= 2) {
        const auto T_cam_field_cov = gpu_apriltags::solve_multi_tag(
            valid_obs, ctx.layout.solver_layout, ctx.camera_model, multi_opts);
        if (T_cam_field_cov.valid) {
          visual_multi_solved = T_cam_field_cov.inverse().compose(T_cam_robot);
          if (visual_multi_solved.valid &&
              visual_multi_solved.inlier_tags >= 2) {
            const auto vis_py_cov =
                visual_multi_solved.position_yaw_covariance();
            const double vis_yaw_var =
                std::max(0.0, vis_py_cov[2 * 3 + 2]) +
                cfg.mount_angle_std_rad * cfg.mount_angle_std_rad;
            if (!IsImuPriorYawConsistent(*ctx.imu_prior,
                                         visual_multi_solved.pose,
                                         vis_yaw_var)) {
              allow_imu = false;
            }
          }
        }
      }
      if (allow_imu) {
        solved = gpu_apriltags::solve_with_imu_prior(
            valid_obs, ctx.layout.solver_layout, ctx.camera_model, T_robot_cam,
            *ctx.imu_prior, multi_opts);
        used_imu = true;
        if (solved.valid) {
          applied_imu_yaw_info =
              ComputeImuPriorYawInfo(*ctx.imu_prior, solved.pose);
        }
      } else {
        solved = std::move(visual_multi_solved);
        used_imu = false;
      }
    } else if (valid_obs.size() >= 2) {
      const auto T_cam_field_cov = gpu_apriltags::solve_multi_tag(
          valid_obs, ctx.layout.solver_layout, ctx.camera_model, multi_opts);
      if (T_cam_field_cov.valid) {
        solved = T_cam_field_cov.inverse().compose(T_cam_robot);
      }
    } else {
      const auto& td = result.tags[valid_indices[0]];
      const auto* layout_tag = ctx.layout.FindTag(td.tag_id);
      if (td.ambiguity > eff_max_single_tag_ambiguity) {
        result.tags[valid_indices[0]].valid = false;
        result.tags[valid_indices[0]].reject_reason = "ambiguity";
        result.pose.rejected_tag_count += 1;
        rejected_for_ambiguity = true;
        rejected_ambiguity_ratio = td.ambiguity;
      } else if (layout_tag) {
        if (cfg.use_floor_constraint_without_imu) {
          const auto floor_prior =
              gpu_apriltags::ImuPrior::make_planar_floor_heading(
                  0.0, kUnconstrainedHeadingSigmaRad,
                  std::max(kMinFloorPriorSigma, cfg.floor_tilt_std_rad),
                  cfg.floor_z_m,
                  std::max(kMinFloorPriorSigma, cfg.floor_z_std_m));
          solved = gpu_apriltags::solve_with_imu_prior(
              valid_obs, ctx.layout.solver_layout, ctx.camera_model,
              T_robot_cam, floor_prior, multi_opts);
          if (solved.valid) {
            solved.ambiguity_ratio = td.ambiguity;
          }
        }
        if (!solved.valid) {
          const auto single_cov = gpu_apriltags::solve_single_tag(
              valid_obs[0], ctx.camera_model, single_opts);
          if (single_cov.valid) {
            solved = single_cov.inverse()
                         .transform_by(layout_tag->T_field_tag_at)
                         .compose(T_cam_robot);
          }
        }
      }
    }

    // Unconditionally fail closed on any non-finite pose, covariance,
    // reprojection RMS, or ambiguity (regardless of enable_pose_sanity_gates),
    // preventing NaN covariance collapse via std::max(0.0, NaN) == 0.0.
    gpu_apriltags::Mat3 py_cov = gpu_apriltags::mat3_zero();
    if (solved.valid) {
      py_cov = solved.position_yaw_covariance();
      if (!IsFinitePoseAndCovariance(solved, py_cov)) {
        solved.valid = false;
        result.error_message = "pose rejected: non-finite pose or covariance";
      }
    }

    if (solved.valid && cfg.enable_pose_sanity_gates) {
      const double px = solved.pose.t[0];
      const double py = solved.pose.t[1];
      const double pz = solved.pose.t[2];
      const double cos_tilt = std::clamp(solved.pose.R[8], -1.0, 1.0);
      const double tilt_rad = std::acos(cos_tilt);

      bool sane = std::isfinite(px) && std::isfinite(py) && std::isfinite(pz) &&
                  std::isfinite(tilt_rad);
      std::string gate_reason;
      if (!sane) {
        gate_reason = "pose rejected: non-finite pose";
      } else if (!ctx.layout.IsPointInsideField(px, py, cfg.field_margin_m)) {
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
      const size_t num_rejected_by_solver =
          (solved.rejected_tags > 0)
              ? static_cast<size_t>(solved.rejected_tags)
              : 0u;
      const size_t inlier_count =
          (solved.inlier_tags > 0)
              ? static_cast<size_t>(solved.inlier_tags)
              : valid_obs.size();
      if (num_rejected_by_solver > 0u && inlier_count < valid_obs.size()) {
        // Project each valid tag under the solved camera pose and mark the
        // worst-error rejected tag(s) as multi_tag_outlier so per-tag status
        // and mean_range stay consistent with pose.tag_count.
        const gpu_apriltags::SE3 T_cam_field =
            solved.pose.compose(T_robot_cam).inverse();
        std::vector<std::pair<double, size_t>> tag_errors;
        tag_errors.reserve(valid_obs.size());
        for (size_t k = 0; k < valid_obs.size(); ++k) {
          const auto& obs = valid_obs[k];
          const auto* entry = ctx.layout.solver_layout.find(obs.tag_id);
          double rms_px = std::numeric_limits<double>::infinity();
          if (entry) {
            const auto local_corners =
                gpu_apriltags::tag_object_corners(obs.tag_size_m);
            double sum_sq = 0.0;
            bool ok_proj = true;
            for (size_t c = 0; c < 4; ++c) {
              const auto p_field =
                  entry->T_field_tag.transform_point(local_corners[c]);
              const auto p_cam = T_cam_field.transform_point(p_field);
              const auto pr = ctx.camera_model.project(p_cam);
              if (!pr.valid || !std::isfinite(pr.u) || !std::isfinite(pr.v)) {
                ok_proj = false;
                break;
              }
              const double du = pr.u - obs.corners[c][0];
              const double dv = pr.v - obs.corners[c][1];
              sum_sq += du * du + dv * dv;
            }
            if (ok_proj && std::isfinite(sum_sq)) {
              rms_px = std::sqrt(sum_sq * 0.25);
            }
          }
          tag_errors.emplace_back(rms_px, k);
        }
        std::sort(tag_errors.begin(), tag_errors.end(),
                  [](const auto& a, const auto& b) {
                    if (a.first != b.first) return a.first > b.first;
                    return a.second < b.second;
                  });
        const size_t to_reject =
            std::min(num_rejected_by_solver, valid_obs.size() - inlier_count);
        std::vector<bool> rejected_mask(valid_obs.size(), false);
        for (size_t r = 0; r < to_reject; ++r) {
          const size_t k = tag_errors[r].second;
          rejected_mask[k] = true;
          auto& td = result.tags[valid_indices[k]];
          td.valid = false;
          td.reject_reason = "multi_tag_outlier";
        }
        std::vector<size_t> inlier_indices;
        inlier_indices.reserve(valid_indices.size() - to_reject);
        for (size_t k = 0; k < valid_indices.size(); ++k) {
          if (!rejected_mask[k]) inlier_indices.push_back(valid_indices[k]);
        }
        if (!inlier_indices.empty()) {
          valid_indices = std::move(inlier_indices);
        }
      }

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

      const double var_x = std::max(0.0, py_cov[0 * 3 + 0]) + mount_xy_var;
      const double var_y = std::max(0.0, py_cov[1 * 3 + 1]) + mount_xy_var;
      const double var_yaw = std::max(0.0, py_cov[2 * 3 + 2]) + mount_yaw_var;
      const double x_std_m = std::max(cfg.min_xy_std_m, std::sqrt(var_x));
      const double y_std_m = std::max(cfg.min_xy_std_m, std::sqrt(var_y));
      const double yaw_std_rad =
          std::max(cfg.min_yaw_std_rad, std::sqrt(var_yaw));
      const Pose3d pose_3d = Pose3d::FromSE3(solved.pose);
      const Pose2d pose_2d = pose_3d.ToPose2d();
      const bool outputs_finite =
          std::isfinite(var_x) && std::isfinite(var_y) &&
          std::isfinite(var_yaw) && std::isfinite(x_std_m) &&
          std::isfinite(y_std_m) && std::isfinite(yaw_std_rad) &&
          std::isfinite(pose_3d.x_m) && std::isfinite(pose_3d.y_m) &&
          std::isfinite(pose_3d.z_m) && std::isfinite(pose_3d.qw) &&
          std::isfinite(pose_3d.qx) && std::isfinite(pose_3d.qy) &&
          std::isfinite(pose_3d.qz) && std::isfinite(pose_2d.x_m) &&
          std::isfinite(pose_2d.y_m) && std::isfinite(pose_2d.yaw_rad);
      if (!outputs_finite) {
        solved.valid = false;
        result.error_message = "pose rejected: non-finite pose or uncertainty";
      } else {
        result.pose.valid = true;
        result.pose.pose_3d = pose_3d;
        result.pose.pose_2d = pose_2d;
        result.pose.cov_6x6 = solved.cov;
        result.pose.x_std_m = x_std_m;
        result.pose.y_std_m = y_std_m;
        result.pose.yaw_std_rad = yaw_std_rad;
        result.pose.reproj_rms_px = solved.reproj_rms_px;
        result.pose.ambiguity_ratio = solved.ambiguity_ratio;
        result.pose.log_likelihood_gap = solved.log_likelihood_gap;
        result.pose.tag_count = static_cast<uint32_t>(
            solved.inlier_tags > 0 ? solved.inlier_tags : valid_obs.size());
        result.pose.rejected_tag_count +=
            static_cast<uint32_t>(std::max(0, solved.rejected_tags));
        result.pose.used_imu_prior = used_imu;
        result.pose.imu_yaw_info_rad_inv2 = applied_imu_yaw_info;
      }
    } else if (rejected_for_ambiguity) {
      result.pose.ambiguity_ratio = rejected_ambiguity_ratio;
    }
  }

  if (result.pose.valid) {
    result.is_single_tag = (result.pose.tag_count == 1);
    if (result.pose.tag_count >= 2) {
      if (result.pose.ambiguity_ratio > eff_max_single_tag_ambiguity) {
        result.pose_trust = "high_ambiguity";
        result.high_ambiguity_warning = true;
      } else {
        result.pose_trust = "multi_tag";
        result.high_ambiguity_warning =
            (result.pose.ambiguity_ratio > eff_high_ambiguity_warn);
      }
    } else {
      if (result.pose.ambiguity_ratio > eff_max_single_tag_ambiguity) {
        result.pose_trust = "high_ambiguity";
        result.high_ambiguity_warning = true;
      } else if (eff_reject_single_tag) {
        result.pose_trust = "single_tag_rejected";
        result.high_ambiguity_warning =
            (result.pose.ambiguity_ratio > eff_high_ambiguity_warn);
      } else {
        result.pose_trust = "single_tag_low_trust";
        result.high_ambiguity_warning =
            (result.pose.ambiguity_ratio > eff_high_ambiguity_warn);
      }
    }
  } else {
    result.is_single_tag = rejected_for_ambiguity;
    result.pose_trust = rejected_for_ambiguity ? "high_ambiguity" : "invalid";
    result.high_ambiguity_warning = rejected_for_ambiguity;
  }

  if (result.pose_trust == "high_ambiguity" ||
      result.pose_trust == "single_tag_rejected") {
    result.pose.valid = false;
  }

  result.success = true;
}

}  // namespace vision
