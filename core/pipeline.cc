#include "core/detector.hpp"

#include <algorithm>
#include <cmath>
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
      {"process_us", process_time_us},
      {"gpu_us", gpu_time_us},
      {"width", width},
      {"height", height},
      {"backend", backend_name},
      {"tracked_with_esm", tracked_with_esm},
      {"success", success},
      {"error", error_message},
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
      custom_backend_injected_(backend_ != nullptr) {
  if (config_.enforce_calibrated_size &&
      (config_.camera_model.width <= 0 || config_.camera_model.height <= 0)) {
    throw std::invalid_argument(
        "VisionPipeline: camera_model image_width and image_height must be "
        "positive when enforce_calibrated_size is true");
  }
  if (!backend_) {
    RebuildBackendLocked();
  }
}

VisionPipeline::~VisionPipeline() = default;

bool VisionPipeline::IsGpuBackendAvailable() noexcept {
  return IsMetalGpuDetectorAvailable();
}

void VisionPipeline::RebuildBackendLocked() {
  if (custom_backend_injected_) return;
  const std::string& requested = config_.detector.backend;
  const bool wants_gpu = (requested == "auto" || requested == "metal" ||
                          requested == "sparse" || requested == "esm");
  if (wants_gpu && IsMetalGpuDetectorAvailable()) {
    backend_ = CreateGpuAprilTagBackend(config_.detector, config_.camera_model);
    if (backend_) return;
  }
  if (requested == "metal" || requested == "sparse" || requested == "esm") {
    if (!IsMetalGpuDetectorAvailable()) {
      // Graceful fallback to CPU on Linux / non-Metal hosts.
      backend_ = CreateCpuAprilTagBackend(config_.detector,
                                          config_.on_thread_start);
      return;
    }
  }
  backend_ = CreateCpuAprilTagBackend(config_.detector, config_.on_thread_start);
}

void VisionPipeline::AddCustomDetector(std::string name,
                                       CustomDetectorHook hook) {
  std::lock_guard lock(mutex_);
  custom_detectors_.emplace_back(std::move(name), std::move(hook));
}

void VisionPipeline::UpdateDetectorSettings(const DetectorSettings& settings) {
  std::lock_guard lock(mutex_);
  const bool backend_switched = (settings.backend != config_.detector.backend);
  config_.detector = settings;
  if (backend_switched && !custom_backend_injected_) {
    RebuildBackendLocked();
  } else if (backend_) {
    backend_->UpdateSettings(settings);
  }
}

void VisionPipeline::UpdateCameraModel(
    const gpu_apriltags::CameraModel& camera_model) {
  std::lock_guard lock(mutex_);
  config_.camera_model = camera_model;
}

void VisionPipeline::UpdateExtrinsics(const CameraExtrinsics& extrinsics) {
  std::lock_guard lock(mutex_);
  config_.extrinsics = extrinsics;
}

void VisionPipeline::UpdateFieldLayout(const FieldLayout& layout) {
  std::lock_guard lock(mutex_);
  config_.layout = layout;
}

PipelineConfig VisionPipeline::GetConfigSnapshot() const {
  std::lock_guard lock(mutex_);
  return config_;
}

std::string VisionPipeline::ActiveBackendName() const {
  std::lock_guard lock(mutex_);
  return backend_ ? backend_->name() : "none";
}

uint64_t VisionPipeline::frame_size_rejected_count() const noexcept {
  return frame_size_rejected_count_.load(std::memory_order_relaxed);
}

FrameResult VisionPipeline::ProcessFrame(
    const Frame& frame, const gpu_apriltags::ImuPrior* imu_prior,
    const gpu_apriltags::RollingShutterMotion* rolling_shutter) {
  const int64_t t_start = steady_now_ns();

  std::lock_guard lock(mutex_);
  FrameResult result;
  result.camera_id = config_.camera_id;
  result.camera_name = config_.camera_name;
  result.sequence_number = frame.sequence_number();
  result.capture_time_ns = frame.capture_time_ns();
  result.width = frame.width();
  result.height = frame.height();
  result.backend_name = backend_ ? backend_->name() : "none";
  result.pose.timestamp_ns = frame.capture_time_ns();

  if (!frame.holds_image()) {
    result.success = false;
    result.error_message = "empty or invalid frame buffer";
    return result;
  }

  if (config_.enforce_calibrated_size &&
      (static_cast<int>(frame.width()) != config_.camera_model.width ||
       static_cast<int>(frame.height()) != config_.camera_model.height)) {
    frame_size_rejected_count_.fetch_add(1, std::memory_order_relaxed);
    result.success = false;
    result.error_message =
        "frame size " + std::to_string(frame.width()) + "x" +
        std::to_string(frame.height()) + " does not match calibrated size " +
        std::to_string(config_.camera_model.width) + "x" +
        std::to_string(config_.camera_model.height);
    return result;
  }

  const uint8_t* gray = frame.AsGray8(gray_scratch_);
  if (!gray) {
    result.success = false;
    result.error_message = "failed to convert frame to Gray8";
    return result;
  }

  const uint32_t stride =
      (frame.format() == PixelFormat::kGray8 && frame.stride() == frame.width())
          ? frame.stride()
          : frame.width();

  // 1. Run AprilTag detector backend (Metal GPU or CPU fallback)
  if (backend_) {
    auto det_out = backend_->Detect(gray, frame.width(), frame.height(), stride,
                                    config_.camera_model);
    result.tags = std::move(det_out.tags);
    result.gpu_time_us = det_out.gpu_time_us;
    result.tracked_with_esm = det_out.tracked_with_esm;
  }

  // 2. Run any registered custom / neural / color object detectors
  for (const auto& [name, hook] : custom_detectors_) {
    if (!hook) continue;
    auto extra = hook(frame, gray);
    result.objects.insert(result.objects.end(),
                          std::make_move_iterator(extra.begin()),
                          std::make_move_iterator(extra.end()));
  }

  // 3. Validate each tag detection and build FP64 TagObservations
  std::vector<gpu_apriltags::TagObservation> valid_obs;
  std::vector<size_t> valid_indices;
  uint32_t rejected = 0;

  const auto T_robot_cam = config_.extrinsics.ToRobotFromCamera();
  const auto T_cam_robot = T_robot_cam.inverse();

  gpu_apriltags::SingleTagPoseOptions single_opts;
  if (rolling_shutter) single_opts.rolling_shutter = *rolling_shutter;

  for (size_t i = 0; i < result.tags.size(); ++i) {
    auto& td = result.tags[i];
    if (td.hamming > config_.detector.max_hamming) {
      td.valid = false;
      td.reject_reason = "hamming";
      ++rejected;
      continue;
    }
    if (td.decision_margin < config_.detector.min_decision_margin) {
      td.valid = false;
      td.reject_reason = "decision_margin";
      ++rejected;
      continue;
    }
    const FieldTag* layout_tag = config_.layout.FindTag(td.tag_id);
    if (!layout_tag) {
      td.valid = false;
      td.reject_reason = "not_in_layout";
      ++rejected;
      continue;
    }

    gpu_apriltags::TagObservation obs;
    obs.tag_id = td.tag_id;
    obs.tag_size_m = layout_tag->tag_size_m;
    obs.corners = td.corners_px;
    obs.decision_margin = td.decision_margin;
    obs.hamming = td.hamming;
    obs.timestamp_s = static_cast<double>(frame.capture_time_ns()) * 1e-9;
    obs.camera_id = static_cast<int32_t>(config_.camera_id);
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
      obs.set_isotropic_sigma(config_.default_corner_sigma_px);
    }

    const auto single_pose =
        gpu_apriltags::solve_single_tag(obs, config_.camera_model, single_opts);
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

    if (td.range_m > config_.max_tag_range_m) {
      td.valid = false;
      td.reject_reason = "range";
      ++rejected;
      continue;
    }
    if (td.reprojection_error_px > config_.max_reproj_error_px) {
      td.valid = false;
      td.reject_reason = "reprojection";
      ++rejected;
      continue;
    }

    valid_obs.push_back(obs);
    valid_indices.push_back(i);
  }

  // 4. Solve field-frame robot pose T_field_robot using gpu-apriltags FP64 solver
  result.pose.rejected_tag_count = rejected;
  if (!valid_obs.empty()) {
    gpu_apriltags::MultiTagPoseOptions multi_opts;
    if (rolling_shutter) multi_opts.rolling_shutter = *rolling_shutter;

    gpu_apriltags::PoseWithCovariance solved;
    bool used_imu = false;

    if (imu_prior && imu_prior->mode != gpu_apriltags::ImuPriorMode::None) {
      solved = gpu_apriltags::solve_with_imu_prior(
          valid_obs, config_.layout.solver_layout, config_.camera_model,
          T_robot_cam, *imu_prior, multi_opts);
      used_imu = true;
    } else if (valid_obs.size() >= 2) {
      const auto T_cam_field_cov = gpu_apriltags::solve_multi_tag(
          valid_obs, config_.layout.solver_layout, config_.camera_model,
          multi_opts);
      if (T_cam_field_cov.valid) {
        // T_field_robot = T_field_cam * T_cam_robot = (T_cam_field)^-1 * T_cam_robot
        solved = T_cam_field_cov.inverse().compose(T_cam_robot);
      }
    } else {
      // Single-tag solve without external IMU prior:
      const auto& td = result.tags[valid_indices[0]];
      const auto* layout_tag = config_.layout.FindTag(td.tag_id);
      if (td.ambiguity > config_.max_single_tag_ambiguity) {
        result.tags[valid_indices[0]].valid = false;
        result.tags[valid_indices[0]].reject_reason = "ambiguity";
        result.pose.rejected_tag_count += 1;
      } else if (layout_tag) {
        const auto single_cov = gpu_apriltags::solve_single_tag(
            valid_obs[0], config_.camera_model, single_opts);
        if (single_cov.valid) {
          // T_field_robot = T_field_tag * (T_cam_tag)^-1 * T_cam_robot
          solved = single_cov.inverse()
                       .transform_by(layout_tag->T_field_tag_at)
                       .compose(T_cam_robot);
        }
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
          config_.mount_translation_std_m * config_.mount_translation_std_m +
          (mean_range * config_.mount_angle_std_rad) *
              (mean_range * config_.mount_angle_std_rad);
      const double mount_yaw_var =
          config_.mount_angle_std_rad * config_.mount_angle_std_rad;

      // Left-tangent covariance diagonal: [var_x, var_y, var_z, var_rx, var_ry, var_rz]
      const double var_x = std::max(0.0, solved.cov[0 * 6 + 0]) + mount_xy_var;
      const double var_y = std::max(0.0, solved.cov[1 * 6 + 1]) + mount_xy_var;
      const double var_yaw = std::max(0.0, solved.cov[5 * 6 + 5]) + mount_yaw_var;

      result.pose.valid = true;
      result.pose.pose_3d = Pose3d::FromSE3(solved.pose);
      result.pose.pose_2d = result.pose.pose_3d.ToPose2d();
      result.pose.cov_6x6 = solved.cov;
      result.pose.x_std_m = std::max(config_.min_xy_std_m, std::sqrt(var_x));
      result.pose.y_std_m = std::max(config_.min_xy_std_m, std::sqrt(var_y));
      result.pose.yaw_std_rad =
          std::max(config_.min_yaw_std_rad, std::sqrt(var_yaw));
      result.pose.reproj_rms_px = solved.reproj_rms_px;
      result.pose.ambiguity_ratio = solved.ambiguity_ratio;
      result.pose.log_likelihood_gap = solved.log_likelihood_gap;
      result.pose.tag_count = static_cast<uint32_t>(
          solved.inlier_tags > 0 ? solved.inlier_tags : valid_obs.size());
      result.pose.rejected_tag_count +=
          static_cast<uint32_t>(std::max(0, solved.rejected_tags));
      result.pose.used_imu_prior = used_imu;
    }
  }

  result.success = true;
  result.process_time_us =
      static_cast<double>(steady_now_ns() - t_start) / 1000.0;
  return result;
}

}  // namespace vision
