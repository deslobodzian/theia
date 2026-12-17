#include "core/backends/ml_depth_stage.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace vision {
namespace {

constexpr double kMinDepthScaleAbs = 1e-9;
constexpr double kMinValidDepthRoiSpan = 1e-4;

bool IsSupportedDepthOutputFormat(std::string_view fmt) noexcept {
  return fmt == "auto" || fmt == "inverse_depth" || fmt == "metric_m" ||
         fmt == "relative";
}

std::string LowercaseModelBasename(std::string_view path) {
  while (!path.empty() && (path.back() == '/' || path.back() == '\\')) {
    path.remove_suffix(1);
  }
  const size_t sep = path.find_last_of("/\\");
  if (sep != std::string_view::npos) {
    path.remove_prefix(sep + 1);
  }
  std::string lower(path);
  std::transform(lower.begin(), lower.end(), lower.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return lower;
}

bool LooksLikeInverseDepthModelPath(std::string_view path) {
  const std::string base = LowercaseModelBasename(path);
  if (base.empty()) return false;
  return base.find("depthanything") != std::string::npos ||
         base.find("depth_anything") != std::string::npos ||
         base.find("midas") != std::string::npos ||
         base.find("disparity") != std::string::npos ||
         base.find("dpt") != std::string::npos;
}

bool LooksLikeMetricDepthModelPath(std::string_view path) {
  const std::string base = LowercaseModelBasename(path);
  if (base.empty()) return false;
  const bool is_yolo_depth =
      base.find("yolo") != std::string::npos &&
      base.find("depth") != std::string::npos;
  return is_yolo_depth || base.find("depthpro") != std::string::npos ||
         base.find("depth_pro") != std::string::npos ||
         base.find("metric3d") != std::string::npos ||
         base.find("metric_depth") != std::string::npos;
}

bool ParseDepthDecodeOptionsPatch(const nlohmann::json& config,
                                  const MlModelSpec& spec,
                                  DepthDecodeOptions* in_out,
                                  std::string* error) {
  DepthDecodeOptions next = *in_out;

  if (config.contains("output_format")) {
    next.interpretation = spec.output_format;
  } else if (config.contains("interpretation")) {
    if (!config["interpretation"].is_string()) {
      if (error) *error = "ml_depth.interpretation must be a string";
      return false;
    }
    const std::string interp = config["interpretation"].get<std::string>();
    if (!IsSupportedDepthOutputFormat(interp)) {
      if (error) {
        *error =
            "ml_depth.interpretation must be one of auto, inverse_depth, "
            "metric_m, relative";
      }
      return false;
    }
    next.interpretation = interp;
  } else if (config.contains("model_path") && spec.output_format == "auto") {
    // Re-evaluate auto polarity on partial model_path hot-swaps so a prior
    // auto-resolved interpretation never sticks to the new checkpoint.
    next.interpretation = "auto";
  }
  // Auto-resolve depth unit polarity for well-known disparity or metric depth
  // checkpoints when output_format is "auto".
  if (next.interpretation == "auto") {
    if (LooksLikeMetricDepthModelPath(spec.model_path)) {
      next.interpretation = "metric_m";
    } else if (LooksLikeInverseDepthModelPath(spec.model_path)) {
      next.interpretation = "inverse_depth";
    }
  }

  next.output_name = spec.output_name;

  if (config.contains("depth_scale")) {
    if (!config["depth_scale"].is_number()) {
      if (error) *error = "ml_depth.depth_scale must be a finite number";
      return false;
    }
    const double s = config["depth_scale"].get<double>();
    if (!std::isfinite(s) || std::abs(s) < kMinDepthScaleAbs) {
      if (error) {
        *error = "ml_depth.depth_scale must be a non-zero finite number";
      }
      return false;
    }
    next.depth_scale = s;
  }

  if (config.contains("depth_shift")) {
    if (!config["depth_shift"].is_number()) {
      if (error) *error = "ml_depth.depth_shift must be a finite number";
      return false;
    }
    const double sh = config["depth_shift"].get<double>();
    if (!std::isfinite(sh)) {
      if (error) *error = "ml_depth.depth_shift must be a finite number";
      return false;
    }
    next.depth_shift = sh;
  }

  if (config.contains("inverse_depth_to_meters")) {
    if (!config["inverse_depth_to_meters"].is_boolean()) {
      if (error) *error = "ml_depth.inverse_depth_to_meters must be a boolean";
      return false;
    }
    next.inverse_depth_to_meters =
        config["inverse_depth_to_meters"].get<bool>();
  }

  if (config.contains("min_depth_clamp")) {
    if (!config["min_depth_clamp"].is_number()) {
      if (error) *error = "ml_depth.min_depth_clamp must be a finite number";
      return false;
    }
    const double v = config["min_depth_clamp"].get<double>();
    if (!std::isfinite(v) || v < 0.0) {
      if (error) *error = "ml_depth.min_depth_clamp must be >= 0";
      return false;
    }
    next.min_depth_clamp = v;
  }

  if (config.contains("max_depth_clamp")) {
    if (!config["max_depth_clamp"].is_number()) {
      if (error) *error = "ml_depth.max_depth_clamp must be a finite number";
      return false;
    }
    const double v = config["max_depth_clamp"].get<double>();
    if (!std::isfinite(v) || v < 0.0) {
      if (error) *error = "ml_depth.max_depth_clamp must be >= 0";
      return false;
    }
    next.max_depth_clamp = v;
  }

  if (next.max_depth_clamp > 0.0 && next.min_depth_clamp > 0.0 &&
      next.max_depth_clamp < next.min_depth_clamp) {
    if (error) {
      *error = "ml_depth.max_depth_clamp must be >= min_depth_clamp";
    }
    return false;
  }

  if (config.contains("generate_preview")) {
    if (!config["generate_preview"].is_boolean()) {
      if (error) *error = "ml_depth.generate_preview must be a boolean";
      return false;
    }
    next.generate_preview = config["generate_preview"].get<bool>();
  }

  if (config.contains("preview_width")) {
    if (!config["preview_width"].is_number_integer()) {
      if (error) *error = "ml_depth.preview_width must be an integer";
      return false;
    }
    const int64_t pw = config["preview_width"].get<int64_t>();
    if (pw < static_cast<int64_t>(kMinDepthPreviewDimensionPx) ||
        pw > static_cast<int64_t>(kMaxDepthPreviewDimensionPx)) {
      if (error) {
        *error = "ml_depth.preview_width must be in [" +
                 std::to_string(kMinDepthPreviewDimensionPx) + ", " +
                 std::to_string(kMaxDepthPreviewDimensionPx) + "]";
      }
      return false;
    }
    next.preview_width = static_cast<uint32_t>(pw);
  }

  if (config.contains("preview_height")) {
    if (!config["preview_height"].is_number_integer()) {
      if (error) *error = "ml_depth.preview_height must be an integer";
      return false;
    }
    const int64_t ph = config["preview_height"].get<int64_t>();
    if (ph < static_cast<int64_t>(kMinDepthPreviewDimensionPx) ||
        ph > static_cast<int64_t>(kMaxDepthPreviewDimensionPx)) {
      if (error) {
        *error = "ml_depth.preview_height must be in [" +
                 std::to_string(kMinDepthPreviewDimensionPx) + ", " +
                 std::to_string(kMaxDepthPreviewDimensionPx) + "]";
      }
      return false;
    }
    next.preview_height = static_cast<uint32_t>(ph);
  }

  *in_out = std::move(next);
  return true;
}

}  // namespace

MlDepthStage::MlDepthStage(std::string id,
                           std::shared_ptr<MlTensorSession> session)
    : id_(id.empty() ? "ml_depth" : std::move(id)),
      session_(std::move(session)),
      session_injected_(session_ != nullptr) {}

void MlDepthStage::Configure(const nlohmann::json& config) {
  if (!config.is_object()) {
    throw std::invalid_argument("MlDepthStage config must be a JSON object");
  }

  MlModelSpec next_spec;
  DepthDecodeOptions next_opts;
  {
    std::lock_guard lock(mu_);
    next_spec = spec_;
    next_opts = decode_opts_;
  }

  std::string parse_err;
  if (!ParseMlModelSpecFromJson(config, &next_spec, &parse_err)) {
    throw std::invalid_argument(parse_err.empty() ? "invalid ml_depth config"
                                                  : parse_err);
  }
  if (!IsSupportedDepthOutputFormat(next_spec.output_format)) {
    throw std::invalid_argument(
        "ml_depth.output_format must be one of auto, inverse_depth, metric_m, "
        "relative");
  }
  if (!ParseDepthDecodeOptionsPatch(config, next_spec, &next_opts,
                                    &parse_err)) {
    throw std::invalid_argument(parse_err.empty() ? "invalid ml_depth options"
                                                  : parse_err);
  }

  // Provide a deterministic synthetic depth gradient when using the built-in
  // stub runtime without explicit synthetic options so default stub depth
  // configs work out-of-the-box.
  MlModelSpec load_spec = next_spec;
  if (load_spec.runtime == "stub" && load_spec.options.is_object() &&
      !load_spec.options.contains("tensors") &&
      !load_spec.options.contains("depth_plane_m") &&
      !load_spec.options.contains("depth_gradient") &&
      !load_spec.options.contains("empty_output")) {
    load_spec.options["depth_gradient"] = true;
  }

  if (session_injected_) {
    std::shared_ptr<MlTensorSession> target_session;
    {
      std::lock_guard lock(mu_);
      target_session = session_;
    }
    std::lock_guard io_lock(injected_session_mu_);
    std::string load_err;
    if (!target_session->Load(load_spec, &load_err)) {
      {
        std::lock_guard lock(mu_);
        last_error_ = load_err;
        has_error_.store(!last_error_.empty(), std::memory_order_release);
      }
      throw std::runtime_error(
          load_err.empty() ? "failed to load ML depth model" : load_err);
    }
    std::lock_guard lock(mu_);
    spec_ = std::move(next_spec);
    decode_opts_ = std::move(next_opts);
    loaded_ = true;
    last_error_.clear();
    has_error_.store(false, std::memory_order_release);
    return;
  }

  // Non-injected session: create and Load() a fresh instance off-lock so
  // concurrent Process() calls continue running on the previous shared_ptr
  // until the atomic swap succeeds.
  std::shared_ptr<MlTensorSession> target_session(
      CreateMlTensorSession(next_spec.runtime).release());
  if (!target_session) {
    const std::string err = "unknown ML depth runtime: " + next_spec.runtime;
    {
      std::lock_guard lock(mu_);
      last_error_ = err;
      has_error_.store(true, std::memory_order_release);
    }
    throw std::invalid_argument(err);
  }

  std::string load_err;
  if (!target_session->Load(load_spec, &load_err)) {
    {
      std::lock_guard lock(mu_);
      last_error_ = load_err;
      has_error_.store(!last_error_.empty(), std::memory_order_release);
    }
    throw std::runtime_error(
        load_err.empty() ? "failed to load ML depth model" : load_err);
  }

  std::lock_guard lock(mu_);
  session_ = std::move(target_session);
  spec_ = std::move(next_spec);
  decode_opts_ = std::move(next_opts);
  loaded_ = true;
  last_error_.clear();
  has_error_.store(false, std::memory_order_release);
}

void MlDepthStage::Process(const StageContext& ctx, FrameResult& in_out) {
  if (!ctx.frame.holds_image()) return;

  std::shared_ptr<MlTensorSession> session;
  MlModelSpec spec_copy;
  DepthDecodeOptions opts_copy;
  {
    std::lock_guard lock(mu_);
    session = session_;
    spec_copy = spec_;
    opts_copy = decode_opts_;
    if (!session || (!loaded_ && !session_injected_)) return;
  }

  MlTensorOutput tensor_out;
  std::string run_err;
  bool ok = false;
  if (session_injected_) {
    std::lock_guard io_lock(injected_session_mu_);
    ok = session->Run(ctx.frame, &tensor_out, &run_err);
  } else {
    ok = session->Run(ctx.frame, &tensor_out, &run_err);
  }
  if (!ok) {
    std::lock_guard lock(mu_);
    last_error_ =
        run_err.empty() ? "ML depth inference failed" : std::move(run_err);
    has_error_.store(true, std::memory_order_release);
    return;
  }

  DecodedDepthMap decoded;
  std::string decode_err;
  if (!DecodeMlDepthMap(tensor_out, opts_copy, &decoded, &decode_err)) {
    std::lock_guard lock(mu_);
    last_error_ = decode_err.empty() ? "ML depth decode failed"
                                     : std::move(decode_err);
    has_error_.store(true, std::memory_order_release);
    return;
  }

  if (has_error_.load(std::memory_order_acquire)) {
    std::lock_guard lock(mu_);
    last_error_.clear();
    has_error_.store(false, std::memory_order_release);
  }

  DepthMapResult depth;
  depth.valid = true;
  depth.stage_id = id_;
  depth.runtime = spec_copy.runtime;
  depth.source_sequence_number = ctx.frame.sequence_number();
  depth.source_capture_time_ns = ctx.effective_capture_ns;
  depth.infer_time_us = tensor_out.infer_time_us;
  depth.width = decoded.width;
  depth.height = decoded.height;
  depth.unit = std::move(decoded.unit);
  depth.min_value = decoded.min_value;
  depth.max_value = decoded.max_value;
  depth.center_value = decoded.center_value;
  depth.p10_value = decoded.p10_value;
  depth.p50_value = decoded.p50_value;
  depth.p90_value = decoded.p90_value;
  depth.values =
      std::make_shared<const std::vector<float>>(std::move(decoded.values));
  const auto& tf = tensor_out.transform;
  if (tf.input_width_px > 0 && tf.input_height_px > 0 &&
      tf.source_width_px > 0 && tf.source_height_px > 0 &&
      std::isfinite(tf.scale_x) && std::isfinite(tf.scale_y) &&
      std::isfinite(tf.pad_x_px) && std::isfinite(tf.pad_y_px) &&
      tf.scale_x > 0.0 && tf.scale_y > 0.0) {
    const double inv_w = 1.0 / static_cast<double>(tf.input_width_px);
    const double inv_h = 1.0 / static_cast<double>(tf.input_height_px);
    const double rx = std::clamp(tf.pad_x_px * inv_w, 0.0, 1.0);
    const double ry = std::clamp(tf.pad_y_px * inv_h, 0.0, 1.0);
    const double rw = std::clamp(
        (static_cast<double>(tf.source_width_px) * tf.scale_x) * inv_w, 0.0,
        1.0 - rx);
    const double rh = std::clamp(
        (static_cast<double>(tf.source_height_px) * tf.scale_y) * inv_h, 0.0,
        1.0 - ry);
    if (rw > kMinValidDepthRoiSpan && rh > kMinValidDepthRoiSpan) {
      depth.valid_roi_x = rx;
      depth.valid_roi_y = ry;
      depth.valid_roi_w = rw;
      depth.valid_roi_h = rh;
    }
  }
  depth.preview_width = decoded.preview_width;
  depth.preview_height = decoded.preview_height;
  depth.preview_grid = std::move(decoded.preview_grid);
  in_out.depth = std::move(depth);
}

std::string MlDepthStage::last_error() const {
  std::lock_guard lock(mu_);
  return last_error_;
}

std::shared_ptr<MlTensorSession> MlDepthStage::session() const {
  std::lock_guard lock(mu_);
  return session_;
}

MlModelSpec MlDepthStage::model_spec() const {
  std::lock_guard lock(mu_);
  return spec_;
}

DepthDecodeOptions MlDepthStage::decode_options() const {
  std::lock_guard lock(mu_);
  return decode_opts_;
}

}  // namespace vision
