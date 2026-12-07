#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/camera_source.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "core/time.hpp"
#include "geometry/geometry_generated.h"
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"
#include "sim/sim_generated.h"
#include "sim/topics.h"
#include "talOS/node/node.h"
#include "talOS/process/process.h"
#include "talos_vision/camera_node.hpp"
#include "talos_vision/recorded_source.hpp"
#include "vision/vision_generated.h"

namespace talos_vision {
namespace {

thread_local std::uint64_t t_current_detect_capture_ns = 0;

}  // namespace

struct CameraNode::Impl {
  struct Completed {
    explicit Completed(std::uint64_t stamp = 0)
        : observation(stamp, geometry::Pose2d{}, 0.0, 0.0, 0.0, 0, false),
          capture_ns(stamp) {}
    geometry::PoseObservation observation;
    std::uint64_t capture_ns{0};
    std::uint32_t visible{0};
    std::uint32_t rejected_range{0};
    bool success{false};
    vision::TimestampKind timestamp_kind{vision::TimestampKind::kExposure};
  };
  static_assert(std::is_trivially_copyable_v<Completed>);

  struct SimPose6d {
    std::uint64_t sample_time_ns{0};
    double x_m{0.0};
    double y_m{0.0};
    double z_m{0.0};
    double roll_rad{0.0};
    double pitch_rad{0.0};
    double yaw_rad{0.0};
  };
  static_assert(std::is_trivially_copyable_v<SimPose6d>);

  struct SimRequest {
    SimPose6d truth{};
    std::optional<std::uint64_t> visible_tag_mask{};
    std::uint64_t epoch{0};
    std::uint64_t sequence{0};
    std::uint64_t post_seq{0};
  };
  static_assert(std::is_trivially_copyable_v<SimRequest>);

  struct Finished {
    Completed completed;
    std::uint64_t epoch{0};
    bool frame{true};
  };
  static_assert(std::is_trivially_copyable_v<Finished>);

  struct DirectTagObs {
    const vision::FieldTag* tag{nullptr};
    std::array<std::array<double, 2>, 4> corners_px{};
    double range_m{0.0};
  };

  static constexpr std::int64_t kFirstRetryNs = 100'000'000LL;
  static constexpr std::int64_t kMaxRetryNs = 1'000'000'000LL;
  static constexpr std::int64_t kFirstFrameTimeoutNs = 3'000'000'000LL;

  Impl(talos::Node& node, std::optional<vision::FieldLayout> layout_override,
       SourceFactory source_factory,
       std::shared_ptr<vision::DetectorBackend> backend)
      : node_(node),
        sim_camera_id_(Fnv1a32(node.name())),
        has_custom_source_factory_(static_cast<bool>(source_factory)),
        rasterize_(node.param<bool>("rasterize", false)),
        tag_size_(node.param<double>("tag_size_m", 0.1651)),
        camera_id_(node.param<int>("camera.id")),
        device_(node.param<std::string>("camera.device", "")),
        state_(node.publish<geometry::PoseObservation>("state")),
        status_(node.publish<vision::VisionStatus>("status")),
        injected_backend_(std::move(backend)) {
    const bool is_recording = device_.starts_with(kRecordingDevicePrefix);
    simulated_ =
        node.simulation() && !has_custom_source_factory_ && !is_recording;

    if (simulated_) {
      truth_.emplace(node.subscribe<geometry::OdometrySample>(
          sim::topics::kState, {.optional = true}));
      chassis_truth_.emplace(node.subscribe<sim::ChassisPose>(
          sim::topics::kChassis, {.optional = true}));
      vision_visibility_.emplace(node.subscribe<sim::VisionVisibility>(
          sim::topics::kVision, {.optional = true}));
    }

    if (has_custom_source_factory_) {
      source_factory_ = std::move(source_factory);
    } else if (is_recording && node.simulation()) {
      source_factory_ = [this](const vision::CameraSourceConfig& cfg) {
        auto made = std::make_unique<RecordedCameraSource>(
            cfg, RecordedCameraSource::Pacing::kManual);
        manual_recorded_source_ = made.get();
        return made;
      };
    } else {
      source_factory_ = CreateRobotCameraSource;
    }

    if (!node.describing() && !simulated_ && !has_custom_source_factory_ &&
        device_.empty()) {
      std::fprintf(stderr,
                   "%.*s: camera.device must be set to a stable device id "
                   "(AVFoundation uniqueID on macOS, /dev/v4l/by-id/... on "
                   "Linux, or recording:<dir>); live capture disabled\n",
                   static_cast<int>(node_.name().size()), node_.name().data());
    }

    if (!std::isfinite(tag_size_) || tag_size_ <= 0.0) {
      throw std::invalid_argument(std::string(node.name()) +
                                  ": tag_size_m must be finite and positive");
    }

    const std::string layout_path =
        node.param<std::string>("field_layout_path", "");
    if (layout_override.has_value()) {
      layout_ = *layout_override;
      if (!std::isfinite(layout_.length_m) || layout_.length_m <= 0.0 ||
          !std::isfinite(layout_.width_m) || layout_.width_m <= 0.0) {
        throw std::invalid_argument(
            std::string(node.name()) +
            ": field layout must specify finite positive field-dimensions "
            "(length and width)");
      }
      if (layout_.tags.empty()) {
        throw std::invalid_argument(
            std::string(node.name()) +
            ": field layout must contain at least one tag");
      }
    } else {
      if (layout_path.empty()) {
        throw std::invalid_argument(
            std::string(node.name()) +
            ": field_layout_path must be set to a field layout JSON file");
      }
      const std::string resolved =
          ResolveFieldLayoutPath(layout_path, node.config_path());
      LoadValidatedFieldLayout(resolved, tag_size_, &layout_);
    }

    LoadCamera();

    if (simulated_ && sim_timestamp_lag_ns_ > 0) {
      constexpr std::size_t kMargin = 2;
      const auto frames =
          std::ceil(static_cast<long double>(sim_timestamp_lag_ns_) *
                    capture_config_.fps / 1.0e9L);
      RequireQueueSize(
          frames + kMargin, "camera.sim_timestamp_lag_us",
          static_cast<long double>(sim_timestamp_lag_ns_) / 1000.0L,
          "delayed observations");
      sim_pending_.resize(static_cast<std::size_t>(frames) + kMargin);
    }

    pixel_std_px_ = node.param<double>("pixel_std_px", pixel_std_px_);
    floor_z_std_m_ = node.param<double>("floor_z_std_m", floor_z_std_m_);
    floor_tilt_std_rad_ =
        node.param<double>("floor_tilt_std_rad", floor_tilt_std_rad_);
    huber_delta_px_ = node.param<double>("huber_delta_px", huber_delta_px_);
    min_xy_std_m_ = node.param<double>("min_xy_std_m", min_xy_std_m_);
    min_yaw_std_rad_ = node.param<double>("min_yaw_std_rad", min_yaw_std_rad_);

    auto require_solver = [&](bool valid, const char* key,
                              const char* problem) {
      if (!valid) {
        throw std::invalid_argument(std::string(node.name()) + ": " + key +
                                    " " + problem);
      }
    };
    require_solver(std::isfinite(pixel_std_px_) && pixel_std_px_ > 0.0,
                   "pixel_std_px", "must be finite and positive");
    require_solver(std::isfinite(floor_z_std_m_) && floor_z_std_m_ > 0.0,
                   "floor_z_std_m", "must be finite and positive");
    require_solver(
        std::isfinite(floor_tilt_std_rad_) && floor_tilt_std_rad_ > 0.0,
        "floor_tilt_std_rad", "must be finite and positive");
    require_solver(std::isfinite(huber_delta_px_) && huber_delta_px_ > 0.0,
                   "huber_delta_px", "must be finite and positive");
    require_solver(std::isfinite(min_xy_std_m_) && min_xy_std_m_ >= 0.0,
                   "min_xy_std_m", "must be finite and nonnegative");
    require_solver(std::isfinite(min_yaw_std_rad_) && min_yaw_std_rad_ >= 0.0,
                   "min_yaw_std_rad", "must be finite and nonnegative");

    rng_.seed(rng_seed_);

    // Support both `detector.backend` (takes precedence) and top-level
    // `backend` (2026-robot vision.toml). Validate both if present.
    const auto det_backend = FindStringParam("detector.backend");
    const auto top_backend = FindStringParam("backend");
    auto is_valid_backend = [](std::string_view name) {
      return name == "auto" || name == "cpu" || name == "metal" ||
             name == "sparse" || name == "esm";
    };
    if (det_backend.has_value()) {
      require_solver(is_valid_backend(*det_backend), "detector.backend",
                     "must be one of auto, cpu, metal, sparse, esm");
    }
    if (top_backend.has_value()) {
      require_solver(is_valid_backend(*top_backend), "backend",
                     "must be one of auto, cpu, metal, sparse, esm");
    }
    const std::string backend_name =
        det_backend.value_or(top_backend.value_or("auto"));
    const std::string family =
        node.param<std::string>("detector.family", "tag36h11");
    const float decimate =
        static_cast<float>(node.param<double>("detector.decimate", 1.0));
    const float sigma =
        static_cast<float>(node.param<double>("detector.sigma", 0.0));
    const int threads = node.param<int>("detector.threads", 1);
    const bool refine_edges = node.param<bool>("detector.refine_edges", true);
    const bool refine_photometric_interior =
        node.param<bool>("detector.refine_photometric_interior", false);
    const int hamming_threshold =
        node.param<int>("detector.hamming_threshold", 1);
    const double min_decision_margin =
        node.param<double>("detector.min_decision_margin", 30.0);

    require_solver(!family.empty(), "detector.family", "must be non-empty");
    require_solver(
        std::isfinite(decimate) && decimate >= 1.0f && decimate <= 8.0f,
        "detector.decimate", "must be finite in [1, 8]");
    require_solver(threads >= 1 && threads <= 16, "detector.threads",
                   "must be in [1, 16]");
    require_solver(std::isfinite(sigma) && sigma >= 0.0f && sigma < 5.0f,
                   "detector.sigma", "must be finite in [0, 5)");
    require_solver(hamming_threshold >= 0 && hamming_threshold <= 2,
                   "detector.hamming_threshold", "must be in [0, 2]");
    require_solver(
        std::isfinite(min_decision_margin) && min_decision_margin >= 0.0,
        "detector.min_decision_margin", "must be finite and nonnegative");

    // Read & validate optional recording.* TOML keys; fail closed on
    // recording.enabled = true until FrameRecorder support lands.
    const bool recording_enabled = node.param<bool>("recording.enabled", false);
    const double recording_sample_hz =
        node.param<double>("recording.sample_hz", 1.0);
    const double recording_rejected_hz =
        node.param<double>("recording.rejected_hz", 1.0);
    const std::int64_t recording_max_bytes =
        node.param<std::int64_t>("recording.max_bytes", 268435456LL);
    if (recording_enabled) {
      throw std::invalid_argument(
          std::string(node.name()) +
          ": recording.enabled = true is not yet supported in @talos_vision");
    }
    require_solver(
        std::isfinite(recording_sample_hz) && recording_sample_hz >= 0.0,
        "recording.sample_hz", "must be finite and nonnegative");
    require_solver(
        std::isfinite(recording_rejected_hz) && recording_rejected_hz >= 0.0,
        "recording.rejected_hz", "must be finite and nonnegative");
    require_solver(recording_max_bytes >= 0, "recording.max_bytes",
                   "must be nonnegative");

    pipeline_cfg_.camera_id = static_cast<std::uint32_t>(camera_id_);
    pipeline_cfg_.camera_name = std::string{node.name()};
    pipeline_cfg_.detector.backend = backend_name;
    pipeline_cfg_.detector.family = family;
    pipeline_cfg_.detector.quad_decimate = decimate;
    pipeline_cfg_.detector.quad_sigma = sigma;
    pipeline_cfg_.detector.cpu_threads = threads;
    pipeline_cfg_.detector.refine_edges = refine_edges;
    pipeline_cfg_.detector.refine_photometric_interior =
        refine_photometric_interior;
    pipeline_cfg_.detector.max_hamming = hamming_threshold;
    pipeline_cfg_.detector.min_decision_margin = min_decision_margin;
    pipeline_cfg_.detector.min_tag_px = static_cast<std::uint32_t>(
        std::clamp(std::lround(min_tag_px_), 0L, 200L));
    pipeline_cfg_.camera_model = camera_model_;
    pipeline_cfg_.extrinsics = extrinsics_;
    pipeline_cfg_.layout = layout_;
    pipeline_cfg_.max_tag_range_m = max_range_m_;
    pipeline_cfg_.max_single_tag_ambiguity = 0.2;
    pipeline_cfg_.max_reproj_error_px = kDefaultMaxReprojErrorPx;
    pipeline_cfg_.default_corner_sigma_px = pixel_std_px_;
    pipeline_cfg_.mount_angle_std_rad = mount_angle_std_rad_;
    pipeline_cfg_.mount_translation_std_m = mount_translation_std_m_;
    pipeline_cfg_.min_xy_std_m = min_xy_std_m_;
    pipeline_cfg_.min_yaw_std_rad = min_yaw_std_rad_;
    pipeline_cfg_.enforce_calibrated_size = true;
    pipeline_cfg_.calibrated = true;
    pipeline_cfg_.use_floor_constraint_without_imu = true;
    pipeline_cfg_.floor_z_m = 0.0;
    pipeline_cfg_.floor_z_std_m = floor_z_std_m_;
    pipeline_cfg_.floor_tilt_std_rad = floor_tilt_std_rad_;
    pipeline_cfg_.enable_pose_sanity_gates = true;
    pipeline_cfg_.field_margin_m = 0.0;
    pipeline_cfg_.on_thread_start = [](std::string_view) {
      talos::process::ConfigureBackgroundThread();
    };

    {
      constexpr std::size_t kMargin = 2;
      const auto period_s =
          std::chrono::duration<long double>{node.period()}.count();
      const auto frames = std::ceil(2.0L * period_s * capture_config_.fps);
      RequireQueueSize(frames + kMargin, "period_us", period_s * 1.0e6L,
                       "queued results");
      finished_.resize(static_cast<std::size_t>(frames) + kMargin);
      collected_.resize(finished_.size());
    }

    if (node.describing()) return;

    if (simulated_ && rasterize_) {
      pixels_.resize(static_cast<std::size_t>(camera_model_.width) *
                     static_cast<std::size_t>(camera_model_.height));
    }
    // Pre-reserve direct-projection scratch so update() allocates nothing.
    direct_obs_.reserve(std::max<std::size_t>(layout_.tags.size(), 64));

    if (CanLiveCapture()) {
      worker_ = std::thread([this] {
        talos::process::ConfigureBackgroundThread();
        Work();
      });
    } else if (simulated_ && rasterize_) {
      worker_ = std::thread([this] {
        talos::process::ConfigureBackgroundThread();
        SimWork();
      });
    }
  }

  ~Impl() {
    stopping_.store(true, std::memory_order_seq_cst);
    live_wake_seq_.fetch_add(1, std::memory_order_seq_cst);
    live_wake_seq_.notify_one();
    sim_wake_seq_.fetch_add(1, std::memory_order_seq_cst);
    sim_wake_seq_.notify_one();
    if (worker_.joinable()) worker_.join();
  }

  bool WaitForSimWorker(std::chrono::milliseconds timeout) {
    const auto target = sim_posted_seq_.load(std::memory_order_acquire);
    std::unique_lock lock(mutex_);
    return sim_idle_.wait_for(lock, timeout, [this, target] {
      return stopping_.load(std::memory_order_acquire) ||
             sim_completed_seq_ >= target;
    });
  }

  bool WaitForLiveWorker(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    return live_idle_.wait_for(lock, timeout, [this] {
      return stopping_.load(std::memory_order_acquire) ||
             (!live_busy_ &&
              live_serviced_ns_ ==
                  worker_now_ns_.load(std::memory_order_acquire) &&
              live_serviced_conn_seq_ ==
                  connection_event_seq_.load(std::memory_order_acquire) &&
              !mailbox_.HasReady());
    });
  }

  void Update() {
    const auto now = node_.now();
    const auto now_ns = static_cast<std::uint64_t>(now.nanos());
    std::optional<Completed> completed;
    if (truth_.has_value()) {
      const bool chassis_fresh = chassis_truth_.has_value() &&
                                 chassis_truth_->fresh() &&
                                 IsFiniteChassis(chassis_truth_->value());
      const bool odom_fresh = truth_->fresh();
      if (chassis_fresh || odom_fresh) {
        truth_outage_ = false;
        DrainSimPending(now_ns);
        if (rasterize_) CollectSimResults(now_ns);
        const SimPose6d pose = chassis_fresh
                                   ? MakeSimPose6d(chassis_truth_->value())
                                   : MakeSimPose2d(truth_->value());
        if (SimCaptureDue(pose.sample_time_ns)) {
          const auto visible_tag_mask = ResolveVisibleTagMask();
          if (rasterize_) {
            PostSimRequest(pose, visible_tag_mask);
          } else {
            AdmitSimCapture(SimulateDirect(pose, visible_tag_mask), now_ns);
          }
          ++captured_;
        }
        DrainSimPending(now_ns);
      } else {
        processed_ -= sim_pending_count_;
        dropped_ += sim_pending_count_;
        sim_pending_count_ = 0;
        const std::uint64_t last_stamp =
            chassis_truth_.has_value() && chassis_truth_->has_value() &&
                    (!truth_->has_value() ||
                     chassis_truth_->value().sample_time_ns() >=
                         truth_->value().sample_time_ns())
                ? chassis_truth_->value().sample_time_ns()
                : (truth_->has_value() ? truth_->value().sample_time_ns() : 0);
        completed = Completed{last_stamp};
        if (!truth_outage_) {
          ++sim_epoch_;
          ++sim_truth_outage_count_;
          truth_outage_ = true;
        }
      }
    } else if (!CanLiveCapture()) {
      completed = Completed{now_ns};
    } else {
      worker_now_ns_.store(now.nanos(), std::memory_order_seq_cst);
      live_wake_seq_.fetch_add(1, std::memory_order_seq_cst);
      live_wake_seq_.notify_one();
      std::size_t collected = 0;
      {
        std::unique_lock lock(mutex_, std::try_to_lock);
        if (lock.owns_lock()) {
          collected = TakeFinished();
          captured_ = received_;
          dropped_ = mailbox_.dropped();
        }
      }
      for (std::size_t i = 0; i < collected; ++i) {
        const auto& result = collected_[i];
        if (result.frame) {
          RecordProcessed(result.completed.capture_ns);
          rejected_range_ += result.completed.rejected_range;
        }
        PublishObservation(result.completed, now_ns);
      }
    }
    if (completed) PublishObservation(*completed, now_ns);
    const bool healthy =
        healthy_ && (simulated_ || connected_.load(std::memory_order_acquire));
    status_.send(vision::VisionStatus{
        captured_,
        processed_,
        dropped_,
        frame_period_us_,
        last_latency_us_,
        rejected_range_,
        visible_,
        healthy,
        reconnects_.load(std::memory_order_relaxed),
        stalls_.load(std::memory_order_relaxed),
        control_failures_.load(std::memory_order_relaxed),
        controls_applied_.load(std::memory_order_relaxed),
        sim_truth_outage_count_,
        stale_timestamp_count_,
        stale_stamps_,
    });
  }

  bool CanLiveCapture() const noexcept {
    return !simulated_ && (!device_.empty() || has_custom_source_factory_);
  }

  std::optional<double> FindDoubleParam(std::string_view key) const {
    const double a = node_.param<double>(key, 0.0);
    if (a != 0.0) return a;
    const double b = node_.param<double>(key, 1.0);
    if (b != 1.0) return a;
    return std::nullopt;
  }

  std::optional<std::string> FindStringParam(std::string_view key) const {
    const std::string a = node_.param<std::string>(key, "a");
    if (a != "a") return a;
    const std::string b = node_.param<std::string>(key, "b");
    if (b != "b") return a;
    return std::nullopt;
  }

  void LoadValidatedFieldLayout(const std::string& path, double tag_size_m,
                                vision::FieldLayout* out) const {
    std::ifstream in(path);
    if (!in.is_open()) {
      throw std::invalid_argument(std::string(node_.name()) +
                                  ": field_layout_path: failed to open " +
                                  path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string json_text = ss.str();

    nlohmann::json root;
    try {
      root = nlohmann::json::parse(json_text);
    } catch (const std::exception& e) {
      throw std::invalid_argument(
          std::string(node_.name()) +
          ": field_layout_path JSON parse error: " + e.what());
    }
    if (!root.is_object()) {
      throw std::invalid_argument(
          std::string(node_.name()) +
          ": field_layout_path root must be a JSON object");
    }

    const nlohmann::json* dims = nullptr;
    if (root.contains("field-dimensions") &&
        root["field-dimensions"].is_object()) {
      dims = &root["field-dimensions"];
    } else if (root.contains("field") && root["field"].is_object()) {
      dims = &root["field"];
    }
    if (dims == nullptr || !dims->contains("length") ||
        !dims->contains("width") || !(*dims)["length"].is_number() ||
        !(*dims)["width"].is_number()) {
      throw std::invalid_argument(
          std::string(node_.name()) + ": field_layout_path '" + path +
          "' must specify numeric field-dimensions (length and width)");
    }
    const double length_m = (*dims)["length"].get<double>();
    const double width_m = (*dims)["width"].get<double>();
    if (!std::isfinite(length_m) || length_m <= 0.0 ||
        !std::isfinite(width_m) || width_m <= 0.0) {
      throw std::invalid_argument(
          std::string(node_.name()) + ": field_layout_path '" + path +
          "' field-dimensions length and width must be finite and positive");
    }

    std::string err;
    if (!vision::LoadFieldLayoutFromJson(json_text, tag_size_m, out, &err)) {
      throw std::invalid_argument(std::string(node_.name()) +
                                  ": field_layout_path: " + err);
    }
  }

  static std::string ResolvePathFromConfigOrRunfiles(
      const std::string& raw, const std::string& config_path,
      bool want_directory) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(raw);
    auto exists = [&](const fs::path& candidate) {
      ec.clear();
      return want_directory ? fs::is_directory(candidate, ec)
                            : fs::is_regular_file(candidate, ec);
    };
    if (p.is_absolute()) return raw;

    if (!config_path.empty()) {
      ec.clear();
      const fs::path abs_cfg = fs::absolute(fs::path(config_path), ec);
      const fs::path cfg_dir = (!ec ? abs_cfg : fs::path(config_path))
                                   .lexically_normal()
                                   .parent_path();
      if (!cfg_dir.empty()) {
        const fs::path beside_cfg = cfg_dir / p;
        if (exists(beside_cfg)) return beside_cfg.string();
        const fs::path in_subsystems = cfg_dir / "subsystems" / p;
        if (exists(in_subsystems)) return in_subsystems.string();
        // Walk up ancestors (e.g. main_processor/configuration -> repo root)
        // so repo-relative paths like "main_processor/vision/data/..." resolve
        // regardless of the process working directory.
        fs::path ancestor = cfg_dir;
        for (int depth = 0; depth < 4 && ancestor.has_parent_path(); ++depth) {
          const fs::path parent = ancestor.parent_path();
          if (parent == ancestor) break;
          ancestor = parent;
          const fs::path candidate = ancestor / p;
          if (exists(candidate)) return candidate.string();
        }
      }
    }
    if (exists(p)) return p.string();

    for (const char* env_name : {"RUNFILES_DIR", "TEST_SRCDIR"}) {
      const char* root = std::getenv(env_name);
      if (!root || root[0] == '\0') continue;
      const fs::path rf(root);
      const fs::path direct = rf / p;
      if (exists(direct)) return direct.string();
      const fs::path under_main = rf / "_main" / p;
      if (exists(under_main)) return under_main.string();
    }
    return raw;
  }

  static std::string ResolveFieldLayoutPath(const std::string& raw,
                                            const std::string& config_path) {
    return ResolvePathFromConfigOrRunfiles(raw, config_path,
                                           /*want_directory=*/false);
  }

  void EnsurePipeline() {
    if (!pipeline_) {
      pipeline_ = std::make_unique<vision::VisionPipeline>(pipeline_cfg_,
                                                           injected_backend_);
      pipeline_initialized_.store(true, std::memory_order_release);
    }
  }

  void RequireQueueSize(long double slots, const char* key, long double value,
                        const char* what) const {
    if (slots <= static_cast<long double>(kMaxQueuedFrames)) return;
    char message[256];
    std::snprintf(message, sizeof(message),
                  ": camera.fps = %.6Lg with %s = %.6Lg needs %.6Lg %s; at "
                  "most %zu",
                  static_cast<long double>(capture_config_.fps), key, value,
                  slots, what, kMaxQueuedFrames);
    throw std::invalid_argument(std::string(node_.name()) + message);
  }

  bool SimCaptureDue(std::uint64_t stamp) {
    if (!first_sim_capture_ns_) {
      first_sim_capture_ns_ = stamp;
      last_sim_capture_ns_ = stamp;
      return true;
    }
    if (stamp <= last_sim_capture_ns_) return false;
    const auto frame =
        std::floor(static_cast<long double>(stamp - *first_sim_capture_ns_) *
                   capture_config_.fps / 1.0e9L);
    if (frame < next_sim_capture_frame_) return false;
    const auto skipped = frame - next_sim_capture_frame_;
    dropped_ += static_cast<std::uint64_t>(std::min(
        skipped, static_cast<long double>(
                     std::numeric_limits<std::uint64_t>::max() - dropped_)));
    next_sim_capture_frame_ = frame + 1;
    last_sim_capture_ns_ = stamp;
    return true;
  }

  static constexpr std::uint32_t Fnv1a32(std::string_view text) noexcept {
    std::uint32_t h = 2166136261u;
    for (const char c : text) {
      h ^= static_cast<unsigned char>(c);
      h *= 16777619u;
    }
    return h;
  }

  static bool IsFiniteChassis(const sim::ChassisPose& pose) noexcept {
    return std::isfinite(pose.x_m()) && std::isfinite(pose.y_m()) &&
           std::isfinite(pose.z_m()) && std::isfinite(pose.roll_rad()) &&
           std::isfinite(pose.pitch_rad()) && std::isfinite(pose.yaw_rad());
  }

  static SimPose6d MakeSimPose6d(const sim::ChassisPose& pose) noexcept {
    return SimPose6d{
        pose.sample_time_ns(), pose.x_m(),       pose.y_m(),     pose.z_m(),
        pose.roll_rad(),       pose.pitch_rad(), pose.yaw_rad(),
    };
  }

  static SimPose6d MakeSimPose2d(
      const geometry::OdometrySample& truth) noexcept {
    const auto& pose = truth.pose();
    return SimPose6d{
        truth.sample_time_ns(), pose.x_m(), pose.y_m(), 0.0, 0.0, 0.0,
        pose.yaw_rad(),
    };
  }

  static gpu_apriltags::SE3 MakeFieldRobotPose6d(
      const SimPose6d& pose) noexcept {
    gpu_apriltags::SE3 T;
    T.R = gpu_apriltags::mat3_mul(
        RotationZ(pose.yaw_rad),
        gpu_apriltags::mat3_mul(RotationY(pose.pitch_rad),
                                RotationX(pose.roll_rad)));
    T.t = {pose.x_m, pose.y_m, pose.z_m};
    return T;
  }

  static bool TagVisibleInMask(
      std::int32_t tag_id,
      std::optional<std::uint64_t> visible_tag_mask) noexcept {
    if (!visible_tag_mask.has_value()) return true;
    if (tag_id < 1 || tag_id > 64) return false;
    return ((*visible_tag_mask >> static_cast<unsigned>(tag_id - 1)) & 1ULL) !=
           0ULL;
  }

  std::optional<std::uint64_t> ResolveVisibleTagMask() const noexcept {
    if (!vision_visibility_.has_value() || !vision_visibility_->fresh()) {
      return std::nullopt;
    }
    const auto& vis = vision_visibility_->value();
    const auto* ids = vis.camera_id();
    const auto* masks = vis.visible_tag_mask();
    if (ids == nullptr || masks == nullptr) return std::nullopt;
    const std::uint32_t count = std::min<std::uint32_t>(
        vis.camera_count(), static_cast<std::uint32_t>(ids->size()));
    for (std::uint32_t i = 0; i < count; ++i) {
      if (ids->Get(i) == sim_camera_id_) {
        return masks->Get(i);
      }
    }
    return std::nullopt;
  }

  static gpu_apriltags::Mat3 RotationX(double a) noexcept {
    const double c = std::cos(a);
    const double s = std::sin(a);
    return {1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c};
  }
  static gpu_apriltags::Mat3 RotationY(double a) noexcept {
    const double c = std::cos(a);
    const double s = std::sin(a);
    return {c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c};
  }
  static gpu_apriltags::Mat3 RotationZ(double a) noexcept {
    const double c = std::cos(a);
    const double s = std::sin(a);
    return {c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0};
  }

  void LoadCamera() {
    auto number = [&](const char* key, double fallback) {
      return node_.param<double>(std::string("camera.") + key, fallback);
    };
    auto require = [&](bool valid, const char* key) {
      if (!valid) {
        throw std::invalid_argument(std::string(node_.name()) + ": invalid " +
                                    key);
      }
    };

    // Require explicit camera mount extrinsics: `camera.*` takes precedence
    // over `mount.*`; both are declared and validated if present.
    auto required_mount = [&](const char* leaf) -> double {
      const std::string cam_key = std::string("camera.") + leaf;
      const std::string mount_key = std::string("mount.") + leaf;
      const auto cam_val = FindDoubleParam(cam_key);
      const auto mount_val = FindDoubleParam(mount_key);
      if (cam_val.has_value()) {
        require(std::isfinite(*cam_val), cam_key.c_str());
      }
      if (mount_val.has_value()) {
        require(std::isfinite(*mount_val), mount_key.c_str());
      }
      if (cam_val.has_value()) return *cam_val;
      if (mount_val.has_value()) return *mount_val;
      throw std::invalid_argument(std::string(node_.name()) + ": missing " +
                                  cam_key + " (or " + mount_key + ")");
    };
    extrinsics_ = {
        required_mount("x_m"),       required_mount("y_m"),
        required_mount("z_m"),       required_mount("roll_rad"),
        required_mount("pitch_rad"), required_mount("yaw_rad"),
    };

    const int width = node_.param<int>("camera.width", 1280);
    const int height = node_.param<int>("camera.height", 720);
    const double fx = node_.param<double>("camera.fx");
    const double fy = node_.param<double>("camera.fy");
    const double cx = node_.param<double>("camera.cx");
    const double cy = node_.param<double>("camera.cy");
    const std::string dist_model =
        node_.param<std::string>("camera.distortion_model", "brown_conrady");
    const double k1 = number("k1", 0.0);
    const double k2 = number("k2", 0.0);
    const double k3 = number("k3", 0.0);
    const double k4 = number("k4", 0.0);
    const double p1 = number("p1", 0.0);
    const double p2 = number("p2", 0.0);

    max_range_m_ = number("max_range_m", 8.0);
    min_tag_px_ = number("min_tag_px", 12.0);
    facing_min_ = number("facing_min", 0.2);
    pixel_noise_std_ = number("pixel_noise_std", 0.0);
    sensor_noise_std_gray_ = number("sensor_noise_std_gray", 0.0);
    exposure_gain_std_ = number("exposure_gain_std", 0.0);
    exposure_ms_ = number("exposure_ms", 0.0);
    mount_angle_std_rad_ = number("mount_angle_std_rad", mount_angle_std_rad_);
    mount_translation_std_m_ =
        number("mount_translation_std_m", mount_translation_std_m_);
    const auto seed = node_.param<std::int64_t>("camera.rng_seed", 0);

    auto duration_ns = [&](const char* key) {
      const auto value = number(key, 0.0);
      const auto qualified_key = std::string("camera.") + key;
      require(std::isfinite(value) && value >= 0.0 && value < 1.0e6,
              qualified_key.c_str());
      return static_cast<std::uint64_t>(value * 1000.0);
    };
    latency_offset_ns_ = duration_ns("latency_offset_us");
    sim_timestamp_lag_ns_ = duration_ns("sim_timestamp_lag_us");
    readout_ns_ = duration_ns("readout_us");
    const auto timeout_us = number("frame_timeout_us", 500000.0);
    require(
        std::isfinite(timeout_us) && timeout_us > 0.0 && timeout_us <= 1.0e7,
        "camera.frame_timeout_us");
    frame_timeout_ns_ = static_cast<std::int64_t>(timeout_us * 1000.0);

    require(camera_id_ >= 0 && camera_id_ <= 31, "camera.id");
    require(width >= 160 && width <= 4096, "camera.width");
    require(height >= 120 && height <= 2160, "camera.height");
    require(std::isfinite(mount_angle_std_rad_) && mount_angle_std_rad_ >= 0.0,
            "camera.mount_angle_std_rad");
    require(std::isfinite(mount_translation_std_m_) &&
                mount_translation_std_m_ >= 0.0,
            "camera.mount_translation_std_m");
    require(std::isfinite(fx) && fx > 0.0, "camera.fx");
    require(std::isfinite(fy) && fy > 0.0, "camera.fy");
    require(std::isfinite(cx) && cx > 0.0 && cx < width, "camera.cx");
    require(std::isfinite(cy) && cy > 0.0 && cy < height, "camera.cy");
    require(dist_model == "brown_conrady" || dist_model == "pinhole" ||
                dist_model == "none" || dist_model == "kannala_brandt" ||
                dist_model == "fisheye",
            "camera.distortion_model");
    for (const auto& [key, value] : {
             std::pair{"camera.k1", k1},
             std::pair{"camera.k2", k2},
             std::pair{"camera.k3", k3},
             std::pair{"camera.k4", k4},
             std::pair{"camera.p1", p1},
             std::pair{"camera.p2", p2},
             std::pair{"camera.x_m", extrinsics_.x_m},
             std::pair{"camera.y_m", extrinsics_.y_m},
             std::pair{"camera.z_m", extrinsics_.z_m},
             std::pair{"camera.roll_rad", extrinsics_.roll_rad},
             std::pair{"camera.pitch_rad", extrinsics_.pitch_rad},
             std::pair{"camera.yaw_rad", extrinsics_.yaw_rad},
         }) {
      require(std::isfinite(value), key);
    }
    require(std::isfinite(max_range_m_) && max_range_m_ > 0.0,
            "camera.max_range_m");
    require(std::isfinite(min_tag_px_) && min_tag_px_ >= 0.0,
            "camera.min_tag_px");
    require(
        std::isfinite(facing_min_) && facing_min_ >= 0.0 && facing_min_ <= 1.0,
        "camera.facing_min");
    require(std::isfinite(pixel_noise_std_) && pixel_noise_std_ >= 0.0,
            "camera.pixel_noise_std");
    require(
        std::isfinite(sensor_noise_std_gray_) && sensor_noise_std_gray_ >= 0.0,
        "camera.sensor_noise_std_gray");
    require(std::isfinite(exposure_gain_std_) && exposure_gain_std_ >= 0.0,
            "camera.exposure_gain_std");
    require(std::isfinite(exposure_ms_) && exposure_ms_ >= 0.0 &&
                exposure_ms_ < 214748364.0,
            "camera.exposure_ms");
    require(seed >= 0, "camera.rng_seed");
    rng_seed_ = static_cast<std::uint64_t>(seed);

    if (dist_model == "kannala_brandt" || dist_model == "fisheye") {
      camera_model_ = gpu_apriltags::CameraModel::make_kannala_brandt(
          fx, fy, cx, cy, width, height, k1, k2, k3, k4);
    } else if (dist_model == "pinhole" || dist_model == "none" ||
               (k1 == 0.0 && k2 == 0.0 && k3 == 0.0 && p1 == 0.0 &&
                p2 == 0.0)) {
      camera_model_ = gpu_apriltags::CameraModel::make_pinhole(fx, fy, cx, cy,
                                                               width, height);
    } else {
      camera_model_ = gpu_apriltags::CameraModel::make_brown_conrady(
          fx, fy, cx, cy, width, height, k1, k2, p1, p2, k3);
    }

    std::string resolved_device = device_;
    if (resolved_device.starts_with(kRecordingDevicePrefix)) {
      const std::string raw_dir =
          resolved_device.substr(kRecordingDevicePrefix.size());
      const std::string resolved_dir = ResolvePathFromConfigOrRunfiles(
          raw_dir, node_.config_path(), /*want_directory=*/true);
      resolved_device = std::string(kRecordingDevicePrefix) + resolved_dir;
    }

    capture_config_.camera_id = static_cast<std::uint32_t>(camera_id_);
    capture_config_.name = std::string{node_.name()};
    capture_config_.device_path = resolved_device;
    capture_config_.stable_key = resolved_device;
    capture_config_.width = static_cast<std::uint32_t>(width);
    capture_config_.height = static_cast<std::uint32_t>(height);
    capture_config_.controls.exposure_ms = exposure_ms_;
    capture_config_.controls.gain = number("gain", 0.0);
    require(std::isfinite(capture_config_.controls.gain) &&
                capture_config_.controls.gain >= 0.0 &&
                capture_config_.controls.gain < 2147483647.0,
            "camera.gain");
    capture_config_.controls.auto_exposure =
        node_.param<bool>("camera.auto_exposure", exposure_ms_ == 0.0);
    capture_config_.controls.auto_gain = node_.param<bool>(
        "camera.auto_gain", capture_config_.controls.gain == 0.0);
    capture_config_.fps = node_.param<double>("camera.fps", 60.0);
    if (!std::isfinite(capture_config_.fps) || capture_config_.fps <= 0.0) {
      throw std::invalid_argument(std::string(node_.name()) +
                                  ": camera.fps must be finite and positive");
    }
    capture_config_.on_thread_start = [](std::string_view) {
      talos::process::ConfigureBackgroundThread();
    };

    T_robot_cam_believed_ = extrinsics_.ToRobotFromCamera();
    T_robot_cam_sim_ = T_robot_cam_believed_;

    // Always declare sim_mount_error_* keys so `--describe-only` accepts them
    // in shared configs, while only validating/applying them in simulation.
    constexpr std::array<const char*, 6> kMountErrKeys = {
        "sim_mount_error_x_m",       "sim_mount_error_y_m",
        "sim_mount_error_z_m",       "sim_mount_error_roll_rad",
        "sim_mount_error_pitch_rad", "sim_mount_error_yaw_rad"};
    std::array<double, 6> err{};
    for (std::size_t i = 0; i < err.size(); ++i) {
      err[i] = number(kMountErrKeys[i], 0.0);
      if (simulated_) {
        const std::string qualified = std::string("camera.") + kMountErrKeys[i];
        require(std::isfinite(err[i]), qualified.c_str());
      }
    }
    if (simulated_) {
      // Compose in the mount's NWU frame before the optical-axis mapping.
      constexpr gpu_apriltags::Mat3 kR_nwu_opt = {0.0, 0.0, 1.0,  -1.0, 0.0,
                                                  0.0, 0.0, -1.0, 0.0};
      gpu_apriltags::SE3 T_opt_to_nwu;
      T_opt_to_nwu.R = gpu_apriltags::mat3_transpose(kR_nwu_opt);
      gpu_apriltags::SE3 T_delta_nwu;
      T_delta_nwu.R = gpu_apriltags::mat3_mul(
          RotationZ(err[5]),
          gpu_apriltags::mat3_mul(RotationY(err[4]), RotationX(err[3])));
      T_delta_nwu.t = {err[0], err[1], err[2]};
      gpu_apriltags::SE3 T_nwu_to_opt;
      T_nwu_to_opt.R = kR_nwu_opt;
      T_robot_cam_sim_ = T_robot_cam_believed_.compose(T_opt_to_nwu)
                             .compose(T_delta_nwu)
                             .compose(T_nwu_to_opt);
    }
  }

  // Zero-allocation direct-projection simulator + FP64 Huber SE(3) LM solver.
  // Runs inline inside update() when rasterize = false; deterministic and
  // allocation-free once direct_obs_ is reserved at construction.
  Completed SimulateDirect(const SimPose6d& truth,
                           std::optional<std::uint64_t> visible_tag_mask) {
    Completed out{truth.sample_time_ns};
    out.success = true;
    out.timestamp_kind = vision::TimestampKind::kExposure;

    const auto T_field_robot_true = MakeFieldRobotPose6d(truth);
    const auto T_field_cam_true = T_field_robot_true.compose(T_robot_cam_sim_);
    const auto T_cam_field_true = T_field_cam_true.inverse();

    const double W = static_cast<double>(camera_model_.width);
    const double H = static_cast<double>(camera_model_.height);
    const double physical_max_range = std::max(15.0, max_range_m_);
    std::normal_distribution<double> px_noise(0.0, pixel_noise_std_);

    direct_obs_.clear();
    std::uint32_t range_rejected = 0;

    for (const auto& tag : layout_.tags) {
      if (!TagVisibleInMask(tag.id, visible_tag_mask)) continue;
      const auto T_cam_at = T_cam_field_true.compose(tag.T_field_tag_at);
      const double z = T_cam_at.t[2];
      const double range = gpu_apriltags::vec3_norm(T_cam_at.t);
      if (z <= 0.1 || range < 0.1 || range > physical_max_range) continue;

      const gpu_apriltags::Vec3 tag_z_in_cam = {T_cam_at.R[2], T_cam_at.R[5],
                                                T_cam_at.R[8]};
      const gpu_apriltags::Vec3 ray_dir =
          gpu_apriltags::vec3_scale(T_cam_at.t, 1.0 / range);
      const double facing = gpu_apriltags::vec3_dot(tag_z_in_cam, ray_dir);
      if (facing < facing_min_) continue;

      const auto obj_corners =
          gpu_apriltags::tag_object_corners(tag.tag_size_m);
      std::array<std::array<double, 2>, 4> corners_px{};
      bool all_in = true;
      for (int c = 0; c < 4; ++c) {
        const auto p_cam = T_cam_at.transform_point(obj_corners[c]);
        if (p_cam[2] <= 0.05) {
          all_in = false;
          break;
        }
        const auto pr = camera_model_.project(p_cam);
        if (!pr.valid || pr.u < 0.0 || pr.u >= W || pr.v < 0.0 || pr.v >= H) {
          all_in = false;
          break;
        }
        double u = pr.u;
        double v = pr.v;
        if (pixel_noise_std_ > 0.0) {
          u += px_noise(rng_);
          v += px_noise(rng_);
        }
        corners_px[c] = {u, v};
      }
      if (!all_in) continue;

      double max_edge = 0.0;
      for (int c = 0; c < 4; ++c) {
        const int nxt = (c + 1) % 4;
        max_edge = std::max(max_edge,
                            std::hypot(corners_px[nxt][0] - corners_px[c][0],
                                       corners_px[nxt][1] - corners_px[c][1]));
      }
      if (max_edge < min_tag_px_) continue;

      if (range > max_range_m_) {
        ++range_rejected;
        continue;
      }
      direct_obs_.push_back(DirectTagObs{&tag, corners_px, range});
    }

    out.rejected_range = range_rejected;
    out.visible = static_cast<std::uint32_t>(direct_obs_.size());
    if (direct_obs_.empty()) return out;

    // Seed from camera optical pose composed with the believed mount so any
    // sim_mount_error_* produces the exact physical observation bias.
    gpu_apriltags::SE3 T =
        T_field_cam_true.compose(T_robot_cam_believed_.inverse());
    const auto T_cam_robot = T_robot_cam_believed_.inverse();

    const double inv_px_var = 1.0 / (pixel_std_px_ * pixel_std_px_);
    const double inv_z_var = 1.0 / (floor_z_std_m_ * floor_z_std_m_);
    const double inv_tilt_var =
        1.0 / (floor_tilt_std_rad_ * floor_tilt_std_rad_);

    const bool apply_floor_prior = (direct_obs_.size() == 1);
    auto evaluate_cost = [&](const gpu_apriltags::SE3& cand,
                             double* reproj_rms_out) -> double {
      const auto T_cam_field = T_cam_robot.compose(cand.inverse());
      double cost = 0.0;
      double sum_sq_px = 0.0;
      int corner_count = 0;
      for (const auto& obs : direct_obs_) {
        const auto obj = gpu_apriltags::tag_object_corners(obs.tag->tag_size_m);
        for (int c = 0; c < 4; ++c) {
          const auto p_f = obs.tag->T_field_tag_at.transform_point(obj[c]);
          const auto p_c = T_cam_field.transform_point(p_f);
          const auto pr = camera_model_.project(p_c);
          if (!pr.valid) return std::numeric_limits<double>::infinity();
          const double ru = pr.u - obs.corners_px[c][0];
          const double rv = pr.v - obs.corners_px[c][1];
          const double r2 = ru * ru + rv * rv;
          sum_sq_px += r2;
          ++corner_count;
          const double r = std::sqrt(r2);
          if (r <= huber_delta_px_) {
            cost += 0.5 * r2 * inv_px_var;
          } else {
            cost += huber_delta_px_ * (r - 0.5 * huber_delta_px_) * inv_px_var;
          }
        }
      }
      if (apply_floor_prior) {
        const double rz = cand.t[2];
        const double rtx = cand.R[2];
        const double rty = cand.R[5];
        cost += 0.5 *
                (rz * rz * inv_z_var + (rtx * rtx + rty * rty) * inv_tilt_var);
      }
      if (reproj_rms_out) {
        *reproj_rms_out =
            corner_count > 0 ? std::sqrt(sum_sq_px / corner_count) : 1e9;
      }
      return cost;
    };

    double current_rms = 0.0;
    double current_cost = evaluate_cost(T, &current_rms);
    if (!std::isfinite(current_cost)) return out;

    double lambda = 1e-4;
    gpu_apriltags::Mat6 H_final = gpu_apriltags::mat6_zero();

    for (int iter = 0; iter < 15; ++iter) {
      gpu_apriltags::Mat6 H = gpu_apriltags::mat6_zero();
      gpu_apriltags::Vec6 g = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

      const auto R_cf = gpu_apriltags::mat3_mul(
          T_cam_robot.R, gpu_apriltags::mat3_transpose(T.R));
      const auto T_cam_field = T_cam_robot.compose(T.inverse());

      bool proj_ok = true;
      for (const auto& obs : direct_obs_) {
        const auto obj = gpu_apriltags::tag_object_corners(obs.tag->tag_size_m);
        for (int c = 0; c < 4; ++c) {
          const auto p_f = obs.tag->T_field_tag_at.transform_point(obj[c]);
          const auto p_c = T_cam_field.transform_point(p_f);
          const auto pj = camera_model_.project_with_jacobian(p_c);
          if (!pj.valid) {
            proj_ok = false;
            break;
          }
          const double ru = pj.u - obs.corners_px[c][0];
          const double rv = pj.v - obs.corners_px[c][1];
          const double r = std::hypot(ru, rv);
          const double w =
              (r > huber_delta_px_ ? (huber_delta_px_ / r) : 1.0) * inv_px_var;

          const gpu_apriltags::Vec3 q = gpu_apriltags::vec3_sub(p_f, T.t);
          const gpu_apriltags::Mat3 R_cf_skew_q =
              gpu_apriltags::mat3_mul(R_cf, gpu_apriltags::skew(q));

          // 2x6 Jacobian J = J_proj * [-R_cf, R_cf * skew(q)]
          std::array<double, 6> ju{};
          std::array<double, 6> jv{};
          for (int k = 0; k < 3; ++k) {
            ju[k] = -(pj.jacobian[0] * R_cf[0 * 3 + k] +
                      pj.jacobian[1] * R_cf[1 * 3 + k] +
                      pj.jacobian[2] * R_cf[2 * 3 + k]);
            jv[k] = -(pj.jacobian[3] * R_cf[0 * 3 + k] +
                      pj.jacobian[4] * R_cf[1 * 3 + k] +
                      pj.jacobian[5] * R_cf[2 * 3 + k]);
            ju[3 + k] = pj.jacobian[0] * R_cf_skew_q[0 * 3 + k] +
                        pj.jacobian[1] * R_cf_skew_q[1 * 3 + k] +
                        pj.jacobian[2] * R_cf_skew_q[2 * 3 + k];
            jv[3 + k] = pj.jacobian[3] * R_cf_skew_q[0 * 3 + k] +
                        pj.jacobian[4] * R_cf_skew_q[1 * 3 + k] +
                        pj.jacobian[5] * R_cf_skew_q[2 * 3 + k];
          }
          for (int a = 0; a < 6; ++a) {
            g[a] += w * (ju[a] * ru + jv[a] * rv);
            for (int b = a; b < 6; ++b) {
              const double v = w * (ju[a] * ju[b] + jv[a] * jv[b]);
              H[a * 6 + b] += v;
              if (a != b) H[b * 6 + a] += v;
            }
          }
        }
        if (!proj_ok) break;
      }
      if (!proj_ok) return out;

      // Floor prior (single-tag only, matching VisionPipeline::ProcessFrame):
      // z ~ 0, R[:,2] ~ [0, 0, 1].
      if (apply_floor_prior) {
        H[2 * 6 + 2] += inv_z_var;
        g[2] += inv_z_var * T.t[2];

        const double uz0 = T.R[2];
        const double uz1 = T.R[5];
        const double uz2 = T.R[8];
        const std::array<double, 6> jtx = {0.0, 0.0, 0.0, 0.0, uz2, -uz1};
        const std::array<double, 6> jty = {0.0, 0.0, 0.0, -uz2, 0.0, uz0};
        for (int a = 3; a < 6; ++a) {
          g[a] += inv_tilt_var * (jtx[a] * uz0 + jty[a] * uz1);
          for (int b = a; b < 6; ++b) {
            const double v = inv_tilt_var * (jtx[a] * jtx[b] + jty[a] * jty[b]);
            H[a * 6 + b] += v;
            if (a != b) H[b * 6 + a] += v;
          }
        }
      }
      H_final = H;

      gpu_apriltags::Mat6 H_damped = H;
      for (int i = 0; i < 6; ++i) {
        H_damped[i * 6 + i] += lambda * std::max(H[i * 6 + i], 1e-6);
      }
      gpu_apriltags::Vec6 neg_g{};
      for (int i = 0; i < 6; ++i) neg_g[i] = -g[i];
      gpu_apriltags::Vec6 step{};
      if (!gpu_apriltags::cholesky_solve_6x6(H_damped, neg_g, step)) {
        lambda *= 10.0;
        if (lambda > 1e8) break;
        continue;
      }
      const double step_norm =
          std::sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2] +
                    step[3] * step[3] + step[4] * step[4] + step[5] * step[5]);
      if (!std::isfinite(step_norm)) break;

      gpu_apriltags::SE3 cand = T;
      cand.t[0] += step[0];
      cand.t[1] += step[1];
      cand.t[2] += step[2];
      cand.R = gpu_apriltags::project_to_so3(gpu_apriltags::mat3_mul(
          gpu_apriltags::exp_so3({step[3], step[4], step[5]}), T.R));

      double cand_rms = 0.0;
      const double cand_cost = evaluate_cost(cand, &cand_rms);
      if (std::isfinite(cand_cost) && cand_cost <= current_cost + 1e-12) {
        T = cand;
        current_cost = cand_cost;
        current_rms = cand_rms;
        lambda = std::max(lambda * 0.3, 1e-9);
        if (step_norm < 1e-9) break;
      } else {
        lambda = std::min(lambda * 10.0, 1e8);
      }
    }

    if (!std::isfinite(current_rms) || current_rms > kDefaultMaxReprojErrorPx) {
      return out;
    }

    const double x = T.t[0];
    const double y = T.t[1];
    const double z = T.t[2];
    const double yaw = std::atan2(T.R[3], T.R[0]);
    const double cos_tilt = std::clamp(T.R[8], -1.0, 1.0);
    const double tilt_rad = std::acos(cos_tilt);
    const bool out_of_bounds =
        layout_.length_m > 0.0 && layout_.width_m > 0.0 &&
        (x < 0.0 || y < 0.0 || x > layout_.length_m || y > layout_.width_m);
    const bool failed_sanity_gates =
        pipeline_cfg_.enable_pose_sanity_gates &&
        ((pipeline_cfg_.max_robot_z_m > 0.0 &&
          std::abs(z - pipeline_cfg_.floor_z_m) >
              pipeline_cfg_.max_robot_z_m) ||
         (pipeline_cfg_.max_robot_tilt_rad > 0.0 &&
          tilt_rad > pipeline_cfg_.max_robot_tilt_rad));
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
        !std::isfinite(yaw) || !std::isfinite(tilt_rad) || out_of_bounds ||
        failed_sanity_gates) {
      return out;
    }

    const auto cov = gpu_apriltags::invert_fim_6x6(H_final);
    double mean_range = 0.0;
    for (const auto& obs : direct_obs_) mean_range += obs.range_m;
    mean_range /= static_cast<double>(direct_obs_.size());

    const double mount_xy_var =
        mount_translation_std_m_ * mount_translation_std_m_ +
        (mean_range * mount_angle_std_rad_) *
            (mean_range * mount_angle_std_rad_);
    const double mount_yaw_var = mount_angle_std_rad_ * mount_angle_std_rad_;

    const double x_std = std::max(
        min_xy_std_m_, std::sqrt(std::max(0.0, cov[0 * 6 + 0]) + mount_xy_var));
    const double y_std = std::max(
        min_xy_std_m_, std::sqrt(std::max(0.0, cov[1 * 6 + 1]) + mount_xy_var));
    const double yaw_std =
        std::max(min_yaw_std_rad_,
                 std::sqrt(std::max(0.0, cov[5 * 6 + 5]) + mount_yaw_var));
    if (!std::isfinite(x_std) || !(x_std > 0.0) || !std::isfinite(y_std) ||
        !(y_std > 0.0) || !std::isfinite(yaw_std) || !(yaw_std > 0.0)) {
      return out;
    }

    out.observation = geometry::PoseObservation{
        truth.sample_time_ns,
        geometry::Pose2d{x, y, yaw},
        x_std,
        y_std,
        yaw_std,
        static_cast<std::uint32_t>(direct_obs_.size()),
        true};
    return out;
  }

  Completed Process(const vision::Frame& frame) {
    EnsurePipeline();
    const auto size_rejected_before = pipeline_->frame_size_rejected_count();
    vision::FrameResult res;
    {
      struct CaptureGuard {
        std::uint64_t prev;
        explicit CaptureGuard(std::uint64_t cur)
            : prev(t_current_detect_capture_ns) {
          t_current_detect_capture_ns = cur;
        }
        ~CaptureGuard() { t_current_detect_capture_ns = prev; }
      } guard(static_cast<std::uint64_t>(
          std::max<std::int64_t>(0, frame.capture_time_ns())));
      res = pipeline_->ProcessFrame(frame);
    }

    const auto capture_ns = static_cast<std::uint64_t>(
        std::max<std::int64_t>(0, frame.capture_time_ns()));
    if (pipeline_->frame_size_rejected_count() > size_rejected_before) {
      Completed dropped{capture_ns};
      dropped.timestamp_kind = frame.metadata().timestamp_kind;
      return dropped;
    }

    Completed out{capture_ns};
    out.success = res.success;
    out.timestamp_kind = frame.metadata().timestamp_kind;

    std::uint32_t visible = 0;
    std::uint32_t range_rejected = 0;
    for (const auto& t : res.tags) {
      if (t.valid) {
        ++visible;
      } else if (t.reject_reason == "range") {
        ++range_rejected;
      }
    }
    out.visible = visible;
    out.rejected_range = range_rejected;

    const auto& p = res.pose;
    const bool in_bounds =
        !(layout_.length_m > 0.0 && layout_.width_m > 0.0) ||
        (p.pose_2d.x_m >= 0.0 && p.pose_2d.y_m >= 0.0 &&
         p.pose_2d.x_m <= layout_.length_m && p.pose_2d.y_m <= layout_.width_m);
    const bool pose_ok =
        res.success && p.valid && std::isfinite(p.pose_2d.x_m) &&
        std::isfinite(p.pose_2d.y_m) && std::isfinite(p.pose_2d.yaw_rad) &&
        std::isfinite(p.reproj_rms_px) &&
        p.reproj_rms_px <= kDefaultMaxReprojErrorPx &&
        std::isfinite(p.x_std_m) && p.x_std_m > 0.0 &&
        std::isfinite(p.y_std_m) && p.y_std_m > 0.0 &&
        std::isfinite(p.yaw_std_rad) && p.yaw_std_rad > 0.0 && in_bounds;
    if (pose_ok) {
      out.observation = geometry::PoseObservation{
          capture_ns,
          geometry::Pose2d{p.pose_2d.x_m, p.pose_2d.y_m, p.pose_2d.yaw_rad},
          p.x_std_m,
          p.y_std_m,
          p.yaw_std_rad,
          p.tag_count,
          true};
    }
    return out;
  }

  // Worker-only raster simulation.
  Completed SimulateRaster(const SimPose6d& truth,
                           std::optional<std::uint64_t> visible_tag_mask,
                           std::uint64_t sequence) {
    const auto T_field_robot_true = MakeFieldRobotPose6d(truth);
    // Shift T_field_robot so T_sim_robot * extrinsics_.ToRobotFromCamera()
    // equals T_field_robot_true * T_robot_cam_sim_.
    const auto T_sim_robot = T_field_robot_true.compose(T_robot_cam_sim_)
                                 .compose(T_robot_cam_believed_.inverse());

    vision::SyntheticRenderOptions opts;
    opts.noise_sigma = sensor_noise_std_gray_;
    opts.rng_seed = rng_();
    opts.min_range_m = 0.1;
    opts.max_range_m = std::max(15.0, max_range_m_);
    opts.min_facing_cos = facing_min_;
    // Allow grazing tags to render and let the detector/pipeline filter them.
    opts.min_tag_edge_px = 4.0;
    opts.visible_tag_mask = visible_tag_mask;

    vision::RenderFieldTagsGray8(layout_, camera_model_, extrinsics_,
                                 T_sim_robot, pixels_, opts);
    if (exposure_gain_std_ > 0.0) {
      std::normal_distribution<double> gain_dist(1.0, exposure_gain_std_);
      const double g = std::clamp(gain_dist(rng_), 0.5, 1.5);
      for (std::uint8_t& px : pixels_) {
        px = static_cast<std::uint8_t>(
            std::clamp(std::lround(static_cast<double>(px) * g), 0L, 255L));
      }
    }

    vision::FrameMetadata meta;
    meta.camera_id = static_cast<std::uint32_t>(camera_id_);
    meta.session_id = 1;
    meta.sequence_number = sequence;
    meta.capture_time_ns = static_cast<std::int64_t>(truth.sample_time_ns);
    meta.raw_timestamp_ns = meta.capture_time_ns;
    meta.width = static_cast<std::uint32_t>(camera_model_.width);
    meta.height = static_cast<std::uint32_t>(camera_model_.height);
    meta.stride = meta.width;
    meta.format = vision::PixelFormat::kGray8;
    meta.timestamp_kind = vision::TimestampKind::kExposure;

    const auto frame =
        vision::Frame::Borrowed(meta, pixels_.data(), pixels_.size());
    return Process(frame);
  }

  void AdmitSimCapture(const Completed& capture, std::uint64_t now_ns) {
    RecordProcessed(capture.capture_ns);
    rejected_range_ += capture.rejected_range;
    if (sim_pending_.empty()) {
      PublishObservation(capture, now_ns);
      return;
    }
    if (sim_pending_count_ == sim_pending_.size()) {
      sim_pending_head_ = (sim_pending_head_ + 1) % sim_pending_.size();
      --sim_pending_count_;
      --processed_;
      ++dropped_;
    }
    sim_pending_[(sim_pending_head_ + sim_pending_count_) %
                 sim_pending_.size()] = capture;
    ++sim_pending_count_;
  }

  void PostSimRequest(const SimPose6d& truth,
                      std::optional<std::uint64_t> visible_tag_mask) {
    const auto post_seq = sim_next_post_seq_++;
    sim_request_slots_[sim_write_slot_] = SimRequest{
        truth, visible_tag_mask, sim_epoch_, captured_ + 1, post_seq};
    const auto next = static_cast<std::uint8_t>(
        (sim_write_slot_ << kSimSlotShift) | kSimReadyBit);
    const auto prev = sim_ready_.exchange(next, std::memory_order_seq_cst);
    sim_write_slot_ = prev >> kSimSlotShift;
    if ((prev & kSimReadyBit) != 0) ++dropped_;
    sim_posted_seq_.store(post_seq, std::memory_order_release);
    sim_wake_seq_.fetch_add(1, std::memory_order_seq_cst);
    sim_wake_seq_.notify_one();
  }

  void PushFinished(const Finished& result) {
    if (finished_count_ == finished_.size()) {
      if (finished_[finished_head_].frame) {
        if (simulated_) {
          ++finished_overflow_;
        } else {
          mailbox_.CountDropped(1);
        }
      }
      finished_head_ = (finished_head_ + 1) % finished_.size();
      --finished_count_;
    }
    finished_[(finished_head_ + finished_count_) % finished_.size()] = result;
    ++finished_count_;
  }

  std::size_t TakeFinished() {
    const auto count = finished_count_;
    for (std::size_t i = 0; i < count; ++i) {
      collected_[i] = finished_[(finished_head_ + i) % finished_.size()];
    }
    finished_head_ = (finished_head_ + count) % finished_.size();
    finished_count_ = 0;
    return count;
  }

  void CollectSimResults(std::uint64_t now_ns) {
    std::size_t collected = 0;
    {
      std::unique_lock lock(mutex_, std::try_to_lock);
      if (!lock.owns_lock()) return;
      collected = TakeFinished();
      dropped_ += std::exchange(finished_overflow_, 0);
    }
    for (std::size_t i = 0; i < collected; ++i) {
      const auto& result = collected_[i];
      const auto capture_ns = result.completed.capture_ns;
      if (result.epoch != sim_epoch_ ||
          (capture_ns <= now_ns &&
           now_ns - capture_ns >
               static_cast<std::uint64_t>(frame_timeout_ns_))) {
        ++dropped_;
        continue;
      }
      AdmitSimCapture(result.completed, now_ns);
    }
  }

  void SimWork() {
    while (true) {
      if (stopping_.load(std::memory_order_seq_cst)) break;
      const auto seen_wake = sim_wake_seq_.load(std::memory_order_seq_cst);
      const auto prev = sim_ready_.exchange(
          static_cast<std::uint8_t>(sim_read_slot_ << kSimSlotShift),
          std::memory_order_seq_cst);
      sim_read_slot_ = prev >> kSimSlotShift;
      if ((prev & kSimReadyBit) == 0) {
        if (stopping_.load(std::memory_order_seq_cst)) break;
        sim_wake_seq_.wait(seen_wake, std::memory_order_seq_cst);
        continue;
      }
      const SimRequest request = sim_request_slots_[sim_read_slot_];
      Completed result;
      try {
        result = SimulateRaster(request.truth, request.visible_tag_mask,
                                request.sequence);
      } catch (const std::exception&) {
        result = Completed{request.truth.sample_time_ns};
      }
      {
        std::lock_guard lock(mutex_);
        PushFinished(Finished{result, request.epoch, true});
        sim_completed_seq_ = request.post_seq;
      }
      sim_idle_.notify_all();
    }
    sim_idle_.notify_all();
  }

  void RecordProcessed(std::uint64_t capture_ns) {
    if (period_samples_ == 0) first_capture_ns_ = capture_ns;
    ++period_samples_;
    ++processed_;
    frame_period_us_ =
        period_samples_ > 1 && capture_ns >= first_capture_ns_
            ? (capture_ns - first_capture_ns_) / (period_samples_ - 1) / 1000
            : 0;
  }

  void DrainSimPending(std::uint64_t now_ns) {
    while (sim_pending_count_ > 0) {
      const auto& capture = sim_pending_[sim_pending_head_];
      const auto delivery_ns =
          CorrectCaptureTimestamp(capture.capture_ns, 0, sim_timestamp_lag_ns_);
      if (delivery_ns && *delivery_ns > now_ns) break;
      PublishObservation(capture, now_ns);
      sim_pending_head_ = (sim_pending_head_ + 1) % sim_pending_.size();
      --sim_pending_count_;
    }
  }

  void PublishObservation(const Completed& completed, std::uint64_t now_ns) {
    const auto stamp =
        simulated_
            ? CorrectCaptureTimestamp(completed.capture_ns, latency_offset_ns_,
                                      sim_timestamp_lag_ns_)
            : vision::CaptureMidpoint(
                  completed.capture_ns, completed.timestamp_kind,
                  controls_applied_.load(std::memory_order_relaxed) &&
                          !capture_config_.controls.auto_exposure
                      ? static_cast<std::uint64_t>(
                            capture_config_.controls.exposure_ms * 1e6)
                      : 0,
                  readout_ns_, latency_offset_ns_);
    const bool timestamp_valid = stamp && *stamp <= now_ns;
    const std::uint64_t age_ns = timestamp_valid ? now_ns - *stamp : 0;
    const bool stale = !simulated_ && timestamp_valid &&
                       age_ns > static_cast<std::uint64_t>(frame_timeout_ns_);
    if (stale) ++stale_timestamp_count_;
    stale_stamps_ = stale;
    const auto& observation = completed.observation;
    last_latency_us_ = age_ns / 1000;
    visible_ = completed.visible;
    healthy_ = completed.success;
    state_.send(geometry::PoseObservation{
        stamp.value_or(0), observation.pose(), observation.x_std_m(),
        observation.y_std_m(), observation.yaw_std_rad(),
        observation.tag_count(),
        observation.valid() && timestamp_valid && !stale});
  }

  void ReportConnection(vision::ConnectionState state,
                        std::string_view reason) {
    std::lock_guard lock(connection_mutex_);
    if (logged_connection_ == state) return;
    logged_connection_ = state;
    const auto name = vision::ConnectionStateToString(state);
    std::fprintf(stderr, "%.*s: camera %.*s%s%.*s\n",
                 static_cast<int>(node_.name().size()), node_.name().data(),
                 static_cast<int>(name.size()), name.data(),
                 reason.empty() ? "" : ": ", static_cast<int>(reason.size()),
                 reason.data());
  }

  void CollectSourceDrops() {
    if (!source_) return;
    const auto dropped = source_->dropped_frames();
    if (dropped > source_drops_seen_) {
      mailbox_.CountDropped(dropped - source_drops_seen_);
      source_drops_seen_ = dropped;
    }
  }

  std::uint64_t CollectPipelineDrops() {
    if (!pipeline_) return 0;
    const auto rejected = pipeline_->frame_size_rejected_count();
    if (rejected <= pipeline_size_drops_seen_) return 0;
    const auto delta = rejected - pipeline_size_drops_seen_;
    pipeline_size_drops_seen_ = rejected;
    mailbox_.CountDropped(delta);
    return delta;
  }

  void OnSourceConnected(std::int64_t serviced_ns, bool& opened_once) {
    source_connected_seen_ = true;
    connected_.store(true, std::memory_order_release);
    const bool applied = source_->controls_applied();
    controls_applied_.store(applied, std::memory_order_relaxed);
    if (!applied) {
      control_failures_.fetch_add(1, std::memory_order_relaxed);
    }
    ReportConnection(vision::ConnectionState::kConnected, "");
    if (opened_once) {
      reconnects_.fetch_add(1, std::memory_order_relaxed);
    }
    opened_once = true;
    {
      std::lock_guard lock(mutex_);
      if (awaiting_first_frame_.load(std::memory_order_acquire)) {
        last_received_ns_.store(serviced_ns, std::memory_order_release);
      }
    }
  }

  bool OpenCamera(std::int64_t serviced_ns) {
    if (!CanLiveCapture()) return false;
    manual_recorded_source_ = nullptr;
    source_connected_seen_ = false;
    source_ = source_factory_(capture_config_);
    source_drops_seen_ = 0;
    if (!source_) {
      ReportConnection(vision::ConnectionState::kError,
                       "no capture source on this platform");
      return false;
    }
    mailbox_.Reserve(static_cast<std::size_t>(capture_config_.width) *
                     capture_config_.height);
    awaiting_first_frame_.store(true, std::memory_order_release);
    last_received_ns_.store(serviced_ns, std::memory_order_release);
    source_->SetConnectionCallback(
        [this](vision::ConnectionState state, std::string_view reason) {
          source_reports_.fetch_add(1, std::memory_order_relaxed);
          ReportConnection(state, reason);
          connection_event_seq_.fetch_add(1, std::memory_order_seq_cst);
          live_wake_seq_.fetch_add(1, std::memory_order_seq_cst);
          live_wake_seq_.notify_one();
        });
    source_->SetFrameCallback([this](const vision::Frame& frame) {
      if (stopping_.load(std::memory_order_acquire)) return;
      mailbox_.Publish(frame);
      {
        std::lock_guard lock(mutex_);
        ++received_;
        last_received_ns_.store(worker_now_ns_.load(std::memory_order_acquire),
                                std::memory_order_release);
        awaiting_first_frame_.store(false, std::memory_order_release);
      }
      live_wake_seq_.fetch_add(1, std::memory_order_seq_cst);
      live_wake_seq_.notify_one();
    });
    open_reports_ = source_reports_.load(std::memory_order_relaxed);
    // Start() may connect asynchronously (e.g. V4L2CameraSource::Start()
    // spawns RunLoop() and leaves IsConnected() false until VIDIOC_STREAMON).
    const bool started = source_->Start() && source_->IsRunning();
    if (!started) {
      controls_applied_.store(false, std::memory_order_relaxed);
      if (source_reports_.load(std::memory_order_relaxed) == open_reports_) {
        ReportConnection(vision::ConnectionState::kError,
                         "capture did not start");
      }
      return false;
    }
    connect_started_ns_ = serviced_ns;
    return true;
  }

  void Work() {
    std::int64_t serviced_ns = -1;
    std::uint32_t serviced_conn_seq = 0;
    std::int64_t retry_at_ns = 0;
    std::int64_t retry_delay_ns = kFirstRetryNs;
    bool opened_once = false;
    while (!stopping_.load(std::memory_order_seq_cst)) {
      const std::uint32_t seen_wake =
          live_wake_seq_.load(std::memory_order_seq_cst);
      const bool has_ready = mailbox_.HasReady();
      const std::int64_t now_cur =
          worker_now_ns_.load(std::memory_order_seq_cst);
      const std::uint32_t conn_seq =
          connection_event_seq_.load(std::memory_order_seq_cst);
      if (stopping_.load(std::memory_order_seq_cst)) break;
      if (!has_ready && now_cur == serviced_ns &&
          conn_seq == serviced_conn_seq) {
        {
          std::lock_guard lock(mutex_);
          live_busy_ = false;
          live_serviced_ns_ = serviced_ns;
          live_serviced_conn_seq_ = serviced_conn_seq;
        }
        live_idle_.notify_all();
        if (stopping_.load(std::memory_order_seq_cst)) break;
        if (!mailbox_.HasReady() &&
            worker_now_ns_.load(std::memory_order_seq_cst) == serviced_ns &&
            connection_event_seq_.load(std::memory_order_seq_cst) ==
                serviced_conn_seq) {
          live_wake_seq_.wait(seen_wake, std::memory_order_seq_cst);
        }
        continue;
      }
      {
        std::lock_guard lock(mutex_);
        live_busy_ = true;
      }
      serviced_ns = now_cur;
      serviced_conn_seq = conn_seq;
      if (serviced_ns < 0) continue;

      if (manual_recorded_source_ != nullptr &&
          manual_recorded_source_->IsRunning()) {
        manual_recorded_source_->DeliverUntil(serviced_ns);
      }

      // Async-connecting sources (such as V4L2CameraSource) run while
      // IsConnected() transitions to true on their own capture thread. Give
      // them a bounded connect window instead of tearing them down on Start().
      bool connect_timed_out = false;
      if (source_ && !source_connected_seen_) {
        if (source_->IsRunning()) {
          if (source_->IsConnected()) {
            OnSourceConnected(serviced_ns, opened_once);
          } else {
            const std::int64_t connect_limit_ns =
                std::max(frame_timeout_ns_, kFirstFrameTimeoutNs);
            if (serviced_ns >= connect_started_ns_ &&
                serviced_ns - connect_started_ns_ >= connect_limit_ns) {
              connect_timed_out = true;
              stalls_.fetch_add(1, std::memory_order_relaxed);
              ReportConnection(vision::ConnectionState::kError,
                               "camera did not connect within timeout");
              source_->Stop();
            } else {
              continue;
            }
          }
        }
      }

      const vision::Frame* frame = mailbox_.TakeNewest();
      CollectSourceDrops();
      std::int64_t last_received = 0;
      bool awaiting_first_frame = true;
      {
        std::lock_guard lock(mutex_);
        last_received = last_received_ns_.load(std::memory_order_acquire);
        awaiting_first_frame =
            awaiting_first_frame_.load(std::memory_order_acquire);
      }
      const std::int64_t silence_limit_ns =
          awaiting_first_frame
              ? std::max(frame_timeout_ns_, kFirstFrameTimeoutNs)
              : frame_timeout_ns_;
      const bool stalled = source_ &&
                           connected_.load(std::memory_order_acquire) &&
                           serviced_ns >= last_received &&
                           serviced_ns - last_received >= silence_limit_ns;
      if (stalled) {
        stalls_.fetch_add(1, std::memory_order_relaxed);
        ReportConnection(vision::ConnectionState::kDisconnected,
                         "no frame within camera.frame_timeout_us");
        source_->Stop();
      }
      if (!source_ || !source_->IsRunning() || !source_->IsConnected()) {
        const bool was_connected =
            connected_.exchange(false, std::memory_order_acq_rel);
        const bool had_source = static_cast<bool>(source_);
        if (source_) {
          if (was_connected) {
            ReportConnection(vision::ConnectionState::kDisconnected,
                             "capture stopped");
          } else if (!connect_timed_out &&
                     source_reports_.load(std::memory_order_relaxed) ==
                         open_reports_) {
            ReportConnection(vision::ConnectionState::kError,
                             "capture stopped before connecting");
          }
          source_->Stop();
          CollectSourceDrops();
          manual_recorded_source_ = nullptr;
          source_.reset();
          source_connected_seen_ = false;
        }
        mailbox_.DiscardReady();
        if (frame != nullptr) {
          mailbox_.CountDropped(1);
          frame = nullptr;
        }
        if (was_connected || had_source) {
          std::lock_guard lock(mutex_);
          PushFinished(Finished{
              Completed{static_cast<std::uint64_t>(serviced_ns)}, 0, false});
        }
        if (serviced_ns < retry_at_ns) continue;
        bool started = false;
        try {
          started = OpenCamera(serviced_ns);
        } catch (const std::exception& error) {
          ReportConnection(vision::ConnectionState::kError, error.what());
          started = false;
        }
        retry_at_ns = serviced_ns + retry_delay_ns;
        retry_delay_ns = std::min(retry_delay_ns * 2, kMaxRetryNs);
        if (started) {
          if (source_->IsConnected()) {
            OnSourceConnected(serviced_ns, opened_once);
          }
        } else {
          if (source_) {
            source_->Stop();
            manual_recorded_source_ = nullptr;
            source_.reset();
          }
          source_connected_seen_ = false;
          std::lock_guard lock(mutex_);
          PushFinished(Finished{
              Completed{static_cast<std::uint64_t>(serviced_ns)}, 0, false});
        }
        continue;
      }
      if (frame == nullptr) continue;
      Completed result;
      try {
        result = Process(*frame);
      } catch (const std::exception&) {
        result = Completed{static_cast<std::uint64_t>(
            std::max<std::int64_t>(0, frame->capture_time_ns()))};
      }
      const bool size_rejected = CollectPipelineDrops() > 0;
      if (!size_rejected) {
        retry_delay_ns = kFirstRetryNs;
        retry_at_ns = serviced_ns + retry_delay_ns;
      }
      {
        std::lock_guard lock(mutex_);
        PushFinished(Finished{result, 0, !size_rejected});
      }
    }
    connected_.store(false, std::memory_order_release);
    if (source_) {
      source_->Stop();
      manual_recorded_source_ = nullptr;
      source_.reset();
    }
    source_connected_seen_ = false;
    {
      std::lock_guard lock(mutex_);
      live_busy_ = false;
    }
    live_idle_.notify_all();
  }

  talos::Node& node_;
  std::uint32_t sim_camera_id_{0};
  bool has_custom_source_factory_{false};
  bool simulated_{false};
  bool rasterize_{false};
  double tag_size_{0.1651};
  int camera_id_{0};
  std::string device_;
  std::optional<talos::Subscription<geometry::OdometrySample>> truth_;
  std::optional<talos::Subscription<sim::ChassisPose>> chassis_truth_;
  std::optional<talos::Subscription<sim::VisionVisibility>> vision_visibility_;
  bool truth_outage_{false};
  std::optional<std::uint64_t> first_sim_capture_ns_;
  std::uint64_t last_sim_capture_ns_{0};
  long double next_sim_capture_frame_{1};
  std::uint64_t latency_offset_ns_{0};
  std::uint64_t sim_timestamp_lag_ns_{0};
  std::vector<Completed> sim_pending_;
  std::size_t sim_pending_head_{0};
  std::size_t sim_pending_count_{0};
  talos::Publisher<geometry::PoseObservation> state_;
  talos::Publisher<vision::VisionStatus> status_;

  vision::FieldLayout layout_;
  gpu_apriltags::CameraModel camera_model_;
  vision::CameraExtrinsics extrinsics_;
  gpu_apriltags::SE3 T_robot_cam_believed_;
  gpu_apriltags::SE3 T_robot_cam_sim_;
  vision::CameraSourceConfig capture_config_;
  vision::PipelineConfig pipeline_cfg_;
  std::shared_ptr<vision::DetectorBackend> injected_backend_;
  std::unique_ptr<vision::VisionPipeline> pipeline_;
  std::atomic<bool> pipeline_initialized_{false};

  double max_range_m_{8.0};
  double min_tag_px_{12.0};
  double facing_min_{0.2};
  double pixel_noise_std_{0.0};
  double sensor_noise_std_gray_{0.0};
  double exposure_gain_std_{0.0};
  double exposure_ms_{0.0};
  std::uint64_t rng_seed_{0};

  double pixel_std_px_{0.33};
  double floor_z_std_m_{0.05};
  double floor_tilt_std_rad_{0.05};
  double huber_delta_px_{2.0};
  double min_xy_std_m_{kDefaultMinXyStdM};
  double min_yaw_std_rad_{kDefaultMinYawStdRad};
  double mount_angle_std_rad_{0.0175};
  double mount_translation_std_m_{0.01};

  std::mt19937_64 rng_;
  std::vector<std::uint8_t> pixels_;
  std::vector<DirectTagObs> direct_obs_;

  std::unique_ptr<vision::CameraSource> source_;
  RecordedCameraSource* manual_recorded_source_{nullptr};
  SourceFactory source_factory_;
  bool source_connected_seen_{false};
  std::int64_t connect_started_ns_{0};
  std::uint64_t open_reports_{0};
  std::uint64_t readout_ns_{0};
  std::int64_t frame_timeout_ns_{500'000'000LL};
  std::atomic<std::int64_t> last_received_ns_{0};
  std::atomic<bool> awaiting_first_frame_{true};
  std::atomic<std::uint64_t> reconnects_{0};
  std::atomic<std::uint64_t> stalls_{0};
  std::atomic<std::uint64_t> control_failures_{0};
  std::atomic<bool> controls_applied_{true};
  std::thread worker_;
  std::mutex mutex_;
  vision::FrameMailbox mailbox_;
  std::uint64_t source_drops_seen_{0};
  std::uint64_t pipeline_size_drops_seen_{0};
  std::atomic<std::uint64_t> source_reports_{0};
  std::atomic<std::uint32_t> connection_event_seq_{0};
  std::mutex connection_mutex_;
  std::optional<vision::ConnectionState> logged_connection_;
  std::vector<Finished> finished_;
  std::size_t finished_head_{0};
  std::size_t finished_count_{0};
  std::vector<Finished> collected_;
  bool healthy_{false};
  bool stale_stamps_{false};
  std::atomic<bool> stopping_{false};
  std::atomic<bool> connected_{false};
  std::atomic<std::int64_t> worker_now_ns_{-1};
  std::atomic<std::uint32_t> live_wake_seq_{0};
  std::int64_t live_serviced_ns_{-1};
  std::uint32_t live_serviced_conn_seq_{0};
  bool live_busy_{false};
  std::condition_variable live_idle_;

  static constexpr std::uint8_t kSimReadyBit = 1u;
  static constexpr std::uint8_t kSimSlotShift = 1u;
  std::array<SimRequest, 3> sim_request_slots_{};
  std::uint8_t sim_write_slot_{0};
  std::uint8_t sim_read_slot_{1};
  std::atomic<std::uint8_t> sim_ready_{
      static_cast<std::uint8_t>(2u << kSimSlotShift)};
  std::atomic<std::uint32_t> sim_wake_seq_{0};
  std::uint64_t sim_next_post_seq_{1};
  std::atomic<std::uint64_t> sim_posted_seq_{0};
  std::uint64_t sim_completed_seq_{0};
  std::condition_variable sim_idle_;
  std::uint64_t finished_overflow_{0};
  std::uint64_t sim_epoch_{0};
  std::uint64_t sim_truth_outage_count_{0};
  std::uint64_t stale_timestamp_count_{0};
  std::uint64_t received_{0};
  std::uint64_t captured_{0};
  std::uint64_t processed_{0};
  std::uint64_t dropped_{0};
  std::uint64_t rejected_range_{0};
  std::uint64_t first_capture_ns_{0};
  std::uint64_t period_samples_{0};
  std::uint64_t frame_period_us_{0};
  std::uint64_t last_latency_us_{0};
  std::uint32_t visible_{0};
};

CameraNode::CameraNode(talos::Node& node,
                       std::optional<vision::FieldLayout> layout_override,
                       SourceFactory source_factory,
                       std::shared_ptr<vision::DetectorBackend> backend)
    : impl_(std::make_unique<Impl>(node, std::move(layout_override),
                                   std::move(source_factory),
                                   std::move(backend))) {}

CameraNode::~CameraNode() = default;

bool CameraNode::CanCapture(bool simulated, std::string_view device) noexcept {
  return !simulated && !device.empty();
}

std::optional<std::uint64_t> CameraNode::CorrectCaptureTimestamp(
    std::uint64_t capture_ns, std::uint64_t offset_ns,
    std::uint64_t lag_ns) noexcept {
  if (capture_ns > std::numeric_limits<std::uint64_t>::max() - lag_ns) {
    return std::nullopt;
  }
  const auto stamped_ns = capture_ns + lag_ns;
  if (stamped_ns < offset_ns) return std::nullopt;
  return stamped_ns - offset_ns;
}

std::uint64_t CameraNode::CurrentDetectFrameCaptureNs() noexcept {
  return t_current_detect_capture_ns;
}

bool CameraNode::pipeline_initialized() const noexcept {
  return impl_->pipeline_initialized_.load(std::memory_order_acquire);
}

const vision::PipelineConfig& CameraNode::pipeline_config() const noexcept {
  return impl_->pipeline_cfg_;
}

const vision::CameraSourceConfig& CameraNode::capture_config() const noexcept {
  return impl_->capture_config_;
}

std::uint64_t CameraNode::latency_offset_ns() const noexcept {
  return impl_->latency_offset_ns_;
}

std::uint64_t CameraNode::sim_timestamp_lag_ns() const noexcept {
  return impl_->sim_timestamp_lag_ns_;
}

bool CameraNode::rasterize() const noexcept { return impl_->rasterize_; }

bool CameraNode::simulated() const noexcept { return impl_->simulated_; }

bool CameraNode::WaitForSimWorker(std::chrono::milliseconds timeout) {
  return impl_->WaitForSimWorker(timeout);
}

bool CameraNode::WaitForLiveWorker(std::chrono::milliseconds timeout) {
  return impl_->WaitForLiveWorker(timeout);
}

void CameraNode::update() { impl_->Update(); }

}  // namespace talos_vision
