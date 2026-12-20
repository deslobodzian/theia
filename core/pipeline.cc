#include "core/detector.hpp"

#include <algorithm>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <thread>
#include <unordered_set>
#include <utility>

#include "core/backends/apriltag_stage.hpp"
#include "core/backends/color_blob_stage.hpp"
#include "core/backends/gpu_apriltag_backend.hpp"
#include "core/backends/ml_depth_stage.hpp"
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
      stage->Configure(spec.config.is_object() ? spec.config
                                               : nlohmann::json::object());
      return stage;
    });
    factories.emplace("ml_depth", [](const PipelineStageSpec& spec)
                                      -> std::shared_ptr<PipelineStage> {
      auto stage = std::make_shared<MlDepthStage>(
          spec.id.empty() ? "ml_depth" : spec.id);
      stage->Configure(spec.config.is_object() ? spec.config
                                               : nlohmann::json::object());
      return stage;
    });
  }
};

StageRegistry& GetStageRegistry() {
  static StageRegistry* reg = new StageRegistry();
  return *reg;
}

float SafeJsonFloat(float v) noexcept {
  return std::isfinite(v) ? v : 0.0f;
}

double SafeJsonDouble(double v) noexcept {
  return std::isfinite(v) ? v : 0.0;
}

// Rolling EMA smoothing factor and bounds for per-stage actual_fps telemetry.
constexpr double kStageFpsEmaAlpha = 0.25;
constexpr double kMinStageInterCompletionNs = 1000.0;  // 1 us floor
constexpr double kMaxReportedStageFps = 1000.0;

double UpdateStageFpsEma(int64_t completion_ns, int64_t* last_completion_ns,
                         double* ema_fps) noexcept {
  if (!last_completion_ns || !ema_fps) return 0.0;
  if (*last_completion_ns > 0 && completion_ns > *last_completion_ns) {
    const double dt_ns = std::max(
        kMinStageInterCompletionNs,
        static_cast<double>(completion_ns - *last_completion_ns));
    const double inst_fps = std::clamp(
        static_cast<double>(kNsPerS) / dt_ns, 0.0, kMaxReportedStageFps);
    *ema_fps = (*ema_fps <= 0.0)
                   ? inst_fps
                   : ((1.0 - kStageFpsEmaAlpha) * (*ema_fps) +
                      kStageFpsEmaAlpha * inst_fps);
  }
  *last_completion_ns = completion_ns;
  return *ema_fps;
}

struct StageRunOutcome {
  FrameResult result;
  StageExecutionTelemetry telemetry;
  bool threw{false};
  bool fatal_error{false};
  bool is_apriltag{false};
  std::string apriltag_backend_name;
};

void InitializeStageFrameResult(const PipelineConfig& cfg, const Frame& frame,
                                int64_t effective_capture_ns, bool calibrated,
                                FrameResult* out) {
  out->camera_id = cfg.camera_id;
  out->camera_name = cfg.camera_name;
  out->sequence_number = frame.sequence_number();
  out->capture_time_ns = effective_capture_ns;
  out->width = frame.width();
  out->height = frame.height();
  out->backend_name = "none";
  out->pose.timestamp_ns = effective_capture_ns;
  out->pose_trust = "invalid";
  out->calibrated_for_resolution = calibrated;
  out->success = true;
}

StageRunOutcome ExecuteStageIsolated(const std::shared_ptr<PipelineStage>& stage,
                                     const std::string& stage_id,
                                     const std::string& kind,
                                     const std::string& execution_mode,
                                     const StageContext& ctx,
                                     const PipelineConfig& cfg) {
  StageRunOutcome outcome;
  InitializeStageFrameResult(cfg, ctx.frame, ctx.effective_capture_ns,
                             ctx.calibrated, &outcome.result);
  outcome.telemetry.stage_id = stage_id;
  outcome.telemetry.kind = kind;
  outcome.telemetry.execution_mode = execution_mode;
  outcome.telemetry.source_sequence_number = ctx.frame.sequence_number();
  outcome.telemetry.source_capture_time_ns = ctx.effective_capture_ns;

  const int64_t t0 = steady_now_ns();
  std::string stage_err;
  try {
    stage->Process(ctx, outcome.result);
    if (auto at = std::dynamic_pointer_cast<AprilTagStage>(stage)) {
      outcome.is_apriltag = true;
      outcome.apriltag_backend_name = at->ActiveBackendName();
    }
    stage_err = stage->last_error();
  } catch (const std::exception& e) {
    outcome.threw = true;
    outcome.fatal_error = true;
    outcome.result.success = false;
    outcome.result.pose.valid = false;
    outcome.result.pose_trust = "invalid";
    outcome.result.error_message =
        "pipeline stage '" + stage_id + "' threw: " + e.what();
  } catch (...) {
    outcome.threw = true;
    outcome.fatal_error = true;
    outcome.result.success = false;
    outcome.result.pose.valid = false;
    outcome.result.pose_trust = "invalid";
    outcome.result.error_message =
        "pipeline stage '" + stage_id + "' threw unknown exception";
  }
  const int64_t t1 = steady_now_ns();
  outcome.telemetry.process_us =
      static_cast<double>(std::max<int64_t>(0, t1 - t0)) /
      static_cast<double>(kNsPerUs);

  if (!outcome.result.success && !outcome.result.error_message.empty()) {
    outcome.fatal_error = true;
  }

  if (outcome.is_apriltag || kind == "apriltag") {
    outcome.telemetry.output_count =
        static_cast<uint32_t>(outcome.result.tags.size());
  } else if (kind == "ml_depth") {
    outcome.telemetry.output_count =
        (outcome.result.depth.has_value() && outcome.result.depth->valid) ? 1u
                                                                          : 0u;
  } else {
    outcome.telemetry.output_count = static_cast<uint32_t>(
        outcome.result.objects.size() + outcome.result.tags.size() +
        ((outcome.result.depth.has_value() && outcome.result.depth->valid) ? 1u
                                                                           : 0u));
  }

  if (outcome.threw || !outcome.result.success) {
    outcome.telemetry.success = false;
    outcome.telemetry.error = !outcome.result.error_message.empty()
                                  ? outcome.result.error_message
                                  : stage_err;
  } else if (!stage_err.empty() && !outcome.is_apriltag) {
    outcome.telemetry.success = false;
    outcome.telemetry.error = stage_err;
  } else {
    outcome.telemetry.success = true;
    outcome.telemetry.error = outcome.result.error_message;
  }
  return outcome;
}

bool ValidateStageSpecPolicy(const PipelineStageSpec& spec,
                             std::string* error) {
  if (!IsValidStageExecutionMode(spec.execution_mode)) {
    if (error) {
      *error = "pipeline stage execution_mode must be 'sync' or 'async'";
    }
    return false;
  }
  if (!IsValidStageMaxResultAgeMs(spec.max_result_age_ms)) {
    if (error) {
      *error = "pipeline stage max_result_age_ms must be in [" +
               std::to_string(static_cast<int>(kMinStageMaxResultAgeMs)) +
               ", " +
               std::to_string(static_cast<int>(kMaxStageMaxResultAgeMs)) + "]";
    }
    return false;
  }
  if (!IsValidStageTargetFps(spec.target_fps)) {
    if (error) {
      *error = "pipeline stage target_fps must be in [" +
               std::to_string(static_cast<int>(kMinStageTargetFps)) + ", " +
               std::to_string(static_cast<int>(kMaxStageTargetFps)) + "]";
    }
    return false;
  }
  return true;
}

bool IsCachedOutputStale(int64_t effective_capture_ns, int64_t now_ns,
                         int64_t source_capture_ns, int64_t completed_at_ns,
                         double max_result_age_ms) noexcept {
  const int64_t max_age_ns = static_cast<int64_t>(
      std::llround(max_result_age_ms * static_cast<double>(kNsPerMs)));
  if (effective_capture_ns > 0 && source_capture_ns > 0) {
    if (std::abs(effective_capture_ns - source_capture_ns) > max_age_ns) {
      return true;
    }
  }
  if (completed_at_ns > 0 && now_ns - completed_at_ns > max_age_ns) {
    return true;
  }
  return false;
}

}  // namespace

// Persistent per-stage rate-limit, rolling actual_fps EMA, and cached sync
// output state shared across ProcessFrame() snapshots of a StageSlot.
struct VisionPipeline::StageRuntimeState {
  bool ShouldDispatch(int64_t stamp_ns, double target_fps) noexcept {
    if (!std::isfinite(target_fps) || target_fps <= 0.0) return true;
    const double clamped_fps = std::clamp(
        target_fps, kMinPositiveStageTargetFps, kMaxStageTargetFps);
    const int64_t min_interval_ns = std::max<int64_t>(
        1, static_cast<int64_t>(
               std::llround(static_cast<double>(kNsPerS) / clamped_fps)));
    std::lock_guard lock(mu_);
    if (!has_dispatched_ || stamp_ns < last_dispatch_ns_ ||
        (stamp_ns - last_dispatch_ns_) >= min_interval_ns) {
      has_dispatched_ = true;
      last_dispatch_ns_ = stamp_ns;
      return true;
    }
    return false;
  }

  double RecordCompletion(int64_t completion_ns) noexcept {
    std::lock_guard lock(mu_);
    return UpdateStageFpsEma(completion_ns, &last_completion_ns_,
                             &actual_fps_ema_);
  }

  void StoreCachedSyncOutcome(const StageRunOutcome& outcome,
                              int64_t completed_at_ns) {
    std::lock_guard lock(mu_);
    cached_sync_outcome_ = outcome;
    cached_sync_completed_ns_ = completed_at_ns;
  }

  bool LoadCachedSyncOutcome(StageRunOutcome* out,
                             int64_t* completed_at_ns_out) const {
    std::lock_guard lock(mu_);
    if (!cached_sync_outcome_.has_value()) return false;
    if (out) *out = *cached_sync_outcome_;
    if (completed_at_ns_out) *completed_at_ns_out = cached_sync_completed_ns_;
    return true;
  }

 private:
  mutable std::mutex mu_;
  bool has_dispatched_{false};
  int64_t last_dispatch_ns_{0};
  int64_t last_completion_ns_{0};
  double actual_fps_ema_{0.0};
  std::optional<StageRunOutcome> cached_sync_outcome_;
  int64_t cached_sync_completed_ns_{0};
};

// Persistent worker thread pool used only when >= 2 sync stages run concurrently
// in ProcessFrame(). Task 0 runs on the caller thread; tasks 1..K-1 run on
// lazily spawned workers and join before ProcessFrame() returns.
class VisionPipeline::SyncStagePool {
 public:
  explicit SyncStagePool(ThreadInitHook on_thread_start)
      : on_thread_start_(std::move(on_thread_start)) {}

  ~SyncStagePool() { Stop(); }

  SyncStagePool(const SyncStagePool&) = delete;
  SyncStagePool& operator=(const SyncStagePool&) = delete;

  void Stop() {
    std::vector<std::thread> to_join;
    {
      std::lock_guard lock(mu_);
      if (stopped_) return;
      stopped_ = true;
      to_join = std::move(workers_);
    }
    work_cv_.notify_all();
    for (auto& t : to_join) {
      if (t.joinable()) t.join();
    }
  }

  void RunBatch(size_t count, const std::function<void(size_t)>& fn) {
    if (count == 0) return;
    if (count == 1) {
      fn(0);
      return;
    }
    const size_t bg_tasks = count - 1;
    const size_t desired_workers =
        std::min<size_t>(bg_tasks, kMaxPipelineStages - 1);
    {
      std::lock_guard lock(mu_);
      if (stopped_) {
        for (size_t i = 0; i < count; ++i) fn(i);
        return;
      }
      while (workers_.size() < desired_workers) {
        const size_t worker_idx = workers_.size();
        workers_.emplace_back(
            [this, worker_idx]() { WorkerLoop(worker_idx); });
      }
      current_fn_ = &fn;
      next_task_ = 1;
      task_end_ = count;
      remaining_ = bg_tasks;
    }
    work_cv_.notify_all();

    // Always wait until every dispatched worker finishes reading `current_fn_`
    // before `fn` leaves scope (even if task 0 throws or Stop() is called).
    struct BatchJoinGuard {
      SyncStagePool* pool;
      ~BatchJoinGuard() {
        std::unique_lock lock(pool->mu_);
        pool->done_cv_.wait(lock, [this]() { return pool->remaining_ == 0; });
        pool->current_fn_ = nullptr;
        pool->next_task_ = 0;
        pool->task_end_ = 0;
      }
    } join_guard{this};

    // Run task 0 on caller thread while workers execute tasks 1..count-1.
    fn(0);
  }

 private:
  void WorkerLoop(size_t worker_idx) {
    if (on_thread_start_) {
      on_thread_start_("vision-sync-" + std::to_string(worker_idx));
    }
    while (true) {
      size_t task_idx = 0;
      const std::function<void(size_t)>* fn_ptr = nullptr;
      {
        std::unique_lock lock(mu_);
        work_cv_.wait(lock, [this]() {
          return stopped_ || next_task_ < task_end_;
        });
        if (next_task_ < task_end_) {
          task_idx = next_task_++;
          fn_ptr = current_fn_;
        } else if (stopped_) {
          break;
        }
      }

      if (fn_ptr) {
        try {
          (*fn_ptr)(task_idx);
        } catch (...) {
          // Swallow so `remaining_` is always decremented and RunBatch never
          // deadlocks even if a caller functor throws unexpectedly.
        }
      }

      bool batch_done = false;
      {
        std::lock_guard lock(mu_);
        if (remaining_ > 0) {
          --remaining_;
          batch_done = (remaining_ == 0);
        }
      }
      if (batch_done) {
        done_cv_.notify_one();
      }
    }
  }

  ThreadInitHook on_thread_start_;
  std::mutex mu_;
  std::condition_variable work_cv_;
  std::condition_variable done_cv_;
  std::vector<std::thread> workers_;
  const std::function<void(size_t)>* current_fn_{nullptr};
  size_t next_task_{0};
  size_t task_end_{0};
  size_t remaining_{0};
  bool stopped_{false};
};

// Non-blocking 1-slot newest-wins background lane for execution_mode == "async"
// stages. Holds a zero-copy Frame share (copy-on-write safe with FrameMailbox)
// and publishes timestamped StageRunOutcomes without ever blocking ProcessFrame.
struct VisionPipeline::AsyncStageLane {
  struct Job {
    Frame frame;
    int64_t effective_capture_ns{0};
    bool calibrated{false};
    std::shared_ptr<const PipelineConfig> cfg;
    std::optional<gpu_apriltags::ImuPrior> imu_prior;
    std::optional<gpu_apriltags::RollingShutterMotion> rolling_shutter;
  };

  struct CompletedOutput {
    StageRunOutcome outcome;
    int64_t completed_at_ns{0};
  };

  AsyncStageLane(std::shared_ptr<PipelineStage> stage, std::string stage_id,
                 std::string kind, ThreadInitHook on_thread_start)
      : stage_(std::move(stage)),
        stage_id_(std::move(stage_id)),
        kind_(std::move(kind)),
        on_thread_start_(std::move(on_thread_start)) {
    worker_ = std::thread([this]() { WorkerLoop(); });
  }

  ~AsyncStageLane() { Stop(); }

  AsyncStageLane(const AsyncStageLane&) = delete;
  AsyncStageLane& operator=(const AsyncStageLane&) = delete;

  void Stop() {
    std::lock_guard stop_lock(stop_mu_);
    std::thread to_join;
    {
      std::lock_guard lock(mu_);
      stop_ = true;
      pending_job_.reset();
      to_join = std::move(worker_);
    }
    cv_.notify_all();
    if (to_join.joinable()) {
      to_join.join();
    }
  }

  void Submit(Job job) {
    {
      std::lock_guard lock(mu_);
      if (stop_) return;
      pending_job_ = std::move(job);
    }
    cv_.notify_one();
  }

  std::optional<CompletedOutput> LatestOutput() const {
    std::lock_guard lock(mu_);
    return latest_output_;
  }

 private:
  void WorkerLoop() {
    if (on_thread_start_) {
      on_thread_start_("vision-async-" + stage_id_);
    }
    AlignedByteBuffer worker_gray_scratch;
    while (true) {
      Job job;
      {
        std::unique_lock lock(mu_);
        cv_.wait(lock, [this]() { return stop_ || pending_job_.has_value(); });
        if (stop_) break;
        job = std::move(*pending_job_);
        pending_job_.reset();
      }
      if (!job.cfg || !job.frame.holds_image()) continue;

      const uint8_t* gray = nullptr;
      uint32_t gray_stride = 0;
      size_t gray_backing_bytes = 0u;
      if (kind_ != "ml_object" && kind_ != "ml_depth") {
        gray = job.frame.AsGray8(worker_gray_scratch);
        gray_stride = (job.frame.format() == PixelFormat::kGray8 &&
                       job.frame.stride() == job.frame.width())
                          ? job.frame.stride()
                          : job.frame.width();
        if (gray != nullptr) {
          gray_backing_bytes = (gray == job.frame.data())
                                   ? job.frame.backing_bytes()
                                   : worker_gray_scratch.capacity();
        }
      }

      StageContext ctx{
          .frame = job.frame,
          .gray8 = gray,
          .gray_stride = gray_stride,
          .gray_backing_bytes = gray_backing_bytes,
          .camera_model = job.cfg->camera_model,
          .extrinsics = job.cfg->extrinsics,
          .layout = job.cfg->layout,
          .imu_prior = job.imu_prior ? &(*job.imu_prior) : nullptr,
          .rolling_shutter =
              job.rolling_shutter ? &(*job.rolling_shutter) : nullptr,
          .calibrated = job.calibrated,
          .calibration_reproj_error_px = job.cfg->calibration_reproj_error_px,
          .effective_capture_ns = job.effective_capture_ns,
          .pipeline_config = job.cfg.get(),
      };

      CompletedOutput completed;
      completed.outcome = ExecuteStageIsolated(
          stage_, stage_id_, kind_, "async", ctx, *job.cfg);
      completed.completed_at_ns = steady_now_ns();

      std::lock_guard lock(mu_);
      if (!stop_) {
        completed.outcome.telemetry.actual_fps = UpdateStageFpsEma(
            completed.completed_at_ns, &last_completion_ns_, &actual_fps_ema_);
        latest_output_ = std::move(completed);
      }
    }
  }

  const std::shared_ptr<PipelineStage> stage_;
  const std::string stage_id_;
  const std::string kind_;
  const ThreadInitHook on_thread_start_;
  std::mutex stop_mu_;
  mutable std::mutex mu_;
  std::condition_variable cv_;
  std::thread worker_;
  bool stop_{false};
  int64_t last_completion_ns_{0};
  double actual_fps_ema_{0.0};
  std::optional<Job> pending_job_;
  std::optional<CompletedOutput> latest_output_;
};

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
  if (!ValidateStageSpecPolicy(spec, error)) {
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
      {"execution_mode", execution_mode.empty() ? "sync" : execution_mode},
      {"max_result_age_ms", max_result_age_ms},
      {"target_fps", target_fps},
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
      {"max_single_tag_ambiguity", max_single_tag_ambiguity},
      {"high_ambiguity_warning_threshold", high_ambiguity_warning_threshold},
      {"reject_single_tag_poses", reject_single_tag_poses},
      {"single_tag_trust_scale", single_tag_trust_scale},
      {"max_tag_range_m", max_tag_range_m},
      {"max_reproj_error_px", max_reproj_error_px},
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
    const int64_t raw = j["cpu_threads"].get<int64_t>();
    next.cpu_threads = static_cast<int>(std::clamp<int64_t>(
        raw, static_cast<int64_t>(kMinCpuThreads),
        static_cast<int64_t>(kMaxCpuThreads)));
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
    const int64_t raw = j["max_hamming"].get<int64_t>();
    next.max_hamming = static_cast<int>(std::clamp<int64_t>(
        raw, static_cast<int64_t>(kMinHamming),
        static_cast<int64_t>(kMaxHamming)));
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
  auto parse_bounded_double = [&](const char* key, double min_val,
                                  double max_val, double* dst) {
    if (!j.contains(key)) return;
    if (!j[key].is_number()) {
      throw std::invalid_argument(std::string("detector.") + key +
                                  " must be a number");
    }
    const double v = j[key].get<double>();
    if (!std::isfinite(v)) {
      throw std::invalid_argument(std::string("detector.") + key +
                                  " must be finite");
    }
    if (v < min_val || v > max_val) {
      throw std::invalid_argument(std::string("detector.") + key +
                                  " must be in [" + std::to_string(min_val) +
                                  ", " + std::to_string(max_val) + "]");
    }
    *dst = v;
  };
  parse_bounded_double("max_single_tag_ambiguity", kMinSingleTagAmbiguity,
                       kMaxSingleTagAmbiguity, &next.max_single_tag_ambiguity);
  parse_bounded_double("high_ambiguity_warning_threshold",
                       kMinHighAmbiguityWarningThreshold,
                       kMaxHighAmbiguityWarningThreshold,
                       &next.high_ambiguity_warning_threshold);
  if (j.contains("reject_single_tag_poses")) {
    if (!j["reject_single_tag_poses"].is_boolean()) {
      throw std::invalid_argument(
          "detector.reject_single_tag_poses must be boolean");
    }
    next.reject_single_tag_poses = j["reject_single_tag_poses"].get<bool>();
  }
  parse_bounded_double("single_tag_trust_scale", kMinSingleTagTrustScale,
                       kMaxSingleTagTrustScale, &next.single_tag_trust_scale);
  parse_bounded_double("max_tag_range_m", kMinMaxTagRangeM, kMaxMaxTagRangeM,
                       &next.max_tag_range_m);
  parse_bounded_double("max_reproj_error_px", kMinMaxReprojErrorPx,
                       kMaxMaxReprojErrorPx, &next.max_reproj_error_px);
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

  nlohmann::json depth_json = nullptr;
  if (depth.has_value() && depth->valid) {
    depth_json = {
        {"valid", depth->valid},
        {"stage_id", depth->stage_id},
        {"runtime", depth->runtime},
        {"source_sequence", depth->source_sequence_number},
        {"source_capture_ns", depth->source_capture_time_ns},
        {"infer_time_us", SafeJsonDouble(depth->infer_time_us)},
        {"width", depth->width},
        {"height", depth->height},
        {"unit", depth->unit},
        {"min_value", SafeJsonFloat(depth->min_value)},
        {"max_value", SafeJsonFloat(depth->max_value)},
        {"center_value", SafeJsonFloat(depth->center_value)},
        {"p10_value", SafeJsonFloat(depth->p10_value)},
        {"p50_value", SafeJsonFloat(depth->p50_value)},
        {"p90_value", SafeJsonFloat(depth->p90_value)},
        {"valid_roi",
         {SafeJsonDouble(depth->valid_roi_x),
          SafeJsonDouble(depth->valid_roi_y),
          SafeJsonDouble(depth->valid_roi_w),
          SafeJsonDouble(depth->valid_roi_h)}},
        {"preview_width", depth->preview_width},
        {"preview_height", depth->preview_height},
        {"preview_grid", depth->preview_grid},
    };
  }

  nlohmann::json stage_results_arr = nlohmann::json::array();
  for (const auto& sr : stage_results) {
    stage_results_arr.push_back({
        {"stage_id", sr.stage_id},
        {"kind", sr.kind},
        {"execution_mode", sr.execution_mode},
        {"success", sr.success},
        {"error", sr.error},
        {"process_us", SafeJsonDouble(sr.process_us)},
        {"actual_fps", SafeJsonDouble(sr.actual_fps)},
        {"source_sequence", sr.source_sequence_number},
        {"source_capture_ns", sr.source_capture_time_ns},
        {"output_count", sr.output_count},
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
      {"depth", std::move(depth_json)},
      {"stage_results", std::move(stage_results_arr)},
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
      injected_backend_(std::move(custom_backend)),
      sync_pool_(std::make_unique<SyncStagePool>(config_.on_thread_start)) {
  if (config_.calibrated && config_.enforce_calibrated_size &&
      (config_.camera_model.width <= 0 || config_.camera_model.height <= 0)) {
    throw std::invalid_argument(
        "VisionPipeline: camera_model image_width and image_height must be "
        "positive when enforce_calibrated_size is true");
  }
  std::lock_guard lock(config_mu_);
  InitializeStagesLocked(config_, injected_backend_);
}

VisionPipeline::~VisionPipeline() {
  std::vector<StageSlot> old_slots;
  {
    std::lock_guard lock(config_mu_);
    old_slots = std::move(stage_slots_);
    stage_slots_.clear();
  }
  StopAsyncLanes(old_slots);
  if (sync_pool_) {
    sync_pool_->Stop();
  }
}

void VisionPipeline::StopAsyncLanes(std::vector<StageSlot>& slots) {
  for (auto& slot : slots) {
    if (slot.async_lane) {
      slot.async_lane->Stop();
    }
  }
}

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
  stage_slots_.clear();
  active_backend_name_ = "none";
  bool passed_custom_backend = false;

  struct BuiltEntry {
    std::shared_ptr<PipelineStage> stage;
    PipelineStageSpec spec;
  };
  std::vector<BuiltEntry> built;
  built.reserve(cfg.pipeline_stages.size());

  for (const auto& spec : cfg.pipeline_stages) {
    std::string policy_err;
    if (!ValidateStageSpecPolicy(spec, &policy_err)) {
      throw std::invalid_argument(policy_err);
    }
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
    built.push_back(BuiltEntry{.stage = std::move(stage), .spec = spec});
  }

  for (auto& item : built) {
    if (active_backend_name_ == "none") {
      if (auto at = std::dynamic_pointer_cast<AprilTagStage>(item.stage)) {
        active_backend_name_ = at->ActiveBackendName();
      }
    }
    StageSlot slot;
    slot.stage_id =
        item.spec.id.empty() ? item.stage->id() : item.spec.id;
    slot.kind = item.spec.kind.empty() ? item.stage->kind() : item.spec.kind;
    slot.execution_mode = item.spec.execution_mode;
    slot.max_result_age_ms = item.spec.max_result_age_ms;
    slot.target_fps = item.spec.target_fps;
    slot.stage = std::move(item.stage);
    slot.runtime_state = std::make_shared<StageRuntimeState>();
    if (slot.execution_mode == "async") {
      slot.async_lane = std::make_shared<AsyncStageLane>(
          slot.stage, slot.stage_id, slot.kind, cfg.on_thread_start);
    }
    stage_slots_.push_back(std::move(slot));
  }
}

void VisionPipeline::AddCustomDetector(std::string name,
                                       CustomDetectorHook hook) {
  std::lock_guard lock(config_mu_);
  custom_detectors_.emplace_back(std::move(name), std::move(hook));
}

void VisionPipeline::SetStages(
    std::vector<std::shared_ptr<PipelineStage>> stages) {
  std::vector<StageSlot> next_slots;
  std::vector<PipelineStageSpec> specs;
  std::string backend_name = "none";
  next_slots.reserve(stages.size());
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
        .execution_mode = "sync",
        .max_result_age_ms = kDefaultStageMaxResultAgeMs,
        .target_fps = kDefaultStageTargetFps,
        .config = nlohmann::json::object(),
    });
    StageSlot slot;
    slot.stage_id = s->id();
    slot.kind = s->kind();
    slot.execution_mode = "sync";
    slot.max_result_age_ms = kDefaultStageMaxResultAgeMs;
    slot.target_fps = kDefaultStageTargetFps;
    slot.stage = std::move(s);
    slot.runtime_state = std::make_shared<StageRuntimeState>();
    next_slots.push_back(std::move(slot));
  }

  std::vector<StageSlot> old_slots;
  {
    std::lock_guard lock(config_mu_);
    old_slots = std::move(stage_slots_);
    stage_slots_ = std::move(next_slots);
    config_.pipeline_stages = std::move(specs);
    active_backend_name_ = std::move(backend_name);
  }
  StopAsyncLanes(old_slots);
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
  uint64_t snapshot_det_ver = 0;
  {
    std::lock_guard lock(config_mu_);
    local_factories = stage_factories_;
    det = config_.detector;
    cam_model = config_.camera_model;
    thread_hook = config_.on_thread_start;
    custom_backend = injected_backend_;
    snapshot_det_ver = detector_settings_version_;
  }

  // Pass 1: validate every spec and build lightweight/custom stages before
  // constructing any heavy AprilTag detector backend so refused configurations
  // never construct and discard a detector.
  std::vector<std::shared_ptr<PipelineStage>> built(specs.size());
  std::vector<size_t> apriltag_indices;
  apriltag_indices.reserve(specs.size());
  std::unordered_set<std::string> seen_stage_ids;

  for (size_t i = 0; i < specs.size(); ++i) {
    const auto& spec = specs[i];
    if (spec.kind.empty()) {
      if (error) *error = "pipeline stage kind must not be empty";
      return false;
    }
    const std::string eff_id = spec.id.empty() ? spec.kind : spec.id;
    if (!seen_stage_ids.insert(eff_id).second) {
      if (error) *error = "duplicate pipeline stage id: " + eff_id;
      return false;
    }
    if (!ValidateStageSpecPolicy(spec, error)) {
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
        if (error) {
          *error = "stage factory returned null for kind: " + spec.kind;
        }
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

  // Pass 3: construct StageSlots and spawn async lanes only after all stages
  // succeeded so failed reconfigurations never spawn/leak worker threads.
  std::vector<StageSlot> next_slots;
  next_slots.reserve(specs.size());
  std::string next_backend_name = "none";
  for (size_t i = 0; i < specs.size(); ++i) {
    if (!built[i]) continue;
    const auto& spec = specs[i];
    if (next_backend_name == "none") {
      if (auto at = std::dynamic_pointer_cast<AprilTagStage>(built[i])) {
        next_backend_name = at->ActiveBackendName();
      }
    }
    StageSlot slot;
    slot.stage_id = spec.id.empty() ? built[i]->id() : spec.id;
    slot.kind = spec.kind.empty() ? built[i]->kind() : spec.kind;
    slot.execution_mode = spec.execution_mode;
    slot.max_result_age_ms = spec.max_result_age_ms;
    slot.target_fps = spec.target_fps;
    slot.stage = std::move(built[i]);
    slot.runtime_state = std::make_shared<StageRuntimeState>();
    if (slot.execution_mode == "async") {
      slot.async_lane = std::make_shared<AsyncStageLane>(
          slot.stage, slot.stage_id, slot.kind, thread_hook);
    }
    next_slots.push_back(std::move(slot));
  }

  std::vector<StageSlot> old_slots;
  {
    std::lock_guard lock(config_mu_);
    old_slots = std::move(stage_slots_);
    stage_slots_ = std::move(next_slots);
    config_.pipeline_stages = specs;
    if (detector_settings_version_ != snapshot_det_ver) {
      bool has_apriltag = false;
      bool custom = custom_backend_injected_;
      for (const auto& slot : stage_slots_) {
        if (auto at = std::dynamic_pointer_cast<AprilTagStage>(slot.stage)) {
          has_apriltag = true;
          custom = at->custom_backend_injected();
          break;
        }
      }
      if (has_apriltag && !custom) {
        next_backend_name = AprilTagStage::PredictBackendName(config_.detector);
      }
    }
    active_backend_name_ = std::move(next_backend_name);
  }
  StopAsyncLanes(old_slots);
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
  std::vector<std::shared_ptr<PipelineStage>> out;
  out.reserve(stage_slots_.size());
  for (const auto& slot : stage_slots_) {
    out.push_back(slot.stage);
  }
  return out;
}

void VisionPipeline::UpdateDetectorSettings(const DetectorSettings& settings) {
  std::lock_guard lock(config_mu_);
  if (settings == config_.detector) return;
  config_.detector = settings;
  ++detector_settings_version_;
  bool has_apriltag = false;
  bool custom = custom_backend_injected_;
  for (const auto& slot : stage_slots_) {
    if (auto at = std::dynamic_pointer_cast<AprilTagStage>(slot.stage)) {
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
    const gpu_apriltags::CameraModel& camera_model, bool calibrated,
    double calibration_reproj_error_px) {
  std::lock_guard lock(config_mu_);
  config_.camera_model = camera_model;
  config_.calibrated = calibrated;
  config_.calibration_reproj_error_px =
      (std::isfinite(calibration_reproj_error_px) &&
       calibration_reproj_error_px > 0.0)
          ? calibration_reproj_error_px
          : 0.0;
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
  std::vector<StageSlot> slots_copy;
  std::vector<std::pair<std::string, CustomDetectorHook>> custom_hooks;
  uint64_t det_ver = 0;
  {
    std::lock_guard cfg_lock(config_mu_);
    cfg = config_;
    slots_copy = stage_slots_;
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
  const size_t gray_backing_bytes =
      (gray == frame.data()) ? frame.backing_bytes() : gray_scratch_.capacity();

  StageContext ctx{
      .frame = frame,
      .gray8 = gray,
      .gray_stride = gray_stride,
      .gray_backing_bytes = gray_backing_bytes,
      .camera_model = cfg.camera_model,
      .extrinsics = cfg.extrinsics,
      .layout = cfg.layout,
      .imu_prior = imu_prior,
      .rolling_shutter = rolling_shutter,
      .calibrated = is_calibrated_for_res,
      .calibration_reproj_error_px = cfg.calibration_reproj_error_px,
      .effective_capture_ns = effective_capture_ns,
      .pipeline_config = &cfg,
  };

  if (slots_copy.empty()) {
    result.success = false;
    result.pose.valid = false;
    result.pose_trust = "invalid";
    result.error_message = "no enabled pipeline stages configured";
    finalize_timing();
    return result;
  }

  std::vector<size_t> sync_indices;
  std::vector<size_t> async_indices;
  sync_indices.reserve(slots_copy.size());
  async_indices.reserve(slots_copy.size());
  for (size_t i = 0; i < slots_copy.size(); ++i) {
    if (!slots_copy[i].stage) continue;
    if (slots_copy[i].execution_mode == "async" && slots_copy[i].async_lane) {
      async_indices.push_back(i);
    } else {
      sync_indices.push_back(i);
    }
  }

  bool ran_apriltag = false;
  bool any_sync_fatal_error = false;
  result.stage_results.reserve(slots_copy.size());
  const int64_t dispatch_stamp_ns =
      (effective_capture_ns > 0) ? effective_capture_ns : steady_now_ns();

  // Fast path: single unlimited sync stage runs directly on the caller thread
  // with zero extra thread wakeups or FrameResult copies.
  if (sync_indices.size() == 1 && async_indices.empty() &&
      slots_copy[sync_indices[0]].target_fps <= 0.0) {
    const auto& slot = slots_copy[sync_indices[0]];
    result.success = true;
    const int64_t s0 = steady_now_ns();
    bool threw = false;
    try {
      slot.stage->Process(ctx, result);
    } catch (const std::exception& e) {
      threw = true;
      result.success = false;
      result.pose.valid = false;
      result.pose_trust = "invalid";
      result.error_message =
          "pipeline stage '" + slot.stage_id + "' threw: " + e.what();
    } catch (...) {
      threw = true;
      result.success = false;
      result.pose.valid = false;
      result.pose_trust = "invalid";
      result.error_message =
          "pipeline stage '" + slot.stage_id + "' threw unknown exception";
    }
    const int64_t s1 = steady_now_ns();

    bool is_apriltag = false;
    if (auto at = std::dynamic_pointer_cast<AprilTagStage>(slot.stage)) {
      is_apriltag = true;
      ran_apriltag = !threw;
      const std::string bname = at->ActiveBackendName();
      std::lock_guard cfg_lock(config_mu_);
      if (detector_settings_version_ == det_ver) {
        active_backend_name_ = bname;
      }
    }

    StageExecutionTelemetry tel;
    tel.stage_id = slot.stage_id;
    tel.kind = slot.kind;
    tel.execution_mode = "sync";
    tel.process_us = static_cast<double>(std::max<int64_t>(0, s1 - s0)) /
                     static_cast<double>(kNsPerUs);
    if (slot.runtime_state) {
      tel.actual_fps = slot.runtime_state->RecordCompletion(s1);
    }
    tel.source_sequence_number = frame.sequence_number();
    tel.source_capture_time_ns = effective_capture_ns;
    if (is_apriltag || slot.kind == "apriltag") {
      tel.output_count = static_cast<uint32_t>(result.tags.size());
    } else if (slot.kind == "ml_depth") {
      tel.output_count =
          (result.depth.has_value() && result.depth->valid) ? 1u : 0u;
    } else {
      tel.output_count = static_cast<uint32_t>(
          result.objects.size() + result.tags.size() +
          ((result.depth.has_value() && result.depth->valid) ? 1u : 0u));
    }
    const std::string stage_err = slot.stage->last_error();
    if (threw || !result.success) {
      tel.success = false;
      tel.error =
          !result.error_message.empty() ? result.error_message : stage_err;
    } else if (!stage_err.empty() && !is_apriltag) {
      tel.success = false;
      tel.error = stage_err;
    } else {
      tel.success = true;
      tel.error = result.error_message;
    }
    result.stage_results.push_back(std::move(tel));

    if (threw || (!result.success && !result.error_message.empty())) {
      finalize_timing();
      return result;
    }
  } else {
    // 1. Submit shared Frame + metadata to eligible async lanes FIRST
    //    (non-blocking), respecting each stage's optional target_fps cap so
    //    async ML/depth stages run concurrently without blocking sync stages.
    if (!async_indices.empty()) {
      std::vector<size_t> async_to_submit;
      async_to_submit.reserve(async_indices.size());
      for (size_t idx : async_indices) {
        const auto& slot = slots_copy[idx];
        if (!slot.runtime_state ||
            slot.runtime_state->ShouldDispatch(dispatch_stamp_ns,
                                               slot.target_fps)) {
          async_to_submit.push_back(idx);
        }
      }
      if (!async_to_submit.empty()) {
        auto shared_cfg = std::make_shared<const PipelineConfig>(cfg);
        // Owned/mailbox frames share underlying storage zero-copy (copy-on-write
        // safe with FrameMailbox); borrowed frames clone once so the async lane
        // never references caller stack memory after ProcessFrame returns.
        const Frame async_frame = frame.is_borrowed() ? frame.Clone() : frame;
        for (size_t idx : async_to_submit) {
          AsyncStageLane::Job job;
          job.frame = async_frame;
          job.effective_capture_ns = effective_capture_ns;
          job.calibrated = is_calibrated_for_res;
          job.cfg = shared_cfg;
          if (imu_prior) job.imu_prior = *imu_prior;
          if (rolling_shutter) job.rolling_shutter = *rolling_shutter;
          slots_copy[idx].async_lane->Submit(std::move(job));
        }
      }
    }

    // 2. Partition sync stages by target_fps rate cap, then run eligible sync
    //    stages into isolated per-stage outcomes (concurrently via
    //    SyncStagePool when >= 2 sync stages run on this frame).
    std::vector<size_t> sync_to_run;
    sync_to_run.reserve(sync_indices.size());
    std::vector<bool> sync_ran_this_frame(slots_copy.size(), false);
    for (size_t idx : sync_indices) {
      const auto& slot = slots_copy[idx];
      if (!slot.runtime_state ||
          slot.runtime_state->ShouldDispatch(dispatch_stamp_ns,
                                             slot.target_fps)) {
        sync_to_run.push_back(idx);
        sync_ran_this_frame[idx] = true;
      }
    }

    std::vector<std::optional<StageRunOutcome>> outcomes(slots_copy.size());
    if (sync_to_run.size() == 1) {
      const size_t idx = sync_to_run[0];
      const auto& slot = slots_copy[idx];
      outcomes[idx] = ExecuteStageIsolated(
          slot.stage, slot.stage_id, slot.kind, "sync", ctx, cfg);
    } else if (sync_to_run.size() >= 2) {
      sync_pool_->RunBatch(sync_to_run.size(), [&](size_t task_idx) {
        const size_t idx = sync_to_run[task_idx];
        const auto& slot = slots_copy[idx];
        outcomes[idx] = ExecuteStageIsolated(
            slot.stage, slot.stage_id, slot.kind, "sync", ctx, cfg);
      });
    }

    // 3. Record actual_fps EMA & cache outcomes for rate-capped sync stages;
    //    merge fresh sync + async outputs deterministically in configured order.
    result.success = true;
    const int64_t now_ns = steady_now_ns();
    for (size_t idx : sync_to_run) {
      const auto& slot = slots_copy[idx];
      if (!outcomes[idx].has_value()) continue;
      if (slot.runtime_state) {
        outcomes[idx]->telemetry.actual_fps =
            slot.runtime_state->RecordCompletion(now_ns);
        if (slot.target_fps > 0.0 && !outcomes[idx]->threw &&
            !outcomes[idx]->fatal_error) {
          slot.runtime_state->StoreCachedSyncOutcome(*outcomes[idx], now_ns);
        }
      }
    }

    for (size_t idx = 0; idx < slots_copy.size(); ++idx) {
      const auto& slot = slots_copy[idx];
      if (!slot.stage) continue;

      if (slot.execution_mode == "async" && slot.async_lane) {
        auto latest = slot.async_lane->LatestOutput();
        if (!latest.has_value()) {
          StageExecutionTelemetry pending_tel;
          pending_tel.stage_id = slot.stage_id;
          pending_tel.kind = slot.kind;
          pending_tel.execution_mode = "async";
          pending_tel.success = true;
          pending_tel.output_count = 0;
          result.stage_results.push_back(std::move(pending_tel));
          continue;
        }

        const bool is_stale = IsCachedOutputStale(
            effective_capture_ns, now_ns,
            latest->outcome.telemetry.source_capture_time_ns,
            latest->completed_at_ns, slot.max_result_age_ms);
        if (is_stale) {
          StageExecutionTelemetry stale_tel = latest->outcome.telemetry;
          stale_tel.output_count = 0;
          if (stale_tel.error.empty()) stale_tel.error = "stale";
          result.stage_results.push_back(std::move(stale_tel));
          continue;
        }

        auto& outcome = latest->outcome;
        result.stage_results.push_back(outcome.telemetry);
        if (outcome.threw || outcome.fatal_error) {
          continue;
        }
        if (outcome.is_apriltag) {
          ran_apriltag = true;
          result.tags = std::move(outcome.result.tags);
          result.unknown_tag_ids = std::move(outcome.result.unknown_tag_ids);
          result.pose = outcome.result.pose;
          result.pose_trust = outcome.result.pose_trust;
          result.is_single_tag = outcome.result.is_single_tag;
          result.high_ambiguity_warning = outcome.result.high_ambiguity_warning;
          result.gpu_time_us = outcome.result.gpu_time_us;
          result.tracked_with_esm = outcome.result.tracked_with_esm;
          result.backend_name = outcome.result.backend_name;
          if (!outcome.result.error_message.empty() &&
              result.error_message.empty()) {
            result.error_message = outcome.result.error_message;
          }
          std::lock_guard cfg_lock(config_mu_);
          if (detector_settings_version_ == det_ver) {
            active_backend_name_ = outcome.apriltag_backend_name;
          }
        } else {
          result.objects.insert(
              result.objects.end(),
              std::make_move_iterator(outcome.result.objects.begin()),
              std::make_move_iterator(outcome.result.objects.end()));
          if (!outcome.result.tags.empty()) {
            result.tags.insert(
                result.tags.end(),
                std::make_move_iterator(outcome.result.tags.begin()),
                std::make_move_iterator(outcome.result.tags.end()));
          }
          if (outcome.result.depth.has_value() && outcome.result.depth->valid) {
            result.depth = std::move(outcome.result.depth);
          }
        }
        continue;
      }

      if (!sync_ran_this_frame[idx]) {
        // Rate-limited sync stage: re-attach cached output if within
        // max_result_age_ms so fast stages keep running at full camera FPS.
        StageRunOutcome cached;
        int64_t cached_completed_ns = 0;
        if (!slot.runtime_state ||
            !slot.runtime_state->LoadCachedSyncOutcome(&cached,
                                                       &cached_completed_ns)) {
          StageExecutionTelemetry pending_tel;
          pending_tel.stage_id = slot.stage_id;
          pending_tel.kind = slot.kind;
          pending_tel.execution_mode = "sync";
          pending_tel.success = true;
          pending_tel.output_count = 0;
          result.stage_results.push_back(std::move(pending_tel));
          continue;
        }
        if (IsCachedOutputStale(effective_capture_ns, now_ns,
                                cached.telemetry.source_capture_time_ns,
                                cached_completed_ns, slot.max_result_age_ms)) {
          StageExecutionTelemetry stale_tel = cached.telemetry;
          stale_tel.output_count = 0;
          if (stale_tel.error.empty()) stale_tel.error = "stale";
          result.stage_results.push_back(std::move(stale_tel));
          continue;
        }
        result.stage_results.push_back(cached.telemetry);
        if (any_sync_fatal_error) continue;
        if (cached.is_apriltag) {
          ran_apriltag = true;
          result.tags = cached.result.tags;
          result.unknown_tag_ids = cached.result.unknown_tag_ids;
          result.pose = cached.result.pose;
          result.pose_trust = cached.result.pose_trust;
          result.is_single_tag = cached.result.is_single_tag;
          result.high_ambiguity_warning = cached.result.high_ambiguity_warning;
          result.gpu_time_us = cached.result.gpu_time_us;
          result.tracked_with_esm = cached.result.tracked_with_esm;
          result.backend_name = cached.result.backend_name;
        } else {
          result.objects.insert(result.objects.end(),
                                cached.result.objects.begin(),
                                cached.result.objects.end());
          if (!cached.result.tags.empty()) {
            result.tags.insert(result.tags.end(), cached.result.tags.begin(),
                               cached.result.tags.end());
          }
          if (cached.result.depth.has_value() && cached.result.depth->valid) {
            result.depth = cached.result.depth;
          }
          if (result.backend_name == "none" &&
              !cached.result.backend_name.empty() &&
              cached.result.backend_name != "none") {
            result.backend_name = cached.result.backend_name;
          }
        }
        continue;
      }

      if (!outcomes[idx].has_value()) continue;
      auto& outcome = *outcomes[idx];
      result.stage_results.push_back(outcome.telemetry);

      if (outcome.is_apriltag) {
        std::lock_guard cfg_lock(config_mu_);
        if (detector_settings_version_ == det_ver) {
          active_backend_name_ = outcome.apriltag_backend_name;
        }
      }

      if (outcome.threw || outcome.fatal_error) {
        if (!any_sync_fatal_error) {
          any_sync_fatal_error = true;
          result.success = false;
          result.pose.valid = false;
          result.pose_trust = "invalid";
          result.error_message = outcome.result.error_message;
        }
        continue;
      }
      if (any_sync_fatal_error) continue;

      if (outcome.is_apriltag) {
        ran_apriltag = true;
        result.tags = std::move(outcome.result.tags);
        result.unknown_tag_ids = std::move(outcome.result.unknown_tag_ids);
        result.pose = outcome.result.pose;
        result.pose_trust = outcome.result.pose_trust;
        result.is_single_tag = outcome.result.is_single_tag;
        result.high_ambiguity_warning = outcome.result.high_ambiguity_warning;
        result.gpu_time_us = outcome.result.gpu_time_us;
        result.tracked_with_esm = outcome.result.tracked_with_esm;
        result.backend_name = outcome.result.backend_name;
        if (!outcome.result.error_message.empty()) {
          result.error_message = outcome.result.error_message;
        }
      } else {
        result.objects.insert(
            result.objects.end(),
            std::make_move_iterator(outcome.result.objects.begin()),
            std::make_move_iterator(outcome.result.objects.end()));
        if (!outcome.result.tags.empty()) {
          result.tags.insert(
              result.tags.end(),
              std::make_move_iterator(outcome.result.tags.begin()),
              std::make_move_iterator(outcome.result.tags.end()));
        }
        if (outcome.result.depth.has_value() && outcome.result.depth->valid) {
          result.depth = std::move(outcome.result.depth);
        }
        if (result.backend_name == "none" &&
            !outcome.result.backend_name.empty() &&
            outcome.result.backend_name != "none") {
          result.backend_name = outcome.result.backend_name;
        }
      }
    }

    if (any_sync_fatal_error) {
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
    result.pose.valid = false;
    result.pose_trust = "no_apriltag";
    if (result.backend_name == "none" && !slots_copy.empty()) {
      result.backend_name =
          (slots_copy.size() == 1) ? slots_copy[0].kind : "stages";
    }
  }

  finalize_timing();
  return result;
}

}  // namespace vision
