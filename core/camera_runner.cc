#include "core/camera_runner.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <utility>
#include <vector>

#include "core/blur_capped_exposure.hpp"
#include "core/recording_source.hpp"

namespace vision {
namespace {

// Background worker condition-variable poll intervals.
constexpr int kDisabledWorkerPollMs = 20;
constexpr int kReconnectWorkerPollMs = 10;
constexpr int kIdleWorkerPollMs = 25;
// Window over which processed-frame FPS is smoothed (400 ms).
constexpr int64_t kFpsMeasurementWindowNs = 400LL * kNsPerMs;
constexpr double kFallbackNegotiatedFps = 30.0;

struct SourceStopSync {
  std::mutex mu;
  std::condition_variable cv;
  bool done{false};
  bool timed_out{false};
};

// Fast hot-path snapshot of the attached CameraSource and retired drop counter.
// Uses leaf lock `holder.ptr_mu` (never held across UVC I/O or Stop()) so slow
// async SetControls() calls under `holder.mu` never stall frame processing.
std::shared_ptr<CameraSource> SnapshotSourceForHotPath(
    CameraRunner::SourceHolder& holder,
    uint64_t* retired_drops_out = nullptr) {
  std::lock_guard plk(holder.ptr_mu);
  if (retired_drops_out) *retired_drops_out = holder.retired_source_drops;
  return holder.source;
}

// Detaches the active CameraSource under `holder.mu`, disabling its callbacks
// and folding its final dropped_frames() count into
// `holder.retired_source_drops` so cumulative drop accounting neither
// double-counts nor regresses across replacement, reconnect, or stop.
std::shared_ptr<CameraRunner::SourceHolder> DetachSourceHolderLocked(
    CameraRunner::SourceHolder& holder) {
  if (holder.source_active) {
    holder.source_active->store(false, std::memory_order_release);
    holder.source_active.reset();
  }
  std::shared_ptr<CameraSource> prev;
  {
    std::lock_guard plk(holder.ptr_mu);
    if (!holder.source) return nullptr;
    holder.retired_source_drops += holder.source->dropped_frames();
    prev = std::move(holder.source);
  }
  auto detached = std::make_shared<CameraRunner::SourceHolder>();
  detached->source = std::move(prev);
  return detached;
}

void StopSourceBounded(const std::shared_ptr<CameraRunner::SourceHolder>& holder,
                       int timeout_ms) {
  if (!holder || holder->stop_wedged.load(std::memory_order_acquire)) return;
  const int bounded_ms =
      std::clamp(timeout_ms, kMinCameraStopTimeoutMs, kMaxCameraStopTimeoutMs);
  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::milliseconds(bounded_ms);

  auto sync = std::make_shared<SourceStopSync>();
  std::thread stopper([holder, sync]() {
    {
      std::lock_guard slk(holder->mu);
      if (holder->source_active) {
        holder->source_active->store(false, std::memory_order_release);
        holder->source_active.reset();
      }
      std::shared_ptr<CameraSource> src_to_stop;
      {
        std::lock_guard plk(holder->ptr_mu);
        src_to_stop = holder->source;
      }
      if (src_to_stop) {
        src_to_stop->Stop();
        const uint64_t drops = src_to_stop->dropped_frames();
        std::lock_guard plk(holder->ptr_mu);
        holder->retired_source_drops += drops;
        holder->source.reset();
      }
      std::lock_guard lk(sync->mu);
      sync->done = true;
      if (sync->timed_out) {
        holder->stop_wedged.store(false, std::memory_order_release);
      }
    }
    sync->cv.notify_all();
  });

  bool finished = false;
  {
    std::unique_lock lk(sync->mu);
    finished = sync->cv.wait_until(lk, deadline, [&]() { return sync->done; });
    if (!finished) {
      sync->timed_out = true;
      holder->stop_wedged.store(true, std::memory_order_release);
    }
  }
  if (finished) {
    if (stopper.joinable()) stopper.join();
  } else {
    stopper.detach();
  }
}

}  // namespace

struct CameraRunner::WorkerState : std::enable_shared_from_this<WorkerState> {
  struct CallbackState {
    std::mutex mu;
    bool cleared{false};
    FrameUpdateCallback on_update;
    DimensionChangeCallback on_dimension_change;
    ConnectionEventCallback on_connection;
    ImuLookupFn imu_lookup;
    std::shared_ptr<FrameRecorder> recorder;
    bool auto_record{false};
    ClockFn clock_fn;
  };

  explicit WorkerState(Config&& cfg)
      : source_config(std::move(cfg.source_config)),
        source_factory(std::move(cfg.source_factory)),
        manage_source_reconnect(cfg.manage_source_reconnect),
        frame_timeout_ns(cfg.frame_timeout_ns),
        first_frame_timeout_ns(cfg.first_frame_timeout_ns),
        startup_grace_ns(cfg.startup_grace_ns),
        first_retry_ns(cfg.first_retry_ns),
        max_retry_ns(cfg.max_retry_ns),
        default_stop_timeout_ms(cfg.stop_timeout_ms),
        on_worker_start(std::move(cfg.on_worker_start)),
        source_holder(std::make_shared<SourceHolder>()),
        callbacks(std::make_shared<CallbackState>()),
        pipeline(std::make_shared<VisionPipeline>(
            std::move(cfg.pipeline_config), std::move(cfg.custom_backend))),
        enabled(cfg.enabled),
        retry_delay_ns(std::clamp(
            cfg.first_retry_ns, int64_t{1},
            std::max<int64_t>(int64_t{1}, cfg.max_retry_ns))) {
    callbacks->imu_lookup = std::move(cfg.imu_lookup);
    cfg.imu_lookup = nullptr;
    callbacks->recorder = std::move(cfg.recorder);
    cfg.recorder.reset();
    callbacks->auto_record = cfg.auto_record;
    callbacks->clock_fn = std::move(cfg.clock_fn);
    cfg.clock_fn = nullptr;
    cfg.source_factory = nullptr;
    cfg.on_worker_start = nullptr;
    cfg.custom_backend.reset();
    camera_name_override = pipeline->GetConfigSnapshot().camera_name;
    started_ns.store(NowNs(), std::memory_order_relaxed);
  }

  int64_t NowNs() const noexcept {
    ClockFn fn;
    {
      std::lock_guard lk(callbacks->mu);
      if (callbacks->cleared) return steady_now_ns();
      fn = callbacks->clock_fn;
    }
    return fn ? fn() : steady_now_ns();
  }

  std::shared_ptr<std::atomic<bool>> BindSourceCallbacks(CameraSource& src) {
    auto active = std::make_shared<std::atomic<bool>>(true);
    std::weak_ptr<WorkerState> weak = weak_from_this();
    src.SetFrameCallback([weak, active](const Frame& f) {
      if (!active->load(std::memory_order_acquire)) return;
      auto self = weak.lock();
      if (!self || self->stop_requested.load(std::memory_order_acquire)) {
        return;
      }
      if (!self->mailbox.Publish(f)) {
        return;
      }
      const int64_t rx_ns = self->NowNs();
      self->frames_captured.fetch_add(1, std::memory_order_relaxed);
      self->last_frame_rx_ns.store(rx_ns, std::memory_order_release);
      self->awaiting_first_frame.store(false, std::memory_order_release);
      {
        std::lock_guard wlk(self->wake_mu);
      }
      self->wake_cv.notify_one();
    });
    src.SetConnectionCallback(
        [weak, active](ConnectionState st, std::string_view msg) {
          if (!active->load(std::memory_order_acquire)) return;
          auto self = weak.lock();
          if (!self || self->stop_requested.load(std::memory_order_acquire)) {
            return;
          }
          self->source_reports.fetch_add(1, std::memory_order_relaxed);
          self->connection_event_seq.fetch_add(1, std::memory_order_release);
          {
            ConnectionEventCallback cb;
            {
              std::lock_guard lk(self->callbacks->mu);
              if (!self->callbacks->cleared) {
                cb = self->callbacks->on_connection;
              }
            }
            if (cb) cb(st, msg);
          }
          {
            std::lock_guard wlk(self->wake_mu);
          }
          self->wake_cv.notify_one();
        });
    return active;
  }

  CameraSourceConfig source_config;
  SourceFactory source_factory;
  bool manage_source_reconnect{false};
  int64_t frame_timeout_ns{kDefaultCameraFrameTimeoutNs};
  int64_t first_frame_timeout_ns{kDefaultFirstFrameTimeoutNs};
  int64_t startup_grace_ns{kDefaultStartupGraceNs};
  int64_t first_retry_ns{kDefaultFirstRetryNs};
  int64_t max_retry_ns{kDefaultMaxRetryNs};
  int default_stop_timeout_ms{kDefaultCameraStopTimeoutMs};
  ThreadInitHook on_worker_start;

  std::shared_ptr<SourceHolder> source_holder;
  std::shared_ptr<CallbackState> callbacks;
  std::shared_ptr<VisionPipeline> pipeline;
  FrameMailbox mailbox;

  std::atomic<bool> stop_requested{false};
  std::atomic<bool> enabled{true};
  std::atomic<bool> awaiting_first_frame{true};
  std::atomic<bool> source_starting{false};
  std::atomic<bool> source_recovering{false};
  std::atomic<bool> source_connected{false};
  std::atomic<bool> controls_applied{true};

  std::atomic<uint64_t> frames_captured{0};
  std::atomic<uint64_t> frames_processed{0};
  std::atomic<uint64_t> frames_succeeded{0};
  std::atomic<uint64_t> pipeline_drops_seen{0};
  std::atomic<uint64_t> stalls{0};
  std::atomic<uint64_t> reconnects{0};
  std::atomic<uint64_t> control_failures{0};
  std::atomic<uint64_t> source_reports{0};
  std::atomic<uint32_t> connection_event_seq{0};
  std::atomic<int64_t> started_ns{0};
  std::atomic<int64_t> last_frame_rx_ns{0};
  std::atomic<bool> stalled_state{false};

  std::mutex wake_mu;
  std::condition_variable wake_cv;

  std::mutex done_mu;
  std::condition_variable done_cv;
  bool worker_done{true};

  mutable std::mutex stats_mu;
  std::string camera_name_override;
  int64_t last_fps_window_ns{0};
  uint64_t last_fps_frames{0};
  double actual_fps{0.0};
  bool fps_window_valid{false};
  uint32_t last_dim_w{0};
  uint32_t last_dim_h{0};
  std::optional<CameraRunnerUpdate> latest_update;

  // Reconnect / stall tracking (protected by reconnect_mu; lock hierarchy:
  // lifecycle_mu_ -> reconnect_mu -> source_holder->mu).
  std::mutex reconnect_mu;
  bool source_connected_seen{false};
  bool opened_once{false};
  int64_t connect_started_ns{0};
  int64_t recovery_started_ns{0};
  int64_t retry_at_ns{0};
  int64_t retry_delay_ns{kDefaultFirstRetryNs};
  uint64_t open_reports{0};

  // Software motion-blur-capped auto-exposure controller (leaf mutex, never
  // held across source I/O or other locks).
  std::mutex blur_ae_mu;
  BlurCappedExposureController blur_ae;

  // Single-slot newest-wins coalescing async UVC control worker state (active
  // while Start() background worker is running). `ctrl_mu` is a leaf mutex
  // never nested with `source_holder->mu` or `blur_ae_mu`.
  struct PendingControlRequest {
    std::weak_ptr<CameraSource> target_source;
    CameraControls expected_prev_ctrl{};
    CameraControls next_ctrl{};
  };
  std::atomic<bool> async_ctrl_enabled{false};
  std::mutex ctrl_mu;
  std::condition_variable ctrl_cv;
  bool ctrl_stop{false};
  std::optional<PendingControlRequest> ctrl_pending;

  std::mutex ctrl_done_mu;
  std::condition_variable ctrl_done_cv;
  bool ctrl_done{true};

  void ApplyBlurAeControlsWithCas(
      const std::shared_ptr<CameraSource>& expected_source,
      const CameraControls& expected_prev_ctrl,
      const CameraControls& next_ctrl, bool* out_ctrl_applied = nullptr) {
    // Snapshot the active source via leaf lock ptr_mu ONLY — NEVER hold
    // source_holder->mu across blocking UVC/AVFoundation/V4L2 SetControls()
    // I/O so a wedged USB pipe cannot stall GetStats(), AttachSource(),
    // DetachSource(), or server shutdown.
    std::shared_ptr<CameraSource> src =
        SnapshotSourceForHotPath(*source_holder);
    bool stale_snapshot = false;
    if (src && (!expected_source || src == expected_source) &&
        src->IsConnected()) {
      if (src->GetControls() == expected_prev_ctrl) {
        if (!src->SetControls(next_ctrl)) {
          control_failures.fetch_add(1, std::memory_order_relaxed);
        }
        const bool applied = src->controls_applied();
        controls_applied.store(applied, std::memory_order_relaxed);
        if (out_ctrl_applied) *out_ctrl_applied = applied;
      } else {
        stale_snapshot = true;
      }
    }
    if (stale_snapshot) {
      std::lock_guard blk(blur_ae_mu);
      blur_ae.Reset();
    }
  }
};

CameraRunner::CameraRunner(Config&& config) {
  auto initial_source = std::move(config.initial_source);
  state_ = std::make_shared<WorkerState>(std::move(config));
  if (initial_source) {
    AttachSource(std::move(initial_source), /*start_if_enabled=*/false);
  }
}

CameraRunner::~CameraRunner() { Stop(); }

std::shared_ptr<CameraRunner::SourceHolder>
CameraRunner::source_holder() const noexcept {
  return state_->source_holder;
}

bool CameraRunner::Start() {
  std::lock_guard lk(lifecycle_mu_);
  if (running_.load(std::memory_order_acquire)) return true;

  {
    std::lock_guard cb_lk(state_->callbacks->mu);
    state_->callbacks->cleared = false;
  }
  {
    std::lock_guard wlk(state_->wake_mu);
    state_->stop_requested.store(false, std::memory_order_release);
  }
  const int64_t now_ns = state_->NowNs();
  state_->started_ns.store(now_ns, std::memory_order_release);
  {
    std::lock_guard slk(state_->stats_mu);
    state_->last_fps_window_ns = now_ns;
    state_->last_fps_frames = state_->frames_processed.load(std::memory_order_relaxed);
    state_->fps_window_valid = false;
  }

  if (state_->enabled.load(std::memory_order_acquire)) {
    std::shared_ptr<CameraSource> src_to_start;
    {
      std::lock_guard sh_lk(state_->source_holder->mu);
      if (state_->source_holder->source &&
          !state_->source_holder->source->IsRunning()) {
        src_to_start = state_->source_holder->source;
        state_->source_starting.store(true, std::memory_order_release);
      }
    }
    bool started = false;
    if (src_to_start) {
      // Invoke Start() outside source_holder->mu so a synchronous
      // ConnectionCallback can safely re-enter GetStats()/WithSource().
      started = src_to_start->Start();
      std::shared_ptr<SourceHolder> detached_started;
      {
        std::lock_guard sh_lk(state_->source_holder->mu);
        if (state_->source_holder->source == src_to_start) {
          state_->source_starting.store(
              started && src_to_start->IsStarting(),
              std::memory_order_release);
        } else if (started || src_to_start->IsRunning()) {
          detached_started = std::make_shared<SourceHolder>();
          detached_started->source = std::move(src_to_start);
          started = false;
        }
      }
      if (detached_started) {
        StopSourceBounded(detached_started, state_->default_stop_timeout_ms);
      }
    }
    if (started) {
      std::lock_guard rlk(state_->reconnect_mu);
      state_->connect_started_ns = now_ns;
      state_->awaiting_first_frame.store(true, std::memory_order_release);
      state_->last_frame_rx_ns.store(now_ns, std::memory_order_release);
    }
  }

  {
    std::lock_guard dlk(state_->done_mu);
    state_->worker_done = false;
  }
  {
    std::lock_guard clk(state_->ctrl_mu);
    state_->ctrl_stop = false;
    state_->ctrl_pending.reset();
  }
  {
    std::lock_guard cdlk(state_->ctrl_done_mu);
    state_->ctrl_done = false;
  }
  state_->async_ctrl_enabled.store(true, std::memory_order_release);
  running_.store(true, std::memory_order_release);
  ctrl_thread_ =
      std::thread([st = state_]() { ControlWorkerLoop(std::move(st)); });
  worker_thread_ = std::thread([st = state_]() { WorkerLoop(std::move(st)); });
  return true;
}

void CameraRunner::RequestStop() noexcept {
  auto st = state_;
  if (!st) return;
  {
    std::lock_guard wlk(st->wake_mu);
    st->stop_requested.store(true, std::memory_order_release);
  }
  st->wake_cv.notify_all();
  st->async_ctrl_enabled.store(false, std::memory_order_release);
  {
    std::lock_guard clk(st->ctrl_mu);
    st->ctrl_stop = true;
    st->ctrl_pending.reset();
  }
  st->ctrl_cv.notify_all();
}

void CameraRunner::Stop(int timeout_ms) {
  std::shared_ptr<WorkerState> st;
  std::thread to_join;
  std::thread ctrl_to_join;
  int eff_timeout_ms = kDefaultCameraStopTimeoutMs;
  {
    std::lock_guard lk(lifecycle_mu_);
    st = state_;
    eff_timeout_ms =
        (timeout_ms >= 0) ? timeout_ms : st->default_stop_timeout_ms;
    eff_timeout_ms = std::clamp(eff_timeout_ms, kMinCameraStopTimeoutMs,
                                kMaxCameraStopTimeoutMs);

    // Clear all caller callbacks under lock before stopping/returning so a
    // detached wedged worker or source never retains or invokes caller objects.
    {
      std::lock_guard cb_lk(st->callbacks->mu);
      st->callbacks->cleared = true;
      st->callbacks->on_update = nullptr;
      st->callbacks->on_dimension_change = nullptr;
      st->callbacks->on_connection = nullptr;
      st->callbacks->imu_lookup = nullptr;
      st->callbacks->recorder.reset();
      st->callbacks->clock_fn = nullptr;
    }

    {
      std::lock_guard wlk(st->wake_mu);
      st->stop_requested.store(true, std::memory_order_release);
    }
    st->wake_cv.notify_all();
    st->async_ctrl_enabled.store(false, std::memory_order_release);
    {
      std::lock_guard clk(st->ctrl_mu);
      st->ctrl_stop = true;
      st->ctrl_pending.reset();
    }
    st->ctrl_cv.notify_all();
    running_.store(false, std::memory_order_release);
    to_join = std::move(worker_thread_);
    ctrl_to_join = std::move(ctrl_thread_);
  }

  // Join the worker & async control threads first while source_holder->mu is
  // uncontended so neither can wedge behind a blocked source->Stop(), then
  // bound-stop the source.
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(eff_timeout_ms);
  bool worker_exited = true;
  if (to_join.joinable()) {
    {
      std::unique_lock dlk(st->done_mu);
      worker_exited =
          st->done_cv.wait_until(dlk, deadline, [&]() { return st->worker_done; });
    }
    if (worker_exited) {
      to_join.join();
    } else {
      to_join.detach();
    }
  }
  bool ctrl_exited = true;
  if (ctrl_to_join.joinable()) {
    {
      std::unique_lock cdlk(st->ctrl_done_mu);
      ctrl_exited = st->ctrl_done_cv.wait_until(
          cdlk, deadline, [&]() { return st->ctrl_done; });
    }
    if (ctrl_exited) {
      ctrl_to_join.join();
    } else {
      ctrl_to_join.detach();
    }
  }

  // Stop source with bounded wait; detach only the temporary SourceHolder when
  // both worker threads exited cleanly so st->source_holder->mu stays unblocked
  // for subsequent GetStats()/WithSource()/Stop() calls and retired drops
  // persist.
  if (worker_exited && ctrl_exited) {
    std::shared_ptr<SourceHolder> detached;
    {
      std::lock_guard slk(st->source_holder->mu);
      detached = DetachSourceHolderLocked(*st->source_holder);
    }
    if (detached) {
      StopSourceBounded(detached, eff_timeout_ms);
    }
  } else {
    StopSourceBounded(st->source_holder, kMinCameraStopTimeoutMs);
  }
}

bool CameraRunner::IsRunning() const noexcept {
  return running_.load(std::memory_order_acquire);
}

bool CameraRunner::AttachSource(std::unique_ptr<CameraSource> source,
                                bool start_if_enabled) {
  {
    std::lock_guard clk(state_->ctrl_mu);
    state_->ctrl_pending.reset();
  }
  std::shared_ptr<SourceHolder> old_holder;
  {
    std::lock_guard slk(state_->source_holder->mu);
    old_holder = DetachSourceHolderLocked(*state_->source_holder);
  }
  if (old_holder) {
    StopSourceBounded(old_holder, state_->default_stop_timeout_ms);
  }

  if (!source) {
    state_->source_connected.store(false, std::memory_order_release);
    state_->source_starting.store(false, std::memory_order_release);
    state_->source_recovering.store(false, std::memory_order_release);
    return true;
  }

  const auto req = source->RequestedMode();
  const auto pcfg = state_->pipeline->GetConfigSnapshot();
  const uint32_t res_w =
      req.width > 0 ? req.width : static_cast<uint32_t>(std::max(1, pcfg.camera_model.width));
  const uint32_t res_h =
      req.height > 0 ? req.height : static_cast<uint32_t>(std::max(1, pcfg.camera_model.height));
  state_->mailbox.Reserve(static_cast<size_t>(res_w) * res_h);
  auto active = state_->BindSourceCallbacks(*source);

  const int64_t now_ns = state_->NowNs();
  state_->started_ns.store(now_ns, std::memory_order_release);
  state_->awaiting_first_frame.store(true, std::memory_order_release);
  state_->last_frame_rx_ns.store(0, std::memory_order_release);
  {
    std::lock_guard rlk(state_->reconnect_mu);
    state_->source_connected_seen = false;
    state_->connect_started_ns = now_ns;
    state_->recovery_started_ns = 0;
    state_->stalled_state.store(false, std::memory_order_release);
  }

  bool started = true;
  std::shared_ptr<SourceHolder> raced_old;
  std::shared_ptr<CameraSource> src_to_start;
  {
    std::lock_guard slk(state_->source_holder->mu);
    raced_old = DetachSourceHolderLocked(*state_->source_holder);
    std::shared_ptr<CameraSource> shared_src(std::move(source));
    {
      std::lock_guard plk(state_->source_holder->ptr_mu);
      state_->source_holder->source = shared_src;
    }
    state_->source_holder->source_active = std::move(active);
    if (start_if_enabled && state_->enabled.load(std::memory_order_acquire)) {
      state_->source_starting.store(true, std::memory_order_release);
      src_to_start = std::move(shared_src);
    }
  }
  if (raced_old) {
    StopSourceBounded(raced_old, state_->default_stop_timeout_ms);
  }
  if (src_to_start) {
    // Invoke Start() outside source_holder->mu so a synchronous
    // ConnectionCallback can safely inspect or interact with the runner.
    started = src_to_start->Start();
    std::shared_ptr<SourceHolder> detached_started;
    {
      std::lock_guard slk(state_->source_holder->mu);
      if (state_->source_holder->source == src_to_start) {
        state_->source_starting.store(
            started && src_to_start->IsStarting(),
            std::memory_order_release);
        state_->source_connected.store(
            src_to_start->IsConnected(),
            std::memory_order_release);
        state_->controls_applied.store(
            src_to_start->controls_applied(),
            std::memory_order_relaxed);
      } else if (started || src_to_start->IsRunning()) {
        detached_started = std::make_shared<SourceHolder>();
        detached_started->source = std::move(src_to_start);
        started = false;
      }
    }
    if (detached_started) {
      StopSourceBounded(detached_started, state_->default_stop_timeout_ms);
    }
  }
  return started;
}

void CameraRunner::DetachSource(int stop_timeout_ms) {
  {
    std::lock_guard clk(state_->ctrl_mu);
    state_->ctrl_pending.reset();
  }
  std::shared_ptr<SourceHolder> old_holder;
  {
    std::lock_guard slk(state_->source_holder->mu);
    old_holder = DetachSourceHolderLocked(*state_->source_holder);
  }
  if (old_holder) {
    StopSourceBounded(old_holder,
                      stop_timeout_ms >= 0 ? stop_timeout_ms
                                           : state_->default_stop_timeout_ms);
  }
  state_->source_connected.store(false, std::memory_order_release);
  state_->source_starting.store(false, std::memory_order_release);
  state_->source_recovering.store(false, std::memory_order_release);
}

bool CameraRunner::HasSource() const {
  return SnapshotSourceForHotPath(*state_->source_holder) != nullptr;
}

std::shared_ptr<VisionPipeline> CameraRunner::pipeline() const noexcept {
  return state_->pipeline;
}

void CameraRunner::SetEnabled(bool enabled) {
  const bool prev = state_->enabled.load(std::memory_order_acquire);
  if (enabled && !prev) {
    const int64_t now_ns = state_->NowNs();
    state_->started_ns.store(now_ns, std::memory_order_release);
    state_->last_frame_rx_ns.store(now_ns, std::memory_order_release);
    state_->awaiting_first_frame.store(true, std::memory_order_release);
    state_->stalled_state.store(false, std::memory_order_release);
  }
  {
    std::lock_guard wlk(state_->wake_mu);
    state_->enabled.store(enabled, std::memory_order_release);
  }
  state_->wake_cv.notify_one();
}

bool CameraRunner::is_enabled() const noexcept {
  return state_->enabled.load(std::memory_order_acquire);
}

void CameraRunner::SetAutoRecord(bool auto_record) {
  std::lock_guard lk(state_->callbacks->mu);
  state_->callbacks->auto_record = auto_record;
}

void CameraRunner::SetRecorder(std::shared_ptr<FrameRecorder> recorder,
                               bool auto_record) {
  std::lock_guard lk(state_->callbacks->mu);
  state_->callbacks->recorder = std::move(recorder);
  state_->callbacks->auto_record = auto_record;
}

void CameraRunner::SetImuLookup(ImuLookupFn imu_lookup) {
  std::lock_guard lk(state_->callbacks->mu);
  state_->callbacks->imu_lookup = std::move(imu_lookup);
}

void CameraRunner::SetClockFn(ClockFn clock_fn) {
  std::lock_guard lk(state_->callbacks->mu);
  state_->callbacks->clock_fn = std::move(clock_fn);
}

void CameraRunner::SetOnFrameUpdate(FrameUpdateCallback callback) {
  std::lock_guard lk(state_->callbacks->mu);
  state_->callbacks->on_update = std::move(callback);
}

void CameraRunner::SetOnDimensionChange(DimensionChangeCallback callback) {
  std::lock_guard lk(state_->callbacks->mu);
  state_->callbacks->on_dimension_change = std::move(callback);
}

void CameraRunner::SetOnConnectionEvent(ConnectionEventCallback callback) {
  std::lock_guard lk(state_->callbacks->mu);
  state_->callbacks->on_connection = std::move(callback);
}

void CameraRunner::SetPipelineCameraName(std::string name) {
  std::lock_guard lk(state_->stats_mu);
  state_->camera_name_override = std::move(name);
}

void CameraRunner::ResetBlurCappedExposure() {
  {
    std::lock_guard clk(state_->ctrl_mu);
    state_->ctrl_pending.reset();
  }
  std::lock_guard lk(state_->blur_ae_mu);
  state_->blur_ae.Reset();
}

bool CameraRunner::PublishFrame(const Frame& frame) {
  if (state_->stop_requested.load(std::memory_order_acquire)) return false;
  const int64_t rx_ns = state_->NowNs();
  const bool ok = state_->mailbox.Publish(frame);
  if (ok) {
    state_->frames_captured.fetch_add(1, std::memory_order_relaxed);
    state_->last_frame_rx_ns.store(rx_ns, std::memory_order_release);
    state_->awaiting_first_frame.store(false, std::memory_order_release);
    {
      std::lock_guard wlk(state_->wake_mu);
    }
    state_->wake_cv.notify_one();
  }
  return ok;
}

bool CameraRunner::RunStepOnce(int64_t now_ns, CameraRunnerUpdate* out) {
  return RunStepOnceImpl(*state_, now_ns, out);
}

bool CameraRunner::ProcessPendingFrame(int64_t now_ns,
                                       CameraRunnerUpdate* out) {
  return ProcessPendingFrameImpl(*state_, now_ns, out);
}

void CameraRunner::ControlWorkerLoop(std::shared_ptr<WorkerState> state) {
  struct DoneGuard {
    std::shared_ptr<WorkerState> st;
    ~DoneGuard() {
      if (!st) return;
      {
        std::lock_guard lk(st->ctrl_done_mu);
        st->ctrl_done = true;
      }
      st->ctrl_done_cv.notify_all();
    }
  } done_guard{state};

  if (state->on_worker_start) {
    state->on_worker_start("camera_ctrl");
  }

  while (true) {
    WorkerState::PendingControlRequest req;
    {
      std::unique_lock lk(state->ctrl_mu);
      state->ctrl_cv.wait(lk, [&]() {
        return state->ctrl_stop || state->ctrl_pending.has_value();
      });
      if (state->ctrl_stop) break;
      req = std::move(*state->ctrl_pending);
      state->ctrl_pending.reset();
    }
    auto target_src = req.target_source.lock();
    if (!target_src) continue;
    state->ApplyBlurAeControlsWithCas(target_src, req.expected_prev_ctrl,
                                      req.next_ctrl);
  }
}

void CameraRunner::WorkerLoop(std::shared_ptr<WorkerState> state) {
  struct DoneGuard {
    std::shared_ptr<WorkerState> st;
    ~DoneGuard() {
      if (!st) return;
      {
        std::lock_guard lk(st->done_mu);
        st->worker_done = true;
      }
      st->done_cv.notify_all();
    }
  } done_guard{state};

  if (state->on_worker_start) {
    state->on_worker_start("camera_runner");
  }

  while (!state->stop_requested.load(std::memory_order_acquire)) {
    if (!state->enabled.load(std::memory_order_acquire)) {
      std::unique_lock lk(state->wake_mu);
      state->wake_cv.wait_for(
          lk, std::chrono::milliseconds(kDisabledWorkerPollMs), [&]() {
            return state->stop_requested.load(std::memory_order_acquire) ||
                   state->enabled.load(std::memory_order_acquire);
          });
      continue;
    }

    const int64_t now_ns = state->NowNs();
    const bool processed = RunStepOnceImpl(
        *state, now_ns, nullptr, /*refresh_clock_after_stop=*/true);
    if (state->stop_requested.load(std::memory_order_acquire)) break;
    if (!processed && !state->mailbox.HasReady()) {
      std::unique_lock lk(state->wake_mu);
      const int wait_ms = state->manage_source_reconnect
                              ? kReconnectWorkerPollMs
                              : kIdleWorkerPollMs;
      state->wake_cv.wait_for(lk, std::chrono::milliseconds(wait_ms), [&]() {
        return state->stop_requested.load(std::memory_order_acquire) ||
               state->mailbox.HasReady();
      });
    }
  }
}

bool CameraRunner::RunStepOnceImpl(WorkerState& state, int64_t now_ns,
                                   CameraRunnerUpdate* out,
                                   bool refresh_clock_after_stop) {
  if (!state.enabled.load(std::memory_order_acquire) ||
      state.stop_requested.load(std::memory_order_acquire)) {
    return false;
  }

  // Step manual-paced RecordedCameraSource if attached and mailbox is empty.
  // Release ptr_mu before DeliverUntil() so synchronous frame or connection
  // callbacks cannot deadlock by re-entering runner APIs.
  if (!state.mailbox.HasReady()) {
    std::shared_ptr<CameraSource> src_ref =
        SnapshotSourceForHotPath(*state.source_holder);
    if (auto* rec = dynamic_cast<RecordedCameraSource*>(src_ref.get())) {
      if (rec->IsRunning()) {
        rec->DeliverUntil(now_ns, 1);
      }
    }
  }

  if (state.manage_source_reconnect) {
    struct PendingConnEvent {
      ConnectionState state;
      std::string message;
    };
    std::vector<PendingConnEvent> pending_conn_events;
    auto flush_conn_events = [&]() {
      if (pending_conn_events.empty()) return;
      auto events = std::move(pending_conn_events);
      pending_conn_events.clear();
      ConnectionEventCallback cb;
      {
        std::lock_guard clk(state.callbacks->mu);
        if (!state.callbacks->cleared) cb = state.callbacks->on_connection;
      }
      if (!cb) return;
      for (const auto& ev : events) {
        cb(ev.state, ev.message);
      }
    };
    // Declared before rlk so C++ destroys rlk (unlocking reconnect_mu) BEFORE
    // flushing any queued user on_connection callbacks on every return path.
    struct ConnEventFlushGuard {
      decltype(flush_conn_events)& fn;
      ~ConnEventFlushGuard() { fn(); }
    } conn_flush_guard{flush_conn_events};

    std::unique_lock rlk(state.reconnect_mu);
    bool has_src = false;
    bool src_running = false;
    bool src_connected = false;
    bool is_starting = false;
    bool is_recovering = false;
    bool ctrl_ok = true;

    {
      std::shared_ptr<CameraSource> src =
          SnapshotSourceForHotPath(*state.source_holder);
      if (src) {
        has_src = true;
        src_running = src->IsRunning();
        src_connected = src->IsConnected();
        is_starting = src->IsStarting();
        is_recovering = src->IsRecovering();
        ctrl_ok = src->controls_applied();
      }
    }

    state.source_starting.store(is_starting, std::memory_order_release);
    state.source_recovering.store(is_recovering, std::memory_order_release);

    auto emit_conn = [&](ConnectionState cs, std::string_view msg) {
      pending_conn_events.push_back(PendingConnEvent{cs, std::string(msg)});
    };

    auto on_connected = [&]() {
      state.source_connected_seen = true;
      state.source_connected.store(true, std::memory_order_release);
      state.stalled_state.store(false, std::memory_order_release);
      state.controls_applied.store(ctrl_ok, std::memory_order_relaxed);
      if (!ctrl_ok) {
        state.control_failures.fetch_add(1, std::memory_order_relaxed);
      }
      emit_conn(ConnectionState::kConnected, "");
      if (state.opened_once) {
        state.reconnects.fetch_add(1, std::memory_order_relaxed);
      }
      state.opened_once = true;
      if (state.awaiting_first_frame.load(std::memory_order_acquire)) {
        state.last_frame_rx_ns.store(now_ns, std::memory_order_release);
      }
    };

    bool connect_timed_out = false;
    const int64_t max_recovery_grace_ns =
        std::max(kDefaultMaxRecoveryGraceNs, state.startup_grace_ns);
    if (is_recovering) {
      if (state.recovery_started_ns <= 0) {
        state.recovery_started_ns = now_ns;
      } else if (now_ns > state.recovery_started_ns &&
                 (now_ns - state.recovery_started_ns) >=
                     max_recovery_grace_ns) {
        // Source wedged in IsRecovering(): cap grace and force clean recreate.
        is_recovering = false;
        state.source_recovering.store(false, std::memory_order_release);
        connect_timed_out = true;
        state.stalled_state.store(true, std::memory_order_release);
        state.stalls.fetch_add(1, std::memory_order_relaxed);
        emit_conn(ConnectionState::kError,
                  "camera recovery exceeded timeout");
        src_running = false;
      }
    } else if (src_connected && !is_starting) {
      state.recovery_started_ns = 0;
    }

    if (has_src && !state.source_connected_seen && src_running) {
      if (src_connected) {
        on_connected();
      } else if (is_recovering) {
        state.connect_started_ns = now_ns;
        return false;
      } else {
        const int64_t connect_limit = std::max(
            state.frame_timeout_ns,
            is_starting ? state.startup_grace_ns : state.first_frame_timeout_ns);
        if (now_ns >= state.connect_started_ns &&
            now_ns - state.connect_started_ns >= connect_limit) {
          connect_timed_out = true;
          state.stalled_state.store(true, std::memory_order_release);
          state.stalls.fetch_add(1, std::memory_order_relaxed);
          emit_conn(ConnectionState::kError,
                    "camera did not connect within timeout");
          src_running = false;
        } else {
          return false;
        }
      }
    }

    if (has_src && state.source_connected_seen && src_running && !src_connected) {
      state.source_connected.store(false, std::memory_order_release);
      state.source_connected_seen = false;
      state.connect_started_ns = now_ns;
      state.awaiting_first_frame.store(true, std::memory_order_release);
      state.last_frame_rx_ns.store(now_ns, std::memory_order_release);
      state.mailbox.DiscardReady();
      return false;
    }

    if (is_recovering) {
      state.awaiting_first_frame.store(true, std::memory_order_release);
      state.last_frame_rx_ns.store(now_ns, std::memory_order_release);
    }

    const int64_t last_rx = state.last_frame_rx_ns.load(std::memory_order_acquire);
    const bool awaiting = state.awaiting_first_frame.load(std::memory_order_acquire);
    const int64_t silence_limit =
        awaiting
            ? std::max(state.frame_timeout_ns,
                       is_starting ? state.startup_grace_ns
                                   : state.first_frame_timeout_ns)
            : state.frame_timeout_ns;
    const bool stalled = has_src && !is_recovering &&
                         state.source_connected.load(std::memory_order_acquire) &&
                         last_rx > 0 && now_ns >= last_rx &&
                         (now_ns - last_rx) >= silence_limit;
    state.stalled_state.store(stalled || connect_timed_out,
                              std::memory_order_release);
    if (stalled) {
      state.stalls.fetch_add(1, std::memory_order_relaxed);
      emit_conn(ConnectionState::kDisconnected,
                "no frame within frame_timeout");
      src_running = false;
    }

    if (!has_src || !src_running || !src_connected) {
      const bool was_connected =
          state.source_connected.exchange(false, std::memory_order_acq_rel);
      std::shared_ptr<SourceHolder> detached_old;
      if (has_src) {
        if (was_connected && !stalled) {
          emit_conn(ConnectionState::kDisconnected, "capture stopped");
        } else if (!was_connected && !connect_timed_out &&
                   state.source_reports.load(std::memory_order_relaxed) ==
                       state.open_reports) {
          emit_conn(ConnectionState::kError, "capture stopped before connecting");
        }
        {
          std::lock_guard slk(state.source_holder->mu);
          detached_old = DetachSourceHolderLocked(*state.source_holder);
        }
        state.source_connected_seen = false;
        state.recovery_started_ns = 0;
        state.source_starting.store(false, std::memory_order_release);
        state.source_recovering.store(false, std::memory_order_release);
      }
      state.mailbox.DiscardReady();

      // Stop the detached source with a bounded wait outside both
      // source_holder->mu and reconnect_mu so a wedged driver never blocks
      // GetStats(), WithSource(), DetachSource(), or Stop().
      if (detached_old) {
        rlk.unlock();
        flush_conn_events();
        StopSourceBounded(detached_old, state.default_stop_timeout_ms);
        if (state.stop_requested.load(std::memory_order_acquire) ||
            !state.enabled.load(std::memory_order_acquire)) {
          return false;
        }
        if (refresh_clock_after_stop) {
          now_ns = std::max(now_ns, state.NowNs());
        }
        rlk.lock();
        if (state.stop_requested.load(std::memory_order_acquire) ||
            !state.enabled.load(std::memory_order_acquire)) {
          return false;
        }
        {
          std::lock_guard slk(state.source_holder->mu);
          if (state.source_holder->source != nullptr) {
            return false;
          }
        }
      }

      if (!state.source_factory || now_ns < state.retry_at_ns) {
        return false;
      }

      std::unique_ptr<CameraSource> new_src;
      try {
        new_src = state.source_factory(state.source_config);
      } catch (const std::exception& e) {
        emit_conn(ConnectionState::kError, e.what());
        new_src.reset();
      }
      state.retry_at_ns = now_ns + state.retry_delay_ns;
      state.retry_delay_ns =
          std::min(state.retry_delay_ns * 2, state.max_retry_ns);
      if (!new_src) {
        emit_conn(ConnectionState::kError, "no capture source available");
        return false;
      }

      state.mailbox.Reserve(static_cast<size_t>(state.source_config.width) *
                            state.source_config.height);
      auto active = state.BindSourceCallbacks(*new_src);

      std::shared_ptr<CameraSource> shared_src(std::move(new_src));
      bool install_aborted = false;
      {
        std::lock_guard slk(state.source_holder->mu);
        if (state.stop_requested.load(std::memory_order_acquire) ||
            !state.enabled.load(std::memory_order_acquire) ||
            state.source_holder->source != nullptr) {
          install_aborted = true;
        } else {
          state.open_reports =
              state.source_reports.load(std::memory_order_relaxed);
          state.awaiting_first_frame.store(true, std::memory_order_release);
          state.last_frame_rx_ns.store(now_ns, std::memory_order_release);
          state.source_starting.store(true, std::memory_order_release);
          {
            std::lock_guard plk(state.source_holder->ptr_mu);
            state.source_holder->source = shared_src;
          }
          state.source_holder->source_active = std::move(active);
        }
      }
      if (install_aborted) {
        active->store(false, std::memory_order_release);
        return false;
      }

      // Invoke Start() outside both source_holder->mu and reconnect_mu so a
      // synchronous ConnectionCallback can safely re-enter runner APIs.
      rlk.unlock();
      flush_conn_events();
      const bool started = shared_src->Start() && shared_src->IsRunning();
      if (refresh_clock_after_stop) {
        now_ns = std::max(now_ns, state.NowNs());
      }
      rlk.lock();

      bool still_attached = false;
      bool new_src_connected = false;
      std::shared_ptr<SourceHolder> failed_start_holder;
      {
        std::lock_guard slk(state.source_holder->mu);
        still_attached = (state.source_holder->source == shared_src);
        if (still_attached) {
          if (!started ||
              state.stop_requested.load(std::memory_order_acquire) ||
              !state.enabled.load(std::memory_order_acquire)) {
            state.source_starting.store(false, std::memory_order_release);
            failed_start_holder =
                DetachSourceHolderLocked(*state.source_holder);
          } else {
            state.source_starting.store(
                shared_src->IsStarting(), std::memory_order_release);
            if (shared_src->IsConnected()) {
              ctrl_ok = shared_src->controls_applied();
              new_src_connected = true;
            }
          }
        } else if (started || shared_src->IsRunning()) {
          failed_start_holder = std::make_shared<SourceHolder>();
          failed_start_holder->source = shared_src;
        }
      }
      if (!still_attached || !started || failed_start_holder) {
        if (!started && still_attached) {
          state.controls_applied.store(false, std::memory_order_relaxed);
          state.retry_at_ns = std::max(state.retry_at_ns,
                                       now_ns + state.retry_delay_ns);
        }
        if (failed_start_holder) {
          rlk.unlock();
          flush_conn_events();
          StopSourceBounded(failed_start_holder, state.default_stop_timeout_ms);
        }
        return false;
      }
      state.stalled_state.store(false, std::memory_order_release);
      state.started_ns.store(now_ns, std::memory_order_release);
      state.connect_started_ns = now_ns;
      if (state.awaiting_first_frame.load(std::memory_order_acquire)) {
        state.last_frame_rx_ns.store(now_ns, std::memory_order_release);
      }
      if (new_src_connected) {
        on_connected();
      }
      return false;
    }
  }

  const bool processed = ProcessPendingFrameImpl(state, now_ns, out);
  if (processed && state.manage_source_reconnect) {
    std::lock_guard rlk(state.reconnect_mu);
    state.retry_delay_ns = state.first_retry_ns;
    state.retry_at_ns = now_ns + state.retry_delay_ns;
  }
  return processed;
}

bool CameraRunner::ProcessPendingFrameImpl(WorkerState& state, int64_t now_ns,
                                           CameraRunnerUpdate* out) {
  const Frame* f = state.mailbox.TakeNewest();
  if (!f) return false;

  const uint32_t fw = f->width();
  const uint32_t fh = f->height();
  bool dim_changed = false;
  {
    std::lock_guard lk(state.stats_mu);
    if (fw != state.last_dim_w || fh != state.last_dim_h) {
      state.last_dim_w = fw;
      state.last_dim_h = fh;
      dim_changed = true;
    }
  }
  if (dim_changed) {
    DimensionChangeCallback dim_cb;
    {
      std::lock_guard clk(state.callbacks->mu);
      if (!state.callbacks->cleared) {
        dim_cb = state.callbacks->on_dimension_change;
      }
    }
    if (dim_cb) dim_cb(fw, fh);
  }

  const auto pcfg = state.pipeline->GetConfigSnapshot();
  const int64_t effective_capture_ns = ComputeEffectiveCaptureNs(
      *f, pcfg.camera_model.readout_time_s, pcfg.latency_offset_ms,
      pcfg.correct_capture_midpoint);

  std::optional<gpu_apriltags::ImuPrior> imu_prior;
  {
    ImuLookupFn imu_fn;
    {
      std::lock_guard clk(state.callbacks->mu);
      if (!state.callbacks->cleared) {
        imu_fn = state.callbacks->imu_lookup;
      }
    }
    if (imu_fn) {
      imu_prior = imu_fn(effective_capture_ns);
    }
  }
  const uint64_t rejected_before = state.pipeline->frame_size_rejected_count();
  auto res = state.pipeline->ProcessFrame(*f, imu_prior ? &(*imu_prior) : nullptr);
  const uint64_t rejected_after = state.pipeline->frame_size_rejected_count();
  if (rejected_after > rejected_before) {
    const uint64_t prev_p =
        state.pipeline_drops_seen.load(std::memory_order_relaxed);
    if (rejected_after > prev_p) {
      state.mailbox.CountDropped(rejected_after - prev_p);
      state.pipeline_drops_seen.store(rejected_after, std::memory_order_relaxed);
    }
  }

  if (state.stop_requested.load(std::memory_order_acquire)) {
    return false;
  }

  bool src_connected = true;
  bool src_starting = false;
  bool src_recovering = false;
  bool ctrl_applied = true;
  bool src_shared_clock = true;
  double neg_fps = kFallbackNegotiatedFps;
  uint64_t src_dropped = 0;
  CameraFault fault = CameraFault::kNone;
  std::string fault_msg;
  bool run_blur_ae = false;
  CameraControls blur_ae_cur_ctrl{};
  ControlCapabilities blur_ae_caps{};
  uint64_t retired_drops = 0;
  std::shared_ptr<CameraSource> src_snap =
      SnapshotSourceForHotPath(*state.source_holder, &retired_drops);
  src_dropped =
      retired_drops + (src_snap ? src_snap->dropped_frames() : 0ULL);
  if (src_snap) {
    src_connected = src_snap->IsConnected();
    src_starting = src_snap->IsStarting();
    src_recovering = src_snap->IsRecovering();
    ctrl_applied = src_snap->controls_applied();
    src_shared_clock = src_snap->shared_clock();
    neg_fps = src_snap->NegotiatedMode().fps;
    fault = src_snap->fault();
    fault_msg = src_snap->fault_message();
    if (src_connected) {
      blur_ae_cur_ctrl = src_snap->GetControls();
      if (blur_ae_cur_ctrl.blur_capped_ae) {
        blur_ae_caps = src_snap->GetControlCapabilities();
        run_blur_ae = blur_ae_caps.manual_exposure_supported;
      }
    }
  }

  // Run motion-blur-capped auto-exposure off source/config locks (<= 4 Hz).
  // When Start()'s background worker is active, offload the slow UVC EP0
  // SetControls() call onto the single-slot coalescing ControlWorkerLoop so
  // frame processing never stalls; when ProcessPendingFrame() is called
  // directly without Start(), apply synchronously for deterministic unit tests.
  if (run_blur_ae) {
    std::optional<CameraControls> next_ctrl;
    {
      std::lock_guard blk(state.blur_ae_mu);
      next_ctrl = state.blur_ae.Step(*f, blur_ae_cur_ctrl, blur_ae_caps, now_ns,
                                     &res.tags);
    }
    if (next_ctrl.has_value()) {
      if (state.async_ctrl_enabled.load(std::memory_order_acquire)) {
        {
          std::lock_guard clk(state.ctrl_mu);
          if (!state.ctrl_stop) {
            state.ctrl_pending = WorkerState::PendingControlRequest{
                .target_source = src_snap,
                .expected_prev_ctrl = blur_ae_cur_ctrl,
                .next_ctrl = *next_ctrl,
            };
          }
        }
        state.ctrl_cv.notify_one();
      } else {
        state.ApplyBlurAeControlsWithCas(src_snap, blur_ae_cur_ctrl, *next_ctrl,
                                         &ctrl_applied);
      }
    }
  }

  const bool frame_shared_clock =
      (f->metadata().clock_domain == ClockDomain::kHostMonotonic) &&
      src_shared_clock;

  const uint64_t processed_total =
      state.frames_processed.fetch_add(1, std::memory_order_relaxed) + 1;
  if (res.success) {
    state.frames_succeeded.fetch_add(1, std::memory_order_relaxed);
  }
  const uint64_t captured_total =
      state.frames_captured.load(std::memory_order_relaxed);
  const uint64_t dropped_total = state.mailbox.dropped() + src_dropped;

  double fps_val = 0.0;
  std::string cam_name;
  {
    std::lock_guard lk(state.stats_mu);
    cam_name = state.camera_name_override;
    if (processed_total == 1 || state.last_fps_window_ns == 0) {
      state.last_fps_window_ns = now_ns;
      state.last_fps_frames = processed_total;
      state.fps_window_valid = false;
    } else {
      const int64_t dt_ns = now_ns - state.last_fps_window_ns;
      if (dt_ns >= kFpsMeasurementWindowNs) {
        state.actual_fps =
            static_cast<double>(processed_total - state.last_fps_frames) /
            (static_cast<double>(dt_ns) * kSecondsPerNs);
        state.last_fps_window_ns = now_ns;
        state.last_fps_frames = processed_total;
        state.fps_window_valid = true;
      }
    }
    fps_val = state.actual_fps;
  }

  if (!cam_name.empty()) {
    res.camera_name = cam_name;
  }

  CameraRunnerUpdate update;
  update.result = std::move(res);
  update.frames_captured = captured_total;
  update.frames_processed = processed_total;
  update.dropped_frames = dropped_total;
  update.actual_fps = fps_val;
  update.negotiated_fps = neg_fps;
  update.received_ns = now_ns;
  update.shared_clock = frame_shared_clock;
  update.source_connected = src_connected;
  update.source_starting = src_starting;
  update.source_recovering = src_recovering;
  update.controls_applied = ctrl_applied;
  update.fault = fault;
  update.fault_message = std::move(fault_msg);
  update.frame = std::make_shared<const Frame>(*f);

  {
    std::lock_guard lk(state.stats_mu);
    state.latest_update = update;
  }

  {
    std::shared_ptr<FrameRecorder> rec;
    bool do_rec = false;
    FrameUpdateCallback update_cb;
    {
      std::lock_guard clk(state.callbacks->mu);
      if (!state.callbacks->cleared) {
        do_rec = state.callbacks->auto_record;
        rec = state.callbacks->recorder;
        update_cb = state.callbacks->on_update;
      }
    }
    if (do_rec && rec) {
      rec->MaybeRecord(*f, update.result, pcfg, std::nullopt);
    }
    rec.reset();
    if (update_cb) {
      update_cb(update);
    }
  }
  if (out) {
    *out = std::move(update);
  }
  return true;
}

bool CameraRunner::IsStarting() const {
  if (state_->source_starting.load(std::memory_order_acquire)) return true;
  auto src = SnapshotSourceForHotPath(*state_->source_holder);
  return src && src->IsStarting();
}

bool CameraRunner::IsRecovering() const {
  if (state_->source_recovering.load(std::memory_order_acquire)) return true;
  auto src = SnapshotSourceForHotPath(*state_->source_holder);
  return src && src->IsRecovering();
}

bool CameraRunner::IsStalled(int64_t now_ns) const {
  if (IsRecovering()) return false;
  if (state_->stalled_state.load(std::memory_order_acquire)) return true;
  if (!state_->enabled.load(std::memory_order_acquire)) return false;
  auto src = SnapshotSourceForHotPath(*state_->source_holder);
  if (!src) return false;
  const bool connected = src->IsConnected();
  const bool is_starting = src->IsStarting();
  if (!connected) return false;
  const int64_t last_rx = state_->last_frame_rx_ns.load(std::memory_order_acquire);
  const int64_t ref_ns =
      (last_rx > 0) ? last_rx : state_->started_ns.load(std::memory_order_acquire);
  if (ref_ns <= 0 || now_ns <= ref_ns) return false;
  const bool awaiting = state_->awaiting_first_frame.load(std::memory_order_acquire);
  const int64_t limit =
      awaiting
          ? std::max(state_->frame_timeout_ns,
                     is_starting ? state_->startup_grace_ns
                                 : state_->first_frame_timeout_ns)
          : state_->frame_timeout_ns;
  return (now_ns - ref_ns) >= limit;
}

CameraRunnerStats CameraRunner::GetStats() const {
  CameraRunnerStats s;
  s.frames_captured = state_->frames_captured.load(std::memory_order_relaxed);
  s.frames_processed = state_->frames_processed.load(std::memory_order_relaxed);
  s.frames_succeeded = state_->frames_succeeded.load(std::memory_order_relaxed);
  s.stalls = state_->stalls.load(std::memory_order_relaxed);
  s.reconnects = state_->reconnects.load(std::memory_order_relaxed);
  s.control_failures = state_->control_failures.load(std::memory_order_relaxed);
  s.started_ns = state_->started_ns.load(std::memory_order_acquire);
  s.last_frame_rx_ns = state_->last_frame_rx_ns.load(std::memory_order_acquire);

  uint64_t retired_drops = 0;
  auto src = SnapshotSourceForHotPath(*state_->source_holder, &retired_drops);
  const uint64_t src_dropped =
      retired_drops + (src ? src->dropped_frames() : 0ULL);
  if (src) {
    s.has_source = true;
    s.running = src->IsRunning();
    s.connected = src->IsConnected();
    s.starting = src->IsStarting();
    s.recovering = src->IsRecovering();
    s.controls_applied = src->controls_applied();
    s.shared_clock = src->shared_clock();
    s.clock_domain = src->clock_domain();
    s.negotiated_mode = src->NegotiatedMode();
    s.device_id = src->device_id();
    s.fault = src->fault();
    s.fault_message = src->fault_message();
  }
  s.dropped_frames = state_->mailbox.dropped() + src_dropped;
  {
    std::lock_guard lk(state_->stats_mu);
    s.actual_fps = state_->actual_fps;
  }
  s.stalled = IsStalled(state_->NowNs());
  return s;
}

std::optional<CameraRunnerUpdate> CameraRunner::LatestUpdate() const {
  std::lock_guard lk(state_->stats_mu);
  return state_->latest_update;
}

uint64_t CameraRunner::frames_captured() const noexcept {
  return state_->frames_captured.load(std::memory_order_relaxed);
}

uint64_t CameraRunner::frames_processed() const noexcept {
  return state_->frames_processed.load(std::memory_order_relaxed);
}

uint64_t CameraRunner::dropped_frames() const noexcept {
  uint64_t retired_drops = 0;
  auto src = SnapshotSourceForHotPath(*state_->source_holder, &retired_drops);
  const uint64_t src_dropped =
      retired_drops + (src ? src->dropped_frames() : 0ULL);
  return state_->mailbox.dropped() + src_dropped;
}

double CameraRunner::actual_fps() const noexcept {
  std::lock_guard lk(state_->stats_mu);
  return state_->actual_fps;
}

int64_t CameraRunner::started_ns() const noexcept {
  return state_->started_ns.load(std::memory_order_acquire);
}

int64_t CameraRunner::last_frame_rx_ns() const noexcept {
  return state_->last_frame_rx_ns.load(std::memory_order_acquire);
}

}  // namespace vision
