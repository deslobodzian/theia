#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>

#include "core/camera_source.hpp"
#include "core/detector.hpp"
#include "core/frame.hpp"
#include "core/recording.hpp"
#include "core/time.hpp"
#include "gpu_apriltags/pose.hpp"

namespace vision {

// Default CameraRunner stall, startup grace, reconnect backoff, and shutdown
// timeouts.
inline constexpr int64_t kDefaultCameraFrameTimeoutNs = kStaleFrameThresholdNs;
inline constexpr int64_t kDefaultFirstFrameTimeoutNs = 3LL * kNsPerS;
inline constexpr int64_t kDefaultStartupGraceNs = 5LL * kNsPerS;
inline constexpr int64_t kDefaultFirstRetryNs = 100LL * kNsPerMs;
inline constexpr int64_t kDefaultMaxRetryNs = 1LL * kNsPerS;
// Upper bound on continuous IsRecovering() grace before forcing a teardown so
// a source wedged in recovering state cannot mask stalls indefinitely.
inline constexpr int64_t kDefaultMaxRecoveryGraceNs = 15LL * kNsPerS;
inline constexpr int kDefaultCameraStopTimeoutMs = 4000;

struct CameraRunnerUpdate {
  FrameResult result;
  uint64_t frames_captured{0};
  uint64_t frames_processed{0};
  uint64_t dropped_frames{0};
  double actual_fps{0.0};
  double negotiated_fps{0.0};
  int64_t received_ns{0};
  bool shared_clock{true};
  bool source_connected{false};
  bool source_starting{false};
  bool source_recovering{false};
  bool controls_applied{true};
  CameraFault fault{CameraFault::kNone};
  std::string fault_message;
  std::shared_ptr<const Frame> frame;
};

struct CameraRunnerStats {
  uint64_t frames_captured{0};
  uint64_t frames_processed{0};
  uint64_t frames_succeeded{0};
  uint64_t dropped_frames{0};
  double actual_fps{0.0};
  uint64_t stalls{0};
  uint64_t reconnects{0};
  uint64_t control_failures{0};
  bool controls_applied{true};
  bool stalled{false};
  bool starting{false};
  bool recovering{false};
  bool connected{false};
  bool running{false};
  bool has_source{false};
  bool shared_clock{true};
  ClockDomain clock_domain{ClockDomain::kHostMonotonic};
  CameraMode negotiated_mode{};
  std::string device_id;
  CameraFault fault{CameraFault::kNone};
  std::string fault_message;
  int64_t started_ns{0};
  int64_t last_frame_rx_ns{0};
};

// Shared per-camera execution engine owning CameraSource lifecycle,
// FrameMailbox, VisionPipeline, exposure-midpoint IMU lookup, FPS/drop/stall
// tracking, optional FrameRecorder hook, and bounded Stop() shutdown.
//
// Usable in both:
//   - Managed background worker mode: Start() / Stop(timeout_ms) + OnFrameUpdate
//   - Deterministic / custom-loop mode: RunStepOnce(now_ns) / ProcessPendingFrame(now_ns)
class CameraRunner {
 public:
  using ClockFn = std::function<int64_t()>;
  using ImuLookupFn = std::function<std::optional<gpu_apriltags::ImuPrior>(
      int64_t effective_capture_ns)>;
  using SourceFactory =
      std::function<std::unique_ptr<CameraSource>(const CameraSourceConfig&)>;
  using FrameUpdateCallback = std::function<void(const CameraRunnerUpdate&)>;
  using DimensionChangeCallback =
      std::function<void(uint32_t width, uint32_t height)>;
  using ConnectionEventCallback =
      std::function<void(ConnectionState state, std::string_view message)>;

  struct Config {
    PipelineConfig pipeline_config{};
    std::shared_ptr<DetectorBackend> custom_backend{};
    CameraSourceConfig source_config{};
    SourceFactory source_factory{};
    std::unique_ptr<CameraSource> initial_source{};
    ClockFn clock_fn{};
    ImuLookupFn imu_lookup{};
    std::shared_ptr<FrameRecorder> recorder{};
    bool auto_record{false};
    bool enabled{true};
    bool manage_source_reconnect{false};
    int64_t frame_timeout_ns{kDefaultCameraFrameTimeoutNs};
    int64_t first_frame_timeout_ns{kDefaultFirstFrameTimeoutNs};
    int64_t startup_grace_ns{kDefaultStartupGraceNs};
    int64_t first_retry_ns{kDefaultFirstRetryNs};
    int64_t max_retry_ns{kDefaultMaxRetryNs};
    int stop_timeout_ms{kDefaultCameraStopTimeoutMs};
    ThreadInitHook on_worker_start{};
  };

  struct SourceHolder {
    std::mutex mu;
    // Leaf mutex (strict order: mu -> ptr_mu; never held across source I/O)
    // enabling lock-free-of-UVC-I/O snapshots of `source` and
    // `retired_source_drops` on the frame-processing hot path.
    std::mutex ptr_mu;
    std::shared_ptr<CameraSource> source;
    std::shared_ptr<std::atomic<bool>> source_active;
    std::atomic<bool> stop_wedged{false};
    uint64_t retired_source_drops{0};
  };

  // Takes Config by rvalue reference so moved-from std::function members are
  // explicitly cleared after transfer (avoiding libc++ SBO clone retention).
  explicit CameraRunner(Config&& config);
  ~CameraRunner();

  CameraRunner(const CameraRunner&) = delete;
  CameraRunner& operator=(const CameraRunner&) = delete;

  // Managed background worker lifecycle.
  bool Start();
  // Non-blocking signal requesting background worker and RunStepOnce() callers
  // to stop promptly without waiting on hardware teardown.
  void RequestStop() noexcept;
  // Stops source & joins worker within `timeout_ms` (< 0 uses
  // config.stop_timeout_ms). Clears all caller callbacks under lock before
  // returning; if a hardware driver wedges inside Stop(), detaches only the
  // SourceHolder (and worker state if blocked) without retaining callbacks.
  void Stop(int timeout_ms = -1);
  bool IsRunning() const noexcept;

  // Deterministic / synchronous step execution.
  bool RunStepOnce(int64_t now_ns, CameraRunnerUpdate* out = nullptr);
  bool ProcessPendingFrame(int64_t now_ns, CameraRunnerUpdate* out = nullptr);
  bool PublishFrame(const Frame& frame);

  // Source attachment & thread-safe source inspection/mutation.
  bool AttachSource(std::unique_ptr<CameraSource> source,
                    bool start_if_enabled = true);
  void DetachSource(int stop_timeout_ms = -1);
  bool HasSource() const;

  template <typename Fn>
  auto WithSource(Fn&& fn)
      -> decltype(fn(static_cast<CameraSource*>(nullptr))) {
    auto holder = source_holder();
    std::lock_guard lock(holder->mu);
    return fn(holder->source.get());
  }

  template <typename Fn>
  auto WithSource(Fn&& fn) const
      -> decltype(fn(static_cast<const CameraSource*>(nullptr))) {
    auto holder = source_holder();
    std::lock_guard lock(holder->mu);
    return fn(holder->source.get());
  }

  // Invokes `fn` on a reference-counted snapshot of the attached CameraSource
  // WITHOUT holding `SourceHolder::mu`, so blocking driver calls (SetMode,
  // SetControls, Start, Stop) never stall hot-path readers or other threads.
  template <typename Fn>
  auto WithSourceSnapshot(Fn&& fn)
      -> decltype(fn(static_cast<CameraSource*>(nullptr))) {
    auto holder = source_holder();
    std::shared_ptr<CameraSource> snap;
    {
      std::lock_guard plk(holder->ptr_mu);
      snap = holder->source;
    }
    return fn(snap.get());
  }

  template <typename Fn>
  auto WithSourceSnapshot(Fn&& fn) const
      -> decltype(fn(static_cast<const CameraSource*>(nullptr))) {
    auto holder = source_holder();
    std::shared_ptr<CameraSource> snap;
    {
      std::lock_guard plk(holder->ptr_mu);
      snap = holder->source;
    }
    return fn(snap.get());
  }

  // Runtime configuration & callbacks.
  std::shared_ptr<VisionPipeline> pipeline() const noexcept;
  void SetEnabled(bool enabled);
  bool is_enabled() const noexcept;
  void SetAutoRecord(bool auto_record);
  void SetRecorder(std::shared_ptr<FrameRecorder> recorder,
                   bool auto_record = true);
  void SetImuLookup(ImuLookupFn imu_lookup);
  void SetClockFn(ClockFn clock_fn);
  void SetOnFrameUpdate(FrameUpdateCallback callback);
  void SetOnDimensionChange(DimensionChangeCallback callback);
  void SetOnConnectionEvent(ConnectionEventCallback callback);
  void SetPipelineCameraName(std::string name);
  void ResetBlurCappedExposure();

  // Grace, stall, and telemetry snapshots.
  bool IsStarting() const;
  bool IsRecovering() const;
  bool IsStalled(int64_t now_ns) const;
  CameraRunnerStats GetStats() const;
  std::optional<CameraRunnerUpdate> LatestUpdate() const;
  uint64_t frames_captured() const noexcept;
  uint64_t frames_processed() const noexcept;
  uint64_t dropped_frames() const noexcept;
  double actual_fps() const noexcept;
  int64_t started_ns() const noexcept;
  int64_t last_frame_rx_ns() const noexcept;

 private:
  struct WorkerState;

  std::shared_ptr<SourceHolder> source_holder() const noexcept;
  static void WorkerLoop(std::shared_ptr<WorkerState> state);
  static void ControlWorkerLoop(std::shared_ptr<WorkerState> state);
  static bool RunStepOnceImpl(WorkerState& state, int64_t now_ns,
                              CameraRunnerUpdate* out,
                              bool refresh_clock_after_stop = false);
  static bool ProcessPendingFrameImpl(WorkerState& state, int64_t now_ns,
                                      CameraRunnerUpdate* out);

  mutable std::mutex lifecycle_mu_;
  std::shared_ptr<WorkerState> state_;
  std::thread worker_thread_;
  std::thread ctrl_thread_;
  std::atomic<bool> running_{false};
};

}  // namespace vision
