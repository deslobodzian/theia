#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/capture/camera_factory.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "core/recording.hpp"
#include "core/time.hpp"
#include "geometry/geometry_generated.h"
#include "sim/topics.h"
#include "talOS/node/node.h"
#include "talOS/process/process.h"
#include "talos_vision/vision_generated.h"

namespace talos_vision {

// Reusable talOS camera node built on top of @vision//core.
// Publishes geometry::PoseObservation on /<name>/state and vision::VisionStatus
// on /<name>/status. Compatible with both standalone talos_vision TOML and
// 2026-robot subsystem TOML schemas.
//
// Construction is pure configuration & validation (never opens hardware or
// compiles Metal shaders so `--describe` is instant and side-effect-free).
class CameraNode {
 public:
  using SourceFactory = std::function<std::unique_ptr<vision::CameraSource>(
      const vision::CameraSourceConfig&)>;

  explicit CameraNode(talos::Node& node,
                      std::optional<vision::FieldLayout> layout_override = {},
                      SourceFactory source_factory = {})
      : node_(node),
        simulated_(node.simulation() && !source_factory),
        source_factory_(std::move(source_factory)),
        state_(node.publish<geometry::PoseObservation>("state")),
        status_(node.publish<vision::VisionStatus>("status")) {
    if (simulated_) {
      truth_.emplace(node.subscribe<geometry::OdometrySample>(
          sim::topics::kState, {.optional = true}));
    }

    vision::PipelineConfig cfg;
    cfg.camera_id = static_cast<uint32_t>(node.param<int>("camera.id", 0));
    cfg.camera_name = std::string(node.name());

    // Support both top-level `backend` (2026-robot vision.toml) and
    // `detector.backend` (standalone schema).
    const std::string det_backend =
        node.param<std::string>("detector.backend", "auto");
    cfg.detector.backend = node.param<std::string>("backend", det_backend);
    cfg.detector.family = node.param<std::string>("detector.family", "tag36h11");
    cfg.detector.quad_decimate =
        static_cast<float>(node.param<double>("detector.decimate", 1.0));
    cfg.detector.quad_sigma =
        static_cast<float>(node.param<double>("detector.sigma", 0.0));
    cfg.detector.cpu_threads = node.param<int>("detector.threads", 2);
    cfg.detector.refine_edges = node.param<bool>("detector.refine_edges", true);
    cfg.detector.refine_photometric_interior =
        node.param<bool>("detector.refine_photometric_interior", false);
    cfg.detector.max_hamming = node.param<int>("detector.hamming_threshold", 1);
    cfg.detector.min_decision_margin =
        node.param<double>("detector.min_decision_margin", 25.0);

    const double min_tag_px = node.param<double>("camera.min_tag_px", 12.0);
    cfg.detector.min_tag_px =
        static_cast<uint32_t>(std::clamp(std::lround(min_tag_px), 6L, 200L));

    const int width = node.param<int>("camera.width", 1280);
    const int height = node.param<int>("camera.height", 720);
    const double fx = node.param<double>("camera.fx", 820.0);
    const double fy = node.param<double>("camera.fy", 820.0);
    const double cx = node.param<double>("camera.cx", width * 0.5);
    const double cy = node.param<double>("camera.cy", height * 0.5);
    if (width <= 0 || height <= 0 || !std::isfinite(fx) || fx <= 0.0 ||
        !std::isfinite(fy) || fy <= 0.0 || !std::isfinite(cx) ||
        !std::isfinite(cy)) {
      throw std::invalid_argument(std::string(node.name()) +
                                  ": invalid camera intrinsics or dimensions");
    }

    const std::string dist_model =
        node.param<std::string>("camera.distortion_model", "brown_conrady");
    if (dist_model == "kannala_brandt" || dist_model == "fisheye") {
      cfg.camera_model = gpu_apriltags::CameraModel::make_kannala_brandt(
          fx, fy, cx, cy, width, height, node.param<double>("camera.k1", 0.0),
          node.param<double>("camera.k2", 0.0),
          node.param<double>("camera.k3", 0.0),
          node.param<double>("camera.k4", 0.0));
    } else if (dist_model == "pinhole" || dist_model == "none") {
      cfg.camera_model = gpu_apriltags::CameraModel::make_pinhole(
          fx, fy, cx, cy, width, height);
    } else {
      cfg.camera_model = gpu_apriltags::CameraModel::make_brown_conrady(
          fx, fy, cx, cy, width, height, node.param<double>("camera.k1", 0.0),
          node.param<double>("camera.k2", 0.0),
          node.param<double>("camera.p1", 0.0),
          node.param<double>("camera.p2", 0.0),
          node.param<double>("camera.k3", 0.0));
    }

    // Support 2026-robot `[camera]` extrinsics (`camera.x_m..yaw_rad`) with
    // seamless fallback to `[mount]` (`mount.x_m..yaw_rad`).
    cfg.extrinsics.x_m = node.param<double>(
        "camera.x_m", node.param<double>("mount.x_m", 0.25));
    cfg.extrinsics.y_m = node.param<double>(
        "camera.y_m", node.param<double>("mount.y_m", 0.0));
    cfg.extrinsics.z_m = node.param<double>(
        "camera.z_m", node.param<double>("mount.z_m", 0.50));
    cfg.extrinsics.roll_rad = node.param<double>(
        "camera.roll_rad", node.param<double>("mount.roll_rad", 0.0));
    cfg.extrinsics.pitch_rad = node.param<double>(
        "camera.pitch_rad", node.param<double>("mount.pitch_rad", 0.0));
    cfg.extrinsics.yaw_rad = node.param<double>(
        "camera.yaw_rad", node.param<double>("mount.yaw_rad", 0.0));

    cfg.max_tag_range_m = node.param<double>("camera.max_range_m", 8.0);
    cfg.default_corner_sigma_px = node.param<double>("pixel_std_px", 0.5);
    cfg.floor_z_std_m = node.param<double>("floor_z_std_m", 0.05);
    cfg.floor_tilt_std_rad = node.param<double>("floor_tilt_std_rad", 0.05);
    (void)node.param<double>("huber_delta_px", 2.0);
    rasterize_ = node.param<bool>("rasterize", true);

    cfg.mount_angle_std_rad =
        node.param<double>("camera.mount_angle_std_rad", 0.0175);
    cfg.mount_translation_std_m =
        node.param<double>("camera.mount_translation_std_m", 0.01);
    cfg.min_xy_std_m = node.param<double>("min_xy_std_m", 0.02);
    cfg.min_yaw_std_rad = node.param<double>("min_yaw_std_rad", 0.02);

    // Timestamp midpoint & watchdog parameters (compatible with 2026-robot).
    const double latency_us = node.param<double>("camera.latency_offset_us", 0.0);
    const double readout_us = node.param<double>("camera.readout_us", 0.0);
    const double timeout_us =
        node.param<double>("camera.frame_timeout_us", 500000.0);
    (void)node.param<double>("camera.sim_timestamp_lag_us", 0.0);
    if (!std::isfinite(latency_us) || latency_us < 0.0 ||
        !std::isfinite(readout_us) || readout_us < 0.0 ||
        !std::isfinite(timeout_us) || timeout_us <= 0.0) {
      throw std::invalid_argument(std::string(node.name()) +
                                  ": invalid camera timing parameters");
    }
    latency_offset_ns_ = static_cast<uint64_t>(latency_us * 1000.0);
    readout_ns_ = static_cast<uint64_t>(readout_us * 1000.0);
    frame_timeout_ns_ = static_cast<int64_t>(timeout_us * 1000.0);

    // Sim-only noise/rendering parameters (read so talOS strict key checks pass).
    sim_render_opts_.min_facing_cos =
        node.param<double>("camera.facing_min", 0.20);
    sim_render_opts_.min_tag_edge_px = min_tag_px;
    sim_render_opts_.noise_sigma =
        node.param<double>("camera.sensor_noise_std_gray", 0.0);
    sim_render_opts_.rng_seed =
        static_cast<uint64_t>(std::max<int64_t>(0, node.param<int64_t>("camera.rng_seed", 42)));
    (void)node.param<double>("camera.pixel_noise_std", 0.0);
    (void)node.param<double>("camera.exposure_gain_std", 0.0);

    const double tag_size_m = node.param<double>("tag_size_m", 0.1651);
    const std::string layout_path =
        node.param<std::string>("field_layout_path", "");

    if (layout_override.has_value()) {
      cfg.layout = *layout_override;
    } else if (!layout_path.empty()) {
      std::string err;
      if (!vision::LoadFieldLayoutFromFile(layout_path, tag_size_m, &cfg.layout,
                                           &err)) {
        throw std::runtime_error(std::string(node.name()) + ": " + err);
      }
    } else {
      cfg.layout = vision::MakeDefaultDemoFieldLayout(tag_size_m);
    }

    // Hook talOS background thread scheduling without vision::core depending on talOS.
    cfg.on_thread_start = [](std::string_view) {
      talos::process::ConfigureBackgroundThread();
    };

    source_cfg_.camera_id = cfg.camera_id;
    source_cfg_.name = cfg.camera_name;
    source_cfg_.device_path = node.param<std::string>("camera.device", "");
    source_cfg_.stable_key = source_cfg_.device_path;
    source_cfg_.width = static_cast<uint32_t>(width);
    source_cfg_.height = static_cast<uint32_t>(height);
    source_cfg_.fps = node.param<double>("camera.fps", 60.0);
    source_cfg_.controls.exposure_ms =
        node.param<double>("camera.exposure_ms", 5.0);
    source_cfg_.controls.gain = node.param<double>("camera.gain", 0.0);
    source_cfg_.controls.auto_exposure = node.param<bool>(
        "camera.auto_exposure", source_cfg_.controls.exposure_ms == 0.0);
    source_cfg_.controls.auto_gain =
        node.param<bool>("camera.auto_gain", source_cfg_.controls.gain == 0.0);
    source_cfg_.on_thread_start = cfg.on_thread_start;

    // Optional offline recording params (compatible with 2026-robot vision.toml).
    recording_enabled_ = node.param<bool>("recording.enabled", false);
    recording_sample_hz_ = node.param<double>("recording.sample_hz", 1.0);
    recording_rejected_hz_ = node.param<double>("recording.rejected_hz", 1.0);
    const int64_t rec_max =
        node.param<int64_t>("recording.max_bytes", 268435456LL);
    recording_max_bytes_ = static_cast<uint64_t>(std::max<int64_t>(0, rec_max));

    camera_model_ = cfg.camera_model;
    extrinsics_ = cfg.extrinsics;
    layout_ = cfg.layout;
    // Defer VisionPipeline (and Metal shader init) out of constructor so
    // `--describe` never blocks on GPU initialization!
    pipeline_cfg_ = std::move(cfg);
  }

  ~CameraNode() { StopLiveCapture(); }

  // Exposed for testing deferred initialization and parsed config verification.
  bool pipeline_initialized() const noexcept { return pipeline_ != nullptr; }
  const vision::PipelineConfig& pipeline_config() const noexcept {
    return pipeline_cfg_;
  }
  uint64_t latency_offset_ns() const noexcept { return latency_offset_ns_; }

  void update() {
    const uint64_t now_ns = static_cast<uint64_t>(node_.now().nanos());
    worker_now_ns_.store(static_cast<int64_t>(now_ns),
                         std::memory_order_release);

    if (!started_) {
      started_ = true;
      if (!simulated_) {
        StartLiveCapture();
      }
    }

    if (simulated_) {
      RunSimTick(now_ns);
    } else {
      DrainLiveResults(now_ns);
    }

    const bool healthy =
        simulated_ || (connected_.load(std::memory_order_acquire) &&
                       processed_ > 0);
    status_.send(vision::VisionStatus{
        captured_,
        processed_,
        dropped_ + mailbox_.dropped(),
        frame_period_us_,
        last_latency_us_,
        range_rejected_,
        visible_tags_,
        healthy,
        reconnects_.load(std::memory_order_relaxed),
        stalls_.load(std::memory_order_relaxed),
        control_failures_.load(std::memory_order_relaxed),
        controls_applied_.load(std::memory_order_relaxed),
    });
  }

  static_assert(sizeof(vision::VisionStatus) == 88);
  static_assert(sizeof(geometry::PoseObservation) == 64);

 private:
  // Trivially-copyable, zero-allocation handoff slot between worker and RT update().
  struct CompletedResult {
    bool valid{false};
    bool pose_valid{false};
    uint64_t capture_ns{0};
    vision::TimestampKind timestamp_kind{vision::TimestampKind::kExposure};
    double x_m{0.0};
    double y_m{0.0};
    double yaw_rad{0.0};
    double x_std_m{0.0};
    double y_std_m{0.0};
    double yaw_std_rad{0.0};
    uint32_t tag_count{0};
    uint32_t visible_tags{0};
    uint32_t range_rejected{0};
    uint64_t process_time_us{0};
  };
  static_assert(std::is_trivially_copyable_v<CompletedResult>);

  static constexpr size_t kResultRingCapacity = 8;
  static constexpr int64_t kFirstRetryNs = 100'000'000LL;
  static constexpr int64_t kMaxRetryNs = 1'000'000'000LL;
  static constexpr int64_t kFirstFrameTimeoutNs = 3'000'000'000LL;

  void EnsurePipeline() {
    if (!pipeline_) {
      pipeline_ = std::make_unique<vision::VisionPipeline>(pipeline_cfg_);
    }
  }

  CompletedResult PackResult(const vision::FrameResult& res,
                             vision::TimestampKind ts_kind) const noexcept {
    CompletedResult c;
    c.valid = true;
    c.pose_valid = res.pose.valid;
    c.capture_ns = res.pose.timestamp_ns > 0
                       ? static_cast<uint64_t>(res.pose.timestamp_ns)
                       : 0ULL;
    c.timestamp_kind = ts_kind;
    c.x_m = res.pose.pose_2d.x_m;
    c.y_m = res.pose.pose_2d.y_m;
    c.yaw_rad = res.pose.pose_2d.yaw_rad;
    c.x_std_m = res.pose.x_std_m;
    c.y_std_m = res.pose.y_std_m;
    c.yaw_std_rad = res.pose.yaw_std_rad;
    c.tag_count = res.pose.tag_count;
    c.process_time_us =
        static_cast<uint64_t>(std::max(0.0, res.process_time_us));

    uint32_t valid_count = 0;
    uint32_t range_rej = 0;
    for (const auto& t : res.tags) {
      if (t.valid) {
        ++valid_count;
      } else if (t.reject_reason == "range") {
        ++range_rej;
      }
    }
    c.visible_tags = valid_count;
    c.range_rejected = range_rej;
    return c;
  }

  void RunSimTick(uint64_t now_ns) {
    if (!truth_.has_value() || !truth_->fresh()) return;
    EnsurePipeline();
    const auto& sample = truth_->value();

    const auto T_field_robot = vision::MakeFieldRobotPose(
        sample.pose().x_m(), sample.pose().y_m(), sample.pose().yaw_rad());
    vision::RenderFieldTagsGray8(layout_, camera_model_, extrinsics_,
                                 T_field_robot, sim_pixels_, sim_render_opts_);
    ++captured_;

    vision::FrameMetadata meta;
    meta.camera_id = source_cfg_.camera_id;
    meta.sequence_number = captured_;
    meta.capture_time_ns = static_cast<int64_t>(sample.sample_time_ns());
    meta.width = static_cast<uint32_t>(camera_model_.width);
    meta.height = static_cast<uint32_t>(camera_model_.height);
    meta.stride = meta.width;
    meta.format = vision::PixelFormat::kGray8;
    meta.timestamp_kind = vision::TimestampKind::kExposure;

    const auto frame =
        vision::Frame::Borrowed(meta, sim_pixels_.data(), sim_pixels_.size());
    const auto res = pipeline_->ProcessFrame(frame);
    PublishCompleted(PackResult(res, meta.timestamp_kind), now_ns);
  }

  bool OpenCameraOnWorker(int64_t now_ns) {
    source_ = source_factory_
                  ? source_factory_(source_cfg_)
                  : vision::CreatePlatformCameraSource(source_cfg_);
    if (!source_) return false;

    mailbox_.Reserve(static_cast<size_t>(source_cfg_.width) *
                     source_cfg_.height);
    awaiting_first_frame_.store(true, std::memory_order_release);
    last_rx_ns_.store(now_ns, std::memory_order_release);

    source_->SetFrameCallback([this](const vision::Frame& f) {
      if (!worker_running_.load(std::memory_order_acquire)) return;
      live_captured_.fetch_add(1, std::memory_order_relaxed);
      last_rx_ns_.store(worker_now_ns_.load(std::memory_order_acquire),
                        std::memory_order_release);
      awaiting_first_frame_.store(false, std::memory_order_release);
      mailbox_.Publish(f);
    });
    source_->SetConnectionCallback(
        [this](vision::ConnectionState st, std::string_view) {
          connected_.store(st == vision::ConnectionState::kConnected,
                           std::memory_order_release);
        });

    const bool ok =
        source_->Start() && source_->IsRunning() && source_->IsConnected();
    const bool applied = ok && source_->controls_applied();
    controls_applied_.store(applied, std::memory_order_relaxed);
    if (ok && !applied) {
      control_failures_.fetch_add(1, std::memory_order_relaxed);
    }
    connected_.store(ok, std::memory_order_release);
    if (!ok) {
      source_->Stop();
      source_.reset();
    }
    return ok;
  }

  void StartLiveCapture() {
    if (source_cfg_.device_path.empty() && !source_factory_) return;
    worker_running_.store(true, std::memory_order_release);
    worker_ = std::thread([this]() {
      talos::process::ConfigureBackgroundThread();
      EnsurePipeline();

      bool opened_once = false;
      int64_t retry_at_ns = 0;
      int64_t retry_delay_ns = kFirstRetryNs;

      while (worker_running_.load(std::memory_order_acquire)) {
        const int64_t now_ns =
            std::max<int64_t>(0, worker_now_ns_.load(std::memory_order_acquire));

        // Stall watchdog when connected.
        if (source_ && connected_.load(std::memory_order_acquire)) {
          const int64_t last_rx = last_rx_ns_.load(std::memory_order_acquire);
          const int64_t limit =
              awaiting_first_frame_.load(std::memory_order_acquire)
                  ? std::max(frame_timeout_ns_, kFirstFrameTimeoutNs)
                  : frame_timeout_ns_;
          if (now_ns > last_rx && (now_ns - last_rx) >= limit) {
            stalls_.fetch_add(1, std::memory_order_relaxed);
            connected_.store(false, std::memory_order_release);
            source_->Stop();
            source_.reset();
            mailbox_.DiscardReady();
          }
        }

        // Open or reconnect with bounded exponential backoff (100ms -> 1s).
        if (!source_ || !source_->IsRunning() || !source_->IsConnected()) {
          if (source_) {
            connected_.store(false, std::memory_order_release);
            source_->Stop();
            source_.reset();
            mailbox_.DiscardReady();
          }
          if (now_ns >= retry_at_ns) {
            if (OpenCameraOnWorker(now_ns)) {
              if (opened_once) {
                reconnects_.fetch_add(1, std::memory_order_relaxed);
              }
              opened_once = true;
              retry_delay_ns = kFirstRetryNs;
            } else {
              retry_at_ns = now_ns + retry_delay_ns;
              retry_delay_ns = std::min(retry_delay_ns * 2, kMaxRetryNs);
            }
          }
          std::this_thread::sleep_for(std::chrono::milliseconds(5));
          continue;
        }

        live_dropped_.store(source_->dropped_frames(),
                            std::memory_order_relaxed);

        const vision::Frame* f = mailbox_.TakeNewest();
        if (!f) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }
        const auto res = pipeline_->ProcessFrame(*f);
        const CompletedResult packed =
            PackResult(res, f->metadata().timestamp_kind);
        {
          std::lock_guard lock(result_mu_);
          if (ring_count_ == kResultRingCapacity) {
            ring_head_ = (ring_head_ + 1) % kResultRingCapacity;
            --ring_count_;
            mailbox_.CountDropped(1);
          }
          result_ring_[(ring_head_ + ring_count_) % kResultRingCapacity] = packed;
          ++ring_count_;
        }
      }

      connected_.store(false, std::memory_order_release);
      if (source_) {
        source_->Stop();
        source_.reset();
      }
    });
  }

  void StopLiveCapture() {
    worker_running_.store(false, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
  }

  // Non-blocking, zero-allocation RT drain using try_to_lock + preallocated buffer.
  void DrainLiveResults(uint64_t now_ns) {
    captured_ = live_captured_.load(std::memory_order_relaxed);
    dropped_ = live_dropped_.load(std::memory_order_relaxed);

    size_t count = 0;
    {
      std::unique_lock lock(result_mu_, std::try_to_lock);
      if (lock.owns_lock()) {
        count = ring_count_;
        for (size_t i = 0; i < count; ++i) {
          drained_[i] =
              result_ring_[(ring_head_ + i) % kResultRingCapacity];
        }
        ring_head_ = (ring_head_ + count) % kResultRingCapacity;
        ring_count_ = 0;
      }
    }
    for (size_t i = 0; i < count; ++i) {
      PublishCompleted(drained_[i], now_ns);
    }
  }

  void PublishCompleted(const CompletedResult& c, uint64_t now_ns) {
    ++processed_;
    if (last_frame_ns_ > 0 && now_ns > last_frame_ns_) {
      frame_period_us_ = (now_ns - last_frame_ns_) / 1000ULL;
    }
    last_frame_ns_ = now_ns;
    visible_tags_ = c.visible_tags;
    range_rejected_ += c.range_rejected;

    const uint64_t raw_stamp = c.capture_ns > 0 ? c.capture_ns : now_ns;
    const uint64_t exp_ns =
        (controls_applied_.load(std::memory_order_relaxed) &&
         !source_cfg_.controls.auto_exposure)
            ? static_cast<uint64_t>(
                  std::max(0.0, source_cfg_.controls.exposure_ms) * 1e6)
            : 0ULL;
    const auto midpoint = vision::CaptureMidpoint(
        raw_stamp, c.timestamp_kind, exp_ns, readout_ns_, latency_offset_ns_);
    const bool stamp_valid = midpoint.has_value() && *midpoint <= now_ns;
    const uint64_t age_ns = stamp_valid ? (now_ns - *midpoint) : 0ULL;
    const bool stale =
        !simulated_ && age_ns > static_cast<uint64_t>(frame_timeout_ns_);

    last_latency_us_ =
        stamp_valid ? (age_ns / 1000ULL) : c.process_time_us;

    state_.send(geometry::PoseObservation{
        midpoint.value_or(0ULL),
        geometry::Pose2d{c.x_m, c.y_m, c.yaw_rad},
        c.x_std_m,
        c.y_std_m,
        c.yaw_std_rad,
        c.tag_count,
        c.pose_valid && stamp_valid && !stale,
    });
  }

  talos::Node& node_;
  bool simulated_{false};
  bool rasterize_{true};
  bool started_{false};
  SourceFactory source_factory_;
  talos::Publisher<geometry::PoseObservation> state_;
  talos::Publisher<vision::VisionStatus> status_;
  std::optional<talos::Subscription<geometry::OdometrySample>> truth_;

  vision::CameraSourceConfig source_cfg_{};
  vision::PipelineConfig pipeline_cfg_{};
  gpu_apriltags::CameraModel camera_model_{};
  vision::CameraExtrinsics extrinsics_{};
  vision::FieldLayout layout_{};
  vision::SyntheticRenderOptions sim_render_opts_{};
  std::unique_ptr<vision::VisionPipeline> pipeline_;
  std::vector<uint8_t> sim_pixels_;

  uint64_t latency_offset_ns_{0};
  uint64_t readout_ns_{0};
  int64_t frame_timeout_ns_{500'000'000LL};
  bool recording_enabled_{false};
  double recording_sample_hz_{1.0};
  double recording_rejected_hz_{1.0};
  uint64_t recording_max_bytes_{268435456ULL};

  std::unique_ptr<vision::CameraSource> source_;
  vision::FrameMailbox mailbox_;

  std::mutex result_mu_;
  std::array<CompletedResult, kResultRingCapacity> result_ring_{};
  std::array<CompletedResult, kResultRingCapacity> drained_{};
  size_t ring_head_{0};
  size_t ring_count_{0};

  std::atomic<bool> worker_running_{false};
  std::atomic<bool> connected_{false};
  std::atomic<bool> controls_applied_{true};
  std::atomic<bool> awaiting_first_frame_{true};
  std::atomic<int64_t> worker_now_ns_{0};
  std::atomic<int64_t> last_rx_ns_{0};
  std::atomic<uint64_t> live_captured_{0};
  std::atomic<uint64_t> live_dropped_{0};
  std::atomic<uint64_t> reconnects_{0};
  std::atomic<uint64_t> stalls_{0};
  std::atomic<uint64_t> control_failures_{0};
  std::thread worker_;

  uint64_t captured_{0};
  uint64_t processed_{0};
  uint64_t dropped_{0};
  uint64_t last_frame_ns_{0};
  uint64_t frame_period_us_{0};
  uint64_t last_latency_us_{0};
  uint64_t range_rejected_{0};
  uint32_t visible_tags_{0};
};

}  // namespace talos_vision
