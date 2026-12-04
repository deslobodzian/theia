#pragma once

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "core/capture/camera_factory.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "geometry/geometry_generated.h"
#include "sim/topics.h"
#include "talOS/node/node.h"
#include "talOS/process/process.h"
#include "talos_vision/vision_generated.h"

namespace talos_vision {

// Reusable talOS camera node built on top of @vision//core.
// Publishes geometry::PoseObservation on /<name>/state and vision::VisionStatus
// on /<name>/status. In simulation, subscribes to /sim/state, renders 3D tags
// through the calibrated CameraModel, and runs the real VisionPipeline.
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
    cfg.detector.backend = node.param<std::string>("detector.backend", "auto");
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

    const int width = node.param<int>("camera.width", 1280);
    const int height = node.param<int>("camera.height", 720);
    const double fx = node.param<double>("camera.fx", 820.0);
    const double fy = node.param<double>("camera.fy", 820.0);
    const double cx = node.param<double>("camera.cx", width * 0.5);
    const double cy = node.param<double>("camera.cy", height * 0.5);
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

    cfg.extrinsics.x_m = node.param<double>("mount.x_m", 0.25);
    cfg.extrinsics.y_m = node.param<double>("mount.y_m", 0.0);
    cfg.extrinsics.z_m = node.param<double>("mount.z_m", 0.50);
    cfg.extrinsics.roll_rad = node.param<double>("mount.roll_rad", 0.0);
    cfg.extrinsics.pitch_rad = node.param<double>("mount.pitch_rad", 0.0);
    cfg.extrinsics.yaw_rad = node.param<double>("mount.yaw_rad", 0.0);

    cfg.max_tag_range_m = node.param<double>("camera.max_range_m", 8.0);
    cfg.mount_angle_std_rad =
        node.param<double>("camera.mount_angle_std_rad", 0.0175);
    cfg.mount_translation_std_m =
        node.param<double>("camera.mount_translation_std_m", 0.01);
    cfg.min_xy_std_m = node.param<double>("min_xy_std_m", 0.02);
    cfg.min_yaw_std_rad = node.param<double>("min_yaw_std_rad", 0.02);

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

    // Hook talOS background thread scheduling without vision::core depending on talOS!
    cfg.on_thread_start = [](std::string_view) {
      talos::process::ConfigureBackgroundThread();
    };

    source_cfg_.camera_id = cfg.camera_id;
    source_cfg_.name = cfg.camera_name;
    source_cfg_.device_path = node.param<std::string>("camera.device", "");
    source_cfg_.width = static_cast<uint32_t>(width);
    source_cfg_.height = static_cast<uint32_t>(height);
    source_cfg_.fps = node.param<double>("camera.fps", 60.0);
    source_cfg_.controls.exposure_ms =
        node.param<double>("camera.exposure_ms", 5.0);
    source_cfg_.controls.gain = node.param<double>("camera.gain", 0.0);
    source_cfg_.controls.auto_exposure =
        (source_cfg_.controls.exposure_ms == 0.0);
    source_cfg_.controls.auto_gain = (source_cfg_.controls.gain == 0.0);
    source_cfg_.on_thread_start = cfg.on_thread_start;

    camera_model_ = cfg.camera_model;
    extrinsics_ = cfg.extrinsics;
    layout_ = cfg.layout;
    pipeline_ = std::make_unique<vision::VisionPipeline>(std::move(cfg));
  }

  ~CameraNode() { StopLiveCapture(); }

  void update() {
    const uint64_t now_ns = static_cast<uint64_t>(node_.now().nanos());

    if (!started_) {
      started_ = true;
      if (!simulated_) {
        StartLiveCapture();
      }
    }

    if (simulated_) {
      RunSimTick(now_ns);
    } else {
      DrainLiveResults();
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
        0,
        0,
        controls_applied_.load(std::memory_order_relaxed),
    });
  }

  static_assert(sizeof(vision::VisionStatus) == 88);
  static_assert(sizeof(geometry::PoseObservation) == 64);

 private:
  void RunSimTick(uint64_t now_ns) {
    if (!truth_.has_value() || !truth_->fresh()) return;
    const auto& sample = truth_->value();

    const auto T_field_robot = vision::MakeFieldRobotPose(
        sample.pose().x_m(), sample.pose().y_m(), sample.pose().yaw_rad());
    vision::RenderFieldTagsGray8(layout_, camera_model_, extrinsics_,
                                 T_field_robot, sim_pixels_);
    ++captured_;

    vision::FrameMetadata meta;
    meta.camera_id = source_cfg_.camera_id;
    meta.sequence_number = captured_;
    meta.capture_time_ns = static_cast<int64_t>(sample.sample_time_ns());
    meta.width = static_cast<uint32_t>(camera_model_.width);
    meta.height = static_cast<uint32_t>(camera_model_.height);
    meta.stride = meta.width;
    meta.format = vision::PixelFormat::kGray8;

    const auto frame =
        vision::Frame::Borrowed(meta, sim_pixels_.data(), sim_pixels_.size());
    const auto res = pipeline_->ProcessFrame(frame);
    PublishResult(res, now_ns);
  }

  void StartLiveCapture() {
    if (source_cfg_.device_path.empty() && !source_factory_) return;
    source_ = source_factory_
                  ? source_factory_(source_cfg_)
                  : vision::CreatePlatformCameraSource(source_cfg_);
    if (!source_) return;

    mailbox_.Reserve(static_cast<size_t>(source_cfg_.width) *
                     source_cfg_.height);
    source_->SetFrameCallback([this](const vision::Frame& f) {
      live_captured_.fetch_add(1, std::memory_order_relaxed);
      mailbox_.Publish(f);
    });
    source_->SetConnectionCallback(
        [this](vision::ConnectionState st, std::string_view) {
          connected_.store(st == vision::ConnectionState::kConnected,
                           std::memory_order_release);
        });
    controls_applied_.store(source_->controls_applied(),
                            std::memory_order_relaxed);
    if (!source_->Start()) return;

    worker_running_.store(true, std::memory_order_release);
    worker_ = std::thread([this]() {
      talos::process::ConfigureBackgroundThread();
      while (worker_running_.load(std::memory_order_acquire)) {
        const vision::Frame* f = mailbox_.TakeNewest();
        if (!f) {
          std::this_thread::sleep_for(std::chrono::milliseconds(1));
          continue;
        }
        auto res = pipeline_->ProcessFrame(*f);
        std::lock_guard lock(result_mu_);
        latest_live_result_ = std::move(res);
      }
    });
  }

  void StopLiveCapture() {
    worker_running_.store(false, std::memory_order_release);
    if (worker_.joinable()) worker_.join();
    if (source_) {
      source_->Stop();
      source_.reset();
    }
  }

  void DrainLiveResults() {
    captured_ = live_captured_.load(std::memory_order_relaxed);
    if (source_) dropped_ = source_->dropped_frames();
    std::optional<vision::FrameResult> res;
    {
      std::lock_guard lock(result_mu_);
      res.swap(latest_live_result_);
    }
    if (res.has_value()) {
      PublishResult(*res, static_cast<uint64_t>(node_.now().nanos()));
    }
  }

  void PublishResult(const vision::FrameResult& res, uint64_t now_ns) {
    ++processed_;
    if (last_frame_ns_ > 0 && now_ns > last_frame_ns_) {
      frame_period_us_ = (now_ns - last_frame_ns_) / 1000ULL;
    }
    last_frame_ns_ = now_ns;
    last_latency_us_ = static_cast<uint64_t>(std::max(0.0, res.process_time_us));

    uint32_t valid_count = 0;
    for (const auto& t : res.tags) {
      if (t.valid) {
        ++valid_count;
      } else if (t.reject_reason == "range") {
        ++range_rejected_;
      }
    }
    visible_tags_ = valid_count;

    const uint64_t stamp =
        res.pose.timestamp_ns > 0 ? static_cast<uint64_t>(res.pose.timestamp_ns)
                                  : now_ns;
    state_.send(geometry::PoseObservation{
        stamp,
        geometry::Pose2d{res.pose.pose_2d.x_m, res.pose.pose_2d.y_m,
                         res.pose.pose_2d.yaw_rad},
        res.pose.x_std_m,
        res.pose.y_std_m,
        res.pose.yaw_std_rad,
        res.pose.tag_count,
        res.pose.valid,
    });
  }

  talos::Node& node_;
  bool simulated_{false};
  bool started_{false};
  SourceFactory source_factory_;
  talos::Publisher<geometry::PoseObservation> state_;
  talos::Publisher<vision::VisionStatus> status_;
  std::optional<talos::Subscription<geometry::OdometrySample>> truth_;

  vision::CameraSourceConfig source_cfg_{};
  gpu_apriltags::CameraModel camera_model_{};
  vision::CameraExtrinsics extrinsics_{};
  vision::FieldLayout layout_{};
  std::unique_ptr<vision::VisionPipeline> pipeline_;
  std::vector<uint8_t> sim_pixels_;

  std::unique_ptr<vision::CameraSource> source_;
  vision::FrameMailbox mailbox_;
  std::mutex result_mu_;
  std::optional<vision::FrameResult> latest_live_result_;
  std::atomic<bool> worker_running_{false};
  std::atomic<bool> connected_{false};
  std::atomic<bool> controls_applied_{true};
  std::atomic<uint64_t> live_captured_{0};
  std::atomic<uint64_t> reconnects_{0};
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
