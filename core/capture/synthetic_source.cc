#include "core/capture/camera_factory.hpp"

#include <chrono>
#include <cmath>
#include <thread>

namespace vision {
namespace {
constexpr double kTwoPi = 6.28318530717958647692;
}

SyntheticCameraSource::SyntheticCameraSource(Options options)
    : options_(std::move(options)),
      mode_{options_.source.width, options_.source.height, options_.source.fps,
            PixelFormat::kGray8},
      controls_(options_.source.controls) {
  options_.camera_model.width = static_cast<int>(mode_.width);
  options_.camera_model.height = static_cast<int>(mode_.height);
}

SyntheticCameraSource::~SyntheticCameraSource() { Stop(); }

std::vector<CameraMode> SyntheticCameraSource::SupportedModes() const {
  return {
      {640, 480, 60.0, PixelFormat::kGray8},
      {1280, 720, 60.0, PixelFormat::kGray8},
      {1280, 800, 60.0, PixelFormat::kGray8},
      {1920, 1080, 30.0, PixelFormat::kGray8},
  };
}

CameraMode SyntheticCameraSource::CurrentMode() const {
  std::lock_guard lock(mutex_);
  return mode_;
}

bool SyntheticCameraSource::SetMode(const CameraMode& mode) {
  std::lock_guard lock(mutex_);
  mode_ = mode;
  options_.camera_model.width = static_cast<int>(mode.width);
  options_.camera_model.height = static_cast<int>(mode.height);
  return true;
}

CameraControls SyntheticCameraSource::GetControls() const {
  std::lock_guard lock(mutex_);
  return controls_;
}

bool SyntheticCameraSource::SetControls(const CameraControls& controls) {
  std::lock_guard lock(mutex_);
  controls_ = controls;
  return true;
}

void SyntheticCameraSource::SetFrameCallback(FrameCallback callback) {
  std::lock_guard lock(mutex_);
  frame_cb_ = std::move(callback);
}

void SyntheticCameraSource::SetConnectionCallback(ConnectionCallback callback) {
  std::lock_guard lock(mutex_);
  conn_cb_ = std::move(callback);
}

bool SyntheticCameraSource::Start() {
  if (running_.exchange(true)) return true;
  ConnectionCallback cb;
  {
    std::lock_guard lock(mutex_);
    cb = conn_cb_;
  }
  if (cb) cb(ConnectionState::kConnected, "synthetic source started");
  thread_ = std::thread([this]() { RunLoop(); });
  return true;
}

void SyntheticCameraSource::Stop() {
  if (!running_.exchange(false)) return;
  if (thread_.joinable()) thread_.join();
  ConnectionCallback cb;
  {
    std::lock_guard lock(mutex_);
    cb = conn_cb_;
  }
  if (cb) cb(ConnectionState::kDisconnected, "synthetic source stopped");
}

bool SyntheticCameraSource::IsRunning() const {
  return running_.load(std::memory_order_acquire);
}

bool SyntheticCameraSource::IsConnected() const { return IsRunning(); }

Pose2d SyntheticCameraSource::LatestGroundTruthPose() const {
  std::lock_guard lock(mutex_);
  return latest_truth_;
}

void SyntheticCameraSource::UpdateCameraModel(
    const gpu_apriltags::CameraModel& model) {
  std::lock_guard lock(mutex_);
  options_.camera_model = model;
}

void SyntheticCameraSource::UpdateFieldLayout(const FieldLayout& layout) {
  std::lock_guard lock(mutex_);
  options_.layout = layout;
}

void SyntheticCameraSource::RunLoop() {
  if (options_.source.on_thread_start) {
    options_.source.on_thread_start("vision_synthetic_capture");
  }
  uint64_t seq = 0;
  const int64_t t0_ns = steady_now_ns();
  std::vector<uint8_t> pixels;

  while (running_.load(std::memory_order_acquire)) {
    const int64_t frame_start = steady_now_ns();
    double fps = 30.0;
    gpu_apriltags::CameraModel cam;
    CameraExtrinsics ext;
    FieldLayout layout;
    FrameCallback cb;
    SyntheticRenderOptions render_opts;
    {
      std::lock_guard lock(mutex_);
      fps = std::clamp(mode_.fps, 1.0, 120.0);
      cam = options_.camera_model;
      ext = options_.extrinsics;
      layout = options_.layout;
      cb = frame_cb_;
      render_opts = options_.render;
      render_opts.rng_seed = options_.render.rng_seed + seq;
    }

    const double elapsed_s = static_cast<double>(frame_start - t0_ns) * 1e-9;
    const double phase = kTwoPi * elapsed_s / std::max(1.0, options_.cycle_period_s);
    const double rx = options_.center_x_m + options_.orbit_radius_x_m * std::sin(phase);
    const double ry = options_.center_y_m + options_.orbit_radius_y_m * std::sin(2.0 * phase) * 0.5;
    const double ryaw = options_.yaw_sweep_rad * std::cos(phase);

    {
      std::lock_guard lock(mutex_);
      latest_truth_ = Pose2d{rx, ry, ryaw};
    }

    const auto T_field_robot = MakeFieldRobotPose(rx, ry, ryaw, 0.0);
    RenderFieldTagsGray8(layout, cam, ext, T_field_robot, pixels, render_opts);

    if (cb) {
      FrameMetadata meta;
      meta.camera_id = options_.source.camera_id;
      meta.session_id = 1;
      meta.sequence_number = ++seq;
      meta.capture_time_ns = frame_start;
      meta.raw_timestamp_ns = frame_start;
      meta.clock_domain = ClockDomain::kHostMonotonic;
      meta.timestamp_kind = TimestampKind::kExposure;
      meta.mapping_quality = TimestampMappingQuality::kExact;
      meta.width = static_cast<uint32_t>(cam.width);
      meta.height = static_cast<uint32_t>(cam.height);
      meta.stride = static_cast<uint32_t>(cam.width);
      meta.format = PixelFormat::kGray8;
      cb(Frame::Borrowed(meta, pixels.data(), pixels.size()));
    }

    const int64_t period_ns = static_cast<int64_t>(1e9 / fps);
    const int64_t elapsed_ns = steady_now_ns() - frame_start;
    if (elapsed_ns < period_ns) {
      std::this_thread::sleep_for(std::chrono::nanoseconds(period_ns - elapsed_ns));
    }
  }
}

}  // namespace vision
