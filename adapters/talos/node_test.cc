#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "geometry/geometry_generated.h"
#include "rules_cc/cc/runfiles/runfiles.h"
#include "sim/topics.h"
#include "talOS/node/testing.h"
#include "talos_vision/camera_node.hpp"

namespace talos_vision {
namespace {

using namespace std::chrono_literals;

std::string Runfile(const char* env) {
  std::string error;
  std::unique_ptr<rules_cc::cc::runfiles::Runfiles> runfiles(
      rules_cc::cc::runfiles::Runfiles::CreateForTest(BAZEL_CURRENT_REPOSITORY,
                                                      &error));
  const char* location = std::getenv(env);
  if (!runfiles || location == nullptr) {
    throw std::runtime_error(std::string("runfile unavailable: ") + env + " " +
                             error);
  }
  return runfiles->Rlocation(location);
}

// Mock CameraSource for testing deferred init, control failures, stall & reconnect.
class ScriptedCameraSource final : public vision::CameraSource {
 public:
  ScriptedCameraSource(uint32_t id, bool should_fail_start, bool ctrl_applied)
      : id_(id),
        should_fail_start_(should_fail_start),
        ctrl_applied_(ctrl_applied) {}

  uint32_t camera_id() const override { return id_; }
  std::string device_id() const override { return "mock-usb-1"; }
  std::string name() const override { return "front_left_camera"; }

  std::vector<vision::CameraMode> SupportedModes() const override {
    return {{1280, 720, 60.0, vision::PixelFormat::kGray8}};
  }
  vision::CameraMode CurrentMode() const override { return mode_; }
  bool SetMode(const vision::CameraMode& mode) override {
    mode_ = mode;
    return true;
  }
  vision::CameraControls GetControls() const override { return controls_; }
  bool SetControls(const vision::CameraControls& c) override {
    controls_ = c;
    return true;
  }
  void SetFrameCallback(vision::FrameCallback cb) override {
    std::lock_guard lock(mu_);
    frame_cb_ = std::move(cb);
  }
  void SetConnectionCallback(vision::ConnectionCallback cb) override {
    std::lock_guard lock(mu_);
    conn_cb_ = std::move(cb);
  }
  bool Start() override {
    if (should_fail_start_) return false;
    running_.store(true, std::memory_order_release);
    connected_.store(true, std::memory_order_release);
    return true;
  }
  void Stop() override {
    running_.store(false, std::memory_order_release);
    connected_.store(false, std::memory_order_release);
  }
  bool IsRunning() const override {
    return running_.load(std::memory_order_acquire);
  }
  bool IsConnected() const override {
    return connected_.load(std::memory_order_acquire);
  }
  bool controls_applied() const override { return ctrl_applied_; }

  void EmitFrame(const vision::Frame& f) {
    vision::FrameCallback cb;
    {
      std::lock_guard lock(mu_);
      cb = frame_cb_;
    }
    if (cb) cb(f);
  }

 private:
  uint32_t id_;
  bool should_fail_start_;
  bool ctrl_applied_;
  vision::CameraMode mode_{1280, 720, 60.0, vision::PixelFormat::kGray8};
  vision::CameraControls controls_{};
  std::mutex mu_;
  vision::FrameCallback frame_cb_;
  vision::ConnectionCallback conn_cb_;
  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
};

TEST(TalosCameraNodeTest, SimTruthRendersDetectsAndPublishesPoseObservation) {
  talos::testing::Sim sim{Runfile("TALOS_TEST_CONFIG")};
  auto& cam = sim.add<CameraNode>("front_left_camera");
  // Construction must defer Metal / VisionPipeline creation so --describe is instant!
  EXPECT_FALSE(cam.pipeline_initialized());

  // Publish simulated robot ground-truth pose facing the demo arena tags.
  const double true_x = 2.7;
  const double true_y = 4.0;
  const double true_yaw = 0.08;
  sim.publish(sim::topics::kState,
              geometry::OdometrySample{
                  10'000'000ULL,
                  geometry::Pose2d{true_x, true_y, true_yaw},
                  geometry::Twist2d{0.0, 0.0, 0.0},
              });

  sim.step(20ms);
  EXPECT_TRUE(cam.pipeline_initialized());

  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(obs.has_value());
  EXPECT_TRUE(obs->valid());
  EXPECT_GE(obs->tag_count(), 2u);
  EXPECT_NEAR(obs->pose().x_m(), true_x, 0.03);
  EXPECT_NEAR(obs->pose().y_m(), true_y, 0.03);
  EXPECT_NEAR(obs->pose().yaw_rad(), true_yaw, 0.03);

  const auto st =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st.has_value());
  EXPECT_TRUE(st->healthy());
  EXPECT_GE(st->frames_processed_count(), 1u);
  EXPECT_GE(st->visible_tag_count(), 2u);
}

TEST(TalosCameraNodeTest, Supports2026RobotTomlKeysAndLatencyOffset) {
  const auto tmp_dir =
      std::filesystem::temp_directory_path() / "talos_2026_toml_test";
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  {
    std::ofstream f(tmp_dir / "robot.toml");
    f << "[robot]\n"
         "name = \"test_2026\"\n"
         "period_us = 10000\n"
         "command_timeout_us = 100000\n"
         "status_hz = 200.0\n"
         "commissioned = false\n\n"
         "[[subsystems]]\n"
         "name = \"front_left_camera\"\n"
         "path = \"front_left_camera.toml\"\n";
  }
  {
    std::ofstream f(tmp_dir / "front_left_camera.toml");
    f << R"(
[subsystem]
name = "front_left_camera"
node = "//:node"
period_us = 10000
critical = false
backend = "cpu"
rasterize = true
pixel_std_px = 0.33
floor_z_std_m = 0.04
floor_tilt_std_rad = 0.06
huber_delta_px = 2.0

[camera]
id = 0
x_m = 0.25
y_m = 0.15
z_m = 0.45
roll_rad = 0.0
pitch_rad = -0.05
yaw_rad = 0.10
fx = 820.0
fy = 820.0
cx = 640.0
cy = 360.0
width = 1280
height = 720
fps = 60.0
distortion_model = "pinhole"
max_range_m = 8.0
min_tag_px = 14
facing_min = 0.2
latency_offset_us = 15000
frame_timeout_us = 400000
exposure_ms = 4.0

[detector]
decimate = 1.0
threads = 2
refine_edges = true
hamming_threshold = 1
min_decision_margin = 15.0

[recording]
enabled = false
sample_hz = 1.0
rejected_hz = 1.0
max_bytes = 67108864
)";
  }

  talos::testing::Sim sim{(tmp_dir / "robot.toml").string()};
  auto& cam = sim.add<CameraNode>("front_left_camera");
  EXPECT_FALSE(cam.pipeline_initialized());
  EXPECT_NEAR(cam.pipeline_config().extrinsics.x_m, 0.25, 1e-9);
  EXPECT_NEAR(cam.pipeline_config().extrinsics.y_m, 0.15, 1e-9);
  EXPECT_NEAR(cam.pipeline_config().extrinsics.yaw_rad, 0.10, 1e-9);
  EXPECT_EQ(cam.pipeline_config().detector.backend, "cpu");
  EXPECT_EQ(cam.pipeline_config().detector.min_tag_px, 14u);
  EXPECT_NEAR(cam.pipeline_config().default_corner_sigma_px, 0.33, 1e-9);
  EXPECT_EQ(cam.latency_offset_ns(), 15'000'000ULL);

  sim.step(30ms);
  const uint64_t sample_ts = 25'000'000ULL;
  sim.publish(sim::topics::kState,
              geometry::OdometrySample{
                  sample_ts,
                  geometry::Pose2d{2.7, 4.0, 0.05},
                  geometry::Twist2d{0.0, 0.0, 0.0},
              });
  sim.step(20ms);

  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(obs.has_value());
  EXPECT_TRUE(obs->valid());
  // CaptureMidpoint subtracts latency_offset_us (15 ms) from sample timestamp!
  EXPECT_EQ(obs->sample_time_ns(), sample_ts - 15'000'000ULL);
  EXPECT_NEAR(obs->pose().x_m(), 2.7, 0.03);
  EXPECT_NEAR(obs->pose().y_m(), 4.0, 0.03);

  std::filesystem::remove_all(tmp_dir);
}

TEST(TalosCameraNodeTest, LiveCaptureTracksControlFailureAndReconnectsOnStall) {
  std::atomic<int> open_attempts{0};
  static std::atomic<int>* g_attempts = nullptr;
  g_attempts = &open_attempts;

  struct ScriptedNode final : public CameraNode {
    explicit ScriptedNode(talos::Node& n)
        : CameraNode(
              n, std::nullopt,
              [](const vision::CameraSourceConfig& cfg)
                  -> std::unique_ptr<vision::CameraSource> {
                const int attempt =
                    g_attempts->fetch_add(1, std::memory_order_relaxed);
                return std::make_unique<ScriptedCameraSource>(
                    cfg.camera_id, /*should_fail_start=*/attempt == 0,
                    /*ctrl_applied=*/attempt != 1);
              }) {}
  };

  talos::testing::Sim sim{Runfile("TALOS_TEST_CONFIG")};
  sim.add<ScriptedNode>("front_left_camera");

  // Advance sim clock past first retry backoff (100ms) so attempt 1 opens!
  for (int i = 0; i < 20; ++i) {
    sim.step(20ms);
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
    if (open_attempts.load() >= 2) break;
  }
  ASSERT_GE(open_attempts.load(), 2);

  // Advance sim clock past 3.5s first-frame timeout to trigger stall + reconnect!
  for (int i = 0; i < 40; ++i) {
    sim.step(120ms);
    std::this_thread::sleep_for(std::chrono::milliseconds(8));
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    if (st.has_value() && st->stall_count() >= 1 && st->reconnect_count() >= 1) {
      break;
    }
  }

  const auto st =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st.has_value());
  EXPECT_GE(st->control_failure_count(), 1u);
  EXPECT_GE(st->stall_count(), 1u);
  EXPECT_GE(st->reconnect_count(), 1u);
}

}  // namespace
}  // namespace talos_vision
