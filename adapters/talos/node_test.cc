#include <gtest/gtest.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "core/backends/cpu_apriltag_backend.hpp"
#include "core/recording.hpp"
#include "geometry/geometry_generated.h"
#include "rules_cc/cc/runfiles/runfiles.h"
#include "sim/topics.h"
#include "talOS/node/allocation_probe.h"
#include "talOS/node/testing.h"
#include "talos_vision/camera_node.hpp"
#include "talos_vision/recorded_source.hpp"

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

std::filesystem::path MakeTempDir(const std::string& tag) {
  const auto dir = std::filesystem::path(::testing::TempDir()) /
                   ("talos_vision_" + tag + "_" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

talos::testing::Sim MakeSim(bool rasterize,
                            std::string_view camera_overrides = {},
                            std::string_view node_overrides = {}) {
  std::ostringstream text;
  text << "include = "
       << std::quoted(
              std::filesystem::absolute(Runfile("TALOS_TEST_CONFIG")).string())
       << '\n'
       << "[subsystems.front_left_camera]\n"
       << "rasterize = " << (rasterize ? "true" : "false") << '\n'
       << "backend = \"cpu\"\n"
       << node_overrides;
  if (!camera_overrides.empty()) {
    text << "[subsystems.front_left_camera.camera]\n" << camera_overrides;
  }
  return talos::testing::Sim::FromToml(text.str());
}

geometry::OdometrySample Truth(const talos::testing::Sim& sim,
                               geometry::Pose2d pose = {2.7, 4.0, 0.08}) {
  return {static_cast<std::uint64_t>(sim.now().nanos()), pose,
          geometry::Twist2d{0.0, 0.0, 0.0}};
}

bool Observed(const talos::testing::Sim& sim, std::uint64_t sample_ns) {
  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  return obs.has_value() && obs->sample_time_ns() == sample_ns;
}

template <typename Ready>
bool AdvanceSimUntil(talos::testing::Sim& sim, CameraNode& camera,
                     const geometry::OdometrySample& truth, Ready ready) {
  for (int i = 0; i < 1000 && !ready(); ++i) {
    sim.publish(sim::topics::kState, truth);
    sim.step(1ms);
    if (!camera.WaitForSimWorker(60s)) return false;
  }
  return ready();
}

void AdvanceLive(talos::testing::Sim& sim, CameraNode& camera,
                 int milliseconds) {
  for (int i = 0; i < milliseconds; ++i) {
    sim.step(1ms);
    ASSERT_TRUE(camera.WaitForLiveWorker(60s));
  }
}

template <typename Ready>
bool AdvanceLiveUntil(talos::testing::Sim& sim, CameraNode& camera, Ready ready,
                      int max_ms = 500) {
  for (int i = 0; i < max_ms && !ready(); ++i) {
    sim.step(1ms);
    if (!camera.WaitForLiveWorker(60s)) return false;
  }
  return ready();
}

struct FakeCameraDevice {
  std::mutex mutex;
  vision::FrameCallback callback;
  vision::ConnectionCallback connection;
  vision::CameraSourceConfig config;
  std::atomic<int> starts{0};
  std::atomic<int> stops{0};
  std::atomic<bool> allow_start{true};
  std::atomic<bool> apply_controls{true};
  std::atomic<bool> emit_in_start{false};
  std::shared_ptr<const std::vector<std::uint8_t>> pixels;

  void Emit(
      std::int64_t stamp, vision::TimestampKind kind, std::uint32_t width,
      std::uint32_t height,
      const std::shared_ptr<const std::vector<std::uint8_t>>& custom_pixels) {
    std::lock_guard lock(mutex);
    if (!callback) return;
    vision::FrameMetadata meta;
    meta.camera_id = config.camera_id;
    meta.session_id = 1;
    meta.sequence_number = 0;
    meta.capture_time_ns = stamp;
    meta.raw_timestamp_ns = stamp;
    meta.timestamp_kind = kind;
    meta.width = width;
    meta.height = height;
    meta.stride = width;
    meta.format = vision::PixelFormat::kGray8;
    const vision::Frame frame =
        custom_pixels
            ? vision::Frame::Borrowed(meta, custom_pixels->data(),
                                      custom_pixels->size())
            : vision::Frame::Owned(
                  meta, std::vector<std::uint8_t>(
                            static_cast<std::size_t>(width) * height, 0));
    callback(frame);
  }

  void Emit(std::int64_t stamp, vision::TimestampKind kind) {
    Emit(stamp, kind, config.width, config.height, pixels);
  }
};

class FakeCameraSource final : public vision::CameraSource {
 public:
  FakeCameraSource(std::shared_ptr<FakeCameraDevice> device,
                   const vision::CameraSourceConfig& config)
      : device_(std::move(device)) {
    std::lock_guard lock(device_->mutex);
    device_->config = config;
  }
  std::uint32_t camera_id() const override { return 0; }
  std::string device_id() const override { return "fake"; }
  std::string name() const override { return "fake"; }
  std::vector<vision::CameraMode> SupportedModes() const override { return {}; }
  vision::CameraMode CurrentMode() const override { return {}; }
  bool SetMode(const vision::CameraMode&) override { return true; }
  vision::CameraControls GetControls() const override { return {}; }
  bool SetControls(const vision::CameraControls&) override { return true; }
  void SetFrameCallback(vision::FrameCallback cb) override {
    std::lock_guard lock(device_->mutex);
    device_->callback = std::move(cb);
  }
  void SetConnectionCallback(vision::ConnectionCallback cb) override {
    std::lock_guard lock(device_->mutex);
    device_->connection = std::move(cb);
  }
  bool Start() override {
    ++device_->starts;
    running_ = device_->allow_start.load();
    if (running_ && device_->emit_in_start.load()) {
      device_->Emit(0, vision::TimestampKind::kDelivery);
    }
    return running_;
  }
  void Stop() override {
    ++device_->stops;
    running_ = false;
    std::lock_guard lock(device_->mutex);
    device_->callback = {};
  }
  bool IsRunning() const override { return running_; }
  bool IsConnected() const override { return running_; }
  bool controls_applied() const override {
    return device_->apply_controls.load();
  }

 private:
  std::shared_ptr<FakeCameraDevice> device_;
  bool running_{false};
};

struct LiveTestNode : CameraNode {
  inline static std::shared_ptr<FakeCameraDevice> device;
  explicit LiveTestNode(talos::Node& node)
      : CameraNode(node, std::nullopt,
                   [cam = device](const vision::CameraSourceConfig& cfg) {
                     return std::make_unique<FakeCameraSource>(cam, cfg);
                   }) {}
};

class GatedBackend final : public vision::DetectorBackend {
 public:
  GatedBackend() {
    vision::DetectorSettings settings;
    settings.backend = "cpu";
    settings.cpu_threads = 2;
    settings.quad_decimate = 2.0f;
    cpu_ = vision::CreateCpuAprilTagBackend(settings);
  }
  std::string name() const override { return "gated"; }
  bool is_gpu() const override { return false; }
  vision::BackendDetectionOutput Detect(
      const std::uint8_t* gray, std::uint32_t width, std::uint32_t height,
      std::uint32_t stride, const gpu_apriltags::CameraModel& camera) override {
    {
      std::unique_lock lock(mutex_);
      ++entered_;
      changed_.notify_all();
      if (!changed_.wait_for(lock, 5s, [this] { return !held_; })) {
        held_ = false;
      }
    }
    return cpu_->Detect(gray, width, height, stride, camera);
  }
  void UpdateSettings(const vision::DetectorSettings& settings) override {
    if (cpu_) cpu_->UpdateSettings(settings);
  }
  void Hold(bool held) {
    {
      std::lock_guard lock(mutex_);
      held_ = held;
    }
    changed_.notify_all();
  }
  bool WaitForEntered(std::size_t count) {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, 5s, [&] { return entered_ >= count; });
  }

 private:
  std::shared_ptr<vision::DetectorBackend> cpu_;
  std::mutex mutex_;
  std::condition_variable changed_;
  bool held_{false};
  std::size_t entered_{0};
};

struct GatedSimNode : CameraNode {
  inline static std::shared_ptr<GatedBackend> backend;
  explicit GatedSimNode(talos::Node& node)
      : CameraNode(node, std::nullopt, {}, backend) {}
};

std::shared_ptr<const std::vector<std::uint8_t>> RenderDemoView(
    const vision::PipelineConfig& cfg, double x_m, double y_m, double yaw_rad) {
  auto pixels = std::make_shared<std::vector<std::uint8_t>>();
  vision::SyntheticRenderOptions opts;
  opts.noise_sigma = 0.0;
  opts.min_tag_edge_px = 4.0;
  const auto visible = vision::RenderFieldTagsGray8(
      cfg.layout, cfg.camera_model, cfg.extrinsics,
      vision::MakeFieldRobotPose(x_m, y_m, yaw_rad), *pixels, opts);
  EXPECT_GE(visible.size(), 2u);
  return pixels;
}

TEST(TalosCameraNodeTest, VisionStatusIs112BytesAndDescribeIgnoresLiveSimKeys) {
  static_assert(sizeof(vision::VisionStatus) == 112);
  static_assert(sizeof(geometry::PoseObservation) == 64);

  auto run = [](const std::string& args, const std::string& cfg) {
    const std::string cmd =
        "'" + Runfile("TALOS_TEST_NODE") + "' " + args + " --config '" + cfg +
        "' 2>&1";
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) throw std::runtime_error("popen failed");
    std::string out;
    char buf[4096];
    while (const auto n = std::fread(buf, 1, sizeof buf, pipe)) {
      out.append(buf, n);
    }
    const int status = pclose(pipe);
    return std::pair{WIFEXITED(status) ? WEXITSTATUS(status) : -1, out};
  };

  const auto base_cfg = Runfile("TALOS_TEST_CONFIG");
  const auto [code, desc] = run("--describe", base_cfg);
  ASSERT_EQ(code, 0) << desc;

  const auto tmp = MakeTempDir("describe_live");
  const auto live_cfg = (tmp / "live.toml").string();
  {
    std::ofstream f(live_cfg);
    f << "include = "
      << std::quoted(std::filesystem::absolute(base_cfg).string())
      << "\n[subsystems.front_left_camera.camera]\n"
      << "sim_mount_error_x_m = nan\n"
      << "sim_mount_error_yaw_rad = inf\n";
  }
  const auto [live_code, live_out] = run("--describe", live_cfg);
  EXPECT_EQ(live_code, 0) << live_out;

  const auto log = (tmp / "camera.tlog").string();
  const auto [sim_code, sim_out] =
      run("--sim --duration-s 1 --log '" + log + "'", base_cfg);
  ASSERT_EQ(sim_code, 0) << sim_out;
  const auto [rep_code, rep_out] = run("--sim --replay '" + log + "'", base_cfg);
  EXPECT_EQ(rep_code, 0) << rep_out;
  EXPECT_NE(rep_out.find("diverged=0 clean_exit=1"), std::string::npos)
      << rep_out;
  std::filesystem::remove_all(tmp);
}

TEST(TalosCameraNodeTest, DefaultRasterizeFalseUsesFastDeterministicDirectSim) {
  talos::testing::Sim sim{Runfile("TALOS_TEST_CONFIG")};
  auto& cam = sim.add<CameraNode>("front_left_camera");
  EXPECT_FALSE(cam.rasterize());
  EXPECT_FALSE(cam.pipeline_initialized());

  const double true_x = 2.7;
  const double true_y = 4.0;
  const double true_yaw = 0.08;
  sim.step(1ms);
  const auto truth = Truth(sim, {true_x, true_y, true_yaw});
  sim.publish(sim::topics::kState, truth);
  sim.step(20ms);

  // Direct projection never instantiates VisionPipeline.
  EXPECT_FALSE(cam.pipeline_initialized());

  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(obs.has_value());
  EXPECT_TRUE(obs->valid());
  EXPECT_EQ(obs->sample_time_ns(), truth.sample_time_ns());
  EXPECT_GE(obs->tag_count(), 2u);
  EXPECT_NEAR(obs->pose().x_m(), true_x, 0.02);
  EXPECT_NEAR(obs->pose().y_m(), true_y, 0.02);
  EXPECT_NEAR(obs->pose().yaw_rad(), true_yaw, 0.01);

  const auto st =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st.has_value());
  EXPECT_TRUE(st->healthy());
  EXPECT_GE(st->frames_processed_count(), 1u);
  EXPECT_GE(st->visible_tag_count(), 2u);
  EXPECT_EQ(st->sim_truth_outage_count(), 0u);
  EXPECT_EQ(st->stale_timestamp_count(), 0u);
  EXPECT_FALSE(st->alert_warning_stale_timestamps());
}

TEST(TalosCameraNodeTest, RasterizeTrueRunsOnBackgroundSimWorkAndLocalizes) {
  auto sim = MakeSim(/*rasterize=*/true);
  auto& cam = sim.add<CameraNode>("front_left_camera");
  EXPECT_TRUE(cam.rasterize());
  EXPECT_FALSE(cam.pipeline_initialized());

  sim.step(10ms);
  const auto truth = Truth(sim, {2.7, 4.0, 0.08});
  sim.publish(sim::topics::kState, truth);
  sim.step(10ms);
  ASSERT_TRUE(AdvanceSimUntil(sim, cam, truth, [&] {
    return Observed(sim, truth.sample_time_ns());
  }));

  EXPECT_TRUE(cam.pipeline_initialized());
  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(obs.has_value());
  EXPECT_TRUE(obs->valid());
  EXPECT_GE(obs->tag_count(), 2u);
  EXPECT_NEAR(obs->pose().x_m(), 2.7, 0.05);
  EXPECT_NEAR(obs->pose().y_m(), 4.0, 0.05);
  EXPECT_NEAR(obs->pose().yaw_rad(), 0.08, 0.03);

  const auto st =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st.has_value());
  EXPECT_TRUE(st->healthy());
  EXPECT_GE(st->frames_processed_count(), 1u);
  EXPECT_GE(st->visible_tag_count(), 2u);
}

TEST(TalosCameraNodeTest, SimLagAndLatencyOffsetDelayAndCorrectTimestamps) {
  auto sample = [](std::string_view overrides) {
    auto sim = MakeSim(/*rasterize=*/false, overrides);
    sim.add<CameraNode>("front_left_camera");
    sim.step(101ms);
    const auto truth = Truth(sim);
    sim.publish(sim::topics::kState, truth);
    sim.step(50ms);
    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    EXPECT_TRUE(obs.has_value());
    EXPECT_TRUE(st.has_value());
    if (obs && st) {
      EXPECT_TRUE(obs->valid());
      return std::pair{*obs, st->last_latency_us()};
    }
    return std::pair{geometry::PoseObservation{}, std::uint64_t{0}};
  };

  const auto [baseline, base_lat] = sample("");
  const auto [offset, offset_lat] = sample("latency_offset_us = 2000\n");
  const auto [lagged, lag_lat] = sample("sim_timestamp_lag_us = 40000\n");
  const auto [corrected, corr_lat] =
      sample("sim_timestamp_lag_us = 40000\nlatency_offset_us = 40000\n");

  EXPECT_EQ(offset.sample_time_ns(), baseline.sample_time_ns() - 2'000'000ULL);
  EXPECT_EQ(offset_lat, base_lat + 2000u);
  EXPECT_EQ(lagged.sample_time_ns(), baseline.sample_time_ns() + 40'000'000ULL);
  EXPECT_EQ(corrected.sample_time_ns(), baseline.sample_time_ns());
  EXPECT_EQ(corr_lat, lag_lat + 40000u);

  // Delivery must wait until truth_ts + lag (never publish future stamps).
  auto delay_sim = MakeSim(/*rasterize=*/false, "sim_timestamp_lag_us = 40000\n");
  delay_sim.add<CameraNode>("front_left_camera");
  const auto t0 = Truth(delay_sim);
  delay_sim.publish(sim::topics::kState, t0);
  delay_sim.step(30ms);
  EXPECT_FALSE(
      delay_sim.latest<geometry::PoseObservation>("/front_left_camera/state"));
  delay_sim.step(20ms);
  const auto delivered =
      delay_sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(delivered.has_value());
  EXPECT_TRUE(delivered->valid());
  EXPECT_EQ(delivered->sample_time_ns(), t0.sample_time_ns() + 40'000'000ULL);
  EXPECT_LE(delivered->sample_time_ns(),
            static_cast<std::uint64_t>(delay_sim.now().nanos()));

  // Latency offset underflow must publish invalid rather than wrapping.
  auto underflow_sim =
      MakeSim(/*rasterize=*/false, "latency_offset_us = 40000\n");
  underflow_sim.add<CameraNode>("front_left_camera");
  underflow_sim.publish(sim::topics::kState, Truth(underflow_sim));
  underflow_sim.step(10ms);
  const auto underflow_obs =
      underflow_sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(underflow_obs.has_value());
  EXPECT_FALSE(underflow_obs->valid());
  EXPECT_EQ(underflow_obs->sample_time_ns(), 0u);
}

TEST(TalosCameraNodeTest, SimMountErrorBiasesDirectAndRasterObservations) {
  for (bool rasterize : {false, true}) {
    SCOPED_TRACE(rasterize ? "rasterize=true" : "rasterize=false");
    auto run = [&](std::string_view overrides) {
      auto sim = MakeSim(rasterize, overrides);
      auto& cam = sim.add<CameraNode>("front_left_camera");
      sim.step(10ms);
      const auto truth = Truth(sim, {2.7, 4.0, 0.0});
      sim.publish(sim::topics::kState, truth);
      sim.step(20ms);
      if (rasterize) {
        EXPECT_TRUE(AdvanceSimUntil(sim, cam, truth, [&] {
          return Observed(sim, truth.sample_time_ns());
        }));
      }
      const auto obs =
          sim.latest<geometry::PoseObservation>("/front_left_camera/state");
      EXPECT_TRUE(obs.has_value());
      EXPECT_TRUE(obs && obs->valid());
      return obs.value_or(geometry::PoseObservation{});
    };

    const auto base = run("pitch_rad = 0.0\n");
    const auto yaw_err =
        run("pitch_rad = 0.0\nsim_mount_error_yaw_rad = 0.03\n");
    const auto x_err = run("pitch_rad = 0.0\nsim_mount_error_x_m = 0.08\n");

    EXPECT_NEAR(yaw_err.pose().yaw_rad() - base.pose().yaw_rad(), 0.03,
                rasterize ? 0.008 : 1e-4);
    EXPECT_NEAR(x_err.pose().x_m() - base.pose().x_m(), 0.08,
                rasterize ? 0.015 : 1e-4);
  }
}

TEST(TalosCameraNodeTest, TruthOutageCountsOncePerTransitionAndDropsOldEpoch) {
  // 1. Transition counting in direct sim.
  {
    auto sim = MakeSim(/*rasterize=*/false);
    sim.add<CameraNode>("front_left_camera");
    for (std::uint64_t outage = 1; outage <= 2; ++outage) {
      SCOPED_TRACE(outage);
      sim.publish(sim::topics::kState, Truth(sim));
      sim.step(30ms);
      const auto before =
          sim.latest<vision::VisionStatus>("/front_left_camera/status");
      ASSERT_TRUE(before.has_value());
      EXPECT_TRUE(before->healthy());
      EXPECT_EQ(before->sim_truth_outage_count(), outage - 1);

      // Step past command_timeout_us (100ms) across multiple ticks.
      sim.step(200ms);
      const auto after =
          sim.latest<vision::VisionStatus>("/front_left_camera/status");
      const auto obs =
          sim.latest<geometry::PoseObservation>("/front_left_camera/state");
      ASSERT_TRUE(after.has_value());
      ASSERT_TRUE(obs.has_value());
      EXPECT_FALSE(after->healthy());
      EXPECT_FALSE(obs->valid());
      EXPECT_EQ(after->sim_truth_outage_count(), outage);
      EXPECT_EQ(after->stale_timestamp_count(), 0u);
      EXPECT_FALSE(after->alert_warning_stale_timestamps());
    }
  }

  // 2. Outage epoch discards an in-flight raster result from before the outage.
  {
    auto backend = std::make_shared<GatedBackend>();
    GatedSimNode::backend = backend;
    auto sim = MakeSim(/*rasterize=*/true);
    auto& cam = sim.add<GatedSimNode>("front_left_camera");
    struct Release {
      GatedBackend& b;
      ~Release() { b.Hold(false); }
    } release{*backend};

    backend->Hold(true);
    sim.step(5ms);
    const auto old_truth = Truth(sim, {2.7, 4.0, 0.0});
    sim.publish(sim::topics::kState, old_truth);
    sim.step(10ms);
    ASSERT_TRUE(backend->WaitForEntered(1));

    // Trigger a truth outage (>100ms) while the old capture is in flight.
    sim.step(150ms);
    const auto during_outage =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(during_outage.has_value());
    EXPECT_EQ(during_outage->sim_truth_outage_count(), 1u);

    // Release the worker so the pre-outage frame completes, then restore truth.
    backend->Hold(false);
    ASSERT_TRUE(cam.WaitForSimWorker(60s));
    const auto new_truth = Truth(sim, {3.0, 4.0, 0.0});
    sim.publish(sim::topics::kState, new_truth);
    sim.step(10ms);
    // The pre-outage frame must have been dropped (epoch mismatch), never
    // counted as processed or published valid.
    const auto after_collect =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    ASSERT_TRUE(after_collect.has_value());
    EXPECT_FALSE(after_collect->valid());
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->frames_processed_count(), 0u);
    EXPECT_GE(st->frames_dropped_count(), 1u);

    // Post-outage truth processes and publishes valid cleanly.
    ASSERT_TRUE(AdvanceSimUntil(sim, cam, new_truth, [&] {
      return Observed(sim, new_truth.sample_time_ns());
    }));
    const auto recovered =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    ASSERT_TRUE(recovered.has_value());
    EXPECT_TRUE(recovered->valid());
    EXPECT_NEAR(recovered->pose().x_m(), 3.0, 0.05);
  }
}

TEST(TalosCameraNodeTest, StaleLiveTimestampsRaiseNonLatchedWarningAlert) {
  auto device = std::make_shared<FakeCameraDevice>();
  LiveTestNode::device = device;
  auto sim = MakeSim(/*rasterize=*/false,
                     "device = \"fake\"\nframe_timeout_us = 10000000\n",
                     "period_us = 1000\n");
  auto& cam = sim.add<LiveTestNode>("front_left_camera");
  device->pixels = RenderDemoView(cam.pipeline_config(), 2.7, 4.0, 0.08);

  // Advance clock beyond 10s so 10.5s-old timestamps are valid (> 0).
  sim.pause("front_left_camera", 11s);
  sim.step(11s);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));

  std::vector<bool> valid;
  std::vector<bool> alert;
  std::vector<std::uint64_t> stale_counts;
  std::uint64_t processed = 0;
  for (const auto age : {10500ms, 10500ms, 10ms}) {
    device->Emit(sim.now().nanos() - std::chrono::nanoseconds(age).count(),
                 vision::TimestampKind::kExposure);
    ASSERT_TRUE(AdvanceLiveUntil(
        sim, cam,
        [&] {
          const auto st =
              sim.latest<vision::VisionStatus>("/front_left_camera/status");
          return st && st->frames_processed_count() == processed + 1;
        },
        9500));
    ++processed;
    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(obs.has_value());
    ASSERT_TRUE(st.has_value());
    valid.push_back(obs->valid());
    alert.push_back(st->alert_warning_stale_timestamps());
    stale_counts.push_back(st->stale_timestamp_count());
  }

  EXPECT_EQ(valid, (std::vector<bool>{false, false, true}));
  EXPECT_EQ(alert, (std::vector<bool>{true, true, false}));
  EXPECT_EQ(stale_counts, (std::vector<std::uint64_t>{1u, 2u, 2u}));
}

TEST(TalosCameraNodeTest, FieldLayoutPathSwapsRelativeJsonLayoutsViaTomlOnly) {
  const auto tmp = MakeTempDir("layout_swap");

  auto write_layout = [&](const std::string& filename, double wall_x_m) {
    std::ofstream f(tmp / filename);
    f << "{\n"
      << "  \"field-dimensions\": {\"length\": 16.541, \"width\": 8.069},\n"
      << "  \"field-tags\": [\n"
      << "    {\"ID\": 10, \"pose\": {\"translation\": {\"x\": " << wall_x_m
      << ", \"y\": 3.5, \"z\": 0.9}, \"rotation\": {\"quaternion\": "
         "{\"W\": 0.0, \"X\": 0.0, \"Y\": 0.0, \"Z\": 1.0}}}},\n"
      << "    {\"ID\": 11, \"pose\": {\"translation\": {\"x\": " << wall_x_m
      << ", \"y\": 4.5, \"z\": 0.9}, \"rotation\": {\"quaternion\": "
         "{\"W\": 0.0, \"X\": 0.0, \"Y\": 0.0, \"Z\": 1.0}}}}\n"
      << "  ]\n"
      << "}\n";
  };

  write_layout("sim_field_tags.json", 6.0);
  write_layout("shop_tags.json", 4.0);

  auto run_with_layout = [&](const std::string& rel_layout, double robot_x) {
    {
      std::ofstream r(tmp / "robot.toml");
      r << "[robot]\n"
        << "name = \"layout_test\"\n"
        << "period_us = 10000\n"
        << "command_timeout_us = 100000\n"
        << "status_hz = 200.0\n"
        << "commissioned = false\n\n"
        << "[[subsystems]]\n"
        << "name = \"front_left_camera\"\n"
        << "path = \"front_left_camera.toml\"\n";
    }
    {
      std::ofstream c(tmp / "front_left_camera.toml");
      c << "[subsystem]\n"
        << "name = \"front_left_camera\"\n"
        << "node = \"//:node\"\n"
        << "period_us = 10000\n"
        << "critical = false\n"
        << "field_layout_path = \"" << rel_layout << "\"\n\n"
        << "[camera]\n"
        << "id = 0\nwidth = 1280\nheight = 720\nfx = 820.0\nfy = 820.0\n"
        << "cx = 640.0\ncy = 360.0\nx_m = 0.25\ny_m = 0.0\nz_m = 0.50\n"
        << "roll_rad = 0.0\npitch_rad = -0.05\nyaw_rad = 0.0\n";
    }
    talos::testing::Sim sim{(tmp / "robot.toml").string()};
    auto& cam = sim.add<CameraNode>("front_left_camera");
    EXPECT_EQ(cam.pipeline_config().layout.tags.size(), 2u);
    sim.step(10ms);
    sim.publish(sim::topics::kState, Truth(sim, {robot_x, 4.0, 0.0}));
    sim.step(20ms);
    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    EXPECT_TRUE(obs.has_value());
    return obs.value_or(geometry::PoseObservation{});
  };

  // Same relative wall distance (3 m in front of tags) at two different field X.
  const auto sim_obs = run_with_layout("sim_field_tags.json", 3.0);
  EXPECT_TRUE(sim_obs.valid());
  EXPECT_NEAR(sim_obs.pose().x_m(), 3.0, 0.02);

  const auto shop_obs = run_with_layout("shop_tags.json", 1.0);
  EXPECT_TRUE(shop_obs.valid());
  EXPECT_NEAR(shop_obs.pose().x_m(), 1.0, 0.02);

  // Also verify repo-root-relative path (e.g. main_processor/vision/data/...)
  // resolved from a nested main_processor/configuration/robot.toml.
  std::filesystem::create_directories(tmp / "main_processor/vision/data");
  std::filesystem::create_directories(tmp / "main_processor/configuration");
  std::filesystem::copy_file(
      tmp / "shop_tags.json",
      tmp / "main_processor/vision/data/shop_tags.json");
  {
    std::ofstream r(tmp / "main_processor/configuration/robot.toml");
    r << "[robot]\nname = \"repo_layout_test\"\nperiod_us = 10000\n"
         "command_timeout_us = 100000\nstatus_hz = 200.0\n"
         "commissioned = false\n\n[[subsystems]]\n"
         "name = \"front_left_camera\"\npath = \"cam.toml\"\n";
    std::ofstream c(tmp / "main_processor/configuration/cam.toml");
    c << "[subsystem]\nname = \"front_left_camera\"\nnode = \"//:node\"\n"
         "period_us = 10000\ncritical = false\n"
         "field_layout_path = \"main_processor/vision/data/shop_tags.json\"\n"
         "[camera]\nid = 0\nwidth = 1280\nheight = 720\nfx = 820.0\n"
         "fy = 820.0\ncx = 640.0\ncy = 360.0\nx_m = 0.25\ny_m = 0.0\n"
         "z_m = 0.50\nroll_rad = 0.0\npitch_rad = -0.05\nyaw_rad = 0.0\n";
  }
  {
    talos::testing::Sim repo_sim{
        (tmp / "main_processor/configuration/robot.toml").string()};
    auto& repo_cam = repo_sim.add<CameraNode>("front_left_camera");
    EXPECT_EQ(repo_cam.pipeline_config().layout.tags.size(), 2u);
    repo_sim.step(1ms);
    repo_sim.publish(sim::topics::kState, Truth(repo_sim, {1.0, 4.0, 0.0}));
    repo_sim.step(20ms);
    const auto obs =
        repo_sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    ASSERT_TRUE(obs.has_value());
    EXPECT_TRUE(obs->valid());
    EXPECT_NEAR(obs->pose().x_m(), 1.0, 0.02);
  }

  std::filesystem::remove_all(tmp);
}

struct ManualRecordedNode : CameraNode {
  inline static std::atomic<RecordedCameraSource*> source{nullptr};
  explicit ManualRecordedNode(talos::Node& node)
      : CameraNode(node, std::nullopt,
                   [](const vision::CameraSourceConfig& cfg) {
                     auto made = std::make_unique<RecordedCameraSource>(
                         cfg, RecordedCameraSource::Pacing::kManual);
                     source.store(made.get(), std::memory_order_release);
                     return made;
                   }) {}
};

TEST(TalosCameraNodeTest, RecordingDevicePlaysCsvAndFrameRecorderDirectories) {
  const auto tmp = MakeTempDir("recording_playback");
  const auto layout = vision::MakeDefaultDemoFieldLayout(0.1651);
  const auto model =
      gpu_apriltags::CameraModel::make_pinhole(820.0, 820.0, 640.0, 360.0, 1280,
                                               720);
  const vision::CameraExtrinsics extr{0.25, 0.0, 0.50, 0.0, -0.05, 0.0};

  // Part A: timestamps.csv + BMP timeline via Pacing::kManual.
  {
    const auto csv_dir = tmp / "csv_rec";
    std::filesystem::create_directories(csv_dir);
    const std::vector<std::array<double, 3>> poses{{2.6, 4.0, 0.0},
                                                   {2.9, 4.0, 0.0}};
    const std::vector<std::int64_t> pts{7'000'000'000'000LL,
                                        7'000'040'000'000LL};
    std::ofstream timeline(csv_dir / "timestamps.csv");
    timeline << "file,pts_ns\n";
    for (std::size_t i = 0; i < poses.size(); ++i) {
      std::vector<std::uint8_t> gray;
      vision::SyntheticRenderOptions opts;
      opts.min_tag_edge_px = 4.0;
      ASSERT_GE(vision::RenderFieldTagsGray8(
                    layout, model, extr,
                    vision::MakeFieldRobotPose(poses[i][0], poses[i][1],
                                               poses[i][2]),
                    gray, opts)
                    .size(),
                2u);
      const auto bmp = vision::EncodeGray8Bmp(gray.data(), 1280, 720);
      const auto fname = std::to_string(i) + ".bmp";
      std::ofstream img(csv_dir / fname, std::ios::binary);
      img.write(reinterpret_cast<const char*>(bmp.data()),
                static_cast<std::streamsize>(bmp.size()));
      timeline << fname << ',' << pts[i] << '\n';
    }
    timeline.close();

    ManualRecordedNode::source.store(nullptr, std::memory_order_release);
    auto sim = MakeSim(
        /*rasterize=*/false,
        "device = \"recording:" + csv_dir.string() +
            "\"\nframe_timeout_us = 10000000\nlatency_offset_us = 0\n",
        "period_us = 1000\n");
    auto& cam = sim.add<ManualRecordedNode>("front_left_camera");
    std::vector<geometry::PoseObservation> observations;
    std::int64_t start_ns = -1;
    for (int ms = 0; ms < 200 && observations.size() < poses.size(); ++ms) {
      sim.step(1ms);
      ASSERT_TRUE(cam.WaitForLiveWorker(60s));
      auto* src = ManualRecordedNode::source.load(std::memory_order_acquire);
      if (src == nullptr || !src->IsConnected()) continue;
      if (start_ns < 0) start_ns = sim.now().nanos();
      if (src->DeliverUntil(sim.now().nanos()) == 0) continue;
      ASSERT_TRUE(cam.WaitForLiveWorker(60s));
      for (int s = 0; s < 5; ++s) {
        sim.step(1ms);
        ASSERT_TRUE(cam.WaitForLiveWorker(60s));
      }
      const auto latest =
          sim.latest<geometry::PoseObservation>("/front_left_camera/state");
      ASSERT_TRUE(latest.has_value());
      observations.push_back(*latest);
    }
    ASSERT_EQ(observations.size(), poses.size());
    for (std::size_t i = 0; i < poses.size(); ++i) {
      EXPECT_EQ(observations[i].sample_time_ns(),
                static_cast<std::uint64_t>(start_ns + 40'000'000LL * i));
      ASSERT_TRUE(observations[i].valid());
      EXPECT_GE(observations[i].tag_count(), 2u);
      EXPECT_NEAR(observations[i].pose().x_m(), poses[i][0], 0.08);
      EXPECT_NEAR(observations[i].pose().y_m(), poses[i][1], 0.08);
    }
  }

  // Part B: vision::FrameRecorder directory played directly via vanilla
  // CameraNode with `device = "recording:<dir>"` (no custom factory).
  {
    const auto rec_dir = tmp / "frame_recorder_dir";
    vision::PipelineConfig pcfg;
    pcfg.camera_model = model;
    pcfg.extrinsics = extr;
    pcfg.layout = layout;
    pcfg.detector.backend = "cpu";
    vision::VisionPipeline pipeline(pcfg);

    vision::FrameRecorder::Options rec_opts;
    rec_opts.output_dir = rec_dir;
    vision::FrameRecorder recorder(rec_opts);

    std::vector<std::uint8_t> gray;
    vision::SyntheticRenderOptions opts;
    opts.min_tag_edge_px = 4.0;
    vision::RenderFieldTagsGray8(
        layout, model, extr, vision::MakeFieldRobotPose(2.7, 4.0, 0.05), gray,
        opts);
    vision::FrameMetadata meta;
    meta.width = 1280;
    meta.height = 720;
    meta.stride = 1280;
    meta.capture_time_ns = 500'000'000LL;
    meta.format = vision::PixelFormat::kGray8;
    const auto frame = vision::Frame::Borrowed(meta, gray.data(), gray.size());
    const auto res = pipeline.ProcessFrame(frame);
    ASSERT_TRUE(recorder.WriteNow(frame, res, pcfg, "sampled"));

    auto sim = MakeSim(
        /*rasterize=*/false,
        "device = \"recording:" + rec_dir.string() +
            "\"\nframe_timeout_us = 10000000\nlatency_offset_us = 0\n",
        "period_us = 1000\n");
    auto& cam = sim.add<CameraNode>("front_left_camera");
    EXPECT_FALSE(cam.simulated());
    ASSERT_TRUE(AdvanceLiveUntil(
        sim, cam,
        [&] {
          const auto obs =
              sim.latest<geometry::PoseObservation>("/front_left_camera/state");
          return obs.has_value() && obs->valid();
        },
        1000));
    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    ASSERT_TRUE(obs.has_value());
    EXPECT_TRUE(obs->valid());
    EXPECT_NEAR(obs->pose().x_m(), 2.7, 0.08);
    EXPECT_NEAR(obs->pose().y_m(), 4.0, 0.08);
    EXPECT_NEAR(obs->pose().yaw_rad(), 0.05, 0.04);
  }

  std::filesystem::remove_all(tmp);
}

TEST(TalosCameraNodeTest, LiveControlFailureStallBackoffAndSizeMismatch) {
  auto device = std::make_shared<FakeCameraDevice>();
  device->apply_controls = false;
  LiveTestNode::device = device;
  auto sim = MakeSim(/*rasterize=*/false,
                     "device = \"fake\"\nframe_timeout_us = 50000\n"
                     "exposure_ms = 4.0\nauto_exposure = false\n",
                     "period_us = 1000\n");
  auto& cam = sim.add<LiveTestNode>("front_left_camera");
  const auto calibrated =
      RenderDemoView(cam.pipeline_config(), 2.7, 4.0, 0.08);

  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));
  AdvanceLive(sim, cam, 30);

  // Control failure recorded; exposure midpoint shift omitted when controls fail.
  const auto st_open =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st_open.has_value());
  EXPECT_FALSE(st_open->controls_applied());
  EXPECT_EQ(st_open->control_failure_count(), 1u);

  const auto stamp = sim.now().nanos() - 10'000'000LL;
  device->Emit(stamp, vision::TimestampKind::kEndOfFrame, 1280, 720, calibrated);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    return st && st->frames_processed_count() == 1;
  }));
  const auto obs_eof =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(obs_eof.has_value());
  EXPECT_EQ(obs_eof->sample_time_ns(), static_cast<std::uint64_t>(stamp));

  // Mismatched frame size (640x360) is dropped, not processed, invalidates pose.
  auto half = std::make_shared<std::vector<std::uint8_t>>(640u * 360u, 128u);
  device->Emit(sim.now().nanos() - 5'000'000LL,
               vision::TimestampKind::kExposure, 640, 360, half);
  ASSERT_TRUE(cam.WaitForLiveWorker(60s));
  AdvanceLive(sim, cam, 1);
  const auto st_bad =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  const auto obs_bad =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(st_bad.has_value());
  ASSERT_TRUE(obs_bad.has_value());
  EXPECT_FALSE(st_bad->healthy());
  EXPECT_FALSE(obs_bad->valid());
  EXPECT_EQ(st_bad->frames_processed_count(), 1u);
  EXPECT_EQ(st_bad->frames_dropped_count(), 1u);

  // Silence beyond frame_timeout_us (50ms) triggers stall and backoff reconnect.
  device->allow_start = false;
  AdvanceLive(sim, cam, 60);
  auto st_stall =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st_stall.has_value());
  EXPECT_EQ(st_stall->stall_count(), 1u);

  device->allow_start = true;
  ASSERT_TRUE(AdvanceLiveUntil(
      sim, cam,
      [&] {
        const auto s =
            sim.latest<vision::VisionStatus>("/front_left_camera/status");
        return s && s->reconnect_count() >= 1;
      },
      1000));
}

TEST(TalosCameraNodeTest, DirectAndLiveUpdateDoNotAllocate) {
  if (const auto why = talos::testing::AllocationProbe::Unsupported();
      !why.empty()) {
    GTEST_SKIP() << why;
  }

  // Direct projection sim update() must allocate nothing once warmed.
  {
    auto sim = MakeSim(/*rasterize=*/false, "fps = 60\n", "period_us = 10000\n");
    sim.add<CameraNode>("front_left_camera");
    for (int i = 0; i < 10; ++i) {
      sim.publish(sim::topics::kState, Truth(sim));
      sim.step(10ms);
    }
    talos::testing::AllocationProbe probe;
    std::uint64_t allocations = 0;
    for (int i = 0; i < 6; ++i) {
      const auto truth = Truth(sim);
      probe.start();
      sim.publish(sim::topics::kState, truth);
      sim.step(10ms);
      allocations += probe.stop();
    }
    EXPECT_EQ(allocations, 0u) << probe.sites();
  }

  // Live worker update() must allocate nothing while draining results.
  {
    auto device = std::make_shared<FakeCameraDevice>();
    LiveTestNode::device = device;
    auto sim = MakeSim(/*rasterize=*/false,
                       "device = \"fake\"\nwidth = 160\nheight = 120\n"
                       "cx = 80.0\ncy = 60.0\nframe_timeout_us = 10000000\n",
                       "period_us = 1000\n");
    auto& cam = sim.add<LiveTestNode>("front_left_camera");
    ASSERT_TRUE(
        AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));
    AdvanceLive(sim, cam, 30);
    for (int i = 0; i < 3; ++i) {
      device->Emit(sim.now().nanos() - 10'000'000LL,
                   vision::TimestampKind::kDelivery);
      AdvanceLive(sim, cam, 10);
    }
    device->Emit(sim.now().nanos() - 10'000'000LL,
                 vision::TimestampKind::kDelivery);
    talos::testing::AllocationProbe probe;
    probe.start();
    AdvanceLive(sim, cam, 10);
    EXPECT_EQ(probe.stop(), 0u) << probe.sites();
  }
}

TEST(TalosCameraNodeTest, InvalidParametersFailConstructionNamingKey) {
  struct Row {
    const char* section;
    const char* key;
    const char* value;
  };
  const std::vector<Row> rows = {
      {".camera", "latency_offset_us", "-1.0"},
      {".camera", "latency_offset_us", "1000000.0"},
      {".camera", "sim_timestamp_lag_us", "nan"},
      {".camera", "sim_timestamp_lag_us", "1000000.0"},
      {".camera", "sim_mount_error_x_m", "nan"},
      {".camera", "sim_mount_error_yaw_rad", "inf"},
      {".camera", "frame_timeout_us", "0.0"},
      {".camera", "fps", "12800.0"},
      {".camera", "max_range_m", "0.0"},
      {".camera", "fx", "0.0"},
      {"", "pixel_std_px", "0.0"},
      {"", "backend", "\"invalid\""},
      {".detector", "decimate", "0.5"},
      {".detector", "hamming_threshold", "3"},
      {"", "recording.max_bytes", "-1"},
      {"", "recording.sample_hz", "-1.0"},
  };

  for (const auto& row : rows) {
    SCOPED_TRACE(std::string(row.section) + " " + row.key + " = " + row.value);
    std::ostringstream text;
    text << "include = "
         << std::quoted(
                std::filesystem::absolute(Runfile("TALOS_TEST_CONFIG")).string())
         << "\n[subsystems.front_left_camera" << row.section << "]\n"
         << row.key << " = " << row.value << '\n';
    auto sim = talos::testing::Sim::FromToml(text.str());
    try {
      sim.add<CameraNode>("front_left_camera");
      ADD_FAILURE() << "constructed despite invalid parameter";
    } catch (const std::exception& err) {
      const std::string key{row.key};
      const std::string leaf = key.substr(key.rfind('.') + 1);
      EXPECT_NE(std::string(err.what()).find(leaf), std::string::npos)
          << err.what();
    }
  }
}

}  // namespace
}  // namespace talos_vision
