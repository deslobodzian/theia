#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "core/backends/cpu_apriltag_backend.hpp"
#include "core/recording.hpp"
#include "geometry/geometry_generated.h"
#include "rules_cc/cc/runfiles/runfiles.h"
#include "sim/topics.h"
#include "talOS/node/testing.h"
#include "talos_vision/camera_node.hpp"
#include "talos_vision/recorded_source.hpp"
#include "vision/vision_generated.h"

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

struct CameraObserver {
  struct Frame {
    geometry::PoseObservation observation;
    std::uint64_t delivery_ns;
  };

  explicit CameraObserver(talos::Node& n)
      : node(n),
        state(n.subscribe<geometry::PoseObservation>(
            "/front_left_camera/state",
            [this](const geometry::PoseObservation& observation) {
              frames.push_back({observation, static_cast<std::uint64_t>(
                                                 node.now().nanos())});
            })) {}

  talos::Node& node;
  std::vector<Frame> frames;
  talos::Subscription<geometry::PoseObservation> state;
};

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
      threads_.push_back(std::this_thread::get_id());
      frames_.push_back(CameraNode::CurrentDetectFrameCaptureNs());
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
  bool WaitForFrames(std::size_t count) {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, 5s, [&] { return frames_.size() >= count; });
  }
  std::vector<std::thread::id> threads() {
    std::lock_guard lock(mutex_);
    return threads_;
  }
  std::vector<std::uint64_t> frames() {
    std::lock_guard lock(mutex_);
    return frames_;
  }

 private:
  std::shared_ptr<vision::DetectorBackend> cpu_;
  std::mutex mutex_;
  std::condition_variable changed_;
  bool held_{false};
  std::vector<std::thread::id> threads_;
  std::vector<std::uint64_t> frames_;
};

struct GatedSimNode : CameraNode {
  inline static std::shared_ptr<GatedBackend> backend;
  explicit GatedSimNode(talos::Node& node)
      : CameraNode(node, std::nullopt, {}, backend) {}
};

TEST(CameraShutdownTimingTest, SlowSimDetectorNeverHoldsTheLoop) {
  auto backend = std::make_shared<GatedBackend>();
  GatedSimNode::backend = backend;
  std::ostringstream text;
  text << "include = "
       << std::quoted(
              std::filesystem::absolute(Runfile("TALOS_TEST_CONFIG")).string())
       << "\n[subsystems.front_left_camera]\n"
       << "rasterize = true\nbackend = \"cpu\"\nperiod_us = 10000\n"
       << "[subsystems.observer]\n"
       << "node = \"//:node\"\nperiod_us = 10000\n";
  auto sim = talos::testing::Sim::FromToml(text.str());
  auto& camera = sim.add<GatedSimNode>("front_left_camera");
  auto& observer = sim.add<CameraObserver>("observer");
  struct Release {
    GatedBackend& b;
    ~Release() { b.Hold(false); }
  } release{*backend};

  backend->Hold(true);
  const auto loop_thread = std::this_thread::get_id();
  geometry::OdometrySample truth;
  const auto start = std::chrono::steady_clock::now();
  for (int i = 0; i < 20; ++i) {
    truth = Truth(sim);
    sim.publish(sim::topics::kState, truth);
    sim.step(10ms);
  }
  const auto elapsed = std::chrono::steady_clock::now() - start;
  EXPECT_LT(elapsed, 2s) << std::chrono::duration<double>(elapsed).count();

  for (const auto& thread : backend->threads()) {
    EXPECT_NE(thread, loop_thread);
  }
  const auto status =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(status.has_value());
  const auto captured = status->frames_captured_count();
  EXPECT_EQ(captured, 12u);
  EXPECT_GE(status->frames_dropped_count(), captured - 2);
  EXPECT_TRUE(observer.frames.empty());

  backend->Hold(false);
  ASSERT_TRUE(AdvanceSimUntil(sim, camera, truth, [&] {
    return !observer.frames.empty() &&
           observer.frames.back().observation.sample_time_ns() ==
               truth.sample_time_ns();
  }));
  const auto detected = backend->frames();
  ASSERT_LE(detected.size(), 2u);
  EXPECT_EQ(detected.back(), truth.sample_time_ns());
  for (const auto& frame : observer.frames) {
    EXPECT_NE(std::find(detected.begin(), detected.end(),
                        frame.observation.sample_time_ns()),
              detected.end());
  }
  EXPECT_TRUE(observer.frames.back().observation.valid());
}

TEST(CameraShutdownTimingTest, SimResultOlderThanFrameTimeoutIsDropped) {
  auto backend = std::make_shared<GatedBackend>();
  GatedSimNode::backend = backend;
  std::ostringstream text;
  text << "include = "
       << std::quoted(
              std::filesystem::absolute(Runfile("TALOS_TEST_CONFIG")).string())
       << "\n[subsystems.front_left_camera]\n"
       << "rasterize = true\nbackend = \"cpu\"\nperiod_us = 10000\n"
       << "[subsystems.front_left_camera.camera]\n"
       << "frame_timeout_us = 300000\n"
       << "[subsystems.observer]\n"
       << "node = \"//:node\"\nperiod_us = 10000\n";
  auto sim = talos::testing::Sim::FromToml(text.str());
  auto& camera = sim.add<GatedSimNode>("front_left_camera");
  auto& observer = sim.add<CameraObserver>("observer");
  struct Release {
    GatedBackend& b;
    ~Release() { b.Hold(false); }
  } release{*backend};

  backend->Hold(true);
  const auto truth = Truth(sim);
  for (int i = 0; i < 35; ++i) {
    sim.publish(sim::topics::kState, truth);
    sim.step(10ms);
    if (i == 0) {
      ASSERT_TRUE(backend->WaitForFrames(1));
    }
  }
  const auto dropped_before =
      sim.latest<vision::VisionStatus>("/front_left_camera/status")
          ->frames_dropped_count();
  backend->Hold(false);
  ASSERT_TRUE(AdvanceSimUntil(sim, camera, truth, [&] {
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    return !observer.frames.empty() ||
           (st && st->frames_dropped_count() > dropped_before);
  }));
  EXPECT_TRUE(observer.frames.empty());
  EXPECT_EQ(sim.latest<vision::VisionStatus>("/front_left_camera/status")
                ->frames_dropped_count(),
            dropped_before + 1);

  const auto next = Truth(sim);
  ASSERT_TRUE(AdvanceSimUntil(sim, camera, next, [&] {
    return !observer.frames.empty() &&
           observer.frames.back().observation.sample_time_ns() ==
               next.sample_time_ns();
  }));
  EXPECT_TRUE(observer.frames.back().observation.valid());
}

struct RealtimeState {
  std::mutex mu;
  std::condition_variable cv;
  std::size_t frames_emitted{0};
};

class RealtimeSourceWrapper final : public vision::CameraSource {
 public:
  RealtimeSourceWrapper(std::unique_ptr<vision::CameraSource> inner,
                        std::shared_ptr<RealtimeState> st)
      : inner_(std::move(inner)), st_(std::move(st)) {}
  std::uint32_t camera_id() const override { return inner_->camera_id(); }
  std::string device_id() const override { return inner_->device_id(); }
  std::string name() const override { return inner_->name(); }
  std::vector<vision::CameraMode> SupportedModes() const override {
    return inner_->SupportedModes();
  }
  vision::CameraMode CurrentMode() const override {
    return inner_->CurrentMode();
  }
  bool SetMode(const vision::CameraMode& mode) override {
    return inner_->SetMode(mode);
  }
  vision::CameraControls GetControls() const override {
    return inner_->GetControls();
  }
  bool SetControls(const vision::CameraControls& controls) override {
    return inner_->SetControls(controls);
  }
  bool controls_applied() const override { return inner_->controls_applied(); }
  void SetFrameCallback(vision::FrameCallback callback) override {
    inner_->SetFrameCallback(
        [cb = std::move(callback), st = st_](const vision::Frame& frame) {
          if (cb) cb(frame);
          {
            std::lock_guard lock(st->mu);
            ++st->frames_emitted;
          }
          st->cv.notify_all();
        });
  }
  void SetConnectionCallback(vision::ConnectionCallback callback) override {
    inner_->SetConnectionCallback(std::move(callback));
  }
  bool Start() override { return inner_->Start(); }
  void Stop() override { inner_->Stop(); }
  bool IsRunning() const override { return inner_->IsRunning(); }
  bool IsConnected() const override { return inner_->IsConnected(); }
  vision::ClockDomain clock_domain() const override {
    return inner_->clock_domain();
  }

 private:
  std::unique_ptr<vision::CameraSource> inner_;
  std::shared_ptr<RealtimeState> st_;
};

struct RealtimeRecordedNode : CameraNode {
  inline static std::shared_ptr<RealtimeState> rt_state;
  explicit RealtimeRecordedNode(talos::Node& node)
      : CameraNode(node, std::nullopt,
                   [st = rt_state](const vision::CameraSourceConfig& cfg) {
                     return std::make_unique<RealtimeSourceWrapper>(
                         CreateRobotCameraSource(cfg), st);
                   }) {}
};

TEST(CameraShutdownTimingTest,
     DestructorCompletesPromptlyForRasterAndRecording) {
  // 1. Active raster SimWork destructor shutdown: synchronize with SimWork
  // inside Detect() and queue a second frame before tearing down, proving
  // shutdown under active load is exercised deterministically.
  {
    auto backend = std::make_shared<GatedBackend>();
    GatedSimNode::backend = backend;
    std::optional<talos::testing::Sim> sim{MakeSim(/*rasterize=*/true)};
    sim->add<GatedSimNode>("front_left_camera");
    struct Release {
      GatedBackend& b;
      ~Release() { b.Hold(false); }
    } release{*backend};

    backend->Hold(true);
    sim->step(1ms);
    sim->publish(sim::topics::kState, Truth(*sim));
    sim->step(20ms);
    ASSERT_TRUE(backend->WaitForFrames(1));
    // Queue another frame while SimWork is actively busy on frame 1.
    sim->publish(sim::topics::kState, Truth(*sim, {2.8, 4.0, 0.08}));
    sim->step(20ms);

    // Keep the detector held across sim.reset() so destructor teardown genuinely
    // exercises bounded worker detach under active load, releasing only after
    // verifying shutdown completed promptly within bound.
    const auto start = std::chrono::steady_clock::now();
    sim.reset();
    const auto elapsed = std::chrono::steady_clock::now() - start;
    backend->Hold(false);
    EXPECT_GE(backend->frames().size(), 1u);
    EXPECT_LT(elapsed, 5s) << "raster shutdown took "
                           << std::chrono::duration<double>(elapsed).count()
                           << " s";
  }

  // 2. Active live RecordedCameraSource destructor shutdown.
  {
    const auto dir =
        std::filesystem::path(::testing::TempDir()) /
        ("talos_vision_shutdown_rec_" + std::to_string(::getpid()));
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    vision::FieldLayout layout;
    std::string err;
    ASSERT_TRUE(vision::LoadFieldLayoutFromFile(Runfile("TALOS_TEST_LAYOUT"),
                                                0.1651, &layout, &err))
        << err;
    const auto model = gpu_apriltags::CameraModel::make_pinhole(
        820.0, 820.0, 640.0, 360.0, 1280, 720);
    const vision::CameraExtrinsics extr{0.25, 0.0, 0.50, 0.0, -0.05, 0.0};
    std::vector<std::uint8_t> gray;
    vision::RenderFieldTagsGray8(
        layout, model, extr, vision::MakeFieldRobotPose(2.7, 4.0, 0.0), gray);
    const auto bmp = vision::EncodeGray8Bmp(gray.data(), 1280, 720);
    std::ofstream(dir / "0.bmp", std::ios::binary)
        .write(reinterpret_cast<const char*>(bmp.data()),
               static_cast<std::streamsize>(bmp.size()));
    std::ofstream(dir / "1.bmp", std::ios::binary)
        .write(reinterpret_cast<const char*>(bmp.data()),
               static_cast<std::streamsize>(bmp.size()));
    std::ofstream(dir / "timestamps.csv")
        << "file,pts_ns\n0.bmp,0\n1.bmp,5000000000\n";

    auto rt_state = std::make_shared<RealtimeState>();
    RealtimeRecordedNode::rt_state = rt_state;
    std::optional<talos::testing::Sim> sim{
        MakeSim(/*rasterize=*/false, "device = \"recording:" + dir.string() +
                                         "\"\nframe_timeout_us = 10000000\n")};
    auto& cam = sim->add<RealtimeRecordedNode>("front_left_camera");
    // Deterministically synchronize with PlayRealtime() emitting frame 0 and
    // Work() completing its processing before destructing, so PlayRealtime() is
    // actively waiting on frame 1 (+5 s) when destructor runs.
    sim->step(10ms);
    ASSERT_TRUE(cam.WaitForLiveWorker(10s));
    {
      std::unique_lock lock(rt_state->mu);
      ASSERT_TRUE(rt_state->cv.wait_for(
          lock, 10s, [&] { return rt_state->frames_emitted >= 1; }));
    }
    ASSERT_TRUE(cam.WaitForLiveWorker(10s));
    sim->step(10ms);
    const auto st =
        sim->latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(st.has_value());
    ASSERT_GE(st->frames_processed_count(), 1u);

    const auto start = std::chrono::steady_clock::now();
    sim.reset();
    const auto elapsed = std::chrono::steady_clock::now() - start;
    EXPECT_LT(elapsed, 2s) << "recording shutdown took "
                           << std::chrono::duration<double>(elapsed).count()
                           << " s";
    std::filesystem::remove_all(dir);
  }
}

struct WedgedState {
  std::mutex mu;
  std::condition_variable cv;
  bool release{false};
  bool in_stop{false};
  bool core_destroyed{false};
};

class WedgedSource final : public vision::CameraSource {
 public:
  explicit WedgedSource(std::shared_ptr<WedgedState> st)
      : st_(std::move(st)) {}
  std::uint32_t camera_id() const override { return 0; }
  std::string device_id() const override { return "wedged"; }
  std::string name() const override { return "wedged"; }
  std::vector<vision::CameraMode> SupportedModes() const override { return {}; }
  vision::CameraMode CurrentMode() const override { return {}; }
  bool SetMode(const vision::CameraMode&) override { return true; }
  vision::CameraControls GetControls() const override { return {}; }
  bool SetControls(const vision::CameraControls&) override { return true; }
  void SetFrameCallback(vision::FrameCallback) override {}
  void SetConnectionCallback(vision::ConnectionCallback) override {}
  bool Start() override {
    running_ = true;
    return true;
  }
  void Stop() override {
    std::unique_lock lock(st_->mu);
    st_->in_stop = true;
    st_->cv.notify_all();
    st_->cv.wait(lock, [this] { return st_->release; });
    running_ = false;
  }
  bool IsRunning() const override { return running_; }
  bool IsConnected() const override { return running_; }

 private:
  std::shared_ptr<WedgedState> st_;
  bool running_{false};
};

struct WedgedNode : CameraNode {
  inline static std::shared_ptr<WedgedState> state;
  static SourceFactory MakeFactory(std::shared_ptr<WedgedState> s) {
    std::shared_ptr<void> core_guard(nullptr, [s](void*) {
      {
        std::lock_guard lock(s->mu);
        s->core_destroyed = true;
      }
      s->cv.notify_all();
    });
    return [s, guard = std::move(core_guard)](
               const vision::CameraSourceConfig&) {
      return std::make_unique<WedgedSource>(s);
    };
  }
  explicit WedgedNode(talos::Node& node)
      : CameraNode(node, std::nullopt, MakeFactory(state)) {}
};

TEST(CameraShutdownTimingTest, WedgedCameraSourceShutdownIsBounded) {
  auto state = std::make_shared<WedgedState>();
  // Declared before `sim` so cleanup releases the wedged worker even if an
  // assertion fails, and deterministically waits for Core destruction.
  struct Release {
    std::shared_ptr<WedgedState> s;
    ~Release() {
      {
        std::lock_guard lock(s->mu);
        s->release = true;
      }
      s->cv.notify_all();
      std::unique_lock lock(s->mu);
      s->cv.wait_for(lock, 5s, [this] { return s->core_destroyed; });
    }
  } release{state};

  WedgedNode::state = state;
  std::optional<talos::testing::Sim> sim{
      MakeSim(/*rasterize=*/false, "device = \"wedged\"\n")};
  auto& cam = sim->add<WedgedNode>("front_left_camera");
  sim->step(10ms);
  ASSERT_TRUE(cam.WaitForLiveWorker(5s));

  const auto start = std::chrono::steady_clock::now();
  sim.reset();
  const auto elapsed = std::chrono::steady_clock::now() - start;
  EXPECT_LT(elapsed, 3s) << "wedged shutdown took "
                         << std::chrono::duration<double>(elapsed).count()
                         << " s";
  {
    std::lock_guard lock(state->mu);
    EXPECT_TRUE(state->in_stop);
    state->release = true;
  }
  state->cv.notify_all();
  {
    std::unique_lock lock(state->mu);
    ASSERT_TRUE(
        state->cv.wait_for(lock, 5s, [&] { return state->core_destroyed; }));
  }
}

class SingleFrameSource final : public vision::CameraSource {
 public:
  explicit SingleFrameSource(std::shared_ptr<std::vector<std::uint8_t>> pixels)
      : pixels_(std::move(pixels)) {}
  std::uint32_t camera_id() const override { return 0; }
  std::string device_id() const override { return "single_frame"; }
  std::string name() const override { return "single_frame"; }
  std::vector<vision::CameraMode> SupportedModes() const override { return {}; }
  vision::CameraMode CurrentMode() const override { return {}; }
  bool SetMode(const vision::CameraMode&) override { return true; }
  vision::CameraControls GetControls() const override { return {}; }
  bool SetControls(const vision::CameraControls&) override { return true; }
  void SetFrameCallback(vision::FrameCallback cb) override {
    std::lock_guard lock(mu_);
    frame_cb_ = std::move(cb);
  }
  void SetConnectionCallback(vision::ConnectionCallback) override {}
  bool Start() override {
    running_ = true;
    vision::FrameCallback cb;
    {
      std::lock_guard lock(mu_);
      cb = frame_cb_;
    }
    if (cb && pixels_) {
      vision::Frame frame(0, 1, 1, 1'000'000'000LL, 1280, 720, 1280,
                          vision::PixelFormat::kGray8, pixels_);
      frame.mutable_metadata().timestamp_kind =
          vision::TimestampKind::kExposure;
      cb(frame);
    }
    return true;
  }
  void Stop() override { running_ = false; }
  bool IsRunning() const override { return running_; }
  bool IsConnected() const override { return running_; }

 private:
  std::shared_ptr<std::vector<std::uint8_t>> pixels_;
  std::mutex mu_;
  vision::FrameCallback frame_cb_;
  bool running_{false};
};

struct WedgedLiveDetectNode : CameraNode {
  inline static std::shared_ptr<GatedBackend> backend;
  inline static std::shared_ptr<std::vector<std::uint8_t>> pixels;
  explicit WedgedLiveDetectNode(talos::Node& node)
      : CameraNode(
            node, std::nullopt,
            [px = pixels](const vision::CameraSourceConfig&) {
              return std::make_unique<SingleFrameSource>(px);
            },
            backend) {}
};

// Regression test: when the live worker thread is wedged inside Detect() during
// Shutdown(), detaching the worker and resetting runner_ must not race with
// OnRunnerFrameUpdate() once the detector unblocks.
TEST(CameraShutdownTimingTest, WedgedLiveWorkerShutdownHasNoRunnerDataRace) {
  auto backend = std::make_shared<GatedBackend>();
  auto pixels = std::make_shared<std::vector<std::uint8_t>>(1280u * 720u, 128u);
  WedgedLiveDetectNode::backend = backend;
  WedgedLiveDetectNode::pixels = pixels;

  struct Release {
    std::shared_ptr<GatedBackend> b;
    ~Release() { b->Hold(false); }
  } release{backend};

  backend->Hold(true);
  std::optional<talos::testing::Sim> sim{MakeSim(
      /*rasterize=*/false, "device = \"single_frame\"\n")};
  sim->add<WedgedLiveDetectNode>("front_left_camera");
  sim->step(10ms);
  ASSERT_TRUE(backend->WaitForFrames(1));

  // Destroy the node while Detect() is held; Shutdown() detaches the live
  // worker and stops/resets runner_ concurrently with the blocked worker.
  const auto start = std::chrono::steady_clock::now();
  sim.reset();
  const auto elapsed = std::chrono::steady_clock::now() - start;
  backend->Hold(false);
  EXPECT_LT(elapsed, 5s) << "wedged live shutdown took "
                         << std::chrono::duration<double>(elapsed).count()
                         << " s";
}

}  // namespace
}  // namespace talos_vision
