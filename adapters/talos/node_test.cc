#include <gtest/gtest.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <memory>
#include <mutex>
#include <numbers>
#include <optional>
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
#include "sim/sim_generated.h"
#include "sim/topics.h"
#include "talOS/node/allocation_probe.h"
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

std::filesystem::path MakeTempDir(const std::string& tag) {
  const auto dir = std::filesystem::path(::testing::TempDir()) /
                   ("talos_vision_" + tag + "_" + std::to_string(::getpid()));
  std::filesystem::remove_all(dir);
  std::filesystem::create_directories(dir);
  return dir;
}

vision::FieldLayout LoadTestLayout(double tag_size = 0.1651) {
  vision::FieldLayout layout;
  std::string err;
  const bool ok = vision::LoadFieldLayoutFromFile(Runfile("TALOS_TEST_LAYOUT"),
                                                  tag_size, &layout, &err);
  if (!ok) throw std::runtime_error("failed to load test layout: " + err);
  return layout;
}

talos::testing::Sim MakeSim(bool rasterize,
                            std::string_view camera_overrides = {},
                            std::string_view node_overrides = {},
                            std::string_view extra_toml = {}) {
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
  if (!extra_toml.empty()) {
    text << extra_toml;
  }
  return talos::testing::Sim::FromToml(text.str());
}

geometry::OdometrySample Truth(const talos::testing::Sim& sim,
                               geometry::Pose2d pose = {2.7, 4.0, 0.08}) {
  return {static_cast<std::uint64_t>(sim.now().nanos()), pose,
          geometry::Twist2d{0.0, 0.0, 0.0}};
}

constexpr std::uint32_t TestFnv1a32(std::string_view text) noexcept {
  std::uint32_t h = 2166136261u;
  for (const char c : text) {
    h ^= static_cast<unsigned char>(c);
    h *= 16777619u;
  }
  return h;
}
static_assert(TestFnv1a32("") == 0x811c9dc5u);
static_assert(TestFnv1a32("foobar") == 0xbf9cf968u);

sim::ChassisPose MakeChassisPose(std::uint64_t stamp_ns, double x_m, double y_m,
                                 double z_m, double roll_rad, double pitch_rad,
                                 double yaw_rad) {
  return sim::ChassisPose{stamp_ns, x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad,
                          0.0,      0.0, 0.0, 0.0, 0.0,      0.0};
}

sim::VisionVisibility MakeVisionVisibility(
    std::uint64_t stamp_ns,
    const std::vector<std::pair<std::string_view, std::uint64_t>>& entries,
    std::uint32_t camera_count_override = 0, std::uint32_t tag_count = 10) {
  sim::VisionVisibility vis{};
  vis.mutate_sample_time_ns(stamp_ns);
  vis.mutate_camera_count(camera_count_override > 0
                              ? camera_count_override
                              : static_cast<std::uint32_t>(entries.size()));
  vis.mutate_tag_count(tag_count);
  auto* ids = vis.mutable_camera_id();
  auto* masks = vis.mutable_visible_tag_mask();
  const std::size_t n = std::min<std::size_t>(entries.size(), ids->size());
  for (std::size_t i = 0; i < n; ++i) {
    ids->Mutate(static_cast<flatbuffers::uoffset_t>(i),
                TestFnv1a32(entries[i].first));
    masks->Mutate(static_cast<flatbuffers::uoffset_t>(i), entries[i].second);
  }
  return vis;
}

bool Observed(const talos::testing::Sim& sim, std::uint64_t sample_ns) {
  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  return obs.has_value() && obs->sample_time_ns() == sample_ns;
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

  // While held, the worker blocks in its next IsRunning() call, as it would
  // behind a detection slower than the frame period.
  void Hold(bool hold) {
    {
      std::lock_guard lock(gate_mutex);
      held = hold;
    }
    gate_changed.notify_all();
  }
  void WaitGate() {
    std::unique_lock lock(gate_mutex);
    blocked = held;
    gate_changed.notify_all();
    gate_changed.wait(lock, [this] { return !held; });
    blocked = false;
  }
  bool WaitBlocked() {
    std::unique_lock lock(gate_mutex);
    return gate_changed.wait_for(lock, 5s, [this] { return blocked; });
  }
  std::mutex gate_mutex;
  std::condition_variable gate_changed;
  bool held{false};
  bool blocked{false};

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

class FakeCameraSource : public vision::CameraSource {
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
  bool IsRunning() const override {
    device_->WaitGate();
    return running_;
  }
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

// Simulates Linux V4L2CameraSource: Start() spawns a background thread,
// returns true immediately with IsRunning() == true and IsConnected() == false,
// and transitions to connected (or error/disconnect) asynchronously when
// signalled.
struct AsyncV4L2FakeDevice {
  enum class Action {
    kPending,
    kConnect,
    kFailOpen,
    kDisconnect,
  };

  std::mutex mutex;
  std::condition_variable cv;
  vision::FrameCallback frame_cb;
  vision::ConnectionCallback conn_cb;
  vision::CameraSourceConfig config;
  Action next_action{Action::kPending};
  bool active_running{false};
  bool active_connected{false};
  std::atomic<int> starts{0};
  std::atomic<int> stops{0};
  std::atomic<bool> apply_controls{true};
  std::shared_ptr<const std::vector<std::uint8_t>> pixels;

  void Trigger(Action action) {
    {
      std::lock_guard lock(mutex);
      next_action = action;
    }
    cv.notify_all();
  }

  bool WaitForStarts(int expected) {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [&] { return starts.load() >= expected; });
  }

  bool WaitConnected(bool state) {
    std::unique_lock lock(mutex);
    return cv.wait_for(lock, 5s, [&] { return active_connected == state; });
  }

  void Emit(std::int64_t stamp, vision::TimestampKind kind) {
    vision::FrameCallback cb;
    vision::CameraSourceConfig cfg;
    std::shared_ptr<const std::vector<std::uint8_t>> px;
    {
      std::lock_guard lock(mutex);
      cb = frame_cb;
      cfg = config;
      px = pixels;
    }
    if (!cb) return;
    vision::FrameMetadata meta;
    meta.camera_id = cfg.camera_id;
    meta.session_id = 1;
    meta.sequence_number = 1;
    meta.capture_time_ns = stamp;
    meta.raw_timestamp_ns = stamp;
    meta.timestamp_kind = kind;
    meta.width = cfg.width;
    meta.height = cfg.height;
    meta.stride = cfg.width;
    meta.format = vision::PixelFormat::kGray8;
    const vision::Frame frame =
        px ? vision::Frame::Borrowed(meta, px->data(), px->size())
           : vision::Frame::Owned(
                 meta,
                 std::vector<std::uint8_t>(
                     static_cast<std::size_t>(cfg.width) * cfg.height, 0));
    cb(frame);
  }
};

class AsyncV4L2FakeSource final : public vision::CameraSource {
 public:
  AsyncV4L2FakeSource(std::shared_ptr<AsyncV4L2FakeDevice> dev,
                      const vision::CameraSourceConfig& cfg)
      : dev_(std::move(dev)) {
    std::lock_guard lock(dev_->mutex);
    dev_->config = cfg;
  }
  ~AsyncV4L2FakeSource() override { Stop(); }

  std::uint32_t camera_id() const override { return 0; }
  std::string device_id() const override { return "/dev/video0"; }
  std::string name() const override { return "async_v4l2_fake"; }
  std::vector<vision::CameraMode> SupportedModes() const override { return {}; }
  vision::CameraMode CurrentMode() const override { return {}; }
  bool SetMode(const vision::CameraMode&) override { return true; }
  vision::CameraControls GetControls() const override { return {}; }
  bool SetControls(const vision::CameraControls&) override { return true; }
  void SetFrameCallback(vision::FrameCallback cb) override {
    std::lock_guard lock(dev_->mutex);
    dev_->frame_cb = std::move(cb);
  }
  void SetConnectionCallback(vision::ConnectionCallback cb) override {
    std::lock_guard lock(dev_->mutex);
    dev_->conn_cb = std::move(cb);
  }
  bool Start() override {
    if (running_.load(std::memory_order_acquire)) return true;
    if (thread_.joinable()) thread_.join();
    {
      std::lock_guard lock(dev_->mutex);
      stop_req_ = false;
      running_.store(true, std::memory_order_release);
      connected_.store(false, std::memory_order_release);
      dev_->active_running = true;
      dev_->active_connected = false;
      dev_->starts.fetch_add(1, std::memory_order_seq_cst);
    }
    dev_->cv.notify_all();
    thread_ = std::thread([this] { RunLoop(); });
    return true;
  }
  void Stop() override {
    bool had_thread = false;
    {
      std::lock_guard lock(dev_->mutex);
      stop_req_ = true;
      had_thread = thread_.joinable();
    }
    dev_->cv.notify_all();
    if (had_thread) {
      thread_.join();
      dev_->stops.fetch_add(1, std::memory_order_seq_cst);
    }
    running_.store(false, std::memory_order_release);
    connected_.store(false, std::memory_order_release);
    {
      std::lock_guard lock(dev_->mutex);
      dev_->active_running = false;
      dev_->active_connected = false;
    }
    dev_->cv.notify_all();
  }
  bool IsRunning() const override {
    return running_.load(std::memory_order_acquire);
  }
  bool IsConnected() const override {
    return connected_.load(std::memory_order_acquire);
  }
  bool controls_applied() const override {
    return dev_->apply_controls.load(std::memory_order_acquire);
  }

 private:
  void RunLoop() {
    while (true) {
      AsyncV4L2FakeDevice::Action act = AsyncV4L2FakeDevice::Action::kPending;
      vision::ConnectionCallback cb;
      {
        std::unique_lock lock(dev_->mutex);
        dev_->cv.wait(lock, [this] {
          return stop_req_ ||
                 dev_->next_action != AsyncV4L2FakeDevice::Action::kPending;
        });
        if (stop_req_) break;
        act = std::exchange(dev_->next_action,
                            AsyncV4L2FakeDevice::Action::kPending);
        cb = dev_->conn_cb;
      }
      if (act == AsyncV4L2FakeDevice::Action::kConnect) {
        connected_.store(true, std::memory_order_release);
        {
          std::lock_guard lock(dev_->mutex);
          dev_->active_connected = true;
        }
        dev_->cv.notify_all();
        if (cb) cb(vision::ConnectionState::kConnected, "V4L2 streaming");
      } else if (act == AsyncV4L2FakeDevice::Action::kFailOpen) {
        running_.store(false, std::memory_order_release);
        connected_.store(false, std::memory_order_release);
        {
          std::lock_guard lock(dev_->mutex);
          dev_->active_running = false;
          dev_->active_connected = false;
        }
        dev_->cv.notify_all();
        if (cb) cb(vision::ConnectionState::kError, "V4L2 open failed");
        return;
      } else if (act == AsyncV4L2FakeDevice::Action::kDisconnect) {
        running_.store(false, std::memory_order_release);
        connected_.store(false, std::memory_order_release);
        {
          std::lock_guard lock(dev_->mutex);
          dev_->active_running = false;
          dev_->active_connected = false;
        }
        dev_->cv.notify_all();
        if (cb) {
          cb(vision::ConnectionState::kDisconnected, "V4L2 camera stopped");
        }
        return;
      }
    }
    running_.store(false, std::memory_order_release);
    connected_.store(false, std::memory_order_release);
  }

  std::shared_ptr<AsyncV4L2FakeDevice> dev_;
  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  bool stop_req_{false};
  std::thread thread_;
};

struct AsyncV4L2TestNode : CameraNode {
  inline static std::shared_ptr<AsyncV4L2FakeDevice> device;
  explicit AsyncV4L2TestNode(talos::Node& node)
      : CameraNode(node, std::nullopt,
                   [cam = device](const vision::CameraSourceConfig& cfg) {
                     return std::make_unique<AsyncV4L2FakeSource>(cam, cfg);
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
  std::vector<std::uint64_t> frames() {
    std::lock_guard lock(mutex_);
    return frames_;
  }
  bool WaitForFrames(std::size_t count) {
    std::unique_lock lock(mutex_);
    return changed_.wait_for(lock, 5s, [&] { return frames_.size() >= count; });
  }
  bool WaitForEntered(std::size_t count) { return WaitForFrames(count); }

 private:
  std::shared_ptr<vision::DetectorBackend> cpu_;
  std::mutex mutex_;
  std::condition_variable changed_;
  bool held_{false};
  std::vector<std::uint64_t> frames_;
};

struct GatedSimNode : CameraNode {
  inline static std::shared_ptr<GatedBackend> backend;
  explicit GatedSimNode(talos::Node& node)
      : CameraNode(node, std::nullopt, {}, backend) {}
};

struct LayoutInjectedNode : CameraNode {
  inline static vision::FieldLayout injected_layout;
  explicit LayoutInjectedNode(talos::Node& node)
      : CameraNode(node, injected_layout) {}
};

std::shared_ptr<const std::vector<std::uint8_t>> RenderView(
    const vision::PipelineConfig& cfg, double x_m, double y_m, double yaw_rad) {
  auto pixels = std::make_shared<std::vector<std::uint8_t>>();
  vision::SyntheticRenderOptions opts;
  opts.noise_sigma = 0.0;
  opts.min_tag_edge_px = 4.0;
  const auto visible = vision::RenderFieldTagsGray8(
      cfg.layout, cfg.camera_model, cfg.extrinsics.value(),
      vision::MakeFieldRobotPose(x_m, y_m, yaw_rad), *pixels, opts);
  EXPECT_GE(visible.size(), 2u);
  return pixels;
}

// Node test matrix (docs/TESTING.md §7): localizes from live gateway truth
// while disabled, with no Driver Station or actuation target.
// REQ-CONTRACT-25
TEST(TalosCameraNodeTest, PublishesFromALiveInput) {
  static_assert(sizeof(vision::VisionStatus) == 112);
  static_assert(sizeof(geometry::PoseObservation) == 64);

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
  EXPECT_TRUE(std::isfinite(obs->x_std_m()));
  EXPECT_TRUE(std::isfinite(obs->y_std_m()));
  EXPECT_TRUE(std::isfinite(obs->yaw_std_rad()));
  EXPECT_GE(obs->x_std_m(), CameraNode::kDefaultMinXyStdM);
  EXPECT_GE(obs->y_std_m(), CameraNode::kDefaultMinXyStdM);
  EXPECT_GE(obs->yaw_std_rad(), CameraNode::kDefaultMinYawStdRad);

  const auto st = sim.latest<vision::VisionStatus>("/front_left_camera/status");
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
  ASSERT_TRUE(AdvanceSimUntil(
      sim, cam, truth, [&] { return Observed(sim, truth.sample_time_ns()); }));

  EXPECT_TRUE(cam.pipeline_initialized());
  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(obs.has_value());
  EXPECT_TRUE(obs->valid());
  EXPECT_GE(obs->tag_count(), 2u);
  EXPECT_NEAR(obs->pose().x_m(), 2.7, 0.05);
  EXPECT_NEAR(obs->pose().y_m(), 4.0, 0.05);
  EXPECT_NEAR(obs->pose().yaw_rad(), 0.08, 0.03);

  const auto st = sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st.has_value());
  EXPECT_TRUE(st->healthy());
  EXPECT_GE(st->frames_processed_count(), 1u);
  EXPECT_GE(st->visible_tag_count(), 2u);
}

// Node test matrix: stale truth clears validity and health; fresh truth
// recovers cleanly.
// REQ-CONTRACT-25
TEST(TalosCameraNodeTest, StaleInputClearsValidity) {
  auto sim = MakeSim(/*rasterize=*/false);
  sim.add<CameraNode>("front_left_camera");
  sim.publish(sim::topics::kState, Truth(sim));
  sim.step(50ms);

  auto observed = [&] {
    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    EXPECT_TRUE(obs.has_value());
    return obs.value_or(geometry::PoseObservation{});
  };
  auto status = [&] {
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    EXPECT_TRUE(st.has_value());
    return st.value_or(vision::VisionStatus{});
  };

  ASSERT_TRUE(observed().valid());
  EXPECT_TRUE(status().healthy());

  sim.step(200ms);  // Past command_timeout_us (100 ms).
  EXPECT_FALSE(observed().valid());
  EXPECT_FALSE(status().healthy());
  EXPECT_EQ(status().visible_tag_count(), 0u);

  sim.publish(sim::topics::kState, Truth(sim));
  sim.step(50ms);
  EXPECT_TRUE(observed().valid());
  EXPECT_TRUE(status().healthy());
}

TEST(TalosCameraNodeTest, FacingAwayPublishesInvalidInsteadOfHoldingLastPose) {
  auto sim = MakeSim(/*rasterize=*/false);
  sim.add<CameraNode>("front_left_camera");
  sim.publish(sim::topics::kState, Truth(sim, {2.7, 4.0, 0.0}));
  sim.step(50ms);
  const auto initial =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(initial.has_value());
  ASSERT_TRUE(initial->valid());

  // Rotate to face -Y where no tags face +Y.
  sim.publish(sim::topics::kState,
              Truth(sim, {2.7, 4.0, -std::numbers::pi / 2.0}));
  sim.step(50ms);
  const auto status =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(status.has_value());
  ASSERT_TRUE(obs.has_value());
  EXPECT_EQ(status->visible_tag_count(), 0u);
  EXPECT_FALSE(obs->valid());
}

// REQ-CONTRACT-27
TEST(TalosCameraNodeTest, LatencyOffsetUnderflowPublishesInvalid) {
  auto sim = MakeSim(/*rasterize=*/false, "latency_offset_us = 40000\n");
  sim.add<CameraNode>("front_left_camera");
  sim.publish(sim::topics::kState, Truth(sim));
  sim.step(10ms);
  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  const auto st = sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(obs.has_value());
  ASSERT_TRUE(st.has_value());
  EXPECT_FALSE(obs->valid());
  EXPECT_EQ(obs->sample_time_ns(), 0u);
  EXPECT_FALSE(st->alert_warning_stale_timestamps());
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
  auto delay_sim =
      MakeSim(/*rasterize=*/false, "sim_timestamp_lag_us = 40000\n");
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
}

TEST(TalosCameraNodeTest,
     CatchUpTickPublishesEveryDueObservationInCaptureOrder) {
  auto sim = MakeSim(
      /*rasterize=*/false,
      "fps = 60\nsim_timestamp_lag_us = 100000\nlatency_offset_us = 100000\n",
      "period_us = 30000\n",
      "[subsystems.observer]\nnode = \"//:node\"\nperiod_us = 30000\n");
  sim.add<CameraNode>("front_left_camera");
  auto& observer = sim.add<CameraObserver>("observer");

  // Truth advances more slowly than node time. Two already-queued frames
  // become due together at 120 ms; both must survive the catch-up tick.
  for (int i = 0; i < 4; ++i) {
    sim.publish(
        sim::topics::kState,
        geometry::OdometrySample{static_cast<std::uint64_t>(i) * 17'000'000u,
                                 geometry::Pose2d{2.7 + i * 0.01, 4.0, 0.0},
                                 geometry::Twist2d{}});
    sim.step(30ms);
    if (i < 3) {
      EXPECT_TRUE(observer.frames.empty());
    }
  }
  ASSERT_EQ(observer.frames.size(), 2u);
  EXPECT_EQ(observer.frames[0].observation.sample_time_ns(), 0u);
  EXPECT_EQ(observer.frames[1].observation.sample_time_ns(), 17'000'000u);
  EXPECT_EQ(observer.frames[0].delivery_ns, observer.frames[1].delivery_ns);
  auto status = sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(status.has_value());
  EXPECT_EQ(status->frames_captured_count(), 4u);
  EXPECT_EQ(status->frames_processed_count(), 4u);
  EXPECT_EQ(status->frames_dropped_count(), 0u);
  EXPECT_EQ(status->frame_period_us(), 17000u);
  EXPECT_EQ(status->last_latency_us(), 103000u);

  sim.step(60ms);
  ASSERT_EQ(observer.frames.size(), 4u);
  for (std::size_t i = 0; i < observer.frames.size(); ++i) {
    EXPECT_TRUE(observer.frames[i].observation.valid());
    EXPECT_EQ(observer.frames[i].observation.sample_time_ns(), i * 17'000'000u);
  }
  status = sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(status.has_value());
  EXPECT_EQ(status->frames_captured_count(), 4u);
  EXPECT_EQ(status->frames_dropped_count(), 0u);
}

TEST(TalosCameraNodeTest, FullDelayedQueueDropsAndCountsOnlyItsOldestCapture) {
  auto sim = MakeSim(
      /*rasterize=*/false,
      "fps = 60\nsim_timestamp_lag_us = 40000\nlatency_offset_us = 40000\n",
      "period_us = 1000\n",
      "[subsystems.observer]\nnode = \"//:node\"\nperiod_us = 1000\n");
  sim.add<CameraNode>("front_left_camera");
  auto& observer = sim.add<CameraObserver>("observer");
  // ceil(40 ms * 60 fps) + 2 = 5 slots. Deliberately future-dated truth
  // fills them before any delivery, forcing one genuine oldest-frame loss.
  for (int ms = 0; ms < 240; ++ms) {
    const int capture_index = std::min(ms, 5);
    sim.publish(sim::topics::kState,
                geometry::OdometrySample{
                    (100u + static_cast<std::uint64_t>(capture_index) * 17u) *
                        1'000'000u,
                    geometry::Pose2d{2.7 + capture_index * 0.01, 4.0, 0.08},
                    geometry::Twist2d{}});
    sim.step(1ms);
    if (ms == 5) {
      EXPECT_TRUE(observer.frames.empty());
      const auto status =
          sim.latest<vision::VisionStatus>("/front_left_camera/status");
      ASSERT_TRUE(status.has_value()) << "missing camera status";
      EXPECT_EQ(status->frames_captured_count(), 6u);
      EXPECT_EQ(status->frames_dropped_count(), 1u);
    }
  }
  const auto status =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(status.has_value()) << "missing camera status";
  // The evicted capture counts once, as dropped: processed + dropped ==
  // captured.
  EXPECT_EQ(status->frames_captured_count(), 6u);
  EXPECT_EQ(status->frames_processed_count(), 5u);
  EXPECT_EQ(status->frames_dropped_count(), 1u);
  EXPECT_EQ(status->frame_period_us(), 17000u);
  EXPECT_EQ(status->last_latency_us(), 40000u);
  ASSERT_EQ(observer.frames.size(), 5u);
  for (std::size_t i = 0; i < observer.frames.size(); ++i) {
    EXPECT_TRUE(observer.frames[i].observation.valid());
    EXPECT_EQ(observer.frames[i].observation.sample_time_ns(),
              (117u + i * 17u) * 1'000'000u);
  }
}

TEST(TalosCameraNodeTest, UsesSharedRangeAndFieldBoundsGate) {
  // 1. x > field width (13.5 > 8.069) accepted near far-wall tags 7/8,
  // catching swapped length/width arguments.
  {
    auto sim = MakeSim(/*rasterize=*/false);
    sim.add<CameraNode>("front_left_camera");
    sim.publish(sim::topics::kState, Truth(sim, {13.5, 4.0, std::numbers::pi}));
    sim.step(50ms);
    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    ASSERT_TRUE(obs.has_value());
    EXPECT_TRUE(obs->valid());
    EXPECT_GE(obs->tag_count(), 2u);
    EXPECT_NEAR(obs->pose().x_m(), 13.5, 0.05);
    EXPECT_NEAR(obs->pose().y_m(), 4.0, 0.05);
  }

  // 2. Off-field (y < 0) facing tags 9/10 at y = 2.0: tags are visible,
  // solved off-field pose must be rejected by the field-bounds gate.
  {
    auto sim = MakeSim(/*rasterize=*/false);
    sim.add<CameraNode>("front_left_camera");
    sim.publish(sim::topics::kState,
                Truth(sim, {3.5, -0.5, std::numbers::pi / 2.0}));
    sim.step(50ms);
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    ASSERT_TRUE(st.has_value());
    ASSERT_TRUE(obs.has_value());
    EXPECT_GE(st->visible_tag_count(), 2u);
    EXPECT_FALSE(obs->valid());
  }

  // 3. Tight max_range_m rejects visible tags and increments
  // range_rejected_count in the raster pipeline.
  {
    auto sim = MakeSim(/*rasterize=*/true, "max_range_m = 0.5\n");
    auto& cam = sim.add<CameraNode>("front_left_camera");
    const auto truth = Truth(sim, {2.7, 4.0, 0.0});
    sim.publish(sim::topics::kState, truth);
    sim.step(50ms);
    ASSERT_TRUE(AdvanceSimUntil(sim, cam, truth, [&] {
      return Observed(sim, truth.sample_time_ns());
    }));
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    ASSERT_TRUE(st.has_value());
    ASSERT_TRUE(obs.has_value());
    EXPECT_EQ(st->visible_tag_count(), 0u);
    EXPECT_GE(st->range_rejected_count(), 2u);
    EXPECT_FALSE(obs->valid());
  }
}

TEST(TalosCameraNodeTest, RefusesQueuesSizedPastTheBound) {
  struct Case {
    const char* camera;
    const char* node;
    const char* second_key;
  };
  for (const auto& test :
       {Case{"fps = 12800\n", "period_us = 10000\n", "period_us"},
        Case{"fps = 300\nsim_timestamp_lag_us = 999000\n",
             "period_us = 10000\n", "sim_timestamp_lag_us"}}) {
    SCOPED_TRACE(test.camera);
    auto sim = MakeSim(/*rasterize=*/false, test.camera, test.node);
    try {
      sim.add<CameraNode>("front_left_camera");
      ADD_FAILURE() << "constructed";
    } catch (const std::invalid_argument& error) {
      const std::string message = error.what();
      EXPECT_NE(message.find("camera.fps"), std::string::npos) << message;
      EXPECT_NE(message.find(test.second_key), std::string::npos) << message;
    }
  }
  for (const auto& test : {Case{"fps = 240\n", "period_us = 500000\n", ""},
                           Case{"fps = 240\nsim_timestamp_lag_us = 999000\n",
                                "period_us = 10000\n", ""}}) {
    SCOPED_TRACE(test.camera);
    auto sim = MakeSim(/*rasterize=*/false, test.camera, test.node);
    EXPECT_NO_THROW(sim.add<CameraNode>("front_left_camera"));
  }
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

    sim.step(150ms);
    const auto during_outage =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(during_outage.has_value());
    EXPECT_EQ(during_outage->sim_truth_outage_count(), 1u);

    backend->Hold(false);
    ASSERT_TRUE(cam.WaitForSimWorker(60s));
    const auto new_truth = Truth(sim, {3.0, 4.0, 0.0});
    sim.publish(sim::topics::kState, new_truth);
    sim.step(10ms);
    const auto after_collect =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    ASSERT_TRUE(after_collect.has_value());
    EXPECT_FALSE(after_collect->valid());
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->frames_processed_count(), 0u);
    EXPECT_GE(st->frames_dropped_count(), 1u);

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

// Two raster results the worker finishes between two collections must both
// publish, in capture order, each with its own capture stamp, and processed +
// dropped == captured once none is in flight.
TEST(TalosCameraNodeTest,
     SimResultsFinishedBetweenTicksAllPublishInCaptureOrder) {
  auto backend = std::make_shared<GatedBackend>();
  GatedSimNode::backend = backend;
  auto sim = MakeSim(
      /*rasterize=*/true, {}, "period_us = 10000\n",
      "[subsystems.observer]\nnode = \"//:node\"\nperiod_us = 10000\n");
  auto& camera = sim.add<GatedSimNode>("front_left_camera");
  auto& observer = sim.add<CameraObserver>("observer");
  struct Release {
    GatedBackend& backend;
    ~Release() { backend.Hold(false); }
  } release{*backend};
  backend->Hold(true);
  auto captured = [&] {
    const auto status =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    return status ? status->frames_captured_count() : 0u;
  };
  // The first capture is held in the detector, so no tick can collect it;
  // the second is posted behind it.
  std::vector<geometry::OdometrySample> truths;
  for (int i = 0; i < 10 && captured() < 2; ++i) {
    const auto truth = Truth(sim);
    sim.publish(sim::topics::kState, truth);
    sim.step(10ms);
    if (captured() > truths.size()) truths.push_back(truth);
    if (truths.size() == 1) {
      ASSERT_TRUE(backend->WaitForFrames(1));
    }
  }
  ASSERT_EQ(truths.size(), 2u);
  ASSERT_TRUE(observer.frames.empty());
  // Both finish before the next tick.
  backend->Hold(false);
  ASSERT_TRUE(camera.WaitForSimWorker(60s));
  ASSERT_EQ(backend->frames().size(), 2u);
  // The same truth stays fresh without making a capture due.
  sim.publish(sim::topics::kState, truths.back());
  sim.step(10ms);
  ASSERT_EQ(observer.frames.size(), 2u);
  for (std::size_t i = 0; i < truths.size(); ++i) {
    EXPECT_EQ(observer.frames[i].observation.sample_time_ns(),
              truths[i].sample_time_ns());
  }
  EXPECT_EQ(observer.frames[0].delivery_ns, observer.frames[1].delivery_ns);
  const auto status =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(status.has_value());
  EXPECT_EQ(status->frames_captured_count(), 2u);
  EXPECT_EQ(status->frames_processed_count(), 2u);
  EXPECT_EQ(status->frames_dropped_count(), 0u);
}

TEST(TalosCameraNodeTest, LiveStampOlderThanFrameTimeoutPublishesInvalid) {
  auto device = std::make_shared<FakeCameraDevice>();
  LiveTestNode::device = device;
  auto sim = MakeSim(/*rasterize=*/false,
                     "device = \"fake\"\nframe_timeout_us = 10000000\n"
                     "latency_offset_us = 50000\n",
                     "period_us = 1000\n");
  auto& cam = sim.add<LiveTestNode>("front_left_camera");
  device->pixels = RenderView(cam.pipeline_config(), 2.7, 4.0, 0.08);

  // Advance clock beyond 10 s so 10.5 s-old timestamps are valid (> 0).
  sim.pause("front_left_camera", 11s);
  sim.step(11s);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));

  std::uint64_t processed = 0;
  auto emit_and_check = [&](std::int64_t stamp_ns) {
    device->Emit(stamp_ns, vision::TimestampKind::kExposure);
    EXPECT_TRUE(AdvanceLiveUntil(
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
    EXPECT_TRUE(obs.has_value());
    EXPECT_TRUE(st.has_value());
    return std::pair{obs.value_or(geometry::PoseObservation{}),
                     st.value_or(vision::VisionStatus{})};
  };

  // 1. Stale live timestamps raise alert_warning_stale_timestamps and count.
  const auto [obs1, st1] = emit_and_check(
      sim.now().nanos() - std::chrono::nanoseconds(10500ms).count());
  EXPECT_FALSE(obs1.valid());
  EXPECT_TRUE(st1.alert_warning_stale_timestamps());
  EXPECT_EQ(st1.stale_timestamp_count(), 1u);

  const auto [obs2, st2] = emit_and_check(
      sim.now().nanos() - std::chrono::nanoseconds(10500ms).count());
  EXPECT_FALSE(obs2.valid());
  EXPECT_TRUE(st2.alert_warning_stale_timestamps());
  EXPECT_EQ(st2.stale_timestamp_count(), 2u);

  // 2. A future timestamp is invalid and must NOT leave the stale alert
  // latched.
  const auto [obs_future, st_future] = emit_and_check(
      sim.now().nanos() + std::chrono::nanoseconds(200ms).count());
  EXPECT_FALSE(obs_future.valid());
  EXPECT_FALSE(st_future.alert_warning_stale_timestamps());
  EXPECT_EQ(st_future.stale_timestamp_count(), 2u);

  // 3. Re-trigger stale alert, then send an underflow timestamp (< 50 ms
  // latency_offset_us): must also clear alert_warning_stale_timestamps.
  const auto [obs3, st3] = emit_and_check(
      sim.now().nanos() - std::chrono::nanoseconds(10500ms).count());
  EXPECT_FALSE(obs3.valid());
  EXPECT_TRUE(st3.alert_warning_stale_timestamps());
  EXPECT_EQ(st3.stale_timestamp_count(), 3u);

  const auto [obs_underflow, st_underflow] = emit_and_check(10'000'000LL);
  EXPECT_FALSE(obs_underflow.valid());
  EXPECT_EQ(obs_underflow.sample_time_ns(), 0u);
  EXPECT_FALSE(st_underflow.alert_warning_stale_timestamps());
  EXPECT_EQ(st_underflow.stale_timestamp_count(), 3u);

  // 4. Fresh live timestamp recovers cleanly.
  const auto [obs_fresh, st_fresh] = emit_and_check(
      sim.now().nanos() - std::chrono::nanoseconds(10ms).count());
  EXPECT_TRUE(obs_fresh.valid());
  EXPECT_FALSE(st_fresh.alert_warning_stale_timestamps());
  EXPECT_EQ(st_fresh.stale_timestamp_count(), 3u);
}

TEST(TalosCameraNodeTest, AsyncV4L2StyleCameraConnectsCleanly) {
  // Part A: Async Start() returns true with IsConnected() == false; CameraNode
  // waits without tearing it down, connects asynchronously from a background
  // thread, reads controls_applied() once connected, and localizes frames.
  {
    auto dev = std::make_shared<AsyncV4L2FakeDevice>();
    AsyncV4L2TestNode::device = dev;
    auto sim =
        MakeSim(/*rasterize=*/false,
                "device = \"/dev/video0\"\nframe_timeout_us = 10000000\n",
                "period_us = 1000\n");
    auto& cam = sim.add<AsyncV4L2TestNode>("front_left_camera");
    dev->pixels = RenderView(cam.pipeline_config(), 2.7, 4.0, 0.08);

    // Step past several ticks while Start() is running but not yet connected.
    ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return dev->starts == 1; }));
    AdvanceLive(sim, cam, 50);
    EXPECT_EQ(dev->starts.load(), 1);
    EXPECT_EQ(dev->stops.load(), 0);
    const auto st_connecting =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(st_connecting.has_value());
    EXPECT_FALSE(st_connecting->healthy());
    EXPECT_EQ(st_connecting->reconnect_count(), 0u);
    EXPECT_EQ(st_connecting->stall_count(), 0u);

    // Background thread transitions IsConnected() -> true and notifies.
    dev->Trigger(AsyncV4L2FakeDevice::Action::kConnect);
    ASSERT_TRUE(dev->WaitConnected(true));
    ASSERT_TRUE(cam.WaitForLiveWorker(60s));
    AdvanceLive(sim, cam, 5);

    dev->Emit(sim.now().nanos() - 5'000'000LL,
              vision::TimestampKind::kExposure);
    ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
      const auto st =
          sim.latest<vision::VisionStatus>("/front_left_camera/status");
      return st && st->frames_processed_count() == 1;
    }));
    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(obs.has_value());
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(dev->starts.load(), 1);
    EXPECT_EQ(dev->stops.load(), 0);
    EXPECT_TRUE(st->healthy());
    EXPECT_TRUE(st->controls_applied());
    EXPECT_EQ(st->control_failure_count(), 0u);
    EXPECT_EQ(st->reconnect_count(), 0u);
    EXPECT_TRUE(obs->valid());
    EXPECT_NEAR(obs->pose().x_m(), 2.7, 0.05);
    EXPECT_NEAR(obs->pose().y_m(), 4.0, 0.05);
    EXPECT_NEAR(obs->pose().yaw_rad(), 0.08, 0.03);

    // Mid-stream disconnect triggers backoff and async reconnect.
    dev->Trigger(AsyncV4L2FakeDevice::Action::kDisconnect);
    ASSERT_TRUE(dev->WaitConnected(false));
    ASSERT_TRUE(
        AdvanceLiveUntil(sim, cam, [&] { return dev->starts == 2; }, 1000));
    dev->Trigger(AsyncV4L2FakeDevice::Action::kConnect);
    ASSERT_TRUE(dev->WaitConnected(true));
    ASSERT_TRUE(cam.WaitForLiveWorker(60s));
    AdvanceLive(sim, cam, 5);
    const auto st_reconn =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(st_reconn.has_value());
    EXPECT_EQ(st_reconn->reconnect_count(), 1u);
  }

  // Part B: Async open failure retries with backoff; next open connects with
  // control failure recorded asynchronously after IsConnected().
  {
    auto dev = std::make_shared<AsyncV4L2FakeDevice>();
    dev->apply_controls = false;
    AsyncV4L2TestNode::device = dev;
    auto sim =
        MakeSim(/*rasterize=*/false,
                "device = \"/dev/video0\"\nframe_timeout_us = 10000000\n",
                "period_us = 1000\n");
    auto& cam = sim.add<AsyncV4L2TestNode>("front_left_camera");
    dev->pixels = RenderView(cam.pipeline_config(), 2.7, 4.0, 0.08);

    ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return dev->starts == 1; }));
    dev->Trigger(AsyncV4L2FakeDevice::Action::kFailOpen);
    ASSERT_TRUE(
        AdvanceLiveUntil(sim, cam, [&] { return dev->starts == 2; }, 1000));
    dev->Trigger(AsyncV4L2FakeDevice::Action::kConnect);
    ASSERT_TRUE(dev->WaitConnected(true));
    ASSERT_TRUE(cam.WaitForLiveWorker(60s));
    AdvanceLive(sim, cam, 5);

    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(st.has_value());
    EXPECT_FALSE(st->controls_applied());
    EXPECT_EQ(st->control_failure_count(), 1u);
    // First open never connected, so first successful connection is not a
    // reconnect.
    EXPECT_EQ(st->reconnect_count(), 0u);
  }

  // Part C: Bounded connect timeout tears down an async Start() that hangs
  // without ever connecting.
  {
    auto dev = std::make_shared<AsyncV4L2FakeDevice>();
    AsyncV4L2TestNode::device = dev;
    auto sim = MakeSim(/*rasterize=*/false,
                       "device = \"/dev/video0\"\nframe_timeout_us = 500000\n",
                       "period_us = 50000\n");
    auto& cam = sim.add<AsyncV4L2TestNode>("front_left_camera");
    ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return dev->starts == 1; }));
    // Never signal kConnect; step past the 3 s connect timeout.
    for (int i = 0; i < 70 && dev->starts.load() < 2; ++i) {
      sim.step(50ms);
      ASSERT_TRUE(cam.WaitForLiveWorker(60s));
    }
    // One more tick publishes VisionStatus reflecting the worker's stall count.
    sim.step(50ms);
    ASSERT_TRUE(cam.WaitForLiveWorker(60s));
    EXPECT_GE(dev->stops.load(), 1);
    EXPECT_GE(dev->starts.load(), 2);
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(st.has_value());
    EXPECT_GE(st->stall_count(), 1u);
  }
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

  const auto sim_obs = run_with_layout("sim_field_tags.json", 3.0);
  EXPECT_TRUE(sim_obs.valid());
  EXPECT_NEAR(sim_obs.pose().x_m(), 3.0, 0.02);

  const auto shop_obs = run_with_layout("shop_tags.json", 1.0);
  EXPECT_TRUE(shop_obs.valid());
  EXPECT_NEAR(shop_obs.pose().x_m(), 1.0, 0.02);

  // Repo-root-relative path resolved from nested main_processor/configuration.
  std::filesystem::create_directories(tmp / "main_processor/vision/data");
  std::filesystem::create_directories(tmp / "main_processor/configuration");
  std::filesystem::copy_file(tmp / "shop_tags.json",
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

  // Explicit C++ FieldLayout injection bypasses field_layout_path cleanly.
  {
    LayoutInjectedNode::injected_layout =
        vision::MakeDefaultDemoFieldLayout(0.1651);
    auto sim = talos::testing::Sim::FromToml(
        "[robot]\nname = \"injected\"\nperiod_us = 10000\n"
        "command_timeout_us = 100000\nstatus_hz = 200.0\ncommissioned = false\n"
        "[subsystems.front_left_camera]\nnode = \"//:node\"\n"
        "[subsystems.front_left_camera.camera]\n"
        "id = 0\nfx = 820.0\nfy = 820.0\ncx = 640.0\ncy = 360.0\n"
        "x_m = 0.25\ny_m = 0.0\nz_m = 0.50\n"
        "roll_rad = 0.0\npitch_rad = -0.05\nyaw_rad = 0.0\n");
    auto& cam = sim.add<LayoutInjectedNode>("front_left_camera");
    EXPECT_EQ(cam.pipeline_config().layout.tags.size(), 6u);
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
  const auto layout = LoadTestLayout();
  const auto model = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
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
      ASSERT_GE(
          vision::RenderFieldTagsGray8(
              layout, model, extr,
              vision::MakeFieldRobotPose(poses[i][0], poses[i][1], poses[i][2]),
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
                static_cast<std::uint64_t>(start_ns + (pts[i] - pts[0])));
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
    vision::RenderFieldTagsGray8(layout, model, extr,
                                 vision::MakeFieldRobotPose(2.7, 4.0, 0.05),
                                 gray, opts);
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
    EXPECT_GT(obs->sample_time_ns(), 0u);
    EXPECT_LE(obs->sample_time_ns(),
              static_cast<std::uint64_t>(sim.now().nanos()));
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
  const auto calibrated = RenderView(cam.pipeline_config(), 2.7, 4.0, 0.08);

  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));
  AdvanceLive(sim, cam, 30);

  const auto st_open =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st_open.has_value());
  EXPECT_FALSE(st_open->controls_applied());
  EXPECT_EQ(st_open->control_failure_count(), 1u);

  const auto stamp = sim.now().nanos() - 10'000'000LL;
  device->Emit(stamp, vision::TimestampKind::kEndOfFrame, 1280, 720,
               calibrated);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    return st && st->frames_processed_count() == 1;
  }));
  const auto obs_eof =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(obs_eof.has_value());
  EXPECT_EQ(obs_eof->sample_time_ns(), static_cast<std::uint64_t>(stamp));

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

  device->allow_start = false;
  AdvanceLive(sim, cam, 60);
  auto st_stall = sim.latest<vision::VisionStatus>("/front_left_camera/status");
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

// Detection slower than the camera: frames delivered while the worker is busy
// replace each other, the worker then processes the newest, and every frame it
// never published is counted in frames_dropped_count.
TEST(TalosCameraNodeTest, SlowWorkerProcessesNewestLiveFrameAndCountsDrops) {
  auto device = std::make_shared<FakeCameraDevice>();
  LiveTestNode::device = device;
  auto sim = MakeSim(/*rasterize=*/false,
                     "device = \"fake\"\nwidth = 160\nheight = 120\n"
                     "cx = 80.0\ncy = 60.0\n"
                     "frame_timeout_us = 10000000\n",
                     "period_us = 1000\n");
  auto& camera = sim.add<LiveTestNode>("front_left_camera");
  // Declared after sim, so a failed assertion releases the worker before the
  // node joins it.
  struct Release {
    FakeCameraDevice& device;
    ~Release() { device.Hold(false); }
  } release{*device};
  ASSERT_TRUE(
      AdvanceLiveUntil(sim, camera, [&] { return device->starts == 1; }));
  AdvanceLive(sim, camera, 30);
  constexpr std::uint64_t kFrames = 8;
  const std::int64_t first = sim.now().nanos() - 20'000'000LL;
  device->Hold(true);
  for (std::uint64_t i = 0; i < kFrames; ++i) {
    device->Emit(first + static_cast<std::int64_t>(i) * 1'000'000LL,
                 vision::TimestampKind::kExposure);
    // The first frame wakes the worker, which then stays busy.
    if (i == 0) {
      ASSERT_TRUE(device->WaitBlocked());
    }
  }
  device->Hold(false);
  const auto newest =
      static_cast<std::uint64_t>(first) + (kFrames - 1) * 1'000'000ULL;
  ASSERT_TRUE(AdvanceLiveUntil(sim, camera, [&] {
    const auto observation =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    const auto status =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    return observation && observation->sample_time_ns() == newest && status &&
           status->frames_captured_count() == kFrames;
  }));
  const auto status =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(status.has_value());
  // At most the frame already in hand when the worker stalled, and the newest,
  // reach a result; the frames in between are counted, not silently lost.
  EXPECT_GE(status->frames_dropped_count(), kFrames - 2);
  EXPECT_LE(status->frames_processed_count(), 2u);
}

// A live camera's computed observation is published even when the next frame
// finishes before update() collects it: both go out in capture order with their
// own stamps. At a 1 ms period and 60 fps the queue holds three results; when
// more finish between two ticks, the oldest is dropped and counted and the
// newest kept.
// REQ-CONTRACT-27
TEST(TalosCameraNodeTest,
     LiveResultsFinishedBetweenTicksPublishInOrderOrDropOldest) {
  auto device = std::make_shared<FakeCameraDevice>();
  LiveTestNode::device = device;
  auto sim =
      MakeSim(/*rasterize=*/false,
              "device = \"fake\"\nwidth = 160\nheight = 120\n"
              "cx = 80.0\ncy = 60.0\n"
              "frame_timeout_us = 10000000\n",
              "period_us = 1000\n",
              "[subsystems.observer]\nnode = \"//:node\"\nperiod_us = 1000\n");
  auto& camera = sim.add<LiveTestNode>("front_left_camera");
  auto& observer = sim.add<CameraObserver>("observer");
  ASSERT_TRUE(
      AdvanceLiveUntil(sim, camera, [&] { return device->starts == 1; }));
  AdvanceLive(sim, camera, 30);
  // ceil(2 * 1 ms * 60 fps) + 2 slots.
  constexpr std::size_t kCapacity = 3;
  for (const std::size_t frames : {std::size_t{2}, kCapacity + 2}) {
    SCOPED_TRACE(frames);
    const auto before =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(before.has_value());
    observer.frames.clear();
    std::vector<std::uint64_t> stamps;
    for (std::size_t i = 0; i < frames; ++i) {
      stamps.push_back(static_cast<std::uint64_t>(sim.now().nanos()) -
                       10'000'000u + i * 1'000u);
      device->Emit(static_cast<std::int64_t>(stamps.back()),
                   vision::TimestampKind::kExposure);
      // Finished, and not collected: no tick runs between these frames.
      ASSERT_TRUE(camera.WaitForLiveWorker(60s));
    }
    AdvanceLive(sim, camera, 1);
    const auto kept = std::min(frames, kCapacity);
    ASSERT_EQ(observer.frames.size(), kept);
    for (std::size_t i = 0; i < kept; ++i) {
      EXPECT_EQ(observer.frames[i].observation.sample_time_ns(),
                stamps[frames - kept + i]);
    }
    const auto after =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(after.has_value());
    EXPECT_EQ(after->frames_captured_count() - before->frames_captured_count(),
              frames);
    EXPECT_EQ(
        after->frames_processed_count() - before->frames_processed_count(),
        kept);
    EXPECT_EQ(after->frames_dropped_count() - before->frames_dropped_count(),
              frames - kept);
  }
}

TEST(TalosCameraNodeTest, HardwareSafeDefaultsAndSchemaPrecedence) {
  const auto layout_path =
      std::filesystem::absolute(Runfile("TALOS_TEST_LAYOUT")).string();
  std::ostringstream minimal;
  minimal << "[robot]\nname = \"defaults_test\"\nperiod_us = 10000\n"
          << "command_timeout_us = 100000\nstatus_hz = 200.0\n"
          << "commissioned = false\n"
          << "[subsystems.front_left_camera]\nnode = \"//:node\"\n"
          << "field_layout_path = " << std::quoted(layout_path) << '\n'
          << "[subsystems.front_left_camera.camera]\n"
          << "id = 0\nfx = 820.0\nfy = 820.0\ncx = 640.0\ncy = 360.0\n"
          << "x_m = 0.25\ny_m = 0.0\nz_m = 0.50\n"
          << "roll_rad = 0.0\npitch_rad = 0.0\nyaw_rad = 0.0\n";
  auto sim = talos::testing::Sim::FromToml(minimal.str());
  auto& cam = sim.add<CameraNode>("front_left_camera");
  EXPECT_FALSE(cam.rasterize());
  EXPECT_DOUBLE_EQ(cam.capture_config().controls.exposure_ms, 0.0);
  EXPECT_TRUE(cam.capture_config().controls.auto_exposure);
  EXPECT_DOUBLE_EQ(cam.capture_config().controls.gain, 0.0);
  EXPECT_TRUE(cam.capture_config().controls.auto_gain);
  EXPECT_DOUBLE_EQ(cam.pipeline_config().min_yaw_std_rad, 0.035);
  EXPECT_DOUBLE_EQ(cam.pipeline_config().default_corner_sigma_px, 0.33);
  EXPECT_EQ(cam.pipeline_config().detector.cpu_threads, 1);
  EXPECT_DOUBLE_EQ(cam.pipeline_config().detector.min_decision_margin, 30.0);
  EXPECT_EQ(cam.pipeline_config().detector.backend, "auto");

  // Schema precedence: camera.* overrides mount.*, detector.backend overrides
  // top-level backend.
  std::ostringstream prec;
  prec << "[robot]\nname = \"prec_test\"\nperiod_us = 10000\n"
       << "command_timeout_us = 100000\nstatus_hz = 200.0\n"
       << "commissioned = false\n"
       << "[subsystems.front_left_camera]\nnode = \"//:node\"\n"
       << "field_layout_path = " << std::quoted(layout_path) << '\n'
       << "backend = \"auto\"\n"
       << "[subsystems.front_left_camera.detector]\nbackend = \"cpu\"\n"
       << "[subsystems.front_left_camera.camera]\n"
       << "id = 0\nfx = 820.0\nfy = 820.0\ncx = 640.0\ncy = 360.0\n"
       << "x_m = 0.25\ny_m = 0.0\nz_m = 0.50\n"
       << "roll_rad = 0.0\npitch_rad = 0.0\nyaw_rad = 0.0\n"
       << "[subsystems.front_left_camera.mount]\n"
       << "x_m = 9.0\ny_m = 9.0\nz_m = 9.0\n"
       << "roll_rad = 1.0\npitch_rad = 1.0\nyaw_rad = 1.0\n";
  auto prec_sim = talos::testing::Sim::FromToml(prec.str());
  auto& prec_cam = prec_sim.add<CameraNode>("front_left_camera");
  EXPECT_EQ(prec_cam.pipeline_config().detector.backend, "cpu");
  ASSERT_TRUE(prec_cam.pipeline_config().extrinsics.has_value());
  EXPECT_DOUBLE_EQ(prec_cam.pipeline_config().extrinsics->x_m, 0.25);
  EXPECT_DOUBLE_EQ(prec_cam.pipeline_config().extrinsics->z_m, 0.50);
}

// Node test matrix: neither direct-projection update() nor live worker drain in
// update() may allocate once warmed, and both must process real frames during
// the probed window.
// REQ-RT-06
TEST(TalosCameraNodeTest, UpdateDoesNotAllocate) {
  if (const auto why = talos::testing::AllocationProbe::Unsupported();
      !why.empty()) {
    GTEST_SKIP() << why;
  }

  // 1. Direct projection sim update() allocates nothing and processes frames
  //    both on 2D /sim/state and with 6-DoF /sim/state/chassis +
  //    /sim/state/vision occlusion active.
  {
    auto sim =
        MakeSim(/*rasterize=*/false, "fps = 60\n", "period_us = 10000\n");
    sim.add<CameraNode>("front_left_camera");
    for (int i = 0; i < 10; ++i) {
      const auto now_ns = static_cast<std::uint64_t>(sim.now().nanos());
      sim.publish(sim::topics::kState, Truth(sim));
      sim.publish(sim::topics::kChassis,
                  MakeChassisPose(now_ns, 2.7, 4.0, 0.05, 0.03, 0.04, 0.08));
      sim.publish(sim::topics::kVision,
                  MakeVisionVisibility(now_ns, {{"front_left_camera",
                                                 (1ULL << 0) | (1ULL << 2)}}));
      sim.step(10ms);
    }
    const auto before =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(before.has_value());

    talos::testing::AllocationProbe probe;
    std::uint64_t allocations = 0;
    for (int i = 0; i < 6; ++i) {
      const auto now_ns = static_cast<std::uint64_t>(sim.now().nanos());
      const auto truth = Truth(sim);
      const auto chassis =
          MakeChassisPose(now_ns, 2.7, 4.0, 0.05, 0.03, 0.04, 0.08);
      const auto vis = MakeVisionVisibility(
          now_ns, {{"front_left_camera", (1ULL << 0) | (1ULL << 2)}});
      probe.start();
      sim.publish(sim::topics::kState, truth);
      sim.publish(sim::topics::kChassis, chassis);
      sim.publish(sim::topics::kVision, vis);
      sim.step(10ms);
      allocations += probe.stop();
    }
    EXPECT_EQ(allocations, 0u) << probe.sites();
    const auto after =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    ASSERT_TRUE(after.has_value());
    ASSERT_TRUE(obs.has_value());
    EXPECT_GT(after->frames_processed_count(),
              before->frames_processed_count());
    EXPECT_TRUE(obs->valid());
    EXPECT_EQ(obs->tag_count(), 2u);
  }

  // 2. Live worker update() allocates nothing while draining a real frame.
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
    const auto before =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(before.has_value());
    device->Emit(sim.now().nanos() - 10'000'000LL,
                 vision::TimestampKind::kDelivery);
    talos::testing::AllocationProbe probe;
    probe.start();
    AdvanceLive(sim, cam, 10);
    EXPECT_EQ(probe.stop(), 0u) << probe.sites();
    const auto after =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(after.has_value());
    EXPECT_EQ(after->frames_processed_count(),
              before->frames_processed_count() + 1);
  }
}

// Node test matrix: missing required calibration/mount/layout fields, missing
// field-dimensions, unsupported recording.enabled = true, and out-of-range
// parameters all refuse construction naming the key.
// REQ-CONTRACT-18
TEST(TalosCameraNodeTest, BadParameterFailsConstruction) {
  // 1. Out-of-range / invalid overrides on valid base config.
  struct Row {
    const char* section;
    const char* key;
    const char* value;
  };
  const std::vector<Row> rows = {
      {".camera", "latency_offset_us", "-1.0"},
      {".camera", "latency_offset_us", "500001.0"},
      {".camera", "latency_offset_us", "1000000.0"},
      {".camera", "sim_timestamp_lag_us", "nan"},
      {".camera", "sim_timestamp_lag_us", "1000000.0"},
      {".camera", "sim_mount_error_x_m", "nan"},
      {".camera", "sim_mount_error_yaw_rad", "inf"},
      {".camera", "frame_timeout_us", "0.0"},
      {".camera", "fps", "12800.0"},
      {".camera", "max_range_m", "0.0"},
      {".camera", "fx", "0.0"},
      {".camera", "fy", "-1.0"},
      {".camera", "cx", "-1.0"},
      {".camera", "cx", "1280.0"},
      {".camera", "cy", "0.0"},
      {".camera", "cy", "720.0"},
      {".camera", "x_m", "nan"},
      {".mount", "yaw_rad", "inf"},
      {"", "pixel_std_px", "0.0"},
      {"", "backend", "\"invalid\""},
      {".detector", "backend", "\"invalid\""},
      {".detector", "decimate", "0.5"},
      {".detector", "hamming_threshold", "3"},
      {"", "recording.enabled", "true"},
      {"", "recording.max_bytes", "-1"},
      {"", "recording.sample_hz", "-1.0"},
      {"", "recording.rejected_hz", "nan"},
  };

  for (const auto& row : rows) {
    SCOPED_TRACE(std::string(row.section) + " " + row.key + " = " + row.value);
    std::ostringstream text;
    text << "include = "
         << std::quoted(std::filesystem::absolute(Runfile("TALOS_TEST_CONFIG"))
                            .string())
         << "\n[subsystems.front_left_camera" << row.section << "]\n"
         << row.key << " = " << row.value << '\n';
    auto sim = talos::testing::Sim::FromToml(text.str());
    try {
      sim.add<CameraNode>("front_left_camera");
      ADD_FAILURE() << "constructed despite invalid parameter";
    } catch (const std::invalid_argument& err) {
      const std::string key{row.key};
      const std::string leaf = key.substr(key.rfind('.') + 1);
      EXPECT_NE(std::string(err.what()).find(leaf), std::string::npos)
          << err.what();
    }
  }

  // 2. Missing required keys fail closed (no silent uncalibrated defaults).
  const auto layout_path =
      std::filesystem::absolute(Runfile("TALOS_TEST_LAYOUT")).string();
  auto make_minimal_omitting = [&](std::string_view omit_key) {
    std::ostringstream t;
    t << "[robot]\nname = \"req_test\"\nperiod_us = 10000\n"
      << "command_timeout_us = 100000\nstatus_hz = 200.0\n"
      << "commissioned = false\n"
      << "[subsystems.front_left_camera]\nnode = \"//:node\"\n";
    if (omit_key != "field_layout_path") {
      t << "field_layout_path = " << std::quoted(layout_path) << '\n';
    }
    t << "[subsystems.front_left_camera.camera]\n";
    for (const auto& [k, v] : {
             std::pair{"id", "0"},
             std::pair{"fx", "820.0"},
             std::pair{"fy", "820.0"},
             std::pair{"cx", "640.0"},
             std::pair{"cy", "360.0"},
             std::pair{"x_m", "0.25"},
             std::pair{"y_m", "0.0"},
             std::pair{"z_m", "0.50"},
             std::pair{"roll_rad", "0.0"},
             std::pair{"pitch_rad", "0.0"},
             std::pair{"yaw_rad", "0.0"},
         }) {
      if (omit_key != k) t << k << " = " << v << '\n';
    }
    return t.str();
  };

  for (const std::string_view required_key :
       {"field_layout_path", "id", "fx", "fy", "cx", "cy", "x_m", "y_m", "z_m",
        "roll_rad", "pitch_rad", "yaw_rad"}) {
    SCOPED_TRACE(std::string("missing ") + std::string(required_key));
    auto sim =
        talos::testing::Sim::FromToml(make_minimal_omitting(required_key));
    try {
      sim.add<CameraNode>("front_left_camera");
      ADD_FAILURE() << "constructed despite missing " << required_key;
    } catch (const std::invalid_argument& err) {
      EXPECT_NE(std::string(err.what()).find(required_key), std::string::npos)
          << err.what();
    }
  }

  // 3. Layout JSON omitting field-dimensions or with non-positive length/width
  // must fail closed rather than silently inheriting 16.541 x 8.069.
  const auto tmp = MakeTempDir("bad_layout");
  const std::vector<std::pair<std::string, std::string>> bad_layouts = {
      {"missing_dims.json",
       R"({"field-tags":[{"ID":1,"pose":{"translation":{"x":6,"y":4,"z":0.9},"rotation":{"quaternion":{"W":0,"X":0,"Y":0,"Z":1}}}}]})"},
      {"missing_width.json",
       R"({"field-dimensions":{"length":16.541},"field-tags":[{"ID":1,"pose":{"translation":{"x":6,"y":4,"z":0.9},"rotation":{"quaternion":{"W":0,"X":0,"Y":0,"Z":1}}}}]})"},
      {"zero_length.json",
       R"({"field-dimensions":{"length":0.0,"width":8.069},"field-tags":[{"ID":1,"pose":{"translation":{"x":6,"y":4,"z":0.9},"rotation":{"quaternion":{"W":0,"X":0,"Y":0,"Z":1}}}}]})"},
      {"neg_width.json",
       R"({"field-dimensions":{"length":16.541,"width":-1.0},"field-tags":[{"ID":1,"pose":{"translation":{"x":6,"y":4,"z":0.9},"rotation":{"quaternion":{"W":0,"X":0,"Y":0,"Z":1}}}}]})"},
  };
  for (const auto& [fname, body] : bad_layouts) {
    SCOPED_TRACE(fname);
    const auto p = tmp / fname;
    std::ofstream(p) << body;
    std::ostringstream text;
    text << "include = "
         << std::quoted(std::filesystem::absolute(Runfile("TALOS_TEST_CONFIG"))
                            .string())
         << "\n[subsystems.front_left_camera]\n"
         << "field_layout_path = " << std::quoted(p.string()) << '\n';
    auto sim = talos::testing::Sim::FromToml(text.str());
    try {
      sim.add<CameraNode>("front_left_camera");
      ADD_FAILURE() << "constructed despite bad layout " << fname;
    } catch (const std::invalid_argument& err) {
      EXPECT_NE(std::string(err.what()).find("field-dimensions"),
                std::string::npos)
          << err.what();
    }
  }
  std::filesystem::remove_all(tmp);
}

// REQ-DEV-54: /sim/state/vision occlusion bitmask drops cleared tag bits and
// restores set bits across both SimulateDirect and SimulateRaster, falling back
// to unobstructed visibility when /sim/state/vision is absent or stale.
TEST(TalosCameraNodeTest,
     VisionVisibilityMaskOccludesAndRestoresInDirectAndRaster) {
  for (bool rasterize : {false, true}) {
    SCOPED_TRACE(rasterize ? "rasterize=true" : "rasterize=false");
    auto sim = MakeSim(rasterize, "pitch_rad = 0.0\n", "period_us = 10000\n");
    auto& cam = sim.add<CameraNode>("front_left_camera");

    auto capture_once = [&](std::optional<sim::VisionVisibility> vis_msg)
        -> std::pair<geometry::PoseObservation, vision::VisionStatus> {
      // Advance past one 60 fps frame interval (20 ms > 16.67 ms) so the next
      // truth timestamp triggers a fresh capture.
      sim.step(20ms);
      const auto stamp_ns = static_cast<std::uint64_t>(sim.now().nanos());
      const geometry::OdometrySample truth{stamp_ns,
                                           geometry::Pose2d{2.7, 4.0, 0.0},
                                           geometry::Twist2d{0.0, 0.0, 0.0}};
      if (vis_msg.has_value()) {
        vis_msg->mutate_sample_time_ns(stamp_ns);
        sim.publish(sim::topics::kVision, *vis_msg);
      }
      sim.publish(sim::topics::kState, truth);
      sim.step(10ms);
      if (rasterize) {
        EXPECT_TRUE(AdvanceSimUntil(sim, cam, truth,
                                    [&] { return Observed(sim, stamp_ns); }));
      }
      const auto obs =
          sim.latest<geometry::PoseObservation>("/front_left_camera/state");
      const auto st =
          sim.latest<vision::VisionStatus>("/front_left_camera/status");
      EXPECT_TRUE(obs.has_value());
      EXPECT_TRUE(st.has_value());
      return {obs.value_or(geometry::PoseObservation{}),
              st.value_or(vision::VisionStatus{})};
    };

    // 1. Absent /sim/state/vision: analytic fallback sees all 3 front tags.
    const auto [obs_all, st_all] = capture_once(std::nullopt);
    ASSERT_TRUE(obs_all.valid());
    EXPECT_EQ(obs_all.tag_count(), 3u);
    EXPECT_EQ(st_all.visible_tag_count(), 3u);

    // 2. Clear tag 2 bit (keep tags 1 and 3): drops tag 2.
    const auto [obs_two, st_two] = capture_once(MakeVisionVisibility(
        0, {{"front_left_camera", (1ULL << 0) | (1ULL << 2)}}));
    ASSERT_TRUE(obs_two.valid());
    EXPECT_EQ(obs_two.tag_count(), 2u);
    EXPECT_EQ(st_two.visible_tag_count(), 2u);
    EXPECT_NEAR(obs_two.pose().x_m(), 2.7, 0.05);
    EXPECT_NEAR(obs_two.pose().y_m(), 4.0, 0.05);

    // 3. Zero mask: all tags occluded, healthy but invalid observation.
    const auto [obs_zero, st_zero] =
        capture_once(MakeVisionVisibility(0, {{"front_left_camera", 0ULL}}));
    EXPECT_FALSE(obs_zero.valid());
    EXPECT_EQ(obs_zero.tag_count(), 0u);
    EXPECT_EQ(st_zero.visible_tag_count(), 0u);
    EXPECT_EQ(st_zero.range_rejected_count(), 0u);
    EXPECT_TRUE(st_zero.healthy());

    // 4. Restore all 3 bits: recovers all 3 tags.
    const auto [obs_restored, st_restored] = capture_once(MakeVisionVisibility(
        0, {{"front_left_camera", (1ULL << 0) | (1ULL << 1) | (1ULL << 2)}}));
    ASSERT_TRUE(obs_restored.valid());
    EXPECT_EQ(obs_restored.tag_count(), 3u);
    EXPECT_EQ(st_restored.visible_tag_count(), 3u);

    // 5. Occlude all tags, then let /sim/state/vision go stale past
    //    command_timeout_us (100 ms) while /sim/state stays fresh: falls back
    //    cleanly to unobstructed visibility.
    const auto [obs_occ, st_occ] =
        capture_once(MakeVisionVisibility(0, {{"front_left_camera", 0ULL}}));
    EXPECT_FALSE(obs_occ.valid());
    EXPECT_EQ(st_occ.visible_tag_count(), 0u);

    for (int i = 0; i < 6; ++i) {
      sim.step(20ms);
      sim.publish(sim::topics::kState, Truth(sim, {2.7, 4.0, 0.0}));
    }
    const auto [obs_fallback, st_fallback] = capture_once(std::nullopt);
    ASSERT_TRUE(obs_fallback.valid());
    EXPECT_EQ(obs_fallback.tag_count(), 3u);
    EXPECT_EQ(st_fallback.visible_tag_count(), 3u);
  }
}

// REQ-DEV-54: /sim/state/vision entries are matched strictly by FNV-1a(node
// name); another camera's occlusion mask never affects this camera, and an
// out-of-bounds camera_count clamps safely without affecting unlisted cameras.
TEST(TalosCameraNodeTest, VisionVisibilityIsolatesCamerasByFnv1aNodeName) {
  for (bool rasterize : {false, true}) {
    SCOPED_TRACE(rasterize ? "rasterize=true" : "rasterize=false");
    auto sim = MakeSim(rasterize, "pitch_rad = 0.0\n", "period_us = 10000\n");
    auto& cam = sim.add<CameraNode>("front_left_camera");

    auto run_mask = [&](sim::VisionVisibility vis_msg) {
      sim.step(20ms);
      const auto stamp_ns = static_cast<std::uint64_t>(sim.now().nanos());
      const geometry::OdometrySample truth{stamp_ns,
                                           geometry::Pose2d{2.7, 4.0, 0.0},
                                           geometry::Twist2d{0.0, 0.0, 0.0}};
      vis_msg.mutate_sample_time_ns(stamp_ns);
      sim.publish(sim::topics::kVision, vis_msg);
      sim.publish(sim::topics::kState, truth);
      sim.step(10ms);
      if (rasterize) {
        EXPECT_TRUE(AdvanceSimUntil(sim, cam, truth,
                                    [&] { return Observed(sim, stamp_ns); }));
      }
      const auto obs =
          sim.latest<geometry::PoseObservation>("/front_left_camera/state");
      EXPECT_TRUE(obs.has_value());
      return obs.value_or(geometry::PoseObservation{});
    };

    // 1. Only front_right_camera is occluded (mask = 0); front_left_camera is
    //    unlisted and must continue seeing all 3 tags.
    const auto other_only =
        run_mask(MakeVisionVisibility(0, {{"front_right_camera", 0ULL}}));
    ASSERT_TRUE(other_only.valid());
    EXPECT_EQ(other_only.tag_count(), 3u);

    // 2. Both cameras listed (other at index 0 with mask=0, self at index 1
    //    with tags 1 & 2): front_left_camera uses index 1 (2 tags).
    const auto both_listed = run_mask(MakeVisionVisibility(
        0, {{"front_right_camera", 0ULL},
            {"front_left_camera", (1ULL << 0) | (1ULL << 1)}}));
    ASSERT_TRUE(both_listed.valid());
    EXPECT_EQ(both_listed.tag_count(), 2u);

    // 3. Corrupt camera_count > 8 with self absent clamps to array capacity
    //    and falls back safely to unobstructed (3 tags).
    const auto clamped =
        run_mask(MakeVisionVisibility(0, {{"front_right_camera", 0ULL}}, 99u));
    ASSERT_TRUE(clamped.valid());
    EXPECT_EQ(clamped.tag_count(), 3u);
  }
}

class RecordingDetectorBackend final : public vision::DetectorBackend {
 public:
  RecordingDetectorBackend() {
    vision::DetectorSettings settings;
    settings.backend = "cpu";
    settings.cpu_threads = 1;
    settings.quad_decimate = 1.0f;
    cpu_ = vision::CreateCpuAprilTagBackend(settings);
  }
  std::string name() const override { return "recording-cpu"; }
  bool is_gpu() const override { return false; }
  vision::BackendDetectionOutput Detect(
      const std::uint8_t* gray, std::uint32_t width, std::uint32_t height,
      std::uint32_t stride, const gpu_apriltags::CameraModel& camera) override {
    auto out = cpu_->Detect(gray, width, height, stride, camera);
    std::lock_guard lock(mutex_);
    last_tags_ = out.tags;
    return out;
  }
  void UpdateSettings(const vision::DetectorSettings& settings) override {
    if (cpu_) cpu_->UpdateSettings(settings);
  }
  std::vector<vision::TagDetection> last_tags() const {
    std::lock_guard lock(mutex_);
    return last_tags_;
  }

 private:
  std::shared_ptr<vision::DetectorBackend> cpu_;
  mutable std::mutex mutex_;
  std::vector<vision::TagDetection> last_tags_;
};

struct RecordingSimNode : CameraNode {
  inline static std::shared_ptr<RecordingDetectorBackend> backend;
  explicit RecordingSimNode(talos::Node& node)
      : CameraNode(node, std::nullopt, {}, backend) {}
};

// REQ-DEV-54: 6-DoF /sim/state/chassis shifts tag projections under pitch,
// roll, and z while recovering true robot pose, drops tags when tilted out of
// FOV, and falls back cleanly to 2D /sim/state once /sim/state/chassis goes
// stale.
TEST(TalosCameraNodeTest, SixDofChassisPoseTiltsViewAndFallsBackWhenStale) {
  auto find_center =
      [](const std::vector<vision::TagDetection>& tags,
         std::int32_t id) -> std::optional<std::array<double, 2>> {
    for (const auto& t : tags) {
      if (t.tag_id == id) return t.center_px;
    }
    return std::nullopt;
  };

  for (bool rasterize : {false, true}) {
    SCOPED_TRACE(rasterize ? "rasterize=true" : "rasterize=false");
    auto recorder = std::make_shared<RecordingDetectorBackend>();
    RecordingSimNode::backend = recorder;
    auto sim = MakeSim(rasterize, "pitch_rad = 0.0\n", "period_us = 10000\n");
    CameraNode& cam = rasterize
                          ? static_cast<CameraNode&>(
                                sim.add<RecordingSimNode>("front_left_camera"))
                          : sim.add<CameraNode>("front_left_camera");

    auto step_pose = [&](std::optional<sim::ChassisPose> chassis,
                         geometry::Pose2d odom_pose = {2.7, 4.0, 0.0})
        -> std::pair<geometry::PoseObservation, vision::VisionStatus> {
      sim.step(20ms);
      const auto stamp_ns = static_cast<std::uint64_t>(sim.now().nanos());
      const geometry::OdometrySample truth{stamp_ns, odom_pose,
                                           geometry::Twist2d{0.0, 0.0, 0.0}};
      if (chassis.has_value()) {
        chassis->mutate_sample_time_ns(stamp_ns);
        sim.publish(sim::topics::kChassis, *chassis);
      }
      sim.publish(sim::topics::kState, truth);
      sim.step(10ms);
      if (rasterize) {
        for (int i = 0; i < 1000 && !Observed(sim, stamp_ns); ++i) {
          if (chassis.has_value()) {
            sim.publish(sim::topics::kChassis, *chassis);
          }
          sim.publish(sim::topics::kState, truth);
          sim.step(1ms);
          EXPECT_TRUE(cam.WaitForSimWorker(60s));
        }
        EXPECT_TRUE(Observed(sim, stamp_ns));
      }
      const auto obs =
          sim.latest<geometry::PoseObservation>("/front_left_camera/state");
      const auto st =
          sim.latest<vision::VisionStatus>("/front_left_camera/status");
      EXPECT_TRUE(obs.has_value());
      EXPECT_TRUE(st.has_value());
      return {obs.value_or(geometry::PoseObservation{}),
              st.value_or(vision::VisionStatus{})};
    };

    // 1. Flat baseline via 2D /sim/state only.
    const auto [obs_flat, st_flat] = step_pose(std::nullopt);
    ASSERT_TRUE(obs_flat.valid());
    EXPECT_EQ(obs_flat.tag_count(), 3u);
    EXPECT_NEAR(obs_flat.pose().x_m(), 2.7, 0.04);
    EXPECT_NEAR(obs_flat.pose().y_m(), 4.0, 0.04);
    EXPECT_NEAR(obs_flat.pose().yaw_rad(), 0.0, 0.02);
    const auto flat_tags = recorder->last_tags();

    // 2. Non-zero 6-DoF chassis pose (z = +0.12 m, roll = +0.08 rad,
    //    pitch = +0.12 rad): tag projections shift substantially, yet the
    //    true robot pose is still recovered accurately.
    const auto [obs_tilted, st_tilted] =
        step_pose(MakeChassisPose(0, 2.7, 4.0, 0.12, 0.08, 0.12, 0.0));
    ASSERT_TRUE(obs_tilted.valid());
    EXPECT_EQ(obs_tilted.tag_count(), 3u);
    EXPECT_NEAR(obs_tilted.pose().x_m(), 2.7, 0.05);
    EXPECT_NEAR(obs_tilted.pose().y_m(), 4.0, 0.05);
    EXPECT_NEAR(obs_tilted.pose().yaw_rad(), 0.0, 0.03);
    if (rasterize) {
      const auto tilted_tags = recorder->last_tags();
      const auto flat_t1 = find_center(flat_tags, 1);
      const auto flat_t2 = find_center(flat_tags, 2);
      const auto flat_t3 = find_center(flat_tags, 3);
      const auto tilt_t1 = find_center(tilted_tags, 1);
      const auto tilt_t2 = find_center(tilted_tags, 2);
      const auto tilt_t3 = find_center(tilted_tags, 3);
      ASSERT_TRUE(flat_t1 && flat_t2 && flat_t3 && tilt_t1 && tilt_t2 &&
                  tilt_t3);
      // Pitching nose down (+0.12 rad) moves tag 2 higher in the image (smaller
      // v) by ~98 px, offset partially by z=+0.12 m (~32 px) -> net shift < -40
      // px.
      EXPECT_LT((*tilt_t2)[1] - (*flat_t2)[1], -40.0);
      // Positive roll (+0.08 rad about +X) tilts the camera horizon, producing
      // opposite vertical shifts on left tag 3 (y=5.5) vs right tag 1 (y=2.5).
      EXPECT_NEAR((*flat_t3)[1] - (*flat_t1)[1], 0.0, 2.0);
      EXPECT_GT(std::abs((*tilt_t3)[1] - (*tilt_t1)[1]), 40.0);
    }

    // 3. Steep nose-down pitch (+0.55 rad) on /sim/state/chassis while flat
    //    /sim/state stays at (2.7, 4.0, 0.0): camera aims below the wall tags,
    //    so both Direct and Raster see 0 tags and publish invalid.
    const auto [obs_floor, st_floor] =
        step_pose(MakeChassisPose(0, 2.7, 4.0, 0.0, 0.0, 0.55, 0.0));
    EXPECT_FALSE(obs_floor.valid());
    EXPECT_EQ(obs_floor.tag_count(), 0u);
    EXPECT_EQ(st_floor.visible_tag_count(), 0u);
    EXPECT_TRUE(st_floor.healthy());

    // 4. Stop publishing /sim/state/chassis and advance past command_timeout_us
    //    (100 ms) while /sim/state stays fresh: falls back cleanly to 2D
    //    /sim/state and recovers all 3 tags.
    for (int i = 0; i < 6; ++i) {
      sim.step(20ms);
      sim.publish(sim::topics::kState, Truth(sim, {2.7, 4.0, 0.0}));
    }
    const auto [obs_fallback, st_fallback] = step_pose(std::nullopt);
    ASSERT_TRUE(obs_fallback.valid());
    EXPECT_EQ(obs_fallback.tag_count(), 3u);
    EXPECT_EQ(st_fallback.visible_tag_count(), 3u);
    EXPECT_NEAR(obs_fallback.pose().x_m(), 2.7, 0.04);
    EXPECT_NEAR(obs_fallback.pose().y_m(), 4.0, 0.04);

    // 5. Non-finite /sim/state/chassis (NaN pitch) while /sim/state is fresh:
    //    IsFiniteChassis rejects the poisoned 6-DoF sample and falls back to 2D
    //    /sim/state without invalidating localization.
    const auto [obs_nan, st_nan] = step_pose(MakeChassisPose(
        0, 2.7, 4.0, 0.0, 0.0, std::numeric_limits<double>::quiet_NaN(), 0.0));
    ASSERT_TRUE(obs_nan.valid());
    EXPECT_EQ(obs_nan.tag_count(), 3u);
    EXPECT_NEAR(obs_nan.pose().x_m(), 2.7, 0.04);
    EXPECT_NEAR(obs_nan.pose().y_m(), 4.0, 0.04);
  }
}

TEST(TalosCameraNodeTest,
     VisionVisibilityMaskHandlesBoundaryTagIds0And64And65) {
  // REQ-DEV-54: Tag ID 64 maps to bit 63 (1ULL << 63); IDs 0 and 65 are
  // excluded whenever a visibility mask is active (both Direct and Raster).
  const auto dir = MakeTempDir("boundary_tags");
  const auto layout_path = dir / "boundary_tags.json";
  {
    std::ofstream out(layout_path);
    ASSERT_TRUE(out.is_open());
    out << R"({
      "field": {"length": 16.541, "width": 8.069},
      "tags": [
        {"ID": 0, "pose": {"translation": {"x": 6.0, "y": 3.2, "z": 1.0}, "rotation": {"quaternion": {"W": 0.0, "X": 0.0, "Y": 0.0, "Z": 1.0}}}},
        {"ID": 64, "pose": {"translation": {"x": 6.0, "y": 4.0, "z": 1.0}, "rotation": {"quaternion": {"W": 0.0, "X": 0.0, "Y": 0.0, "Z": 1.0}}}},
        {"ID": 65, "pose": {"translation": {"x": 6.0, "y": 4.8, "z": 1.0}, "rotation": {"quaternion": {"W": 0.0, "X": 0.0, "Y": 0.0, "Z": 1.0}}}}
      ]
    })";
  }

  for (bool rasterize : {false, true}) {
    SCOPED_TRACE(rasterize ? "rasterize=true" : "rasterize=false");
    std::ostringstream node_ov;
    node_ov << "field_layout_path = " << std::quoted(layout_path.string())
            << '\n';
    auto sim = MakeSim(rasterize, "pitch_rad = 0.0\n",
                       "period_us = 10000\n" + node_ov.str());
    auto& cam = sim.add<CameraNode>("front_left_camera");

    auto run_mask = [&](std::uint64_t mask) {
      sim.step(20ms);
      const auto stamp_ns = static_cast<std::uint64_t>(sim.now().nanos());
      const geometry::OdometrySample truth{
          stamp_ns, {2.7, 4.0, 0.0}, geometry::Twist2d{0.0, 0.0, 0.0}};
      const auto vis =
          MakeVisionVisibility(stamp_ns, {{"front_left_camera", mask}}, 3u);
      sim.publish(sim::topics::kVision, vis);
      sim.publish(sim::topics::kState, truth);
      sim.step(10ms);
      if (rasterize) {
        for (int i = 0; i < 100 && !Observed(sim, stamp_ns); ++i) {
          sim.publish(sim::topics::kVision, vis);
          sim.publish(sim::topics::kState, truth);
          sim.step(1ms);
          EXPECT_TRUE(cam.WaitForSimWorker(60s));
        }
        EXPECT_TRUE(Observed(sim, stamp_ns));
      }
      return sim.latest<geometry::PoseObservation>("/front_left_camera/state")
          .value_or(geometry::PoseObservation{});
    };

    // Only bit 63 set -> tag 64 visible, IDs 0 and 65 excluded.
    const auto obs_64 = run_mask(1ULL << 63);
    EXPECT_TRUE(obs_64.valid());
    EXPECT_EQ(obs_64.tag_count(), 1u);

    // All bits except bit 63 set -> none of {0, 64, 65} are visible.
    const auto obs_none = run_mask(~(1ULL << 63));
    EXPECT_FALSE(obs_none.valid());
    EXPECT_EQ(obs_none.tag_count(), 0u);
  }
}

TEST(TalosCameraNodeTest, RasterSimUpdateDoesNotAllocate) {
  // REQ-RT-06, REQ-DEV-54: rasterize=true update() stays allocation-free on
  // the real-time tick thread when /sim/state/chassis and /sim/state/vision
  // are active.
  if (const auto why = talos::testing::AllocationProbe::Unsupported();
      !why.empty()) {
    GTEST_SKIP() << why;
  }
  auto sim = MakeSim(/*rasterize=*/true, "fps = 60\n", "period_us = 10000\n");
  auto& cam = sim.add<CameraNode>("front_left_camera");
  for (int i = 0; i < 5; ++i) {
    const auto now_ns = static_cast<std::uint64_t>(sim.now().nanos());
    sim.publish(sim::topics::kChassis,
                MakeChassisPose(now_ns, 2.7, 4.0, 0.05, 0.02, 0.03, 0.0));
    sim.publish(sim::topics::kVision,
                MakeVisionVisibility(now_ns, {{"front_left_camera", 0x7ULL}}));
    sim.publish(sim::topics::kState, Truth(sim, {2.7, 4.0, 0.0}));
    sim.step(10ms);
    EXPECT_TRUE(cam.WaitForSimWorker(60s));
  }
  talos::testing::AllocationProbe probe;
  std::uint64_t allocations = 0;
  for (int i = 0; i < 4; ++i) {
    const auto now_ns = static_cast<std::uint64_t>(sim.now().nanos());
    const auto chassis =
        MakeChassisPose(now_ns, 2.7, 4.0, 0.05, 0.02, 0.03, 0.0);
    const auto vis =
        MakeVisionVisibility(now_ns, {{"front_left_camera", 0x7ULL}});
    const auto truth = Truth(sim, {2.7, 4.0, 0.0});
    probe.start();
    sim.publish(sim::topics::kChassis, chassis);
    sim.publish(sim::topics::kVision, vis);
    sim.publish(sim::topics::kState, truth);
    sim.step(10ms);
    allocations += probe.stop();
    EXPECT_TRUE(cam.WaitForSimWorker(60s));
  }
  EXPECT_EQ(allocations, 0u) << probe.sites();
}

TEST(TalosCameraNodeTest, TimestampOwnershipPreventsDoubleSubtraction) {
  auto device = std::make_shared<FakeCameraDevice>();
  LiveTestNode::device = device;
  auto sim = MakeSim(/*rasterize=*/false,
                     "device = \"fake\"\n"
                     "exposure_ms = 6.0\n"
                     "auto_exposure = false\n"
                     "latency_offset_us = 1000\n"
                     "frame_timeout_us = 10000000\n",
                     "period_us = 1000\n");
  auto& cam = sim.add<LiveTestNode>("front_left_camera");
  EXPECT_TRUE(cam.pipeline_config().correct_capture_midpoint);
  device->pixels = RenderView(cam.pipeline_config(), 2.7, 4.0, 0.08);

  sim.pause("front_left_camera", 100ms);
  sim.step(100ms);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));
  AdvanceLive(sim, cam, 10);

  std::uint64_t expected_processed = 0;
  auto emit_kind = [&](std::int64_t stamp_ns, vision::TimestampKind kind) {
    device->Emit(stamp_ns, kind);
    EXPECT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
      const auto st =
          sim.latest<vision::VisionStatus>("/front_left_camera/status");
      return st && st->frames_processed_count() == expected_processed + 1;
    }));
    ++expected_processed;
    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    EXPECT_TRUE(obs.has_value());
    return obs.value_or(geometry::PoseObservation{});
  };

  // V4L2 SOE: adds exposure/2 (+3 ms) and subtracts latency_offset (1 ms) once.
  const std::int64_t t_soe = sim.now().nanos() - 20'000'000LL;
  const auto obs_soe = emit_kind(t_soe, vision::TimestampKind::kStartOfExposure);
  EXPECT_TRUE(obs_soe.valid());
  EXPECT_EQ(obs_soe.sample_time_ns(),
            static_cast<std::uint64_t>(t_soe + 3'000'000LL - 1'000'000LL));

  // AVFoundation kExposure: half exposure was already subtracted by source;
  // CameraNode must subtract only latency_offset (1 ms).
  const std::int64_t t_exp = sim.now().nanos() - 20'000'000LL;
  const auto obs_exp = emit_kind(t_exp, vision::TimestampKind::kExposure);
  EXPECT_TRUE(obs_exp.valid());
  EXPECT_EQ(obs_exp.sample_time_ns(),
            static_cast<std::uint64_t>(t_exp - 1'000'000LL));

  // V4L2 kDelivery: subtracts only latency_offset (1 ms).
  const std::int64_t t_del = sim.now().nanos() - 20'000'000LL;
  const auto obs_del = emit_kind(t_del, vision::TimestampKind::kDelivery);
  EXPECT_TRUE(obs_del.valid());
  EXPECT_EQ(obs_del.sample_time_ns(),
            static_cast<std::uint64_t>(t_del - 1'000'000LL));
}

TEST(TalosCameraNodeTest, HungWorkerRaisesWorkerStalledAlertAndRecovers) {
  auto device = std::make_shared<FakeCameraDevice>();
  LiveTestNode::device = device;
  auto sim = MakeSim(/*rasterize=*/false,
                     "device = \"fake\"\nframe_timeout_us = 500000\n",
                     "period_us = 50000\n");
  auto& cam = sim.add<LiveTestNode>("front_left_camera");
  struct Release {
    FakeCameraDevice& d;
    ~Release() { d.Hold(false); }
  } release{*device};

  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));
  AdvanceLive(sim, cam, 5);
  {
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(st.has_value());
    EXPECT_FALSE(st->alert_error_worker_stalled());
    EXPECT_FALSE(st->alert_error_empty_device());
  }

  // Block worker inside FakeCameraSource::IsRunning() and advance virtual time
  // past max(frame_timeout_us, kFirstFrameTimeoutNs) = 3 s.
  device->Hold(true);
  sim.step(50ms);
  ASSERT_TRUE(device->WaitBlocked());
  for (int i = 0; i < 65; ++i) {
    sim.step(50ms);
  }
  const auto stalled_st =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(stalled_st.has_value());
  EXPECT_TRUE(stalled_st->alert_error_worker_stalled());
  EXPECT_FALSE(stalled_st->healthy());

  // Unblocking the worker clears the non-latching alert.
  device->Hold(false);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    return st && !st->alert_error_worker_stalled();
  }));
}

struct ReconnectDevice {
  std::mutex mu;
  vision::FrameCallback frame_cb;
  vision::ConnectionCallback conn_cb;
  std::atomic<bool> running{false};
  std::atomic<bool> connected{false};
  std::atomic<int> starts{0};
  std::atomic<int> stops{0};
};

class ReconnectSource final : public vision::CameraSource {
 public:
  explicit ReconnectSource(std::shared_ptr<ReconnectDevice> dev)
      : dev_(std::move(dev)) {}
  std::uint32_t camera_id() const override { return 0; }
  std::string device_id() const override { return "avf"; }
  std::string name() const override { return "front_left_camera"; }
  std::vector<vision::CameraMode> SupportedModes() const override { return {}; }
  vision::CameraMode CurrentMode() const override { return {}; }
  bool SetMode(const vision::CameraMode&) override { return true; }
  vision::CameraControls GetControls() const override { return {}; }
  bool SetControls(const vision::CameraControls&) override { return true; }
  void SetFrameCallback(vision::FrameCallback cb) override {
    std::lock_guard lock(dev_->mu);
    dev_->frame_cb = std::move(cb);
  }
  void SetConnectionCallback(vision::ConnectionCallback cb) override {
    std::lock_guard lock(dev_->mu);
    dev_->conn_cb = std::move(cb);
  }
  bool Start() override {
    ++dev_->starts;
    dev_->running = true;
    dev_->connected = true;
    return true;
  }
  void Stop() override {
    ++dev_->stops;
    dev_->running = false;
    dev_->connected = false;
  }
  bool IsRunning() const override { return dev_->running.load(); }
  bool IsConnected() const override { return dev_->connected.load(); }

 private:
  std::shared_ptr<ReconnectDevice> dev_;
};

struct ReconnectNode : CameraNode {
  inline static std::shared_ptr<ReconnectDevice> device;
  explicit ReconnectNode(talos::Node& node)
      : CameraNode(node, std::nullopt,
                   [d = device](const vision::CameraSourceConfig&) {
                     return std::make_unique<ReconnectSource>(d);
                   }) {}
};

TEST(TalosCameraNodeTest, InternalReconnectSourceRecoversWithoutPreemption) {

  auto dev = std::make_shared<ReconnectDevice>();
  ReconnectNode::device = dev;
  auto sim = MakeSim(/*rasterize=*/false,
                     "device = \"avf\"\nframe_timeout_us = 200000\n",
                     "period_us = 10000\n");
  auto& cam = sim.add<ReconnectNode>("front_left_camera");
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return dev->starts == 1; }));
  AdvanceLive(sim, cam, 20);

  // Drop connected while IsRunning() remains true (as AVFoundation monitor does).
  dev->connected = false;
  AdvanceLive(sim, cam, 50);
  EXPECT_EQ(dev->starts.load(), 1);
  EXPECT_EQ(dev->stops.load(), 0);
  const auto st_down =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st_down.has_value());
  EXPECT_FALSE(st_down->healthy());

  // Reconnect internally: increments reconnect_count without tearing down.
  dev->connected = true;
  AdvanceLive(sim, cam, 20);
  EXPECT_EQ(dev->starts.load(), 1);
  EXPECT_EQ(dev->stops.load(), 0);
  const auto st_up =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st_up.has_value());
  EXPECT_EQ(st_up->reconnect_count(), 1u);
}

TEST(TalosCameraNodeTest,
     RecordedSourceSortsCsvRejectsGarbageAndFiltersMultiCameraSidecars) {
  const auto tmp = MakeTempDir("recorded_hardening");
  const auto model = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  const auto layout = LoadTestLayout();
  const vision::CameraExtrinsics extr{0.25, 0.0, 0.50, 0.0, -0.05, 0.0};
  std::vector<std::uint8_t> gray;
  vision::SyntheticRenderOptions opts;
  opts.min_tag_edge_px = 4.0;
  vision::RenderFieldTagsGray8(layout, model, extr,
                               vision::MakeFieldRobotPose(2.7, 4.0, 0.0), gray,
                               opts);
  const auto bmp = vision::EncodeGray8Bmp(gray.data(), 1280, 720);

  // 1. Out-of-order CSV timestamps are sorted cleanly by pts_ns.
  {
    const auto dir = tmp / "unsorted_csv";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "early.bmp", std::ios::binary)
        .write(reinterpret_cast<const char*>(bmp.data()),
               static_cast<std::streamsize>(bmp.size()));
    std::ofstream(dir / "late.bmp", std::ios::binary)
        .write(reinterpret_cast<const char*>(bmp.data()),
               static_cast<std::streamsize>(bmp.size()));
    std::ofstream(dir / "timestamps.csv")
        << "file,pts_ns\nlate.bmp,2000040000\nearly.bmp,2000000000\n";

    vision::CameraSourceConfig cfg;
    cfg.width = 1280;
    cfg.height = 720;
    cfg.device_path = dir.string();
    RecordedCameraSource src(cfg, RecordedCameraSource::Pacing::kManual);
    EXPECT_EQ(src.clock_domain(), vision::ClockDomain::kHostMonotonic);
    EXPECT_TRUE(src.shared_clock());
    std::vector<std::uint64_t> seqs;
    std::vector<std::int64_t> capture_stamps;
    std::vector<std::int64_t> raw_stamps;
    src.SetFrameCallback([&](const vision::Frame& f) {
      seqs.push_back(f.sequence_number());
      capture_stamps.push_back(f.capture_time_ns());
      raw_stamps.push_back(f.metadata().raw_timestamp_ns);
      EXPECT_EQ(f.metadata().clock_domain,
                vision::ClockDomain::kHostMonotonic);
    });
    ASSERT_TRUE(src.Start());
    EXPECT_EQ(src.frame_count(), 2u);
    EXPECT_EQ(src.DeliverUntil(10'000'000LL), 1u);
    EXPECT_EQ(src.DeliverUntil(50'000'000LL), 1u);
    ASSERT_EQ(seqs.size(), 2u);
    EXPECT_EQ(capture_stamps,
              (std::vector<std::int64_t>{10'000'000LL, 10'040'000LL}));
    EXPECT_EQ(raw_stamps,
              (std::vector<std::int64_t>{2000000000LL, 2000040000LL}));
    src.Stop();
  }

  // 2. Trailing non-numeric garbage in timestamps.csv is rejected.
  {
    const auto dir = tmp / "bad_csv";
    std::filesystem::create_directories(dir);
    std::ofstream(dir / "0.bmp", std::ios::binary)
        .write(reinterpret_cast<const char*>(bmp.data()),
               static_cast<std::streamsize>(bmp.size()));
    std::ofstream(dir / "timestamps.csv") << "file,pts_ns\n0.bmp,1000abc\n";
    vision::CameraSourceConfig cfg;
    cfg.width = 1280;
    cfg.height = 720;
    cfg.device_path = dir.string();
    RecordedCameraSource src(cfg, RecordedCameraSource::Pacing::kManual);
    EXPECT_FALSE(src.Start());
  }

  // 3. Multi-camera FrameRecorder sidecar directory filters by camera name/id.
  {
    const auto dir = tmp / "multicam_rec";
    vision::PipelineConfig left_cfg;
    left_cfg.camera_id = 0;
    left_cfg.camera_name = "front_left_camera";
    left_cfg.camera_model = model;
    left_cfg.extrinsics = extr;
    left_cfg.layout = layout;
    left_cfg.detector.backend = "cpu";

    vision::PipelineConfig right_cfg = left_cfg;
    right_cfg.camera_id = 1;
    right_cfg.camera_name = "front_right_camera";

    vision::FrameRecorder::Options rec_opts;
    rec_opts.output_dir = dir;
    vision::FrameRecorder recorder(rec_opts);

    vision::FrameMetadata meta;
    meta.width = 1280;
    meta.height = 720;
    meta.stride = 1280;
    meta.format = vision::PixelFormat::kGray8;
    meta.capture_time_ns = 100'000'000LL;
    const auto f1 = vision::Frame::Borrowed(meta, gray.data(), gray.size());
    vision::VisionPipeline left_pipe(left_cfg);
    ASSERT_TRUE(recorder.WriteNow(f1, left_pipe.ProcessFrame(f1), left_cfg,
                                  "sampled"));

    meta.capture_time_ns = 200'000'000LL;
    const auto f2 = vision::Frame::Borrowed(meta, gray.data(), gray.size());
    vision::VisionPipeline right_pipe(right_cfg);
    ASSERT_TRUE(recorder.WriteNow(f2, right_pipe.ProcessFrame(f2), right_cfg,
                                  "sampled"));

    vision::CameraSourceConfig left_src_cfg;
    left_src_cfg.camera_id = 0;
    left_src_cfg.name = "front_left_camera";
    left_src_cfg.width = 1280;
    left_src_cfg.height = 720;
    left_src_cfg.device_path = dir.string();
    RecordedCameraSource left_src(left_src_cfg,
                                  RecordedCameraSource::Pacing::kManual);
    ASSERT_TRUE(left_src.Start());
    EXPECT_EQ(left_src.frame_count(), 1u);
    left_src.Stop();

    vision::CameraSourceConfig missing_src_cfg = left_src_cfg;
    missing_src_cfg.camera_id = 2;
    missing_src_cfg.name = "rear_camera";
    RecordedCameraSource missing_src(missing_src_cfg,
                                     RecordedCameraSource::Pacing::kManual);
    std::string missing_error;
    missing_src.SetConnectionCallback(
        [&](vision::ConnectionState state, std::string_view reason) {
          if (state == vision::ConnectionState::kError) {
            missing_error = std::string(reason);
          }
        });
    EXPECT_FALSE(missing_src.Start());
    EXPECT_NE(missing_error.find("front_left_camera"), std::string::npos)
        << missing_error;
    EXPECT_NE(missing_error.find("front_right_camera"), std::string::npos)
        << missing_error;

    // Explicit recording_camera_name selects a specific camera in a
    // multi-camera directory, and fails closed with diagnostics if absent.
    RecordedCameraSource explicit_right(missing_src_cfg,
                                        RecordedCameraSource::Pacing::kManual,
                                        {}, "front_right_camera");
    ASSERT_TRUE(explicit_right.Start());
    EXPECT_EQ(explicit_right.frame_count(), 1u);
    explicit_right.Stop();

    RecordedCameraSource explicit_bad(missing_src_cfg,
                                      RecordedCameraSource::Pacing::kManual, {},
                                      "nonexistent_camera");
    std::string bad_filter_error;
    explicit_bad.SetConnectionCallback(
        [&](vision::ConnectionState state, std::string_view reason) {
          if (state == vision::ConnectionState::kError) {
            bad_filter_error = std::string(reason);
          }
        });
    EXPECT_FALSE(explicit_bad.Start());
    EXPECT_NE(bad_filter_error.find("nonexistent_camera"), std::string::npos)
        << bad_filter_error;
    EXPECT_NE(bad_filter_error.find("front_left_camera"), std::string::npos)
        << bad_filter_error;
  }

  // 4. Renamed single-camera FrameRecorder directory auto-accepts when all
  // sidecars share one camera identity even if node name and camera_id differ.
  {
    const auto dir = tmp / "renamed_single_cam";
    vision::PipelineConfig rec_cfg;
    rec_cfg.camera_id = 7;
    rec_cfg.camera_name = "legacy_bow_cam";
    rec_cfg.camera_model = model;
    rec_cfg.extrinsics = extr;
    rec_cfg.layout = layout;
    rec_cfg.detector.backend = "cpu";

    vision::FrameRecorder::Options rec_opts;
    rec_opts.output_dir = dir;
    vision::FrameRecorder recorder(rec_opts);
    vision::VisionPipeline pipe(rec_cfg);

    vision::FrameMetadata meta;
    meta.width = 1280;
    meta.height = 720;
    meta.stride = 1280;
    meta.format = vision::PixelFormat::kGray8;
    meta.capture_time_ns = 900'000'000LL;
    const auto f = vision::Frame::Borrowed(meta, gray.data(), gray.size());
    ASSERT_TRUE(recorder.WriteNow(f, pipe.ProcessFrame(f), rec_cfg, "sampled"));

    auto sim = MakeSim(
        /*rasterize=*/false,
        "device = \"recording:" + dir.string() +
            "\"\nframe_timeout_us = 10000000\nlatency_offset_us = 0\n",
        "period_us = 1000\n");
    auto& cam = sim.add<CameraNode>("front_left_camera");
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
    EXPECT_GT(obs->sample_time_ns(), 0u);
    EXPECT_LE(obs->sample_time_ns(),
              static_cast<std::uint64_t>(sim.now().nanos()));
    EXPECT_NEAR(obs->pose().x_m(), 2.7, 0.08);
    EXPECT_NEAR(obs->pose().y_m(), 4.0, 0.08);
  }

  // 5. Coarse deterministic replay period (40 ms > 15 ms frame interval) with
  // historical timestamps must preserve the original recording timeline and
  // pace due frames one-by-one without dropping any in FrameMailbox or
  // tripping stale_stamps_.
  {
    const auto dir = tmp / "burst_pacing_csv";
    std::filesystem::create_directories(dir);
    std::ofstream timeline(dir / "timestamps.csv");
    timeline << "file,pts_ns\n";
    constexpr std::size_t kFrames = 4;
    for (std::size_t i = 0; i < kFrames; ++i) {
      const auto fname = std::to_string(i) + ".bmp";
      std::ofstream(dir / fname, std::ios::binary)
          .write(reinterpret_cast<const char*>(bmp.data()),
                 static_cast<std::streamsize>(bmp.size()));
      timeline << fname << ','
               << (9'000'000'000'000LL + static_cast<std::int64_t>(i) * 15'000'000LL)
               << '\n';
    }
    timeline.close();

    auto sim = MakeSim(
        /*rasterize=*/false,
        "device = \"recording:" + dir.string() +
            "\"\nframe_timeout_us = 500000\nlatency_offset_us = 0\n",
        "period_us = 40000\n",
        "[subsystems.observer]\nnode = \"//:node\"\nperiod_us = 40000\n");
    auto& cam = sim.add<CameraNode>("front_left_camera");
    auto& observer = sim.add<CameraObserver>("observer");
    for (int step = 0; step < 15 && observer.frames.size() < kFrames; ++step) {
      sim.step(40ms);
      ASSERT_TRUE(cam.WaitForLiveWorker(60s));
    }
    ASSERT_GE(observer.frames.size(), kFrames);
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(st.has_value());
    EXPECT_EQ(st->frames_captured_count(), kFrames);
    EXPECT_EQ(st->frames_processed_count(), kFrames);
    EXPECT_EQ(st->frames_dropped_count(), 0u);
    EXPECT_FALSE(st->alert_warning_stale_timestamps());
    const std::uint64_t t0 = observer.frames[0].observation.sample_time_ns();
    EXPECT_GT(t0, 0u);
    EXPECT_LE(t0, observer.frames[0].delivery_ns);
    for (std::size_t i = 0; i < kFrames; ++i) {
      EXPECT_TRUE(observer.frames[i].observation.valid());
      EXPECT_EQ(observer.frames[i].observation.sample_time_ns(),
                t0 + i * 15'000'000ULL);
    }
  }

  // 6. Historical pts_ns recording mapped onto node clock enables node-clock
  // IMU lookup via imu_yaw_topic for single-tag poses.
  {
    const auto dir = tmp / "historical_imu_csv";
    const auto single_tag_layout_path = dir / "single_tag.json";
    std::filesystem::create_directories(dir);
    {
      std::ofstream out(single_tag_layout_path);
      ASSERT_TRUE(out.is_open());
      out << R"({
        "origin": "blue_wall",
        "field": {"length": 16.541, "width": 8.069},
        "tags": [
          {"ID": 1, "pose": {"translation": {"x": 6.0, "y": 4.0, "z": 0.90}, "rotation": {"quaternion": {"W": 0.0, "X": 0.0, "Y": 0.0, "Z": 1.0}}}}
        ]
      })";
    }
    vision::FieldLayout single_layout;
    std::string lerr;
    ASSERT_TRUE(vision::LoadFieldLayoutFromFile(single_tag_layout_path.string(),
                                                0.1651, &single_layout, &lerr))
        << lerr;
    std::vector<std::uint8_t> single_gray;
    vision::SyntheticRenderOptions single_opts;
    single_opts.min_tag_edge_px = 4.0;
    ASSERT_EQ(vision::RenderFieldTagsGray8(
                  single_layout, model, extr,
                  vision::MakeFieldRobotPose(2.7, 4.0, 0.05), single_gray,
                  single_opts)
                  .size(),
              1u);
    const auto single_bmp = vision::EncodeGray8Bmp(single_gray.data(), 1280, 720);
    std::ofstream(dir / "0.bmp", std::ios::binary)
        .write(reinterpret_cast<const char*>(single_bmp.data()),
               static_cast<std::streamsize>(single_bmp.size()));
    std::ofstream(dir / "1.bmp", std::ios::binary)
        .write(reinterpret_cast<const char*>(single_bmp.data()),
               static_cast<std::streamsize>(single_bmp.size()));
    std::ofstream(dir / "timestamps.csv")
        << "file,pts_ns\n0.bmp,9000000000000\n1.bmp,9000030000000\n";

    auto sim = MakeSim(
        /*rasterize=*/false,
        "device = \"recording:" + dir.string() +
            "\"\nframe_timeout_us = 10000000\nlatency_offset_us = 0\n"
            "pitch_rad = 0.0\nmount_angle_std_rad = 0.001\n",
        "period_us = 10000\nfield_layout_path = " +
            std::string("\"") + single_tag_layout_path.string() +
            "\"\nmin_yaw_std_rad = 0.001\n"
            "imu_yaw_topic = \"/odom\"\nimu_yaw_std_rad = 0.004\n"
            "imu_max_age_ms = 200.0\n",
        "[subsystems.observer]\nnode = \"//:node\"\nperiod_us = 10000\n");
    auto& cam = sim.add<CameraNode>("front_left_camera");
    auto& observer = sim.add<CameraObserver>("observer");
    for (int step = 0; step < 10 && observer.frames.size() < 2u; ++step) {
      sim.publish("/odom",
                  geometry::OdometrySample{
                      static_cast<std::uint64_t>(sim.now().nanos()),
                      geometry::Pose2d{2.7, 4.0, 0.05},
                      geometry::Twist2d{0.0, 0.0, 0.0}});
      sim.step(10ms);
      ASSERT_TRUE(cam.WaitForLiveWorker(60s));
    }
    ASSERT_EQ(observer.frames.size(), 2u);
    for (std::size_t i = 0; i < 2u; ++i) {
      EXPECT_TRUE(observer.frames[i].observation.valid());
      EXPECT_LT(observer.frames[i].observation.yaw_std_rad(), 0.01);
    }
    EXPECT_GT(observer.frames[0].observation.sample_time_ns(), 0u);
    EXPECT_LE(observer.frames[0].observation.sample_time_ns(),
              observer.frames[0].delivery_ns);
    EXPECT_EQ(observer.frames[1].observation.sample_time_ns(),
              observer.frames[0].observation.sample_time_ns() + 30'000'000ULL);
  }

  std::filesystem::remove_all(tmp);
}

struct GraceDevice {
  std::mutex mu;
  vision::FrameCallback frame_cb;
  vision::ConnectionCallback conn_cb;
  std::atomic<bool> running{false};
  std::atomic<bool> connected{false};
  std::atomic<bool> starting{false};
  std::atomic<bool> recovering{false};
  std::atomic<int> starts{0};
  std::atomic<int> stops{0};
  std::shared_ptr<const std::vector<std::uint8_t>> pixels;

  void Emit(std::int64_t stamp_ns) {
    vision::FrameCallback cb;
    std::shared_ptr<const std::vector<std::uint8_t>> px;
    {
      std::lock_guard lock(mu);
      cb = frame_cb;
      px = pixels;
    }
    if (!cb || !px) return;
    vision::FrameMetadata meta;
    meta.camera_id = 0;
    meta.session_id = 1;
    meta.sequence_number = 1;
    meta.capture_time_ns = stamp_ns;
    meta.raw_timestamp_ns = stamp_ns;
    meta.timestamp_kind = vision::TimestampKind::kExposure;
    meta.width = 1280;
    meta.height = 720;
    meta.stride = 1280;
    meta.format = vision::PixelFormat::kGray8;
    cb(vision::Frame::Borrowed(meta, px->data(), px->size()));
  }
};

class GraceCameraSource final : public vision::CameraSource {
 public:
  explicit GraceCameraSource(std::shared_ptr<GraceDevice> dev)
      : dev_(std::move(dev)) {}
  std::uint32_t camera_id() const override { return 0; }
  std::string device_id() const override { return "avf"; }
  std::string name() const override { return "front_left_camera"; }
  std::vector<vision::CameraMode> SupportedModes() const override { return {}; }
  vision::CameraMode CurrentMode() const override { return {}; }
  bool SetMode(const vision::CameraMode&) override { return true; }
  vision::CameraControls GetControls() const override { return {}; }
  bool SetControls(const vision::CameraControls&) override { return true; }
  void SetFrameCallback(vision::FrameCallback cb) override {
    std::lock_guard lock(dev_->mu);
    dev_->frame_cb = std::move(cb);
  }
  void SetConnectionCallback(vision::ConnectionCallback cb) override {
    std::lock_guard lock(dev_->mu);
    dev_->conn_cb = std::move(cb);
  }
  bool Start() override {
    ++dev_->starts;
    dev_->running = true;
    return true;
  }
  void Stop() override {
    ++dev_->stops;
    dev_->running = false;
    dev_->connected = false;
  }
  bool IsRunning() const override { return dev_->running.load(); }
  bool IsConnected() const override { return dev_->connected.load(); }
  bool IsStarting() const override { return dev_->starting.load(); }
  bool IsRecovering() const override { return dev_->recovering.load(); }

 private:
  std::shared_ptr<GraceDevice> dev_;
};

struct GraceTestNode : CameraNode {
  inline static std::shared_ptr<GraceDevice> device;
  explicit GraceTestNode(talos::Node& node)
      : CameraNode(node, std::nullopt,
                   [d = device](const vision::CameraSourceConfig&) {
                     return std::make_unique<GraceCameraSource>(d);
                   }) {}
};

TEST(TalosCameraNodeTest,
     StartupAndRecoveryGraceSuppressesPrematureStopAndStallAlert) {
  auto dev = std::make_shared<GraceDevice>();
  dev->starting = true;
  GraceTestNode::device = dev;
  auto sim = MakeSim(/*rasterize=*/false,
                     "device = \"avf\"\nframe_timeout_us = 200000\n",
                     "period_us = 100000\n");
  auto& cam = sim.add<GraceTestNode>("front_left_camera");
  dev->pixels = RenderView(cam.pipeline_config(), 2.7, 4.0, 0.08);

  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return dev->starts == 1; }));

  // 1. While IsStarting() is true, 3.6 s exceeds the 3 s connect timeout but
  // remains within the >= 5 s startup grace: source_->Stop() is NOT called.
  for (int i = 0; i < 36; ++i) {
    sim.step(100ms);
    ASSERT_TRUE(cam.WaitForLiveWorker(60s));
  }
  EXPECT_EQ(dev->stops.load(), 0);
  EXPECT_EQ(dev->starts.load(), 1);

  // Transition connected & clear starting; first frame arrives cleanly.
  dev->starting = false;
  dev->connected = true;
  sim.step(100ms);
  ASSERT_TRUE(cam.WaitForLiveWorker(60s));
  dev->Emit(sim.now().nanos() - 5'000'000LL);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    return st && st->frames_processed_count() == 1;
  }));

  // 2. Enter internal recovery (IsRecovering() == true): advance 3.5 s past the
  // 200 ms frame_timeout_us without calling source_->Stop().
  dev->recovering = true;
  for (int i = 0; i < 35; ++i) {
    sim.step(100ms);
    ASSERT_TRUE(cam.WaitForLiveWorker(60s));
  }
  EXPECT_EQ(dev->stops.load(), 0);
  EXPECT_EQ(dev->starts.load(), 1);

  // Recovery completes: next frame processes cleanly without reconnect/stop.
  dev->recovering = false;
  sim.step(100ms);
  ASSERT_TRUE(cam.WaitForLiveWorker(60s));
  dev->Emit(sim.now().nanos() - 5'000'000LL);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    return st && st->frames_processed_count() == 2;
  }));
  const auto st_after =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st_after.has_value());
  EXPECT_TRUE(st_after->healthy());
  EXPECT_EQ(st_after->stall_count(), 0u);
  EXPECT_EQ(dev->stops.load(), 0);
}

TEST(TalosCameraNodeTest, ImuYawTopicConstrainsSingleTagPoseWithoutAllocating) {
  const auto dir = MakeTempDir("imu_yaw_prior");
  const auto layout_path = dir / "single_tag.json";
  {
    std::ofstream out(layout_path);
    ASSERT_TRUE(out.is_open());
    out << R"({
      "origin": "blue_wall",
      "field": {"length": 16.541, "width": 8.069},
      "tags": [
        {"ID": 1, "pose": {"translation": {"x": 6.0, "y": 4.0, "z": 0.90}, "rotation": {"quaternion": {"W": 0.0, "X": 0.0, "Y": 0.0, "Z": 1.0}}}}
      ]
    })";
  }

  auto make_single_tag_view = [&](const vision::PipelineConfig& cfg) {
    auto pixels = std::make_shared<std::vector<std::uint8_t>>();
    vision::SyntheticRenderOptions opts;
    opts.noise_sigma = 0.0;
    opts.min_tag_edge_px = 4.0;
    const auto visible = vision::RenderFieldTagsGray8(
        cfg.layout, cfg.camera_model, cfg.extrinsics.value(),
        vision::MakeFieldRobotPose(2.7, 4.0, 0.05), *pixels, opts);
    EXPECT_EQ(visible.size(), 1u);
    return pixels;
  };

  auto run_once = [&](bool with_imu, bool check_allocs)
      -> geometry::PoseObservation {
    auto device = std::make_shared<FakeCameraDevice>();
    LiveTestNode::device = device;
    std::ostringstream node_ov;
    node_ov << "period_us = 10000\n"
            << "field_layout_path = " << std::quoted(layout_path.string())
            << "\n"
            << "min_yaw_std_rad = 0.001\n";
    if (with_imu) {
      node_ov << "imu_yaw_topic = \"/odom\"\n"
              << "imu_yaw_std_rad = 0.004\n"
              << "imu_max_age_ms = 200.0\n";
    }
    auto sim = MakeSim(
        /*rasterize=*/false,
        "device = \"fake\"\npitch_rad = 0.0\n"
        "mount_angle_std_rad = 0.001\nframe_timeout_us = 10000000\n",
        node_ov.str());
    auto& cam = sim.add<LiveTestNode>("front_left_camera");
    device->pixels = make_single_tag_view(cam.pipeline_config());

    sim.pause("front_left_camera", 100ms);
    sim.step(100ms);
    EXPECT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));
    AdvanceLive(sim, cam, 10);

    auto publish_imu = [&](std::uint64_t ts_ns) {
      if (!with_imu) return;
      sim.publish("/odom",
                  geometry::OdometrySample{ts_ns,
                                           geometry::Pose2d{2.7, 4.0, 0.05},
                                           geometry::Twist2d{0.0, 0.0, 0.0}});
    };

    const std::int64_t t0 = sim.now().nanos() - 5'000'000LL;
    publish_imu(static_cast<std::uint64_t>(t0 - 2'000'000LL));
    publish_imu(static_cast<std::uint64_t>(t0 + 2'000'000LL));
    sim.step(10ms);
    device->Emit(t0, vision::TimestampKind::kExposure);
    EXPECT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
      const auto st =
          sim.latest<vision::VisionStatus>("/front_left_camera/status");
      return st && st->frames_processed_count() == 1;
    }));

    if (check_allocs && with_imu &&
        talos::testing::AllocationProbe::Unsupported().empty()) {
      talos::testing::AllocationProbe probe;
      const auto ts_ns = static_cast<std::uint64_t>(sim.now().nanos());
      probe.start();
      publish_imu(ts_ns);
      sim.step(10ms);
      EXPECT_EQ(probe.stop(), 0u) << probe.sites();
    }

    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    EXPECT_TRUE(obs.has_value());
    return obs.value_or(geometry::PoseObservation{});
  };

  const auto no_imu_obs = run_once(/*with_imu=*/false, /*check_allocs=*/false);
  const auto imu_obs = run_once(/*with_imu=*/true, /*check_allocs=*/true);
  ASSERT_TRUE(no_imu_obs.valid());
  ASSERT_TRUE(imu_obs.valid());
  EXPECT_NEAR(imu_obs.pose().x_m(), 2.7, 0.06);
  EXPECT_NEAR(imu_obs.pose().y_m(), 4.0, 0.06);
  EXPECT_NEAR(imu_obs.pose().yaw_rad(), 0.05, 0.02);
  // IMU yaw prior constrains single-tag heading uncertainty well below the
  // unconstrained visual single-tag yaw std dev.
  EXPECT_LT(imu_obs.yaw_std_rad(), 0.01);
  EXPECT_LT(imu_obs.yaw_std_rad(), no_imu_obs.yaw_std_rad());

  std::filesystem::remove_all(dir);
}

TEST(TalosCameraNodeTest, ImuYawTopicSilentOrStaleFallsBackToPlanarFloorPrior) {
  const auto dir = MakeTempDir("imu_yaw_fallback");
  const auto layout_path = dir / "single_tag.json";
  {
    std::ofstream out(layout_path);
    ASSERT_TRUE(out.is_open());
    out << R"({
      "origin": "blue_wall",
      "field": {"length": 16.541, "width": 8.069},
      "tags": [
        {"ID": 1, "pose": {"translation": {"x": 6.0, "y": 4.0, "z": 0.90}, "rotation": {"quaternion": {"W": 0.0, "X": 0.0, "Y": 0.0, "Z": 1.0}}}}
      ]
    })";
  }

  auto make_single_tag_view = [&](const vision::PipelineConfig& cfg) {
    auto pixels = std::make_shared<std::vector<std::uint8_t>>();
    vision::SyntheticRenderOptions opts;
    opts.noise_sigma = 0.0;
    opts.min_tag_edge_px = 4.0;
    const auto visible = vision::RenderFieldTagsGray8(
        cfg.layout, cfg.camera_model, cfg.extrinsics.value(),
        vision::MakeFieldRobotPose(2.7, 4.0, 0.05), *pixels, opts);
    EXPECT_EQ(visible.size(), 1u);
    return pixels;
  };

  auto run_case = [&](bool with_topic, bool publish_stale) {
    auto device = std::make_shared<FakeCameraDevice>();
    LiveTestNode::device = device;
    std::ostringstream node_ov;
    node_ov << "period_us = 10000\n"
            << "field_layout_path = " << std::quoted(layout_path.string())
            << "\n"
            << "min_yaw_std_rad = 0.001\n";
    if (with_topic) {
      node_ov << "imu_yaw_topic = \"/odom\"\n"
              << "imu_yaw_std_rad = 0.004\n"
              << "imu_max_age_ms = 200.0\n";
    }
    auto sim = MakeSim(
        /*rasterize=*/false,
        "device = \"fake\"\npitch_rad = 0.0\n"
        "mount_angle_std_rad = 0.001\nframe_timeout_us = 10000000\n",
        node_ov.str());
    auto& cam = sim.add<LiveTestNode>("front_left_camera");
    device->pixels = make_single_tag_view(cam.pipeline_config());

    sim.pause("front_left_camera", 100ms);
    sim.step(100ms);
    EXPECT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));
    AdvanceLive(sim, cam, 10);

    // Advance virtual time so stale IMU timestamps remain >= 0 and > max_age.
    sim.step(500ms);
    const std::int64_t t_frame = sim.now().nanos() - 5'000'000LL;
    if (publish_stale) {
      const std::uint64_t stale_ts =
          static_cast<std::uint64_t>(t_frame - 350'000'000LL);
      sim.publish("/odom",
                  geometry::OdometrySample{stale_ts,
                                           geometry::Pose2d{2.7, 4.0, 1.2},
                                           geometry::Twist2d{0.0, 0.0, 0.0}});
      sim.step(10ms);
    }

    device->Emit(t_frame, vision::TimestampKind::kExposure);
    EXPECT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
      const auto st =
          sim.latest<vision::VisionStatus>("/front_left_camera/status");
      return st && st->frames_processed_count() == 1;
    }));

    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    EXPECT_TRUE(obs.has_value());
    EXPECT_TRUE(st.has_value());
    EXPECT_TRUE(st.value_or(vision::VisionStatus{}).healthy());
    return obs.value_or(geometry::PoseObservation{});
  };

  const auto baseline_obs =
      run_case(/*with_topic=*/false, /*publish_stale=*/false);
  const auto silent_obs =
      run_case(/*with_topic=*/true, /*publish_stale=*/false);
  const auto stale_obs = run_case(/*with_topic=*/true, /*publish_stale=*/true);

  ASSERT_TRUE(baseline_obs.valid());
  EXPECT_GT(baseline_obs.yaw_std_rad(), 0.01);

  for (const auto& obs : {silent_obs, stale_obs}) {
    ASSERT_TRUE(obs.valid());
    // Both silent and stale IMU topics must fall back to the planar floor
    // prior, matching the no-IMU baseline pose and unconstrained yaw std dev.
    EXPECT_NEAR(obs.pose().x_m(), baseline_obs.pose().x_m(), 1e-6);
    EXPECT_NEAR(obs.pose().y_m(), baseline_obs.pose().y_m(), 1e-6);
    EXPECT_NEAR(obs.pose().yaw_rad(), baseline_obs.pose().yaw_rad(), 1e-6);
    EXPECT_NEAR(obs.yaw_std_rad(), baseline_obs.yaw_std_rad(), 1e-6);
    EXPECT_GT(obs.yaw_std_rad(), 0.01);
    EXPECT_GT(std::abs(obs.pose().yaw_rad() - 1.2), 0.5);
  }

  std::filesystem::remove_all(dir);
}

TEST(TalosCameraNodeTest, UseImuPriorFlagCanDisableConfiguredTopicAndRejectsMissingTopic) {
  const auto dir = MakeTempDir("use_imu_prior_toggle");
  const auto layout_path = dir / "single_tag.json";
  {
    std::ofstream out(layout_path);
    ASSERT_TRUE(out.is_open());
    out << R"({
      "origin": "blue_wall",
      "field": {"length": 16.541, "width": 8.069},
      "tags": [
        {"ID": 1, "pose": {"translation": {"x": 6.0, "y": 4.0, "z": 0.90}, "rotation": {"quaternion": {"W": 0.0, "X": 0.0, "Y": 0.0, "Z": 1.0}}}}
      ]
    })";
  }

  // 1. use_imu_prior = true without imu_yaw_topic must fail closed.
  {
    auto device = std::make_shared<FakeCameraDevice>();
    LiveTestNode::device = device;
    std::ostringstream node_ov;
    node_ov << "period_us = 10000\n"
            << "field_layout_path = " << std::quoted(layout_path.string())
            << "\n"
            << "use_imu_prior = true\n";
    auto sim = MakeSim(
        /*rasterize=*/false,
        "device = \"fake\"\npitch_rad = 0.0\nframe_timeout_us = 10000000\n",
        node_ov.str());
    EXPECT_THROW(sim.add<LiveTestNode>("front_left_camera"),
                 std::invalid_argument);
  }

  // 2. use_imu_prior = false disables IMU aiding even when imu_yaw_topic is
  //    set and publishing a wildly biased yaw (1.25 rad vs true 0.05 rad),
  //    producing the exact same solve as no IMU topic at all.
  auto run_single_tag = [&](bool with_disabled_topic) {
    auto device = std::make_shared<FakeCameraDevice>();
    LiveTestNode::device = device;
    std::ostringstream node_ov;
    node_ov << "period_us = 10000\n"
            << "field_layout_path = " << std::quoted(layout_path.string())
            << "\n"
            << "min_yaw_std_rad = 0.001\n";
    if (with_disabled_topic) {
      node_ov << "imu_yaw_topic = \"/odom\"\n"
              << "use_imu_prior = false\n"
              << "imu_yaw_std_rad = 0.004\n"
              << "imu_max_age_ms = 200.0\n";
    }
    auto sim = MakeSim(
        /*rasterize=*/false,
        "device = \"fake\"\npitch_rad = 0.0\n"
        "mount_angle_std_rad = 0.001\nframe_timeout_us = 10000000\n",
        node_ov.str());
    auto& cam = sim.add<LiveTestNode>("front_left_camera");
    auto pixels = std::make_shared<std::vector<std::uint8_t>>();
    vision::SyntheticRenderOptions opts;
    opts.noise_sigma = 0.0;
    opts.min_tag_edge_px = 4.0;
    EXPECT_EQ(vision::RenderFieldTagsGray8(
                  cam.pipeline_config().layout,
                  cam.pipeline_config().camera_model,
                  cam.pipeline_config().extrinsics.value(),
                  vision::MakeFieldRobotPose(2.7, 4.0, 0.05), *pixels, opts)
                  .size(),
              1u);
    device->pixels = pixels;

    sim.pause("front_left_camera", 100ms);
    sim.step(100ms);
    EXPECT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));
    AdvanceLive(sim, cam, 10);

    sim.step(50ms);
    const std::int64_t t_frame = sim.now().nanos() - 2'000'000LL;
    if (with_disabled_topic) {
      sim.publish("/odom",
                  geometry::OdometrySample{static_cast<std::uint64_t>(t_frame),
                                           geometry::Pose2d{2.7, 4.0, 1.25},
                                           geometry::Twist2d{0.0, 0.0, 0.0}});
      sim.step(10ms);
    }
    device->Emit(t_frame, vision::TimestampKind::kExposure);
    EXPECT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
      const auto st =
          sim.latest<vision::VisionStatus>("/front_left_camera/status");
      return st && st->frames_processed_count() == 1;
    }));

    const auto obs =
        sim.latest<geometry::PoseObservation>("/front_left_camera/state");
    EXPECT_TRUE(obs.has_value());
    return obs.value_or(geometry::PoseObservation{});
  };

  const auto baseline_obs = run_single_tag(/*with_disabled_topic=*/false);
  const auto disabled_obs = run_single_tag(/*with_disabled_topic=*/true);
  ASSERT_TRUE(baseline_obs.valid());
  ASSERT_TRUE(disabled_obs.valid());
  EXPECT_NEAR(disabled_obs.pose().x_m(), baseline_obs.pose().x_m(), 1e-6);
  EXPECT_NEAR(disabled_obs.pose().y_m(), baseline_obs.pose().y_m(), 1e-6);
  EXPECT_NEAR(disabled_obs.pose().yaw_rad(), baseline_obs.pose().yaw_rad(), 1e-6);
  EXPECT_NEAR(disabled_obs.yaw_std_rad(), baseline_obs.yaw_std_rad(), 1e-6);
  EXPECT_GT(disabled_obs.yaw_std_rad(), 0.01);
  EXPECT_GT(std::abs(disabled_obs.pose().yaw_rad() - 1.25), 0.5);

  std::filesystem::remove_all(dir);
}

TEST(TalosCameraNodeTest, SingleTagHighAmbiguityIsGatedWithoutAllocating) {
  const auto dir = MakeTempDir("single_tag_ambig");
  const auto layout_path = dir / "single_tag.json";
  {
    std::ofstream out(layout_path);
    ASSERT_TRUE(out.is_open());
    out << R"({
      "origin": "blue_wall",
      "field": {"length": 16.541, "width": 8.069},
      "tags": [
        {"ID": 1, "pose": {"translation": {"x": 8.0, "y": 4.0, "z": 0.90}, "rotation": {"quaternion": {"W": 0.0, "X": 0.0, "Y": 0.0, "Z": 1.0}}}}
      ]
    })";
  }

  // Far fronto-parallel single tag at 6.5 m has high IPPE ambiguity; if the
  // build supports AllocationProbe, verify single-tag SimulateDirect still
  // allocates zero bytes on the tick thread.
  auto sim = MakeSim(
      /*rasterize=*/false, "pitch_rad = 0.0\npixel_noise_std = 0.25\n",
      "period_us = 10000\nfield_layout_path = \"" + layout_path.string() +
          "\"\n");
  sim.add<CameraNode>("front_left_camera");
  // Warm up with a valid closer pose (1.5 m from tag 1).
  sim.step(20ms);
  sim.publish(sim::topics::kState, Truth(sim, {6.5, 4.0, 0.0}));
  sim.step(10ms);
  const auto obs_close =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(obs_close.has_value());
  EXPECT_TRUE(obs_close->valid());

  if (const auto why = talos::testing::AllocationProbe::Unsupported();
      why.empty()) {
    talos::testing::AllocationProbe probe;
    std::uint64_t allocations = 0;
    for (int i = 0; i < 3; ++i) {
      sim.step(20ms);
      const auto truth = Truth(sim, {1.5, 4.0, 0.0});
      probe.start();
      sim.publish(sim::topics::kState, truth);
      sim.step(10ms);
      allocations += probe.stop();
    }
    EXPECT_EQ(allocations, 0u) << probe.sites();
  } else {
    sim.step(20ms);
    sim.publish(sim::topics::kState, Truth(sim, {1.5, 4.0, 0.0}));
    sim.step(10ms);
  }
  const auto obs_far =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(obs_far.has_value());
  EXPECT_FALSE(obs_far->valid());
  std::filesystem::remove_all(dir);
}

TEST(TalosCameraNodeTest,
     PipelineStagesJsonConfiguresMultiStageRunnerAndFailsClosed) {
  // 1. Valid multi-stage JSON configures AprilTag + ML stub stages on the
  //    CameraRunner pipeline and localizes live frames normally.
  auto device = std::make_shared<FakeCameraDevice>();
  LiveTestNode::device = device;
  const std::string stages_json =
      R"([{"id":"apriltag","kind":"apriltag","enabled":true},{"id":"ml","kind":"ml_object","enabled":true,"config":{"runtime":"stub","options":{"detections":[{"class_id":0,"label":"coral","confidence":0.95,"bbox_norm":[0.2,0.3,0.1,0.1]}]}}}])";
  auto sim = MakeSim(
      /*rasterize=*/false,
      "device = \"fake\"\nframe_timeout_us = 10000000\n",
      "period_us = 1000\npipeline_stages_json = " +
          ([&] {
            std::ostringstream os;
            os << std::quoted(stages_json);
            return os.str();
          })() +
          "\n");
  auto& cam = sim.add<LiveTestNode>("front_left_camera");
  ASSERT_EQ(cam.pipeline_config().pipeline_stages.size(), 2u);
  EXPECT_EQ(cam.pipeline_config().pipeline_stages[0].kind, "apriltag");
  EXPECT_EQ(cam.pipeline_config().pipeline_stages[1].kind, "ml_object");
  device->pixels = RenderView(cam.pipeline_config(), 2.7, 4.0, 0.08);

  sim.pause("front_left_camera", 100ms);
  sim.step(100ms);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));
  AdvanceLive(sim, cam, 10);

  device->Emit(sim.now().nanos() - 5'000'000LL,
               vision::TimestampKind::kExposure);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    return st && st->frames_processed_count() == 1;
  }));
  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(obs.has_value());
  EXPECT_TRUE(obs->valid());
  EXPECT_NEAR(obs->pose().x_m(), 2.7, 0.05);

  // 2. Invalid, empty, unknown (even alongside a valid apriltag stage), or
  //    non-AprilTag pipeline_stages_json fails closed naming the key.
  for (const std::string& bad :
       {std::string("not json"), std::string("[]"),
        std::string(R"([{"id":"bad","kind":""}])"),
        std::string(R"([{"id":"bad","kind":"aprltag"}])"),
        std::string(R"([{"id":"at","kind":"apriltag","enabled":true},{"id":"c","kind":"colour","enabled":true}])"),
        std::string(R"([{"id":"c","kind":"color","enabled":true}])"),
        std::string(R"([{"id":"at","kind":"apriltag","enabled":false}])")}) {
    SCOPED_TRACE(bad);
    std::ostringstream node_ov;
    node_ov << "pipeline_stages_json = " << std::quoted(bad) << '\n';
    auto bad_sim = MakeSim(/*rasterize=*/false, {}, node_ov.str());
    try {
      bad_sim.add<CameraNode>("front_left_camera");
      ADD_FAILURE() << "constructed despite invalid pipeline_stages_json";
    } catch (const std::invalid_argument& err) {
      EXPECT_NE(std::string(err.what()).find("pipeline_stages_json"),
                std::string::npos)
          << err.what();
    }
  }
}

class ThrowingTestBackend final : public vision::DetectorBackend {
 public:
  std::string name() const override { return "throwing-test"; }
  bool is_gpu() const override { return false; }
  void UpdateSettings(const vision::DetectorSettings&) override {}
  vision::BackendDetectionOutput Detect(
      const uint8_t*, uint32_t, uint32_t, uint32_t,
      const gpu_apriltags::CameraModel&) override {
    throw std::runtime_error("backend boom");
  }
};

struct ThrowingLiveNode : CameraNode {
  inline static std::shared_ptr<FakeCameraDevice> device;
  explicit ThrowingLiveNode(talos::Node& node)
      : CameraNode(
            node, std::nullopt,
            [d = device](const vision::CameraSourceConfig& cfg) {
              return std::make_unique<FakeCameraSource>(d, cfg);
            },
            std::make_shared<ThrowingTestBackend>()) {}
};

TEST(TalosCameraNodeTest, ThrowingDetectorBackendFailsClosedWithoutCrash) {
  auto device = std::make_shared<FakeCameraDevice>();
  ThrowingLiveNode::device = device;
  auto sim = MakeSim(/*rasterize=*/false,
                     "device = \"fake\"\nframe_timeout_us = 10000000\n",
                     "period_us = 1000\n");
  auto& cam = sim.add<ThrowingLiveNode>("front_left_camera");
  device->pixels = std::make_shared<std::vector<std::uint8_t>>(1280 * 800, 128u);

  sim.pause("front_left_camera", 100ms);
  sim.step(100ms);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));
  AdvanceLive(sim, cam, 10);

  device->Emit(sim.now().nanos() - 5'000'000LL,
               vision::TimestampKind::kExposure);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    return st && st->frames_processed_count() == 1;
  }));

  const auto st =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st.has_value());
  EXPECT_FALSE(st->healthy());
  const auto obs =
      sim.latest<geometry::PoseObservation>("/front_left_camera/state");
  ASSERT_TRUE(obs.has_value());
  EXPECT_FALSE(obs->valid());
}

class ThrowingOnceStepSource final : public FakeCameraSource {
 public:
  ThrowingOnceStepSource(std::shared_ptr<FakeCameraDevice> d,
                         const vision::CameraSourceConfig& c)
      : FakeCameraSource(std::move(d), c) {}

  bool IsConnected() const override {
    if (throw_next.exchange(false, std::memory_order_acq_rel)) {
      threw_count.fetch_add(1, std::memory_order_acq_rel);
      throw std::runtime_error("runner step source boom");
    }
    return FakeCameraSource::IsConnected();
  }

  mutable std::atomic<bool> throw_next{false};
  mutable std::atomic<int> threw_count{0};
};

struct ThrowingStepLiveNode : CameraNode {
  inline static std::shared_ptr<FakeCameraDevice> device;
  inline static std::atomic<ThrowingOnceStepSource*> source{nullptr};
  explicit ThrowingStepLiveNode(talos::Node& node)
      : CameraNode(node, std::nullopt,
                   [d = device](const vision::CameraSourceConfig& cfg) {
                     auto made =
                         std::make_unique<ThrowingOnceStepSource>(d, cfg);
                     source.store(made.get(), std::memory_order_release);
                     return made;
                   }) {}
};

TEST(TalosCameraNodeTest,
     RunnerStepExceptionMarksUnhealthyAndPersistsStallCount) {
  auto device = std::make_shared<FakeCameraDevice>();
  ThrowingStepLiveNode::device = device;
  ThrowingStepLiveNode::source.store(nullptr, std::memory_order_release);
  auto sim = MakeSim(/*rasterize=*/false,
                     "device = \"fake\"\nframe_timeout_us = 10000000\n",
                     "period_us = 1000\n");
  auto& cam = sim.add<ThrowingStepLiveNode>("front_left_camera");
  device->pixels = RenderView(cam.pipeline_config(), 2.7, 4.0, 0.05);

  sim.pause("front_left_camera", 100ms);
  sim.step(100ms);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] { return device->starts == 1; }));
  auto* src = ThrowingStepLiveNode::source.load(std::memory_order_acquire);
  ASSERT_NE(src, nullptr);
  AdvanceLive(sim, cam, 5);

  // First establish a healthy baseline with zero stalls.
  device->Emit(sim.now().nanos() - 5'000'000LL,
               vision::TimestampKind::kExposure);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    return st && st->healthy();
  }));
  {
    const auto st_init =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    ASSERT_TRUE(st_init.has_value());
    EXPECT_TRUE(st_init->healthy());
    EXPECT_EQ(st_init->stall_count(), 0u);
  }

  // Trigger an unhandled exception inside CameraRunner::RunStepOnce -> must be
  // caught by CameraNode's worker loop, mark unhealthy, and increment
  // stall_count without being overwritten by stats.stalls on the same or
  // subsequent passes.
  src->throw_next.store(true, std::memory_order_release);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
    return src->threw_count.load(std::memory_order_acquire) >= 1;
  }));
  AdvanceLive(sim, cam, 5);

  const auto st_err =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st_err.has_value());
  EXPECT_FALSE(st_err->healthy());
  EXPECT_GE(st_err->stall_count(), 1u);

  // Subsequent normal frame recovers health while preserving the stall count.
  device->Emit(sim.now().nanos() - 5'000'000LL,
               vision::TimestampKind::kExposure);
  ASSERT_TRUE(AdvanceLiveUntil(sim, cam, [&] {
    const auto st =
        sim.latest<vision::VisionStatus>("/front_left_camera/status");
    return st && st->healthy();
  }));
  const auto st_ok =
      sim.latest<vision::VisionStatus>("/front_left_camera/status");
  ASSERT_TRUE(st_ok.has_value());
  EXPECT_TRUE(st_ok->healthy());
  EXPECT_GE(st_ok->stall_count(), 1u);
}

TEST(TalosCameraNodeTest, FoldingCameraModelFailsConstruction) {
  {
    auto sim = MakeSim(/*rasterize=*/false,
                       "distortion_model = \"brown_conrady\"\n"
                       "k1 = -2.0\n"
                       "k2 = -2.0\n");
    EXPECT_THROW(sim.add<CameraNode>("front_left_camera"),
                 std::invalid_argument);
  }
  {
    auto sim = MakeSim(/*rasterize=*/false,
                       "distortion_model = \"kannala_brandt\"\n"
                       "k1 = -5.0\n");
    EXPECT_THROW(sim.add<CameraNode>("front_left_camera"),
                 std::invalid_argument);
  }
}

TEST(TalosCameraNodeTest, LatencyOffsetAtExactMaxBoundConstructs) {
  auto sim = MakeSim(/*rasterize=*/false, "latency_offset_us = 500000.0\n");
  auto& cam = sim.add<CameraNode>("front_left_camera");
  EXPECT_EQ(cam.latency_offset_ns(), 500'000'000ULL);
}

}  // namespace
}  // namespace talos_vision
