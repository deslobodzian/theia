#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <gtest/gtest.h>
#include <limits>
#include <mutex>
#include <numbers>
#include <random>
#include <thread>
#include <unistd.h>
#include <vector>

extern "C" {
#include "common/image_u8.h"
#include "common/pjpeg.h"
}

#include "core/backends/coreml_ml_backend.hpp"
#include "core/backends/cpu_apriltag_backend.hpp"
#include "core/blur_capped_exposure.hpp"
#include "core/calibration_session.hpp"
#include "core/camera_runner.hpp"
#include "core/capture/camera_factory.hpp"
#include "core/chassis_velocity_history.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "core/gyro_history.hpp"
#include "core/latency_calibrator.hpp"
#include "core/persistence.hpp"
#include "core/pipeline_stage.hpp"
#include "core/pose_history.hpp"
#include "core/recording.hpp"
#include "core/recording_source.hpp"
#include "core/sha256.hpp"
#include "core/system_health.hpp"
#if defined(__APPLE__)
#include "core/capture/uvc_macos.hpp"
#endif

namespace vision {
namespace {

constexpr double kPi = 3.14159265358979323846;

std::filesystem::path UniqueTestTempDir(const std::string& name) {
  if (const char* bazel_tmp = std::getenv("TEST_TMPDIR");
      bazel_tmp && bazel_tmp[0] != '\0') {
    return std::filesystem::path(bazel_tmp) / name;
  }
  return std::filesystem::temp_directory_path() /
         (name + "_" + std::to_string(static_cast<long>(::getpid())));
}

gpu_apriltags::Mat3 EulerXYZ(double rx, double ry, double rz) {
  const double cx = std::cos(rx), sx = std::sin(rx);
  const double cy = std::cos(ry), sy = std::sin(ry);
  const double cz = std::cos(rz), sz = std::sin(rz);
  const gpu_apriltags::Mat3 Rx = {1, 0, 0, 0, cx, -sx, 0, sx, cx};
  const gpu_apriltags::Mat3 Ry = {cy, 0, sy, 0, 1, 0, -sy, 0, cy};
  const gpu_apriltags::Mat3 Rz = {cz, -sz, 0, sz, cz, 0, 0, 0, 1};
  return gpu_apriltags::mat3_mul(Rz, gpu_apriltags::mat3_mul(Ry, Rx));
}

// Projects a planar calibration board at pose T_cam_board through `cam`,
// optionally adding zero-mean Gaussian pixel noise.
CalibrationFrameSample ProjectBoardSample(
    const CalibrationBoardSpec& board, const gpu_apriltags::CameraModel& cam,
    const gpu_apriltags::SE3& T_cam_board, double noise_sigma_px,
    std::mt19937_64& rng) {
  std::normal_distribution<double> noise(
      0.0, noise_sigma_px > 0.0 ? noise_sigma_px : 1.0);
  CalibrationFrameSample sample;
  sample.timestamp_ns = steady_now_ns();
  for (const auto& bt : board.tags) {
    const double h = 0.5 * bt.tag_size_m;
    const std::array<std::array<double, 2>, 4> corners = {{
        {bt.center_x_m - h, bt.center_y_m + h},
        {bt.center_x_m + h, bt.center_y_m + h},
        {bt.center_x_m + h, bt.center_y_m - h},
        {bt.center_x_m - h, bt.center_y_m - h},
    }};
    for (const auto& c : corners) {
      const auto pc = T_cam_board.transform_point({c[0], c[1], 0.0});
      const auto pr = cam.project(pc);
      if (pr.valid) {
        const double du = (noise_sigma_px > 0.0) ? noise(rng) : 0.0;
        const double dv = (noise_sigma_px > 0.0) ? noise(rng) : 0.0;
        sample.points.push_back(
            CalibrationPoint{c[0], c[1], pr.u + du, pr.v + dv});
      }
    }
  }
  return sample;
}

// ============================================================================
// 1. System Health Tests
// ============================================================================

TEST(SystemHealthTest, QueriesRealHostMetricsAndRebootFlag) {
  const int64_t now = steady_now_ns();
  const auto fresh = QuerySystemHealth(now);
  EXPECT_GT(fresh.os_uptime_s, 0.0);
  EXPECT_GE(fresh.process_uptime_s, 0.0);
  EXPECT_TRUE(fresh.rebooted_recently);  // process_uptime_s < 30s
  EXPECT_GT(fresh.memory_mb, 0.0);
  EXPECT_GE(fresh.cpu_pct, 0.0);
  EXPECT_LE(fresh.cpu_pct, 100.0);

  const auto j = fresh.ToJson();
  EXPECT_TRUE(j.contains("os_uptime_s"));
  EXPECT_TRUE(j.contains("process_uptime_s"));
  EXPECT_TRUE(j.contains("rebooted_recently"));
  EXPECT_TRUE(j.contains("thermal_state"));
  EXPECT_TRUE(j.contains("cpu_pct"));
  EXPECT_TRUE(j.contains("memory_mb"));
  const std::string thermal = j["thermal_state"].get<std::string>();
  EXPECT_TRUE(thermal == "Nominal" || thermal == "Fair" ||
              thermal == "Serious" || thermal == "Critical");

  // With a simulated process start 10 minutes ago, rebooted_recently should be
  // false whenever the host OS itself has been up >= 180s.
  const auto established =
      QuerySystemHealth(now - 600LL * 1000LL * 1000LL * 1000LL);
  if (established.os_uptime_s >= kRecentOsRebootThresholdS) {
    EXPECT_FALSE(established.rebooted_recently);
  }
}

TEST(SystemHealthTest, MonitorSimulatedRebootAndThermalState) {
  const int64_t old_start = steady_now_ns() - 600LL * 1000LL * 1000LL * 1000LL;
  SystemHealthMonitor monitor(old_start);

  const auto s1 = monitor.Sample();
  EXPECT_GT(s1.os_uptime_s, 0.0);
  EXPECT_GE(s1.process_uptime_s, 599.0);

  monitor.SetSimulatedReboot(true, 18.0, 4.0);
  monitor.SetSimulatedThermalState(ThermalState::kSerious);
  const auto s2 = monitor.Sample();
  EXPECT_TRUE(s2.rebooted_recently);
  EXPECT_GE(s2.os_uptime_s, 18.0);
  EXPECT_LT(s2.os_uptime_s, 60.0);
  EXPECT_GE(s2.process_uptime_s, 4.0);
  EXPECT_LT(s2.process_uptime_s, 30.0);
  EXPECT_EQ(s2.thermal_state, ThermalState::kSerious);
  EXPECT_EQ(s2.ToJson()["thermal_state"], "Serious");

  monitor.ClearSimulatedOverrides();
  const auto s3 = monitor.Sample();
  EXPECT_GE(s3.process_uptime_s, 599.0);
}

TEST(SystemHealthTest, NegativeProcessStartNsComputesAccurateUptime) {
  // Simulates `steady_now_ns() - 600s` on a freshly booted VM whose monotonic
  // clock uptime is < 600s, producing a negative int64_t steady timestamp.
  const int64_t now = steady_now_ns();
  const int64_t negative_start = -600LL * 1000LL * 1000LL * 1000LL;
  const double expected_uptime_s =
      static_cast<double>(static_cast<uint64_t>(now) -
                          static_cast<uint64_t>(negative_start)) *
      1e-9;

  const auto queried = QuerySystemHealth(negative_start);
  EXPECT_GE(queried.process_uptime_s, expected_uptime_s - 1.0);
  EXPECT_LE(queried.process_uptime_s, expected_uptime_s + 5.0);
  if (queried.os_uptime_s >= kRecentOsRebootThresholdS) {
    EXPECT_FALSE(queried.rebooted_recently);
  }

  SystemHealthMonitor monitor(negative_start);
  EXPECT_EQ(monitor.process_start_ns(), negative_start);
  const auto sampled = monitor.Sample();
  EXPECT_GE(sampled.process_uptime_s, expected_uptime_s - 1.0);
  EXPECT_LE(sampled.process_uptime_s, expected_uptime_s + 5.0);

  // Default (unset) process start uses current process/monitor start time.
  const auto default_queried = QuerySystemHealth();
  EXPECT_GE(default_queried.process_uptime_s, 0.0);
  EXPECT_LT(default_queried.process_uptime_s, 60.0);
  SystemHealthMonitor default_monitor;
  const auto default_sampled = default_monitor.Sample();
  EXPECT_GE(default_sampled.process_uptime_s, 0.0);
  EXPECT_LT(default_sampled.process_uptime_s, 30.0);
  EXPECT_TRUE(default_sampled.rebooted_recently);
}

// ============================================================================
// 2. Persistence & Validation Tests
// ============================================================================

TEST(PersistenceTest, AtomicSaveLoadRoundTripAndDirtyHash) {
  VisionConfig cfg;
  EXPECT_FALSE(cfg.nt4.use_imu_prior);
  EXPECT_TRUE(cfg.nt4.gyro_rotation2d_topic.empty());
  cfg.match_lock = true;
  cfg.disagreement_threshold_m = 0.30;
  cfg.disagreement_threshold_deg = 6.5;
  cfg.field_layout_path = "core/data/2026-rebuilt-welded.json";
  cfg.nt4.enabled = true;
  cfg.nt4.team_number = 5687;
  cfg.nt4.server_host = "";
  cfg.nt4.server_port = 5810;
  cfg.nt4.table_prefix = "/vision";
  cfg.nt4.publish_detections_json = true;
  cfg.nt4.use_imu_prior = true;
  cfg.nt4.gyro_rotation2d_topic = "/Drive/GyroRotation";

  CameraConfigEntry fl;
  fl.stable_key = "usb-macmini-port1";
  fl.name = "front-left";
  fl.usb_port = "USB-C Port 1";
  fl.enabled = true;
  fl.requested_mode = CameraMode{1280, 720, 60.0, PixelFormat::kGray8};
  fl.controls = CameraControls{3.5, 14.0, false, false};
  fl.detector.backend = "sparse";
  fl.detector.min_decision_margin = 30.0;
  fl.stream = StreamSettings{20.0, 0.5, 75, false};
  fl.extrinsics = CameraExtrinsics::FromXyzYprDeg(0.26, 0.22, 0.48, 8.0, -10.0, 0.0);

  CalibrationRecord cal720;
  cal720.camera_model = gpu_apriltags::CameraModel::make_brown_conrady(
      780.5, 781.2, 642.1, 358.4, 1280, 720, -0.09, 0.025, 0.0004, -0.0003);
  cal720.reproj_error_px = 0.24;
  cal720.quality_label = QualityLabelFromReprojError(cal720.reproj_error_px);
  cal720.timestamp_iso = "2026-03-14T15:30:00Z";
  cal720.sample_count = 16;
  fl.calibrations[CameraConfigEntry::ResolutionKey(1280, 720)] = cal720;

  CalibrationRecord cal480;
  cal480.camera_model = gpu_apriltags::CameraModel::make_kannala_brandt(
      340.0, 340.0, 320.0, 240.0, 640, 480, -0.04, 0.009, -0.001, 0.0002);
  cal480.reproj_error_px = 0.52;
  cal480.quality_label = QualityLabelFromReprojError(cal480.reproj_error_px);
  cal480.timestamp_iso = "2026-03-14T15:35:00Z";
  cal480.sample_count = 14;
  fl.calibrations[CameraConfigEntry::ResolutionKey(640, 480)] = cal480;

  cfg.cameras[fl.stable_key] = fl;

  const auto tmp_dir = UniqueTestTempDir("vision_persistence_test");
  std::filesystem::remove_all(tmp_dir);
  const auto cfg_path = tmp_dir / "config.json";

  std::string err;
  ASSERT_TRUE(SaveToFile(cfg_path, cfg, &err)) << err;
  ASSERT_TRUE(std::filesystem::exists(cfg_path));

  // Verify no leftover atomic .tmp files remain in directory.
  int file_count = 0;
  for (const auto& entry : std::filesystem::directory_iterator(tmp_dir)) {
    ++file_count;
    EXPECT_EQ(entry.path().filename(), "config.json");
  }
  EXPECT_EQ(file_count, 1);

  VisionConfig loaded;
  ASSERT_TRUE(LoadFromFile(cfg_path, &loaded, &err)) << err;
  EXPECT_EQ(loaded.match_lock, true);
  EXPECT_DOUBLE_EQ(loaded.disagreement_threshold_m, 0.30);
  EXPECT_DOUBLE_EQ(loaded.disagreement_threshold_deg, 6.5);
  EXPECT_EQ(loaded.nt4.team_number, 5687);
  EXPECT_TRUE(loaded.nt4.publish_detections_json);
  EXPECT_TRUE(loaded.nt4.use_imu_prior);
  EXPECT_EQ(loaded.nt4.gyro_rotation2d_topic, "/Drive/GyroRotation");
  ASSERT_EQ(loaded.cameras.size(), 1u);

  const auto& lcam = loaded.cameras.at("usb-macmini-port1");
  EXPECT_EQ(lcam.name, "front-left");
  EXPECT_EQ(lcam.requested_mode.width, 1280u);
  EXPECT_DOUBLE_EQ(lcam.controls.exposure_ms, 3.5);
  EXPECT_DOUBLE_EQ(lcam.stream.scale, 0.5);
  EXPECT_FALSE(lcam.stream.enabled);
  ASSERT_TRUE(lcam.HasValidExtrinsics());
  ASSERT_TRUE(lcam.extrinsics.has_value());
  EXPECT_NEAR(lcam.extrinsics->x_m, 0.26, 1e-9);

  const auto* c720 = lcam.FindCalibration(1280, 720);
  ASSERT_NE(c720, nullptr);
  EXPECT_EQ(c720->quality_label, "Good");
  EXPECT_NEAR(c720->camera_model.fx, 780.5, 1e-6);
  EXPECT_NEAR(c720->camera_model.k1, -0.09, 1e-6);

  const auto* c480 = lcam.FindCalibration(640, 480);
  ASSERT_NE(c480, nullptr);
  EXPECT_EQ(c480->quality_label, "Fair");
  EXPECT_EQ(c480->camera_model.distortion_model,
            gpu_apriltags::DistortionModel::KannalaBrandt);
  EXPECT_NEAR(c480->camera_model.fisheye_k[0], -0.04, 1e-6);
  EXPECT_EQ(lcam.FindCalibration(1920, 1080), nullptr);

  // Dirty hash comparison
  const uint64_t saved_hash = ConfigContentHash(loaded);
  EXPECT_FALSE(IsConfigDirty(cfg, saved_hash));
  loaded.cameras.at("usb-macmini-port1").controls.exposure_ms = 8.0;
  EXPECT_TRUE(IsConfigDirty(loaded, saved_hash));

  std::filesystem::remove_all(tmp_dir);
}

TEST(PersistenceTest, ValidationRejectsBadSchemasAndIndexCameras) {
  VisionConfig out;
  std::string err;

  // Reject array-indexed cameras (must be object keyed by stable_key!)
  EXPECT_FALSE(ImportJsonString(R"({"cameras": [{"name": "front"}]})", &out, &err));
  EXPECT_NE(err.find("stable_key"), std::string::npos);

  // Reject mismatched calibration key vs camera_model resolution
  const std::string bad_cal = R"({
    "cameras": {
      "usb-port-1": {
        "stable_key": "usb-port-1",
        "name": "front-left",
        "calibrations": {
          "640x480": {
            "width": 1280, "height": 720,
            "fx": 800, "fy": 800, "cx": 640, "cy": 360
          }
        }
      }
    }
  })";
  EXPECT_FALSE(ImportJsonString(bad_cal, &out, &err));
  EXPECT_NE(err.find("does not match"), std::string::npos);

  // Reject mismatched stable_key inside entry
  const std::string bad_key = R"({
    "cameras": {
      "usb-port-1": {"stable_key": "usb-port-2", "name": "front"}
    }
  })";
  EXPECT_FALSE(ImportJsonString(bad_key, &out, &err));

  // Reject invalid focal length & stream scale
  EXPECT_FALSE(ImportJsonString(
      R"({"cameras": {"k": {"name": "a", "stream": {"scale": 2.5}}}})", &out,
      &err));
  EXPECT_FALSE(ImportJsonString(R"({"disagreement_threshold_m": -1.0})", &out, &err));

  // Reject invalid nt4.use_imu_prior and nt4.gyro_rotation2d_topic; default OFF when omitted.
  EXPECT_FALSE(ImportJsonString(R"({"nt4": {"use_imu_prior": "true"}})", &out, &err));
  EXPECT_FALSE(ImportJsonString(R"({"nt4": {"use_imu_prior": 1}})", &out, &err));
  EXPECT_FALSE(ImportJsonString(R"({"nt4": {"gyro_rotation2d_topic": 42}})", &out, &err));
  EXPECT_FALSE(ImportJsonString(R"({"nt4": {"gyro_rotation2d_topic": "NoLeadingSlash"}})", &out, &err));
  EXPECT_FALSE(ImportJsonString(R"({"nt4": {"gyro_rotation2d_topic": "/a//b"}})", &out, &err));
  EXPECT_FALSE(ImportJsonString(R"({"nt4": {"gyro_rotation2d_topic": "/a/"}})", &out, &err));
  {
    VisionConfig def_out;
    ASSERT_TRUE(ImportJsonString(R"({"nt4": {"team_number": 5687}})", &def_out, &err))
        << err;
    EXPECT_FALSE(def_out.nt4.use_imu_prior);
    EXPECT_TRUE(def_out.nt4.gyro_rotation2d_topic.empty());
  }
  {
    const auto warn_dir = UniqueTestTempDir("vision_persistence_imu_warn_test");
    std::filesystem::remove_all(warn_dir);
    std::filesystem::create_directories(warn_dir);
    const auto warn_path = warn_dir / "bad_imu.json";
    {
      std::ofstream f(warn_path);
      f << R"({"nt4": {"use_imu_prior": "yes", "gyro_rotation2d_topic": "bad"}})";
    }
    VisionConfig warn_cfg;
    std::vector<std::string> warnings;
    ASSERT_TRUE(LoadFromFileWithWarnings(warn_path, &warn_cfg, &warnings, &err))
        << err;
    EXPECT_FALSE(warn_cfg.nt4.use_imu_prior);
    EXPECT_TRUE(warn_cfg.nt4.gyro_rotation2d_topic.empty());
    EXPECT_GE(warnings.size(), 2u);
    std::filesystem::remove_all(warn_dir);
  }

  // Quality label thresholds
  EXPECT_EQ(QualityLabelFromReprojError(0.10), "Good");
  EXPECT_EQ(QualityLabelFromReprojError(0.349), "Good");
  EXPECT_EQ(QualityLabelFromReprojError(0.35), "Fair");
  EXPECT_EQ(QualityLabelFromReprojError(0.799), "Fair");
  EXPECT_EQ(QualityLabelFromReprojError(0.80), "Poor");
  EXPECT_EQ(QualityLabelFromReprojError(2.50), "Poor");
}

TEST(PersistenceTest, ExtrinsicsDegKeysAndLatencyOffsetClamping) {
  CameraExtrinsics ext;
  std::string err;
  ASSERT_TRUE(CameraExtrinsicsFromJson(
      nlohmann::json::parse(
          R"({"x_m":0.25,"y_m":-0.10,"z_m":0.55,"roll_deg":180.0,"pitch_deg":-10.0,"yaw_deg":90.0})"),
      &ext, &err))
      << err;
  EXPECT_NEAR(ext.roll_rad, kPi, 1e-9);
  EXPECT_NEAR(ext.pitch_rad, -10.0 * kPi / 180.0, 1e-9);
  EXPECT_NEAR(ext.yaw_rad, 0.5 * kPi, 1e-9);

  // Angles outside [-pi, pi] normalize cleanly into [-pi, pi] and stay valid.
  {
    CameraExtrinsics norm_rad;
    ASSERT_TRUE(CameraExtrinsicsFromJson(
        nlohmann::json::parse(
            R"({"x_m":0.1,"y_m":0.2,"z_m":0.3,"roll_rad":0.0,"pitch_rad":-3.5,"yaw_rad":3.5})"),
        &norm_rad, &err))
        << err;
    EXPECT_GE(norm_rad.pitch_rad, -kPi);
    EXPECT_LE(norm_rad.pitch_rad, kPi);
    EXPECT_NEAR(norm_rad.pitch_rad, -3.5 + 2.0 * kPi, 1e-9);
    EXPECT_GE(norm_rad.yaw_rad, -kPi);
    EXPECT_LE(norm_rad.yaw_rad, kPi);
    EXPECT_NEAR(norm_rad.yaw_rad, 3.5 - 2.0 * kPi, 1e-9);

    CameraExtrinsics norm_deg;
    ASSERT_TRUE(CameraExtrinsicsFromJson(
        nlohmann::json::parse(
            R"({"roll_deg":400.0,"pitch_deg":-400.0,"yaw_deg":400.0})"),
        &norm_deg, &err))
        << err;
    EXPECT_NEAR(norm_deg.roll_rad, 40.0 * kPi / 180.0, 1e-9);
    EXPECT_NEAR(norm_deg.pitch_rad, -40.0 * kPi / 180.0, 1e-9);
    EXPECT_NEAR(norm_deg.yaw_rad, 40.0 * kPi / 180.0, 1e-9);
  }

  // Reject only out-of-range translations (|x/y/z| > 20 m) and non-finite values.
  EXPECT_FALSE(CameraExtrinsicsFromJson(
      nlohmann::json::parse(R"({"x_m": 25.0})"), &ext, &err));
  EXPECT_FALSE(CameraExtrinsicsFromJson(
      nlohmann::json::parse(R"({"z_m": 99.0})"), &ext, &err));
  nlohmann::json nan_ext = {
      {"x_m", std::numeric_limits<double>::quiet_NaN()},
      {"y_m", 0.0},
      {"z_m", 0.5},
  };
  EXPECT_FALSE(CameraExtrinsicsFromJson(nan_ext, &ext, &err));
  nlohmann::json inf_yaw = {
      {"yaw_rad", std::numeric_limits<double>::infinity()},
  };
  EXPECT_FALSE(CameraExtrinsicsFromJson(inf_yaw, &ext, &err));

  // ParseOrMergeCameraExtrinsicsJson with absent base requires all 6 fields,
  // rejecting 5-of-6 subsets and out-of-range/non-finite inputs without
  // substituting zeros.
  for (const char* missing_key :
       {"x_m", "y_m", "z_m", "roll_deg", "pitch_deg", "yaw_deg"}) {
    nlohmann::json partial = {
        {"x_m", 0.25},     {"y_m", 0.1},      {"z_m", 0.45},
        {"roll_deg", 0.0}, {"pitch_deg", -5.0}, {"yaw_deg", 10.0},
    };
    partial.erase(missing_key);
    err.clear();
    EXPECT_FALSE(
        ParseOrMergeCameraExtrinsicsJson(partial, std::nullopt, &err)
            .has_value())
        << missing_key;
    EXPECT_FALSE(err.empty()) << missing_key;
  }
  {
    const auto full = ParseOrMergeCameraExtrinsicsJson(
        nlohmann::json::parse(
            R"({"x_m":0.25,"y_m":0.1,"z_m":0.45,"roll_rad":0.0,"pitch_deg":-5.0,"yaw_rad":0.5})"),
        std::nullopt, &err);
    ASSERT_TRUE(full.has_value()) << err;
    const auto merged = ParseOrMergeCameraExtrinsicsJson(
        nlohmann::json::parse(R"({"yaw_deg":15.0})"), full, &err);
    ASSERT_TRUE(merged.has_value()) << err;
    EXPECT_DOUBLE_EQ(merged->x_m, 0.25);
    EXPECT_NEAR(merged->yaw_rad, 15.0 * kPi / 180.0, 1e-9);
  }

  // Strict CameraConfigEntryFromJson rejects out-of-range latency_offset_ms
  // and accepts boundary values [-500.0, 500.0].
  CameraConfigEntry entry;
  EXPECT_FALSE(CameraConfigEntryFromJson(
      nlohmann::json::parse(R"({"name":"cam","latency_offset_ms":900.0})"),
      &entry, &err));
  EXPECT_FALSE(CameraConfigEntryFromJson(
      nlohmann::json::parse(R"({"name":"cam","latency_offset_ms":-800.0})"),
      &entry, &err));
  ASSERT_TRUE(CameraConfigEntryFromJson(
      nlohmann::json::parse(R"({"name":"cam","latency_offset_ms":500.0})"),
      &entry, &err))
      << err;
  EXPECT_DOUBLE_EQ(entry.latency_offset_ms, 500.0);
  ASSERT_TRUE(CameraConfigEntryFromJson(
      nlohmann::json::parse(R"({"name":"cam","latency_offset_ms":-500.0})"),
      &entry, &err))
      << err;
  EXPECT_DOUBLE_EQ(entry.latency_offset_ms, -500.0);
}

// ============================================================================
// 3. Guided Calibration Session Tests
// ============================================================================

TEST(CalibrationSessionTest, GuidedCoverageAndBrownConradySolve) {
  const auto true_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      785.0, 790.0, 652.0, 348.0, 1280, 720, -0.12, 0.035, 0.0008, -0.0006);
  const auto board = CalibrationBoardSpec::MakeAprilGrid(3, 2, 0.14, 0.04, 0);

  CalibrationSession session;
  session.Start("usb-macmini-port1", 1280, 720,
                gpu_apriltags::DistortionModel::BrownConrady);
  ASSERT_TRUE(session.IsActive());
  EXPECT_FALSE(session.ready_to_solve());
  EXPECT_NE(session.guidance().find("center"), std::string::npos);

  std::mt19937_64 rng(12345);

  // 18 diverse poses spanning all 9 cells of the 3x3 grid, near/mid/far depths,
  // and varied roll/pitch/yaw tilts.
  struct ViewPose {
    double tx, ty, tz;
    double rx_deg, ry_deg, rz_deg;
  };
  const std::vector<ViewPose> views = {
      // Near / mid / far across all 3x3 cells with tilts
      { 0.00,  0.00, 0.85,   0.0,   0.0,   0.0},  // center, near, flat
      {-0.42, -0.22, 1.10,  22.0,  28.0,   5.0},  // top-left, mid, skewed
      { 0.00, -0.24, 1.15,  26.0,   5.0,  -4.0},  // top-center, mid, skewed
      { 0.42, -0.22, 1.10,  20.0, -28.0,   6.0},  // top-right, mid, skewed
      {-0.46,  0.00, 1.15,  -6.0,  30.0,  -5.0},  // mid-left, mid, skewed
      { 0.46,  0.00, 1.15,   8.0, -30.0,   5.0},  // mid-right, mid, skewed
      {-0.42,  0.22, 1.10, -24.0,  26.0,  -6.0},  // bot-left, mid, skewed
      { 0.00,  0.24, 1.15, -28.0,  -4.0,   4.0},  // bot-center, mid, skewed
      { 0.42,  0.22, 1.10, -22.0, -26.0,   8.0},  // bot-right, mid, skewed
      {-0.75, -0.35, 2.20,  15.0,  22.0,  -3.0},  // top-left, far
      { 0.75,  0.35, 2.25, -18.0, -24.0,   7.0},  // bot-right, far
      { 0.00,  0.00, 2.40,  28.0, -20.0,  12.0},  // center, far, skewed
      {-0.26, -0.14, 0.80, -20.0,  24.0,  -8.0},  // near skewed
      { 0.26,  0.14, 0.82,  24.0, -22.0,   9.0},  // near skewed
      {-0.35,  0.18, 1.45, -16.0,  32.0, -10.0},
      { 0.35, -0.18, 1.45,  18.0, -32.0,  10.0},
      { 0.12, -0.15, 0.95,  30.0,  15.0,  -6.0},
      {-0.12,  0.15, 0.95, -30.0, -15.0,   6.0},
  };

  for (size_t i = 0; i < views.size(); ++i) {
    const auto& v = views[i];
    gpu_apriltags::SE3 T;
    T.R = EulerXYZ(v.rx_deg * kPi / 180.0, v.ry_deg * kPi / 180.0,
                   v.rz_deg * kPi / 180.0);
    T.t = {v.tx, v.ty, v.tz};
    const auto sample = ProjectBoardSample(board, true_cam, T, 0.12, rng);
    const auto res = session.AddFrameSample(sample);
    ASSERT_TRUE(res.accepted) << "view " << i << ": " << res.reason;
    if (i == 0) {
      // After center sample, guidance should prompt for top-left corner!
      EXPECT_NE(res.guidance.find("top-left"), std::string::npos)
          << res.guidance;
    }
  }

  EXPECT_EQ(session.cells_covered(), 9u);
  EXPECT_GT(session.scale_near_count(), 0u);
  EXPECT_GT(session.scale_mid_count(), 0u);
  EXPECT_GT(session.scale_far_count(), 0u);
  EXPECT_GE(session.skewed_count(), 6u);
  EXPECT_TRUE(session.ready_to_solve());

  const auto status = session.StatusJson();
  EXPECT_EQ(status["active"], true);
  EXPECT_EQ(status["cells_covered"], 9);
  EXPECT_EQ(status["coverage_grid"].size(), 9u);
  EXPECT_EQ(status["ready_to_solve"], true);

  CameraConfigEntry cam_entry;
  cam_entry.stable_key = "usb-macmini-port1";
  cam_entry.name = "front-left";

  const auto solved = session.Solve(&cam_entry);
  ASSERT_TRUE(solved.success) << solved.error;
  EXPECT_TRUE(solved.applied_to_config);
  EXPECT_TRUE(solved.apply_rejected_reason.empty());
  EXPECT_LT(solved.record.reproj_error_px, 0.35);
  EXPECT_EQ(solved.record.quality_label, "Good")
      << "reproj=" << solved.record.reproj_error_px
      << " held_out=" << solved.record.held_out_reproj_error_px
      << " fx_unc=" << solved.record.fx_uncertainty_px
      << " fy_unc=" << solved.record.fy_uncertainty_px
      << " max_corner_unc=" << solved.record.max_corner_uncertainty_px;
  EXPECT_FALSE(solved.record.timestamp_iso.empty());

  const auto solved_status = session.StatusJson();
  EXPECT_EQ(solved_status["applied_to_config"], true);
  EXPECT_EQ(solved_status["apply_rejected_reason"], "");

  const auto& est = solved.record.camera_model;
  EXPECT_NEAR(est.fx, true_cam.fx, 6.0);
  EXPECT_NEAR(est.fy, true_cam.fy, 6.0);
  EXPECT_NEAR(est.cx, true_cam.cx, 4.0);
  EXPECT_NEAR(est.cy, true_cam.cy, 4.0);
  EXPECT_NEAR(est.k1, true_cam.k1, 0.015);
  EXPECT_NEAR(est.k2, true_cam.k2, 0.03);
  EXPECT_NEAR(est.p1, true_cam.p1, 0.005);
  EXPECT_NEAR(est.p2, true_cam.p2, 0.005);

  // Saved directly into camera's "1280x720" calibration slot!
  const auto* saved = cam_entry.FindCalibration(1280, 720);
  ASSERT_NE(saved, nullptr);
  EXPECT_EQ(saved->quality_label, "Good");
  EXPECT_NEAR(saved->camera_model.fx, est.fx, 1e-9);
}

TEST(CalibrationSessionTest, FisheyeAndRenderedAprilTagEndToEnd) {
  // 1. Fisheye Kannala-Brandt recovery
  const auto fisheye = gpu_apriltags::CameraModel::make_kannala_brandt(
      510.0, 512.0, 636.0, 364.0, 1280, 720, -0.05, 0.012, -0.002, 0.0003);
  const auto board = CalibrationBoardSpec::MakeAprilGrid(3, 2, 0.14, 0.04, 0);

  CalibrationSession fisheye_sess;
  fisheye_sess.Start("usb-fisheye", 1280, 720,
                     gpu_apriltags::DistortionModel::KannalaBrandt);
  std::mt19937_64 rng(777);
  for (int r = -1; r <= 1; ++r) {
    for (int c = -1; c <= 1; ++c) {
      for (int d = 0; d < 2; ++d) {
        gpu_apriltags::SE3 T;
        const double tz = (d == 0) ? 0.75 : 1.45;
        const double rx = (r * 18.0 + (d == 0 ? 12.0 : -14.0)) * kPi / 180.0;
        const double ry = (-c * 22.0 + (d == 0 ? -10.0 : 12.0)) * kPi / 180.0;
        T.R = EulerXYZ(rx, ry, 0.08 * (r + c));
        T.t = {c * 0.48 * tz, r * 0.28 * tz, tz};
        const auto s = ProjectBoardSample(board, fisheye, T, 0.10, rng);
        ASSERT_TRUE(fisheye_sess.AddFrameSample(s).accepted);
      }
    }
  }
  const auto f_res = fisheye_sess.Solve();
  ASSERT_TRUE(f_res.success) << f_res.error;
  EXPECT_LT(f_res.record.reproj_error_px, 0.35);
  EXPECT_EQ(f_res.record.quality_label, "Good");
  EXPECT_NEAR(f_res.record.camera_model.fx, fisheye.fx, 8.0);
  EXPECT_NEAR(f_res.record.camera_model.fisheye_k[0], fisheye.fisheye_k[0], 0.02);
  // High-order Kannala-Brandt terms (theta^7, theta^9) must remain damped
  // rather than oscillating wildly when calibration views span <= ~45 deg.
  EXPECT_LT(std::abs(f_res.record.camera_model.fisheye_k[2]), 0.08);
  EXPECT_LT(std::abs(f_res.record.camera_model.fisheye_k[3]), 0.05);

  // 2. Heavy noise triggers Poor quality classification (>= 0.80 px)
  CalibrationSession noisy_sess;
  noisy_sess.Start("usb-noisy", 1280, 720,
                   gpu_apriltags::DistortionModel::BrownConrady);
  const auto pinhole = gpu_apriltags::CameraModel::make_pinhole(
      800.0, 800.0, 640.0, 360.0, 1280, 720);
  for (int i = 0; i < 12; ++i) {
    gpu_apriltags::SE3 T;
    T.R = EulerXYZ(((i % 3) - 1) * 0.35, (((i / 3) % 3) - 1) * 0.35, 0.1 * i);
    const double tz = (i % 3 == 0) ? 0.72 : (i % 3 == 1 ? 1.15 : 1.95);
    T.t = {((i % 3) - 1) * 0.28 * tz, (((i / 3) % 3) - 1) * 0.16 * tz, tz};
    const auto s = ProjectBoardSample(board, pinhole, T, 2.2, rng);
    ASSERT_TRUE(noisy_sess.AddFrameSample(s).accepted);
  }
  ASSERT_TRUE(noisy_sess.ready_to_solve());
  CameraConfigEntry noisy_target;
  noisy_target.stable_key = "usb-noisy";
  CalibrationRecord existing_good;
  existing_good.camera_model = pinhole;
  existing_good.camera_model.fx = 777.0;
  existing_good.reproj_error_px = 0.21;
  existing_good.quality_label = "Good";
  noisy_target.calibrations["1280x720"] = existing_good;

  const auto noisy_res = noisy_sess.Solve(&noisy_target);
  ASSERT_TRUE(noisy_res.success);
  EXPECT_GE(noisy_res.record.reproj_error_px, 0.80);
  EXPECT_EQ(noisy_res.record.quality_label, "Poor");
  EXPECT_FALSE(noisy_res.applied_to_config);
  EXPECT_FALSE(noisy_res.apply_rejected_reason.empty());
  const auto* preserved = noisy_target.FindCalibration(1280, 720);
  ASSERT_NE(preserved, nullptr);
  EXPECT_DOUBLE_EQ(preserved->camera_model.fx, 777.0);
  EXPECT_EQ(preserved->quality_label, "Good");
  const auto noisy_status = noisy_sess.StatusJson();
  EXPECT_EQ(noisy_status["applied_to_config"], false);
  EXPECT_FALSE(noisy_status["apply_rejected_reason"].get<std::string>().empty());
  EXPECT_EQ(noisy_status["last_result"]["applied_to_config"], false);

  // 3. End-to-end rendered AprilTag image -> uncalibrated VisionPipeline ->
  //    AddTagDetectionsSample -> Solve!
  const auto true_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      760.0, 760.0, 640.0, 360.0, 1280, 720, -0.07, 0.015, 0.0, 0.0);
  const auto grid_spec = CalibrationBoardSpec::MakeAprilGrid(3, 2, 0.1651, 0.045, 1);

  // Build a FieldLayout representing the flat calibration board at x=0, facing +X
  // (or place board in tag frame at origin and move camera!).
  FieldLayout board_layout;
  board_layout.name = "AprilGrid Board";
  const auto R_at_wpi =
      gpu_apriltags::mat3_transpose(WpilibTagFromAprilTagFrame());
  for (const auto& bt : grid_spec.tags) {
    FieldTag ft;
    ft.id = bt.tag_id;
    ft.tag_size_m = bt.tag_size_m;
    // Tag frame +X right, +Y down, +Z into board -> put board at z=0 in field
    // with tag frame aligned with board (X, Y, 0).
    ft.T_field_tag_at = gpu_apriltags::SE3::identity();
    ft.T_field_tag_at.t = {bt.center_x_m, bt.center_y_m, 0.0};
    gpu_apriltags::SE3 T_wpi;
    T_wpi.R = gpu_apriltags::mat3_mul(ft.T_field_tag_at.R, R_at_wpi);
    T_wpi.t = ft.T_field_tag_at.t;
    ft.wpi_pose = Pose3d::FromSE3(T_wpi);
    board_layout.tags.push_back(ft);
    board_layout.solver_layout.add_tag(ft.id, ft.T_field_tag_at, ft.tag_size_m);
  }

  PipelineConfig uncal_cfg;
  uncal_cfg.detector.backend = "cpu";
  uncal_cfg.detector.min_decision_margin = 10.0;
  uncal_cfg.calibrated = false;  // Explicitly uncalibrated!
  uncal_cfg.layout = board_layout;
  VisionPipeline uncal_pipe(uncal_cfg);

  CalibrationSession rendered_sess;
  rendered_sess.Start("usb-rendered", 1280, 720,
                      gpu_apriltags::DistortionModel::BrownConrady);

  // Identity optical camera extrinsics so T_field_robot * T_robot_cam = T_field_cam.
  // T_robot_cam for extrinsics(0) rotates optical->NWU, so compose its inverse
  // to set T_field_cam directly.
  const CameraExtrinsics zero_ext{};
  const auto T_cam_robot = zero_ext.ToRobotFromCamera().inverse();

  const std::vector<std::array<double, 6>> cam_views = {
      { 0.00,  0.00, 0.80,   0.0,   0.0,  0.0},  // center, near, flat
      {-0.62, -0.36, 1.45,  18.0,  22.0,  4.0},  // top-left, mid, skewed
      { 0.62, -0.36, 1.45,  18.0, -22.0, -4.0},  // top-right, mid, skewed
      {-0.62,  0.36, 1.45, -18.0,  22.0, -4.0},  // bottom-left, mid, skewed
      { 0.62,  0.36, 1.45, -18.0, -22.0,  4.0},  // bottom-right, mid, skewed
      { 0.00, -0.36, 1.45,  24.0,   0.0,  5.0},  // top-center, mid, skewed
      { 0.00,  0.36, 1.45, -24.0,   0.0, -5.0},  // bottom-center, mid, skewed
      {-0.65,  0.00, 1.45,   0.0,  26.0,  3.0},  // mid-left, mid, skewed
      { 0.65,  0.00, 1.45,   0.0, -26.0, -3.0},  // mid-right, mid, skewed
      { 0.00,  0.00, 2.40,  16.0, -18.0,  8.0},  // center, far, skewed
      {-0.20,  0.00, 0.80, -16.0,  20.0, -6.0},  // near, skewed
      { 0.20,  0.00, 0.80,  16.0, -20.0,  6.0},  // near, skewed
  };

  std::vector<uint8_t> gray;
  for (size_t i = 0; i < cam_views.size(); ++i) {
    const auto& v = cam_views[i];
    gpu_apriltags::SE3 T_cam_board;
    T_cam_board.R =
        EulerXYZ(v[3] * kPi / 180.0, v[4] * kPi / 180.0, v[5] * kPi / 180.0);
    T_cam_board.t = {v[0], v[1], v[2]};
    const auto T_field_cam = T_cam_board.inverse();
    const auto T_field_robot = T_field_cam.compose(T_cam_robot);

    const auto gt = RenderFieldTagsGray8(board_layout, true_cam, zero_ext,
                                         T_field_robot, gray);
    ASSERT_GE(gt.size(), 4u) << "view " << i;

    FrameMetadata meta;
    meta.width = 1280;
    meta.height = 720;
    meta.stride = 1280;
    meta.capture_time_ns = steady_now_ns();
    const auto res =
        uncal_pipe.ProcessFrame(Frame::Borrowed(meta, gray.data(), gray.size()));
    ASSERT_TRUE(res.success);
    EXPECT_FALSE(res.calibrated_for_resolution);
    EXPECT_EQ(res.pose_trust, "uncalibrated");
    EXPECT_FALSE(res.pose.valid);
    ASSERT_GE(res.tags.size(), 4u);

    const auto cap =
        rendered_sess.AddTagDetectionsSample(res.tags, grid_spec, meta.capture_time_ns);
    ASSERT_TRUE(cap.accepted) << cap.reason;
  }

  const auto solved = rendered_sess.Solve();
  ASSERT_TRUE(solved.success) << solved.error;
  EXPECT_LT(solved.record.reproj_error_px, 0.35);
  EXPECT_EQ(solved.record.quality_label, "Good");
  EXPECT_NEAR(solved.record.camera_model.fx, true_cam.fx, 15.0);
  EXPECT_NEAR(solved.record.camera_model.fy, true_cam.fy, 15.0);
}

// ============================================================================
// 4. Multi-Camera Synthetic Rig & Fault Injection Tests
// ============================================================================

TEST(MultiCamRigTest, FourCameraRigSeesTagsAndAgreesOnBothFields) {
  FieldLayout layout_2026_welded;
  FieldLayout layout_2026_andymark;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-welded.json",
                                      kFrcAprilTagSizeM, &layout_2026_welded,
                                      &err))
      << err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-andymark.json",
                                      kFrcAprilTagSizeM, &layout_2026_andymark,
                                      &err))
      << err;
  EXPECT_EQ(layout_2026_welded.origin_convention,
            FieldOriginConvention::kFieldCenter2027);
  EXPECT_EQ(layout_2026_andymark.origin_convention,
            FieldOriginConvention::kFieldCenter2027);

  for (const auto& layout :
       {MakeDefaultDemoFieldLayout(kFrcAprilTagSizeM), layout_2026_welded,
        layout_2026_andymark}) {
    const int64_t epoch = steady_now_ns();
    const auto rig = MakeDemoRigOptions(layout, 1280, 720, 30.0, 4, epoch);
    ASSERT_EQ(rig.size(), 4u);
    EXPECT_TRUE(rig[0].auto_recenter_on_layout_change);
    if (layout.origin_convention == FieldOriginConvention::kFieldCenter2027) {
      EXPECT_LT(rig[0].center_x_m, 0.0);
    }
    EXPECT_EQ(rig[0].source.stable_key, "usb-macmini-port1");
    EXPECT_EQ(rig[1].source.stable_key, "usb-macmini-port2");
    EXPECT_EQ(rig[2].source.stable_key, "usb-macmini-port3");
    EXPECT_EQ(rig[3].source.stable_key, "usb-macmini-port4");
    EXPECT_EQ(rig[0].source.name, "front-left");
    EXPECT_EQ(rig[1].source.name, "front-right");
    EXPECT_EQ(rig[2].source.name, "rear-left");
    EXPECT_EQ(rig[3].source.name, "rear-right");

    const auto T_true =
        MakeFieldRobotPose(rig[0].center_x_m, rig[0].center_y_m, 0.05, 0.0);

    std::vector<uint8_t> gray;
    for (const auto& cam_opt : rig) {
      const auto gt = RenderFieldTagsGray8(layout, cam_opt.camera_model,
                                           cam_opt.extrinsics, T_true, gray);
      EXPECT_GE(gt.size(), 1u)
          << "layout=" << layout.name << " cam=" << cam_opt.source.name;

      PipelineConfig pcfg;
      pcfg.camera_id = cam_opt.source.camera_id;
      pcfg.camera_name = cam_opt.source.name;
      pcfg.detector.backend = "cpu";
      pcfg.detector.min_decision_margin = 15.0;
      pcfg.camera_model = cam_opt.camera_model;
      pcfg.extrinsics = cam_opt.extrinsics;
      pcfg.layout = layout;
      VisionPipeline pipe(pcfg);

      FrameMetadata meta;
      meta.width = 1280;
      meta.height = 720;
      meta.stride = 1280;
      meta.capture_time_ns = steady_now_ns();
      const auto res =
          pipe.ProcessFrame(Frame::Borrowed(meta, gray.data(), gray.size()));
      ASSERT_TRUE(res.success);
      EXPECT_TRUE(res.calibrated_for_resolution);
      ASSERT_TRUE(res.pose.valid)
          << "layout=" << layout.name << " cam=" << cam_opt.source.name;
      EXPECT_NEAR(res.pose.pose_2d.x_m, rig[0].center_x_m, 0.03)
          << layout.name << " " << cam_opt.source.name;
      EXPECT_NEAR(res.pose.pose_2d.y_m, rig[0].center_y_m, 0.03)
          << layout.name << " " << cam_opt.source.name;
      EXPECT_NEAR(res.pose.pose_2d.yaw_rad, 0.05, 0.03)
          << layout.name << " " << cam_opt.source.name;
    }
  }
}

TEST(FaultInjectionTest, CoversOsFaultsExposureHalfFpsUnknownAndSteepAngle) {
  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  auto rig = MakeDemoRigOptions(layout, 1280, 720, 60.0, 2);
  auto& fl_opts = rig[0];
  fl_opts.source.controls = CameraControls{2.5, 10.0, false, false};

  std::mutex cb_mu;
  ConnectionState last_state = ConnectionState::kConnected;
  std::mutex frame_mu;
  std::condition_variable frame_cv;
  std::optional<Frame> latest_frame;
  std::atomic<int> frame_count{0};

  SyntheticCameraSource src(fl_opts);
  EXPECT_EQ(src.stable_key(), "usb-macmini-port1");
  EXPECT_EQ(src.usb_port(), "USB-C Port 1");
  EXPECT_EQ(src.fault(), CameraFault::kNone);
  EXPECT_TRUE(src.shared_clock());
  EXPECT_TRUE(src.controls_applied());

  // 1. Half FPS fault
  {
    SyntheticFaultInjection f;
    f.fps_multiplier = 0.5;
    src.SetFaultInjection(f);
    EXPECT_DOUBLE_EQ(src.RequestedMode().fps, 60.0);
    EXPECT_DOUBLE_EQ(src.NegotiatedMode().fps, 30.0);
    EXPECT_TRUE(src.mode_mismatch());
  }

  // 2. Silently ignored / unsupported manual exposure
  {
    SyntheticFaultInjection f;
    f.ignore_manual_exposure = true;
    f.manual_exposure_supported = false;
    f.forced_actual_exposure_ms = 16.6;
    src.SetFaultInjection(f);
    EXPECT_FALSE(src.GetControlCapabilities().manual_exposure_supported);
    const auto rb = src.GetActualControls();
    EXPECT_FALSE(rb.requested.auto_exposure);
    EXPECT_TRUE(rb.actual.auto_exposure);
    EXPECT_DOUBLE_EQ(rb.actual.exposure_ms, 16.6);
    EXPECT_TRUE(rb.exposure_mismatch);
    EXPECT_FALSE(src.controls_applied());
  }

  // 3. Permission denied, Device in use, Bus dropped
  src.SetConnectionCallback([&](ConnectionState st, std::string_view) {
    std::lock_guard lock(cb_mu);
    last_state = st;
  });
  src.SetFrameCallback([&](const Frame& f) {
    std::lock_guard lock(frame_mu);
    latest_frame = f.Clone();
    frame_count.fetch_add(1, std::memory_order_relaxed);
    frame_cv.notify_all();
  });

  src.ClearFaultInjection();
  ASSERT_TRUE(src.Start());
  EXPECT_TRUE(src.IsConnected());

  auto wait_next_frame = [&]() -> Frame {
    const int before = frame_count.load(std::memory_order_relaxed);
    std::unique_lock lock(frame_mu);
    EXPECT_TRUE(frame_cv.wait_for(lock, std::chrono::seconds(2), [&] {
      return frame_count.load(std::memory_order_relaxed) > before;
    }));
    return latest_frame->Clone();
  };

  // Normal frame verifies multi_tag pose_trust & fresh frame_age_ms!
  PipelineConfig pcfg;
  pcfg.camera_name = fl_opts.source.name;
  pcfg.detector.backend = "cpu";
  pcfg.detector.min_decision_margin = 15.0;
  pcfg.camera_model = fl_opts.camera_model;
  pcfg.extrinsics = fl_opts.extrinsics;
  pcfg.layout = layout;
  VisionPipeline pipe(pcfg);

  {
    const Frame f = wait_next_frame();
    const int64_t t_before_ns = steady_now_ns();
    const auto res = pipe.ProcessFrame(f);
    const int64_t t_after_ns = steady_now_ns();
    ASSERT_TRUE(res.success);
    ASSERT_TRUE(res.pose.valid);
    EXPECT_EQ(res.pose_trust, "multi_tag");
    EXPECT_FALSE(res.is_single_tag);
    EXPECT_TRUE(res.unknown_tag_ids.empty());
    EXPECT_EQ(res.capture_time_ns, f.capture_time_ns());
    EXPECT_GE(res.frame_age_ms, 0.0);
    // frame_age_ms = (t_end - effective_capture_ns) * 1e-6, where
    // t_before_ns <= t_start <= t_end <= t_after_ns. Including
    // res.process_time_us * 1e-3 in the lower bound guarantees age includes
    // processing time (catches taking age at t_start), while the bracket
    // verifies clock domain and units independently of host speed.
    const double min_age_ms =
        static_cast<double>(t_before_ns - f.capture_time_ns()) * 1e-6 +
        res.process_time_us * 1e-3 - 1e-6;
    const double max_age_ms =
        static_cast<double>(t_after_ns - f.capture_time_ns()) * 1e-6 + 1e-6;
    EXPECT_GE(res.frame_age_ms, min_age_ms);
    EXPECT_LE(res.frame_age_ms, max_age_ms);
  }

  // 4. Unknown tags (wrong field layout)
  {
    SyntheticFaultInjection f;
    f.inject_unknown_tags = true;
    f.unknown_tag_id_offset = 50;
    src.SetFaultInjection(f);
    (void)wait_next_frame();  // skip any frame in flight
    const Frame fr = wait_next_frame();
    const auto res = pipe.ProcessFrame(fr);
    ASSERT_TRUE(res.success);
    EXPECT_FALSE(res.pose.valid);
    EXPECT_EQ(res.pose_trust, "invalid");
    EXPECT_FALSE(res.unknown_tag_ids.empty());
    EXPECT_GE(res.ToJson()["unknown_tag_ids"].size(), 1u);
  }

  // 5. Steep-angle high-ambiguity single tag (verify on both CPU and GPU/auto!)
  {
    SyntheticFaultInjection f;
    f.inject_steep_angle_tag = true;
    src.SetFaultInjection(f);
    (void)wait_next_frame();
    const Frame fr = wait_next_frame();
    for (const std::string backend : {"cpu", "auto"}) {
      PipelineConfig s_cfg = pcfg;
      s_cfg.detector.backend = backend;
      VisionPipeline s_pipe(s_cfg);
      const auto res = s_pipe.ProcessFrame(fr);
      ASSERT_TRUE(res.success) << backend;
      ASSERT_GE(res.tags.size(), 1u) << backend;
      EXPECT_EQ(res.pose_trust, "high_ambiguity")
          << "backend=" << backend
          << " ambiguity=" << res.tags[0].ambiguity
          << " pose_amb=" << res.pose.ambiguity_ratio
          << " reject=" << res.tags[0].reject_reason;
      EXPECT_FALSE(res.pose.valid) << backend;
      EXPECT_TRUE(res.is_single_tag) << backend;
    }
  }

  // 6. Extrinsics offset (camera pose disagreement)
  {
    SyntheticFaultInjection f;
    f.inject_extrinsics_offset = true;
    f.extrinsics_offset =
        CameraExtrinsics::FromXyzYprDeg(0.60, 0.0, 0.0, 15.0, 0.0, 0.0);
    src.SetFaultInjection(f);
    (void)wait_next_frame();
    const Frame fr = wait_next_frame();
    const Pose2d truth = src.LatestGroundTruthPose();
    const auto res = pipe.ProcessFrame(fr);
    ASSERT_TRUE(res.success);
    ASSERT_TRUE(res.pose.valid);
    const double pos_err =
        std::hypot(res.pose.pose_2d.x_m - truth.x_m,
                   res.pose.pose_2d.y_m - truth.y_m);
    EXPECT_GT(pos_err, 0.40);
  }

  // 7. Bus drop freezes frames & marks disconnected
  {
    SyntheticFaultInjection f;
    f.os_fault = CameraFault::kBusDropped;
    f.freeze_frames = true;
    src.SetFaultInjection(f);
    EXPECT_FALSE(src.IsConnected());
    EXPECT_EQ(src.fault(), CameraFault::kBusDropped);
    EXPECT_FALSE(src.fault_message().empty());
    std::this_thread::sleep_for(std::chrono::milliseconds(60));
    const int frozen_count = frame_count.load(std::memory_order_relaxed);
    std::this_thread::sleep_for(std::chrono::milliseconds(80));
    EXPECT_EQ(frame_count.load(std::memory_order_relaxed), frozen_count);
  }

  // 8. Permission denied & Device in use
  {
    SyntheticFaultInjection f;
    f.os_fault = CameraFault::kPermissionDenied;
    src.SetFaultInjection(f);
    EXPECT_EQ(src.fault(), CameraFault::kPermissionDenied);
    EXPECT_NE(src.fault_message().find("permission"), std::string::npos);

    f.os_fault = CameraFault::kDeviceInUse;
    src.SetFaultInjection(f);
    EXPECT_EQ(src.fault(), CameraFault::kDeviceInUse);
    EXPECT_NE(src.fault_message().find("in use"), std::string::npos);
  }

  src.Stop();
}

// ============================================================================
// 5. Pipeline Metadata Tests (frame_age_ms, single-tag low trust)
// ============================================================================

TEST(PipelineMetadataTest, FrameAgeAndSingleTagTrust) {
  // Single-tag field layout for clean single_tag_low_trust test
  FieldLayout single_layout;
  single_layout.name = "Single Tag";
  const auto demo = MakeDefaultDemoFieldLayout(0.1651);
  single_layout.tags.push_back(*demo.FindTag(2));
  single_layout.solver_layout.add_tag(2, single_layout.tags[0].T_field_tag_at,
                                      0.1651);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.50, 0.0, -14.0, 0.0);
  // 1.4m away, ~22 deg off-axis so single-tag IPPE has low ambiguity & valid pose.
  const auto T_true = MakeFieldRobotPose(4.5, 4.45, -0.30, 0.0);

  std::vector<uint8_t> gray;
  const auto gt = RenderFieldTagsGray8(single_layout, cam, ext, T_true, gray);
  ASSERT_EQ(gt.size(), 1u);

  PipelineConfig cfg;
  cfg.detector.backend = "cpu";
  cfg.detector.min_decision_margin = 15.0;
  cfg.camera_model = cam;
  cfg.extrinsics = ext;
  cfg.layout = single_layout;
  VisionPipeline pipe(cfg);

  FrameMetadata meta;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  // Backdate capture timestamp by 35 ms to verify frame_age_ms calculation.
  meta.capture_time_ns = steady_now_ns() - 35LL * 1000LL * 1000LL;
  const auto res =
      pipe.ProcessFrame(Frame::Borrowed(meta, gray.data(), gray.size()));
  ASSERT_TRUE(res.success);
  EXPECT_GE(res.frame_age_ms, 34.0);
  EXPECT_TRUE(res.calibrated_for_resolution);
  ASSERT_TRUE(res.pose.valid)
      << "tags=" << res.tags.size()
      << " trust=" << res.pose_trust
      << " json=" << res.ToJson().dump();
  EXPECT_TRUE(res.is_single_tag);
  EXPECT_EQ(res.pose_trust, "single_tag_low_trust");

  const auto j = res.ToJson();
  EXPECT_EQ(j["is_single_tag"], true);
  EXPECT_EQ(j["pose_trust"], "single_tag_low_trust");
  EXPECT_EQ(j["calibrated_for_resolution"], true);
  EXPECT_GE(j["frame_age_ms"].get<double>(), 34.0);
}

// ============================================================================
// 6. GyroHistory, Pose Sanity Gates, AprilGrid k3+Huber, Recording & UVC Tests
// ============================================================================

TEST(GyroHistoryTest, AngleWrapInterpolationExtrapolationAndStaleRejection) {
  GyroHistory hist(64);
  EXPECT_TRUE(hist.empty());
  EXPECT_FALSE(hist.InterpolateYaw(100'000'000LL).has_value());

  // Cross the +/- pi discontinuity: +3.10 rad -> -3.10 rad (shortest delta = +0.0832 rad).
  hist.AddSample(1'000'000'000LL, 3.10, 0.832);
  hist.AddSample(1'100'000'000LL, -3.10, 0.832);

  const auto mid = hist.InterpolateYaw(1'050'000'000LL);
  ASSERT_TRUE(mid.has_value());
  // Halfway across +3.10 -> -3.10 should be near +/- pi, NEVER near 0!
  EXPECT_GT(std::abs(*mid), 3.12);

  // Forward extrapolation within max_age_ns (20 ms ahead at +0.832 rad/s).
  const auto extrap = hist.InterpolateYaw(1'120'000'000LL, 200'000'000LL);
  ASSERT_TRUE(extrap.has_value());
  EXPECT_NEAR(*extrap, -3.10 + 0.832 * 0.02, 1e-4);

  // Stale beyond max_age_ns returns nullopt.
  EXPECT_FALSE(hist.InterpolateYaw(1'500'000'000LL, 200'000'000LL).has_value());
  EXPECT_FALSE(hist.InterpolateYaw(500'000'000LL, 200'000'000LL).has_value());

  // ImuPrior builder produces valid PlanarFloorHeadingPrior.
  const auto prior = hist.Interpolate(1'050'000'000LL);
  ASSERT_TRUE(prior.has_value());
  EXPECT_EQ(prior->mode, gpu_apriltags::ImuPriorMode::PlanarFloorHeadingPrior);
  EXPECT_GT(std::abs(prior->yaw_rad), 3.12);

  // Sigma scaling behavior: stationary robot at 80 ms gyro delay stays tight
  // near ~0.02 rad, whereas fast rotation scales heading uncertainty
  // proportionally with angular velocity and extrapolation delay.
  GyroHistory stationary_hist(32);
  stationary_hist.AddSample(1'000'000'000LL, 0.5, 0.0);
  const auto stationary_80ms =
      stationary_hist.Interpolate(1'080'000'000LL, 200'000'000LL, 0.02);
  ASSERT_TRUE(stationary_80ms.has_value());
  EXPECT_GE(stationary_80ms->sigma_yaw_rad, 0.02);
  EXPECT_LT(stationary_80ms->sigma_yaw_rad, 0.025);

  GyroHistory fast_hist(32);
  fast_hist.AddSample(1'000'000'000LL, 0.5, 4.0);
  const auto fresh_prior = fast_hist.Interpolate(1'010'000'000LL, 200'000'000LL, 0.02);
  const auto fast_80ms = fast_hist.Interpolate(1'080'000'000LL, 200'000'000LL, 0.02);
  const auto aged_prior = fast_hist.Interpolate(1'120'000'000LL, 200'000'000LL, 0.02);
  ASSERT_TRUE(fresh_prior.has_value());
  ASSERT_TRUE(fast_80ms.has_value());
  ASSERT_TRUE(aged_prior.has_value());
  EXPECT_GT(fast_80ms->sigma_yaw_rad, 0.25);
  EXPECT_GT(fast_80ms->sigma_yaw_rad, fresh_prior->sigma_yaw_rad);
  EXPECT_GT(aged_prior->sigma_yaw_rad, fast_80ms->sigma_yaw_rad);

  GyroHistory faster_hist(32);
  faster_hist.AddSample(1'000'000'000LL, 0.5, 8.0);
  const auto faster_80ms =
      faster_hist.Interpolate(1'080'000'000LL, 200'000'000LL, 0.02);
  ASSERT_TRUE(faster_80ms.has_value());
  EXPECT_GT(faster_80ms->sigma_yaw_rad, 1.8 * fast_80ms->sigma_yaw_rad);
  EXPECT_FALSE(fast_hist.Interpolate(1'250'000'000LL, 200'000'000LL, 0.02).has_value());
}

TEST(PoseGatesTest, RejectsAirborneTiltedAndOutOfFieldPoses) {
  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.50, 0.0, -5.0, 0.0);

  PipelineConfig cfg;
  cfg.detector.backend = "cpu";
  cfg.detector.min_decision_margin = 15.0;
  cfg.camera_model = cam;
  cfg.extrinsics = ext;
  cfg.layout = layout;
  cfg.enable_pose_sanity_gates = true;
  cfg.field_margin_m = 0.5;
  cfg.max_robot_z_m = 0.35;
  cfg.max_robot_tilt_rad = 0.35;
  VisionPipeline gated_pipe(cfg);

  PipelineConfig ungated_cfg = cfg;
  ungated_cfg.enable_pose_sanity_gates = false;
  VisionPipeline ungated_pipe(ungated_cfg);

  auto run_pose = [&](const gpu_apriltags::SE3& T_field_robot,
                      VisionPipeline& p) {
    std::vector<uint8_t> gray;
    const auto gt =
        RenderFieldTagsGray8(layout, cam, ext, T_field_robot, gray);
    EXPECT_GE(gt.size(), 2u);
    FrameMetadata meta;
    meta.width = 1280;
    meta.height = 720;
    meta.stride = 1280;
    meta.capture_time_ns = steady_now_ns();
    return p.ProcessFrame(Frame::Borrowed(meta, gray.data(), gray.size()));
  };

  // 1. Airborne robot at z = 1.05 m -> rejected by Z gate, accepted when ungated.
  const auto T_airborne = MakeFieldRobotPose(2.6, 4.0, 0.0, 1.05);
  const auto res_air = run_pose(T_airborne, gated_pipe);
  EXPECT_TRUE(res_air.success);
  EXPECT_FALSE(res_air.pose.valid);
  EXPECT_EQ(res_air.pose_trust, "invalid");
  EXPECT_NE(res_air.error_message.find("airborne"), std::string::npos);
  EXPECT_TRUE(run_pose(T_airborne, ungated_pipe).pose.valid);

  // 2. Heavily tilted robot (35 deg roll) -> rejected by tilt gate.
  gpu_apriltags::SE3 T_tilted = MakeFieldRobotPose(2.6, 4.0, 0.0, 0.0);
  T_tilted.R = EulerXYZ(35.0 * kPi / 180.0, 0.0, 0.0);
  const auto res_tilt = run_pose(T_tilted, gated_pipe);
  EXPECT_TRUE(res_tilt.success);
  EXPECT_FALSE(res_tilt.pose.valid);
  EXPECT_NE(res_tilt.error_message.find("tilt"), std::string::npos);

  // 3. Out-of-field robot (x = -1.2 m with tags placed nearby) -> rejected by bounds gate.
  FieldLayout near_origin = layout;
  near_origin.tags.clear();
  near_origin.solver_layout.clear();
  const auto R_wpi_at = WpilibTagFromAprilTagFrame();
  for (int i = 0; i < 3; ++i) {
    const auto T_wpi =
        MakeFieldRobotPose(1.0, 3.0 + i * 0.9, kPi, 0.95);
    FieldTag ft;
    ft.id = i + 1;
    ft.tag_size_m = 0.1651;
    ft.wpi_pose = Pose3d::FromSE3(T_wpi);
    ft.T_field_tag_at.R = gpu_apriltags::mat3_mul(T_wpi.R, R_wpi_at);
    ft.T_field_tag_at.t = T_wpi.t;
    near_origin.tags.push_back(ft);
    near_origin.solver_layout.add_tag(ft.id, ft.T_field_tag_at, 0.1651);
  }
  gated_pipe.UpdateFieldLayout(near_origin);
  std::vector<uint8_t> gray_oob;
  const auto T_oob = MakeFieldRobotPose(-1.2, 3.9, 0.0, 0.0);
  ASSERT_GE(
      RenderFieldTagsGray8(near_origin, cam, ext, T_oob, gray_oob).size(), 2u);
  FrameMetadata meta_oob;
  meta_oob.width = 1280;
  meta_oob.height = 720;
  meta_oob.stride = 1280;
  meta_oob.capture_time_ns = steady_now_ns();
  const auto res_oob = gated_pipe.ProcessFrame(
      Frame::Borrowed(meta_oob, gray_oob.data(), gray_oob.size()));
  EXPECT_FALSE(res_oob.pose.valid);
  EXPECT_NE(res_oob.error_message.find("field bounds"), std::string::npos);
}

TEST(PoseGatesTest, FieldCenter2027BoundsAcceptsNegativeAndRejectsOutside) {
  FieldLayout welded;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-welded.json",
                                      kFrcAprilTagSizeM, &welded, &err))
      << err;
  ASSERT_EQ(welded.origin_convention, FieldOriginConvention::kFieldCenter2027);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      760.0, 760.0, 640.0, 360.0, 1280, 720);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.26, 0.0, 0.48, 0.0, -12.0, 0.0);

  PipelineConfig cfg;
  cfg.detector.backend = "cpu";
  cfg.detector.min_decision_margin = 15.0;
  cfg.camera_model = cam;
  cfg.extrinsics = ext;
  cfg.layout = welded;
  cfg.enable_pose_sanity_gates = true;
  cfg.field_margin_m = 0.5;
  cfg.max_robot_z_m = 0.35;
  cfg.max_robot_tilt_rad = 0.35;
  VisionPipeline pipe(cfg);

  auto eval_pose = [&](const FieldLayout& fl,
                       const gpu_apriltags::SE3& T_field_robot) {
    pipe.UpdateFieldLayout(fl);
    std::vector<uint8_t> gray;
    const auto gt = RenderFieldTagsGray8(fl, cam, ext, T_field_robot, gray);
    EXPECT_GE(gt.size(), 2u);
    FrameMetadata meta;
    meta.width = 1280;
    meta.height = 720;
    meta.stride = 1280;
    meta.capture_time_ns = steady_now_ns();
    return pipe.ProcessFrame(Frame::Borrowed(meta, gray.data(), gray.size()));
  };

  // 1. Valid negative 2027 coordinates inside [-L/2, +L/2] x [-W/2, +W/2]
  //    (Red alliance zone facing Red Hub tags 9/10) -> accepted!
  const auto res_neg_valid =
      eval_pose(welded, MakeFieldRobotPose(-6.22, -0.06, 0.0, 0.0));
  ASSERT_TRUE(res_neg_valid.success);
  ASSERT_TRUE(res_neg_valid.pose.valid) << res_neg_valid.error_message;
  EXPECT_NEAR(res_neg_valid.pose.pose_2d.x_m, -6.22, 0.05);
  EXPECT_NEAR(res_neg_valid.pose.pose_2d.y_m, -0.06, 0.05);

  // Helper to build a 3-tag planar wall facing `tag_yaw_rad` on a 2027 center
  // layout so we can test boundary violations on -X, +X, and -Y edges.
  auto make_center_wall = [&](double wall_x_m, double center_y_m,
                              double tag_yaw_rad) {
    FieldLayout fl;
    fl.name = "2027 Center Edge Test Wall";
    fl.length_m = welded.length_m;
    fl.width_m = welded.width_m;
    fl.origin_convention = FieldOriginConvention::kFieldCenter2027;
    const auto R_wpi_at = WpilibTagFromAprilTagFrame();
    for (int i = 0; i < 3; ++i) {
      const double ty = center_y_m + (i - 1) * 0.65;
      const auto T_wpi =
          MakeFieldRobotPose(wall_x_m, ty, tag_yaw_rad, 0.95);
      FieldTag ft;
      ft.id = i + 1;
      ft.tag_size_m = kFrcAprilTagSizeM;
      ft.wpi_pose = Pose3d::FromSE3(T_wpi);
      ft.T_field_tag_at.R = gpu_apriltags::mat3_mul(T_wpi.R, R_wpi_at);
      ft.T_field_tag_at.t = T_wpi.t;
      fl.tags.push_back(ft);
      fl.solver_layout.add_tag(ft.id, ft.T_field_tag_at, kFrcAprilTagSizeM);
    }
    return fl;
  };

  // 2. Beyond -(L/2 + margin) = -8.7705 m -> rejected!
  const auto neg_x_wall = make_center_wall(-6.9, 0.0, std::numbers::pi);
  const auto res_neg_x_oob =
      eval_pose(neg_x_wall, MakeFieldRobotPose(-9.1, 0.0, 0.0, 0.0));
  EXPECT_FALSE(res_neg_x_oob.pose.valid);
  EXPECT_NE(res_neg_x_oob.error_message.find("field bounds"),
            std::string::npos);

  // 3. Beyond +(L/2 + margin) = +8.7705 m -> rejected!
  const auto pos_x_wall = make_center_wall(6.9, 0.0, 0.0);
  const auto res_pos_x_oob = eval_pose(
      pos_x_wall, MakeFieldRobotPose(9.1, 0.0, std::numbers::pi, 0.0));
  EXPECT_FALSE(res_pos_x_oob.pose.valid);
  EXPECT_NE(res_pos_x_oob.error_message.find("field bounds"),
            std::string::npos);

  // 4. Beyond -(W/2 + margin) = -4.5345 m -> rejected!
  const auto neg_y_wall = make_center_wall(-1.0, -4.9, std::numbers::pi);
  const auto res_neg_y_oob =
      eval_pose(neg_y_wall, MakeFieldRobotPose(-3.2, -4.9, 0.0, 0.0));
  EXPECT_FALSE(res_neg_y_oob.pose.valid);
  EXPECT_NE(res_neg_y_oob.error_message.find("field bounds"),
            std::string::npos);
}

TEST(CalibrationSessionTest, AprilGridK3LivePreviewAndOutlierRejection) {
  const auto true_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      720.0, 722.0, 644.0, 356.0, 1280, 720, -0.14, 0.045, 0.0005, -0.0004,
      -0.012);

  CalibrationSessionOptions opts;
  opts.camera_key = "usb-ov9281-port1";
  opts.width = 1280;
  opts.height = 720;
  opts.distortion_model = gpu_apriltags::DistortionModel::BrownConrady;
  opts.board_type = "aprilgrid";
  opts.cols = 4;
  opts.rows = 3;
  opts.tag_size_m = 0.10;
  opts.tag_spacing_ratio = 0.3;
  opts.first_tag_id = 0;

  CalibrationSession sess;
  sess.Start(opts);

  // Verify live preview tracking against board tags.
  std::vector<TagDetection> fake_dets;
  for (int id = 0; id < 4; ++id) {
    TagDetection d;
    d.tag_id = id;
    d.hamming = 0;
    fake_dets.push_back(d);
  }
  sess.UpdateLivePreview(fake_dets);
  EXPECT_TRUE(sess.live_board_detected());
  EXPECT_EQ(sess.live_matched_tags(), 4u);
  EXPECT_EQ(sess.live_matched_corners(), 16u);
  const auto st_json = sess.StatusJson();
  EXPECT_EQ(st_json["distortion_model"], "brown_conrady");
  EXPECT_EQ(st_json["board_spec"]["board_type"], "aprilgrid");
  EXPECT_EQ(st_json["board_spec"]["cols"], 4);
  EXPECT_EQ(st_json["board_spec"]["rows"], 3);
  EXPECT_EQ(st_json["live_board_detected"], true);
  EXPECT_EQ(st_json["live_matched_corners"], 16);

  // Feed 14 clean frames + 2 heavily corrupted outlier frames (18 px error).
  std::mt19937_64 rng(9001);
  const auto board = sess.board_spec();
  for (int i = 0; i < 16; ++i) {
    const int r = (i % 3) - 1;
    const int c = ((i / 3) % 3) - 1;
    const double tz = (i % 3 == 0) ? 0.72 : (i % 3 == 1 ? 1.05 : 1.55);
    gpu_apriltags::SE3 T;
    T.R = EulerXYZ((r * 18.0 + (i % 2 ? 12.0 : -10.0)) * kPi / 180.0,
                   (-c * 22.0 + (i % 2 ? -8.0 : 12.0)) * kPi / 180.0,
                   ((i % 5) - 2) * 0.08);
    T.t = {c * 0.34 * tz, r * 0.20 * tz, tz};
    auto sample = ProjectBoardSample(board, true_cam, T, 0.10, rng);
    if (i == 5 || i == 11) {
      // Corrupt 2 outlier frames cleanly (simulating severe motion blur / bad decode).
      for (size_t p = 0; p < sample.points.size(); ++p) {
        sample.points[p].img_u_px += (p % 2 == 0) ? 18.0 : -15.0;
        sample.points[p].img_v_px += (p % 3 == 0) ? -14.0 : 16.0;
      }
    }
    ASSERT_TRUE(sess.AddFrameSample(sample).accepted) << "frame " << i;
  }

  const auto solved = sess.Solve();
  ASSERT_TRUE(solved.success) << solved.error;
  EXPECT_GE(solved.outliers_rejected, 2u);
  EXPECT_LT(solved.record.reproj_error_px, 0.35);
  EXPECT_EQ(solved.record.quality_label, "Good");
  EXPECT_NEAR(solved.record.camera_model.fx, true_cam.fx, 8.0);
  EXPECT_NEAR(solved.record.camera_model.k1, true_cam.k1, 0.02);
  EXPECT_NEAR(solved.record.camera_model.k3, true_cam.k3, 0.04);
  EXPECT_EQ(solved.per_view_reproj_error_px.size(), solved.samples_used);
  const auto solved_status = sess.StatusJson();
  ASSERT_TRUE(solved_status["last_result"].contains("per_view_errors_px"));
  EXPECT_EQ(solved_status["last_result"]["per_view_errors_px"].size(),
            solved.samples_used);
}

TEST(CalibrationSessionTest, RefusesIncompleteCoverageAndCapsSingleTagQuality) {
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      800.0, 800.0, 640.0, 360.0, 1280, 720);
  const auto board = CalibrationBoardSpec::MakeSingleTag(0.1651);
  // MakeAprilGrid(1,1) produces a 1-tag board spec for ProjectBoardSample.
  const auto single_grid = CalibrationBoardSpec::MakeAprilGrid(1, 1, 0.1651, 0.05, 0);

  CalibrationSessionOptions opts;
  opts.camera_key = "usb-single";
  opts.width = 1280;
  opts.height = 720;
  opts.board_type = "single_tag";
  opts.tag_size_m = 0.1651;
  CalibrationSession sess;
  sess.Start(opts);

  std::mt19937_64 rng(555);
  // Capture only 6 samples (below min_samples = 12) -> Solve() must refuse!
  for (int i = 0; i < 6; ++i) {
    gpu_apriltags::SE3 T;
    T.R = EulerXYZ(0.3, -0.25, 0.1 * i);
    T.t = {0.0, 0.0, 1.0};
    ASSERT_TRUE(sess.AddFrameSample(
                    ProjectBoardSample(single_grid, cam, T, 0.05, rng))
                    .accepted);
  }
  EXPECT_FALSE(sess.ready_to_solve());
  const auto refused = sess.Solve();
  EXPECT_FALSE(refused.success);
  EXPECT_TRUE(sess.IsActive());  // Stays in capturing state so user can add more

  // Complete full 3x3 + scale + skew coverage with single_tag board ->
  // Solve succeeds, but single_tag quality must NEVER be "Good" or "Fair".
  const CalibrationBoardSpec& active_spec = board;
  (void)active_spec;
  struct ViewPose { double tx, ty, tz, rx, ry, rz; };
  const std::vector<ViewPose> more_views = {
      {-0.55, -0.30, 1.15,  22.0,  26.0,  4.0},
      { 0.00, -0.30, 1.15,  25.0,   4.0, -4.0},
      { 0.55, -0.30, 1.15,  20.0, -26.0,  5.0},
      {-0.58,  0.00, 1.15,  -6.0,  28.0, -4.0},
      { 0.58,  0.00, 1.15,   8.0, -28.0,  4.0},
      {-0.55,  0.30, 1.15, -24.0,  24.0, -5.0},
      { 0.00,  0.30, 1.15, -26.0,  -4.0,  4.0},
      { 0.55,  0.30, 1.15, -22.0, -24.0,  6.0},
      { 0.00,  0.00, 0.35,  20.0, -18.0,  8.0},
      { 0.00,  0.00, 2.20, -18.0,  22.0, -6.0},
  };
  for (const auto& v : more_views) {
    gpu_apriltags::SE3 T;
    T.R = EulerXYZ(v.rx * kPi / 180.0, v.ry * kPi / 180.0, v.rz * kPi / 180.0);
    T.t = {v.tx, v.ty, v.tz};
    ASSERT_TRUE(sess.AddFrameSample(
                    ProjectBoardSample(single_grid, cam, T, 0.05, rng))
                    .accepted);
  }
  ASSERT_TRUE(sess.ready_to_solve());
  CameraConfigEntry single_target;
  single_target.stable_key = "usb-single";
  CalibrationRecord prior_good;
  prior_good.camera_model = cam;
  prior_good.camera_model.fx = 795.0;
  prior_good.reproj_error_px = 0.19;
  prior_good.quality_label = "Good";
  single_target.calibrations["1280x720"] = prior_good;

  const auto single_solved = sess.Solve(&single_target);
  ASSERT_TRUE(single_solved.success) << single_solved.error;
  EXPECT_EQ(single_solved.record.quality_label, "Poor");
  EXPECT_FALSE(single_solved.applied_to_config);
  EXPECT_FALSE(single_solved.apply_rejected_reason.empty());
  const auto* still_good = single_target.FindCalibration(1280, 720);
  ASSERT_NE(still_good, nullptr);
  EXPECT_DOUBLE_EQ(still_good->camera_model.fx, 795.0);
  EXPECT_EQ(still_good->quality_label, "Good");
  const auto single_status = sess.StatusJson();
  EXPECT_EQ(single_status["applied_to_config"], false);
  EXPECT_FALSE(single_status["apply_rejected_reason"].get<std::string>().empty());
}

TEST(CalibrationSessionTest, Caps1x1AprilGridAndRejectsFoldingDistortion) {
  // 1. A 1x1 AprilGrid (board_type == "aprilgrid", cols=1, rows=1) is
  //    equivalent to a single tag and must also be capped at "Poor".
  {
    const auto cam = gpu_apriltags::CameraModel::make_pinhole(
        800.0, 800.0, 640.0, 360.0, 1280, 720);
    CalibrationSessionOptions opts;
    opts.camera_key = "usb-aprilgrid-1x1";
    opts.width = 1280;
    opts.height = 720;
    opts.board_type = "aprilgrid";
    opts.cols = 1;
    opts.rows = 1;
    opts.tag_size_m = 0.1651;
    opts.tag_spacing_ratio = 0.3;
    opts.first_tag_id = 0;

    CalibrationSession sess;
    sess.Start(opts);
    const auto board = sess.board_spec();
    ASSERT_EQ(board.tags.size(), 1u);

    std::mt19937_64 rng(777);
    struct ViewPose { double tx, ty, tz, rx, ry, rz; };
    const std::vector<ViewPose> views = {
        {-0.55, -0.30, 1.15,  22.0,  26.0,  4.0},
        { 0.00, -0.30, 1.15,  25.0,   4.0, -4.0},
        { 0.55, -0.30, 1.15,  20.0, -26.0,  5.0},
        {-0.58,  0.00, 1.15,  -6.0,  28.0, -4.0},
        { 0.00,  0.00, 1.15,   4.0,  -4.0,  2.0},
        { 0.58,  0.00, 1.15,   8.0, -28.0,  4.0},
        {-0.55,  0.30, 1.15, -24.0,  24.0, -5.0},
        { 0.00,  0.30, 1.15, -26.0,  -4.0,  4.0},
        { 0.55,  0.30, 1.15, -22.0, -24.0,  6.0},
        { 0.00,  0.00, 0.35,  20.0, -18.0,  8.0},
        { 0.00,  0.00, 1.65, -15.0,  18.0, -5.0},
        { 0.00,  0.00, 2.20, -18.0,  22.0, -6.0},
    };
    for (const auto& v : views) {
      gpu_apriltags::SE3 T;
      T.R = EulerXYZ(v.rx * kPi / 180.0, v.ry * kPi / 180.0, v.rz * kPi / 180.0);
      T.t = {v.tx, v.ty, v.tz};
      ASSERT_TRUE(
          sess.AddFrameSample(ProjectBoardSample(board, cam, T, 0.03, rng))
              .accepted);
    }
    ASSERT_TRUE(sess.ready_to_solve());
    const auto solved = sess.Solve();
    ASSERT_TRUE(solved.success) << solved.error;
    EXPECT_LT(solved.record.reproj_error_px, 0.5);
    EXPECT_EQ(solved.record.quality_label, "Poor");
  }

  // 2. Folding Brown-Conrady distortion fit must be rejected by
  //    ValidateNonFoldingCameraModel rather than returning success.
  {
    const auto folding_cam = gpu_apriltags::CameraModel::make_brown_conrady(
        600.0, 600.0, 640.0, 360.0, 1280, 720, -0.35, -0.10, 0.0, 0.0);
    CalibrationSessionOptions opts;
    opts.camera_key = "usb-folding-distortion";
    opts.width = 1280;
    opts.height = 720;
    opts.distortion_model = gpu_apriltags::DistortionModel::BrownConrady;
    opts.board_type = "aprilgrid";
    opts.cols = 4;
    opts.rows = 3;
    opts.tag_size_m = 0.08;
    opts.tag_spacing_ratio = 0.25;
    opts.first_tag_id = 0;

    CalibrationSession sess;
    sess.Start(opts);
    const auto board = sess.board_spec();
    std::mt19937_64 rng(888);
    for (int i = 0; i < 15; ++i) {
      const int r = (i % 3) - 1;
      const int c = ((i / 3) % 3) - 1;
      const double tz = (i % 3 == 0) ? 0.85 : (i % 3 == 1 ? 1.15 : 1.50);
      gpu_apriltags::SE3 T;
      T.R = EulerXYZ((r * 16.0 + (i % 2 ? 10.0 : -8.0)) * kPi / 180.0,
                     (-c * 20.0 + (i % 2 ? -8.0 : 10.0)) * kPi / 180.0,
                     ((i % 5) - 2) * 0.08);
      T.t = {c * 0.42 * tz, r * 0.24 * tz, tz};
      ASSERT_TRUE(
          sess.AddFrameSample(
                  ProjectBoardSample(board, folding_cam, T, 0.02, rng))
              .accepted)
          << "frame " << i;
    }
    ASSERT_TRUE(sess.ready_to_solve());
    const auto solved = sess.Solve();
    EXPECT_FALSE(solved.success);
    EXPECT_FALSE(solved.error.empty());
  }
}

TEST(RecordingTest, ThreadSafePruneStartupScanAndDelete) {
  const auto tmp_dir = UniqueTestTempDir("vision_rec_prune_test");
  std::filesystem::remove_all(tmp_dir);

  FrameMetadata meta;
  meta.width = 64;
  meta.height = 64;
  meta.stride = 64;
  meta.format = PixelFormat::kGray8;
  std::vector<uint8_t> pixels(64 * 64, 128);

  FrameResult res;
  res.width = 64;
  res.height = 64;
  res.success = true;
  PipelineConfig cfg;
  cfg.camera_name = "front-left";

  // 1. Concurrent multi-thread writes + FIFO pruning under a tight budget (~20 KB).
  // Each 64x64 BMP (~5.2 KB) + JSON (~0.9 KB) ≈ 6.1 KB -> budget holds ~3 pairs.
  FrameRecorder rec({.output_dir = tmp_dir, .max_bytes = 20000});
  std::vector<std::thread> writers;
  for (int t = 0; t < 4; ++t) {
    writers.emplace_back([&, t]() {
      for (int i = 0; i < 3; ++i) {
        FrameMetadata m = meta;
        m.capture_time_ns = 1'000'000LL * (t * 10 + i + 1);
        Frame f = Frame::Borrowed(m, pixels.data(), pixels.size());
        rec.WriteNow(f, res, cfg, "snap");
      }
    });
  }
  for (auto& th : writers) th.join();

  EXPECT_LE(rec.bytes_written(), 20000u);
  const auto entries = LoadRecordedFrames(tmp_dir);
  ASSERT_GE(entries.size(), 1u);
  EXPECT_LE(entries.size(), 4u);

  // 2. New FrameRecorder scans existing directory on startup.
  FrameRecorder restarted({.output_dir = tmp_dir, .max_bytes = 20000});
  EXPECT_EQ(restarted.frames_written(), entries.size());
  EXPECT_GT(restarted.bytes_written(), 0u);

  // 3. DeleteRecording rejects path traversal and deletes valid entry cleanly.
  EXPECT_FALSE(restarted.DeleteRecording("../escape"));
  EXPECT_FALSE(restarted.DeleteRecording("sub/file.bmp"));
  const uint64_t bytes_before = restarted.bytes_written();
  ASSERT_TRUE(restarted.DeleteRecording(entries[0].id));
  EXPECT_LT(restarted.bytes_written(), bytes_before);
  EXPECT_EQ(LoadRecordedFrames(tmp_dir).size(), entries.size() - 1);

  std::filesystem::remove_all(tmp_dir);
}

TEST(RecordingTest, AsyncMaybeRecordSeparatesCamerasAndDrainsOnDestroy) {
  const auto tmp_dir = UniqueTestTempDir("vision_rec_async_test");
  std::filesystem::remove_all(tmp_dir);

  FrameMetadata meta;
  meta.width = 64;
  meta.height = 64;
  meta.stride = 64;
  meta.format = PixelFormat::kGray8;
  meta.capture_time_ns = 123'456'789LL;
  std::vector<uint8_t> pixels(64 * 64, 100);
  Frame f = Frame::Owned(meta, pixels);

  FrameResult res;
  res.width = 64;
  res.height = 64;
  res.success = true;

  PipelineConfig cfg_left;
  cfg_left.camera_id = 0;
  cfg_left.camera_name = "front-left";
  PipelineConfig cfg_right;
  cfg_right.camera_id = 1;
  cfg_right.camera_name = "front-right";

  {
    FrameRecorder rec({.output_dir = tmp_dir, .sample_hz = 10.0});
    EXPECT_TRUE(rec.MaybeRecord(f, res, cfg_left));
    EXPECT_TRUE(rec.MaybeRecord(f, res, cfg_right));
    // Destructor must drain & join the async writer thread cleanly.
  }

  const auto entries = LoadRecordedFrames(tmp_dir);
  ASSERT_EQ(entries.size(), 2u);
  EXPECT_NE(entries[0].id.find("front_"), std::string::npos);
  EXPECT_NE(entries[0].id, entries[1].id);
  std::filesystem::remove_all(tmp_dir);
}

TEST(RecordingTest, RestartDoesNotOverwriteExistingStemOrDriftCounts) {
  const auto tmp_dir =
      UniqueTestTempDir("vision_rec_restart_collision_test");
  std::filesystem::remove_all(tmp_dir);

  FrameMetadata meta;
  meta.width = 64;
  meta.height = 64;
  meta.stride = 64;
  meta.format = PixelFormat::kGray8;
  meta.capture_time_ns = 987'654'321LL;
  std::vector<uint8_t> pixels(64 * 64, 110);
  Frame f = Frame::Owned(meta, pixels);

  FrameResult res;
  res.width = 64;
  res.height = 64;
  res.success = true;

  PipelineConfig cfg;
  cfg.camera_id = 0;
  cfg.camera_name = "front-left";

  uint64_t bytes_after_first = 0;
  {
    FrameRecorder rec1({.output_dir = tmp_dir, .max_bytes = 1024 * 1024});
    ASSERT_TRUE(rec1.WriteNow(f, res, cfg, "sampled"));
    ASSERT_TRUE(rec1.WriteNow(f, res, cfg, "sampled"));
    EXPECT_EQ(rec1.frames_written(), 2u);
    bytes_after_first = rec1.bytes_written();
  }

  ASSERT_EQ(LoadRecordedFrames(tmp_dir).size(), 2u);

  {
    FrameRecorder rec2({.output_dir = tmp_dir, .max_bytes = 1024 * 1024});
    EXPECT_EQ(rec2.frames_written(), 2u);
    EXPECT_EQ(rec2.bytes_written(), bytes_after_first);
    ASSERT_TRUE(rec2.WriteNow(f, res, cfg, "sampled"));
    ASSERT_TRUE(rec2.WriteNow(f, res, cfg, "sampled"));
    EXPECT_EQ(rec2.frames_written(), 4u);
    EXPECT_GT(rec2.bytes_written(), bytes_after_first);
  }

  const auto entries = LoadRecordedFrames(tmp_dir);
  EXPECT_EQ(entries.size(), 4u);
  std::filesystem::remove_all(tmp_dir);
}

TEST(V4L2SourceTest, DhtLessMjpegDecodesWithPjpegMjpegFlag) {
  // Minimal baseline 8x8 grayscale JPEG (SOI, DQT, SOF0, SOS, 1 MCU, EOI)
  // WITHOUT any DHT (0xFFC4) segment — typical UVC MJPEG webcam payload.
  static constexpr uint8_t kDhtLessMjpeg[] = {
      // SOI
      0xFF, 0xD8,
      // DQT (67 bytes: len=67, pq=0, tq=0, 64x table=1)
      0xFF, 0xDB, 0x00, 0x43, 0x00,
      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
      1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
      // SOF0 (11 bytes: 8-bit, 8x8, 1 component id=1 hv=0x11 tq=0)
      0xFF, 0xC0, 0x00, 0x0B, 0x08, 0x00, 0x08, 0x00, 0x08, 0x01,
      0x01, 0x11, 0x00,
      // SOS (8 bytes: 1 component id=1 td=0 ta=0, Ss=0, Se=63, AhAl=0)
      0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00,
      // Entropy coded DC=0 (00) + EOB (1010) padded with 1s -> 0x2B
      0x2B,
      // EOI
      0xFF, 0xD9,
  };
  std::vector<uint8_t> buf(std::begin(kDhtLessMjpeg), std::end(kDhtLessMjpeg));

  int err_no_flag = 0;
  pjpeg_t* pj_fail = pjpeg_create_from_buffer(
      buf.data(), static_cast<int>(buf.size()), 0, &err_no_flag);
  if (pj_fail) pjpeg_destroy(pj_fail);
  EXPECT_NE(err_no_flag, 0);

  int err_mjpeg = 0;
  pjpeg_t* pj_ok = pjpeg_create_from_buffer(
      buf.data(), static_cast<int>(buf.size()), PJPEG_MJPEG, &err_mjpeg);
  ASSERT_EQ(err_mjpeg, 0);
  ASSERT_NE(pj_ok, nullptr);
  image_u8_t* img = pjpeg_to_u8_baseline(pj_ok);
  ASSERT_NE(img, nullptr);
  EXPECT_EQ(img->width, 8);
  EXPECT_EQ(img->height, 8);
  image_u8_destroy(img);
  pjpeg_destroy(pj_ok);
}

#if defined(__linux__)
TEST(V4L2SourceTest, FailedOpenJoinsThreadCleanlyOnStopAndRestart) {
  CameraSourceConfig cfg;
  cfg.device_path = "/dev/nonexistent_v4l2_device_for_test";
  cfg.name = "missing-cam";
  cfg.width = 640;
  cfg.height = 480;
  cfg.fps = 30.0;

  auto src = CreatePlatformCameraSource(cfg);
  ASSERT_NE(src, nullptr);
  ASSERT_TRUE(src->Start());
  for (int i = 0; i < 100 && src->fault() == CameraFault::kNone; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(src->fault(), CameraFault::kBusDropped);
  EXPECT_FALSE(src->IsRunning());

  // Calling Start() again after RunLoop() exited early must join the old
  // thread cleanly rather than invoking std::terminate().
  ASSERT_TRUE(src->Start());
  for (int i = 0; i < 100 && src->IsRunning(); ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  EXPECT_EQ(src->fault(), CameraFault::kBusDropped);

  // Stop() and destruction must join the exited worker thread cleanly.
  src->Stop();
  src.reset();
}
#endif

#if defined(__APPLE__)
TEST(UvcMacosTest, ParsesAVFoundationUniqueIdAndFailsGracefullyForNonUvc) {
  const auto full = ParseAVFoundationUniqueId("0x142000000c456366");
  EXPECT_TRUE(full.has_location);
  EXPECT_TRUE(full.has_vid_pid);
  EXPECT_EQ(full.location_id, 0x14200000u);
  EXPECT_EQ(full.vendor_id, 0x0c45u);
  EXPECT_EQ(full.product_id, 0x6366u);

  const auto short_loc = ParseAVFoundationUniqueId("0x11000000c456366");
  EXPECT_TRUE(short_loc.has_location);
  EXPECT_TRUE(short_loc.has_vid_pid);
  EXPECT_EQ(short_loc.location_id, 0x01100000u);
  EXPECT_EQ(short_loc.vendor_id, 0x0c45u);
  EXPECT_EQ(short_loc.product_id, 0x6366u);

  const auto non_uvc = ParseAVFoundationUniqueId("FaceTime-HD-BuiltIn");
  EXPECT_FALSE(non_uvc.has_location);
  EXPECT_FALSE(non_uvc.has_vid_pid);

  MacUvcController ctrl;
  EXPECT_FALSE(ctrl.OpenForUniqueId("FaceTime-HD-BuiltIn"));
  EXPECT_FALSE(ctrl.is_open());
  const auto caps = ctrl.QueryCapabilities();
  EXPECT_FALSE(caps.manual_exposure_supported);
  EXPECT_FALSE(caps.manual_gain_supported);
}

TEST(UvcMacosTest, ParsesBmControlsAndFormatsAccurateCapabilityNotes) {
  // Build a synthetic USB configuration descriptor matching real HRY camera:
  // VC interface 0, Camera Terminal unit 1 (bmControls: AE Mode + Exposure Abs),
  // Processing Unit unit 2 (bmControls: 0x7f, 0x15 -> bit 9 Gain = 0!).
  std::vector<uint8_t> hry_desc = {
      // Standard Interface Descriptor (9 bytes): if=0, class=0x0E (Video), sub=0x01 (VC)
      9, 0x04, 0, 0, 0, 0x0E, 0x01, 0x00, 0,
      // CS_INTERFACE VC_INPUT_TERMINAL (18 bytes): id=1, ITT_CAMERA=0x0201,
      // bControlSize=3, bmControls={0x0A, 0x00, 0x00} (bit 1 AE Mode + bit 3 Exp Abs)
      18, 0x24, 0x02, 1, 0x01, 0x02, 0, 0, 0, 0, 0, 0, 0, 0, 3, 0x0A, 0x00, 0x00,
      // CS_INTERFACE VC_PROCESSING_UNIT (11 bytes): id=2, src=1, maxMult=0,
      // bControlSize=2, bmControls={0x7F, 0x15} (bit 9 Gain = 0!)
      11, 0x24, 0x05, 2, 1, 0, 0, 2, 0x7F, 0x15, 0x00,
  };
  const auto hry = ParseUvcConfigDescriptor(hry_desc.data(), hry_desc.size());
  EXPECT_TRUE(hry.has_vc_interface);
  EXPECT_EQ(hry.vc_interface, 0u);
  EXPECT_TRUE(hry.has_ct);
  EXPECT_EQ(hry.ct_unit_id, 1u);
  EXPECT_TRUE(hry.ct_ae_mode_advertised);
  EXPECT_TRUE(hry.ct_exposure_abs_advertised);
  EXPECT_TRUE(hry.has_pu);
  EXPECT_EQ(hry.pu_unit_id, 2u);
  EXPECT_FALSE(hry.pu_gain_advertised);

  // Now flip PU bit 9 (0x15 | 0x02 = 0x17) -> Gain advertised (e.g. OV9281).
  hry_desc[hry_desc.size() - 2] = 0x17;
  const auto ov = ParseUvcConfigDescriptor(hry_desc.data(), hry_desc.size());
  EXPECT_TRUE(ov.pu_gain_advertised);

  // Truncated / empty descriptors must parse safely with all flags false.
  const auto empty = ParseUvcConfigDescriptor(nullptr, 0);
  EXPECT_FALSE(empty.has_vc_interface);
  EXPECT_FALSE(empty.pu_gain_advertised);
  std::vector<uint8_t> truncated = {9, 0x04, 0, 0, 0, 0x0E, 0x01, 0, 0,
                                    9, 0x24, 0x05, 2, 1, 0, 0, 4, 0xFF};
  const auto bad = ParseUvcConfigDescriptor(truncated.data(), truncated.size());
  EXPECT_TRUE(bad.has_pu);
  EXPECT_FALSE(bad.pu_gain_advertised);

  // Accurate capability notice text (must never claim gain when unsupported!).
  ControlCapabilities exp_only;
  exp_only.manual_exposure_supported = true;
  exp_only.manual_gain_supported = false;
  exp_only.min_exposure_ms = 5.0;
  exp_only.max_exposure_ms = 1000.0;
  const std::string exp_note = FormatUvcCapabilitiesNotes(exp_only);
  EXPECT_NE(exp_note.find("5.0-1000.0 ms"), std::string::npos) << exp_note;
  EXPECT_NE(exp_note.find("gain not advertised"), std::string::npos) << exp_note;

  ControlCapabilities both = exp_only;
  both.manual_gain_supported = true;
  both.min_gain = 0.0;
  both.max_gain = 100.0;
  const std::string both_note = FormatUvcCapabilitiesNotes(both);
  EXPECT_NE(both_note.find("5.0-1000.0 ms"), std::string::npos) << both_note;
  EXPECT_NE(both_note.find("gain 0-100"), std::string::npos) << both_note;

  ControlCapabilities neither;
  neither.manual_exposure_supported = false;
  neither.manual_gain_supported = false;
  const std::string none_note = FormatUvcCapabilitiesNotes(neither);
  EXPECT_NE(none_note.find("remain automatic"), std::string::npos) << none_note;
}
#endif

// ============================================================================
// 7. P1-M3 Core Fixes: max_hamming=3, Single-Tag Ambiguity Warning vs Reject,
//    Partial Config Preservation
// ============================================================================

TEST(DetectorSettingsTest, MaxHammingAllowsThreeInPatchAndPipeline) {
  DetectorSettings ds;
  ds.ApplyJsonPatch(nlohmann::json{{"max_hamming", 3}});
  EXPECT_EQ(ds.max_hamming, 3);
  ds.ApplyJsonPatch(nlohmann::json{{"max_hamming", 99}});
  EXPECT_EQ(ds.max_hamming, 3);
  ds.ApplyJsonPatch(nlohmann::json{{"max_hamming", -2}});
  EXPECT_EQ(ds.max_hamming, 0);

  struct MockHammingBackend final : public DetectorBackend {
    int injected_hamming{3};
    std::string name() const override { return "mock-hamming"; }
    bool is_gpu() const override { return false; }
    BackendDetectionOutput Detect(
        const uint8_t*, uint32_t, uint32_t, uint32_t,
        const gpu_apriltags::CameraModel&) override {
      BackendDetectionOutput out;
      TagDetection td;
      td.tag_id = 1;
      td.hamming = injected_hamming;
      td.decision_margin = 50.0;
      td.corners_px = {{{590.0, 410.0},
                        {690.0, 410.0},
                        {690.0, 310.0},
                        {590.0, 310.0}}};
      td.center_px = {640.0, 360.0};
      out.tags.push_back(std::move(td));
      return out;
    }
    void UpdateSettings(const DetectorSettings&) override {}
  };

  auto layout = MakeDefaultDemoFieldLayout(0.1651);
  PipelineConfig cfg;
  cfg.camera_model = gpu_apriltags::CameraModel::make_pinhole(
      800.0, 800.0, 640.0, 360.0, 1280, 720);
  cfg.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.50, 0.0, 0.0, 0.0);
  cfg.layout = layout;
  cfg.calibrated = false;  // Check hamming gate directly without pose solving.
  cfg.detector.max_hamming = 3;

  VisionPipeline pipe(cfg, std::make_shared<MockHammingBackend>());
  FrameMetadata meta;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  Frame frame = Frame::Owned(meta, std::vector<uint8_t>(1280 * 720, 128));

  const auto res_ok = pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_ok.success);
  ASSERT_EQ(res_ok.tags.size(), 1u);
  EXPECT_NE(res_ok.tags[0].reject_reason, "hamming");

  DetectorSettings clamp2 = cfg.detector;
  clamp2.max_hamming = 2;
  pipe.UpdateDetectorSettings(clamp2);
  const auto res_rej = pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_rej.success);
  ASSERT_EQ(res_rej.tags.size(), 1u);
  EXPECT_EQ(res_rej.tags[0].reject_reason, "hamming");
}

TEST(PipelineMetadataTest, SingleTagAmbiguityWarningVsHardRejectThreshold) {
  FieldLayout single_layout;
  single_layout.name = "Single Tag";
  const auto demo = MakeDefaultDemoFieldLayout(0.1651);
  const FieldTag* tag2 = demo.FindTag(2);
  ASSERT_NE(tag2, nullptr);
  single_layout.tags.push_back(*tag2);
  single_layout.solver_layout.add_tag(2, tag2->T_field_tag_at, 0.1651);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.50, 0.0, -5.0, 0.0);
  const auto T_true = MakeFieldRobotPose(4.5, 4.1, 0.05, 0.0);
  const auto T_cam_tag =
      (T_true.compose(ext.ToRobotFromCamera())).inverse().compose(
          tag2->T_field_tag_at);

  const double h = 0.5 * tag2->tag_size_m;
  const std::array<gpu_apriltags::Vec3, 4> obj_corners = {{
      {-h, h, 0.0},
      {h, h, 0.0},
      {h, -h, 0.0},
      {-h, -h, 0.0},
  }};
  std::array<std::array<double, 2>, 4> base_px{};
  for (size_t i = 0; i < 4; ++i) {
    const auto pr = cam.project(T_cam_tag.transform_point(obj_corners[i]));
    ASSERT_TRUE(pr.valid);
    base_px[i] = {pr.u, pr.v};
  }

  auto ambiguity_for_delta = [&](double delta_px,
                                 std::array<std::array<double, 2>, 4>& out_c) {
    out_c = base_px;
    out_c[0][0] += delta_px;
    out_c[2][1] -= delta_px;
    gpu_apriltags::TagObservation obs;
    obs.tag_id = 2;
    obs.tag_size_m = tag2->tag_size_m;
    obs.corners = out_c;
    obs.set_isotropic_sigma(0.5);
    const auto res = gpu_apriltags::solve_single_tag(obs, cam);
    return res.valid ? res.ambiguity_ratio : -1.0;
  };

  auto find_delta_for_range = [&](double lo_amb, double hi_amb) {
    std::array<std::array<double, 2>, 4> corners{};
    for (double d = 0.0; d <= 12.0; d += 0.05) {
      const double amb = ambiguity_for_delta(d, corners);
      if (amb >= lo_amb && amb <= hi_amb) {
        return std::make_pair(amb, corners);
      }
    }
    return std::make_pair(-1.0, corners);
  };

  const auto [amb_warn, warn_corners] = find_delta_for_range(0.17, 0.23);
  ASSERT_GT(amb_warn, 0.15) << "failed to bracket warning ambiguity";
  ASSERT_LE(amb_warn, 0.25);

  const auto [amb_rej, rej_corners] = find_delta_for_range(0.26, 0.45);
  ASSERT_GT(amb_rej, 0.25) << "failed to bracket rejection ambiguity";

  struct FixedCornerBackend final : public DetectorBackend {
    std::array<std::array<double, 2>, 4> corners{};
    std::string name() const override { return "fixed-corner-mock"; }
    bool is_gpu() const override { return false; }
    BackendDetectionOutput Detect(
        const uint8_t*, uint32_t, uint32_t, uint32_t,
        const gpu_apriltags::CameraModel&) override {
      BackendDetectionOutput out;
      TagDetection td;
      td.tag_id = 2;
      td.decision_margin = 50.0;
      td.corners_px = corners;
      td.center_px = {0.25 * (corners[0][0] + corners[1][0] + corners[2][0] +
                              corners[3][0]),
                      0.25 * (corners[0][1] + corners[1][1] + corners[2][1] +
                              corners[3][1])};
      out.tags.push_back(std::move(td));
      return out;
    }
    void UpdateSettings(const DetectorSettings&) override {}
  };

  auto backend = std::make_shared<FixedCornerBackend>();
  PipelineConfig cfg;
  cfg.camera_model = cam;
  cfg.extrinsics = ext;
  cfg.layout = single_layout;
  cfg.max_reproj_error_px = 10.0;
  VisionPipeline pipe(cfg, backend);

  FrameMetadata meta;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  Frame frame = Frame::Owned(meta, std::vector<uint8_t>(1280 * 720, 128));

  // 1. Clean low ambiguity (<= 0.15): valid, no warning.
  backend->corners = base_px;
  const auto res_clean = pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_clean.success);
  EXPECT_TRUE(res_clean.pose.valid);
  EXPECT_EQ(res_clean.pose_trust, "single_tag_low_trust");
  EXPECT_FALSE(res_clean.high_ambiguity_warning);
  EXPECT_EQ(res_clean.ToJson()["high_ambiguity_warning"], false);

  // 2. Warning band (0.15 < ambiguity <= 0.25, ~0.20): stays valid with warning.
  backend->corners = warn_corners;
  const auto res_warn = pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_warn.success);
  EXPECT_TRUE(res_warn.pose.valid);
  EXPECT_TRUE(res_warn.is_single_tag);
  EXPECT_EQ(res_warn.pose_trust, "single_tag_low_trust");
  EXPECT_TRUE(res_warn.high_ambiguity_warning);
  EXPECT_GT(res_warn.pose.ambiguity_ratio, 0.15);
  EXPECT_LE(res_warn.pose.ambiguity_ratio, 0.25);
  EXPECT_EQ(res_warn.ToJson()["high_ambiguity_warning"], true);

  // 3. Above 0.25 (> 0.25, ~0.26+): rejected with high_ambiguity.
  backend->corners = rej_corners;
  const auto res_rej = pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_rej.success);
  EXPECT_FALSE(res_rej.pose.valid);
  EXPECT_TRUE(res_rej.is_single_tag);
  EXPECT_EQ(res_rej.pose_trust, "high_ambiguity");
  EXPECT_GT(res_rej.pose.ambiguity_ratio, 0.25);

  // 4. Single tag WITH IMU prior at high ambiguity (> 0.25): solve_with_imu_prior
  //    produces a valid two-mode mixture, so the final pipeline gate
  //    (pose_trust == "high_ambiguity" -> pose.valid = false) must close it.
  const auto loose_imu = gpu_apriltags::ImuPrior::make_planar_floor_heading(
      0.0, 1e3, 0.5, 0.0, 0.5);
  const auto res_imu_rej = pipe.ProcessFrame(frame, &loose_imu);
  ASSERT_TRUE(res_imu_rej.success);
  EXPECT_EQ(res_imu_rej.pose_trust, "high_ambiguity");
  EXPECT_TRUE(res_imu_rej.high_ambiguity_warning);
  EXPECT_GT(res_imu_rej.pose.ambiguity_ratio, 0.25);
  EXPECT_FALSE(res_imu_rej.pose.valid);
}

TEST(PersistenceTest, LoadFromFileWithWarningsPreservesValidConfigOnBadExtrinsics) {
  const auto tmp_dir = UniqueTestTempDir("vision_partial_load_test");
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto cfg_path = tmp_dir / "config.json";

  // 1. Out-of-range extrinsics and stream.scale must warn & fallback/clamp
  //    while preserving valid calibrations, NT4 settings, and other fields.
  {
    std::ofstream out(cfg_path);
    out << R"({
      "schema_version": 1,
      "nt4": {
        "enabled": true,
        "team_number": 5687,
        "server_host": "10.56.87.2",
        "server_port": 5810
      },
      "cameras": {
        "usb-macmini-port1": {
          "stable_key": "usb-macmini-port1",
          "name": "front-left",
          "stream": { "enabled": true, "scale": 2.5, "quality": 85 },
          "extrinsics": {
            "x_m": 25.0,
            "y_m": 0.22,
            "z_m": 0.48,
            "roll_deg": 400.0,
            "pitch_deg": -10.0,
            "yaw_deg": 0.0
          },
          "calibrations": {
            "1280x720": {
              "width": 1280, "height": 720,
              "fx": 780.5, "fy": 781.2, "cx": 642.1, "cy": 358.4,
              "reproj_error_px": 0.24,
              "quality_label": "Good"
            }
          }
        }
      }
    })";
  }

  VisionConfig loaded;
  std::vector<std::string> warnings;
  std::string err;
  ASSERT_TRUE(LoadFromFileWithWarnings(cfg_path, &loaded, &warnings, &err))
      << err;
  EXPECT_GE(warnings.size(), 2u);
  EXPECT_EQ(loaded.nt4.team_number, 5687);
  EXPECT_EQ(loaded.nt4.server_host, "10.56.87.2");
  ASSERT_EQ(loaded.cameras.count("usb-macmini-port1"), 1u);
  const auto& cam = loaded.cameras.at("usb-macmini-port1");
  EXPECT_FALSE(cam.HasValidExtrinsics());
  EXPECT_FALSE(cam.extrinsics.has_value());
  ASSERT_TRUE(cam.raw_invalid_extrinsics.has_value());
  EXPECT_DOUBLE_EQ((*cam.raw_invalid_extrinsics).at("x_m").get<double>(), 25.0);
  EXPECT_FALSE(cam.extrinsics_error.empty());
  EXPECT_EQ(cam.stream.quality, 85);
  EXPECT_DOUBLE_EQ(cam.stream.scale, 1.0);
  const auto* cal = cam.FindCalibration(1280, 720);
  ASSERT_NE(cal, nullptr);
  EXPECT_EQ(cal->quality_label, "Good");
  EXPECT_NEAR(cal->camera_model.fx, 780.5, 1e-6);

  // 2. Valid wrapped angles (yaw_rad = 3.5, yaw_deg = 400) with all 6 fields
  //    stay HasValidExtrinsics() == true and normalize cleanly into [-pi, pi]
  //    with no warnings.
  {
    std::ofstream out(cfg_path);
    out << R"({
      "schema_version": 1,
      "cameras": {
        "cam-rad": {
          "stable_key": "cam-rad",
          "name": "rad-cam",
          "extrinsics": { "x_m": 0.2, "y_m": 0.1, "z_m": 0.4, "roll_rad": 0.0, "pitch_rad": 0.0, "yaw_rad": 3.5 }
        },
        "cam-deg": {
          "stable_key": "cam-deg",
          "name": "deg-cam",
          "extrinsics": { "x_m": 0.2, "y_m": -0.1, "z_m": 0.4, "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 400.0 }
        }
      }
    })";
  }
  VisionConfig norm_loaded;
  std::vector<std::string> norm_warnings;
  ASSERT_TRUE(LoadFromFileWithWarnings(cfg_path, &norm_loaded, &norm_warnings, &err))
      << err;
  EXPECT_TRUE(norm_warnings.empty());
  ASSERT_EQ(norm_loaded.cameras.count("cam-rad"), 1u);
  ASSERT_EQ(norm_loaded.cameras.count("cam-deg"), 1u);
  ASSERT_TRUE(norm_loaded.cameras.at("cam-rad").HasValidExtrinsics());
  ASSERT_TRUE(norm_loaded.cameras.at("cam-deg").HasValidExtrinsics());
  EXPECT_NEAR(norm_loaded.cameras.at("cam-rad").extrinsics->yaw_rad,
              3.5 - 2.0 * kPi, 1e-9);
  EXPECT_NEAR(norm_loaded.cameras.at("cam-deg").extrinsics->yaw_rad,
              40.0 * kPi / 180.0, 1e-9);

  // 3. Translation = 99.0 m, non-finite ("NaN"), or partial disk extrinsics
  //    (4 of 6 fields) preserves rest of config, sets extrinsics = std::nullopt,
  //    preserves raw_invalid_extrinsics, appends warning, and VisionPipeline
  //    refuses to publish any valid pose.
  {
    std::ofstream out(cfg_path);
    out << R"({
      "schema_version": 1,
      "nt4": { "team_number": 5687, "server_host": "10.56.87.2" },
      "cameras": {
        "cam-bad-trans": {
          "stable_key": "cam-bad-trans",
          "name": "bad-trans",
          "extrinsics": { "x_m": 99.0, "y_m": 0.0, "z_m": 0.5, "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0 },
          "calibrations": {
            "1280x720": {
              "width": 1280, "height": 720,
              "fx": 820.0, "fy": 820.0, "cx": 640.0, "cy": 360.0
            }
          }
        },
        "cam-bad-nan": {
          "stable_key": "cam-bad-nan",
          "name": "bad-nan",
          "extrinsics": { "x_m": 0.25, "y_m": 0.0, "z_m": 0.5, "roll_rad": 0.0, "pitch_rad": 0.0, "yaw_rad": "NaN" },
          "calibrations": {
            "1280x720": {
              "width": 1280, "height": 720,
              "fx": 820.0, "fy": 820.0, "cx": 640.0, "cy": 360.0
            }
          }
        },
        "cam-partial": {
          "stable_key": "cam-partial",
          "name": "partial",
          "extrinsics": { "x_m": 0.25, "y_m": 0.1, "z_m": 0.5, "yaw_deg": 12.0 }
        },
        "cam-good": {
          "stable_key": "cam-good",
          "name": "good",
          "extrinsics": { "x_m": 0.25, "y_m": 0.0, "z_m": 0.5, "roll_deg": 0.0, "pitch_deg": 0.0, "yaw_deg": 0.0 }
        }
      }
    })";
  }
  VisionConfig bad_loaded;
  std::vector<std::string> bad_warnings;
  ASSERT_TRUE(LoadFromFileWithWarnings(cfg_path, &bad_loaded, &bad_warnings, &err))
      << err;
  EXPECT_GE(bad_warnings.size(), 3u);
  EXPECT_EQ(bad_loaded.nt4.team_number, 5687);
  ASSERT_EQ(bad_loaded.cameras.size(), 4u);
  EXPECT_FALSE(bad_loaded.cameras.at("cam-bad-trans").HasValidExtrinsics());
  EXPECT_FALSE(bad_loaded.cameras.at("cam-bad-trans").extrinsics.has_value());
  EXPECT_FALSE(bad_loaded.cameras.at("cam-bad-nan").HasValidExtrinsics());
  EXPECT_FALSE(bad_loaded.cameras.at("cam-bad-nan").extrinsics.has_value());
  EXPECT_FALSE(bad_loaded.cameras.at("cam-partial").HasValidExtrinsics());
  EXPECT_FALSE(bad_loaded.cameras.at("cam-partial").extrinsics.has_value());
  ASSERT_TRUE(
      bad_loaded.cameras.at("cam-partial").raw_invalid_extrinsics.has_value());
  EXPECT_DOUBLE_EQ((*bad_loaded.cameras.at("cam-partial").raw_invalid_extrinsics)
                       .at("yaw_deg")
                       .get<double>(),
                   12.0);
  EXPECT_TRUE(bad_loaded.cameras.at("cam-good").HasValidExtrinsics());

  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  const auto valid_ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.50, 0.0, -5.0, 0.0);
  const auto T_true = MakeFieldRobotPose(4.5, 4.0, 0.0, 0.0);
  std::vector<uint8_t> tag_gray;
  ASSERT_GE(RenderFieldTagsGray8(layout, cam_model, valid_ext, T_true, tag_gray).size(), 1u);
  FrameMetadata tag_meta;
  tag_meta.width = 1280;
  tag_meta.height = 720;
  tag_meta.stride = 1280;
  tag_meta.capture_time_ns = steady_now_ns();
  const Frame tag_frame = Frame::Borrowed(tag_meta, tag_gray.data(), tag_gray.size());

  for (const char* bad_key : {"cam-bad-trans", "cam-bad-nan", "cam-partial"}) {
    const auto& bad_entry = bad_loaded.cameras.at(bad_key);
    PipelineConfig pcfg;
    pcfg.detector.backend = "cpu";
    pcfg.detector.min_decision_margin = 15.0;
    pcfg.camera_model = cam_model;
    pcfg.extrinsics = bad_entry.extrinsics;
    pcfg.layout = layout;
    VisionPipeline bad_pipe(pcfg);
    const auto res = bad_pipe.ProcessFrame(tag_frame);
    EXPECT_TRUE(res.success) << bad_key;
    EXPECT_FALSE(res.pose.valid) << bad_key;
    EXPECT_EQ(res.pose_trust, "invalid") << bad_key;
    EXPECT_EQ(res.error_message, "invalid_extrinsics") << bad_key;
  }

  // 4. Invalid JSON syntax and non-object root must still fail hard.
  {
    std::ofstream out(cfg_path);
    out << "{ bad json";
  }
  EXPECT_FALSE(LoadFromFileWithWarnings(cfg_path, &loaded, &warnings, &err));
  EXPECT_FALSE(err.empty());

  {
    std::ofstream out(cfg_path);
    out << "[1, 2, 3]";
  }
  EXPECT_FALSE(LoadFromFileWithWarnings(cfg_path, &loaded, &warnings, &err));
  EXPECT_FALSE(err.empty());

  std::filesystem::remove_all(tmp_dir);
}

TEST(PersistenceTest, InvalidExtrinsicsPersistsAcrossSaveAndReload) {
  const auto tmp_dir = UniqueTestTempDir("vision_invalid_ext_persist_test");
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto cfg_path = tmp_dir / "config.json";

  // 1. Write config with invalid translation = 99 m.
  {
    std::ofstream out(cfg_path);
    out << R"({
      "schema_version": 1,
      "cameras": {
        "cam-bad-mount": {
          "stable_key": "cam-bad-mount",
          "name": "bad-mount",
          "extrinsics": { "x_m": 99.0, "y_m": 0.15, "z_m": 0.5 },
          "calibrations": {
            "1280x720": {
              "width": 1280, "height": 720,
              "fx": 820.0, "fy": 820.0, "cx": 640.0, "cy": 360.0
            }
          }
        }
      }
    })";
  }

  VisionConfig initial_loaded;
  std::vector<std::string> warnings;
  std::string err;
  ASSERT_TRUE(
      LoadFromFileWithWarnings(cfg_path, &initial_loaded, &warnings, &err))
      << err;
  EXPECT_FALSE(warnings.empty());
  ASSERT_EQ(initial_loaded.cameras.count("cam-bad-mount"), 1u);
  EXPECT_FALSE(initial_loaded.cameras.at("cam-bad-mount").HasValidExtrinsics());
  EXPECT_FALSE(
      initial_loaded.cameras.at("cam-bad-mount").extrinsics.has_value());
  ASSERT_TRUE(initial_loaded.cameras.at("cam-bad-mount")
                  .raw_invalid_extrinsics.has_value());

  // 2. Save via SaveToFile -> disk JSON must keep extrinsics_valid=false and
  //    preserve the invalid extrinsics payload rather than writing valid zeros.
  ASSERT_TRUE(SaveToFile(cfg_path, initial_loaded, &err)) << err;
  {
    std::ifstream in(cfg_path);
    nlohmann::json disk_json;
    in >> disk_json;
    const auto& cam_j = disk_json.at("cameras").at("cam-bad-mount");
    ASSERT_TRUE(cam_j.contains("extrinsics_valid"));
    EXPECT_FALSE(cam_j.at("extrinsics_valid").get<bool>());
    EXPECT_DOUBLE_EQ(cam_j.at("extrinsics").at("x_m").get<double>(), 99.0);
  }

  // 3. Reload via LoadFromFileWithWarnings -> extrinsics must stay std::nullopt
  //    and VisionPipeline::ProcessFrame must still produce pose.valid == false.
  VisionConfig reloaded;
  std::vector<std::string> reload_warnings;
  ASSERT_TRUE(
      LoadFromFileWithWarnings(cfg_path, &reloaded, &reload_warnings, &err))
      << err;
  EXPECT_FALSE(reload_warnings.empty());
  ASSERT_EQ(reloaded.cameras.count("cam-bad-mount"), 1u);
  const auto& reloaded_cam = reloaded.cameras.at("cam-bad-mount");
  EXPECT_FALSE(reloaded_cam.HasValidExtrinsics());
  EXPECT_FALSE(reloaded_cam.extrinsics.has_value());
  ASSERT_TRUE(reloaded_cam.raw_invalid_extrinsics.has_value());
  EXPECT_DOUBLE_EQ((*reloaded_cam.raw_invalid_extrinsics).at("x_m").get<double>(),
                   99.0);

  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  const auto valid_ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.50, 0.0, -5.0, 0.0);
  const auto T_true = MakeFieldRobotPose(4.5, 4.0, 0.0, 0.0);
  std::vector<uint8_t> tag_gray;
  ASSERT_GE(
      RenderFieldTagsGray8(layout, cam_model, valid_ext, T_true, tag_gray).size(),
      1u);
  FrameMetadata tag_meta;
  tag_meta.width = 1280;
  tag_meta.height = 720;
  tag_meta.stride = 1280;
  tag_meta.capture_time_ns = steady_now_ns();
  const Frame tag_frame =
      Frame::Borrowed(tag_meta, tag_gray.data(), tag_gray.size());

  PipelineConfig pcfg;
  pcfg.detector.backend = "cpu";
  pcfg.detector.min_decision_margin = 15.0;
  pcfg.camera_model = cam_model;
  pcfg.extrinsics = reloaded_cam.extrinsics;
  pcfg.layout = layout;
  VisionPipeline pipe(pcfg);
  const auto res = pipe.ProcessFrame(tag_frame);
  EXPECT_TRUE(res.success);
  EXPECT_FALSE(res.pose.valid);
  EXPECT_EQ(res.pose_trust, "invalid");
  EXPECT_EQ(res.error_message, "invalid_extrinsics");

  // 4. Absent mount (std::nullopt) without raw_invalid_extrinsics
  //    also survives SaveToFile + LoadFromFileWithWarnings and Export/Import.
  VisionConfig explicit_invalid;
  CameraConfigEntry flagged;
  flagged.stable_key = "cam-flagged";
  flagged.name = "flagged";
  flagged.extrinsics = std::nullopt;
  explicit_invalid.cameras["cam-flagged"] = flagged;
  const auto flagged_path = tmp_dir / "flagged.json";
  ASSERT_TRUE(SaveToFile(flagged_path, explicit_invalid, &err)) << err;

  VisionConfig flagged_reloaded;
  std::vector<std::string> flagged_warnings;
  ASSERT_TRUE(LoadFromFileWithWarnings(flagged_path, &flagged_reloaded,
                                       &flagged_warnings, &err))
      << err;
  EXPECT_FALSE(flagged_warnings.empty());
  EXPECT_FALSE(
      flagged_reloaded.cameras.at("cam-flagged").HasValidExtrinsics());
  EXPECT_FALSE(
      flagged_reloaded.cameras.at("cam-flagged").extrinsics.has_value());
  EXPECT_FALSE(
      flagged_reloaded.cameras.at("cam-flagged").extrinsics_error.empty());

  // Omitting "extrinsics" completely on disk also reloads as std::nullopt
  // with non-empty extrinsics_error and emits a warning.
  const auto omitted_path = tmp_dir / "omitted.json";
  {
    std::ofstream out(omitted_path);
    out << R"({
      "schema_version": 1,
      "cameras": {
        "cam-omitted": {
          "stable_key": "cam-omitted",
          "name": "omitted"
        }
      }
    })";
  }
  VisionConfig omitted_reloaded;
  std::vector<std::string> omitted_warnings;
  ASSERT_TRUE(LoadFromFileWithWarnings(omitted_path, &omitted_reloaded,
                                       &omitted_warnings, &err))
      << err;
  EXPECT_FALSE(omitted_warnings.empty());
  ASSERT_EQ(omitted_reloaded.cameras.count("cam-omitted"), 1u);
  const auto& omitted_cam = omitted_reloaded.cameras.at("cam-omitted");
  EXPECT_FALSE(omitted_cam.HasValidExtrinsics());
  EXPECT_FALSE(omitted_cam.extrinsics.has_value());
  EXPECT_FALSE(omitted_cam.extrinsics_error.empty());

  // Strict ImportJson/CameraConfigEntryFromJson preserves explicit
  // extrinsics_valid = false, while still rejecting invalid extrinsics when
  // extrinsics_valid is not false.
  VisionConfig strict_roundtrip;
  ASSERT_TRUE(ImportJson(ExportJson(initial_loaded), &strict_roundtrip, &err))
      << err;
  EXPECT_FALSE(
      strict_roundtrip.cameras.at("cam-bad-mount").HasValidExtrinsics());
  EXPECT_FALSE(
      strict_roundtrip.cameras.at("cam-bad-mount").extrinsics.has_value());

  CameraConfigEntry strict_rejected;
  EXPECT_FALSE(CameraConfigEntryFromJson(
      nlohmann::json::parse(
          R"({"name":"cam","extrinsics":{"x_m":99.0,"y_m":0.0,"z_m":0.5}})"),
      &strict_rejected, &err));

  // Supplying valid extrinsics serializes the valid extrinsics even if a
  // stale raw_invalid_extrinsics value was left on the struct.
  CameraConfigEntry repaired = reloaded_cam;
  repaired.extrinsics = valid_ext;
  const auto repaired_json = repaired.ToJson();
  EXPECT_TRUE(repaired_json.at("extrinsics_valid").get<bool>());
  EXPECT_NEAR(repaired_json.at("extrinsics").at("x_m").get<double>(), 0.25,
              1e-9);

  // ApplyCameraExtrinsicsUpdate refuses partial updates (empty or subset of 6
  // fields) while mount is absent, only promoting to valid when all six
  // finite in-range fields are supplied.
  CameraConfigEntry partial_target = reloaded_cam;
  EXPECT_FALSE(ApplyCameraExtrinsicsUpdate(nlohmann::json::object(),
                                           &partial_target, &err));
  EXPECT_FALSE(partial_target.HasValidExtrinsics());
  EXPECT_FALSE(ApplyCameraExtrinsicsUpdate(
      nlohmann::json::parse(R"({"yaw_deg":5.0})"), &partial_target, &err));
  EXPECT_FALSE(partial_target.HasValidExtrinsics());
  EXPECT_FALSE(ApplyCameraExtrinsicsUpdate(
      nlohmann::json::parse(
          R"({"x_m":0.25,"y_m":0.1,"z_m":0.4,"roll_deg":0,"pitch_deg":-5})"),
      &partial_target, &err));
  EXPECT_FALSE(partial_target.HasValidExtrinsics());
  ASSERT_TRUE(ApplyCameraExtrinsicsUpdate(
      nlohmann::json::parse(
          R"({"x_m":0.25,"y_m":0.1,"z_m":0.4,"roll_deg":0,"pitch_deg":-5,"yaw_deg":5})"),
      &partial_target, &err))
      << err;
  EXPECT_TRUE(partial_target.HasValidExtrinsics());
  ASSERT_TRUE(partial_target.extrinsics.has_value());
  EXPECT_FALSE(partial_target.raw_invalid_extrinsics.has_value());
  ASSERT_TRUE(ApplyCameraExtrinsicsUpdate(
      nlohmann::json::parse(R"({"yaw_deg":12.0})"), &partial_target, &err))
      << err;
  EXPECT_NEAR(partial_target.extrinsics->yaw_rad, 12.0 * kPi / 180.0, 1e-9);

  std::filesystem::remove_all(tmp_dir);
}

TEST(FrameHelperTest, ComputeEffectiveCaptureNsUsesFrameOrModelReadout) {
  FrameMetadata meta;
  meta.capture_time_ns = 100'000'000LL;
  meta.timestamp_kind = TimestampKind::kEndOfFrame;
  meta.exposure_ns = 6'000'000ULL;
  meta.readout_ns = 0ULL;
  Frame frame_fallback = Frame::Owned(meta, {});
  // -10ms/2 (-5ms readout from readout_time_s=0.01) - 6ms/2 (-3ms) = -8ms -> 92ms
  EXPECT_EQ(ComputeEffectiveCaptureNs(frame_fallback, 0.01), 92'000'000LL);

  meta.readout_ns = 4'000'000ULL;
  Frame frame_explicit = Frame::Owned(meta, {});
  // frame.readout_ns() > 0 takes precedence over readout_time_s:
  // -4ms/2 (-2ms) - 6ms/2 (-3ms) = -5ms -> 95ms
  EXPECT_EQ(ComputeEffectiveCaptureNs(frame_explicit, 0.01), 95'000'000LL);
  // Positive & negative latency_offset_ms and disabled correction:
  EXPECT_EQ(ComputeEffectiveCaptureNs(frame_explicit, 0.01, 2.0, true),
            93'000'000LL);
  EXPECT_EQ(ComputeEffectiveCaptureNs(frame_explicit, 0.01, -1.0, true),
            96'000'000LL);
  EXPECT_EQ(ComputeEffectiveCaptureNs(frame_explicit, 0.01, 2.0, false),
            100'000'000LL);
}

// ============================================================================
// 8. P2-M1a: Field Layout Hash/Version, CV+Schur Calibration, Snapshot Delete,
//    OpenCV/PhotonVision Import/Export
// ============================================================================

TEST(Sha256Test, MatchesRfc6234Vectors) {
  EXPECT_EQ(Sha256Hex(nullptr, 0),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(Sha256Hex(""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
  EXPECT_EQ(Sha256Hex("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
  // Block/padding boundaries: 55, 56, 63, 64, 65 bytes + 112-byte RFC 6234 vector
  EXPECT_EQ(Sha256Hex(std::string(55, 'a')),
            "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318");
  EXPECT_EQ(Sha256Hex(std::string(56, 'a')),
            "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a");
  EXPECT_EQ(
      Sha256Hex("abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
      "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1");
  EXPECT_EQ(Sha256Hex(std::string(63, 'a')),
            "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34");
  EXPECT_EQ(Sha256Hex(std::string(64, 'a')),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb");
  EXPECT_EQ(Sha256Hex(std::string(65, 'a')),
            "635361c48bb9eab14198e76ea8ab7f1a41685d6ad62aa9146d301d4f17eb0ae0");
  const std::string rfc112 =
      "abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmno"
      "ijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu";
  EXPECT_EQ(Sha256Hex(rfc112),
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");

  // Streaming Sha256State fed in odd chunk sizes matches single-shot digest.
  Sha256State st;
  for (size_t off = 0; off < rfc112.size(); off += 7) {
    const size_t n = std::min<size_t>(7, rfc112.size() - off);
    st.Update(reinterpret_cast<const uint8_t*>(rfc112.data() + off), n);
  }
  const auto digest = st.Finalize();
  static constexpr char kHex[] = "0123456789abcdef";
  std::string streamed_hex;
  streamed_hex.reserve(64);
  for (uint8_t b : digest) {
    streamed_hex.push_back(kHex[b >> 4]);
    streamed_hex.push_back(kHex[b & 0x0Fu]);
  }
  EXPECT_EQ(streamed_hex,
            "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1");
}

TEST(FieldLayoutHashTest, DeterministicHashVersionAndSensitivity) {
  FieldLayout welded;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-welded.json",
                                      0.1651, &welded, &err))
      << err;
  EXPECT_EQ(welded.layout_version, "1");
  const std::string h_welded = welded.layout_sha256();
  EXPECT_EQ(h_welded.size(), 64u);
  EXPECT_EQ(welded.layout_hash_short().size(), 16u);
  EXPECT_EQ(welded.layout_hash_short(), h_welded.substr(0, 16));

  const auto demo1 = MakeDefaultDemoFieldLayout(0.1651);
  const auto demo2 = MakeDefaultDemoFieldLayout(0.1651);
  EXPECT_EQ(demo1.layout_version, "1");
  EXPECT_EQ(demo1.layout_sha256(), demo2.layout_sha256());
  EXPECT_NE(demo1.layout_sha256(), h_welded);

  // JSON version / layout_version parsing + tag ordering & quaternion sign invariance.
  const std::string json_a = R"({
    "name": "Test Arena",
    "version": "2026.2",
    "field-dimensions": {"length": 16.5, "width": 8.0},
    "tags": [
      {
        "ID": 2,
        "size": 0.1651,
        "pose": {
          "translation": {"x": 3.0, "y": 4.0, "z": 1.0},
          "rotation": {"quaternion": {"W": 1.0, "X": 0.0, "Y": 0.0, "Z": 0.0}}
        }
      },
      {
        "ID": 1,
        "size": 0.1651,
        "pose": {
          "translation": {"x": 1.0, "y": 2.0, "z": 0.5},
          "rotation": {"quaternion": {"W": 0.7071067811865476, "X": 0.0, "Y": 0.0, "Z": 0.7071067811865475}}
        }
      }
    ]
  })";
  const std::string json_b_reordered_neg_quat = R"({
    "name": "Different Name",
    "layout_version": 7,
    "field-dimensions": {"length": 16.5, "width": 8.0},
    "tags": [
      {
        "ID": 1,
        "size": 0.1651,
        "pose": {
          "translation": {"x": 1.0, "y": 2.0, "z": 0.5},
          "rotation": {"quaternion": {"W": -0.7071067811865476, "X": 0.0, "Y": 0.0, "Z": -0.7071067811865475}}
        }
      },
      {
        "ID": 2,
        "size": 0.1651,
        "pose": {
          "translation": {"x": 3.0, "y": 4.0, "z": 1.0},
          "rotation": {"quaternion": {"W": -1.0, "X": 0.0, "Y": 0.0, "Z": 0.0}}
        }
      }
    ]
  })";
  FieldLayout la, lb;
  ASSERT_TRUE(LoadFieldLayoutFromJson(json_a, 0.1651, &la, &err)) << err;
  ASSERT_TRUE(LoadFieldLayoutFromJson(json_b_reordered_neg_quat, 0.1651, &lb, &err)) << err;
  EXPECT_EQ(la.layout_version, "2026.2");
  EXPECT_EQ(lb.layout_version, "7");
  EXPECT_EQ(la.layout_sha256(), lb.layout_sha256());

  // Mutating tag pose, tag size, tag ID, or field dimensions changes hash.
  FieldLayout edited_pose = la;
  edited_pose.tags[0].wpi_pose.x_m += 0.001;
  EXPECT_NE(edited_pose.layout_sha256(), la.layout_sha256());

  FieldLayout edited_size = la;
  edited_size.tags[0].tag_size_m = 0.20;
  EXPECT_NE(edited_size.layout_sha256(), la.layout_sha256());

  FieldLayout edited_id = la;
  edited_id.tags[0].id = 99;
  EXPECT_NE(edited_id.layout_sha256(), la.layout_sha256());

  FieldLayout edited_dim = la;
  edited_dim.length_m += 0.1;
  EXPECT_NE(edited_dim.layout_sha256(), la.layout_sha256());
}

TEST(CalibrationSessionTest, HeldOutCvSchurUncertaintyAndSnapshotDeletion) {
  const auto true_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      785.0, 790.0, 652.0, 348.0, 1280, 720, -0.12, 0.035, 0.0008, -0.0006);
  const auto board = CalibrationBoardSpec::MakeAprilGrid(3, 2, 0.14, 0.04, 0);

  CalibrationSession sess;
  sess.Start("usb-cv-schur", 1280, 720,
             gpu_apriltags::DistortionModel::BrownConrady);
  std::mt19937_64 rng(9001);

  struct ViewPose {
    double tx, ty, tz;
    double rx_deg, ry_deg, rz_deg;
  };
  const std::vector<ViewPose> views = {
      { 0.00,  0.00, 0.85,   0.0,   0.0,   0.0},
      {-0.42, -0.22, 1.10,  22.0,  28.0,   5.0},
      { 0.00, -0.24, 1.15,  26.0,   5.0,  -4.0},
      { 0.42, -0.22, 1.10,  20.0, -28.0,   6.0},
      {-0.46,  0.00, 1.15,  -6.0,  30.0,  -5.0},
      { 0.46,  0.00, 1.15,   8.0, -30.0,   5.0},
      {-0.42,  0.22, 1.10, -24.0,  26.0,  -6.0},
      { 0.00,  0.24, 1.15, -28.0,  -4.0,   4.0},
      { 0.42,  0.22, 1.10, -22.0, -26.0,   8.0},
      {-0.75, -0.35, 2.20,  15.0,  22.0,  -3.0},
      { 0.75,  0.35, 2.25, -18.0, -24.0,   7.0},
      { 0.00,  0.00, 2.40,  28.0, -20.0,  12.0},
      {-0.26, -0.14, 0.80, -20.0,  24.0,  -8.0},
      { 0.26,  0.14, 0.82,  24.0, -22.0,   9.0},
  };

  std::vector<uint64_t> ids;
  for (size_t i = 0; i < views.size(); ++i) {
    const auto& v = views[i];
    gpu_apriltags::SE3 T;
    T.R = EulerXYZ(v.rx_deg * kPi / 180.0, v.ry_deg * kPi / 180.0,
                   v.rz_deg * kPi / 180.0);
    T.t = {v.tx, v.ty, v.tz};
    const auto s = ProjectBoardSample(board, true_cam, T, 0.12, rng);
    const auto r = sess.AddFrameSample(s);
    ASSERT_TRUE(r.accepted);
    EXPECT_GT(r.sample_id, 0u);
    if (!ids.empty()) {
      EXPECT_GT(r.sample_id, ids.back());
    }
    ids.push_back(r.sample_id);
  }

  // Inject one corrupted outlier sample at the end.
  {
    gpu_apriltags::SE3 T;
    T.R = EulerXYZ(0.25, -0.25, 0.1);
    T.t = {0.0, 0.0, 1.15};
    auto outlier = ProjectBoardSample(board, true_cam, T, 0.10, rng);
    // Corrupt half the corners by 14 pixels.
    for (size_t k = 0; k < outlier.points.size() / 2; ++k) {
      outlier.points[k].img_u_px += 14.0;
      outlier.points[k].img_v_px -= 14.0;
    }
    const auto r = sess.AddFrameSample(outlier);
    ASSERT_TRUE(r.accepted);
    ids.push_back(r.sample_id);
  }

  // Before Solve(), per-snapshot reproj_error_px must be -1.0.
  {
    const auto st_pre = sess.StatusJson();
    ASSERT_TRUE(st_pre.contains("samples"));
    ASSERT_EQ(st_pre["samples"].size(), ids.size());
    for (size_t i = 0; i < ids.size(); ++i) {
      EXPECT_EQ(st_pre["samples"][i]["id"].get<uint64_t>(), ids[i]);
      EXPECT_DOUBLE_EQ(st_pre["samples"][i]["reproj_error_px"].get<double>(),
                       -1.0);
    }
  }

  const auto solved = sess.Solve();
  ASSERT_TRUE(solved.success) << solved.error;
  EXPECT_GE(solved.outliers_rejected, 1u);
  EXPECT_GT(solved.record.held_out_reproj_error_px, 0.0);
  EXPECT_LT(solved.record.held_out_reproj_error_px, 0.50);
  EXPECT_GT(solved.record.fx_uncertainty_px, 0.0);
  EXPECT_GT(solved.record.fy_uncertainty_px, 0.0);
  EXPECT_GT(solved.record.cx_uncertainty_px, 0.0);
  EXPECT_GT(solved.record.cy_uncertainty_px, 0.0);
  EXPECT_GT(solved.record.max_corner_uncertainty_px, 0.0);
  EXPECT_LT(solved.record.max_corner_uncertainty_px, 2.5);

  const auto st_post = sess.StatusJson();
  EXPECT_NEAR(st_post["held_out_reproj_error_px"].get<double>(),
              solved.record.held_out_reproj_error_px, 1e-12);
  EXPECT_NEAR(st_post["max_corner_uncertainty_px"].get<double>(),
              solved.record.max_corner_uncertainty_px, 1e-12);
  EXPECT_NEAR(st_post["fx_uncertainty_px"].get<double>(),
              solved.record.fx_uncertainty_px, 1e-12);
  EXPECT_NEAR(st_post["fy_uncertainty_px"].get<double>(),
              solved.record.fy_uncertainty_px, 1e-12);
  EXPECT_NEAR(st_post["cx_uncertainty_px"].get<double>(),
              solved.record.cx_uncertainty_px, 1e-12);
  EXPECT_NEAR(st_post["cy_uncertainty_px"].get<double>(),
              solved.record.cy_uncertainty_px, 1e-12);
  EXPECT_NEAR(
      st_post["last_result"]["held_out_reproj_error_px"].get<double>(),
      solved.record.held_out_reproj_error_px, 1e-12);
  ASSERT_EQ(st_post["samples"].size(), ids.size());
  // Outlier snapshot (last) must show clearly elevated per-snapshot error.
  EXPECT_GT(st_post["samples"].back()["reproj_error_px"].get<double>(), 3.0);
  EXPECT_LT(st_post["samples"][0]["reproj_error_px"].get<double>(), 1.0);

  // Removing the outlier snapshot clears stale solve result & transitions to kCapturing.
  EXPECT_FALSE(sess.RemoveSample(999999ULL));
  ASSERT_TRUE(sess.RemoveSample(ids.back()));
  EXPECT_EQ(sess.state(), CalibrationSessionState::kCapturing);
  EXPECT_FALSE(sess.last_result().has_value());
  EXPECT_EQ(sess.sample_count(), ids.size() - 1u);
  const auto st_after_del = sess.StatusJson();
  ASSERT_EQ(st_after_del["samples"].size(), ids.size() - 1u);
  for (const auto& sj : st_after_del["samples"]) {
    EXPECT_DOUBLE_EQ(sj["reproj_error_px"].get<double>(), -1.0);
  }

  // Re-solve clean set and confirm zero outliers remain.
  const auto solved_clean = sess.Solve();
  ASSERT_TRUE(solved_clean.success) << solved_clean.error;
  EXPECT_EQ(solved_clean.outliers_rejected, 0u);

  // Remove every remaining sample -> transitions cleanly to kIdle.
  for (size_t i = 0; i + 1 < ids.size(); ++i) {
    ASSERT_TRUE(sess.RemoveSample(ids[i]));
  }
  EXPECT_EQ(sess.sample_count(), 0u);
  EXPECT_EQ(sess.cells_covered(), 0u);
  EXPECT_EQ(sess.scale_near_count(), 0u);
  EXPECT_EQ(sess.scale_mid_count(), 0u);
  EXPECT_EQ(sess.scale_far_count(), 0u);
  EXPECT_EQ(sess.skewed_count(), 0u);
  EXPECT_EQ(sess.state(), CalibrationSessionState::kIdle);
  EXPECT_FALSE(sess.IsActive());
}

TEST(CalibrationSessionTest, HeldOutCrossValidationUsesContiguousBlockFolds) {
  const auto true_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      800.0, 800.0, 640.0, 360.0, 1280, 720, -0.25, 0.08, 0.0, 0.0);
  const auto board = CalibrationBoardSpec::MakeAprilGrid(3, 2, 0.14, 0.04, 0);

  // Build 10 views from the exact same physical camera:
  //   - Views 0..7: clustered near the optical center at mid-range where radial
  //     distortion r is small, leaving (k1, k2) weakly constrained on 0..7 alone.
  //   - Views 8..9: adjacent wide-FOV peripheral sweep pair at corners.
  // With contiguous block folds (K=5, block size=2), fold 4 holds out [8, 9]
  // together and trains solely on [0..7], exposing edge extrapolation error.
  // If those exact same 10 views were interleaved across folds, each edge view
  // leaks into the training folds of its neighbor and artificially deflates CV.
  std::mt19937_64 rng(7777);
  std::vector<CalibrationFrameSample> sweep_samples;
  struct ViewSpec {
    double tx, ty, tz;
    double rx, ry, rz;
  };
  const std::vector<ViewSpec> specs = {
      { 0.00,  0.00, 1.50,  0.05,  0.05,  0.00},
      {-0.08, -0.05, 1.55,  0.22,  0.18,  0.04},
      { 0.08, -0.05, 1.52,  0.20, -0.20, -0.04},
      {-0.08,  0.05, 1.56, -0.22,  0.18, -0.05},
      { 0.08,  0.05, 1.54, -0.20, -0.18,  0.05},
      { 0.00, -0.08, 1.65,  0.26,  0.02,  0.02},
      { 0.00,  0.08, 1.62, -0.26, -0.02, -0.02},
      { 0.05,  0.02, 1.48,  0.12, -0.24,  0.06},
      // Contiguous peripheral block [8, 9]:
      {-0.54, -0.27, 0.85,  0.25,  0.30,  0.10},
      {-0.52, -0.26, 0.86,  0.24,  0.28,  0.09},
  };
  for (const auto& sp : specs) {
    gpu_apriltags::SE3 T;
    T.R = EulerXYZ(sp.rx, sp.ry, sp.rz);
    T.t = {sp.tx, sp.ty, sp.tz};
    sweep_samples.push_back(ProjectBoardSample(board, true_cam, T, 0.14, rng));
  }

  auto solve_order = [&](const std::vector<size_t>& order) {
    CalibrationSession sess;
    CalibrationSessionOptions opts;
    opts.camera_key = "usb-cv-blocks";
    opts.width = 1280;
    opts.height = 720;
    opts.distortion_model = gpu_apriltags::DistortionModel::BrownConrady;
    opts.min_samples = 10;
    opts.min_solve_samples = 6;
    opts.min_skewed_samples = 0;
    opts.min_cells_covered = 2;
    sess.Start(opts);
    for (size_t idx : order) {
      EXPECT_TRUE(sess.AddFrameSample(sweep_samples[idx]).accepted);
    }
    return sess.Solve();
  };

  const auto contig = solve_order({0, 1, 2, 3, 4, 5, 6, 7, 8, 9});
  // Interleave indices 8 and 9 into separate contiguous blocks [0,8] and [4,9].
  const auto interleaved = solve_order({0, 8, 1, 2, 3, 9, 4, 5, 6, 7});

  ASSERT_TRUE(contig.success) << contig.error;
  ASSERT_TRUE(interleaved.success) << interleaved.error;
  EXPECT_EQ(contig.outliers_rejected, 0u);
  EXPECT_EQ(interleaved.outliers_rejected, 0u);
  EXPECT_NEAR(contig.record.reproj_error_px, interleaved.record.reproj_error_px,
              0.02);
  EXPECT_GT(contig.record.held_out_reproj_error_px,
            interleaved.record.held_out_reproj_error_px);
}

TEST(CalibrationSessionTest, DegeneratePoseCohortRejectedBySchurAndCvEvenIfLowTrainRms) {
  // Small/ill-conditioned cohort: 6 views across 2 distance buckets with small
  // 2x1 board (8 corners/view) and minimal tilt variation. Training RMS stays
  // low (< 0.35 px) by overfitting, while Schur uncertainty and held-out CV
  // detect poor conditioning and prevent "Good" auto-apply!
  const auto true_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      800.0, 800.0, 640.0, 360.0, 1280, 720, -0.10, 0.02, 0.0, 0.0);
  const auto board = CalibrationBoardSpec::MakeAprilGrid(2, 1, 0.14, 0.04, 0);

  CalibrationSession sess;
  CalibrationSessionOptions opts;
  opts.camera_key = "usb-illcond";
  opts.width = 1280;
  opts.height = 720;
  opts.distortion_model = gpu_apriltags::DistortionModel::BrownConrady;
  opts.min_samples = 6;
  opts.min_solve_samples = 6;
  opts.min_skewed_samples = 0;
  opts.min_cells_covered = 3;
  sess.Start(opts);

  std::mt19937_64 rng(4242);
  // Nearly flat views across near (~0.72 m) and far (~1.90 m) buckets across
  // left/center/right cells with minimal tilts so focal length & distortion
  // are weakly constrained.
  for (int i = 0; i < 6; ++i) {
    gpu_apriltags::SE3 T;
    const double tz = (i < 3) ? 0.72 : 1.90;
    const double dx = ((i % 3) - 1) * 0.45 * tz;
    const double dy = ((i % 2) == 0 ? -0.22 : 0.22) * tz;
    T.R = EulerXYZ(0.02 * (i - 3), -0.02 * (i - 3), 0.03 * i);
    T.t = {dx, dy, tz};
    const auto s = ProjectBoardSample(board, true_cam, T, 0.22, rng);
    ASSERT_TRUE(sess.AddFrameSample(s).accepted);
  }

  CameraConfigEntry target;
  target.stable_key = "usb-illcond";
  const auto res = sess.Solve(&target);
  ASSERT_TRUE(res.success) << res.error;
  // Training RMS is < 0.35 px, yet Schur uncertainty / CV catches the poor
  // conditioning and refuses to classify as "Good"!
  EXPECT_LT(res.record.reproj_error_px, 0.35);
  EXPECT_NE(res.record.quality_label, "Good")
      << "reproj=" << res.record.reproj_error_px
      << " held_out=" << res.record.held_out_reproj_error_px
      << " fx_unc=" << res.record.fx_uncertainty_px
      << " max_corner_unc=" << res.record.max_corner_uncertainty_px;
  if (res.record.quality_label == "Poor") {
    EXPECT_FALSE(res.applied_to_config);
    EXPECT_EQ(target.FindCalibration(1280, 720), nullptr);
  }
}

TEST(PersistenceTest, CalibrationRecordNewFieldsBackwardCompatibleAndRoundTrip) {
  // Old JSON missing held_out_reproj_error_px & Schur fields loads cleanly.
  const nlohmann::json legacy = {
      {"width", 1280},
      {"height", 720},
      {"fx", 800.0},
      {"fy", 800.0},
      {"cx", 640.0},
      {"cy", 360.0},
      {"reproj_error_px", 0.28},
      {"quality_label", "Good"},
      {"sample_count", 12},
  };
  CalibrationRecord legacy_rec;
  std::string err;
  ASSERT_TRUE(CalibrationRecordFromJson(legacy, &legacy_rec, &err)) << err;
  EXPECT_DOUBLE_EQ(legacy_rec.held_out_reproj_error_px, -1.0);
  EXPECT_DOUBLE_EQ(legacy_rec.max_corner_uncertainty_px, 0.0);
  EXPECT_DOUBLE_EQ(legacy_rec.fx_uncertainty_px, 0.0);

  // Full record round-trips all CV + Schur fields.
  CalibrationRecord full = legacy_rec;
  full.held_out_reproj_error_px = 0.31;
  full.max_corner_uncertainty_px = 0.42;
  full.fx_uncertainty_px = 1.25;
  full.fy_uncertainty_px = 1.30;
  full.cx_uncertainty_px = 0.85;
  full.cy_uncertainty_px = 0.90;
  CalibrationRecord rt;
  ASSERT_TRUE(CalibrationRecordFromJson(full.ToJson(), &rt, &err)) << err;
  EXPECT_DOUBLE_EQ(rt.held_out_reproj_error_px, 0.31);
  EXPECT_DOUBLE_EQ(rt.max_corner_uncertainty_px, 0.42);
  EXPECT_DOUBLE_EQ(rt.fx_uncertainty_px, 1.25);
  EXPECT_DOUBLE_EQ(rt.fy_uncertainty_px, 1.30);
  EXPECT_DOUBLE_EQ(rt.cx_uncertainty_px, 0.85);
  EXPECT_DOUBLE_EQ(rt.cy_uncertainty_px, 0.90);
}

TEST(PersistenceTest, OpenCvAndPhotonVisionImportExportRoundTripAndValidation) {
  std::string err;

  // 1. Brown-Conrady round-trip (OpenCV & PhotonVision)
  CalibrationRecord bc;
  bc.camera_model = gpu_apriltags::CameraModel::make_brown_conrady(
      812.5, 814.0, 643.2, 357.8, 1280, 720, -0.11, 0.028, 0.0007, -0.0005,
      -0.004);
  bc.reproj_error_px = 0.23;

  const nlohmann::json cv_bc = ExportOpenCvCalibrationJson(bc);
  EXPECT_EQ(cv_bc["image_width"], 1280);
  EXPECT_EQ(cv_bc["image_height"], 720);
  EXPECT_EQ(cv_bc["camera_matrix"]["rows"], 3);
  EXPECT_EQ(cv_bc["camera_matrix"]["cols"], 3);
  EXPECT_EQ(cv_bc["dist_coeffs"]["cols"], 5);
  CalibrationRecord cv_bc_rt;
  ASSERT_TRUE(ImportOpenCvCalibrationJson(cv_bc, &cv_bc_rt, &err)) << err;
  EXPECT_EQ(cv_bc_rt.camera_model.width, 1280);
  EXPECT_EQ(cv_bc_rt.camera_model.height, 720);
  EXPECT_EQ(cv_bc_rt.camera_model.distortion_model,
            gpu_apriltags::DistortionModel::BrownConrady);
  EXPECT_DOUBLE_EQ(cv_bc_rt.camera_model.fx, 812.5);
  EXPECT_DOUBLE_EQ(cv_bc_rt.camera_model.fy, 814.0);
  EXPECT_DOUBLE_EQ(cv_bc_rt.camera_model.cx, 643.2);
  EXPECT_DOUBLE_EQ(cv_bc_rt.camera_model.cy, 357.8);
  EXPECT_DOUBLE_EQ(cv_bc_rt.camera_model.k1, -0.11);
  EXPECT_DOUBLE_EQ(cv_bc_rt.camera_model.k2, 0.028);
  EXPECT_DOUBLE_EQ(cv_bc_rt.camera_model.p1, 0.0007);
  EXPECT_DOUBLE_EQ(cv_bc_rt.camera_model.p2, -0.0005);
  EXPECT_DOUBLE_EQ(cv_bc_rt.camera_model.k3, -0.004);

  const nlohmann::json pv_bc = ExportPhotonVisionCalibrationJson(bc);
  EXPECT_EQ(pv_bc["resolution"]["width"], 1280);
  EXPECT_EQ(pv_bc["cameraIntrinsics"]["type"], 6);
  EXPECT_EQ(pv_bc["lensModel"], "LENSMODEL_OPENCV");
  CalibrationRecord pv_bc_rt;
  ASSERT_TRUE(ImportPhotonVisionCalibrationJson(pv_bc, &pv_bc_rt, &err)) << err;
  EXPECT_EQ(pv_bc_rt.camera_model.distortion_model,
            gpu_apriltags::DistortionModel::BrownConrady);
  EXPECT_DOUBLE_EQ(pv_bc_rt.camera_model.fx, 812.5);
  EXPECT_DOUBLE_EQ(pv_bc_rt.camera_model.k3, -0.004);
  EXPECT_DOUBLE_EQ(pv_bc_rt.reproj_error_px, 0.23);
  EXPECT_EQ(pv_bc_rt.quality_label, "Good");

  // 2. Kannala-Brandt fisheye round-trip (OpenCV & PhotonVision)
  CalibrationRecord kb;
  kb.camera_model = gpu_apriltags::CameraModel::make_kannala_brandt(
      515.0, 516.0, 638.0, 362.0, 1280, 720, -0.045, 0.011, -0.002, 0.0003);
  kb.reproj_error_px = 0.48;

  const nlohmann::json cv_kb = ExportOpenCvCalibrationJson(kb);
  EXPECT_EQ(cv_kb["distortion_model"], "kannala_brandt");
  EXPECT_EQ(cv_kb["dist_coeffs"]["cols"], 4);
  CalibrationRecord cv_kb_rt;
  ASSERT_TRUE(ImportOpenCvCalibrationJson(cv_kb, &cv_kb_rt, &err)) << err;
  EXPECT_EQ(cv_kb_rt.camera_model.distortion_model,
            gpu_apriltags::DistortionModel::KannalaBrandt);
  EXPECT_DOUBLE_EQ(cv_kb_rt.camera_model.fisheye_k[0], -0.045);
  EXPECT_DOUBLE_EQ(cv_kb_rt.camera_model.fisheye_k[3], 0.0003);

  const nlohmann::json pv_kb = ExportPhotonVisionCalibrationJson(kb);
  EXPECT_EQ(pv_kb["lensModel"], "LENSMODEL_OPENCV_FISHEYE");
  CalibrationRecord pv_kb_rt;
  ASSERT_TRUE(ImportPhotonVisionCalibrationJson(pv_kb, &pv_kb_rt, &err)) << err;
  EXPECT_EQ(pv_kb_rt.camera_model.distortion_model,
            gpu_apriltags::DistortionModel::KannalaBrandt);
  EXPECT_DOUBLE_EQ(pv_kb_rt.camera_model.fisheye_k[1], 0.011);
  EXPECT_DOUBLE_EQ(pv_kb_rt.reproj_error_px, 0.48);
  EXPECT_EQ(pv_kb_rt.quality_label, "Fair");

  // 3. Reject malformed inputs (bad dimensions, negative fx, wrong coeff count, NaN)
  CalibrationRecord bad_out;
  nlohmann::json bad_fx = cv_bc;
  bad_fx["camera_matrix"]["data"][0] = -100.0;
  EXPECT_FALSE(ImportOpenCvCalibrationJson(bad_fx, &bad_out, &err));

  nlohmann::json bad_dim = cv_bc;
  bad_dim["image_width"] = 0;
  EXPECT_FALSE(ImportOpenCvCalibrationJson(bad_dim, &bad_out, &err));

  nlohmann::json bad_kb_coeffs = cv_kb;
  bad_kb_coeffs["dist_coeffs"] = {{"rows", 1}, {"cols", 5}, {"data", {0, 0, 0, 0, 0}}};
  EXPECT_FALSE(ImportOpenCvCalibrationJson(bad_kb_coeffs, &bad_out, &err));

  nlohmann::json bad_pv_nan = pv_bc;
  bad_pv_nan["cameraIntrinsics"]["data"][4] = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(ImportPhotonVisionCalibrationJson(bad_pv_nan, &bad_out, &err));

  nlohmann::json bad_pv_model = pv_bc;
  bad_pv_model["lensModel"] = "UNKNOWN_LENS";
  EXPECT_FALSE(ImportPhotonVisionCalibrationJson(bad_pv_model, &bad_out, &err));

  nlohmann::json bad_pv_rmse = pv_bc;
  bad_pv_rmse["calRMSE"] = -0.5;
  EXPECT_FALSE(ImportPhotonVisionCalibrationJson(bad_pv_rmse, &bad_out, &err));

  // 4. Reject physically implausible or folding imported camera models, and
  //    mark missing reproj_error / calRMSE as "Unknown" + imported=true (never
  //    0.0 -> "Good").
  nlohmann::json folding_bc = cv_bc;
  folding_bc["dist_coeffs"]["data"] = {-5.0, 0.0, 0.0, 0.0, 0.0};
  EXPECT_FALSE(ImportOpenCvCalibrationJson(folding_bc, &bad_out, &err));

  nlohmann::json tiny_fx = cv_bc;
  tiny_fx["camera_matrix"]["data"][0] = 5.0;  // < 0.15 * 1280
  EXPECT_FALSE(ImportOpenCvCalibrationJson(tiny_fx, &bad_out, &err));

  nlohmann::json bad_cx = pv_bc;
  bad_cx["cameraIntrinsics"]["data"][2] = 5000.0;  // far outside image
  EXPECT_FALSE(ImportPhotonVisionCalibrationJson(bad_cx, &bad_out, &err));

  EXPECT_TRUE(cv_bc_rt.imported);
  EXPECT_EQ(cv_bc_rt.quality_label, "Unknown");
  EXPECT_DOUBLE_EQ(cv_bc_rt.reproj_error_px, -1.0);
  // Persisting and reloading an imported record with Unknown quality succeeds.
  CalibrationRecord reloaded_unknown;
  ASSERT_TRUE(
      CalibrationRecordFromJson(cv_bc_rt.ToJson(), &reloaded_unknown, &err))
      << err;
  EXPECT_TRUE(reloaded_unknown.imported);
  EXPECT_EQ(reloaded_unknown.quality_label, "Unknown");
  EXPECT_DOUBLE_EQ(reloaded_unknown.reproj_error_px, -1.0);

  nlohmann::json pv_no_rmse = pv_bc;
  pv_no_rmse.erase("calRMSE");
  CalibrationRecord pv_unknown;
  ASSERT_TRUE(ImportPhotonVisionCalibrationJson(pv_no_rmse, &pv_unknown, &err))
      << err;
  EXPECT_TRUE(pv_unknown.imported);
  EXPECT_EQ(pv_unknown.quality_label, "Unknown");
  EXPECT_DOUBLE_EQ(pv_unknown.reproj_error_px, -1.0);

  // 5. Refuse imported "Poor" calibrations (RMS >= 0.80 px) across OpenCV and
  //    PhotonVision, while accepting "Fair" (< 0.80 px) and "Unknown" (no RMS).
  nlohmann::json cv_poor = cv_bc;
  cv_poor["reproj_error_px"] = 5.0;
  EXPECT_FALSE(ImportOpenCvCalibrationJson(cv_poor, &bad_out, &err));
  cv_poor["reproj_error_px"] = 0.80;
  EXPECT_FALSE(ImportOpenCvCalibrationJson(cv_poor, &bad_out, &err));
  nlohmann::json cv_fair = cv_bc;
  cv_fair["reproj_error_px"] = 0.79;
  CalibrationRecord cv_fair_rec;
  ASSERT_TRUE(ImportOpenCvCalibrationJson(cv_fair, &cv_fair_rec, &err)) << err;
  EXPECT_EQ(cv_fair_rec.quality_label, "Fair");

  nlohmann::json pv_poor = pv_bc;
  pv_poor["calRMSE"] = 5.0;
  EXPECT_FALSE(ImportPhotonVisionCalibrationJson(pv_poor, &bad_out, &err));
  pv_poor["calRMSE"] = 0.80;
  EXPECT_FALSE(ImportPhotonVisionCalibrationJson(pv_poor, &bad_out, &err));

  // FindUsableCalibration refuses Poor records even if hand-edited with a
  // mismatched Good label, while allowing Good, Fair, and Unknown.
  CameraConfigEntry cal_entry;
  CalibrationRecord poor_spoofed = bc;
  poor_spoofed.reproj_error_px = 5.0;
  poor_spoofed.quality_label = "Good";
  cal_entry.calibrations["1280x720"] = poor_spoofed;
  EXPECT_EQ(cal_entry.FindUsableCalibration(1280, 720), nullptr);
  cal_entry.calibrations["1280x720"] = pv_unknown;
  EXPECT_NE(cal_entry.FindUsableCalibration(1280, 720), nullptr);

  // Missing reproj_error_px defaults to -1.0 ("Unknown"), never 0.0 ("Good"),
  // even if quality_label claims Good; explicit -1.0 with a spoofed Good label
  // is rejected.
  {
    const CalibrationRecord default_rec;
    EXPECT_DOUBLE_EQ(default_rec.reproj_error_px, -1.0);

    nlohmann::json missing_rms = {
        {"camera_model",
         {{"distortion_model", "pinhole"},
          {"width", 1280},
          {"height", 720},
          {"fx", 780.0},
          {"fy", 780.0},
          {"cx", 640.0},
          {"cy", 360.0}}},
    };
    CalibrationRecord parsed;
    ASSERT_TRUE(CalibrationRecordFromJson(missing_rms, &parsed, &err)) << err;
    EXPECT_DOUBLE_EQ(parsed.reproj_error_px, -1.0);
    EXPECT_EQ(parsed.quality_label, "Unknown");

    nlohmann::json missing_rms_spoofed_good = missing_rms;
    missing_rms_spoofed_good["quality_label"] = "Good";
    CalibrationRecord parsed_spoofed;
    ASSERT_TRUE(
        CalibrationRecordFromJson(missing_rms_spoofed_good, &parsed_spoofed, &err))
        << err;
    EXPECT_DOUBLE_EQ(parsed_spoofed.reproj_error_px, -1.0);
    EXPECT_EQ(parsed_spoofed.quality_label, "Unknown");

    nlohmann::json neg_one_spoofed_good = missing_rms;
    neg_one_spoofed_good["imported"] = true;
    neg_one_spoofed_good["reproj_error_px"] = -1.0;
    neg_one_spoofed_good["quality_label"] = "Good";
    EXPECT_FALSE(
        CalibrationRecordFromJson(neg_one_spoofed_good, &bad_out, &err));

    nlohmann::json neg_one_unknown = missing_rms;
    neg_one_unknown["imported"] = true;
    neg_one_unknown["reproj_error_px"] = -1.0;
    neg_one_unknown["quality_label"] = "Unknown";
    CalibrationRecord parsed_unknown;
    ASSERT_TRUE(
        CalibrationRecordFromJson(neg_one_unknown, &parsed_unknown, &err))
        << err;
    EXPECT_DOUBLE_EQ(parsed_unknown.reproj_error_px, -1.0);
    EXPECT_EQ(parsed_unknown.quality_label, "Unknown");
  }
}

TEST(PersistenceTest, PipelineStagesRoundTripAndBackwardCompatibility) {
  const auto tmp_dir =
      UniqueTestTempDir("vision_pipeline_stages_persist_test");
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto cfg_path = tmp_dir / "config.json";

  // 1. Legacy config without pipeline_stages defaults cleanly to [apriltag]
  //    with zero warnings.
  {
    std::ofstream out(cfg_path);
    out << R"({
      "schema_version": 1,
      "cameras": {
        "usb-port-1": {
          "stable_key": "usb-port-1",
          "name": "front-left",
          "extrinsics": {
            "x_m": 0.25, "y_m": 0.0, "z_m": 0.45,
            "roll_deg": 0.0, "pitch_deg": -5.0, "yaw_deg": 0.0
          }
        }
      }
    })";
  }
  VisionConfig legacy_loaded;
  std::vector<std::string> warnings;
  std::string err;
  ASSERT_TRUE(LoadFromFileWithWarnings(cfg_path, &legacy_loaded, &warnings, &err))
      << err;
  EXPECT_TRUE(warnings.empty());
  ASSERT_EQ(legacy_loaded.cameras.count("usb-port-1"), 1u);
  const auto& leg_stages = legacy_loaded.cameras.at("usb-port-1").pipeline_stages;
  ASSERT_EQ(leg_stages.size(), 1u);
  EXPECT_EQ(leg_stages[0].id, "apriltag");
  EXPECT_EQ(leg_stages[0].kind, "apriltag");
  EXPECT_TRUE(leg_stages[0].enabled);

  // 2. Multi-stage config round-trips cleanly and affects ConfigContentHash.
  const uint64_t hash_before = ConfigContentHash(legacy_loaded);
  legacy_loaded.cameras.at("usb-port-1").pipeline_stages.push_back(
      PipelineStageSpec{
          .id = "note_color",
          .kind = "color",
          .enabled = true,
          .config = {{"color_space", "hsv"}, {"h_min", 15.0}, {"h_max", 40.0}},
      });
  legacy_loaded.cameras.at("usb-port-1").pipeline_stages.push_back(
      PipelineStageSpec{
          .id = "ml_obj",
          .kind = "ml_object",
          .enabled = false,
          .execution_mode = "async",
          .max_result_age_ms = 250.0,
          .config = {{"runtime", "stub"}, {"confidence_threshold", 0.65}},
      });
  legacy_loaded.cameras.at("usb-port-1").pipeline_stages.push_back(
      PipelineStageSpec{
          .id = "depth_main",
          .kind = "ml_depth",
          .enabled = true,
          .execution_mode = "async",
          .max_result_age_ms = 500.0,
          .config = {{"runtime", "stub"}, {"output_format", "metric_m"}},
      });
  EXPECT_TRUE(IsConfigDirty(legacy_loaded, hash_before));
  ASSERT_TRUE(SaveToFile(cfg_path, legacy_loaded, &err)) << err;

  VisionConfig rt_loaded;
  ASSERT_TRUE(LoadFromFile(cfg_path, &rt_loaded, &err)) << err;
  const auto& rt_stages = rt_loaded.cameras.at("usb-port-1").pipeline_stages;
  ASSERT_EQ(rt_stages.size(), 4u);
  EXPECT_EQ(rt_stages[1].id, "note_color");
  EXPECT_EQ(rt_stages[1].kind, "color");
  EXPECT_EQ(rt_stages[1].execution_mode, "sync");
  EXPECT_DOUBLE_EQ(rt_stages[1].config["h_min"].get<double>(), 15.0);
  EXPECT_EQ(rt_stages[2].id, "ml_obj");
  EXPECT_FALSE(rt_stages[2].enabled);
  EXPECT_EQ(rt_stages[2].execution_mode, "async");
  EXPECT_DOUBLE_EQ(rt_stages[2].max_result_age_ms, 250.0);
  EXPECT_EQ(rt_stages[3].id, "depth_main");
  EXPECT_EQ(rt_stages[3].kind, "ml_depth");
  EXPECT_TRUE(rt_stages[3].enabled);
  EXPECT_EQ(rt_stages[3].execution_mode, "async");
  EXPECT_DOUBLE_EQ(rt_stages[3].max_result_age_ms, 500.0);
  EXPECT_TRUE(HasEnabledAprilTagStage(rt_stages));
  EXPECT_TRUE(HasAnyEnabledStage(rt_stages));
  EXPECT_TRUE(PipelineNeedsColorFrames(rt_stages));

  // 3. Strict ImportJson rejects malformed/unknown/over-cap/empty/all-disabled
  //    pipeline_stages and invalid execution_mode/max_result_age_ms;
  //    non-AprilTag cameras (color/ml_object/ml_depth) load cleanly;
  //    lenient load faults invalid cameras with pipeline_stages_valid=false.
  VisionConfig bad_cfg;
  EXPECT_FALSE(ImportJsonString(
      R"({"cameras":{"k":{"name":"c","pipeline_stages":[{"id":"bad","kind":""}]}}})",
      &bad_cfg, &err));
  EXPECT_FALSE(ImportJsonString(
      R"({"cameras":{"k":{"name":"c","pipeline_stages":[{"id":"bad","kind":"colour"}]}}})",
      &bad_cfg, &err));
  EXPECT_FALSE(ImportJsonString(
      R"({"cameras":{"k":{"name":"c","pipeline_stages":[]}}})",
      &bad_cfg, &err));
  EXPECT_FALSE(ImportJsonString(
      R"({"cameras":{"k":{"name":"c","pipeline_stages":[{"id":"a","kind":"apriltag","enabled":false},{"id":"m","kind":"ml_object","enabled":false}]}}})",
      &bad_cfg, &err));
  EXPECT_FALSE(ImportJsonString(
      R"({"cameras":{"k":{"name":"c","pipeline_stages":[{"id":"a","kind":"apriltag","enabled":true,"execution_mode":"bogus"}]}}})",
      &bad_cfg, &err));
  EXPECT_FALSE(ImportJsonString(
      R"({"cameras":{"k":{"name":"c","pipeline_stages":[{"id":"a","kind":"apriltag","enabled":true,"max_result_age_ms":1.0}]}}})",
      &bad_cfg, &err));

  VisionConfig non_tag_cfg;
  ASSERT_TRUE(ImportJsonString(
      R"({"cameras":{"k":{"name":"ml-only","pipeline_stages":[{"id":"c","kind":"color","enabled":true}]}}})",
      &non_tag_cfg, &err))
      << err;
  const auto& color_only_stages = non_tag_cfg.cameras.at("k").pipeline_stages;
  EXPECT_FALSE(HasEnabledAprilTagStage(color_only_stages));
  EXPECT_TRUE(HasAnyEnabledStage(color_only_stages));
  EXPECT_TRUE(PipelineNeedsColorFrames(color_only_stages));

  VisionConfig depth_only_cfg;
  ASSERT_TRUE(ImportJsonString(
      R"({"cameras":{"k":{"name":"depth-only","pipeline_stages":[{"id":"d","kind":"ml_depth","enabled":true,"execution_mode":"async","config":{"runtime":"stub"}}]}}})",
      &depth_only_cfg, &err))
      << err;
  const auto& depth_only_stages =
      depth_only_cfg.cameras.at("k").pipeline_stages;
  EXPECT_FALSE(HasEnabledAprilTagStage(depth_only_stages));
  EXPECT_TRUE(HasAnyEnabledStage(depth_only_stages));
  EXPECT_TRUE(PipelineNeedsColorFrames(depth_only_stages));

  EXPECT_FALSE(PipelineNeedsColorFrames(DefaultPipelineStageSpecs()));
  EXPECT_FALSE(PipelineNeedsColorFrames({PipelineStageSpec{
      .id = "luma_blob",
      .kind = "color",
      .enabled = true,
      .config = {{"color_space", "luma"}},
  }}));
  {
    nlohmann::json too_many = nlohmann::json::array();
    for (size_t i = 0; i <= kMaxPipelineStages; ++i) {
      too_many.push_back({{"id", "s" + std::to_string(i)},
                          {"kind", "apriltag"},
                          {"enabled", true}});
    }
    nlohmann::json big_cfg = {
        {"cameras", {{"k", {{"name", "c"}, {"pipeline_stages", too_many}}}}}};
    EXPECT_FALSE(ImportJson(big_cfg, &bad_cfg, &err));
  }
  {
    std::ofstream out(cfg_path);
    out << R"({
      "schema_version": 1,
      "cameras": {
        "usb-port-1": {
          "stable_key": "usb-port-1",
          "name": "front-left",
          "extrinsics": {
            "x_m": 0.25, "y_m": 0.0, "z_m": 0.45,
            "roll_deg": 0.0, "pitch_deg": -5.0, "yaw_deg": 0.0
          },
          "pipeline_stages": [
            {"id": "bad", "kind": "colour", "enabled": true}
          ]
        }
      }
    })";
  }
  VisionConfig partial_loaded;
  warnings.clear();
  ASSERT_TRUE(LoadFromFileWithWarnings(cfg_path, &partial_loaded, &warnings, &err))
      << err;
  EXPECT_FALSE(warnings.empty());
  const auto& bad_cam = partial_loaded.cameras.at("usb-port-1");
  EXPECT_FALSE(bad_cam.pipeline_stages_valid);
  EXPECT_NE(bad_cam.pipeline_stages_error.find("colour"), std::string::npos);
  EXPECT_TRUE(bad_cam.pipeline_stages.empty());
  ASSERT_TRUE(bad_cam.raw_invalid_pipeline_stages.has_value());
  ASSERT_EQ(bad_cam.raw_invalid_pipeline_stages->size(), 1u);
  EXPECT_EQ((*bad_cam.raw_invalid_pipeline_stages)[0].at("kind"), "colour");

  // Save + reload must preserve the raw invalid pipeline_stages array rather
  // than overwriting it with [].
  ASSERT_TRUE(SaveToFile(cfg_path, partial_loaded, &err)) << err;
  {
    std::ifstream in(cfg_path);
    nlohmann::json disk_json;
    in >> disk_json;
    const auto& disk_stages =
        disk_json.at("cameras").at("usb-port-1").at("pipeline_stages");
    ASSERT_TRUE(disk_stages.is_array());
    ASSERT_EQ(disk_stages.size(), 1u);
    EXPECT_EQ(disk_stages[0].at("kind"), "colour");
  }
  VisionConfig reloaded_bad_stages;
  warnings.clear();
  ASSERT_TRUE(LoadFromFileWithWarnings(cfg_path, &reloaded_bad_stages, &warnings,
                                       &err))
      << err;
  EXPECT_FALSE(warnings.empty());
  const auto& reloaded_bad_cam = reloaded_bad_stages.cameras.at("usb-port-1");
  EXPECT_FALSE(reloaded_bad_cam.pipeline_stages_valid);
  EXPECT_NE(reloaded_bad_cam.pipeline_stages_error.find("colour"),
            std::string::npos);
  ASSERT_TRUE(reloaded_bad_cam.raw_invalid_pipeline_stages.has_value());

  std::filesystem::remove_all(tmp_dir);
}

TEST(RecordedCameraSourceTest,
     DiscoverMultiCameraFallbackLoopAndManualPacing) {
  const auto tmp_dir = UniqueTestTempDir("vision_recorded_src_test");
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      400.0, 400.0, 32.0, 24.0, 64, 48);
  const auto ext_fl =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.20, 0.50, 0.0, -5.0, 15.0);
  const auto ext_fr =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.20, 0.50, 0.0, -5.0, -15.0);

  auto write_sidecar_frame = [&](const std::string& cam_name, uint32_t cam_id,
                                 const CameraExtrinsics& ext, int64_t ts_ns,
                                 uint8_t fill_px) {
    PipelineConfig pcfg;
    pcfg.camera_id = cam_id;
    pcfg.camera_name = cam_name;
    pcfg.camera_model = cam_model;
    pcfg.extrinsics = ext;

    FrameMetadata meta;
    meta.camera_id = cam_id;
    meta.capture_time_ns = ts_ns;
    meta.width = 64;
    meta.height = 48;
    meta.stride = 64;
    meta.format = PixelFormat::kGray8;
    Frame f = Frame::Owned(meta, std::vector<uint8_t>(64 * 48, fill_px));

    FrameResult res;
    res.camera_id = cam_id;
    res.camera_name = cam_name;
    res.capture_time_ns = ts_ns;
    res.width = 64;
    res.height = 48;

    FrameRecorder rec({.output_dir = tmp_dir});
    ASSERT_TRUE(rec.WriteNow(f, res, pcfg, "sampled"));
  };

  // 1. Single-camera recording directory: DiscoverRecordedCameras + auto-fallback.
  const auto single_dir = tmp_dir / "single";
  {
    std::filesystem::create_directories(single_dir);
    PipelineConfig pcfg;
    pcfg.camera_id = 7;
    pcfg.camera_name = "only_cam";
    pcfg.camera_model = cam_model;
    pcfg.extrinsics = ext_fl;
    FrameRecorder rec({.output_dir = single_dir});
    for (int i = 0; i < 3; ++i) {
      FrameMetadata meta;
      meta.camera_id = 7;
      meta.capture_time_ns = 1'000'000'000LL + i * 20'000'000LL;
      meta.width = 64;
      meta.height = 48;
      meta.stride = 64;
      Frame f = Frame::Owned(meta, std::vector<uint8_t>(64 * 48, 50 + i));
      FrameResult res;
      res.camera_id = 7;
      res.camera_name = "only_cam";
      res.capture_time_ns = meta.capture_time_ns;
      res.width = 64;
      res.height = 48;
      ASSERT_TRUE(rec.WriteNow(f, res, pcfg, "sampled"));
    }
  }

  std::string err;
  const auto single_cams = DiscoverRecordedCameras(single_dir, &err);
  ASSERT_EQ(single_cams.size(), 1u) << err;
  EXPECT_EQ(single_cams[0].camera_name, "only_cam");
  EXPECT_EQ(single_cams[0].frame_count, 3u);
  EXPECT_EQ(single_cams[0].width, 64u);
  EXPECT_EQ(single_cams[0].height, 48u);
  EXPECT_NEAR(single_cams[0].estimated_fps, 50.0, 0.5);
  ASSERT_TRUE(single_cams[0].camera_model.has_value());
  ASSERT_TRUE(single_cams[0].extrinsics.has_value());
  EXPECT_NEAR(single_cams[0].extrinsics->y_m, 0.20, 1e-6);

  // Even when config.name differs, single-camera dir auto-falls back + loops.
  int64_t sim_now = 50'000'000'000LL;
  {
    CameraSourceConfig scfg;
    scfg.camera_id = 99;
    scfg.name = "different_name";
    scfg.width = 0;
    scfg.height = 0;
    scfg.device_path = std::string(kRecordingDevicePrefix) + single_dir.string();
    RecordedCameraSource src(
        scfg, RecordedCameraSource::Options{
                  .pacing = RecordedCameraSource::Pacing::kManual,
                  .host_clock = [&]() { return sim_now; },
                  .loop = true,
              });
    std::vector<Frame> emitted;
    src.SetFrameCallback([&](const Frame& f) { emitted.push_back(f.Clone()); });
    ASSERT_TRUE(src.Start()) << src.last_error();
    EXPECT_EQ(src.frame_count(), 3u);
    EXPECT_EQ(src.clock_domain(), ClockDomain::kHostMonotonic);

    EXPECT_TRUE(src.HasDueFrame(sim_now));
    EXPECT_EQ(src.DeliverUntil(sim_now, 1), 1u);
    sim_now += 20'000'000LL;
    EXPECT_EQ(src.DeliverUntil(sim_now, 1), 1u);
    sim_now += 20'000'000LL;
    EXPECT_EQ(src.DeliverUntil(sim_now, 1), 1u);
    // Advance past end_rel_ns (60ms from start) to trigger loop wrap + frame 0.
    sim_now += 20'000'000LL;
    EXPECT_EQ(src.DeliverUntil(sim_now, 1), 1u);
    EXPECT_EQ(src.loop_count(), 1u);
    ASSERT_EQ(emitted.size(), 4u);
    EXPECT_EQ(emitted[0].capture_time_ns(), 50'000'000'000LL);
    EXPECT_EQ(emitted[0].metadata().raw_timestamp_ns, 1'000'000'000LL);
    EXPECT_EQ(emitted[1].capture_time_ns(), 50'020'000'000LL);
    EXPECT_EQ(emitted[2].capture_time_ns(), 50'040'000'000LL);
    // Wrapped frame must remain strictly monotonic on the node clock.
    EXPECT_EQ(emitted[3].capture_time_ns(), 50'060'000'000LL);
    EXPECT_EQ(emitted[3].metadata().raw_timestamp_ns, 1'000'000'000LL);
    src.Stop();
  }

  // 2. Multi-camera directory: fails closed when ambiguous, selects cleanly
  //    when recording_camera_name is set.
  const auto multi_dir = tmp_dir / "multi";
  {
    std::filesystem::create_directories(multi_dir);
    auto write_to = [&](const std::string& name, uint32_t cid,
                        const CameraExtrinsics& ext, int64_t ts, uint8_t px) {
      PipelineConfig pcfg;
      pcfg.camera_id = cid;
      pcfg.camera_name = name;
      pcfg.camera_model = cam_model;
      pcfg.extrinsics = ext;
      FrameMetadata meta;
      meta.camera_id = cid;
      meta.capture_time_ns = ts;
      meta.width = 64;
      meta.height = 48;
      meta.stride = 64;
      Frame f = Frame::Owned(meta, std::vector<uint8_t>(64 * 48, px));
      FrameResult res;
      res.camera_id = cid;
      res.camera_name = name;
      res.capture_time_ns = ts;
      res.width = 64;
      res.height = 48;
      FrameRecorder rec({.output_dir = multi_dir});
      ASSERT_TRUE(rec.WriteNow(f, res, pcfg, "sampled"));
    };
    write_to("front_left", 0, ext_fl, 2'000'000'000LL, 11);
    write_to("front_right", 1, ext_fr, 2'000'000'000LL, 22);
    write_to("front_right", 1, ext_fr, 2'040'000'000LL, 23);
  }
  (void)write_sidecar_frame;

  const auto multi_cams = DiscoverRecordedCameras(multi_dir, &err);
  ASSERT_EQ(multi_cams.size(), 2u) << err;

  {
    CameraSourceConfig ambig_cfg;
    ambig_cfg.camera_id = 99;
    ambig_cfg.name = "unknown_cam";
    ambig_cfg.width = 64;
    ambig_cfg.height = 48;
    ambig_cfg.device_path = multi_dir.string();
    RecordedCameraSource ambig_src(
        ambig_cfg, RecordedCameraSource::Pacing::kManual,
        [&]() { return sim_now; });
    EXPECT_FALSE(ambig_src.Start());
    EXPECT_NE(ambig_src.last_error().find("front_left"), std::string::npos);
    EXPECT_NE(ambig_src.last_error().find("front_right"), std::string::npos);
  }

  {
    CameraSourceConfig sel_cfg;
    sel_cfg.camera_id = 0;
    sel_cfg.name = "ignored";
    sel_cfg.width = 64;
    sel_cfg.height = 48;
    sel_cfg.device_path = multi_dir.string();
    RecordedCameraSource sel_src(
        sel_cfg, RecordedCameraSource::Options{
                     .pacing = RecordedCameraSource::Pacing::kManual,
                     .host_clock = [&]() { return sim_now; },
                     .recording_camera_name = "front_right",
                     .replay_fps = 100.0,
                 });
    std::vector<uint8_t> first_pixels;
    sel_src.SetFrameCallback([&](const Frame& f) {
      if (f.holds_image()) first_pixels.push_back(f.data()[0]);
    });
    ASSERT_TRUE(sel_src.Start()) << sel_src.last_error();
    EXPECT_EQ(sel_src.frame_count(), 2u);
    EXPECT_NEAR(sel_src.NegotiatedMode().fps, 100.0, 1e-6);
    EXPECT_EQ(sel_src.DeliverUntil(sim_now, 1), 1u);
    sim_now += 10'000'000LL;
    EXPECT_EQ(sel_src.DeliverUntil(sim_now, 1), 1u);
    ASSERT_EQ(first_pixels.size(), 2u);
    EXPECT_EQ(first_pixels[0], 22);
    EXPECT_EQ(first_pixels[1], 23);
    sel_src.Stop();
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST(CameraRunnerTest, NormalProcessingImuLookupAndLiveStageSwap) {
  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, -0.05, 0.50, 0.0, -4.0, 0.0);
  const double true_yaw = 0.12;
  const auto T_true = MakeFieldRobotPose(2.6, 3.9, true_yaw, 0.0);

  std::vector<uint8_t> gray;
  ASSERT_GE(RenderFieldTagsGray8(layout, cam, ext, T_true, gray).size(), 2u);

  const auto rec_dir = UniqueTestTempDir("vision_runner_rec_test");
  std::filesystem::remove_all(rec_dir);
  auto recorder = std::make_shared<FrameRecorder>(
      FrameRecorder::Options{.output_dir = rec_dir, .sample_hz = 100.0});

  int64_t queried_imu_ts = 0;
  std::vector<CameraRunnerUpdate> updates;
  std::mutex updates_mu;
  std::condition_variable updates_cv;

  CameraRunner::Config rcfg;
  rcfg.pipeline_config.camera_id = 1;
  rcfg.pipeline_config.camera_name = "front_left";
  rcfg.pipeline_config.detector.backend = "cpu";
  rcfg.pipeline_config.detector.min_decision_margin = 15.0;
  rcfg.pipeline_config.camera_model = cam;
  rcfg.pipeline_config.extrinsics = ext;
  rcfg.pipeline_config.layout = layout;
  rcfg.pipeline_config.latency_offset_ms = 2.0;
  rcfg.recorder = recorder;
  rcfg.auto_record = true;
  rcfg.imu_lookup = [&](int64_t ts_ns) -> std::optional<gpu_apriltags::ImuPrior> {
    queried_imu_ts = ts_ns;
    return gpu_apriltags::ImuPrior::make_planar_floor_heading(
        true_yaw, 0.02, 0.05, 0.0, 0.05);
  };

  CameraRunner runner(std::move(rcfg));
  runner.SetOnFrameUpdate([&](const CameraRunnerUpdate& u) {
    std::lock_guard lk(updates_mu);
    updates.push_back(u);
    updates_cv.notify_all();
  });
  ASSERT_TRUE(runner.Start());

  FrameMetadata meta;
  meta.camera_id = 1;
  meta.sequence_number = 1;
  meta.capture_time_ns = 1'000'000'000LL;
  meta.timestamp_kind = TimestampKind::kStartOfExposure;
  meta.exposure_ns = 6'000'000ULL;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  meta.format = PixelFormat::kGray8;
  Frame frame1 = Frame::Owned(meta, gray);

  ASSERT_TRUE(runner.PublishFrame(frame1));
  {
    std::unique_lock lk(updates_mu);
    ASSERT_TRUE(updates_cv.wait_for(lk, std::chrono::seconds(5),
                                    [&]() { return updates.size() >= 1u; }));
    EXPECT_EQ(queried_imu_ts, 1'001'000'000LL);
    EXPECT_EQ(updates[0].frames_captured, 1u);
    EXPECT_EQ(updates[0].frames_processed, 1u);
    EXPECT_TRUE(updates[0].result.success);
    EXPECT_TRUE(updates[0].result.pose.valid);
    EXPECT_TRUE(updates[0].result.pose.used_imu_prior);
    EXPECT_EQ(updates[0].result.capture_time_ns, 1'001'000'000LL);
    EXPECT_TRUE(updates[0].result.objects.empty());
    ASSERT_NE(updates[0].frame, nullptr);
  }

  // Live stage swap via runner.pipeline() adds StubMlBackend stage while running.
  std::string err;
  ASSERT_TRUE(runner.pipeline()->ConfigureStagesFromSpecs(
      {
          PipelineStageSpec{.id = "apriltag", .kind = "apriltag", .enabled = true},
          PipelineStageSpec{
              .id = "ml",
              .kind = "ml_object",
              .enabled = true,
              .config = {{"runtime", "stub"},
                         {"options",
                          {{"detections",
                            nlohmann::json::array({{
                                {"class_id", 0},
                                {"label", "coral"},
                                {"confidence", 0.95},
                                {"bbox_norm", {0.2, 0.3, 0.1, 0.1}},
                            }})}}}},
          },
      },
      &err))
      << err;

  meta.sequence_number = 2;
  meta.capture_time_ns = 1'050'000'000LL;
  ASSERT_TRUE(runner.PublishFrame(Frame::Owned(meta, gray)));
  {
    std::unique_lock lk(updates_mu);
    ASSERT_TRUE(updates_cv.wait_for(lk, std::chrono::seconds(5),
                                    [&]() { return updates.size() >= 2u; }));
    EXPECT_EQ(updates[1].frames_processed, 2u);
    EXPECT_TRUE(updates[1].result.pose.valid);
    ASSERT_EQ(updates[1].result.objects.size(), 1u);
    EXPECT_EQ(updates[1].result.objects[0].label, "coral");
  }

  runner.Stop();
  recorder->Flush();
  EXPECT_GE(recorder->frames_written(), 1u);
  std::filesystem::remove_all(rec_dir);
}

TEST(CameraRunnerTest, StartupRecoveryGraceAndStallTracking) {
  struct GraceMockSource final : public CameraSource {
    std::atomic<bool> running{false};
    std::atomic<bool> connected{false};
    std::atomic<bool> starting{true};
    std::atomic<bool> recovering{false};
    FrameCallback fcb;
    ConnectionCallback ccb;

    uint32_t camera_id() const override { return 0; }
    std::string device_id() const override { return "mock:grace"; }
    std::string name() const override { return "grace"; }
    std::vector<CameraMode> SupportedModes() const override {
      return {CurrentMode()};
    }
    CameraMode CurrentMode() const override {
      return {64, 48, 30.0, PixelFormat::kGray8};
    }
    bool SetMode(const CameraMode&) override { return true; }
    CameraControls GetControls() const override { return {}; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback cb) override { fcb = std::move(cb); }
    void SetConnectionCallback(ConnectionCallback cb) override {
      ccb = std::move(cb);
    }
    bool Start() override {
      running = true;
      connected = true;
      return true;
    }
    void Stop() override {
      running = false;
      connected = false;
    }
    bool IsRunning() const override { return running; }
    bool IsConnected() const override { return connected; }
    bool IsStarting() const override { return starting; }
    bool IsRecovering() const override { return recovering; }
  };

  int64_t now_ns = 1'000'000'000LL;
  auto mock = std::make_unique<GraceMockSource>();
  auto* mock_ptr = mock.get();

  CameraRunner::Config rcfg;
  rcfg.pipeline_config.detector.backend = "cpu";
  rcfg.pipeline_config.camera_model =
      gpu_apriltags::CameraModel::make_pinhole(100.0, 100.0, 32.0, 24.0, 64, 48);
  rcfg.initial_source = std::move(mock);
  rcfg.clock_fn = [&]() { return now_ns; };
  rcfg.frame_timeout_ns = 500'000'000LL;
  rcfg.first_frame_timeout_ns = 3'000'000'000LL;
  rcfg.startup_grace_ns = 5'000'000'000LL;

  CameraRunner runner(std::move(rcfg));
  runner.WithSource([](CameraSource* s) {
    ASSERT_NE(s, nullptr);
    s->Start();
  });

  // 1. IsStarting() extends grace to startup_grace_ns (5 s).
  EXPECT_TRUE(runner.IsStarting());
  EXPECT_FALSE(runner.IsRecovering());
  EXPECT_FALSE(runner.IsStalled(now_ns + 4'000'000'000LL));
  EXPECT_TRUE(runner.IsStalled(now_ns + 5'500'000'000LL));

  // 2. Once connected & IsRecovering() == true, IsStalled() never trips.
  mock_ptr->starting = false;
  mock_ptr->recovering = true;
  EXPECT_FALSE(runner.IsStarting());
  EXPECT_TRUE(runner.IsRecovering());
  EXPECT_FALSE(runner.IsStalled(now_ns + 10'000'000'000LL));

  // 3. Deliver a frame, end recovery, and verify normal 500 ms frame timeout.
  mock_ptr->recovering = false;
  now_ns += 1'000'000'000LL;
  FrameMetadata meta;
  meta.width = 64;
  meta.height = 48;
  meta.stride = 64;
  meta.capture_time_ns = now_ns;
  mock_ptr->fcb(Frame::Owned(meta, std::vector<uint8_t>(64 * 48, 100)));
  EXPECT_FALSE(runner.IsStalled(now_ns + 200'000'000LL));
  EXPECT_TRUE(runner.IsStalled(now_ns + 600'000'000LL));
  runner.Stop();
}

TEST(CameraRunnerTest, BoundedStopDetachesWedgedSourceAndClearsCallbacks) {
  struct WedgedSource final : public CameraSource {
    std::shared_future<void> release_stop;
    std::promise<void> entered_stop;
    std::atomic<bool> stop_called{false};
    std::atomic<bool> destroyed{false};
    std::atomic<bool> running{false};

    WedgedSource(std::shared_future<void> rel)
        : release_stop(std::move(rel)) {}
    ~WedgedSource() override { destroyed = true; }

    uint32_t camera_id() const override { return 0; }
    std::string device_id() const override { return "mock:wedged"; }
    std::string name() const override { return "wedged"; }
    std::vector<CameraMode> SupportedModes() const override {
      return {CurrentMode()};
    }
    CameraMode CurrentMode() const override {
      return {64, 48, 30.0, PixelFormat::kGray8};
    }
    bool SetMode(const CameraMode&) override { return true; }
    CameraControls GetControls() const override { return {}; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback) override {}
    void SetConnectionCallback(ConnectionCallback) override {}
    bool Start() override {
      running = true;
      return true;
    }
    void Stop() override {
      running = false;
      if (!stop_called.exchange(true)) {
        entered_stop.set_value();
      }
      release_stop.wait();
    }
    bool IsRunning() const override { return running; }
    bool IsConnected() const override { return running; }
  };

  std::promise<void> release_promise;
  auto release_future = release_promise.get_future().share();
  auto wedged = std::make_unique<WedgedSource>(release_future);
  auto entered_future = wedged->entered_stop.get_future();

  auto callback_sentinel = std::make_shared<int>(42);
  {
    CameraRunner::Config rcfg;
    rcfg.pipeline_config.detector.backend = "cpu";
    rcfg.pipeline_config.camera_model =
        gpu_apriltags::CameraModel::make_pinhole(100.0, 100.0, 32.0, 24.0, 64, 48);
    rcfg.initial_source = std::move(wedged);
    rcfg.stop_timeout_ms = 50;
    rcfg.imu_lookup = [callback_sentinel](int64_t) {
      return std::optional<gpu_apriltags::ImuPrior>{};
    };

    CameraRunner runner(std::move(rcfg));
    runner.SetOnFrameUpdate([callback_sentinel](const CameraRunnerUpdate&) {});
    runner.SetOnDimensionChange([callback_sentinel](uint32_t, uint32_t) {});
    runner.SetOnConnectionEvent(
        [callback_sentinel](ConnectionState, std::string_view) {});
    EXPECT_GT(callback_sentinel.use_count(), 1);
    ASSERT_TRUE(runner.Start());

    const auto t0 = std::chrono::steady_clock::now();
    runner.Stop(50);
    const auto elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t0)
            .count();
    EXPECT_LT(elapsed_ms, 500);
    entered_future.wait();

    // All caller callbacks must have been cleared synchronously under lock before
    // Stop() returned, even while the wedged SourceHolder is still blocked.
    EXPECT_EQ(callback_sentinel.use_count(), 1);
  }

  // CameraRunner is destroyed while WedgedSource::Stop() is still blocked.
  EXPECT_EQ(callback_sentinel.use_count(), 1);

  // Release the wedged source cleanly before test exit.
  release_promise.set_value();
  std::this_thread::sleep_for(std::chrono::milliseconds(30));
}

TEST(CameraRunnerTest, SourceDropsCountedOnceAndPreservedAcrossReconnect) {
  static constexpr uint32_t kWidthPx = 64;
  static constexpr uint32_t kHeightPx = 48;
  static constexpr double kFps = 30.0;
  static constexpr double kFocalPx = 100.0;
  static constexpr uint8_t kFillLuma = 96u;
  static constexpr int64_t kStartTimeNs = 10LL * kNsPerS;
  static constexpr int64_t kFirstRetryNs = 100LL * kNsPerMs;
  static constexpr int64_t kRetryAdvanceNs = 200LL * kNsPerMs;
  static constexpr uint64_t kSrc1InitialDrops = 5u;
  static constexpr uint64_t kSrc1MidDrops = 7u;
  static constexpr uint64_t kSrc1FinalDrops = 8u;
  static constexpr uint64_t kSrc2Drops = 4u;
  static constexpr uint64_t kManualSrcADrops = 3u;
  static constexpr uint64_t kManualSrcBDrops = 2u;

  struct DropSourceHandle {
    std::atomic<bool> running{false};
    std::atomic<bool> connected{false};
    std::atomic<uint64_t> dropped{0};
    std::mutex cb_mu;
    FrameCallback fcb;
    ConnectionCallback ccb;

    void EmitFrame(int64_t capture_ns, uint64_t seq) {
      FrameCallback cb;
      {
        std::lock_guard lk(cb_mu);
        cb = fcb;
      }
      if (!cb) return;
      FrameMetadata meta;
      meta.width = kWidthPx;
      meta.height = kHeightPx;
      meta.stride = kWidthPx;
      meta.format = PixelFormat::kGray8;
      meta.sequence_number = seq;
      meta.capture_time_ns = capture_ns;
      cb(Frame::Owned(meta,
                      std::vector<uint8_t>(kWidthPx * kHeightPx, kFillLuma)));
    }
  };

  struct StubDropSource final : public CameraSource {
    std::shared_ptr<DropSourceHandle> handle;
    std::string id;

    StubDropSource(std::shared_ptr<DropSourceHandle> h, std::string dev_id)
        : handle(std::move(h)), id(std::move(dev_id)) {}

    uint32_t camera_id() const override { return 0; }
    std::string device_id() const override { return id; }
    std::string name() const override { return id; }
    std::vector<CameraMode> SupportedModes() const override {
      return {CurrentMode()};
    }
    CameraMode CurrentMode() const override {
      return {kWidthPx, kHeightPx, kFps, PixelFormat::kGray8};
    }
    bool SetMode(const CameraMode&) override { return true; }
    CameraControls GetControls() const override { return {}; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback cb) override {
      std::lock_guard lk(handle->cb_mu);
      handle->fcb = std::move(cb);
    }
    void SetConnectionCallback(ConnectionCallback cb) override {
      std::lock_guard lk(handle->cb_mu);
      handle->ccb = std::move(cb);
    }
    bool Start() override {
      handle->running.store(true, std::memory_order_release);
      handle->connected.store(true, std::memory_order_release);
      return true;
    }
    void Stop() override {
      handle->running.store(false, std::memory_order_release);
      handle->connected.store(false, std::memory_order_release);
    }
    bool IsRunning() const override {
      return handle->running.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return handle->connected.load(std::memory_order_acquire);
    }
    uint64_t dropped_frames() const override {
      return handle->dropped.load(std::memory_order_relaxed);
    }
  };

  // Part 1: manage_source_reconnect = true must count source drops 1x (never
  // 2x), add mailbox drops accurately, and preserve prior source drops across
  // disconnect and reconnect.
  {
    int64_t sim_now_ns = kStartTimeNs;
    auto h1 = std::make_shared<DropSourceHandle>();
    auto h2 = std::make_shared<DropSourceHandle>();
    int factory_calls = 0;

    CameraRunner::Config rcfg;
    rcfg.pipeline_config.detector.backend = "cpu";
    rcfg.pipeline_config.camera_model =
        gpu_apriltags::CameraModel::make_pinhole(
            kFocalPx, kFocalPx, kWidthPx * 0.5, kHeightPx * 0.5, kWidthPx,
            kHeightPx);
    rcfg.source_config.width = kWidthPx;
    rcfg.source_config.height = kHeightPx;
    rcfg.source_config.fps = kFps;
    rcfg.manage_source_reconnect = true;
    rcfg.first_retry_ns = kFirstRetryNs;
    rcfg.max_retry_ns = kFirstRetryNs;
    rcfg.clock_fn = [&]() { return sim_now_ns; };
    rcfg.source_factory = [&](const CameraSourceConfig&)
        -> std::unique_ptr<CameraSource> {
      ++factory_calls;
      if (factory_calls == 1) {
        return std::make_unique<StubDropSource>(h1, "mock:drop_1");
      }
      return std::make_unique<StubDropSource>(h2, "mock:drop_2");
    };

    CameraRunner runner(std::move(rcfg));
    EXPECT_FALSE(runner.RunStepOnce(sim_now_ns));
    ASSERT_EQ(factory_calls, 1);
    EXPECT_TRUE(runner.GetStats().connected);
    EXPECT_EQ(runner.GetStats().dropped_frames, 0u);
    EXPECT_EQ(runner.dropped_frames(), 0u);

    // Repeated polling must count source drops exactly 1x, never 2x.
    h1->dropped.store(kSrc1InitialDrops, std::memory_order_relaxed);
    EXPECT_FALSE(runner.RunStepOnce(sim_now_ns));
    EXPECT_FALSE(runner.RunStepOnce(sim_now_ns));
    EXPECT_EQ(runner.GetStats().dropped_frames, kSrc1InitialDrops);
    EXPECT_EQ(runner.dropped_frames(), kSrc1InitialDrops);

    // Overwriting an unread mailbox frame adds +1 mailbox drop on top of source
    // drops.
    h1->dropped.store(kSrc1MidDrops, std::memory_order_relaxed);
    h1->EmitFrame(sim_now_ns, 1u);
    h1->EmitFrame(sim_now_ns + kNsPerMs, 2u);
    CameraRunnerUpdate update;
    ASSERT_TRUE(runner.RunStepOnce(sim_now_ns + kNsPerMs, &update));
    constexpr uint64_t kMailboxDrops = 1u;
    EXPECT_EQ(update.dropped_frames, kMailboxDrops + kSrc1MidDrops);
    EXPECT_EQ(runner.GetStats().dropped_frames, kMailboxDrops + kSrc1MidDrops);
    EXPECT_EQ(runner.dropped_frames(), kMailboxDrops + kSrc1MidDrops);

    // Disconnect src1 with one additional drop before teardown; during backoff
    // (no active source), all prior source drops must remain accounted for.
    h1->dropped.store(kSrc1FinalDrops, std::memory_order_relaxed);
    h1->running.store(false, std::memory_order_release);
    h1->connected.store(false, std::memory_order_release);
    EXPECT_FALSE(runner.RunStepOnce(sim_now_ns + 2LL * kNsPerMs));
    EXPECT_FALSE(runner.HasSource());
    EXPECT_EQ(runner.GetStats().dropped_frames,
              kMailboxDrops + kSrc1FinalDrops);
    EXPECT_EQ(runner.dropped_frames(), kMailboxDrops + kSrc1FinalDrops);

    // Advance past retry backoff to reconnect src2 (starting at 0 drops).
    sim_now_ns += kRetryAdvanceNs;
    EXPECT_FALSE(runner.RunStepOnce(sim_now_ns));
    ASSERT_EQ(factory_calls, 2);
    EXPECT_TRUE(runner.HasSource());
    EXPECT_TRUE(runner.GetStats().connected);
    EXPECT_EQ(runner.GetStats().reconnects, 1u);
    EXPECT_EQ(runner.GetStats().dropped_frames,
              kMailboxDrops + kSrc1FinalDrops);

    // New drops on src2 accumulate on top of retired src1 drops + mailbox drops.
    h2->dropped.store(kSrc2Drops, std::memory_order_relaxed);
    h2->EmitFrame(sim_now_ns + kNsPerMs, 3u);
    ASSERT_TRUE(runner.RunStepOnce(sim_now_ns + kNsPerMs, &update));
    const uint64_t expected_total =
        kMailboxDrops + kSrc1FinalDrops + kSrc2Drops;
    EXPECT_EQ(update.dropped_frames, expected_total);
    EXPECT_EQ(runner.GetStats().dropped_frames, expected_total);
    EXPECT_EQ(runner.dropped_frames(), expected_total);

    runner.Stop();
    EXPECT_EQ(runner.GetStats().dropped_frames, expected_total);
    EXPECT_EQ(runner.dropped_frames(), expected_total);
  }

  // Part 2: manage_source_reconnect = false must also count source drops 1x and
  // preserve prior source drops across DetachSource() / AttachSource().
  {
    int64_t sim_now_ns = kStartTimeNs;
    auto ha = std::make_shared<DropSourceHandle>();
    auto hb = std::make_shared<DropSourceHandle>();

    CameraRunner::Config rcfg;
    rcfg.pipeline_config.detector.backend = "cpu";
    rcfg.pipeline_config.camera_model =
        gpu_apriltags::CameraModel::make_pinhole(
            kFocalPx, kFocalPx, kWidthPx * 0.5, kHeightPx * 0.5, kWidthPx,
            kHeightPx);
    rcfg.initial_source = std::make_unique<StubDropSource>(ha, "mock:manual_a");
    rcfg.manage_source_reconnect = false;
    rcfg.clock_fn = [&]() { return sim_now_ns; };

    CameraRunner runner(std::move(rcfg));
    runner.WithSource([](CameraSource* src) {
      ASSERT_NE(src, nullptr);
      ASSERT_TRUE(src->Start());
    });

    ha->dropped.store(kManualSrcADrops, std::memory_order_relaxed);
    ha->EmitFrame(sim_now_ns, 1u);
    ha->EmitFrame(sim_now_ns + kNsPerMs, 2u);
    CameraRunnerUpdate update;
    ASSERT_TRUE(runner.RunStepOnce(sim_now_ns + kNsPerMs, &update));
    constexpr uint64_t kManualMailboxDrops = 1u;
    EXPECT_EQ(update.dropped_frames, kManualMailboxDrops + kManualSrcADrops);
    EXPECT_EQ(runner.GetStats().dropped_frames,
              kManualMailboxDrops + kManualSrcADrops);
    EXPECT_EQ(runner.dropped_frames(), kManualMailboxDrops + kManualSrcADrops);

    runner.DetachSource();
    EXPECT_FALSE(runner.HasSource());
    EXPECT_EQ(runner.GetStats().dropped_frames,
              kManualMailboxDrops + kManualSrcADrops);
    EXPECT_EQ(runner.dropped_frames(), kManualMailboxDrops + kManualSrcADrops);

    ASSERT_TRUE(runner.AttachSource(
        std::make_unique<StubDropSource>(hb, "mock:manual_b"),
        /*start_if_enabled=*/true));
    hb->dropped.store(kManualSrcBDrops, std::memory_order_relaxed);
    const uint64_t expected_manual_total =
        kManualMailboxDrops + kManualSrcADrops + kManualSrcBDrops;
    EXPECT_EQ(runner.GetStats().dropped_frames, expected_manual_total);
    EXPECT_EQ(runner.dropped_frames(), expected_manual_total);

    runner.Stop();
    EXPECT_EQ(runner.GetStats().dropped_frames, expected_manual_total);
  }
}

TEST(CameraRunnerTest, StallRecoveryStopIsBoundedAndDoesNotBlockQueries) {
  static constexpr uint32_t kWidthPx = 64;
  static constexpr uint32_t kHeightPx = 48;
  static constexpr double kFps = 30.0;
  static constexpr double kFocalPx = 100.0;
  static constexpr uint8_t kFillLuma = 112u;
  static constexpr int kStopTimeoutMs = 50;
  static constexpr int64_t kFrameTimeoutNs = 100LL * kNsPerMs;
  static constexpr int64_t kFirstRetryNs = 10LL * kNsPerMs;
  static constexpr int64_t kMaxRetryNs = 50LL * kNsPerMs;
  static constexpr int kQueryTimeoutMs = 250;
  static constexpr int kRecoveryTimeoutMs = 1500;
  static constexpr int kCleanupWaitS = 5;
  static constexpr uint64_t kWedgedSourceDrops = 3u;

  struct WedgedSourceSync {
    std::shared_future<void> release_stop;
    std::promise<void> entered_stop;
    std::promise<void> destroyed;
    std::atomic<bool> stop_signaled{false};
  };

  struct WedgedStallSource final : public CameraSource {
    std::shared_ptr<WedgedSourceSync> sync;
    bool connect_on_start{true};
    bool emit_initial_frame{true};
    uint64_t initial_drops{0};
    std::atomic<bool> running{false};
    std::atomic<bool> connected{false};
    FrameCallback fcb;
    ConnectionCallback ccb;

    WedgedStallSource(std::shared_ptr<WedgedSourceSync> s, bool connect_start,
                      bool emit_frame, uint64_t drops)
        : sync(std::move(s)),
          connect_on_start(connect_start),
          emit_initial_frame(emit_frame),
          initial_drops(drops) {}

    ~WedgedStallSource() override { sync->destroyed.set_value(); }

    uint32_t camera_id() const override { return 0; }
    std::string device_id() const override { return "mock:wedged_stall"; }
    std::string name() const override { return "wedged_stall"; }
    std::vector<CameraMode> SupportedModes() const override {
      return {CurrentMode()};
    }
    CameraMode CurrentMode() const override {
      return {kWidthPx, kHeightPx, kFps, PixelFormat::kGray8};
    }
    bool SetMode(const CameraMode&) override { return true; }
    CameraControls GetControls() const override { return {}; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback cb) override { fcb = std::move(cb); }
    void SetConnectionCallback(ConnectionCallback cb) override {
      ccb = std::move(cb);
    }
    bool Start() override {
      running.store(true, std::memory_order_release);
      connected.store(connect_on_start, std::memory_order_release);
      if (emit_initial_frame && fcb) {
        FrameMetadata meta;
        meta.width = kWidthPx;
        meta.height = kHeightPx;
        meta.stride = kWidthPx;
        meta.format = PixelFormat::kGray8;
        meta.sequence_number = 1u;
        meta.capture_time_ns = steady_now_ns();
        fcb(Frame::Owned(
            meta, std::vector<uint8_t>(kWidthPx * kHeightPx, kFillLuma)));
      }
      return true;
    }
    void Stop() override {
      running.store(false, std::memory_order_release);
      connected.store(false, std::memory_order_release);
      if (!sync->stop_signaled.exchange(true, std::memory_order_acq_rel)) {
        sync->entered_stop.set_value();
      }
      sync->release_stop.wait();
    }
    bool IsRunning() const override {
      return running.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return connected.load(std::memory_order_acquire);
    }
    uint64_t dropped_frames() const override { return initial_drops; }
  };

  struct HealthyReplacementSource final : public CameraSource {
    std::atomic<bool> running{false};
    std::atomic<bool> connected{false};
    FrameCallback fcb;
    ConnectionCallback ccb;

    uint32_t camera_id() const override { return 0; }
    std::string device_id() const override { return "mock:healthy_recovery"; }
    std::string name() const override { return "healthy_recovery"; }
    std::vector<CameraMode> SupportedModes() const override {
      return {CurrentMode()};
    }
    CameraMode CurrentMode() const override {
      return {kWidthPx, kHeightPx, kFps, PixelFormat::kGray8};
    }
    bool SetMode(const CameraMode&) override { return true; }
    CameraControls GetControls() const override { return {}; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback cb) override { fcb = std::move(cb); }
    void SetConnectionCallback(ConnectionCallback cb) override {
      ccb = std::move(cb);
    }
    bool Start() override {
      running.store(true, std::memory_order_release);
      connected.store(true, std::memory_order_release);
      if (fcb) {
        FrameMetadata meta;
        meta.width = kWidthPx;
        meta.height = kHeightPx;
        meta.stride = kWidthPx;
        meta.format = PixelFormat::kGray8;
        meta.sequence_number = 2u;
        meta.capture_time_ns = steady_now_ns();
        fcb(Frame::Owned(
            meta, std::vector<uint8_t>(kWidthPx * kHeightPx, kFillLuma)));
      }
      return true;
    }
    void Stop() override {
      running.store(false, std::memory_order_release);
      connected.store(false, std::memory_order_release);
    }
    bool IsRunning() const override {
      return running.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return connected.load(std::memory_order_acquire);
    }
  };

  auto run_scenario = [&](bool connect_on_start, bool emit_initial_frame,
                          uint64_t expected_processed_after_recovery,
                          uint64_t expected_reconnects) {
    std::promise<void> release_promise;
    std::atomic<bool> released{false};
    auto release_once = [&]() {
      if (!released.exchange(true, std::memory_order_acq_rel)) {
        release_promise.set_value();
      }
    };

    auto sync = std::make_shared<WedgedSourceSync>();
    sync->release_stop = release_promise.get_future().share();
    auto entered_future = sync->entered_stop.get_future();
    auto destroyed_future = sync->destroyed.get_future();

    std::atomic<int> factory_calls{0};
    std::mutex upd_mu;
    std::condition_variable upd_cv;
    uint64_t processed_frames = 0;

    CameraRunner::Config rcfg;
    rcfg.pipeline_config.detector.backend = "cpu";
    rcfg.pipeline_config.camera_model =
        gpu_apriltags::CameraModel::make_pinhole(
            kFocalPx, kFocalPx, kWidthPx * 0.5, kHeightPx * 0.5, kWidthPx,
            kHeightPx);
    rcfg.source_config.width = kWidthPx;
    rcfg.source_config.height = kHeightPx;
    rcfg.source_config.fps = kFps;
    rcfg.manage_source_reconnect = true;
    rcfg.frame_timeout_ns = kFrameTimeoutNs;
    rcfg.first_frame_timeout_ns = kFrameTimeoutNs;
    rcfg.startup_grace_ns = kFrameTimeoutNs;
    rcfg.first_retry_ns = kFirstRetryNs;
    rcfg.max_retry_ns = kMaxRetryNs;
    rcfg.stop_timeout_ms = kStopTimeoutMs;
    rcfg.source_factory = [&, sync](const CameraSourceConfig&)
        -> std::unique_ptr<CameraSource> {
      if (factory_calls.fetch_add(1, std::memory_order_acq_rel) == 0) {
        return std::make_unique<WedgedStallSource>(
            sync, connect_on_start, emit_initial_frame, kWedgedSourceDrops);
      }
      return std::make_unique<HealthyReplacementSource>();
    };

    CameraRunner runner(std::move(rcfg));
    std::thread stats_probe;
    std::thread with_source_probe;

    // Ensure a failed assertion still unblocks the wedged Stop(), joins all
    // threads, and waits for WedgedStallSource destruction cleanly under TSan.
    struct CleanupGuard {
      CameraRunner& runner;
      std::thread& stats_probe;
      std::thread& with_source_probe;
      std::function<void()> release_once;
      std::future<void>& destroyed_future;
      std::atomic<int>& factory_calls;
      ~CleanupGuard() {
        release_once();
        if (stats_probe.joinable()) stats_probe.join();
        if (with_source_probe.joinable()) with_source_probe.join();
        runner.Stop(kStopTimeoutMs);
        if (factory_calls.load(std::memory_order_acquire) >= 1) {
          destroyed_future.wait_for(std::chrono::seconds(kCleanupWaitS));
        }
      }
    } cleanup{runner, stats_probe, with_source_probe, release_once,
              destroyed_future, factory_calls};

    bool recovered_connected = false;
    runner.SetOnFrameUpdate([&](const CameraRunnerUpdate& u) {
      {
        std::lock_guard lk(upd_mu);
        processed_frames = u.frames_processed;
        if (processed_frames >= expected_processed_after_recovery) {
          recovered_connected = u.source_connected;
        }
      }
      upd_cv.notify_all();
    });

    ASSERT_TRUE(runner.Start());
    ASSERT_EQ(entered_future.wait_for(std::chrono::seconds(kCleanupWaitS)),
              std::future_status::ready);
    const auto t_entered_stop = std::chrono::steady_clock::now();

    // While WedgedStallSource::Stop() is actively blocked, concurrent
    // GetStats() and WithSource() must return promptly without blocking.
    auto stats_promise = std::make_shared<std::promise<CameraRunnerStats>>();
    auto stats_future = stats_promise->get_future();
    stats_probe = std::thread([&runner, stats_promise]() {
      stats_promise->set_value(runner.GetStats());
    });

    auto with_source_promise = std::make_shared<std::promise<bool>>();
    auto with_source_future = with_source_promise->get_future();
    with_source_probe = std::thread([&runner, with_source_promise]() {
      const bool ok = runner.WithSource([](CameraSource*) { return true; });
      with_source_promise->set_value(ok);
    });

    ASSERT_EQ(stats_future.wait_for(std::chrono::milliseconds(kQueryTimeoutMs)),
              std::future_status::ready)
        << "GetStats() blocked on hung source->Stop() during recovery";
    ASSERT_EQ(with_source_future.wait_for(
                  std::chrono::milliseconds(kQueryTimeoutMs)),
              std::future_status::ready)
        << "WithSource() blocked on hung source->Stop() during recovery";
    (void)stats_future.get();
    EXPECT_TRUE(with_source_future.get());
    stats_probe.join();
    with_source_probe.join();

    // Recovery must detach the wedged source after stop_timeout_ms and start
    // the replacement source BEFORE release_promise is ever unblocked.
    bool saw_recovered_connected = false;
    {
      std::unique_lock lk(upd_mu);
      ASSERT_TRUE(upd_cv.wait_for(
          lk, std::chrono::milliseconds(kRecoveryTimeoutMs), [&]() {
            return processed_frames >= expected_processed_after_recovery;
          }))
          << "CameraRunner did not recover within bounded stop_timeout_ms";
      saw_recovered_connected = recovered_connected;
    }
    const auto recovery_elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - t_entered_stop)
            .count();
    EXPECT_LT(recovery_elapsed_ms, kRecoveryTimeoutMs);

    const auto recovered_stats = runner.GetStats();
    EXPECT_GE(recovered_stats.stalls, 1u);
    EXPECT_GE(recovered_stats.reconnects, expected_reconnects);
    EXPECT_TRUE(saw_recovered_connected);
    EXPECT_GE(recovered_stats.dropped_frames, kWedgedSourceDrops);
    EXPECT_GE(factory_calls.load(std::memory_order_acquire), 2);
    // Confirm recovery completed while old source was still blocked in Stop().
    EXPECT_EQ(destroyed_future.wait_for(std::chrono::milliseconds(0)),
              std::future_status::timeout);

    runner.Stop(kStopTimeoutMs);
    release_once();
    ASSERT_EQ(destroyed_future.wait_for(std::chrono::seconds(kCleanupWaitS)),
              std::future_status::ready);
  };

  // Case 1: Connected source delivers one frame, then stalls -> wedged Stop().
  run_scenario(/*connect_on_start=*/true, /*emit_initial_frame=*/true,
               /*expected_processed_after_recovery=*/2u,
               /*expected_reconnects=*/1u);
  // Case 2: Async source never connects (connect timeout) -> wedged Stop().
  run_scenario(/*connect_on_start=*/false, /*emit_initial_frame=*/false,
               /*expected_processed_after_recovery=*/1u,
               /*expected_reconnects=*/0u);
}

TEST(PipelineStageTest, ThrowingStageAndHookFailFrameWithoutCrashing) {
  class ThrowingStage final : public PipelineStage {
   public:
    std::string id() const override { return "boom"; }
    std::string kind() const override { return "custom"; }
    void Configure(const nlohmann::json&) override {}
    void Process(const StageContext&, FrameResult&) override {
      throw std::runtime_error("synthetic stage explosion");
    }
  };

  PipelineConfig cfg;
  cfg.camera_id = 0;
  cfg.camera_name = "front-left";
  cfg.detector.backend = "cpu";
  cfg.camera_model =
      gpu_apriltags::CameraModel::make_pinhole(100.0, 100.0, 32.0, 24.0, 64, 48);

  VisionPipeline pipe(cfg);
  pipe.SetStages({std::make_shared<ThrowingStage>()});

  std::vector<uint8_t> gray(64 * 48, 128u);
  FrameMetadata meta;
  meta.width = 64;
  meta.height = 48;
  meta.stride = 64;
  meta.format = PixelFormat::kGray8;
  meta.capture_time_ns = 1'000'000'000LL;
  const FrameResult res =
      pipe.ProcessFrame(Frame::Borrowed(meta, gray.data(), gray.size()));
  EXPECT_FALSE(res.success);
  EXPECT_FALSE(res.pose.valid);
  EXPECT_EQ(res.pose_trust, "invalid");
  EXPECT_NE(res.error_message.find("synthetic stage explosion"),
            std::string::npos);

  // Also test throwing custom hook after a clean stage.
  VisionPipeline hook_pipe(cfg);
  hook_pipe.AddCustomDetector(
      "bad_hook",
      [](const Frame&, const uint8_t*) -> std::vector<GenericDetection> {
        throw std::runtime_error("hook exploded");
      });
  const FrameResult hres =
      hook_pipe.ProcessFrame(Frame::Borrowed(meta, gray.data(), gray.size()));
  EXPECT_FALSE(hres.success);
  EXPECT_FALSE(hres.pose.valid);
  EXPECT_NE(hres.error_message.find("hook exploded"), std::string::npos);
}

TEST(PipelineStageTest, ZeroEnabledStagesReturnsUnsuccessfulInvalidResult) {
  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  const auto extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.50, 0.0, -5.0, 0.0);

  PipelineConfig cfg;
  cfg.camera_id = 0;
  cfg.camera_name = "front-left";
  cfg.detector.backend = "cpu";
  cfg.camera_model = cam_model;
  cfg.extrinsics = extrinsics;
  cfg.layout = layout;

  VisionPipeline pipe(cfg);
  pipe.SetStages({});

  std::vector<uint8_t> gray;
  RenderFieldTagsGray8(layout, cam_model, extrinsics,
                       MakeFieldRobotPose(2.5, 4.0, 0.0, 0.0), gray);
  FrameMetadata meta;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  meta.format = PixelFormat::kGray8;
  meta.capture_time_ns = 1'000'000'000LL;

  const FrameResult res =
      pipe.ProcessFrame(Frame::Borrowed(meta, gray.data(), gray.size()));
  EXPECT_FALSE(res.success);
  EXPECT_FALSE(res.pose.valid);
  EXPECT_EQ(res.pose_trust, "invalid");
  EXPECT_FALSE(res.error_message.empty());
}

TEST(RecordingSourceTest, MultiBootRecordingsSortChronologicallyByWallClock) {
  const auto tmp_dir = UniqueTestTempDir("vision_multiboot_replay_test");
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);

  auto write_frame = [&](const std::string& stem, int64_t capture_ns,
                         uint8_t fill_val) {
    std::vector<uint8_t> gray(64 * 48, fill_val);
    const auto bmp = EncodeGray8Bmp(gray.data(), 64, 48, 64);
    {
      std::ofstream out(tmp_dir / (stem + ".bmp"), std::ios::binary);
      out.write(reinterpret_cast<const char*>(bmp.data()),
                static_cast<std::streamsize>(bmp.size()));
    }
    nlohmann::json meta = {
        {"camera_id", 0},
        {"camera_name", "front-left"},
        {"capture_ns", capture_ns},
        {"width", 64},
        {"height", 48},
    };
    std::ofstream jout(tmp_dir / (stem + ".json"));
    jout << meta.dump(2);
  };

  // Boot 1 at 10:00:00Z has monotonic uptime 500 s; Boot 2 at 11:00:00Z
  // rebooted so its monotonic uptime reset to 10 s (smaller raw PTS!).
  write_frame("20261208T100000Z_00000000500000000000_front_left_sampled",
              500'000'000'000LL, 40u);
  write_frame("20261208T100000Z_00000000500040000000_front_left_sampled",
              500'040'000'000LL, 80u);
  write_frame("20261208T110000Z_00000000010000000000_front_left_sampled",
              10'000'000'000LL, 160u);
  write_frame("20261208T110000Z_00000000010040000000_front_left_sampled",
              10'040'000'000LL, 220u);

  CameraSourceConfig scfg;
  scfg.camera_id = 0;
  scfg.name = "front-left";
  scfg.device_path = tmp_dir.string();
  scfg.width = 64;
  scfg.height = 48;
  scfg.fps = 25.0;

  RecordedCameraSource::Options opts;
  opts.pacing = RecordedCameraSource::Pacing::kManual;
  opts.loop = false;
  opts.replay_fps = 0.0;
  opts.recording_camera_name = "front-left";

  RecordedCameraSource src(scfg, opts);
  std::vector<uint8_t> observed_fills;
  std::vector<int64_t> observed_ts;
  src.SetFrameCallback([&](const Frame& f) {
    observed_fills.push_back(f.data()[0]);
    observed_ts.push_back(f.capture_time_ns());
  });
  ASSERT_TRUE(src.Start());
  for (int step = 0; step < 20 && observed_fills.size() < 4u; ++step) {
    src.DeliverUntil(1'000'000'000LL + step * 40'000'000LL, 4);
  }
  src.Stop();

  ASSERT_EQ(observed_fills.size(), 4u);
  EXPECT_EQ(observed_fills[0], 40u);
  EXPECT_EQ(observed_fills[1], 80u);
  EXPECT_EQ(observed_fills[2], 160u);
  EXPECT_EQ(observed_fills[3], 220u);
  // Emitted capture timestamps stay strictly monotonic even across reboot reset!
  ASSERT_EQ(observed_ts.size(), 4u);
  for (size_t i = 1; i < observed_ts.size(); ++i) {
    EXPECT_GT(observed_ts[i], observed_ts[i - 1]);
  }
  std::filesystem::remove_all(tmp_dir);
}

TEST(PersistenceTest,
     DefaultCameraAndPipelineConfigHaveAbsentExtrinsicsAndRefusePose) {
  CameraConfigEntry default_cam;
  EXPECT_FALSE(default_cam.extrinsics.has_value());
  EXPECT_FALSE(default_cam.HasValidExtrinsics());
  const auto cam_json = default_cam.ToJson();
  EXPECT_TRUE(cam_json.at("extrinsics").is_null());
  EXPECT_FALSE(cam_json.at("extrinsics_valid").get<bool>());

  PipelineConfig default_pcfg;
  EXPECT_FALSE(default_pcfg.extrinsics.has_value());
  EXPECT_FALSE(default_pcfg.HasValidExtrinsics());

  const auto layout = MakeDefaultDemoFieldLayout(0.1651);
  const auto cam_model = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  // Render using zero-initialized identity CameraExtrinsics{} (the old default)
  // so reverting PipelineConfig::extrinsics to CameraExtrinsics{} causes
  // VisionPipeline::ProcessFrame to compute a valid pose and fail this test.
  const CameraExtrinsics zero_ext{};
  const auto T_true = MakeFieldRobotPose(2.6, 4.0, 0.0, 0.0);
  std::vector<uint8_t> tag_gray;
  ASSERT_GE(
      RenderFieldTagsGray8(layout, cam_model, zero_ext, T_true, tag_gray).size(),
      2u);

  FrameMetadata meta;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  meta.format = PixelFormat::kGray8;
  meta.capture_time_ns = steady_now_ns();
  const Frame frame = Frame::Borrowed(meta, tag_gray.data(), tag_gray.size());

  PipelineConfig pcfg;
  pcfg.detector.backend = "cpu";
  pcfg.detector.min_decision_margin = 15.0;
  pcfg.camera_model = cam_model;
  pcfg.layout = layout;
  VisionPipeline pipe(pcfg);
  const auto res = pipe.ProcessFrame(frame);
  EXPECT_TRUE(res.success);
  EXPECT_FALSE(res.pose.valid);
  EXPECT_EQ(res.pose_trust, "invalid");
  EXPECT_EQ(res.error_message, "invalid_extrinsics");

  const auto sidecar = BuildFrameSidecarJson(res, pcfg, "sampled");
  EXPECT_TRUE(sidecar.at("mounting").is_null());
}

TEST(RecordedCameraSourceTest,
     DiscoverRecordedCamerasRejectsPartialAndNullMounting) {
  const auto tmp_dir = UniqueTestTempDir("vision_rec_partial_mount_test");
  std::filesystem::remove_all(tmp_dir);

  auto write_case = [&](const std::string& sub,
                        const nlohmann::json& mounting_val) {
    const auto dir = tmp_dir / sub;
    std::filesystem::create_directories(dir);
    std::vector<uint8_t> gray(64 * 48, 128u);
    const auto bmp = EncodeGray8Bmp(gray.data(), 64, 48, 64);
    {
      std::ofstream out(dir / "0001.bmp", std::ios::binary);
      out.write(reinterpret_cast<const char*>(bmp.data()),
                static_cast<std::streamsize>(bmp.size()));
    }
    nlohmann::json meta = {
        {"camera_id", 0},
        {"camera_name", "front-left"},
        {"capture_ns", 1'000'000'000LL},
        {"width", 64},
        {"height", 48},
        {"mounting", mounting_val},
    };
    std::ofstream jout(dir / "0001.json");
    jout << meta.dump(2);
    return dir;
  };

  std::string err;
  {
    const auto dir = write_case("null_mount", nullptr);
    const auto cams = DiscoverRecordedCameras(dir, &err);
    ASSERT_EQ(cams.size(), 1u) << err;
    EXPECT_FALSE(cams[0].extrinsics.has_value());
  }
  {
    const auto dir = write_case("partial_yaw", {{"yaw_deg", 5.0}});
    const auto cams = DiscoverRecordedCameras(dir, &err);
    ASSERT_EQ(cams.size(), 1u) << err;
    EXPECT_FALSE(cams[0].extrinsics.has_value());
  }
  {
    const auto dir =
        write_case("partial_xyz", {{"x_m", 0.25}, {"y_m", 0.0}, {"z_m", 0.5}});
    const auto cams = DiscoverRecordedCameras(dir, &err);
    ASSERT_EQ(cams.size(), 1u) << err;
    EXPECT_FALSE(cams[0].extrinsics.has_value());
  }
  {
    const auto dir = write_case(
        "full_mount", {{"x_m", 0.25},
                       {"y_m", -0.10},
                       {"z_m", 0.48},
                       {"roll_deg", 0.0},
                       {"pitch_deg", -5.0},
                       {"yaw_deg", 10.0}});
    const auto cams = DiscoverRecordedCameras(dir, &err);
    ASSERT_EQ(cams.size(), 1u) << err;
    ASSERT_TRUE(cams[0].extrinsics.has_value());
    EXPECT_NEAR(cams[0].extrinsics->x_m, 0.25, 1e-9);
    EXPECT_NEAR(cams[0].extrinsics->yaw_rad, 10.0 * kPi / 180.0, 1e-9);
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST(PersistenceTest, LoadFromFileWithWarningsNormalizesUnknownRmsGoodLabel) {
  const auto tmp_dir =
      UniqueTestTempDir("vision_unknown_rms_good_disk_normalize");
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto cfg_path = tmp_dir / "config.json";

  // Hand-edited / legacy disk config with reproj_error_px = -1.0 paired with
  // optimistic Good/Fair labels alongside a Poor (-1.0 + Poor) and an invalid
  // negative (-0.5) entry.
  const nlohmann::json raw_cfg = {
      {"schema_version", 1},
      {"cameras",
       {{"usb-port-1",
         {{"stable_key", "usb-port-1"},
          {"name", "front-left"},
          {"extrinsics",
           {{"x_m", 0.2},
            {"y_m", 0.0},
            {"z_m", 0.5},
            {"roll_rad", 0.0},
            {"pitch_rad", 0.0},
            {"yaw_rad", 0.0}}},
          {"calibrations",
           {{"1280x720",
             {{"camera_model",
               {{"distortion_model", "brown_conrady"},
                {"width", 1280},
                {"height", 720},
                {"fx", 810.0},
                {"fy", 812.0},
                {"cx", 640.0},
                {"cy", 360.0},
                {"k1", -0.10},
                {"k2", 0.02},
                {"p1", 0.0},
                {"p2", 0.0},
                {"k3", 0.0}}},
              {"reproj_error_px", -1.0},
              {"quality_label", "Good"},
              {"imported", true}}},
            {"640x480",
             {{"camera_model",
               {{"distortion_model", "pinhole"},
                {"width", 640},
                {"height", 480},
                {"fx", 500.0},
                {"fy", 500.0},
                {"cx", 320.0},
                {"cy", 240.0}}},
              {"reproj_error_px", -1.0},
              {"quality_label", "Fair"}}},
            {"800x600",
             {{"camera_model",
               {{"distortion_model", "pinhole"},
                {"width", 800},
                {"height", 600},
                {"fx", 600.0},
                {"fy", 600.0},
                {"cx", 400.0},
                {"cy", 300.0}}},
              {"reproj_error_px", -1.0},
              {"quality_label", "Poor"}}},
            {"1024x768",
             {{"camera_model",
               {{"distortion_model", "pinhole"},
                {"width", 1024},
                {"height", 768},
                {"fx", 700.0},
                {"fy", 700.0},
                {"cx", 512.0},
                {"cy", 384.0}}},
              {"reproj_error_px", -0.5},
              {"quality_label", "Unknown"}}}}}}}}}};

  {
    std::ofstream out(cfg_path);
    out << raw_cfg.dump(2);
  }

  VisionConfig loaded;
  std::vector<std::string> warnings;
  std::string err;
  ASSERT_TRUE(LoadFromFileWithWarnings(cfg_path, &loaded, &warnings, &err))
      << err;
  ASSERT_EQ(loaded.cameras.count("usb-port-1"), 1u);
  const auto& cam = loaded.cameras.at("usb-port-1");

  // Unknown-RMS records paired with Good/Fair are normalized to Unknown and
  // preserved (valid intrinsics are NOT dropped).
  const auto* cal720 = cam.FindUsableCalibration(1280, 720);
  ASSERT_NE(cal720, nullptr);
  EXPECT_DOUBLE_EQ(cal720->reproj_error_px, kUnknownReprojErrorPx);
  EXPECT_EQ(cal720->quality_label, "Unknown");
  EXPECT_DOUBLE_EQ(cal720->camera_model.fx, 810.0);
  EXPECT_DOUBLE_EQ(cal720->camera_model.k1, -0.10);

  const auto* cal480 = cam.FindUsableCalibration(640, 480);
  ASSERT_NE(cal480, nullptr);
  EXPECT_DOUBLE_EQ(cal480->reproj_error_px, kUnknownReprojErrorPx);
  EXPECT_EQ(cal480->quality_label, "Unknown");
  EXPECT_DOUBLE_EQ(cal480->camera_model.fx, 500.0);

  // Poor (-1.0 + Poor) and invalid negative (-0.5) are still rejected.
  EXPECT_EQ(cam.FindUsableCalibration(800, 600), nullptr);
  EXPECT_EQ(cam.FindCalibration(800, 600), nullptr);
  EXPECT_EQ(cam.FindCalibration(1024, 768), nullptr);

  bool saw_normalized_warn = false;
  bool saw_unknown_rms_warn = false;
  for (const auto& w : warnings) {
    if (w.find("normalized to 'Unknown'") != std::string::npos) {
      saw_normalized_warn = true;
    }
    if (w.find("unknown RMS") != std::string::npos) {
      saw_unknown_rms_warn = true;
    }
  }
  EXPECT_TRUE(saw_normalized_warn);
  EXPECT_TRUE(saw_unknown_rms_warn);

  // Save back to disk and reload via strict LoadFromFile -> normalized records
  // round-trip cleanly without losing intrinsics!
  ASSERT_TRUE(SaveToFile(cfg_path, loaded, &err)) << err;
  VisionConfig reloaded;
  ASSERT_TRUE(LoadFromFile(cfg_path, &reloaded, &err)) << err;
  const auto* rt720 = reloaded.cameras.at("usb-port-1").FindUsableCalibration(1280, 720);
  ASSERT_NE(rt720, nullptr);
  EXPECT_DOUBLE_EQ(rt720->reproj_error_px, kUnknownReprojErrorPx);
  EXPECT_EQ(rt720->quality_label, "Unknown");
  EXPECT_DOUBLE_EQ(rt720->camera_model.fx, 810.0);

  std::filesystem::remove_all(tmp_dir);
}

TEST(PersistenceTest, RejectsFoldingDistortionOnCalibrationLoadAndImport) {
  const auto tmp_dir = UniqueTestTempDir("vision_folding_cal_load_test");
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto cfg_path = tmp_dir / "config.json";

  const nlohmann::json folding_bc = {
      {"camera_model",
       {{"distortion_model", "brown_conrady"},
        {"width", 1280},
        {"height", 720},
        {"fx", 800.0},
        {"fy", 800.0},
        {"cx", 640.0},
        {"cy", 360.0},
        {"k1", -5.0},
        {"k2", 0.0},
        {"p1", 0.0},
        {"p2", 0.0},
        {"k3", 0.0}}},
      {"reproj_error_px", 0.25},
      {"quality_label", "Good"},
  };

  const nlohmann::json folding_kb = {
      {"camera_model",
       {{"distortion_model", "kannala_brandt"},
        {"width", 1280},
        {"height", 720},
        {"fx", 515.0},
        {"fy", 516.0},
        {"cx", 640.0},
        {"cy", 360.0},
        {"fisheye_k", {-2.0, 0.0, 0.0, 0.0}}}},
      {"reproj_error_px", 0.25},
      {"quality_label", "Good"},
  };

  const nlohmann::json implausible_fx = {
      {"camera_model",
       {{"distortion_model", "pinhole"},
        {"width", 1280},
        {"height", 720},
        {"fx", 5.0},
        {"fy", 800.0},
        {"cx", 640.0},
        {"cy", 360.0}}},
      {"reproj_error_px", 0.20},
      {"quality_label", "Good"},
  };

  const nlohmann::json valid_640 = {
      {"camera_model",
       {{"distortion_model", "brown_conrady"},
        {"width", 640},
        {"height", 480},
        {"fx", 520.0},
        {"fy", 520.0},
        {"cx", 320.0},
        {"cy", 240.0},
        {"k1", -0.08},
        {"k2", 0.015},
        {"p1", 0.0},
        {"p2", 0.0},
        {"k3", 0.0}}},
      {"reproj_error_px", 0.22},
      {"quality_label", "Good"},
  };

  CalibrationRecord rec;
  std::string err;
  EXPECT_FALSE(CalibrationRecordFromJson(folding_bc, &rec, &err));
  EXPECT_FALSE(err.empty());
  err.clear();
  EXPECT_FALSE(CalibrationRecordFromJson(folding_kb, &rec, &err));
  EXPECT_FALSE(err.empty());
  err.clear();
  EXPECT_FALSE(CalibrationRecordFromJson(implausible_fx, &rec, &err));
  EXPECT_FALSE(err.empty());
  ASSERT_TRUE(CalibrationRecordFromJson(valid_640, &rec, &err)) << err;

  // Strict ImportJson rejects configs containing folding Brown-Conrady or
  // Kannala-Brandt calibrations.
  auto make_cfg = [&](const nlohmann::json& cal_1280) {
    return nlohmann::json{
        {"schema_version", 1},
        {"cameras",
         {{"usb-cam-fold",
           {{"stable_key", "usb-cam-fold"},
            {"name", "fold-test"},
            {"extrinsics",
             {{"x_m", 0.1},
              {"y_m", 0.0},
              {"z_m", 0.4},
              {"roll_rad", 0.0},
              {"pitch_rad", 0.0},
              {"yaw_rad", 0.0}}},
            {"calibrations",
             {{"1280x720", cal_1280}, {"640x480", valid_640}}}}}}}};
  };

  VisionConfig strict_cfg;
  EXPECT_FALSE(ImportJson(make_cfg(folding_bc), &strict_cfg, &err));
  EXPECT_FALSE(ImportJson(make_cfg(folding_kb), &strict_cfg, &err));

  // Lenient disk load skips folding 1280x720 with warning while preserving valid
  // 640x480 calibration.
  {
    std::ofstream out(cfg_path);
    out << make_cfg(folding_kb).dump(2);
  }
  VisionConfig disk_cfg;
  std::vector<std::string> warnings;
  ASSERT_TRUE(LoadFromFileWithWarnings(cfg_path, &disk_cfg, &warnings, &err))
      << err;
  ASSERT_EQ(disk_cfg.cameras.count("usb-cam-fold"), 1u);
  const auto& cam = disk_cfg.cameras.at("usb-cam-fold");
  EXPECT_EQ(cam.FindCalibration(1280, 720), nullptr);
  EXPECT_NE(cam.FindUsableCalibration(640, 480), nullptr);
  EXPECT_FALSE(warnings.empty());

  std::filesystem::remove_all(tmp_dir);
}

TEST(PersistenceTest, SaveToFileUsesUniqueTempNamesAndSurvivesConcurrentSaves) {
  const auto tmp_dir = UniqueTestTempDir("vision_atomic_save_concurrent_test");
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto cfg_path = tmp_dir / "config.json";

  // 1. Pre-existing legacy `<path>.tmp.<pid>` file must NOT be clobbered or
  //    renamed away by SaveToFile.
  const std::filesystem::path legacy_tmp_path =
      cfg_path.string() + ".tmp." + std::to_string(::getpid());
  {
    std::ofstream sentinel(legacy_tmp_path);
    sentinel << "pre-existing-sentinel";
  }

  VisionConfig base_cfg;
  base_cfg.nt4.team_number = 1234;
  std::string err;
  ASSERT_TRUE(SaveToFile(cfg_path, base_cfg, &err)) << err;
  ASSERT_TRUE(std::filesystem::exists(legacy_tmp_path));
  {
    std::ifstream in(legacy_tmp_path);
    std::string content;
    std::getline(in, content);
    EXPECT_EQ(content, "pre-existing-sentinel");
  }
  std::filesystem::remove(legacy_tmp_path);

  // 2. Concurrent multi-threaded SaveToFile calls to the exact same target path
  //    must all succeed without temp-file collision, leaving valid JSON and zero
  //    stray `.tmp.*` files.
  constexpr int kThreads = 6;
  constexpr int kSavesPerThread = 20;
  std::atomic<int> failures{0};
  std::vector<std::thread> workers;
  workers.reserve(kThreads);
  for (int t = 0; t < kThreads; ++t) {
    workers.emplace_back([&, t]() {
      for (int i = 0; i < kSavesPerThread; ++i) {
        VisionConfig cfg;
        cfg.nt4.team_number = 1000 + t * 100 + i;
        cfg.field_layout_path =
            "/tmp/layout_" + std::to_string(t) + "_" + std::to_string(i) +
            "_" + std::string(static_cast<size_t>((t + i) % 17), 'x') + ".json";
        std::string save_err;
        if (!SaveToFile(cfg_path, cfg, &save_err)) {
          failures.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });
  }
  for (auto& w : workers) w.join();
  EXPECT_EQ(failures.load(), 0);

  VisionConfig final_cfg;
  ASSERT_TRUE(LoadFromFile(cfg_path, &final_cfg, &err)) << err;
  EXPECT_GE(final_cfg.nt4.team_number, 1000);

  int leftover_tmp_files = 0;
  for (const auto& entry : std::filesystem::directory_iterator(tmp_dir)) {
    if (entry.path().filename().string().find(".tmp.") != std::string::npos) {
      ++leftover_tmp_files;
    }
  }
  EXPECT_EQ(leftover_tmp_files, 0);
  std::filesystem::remove_all(tmp_dir);
}

TEST(CalibrationSessionTest, RejectsDuplicateAndNearIdenticalBoardPoses) {
  const auto cam = gpu_apriltags::CameraModel::make_brown_conrady(
      785.0, 790.0, 640.0, 360.0, 1280, 720, -0.10, 0.02, 0.0, 0.0);
  const auto board = CalibrationBoardSpec::MakeAprilGrid(3, 2, 0.14, 0.04, 0);

  CalibrationSession sess;
  sess.Start("usb-dup-gate", 1280, 720,
             gpu_apriltags::DistortionModel::BrownConrady);
  std::mt19937_64 rng(31415);

  gpu_apriltags::SE3 T1;
  T1.R = EulerXYZ(0.25, -0.20, 0.05);
  T1.t = {-0.20, -0.10, 1.10};
  const auto sample1 = ProjectBoardSample(board, cam, T1, 0.0, rng);
  const auto r1 = sess.AddFrameSample(sample1);
  ASSERT_TRUE(r1.accepted) << r1.reason;
  const uint32_t cells_after_1 = sess.cells_covered();
  const uint32_t skew_after_1 = sess.skewed_count();

  // Exact duplicate must be rejected without mutating counts/grid.
  const auto r_exact_dup = sess.AddFrameSample(sample1);
  EXPECT_FALSE(r_exact_dup.accepted);
  EXPECT_FALSE(r_exact_dup.reason.empty());
  EXPECT_EQ(sess.sample_count(), 1u);
  EXPECT_EQ(sess.cells_covered(), cells_after_1);
  EXPECT_EQ(sess.skewed_count(), skew_after_1);

  // Near-identical pose with tiny sub-threshold jitter (+1.5 px) must also be
  // rejected.
  CalibrationFrameSample near_dup = sample1;
  for (auto& pt : near_dup.points) {
    pt.img_u_px += 1.5;
    pt.img_v_px -= 1.0;
  }
  const auto r_near_dup = sess.AddFrameSample(near_dup);
  EXPECT_FALSE(r_near_dup.accepted);
  EXPECT_FALSE(r_near_dup.reason.empty());
  EXPECT_EQ(sess.sample_count(), 1u);

  // Genuinely distinct pose is accepted.
  gpu_apriltags::SE3 T2;
  T2.R = EulerXYZ(-0.22, 0.28, -0.06);
  T2.t = {0.25, 0.12, 1.35};
  const auto sample2 = ProjectBoardSample(board, cam, T2, 0.0, rng);
  const auto r2 = sess.AddFrameSample(sample2);
  ASSERT_TRUE(r2.accepted) << r2.reason;
  EXPECT_EQ(sess.sample_count(), 2u);

  // Duplicate against an earlier (non-most-recent) sample is still rejected.
  const auto r_dup_older = sess.AddFrameSample(sample1);
  EXPECT_FALSE(r_dup_older.accepted);
  EXPECT_EQ(sess.sample_count(), 2u);

  // Removing sample1 allows capturing T1 again cleanly.
  ASSERT_TRUE(sess.RemoveSample(r1.sample_id));
  EXPECT_EQ(sess.sample_count(), 1u);
  const auto r1_again = sess.AddFrameSample(sample1);
  EXPECT_TRUE(r1_again.accepted) << r1_again.reason;
  EXPECT_EQ(sess.sample_count(), 2u);
}

TEST(CalibrationSessionTest,
     RemoveLastSampleResetsCleanlyAndConcurrentSolveIsLockFreeAndSafe) {
  const auto true_cam = gpu_apriltags::CameraModel::make_brown_conrady(
      785.0, 790.0, 652.0, 348.0, 1280, 720, -0.12, 0.035, 0.0008, -0.0006);
  const auto board = CalibrationBoardSpec::MakeAprilGrid(3, 2, 0.14, 0.04, 0);
  std::mt19937_64 rng(2026);

  struct ViewPose {
    double tx, ty, tz, rx_deg, ry_deg, rz_deg;
  };
  const std::vector<ViewPose> views = {
      { 0.00,  0.00, 0.85,   0.0,   0.0,   0.0},
      {-0.42, -0.22, 1.10,  22.0,  28.0,   5.0},
      { 0.00, -0.24, 1.15,  26.0,   5.0,  -4.0},
      { 0.42, -0.22, 1.10,  20.0, -28.0,   6.0},
      {-0.46,  0.00, 1.15,  -6.0,  30.0,  -5.0},
      { 0.46,  0.00, 1.15,   8.0, -30.0,   5.0},
      {-0.42,  0.22, 1.10, -24.0,  26.0,  -6.0},
      { 0.00,  0.24, 1.15, -28.0,  -4.0,   4.0},
      { 0.42,  0.22, 1.10, -22.0, -26.0,   8.0},
      {-0.75, -0.35, 2.20,  15.0,  22.0,  -3.0},
      { 0.75,  0.35, 2.25, -18.0, -24.0,   7.0},
      { 0.00,  0.00, 2.40,  28.0, -20.0,  12.0},
      {-0.26, -0.14, 0.80, -20.0,  24.0,  -8.0},
      { 0.26,  0.14, 0.82,  24.0, -22.0,   9.0},
  };

  auto build_samples = [&]() {
    std::vector<CalibrationFrameSample> out;
    out.reserve(views.size());
    for (const auto& v : views) {
      gpu_apriltags::SE3 T;
      T.R = EulerXYZ(v.rx_deg * kPi / 180.0, v.ry_deg * kPi / 180.0,
                     v.rz_deg * kPi / 180.0);
      T.t = {v.tx, v.ty, v.tz};
      out.push_back(ProjectBoardSample(board, true_cam, T, 0.10, rng));
    }
    return out;
  };
  const auto samples = build_samples();

  // 1. Removing the sole remaining sample during kCapturing resets every
  //    counter, live-preview field, and StatusJson field cleanly with no stale
  //    state or out-of-bounds access.
  {
    CalibrationSession sess;
    // Calling Solve() on a fresh kIdle session fails without polluting
    // last_result_.
    const auto initial_idle_solve = sess.Solve();
    EXPECT_FALSE(initial_idle_solve.success);
    EXPECT_FALSE(initial_idle_solve.error.empty());
    EXPECT_EQ(sess.state(), CalibrationSessionState::kIdle);
    EXPECT_FALSE(sess.is_solving());
    EXPECT_FALSE(sess.GetLastResult().has_value());
    EXPECT_TRUE(sess.StatusJson()["last_result"].is_null());

    sess.Start("usb-remove-last", 1280, 720,
               gpu_apriltags::DistortionModel::BrownConrady);
    std::vector<TagDetection> preview_tags;
    for (int id = 0; id < 2; ++id) {
      TagDetection td;
      td.tag_id = id;
      preview_tags.push_back(td);
    }
    sess.UpdateLivePreview(preview_tags);
    EXPECT_TRUE(sess.live_board_detected());

    const auto added = sess.AddFrameSample(samples[0]);
    ASSERT_TRUE(added.accepted);
    ASSERT_TRUE(sess.RemoveSample(added.sample_id));
    EXPECT_FALSE(sess.RemoveSample(added.sample_id));
    EXPECT_EQ(sess.state(), CalibrationSessionState::kIdle);
    EXPECT_FALSE(sess.IsActive());
    EXPECT_EQ(sess.sample_count(), 0u);
    EXPECT_EQ(sess.cells_covered(), 0u);
    EXPECT_EQ(sess.scale_near_count(), 0u);
    EXPECT_EQ(sess.scale_mid_count(), 0u);
    EXPECT_EQ(sess.scale_far_count(), 0u);
    EXPECT_EQ(sess.skewed_count(), 0u);
    EXPECT_EQ(sess.flat_count(), 0u);
    EXPECT_FALSE(sess.live_board_detected());
    EXPECT_EQ(sess.live_matched_tags(), 0u);
    EXPECT_EQ(sess.live_matched_corners(), 0u);
    EXPECT_FALSE(sess.ready_to_solve());
    EXPECT_FALSE(sess.GetLastResult().has_value());
    const auto st = sess.StatusJson();
    EXPECT_EQ(st["active"], false);
    EXPECT_EQ(st["state"], "idle");
    EXPECT_EQ(st["samples"].size(), 0u);
    EXPECT_TRUE(st["last_result"].is_null());

    // Calling Solve() after removing the last sample (kIdle) fails cleanly
    // without polluting last_result_.
    const auto empty_solve = sess.Solve();
    EXPECT_FALSE(empty_solve.success);
    EXPECT_FALSE(empty_solve.error.empty());
    EXPECT_EQ(sess.state(), CalibrationSessionState::kIdle);
    EXPECT_FALSE(sess.is_solving());
    EXPECT_FALSE(sess.GetLastResult().has_value());
    EXPECT_TRUE(sess.StatusJson()["last_result"].is_null());
  }

  // 2. Lock-free Solve(nullptr) allows concurrent StatusJson/UpdateLivePreview/
  //    getters without blocking on LM optimization, and TryApplySolveResult
  //    applies cleanly under a separate config lock.
  {
    CalibrationSession sess;
    sess.Start("usb-lockfree-solve", 1280, 720,
               gpu_apriltags::DistortionModel::BrownConrady);
    for (const auto& s : samples) {
      ASSERT_TRUE(sess.AddFrameSample(s).accepted);
    }

    std::atomic<bool> reader_ready{false};
    std::atomic<bool> solve_done{false};
    std::atomic<uint64_t> concurrent_status_reads{0};
    std::vector<TagDetection> preview_tags;
    TagDetection td;
    td.tag_id = 0;
    preview_tags.push_back(td);

    std::thread reader([&]() {
      reader_ready.store(true, std::memory_order_release);
      while (!solve_done.load(std::memory_order_acquire)) {
        const auto st = sess.StatusJson();
        (void)sess.IsActive();
        (void)sess.GetLastResult();
        (void)sess.options();
        (void)sess.coverage_grid();
        sess.UpdateLivePreview(preview_tags);
        if (st.is_object()) {
          concurrent_status_reads.fetch_add(1, std::memory_order_relaxed);
        }
      }
    });

    while (!reader_ready.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    auto solved = sess.Solve(nullptr);
    solve_done.store(true, std::memory_order_release);
    reader.join();

    ASSERT_TRUE(solved.success) << solved.error;
    EXPECT_EQ(solved.record.quality_label, "Good");
    EXPECT_FALSE(solved.applied_to_config);
    EXPECT_GT(concurrent_status_reads.load(std::memory_order_acquire), 10u);

    CameraConfigEntry target;
    target.stable_key = "usb-lockfree-solve";
    ASSERT_TRUE(sess.TryApplySolveResult(&solved, &target));
    EXPECT_TRUE(solved.applied_to_config);
    ASSERT_NE(target.FindUsableCalibration(1280, 720), nullptr);
    const auto lr = sess.GetLastResult();
    ASSERT_TRUE(lr.has_value());
    EXPECT_TRUE(lr->applied_to_config);

    // Mutating the session (Cancel / RemoveSample) prevents stale apply.
    sess.Cancel();
    CameraConfigEntry stale_target;
    EXPECT_FALSE(sess.TryApplySolveResult(&solved, &stale_target));
    EXPECT_EQ(stale_target.FindCalibration(1280, 720), nullptr);
  }

  // 3. Concurrent RemoveSample (removing all samples down to empty) while
  //    Solve() is executing lock-free must never crash/OOB or resurrect kSolved.
  {
    CalibrationSession sess;
    sess.Start("usb-concurrent-remove", 1280, 720,
               gpu_apriltags::DistortionModel::BrownConrady);
    std::vector<uint64_t> ids;
    for (const auto& s : samples) {
      const auto r = sess.AddFrameSample(s);
      ASSERT_TRUE(r.accepted);
      ids.push_back(r.sample_id);
    }

    std::atomic<bool> solve_done{false};
    CameraConfigEntry target;
    target.stable_key = "usb-concurrent-remove";
    CalibrationSolveResult solve_res;
    std::thread solver([&]() {
      solve_res = sess.Solve(&target);
      solve_done.store(true, std::memory_order_release);
    });

    // Wait deterministically until Solve() has snapshotted under mu_ and
    // entered its lock-free nonlinear solve phase (or exited early).
    while (!sess.is_solving() && !solve_done.load(std::memory_order_acquire)) {
      std::this_thread::yield();
    }
    // Remove every sample down to empty while Solve() runs lock-free.
    for (uint64_t id : ids) {
      ASSERT_TRUE(sess.RemoveSample(id));
    }
    const bool still_solving_after_remove = sess.is_solving();
    solver.join();

    // Session must end cleanly empty/idle with no crash, no stale samples, and
    // no polluted last_result_.
    EXPECT_EQ(sess.state(), CalibrationSessionState::kIdle);
    EXPECT_EQ(sess.sample_count(), 0u);
    EXPECT_FALSE(sess.is_solving());
    EXPECT_FALSE(sess.GetLastResult().has_value());
    if (still_solving_after_remove) {
      EXPECT_FALSE(solve_res.success);
      EXPECT_NE(solve_res.error.find("modified during solve"),
                std::string::npos);
    }
    if (!solve_res.success) {
      EXPECT_EQ(target.FindCalibration(1280, 720), nullptr);
    }
  }
}

TEST(FieldLayoutTest, RejectsMalformedWrongTypesDuplicatesNonFiniteAndZeroQuat) {
  auto expect_rejected = [](std::string_view json_text, const char* label) {
    FieldLayout out;
    std::string err;
    bool ok = true;
    EXPECT_NO_THROW({ ok = LoadFieldLayoutFromJson(json_text, 0.1651, &out, &err); })
        << label;
    EXPECT_FALSE(ok) << label;
    EXPECT_FALSE(err.empty()) << label;
    EXPECT_TRUE(out.tags.empty()) << label;
  };

  // Missing nested fields (.at() previously threw nlohmann::json::out_of_range)
  expect_rejected(R"({
    "tags": [{"ID": 1, "pose": {"rotation": {"quaternion": {"W":1,"X":0,"Y":0,"Z":0}}}}]
  })", "missing_translation");
  expect_rejected(R"({
    "tags": [{"ID": 1, "pose": {"translation": {"x":1,"y":2,"z":3}, "rotation": {}}}]
  })", "missing_quaternion");
  expect_rejected(R"({
    "tags": [{"ID": 1, "pose": {"translation": {"x":1,"y":2}, "rotation": {"quaternion": {"W":1,"X":0,"Y":0,"Z":0}}}}]
  })", "missing_z");

  // Wrong-typed fields (.get<>() / .value<>() previously threw type_error)
  expect_rejected(R"({
    "name": 12345,
    "tags": [{"ID": 1, "pose": {"translation": {"x":1,"y":2,"z":0.5}, "rotation": {"quaternion": {"W":1,"X":0,"Y":0,"Z":0}}}}]
  })", "non_string_name");
  expect_rejected(R"({
    "field-dimensions": {"length": "wide", "width": 8.0},
    "tags": [{"ID": 1, "pose": {"translation": {"x":1,"y":2,"z":0.5}, "rotation": {"quaternion": {"W":1,"X":0,"Y":0,"Z":0}}}}]
  })", "wrong_type_field_length");
  expect_rejected(R"({
    "tags": [{"ID": "1", "pose": {"translation": {"x":1,"y":2,"z":0.5}, "rotation": {"quaternion": {"W":1,"X":0,"Y":0,"Z":0}}}}]
  })", "string_tag_id");
  expect_rejected(R"({
    "tags": [{"ID": 1, "pose": {"translation": {"x":"bad","y":2,"z":0.5}, "rotation": {"quaternion": {"W":1,"X":0,"Y":0,"Z":0}}}}]
  })", "string_translation_x");
  expect_rejected(R"({
    "tags": [{"ID": 1, "size": "big", "pose": {"translation": {"x":1,"y":2,"z":0.5}, "rotation": {"quaternion": {"W":1,"X":0,"Y":0,"Z":0}}}}]
  })", "string_tag_size");
  expect_rejected(R"({
    "tags": [{"ID": 1, "size": -0.1, "pose": {"translation": {"x":1,"y":2,"z":0.5}, "rotation": {"quaternion": {"W":1,"X":0,"Y":0,"Z":0}}}}]
  })", "negative_tag_size");
  expect_rejected(R"({
    "field-dimensions": {"length": -16.0, "width": 8.0},
    "tags": [{"ID": 1, "pose": {"translation": {"x":1,"y":2,"z":0.5}, "rotation": {"quaternion": {"W":1,"X":0,"Y":0,"Z":0}}}}]
  })", "negative_field_length");

  // Duplicate AprilTag IDs (must fail closed and leave out.tags empty)
  expect_rejected(R"({
    "tags": [
      {"ID": 7, "pose": {"translation": {"x":1,"y":2,"z":0.5}, "rotation": {"quaternion": {"W":1,"X":0,"Y":0,"Z":0}}}},
      {"ID": 7, "pose": {"translation": {"x":3,"y":4,"z":0.5}, "rotation": {"quaternion": {"W":1,"X":0,"Y":0,"Z":0}}}}
    ]
  })", "duplicate_tag_id");

  // Zero-norm quaternion
  expect_rejected(R"({
    "tags": [{"ID": 1, "pose": {"translation": {"x":1,"y":2,"z":0.5}, "rotation": {"quaternion": {"W":0,"X":0,"Y":0,"Z":0}}}}]
  })", "zero_norm_quat");

  // Overflow / non-finite quaternion norm & translation
  expect_rejected(R"({
    "tags": [{"ID": 1, "pose": {"translation": {"x":1,"y":2,"z":0.5}, "rotation": {"quaternion": {"W":1e200,"X":0,"Y":0,"Z":0}}}}]
  })", "overflow_quat_norm");
  expect_rejected(R"({
    "tags": [{"ID": 1, "pose": {"translation": {"x":1e309,"y":2,"z":0.5}, "rotation": {"quaternion": {"W":1,"X":0,"Y":0,"Z":0}}}}]
  })", "overflow_translation");
}

TEST(PoseHistoryBufferTest, InterpolationExtrapolationAndValidation) {
  PoseHistoryBuffer buf;
  EXPECT_TRUE(buf.empty());
  EXPECT_FALSE(buf.Interpolate(1000LL * kNsPerMs).has_value());

  // Reject non-finite and zero-norm quaternion poses fail-closed.
  Pose3d nan_pose{};
  nan_pose.x_m = std::numeric_limits<double>::quiet_NaN();
  EXPECT_FALSE(buf.AddSample(1000LL * kNsPerMs, nan_pose));

  Pose3d zero_quat{};
  zero_quat.qw = 0.0;
  EXPECT_FALSE(buf.AddSample(1000LL * kNsPerMs, zero_quat));
  EXPECT_TRUE(buf.empty());

  // Add two poses 20 ms apart rotating from 0 deg to +90 deg with antipodal
  // quaternion sign flip on sample 2 to exercise shortest-arc SLERP.
  const int64_t t0 = 1000LL * kNsPerMs;
  const int64_t t1 = 1020LL * kNsPerMs;
  const Pose3d p0 = Pose3d::FromSE3(MakeFieldRobotPose(1.0, 2.0, 0.0, 0.0));
  Pose3d p1 =
      Pose3d::FromSE3(MakeFieldRobotPose(1.1, 2.2, 0.5 * std::numbers::pi, 0.0));
  p1.qw = -p1.qw;
  p1.qx = -p1.qx;
  p1.qy = -p1.qy;
  p1.qz = -p1.qz;

  ASSERT_TRUE(buf.AddSample(t0, p0));
  ASSERT_TRUE(buf.AddSample(t1, p1));

  // Midpoint at t0 + 10 ms -> x=1.05, y=2.10, yaw=+45 deg.
  const auto mid = buf.Interpolate(t0 + 10LL * kNsPerMs);
  ASSERT_TRUE(mid.has_value());
  EXPECT_NEAR(mid->x_m, 1.05, 1e-6);
  EXPECT_NEAR(mid->y_m, 2.10, 1e-6);
  EXPECT_NEAR(mid->ToPose2d().yaw_rad, 0.25 * std::numbers::pi, 1e-6);

  // Bounded forward extrapolation: 10 ms past t1 (linear speed ~5.59 m/s? Wait:
  // dx=0.1, dy=0.2 in 0.02 s -> 11.18 m/s > 10 m/s -> treated as jump/held!).
  // Use a realistic 2 m/s motion in a second buffer to test extrapolation vs
  // teleport hold explicitly.
  PoseHistoryBuffer smooth_buf;
  const Pose3d s0 = Pose3d::FromSE3(MakeFieldRobotPose(2.0, 3.0, 0.0, 0.0));
  const Pose3d s1 = Pose3d::FromSE3(MakeFieldRobotPose(2.04, 3.0, 0.04, 0.0));
  ASSERT_TRUE(smooth_buf.AddSample(t0, s0));
  ASSERT_TRUE(smooth_buf.AddSample(t1, s1));

  const auto ext_10ms = smooth_buf.Interpolate(t1 + 10LL * kNsPerMs);
  ASSERT_TRUE(ext_10ms.has_value());
  EXPECT_NEAR(ext_10ms->x_m, 2.06, 1e-6);
  EXPECT_NEAR(ext_10ms->ToPose2d().yaw_rad, 0.06, 1e-5);

  // Extrapolation caps cleanly at kMaxSimPoseExtrapolationS (40 ms).
  const auto ext_200ms = smooth_buf.Interpolate(t1 + 200LL * kNsPerMs);
  ASSERT_TRUE(ext_200ms.has_value());
  EXPECT_NEAR(ext_200ms->x_m, 2.12, 1e-6);

  // Beyond max_age_ns (500 ms) returns std::nullopt.
  EXPECT_FALSE(smooth_buf.Interpolate(t1 + 600LL * kNsPerMs).has_value());

  // Teleport (> 10 m/s) holds newest pose without overshoot.
  const Pose3d teleport =
      Pose3d::FromSE3(MakeFieldRobotPose(8.0, 3.0, 0.0, 0.0));
  ASSERT_TRUE(smooth_buf.AddSample(t1 + 20LL * kNsPerMs, teleport));
  const auto after_tp = smooth_buf.Interpolate(t1 + 30LL * kNsPerMs);
  ASSERT_TRUE(after_tp.has_value());
  EXPECT_NEAR(after_tp->x_m, 8.0, 1e-6);
}

TEST(SyntheticCameraSourceTest, FollowsExternalPoseProviderAndFallsBack) {
  std::atomic<bool> use_external{true};
  SyntheticCameraSource::Options opts;
  opts.source.camera_id = 0;
  opts.source.name = "ext-sim-cam";
  opts.source.width = 320;
  opts.source.height = 240;
  opts.source.fps = 60.0;
  opts.layout = MakeDefaultDemoFieldLayout();
  opts.external_pose_provider =
      [&](int64_t /*capture_time_ns*/) -> std::optional<Pose3d> {
    if (!use_external.load(std::memory_order_acquire)) {
      return std::nullopt;
    }
    return Pose3d::FromSE3(MakeFieldRobotPose(3.25, 4.15, 0.25, 0.0));
  };

  SyntheticCameraSource src(std::move(opts));
  std::atomic<int> frames{0};
  src.SetFrameCallback([&](const Frame&) {
    frames.fetch_add(1, std::memory_order_acq_rel);
  });
  ASSERT_TRUE(src.Start());

  for (int i = 0; i < 100 && frames.load(std::memory_order_acquire) < 3; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_GE(frames.load(std::memory_order_acquire), 3);
  EXPECT_TRUE(src.UsingExternalPose());
  const Pose2d ext_truth = src.LatestGroundTruthPose();
  EXPECT_NEAR(ext_truth.x_m, 3.25, 1e-5);
  EXPECT_NEAR(ext_truth.y_m, 4.15, 1e-5);
  EXPECT_NEAR(ext_truth.yaw_rad, 0.25, 1e-5);

  // Stop supplying external pose -> falls back gracefully to built-in orbit.
  const int before_fallback = frames.load(std::memory_order_acquire);
  use_external.store(false, std::memory_order_release);
  for (int i = 0;
       i < 100 && frames.load(std::memory_order_acquire) < before_fallback + 3;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  EXPECT_FALSE(src.UsingExternalPose());
  src.Stop();
}

TEST(SyntheticCameraSourceTest,
     AutoRecenterOnLayoutChangeTracksOriginConvention) {
  FieldLayout welded;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-welded.json",
                                      kFrcAprilTagSizeM, &welded, &err))
      << err;
  const FieldLayout demo = MakeDefaultDemoFieldLayout(kFrcAprilTagSizeM);

  auto rig = MakeDemoRigOptions(demo, 320, 240, 60.0, 1);
  ASSERT_EQ(rig.size(), 1u);
  ASSERT_TRUE(rig[0].auto_recenter_on_layout_change);

  SyntheticCameraSource src(std::move(rig[0]));
  std::atomic<int> frames{0};
  src.SetFrameCallback([&](const Frame&) {
    frames.fetch_add(1, std::memory_order_acq_rel);
  });
  ASSERT_TRUE(src.Start());

  // 1. Demo Arena (legacy Blue-Wall) starts in positive [0, L] x [0, W] zone.
  for (int i = 0; i < 100 && frames.load(std::memory_order_acquire) < 2; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_GE(frames.load(std::memory_order_acquire), 2);
  const Pose2d demo_pose = src.LatestGroundTruthPose();
  EXPECT_GT(demo_pose.x_m, 1.5);
  EXPECT_GT(demo_pose.y_m, 3.0);

  // 2. Switching to 2026 Rebuilt (WPILib 2027 field-center) auto-recenters
  //    into the Red alliance zone (negative X, inside 2027 bounds).
  const int before_welded = frames.load(std::memory_order_acquire);
  src.UpdateFieldLayout(welded);
  for (int i = 0;
       i < 100 && frames.load(std::memory_order_acquire) < before_welded + 3;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const Pose2d welded_pose = src.LatestGroundTruthPose();
  EXPECT_LT(welded_pose.x_m, -5.0);
  EXPECT_TRUE(welded.IsPointInsideField(welded_pose.x_m, welded_pose.y_m));

  // 3. Switching back to Demo Arena recenters back to positive Blue-Wall orbit.
  const int before_back = frames.load(std::memory_order_acquire);
  src.UpdateFieldLayout(demo);
  for (int i = 0;
       i < 100 && frames.load(std::memory_order_acquire) < before_back + 3;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  const Pose2d back_pose = src.LatestGroundTruthPose();
  EXPECT_GT(back_pose.x_m, 1.5);
  src.Stop();

  // 4. With auto_recenter_on_layout_change=false, custom orbit is preserved.
  SyntheticCameraSource::Options fixed_opts;
  fixed_opts.source.camera_id = 1;
  fixed_opts.source.name = "fixed-orbit-cam";
  fixed_opts.source.width = 320;
  fixed_opts.source.height = 240;
  fixed_opts.source.fps = 60.0;
  fixed_opts.layout = demo;
  fixed_opts.center_x_m = 3.5;
  fixed_opts.center_y_m = 2.5;
  fixed_opts.orbit_radius_x_m = 0.0;
  fixed_opts.orbit_radius_y_m = 0.0;
  fixed_opts.yaw_sweep_rad = 0.0;
  fixed_opts.auto_recenter_on_layout_change = false;

  SyntheticCameraSource fixed_src(std::move(fixed_opts));
  std::atomic<int> fixed_frames{0};
  fixed_src.SetFrameCallback([&](const Frame&) {
    fixed_frames.fetch_add(1, std::memory_order_acq_rel);
  });
  ASSERT_TRUE(fixed_src.Start());
  fixed_src.UpdateFieldLayout(welded);
  for (int i = 0; i < 100 && fixed_frames.load(std::memory_order_acquire) < 3;
       ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  ASSERT_GE(fixed_frames.load(std::memory_order_acquire), 3);
  const Pose2d fixed_pose = fixed_src.LatestGroundTruthPose();
  EXPECT_NEAR(fixed_pose.x_m, 3.5, 1e-6);
  EXPECT_NEAR(fixed_pose.y_m, 2.5, 1e-6);
  fixed_src.Stop();
}

// ============================================================================
// Core Audit Regression Tests (Mailbox, V4L2, Recorder, Runner, Stage, Config)
// ============================================================================

TEST(FrameMailboxAuditTest, ConcurrentReservePublishAndConsumerReadIsSafe) {
  FrameMailbox mailbox;
  std::atomic<bool> stop{false};
  std::atomic<uint64_t> consumed{0};

  auto make_frame = [](uint32_t w, uint32_t h, uint8_t fill, uint64_t seq) {
    FrameMetadata meta;
    meta.width = w;
    meta.height = h;
    meta.stride = w;
    meta.format = PixelFormat::kGray8;
    meta.sequence_number = seq;
    return Frame::Owned(meta, std::vector<uint8_t>(static_cast<size_t>(w) * h, fill));
  };

  const Frame small_frame = make_frame(64, 48, 0x2Au, 1);
  const Frame large_frame = make_frame(160, 120, 0x55u, 2);

  // Two concurrent producers (simulating live source callback + PublishFrame)
  // plus a concurrent Reserve() caller and a consumer holding Frame copies.
  std::thread pub1([&]() {
    for (int i = 0; i < 400; ++i) {
      EXPECT_TRUE(mailbox.Publish((i % 2 == 0) ? small_frame : large_frame));
    }
  });
  std::thread pub2([&]() {
    for (int i = 0; i < 400; ++i) {
      EXPECT_TRUE(mailbox.Publish((i % 2 == 0) ? large_frame : small_frame));
    }
  });
  std::thread reserver([&]() {
    for (int i = 0; i < 400; ++i) {
      mailbox.Reserve(static_cast<size_t>((i % 4 + 1) * 32 * 1024));
    }
  });
  std::thread consumer([&]() {
    std::vector<Frame> held_copies;
    while (!stop.load(std::memory_order_acquire)) {
      if (const Frame* f = mailbox.TakeNewest()) {
        ASSERT_TRUE(f->holds_image());
        const uint8_t expected = (f->width() == 64u) ? 0x2Au : 0x55u;
        EXPECT_EQ(f->data()[0], expected);
        EXPECT_EQ(f->data()[f->size() - 1], expected);
        held_copies.push_back(*f);
        if (held_copies.size() > 6u) {
          for (const auto& copy : held_copies) {
            const uint8_t cexp = (copy.width() == 64u) ? 0x2Au : 0x55u;
            EXPECT_EQ(copy.data()[0], cexp);
          }
          held_copies.clear();
        }
        consumed.fetch_add(1, std::memory_order_relaxed);
      }
    }
  });

  pub1.join();
  pub2.join();
  reserver.join();
  stop.store(true, std::memory_order_release);
  consumer.join();
  EXPECT_GT(consumed.load(std::memory_order_relaxed), 0u);
}

#if defined(__linux__)
TEST(V4L2SourceAuditTest, RejectsNonFiniteControls) {
  CameraSourceConfig cfg;
  cfg.device_path = "/dev/nonexistent-v4l2-test-node";
  auto src = CreatePlatformCameraSource(cfg);
  ASSERT_NE(src, nullptr);

  const CameraControls initial = src->GetControls();
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  const double inf_v = std::numeric_limits<double>::infinity();

  for (const double bad : {nan_v, inf_v, -inf_v}) {
    CameraControls bad_exp = initial;
    bad_exp.auto_exposure = false;
    bad_exp.exposure_ms = bad;
    EXPECT_FALSE(src->SetControls(bad_exp));
    EXPECT_DOUBLE_EQ(src->GetControls().exposure_ms, initial.exposure_ms);

    CameraControls bad_gain = initial;
    bad_gain.auto_gain = false;
    bad_gain.gain = bad;
    EXPECT_FALSE(src->SetControls(bad_gain));
    EXPECT_DOUBLE_EQ(src->GetControls().gain, initial.gain);
  }
}
#endif

TEST(FrameRecorderAuditTest, NonFiniteAndTinyPositiveRatesAreSafeAndConcurrent) {
  const auto tmp_dir = UniqueTestTempDir("vision_recorder_audit");
  std::filesystem::remove_all(tmp_dir);

  FrameMetadata meta;
  meta.width = 32;
  meta.height = 24;
  meta.stride = 32;
  meta.format = PixelFormat::kGray8;
  meta.capture_time_ns = 1'000'000'000LL;
  Frame frame = Frame::Owned(meta, std::vector<uint8_t>(32 * 24, 120));

  PipelineConfig pcfg;
  pcfg.camera_name = "cam_audit";
  FrameResult res;
  res.success = true;
  res.pose.rejected_tag_count = 1;

  // Non-finite (+Inf / NaN) and negative rates must fail closed (never record).
  {
    FrameRecorder rec({
        .output_dir = tmp_dir,
        .sample_hz = std::numeric_limits<double>::infinity(),
        .rejected_hz = std::numeric_limits<double>::quiet_NaN(),
    });
    EXPECT_FALSE(rec.MaybeRecord(frame, res, pcfg));
    rec.Flush();
    EXPECT_EQ(rec.frames_written(), 0u);
  }

  // Tiny positive rates (1e-300 Hz) must not overflow int64_t period_ns.
  {
    FrameRecorder rec({
        .output_dir = tmp_dir,
        .sample_hz = 1e-300,
        .rejected_hz = 0.0,
    });
    EXPECT_TRUE(rec.MaybeRecord(frame, res, pcfg));
    FrameMetadata meta2 = meta;
    meta2.capture_time_ns += 1'000'000'000LL;
    Frame frame2 = Frame::Owned(meta2, std::vector<uint8_t>(32 * 24, 120));
    EXPECT_FALSE(rec.MaybeRecord(frame2, res, pcfg));
    rec.Flush();
    EXPECT_EQ(rec.frames_written(), 1u);
  }
  {
    const auto rej_dir = UniqueTestTempDir("vision_recorder_audit_rej");
    std::filesystem::remove_all(rej_dir);
    FrameRecorder rec({
        .output_dir = rej_dir,
        .sample_hz = 0.0,
        .rejected_hz = 1e-300,
    });
    EXPECT_TRUE(rec.MaybeRecord(frame, res, pcfg));
    FrameMetadata meta2 = meta;
    meta2.capture_time_ns += 1'000'000'000LL;
    Frame frame2 = Frame::Owned(meta2, std::vector<uint8_t>(32 * 24, 120));
    EXPECT_FALSE(rec.MaybeRecord(frame2, res, pcfg));
    rec.Flush();
    EXPECT_EQ(rec.frames_written(), 1u);
    std::filesystem::remove_all(rej_dir);
  }

  // Concurrent MaybeRecord + WriteNow + Flush under split queue_mu_ / disk_mu_.
  {
    FrameRecorder rec({
        .output_dir = tmp_dir,
        .max_bytes = 64 * 1024,
        .sample_hz = 1000.0,
        .rejected_hz = 1000.0,
        .max_queue_size = 4,
    });
    std::thread producer([&]() {
      for (int i = 0; i < 40; ++i) {
        FrameMetadata m = meta;
        m.capture_time_ns = 2'000'000'000LL + i * 5'000'000LL;
        Frame f = Frame::Owned(m, std::vector<uint8_t>(32 * 24, 90));
        rec.MaybeRecord(f, res, pcfg);
      }
    });
    std::thread sync_writer([&]() {
      for (int i = 0; i < 5; ++i) {
        FrameMetadata m = meta;
        m.capture_time_ns = 5'000'000'000LL + i * 5'000'000LL;
        Frame f = Frame::Owned(m, std::vector<uint8_t>(32 * 24, 150));
        EXPECT_TRUE(rec.WriteNow(f, res, pcfg, "manual"));
      }
    });
    producer.join();
    sync_writer.join();
    rec.Flush();
    EXPECT_GT(rec.frames_written(), 0u);
  }
  std::filesystem::remove_all(tmp_dir);
}

TEST(CameraRunnerAuditTest, ConnectionCallbackCanReenterRunnerWithoutDeadlock) {
  struct SyncCallbackSource final : public CameraSource {
    std::atomic<bool> running{false};
    std::atomic<bool> connected{false};
    std::mutex cb_mu;
    ConnectionCallback conn_cb;

    uint32_t camera_id() const override { return 1; }
    std::string device_id() const override { return "sync_cb_dev"; }
    std::string name() const override { return "sync_cb"; }
    std::vector<CameraMode> SupportedModes() const override { return {}; }
    CameraMode CurrentMode() const override { return {}; }
    bool SetMode(const CameraMode&) override { return true; }
    CameraControls GetControls() const override { return {}; }
    bool SetControls(const CameraControls&) override { return true; }
    void SetFrameCallback(FrameCallback) override {}
    void SetConnectionCallback(ConnectionCallback cb) override {
      std::lock_guard lk(cb_mu);
      conn_cb = std::move(cb);
    }
    bool Start() override {
      running.store(true, std::memory_order_release);
      connected.store(true, std::memory_order_release);
      ConnectionCallback cb;
      {
        std::lock_guard lk(cb_mu);
        cb = conn_cb;
      }
      if (cb) cb(ConnectionState::kConnected, "sync start");
      return true;
    }
    void Stop() override {
      running.store(false, std::memory_order_release);
      connected.store(false, std::memory_order_release);
    }
    bool IsRunning() const override {
      return running.load(std::memory_order_acquire);
    }
    bool IsConnected() const override {
      return connected.load(std::memory_order_acquire);
    }
  };

  CameraRunner::Config cfg;
  cfg.manage_source_reconnect = true;
  cfg.frame_timeout_ns = 100LL * kNsPerMs;
  cfg.first_frame_timeout_ns = 100LL * kNsPerMs;
  cfg.first_retry_ns = 10LL * kNsPerMs;
  cfg.max_retry_ns = 20LL * kNsPerMs;
  cfg.source_factory = [](const CameraSourceConfig&) {
    return std::make_unique<SyncCallbackSource>();
  };

  CameraRunner runner(std::move(cfg));
  std::atomic<int> reentrant_calls{0};
  runner.SetOnConnectionEvent([&](ConnectionState, std::string_view) {
    // Re-enter runner APIs that acquire source_holder->mu / stats_mu.
    (void)runner.HasSource();
    (void)runner.IsRunning();
    (void)runner.GetStats();
    (void)runner.WithSource([](CameraSource* s) { return s != nullptr; });
    reentrant_calls.fetch_add(1, std::memory_order_relaxed);
  });

  // 1. AttachSource synchronous Start() callback must not deadlock.
  ASSERT_TRUE(runner.AttachSource(std::make_unique<SyncCallbackSource>(), true));
  EXPECT_GE(reentrant_calls.load(), 1);

  // 2. RunStepOnce() connection & stall callbacks must not deadlock on
  //    reconnect_mu or source_holder->mu.
  const int64_t t0 = 1'000'000'000LL;
  runner.RunStepOnce(t0);
  // Trigger stall timeout -> emits kDisconnected + kDisconnected ("capture
  // stopped") and reconnects via source_factory -> emits sync kConnected.
  runner.RunStepOnce(t0 + 500LL * kNsPerMs);
  runner.RunStepOnce(t0 + 600LL * kNsPerMs);
  EXPECT_GE(reentrant_calls.load(), 3);

  // 3. Start() synchronous callback on a non-running attached source must not
  //    deadlock.
  ASSERT_TRUE(runner.AttachSource(std::make_unique<SyncCallbackSource>(), false));
  ASSERT_TRUE(runner.Start());
  runner.Stop();
  EXPECT_GE(reentrant_calls.load(), 4);
}

TEST(AprilTagStageAuditTest,
     RejectsNonFiniteMarginCornersAndCovarianceEvenWithoutSanityGates) {
  struct InjectBadTagBackend final : public DetectorBackend {
    TagDetection tag;
    std::string name() const override { return "inject-bad-tag"; }
    bool is_gpu() const override { return false; }
    BackendDetectionOutput Detect(
        const uint8_t*, uint32_t, uint32_t, uint32_t,
        const gpu_apriltags::CameraModel&) override {
      BackendDetectionOutput out;
      out.tags.push_back(tag);
      return out;
    }
    void UpdateSettings(const DetectorSettings&) override {}
  };

  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      800.0, 800.0, 320.0, 240.0, 640, 480);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.50, 0.0, 0.0, 0.0);
  const auto layout = MakeDefaultDemoFieldLayout(0.1651);

  FrameMetadata meta;
  meta.width = 640;
  meta.height = 480;
  meta.stride = 640;
  meta.format = PixelFormat::kGray8;
  Frame frame = Frame::Owned(meta, std::vector<uint8_t>(640 * 480, 128));

  auto make_valid_tag = []() {
    TagDetection td;
    td.tag_id = 1;
    td.hamming = 0;
    td.decision_margin = 60.0;
    td.corners_px = {{{280.0, 280.0},
                      {360.0, 280.0},
                      {360.0, 200.0},
                      {280.0, 200.0}}};
    td.center_px = {320.0, 240.0};
    return td;
  };

  auto run_case = [&](const TagDetection& td, bool disable_sanity_gates,
                      double override_mount_std = 0.01) {
    auto backend = std::make_shared<InjectBadTagBackend>();
    backend->tag = td;
    PipelineConfig cfg;
    cfg.camera_model = cam;
    cfg.extrinsics = ext;
    cfg.layout = layout;
    cfg.calibrated = true;
    cfg.enable_pose_sanity_gates = !disable_sanity_gates;
    cfg.mount_translation_std_m = override_mount_std;
    VisionPipeline pipe(cfg, backend);
    return pipe.ProcessFrame(frame);
  };

  // 1. NaN decision_margin must be rejected (not pass `NaN < min` as false).
  {
    auto td = make_valid_tag();
    td.decision_margin = nan_v;
    const auto res = run_case(td, /*disable_sanity_gates=*/true);
    EXPECT_FALSE(res.pose.valid);
    ASSERT_EQ(res.tags.size(), 1u);
    EXPECT_EQ(res.tags[0].reject_reason, "decision_margin");
  }

  // 2. NaN corner coordinate must fail closed even with sanity gates off.
  {
    auto td = make_valid_tag();
    td.corners_px[0][0] = nan_v;
    const auto res = run_case(td, /*disable_sanity_gates=*/true);
    EXPECT_FALSE(res.pose.valid);
    ASSERT_EQ(res.tags.size(), 1u);
    EXPECT_EQ(res.tags[0].reject_reason, "non_finite");
  }

  // 3. NaN corner covariance must fail closed (no std::max(0.0, NaN) collapse).
  {
    auto td = make_valid_tag();
    td.has_corner_cov = true;
    td.corner_cov[0] = {nan_v, 0.0, 0.25};
    const auto res = run_case(td, /*disable_sanity_gates=*/true);
    EXPECT_FALSE(res.pose.valid);
  }

  // 4. Non-finite mount uncertainty must fail closed even with sanity gates off.
  {
    auto td = make_valid_tag();
    const auto res = run_case(td, /*disable_sanity_gates=*/true, nan_v);
    EXPECT_FALSE(res.pose.valid);
  }
}

TEST(DetectorSettingsAuditTest, ApplyJsonPatchValidatesFloatsAndEnumsStrictly) {
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  const double inf_v = std::numeric_limits<double>::infinity();

  DetectorSettings ds;
  // Valid "external" ROI mode must map to ExternalMask (not AutoTileFilter).
  ds.ApplyJsonPatch(nlohmann::json{{"gpu_roi_mode", "external"}});
  EXPECT_EQ(ds.gpu_roi_mode, gpu_apriltags::RoiMode::ExternalMask);

  const DetectorSettings snapshot = ds;

  // Non-finite floats must throw and leave DetectorSettings unchanged.
  EXPECT_THROW(ds.ApplyJsonPatch(nlohmann::json{{"quad_decimate", nan_v}}),
               std::invalid_argument);
  EXPECT_THROW(ds.ApplyJsonPatch(nlohmann::json{{"quad_sigma", inf_v}}),
               std::invalid_argument);
  EXPECT_THROW(
      ds.ApplyJsonPatch(nlohmann::json{{"min_decision_margin", -inf_v}}),
      std::invalid_argument);

  // Unknown enum strings must throw fail-closed and leave settings unchanged.
  EXPECT_THROW(ds.ApplyJsonPatch(nlohmann::json{{"backend", "cuda"}}),
               std::invalid_argument);
  EXPECT_THROW(ds.ApplyJsonPatch(nlohmann::json{{"family", "tag99h99"}}),
               std::invalid_argument);
  EXPECT_THROW(
      ds.ApplyJsonPatch(nlohmann::json{{"gpu_pipeline_mode", "turbo"}}),
      std::invalid_argument);
  EXPECT_THROW(ds.ApplyJsonPatch(nlohmann::json{{"gpu_roi_mode", "magic"}}),
               std::invalid_argument);

  // Atomic rollback: valid field + invalid field in same patch mutates nothing.
  EXPECT_THROW(
      ds.ApplyJsonPatch(
          nlohmann::json{{"max_hamming", 3}, {"gpu_roi_mode", "invalid"}}),
      std::invalid_argument);
  EXPECT_EQ(ds, snapshot);
}

TEST(CalibrationSessionAuditTest,
     GuardsNonFiniteSpacingRatioAndThreadSafeLastResult) {
  const double nan_v = std::numeric_limits<double>::quiet_NaN();

  const auto spec =
      CalibrationBoardSpec::MakeAprilGridByRatio(3, 2, 0.10, nan_v, 0);
  EXPECT_DOUBLE_EQ(spec.tag_spacing_ratio, kDefaultAprilGridSpacingRatio);
  for (const auto& t : spec.tags) {
    EXPECT_TRUE(std::isfinite(t.center_x_m));
    EXPECT_TRUE(std::isfinite(t.center_y_m));
  }

  CalibrationSession session;
  CalibrationSessionOptions opts;
  opts.camera_key = "cam_cal_audit";
  opts.board_type = "aprilgrid";
  opts.cols = 3;
  opts.rows = 2;
  opts.tag_size_m = 0.10;
  opts.tag_spacing_ratio = nan_v;
  session.Start(opts);
  EXPECT_DOUBLE_EQ(session.options().tag_spacing_ratio,
                   kDefaultAprilGridSpacingRatio);
  EXPECT_FALSE(session.last_result().has_value());

  // Concurrent Solve() and last_result() calls must be race-free under TSan.
  std::thread reader([&]() {
    for (int i = 0; i < 100; ++i) {
      auto r = session.last_result();
      (void)r;
    }
  });
  (void)session.Solve();
  reader.join();
  ASSERT_TRUE(session.last_result().has_value());
}

TEST(PersistenceAuditTest,
     StrictValidationAndPhotonVisionUnknownRmseRoundTrip) {
  std::string err;

  // 1. PhotonVision export omits calRMSE when reproj_error_px < 0 (Unknown),
  //    so exported JSON re-imports cleanly.
  CalibrationRecord unknown_rms;
  unknown_rms.camera_model = gpu_apriltags::CameraModel::make_brown_conrady(
      800.0, 800.0, 640.0, 360.0, 1280, 720, -0.05, 0.01, 0.0, 0.0);
  unknown_rms.reproj_error_px = kUnknownReprojErrorPx;
  unknown_rms.quality_label = "Unknown";
  const nlohmann::json pv = ExportPhotonVisionCalibrationJson(unknown_rms);
  EXPECT_FALSE(pv.contains("calRMSE"));
  CalibrationRecord pv_rt;
  ASSERT_TRUE(ImportPhotonVisionCalibrationJson(pv, &pv_rt, &err)) << err;
  EXPECT_DOUBLE_EQ(pv_rt.reproj_error_px, kUnknownReprojErrorPx);
  EXPECT_EQ(pv_rt.quality_label, "Unknown");

  // 2. CameraModelFromJson fails closed on unknown or non-string readout_axis.
  nlohmann::json cam_j = CameraModelToJson(unknown_rms.camera_model);
  gpu_apriltags::CameraModel cm_out;
  cam_j["readout_axis"] = "diagonal";
  EXPECT_FALSE(CameraModelFromJson(cam_j, &cm_out, &err));
  cam_j["readout_axis"] = 123;
  EXPECT_FALSE(CameraModelFromJson(cam_j, &cm_out, &err));
  cam_j["readout_axis"] = "columns";
  ASSERT_TRUE(CameraModelFromJson(cam_j, &cm_out, &err)) << err;
  EXPECT_EQ(cm_out.readout_axis, gpu_apriltags::ReadoutAxis::Columns);

  // 3. CalibrationRecordFromJson rejects arbitrary negative
  //    held_out_reproj_error_px while permitting -1.0 sentinel and >= 0.
  CalibrationRecord valid_rec = unknown_rms;
  valid_rec.reproj_error_px = 0.25;
  valid_rec.quality_label = "Good";
  nlohmann::json rec_j = valid_rec.ToJson();
  CalibrationRecord rec_out;
  rec_j["held_out_reproj_error_px"] = -2.5;
  EXPECT_FALSE(CalibrationRecordFromJson(rec_j, &rec_out, &err));
  rec_j["held_out_reproj_error_px"] = -1.0;
  EXPECT_TRUE(CalibrationRecordFromJson(rec_j, &rec_out, &err)) << err;
  rec_j["held_out_reproj_error_px"] = 0.30;
  EXPECT_TRUE(CalibrationRecordFromJson(rec_j, &rec_out, &err)) << err;

  // 4. FRC team number aligns to IPv4 10.TE.AM.2 limit (25599).
  EXPECT_EQ(kMaxConfigFrcTeamNumber, 25599);
  Nt4Settings nt4;
  EXPECT_TRUE(
      Nt4SettingsFromJson(nlohmann::json{{"team_number", 25599}}, &nt4, &err))
      << err;
  EXPECT_EQ(nt4.team_number, 25599);
  EXPECT_FALSE(
      Nt4SettingsFromJson(nlohmann::json{{"team_number", 25600}}, &nt4, &err));
}

TEST(PoseTrustConfigTest, DetectorSettingsPersistenceAndFailClosedValidation) {
  // 1. Default values and JSON serialization match contract.
  DetectorSettings defaults;
  EXPECT_DOUBLE_EQ(defaults.max_single_tag_ambiguity,
                   kDefaultMaxSingleTagAmbiguity);
  EXPECT_DOUBLE_EQ(defaults.high_ambiguity_warning_threshold,
                   kDefaultHighAmbiguityWarningThreshold);
  EXPECT_FALSE(defaults.reject_single_tag_poses);
  EXPECT_DOUBLE_EQ(defaults.single_tag_trust_scale, kDefaultSingleTagTrustScale);
  EXPECT_DOUBLE_EQ(defaults.max_tag_range_m, kDefaultMaxTagRangeM);
  EXPECT_DOUBLE_EQ(defaults.max_reproj_error_px, kDefaultMaxReprojErrorPx);

  const nlohmann::json def_j = defaults.ToJson();
  EXPECT_DOUBLE_EQ(def_j.at("max_single_tag_ambiguity").get<double>(), 0.25);
  EXPECT_DOUBLE_EQ(def_j.at("high_ambiguity_warning_threshold").get<double>(),
                   0.15);
  EXPECT_EQ(def_j.at("reject_single_tag_poses").get<bool>(), false);
  EXPECT_DOUBLE_EQ(def_j.at("single_tag_trust_scale").get<double>(), 0.35);
  EXPECT_DOUBLE_EQ(def_j.at("max_tag_range_m").get<double>(), 8.0);
  EXPECT_DOUBLE_EQ(def_j.at("max_reproj_error_px").get<double>(), 3.5);

  // 2. Fail-closed bounds, type, and finiteness rejections preserve state.
  const std::vector<nlohmann::json> bad_patches = {
      {{"max_single_tag_ambiguity", 0.0}},
      {{"max_single_tag_ambiguity", 0.009}},
      {{"max_single_tag_ambiguity", 1.01}},
      {{"max_single_tag_ambiguity", "0.25"}},
      {{"max_single_tag_ambiguity", true}},
      {{"max_single_tag_ambiguity", std::numeric_limits<double>::quiet_NaN()}},
      {{"high_ambiguity_warning_threshold", -0.01}},
      {{"high_ambiguity_warning_threshold", 1.01}},
      {{"high_ambiguity_warning_threshold", "0.15"}},
      {{"high_ambiguity_warning_threshold",
        std::numeric_limits<double>::infinity()}},
      {{"reject_single_tag_poses", 1}},
      {{"reject_single_tag_poses", "true"}},
      {{"reject_single_tag_poses", nullptr}},
      {{"single_tag_trust_scale", 0.049}},
      {{"single_tag_trust_scale", 1.01}},
      {{"single_tag_trust_scale", false}},
      {{"max_tag_range_m", 0.49}},
      {{"max_tag_range_m", 20.01}},
      {{"max_tag_range_m", "8.0"}},
      {{"max_reproj_error_px", 0.49}},
      {{"max_reproj_error_px", 25.01}},
      {{"max_reproj_error_px", "3.5"}},
  };
  DetectorSettings guarded;
  guarded.max_single_tag_ambiguity = 0.22;
  for (const auto& bad : bad_patches) {
    EXPECT_THROW(guarded.ApplyJsonPatch(bad), std::invalid_argument)
        << "expected rejection for " << bad.dump();
    EXPECT_DOUBLE_EQ(guarded.max_single_tag_ambiguity, 0.22);
  }

  // 3. Independently lowering max_single_tag_ambiguity below warning threshold
  //    is accepted by ApplyJsonPatch (clamped at runtime in AprilTagStage).
  DetectorSettings indep;
  EXPECT_NO_THROW(indep.ApplyJsonPatch({{"max_single_tag_ambiguity", 0.10}}));
  EXPECT_DOUBLE_EQ(indep.max_single_tag_ambiguity, 0.10);
  EXPECT_DOUBLE_EQ(indep.high_ambiguity_warning_threshold, 0.15);

  // 4. Full VisionConfig SaveToFile / LoadFromFile round-trip + legacy load.
  const auto tmp_dir = UniqueTestTempDir("pose_trust_persist_test");
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto cfg_path = tmp_dir / "vision_config.json";

  VisionConfig saved;
  CameraConfigEntry cam;
  cam.stable_key = "cam-pose-trust";
  cam.name = "front-left";
  cam.extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.50, 0.0, -5.0, 0.0);
  cam.detector.max_single_tag_ambiguity = 0.18;
  cam.detector.high_ambiguity_warning_threshold = 0.09;
  cam.detector.reject_single_tag_poses = true;
  cam.detector.single_tag_trust_scale = 0.60;
  cam.detector.max_tag_range_m = 5.5;
  cam.detector.max_reproj_error_px = 2.25;
  cam.pipeline_stages = {PipelineStageSpec{
      .id = "apriltag",
      .kind = "apriltag",
      .enabled = true,
      .config = nlohmann::json{{"single_tag_trust_scale", 0.80},
                               {"max_tag_range_m", 6.5}},
  }};
  saved.cameras[cam.stable_key] = cam;

  std::string err;
  ASSERT_TRUE(SaveToFile(cfg_path, saved, &err)) << err;

  VisionConfig loaded;
  ASSERT_TRUE(LoadFromFile(cfg_path, &loaded, &err)) << err;
  ASSERT_EQ(loaded.cameras.count("cam-pose-trust"), 1u);
  const auto& lcam = loaded.cameras.at("cam-pose-trust");
  EXPECT_EQ(lcam.detector, cam.detector);
  EXPECT_EQ(lcam.pipeline_stages, cam.pipeline_stages);

  // EffectiveAprilTagDetectorSettings honors enabled apriltag stage overrides.
  const DetectorSettings eff = EffectiveAprilTagDetectorSettings(lcam);
  EXPECT_DOUBLE_EQ(eff.single_tag_trust_scale, 0.80);
  EXPECT_DOUBLE_EQ(eff.max_tag_range_m, 6.5);
  EXPECT_DOUBLE_EQ(eff.max_single_tag_ambiguity, 0.18);
  EXPECT_TRUE(eff.reject_single_tag_poses);

  // Disabled apriltag stage overrides are ignored; nested {"detector": ...}
  // patches on an enabled apriltag stage are also honored.
  std::vector<PipelineStageSpec> nested_stages = {
      PipelineStageSpec{
          .id = "at_enabled",
          .kind = "apriltag",
          .enabled = true,
          .config = nlohmann::json{{"detector", {{"single_tag_trust_scale", 0.55}}}},
      },
      PipelineStageSpec{
          .id = "at_disabled",
          .kind = "apriltag",
          .enabled = false,
          .config = nlohmann::json{{"single_tag_trust_scale", 0.95}},
      },
  };
  const DetectorSettings eff_nested =
      EffectiveAprilTagDetectorSettings(lcam.detector, nested_stages);
  EXPECT_DOUBLE_EQ(eff_nested.single_tag_trust_scale, 0.55);

  // Legacy config JSON lacking the 6 new detector fields loads with defaults.
  nlohmann::json legacy_j = ExportJson(saved);
  auto& legacy_det = legacy_j["cameras"]["cam-pose-trust"]["detector"];
  legacy_det.erase("max_single_tag_ambiguity");
  legacy_det.erase("high_ambiguity_warning_threshold");
  legacy_det.erase("reject_single_tag_poses");
  legacy_det.erase("single_tag_trust_scale");
  legacy_det.erase("max_tag_range_m");
  legacy_det.erase("max_reproj_error_px");
  VisionConfig legacy_loaded;
  ASSERT_TRUE(ImportJson(legacy_j, &legacy_loaded, &err)) << err;
  const auto& ldet = legacy_loaded.cameras.at("cam-pose-trust").detector;
  EXPECT_DOUBLE_EQ(ldet.max_single_tag_ambiguity, kDefaultMaxSingleTagAmbiguity);
  EXPECT_DOUBLE_EQ(ldet.high_ambiguity_warning_threshold,
                   kDefaultHighAmbiguityWarningThreshold);
  EXPECT_FALSE(ldet.reject_single_tag_poses);
  EXPECT_DOUBLE_EQ(ldet.single_tag_trust_scale, kDefaultSingleTagTrustScale);
  EXPECT_DOUBLE_EQ(ldet.max_tag_range_m, kDefaultMaxTagRangeM);
  EXPECT_DOUBLE_EQ(ldet.max_reproj_error_px, kDefaultMaxReprojErrorPx);

  // Out-of-range detector pose gate in JSON fails closed on ImportJson.
  nlohmann::json invalid_j = ExportJson(saved);
  invalid_j["cameras"]["cam-pose-trust"]["detector"]["max_tag_range_m"] = 99.0;
  VisionConfig rejected_cfg;
  EXPECT_FALSE(ImportJson(invalid_j, &rejected_cfg, &err));

  std::filesystem::remove_all(tmp_dir);
}

TEST(PoseTrustConfigTest,
     ConfigurablePoseGatesSingleTagRejectionAndZeroBackendRebuilds) {
  const auto demo = MakeDefaultDemoFieldLayout(0.1651);
  const FieldTag* tag2 = demo.FindTag(2);
  const FieldTag* tag3 = demo.FindTag(3);
  ASSERT_NE(tag2, nullptr);
  ASSERT_NE(tag3, nullptr);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      820.0, 820.0, 640.0, 360.0, 1280, 720);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.50, 0.0, -5.0, 0.0);
  const auto T_true = MakeFieldRobotPose(4.5, 4.1, 0.05, 0.0);

  auto project_tag = [&](const FieldTag& tag) {
    const auto T_cam_tag =
        (T_true.compose(ext.ToRobotFromCamera())).inverse().compose(
            tag.T_field_tag_at);
    const double h = 0.5 * tag.tag_size_m;
    const std::array<gpu_apriltags::Vec3, 4> obj_corners = {{
        {-h, h, 0.0},
        {h, h, 0.0},
        {h, -h, 0.0},
        {-h, -h, 0.0},
    }};
    std::array<std::array<double, 2>, 4> px{};
    for (size_t i = 0; i < 4; ++i) {
      const auto pr = cam.project(T_cam_tag.transform_point(obj_corners[i]));
      EXPECT_TRUE(pr.valid);
      px[i] = {pr.u, pr.v};
    }
    return px;
  };

  const auto tag2_clean = project_tag(*tag2);
  const auto tag3_clean = project_tag(*tag3);

  auto solve_delta = [&](double delta_px,
                         std::array<std::array<double, 2>, 4>* out_c) {
    *out_c = tag2_clean;
    (*out_c)[0][0] += delta_px;
    (*out_c)[2][1] -= delta_px;
    gpu_apriltags::TagObservation obs;
    obs.tag_id = 2;
    obs.tag_size_m = tag2->tag_size_m;
    obs.corners = *out_c;
    obs.set_isotropic_sigma(0.5);
    return gpu_apriltags::solve_single_tag(obs, cam);
  };

  std::array<std::array<double, 2>, 4> warn_corners{};
  double warn_amb = -1.0;
  std::array<std::array<double, 2>, 4> high_amb_corners{};
  double high_amb = -1.0;
  std::array<std::array<double, 2>, 4> reproj_corners{};
  double reproj_rms = -1.0;
  for (double d = 0.0; d <= 12.0; d += 0.05) {
    std::array<std::array<double, 2>, 4> c{};
    const auto s = solve_delta(d, &c);
    if (!s.valid) continue;
    if (warn_amb < 0.0 && s.ambiguity_ratio >= 0.17 &&
        s.ambiguity_ratio <= 0.23) {
      warn_amb = s.ambiguity_ratio;
      warn_corners = c;
    }
    if (high_amb < 0.0 && s.ambiguity_ratio >= 0.28 &&
        s.ambiguity_ratio <= 0.45) {
      high_amb = s.ambiguity_ratio;
      high_amb_corners = c;
    }
    if (reproj_rms < 0.0 && s.reproj_rms_px >= 1.2 && s.reproj_rms_px <= 3.0) {
      reproj_rms = s.reproj_rms_px;
      reproj_corners = c;
    }
  }
  ASSERT_GT(warn_amb, 0.15);
  ASSERT_GT(high_amb, 0.25);
  ASSERT_GT(reproj_rms, 1.0);

  struct CountingMockBackend final : public DetectorBackend {
    std::vector<std::pair<int32_t, std::array<std::array<double, 2>, 4>>> tags;
    std::atomic<int> update_settings_calls{0};
    std::string name() const override { return "counting-pose-gate-mock"; }
    bool is_gpu() const override { return false; }
    BackendDetectionOutput Detect(
        const uint8_t*, uint32_t, uint32_t, uint32_t,
        const gpu_apriltags::CameraModel&) override {
      BackendDetectionOutput out;
      for (const auto& [tid, corners] : tags) {
        TagDetection td;
        td.tag_id = tid;
        td.decision_margin = 60.0;
        td.corners_px = corners;
        td.center_px = {0.25 * (corners[0][0] + corners[1][0] + corners[2][0] +
                                corners[3][0]),
                        0.25 * (corners[0][1] + corners[1][1] + corners[2][1] +
                                corners[3][1])};
        out.tags.push_back(std::move(td));
      }
      return out;
    }
    void UpdateSettings(const DetectorSettings&) override {
      update_settings_calls.fetch_add(1, std::memory_order_relaxed);
    }
  };

  auto mock_backend = std::make_shared<CountingMockBackend>();
  PipelineConfig cfg;
  cfg.camera_model = cam;
  cfg.extrinsics = ext;
  cfg.layout = demo;
  cfg.detector.max_reproj_error_px = 10.0;
  VisionPipeline pipe(cfg, mock_backend);

  FrameMetadata meta;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  const Frame frame = Frame::Owned(meta, std::vector<uint8_t>(1280 * 720, 128));

  // Baseline single-tag clean frame.
  mock_backend->tags = {{2, tag2_clean}};
  const auto res_base = pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_base.success);
  ASSERT_TRUE(res_base.pose.valid);
  EXPECT_EQ(res_base.pose_trust, "single_tag_low_trust");
  const double tag2_range_m = res_base.tags[0].range_m;
  ASSERT_GT(tag2_range_m, 1.0);
  EXPECT_EQ(mock_backend->update_settings_calls.load(), 0);

  // 1. reject_single_tag_poses = true rejects clean & warn single-tag frames
  //    as "single_tag_rejected" with pose.valid == false, while passing 2+ tags.
  DetectorSettings det = cfg.detector;
  det.reject_single_tag_poses = true;
  pipe.UpdateDetectorSettings(det);

  const auto res_rej_clean = pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_rej_clean.success);
  EXPECT_FALSE(res_rej_clean.pose.valid);
  EXPECT_TRUE(res_rej_clean.is_single_tag);
  EXPECT_EQ(res_rej_clean.pose_trust, "single_tag_rejected");
  EXPECT_FALSE(res_rej_clean.high_ambiguity_warning);
  EXPECT_EQ(res_rej_clean.ToJson().at("pose_trust"), "single_tag_rejected");

  mock_backend->tags = {{2, warn_corners}};
  const auto res_rej_warn = pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_rej_warn.success);
  EXPECT_FALSE(res_rej_warn.pose.valid);
  EXPECT_TRUE(res_rej_warn.is_single_tag);
  EXPECT_EQ(res_rej_warn.pose_trust, "single_tag_rejected");
  EXPECT_TRUE(res_rej_warn.high_ambiguity_warning);

  mock_backend->tags = {{2, tag2_clean}, {3, tag3_clean}};
  const auto res_multi = pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_multi.success);
  EXPECT_TRUE(res_multi.pose.valid);
  EXPECT_FALSE(res_multi.is_single_tag);
  EXPECT_EQ(res_multi.pose_trust, "multi_tag");

  // 2. Raising max_single_tag_ambiguity accepts a tag above default 0.25.
  det.reject_single_tag_poses = false;
  det.max_single_tag_ambiguity = 0.60;
  det.high_ambiguity_warning_threshold = 0.50;
  pipe.UpdateDetectorSettings(det);
  mock_backend->tags = {{2, high_amb_corners}};
  const auto res_raised_amb = pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_raised_amb.success);
  EXPECT_TRUE(res_raised_amb.pose.valid);
  EXPECT_EQ(res_raised_amb.pose_trust, "single_tag_low_trust");
  EXPECT_FALSE(res_raised_amb.high_ambiguity_warning);

  // Lowering max_single_tag_ambiguity below warning threshold clamps warning
  // threshold at runtime without error and rejects warn_corners as ambiguous.
  det.max_single_tag_ambiguity = 0.12;
  det.high_ambiguity_warning_threshold = 0.40;
  pipe.UpdateDetectorSettings(det);
  mock_backend->tags = {{2, warn_corners}};
  const auto res_lowered_amb = pipe.ProcessFrame(frame);
  EXPECT_FALSE(res_lowered_amb.pose.valid);
  EXPECT_EQ(res_lowered_amb.pose_trust, "high_ambiguity");

  // 3. Custom max_tag_range_m rejects tags beyond the configured limit.
  det.max_single_tag_ambiguity = kDefaultMaxSingleTagAmbiguity;
  det.high_ambiguity_warning_threshold = kDefaultHighAmbiguityWarningThreshold;
  det.max_tag_range_m = std::max(kMinMaxTagRangeM, tag2_range_m - 0.5);
  pipe.UpdateDetectorSettings(det);
  mock_backend->tags = {{2, tag2_clean}};
  const auto res_range_rej = pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_range_rej.success);
  EXPECT_FALSE(res_range_rej.pose.valid);
  ASSERT_EQ(res_range_rej.tags.size(), 1u);
  EXPECT_EQ(res_range_rej.tags[0].reject_reason, "range");

  // 4. Custom max_reproj_error_px rejects noisy corners above limit.
  det.max_tag_range_m = kDefaultMaxTagRangeM;
  det.max_reproj_error_px = 0.6;
  pipe.UpdateDetectorSettings(det);
  mock_backend->tags = {{2, reproj_corners}};
  const auto res_reproj_rej = pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_reproj_rej.success);
  EXPECT_FALSE(res_reproj_rej.pose.valid);
  ASSERT_EQ(res_reproj_rej.tags.size(), 1u);
  EXPECT_EQ(res_reproj_rej.tags[0].reject_reason, "reprojection");

  // 5. All 6 pose-gate changes above triggered ZERO backend UpdateSettings()!
  det.single_tag_trust_scale = 0.75;
  pipe.UpdateDetectorSettings(det);
  (void)pipe.ProcessFrame(frame);
  EXPECT_EQ(mock_backend->update_settings_calls.load(), 0);

  // Changing an actual engine setting DOES invoke UpdateSettings() once.
  det.min_decision_margin = 35.0;
  pipe.UpdateDetectorSettings(det);
  (void)pipe.ProcessFrame(frame);
  EXPECT_EQ(mock_backend->update_settings_calls.load(), 1);

  // 6. Per-stage apriltag config overrides base detector settings.
  det.reject_single_tag_poses = false;
  det.max_tag_range_m = kDefaultMaxTagRangeM;
  det.max_reproj_error_px = 10.0;
  pipe.UpdateDetectorSettings(det);
  std::string stage_err;
  ASSERT_TRUE(pipe.ConfigureStagesFromSpecs(
      {PipelineStageSpec{
          .id = "apriltag",
          .kind = "apriltag",
          .enabled = true,
          .config = nlohmann::json{{"reject_single_tag_poses", true},
                                   {"max_reproj_error_px", 10.0}},
      }},
      &stage_err))
      << stage_err;
  mock_backend->tags = {{2, tag2_clean}};
  const auto res_stage_override = pipe.ProcessFrame(frame);
  EXPECT_FALSE(res_stage_override.pose.valid);
  EXPECT_EQ(res_stage_override.pose_trust, "single_tag_rejected");

  // Explicit stage override back to default max_tag_range_m (8.0) overrides a
  // legacy non-default PipelineConfig::max_tag_range_m.
  PipelineConfig legacy_cfg = cfg;
  legacy_cfg.max_tag_range_m = 0.8;
  legacy_cfg.pipeline_stages = {PipelineStageSpec{
      .id = "apriltag",
      .kind = "apriltag",
      .enabled = true,
      .config = nlohmann::json{{"max_tag_range_m", kDefaultMaxTagRangeM}},
  }};
  VisionPipeline legacy_stage_pipe(legacy_cfg, mock_backend);
  const auto res_stage_default_wins = legacy_stage_pipe.ProcessFrame(frame);
  ASSERT_TRUE(res_stage_default_wins.success);
  EXPECT_TRUE(res_stage_default_wins.pose.valid);
  EXPECT_EQ(res_stage_default_wins.pose_trust, "single_tag_low_trust");

  // 7. Real CPU pipeline: changing all 6 pose-gating fields triggers ZERO
  //    AprilTag backend rebuilds (AprilTagBackendBuildCountForTesting delta 0).
  PipelineConfig real_cfg;
  real_cfg.detector.backend = "cpu";
  real_cfg.camera_model = cam;
  real_cfg.extrinsics = ext;
  real_cfg.layout = demo;
  VisionPipeline real_pipe(real_cfg);
  const uint64_t builds_before = AprilTagBackendBuildCountForTesting();
  DetectorSettings real_det = real_cfg.detector;
  real_det.max_single_tag_ambiguity = 0.12;
  real_det.high_ambiguity_warning_threshold = 0.08;
  real_det.reject_single_tag_poses = true;
  real_det.single_tag_trust_scale = 0.85;
  real_det.max_tag_range_m = 4.5;
  real_det.max_reproj_error_px = 2.0;
  real_pipe.UpdateDetectorSettings(real_det);
  const auto real_res = real_pipe.ProcessFrame(frame);
  EXPECT_TRUE(real_res.success);
  EXPECT_EQ(AprilTagBackendBuildCountForTesting() - builds_before, 0u);
}

TEST(CameraHardwareFingerprintTest, ExtractsMacOsUsbVidPidAndFailsClosed) {
  // Real macOS AVFoundation UVC uniqueIDs ("0x" + 1..8 location hex + 8 VID/PID hex).
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId("0x21240000af12076"),
            "usb:0af1:2076");
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId("0x1100000edc2076"),
            "usb:0edc:2076");
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId("0x21210000edc2076"),
            "usb:0edc:2076");
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId("0X142000000C456366"),
            "usb:0c45:6366");
  // Minimum valid length: 1 location hex digit + 8 VID/PID hex digits = 9.
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId("0x10c456366"), "usb:0c45:6366");

  // Fail closed on FaceTime UUIDs, malformed hex, bad lengths, and zero VID/PID.
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId(
                "1F06D5FF-1234-5678-9ABC-DEF012345678"),
            "");
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId(""), "");
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId("0x"), "");
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId("0x0c456366"), "");
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId("0x1234567890c456366"), "");
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId("21240000af12076"), "");
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId("0x21240000af1207g"), "");
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId("0x212400000002076"), "");
  EXPECT_EQ(ExtractMacOsUsbVidPidFromUniqueId("0x21240000af10000"), "");
}

TEST(CameraRebindAndClassificationTest,
     EffectiveHardwareIdAndConfiguredClassification) {
  // Legacy entry without saved hardware_id derives VID:PID from stable_key.
  CameraConfigEntry legacy_right;
  legacy_right.stable_key = "0x21240000af12076";
  EXPECT_EQ(EffectiveCameraHardwareId(legacy_right), "usb:0af1:2076");
  EXPECT_FALSE(IsCameraEntryConfigured(legacy_right));

  // Explicit hardware_id takes precedence over stable_key derivation.
  CameraConfigEntry explicit_hw = legacy_right;
  explicit_hw.hardware_id = "usb:1234:5678";
  EXPECT_EQ(EffectiveCameraHardwareId(explicit_hw), "usb:1234:5678");

  // Non-USB key without explicit hardware_id returns empty.
  CameraConfigEntry facetime;
  facetime.stable_key = "1F06D5FF-1234-5678-9ABC-DEF012345678";
  EXPECT_EQ(EffectiveCameraHardwareId(facetime), "");

  // Configured iff valid extrinsics, >= 1 calibration, or raw_invalid_extrinsics.
  CameraConfigEntry with_ext;
  with_ext.stable_key = "cam-ext";
  with_ext.extrinsics = CameraExtrinsics{0.2, 0.1, 0.4, 0.0, 0.0, 0.0};
  EXPECT_TRUE(IsCameraEntryConfigured(with_ext));

  CameraConfigEntry with_cal;
  with_cal.stable_key = "cam-cal";
  CalibrationRecord rec;
  rec.camera_model =
      gpu_apriltags::CameraModel::make_pinhole(800.0, 800.0, 640.0, 360.0, 1280, 720);
  rec.reproj_error_px = 0.22;
  rec.quality_label = "Good";
  with_cal.calibrations["1280x720"] = rec;
  EXPECT_TRUE(IsCameraEntryConfigured(with_cal));

  CameraConfigEntry with_raw_invalid_ext;
  with_raw_invalid_ext.stable_key = "cam-bad-ext";
  with_raw_invalid_ext.raw_invalid_extrinsics = nlohmann::json{{"x_m", "bad"}};
  EXPECT_TRUE(IsCameraEntryConfigured(with_raw_invalid_ext));
}

TEST(CameraRebindAndClassificationTest,
     FindUniqueRebindCandidateEnforcesStrictOneToOne) {
  const std::vector<RebindCandidateDevice> live_unique = {
      {"0x21240000af12076", "usb:0af1:2076"},
      {"0x21210000edc2076", "usb:0edc:2076"},
  };
  const std::vector<RebindCandidateDevice> matched_other = {
      {"0x21210000edc2076", "usb:0edc:2076"},
  };
  const std::vector<RebindCandidateDevice> offline_unique = {
      {"0x21140000af12076", "usb:0af1:2076"},
  };

  // Unique 1-to-1 USB port move succeeds.
  const auto match = FindUniqueRebindCandidate(
      "usb:0af1:2076", live_unique, matched_other, offline_unique);
  ASSERT_TRUE(match.has_value());
  EXPECT_EQ(*match, "0x21140000af12076");

  // Empty hardware_id fails closed.
  EXPECT_FALSE(
      FindUniqueRebindCandidate("", live_unique, matched_other, offline_unique)
          .has_value());

  // 2 identical live cameras (same VID:PID) fail closed.
  const std::vector<RebindCandidateDevice> live_dup = {
      {"0x21240000c456366", "usb:0c45:6366"},
      {"0x21250000c456366", "usb:0c45:6366"},
  };
  const std::vector<RebindCandidateDevice> offline_ov = {
      {"0x21140000c456366", "usb:0c45:6366"},
  };
  EXPECT_FALSE(
      FindUniqueRebindCandidate("usb:0c45:6366", live_dup, {}, offline_ov)
          .has_value());

  // 0 live cameras with incoming_hardware_id fails closed.
  EXPECT_FALSE(
      FindUniqueRebindCandidate("usb:9999:8888", live_unique, {}, offline_ov)
          .has_value());

  // Already-matched live slot with same hardware_id fails closed.
  const std::vector<RebindCandidateDevice> live_single_ov = {
      {"0x21240000c456366", "usb:0c45:6366"},
  };
  const std::vector<RebindCandidateDevice> matched_same_ov = {
      {"0x21200000c456366", "usb:0c45:6366"},
  };
  EXPECT_FALSE(FindUniqueRebindCandidate("usb:0c45:6366", live_single_ov,
                                         matched_same_ov, offline_ov)
                   .has_value());

  // 2 offline saved entries sharing same VID:PID (Left & Right identical cameras)
  // fail closed so Left/Right can NEVER swap.
  const std::vector<RebindCandidateDevice> offline_dup_ov = {
      {"0x21110000c456366", "usb:0c45:6366"},
      {"0x21120000c456366", "usb:0c45:6366"},
  };
  EXPECT_FALSE(FindUniqueRebindCandidate("usb:0c45:6366", live_single_ov, {},
                                         offline_dup_ov)
                   .has_value());

  // 0 offline entries matching fails closed.
  EXPECT_FALSE(
      FindUniqueRebindCandidate("usb:0af1:2076", live_unique, matched_other, {})
          .has_value());

  // Corrupt offline entry with empty stable_key fails closed.
  const std::vector<RebindCandidateDevice> offline_empty_key = {
      {"", "usb:0af1:2076"},
  };
  EXPECT_FALSE(FindUniqueRebindCandidate("usb:0af1:2076", live_unique,
                                         matched_other, offline_empty_key)
                   .has_value());
}

TEST(CameraRebindAndClassificationTest,
     HardwareIdJsonRoundTripAndLegacyCompatibility) {
  VisionConfig cfg;
  CameraConfigEntry cam;
  cam.stable_key = "0x21240000af12076";
  cam.name = "Front_Right";
  cam.usb_port = "macOS-USB-0x21240000";
  cam.hardware_id = "usb:0af1:2076";
  cam.extrinsics = CameraExtrinsics{0.25, -0.18, 0.35, 0.0, 0.0, 0.0};
  cfg.cameras[cam.stable_key] = cam;

  const nlohmann::json j = ExportJson(cfg);
  ASSERT_TRUE(j["cameras"][cam.stable_key].contains("hardware_id"));
  EXPECT_EQ(j["cameras"][cam.stable_key]["hardware_id"], "usb:0af1:2076");

  VisionConfig imported;
  std::string err;
  ASSERT_TRUE(ImportJson(j, &imported, &err)) << err;
  ASSERT_EQ(imported.cameras.count(cam.stable_key), 1u);
  EXPECT_EQ(imported.cameras[cam.stable_key].hardware_id, "usb:0af1:2076");

  // Legacy JSON without hardware_id parses cleanly and derives VID:PID.
  nlohmann::json legacy_cam_json = cam.ToJson();
  legacy_cam_json.erase("hardware_id");
  CameraConfigEntry legacy_parsed;
  ASSERT_TRUE(CameraConfigEntryFromJson(legacy_cam_json, &legacy_parsed, &err))
      << err;
  EXPECT_EQ(legacy_parsed.hardware_id, "");
  EXPECT_EQ(EffectiveCameraHardwareId(legacy_parsed), "usb:0af1:2076");

  // Non-string hardware_id fails strict parse.
  nlohmann::json bad_hw_json = cam.ToJson();
  bad_hw_json["hardware_id"] = 12345;
  CameraConfigEntry bad_parsed;
  EXPECT_FALSE(CameraConfigEntryFromJson(bad_hw_json, &bad_parsed, &err));

  // Disk round-trip and lenient warning load for bad hardware_id type.
  const auto tmp_dir = UniqueTestTempDir("theia_hw_id_test");
  std::error_code ec;
  std::filesystem::create_directories(tmp_dir, ec);
  const auto cfg_path = tmp_dir / "vision_config.json";
  ASSERT_TRUE(SaveToFile(cfg_path, cfg, &err)) << err;

  VisionConfig loaded;
  std::vector<std::string> warnings;
  ASSERT_TRUE(LoadFromFileWithWarnings(cfg_path, &loaded, &warnings, &err))
      << err;
  EXPECT_TRUE(warnings.empty());
  ASSERT_EQ(loaded.cameras.count(cam.stable_key), 1u);
  EXPECT_EQ(loaded.cameras[cam.stable_key].hardware_id, "usb:0af1:2076");

  // Write JSON with non-string hardware_id -> lenient loader warns and resets.
  nlohmann::json bad_doc = j;
  bad_doc["cameras"][cam.stable_key]["hardware_id"] = 42;
  {
    std::ofstream ofs(cfg_path, std::ios::binary | std::ios::trunc);
    ofs << bad_doc.dump(2);
  }
  VisionConfig lenient_loaded;
  warnings.clear();
  ASSERT_TRUE(
      LoadFromFileWithWarnings(cfg_path, &lenient_loaded, &warnings, &err))
      << err;
  EXPECT_FALSE(warnings.empty());
  EXPECT_EQ(lenient_loaded.cameras[cam.stable_key].hardware_id, "");
  EXPECT_EQ(EffectiveCameraHardwareId(lenient_loaded.cameras[cam.stable_key]),
            "usb:0af1:2076");
  std::filesystem::remove_all(tmp_dir, ec);
}

TEST(CoreMlCacheDirectoryTest, ResolvesPriorityAndFallsBackWhenUnwritable) {
  const auto tmp_dir = UniqueTestTempDir("theia_coreml_cache_dir_test");
  std::error_code ec;
  std::filesystem::remove_all(tmp_dir, ec);
  std::filesystem::create_directories(tmp_dir, ec);

  const auto override_dir = tmp_dir / "custom_override" / "coreml";
  const auto home_dir = tmp_dir / "fake_home";
  const auto fallback_dir = tmp_dir / "fallback_tmp";

  // 1. Explicit THEIA_COREML_CACHE_DIR wins over HOME and auto-creates directory.
  const auto got_override = ResolveCoreMlCacheDirectory(
      override_dir.string(), home_dir.string(), fallback_dir.string());
  EXPECT_EQ(got_override, override_dir);
  EXPECT_TRUE(std::filesystem::is_directory(override_dir, ec));

  // 2. Empty override falls through to $HOME/.cache/frc-vision/coreml.
  const auto got_home = ResolveCoreMlCacheDirectory(
      "", home_dir.string(), fallback_dir.string());
  EXPECT_EQ(got_home, home_dir / ".cache" / "frc-vision" / "coreml");
  EXPECT_TRUE(std::filesystem::is_directory(got_home, ec));

  // 3. Empty override and empty HOME uses fallback directory.
  const auto got_fallback =
      ResolveCoreMlCacheDirectory("", "", fallback_dir.string());
  EXPECT_EQ(got_fallback, fallback_dir);
  EXPECT_TRUE(std::filesystem::is_directory(fallback_dir, ec));

  // 4. Unwritable override (regular file path) gracefully falls back.
  const auto blocking_file = tmp_dir / "not_a_dir";
  {
    std::ofstream ofs(blocking_file);
    ofs << "occupied";
  }
  const auto got_unwritable = ResolveCoreMlCacheDirectory(
      blocking_file.string(), home_dir.string(), fallback_dir.string());
  EXPECT_EQ(got_unwritable, fallback_dir);

  std::filesystem::remove_all(tmp_dir, ec);
}

TEST(PhotometricInteriorDefaultAndCalibrationGateTest,
     DefaultsTrueAndGatesOnResolutionCalibrationWithoutRedundantUpdates) {
  // Default DetectorSettings enables Stage 6.5 photometric interior refinement.
  DetectorSettings default_det;
  EXPECT_TRUE(default_det.refine_photometric_interior);

  class SpyBackend final : public DetectorBackend {
   public:
    std::string name() const override { return "spy-metal"; }
    bool is_gpu() const override { return true; }
    void UpdateSettings(const DetectorSettings& s) override {
      update_calls.fetch_add(1, std::memory_order_relaxed);
      last_photometric.store(s.refine_photometric_interior,
                             std::memory_order_release);
    }
    BackendDetectionOutput Detect(const uint8_t*, uint32_t, uint32_t, uint32_t,
                                  const gpu_apriltags::CameraModel&) override {
      return {};
    }
    std::atomic<int> update_calls{0};
    std::atomic<bool> last_photometric{true};
  };

  auto spy = std::make_shared<SpyBackend>();
  PipelineConfig cfg;
  cfg.calibrated = false;
  cfg.camera_model = gpu_apriltags::CameraModel::make_pinhole(
      500.0, 500.0, 160.0, 120.0, 320, 240);
  cfg.extrinsics = CameraExtrinsics{0.0, 0.0, 0.3, 0.0, 0.0, 0.0};
  cfg.layout = MakeDefaultDemoFieldLayout();

  VisionPipeline pipe(cfg, spy);

  FrameMetadata meta;
  meta.width = 320;
  meta.height = 240;
  meta.stride = 320;
  meta.format = PixelFormat::kGray8;
  meta.capture_time_ns = 1'000'000'000LL;
  Frame frame = Frame::Owned(meta, std::vector<uint8_t>(320u * 240u, 128u));

  // Uncalibrated: Stage 6.5 is gated OFF at backend while stored setting stays true.
  (void)pipe.ProcessFrame(frame);
  EXPECT_FALSE(spy->last_photometric.load(std::memory_order_acquire));
  EXPECT_EQ(spy->update_calls.load(std::memory_order_relaxed), 1);
  EXPECT_TRUE(pipe.GetConfigSnapshot().detector.refine_photometric_interior);

  // Subsequent uncalibrated frames must NOT trigger redundant UpdateSettings().
  (void)pipe.ProcessFrame(frame);
  EXPECT_EQ(spy->update_calls.load(std::memory_order_relaxed), 1);

  // Calibrated: Stage 6.5 turns ON at backend once and stays stable.
  pipe.UpdateCalibration(cfg.camera_model, /*calibrated=*/true);
  (void)pipe.ProcessFrame(frame);
  EXPECT_TRUE(spy->last_photometric.load(std::memory_order_acquire));
  EXPECT_EQ(spy->update_calls.load(std::memory_order_relaxed), 2);
  (void)pipe.ProcessFrame(frame);
  EXPECT_EQ(spy->update_calls.load(std::memory_order_relaxed), 2);

  // Explicit user opt-out stays false even when calibrated.
  DetectorSettings opt_out = pipe.GetConfigSnapshot().detector;
  opt_out.refine_photometric_interior = false;
  pipe.UpdateDetectorSettings(opt_out);
  (void)pipe.ProcessFrame(frame);
  EXPECT_FALSE(spy->last_photometric.load(std::memory_order_acquire));
  EXPECT_EQ(spy->update_calls.load(std::memory_order_relaxed), 3);
}

TEST(SystemHealthJsonTest, SerializesFiniteProcessCpuPctAndLoadAvg1m) {
  SystemHealth h;
  h.os_uptime_s = 1234.5;
  h.process_uptime_s = 45.2;
  h.cpu_pct = 24.5;
  h.process_cpu_pct = 18.75;
  h.load_avg_1m = 1.42;
  h.memory_mb = 96.0;
  const nlohmann::json j = h.ToJson();
  ASSERT_TRUE(j.contains("process_cpu_pct"));
  ASSERT_TRUE(j.contains("load_avg_1m"));
  EXPECT_DOUBLE_EQ(j.at("process_cpu_pct").get<double>(), 18.75);
  EXPECT_DOUBLE_EQ(j.at("load_avg_1m").get<double>(), 1.42);

  // Non-finite inputs fail safe to 0.0 in serialized JSON.
  SystemHealth bad = h;
  bad.process_cpu_pct = std::numeric_limits<double>::quiet_NaN();
  bad.load_avg_1m = std::numeric_limits<double>::infinity();
  const nlohmann::json j_bad = bad.ToJson();
  EXPECT_DOUBLE_EQ(j_bad.at("process_cpu_pct").get<double>(), 0.0);
  EXPECT_DOUBLE_EQ(j_bad.at("load_avg_1m").get<double>(), 0.0);

  // Rapid back-to-back Sample() calls must retain the last non-zero
  // process_cpu_pct instead of resetting getrusage() ticks and flashing 0.0%.
  SystemHealthMonitor monitor;
  volatile double burn = 0.0;
  const auto burn_start = std::chrono::steady_clock::now();
  while (std::chrono::steady_clock::now() - burn_start <
         std::chrono::milliseconds(30)) {
    for (int i = 0; i < 10000; ++i) {
      burn += std::sin(static_cast<double>(i));
    }
  }
  (void)burn;
  const SystemHealth s1 = monitor.Sample();
  EXPECT_GT(s1.process_cpu_pct, 0.0);
  for (int i = 0; i < 5; ++i) {
    const SystemHealth rapid = monitor.Sample();
    EXPECT_GT(rapid.process_cpu_pct, 0.0);
    EXPECT_DOUBLE_EQ(rapid.process_cpu_pct, s1.process_cpu_pct);
  }
}

TEST(BlurCappedExposureTest,
     PersistenceValidationLumaFormatsControlLawAndRunnerIntegration) {
  // 1. Persistence JSON round-trip & fail-closed validation.
  CameraControls ctrl;
  ctrl.exposure_ms = 2.0;
  ctrl.gain = 5.0;
  ctrl.auto_exposure = true;
  ctrl.auto_gain = true;
  ctrl.blur_capped_ae = true;
  ctrl.max_auto_exposure_ms = 3.2;

  CameraControls parsed;
  std::string err;
  ASSERT_TRUE(CameraControlsFromJson(CameraControlsToJson(ctrl), &parsed, &err))
      << err;
  EXPECT_TRUE(parsed.blur_capped_ae);
  EXPECT_DOUBLE_EQ(parsed.max_auto_exposure_ms, 3.2);
  // Enabling blur_capped_ae forces hardware auto_exposure/auto_gain OFF.
  EXPECT_FALSE(parsed.auto_exposure);
  EXPECT_FALSE(parsed.auto_gain);

  // Enabling blur_capped_ae or lowering max_auto_exposure_ms immediately clamps
  // exposure_ms into [kMinBlurCappedMaxExposureMs, max_auto_exposure_ms].
  CameraControls over_cap;
  over_cap.exposure_ms = 5.0;
  ASSERT_TRUE(CameraControlsFromJson(
      nlohmann::json{{"blur_capped_ae", true}, {"max_auto_exposure_ms", 3.2}},
      &over_cap, &err))
      << err;
  EXPECT_TRUE(over_cap.blur_capped_ae);
  EXPECT_FALSE(over_cap.auto_exposure);
  EXPECT_FALSE(over_cap.auto_gain);
  EXPECT_DOUBLE_EQ(over_cap.exposure_ms, 3.2);

  CameraControls under_floor;
  under_floor.exposure_ms = 0.05;
  ASSERT_TRUE(CameraControlsFromJson(
      nlohmann::json{{"blur_capped_ae", true}, {"max_auto_exposure_ms", 2.5}},
      &under_floor, &err))
      << err;
  EXPECT_DOUBLE_EQ(under_floor.exposure_ms, kMinBlurCappedMaxExposureMs);

  // Legacy JSON omitting blur_capped_ae / max_auto_exposure_ms uses defaults.
  CameraControls legacy;
  ASSERT_TRUE(CameraControlsFromJson(
      nlohmann::json{{"exposure_ms", 4.0},
                     {"gain", 0.0},
                     {"auto_exposure", false},
                     {"auto_gain", true}},
      &legacy, &err))
      << err;
  EXPECT_FALSE(legacy.blur_capped_ae);
  EXPECT_DOUBLE_EQ(legacy.max_auto_exposure_ms, kDefaultBlurCappedMaxExposureMs);

  // Out-of-range / non-bool inputs fail closed.
  CameraControls reject;
  EXPECT_FALSE(CameraControlsFromJson(
      nlohmann::json{{"max_auto_exposure_ms", 0.1}}, &reject, &err));
  EXPECT_FALSE(CameraControlsFromJson(
      nlohmann::json{{"max_auto_exposure_ms", 25.0}}, &reject, &err));
  EXPECT_FALSE(CameraControlsFromJson(
      nlohmann::json{{"blur_capped_ae", "yes"}}, &reject, &err));

  // 2. MeasureFrameLuma across Gray8, Bgra8, Rgb8, Bgr8, Yuyv + tag ROI bias.
  auto make_solid = [](PixelFormat fmt, uint8_t r, uint8_t g, uint8_t b) {
    FrameMetadata m;
    m.width = 64;
    m.height = 48;
    m.format = fmt;
    m.stride = m.width * static_cast<uint32_t>(BytesPerPixel(fmt));
    std::vector<uint8_t> buf(static_cast<size_t>(m.stride) * m.height, 0u);
    for (uint32_t y = 0; y < m.height; ++y) {
      uint8_t* row = buf.data() + static_cast<size_t>(y) * m.stride;
      for (uint32_t x = 0; x < m.width; ++x) {
        if (fmt == PixelFormat::kGray8) {
          row[x] = RgbToLumaBt601(r, g, b);
        } else if (fmt == PixelFormat::kYuyv) {
          row[x * 2 + 0] = RgbToLumaBt601(r, g, b);
          row[x * 2 + 1] = 128u;
        } else if (fmt == PixelFormat::kRgb8) {
          row[x * 3 + 0] = r;
          row[x * 3 + 1] = g;
          row[x * 3 + 2] = b;
        } else if (fmt == PixelFormat::kBgr8) {
          row[x * 3 + 0] = b;
          row[x * 3 + 1] = g;
          row[x * 3 + 2] = r;
        } else if (fmt == PixelFormat::kBgra8) {
          row[x * 4 + 0] = b;
          row[x * 4 + 1] = g;
          row[x * 4 + 2] = r;
          row[x * 4 + 3] = 255u;
        }
      }
    }
    return Frame::Owned(m, std::move(buf));
  };
  const double expected_y = static_cast<double>(RgbToLumaBt601(200u, 100u, 50u));
  for (PixelFormat fmt : {PixelFormat::kGray8, PixelFormat::kYuyv,
                          PixelFormat::kRgb8, PixelFormat::kBgr8,
                          PixelFormat::kBgra8}) {
    const Frame f = make_solid(fmt, 200u, 100u, 50u);
    EXPECT_NEAR(MeasureFrameLuma(f), expected_y, 1.0);
  }

  // Tag ROI priority: bright frame (220) with dark tag quad (30) -> measures ~30.
  {
    FrameMetadata m;
    m.width = 160;
    m.height = 120;
    m.stride = 160;
    m.format = PixelFormat::kGray8;
    std::vector<uint8_t> pix(160u * 120u, 220u);
    for (uint32_t y = 40; y < 80; ++y) {
      for (uint32_t x = 60; x < 100; ++x) {
        pix[y * 160u + x] = 30u;
      }
    }
    const Frame f = Frame::Owned(m, std::move(pix));
    TagDetection td;
    td.corners_px = {{{60.0, 80.0}, {100.0, 80.0}, {100.0, 40.0}, {60.0, 40.0}}};
    std::vector<TagDetection> tags = {td};
    EXPECT_NEAR(MeasureFrameLuma(f, &tags), 30.0, 2.0);
  }

  // 3. Control law: dark -> exposure ceiling -> gain ramp -> bright -> gain drop -> exposure drop.
  BlurCappedExposureController ae;
  ControlCapabilities caps;
  caps.manual_exposure_supported = true;
  caps.manual_gain_supported = true;
  caps.min_exposure_ms = 0.2;
  caps.max_exposure_ms = 50.0;
  caps.min_gain = 0.0;
  caps.max_gain = 100.0;

  const Frame dark_frame = make_solid(PixelFormat::kGray8, 25u, 25u, 25u);
  const Frame mid_frame = make_solid(PixelFormat::kGray8, 128u, 128u, 128u);
  const Frame bright_frame = make_solid(PixelFormat::kGray8, 240u, 240u, 240u);

  CameraControls state;
  state.blur_capped_ae = true;
  state.max_auto_exposure_ms = 2.5;
  state.auto_exposure = false;
  state.auto_gain = false;
  state.exposure_ms = 0.8;
  state.gain = 0.0;

  int64_t t_ns = 1'000'000'000LL;
  // Unsupported manual exposure guard -> skips cleanly.
  ControlCapabilities unsupported = caps;
  unsupported.manual_exposure_supported = false;
  EXPECT_FALSE(ae.Step(dark_frame, state, unsupported, t_ns).has_value());

  // First dark tick raises exposure while keeping gain at 0.
  auto step1 = ae.Step(dark_frame, state, caps, t_ns);
  ASSERT_TRUE(step1.has_value());
  EXPECT_GT(step1->exposure_ms, state.exposure_ms);
  EXPECT_LE(step1->exposure_ms, 2.5);
  EXPECT_DOUBLE_EQ(step1->gain, 0.0);
  state = *step1;

  // Rate limit: 100 ms later (< 250 ms) returns nullopt.
  EXPECT_FALSE(
      ae.Step(dark_frame, state, caps, t_ns + 100LL * kNsPerMs).has_value());

  // Continue stepping dark frames: exposure hits 2.5 ms ceiling and NEVER exceeds it,
  // then gain ramps up toward 100.
  bool saw_gain_ramp = false;
  for (int i = 1; i <= 15; ++i) {
    t_ns += kBlurCappedUpdateIntervalNs;
    auto nxt = ae.Step(dark_frame, state, caps, t_ns);
    if (nxt.has_value()) {
      EXPECT_LE(nxt->exposure_ms, 2.5 + 1e-9);
      if (nxt->gain > state.gain) {
        EXPECT_NEAR(nxt->exposure_ms, 2.5, 0.11);
        saw_gain_ramp = true;
      }
      state = *nxt;
    }
  }
  EXPECT_NEAR(state.exposure_ms, 2.5, 0.05);
  EXPECT_TRUE(saw_gain_ramp);
  EXPECT_GT(state.gain, 30.0);

  // Mid luma inside deadband -> no update.
  t_ns += kBlurCappedUpdateIntervalNs;
  EXPECT_FALSE(ae.Step(mid_frame, state, caps, t_ns).has_value());

  // Bright frames: lower gain FIRST while holding exposure at 2.5 ms, then reduce exposure.
  double prev_gain = state.gain;
  bool saw_gain_drop_before_exp = false;
  bool saw_exp_drop_after_gain_zero = false;
  for (int i = 1; i <= 25; ++i) {
    t_ns += kBlurCappedUpdateIntervalNs;
    auto nxt = ae.Step(bright_frame, state, caps, t_ns);
    if (nxt.has_value()) {
      if (nxt->gain < prev_gain && prev_gain > 1.0) {
        EXPECT_NEAR(nxt->exposure_ms, 2.5, 0.05);
        saw_gain_drop_before_exp = true;
      }
      if (nxt->exposure_ms < state.exposure_ms) {
        EXPECT_NEAR(nxt->gain, 0.0, 0.51);
        saw_exp_drop_after_gain_zero = true;
      }
      prev_gain = nxt->gain;
      state = *nxt;
    }
  }
  EXPECT_TRUE(saw_gain_drop_before_exp);
  EXPECT_TRUE(saw_exp_drop_after_gain_zero);
  EXPECT_DOUBLE_EQ(state.gain, 0.0);
  EXPECT_LT(state.exposure_ms, 2.5);
  EXPECT_GE(state.exposure_ms, 0.2);

  // 4. CameraRunner integration: dark frames drive source SetControls() under ceiling.
  CameraSourceConfig scfg;
  scfg.camera_id = 1;
  scfg.name = "blur_ae_cam";
  scfg.width = 160;
  scfg.height = 120;
  scfg.fps = 30.0;
  scfg.controls.blur_capped_ae = true;
  scfg.controls.max_auto_exposure_ms = 2.0;
  scfg.controls.exposure_ms = 5.0;  // Initially above 2.0 ms ceiling!
  scfg.controls.auto_exposure = false;
  scfg.controls.auto_gain = false;
  SyntheticCameraSource::Options sopts;
  sopts.source = scfg;
  sopts.layout = MakeDefaultDemoFieldLayout();
  auto synth = std::make_unique<SyntheticCameraSource>(std::move(sopts));
  synth->Start();

  CameraRunner::Config rcfg;
  rcfg.pipeline_config.detector.backend = "cpu";
  rcfg.pipeline_config.layout = MakeDefaultDemoFieldLayout();
  rcfg.initial_source = std::move(synth);
  CameraRunner runner(std::move(rcfg));

  FrameMetadata fm;
  fm.width = 160;
  fm.height = 120;
  fm.stride = 160;
  fm.format = PixelFormat::kGray8;
  fm.capture_time_ns = 10'000'000'000LL;
  Frame dark_runner_frame =
      Frame::Owned(fm, std::vector<uint8_t>(160u * 120u, 20u));
  runner.PublishFrame(dark_runner_frame);
  ASSERT_TRUE(runner.ProcessPendingFrame(10'000'000'000LL));

  const CameraControls after_first =
      runner.WithSource([](CameraSource* s) { return s->GetControls(); });
  EXPECT_LE(after_first.exposure_ms, 2.0 + 1e-9);
  EXPECT_TRUE(after_first.blur_capped_ae);

  // Next frame 300 ms later ramps gain because exposure is already at 2.0 ms ceiling.
  fm.capture_time_ns = 10'300'000'000LL;
  runner.PublishFrame(Frame::Owned(fm, std::vector<uint8_t>(160u * 120u, 20u)));
  ASSERT_TRUE(runner.ProcessPendingFrame(10'300'000'000LL));
  const CameraControls after_second =
      runner.WithSource([](CameraSource* s) { return s->GetControls(); });
  EXPECT_LE(after_second.exposure_ms, 2.0 + 1e-9);
  EXPECT_GT(after_second.gain, after_first.gain);

  // 5. Compare-and-swap regression: if a concurrent HTTP controls update lowers
  //    max_auto_exposure_ms (5.0 -> 1.5 ms) after snapshot and before SetControls,
  //    CameraRunner must NOT clobber 1.5 ms back to 5.0 ms, and must reset blur_ae
  //    so the very next frame (< 250 ms later) clamps immediately to <= 1.5 ms!
  class ConcurrentCeilingSource final : public CameraSource {
   public:
    ConcurrentCeilingSource() {
      controls_.blur_capped_ae = true;
      controls_.max_auto_exposure_ms = 5.0;
      controls_.exposure_ms = 4.0;
      controls_.auto_exposure = false;
      controls_.auto_gain = false;
    }
    uint32_t camera_id() const override { return 99; }
    std::string device_id() const override { return "cas-blur-ae"; }
    std::string name() const override { return "cas-blur-ae"; }
    std::vector<CameraMode> SupportedModes() const override { return {mode_}; }
    CameraMode CurrentMode() const override { return mode_; }
    bool SetMode(const CameraMode& m) override {
      mode_ = m;
      return true;
    }
    CameraControls GetControls() const override {
      std::lock_guard lk(mu_);
      return controls_;
    }
    bool SetControls(const CameraControls& c) override {
      std::lock_guard lk(mu_);
      controls_ = c;
      ++set_calls_;
      return true;
    }
    ControlCapabilities GetControlCapabilities() const override {
      std::lock_guard lk(mu_);
      // Simulate a concurrent user POST /controls lowering max_auto_exposure_ms
      // from 5.0 -> 1.5 ms immediately after GetControls() was snapshotted.
      if (!injected_concurrent_update_) {
        injected_concurrent_update_ = true;
        controls_.max_auto_exposure_ms = 1.5;
      }
      ControlCapabilities caps;
      caps.manual_exposure_supported = true;
      caps.manual_gain_supported = true;
      caps.min_exposure_ms = 0.2;
      caps.max_exposure_ms = 50.0;
      caps.min_gain = 0.0;
      caps.max_gain = 100.0;
      return caps;
    }
    void SetFrameCallback(FrameCallback) override {}
    void SetConnectionCallback(ConnectionCallback) override {}
    bool Start() override { return true; }
    void Stop() override {}
    bool IsRunning() const override { return true; }
    bool IsConnected() const override { return true; }
    int set_calls() const {
      std::lock_guard lk(mu_);
      return set_calls_;
    }

   private:
    mutable std::mutex mu_;
    CameraMode mode_{160, 120, 30.0, PixelFormat::kGray8};
    mutable CameraControls controls_{};
    mutable bool injected_concurrent_update_{false};
    int set_calls_{0};
  };

  auto cas_src = std::make_unique<ConcurrentCeilingSource>();
  auto* cas_ptr = cas_src.get();
  CameraRunner::Config cas_rcfg;
  cas_rcfg.pipeline_config.detector.backend = "cpu";
  cas_rcfg.pipeline_config.layout = MakeDefaultDemoFieldLayout();
  cas_rcfg.initial_source = std::move(cas_src);
  CameraRunner cas_runner(std::move(cas_rcfg));

  // Frame 1 at t=20.000 s: snapshot saw 5.0 ms ceiling, concurrent update changed
  // live controls to 1.5 ms -> CAS detects stale snapshot, skips SetControls(),
  // preserves 1.5 ms ceiling, and resets blur_ae timer.
  fm.capture_time_ns = 20'000'000'000LL;
  cas_runner.PublishFrame(
      Frame::Owned(fm, std::vector<uint8_t>(160u * 120u, 20u)));
  ASSERT_TRUE(cas_runner.ProcessPendingFrame(20'000'000'000LL));
  EXPECT_EQ(cas_ptr->set_calls(), 0);
  EXPECT_DOUBLE_EQ(cas_ptr->GetControls().max_auto_exposure_ms, 1.5);

  // Frame 2 only 33 ms later (< 250 ms rate limit): because blur_ae was reset,
  // the fresh 1.5 ms ceiling takes effect immediately without waiting 250 ms!
  fm.capture_time_ns = 20'033'000'000LL;
  cas_runner.PublishFrame(
      Frame::Owned(fm, std::vector<uint8_t>(160u * 120u, 20u)));
  ASSERT_TRUE(cas_runner.ProcessPendingFrame(20'033'000'000LL));
  EXPECT_EQ(cas_ptr->set_calls(), 1);
  EXPECT_DOUBLE_EQ(cas_ptr->GetControls().max_auto_exposure_ms, 1.5);
  EXPECT_LE(cas_ptr->GetControls().exposure_ms, 1.5 + 1e-9);
}

TEST(LatencyCalibratorTest,
     RecoversPositiveNegativeAndBaseOffsetSkewAcrossPiWrapAndRejectsBadData) {
  auto wrap_pi = [](double a) {
    return std::remainder(a, 2.0 * std::numbers::pi);
  };

  // Synthetic smooth robot spin waveform crossing +/-pi repeatedly (peak ~120 deg/s).
  auto true_yaw_at_s = [](double t_s) -> double {
    // Oscillating spin with frequency 0.6 Hz and amplitude 2.2 rad (~475 deg/s peak
    // if linear, here ~2.2 * 2*pi*0.6 * 0.35 ≈ 2.9 rad/s ≈ 166 deg/s) plus ramp.
    return 1.8 * t_s + 1.2 * std::sin(2.0 * std::numbers::pi * 0.45 * t_s);
  };

  auto build_synthetic = [&](double true_skew_ms, double base_offset_ms,
                             double gyro_zero_offset_rad, double duration_s,
                             double amplitude_scale) {
    const int64_t t0_ns = 100LL * kNsPerS;
    GyroHistoryBuffer gyro_buf(1024);
    for (int i = 0; i <= static_cast<int>(duration_s * 100.0); ++i) {
      const double t_s = static_cast<double>(i) * 0.01;
      const int64_t ts_ns = t0_ns + static_cast<int64_t>(std::llround(t_s * 1e9));
      const double yaw =
          wrap_pi(amplitude_scale * true_yaw_at_s(t_s) + gyro_zero_offset_rad);
      gyro_buf.AddSample(ts_ns, yaw);
    }
    std::vector<LatencyCalSample> vision;
    const double residual_skew_s = (true_skew_ms - base_offset_ms) * 1e-3;
    for (int i = 10; i < static_cast<int>(duration_s * 50.0) - 10; ++i) {
      const double t_true_s = static_cast<double>(i) * 0.02;
      // Camera effective timestamp = t_true + residual_skew_s.
      const int64_t cap_ns =
          t0_ns +
          static_cast<int64_t>(std::llround((t_true_s + residual_skew_s) * 1e9));
      const double v_yaw = wrap_pi(amplitude_scale * true_yaw_at_s(t_true_s));
      vision.push_back(LatencyCalSample{cap_ns, v_yaw});
    }
    return std::pair{vision, gyro_buf.SnapshotSamples()};
  };

  // 1. Exact +32.5 ms skew with arbitrary +1.73 rad gyro zero offset & pi-wrap.
  {
    const auto [vis, gyro] = build_synthetic(32.5, 0.0, 1.73, 3.0, 1.0);
    ASSERT_GE(gyro.size(), 250u);
    const auto res = LatencyCalibrator::Solve(vis, gyro, 0.0);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_NEAR(res.solved_latency_offset_ms, 32.5, 0.5);
    EXPECT_NEAR(res.delta_latency_ms, 32.5, 0.5);
    EXPECT_GT(res.r_squared, 0.99);
    EXPECT_GT(res.peak_omega_deg_s, 100.0);
  }

  // 2. Exact -18.0 ms skew with different gyro zero offset (-2.41 rad).
  {
    const auto [vis, gyro] = build_synthetic(-18.0, 0.0, -2.41, 3.0, 1.0);
    const auto res = LatencyCalibrator::Solve(vis, gyro, 0.0);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_NEAR(res.solved_latency_offset_ms, -18.0, 0.5);
    EXPECT_NEAR(res.delta_latency_ms, -18.0, 0.5);
    EXPECT_GT(res.r_squared, 0.99);
  }

  // 3. Non-zero base_latency_offset_ms = +10.0 ms, true skew = +32.5 ms ->
  //    delta = +22.5 ms, solved = +32.5 ms.
  {
    const auto [vis, gyro] = build_synthetic(32.5, 10.0, 0.85, 3.0, 1.0);
    const auto res = LatencyCalibrator::Solve(vis, gyro, 10.0);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_NEAR(res.delta_latency_ms, 22.5, 0.5);
    EXPECT_NEAR(res.solved_latency_offset_ms, 32.5, 0.5);
    EXPECT_GT(res.r_squared, 0.99);
  }

  // 4. Reject too-slow spin (< 30 deg/s).
  {
    const auto [vis, gyro] = build_synthetic(20.0, 0.0, 0.0, 3.0, 0.05);
    const auto res = LatencyCalibrator::Solve(vis, gyro, 0.0);
    EXPECT_FALSE(res.ok);
    EXPECT_LT(res.peak_omega_deg_s, kLatencyCalMinPeakOmegaDegS);
  }

  // 5. Reject too-few vision samples (< 20).
  {
    auto [vis, gyro] = build_synthetic(20.0, 0.0, 0.0, 3.0, 1.0);
    vis.resize(10);
    const auto res = LatencyCalibrator::Solve(vis, gyro, 0.0);
    EXPECT_FALSE(res.ok);
  }

  // 6. Reject too-short span (< 1.0 s).
  {
    const auto [vis, gyro] = build_synthetic(20.0, 0.0, 0.0, 0.8, 1.0);
    const auto res = LatencyCalibrator::Solve(vis, gyro, 0.0);
    EXPECT_FALSE(res.ok);
  }

  // 7. Reject uncorrelated noise (R^2 < 0.70).
  {
    auto [vis, gyro] = build_synthetic(20.0, 0.0, 0.0, 3.0, 1.0);
    std::mt19937_64 rng(4242);
    std::uniform_real_distribution<double> dist(-std::numbers::pi,
                                                std::numbers::pi);
    for (auto& s : vis) {
      s.vision_yaw_rad = dist(rng);
    }
    const auto res = LatencyCalibrator::Solve(vis, gyro, 0.0);
    EXPECT_FALSE(res.ok);
    EXPECT_LT(res.r_squared, kLatencyCalMinRSquared);
  }

  // 8. Reject non-finite base_latency_offset_ms.
  {
    const auto [vis, gyro] = build_synthetic(20.0, 0.0, 0.0, 3.0, 1.0);
    const auto res = LatencyCalibrator::Solve(
        vis, gyro, std::numeric_limits<double>::quiet_NaN());
    EXPECT_FALSE(res.ok);
  }
}

TEST(PersistenceTest, Vh109BandwidthConstantsAndFmsStreamPolicyValidation) {
  // 1. 2026 FRC Rule R704(A) VH-109 bandwidth budget & policy validator.
  static_assert(kFrcVh109RadioLimitKbps == 7000.0);
  static_assert(kDefaultVisionBandwidthCapKbps == 5000.0);
  static_assert(kDefaultVisionBandwidthCapKbps < kFrcVh109RadioLimitKbps);
  static_assert(kDefaultFmsStreamPolicy == kFmsStreamPolicyLowBw);
  static_assert(IsValidFmsStreamPolicy(kFmsStreamPolicyLowBw));
  static_assert(IsValidFmsStreamPolicy(kFmsStreamPolicyShed));
  static_assert(IsValidFmsStreamPolicy(kFmsStreamPolicyNormal));
  static_assert(!IsValidFmsStreamPolicy("turbo"));
  static_assert(!IsValidFmsStreamPolicy(""));
  static_assert(!IsValidFmsStreamPolicy("SHED"));

  const VisionConfig default_cfg;
  EXPECT_EQ(default_cfg.fms_stream_policy, "low_bw");
  const nlohmann::json default_j = ExportJson(default_cfg);
  ASSERT_TRUE(default_j.contains("fms_stream_policy"));
  EXPECT_EQ(default_j.at("fms_stream_policy").get<std::string>(), "low_bw");

  const auto tmp_dir = UniqueTestTempDir("vision_fms_stream_policy_test");
  std::filesystem::remove_all(tmp_dir);
  std::filesystem::create_directories(tmp_dir);
  const auto cfg_path = tmp_dir / "config.json";

  // 2. Round-trip all three valid policies across Export/Import, Save/Load,
  //    and LoadFromFileWithWarnings, and confirm ConfigContentHash tracks it.
  uint64_t prev_hash = 0;
  std::string err;
  for (std::string_view policy :
       {kFmsStreamPolicyLowBw, kFmsStreamPolicyShed, kFmsStreamPolicyNormal}) {
    VisionConfig cfg;
    cfg.nt4.team_number = 5687;
    cfg.fms_stream_policy = std::string(policy);
    const uint64_t h = ConfigContentHash(cfg);
    if (prev_hash != 0) {
      EXPECT_NE(h, prev_hash);
    }
    prev_hash = h;

    const nlohmann::json exported = ExportJson(cfg);
    EXPECT_EQ(exported.at("fms_stream_policy").get<std::string>(), policy);

    VisionConfig imported;
    ASSERT_TRUE(ImportJson(exported, &imported, &err)) << err;
    EXPECT_EQ(imported.fms_stream_policy, policy);

    ASSERT_TRUE(SaveToFile(cfg_path, cfg, &err)) << err;
    VisionConfig strict_loaded;
    ASSERT_TRUE(LoadFromFile(cfg_path, &strict_loaded, &err)) << err;
    EXPECT_EQ(strict_loaded.fms_stream_policy, policy);

    VisionConfig lenient_loaded;
    std::vector<std::string> warnings;
    ASSERT_TRUE(
        LoadFromFileWithWarnings(cfg_path, &lenient_loaded, &warnings, &err))
        << err;
    EXPECT_TRUE(warnings.empty());
    EXPECT_EQ(lenient_loaded.fms_stream_policy, policy);
  }

  // 3. Legacy configs omitting fms_stream_policy default cleanly to "low_bw".
  {
    nlohmann::json legacy = ExportJson(default_cfg);
    legacy.erase("fms_stream_policy");
    VisionConfig imported;
    ASSERT_TRUE(ImportJson(legacy, &imported, &err)) << err;
    EXPECT_EQ(imported.fms_stream_policy, "low_bw");

    {
      std::ofstream out(cfg_path);
      out << legacy.dump(2);
    }
    VisionConfig lenient_loaded;
    std::vector<std::string> warnings;
    ASSERT_TRUE(
        LoadFromFileWithWarnings(cfg_path, &lenient_loaded, &warnings, &err))
        << err;
    EXPECT_TRUE(warnings.empty());
    EXPECT_EQ(lenient_loaded.fms_stream_policy, "low_bw");
  }

  // 4. Fail-closed rejection on unknown strings and non-string types in strict
  //    ImportJson / LoadFromFile.
  const std::vector<nlohmann::json> invalid_values = {
      "turbo", "", "LOW_BW", "SHED", 42, true, nullptr, nlohmann::json::object(),
  };
  for (const auto& bad_val : invalid_values) {
    nlohmann::json bad_cfg = ExportJson(default_cfg);
    bad_cfg["fms_stream_policy"] = bad_val;
    VisionConfig rejected;
    err.clear();
    EXPECT_FALSE(ImportJson(bad_cfg, &rejected, &err))
        << "Expected rejection for fms_stream_policy=" << bad_val.dump();
    EXPECT_NE(err.find("fms_stream_policy"), std::string::npos) << err;
  }

  // 5. Lenient LoadFromFileWithWarnings resets invalid fms_stream_policy to
  //    safe default "low_bw" with a warning while preserving sibling settings.
  for (const auto& bad_val : {nlohmann::json("turbo"), nlohmann::json(123)}) {
    nlohmann::json bad_disk = ExportJson(default_cfg);
    bad_disk["nt4"]["team_number"] = 1234;
    bad_disk["fms_stream_policy"] = bad_val;
    {
      std::ofstream out(cfg_path);
      out << bad_disk.dump(2);
    }
    VisionConfig lenient_loaded;
    std::vector<std::string> warnings;
    ASSERT_TRUE(
        LoadFromFileWithWarnings(cfg_path, &lenient_loaded, &warnings, &err))
        << err;
    EXPECT_EQ(lenient_loaded.fms_stream_policy, "low_bw");
    EXPECT_EQ(lenient_loaded.nt4.team_number, 1234);
    ASSERT_FALSE(warnings.empty());
    EXPECT_NE(warnings.front().find("fms_stream_policy"), std::string::npos);
  }

  std::filesystem::remove_all(tmp_dir);
}

TEST(PerfOverhaulCoreTest,
     PageAlignedFrameMailboxCopyOnWriteAndBackingBytesPlumbing) {
  const size_t align = FramePageAlignmentBytes();
  EXPECT_GE(align, kFramePageAlignmentBytes);
  EXPECT_EQ(align & (align - 1u), 0u);

  // 1. AlignedByteBuffer allocation, growth preservation, and page rounding.
  AlignedByteBuffer buf;
  EXPECT_EQ(buf.size(), 0u);
  EXPECT_EQ(buf.capacity(), 0u);
  buf.Resize(100u);
  ASSERT_NE(buf.data(), nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(buf.data()) % align, 0u);
  EXPECT_EQ(buf.size(), 100u);
  EXPECT_EQ(buf.capacity(), align);
  for (size_t i = 0; i < 100u; ++i) {
    buf.data()[i] = static_cast<uint8_t>((i * 7u + 3u) & 0xFFu);
  }
  buf.Reserve(align + 123u);
  EXPECT_EQ(buf.size(), 100u);
  EXPECT_EQ(buf.capacity(), 2u * align);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(buf.data()) % align, 0u);
  for (size_t i = 0; i < 100u; ++i) {
    ASSERT_EQ(buf.data()[i], static_cast<uint8_t>((i * 7u + 3u) & 0xFFu));
  }

  // 2. Backward-compatible Frame::Owned / Frame::Borrowed backing_bytes().
  FrameMetadata meta;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  meta.format = PixelFormat::kGray8;
  meta.sequence_number = 1;
  meta.capture_time_ns = 1'000'000LL;
  const size_t n_720p = 1280u * 720u;  // 921,600 B (non-page-multiple on 16 KiB)
  std::vector<uint8_t> vec_img(n_720p, 42u);
  const Frame owned_vec = Frame::Owned(meta, vec_img);
  EXPECT_EQ(owned_vec.backing_bytes(), 0u);
  const Frame borrowed_default = Frame::Borrowed(meta, vec_img.data(), n_720p);
  EXPECT_EQ(borrowed_default.backing_bytes(), 0u);
  const Frame borrowed_explicit =
      Frame::Borrowed(meta, vec_img.data(), n_720p, RoundUpToFramePageAlignment(n_720p));
  EXPECT_EQ(borrowed_explicit.backing_bytes(), RoundUpToFramePageAlignment(n_720p));

  // 3. FrameMailbox publishes page-aligned, page-rounded frames and preserves
  //    copy-on-write safety for retained external Frame copies.
  FrameMailbox mailbox;
  mailbox.Reserve(n_720p);
  ASSERT_TRUE(mailbox.Publish(owned_vec));
  const Frame* taken = mailbox.TakeNewest();
  ASSERT_NE(taken, nullptr);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(taken->data()) % align, 0u);
  EXPECT_GE(taken->backing_bytes(), n_720p);
  EXPECT_EQ(taken->backing_bytes() % align, 0u);
  EXPECT_EQ(taken->size(), n_720p);
  EXPECT_EQ(taken->data()[0], 42u);
  EXPECT_EQ(taken->data()[n_720p - 1u], 42u);

  // Hold an external copy (simulating MatchVideoRecorder / AsyncStageLane) and
  // cycle the mailbox through > 3 slots to prove COW never mutates retained.
  const Frame retained = *taken;
  for (uint8_t val = 100u; val < 106u; ++val) {
    meta.sequence_number++;
    std::vector<uint8_t> next_px(n_720p, val);
    ASSERT_TRUE(mailbox.Publish(Frame::Owned(meta, std::move(next_px))));
    const Frame* latest = mailbox.TakeNewest();
    ASSERT_NE(latest, nullptr);
    EXPECT_EQ(reinterpret_cast<uintptr_t>(latest->data()) % align, 0u);
    EXPECT_EQ(latest->backing_bytes() % align, 0u);
    EXPECT_EQ(latest->data()[0], val);
    EXPECT_EQ(retained.data()[0], 42u);
    EXPECT_EQ(retained.data()[n_720p - 1u], 42u);
  }

  // 4. Plumbing verification: VisionPipeline -> AprilTagStage ->
  //    DetectorBackend::DetectWithBacking receives exact backing_bytes.
  class BackingSpyBackend final : public DetectorBackend {
   public:
    std::string name() const override { return "backing-spy"; }
    bool is_gpu() const override { return true; }
    void UpdateSettings(const DetectorSettings&) override {}
    BackendDetectionOutput Detect(const uint8_t* gray, uint32_t, uint32_t,
                                  uint32_t,
                                  const gpu_apriltags::CameraModel&) override {
      last_ptr = gray;
      last_backing_bytes = 0u;
      return {};
    }
    BackendDetectionOutput DetectWithBacking(
        const uint8_t* gray, uint32_t, uint32_t, uint32_t,
        const gpu_apriltags::CameraModel&, size_t backing_bytes) override {
      last_ptr = gray;
      last_backing_bytes = backing_bytes;
      return {};
    }
    const uint8_t* last_ptr{nullptr};
    size_t last_backing_bytes{0u};
  };

  auto spy = std::make_shared<BackingSpyBackend>();
  PipelineConfig pcfg;
  pcfg.calibrated = false;
  pcfg.enforce_calibrated_size = false;
  pcfg.layout = MakeDefaultDemoFieldLayout();
  VisionPipeline pipeline(pcfg, spy);

  // Unaligned std::vector Gray8 -> backing_bytes == 0.
  pipeline.ProcessFrame(owned_vec);
  EXPECT_EQ(spy->last_backing_bytes, 0u);

  // Mailbox-published Gray8 -> zero-copy pointer + page-rounded backing_bytes.
  pipeline.ProcessFrame(retained);
  EXPECT_EQ(spy->last_ptr, retained.data());
  EXPECT_EQ(reinterpret_cast<uintptr_t>(spy->last_ptr) % align, 0u);
  EXPECT_GE(spy->last_backing_bytes, n_720p);
  EXPECT_EQ(spy->last_backing_bytes % align, 0u);

  // YUYV frame converted via AlignedByteBuffer gray_scratch_ -> also aligned!
  FrameMetadata yuyv_meta = meta;
  yuyv_meta.width = 640;
  yuyv_meta.height = 480;
  yuyv_meta.stride = 640 * 2;
  yuyv_meta.format = PixelFormat::kYuyv;
  const Frame yuyv_frame =
      Frame::Owned(yuyv_meta, std::vector<uint8_t>(640u * 480u * 2u, 0x5Au));
  pipeline.ProcessFrame(yuyv_frame);
  EXPECT_EQ(reinterpret_cast<uintptr_t>(spy->last_ptr) % align, 0u);
  EXPECT_GE(spy->last_backing_bytes, 640u * 480u);
  EXPECT_EQ(spy->last_backing_bytes % align, 0u);
}

TEST(PerfOverhaulCoreTest,
     NeonPackedYuv422LumaExtractMatchesScalarAcrossWidthsAndStrides) {
  const std::vector<uint32_t> widths = {1, 7, 15, 16, 17, 31, 32, 33, 63, 64, 129, 640};
  const std::vector<uint32_t> heights = {1, 3, 17};

  for (uint32_t w : widths) {
    for (uint32_t h : heights) {
      for (uint32_t pad : {0u, 19u}) {
        const uint32_t stride = w * kYuv422BytesPerPixel + pad;
        std::vector<uint8_t> src(static_cast<size_t>(stride) * h, 0u);
        for (uint32_t y = 0; y < h; ++y) {
          for (uint32_t b = 0; b < stride; ++b) {
            src[static_cast<size_t>(y) * stride + b] =
                static_cast<uint8_t>((b * 37u + y * 13u + 5u) & 0xFFu);
          }
        }

        for (bool y_first : {true, false}) {
          std::vector<uint8_t> got(static_cast<size_t>(w) * h, 0xCCu);
          ExtractPackedYuv422LumaToGray8(src.data(), w, h,
                                         pad == 0u ? 0u : stride, y_first,
                                         got.data());
          const size_t y_off = y_first ? 0u : 1u;
          for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
              const uint8_t expected =
                  src[static_cast<size_t>(y) * stride +
                      static_cast<size_t>(x) * 2u + y_off];
              ASSERT_EQ(got[static_cast<size_t>(y) * w + x], expected)
                  << "w=" << w << " h=" << h << " pad=" << pad
                  << " y_first=" << y_first << " x=" << x << " y=" << y;
            }
          }

          // Frame::AsGray8(vector) & AsGray8(AlignedByteBuffer) parity for YUYV.
          if (y_first) {
            FrameMetadata meta;
            meta.width = w;
            meta.height = h;
            meta.stride = stride;
            meta.format = PixelFormat::kYuyv;
            const Frame f = Frame::Borrowed(meta, src.data(), src.size());
            std::vector<uint8_t> vec_scratch;
            const uint8_t* vec_gray = f.AsGray8(vec_scratch);
            ASSERT_NE(vec_gray, nullptr);
            EXPECT_EQ(vec_scratch, got);

            AlignedByteBuffer aligned_scratch;
            const uint8_t* aligned_gray = f.AsGray8(aligned_scratch);
            ASSERT_NE(aligned_gray, nullptr);
            ASSERT_EQ(aligned_scratch.size(), got.size());
            EXPECT_EQ(std::memcmp(aligned_gray, got.data(), got.size()), 0);
          }
        }
      }
    }
  }

  // Undersized stride / null pointer / zero dims safely no-op.
  std::vector<uint8_t> dummy_src(32u, 0xAAu);
  std::vector<uint8_t> dummy_dst(16u, 0x55u);
  ExtractPackedYuv422LumaToGray8(dummy_src.data(), 16u, 1u, 16u, true,
                                 dummy_dst.data());
  EXPECT_EQ(dummy_dst[0], 0x55u);
  ExtractPackedYuv422LumaToGray8(nullptr, 16u, 1u, 32u, true, dummy_dst.data());
  EXPECT_EQ(dummy_dst[0], 0x55u);
}

TEST(PerfOverhaulCoreTest,
     CameraRunnerAsyncCoalescingControlWorkerNonBlockingAndCasSafe) {
  class FastNoopBackend final : public DetectorBackend {
   public:
    std::string name() const override { return "fast-noop"; }
    bool is_gpu() const override { return false; }
    void UpdateSettings(const DetectorSettings&) override {}
    BackendDetectionOutput Detect(
        const uint8_t*, uint32_t, uint32_t, uint32_t,
        const gpu_apriltags::CameraModel&) override {
      return {};
    }
  };

  // 1. Slow 80 ms UVC SetControls() must NOT stall CameraRunner's worker loop.
  class SlowSetControlsSource final : public CameraSource {
   public:
    SlowSetControlsSource() {
      controls_.auto_exposure = false;
      controls_.auto_gain = false;
      controls_.blur_capped_ae = true;
      controls_.max_auto_exposure_ms = 5.0;
      controls_.exposure_ms = 0.5;
      controls_.gain = 2.0;
    }
    uint32_t camera_id() const override { return 1; }
    std::string device_id() const override { return "slow-uvc"; }
    std::string name() const override { return "slow-uvc"; }
    std::vector<CameraMode> SupportedModes() const override { return {mode_}; }
    CameraMode CurrentMode() const override { return mode_; }
    CameraMode RequestedMode() const override { return mode_; }
    CameraMode NegotiatedMode() const override { return mode_; }
    bool SetMode(const CameraMode& m) override {
      mode_ = m;
      return true;
    }
    CameraControls GetControls() const override {
      std::lock_guard lk(mu_);
      return controls_;
    }
    bool SetControls(const CameraControls& c) override {
      {
        std::lock_guard lk(mu_);
        ++in_flight_entered_;
      }
      entered_cv_.notify_all();
      std::this_thread::sleep_for(std::chrono::milliseconds(80));
      {
        std::lock_guard lk(mu_);
        controls_ = c;
        ++set_calls_;
      }
      done_cv_.notify_all();
      return true;
    }
    ControlCapabilities GetControlCapabilities() const override {
      ControlCapabilities caps;
      caps.manual_exposure_supported = true;
      caps.manual_gain_supported = true;
      caps.min_exposure_ms = 0.2;
      caps.max_exposure_ms = 50.0;
      caps.min_gain = 0.0;
      caps.max_gain = 100.0;
      return caps;
    }
    void SetFrameCallback(FrameCallback) override {}
    void SetConnectionCallback(ConnectionCallback) override {}
    bool Start() override { return true; }
    void Stop() override {}
    bool IsRunning() const override { return true; }
    bool IsConnected() const override { return true; }

    bool WaitUntilSetControlsEntered(int timeout_ms) {
      std::unique_lock lk(mu_);
      return entered_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                                  [&]() { return in_flight_entered_ > 0; });
    }
    bool WaitUntilSetCallsAtLeast(int target, int timeout_ms) {
      std::unique_lock lk(mu_);
      return done_cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                               [&]() { return set_calls_ >= target; });
    }
    int set_calls() const {
      std::lock_guard lk(mu_);
      return set_calls_;
    }

   private:
    mutable std::mutex mu_;
    std::condition_variable entered_cv_;
    std::condition_variable done_cv_;
    CameraMode mode_{160, 120, 120.0, PixelFormat::kGray8};
    CameraControls controls_{};
    int in_flight_entered_{0};
    int set_calls_{0};
  };

  auto slow_src = std::make_unique<SlowSetControlsSource>();
  auto* slow_ptr = slow_src.get();
  CameraRunner::Config rcfg;
  rcfg.custom_backend = std::make_shared<FastNoopBackend>();
  rcfg.pipeline_config.calibrated = false;
  rcfg.pipeline_config.enforce_calibrated_size = false;
  rcfg.pipeline_config.layout = MakeDefaultDemoFieldLayout();
  rcfg.initial_source = std::move(slow_src);

  std::mutex proc_mu;
  std::condition_variable proc_cv;
  int processed_count = 0;

  CameraRunner runner(std::move(rcfg));
  runner.SetOnFrameUpdate([&](const CameraRunnerUpdate&) {
    {
      std::lock_guard lk(proc_mu);
      ++processed_count;
    }
    proc_cv.notify_all();
  });
  ASSERT_TRUE(runner.Start());

  auto wait_processed = [&](int target, int timeout_ms) {
    std::unique_lock lk(proc_mu);
    return proc_cv.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                            [&]() { return processed_count >= target; });
  };

  FrameMetadata fm;
  fm.width = 160;
  fm.height = 120;
  fm.stride = 160;
  fm.format = PixelFormat::kGray8;
  fm.sequence_number = 1;
  fm.capture_time_ns = steady_now_ns();
  const std::vector<uint8_t> dark_px(160u * 120u, 20u);

  // Frame 1 triggers blur_ae -> enters 80 ms SetControls() on async ctrl thread.
  ASSERT_TRUE(runner.PublishFrame(Frame::Owned(fm, dark_px)));
  ASSERT_TRUE(wait_processed(1, 2000));
  ASSERT_TRUE(slow_ptr->WaitUntilSetControlsEntered(2000));

  // While SetControls() is sleeping 80 ms on ctrl_thread_, publish 6 more
  // frames one by one and confirm worker_thread_ processes all 6 immediately
  // WITHOUT stalling behind the 80 ms SetControls() sleep!
  const auto burst_t0 = std::chrono::steady_clock::now();
  for (int i = 2; i <= 7; ++i) {
    fm.sequence_number = static_cast<uint64_t>(i);
    fm.capture_time_ns = steady_now_ns();
    ASSERT_TRUE(runner.PublishFrame(Frame::Owned(fm, dark_px)));
    ASSERT_TRUE(wait_processed(i, 2000));
  }
  const auto burst_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            std::chrono::steady_clock::now() - burst_t0)
                            .count();
  EXPECT_LT(burst_ms, 65)
      << "CameraRunner frame loop stalled behind 80 ms UVC SetControls()";

  ASSERT_TRUE(slow_ptr->WaitUntilSetCallsAtLeast(1, 2000));
  const auto applied_ctrl =
      runner.WithSource([](CameraSource* s) { return s->GetControls(); });
  EXPECT_GT(applied_ctrl.exposure_ms, 0.5);
  EXPECT_LE(applied_ctrl.exposure_ms, 5.0 + 1e-9);
  runner.Stop();

  // 2. Async CAS guard: a concurrent ceiling update between snapshot and async
  //    SetControls() must NOT be clobbered, and blur_ae must reset cleanly.
  class AsyncCasRaceSource final : public CameraSource {
   public:
    AsyncCasRaceSource() {
      controls_.auto_exposure = false;
      controls_.auto_gain = false;
      controls_.blur_capped_ae = true;
      controls_.max_auto_exposure_ms = 5.0;
      controls_.exposure_ms = 0.5;
      controls_.gain = 2.0;
    }
    uint32_t camera_id() const override { return 1; }
    std::string device_id() const override { return "async-cas"; }
    std::string name() const override { return "async-cas"; }
    std::vector<CameraMode> SupportedModes() const override { return {mode_}; }
    CameraMode CurrentMode() const override { return mode_; }
    CameraMode RequestedMode() const override { return mode_; }
    CameraMode NegotiatedMode() const override { return mode_; }
    bool SetMode(const CameraMode& m) override {
      mode_ = m;
      return true;
    }
    CameraControls GetControls() const override {
      CameraControls out;
      {
        std::lock_guard lk(mu_);
        ++get_controls_calls_;
        out = controls_;
      }
      cv_.notify_all();
      return out;
    }
    bool SetControls(const CameraControls& c) override {
      {
        std::lock_guard lk(mu_);
        controls_ = c;
        ++set_calls_;
      }
      cv_.notify_all();
      return true;
    }
    ControlCapabilities GetControlCapabilities() const override {
      std::lock_guard lk(mu_);
      // On first frame, simulate a concurrent HTTP POST /controls lowering the
      // ceiling from 5.0 ms -> 1.5 ms right after GetControls() snapshot.
      if (!injected_) {
        injected_ = true;
        controls_.max_auto_exposure_ms = 1.5;
      }
      ControlCapabilities caps;
      caps.manual_exposure_supported = true;
      caps.manual_gain_supported = true;
      caps.min_exposure_ms = 0.2;
      caps.max_exposure_ms = 50.0;
      caps.min_gain = 0.0;
      caps.max_gain = 100.0;
      return caps;
    }
    void SetFrameCallback(FrameCallback) override {}
    void SetConnectionCallback(ConnectionCallback) override {}
    bool Start() override { return true; }
    void Stop() override {}
    bool IsRunning() const override { return true; }
    bool IsConnected() const override { return true; }

    bool WaitUntilGetControlsAtLeast(int target, int timeout_ms) {
      std::unique_lock lk(mu_);
      return cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                          [&]() { return get_controls_calls_ >= target; });
    }
    bool WaitUntilSetCallsAtLeast(int target, int timeout_ms) {
      std::unique_lock lk(mu_);
      return cv_.wait_for(lk, std::chrono::milliseconds(timeout_ms),
                          [&]() { return set_calls_ >= target; });
    }
    int set_calls() const {
      std::lock_guard lk(mu_);
      return set_calls_;
    }

   private:
    mutable std::mutex mu_;
    mutable std::condition_variable cv_;
    CameraMode mode_{160, 120, 60.0, PixelFormat::kGray8};
    mutable CameraControls controls_{};
    mutable bool injected_{false};
    mutable int get_controls_calls_{0};
    int set_calls_{0};
  };

  std::atomic<int64_t> cas_now_ns{20'000'000'000LL};
  auto cas_src = std::make_unique<AsyncCasRaceSource>();
  auto* cas_ptr = cas_src.get();
  CameraRunner::Config cas_cfg;
  cas_cfg.custom_backend = std::make_shared<FastNoopBackend>();
  cas_cfg.clock_fn = [&]() { return cas_now_ns.load(std::memory_order_acquire); };
  cas_cfg.pipeline_config.calibrated = false;
  cas_cfg.pipeline_config.enforce_calibrated_size = false;
  cas_cfg.pipeline_config.layout = MakeDefaultDemoFieldLayout();
  cas_cfg.initial_source = std::move(cas_src);

  std::atomic<int> cas_processed{0};
  std::mutex cas_mu;
  std::condition_variable cas_cv;
  CameraRunner cas_runner(std::move(cas_cfg));
  cas_runner.SetOnFrameUpdate([&](const CameraRunnerUpdate&) {
    {
      std::lock_guard lk(cas_mu);
      cas_processed.fetch_add(1, std::memory_order_relaxed);
    }
    cas_cv.notify_all();
  });
  ASSERT_TRUE(cas_runner.Start());

  // Frame 1 at t=20.000 s: stale snapshot (5.0 ms vs live 1.5 ms) -> CAS skips
  // SetControls and preserves 1.5 ms ceiling.
  fm.sequence_number = 1;
  fm.capture_time_ns = 20'000'000'000LL;
  ASSERT_TRUE(cas_runner.PublishFrame(Frame::Owned(fm, dark_px)));
  {
    std::unique_lock lk(cas_mu);
    ASSERT_TRUE(cas_cv.wait_for(lk, std::chrono::milliseconds(2000),
                                [&]() { return cas_processed.load() >= 1; }));
  }
  // Wait deterministically for ControlWorkerLoop's CAS GetControls() call (#2),
  // then synchronize on source_holder->mu via WithSource() so CAS has finished
  // before inspecting set_calls.
  ASSERT_TRUE(cas_ptr->WaitUntilGetControlsAtLeast(2, 2000));
  EXPECT_DOUBLE_EQ(
      cas_runner.WithSource([](CameraSource* s) {
        return s->GetControls().max_auto_exposure_ms;
      }),
      1.5);
  EXPECT_EQ(cas_ptr->set_calls(), 0);

  // Subsequent frame(s) well within the 250 ms AE cooldown (33..66 ms later):
  // because CAS reset blur_ae, the fresh 1.5 ms ceiling takes effect
  // immediately without waiting 250 ms!
  for (int attempt = 2; attempt <= 5 && cas_ptr->set_calls() == 0; ++attempt) {
    const int64_t ts = 20'000'000'000LL + static_cast<int64_t>(attempt - 1) * 15LL * kNsPerMs;
    cas_now_ns.store(ts, std::memory_order_release);
    fm.sequence_number = static_cast<uint64_t>(attempt);
    fm.capture_time_ns = ts;
    ASSERT_TRUE(cas_runner.PublishFrame(Frame::Owned(fm, dark_px)));
    {
      std::unique_lock lk(cas_mu);
      ASSERT_TRUE(cas_cv.wait_for(
          lk, std::chrono::milliseconds(2000),
          [&]() { return cas_processed.load() >= attempt; }));
    }
    if (cas_ptr->WaitUntilSetCallsAtLeast(1, 50)) break;
  }
  ASSERT_TRUE(cas_ptr->WaitUntilSetCallsAtLeast(1, 2000));
  const auto cas_ctrl =
      cas_runner.WithSource([](CameraSource* s) { return s->GetControls(); });
  EXPECT_DOUBLE_EQ(cas_ctrl.max_auto_exposure_ms, 1.5);
  EXPECT_LE(cas_ctrl.exposure_ms, 1.5 + 1e-9);
  EXPECT_GT(cas_ctrl.exposure_ms, 0.5);
  cas_runner.Stop();
}

TEST(PerfOverhaulCoreTest,
     ChassisVelocityHistoryInterpolationSe2IntegrationAndFailClosed) {
  static_assert(kDefaultChassisVelCapacity == 512u);
  static_assert(kDefaultChassisVelMaxAgeNs == 200LL * kNsPerMs);
  static_assert(kMaxChassisVelExtrapolationS == 0.05);
  static_assert(kMaxChassisVelLinearMps == 20.0);
  static_assert(kMaxChassisVelOmegaRadS == 40.0);

  ChassisVelocityHistoryBuffer buf;
  EXPECT_TRUE(buf.empty());
  EXPECT_EQ(buf.size(), 0u);
  EXPECT_FALSE(buf.Interpolate(1000LL * kNsPerMs).has_value());
  EXPECT_FALSE(
      buf.IntegrateDisplacement(1000LL * kNsPerMs, 1010LL * kNsPerMs)
          .has_value());

  // 1. Fail-closed rejection of non-finite and physically absurd velocities.
  const double nan_v = std::numeric_limits<double>::quiet_NaN();
  const double inf_v = std::numeric_limits<double>::infinity();
  EXPECT_FALSE(buf.AddSample(1000LL * kNsPerMs, nan_v, 0.0, 0.0));
  EXPECT_FALSE(buf.AddSample(1000LL * kNsPerMs, 0.0, inf_v, 0.0));
  EXPECT_FALSE(buf.AddSample(1000LL * kNsPerMs, 0.0, 0.0, -inf_v));
  EXPECT_FALSE(buf.AddSample(1000LL * kNsPerMs, 20.1, 0.0, 0.0));
  EXPECT_FALSE(buf.AddSample(1000LL * kNsPerMs, 0.0, -25.0, 0.0));
  EXPECT_FALSE(buf.AddSample(1000LL * kNsPerMs, 0.0, 0.0, 40.5));
  EXPECT_TRUE(buf.empty());

  // 2. Linear interpolation, out-of-order insertion, bounded extrapolation
  //    (<= 50 ms), and gap rejection (> 2 * max_age_ns).
  const int64_t t0 = 10'000LL * kNsPerMs;
  ASSERT_TRUE(buf.AddSample(t0 + 20LL * kNsPerMs, 4.0, -2.0, 2.0));
  ASSERT_TRUE(buf.AddSample(t0, 2.0, 0.0, 0.0));
  ASSERT_EQ(buf.size(), 2u);

  const auto mid = buf.Interpolate(t0 + 10LL * kNsPerMs);
  ASSERT_TRUE(mid.has_value());
  EXPECT_NEAR(mid->vx_mps, 3.0, 1e-12);
  EXPECT_NEAR(mid->vy_mps, -1.0, 1e-12);
  EXPECT_NEAR(mid->omega_rad_s, 1.0, 1e-12);

  // Within 50 ms edge extrapolation -> accepted (constant hold).
  const auto edge_ok = buf.Interpolate(t0 + 60LL * kNsPerMs);
  ASSERT_TRUE(edge_ok.has_value());
  EXPECT_NEAR(edge_ok->vx_mps, 4.0, 1e-12);
  // Beyond 50 ms edge extrapolation -> rejected even though max_age_ns = 200 ms.
  EXPECT_FALSE(buf.Interpolate(t0 + 80LL * kNsPerMs).has_value());
  EXPECT_FALSE(buf.Interpolate(t0 - 60LL * kNsPerMs).has_value());
  // Tighter max_age_ns = 20 ms rejects 30 ms edge extrapolation.
  EXPECT_FALSE(
      buf.Interpolate(t0 + 50LL * kNsPerMs, 20LL * kNsPerMs).has_value());

  // 3. Pure straight-line SE(2) displacement integration.
  buf.Clear();
  ASSERT_TRUE(buf.AddSample(t0, 4.0, -1.5, 0.0));
  ASSERT_TRUE(buf.AddSample(t0 + 20LL * kNsPerMs, 4.0, -1.5, 0.0));
  const auto straight = buf.IntegrateDisplacement(t0, t0 + 10LL * kNsPerMs);
  ASSERT_TRUE(straight.has_value());
  EXPECT_NEAR(straight->dx_m, 0.04, 1e-12);
  EXPECT_NEAR(straight->dy_m, -0.015, 1e-12);
  EXPECT_NEAR(straight->dyaw_rad, 0.0, 1e-12);

  // Zero-duration integration returns exact identity (and fails closed if stale).
  const auto zero_dt = buf.IntegrateDisplacement(t0, t0);
  ASSERT_TRUE(zero_dt.has_value());
  EXPECT_DOUBLE_EQ(zero_dt->dx_m, 0.0);
  EXPECT_DOUBLE_EQ(zero_dt->dy_m, 0.0);
  EXPECT_DOUBLE_EQ(zero_dt->dyaw_rad, 0.0);
  EXPECT_FALSE(
      buf.IntegrateDisplacement(t0 + 500LL * kNsPerMs, t0 + 500LL * kNsPerMs)
          .has_value());

  // 4. Exact circular arc SE(2) integration: R = 2.0 m, omega = 1.5 rad/s,
  //    vx = R * omega = 3.0 m/s, vy = 0 over T = 0.4 s (theta = 0.6 rad).
  buf.Clear();
  constexpr double kRadiusM = 2.0;
  constexpr double kOmegaRadS = 1.5;
  constexpr double kArcDurationS = 0.4;
  for (int i = 0; i <= 40; ++i) {
    ASSERT_TRUE(buf.AddSample(t0 + static_cast<int64_t>(i) * 10LL * kNsPerMs,
                              kRadiusM * kOmegaRadS, 0.0, kOmegaRadS));
  }
  const int64_t t_arc_end = t0 + 400LL * kNsPerMs;
  const auto arc = buf.IntegrateDisplacement(t0, t_arc_end);
  ASSERT_TRUE(arc.has_value());
  const double expected_yaw = kOmegaRadS * kArcDurationS;
  EXPECT_NEAR(arc->dx_m, kRadiusM * std::sin(expected_yaw), 1e-9);
  EXPECT_NEAR(arc->dy_m, kRadiusM * (1.0 - std::cos(expected_yaw)), 1e-9);
  EXPECT_NEAR(arc->dyaw_rad, expected_yaw, 1e-12);

  // 5. Multi-knot time-varying acceleration + rotation: forward * backward == I
  //    to machine precision.
  buf.Clear();
  for (int i = 0; i <= 20; ++i) {
    const double s = static_cast<double>(i) * 0.01;
    ASSERT_TRUE(buf.AddSample(t0 + static_cast<int64_t>(i) * 10LL * kNsPerMs,
                              1.0 + 3.0 * s, -0.5 + 2.0 * s, 0.4 + 4.0 * s));
  }
  const auto fwd =
      buf.IntegrateDisplacement(t0 + 15LL * kNsPerMs, t0 + 185LL * kNsPerMs);
  const auto bwd =
      buf.IntegrateDisplacement(t0 + 185LL * kNsPerMs, t0 + 15LL * kNsPerMs);
  ASSERT_TRUE(fwd.has_value());
  ASSERT_TRUE(bwd.has_value());
  // Compose T_fwd * T_bwd -> must be Identity (0, 0, 0).
  const double cf = std::cos(fwd->dyaw_rad);
  const double sf = std::sin(fwd->dyaw_rad);
  const double comp_x = fwd->dx_m + cf * bwd->dx_m - sf * bwd->dy_m;
  const double comp_y = fwd->dy_m + sf * bwd->dx_m + cf * bwd->dy_m;
  const double comp_yaw = fwd->dyaw_rad + bwd->dyaw_rad;
  EXPECT_NEAR(comp_x, 0.0, 1e-12);
  EXPECT_NEAR(comp_y, 0.0, 1e-12);
  EXPECT_NEAR(comp_yaw, 0.0, 1e-12);

  // 6. Stalled sample gap (> 2 * max_age_ns) rejected even when querying exact
  //    boundary timestamps of the gap.
  buf.Clear();
  ASSERT_TRUE(buf.AddSample(t0, 2.0, 0.0, 0.0));
  ASSERT_TRUE(buf.AddSample(t0 + 600LL * kNsPerMs, 2.0, 0.0, 0.0));
  EXPECT_FALSE(
      buf.IntegrateDisplacement(t0, t0 + 600LL * kNsPerMs).has_value());
  EXPECT_FALSE(
      buf.Interpolate(t0 + 300LL * kNsPerMs).has_value());

  // 7. Capacity eviction + concurrent writer/reader thread safety (TSan).
  ChassisVelocityHistoryBuffer concurrent_buf(32u);
  std::atomic<bool> stop_threads{false};
  std::thread writer([&]() {
    for (int i = 0; i < 400; ++i) {
      concurrent_buf.AddSample(t0 + static_cast<int64_t>(i) * 5LL * kNsPerMs,
                               2.5, -0.5, 0.8);
    }
    stop_threads.store(true, std::memory_order_release);
  });
  std::thread reader([&]() {
    while (!stop_threads.load(std::memory_order_acquire)) {
      const auto latest = concurrent_buf.LatestTimestampNs();
      if (latest.has_value()) {
        (void)concurrent_buf.Interpolate(*latest);
        (void)concurrent_buf.IntegrateDisplacement(*latest - 10LL * kNsPerMs,
                                                   *latest);
      }
    }
  });
  writer.join();
  reader.join();
  EXPECT_EQ(concurrent_buf.size(), 32u);
}

TEST(AprilTagMultiTagOutlierTest,
     SystematicSigmaFloorPreventsFalseSingleTagDropsAndMarksRealOutliers) {
  static_assert(kCornerSystematicSigmaPx == 0.45);
  static_assert(kMaxEffectiveCornerSigmaFloorPx == 0.80);

  EXPECT_DOUBLE_EQ(EffectiveCornerSystematicSigmaPx(0.0), 0.45);
  EXPECT_DOUBLE_EQ(EffectiveCornerSystematicSigmaPx(-1.0), 0.45);
  EXPECT_DOUBLE_EQ(
      EffectiveCornerSystematicSigmaPx(std::numeric_limits<double>::quiet_NaN()),
      0.45);
  EXPECT_DOUBLE_EQ(
      EffectiveCornerSystematicSigmaPx(std::numeric_limits<double>::infinity()),
      0.45);
  EXPECT_DOUBLE_EQ(EffectiveCornerSystematicSigmaPx(0.25), 0.45);
  EXPECT_DOUBLE_EQ(EffectiveCornerSystematicSigmaPx(0.58), 0.58);
  EXPECT_DOUBLE_EQ(EffectiveCornerSystematicSigmaPx(1.25), 0.80);

  // Build field layout matching real Tag 25 & 26 spacing (0.3556 m = 14 in)
  // plus Tag 27 for a 3-tag outlier check.
  FieldLayout layout;
  layout.length_m = 16.54;
  layout.width_m = 8.07;
  auto add_wall_tag = [&](int32_t id, double x_m, double y_m, double z_m) {
    FieldTag ft;
    ft.id = id;
    ft.tag_size_m = 0.1651;
    // Tag facing -X (normal pointing back toward robot at smaller X).
    ft.wpi_pose.x_m = x_m;
    ft.wpi_pose.y_m = y_m;
    ft.wpi_pose.z_m = z_m;
    ft.wpi_pose.qw = 0.0;
    ft.wpi_pose.qx = 0.0;
    ft.wpi_pose.qy = 0.0;
    ft.wpi_pose.qz = 1.0;
    // Construct WPILib -> AprilTag optical frame T_field_tag_at matching
    // FieldLayout convention (tag Z out of face = -X field, tag X right = +Y,
    // tag Y down = -Z).
    ft.T_field_tag_at.t = {x_m, y_m, z_m};
    ft.T_field_tag_at.R = {
        0.0, 0.0, -1.0,
        1.0, 0.0,  0.0,
        0.0, -1.0, 0.0,
    };
    layout.tags.push_back(ft);
    layout.solver_layout.add_tag(id, ft.T_field_tag_at, ft.tag_size_m);
  };
  add_wall_tag(25, 4.0, 4.0000, 1.12);
  add_wall_tag(26, 4.0, 4.3556, 1.12);
  add_wall_tag(27, 4.0, 3.6444, 1.12);

  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      800.0, 800.0, 640.0, 360.0, 1280, 720);
  CameraExtrinsics ext{};
  ext.x_m = 0.25;
  ext.y_m = -0.15;
  ext.z_m = 0.45;
  ext.roll_rad = 0.0;
  ext.pitch_rad = -0.25;  // Pitched slightly up toward wall tags.
  ext.yaw_rad = 0.0;

  // True robot pose on the field floor facing +X toward the wall tags.
  gpu_apriltags::SE3 T_field_robot = gpu_apriltags::SE3::identity();
  T_field_robot.t = {1.8, 4.15, 0.0};
  const gpu_apriltags::SE3 T_robot_cam = ext.ToRobotFromCamera();
  const gpu_apriltags::SE3 T_cam_field =
      T_field_robot.compose(T_robot_cam).inverse();

  auto make_projected_tag = [&](int32_t id, double shift_u_px,
                                double shift_v_px, double gpu_sigma_px) {
    const FieldTag* ft = layout.FindTag(id);
    EXPECT_NE(ft, nullptr);
    const auto local = gpu_apriltags::tag_object_corners(ft->tag_size_m);
    TagDetection td;
    td.tag_id = id;
    td.family = "tag36h11";
    td.hamming = 0;
    td.decision_margin = 100.0;
    const double var = gpu_sigma_px * gpu_sigma_px;
    double cx = 0.0, cy = 0.0;
    for (size_t c = 0; c < 4; ++c) {
      const auto p_field = ft->T_field_tag_at.transform_point(local[c]);
      const auto p_cam = T_cam_field.transform_point(p_field);
      const auto pr = cam.project(p_cam);
      EXPECT_TRUE(pr.valid);
      td.corners_px[c] = {pr.u + shift_u_px, pr.v + shift_v_px};
      td.corner_cov[c] = {var, 0.0, var};
      cx += td.corners_px[c][0];
      cy += td.corners_px[c][1];
    }
    td.center_px = {cx * 0.25, cy * 0.25};
    td.has_corner_cov = true;
    return td;
  };

  class SyntheticTagsBackend final : public DetectorBackend {
   public:
    std::string name() const override { return "gpu-metal-dense"; }
    bool is_gpu() const override { return true; }
    void UpdateSettings(const DetectorSettings&) override {}
    BackendDetectionOutput Detect(
        const uint8_t*, uint32_t, uint32_t, uint32_t,
        const gpu_apriltags::CameraModel&) override {
      BackendDetectionOutput out;
      out.tags = next_tags;
      return out;
    }
    std::vector<TagDetection> next_tags;
  };

  auto backend = std::make_shared<SyntheticTagsBackend>();
  PipelineConfig pcfg;
  pcfg.camera_model = cam;
  pcfg.extrinsics = ext;
  pcfg.layout = layout;
  pcfg.calibrated = true;
  pcfg.calibration_reproj_error_px = 0.55;  // Fair calibration RMS
  VisionPipeline pipeline(pcfg, backend);

  FrameMetadata fm;
  fm.width = 1280;
  fm.height = 720;
  fm.stride = 1280;
  fm.format = PixelFormat::kGray8;
  fm.sequence_number = 1;
  fm.capture_time_ns = 1'000'000'000LL;
  const Frame frame =
      Frame::Owned(fm, std::vector<uint8_t>(1280u * 720u, 128u));

  // 1. Two valid tags (25 & 26) with tight 0.04 px GPU Fisher covariance and
  //    0.50 px realistic lens-edge / field-tolerance systematic shift -> MUST
  //    stay "multi_tag" with 0 rejected tags (default floor 0.45 px AND Fair
  //    calibration floor 0.55 px).
  for (double cal_rms : {0.0, 0.55}) {
    pipeline.UpdateCalibration(cam, true, cal_rms);
    backend->next_tags = {
        make_projected_tag(25, 0.0, 0.0, 0.04),
        make_projected_tag(26, 0.50, 0.0, 0.04),
    };
    const FrameResult res = pipeline.ProcessFrame(frame);
    ASSERT_TRUE(res.success) << res.error_message;
    ASSERT_TRUE(res.pose.valid) << res.error_message;
    EXPECT_EQ(res.pose_trust, "multi_tag") << "cal_rms=" << cal_rms;
    EXPECT_EQ(res.pose.tag_count, 2u) << "cal_rms=" << cal_rms;
    EXPECT_EQ(res.pose.rejected_tag_count, 0u) << "cal_rms=" << cal_rms;
    ASSERT_EQ(res.tags.size(), 2u);
    EXPECT_TRUE(res.tags[0].valid);
    EXPECT_TRUE(res.tags[1].valid);
  }

  // 2. Genuinely corrupted 2nd tag (shifted 15 px) -> MUST still be rejected
  //    and marked valid == false, reject_reason == "multi_tag_outlier".
  pipeline.UpdateCalibration(cam, true, 0.55);
  backend->next_tags = {
      make_projected_tag(25, 0.0, 0.0, 0.04),
      make_projected_tag(26, 15.0, 0.0, 0.04),
  };
  {
    const FrameResult res = pipeline.ProcessFrame(frame);
    ASSERT_TRUE(res.success) << res.error_message;
    ASSERT_TRUE(res.pose.valid) << res.error_message;
    EXPECT_EQ(res.pose.tag_count, 1u);
    EXPECT_EQ(res.pose.rejected_tag_count, 1u);
    ASSERT_EQ(res.tags.size(), 2u);
    int valid_cnt = 0;
    int outlier_cnt = 0;
    for (const auto& t : res.tags) {
      if (t.valid) {
        ++valid_cnt;
        EXPECT_TRUE(t.reject_reason.empty());
      } else {
        ++outlier_cnt;
        EXPECT_EQ(t.reject_reason, "multi_tag_outlier");
      }
    }
    EXPECT_EQ(valid_cnt, 1);
    EXPECT_EQ(outlier_cnt, 1);
  }

  // 3. 3 tags (25 & 26 clean, 27 shifted 15 px) -> solver keeps 25 & 26
  //    (pose_trust == "multi_tag", tag_count == 2) and marks Tag 27 specifically
  //    as multi_tag_outlier!
  backend->next_tags = {
      make_projected_tag(25, 0.0, 0.0, 0.04),
      make_projected_tag(26, 0.20, 0.0, 0.04),
      make_projected_tag(27, 15.0, -8.0, 0.04),
  };
  {
    const FrameResult res = pipeline.ProcessFrame(frame);
    ASSERT_TRUE(res.success) << res.error_message;
    ASSERT_TRUE(res.pose.valid) << res.error_message;
    EXPECT_EQ(res.pose_trust, "multi_tag");
    EXPECT_EQ(res.pose.tag_count, 2u);
    EXPECT_EQ(res.pose.rejected_tag_count, 1u);
    ASSERT_EQ(res.tags.size(), 3u);
    for (const auto& t : res.tags) {
      if (t.tag_id == 27) {
        EXPECT_FALSE(t.valid);
        EXPECT_EQ(t.reject_reason, "multi_tag_outlier");
      } else {
        EXPECT_TRUE(t.valid) << "tag_id=" << t.tag_id;
        EXPECT_TRUE(t.reject_reason.empty());
      }
    }
  }
}

TEST(FrameBoundsHardeningTest,
     RejectsBmpAndStrideOverflowAndSafelySamplesOddWidthYuyv) {
  std::vector<uint8_t> small_gray(16, 128);
  // Overflowing uint32_t pixel_bytes (65536 * 65536 == 0 mod 2^32) must fail
  // closed instead of under-allocating and writing out of bounds.
  EXPECT_TRUE(EncodeGray8Bmp(small_gray.data(), 65536u, 65536u).empty());
  EXPECT_TRUE(
      EncodeGray8Bmp(small_gray.data(), kMaxFrameDimensionPx + 1u, 4u).empty());
  EXPECT_TRUE(
      EncodeGray8Bmp(small_gray.data(), 4u, kMaxFrameDimensionPx + 1u).empty());
  // Stride smaller than width must fail closed instead of reading OOB.
  EXPECT_TRUE(EncodeGray8Bmp(small_gray.data(), 4u, 4u, /*stride=*/2u).empty());
  // Valid small BMP still succeeds.
  const auto valid_bmp = EncodeGray8Bmp(small_gray.data(), 4u, 4u);
  EXPECT_GT(valid_bmp.size(), kBmpMinHeaderBytes + kBmpGrayPaletteBytes);

  // Stride multiplication overflow in Frame::Borrowed/Owned must fail closed.
  FrameMetadata huge_meta;
  huge_meta.width = 0x40000001u;
  huge_meta.height = 1u;
  huge_meta.stride = 0u;
  huge_meta.format = PixelFormat::kBgra8;
  const Frame huge_frame =
      Frame::Borrowed(huge_meta, small_gray.data(), small_gray.size());
  EXPECT_EQ(huge_frame.stride(), 0u);
  EXPECT_FALSE(huge_frame.holds_image());

  // Odd-width YUYV (width = 3 -> 6 bytes/row) trailing pixel must never
  // over-read past row_bytes under ASan.
  const std::vector<uint8_t> odd3 = {100u, 128u, 150u, 128u, 200u, 128u};
  uint8_t r = 0, g = 0, b = 0;
  SampleYuyvPixelRgb(odd3.data(), odd3.size(), 2u, &r, &g, &b);
  EXPECT_EQ(r, 200u);
  EXPECT_EQ(g, 200u);
  EXPECT_EQ(b, 200u);

  // Width = 1 YUYV (2 bytes/row) uses neutral chroma safely without OOB read.
  const std::vector<uint8_t> odd1 = {75u, 200u};
  SampleYuyvPixelRgb(odd1.data(), odd1.size(), 0u, &r, &g, &b);
  EXPECT_EQ(r, 75u);
  EXPECT_EQ(g, 75u);
  EXPECT_EQ(b, 75u);
}

TEST(CameraRunnerHardeningTest,
     AttachSourceResetsStartedNsCustomFirstRetrySingleStallDisconnectAndBoundedRecovery) {
  class ControlledFakeSource final : public CameraSource {
   public:
    explicit ControlledFakeSource(std::string dev_id, bool start_connected = true,
                                  bool recovering = false)
        : dev_id_(std::move(dev_id)),
          connected_(start_connected),
          recovering_(recovering) {}
    uint32_t camera_id() const override { return 1; }
    std::string device_id() const override { return dev_id_; }
    std::string name() const override { return dev_id_; }
    std::vector<CameraMode> SupportedModes() const override { return {mode_}; }
    CameraMode CurrentMode() const override { return mode_; }
    CameraMode RequestedMode() const override { return mode_; }
    CameraMode NegotiatedMode() const override { return mode_; }
    bool SetMode(const CameraMode& m) override {
      mode_ = m;
      return true;
    }
    CameraControls GetControls() const override { return controls_; }
    bool SetControls(const CameraControls& c) override {
      controls_ = c;
      return true;
    }
    void SetFrameCallback(FrameCallback cb) override { frame_cb_ = std::move(cb); }
    void SetConnectionCallback(ConnectionCallback cb) override {
      conn_cb_ = std::move(cb);
    }
    bool Start() override {
      running_.store(true, std::memory_order_release);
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
      return running_.load(std::memory_order_acquire) &&
             connected_.load(std::memory_order_acquire);
    }
    bool IsRecovering() const override {
      return recovering_.load(std::memory_order_acquire);
    }

   private:
    std::string dev_id_;
    CameraMode mode_{320, 240, 30.0, PixelFormat::kGray8};
    CameraControls controls_{};
    FrameCallback frame_cb_;
    ConnectionCallback conn_cb_;
    std::atomic<bool> running_{false};
    std::atomic<bool> connected_{true};
    std::atomic<bool> recovering_{false};
  };

  // 1. AttachSource() after long elapsed time must NOT immediately report
  //    IsStalled(), and SetEnabled(false -> true) must reset stall grace.
  std::atomic<int64_t> fake_clock_ns{10LL * kNsPerS};
  CameraRunner::Config cfg;
  cfg.clock_fn = [&]() { return fake_clock_ns.load(std::memory_order_acquire); };
  cfg.manage_source_reconnect = true;
  cfg.frame_timeout_ns = 500LL * kNsPerMs;
  cfg.first_frame_timeout_ns = 2LL * kNsPerS;
  cfg.first_retry_ns = 25LL * kNsPerMs;
  cfg.max_retry_ns = 50LL * kNsPerMs;
  int factory_calls = 0;
  std::vector<std::pair<ConnectionState, std::string>> conn_events;
  cfg.source_factory =
      [&](const CameraSourceConfig&) -> std::unique_ptr<CameraSource> {
    ++factory_calls;
    if (factory_calls == 1) {
      return nullptr;  // fail once to verify custom 25 ms retry delay
    }
    return std::make_unique<ControlledFakeSource>(
        "fake-" + std::to_string(factory_calls), /*start_connected=*/true,
        /*recovering=*/false);
  };

  CameraRunner runner(std::move(cfg));
  runner.SetOnConnectionEvent([&](ConnectionState st, std::string_view msg) {
    conn_events.emplace_back(st, std::string(msg));
  });

  // Advance clock 10 minutes after construction before attaching a new source.
  fake_clock_ns.store(610LL * kNsPerS, std::memory_order_release);
  ASSERT_TRUE(runner.AttachSource(
      std::make_unique<ControlledFakeSource>("reattached", true, false),
      /*start_if_enabled=*/true));
  EXPECT_FALSE(runner.IsStalled(fake_clock_ns.load()));

  // Disable -> advance 10 s -> re-enable: must NOT immediately report stalled.
  runner.SetEnabled(false);
  fake_clock_ns.fetch_add(10LL * kNsPerS, std::memory_order_acq_rel);
  runner.SetEnabled(true);
  EXPECT_FALSE(runner.IsStalled(fake_clock_ns.load()));

  // 2. Connect, then stall past first_frame_timeout_ns -> MUST emit exactly ONE
  //    kDisconnected event (no duplicate "capture stopped").
  runner.RunStepOnce(fake_clock_ns.load());
  conn_events.clear();
  fake_clock_ns.fetch_add(3LL * kNsPerS, std::memory_order_acq_rel);
  runner.RunStepOnce(fake_clock_ns.load());
  int disconnected_count = 0;
  for (const auto& [st, _] : conn_events) {
    if (st == ConnectionState::kDisconnected) ++disconnected_count;
  }
  EXPECT_EQ(disconnected_count, 1);

  // 3. Custom first_retry_ns (25 ms) must be respected instead of 100 ms:
  //    factory_calls == 1 happened above (returning nullptr); advancing 30 ms
  //    must trigger attempt #2!
  EXPECT_EQ(factory_calls, 1);
  fake_clock_ns.fetch_add(30LL * kNsPerMs, std::memory_order_acq_rel);
  runner.RunStepOnce(fake_clock_ns.load());
  EXPECT_EQ(factory_calls, 2);

  // 4. Source permanently wedged in IsRecovering() == true must time out after
  //    kDefaultMaxRecoveryGraceNs instead of looping forever.
  ASSERT_TRUE(runner.AttachSource(
      std::make_unique<ControlledFakeSource>("stuck-rec", false, true), true));
  runner.RunStepOnce(fake_clock_ns.load());
  EXPECT_TRUE(runner.HasSource());
  fake_clock_ns.fetch_add(kDefaultMaxRecoveryGraceNs + kNsPerS,
                          std::memory_order_acq_rel);
  runner.RunStepOnce(fake_clock_ns.load());
  EXPECT_EQ(factory_calls, 3);  // Tore down stuck-rec and recreated via factory

  // 5. SyntheticCameraSource::SetMode rejects NaN/non-positive FPS and
  //    Start()/Stop() stress never crashes.
  SyntheticCameraSource::Options sopts;
  sopts.source.width = 160;
  sopts.source.height = 120;
  sopts.source.fps = 30.0;
  sopts.rasterize = false;
  SyntheticCameraSource syn(sopts);
  EXPECT_FALSE(syn.SetMode(CameraMode{160, 120,
                                      std::numeric_limits<double>::quiet_NaN(),
                                      PixelFormat::kGray8}));
  EXPECT_FALSE(syn.SetMode(CameraMode{160, 120, 0.0, PixelFormat::kGray8}));
  EXPECT_FALSE(syn.SetMode(CameraMode{160, 120, -15.0, PixelFormat::kGray8}));
  for (int i = 0; i < 10; ++i) {
    std::thread t1([&]() { syn.Start(); });
    std::thread t2([&]() { syn.Stop(); });
    t1.join();
    t2.join();
  }
  syn.Stop();
}

TEST(ProductionCoreHardeningTest,
     Wave4DedupPersistenceCalibrationHistoriesBlurAeAndReplay) {
  // 1. AprilTagStage deduplicates duplicate tag_id detections so a single tag
  //    detected twice cannot bypass reject_single_tag_poses!
  {
    const FieldLayout layout = MakeDefaultDemoFieldLayout(kFrcAprilTagSizeM);
    const auto cam = gpu_apriltags::CameraModel::make_pinhole(
        600.0, 600.0, 320.0, 240.0, 640, 480);
    const auto ext =
        CameraExtrinsics::FromXyzYprDeg(0.20, 0.0, 0.40, 0.0, 0.0, 0.0);
    const auto T_robot = MakeFieldRobotPose(2.5, 4.0, 0.0);
    const auto T_cam_field =
        T_robot.compose(ext.ToRobotFromCamera()).inverse();
    const FieldTag* t1 = layout.FindTag(1);
    ASSERT_NE(t1, nullptr);
    const auto T_cam_tag = T_cam_field.compose(t1->T_field_tag_at);
    const double h = 0.5 * t1->tag_size_m;
    const std::array<gpu_apriltags::Vec3, 4> tag_pts = {{
        {-h, h, 0.0},
        {h, h, 0.0},
        {h, -h, 0.0},
        {-h, -h, 0.0},
    }};
    TagDetection det;
    det.tag_id = 1;
    det.family = "tag36h11";
    det.hamming = 0;
    det.decision_margin = 60.0;
    for (size_t i = 0; i < 4; ++i) {
      const auto pr = cam.project(T_cam_tag.transform_point(tag_pts[i]));
      ASSERT_TRUE(pr.valid);
      det.corners_px[i] = {pr.u, pr.v};
    }

    class DupTagBackend final : public DetectorBackend {
     public:
      explicit DupTagBackend(TagDetection d) : det_(std::move(d)) {}
      std::string name() const override { return "dup-stub"; }
      bool is_gpu() const override { return false; }
      void UpdateSettings(const DetectorSettings&) override {}
      BackendDetectionOutput Detect(
          const uint8_t*, uint32_t, uint32_t, uint32_t,
          const gpu_apriltags::CameraModel&) override {
        TagDetection weaker = det_;
        weaker.decision_margin = 30.0;
        return BackendDetectionOutput{.tags = {weaker, det_}};
      }

     private:
      TagDetection det_;
    };

    PipelineConfig pcfg;
    pcfg.camera_model = cam;
    pcfg.extrinsics = ext;
    pcfg.layout = layout;
    pcfg.calibrated = true;
    pcfg.detector.reject_single_tag_poses = true;
    VisionPipeline pipe(pcfg, std::make_shared<DupTagBackend>(det));
    FrameMetadata fm;
    fm.width = 640;
    fm.height = 480;
    fm.stride = 640;
    fm.format = PixelFormat::kGray8;
    fm.capture_time_ns = 10LL * kNsPerS;
    const Frame frame =
        Frame::Owned(fm, std::vector<uint8_t>(640u * 480u, 128u));
    const FrameResult r = pipe.ProcessFrame(frame);
    EXPECT_FALSE(r.pose.valid);
    EXPECT_EQ(r.pose_trust, "single_tag_rejected");
    ASSERT_EQ(r.tags.size(), 2u);
    EXPECT_EQ(r.tags[0].reject_reason, "duplicate_tag_id");
  }

  // 2. CpuAprilTagBackend rejects undersized stride < width safely.
  {
    auto cpu = CreateCpuAprilTagBackend(DetectorSettings{});
    std::vector<uint8_t> small(64, 0);
    const auto cam = gpu_apriltags::CameraModel::make_pinhole(
        400.0, 400.0, 32.0, 32.0, 64, 64);
    const auto out = cpu->Detect(small.data(), 64, 64, /*stride=*/32, cam);
    EXPECT_TRUE(out.tags.empty());
  }

  // 3. Persistence fail-closed checks: NaN/unknown cal quality, non-string
  //    distortion_model, non-zero pinhole distortion, duplicate stage id,
  //    invalid nt4 host/prefix, and >UINT32_MAX sample_count.
  {
    CalibrationRecord bad_cal;
    bad_cal.quality_label = "Good";
    bad_cal.reproj_error_px = std::numeric_limits<double>::quiet_NaN();
    EXPECT_TRUE(IsPoorCalibrationQuality(bad_cal));
    bad_cal.reproj_error_px = 0.20;
    bad_cal.quality_label = "BogusLabel";
    EXPECT_TRUE(IsPoorCalibrationQuality(bad_cal));

    gpu_apriltags::CameraModel cm;
    std::string err;
    EXPECT_FALSE(CameraModelFromJson(
        nlohmann::json{{"width", 640},
                       {"height", 480},
                       {"fx", 500},
                       {"fy", 500},
                       {"cx", 320},
                       {"cy", 240},
                       {"distortion_model", 123}},
        &cm, &err));
    EXPECT_FALSE(CameraModelFromJson(
        nlohmann::json{{"width", 640},
                       {"height", 480},
                       {"fx", 500},
                       {"fy", 500},
                       {"cx", 320},
                       {"cy", 240},
                       {"distortion_model", "pinhole"},
                       {"k1", 0.25}},
        &cm, &err));

    VisionConfig vc;
    EXPECT_FALSE(ImportJsonString(
        R"({"cameras":{"cam0":{"pipeline_stages":[{"id":"dup","kind":"apriltag","enabled":true},{"id":"dup","kind":"color","enabled":true}]}}})",
        &vc, &err));
    EXPECT_FALSE(ImportJsonString(
        R"({"nt4":{"server_host":"bad host"}})", &vc, &err));
    EXPECT_FALSE(ImportJsonString(
        R"({"nt4":{"table_prefix":"no-leading-slash"}})", &vc, &err));
    EXPECT_FALSE(ImportJsonString(
        R"({"nt4":{"table_prefix":"/vision/"}})", &vc, &err));
  }

  // 4. CalibrationSession::Start rejects invalid dims, unknown board_type,
  //    unknown aruco_dictionary, and min_cells_covered > 9; AddTagDetectionsSample
  //    rejects image-based boards.
  {
    CalibrationSession sess;
    CalibrationSessionOptions bad_dim;
    bad_dim.width = 0;
    bad_dim.height = 480;
    EXPECT_THROW(sess.Start(bad_dim), std::invalid_argument);

    CalibrationSessionOptions bad_board;
    bad_board.width = 640;
    bad_board.height = 480;
    bad_board.board_type = "hexagonal_magic";
    EXPECT_THROW(sess.Start(bad_board), std::invalid_argument);

    CalibrationSessionOptions bad_cells;
    bad_cells.width = 640;
    bad_cells.height = 480;
    bad_cells.min_cells_covered = 10;
    EXPECT_THROW(sess.Start(bad_cells), std::invalid_argument);

    CalibrationSessionOptions bad_dict;
    bad_dict.width = 640;
    bad_dict.height = 480;
    bad_dict.board_type = "charuco";
    bad_dict.aruco_dictionary = "NOT_A_DICT";
    EXPECT_THROW(sess.Start(bad_dict), std::invalid_argument);

    CalibrationSessionOptions cb_opts;
    cb_opts.width = 640;
    cb_opts.height = 480;
    cb_opts.board_type = "checkerboard";
    sess.Start(cb_opts);
    const auto tag_res = sess.AddTagDetectionsSample({}, 1000LL);
    EXPECT_FALSE(tag_res.accepted);
  }

  // 5. History buffers handle extreme int64 timestamp deltas without UB;
  //    GyroHistoryBuffer wraps yaw, rejects absurd yaw_rate, and validates sigmas.
  {
    GyroHistoryBuffer gh;
    gh.AddSample(1000LL, 3.0 * kPi, 100.0);  // absurd yaw_rate -> rejected
    EXPECT_TRUE(gh.empty());
    gh.AddSample(std::numeric_limits<int64_t>::max() - 10, 0.5, 0.1);
    EXPECT_FALSE(
        gh.InterpolateYaw(std::numeric_limits<int64_t>::min() + 10).has_value());
    EXPECT_FALSE(gh.Interpolate(std::numeric_limits<int64_t>::max() - 10,
                                kDefaultGyroMaxAgeNs, 0.0)
                     .has_value());
    EXPECT_FALSE(gh.Interpolate(std::numeric_limits<int64_t>::max() - 10,
                                kDefaultGyroMaxAgeNs,
                                std::numeric_limits<double>::quiet_NaN())
                     .has_value());

    PoseHistoryBuffer ph;
    ASSERT_TRUE(ph.AddSample(std::numeric_limits<int64_t>::max() - 10,
                             Pose3d{}));
    EXPECT_FALSE(
        ph.Interpolate(std::numeric_limits<int64_t>::min() + 10).has_value());

    ChassisVelocityHistoryBuffer cvh;
    ASSERT_TRUE(cvh.AddSample(std::numeric_limits<int64_t>::max() - 10, 1.0,
                              0.0, 0.0));
    EXPECT_FALSE(
        cvh.Interpolate(std::numeric_limits<int64_t>::min() + 10).has_value());
  }

  // 6. BlurCappedExposureController handles huge current.exposure_ms without UB.
  {
    BlurCappedExposureController ae;
    FrameMetadata fm;
    fm.width = 64;
    fm.height = 48;
    fm.stride = 64;
    fm.format = PixelFormat::kGray8;
    const Frame f = Frame::Owned(fm, std::vector<uint8_t>(64u * 48u, 40u));
    CameraControls cur;
    cur.blur_capped_ae = true;
    cur.exposure_ms = 1e30;
    cur.max_auto_exposure_ms = 4.0;
    ControlCapabilities caps;
    caps.manual_exposure_supported = true;
    caps.min_exposure_ms = 0.2;
    caps.max_exposure_ms = 20.0;
    const auto next = ae.Step(f, cur, caps, 10LL * kNsPerS);
    ASSERT_TRUE(next.has_value());
    EXPECT_LE(next->exposure_ms, 4.0);
  }

  // 7. RecordedCameraSource rejects path traversal in timestamps.csv and
  //    fast-forwards huge looping DeliverUntil jumps without hanging.
  {
    const auto rec_dir = UniqueTestTempDir("wave4_replay_test");
    std::filesystem::remove_all(rec_dir);
    std::filesystem::create_directories(rec_dir);
    {
      std::ofstream csv(rec_dir / "timestamps.csv");
      csv << "file,pts_ns\n../evil.bmp,1000000\n";
    }
    std::string err;
    EXPECT_TRUE(DiscoverRecordedCameras(rec_dir, &err).empty());
    EXPECT_FALSE(err.empty());

    // Valid 1-frame looping replay with a 10-year manual clock jump must finish
    // instantaneously via O(1) fast-forward.
    const std::vector<uint8_t> gray(16u * 16u, 90u);
    const std::vector<uint8_t> bmp = EncodeGray8Bmp(gray.data(), 16, 16, 16);
    {
      std::ofstream bf(rec_dir / "f0.bmp", std::ios::binary);
      bf.write(reinterpret_cast<const char*>(bmp.data()),
               static_cast<std::streamsize>(bmp.size()));
      std::ofstream csv(rec_dir / "timestamps.csv");
      csv << "file,pts_ns\nf0.bmp,1000000000\n";
    }
    CameraSourceConfig sc;
    sc.device_path = rec_dir.string();
    sc.width = 16;
    sc.height = 16;
    sc.fps = 30.0;
    RecordedCameraSource::Options ropts;
    ropts.pacing = RecordedCameraSource::Pacing::kManual;
    ropts.loop = true;
    RecordedCameraSource rsrc(sc, ropts);
    int delivered_cb = 0;
    rsrc.SetFrameCallback([&](Frame) { ++delivered_cb; });
    ASSERT_TRUE(rsrc.Start());
    EXPECT_EQ(rsrc.DeliverUntil(10LL * kNsPerS, 1), 1u);
    // Jump ahead 1 year -> must fast-forward loop_count in O(1) without hanging.
    const int64_t one_year_ns = 365LL * 24LL * 3600LL * kNsPerS;
    EXPECT_LE(rsrc.DeliverUntil(10LL * kNsPerS + one_year_ns, 4), 4u);
    EXPECT_GT(rsrc.loop_count(), 1000u);
    rsrc.Stop();
    std::filesystem::remove_all(rec_dir);
  }
}

TEST(ProductionCoreTest,
     Wave6DuplicateStageIdInvalidFrameStallFlickerRecoveryAndNtHost) {
  // 1. VisionPipeline::ConfigureStagesFromSpecs rejects duplicate stage IDs.
  {
    PipelineConfig cfg;
    cfg.camera_model =
        gpu_apriltags::CameraModel::make_pinhole(600.0, 600.0, 320.0, 240.0, 640, 480);
    cfg.extrinsics = CameraExtrinsics{0.0, 0.0, 0.5, 0.0, 0.0, 0.0};
    VisionPipeline pipe(cfg);
    PipelineStageSpec s1;
    s1.id = "same_id";
    s1.kind = "color";
    s1.enabled = true;
    PipelineStageSpec s2;
    s2.id = "same_id";
    s2.kind = "color";
    s2.enabled = true;
    std::string err;
    EXPECT_FALSE(pipe.ConfigureStagesFromSpecs({s1, s2}, &err));
    EXPECT_NE(err.find("duplicate pipeline stage id"), std::string::npos);
  }

  // 2. CameraRunner rejects truncated/invalid frames without resetting stall timer,
  //    and caps recovery grace even when IsRecovering() flickers false between retries.
  {
    class FlickerRecoverSource final : public CameraSource {
     public:
      uint32_t camera_id() const override { return 1; }
      std::string device_id() const override { return "flicker-dev"; }
      std::string name() const override { return "flicker"; }
      std::string stable_key() const override { return "flicker-key"; }
      std::string usb_port() const override { return "usb-flicker"; }
      std::vector<CameraMode> SupportedModes() const override {
        return {CurrentMode()};
      }
      CameraMode CurrentMode() const override {
        return {64, 64, 30.0, PixelFormat::kGray8};
      }
      bool SetMode(const CameraMode&) override { return true; }
      CameraControls GetControls() const override { return {}; }
      bool SetControls(const CameraControls&) override { return true; }
      void SetFrameCallback(FrameCallback cb) override { cb_ = std::move(cb); }
      void SetConnectionCallback(ConnectionCallback) override {}
      bool Start() override {
        running_ = true;
        return true;
      }
      void Stop() override { running_ = false; }
      bool IsRunning() const override { return running_; }
      bool IsConnected() const override { return connected_; }
      bool IsRecovering() const override { return recovering_; }

      void PushInvalidFrame() {
        FrameMetadata meta;
        meta.width = 64;
        meta.height = 64;
        meta.stride = 64;
        meta.format = PixelFormat::kGray8;
        meta.capture_time_ns = 1'000'000'000LL;
        meta.sequence_number = 1;
        // Truncated 10-byte buffer for 64x64 Gray8 -> !holds_image().
        uint8_t tiny[10]{};
        if (cb_) cb_(Frame::Borrowed(meta, tiny, sizeof(tiny)));
      }

      bool running_{false};
      bool connected_{false};
      bool recovering_{true};
      FrameCallback cb_;
    };

    int64_t fake_now_ns = 10'000'000'000LL;
    int factory_calls = 0;
    FlickerRecoverSource* raw_src = nullptr;

    CameraRunner::Config rcfg;
    rcfg.manage_source_reconnect = true;
    rcfg.clock_fn = [&]() { return fake_now_ns; };
    rcfg.source_factory = [&](const CameraSourceConfig&) {
      ++factory_calls;
      auto s = std::make_unique<FlickerRecoverSource>();
      raw_src = s.get();
      return s;
    };
    CameraRunner runner(std::move(rcfg));
    // First step opens the source via factory (returns false because no frame is ready).
    (void)runner.RunStepOnce(fake_now_ns);
    ASSERT_EQ(factory_calls, 1);
    ASSERT_NE(raw_src, nullptr);

    // Invalid/truncated frames must NOT advance frames_captured or last_frame_rx_ns.
    const int64_t rx_before = runner.last_frame_rx_ns();
    fake_now_ns += 500'000'000LL;
    raw_src->PushInvalidFrame();
    EXPECT_EQ(runner.frames_captured(), 0u);
    EXPECT_EQ(runner.last_frame_rx_ns(), rx_before);

    // First step while recovering_ == true starts the recovery grace clock at t1.
    const int64_t t1_ns = fake_now_ns + 500'000'000LL;
    fake_now_ns = t1_ns;
    (void)runner.RunStepOnce(fake_now_ns);
    ASSERT_TRUE(runner.HasSource());

    // Simulate brief flicker where recovering_ == false while still disconnected
    // (< first_frame_timeout_ns so connect timeout does not fire). Without the
    // Wave 6 fix, this resets recovery_started_ns to 0.
    raw_src->recovering_ = false;
    fake_now_ns = t1_ns + 1'000'000'000LL;
    (void)runner.RunStepOnce(fake_now_ns);
    ASSERT_TRUE(runner.HasSource());

    // Flip recovering_ back to true at t1 + 2 s, then jump to t1 + 15 s
    // (exactly kDefaultMaxRecoveryGraceNs after t1, but only 13 s after t1 + 2 s).
    raw_src->recovering_ = true;
    fake_now_ns = t1_ns + 2'000'000'000LL;
    (void)runner.RunStepOnce(fake_now_ns);
    ASSERT_TRUE(runner.HasSource());

    fake_now_ns = t1_ns + kDefaultMaxRecoveryGraceNs;
    (void)runner.RunStepOnce(fake_now_ns);
    // Recovery timeout must have triggered stall, torn down the wedged source,
    // and reopened a fresh source instance via the factory.
    EXPECT_GE(runner.GetStats().stalls, 1u);
    EXPECT_EQ(factory_calls, 2);
    runner.Stop();
  }

  // 3. Persistence rejects URI delimiters in nt4.server_host (aligned with --nt-host).
  {
    Nt4Settings parsed;
    std::string err;
    nlohmann::json j = Nt4Settings{}.ToJson();
    j["server_host"] = "10.56.87.2/evil";
    EXPECT_FALSE(Nt4SettingsFromJson(j, &parsed, &err));
    j["server_host"] = "10.56.87.2?q=1";
    EXPECT_FALSE(Nt4SettingsFromJson(j, &parsed, &err));
    j["server_host"] = "10.56.87.2#frag";
    EXPECT_FALSE(Nt4SettingsFromJson(j, &parsed, &err));
  }
}

TEST(SyntheticCameraSourceTest,
     GroundTruthPoseAtMatchesExactCaptureTimestampAndPhaseLocksSharedEpoch) {
  const int64_t shared_epoch = steady_now_ns();
  auto make_opts = [&](uint32_t id, const char* name) {
    SyntheticCameraSource::Options opts;
    opts.source.camera_id = id;
    opts.source.name = name;
    opts.source.width = 320;
    opts.source.height = 180;
    opts.source.fps = 50.0;  // 20 ms period
    opts.rasterize = false;
    opts.trajectory_epoch_ns = shared_epoch;
    // Linear motion in X so every timestamp has a distinct ground-truth pose.
    opts.external_pose_provider = [shared_epoch](int64_t ts_ns) -> std::optional<Pose3d> {
      const double dt_s = static_cast<double>(ts_ns - shared_epoch) * kSecondsPerNs;
      return Pose3d::FromSE3(MakeFieldRobotPose(2.0 + 1.5 * dt_s, 4.0, 0.2 * dt_s, 0.0));
    };
    return opts;
  };

  SyntheticCameraSource src0(make_opts(0, "cam0"));
  SyntheticCameraSource src1(make_opts(1, "cam1"));

  std::mutex mu;
  std::vector<int64_t> ts0;
  std::vector<int64_t> ts1;
  src0.SetFrameCallback([&](const Frame& f) {
    std::lock_guard lk(mu);
    ts0.push_back(f.capture_time_ns());
  });
  src1.SetFrameCallback([&](const Frame& f) {
    std::lock_guard lk(mu);
    ts1.push_back(f.capture_time_ns());
  });

  ASSERT_TRUE(src0.Start());
  // Intentionally stagger src1 startup by ~9 ms (nearly half a 20 ms period).
  std::this_thread::sleep_for(std::chrono::milliseconds(9));
  ASSERT_TRUE(src1.Start());

  const auto deadline =
      std::chrono::steady_clock::now() + std::chrono::seconds(3);
  while (std::chrono::steady_clock::now() < deadline) {
    {
      std::lock_guard lk(mu);
      if (ts0.size() >= 6u && ts1.size() >= 6u) break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  src0.Stop();
  src1.Stop();

  std::lock_guard lk(mu);
  ASSERT_GE(ts0.size(), 6u);
  ASSERT_GE(ts1.size(), 6u);

  // 1. Verify GroundTruthPoseAt matches the exact historical frame timestamp
  //    even after later frames overwrote LatestGroundTruthPose().
  const int64_t older_ts = ts0[1];
  const double expected_x =
      2.0 + 1.5 * static_cast<double>(older_ts - shared_epoch) * kSecondsPerNs;
  const auto gt_at_older = src0.GroundTruthPoseAt(older_ts);
  ASSERT_TRUE(gt_at_older.has_value());
  EXPECT_NEAR(gt_at_older->x_m, expected_x, 1e-4);
  EXPECT_GT(std::abs(src0.LatestGroundTruthPose().x_m - gt_at_older->x_m), 0.05);

  // 2. Verify phase-locked ticks after initial convergence: the last frame of
  //    src1 must be closely aligned to one of src0's frames (not 9 ms out of phase).
  const int64_t last_t1 = ts1.back();
  int64_t min_delta_ns = std::numeric_limits<int64_t>::max();
  for (int64_t t0 : ts0) {
    min_delta_ns = std::min(min_delta_ns, std::abs(last_t1 - t0));
  }
  EXPECT_LT(min_delta_ns, 6LL * kNsPerMs);
}

TEST(AprilTagStageTest,
     StoresExactImuYawInfoAndGatesBiasedGyroOnMultiTagSolve) {
  const FieldLayout layout = MakeDefaultDemoFieldLayout();
  const auto cam = gpu_apriltags::CameraModel::make_pinhole(
      760.0, 760.0, 640.0, 360.0, 1280, 720);
  const auto ext =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.45, 0.0, -5.0, 0.0);
  const auto T_true = MakeFieldRobotPose(2.5, 4.0, 0.0, 0.0);

  std::vector<uint8_t> gray;
  ASSERT_GE(RenderFieldTagsGray8(layout, cam, ext, T_true, gray).size(), 2u);

  PipelineConfig pcfg;
  pcfg.detector.backend = "cpu";
  pcfg.camera_model = cam;
  pcfg.extrinsics = ext;
  pcfg.layout = layout;
  VisionPipeline pipe(pcfg);

  FrameMetadata meta;
  meta.width = 1280;
  meta.height = 720;
  meta.stride = 1280;
  meta.format = PixelFormat::kGray8;
  meta.capture_time_ns = steady_now_ns();
  const Frame frame = Frame::Borrowed(meta, gray.data(), gray.size());

  // 1. Consistent IMU prior: used_imu_prior=true and exact Fisher info recorded.
  const auto consistent_imu =
      gpu_apriltags::ImuPrior::make_planar_floor_heading(
          /*yaw_rad=*/0.005, /*sigma_yaw_rad=*/0.05);
  const auto res_ok = pipe.ProcessFrame(frame, &consistent_imu);
  ASSERT_TRUE(res_ok.pose.valid);
  EXPECT_TRUE(res_ok.pose.used_imu_prior);
  ASSERT_TRUE(res_ok.pose.imu_yaw_info_rad_inv2.has_value());
  EXPECT_NEAR(*res_ok.pose.imu_yaw_info_rad_inv2, 1.0 / (0.05 * 0.05), 25.0);

  // 2. Strongly biased IMU prior (15 deg off, tight 0.015 rad sigma): must be
  //    gated out on multi-tag solve so pose stays accurate to visual truth.
  const auto biased_imu = gpu_apriltags::ImuPrior::make_planar_floor_heading(
      /*yaw_rad=*/15.0 * kDegToRad, /*sigma_yaw_rad=*/0.015);
  const auto res_gated = pipe.ProcessFrame(frame, &biased_imu);
  ASSERT_TRUE(res_gated.pose.valid);
  EXPECT_FALSE(res_gated.pose.used_imu_prior);
  EXPECT_FALSE(res_gated.pose.imu_yaw_info_rad_inv2.has_value());
  EXPECT_NEAR(res_gated.pose.pose_2d.x_m, 2.5, 0.03);
  EXPECT_NEAR(res_gated.pose.pose_2d.y_m, 4.0, 0.03);
  EXPECT_NEAR(res_gated.pose.pose_2d.yaw_rad, 0.0, 0.02);
}

}  // namespace
}  // namespace vision
