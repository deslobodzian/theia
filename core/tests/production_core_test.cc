#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <gtest/gtest.h>
#include <mutex>
#include <random>
#include <thread>
#include <vector>

#include "core/calibration_session.hpp"
#include "core/capture/camera_factory.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "core/gyro_history.hpp"
#include "core/persistence.hpp"
#include "core/recording.hpp"
#include "core/system_health.hpp"
#if defined(__APPLE__)
#include "core/capture/uvc_macos.hpp"
#endif

namespace vision {
namespace {

constexpr double kPi = 3.14159265358979323846;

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
  std::normal_distribution<double> noise(0.0, noise_sigma_px);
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

  const auto tmp_dir =
      std::filesystem::temp_directory_path() / "vision_persistence_test";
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
  ASSERT_EQ(loaded.cameras.size(), 1u);

  const auto& lcam = loaded.cameras.at("usb-macmini-port1");
  EXPECT_EQ(lcam.name, "front-left");
  EXPECT_EQ(lcam.requested_mode.width, 1280u);
  EXPECT_DOUBLE_EQ(lcam.controls.exposure_ms, 3.5);
  EXPECT_DOUBLE_EQ(lcam.stream.scale, 0.5);
  EXPECT_FALSE(lcam.stream.enabled);
  EXPECT_NEAR(lcam.extrinsics.x_m, 0.26, 1e-9);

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

  // Quality label thresholds
  EXPECT_EQ(QualityLabelFromReprojError(0.10), "Good");
  EXPECT_EQ(QualityLabelFromReprojError(0.349), "Good");
  EXPECT_EQ(QualityLabelFromReprojError(0.35), "Fair");
  EXPECT_EQ(QualityLabelFromReprojError(0.799), "Fair");
  EXPECT_EQ(QualityLabelFromReprojError(0.80), "Poor");
  EXPECT_EQ(QualityLabelFromReprojError(2.50), "Poor");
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
  EXPECT_LT(solved.record.reproj_error_px, 0.35);
  EXPECT_EQ(solved.record.quality_label, "Good");
  EXPECT_FALSE(solved.record.timestamp_iso.empty());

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
    T.t = {((i % 3) - 1) * 0.3, (((i / 3) % 3) - 1) * 0.18, 1.1 + 0.15 * (i % 3)};
    const auto s = ProjectBoardSample(board, pinhole, T, 2.2, rng);
    ASSERT_TRUE(noisy_sess.AddFrameSample(s).accepted);
  }
  const auto noisy_res = noisy_sess.Solve();
  ASSERT_TRUE(noisy_res.success);
  EXPECT_GE(noisy_res.record.reproj_error_px, 0.80);
  EXPECT_EQ(noisy_res.record.quality_label, "Poor");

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
      { 0.00,  0.00, 1.35,   0.0,   0.0,  0.0},
      {-0.35, -0.18, 1.35,  18.0,  22.0,  4.0},
      { 0.35, -0.18, 1.35,  18.0, -22.0, -4.0},
      {-0.35,  0.18, 1.35, -18.0,  22.0, -4.0},
      { 0.35,  0.18, 1.35, -18.0, -22.0,  4.0},
      { 0.00, -0.22, 1.50,  24.0,   0.0,  5.0},
      { 0.00,  0.22, 1.50, -24.0,   0.0, -5.0},
      {-0.42,  0.00, 1.55,   0.0,  26.0,  3.0},
      { 0.42,  0.00, 1.55,   0.0, -26.0, -3.0},
      { 0.00,  0.00, 1.95,  16.0, -18.0,  8.0},
      {-0.22, -0.12, 1.10, -16.0,  20.0, -6.0},
      { 0.22,  0.12, 1.10,  16.0, -20.0,  6.0},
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
  FieldLayout layout_2026;
  std::string err;
  ASSERT_TRUE(LoadFieldLayoutFromFile("core/data/2026-rebuilt-welded.json",
                                      0.1651, &layout_2026, &err))
      << err;

  for (const auto& layout :
       {MakeDefaultDemoFieldLayout(0.1651), layout_2026}) {
    const int64_t epoch = steady_now_ns();
    const auto rig = MakeDemoRigOptions(layout, 1280, 720, 30.0, 4, epoch);
    ASSERT_EQ(rig.size(), 4u);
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
    const auto res = pipe.ProcessFrame(f);
    ASSERT_TRUE(res.success);
    ASSERT_TRUE(res.pose.valid);
    EXPECT_EQ(res.pose_trust, "multi_tag");
    EXPECT_FALSE(res.is_single_tag);
    EXPECT_TRUE(res.unknown_tag_ids.empty());
    EXPECT_GE(res.frame_age_ms, 0.0);
    EXPECT_LT(res.frame_age_ms, 500.0);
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
    for (const std::string& backend : {"cpu", "auto"}) {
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
}

TEST(RecordingTest, ThreadSafePruneStartupScanAndDelete) {
  const auto tmp_dir =
      std::filesystem::temp_directory_path() / "vision_rec_prune_test";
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

}  // namespace
}  // namespace vision
