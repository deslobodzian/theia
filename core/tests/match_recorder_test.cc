#include "core/match_recorder.hpp"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "core/detector.hpp"
#include "core/fms_state.hpp"
#include "core/frame.hpp"
#include "core/persistence.hpp"
#include "core/time.hpp"
#include "core/video_track_writer.hpp"

namespace vision {
namespace {

std::filesystem::path UniqueTempDir(const std::string& prefix) {
  const auto now_ns = steady_now_ns();
  auto dir = std::filesystem::temp_directory_path() /
             (prefix + "_" + std::to_string(now_ns));
  std::error_code ec;
  std::filesystem::remove_all(dir, ec);
  std::filesystem::create_directories(dir, ec);
  return dir;
}

std::shared_ptr<Frame> MakeSyntheticFrame(uint32_t w, uint32_t h,
                                          PixelFormat fmt, int64_t ts_ns,
                                          uint64_t seq, uint8_t seed) {
  FrameMetadata meta;
  meta.width = w;
  meta.height = h;
  meta.format = fmt;
  meta.stride = w * static_cast<uint32_t>(BytesPerPixel(fmt));
  meta.capture_time_ns = ts_ns;
  meta.raw_timestamp_ns = ts_ns;
  meta.sequence_number = seq;
  std::vector<uint8_t> pixels(static_cast<size_t>(meta.stride) * h);
  for (uint32_t y = 0; y < h; ++y) {
    for (uint32_t x = 0; x < meta.stride; ++x) {
      pixels[static_cast<size_t>(y) * meta.stride + x] =
          static_cast<uint8_t>((x + y + seed) & 0xFFu);
    }
  }
  return std::make_shared<Frame>(Frame::Owned(meta, std::move(pixels)));
}

FmsState MakeFms(bool connected, int32_t control_word,
                 std::string event_name = "", int32_t match_type = 0,
                 int32_t match_number = 0, int32_t replay_number = 0,
                 bool is_red = false) {
  FmsState f;
  f.connected = connected;
  f.control_word = control_word;
  f.event_name = std::move(event_name);
  f.match_type = match_type;
  f.match_number = match_number;
  f.replay_number = replay_number;
  f.is_red_alliance = is_red;
  return f;
}

std::set<std::string> ParseTopLevelMp4Boxes(const std::filesystem::path& path) {
  std::set<std::string> boxes;
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) return boxes;
  std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)),
                            std::istreambuf_iterator<char>());
  size_t off = 0;
  while (off + 8 <= data.size()) {
    uint64_t sz = (static_cast<uint64_t>(data[off + 0]) << 24) |
                  (static_cast<uint64_t>(data[off + 1]) << 16) |
                  (static_cast<uint64_t>(data[off + 2]) << 8) |
                  static_cast<uint64_t>(data[off + 3]);
    std::string fourcc(reinterpret_cast<const char*>(&data[off + 4]), 4);
    boxes.insert(fourcc);
    if (sz == 1 && off + 16 <= data.size()) {
      sz = 0;
      for (size_t i = 0; i < 8; ++i) {
        sz = (sz << 8) | data[off + 8 + i];
      }
      if (sz < 16) break;
    } else if (sz == 0) {
      break;
    } else if (sz < 8) {
      break;
    }
    if (sz > data.size() - off) break;
    off += static_cast<size_t>(sz);
  }
  return boxes;
}

class StubFastVideoWriter final : public VideoTrackWriter {
 public:
  bool Open(const std::filesystem::path& path, uint32_t width, uint32_t height,
            double, int, double, std::string* error) override {
    path_ = path;
    width_ = width;
    height_ = height;
    file_ = std::fopen(path.string().c_str(), "wb");
    if (!file_) {
      if (error) *error = "failed to open stub track";
      return false;
    }
    const char hdr[] = "STUBMP4";
    std::fwrite(hdr, 1, sizeof(hdr) - 1, file_);
    std::fflush(file_);
    bytes_ = sizeof(hdr) - 1;
    return true;
  }

  bool WriteFrame(const Frame&, double pts_s, std::string*) override {
    if (!file_) return false;
    const char rec[] = "FRM!";
    std::fwrite(rec, 1, 4, file_);
    if (recorded_pts_by_file_ && recorded_pts_mu_) {
      std::lock_guard lock(*recorded_pts_mu_);
      (*recorded_pts_by_file_)[path_.filename().string()].push_back(pts_s);
    }
    frames_ += 1;
    bytes_ += 4;
    return true;
  }

  explicit StubFastVideoWriter(
      std::mutex* recorded_pts_mu = nullptr,
      std::map<std::string, std::vector<double>>* recorded_pts_by_file = nullptr)
      : recorded_pts_mu_(recorded_pts_mu),
        recorded_pts_by_file_(recorded_pts_by_file) {}

  bool Finalize(std::string*) override {
    if (file_) {
      std::fflush(file_);
      std::fclose(file_);
      file_ = nullptr;
    }
    return true;
  }

  uint32_t output_width() const noexcept override { return width_; }
  uint32_t output_height() const noexcept override { return height_; }
  uint64_t bytes_written() const noexcept override { return bytes_; }
  uint64_t frames_written() const noexcept override { return frames_; }
  std::string codec_name() const override { return "stub_h264"; }
  std::string mime_type() const override { return "video/mp4"; }
  std::string file_extension() const override { return ".mp4"; }
  bool playable_in_browser() const noexcept override { return true; }

 private:
  std::filesystem::path path_;
  FILE* file_{nullptr};
  uint32_t width_{0};
  uint32_t height_{0};
  uint64_t frames_{0};
  uint64_t bytes_{0};
  std::mutex* recorded_pts_mu_{nullptr};
  std::map<std::string, std::vector<double>>* recorded_pts_by_file_{nullptr};
};

TEST(FmsStateTest, ControlWordBitsLabelsSanitizationAndJson) {
  // Disconnected state fails closed on all control bits.
  const FmsState disc = MakeFms(false, kFmsControlEnabledBit |
                                           kFmsControlFmsAttachedBit |
                                           kFmsControlDsAttachedBit);
  EXPECT_FALSE(disc.enabled());
  EXPECT_FALSE(disc.fms_attached());
  EXPECT_FALSE(disc.ds_attached());
  EXPECT_EQ(disc.MatchTypeLabel(), "None");
  EXPECT_EQ(disc.MatchLabel(), "");

  const FmsState q42 =
      MakeFms(true,
              kFmsControlEnabledBit | kFmsControlAutonomousBit |
                  kFmsControlFmsAttachedBit | kFmsControlDsAttachedBit,
              "2026onwin", kFmsMatchTypeQualification, 42, 0, true);
  EXPECT_TRUE(q42.enabled());
  EXPECT_TRUE(q42.autonomous());
  EXPECT_FALSE(q42.test_mode());
  EXPECT_FALSE(q42.e_stopped());
  EXPECT_TRUE(q42.fms_attached());
  EXPECT_TRUE(q42.ds_attached());
  EXPECT_EQ(q42.MatchTypeLabel(), "Qualification");
  EXPECT_EQ(q42.MatchLabel(), "2026onwin Q42");
  EXPECT_EQ(q42.SanitizedFileLabel(), "2026onwin_Q42");

  const FmsState q42_r1 =
      MakeFms(true, kFmsControlFmsAttachedBit, "2026onwin",
              kFmsMatchTypeQualification, 42, 1, false);
  EXPECT_EQ(q42_r1.MatchLabel(), "2026onwin Q42 r1");
  EXPECT_EQ(q42_r1.SanitizedFileLabel(), "2026onwin_Q42_r1");

  const FmsState e11 = MakeFms(true, kFmsControlFmsAttachedBit, "2026onwin",
                               kFmsMatchTypeElimination, 11, 0, true);
  EXPECT_EQ(e11.MatchTypeLabel(), "Elimination");
  EXPECT_EQ(e11.MatchLabel(), "2026onwin E11");

  const FmsState p3 =
      MakeFms(true, kFmsControlDsAttachedBit, "", kFmsMatchTypePractice, 3);
  EXPECT_EQ(p3.MatchTypeLabel(), "Practice");
  EXPECT_EQ(p3.MatchLabel(), "Practice 3");

  const nlohmann::json j = q42.ToJson();
  EXPECT_EQ(j.at("connected"), true);
  EXPECT_EQ(j.at("control_word"), q42.control_word);
  EXPECT_EQ(j.at("enabled"), true);
  EXPECT_EQ(j.at("autonomous"), true);
  EXPECT_EQ(j.at("test_mode"), false);
  EXPECT_EQ(j.at("e_stopped"), false);
  EXPECT_EQ(j.at("fms_attached"), true);
  EXPECT_EQ(j.at("ds_attached"), true);
  EXPECT_EQ(j.at("event_name"), "2026onwin");
  EXPECT_EQ(j.at("match_type"), kFmsMatchTypeQualification);
  EXPECT_EQ(j.at("match_type_label"), "Qualification");
  EXPECT_EQ(j.at("match_number"), 42);
  EXPECT_EQ(j.at("replay_number"), 0);
  EXPECT_EQ(j.at("is_red_alliance"), true);
  EXPECT_EQ(j.at("match_label"), "2026onwin Q42");

  const FmsState rt = FmsState::FromJson(j);
  EXPECT_TRUE(FmsLogicalStateEqual(rt, q42));
}

TEST(MatchRecordingPersistenceTest,
     RoundTripLegacyDefaultsAndFailClosedValidation) {
  MatchRecordingSettings def;
  EXPECT_EQ(def.trigger_mode, "fms_match");
  EXPECT_DOUBLE_EQ(def.target_fps, 30.0);
  EXPECT_EQ(def.bitrate_kbps, 2500);
  EXPECT_EQ(def.max_dimension_px, 1280);
  EXPECT_DOUBLE_EQ(def.stop_grace_s, 12.0);
  EXPECT_DOUBLE_EQ(def.max_duration_s, 300.0);
  EXPECT_DOUBLE_EQ(def.fragment_interval_s, 2.0);
  EXPECT_EQ(def.max_disk_bytes, 10737418240ULL);
  EXPECT_TRUE(def.record_telemetry);

  // Partial merge preserves untouched fields.
  MatchRecordingSettings merged = def;
  std::string err;
  ASSERT_TRUE(MatchRecordingSettingsFromJson(
      nlohmann::json{{"trigger_mode", "any_enabled"}, {"target_fps", 20.0}},
      &merged, &err))
      << err;
  EXPECT_EQ(merged.trigger_mode, "any_enabled");
  EXPECT_DOUBLE_EQ(merged.target_fps, 20.0);
  EXPECT_EQ(merged.bitrate_kbps, 2500);

  // Fail-closed validation rejects every invalid field and leaves out untouched.
  const std::vector<nlohmann::json> bad_cases = {
      nlohmann::json("not_an_object"),
      {{"trigger_mode", "always"}},
      {{"trigger_mode", 123}},
      {{"target_fps", 4.9}},
      {{"target_fps", 60.1}},
      {{"target_fps", std::numeric_limits<double>::quiet_NaN()}},
      {{"bitrate_kbps", 499}},
      {{"bitrate_kbps", 12001}},
      {{"bitrate_kbps", 2500.5}},
      {{"max_dimension_px", 319}},
      {{"max_dimension_px", 1921}},
      {{"stop_grace_s", -0.1}},
      {{"stop_grace_s", 60.1}},
      {{"max_duration_s", 29.0}},
      {{"max_duration_s", 1801.0}},
      {{"fragment_interval_s", 0.4}},
      {{"fragment_interval_s", 5.1}},
      {{"max_disk_bytes", static_cast<int64_t>(kMinMatchRecMaxDiskBytes) - 1}},
      {{"max_disk_bytes", static_cast<uint64_t>(kMaxMatchRecMaxDiskBytes) + 1}},
      {{"max_disk_bytes", -100}},
      {{"record_telemetry", "yes"}},
  };
  const MatchRecordingSettings snapshot = merged;
  for (const auto& bad : bad_cases) {
    EXPECT_FALSE(MatchRecordingSettingsFromJson(bad, &merged, &err))
        << "expected failure for " << bad.dump();
    EXPECT_EQ(merged, snapshot);
  }

  // Full VisionConfig SaveToFile / LoadFromFile round-trip + legacy load.
  const auto tmp = UniqueTempDir("match_rec_persist");
  const auto cfg_path = tmp / "vision_config.json";
  VisionConfig saved;
  saved.match_recording.trigger_mode = "fms_attached";
  saved.match_recording.target_fps = 24.0;
  saved.match_recording.bitrate_kbps = 4000;
  saved.match_recording.max_dimension_px = 960;
  saved.match_recording.stop_grace_s = 15.0;
  saved.match_recording.max_duration_s = 240.0;
  saved.match_recording.fragment_interval_s = 1.5;
  saved.match_recording.max_disk_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
  saved.match_recording.record_telemetry = false;

  ASSERT_TRUE(SaveToFile(cfg_path, saved, &err)) << err;
  VisionConfig loaded;
  ASSERT_TRUE(LoadFromFile(cfg_path, &loaded, &err)) << err;
  EXPECT_EQ(loaded.match_recording, saved.match_recording);

  // Legacy config without match_recording loads defaults cleanly.
  nlohmann::json legacy = ExportJson(saved);
  legacy.erase("match_recording");
  VisionConfig legacy_cfg;
  ASSERT_TRUE(ImportJson(legacy, &legacy_cfg, &err)) << err;
  EXPECT_EQ(legacy_cfg.match_recording, MatchRecordingSettings{});

  // Lenient disk load warns on bad field while keeping valid sibling fields.
  nlohmann::json partial_bad = ExportJson(saved);
  partial_bad["match_recording"]["target_fps"] = 999.0;
  {
    std::ofstream out(cfg_path);
    out << partial_bad.dump(2);
  }
  VisionConfig lenient;
  std::vector<std::string> warnings;
  ASSERT_TRUE(LoadFromFileWithWarnings(cfg_path, &lenient, &warnings, &err))
      << err;
  EXPECT_DOUBLE_EQ(lenient.match_recording.target_fps,
                   kDefaultMatchRecTargetFps);
  EXPECT_EQ(lenient.match_recording.bitrate_kbps, 4000);
  EXPECT_FALSE(warnings.empty());

  std::filesystem::remove_all(tmp);
}

TEST(MatchTriggerControllerTest,
     AllModesAutoTeleopBridgeDebounceAndMaxDurationRearm) {
  MatchTriggerController ctrl;
  MatchRecordingSettings cfg;
  cfg.trigger_mode = "fms_match";
  cfg.stop_grace_s = 12.0;
  cfg.max_duration_s = 60.0;

  constexpr int64_t kSec = kNsPerS;
  int64_t t = 100 * kSec;

  // 1. Enabled without FMS attached does NOT start in fms_match mode.
  auto d = ctrl.Evaluate(cfg, MakeFms(true, kFmsControlEnabledBit), false, "",
                         0, t);
  EXPECT_EQ(d.action, MatchTriggerAction::kNone);

  // 2. FMS attached + Enabled (Auto) -> kStart("fms_match").
  const FmsState fms_auto = MakeFms(
      true, kFmsControlFmsAttachedBit | kFmsControlEnabledBit |
                kFmsControlAutonomousBit);
  d = ctrl.Evaluate(cfg, fms_auto, false, "", 0, t);
  EXPECT_EQ(d.action, MatchTriggerAction::kStart);
  EXPECT_EQ(d.reason, "fms_match");
  const int64_t start_ns = t;

  // 3. Auto -> Disabled gap (8 s < 12 s grace) stays active with countdown.
  const FmsState fms_dis = MakeFms(true, kFmsControlFmsAttachedBit);
  t += 15 * kSec;
  d = ctrl.Evaluate(cfg, fms_dis, true, "fms_match", start_ns, t);
  EXPECT_EQ(d.action, MatchTriggerAction::kNone);
  EXPECT_NEAR(d.grace_remaining_s, 12.0, 1e-6);

  t += 8 * kSec;
  d = ctrl.Evaluate(cfg, fms_dis, true, "fms_match", start_ns, t);
  EXPECT_EQ(d.action, MatchTriggerAction::kNone);
  EXPECT_NEAR(d.grace_remaining_s, 4.0, 1e-6);

  // 4. Teleop enabled resets grace cleanly -> single continuous match!
  const FmsState fms_teleop =
      MakeFms(true, kFmsControlFmsAttachedBit | kFmsControlEnabledBit);
  t += 1 * kSec;
  d = ctrl.Evaluate(cfg, fms_teleop, true, "fms_match", start_ns, t);
  EXPECT_EQ(d.action, MatchTriggerAction::kNone);
  EXPECT_DOUBLE_EQ(d.grace_remaining_s, 0.0);

  // 5. Brief 1.5 s FMS disconnect glitch is debounced (< 2 s).
  const FmsState fms_off = MakeFms(false, 0);
  t += 2 * kSec;
  d = ctrl.Evaluate(cfg, fms_off, true, "fms_match", start_ns, t);
  EXPECT_EQ(d.action, MatchTriggerAction::kNone);
  t += static_cast<int64_t>(1.5 * kSec);
  d = ctrl.Evaluate(cfg, fms_off, true, "fms_match", start_ns, t);
  EXPECT_EQ(d.action, MatchTriggerAction::kNone);
  // FMS returns -> disconnect timer resets.
  t += static_cast<int64_t>(0.2 * kSec);
  d = ctrl.Evaluate(cfg, fms_teleop, true, "fms_match", start_ns, t);
  EXPECT_EQ(d.action, MatchTriggerAction::kNone);

  // 6. Match ends -> disabled >= 12 s -> kStop("fms_disabled_grace_elapsed").
  t += 2 * kSec;
  d = ctrl.Evaluate(cfg, fms_dis, true, "fms_match", start_ns, t);
  EXPECT_EQ(d.action, MatchTriggerAction::kNone);
  t += 12 * kSec;
  d = ctrl.Evaluate(cfg, fms_dis, true, "fms_match", start_ns, t);
  EXPECT_EQ(d.action, MatchTriggerAction::kStop);
  EXPECT_EQ(d.reason, "fms_disabled_grace_elapsed");

  // 7. Max duration stops active auto recording AND suppresses immediate
  //    re-trigger while still enabled, then re-arms after disable.
  const int64_t start2 = t + kSec;
  d = ctrl.Evaluate(cfg, fms_teleop, false, "", 0, start2);
  EXPECT_EQ(d.action, MatchTriggerAction::kStart);
  d = ctrl.Evaluate(cfg, fms_teleop, true, "fms_match", start2,
                    start2 + 60 * kSec);
  EXPECT_EQ(d.action, MatchTriggerAction::kStop);
  EXPECT_EQ(d.reason, "max_duration");
  // Still enabled -> MUST NOT re-trigger immediately.
  d = ctrl.Evaluate(cfg, fms_teleop, false, "", 0, start2 + 61 * kSec);
  EXPECT_EQ(d.action, MatchTriggerAction::kNone);
  // Disabled -> re-arms; next enable starts cleanly.
  d = ctrl.Evaluate(cfg, fms_dis, false, "", 0, start2 + 62 * kSec);
  EXPECT_EQ(d.action, MatchTriggerAction::kNone);
  d = ctrl.Evaluate(cfg, fms_teleop, false, "", 0, start2 + 63 * kSec);
  EXPECT_EQ(d.action, MatchTriggerAction::kStart);

  // 8. Sustained > 2 s FMS disconnect stops recording.
  const int64_t start3 = start2 + 63 * kSec;
  d = ctrl.Evaluate(cfg, fms_off, true, "fms_match", start3, start3 + kSec);
  EXPECT_EQ(d.action, MatchTriggerAction::kNone);
  d = ctrl.Evaluate(cfg, fms_off, true, "fms_match", start3, start3 + 3 * kSec);
  EXPECT_EQ(d.action, MatchTriggerAction::kStop);
  EXPECT_EQ(d.reason, "fms_disconnected");

  // 9. Manual session is NOT stopped by mode="off" or FMS disconnect, ONLY by
  //    max_duration_s.
  cfg.trigger_mode = "off";
  d = ctrl.Evaluate(cfg, fms_off, true, "manual", start3, start3 + 10 * kSec);
  EXPECT_EQ(d.action, MatchTriggerAction::kNone);
  d = ctrl.Evaluate(cfg, fms_off, true, "manual", start3, start3 + 60 * kSec);
  EXPECT_EQ(d.action, MatchTriggerAction::kStop);
  EXPECT_EQ(d.reason, "max_duration");

  // 10. Active auto session IS stopped when trigger_mode switches to "off".
  d = ctrl.Evaluate(cfg, fms_teleop, true, "fms_match", start3,
                    start3 + 5 * kSec);
  EXPECT_EQ(d.action, MatchTriggerAction::kStop);
  EXPECT_EQ(d.reason, "trigger_off");

  // 11. fms_attached starts even when disabled; any_enabled starts without FMS.
  ctrl.Reset();
  cfg.trigger_mode = "fms_attached";
  d = ctrl.Evaluate(cfg, fms_dis, false, "", 0, start3 + 10 * kSec);
  EXPECT_EQ(d.action, MatchTriggerAction::kStart);
  EXPECT_EQ(d.reason, "fms_attached");

  ctrl.Reset();
  cfg.trigger_mode = "any_enabled";
  d = ctrl.Evaluate(cfg, MakeFms(true, kFmsControlEnabledBit), false, "", 0,
                    start3 + 10 * kSec);
  EXPECT_EQ(d.action, MatchTriggerAction::kStart);
  EXPECT_EQ(d.reason, "any_enabled");
}

TEST(VideoTrackWriterTest, DimensionScalingAndPlatformFragmentedMp4Encoding) {
  uint32_t out_w = 0;
  uint32_t out_h = 0;
  EXPECT_FALSE(ComputeScaledEvenDimensions(1, 720, 1280, &out_w, &out_h));
  ASSERT_TRUE(ComputeScaledEvenDimensions(1920, 1080, 1280, &out_w, &out_h));
  EXPECT_EQ(out_w, 1280u);
  EXPECT_EQ(out_h, 720u);
  ASSERT_TRUE(ComputeScaledEvenDimensions(641, 481, 0, &out_w, &out_h));
  EXPECT_EQ(out_w, 640u);
  EXPECT_EQ(out_h, 480u);

  const auto tmp = UniqueTempDir("video_writer_test");
  auto writer = CreateDefaultVideoTrackWriter();
  ASSERT_NE(writer, nullptr);
  const auto out_path = tmp / ("track" + writer->file_extension());

  std::string err;
  ASSERT_TRUE(writer->Open(out_path, 640, 360, 30.0, 1500, 0.5, &err)) << err;

  const PixelFormat formats[] = {
      PixelFormat::kBgra8, PixelFormat::kRgb8, PixelFormat::kBgr8,
      PixelFormat::kGray8, PixelFormat::kYuyv,
  };
  constexpr int kNumFrames = 45;  // 1.5 s at 30 fps -> spans multiple 0.5 s fragments
  for (int i = 0; i < kNumFrames; ++i) {
    // Also exercise dynamic resolution scaling on frame 10 (960x540 -> 640x360)
    // and non-monotonic PTS clamping on frame 11.
    const uint32_t fw = (i == 10) ? 960u : 640u;
    const uint32_t fh = (i == 10) ? 540u : 360u;
    const double pts_s = (i == 11) ? (10.0 / 30.0) : (static_cast<double>(i) / 30.0);
    auto f = MakeSyntheticFrame(fw, fh, formats[i % 5], 0,
                                static_cast<uint64_t>(i),
                                static_cast<uint8_t>(i * 7));
    ASSERT_TRUE(writer->WriteFrame(*f, pts_s, &err))
        << "frame " << i << ": " << err;
  }
  ASSERT_TRUE(writer->Finalize(&err)) << err;
  EXPECT_EQ(writer->frames_written(), static_cast<uint64_t>(kNumFrames));
  EXPECT_GT(writer->bytes_written(), 0u);
  ASSERT_TRUE(std::filesystem::exists(out_path));
  EXPECT_GT(std::filesystem::file_size(out_path), 0u);

#ifdef __APPLE__
  EXPECT_TRUE(IsHardwareVideoEncoderAvailable());
  EXPECT_EQ(writer->codec_name(), "h264_fmp4");
  EXPECT_EQ(writer->mime_type(), "video/mp4");
  EXPECT_EQ(writer->file_extension(), ".mp4");
  EXPECT_TRUE(writer->playable_in_browser());

  const auto boxes = ParseTopLevelMp4Boxes(out_path);
  EXPECT_TRUE(boxes.count("ftyp") > 0) << "missing ftyp box";
  EXPECT_TRUE(boxes.count("moov") > 0) << "missing moov box";
  EXPECT_TRUE(boxes.count("moof") > 0) << "missing fragmented moof box";
  EXPECT_TRUE(boxes.count("mdat") > 0) << "missing mdat box";
#endif

  std::filesystem::remove_all(tmp);
}

TEST(MatchVideoRecorderTest, MultiCameraRecordingTelemetryEventsAndLifecycle) {
  const auto tmp = UniqueTempDir("match_rec_lifecycle");
  MatchVideoRecorder::Options opts;
  opts.matches_dir = tmp / "matches";
  opts.config.target_fps = 30.0;
  opts.config.bitrate_kbps = 1500;
  opts.config.fragment_interval_s = 0.5;

  MatchVideoRecorder rec(opts);
  const int64_t t0 = 500LL * kNsPerS;

  MatchManifest started;
  std::string err;
  ASSERT_EQ(rec.StartManual("Practice Run", t0, &started, &err),
            MatchControlResult::kOk)
      << err;
  EXPECT_EQ(started.status, "recording");
  EXPECT_EQ(started.label, "Practice Run");
  EXPECT_EQ(started.trigger_reason, "manual");
  EXPECT_TRUE(rec.IsActive());
  EXPECT_EQ(rec.ActiveMatchId(), started.match_id);

  // Starting twice fails with kAlreadyActive; deleting active fails with kActiveMatch.
  EXPECT_EQ(rec.StartManual("Duplicate", t0 + kNsPerS, nullptr, &err),
            MatchControlResult::kAlreadyActive);
  EXPECT_EQ(rec.DeleteMatch(started.match_id, &err),
            MatchDeleteResult::kActiveMatch);

  // Submit multi-camera frames (including colliding display names -> unique slugs).
  for (int i = 0; i < 12; ++i) {
    const int64_t ts = t0 + static_cast<int64_t>(i) * (kNsPerS / 20);
    rec.SubmitFrame("cam-key-1", "Front Cam",
                    MakeSyntheticFrame(320, 240, PixelFormat::kBgra8, ts,
                                       static_cast<uint64_t>(i),
                                       static_cast<uint8_t>(i * 11)));
    rec.SubmitFrame("cam-key-2", "Front Cam",
                    MakeSyntheticFrame(320, 240, PixelFormat::kGray8, ts,
                                       static_cast<uint64_t>(i),
                                       static_cast<uint8_t>(i * 13)));
  }

  // Feed telemetry triggering all 4 event types on rising edges.
  const FmsState fms_live =
      MakeFms(true, kFmsControlFmsAttachedBit | kFmsControlEnabledBit,
              "2026onwin", kFmsMatchTypeQualification, 7, 0, true);
  MatchTelemetrySnapshot snap1;
  snap1.fusion.valid = true;
  snap1.fusion.x_m = 4.2;
  snap1.fusion.y_m = 3.1;
  snap1.fusion.yaw_deg = 12.5;
  snap1.fusion.tag_count = 2;
  snap1.fusion.contributing_cameras = {"Front Cam", "Rear Cam"};
  snap1.cameras.push_back(MatchCameraTelemetry{
      .key = "cam-key-1",
      .name = "Front Cam",
      .valid = true,
      .pose_trust = "multi_tag",
      .tag_count = 2,
      .tag_ids = {7, 8},
      .ambiguity = 0.03,
      .reproj_error_px = 0.4,
      .fps = 60.0,
      .high_ambiguity_warning = false,
  });
  rec.UpdateFmsAndTelemetry(fms_live, snap1, t0 + 100LL * kNsPerMs);

  MatchTelemetrySnapshot snap2 = snap1;
  snap2.fusion.valid = false;  // pose_lost rising edge
  snap2.fusion.disagreement_alert = true;  // disagreement rising edge
  snap2.fusion.max_disagreement_m = 0.45;
  snap2.cameras[0].pose_trust = "single_tag_rejected";  // single_tag_rejected
  snap2.cameras[0].high_ambiguity_warning = true;  // high_ambiguity
  rec.UpdateFmsAndTelemetry(fms_live, snap2, t0 + 250LL * kNsPerMs);

  rec.FlushForTesting();
  const auto status_live = rec.GetStatus(t0 + 600LL * kNsPerMs);
  EXPECT_TRUE(status_live.active);
  EXPECT_EQ(status_live.active_match_id, started.match_id);
  EXPECT_GT(status_live.frames_written, 0u);

  MatchManifest finished;
  ASSERT_EQ(rec.StopActive(t0 + 1000LL * kNsPerMs, &finished, &err),
            MatchControlResult::kOk)
      << err;
  EXPECT_FALSE(rec.IsActive());
  EXPECT_EQ(finished.status, "complete");
  EXPECT_EQ(finished.tracks.size(), 2u);
  EXPECT_NE(finished.tracks[0].filename, finished.tracks[1].filename);
  EXPECT_EQ(finished.event_counts.high_ambiguity, 1u);
  EXPECT_EQ(finished.event_counts.single_tag_rejected, 1u);
  EXPECT_EQ(finished.event_counts.disagreement, 1u);
  EXPECT_EQ(finished.event_counts.pose_lost, 1u);
  EXPECT_GE(finished.telemetry_samples, 2u);
  EXPECT_GT(finished.total_bytes, 0u);

  // Stopping again returns kNotActive.
  EXPECT_EQ(rec.StopActive(t0 + 2000LL * kNsPerMs, nullptr, &err),
            MatchControlResult::kNotActive);

  // Verify manifest JSON includes video_url and video files resolve cleanly.
  const nlohmann::json mj = finished.ToJson();
  ASSERT_EQ(mj.at("tracks").size(), 2u);
  for (const auto& tj : mj.at("tracks")) {
    const std::string fname = tj.at("filename").get<std::string>();
    EXPECT_EQ(tj.at("video_url").get<std::string>(),
              "/api/matches/" + finished.match_id + "/video/" + fname);
    const auto resolved = rec.ResolveVideoFilePath(finished.match_id, fname);
    ASSERT_TRUE(resolved.has_value());
    EXPECT_GT(std::filesystem::file_size(*resolved), 0u);
  }

  // Verify telemetry JSONL reads back cleanly with contributing_cameras array.
  nlohmann::json samples;
  ASSERT_TRUE(rec.ReadTelemetry(finished.match_id, &samples, &err)) << err;
  ASSERT_TRUE(samples.is_array());
  ASSERT_GE(samples.size(), 2u);
  ASSERT_TRUE(samples[0].at("fusion").at("contributing_cameras").is_array());
  EXPECT_EQ(samples[0].at("fusion").at("contributing_cameras"),
            nlohmann::json::array({"Front Cam", "Rear Cam"}));
  EXPECT_EQ(samples[1].at("events").size(), 4u);

  // Deleting stopped match succeeds, second delete returns kNotFound.
  EXPECT_EQ(rec.DeleteMatch(finished.match_id, &err),
            MatchDeleteResult::kDeleted);
  EXPECT_EQ(rec.DeleteMatch(finished.match_id, &err),
            MatchDeleteResult::kNotFound);

  rec.Stop();
  std::filesystem::remove_all(tmp);
}

TEST(MatchVideoRecorderTest, FmsAutoStartLateLabelBridgeAndAutoStop) {
  const auto tmp = UniqueTempDir("match_rec_fms_auto");
  MatchVideoRecorder::Options opts;
  opts.matches_dir = tmp / "matches";
  opts.config.trigger_mode = "fms_match";
  opts.config.stop_grace_s = 5.0;
  opts.writer_factory = []() { return std::make_unique<StubFastVideoWriter>(); };

  MatchVideoRecorder rec(opts);
  const int64_t t0 = 1000LL * kNsPerS;
  MatchTelemetrySnapshot empty_snap;

  // 1. FMS attached + enabled arrives BEFORE EventName/MatchNumber syncs.
  const FmsState fms_auto_early = MakeFms(
      true, kFmsControlFmsAttachedBit | kFmsControlEnabledBit |
                kFmsControlAutonomousBit);
  EXPECT_TRUE(rec.UpdateFmsAndTelemetry(fms_auto_early, empty_snap, t0));
  EXPECT_TRUE(rec.IsActive());
  const std::string mid = rec.ActiveMatchId();
  ASSERT_FALSE(mid.empty());

  // 2. Late /FMSInfo metadata arrives -> active label updates to "2026onwin Q42".
  const FmsState fms_auto_named = MakeFms(
      true,
      kFmsControlFmsAttachedBit | kFmsControlEnabledBit |
          kFmsControlAutonomousBit,
      "2026onwin", kFmsMatchTypeQualification, 42, 0, false);
  rec.UpdateFmsAndTelemetry(fms_auto_named, empty_snap, t0 + 200LL * kNsPerMs);
  rec.SubmitFrame("cam0", "Main",
                  MakeSyntheticFrame(320, 240, PixelFormat::kGray8,
                                     t0 + 250LL * kNsPerMs, 1, 5));
  rec.FlushForTesting();
  EXPECT_EQ(rec.GetStatus(t0 + 300LL * kNsPerMs).active_match_label,
            "2026onwin Q42");

  // 3. Auto -> Disabled 3 s (< 5 s grace) -> Teleop bridges cleanly.
  const FmsState fms_dis = MakeFms(true, kFmsControlFmsAttachedBit, "2026onwin",
                                   kFmsMatchTypeQualification, 42, 0, false);
  rec.UpdateFmsAndTelemetry(fms_dis, empty_snap, t0 + 10LL * kNsPerS);
  rec.UpdateFmsAndTelemetry(fms_dis, empty_snap, t0 + 13LL * kNsPerS);
  EXPECT_TRUE(rec.IsActive());
  EXPECT_EQ(rec.ActiveMatchId(), mid);

  const FmsState fms_teleop =
      MakeFms(true, kFmsControlFmsAttachedBit | kFmsControlEnabledBit,
              "2026onwin", kFmsMatchTypeQualification, 42, 0, false);
  rec.UpdateFmsAndTelemetry(fms_teleop, empty_snap, t0 + 14LL * kNsPerS);
  EXPECT_TRUE(rec.IsActive());

  // 4. Match end disabled >= 5 s -> auto-stops and finalizes complete manifest.
  rec.UpdateFmsAndTelemetry(fms_dis, empty_snap, t0 + 20LL * kNsPerS);
  rec.UpdateFmsAndTelemetry(fms_dis, empty_snap, t0 + 25LL * kNsPerS);
  EXPECT_FALSE(rec.IsActive());
  rec.FlushForTesting();

  const auto loaded = rec.GetMatch(mid);
  ASSERT_TRUE(loaded.has_value());
  EXPECT_EQ(loaded->status, "complete");
  EXPECT_EQ(loaded->label, "2026onwin Q42");
  EXPECT_EQ(loaded->tracks.size(), 1u);
  EXPECT_EQ(loaded->tracks[0].frames_written, 1u);

  rec.Stop();
  std::filesystem::remove_all(tmp);
}

TEST(MatchVideoRecorderTest,
     PowerCutRecoveryTruncatedTelemetryFifoPruningAndPathTraversal) {
  const auto tmp = UniqueTempDir("match_rec_crash_fifo");
  const auto matches_dir = tmp / "matches";
  std::filesystem::create_directories(matches_dir);

  // 1. Seed a simulated power-cut match (status == "recording" on disk, 4096 B
  //    track file, and telemetry.jsonl with a truncated final JSON line).
  const auto crashed_dir = matches_dir / "20260101T000001Z_crashed";
  std::filesystem::create_directories(crashed_dir);
  {
    MatchManifest cm;
    cm.match_id = "20260101T000001Z_crashed";
    cm.label = "2026onwin Q1";
    cm.status = "recording";
    cm.trigger_reason = "fms_match";
    cm.started_utc = "2026-01-01T00:00:01Z";
    cm.tracks.push_back(MatchTrackManifest{
        .camera_key = "cam0",
        .camera_name = "Front",
        .filename = "front.mp4",
        .width = 640,
        .height = 360,
        .fps = 30.0,
        .frames_written = 10,
        .bytes_written = 123,  // stale pre-crash count
        .codec = "h264_fmp4",
        .mime_type = "video/mp4",
        .playable_in_browser = true,
    });
    std::ofstream mf(crashed_dir / "manifest.json");
    mf << cm.ToJson().dump(2);
  }
  {
    std::ofstream vf(crashed_dir / "front.mp4", std::ios::binary);
    std::vector<char> payload(4096, 0x42);
    vf.write(payload.data(), static_cast<std::streamsize>(payload.size()));
  }
  {
    std::ofstream tf(crashed_dir / "telemetry.jsonl");
    tf << R"({"t_s":0.1,"events":[]})" << "\n";
    tf << R"({"t_s":0.2,"events":["disagreement"]})" << "\n";
    tf << R"({"t_s":0.3,"fusion":{"valid":tr)";  // truncated mid-write!
  }
  // Place a symlink inside match dir to verify ResolveVideoFilePath refuses it.
  const auto outside_file = tmp / "secret.txt";
  {
    std::ofstream sf(outside_file);
    sf << "secret";
  }
  std::error_code sym_ec;
  std::filesystem::create_symlink(outside_file, crashed_dir / "evil_link.mp4",
                                  sym_ec);

  // 2. Seed two additional matches so startup FIFO pruning exercises quota.
  auto seed_complete = [&](const std::string& id, const std::string& utc,
                           size_t payload_bytes) {
    const auto d = matches_dir / id;
    std::filesystem::create_directories(d);
    MatchManifest m;
    m.match_id = id;
    m.label = id;
    m.status = "complete";
    m.started_utc = utc;
    std::ofstream mf(d / "manifest.json");
    mf << m.ToJson().dump(2);
    std::ofstream vf(d / "cam.mp4", std::ios::binary);
    std::vector<char> buf(payload_bytes, 0x11);
    vf.write(buf.data(), static_cast<std::streamsize>(buf.size()));
  };
  seed_complete("20250101T000001Z_oldest", "2025-01-01T00:00:01Z", 8192);
  seed_complete("20260601T000001Z_newest", "2026-06-01T00:00:01Z", 8192);

  // Budget allows crashed (~5 KB) + newest (~8.5 KB) = ~13.5 KB, but NOT oldest
  // (~8.5 KB) -> oldest must be pruned FIFO on startup!
  MatchVideoRecorder::Options opts;
  opts.matches_dir = matches_dir;
  opts.config.max_disk_bytes = 16000;
  opts.writer_factory = []() { return std::make_unique<StubFastVideoWriter>(); };

  MatchVideoRecorder rec(opts);

  uint64_t total_disk = 0;
  const auto list = rec.ListMatches(&total_disk);
  EXPECT_LE(total_disk, 16000u);
  ASSERT_EQ(list.size(), 2u);
  EXPECT_FALSE(rec.GetMatch("20250101T000001Z_oldest").has_value());
  EXPECT_TRUE(rec.GetMatch("20260601T000001Z_newest").has_value());

  // Recovered match has status == "recovered" and refreshed 4096 B track size.
  const auto recovered = rec.GetMatch("20260101T000001Z_crashed");
  ASSERT_TRUE(recovered.has_value());
  EXPECT_EQ(recovered->status, "recovered");
  ASSERT_EQ(recovered->tracks.size(), 1u);
  EXPECT_EQ(recovered->tracks[0].bytes_written, 4096u);
  EXPECT_GT(recovered->total_bytes, 4096u);
  EXPECT_TRUE(recovered->has_telemetry);

  // Truncated telemetry.jsonl returns the 2 valid samples without failing.
  nlohmann::json samples;
  std::string err;
  ASSERT_TRUE(rec.ReadTelemetry("20260101T000001Z_crashed", &samples, &err))
      << err;
  ASSERT_EQ(samples.size(), 2u);
  EXPECT_DOUBLE_EQ(samples[0].at("t_s").get<double>(), 0.1);
  EXPECT_DOUBLE_EQ(samples[1].at("t_s").get<double>(), 0.2);

  // Strict path traversal & symlink rejections.
  EXPECT_FALSE(IsValidMatchId(""));
  EXPECT_FALSE(IsValidMatchId(".."));
  EXPECT_FALSE(IsValidMatchId("../escape"));
  EXPECT_FALSE(IsValidMatchId(".hidden"));
  EXPECT_FALSE(IsValidMatchId("a/b"));
  EXPECT_FALSE(IsValidMatchId("a\\b"));
  EXPECT_FALSE(IsValidMatchTrackFilename("../secret.txt"));
  EXPECT_FALSE(IsValidMatchTrackFilename(".manifest.json"));
  EXPECT_FALSE(rec.ResolveVideoFilePath("../matches", "front.mp4").has_value());
  EXPECT_FALSE(
      rec.ResolveVideoFilePath("20260101T000001Z_crashed", "../secret.txt")
          .has_value());
  if (!sym_ec) {
    EXPECT_FALSE(
        rec.ResolveVideoFilePath("20260101T000001Z_crashed", "evil_link.mp4")
            .has_value());
  }
  EXPECT_TRUE(
      rec.ResolveVideoFilePath("20260101T000001Z_crashed", "front.mp4")
          .has_value());
  EXPECT_EQ(rec.DeleteMatch("../outside", &err), MatchDeleteResult::kInvalidId);

  // 3. Track open immediately flushes manifest.json on disk (< 2 s, pre-Finalize)
  //    so a sudden power cut at 0.1 s still recovers the playable track!
  {
    const auto early_tmp = UniqueTempDir("match_rec_early_track_flush");
    MatchVideoRecorder::Options early_opts;
    early_opts.matches_dir = early_tmp / "matches";
    early_opts.writer_factory = []() {
      return std::make_unique<StubFastVideoWriter>();
    };
    MatchVideoRecorder early_rec(early_opts);
    const int64_t t0 = 500LL * kNsPerS;
    MatchManifest started;
    ASSERT_EQ(early_rec.StartManual("Early Crash", t0, &started, &err),
              MatchControlResult::kOk)
        << err;
    // Submit a single frame only 100 ms after start (<< 2.0 s flush interval).
    early_rec.SubmitFrame("cam-early", "Front Left",
                          MakeSyntheticFrame(320, 240, PixelFormat::kGray8,
                                             t0 + 100LL * kNsPerMs, 1, 9));
    // Wait briefly for HandleFrameOnWorker without calling FlushForTesting()
    // (which itself forces a manifest flush!) or StopActive().
    const auto manifest_path =
        early_opts.matches_dir / started.match_id / "manifest.json";
    bool found_track_on_disk = false;
    for (int attempt = 0; attempt < 100 && !found_track_on_disk; ++attempt) {
      std::ifstream in(manifest_path);
      if (in.is_open()) {
        auto parsed =
            nlohmann::json::parse(in, nullptr, /*allow_exceptions=*/false);
        if (!parsed.is_discarded() && parsed.contains("tracks") &&
            parsed["tracks"].is_array() && !parsed["tracks"].empty()) {
          found_track_on_disk = true;
          EXPECT_EQ(parsed["tracks"][0].at("camera_key"), "cam-early");
          EXPECT_EQ(parsed["tracks"][0].at("filename"), "front_left.mp4");
          break;
        }
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    EXPECT_TRUE(found_track_on_disk)
        << "manifest.json must record newly opened track immediately (< 2 s)";

    // Verify StopActive() / StartManual() after Stop() fail cleanly without hang.
    early_rec.Stop();
    EXPECT_EQ(early_rec.StartManual("After Stop", t0 + kNsPerS, nullptr, &err),
              MatchControlResult::kError);
    EXPECT_EQ(early_rec.StopActive(t0 + kNsPerS, nullptr, &err),
              MatchControlResult::kError);
    std::filesystem::remove_all(early_tmp);
  }

  rec.Stop();
  std::filesystem::remove_all(tmp);
}

TEST(MatchVideoRecorderTest,
     OverlaysExtractionExactPtsEmptyFrameClearingAndPowerCutTolerance) {
  // 1. ExtractMatchFrameOverlay filters non-finite tags/objects and computes
  //    center fallback + [x_min, y_min, x_max, y_max] object bboxes cleanly.
  FrameResult fr;
  fr.width = 1280;
  fr.height = 720;
  fr.pose_trust = "multi_tag";
  fr.high_ambiguity_warning = true;

  TagDetection valid_tag;
  valid_tag.tag_id = 7;
  valid_tag.corners_px = {{{100.0, 200.0}, {160.0, 200.0}, {160.0, 260.0}, {100.0, 260.0}}};
  valid_tag.center_px = {std::numeric_limits<double>::quiet_NaN(), 0.0};
  valid_tag.valid = true;
  valid_tag.decision_margin = 72.5;
  valid_tag.range_m = 2.4;
  valid_tag.reprojection_error_px = 0.35;
  fr.tags.push_back(valid_tag);

  TagDetection rej_tag;
  rej_tag.tag_id = 99;
  rej_tag.corners_px = {{{300.0, 100.0}, {320.0, 100.0}, {320.0, 120.0}, {300.0, 120.0}}};
  rej_tag.center_px = {310.0, 110.0};
  rej_tag.valid = false;
  rej_tag.reject_reason = "not_in_layout";
  fr.tags.push_back(rej_tag);

  TagDetection nan_tag = valid_tag;
  nan_tag.tag_id = 13;
  nan_tag.corners_px[2][0] = std::numeric_limits<double>::quiet_NaN();
  fr.tags.push_back(nan_tag);

  GenericDetection valid_obj;
  valid_obj.id = 2;
  valid_obj.label = "coral";
  valid_obj.confidence = 0.91;
  valid_obj.bbox_px = {400.0, 250.0, 80.0, 45.0};
  fr.objects.push_back(valid_obj);

  GenericDetection bad_obj = valid_obj;
  bad_obj.bbox_px = {10.0, 10.0, -5.0, 20.0};
  fr.objects.push_back(bad_obj);

  const MatchFrameOverlay extracted = ExtractMatchFrameOverlay(fr);
  EXPECT_EQ(extracted.width, 1280u);
  EXPECT_EQ(extracted.height, 720u);
  EXPECT_EQ(extracted.pose_trust, "multi_tag");
  EXPECT_TRUE(extracted.high_ambiguity_warning);
  ASSERT_EQ(extracted.tags.size(), 2u);
  EXPECT_EQ(extracted.tags[0].id, 7);
  EXPECT_DOUBLE_EQ(extracted.tags[0].center[0], 130.0);
  EXPECT_DOUBLE_EQ(extracted.tags[0].center[1], 230.0);
  EXPECT_TRUE(extracted.tags[0].valid);
  EXPECT_DOUBLE_EQ(extracted.tags[0].distance_m, 2.4);
  EXPECT_EQ(extracted.tags[1].id, 99);
  EXPECT_FALSE(extracted.tags[1].valid);
  EXPECT_EQ(extracted.tags[1].rejected_reason, "not_in_layout");
  ASSERT_EQ(extracted.objects.size(), 1u);
  EXPECT_EQ(extracted.objects[0].label, "coral");
  EXPECT_EQ(extracted.objects[0].class_id, 2);
  EXPECT_DOUBLE_EQ(extracted.objects[0].x_min, 400.0);
  EXPECT_DOUBLE_EQ(extracted.objects[0].y_min, 250.0);
  EXPECT_DOUBLE_EQ(extracted.objects[0].x_max, 480.0);
  EXPECT_DOUBLE_EQ(extracted.objects[0].y_max, 295.0);

  // 2. Exact-PTS alignment of overlays.jsonl with WriteFrame() + empty-frame
  //    clearing record + multi-camera grouping.
  const auto tmp = UniqueTempDir("match_rec_overlays");
  std::mutex pts_mu;
  std::map<std::string, std::vector<double>> pts_by_file;
  MatchVideoRecorder::Options opts;
  opts.matches_dir = tmp / "matches";
  opts.config.target_fps = 30.0;
  opts.writer_factory = [&]() {
    return std::make_unique<StubFastVideoWriter>(&pts_mu, &pts_by_file);
  };

  MatchVideoRecorder rec(opts);
  const int64_t t0 = 2000LL * kNsPerS;
  MatchManifest started;
  std::string err;
  ASSERT_EQ(rec.StartManual("Overlay Test", t0, &started, &err),
            MatchControlResult::kOk)
      << err;

  MatchFrameOverlay empty_ov;
  empty_ov.width = 640;
  empty_ov.height = 360;
  empty_ov.pose_trust = "invalid";

  rec.SubmitFrame("cam0", "Front",
                  MakeSyntheticFrame(640, 360, PixelFormat::kGray8, t0, 1, 1),
                  extracted);
  rec.SubmitFrame(
      "cam0", "Front",
      MakeSyntheticFrame(640, 360, PixelFormat::kGray8, t0 + 100LL * kNsPerMs,
                         2, 2),
      empty_ov);
  rec.SubmitFrame(
      "cam0", "Front",
      MakeSyntheticFrame(640, 360, PixelFormat::kGray8, t0 + 250LL * kNsPerMs,
                         3, 3),
      extracted);
  rec.SubmitFrame(
      "cam1", "Rear",
      MakeSyntheticFrame(640, 360, PixelFormat::kGray8, t0 + 50LL * kNsPerMs,
                         1, 4),
      extracted);

  MatchManifest finished;
  ASSERT_EQ(rec.StopActive(t0 + 400LL * kNsPerMs, &finished, &err),
            MatchControlResult::kOk)
      << err;
  EXPECT_TRUE(finished.has_overlays);
  EXPECT_EQ(finished.overlay_frames, 4u);
  const nlohmann::json mj = finished.ToJson();
  EXPECT_EQ(mj.at("has_overlays"), true);
  EXPECT_EQ(mj.at("overlay_frames"), 4u);

  nlohmann::json overlays_obj;
  ASSERT_TRUE(rec.ReadOverlays(finished.match_id, &overlays_obj, &err)) << err;
  ASSERT_TRUE(overlays_obj.is_object());
  ASSERT_TRUE(overlays_obj.contains("cam0"));
  ASSERT_TRUE(overlays_obj.contains("cam1"));
  ASSERT_EQ(overlays_obj["cam0"].size(), 3u);
  ASSERT_EQ(overlays_obj["cam1"].size(), 1u);

  // Exact PTS alignment with WriteFrame() for both cam0 and cam1.
  ASSERT_EQ(pts_by_file["front.mp4"].size(), 3u);
  ASSERT_EQ(pts_by_file["rear.mp4"].size(), 1u);
  for (size_t i = 0; i < 3; ++i) {
    EXPECT_DOUBLE_EQ(overlays_obj["cam0"][i].at("t_s").get<double>(),
                     pts_by_file["front.mp4"][i]);
  }
  EXPECT_DOUBLE_EQ(overlays_obj["cam1"][0].at("t_s").get<double>(),
                   pts_by_file["rear.mp4"][0]);
  EXPECT_DOUBLE_EQ(overlays_obj["cam0"][0].at("t_s").get<double>(), 0.0);
  EXPECT_DOUBLE_EQ(overlays_obj["cam0"][1].at("t_s").get<double>(), 0.1);
  EXPECT_DOUBLE_EQ(overlays_obj["cam0"][2].at("t_s").get<double>(), 0.25);
  EXPECT_DOUBLE_EQ(overlays_obj["cam1"][0].at("t_s").get<double>(), 0.05);

  // Frame 1 emitted explicit empty clearing record (tags=[] & objects=[]).
  EXPECT_TRUE(overlays_obj["cam0"][1].at("tags").empty());
  EXPECT_TRUE(overlays_obj["cam0"][1].at("objects").empty());
  EXPECT_EQ(overlays_obj["cam0"][0].at("tags").size(), 2u);
  EXPECT_EQ(overlays_obj["cam0"][0].at("objects").size(), 1u);

  // 3. Truncated final line tolerance after simulated power cut.
  const auto ov_path = opts.matches_dir / finished.match_id / "overlays.jsonl";
  {
    std::ofstream append_out(ov_path, std::ios::app);
    append_out << R"({"camera_key":"cam0","t_s":9.9,"tags":[{"id":)";
  }
  nlohmann::json recovered_ov;
  ASSERT_TRUE(rec.ReadOverlays(finished.match_id, &recovered_ov, &err)) << err;
  EXPECT_EQ(recovered_ov["cam0"].size(), 3u);
  EXPECT_EQ(recovered_ov["cam1"].size(), 1u);

  // 4. Legacy manifest without has_overlays/overlay_frames + missing
  //    overlays.jsonl backward compatibility + traversal/symlink rejection.
  const auto legacy_dir = opts.matches_dir / "20250101T000001Z_legacy";
  std::filesystem::create_directories(legacy_dir);
  {
    nlohmann::json legacy_m = {
        {"match_id", "20250101T000001Z_legacy"},
        {"label", "Legacy"},
        {"status", "complete"},
        {"started_utc", "2025-01-01T00:00:01Z"},
    };
    const auto parsed_legacy = MatchManifest::FromJson(legacy_m);
    ASSERT_TRUE(parsed_legacy.has_value());
    EXPECT_FALSE(parsed_legacy->has_overlays);
    EXPECT_EQ(parsed_legacy->overlay_frames, 0u);
    std::ofstream mf(legacy_dir / "manifest.json");
    mf << legacy_m.dump(2);
  }
  nlohmann::json legacy_ov;
  ASSERT_TRUE(rec.ReadOverlays("20250101T000001Z_legacy", &legacy_ov, &err))
      << err;
  EXPECT_TRUE(legacy_ov.is_object());
  EXPECT_TRUE(legacy_ov.empty());

  // Path traversal, unknown ID, and symlinked overlays.jsonl fail closed.
  EXPECT_FALSE(rec.ReadOverlays("../escape", &legacy_ov, &err));
  EXPECT_FALSE(rec.ReadOverlays("does_not_exist_123", &legacy_ov, &err));
  const auto outside = tmp / "outside.jsonl";
  {
    std::ofstream out(outside);
    out << R"({"camera_key":"cam0","t_s":0.0})" << "\n";
  }
  std::error_code sym_ec;
  std::filesystem::create_symlink(outside, legacy_dir / "overlays.jsonl",
                                  sym_ec);
  if (!sym_ec) {
    EXPECT_FALSE(
        rec.ReadOverlays("20250101T000001Z_legacy", &legacy_ov, &err));
  }

  rec.Stop();
  std::filesystem::remove_all(tmp);
}

TEST(MatchVideoRecorderTest, CameraQuarantinedEventCountsAndTelemetryStamping) {
  // 1. MatchEventCounts JSON round-trip & legacy manifest default 0.
  MatchEventCounts counts;
  counts.high_ambiguity = 1;
  counts.single_tag_rejected = 2;
  counts.disagreement = 3;
  counts.pose_lost = 4;
  counts.camera_quarantined = 5;
  const nlohmann::json counts_json = counts.ToJson();
  EXPECT_EQ(counts_json.at("camera_quarantined").get<uint64_t>(), 5u);
  EXPECT_EQ(MatchEventCounts::FromJson(counts_json), counts);

  nlohmann::json legacy_counts = counts_json;
  legacy_counts.erase("camera_quarantined");
  const auto parsed_legacy = MatchEventCounts::FromJson(legacy_counts);
  EXPECT_EQ(parsed_legacy.camera_quarantined, 0u);
  EXPECT_EQ(parsed_legacy.pose_lost, 4u);

  // 2. Live MatchVideoRecorder stamps rising-edge camera_quarantined events
  //    (via MatchCameraTelemetry::quarantined and explicit extra_events).
  const auto tmp = UniqueTempDir("match_rec_quarantine_events");
  MatchVideoRecorder::Options opts;
  opts.matches_dir = tmp / "matches";
  opts.writer_factory = []() { return std::make_unique<StubFastVideoWriter>(); };
  MatchVideoRecorder rec(opts);

  const int64_t t0 = 100LL * kNsPerS;
  std::string err;
  MatchManifest started;
  ASSERT_EQ(rec.StartManual("Quarantine Test", t0, &started, &err),
            MatchControlResult::kOk)
      << err;

  FmsState fms;
  fms.control_word = kFmsControlEnabledBit | kFmsControlFmsAttachedBit;

  // Baseline healthy telemetry -> 0 quarantined events.
  MatchTelemetrySnapshot snap;
  snap.fusion.valid = true;
  snap.cameras.push_back(MatchCameraTelemetry{
      .key = "cam-left", .name = "Front_Left", .valid = true, .quarantined = false});
  snap.cameras.push_back(MatchCameraTelemetry{
      .key = "cam-right", .name = "Front_Right", .valid = true, .quarantined = false});
  rec.UpdateFmsAndTelemetry(fms, snap, t0 + 100LL * kNsPerMs);

  // First camera becomes quarantined -> +1 camera_quarantined event.
  snap.cameras[0].quarantined = true;
  rec.UpdateFmsAndTelemetry(fms, snap, t0 + 200LL * kNsPerMs);

  // Sustained quarantine on same camera -> must NOT double-count.
  rec.UpdateFmsAndTelemetry(fms, snap, t0 + 300LL * kNsPerMs);

  // Second camera becomes quarantined -> +1 more camera_quarantined event.
  snap.cameras[1].quarantined = true;
  rec.UpdateFmsAndTelemetry(fms, snap, t0 + 400LL * kNsPerMs);

  // Explicit extra_events stamping also increments event_counts.
  snap.extra_events = {"camera_quarantined"};
  rec.UpdateFmsAndTelemetry(fms, snap, t0 + 500LL * kNsPerMs);

  MatchManifest finished;
  ASSERT_EQ(rec.StopActive(t0 + 600LL * kNsPerMs, &finished, &err),
            MatchControlResult::kOk)
      << err;
  EXPECT_EQ(finished.event_counts.camera_quarantined, 3u);

  nlohmann::json samples;
  ASSERT_TRUE(rec.ReadTelemetry(finished.match_id, &samples, &err)) << err;
  uint64_t quarantine_event_samples = 0;
  for (const auto& s : samples) {
    if (s.contains("events") && s["events"].is_array()) {
      for (const auto& ev : s["events"]) {
        if (ev == "camera_quarantined") ++quarantine_event_samples;
      }
    }
  }
  EXPECT_EQ(quarantine_event_samples, 3u);

  rec.Stop();
  std::filesystem::remove_all(tmp);
}

TEST(MatchVideoRecorderHardeningTest,
     AsyncFmsStopKeepsStatusActiveUntilManifestCompleteAndConcurrentStartStopIsSafe) {
  // Slow-finalizing stub writer to deterministically expose the window between
  // FMS auto-stop enqueue and background manifest finalization.
  class SlowFinalizeWriter final : public VideoTrackWriter {
   public:
    bool Open(const std::filesystem::path& path, uint32_t w, uint32_t h,
              double, int, double, std::string*) override {
      width_ = w;
      height_ = h;
      file_ = std::fopen(path.string().c_str(), "wb");
      if (!file_) return false;
      std::fwrite("STUB", 1, 4, file_);
      bytes_ = 4;
      return true;
    }
    bool WriteFrame(const Frame&, double, std::string*) override {
      if (!file_) return false;
      std::fwrite("F", 1, 1, file_);
      frames_ += 1;
      bytes_ += 1;
      return true;
    }
    bool Finalize(std::string*) override {
      std::this_thread::sleep_for(std::chrono::milliseconds(60));
      if (file_) {
        std::fclose(file_);
        file_ = nullptr;
      }
      return true;
    }
    uint32_t output_width() const noexcept override { return width_; }
    uint32_t output_height() const noexcept override { return height_; }
    uint64_t bytes_written() const noexcept override { return bytes_; }
    uint64_t frames_written() const noexcept override { return frames_; }
    std::string codec_name() const override { return "slow_stub"; }
    std::string mime_type() const override { return "video/mp4"; }
    std::string file_extension() const override { return ".mp4"; }
    bool playable_in_browser() const noexcept override { return true; }

   private:
    FILE* file_{nullptr};
    uint32_t width_{0};
    uint32_t height_{0};
    uint64_t frames_{0};
    uint64_t bytes_{0};
  };

  const auto tmp = UniqueTempDir("match_rec_hardening");
  std::atomic<int> status_changes{0};
  MatchVideoRecorder::Options opts;
  opts.matches_dir = tmp / "matches";
  opts.config.trigger_mode = "fms_match";
  opts.config.stop_grace_s = 1.0;
  opts.writer_factory = []() { return std::make_unique<SlowFinalizeWriter>(); };
  opts.on_status_change = [&]() {
    status_changes.fetch_add(1, std::memory_order_relaxed);
  };
  MatchVideoRecorder rec(opts);

  const int64_t t0 = 500LL * kNsPerS;
  const FmsState fms_en = MakeFms(
      true, kFmsControlFmsAttachedBit | kFmsControlEnabledBit, "2026test",
      kFmsMatchTypeQualification, 7);
  const FmsState fms_dis = MakeFms(true, kFmsControlFmsAttachedBit, "2026test",
                                   kFmsMatchTypeQualification, 7);
  MatchTelemetrySnapshot empty_snap;

  ASSERT_TRUE(rec.UpdateFmsAndTelemetry(fms_en, empty_snap, t0));
  const std::string mid = rec.ActiveMatchId();
  ASSERT_FALSE(mid.empty());
  rec.SubmitFrame("cam0", "Front",
                  MakeSyntheticFrame(160, 120, PixelFormat::kGray8,
                                     t0 + 50LL * kNsPerMs, 1, 1));
  rec.FlushForTesting();

  // Trigger FMS auto-stop: IsActive() stops frame submission immediately,
  // while GetStatus().active stays true until finalization completes on disk.
  rec.UpdateFmsAndTelemetry(fms_dis, empty_snap, t0 + 1LL * kNsPerS);
  rec.UpdateFmsAndTelemetry(fms_dis, empty_snap, t0 + 3LL * kNsPerS);
  EXPECT_FALSE(rec.IsActive());
  // Deleting while finalizing must fail closed as kActiveMatch.
  EXPECT_EQ(rec.DeleteMatch(mid), MatchDeleteResult::kActiveMatch);

  // Once GetStatus().active flips false, ListMatches() MUST immediately see
  // status == "complete" (never "recording").
  const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  while (rec.GetStatus(t0 + 4LL * kNsPerS).active &&
         std::chrono::steady_clock::now() < dl) {
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  ASSERT_FALSE(rec.GetStatus(t0 + 4LL * kNsPerS).active);
  EXPECT_GT(status_changes.load(std::memory_order_relaxed), 0);
  const auto matches = rec.ListMatches();
  ASSERT_EQ(matches.size(), 1u);
  EXPECT_EQ(matches[0].match_id, mid);
  EXPECT_EQ(matches[0].status, "complete");

  // Rapid concurrent StartManual / StopActive / UpdateFmsAndTelemetry storm
  // must never invert commands or leave a zombie worker session.
  std::atomic<bool> stop_storm{false};
  std::thread fms_thr([&]() {
    int64_t ts = t0 + 10LL * kNsPerS;
    for (int i = 0; i < 20 && !stop_storm.load(std::memory_order_acquire); ++i) {
      rec.UpdateFmsAndTelemetry((i % 2 == 0) ? fms_en : fms_dis, empty_snap, ts);
      ts += 2LL * kNsPerS;
    }
  });
  std::thread manual_thr([&]() {
    int64_t ts = t0 + 10LL * kNsPerS;
    for (int i = 0; i < 10; ++i) {
      MatchManifest m;
      std::string err;
      const auto sr = rec.StartManual("Storm", ts, &m, &err);
      if (sr == MatchControlResult::kOk) {
        rec.StopActive(ts + 100LL * kNsPerMs, nullptr, &err);
      }
      ts += 500LL * kNsPerMs;
    }
  });
  manual_thr.join();
  stop_storm.store(true, std::memory_order_release);
  fms_thr.join();
  if (rec.IsActive()) {
    rec.StopActive(t0 + 100LL * kNsPerS);
  }
  rec.FlushForTesting();
  rec.Stop();
  std::filesystem::remove_all(tmp);
}

}  // namespace
}  // namespace vision
