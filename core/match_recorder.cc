#include "core/match_recorder.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <sys/stat.h>
#include <unistd.h>
#include <utility>
#if defined(__GLIBC__)
#include <stdio_ext.h>
#endif

namespace vision {
namespace {

constexpr size_t kMaxPendingTelemetryItems = 256u;
constexpr size_t kMaxTrackSlugLen = 40u;
constexpr int kManifestJsonIndentSpaces = 2;
constexpr mode_t kMatchFilePermissions = 0644;
constexpr int kMaxAtomicTempAttempts = 32;
// Jitter tolerance so a camera running at target_fps with small USB arrival
// jitter does not halve its frame rate, while 2x faster cameras pace cleanly.
constexpr double kFramePacingJitterRatio = 0.85;
// Maximum allowed offset between frame.capture_time_ns() and session_start_ns
// before falling back to wall-clock session offset (covers max 30 min match).
constexpr int64_t kMaxFrameClockSkewNs = 3600LL * kNsPerS;

std::atomic<uint64_t> g_atomic_manifest_seq{0};

double SafeFiniteDouble(double v) noexcept { return std::isfinite(v) ? v : 0.0; }

bool IsSafeIdentifier(std::string_view s) noexcept {
  if (s.empty() || s.size() > kMaxMatchIdentifierLen) return false;
  if (s.front() == '.') return false;
  if (s.find("..") != std::string_view::npos) return false;
  for (char ch : s) {
    const unsigned char uc = static_cast<unsigned char>(ch);
    const bool ok = (std::isalnum(uc) != 0) || ch == '.' || ch == '_' ||
                    ch == '-';
    if (!ok) return false;
  }
  return true;
}

std::string CurrentUtcCompactTimestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  gmtime_r(&now, &utc);
  std::ostringstream oss;
  oss << std::put_time(&utc, "%Y%m%dT%H%M%SZ");
  return oss.str();
}

std::string SanitizeCameraSlug(std::string_view name, std::string_view key) {
  std::string slug =
      FmsState::SanitizeLabelForFilename(name, kMaxTrackSlugLen);
  if (slug.empty()) {
    slug = FmsState::SanitizeLabelForFilename(key, kMaxTrackSlugLen);
  }
  if (slug.empty()) {
    slug = "camera";
  }
  for (char& ch : slug) {
    if (ch >= 'A' && ch <= 'Z') {
      ch = static_cast<char>(ch - 'A' + 'a');
    }
  }
  return slug;
}

bool WriteAllFd(int fd, const char* data, size_t len) noexcept {
  size_t written = 0;
  while (written < len) {
    const ssize_t n = ::write(fd, data + written, len - written);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    if (n == 0) return false;
    written += static_cast<size_t>(n);
  }
  return true;
}

bool FsyncFdDurable(int fd) noexcept {
  if (fd < 0) return false;
#if defined(__APPLE__)
  if (::fcntl(fd, F_FULLFSYNC) == 0) return true;
#endif
  return ::fsync(fd) == 0;
}

void FsyncDirectoryBestEffort(const std::filesystem::path& dir) noexcept {
  const int dir_fd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY | O_CLOEXEC);
  if (dir_fd < 0) return;
  (void)FsyncFdDurable(dir_fd);
  (void)::close(dir_fd);
}

// Appends a complete JSONL line to `file` safely: if fwrite() or fflush()
// fails (e.g. ENOSPC), purges any unflushed stdio bytes and truncates back to
// min(on-disk size, last_flushed_bytes) so ftruncate() never zero-extends the
// file with NUL bytes and never leaves a torn partial JSON line.
bool WriteJsonlLineSafe(FILE* file, std::string_view line, bool flush_now,
                        int64_t* last_flushed_bytes,
                        int* errno_out = nullptr) noexcept {
  if (!file) return false;
  const bool wrote =
      (std::fwrite(line.data(), 1, line.size(), file) == line.size());
  const bool flushed = wrote && (!flush_now || std::fflush(file) == 0);
  if (wrote && flushed) {
    if (flush_now && last_flushed_bytes) {
      const off_t pos = ::ftello(file);
      if (pos >= 0) *last_flushed_bytes = static_cast<int64_t>(pos);
    }
    return true;
  }
  const int saved_errno = errno;
  if (errno_out) *errno_out = saved_errno;
#if defined(__APPLE__)
  (void)::fpurge(file);
#elif defined(__GLIBC__)
  ::__fpurge(file);
#endif
  const int fd = ::fileno(file);
  struct stat st{};
  if (fd >= 0 && ::fstat(fd, &st) == 0) {
    const off_t safe_pos =
        (last_flushed_bytes && *last_flushed_bytes >= 0)
            ? std::min<off_t>(st.st_size,
                              static_cast<off_t>(*last_flushed_bytes))
            : st.st_size;
    (void)::ftruncate(fd, safe_pos);
    (void)::fseeko(file, safe_pos, SEEK_SET);
  }
  std::clearerr(file);
  return false;
}

bool ValidateSettings(const MatchRecordingSettings& s, std::string* error) {
  MatchRecordingSettings parsed;
  return MatchRecordingSettingsFromJson(s.ToJson(), &parsed, error);
}

}  // namespace

bool IsValidMatchId(std::string_view match_id) noexcept {
  return IsSafeIdentifier(match_id);
}

bool IsValidMatchTrackFilename(std::string_view filename) noexcept {
  return IsSafeIdentifier(filename);
}

nlohmann::json MatchEventCounts::ToJson() const {
  return {
      {"high_ambiguity", high_ambiguity},
      {"single_tag_rejected", single_tag_rejected},
      {"disagreement", disagreement},
      {"pose_lost", pose_lost},
      {"camera_quarantined", camera_quarantined},
  };
}

MatchEventCounts MatchEventCounts::FromJson(const nlohmann::json& j) {
  MatchEventCounts c;
  if (!j.is_object()) return c;
  auto read_u64 = [&](const char* key, uint64_t* dst) {
    if (j.contains(key) && j[key].is_number_integer()) {
      const int64_t v = j[key].get<int64_t>();
      if (v >= 0) *dst = static_cast<uint64_t>(v);
    }
  };
  read_u64("high_ambiguity", &c.high_ambiguity);
  read_u64("single_tag_rejected", &c.single_tag_rejected);
  read_u64("disagreement", &c.disagreement);
  read_u64("pose_lost", &c.pose_lost);
  read_u64("camera_quarantined", &c.camera_quarantined);
  return c;
}

nlohmann::json MatchTrackManifest::ToJson(std::string_view match_id) const {
  const std::string video_url =
      (!match_id.empty() && !filename.empty())
          ? ("/api/matches/" + std::string(match_id) + "/video/" + filename)
          : std::string();
  return {
      {"camera_key", camera_key},
      {"camera_name", camera_name},
      {"filename", filename},
      {"video_url", video_url},
      {"width", width},
      {"height", height},
      {"fps", SafeFiniteDouble(fps)},
      {"frames_written", frames_written},
      {"frames_dropped", frames_dropped},
      {"bytes_written", bytes_written},
      {"codec", codec},
      {"mime_type", mime_type},
      {"playable_in_browser", playable_in_browser},
  };
}

MatchTrackManifest MatchTrackManifest::FromJson(const nlohmann::json& j) {
  MatchTrackManifest t;
  if (!j.is_object()) return t;
  if (j.contains("camera_key") && j["camera_key"].is_string()) {
    t.camera_key = j["camera_key"].get<std::string>();
  }
  if (j.contains("camera_name") && j["camera_name"].is_string()) {
    t.camera_name = j["camera_name"].get<std::string>();
  }
  if (j.contains("filename") && j["filename"].is_string()) {
    t.filename = j["filename"].get<std::string>();
  }
  if (j.contains("width") && j["width"].is_number_integer()) {
    const int64_t v = j["width"].get<int64_t>();
    if (v >= 0) t.width = static_cast<uint32_t>(v);
  }
  if (j.contains("height") && j["height"].is_number_integer()) {
    const int64_t v = j["height"].get<int64_t>();
    if (v >= 0) t.height = static_cast<uint32_t>(v);
  }
  if (j.contains("fps") && j["fps"].is_number()) {
    t.fps = SafeFiniteDouble(j["fps"].get<double>());
  }
  if (j.contains("frames_written") && j["frames_written"].is_number_integer()) {
    const int64_t v = j["frames_written"].get<int64_t>();
    if (v >= 0) t.frames_written = static_cast<uint64_t>(v);
  }
  if (j.contains("frames_dropped") && j["frames_dropped"].is_number_integer()) {
    const int64_t v = j["frames_dropped"].get<int64_t>();
    if (v >= 0) t.frames_dropped = static_cast<uint64_t>(v);
  }
  if (j.contains("bytes_written") && j["bytes_written"].is_number_integer()) {
    const int64_t v = j["bytes_written"].get<int64_t>();
    if (v >= 0) t.bytes_written = static_cast<uint64_t>(v);
  }
  if (j.contains("codec") && j["codec"].is_string()) {
    t.codec = j["codec"].get<std::string>();
  }
  if (j.contains("mime_type") && j["mime_type"].is_string()) {
    t.mime_type = j["mime_type"].get<std::string>();
  }
  if (j.contains("playable_in_browser") &&
      j["playable_in_browser"].is_boolean()) {
    t.playable_in_browser = j["playable_in_browser"].get<bool>();
  }
  return t;
}

nlohmann::json MatchManifest::ToJson() const {
  nlohmann::json tracks_arr = nlohmann::json::array();
  for (const auto& t : tracks) {
    tracks_arr.push_back(t.ToJson(match_id));
  }
  return {
      {"match_id", match_id},
      {"label", label},
      {"status", status},
      {"trigger_reason", trigger_reason},
      {"started_utc", started_utc},
      {"ended_utc", ended_utc},
      {"duration_s", SafeFiniteDouble(duration_s)},
      {"total_bytes", total_bytes},
      {"target_fps", SafeFiniteDouble(target_fps)},
      {"bitrate_kbps", bitrate_kbps},
      {"fragment_interval_s", SafeFiniteDouble(fragment_interval_s)},
      {"fms", fms.ToJson()},
      {"has_telemetry", has_telemetry},
      {"telemetry_samples", telemetry_samples},
      {"has_overlays", has_overlays},
      {"overlay_frames", overlay_frames},
      {"event_counts", event_counts.ToJson()},
      {"tracks", std::move(tracks_arr)},
  };
}

std::optional<MatchManifest> MatchManifest::FromJson(const nlohmann::json& j) {
  if (!j.is_object()) return std::nullopt;
  if (!j.contains("match_id") || !j["match_id"].is_string()) {
    return std::nullopt;
  }
  MatchManifest m;
  m.match_id = j["match_id"].get<std::string>();
  if (!IsValidMatchId(m.match_id)) return std::nullopt;
  if (j.contains("label") && j["label"].is_string()) {
    m.label = j["label"].get<std::string>();
  }
  if (j.contains("status") && j["status"].is_string()) {
    const std::string st = j["status"].get<std::string>();
    if (st == "recording" || st == "complete" || st == "recovered") {
      m.status = st;
    } else {
      m.status = "recovered";
    }
  }
  if (j.contains("trigger_reason") && j["trigger_reason"].is_string()) {
    m.trigger_reason = j["trigger_reason"].get<std::string>();
  }
  if (j.contains("started_utc") && j["started_utc"].is_string()) {
    m.started_utc = j["started_utc"].get<std::string>();
  }
  if (j.contains("ended_utc") && j["ended_utc"].is_string()) {
    m.ended_utc = j["ended_utc"].get<std::string>();
  }
  if (j.contains("duration_s") && j["duration_s"].is_number()) {
    m.duration_s = std::max(0.0, SafeFiniteDouble(j["duration_s"].get<double>()));
  }
  if (j.contains("total_bytes") && j["total_bytes"].is_number_integer()) {
    const int64_t v = j["total_bytes"].get<int64_t>();
    if (v >= 0) m.total_bytes = static_cast<uint64_t>(v);
  }
  if (j.contains("target_fps") && j["target_fps"].is_number()) {
    m.target_fps = SafeFiniteDouble(j["target_fps"].get<double>());
  }
  if (j.contains("bitrate_kbps") && j["bitrate_kbps"].is_number_integer()) {
    m.bitrate_kbps = j["bitrate_kbps"].get<int>();
  }
  if (j.contains("fragment_interval_s") &&
      j["fragment_interval_s"].is_number()) {
    m.fragment_interval_s =
        SafeFiniteDouble(j["fragment_interval_s"].get<double>());
  }
  if (j.contains("fms") && j["fms"].is_object()) {
    m.fms = FmsState::FromJson(j["fms"]);
  }
  if (j.contains("has_telemetry") && j["has_telemetry"].is_boolean()) {
    m.has_telemetry = j["has_telemetry"].get<bool>();
  }
  if (j.contains("telemetry_samples") &&
      j["telemetry_samples"].is_number_integer()) {
    const int64_t v = j["telemetry_samples"].get<int64_t>();
    if (v >= 0) m.telemetry_samples = static_cast<uint64_t>(v);
  }
  if (j.contains("has_overlays") && j["has_overlays"].is_boolean()) {
    m.has_overlays = j["has_overlays"].get<bool>();
  }
  if (j.contains("overlay_frames") && j["overlay_frames"].is_number_integer()) {
    const int64_t v = j["overlay_frames"].get<int64_t>();
    if (v >= 0) m.overlay_frames = static_cast<uint64_t>(v);
  }
  if (j.contains("event_counts") && j["event_counts"].is_object()) {
    m.event_counts = MatchEventCounts::FromJson(j["event_counts"]);
  }
  if (j.contains("tracks") && j["tracks"].is_array()) {
    for (const auto& tj : j["tracks"]) {
      MatchTrackManifest tm = MatchTrackManifest::FromJson(tj);
      if (!tm.filename.empty() && IsValidMatchTrackFilename(tm.filename)) {
        m.tracks.push_back(std::move(tm));
      }
    }
  }
  return m;
}

MatchFrameOverlay ExtractMatchFrameOverlay(const FrameResult& result) {
  MatchFrameOverlay out;
  out.width = result.width;
  out.height = result.height;
  out.pose_trust = result.pose_trust;
  out.high_ambiguity_warning = result.high_ambiguity_warning;

  out.tags.reserve(result.tags.size());
  for (const auto& td : result.tags) {
    bool corners_finite = true;
    for (const auto& c : td.corners_px) {
      if (!std::isfinite(c[0]) || !std::isfinite(c[1])) {
        corners_finite = false;
        break;
      }
    }
    if (!corners_finite) continue;

    MatchOverlayTag tag;
    tag.id = td.tag_id;
    tag.corners = td.corners_px;
    if (std::isfinite(td.center_px[0]) && std::isfinite(td.center_px[1])) {
      tag.center = td.center_px;
    } else {
      tag.center = {
          0.25 * (td.corners_px[0][0] + td.corners_px[1][0] +
                  td.corners_px[2][0] + td.corners_px[3][0]),
          0.25 * (td.corners_px[0][1] + td.corners_px[1][1] +
                  td.corners_px[2][1] + td.corners_px[3][1]),
      };
    }
    tag.valid = td.valid;
    tag.rejected_reason = td.reject_reason;
    tag.decision_margin = SafeFiniteDouble(td.decision_margin);
    tag.distance_m = SafeFiniteDouble(td.range_m);
    tag.reproj_error_px = SafeFiniteDouble(td.reprojection_error_px);
    out.tags.push_back(std::move(tag));
  }

  out.objects.reserve(result.objects.size());
  for (const auto& obj : result.objects) {
    const double x = obj.bbox_px[0];
    const double y = obj.bbox_px[1];
    const double w = obj.bbox_px[2];
    const double h = obj.bbox_px[3];
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(w) ||
        !std::isfinite(h) || w < 0.0 || h < 0.0) {
      continue;
    }
    MatchOverlayObject mo;
    mo.label = obj.label;
    mo.class_id = obj.id;
    mo.confidence = SafeFiniteDouble(obj.confidence);
    mo.x_min = x;
    mo.y_min = y;
    mo.x_max = x + w;
    mo.y_max = y + h;
    out.objects.push_back(std::move(mo));
  }
  return out;
}

nlohmann::json MatchRecordingStatus::ToJson() const {
  return {
      {"config", config.ToJson()},
      {"active", active},
      {"active_match_id", active_match_id},
      {"active_match_label", active_match_label},
      {"trigger_reason", trigger_reason},
      {"elapsed_s", SafeFiniteDouble(elapsed_s)},
      {"grace_remaining_s", SafeFiniteDouble(grace_remaining_s)},
      {"frames_written", frames_written},
      {"frames_dropped", frames_dropped},
      {"bytes_written", bytes_written},
      {"disk_used_bytes", disk_used_bytes},
      {"match_count", match_count},
      {"encoder_backend", encoder_backend},
      {"supported", supported},
      {"last_error", last_error},
  };
}

// ============================================================================
// MatchTriggerController
// ============================================================================

void MatchTriggerController::Reset() noexcept {
  saw_disabled_since_max_duration_ = true;
  grace_start_ns_ = 0;
  disconnect_start_ns_ = 0;
}

MatchTriggerDecision MatchTriggerController::Evaluate(
    const MatchRecordingSettings& settings, const FmsState& fms, bool active,
    std::string_view active_reason, int64_t active_start_ns,
    int64_t now_ns) noexcept {
  MatchTriggerDecision out;

  const double max_dur_s = std::clamp(
      std::isfinite(settings.max_duration_s) ? settings.max_duration_s
                                             : kDefaultMatchRecMaxDurationS,
      kMinMatchRecMaxDurationS, kMaxMatchRecMaxDurationS);
  const int64_t max_dur_ns = static_cast<int64_t>(
      std::llround(max_dur_s * static_cast<double>(kNsPerS)));
  const double stop_grace_s = std::clamp(
      std::isfinite(settings.stop_grace_s) ? settings.stop_grace_s
                                           : kDefaultMatchRecStopGraceS,
      kMinMatchRecStopGraceS, kMaxMatchRecStopGraceS);
  const int64_t stop_grace_ns = static_cast<int64_t>(
      std::llround(stop_grace_s * static_cast<double>(kNsPerS)));
  const int64_t disconnect_debounce_ns = static_cast<int64_t>(
      std::llround(kFmsDisconnectDebounceS * static_cast<double>(kNsPerS)));

  // 1. Max duration cap applies to EVERY active session (including manual).
  if (active && active_start_ns > 0 && now_ns >= active_start_ns &&
      (now_ns - active_start_ns) >= max_dur_ns) {
    grace_start_ns_ = 0;
    disconnect_start_ns_ = 0;
    if (active_reason != "manual") {
      saw_disabled_since_max_duration_ = false;
    }
    out.action = MatchTriggerAction::kStop;
    out.reason = "max_duration";
    return out;
  }

  // 2. Manual sessions are never auto-stopped by FMS transitions or mode="off".
  if (active && active_reason == "manual") {
    grace_start_ns_ = 0;
    disconnect_start_ns_ = 0;
    return out;
  }

  const std::string_view mode = settings.trigger_mode;
  if (mode == "off") {
    grace_start_ns_ = 0;
    disconnect_start_ns_ = 0;
    saw_disabled_since_max_duration_ = true;
    if (active) {
      out.action = MatchTriggerAction::kStop;
      out.reason = "trigger_off";
    }
    return out;
  }

  if (mode == "fms_match") {
    const bool fms_att = fms.fms_attached();
    const bool en = fms.enabled();
    if (!fms_att || !en) {
      saw_disabled_since_max_duration_ = true;
    }
    if (!active) {
      grace_start_ns_ = 0;
      disconnect_start_ns_ = 0;
      if (fms_att && en && saw_disabled_since_max_duration_) {
        out.action = MatchTriggerAction::kStart;
        out.reason = "fms_match";
      }
      return out;
    }

    // Active fms_match recording: debounce !fms_attached for 2.0 s.
    double remaining_disconnect_s = -1.0;
    if (!fms_att) {
      if (disconnect_start_ns_ == 0) disconnect_start_ns_ = now_ns;
      const int64_t disc_elapsed =
          std::max<int64_t>(0, now_ns - disconnect_start_ns_);
      if (disc_elapsed >= disconnect_debounce_ns) {
        grace_start_ns_ = 0;
        disconnect_start_ns_ = 0;
        out.action = MatchTriggerAction::kStop;
        out.reason = "fms_disconnected";
        return out;
      }
      remaining_disconnect_s =
          static_cast<double>(disconnect_debounce_ns - disc_elapsed) *
          kSecondsPerNs;
    } else {
      disconnect_start_ns_ = 0;
    }

    // Bridge Auto->Teleop disabled gap using stop_grace_s.
    if (fms_att && en) {
      grace_start_ns_ = 0;
      return out;
    }
    if (grace_start_ns_ == 0) grace_start_ns_ = now_ns;
    const int64_t grace_elapsed = std::max<int64_t>(0, now_ns - grace_start_ns_);
    if (grace_elapsed >= stop_grace_ns) {
      grace_start_ns_ = 0;
      disconnect_start_ns_ = 0;
      out.action = MatchTriggerAction::kStop;
      out.reason = "fms_disabled_grace_elapsed";
      return out;
    }
    double rem_s =
        static_cast<double>(stop_grace_ns - grace_elapsed) * kSecondsPerNs;
    if (remaining_disconnect_s >= 0.0) {
      rem_s = std::min(rem_s, remaining_disconnect_s);
    }
    out.grace_remaining_s = std::max(0.0, rem_s);
    return out;
  }

  if (mode == "fms_attached") {
    const bool fms_att = fms.fms_attached();
    if (!fms_att) {
      saw_disabled_since_max_duration_ = true;
    }
    if (!active) {
      grace_start_ns_ = 0;
      disconnect_start_ns_ = 0;
      if (fms_att && saw_disabled_since_max_duration_) {
        out.action = MatchTriggerAction::kStart;
        out.reason = "fms_attached";
      }
      return out;
    }
    if (fms_att) {
      disconnect_start_ns_ = 0;
      return out;
    }
    if (disconnect_start_ns_ == 0) disconnect_start_ns_ = now_ns;
    const int64_t disc_elapsed =
        std::max<int64_t>(0, now_ns - disconnect_start_ns_);
    if (disc_elapsed >= disconnect_debounce_ns) {
      disconnect_start_ns_ = 0;
      out.action = MatchTriggerAction::kStop;
      out.reason = "fms_disconnected";
      return out;
    }
    out.grace_remaining_s = std::max(
        0.0, static_cast<double>(disconnect_debounce_ns - disc_elapsed) *
                 kSecondsPerNs);
    return out;
  }

  if (mode == "any_enabled") {
    const bool en = fms.enabled();
    if (!en) {
      saw_disabled_since_max_duration_ = true;
    }
    if (!active) {
      grace_start_ns_ = 0;
      disconnect_start_ns_ = 0;
      if (en && saw_disabled_since_max_duration_) {
        out.action = MatchTriggerAction::kStart;
        out.reason = "any_enabled";
      }
      return out;
    }
    if (en) {
      grace_start_ns_ = 0;
      return out;
    }
    if (grace_start_ns_ == 0) grace_start_ns_ = now_ns;
    const int64_t grace_elapsed = std::max<int64_t>(0, now_ns - grace_start_ns_);
    if (grace_elapsed >= stop_grace_ns) {
      grace_start_ns_ = 0;
      out.action = MatchTriggerAction::kStop;
      out.reason = "disabled_grace_elapsed";
      return out;
    }
    out.grace_remaining_s = std::max(
        0.0,
        static_cast<double>(stop_grace_ns - grace_elapsed) * kSecondsPerNs);
    return out;
  }

  return out;
}

// ============================================================================
// MatchVideoRecorder
// ============================================================================

MatchVideoRecorder::MatchVideoRecorder(Options options)
    : matches_dir_(std::move(options.matches_dir)),
      writer_factory_(options.writer_factory
                          ? std::move(options.writer_factory)
                          : VideoTrackWriterFactory(
                                []() { return CreateDefaultVideoTrackWriter(); })),
      on_status_change_(std::move(options.on_status_change)),
      config_(std::move(options.config)) {
  if (auto probe = writer_factory_ ? writer_factory_() : nullptr) {
    encoder_backend_ = probe->codec_name();
    encoder_supported_ = probe->playable_in_browser();
  } else {
    encoder_backend_ = DefaultVideoEncoderBackendName();
    encoder_supported_ = IsHardwareVideoEncoderAvailable();
  }

  std::error_code ec;
  if (!matches_dir_.empty()) {
    std::filesystem::create_directories(matches_dir_, ec);
  }
  RefreshDiskSummaryOnWorker(config_.max_disk_bytes, /*prune=*/true);

  writer_thread_ = std::thread([this]() { WorkerLoop(); });
}

MatchVideoRecorder::~MatchVideoRecorder() { Stop(); }

void MatchVideoRecorder::Stop() {
  if (stopped_.exchange(true, std::memory_order_acq_rel)) {
    return;
  }

  // Atomically stop any active session and mark worker stopping under strict
  // state_mu_ -> queue_mu_ lock ordering so no concurrent Start/Stop command
  // can invert or enqueue after worker_stopping_ becomes true.
  {
    std::lock_guard lock(state_mu_);
    std::lock_guard qlock(queue_mu_);
    if (session_active_) {
      const uint64_t stop_sid = active_session_id_;
      session_active_ = false;
      active_.store(false, std::memory_order_release);
      finalizing_match_ids_.insert(active_match_id_);
      last_finalizing_match_id_ = active_match_id_;
      last_finalizing_label_ = active_label_;
      last_finalizing_trigger_reason_ = active_trigger_reason_;
      grace_remaining_s_ = 0.0;

      ControlCommand cmd;
      cmd.kind = CommandKind::kStop;
      cmd.session_id = stop_sid;
      cmd.timestamp_ns = steady_now_ns();
      cmd.match_id = active_match_id_;
      control_queue_.push_back(std::move(cmd));
      queue_active_session_id_ = 0;
    }
    worker_stopping_ = true;
  }
  queue_cv_.notify_all();
  if (writer_thread_.joinable()) {
    writer_thread_.join();
  }
}

void MatchVideoRecorder::SubmitFrame(std::string_view camera_key,
                                     std::string_view camera_name,
                                     std::shared_ptr<const Frame> frame,
                                     std::optional<MatchFrameOverlay> overlay) {
  // Lock-free fast path when no match is actively recording.
  if (!active_.load(std::memory_order_acquire)) return;
  if (!frame || !frame->holds_image() || camera_key.empty()) return;

  const int64_t wall_now = steady_now_ns();
  std::lock_guard qlock(queue_mu_);
  if (worker_stopping_ || queue_active_session_id_ == 0) return;

  int64_t frame_ts_ns = frame->capture_time_ns();
  if (frame_ts_ns <= 0 ||
      std::abs(frame_ts_ns - queue_session_start_ns_) > kMaxFrameClockSkewNs) {
    frame_ts_ns =
        queue_session_start_ns_ +
        std::max<int64_t>(0, wall_now - queue_wall_start_ns_);
  }

  const std::string key_str(camera_key);
  const double fps =
      std::clamp(queue_target_fps_, kMinMatchRecTargetFps, kMaxMatchRecTargetFps);
  const int64_t min_interval_ns = static_cast<int64_t>(
      std::llround((static_cast<double>(kNsPerS) / fps) *
                   kFramePacingJitterRatio));
  auto last_it = last_accepted_ns_by_cam_.find(key_str);
  if (last_it != last_accepted_ns_by_cam_.end() &&
      frame_ts_ns >= last_it->second &&
      (frame_ts_ns - last_it->second) < min_interval_ns) {
    // Paced out to match target_fps (intentional throttle, not a drop).
    return;
  }

  auto& q = frame_queues_[key_str];
  if (q.size() >= kMatchRecorderMaxQueuePerCamera) {
    dropped_by_cam_[key_str] += 1;
    return;
  }

  last_accepted_ns_by_cam_[key_str] = frame_ts_ns;
  PendingFrame item;
  item.session_id = queue_active_session_id_;
  item.camera_key = key_str;
  item.camera_name = std::string(camera_name.empty() ? camera_key : camera_name);
  item.frame = std::move(frame);
  item.overlay = std::move(overlay);
  item.timestamp_ns = frame_ts_ns;
  q.push_back(std::move(item));
  queue_cv_.notify_one();
}

std::string MatchVideoRecorder::MakeUniqueMatchIdLocked(
    std::string_view sanitized_label) {
  const std::string utc = CurrentUtcCompactTimestamp();
  std::string base = utc;
  if (!sanitized_label.empty()) {
    base += "_" + std::string(sanitized_label);
  }
  if (!IsValidMatchId(base)) {
    base = utc;
  }
  // Pure in-memory collision check against known_match_ids_, active_match_id_,
  // and finalizing_match_ids_ so state_mu_ is NEVER held across disk stat I/O.
  std::string candidate = base;
  for (uint64_t suffix = 2; suffix < 10000; ++suffix) {
    const bool conflicts =
        known_match_ids_.count(candidate) > 0 ||
        candidate == active_match_id_ ||
        finalizing_match_ids_.count(candidate) > 0;
    if (!conflicts) {
      known_match_ids_.insert(candidate);
      return candidate;
    }
    candidate = base + "_" + std::to_string(suffix);
  }
  ++match_id_counter_;
  candidate = base + "_" + std::to_string(match_id_counter_);
  known_match_ids_.insert(candidate);
  return candidate;
}

bool MatchVideoRecorder::UpdateFmsAndTelemetry(
    const FmsState& fms, const MatchTelemetrySnapshot& snap, int64_t now_ns) {
  if (stopped_.load(std::memory_order_acquire)) return false;

  bool state_changed = false;
  bool notify_worker = false;

  {
    std::lock_guard lock(state_mu_);
    if (!has_last_fms_ || !FmsLogicalStateEqual(last_fms_, fms)) {
      state_changed = true;
    }
    last_fms_ = fms;
    has_last_fms_ = true;

    const double prev_grace = grace_remaining_s_;
    const MatchTriggerDecision dec =
        trigger_.Evaluate(config_, fms, session_active_, active_trigger_reason_,
                          active_start_ns_, now_ns);
    grace_remaining_s_ = dec.grace_remaining_s;
    if ((prev_grace > 0.0) != (grace_remaining_s_ > 0.0)) {
      state_changed = true;
    }

    // Acquire queue_mu_ inside state_mu_ (strict order: state_mu_ -> queue_mu_)
    // so Start/Stop state transitions and control_queue_ ordering are atomic.
    std::lock_guard qlock(queue_mu_);
    uint64_t telemetry_sid = 0;
    bool record_telemetry = false;

    if (dec.action == MatchTriggerAction::kStart && !session_active_) {
      if (!worker_stopping_) {
        const std::string fms_label = fms.MatchLabel();
        const std::string label =
            !fms_label.empty()
                ? fms_label
                : (dec.reason == "any_enabled" ? "Enabled Session" : "FMS Match");
        const std::string slug = FmsState::SanitizeLabelForFilename(label);
        const std::string match_id =
            MakeUniqueMatchIdLocked(slug.empty() ? dec.reason : slug);
        const uint64_t sid = ++active_session_id_;
        const int64_t wall_now = steady_now_ns();

        session_active_ = true;
        active_start_ns_ = now_ns;
        active_wall_start_ns_ = wall_now;
        active_match_id_ = match_id;
        active_label_ = label;
        active_trigger_reason_ = dec.reason;
        grace_remaining_s_ = 0.0;
        live_frames_written_ = 0;
        live_frames_dropped_ = 0;
        live_bytes_written_ = 0;
        last_error_.clear();

        MatchManifest init_m;
        init_m.match_id = match_id;
        init_m.label = label;
        init_m.status = "recording";
        init_m.trigger_reason = dec.reason;
        init_m.started_utc = CurrentUtcIso8601();
        init_m.target_fps = config_.target_fps;
        init_m.bitrate_kbps = config_.bitrate_kbps;
        init_m.fragment_interval_s = config_.fragment_interval_s;
        init_m.fms = fms;
        init_m.has_telemetry = config_.record_telemetry;
        live_manifest_ = init_m;

        ControlCommand cmd;
        cmd.kind = CommandKind::kStart;
        cmd.session_id = sid;
        cmd.timestamp_ns = now_ns;
        cmd.match_id = match_id;
        cmd.initial_manifest = std::move(init_m);
        cmd.session_config = config_;

        queue_active_session_id_ = sid;
        queue_target_fps_ = config_.target_fps;
        queue_session_start_ns_ = now_ns;
        queue_wall_start_ns_ = wall_now;
        last_accepted_ns_by_cam_.clear();
        dropped_by_cam_.clear();
        control_queue_.push_back(std::move(cmd));
        active_.store(true, std::memory_order_release);

        telemetry_sid = sid;
        record_telemetry = config_.record_telemetry;
        state_changed = true;
        notify_worker = true;
      }
    } else if (dec.action == MatchTriggerAction::kStop && session_active_) {
      const uint64_t sid = active_session_id_;
      const std::string stopping_id = active_match_id_;
      session_active_ = false;
      active_.store(false, std::memory_order_release);
      finalizing_match_ids_.insert(stopping_id);
      last_finalizing_match_id_ = stopping_id;
      last_finalizing_label_ = active_label_;
      last_finalizing_trigger_reason_ = active_trigger_reason_;
      grace_remaining_s_ = 0.0;

      if (!worker_stopping_) {
        ControlCommand cmd;
        cmd.kind = CommandKind::kStop;
        cmd.session_id = sid;
        cmd.timestamp_ns = now_ns;
        cmd.match_id = stopping_id;
        queue_active_session_id_ = 0;
        control_queue_.push_back(std::move(cmd));
        notify_worker = true;
      } else {
        finalizing_match_ids_.erase(stopping_id);
      }
      state_changed = true;
    } else if (session_active_) {
      telemetry_sid = active_session_id_;
      record_telemetry = config_.record_telemetry;
    }

    if (telemetry_sid != 0 && !worker_stopping_) {
      if (telemetry_queue_.size() >= kMaxPendingTelemetryItems) {
        telemetry_queue_.pop_front();
      }
      PendingTelemetry pt;
      pt.session_id = telemetry_sid;
      pt.now_ns = now_ns;
      pt.fms = fms;
      if (record_telemetry) {
        pt.snapshot = snap;
      }
      telemetry_queue_.push_back(std::move(pt));
      notify_worker = true;
    }
  }

  if (notify_worker) {
    queue_cv_.notify_one();
  }
  return state_changed;
}

MatchControlResult MatchVideoRecorder::StartManual(std::string_view label,
                                                   int64_t now_ns,
                                                   MatchManifest* out,
                                                   std::string* error) {
  if (stopped_.load(std::memory_order_acquire)) {
    if (error) *error = "match recorder is stopped";
    return MatchControlResult::kError;
  }

  auto promise =
      std::make_shared<std::promise<std::pair<bool, std::string>>>();
  auto future = promise->get_future();
  auto res_manifest = std::make_shared<MatchManifest>();
  const int64_t wall_now = steady_now_ns();

  {
    std::lock_guard lock(state_mu_);
    if (session_active_) {
      if (error) *error = "a match recording is already active";
      return MatchControlResult::kAlreadyActive;
    }

    std::lock_guard qlock(queue_mu_);
    if (worker_stopping_) {
      if (error) *error = "match recorder is stopped";
      return MatchControlResult::kError;
    }

    std::string trimmed_label(label);
    while (!trimmed_label.empty() &&
           std::isspace(static_cast<unsigned char>(trimmed_label.front())) != 0) {
      trimmed_label.erase(trimmed_label.begin());
    }
    while (!trimmed_label.empty() &&
           std::isspace(static_cast<unsigned char>(trimmed_label.back())) != 0) {
      trimmed_label.pop_back();
    }
    if (trimmed_label.empty()) {
      const std::string fms_label = last_fms_.MatchLabel();
      trimmed_label = !fms_label.empty() ? fms_label : "Manual";
    }
    const std::string slug = FmsState::SanitizeLabelForFilename(trimmed_label);
    const std::string match_id =
        MakeUniqueMatchIdLocked(slug.empty() ? "manual" : slug);
    const uint64_t sid = ++active_session_id_;

    session_active_ = true;
    active_start_ns_ = now_ns;
    active_wall_start_ns_ = wall_now;
    active_match_id_ = match_id;
    active_label_ = trimmed_label;
    active_trigger_reason_ = "manual";
    grace_remaining_s_ = 0.0;
    live_frames_written_ = 0;
    live_frames_dropped_ = 0;
    live_bytes_written_ = 0;
    last_error_.clear();

    MatchManifest init_m;
    init_m.match_id = match_id;
    init_m.label = trimmed_label;
    init_m.status = "recording";
    init_m.trigger_reason = "manual";
    init_m.started_utc = CurrentUtcIso8601();
    init_m.target_fps = config_.target_fps;
    init_m.bitrate_kbps = config_.bitrate_kbps;
    init_m.fragment_interval_s = config_.fragment_interval_s;
    init_m.fms = last_fms_;
    init_m.has_telemetry = config_.record_telemetry;
    live_manifest_ = init_m;

    ControlCommand cmd;
    cmd.kind = CommandKind::kStart;
    cmd.session_id = sid;
    cmd.timestamp_ns = now_ns;
    cmd.match_id = match_id;
    cmd.initial_manifest = std::move(init_m);
    cmd.session_config = config_;
    cmd.done_promise = promise;
    cmd.result_manifest = res_manifest;

    queue_active_session_id_ = sid;
    queue_target_fps_ = config_.target_fps;
    queue_session_start_ns_ = now_ns;
    queue_wall_start_ns_ = wall_now;
    last_accepted_ns_by_cam_.clear();
    dropped_by_cam_.clear();
    control_queue_.push_back(std::move(cmd));
    active_.store(true, std::memory_order_release);
  }
  queue_cv_.notify_one();

  const auto [ok, err_msg] = future.get();
  if (!ok) {
    if (error) *error = err_msg;
    return MatchControlResult::kError;
  }
  if (out) *out = *res_manifest;
  return MatchControlResult::kOk;
}

MatchControlResult MatchVideoRecorder::StopActive(int64_t now_ns,
                                                  MatchManifest* out,
                                                  std::string* error) {
  if (stopped_.load(std::memory_order_acquire)) {
    if (error) *error = "match recorder is stopped";
    return MatchControlResult::kError;
  }

  auto promise =
      std::make_shared<std::promise<std::pair<bool, std::string>>>();
  auto future = promise->get_future();
  auto res_manifest = std::make_shared<MatchManifest>();

  {
    std::lock_guard lock(state_mu_);
    if (!session_active_) {
      if (error) *error = "no match recording is currently active";
      return MatchControlResult::kNotActive;
    }

    std::lock_guard qlock(queue_mu_);
    if (worker_stopping_) {
      if (error) *error = "match recorder is stopped";
      return MatchControlResult::kError;
    }

    const uint64_t stop_sid = active_session_id_;
    const std::string stopping_id = active_match_id_;
    session_active_ = false;
    active_.store(false, std::memory_order_release);
    finalizing_match_ids_.insert(stopping_id);
    last_finalizing_match_id_ = stopping_id;
    last_finalizing_label_ = active_label_;
    last_finalizing_trigger_reason_ = active_trigger_reason_;
    grace_remaining_s_ = 0.0;

    queue_active_session_id_ = 0;
    ControlCommand cmd;
    cmd.kind = CommandKind::kStop;
    cmd.session_id = stop_sid;
    cmd.timestamp_ns = now_ns;
    cmd.match_id = stopping_id;
    cmd.done_promise = promise;
    cmd.result_manifest = res_manifest;
    control_queue_.push_back(std::move(cmd));
  }
  queue_cv_.notify_one();

  const auto [ok, err_msg] = future.get();
  if (!ok) {
    if (error) *error = err_msg;
    return MatchControlResult::kError;
  }
  if (out) *out = *res_manifest;
  return MatchControlResult::kOk;
}

bool MatchVideoRecorder::UpdateConfig(const MatchRecordingSettings& config,
                                      std::string* error) {
  if (!ValidateSettings(config, error)) {
    return false;
  }
  {
    std::lock_guard lock(state_mu_);
    config_ = config;
  }
  if (!stopped_.load(std::memory_order_acquire)) {
    {
      std::lock_guard qlock(queue_mu_);
      ControlCommand cmd;
      cmd.kind = CommandKind::kPrune;
      cmd.session_config = config;
      control_queue_.push_back(std::move(cmd));
    }
    queue_cv_.notify_one();
  }
  return true;
}

MatchRecordingSettings MatchVideoRecorder::GetConfig() const {
  std::lock_guard lock(state_mu_);
  return config_;
}

std::string MatchVideoRecorder::ActiveMatchId() const {
  std::lock_guard lock(state_mu_);
  return session_active_ ? active_match_id_ : std::string();
}

MatchRecordingStatus MatchVideoRecorder::GetStatus(int64_t now_ns) const {
  MatchRecordingStatus st;
  std::lock_guard lock(state_mu_);
  st.config = config_;
  const bool finalizing = !finalizing_match_ids_.empty();
  // Report active=true until background finalization finishes writing the
  // atomic "complete" manifest so API/UI clients observing active==false never
  // read a still-"recording" or half-flushed match from /api/matches.
  st.active = session_active_ || finalizing;
  if (session_active_) {
    st.active_match_id = active_match_id_;
    st.active_match_label = active_label_;
    st.trigger_reason = active_trigger_reason_;
    if (active_start_ns_ > 0 && now_ns >= active_start_ns_) {
      st.elapsed_s =
          static_cast<double>(now_ns - active_start_ns_) * kSecondsPerNs;
    }
    st.grace_remaining_s = grace_remaining_s_;
    st.frames_written = live_frames_written_;
    st.frames_dropped = live_frames_dropped_;
    st.bytes_written = live_bytes_written_;
  } else if (finalizing) {
    st.active_match_id = last_finalizing_match_id_;
    st.active_match_label = last_finalizing_label_;
    st.trigger_reason = last_finalizing_trigger_reason_;
  }
  st.disk_used_bytes = disk_used_bytes_;
  st.match_count = match_count_;
  st.encoder_backend = encoder_backend_;
  st.supported = encoder_supported_;
  st.last_error = last_error_;
  return st;
}

nlohmann::json MatchVideoRecorder::GetStatusJson(int64_t now_ns) const {
  return GetStatus(now_ns).ToJson();
}

void MatchVideoRecorder::FlushForTesting() {
  if (stopped_.load(std::memory_order_acquire)) return;
  auto promise =
      std::make_shared<std::promise<std::pair<bool, std::string>>>();
  auto future = promise->get_future();
  {
    std::lock_guard qlock(queue_mu_);
    if (worker_stopping_) return;
    ControlCommand cmd;
    cmd.kind = CommandKind::kFlush;
    cmd.done_promise = promise;
    control_queue_.push_back(std::move(cmd));
  }
  queue_cv_.notify_one();
  (void)future.get();
}

std::vector<MatchManifest> MatchVideoRecorder::ListMatches(
    uint64_t* total_disk_bytes) const {
  std::string active_id;
  std::set<std::string> finalizing_ids;
  std::optional<MatchManifest> active_copy;
  {
    std::lock_guard lock(state_mu_);
    if (session_active_) {
      active_id = active_match_id_;
      active_copy = live_manifest_;
    }
    finalizing_ids = finalizing_match_ids_;
  }

  std::vector<MatchManifest> result;
  uint64_t disk_total = 0;

  std::lock_guard dlock(disk_mu_);
  std::error_code ec;
  if (!matches_dir_.empty() && std::filesystem::is_directory(matches_dir_, ec)) {
    for (const auto& entry :
         std::filesystem::directory_iterator(matches_dir_, ec)) {
      if (ec) break;
      const auto st = entry.symlink_status(ec);
      if (ec || !std::filesystem::is_directory(st)) continue;
      const std::string dir_name = entry.path().filename().string();
      if (!IsValidMatchId(dir_name)) continue;

      const uint64_t dir_bytes = DirectorySizeBytes(entry.path());
      disk_total += dir_bytes;

      if (active_copy.has_value() && dir_name == active_id) {
        MatchManifest live = *active_copy;
        live.total_bytes = std::max(live.total_bytes, dir_bytes);
        result.push_back(std::move(live));
        continue;
      }

      const bool is_busy =
          (!active_id.empty() && dir_name == active_id) ||
          (finalizing_ids.count(dir_name) > 0);
      if (auto loaded = LoadManifestFromDisk(entry.path(), is_busy)) {
        if (loaded->total_bytes == 0 && dir_bytes > 0) {
          loaded->total_bytes = dir_bytes;
        }
        result.push_back(std::move(*loaded));
      }
    }
  }

  std::sort(result.begin(), result.end(),
            [](const MatchManifest& a, const MatchManifest& b) {
              if (a.started_utc != b.started_utc) {
                return a.started_utc > b.started_utc;
              }
              return a.match_id > b.match_id;
            });

  if (total_disk_bytes) *total_disk_bytes = disk_total;
  return result;
}

std::optional<MatchManifest> MatchVideoRecorder::GetMatch(
    std::string_view match_id) const {
  if (!IsValidMatchId(match_id)) return std::nullopt;

  std::string active_id;
  std::set<std::string> finalizing_ids;
  std::optional<MatchManifest> active_copy;
  {
    std::lock_guard lock(state_mu_);
    if (session_active_) {
      active_id = active_match_id_;
      active_copy = live_manifest_;
    }
    finalizing_ids = finalizing_match_ids_;
  }

  if (active_copy.has_value() && match_id == active_id) {
    return active_copy;
  }

  std::lock_guard dlock(disk_mu_);
  const auto match_dir = matches_dir_ / std::string(match_id);
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(match_dir, ec);
  if (ec || !std::filesystem::is_directory(st)) {
    return std::nullopt;
  }
  const bool is_busy =
      (!active_id.empty() && match_id == active_id) ||
      (finalizing_ids.count(std::string(match_id)) > 0);
  return LoadManifestFromDisk(match_dir, is_busy);
}

bool MatchVideoRecorder::ReadTelemetry(std::string_view match_id,
                                       nlohmann::json* out_samples,
                                       std::string* error) const {
  if (!out_samples) return false;
  if (!IsValidMatchId(match_id)) {
    if (error) *error = "invalid match_id";
    return false;
  }

  std::filesystem::path telemetry_path;
  {
    std::lock_guard dlock(disk_mu_);
    const auto match_dir = matches_dir_ / std::string(match_id);
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(match_dir, ec);
    if (ec || !std::filesystem::is_directory(st)) {
      if (error) *error = "match not found";
      return false;
    }
    telemetry_path = match_dir / "telemetry.jsonl";
    const auto tst = std::filesystem::symlink_status(telemetry_path, ec);
    if (ec || !std::filesystem::is_regular_file(tst)) {
      *out_samples = nlohmann::json::array();
      return true;
    }
  }

  std::ifstream in(telemetry_path);
  if (!in.is_open()) {
    if (error) *error = "failed to open telemetry.jsonl";
    return false;
  }
  nlohmann::json samples = nlohmann::json::array();
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    // Tolerate a truncated/corrupt final line written mid-power-cut.
    auto parsed =
        nlohmann::json::parse(line, /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded() || !parsed.is_object()) continue;
    samples.push_back(std::move(parsed));
  }
  *out_samples = std::move(samples);
  return true;
}

bool MatchVideoRecorder::ReadOverlays(std::string_view match_id,
                                      nlohmann::json* out_cameras_obj,
                                      std::string* error) const {
  if (!out_cameras_obj) return false;
  if (!IsValidMatchId(match_id)) {
    if (error) *error = "invalid match_id";
    return false;
  }

  std::filesystem::path overlays_path;
  {
    std::lock_guard dlock(disk_mu_);
    const auto match_dir = matches_dir_ / std::string(match_id);
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(match_dir, ec);
    if (ec || !std::filesystem::is_directory(st)) {
      if (error) *error = "match not found";
      return false;
    }
    overlays_path = match_dir / "overlays.jsonl";
    const auto ost = std::filesystem::symlink_status(overlays_path, ec);
    if (ec || !std::filesystem::exists(ost)) {
      *out_cameras_obj = nlohmann::json::object();
      return true;
    }
    if (std::filesystem::is_symlink(ost) ||
        !std::filesystem::is_regular_file(ost)) {
      if (error) *error = "invalid overlays.jsonl";
      return false;
    }
  }

  std::ifstream in(overlays_path);
  if (!in.is_open()) {
    if (error) *error = "failed to open overlays.jsonl";
    return false;
  }

  std::map<std::string, std::vector<std::pair<double, nlohmann::json>>> by_cam;
  std::string line;
  while (std::getline(in, line)) {
    if (line.empty()) continue;
    // Tolerate a truncated/corrupt final line written mid-power-cut.
    auto parsed =
        nlohmann::json::parse(line, /*cb=*/nullptr, /*allow_exceptions=*/false);
    if (parsed.is_discarded() || !parsed.is_object()) continue;
    if (!parsed.contains("camera_key") || !parsed["camera_key"].is_string()) {
      continue;
    }
    if (!parsed.contains("t_s") || !parsed["t_s"].is_number()) {
      continue;
    }
    const double t_s = parsed["t_s"].get<double>();
    if (!std::isfinite(t_s)) continue;
    const std::string cam_key = parsed["camera_key"].get<std::string>();
    if (cam_key.empty()) continue;

    nlohmann::json frame_entry = {
        {"t_s", t_s},
        {"width", parsed.value("width", 0u)},
        {"height", parsed.value("height", 0u)},
        {"pose_trust", parsed.value("pose_trust", std::string("invalid"))},
        {"high_ambiguity_warning",
         parsed.value("high_ambiguity_warning", false)},
        {"tags", (parsed.contains("tags") && parsed["tags"].is_array())
                     ? std::move(parsed["tags"])
                     : nlohmann::json::array()},
        {"objects", (parsed.contains("objects") && parsed["objects"].is_array())
                        ? std::move(parsed["objects"])
                        : nlohmann::json::array()},
    };
    by_cam[cam_key].emplace_back(t_s, std::move(frame_entry));
  }

  nlohmann::json cameras_obj = nlohmann::json::object();
  for (auto& [cam_key, frames] : by_cam) {
    std::stable_sort(
        frames.begin(), frames.end(),
        [](const auto& a, const auto& b) { return a.first < b.first; });
    nlohmann::json arr = nlohmann::json::array();
    for (auto& [_, entry] : frames) {
      arr.push_back(std::move(entry));
    }
    cameras_obj[cam_key] = std::move(arr);
  }
  *out_cameras_obj = std::move(cameras_obj);
  return true;
}

std::optional<std::filesystem::path> MatchVideoRecorder::ResolveVideoFilePath(
    std::string_view match_id, std::string_view filename) const {
  if (!IsValidMatchId(match_id) || !IsValidMatchTrackFilename(filename)) {
    return std::nullopt;
  }
  if (matches_dir_.empty()) return std::nullopt;

  std::error_code ec;
  const auto match_dir = matches_dir_ / std::string(match_id);
  const auto dir_st = std::filesystem::symlink_status(match_dir, ec);
  if (ec || !std::filesystem::is_directory(dir_st)) {
    return std::nullopt;
  }
  const auto candidate = match_dir / std::string(filename);
  const auto file_st = std::filesystem::symlink_status(candidate, ec);
  if (ec || !std::filesystem::is_regular_file(file_st)) {
    return std::nullopt;
  }

  // Verify canonical path stays strictly within the match directory.
  const auto canon_dir = std::filesystem::weakly_canonical(match_dir, ec);
  if (ec) return std::nullopt;
  const auto canon_file = std::filesystem::weakly_canonical(candidate, ec);
  if (ec) return std::nullopt;
  if (canon_file.parent_path() != canon_dir) {
    return std::nullopt;
  }
  return canon_file;
}

MatchDeleteResult MatchVideoRecorder::DeleteMatch(std::string_view match_id,
                                                  std::string* error) {
  if (!IsValidMatchId(match_id)) {
    if (error) *error = "invalid match_id";
    return MatchDeleteResult::kInvalidId;
  }
  {
    std::lock_guard lock(state_mu_);
    if ((session_active_ && active_match_id_ == match_id) ||
        finalizing_match_ids_.count(std::string(match_id)) > 0) {
      if (error) *error = "cannot delete an active match recording";
      return MatchDeleteResult::kActiveMatch;
    }
  }

  uint64_t new_disk_total = 0;
  uint32_t new_count = 0;
  {
    std::lock_guard dlock(disk_mu_);
    const auto match_dir = matches_dir_ / std::string(match_id);
    std::error_code ec;
    const auto st = std::filesystem::symlink_status(match_dir, ec);
    if (ec || !std::filesystem::is_directory(st)) {
      if (error) *error = "match not found";
      return MatchDeleteResult::kNotFound;
    }
    std::filesystem::remove_all(match_dir, ec);
    if (ec) {
      if (error) *error = "failed to delete match directory: " + ec.message();
      return MatchDeleteResult::kError;
    }

    if (std::filesystem::is_directory(matches_dir_, ec)) {
      for (const auto& entry :
           std::filesystem::directory_iterator(matches_dir_, ec)) {
        if (ec) break;
        const auto est = entry.symlink_status(ec);
        if (ec || !std::filesystem::is_directory(est)) continue;
        if (!IsValidMatchId(entry.path().filename().string())) continue;
        new_disk_total += DirectorySizeBytes(entry.path());
        ++new_count;
      }
    }
  }

  {
    std::lock_guard lock(state_mu_);
    known_match_ids_.erase(std::string(match_id));
    disk_used_bytes_ = new_disk_total;
    match_count_ = new_count;
  }
  return MatchDeleteResult::kDeleted;
}

// ============================================================================
// Worker Thread Loop & Session Lifecycle
// ============================================================================

void MatchVideoRecorder::WorkerLoop() {
  size_t rr_cursor = 0;

  while (true) {
    std::optional<ControlCommand> cmd_to_run;
    std::optional<PendingTelemetry> tel_to_run;
    std::optional<PendingFrame> frame_to_run;
    bool exit_now = false;
    const uint64_t ws_id =
        worker_session_.has_value() ? worker_session_->session_id : 0;

    {
      std::unique_lock qlock(queue_mu_);
      queue_cv_.wait(qlock, [&]() {
        if (!control_queue_.empty() || !telemetry_queue_.empty()) return true;
        for (const auto& [_, q] : frame_queues_) {
          if (!q.empty()) return true;
        }
        return worker_stopping_;
      });

      // 1. Prioritize kStart so newly started sessions open before their
      //    frames/telemetry are dequeued.
      if (!control_queue_.empty() &&
          control_queue_.front().kind == CommandKind::kStart) {
        cmd_to_run = std::move(control_queue_.front());
        control_queue_.pop_front();
      } else if (ws_id != 0 && !telemetry_queue_.empty() &&
                 telemetry_queue_.front().session_id <= ws_id) {
        // 2. Drain telemetry belonging to the active (or older) session ahead
        //    of kStop / kFlush, leaving newer-session telemetry queued.
        tel_to_run = std::move(telemetry_queue_.front());
        telemetry_queue_.pop_front();
      } else {
        // 3. Round-robin pop one frame for the active (or older) session across
        //    camera queues, never consuming frames queued for a future session.
        std::vector<std::string> eligible_keys;
        if (ws_id != 0) {
          eligible_keys.reserve(frame_queues_.size());
          for (const auto& [k, q] : frame_queues_) {
            if (!q.empty() && q.front().session_id <= ws_id) {
              eligible_keys.push_back(k);
            }
          }
        }
        if (!eligible_keys.empty()) {
          const size_t idx = rr_cursor % eligible_keys.size();
          rr_cursor = (idx + 1) % eligible_keys.size();
          auto& q = frame_queues_[eligible_keys[idx]];
          frame_to_run = std::move(q.front());
          q.pop_front();
        } else if (!control_queue_.empty()) {
          // 4. All pending frames & telemetry for ws_id drained: run kStop /
          //    kFlush / kPrune now.
          cmd_to_run = std::move(control_queue_.front());
          control_queue_.pop_front();
        } else if (ws_id == 0) {
          // 5. Discard any orphaned frames/telemetry from a failed/stopped
          //    session when no control commands remain pending.
          telemetry_queue_.clear();
          for (auto& [_, q] : frame_queues_) {
            q.clear();
          }
          if (worker_stopping_) {
            exit_now = true;
          }
        } else if (worker_stopping_) {
          exit_now = true;
        }
      }
    }

    if (exit_now) {
      // Defensive finalization if Stop() raced with StopActive() before kStop
      // was enqueued so an open session always flushes cleanly on shutdown.
      if (worker_session_.has_value()) {
        ControlCommand final_stop;
        final_stop.kind = CommandKind::kStop;
        final_stop.session_id = worker_session_->session_id;
        final_stop.timestamp_ns = steady_now_ns();
        MatchManifest ignored_m;
        std::string ignored_err;
        (void)HandleStopOnWorker(final_stop, &ignored_m, &ignored_err);
      }
      break;
    }

    if (cmd_to_run.has_value()) {
      auto& cmd = *cmd_to_run;
      if (cmd.kind == CommandKind::kStart) {
        std::string err;
        const bool ok = HandleStartOnWorker(cmd, &err);
        if (ok && cmd.result_manifest && worker_session_.has_value()) {
          *cmd.result_manifest = worker_session_->manifest;
        }
        if (cmd.done_promise) {
          cmd.done_promise->set_value({ok, err});
        }
      } else if (cmd.kind == CommandKind::kStop) {
        std::string err;
        MatchManifest final_m;
        const bool ok = HandleStopOnWorker(cmd, &final_m, &err);
        if (cmd.result_manifest) {
          *cmd.result_manifest = std::move(final_m);
        }
        if (cmd.done_promise) {
          cmd.done_promise->set_value({ok, err});
        }
      } else if (cmd.kind == CommandKind::kPrune) {
        RefreshDiskSummaryOnWorker(cmd.session_config.max_disk_bytes,
                                   /*prune=*/true);
      } else if (cmd.kind == CommandKind::kFlush) {
        if (worker_session_.has_value()) {
          if (worker_session_->telemetry_file) {
            if (std::fflush(worker_session_->telemetry_file) == 0) {
              const off_t pos = ::ftello(worker_session_->telemetry_file);
              if (pos >= 0) {
                worker_session_->telemetry_flushed_bytes =
                    static_cast<int64_t>(pos);
              }
            }
          }
          if (worker_session_->overlays_file) {
            if (std::fflush(worker_session_->overlays_file) == 0) {
              const off_t pos = ::ftello(worker_session_->overlays_file);
              if (pos >= 0) {
                worker_session_->overlays_flushed_bytes =
                    static_cast<int64_t>(pos);
              }
            }
          }
          FlushActiveManifestOnWorker(/*force_sync=*/true);
        }
        if (cmd.done_promise) {
          cmd.done_promise->set_value({true, ""});
        }
      }
    } else if (tel_to_run.has_value()) {
      HandleTelemetryOnWorker(*tel_to_run);
    } else if (frame_to_run.has_value()) {
      HandleFrameOnWorker(*frame_to_run);
    }
  }
}

bool MatchVideoRecorder::HandleStartOnWorker(const ControlCommand& cmd,
                                             std::string* error) {
  // Defensive: finalize any lingering session if a prior async stop was missed.
  if (worker_session_.has_value()) {
    ControlCommand synthetic_stop;
    synthetic_stop.kind = CommandKind::kStop;
    synthetic_stop.session_id = worker_session_->session_id;
    synthetic_stop.timestamp_ns = cmd.timestamp_ns;
    MatchManifest ignored_m;
    std::string ignored_err;
    (void)HandleStopOnWorker(synthetic_stop, &ignored_m, &ignored_err);
  }

  // Enforce disk quota before creating a new match directory.
  RefreshDiskSummaryOnWorker(cmd.session_config.max_disk_bytes, /*prune=*/true);

  if (matches_dir_.empty()) {
    const std::string err = "matches_dir is empty";
    if (error) *error = err;
    {
      std::lock_guard lock(state_mu_);
      std::lock_guard qlock(queue_mu_);
      last_error_ = err;
      known_match_ids_.erase(cmd.initial_manifest.match_id);
      if (active_session_id_ == cmd.session_id) {
        session_active_ = false;
        active_.store(false, std::memory_order_release);
        if (queue_active_session_id_ == cmd.session_id) {
          queue_active_session_id_ = 0;
        }
      }
    }
    if (on_status_change_) on_status_change_();
    return false;
  }

  const auto match_dir = matches_dir_ / cmd.initial_manifest.match_id;
  std::string disk_err;
  {
    std::lock_guard dlock(disk_mu_);
    std::error_code ec;
    std::filesystem::create_directories(match_dir, ec);
    if (ec) {
      disk_err = "failed to create match directory: " + ec.message();
    } else {
      std::string werr;
      if (!WriteManifestAtomic(match_dir, cmd.initial_manifest, &werr)) {
        disk_err = std::move(werr);
      }
    }
  }
  if (!disk_err.empty()) {
    if (error) *error = disk_err;
    {
      std::lock_guard slock(state_mu_);
      std::lock_guard qlock(queue_mu_);
      last_error_ = disk_err;
      known_match_ids_.erase(cmd.initial_manifest.match_id);
      if (active_session_id_ == cmd.session_id) {
        session_active_ = false;
        active_.store(false, std::memory_order_release);
        if (queue_active_session_id_ == cmd.session_id) {
          queue_active_session_id_ = 0;
        }
      }
    }
    if (on_status_change_) on_status_change_();
    return false;
  }

  ActiveSessionWorkerState sess;
  sess.session_id = cmd.session_id;
  sess.match_dir = match_dir;
  sess.config = cmd.session_config;
  sess.manifest = cmd.initial_manifest;
  sess.start_ns = cmd.timestamp_ns;
  sess.wall_start_ns = steady_now_ns();
  sess.last_telemetry_flush_ns = cmd.timestamp_ns;
  sess.last_overlays_flush_ns = cmd.timestamp_ns;
  sess.last_manifest_flush_ns = cmd.timestamp_ns;
  if (sess.config.record_telemetry) {
    const auto tel_path = match_dir / "telemetry.jsonl";
    sess.telemetry_file = std::fopen(tel_path.string().c_str(), "wb");
    if (!sess.telemetry_file) {
      sess.manifest.has_telemetry = false;
    }
  }
  worker_session_ = std::move(sess);
  SyncLiveManifestToState(*worker_session_);
  RefreshDiskSummaryOnWorker(cmd.session_config.max_disk_bytes,
                             /*prune=*/false);
  return true;
}

void MatchVideoRecorder::HandleFrameOnWorker(const PendingFrame& item) {
  if (!worker_session_.has_value()) return;
  auto& sess = *worker_session_;
  if (item.session_id != sess.session_id) return;
  if (!item.frame || !item.frame->holds_image()) return;

  bool track_opened = false;
  auto it = sess.tracks_by_key.find(item.camera_key);
  if (it == sess.tracks_by_key.end()) {
    ActiveTrack track;
    track.meta.camera_key = item.camera_key;
    track.meta.camera_name = item.camera_name;
    track.meta.fps = sess.config.target_fps;

    uint32_t out_w = 0;
    uint32_t out_h = 0;
    if (!ComputeScaledEvenDimensions(item.frame->width(), item.frame->height(),
                                     sess.config.max_dimension_px, &out_w,
                                     &out_h)) {
      track.open_failed = true;
      sess.tracks_by_key.emplace(item.camera_key, std::move(track));
      return;
    }

    auto writer = writer_factory_ ? writer_factory_() : nullptr;
    if (!writer) {
      track.open_failed = true;
      sess.tracks_by_key.emplace(item.camera_key, std::move(track));
      return;
    }

    const std::string base_slug =
        SanitizeCameraSlug(item.camera_name, item.camera_key);
    const int slug_idx = ++sess.used_slugs[base_slug];
    const std::string ext = writer->file_extension();
    const std::string filename =
        (slug_idx == 1) ? (base_slug + ext)
                        : (base_slug + "_" + std::to_string(slug_idx) + ext);

    std::string open_err;
    if (!writer->Open(sess.match_dir / filename, out_w, out_h,
                      sess.config.target_fps, sess.config.bitrate_kbps,
                      sess.config.fragment_interval_s, &open_err)) {
      track.open_failed = true;
      {
        std::lock_guard lock(state_mu_);
        last_error_ = "video track open failed (" + item.camera_name + "): " +
                      open_err;
      }
      sess.tracks_by_key.emplace(item.camera_key, std::move(track));
      return;
    }

    track.meta.filename = filename;
    track.meta.width = writer->output_width();
    track.meta.height = writer->output_height();
    track.meta.codec = writer->codec_name();
    track.meta.mime_type = writer->mime_type();
    track.meta.playable_in_browser = writer->playable_in_browser();
    track.writer = std::move(writer);

    auto [ins_it, _] =
        sess.tracks_by_key.emplace(item.camera_key, std::move(track));
    it = ins_it;
    track_opened = true;
  }

  auto& track = it->second;
  if (track.open_failed || !track.writer) {
    track.meta.frames_dropped += 1;
    return;
  }

  const double pts_s =
      (item.timestamp_ns > sess.start_ns)
          ? static_cast<double>(item.timestamp_ns - sess.start_ns) *
                kSecondsPerNs
          : 0.0;
  std::string write_err;
  if (!track.writer->WriteFrame(*item.frame, pts_s, &write_err)) {
    track.meta.frames_dropped += 1;
    if (!write_err.empty()) {
      std::lock_guard lock(state_mu_);
      last_error_ = write_err;
    }
  } else {
    track.meta.frames_written = track.writer->frames_written();
    track.meta.bytes_written = track.writer->bytes_written();

    if (sess.config.record_telemetry && item.overlay.has_value()) {
      if (sess.overlays_file == nullptr) {
        const auto ov_path = sess.match_dir / "overlays.jsonl";
        sess.overlays_file = std::fopen(ov_path.string().c_str(), "wb");
      }
      if (sess.overlays_file != nullptr) {
        const auto& ov = *item.overlay;
        nlohmann::json tags_arr = nlohmann::json::array();
        for (const auto& t : ov.tags) {
          tags_arr.push_back({
              {"id", t.id},
              {"corners",
               {
                   {SafeFiniteDouble(t.corners[0][0]),
                    SafeFiniteDouble(t.corners[0][1])},
                   {SafeFiniteDouble(t.corners[1][0]),
                    SafeFiniteDouble(t.corners[1][1])},
                   {SafeFiniteDouble(t.corners[2][0]),
                    SafeFiniteDouble(t.corners[2][1])},
                   {SafeFiniteDouble(t.corners[3][0]),
                    SafeFiniteDouble(t.corners[3][1])},
               }},
              {"center",
               {SafeFiniteDouble(t.center[0]), SafeFiniteDouble(t.center[1])}},
              {"valid", t.valid},
              {"rejected_reason", t.rejected_reason},
              {"decision_margin", SafeFiniteDouble(t.decision_margin)},
              {"distance_m", SafeFiniteDouble(t.distance_m)},
              {"reproj_error_px", SafeFiniteDouble(t.reproj_error_px)},
          });
        }
        nlohmann::json objs_arr = nlohmann::json::array();
        for (const auto& o : ov.objects) {
          objs_arr.push_back({
              {"label", o.label},
              {"class_id", o.class_id},
              {"confidence", SafeFiniteDouble(o.confidence)},
              {"x_min", SafeFiniteDouble(o.x_min)},
              {"y_min", SafeFiniteDouble(o.y_min)},
              {"x_max", SafeFiniteDouble(o.x_max)},
              {"y_max", SafeFiniteDouble(o.y_max)},
          });
        }
        const uint32_t ov_w = ov.width > 0 ? ov.width : item.frame->width();
        const uint32_t ov_h = ov.height > 0 ? ov.height : item.frame->height();
        const nlohmann::json ov_line = {
            {"camera_key", item.camera_key},
            {"t_s", SafeFiniteDouble(pts_s)},
            {"width", ov_w},
            {"height", ov_h},
            {"pose_trust", ov.pose_trust},
            {"high_ambiguity_warning", ov.high_ambiguity_warning},
            {"tags", std::move(tags_arr)},
            {"objects", std::move(objs_arr)},
        };
        const std::string line = ov_line.dump() + "\n";
        const int64_t flush_ov_ns = static_cast<int64_t>(std::llround(
            kMatchTelemetryFlushIntervalS * static_cast<double>(kNsPerS)));
        const bool flush_ov =
            (sess.overlays_since_flush + 1 >= kMatchOverlayFlushLineStride) ||
            (item.timestamp_ns - sess.last_overlays_flush_ns >= flush_ov_ns);
        int ov_errno = 0;
        if (WriteJsonlLineSafe(sess.overlays_file, line, flush_ov,
                               &sess.overlays_flushed_bytes, &ov_errno)) {
          sess.manifest.has_overlays = true;
          sess.manifest.overlay_frames += 1;
          if (flush_ov) {
            sess.last_overlays_flush_ns = item.timestamp_ns;
            sess.overlays_since_flush = 0;
          } else {
            sess.overlays_since_flush += 1;
          }
        } else if (ov_errno == ENOSPC) {
          RefreshDiskSummaryOnWorker(0, /*prune=*/true);
        }
      }
    }
  }

  if (item.timestamp_ns > sess.start_ns) {
    const double dur_s =
        static_cast<double>(item.timestamp_ns - sess.start_ns) * kSecondsPerNs;
    sess.manifest.duration_s = std::max(sess.manifest.duration_s, dur_s);
  }

  const int64_t flush_interval_ns = static_cast<int64_t>(
      std::llround(kMatchManifestFlushIntervalS * static_cast<double>(kNsPerS)));
  if (track_opened ||
      (item.timestamp_ns - sess.last_manifest_flush_ns >= flush_interval_ns)) {
    sess.last_manifest_flush_ns = item.timestamp_ns;
    FlushActiveManifestOnWorker(/*force_sync=*/false);
  } else {
    SyncLiveManifestToState(sess);
  }
}

void MatchVideoRecorder::HandleTelemetryOnWorker(const PendingTelemetry& item) {
  if (!worker_session_.has_value()) return;
  auto& sess = *worker_session_;
  if (item.session_id != sess.session_id) return;

  // Update FMS metadata on the active session if /FMSInfo finishes arriving
  // shortly after start.
  bool fms_meta_changed = !FmsLogicalStateEqual(sess.manifest.fms, item.fms);
  sess.manifest.fms = item.fms;
  if (sess.manifest.trigger_reason != "manual") {
    const std::string new_label = item.fms.MatchLabel();
    if (!new_label.empty() && new_label != sess.manifest.label) {
      sess.manifest.label = new_label;
      fms_meta_changed = true;
      std::lock_guard lock(state_mu_);
      if (session_active_ && active_session_id_ == sess.session_id) {
        active_label_ = new_label;
      }
    }
  }

  if (item.now_ns > sess.start_ns) {
    const double dur_s =
        static_cast<double>(item.now_ns - sess.start_ns) * kSecondsPerNs;
    sess.manifest.duration_s = std::max(sess.manifest.duration_s, dur_s);
  }

  // Detect discrete rising-edge diagnostic events.
  bool cur_high_amb = false;
  bool cur_single_rej = false;
  std::set<std::string> cur_quarantined_keys;
  bool newly_quarantined = false;
  for (const auto& cam : item.snapshot.cameras) {
    if (cam.pose_trust == "high_ambiguity" || cam.high_ambiguity_warning) {
      cur_high_amb = true;
    }
    if (cam.pose_trust == "single_tag_rejected") {
      cur_single_rej = true;
    }
    if (cam.quarantined) {
      const std::string qkey = !cam.key.empty() ? cam.key : cam.name;
      if (sess.prev_quarantined_keys.find(qkey) ==
          sess.prev_quarantined_keys.end()) {
        newly_quarantined = true;
      }
      cur_quarantined_keys.insert(qkey);
    }
  }
  const bool cur_disagree = item.snapshot.fusion.disagreement_alert;
  const bool cur_fusion_valid = item.snapshot.fusion.valid;

  std::vector<std::string> events;
  auto push_counted_event = [&](const std::string& ev) {
    if (ev.empty()) return;
    if (std::find(events.begin(), events.end(), ev) != events.end()) return;
    events.push_back(ev);
    if (ev == "high_ambiguity") {
      sess.manifest.event_counts.high_ambiguity += 1;
    } else if (ev == "single_tag_rejected") {
      sess.manifest.event_counts.single_tag_rejected += 1;
    } else if (ev == "disagreement") {
      sess.manifest.event_counts.disagreement += 1;
    } else if (ev == "pose_lost") {
      sess.manifest.event_counts.pose_lost += 1;
    } else if (ev == "camera_quarantined") {
      sess.manifest.event_counts.camera_quarantined += 1;
    }
  };
  if (cur_high_amb && !sess.prev_high_ambiguity) {
    push_counted_event("high_ambiguity");
  }
  if (cur_single_rej && !sess.prev_single_tag_rejected) {
    push_counted_event("single_tag_rejected");
  }
  if (cur_disagree && !sess.prev_disagreement) {
    push_counted_event("disagreement");
  }
  if (sess.prev_fusion_valid && !cur_fusion_valid) {
    push_counted_event("pose_lost");
  }
  if (newly_quarantined) {
    push_counted_event("camera_quarantined");
  }
  for (const auto& extra : item.snapshot.extra_events) {
    push_counted_event(extra);
  }

  sess.prev_high_ambiguity = cur_high_amb;
  sess.prev_single_tag_rejected = cur_single_rej;
  sess.prev_disagreement = cur_disagree;
  sess.prev_fusion_valid = cur_fusion_valid;
  sess.prev_quarantined_keys = std::move(cur_quarantined_keys);

  const int64_t tel_interval_ns = static_cast<int64_t>(
      std::llround(kMatchTelemetryIntervalS * static_cast<double>(kNsPerS)));
  const bool periodic_due =
      (sess.last_telemetry_write_ns == 0) ||
      (item.now_ns - sess.last_telemetry_write_ns >= tel_interval_ns);

  if (sess.telemetry_file != nullptr && (periodic_due || !events.empty())) {
    const double t_s =
        (item.now_ns > sess.start_ns)
            ? static_cast<double>(item.now_ns - sess.start_ns) * kSecondsPerNs
            : 0.0;

    nlohmann::json cams_arr = nlohmann::json::array();
    for (const auto& cam : item.snapshot.cameras) {
      cams_arr.push_back({
          {"key", cam.key},
          {"name", cam.name},
          {"valid", cam.valid},
          {"pose_trust", cam.pose_trust},
          {"tag_count", cam.tag_count},
          {"tag_ids", cam.tag_ids},
          {"ambiguity", SafeFiniteDouble(cam.ambiguity)},
          {"reproj_error_px", SafeFiniteDouble(cam.reproj_error_px)},
          {"fps", SafeFiniteDouble(cam.fps)},
          {"high_ambiguity_warning", cam.high_ambiguity_warning},
          {"quarantined", cam.quarantined},
      });
    }

    const nlohmann::json sample = {
        {"t_s", SafeFiniteDouble(t_s)},
        {"fms",
         {
             {"enabled", item.fms.enabled()},
             {"autonomous", item.fms.autonomous()},
             {"fms_attached", item.fms.fms_attached()},
             {"e_stopped", item.fms.e_stopped()},
         }},
        {"fusion",
         {
             {"valid", item.snapshot.fusion.valid},
             {"x_m", SafeFiniteDouble(item.snapshot.fusion.x_m)},
             {"y_m", SafeFiniteDouble(item.snapshot.fusion.y_m)},
             {"yaw_deg", SafeFiniteDouble(item.snapshot.fusion.yaw_deg)},
             {"tag_count", item.snapshot.fusion.tag_count},
             {"max_disagreement_m",
              SafeFiniteDouble(item.snapshot.fusion.max_disagreement_m)},
             {"disagreement_alert", item.snapshot.fusion.disagreement_alert},
             {"contributing_cameras", item.snapshot.fusion.contributing_cameras},
         }},
        {"cameras", std::move(cams_arr)},
        {"events", events},
    };
    const std::string line = sample.dump() + "\n";
    const int64_t flush_tel_ns = static_cast<int64_t>(std::llround(
        kMatchTelemetryFlushIntervalS * static_cast<double>(kNsPerS)));
    const bool flush_tel =
        (item.now_ns - sess.last_telemetry_flush_ns >= flush_tel_ns) ||
        !events.empty();
    int tel_errno = 0;
    if (WriteJsonlLineSafe(sess.telemetry_file, line, flush_tel,
                           &sess.telemetry_flushed_bytes, &tel_errno)) {
      sess.manifest.telemetry_samples += 1;
      sess.manifest.has_telemetry = true;
      sess.last_telemetry_write_ns = item.now_ns;
      if (flush_tel) {
        sess.last_telemetry_flush_ns = item.now_ns;
      }
    } else if (tel_errno == ENOSPC) {
      RefreshDiskSummaryOnWorker(0, /*prune=*/true);
    }
  }

  const int64_t manifest_flush_ns = static_cast<int64_t>(std::llround(
      kMatchManifestFlushIntervalS * static_cast<double>(kNsPerS)));
  if (fms_meta_changed ||
      (item.now_ns - sess.last_manifest_flush_ns >= manifest_flush_ns)) {
    sess.last_manifest_flush_ns = item.now_ns;
    FlushActiveManifestOnWorker(/*force_sync=*/false);
  }
}

bool MatchVideoRecorder::HandleStopOnWorker(const ControlCommand& cmd,
                                            MatchManifest* out,
                                            std::string* error) {
  if (!worker_session_.has_value() ||
      worker_session_->session_id != cmd.session_id) {
    bool cleared_finalizing = false;
    {
      std::lock_guard lock(state_mu_);
      if (!cmd.match_id.empty()) {
        cleared_finalizing = (finalizing_match_ids_.erase(cmd.match_id) > 0);
      }
      if (finalizing_match_ids_.empty()) {
        last_finalizing_match_id_.clear();
        last_finalizing_label_.clear();
        last_finalizing_trigger_reason_.clear();
      }
    }
    if (cleared_finalizing && on_status_change_) on_status_change_();
    if (error) *error = "no active worker session matched stop request";
    return false;
  }

  ActiveSessionWorkerState sess = std::move(*worker_session_);
  worker_session_.reset();

  // Pull per-camera queue overflow drops accumulated in SubmitFrame().
  std::map<std::string, uint64_t> queue_drops;
  {
    std::lock_guard qlock(queue_mu_);
    queue_drops = std::move(dropped_by_cam_);
    dropped_by_cam_.clear();
  }

  std::string first_err;
  for (auto& [key, track] : sess.tracks_by_key) {
    auto dit = queue_drops.find(key);
    if (dit != queue_drops.end()) {
      track.meta.frames_dropped += dit->second;
    }
    if (track.writer) {
      std::string ferr;
      if (!track.writer->Finalize(&ferr) && first_err.empty()) {
        first_err = ferr;
      }
      track.meta.frames_written = track.writer->frames_written();
      track.meta.bytes_written = track.writer->bytes_written();
      track.writer.reset();
    }
  }

  if (sess.telemetry_file != nullptr) {
    const bool flush_ok = (std::fflush(sess.telemetry_file) == 0);
    const bool sync_ok = flush_ok && FsyncFdDurable(::fileno(sess.telemetry_file));
    const bool close_ok = (std::fclose(sess.telemetry_file) == 0);
    sess.telemetry_file = nullptr;
    if ((!flush_ok || !sync_ok || !close_ok) && first_err.empty()) {
      first_err = "failed to flush/close telemetry.jsonl";
    }
  }
  if (sess.overlays_file != nullptr) {
    const bool flush_ok = (std::fflush(sess.overlays_file) == 0);
    const bool sync_ok = flush_ok && FsyncFdDurable(::fileno(sess.overlays_file));
    const bool close_ok = (std::fclose(sess.overlays_file) == 0);
    sess.overlays_file = nullptr;
    if ((!flush_ok || !sync_ok || !close_ok) && first_err.empty()) {
      first_err = "failed to flush/close overlays.jsonl";
    }
  }

  sess.manifest.status = "complete";
  sess.manifest.ended_utc = CurrentUtcIso8601();
  if (cmd.timestamp_ns > sess.start_ns) {
    const double dur_s =
        static_cast<double>(cmd.timestamp_ns - sess.start_ns) * kSecondsPerNs;
    sess.manifest.duration_s = std::max(sess.manifest.duration_s, dur_s);
  }
  sess.manifest.tracks.clear();
  for (const auto& [_, track] : sess.tracks_by_key) {
    if (!track.meta.filename.empty()) {
      sess.manifest.tracks.push_back(track.meta);
    }
  }
  sess.manifest.total_bytes = DirectorySizeBytes(sess.match_dir);

  bool write_ok = true;
  {
    std::lock_guard dlock(disk_mu_);
    std::string werr;
    if (!WriteManifestAtomic(sess.match_dir, sess.manifest, &werr)) {
      write_ok = false;
      if (first_err.empty()) first_err = werr;
    }
  }
  // Re-measure total_bytes including final manifest.json.
  sess.manifest.total_bytes = DirectorySizeBytes(sess.match_dir);

  uint64_t max_disk_bytes = sess.config.max_disk_bytes;
  {
    std::lock_guard lock(state_mu_);
    max_disk_bytes = config_.max_disk_bytes;
  }
  // Refresh disk usage & FIFO prune while sess.manifest.match_id is still in
  // finalizing_match_ids_ so the newly completed match is protected and
  // match_count_/disk_used_bytes_ are up to date before active flips false.
  RefreshDiskSummaryOnWorker(max_disk_bytes, /*prune=*/true);

  {
    std::lock_guard lock(state_mu_);
    finalizing_match_ids_.erase(sess.manifest.match_id);
    if (finalizing_match_ids_.empty()) {
      last_finalizing_match_id_.clear();
      last_finalizing_label_.clear();
      last_finalizing_trigger_reason_.clear();
    }
    if (!first_err.empty()) {
      last_error_ = first_err;
    }
  }

  if (on_status_change_) on_status_change_();
  if (out) *out = std::move(sess.manifest);
  if (error && !first_err.empty()) *error = first_err;
  return write_ok;
}

void MatchVideoRecorder::SyncLiveManifestToState(
    const ActiveSessionWorkerState& sess) {
  std::map<std::string, uint64_t> queue_drops;
  {
    std::lock_guard qlock(queue_mu_);
    queue_drops = dropped_by_cam_;
  }

  MatchManifest snap = sess.manifest;
  snap.tracks.clear();
  uint64_t total_frames = 0;
  uint64_t total_dropped = 0;
  uint64_t total_bytes = 0;
  for (const auto& [key, track] : sess.tracks_by_key) {
    MatchTrackManifest tm = track.meta;
    auto dit = queue_drops.find(key);
    if (dit != queue_drops.end()) {
      tm.frames_dropped += dit->second;
    }
    total_frames += tm.frames_written;
    total_dropped += tm.frames_dropped;
    total_bytes += tm.bytes_written;
    if (!tm.filename.empty()) {
      snap.tracks.push_back(std::move(tm));
    }
  }
  snap.total_bytes = total_bytes;

  std::lock_guard lock(state_mu_);
  if (session_active_ && active_session_id_ == sess.session_id) {
    live_manifest_ = std::move(snap);
    live_frames_written_ = total_frames;
    live_frames_dropped_ = total_dropped;
    live_bytes_written_ = total_bytes;
  }
}

void MatchVideoRecorder::FlushActiveManifestOnWorker(bool force_sync) {
  if (!worker_session_.has_value()) return;
  auto& sess = *worker_session_;

  std::map<std::string, uint64_t> queue_drops;
  {
    std::lock_guard qlock(queue_mu_);
    queue_drops = dropped_by_cam_;
  }
  sess.manifest.tracks.clear();
  uint64_t track_bytes = 0;
  for (const auto& [key, track] : sess.tracks_by_key) {
    MatchTrackManifest tm = track.meta;
    auto dit = queue_drops.find(key);
    if (dit != queue_drops.end()) {
      tm.frames_dropped += dit->second;
    }
    track_bytes += tm.bytes_written;
    if (!tm.filename.empty()) {
      sess.manifest.tracks.push_back(std::move(tm));
    }
  }
  sess.manifest.total_bytes =
      std::max(track_bytes, DirectorySizeBytes(sess.match_dir));

  if (force_sync || !sess.match_dir.empty()) {
    std::lock_guard dlock(disk_mu_);
    std::string ignored;
    (void)WriteManifestAtomic(sess.match_dir, sess.manifest, &ignored);
  }
  SyncLiveManifestToState(sess);
}

void MatchVideoRecorder::RefreshDiskSummaryOnWorker(uint64_t max_disk_bytes,
                                                    bool prune) {
  std::string active_id;
  std::set<std::string> finalizing_ids;
  {
    std::lock_guard lock(state_mu_);
    if (session_active_) active_id = active_match_id_;
    finalizing_ids = finalizing_match_ids_;
  }

  struct DirInfo {
    std::string id;
    std::filesystem::path path;
    std::string sort_key;
    uint64_t bytes{0};
    bool is_protected{false};
  };

  uint64_t total_bytes = 0;
  uint32_t count = 0;
  std::set<std::string> disk_ids;

  {
    std::lock_guard dlock(disk_mu_);
    std::error_code ec;
    if (!matches_dir_.empty() &&
        std::filesystem::is_directory(matches_dir_, ec)) {
      std::vector<DirInfo> dirs;
      for (const auto& entry :
           std::filesystem::directory_iterator(matches_dir_, ec)) {
        if (ec) break;
        const auto st = entry.symlink_status(ec);
        if (ec || !std::filesystem::is_directory(st)) continue;
        const std::string id = entry.path().filename().string();
        if (!IsValidMatchId(id)) continue;

        DirInfo di;
        di.id = id;
        di.path = entry.path();
        di.bytes = DirectorySizeBytes(di.path);
        di.is_protected = (!active_id.empty() && id == active_id) ||
                          (finalizing_ids.count(id) > 0);
        if (auto m = LoadManifestFromDisk(di.path, di.is_protected);
            m.has_value() && !m->started_utc.empty()) {
          di.sort_key = m->started_utc + "_" + id;
        } else {
          di.sort_key = id;
        }
        total_bytes += di.bytes;
        dirs.push_back(std::move(di));
      }

      if (prune && max_disk_bytes > 0 && total_bytes > max_disk_bytes) {
        // Oldest first FIFO eviction, never deleting active/finalizing matches.
        std::sort(dirs.begin(), dirs.end(),
                  [](const DirInfo& a, const DirInfo& b) {
                    return a.sort_key < b.sort_key;
                  });
        for (auto& di : dirs) {
          if (total_bytes <= max_disk_bytes) break;
          if (di.is_protected) continue;
          std::error_code rm_ec;
          std::filesystem::remove_all(di.path, rm_ec);
          if (!rm_ec) {
            total_bytes =
                (total_bytes >= di.bytes) ? (total_bytes - di.bytes) : 0ULL;
            di.bytes = 0;
            di.path.clear();
          }
        }
      }

      for (const auto& di : dirs) {
        if (!di.path.empty()) {
          ++count;
          disk_ids.insert(di.id);
        }
      }
    }
  }

  std::lock_guard lock(state_mu_);
  // Keep in-flight active/finalizing IDs in known_match_ids_ so their dirs
  // cannot collide before being created on disk.
  if (session_active_ && !active_match_id_.empty()) {
    disk_ids.insert(active_match_id_);
  }
  for (const auto& fid : finalizing_match_ids_) {
    disk_ids.insert(fid);
  }
  known_match_ids_ = std::move(disk_ids);
  disk_used_bytes_ = total_bytes;
  match_count_ = count;
}

bool MatchVideoRecorder::WriteManifestAtomic(
    const std::filesystem::path& match_dir, const MatchManifest& manifest,
    std::string* error) {
  const std::string serialized =
      manifest.ToJson().dump(kManifestJsonIndentSpaces) + "\n";
  const auto final_path = match_dir / "manifest.json";

  int fd = -1;
  std::filesystem::path tmp_path;
  for (int attempt = 0; attempt < kMaxAtomicTempAttempts; ++attempt) {
    const uint64_t seq =
        g_atomic_manifest_seq.fetch_add(1, std::memory_order_relaxed);
    tmp_path = match_dir / (".manifest.json.tmp." + std::to_string(::getpid()) +
                            "." + std::to_string(seq));
    fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                kMatchFilePermissions);
    if (fd >= 0) break;
    if (errno != EEXIST) {
      if (error) {
        *error = "failed to create temp manifest file: " +
                 std::string(std::strerror(errno));
      }
      return false;
    }
  }
  if (fd < 0) {
    if (error) *error = "exhausted unique temp names for manifest.json";
    return false;
  }

  int saved_errno = 0;
  const bool wrote = WriteAllFd(fd, serialized.data(), serialized.size());
  if (!wrote) saved_errno = errno;
  const bool synced = wrote && FsyncFdDurable(fd);
  if (wrote && !synced) saved_errno = errno;
  const bool closed = (::close(fd) == 0);
  if (wrote && synced && !closed) saved_errno = errno;
  if (!wrote || !synced || !closed) {
    ::unlink(tmp_path.c_str());
    if (error) {
      *error = "failed to write/fsync manifest.json: " +
               std::string(std::strerror(saved_errno));
    }
    return false;
  }
  if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
    const int rename_errno = errno;
    ::unlink(tmp_path.c_str());
    if (error) {
      *error = "failed to atomically rename manifest.json: " +
               std::string(std::strerror(rename_errno));
    }
    return false;
  }
  FsyncDirectoryBestEffort(match_dir);
  return true;
}

std::optional<MatchManifest> MatchVideoRecorder::LoadManifestFromDisk(
    const std::filesystem::path& match_dir, bool is_active_or_finalizing) {
  const auto manifest_path = match_dir / "manifest.json";
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(manifest_path, ec);
  if (ec || !std::filesystem::is_regular_file(st)) {
    return std::nullopt;
  }
  std::ifstream in(manifest_path);
  if (!in.is_open()) return std::nullopt;
  auto parsed =
      nlohmann::json::parse(in, /*cb=*/nullptr, /*allow_exceptions=*/false);
  if (parsed.is_discarded()) return std::nullopt;
  auto manifest = MatchManifest::FromJson(parsed);
  if (!manifest.has_value()) return std::nullopt;

  // Power-cut recovery: an inactive directory whose manifest still reports
  // "recording" was interrupted before graceful finalization. Surface it as
  // "recovered" with real file sizes from disk!
  if (!is_active_or_finalizing && manifest->status == "recording") {
    manifest->status = "recovered";
    for (auto& track : manifest->tracks) {
      const auto tpath = match_dir / track.filename;
      const auto tst = std::filesystem::symlink_status(tpath, ec);
      if (!ec && std::filesystem::is_regular_file(tst)) {
        const uint64_t fsz = std::filesystem::file_size(tpath, ec);
        if (!ec) track.bytes_written = fsz;
      } else {
        track.bytes_written = 0;
      }
    }
    const auto tel_path = match_dir / "telemetry.jsonl";
    const auto tel_st = std::filesystem::symlink_status(tel_path, ec);
    manifest->has_telemetry = (!ec && std::filesystem::is_regular_file(tel_st));
    const auto ov_path = match_dir / "overlays.jsonl";
    const auto ov_st = std::filesystem::symlink_status(ov_path, ec);
    manifest->has_overlays = (!ec && std::filesystem::is_regular_file(ov_st));
    manifest->total_bytes = DirectorySizeBytes(match_dir);
  }
  return manifest;
}

uint64_t MatchVideoRecorder::DirectorySizeBytes(
    const std::filesystem::path& dir) noexcept {
  uint64_t total = 0;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (ec) break;
    const auto st = entry.symlink_status(ec);
    if (ec || !std::filesystem::is_regular_file(st)) continue;
    const uint64_t sz = std::filesystem::file_size(entry.path(), ec);
    if (!ec) total += sz;
  }
  return total;
}

}  // namespace vision
