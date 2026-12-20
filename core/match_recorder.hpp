#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/detector.hpp"
#include "core/fms_state.hpp"
#include "core/frame.hpp"
#include "core/persistence.hpp"
#include "core/time.hpp"
#include "core/video_track_writer.hpp"

namespace vision {

// Maximum allowed length of a match ID or track filename on disk.
inline constexpr size_t kMaxMatchIdentifierLen = 128u;
// FMS disconnect debounce before stopping an FMS-triggered match recording.
inline constexpr double kFmsDisconnectDebounceS = 2.0;
// Bounded per-camera queue depth inside MatchVideoRecorder (never blocks
// real-time camera capture callbacks).
inline constexpr size_t kMatchRecorderMaxQueuePerCamera = 4u;
// Target periodic telemetry sample rate (~10 Hz) during active matches.
inline constexpr double kMatchTelemetryIntervalS = 0.1;
// Flush interval for telemetry.jsonl & overlays.jsonl (seconds) and line
// stride for overlays.jsonl power-cut durability.
inline constexpr double kMatchTelemetryFlushIntervalS = 1.0;
inline constexpr uint64_t kMatchOverlayFlushLineStride = 30u;
// Periodic atomic manifest.json refresh interval (seconds) during recording.
inline constexpr double kMatchManifestFlushIntervalS = 2.0;

// Strict path-traversal-safe validators ([A-Za-z0-9._-], no leading '.', no '..').
bool IsValidMatchId(std::string_view match_id) noexcept;
bool IsValidMatchTrackFilename(std::string_view filename) noexcept;

struct MatchEventCounts {
  uint64_t high_ambiguity{0};
  uint64_t single_tag_rejected{0};
  uint64_t disagreement{0};
  uint64_t pose_lost{0};
  uint64_t camera_quarantined{0};

  [[nodiscard]] nlohmann::json ToJson() const;
  static MatchEventCounts FromJson(const nlohmann::json& j);
  bool operator==(const MatchEventCounts&) const = default;
};

struct MatchTrackManifest {
  std::string camera_key;
  std::string camera_name;
  std::string filename;
  uint32_t width{0};
  uint32_t height{0};
  double fps{kDefaultMatchRecTargetFps};
  uint64_t frames_written{0};
  uint64_t frames_dropped{0};
  uint64_t bytes_written{0};
  std::string codec;
  std::string mime_type;
  bool playable_in_browser{false};

  [[nodiscard]] nlohmann::json ToJson(std::string_view match_id = "") const;
  static MatchTrackManifest FromJson(const nlohmann::json& j);
};

struct MatchManifest {
  std::string match_id;
  std::string label;
  // "recording" | "complete" | "recovered"
  std::string status{"recording"};
  std::string trigger_reason;
  std::string started_utc;
  std::string ended_utc;
  double duration_s{0.0};
  uint64_t total_bytes{0};
  double target_fps{kDefaultMatchRecTargetFps};
  int bitrate_kbps{kDefaultMatchRecBitrateKbps};
  double fragment_interval_s{kDefaultMatchRecFragmentIntervalS};
  FmsState fms{};
  bool has_telemetry{false};
  uint64_t telemetry_samples{0};
  bool has_overlays{false};
  uint64_t overlay_frames{0};
  MatchEventCounts event_counts{};
  std::vector<MatchTrackManifest> tracks;

  [[nodiscard]] nlohmann::json ToJson() const;
  static std::optional<MatchManifest> FromJson(const nlohmann::json& j);
};

// Compact per-frame detection overlays recorded at each video frame's exact PTS
// into `<match_dir>/overlays.jsonl` for frame-synced playback visualization.
struct MatchOverlayTag {
  int32_t id{-1};
  std::array<std::array<double, 2>, 4> corners{};
  std::array<double, 2> center{};
  bool valid{true};
  std::string rejected_reason;
  double decision_margin{0.0};
  double distance_m{0.0};
  double reproj_error_px{0.0};
};

struct MatchOverlayObject {
  std::string label;
  int32_t class_id{-1};
  double confidence{0.0};
  double x_min{0.0};
  double y_min{0.0};
  double x_max{0.0};
  double y_max{0.0};
};

struct MatchFrameOverlay {
  uint32_t width{0};
  uint32_t height{0};
  std::string pose_trust{"invalid"};
  bool high_ambiguity_warning{false};
  std::vector<MatchOverlayTag> tags;
  std::vector<MatchOverlayObject> objects;
};

// Extracts finite tag quads and object boxes from a FrameResult for recording.
MatchFrameOverlay ExtractMatchFrameOverlay(const FrameResult& result);

struct MatchCameraTelemetry {
  std::string key;
  std::string name;
  bool valid{false};
  std::string pose_trust{"invalid"};
  uint32_t tag_count{0};
  std::vector<int32_t> tag_ids;
  double ambiguity{0.0};
  double reproj_error_px{0.0};
  double fps{0.0};
  bool high_ambiguity_warning{false};
  bool quarantined{false};
};

struct MatchFusionTelemetry {
  bool valid{false};
  double x_m{0.0};
  double y_m{0.0};
  double yaw_deg{0.0};
  uint32_t tag_count{0};
  double max_disagreement_m{0.0};
  bool disagreement_alert{false};
  std::vector<std::string> contributing_cameras;
};

struct MatchTelemetrySnapshot {
  MatchFusionTelemetry fusion{};
  std::vector<MatchCameraTelemetry> cameras;
  // Optional discrete event tags stamped directly on this telemetry sample
  // (e.g. "camera_quarantined"). Recognized event names also increment
  // MatchManifest::event_counts.
  std::vector<std::string> extra_events;
};

struct MatchRecordingStatus {
  MatchRecordingSettings config{};
  bool active{false};
  std::string active_match_id;
  std::string active_match_label;
  std::string trigger_reason;
  double elapsed_s{0.0};
  double grace_remaining_s{0.0};
  uint64_t frames_written{0};
  uint64_t frames_dropped{0};
  uint64_t bytes_written{0};
  uint64_t disk_used_bytes{0};
  uint32_t match_count{0};
  std::string encoder_backend;
  bool supported{false};
  std::string last_error;

  [[nodiscard]] nlohmann::json ToJson() const;
};

enum class MatchTriggerAction {
  kNone = 0,
  kStart = 1,
  kStop = 2,
};

struct MatchTriggerDecision {
  MatchTriggerAction action{MatchTriggerAction::kNone};
  std::string reason;
  double grace_remaining_s{0.0};
};

// Pure, deterministic FMS match trigger state machine (injectable now_ns).
class MatchTriggerController {
 public:
  MatchTriggerDecision Evaluate(const MatchRecordingSettings& settings,
                                const FmsState& fms, bool active,
                                std::string_view active_reason,
                                int64_t active_start_ns,
                                int64_t now_ns) noexcept;
  void Reset() noexcept;

 private:
  bool saw_disabled_since_max_duration_{true};
  int64_t grace_start_ns_{0};
  int64_t disconnect_start_ns_{0};
};

using VideoTrackWriterFactory =
    std::function<std::unique_ptr<VideoTrackWriter>()>;

enum class MatchControlResult {
  kOk = 0,
  kAlreadyActive = 1,
  kNotActive = 2,
  kError = 3,
};

enum class MatchDeleteResult {
  kDeleted = 0,
  kNotFound = 1,
  kInvalidId = 2,
  kActiveMatch = 3,
  kError = 4,
};

// Crash-safe multi-camera FMS match video & telemetry recorder.
// Stores matches in `<matches_dir>/<match_id>/` with atomic `manifest.json`,
// fragmented MP4 tracks per camera, and line-delimited `telemetry.jsonl`.
class MatchVideoRecorder {
 public:
  struct Options {
    std::filesystem::path matches_dir;
    MatchRecordingSettings config{};
    // Optional custom track writer factory (defaults to platform encoder).
    VideoTrackWriterFactory writer_factory{};
    // Optional callback invoked off-lock when asynchronous worker finalization
    // or failure changes observable recorder status (e.g. bumping server state).
    std::function<void()> on_status_change{};
  };

  explicit MatchVideoRecorder(Options options);
  ~MatchVideoRecorder();

  MatchVideoRecorder(const MatchVideoRecorder&) = delete;
  MatchVideoRecorder& operator=(const MatchVideoRecorder&) = delete;

  // Lock-free atomic fast path when idle. Enqueues bounded frames (and optional
  // detection overlay synced to the frame's exact video PTS) for the background
  // writer thread and never blocks on disk or video encoding.
  void SubmitFrame(std::string_view camera_key, std::string_view camera_name,
                   std::shared_ptr<const Frame> frame,
                   std::optional<MatchFrameOverlay> overlay = std::nullopt);

  // Evaluates FMS trigger rules, updates FMS metadata on active recordings, and
  // logs ~10 Hz (plus rising-edge event) telemetry samples. Returns true when
  // observable FMS or recording state transitioned.
  bool UpdateFmsAndTelemetry(const FmsState& fms,
                             const MatchTelemetrySnapshot& snap,
                             int64_t now_ns = steady_now_ns());

  MatchControlResult StartManual(std::string_view label,
                                 int64_t now_ns = steady_now_ns(),
                                 MatchManifest* out = nullptr,
                                 std::string* error = nullptr);

  MatchControlResult StopActive(int64_t now_ns = steady_now_ns(),
                                MatchManifest* out = nullptr,
                                std::string* error = nullptr);

  // Gracefully finalizes any active recording and joins the writer thread.
  void Stop();

  bool UpdateConfig(const MatchRecordingSettings& config,
                    std::string* error = nullptr);
  MatchRecordingSettings GetConfig() const;

  bool IsActive() const noexcept {
    return active_.load(std::memory_order_acquire);
  }
  std::string ActiveMatchId() const;
  MatchRecordingStatus GetStatus(int64_t now_ns = steady_now_ns()) const;
  nlohmann::json GetStatusJson(int64_t now_ns = steady_now_ns()) const;

  std::vector<MatchManifest> ListMatches(
      uint64_t* total_disk_bytes = nullptr) const;
  std::optional<MatchManifest> GetMatch(std::string_view match_id) const;
  // Reads telemetry.jsonl lines, tolerating a truncated final line after power
  // loss. Populates `*out_samples` with a JSON array of telemetry samples.
  bool ReadTelemetry(std::string_view match_id, nlohmann::json* out_samples,
                     std::string* error = nullptr) const;
  // Reads overlays.jsonl lines, tolerating a truncated final line after power
  // loss. Populates `*out_cameras_obj` with `{ "<camera_key>": [ ... ] }`
  // sorted ascending by `t_s`, or `{}` when an older match has no overlays file.
  bool ReadOverlays(std::string_view match_id, nlohmann::json* out_cameras_obj,
                    std::string* error = nullptr) const;
  // Strictly validates match_id & filename (rejecting traversal/symlinks) and
  // returns the regular video file path if present on disk.
  std::optional<std::filesystem::path> ResolveVideoFilePath(
      std::string_view match_id, std::string_view filename) const;
  MatchDeleteResult DeleteMatch(std::string_view match_id,
                                std::string* error = nullptr);

  // Waits until all currently queued frames/telemetry/control commands have
  // been processed by the background writer thread.
  void FlushForTesting();

  const std::filesystem::path& matches_dir() const noexcept {
    return matches_dir_;
  }

 private:
  struct PendingFrame {
    uint64_t session_id{0};
    std::string camera_key;
    std::string camera_name;
    std::shared_ptr<const Frame> frame;
    std::optional<MatchFrameOverlay> overlay;
    int64_t timestamp_ns{0};
  };

  struct PendingTelemetry {
    uint64_t session_id{0};
    int64_t now_ns{0};
    FmsState fms{};
    MatchTelemetrySnapshot snapshot{};
  };

  enum class CommandKind {
    kStart = 0,
    kStop = 1,
    kPrune = 2,
    kFlush = 3,
  };

  struct ControlCommand {
    CommandKind kind{CommandKind::kFlush};
    uint64_t session_id{0};
    int64_t timestamp_ns{0};
    std::string match_id;
    MatchManifest initial_manifest{};
    MatchRecordingSettings session_config{};
    std::shared_ptr<std::promise<std::pair<bool, std::string>>> done_promise;
    std::shared_ptr<MatchManifest> result_manifest;
  };

  struct ActiveTrack {
    MatchTrackManifest meta{};
    std::unique_ptr<VideoTrackWriter> writer;
    bool open_failed{false};
  };

  struct ActiveSessionWorkerState {
    uint64_t session_id{0};
    std::filesystem::path match_dir;
    MatchRecordingSettings config{};
    MatchManifest manifest{};
    int64_t start_ns{0};
    int64_t wall_start_ns{0};
    int64_t last_telemetry_write_ns{0};
    int64_t last_telemetry_flush_ns{0};
    int64_t last_overlays_flush_ns{0};
    uint64_t overlays_since_flush{0};
    int64_t last_manifest_flush_ns{0};
    FILE* telemetry_file{nullptr};
    FILE* overlays_file{nullptr};
    int64_t telemetry_flushed_bytes{0};
    int64_t overlays_flushed_bytes{0};
    bool prev_fusion_valid{false};
    bool prev_high_ambiguity{false};
    bool prev_single_tag_rejected{false};
    bool prev_disagreement{false};
    std::set<std::string> prev_quarantined_keys;
    std::map<std::string, ActiveTrack> tracks_by_key;
    std::map<std::string, int> used_slugs;
  };

  void WorkerLoop();
  bool HandleStartOnWorker(const ControlCommand& cmd, std::string* error);
  void HandleFrameOnWorker(const PendingFrame& item);
  void HandleTelemetryOnWorker(const PendingTelemetry& item);
  bool HandleStopOnWorker(const ControlCommand& cmd, MatchManifest* out,
                          std::string* error);
  void FlushActiveManifestOnWorker(bool force_sync);
  void SyncLiveManifestToState(const ActiveSessionWorkerState& sess);
  void RefreshDiskSummaryOnWorker(uint64_t max_disk_bytes, bool prune);
  std::string MakeUniqueMatchIdLocked(std::string_view sanitized_label);
  static bool WriteManifestAtomic(const std::filesystem::path& match_dir,
                                  const MatchManifest& manifest,
                                  std::string* error = nullptr);
  static std::optional<MatchManifest> LoadManifestFromDisk(
      const std::filesystem::path& match_dir, bool is_active_or_finalizing);
  static uint64_t DirectorySizeBytes(const std::filesystem::path& dir) noexcept;

  std::filesystem::path matches_dir_;
  VideoTrackWriterFactory writer_factory_;
  std::function<void()> on_status_change_;
  std::string encoder_backend_;
  bool encoder_supported_{false};

  // Atomic fast-path flag checked without locking in SubmitFrame().
  std::atomic<bool> active_{false};
  std::atomic<bool> stopped_{false};

  // Strict lock hierarchy:
  //   state_mu_ -> queue_mu_   (NEVER acquire state_mu_ while holding queue_mu_)
  //   disk_mu_                 (independent; NEVER nested with state_mu_/queue_mu_)
  // - state_mu_: config, trigger state machine, active/finalizing metadata,
  //   known_match_ids_, live counters, cached disk summary, last_fms_. Never
  //   held across disk or encoder I/O.
  // - queue_mu_: bounded per-camera frame queues, telemetry queue, control
  //   commands, pacing timestamps, and queue_cv_.
  // - disk_mu_: filesystem scans, atomic manifest writes, deletes, FIFO prune.
  mutable std::mutex state_mu_;
  MatchRecordingSettings config_{};
  MatchTriggerController trigger_{};
  FmsState last_fms_{};
  bool has_last_fms_{false};
  bool session_active_{false};
  uint64_t active_session_id_{0};
  int64_t active_start_ns_{0};
  int64_t active_wall_start_ns_{0};
  std::string active_match_id_;
  std::set<std::string> finalizing_match_ids_;
  std::set<std::string> known_match_ids_;
  std::string last_finalizing_match_id_;
  std::string last_finalizing_label_;
  std::string last_finalizing_trigger_reason_;
  std::string active_label_;
  std::string active_trigger_reason_;
  double grace_remaining_s_{0.0};
  MatchManifest live_manifest_{};
  uint64_t live_frames_written_{0};
  uint64_t live_frames_dropped_{0};
  uint64_t live_bytes_written_{0};
  uint64_t disk_used_bytes_{0};
  uint32_t match_count_{0};
  std::string last_error_;
  uint64_t match_id_counter_{0};

  mutable std::mutex queue_mu_;
  std::condition_variable queue_cv_;
  bool worker_stopping_{false};
  uint64_t queue_active_session_id_{0};
  double queue_target_fps_{kDefaultMatchRecTargetFps};
  int64_t queue_session_start_ns_{0};
  int64_t queue_wall_start_ns_{0};
  std::map<std::string, std::deque<PendingFrame>> frame_queues_;
  std::map<std::string, int64_t> last_accepted_ns_by_cam_;
  std::map<std::string, uint64_t> dropped_by_cam_;
  std::deque<PendingTelemetry> telemetry_queue_;
  std::deque<ControlCommand> control_queue_;

  mutable std::mutex disk_mu_;

  std::optional<ActiveSessionWorkerState> worker_session_;
  std::thread writer_thread_;
};

}  // namespace vision
