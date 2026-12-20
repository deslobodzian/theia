#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include <nlohmann/json.hpp>

#include "adapters/networktables/nt4_adapter.hpp"
#include "adapters/transport.hpp"
#include "core/calibration_session.hpp"
#include "core/camera_runner.hpp"
#include "core/camera_source.hpp"
#include "core/capture/camera_factory.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/fms_state.hpp"
#include "core/frame.hpp"
#include "core/gyro_history.hpp"
#include "core/latency_calibrator.hpp"
#include "core/match_recorder.hpp"
#include "core/model_catalog.hpp"
#include "core/persistence.hpp"
#include "core/pose_history.hpp"
#include "core/recording.hpp"
#include "core/recording_source.hpp"
#include "core/slam_mapper.hpp"
#include "core/system_health.hpp"
#include "core/time.hpp"
#include "server/camera_quarantine.hpp"
#include "server/catalog_downloader.hpp"
#include "server/field_mesh_store.hpp"
#include "server/fusion_engine.hpp"
#include "server/jpeg_encoder.hpp"
#include "server/match_routes.hpp"
#include "server/model_store.hpp"
#include "server/stream_utils.hpp"

namespace vision::server {

// Default server configuration values shared across CLI, server, and tests.
inline constexpr int kDefaultDemoCameraCount = 3;
inline constexpr int kMinDemoCameraCount = 1;
inline constexpr int kMaxDemoCameraCount = 4;
inline constexpr double kDefaultServerCameraFps = 30.0;
// Default aggregate browser VIS2 WebSocket stream budget (5.0 Mbps), leaving
// ~2.0 Mbps headroom inside the 7.0 Mbps 2026 FRC VH-109 Rule R704(A) cap.
inline constexpr double kDefaultBandwidthCapKbps =
    vision::kDefaultVisionBandwidthCapKbps;

// Resolves a relative input path (e.g. --web-dir, --layout) by checking CWD,
// then BUILD_WORKING_DIRECTORY, then BUILD_WORKSPACE_DIRECTORY (for `bazel run`).
std::filesystem::path ResolveInputPath(
    const std::filesystem::path& path,
    const std::filesystem::path& expected_child = {});

// Resolves a relative writable output path (e.g. --config, --record-dir)
// against BUILD_WORKING_DIRECTORY when set so `bazel run` never writes into
// ephemeral Bazel runfiles.
std::filesystem::path ResolveOutputPath(const std::filesystem::path& path);

// Default persistent recordings directory (~/.config/frc-vision/recordings).
std::filesystem::path DefaultRecordDir();

// Ensures GPU_APRILTAGS_CACHE_DIR points to a persistent directory
// ($HOME/.cache/frc-vision/metal, $TEST_TMPDIR/frc-vision-metal under test
// runners when HOME is unset, or <config_dir>/cache/metal) if not already set
// in the environment. Never overwrites an explicit GPU_APRILTAGS_CACHE_DIR set
// by the user or tests.
std::filesystem::path EnsurePersistentMetalCacheEnv(
    const std::filesystem::path& config_path);

// Active FMS match-mode browser video throttling mode identifier when no FMS
// match throttling applies (pit/shop practice, pre-match disabled, or
// `normal` policy).
inline constexpr std::string_view kFmsStreamModeNone = "none";

// Returns the active browser VIS2 video mode for the current FMS state and
// configured policy ("none", "low_bw", or "shed"). Never triggers in local
// pit/shop practice or disabled pre-match.
constexpr std::string_view ActiveFmsStreamMode(
    const vision::FmsState& fms, std::string_view policy) noexcept {
  if (!(fms.fms_attached() && fms.enabled())) {
    return kFmsStreamModeNone;
  }
  if (policy == vision::kFmsStreamPolicyShed) {
    return vision::kFmsStreamPolicyShed;
  }
  if (policy == vision::kFmsStreamPolicyLowBw) {
    return vision::kFmsStreamPolicyLowBw;
  }
  return kFmsStreamModeNone;
}

// Returns true iff browser VIS2 video streaming should be shed during a real
// FMS-attached enabled match under `policy` (never triggers in local pit/shop
// practice or disabled pre-match).
constexpr bool ShouldShedBrowserVideoForFms(
    const vision::FmsState& fms,
    std::string_view policy = vision::kFmsStreamPolicyShed) noexcept {
  return ActiveFmsStreamMode(fms, policy) == vision::kFmsStreamPolicyShed;
}

// RFC 6234 SHA-256 hex digest helpers.
std::string Sha256Hex(const uint8_t* data, size_t len);
std::string ComputeRunningExecutableSha256();

// HTTP request/header/host/origin/match-lock validation helpers.
bool IsValidUtf8String(std::string_view s) noexcept;
std::string ExtractHttpHeader(std::string_view req_headers, std::string_view name);
std::string ExtractHostHostname(std::string_view host_header);
bool IsAllowedHostHeader(std::string_view host_header, int socket_fd = -1);
bool IsSameOrigin(std::string_view origin, std::string_view host_header);
bool ParseCameraRoutePath(const std::string& path, std::string& decoded_key_out,
                          std::string& suffix_out);
bool IsSocketPeerLoopback(int fd);
bool EvaluateMatchLockAuth(bool is_loopback,
                           std::string_view configured_token,
                           std::string_view header_token,
                           const nlohmann::json& body_json,
                           int* http_status_out,
                           std::string* error_out);

using ClockFn = std::function<int64_t()>;
using PeerIsLoopbackFn = std::function<bool(int fd)>;
using EnumerateDevicesFn = std::function<std::vector<CaptureDevice>()>;
using CameraSourceFactoryFn =
    std::function<std::unique_ptr<CameraSource>(const CameraSourceConfig&)>;

// Transport-agnostic simulation ground truth provided by an external host
// framework (e.g. talOS MuJoCo gateway over IPC) without NT4 dependency.
struct SimTruthSample {
  bool active{false};
  Pose3d robot_pose{};
  uint64_t visible_tag_mask{0};
  bool occlusion_active{false};
  int64_t truth_time_ns{0};
};

using SimTruthProviderFn = std::function<SimTruthSample(
    const std::string& camera_name, int64_t capture_time_ns)>;

// Optional host-seeded camera defaults (e.g. from vision.toml) overlaid by
// runtime persisted calibrations and UI tuning.
struct SeededCameraConfig {
  std::string stable_key;
  std::string name{"camera"};
  std::string device;
  uint32_t width{vision::kDefaultCameraWidthPx};
  uint32_t height{vision::kDefaultCameraHeightPx};
  double fps{kDefaultServerCameraFps};
  gpu_apriltags::CameraModel camera_model{};
  bool has_camera_model{false};
  std::optional<CameraExtrinsics> extrinsics;
  std::optional<CameraExtrinsics> sim_mount_error;
  double latency_offset_ms{0.0};
  int64_t sim_timestamp_lag_ns{0};
  DetectorSettings detector{};
  double max_tag_range_m{vision::kDefaultMaxTagRangeM};
  double max_reproj_error_px{vision::kDefaultMaxReprojErrorPx};
  double default_corner_sigma_px{vision::kDefaultCornerSigmaPx};
  double floor_z_std_m{vision::kDefaultFloorZStdM};
  double floor_tilt_std_rad{vision::kDefaultFloorTiltStdRad};
  double mount_angle_std_rad{vision::kDefaultMountAngleStdRad};
  double mount_translation_std_m{vision::kDefaultMountTranslationStdM};
  double min_xy_std_m{vision::kDefaultMinXyStdM};
  double min_yaw_std_rad{vision::kDefaultMinYawStdRad};
  double sim_facing_min{0.20};
  double sim_min_tag_px{12.0};
  double sim_pixel_noise_std{0.0};
  double sim_sensor_noise_std{0.0};
  uint64_t sim_rng_seed{42};
};

struct ServerConfig {
  std::string bind_address{"0.0.0.0"};
  uint16_t port{vision::kDefaultHttpPort};
  bool enable_http_server{true};
  std::filesystem::path web_dir{"web/dist"};
  std::filesystem::path record_dir;  // Empty -> DefaultRecordDir()
  std::filesystem::path models_dir;  // Empty -> DefaultModelsDir()
  std::filesystem::path fields_dir;  // Empty -> DefaultFieldsDir()
  std::filesystem::path catalog_path;  // Empty -> bundled core/data/model_catalog.json
  CatalogFetchFileFn catalog_fetch_fn;  // Optional test hook (default: /usr/bin/curl)
  std::string field_3d_path;         // Optional initial .glb path or basename
  std::filesystem::path config_path;  // Empty -> DefaultConfigPath()
  bool load_persisted_config{true};
  bool demo_mode{true};
  // --sim requests robot-driven synthetic cameras even before a pose arrives.
  bool sim_mode{false};
  // When false in --sim, skips full Gray8 rasterization and runs lightweight
  // direct-projection pose solving (for headless / CI simulation).
  bool sim_rasterize{true};
  // When true in --sim, waits for external sim_truth_provider rather than
  // falling back to the built-in demo orbit.
  bool sim_require_external_truth{false};
  int demo_camera_count{kDefaultDemoCameraCount};
  std::string camera_device;  // Empty in demo mode (or enumerate all live cams)
  std::string camera_name{"front-left"};
  std::filesystem::path replay_dir;  // Non-empty enables match-recording replay mode
  double replay_fps{0.0};            // <= 0 preserves recorded inter-frame deltas
  bool replay_loop{false};
  bool replay_publish_nt{false};     // Opt-in to publish NT4 during --replay
  uint32_t width{vision::kDefaultCameraWidthPx};
  uint32_t height{vision::kDefaultCameraHeightPx};
  double fps{kDefaultServerCameraFps};
  std::string field_layout_path;
  double default_tag_size_m{vision::kFrcAprilTagSizeM};
  double bandwidth_cap_kbps{kDefaultBandwidthCapKbps};
  // Robot transport mode: "nt4" (WPILib default) or "talos" (external IPC).
  std::string robot_transport{"nt4"};
  std::shared_ptr<VisionTransportAdapter> external_transport;
  std::function<nlohmann::json()> talos_status_fn;
  std::function<bool(bool /*use_imu_prior*/, std::string* /*error*/)>
      on_talos_imu_toggle;
  SimTruthProviderFn sim_truth_provider;
  std::vector<SeededCameraConfig> seeded_cameras;
  nt4::NetworkTablesConfig nt4_config{};
  bool nt4_team_override{false};
  bool nt4_host_override{false};
  bool nt4_port_override{false};
  bool nt4_enabled_override{false};
  bool nt4_use_imu_override{false};
  std::string bundle_id;
  std::string binary_sha256;
  std::filesystem::path unlock_token_file;
  ClockFn clock_fn;
  PeerIsLoopbackFn peer_is_loopback;
  EnumerateDevicesFn enumerate_devices_fn;
  CameraSourceFactoryFn camera_source_factory;
  int http_send_buf_bytes{0};
  int camera_stop_timeout_ms{vision::kDefaultCameraStopTimeoutMs};
};

// Production embedded HTTP/1.1 + RFC 6455 WebSocket multi-camera vision server.
// Features:
//  - 1..N simultaneous cameras keyed by stable hardware key (never index)
//  - Live USB hotplug rescan + reconnect + persisted offline camera preservation
//  - Real JPEG-compressed VIS2 binary WS protocol (primary detail vs thumbs)
//  - Multi-camera pose fusion + pairwise disagreement + clock sync + GyroHistory
//  - Atomic disk persistence, export/import, Match Lock (HTTP 423), AprilGrid
//    guided calibration with live preview, threaded HTTP handling
//  - NetworkTables 4.1 per-camera + fused pose publishing with retained schemas
class VisionServer {
 public:
  explicit VisionServer(ServerConfig config);
  ~VisionServer();

  VisionServer(const VisionServer&) = delete;
  VisionServer& operator=(const VisionServer&) = delete;

  bool Start();
  void Stop();
  bool IsRunning() const noexcept {
    return running_.load(std::memory_order_acquire);
  }
  uint16_t bound_port() const noexcept {
    return bound_port_.load(std::memory_order_acquire);
  }
  std::filesystem::path config_path() const { return config_path_; }
  std::filesystem::path web_dir() const { return config_.web_dir; }
  std::filesystem::path record_dir() const { return config_.record_dir; }
  std::filesystem::path models_dir() const { return config_.models_dir; }
  std::filesystem::path fields_dir() const { return config_.fields_dir; }
  // Returns `ActiveFieldGlbPath()` for each active SyntheticCameraSource.
  std::vector<std::string> ActiveSyntheticFieldGlbPathsForTesting() const;

 private:
  struct CameraSlot {
    std::string stable_key;
    uint32_t camera_id{0};
    std::shared_ptr<vision::CameraRunner> runner;

    // Serializes multi-step POST /api/cameras/<key>/config read-modify-write
    // patches (snapshot -> validate -> ConfigureStagesFromSpecs -> commit).
    // Ordered strictly after `match_lock_gate_mu_` and before `rescan_mu_` /
    // `nt4_health_mu_` / `config_mu_` / `cam->mu`.
    mutable std::mutex config_edit_mu;
    mutable std::mutex mu;
    bool persisted_offline{false};
    bool physically_present{true};
    CameraConfigEntry config;
    CalibrationSession calibration_session;
    struct LatencyCalibrationSession {
      bool active{false};
      int64_t started_ns{0};
      double base_latency_offset_ms{0.0};
      std::vector<vision::LatencyCalSample> vision_samples;
      std::vector<vision::GyroYawSample> gyro_samples;
      int64_t last_gyro_ts_ns{0};
    };
    LatencyCalibrationSession latency_cal;
    uint32_t demo_cal_step{0};
    uint64_t last_cal_capture_seq{0};
    int64_t last_image_cal_preview_ns{0};
    FrameResult latest_result;
    std::deque<FrameResult> recent_results;
    CameraTelemetry latest_telemetry;
    std::shared_ptr<const Frame> latest_frame;
    std::deque<std::shared_ptr<const Frame>> recent_frames;
    uint32_t last_cal_check_w{0};
    uint32_t last_cal_check_h{0};
    std::optional<Pose2d> latest_truth;
    int64_t last_reopen_ns{0};
    int64_t identify_until_ns{0};
    bool port_swapped{false};
    bool calibrated_for_resolution{true};
    bool pipeline_stages_valid{true};
    std::string pipeline_stages_error;
    bool unhealthy_nt_published{false};
    uint64_t unhealthy_nt_pub_gen{0};
    std::atomic<uint64_t> healthy_nt_pub_gen{0};
    std::atomic<bool> quarantined{false};
    bool has_slam_depth_seq{false};
    uint64_t last_slam_depth_seq{0};
    RollingBitrateTracker bitrate_tracker;
  };

  struct WsClient {
    enum class OutFrameKind : uint8_t {
      kVideo = 0,
      kState = 1,
      kHeartbeat = 2,
      kPong = 3,
      kFusion = 4,
    };

    struct OutFrame {
      std::vector<uint8_t> bytes;
      std::string camera_key;
      OutFrameKind kind{OutFrameKind::kVideo};
    };

    int fd{-1};
    std::string selected_camera_key;
    std::string view{"overview"};
    uint64_t last_fusion_revision{0};
    std::vector<uint8_t> rx_buf;
    std::unordered_map<std::string, int64_t> last_sent_ns;
    std::unordered_map<std::string, uint64_t> last_sent_seq;
    int64_t last_state_push_ns{0};
    int64_t last_heartbeat_ns{0};
    uint64_t last_state_version_sent{0};
    std::deque<OutFrame> tx_queue;
    size_t tx_offset{0};
    int64_t tx_stalled_since_ns{0};
    int64_t tx_front_started_ns{0};
    bool dead{false};
  };

  struct FaultBackup {
    bool active{false};
    nt4::NetworkTablesConfig nt4_config;
    bool nt4_modified{false};
    std::string cal_camera_key;
    std::string cal_res_key;
    std::optional<CalibrationRecord> saved_calibration;
    std::map<std::string, CameraControls> saved_controls;
  };

  struct HttpWorker {
    int fd{-1};
    std::thread thread;
    std::atomic<bool> done{false};
  };

  struct WorkerDeps {
    mutable std::mutex mu;
    bool alive{true};
    bool demo_mode{false};
    std::shared_ptr<nt4::NetworkTablesAdapter> nt4;
    std::shared_ptr<VisionTransportAdapter> external_transport;
    std::shared_ptr<FrameRecorder> recorder;
    std::shared_ptr<vision::MatchVideoRecorder> match_recorder;
    std::shared_ptr<vision::PoseHistoryBuffer> fused_pose_history;
    std::shared_ptr<vision::SlamMapper> slam_mapper;
    std::atomic<bool> auto_record{false};
    ClockFn clock_fn;

    // Shared wakeup/version state so camera callbacks (including detached
    // wedged drivers) never capture `this`.
    std::mutex fusion_wake_mu;
    std::condition_variable fusion_wake_cv;
    bool fusion_wake_requested{false};
    bool fusion_control_wake{false};
    std::atomic<bool> nt4_health_dirty{false};
    std::atomic<uint64_t> state_version{1};

    void WakeFusionLoop() noexcept {
      {
        std::lock_guard lk(fusion_wake_mu);
        fusion_wake_requested = true;
        fusion_control_wake = true;
      }
      fusion_wake_cv.notify_all();
    }

    void WakeFusionLoopForFrame() noexcept {
      {
        std::lock_guard lk(fusion_wake_mu);
        fusion_wake_requested = true;
      }
      fusion_wake_cv.notify_all();
    }

    int64_t NowNs() const noexcept {
      ClockFn fn;
      {
        std::lock_guard lk(mu);
        if (alive) fn = clock_fn;
      }
      return fn ? fn() : steady_now_ns();
    }
  };

  std::shared_ptr<vision::CameraRunner> CreateCameraRunnerForSlot(
      const std::shared_ptr<CameraSlot>& slot,
      PipelineConfig pcfg,
      std::unique_ptr<CameraSource> initial_source,
      bool enabled,
      std::shared_ptr<DetectorBackend> custom_backend = nullptr);
  void FusionAndNtLoop();
  void WakeFusionLoop() noexcept;
  void HotplugLoop();
  void AcceptLoop();
  void WakeAcceptLoop() noexcept;
  void BroadcastLoop();
  void HandleHttpClient(int cfd, std::string pre_read_req,
                        std::shared_ptr<HttpWorker> worker);
  void HandleHttpClientImpl(int cfd, std::string pre_read_req,
                            bool& fd_transferred_to_ws);
  int64_t NowNs() const noexcept;

  // Thread-safe camera lookup & snapshot helpers
  std::vector<std::shared_ptr<CameraSlot>> SnapshotCameras() const;
  std::shared_ptr<CameraSlot> FindCamera(const std::string& key_or_index) const;
  bool IsCameraNameStillInUse(const std::string& name) const;
  void RescanLiveCameras(bool force_reopen = false,
                         bool allow_topology_changes = true);
  bool DeleteCameraSlot(const std::string& stable_key, int* http_status,
                        std::string* error);
  bool DeleteOfflineCameraSlots(int* http_status, std::string* error);
  bool RebindCameraSlot(const std::string& source_key,
                        const std::string& target_key,
                        bool include_calibrations,
                        nlohmann::json* response_out,
                        int* http_status,
                        std::string* error);
  void ApplyLiveCameraConfigToRunner(const std::shared_ptr<CameraSlot>& cam,
                                     const CameraConfigEntry& next_cfg,
                                     const std::string& old_name,
                                     bool was_enabled);
  void AttachLiveSource(const std::shared_ptr<CameraSlot>& slot,
                        const CaptureDevice& dev);

  // Snapshot / serialization helpers.
  // Strict lock hierarchy:
  //   http_workers_mu_ -> ws_mu_ -> match_lock_gate_mu_ ->
  //   cam->config_edit_mu -> rescan_mu_ -> config_save_mu_ -> fault_mu_ ->
  //   nt4_reconfig_mu_ -> nt4_health_mu_ -> config_mu_ -> cam->mu ->
  //   CalibrationSession::mu_ -> quarantine_mu_
  // `quarantine_mu_` is a strict leaf mutex (never acquires another mutex).
  // `match_lock_gate_mu_` is acquired shared by mutating REST handlers and
  // exclusively by Match Lock toggles and full-config imports so Match Lock
  // cannot race with in-flight mutations, and is never held across socket I/O
  // (`SendJson`) or `CalibrationSession::Solve()`.
  // `config_mu_` and `cam->mu` are never held across blocking I/O,
  // `WithSource()`, `GetStats()`, `F_FULLFSYNC`, GPU detector rebuilds,
  // `nt4_adapter_->Stop()`, or full-frame image calibration detection.
  void SendHttpResponse(int fd, int status, const std::string& content_type,
                        const uint8_t* body, size_t body_len,
                        const std::string& extra_headers = "") const;
  void SendJson(int fd, int status, const nlohmann::json& j,
                const std::string& extra_headers = "") const;
  void SendMatchLocked(int fd) const;
  bool IsMatchLocked() const;
  VisionConfig BuildVisionConfigLocked() const;
  nlohmann::json BuildCameraStateJson(
      CameraSlot* cam, const FieldLayout& layout, int64_t now_ns,
      const CameraQuarantineState* quarantine_state = nullptr) const;
  void ClearCameraQuarantine(const std::string& stable_key,
                             const std::shared_ptr<CameraSlot>& cam = nullptr);
  void ResetCameraQuarantineStreak(const std::string& stable_key);
  void RemoveCameraQuarantine(const std::string& stable_key);
  void ClearAllCameraQuarantines();
  nlohmann::json BuildVis2MetadataJson(CameraSlot* cam,
                                       bool is_thumb,
                                       const FieldLayout& layout,
                                       const FusionSnapshot& fusion_copy,
                                       double total_bandwidth_kbps,
                                       int64_t now_ns,
                                       uint64_t& seq_out,
                                       bool& has_fresh_frame_out,
                                       bool& send_pixels_out,
                                       std::shared_ptr<const Frame>& frame_out,
                                       uint32_t& src_w_out,
                                       uint32_t& src_h_out,
                                       double& stream_scale_out,
                                       int& stream_quality_out,
                                       int quality_cap) const;
  nlohmann::json BuildMlCapabilitiesJson() const;
  nlohmann::json BuildField3dJson() const;
  nlohmann::json BuildSlamSummaryJson(int64_t now_ns) const;
  nlohmann::json BuildAppSnapshotJson() const;
  std::string BuildLegacyStatusJson() const;
  std::string BuildLegacyCamerasJson() const;
  std::vector<uint8_t> BuildVis2PacketForCamera(
      CameraSlot* cam,
      bool is_thumb,
      const FieldLayout& layout_copy,
      const FusionSnapshot& fusion_copy,
      double agg_video_kbps,
      int64_t now_ns,
      uint64_t& seq_out,
      bool& has_fresh_frame_out,
      int quality_cap = 0);

  // Configuration / layout / fault operations
  std::filesystem::path CustomLayoutPath() const;
  bool LoadPresetFieldLayout(const std::string& preset, FieldLayout* out,
                             std::string* resolved_path,
                             std::string* error,
                             bool allow_arbitrary_paths = false) const;
  void ApplyFieldLayout(
      const FieldLayout& layout, const std::string& path,
      bool update_synthetic_sources, bool clear_layout_error = false,
      const std::pair<std::string, std::filesystem::path>*
          prevalidated_auto_mesh = nullptr);
  bool ApplyImportedConfig(const VisionConfig& imported,
                           std::string* error = nullptr,
                           const nlohmann::json* raw_json = nullptr,
                           int* http_status = nullptr,
                           bool allow_match_lock_change = false);
  static void SyncCameraCalibrationState(CameraSlot* cam,
                                         uint32_t hint_w = 0,
                                         uint32_t hint_h = 0);
  bool SaveConfig(std::string* error_out = nullptr,
                  bool check_match_lock = false,
                  bool* was_locked_out = nullptr);
  void PopulateNt4LayoutFieldsLocked(nt4::NetworkTablesConfig& nt_cfg) const;
  void SyncNt4Health() const;
  static void PublishCameraUnhealthyToNt4(
      const std::shared_ptr<CameraSlot>& cam,
      const std::shared_ptr<WorkerDeps>& deps,
      std::string_view reason);
  void ClearExtrinsicsWarningsLocked(std::string_view stable_key);
  void ClearPipelineStagesWarningsLocked(std::string_view stable_key);
  bool ApplyFieldMeshToSyntheticCameras(const std::filesystem::path& glb_path,
                                        std::string* error = nullptr);
  void OnCatalogFieldMeshInstalled(std::string_view mesh_name,
                                   const std::filesystem::path& resolved_path);
  void SyncSlamActiveState();
  void ClearFaultScenario();
  bool ApplyFaultScenario(const std::string& scenario,
                          const std::string& camera_key,
                          int* http_status,
                          std::string* error);
  void BumpStateVersion() noexcept {
    if (worker_deps_) {
      worker_deps_->state_version.fetch_add(1, std::memory_order_release);
    }
  }

  ServerConfig config_;
  std::filesystem::path config_path_;
  std::atomic<bool> running_{false};
  std::atomic<uint16_t> bound_port_{0};
  std::atomic<uint32_t> next_camera_id_{0};
  int listen_fd_{-1};
  int accept_wakeup_fds_[2]{-1, -1};
  int64_t start_time_ns_{0};

  mutable SystemHealthMonitor health_monitor_;
  std::shared_ptr<FrameRecorder> recorder_;
  std::shared_ptr<vision::MatchVideoRecorder> match_recorder_;
  std::shared_ptr<nt4::NetworkTablesAdapter> nt4_adapter_;
  std::shared_ptr<vision::PoseHistoryBuffer> fused_pose_history_;
  std::shared_ptr<vision::SlamMapper> slam_mapper_;
  std::unique_ptr<CatalogDownloader> catalog_downloader_;
  std::shared_ptr<WorkerDeps> worker_deps_;

  // Match-lock gate, topology, persistence, fault-sim, NT4-reconfigure, and
  // NT4-health serialization mutexes ordered strictly before `config_mu_`:
  //   ws_mu_ -> match_lock_gate_mu_ -> rescan_mu_ -> config_save_mu_ ->
  //   fault_mu_ -> nt4_reconfig_mu_ -> nt4_health_mu_ -> config_mu_ -> cam->mu
  mutable std::shared_mutex match_lock_gate_mu_;
  mutable std::mutex rescan_mu_;
  mutable std::mutex config_save_mu_;
  mutable std::mutex fault_mu_;
  mutable std::mutex nt4_reconfig_mu_;
  mutable std::mutex nt4_health_mu_;
  mutable std::mutex quarantine_mu_;
  CameraQuarantineMonitor quarantine_monitor_;
  std::atomic<uint64_t> quarantine_epoch_{0};

  mutable std::mutex config_mu_;
  std::vector<std::shared_ptr<CameraSlot>> cameras_;
  std::unordered_map<std::string, std::shared_ptr<CameraSlot>> camera_by_key_;
  // In explicit single-camera (`--camera <selector>`) mode, tracks the
  // resolved canonical hardware key of the pinned camera and preserves
  // unselected persisted cameras out-of-band so Save never drops them.
  std::string pinned_camera_key_;
  std::map<std::string, CameraConfigEntry> preserved_unselected_cameras_;
  FieldLayout layout_;
  std::string layout_path_;
  std::string active_field_mesh_name_;
  std::filesystem::path active_field_mesh_path_;
  bool field_mesh_explicitly_disabled_{false};
  bool match_lock_{false};
  double disagreement_threshold_m_{vision::kDefaultDisagreementThresholdM};
  double disagreement_threshold_deg_{vision::kDefaultDisagreementThresholdDeg};
  vision::MatchRecordingSettings match_recording_settings_{};
  std::string fms_stream_policy_{std::string(vision::kDefaultFmsStreamPolicy)};
  vision::FmsState latest_fms_{};
  uint64_t saved_config_hash_{0};
  bool config_corrupt_dirty_{false};
  std::string config_load_error_;
  std::vector<std::string> config_warnings_;
  std::string layout_load_error_;
  std::string unlock_token_;
  std::string active_fault_scenario_{"none"};
  std::string active_fault_camera_;
  FaultBackup fault_backup_;
  FusionSnapshot latest_fusion_;
  std::unordered_map<std::string, CameraQuarantineState>
      latest_quarantine_states_;
  uint64_t fusion_revision_{0};
  RollingBitrateTracker fusion_bitrate_;
  ClockSyncSnapshot latest_clock_sync_;

  std::mutex ws_mu_;
  std::vector<std::shared_ptr<WsClient>> ws_clients_;
  size_t ws_pending_upgrades_{0};
  std::atomic<bool> has_ws_clients_{false};

  // Bounded HTTP worker thread tracking for clean shutdown (no detached workers)
  mutable std::mutex stop_mu_;
  std::condition_variable stop_cv_;
  std::atomic<bool> stopping_{false};
  std::mutex http_workers_mu_;
  std::vector<std::shared_ptr<HttpWorker>> http_workers_;
  std::unordered_set<int> active_http_fds_;
  std::atomic<int> active_large_uploads_{0};

  std::thread fusion_thread_;
  std::thread hotplug_thread_;
  std::thread accept_thread_;
  std::thread broadcast_thread_;
};

}  // namespace vision::server
