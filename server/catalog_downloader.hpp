#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <mutex>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>

#include <nlohmann/json.hpp>

#include "core/model_catalog.hpp"

namespace vision::server {

// Progress bounds for catalog asset downloads [0, 100].
inline constexpr int kCatalogMinProgressPct = 0;
inline constexpr int kCatalogMaxInFlightProgressPct = 99;
inline constexpr int kCatalogMaxProgressPct = 100;

// Fixed-argv curl network timeouts (10 s connect, 600 s max transfer).
inline constexpr int kCatalogCurlConnectTimeoutS = 10;
inline constexpr int kCatalogCurlMaxTimeS = 600;
inline constexpr int kCatalogCurlWatchdogMarginS = 30;
inline constexpr int kCatalogCurlTimeoutMs =
    (kCatalogCurlMaxTimeS + kCatalogCurlWatchdogMarginS) * 1000;
inline constexpr int kCatalogCurlPollIntervalMs = 100;
inline constexpr int kCatalogCurlTermGraceMs = 300;
inline constexpr size_t kCatalogMaxStderrCaptureBytes = 4096u;

// Downloads `url` to `dest_path` (creating or overwriting `dest_path`).
// Implementations should check `cancel_flag` periodically to abort promptly on
// shutdown and may invoke `on_bytes_progress(downloaded_bytes)`.
using CatalogFetchFileFn = std::function<bool(
    std::string_view url,
    const std::filesystem::path& dest_path,
    uint64_t expected_size_bytes,
    const std::atomic<bool>& cancel_flag,
    const std::function<void(uint64_t)>& on_bytes_progress,
    std::string* error)>;

// Synchronization gate invoked ONLY around the final atomic rename commit step
// (never during network download, SHA-256 verification, unzip, or cleanup).
using CatalogCommitGateFn =
    std::function<bool(std::function<bool()> commit_fn)>;

// Invoked strictly off-lock after a `field_3d` `.glb` asset finishes installing
// cleanly on disk so the server can auto-activate it when no mesh is active.
using CatalogFieldInstalledFn =
    std::function<void(std::string_view mesh_name,
                       const std::filesystem::path& resolved_path)>;

// Invoked strictly off-lock when catalog runtime state changes (download start,
// progress update, install completion, or error).
using CatalogStateChangedFn = std::function<void()>;

enum class CatalogDownloadStartStatus : uint8_t {
  kStarted = 0,
  kAlreadyInstalled = 1,
  kAlreadyDownloading = 2,
  kNotFound = 3,
  kStopped = 4,
};

struct CatalogDownloadStartResult {
  CatalogDownloadStartStatus status{CatalogDownloadStartStatus::kStarted};
  nlohmann::json asset;   // Populated for single-id requests (null otherwise).
  nlohmann::json assets;  // Full updated status array.
  std::string error;
};

// Manages background SHA-256 verified downloads of catalog ML models and 3D
// field CAD meshes with atomic installation and TSan-clean worker shutdown.
class CatalogDownloader {
 public:
  struct Options {
    std::filesystem::path models_dir;
    std::filesystem::path fields_dir;
    CatalogFetchFileFn fetch_fn;  // Default: fixed-argv /usr/bin/curl
    CatalogCommitGateFn commit_gate;
    CatalogFieldInstalledFn on_field_installed;
    CatalogStateChangedFn on_state_changed;
  };

  CatalogDownloader() = default;
  ~CatalogDownloader();

  CatalogDownloader(const CatalogDownloader&) = delete;
  CatalogDownloader& operator=(const CatalogDownloader&) = delete;

  // Stops any active worker, installs `catalog` and `options`, and resets
  // per-asset runtime state.
  void Configure(vision::ModelCatalog catalog, Options options);

  // Signals any in-flight download to abort without blocking.
  void Cancel() noexcept;

  // Cancels in-flight downloads, clears queued items, and joins the background
  // worker thread cleanly. Idempotent and safe to call multiple times.
  void Stop();

  // Returns the current JSON status array matching `CatalogAssetStatus[]`,
  // dynamically probing on-disk installation state strictly off-lock.
  nlohmann::json BuildStatusJson() const;

  // Starts (or deduplicates) downloading a single catalog asset by `asset_id`.
  CatalogDownloadStartResult StartDownload(std::string_view asset_id);

  // Queues all `default_sync == true` catalog assets that are neither already
  // installed nor already downloading.
  CatalogDownloadStartResult StartSyncDefaults();

 private:
  struct AssetRuntimeState {
    bool downloading{false};
    bool has_error{false};
    int progress_pct{kCatalogMinProgressPct};
    std::string error;
  };

  static nlohmann::json BuildEntryStatusJson(
      const vision::ModelCatalogEntry& entry,
      bool on_disk,
      const AssetRuntimeState& state);

  void WorkerLoop();
  void ProcessEntry(const vision::ModelCatalogEntry& entry,
                    const Options& opts);
  void UpdateProgress(const std::string& asset_id,
                      uint64_t done_bytes,
                      uint64_t total_bytes,
                      const CatalogStateChangedFn& on_state_changed);

  mutable std::mutex mu_;
  std::condition_variable cv_;
  vision::ModelCatalog catalog_;
  Options options_;
  std::unordered_map<std::string, AssetRuntimeState> runtime_state_;
  std::deque<std::string> queue_;
  std::thread worker_thread_;
  bool stopping_{false};
  std::atomic<bool> cancel_flag_{false};
};

}  // namespace vision::server
