#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace vision::server {

// Maximum uploaded ML model payload size (256 MiB).
inline constexpr size_t kMaxModelUploadBytes = 256u * 1024u * 1024u;
// Maximum number of filesystem entries inspected per bundle directory
// (.mlpackage / .mlmodelc) when computing size and modification timestamps.
inline constexpr size_t kMaxModelBundleEntries = 4096u;
// Maximum number of top-level model entries returned by directory scans.
inline constexpr size_t kMaxListedModels = 512u;
// Maximum model filename length in bytes (POSIX NAME_MAX).
inline constexpr size_t kMaxModelFilenameBytes = 255u;
// Maximum entry count and extracted byte size allowed for uploaded .zip bundles
// (512 MiB cap defends against zip bombs).
inline constexpr size_t kMaxModelZipEntries = 4096u;
inline constexpr uint64_t kMaxModelZipExtractedBytes =
    512ull * 1024ull * 1024ull;
// Timeout for external unzip archive validation/extraction child processes.
inline constexpr int kModelUnzipTimeoutMs = 30'000;

struct ModelEntry {
  std::string name;
  std::string path;
  std::string runtime;
  std::string format;
  uint64_t size_bytes{0};
  std::string modified_iso;

  nlohmann::json ToJson() const;
};

enum class ModelUploadStatus : uint8_t {
  kOk = 0,
  kInvalidRequest = 1,
  kPayloadTooLarge = 2,
  kIoError = 3,
  kAborted = 4,
};

struct ModelUploadResult {
  ModelUploadStatus status{ModelUploadStatus::kOk};
  ModelEntry model{};
  std::string error;
};

// Optional synchronization gate invoked ONLY around the final atomic rename
// commit step (never during disk writes, fsync, unzip, or directory deletion).
// Returning false aborts the commit cleanly and removes all staged artifacts.
using ModelCommitGateFn = std::function<bool(std::function<bool()> commit_fn)>;

// Default persistent ML models directory (~/.config/frc-vision/models).
std::filesystem::path DefaultModelsDir();

// Scans top-level entries in `dir` for supported model files and bundles
// (.mlpackage, .mlmodelc, .mlmodel, .onnx). Returns empty if `dir` does not
// exist; never follows symlinks and caps bundle traversal at
// `kMaxModelBundleEntries`.
std::vector<ModelEntry> ListModelsInDirectory(
    const std::filesystem::path& dir);

// Validates an uploaded model filename (basename only, no traversal, dotfiles,
// control chars, or unsupported extension) before reading request bodies.
bool ValidateModelUploadFilename(std::string_view raw_filename,
                                 std::string* error = nullptr);

// Validates and saves an uploaded model into `models_dir`.
// Accepts `.mlmodel` and `.onnx` (written atomically via temp + fsync + rename)
// and `.mlpackage.zip` / `.mlmodelc.zip` (validated entry-by-entry with
// fixed-argv `unzip -Z` via fork/execv before extraction into a staging
// directory and atomic move into `models_dir`). Fails closed on traversal,
// symlinks, control characters, dotfiles, empty payloads, or oversized uploads.
// All heavy I/O and subprocess work executes outside `commit_gate`.
ModelUploadResult SaveUploadedModel(
    const std::filesystem::path& models_dir,
    std::string_view raw_filename,
    std::span<const uint8_t> bytes,
    ModelCommitGateFn commit_gate = {});

// Audits a staged bundle directory (`.mlpackage` or `.mlmodelc`) on the same
// filesystem as `models_dir` (e.g. a hidden temp dir inside `models_dir`) and
// atomically swaps it into `models_dir / bundle_name` under `commit_gate`.
// Shares the same swap mutex, symlink/size audit, and off-lock backup cleanup
// as `SaveUploadedModel`.
ModelUploadResult InstallStagedModelBundleDirectory(
    const std::filesystem::path& models_dir,
    std::string_view bundle_name,
    const std::filesystem::path& staged_bundle_dir,
    ModelCommitGateFn commit_gate = {});

}  // namespace vision::server
