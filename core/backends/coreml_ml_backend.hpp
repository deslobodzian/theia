#pragma once

#include <cstdlib>
#include <filesystem>
#include <memory>
#include <string_view>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

#include "core/ml_backend.hpp"

namespace vision {

// Environment variable overriding the persistent CoreML compiled-model cache dir.
inline constexpr const char* kCoreMlCacheDirEnvVar = "THEIA_COREML_CACHE_DIR";
inline constexpr const char* kCoreMlFallbackCacheDir = "/tmp/theia_coreml_cache";

// Resolves a writable persistent cache directory for compiled CoreML .mlmodelc
// artifacts in priority order:
//   1. `env_override` (THEIA_COREML_CACHE_DIR when non-empty)
//   2. `<home_dir>/.cache/frc-vision/coreml` (when `home_dir` is non-empty)
//   3. `fallback_dir` (default `/tmp/theia_coreml_cache`)
// Auto-creates missing directories; falls back gracefully to `fallback_dir` if
// the preferred path is unwritable or not a directory.
inline std::filesystem::path ResolveCoreMlCacheDirectory(
    std::string_view env_override, std::string_view home_dir,
    std::string_view fallback_dir = kCoreMlFallbackCacheDir) {
  namespace fs = std::filesystem;
  auto try_writable_dir = [](const fs::path& dir) -> bool {
    if (dir.empty()) return false;
    std::error_code ec;
    if (fs::exists(dir, ec)) {
      if (ec || !fs::is_directory(dir, ec)) return false;
    } else {
      ec.clear();
      if (!fs::create_directories(dir, ec) || ec) {
        if (!fs::is_directory(dir, ec) || ec) return false;
      }
    }
#if defined(_WIN32)
    return ::_waccess(dir.c_str(), 2) == 0;
#else
    return ::access(dir.c_str(), W_OK | X_OK) == 0;
#endif
  };

  if (!env_override.empty()) {
    const fs::path override_path{std::string(env_override)};
    if (try_writable_dir(override_path)) {
      return override_path;
    }
  } else if (!home_dir.empty()) {
    const fs::path home_cache =
        fs::path(std::string(home_dir)) / ".cache" / "frc-vision" / "coreml";
    if (try_writable_dir(home_cache)) {
      return home_cache;
    }
  }

  const fs::path fallback{std::string(fallback_dir)};
  (void)try_writable_dir(fallback);
  return fallback;
}

inline std::filesystem::path ResolveCoreMlCacheDirectory() {
  const char* env_override = std::getenv(kCoreMlCacheDirEnvVar);
  const char* home = std::getenv("HOME");
  return ResolveCoreMlCacheDirectory(
      env_override ? std::string_view(env_override) : std::string_view{},
      home ? std::string_view(home) : std::string_view{});
}

// Returns true when running on macOS with the native CoreML ObjC++ backend
// linked in.
bool IsCoreMlBackendAvailable() noexcept;

// Creates a CoreML MlTensorSession (native Apple Silicon ANE/GPU/CPU on macOS,
// fail-closed unavailable stub on non-macOS platforms).
std::unique_ptr<MlTensorSession> CreateCoreMlTensorSession();

}  // namespace vision
