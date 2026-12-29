#pragma once

#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <sys/stat.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif
#endif

namespace vision::os {

// Retry bound for creating a unique temporary file during atomic writes.
inline constexpr int kMaxAtomicTempFileAttempts = 32;
#if !defined(_WIN32)
inline constexpr mode_t kDefaultRegularFileMode = 0644;
#endif

inline uint64_t CurrentProcessId() noexcept {
#if defined(_WIN32)
  return static_cast<uint64_t>(::GetCurrentProcessId());
#else
  return static_cast<uint64_t>(::getpid());
#endif
}

inline bool UtcTimeFromEpoch(std::time_t unix_s, std::tm* out) noexcept {
  if (!out) return false;
#if defined(_WIN32)
  return ::gmtime_s(out, &unix_s) == 0;
#else
  return ::gmtime_r(&unix_s, out) != nullptr;
#endif
}

inline std::string GetHomeDirectory() {
  if (const char* home = std::getenv("HOME"); home && *home) {
    return std::string(home);
  }
#if defined(_WIN32)
  if (const char* profile = std::getenv("USERPROFILE");
      profile && *profile) {
    return std::string(profile);
  }
#endif
  return {};
}

inline void SetEnvIfUnset(const char* name, const char* value) noexcept {
  if (!name || !value) return;
#if defined(_WIN32)
  const char* existing = std::getenv(name);
  if (existing != nullptr && existing[0] != '\0') return;
  (void)::_putenv_s(name, value);
#else
  (void)::setenv(name, value, /*overwrite=*/0);
#endif
}

#if defined(_WIN32)
inline std::string FormatWin32Error(DWORD err) {
  return "win32 error " + std::to_string(static_cast<unsigned long>(err));
}
#endif

inline void FsyncDirectoryBestEffort(
    const std::filesystem::path& dir) noexcept {
#if defined(_WIN32)
  (void)dir;
#else
  const int dir_fd = ::open(dir.c_str(), O_RDONLY | O_CLOEXEC);
  if (dir_fd < 0) return;
#if defined(__APPLE__)
  if (::fcntl(dir_fd, F_FULLFSYNC) != 0) {
    (void)::fsync(dir_fd);
  }
#else
  (void)::fsync(dir_fd);
#endif
  (void)::close(dir_fd);
#endif
}

inline bool FsyncFileBestEffort(const std::filesystem::path& path,
                                std::string* error = nullptr) {
#if defined(_WIN32)
  HANDLE h = ::CreateFileW(
      path.c_str(), GENERIC_READ | GENERIC_WRITE,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    if (error) {
      *error = "failed opening file for sync: " +
               FormatWin32Error(::GetLastError());
    }
    return false;
  }
  const BOOL ok = ::FlushFileBuffers(h);
  const DWORD err = ::GetLastError();
  ::CloseHandle(h);
  if (!ok) {
    if (error) {
      *error = "failed syncing file to disk: " + FormatWin32Error(err);
    }
    return false;
  }
  return true;
#else
  const int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    if (error) {
      *error = "failed opening file for sync: " +
               std::string(std::strerror(errno));
    }
    return false;
  }
  bool ok = false;
#if defined(__APPLE__)
  ok = (::fcntl(fd, F_FULLFSYNC) == 0) || (::fsync(fd) == 0);
#else
  ok = (::fsync(fd) == 0);
#endif
  if (!ok && error) {
    *error = "failed syncing file to disk: " +
             std::string(std::strerror(errno));
  }
  ::close(fd);
  return ok;
#endif
}

inline bool WriteTempFileExclusiveAndSync(const std::filesystem::path& tmp_path,
                                          const void* data, size_t len,
                                          std::string* error = nullptr) {
  const auto* bytes = static_cast<const uint8_t*>(data);
#if defined(_WIN32)
  HANDLE h = ::CreateFileW(tmp_path.c_str(), GENERIC_WRITE, 0, nullptr,
                           CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (h == INVALID_HANDLE_VALUE) {
    if (error) {
      *error = "failed creating temp file: " +
               FormatWin32Error(::GetLastError());
    }
    return false;
  }
  size_t offset = 0;
  bool ok = true;
  DWORD last_err = 0;
  while (offset < len) {
    constexpr size_t kMaxWinWriteChunkBytes = 16u * 1024u * 1024u;
    const DWORD want = static_cast<DWORD>(
        (len - offset) < kMaxWinWriteChunkBytes ? (len - offset)
                                                : kMaxWinWriteChunkBytes);
    DWORD written = 0;
    if (!::WriteFile(h, bytes + offset, want, &written, nullptr) ||
        written == 0) {
      last_err = ::GetLastError();
      ok = false;
      break;
    }
    offset += static_cast<size_t>(written);
  }
  if (ok && !::FlushFileBuffers(h)) {
    last_err = ::GetLastError();
    ok = false;
  }
  if (!::CloseHandle(h) && ok) {
    last_err = ::GetLastError();
    ok = false;
  }
  if (!ok) {
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
    if (error) {
      *error = "failed writing/syncing temp file: " + FormatWin32Error(last_err);
    }
    return false;
  }
  return true;
#else
  const int fd = ::open(tmp_path.c_str(),
                        O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                        kDefaultRegularFileMode);
  if (fd < 0) {
    if (error) {
      *error = "failed creating temp file: " +
               std::string(std::strerror(errno));
    }
    return false;
  }
  size_t offset = 0;
  bool ok = true;
  while (offset < len) {
    const ssize_t n = ::write(fd, bytes + offset, len - offset);
    if (n < 0) {
      if (errno == EINTR) continue;
      if (error) {
        *error = "failed writing temp file: " +
                 std::string(std::strerror(errno));
      }
      ok = false;
      break;
    }
    if (n == 0) {
      ok = false;
      break;
    }
    offset += static_cast<size_t>(n);
  }
  if (ok) {
#if defined(__APPLE__)
    if (::fcntl(fd, F_FULLFSYNC) != 0) {
      ok = (::fsync(fd) == 0);
    }
#else
    ok = (::fsync(fd) == 0);
#endif
    if (!ok && error) {
      *error = "failed syncing temp file: " + std::string(std::strerror(errno));
    }
  }
  const bool closed = (::close(fd) == 0);
  if (ok && !closed) {
    ok = false;
    if (error) {
      *error = "failed closing temp file: " + std::string(std::strerror(errno));
    }
  }
  if (!ok) {
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
  }
  return ok;
#endif
}

inline bool ReplaceFileAtomic(const std::filesystem::path& src,
                              const std::filesystem::path& dst,
                              std::string* error = nullptr) {
#if defined(_WIN32)
  if (!::MoveFileExW(src.c_str(), dst.c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)) {
    if (error) {
      *error = "atomic replace failed: " + FormatWin32Error(::GetLastError());
    }
    return false;
  }
  return true;
#else
  if (::rename(src.c_str(), dst.c_str()) != 0) {
    if (error) {
      *error = "atomic rename failed: " + std::string(std::strerror(errno));
    }
    return false;
  }
  return true;
#endif
}

inline bool MovePathToNonExisting(const std::filesystem::path& src,
                                  const std::filesystem::path& dst,
                                  std::string* error = nullptr) {
#if defined(_WIN32)
  if (!::MoveFileExW(src.c_str(), dst.c_str(), 0)) {
    if (error) {
      *error = "move failed: " + FormatWin32Error(::GetLastError());
    }
    return false;
  }
  return true;
#else
  if (::rename(src.c_str(), dst.c_str()) != 0) {
    if (error) {
      *error = "rename failed: " + std::string(std::strerror(errno));
    }
    return false;
  }
  return true;
#endif
}

inline bool AtomicWriteFile(const std::filesystem::path& path, const void* data,
                            size_t len, std::string* error = nullptr,
                            bool fsync_parent_dir = true) {
  if (path.empty()) {
    if (error) *error = "target file path is empty";
    return false;
  }
  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      if (error) {
        *error = "failed to create parent directory: " + ec.message();
      }
      return false;
    }
  }

  static std::atomic<uint64_t> next_tmp_seq{1};
  const uint64_t pid = CurrentProcessId();
  std::filesystem::path tmp_path;
  bool wrote = false;
  std::string last_err;
  for (int attempt = 0; attempt < kMaxAtomicTempFileAttempts; ++attempt) {
    const uint64_t seq = next_tmp_seq.fetch_add(1, std::memory_order_relaxed);
    tmp_path = path;
    tmp_path += ".tmp." + std::to_string(pid) + "." + std::to_string(seq);
    if (WriteTempFileExclusiveAndSync(tmp_path, data, len, &last_err)) {
      wrote = true;
      break;
    }
    std::error_code ex_ec;
    if (!std::filesystem::exists(tmp_path, ex_ec)) {
      break;
    }
  }
  if (!wrote) {
    if (error) {
      *error = last_err.empty() ? "failed creating temp file" : last_err;
    }
    return false;
  }

  if (!ReplaceFileAtomic(tmp_path, path, error)) {
    std::filesystem::remove(tmp_path, ec);
    return false;
  }
  if (fsync_parent_dir) {
    const std::filesystem::path dir_path =
        path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
    FsyncDirectoryBestEffort(dir_path);
  }
  return true;
}

struct FileStatInfo {
  bool exists{false};
  bool is_symlink{false};
  bool is_regular{false};
  bool is_directory{false};
  uint64_t size_bytes{0};
  std::time_t mtime_unix{0};
};

inline bool InspectPathNoFollow(const std::filesystem::path& path,
                                FileStatInfo* out) noexcept {
  if (!out) return false;
  *out = FileStatInfo{};
#if defined(_WIN32)
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(path, ec);
  if (ec || !std::filesystem::exists(st)) return false;
  out->exists = true;
  out->is_symlink = std::filesystem::is_symlink(st);
  if (out->is_symlink) return true;
  out->is_regular = std::filesystem::is_regular_file(st);
  out->is_directory = std::filesystem::is_directory(st);
  struct __stat64 st64 {};
  if (::_wstat64(path.c_str(), &st64) == 0) {
    if (st64.st_size > 0) {
      out->size_bytes = static_cast<uint64_t>(st64.st_size);
    }
    out->mtime_unix = static_cast<std::time_t>(st64.st_mtime);
  }
  return true;
#else
  struct stat st {};
  if (::lstat(path.c_str(), &st) != 0) return false;
  out->exists = true;
  out->is_symlink = S_ISLNK(st.st_mode);
  out->is_regular = S_ISREG(st.st_mode);
  out->is_directory = S_ISDIR(st.st_mode);
  out->size_bytes = (st.st_size > 0) ? static_cast<uint64_t>(st.st_size) : 0u;
  out->mtime_unix = st.st_mtime;
  return true;
#endif
}

inline std::string ResolveCurrentExecutablePath() {
#if defined(_WIN32)
  constexpr size_t kInitialWinPathChars = 512u;
  constexpr size_t kMaxWinPathChars = 32768u;
  std::vector<wchar_t> buf(kInitialWinPathChars, L'\0');
  while (buf.size() <= kMaxWinPathChars) {
    const DWORD n =
        ::GetModuleFileNameW(nullptr, buf.data(), static_cast<DWORD>(buf.size()));
    if (n == 0) return {};
    if (n < buf.size() - 1u) {
      const std::filesystem::path p(std::wstring_view(buf.data(), n));
      const auto u8 = p.u8string();
      return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
    }
    buf.resize(buf.size() * 2u, L'\0');
  }
  return {};
#elif defined(__linux__)
  constexpr size_t kInitialReadlinkBufBytes = 4096;
  constexpr int kMaxReadlinkAttempts = 4;
  std::vector<char> buf(kInitialReadlinkBufBytes);
  for (int attempt = 0; attempt < kMaxReadlinkAttempts; ++attempt) {
    const ssize_t n = ::readlink("/proc/self/exe", buf.data(), buf.size() - 1);
    if (n <= 0) break;
    if (static_cast<size_t>(n) < buf.size() - 1) {
      buf[static_cast<size_t>(n)] = '\0';
      char resolved[PATH_MAX];
      if (::realpath(buf.data(), resolved) != nullptr) {
        return std::string(resolved);
      }
      return std::string(buf.data(), static_cast<size_t>(n));
    }
    buf.resize(buf.size() * 2);
  }
  return {};
#elif defined(__APPLE__)
  uint32_t size = 0;
  (void)_NSGetExecutablePath(nullptr, &size);
  if (size > 0) {
    std::vector<char> buf(size + 1, '\0');
    if (_NSGetExecutablePath(buf.data(), &size) == 0) {
      char resolved[PATH_MAX];
      if (::realpath(buf.data(), resolved) != nullptr) {
        return std::string(resolved);
      }
      return std::string(buf.data());
    }
  }
  return {};
#else
  return {};
#endif
}

}  // namespace vision::os
