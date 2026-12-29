#include "server/model_store.hpp"

#if !defined(_WIN32)
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <limits>
#include <mutex>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <utility>
#include <vector>

#include "core/os_compat.hpp"

namespace vision::server {
namespace {

#if !defined(_WIN32)
constexpr mode_t kModelDirMode = 0755;
constexpr size_t kPipeReadChunkBytes = 4096u;
constexpr size_t kMaxUnzipCommandOutputBytes = 4u * 1024u * 1024u;
constexpr int kUnzipPollStepMs = 50;
constexpr int kChildExecFailedExitCode = 127;
#endif
constexpr unsigned char kMinPrintableAscii = 0x20u;
constexpr unsigned char kAsciiDel = 0x7Fu;
constexpr std::string_view kZipExtensionSuffix = ".zip";
constexpr int kDecimalRadix = 10;
constexpr size_t kIsoTimestampBufBytes = 32u;
// Minimum lines emitted by `unzip -Z -s`: 2 header lines + 1 totals line.
constexpr size_t kMinZipInfoShortLines = 3u;
constexpr size_t kZipInfoHeaderLines = 2u;

std::mutex& ModelStoreSwapMutex() {
  static std::mutex mu;
  return mu;
}

uint64_t NextTempSequence() noexcept {
  static std::atomic<uint64_t> seq{0};
  return seq.fetch_add(1, std::memory_order_relaxed);
}

std::string ToLowerAscii(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return out;
}

std::string FormatUtcIso8601(std::time_t unix_s) {
  std::tm utc_tm{};
  if (!os::UtcTimeFromEpoch(unix_s, &utc_tm)) {
    return "";
  }
  char buf[kIsoTimestampBufBytes];
  const size_t n =
      std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc_tm);
  return (n > 0) ? std::string(buf, n) : std::string{};
}

bool IsPathStrictlyInsideDir(const std::filesystem::path& candidate,
                             const std::filesystem::path& dir) {
  std::error_code ec;
  const auto canon_dir = std::filesystem::weakly_canonical(dir, ec);
  if (ec || canon_dir.empty()) return false;
  const auto canon_target = std::filesystem::weakly_canonical(candidate, ec);
  if (ec || canon_target.empty()) return false;
  const auto rel = canon_target.lexically_relative(canon_dir);
  if (rel.empty() || rel == ".") return false;
  auto it = rel.begin();
  if (it == rel.end() || *it == "..") return false;
  return true;
}

void FsyncDirectoryBestEffort(const std::filesystem::path& dir) noexcept {
  os::FsyncDirectoryBestEffort(dir);
}

bool WriteTempFileAndSync(const std::filesystem::path& tmp_path,
                          std::span<const uint8_t> bytes,
                          std::string* error) {
  return os::WriteTempFileExclusiveAndSync(tmp_path, bytes.data(), bytes.size(),
                                           error);
}

enum class UploadKind : uint8_t {
  kSingleFile = 0,
  kZippedBundle = 1,
};

struct ParsedModelFormat {
  std::string runtime;
  std::string format;
  bool is_bundle_dir{false};
};

bool ClassifyStoredModelFilename(std::string_view name,
                                 ParsedModelFormat* out) {
  if (!out || name.empty()) return false;
  const std::string lower = ToLowerAscii(name);
  if (lower.ends_with(".mlpackage") &&
      lower.size() > std::string_view(".mlpackage").size()) {
    out->runtime = "coreml";
    out->format = "mlpackage";
    out->is_bundle_dir = true;
    return true;
  }
  if (lower.ends_with(".mlmodelc") &&
      lower.size() > std::string_view(".mlmodelc").size()) {
    out->runtime = "coreml";
    out->format = "mlmodelc";
    out->is_bundle_dir = true;
    return true;
  }
  if (lower.ends_with(".mlmodel") &&
      lower.size() > std::string_view(".mlmodel").size()) {
    out->runtime = "coreml";
    out->format = "mlmodel";
    out->is_bundle_dir = false;
    return true;
  }
  if (lower.ends_with(".onnx") &&
      lower.size() > std::string_view(".onnx").size()) {
    out->runtime = "onnx";
    out->format = "onnx";
    out->is_bundle_dir = false;
    return true;
  }
  return false;
}

struct ValidatedUploadSpec {
  std::string target_name;  // Final entry name inside models_dir.
  UploadKind kind{UploadKind::kSingleFile};
  std::string expected_bundle_ext;  // ".mlpackage" or ".mlmodelc" for zips.
};

bool ValidateUploadFilename(std::string_view raw_filename,
                            ValidatedUploadSpec* out,
                            std::string* error) {
  if (!out) return false;
  if (raw_filename.empty()) {
    if (error) *error = "filename query parameter is required";
    return false;
  }
  if (raw_filename.size() > kMaxModelFilenameBytes) {
    if (error) *error = "model filename exceeds maximum length";
    return false;
  }
  if (raw_filename.front() == '.') {
    if (error) *error = "hidden dotfiles are not allowed";
    return false;
  }
  if (raw_filename.front() == ' ' || raw_filename.back() == ' ') {
    if (error) *error = "model filename cannot start or end with whitespace";
    return false;
  }
  if (raw_filename.find("..") != std::string_view::npos) {
    if (error) *error = "model filename cannot contain '..'";
    return false;
  }
  for (unsigned char c : raw_filename) {
    if (c < kMinPrintableAscii || c == kAsciiDel) {
      if (error) *error = "model filename contains control characters";
      return false;
    }
    if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' ||
        c == '"' || c == '<' || c == '>' || c == '|') {
      if (error) {
        *error = "model filename must be a plain basename without path "
                 "separators or reserved characters";
      }
      return false;
    }
  }

  const std::string lower = ToLowerAscii(raw_filename);
  if (lower.ends_with(".mlmodel") &&
      lower.size() > std::string_view(".mlmodel").size()) {
    out->target_name = std::string(raw_filename);
    out->kind = UploadKind::kSingleFile;
    out->expected_bundle_ext.clear();
    return true;
  }
  if (lower.ends_with(".onnx") &&
      lower.size() > std::string_view(".onnx").size()) {
    out->target_name = std::string(raw_filename);
    out->kind = UploadKind::kSingleFile;
    out->expected_bundle_ext.clear();
    return true;
  }
  if (lower.ends_with(".mlpackage.zip") &&
      lower.size() > std::string_view(".mlpackage.zip").size()) {
    out->target_name = std::string(raw_filename.substr(
        0, raw_filename.size() - kZipExtensionSuffix.size()));
    out->kind = UploadKind::kZippedBundle;
    out->expected_bundle_ext = ".mlpackage";
    return true;
  }
  if (lower.ends_with(".mlmodelc.zip") &&
      lower.size() > std::string_view(".mlmodelc.zip").size()) {
    out->target_name = std::string(raw_filename.substr(
        0, raw_filename.size() - kZipExtensionSuffix.size()));
    out->kind = UploadKind::kZippedBundle;
    out->expected_bundle_ext = ".mlmodelc";
    return true;
  }

  if (error) {
    *error = "unsupported model filename extension (expected .mlmodel, .onnx, "
             ".mlpackage.zip, or .mlmodelc.zip)";
  }
  return false;
}

bool InspectModelEntry(const std::filesystem::path& models_dir,
                       const std::string& entry_name,
                       ModelEntry* out) {
  if (!out || entry_name.empty() || entry_name.front() == '.') return false;
  ParsedModelFormat fmt;
  if (!ClassifyStoredModelFilename(entry_name, &fmt)) return false;

  const std::filesystem::path entry_path = models_dir / entry_name;
  os::FileStatInfo st{};
  if (!os::InspectPathNoFollow(entry_path, &st)) return false;
  if (st.is_symlink) return false;

  uint64_t total_size = 0;
  std::time_t latest_mtime = st.mtime_unix;

  if (fmt.is_bundle_dir) {
    if (!st.is_directory) return false;
    std::error_code ec;
    size_t inspected = 0;
    std::filesystem::recursive_directory_iterator it(
        entry_path, std::filesystem::directory_options::none, ec);
    const std::filesystem::recursive_directory_iterator end;
    while (!ec && it != end && inspected < kMaxModelBundleEntries) {
      ++inspected;
      os::FileStatInfo child_st{};
      if (os::InspectPathNoFollow(it->path(), &child_st)) {
        if (!child_st.is_symlink) {
          if (child_st.is_regular) {
            total_size += child_st.size_bytes;
          }
          if (child_st.mtime_unix > latest_mtime) {
            latest_mtime = child_st.mtime_unix;
          }
        }
      }
      it.increment(ec);
    }
  } else {
    if (!st.is_regular) return false;
    total_size = st.size_bytes;
  }

  out->name = entry_name;
  out->path = entry_name;
  out->runtime = std::move(fmt.runtime);
  out->format = std::move(fmt.format);
  out->size_bytes = total_size;
  out->modified_iso = FormatUtcIso8601(latest_mtime);
  return true;
}

std::string FindUnzipBinary() {
#if defined(_WIN32)
  // CoreML zipped bundle extraction is unsupported on Windows; fail closed.
  return {};
#else
  static constexpr std::array<const char*, 4> kUnzipCandidates = {
      "/usr/bin/unzip",
      "/bin/unzip",
      "/opt/homebrew/bin/unzip",
      "/usr/local/bin/unzip",
  };
  for (const char* candidate : kUnzipCandidates) {
    if (::access(candidate, X_OK) == 0) {
      return std::string(candidate);
    }
  }
  return {};
#endif
}

#if !defined(_WIN32)
bool SetFdCloexec(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFD);
  if (flags < 0) return false;
  return ::fcntl(fd, F_SETFD, flags | FD_CLOEXEC) == 0;
}

bool SetFdNonBlocking(int fd) noexcept {
  const int flags = ::fcntl(fd, F_GETFL);
  if (flags < 0) return false;
  return ::fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}
#endif

// Executes a fixed-argv executable directly via fork/execv without any shell
// interpolation. All allocations happen before fork() so the child performs
// only async-signal-safe syscalls.
bool RunFixedArgvCommand(const std::string& exe_path,
                         const std::vector<std::string>& args,
                         int timeout_ms,
                         int* exit_code_out,
                         std::string* stdout_out,
                         std::string* stderr_out,
                         std::string* error_out) {
  if (stdout_out) stdout_out->clear();
  if (stderr_out) stderr_out->clear();
  if (exit_code_out) *exit_code_out = -1;
#if defined(_WIN32)
  (void)exe_path;
  (void)args;
  (void)timeout_ms;
  if (error_out) {
    *error_out = "unzip command execution is unavailable on Windows";
  }
  return false;
#else

  int out_pipe[2]{-1, -1};
  int err_pipe[2]{-1, -1};
  if (::pipe(out_pipe) != 0) {
    if (error_out) *error_out = "failed creating stdout pipe for unzip";
    return false;
  }
  if (::pipe(err_pipe) != 0) {
    ::close(out_pipe[0]);
    ::close(out_pipe[1]);
    if (error_out) *error_out = "failed creating stderr pipe for unzip";
    return false;
  }
  const int devnull_fd = ::open("/dev/null", O_RDONLY | O_CLOEXEC);
  if (devnull_fd < 0 || !SetFdCloexec(out_pipe[0]) ||
      !SetFdCloexec(out_pipe[1]) || !SetFdCloexec(err_pipe[0]) ||
      !SetFdCloexec(err_pipe[1])) {
    if (devnull_fd >= 0) ::close(devnull_fd);
    ::close(out_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[0]);
    ::close(err_pipe[1]);
    if (error_out) *error_out = "failed configuring pipes for unzip";
    return false;
  }

  std::vector<char*> argv;
  argv.reserve(args.size() + 2u);
  argv.push_back(const_cast<char*>(exe_path.c_str()));
  for (const std::string& arg : args) {
    argv.push_back(const_cast<char*>(arg.c_str()));
  }
  argv.push_back(nullptr);

  constexpr long kMaxCloseFdLimit = 65536L;
  constexpr int kDefaultCloseFdLimit = 4096;
  const long max_fd = ::sysconf(_SC_OPEN_MAX);
  const int close_limit = (max_fd > 0 && max_fd < kMaxCloseFdLimit)
                              ? static_cast<int>(max_fd)
                              : kDefaultCloseFdLimit;

  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(devnull_fd);
    ::close(out_pipe[0]);
    ::close(out_pipe[1]);
    ::close(err_pipe[0]);
    ::close(err_pipe[1]);
    if (error_out) *error_out = "failed spawning unzip process";
    return false;
  }

  if (pid == 0) {
    // Async-signal-safe child path only: close all inherited FDs > 2 so
    // server sockets are never held open across unzip execution.
    (void)::dup2(devnull_fd, STDIN_FILENO);
    (void)::dup2(out_pipe[1], STDOUT_FILENO);
    (void)::dup2(err_pipe[1], STDERR_FILENO);
    for (int fd = STDERR_FILENO + 1; fd < close_limit; ++fd) {
      ::close(fd);
    }
    ::execv(exe_path.c_str(), argv.data());
    ::_exit(kChildExecFailedExitCode);
  }

  ::close(devnull_fd);
  ::close(out_pipe[1]);
  ::close(err_pipe[1]);
  (void)SetFdNonBlocking(out_pipe[0]);
  (void)SetFdNonBlocking(err_pipe[0]);

  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(timeout_ms);
  bool out_open = true;
  bool err_open = true;
  bool timed_out = false;
  bool output_overflow = false;
  std::string local_stdout;
  std::string local_stderr;
  std::array<char, kPipeReadChunkBytes> buf{};

  auto drain_fd = [&](int fd, std::string& dst, bool& open_flag) {
    while (open_flag) {
      const ssize_t n = ::read(fd, buf.data(), buf.size());
      if (n > 0) {
        if (dst.size() + static_cast<size_t>(n) >
            kMaxUnzipCommandOutputBytes) {
          output_overflow = true;
          open_flag = false;
          break;
        }
        dst.append(buf.data(), static_cast<size_t>(n));
      } else if (n == 0) {
        open_flag = false;
      } else {
        if (errno == EINTR) continue;
        if (errno == EAGAIN || errno == EWOULDBLOCK) break;
        open_flag = false;
      }
    }
  };

  while ((out_open || err_open) && !output_overflow) {
    const auto now = std::chrono::steady_clock::now();
    if (now >= deadline) {
      timed_out = true;
      break;
    }
    const auto remaining_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now)
            .count();
    const int wait_ms =
        static_cast<int>(std::min<int64_t>(remaining_ms, kUnzipPollStepMs));
    pollfd pfds[2]{};
    nfds_t nfds = 0;
    int out_idx = -1;
    int err_idx = -1;
    if (out_open) {
      out_idx = static_cast<int>(nfds);
      pfds[nfds++] = pollfd{.fd = out_pipe[0], .events = POLLIN, .revents = 0};
    }
    if (err_open) {
      err_idx = static_cast<int>(nfds);
      pfds[nfds++] = pollfd{.fd = err_pipe[0], .events = POLLIN, .revents = 0};
    }
    const int pr = ::poll(pfds, nfds, std::max(1, wait_ms));
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (out_idx >= 0 &&
        (pfds[out_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
      drain_fd(out_pipe[0], local_stdout, out_open);
    }
    if (err_idx >= 0 &&
        (pfds[err_idx].revents & (POLLIN | POLLHUP | POLLERR))) {
      drain_fd(err_pipe[0], local_stderr, err_open);
    }
  }

  ::close(out_pipe[0]);
  ::close(err_pipe[0]);

  if (timed_out || output_overflow) {
    (void)::kill(pid, SIGKILL);
  }
  int status = 0;
  while (::waitpid(pid, &status, 0) < 0) {
    if (errno != EINTR) break;
  }

  if (timed_out) {
    if (error_out) *error_out = "model archive extraction timed out";
    return false;
  }
  if (output_overflow) {
    if (error_out) *error_out = "model archive metadata output exceeded limit";
    return false;
  }
  if (stdout_out) *stdout_out = std::move(local_stdout);
  if (stderr_out) *stderr_out = std::move(local_stderr);
  if (exit_code_out) {
    *exit_code_out = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
  }
  return true;
#endif
}

std::vector<std::string> SplitLines(std::string_view text) {
  std::vector<std::string> lines;
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t nl = text.find('\n', pos);
    std::string_view line = (nl == std::string_view::npos)
                                ? text.substr(pos)
                                : text.substr(pos, nl - pos);
    if (!line.empty() && line.back() == '\r') {
      line.remove_suffix(1u);
    }
    if (!line.empty()) {
      lines.emplace_back(line);
    }
    if (nl == std::string_view::npos) break;
    pos = nl + 1u;
  }
  return lines;
}

bool ValidateZipEntryPath(std::string_view entry, std::string* error) {
  if (entry.empty()) {
    if (error) *error = "archive contains an empty entry path";
    return false;
  }
  if (entry.front() == '/' || entry.front() == '\\') {
    if (error) {
      *error = "archive entry uses an absolute path: " + std::string(entry);
    }
    return false;
  }
  if (entry.size() >= 2u &&
      std::isalpha(static_cast<unsigned char>(entry[0])) != 0 &&
      entry[1] == ':') {
    if (error) {
      *error = "archive entry uses a drive-qualified path: " +
               std::string(entry);
    }
    return false;
  }
  for (unsigned char c : entry) {
    if (c < kMinPrintableAscii || c == kAsciiDel) {
      if (error) *error = "archive entry contains control characters";
      return false;
    }
    if (c == '\\') {
      if (error) {
        *error = "archive entry contains backslash separator: " +
                 std::string(entry);
      }
      return false;
    }
  }

  std::string_view trimmed = entry;
  if (trimmed.back() == '/') {
    trimmed.remove_suffix(1u);
    if (trimmed.empty()) {
      if (error) *error = "archive contains root directory entry";
      return false;
    }
  }

  size_t pos = 0;
  while (pos <= trimmed.size()) {
    const size_t slash = trimmed.find('/', pos);
    const std::string_view part = (slash == std::string_view::npos)
                                      ? trimmed.substr(pos)
                                      : trimmed.substr(pos, slash - pos);
    if (part.empty()) {
      if (error) {
        *error = "archive entry contains empty path component: " +
                 std::string(entry);
      }
      return false;
    }
    if (part == "..") {
      if (error) {
        *error = "archive entry contains path traversal '..': " +
                 std::string(entry);
      }
      return false;
    }
    if (slash == std::string_view::npos) break;
    pos = slash + 1u;
  }

  const std::filesystem::path norm =
      std::filesystem::path(trimmed).lexically_normal();
  if (norm.is_absolute() || norm.empty()) {
    if (error) *error = "archive entry escapes target directory";
    return false;
  }
  auto it = norm.begin();
  if (it == norm.end() || *it == "..") {
    if (error) *error = "archive entry escapes target directory";
    return false;
  }
  return true;
}

bool ValidateZipArchiveBeforeExtract(const std::string& unzip_exe,
                                     const std::filesystem::path& zip_path,
                                     ModelUploadStatus* status_out,
                                     std::string* error_out) {
  int exit_code = -1;
  std::string list_out;
  std::string list_err;
  if (!RunFixedArgvCommand(unzip_exe, {"-Z", "-1", zip_path.string()},
                           kModelUnzipTimeoutMs, &exit_code, &list_out,
                           &list_err, error_out)) {
    if (status_out) *status_out = ModelUploadStatus::kIoError;
    return false;
  }
  if (exit_code != 0) {
    if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
    if (error_out) *error_out = "invalid or corrupt zip archive";
    return false;
  }

  const std::vector<std::string> entry_names = SplitLines(list_out);
  if (entry_names.empty()) {
    if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
    if (error_out) *error_out = "zip archive is empty";
    return false;
  }
  if (entry_names.size() > kMaxModelZipEntries) {
    if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
    if (error_out) {
      *error_out = "zip archive exceeds maximum entry count (" +
                   std::to_string(kMaxModelZipEntries) + ")";
    }
    return false;
  }
  for (const std::string& entry : entry_names) {
    if (!ValidateZipEntryPath(entry, error_out)) {
      if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
      return false;
    }
  }

  // Inspect Unix permissions & uncompressed byte sizes via `unzip -Z -s` to
  // fail closed on symlinks, special files, and zip bombs before extracting.
  std::string short_out;
  std::string short_err;
  if (!RunFixedArgvCommand(unzip_exe, {"-Z", "-s", zip_path.string()},
                           kModelUnzipTimeoutMs, &exit_code, &short_out,
                           &short_err, error_out)) {
    if (status_out) *status_out = ModelUploadStatus::kIoError;
    return false;
  }
  if (exit_code != 0) {
    if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
    if (error_out) *error_out = "failed reading zip archive entry metadata";
    return false;
  }

  const std::vector<std::string> short_lines = SplitLines(short_out);
  if (short_lines.size() < kMinZipInfoShortLines ||
      short_lines.size() - kMinZipInfoShortLines != entry_names.size()) {
    if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
    if (error_out) {
      *error_out = "unexpected zip archive listing structure";
    }
    return false;
  }

  uint64_t total_uncompressed_bytes = 0;
  for (size_t i = kZipInfoHeaderLines; i + 1u < short_lines.size(); ++i) {
    std::istringstream iss(short_lines[i]);
    std::string mode_tok;
    std::string ver_tok;
    std::string os_tok;
    std::string size_tok;
    if (!(iss >> mode_tok >> ver_tok >> os_tok >> size_tok) ||
        mode_tok.empty()) {
      if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
      if (error_out) *error_out = "malformed zip archive entry metadata";
      return false;
    }
    const char file_type = mode_tok[0];
    if (file_type == 'l') {
      if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
      if (error_out) *error_out = "zip archive cannot contain symlinks";
      return false;
    }
    if (file_type != '-' && file_type != 'd' && file_type != '?') {
      if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
      if (error_out) {
        *error_out = "zip archive contains unsupported special file entry";
      }
      return false;
    }
    if (file_type == 'd' && mode_tok.size() >= 4u &&
        (mode_tok[1] != 'r' || mode_tok[2] != 'w' || mode_tok[3] != 'x')) {
      if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
      if (error_out) {
        *error_out =
            "zip archive contains non-owner-accessible directory entry";
      }
      return false;
    }
    uint64_t entry_bytes = 0;
    const auto [ptr, ec] = std::from_chars(
        size_tok.data(), size_tok.data() + size_tok.size(), entry_bytes,
        kDecimalRadix);
    if (ec != std::errc{} || ptr != size_tok.data() + size_tok.size()) {
      if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
      if (error_out) *error_out = "invalid uncompressed size in zip metadata";
      return false;
    }
    if (entry_bytes > kMaxModelZipExtractedBytes - total_uncompressed_bytes) {
      if (status_out) *status_out = ModelUploadStatus::kPayloadTooLarge;
      if (error_out) {
        *error_out = "zip archive uncompressed size exceeds safety limit";
      }
      return false;
    }
    total_uncompressed_bytes += entry_bytes;
  }
  return true;
}

bool AuditExtractedTree(const std::filesystem::path& extract_dir,
                        ModelUploadStatus* status_out,
                        std::string* error_out) {
  std::error_code ec;
  size_t entry_count = 0;
  uint64_t total_bytes = 0;
  std::filesystem::recursive_directory_iterator it(
      extract_dir, std::filesystem::directory_options::none, ec);
  const std::filesystem::recursive_directory_iterator end;
  while (!ec && it != end) {
    ++entry_count;
    if (entry_count > kMaxModelBundleEntries) {
      if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
      if (error_out) {
        *error_out = "extracted model bundle exceeds maximum entry count";
      }
      return false;
    }
    const std::filesystem::path p = it->path();
    os::FileStatInfo st{};
    if (!os::InspectPathNoFollow(p, &st)) {
      if (status_out) *status_out = ModelUploadStatus::kIoError;
      if (error_out) *error_out = "failed statting extracted model entry";
      return false;
    }
    if (st.is_symlink) {
      if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
      if (error_out) *error_out = "extracted archive contained a symlink";
      return false;
    }
    if (!st.is_regular && !st.is_directory) {
      if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
      if (error_out) {
        *error_out = "extracted archive contained an unsupported file type";
      }
      return false;
    }
    if (!IsPathStrictlyInsideDir(p, extract_dir)) {
      if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
      if (error_out) *error_out = "extracted entry escaped staging directory";
      return false;
    }
    if (st.is_regular && st.size_bytes > 0) {
      const uint64_t sz = st.size_bytes;
      if (sz > kMaxModelZipExtractedBytes - total_bytes) {
        if (status_out) *status_out = ModelUploadStatus::kPayloadTooLarge;
        if (error_out) {
          *error_out = "extracted model bundle exceeds maximum size limit";
        }
        return false;
      }
      total_bytes += sz;
    }
    it.increment(ec);
  }
  if (ec) {
    if (status_out) *status_out = ModelUploadStatus::kIoError;
    if (error_out) {
      *error_out = "failed auditing extracted archive: " + ec.message();
    }
    return false;
  }
  return true;
}

// Atomically swaps `staged_bundle` into `final_path` under
// `ModelStoreSwapMutex()`. If an existing entry is replaced, its temporary
// backup path is returned in `*backup_to_remove_out` so callers delete the
// old tree and fsync `models_dir` strictly outside all mutexes.
bool AtomicReplaceBundleDirectory(const std::filesystem::path& models_dir,
                                  const std::filesystem::path& staged_bundle,
                                  const std::filesystem::path& final_path,
                                  std::filesystem::path* backup_to_remove_out,
                                  ModelUploadStatus* status_out,
                                  std::string* error) {
  if (backup_to_remove_out) backup_to_remove_out->clear();
  std::lock_guard<std::mutex> lk(ModelStoreSwapMutex());
  os::FileStatInfo existing_st{};
  const bool target_exists = os::InspectPathNoFollow(final_path, &existing_st);
  if (target_exists && existing_st.is_symlink) {
    if (status_out) *status_out = ModelUploadStatus::kInvalidRequest;
    if (error) *error = "existing target model path is a symlink";
    return false;
  }
  if (!target_exists) {
    std::string move_err;
    if (!os::MovePathToNonExisting(staged_bundle, final_path, &move_err)) {
      if (status_out) *status_out = ModelUploadStatus::kIoError;
      if (error) {
        *error = "failed moving model bundle into place: " + move_err;
      }
      return false;
    }
    return true;
  }

  const std::filesystem::path backup_path =
      models_dir / (".replace.old." + std::to_string(os::CurrentProcessId()) +
                    "." + std::to_string(NextTempSequence()));
  std::string move_err;
  if (!os::MovePathToNonExisting(final_path, backup_path, &move_err)) {
    if (status_out) *status_out = ModelUploadStatus::kIoError;
    if (error) {
      *error = "failed staging backup of existing model: " + move_err;
    }
    return false;
  }
  if (!os::MovePathToNonExisting(staged_bundle, final_path, &move_err)) {
    (void)os::MovePathToNonExisting(backup_path, final_path);
    if (status_out) *status_out = ModelUploadStatus::kIoError;
    if (error) {
      *error = "failed replacing model bundle: " + move_err;
    }
    return false;
  }
  if (backup_to_remove_out) *backup_to_remove_out = backup_path;
  return true;
}

void MakeTreeOwnerWritableBestEffort(const std::filesystem::path& root) noexcept {
#if defined(_WIN32)
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(root, ec);
  if (ec || std::filesystem::is_symlink(st)) return;
  if (std::filesystem::is_directory(st)) {
    std::filesystem::permissions(
        root, std::filesystem::perms::owner_write,
        std::filesystem::perm_options::add, ec);
    std::filesystem::recursive_directory_iterator it(
        root, std::filesystem::directory_options::skip_permission_denied, ec);
    for (std::filesystem::recursive_directory_iterator end; !ec && it != end;
         it.increment(ec)) {
      std::error_code st_ec;
      const auto est = it->symlink_status(st_ec);
      if (st_ec || std::filesystem::is_symlink(est)) continue;
      std::filesystem::permissions(
          it->path(), std::filesystem::perms::owner_write,
          std::filesystem::perm_options::add, st_ec);
    }
  }
#else
  constexpr mode_t kOwnerDirMode = 0700;
  constexpr mode_t kOwnerFileMode = 0600;
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(root, ec);
  if (ec || std::filesystem::is_symlink(st)) return;
  if (std::filesystem::is_directory(st)) {
    ::chmod(root.c_str(), kOwnerDirMode);
    std::filesystem::recursive_directory_iterator it(
        root, std::filesystem::directory_options::skip_permission_denied, ec);
    for (std::filesystem::recursive_directory_iterator end; !ec && it != end;
         it.increment(ec)) {
      std::error_code st_ec;
      const auto est = it->symlink_status(st_ec);
      if (st_ec || std::filesystem::is_symlink(est)) continue;
      if (std::filesystem::is_directory(est)) {
        ::chmod(it->path().c_str(), kOwnerDirMode);
      } else if (std::filesystem::is_regular_file(est)) {
        ::chmod(it->path().c_str(), kOwnerFileMode);
      }
    }
  }
#endif
}

struct ScopedPathCleanup {
  std::filesystem::path path;
  ~ScopedPathCleanup() {
    if (!path.empty()) {
      MakeTreeOwnerWritableBestEffort(path);
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  }
};

}  // namespace

nlohmann::json ModelEntry::ToJson() const {
  return nlohmann::json{
      {"name", name},
      {"path", path},
      {"runtime", runtime},
      {"format", format},
      {"size_bytes", size_bytes},
      {"modified_iso", modified_iso},
  };
}

std::filesystem::path DefaultModelsDir() {
  if (const std::string home = os::GetHomeDirectory(); !home.empty()) {
    return std::filesystem::path(home) / ".config" / "frc-vision" / "models";
  }
  return std::filesystem::temp_directory_path() / "frc-vision-models";
}

std::vector<ModelEntry> ListModelsInDirectory(
    const std::filesystem::path& dir) {
  std::vector<ModelEntry> models;
  if (dir.empty()) return models;

  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    return models;
  }

  std::vector<std::string> candidate_names;
  for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end;
       it.increment(ec)) {
    const std::string name = it->path().filename().string();
    if (name.empty() || name.front() == '.') continue;
    ParsedModelFormat fmt;
    if (!ClassifyStoredModelFilename(name, &fmt)) continue;
    candidate_names.push_back(name);
  }
  std::sort(candidate_names.begin(), candidate_names.end());

  for (const std::string& name : candidate_names) {
    if (models.size() >= kMaxListedModels) break;
    ModelEntry entry;
    if (InspectModelEntry(dir, name, &entry)) {
      models.push_back(std::move(entry));
    }
  }
  return models;
}

ModelUploadResult SaveUploadedModel(
    const std::filesystem::path& models_dir,
    std::string_view raw_filename,
    std::span<const uint8_t> bytes,
    ModelCommitGateFn commit_gate) {
  ModelUploadResult result;

  if (models_dir.empty()) {
    result.status = ModelUploadStatus::kIoError;
    result.error = "models directory is not configured";
    return result;
  }

  ValidatedUploadSpec spec;
  if (!ValidateUploadFilename(raw_filename, &spec, &result.error)) {
    result.status = ModelUploadStatus::kInvalidRequest;
    return result;
  }

  if (bytes.empty()) {
    result.status = ModelUploadStatus::kInvalidRequest;
    result.error = "uploaded model payload is empty";
    return result;
  }
  if (bytes.size() > kMaxModelUploadBytes) {
    result.status = ModelUploadStatus::kPayloadTooLarge;
    result.error = "uploaded model exceeds maximum size of " +
                   std::to_string(kMaxModelUploadBytes) + " bytes";
    return result;
  }

  std::error_code ec;
  std::filesystem::create_directories(models_dir, ec);
  if (ec) {
    result.status = ModelUploadStatus::kIoError;
    result.error = "failed creating models directory: " + ec.message();
    return result;
  }
  const std::filesystem::path canon_models_dir =
      std::filesystem::weakly_canonical(models_dir, ec);
  if (ec || canon_models_dir.empty()) {
    result.status = ModelUploadStatus::kIoError;
    result.error = "failed resolving models directory: " + ec.message();
    return result;
  }

  const std::filesystem::path final_path = canon_models_dir / spec.target_name;
  if (!IsPathStrictlyInsideDir(final_path, canon_models_dir)) {
    result.status = ModelUploadStatus::kInvalidRequest;
    result.error = "target model path escapes models directory";
    return result;
  }

  const std::string uniq = std::to_string(os::CurrentProcessId()) + "." +
                           std::to_string(NextTempSequence());
  std::filesystem::path backup_to_remove;

  auto run_gated_commit = [&](std::function<bool()> commit_fn) -> bool {
    bool ran_commit = false;
    bool commit_ok = false;
    if (commit_gate) {
      const bool gate_ok = commit_gate([&]() -> bool {
        ran_commit = true;
        commit_ok = commit_fn();
        return commit_ok;
      });
      if (!ran_commit) {
        result.status = ModelUploadStatus::kAborted;
        result.error = "model upload aborted before commit";
        return false;
      }
      return gate_ok && commit_ok;
    }
    return commit_fn();
  };

  if (spec.kind == UploadKind::kSingleFile) {
    const std::filesystem::path tmp_path =
        canon_models_dir / (".upload." + uniq + ".tmp");
    ScopedPathCleanup tmp_guard{tmp_path};
    if (!WriteTempFileAndSync(tmp_path, bytes, &result.error)) {
      result.status = ModelUploadStatus::kIoError;
      return result;
    }
    const bool committed = run_gated_commit([&]() -> bool {
      std::lock_guard<std::mutex> lk(ModelStoreSwapMutex());
      os::FileStatInfo existing_st{};
      if (os::InspectPathNoFollow(final_path, &existing_st) &&
          (existing_st.is_directory || existing_st.is_symlink)) {
        result.status = ModelUploadStatus::kInvalidRequest;
        result.error =
            "existing target path is not a regular file: " + spec.target_name;
        return false;
      }
      std::string move_err;
      if (!os::ReplaceFileAtomic(tmp_path, final_path, &move_err)) {
        result.status = ModelUploadStatus::kIoError;
        result.error = "failed moving uploaded model into place: " + move_err;
        return false;
      }
      tmp_guard.path.clear();
      return true;
    });
    if (!committed) {
      return result;
    }
  } else {
    const std::string unzip_exe = FindUnzipBinary();
    if (unzip_exe.empty()) {
      result.status = ModelUploadStatus::kIoError;
      result.error = "unzip binary is unavailable for bundle extraction";
      return result;
    }

    const std::filesystem::path tmp_zip =
        canon_models_dir / (".upload." + uniq + ".zip");
    const std::filesystem::path extract_dir =
        canon_models_dir / (".extract." + uniq);
    ScopedPathCleanup zip_guard{tmp_zip};
    ScopedPathCleanup extract_guard{extract_dir};

    if (!WriteTempFileAndSync(tmp_zip, bytes, &result.error)) {
      result.status = ModelUploadStatus::kIoError;
      return result;
    }
    if (!ValidateZipArchiveBeforeExtract(unzip_exe, tmp_zip, &result.status,
                                         &result.error)) {
      return result;
    }

#if defined(_WIN32)
    std::error_code mk_ec;
    if (!std::filesystem::create_directory(extract_dir, mk_ec) || mk_ec) {
      result.status = ModelUploadStatus::kIoError;
      result.error = "failed creating extraction staging directory: " +
                     mk_ec.message();
      return result;
    }
#else
    if (::mkdir(extract_dir.c_str(), kModelDirMode) != 0) {
      result.status = ModelUploadStatus::kIoError;
      result.error = "failed creating extraction staging directory: " +
                     std::string(std::strerror(errno));
      return result;
    }
#endif

    int exit_code = -1;
    std::string unzip_stdout;
    std::string unzip_stderr;
    if (!RunFixedArgvCommand(
            unzip_exe,
            {"-qq", "-o", tmp_zip.string(), "-d", extract_dir.string()},
            kModelUnzipTimeoutMs, &exit_code, &unzip_stdout, &unzip_stderr,
            &result.error)) {
      result.status = ModelUploadStatus::kIoError;
      return result;
    }
    if (exit_code != 0) {
      result.status = ModelUploadStatus::kInvalidRequest;
      result.error = "failed extracting zip model archive";
      return result;
    }

    if (!AuditExtractedTree(extract_dir, &result.status, &result.error)) {
      return result;
    }

    // Drop macOS Finder metadata directories/files before identifying the
    // bundle root so Finder-compressed .mlpackage.zip uploads unwrap cleanly.
    std::filesystem::remove_all(extract_dir / "__MACOSX", ec);
    std::filesystem::remove(extract_dir / ".DS_Store", ec);

    std::vector<std::filesystem::path> top_entries;
    for (std::filesystem::directory_iterator it(extract_dir, ec), end;
         !ec && it != end; it.increment(ec)) {
      top_entries.push_back(it->path());
    }
    if (ec || top_entries.empty()) {
      result.status = ModelUploadStatus::kInvalidRequest;
      result.error = "zip archive contains no model bundle files";
      return result;
    }

    std::filesystem::path bundle_source = extract_dir;
    if (top_entries.size() == 1u) {
      os::FileStatInfo top_st{};
      const std::string top_lower =
          ToLowerAscii(top_entries[0].filename().string());
      if (os::InspectPathNoFollow(top_entries[0], &top_st) &&
          !top_st.is_symlink && top_st.is_directory &&
          top_lower.ends_with(spec.expected_bundle_ext)) {
        bundle_source = top_entries[0];
      }
    }

    const bool committed = run_gated_commit([&]() -> bool {
      if (!AtomicReplaceBundleDirectory(canon_models_dir, bundle_source,
                                        final_path, &backup_to_remove,
                                        &result.status, &result.error)) {
        return false;
      }
      if (bundle_source == extract_dir) {
        extract_guard.path.clear();
      }
      return true;
    });
    if (!committed) {
      return result;
    }
  }

  // Delete replaced bundle backup and fsync parent directory strictly outside
  // both `commit_gate` and `ModelStoreSwapMutex()`.
  if (!backup_to_remove.empty()) {
    std::filesystem::remove_all(backup_to_remove, ec);
  }
  FsyncDirectoryBestEffort(canon_models_dir);

  if (!InspectModelEntry(canon_models_dir, spec.target_name, &result.model)) {
    result.status = ModelUploadStatus::kIoError;
    result.error = "failed inspecting saved model entry";
    return result;
  }
  result.status = ModelUploadStatus::kOk;
  return result;
}

ModelUploadResult InstallStagedModelBundleDirectory(
    const std::filesystem::path& models_dir,
    std::string_view bundle_name,
    const std::filesystem::path& staged_bundle_dir,
    ModelCommitGateFn commit_gate) {
  ModelUploadResult result;

  if (models_dir.empty()) {
    result.status = ModelUploadStatus::kIoError;
    result.error = "models directory is not configured";
    return result;
  }
  // Validate bundle_name with the same strict basename rules as uploads, and
  // require a supported bundle directory extension (.mlpackage / .mlmodelc).
  ValidatedUploadSpec spec;
  if (!ValidateUploadFilename(std::string(bundle_name) + ".zip", &spec,
                              &result.error) ||
      spec.kind != UploadKind::kZippedBundle) {
    result.status = ModelUploadStatus::kInvalidRequest;
    if (result.error.empty()) {
      result.error = "bundle name must have a .mlpackage or .mlmodelc extension";
    }
    return result;
  }

  os::FileStatInfo stage_st{};
  if (!os::InspectPathNoFollow(staged_bundle_dir, &stage_st) ||
      stage_st.is_symlink || !stage_st.is_directory) {
    result.status = ModelUploadStatus::kInvalidRequest;
    result.error = "staged model bundle path is not a regular directory";
    return result;
  }

  if (!AuditExtractedTree(staged_bundle_dir, &result.status, &result.error)) {
    return result;
  }

  std::error_code ec;
  std::filesystem::create_directories(models_dir, ec);
  if (ec) {
    result.status = ModelUploadStatus::kIoError;
    result.error = "failed creating models directory: " + ec.message();
    return result;
  }
  const std::filesystem::path canon_models_dir =
      std::filesystem::weakly_canonical(models_dir, ec);
  if (ec || canon_models_dir.empty()) {
    result.status = ModelUploadStatus::kIoError;
    result.error = "failed resolving models directory: " + ec.message();
    return result;
  }

  const std::filesystem::path final_path = canon_models_dir / spec.target_name;
  if (!IsPathStrictlyInsideDir(final_path, canon_models_dir)) {
    result.status = ModelUploadStatus::kInvalidRequest;
    result.error = "target model path escapes models directory";
    return result;
  }

  std::filesystem::path backup_to_remove;
  auto do_commit = [&]() -> bool {
    return AtomicReplaceBundleDirectory(canon_models_dir, staged_bundle_dir,
                                        final_path, &backup_to_remove,
                                        &result.status, &result.error);
  };

  bool committed = false;
  if (commit_gate) {
    bool ran_commit = false;
    bool commit_ok = false;
    const bool gate_ok = commit_gate([&]() -> bool {
      ran_commit = true;
      commit_ok = do_commit();
      return commit_ok;
    });
    if (!ran_commit) {
      result.status = ModelUploadStatus::kAborted;
      result.error = "model install aborted before commit";
      return result;
    }
    committed = gate_ok && commit_ok;
  } else {
    committed = do_commit();
  }
  if (!committed) {
    return result;
  }

  if (!backup_to_remove.empty()) {
    std::filesystem::remove_all(backup_to_remove, ec);
  }
  FsyncDirectoryBestEffort(canon_models_dir);

  if (!InspectModelEntry(canon_models_dir, spec.target_name, &result.model)) {
    result.status = ModelUploadStatus::kIoError;
    result.error = "failed inspecting installed model bundle";
    return result;
  }
  result.status = ModelUploadStatus::kOk;
  return result;
}

bool ValidateModelUploadFilename(std::string_view raw_filename,
                                 std::string* error) {
  ValidatedUploadSpec spec;
  return ValidateUploadFilename(raw_filename, &spec, error);
}

}  // namespace vision::server
