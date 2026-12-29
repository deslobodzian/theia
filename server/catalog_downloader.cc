#include "server/catalog_downloader.hpp"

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
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#include "core/os_compat.hpp"
#include "server/field_mesh_store.hpp"
#include "server/model_store.hpp"

namespace vision::server {
namespace {

#if !defined(_WIN32)
constexpr mode_t kCatalogStageDirMode = 0755;
constexpr size_t kCurlStderrReadBufBytes = 1024u;
constexpr int kCurlExitCodeExecFailed = 127;
constexpr uint64_t kCatalogSizeSlackBytes = 16u * 1024u * 1024u;
constexpr long kMaxCloseFdLimit = 65536L;
constexpr int kDefaultCloseFdLimit = 4096;
constexpr unsigned char kMinPrintableAscii = 0x20u;
constexpr unsigned char kAsciiDel = 0x7Fu;
#endif

uint64_t NextCatalogStageSeq() noexcept {
  static std::atomic<uint64_t> seq{0};
  return seq.fetch_add(1, std::memory_order_relaxed);
}

struct ScopedPathCleanup {
  std::filesystem::path path;
  ~ScopedPathCleanup() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove_all(path, ec);
    }
  }
};

#if !defined(_WIN32)
std::string SanitizeErrorLine(std::string_view raw) {
  std::string out;
  out.reserve(std::min(raw.size(), kCatalogMaxStderrCaptureBytes));
  bool prev_space = true;
  for (unsigned char c : raw) {
    if (c == '\r' || c == '\n' || c == '\t' || c == ' ') {
      if (!prev_space) {
        out.push_back(' ');
        prev_space = true;
      }
      continue;
    }
    if (c >= kMinPrintableAscii && c < kAsciiDel) {
      out.push_back(static_cast<char>(c));
      prev_space = false;
    }
  }
  while (!out.empty() && out.back() == ' ') {
    out.pop_back();
  }
  return out;
}

std::string FindCurlBinary() {
  static constexpr std::array<const char*, 4> kCurlCandidates = {
      "/usr/bin/curl",
      "/bin/curl",
      "/opt/homebrew/bin/curl",
      "/usr/local/bin/curl",
  };
  for (const char* candidate : kCurlCandidates) {
    if (::access(candidate, X_OK) == 0) {
      return std::string(candidate);
    }
  }
  return {};
}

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

bool FsyncRegularFileBestEffort(const std::filesystem::path& path,
                                std::string* error) {
  return os::FsyncFileBestEffort(path, error);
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

bool ReadRegularFileBytes(const std::filesystem::path& path,
                          size_t max_bytes,
                          std::vector<uint8_t>* out,
                          std::string* error) {
  if (!out) return false;
  out->clear();
  os::FileStatInfo st{};
  if (!os::InspectPathNoFollow(path, &st) || st.is_symlink || !st.is_regular) {
    if (error) *error = "downloaded artifact is not a regular file";
    return false;
  }
  if (st.size_bytes == 0u) {
    if (error) *error = "downloaded artifact is empty";
    return false;
  }
  const uint64_t sz = st.size_bytes;
  if (sz > static_cast<uint64_t>(max_bytes)) {
    if (error) {
      *error = "downloaded artifact exceeds maximum allowed size (" +
               std::to_string(max_bytes) + " bytes)";
    }
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (error) *error = "failed opening downloaded artifact for installation";
    return false;
  }
  out->resize(static_cast<size_t>(sz));
  if (!in.read(reinterpret_cast<char*>(out->data()),
               static_cast<std::streamsize>(out->size()))) {
    out->clear();
    if (error) *error = "failed reading downloaded artifact bytes";
    return false;
  }
  return true;
}

// Fixed-argv HTTPS file fetcher invoking `/usr/bin/curl` via fork/execv (never
// shell interpolation). Supports prompt cancellation on server shutdown and
// live byte progress sampling from `dest_path`.
bool FetchFileViaCurl(std::string_view url,
                      const std::filesystem::path& dest_path,
                      uint64_t expected_size_bytes,
                      const std::atomic<bool>& cancel_flag,
                      const std::function<void(uint64_t)>& on_bytes_progress,
                      std::string* error) {
  if (!vision::IsAllowedCatalogHttpsUrl(url)) {
    if (error) *error = "catalog download URL must be a valid https:// URL";
    return false;
  }
#if defined(_WIN32)
  (void)dest_path;
  (void)expected_size_bytes;
  (void)cancel_flag;
  (void)on_bytes_progress;
  if (error) *error = "curl binary is unavailable for catalog downloads";
  return false;
#else
  const std::string curl_exe = FindCurlBinary();
  if (curl_exe.empty()) {
    if (error) *error = "curl binary is unavailable for catalog downloads";
    return false;
  }

  // Cap downloaded bytes both via curl --max-filesize and live stat() polling
  // so a compromised or misconfigured remote host cannot fill the coprocessor
  // SSD.
  const uint64_t hard_max_bytes =
      std::max<uint64_t>(kMaxModelUploadBytes, kMaxFieldMeshUploadBytes);
  const uint64_t max_allowed_bytes =
      (expected_size_bytes > 0 && expected_size_bytes <= hard_max_bytes)
          ? std::min<uint64_t>(hard_max_bytes,
                               expected_size_bytes + kCatalogSizeSlackBytes)
          : hard_max_bytes;

  int err_pipe[2]{-1, -1};
  if (::pipe(err_pipe) != 0) {
    if (error) *error = "failed creating stderr pipe for curl";
    return false;
  }
  (void)SetFdCloexec(err_pipe[0]);
  (void)SetFdCloexec(err_pipe[1]);
  (void)SetFdNonBlocking(err_pipe[0]);

  // Allocate all argument strings and argv vector strictly before fork() so
  // the child only executes async-signal-safe syscalls.
  std::vector<std::string> arg_storage = {
      curl_exe,
      "--fail",
      "--location",
      "--silent",
      "--show-error",
      "--connect-timeout",
      std::to_string(kCatalogCurlConnectTimeoutS),
      "--max-time",
      std::to_string(kCatalogCurlMaxTimeS),
      "--max-filesize",
      std::to_string(max_allowed_bytes),
      "--proto",
      "=https",
      "--proto-redir",
      "=https",
      "--output",
      dest_path.string(),
      "--",
      std::string(url),
  };
  std::vector<char*> argv;
  argv.reserve(arg_storage.size() + 1u);
  for (std::string& arg : arg_storage) {
    argv.push_back(arg.data());
  }
  argv.push_back(nullptr);

  const long max_fd = ::sysconf(_SC_OPEN_MAX);
  const int close_limit = (max_fd > 0 && max_fd < kMaxCloseFdLimit)
                              ? static_cast<int>(max_fd)
                              : kDefaultCloseFdLimit;

  const pid_t pid = ::fork();
  if (pid < 0) {
    ::close(err_pipe[0]);
    ::close(err_pipe[1]);
    if (error) {
      *error = "failed spawning curl download process: " +
               std::string(std::strerror(errno));
    }
    return false;
  }
  if (pid == 0) {
    const int dev_null = ::open("/dev/null", O_RDWR);
    if (dev_null >= 0) {
      (void)::dup2(dev_null, STDIN_FILENO);
      (void)::dup2(dev_null, STDOUT_FILENO);
      if (dev_null > STDERR_FILENO) ::close(dev_null);
    }
    (void)::dup2(err_pipe[1], STDERR_FILENO);
    for (int fd = STDERR_FILENO + 1; fd < close_limit; ++fd) {
      ::close(fd);
    }
    ::execv(curl_exe.c_str(), argv.data());
    ::_exit(kCurlExitCodeExecFailed);
  }

  ::close(err_pipe[1]);

  std::string stderr_buf;
  bool stderr_open = true;
  bool child_exited = false;
  int wait_status = 0;
  bool cancelled = false;
  bool timed_out = false;
  bool size_exceeded = false;
  const auto deadline = std::chrono::steady_clock::now() +
                        std::chrono::milliseconds(kCatalogCurlTimeoutMs);

  auto drain_stderr = [&]() {
    if (!stderr_open) return;
    char buf[kCurlStderrReadBufBytes];
    for (;;) {
      const ssize_t n = ::read(err_pipe[0], buf, sizeof(buf));
      if (n > 0) {
        if (stderr_buf.size() < kCatalogMaxStderrCaptureBytes) {
          const size_t avail = kCatalogMaxStderrCaptureBytes - stderr_buf.size();
          stderr_buf.append(buf, std::min(avail, static_cast<size_t>(n)));
        }
        continue;
      }
      if (n == 0) {
        stderr_open = false;
        break;
      }
      if (errno == EINTR) continue;
      if (errno == EAGAIN || errno == EWOULDBLOCK) break;
      stderr_open = false;
      break;
    }
  };

  while (!child_exited) {
    if (cancel_flag.load(std::memory_order_acquire)) {
      cancelled = true;
      break;
    }
    if (std::chrono::steady_clock::now() >= deadline) {
      timed_out = true;
      break;
    }

    if (stderr_open) {
      pollfd pfd{};
      pfd.fd = err_pipe[0];
      pfd.events = POLLIN | POLLHUP;
      const int rc = ::poll(&pfd, 1, kCatalogCurlPollIntervalMs);
      if (rc > 0) {
        drain_stderr();
      }
    } else {
      std::this_thread::sleep_for(
          std::chrono::milliseconds(kCatalogCurlPollIntervalMs));
    }

    {
      struct stat st {};
      if (::stat(dest_path.c_str(), &st) == 0 && st.st_size > 0) {
        const uint64_t cur_bytes = static_cast<uint64_t>(st.st_size);
        if (cur_bytes > max_allowed_bytes) {
          size_exceeded = true;
          break;
        }
        if (on_bytes_progress) {
          on_bytes_progress(cur_bytes);
        }
      }
    }

    const pid_t w = ::waitpid(pid, &wait_status, WNOHANG);
    if (w == pid) {
      child_exited = true;
      break;
    }
    if (w < 0 && errno != EINTR) {
      break;
    }
  }

  if (!child_exited) {
    (void)::kill(pid, SIGTERM);
    const auto term_deadline = std::chrono::steady_clock::now() +
                               std::chrono::milliseconds(kCatalogCurlTermGraceMs);
    while (std::chrono::steady_clock::now() < term_deadline) {
      const pid_t w = ::waitpid(pid, &wait_status, WNOHANG);
      if (w == pid || (w < 0 && errno != EINTR)) {
        child_exited = true;
        break;
      }
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    if (!child_exited) {
      (void)::kill(pid, SIGKILL);
      while (::waitpid(pid, &wait_status, 0) < 0 && errno == EINTR) {
      }
    }
  }

  drain_stderr();
  ::close(err_pipe[0]);

  if (cancelled) {
    if (error) *error = "download cancelled";
    return false;
  }
  if (timed_out) {
    if (error) *error = "download timed out";
    return false;
  }
  if (size_exceeded) {
    std::error_code rm_ec;
    std::filesystem::remove(dest_path, rm_ec);
    if (error) *error = "download exceeded maximum allowed file size";
    return false;
  }
  if (!WIFEXITED(wait_status) || WEXITSTATUS(wait_status) != 0) {
    const std::string clean_err = SanitizeErrorLine(stderr_buf);
    if (error) {
      *error = clean_err.empty()
                   ? ("download failed (curl exit " +
                      std::to_string(WIFEXITED(wait_status)
                                         ? WEXITSTATUS(wait_status)
                                         : -1) +
                      ")")
                   : clean_err;
    }
    return false;
  }
  if (on_bytes_progress) {
    struct stat st {};
    if (::stat(dest_path.c_str(), &st) == 0 && st.st_size > 0) {
      on_bytes_progress(static_cast<uint64_t>(st.st_size));
    }
  }
  return true;
#endif
}

uint64_t ExpectedTotalDownloadBytes(const vision::ModelCatalogEntry& entry) {
  switch (entry.source_type) {
    case vision::ModelCatalogSourceType::kDirectFile:
      return entry.size_bytes;
    case vision::ModelCatalogSourceType::kZipArchive:
      return (entry.archive_size_bytes > 0u) ? entry.archive_size_bytes
                                             : entry.size_bytes;
    case vision::ModelCatalogSourceType::kMultiFile: {
      uint64_t sum = 0;
      for (const auto& f : entry.files) {
        sum += f.size_bytes;
      }
      return (sum > 0u) ? sum : entry.size_bytes;
    }
  }
  return entry.size_bytes;
}

}  // namespace

CatalogDownloader::~CatalogDownloader() { Stop(); }

void CatalogDownloader::Configure(vision::ModelCatalog catalog,
                                  Options options) {
  Stop();
  std::lock_guard lock(mu_);
  stopping_ = false;
  cancel_flag_.store(false, std::memory_order_release);
  catalog_ = std::move(catalog);
  options_ = std::move(options);
  runtime_state_.clear();
  queue_.clear();
}

void CatalogDownloader::Cancel() noexcept {
  cancel_flag_.store(true, std::memory_order_release);
}

void CatalogDownloader::Stop() {
  std::thread to_join;
  {
    std::lock_guard lock(mu_);
    stopping_ = true;
    cancel_flag_.store(true, std::memory_order_release);
    for (const std::string& queued_id : queue_) {
      if (auto it = runtime_state_.find(queued_id);
          it != runtime_state_.end()) {
        it->second.downloading = false;
        it->second.progress_pct = kCatalogMinProgressPct;
      }
    }
    queue_.clear();
    if (worker_thread_.joinable()) {
      to_join = std::move(worker_thread_);
    }
  }
  cv_.notify_all();
  if (to_join.joinable()) {
    to_join.join();
  }
}

nlohmann::json CatalogDownloader::BuildEntryStatusJson(
    const vision::ModelCatalogEntry& entry,
    bool on_disk,
    const AssetRuntimeState& state) {
  std::string state_str;
  bool installed = false;
  int progress_pct = kCatalogMinProgressPct;
  std::string err;

  if (state.downloading) {
    installed = false;
    state_str = "downloading";
    progress_pct = std::clamp(state.progress_pct, kCatalogMinProgressPct,
                              kCatalogMaxInFlightProgressPct);
  } else if (on_disk) {
    installed = true;
    state_str = "installed";
    progress_pct = kCatalogMaxProgressPct;
  } else if (state.has_error) {
    installed = false;
    state_str = "error";
    progress_pct = kCatalogMinProgressPct;
    err = state.error;
  } else {
    installed = false;
    state_str = "not_installed";
    progress_pct = kCatalogMinProgressPct;
  }

  return nlohmann::json{
      {"id", entry.id},
      {"name", entry.name},
      {"display_name", entry.display_name},
      {"description", entry.description},
      {"kind", entry.kind},
      {"runtime", entry.runtime},
      {"target_dir", entry.target_dir},
      {"default_sync", entry.default_sync},
      {"size_bytes", entry.size_bytes},
      {"installed", installed},
      {"state", std::move(state_str)},
      {"progress_pct", progress_pct},
      {"error", std::move(err)},
      {"recommended_config", entry.recommended_config},
  };
}

nlohmann::json CatalogDownloader::BuildStatusJson() const {
  std::vector<vision::ModelCatalogEntry> entries;
  std::filesystem::path models_dir;
  std::filesystem::path fields_dir;
  std::unordered_map<std::string, AssetRuntimeState> states;
  {
    std::lock_guard lock(mu_);
    entries = catalog_.assets;
    models_dir = options_.models_dir;
    fields_dir = options_.fields_dir;
    states = runtime_state_;
  }

  nlohmann::json arr = nlohmann::json::array();
  for (const auto& entry : entries) {
    AssetRuntimeState st;
    if (auto it = states.find(entry.id); it != states.end()) {
      st = it->second;
    }
    const bool on_disk =
        st.downloading
            ? false
            : vision::IsCatalogEntryInstalled(entry, models_dir, fields_dir);
    arr.push_back(BuildEntryStatusJson(entry, on_disk, st));
  }
  return arr;
}

CatalogDownloadStartResult CatalogDownloader::StartDownload(
    std::string_view asset_id) {
  CatalogDownloadStartResult result;
  std::vector<vision::ModelCatalogEntry> entries_snap;
  std::filesystem::path models_dir;
  std::filesystem::path fields_dir;
  CatalogStateChangedFn on_state_changed;
  bool found = false;
  {
    std::lock_guard lock(mu_);
    if (stopping_) {
      result.status = CatalogDownloadStartStatus::kStopped;
      result.error = "server is shutting down";
      return result;
    }
    entries_snap = catalog_.assets;
    models_dir = options_.models_dir;
    fields_dir = options_.fields_dir;
    on_state_changed = options_.on_state_changed;
    for (const auto& e : entries_snap) {
      if (e.id == asset_id) {
        found = true;
        break;
      }
    }
  }

  if (!found) {
    result.status = CatalogDownloadStartStatus::kNotFound;
    result.error = "unknown catalog asset id: " + std::string(asset_id);
    return result;
  }

  // Probe on-disk installed flags strictly off-lock before mutating state.
  std::vector<bool> on_disk_flags(entries_snap.size(), false);
  bool target_on_disk = false;
  for (size_t i = 0; i < entries_snap.size(); ++i) {
    on_disk_flags[i] = vision::IsCatalogEntryInstalled(
        entries_snap[i], models_dir, fields_dir);
    if (entries_snap[i].id == asset_id) {
      target_on_disk = on_disk_flags[i];
    }
  }

  bool notify_worker = false;
  {
    std::lock_guard lock(mu_);
    if (stopping_) {
      result.status = CatalogDownloadStartStatus::kStopped;
      result.error = "server is shutting down";
      return result;
    }
    const std::string key(asset_id);
    AssetRuntimeState& st = runtime_state_[key];
    if (st.downloading) {
      result.status = CatalogDownloadStartStatus::kAlreadyDownloading;
    } else if (target_on_disk) {
      st.has_error = false;
      st.error.clear();
      st.progress_pct = kCatalogMaxProgressPct;
      result.status = CatalogDownloadStartStatus::kAlreadyInstalled;
    } else {
      st.downloading = true;
      st.has_error = false;
      st.error.clear();
      st.progress_pct = kCatalogMinProgressPct;
      queue_.push_back(key);
      if (!worker_thread_.joinable()) {
        worker_thread_ = std::thread(&CatalogDownloader::WorkerLoop, this);
      }
      notify_worker = true;
      result.status = CatalogDownloadStartStatus::kStarted;
    }

    result.assets = nlohmann::json::array();
    for (size_t i = 0; i < entries_snap.size(); ++i) {
      AssetRuntimeState entry_st;
      if (auto it = runtime_state_.find(entries_snap[i].id);
          it != runtime_state_.end()) {
        entry_st = it->second;
      }
      nlohmann::json item = BuildEntryStatusJson(
          entries_snap[i], on_disk_flags[i], entry_st);
      if (entries_snap[i].id == asset_id) {
        result.asset = item;
      }
      result.assets.push_back(std::move(item));
    }
  }

  if (notify_worker) {
    cv_.notify_one();
    if (on_state_changed) {
      on_state_changed();
    }
  }
  return result;
}

CatalogDownloadStartResult CatalogDownloader::StartSyncDefaults() {
  CatalogDownloadStartResult result;
  std::vector<vision::ModelCatalogEntry> entries_snap;
  std::filesystem::path models_dir;
  std::filesystem::path fields_dir;
  CatalogStateChangedFn on_state_changed;
  {
    std::lock_guard lock(mu_);
    if (stopping_) {
      result.status = CatalogDownloadStartStatus::kStopped;
      result.error = "server is shutting down";
      return result;
    }
    entries_snap = catalog_.assets;
    models_dir = options_.models_dir;
    fields_dir = options_.fields_dir;
    on_state_changed = options_.on_state_changed;
  }

  std::vector<bool> on_disk_flags(entries_snap.size(), false);
  for (size_t i = 0; i < entries_snap.size(); ++i) {
    on_disk_flags[i] = vision::IsCatalogEntryInstalled(
        entries_snap[i], models_dir, fields_dir);
  }

  size_t started_count = 0;
  bool any_downloading = false;
  {
    std::lock_guard lock(mu_);
    if (stopping_) {
      result.status = CatalogDownloadStartStatus::kStopped;
      result.error = "server is shutting down";
      return result;
    }
    for (size_t i = 0; i < entries_snap.size(); ++i) {
      const auto& entry = entries_snap[i];
      if (!entry.default_sync) continue;
      AssetRuntimeState& st = runtime_state_[entry.id];
      if (st.downloading) {
        any_downloading = true;
        continue;
      }
      if (on_disk_flags[i]) {
        st.has_error = false;
        st.error.clear();
        st.progress_pct = kCatalogMaxProgressPct;
        continue;
      }
      st.downloading = true;
      st.has_error = false;
      st.error.clear();
      st.progress_pct = kCatalogMinProgressPct;
      queue_.push_back(entry.id);
      ++started_count;
    }

    if (started_count > 0u && !worker_thread_.joinable()) {
      worker_thread_ = std::thread(&CatalogDownloader::WorkerLoop, this);
    }

    result.status =
        (started_count > 0u)
            ? CatalogDownloadStartStatus::kStarted
            : (any_downloading
                   ? CatalogDownloadStartStatus::kAlreadyDownloading
                   : CatalogDownloadStartStatus::kAlreadyInstalled);
    result.assets = nlohmann::json::array();
    for (size_t i = 0; i < entries_snap.size(); ++i) {
      AssetRuntimeState entry_st;
      if (auto it = runtime_state_.find(entries_snap[i].id);
          it != runtime_state_.end()) {
        entry_st = it->second;
      }
      result.assets.push_back(
          BuildEntryStatusJson(entries_snap[i], on_disk_flags[i], entry_st));
    }
  }

  if (started_count > 0u) {
    cv_.notify_one();
    if (on_state_changed) {
      on_state_changed();
    }
  }
  return result;
}

void CatalogDownloader::UpdateProgress(
    const std::string& asset_id,
    uint64_t done_bytes,
    uint64_t total_bytes,
    const CatalogStateChangedFn& on_state_changed) {
  int pct = kCatalogMinProgressPct;
  if (total_bytes > 0u) {
    const double ratio =
        static_cast<double>(std::min(done_bytes, total_bytes)) /
        static_cast<double>(total_bytes);
    pct = std::clamp(static_cast<int>(ratio * 100.0), kCatalogMinProgressPct,
                     kCatalogMaxInFlightProgressPct);
  }
  bool changed = false;
  {
    std::lock_guard lock(mu_);
    auto it = runtime_state_.find(asset_id);
    if (it != runtime_state_.end() && it->second.downloading &&
        pct > it->second.progress_pct) {
      it->second.progress_pct = pct;
      changed = true;
    }
  }
  if (changed && on_state_changed) {
    on_state_changed();
  }
}

void CatalogDownloader::WorkerLoop() {
  for (;;) {
    vision::ModelCatalogEntry entry;
    Options opts_copy;
    bool have_work = false;
    {
      std::unique_lock lock(mu_);
      cv_.wait(lock, [&]() { return stopping_ || !queue_.empty(); });
      if (stopping_) break;
      const std::string next_id = std::move(queue_.front());
      queue_.pop_front();
      if (const auto* found = catalog_.FindById(next_id)) {
        entry = *found;
        opts_copy = options_;
        have_work = true;
      } else if (auto it = runtime_state_.find(next_id);
                 it != runtime_state_.end()) {
        it->second.downloading = false;
        it->second.progress_pct = kCatalogMinProgressPct;
      }
    }
    if (have_work) {
      ProcessEntry(entry, opts_copy);
    }
  }
}

void CatalogDownloader::ProcessEntry(const vision::ModelCatalogEntry& entry,
                                     const Options& opts) {
  const CatalogFetchFileFn fetch_fn =
      opts.fetch_fn ? opts.fetch_fn : CatalogFetchFileFn(&FetchFileViaCurl);
  const uint64_t expected_total = ExpectedTotalDownloadBytes(entry);
  const std::string uniq = std::to_string(os::CurrentProcessId()) + "." +
                           std::to_string(NextCatalogStageSeq());

  std::string err;
  bool ok = false;
  std::filesystem::path installed_field_path;

  auto fail_step = [&](std::string msg) {
    err = std::move(msg);
    ok = false;
  };

  if (cancel_flag_.load(std::memory_order_acquire)) {
    fail_step("download cancelled");
  } else if (entry.source_type == vision::ModelCatalogSourceType::kDirectFile) {
    const bool is_field = (entry.target_dir == "fields");
    const std::filesystem::path& target_dir =
        is_field ? opts.fields_dir : opts.models_dir;
    if (target_dir.empty()) {
      fail_step("target asset directory is not configured");
    } else {
      std::error_code ec;
      std::filesystem::create_directories(target_dir, ec);
      if (ec) {
        fail_step("failed creating target directory: " + ec.message());
      } else {
        const std::filesystem::path stage_file =
            target_dir / (".catalog-dl." + uniq + ".tmp");
        ScopedPathCleanup stage_guard{stage_file};

        const bool fetched = fetch_fn(
            entry.url, stage_file, expected_total, cancel_flag_,
            [&](uint64_t bytes) {
              UpdateProgress(entry.id, bytes, expected_total,
                             opts.on_state_changed);
            },
            &err);
        if (!fetched) {
          if (err.empty()) err = "failed downloading " + entry.name;
        } else {
          std::string actual_sha;
          if (!vision::VerifyFileSha256(stage_file, entry.sha256, &actual_sha,
                                        &err)) {
            if (err.empty()) {
              err = "SHA-256 verification failed for " + entry.name;
            }
          } else {
            const size_t max_bytes =
                is_field ? kMaxFieldMeshUploadBytes : kMaxModelUploadBytes;
            std::vector<uint8_t> bytes;
            if (!ReadRegularFileBytes(stage_file, max_bytes, &bytes, &err)) {
              if (err.empty()) err = "failed reading verified download";
            } else if (is_field) {
              const FieldMeshUploadResult res = SaveUploadedFieldMesh(
                  opts.fields_dir, entry.name, bytes, opts.commit_gate);
              if (res.status == FieldMeshUploadStatus::kOk) {
                ok = true;
                (void)ResolveFieldMeshPath(opts.fields_dir, entry.name,
                                           &installed_field_path, nullptr);
              } else if (res.status == FieldMeshUploadStatus::kAborted) {
                fail_step("Match Lock is active; download commit aborted");
              } else {
                fail_step(res.error.empty() ? "failed installing 3D field mesh"
                                            : res.error);
              }
            } else {
              const ModelUploadResult res = SaveUploadedModel(
                  opts.models_dir, entry.name, bytes, opts.commit_gate);
              if (res.status == ModelUploadStatus::kOk) {
                ok = true;
              } else if (res.status == ModelUploadStatus::kAborted) {
                fail_step("Match Lock is active; download commit aborted");
              } else {
                fail_step(res.error.empty() ? "failed installing model file"
                                            : res.error);
              }
            }
          }
        }
      }
    }
  } else if (entry.source_type == vision::ModelCatalogSourceType::kZipArchive) {
    if (entry.target_dir != "models") {
      fail_step("zip archive catalog assets are only supported in models dir");
    } else if (opts.models_dir.empty()) {
      fail_step("models directory is not configured");
    } else {
      std::error_code ec;
      std::filesystem::create_directories(opts.models_dir, ec);
      if (ec) {
        fail_step("failed creating models directory: " + ec.message());
      } else {
        const std::filesystem::path stage_zip =
            opts.models_dir / (".catalog-dl." + uniq + ".zip");
        ScopedPathCleanup stage_guard{stage_zip};

        const bool fetched = fetch_fn(
            entry.archive_url, stage_zip, expected_total, cancel_flag_,
            [&](uint64_t bytes) {
              UpdateProgress(entry.id, bytes, expected_total,
                             opts.on_state_changed);
            },
            &err);
        if (!fetched) {
          if (err.empty()) err = "failed downloading " + entry.name + ".zip";
        } else {
          std::string actual_sha;
          if (!vision::VerifyFileSha256(stage_zip, entry.archive_sha256,
                                        &actual_sha, &err)) {
            if (err.empty()) {
              err = "SHA-256 verification failed for " + entry.name + ".zip";
            }
          } else {
            std::vector<uint8_t> zip_bytes;
            if (!ReadRegularFileBytes(stage_zip, kMaxModelUploadBytes,
                                      &zip_bytes, &err)) {
              if (err.empty()) err = "failed reading verified zip archive";
            } else {
              const ModelUploadResult res = SaveUploadedModel(
                  opts.models_dir, entry.name + ".zip", zip_bytes,
                  opts.commit_gate);
              if (res.status == ModelUploadStatus::kOk) {
                ok = true;
              } else if (res.status == ModelUploadStatus::kAborted) {
                fail_step("Match Lock is active; download commit aborted");
              } else {
                fail_step(res.error.empty() ? "failed installing zipped model"
                                            : res.error);
              }
            }
          }
        }
      }
    }
  } else if (entry.source_type == vision::ModelCatalogSourceType::kMultiFile) {
    if (entry.target_dir != "models") {
      fail_step("multi-file bundle assets are only supported in models dir");
    } else if (opts.models_dir.empty()) {
      fail_step("models directory is not configured");
    } else if (entry.files.empty()) {
      fail_step("multi-file catalog asset has no files");
    } else {
      std::error_code ec;
      std::filesystem::create_directories(opts.models_dir, ec);
      if (ec) {
        fail_step("failed creating models directory: " + ec.message());
      } else {
        const std::filesystem::path stage_dir =
            opts.models_dir / (".catalog-stage." + uniq);
        ScopedPathCleanup stage_guard{stage_dir};

        bool stage_created = false;
        std::string stage_err;
#if defined(_WIN32)
        std::error_code mk_ec;
        stage_created = std::filesystem::create_directory(stage_dir, mk_ec) &&
                        !mk_ec;
        if (!stage_created) stage_err = mk_ec.message();
#else
        stage_created = (::mkdir(stage_dir.c_str(), kCatalogStageDirMode) == 0);
        if (!stage_created) stage_err = std::strerror(errno);
#endif
        if (!stage_created) {
          fail_step("failed creating bundle staging directory: " + stage_err);
        } else {
          uint64_t completed_bytes = 0;
          bool all_files_ok = true;
          for (const auto& file : entry.files) {
            if (cancel_flag_.load(std::memory_order_acquire)) {
              err = "download cancelled";
              all_files_ok = false;
              break;
            }
            if (!vision::IsSafeCatalogRelPath(file.rel_path)) {
              err = "unsafe relative bundle path: " + file.rel_path;
              all_files_ok = false;
              break;
            }
            const std::filesystem::path dest =
                stage_dir / std::filesystem::path(file.rel_path);
            std::filesystem::create_directories(dest.parent_path(), ec);
            if (ec) {
              err = "failed creating bundle subdirectory: " + ec.message();
              all_files_ok = false;
              break;
            }
            if (!IsPathStrictlyInsideDir(dest, stage_dir)) {
              err = "bundle file escapes staging directory: " + file.rel_path;
              all_files_ok = false;
              break;
            }
            const bool fetched = fetch_fn(
                file.url, dest, file.size_bytes, cancel_flag_,
                [&](uint64_t file_bytes) {
                  const uint64_t clamped =
                      (file.size_bytes > 0u)
                          ? std::min(file_bytes, file.size_bytes)
                          : file_bytes;
                  UpdateProgress(entry.id, completed_bytes + clamped,
                                 expected_total, opts.on_state_changed);
                },
                &err);
            if (!fetched) {
              if (err.empty()) {
                err = "failed downloading " + entry.name + "/" + file.rel_path;
              }
              all_files_ok = false;
              break;
            }
            std::string actual_sha;
            if (!vision::VerifyFileSha256(dest, file.sha256, &actual_sha,
                                          &err)) {
              if (err.empty()) {
                err = "SHA-256 verification failed for " + file.rel_path;
              }
              all_files_ok = false;
              break;
            }
            if (!FsyncRegularFileBestEffort(dest, &err)) {
              all_files_ok = false;
              break;
            }
            completed_bytes += file.size_bytes;
            UpdateProgress(entry.id, completed_bytes, expected_total,
                           opts.on_state_changed);
          }

          if (all_files_ok) {
            const ModelUploadResult res = InstallStagedModelBundleDirectory(
                opts.models_dir, entry.name, stage_dir, opts.commit_gate);
            if (res.status == ModelUploadStatus::kOk) {
              stage_guard.path.clear();
              ok = true;
            } else if (res.status == ModelUploadStatus::kAborted) {
              fail_step("Match Lock is active; download commit aborted");
            } else {
              fail_step(res.error.empty() ? "failed installing model bundle"
                                          : res.error);
            }
          }
        }
      }
    }
  } else {
    fail_step("unsupported catalog asset source type");
  }

  const bool cancelled = cancel_flag_.load(std::memory_order_acquire);
  {
    std::lock_guard lock(mu_);
    AssetRuntimeState& st = runtime_state_[entry.id];
    st.downloading = false;
    if (ok) {
      st.has_error = false;
      st.error.clear();
      st.progress_pct = kCatalogMaxProgressPct;
    } else if (cancelled) {
      st.has_error = false;
      st.error.clear();
      st.progress_pct = kCatalogMinProgressPct;
    } else {
      st.has_error = true;
      st.error = err.empty() ? ("failed downloading " + entry.name) : err;
      st.progress_pct = kCatalogMinProgressPct;
    }
  }

  if (opts.on_state_changed) {
    opts.on_state_changed();
  }
  if (ok && entry.kind == "field_3d" && !installed_field_path.empty() &&
      opts.on_field_installed && !cancel_flag_.load(std::memory_order_acquire)) {
    opts.on_field_installed(entry.name, installed_field_path);
  }
}

}  // namespace vision::server
