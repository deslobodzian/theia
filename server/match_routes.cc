#include "server/match_routes.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "core/os_compat.hpp"
#include "core/socket_compat.hpp"

namespace vision::server {
namespace {

constexpr int kHttpOk = 200;
constexpr int kHttpBadRequest = 400;
constexpr int kHttpNotFound = 404;
constexpr int kHttpConflict = 409;
constexpr int kHttpLocked = 423;
constexpr int kHttpInternalError = 500;
constexpr int kHttpServiceUnavailable = 503;

constexpr std::string_view kMatchesBasePath = "/api/matches";
constexpr std::string_view kMatchesPrefix = "/api/matches/";
constexpr std::string_view kBytesRangePrefix = "bytes=";

std::string_view TrimAsciiView(std::string_view s) noexcept {
  while (!s.empty() &&
         (s.front() == ' ' || s.front() == '\t' || s.front() == '\r' ||
          s.front() == '\n')) {
    s.remove_prefix(1);
  }
  while (!s.empty() &&
         (s.back() == ' ' || s.back() == '\t' || s.back() == '\r' ||
          s.back() == '\n')) {
    s.remove_suffix(1);
  }
  return s;
}

bool StartsWithIgnoreCaseAscii(std::string_view s,
                               std::string_view prefix) noexcept {
  if (s.size() < prefix.size()) return false;
  for (size_t i = 0; i < prefix.size(); ++i) {
    const unsigned char a = static_cast<unsigned char>(s[i]);
    const unsigned char b = static_cast<unsigned char>(prefix[i]);
    if (std::tolower(a) != std::tolower(b)) return false;
  }
  return true;
}

bool ParseStrictU64(std::string_view s, uint64_t* out) noexcept {
  if (!out || s.empty()) return false;
  uint64_t val = 0;
  constexpr uint64_t kMaxDiv10 = std::numeric_limits<uint64_t>::max() / 10u;
  constexpr uint64_t kMaxMod10 = std::numeric_limits<uint64_t>::max() % 10u;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    const uint64_t digit = static_cast<uint64_t>(c - '0');
    if (val > kMaxDiv10 || (val == kMaxDiv10 && digit > kMaxMod10)) {
      return false;
    }
    val = val * 10u + digit;
  }
  *out = val;
  return true;
}

int HexNibble(char c) noexcept {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return 10 + (c - 'a');
  if (c >= 'A' && c <= 'F') return 10 + (c - 'A');
  return -1;
}

bool DecodeUrlComponentStrict(std::string_view encoded, std::string* out) {
  if (!out) return false;
  out->clear();
  out->reserve(encoded.size());
  for (size_t i = 0; i < encoded.size(); ++i) {
    const char c = encoded[i];
    if (c == '%') {
      if (i + 2u >= encoded.size()) return false;
      const int hi = HexNibble(encoded[i + 1u]);
      const int lo = HexNibble(encoded[i + 2u]);
      if (hi < 0 || lo < 0) return false;
      const char decoded = static_cast<char>((hi << 4) | lo);
      if (decoded == '\0') return false;
      out->push_back(decoded);
      i += 2u;
    } else {
      if (c == '\0') return false;
      out->push_back(c);
    }
  }
  return true;
}

std::string MimeTypeForVideoPath(const std::filesystem::path& path) {
  std::string ext = path.extension().string();
  std::transform(ext.begin(), ext.end(), ext.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  if (ext == ".mp4") return "video/mp4";
  if (ext == ".webm") return "video/webm";
  return "application/octet-stream";
}

bool SendAllFdChunked(int fd,
                      const uint8_t* data,
                      size_t len,
                      const std::atomic<bool>* stop) {
  return net::SendAllSocketChunked(fd, data, len, kMatchVideoSendTimeoutMs,
                                   kMatchVideoSendPollStepMs, stop);
}

void SendSimpleStatusResponse(int fd,
                              int status,
                              const char* reason,
                              const std::string& body_json,
                              bool head_only,
                              const std::string& extra_headers,
                              const std::atomic<bool>* stop) {
  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << " " << reason << "\r\n"
      << "Content-Type: application/json; charset=utf-8\r\n"
      << "Content-Length: " << body_json.size() << "\r\n"
      << "Cache-Control: no-store\r\n";
  if (!extra_headers.empty()) {
    hdr << extra_headers;
  }
  hdr << "Connection: close\r\n\r\n";
  const std::string h = hdr.str();
  if (!SendAllFdChunked(fd, reinterpret_cast<const uint8_t*>(h.data()),
                        h.size(), stop)) {
    return;
  }
  if (!head_only && !body_json.empty()) {
    (void)SendAllFdChunked(fd,
                           reinterpret_cast<const uint8_t*>(body_json.data()),
                           body_json.size(), stop);
  }
}

}  // namespace

ParsedByteRange ParseHttpByteRange(std::string_view range_header,
                                   uint64_t total_bytes) noexcept {
  ParsedByteRange res;
  const std::string_view trimmed = TrimAsciiView(range_header);
  if (trimmed.empty()) {
    res.status = HttpRangeParseStatus::kNoRange;
    return res;
  }
  if (total_bytes == 0u || !StartsWithIgnoreCaseAscii(trimmed, kBytesRangePrefix)) {
    res.status = HttpRangeParseStatus::kUnsatisfiable;
    return res;
  }

  const std::string_view spec =
      TrimAsciiView(trimmed.substr(kBytesRangePrefix.size()));
  // Reject multi-range requests cleanly as unsatisfiable (single-range only).
  if (spec.empty() || spec.find(',') != std::string_view::npos) {
    res.status = HttpRangeParseStatus::kUnsatisfiable;
    return res;
  }

  const size_t dash = spec.find('-');
  if (dash == std::string_view::npos ||
      spec.find('-', dash + 1u) != std::string_view::npos) {
    res.status = HttpRangeParseStatus::kUnsatisfiable;
    return res;
  }

  const std::string_view start_str = TrimAsciiView(spec.substr(0, dash));
  const std::string_view end_str = TrimAsciiView(spec.substr(dash + 1u));

  if (start_str.empty() && end_str.empty()) {
    res.status = HttpRangeParseStatus::kUnsatisfiable;
    return res;
  }

  if (start_str.empty()) {
    // Suffix byte range: `bytes=-<suffix_len>`
    uint64_t suffix_len = 0;
    if (!ParseStrictU64(end_str, &suffix_len) || suffix_len == 0u) {
      res.status = HttpRangeParseStatus::kUnsatisfiable;
      return res;
    }
    res.status = HttpRangeParseStatus::kSatisfiable;
    res.end = total_bytes - 1u;
    res.start = (suffix_len >= total_bytes) ? 0u : (total_bytes - suffix_len);
    return res;
  }

  uint64_t start = 0;
  if (!ParseStrictU64(start_str, &start) || start >= total_bytes) {
    res.status = HttpRangeParseStatus::kUnsatisfiable;
    return res;
  }

  if (end_str.empty()) {
    // Open-ended byte range: `bytes=<start>-`
    res.status = HttpRangeParseStatus::kSatisfiable;
    res.start = start;
    res.end = total_bytes - 1u;
    return res;
  }

  uint64_t end = 0;
  if (!ParseStrictU64(end_str, &end) || end < start) {
    res.status = HttpRangeParseStatus::kUnsatisfiable;
    return res;
  }
  res.status = HttpRangeParseStatus::kSatisfiable;
  res.start = start;
  res.end = std::min(end, total_bytes - 1u);
  return res;
}

void StreamMatchVideoFile(int client_fd,
                          std::string_view method,
                          const std::filesystem::path& file_path,
                          std::string_view range_header,
                          const std::atomic<bool>* stopping) {
  const bool head_only = (method == "HEAD");

  os::FileStatInfo lst{};
  if (!os::InspectPathNoFollow(file_path, &lst) || lst.is_symlink ||
      !lst.is_regular) {
    SendSimpleStatusResponse(client_fd, kHttpNotFound, "Not Found",
                             R"({"error":"match video not found"})", head_only,
                             "", stopping);
    return;
  }

#if defined(_WIN32)
  HANDLE file_handle = ::CreateFileW(
      file_path.c_str(), GENERIC_READ,
      FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
      OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file_handle == INVALID_HANDLE_VALUE) {
    SendSimpleStatusResponse(client_fd, kHttpNotFound, "Not Found",
                             R"({"error":"failed opening match video"})",
                             head_only, "", stopping);
    return;
  }
  struct HandleCloser {
    HANDLE h{INVALID_HANDLE_VALUE};
    ~HandleCloser() {
      if (h != INVALID_HANDLE_VALUE) ::CloseHandle(h);
    }
  } closer{file_handle};

  BY_HANDLE_FILE_INFORMATION bhfi{};
  LARGE_INTEGER fsize{};
  if (::GetFileType(file_handle) != FILE_TYPE_DISK ||
      !::GetFileInformationByHandle(file_handle, &bhfi) ||
      (bhfi.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) != 0 ||
      !::GetFileSizeEx(file_handle, &fsize) || fsize.QuadPart < 0) {
    SendSimpleStatusResponse(client_fd, kHttpNotFound, "Not Found",
                             R"({"error":"match video is not a regular file"})",
                             head_only, "", stopping);
    return;
  }
  const uint64_t total_bytes = static_cast<uint64_t>(fsize.QuadPart);
#else
  const int file_fd =
      ::open(file_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (file_fd < 0) {
    SendSimpleStatusResponse(client_fd, kHttpNotFound, "Not Found",
                             R"({"error":"failed opening match video"})",
                             head_only, "", stopping);
    return;
  }

  struct FdCloser {
    int fd{-1};
    ~FdCloser() {
      if (fd >= 0) ::close(fd);
    }
  } closer{file_fd};

  struct stat fst {};
  if (::fstat(file_fd, &fst) != 0 || !S_ISREG(fst.st_mode)) {
    SendSimpleStatusResponse(client_fd, kHttpNotFound, "Not Found",
                             R"({"error":"match video is not a regular file"})",
                             head_only, "", stopping);
    return;
  }

  const uint64_t total_bytes =
      (fst.st_size > 0) ? static_cast<uint64_t>(fst.st_size) : 0u;
#endif
  const ParsedByteRange range = ParseHttpByteRange(range_header, total_bytes);

  if (range.status == HttpRangeParseStatus::kUnsatisfiable) {
    const std::string extra =
        "Accept-Ranges: bytes\r\nContent-Range: bytes */" +
        std::to_string(total_bytes) + "\r\n";
    SendSimpleStatusResponse(
        client_fd, kHttpStatusRangeNotSatisfiable, "Range Not Satisfiable",
        R"({"error":"requested byte range not satisfiable"})", head_only, extra,
        stopping);
    return;
  }

  const uint64_t offset =
      (range.status == HttpRangeParseStatus::kSatisfiable) ? range.start : 0u;
  const uint64_t send_bytes =
      (range.status == HttpRangeParseStatus::kSatisfiable)
          ? ((range.end - range.start) + 1u)
          : total_bytes;
  const int status = (range.status == HttpRangeParseStatus::kSatisfiable)
                         ? kHttpStatusPartialContent
                         : kHttpOk;
  const char* reason = (status == kHttpStatusPartialContent)
                           ? "Partial Content"
                           : "OK";

  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << " " << reason << "\r\n"
      << "Content-Type: " << MimeTypeForVideoPath(file_path) << "\r\n"
      << "Accept-Ranges: bytes\r\n";
  if (range.status == HttpRangeParseStatus::kSatisfiable) {
    hdr << "Content-Range: bytes " << range.start << "-" << range.end << "/"
        << total_bytes << "\r\n";
  }
  hdr << "Content-Length: " << send_bytes << "\r\n"
      << "Cache-Control: no-store\r\n"
      << "Connection: close\r\n\r\n";
  const std::string hdr_str = hdr.str();
  if (!SendAllFdChunked(client_fd,
                        reinterpret_cast<const uint8_t*>(hdr_str.data()),
                        hdr_str.size(), stopping)) {
    return;
  }
  if (head_only || send_bytes == 0u) {
    return;
  }

  std::vector<uint8_t> chunk(kMatchVideoStreamChunkBytes);
  uint64_t pos = offset;
  uint64_t remaining = send_bytes;
#if defined(_WIN32)
  LARGE_INTEGER seek_pos{};
  seek_pos.QuadPart = static_cast<LONGLONG>(pos);
  if (!::SetFilePointerEx(file_handle, seek_pos, nullptr, FILE_BEGIN)) {
    return;
  }
#endif
  while (remaining > 0u) {
    if (stopping && stopping->load(std::memory_order_acquire)) return;
    const size_t want = static_cast<size_t>(
        std::min<uint64_t>(remaining, chunk.size()));
#if defined(_WIN32)
    DWORD bytes_read = 0;
    if (!::ReadFile(file_handle, chunk.data(), static_cast<DWORD>(want),
                    &bytes_read, nullptr) ||
        bytes_read == 0) {
      break;
    }
    const size_t got = static_cast<size_t>(bytes_read);
#else
    const ssize_t n =
        ::pread(file_fd, chunk.data(), want, static_cast<off_t>(pos));
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    const size_t got = static_cast<size_t>(n);
#endif
    if (!SendAllFdChunked(client_fd, chunk.data(), got, stopping)) {
      return;
    }
    pos += got;
    remaining -= got;
  }
}

bool HandleMatchHttpRoute(const MatchRouteContext& ctx) {
  const bool is_base = (ctx.path == kMatchesBasePath);
  const bool is_sub = (ctx.path.rfind(kMatchesPrefix, 0) == 0);
  if (!is_base && !is_sub) {
    return false;
  }

  const auto send_json = [&](int status, const nlohmann::json& j) {
    if (ctx.send_json) {
      ctx.send_json(status, j);
    }
  };

  if (!ctx.recorder) {
    send_json(kHttpServiceUnavailable,
              {{"error", "match video recorder unavailable"}});
    return true;
  }

  const int64_t now_ns =
      ctx.now_ns ? ctx.now_ns() : vision::steady_now_ns();

  // 1. GET /api/matches
  if (is_base && ctx.method == "GET") {
    uint64_t disk_used = 0;
    const auto matches = ctx.recorder->ListMatches(&disk_used);
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& m : matches) {
      arr.push_back(m.ToJson());
    }
    const auto cfg = ctx.recorder->GetConfig();
    send_json(kHttpOk, {
                           {"matches", std::move(arr)},
                           {"disk_used_bytes", disk_used},
                           {"max_disk_bytes", cfg.max_disk_bytes},
                           {"active_match_id", ctx.recorder->ActiveMatchId()},
                       });
    return true;
  }

  // 2. POST /api/matches/config (Match Lock 423 gated, fail-closed 400)
  if (ctx.method == "POST" && ctx.path == "/api/matches/config") {
    if (ctx.is_match_locked && ctx.is_match_locked()) {
      if (ctx.send_match_locked) ctx.send_match_locked();
      return true;
    }
    try {
      const auto j = nlohmann::json::parse(ctx.body);
      if (!j.is_object()) {
        send_json(kHttpBadRequest,
                  {{"error", "match recording config payload must be a JSON object"}});
        return true;
      }
      int status = kHttpBadRequest;
      std::string err;
      nlohmann::json snap;
      if (!ctx.apply_config_patch ||
          !ctx.apply_config_patch(j, &status, &err, &snap)) {
        if (status == kHttpLocked) {
          if (ctx.send_match_locked) ctx.send_match_locked();
        } else {
          send_json(status, {{"error", err.empty() ? "invalid match recording config" : err}});
        }
        return true;
      }
      send_json(kHttpOk, std::move(snap));
    } catch (const std::exception& e) {
      send_json(kHttpBadRequest, {{"error", e.what()}});
    }
    return true;
  }

  auto run_if_unlocked = [&](const std::function<void()>& action) -> bool {
    if (ctx.run_under_match_lock_gate) {
      return ctx.run_under_match_lock_gate(action);
    }
    if (ctx.is_match_locked && ctx.is_match_locked()) {
      return false;
    }
    action();
    return true;
  };

  // 3. POST /api/matches/start (Match Lock 423 gated)
  if (ctx.method == "POST" && ctx.path == "/api/matches/start") {
    std::string label;
    if (!ctx.body.empty()) {
      try {
        const auto j = nlohmann::json::parse(ctx.body);
        if (!j.is_object()) {
          send_json(kHttpBadRequest,
                    {{"error", "match start payload must be a JSON object"}});
          return true;
        }
        if (j.contains("label") && !j["label"].is_null()) {
          if (!j["label"].is_string()) {
            send_json(kHttpBadRequest,
                      {{"error", "match start 'label' must be a string"}});
            return true;
          }
          label = j["label"].get<std::string>();
          if (label.size() > kMaxMatchLabelLength) {
            send_json(kHttpBadRequest,
                      {{"error", "match start 'label' exceeds maximum length"}});
            return true;
          }
        }
      } catch (const std::exception& e) {
        send_json(kHttpBadRequest, {{"error", e.what()}});
        return true;
      }
    }

    vision::MatchManifest manifest;
    std::string err;
    vision::MatchControlResult rc = vision::MatchControlResult::kError;
    if (!run_if_unlocked([&]() {
          rc = ctx.recorder->StartManual(label, now_ns, &manifest, &err);
        })) {
      if (ctx.send_match_locked) ctx.send_match_locked();
      return true;
    }
    if (rc == vision::MatchControlResult::kAlreadyActive) {
      send_json(kHttpConflict,
                {{"error", err.empty() ? "match recording is already active"
                                       : err}});
      return true;
    }
    if (rc != vision::MatchControlResult::kOk) {
      send_json(kHttpInternalError,
                {{"error", err.empty() ? "failed starting match recording"
                                       : err}});
      return true;
    }
    if (ctx.bump_state_version) ctx.bump_state_version();
    send_json(kHttpOk, {
                           {"ok", true},
                           {"match", manifest.ToJson()},
                           {"match_recording", ctx.recorder->GetStatusJson(now_ns)},
                       });
    return true;
  }

  // 4. POST /api/matches/stop (Match Lock 423 gated)
  if (ctx.method == "POST" && ctx.path == "/api/matches/stop") {
    vision::MatchManifest manifest;
    std::string err;
    vision::MatchControlResult rc = vision::MatchControlResult::kError;
    if (!run_if_unlocked([&]() {
          rc = ctx.recorder->StopActive(now_ns, &manifest, &err);
        })) {
      if (ctx.send_match_locked) ctx.send_match_locked();
      return true;
    }
    if (rc == vision::MatchControlResult::kNotActive) {
      send_json(kHttpConflict,
                {{"error", err.empty() ? "no active match recording" : err}});
      return true;
    }
    if (rc != vision::MatchControlResult::kOk) {
      send_json(kHttpInternalError,
                {{"error", err.empty() ? "failed stopping match recording"
                                       : err}});
      return true;
    }
    if (ctx.bump_state_version) ctx.bump_state_version();
    send_json(kHttpOk, {
                           {"ok", true},
                           {"match", manifest.ToJson()},
                           {"match_recording", ctx.recorder->GetStatusJson(now_ns)},
                       });
    return true;
  }

  if (!is_sub) {
    send_json(kHttpNotFound, {{"error", "not found"}, {"path", std::string(ctx.path)}});
    return true;
  }

  // Parse `/api/matches/<match_id>[/telemetry | /overlays | /video/<filename>]`
  const std::string_view rest = ctx.path.substr(kMatchesPrefix.size());
  const size_t slash1 = rest.find('/');
  const std::string_view raw_id =
      (slash1 == std::string_view::npos) ? rest : rest.substr(0, slash1);
  const std::string_view tail =
      (slash1 == std::string_view::npos) ? std::string_view{} : rest.substr(slash1 + 1u);

  std::string match_id;
  if (!DecodeUrlComponentStrict(raw_id, &match_id) ||
      !vision::IsValidMatchId(match_id)) {
    const bool head_only = (ctx.method == "HEAD");
    if (head_only) {
      SendSimpleStatusResponse(ctx.client_fd, kHttpBadRequest, "Bad Request",
                               R"({"error":"invalid match_id"})", true, "",
                               ctx.stopping);
    } else {
      send_json(kHttpBadRequest, {{"error", "invalid match_id"}});
    }
    return true;
  }

  // 5. GET /api/matches/<match_id>
  if (tail.empty() && ctx.method == "GET") {
    const auto match = ctx.recorder->GetMatch(match_id);
    if (!match.has_value()) {
      send_json(kHttpNotFound, {{"error", "match not found"}});
      return true;
    }
    send_json(kHttpOk, match->ToJson());
    return true;
  }

  // 6. DELETE /api/matches/<match_id> (Match Lock 423 gated atomically)
  if (tail.empty() && ctx.method == "DELETE") {
    std::string err;
    vision::MatchDeleteResult drc = vision::MatchDeleteResult::kError;
    if (!run_if_unlocked([&]() {
          drc = ctx.recorder->DeleteMatch(match_id, &err);
        })) {
      if (ctx.send_match_locked) ctx.send_match_locked();
      return true;
    }
    switch (drc) {
      case vision::MatchDeleteResult::kDeleted:
        if (ctx.bump_state_version) ctx.bump_state_version();
        send_json(kHttpOk, {{"ok", true}, {"deleted", match_id}});
        return true;
      case vision::MatchDeleteResult::kInvalidId:
        send_json(kHttpBadRequest,
                  {{"error", err.empty() ? "invalid match_id" : err}});
        return true;
      case vision::MatchDeleteResult::kActiveMatch:
        send_json(kHttpConflict,
                  {{"error", err.empty() ? "cannot delete active match recording"
                                         : err}});
        return true;
      case vision::MatchDeleteResult::kNotFound:
        send_json(kHttpNotFound,
                  {{"error", err.empty() ? "match not found" : err}});
        return true;
      case vision::MatchDeleteResult::kError:
      default:
        send_json(kHttpInternalError,
                  {{"error", err.empty() ? "failed deleting match" : err}});
        return true;
    }
  }

  // 7. GET /api/matches/<match_id>/telemetry
  if (tail == "telemetry" && ctx.method == "GET") {
    nlohmann::json samples = nlohmann::json::array();
    std::string err;
    if (!ctx.recorder->ReadTelemetry(match_id, &samples, &err)) {
      const bool not_found = (err == "match not found");
      send_json(not_found ? kHttpNotFound : kHttpBadRequest,
                {{"error", err.empty() ? "failed reading match telemetry"
                                       : err}});
      return true;
    }
    send_json(kHttpOk, {
                           {"match_id", match_id},
                           {"samples", std::move(samples)},
                       });
    return true;
  }

  // 8. GET /api/matches/<match_id>/overlays
  if (tail == "overlays" && ctx.method == "GET") {
    nlohmann::json cameras = nlohmann::json::object();
    std::string err;
    if (!ctx.recorder->ReadOverlays(match_id, &cameras, &err)) {
      const bool not_found = (err == "match not found");
      send_json(not_found ? kHttpNotFound : kHttpBadRequest,
                {{"error", err.empty() ? "failed reading match overlays"
                                       : err}});
      return true;
    }
    send_json(kHttpOk, {
                           {"match_id", match_id},
                           {"cameras", std::move(cameras)},
                       });
    return true;
  }

  // 9. GET / HEAD /api/matches/<match_id>/video/<filename>
  constexpr std::string_view kVideoPrefix = "video/";
  if (tail.rfind(kVideoPrefix, 0) == 0 &&
      (ctx.method == "GET" || ctx.method == "HEAD")) {
    const bool head_only = (ctx.method == "HEAD");
    const std::string_view raw_file = tail.substr(kVideoPrefix.size());
    std::string filename;
    if (!DecodeUrlComponentStrict(raw_file, &filename) ||
        !vision::IsValidMatchTrackFilename(filename)) {
      SendSimpleStatusResponse(ctx.client_fd, kHttpBadRequest, "Bad Request",
                               R"({"error":"invalid video filename"})",
                               head_only, "", ctx.stopping);
      return true;
    }
    const auto resolved = ctx.recorder->ResolveVideoFilePath(match_id, filename);
    if (!resolved.has_value()) {
      SendSimpleStatusResponse(ctx.client_fd, kHttpNotFound, "Not Found",
                               R"({"error":"match video not found"})",
                               head_only, "", ctx.stopping);
      return true;
    }
    StreamMatchVideoFile(ctx.client_fd, ctx.method, *resolved, ctx.range_header,
                         ctx.stopping);
    return true;
  }

  send_json(kHttpNotFound,
            {{"error", "not found"}, {"path", std::string(ctx.path)}});
  return true;
}

}  // namespace vision::server
