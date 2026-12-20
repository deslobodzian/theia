#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "core/match_recorder.hpp"

namespace vision::server {

// Streaming chunk size for match video HTTP 200/206 playback (128 KiB).
// Keeps peak server RAM strictly bounded even for multi-hundred-MB MP4s.
inline constexpr size_t kMatchVideoStreamChunkBytes = 128u * 1024u;
// Socket write stall timeout and poll step when streaming video chunks.
inline constexpr int kMatchVideoSendTimeoutMs = 10'000;
inline constexpr int kMatchVideoSendPollStepMs = 50;
// Maximum custom manual match label length accepted via POST /api/matches/start.
inline constexpr size_t kMaxMatchLabelLength = 128u;

inline constexpr int kHttpStatusPartialContent = 206;
inline constexpr int kHttpStatusRangeNotSatisfiable = 416;

enum class HttpRangeParseStatus : uint8_t {
  kNoRange = 0,        // Empty Range header -> serve full 200 OK
  kSatisfiable = 1,    // Valid single byte range [start, end] -> 206
  kUnsatisfiable = 2,  // Malformed, multi-range, or out-of-bounds -> 416
};

struct ParsedByteRange {
  HttpRangeParseStatus status{HttpRangeParseStatus::kNoRange};
  uint64_t start{0};
  uint64_t end{0};  // Inclusive end byte offset when status == kSatisfiable
};

// Parses an RFC 9110 single-range HTTP `Range: bytes=...` header against
// `total_bytes`. Supports `bytes=<start>-<end>`, `bytes=<start>-`, and suffix
// `bytes=-<suffix>`. Rejects multi-range, malformed, or out-of-bounds values
// fail-closed as `kUnsatisfiable`.
ParsedByteRange ParseHttpByteRange(std::string_view range_header,
                                   uint64_t total_bytes) noexcept;

// Streams a regular video file over `client_fd` in bounded 128 KiB chunks with
// full HTTP `GET`/`HEAD`, `200 OK`, `206 Partial Content`, `416 Range Not
// Satisfiable`, `Accept-Ranges: bytes`, and `Cache-Control: no-store` support.
// Must be called strictly without holding any server mutexes.
void StreamMatchVideoFile(int client_fd,
                          std::string_view method,
                          const std::filesystem::path& file_path,
                          std::string_view range_header,
                          const std::atomic<bool>* stopping = nullptr);

struct MatchRouteContext {
  int client_fd{-1};
  std::string_view method;
  std::string_view path;
  std::string_view body;
  std::string_view range_header;
  const std::atomic<bool>* stopping{nullptr};
  std::shared_ptr<vision::MatchVideoRecorder> recorder;
  std::function<int64_t()> now_ns;
  std::function<bool()> is_match_locked;
  // Executes `action` while holding the server's match_lock_gate_mu_ shared
  // lock if Match Lock is inactive; returns false without running `action` if
  // Match Lock is active (eliminating TOCTOU races with concurrent lock).
  std::function<bool(const std::function<void()>& action)>
      run_under_match_lock_gate;
  // Validates & commits a partial MatchRecordingSettings JSON patch under
  // server lock ordering, returning the updated AppSnapshot JSON on success.
  std::function<bool(const nlohmann::json& patch,
                     int* http_status_out,
                     std::string* error_out,
                     nlohmann::json* snapshot_out)>
      apply_config_patch;
  std::function<void()> bump_state_version;
  std::function<void(int status, const nlohmann::json& j)> send_json;
  std::function<void()> send_match_locked;
};

// Dispatches `/api/matches` and `/api/matches/...` HTTP routes. Returns true
// if `ctx.path` belonged to the match API and a response was written.
bool HandleMatchHttpRoute(const MatchRouteContext& ctx);

}  // namespace vision::server
