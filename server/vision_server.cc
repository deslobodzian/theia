#include "server/vision_server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <limits.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <span>
#include <sstream>

#include "adapters/networktables/nt4_wire.hpp"
#include "core/capture/gltf_loader.hpp"
#include "core/capture/metal_field_renderer.hpp"
#include "core/ml_backend.hpp"
#include "core/pipeline_stage.hpp"
#include "core/sha256.hpp"
#include "core/time.hpp"
#include "server/macos_hostname.hpp"

namespace vision::server {
namespace {

static_assert(kDefaultFusionDisagreementThresholdM ==
              vision::kDefaultDisagreementThresholdM);
static_assert(kDefaultFusionDisagreementThresholdDeg ==
              vision::kDefaultDisagreementThresholdDeg);
static_assert(kGlbMagic == vision::kGlbMagic);
static_assert(kGlbVersion2 == vision::kGlbVersion2);
static_assert(kGlbHeaderBytes == vision::kGlbHeaderBytes);
static_assert(kMaxFieldMeshUploadBytes == vision::kMaxGlbFileBytes);

// HTTP status codes returned by VisionServer endpoints.
constexpr int kHttpStatusOk = 200;
constexpr int kHttpStatusAccepted = 202;
constexpr int kHttpStatusNoContent = 204;
constexpr int kHttpStatusBadRequest = 400;
constexpr int kHttpStatusForbidden = 403;
constexpr int kHttpStatusNotFound = 404;
constexpr int kHttpStatusConflict = 409;
constexpr int kHttpStatusPayloadTooLarge = 413;
constexpr int kHttpStatusUnprocessableEntity = 422;
constexpr int kHttpStatusLocked = 423;
constexpr int kHttpStatusInternalError = 500;
constexpr int kHttpStatusNotImplemented = 501;
constexpr int kHttpStatusServiceUnavailable = 503;

// Maximum valid FRC team number for 10.TE.AM.2 IPv4 octet math (TE <= 255, AM <= 99).
constexpr int kMaxFrcTeamNumber = 25599;
// Upper cap on manual calibration point submissions per /calibrate/capture call.
constexpr size_t kMaxManualCalibrationPoints = 4096;
// Bounds for transient spin-test latency calibration sample capture.
constexpr size_t kMaxLatencyCalVisionSamples = 2000u;
constexpr size_t kMaxLatencyCalGyroSamples = 4000u;
// Include gyro samples up to 500 ms before latency-calibration start so the
// earliest camera frames have bracketed gyro interpolation points.
constexpr int64_t kLatencyCalGyroLeadWindowNs = 500LL * vision::kNsPerMs;

// HTTP / WebSocket server concurrency, framing, and socket buffer limits.
constexpr int kMaxConcurrentHttpWorkers = 32;
constexpr size_t kMaxPendingHttpConns = 96;
constexpr size_t kMaxWsClients = 32;
constexpr size_t kMaxHttpHeaderBytes = 65536;
constexpr size_t kMaxHttpBodyBytes = 2u * 1024u * 1024u;
constexpr size_t kHttpUploadRecvChunkBytes = 65536u;
// Limit concurrent large binary uploads (models / 3D meshes) so parallel HTTP
// workers cannot exhaust coprocessor RAM (2 * 256 MiB max transient buffers).
constexpr int kMaxConcurrentLargeUploads = 2;
// Cap initial upload buffer reservation so a spoofed large Content-Length
// header cannot force an immediate 256 MiB allocation before payload bytes arrive.
constexpr size_t kInitialUploadReserveCapBytes = 1u * 1024u * 1024u;
// Wall-clock deadline for completing a single large binary upload.
constexpr int64_t kMaxUploadDurationNs = 120LL * vision::kNsPerS;
// Maximum recording asset size served by GET /api/recordings/<fname>.
constexpr size_t kMaxRecordingServeBytes = 32u * 1024u * 1024u;
// Chunk size for streaming regular files (.glb meshes, recorded frames) over HTTP.
constexpr size_t kFileStreamChunkBytes = 128u * 1024u;
constexpr std::string_view kModelUploadRoutePath = "/api/models/upload";
constexpr std::string_view kFieldMeshUploadRoutePath = "/api/field/mesh/upload";
constexpr int kListenBacklog = 64;
constexpr int kMaxAcceptBurstPerPoll = 64;
constexpr size_t kAcceptWakeupBufBytes = 64;
constexpr size_t kHttpRecvChunkBytes = 4096;
constexpr int kMaxNonBlockingRecvReads = 8;
constexpr size_t kWsRecvChunkBytes = 4096;
constexpr int kMaxWsRecvReadsPerTick = 4;
constexpr size_t kWsCloseCodeBytes = 2;
constexpr size_t kMaxQueuedVideoFrames = 3;
constexpr size_t kMaxQueuedPongFrames = 4;
// Browser clients only send small JSON control messages (camera/view selection)
// or RFC 6455 control frames — never 16 MiB payloads.
constexpr size_t kMaxWsControlRxBytes = 64u * 1024u;
// Hard outbound buffer cap per WS client so a slow/trickle reader cannot grow
// server memory unboundedly even across coalesced control frames.
constexpr size_t kMaxWsClientTxQueueBytes = 2u * 1024u * 1024u;
constexpr size_t kWsMinHeaderBytes = 2u;
constexpr uint8_t kWsFinBit = 0x80u;
constexpr uint8_t kWsRsvBitsMask = 0x70u;
constexpr uint8_t kWsOpcodeMask = 0x0Fu;
constexpr uint8_t kWsControlOpcodeBit = 0x08u;
constexpr uint8_t kWsMaskBit = 0x80u;
constexpr uint8_t kWsPayloadLenMask = 0x7Fu;
constexpr uint8_t kWsLen16Marker = 126u;
constexpr uint8_t kWsLen64Marker = 127u;
constexpr uint64_t kWsLen64MsbBit = uint64_t{1} << 63;
constexpr size_t kWsMaskKeyBytes = 4u;
constexpr size_t kWsMaxControlFramePayloadBytes = 125u;
constexpr uint16_t kWsCloseCodeProtocolError = 1002u;
constexpr uint16_t kWsCloseCodeMessageTooBig = 1009u;
constexpr size_t kHttpHeaderTerminatorBytes = 4;  // "\r\n\r\n"
constexpr size_t kMaxPortDigits = 5;              // "65535"
constexpr size_t kHostnameBufBytes = 256;
constexpr size_t kSha256FileChunkBytes = 65536;
constexpr size_t kIpv4MappedOffsetBytes = 12;
constexpr size_t kIpv4AddrBytes = 4;
constexpr uint32_t kIpv4LoopbackOctet = 0x7Fu;  // 127.0.0.0/8
constexpr unsigned kIpv4FirstOctetShiftBits = 24u;
constexpr mode_t kAtomicFileMode = 0644;
constexpr int kExportJsonIndentSpaces = 2;

// Server thread polling, timeout, heartbeat, and backoff intervals.
constexpr int64_t kIdentifyPulseDurationNs = 5LL * vision::kNsPerS;
constexpr int64_t kWsHeartbeatIntervalNs = 500LL * vision::kNsPerMs;
constexpr int64_t kWsSendStallTimeoutNs = 1'500LL * vision::kNsPerMs;
// Maximum elapsed time allowed to finish transmitting a single queued WS frame
// (prevents 1 B/s trickle readers from resetting kWsSendStallTimeoutNs forever).
constexpr int64_t kWsFrameSendDeadlineNs = 5LL * vision::kNsPerS;
constexpr int64_t kWsStatePushIntervalNs = 2LL * vision::kNsPerS;
constexpr int64_t kWsStaleFrameResendIntervalNs =
    vision::kStaleFrameThresholdNs;
constexpr int64_t kCalibrationMaxFrameAgeNs = 1'500LL * vision::kNsPerMs;
// Throttle live image-based calibration preview detection (checkerboard,
// ChArUco, asymmetric circles) to ~10 Hz per camera so high-FPS capture is
// never stalled during calibration.
constexpr int64_t kImageCalPreviewIntervalNs = 100LL * vision::kNsPerMs;
constexpr int64_t kPendingHttpReadDeadlineNs = 2LL * vision::kNsPerS;
constexpr int64_t kReopenCooldownNs = 6LL * vision::kNsPerS;
constexpr int64_t kStartupStaleGraceNs = 1'500LL * vision::kNsPerMs;

constexpr int kDefaultSocketSendTimeoutMs = 5000;
constexpr int kSocketSendPollStepMs = 25;
constexpr int kHttpSocketRecvTimeoutS = 2;
constexpr int kHttpModelUploadRecvTimeoutS = 30;
constexpr int kHttpSocketSendTimeoutS = 5;
constexpr int kHotplugPollIntervalMs = 2000;
constexpr int kFusionLoopIntervalMs = 30;
constexpr int64_t kFusionIdleFallbackNs =
    static_cast<int64_t>(kFusionLoopIntervalMs) * vision::kNsPerMs;
// Rolling window duration and sample cap for FusionSnapshot::fusion_hz.
constexpr int64_t kFusionRateWindowNs = 500LL * vision::kNsPerMs;
constexpr size_t kMaxFusionRateSamples = 1024u;
// MatchVideoRecorder telemetry refresh cadence (~10 Hz; FMS phase/event
// transitions still dispatch immediately).
constexpr int64_t kMatchTelemetryIntervalNs = 100LL * vision::kNsPerMs;
constexpr int kAcceptPollTimeoutMs = 50;
constexpr int kBroadcastLoopIntervalMs = 16;   // ~60 Hz WS broadcast tick
constexpr int kBroadcastIdleIntervalMs = 200;  // 5 Hz idle wait when 0 WS clients

// Live camera health/stall and recent-frame history constants.
constexpr double kLiveStallMinThresholdMs = 4500.0;
constexpr double kLiveStallExposureMultiplier = 5.0;
constexpr double kFpsZeroFrameAgeMs = 1000.0;
constexpr double kNegotiatedFpsDegradedRatio = 0.85;
constexpr double kMeasuredFpsDegradedRatio = 0.72;
constexpr double kMinMeasuredLiveFps = 0.1;
constexpr size_t kMaxRecentFrameResults = 16;
// Bounded zero-copy Frame ring retained only on depth-enabled cameras so async
// depth maps sample RGB from the exact matching capture sequence without color
// smearing during robot rotation.
constexpr size_t kMaxRecentColorFrames = 4u;

// Initial per-camera browser stream defaults (balanced for multi-camera bandwidth).
constexpr double kInitialStreamMaxFps = 15.0;
constexpr double kInitialStreamScale = 0.5;
constexpr int kInitialStreamQuality = 72;

// Runtime WebSocket VIS2 stream delivery clamps and thumbnail sizing.
constexpr double kThumbnailFps = 2.5;
// Overview grid thumbnails run at a responsive 10 Hz across all cameras.
constexpr double kOverviewThumbnailFps = 10.0;
constexpr int64_t kOverviewThumbnailIntervalNs =
    static_cast<int64_t>(vision::kNsPerS / kOverviewThumbnailFps);
// Match thumbnails render at about 15 Hz in CameraThumbnail.
constexpr int64_t kMatchThumbnailIntervalNs =
    static_cast<int64_t>(vision::kNsPerS / kInitialStreamMaxFps);
constexpr uint32_t kThumbnailMaxWidthPx = 320u;
constexpr uint32_t kMinStreamWidthPx = 160u;
constexpr uint32_t kMinStreamHeightPx = 90u;
constexpr int kThumbnailMaxJpegQuality = 52;
// FMS match-mode low-bandwidth browser video fallback limits (forces all views
// onto <= 320 px thumbnails at <= 4.0 fps and JPEG quality <= 50 so operators
// retain situational awareness well within the VH-109 radio cap).
constexpr double kFmsLowBwMaxFps = 4.0;
constexpr int64_t kFmsLowBwIntervalNs =
    static_cast<int64_t>(vision::kNsPerS / kFmsLowBwMaxFps);
constexpr int kFmsLowBwMaxJpegQuality = 50;
constexpr double kDefaultPrimaryStreamFps = 20.0;
constexpr double kMinRuntimeStreamFps = 1.0;
constexpr double kMaxRuntimeStreamFps = 60.0;
constexpr double kMinRuntimeStreamScale = 0.2;
constexpr double kMaxRuntimeStreamScale = vision::kMaxStreamScale;

// Aggregate browser video bandwidth-cap token bucket and adaptive JPEG quality
// throttling constants.
constexpr double kBitsPerByte = 8.0;
constexpr double kBitsPerKilobit = 1000.0;
constexpr double kBytesPerSecondPerKbps = kBitsPerKilobit / kBitsPerByte;
constexpr double kBwBucketMaxBurstS = 0.25;
constexpr double kMaxBwRefillStepS = 1.0;
constexpr int kMinAdaptiveJpegQuality = 25;

// Runtime /api/fusion UI clamp bounds (tighter than persisted config bounds).
constexpr double kMinRuntimeDisagreementThresholdM = 0.02;
constexpr double kMaxRuntimeDisagreementThresholdM = 5.0;
constexpr double kMinRuntimeDisagreementThresholdDeg = 0.5;
constexpr double kMaxRuntimeDisagreementThresholdDeg = 90.0;

// Runtime /calibrate/start API clamp bounds for guided calibration boards.
constexpr int kMinCalBoardDim = 2;
constexpr int kMaxCalBoardDim = 12;
constexpr double kMinCalTagSizeM = 0.01;
constexpr double kMaxCalTagSizeM = 1.0;
constexpr int32_t kMinCalFirstTagId = 0;
constexpr int32_t kMaxCalFirstTagId = 500;
constexpr uint32_t kMinCalSamples = vision::kDefaultMinSolveSamples;
constexpr uint32_t kMaxCalSamples = 40u;

// Asymmetric circles grid default dot-diameter ratio relative to spacing_m.
constexpr double kDefaultCirclesDiameterRatio =
    vision::kDefaultCirclesGridDiameterM / vision::kDefaultCirclesGridSpacingM;

// Fallback uncalibrated Brown-Conrady intrinsics scaled from 1280px reference
// width (~76 deg horizontal FOV, typical FRC wide-angle lens).
constexpr double kFallbackRefWidthPx =
    static_cast<double>(vision::kDefaultCameraWidthPx);
constexpr double kFallbackFocalLengthAtRefPx = 820.0;
constexpr double kFallbackDistK1 = -0.06;
constexpr double kFallbackDistK2 = 0.015;

// Demo-mode camera defaults and fault-injection simulation parameters.
constexpr double kDemoExposureMs = 4.0;
constexpr double kDemoGain = 2.0;
constexpr double kDemoMinDecisionMargin = 18.0;
constexpr double kDemoCalBaseReprojPx = 0.21;
constexpr double kDemoCalPerCamReprojStepPx = 0.03;
constexpr uint32_t kDemoCalSampleCount = 16;

constexpr double kFaultHalfFpsMultiplier = 0.5;
constexpr int kFaultDefaultTeamNumber = 5687;
constexpr int kFaultWrongTeamNumber = 9999;
constexpr int32_t kFaultUnknownTagIdOffset = 50;
constexpr double kFaultDisagreeOffsetXM = 0.65;
constexpr double kFaultDisagreeOffsetYM = 0.28;
constexpr double kFaultDisagreeOffsetYawDeg = 18.0;

std::string TrimAscii(std::string_view s) {
  size_t b = 0;
  while (b < s.size() &&
         (s[b] == ' ' || s[b] == '\t' || s[b] == '\r' || s[b] == '\n')) {
    ++b;
  }
  size_t e = s.size();
  while (e > b &&
         (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\r' ||
          s[e - 1] == '\n')) {
    --e;
  }
  return std::string(s.substr(b, e - b));
}

bool ConstantTimeEquals(std::string_view a, std::string_view b) noexcept {
  const size_t max_len = std::max(a.size(), b.size());
  unsigned char diff = static_cast<unsigned char>(a.size() != b.size());
  for (size_t i = 0; i < max_len; ++i) {
    const unsigned char ca =
        (i < a.size()) ? static_cast<unsigned char>(a[i]) : 0u;
    const unsigned char cb =
        (i < b.size()) ? static_cast<unsigned char>(b[i]) : 0u;
    diff |= static_cast<unsigned char>(ca ^ cb);
  }
  return diff == 0;
}

std::string BytesToLowerHex(const uint8_t* data, size_t len) {
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out;
  out.reserve(len * 2);
  for (size_t i = 0; i < len; ++i) {
    out.push_back(kHex[(data[i] >> 4) & 0x0Fu]);
    out.push_back(kHex[data[i] & 0x0Fu]);
  }
  return out;
}

std::string ResolveRunningExecutablePath() {
#if defined(__linux__)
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
#endif
  return "";
}

bool IsPathInsideDir(const std::filesystem::path& candidate,
                     const std::filesystem::path& dir) {
  std::error_code ec;
  const auto canon_dir = std::filesystem::weakly_canonical(dir, ec);
  if (ec || canon_dir.empty()) return false;
  const auto canon_target = std::filesystem::weakly_canonical(candidate, ec);
  if (ec || canon_target.empty()) return false;
  const auto rel = canon_target.lexically_relative(canon_dir);
  if (rel.empty()) return false;
  auto it = rel.begin();
  if (it == rel.end() || *it == "..") return false;
  return true;
}

std::string ToLowerAscii(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  return out;
}

bool ParsePortString(std::string_view p) noexcept {
  if (p.empty() || p.size() > kMaxPortDigits) return false;
  uint32_t v = 0;
  for (unsigned char c : p) {
    if (c < '0' || c > '9') return false;
    v = v * 10u + static_cast<uint32_t>(c - '0');
  }
  return v >= static_cast<uint32_t>(vision::kMinTcpPort) &&
         v <= static_cast<uint32_t>(vision::kMaxTcpPort);
}

bool SockaddrMatchesHost(const sockaddr* sa,
                         const in_addr* host_v4,
                         const in6_addr* host_v6) noexcept {
  if (!sa) return false;
  if (sa->sa_family == AF_INET) {
    const auto* sin = reinterpret_cast<const sockaddr_in*>(sa);
    if (sin->sin_addr.s_addr == htonl(INADDR_ANY)) return false;
    if (host_v4 && sin->sin_addr.s_addr == host_v4->s_addr) return true;
    if (host_v6 && IN6_IS_ADDR_V4MAPPED(host_v6)) {
      in_addr mapped{};
      std::memcpy(&mapped, host_v6->s6_addr + kIpv4MappedOffsetBytes,
                  kIpv4AddrBytes);
      if (mapped.s_addr == sin->sin_addr.s_addr) return true;
    }
  } else if (sa->sa_family == AF_INET6) {
    const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(sa);
    if (IN6_IS_ADDR_UNSPECIFIED(&sin6->sin6_addr)) return false;
    if (host_v6 &&
        std::memcmp(&sin6->sin6_addr, host_v6, sizeof(in6_addr)) == 0) {
      return true;
    }
    if (host_v4 && IN6_IS_ADDR_V4MAPPED(&sin6->sin6_addr)) {
      in_addr mapped{};
      std::memcpy(&mapped, sin6->sin6_addr.s6_addr + kIpv4MappedOffsetBytes,
                  kIpv4AddrBytes);
      if (mapped.s_addr == host_v4->s_addr) return true;
    }
  }
  return false;
}

bool WriteAtomicallyToFile(const std::filesystem::path& path,
                           std::string_view payload,
                           std::string* error) {
  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      if (error) *error = "failed to create parent directory: " + ec.message();
      return false;
    }
  }
  static std::atomic<uint64_t> tmp_seq{0};
  const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
  const std::filesystem::path tmp_path =
      path.string() + ".tmp." + std::to_string(::getpid()) + "." +
      std::to_string(seq);
  const int fd = ::open(tmp_path.c_str(),
                        O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                        kAtomicFileMode);
  if (fd < 0) {
    if (error) *error = "failed to open temp file: " + std::string(std::strerror(errno));
    return false;
  }
  size_t off = 0;
  bool ok = true;
  while (off < payload.size()) {
    const ssize_t n = ::write(fd, payload.data() + off, payload.size() - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      ok = false;
      break;
    }
    off += static_cast<size_t>(n);
  }
  if (ok) {
#if defined(__APPLE__)
    if (::fcntl(fd, F_FULLFSYNC) != 0) {
      ok = (::fsync(fd) == 0);
    }
#else
    ok = (::fsync(fd) == 0);
#endif
  }
  ::close(fd);
  if (!ok) {
    std::filesystem::remove(tmp_path, ec);
    if (error) *error = "failed writing temp file";
    return false;
  }
  if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
    std::filesystem::remove(tmp_path, ec);
    if (error) *error = "failed renaming temp file";
    return false;
  }
  const std::filesystem::path dir_path =
      path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
  const int dir_fd = ::open(dir_path.c_str(), O_RDONLY | O_CLOEXEC);
  if (dir_fd >= 0) {
    ::fsync(dir_fd);
    ::close(dir_fd);
  }
  return true;
}

const char* StatusTextForCode(int status) noexcept {
  switch (status) {
    case kHttpStatusOk:
      return "OK";
    case kHttpStatusAccepted:
      return "Accepted";
    case kHttpStatusNoContent:
      return "No Content";
    case kHttpStatusBadRequest:
      return "Bad Request";
    case kHttpStatusForbidden:
      return "Forbidden";
    case kHttpStatusNotFound:
      return "Not Found";
    case kHttpStatusConflict:
      return "Conflict";
    case kHttpStatusPayloadTooLarge:
      return "Payload Too Large";
    case kHttpStatusUnprocessableEntity:
      return "Unprocessable Entity";
    case kHttpStatusLocked:
      return "Locked";
    case kHttpStatusInternalError:
      return "Internal Server Error";
    case kHttpStatusNotImplemented:
      return "Not Implemented";
    case kHttpStatusServiceUnavailable:
      return "Service Unavailable";
    default:
      return "Error";
  }
}

bool SendAllFd(int fd, const uint8_t* data, size_t len,
               int timeout_ms = kDefaultSocketSendTimeoutMs,
               const std::atomic<bool>* stop = nullptr) {
  size_t off = 0;
  int waited_ms = 0;
  int send_flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
  send_flags |= MSG_NOSIGNAL;
#endif
  while (off < len) {
    if (stop && stop->load(std::memory_order_acquire)) return false;
    const ssize_t n = ::send(fd, data + off, len - off, send_flags);
    if (n > 0) {
      off += static_cast<size_t>(n);
      waited_ms = 0;
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      if (waited_ms >= timeout_ms) return false;
      pollfd pfd{.fd = fd, .events = POLLOUT, .revents = 0};
      const int pr = ::poll(&pfd, 1, kSocketSendPollStepMs);
      if (stop && stop->load(std::memory_order_acquire)) return false;
      if (pr < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return false;
      }
      waited_ms += kSocketSendPollStepMs;
      continue;
    }
    return false;
  }
  return true;
}

void SendHttpResponseImpl(int fd, int status, const std::string& content_type,
                          const uint8_t* body, size_t body_len,
                          const std::string& extra_headers = "",
                          const std::atomic<bool>* stop = nullptr) {
  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << " " << StatusTextForCode(status) << "\r\n"
      << "Content-Type: " << content_type << "\r\n"
      << "Content-Length: " << body_len << "\r\n"
      << "Cache-Control: no-store\r\n";
  if (!extra_headers.empty()) {
    hdr << extra_headers;
  }
  hdr << "Connection: close\r\n\r\n";
  const std::string h = hdr.str();
  if (!SendAllFd(fd, reinterpret_cast<const uint8_t*>(h.data()), h.size(),
                 kDefaultSocketSendTimeoutMs, stop)) {
    return;
  }
  if (body && body_len > 0) {
    SendAllFd(fd, body, body_len, kDefaultSocketSendTimeoutMs, stop);
  }
}

// Streams a regular, non-symlink file directly from a single `O_NOFOLLOW` file
// descriptor in bounded chunks (`kFileStreamChunkBytes`) so large assets never
// trigger full-file heap allocations or open/stat TOCTOU races. Returns false
// BEFORE writing any bytes to `client_fd` if the file cannot be opened, is a
// symlink/non-regular file, or violates size bounds.
bool StreamRegularFileHttp(int client_fd,
                           const std::filesystem::path& file_path,
                           const std::string& content_type,
                           size_t max_bytes,
                           bool allow_empty,
                           const std::atomic<bool>* stop = nullptr) {
  const int ffd = ::open(file_path.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW);
  if (ffd < 0) return false;
  struct ScopedFd {
    int fd{-1};
    ~ScopedFd() {
      if (fd >= 0) ::close(fd);
    }
  } guard{ffd};

  struct stat st {};
  if (::fstat(ffd, &st) != 0 || !S_ISREG(st.st_mode) || st.st_size < 0) {
    return false;
  }
  const uint64_t file_size = static_cast<uint64_t>(st.st_size);
  if ((!allow_empty && file_size == 0u) || file_size > max_bytes) {
    return false;
  }

  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << kHttpStatusOk << " " << StatusTextForCode(kHttpStatusOk)
      << "\r\nContent-Type: " << content_type
      << "\r\nContent-Length: " << file_size
      << "\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n";
  const std::string h = hdr.str();
  if (!SendAllFd(client_fd, reinterpret_cast<const uint8_t*>(h.data()),
                 h.size(), kDefaultSocketSendTimeoutMs, stop)) {
    return true;  // Response headers were already committed to the socket.
  }
  if (file_size == 0u) return true;

  std::vector<uint8_t> chunk(
      std::min<size_t>(kFileStreamChunkBytes, static_cast<size_t>(file_size)));
  uint64_t remaining = file_size;
  while (remaining > 0u) {
    if (stop && stop->load(std::memory_order_acquire)) break;
    const size_t want =
        static_cast<size_t>(std::min<uint64_t>(chunk.size(), remaining));
    const ssize_t n = ::read(ffd, chunk.data(), want);
    if (n < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if (n == 0) break;
    if (!SendAllFd(client_fd, chunk.data(), static_cast<size_t>(n),
                   kDefaultSocketSendTimeoutMs, stop)) {
      break;
    }
    remaining -= static_cast<uint64_t>(n);
  }
  return true;
}

bool HeaderHasTokenCaseInsensitive(std::string_view header_value,
                                   std::string_view expected_lower) {
  size_t pos = 0;
  while (pos < header_value.size()) {
    const size_t comma = header_value.find(',', pos);
    const std::string_view part =
        (comma == std::string_view::npos)
            ? header_value.substr(pos)
            : header_value.substr(pos, comma - pos);
    if (ToLowerAscii(TrimAscii(part)) == expected_lower) return true;
    if (comma == std::string_view::npos) break;
    pos = comma + 1u;
  }
  return false;
}

enum class HttpFramingStatus : uint8_t {
  kOk = 0,
  kBadRequest = 1,
  kPayloadTooLarge = 2,
  kNotImplemented = 3,
};

struct HttpFramingResult {
  HttpFramingStatus status{HttpFramingStatus::kOk};
  size_t content_length{0};
  std::string error;
};

// Extracts the POST route path (without query string) from an HTTP header block
// for route-specific upload body caps.
std::string_view ExtractPostPathFromHeaderBlock(
    std::string_view hdr_block) noexcept {
  const size_t first_crlf = hdr_block.find("\r\n");
  if (first_crlf == std::string_view::npos) return {};
  const std::string_view line = hdr_block.substr(0, first_crlf);
  const size_t sp1 = line.find(' ');
  if (sp1 == std::string_view::npos) return {};
  if (line.substr(0, sp1) != "POST") return {};
  size_t target_start = sp1 + 1u;
  while (target_start < line.size() && line[target_start] == ' ') {
    ++target_start;
  }
  const size_t sp2 = line.find(' ', target_start);
  const std::string_view raw_target =
      (sp2 == std::string_view::npos)
          ? line.substr(target_start)
          : line.substr(target_start, sp2 - target_start);
  const size_t qpos = raw_target.find('?');
  return (qpos == std::string_view::npos) ? raw_target
                                          : raw_target.substr(0, qpos);
}

// Returns the maximum permitted request body size for the given HTTP header
// block: only `/api/models/upload` (256 MiB) and `/api/field/mesh/upload`
// (128 MiB) may exceed `kMaxHttpBodyBytes` (2 MiB).
size_t MaxHttpBodyBytesForHeaderBlock(std::string_view hdr_block) noexcept {
  const std::string_view post_path = ExtractPostPathFromHeaderBlock(hdr_block);
  if (post_path == kModelUploadRoutePath) return kMaxModelUploadBytes;
  if (post_path == kFieldMeshUploadRoutePath) return kMaxFieldMeshUploadBytes;
  return kMaxHttpBodyBytes;
}

// Strict single-source-of-truth HTTP/1.1 request framing validator shared by
// AcceptLoop and HandleHttpClientImpl. Rejects Transfer-Encoding (501),
// duplicate/negative/non-decimal/trailing-garbage Content-Length (400), and
// Content-Length > max_body_bytes (413).
HttpFramingResult ParseHttpFraming(std::string_view hdr_block,
                                   size_t max_body_bytes = kMaxHttpBodyBytes) {
  HttpFramingResult res;
  const size_t first_crlf = hdr_block.find("\r\n");
  if (first_crlf == std::string_view::npos) {
    res.status = HttpFramingStatus::kBadRequest;
    res.error = "malformed HTTP request line";
    return res;
  }

  bool saw_content_length = false;
  bool saw_host = false;
  bool saw_origin = false;
  size_t pos = first_crlf + 2;
  while (pos < hdr_block.size()) {
    const size_t next_crlf = hdr_block.find("\r\n", pos);
    const std::string_view line =
        (next_crlf == std::string_view::npos)
            ? hdr_block.substr(pos)
            : hdr_block.substr(pos, next_crlf - pos);
    if (line.empty()) break;

    const size_t colon = line.find(':');
    if (colon == std::string_view::npos || colon == 0) {
      res.status = HttpFramingStatus::kBadRequest;
      res.error = "malformed HTTP header";
      return res;
    }
    const std::string_view raw_name = line.substr(0, colon);
    for (unsigned char c : raw_name) {
      if (c <= 0x20u || c == 0x7Fu) {
        res.status = HttpFramingStatus::kBadRequest;
        res.error = "invalid whitespace or control character in HTTP header name";
        return res;
      }
    }
    const std::string name = ToLowerAscii(raw_name);
    std::string_view val = line.substr(colon + 1);
    if (val.find('\r') != std::string_view::npos ||
        val.find('\n') != std::string_view::npos) {
      res.status = HttpFramingStatus::kBadRequest;
      res.error = "malformed HTTP header value";
      return res;
    }
    size_t vb = 0;
    while (vb < val.size() && (val[vb] == ' ' || val[vb] == '\t')) ++vb;
    size_t ve = val.size();
    while (ve > vb && (val[ve - 1] == ' ' || val[ve - 1] == '\t')) --ve;
    val = val.substr(vb, ve - vb);

    if (name == "transfer-encoding") {
      res.status = HttpFramingStatus::kNotImplemented;
      res.error = "Transfer-Encoding is not supported";
      return res;
    }
    if (name == "host") {
      if (saw_host) {
        res.status = HttpFramingStatus::kBadRequest;
        res.error = "duplicate Host header";
        return res;
      }
      saw_host = true;
    }
    if (name == "origin") {
      if (saw_origin) {
        res.status = HttpFramingStatus::kBadRequest;
        res.error = "duplicate Origin header";
        return res;
      }
      saw_origin = true;
    }
    if (name == "content-length") {
      if (saw_content_length) {
        res.status = HttpFramingStatus::kBadRequest;
        res.error = "duplicate Content-Length header";
        return res;
      }
      if (val.empty()) {
        res.status = HttpFramingStatus::kBadRequest;
        res.error = "empty Content-Length header";
        return res;
      }
      uint64_t parsed = 0;
      bool overflow = false;
      for (char ch : val) {
        if (ch < '0' || ch > '9') {
          res.status = HttpFramingStatus::kBadRequest;
          res.error = "invalid Content-Length header";
          return res;
        }
        if (!overflow) {
          const uint64_t digit = static_cast<uint64_t>(ch - '0');
          if (parsed > (max_body_bytes - digit) / 10u) {
            overflow = true;
          } else {
            parsed = parsed * 10u + digit;
          }
        }
      }
      if (overflow || parsed > max_body_bytes) {
        res.status = HttpFramingStatus::kPayloadTooLarge;
        res.error = "Content-Length exceeds maximum request body size";
        return res;
      }
      saw_content_length = true;
      res.content_length = static_cast<size_t>(parsed);
    }

    if (next_crlf == std::string_view::npos) break;
    pos = next_crlf + 2;
  }
  return res;
}

struct Nt4PatchUpdate {
  std::optional<bool> enabled;
  std::optional<std::string> server_host;
  std::optional<uint16_t> server_port;
  std::optional<int> team_number;
  std::optional<std::string> table_prefix;
  std::optional<bool> publish_detections_json;
  std::optional<bool> use_imu_prior;
  std::optional<std::string> gyro_rotation2d_topic;
};

bool IsValidNt4TablePrefix(std::string_view prefix) noexcept {
  if (prefix.size() < 2 || prefix.front() != '/' || prefix.back() == '/') {
    return false;
  }
  if (prefix.find("//") != std::string_view::npos) return false;
  for (unsigned char c : prefix) {
    if (c <= 0x20u || c == 0x7Fu) return false;
  }
  return true;
}

bool IsValidNt4ServerHost(std::string_view host) noexcept {
  for (unsigned char c : host) {
    if (c <= 0x20u || c == 0x7Fu) return false;
  }
  return true;
}

std::string MimeTypeForPath(const std::filesystem::path& p) {
  const auto ext = p.extension().string();
  if (ext == ".html") return "text/html; charset=utf-8";
  if (ext == ".js" || ext == ".mjs") return "application/javascript; charset=utf-8";
  if (ext == ".css") return "text/css; charset=utf-8";
  if (ext == ".svg") return "image/svg+xml";
  if (ext == ".json") return "application/json; charset=utf-8";
  if (ext == ".png") return "image/png";
  if (ext == ".webp") return "image/webp";
  if (ext == ".jpg" || ext == ".jpeg") return "image/jpeg";
  if (ext == ".bmp") return "image/bmp";
  if (ext == ".ico") return "image/x-icon";
  return "application/octet-stream";
}

std::string ExtractHeader(std::string_view req, std::string_view name) {
  return ExtractHttpHeader(req, name);
}

std::string DistortionModelToString(gpu_apriltags::DistortionModel dm) {
  switch (dm) {
    case gpu_apriltags::DistortionModel::None:
      return "pinhole";
    case gpu_apriltags::DistortionModel::BrownConrady:
      return "brown_conrady";
    case gpu_apriltags::DistortionModel::KannalaBrandt:
      return "kannala_brandt";
  }
  return "brown_conrady";
}

bool TryParseDistortionModel(std::string_view s,
                             gpu_apriltags::DistortionModel* out) noexcept {
  if (!out) return false;
  if (s == "pinhole" || s == "none" || s == "None") {
    *out = gpu_apriltags::DistortionModel::None;
    return true;
  }
  if (s == "brown_conrady" || s == "BrownConrady" || s == "opencv" ||
      s == "plumb_bob" || s == "radtan" || s == "rational_polynomial") {
    *out = gpu_apriltags::DistortionModel::BrownConrady;
    return true;
  }
  if (s == "kannala_brandt" || s == "KannalaBrandt" || s == "fisheye" ||
      s == "equidistant") {
    *out = gpu_apriltags::DistortionModel::KannalaBrandt;
    return true;
  }
  return false;
}

bool IsPinnedSingleCameraMode(const ServerConfig& config) noexcept {
  return !config.camera_device.empty() && config.camera_device != "synthetic";
}

// Selects at most one OS CaptureDevice matching `--camera <selector>`.
// Checks resolved canonical key and exact hardware identity (id, stable_key,
// usb_port) before localized display name so duplicate-named USB cameras remain
// unambiguously addressable by uniqueID or USB port.
std::optional<CaptureDevice> SelectPinnedCaptureDevice(
    const std::vector<CaptureDevice>& devices,
    std::string_view selector,
    std::string_view resolved_key = {}) {
  if (!resolved_key.empty()) {
    for (const auto& dev : devices) {
      if (dev.stable_key == resolved_key || dev.id == resolved_key) {
        return dev;
      }
    }
  }
  if (selector.empty()) return std::nullopt;
  for (const auto& dev : devices) {
    if (dev.id == selector || dev.stable_key == selector ||
        (!dev.usb_port.empty() && dev.usb_port == selector)) {
      return dev;
    }
  }
  for (const auto& dev : devices) {
    if (!dev.name.empty() && dev.name == selector) {
      return dev;
    }
  }
  return std::nullopt;
}

// Scans `fields_dir`, ranks `.glb` candidates against `layout.name` and
// `layout_path`, and returns the first candidate that passes full
// `vision::LoadGlbFromFile` validation. Must be called strictly off-lock.
bool SelectBestDefaultFieldMesh(const std::filesystem::path& fields_dir,
                                const FieldLayout& layout,
                                std::string_view layout_path,
                                std::string* mesh_name_out,
                                std::filesystem::path* resolved_path_out) {
  if (mesh_name_out) mesh_name_out->clear();
  if (resolved_path_out) resolved_path_out->clear();

  const std::vector<FieldMeshEntry> ranked = RankFieldMeshesForLayout(
      ListFieldMeshesInDirectory(fields_dir), layout.name, layout_path);
  if (ranked.empty()) return false;

  vision::GlbLoadOptions load_opts;
  load_opts.align_layout =
      (layout.length_m > 0.0 && layout.width_m > 0.0) ? &layout : nullptr;

  for (const auto& entry : ranked) {
    std::filesystem::path resolved;
    std::string err;
    if (!ResolveFieldMeshPath(fields_dir, entry.name, &resolved, &err)) {
      std::fprintf(stderr,
                   "WARNING: Skipping default 3D field mesh '%s': %s\n",
                   entry.name.c_str(),
                   err.empty() ? "failed resolving path" : err.c_str());
      continue;
    }
    vision::FieldSceneMesh probe;
    if (!vision::LoadGlbFromFile(resolved, load_opts, &probe, &err)) {
      std::fprintf(stderr,
                   "WARNING: Skipping invalid 3D field mesh '%s': %s\n",
                   entry.name.c_str(),
                   err.empty() ? "failed parsing .glb" : err.c_str());
      continue;
    }
    if (mesh_name_out) *mesh_name_out = entry.name;
    if (resolved_path_out) *resolved_path_out = std::move(resolved);
    return true;
  }
  return false;
}

// Returns a contiguous Gray8 pixel view for `frame`, converting YUYV/RGB/BGR/BGRA
// via Frame::AsGray8 into `scratch` only when the source is not already kGray8.
std::span<const uint8_t> ExtractGray8Span(const Frame& frame,
                                          std::vector<uint8_t>& scratch,
                                          uint32_t* stride_bytes_out) {
  if (!frame.holds_image()) return {};
  if (frame.format() == PixelFormat::kGray8) {
    if (stride_bytes_out) *stride_bytes_out = frame.stride();
    return std::span<const uint8_t>(frame.data(), frame.size());
  }
  const uint8_t* gray = frame.AsGray8(scratch);
  if (!gray) return {};
  if (stride_bytes_out) *stride_bytes_out = frame.width();
  return std::span<const uint8_t>(gray, scratch.size());
}

std::string EffectiveCaptureDeviceHardwareId(const CaptureDevice& dev,
                                             std::string_view stable_key) {
  if (!dev.hardware_id.empty()) return dev.hardware_id;
  if (!dev.id.empty()) {
    if (std::string from_id =
            vision::ExtractMacOsUsbVidPidFromUniqueId(dev.id);
        !from_id.empty()) {
      return from_id;
    }
  }
  return vision::ExtractMacOsUsbVidPidFromUniqueId(stable_key);
}

// Upgrades Gray8 capture requests to BGRA8 for live color-capable cameras and
// SyntheticCameraSource (demo/sim) when any enabled pipeline stage requires
// color pixels (e.g. ml_object, ml_depth, color) so AprilTag and ML stages
// share a single synchronized exposure (and demo/sim cameras render full-res
// lit color Metal PBR 3D fields).
PixelFormat EffectiveCaptureFormatForSource(
    const CameraConfigEntry& cfg,
    const CameraSource* src = nullptr) noexcept {
  if (src != nullptr &&
      dynamic_cast<const RecordedCameraSource*>(src) != nullptr) {
    return cfg.requested_mode.format;
  }
  if (cfg.requested_mode.format == PixelFormat::kGray8 &&
      vision::PipelineNeedsColorFrames(cfg.pipeline_stages)) {
    return PixelFormat::kBgra8;
  }
  return cfg.requested_mode.format;
}

CameraMode EffectiveCaptureModeForSource(
    const CameraConfigEntry& cfg,
    const CameraSource* src = nullptr) noexcept {
  CameraMode mode = cfg.requested_mode;
  mode.format = EffectiveCaptureFormatForSource(cfg, src);
  return mode;
}

bool HasEnabledDepthStage(
    const std::vector<PipelineStageSpec>& specs) noexcept {
  for (const auto& s : specs) {
    if (s.enabled && s.kind == "ml_depth") return true;
  }
  return false;
}

bool ParseStrictIntInRange(const nlohmann::json& j, std::string_view field,
                           int min_val, int max_val, int* out,
                           std::string* error) {
  const auto& val = j[std::string(field)];
  if (!val.is_number()) {
    if (error) *error = std::string(field) + " must be an integer";
    return false;
  }
  int64_t iv = 0;
  // Check is_number_unsigned() BEFORE is_number_integer() because nlohmann::json
  // returns true from is_number_integer() for both signed and unsigned values.
  if (val.is_number_unsigned()) {
    const uint64_t uv = val.get<uint64_t>();
    if (max_val < 0 || uv > static_cast<uint64_t>(max_val)) {
      if (error) {
        *error = std::string(field) + " must be between " +
                 std::to_string(min_val) + " and " + std::to_string(max_val);
      }
      return false;
    }
    iv = static_cast<int64_t>(uv);
  } else if (val.is_number_integer()) {
    iv = val.get<int64_t>();
  } else {
    const double dv = val.get<double>();
    if (!std::isfinite(dv) || std::floor(dv) != dv) {
      if (error) *error = std::string(field) + " must be a finite integer";
      return false;
    }
    if (dv < static_cast<double>(min_val) ||
        dv > static_cast<double>(max_val)) {
      if (error) {
        *error = std::string(field) + " must be between " +
                 std::to_string(min_val) + " and " + std::to_string(max_val);
      }
      return false;
    }
    iv = static_cast<int64_t>(dv);
  }
  if (iv < min_val || iv > max_val) {
    if (error) {
      *error = std::string(field) + " must be between " +
               std::to_string(min_val) + " and " + std::to_string(max_val);
    }
    return false;
  }
  *out = static_cast<int>(iv);
  return true;
}

bool ParseStrictDoubleInRange(const nlohmann::json& j, std::string_view field,
                              double min_val, double max_val, double* out,
                              std::string* error) {
  const auto& val = j[std::string(field)];
  if (!val.is_number()) {
    if (error) *error = std::string(field) + " must be a finite number";
    return false;
  }
  const double dv = val.get<double>();
  if (!std::isfinite(dv)) {
    if (error) *error = std::string(field) + " must be finite";
    return false;
  }
  if (dv < min_val || dv > max_val) {
    if (error) {
      std::ostringstream oss;
      oss << field << " must be between " << min_val << " and " << max_val;
      *error = oss.str();
    }
    return false;
  }
  *out = dv;
  return true;
}

bool ParseCalibrationStartOptions(const nlohmann::json& j,
                                  const std::string& camera_key,
                                  CalibrationSessionOptions* out,
                                  std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "Calibration start body must be a JSON object";
    return false;
  }
  CalibrationSessionOptions opts;
  opts.camera_key = camera_key;

  if (j.contains("board_type")) {
    if (!j["board_type"].is_string()) {
      if (error) *error = "board_type must be a string";
      return false;
    }
    const auto bt = j["board_type"].get<std::string>();
    if (bt != "aprilgrid" && bt != "checkerboard" && bt != "charuco" &&
        bt != "asymmetric_circles" && bt != "single_tag") {
      if (error) {
        *error =
            "Unsupported board_type '" + bt +
            "'; expected 'aprilgrid', 'checkerboard', 'charuco', "
            "'asymmetric_circles', or 'single_tag'";
      }
      return false;
    }
    opts.board_type = bt;
  }

  if (opts.board_type == "checkerboard") {
    opts.cols = vision::kDefaultCheckerboardCols;
    opts.rows = vision::kDefaultCheckerboardRows;
    opts.square_size_m = vision::kDefaultCheckerboardSquareSizeM;
    if (j.contains("cols") &&
        !ParseStrictIntInRange(j, "cols", vision::kMinCheckerboardDim,
                               vision::kMaxCheckerboardDim, &opts.cols,
                               error)) {
      return false;
    }
    if (j.contains("rows") &&
        !ParseStrictIntInRange(j, "rows", vision::kMinCheckerboardDim,
                               vision::kMaxCheckerboardDim, &opts.rows,
                               error)) {
      return false;
    }
    if (j.contains("square_size_m")) {
      if (!ParseStrictDoubleInRange(j, "square_size_m",
                                    vision::kMinCheckerboardSquareSizeM,
                                    vision::kMaxCheckerboardSquareSizeM,
                                    &opts.square_size_m, error)) {
        return false;
      }
    } else if (j.contains("tag_size_m")) {
      if (!ParseStrictDoubleInRange(j, "tag_size_m",
                                    vision::kMinCheckerboardSquareSizeM,
                                    vision::kMaxCheckerboardSquareSizeM,
                                    &opts.square_size_m, error)) {
        return false;
      }
    }
  } else if (opts.board_type == "charuco") {
    opts.cols = vision::kDefaultCharucoSquaresX;
    opts.rows = vision::kDefaultCharucoSquaresY;
    opts.square_size_m = vision::kDefaultCharucoSquareSizeM;
    opts.marker_size_m = vision::kDefaultCharucoMarkerSizeM;
    opts.aruco_dictionary = std::string(
        vision::ArucoDictionaryIdToString(vision::ArucoDictionaryId::k5x5_100));
    opts.legacy_pattern = false;

    if (j.contains("cols") &&
        !ParseStrictIntInRange(j, "cols", vision::kMinCharucoSquares,
                               vision::kMaxCharucoSquares, &opts.cols, error)) {
      return false;
    }
    if (j.contains("rows") &&
        !ParseStrictIntInRange(j, "rows", vision::kMinCharucoSquares,
                               vision::kMaxCharucoSquares, &opts.rows, error)) {
      return false;
    }
    if (j.contains("square_size_m")) {
      if (!ParseStrictDoubleInRange(j, "square_size_m",
                                    vision::kMinCharucoSquareSizeM,
                                    vision::kMaxCharucoSquareSizeM,
                                    &opts.square_size_m, error)) {
        return false;
      }
    }
    if (j.contains("marker_size_m")) {
      const auto& val = j["marker_size_m"];
      if (!val.is_number()) {
        if (error) *error = "marker_size_m must be a finite number";
        return false;
      }
      const double mv = val.get<double>();
      const double max_marker_m =
          opts.square_size_m * vision::kMaxCharucoMarkerToSquareRatio;
      if (!std::isfinite(mv) || mv <= 0.0 || mv > max_marker_m) {
        if (error) {
          std::ostringstream oss;
          oss << "marker_size_m must be in (0, " << max_marker_m << "]";
          *error = oss.str();
        }
        return false;
      }
      opts.marker_size_m = mv;
    } else {
      opts.marker_size_m =
          (opts.square_size_m == vision::kDefaultCharucoSquareSizeM)
              ? vision::kDefaultCharucoMarkerSizeM
              : (opts.square_size_m * vision::kDefaultCharucoMarkerToSquareRatio);
    }

    vision::ArucoDictionaryId dict_id = vision::ArucoDictionaryId::k5x5_100;
    if (j.contains("aruco_dictionary")) {
      if (!j["aruco_dictionary"].is_string()) {
        if (error) *error = "aruco_dictionary must be a string";
        return false;
      }
      const auto parsed =
          vision::ParseArucoDictionaryId(j["aruco_dictionary"].get<std::string>());
      if (!parsed.has_value()) {
        if (error) {
          *error = "Unsupported aruco_dictionary '" +
                   j["aruco_dictionary"].get<std::string>() +
                   "'; expected '4x4_50', '5x5_100', '6x6_250', or "
                   "'apriltag_36h11'";
        }
        return false;
      }
      dict_id = *parsed;
      opts.aruco_dictionary =
          std::string(vision::ArucoDictionaryIdToString(dict_id));
    }
    if (j.contains("legacy_pattern")) {
      if (!j["legacy_pattern"].is_boolean()) {
        if (error) *error = "legacy_pattern must be a boolean";
        return false;
      }
      opts.legacy_pattern = j["legacy_pattern"].get<bool>();
    }

    vision::CharucoBoardConfig cb_cfg;
    cb_cfg.squares_x = opts.cols;
    cb_cfg.squares_y = opts.rows;
    cb_cfg.square_size_m = opts.square_size_m;
    cb_cfg.marker_size_m = opts.marker_size_m;
    cb_cfg.dictionary = dict_id;
    cb_cfg.legacy_pattern = opts.legacy_pattern;
    if (!vision::ValidateCharucoBoardConfig(cb_cfg, error)) {
      return false;
    }
  } else if (opts.board_type == "asymmetric_circles") {
    opts.cols = vision::kDefaultCirclesGridCols;
    opts.rows = vision::kDefaultCirclesGridRows;
    opts.spacing_m = vision::kDefaultCirclesGridSpacingM;
    opts.circle_diameter_m = vision::kDefaultCirclesGridDiameterM;

    if (j.contains("cols") &&
        !ParseStrictIntInRange(j, "cols", vision::kMinCirclesGridCols,
                               vision::kMaxCirclesGridCols, &opts.cols,
                               error)) {
      return false;
    }
    if (j.contains("rows") &&
        !ParseStrictIntInRange(j, "rows", vision::kMinCirclesGridRows,
                               vision::kMaxCirclesGridRows, &opts.rows,
                               error)) {
      return false;
    }
    if (j.contains("spacing_m")) {
      if (!ParseStrictDoubleInRange(j, "spacing_m",
                                    vision::kMinCirclesGridSpacingM,
                                    vision::kMaxCirclesGridSpacingM,
                                    &opts.spacing_m, error)) {
        return false;
      }
    }
    if (j.contains("circle_diameter_m")) {
      const double min_diam_m =
          opts.spacing_m * vision::kMinCirclesGridDiameterRatio;
      const double max_diam_m =
          opts.spacing_m * vision::kMaxCirclesGridDiameterRatio;
      if (!ParseStrictDoubleInRange(j, "circle_diameter_m", min_diam_m,
                                    max_diam_m, &opts.circle_diameter_m,
                                    error)) {
        return false;
      }
    } else {
      opts.circle_diameter_m =
          (opts.spacing_m == vision::kDefaultCirclesGridSpacingM)
              ? vision::kDefaultCirclesGridDiameterM
              : (opts.spacing_m * kDefaultCirclesDiameterRatio);
    }

    vision::CirclesGridConfig cg_cfg;
    cg_cfg.cols = opts.cols;
    cg_cfg.rows = opts.rows;
    cg_cfg.spacing_m = opts.spacing_m;
    if (!vision::IsValidCirclesGridConfig(cg_cfg, error)) {
      return false;
    }
  } else if (opts.board_type == "single_tag") {
    opts.cols = 1;
    opts.rows = 1;
    opts.tag_spacing_ratio = 0.0;
    if (j.contains("cols") &&
        !ParseStrictIntInRange(j, "cols", 1, 1, &opts.cols, error)) {
      return false;
    }
    if (j.contains("rows") &&
        !ParseStrictIntInRange(j, "rows", 1, 1, &opts.rows, error)) {
      return false;
    }
    if (j.contains("tag_size_m") &&
        !ParseStrictDoubleInRange(j, "tag_size_m", kMinCalTagSizeM,
                                  kMaxCalTagSizeM, &opts.tag_size_m, error)) {
      return false;
    }
    if (j.contains("tag_spacing_ratio") &&
        !ParseStrictDoubleInRange(j, "tag_spacing_ratio", 0.0,
                                  vision::kMaxAprilGridSpacingRatio,
                                  &opts.tag_spacing_ratio, error)) {
      return false;
    }
    if (j.contains("first_tag_id")) {
      int fid = 0;
      if (!ParseStrictIntInRange(j, "first_tag_id", kMinCalFirstTagId,
                                 kMaxCalFirstTagId, &fid, error)) {
        return false;
      }
      opts.first_tag_id = static_cast<int32_t>(fid);
    }
  } else {
    if (j.contains("cols") &&
        !ParseStrictIntInRange(j, "cols", kMinCalBoardDim, kMaxCalBoardDim,
                               &opts.cols, error)) {
      return false;
    }
    if (j.contains("rows") &&
        !ParseStrictIntInRange(j, "rows", kMinCalBoardDim, kMaxCalBoardDim,
                               &opts.rows, error)) {
      return false;
    }
    if (j.contains("tag_size_m") &&
        !ParseStrictDoubleInRange(j, "tag_size_m", kMinCalTagSizeM,
                                  kMaxCalTagSizeM, &opts.tag_size_m, error)) {
      return false;
    }
    if (j.contains("tag_spacing_ratio") &&
        !ParseStrictDoubleInRange(j, "tag_spacing_ratio",
                                  vision::kMinAprilGridSpacingRatio,
                                  vision::kMaxAprilGridSpacingRatio,
                                  &opts.tag_spacing_ratio, error)) {
      return false;
    }
    if (j.contains("first_tag_id")) {
      int fid = 0;
      if (!ParseStrictIntInRange(j, "first_tag_id", kMinCalFirstTagId,
                                 kMaxCalFirstTagId, &fid, error)) {
        return false;
      }
      opts.first_tag_id = static_cast<int32_t>(fid);
    }
  }

  if (j.contains("distortion_model")) {
    if (!j["distortion_model"].is_string()) {
      if (error) *error = "distortion_model must be a string";
      return false;
    }
    if (!TryParseDistortionModel(j["distortion_model"].get<std::string>(),
                                 &opts.distortion_model)) {
      if (error) {
        *error = "Unsupported distortion_model '" +
                 j["distortion_model"].get<std::string>() + "'";
      }
      return false;
    }
  }
  if (j.contains("min_samples")) {
    int ms = 0;
    if (!ParseStrictIntInRange(j, "min_samples",
                               static_cast<int>(kMinCalSamples),
                               static_cast<int>(kMaxCalSamples), &ms, error)) {
      return false;
    }
    opts.min_samples = static_cast<uint32_t>(ms);
  }

  *out = std::move(opts);
  return true;
}

gpu_apriltags::CameraModel DefaultCameraModelForSize(uint32_t w, uint32_t h) {
  const double scale = static_cast<double>(w) / kFallbackRefWidthPx;
  return gpu_apriltags::CameraModel::make_brown_conrady(
      kFallbackFocalLengthAtRefPx * scale, kFallbackFocalLengthAtRefPx * scale,
      static_cast<double>(w) * 0.5, static_cast<double>(h) * 0.5,
      static_cast<int>(w), static_cast<int>(h), kFallbackDistK1,
      kFallbackDistK2, 0.0, 0.0);
}

// Computes the authoritative quality label consistent with core/persistence.cc
// (`IsPoorCalibrationQuality` and `QualityLabelFromReprojError`) so an on-disk
// calibration with Poor RMS (>= 0.80 px) or unknown RMS (< 0) can never report
// "Good" in snapshot or exported metadata while the camera is uncalibrated.
std::string EffectiveCalibrationQualityLabel(const CalibrationRecord& rec) {
  if (rec.quality_label == "Uncalibrated") {
    return "Uncalibrated";
  }
  if (IsPoorCalibrationQuality(rec)) {
    return "Poor";
  }
  if (!std::isfinite(rec.reproj_error_px) || rec.reproj_error_px < 0.0) {
    return "Unknown";
  }
  const double effective_rms_px =
      (std::isfinite(rec.held_out_reproj_error_px) &&
       rec.held_out_reproj_error_px >= 0.0)
          ? std::max(rec.reproj_error_px, rec.held_out_reproj_error_px)
          : rec.reproj_error_px;
  const std::string rms_label = QualityLabelFromReprojError(effective_rms_px);
  if (rms_label == "Poor") return "Poor";
  if (rms_label == "Fair" || rec.quality_label == "Fair") return "Fair";
  if (rec.quality_label == "Unknown") return "Unknown";
  return "Good";
}

nlohmann::json CalibrationEntryForFrontend(const CalibrationRecord& rec) {
  return {
      {"width", rec.camera_model.width},
      {"height", rec.camera_model.height},
      {"distortion_model",
       DistortionModelToString(rec.camera_model.distortion_model)},
      {"fx", rec.camera_model.fx},
      {"fy", rec.camera_model.fy},
      {"cx", rec.camera_model.cx},
      {"cy", rec.camera_model.cy},
      {"reproj_error_px", rec.reproj_error_px},
      {"held_out_reproj_error_px", rec.held_out_reproj_error_px},
      {"max_corner_uncertainty_px", rec.max_corner_uncertainty_px},
      {"fx_uncertainty_px", rec.fx_uncertainty_px},
      {"fy_uncertainty_px", rec.fy_uncertainty_px},
      {"cx_uncertainty_px", rec.cx_uncertainty_px},
      {"cy_uncertainty_px", rec.cy_uncertainty_px},
      {"quality_label", EffectiveCalibrationQualityLabel(rec)},
      {"timestamp_iso", rec.timestamp_iso},
      {"imported", rec.imported},
  };
}

nlohmann::json ExtrinsicsForFrontend(const CameraExtrinsics& ext) {
  return {
      {"x_m", ext.x_m},
      {"y_m", ext.y_m},
      {"z_m", ext.z_m},
      {"roll_rad", ext.roll_rad},
      {"pitch_rad", ext.pitch_rad},
      {"yaw_rad", ext.yaw_rad},
      {"roll_deg", ext.roll_rad * vision::kRadToDeg},
      {"pitch_deg", ext.pitch_rad * vision::kRadToDeg},
      {"yaw_deg", ext.yaw_rad * vision::kRadToDeg},
  };
}

nlohmann::json CalibrationSessionForFrontend(const CalibrationSession& sess) {
  // Read the entire calibration session via a single atomic StatusJson() call
  // so concurrent lock-free CalibrationSession::Solve() commits never race
  // against multiple unsynchronized const-reference getters.
  const nlohmann::json st = sess.StatusJson();

  nlohmann::json out = {
      {"active", st.value("active", false)},
      {"resolution_key", st.value("resolution_key", std::string())},
      {"samples_captured", st.value("samples_captured", 0u)},
      {"min_samples", st.value("min_samples", vision::kDefaultMinCalibrationSamples)},
      {"coverage_grid", st.value("coverage_grid", nlohmann::json::array())},
      {"scale_buckets",
       st.value("scale_buckets",
                nlohmann::json{{"near", 0u}, {"mid", 0u}, {"far", 0u}})},
      {"skew_diversity_ok", st.value("skew_diversity_ok", false)},
      {"ready_to_solve", st.value("ready_to_solve", false)},
      {"guidance", st.value("guidance", std::string())},
      {"last_reproj_error_px", st.contains("last_reproj_error_px")
                                   ? st["last_reproj_error_px"]
                                   : nlohmann::json(nullptr)},
      {"last_quality_label", st.contains("last_quality_label")
                                 ? st["last_quality_label"]
                                 : nlohmann::json(nullptr)},
      {"error",
       st.contains("error") ? st["error"] : nlohmann::json(nullptr)},
      {"board_spec", st.value("board_spec", nlohmann::json::object())},
      {"distortion_model", st.value("distortion_model", std::string("brown_conrady"))},
      {"samples", st.value("samples", nlohmann::json::array())},
      {"live_board_detected", st.value("live_board_detected", false)},
      {"live_matched_tags", st.value("live_matched_tags", 0u)},
      {"live_matched_corners", st.value("live_matched_corners", 0u)},
      {"live_preview_corners",
       st.value("live_preview_corners", nlohmann::json::array())},
      {"live_preview_corner_ids",
       st.value("live_preview_corner_ids", nlohmann::json::array())},
  };
  if (st.contains("last_result") && st["last_result"].is_object()) {
    const auto& lr = st["last_result"];
    if (lr.contains("applied_to_config")) {
      out["applied_to_config"] = lr["applied_to_config"];
    }
    if (lr.contains("apply_rejected_reason")) {
      out["apply_rejected_reason"] = lr["apply_rejected_reason"];
    }
    if (lr.value("success", false)) {
      if (lr.contains("held_out_reproj_error_px")) {
        out["held_out_reproj_error_px"] = lr["held_out_reproj_error_px"];
      }
      if (lr.contains("max_corner_uncertainty_px")) {
        out["max_corner_uncertainty_px"] = lr["max_corner_uncertainty_px"];
      }
      if (lr.contains("fx_uncertainty_px")) {
        out["fx_uncertainty_px"] = lr["fx_uncertainty_px"];
      }
      if (lr.contains("fy_uncertainty_px")) {
        out["fy_uncertainty_px"] = lr["fy_uncertainty_px"];
      }
      if (lr.contains("cx_uncertainty_px")) {
        out["cx_uncertainty_px"] = lr["cx_uncertainty_px"];
      }
      if (lr.contains("cy_uncertainty_px")) {
        out["cy_uncertainty_px"] = lr["cy_uncertainty_px"];
      }
      if (lr.contains("per_view_errors_px") &&
          lr["per_view_errors_px"].is_array() &&
          !lr["per_view_errors_px"].empty()) {
        out["per_view_errors_px"] = lr["per_view_errors_px"];
      }
    }
  }
  return out;
}

// Synthesizes a realistic planar 5x4 calibration board projection in the next
// needed (row, col, scale, tilt) slot so guided calibration in --demo mode runs
// real Zhang + Huber-LM solving end-to-end.
CalibrationFrameSample GenerateDemoCalibrationSample(
    const gpu_apriltags::CameraModel& cam,
    const CalibrationSession& session,
    uint32_t step,
    int64_t now_ns) {
  constexpr uint32_t kGridDim =
      static_cast<uint32_t>(vision::kCalibrationCoverageGridDim);
  constexpr uint32_t kScaleBucketTarget = 3;
  constexpr double kDefaultDepthM = 1.45;
  constexpr double kNearDepthM = 0.85;
  constexpr double kFarDepthM = 2.15;
  constexpr double kDepthCycleM[kGridDim] = {0.90, 1.40, 2.05};
  constexpr double kGridUFrac[kGridDim] = {0.24, 0.50, 0.76};
  constexpr double kGridVFrac[kGridDim] = {0.25, 0.50, 0.75};
  constexpr double kTiltXBaseRad = 0.34;
  constexpr double kTiltXStepRad = 0.08;
  constexpr double kTiltYBaseRad = 0.30;
  constexpr double kTiltYStepRad = 0.07;
  constexpr double kTiltZAmpRad = 0.12;
  constexpr double kTiltZFreq = 1.1;
  constexpr int kCols = 5;
  constexpr int kRows = 4;
  constexpr double kStepM = 0.11;
  constexpr uint32_t kLcgSeedBase = 0x9E3779B9u;
  constexpr uint32_t kLcgStepHashMul = 2654435761u;
  constexpr uint32_t kLcgMul = 1664525u;
  constexpr uint32_t kLcgInc = 1013904223u;
  constexpr double kU16MaxDouble = 65535.0;
  constexpr double kNoiseSpanPx = 0.22;
  constexpr double kMinDepthM = 0.15;
  constexpr double kEdgeMarginPx = 8.0;

  CalibrationFrameSample sample;
  sample.timestamp_ns = now_ns;

  int target_r = static_cast<int>((step / kGridDim) % kGridDim);
  int target_c = static_cast<int>(step % kGridDim);
  const auto grid = session.coverage_grid();
  bool found_empty = false;
  for (int r = 0; r < vision::kCalibrationCoverageGridDim && !found_empty; ++r) {
    for (int c = 0; c < vision::kCalibrationCoverageGridDim && !found_empty;
         ++c) {
      if (grid[static_cast<size_t>(r)][static_cast<size_t>(c)] == 0) {
        target_r = r;
        target_c = c;
        found_empty = true;
      }
    }
  }

  double z_m = kDefaultDepthM;
  if (session.scale_near_count() < kScaleBucketTarget &&
      (step % kGridDim == 0)) {
    z_m = kNearDepthM;
  } else if (session.scale_far_count() < kScaleBucketTarget &&
             (step % kGridDim == 2)) {
    z_m = kFarDepthM;
  } else {
    z_m = kDepthCycleM[step % kGridDim];
  }

  const double u_frac = kGridUFrac[static_cast<size_t>(target_c)];
  const double v_frac = kGridVFrac[static_cast<size_t>(target_r)];
  const double cx_target = (u_frac * cam.width - cam.cx) * z_m / cam.fx;
  const double cy_target = (v_frac * cam.height - cam.cy) * z_m / cam.fy;

  const double tilt_x = ((step % 2 == 0) ? 1.0 : -1.0) *
                        (kTiltXBaseRad + kTiltXStepRad * (step % kGridDim));
  const double tilt_y =
      ((step % kGridDim == 1) ? -1.0 : 1.0) *
      (kTiltYBaseRad + kTiltYStepRad * ((step + 1) % kGridDim));
  const double tilt_z =
      kTiltZAmpRad * std::sin(static_cast<double>(step) * kTiltZFreq);

  const double cx = std::cos(tilt_x), sx = std::sin(tilt_x);
  const double cy = std::cos(tilt_y), sy = std::sin(tilt_y);
  const double cz = std::cos(tilt_z), sz = std::sin(tilt_z);
  const double r00 = cz * cy;
  const double r01 = cz * sy * sx - sz * cx;
  const double r10 = sz * cy;
  const double r11 = sz * sy * sx + cz * cx;
  const double r20 = -sy;
  const double r21 = cy * sx;

  uint32_t rng = kLcgSeedBase ^ (step * kLcgStepHashMul);
  auto next_noise_px = [&]() -> double {
    rng = rng * kLcgMul + kLcgInc;
    const double u01 = static_cast<double>((rng >> 8) & 0xFFFFu) / kU16MaxDouble;
    return (u01 - 0.5) * kNoiseSpanPx;
  };

  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      const double ox = (c - (kCols - 1) * 0.5) * kStepM;
      const double oy = (r - (kRows - 1) * 0.5) * kStepM;
      const double X = r00 * ox + r01 * oy + cx_target;
      const double Y = r10 * ox + r11 * oy + cy_target;
      const double Z = r20 * ox + r21 * oy + z_m;
      if (Z <= kMinDepthM) continue;
      const auto proj = cam.project({X, Y, Z});
      if (!proj.valid) continue;
      const double u = proj.u + next_noise_px();
      const double v = proj.v + next_noise_px();
      if (u >= kEdgeMarginPx && u < cam.width - kEdgeMarginPx &&
          v >= kEdgeMarginPx && v < cam.height - kEdgeMarginPx) {
        sample.points.push_back(CalibrationPoint{ox, oy, u, v});
      }
    }
  }
  return sample;
}

bool IsValidOptionalNtTopic(std::string_view value) noexcept {
  if (value.empty()) return true;
  if (std::isspace(static_cast<unsigned char>(value.front())) != 0 ||
      std::isspace(static_cast<unsigned char>(value.back())) != 0) {
    return false;
  }
  for (const char ch : value) {
    if (std::iscntrl(static_cast<unsigned char>(ch)) != 0) {
      return false;
    }
  }
  return true;
}

nt4::NetworkTablesConfig Nt4ConfigFromSettings(const Nt4Settings& s) {
  nt4::NetworkTablesConfig c;
  c.enabled = s.enabled;
  c.server_host = s.server_host;
  c.server_port = s.server_port;
  c.team_number = s.team_number;
  c.client_name = s.client_name;
  c.table_prefix = s.table_prefix;
  c.reconnect_interval_ms = s.reconnect_interval_ms;
  c.rtt_sync_interval_ms = s.rtt_sync_interval_ms;
  c.publish_detections_json = s.publish_detections_json;
  c.use_imu_prior = s.use_imu_prior;
  c.gyro_rotation2d_topic = s.gyro_rotation2d_topic;
  return c;
}

Nt4Settings Nt4SettingsFromConfig(const nt4::NetworkTablesConfig& c) {
  Nt4Settings s;
  s.enabled = c.enabled;
  s.server_host = c.server_host;
  s.server_port = c.server_port;
  s.team_number = c.team_number;
  s.client_name = c.client_name;
  s.table_prefix = c.table_prefix;
  s.reconnect_interval_ms = c.reconnect_interval_ms;
  s.rtt_sync_interval_ms = c.rtt_sync_interval_ms;
  s.publish_detections_json = c.publish_detections_json;
  s.use_imu_prior = c.use_imu_prior;
  s.gyro_rotation2d_topic = c.gyro_rotation2d_topic;
  return s;
}

std::string FindBundledLayoutPath(std::string_view filename) {
  const std::filesystem::path rel_file(filename);
  std::vector<std::filesystem::path> candidates = {
      std::filesystem::path("core") / "data" / rel_file,
      std::filesystem::path("..") / "core" / "data" / rel_file,
  };
  if (const char* bwd = std::getenv("BUILD_WORKING_DIRECTORY"); bwd && *bwd) {
    candidates.emplace_back(std::filesystem::path(bwd) / "core" / "data" /
                            rel_file);
  }
  if (const char* bws = std::getenv("BUILD_WORKSPACE_DIRECTORY"); bws && *bws) {
    candidates.emplace_back(std::filesystem::path(bws) / "core" / "data" /
                            rel_file);
  }
  if (const char* srcdir = std::getenv("TEST_SRCDIR")) {
    candidates.emplace_back(std::filesystem::path(srcdir) / "_main" / "core" /
                            "data" / rel_file);
    candidates.emplace_back(std::filesystem::path(srcdir) / "core" / "data" /
                            rel_file);
  }
  if (const char* runfiles = std::getenv("RUNFILES_DIR")) {
    candidates.emplace_back(std::filesystem::path(runfiles) / "_main" / "core" /
                            "data" / rel_file);
  }
  std::error_code ec;
  for (const auto& p : candidates) {
    if (std::filesystem::is_regular_file(p, ec)) {
      return p.string();
    }
  }
  return "";
}

bool ParseCameraRoute(const std::string& path, std::string& decoded_key_out,
                      std::string& suffix_out) {
  constexpr std::string_view kPrefix = "/api/cameras/";
  if (path.rfind(kPrefix, 0) != 0) return false;
  const std::string rest = path.substr(kPrefix.size());
  if (rest.empty()) return false;
  const auto slash = rest.find('/');
  if (slash == std::string::npos) {
    decoded_key_out = UrlDecodePath(rest);
    suffix_out.clear();
    return !decoded_key_out.empty();
  }
  if (slash == 0) return false;
  decoded_key_out = UrlDecodePath(rest.substr(0, slash));
  suffix_out = rest.substr(slash);
  return !decoded_key_out.empty();
}

std::unordered_map<std::string, std::string> ParseQueryParams(
    std::string_view query) {
  std::unordered_map<std::string, std::string> params;
  size_t pos = 0;
  while (pos < query.size()) {
    const size_t amp = query.find('&', pos);
    const std::string_view pair =
        (amp == std::string_view::npos) ? query.substr(pos)
                                        : query.substr(pos, amp - pos);
    if (!pair.empty()) {
      const size_t eq = pair.find('=');
      if (eq == std::string_view::npos) {
        params[UrlDecodeQuery(pair)] = "";
      } else {
        params[UrlDecodeQuery(pair.substr(0, eq))] =
            UrlDecodeQuery(pair.substr(eq + 1));
      }
    }
    if (amp == std::string_view::npos) break;
    pos = amp + 1;
  }
  return params;
}

bool ValidateNt4PatchJson(const nlohmann::json& j, Nt4PatchUpdate* out,
                          std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "NT4 payload must be a JSON object";
    return false;
  }
  Nt4PatchUpdate u;
  if (j.contains("enabled")) {
    if (!j["enabled"].is_boolean()) {
      if (error) *error = "nt4.enabled must be boolean";
      return false;
    }
    u.enabled = j["enabled"].get<bool>();
  }
  if (j.contains("server_host")) {
    if (!j["server_host"].is_string()) {
      if (error) *error = "nt4.server_host must be a string";
      return false;
    }
    const auto host = j["server_host"].get<std::string>();
    if (!IsValidNt4ServerHost(host)) {
      if (error) {
        *error =
            "nt4.server_host must not contain whitespace or control characters";
      }
      return false;
    }
    u.server_host = host;
  }
  if (j.contains("server_port")) {
    int port_val = 0;
    if (!ParseStrictIntInRange(j, "server_port",
                               static_cast<int>(vision::kMinTcpPort),
                               static_cast<int>(vision::kMaxTcpPort), &port_val,
                               error)) {
      return false;
    }
    u.server_port = static_cast<uint16_t>(port_val);
  }
  if (j.contains("team_number")) {
    int team_val = 0;
    if (!ParseStrictIntInRange(j, "team_number", 0, kMaxFrcTeamNumber,
                               &team_val, error)) {
      return false;
    }
    u.team_number = team_val;
  }
  if (j.contains("table_prefix")) {
    if (!j["table_prefix"].is_string()) {
      if (error) *error = "nt4.table_prefix must be a string";
      return false;
    }
    const auto prefix = j["table_prefix"].get<std::string>();
    if (!IsValidNt4TablePrefix(prefix)) {
      if (error) {
        *error =
            "nt4.table_prefix must start with '/', not end with '/', and "
            "contain no '//' or whitespace";
      }
      return false;
    }
    u.table_prefix = prefix;
  }
  if (j.contains("publish_detections_json")) {
    if (!j["publish_detections_json"].is_boolean()) {
      if (error) *error = "nt4.publish_detections_json must be boolean";
      return false;
    }
    u.publish_detections_json = j["publish_detections_json"].get<bool>();
  }
  if (j.contains("use_imu_prior")) {
    if (!j["use_imu_prior"].is_boolean()) {
      if (error) *error = "nt4.use_imu_prior must be boolean";
      return false;
    }
    u.use_imu_prior = j["use_imu_prior"].get<bool>();
  }
  if (j.contains("gyro_rotation2d_topic")) {
    if (!j["gyro_rotation2d_topic"].is_string()) {
      if (error) *error = "nt4.gyro_rotation2d_topic must be a string";
      return false;
    }
    const auto topic = j["gyro_rotation2d_topic"].get<std::string>();
    if (!vision::IsValidNt4TopicPath(topic)) {
      if (error) {
        *error =
            "nt4.gyro_rotation2d_topic must be empty or a valid '/' topic path";
      }
      return false;
    }
    u.gyro_rotation2d_topic = topic;
  }
  *out = std::move(u);
  return true;
}

bool ParsePositiveUint32Strict(std::string_view s, uint32_t* out) {
  if (s.empty() || !out) return false;
  uint64_t val = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    val = val * 10ULL + static_cast<uint64_t>(c - '0');
    if (val > static_cast<uint64_t>(vision::kMaxImageDimensionPx)) return false;
  }
  if (val == 0) return false;
  *out = static_cast<uint32_t>(val);
  return true;
}

bool ParseUint64Strict(std::string_view s, uint64_t* out) {
  if (s.empty() || !out) return false;
  uint64_t val = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    const uint64_t digit = static_cast<uint64_t>(c - '0');
    if (val > (std::numeric_limits<uint64_t>::max() - digit) / 10ULL) {
      return false;
    }
    val = val * 10ULL + digit;
  }
  *out = val;
  return true;
}

double ComputeCameraFrameAgeMs(const CameraRunnerStats& rstats,
                               int64_t last_reopen_ns,
                               int64_t now_ns) noexcept {
  const bool has_fresh_capture = rstats.frames_captured > 0 &&
                                 rstats.last_frame_rx_ns > 0 &&
                                 rstats.last_frame_rx_ns >= last_reopen_ns;
  if (has_fresh_capture) {
    return (now_ns > rstats.last_frame_rx_ns)
               ? static_cast<double>(now_ns - rstats.last_frame_rx_ns) *
                     vision::kMsPerNs
               : 0.0;
  }
  const int64_t startup_ref_ns = std::max(rstats.started_ns, last_reopen_ns);
  if (startup_ref_ns > 0 && now_ns > startup_ref_ns) {
    return static_cast<double>(now_ns - startup_ref_ns) * vision::kMsPerNs;
  }
  return 0.0;
}

bool IsCameraStale(const CameraRunnerStats& rstats, int64_t last_reopen_ns,
                   int64_t now_ns) noexcept {
  const bool has_fresh_capture = rstats.frames_captured > 0 &&
                                 rstats.last_frame_rx_ns > 0 &&
                                 rstats.last_frame_rx_ns >= last_reopen_ns;
  if (has_fresh_capture) {
    return ComputeCameraFrameAgeMs(rstats, last_reopen_ns, now_ns) >
           vision::kStaleFrameThresholdMs;
  }
  const int64_t startup_ref_ns = std::max(rstats.started_ns, last_reopen_ns);
  return startup_ref_ns > 0 && now_ns > startup_ref_ns &&
         (now_ns - startup_ref_ns) > kStartupStaleGraceNs;
}

enum class WsControlFrameStatus : uint8_t {
  kIncomplete = 0,
  kValid = 1,
  kTooLarge = 2,
  kProtocolError = 3,
};

WsControlFrameStatus InspectInboundWsControlHeader(
    std::span<const uint8_t> buf, size_t max_payload_bytes) noexcept {
  if (buf.size() < kWsMinHeaderBytes) return WsControlFrameStatus::kIncomplete;
  const uint8_t b0 = buf[0];
  const uint8_t b1 = buf[1];
  if ((b0 & kWsRsvBitsMask) != 0) {
    return WsControlFrameStatus::kProtocolError;
  }
  const uint8_t opcode = b0 & kWsOpcodeMask;
  const bool fin = (b0 & kWsFinBit) != 0;
  // Server WS control endpoint only handles unfragmented frames; reject
  // continuation (0x0) and fragmented (!fin) frames cleanly as protocol error.
  if (!fin || opcode == 0x0u) {
    return WsControlFrameStatus::kProtocolError;
  }
  const bool valid_opcode = (opcode == 0x1u || opcode == 0x2u ||
                             opcode == 0x8u || opcode == 0x9u ||
                             opcode == 0xAu);
  if (!valid_opcode) {
    return WsControlFrameStatus::kProtocolError;
  }
  const bool is_control = (opcode & kWsControlOpcodeBit) != 0;
  const bool masked = (b1 & kWsMaskBit) != 0;
  uint64_t plen = b1 & kWsPayloadLenMask;
  size_t off = kWsMinHeaderBytes;
  if (plen == kWsLen16Marker) {
    if (buf.size() - off < sizeof(uint16_t)) {
      return WsControlFrameStatus::kIncomplete;
    }
    plen = (static_cast<uint64_t>(buf[off]) << 8u) | buf[off + 1];
    off += sizeof(uint16_t);
  } else if (plen == kWsLen64Marker) {
    if (buf.size() - off < sizeof(uint64_t)) {
      return WsControlFrameStatus::kIncomplete;
    }
    plen = 0;
    for (size_t i = 0; i < sizeof(uint64_t); ++i) {
      plen = (plen << 8u) | buf[off + i];
    }
    off += sizeof(uint64_t);
    if ((plen & kWsLen64MsbBit) != 0) {
      return WsControlFrameStatus::kProtocolError;
    }
  }
  if (is_control && (!fin || plen > kWsMaxControlFramePayloadBytes)) {
    return WsControlFrameStatus::kProtocolError;
  }
  if (plen > max_payload_bytes) {
    return WsControlFrameStatus::kTooLarge;
  }
  const size_t header_bytes = off + (masked ? kWsMaskKeyBytes : 0u);
  if (header_bytes > max_payload_bytes ||
      plen > max_payload_bytes - header_bytes) {
    return WsControlFrameStatus::kTooLarge;
  }
  if (buf.size() < header_bytes + static_cast<size_t>(plen)) {
    return WsControlFrameStatus::kIncomplete;
  }
  return WsControlFrameStatus::kValid;
}

void SendNonBlockingWsClose(int fd, uint16_t close_code) noexcept {
  if (fd < 0) return;
  const uint8_t payload[kWsCloseCodeBytes] = {
      static_cast<uint8_t>((close_code >> 8u) & 0xFFu),
      static_cast<uint8_t>(close_code & 0xFFu),
  };
  const auto frame = nt4::EncodeWsFrame(
      nt4::WsOpcode::kClose, payload, kWsCloseCodeBytes, /*masked=*/false);
  int flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
  flags |= MSG_NOSIGNAL;
#endif
  (void)::send(fd, frame.data(), frame.size(), flags);
}

std::vector<uint8_t> EncodeFusionUpdate(const FusionSnapshot& fusion,
                                        int64_t now_ns) {
  // Capture timestamps live on the server's monotonic clock, not the browser's.
  const double age_ms = fusion.timestamp_ns > 0 && now_ns > fusion.timestamp_ns
                            ? (now_ns - fusion.timestamp_ns) * vision::kMsPerNs
                            : 0.0;
  const nlohmann::json msg = {
      {"type", "fusion"}, {"age_ms", age_ms}, {"fusion", ToJson(fusion)}};
  const auto json = msg.dump(-1, ' ', false,
                             nlohmann::json::error_handler_t::replace);
  return nt4::EncodeWsFrame(nt4::WsOpcode::kText,
                            reinterpret_cast<const uint8_t*>(json.data()),
                            json.size(), /*masked=*/false);
}

}  // namespace

std::string Sha256Hex(const uint8_t* data, size_t len) {
  return vision::Sha256Hex(data, len);
}

std::string ComputeRunningExecutableSha256() {
  const std::string exe_path = ResolveRunningExecutablePath();
  if (exe_path.empty()) return "";
  std::ifstream in(exe_path, std::ios::binary);
  if (!in.is_open()) return "";
  vision::Sha256State st;
  std::array<uint8_t, kSha256FileChunkBytes> buf{};
  while (in) {
    in.read(reinterpret_cast<char*>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = in.gcount();
    if (got > 0) {
      st.Update(buf.data(), static_cast<size_t>(got));
    }
  }
  if (!in.eof()) return "";
  const auto d = st.Finalize();
  return BytesToLowerHex(d.data(), d.size());
}

bool IsValidUtf8String(std::string_view s) noexcept {
  size_t i = 0;
  const size_t n = s.size();
  while (i < n) {
    const uint8_t b0 = static_cast<uint8_t>(s[i]);
    if (b0 <= 0x7Fu) {
      ++i;
      continue;
    }
    size_t len = 0;
    uint32_t cp = 0;
    uint32_t min_cp = 0;
    if ((b0 & 0xE0u) == 0xC0u) {
      len = 2;
      cp = b0 & 0x1Fu;
      min_cp = 0x80u;
    } else if ((b0 & 0xF0u) == 0xE0u) {
      len = 3;
      cp = b0 & 0x0Fu;
      min_cp = 0x800u;
    } else if ((b0 & 0xF8u) == 0xF0u) {
      len = 4;
      cp = b0 & 0x07u;
      min_cp = 0x10000u;
    } else {
      return false;
    }
    if (i + len > n) return false;
    for (size_t k = 1; k < len; ++k) {
      const uint8_t bk = static_cast<uint8_t>(s[i + k]);
      if ((bk & 0xC0u) != 0x80u) return false;
      cp = (cp << 6) | (bk & 0x3Fu);
    }
    if (cp < min_cp || cp > 0x10FFFFu || (cp >= 0xD800u && cp <= 0xDFFFu)) {
      return false;
    }
    i += len;
  }
  return true;
}

std::string ExtractHttpHeader(std::string_view req_headers,
                              std::string_view name) {
  const std::string lower_req = ToLowerAscii(req_headers);
  const std::string lower_name = ToLowerAscii(name);
  const std::string needle = "\r\n" + lower_name + ":";
  const auto pos = lower_req.find(needle);
  if (pos == std::string::npos) return "";
  size_t val_start = pos + needle.size();
  while (val_start < req_headers.size() &&
         (req_headers[val_start] == ' ' || req_headers[val_start] == '\t')) {
    ++val_start;
  }
  const auto val_end = req_headers.find("\r\n", val_start);
  if (val_end == std::string_view::npos) return "";
  std::string_view val = req_headers.substr(val_start, val_end - val_start);
  if (val.find('\r') != std::string_view::npos ||
      val.find('\n') != std::string_view::npos) {
    return "";
  }
  while (!val.empty() && (val.back() == ' ' || val.back() == '\t')) {
    val.remove_suffix(1);
  }
  return std::string(val);
}

std::string ExtractHostHostname(std::string_view host_header) {
  const std::string trimmed = TrimAscii(host_header);
  if (trimmed.empty()) return "";
  for (unsigned char c : trimmed) {
    if (c <= 0x20u || c == 0x7Fu || c == '/' || c == '?' || c == '#' ||
        c == '@') {
      return "";
    }
  }
  if (trimmed.front() == '[') {
    const size_t rb = trimmed.find(']');
    if (rb == std::string::npos || rb <= 1) return "";
    if (rb + 1 < trimmed.size()) {
      if (trimmed[rb + 1] != ':' ||
          !ParsePortString(std::string_view(trimmed).substr(rb + 2))) {
        return "";
      }
    }
    std::string inner = trimmed.substr(1, rb - 1);
    const size_t pct = inner.find('%');
    if (pct != std::string::npos) inner = inner.substr(0, pct);
    in6_addr addr6{};
    if (::inet_pton(AF_INET6, inner.c_str(), &addr6) != 1) return "";
    char canon[INET6_ADDRSTRLEN]{};
    if (::inet_ntop(AF_INET6, &addr6, canon, sizeof(canon)) == nullptr) {
      return "";
    }
    return "[" + ToLowerAscii(canon) + "]";
  }

  const size_t colon = trimmed.find(':');
  std::string_view host_part = trimmed;
  if (colon != std::string::npos) {
    if (trimmed.find(':', colon + 1) != std::string::npos) {
      return "";  // Unbracketed IPv6 or multiple colons
    }
    if (!ParsePortString(std::string_view(trimmed).substr(colon + 1))) {
      return "";
    }
    host_part = std::string_view(trimmed).substr(0, colon);
  }
  if (host_part.empty()) return "";
  return ToLowerAscii(host_part);
}

bool IsAllowedHostHeader(std::string_view host_header, int socket_fd) {
  const std::string host = ExtractHostHostname(host_header);
  if (host.empty()) return false;
  if (host == "localhost" || host == "127.0.0.1" || host == "[::1]") {
    return true;
  }

  in_addr host_v4{};
  bool has_v4 = false;
  in6_addr host_v6{};
  bool has_v6 = false;
  if (host.front() == '[' && host.back() == ']') {
    const std::string inner = host.substr(1, host.size() - 2);
    if (::inet_pton(AF_INET6, inner.c_str(), &host_v6) == 1) {
      has_v6 = true;
      if (IN6_IS_ADDR_LOOPBACK(&host_v6)) return true;
      if (IN6_IS_ADDR_V4MAPPED(&host_v6)) {
        in_addr mapped{};
        std::memcpy(&mapped, host_v6.s6_addr + kIpv4MappedOffsetBytes,
                    kIpv4AddrBytes);
        if (mapped.s_addr == htonl(INADDR_LOOPBACK)) return true;
      }
    }
  } else if (::inet_pton(AF_INET, host.c_str(), &host_v4) == 1) {
    has_v4 = true;
    if (host_v4.s_addr == htonl(INADDR_LOOPBACK)) return true;
    if (host_v4.s_addr == htonl(INADDR_ANY)) return false;
  }

  if (has_v4 || has_v6) {
    const in_addr* v4p = has_v4 ? &host_v4 : nullptr;
    const in6_addr* v6p = has_v6 ? &host_v6 : nullptr;
    if (socket_fd >= 0) {
      sockaddr_storage ss{};
      socklen_t slen = sizeof(ss);
      if (::getsockname(socket_fd, reinterpret_cast<sockaddr*>(&ss), &slen) ==
          0) {
        if (SockaddrMatchesHost(reinterpret_cast<const sockaddr*>(&ss), v4p,
                                v6p)) {
          return true;
        }
      }
    }
    ifaddrs* ifas = nullptr;
    if (::getifaddrs(&ifas) == 0 && ifas != nullptr) {
      bool matched = false;
      for (ifaddrs* it = ifas; it != nullptr; it = it->ifa_next) {
        if (SockaddrMatchesHost(it->ifa_addr, v4p, v6p)) {
          matched = true;
          break;
        }
      }
      ::freeifaddrs(ifas);
      if (matched) return true;
    }
    return false;
  }

  char hn_buf[kHostnameBufBytes]{};
  std::string kernel_hn;
  if (::gethostname(hn_buf, sizeof(hn_buf) - 1) == 0) {
    kernel_hn = hn_buf;
  }
  const std::string bonjour_hn = GetMacOsLocalHostName();
  const std::array<std::string_view, 2> candidates = {kernel_hn, bonjour_hn};
  return IsAllowedHostnameForCandidates(host, candidates);
}

bool IsSameOrigin(std::string_view origin, std::string_view host_header) {
  constexpr std::string_view kHttpScheme = "http://";
  constexpr std::string_view kHttpsScheme = "https://";
  if (origin.empty()) return true;
  if (origin == "null") return false;
  size_t scheme_end = std::string_view::npos;
  if (origin.rfind(kHttpScheme, 0) == 0) {
    scheme_end = kHttpScheme.size();
  } else if (origin.rfind(kHttpsScheme, 0) == 0) {
    scheme_end = kHttpsScheme.size();
  } else {
    return false;
  }
  std::string_view rest = origin.substr(scheme_end);
  if (rest.empty()) return false;
  if (rest.back() == '/') rest.remove_suffix(1);
  if (rest.find('/') != std::string_view::npos ||
      rest.find('?') != std::string_view::npos ||
      rest.find('#') != std::string_view::npos ||
      rest.find('@') != std::string_view::npos) {
    return false;
  }
  if (host_header.empty()) return false;
  return ToLowerAscii(rest) == ToLowerAscii(host_header);
}

bool ParseCameraRoutePath(const std::string& path, std::string& decoded_key_out,
                          std::string& suffix_out) {
  return ParseCameraRoute(path, decoded_key_out, suffix_out);
}

bool IsSocketPeerLoopback(int fd) {
  if (fd < 0) return false;
  sockaddr_storage ss{};
  socklen_t slen = sizeof(ss);
  if (::getpeername(fd, reinterpret_cast<sockaddr*>(&ss), &slen) != 0) {
    return false;
  }
  if (ss.ss_family == AF_INET) {
    const auto* sin = reinterpret_cast<const sockaddr_in*>(&ss);
    const uint32_t addr = ntohl(sin->sin_addr.s_addr);
    return (addr >> kIpv4FirstOctetShiftBits) == kIpv4LoopbackOctet;
  }
  if (ss.ss_family == AF_INET6) {
    const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(&ss);
    if (IN6_IS_ADDR_LOOPBACK(&sin6->sin6_addr)) return true;
    if (IN6_IS_ADDR_V4MAPPED(&sin6->sin6_addr)) {
      in_addr mapped{};
      std::memcpy(&mapped, sin6->sin6_addr.s6_addr + kIpv4MappedOffsetBytes,
                  kIpv4AddrBytes);
      const uint32_t addr = ntohl(mapped.s_addr);
      return (addr >> kIpv4FirstOctetShiftBits) == kIpv4LoopbackOctet;
    }
  }
  return false;
}

bool EvaluateMatchLockAuth(bool is_loopback,
                           std::string_view configured_token,
                           std::string_view header_token,
                           const nlohmann::json& body_json,
                           int* http_status_out,
                           std::string* error_out) {
  if (is_loopback) {
    if (http_status_out) *http_status_out = kHttpStatusOk;
    if (error_out) error_out->clear();
    return true;
  }
  if (configured_token.empty()) {
    if (http_status_out) *http_status_out = kHttpStatusForbidden;
    if (error_out) *error_out = "unlock_token_required";
    return false;
  }
  std::string provided = TrimAscii(header_token);
  if (provided.empty() && body_json.is_object() &&
      body_json.contains("unlock_token") &&
      body_json["unlock_token"].is_string()) {
    provided = TrimAscii(body_json["unlock_token"].get<std::string>());
  }
  if (provided.empty()) {
    if (http_status_out) *http_status_out = kHttpStatusForbidden;
    if (error_out) *error_out = "unlock_token_required";
    return false;
  }
  if (!ConstantTimeEquals(provided, configured_token)) {
    if (http_status_out) *http_status_out = kHttpStatusForbidden;
    if (error_out) *error_out = "invalid_unlock_token";
    return false;
  }
  if (http_status_out) *http_status_out = kHttpStatusOk;
  if (error_out) error_out->clear();
  return true;
}

std::filesystem::path DefaultRecordDir() {
  if (const char* home = std::getenv("HOME"); home && *home) {
    return std::filesystem::path(home) / ".config" / "frc-vision" /
           "recordings";
  }
  return std::filesystem::temp_directory_path() / "frc-vision-recordings";
}

std::filesystem::path EnsurePersistentMetalCacheEnv(
    const std::filesystem::path& config_path) {
  constexpr const char* kMetalCacheEnvVar = "GPU_APRILTAGS_CACHE_DIR";
  if (const char* existing = std::getenv(kMetalCacheEnvVar);
      existing != nullptr && existing[0] != '\0') {
    return std::filesystem::path(existing);
  }
  std::filesystem::path cache_dir;
  if (const char* home = std::getenv("HOME");
      home != nullptr && home[0] != '\0') {
    cache_dir = std::filesystem::path(home) / ".cache" / "frc-vision" / "metal";
  } else if (const char* test_tmpdir = std::getenv("TEST_TMPDIR");
             test_tmpdir != nullptr && test_tmpdir[0] != '\0') {
    // Under Bazel test sandboxes (HOME unset), keep the Metal binary archive
    // in the process-lived TEST_TMPDIR instead of a per-test config temp dir
    // that may be deleted before background MTLBinaryArchive serialization
    // finishes during teardown.
    cache_dir = std::filesystem::path(test_tmpdir) / "frc-vision-metal";
  } else if (!config_path.empty()) {
    const auto resolved_cfg = ResolveOutputPath(config_path);
    const auto parent = resolved_cfg.has_parent_path()
                            ? resolved_cfg.parent_path()
                            : std::filesystem::current_path();
    cache_dir = parent / "cache" / "metal";
  } else {
    cache_dir = std::filesystem::temp_directory_path() / "frc-vision-metal";
  }
  ::setenv(kMetalCacheEnvVar, cache_dir.string().c_str(), /*overwrite=*/0);
  return cache_dir;
}

std::filesystem::path ResolveInputPath(
    const std::filesystem::path& path,
    const std::filesystem::path& expected_child) {
  if (path.empty() || path.is_absolute()) return path;

  std::vector<std::filesystem::path> candidates;
  candidates.push_back(path);
  if (const char* bwd = std::getenv("BUILD_WORKING_DIRECTORY"); bwd && *bwd) {
    candidates.push_back(std::filesystem::path(bwd) / path);
  }
  if (const char* bws = std::getenv("BUILD_WORKSPACE_DIRECTORY"); bws && *bws) {
    const auto cand = std::filesystem::path(bws) / path;
    if (candidates.back() != cand) {
      candidates.push_back(cand);
    }
  }

  std::error_code ec;
  if (!expected_child.empty()) {
    for (const auto& c : candidates) {
      if (std::filesystem::is_regular_file(c / expected_child, ec)) {
        return std::filesystem::weakly_canonical(c, ec);
      }
    }
  }
  for (const auto& c : candidates) {
    if (std::filesystem::exists(c, ec)) {
      return std::filesystem::weakly_canonical(c, ec);
    }
  }
  if (const char* bwd = std::getenv("BUILD_WORKING_DIRECTORY"); bwd && *bwd) {
    return std::filesystem::path(bwd) / path;
  }
  return path;
}

std::filesystem::path ResolveOutputPath(const std::filesystem::path& path) {
  if (path.empty() || path.is_absolute()) return path;
  if (const char* bwd = std::getenv("BUILD_WORKING_DIRECTORY"); bwd && *bwd) {
    return std::filesystem::path(bwd) / path;
  }
  return path;
}

VisionServer::VisionServer(ServerConfig config)
    : config_(std::move(config)),
      fused_pose_history_(std::make_shared<vision::PoseHistoryBuffer>()),
      slam_mapper_(std::make_shared<vision::SlamMapper>()),
      catalog_downloader_(std::make_unique<CatalogDownloader>()),
      worker_deps_(std::make_shared<WorkerDeps>()) {
  worker_deps_->clock_fn = config_.clock_fn;
  config_.web_dir = ResolveInputPath(config_.web_dir, "index.html");
  if (!config_.replay_dir.empty()) {
    config_.replay_dir = ResolveInputPath(config_.replay_dir);
  }
  config_.record_dir = config_.record_dir.empty()
                           ? DefaultRecordDir()
                           : ResolveOutputPath(config_.record_dir);
  config_.models_dir = config_.models_dir.empty()
                           ? DefaultModelsDir()
                           : ResolveOutputPath(config_.models_dir);
  config_.fields_dir = config_.fields_dir.empty()
                           ? DefaultFieldsDir()
                           : ResolveOutputPath(config_.fields_dir);
  if (!config_.catalog_path.empty()) {
    config_.catalog_path = ResolveInputPath(config_.catalog_path);
  } else {
    const std::string bundled_catalog =
        FindBundledLayoutPath("model_catalog.json");
    config_.catalog_path =
        bundled_catalog.empty()
            ? ResolveInputPath("core/data/model_catalog.json")
            : std::filesystem::path(bundled_catalog);
  }
  config_path_ = config_.config_path.empty()
                     ? DefaultConfigPath()
                     : ResolveOutputPath(config_.config_path);
  EnsurePersistentMetalCacheEnv(config_path_);
  if (!config_.unlock_token_file.empty()) {
    config_.unlock_token_file = ResolveInputPath(config_.unlock_token_file);
  }
  if (config_.binary_sha256.empty()) {
    config_.binary_sha256 = ComputeRunningExecutableSha256();
  }
  if (config_.robot_transport.empty()) {
    config_.robot_transport = "nt4";
  }
}

namespace {

class DirectProjectionDetectorBackend final : public DetectorBackend {
 public:
  using TagProvider = std::function<std::vector<RenderedTagGroundTruth>()>;
  explicit DirectProjectionDetectorBackend(TagProvider provider)
      : provider_(std::move(provider)) {}

  std::string name() const override { return "sim-direct"; }
  bool is_gpu() const override { return false; }

  BackendDetectionOutput Detect(
      const uint8_t* /*gray*/, uint32_t /*width*/, uint32_t /*height*/,
      uint32_t /*stride*/,
      const gpu_apriltags::CameraModel& /*camera*/) override {
    BackendDetectionOutput out;
    if (!provider_) return out;
    const auto projected = provider_();
    out.tags.reserve(projected.size());
    for (const auto& gt : projected) {
      TagDetection td;
      td.tag_id = gt.tag_id;
      td.family = "tag36h11";
      td.hamming = 0;
      td.decision_margin = 100.0;
      td.corners_px = gt.corners_px;
      td.center_px = {
          0.25 * (gt.corners_px[0][0] + gt.corners_px[1][0] +
                  gt.corners_px[2][0] + gt.corners_px[3][0]),
          0.25 * (gt.corners_px[0][1] + gt.corners_px[1][1] +
                  gt.corners_px[2][1] + gt.corners_px[3][1]),
      };
      td.valid = true;
      out.tags.push_back(std::move(td));
    }
    return out;
  }

  void UpdateSettings(const DetectorSettings& /*settings*/) override {}

 private:
  TagProvider provider_;
};

nlohmann::json DefaultTalosStatusJson(bool connected, bool sim_mode) {
  return {
      {"node_name", "vision"},
      {"connected", connected},
      {"published_topics", nlohmann::json::array()},
      {"status_topic", "/vision/status"},
      {"detections_topic", "/vision/event/detections"},
      {"frames_published", 0},
      {"last_publish_age_ms", nullptr},
      {"sim_mode", sim_mode},
      {"sim_pose_active", false},
      {"sim_occlusion_active", false},
      {"use_imu_prior", false},
      {"imu_yaw_topic", ""},
  };
}

}  // namespace

VisionServer::~VisionServer() { Stop(); }

int64_t VisionServer::NowNs() const noexcept {
  return config_.clock_fn ? config_.clock_fn() : steady_now_ns();
}

std::filesystem::path VisionServer::CustomLayoutPath() const {
  if (!config_path_.empty() && config_path_.has_parent_path()) {
    return config_path_.parent_path() / "custom_layout.json";
  }
  return ResolveOutputPath("custom_layout.json");
}

bool VisionServer::LoadPresetFieldLayout(const std::string& preset,
                                         FieldLayout* out,
                                         std::string* resolved_path,
                                         std::string* error,
                                         bool allow_arbitrary_paths) const {
  if (!out) return false;
  if (preset == "demo-arena" || preset == "demo") {
    *out = MakeDefaultDemoFieldLayout(vision::kFrcAprilTagSizeM);
    if (resolved_path) *resolved_path = "demo-arena";
    return true;
  }
  auto load_bundled = [&](std::string_view filename) -> bool {
    const std::string p = FindBundledLayoutPath(filename);
    if (!p.empty() &&
        LoadFieldLayoutFromFile(p, vision::kFrcAprilTagSizeM, out, error)) {
      if (resolved_path) *resolved_path = p;
      return true;
    }
    if (error && error->empty()) {
      *error = std::string(filename) + " not found on disk";
    }
    return false;
  };
  if (preset == "2026-rebuilt-welded" ||
      preset == "2026-rebuilt-welded.json") {
    return load_bundled("2026-rebuilt-welded.json");
  }
  if (preset == "2026-rebuilt-andymark" ||
      preset == "2026-rebuilt-andymark.json") {
    return load_bundled("2026-rebuilt-andymark.json");
  }
  const double tag_size_m =
      (std::isfinite(config_.default_tag_size_m) &&
       config_.default_tag_size_m > 0.0)
          ? config_.default_tag_size_m
          : vision::kFrcAprilTagSizeM;
  if (!allow_arbitrary_paths) {
    // HTTP endpoints (`/api/layout`, `/api/config/import`) only permit known
    // bundled presets or the server's own persisted `custom_layout.json` —
    // never arbitrary filesystem paths (e.g., `/dev/zero`, `/etc/passwd`).
    for (std::string_view bundled_name :
         {std::string_view("2026-rebuilt-welded.json"),
          std::string_view("2026-rebuilt-andymark.json")}) {
      const std::string bundled_path = FindBundledLayoutPath(bundled_name);
      if (!bundled_path.empty() && preset == bundled_path) {
        return load_bundled(bundled_name);
      }
    }
    const auto custom_p = CustomLayoutPath();
    if (preset == "custom_layout.json" || preset == custom_p.string()) {
      if (LoadFieldLayoutFromFile(custom_p.string(), tag_size_m, out, error)) {
        if (resolved_path) *resolved_path = custom_p.string();
        return true;
      }
      return false;
    }
    if (error) {
      *error = "unknown field layout preset '" + preset + "'";
    }
    return false;
  }
  const auto resolved = ResolveInputPath(std::filesystem::path(preset));
  if (LoadFieldLayoutFromFile(resolved.string(), tag_size_m, out, error)) {
    if (resolved_path) *resolved_path = resolved.string();
    return true;
  }
  return false;
}

std::shared_ptr<vision::CameraRunner> VisionServer::CreateCameraRunnerForSlot(
    const std::shared_ptr<CameraSlot>& slot,
    PipelineConfig pcfg,
    std::unique_ptr<CameraSource> initial_source,
    bool enabled,
    std::shared_ptr<DetectorBackend> custom_backend) {
  {
    std::lock_guard lk(slot->mu);
    slot->pipeline_stages_valid = slot->config.pipeline_stages_valid;
    slot->pipeline_stages_error = slot->config.pipeline_stages_error;
    if (!slot->pipeline_stages_valid) {
      pcfg.pipeline_stages.clear();
    }
  }
  const bool replay_mode = !config_.replay_dir.empty();
  CameraRunner::Config rcfg;
  rcfg.pipeline_config = std::move(pcfg);
  rcfg.custom_backend = std::move(custom_backend);
  rcfg.initial_source = std::move(initial_source);
  rcfg.clock_fn = config_.clock_fn;
  rcfg.recorder = replay_mode ? nullptr : recorder_;
  rcfg.auto_record =
      !replay_mode && worker_deps_ &&
      worker_deps_->auto_record.load(std::memory_order_relaxed);
  rcfg.enabled = enabled;
  rcfg.manage_source_reconnect = false;
  rcfg.stop_timeout_ms =
      std::clamp(config_.camera_stop_timeout_ms, vision::kMinCameraStopTimeoutMs,
                 vision::kMaxCameraStopTimeoutMs);
  rcfg.imu_lookup = [deps = worker_deps_](int64_t effective_capture_ns)
      -> std::optional<gpu_apriltags::ImuPrior> {
    std::shared_ptr<VisionTransportAdapter> ext;
    std::shared_ptr<nt4::NetworkTablesAdapter> nt4;
    {
      std::lock_guard dlk(deps->mu);
      if (deps->alive) {
        ext = deps->external_transport;
        nt4 = deps->nt4;
      }
    }
    if (ext) return ext->LatestImuPriorAt(effective_capture_ns);
    return nt4 ? nt4->ImuPriorAt(effective_capture_ns) : std::nullopt;
  };

  auto runner = std::make_shared<vision::CameraRunner>(std::move(rcfg));
  std::weak_ptr<CameraSlot> weak_slot = slot;
  runner->SetOnDimensionChange([weak_slot](uint32_t w, uint32_t h) {
    if (auto cam = weak_slot.lock()) {
      SyncCameraCalibrationState(cam.get(), w, h);
    }
  });
  runner->SetOnFrameUpdate(
      [weak_slot, deps = worker_deps_](const CameraRunnerUpdate& update) {
        auto cam = weak_slot.lock();
        if (!cam) return;

        std::optional<Pose2d> truth;
        if (deps && deps->demo_mode && cam->runner) {
          const int64_t truth_ts_ns =
              (update.result.capture_time_ns > 0)
                  ? update.result.capture_time_ns
                  : (update.frame ? update.frame->capture_time_ns() : 0);
          cam->runner->WithSourceSnapshot([&](CameraSource* src) {
            if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
              truth = syn->GroundTruthPoseAt(truth_ts_ns);
              if (!truth.has_value()) {
                truth = syn->LatestGroundTruthPose();
              }
            }
          });
        }

        FrameResult res = update.result;
        CameraTelemetry tel;
        bool ext_ok = true;
        bool should_pub_nt = false;
        bool feed_single_cam_pose = false;
        bool latency_cal_active = false;
        bool should_integrate_slam = false;
        SlamDepthInput slam_input;
        std::optional<Pose3d> matched_depth_pose;
        std::shared_ptr<const Frame> slam_color_frame;
        std::shared_ptr<const Frame> img_cal_preview_frame;
        std::string match_cam_key;
        std::string match_cam_name;
        std::shared_ptr<const Frame> match_frame;
        const int64_t preview_now_ns =
            (update.received_ns > 0)
                ? update.received_ns
                : (deps ? deps->NowNs() : steady_now_ns());
        {
          std::lock_guard lk(cam->mu);
          // Drop any in-flight frame that finished processing after the camera
          // was disabled so stale detections/poses cannot repopulate state or
          // re-publish to NT4 after UnpublishCamera().
          if (!cam->config.enabled) return;
          const bool pose_capable =
              vision::HasEnabledAprilTagStage(cam->config.pipeline_stages);
          res.camera_name = cam->config.name;
          res.calibrated_for_resolution = cam->calibrated_for_resolution;
          ext_ok = cam->config.HasValidExtrinsics();
          if (!cam->pipeline_stages_valid) {
            res.pose.valid = false;
            res.pose.tag_count = 0;
            res.pose_trust = "invalid";
            res.error_message = cam->pipeline_stages_error.empty()
                                    ? "invalid_pipeline_stages"
                                    : cam->pipeline_stages_error;
          } else if (!pose_capable) {
            res.pose.valid = false;
            res.pose.tag_count = 0;
            res.pose_trust = "no_apriltag";
          } else {
            if (!cam->calibrated_for_resolution) {
              res.pose.valid = false;
              res.pose_trust = "uncalibrated";
            }
            if (!ext_ok) {
              res.pose.valid = false;
              res.pose_trust = "invalid";
              res.error_message = "invalid_extrinsics";
            }
          }

          if (cam->calibration_session.IsActive()) {
            if (cam->calibration_session.IsImageBasedBoard()) {
              if (update.frame && update.frame->holds_image()) {
                if (cam->last_image_cal_preview_ns == 0 ||
                    preview_now_ns < cam->last_image_cal_preview_ns ||
                    (preview_now_ns - cam->last_image_cal_preview_ns) >=
                        kImageCalPreviewIntervalNs) {
                  cam->last_image_cal_preview_ns = preview_now_ns;
                  img_cal_preview_frame = update.frame;
                }
              }
            } else {
              cam->calibration_session.UpdateLivePreview(res.tags);
            }
          }

          uint32_t valid_tags = 0;
          for (const auto& t : res.tags) {
            if (t.valid) ++valid_tags;
          }

          const bool src_healthy =
              (update.fault == CameraFault::kNone) && update.source_connected;
          tel.camera_id = cam->camera_id;
          tel.camera_name = cam->config.name;
          tel.healthy = res.success && src_healthy &&
                        (pose_capable ? ext_ok : true) &&
                        cam->pipeline_stages_valid;
          tel.frames_captured = update.frames_captured;
          tel.frames_processed = update.frames_processed;
          tel.frames_dropped = update.dropped_frames;
          tel.fps = update.actual_fps > 0.0 ? update.actual_fps
                                            : update.negotiated_fps;
          tel.latency_ms = res.process_time_us / vision::kUsPerMs;
          tel.visible_tag_count = valid_tags;
          tel.controls_applied = update.controls_applied;

          cam->latest_result = res;
          if (cam->recent_results.size() >= kMaxRecentFrameResults) {
            cam->recent_results.pop_front();
          }
          cam->recent_results.push_back(res);
          cam->latest_telemetry = tel;
          cam->latest_truth = truth;
          if (tel.healthy) {
            cam->unhealthy_nt_published = false;
          }
          const bool has_depth_stage =
              HasEnabledDepthStage(cam->config.pipeline_stages);
          if (update.frame && update.frame->holds_image()) {
            cam->latest_frame = update.frame;
            if (!cam->persisted_offline) {
              match_cam_key = cam->stable_key;
              match_cam_name = cam->config.name;
              match_frame = update.frame;
            }
            if (has_depth_stage) {
              if (cam->recent_frames.size() >= kMaxRecentColorFrames) {
                cam->recent_frames.pop_front();
              }
              cam->recent_frames.push_back(update.frame);
            } else if (!cam->recent_frames.empty()) {
              cam->recent_frames.clear();
            }
          } else if (!has_depth_stage && !cam->recent_frames.empty()) {
            cam->recent_frames.clear();
          }
          const bool cam_quarantined =
              cam->quarantined.load(std::memory_order_acquire);
          should_pub_nt = cam->config.enabled && !cam->persisted_offline &&
                          !cam_quarantined;

          feed_single_cam_pose =
              !cam_quarantined && cam->pipeline_stages_valid && pose_capable &&
              ext_ok && cam->calibrated_for_resolution &&
              res.pose.valid && res.pose.tag_count > 0 &&
              res.capture_time_ns > 0 &&
              res.pose_trust != "high_ambiguity" &&
              res.pose_trust != "uncalibrated" &&
              res.pose_trust != "invalid" &&
              res.pose_trust != "no_apriltag";

          if (cam->latency_cal.active) {
            latency_cal_active = true;
            const bool lat_pose_ok =
                pose_capable && ext_ok && cam->calibrated_for_resolution &&
                res.pose.valid && res.pose.tag_count > 0 &&
                res.capture_time_ns > 0 &&
                std::isfinite(res.pose.pose_2d.yaw_rad) &&
                res.pose_trust != "high_ambiguity" &&
                res.pose_trust != "single_tag_rejected" &&
                res.pose_trust != "uncalibrated" &&
                res.pose_trust != "invalid" &&
                res.pose_trust != "no_apriltag";
            if (lat_pose_ok &&
                cam->latency_cal.vision_samples.size() <
                    kMaxLatencyCalVisionSamples) {
              cam->latency_cal.vision_samples.push_back(
                  vision::LatencyCalSample{res.capture_time_ns,
                                           res.pose.pose_2d.yaw_rad});
            }
          }

          // Integrate each newly completed DepthMapResult at most once (keyed
          // by source_sequence_number so faster AprilTag frames never double-
          // integrate a cached async depth map).
          if (!cam->persisted_offline && cam->pipeline_stages_valid &&
              has_depth_stage && res.depth.has_value() && res.depth->valid &&
              (!cam->has_slam_depth_seq ||
               res.depth->source_sequence_number != cam->last_slam_depth_seq)) {
            const uint64_t depth_seq = res.depth->source_sequence_number;
            cam->has_slam_depth_seq = true;
            cam->last_slam_depth_seq = depth_seq;
            slam_input.camera_key = cam->stable_key;
            slam_input.depth = *res.depth;
            const uint32_t mw = (res.width > 0) ? res.width
                                                : cam->config.requested_mode.width;
            const uint32_t mh = (res.height > 0)
                                    ? res.height
                                    : cam->config.requested_mode.height;
            if (const auto* cal = cam->config.FindUsableCalibration(mw, mh);
                cal != nullptr && cam->calibrated_for_resolution) {
              slam_input.camera_model = cal->camera_model;
              slam_input.calibrated = true;
            } else {
              slam_input.camera_model = DefaultCameraModelForSize(mw, mh);
              slam_input.calibrated = false;
            }
            slam_input.extrinsics = ext_ok ? cam->config.extrinsics : std::nullopt;
            // Match the exact color Frame and AprilTag detections that produced
            // this depth map so async depth lag never smears RGB or tag anchors.
            for (auto it = cam->recent_frames.rbegin();
                 it != cam->recent_frames.rend(); ++it) {
              if (*it && (*it)->sequence_number() == depth_seq) {
                slam_color_frame = *it;
                break;
              }
            }
            if (!slam_color_frame) {
              slam_color_frame = cam->latest_frame;
            }
            bool matched_result = false;
            for (auto it = cam->recent_results.rbegin();
                 it != cam->recent_results.rend(); ++it) {
              if (it->sequence_number == depth_seq) {
                slam_input.tags = it->tags;
                if (pose_capable && ext_ok && cam->calibrated_for_resolution &&
                    it->pose.valid && it->pose.tag_count > 0 &&
                    it->pose_trust != "high_ambiguity" &&
                    it->pose_trust != "uncalibrated" &&
                    it->pose_trust != "invalid" &&
                    it->pose_trust != "no_apriltag") {
                  matched_depth_pose = it->pose.pose_3d;
                }
                matched_result = true;
                break;
              }
            }
            if (!matched_result) {
              slam_input.tags = res.tags;
            }
            should_integrate_slam = true;
          }
        }

        std::shared_ptr<VisionTransportAdapter> pub_ext;
        std::shared_ptr<nt4::NetworkTablesAdapter> pub_nt4;
        std::shared_ptr<nt4::NetworkTablesAdapter> gyro_nt4;
        std::shared_ptr<vision::PoseHistoryBuffer> pose_hist;
        std::shared_ptr<vision::SlamMapper> slam_mapper;
        std::shared_ptr<vision::MatchVideoRecorder> match_rec;
        bool deps_alive = true;
        if (deps) {
          std::lock_guard dlk(deps->mu);
          deps_alive = deps->alive;
          if (deps_alive) {
            if (should_pub_nt) {
              pub_ext = deps->external_transport;
              pub_nt4 = deps->nt4;
            }
            if (latency_cal_active) {
              gyro_nt4 = deps->nt4;
            }
            pose_hist = deps->fused_pose_history;
            slam_mapper = deps->slam_mapper;
            match_rec = deps->match_recorder;
          }
        }
        // Hot-path first: publish per-camera NT4 / external transport and wake
        // FusionAndNtLoop() immediately after updating cam->latest_result so
        // overlay extraction, match recording, gyro snapshotting, SLAM depth,
        // and calibration previews never add latency to robot pose output.
        if (pub_ext) {
          pub_ext->PublishFrame(res, tel);
          if (tel.healthy) {
            cam->healthy_nt_pub_gen.fetch_add(1, std::memory_order_release);
          }
        } else if (pub_nt4) {
          pub_nt4->PublishFrame(res, tel);
          if (tel.healthy) {
            cam->healthy_nt_pub_gen.fetch_add(1, std::memory_order_release);
          }
        }
        if (deps && deps_alive) {
          deps->WakeFusionLoopForFrame();
        }

        if (feed_single_cam_pose && pose_hist) {
          pose_hist->AddSample(res.capture_time_ns, res.pose.pose_3d);
        }

        if (match_rec && match_frame && deps_alive && match_rec->IsActive()) {
          match_rec->SubmitFrame(match_cam_key, match_cam_name,
                                 std::move(match_frame),
                                 vision::ExtractMatchFrameOverlay(res));
        }

        if (latency_cal_active && gyro_nt4 && deps_alive) {
          const auto recent_gyro = gyro_nt4->gyro_history().SnapshotSamples();
          if (!recent_gyro.empty()) {
            std::lock_guard lk(cam->mu);
            if (cam->latency_cal.active) {
              const int64_t min_ts_ns =
                  cam->latency_cal.started_ns > kLatencyCalGyroLeadWindowNs
                      ? (cam->latency_cal.started_ns -
                         kLatencyCalGyroLeadWindowNs)
                      : 0;
              for (const auto& gs : recent_gyro) {
                if (cam->latency_cal.gyro_samples.size() >=
                    kMaxLatencyCalGyroSamples) {
                  break;
                }
                if (gs.timestamp_ns < min_ts_ns ||
                    gs.timestamp_ns <= cam->latency_cal.last_gyro_ts_ns ||
                    !std::isfinite(gs.yaw_rad)) {
                  continue;
                }
                cam->latency_cal.gyro_samples.push_back(gs);
                cam->latency_cal.last_gyro_ts_ns = gs.timestamp_ns;
              }
            }
          }
        }

        if (should_integrate_slam && slam_mapper && deps_alive) {
          slam_input.color_frame = slam_color_frame.get();
          slam_input.now_ns = preview_now_ns;
          const int64_t depth_ts =
              (slam_input.depth.source_capture_time_ns > 0)
                  ? slam_input.depth.source_capture_time_ns
                  : res.capture_time_ns;
          if (pose_hist && depth_ts > 0) {
            slam_input.robot_pose_field = pose_hist->Interpolate(depth_ts);
          }
          if (!slam_input.robot_pose_field.has_value() &&
              matched_depth_pose.has_value()) {
            slam_input.robot_pose_field = *matched_depth_pose;
          }
          if (!slam_input.robot_pose_field.has_value() &&
              feed_single_cam_pose &&
              res.sequence_number == slam_input.depth.source_sequence_number) {
            slam_input.robot_pose_field = res.pose.pose_3d;
          }
          slam_mapper->IntegrateDepth(slam_input);
        }

        // Run throttled image-based calibration preview detection completely
        // outside `cam->mu` and after NT4 publication so frame updates,
        // `/api/state`, VIS2 streaming, and NT4 publishing never stall.
        if (img_cal_preview_frame && deps_alive) {
          std::vector<uint8_t> gray_scratch;
          uint32_t stride_bytes = 0;
          const auto gray_span = ExtractGray8Span(
              *img_cal_preview_frame, gray_scratch, &stride_bytes);
          if (!gray_span.empty()) {
            cam->calibration_session.UpdateLiveImagePreview(
                gray_span, img_cal_preview_frame->width(),
                img_cal_preview_frame->height(), stride_bytes);
            if (deps) {
              deps->state_version.fetch_add(1, std::memory_order_release);
            }
          }
        }
      });
  runner->SetOnConnectionEvent(
      [weak_slot, deps = worker_deps_](ConnectionState state,
                                       std::string_view message) {
        auto cam = weak_slot.lock();
        if (!cam || !deps) return;
        {
          std::lock_guard dlk(deps->mu);
          if (!deps->alive) return;
        }
        if (state == ConnectionState::kDisconnected ||
            state == ConnectionState::kError) {
          PublishCameraUnhealthyToNt4(cam, deps, message);
        } else if (state == ConnectionState::kConnected) {
          std::lock_guard lk(cam->mu);
          cam->unhealthy_nt_published = false;
        }
        deps->nt4_health_dirty.store(true, std::memory_order_release);
        deps->WakeFusionLoop();
        deps->state_version.fetch_add(1, std::memory_order_release);
      });
  return runner;
}

void VisionServer::AttachLiveSource(const std::shared_ptr<CameraSlot>& slot,
                                    const CaptureDevice& dev) {
  if (stopping_.load(std::memory_order_acquire) || !slot || !slot->runner) {
    return;
  }
  CameraSourceConfig scfg;
  {
    std::lock_guard lk(slot->mu);
    scfg.camera_id = slot->camera_id;
    scfg.name = slot->config.name;
    scfg.device_path = dev.id;
    scfg.stable_key = slot->stable_key;
    scfg.usb_port = slot->config.usb_port.empty() ? dev.usb_port
                                                  : slot->config.usb_port;
    scfg.width = slot->config.requested_mode.width;
    scfg.height = slot->config.requested_mode.height;
    scfg.fps = slot->config.requested_mode.fps;
    scfg.format = EffectiveCaptureFormatForSource(slot->config);
    scfg.controls = slot->config.controls;
  }

  auto new_src = config_.camera_source_factory
                     ? config_.camera_source_factory(scfg)
                     : CreatePlatformCameraSource(scfg);
  if (stopping_.load(std::memory_order_acquire)) {
    if (new_src) new_src->Stop();
    return;
  }

  // Re-read slot config right before attaching so any concurrent REST update
  // (/config, /controls, enabled=false) during source creation is preserved,
  // and update persisted_offline / last_reopen_ns BEFORE starting capture so
  // earliest frames are neither dropped nor misclassified as pre-reopen.
  bool should_start = true;
  CameraConfigEntry latest_cfg;
  {
    std::lock_guard lk(slot->mu);
    latest_cfg = slot->config;
    should_start = slot->config.enabled;
    slot->persisted_offline = false;
    slot->physically_present = true;
    slot->unhealthy_nt_published = false;
    slot->last_reopen_ns = NowNs();
    slot->latest_result.pose.valid = false;
    slot->latest_result.pose.tag_count = 0;
    slot->latest_result.pose_trust = "invalid";
    slot->latest_result.tags.clear();
    slot->recent_results.clear();
    slot->recent_frames.clear();
    slot->has_slam_depth_seq = false;
    slot->last_slam_depth_seq = 0;
  }
  if (new_src) {
    const CameraMode eff_mode =
        EffectiveCaptureModeForSource(latest_cfg, new_src.get());
    if (eff_mode != new_src->RequestedMode()) {
      new_src->SetMode(eff_mode);
    }
    if (latest_cfg.controls != new_src->GetControls()) {
      new_src->SetControls(latest_cfg.controls);
    }
  }
  ResetCameraQuarantineStreak(slot->stable_key);
  slot->runner->SetEnabled(should_start);
  slot->runner->AttachSource(std::move(new_src),
                             /*start_if_enabled=*/should_start);
  if (!slot->runner->IsRunning() && !stopping_.load(std::memory_order_acquire)) {
    slot->runner->Start();
  }
  SyncCameraCalibrationState(slot.get());
}

bool VisionServer::Start() {
  if (running_.exchange(true)) return true;
  stopping_.store(false, std::memory_order_release);
  start_time_ns_ = NowNs();
  vision::SetDefaultModelsDirectory(config_.models_dir);
  {
    std::lock_guard lock(config_mu_);
    config_corrupt_dirty_ = false;
    config_load_error_.clear();
    config_warnings_.clear();
    layout_load_error_.clear();
    active_field_mesh_name_.clear();
    active_field_mesh_path_.clear();
    field_mesh_explicitly_disabled_ = false;
    unlock_token_.clear();
    pinned_camera_key_.clear();
    preserved_unselected_cameras_.clear();
  }

  if (!config_.unlock_token_file.empty()) {
    std::ifstream tok_in(config_.unlock_token_file);
    if (!tok_in.is_open()) {
      std::fprintf(stderr, "WARNING: Failed to open unlock token file '%s'\n",
                   config_.unlock_token_file.string().c_str());
    } else {
      std::ostringstream tss;
      tss << tok_in.rdbuf();
      const std::string trimmed = TrimAscii(tss.str());
      if (trimmed.empty()) {
        std::fprintf(stderr, "WARNING: Unlock token file '%s' is empty\n",
                     config_.unlock_token_file.string().c_str());
      } else {
        std::lock_guard lock(config_mu_);
        unlock_token_ = trimmed;
      }
    }
  }

  // 1. Optional persisted config load (lenient partial load with warnings)
  std::optional<VisionConfig> persisted;
  if (config_.load_persisted_config && !config_path_.empty()) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(config_path_, ec)) {
      VisionConfig loaded;
      std::vector<std::string> load_warnings;
      std::string lerr;
      if (LoadFromFileWithWarnings(config_path_, &loaded, &load_warnings,
                                   &lerr)) {
        for (auto& [ckey, centry] : loaded.cameras) {
          for (auto& [rkey, cal] : centry.calibrations) {
            cal.quality_label = EffectiveCalibrationQualityLabel(cal);
          }
        }
        persisted = std::move(loaded);
        if (!load_warnings.empty()) {
          for (const auto& w : load_warnings) {
            std::fprintf(stderr, "WARNING: Config '%s': %s\n",
                         config_path_.string().c_str(), w.c_str());
          }
          std::lock_guard lock(config_mu_);
          config_warnings_ = std::move(load_warnings);
        }
      } else {
        std::fprintf(stderr, "ERROR: Failed to load config '%s': %s\n",
                     config_path_.string().c_str(), lerr.c_str());
        const auto ts = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::system_clock::now().time_since_epoch())
                            .count();
        const std::filesystem::path corrupt_path(
            config_path_.string() + ".corrupt." + std::to_string(ts));
        std::error_code ren_ec;
        std::filesystem::rename(config_path_, corrupt_path, ren_ec);
        std::string msg = "Failed to load config '" + config_path_.string() +
                          "': " + (lerr.empty() ? "parse/validation error" : lerr);
        if (!ren_ec) {
          msg += " (moved aside to " + corrupt_path.filename().string() + ")";
        }
        std::lock_guard lock(config_mu_);
        config_load_error_ = std::move(msg);
        config_corrupt_dirty_ = true;
      }
    }
  }

  const bool replay_mode = !config_.replay_dir.empty();
  const bool effective_demo_mode = config_.demo_mode && !replay_mode;

  // 2. Load field layout (never fall back when an explicit layout fails to load)
  std::string err;
  std::string layout_source = config_.field_layout_path;
  if (layout_source.empty() && persisted && !persisted->field_layout_path.empty()) {
    layout_source = persisted->field_layout_path;
  }
  bool layout_loaded = false;
  try {
    if (!layout_source.empty()) {
      if (layout_source.rfind("custom:", 0) == 0) {
        const auto custom_p = CustomLayoutPath();
        std::error_code ec;
        if (std::filesystem::is_regular_file(custom_p, ec)) {
          layout_loaded = LoadFieldLayoutFromFile(
              custom_p.string(), vision::kFrcAprilTagSizeM, &layout_, &err);
          if (layout_loaded) layout_path_ = custom_p.string();
        }
      } else {
        layout_loaded = LoadPresetFieldLayout(layout_source, &layout_,
                                              &layout_path_, &err,
                                              /*allow_arbitrary_paths=*/true);
      }
      if (!layout_loaded) {
        const std::string lmsg =
            "Failed to load field layout '" + layout_source + "': " +
            (err.empty() ? "file missing or invalid" : err);
        std::fprintf(stderr, "ERROR: %s\n", lmsg.c_str());
        layout_ = FieldLayout{};
        layout_path_.clear();
        std::lock_guard lock(config_mu_);
        layout_load_error_ = lmsg;
      }
    } else {
      std::string default_err;
      if (LoadPresetFieldLayout("2026-rebuilt-welded", &layout_, &layout_path_,
                                &default_err)) {
        layout_loaded = true;
      } else if (effective_demo_mode) {
        layout_ = MakeDefaultDemoFieldLayout(vision::kFrcAprilTagSizeM);
        layout_path_ = "demo-arena";
        layout_loaded = true;
      } else {
        // In --live / --replay mode, never fall back to MakeDefaultDemoFieldLayout:
        // leave layout empty so pose solving suppresses with has_target=false.
        layout_ = FieldLayout{};
        layout_path_.clear();
        std::lock_guard lock(config_mu_);
        if (layout_load_error_.empty()) {
          layout_load_error_ =
              default_err.empty()
                  ? "No valid field layout loaded; pose solving disabled"
                  : default_err;
        }
      }
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "ERROR: Exception loading field layout: %s\n", e.what());
    if (layout_source.empty() && effective_demo_mode) {
      layout_ = MakeDefaultDemoFieldLayout(vision::kFrcAprilTagSizeM);
      layout_path_ = "demo-arena";
    } else {
      layout_ = FieldLayout{};
      layout_path_.clear();
    }
    std::lock_guard lock(config_mu_);
    layout_load_error_ = std::string("Field layout error: ") + e.what();
  }

  {
    std::lock_guard lock(config_mu_);
    latest_fms_ = vision::FmsState{};
    if (persisted) {
      match_lock_ = persisted->match_lock;
      disagreement_threshold_m_ = persisted->disagreement_threshold_m;
      disagreement_threshold_deg_ = persisted->disagreement_threshold_deg;
      match_recording_settings_ = persisted->match_recording;
      fms_stream_policy_ =
          vision::IsValidFmsStreamPolicy(persisted->fms_stream_policy)
              ? persisted->fms_stream_policy
              : std::string(vision::kDefaultFmsStreamPolicy);
    } else {
      match_recording_settings_ = vision::MatchRecordingSettings{};
      fms_stream_policy_ = std::string(vision::kDefaultFmsStreamPolicy);
    }
  }

  if (fused_pose_history_) {
    fused_pose_history_->Clear();
  }
  if (slam_mapper_) {
    slam_mapper_->Reset();
    slam_mapper_->SetFieldLayout(layout_);
  }

  // Load SHA-256 asset catalog (fail-soft with empty catalog if file missing so
  // custom hermetic configs never crash).
  {
    vision::ModelCatalog catalog;
    if (!config_.catalog_path.empty()) {
      std::error_code cat_ec;
      if (std::filesystem::is_regular_file(config_.catalog_path, cat_ec)) {
        std::string cat_err;
        if (!vision::LoadModelCatalogFromFile(config_.catalog_path, &catalog,
                                              &cat_err)) {
          std::fprintf(stderr,
                       "WARNING: Failed to load asset catalog '%s': %s\n",
                       config_.catalog_path.string().c_str(), cat_err.c_str());
          catalog = vision::ModelCatalog{};
        }
      }
    }
    if (catalog_downloader_) {
      CatalogDownloader::Options cat_opts;
      cat_opts.models_dir = config_.models_dir;
      cat_opts.fields_dir = config_.fields_dir;
      cat_opts.fetch_fn = config_.catalog_fetch_fn;
      cat_opts.commit_gate = [this](std::function<bool()> commit_fn) -> bool {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) return false;
        return commit_fn();
      };
      cat_opts.on_state_changed = [this]() { BumpStateVersion(); };
      cat_opts.on_field_installed =
          [this](std::string_view mesh_name,
                 const std::filesystem::path& resolved_path) {
            OnCatalogFieldMeshInstalled(mesh_name, resolved_path);
          };
      catalog_downloader_->Configure(std::move(catalog), std::move(cat_opts));
    }
  }

  // Initial 3D field CAD mesh: honor explicit `--field-3d <path.glb>` if
  // provided; otherwise auto-select the best valid `.glb` in `fields_dir`
  // matching the active FieldLayout (strictly off-lock, skipping corrupt files).
  std::filesystem::path startup_field_3d_path;
  if (!config_.field_3d_path.empty()) {
    std::filesystem::path resolved_glb;
    std::string glb_err;
    bool glb_ok = ResolveFieldMeshPath(config_.fields_dir, config_.field_3d_path,
                                       &resolved_glb, &glb_err);
    if (!glb_ok) {
      const std::filesystem::path direct =
          ResolveInputPath(config_.field_3d_path);
      std::error_code ec;
      if (std::filesystem::is_regular_file(direct, ec)) {
        std::ifstream f(direct, std::ios::binary);
        std::array<uint8_t, kGlbHeaderBytes> hdr{};
        const auto file_sz = std::filesystem::file_size(direct, ec);
        if (f.read(reinterpret_cast<char*>(hdr.data()),
                   static_cast<std::streamsize>(hdr.size())) &&
            !ec && file_sz >= kGlbHeaderBytes &&
            file_sz <= kMaxFieldMeshUploadBytes) {
          // Check GLB magic & version 2 (header length validated against full file).
          uint32_t magic = 0;
          uint32_t version = 0;
          uint32_t decl_len = 0;
          std::memcpy(&magic, hdr.data(), sizeof(magic));
          std::memcpy(&version, hdr.data() + sizeof(uint32_t), sizeof(version));
          std::memcpy(&decl_len, hdr.data() + 2u * sizeof(uint32_t),
                      sizeof(decl_len));
          if (magic == kGlbMagic && version == kGlbVersion2 &&
              decl_len >= kGlbHeaderBytes && decl_len <= file_sz) {
            resolved_glb = std::filesystem::weakly_canonical(direct, ec);
            glb_ok = !ec && !resolved_glb.empty();
          }
        }
      }
    }
    if (glb_ok) {
      vision::GlbLoadOptions load_opts;
      load_opts.align_layout =
          (layout_.length_m > 0.0 && layout_.width_m > 0.0) ? &layout_
                                                            : nullptr;
      vision::FieldSceneMesh probe;
      if (!vision::LoadGlbFromFile(resolved_glb, load_opts, &probe, &glb_err)) {
        glb_ok = false;
      }
    }
    if (glb_ok) {
      startup_field_3d_path = resolved_glb;
      std::lock_guard lock(config_mu_);
      active_field_mesh_path_ = resolved_glb;
      active_field_mesh_name_ = resolved_glb.filename().string();
      field_mesh_explicitly_disabled_ = false;
    } else {
      std::fprintf(stderr,
                   "WARNING: Failed to load --field-3d '%s': %s\n",
                   config_.field_3d_path.c_str(),
                   glb_err.empty() ? "missing or invalid .glb file"
                                   : glb_err.c_str());
    }
  } else {
    std::string auto_name;
    std::filesystem::path auto_path;
    if (SelectBestDefaultFieldMesh(config_.fields_dir, layout_, layout_path_,
                                   &auto_name, &auto_path)) {
      startup_field_3d_path = auto_path;
      std::lock_guard lock(config_mu_);
      active_field_mesh_name_ = std::move(auto_name);
      active_field_mesh_path_ = std::move(auto_path);
      field_mesh_explicitly_disabled_ = false;
    }
  }

  // 3. Recorder + Match video recorder + NT4 adapter
  recorder_ = std::make_shared<FrameRecorder>(
      FrameRecorder::Options{.output_dir = config_.record_dir});
  {
    vision::MatchVideoRecorder::Options mopts;
    mopts.matches_dir = config_.record_dir / "matches";
    {
      std::lock_guard lock(config_mu_);
      mopts.config = match_recording_settings_;
    }
    mopts.on_status_change = [this]() {
      if (!stopping_.load(std::memory_order_acquire)) {
        BumpStateVersion();
      }
    };
    match_recorder_ =
        std::make_shared<vision::MatchVideoRecorder>(std::move(mopts));
  }

  nt4::NetworkTablesConfig nt_cfg = config_.nt4_config;
  if (persisted) {
    nt_cfg = Nt4ConfigFromSettings(persisted->nt4);
    if (!config_.nt4_config.gyro_rotation2d_topic.empty()) {
      nt_cfg.gyro_rotation2d_topic = config_.nt4_config.gyro_rotation2d_topic;
    }
    nt_cfg.sim_robot_pose_topic = config_.nt4_config.sim_robot_pose_topic;
    if (!config_.nt4_config.enabled || config_.nt4_enabled_override) {
      nt_cfg.enabled = config_.nt4_config.enabled;
    }
    if (config_.nt4_use_imu_override) {
      nt_cfg.use_imu_prior = config_.nt4_config.use_imu_prior;
    }
    if (config_.nt4_team_override) {
      nt_cfg.team_number = config_.nt4_config.team_number;
      nt_cfg.server_host = config_.nt4_config.server_host;
    }
    if (config_.nt4_host_override) {
      nt_cfg.server_host = config_.nt4_config.server_host;
    }
    if (config_.nt4_port_override) {
      nt_cfg.server_port = config_.nt4_config.server_port;
    }
  }
  nt_cfg.demo_mode = effective_demo_mode;
  nt_cfg.replay_mode = replay_mode;
  const bool using_external_transport =
      (config_.external_transport != nullptr) ||
      (config_.robot_transport == "talos");
  if ((replay_mode && !config_.replay_publish_nt) || using_external_transport) {
    // Replay (unless --replay-publish-nt) and external transports (e.g. talOS
    // native IPC) never open an NT4 client connection.
    nt_cfg.enabled = false;
  }
  nt_cfg.clock_fn = config_.clock_fn;
  {
    std::lock_guard lock(config_mu_);
    PopulateNt4LayoutFieldsLocked(nt_cfg);
  }
  nt4_adapter_ = std::make_shared<nt4::NetworkTablesAdapter>(nt_cfg);
  {
    std::lock_guard dlk(worker_deps_->mu);
    worker_deps_->alive = true;
    worker_deps_->demo_mode = config_.demo_mode;
    worker_deps_->nt4 = nt4_adapter_;
    worker_deps_->external_transport = config_.external_transport;
    worker_deps_->recorder = replay_mode ? nullptr : recorder_;
    worker_deps_->match_recorder = match_recorder_;
    worker_deps_->fused_pose_history = fused_pose_history_;
    worker_deps_->slam_mapper = slam_mapper_;
    worker_deps_->auto_record.store(false, std::memory_order_relaxed);
    worker_deps_->clock_fn = config_.clock_fn;
  }

  // 4. Initialize 1..N cameras keyed by STABLE KEY (NEVER index!)
  {
    std::lock_guard lock(config_mu_);
    cameras_.clear();
    camera_by_key_.clear();
  }
  next_camera_id_.store(0, std::memory_order_relaxed);
  const int64_t demo_epoch_ns = start_time_ns_;

  auto add_camera_slot = [&](std::shared_ptr<CameraSlot> slot) {
    std::lock_guard lock(config_mu_);
    camera_by_key_[slot->stable_key] = slot;
    cameras_.push_back(std::move(slot));
  };
  std::unordered_set<std::string> consumed_persisted_keys;

  if (replay_mode) {
    std::string discover_err;
    const auto discovered =
        vision::DiscoverRecordedCameras(config_.replay_dir, &discover_err);
    if (discovered.empty()) {
      std::fprintf(stderr,
                   "ERROR: Failed to discover recorded cameras in '%s': %s\n",
                   config_.replay_dir.string().c_str(),
                   discover_err.empty() ? "no playable frames"
                                        : discover_err.c_str());
      Stop();
      return false;
    }

    for (size_t i = 0; i < discovered.size(); ++i) {
      const auto& info = discovered[i];
      auto slot = std::make_shared<CameraSlot>();
      slot->camera_id = next_camera_id_.fetch_add(1, std::memory_order_relaxed);

      std::string raw_name = !info.camera_name.empty()
                                 ? info.camera_name
                                 : ("camera-" + std::to_string(slot->camera_id + 1));
      std::string clean_key = raw_name;
      std::replace(clean_key.begin(), clean_key.end(), '/', '_');
      std::replace(clean_key.begin(), clean_key.end(), '\\', '_');
      std::string candidate_key = "replay-" + clean_key;
      {
        std::lock_guard lock(config_mu_);
        if (camera_by_key_.find(candidate_key) != camera_by_key_.end()) {
          candidate_key += "-" + std::to_string(
              info.camera_id.value_or(static_cast<int64_t>(slot->camera_id)));
        }
      }
      slot->stable_key = std::move(candidate_key);
      slot->last_reopen_ns = start_time_ns_;

      const uint32_t w = info.width > 0 ? info.width : config_.width;
      const uint32_t h = info.height > 0 ? info.height : config_.height;
      const double fps =
          config_.replay_fps > 0.0
              ? config_.replay_fps
              : (info.estimated_fps > 0.0 ? info.estimated_fps : config_.fps);

      CameraConfigEntry ccfg;
      ccfg.stable_key = slot->stable_key;
      ccfg.name = raw_name;
      ccfg.usb_port = "replay";
      ccfg.enabled = true;
      ccfg.requested_mode = CameraMode{w, h, fps, PixelFormat::kGray8};
      ccfg.detector.backend = "auto";
      ccfg.stream = StreamSettings{.max_fps = kInitialStreamMaxFps,
                                   .scale = kInitialStreamScale,
                                   .quality = kInitialStreamQuality,
                                   .enabled = true};
      if (HasValidExtrinsics(info.extrinsics)) {
        ccfg.extrinsics = *info.extrinsics;
      } else {
        ccfg.extrinsics = std::nullopt;
        ccfg.extrinsics_error = "camera mount extrinsics not configured";
      }
      if (info.camera_model.has_value()) {
        CalibrationRecord cal_rec;
        cal_rec.camera_model = *info.camera_model;
        if (cal_rec.camera_model.width <= 0) {
          cal_rec.camera_model.width = static_cast<int>(w);
        }
        if (cal_rec.camera_model.height <= 0) {
          cal_rec.camera_model.height = static_cast<int>(h);
        }
        cal_rec.reproj_error_px = 0.0;
        cal_rec.quality_label = "Good";
        cal_rec.timestamp_iso = CurrentUtcIso8601();
        const auto res_key = CameraConfigEntry::ResolutionKey(
            static_cast<uint32_t>(cal_rec.camera_model.width),
            static_cast<uint32_t>(cal_rec.camera_model.height));
        ccfg.calibrations[res_key] = std::move(cal_rec);
      }

      if (persisted) {
        const CameraConfigEntry* saved = nullptr;
        if (auto pit = persisted->cameras.find(slot->stable_key);
            pit != persisted->cameras.end()) {
          saved = &pit->second;
        } else if (!info.camera_name.empty()) {
          const CameraConfigEntry* matched = nullptr;
          size_t match_count = 0;
          for (const auto& [k, pe] : persisted->cameras) {
            if (pe.name == info.camera_name) {
              matched = &pe;
              ++match_count;
            }
          }
          if (match_count == 1) saved = matched;
        }
        if (saved) {
          const auto recorded_cals = ccfg.calibrations;
          ccfg = *saved;
          ccfg.stable_key = slot->stable_key;
          ccfg.usb_port = "replay";
          ccfg.requested_mode.width = w;
          ccfg.requested_mode.height = h;
          if (config_.replay_fps > 0.0) {
            ccfg.requested_mode.fps = config_.replay_fps;
          }
          const auto res_key = CameraConfigEntry::ResolutionKey(w, h);
          if (ccfg.calibrations.find(res_key) == ccfg.calibrations.end()) {
            if (auto rit = recorded_cals.find(res_key);
                rit != recorded_cals.end()) {
              ccfg.calibrations[res_key] = rit->second;
            }
          }
        }
      }

      slot->config = ccfg;
      const auto* active_cal = ccfg.FindUsableCalibration(w, h);
      slot->calibrated_for_resolution = (active_cal != nullptr);

      PipelineConfig pcfg;
      pcfg.camera_id = slot->camera_id;
      pcfg.camera_name = ccfg.name;
      pcfg.detector = ccfg.detector;
      pcfg.pipeline_stages = ccfg.pipeline_stages;
      pcfg.camera_model =
          active_cal ? active_cal->camera_model : DefaultCameraModelForSize(w, h);
      pcfg.extrinsics = ccfg.extrinsics;
      pcfg.layout = layout_;
      pcfg.calibrated = slot->calibrated_for_resolution;
      pcfg.calibration_reproj_error_px =
          active_cal ? active_cal->reproj_error_px : 0.0;
      pcfg.latency_offset_ms = ccfg.latency_offset_ms;

      CameraSourceConfig scfg;
      scfg.camera_id = slot->camera_id;
      scfg.name = ccfg.name;
      scfg.device_path = config_.replay_dir.string();
      scfg.stable_key = slot->stable_key;
      scfg.usb_port = ccfg.usb_port;
      scfg.width = info.width;
      scfg.height = info.height;
      scfg.fps = ccfg.requested_mode.fps;
      scfg.format = PixelFormat::kGray8;
      scfg.controls = ccfg.controls;

      RecordedCameraSource::Options ropts;
      ropts.pacing = RecordedCameraSource::Pacing::kRealtime;
      if (config_.clock_fn) {
        ropts.host_clock = config_.clock_fn;
      }
      ropts.recording_camera_name = info.camera_name;
      ropts.loop = config_.replay_loop;
      ropts.replay_fps = config_.replay_fps;
      auto rec_src =
          std::make_unique<RecordedCameraSource>(scfg, std::move(ropts));

      slot->runner = CreateCameraRunnerForSlot(
          slot, std::move(pcfg), std::move(rec_src), ccfg.enabled);
      SyncCameraCalibrationState(slot.get());
      add_camera_slot(std::move(slot));
    }
  } else if (effective_demo_mode || config_.camera_device == "synthetic") {
    std::vector<SyntheticCameraSource::Options> rig_opts;
    if (!config_.seeded_cameras.empty()) {
      rig_opts.reserve(config_.seeded_cameras.size());
      for (size_t i = 0; i < config_.seeded_cameras.size(); ++i) {
        const auto& sc = config_.seeded_cameras[i];
        SyntheticCameraSource::Options sopts;
        sopts.source.camera_id = static_cast<uint32_t>(i);
        sopts.source.name = sc.name;
        sopts.source.stable_key =
            sc.stable_key.empty() ? ("sim:" + sc.name) : sc.stable_key;
        sopts.source.device_path = "synthetic://" + sopts.source.stable_key;
        sopts.source.usb_port =
            sc.device.empty() ? sopts.source.stable_key : sc.device;
        sopts.source.width = sc.width > 0 ? sc.width : config_.width;
        sopts.source.height = sc.height > 0 ? sc.height : config_.height;
        sopts.source.fps = sc.fps > 0.0 ? sc.fps : config_.fps;
        sopts.source.format = PixelFormat::kGray8;
        sopts.source.controls = CameraControls{4.0, 12.0, false, false};
        sopts.camera_model =
            sc.has_camera_model
                ? sc.camera_model
                : DefaultCameraModelForSize(sopts.source.width,
                                            sopts.source.height);
        if (sc.extrinsics.has_value()) {
          sopts.extrinsics = *sc.extrinsics;
        }
        sopts.sim_mount_error = sc.sim_mount_error;
        sopts.layout = layout_;
        sopts.rasterize = config_.sim_rasterize;
        sopts.direct_pixel_noise_std = sc.sim_pixel_noise_std;
        sopts.require_external_truth = config_.sim_require_external_truth;
        sopts.render.max_range_m = std::max(15.0, sc.max_tag_range_m);
        sopts.render.min_facing_cos = sc.sim_facing_min;
        sopts.render.min_tag_edge_px = sc.sim_min_tag_px;
        sopts.render.noise_sigma = sc.sim_sensor_noise_std;
        sopts.render.rng_seed = sc.sim_rng_seed;
        sopts.trajectory_epoch_ns = demo_epoch_ns;
        rig_opts.push_back(std::move(sopts));
      }
    } else {
      const int cam_count = std::clamp(config_.demo_camera_count,
                                       kMinDemoCameraCount, kMaxDemoCameraCount);
      rig_opts = MakeDemoRigOptions(layout_, config_.width, config_.height,
                                    config_.fps, cam_count, demo_epoch_ns);
      for (auto& sopts : rig_opts) {
        sopts.rasterize = config_.sim_rasterize;
        sopts.require_external_truth = config_.sim_require_external_truth;
      }
    }

    for (size_t i = 0; i < rig_opts.size(); ++i) {
      auto& sopts = rig_opts[i];
      const SeededCameraConfig* seeded =
          (i < config_.seeded_cameras.size()) ? &config_.seeded_cameras[i]
                                              : nullptr;
      auto slot = std::make_shared<CameraSlot>();
      slot->camera_id = next_camera_id_.fetch_add(1, std::memory_order_relaxed);
      slot->stable_key = sopts.source.stable_key.empty()
                             ? ("usb-macmini-port" + std::to_string(i + 1))
                             : sopts.source.stable_key;
      slot->last_reopen_ns = start_time_ns_;

      CameraConfigEntry ccfg;
      ccfg.stable_key = slot->stable_key;
      ccfg.name = sopts.source.name;
      ccfg.usb_port = sopts.source.usb_port.empty() ? slot->stable_key
                                                    : sopts.source.usb_port;
      ccfg.enabled = true;
      ccfg.requested_mode =
          CameraMode{sopts.source.width, sopts.source.height, sopts.source.fps,
                     PixelFormat::kGray8};
      ccfg.controls = sopts.source.controls;
      ccfg.controls.auto_exposure = false;
      ccfg.controls.exposure_ms = kDemoExposureMs;
      ccfg.controls.auto_gain = false;
      ccfg.controls.gain = kDemoGain;
      ccfg.detector = seeded ? seeded->detector : DetectorSettings{};
      if (!seeded) {
        ccfg.detector.min_decision_margin = kDemoMinDecisionMargin;
      }
      ccfg.stream = StreamSettings{.max_fps = kInitialStreamMaxFps,
                                   .scale = kInitialStreamScale,
                                   .quality = kInitialStreamQuality,
                                   .enabled = true};
      ccfg.extrinsics = sopts.extrinsics;
      if (seeded) {
        ccfg.latency_offset_ms = seeded->latency_offset_ms;
      }

      const auto res_key = CameraConfigEntry::ResolutionKey(
          ccfg.requested_mode.width, ccfg.requested_mode.height);
      CalibrationRecord cal_rec;
      cal_rec.camera_model = sopts.camera_model;
      cal_rec.reproj_error_px =
          kDemoCalBaseReprojPx +
          kDemoCalPerCamReprojStepPx * static_cast<double>(i);
      cal_rec.quality_label =
          QualityLabelFromReprojError(cal_rec.reproj_error_px);
      cal_rec.timestamp_iso = CurrentUtcIso8601();
      cal_rec.sample_count = kDemoCalSampleCount;
      ccfg.calibrations[res_key] = cal_rec;

      if (persisted) {
        auto pit = persisted->cameras.find(slot->stable_key);
        if (pit != persisted->cameras.end()) {
          ccfg = pit->second;
          ccfg.stable_key = slot->stable_key;
          if (ccfg.usb_port.empty()) ccfg.usb_port = sopts.source.usb_port;
          sopts.source.name = ccfg.name;
          sopts.source.width = ccfg.requested_mode.width;
          sopts.source.height = ccfg.requested_mode.height;
          sopts.source.fps = ccfg.requested_mode.fps;
          sopts.source.controls = ccfg.controls;
          if (ccfg.HasValidExtrinsics()) {
            sopts.extrinsics = *ccfg.extrinsics;
          }
          if (const auto* cal = ccfg.FindUsableCalibration(
                  ccfg.requested_mode.width, ccfg.requested_mode.height)) {
            sopts.camera_model = cal->camera_model;
          }
        }
      }

      slot->config = ccfg;
      sopts.clock_fn = config_.clock_fn;
      sopts.source.format = EffectiveCaptureFormatForSource(ccfg);
      if (!startup_field_3d_path.empty()) {
        sopts.field_glb_path = startup_field_3d_path.string();
      }
      const auto* active_cal = ccfg.FindUsableCalibration(
          ccfg.requested_mode.width, ccfg.requested_mode.height);
      slot->calibrated_for_resolution = (active_cal != nullptr);

      PipelineConfig pcfg;
      pcfg.camera_id = slot->camera_id;
      pcfg.camera_name = ccfg.name;
      pcfg.detector = ccfg.detector;
      pcfg.pipeline_stages = ccfg.pipeline_stages;
      pcfg.camera_model =
          active_cal ? active_cal->camera_model
                     : DefaultCameraModelForSize(ccfg.requested_mode.width,
                                                 ccfg.requested_mode.height);
      pcfg.extrinsics = ccfg.extrinsics;
      pcfg.layout = layout_;
      pcfg.calibrated = slot->calibrated_for_resolution;
      pcfg.calibration_reproj_error_px =
          active_cal ? active_cal->reproj_error_px : 0.0;
      pcfg.latency_offset_ms = ccfg.latency_offset_ms;
      if (seeded) {
        pcfg.max_tag_range_m = seeded->max_tag_range_m;
        pcfg.max_reproj_error_px = seeded->max_reproj_error_px;
        pcfg.default_corner_sigma_px = seeded->default_corner_sigma_px;
        pcfg.floor_z_std_m = seeded->floor_z_std_m;
        pcfg.floor_tilt_std_rad = seeded->floor_tilt_std_rad;
        pcfg.mount_angle_std_rad = seeded->mount_angle_std_rad;
        pcfg.mount_translation_std_m = seeded->mount_translation_std_m;
        pcfg.min_xy_std_m = seeded->min_xy_std_m;
        pcfg.min_yaw_std_rad = seeded->min_yaw_std_rad;
      }

      if (config_.sim_truth_provider) {
        const std::string cam_name_for_truth = ccfg.name;
        auto truth_fn = config_.sim_truth_provider;
        sopts.sim_truth_provider =
            [truth_fn, cam_name_for_truth](
                int64_t capture_time_ns) -> SyntheticSimTruth {
          const SimTruthSample s =
              truth_fn(cam_name_for_truth, capture_time_ns);
          return SyntheticSimTruth{
              .active = s.active,
              .robot_pose = s.robot_pose,
              .visible_tag_mask = s.visible_tag_mask,
              .occlusion_active = s.occlusion_active,
              .truth_time_ns = s.truth_time_ns,
          };
        };
      } else if (nt4_adapter_) {
        std::weak_ptr<nt4::NetworkTablesAdapter> weak_nt4 = nt4_adapter_;
        sopts.external_pose_provider =
            [weak_nt4](int64_t capture_time_ns) -> std::optional<Pose3d> {
          if (auto nt4 = weak_nt4.lock()) {
            return nt4->SimRobotPoseAt(capture_time_ns);
          }
          return std::nullopt;
        };
      }
      auto syn = std::make_unique<SyntheticCameraSource>(sopts);
      std::shared_ptr<DetectorBackend> custom_backend;
      if (!sopts.rasterize) {
        std::weak_ptr<CameraSlot> weak_slot = slot;
        custom_backend = std::make_shared<DirectProjectionDetectorBackend>(
            [weak_slot]() -> std::vector<RenderedTagGroundTruth> {
              std::vector<RenderedTagGroundTruth> tags;
              if (auto cam = weak_slot.lock(); cam && cam->runner) {
                cam->runner->WithSource([&](CameraSource* src) {
                  if (auto* s = dynamic_cast<SyntheticCameraSource*>(src)) {
                    tags = s->LatestProjectedTags();
                  }
                });
              }
              return tags;
            });
      }
      slot->runner = CreateCameraRunnerForSlot(
          slot, std::move(pcfg), std::move(syn), slot->config.enabled,
          std::move(custom_backend));

      SyncCameraCalibrationState(slot.get());
      add_camera_slot(std::move(slot));
    }
  } else {
    // Live platform cameras keyed by stable_key (AVFoundation uniqueID / USB port)
    const auto all_devs = config_.enumerate_devices_fn
                              ? config_.enumerate_devices_fn()
                              : EnumerateCaptureDevices();
    std::vector<CaptureDevice> live_devs;
    if (IsPinnedSingleCameraMode(config_)) {
      if (auto matched =
              SelectPinnedCaptureDevice(all_devs, config_.camera_device);
          matched.has_value()) {
        const std::string resolved_key =
            matched->stable_key.empty() ? matched->id : matched->stable_key;
        {
          std::lock_guard lock(config_mu_);
          pinned_camera_key_ = resolved_key;
        }
        live_devs.push_back(std::move(*matched));
      } else {
        // Requested camera is absent at boot (or a direct non-enumerated path):
        // create the single requested slot and bind any matching persisted entry
        // without opening any sibling OS cameras.
        CaptureDevice d;
        d.id = config_.camera_device;
        d.stable_key = config_.camera_device;
        d.name = config_.camera_name;
        if (persisted) {
          for (const auto& [pkey, pentry] : persisted->cameras) {
            if (pkey == config_.camera_device ||
                (!pentry.usb_port.empty() &&
                 pentry.usb_port == config_.camera_device) ||
                (!pentry.name.empty() &&
                 pentry.name == config_.camera_device)) {
              d.stable_key = pkey;
              if (!pentry.name.empty()) d.name = pentry.name;
              if (!pentry.usb_port.empty()) d.usb_port = pentry.usb_port;
              if (pkey != config_.camera_device) {
                std::lock_guard lock(config_mu_);
                pinned_camera_key_ = pkey;
              }
              break;
            }
          }
        }
        live_devs.push_back(std::move(d));
      }
    } else {
      live_devs = all_devs;
    }

    struct ResolvedLiveDevice {
      CaptureDevice dev;
      uint32_t camera_id{0};
      std::string stable_key;
      std::string hardware_id;
    };
    std::vector<ResolvedLiveDevice> resolved_live;
    resolved_live.reserve(live_devs.size());
    std::vector<RebindCandidateDevice> live_rebind_candidates;
    live_rebind_candidates.reserve(live_devs.size());

    std::unordered_set<std::string> used_live_keys;
    std::unordered_set<std::string> seen_live_dev_ids;
    for (const auto& dev : live_devs) {
      std::string base_key = dev.stable_key.empty() ? dev.id : dev.stable_key;
      // Skip exact duplicate enumeration of the same physical device ID.
      if (!dev.id.empty() && !seen_live_dev_ids.insert(dev.id).second &&
          used_live_keys.count(base_key) > 0) {
        continue;
      }

      const uint32_t camera_id =
          next_camera_id_.fetch_add(1, std::memory_order_relaxed);
      if (base_key.empty()) {
        base_key = "camera-" + std::to_string(camera_id);
      }
      std::string unique_key = base_key;
      if (!used_live_keys.insert(unique_key).second) {
        // Two distinct devices reported the same stable_key: disambiguate
        // BEFORE AttachLiveSource / add_camera_slot so camera_by_key_ never
        // overwrites and leaks a running CameraRunner.
        uint32_t suffix = 2;
        do {
          unique_key = base_key + "-" + std::to_string(suffix++);
        } while (!used_live_keys.insert(unique_key).second);
      }
      const std::string hw_id =
          EffectiveCaptureDeviceHardwareId(dev, unique_key);
      live_rebind_candidates.push_back(
          RebindCandidateDevice{unique_key, hw_id});
      resolved_live.push_back(
          ResolvedLiveDevice{dev, camera_id, std::move(unique_key), hw_id});
    }

    // Pass 1: exact stable_key matches against persisted config always win.
    struct MatchedPersistedEntry {
      std::string persisted_key;
      bool port_rebound{false};
    };
    std::unordered_map<size_t, MatchedPersistedEntry> matched_persisted;
    std::vector<RebindCandidateDevice> matched_live_candidates;
    if (persisted) {
      for (size_t i = 0; i < resolved_live.size(); ++i) {
        const auto& rdev = resolved_live[i];
        if (persisted->cameras.find(rdev.stable_key) !=
            persisted->cameras.end()) {
          consumed_persisted_keys.insert(rdev.stable_key);
          matched_persisted.emplace(
              i, MatchedPersistedEntry{rdev.stable_key, false});
          matched_live_candidates.push_back(
              RebindCandidateDevice{rdev.stable_key, rdev.hardware_id});
        }
      }

      // Pass 2: fail-closed 1-to-1 USB port-move rebind for unmatched devices.
      if (!IsPinnedSingleCameraMode(config_)) {
        std::vector<RebindCandidateDevice> offline_saved_candidates;
        for (const auto& [pkey, pentry] : persisted->cameras) {
          if (consumed_persisted_keys.count(pkey) > 0) continue;
          offline_saved_candidates.push_back(RebindCandidateDevice{
              pkey, vision::EffectiveCameraHardwareId(pentry)});
        }
        for (size_t i = 0; i < resolved_live.size(); ++i) {
          if (matched_persisted.find(i) != matched_persisted.end()) continue;
          const auto& rdev = resolved_live[i];
          const auto rebound_key = vision::FindUniqueRebindCandidate(
              rdev.hardware_id, live_rebind_candidates,
              matched_live_candidates, offline_saved_candidates);
          if (!rebound_key.has_value()) continue;
          consumed_persisted_keys.insert(*rebound_key);
          matched_persisted.emplace(
              i, MatchedPersistedEntry{*rebound_key, true});
          matched_live_candidates.push_back(
              RebindCandidateDevice{rdev.stable_key, rdev.hardware_id});
          offline_saved_candidates.erase(
              std::remove_if(offline_saved_candidates.begin(),
                             offline_saved_candidates.end(),
                             [&](const RebindCandidateDevice& c) {
                               return c.stable_key == *rebound_key;
                             }),
              offline_saved_candidates.end());
        }
      }
    }

    for (size_t i = 0; i < resolved_live.size(); ++i) {
      const auto& rdev = resolved_live[i];
      const auto& dev = rdev.dev;
      auto slot = std::make_shared<CameraSlot>();
      slot->camera_id = rdev.camera_id;
      slot->stable_key = rdev.stable_key;
      slot->last_reopen_ns = start_time_ns_;

      CameraConfigEntry ccfg;
      if (auto mit = matched_persisted.find(i);
          persisted && mit != matched_persisted.end()) {
        const auto& m = mit->second;
        ccfg = persisted->cameras.at(m.persisted_key);
        ccfg.stable_key = slot->stable_key;
        if (m.port_rebound) {
          ccfg.usb_port =
              dev.usb_port.empty() ? slot->stable_key : dev.usb_port;
          slot->port_swapped = true;
        } else if (ccfg.usb_port.empty()) {
          ccfg.usb_port =
              dev.usb_port.empty() ? slot->stable_key : dev.usb_port;
        }
        if (!rdev.hardware_id.empty()) {
          ccfg.hardware_id = rdev.hardware_id;
        }
      } else {
        ccfg.stable_key = slot->stable_key;
        ccfg.name = dev.name.empty()
                        ? ("camera-" + std::to_string(slot->camera_id + 1))
                        : dev.name;
        ccfg.usb_port = dev.usb_port.empty() ? slot->stable_key : dev.usb_port;
        ccfg.hardware_id = rdev.hardware_id;
        ccfg.enabled = true;
        ccfg.requested_mode = CameraMode{config_.width, config_.height,
                                         config_.fps, PixelFormat::kGray8};
        ccfg.detector.backend = "auto";
        ccfg.stream = StreamSettings{.max_fps = kInitialStreamMaxFps,
                                     .scale = kInitialStreamScale,
                                     .quality = kInitialStreamQuality,
                                     .enabled = true};
        ccfg.extrinsics = std::nullopt;
        ccfg.extrinsics_error = "camera mount extrinsics not configured";
      }
      slot->config = ccfg;
      const auto* active_cal = ccfg.FindUsableCalibration(
          ccfg.requested_mode.width, ccfg.requested_mode.height);
      slot->calibrated_for_resolution = (active_cal != nullptr);

      PipelineConfig pcfg;
      pcfg.camera_id = slot->camera_id;
      pcfg.camera_name = ccfg.name;
      pcfg.detector = ccfg.detector;
      pcfg.pipeline_stages = ccfg.pipeline_stages;
      pcfg.camera_model =
          active_cal ? active_cal->camera_model
                     : DefaultCameraModelForSize(ccfg.requested_mode.width,
                                                 ccfg.requested_mode.height);
      pcfg.extrinsics = ccfg.extrinsics;
      pcfg.layout = layout_;
      pcfg.calibrated = slot->calibrated_for_resolution;
      pcfg.calibration_reproj_error_px =
          active_cal ? active_cal->reproj_error_px : 0.0;
      pcfg.latency_offset_ms = ccfg.latency_offset_ms;
      slot->runner = CreateCameraRunnerForSlot(
          slot, std::move(pcfg), nullptr, ccfg.enabled);

      AttachLiveSource(slot, dev);
      add_camera_slot(std::move(slot));
    }
  }

  // Preserve configured persisted cameras that are currently absent at boot so
  // their saved calibrations/extrinsics are surfaced in UI and never lost on
  // Save. Unconfigured bench-test leftovers (no extrinsics, no calibrations)
  // are auto-pruned when offline at boot. In explicit single-camera
  // `--camera <device>` mode, keep unselected persisted cameras out-of-band so
  // Save preserves them without surfacing or opening sibling cameras.
  if (persisted && !replay_mode) {
    const bool pinned_single = IsPinnedSingleCameraMode(config_);
    for (const auto& [pkey, pentry] : persisted->cameras) {
      if (consumed_persisted_keys.count(pkey) > 0) continue;
      bool exists = false;
      {
        std::lock_guard lock(config_mu_);
        exists = (camera_by_key_.find(pkey) != camera_by_key_.end());
        if (!exists && pinned_single) {
          preserved_unselected_cameras_[pkey] = pentry;
        }
      }
      if (exists || pinned_single) continue;
      if (!vision::IsCameraEntryConfigured(pentry)) {
        std::lock_guard lock(config_mu_);
        ClearExtrinsicsWarningsLocked(pkey);
        ClearPipelineStagesWarningsLocked(pkey);
        continue;
      }

      auto slot = std::make_shared<CameraSlot>();
      slot->camera_id = next_camera_id_.fetch_add(1, std::memory_order_relaxed);
      slot->stable_key = pkey;
      slot->last_reopen_ns = start_time_ns_;
      slot->persisted_offline = true;
      slot->physically_present = false;
      slot->config = pentry;
      slot->config.stable_key = pkey;
      const auto* active_cal = pentry.FindUsableCalibration(
          pentry.requested_mode.width, pentry.requested_mode.height);
      slot->calibrated_for_resolution = (active_cal != nullptr);

      PipelineConfig pcfg;
      pcfg.camera_id = slot->camera_id;
      pcfg.camera_name = pentry.name;
      pcfg.detector = pentry.detector;
      pcfg.pipeline_stages = pentry.pipeline_stages;
      pcfg.camera_model =
          active_cal ? active_cal->camera_model
                     : DefaultCameraModelForSize(pentry.requested_mode.width,
                                                 pentry.requested_mode.height);
      pcfg.extrinsics = pentry.extrinsics;
      pcfg.layout = layout_;
      pcfg.calibrated = slot->calibrated_for_resolution;
      pcfg.calibration_reproj_error_px =
          active_cal ? active_cal->reproj_error_px : 0.0;
      pcfg.latency_offset_ms = pentry.latency_offset_ms;
      slot->runner = CreateCameraRunnerForSlot(
          slot, std::move(pcfg), nullptr, false);

      add_camera_slot(std::move(slot));
    }
  }

  // In live mode with host-seeded cameras (e.g. talOS vision.toml), ensure
  // every configured logical camera exists as a slot seeded with its checked-in
  // extrinsics/intrinsics/solver defaults if not already matched to a live OS
  // camera, overlaying any runtime persisted config.
  if (!replay_mode && !effective_demo_mode &&
      config_.camera_device != "synthetic" && !config_.seeded_cameras.empty()) {
    for (const auto& sc : config_.seeded_cameras) {
      const std::string skey =
          sc.stable_key.empty() ? ("seeded:" + sc.name) : sc.stable_key;
      bool matched_existing = false;
      {
        std::lock_guard lock(config_mu_);
        if (camera_by_key_.find(skey) != camera_by_key_.end()) {
          matched_existing = true;
        } else {
          for (const auto& existing : cameras_) {
            std::lock_guard elk(existing->mu);
            if (existing->config.name == sc.name ||
                (!sc.device.empty() &&
                 (existing->stable_key == sc.device ||
                  existing->config.usb_port == sc.device))) {
              matched_existing = true;
              break;
            }
          }
        }
      }
      if (matched_existing) continue;

      auto slot = std::make_shared<CameraSlot>();
      slot->camera_id = next_camera_id_.fetch_add(1, std::memory_order_relaxed);
      slot->stable_key = skey;
      slot->last_reopen_ns = start_time_ns_;
      slot->persisted_offline = true;
      slot->physically_present = false;

      CameraConfigEntry ccfg;
      ccfg.stable_key = skey;
      ccfg.name = sc.name;
      ccfg.usb_port = sc.device.empty() ? skey : sc.device;
      ccfg.enabled = true;
      ccfg.requested_mode = CameraMode{
          sc.width > 0 ? sc.width : config_.width,
          sc.height > 0 ? sc.height : config_.height,
          sc.fps > 0.0 ? sc.fps : config_.fps,
          PixelFormat::kGray8,
      };
      ccfg.detector = sc.detector;
      ccfg.stream = StreamSettings{.max_fps = kInitialStreamMaxFps,
                                   .scale = kInitialStreamScale,
                                   .quality = kInitialStreamQuality,
                                   .enabled = true};
      ccfg.extrinsics = sc.extrinsics;
      ccfg.latency_offset_ms = sc.latency_offset_ms;
      if (sc.has_camera_model) {
        const auto res_key = CameraConfigEntry::ResolutionKey(
            ccfg.requested_mode.width, ccfg.requested_mode.height);
        CalibrationRecord cal_rec;
        cal_rec.camera_model = sc.camera_model;
        cal_rec.reproj_error_px = kUnknownReprojErrorPx;
        cal_rec.quality_label = "Unknown";
        cal_rec.imported = true;
        ccfg.calibrations[res_key] = std::move(cal_rec);
      }
      if (persisted) {
        if (auto pit = persisted->cameras.find(skey);
            pit != persisted->cameras.end()) {
          ccfg = pit->second;
          ccfg.stable_key = skey;
        }
      }

      slot->config = ccfg;
      const auto* active_cal = ccfg.FindUsableCalibration(
          ccfg.requested_mode.width, ccfg.requested_mode.height);
      slot->calibrated_for_resolution = (active_cal != nullptr);

      PipelineConfig pcfg;
      pcfg.camera_id = slot->camera_id;
      pcfg.camera_name = ccfg.name;
      pcfg.detector = ccfg.detector;
      pcfg.pipeline_stages = ccfg.pipeline_stages;
      pcfg.camera_model =
          active_cal ? active_cal->camera_model
                     : DefaultCameraModelForSize(ccfg.requested_mode.width,
                                                 ccfg.requested_mode.height);
      pcfg.extrinsics = ccfg.extrinsics;
      pcfg.layout = layout_;
      pcfg.calibrated = slot->calibrated_for_resolution;
      pcfg.calibration_reproj_error_px =
          active_cal ? active_cal->reproj_error_px : 0.0;
      pcfg.latency_offset_ms = ccfg.latency_offset_ms;
      pcfg.max_tag_range_m = sc.max_tag_range_m;
      pcfg.max_reproj_error_px = sc.max_reproj_error_px;
      pcfg.default_corner_sigma_px = sc.default_corner_sigma_px;
      pcfg.floor_z_std_m = sc.floor_z_std_m;
      pcfg.floor_tilt_std_rad = sc.floor_tilt_std_rad;
      pcfg.mount_angle_std_rad = sc.mount_angle_std_rad;
      pcfg.mount_translation_std_m = sc.mount_translation_std_m;
      pcfg.min_xy_std_m = sc.min_xy_std_m;
      pcfg.min_yaw_std_rad = sc.min_yaw_std_rad;

      slot->runner =
          CreateCameraRunnerForSlot(slot, std::move(pcfg), nullptr, false);
      add_camera_slot(std::move(slot));
    }
  }

  // Record clean baseline hash for unsaved-changes tracking. If boot-time USB
  // port auto-rebind remapped any persisted camera key in memory, hash the
  // persisted disk config so `unsaved_changes` accurately reflects that the new
  // USB bus key has not yet been written to disk.
  {
    std::lock_guard lock(config_mu_);
    bool any_boot_port_rebound = false;
    for (const auto& cam : cameras_) {
      if (!cam) continue;
      std::lock_guard lk(cam->mu);
      if (cam->port_swapped) {
        any_boot_port_rebound = true;
        break;
      }
    }
    if (persisted && any_boot_port_rebound) {
      saved_config_hash_ = ConfigContentHash(*persisted);
    } else {
      saved_config_hash_ = ConfigContentHash(BuildVisionConfigLocked());
    }
  }

  // 5. Bind HTTP + WebSocket listening socket (when enabled)
  if (config_.enable_http_server) {
    if (::pipe(accept_wakeup_fds_) == 0) {
      for (int fd : accept_wakeup_fds_) {
        const int fl = ::fcntl(fd, F_GETFL, 0);
        if (fl >= 0) ::fcntl(fd, F_SETFL, fl | O_NONBLOCK);
        const int fdfl = ::fcntl(fd, F_GETFD, 0);
        if (fdfl >= 0) ::fcntl(fd, F_SETFD, fdfl | FD_CLOEXEC);
      }
    } else {
      accept_wakeup_fds_[0] = -1;
      accept_wakeup_fds_[1] = -1;
    }

    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) {
      Stop();
      return false;
    }
    {
      const int fdfl = ::fcntl(listen_fd_, F_GETFD, 0);
      if (fdfl >= 0) ::fcntl(listen_fd_, F_SETFD, fdfl | FD_CLOEXEC);
    }
    int one = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    {
      const int lfl = ::fcntl(listen_fd_, F_GETFL, 0);
      if (lfl >= 0) ::fcntl(listen_fd_, F_SETFL, lfl | O_NONBLOCK);
    }
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(config_.port);
    if (config_.bind_address.empty() || config_.bind_address == "0.0.0.0") {
      addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, config_.bind_address.c_str(),
                           &addr.sin_addr) != 1) {
      std::fprintf(stderr, "ERROR: Invalid bind_address '%s'\n",
                   config_.bind_address.c_str());
      ::close(listen_fd_);
      listen_fd_ = -1;
      Stop();
      return false;
    }
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(listen_fd_, kListenBacklog) != 0) {
      ::close(listen_fd_);
      listen_fd_ = -1;
      Stop();
      return false;
    }
    socklen_t alen = sizeof(addr);
    if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
      bound_port_.store(ntohs(addr.sin_port), std::memory_order_release);
    }
  } else {
    bound_port_.store(0, std::memory_order_release);
  }

  // 6. Start camera runners FIRST so live/demo/replay sources connect before
  //    SyncNt4Health() populates authoritative camera health sets prior to
  //    nt4_adapter_->Start(), then start fusion, hotplug, accept, and WS loops.
  for (auto& cam : SnapshotCameras()) {
    bool offline = false;
    {
      std::lock_guard lk(cam->mu);
      offline = cam->persisted_offline;
    }
    if (cam->runner && !offline && !cam->runner->IsRunning()) {
      cam->runner->Start();
    }
  }
  {
    std::lock_guard nt4_lk(nt4_reconfig_mu_);
    SyncNt4Health();
    if (nt_cfg.enabled && nt4_adapter_) {
      nt4_adapter_->Start();
    }
  }
  fusion_thread_ = std::thread([this]() { FusionAndNtLoop(); });
  if (!replay_mode && !effective_demo_mode &&
      config_.camera_device != "synthetic") {
    hotplug_thread_ = std::thread([this]() { HotplugLoop(); });
  }
  if (config_.enable_http_server) {
    accept_thread_ = std::thread([this]() { AcceptLoop(); });
    broadcast_thread_ = std::thread([this]() { BroadcastLoop(); });
  }
  return true;
}

void VisionServer::WakeFusionLoop() noexcept {
  if (worker_deps_) {
    worker_deps_->WakeFusionLoop();
  }
}

void VisionServer::WakeAcceptLoop() noexcept {
  if (accept_wakeup_fds_[1] >= 0) {
    const uint8_t b = 1;
    (void)::write(accept_wakeup_fds_[1], &b, 1);
  }
}

void VisionServer::Stop() {
  {
    std::lock_guard slk(stop_mu_);
    if (!running_.exchange(false)) return;
    stopping_.store(true, std::memory_order_release);
  }
  stop_cv_.notify_all();
  if (catalog_downloader_) catalog_downloader_->Cancel();
  WakeFusionLoop();
  WakeAcceptLoop();
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
  }
  if (accept_thread_.joinable()) accept_thread_.join();

  if (listen_fd_ >= 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
  }
  for (int& fd : accept_wakeup_fds_) {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }

  // Unblock every active HTTP client FD with shutdown(SHUT_RDWR) and join all
  // HTTP worker threads FIRST before snapshotting/stopping CameraRunners so no
  // /api/cameras/rescan worker can add a new unstopped slot after snapshot.
  std::vector<std::shared_ptr<HttpWorker>> workers_to_join;
  {
    std::lock_guard lk(http_workers_mu_);
    for (int cfd : active_http_fds_) {
      if (cfd >= 0) ::shutdown(cfd, SHUT_RDWR);
    }
    workers_to_join.swap(http_workers_);
  }
  for (auto& w : workers_to_join) {
    if (w && w->thread.joinable()) w->thread.join();
  }
  if (catalog_downloader_) catalog_downloader_->Stop();

  // Signal all CameraRunners to stop non-blockingly before joining server
  // worker threads so no worker can wait on camera state during shutdown.
  for (auto& cam : SnapshotCameras()) {
    if (cam && cam->runner) {
      cam->runner->RequestStop();
    }
  }

  if (hotplug_thread_.joinable()) hotplug_thread_.join();
  if (fusion_thread_.joinable()) fusion_thread_.join();
  if (broadcast_thread_.joinable()) broadcast_thread_.join();

  auto cams = SnapshotCameras();
  const int stop_timeout_ms =
      std::clamp(config_.camera_stop_timeout_ms, vision::kMinCameraStopTimeoutMs,
                 vision::kMaxCameraStopTimeoutMs);
  for (auto& cam : cams) {
    if (cam && cam->runner) {
      cam->runner->Stop(stop_timeout_ms);
    }
  }

  if (worker_deps_) {
    std::lock_guard dlk(worker_deps_->mu);
    worker_deps_->alive = false;
    worker_deps_->nt4.reset();
    worker_deps_->external_transport.reset();
    worker_deps_->recorder.reset();
    worker_deps_->match_recorder.reset();
    worker_deps_->fused_pose_history.reset();
    worker_deps_->slam_mapper.reset();
  }

  if (match_recorder_) {
    match_recorder_->Stop();
  }

  if (nt4_adapter_) {
    std::lock_guard nt4_lk(nt4_reconfig_mu_);
    nt4_adapter_->Stop();
  }

  {
    std::lock_guard lock(ws_mu_);
    for (auto& c : ws_clients_) {
      if (c && c->fd >= 0) {
        ::shutdown(c->fd, SHUT_RDWR);
        ::close(c->fd);
        c->fd = -1;
      }
    }
    ws_clients_.clear();
    has_ws_clients_.store(false, std::memory_order_release);
  }
}

std::vector<std::shared_ptr<VisionServer::CameraSlot>>
VisionServer::SnapshotCameras() const {
  std::lock_guard lock(config_mu_);
  return cameras_;
}

std::shared_ptr<VisionServer::CameraSlot> VisionServer::FindCamera(
    const std::string& key_or_index) const {
  std::lock_guard lock(config_mu_);
  auto it = camera_by_key_.find(key_or_index);
  if (it != camera_by_key_.end()) return it->second;
  for (const auto& cam : cameras_) {
    std::lock_guard lk(cam->mu);
    if (cam->config.name == key_or_index) return cam;
  }
  if (!key_or_index.empty() &&
      std::all_of(key_or_index.begin(), key_or_index.end(),
                  [](unsigned char c) { return std::isdigit(c) != 0; })) {
    try {
      const size_t idx = std::stoul(key_or_index);
      if (idx < cameras_.size()) return cameras_[idx];
    } catch (...) {
    }
  }
  return nullptr;
}

bool VisionServer::IsCameraNameStillInUse(const std::string& name) const {
  if (name.empty()) return false;
  const auto cams = SnapshotCameras();
  for (const auto& c : cams) {
    if (!c) continue;
    std::lock_guard lk(c->mu);
    if (c->config.enabled && !c->persisted_offline && c->config.name == name) {
      return true;
    }
  }
  return false;
}

void VisionServer::RescanLiveCameras(bool force_reopen,
                                     bool allow_topology_changes) {
  std::lock_guard topo_lock(rescan_mu_);
  if (stopping_.load(std::memory_order_acquire)) return;
  if (!config_.replay_dir.empty() || config_.demo_mode ||
      config_.camera_device == "synthetic") {
    return;
  }
  const auto all_devs = config_.enumerate_devices_fn
                            ? config_.enumerate_devices_fn()
                            : EnumerateCaptureDevices();
  if (stopping_.load(std::memory_order_acquire)) return;

  const bool pinned_single = IsPinnedSingleCameraMode(config_);
  std::vector<CaptureDevice> devs;
  if (pinned_single) {
    std::string pinned_key;
    {
      std::lock_guard lock(config_mu_);
      pinned_key = pinned_camera_key_;
    }
    auto matched = SelectPinnedCaptureDevice(all_devs, config_.camera_device,
                                             pinned_key);
    if (!matched.has_value() && pinned_key.empty()) {
      // Fallback for direct paths (e.g., Linux /dev/v4l/by-id/...) whose
      // opened source resolved a canonical stable_key or usb_port.
      for (const auto& cam : SnapshotCameras()) {
        if (!cam || !cam->runner) continue;
        std::string src_key;
        std::string src_usb;
        cam->runner->WithSourceSnapshot([&](CameraSource* src) {
          if (src) {
            src_key = src->stable_key();
            src_usb = src->usb_port();
          }
        });
        if (!src_key.empty()) {
          matched = SelectPinnedCaptureDevice(all_devs, src_key);
        }
        if (!matched.has_value() && !src_usb.empty()) {
          matched = SelectPinnedCaptureDevice(all_devs, src_usb);
        }
        if (matched.has_value()) break;
      }
    }
    if (matched.has_value()) {
      devs.push_back(std::move(*matched));
    }
  } else {
    devs = all_devs;
  }

  const int64_t now_ns = NowNs();
  const int stop_timeout_ms =
      std::clamp(config_.camera_stop_timeout_ms, vision::kMinCameraStopTimeoutMs,
                 vision::kMaxCameraStopTimeoutMs);

  struct ResolvedRescanDevice {
    CaptureDevice dev;
    std::string stable_key;
    std::string hardware_id;
  };
  std::vector<ResolvedRescanDevice> resolved_devs;
  resolved_devs.reserve(devs.size());
  std::unordered_set<std::string> present_keys;
  present_keys.reserve(devs.size() * 2 + 2);
  std::vector<RebindCandidateDevice> live_rebind_candidates;
  live_rebind_candidates.reserve(devs.size());
  {
    // Disambiguate distinct devices sharing a stable_key identically to Start()
    // so multi-camera rigs with duplicate/empty USB bus strings keep stable
    // key-2/key-3 identities across rescans and hotplug events.
    std::unordered_set<std::string> used_keys;
    std::unordered_set<std::string> seen_dev_ids;
    for (const auto& dev : devs) {
      std::string base_key = dev.stable_key.empty() ? dev.id : dev.stable_key;
      if (base_key.empty()) continue;
      if (!dev.id.empty() && !seen_dev_ids.insert(dev.id).second &&
          used_keys.count(base_key) > 0) {
        continue;
      }
      std::string unique_key = base_key;
      if (!used_keys.insert(unique_key).second) {
        uint32_t suffix = 2;
        do {
          unique_key = base_key + "-" + std::to_string(suffix++);
        } while (!used_keys.insert(unique_key).second);
      }
      const std::string hw_id =
          EffectiveCaptureDeviceHardwareId(dev, unique_key);
      present_keys.insert(unique_key);
      if (!dev.id.empty()) present_keys.insert(dev.id);
      live_rebind_candidates.push_back(
          RebindCandidateDevice{unique_key, hw_id});
      resolved_devs.push_back(
          ResolvedRescanDevice{dev, std::move(unique_key), hw_id});
    }
  }
  if (pinned_single && !resolved_devs.empty()) {
    std::lock_guard lock(config_mu_);
    if (camera_by_key_.find(config_.camera_device) != camera_by_key_.end()) {
      present_keys.insert(config_.camera_device);
    }
  }

  // Give the camera backend's own capture-stall watchdog & backoff reconnect
  // thread room to recover before background hotplug forces a Stop/Start.
  bool changed = false;
  bool health_changed = false;

  // Handle vanished physical devices FIRST so disappeared USB handles are
  // cleanly released before opening newly-appeared ports and so a single-tick
  // port move makes the vanished slot immediately eligible for 1-to-1 rebind.
  const auto existing_cams = SnapshotCameras();
  for (const auto& cam : existing_cams) {
    if (stopping_.load(std::memory_order_acquire)) return;
    if (!cam || !cam->runner) continue;
    bool persisted_offline = false;
    {
      std::lock_guard lk(cam->mu);
      persisted_offline = cam->persisted_offline;
    }
    if (persisted_offline) continue;

    const auto rstats = cam->runner->GetStats();
    const bool has_source = rstats.has_source;
    const std::string& src_device_id = rstats.device_id;
    const bool still_present =
        present_keys.count(cam->stable_key) > 0 ||
        (!src_device_id.empty() && present_keys.count(src_device_id) > 0);
    if (still_present) continue;

    {
      std::lock_guard lk(cam->mu);
      cam->physically_present = false;
    }
    if (has_source) {
      cam->runner->DetachSource(stop_timeout_ms);
      ResetCameraQuarantineStreak(cam->stable_key);
      PublishCameraUnhealthyToNt4(
          cam, worker_deps_, "Camera disconnected or dropped off the USB bus.");
      health_changed = true;
      changed = true;
    }
  }

  // Pass 1: exact stable_key (or pinned-single placeholder) matches always win
  // before evaluating fail-closed 1-to-1 port-move rebinds.
  std::vector<ResolvedRescanDevice> unmatched_devs;
  std::unordered_set<std::string> matched_live_keys;
  std::vector<RebindCandidateDevice> matched_live_candidates;

  for (const auto& rdev : resolved_devs) {
    if (stopping_.load(std::memory_order_acquire)) return;
    const auto& dev = rdev.dev;
    const std::string& key = rdev.stable_key;
    if (key.empty()) continue;

    std::shared_ptr<CameraSlot> existing;
    {
      std::lock_guard lock(config_mu_);
      if (stopping_.load(std::memory_order_acquire)) return;
      auto it = camera_by_key_.find(key);
      if (it != camera_by_key_.end()) {
        existing = it->second;
      } else if (pinned_single) {
        // Pinned camera was absent at startup (placeholder slot keyed by
        // config_.camera_device) and has now been enumerated: reuse that
        // single slot rather than creating a duplicate camera entry.
        auto pit = camera_by_key_.find(config_.camera_device);
        if (pit != camera_by_key_.end()) {
          existing = pit->second;
        }
      }
      if (pinned_single && pinned_camera_key_.empty()) {
        pinned_camera_key_ = key;
      }
    }

    if (!existing) {
      unmatched_devs.push_back(rdev);
      continue;
    }

    present_keys.insert(existing->stable_key);
    matched_live_keys.insert(existing->stable_key);
    const std::string& eff_hw_id = rdev.hardware_id;
    {
      std::lock_guard lk(existing->mu);
      existing->physically_present = true;
      const std::string slot_hw_id =
          !eff_hw_id.empty() ? eff_hw_id
                             : vision::EffectiveCameraHardwareId(existing->config);
      matched_live_candidates.push_back(
          RebindCandidateDevice{existing->stable_key, slot_hw_id});
    }

    bool need_attach = false;
    bool need_reopen = false;
    const auto rstats =
        existing->runner ? existing->runner->GetStats() : CameraRunnerStats{};
    const bool has_source = rstats.has_source;
    const std::string& current_src_id = rstats.device_id;
    {
      std::lock_guard lk(existing->mu);
      if (existing->persisted_offline || !has_source) {
        need_attach = true;
      } else if (existing->config.enabled) {
        const CameraFault fault = rstats.fault;
        const bool connected = rstats.connected;
        const bool non_recoverable_os_fault =
            (fault == CameraFault::kPermissionDenied ||
             fault == CameraFault::kDeviceInUse);
        const bool has_post_reopen_frame =
            rstats.frames_captured > 0 && rstats.last_frame_rx_ns > 0 &&
            rstats.last_frame_rx_ns >= existing->last_reopen_ns;
        const int64_t ref_ns =
            has_post_reopen_frame
                ? rstats.last_frame_rx_ns
                : std::max(rstats.started_ns, existing->last_reopen_ns);
        const double age_ms =
            (ref_ns > 0 && now_ns > ref_ns)
                ? static_cast<double>(now_ns - ref_ns) * vision::kMsPerNs
                : 0.0;
        const double stale_threshold_ms =
            std::max(kLiveStallMinThresholdMs,
                     kLiveStallExposureMultiplier *
                         existing->config.controls.exposure_ms);
        const bool stream_stalled =
            !non_recoverable_os_fault && age_ms > stale_threshold_ms;
        const int64_t cooldown_ref_ns =
            std::max(rstats.started_ns, existing->last_reopen_ns);
        const bool cooldown_elapsed =
            (now_ns - cooldown_ref_ns) >= kReopenCooldownNs;
        const bool placeholder_resolved =
            pinned_single && !connected && !dev.id.empty() &&
            current_src_id != dev.id;
        // Never fight an in-flight backend recovery/start unless forced or
        // recovery has exceeded the bounded grace window, and never spin-reopen
        // permanent OS permission / device-in-use faults.
        const double max_recovery_grace_ms =
            static_cast<double>(kDefaultMaxRecoveryGraceNs) * vision::kMsPerNs;
        const bool recovery_grace_exceeded =
            (!connected || stream_stalled) && age_ms > max_recovery_grace_ms;
        const bool backend_busy_recovering =
            !force_reopen && !recovery_grace_exceeded &&
            (rstats.recovering || rstats.starting);
        if (placeholder_resolved ||
            (!backend_busy_recovering && !non_recoverable_os_fault &&
             (fault == CameraFault::kBusDropped || !connected ||
              stream_stalled) &&
             (force_reopen || cooldown_elapsed))) {
          need_reopen = true;
        }
      }
    }
    if ((need_attach || need_reopen) &&
        !stopping_.load(std::memory_order_acquire)) {
      // Re-verify slot membership under config_mu_ before attaching so a
      // deleted slot can never leak a restarted runner.
      bool still_registered = false;
      {
        std::lock_guard lock(config_mu_);
        if (!stopping_.load(std::memory_order_acquire)) {
          auto it = camera_by_key_.find(existing->stable_key);
          still_registered =
              (it != camera_by_key_.end() && it->second == existing);
        }
      }
      if (still_registered) {
        {
          std::lock_guard lk(existing->mu);
          if (!dev.usb_port.empty() &&
              (existing->config.usb_port.empty() ||
               existing->config.usb_port == config_.camera_device)) {
            existing->config.usb_port = dev.usb_port;
          }
          if (need_attach && existing->config.hardware_id.empty() &&
              !eff_hw_id.empty()) {
            existing->config.hardware_id = eff_hw_id;
          }
        }
        AttachLiveSource(existing, dev);
        health_changed = true;
        changed = true;
      }
    }
  }

  // Pass 2: unmatched live devices attempt fail-closed 1-to-1 port-move rebind
  // against offline saved slots before falling back to fresh adoption. Skipped
  // when `allow_topology_changes == false` (e.g. Match Lock active during
  // background hotplug) so same-port USB recovery still works while topology
  // mutations stay locked out.
  std::vector<RebindCandidateDevice> offline_saved_candidates;
  if (allow_topology_changes && !unmatched_devs.empty() && !pinned_single) {
    std::lock_guard lock(config_mu_);
    if (stopping_.load(std::memory_order_acquire)) return;
    for (const auto& cam : cameras_) {
      if (!cam) continue;
      if (matched_live_keys.count(cam->stable_key) > 0 ||
          present_keys.count(cam->stable_key) > 0) {
        continue;
      }
      std::lock_guard lk(cam->mu);
      offline_saved_candidates.push_back(RebindCandidateDevice{
          cam->stable_key, vision::EffectiveCameraHardwareId(cam->config)});
    }
  }

  for (const auto& rdev :
       allow_topology_changes ? unmatched_devs
                              : std::vector<ResolvedRescanDevice>{}) {
    if (stopping_.load(std::memory_order_acquire)) return;
    const auto& dev = rdev.dev;
    const std::string& key = rdev.stable_key;
    if (key.empty()) continue;
    const std::string& eff_hw_id = rdev.hardware_id;

    std::optional<std::string> rebind_from_key;
    if (!pinned_single) {
      rebind_from_key = vision::FindUniqueRebindCandidate(
          eff_hw_id, live_rebind_candidates, matched_live_candidates,
          offline_saved_candidates);
    }

    FieldLayout layout_copy;
    std::shared_ptr<CameraSlot> old_slot;
    std::optional<CameraConfigEntry> rebound_entry;
    std::optional<CameraConfigEntry> preserved_entry;
    {
      std::lock_guard lock(config_mu_);
      if (stopping_.load(std::memory_order_acquire)) return;
      if (camera_by_key_.find(key) != camera_by_key_.end()) continue;
      layout_copy = layout_;
      if (rebind_from_key.has_value()) {
        if (auto oit = camera_by_key_.find(*rebind_from_key);
            oit != camera_by_key_.end()) {
          old_slot = oit->second;
          std::lock_guard olk(old_slot->mu);
          rebound_entry = old_slot->config;
        }
      }
      if (!rebound_entry.has_value()) {
        auto pres_it = preserved_unselected_cameras_.find(key);
        if (pres_it != preserved_unselected_cameras_.end()) {
          preserved_entry = pres_it->second;
        }
      }
    }

    auto slot = std::make_shared<CameraSlot>();
    slot->camera_id = next_camera_id_.fetch_add(1, std::memory_order_relaxed);
    slot->stable_key = key;
    slot->last_reopen_ns = NowNs();

    CameraConfigEntry ccfg;
    if (rebound_entry.has_value()) {
      ccfg = std::move(*rebound_entry);
      ccfg.stable_key = key;
      ccfg.usb_port = dev.usb_port.empty() ? key : dev.usb_port;
      if (!eff_hw_id.empty()) ccfg.hardware_id = eff_hw_id;
      slot->persisted_offline = false;
      slot->port_swapped = true;
    } else if (preserved_entry.has_value()) {
      ccfg = std::move(*preserved_entry);
      ccfg.stable_key = key;
      if (ccfg.usb_port.empty()) {
        ccfg.usb_port = dev.usb_port.empty() ? key : dev.usb_port;
      }
      if (!eff_hw_id.empty()) ccfg.hardware_id = eff_hw_id;
    } else {
      ccfg.stable_key = key;
      ccfg.name = dev.name.empty()
                      ? ("camera-" + std::to_string(slot->camera_id + 1))
                      : dev.name;
      ccfg.usb_port = dev.usb_port.empty() ? key : dev.usb_port;
      ccfg.hardware_id = eff_hw_id;
      ccfg.enabled = true;
      ccfg.requested_mode = CameraMode{config_.width, config_.height,
                                       config_.fps, PixelFormat::kGray8};
      ccfg.detector.backend = "auto";
      ccfg.stream = StreamSettings{.max_fps = kInitialStreamMaxFps,
                                   .scale = kInitialStreamScale,
                                   .quality = kInitialStreamQuality,
                                   .enabled = true};
      ccfg.extrinsics = std::nullopt;
      ccfg.extrinsics_error = "camera mount extrinsics not configured";
    }
    slot->config = ccfg;
    const auto* active_cal = ccfg.FindUsableCalibration(
        ccfg.requested_mode.width, ccfg.requested_mode.height);
    slot->calibrated_for_resolution = (active_cal != nullptr);

    PipelineConfig pcfg;
    pcfg.camera_id = slot->camera_id;
    pcfg.camera_name = ccfg.name;
    pcfg.detector = ccfg.detector;
    pcfg.pipeline_stages = ccfg.pipeline_stages;
    pcfg.camera_model =
        active_cal ? active_cal->camera_model
                   : DefaultCameraModelForSize(ccfg.requested_mode.width,
                                               ccfg.requested_mode.height);
    pcfg.extrinsics = ccfg.extrinsics;
    pcfg.layout = layout_copy;
    pcfg.calibrated = slot->calibrated_for_resolution;
    pcfg.calibration_reproj_error_px =
        active_cal ? active_cal->reproj_error_px : 0.0;
    pcfg.latency_offset_ms = ccfg.latency_offset_ms;
    slot->runner = CreateCameraRunnerForSlot(
        slot, std::move(pcfg), nullptr, ccfg.enabled);

    AttachLiveSource(slot, dev);
    bool inserted = false;
    std::shared_ptr<CameraSlot> replaced_old_slot;
    {
      std::lock_guard lock(config_mu_);
      if (!stopping_.load(std::memory_order_acquire) &&
          camera_by_key_.find(slot->stable_key) == camera_by_key_.end()) {
        if (old_slot && rebind_from_key.has_value()) {
          if (auto oit = camera_by_key_.find(*rebind_from_key);
              oit != camera_by_key_.end() && oit->second == old_slot) {
            replaced_old_slot = std::move(oit->second);
            camera_by_key_.erase(oit);
            ClearExtrinsicsWarningsLocked(*rebind_from_key);
            ClearPipelineStagesWarningsLocked(*rebind_from_key);
          }
          camera_by_key_.emplace(slot->stable_key, slot);
          if (replaced_old_slot) {
            auto vec_it = std::find(cameras_.begin(), cameras_.end(),
                                    replaced_old_slot);
            if (vec_it != cameras_.end()) {
              *vec_it = slot;
            } else {
              cameras_.push_back(slot);
            }
          } else {
            cameras_.push_back(slot);
          }
        } else {
          camera_by_key_.emplace(slot->stable_key, slot);
          cameras_.push_back(slot);
          preserved_unselected_cameras_.erase(slot->stable_key);
        }
        inserted = true;
      }
    }
    if (!inserted) {
      if (slot->runner) {
        slot->runner->Stop(stop_timeout_ms);
      }
      if (stopping_.load(std::memory_order_acquire)) return;
      continue;
    }
    if (replaced_old_slot && replaced_old_slot->runner) {
      replaced_old_slot->runner->Stop(stop_timeout_ms);
    }
    if (replaced_old_slot) {
      RemoveCameraQuarantine(replaced_old_slot->stable_key);
    }
    matched_live_keys.insert(slot->stable_key);
    matched_live_candidates.push_back(
        RebindCandidateDevice{slot->stable_key, eff_hw_id});
    if (rebind_from_key.has_value()) {
      offline_saved_candidates.erase(
          std::remove_if(offline_saved_candidates.begin(),
                         offline_saved_candidates.end(),
                         [&](const RebindCandidateDevice& c) {
                           return c.stable_key == *rebind_from_key;
                         }),
          offline_saved_candidates.end());
    }
    health_changed = true;
    changed = true;
  }

  if (health_changed) {
    SyncNt4Health();
    WakeFusionLoop();
  }
  if (changed) BumpStateVersion();
}

void VisionServer::HotplugLoop() {
  while (running_.load(std::memory_order_acquire)) {
    {
      std::unique_lock lk(stop_mu_);
      stop_cv_.wait_for(lk, std::chrono::milliseconds(kHotplugPollIntervalMs),
                        [&]() {
                          return !running_.load(std::memory_order_acquire);
                        });
    }
    if (!running_.load(std::memory_order_acquire)) break;
    // Acquire match_lock_gate_mu_ shared (strict order: match_lock_gate_mu_ ->
    // rescan_mu_) so background hotplug cannot race with Match Lock toggles or
    // full config imports, while still allowing same-port USB recovery during
    // a locked match.
    std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
    RescanLiveCameras(/*force_reopen=*/false,
                      /*allow_topology_changes=*/!IsMatchLocked());
  }
}

bool VisionServer::DeleteCameraSlot(const std::string& stable_key,
                                    int* http_status, std::string* error) {
  std::lock_guard topo_lock(rescan_mu_);
  std::shared_ptr<CameraSlot> candidate;
  {
    std::lock_guard lock(config_mu_);
    if (match_lock_) {
      if (http_status) *http_status = kHttpStatusLocked;
      if (error) *error = "Match Lock is active.";
      return false;
    }
    auto it = camera_by_key_.find(stable_key);
    if (it == camera_by_key_.end()) {
      if (http_status) *http_status = kHttpStatusNotFound;
      if (error) *error = "Camera not found: " + stable_key;
      return false;
    }
    candidate = it->second;
  }

  // Inspect live runner connectivity strictly outside `config_mu_`.
  const auto rstats =
      candidate->runner ? candidate->runner->GetStats() : CameraRunnerStats{};
  const bool src_connected = rstats.connected;
  std::string removed_name;
  bool is_live_present = false;
  {
    std::lock_guard lk(candidate->mu);
    removed_name = candidate->config.name;
    // Protect plugged-in cameras even when disabled (`enabled == false`),
    // while allowing deletion of offline or mid-session unplugged slots.
    is_live_present =
        !candidate->persisted_offline &&
        (src_connected || (candidate->physically_present && rstats.has_source));
  }
  if (is_live_present) {
    if (http_status) *http_status = kHttpStatusConflict;
    if (error) {
      *error =
          "Cannot remove a live connected camera. Unplug the camera first "
          "before removing its saved configuration.";
    }
    return false;
  }

  std::shared_ptr<CameraSlot> removed;
  {
    std::lock_guard lock(config_mu_);
    if (match_lock_) {
      if (http_status) *http_status = kHttpStatusLocked;
      if (error) *error = "Match Lock is active.";
      return false;
    }
    auto it = camera_by_key_.find(stable_key);
    if (it == camera_by_key_.end()) {
      if (http_status) *http_status = kHttpStatusNotFound;
      if (error) *error = "Camera not found: " + stable_key;
      return false;
    }
    removed = std::move(it->second);
    camera_by_key_.erase(it);
    if (pinned_camera_key_ == stable_key) {
      pinned_camera_key_.clear();
    }
    cameras_.erase(
        std::remove_if(cameras_.begin(), cameras_.end(),
                       [&](const std::shared_ptr<CameraSlot>& c) {
                         return c->stable_key == stable_key;
                       }),
        cameras_.end());
    ClearExtrinsicsWarningsLocked(stable_key);
    ClearPipelineStagesWarningsLocked(stable_key);
  }

  if (removed) {
    RemoveCameraQuarantine(removed->stable_key);
    SyncNt4Health();
    if (removed->runner) {
      removed->runner->Stop(std::clamp(config_.camera_stop_timeout_ms,
                                       vision::kMinCameraStopTimeoutMs,
                                       vision::kMaxCameraStopTimeoutMs));
    }
    if (nt4_adapter_ && !removed_name.empty() &&
        !IsCameraNameStillInUse(removed_name)) {
      nt4_adapter_->UnpublishCamera(removed_name);
    }
    SyncSlamActiveState();
    WakeFusionLoop();
    BumpStateVersion();
  }
  if (http_status) *http_status = kHttpStatusOk;
  return true;
}

bool VisionServer::DeleteOfflineCameraSlots(int* http_status,
                                            std::string* error) {
  std::lock_guard topo_lock(rescan_mu_);
  std::vector<std::pair<std::shared_ptr<CameraSlot>, std::string>> removed;
  std::unordered_set<std::string> remaining_names;
  {
    std::lock_guard lock(config_mu_);
    if (match_lock_) {
      if (http_status) *http_status = kHttpStatusLocked;
      if (error) *error = "Match Lock is active.";
      return false;
    }
    std::vector<std::shared_ptr<CameraSlot>> kept;
    kept.reserve(cameras_.size());
    for (auto& cam : cameras_) {
      if (!cam) continue;
      const bool has_source = cam->runner && cam->runner->HasSource();
      bool is_offline = false;
      std::string cam_name;
      {
        std::lock_guard lk(cam->mu);
        is_offline = cam->persisted_offline ||
                     (!cam->physically_present && !has_source);
        cam_name = cam->config.name;
      }
      if (is_offline) {
        camera_by_key_.erase(cam->stable_key);
        if (pinned_camera_key_ == cam->stable_key) {
          pinned_camera_key_.clear();
        }
        ClearExtrinsicsWarningsLocked(cam->stable_key);
        ClearPipelineStagesWarningsLocked(cam->stable_key);
        removed.emplace_back(std::move(cam), std::move(cam_name));
      } else {
        if (!cam_name.empty()) remaining_names.insert(cam_name);
        kept.push_back(std::move(cam));
      }
    }
    cameras_ = std::move(kept);
  }

  if (!removed.empty()) {
    for (const auto& [slot, _] : removed) {
      if (slot) RemoveCameraQuarantine(slot->stable_key);
    }
    SyncNt4Health();
    const int stop_timeout_ms =
        std::clamp(config_.camera_stop_timeout_ms,
                   vision::kMinCameraStopTimeoutMs,
                   vision::kMaxCameraStopTimeoutMs);
    for (auto& [slot, removed_name] : removed) {
      if (slot && slot->runner) {
        slot->runner->Stop(stop_timeout_ms);
      }
      if (nt4_adapter_ && !removed_name.empty() &&
          remaining_names.count(removed_name) == 0) {
        nt4_adapter_->UnpublishCamera(removed_name);
      }
    }
    SyncSlamActiveState();
    WakeFusionLoop();
    BumpStateVersion();
  }
  if (http_status) *http_status = kHttpStatusOk;
  return true;
}

namespace {

// Copies all logical camera configuration fields from `src` onto `dst` while
// strictly preserving `dst`'s physical bus identity (`stable_key`, `usb_port`,
// `hardware_id`). Optionally transfers lens `calibrations`.
void ApplyLogicalCameraConfigFields(CameraConfigEntry& dst,
                                    const CameraConfigEntry& src,
                                    bool include_calibrations) {
  dst.name = src.name;
  dst.enabled = src.enabled;
  dst.requested_mode = src.requested_mode;
  dst.controls = src.controls;
  dst.detector = src.detector;
  dst.stream = src.stream;
  dst.extrinsics = src.extrinsics;
  dst.raw_invalid_extrinsics = src.raw_invalid_extrinsics;
  dst.extrinsics_error = src.extrinsics_error;
  dst.latency_offset_ms = src.latency_offset_ms;
  dst.pipeline_stages = src.pipeline_stages;
  dst.pipeline_stages_valid = src.pipeline_stages_valid;
  dst.pipeline_stages_error = src.pipeline_stages_error;
  dst.raw_invalid_pipeline_stages = src.raw_invalid_pipeline_stages;
  if (include_calibrations) {
    dst.calibrations = src.calibrations;
  }
}

}  // namespace

void VisionServer::ApplyLiveCameraConfigToRunner(
    const std::shared_ptr<CameraSlot>& cam, const CameraConfigEntry& next_cfg,
    const std::string& old_name, bool was_enabled) {
  if (!cam) return;
  if (cam->runner) {
    if (old_name != next_cfg.name) {
      cam->runner->SetPipelineCameraName(next_cfg.name);
    }
    if (auto pipe = cam->runner->pipeline()) {
      if (!next_cfg.pipeline_stages_valid) {
        pipe->SetStages({});
      } else if (vision::HasAnyEnabledStage(next_cfg.pipeline_stages)) {
        std::string stage_err;
        if (!pipe->ConfigureStagesFromSpecs(next_cfg.pipeline_stages,
                                            &stage_err)) {
          pipe->SetStages({});
          std::lock_guard lk(cam->mu);
          cam->pipeline_stages_valid = false;
          cam->pipeline_stages_error =
              stage_err.empty() ? "invalid pipeline_stages" : stage_err;
        }
      }
      pipe->UpdateDetectorSettings(next_cfg.detector);
      pipe->UpdateExtrinsics(next_cfg.HasValidExtrinsics() ? next_cfg.extrinsics
                                                           : std::nullopt);
      pipe->UpdateLatencyOffsetMs(next_cfg.latency_offset_ms);
    }
    if (next_cfg.enabled && !was_enabled) {
      std::lock_guard lk(cam->mu);
      cam->latest_result.pose.valid = false;
      cam->latest_result.pose.tag_count = 0;
      cam->latest_result.pose_trust = "invalid";
      cam->latest_result.tags.clear();
      cam->recent_results.clear();
      cam->recent_frames.clear();
      cam->last_reopen_ns = NowNs();
      cam->unhealthy_nt_published = false;
    }
    cam->runner->SetEnabled(next_cfg.enabled);
    cam->runner->WithSourceSnapshot([&](CameraSource* csrc) {
      if (csrc) {
        if (!next_cfg.enabled && was_enabled) {
          csrc->Stop();
        }
        csrc->SetMode(EffectiveCaptureModeForSource(next_cfg, csrc));
        csrc->SetControls(next_cfg.controls);
        if (next_cfg.enabled && !was_enabled) {
          csrc->Start();
        }
      }
      if (auto* syn = dynamic_cast<SyntheticCameraSource*>(csrc)) {
        if (next_cfg.HasValidExtrinsics()) {
          syn->UpdateExtrinsics(*next_cfg.extrinsics);
        }
      }
    });
    cam->runner->ResetBlurCappedExposure();
    if (!next_cfg.enabled && was_enabled) {
      std::lock_guard lk(cam->mu);
      cam->latest_result.pose.valid = false;
      cam->latest_result.pose.tag_count = 0;
      cam->latest_result.pose_trust = "invalid";
      cam->latest_result.tags.clear();
      cam->recent_results.clear();
      cam->recent_frames.clear();
    }
  }
  SyncCameraCalibrationState(cam.get());
}

bool VisionServer::RebindCameraSlot(const std::string& source_key,
                                    const std::string& target_key,
                                    bool include_calibrations,
                                    nlohmann::json* response_out,
                                    int* http_status,
                                    std::string* error) {
  if (http_status) *http_status = kHttpStatusBadRequest;
  if (source_key.empty() || target_key.empty() || source_key == target_key) {
    if (error) {
      *error = "target_stable_key must be non-empty and differ from source key";
    }
    return false;
  }

  std::lock_guard topo_lock(rescan_mu_);
  std::shared_ptr<CameraSlot> src;
  std::shared_ptr<CameraSlot> dst;
  {
    std::lock_guard lock(config_mu_);
    if (match_lock_) {
      if (http_status) *http_status = kHttpStatusLocked;
      if (error) *error = "Match Lock is active.";
      return false;
    }
    const auto src_it = camera_by_key_.find(source_key);
    if (src_it == camera_by_key_.end() || !src_it->second) {
      if (http_status) *http_status = kHttpStatusNotFound;
      if (error) *error = "Source camera not found: " + source_key;
      return false;
    }
    const auto dst_it = camera_by_key_.find(target_key);
    if (dst_it == camera_by_key_.end() || !dst_it->second) {
      if (http_status) *http_status = kHttpStatusNotFound;
      if (error) *error = "Target camera not found: " + target_key;
      return false;
    }
    src = src_it->second;
    dst = dst_it->second;
  }
  if (src == dst) {
    if (error) {
      *error = "target_stable_key must differ from source camera";
    }
    return false;
  }

  // Snapshot source and target slots one mutex at a time (never nesting two
  // CameraSlot::mu locks). Treat both boot-time persisted_offline slots and
  // mid-session unplugged slots (!has_source) uniformly as offline.
  const bool src_has_source = src->runner && src->runner->HasSource();
  bool src_offline = false;
  CameraConfigEntry src_cfg;
  {
    std::lock_guard lk(src->mu);
    src_offline = src->persisted_offline || !src_has_source;
    src_cfg = src->config;
  }
  const bool dst_has_source = dst->runner && dst->runner->HasSource();
  bool dst_offline = false;
  CameraConfigEntry dst_cfg;
  {
    std::lock_guard lk(dst->mu);
    dst_offline = dst->persisted_offline || !dst_has_source;
    dst_cfg = dst->config;
  }

  if (dst_offline) {
    if (http_status) *http_status = kHttpStatusBadRequest;
    if (error) {
      *error = "Target camera '" + target_key +
               "' is offline; target_stable_key must be a live connected camera";
    }
    return false;
  }

  auto commit_slot_config_locked = [&](const std::shared_ptr<CameraSlot>& slot,
                                       const CameraConfigEntry& next_cfg) {
    std::lock_guard lk(slot->mu);
    slot->config = next_cfg;
    slot->config.stable_key = slot->stable_key;
    for (auto& [rkey, cal] : slot->config.calibrations) {
      cal.quality_label = EffectiveCalibrationQualityLabel(cal);
    }
    slot->pipeline_stages_valid = next_cfg.pipeline_stages_valid;
    slot->pipeline_stages_error = next_cfg.pipeline_stages_error;
    slot->port_swapped = false;
    slot->calibration_session.Cancel();
    slot->latency_cal = CameraSlot::LatencyCalibrationSession{};
    if (!HasEnabledDepthStage(next_cfg.pipeline_stages)) {
      slot->recent_frames.clear();
    }
    if (!vision::HasEnabledAprilTagStage(next_cfg.pipeline_stages)) {
      slot->latest_result.pose.valid = false;
      slot->latest_result.pose.tag_count = 0;
      slot->latest_result.pose_trust = "no_apriltag";
      slot->latest_result.tags.clear();
      slot->recent_results.clear();
    } else {
      slot->latest_result.pose.valid = false;
      slot->latest_result.pose.tag_count = 0;
      slot->recent_results.clear();
    }
  };

  if (src_offline) {
    // Mode A: Move offline saved camera config onto live target bus ID and
    // remove the old offline slot.
    CameraConfigEntry next_dst_cfg = dst_cfg;
    ApplyLogicalCameraConfigFields(next_dst_cfg, src_cfg, include_calibrations);
    const size_t calibrations_copied =
        include_calibrations ? src_cfg.calibrations.size() : 0u;

    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        if (http_status) *http_status = kHttpStatusLocked;
        if (error) *error = "Match Lock is active.";
        return false;
      }
      commit_slot_config_locked(dst, next_dst_cfg);
      camera_by_key_.erase(source_key);
      cameras_.erase(
          std::remove_if(cameras_.begin(), cameras_.end(),
                         [&](const std::shared_ptr<CameraSlot>& c) {
                           return c->stable_key == source_key;
                         }),
          cameras_.end());
      if (pinned_camera_key_ == source_key) {
        pinned_camera_key_ = target_key;
      }
      ClearExtrinsicsWarningsLocked(source_key);
      ClearPipelineStagesWarningsLocked(source_key);
      if (next_dst_cfg.HasValidExtrinsics()) {
        ClearExtrinsicsWarningsLocked(target_key);
      }
      if (next_dst_cfg.pipeline_stages_valid) {
        ClearPipelineStagesWarningsLocked(target_key);
      }
    }

    // Apply live pipeline, quarantine, and NT4 updates strictly off-lock.
    RemoveCameraQuarantine(src->stable_key);
    ClearCameraQuarantine(dst->stable_key, dst);
    if (src->runner) {
      src->runner->Stop(std::clamp(config_.camera_stop_timeout_ms,
                                   vision::kMinCameraStopTimeoutMs,
                                   vision::kMaxCameraStopTimeoutMs));
    }
    ApplyLiveCameraConfigToRunner(dst, next_dst_cfg, dst_cfg.name,
                                  dst_cfg.enabled);
    if (nt4_adapter_) {
      if (!dst_cfg.name.empty() && dst_cfg.name != next_dst_cfg.name &&
          !IsCameraNameStillInUse(dst_cfg.name)) {
        nt4_adapter_->UnpublishCamera(dst_cfg.name);
      }
      if (!src_cfg.name.empty() && src_cfg.name != next_dst_cfg.name &&
          src_cfg.name != dst_cfg.name &&
          !IsCameraNameStillInUse(src_cfg.name)) {
        nt4_adapter_->UnpublishCamera(src_cfg.name);
      }
      if (!next_dst_cfg.enabled && dst_cfg.enabled &&
          !IsCameraNameStillInUse(next_dst_cfg.name)) {
        nt4_adapter_->UnpublishCamera(next_dst_cfg.name);
      }
    }
    SyncNt4Health();
    SyncSlamActiveState();
    WakeFusionLoop();
    BumpStateVersion();

    if (response_out) {
      *response_out = {
          {"ok", true},
          {"action", "moved"},
          {"source_stable_key", source_key},
          {"target_stable_key", target_key},
          {"camera_name", next_dst_cfg.name},
          {"calibrations_copied", calibrations_copied},
      };
    }
    if (http_status) *http_status = kHttpStatusOk;
    return true;
  }

  // Mode B: Swap logical configs between two live connected cameras while
  // keeping each slot's physical stable_key, usb_port, and hardware_id intact.
  CameraConfigEntry next_dst_cfg = dst_cfg;
  ApplyLogicalCameraConfigFields(next_dst_cfg, src_cfg, include_calibrations);
  CameraConfigEntry next_src_cfg = src_cfg;
  ApplyLogicalCameraConfigFields(next_src_cfg, dst_cfg, include_calibrations);

  {
    std::lock_guard lock(config_mu_);
    if (match_lock_) {
      if (http_status) *http_status = kHttpStatusLocked;
      if (error) *error = "Match Lock is active.";
      return false;
    }
    commit_slot_config_locked(dst, next_dst_cfg);
    commit_slot_config_locked(src, next_src_cfg);
    if (next_dst_cfg.HasValidExtrinsics()) {
      ClearExtrinsicsWarningsLocked(target_key);
    }
    if (next_dst_cfg.pipeline_stages_valid) {
      ClearPipelineStagesWarningsLocked(target_key);
    }
    if (next_src_cfg.HasValidExtrinsics()) {
      ClearExtrinsicsWarningsLocked(source_key);
    }
    if (next_src_cfg.pipeline_stages_valid) {
      ClearPipelineStagesWarningsLocked(source_key);
    }
  }

  ClearCameraQuarantine(src->stable_key, src);
  ClearCameraQuarantine(dst->stable_key, dst);
  ApplyLiveCameraConfigToRunner(dst, next_dst_cfg, dst_cfg.name,
                                dst_cfg.enabled);
  ApplyLiveCameraConfigToRunner(src, next_src_cfg, src_cfg.name,
                                src_cfg.enabled);
  if (nt4_adapter_) {
    if (!dst_cfg.name.empty() && dst_cfg.name != next_dst_cfg.name &&
        dst_cfg.name != next_src_cfg.name &&
        !IsCameraNameStillInUse(dst_cfg.name)) {
      nt4_adapter_->UnpublishCamera(dst_cfg.name);
    }
    if (!src_cfg.name.empty() && src_cfg.name != next_src_cfg.name &&
        src_cfg.name != next_dst_cfg.name &&
        !IsCameraNameStillInUse(src_cfg.name)) {
      nt4_adapter_->UnpublishCamera(src_cfg.name);
    }
    if (!next_dst_cfg.enabled && dst_cfg.enabled &&
        !IsCameraNameStillInUse(next_dst_cfg.name)) {
      nt4_adapter_->UnpublishCamera(next_dst_cfg.name);
    }
    if (!next_src_cfg.enabled && src_cfg.enabled &&
        !IsCameraNameStillInUse(next_src_cfg.name)) {
      nt4_adapter_->UnpublishCamera(next_src_cfg.name);
    }
  }
  SyncNt4Health();
  SyncSlamActiveState();
  WakeFusionLoop();
  BumpStateVersion();

  if (response_out) {
    *response_out = {
        {"ok", true},
        {"action", "swapped"},
        {"source_stable_key", source_key},
        {"target_stable_key", target_key},
        {"source_camera_name", next_src_cfg.name},
        {"target_camera_name", next_dst_cfg.name},
        {"calibrations_swapped", include_calibrations},
    };
  }
  if (http_status) *http_status = kHttpStatusOk;
  return true;
}

void VisionServer::SyncCameraCalibrationState(CameraSlot* cam,
                                              uint32_t hint_w,
                                              uint32_t hint_h) {
  if (!cam) return;
  CameraMode mode;
  if ((hint_w == 0 || hint_h == 0) && cam->runner) {
    mode = cam->runner->GetStats().negotiated_mode;
  }
  gpu_apriltags::CameraModel active_model;
  bool is_cal = false;
  double cal_reproj_error_px = 0.0;
  uint32_t w = hint_w, h = hint_h;
  {
    std::lock_guard lk(cam->mu);
    if (w == 0) w = mode.width > 0 ? mode.width : cam->config.requested_mode.width;
    if (h == 0) h = mode.height > 0 ? mode.height : cam->config.requested_mode.height;
    const auto* cal = cam->config.FindUsableCalibration(w, h);
    is_cal = (cal != nullptr);
    cal_reproj_error_px = is_cal ? cal->reproj_error_px : 0.0;
    cam->calibrated_for_resolution = is_cal;
    cam->last_cal_check_w = w;
    cam->last_cal_check_h = h;
    active_model = is_cal ? cal->camera_model : DefaultCameraModelForSize(w, h);
  }
  if (cam->runner) {
    cam->runner->WithSourceSnapshot([&](CameraSource* src) {
      if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
        syn->UpdateCameraModel(active_model);
      }
    });
    if (auto pipe = cam->runner->pipeline()) {
      pipe->UpdateCalibration(active_model, is_cal, cal_reproj_error_px);
    }
  }
}

void VisionServer::FusionAndNtLoop() {
  struct LastCamFrameKey {
    uint64_t seq{0};
    int64_t capture_ns{0};
    bool operator==(const LastCamFrameKey& other) const = default;
  };
  std::unordered_map<std::string, uint64_t> last_frames_succeeded;
  std::unordered_map<std::string, LastCamFrameKey> last_fused_cam_seqs;
  FusedFrameReuseTracker frame_reuse;
  uint64_t last_nt4_connect_gen = 0;
  bool nt4_was_clock_synced = false;
  std::deque<int64_t> fusion_tick_timestamps_ns;
  int64_t last_periodic_fusion_ns = 0;
  int64_t last_match_telemetry_ns = 0;
  int64_t last_fused_valid_ts_ns = 0;
  double last_capture_to_fusion_ms = 0.0;
  bool has_run_fusion_once = false;
  bool has_sent_match_telemetry = false;
  std::vector<std::string> last_invalid_ext_cams;
  std::vector<std::string> last_stage_fault_cams;
  std::vector<std::string> last_healthy_cams;
  std::vector<std::string> last_quarantined_cams;
  bool has_last_health_snapshot = false;

  while (running_.load(std::memory_order_acquire)) {
    bool control_wake = false;
    if (worker_deps_) {
      std::unique_lock lk(worker_deps_->fusion_wake_mu);
      worker_deps_->fusion_wake_cv.wait_for(
          lk, std::chrono::milliseconds(kFusionLoopIntervalMs), [&]() {
            return !running_.load(std::memory_order_acquire) ||
                   worker_deps_->fusion_wake_requested;
          });
      control_wake = worker_deps_->fusion_control_wake;
      worker_deps_->fusion_wake_requested = false;
      worker_deps_->fusion_control_wake = false;
    } else {
      std::unique_lock lk(stop_mu_);
      stop_cv_.wait_for(lk, std::chrono::milliseconds(kFusionLoopIntervalMs),
                        [&]() {
                          return !running_.load(std::memory_order_acquire);
                        });
    }
    if (!running_.load(std::memory_order_acquire)) break;

    const int64_t now_ns = NowNs();
    FieldLayout layout_copy;
    double thresh_m = vision::kDefaultDisagreementThresholdM;
    double thresh_deg = vision::kDefaultDisagreementThresholdDeg;
    std::vector<std::shared_ptr<CameraSlot>> cams;
    {
      std::lock_guard lock(config_mu_);
      layout_copy = layout_;
      thresh_m = disagreement_threshold_m_;
      thresh_deg = disagreement_threshold_deg_;
      cams = cameras_;
    }

    std::vector<PerCameraFusionInput> latest_inputs;
    latest_inputs.reserve(cams.size());
    std::vector<double> cam_live_fps;
    cam_live_fps.reserve(cams.size());
    std::vector<std::vector<FrameResult>> per_cam_recent;
    per_cam_recent.reserve(cams.size());
    std::vector<std::string> cur_invalid_ext_cams;
    std::vector<std::string> cur_stage_fault_cams;
    std::vector<std::string> cur_healthy_cams;
    std::vector<std::string> cur_quarantined_cams;
    std::unordered_map<std::string, std::shared_ptr<CameraSlot>> cam_slot_by_key;
    cam_slot_by_key.reserve(cams.size());
    std::unordered_map<std::string, LastCamFrameKey> cur_cam_seqs;
    cur_cam_seqs.reserve(cams.size());
    bool all_shared_clock = true;
    bool any_camera_progressed = false;
    bool any_new_cam_seq = false;
    bool topology_changed = (cams.size() != last_fused_cam_seqs.size());
    std::string clock_domain_str = "host_monotonic";
    std::optional<Pose2d> demo_truth;
    int64_t newest_live_cap_ns = 0;
    double max_period_ms = 0.0;

    for (const auto& cam : cams) {
      PerCameraFusionInput in;
      in.stable_key = cam->stable_key;
      in.camera_id = cam->camera_id;

      // Read all source telemetry from GetStats() (leaf lock ptr_mu) — NEVER
      // acquire SourceHolder::mu on the fusion hot path so slow/wedged UVC
      // controls on one camera cannot stall multi-camera fusion.
      const auto rstats =
          cam->runner ? cam->runner->GetStats() : CameraRunnerStats{};
      const bool has_source = rstats.has_source;
      const bool src_connected = rstats.connected;
      const CameraFault fault =
          has_source ? rstats.fault : CameraFault::kBusDropped;
      const CameraMode neg_mode = rstats.negotiated_mode;
      if (has_source) {
        if (!rstats.shared_clock) all_shared_clock = false;
        clock_domain_str =
            std::string(ClockDomainToString(rstats.clock_domain));
      }
      if (cam->runner) {
        if (auto pipe = cam->runner->pipeline()) {
          const auto pcfg = pipe->GetConfigSnapshot();
          in.mount_translation_std_m = pcfg.mount_translation_std_m;
          in.mount_angle_std_rad = pcfg.mount_angle_std_rad;
          in.field_margin_m = pcfg.field_margin_m;
          in.max_robot_z_m = pcfg.max_robot_z_m;
          in.max_robot_tilt_rad = pcfg.max_robot_tilt_rad;
          in.max_reproj_error_px = pcfg.max_reproj_error_px;
          in.floor_z_m = pcfg.floor_z_m;
        }
      }

      std::vector<FrameResult> recent_copy;
      bool cam_prog_eligible = false;
      bool cam_persisted_offline = false;
      bool cam_ext_valid = false;
      bool cam_stages_valid = true;
      bool cam_pose_capable = true;
      bool cam_stale = false;
      bool need_unhealthy_nt_pub = false;
      {
        std::lock_guard lk(cam->mu);
        in.name = cam->config.name;
        in.enabled = cam->config.enabled;
        const DetectorSettings eff_det =
            vision::EffectiveAprilTagDetectorSettings(
                cam->config.detector, cam->config.pipeline_stages);
        in.single_tag_trust_scale = eff_det.single_tag_trust_scale;
        if (std::isfinite(eff_det.max_reproj_error_px) &&
            eff_det.max_reproj_error_px > 0.0 &&
            eff_det.max_reproj_error_px != vision::kDefaultMaxReprojErrorPx) {
          in.max_reproj_error_px = eff_det.max_reproj_error_px;
        }
        cam_persisted_offline = cam->persisted_offline;
        cam_stages_valid = cam->pipeline_stages_valid;
        cam_pose_capable =
            vision::HasEnabledAprilTagStage(cam->config.pipeline_stages);
        cam_ext_valid = cam->config.HasValidExtrinsics();
        in.fault_active = cam->persisted_offline || !cam->pipeline_stages_valid ||
                          !has_source || (fault != CameraFault::kNone) ||
                          !src_connected;
        in.calibrated_for_resolution = cam->calibrated_for_resolution;
        const double eff_fps =
            neg_mode.fps > 0.0 ? neg_mode.fps : cam->config.requested_mode.fps;
        in.frame_period_ms = vision::kMsPerS / std::max(1.0, eff_fps);
        in.frame_age_ms =
            ComputeCameraFrameAgeMs(rstats, cam->last_reopen_ns, now_ns);
        cam_stale = IsCameraStale(rstats, cam->last_reopen_ns, now_ns);
        // Require valid mount extrinsics on pose-capable cameras, fault-free
        // connection, valid stages, and fresh frames so an unmounted or faulted
        // sibling cannot keep advancing /vision/heartbeat when the sole mounted
        // camera unplugs.
        cam_prog_eligible = cam->config.enabled && !cam->persisted_offline &&
                            cam_stages_valid &&
                            (!cam_pose_capable || cam_ext_valid) &&
                            !in.fault_active && !cam_stale;
        const bool cam_runtime_unhealthy =
            cam->config.enabled && !cam->persisted_offline &&
            (!has_source || !src_connected || fault != CameraFault::kNone ||
             cam_stale);
        const uint64_t healthy_pub_gen =
            cam->healthy_nt_pub_gen.load(std::memory_order_acquire);
        if (cam_runtime_unhealthy && nt4_adapter_ &&
            nt4_adapter_->clock_synced() &&
            (!cam->unhealthy_nt_published ||
             healthy_pub_gen != cam->unhealthy_nt_pub_gen)) {
          need_unhealthy_nt_pub = true;
        }
        in.capture_time_ns = cam->latest_result.capture_time_ns;
        if (in.enabled && !cam_persisted_offline) {
          newest_live_cap_ns = std::max(newest_live_cap_ns, in.capture_time_ns);
        }
        in.pose_trust =
            cam_pose_capable ? cam->latest_result.pose_trust : "no_apriltag";
        in.extrinsics = cam->config.extrinsics;
        in.result = cam->latest_result;
        if (!cam_pose_capable) {
          in.result.pose.valid = false;
          in.result.pose.tag_count = 0;
          in.result.pose_trust = "no_apriltag";
        }
        recent_copy.assign(cam->recent_results.begin(),
                           cam->recent_results.end());
        const uint32_t mw = neg_mode.width > 0 ? neg_mode.width
                                               : cam->config.requested_mode.width;
        const uint32_t mh = neg_mode.height > 0 ? neg_mode.height
                                                : cam->config.requested_mode.height;
        if (const auto* cal = cam->config.FindUsableCalibration(mw, mh)) {
          in.camera_model = cal->camera_model;
          in.calibration_reproj_error_px = cal->reproj_error_px;
        } else {
          in.camera_model = DefaultCameraModelForSize(mw, mh);
          in.calibration_reproj_error_px = 0.0;
        }
        if (!demo_truth.has_value() && cam->latest_truth.has_value()) {
          demo_truth = cam->latest_truth;
        }
      }

      if (need_unhealthy_nt_pub) {
        const std::string_view reason =
            (!has_source || !src_connected || fault != CameraFault::kNone)
                ? CameraFaultDescription(fault != CameraFault::kNone
                                             ? fault
                                             : CameraFault::kBusDropped)
                : std::string_view("Camera stream stale (no new frames).");
        PublishCameraUnhealthyToNt4(cam, worker_deps_, reason);
      }

      if (in.enabled && !cam_persisted_offline) {
        if (cam_pose_capable && !cam_ext_valid) {
          cur_invalid_ext_cams.push_back(in.name);
        } else if (!cam_stages_valid) {
          cur_stage_fault_cams.push_back(in.name);
        } else if (cam->quarantined.load(std::memory_order_acquire)) {
          cur_quarantined_cams.push_back(in.name);
        } else if (!in.fault_active && !cam_stale) {
          cur_healthy_cams.push_back(in.name);
        }
      }

      cam_slot_by_key[cam->stable_key] = cam;

      {
        const LastCamFrameKey cur_seq_key{in.result.sequence_number,
                                          in.capture_time_ns};
        cur_cam_seqs[cam->stable_key] = cur_seq_key;
        const auto prev_it = last_fused_cam_seqs.find(cam->stable_key);
        if (prev_it == last_fused_cam_seqs.end()) {
          topology_changed = true;
          if (cur_seq_key.seq > 0 || cur_seq_key.capture_ns > 0) {
            any_new_cam_seq = true;
          }
        } else if (prev_it->second != cur_seq_key) {
          any_new_cam_seq = true;
        }
      }
      {
        auto& prev_succ = last_frames_succeeded[cam->stable_key];
        if (cam_prog_eligible && rstats.frames_succeeded > prev_succ) {
          any_camera_progressed = true;
        }
        prev_succ = rstats.frames_succeeded;
      }
      if (in.enabled && !in.fault_active && cam_pose_capable && cam_ext_valid &&
          in.calibrated_for_resolution) {
        max_period_ms = std::max(max_period_ms, in.frame_period_ms);
      }
      latest_inputs.push_back(std::move(in));
      cam_live_fps.push_back(
          rstats.actual_fps > 0.0 ? rstats.actual_fps : neg_mode.fps);
      per_cam_recent.push_back(std::move(recent_copy));
    }

    const bool using_external =
        (config_.external_transport != nullptr) ||
        (config_.robot_transport == "talos");
    const bool use_nt4_imu =
        !using_external && nt4_adapter_ && nt4_adapter_->imu_prior_enabled();

    // Mark already-quarantined cameras BEFORE SelectSynchronizedCameraFrames()
    // so quarantined cameras cannot anchor or skew sibling timestamp selection.
    const uint64_t q_epoch_before =
        quarantine_epoch_.load(std::memory_order_acquire);
    std::unordered_map<std::string, CameraQuarantineState> q_states_snap;
    {
      std::lock_guard qlk(quarantine_mu_);
      for (auto& in : latest_inputs) {
        if (quarantine_monitor_.IsQuarantined(in.stable_key)) {
          in.pre_exclude_reason = "quarantined";
        }
      }
      q_states_snap = quarantine_monitor_.SnapshotStates();
    }

    const bool health_dirty =
        worker_deps_ &&
        worker_deps_->nt4_health_dirty.exchange(false, std::memory_order_acq_rel);
    const bool health_changed =
        !has_last_health_snapshot || health_dirty ||
        cur_invalid_ext_cams != last_invalid_ext_cams ||
        cur_stage_fault_cams != last_stage_fault_cams ||
        cur_healthy_cams != last_healthy_cams ||
        cur_quarantined_cams != last_quarantined_cams;
    if (health_changed) {
      SyncNt4Health();
      last_invalid_ext_cams = std::move(cur_invalid_ext_cams);
      last_stage_fault_cams = std::move(cur_stage_fault_cams);
      last_healthy_cams = std::move(cur_healthy_cams);
      last_quarantined_cams = std::move(cur_quarantined_cams);
      has_last_health_snapshot = true;
    }

    const bool periodic_due =
        !has_run_fusion_once || now_ns < last_periodic_fusion_ns ||
        (now_ns - last_periodic_fusion_ns) >= kFusionIdleFallbackNs;
    const bool should_run_fusion = any_new_cam_seq || control_wake ||
                                   topology_changed || health_changed ||
                                   periodic_due;

    std::vector<std::string> newly_quarantined;
    std::optional<SynchronizedSelection> synced_opt;
    std::optional<FusionSnapshot> fused_opt;
    if (should_run_fusion) {
      last_fused_cam_seqs = std::move(cur_cam_seqs);
      if (periodic_due) {
        last_periodic_fusion_ns = now_ns;
      }
      has_run_fusion_once = true;

      // Measure live inter-camera capture skew BEFORE selecting historical
      // paired frames so pairing never masks real live capture clock skew.
      const ClockSyncSnapshot csync =
          ComputeClockSync(latest_inputs, all_shared_clock, clock_domain_str,
                           vision::kStaleFrameThresholdMs, now_ns);

      // Select synchronized recent frames newest-first within the bounded
      // effective sync window using the authoritative fusion_engine selector.
      const double sync_spread_ms =
          EffectiveSyncSpreadMs(kDefaultMaxSyncSpreadMs, max_period_ms);
      const int64_t sync_window_ns = static_cast<int64_t>(
          std::llround(sync_spread_ms * static_cast<double>(vision::kNsPerMs)));
      synced_opt = SelectSynchronizedCameraFrames(
          latest_inputs, per_cam_recent, now_ns, vision::kStaleFrameThresholdMs,
          sync_window_ns);
      auto& synced = *synced_opt;
      const int64_t effective_newest_cap_ns =
          synced.newest_cap_ns > 0 ? synced.newest_cap_ns : newest_live_cap_ns;

      const int64_t imu_query_ns =
          effective_newest_cap_ns > 0 ? effective_newest_cap_ns : now_ns;
      std::optional<gpu_apriltags::ImuPrior> imu_prior;
      if (config_.external_transport) {
        imu_prior = config_.external_transport->LatestImuPriorAt(imu_query_ns);
      } else if (use_nt4_imu) {
        imu_prior = nt4_adapter_->ImuPriorAt(imu_query_ns);
      }
      const GyroHistoryBuffer* gyro_hist =
          use_nt4_imu ? &nt4_adapter_->gyro_history() : nullptr;
      const ChassisVelocityHistoryBuffer* chassis_vel_hist =
          (!using_external && nt4_adapter_)
              ? &nt4_adapter_->chassis_velocity_history()
              : nullptr;

      // Evaluate online camera quarantine ONLY on time-synchronized frames
      // (with optional SE(2) chassis-velocity/gyro propagation and per-camera
      // timestamp-aligned gyro yaw) so robot motion across staggered FPS or
      // stalled siblings can never falsely latch quarantine.
      auto query_aligned_gyro_yaw =
          [&](int64_t ts_ns) -> std::optional<double> {
        std::optional<gpu_apriltags::ImuPrior> prior;
        if (config_.external_transport) {
          prior = config_.external_transport->LatestImuPriorAt(ts_ns);
        } else if (use_nt4_imu) {
          prior = nt4_adapter_->ImuPriorAt(ts_ns);
        }
        if (prior && std::isfinite(prior->yaw_rad)) {
          return prior->yaw_rad;
        }
        return std::nullopt;
      };

      const std::optional<double> aligned_gyro_yaw_ref =
          (imu_prior && std::isfinite(imu_prior->yaw_rad))
              ? std::optional<double>(imu_prior->yaw_rad)
              : std::nullopt;
      const int64_t q_ref_ns = effective_newest_cap_ns;
      const std::optional<double> gyro_ref_yaw =
          (q_ref_ns > 0) ? query_aligned_gyro_yaw(q_ref_ns)
                         : aligned_gyro_yaw_ref;

      std::vector<QuarantineCameraSample> q_samples;
      q_samples.reserve(synced.inputs.size());
      for (const auto& in : synced.inputs) {
        const bool q_fresh =
            (in.frame_age_ms <= vision::kStaleFrameThresholdMs);
        const bool q_valid =
            in.pre_exclude_reason.empty() && in.enabled && !in.fault_active &&
            q_fresh && in.extrinsics.has_value() &&
            in.calibrated_for_resolution && in.result.pose.valid &&
            in.result.pose.tag_count > 0 &&
            in.pose_trust != "high_ambiguity" &&
            in.pose_trust != "single_tag_rejected" &&
            in.pose_trust != "uncalibrated" && in.pose_trust != "invalid" &&
            in.pose_trust != "no_apriltag";
        QuarantineCameraSample qs;
        qs.stable_key = in.stable_key;
        qs.pose_2d = in.result.pose.pose_2d;
        qs.sequence_number = in.result.sequence_number;
        qs.valid = q_valid;
        qs.capture_time_ns = in.capture_time_ns;
        if (q_valid && in.capture_time_ns > 0) {
          const std::optional<double> cam_gyro_yaw =
              query_aligned_gyro_yaw(in.capture_time_ns);
          qs.aligned_gyro_yaw_rad = cam_gyro_yaw;
          if (q_ref_ns > 0 && in.capture_time_ns == q_ref_ns) {
            qs.motion_compensated = true;
          } else if (q_ref_ns > 0 && chassis_vel_hist != nullptr) {
            const auto disp = chassis_vel_hist->IntegrateDisplacement(
                in.capture_time_ns, q_ref_ns);
            if (disp.has_value() && std::isfinite(disp->dx_m) &&
                std::isfinite(disp->dy_m) && std::isfinite(disp->dyaw_rad)) {
              const double c = std::cos(qs.pose_2d.yaw_rad);
              const double s = std::sin(qs.pose_2d.yaw_rad);
              qs.pose_2d.x_m += c * disp->dx_m - s * disp->dy_m;
              qs.pose_2d.y_m += s * disp->dx_m + c * disp->dy_m;
              double dyaw = disp->dyaw_rad;
              if (cam_gyro_yaw.has_value() && gyro_ref_yaw.has_value()) {
                dyaw = std::atan2(std::sin(*gyro_ref_yaw - *cam_gyro_yaw),
                                  std::cos(*gyro_ref_yaw - *cam_gyro_yaw));
              }
              qs.pose_2d.yaw_rad =
                  std::atan2(std::sin(qs.pose_2d.yaw_rad + dyaw),
                             std::cos(qs.pose_2d.yaw_rad + dyaw));
              qs.aligned_gyro_yaw_rad = gyro_ref_yaw;
              qs.motion_compensated = true;
            }
          }
        }
        q_samples.push_back(std::move(qs));
      }

      {
        std::lock_guard qlk(quarantine_mu_);
        newly_quarantined = quarantine_monitor_.Update(
            q_samples, aligned_gyro_yaw_ref, thresh_m, thresh_deg);
        for (const auto& qk : newly_quarantined) {
          if (auto sit = cam_slot_by_key.find(qk);
              sit != cam_slot_by_key.end()) {
            sit->second->quarantined.store(true, std::memory_order_release);
          }
        }
        for (auto& in : synced.inputs) {
          if (quarantine_monitor_.IsQuarantined(in.stable_key)) {
            in.pre_exclude_reason = "quarantined";
          }
        }
        q_states_snap = quarantine_monitor_.SnapshotStates();
      }
      if (!newly_quarantined.empty()) {
        for (const auto& qk : newly_quarantined) {
          if (auto sit = cam_slot_by_key.find(qk);
              sit != cam_slot_by_key.end()) {
            PublishCameraUnhealthyToNt4(
                sit->second, worker_deps_,
                "Camera quarantined due to sustained pose bias.");
          }
        }
        SyncNt4Health();
      }

      const int64_t compute_start_ns = steady_now_ns();
      FusionSnapshot fused = ComputeMultiCameraFusion(
          synced.inputs, layout_copy, thresh_m, thresh_deg,
          imu_prior ? &(*imu_prior) : nullptr, vision::kStaleFrameThresholdMs,
          kDefaultMaxSyncSpreadMs, now_ns, gyro_hist, chassis_vel_hist);
      const int64_t compute_end_ns = steady_now_ns();
      const int64_t fusion_done_now_ns = NowNs();

      const double compute_us = std::max(
          0.0, static_cast<double>(compute_end_ns - compute_start_ns) /
                   static_cast<double>(vision::kNsPerUs));
      if (any_new_cam_seq && fused.valid) {
        if (fusion_tick_timestamps_ns.size() >= kMaxFusionRateSamples) {
          fusion_tick_timestamps_ns.pop_front();
        }
        fusion_tick_timestamps_ns.push_back(fusion_done_now_ns);
      }
      while (!fusion_tick_timestamps_ns.empty() &&
             (fusion_done_now_ns < fusion_tick_timestamps_ns.front() ||
              (fusion_done_now_ns - fusion_tick_timestamps_ns.front()) >
                  kFusionRateWindowNs)) {
        fusion_tick_timestamps_ns.pop_front();
      }
      double fusion_hz = 0.0;
      if (fusion_tick_timestamps_ns.size() >= 2) {
        const int64_t span_ns =
            fusion_tick_timestamps_ns.back() - fusion_tick_timestamps_ns.front();
        if (span_ns > 0) {
          fusion_hz =
              static_cast<double>(fusion_tick_timestamps_ns.size() - 1u) /
              (static_cast<double>(span_ns) * vision::kSecondsPerNs);
        }
      }
      if (fused.valid && fused.timestamp_ns > 0) {
        if (any_new_cam_seq || fused.timestamp_ns != last_fused_valid_ts_ns) {
          last_capture_to_fusion_ms =
              (fusion_done_now_ns >= fused.timestamp_ns)
                  ? static_cast<double>(fusion_done_now_ns -
                                        fused.timestamp_ns) *
                        vision::kMsPerNs
                  : 0.0;
          last_fused_valid_ts_ns = fused.timestamp_ns;
        }
      } else {
        last_capture_to_fusion_ms = 0.0;
        last_fused_valid_ts_ns = 0;
      }
      fused.fusion_hz = std::isfinite(fusion_hz) ? fusion_hz : 0.0;
      fused.fusion_compute_us = std::isfinite(compute_us) ? compute_us : 0.0;
      fused.capture_to_fusion_ms =
          std::isfinite(last_capture_to_fusion_ms) ? last_capture_to_fusion_ms
                                                   : 0.0;
      // Evaluate synthetic ground truth at the exact fused timestamp (preferring
      // a contributing camera's timestamped truth history, then any active
      // synthetic camera, then falling back to `demo_truth`).
      std::optional<Pose2d> aligned_fused_truth;
      const int64_t truth_query_ns =
          (fused.timestamp_ns > 0) ? fused.timestamp_ns : effective_newest_cap_ns;
      if (config_.demo_mode && config_.replay_dir.empty() &&
          truth_query_ns > 0) {
        for (const auto& ckey : fused.contributing_camera_keys) {
          auto it = cam_slot_by_key.find(ckey);
          if (it != cam_slot_by_key.end() && it->second && it->second->runner) {
            it->second->runner->WithSourceSnapshot([&](CameraSource* src) {
              if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
                aligned_fused_truth = syn->GroundTruthPoseAt(truth_query_ns);
              }
            });
            if (aligned_fused_truth.has_value()) break;
          }
        }
        if (!aligned_fused_truth.has_value()) {
          for (const auto& cam : cams) {
            if (cam && cam->runner) {
              cam->runner->WithSourceSnapshot([&](CameraSource* src) {
                if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
                  aligned_fused_truth = syn->GroundTruthPoseAt(truth_query_ns);
                }
              });
              if (aligned_fused_truth.has_value()) break;
            }
          }
        }
      }
      fused.truth = aligned_fused_truth.has_value() ? aligned_fused_truth
                                                    : demo_truth;

      if (fused.valid && fused.timestamp_ns > 0 && fused_pose_history_) {
        fused_pose_history_->AddSample(fused.timestamp_ns, fused.pose_3d);
      }

      bool committed_quarantine = false;
      {
        std::lock_guard lock(config_mu_);
        if (quarantine_epoch_.load(std::memory_order_acquire) ==
            q_epoch_before) {
          latest_fusion_ = fused;
          latest_quarantine_states_ = std::move(q_states_snap);
          ++fusion_revision_;
          latest_clock_sync_ = csync;
          committed_quarantine = !newly_quarantined.empty();
        }
      }
      if (committed_quarantine) {
        BumpStateVersion();
      }

      if (!using_external && nt4_adapter_) {
        nt4::FusedPoseUpdate up;
        up.valid = fused.valid;
        // Never stamp invalid fused ticks with wall-clock `now_ns`: use the
        // capture-time domain (`fused.timestamp_ns` when valid, else the latest
        // camera capture timestamp) so real ntcore never drops the next valid
        // observation as out-of-order.
        up.timestamp_ns = fused.valid
                              ? fused.timestamp_ns
                              : (fused.timestamp_ns > 0
                                     ? fused.timestamp_ns
                                     : effective_newest_cap_ns);
        up.advance_heartbeat = any_camera_progressed;
        up.pose_3d = fused.pose_3d;
        up.pose_2d = fused.pose_2d;
        up.x_std_m = fused.x_std_m;
        up.y_std_m = fused.y_std_m;
        up.yaw_std_rad = fused.yaw_std_rad;
        if (fused.valid) {
          std::set<int32_t> unique_tags;
          double min_amb = std::numeric_limits<double>::infinity();
          for (size_t ci = 0;
               ci < synced.inputs.size() && ci < fused.per_camera_poses.size();
               ++ci) {
            if (!fused.per_camera_poses[ci].included_in_fusion) continue;
            for (const auto& t : synced.inputs[ci].result.tags) {
              if (t.valid && t.tag_id >= 0 &&
                  layout_copy.FindTag(t.tag_id) != nullptr) {
                unique_tags.insert(t.tag_id);
              }
            }
            if (std::isfinite(synced.inputs[ci].result.pose.ambiguity_ratio)) {
              min_amb = std::min(min_amb,
                                 synced.inputs[ci].result.pose.ambiguity_ratio);
            }
          }
          up.tag_count = static_cast<int32_t>(unique_tags.size());
          up.tag_ids.assign(unique_tags.begin(), unique_tags.end());
          up.ambiguity = std::isfinite(min_amb) ? min_amb : 0.0;
        }
        up.max_disagreement_m = fused.max_disagreement_m;
        up.max_disagreement_deg = fused.max_disagreement_deg;
        up.disagreement_alert = fused.disagreement_alert;
        up.contributing_cameras = fused.contributing_cameras;
        const bool nt4_synced_now = nt4_adapter_->clock_synced();
        const uint64_t nt4_gen_now = nt4_adapter_->connect_generation();
        if (nt4_gen_now != last_nt4_connect_gen ||
            (!nt4_synced_now && nt4_was_clock_synced)) {
          frame_reuse.Reset();
          last_nt4_connect_gen = nt4_gen_now;
        }
        nt4_was_clock_synced = nt4_synced_now;
        if (fused.valid) {
          frame_reuse.ResetIfClockRewound(
              fused.timestamp_ns,
              static_cast<int64_t>(vision::kStaleFrameThresholdMs) *
                  vision::kNsPerMs);
          if (const auto scales =
                  frame_reuse.StdDevScales(synced.inputs, fused)) {
            up.x_std_m *= scales->position_scale;
            up.y_std_m *= scales->position_scale;
            up.yaw_std_rad *= scales->yaw_scale;
          } else {
            // No unpublished frame contributed: reuse the last timestamp so the
            // adapter skips duplicate pose publication and only advances the
            // heartbeat.
            up.timestamp_ns = frame_reuse.last_published_timestamp_ns();
          }
        }
        if (nt4_adapter_->PublishFusedPose(up)) {
          frame_reuse.MarkPublished(synced.inputs, fused);
        }
      }

      fused_opt = std::move(fused);
    }

    // Update inbound WPILib /FMSInfo/* state & crash-safe MatchVideoRecorder
    // telemetry (~10 Hz + immediate phase/event edges) strictly off-lock.
    {
      const vision::FmsState fms_state =
          nt4_adapter_ ? nt4_adapter_->LatestFmsState() : vision::FmsState{};
      bool fms_changed = false;
      {
        std::lock_guard lock(config_mu_);
        fms_changed = !vision::FmsLogicalStateEqual(latest_fms_, fms_state);
        latest_fms_ = fms_state;
      }

      const bool telemetry_due =
          fms_changed || !has_sent_match_telemetry ||
          now_ns < last_match_telemetry_ns ||
          (now_ns - last_match_telemetry_ns) >= kMatchTelemetryIntervalNs;
      bool rec_changed = false;
      if (match_recorder_ && telemetry_due) {
        FusionSnapshot telem_fused;
        if (fused_opt.has_value()) {
          telem_fused = *fused_opt;
        } else {
          std::lock_guard lock(config_mu_);
          telem_fused = latest_fusion_;
        }
        const auto& telem_inputs =
            synced_opt.has_value() ? synced_opt->inputs : latest_inputs;

        vision::MatchTelemetrySnapshot msnap;
        msnap.fusion.valid = telem_fused.valid;
        msnap.fusion.x_m = telem_fused.pose_2d.x_m;
        msnap.fusion.y_m = telem_fused.pose_2d.y_m;
        msnap.fusion.yaw_deg = telem_fused.pose_2d.yaw_rad * vision::kRadToDeg;
        msnap.fusion.max_disagreement_m = telem_fused.max_disagreement_m;
        msnap.fusion.disagreement_alert = telem_fused.disagreement_alert;
        msnap.fusion.contributing_cameras = telem_fused.contributing_cameras;

        std::set<int32_t> unique_tags;
        msnap.cameras.reserve(telem_inputs.size());
        for (size_t ci = 0; ci < telem_inputs.size(); ++ci) {
          const auto& in = telem_inputs[ci];
          vision::MatchCameraTelemetry ct;
          ct.key = in.stable_key;
          ct.name = in.name;
          ct.valid = in.result.pose.valid;
          ct.pose_trust = in.pose_trust;
          ct.tag_count = in.result.pose.tag_count;
          ct.ambiguity = in.result.pose.ambiguity_ratio;
          ct.reproj_error_px = in.result.pose.reproj_rms_px;
          ct.fps = (ci < cam_live_fps.size()) ? cam_live_fps[ci] : 0.0;
          ct.high_ambiguity_warning = in.result.high_ambiguity_warning;
          ct.quarantined = (in.pre_exclude_reason == "quarantined");
          for (const auto& t : in.result.tags) {
            if (t.valid && t.tag_id >= 0) {
              ct.tag_ids.push_back(t.tag_id);
              if (ci < telem_fused.per_camera_poses.size() &&
                  telem_fused.per_camera_poses[ci].included_in_fusion &&
                  layout_copy.FindTag(t.tag_id) != nullptr) {
                unique_tags.insert(t.tag_id);
              }
            }
          }
          msnap.cameras.push_back(std::move(ct));
        }
        msnap.fusion.tag_count = static_cast<uint32_t>(unique_tags.size());
        rec_changed =
            match_recorder_->UpdateFmsAndTelemetry(fms_state, msnap, now_ns);
        last_match_telemetry_ns = now_ns;
        has_sent_match_telemetry = true;
      }
      if (fms_changed || rec_changed) {
        BumpStateVersion();
      }
    }
  }
}

void VisionServer::AcceptLoop() {
  struct PendingHttpConn {
    int fd{-1};
    std::string rx;
    size_t header_end{std::string::npos};
    size_t content_len{0};
    bool content_len_parsed{false};
    int64_t deadline_ns{0};
  };
  std::vector<PendingHttpConn> pending;

  auto close_pending = [](PendingHttpConn& c) {
    if (c.fd >= 0) {
      ::close(c.fd);
      c.fd = -1;
    }
  };

  auto send_503_and_close = [](int fd) {
    static constexpr std::string_view kBusy =
        "HTTP/1.1 503 Service Unavailable\r\n"
        "Content-Type: application/json; charset=utf-8\r\n"
        "Content-Length: 27\r\n"
        "Connection: close\r\n\r\n"
        "{\"error\":\"server is busy\"}\n";
    int flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
    flags |= MSG_NOSIGNAL;
#endif
    (void)::send(fd, kBusy.data(), kBusy.size(), flags);
    ::close(fd);
  };

  auto reap_finished_workers = [&]() {
    std::vector<std::shared_ptr<HttpWorker>> finished;
    {
      std::lock_guard lk(http_workers_mu_);
      for (auto it = http_workers_.begin(); it != http_workers_.end();) {
        if ((*it)->done.load(std::memory_order_acquire)) {
          finished.push_back(std::move(*it));
          it = http_workers_.erase(it);
        } else {
          ++it;
        }
      }
    }
    for (auto& w : finished) {
      if (w && w->thread.joinable()) w->thread.join();
    }
  };

  while (running_.load(std::memory_order_acquire)) {
    reap_finished_workers();

    std::vector<pollfd> pfds;
    pfds.reserve(2 + pending.size());
    pfds.push_back({.fd = listen_fd_, .events = POLLIN, .revents = 0});
    const bool has_wake = (accept_wakeup_fds_[0] >= 0);
    if (has_wake) {
      pfds.push_back({.fd = accept_wakeup_fds_[0], .events = POLLIN, .revents = 0});
    }
    const size_t conn_offset = pfds.size();
    for (const auto& c : pending) {
      pfds.push_back({.fd = c.fd, .events = POLLIN, .revents = 0});
    }

    const int pr = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()),
                          kAcceptPollTimeoutMs);
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }

    if (has_wake && (pfds[1].revents & POLLIN)) {
      uint8_t wbuf[kAcceptWakeupBufBytes];
      while (::read(accept_wakeup_fds_[0], wbuf, sizeof(wbuf)) > 0) {
      }
      if (!running_.load(std::memory_order_acquire)) break;
    }

    const int64_t now_ns = NowNs();

    // Accept all queued incoming TCP connections non-blockingly.
    if (pfds[0].revents & POLLIN) {
      for (int accepted = 0; accepted < kMaxAcceptBurstPerPoll; ++accepted) {
        const int cfd = ::accept(listen_fd_, nullptr, nullptr);
        if (cfd < 0) break;
        {
          const int fdfl = ::fcntl(cfd, F_GETFD, 0);
          if (fdfl >= 0) ::fcntl(cfd, F_SETFD, fdfl | FD_CLOEXEC);
        }
        int one = 1;
        ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
        ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
        const int fl = ::fcntl(cfd, F_GETFL, 0);
        if (fl >= 0) ::fcntl(cfd, F_SETFL, fl | O_NONBLOCK);
        if (pending.size() >= kMaxPendingHttpConns) {
          send_503_and_close(cfd);
          continue;
        }
        PendingHttpConn pc;
        pc.fd = cfd;
        pc.deadline_ns = now_ns + kPendingHttpReadDeadlineNs;
        pending.push_back(std::move(pc));
      }
    }

    // Advance non-blocking HTTP request reads; dispatch complete requests to
    // the bounded worker pool without ever blocking accept_thread_.
    // Track pfd_idx independently of i because erasing entries from pending
    // shifts remaining elements left while pfds stays indexed by the pre-erase
    // order (newly accepted connections at the tail have pfd_idx >= pfds.size()).
    size_t pfd_idx = conn_offset;
    for (size_t i = 0; i < pending.size();) {
      auto& c = pending[i];
      const short rev =
          (pfd_idx < pfds.size()) ? pfds[pfd_idx].revents : 0;
      ++pfd_idx;
      bool drop = false;
      bool ready = false;

      if (now_ns > c.deadline_ns || (rev & (POLLERR | POLLNVAL))) {
        drop = true;
      } else if (rev & (POLLIN | POLLHUP)) {
        char buf[kHttpRecvChunkBytes];
        for (int reads = 0; reads < kMaxNonBlockingRecvReads; ++reads) {
          const ssize_t n = ::recv(c.fd, buf, sizeof(buf), 0);
          if (n > 0) {
            c.rx.append(buf, static_cast<size_t>(n));
            if (c.header_end == std::string::npos) {
              c.header_end = c.rx.find("\r\n\r\n");
              if (c.header_end == std::string::npos &&
                  c.rx.size() >= kMaxHttpHeaderBytes) {
                drop = true;
                break;
              }
            }
            if (c.header_end != std::string::npos && !c.content_len_parsed) {
              c.content_len_parsed = true;
              const std::string_view hdr_view =
                  std::string_view(c.rx).substr(0, c.header_end + 2);
              const HttpFramingResult framing = ParseHttpFraming(
                  hdr_view, MaxHttpBodyBytesForHeaderBlock(hdr_view));
              if (framing.status != HttpFramingStatus::kOk) {
                // Hand off immediately so HandleHttpClientImpl emits the exact
                // 400 / 413 / 501 response without waiting for an invalid body.
                c.content_len = 0;
                ready = true;
                break;
              }
              c.content_len = framing.content_length;
              // Hand large model uploads directly to an HTTP worker thread so
              // AcceptLoop never stalls or hits the 2 s small-request deadline.
              if (c.content_len > kMaxHttpBodyBytes) {
                ready = true;
                break;
              }
            }
            if (c.header_end != std::string::npos &&
                c.rx.size() >=
                    c.header_end + kHttpHeaderTerminatorBytes + c.content_len) {
              ready = true;
              break;
            }
          } else if (n == 0) {
            if (c.header_end != std::string::npos) {
              // Peer half-closed after headers with an incomplete body: hand
              // off so HandleHttpClientImpl returns 400 without routing.
              ready = true;
            } else {
              drop = true;
            }
            break;
          } else {
            if (errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) {
              drop = true;
            }
            break;
          }
        }
      }

      if (ready) {
        const int ready_fd = c.fd;
        std::string ready_req = std::move(c.rx);
        pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(i));

        reap_finished_workers();
        bool spawned = false;
        {
          std::lock_guard lk(http_workers_mu_);
          if (http_workers_.size() < kMaxConcurrentHttpWorkers &&
              running_.load(std::memory_order_acquire) &&
              !stopping_.load(std::memory_order_acquire)) {
            // Restore blocking mode with bounded timeouts only when handing to
            // a worker thread; keep O_NONBLOCK if rejecting with 503.
            const int fl = ::fcntl(ready_fd, F_GETFL, 0);
            if (fl >= 0) ::fcntl(ready_fd, F_SETFL, fl & ~O_NONBLOCK);
            auto worker = std::make_shared<HttpWorker>();
            worker->fd = ready_fd;
            active_http_fds_.insert(ready_fd);
            worker->thread = std::thread([this, ready_fd,
                                          req_str = std::move(ready_req),
                                          worker]() mutable {
              HandleHttpClient(ready_fd, std::move(req_str), worker);
            });
            http_workers_.push_back(std::move(worker));
            spawned = true;
          }
        }
        if (!spawned) {
          send_503_and_close(ready_fd);
        }
        continue;
      }

      if (drop) {
        close_pending(c);
        pending.erase(pending.begin() + static_cast<std::ptrdiff_t>(i));
        continue;
      }
      ++i;
    }
  }

  for (auto& c : pending) close_pending(c);
}

bool VisionServer::IsMatchLocked() const {
  std::lock_guard lock(config_mu_);
  return match_lock_;
}

VisionConfig VisionServer::BuildVisionConfigLocked() const {
  VisionConfig vc;
  vc.schema_version = kConfigSchemaVersion;
  vc.match_lock = match_lock_;
  vc.disagreement_threshold_m = disagreement_threshold_m_;
  vc.disagreement_threshold_deg = disagreement_threshold_deg_;
  vc.field_layout_path = layout_path_;
  vc.match_recording = match_recording_settings_;
  vc.fms_stream_policy = fms_stream_policy_;
  if (nt4_adapter_) {
    vc.nt4 = Nt4SettingsFromConfig(nt4_adapter_->GetConfig());
  }
  for (const auto& [k, entry] : preserved_unselected_cameras_) {
    vc.cameras[k] = entry;
  }
  for (const auto& cam : cameras_) {
    std::lock_guard lk(cam->mu);
    if (cam->persisted_offline &&
        !vision::IsCameraEntryConfigured(cam->config)) {
      continue;
    }
    vc.cameras[cam->stable_key] = cam->config;
  }
  return vc;
}

void VisionServer::ClearCameraQuarantine(
    const std::string& stable_key, const std::shared_ptr<CameraSlot>& cam) {
  std::unordered_map<std::string, CameraQuarantineState> q_snap;
  {
    std::lock_guard qlk(quarantine_mu_);
    quarantine_monitor_.Clear(stable_key);
    if (cam) {
      // Clear atomic flag INSIDE quarantine_mu_ so FusionAndNtLoop cannot
      // latch quarantine in between Clear() and store(false).
      cam->quarantined.store(false, std::memory_order_release);
    }
    quarantine_epoch_.fetch_add(1, std::memory_order_acq_rel);
    q_snap = quarantine_monitor_.SnapshotStates();
  }
  {
    std::lock_guard lock(config_mu_);
    latest_quarantine_states_ = std::move(q_snap);
    auto& q_keys = latest_fusion_.quarantined_camera_keys;
    auto& q_names = latest_fusion_.quarantined_cameras;
    for (size_t i = 0; i < q_keys.size();) {
      if (q_keys[i] == stable_key) {
        q_keys.erase(q_keys.begin() + static_cast<std::ptrdiff_t>(i));
        if (i < q_names.size()) {
          q_names.erase(q_names.begin() + static_cast<std::ptrdiff_t>(i));
        }
      } else {
        ++i;
      }
    }
    for (auto& pp : latest_fusion_.per_camera_poses) {
      if (pp.stable_key == stable_key && pp.exclude_reason == "quarantined") {
        pp.exclude_reason.clear();
      }
    }
  }
}

void VisionServer::ResetCameraQuarantineStreak(const std::string& stable_key) {
  std::lock_guard qlk(quarantine_mu_);
  quarantine_monitor_.ResetStreak(stable_key);
}

void VisionServer::RemoveCameraQuarantine(const std::string& stable_key) {
  std::unordered_map<std::string, CameraQuarantineState> q_snap;
  {
    std::lock_guard qlk(quarantine_mu_);
    quarantine_monitor_.Remove(stable_key);
    quarantine_epoch_.fetch_add(1, std::memory_order_acq_rel);
    q_snap = quarantine_monitor_.SnapshotStates();
  }
  {
    std::lock_guard lock(config_mu_);
    latest_quarantine_states_ = std::move(q_snap);
    auto& q_keys = latest_fusion_.quarantined_camera_keys;
    auto& q_names = latest_fusion_.quarantined_cameras;
    for (size_t i = 0; i < q_keys.size();) {
      if (q_keys[i] == stable_key) {
        q_keys.erase(q_keys.begin() + static_cast<std::ptrdiff_t>(i));
        if (i < q_names.size()) {
          q_names.erase(q_names.begin() + static_cast<std::ptrdiff_t>(i));
        }
      } else {
        ++i;
      }
    }
  }
}

void VisionServer::ClearAllCameraQuarantines() {
  const auto cams = SnapshotCameras();
  {
    std::lock_guard qlk(quarantine_mu_);
    quarantine_monitor_.ClearAll();
    for (const auto& cam : cams) {
      if (cam) {
        cam->quarantined.store(false, std::memory_order_release);
      }
    }
    quarantine_epoch_.fetch_add(1, std::memory_order_acq_rel);
  }
  {
    std::lock_guard lock(config_mu_);
    latest_quarantine_states_.clear();
    latest_fusion_.quarantined_camera_keys.clear();
    latest_fusion_.quarantined_cameras.clear();
    for (auto& pp : latest_fusion_.per_camera_poses) {
      if (pp.exclude_reason == "quarantined") {
        pp.exclude_reason.clear();
      }
    }
  }
}

nlohmann::json VisionServer::BuildCameraStateJson(
    CameraSlot* cam, const FieldLayout& layout, int64_t now_ns,
    const CameraQuarantineState* quarantine_state) const {
  CameraMode req_mode{};
  CameraMode neg_mode{};
  bool src_mode_mismatch = false;
  ControlCapabilities caps{};
  ControlReadback ctrl_rb{};
  CameraFault fault = CameraFault::kNone;
  std::string src_fault_msg;
  bool src_connected = false;
  std::string device_id = cam->stable_key;
  std::vector<CameraMode> supported_modes;
  bool has_source = false;

  const auto rstats =
      cam->runner ? cam->runner->GetStats() : CameraRunnerStats{};
  std::string backend_name;
  if (cam->runner) {
    if (auto pipe = cam->runner->pipeline()) {
      backend_name = pipe->ActiveBackendName();
    }
    cam->runner->WithSourceSnapshot([&](CameraSource* src) {
      if (src) {
        has_source = true;
        req_mode = src->RequestedMode();
        neg_mode = src->NegotiatedMode();
        src_mode_mismatch = src->mode_mismatch();
        caps = src->GetControlCapabilities();
        ctrl_rb = src->GetActualControls();
        fault = src->fault();
        src_fault_msg = src->fault_message();
        src_connected = src->IsConnected();
        device_id = src->device_id();
        supported_modes = src->SupportedModes();
      }
    });
  }

  CameraQuarantineState q_state;
  if (quarantine_state != nullptr) {
    q_state = *quarantine_state;
  } else {
    std::lock_guard qlk(quarantine_mu_);
    q_state = quarantine_monitor_.GetState(cam->stable_key);
  }

  std::lock_guard lk(cam->mu);

  if (!has_source) {
    req_mode = cam->config.requested_mode;
    neg_mode = cam->config.requested_mode;
    ctrl_rb.requested = cam->config.controls;
    ctrl_rb.actual = cam->config.controls;
    fault = CameraFault::kBusDropped;
    src_connected = false;
  }

  const double frame_age_ms =
      !cam->config.enabled
          ? 0.0
          : ComputeCameraFrameAgeMs(rstats, cam->last_reopen_ns, now_ns);
  const bool cam_stale =
      cam->config.enabled && IsCameraStale(rstats, cam->last_reopen_ns, now_ns);

  const bool fps_window_valid = (rstats.actual_fps > 0.0);
  double live_fps = rstats.actual_fps;
  if (!cam->config.enabled || cam->persisted_offline ||
      fault != CameraFault::kNone || !src_connected ||
      frame_age_ms > kFpsZeroFrameAgeMs) {
    live_fps = 0.0;
  } else if (!fps_window_valid && rstats.frames_processed > 0) {
    live_fps = neg_mode.fps;
  }

  const bool fps_degraded =
      cam->config.enabled && !cam->persisted_offline &&
      fault == CameraFault::kNone && src_connected &&
      ((neg_mode.fps < req_mode.fps * kNegotiatedFpsDegradedRatio) ||
       (fps_window_valid && frame_age_ms <= vision::kStaleFrameThresholdMs &&
        live_fps > kMinMeasuredLiveFps &&
        live_fps < req_mode.fps * kMeasuredFpsDegradedRatio));
  const bool mode_mismatch = src_mode_mismatch || fps_degraded;

  const bool exposure_ignored =
      ctrl_rb.exposure_mismatch ||
      (!ctrl_rb.requested.auto_exposure && !caps.manual_exposure_supported);
  const bool gain_ignored =
      ctrl_rb.gain_mismatch ||
      (!ctrl_rb.requested.auto_gain && !caps.manual_gain_supported);

  const bool identify_active = (now_ns < cam->identify_until_ns);
  const double identify_remaining_ms =
      identify_active
          ? static_cast<double>(cam->identify_until_ns - now_ns) *
                vision::kMsPerNs
          : 0.0;

  const bool ext_valid = cam->config.HasValidExtrinsics();
  const bool pose_capable =
      vision::HasEnabledAprilTagStage(cam->config.pipeline_stages);

  std::string status = "ok";
  std::string fault_msg = src_fault_msg;
  if (fault_msg.empty() && fault != CameraFault::kNone) {
    fault_msg = std::string(CameraFaultDescription(fault));
  }

  if (cam->persisted_offline) {
    status = "disconnected";
    fault = CameraFault::kBusDropped;
    fault_msg =
        "Camera disconnected at boot — saved calibration and extrinsics "
        "preserved. Plug camera back in to resume.";
  } else if (!cam->config.enabled) {
    status = "disabled";
  } else if (!cam->pipeline_stages_valid) {
    status = "fault";
    fault_msg = cam->pipeline_stages_error.empty()
                    ? "Invalid pipeline_stages configuration."
                    : ("Invalid pipeline_stages: " + cam->pipeline_stages_error);
  } else if (fault == CameraFault::kPermissionDenied ||
             fault == CameraFault::kDeviceInUse ||
             fault == CameraFault::kOpenFailed) {
    status = "fault";
  } else if (fault == CameraFault::kBusDropped || !src_connected) {
    status = "disconnected";
    if (fault_msg.empty()) {
      fault_msg = "Camera disconnected or dropped off the USB bus.";
    }
  } else if (cam_stale) {
    status = "stale";
    if (fault_msg.empty()) {
      fault_msg = "Camera stream frozen (no new frames received).";
    }
  } else if (q_state.quarantined || mode_mismatch || exposure_ignored ||
             gain_ignored ||
             (pose_capable && !cam->calibrated_for_resolution) ||
             (pose_capable && !ext_valid) ||
             cam->port_swapped ||
             !cam->latest_result.unknown_tag_ids.empty() ||
             cam->latest_result.pose_trust == "high_ambiguity") {
    status = "degraded";
    if (fault_msg.empty()) {
      if (q_state.quarantined) {
        fault_msg =
            "Camera quarantined due to sustained pose bias — verify mount "
            "and clear quarantine.";
      } else if (cam->port_swapped) {
        fault_msg =
            "Physical USB port swap detected — verify mounts with Identify.";
      } else if (pose_capable && !ext_valid) {
        fault_msg =
            "Camera extrinsics invalid or out of range — pose publishing disabled.";
      } else if (pose_capable && !cam->calibrated_for_resolution) {
        const auto* existing_cal =
            cam->config.FindCalibration(neg_mode.width, neg_mode.height);
        const std::string res_key =
            CameraConfigEntry::ResolutionKey(neg_mode.width, neg_mode.height);
        if (existing_cal && IsPoorCalibrationQuality(*existing_cal)) {
          fault_msg = "Poor lens calibration for active resolution " + res_key +
                      " — pose output disabled.";
        } else {
          fault_msg = "No lens calibration for active resolution " + res_key + ".";
        }
      } else if (exposure_ignored) {
        fault_msg = !ctrl_rb.warning.empty()
                        ? ctrl_rb.warning
                        : "Manual exposure setting unsupported or ignored by driver.";
      } else if (!cam->latest_result.unknown_tag_ids.empty()) {
        fault_msg = "Detected AprilTag IDs not in loaded field layout.";
      } else if (fps_degraded) {
        fault_msg = "Camera delivering significantly lower FPS than requested.";
      }
    }
  }

  nlohmann::json cals_json = nlohmann::json::object();
  for (const auto& [k, rec] : cam->config.calibrations) {
    cals_json[k] = CalibrationEntryForFrontend(rec);
  }

  nlohmann::json stages_arr = nlohmann::json::array();
  for (const auto& s : cam->config.pipeline_stages) {
    stages_arr.push_back(s.ToJson());
  }

  nlohmann::json modes_arr = nlohmann::json::array();
  for (const auto& m : supported_modes) {
    modes_arr.push_back({
        {"width", m.width},
        {"height", m.height},
        {"fps", m.fps},
        {"format", PixelFormatToConfigString(m.format)},
    });
  }

  nlohmann::json latest_res_json = nullptr;
  if (rstats.frames_processed > 0 || cam->latest_result.sequence_number > 0) {
    latest_res_json = cam->latest_result.ToJson();
    latest_res_json["frame_age_ms"] = frame_age_ms;
    latest_res_json["calibrated_for_resolution"] = cam->calibrated_for_resolution;
    if (!pose_capable) {
      latest_res_json["pose_trust"] = "no_apriltag";
      if (latest_res_json.contains("pose") &&
          latest_res_json["pose"].is_object()) {
        latest_res_json["pose"]["valid"] = false;
      }
    } else {
      if (!cam->calibrated_for_resolution) {
        latest_res_json["pose_trust"] = "uncalibrated";
        if (latest_res_json.contains("pose") &&
            latest_res_json["pose"].is_object()) {
          latest_res_json["pose"]["valid"] = false;
        }
      }
      if (!ext_valid) {
        latest_res_json["pose_trust"] = "invalid";
        latest_res_json["error"] = "invalid_extrinsics";
        if (latest_res_json.contains("pose") &&
            latest_res_json["pose"].is_object()) {
          latest_res_json["pose"]["valid"] = false;
        }
      }
    }
    if (latest_res_json.contains("tags") && latest_res_json["tags"].is_array()) {
      for (auto& tj : latest_res_json["tags"]) {
        const int32_t tid = tj.value("tag_id", -1);
        tj["in_layout"] = (layout.FindTag(tid) != nullptr);
      }
    }
  }

  std::string cap_notice = caps.notes;
  if (cap_notice.empty() && !ctrl_rb.warning.empty()) {
    cap_notice = ctrl_rb.warning;
  }
  if (cap_notice.empty() && !caps.manual_exposure_supported) {
    cap_notice =
        "Manual exposure is not supported by this camera/AVFoundation driver.";
  }

  const double est_kbps = cam->config.stream.enabled
                              ? cam->bitrate_tracker.EstimateKbps(now_ns)
                              : 0.0;

  nlohmann::json cam_json = {
      {"stable_key", cam->stable_key},
      {"camera_id", cam->camera_id},
      {"name", cam->config.name},
      {"usb_port", cam->config.usb_port},
      {"hardware_id", vision::EffectiveCameraHardwareId(cam->config)},
      {"device_id", device_id},
      {"enabled", cam->config.enabled},
      {"persisted_offline", cam->persisted_offline},
      {"status", status},
      {"os_fault", std::string(CameraFaultToString(fault))},
      {"fault_message", fault_msg},
      {"port_swapped", cam->port_swapped},
      {"quarantined", q_state.quarantined},
      {"quarantine_reason", q_state.reason},
      {"quarantine_residual_m",
       q_state.quarantined ? q_state.ewma_residual_m : 0.0},
      {"quarantine_residual_deg",
       q_state.quarantined ? q_state.ewma_residual_deg : 0.0},
      {"latency_calibration",
       {{"active", cam->latency_cal.active},
        {"sample_count", cam->latency_cal.vision_samples.size()},
        {"gyro_sample_count", cam->latency_cal.gyro_samples.size()},
        {"elapsed_s",
         (cam->latency_cal.active && now_ns > cam->latency_cal.started_ns)
             ? static_cast<double>(now_ns - cam->latency_cal.started_ns) *
                   vision::kSecondsPerNs
             : 0.0}}},
      {"identify_active", identify_active},
      {"identify_remaining_ms", identify_remaining_ms},
      {"active_backend", backend_name},
      {"supported_modes", std::move(modes_arr)},
      {"requested_mode",
       {{"width", req_mode.width},
        {"height", req_mode.height},
        {"fps", req_mode.fps},
        {"format", PixelFormatToConfigString(req_mode.format)}}},
      {"negotiated_mode",
       {{"width", neg_mode.width},
        {"height", neg_mode.height},
        {"fps", neg_mode.fps},
        {"format", PixelFormatToConfigString(neg_mode.format)}}},
      {"mode_mismatch", mode_mismatch},
      {"fps_degraded", fps_degraded},
      {"actual_fps", live_fps},
      {"latency_ms", cam->latest_telemetry.latency_ms},
      {"frame_age_ms", frame_age_ms},
      {"estimated_bitrate_kbps", est_kbps},
      {"frames_captured", rstats.frames_captured},
      {"frames_processed", rstats.frames_processed},
      {"frames_dropped", rstats.dropped_frames},
      {"visible_tag_count", cam->latest_telemetry.visible_tag_count},
      {"requested_controls", CameraControlsToJson(ctrl_rb.requested)},
      {"actual_controls", CameraControlsToJson(ctrl_rb.actual)},
      {"capabilities",
       {{"manual_exposure_supported", caps.manual_exposure_supported},
        {"manual_gain_supported", caps.manual_gain_supported},
        {"min_exposure_ms", caps.min_exposure_ms},
        {"max_exposure_ms", caps.max_exposure_ms},
        {"min_gain", caps.min_gain},
        {"max_gain", caps.max_gain},
        {"notice", cap_notice}}},
      {"exposure_ignored", exposure_ignored},
      {"gain_ignored", gain_ignored},
      {"calibrated_for_resolution", cam->calibrated_for_resolution},
      {"active_calibration_key",
       CameraConfigEntry::ResolutionKey(neg_mode.width, neg_mode.height)},
      {"calibrations", std::move(cals_json)},
      {"calibration_session",
       CalibrationSessionForFrontend(cam->calibration_session)},
      {"extrinsics", ext_valid ? ExtrinsicsForFrontend(*cam->config.extrinsics)
                               : nlohmann::json(nullptr)},
      {"extrinsics_valid", ext_valid},
      {"latency_offset_ms", cam->config.latency_offset_ms},
      {"detector", cam->config.detector.ToJson()},
      {"pipeline_stages", std::move(stages_arr)},
      {"pose_capable", pose_capable},
      {"stream", cam->config.stream.ToJson()},
      {"latest_result", std::move(latest_res_json)},
  };
  if (!ext_valid) {
    cam_json["raw_invalid_extrinsics"] =
        cam->config.raw_invalid_extrinsics.has_value()
            ? *cam->config.raw_invalid_extrinsics
            : nlohmann::json(nullptr);
    cam_json["extrinsics_error"] = cam->config.extrinsics_error;
  }
  return cam_json;
}

nlohmann::json VisionServer::BuildMlCapabilitiesJson() const {
  nlohmann::json runtimes_arr = nlohmann::json::array();
  for (const auto& rt : vision::ListMlRuntimes()) {
    runtimes_arr.push_back(rt.ToJson());
  }
  nlohmann::json models_arr = nlohmann::json::array();
  for (const auto& m : ListModelsInDirectory(config_.models_dir)) {
    models_arr.push_back(m.ToJson());
  }
  return nlohmann::json{
      {"models_dir", config_.models_dir.string()},
      {"runtimes", std::move(runtimes_arr)},
      {"compute_units",
       nlohmann::json::array({"all", "cpu_and_ne", "cpu_and_gpu", "cpu_only"})},
      {"models", std::move(models_arr)},
  };
}

std::vector<std::string> VisionServer::ActiveSyntheticFieldGlbPathsForTesting()
    const {
  const auto cams = SnapshotCameras();
  std::vector<std::string> paths;
  paths.reserve(cams.size());
  for (const auto& cam : cams) {
    if (!cam || !cam->runner) continue;
    cam->runner->WithSource([&](CameraSource* src) {
      if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
        paths.push_back(syn->ActiveFieldGlbPath());
      }
    });
  }
  return paths;
}

nlohmann::json VisionServer::BuildField3dJson() const {
  std::string active_name;
  {
    std::lock_guard lock(config_mu_);
    active_name = active_field_mesh_name_;
  }
  nlohmann::json meshes_arr = nlohmann::json::array();
  for (const auto& m : ListFieldMeshesInDirectory(config_.fields_dir)) {
    meshes_arr.push_back(m.ToJson());
  }
  return nlohmann::json{
      {"fields_dir", config_.fields_dir.string()},
      {"active_mesh", std::move(active_name)},
      {"metal_renderer_available", vision::IsMetalFieldRendererAvailable()},
      {"meshes", std::move(meshes_arr)},
  };
}

bool VisionServer::ApplyFieldMeshToSyntheticCameras(
    const std::filesystem::path& glb_path,
    std::string* error) {
  // Validate the full .glb container once strictly off-lock (never inside
  // `CameraRunner::SourceHolder::mu`, and even in live mode with 0 synthetic
  // cameras) before updating camera sources.
  if (!glb_path.empty()) {
    FieldLayout layout_copy;
    {
      std::lock_guard lock(config_mu_);
      layout_copy = layout_;
    }
    vision::GlbLoadOptions load_opts;
    load_opts.align_layout = &layout_copy;
    vision::FieldSceneMesh probe;
    if (!vision::LoadGlbFromFile(glb_path, load_opts, &probe, error)) {
      return false;
    }
  }

  const auto cams = SnapshotCameras();
  std::vector<std::pair<std::shared_ptr<CameraSlot>, std::string>> applied_prev;
  applied_prev.reserve(cams.size());
  const std::string target_str = glb_path.string();

  for (const auto& cam : cams) {
    if (!cam || !cam->runner) continue;
    bool ok = true;
    bool was_synthetic = false;
    std::string prev_path;
    std::string cam_err;
    cam->runner->WithSource([&](CameraSource* src) {
      if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
        was_synthetic = true;
        prev_path = syn->ActiveFieldGlbPath();
        ok = syn->UpdateFieldGlbPath(target_str, &cam_err,
                                     /*validate_file=*/false);
      }
    });
    if (!ok) {
      for (const auto& [prev_cam, old_glb] : applied_prev) {
        if (!prev_cam || !prev_cam->runner) continue;
        prev_cam->runner->WithSource([&](CameraSource* src) {
          if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
            (void)syn->UpdateFieldGlbPath(old_glb, nullptr,
                                          /*validate_file=*/false);
          }
        });
      }
      if (error) {
        *error = cam_err.empty() ? "failed loading 3D field mesh" : cam_err;
      }
      return false;
    }
    if (was_synthetic) {
      applied_prev.emplace_back(cam, std::move(prev_path));
    }
  }
  return true;
}

void VisionServer::OnCatalogFieldMeshInstalled(
    std::string_view mesh_name,
    const std::filesystem::path& resolved_path) {
  if (stopping_.load(std::memory_order_acquire) || mesh_name.empty() ||
      resolved_path.empty()) {
    return;
  }
  {
    std::lock_guard lock(config_mu_);
    if (!active_field_mesh_path_.empty()) {
      return;
    }
  }
  std::string load_err;
  if (!ApplyFieldMeshToSyntheticCameras(resolved_path, &load_err)) {
    std::fprintf(
        stderr,
        "WARNING: Failed auto-activating downloaded 3D field mesh '%s': %s\n",
        std::string(mesh_name).c_str(),
        load_err.empty() ? "invalid .glb" : load_err.c_str());
    return;
  }
  bool rollback = false;
  std::filesystem::path rollback_path;
  {
    std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
    std::lock_guard lock(config_mu_);
    if (match_lock_ || !active_field_mesh_path_.empty()) {
      rollback = true;
      rollback_path = active_field_mesh_path_;
    } else {
      active_field_mesh_name_ = std::string(mesh_name);
      active_field_mesh_path_ = resolved_path;
      field_mesh_explicitly_disabled_ = false;
    }
  }
  if (rollback) {
    (void)ApplyFieldMeshToSyntheticCameras(rollback_path, nullptr);
    return;
  }
  BumpStateVersion();
}

nlohmann::json VisionServer::BuildSlamSummaryJson(int64_t now_ns) const {
  std::vector<std::string> enabled_depth_cameras;
  for (const auto& cam : SnapshotCameras()) {
    if (!cam) continue;
    std::lock_guard lk(cam->mu);
    if (cam->config.enabled && !cam->persisted_offline &&
        cam->pipeline_stages_valid &&
        HasEnabledDepthStage(cam->config.pipeline_stages)) {
      enabled_depth_cameras.push_back(cam->stable_key);
    }
  }
  nlohmann::json summary =
      slam_mapper_ ? slam_mapper_->GetSummary(now_ns).ToJson()
                   : vision::SlamSummary{}.ToJson();
  const bool has_depth = !enabled_depth_cameras.empty();
  summary["enabled_depth_cameras"] = std::move(enabled_depth_cameras);
  summary["has_depth_pipeline"] = has_depth;
  if (!has_depth) {
    summary["active"] = false;
    summary["frame_mode"] = "inactive";
  }
  return summary;
}

void VisionServer::SyncSlamActiveState() {
  if (!slam_mapper_) return;
  bool any_depth = false;
  for (const auto& cam : SnapshotCameras()) {
    if (!cam) continue;
    std::lock_guard lk(cam->mu);
    if (cam->config.enabled && !cam->persisted_offline &&
        cam->pipeline_stages_valid &&
        HasEnabledDepthStage(cam->config.pipeline_stages)) {
      any_depth = true;
      break;
    }
  }
  if (!any_depth) {
    slam_mapper_->Reset();
  }
}

nlohmann::json VisionServer::BuildAppSnapshotJson() const {
  const int64_t now_ns = NowNs();
  const SystemHealth health = health_monitor_.Sample();
  const auto nt_cfg = nt4_adapter_->GetConfig();
  const bool nt_connected = nt4_adapter_->is_connected();
  const bool nt_clock_synced = nt4_adapter_->clock_synced();
  const bool nt_publishing = nt4_adapter_->publishing_active();
  const std::string nt_addr = nt4_adapter_->resolved_address();
  const int nt_last_connect_errno = nt4_adapter_->last_connect_errno();

  // Snapshot config metadata and camera handles under config_mu_, then release
  // config_mu_ BEFORE invoking runner->WithSource()/GetStats() or JSON hashing.
  std::vector<std::shared_ptr<CameraSlot>> cams;
  FieldLayout layout_copy;
  bool match_lock_copy = false;
  bool unlock_requires_token = false;
  std::vector<std::string> config_warnings_copy;
  std::string config_load_error_copy;
  std::string layout_load_error_copy;
  std::string active_fault_scenario_copy;
  std::string active_fault_camera_copy;
  double total_kbps = 0.0;
  ClockSyncSnapshot clock_sync_copy;
  FusionSnapshot fusion_copy;
  std::unordered_map<std::string, CameraQuarantineState> quarantine_copy;
  vision::FmsState fms_copy;
  std::string fms_stream_policy_copy;
  bool config_corrupt_dirty_copy = false;
  uint64_t saved_hash_copy = 0;
  VisionConfig vc_copy;
  {
    std::lock_guard lock(config_mu_);
    cams = cameras_;
    layout_copy = layout_;
    match_lock_copy = match_lock_;
    unlock_requires_token = !unlock_token_.empty();
    config_warnings_copy = config_warnings_;
    config_load_error_copy = config_load_error_;
    layout_load_error_copy = layout_load_error_;
    active_fault_scenario_copy = active_fault_scenario_;
    active_fault_camera_copy = active_fault_camera_;
    total_kbps = fusion_bitrate_.EstimateKbps(now_ns);
    clock_sync_copy = latest_clock_sync_;
    fusion_copy = latest_fusion_;
    quarantine_copy = latest_quarantine_states_;
    fms_copy = latest_fms_;
    fms_stream_policy_copy = fms_stream_policy_;
    config_corrupt_dirty_copy = config_corrupt_dirty_;
    saved_hash_copy = saved_config_hash_;
    vc_copy = BuildVisionConfigLocked();
  }

  nlohmann::json devices_arr = nlohmann::json::array();
  for (const auto& cam : cams) {
    std::lock_guard lk(cam->mu);
    devices_arr.push_back({{"id", cam->stable_key}, {"name", cam->config.name}});
  }

  nlohmann::json tags_arr = nlohmann::json::array();
  for (const auto& t : layout_copy.tags) {
    const auto p2 = t.wpi_pose.ToPose2d();
    tags_arr.push_back({
        {"id", t.id},
        {"x_m", t.wpi_pose.x_m},
        {"y_m", t.wpi_pose.y_m},
        {"z_m", t.wpi_pose.z_m},
        {"yaw_rad", p2.yaw_rad},
        {"size_m", t.tag_size_m},
    });
  }

  nlohmann::json cameras_arr = nlohmann::json::array();
  for (const auto& cam : cams) {
    const auto qit = quarantine_copy.find(cam->stable_key);
    const CameraQuarantineState* q_ptr =
        (qit != quarantine_copy.end()) ? &qit->second : nullptr;
    const CameraQuarantineState empty_q{};
    auto cj = BuildCameraStateJson(cam.get(), layout_copy, now_ns,
                                   q_ptr ? q_ptr : &empty_q);
    total_kbps += cj.value("estimated_bitrate_kbps", 0.0);
    cameras_arr.push_back(std::move(cj));
  }

  std::string nt_warning;
  if (nt_cfg.enabled && !nt_connected) {
    if (active_fault_scenario_copy == "wrong_team") {
      nt_warning = "Wrong FRC team number (" +
                   std::to_string(nt_cfg.team_number) + ") — cannot reach " +
                   nt_addr;
    } else {
#if defined(__APPLE__)
      constexpr bool kIsMacOsHost = true;
#else
      constexpr bool kIsMacOsHost = false;
#endif
      nt_warning = BuildNt4DisconnectedWarning(nt_addr, nt_last_connect_errno,
                                               kIsMacOsHost);
    }
  } else if (nt_cfg.enabled && nt_connected && !nt_clock_synced) {
    nt_warning =
        "Connected to NT4 — waiting for RTT clock sync before publishing poses";
  } else if (nt_cfg.enabled && nt_connected && !nt_publishing) {
    nt_warning = "Connected to NT4 but not actively publishing vision poses";
  }

  const bool unsaved =
      config_corrupt_dirty_copy || IsConfigDirty(vc_copy, saved_hash_copy);

  nlohmann::json field_image_json = nullptr;
  if (layout_copy.field_image.has_value()) {
    const auto& img = *layout_copy.field_image;
    field_image_json = {
        {"path", img.path},
        {"top_px", img.top_px},
        {"left_px", img.left_px},
        {"bottom_px", img.bottom_px},
        {"right_px", img.right_px},
    };
  }

  const bool is_talos_transport = (config_.robot_transport == "talos");
  const bool sim_mode_active =
      config_.sim_mode && config_.demo_mode && config_.replay_dir.empty();
  nlohmann::json talos_json = nullptr;
  if (is_talos_transport) {
    if (config_.talos_status_fn) {
      talos_json = config_.talos_status_fn();
    } else {
      const bool ext_connected =
          config_.external_transport &&
          config_.external_transport->is_connected();
      talos_json = DefaultTalosStatusJson(ext_connected, sim_mode_active);
    }
  }
  nlohmann::json nt4_json = nullptr;
  if (!is_talos_transport) {
    nt4_json = {
        {"enabled", nt_cfg.enabled},
        {"connected", nt_connected},
        {"clock_synced", nt_clock_synced},
        {"publish_detections_json", nt_cfg.publish_detections_json},
        {"use_imu_prior", nt_cfg.use_imu_prior},
        {"resolved_address", nt_addr},
        {"server_host", nt_cfg.server_host},
        {"server_port", nt_cfg.server_port},
        {"team_number", nt_cfg.team_number},
        {"table_prefix", nt_cfg.table_prefix},
        {"sim_robot_pose_topic", nt_cfg.sim_robot_pose_topic},
        {"sim_pose_active", nt4_adapter_->HasActiveSimRobotPose()},
        {"gyro_rotation2d_topic", nt_cfg.gyro_rotation2d_topic},
        {"publishing_active", nt_publishing},
        {"last_publish_age_ms", nt4_adapter_->last_publish_age_ms()},
        {"server_offset_us", nt4_adapter_->server_time_offset_us()},
        {"frames_published", nt4_adapter_->frames_published()},
        {"warning", nt_warning.empty() ? nlohmann::json(nullptr)
                                       : nlohmann::json(nt_warning)},
    };
  }

  nlohmann::json snap = {
      {"version", "1.1.0"},
      {"bundle_id", config_.bundle_id},
      {"binary_sha256", config_.binary_sha256},
      {"gpu_available", VisionPipeline::IsGpuBackendAvailable()},
      {"robot_transport", config_.robot_transport},
      {"demo_mode", config_.demo_mode && config_.replay_dir.empty()},
      {"sim_mode", sim_mode_active},
      {"replay_mode", !config_.replay_dir.empty()},
      {"match_lock", match_lock_copy},
      {"match_lock_unlock_requires_token", unlock_requires_token},
      {"unsaved_changes", unsaved},
      {"config_warnings", std::move(config_warnings_copy)},
      {"config_path", config_path_.string()},
      {"bandwidth_kbps", total_kbps},
      {"bandwidth_cap_kbps", config_.bandwidth_cap_kbps},
      {"radio_bandwidth_limit_kbps", vision::kFrcVh109RadioLimitKbps},
      {"active_fault_scenario", active_fault_scenario_copy},
      {"active_fault_camera",
       active_fault_camera_copy.empty()
           ? nlohmann::json(nullptr)
           : nlohmann::json(active_fault_camera_copy)},
      {"system_health", health.ToJson()},
      {"field",
       {
           {"name", layout_copy.name},
           {"length_m", layout_copy.length_m},
           {"width_m", layout_copy.width_m},
           {"layout_version", layout_copy.layout_version},
           {"layout_sha256", layout_copy.layout_sha256()},
           {"layout_hash", layout_copy.layout_hash_short()},
           {"origin_convention",
            std::string(FieldOriginConventionToString(
                layout_copy.origin_convention))},
           {"field_image", std::move(field_image_json)},
           {"tags", std::move(tags_arr)},
       }},
      {"nt4", std::move(nt4_json)},
      {"talos", std::move(talos_json)},
      {"fms", fms_copy.ToJson()},
      {"fms_stream_policy", fms_stream_policy_copy},
      {"fms_stream_mode_active",
       std::string(ActiveFmsStreamMode(fms_copy, fms_stream_policy_copy))},
      {"stream_shed_for_fms",
       ShouldShedBrowserVideoForFms(fms_copy, fms_stream_policy_copy)},
      {"match_recording", match_recorder_
                              ? match_recorder_->GetStatusJson(now_ns)
                              : vision::MatchRecordingStatus{}.ToJson()},
      {"clock_sync", ToJson(clock_sync_copy)},
      {"fusion", ToJson(fusion_copy)},
      {"devices", std::move(devices_arr)},
      {"recording",
       {
           {"output_dir", config_.record_dir.string()},
           {"dir", config_.record_dir.string()},
           {"frames_written", recorder_ ? recorder_->frames_written() : 0},
           {"bytes_written", recorder_ ? recorder_->bytes_written() : 0},
           {"max_bytes", recorder_ ? recorder_->max_bytes() : 0},
       }},
      {"ml_capabilities", BuildMlCapabilitiesJson()},
      {"field_3d", BuildField3dJson()},
      {"asset_catalog", catalog_downloader_
                            ? catalog_downloader_->BuildStatusJson()
                            : nlohmann::json::array()},
      {"slam", BuildSlamSummaryJson(now_ns)},
      {"cameras", std::move(cameras_arr)},
  };
  if (!config_load_error_copy.empty()) {
    snap["config_load_error"] = config_load_error_copy;
  }
  if (!layout_load_error_copy.empty()) {
    snap["layout_load_error"] = layout_load_error_copy;
  }
  return snap;
}

std::string VisionServer::BuildLegacyStatusJson() const {
  auto snap = BuildAppSnapshotJson();
  snap["uptime_s"] = snap["system_health"]["process_uptime_s"];
  snap["auto_record"] =
      worker_deps_ ? worker_deps_->auto_record.load() : false;
  auto cams = SnapshotCameras();
  if (!cams.empty() && cams[0]->runner && cams[0]->runner->pipeline()) {
    snap["active_backend"] = cams[0]->runner->pipeline()->ActiveBackendName();
    snap["detector"] = snap["cameras"][0]["detector"];
  }
  return snap.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
}

std::string VisionServer::BuildLegacyCamerasJson() const {
  auto snap = BuildAppSnapshotJson();
  return snap["cameras"].dump(-1, ' ', false,
                              nlohmann::json::error_handler_t::replace);
}

void VisionServer::SendHttpResponse(int fd, int status,
                                    const std::string& content_type,
                                    const uint8_t* body, size_t body_len,
                                    const std::string& extra_headers) const {
  SendHttpResponseImpl(fd, status, content_type, body, body_len, extra_headers,
                       &stopping_);
}

void VisionServer::SendJson(int fd, int status, const nlohmann::json& j,
                            const std::string& extra_headers) const {
  const std::string s =
      j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  SendHttpResponse(fd, status, "application/json; charset=utf-8",
                   reinterpret_cast<const uint8_t*>(s.data()), s.size(),
                   extra_headers);
}

void VisionServer::SendMatchLocked(int fd) const {
  SendJson(fd, kHttpStatusLocked,
           {{"error",
             "Match Lock is active. Unlock Match Lock before changing camera, "
             "calibration, field layout, recording, or NetworkTables settings."},
            {"match_lock", true}});
}

nlohmann::json VisionServer::BuildVis2MetadataJson(
    CameraSlot* cam, bool is_thumb, const FieldLayout& layout,
    const FusionSnapshot& fusion_copy, double total_bandwidth_kbps,
    int64_t now_ns, uint64_t& seq_out, bool& has_fresh_frame_out,
    bool& send_pixels_out, std::shared_ptr<const Frame>& frame_out,
    uint32_t& src_w_out, uint32_t& src_h_out, double& stream_scale_out,
    int& stream_quality_out, int quality_cap) const {
  // Lean hot-path VIS2 metadata builder: omits static SupportedModes(),
  // GetControlCapabilities(), GetActualControls(), CalibrationSession JSON,
  // calibrations map, pipeline_stages, detector settings, and extrinsics while
  // preserving every field consumed by web/src/types.ts Vis2PacketMeta.
  bool has_source = false;
  CameraMode req_mode;
  CameraMode neg_mode;
  bool src_mode_mismatch = false;
  CameraFault fault = CameraFault::kNone;
  bool src_connected = false;

  const auto rstats =
      cam->runner ? cam->runner->GetStats() : CameraRunnerStats{};
  if (cam->runner) {
    cam->runner->WithSourceSnapshot([&](CameraSource* src) {
      if (src) {
        has_source = true;
        req_mode = src->RequestedMode();
        neg_mode = src->NegotiatedMode();
        src_mode_mismatch = src->mode_mismatch();
        fault = src->fault();
        src_connected = src->IsConnected();
      }
    });
  }

  std::lock_guard lk(cam->mu);

  if (!has_source) {
    req_mode = cam->config.requested_mode;
    neg_mode = cam->config.requested_mode;
    fault = CameraFault::kBusDropped;
    src_connected = false;
  }

  const double frame_age_ms =
      !cam->config.enabled
          ? 0.0
          : ComputeCameraFrameAgeMs(rstats, cam->last_reopen_ns, now_ns);
  const bool cam_stale =
      cam->config.enabled && IsCameraStale(rstats, cam->last_reopen_ns, now_ns);

  const bool fps_window_valid = (rstats.actual_fps > 0.0);
  double live_fps = rstats.actual_fps;
  if (!cam->config.enabled || cam->persisted_offline ||
      fault != CameraFault::kNone || !src_connected ||
      frame_age_ms > kFpsZeroFrameAgeMs) {
    live_fps = 0.0;
  } else if (!fps_window_valid && rstats.frames_processed > 0) {
    live_fps = neg_mode.fps;
  }

  const bool fps_degraded =
      cam->config.enabled && !cam->persisted_offline &&
      fault == CameraFault::kNone && src_connected &&
      ((neg_mode.fps < req_mode.fps * kNegotiatedFpsDegradedRatio) ||
       (fps_window_valid && frame_age_ms <= vision::kStaleFrameThresholdMs &&
        live_fps > kMinMeasuredLiveFps &&
        live_fps < req_mode.fps * kMeasuredFpsDegradedRatio));
  const bool mode_mismatch = src_mode_mismatch || fps_degraded;
  const bool controls_degraded = !rstats.controls_applied;
  const bool identify_active = (now_ns < cam->identify_until_ns);
  const bool ext_valid = cam->config.HasValidExtrinsics();
  const bool pose_capable =
      vision::HasEnabledAprilTagStage(cam->config.pipeline_stages);

  std::string status = "ok";
  if (cam->persisted_offline) {
    status = "disconnected";
    fault = CameraFault::kBusDropped;
  } else if (!cam->config.enabled) {
    status = "disabled";
  } else if (!cam->pipeline_stages_valid) {
    status = "fault";
  } else if (fault == CameraFault::kPermissionDenied ||
             fault == CameraFault::kDeviceInUse ||
             fault == CameraFault::kOpenFailed) {
    status = "fault";
  } else if (fault == CameraFault::kBusDropped || !src_connected) {
    status = "disconnected";
  } else if (cam_stale) {
    status = "stale";
  } else if (mode_mismatch || controls_degraded ||
             (pose_capable && !cam->calibrated_for_resolution) ||
             (pose_capable && !ext_valid) ||
             cam->port_swapped ||
             !cam->latest_result.unknown_tag_ids.empty() ||
             cam->latest_result.pose_trust == "high_ambiguity") {
    status = "degraded";
  }

  nlohmann::json result_json = cam->latest_result.ToJson();
  if (rstats.frames_processed > 0 || cam->latest_result.sequence_number > 0) {
    result_json["frame_age_ms"] = frame_age_ms;
    result_json["calibrated_for_resolution"] = cam->calibrated_for_resolution;
    if (!pose_capable) {
      result_json["pose_trust"] = "no_apriltag";
      if (result_json.contains("pose") && result_json["pose"].is_object()) {
        result_json["pose"]["valid"] = false;
      }
    } else {
      if (!cam->calibrated_for_resolution) {
        result_json["pose_trust"] = "uncalibrated";
        if (result_json.contains("pose") && result_json["pose"].is_object()) {
          result_json["pose"]["valid"] = false;
        }
      }
      if (!ext_valid) {
        result_json["pose_trust"] = "invalid";
        result_json["error"] = "invalid_extrinsics";
        if (result_json.contains("pose") && result_json["pose"].is_object()) {
          result_json["pose"]["valid"] = false;
        }
      }
    }
    if (result_json.contains("tags") && result_json["tags"].is_array()) {
      for (auto& tj : result_json["tags"]) {
        const int32_t tid = tj.value("tag_id", -1);
        tj["in_layout"] = (layout.FindTag(tid) != nullptr);
      }
    }
  }

  seq_out = cam->latest_result.sequence_number;
  const bool stream_enabled = cam->config.stream.enabled;
  stream_scale_out = std::clamp(cam->config.stream.scale, kMinRuntimeStreamScale,
                                kMaxRuntimeStreamScale);
  stream_quality_out = std::clamp(cam->config.stream.quality, kMinJpegQuality,
                                  kMaxJpegQuality);
  if (quality_cap > 0) {
    stream_quality_out = std::min(stream_quality_out, quality_cap);
  }
  const bool live_ok =
      cam->config.enabled && !cam->persisted_offline &&
      status != "disconnected" && status != "fault" && status != "stale" &&
      cam->latest_frame && cam->latest_frame->holds_image();
  has_fresh_frame_out = live_ok;
  send_pixels_out = live_ok && stream_enabled;
  if (send_pixels_out) {
    frame_out = cam->latest_frame;
    src_w_out = frame_out->width();
    src_h_out = frame_out->height();
  } else {
    frame_out.reset();
    src_w_out = cam->config.requested_mode.width;
    src_h_out = cam->config.requested_mode.height;
  }

  const double est_kbps =
      stream_enabled ? cam->bitrate_tracker.EstimateKbps(now_ns) : 0.0;

  nlohmann::json meta = {
      {"stable_key", cam->stable_key},
      {"camera_name", cam->config.name},
      {"is_thumb", is_thumb},
      {"stream_enabled", stream_enabled},
      {"source_width", src_w_out},
      {"source_height", src_h_out},
      {"frame_age_ms", frame_age_ms},
      {"actual_fps", live_fps},
      {"latency_ms", cam->latest_telemetry.latency_ms},
      {"estimated_bitrate_kbps", est_kbps},
      {"total_bandwidth_kbps", total_bandwidth_kbps},
      {"status", std::move(status)},
      {"os_fault", std::string(CameraFaultToString(fault))},
      {"identify_active", identify_active},
      {"pose_capable", pose_capable},
      {"calibrated_for_resolution", cam->calibrated_for_resolution},
      {"result", std::move(result_json)},
  };
  if (!is_thumb || cam->camera_id == 0) {
    meta["fusion"] = ToJson(fusion_copy);
  }
  if (cam->latest_truth.has_value()) {
    meta["truth"] = {{"x_m", cam->latest_truth->x_m},
                     {"y_m", cam->latest_truth->y_m},
                     {"yaw_rad", cam->latest_truth->yaw_rad}};
  }
  return meta;
}

std::vector<uint8_t> VisionServer::BuildVis2PacketForCamera(
    CameraSlot* cam, bool is_thumb, const FieldLayout& layout_copy,
    const FusionSnapshot& fusion_copy, double stream_kbps, int64_t now_ns,
    uint64_t& seq_out, bool& has_fresh_frame_out, int quality_cap) {
  std::shared_ptr<const Frame> frame_copy;
  uint32_t src_w = 0, src_h = 0;
  double stream_scale = kInitialStreamScale;
  int stream_quality = vision::kDefaultStreamQuality;
  bool send_pixels = false;

  nlohmann::json meta = BuildVis2MetadataJson(
      cam, is_thumb, layout_copy, fusion_copy, stream_kbps, now_ns, seq_out,
      has_fresh_frame_out, send_pixels, frame_copy, src_w, src_h, stream_scale,
      stream_quality, quality_cap);

  std::vector<uint8_t> gray_scratch;
  std::vector<uint8_t> dst_gray;
  std::vector<uint8_t> jpeg_bytes;
  uint32_t dst_w = 0, dst_h = 0;
  uint32_t flags = is_thumb ? kVis2FlagThumb : 0u;
  const uint8_t* payload_ptr = nullptr;
  size_t payload_len = 0;

  if (send_pixels && frame_copy && src_w > 0 && src_h > 0) {
    const uint8_t* src_gray = frame_copy->AsGray8(gray_scratch);
    if (src_gray) {
      if (is_thumb) {
        dst_w = std::min(src_w, kThumbnailMaxWidthPx);
        dst_h = std::max<uint32_t>(
            kMinStreamHeightPx,
            static_cast<uint32_t>(
                std::round(static_cast<double>(dst_w) * src_h / src_w)) &
                ~1u);
      } else {
        dst_w = std::max<uint32_t>(
            kMinStreamWidthPx,
            static_cast<uint32_t>(std::round(src_w * stream_scale)) & ~1u);
        dst_h = std::max<uint32_t>(
            kMinStreamHeightPx,
            static_cast<uint32_t>(std::round(src_h * stream_scale)) & ~1u);
      }
      DownsampleGray8(src_gray, src_w, src_h, dst_w, dst_h, dst_gray);

      const int q =
          is_thumb ? std::min(stream_quality, kThumbnailMaxJpegQuality)
                   : stream_quality;
      if (EncodeGray8Jpeg(dst_gray.data(), dst_w, dst_h, q, jpeg_bytes) &&
          !jpeg_bytes.empty()) {
        flags |= kVis2FlagJpeg;
        payload_ptr = jpeg_bytes.data();
        payload_len = jpeg_bytes.size();
        meta["is_jpeg"] = true;
      } else {
        payload_ptr = dst_gray.data();
        payload_len = dst_gray.size();
        meta["is_jpeg"] = false;
      }
    } else {
      meta["is_jpeg"] = false;
    }
  } else {
    meta["is_jpeg"] = false;
  }

  meta["stream_width"] = dst_w;
  meta["stream_height"] = dst_h;
  return EncodeVis2Packet(
      flags, dst_w, dst_h,
      meta.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace),
      payload_ptr, payload_len);
}

void VisionServer::BroadcastLoop() {
  const bool bw_cap_active = std::isfinite(config_.bandwidth_cap_kbps) &&
                             config_.bandwidth_cap_kbps > 0.0;
  const double bw_cap_bytes_per_sec =
      bw_cap_active ? (config_.bandwidth_cap_kbps * kBytesPerSecondPerKbps)
                    : 0.0;
  const double bw_max_burst_bytes = bw_cap_bytes_per_sec * kBwBucketMaxBurstS;
  double bw_tokens_bytes = bw_max_burst_bytes;
  int64_t prev_bw_refill_ns = 0;
  size_t bw_video_rr_tick = 0;
  size_t bw_fusion_client_rr_idx = 0;
  AdaptiveJpegQuality adaptive_quality(
      config_.bandwidth_cap_kbps, kInitialStreamQuality, kMinAdaptiveJpegQuality);

  auto queued_tx_bytes = [](const WsClient& c) noexcept -> size_t {
    size_t total = 0;
    for (const auto& f : c.tx_queue) {
      total += f.bytes.size();
    }
    return total;
  };

  auto enqueue_video = [&](WsClient& c, std::vector<uint8_t> bytes,
                           const std::string& cam_key,
                           size_t active_cam_count) -> bool {
    const size_t start_idx = (c.tx_offset > 0 ? 1u : 0u);
    // Coalesce per-camera first: replacing an unsent queued frame for the SAME
    // camera keeps latency low without ever evicting a sibling camera on
    // multi-camera grids (e.g. 4-camera Overview).
    for (size_t idx = start_idx; idx < c.tx_queue.size(); ++idx) {
      if (c.tx_queue[idx].kind == WsClient::OutFrameKind::kVideo &&
          c.tx_queue[idx].camera_key == cam_key) {
        const size_t old_size = c.tx_queue[idx].bytes.size();
        const size_t cur_bytes = queued_tx_bytes(c);
        if (cur_bytes - old_size + bytes.size() > kMaxWsClientTxQueueBytes) {
          return false;
        }
        c.tx_queue[idx].bytes = std::move(bytes);
        return true;
      }
    }

    const size_t max_video_slots =
        std::max<size_t>(kMaxQueuedVideoFrames, active_cam_count);
    size_t vid_count = 0;
    for (const auto& f : c.tx_queue) {
      if (f.kind == WsClient::OutFrameKind::kVideo) ++vid_count;
    }
    if (vid_count >= max_video_slots) {
      // Drop oldest unsent queued video frame (skipping index 0 if partially
      // transmitted) so slow clients never stall fast clients or bloat RAM.
      for (size_t idx = start_idx; idx < c.tx_queue.size(); ++idx) {
        if (c.tx_queue[idx].kind == WsClient::OutFrameKind::kVideo) {
          c.tx_queue.erase(c.tx_queue.begin() +
                           static_cast<std::ptrdiff_t>(idx));
          break;
        }
      }
    }
    if (queued_tx_bytes(c) + bytes.size() > kMaxWsClientTxQueueBytes) {
      return false;
    }
    c.tx_queue.push_back(WsClient::OutFrame{
        std::move(bytes), cam_key, WsClient::OutFrameKind::kVideo});
    return true;
  };

  auto enqueue_coalesced = [&](WsClient& c, std::vector<uint8_t> bytes,
                               WsClient::OutFrameKind kind) {
    const size_t start_idx = (c.tx_offset > 0 ? 1u : 0u);
    for (size_t idx = start_idx; idx < c.tx_queue.size(); ++idx) {
      if (c.tx_queue[idx].kind == kind) {
        c.tx_queue[idx].bytes = std::move(bytes);
        if (queued_tx_bytes(c) > kMaxWsClientTxQueueBytes) {
          c.dead = true;
        }
        return;
      }
    }
    if (queued_tx_bytes(c) + bytes.size() > kMaxWsClientTxQueueBytes) {
      c.dead = true;
      return;
    }
    c.tx_queue.push_back(WsClient::OutFrame{std::move(bytes), {}, kind});
  };

  auto enqueue_pong = [&](WsClient& c, std::vector<uint8_t> bytes) {
    size_t pong_count = 0;
    for (const auto& f : c.tx_queue) {
      if (f.kind == WsClient::OutFrameKind::kPong) ++pong_count;
    }
    if (pong_count >= kMaxQueuedPongFrames) {
      const size_t start_idx = (c.tx_offset > 0 ? 1u : 0u);
      for (size_t idx = start_idx; idx < c.tx_queue.size(); ++idx) {
        if (c.tx_queue[idx].kind == WsClient::OutFrameKind::kPong) {
          c.tx_queue.erase(c.tx_queue.begin() +
                           static_cast<std::ptrdiff_t>(idx));
          break;
        }
      }
    }
    if (queued_tx_bytes(c) + bytes.size() > kMaxWsClientTxQueueBytes) {
      c.dead = true;
      return;
    }
    c.tx_queue.push_back(WsClient::OutFrame{
        std::move(bytes), {}, WsClient::OutFrameKind::kPong});
  };

  while (running_.load(std::memory_order_acquire)) {
    {
      const bool active_ws = has_ws_clients_.load(std::memory_order_acquire);
      const int wait_ms =
          active_ws ? kBroadcastLoopIntervalMs : kBroadcastIdleIntervalMs;
      std::unique_lock lk(stop_mu_);
      stop_cv_.wait_for(lk, std::chrono::milliseconds(wait_ms), [&]() {
        return !running_.load(std::memory_order_acquire) ||
               (!active_ws && has_ws_clients_.load(std::memory_order_acquire));
      });
    }
    if (!running_.load(std::memory_order_acquire)) break;
    if (!has_ws_clients_.load(std::memory_order_acquire)) {
      prev_bw_refill_ns = NowNs();
      bw_tokens_bytes = bw_max_burst_bytes;
      continue;
    }
    const int64_t now_ns = NowNs();
    const uint64_t cur_state_ver =
        worker_deps_ ? worker_deps_->state_version.load(std::memory_order_acquire)
                     : 1u;

    // Snapshot shared client handles without holding ws_mu_ across network I/O,
    // JSON building, or JPEG encoding.
    std::vector<std::shared_ptr<WsClient>> clients;
    {
      std::lock_guard ws_lock(ws_mu_);
      clients = ws_clients_;
    }
    if (clients.empty()) {
      prev_bw_refill_ns = now_ns;
      bw_tokens_bytes = bw_max_burst_bytes;
      continue;
    }

    // 1. Poll & parse inbound control frames from all WS clients (strict 64 KiB
    //    RX bound + immediate disconnect on oversized or protocol-error frames).
    for (auto& c : clients) {
      if (!c || c->dead || c->fd < 0) continue;
      pollfd pfd{.fd = c->fd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 0) > 0) {
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
          c->dead = true;
          continue;
        }
        if (pfd.revents & POLLIN) {
          uint8_t tmp[kWsRecvChunkBytes];
          for (int reads = 0; reads < kMaxWsRecvReadsPerTick; ++reads) {
            const ssize_t n = ::recv(c->fd, tmp, sizeof(tmp), 0);
            if (n > 0) {
              if (c->rx_buf.size() + static_cast<size_t>(n) >
                  kMaxWsControlRxBytes) {
                SendNonBlockingWsClose(c->fd, kWsCloseCodeMessageTooBig);
                c->rx_buf.clear();
                c->dead = true;
                break;
              }
              c->rx_buf.insert(c->rx_buf.end(), tmp, tmp + n);
            } else if (n == 0) {
              c->dead = true;
              break;
            } else {
              if (errno == EINTR) continue;
              if (errno != EAGAIN && errno != EWOULDBLOCK) c->dead = true;
              break;
            }
          }
        }
      }
      if (!c->dead && !c->rx_buf.empty()) {
        try {
          while (!c->dead && !c->rx_buf.empty()) {
            const WsControlFrameStatus hdr_status =
                InspectInboundWsControlHeader(c->rx_buf, kMaxWsControlRxBytes);
            if (hdr_status == WsControlFrameStatus::kIncomplete) {
              break;
            }
            if (hdr_status == WsControlFrameStatus::kTooLarge ||
                hdr_status == WsControlFrameStatus::kProtocolError) {
              SendNonBlockingWsClose(
                  c->fd, hdr_status == WsControlFrameStatus::kTooLarge
                             ? kWsCloseCodeMessageTooBig
                             : kWsCloseCodeProtocolError);
              c->rx_buf.clear();
              c->dead = true;
              break;
            }
            nt4::WsFrame ws_frame;
            if (!nt4::TryDecodeWsFrame(c->rx_buf, ws_frame)) {
              SendNonBlockingWsClose(c->fd, kWsCloseCodeProtocolError);
              c->rx_buf.clear();
              c->dead = true;
              break;
            }
            if (ws_frame.opcode == nt4::WsOpcode::kText) {
              try {
                const auto j = nlohmann::json::parse(
                    ws_frame.payload.begin(), ws_frame.payload.end());
                if (j.is_object()) {
                  if (j.contains("select_camera") &&
                      j["select_camera"].is_string()) {
                    c->selected_camera_key =
                        j["select_camera"].get<std::string>();
                    c->last_sent_ns.erase(c->selected_camera_key);
                    c->last_sent_seq.erase(c->selected_camera_key);
                  }
                  if (j.contains("view") && j["view"].is_string()) {
                    const auto v = j["view"].get<std::string>();
                    if (v == "detail" || v == "overview" ||
                        v == "field" || v == "match") {
                      c->view = v;
                      c->last_fusion_revision = 0;
                      c->last_sent_ns.clear();
                      c->last_sent_seq.clear();
                    }
                  }
                }
              } catch (...) {
              }
            } else if (ws_frame.opcode == nt4::WsOpcode::kPing) {
              auto pong = nt4::EncodeWsFrame(
                  nt4::WsOpcode::kPong, ws_frame.payload.data(),
                  ws_frame.payload.size(), /*masked=*/false);
              enqueue_pong(*c, std::move(pong));
            } else if (ws_frame.opcode == nt4::WsOpcode::kClose) {
              const size_t code_len =
                  ws_frame.payload.size() >= kWsCloseCodeBytes
                      ? kWsCloseCodeBytes
                      : 0u;
              auto close_reply = nt4::EncodeWsFrame(
                  nt4::WsOpcode::kClose,
                  code_len ? ws_frame.payload.data() : nullptr, code_len,
                  /*masked=*/false);
              int send_flags = MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
              send_flags |= MSG_NOSIGNAL;
#endif
              (void)::send(c->fd, close_reply.data(), close_reply.size(),
                           send_flags);
              c->dead = true;
            }
          }
        } catch (...) {
          c->dead = true;
        }
      }
    }

    // 2. Push coalesced JSON state snapshots (every 2s or on mutation) and
    //    500ms heartbeats without growing tx_queue unboundedly on slow peers.
    std::optional<std::vector<uint8_t>> state_ws_frame;
    std::optional<std::vector<uint8_t>> heartbeat_ws_frame;
    for (auto& c : clients) {
      if (!c || c->dead) continue;
      const bool need_state =
          (c->last_state_version_sent != cur_state_ver) ||
          (now_ns - c->last_state_push_ns >= kWsStatePushIntervalNs);
      if (need_state) {
        if (!state_ws_frame.has_value()) {
          nlohmann::json msg = {
              {"type", "state"},
              {"snapshot", BuildAppSnapshotJson()},
          };
          const std::string s = msg.dump(
              -1, ' ', false, nlohmann::json::error_handler_t::replace);
          state_ws_frame = nt4::EncodeWsFrame(
              nt4::WsOpcode::kText,
              reinterpret_cast<const uint8_t*>(s.data()), s.size(), false);
        }
        enqueue_coalesced(*c, *state_ws_frame, WsClient::OutFrameKind::kState);
        c->last_state_push_ns = now_ns;
        c->last_heartbeat_ns = now_ns;
        c->last_state_version_sent = cur_state_ver;
      } else if (now_ns - c->last_heartbeat_ns >= kWsHeartbeatIntervalNs) {
        if (!heartbeat_ws_frame.has_value()) {
          const int64_t ts_ms =
              std::chrono::duration_cast<std::chrono::milliseconds>(
                  std::chrono::system_clock::now().time_since_epoch())
                  .count();
          const std::string hb = nlohmann::json{
              {"type", "heartbeat"}, {"timestamp_ms", ts_ms}}.dump();
          heartbeat_ws_frame = nt4::EncodeWsFrame(
              nt4::WsOpcode::kText,
              reinterpret_cast<const uint8_t*>(hb.data()), hb.size(), false);
        }
        enqueue_coalesced(*c, *heartbeat_ws_frame,
                          WsClient::OutFrameKind::kHeartbeat);
        c->last_heartbeat_ns = now_ns;
      }
    }

    // 3. Pose updates and VIS2 video share the aggregate bandwidth budget.
    if (bw_cap_active) {
      if (prev_bw_refill_ns == 0) {
        prev_bw_refill_ns = now_ns;
      } else if (now_ns > prev_bw_refill_ns) {
        const double dt_s = std::min(
            kMaxBwRefillStepS,
            static_cast<double>(now_ns - prev_bw_refill_ns) *
                vision::kSecondsPerNs);
        bw_tokens_bytes = std::min(
            bw_max_burst_bytes, bw_tokens_bytes + dt_s * bw_cap_bytes_per_sec);
        prev_bw_refill_ns = now_ns;
      }
    }

    std::vector<std::shared_ptr<CameraSlot>> cams;
    FieldLayout layout_copy;
    FusionSnapshot fusion_copy;
    uint64_t fusion_revision;
    double stream_kbps;
    std::string_view fms_stream_mode = kFmsStreamModeNone;
    {
      std::lock_guard lock(config_mu_);
      cams = cameras_;
      layout_copy = layout_;
      fusion_copy = latest_fusion_;
      fusion_revision = fusion_revision_;
      stream_kbps = fusion_bitrate_.EstimateKbps(now_ns);
      fms_stream_mode = ActiveFmsStreamMode(latest_fms_, fms_stream_policy_);
    }
    const bool shed_video_for_fms =
        (fms_stream_mode == vision::kFmsStreamPolicyShed);
    const bool fms_low_bw_active =
        (fms_stream_mode == vision::kFmsStreamPolicyLowBw);

    // Map views need the latest solve even when camera zero's video is paused.
    // Coalesce slow readers and serialize at most once per broadcast tick.
    const size_t client_count = clients.size();
    const size_t fusion_client_start =
        client_count > 0u ? (bw_fusion_client_rr_idx++ % client_count) : 0u;
    std::vector<uint8_t> fusion_ws;
    for (size_t cli_i = 0; cli_i < client_count; ++cli_i) {
      auto& c = clients[(fusion_client_start + cli_i) % client_count];
      if (!c || c->dead || (c->view != "field" && c->view != "match") ||
          c->last_fusion_revision == fusion_revision) {
        continue;
      }
      if (bw_cap_active && bw_tokens_bytes <= 0.0) break;
      if (fusion_ws.empty()) {
        fusion_ws = EncodeFusionUpdate(fusion_copy, now_ns);
      }
      enqueue_coalesced(*c, fusion_ws, WsClient::OutFrameKind::kFusion);
      c->last_fusion_revision = fusion_revision;
      if (bw_cap_active) {
        bw_tokens_bytes -= static_cast<double>(fusion_ws.size());
      }
    }

    std::unordered_map<std::string, std::shared_ptr<CameraSlot>> cam_by_k;
    cam_by_k.reserve(cams.size());
    for (const auto& cam : cams) {
      cam_by_k[cam->stable_key] = cam;
      std::lock_guard lk(cam->mu);
      if (cam->config.stream.enabled) {
        stream_kbps += cam->bitrate_tracker.EstimateKbps(now_ns);
      }
    }

    const int adaptive_quality_cap =
        bw_cap_active ? adaptive_quality.Update(stream_kbps, now_ns) : 0;

    const int effective_quality_cap =
        fms_low_bw_active
            ? (adaptive_quality_cap > 0
                   ? std::min(adaptive_quality_cap, kFmsLowBwMaxJpegQuality)
                   : kFmsLowBwMaxJpegQuality)
            : adaptive_quality_cap;

    if (shed_video_for_fms) {
      for (const auto& cam : cams) {
        if (!cam) continue;
        std::lock_guard lk(cam->mu);
        cam->bitrate_tracker.Clear();
      }
    }

    const size_t cam_count = shed_video_for_fms ? 0u : cams.size();
    const size_t cam_start =
        cam_count > 0u ? (bw_video_rr_tick % cam_count) : 0u;
    // Rotate clients once per full camera rotation so every (camera, client)
    // pair gets an equal turn even when cam_count and client_count share a
    // factor (e.g. 2 cameras and 2 browser tabs).
    const size_t video_client_start =
        (cam_count > 0u && client_count > 0u)
            ? ((bw_video_rr_tick / cam_count) % client_count)
            : 0u;
    if (cam_count > 0u) {
      ++bw_video_rr_tick;
    }
    for (size_t ci = 0; ci < cam_count; ++ci) {
      const auto& cam = cams[(cam_start + ci) % cam_count];

      // Pre-encode freshness and sequence check under a brief cam->mu lock so
      // unchanged or stale cameras never run JPEG encoding at 60 Hz only to be
      // discarded.
      const bool has_source = cam->runner && cam->runner->HasSource();
      const auto rstats =
          cam->runner ? cam->runner->GetStats() : CameraRunnerStats{};
      double primary_fps = kDefaultPrimaryStreamFps;
      bool stream_enabled = true;
      uint64_t peek_seq = 0;
      bool peek_fresh = false;
      {
        std::lock_guard lk(cam->mu);
        primary_fps = std::clamp(cam->config.stream.max_fps,
                                 kMinRuntimeStreamFps, kMaxRuntimeStreamFps);
        stream_enabled = cam->config.stream.enabled;
        if (!stream_enabled) {
          cam->bitrate_tracker.Clear();
        } else {
          peek_seq = cam->latest_result.sequence_number;
          const bool cam_stale =
              cam->config.enabled &&
              IsCameraStale(rstats, cam->last_reopen_ns, now_ns);
          peek_fresh = cam->config.enabled && !cam->persisted_offline &&
                       cam->pipeline_stages_valid && has_source &&
                       rstats.connected && (rstats.fault == CameraFault::kNone) &&
                       !cam_stale && cam->latest_frame &&
                       cam->latest_frame->holds_image();
        }
      }
      if (!stream_enabled) continue;  // Zero video wire bandwidth when paused!

      const int64_t primary_interval_ns = static_cast<int64_t>(
          static_cast<double>(vision::kNsPerS) / primary_fps);
      const int64_t thumb_interval_ns = static_cast<int64_t>(
          static_cast<double>(vision::kNsPerS) / kThumbnailFps);

      std::vector<uint8_t> primary_ws, thumb_ws;
      uint64_t primary_seq = 0, thumb_seq = 0;
      bool primary_built = false, thumb_built = false;
      bool primary_fresh = false, thumb_fresh = false;

      for (size_t cli_i = 0; cli_i < client_count; ++cli_i) {
        auto& c = clients[(video_client_start + cli_i) % client_count];
        if (!c || c->dead) continue;
        if (bw_cap_active && bw_tokens_bytes <= 0.0) {
          break;
        }
        const bool was_detail_selected =
            (c->view == "detail" && c->selected_camera_key == cam->stable_key);
        const bool is_primary = !fms_low_bw_active && was_detail_selected;
        // Overview thumbnails run at up to 10 Hz; Match feeds run at up to
        // 15 Hz; Field/background thumbnails stay at 2.5 Hz.
        // During FMS `low_bw` mode, all views are forced onto compact
        // thumbnails (<= kThumbnailMaxWidthPx, quality <= 50) at
        // <= kFmsLowBwMaxFps (4.0 Hz), never encoding full-res primary frames.
        int64_t interval_ns = thumb_interval_ns;
        if (is_primary) {
          interval_ns = primary_interval_ns;
        } else if (c->view == "overview") {
          interval_ns =
              std::max(primary_interval_ns, kOverviewThumbnailIntervalNs);
        } else if (c->view == "match") {
          interval_ns = std::max(primary_interval_ns, kMatchThumbnailIntervalNs);
        }
        if (fms_low_bw_active) {
          const int64_t low_bw_floor_ns =
              std::max(primary_interval_ns, kFmsLowBwIntervalNs);
          interval_ns = was_detail_selected
                            ? low_bw_floor_ns
                            : std::max(interval_ns, low_bw_floor_ns);
        }
        const int64_t last_ns = c->last_sent_ns[cam->stable_key];
        if (now_ns - last_ns < interval_ns) {
          continue;
        }
        // Gate BEFORE BuildVis2PacketForCamera (JPEG encode + metadata build).
        if (peek_fresh && c->last_sent_seq[cam->stable_key] == peek_seq &&
            peek_seq > 0) {
          continue;
        }
        if (!peek_fresh && (now_ns - last_ns < kWsStaleFrameResendIntervalNs)) {
          continue;
        }

        if (is_primary && !primary_built) {
          auto pkt = BuildVis2PacketForCamera(
              cam.get(), false, layout_copy, fusion_copy, stream_kbps,
              now_ns, primary_seq, primary_fresh, effective_quality_cap);
          primary_ws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, pkt.data(),
                                          pkt.size(), false);
          primary_built = true;
        } else if (!is_primary && !thumb_built) {
          auto pkt = BuildVis2PacketForCamera(
              cam.get(), true, layout_copy, fusion_copy, stream_kbps, now_ns,
              thumb_seq, thumb_fresh, effective_quality_cap);
          thumb_ws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, pkt.data(),
                                        pkt.size(), false);
          thumb_built = true;
        }

        const auto& ws_bytes = is_primary ? primary_ws : thumb_ws;
        const uint64_t cur_seq = is_primary ? primary_seq : thumb_seq;
        const bool is_fresh = is_primary ? primary_fresh : thumb_fresh;

        if (is_fresh && c->last_sent_seq[cam->stable_key] == cur_seq &&
            cur_seq > 0) {
          continue;
        }
        if (!is_fresh && (now_ns - last_ns < kWsStaleFrameResendIntervalNs)) {
          continue;
        }

        if (enqueue_video(*c, ws_bytes, cam->stable_key, cam_count)) {
          if (bw_cap_active) {
            bw_tokens_bytes -= static_cast<double>(ws_bytes.size());
          }
          c->last_sent_ns[cam->stable_key] = now_ns;
          if (is_fresh) c->last_sent_seq[cam->stable_key] = cur_seq;
        }
      }
    }

    // 4. Non-blocking per-client outbound flush + true multi-client bitrate
    //    metering + bounded frame-completion deadline against trickle readers.
    for (auto& c : clients) {
      if (!c || c->dead) continue;
      while (!c->tx_queue.empty()) {
        auto& front = c->tx_queue.front();
        if (c->tx_front_started_ns == 0) {
          c->tx_front_started_ns = now_ns;
        }
        const size_t remaining = front.bytes.size() - c->tx_offset;
        const ssize_t n =
            ::send(c->fd, front.bytes.data() + c->tx_offset, remaining,
#ifdef MSG_NOSIGNAL
                   MSG_NOSIGNAL
#else
                   0
#endif
            );
        if (n > 0) {
          c->tx_offset += static_cast<size_t>(n);
          c->tx_stalled_since_ns = 0;
          if (front.kind == WsClient::OutFrameKind::kFusion) {
            std::lock_guard lock(config_mu_);
            fusion_bitrate_.RecordBytes(now_ns, static_cast<size_t>(n));
          } else if (front.kind == WsClient::OutFrameKind::kVideo &&
                     !front.camera_key.empty()) {
            auto cit = cam_by_k.find(front.camera_key);
            if (cit != cam_by_k.end()) {
              std::lock_guard lk(cit->second->mu);
              cit->second->bitrate_tracker.RecordBytes(
                  now_ns, static_cast<size_t>(n));
            }
          }
          if (c->tx_offset >= front.bytes.size()) {
            c->tx_queue.pop_front();
            c->tx_offset = 0;
            c->tx_front_started_ns = 0;
          } else if (c->tx_front_started_ns > 0 &&
                     now_ns - c->tx_front_started_ns > kWsFrameSendDeadlineNs) {
            c->dead = true;
            break;
          }
        } else if (n < 0 && errno == EINTR) {
          continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
          if (c->tx_stalled_since_ns == 0) {
            c->tx_stalled_since_ns = now_ns;
          } else if (now_ns - c->tx_stalled_since_ns > kWsSendStallTimeoutNs) {
            c->dead = true;
          }
          if (c->tx_front_started_ns > 0 &&
              now_ns - c->tx_front_started_ns > kWsFrameSendDeadlineNs) {
            c->dead = true;
          }
          break;
        } else {
          c->dead = true;
          break;
        }
      }
    }

    // 5. Remove closed or stalled clients under ws_mu_
    bool any_dead = false;
    for (const auto& c : clients) {
      if (c && c->dead) {
        any_dead = true;
        break;
      }
    }
    if (any_dead) {
      std::lock_guard ws_lock(ws_mu_);
      for (auto it = ws_clients_.begin(); it != ws_clients_.end();) {
        if (!(*it) || (*it)->dead) {
          if (*it && (*it)->fd >= 0) {
            ::close((*it)->fd);
            (*it)->fd = -1;
          }
          it = ws_clients_.erase(it);
        } else {
          ++it;
        }
      }
      has_ws_clients_.store(!ws_clients_.empty(), std::memory_order_release);
    }
  }
}

bool VisionServer::SaveConfig(std::string* error_out, bool check_match_lock,
                              bool* was_locked_out) {
  if (was_locked_out) *was_locked_out = false;
  // Serialize disk writes via config_save_mu_ (ordered before config_mu_) so
  // SaveToFile()'s F_FULLFSYNC runs completely outside config_mu_ while
  // preventing concurrent .tmp.<pid> races and preserving saved_config_hash_
  // ordering.
  std::lock_guard save_lk(config_save_mu_);
  VisionConfig cfg;
  {
    std::lock_guard lock(config_mu_);
    if (check_match_lock && match_lock_) {
      if (was_locked_out) *was_locked_out = true;
      return false;
    }
    cfg = BuildVisionConfigLocked();
  }
  const uint64_t cfg_hash = ConfigContentHash(cfg);
  if (!SaveToFile(config_path_, cfg, error_out)) {
    return false;
  }
  std::lock_guard lock(config_mu_);
  saved_config_hash_ = cfg_hash;
  config_corrupt_dirty_ = false;
  config_load_error_.clear();
  std::vector<std::string> retained_warnings;
  for (const auto& cam : cameras_) {
    bool ext_valid = true;
    bool stages_valid = true;
    bool pose_capable = true;
    std::string stages_err;
    {
      std::lock_guard lk(cam->mu);
      cam->port_swapped = false;
      ext_valid = cam->config.HasValidExtrinsics();
      stages_valid = cam->pipeline_stages_valid;
      stages_err = cam->pipeline_stages_error;
      pose_capable =
          vision::HasEnabledAprilTagStage(cam->config.pipeline_stages);
    }
    if (pose_capable && !ext_valid) {
      const std::string prefix = "cameras[" + cam->stable_key + "].extrinsics";
      bool found = false;
      for (const auto& w : config_warnings_) {
        if (w.rfind(prefix, 0) == 0) {
          retained_warnings.push_back(w);
          found = true;
        }
      }
      if (!found) {
        retained_warnings.push_back(prefix + "_valid is false; marked invalid");
      }
    }
    if (!stages_valid) {
      const std::string prefix =
          "cameras[" + cam->stable_key + "].pipeline_stages";
      bool found = false;
      for (const auto& w : config_warnings_) {
        if (w.rfind(prefix, 0) == 0) {
          retained_warnings.push_back(w);
          found = true;
        }
      }
      if (!found) {
        retained_warnings.push_back(
            prefix + " invalid (" +
            (stages_err.empty() ? "invalid" : stages_err) +
            "); camera faulted");
      }
    }
  }
  config_warnings_ = std::move(retained_warnings);
  return true;
}

void VisionServer::PopulateNt4LayoutFieldsLocked(
    nt4::NetworkTablesConfig& nt_cfg) const {
  nt_cfg.layout_valid = layout_load_error_.empty();
  nt_cfg.layout_load_error = layout_load_error_;
  nt_cfg.layout_name = layout_.name;
  nt_cfg.layout_version = layout_.layout_version;
  nt_cfg.layout_sha256 = layout_.layout_sha256();
}

void VisionServer::SyncNt4Health() const {
  if (!nt4_adapter_) return;
  std::lock_guard health_lk(nt4_health_mu_);
  const auto cams = SnapshotCameras();
  const int64_t now_ns = NowNs();
  std::vector<std::string> invalid_ext_cams;
  std::vector<std::string> stage_fault_cams;
  std::vector<std::string> healthy_cams;
  std::vector<std::string> quarantined_cams;
  for (const auto& cam : cams) {
    if (!cam) continue;
    const bool has_source = cam->runner && cam->runner->HasSource();
    const auto rstats =
        cam->runner ? cam->runner->GetStats() : CameraRunnerStats{};
    const bool is_quarantined =
        cam->quarantined.load(std::memory_order_acquire);
    std::lock_guard lk(cam->mu);
    if (!cam->config.enabled || cam->persisted_offline) continue;
    const bool pose_capable =
        vision::HasEnabledAprilTagStage(cam->config.pipeline_stages);
    if (pose_capable && !cam->config.HasValidExtrinsics()) {
      invalid_ext_cams.push_back(cam->config.name);
    } else if (!cam->pipeline_stages_valid) {
      stage_fault_cams.push_back(cam->config.name);
    } else if (is_quarantined) {
      quarantined_cams.push_back(cam->config.name);
    } else {
      const bool src_ok = has_source && rstats.connected &&
                          (rstats.fault == CameraFault::kNone);
      const bool cam_stale = IsCameraStale(rstats, cam->last_reopen_ns, now_ns);
      if (src_ok && !cam_stale) {
        healthy_cams.push_back(cam->config.name);
      }
    }
  }
  nt4_adapter_->SetCameraHealthSets(
      std::move(invalid_ext_cams), std::move(stage_fault_cams),
      std::move(healthy_cams), std::move(quarantined_cams));
}

void VisionServer::PublishCameraUnhealthyToNt4(
    const std::shared_ptr<CameraSlot>& cam,
    const std::shared_ptr<WorkerDeps>& deps,
    std::string_view reason) {
  if (!cam || !deps) return;
  std::shared_ptr<nt4::NetworkTablesAdapter> pub_nt4;
  {
    std::lock_guard dlk(deps->mu);
    if (!deps->alive) return;
    pub_nt4 = deps->nt4;
  }
  const int64_t now_ns = deps->NowNs();
  const bool nt_synced = pub_nt4 && pub_nt4->clock_synced();
  const uint64_t healthy_pub_gen_before =
      cam->healthy_nt_pub_gen.load(std::memory_order_acquire);

  FrameResult res;
  CameraTelemetry tel;
  bool should_publish = false;
  {
    std::lock_guard lk(cam->mu);
    if (!cam->config.enabled || cam->persisted_offline) {
      return;
    }
    const bool ext_ok = cam->config.HasValidExtrinsics();
    const bool stages_ok = cam->pipeline_stages_valid;
    const bool pose_capable =
        vision::HasEnabledAprilTagStage(cam->config.pipeline_stages);
    res.camera_id = cam->camera_id;
    res.camera_name = cam->config.name;
    res.sequence_number = cam->latest_result.sequence_number;
    res.capture_time_ns = std::max(cam->latest_result.capture_time_ns, now_ns);
    res.width = cam->latest_result.width;
    res.height = cam->latest_result.height;
    // Keep res.success == stages_ok so a runtime USB unplug/stall marks the
    // camera unhealthy without falsely tagging it as pipeline-stage-faulted in
    // NetworkTablesAdapter::PublishFrame().
    res.success = stages_ok;
    res.calibrated_for_resolution = cam->calibrated_for_resolution;
    res.pose.valid = false;
    res.pose.tag_count = 0;
    if (!pose_capable) {
      res.pose_trust = "no_apriltag";
      if (!reason.empty()) {
        res.error_message = std::string(reason);
      }
    } else {
      res.pose_trust = ext_ok ? "invalid" : "invalid_extrinsics";
      if (!ext_ok) {
        res.error_message = "invalid_extrinsics";
      } else if (!reason.empty()) {
        res.error_message = std::string(reason);
      }
    }

    tel.camera_id = cam->camera_id;
    tel.camera_name = cam->config.name;
    tel.healthy = false;
    tel.frames_captured = cam->latest_telemetry.frames_captured;
    tel.frames_processed = cam->latest_telemetry.frames_processed;
    tel.frames_dropped = cam->latest_telemetry.frames_dropped;
    tel.fps = 0.0;
    tel.latency_ms = 0.0;
    tel.visible_tag_count = 0;
    tel.controls_applied = cam->latest_telemetry.controls_applied;

    cam->latest_result.pose.valid = false;
    cam->latest_result.pose.tag_count = 0;
    cam->latest_result.pose_trust = res.pose_trust;
    cam->latest_result.tags.clear();
    cam->recent_results.clear();
    cam->latest_telemetry = tel;
    cam->unhealthy_nt_published = (!pub_nt4 || nt_synced);
    cam->unhealthy_nt_pub_gen = healthy_pub_gen_before;
    should_publish = (pub_nt4 != nullptr);
  }
  if (should_publish) {
    pub_nt4->PublishFrame(res, tel);
  }
}

void VisionServer::ClearExtrinsicsWarningsLocked(std::string_view stable_key) {
  const std::string prefix = "cameras[" + std::string(stable_key) + "].extrinsics";
  config_warnings_.erase(
      std::remove_if(config_warnings_.begin(), config_warnings_.end(),
                     [&](const std::string& w) {
                       return w.rfind(prefix, 0) == 0;
                     }),
      config_warnings_.end());
}

void VisionServer::ClearPipelineStagesWarningsLocked(
    std::string_view stable_key) {
  const std::string prefix =
      "cameras[" + std::string(stable_key) + "].pipeline_stages";
  config_warnings_.erase(
      std::remove_if(config_warnings_.begin(), config_warnings_.end(),
                     [&](const std::string& w) {
                       return w.rfind(prefix, 0) == 0;
                     }),
      config_warnings_.end());
}

void VisionServer::ApplyFieldLayout(
    const FieldLayout& layout,
    const std::string& path,
    bool update_synthetic_sources,
    bool clear_layout_error,
    const std::pair<std::string, std::filesystem::path>*
        prevalidated_auto_mesh) {
  std::vector<std::shared_ptr<CameraSlot>> cams;
  std::string layout_err;
  std::string committed_mesh_path;
  {
    std::lock_guard lock(config_mu_);
    if (clear_layout_error) {
      layout_load_error_.clear();
    }
    layout_ = layout;
    layout_path_ = path;
    cams = cameras_;
    layout_err = layout_load_error_;
    if (prevalidated_auto_mesh != nullptr &&
        !prevalidated_auto_mesh->second.empty() &&
        config_.field_3d_path.empty() && active_field_mesh_path_.empty() &&
        !field_mesh_explicitly_disabled_) {
      active_field_mesh_name_ = prevalidated_auto_mesh->first;
      active_field_mesh_path_ = prevalidated_auto_mesh->second;
      committed_mesh_path = active_field_mesh_path_.string();
    }
  }
  for (const auto& cam : cams) {
    if (!cam || !cam->runner) continue;
    if (auto pipe = cam->runner->pipeline()) {
      pipe->UpdateFieldLayout(layout);
    }
    if (update_synthetic_sources) {
      cam->runner->WithSource([&](CameraSource* src) {
        if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
          syn->UpdateFieldLayout(layout);
          if (!committed_mesh_path.empty()) {
            (void)syn->UpdateFieldGlbPath(committed_mesh_path, nullptr,
                                          /*validate_file=*/false);
          }
        }
      });
    }
  }
  // If a concurrent `/api/field/mesh/select` changed the active mesh while we
  // were updating synthetic sources outside `config_mu_`, resync to the
  // authoritative active mesh path.
  if (!committed_mesh_path.empty() && update_synthetic_sources) {
    std::string authoritative_mesh_path;
    {
      std::lock_guard lock(config_mu_);
      authoritative_mesh_path = active_field_mesh_path_.string();
    }
    if (authoritative_mesh_path != committed_mesh_path) {
      for (const auto& cam : cams) {
        if (!cam || !cam->runner) continue;
        cam->runner->WithSource([&](CameraSource* src) {
          if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
            (void)syn->UpdateFieldGlbPath(authoritative_mesh_path, nullptr,
                                          /*validate_file=*/false);
          }
        });
      }
    }
  }
  if (slam_mapper_) {
    slam_mapper_->SetFieldLayout(layout);
  }
  if (nt4_adapter_) {
    nt4_adapter_->SetLayoutStatus(layout_err.empty(), layout_err, layout.name,
                                  layout.layout_version,
                                  layout.layout_sha256());
  }
  BumpStateVersion();
}

bool VisionServer::ApplyImportedConfig(const VisionConfig& imported,
                                       std::string* error,
                                       const nlohmann::json* raw_json,
                                       int* http_status,
                                       bool allow_match_lock_change) {
  // Acquire rescan_mu_ (honoring match_lock_gate_mu_ -> rescan_mu_ ->
  // config_mu_) so HotplugLoop cannot auto-rebind or detach camera slots while
  // full config import is committing.
  std::lock_guard topo_lock(rescan_mu_);
  if (http_status) *http_status = kHttpStatusBadRequest;

  if (!vision::IsValidFmsStreamPolicy(imported.fms_stream_policy)) {
    if (error) {
      *error = "invalid fms_stream_policy '" + imported.fms_stream_policy +
               "' (expected 'low_bw', 'shed', or 'normal')";
    }
    return false;
  }

  std::vector<std::shared_ptr<CameraSlot>> cams;
  std::string cur_layout_path;
  {
    std::lock_guard lock(config_mu_);
    if (match_lock_) {
      if (http_status) *http_status = kHttpStatusLocked;
      if (error) *error = "Match Lock is active.";
      return false;
    }
    if (imported.match_lock != match_lock_ && !allow_match_lock_change) {
      if (http_status) *http_status = kHttpStatusForbidden;
      if (error) *error = "unlock_token_required";
      return false;
    }
    cams = cameras_;
    cur_layout_path = layout_path_;
  }

  // Pre-validate every camera's calibrations and pipeline stages outside
  // config_mu_ before mutating any live state so a rejected configuration
  // cannot corrupt the running server or construct detectors unnecessarily.
  for (const auto& cam : cams) {
    auto it = imported.cameras.find(cam->stable_key);
    if (it == imported.cameras.end()) continue;
    const auto& src = it->second;
    for (const auto& [res_key, cal] : src.calibrations) {
      if (IsPoorCalibrationQuality(cal)) {
        if (error) {
          *error = "camera '" + cam->stable_key + "' calibration '" + res_key +
                   "' has Poor quality (label='" + cal.quality_label +
                   "', reproj_error_px=" + std::to_string(cal.reproj_error_px) +
                   "); refusing to import poor calibration";
        }
        return false;
      }
    }
    if (src.pipeline_stages.size() > kMaxPipelineStages) {
      if (error) {
        *error = "camera '" + cam->stable_key +
                 "' pipeline_stages exceeds maximum of " +
                 std::to_string(kMaxPipelineStages) + " stages";
      }
      return false;
    }
    if (!vision::HasAnyEnabledStage(src.pipeline_stages)) {
      if (error) {
        *error = "camera '" + cam->stable_key +
                 "' pipeline_stages must include at least one enabled stage";
      }
      return false;
    }
    for (size_t i = 0; i < src.pipeline_stages.size(); ++i) {
      const auto& spec = src.pipeline_stages[i];
      if (!spec.enabled) continue;
      std::string stage_err;
      if (!ValidatePipelineStageSpec(spec, &stage_err)) {
        if (error) {
          *error = "camera '" + cam->stable_key + "' pipeline_stages[" +
                   std::to_string(i) + "]: " +
                   (stage_err.empty() ? "invalid stage" : stage_err);
        }
        return false;
      }
    }
  }

  // Pre-validate optional runtime NT4 topic overrides in raw_json before
  // mutating live state.
  std::optional<std::string> imported_sim_pose_topic;
  if (raw_json && raw_json->contains("nt4") &&
      (*raw_json)["nt4"].is_object()) {
    const auto& nt_j = (*raw_json)["nt4"];
    if (nt_j.contains("sim_robot_pose_topic")) {
      if (!nt_j["sim_robot_pose_topic"].is_string()) {
        if (error) *error = "nt4.sim_robot_pose_topic must be a string";
        return false;
      }
      const std::string topic = nt_j["sim_robot_pose_topic"].get<std::string>();
      if (!IsValidOptionalNtTopic(topic)) {
        if (error) {
          *error =
              "nt4.sim_robot_pose_topic must be empty or a non-blank topic "
              "without leading/trailing whitespace or control characters";
        }
        return false;
      }
      imported_sim_pose_topic = topic;
    }
  }

  // Load any updated field layout outside config_mu_. Fail closed if an
  // explicit non-empty field_layout_path cannot be loaded.
  std::optional<FieldLayout> next_layout;
  std::string next_layout_path;
  if (!imported.field_layout_path.empty() &&
      imported.field_layout_path != cur_layout_path) {
    FieldLayout fl;
    std::string rpath, err;
    if (!LoadPresetFieldLayout(imported.field_layout_path, &fl, &rpath, &err)) {
      if (http_status) *http_status = kHttpStatusBadRequest;
      if (error) {
        *error = "failed to load field_layout_path '" +
                 imported.field_layout_path + "': " +
                 (err.empty() ? "file missing or invalid" : err);
      }
      return false;
    }
    next_layout = std::move(fl);
    next_layout_path = std::move(rpath);
  }

  struct PlannedCamUpdate {
    std::shared_ptr<CameraSlot> cam;
    CameraConfigEntry src;
    std::optional<CameraExtrinsics> next_ext;
    std::optional<nlohmann::json> next_raw_invalid_ext;
    std::string next_ext_error;
    std::string old_name;
    bool was_enabled{false};
    bool stages_changed{false};
    bool stages_applied{false};
    std::vector<PipelineStageSpec> prev_live_stages;
  };
  std::vector<PlannedCamUpdate> planned;
  planned.reserve(cams.size());

  auto rollback_applied_stages = [&]() {
    for (const auto& pu : planned) {
      if (!pu.stages_applied || !pu.cam || !pu.cam->runner) continue;
      if (auto pipe = pu.cam->runner->pipeline()) {
        std::string rb_err;
        (void)pipe->ConfigureStagesFromSpecs(pu.prev_live_stages, &rb_err);
      }
    }
  };

  for (const auto& cam : cams) {
    auto it = imported.cameras.find(cam->stable_key);
    if (it == imported.cameras.end()) continue;
    PlannedCamUpdate pu;
    pu.cam = cam;
    pu.src = it->second;

    bool json_has_ext_or_flag = true;
    if (raw_json && raw_json->is_object() && raw_json->contains("cameras") &&
        (*raw_json)["cameras"].is_object() &&
        (*raw_json)["cameras"].contains(cam->stable_key)) {
      const auto& jc = (*raw_json)["cameras"][cam->stable_key];
      json_has_ext_or_flag =
          jc.is_object() &&
          (jc.contains("extrinsics") || jc.contains("extrinsics_valid"));
    }

    {
      std::lock_guard lk(cam->mu);
      pu.old_name = cam->config.name;
      pu.was_enabled = cam->config.enabled;
      pu.stages_changed = !cam->pipeline_stages_valid ||
                          (pu.src.pipeline_stages != cam->config.pipeline_stages);
      if (pu.src.HasValidExtrinsics()) {
        pu.next_ext = pu.src.extrinsics;
        pu.next_raw_invalid_ext.reset();
        pu.next_ext_error.clear();
      } else if (json_has_ext_or_flag) {
        pu.next_ext = std::nullopt;
        pu.next_raw_invalid_ext = pu.src.raw_invalid_extrinsics;
        pu.next_ext_error = pu.src.extrinsics_error.empty()
                                ? std::string("mount extrinsics absent")
                                : pu.src.extrinsics_error;
      } else if (cam->config.HasValidExtrinsics()) {
        pu.next_ext = cam->config.extrinsics;
        pu.next_raw_invalid_ext.reset();
        pu.next_ext_error.clear();
      } else {
        pu.next_ext = std::nullopt;
        pu.next_raw_invalid_ext = cam->config.raw_invalid_extrinsics;
        pu.next_ext_error = cam->config.extrinsics_error;
      }
    }

    if (pu.stages_changed && cam->runner) {
      if (auto pipe = cam->runner->pipeline()) {
        pu.prev_live_stages = pipe->GetConfigSnapshot().pipeline_stages;
        std::string stage_err;
        if (!pipe->ConfigureStagesFromSpecs(pu.src.pipeline_stages,
                                            &stage_err)) {
          rollback_applied_stages();
          if (error) {
            *error = "camera '" + cam->stable_key + "': " +
                     (stage_err.empty() ? "invalid pipeline_stages"
                                        : stage_err);
          }
          return false;
        }
        pu.stages_applied = true;
      }
    }
    planned.push_back(std::move(pu));
  }

  // Commit in-memory server/camera configuration atomically under brief locks.
  const nt4::NetworkTablesConfig prev_nt_cfg =
      nt4_adapter_ ? nt4_adapter_->GetConfig() : nt4::NetworkTablesConfig{};
  nt4::NetworkTablesConfig nt_cfg;
  bool update_nt4 = false;
  bool commit_rejected = false;
  {
    std::lock_guard lock(config_mu_);
    if (match_lock_) {
      if (http_status) *http_status = kHttpStatusLocked;
      if (error) *error = "Match Lock is active.";
      commit_rejected = true;
    } else if (imported.match_lock != match_lock_ && !allow_match_lock_change) {
      if (http_status) *http_status = kHttpStatusForbidden;
      if (error) *error = "unlock_token_required";
      commit_rejected = true;
    } else {
      if (allow_match_lock_change) {
        match_lock_ = imported.match_lock;
      }
      disagreement_threshold_m_ = imported.disagreement_threshold_m;
      disagreement_threshold_deg_ = imported.disagreement_threshold_deg;
      match_recording_settings_ = imported.match_recording;
      fms_stream_policy_ = imported.fms_stream_policy;
      if (next_layout.has_value()) {
        layout_ = *next_layout;
        layout_path_ = next_layout_path;
        layout_load_error_.clear();
      }
      for (const auto& pu : planned) {
        {
          std::lock_guard lk(pu.cam->mu);
          pu.cam->config = pu.src;
          pu.cam->config.stable_key = pu.cam->stable_key;
          for (auto& [rkey, cal] : pu.cam->config.calibrations) {
            cal.quality_label = EffectiveCalibrationQualityLabel(cal);
          }
          pu.cam->config.extrinsics = pu.next_ext;
          pu.cam->config.raw_invalid_extrinsics = pu.next_raw_invalid_ext;
          pu.cam->config.extrinsics_error = pu.next_ext_error;
          pu.cam->config.pipeline_stages_valid = true;
          pu.cam->config.pipeline_stages_error.clear();
          pu.cam->config.raw_invalid_pipeline_stages.reset();
          pu.cam->pipeline_stages_valid = true;
          pu.cam->pipeline_stages_error.clear();
          if (!HasEnabledDepthStage(pu.src.pipeline_stages)) {
            pu.cam->recent_frames.clear();
          }
          if (!vision::HasEnabledAprilTagStage(pu.src.pipeline_stages)) {
            pu.cam->latest_result.pose.valid = false;
            pu.cam->latest_result.pose.tag_count = 0;
            pu.cam->latest_result.pose_trust = "no_apriltag";
            pu.cam->latest_result.tags.clear();
            pu.cam->recent_results.clear();
          }
        }
        ClearPipelineStagesWarningsLocked(pu.cam->stable_key);
        {
          const std::string cal_prefix =
              "cameras[" + pu.cam->stable_key + "].calibrations[";
          config_warnings_.erase(
              std::remove_if(config_warnings_.begin(), config_warnings_.end(),
                             [&](const std::string& w) {
                               return w.rfind(cal_prefix, 0) == 0;
                             }),
              config_warnings_.end());
          for (const auto& [res_key, cal] : pu.src.calibrations) {
            if (cal.quality_label == "Unknown" || cal.reproj_error_px < 0.0) {
              config_warnings_.push_back(
                  cal_prefix + res_key +
                  "] has unknown RMS reprojection error; verify accuracy before "
                  "competition");
            }
          }
        }
        const bool next_pose_capable =
            vision::HasEnabledAprilTagStage(pu.src.pipeline_stages);
        if (!next_pose_capable || HasValidExtrinsics(pu.next_ext)) {
          ClearExtrinsicsWarningsLocked(pu.cam->stable_key);
        } else {
          const std::string prefix =
              "cameras[" + pu.cam->stable_key + "].extrinsics";
          bool has_w = false;
          for (const auto& w : config_warnings_) {
            if (w.rfind(prefix, 0) == 0) {
              has_w = true;
              break;
            }
          }
          if (!has_w) {
            config_warnings_.push_back(prefix +
                                       "_valid is false; marked invalid");
          }
        }
      }
      if (nt4_adapter_) {
        nt_cfg = Nt4ConfigFromSettings(imported.nt4);
        nt_cfg.sim_robot_pose_topic = imported_sim_pose_topic.value_or(
            prev_nt_cfg.sim_robot_pose_topic);
        const bool replay_mode = !config_.replay_dir.empty();
        nt_cfg.demo_mode = config_.demo_mode && !replay_mode;
        nt_cfg.replay_mode = replay_mode;
        if ((replay_mode && !config_.replay_publish_nt) ||
            config_.external_transport != nullptr ||
            config_.robot_transport == "talos") {
          nt_cfg.enabled = false;
        }
        nt_cfg.clock_fn = config_.clock_fn;
        PopulateNt4LayoutFieldsLocked(nt_cfg);
        update_nt4 = true;
      }
    }
  }
  if (commit_rejected) {
    rollback_applied_stages();
    return false;
  }

  // Apply live pipeline, source, and NT4 updates strictly outside config_mu_.
  if (match_recorder_) {
    (void)match_recorder_->UpdateConfig(imported.match_recording);
  }
  if (next_layout.has_value()) {
    if (slam_mapper_) {
      slam_mapper_->SetFieldLayout(*next_layout);
    }
    for (const auto& cam : cams) {
      if (!cam || !cam->runner) continue;
      if (auto pipe = cam->runner->pipeline()) {
        pipe->UpdateFieldLayout(*next_layout);
      }
      cam->runner->WithSource([&](CameraSource* src) {
        if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
          syn->UpdateFieldLayout(*next_layout);
        }
      });
    }
    if (nt4_adapter_) {
      nt4_adapter_->SetLayoutStatus(true, "", next_layout->name,
                                    next_layout->layout_version,
                                    next_layout->layout_sha256());
    }
  }

  for (const auto& pu : planned) {
    if (pu.cam->runner) {
      if (pu.old_name != pu.src.name) {
        pu.cam->runner->SetPipelineCameraName(pu.src.name);
      }
      if (auto pipe = pu.cam->runner->pipeline()) {
        pipe->UpdateDetectorSettings(pu.src.detector);
        pipe->UpdateExtrinsics(pu.next_ext);
        pipe->UpdateLatencyOffsetMs(pu.src.latency_offset_ms);
      }
      if (pu.src.enabled && !pu.was_enabled) {
        std::lock_guard lk(pu.cam->mu);
        pu.cam->latest_result.pose.valid = false;
        pu.cam->latest_result.pose.tag_count = 0;
        pu.cam->latest_result.pose_trust = "invalid";
        pu.cam->latest_result.tags.clear();
        pu.cam->recent_results.clear();
        pu.cam->recent_frames.clear();
        pu.cam->last_reopen_ns = NowNs();
        pu.cam->unhealthy_nt_published = false;
      }
      pu.cam->runner->SetEnabled(pu.src.enabled);
      pu.cam->runner->WithSourceSnapshot([&](CameraSource* csrc) {
        if (csrc) {
          if (!pu.src.enabled && pu.was_enabled) {
            csrc->Stop();
          }
          csrc->SetMode(EffectiveCaptureModeForSource(pu.src, csrc));
          csrc->SetControls(pu.src.controls);
          if (pu.src.enabled && !pu.was_enabled) {
            csrc->Start();
          }
        }
        if (auto* syn = dynamic_cast<SyntheticCameraSource*>(csrc)) {
          if (HasValidExtrinsics(pu.next_ext)) {
            syn->UpdateExtrinsics(*pu.next_ext);
          }
          if (const auto* cal = pu.src.FindUsableCalibration(
                  pu.src.requested_mode.width, pu.src.requested_mode.height)) {
            syn->UpdateCameraModel(cal->camera_model);
          }
        }
      });
      pu.cam->runner->ResetBlurCappedExposure();
      ClearCameraQuarantine(pu.cam->stable_key, pu.cam);
      if (!pu.src.enabled && pu.was_enabled) {
        std::lock_guard lk(pu.cam->mu);
        pu.cam->latest_result.pose.valid = false;
        pu.cam->latest_result.pose.tag_count = 0;
        pu.cam->latest_result.pose_trust = "invalid";
        pu.cam->latest_result.tags.clear();
        pu.cam->recent_results.clear();
        pu.cam->recent_frames.clear();
      }
    }
    if (nt4_adapter_) {
      if (pu.old_name != pu.src.name && !pu.old_name.empty() &&
          !IsCameraNameStillInUse(pu.old_name)) {
        nt4_adapter_->UnpublishCamera(pu.old_name);
      }
      if (!pu.src.enabled && pu.was_enabled &&
          !IsCameraNameStillInUse(pu.src.name)) {
        nt4_adapter_->UnpublishCamera(pu.src.name);
      }
    }
    SyncCameraCalibrationState(pu.cam.get());
  }

  if (update_nt4 && nt4_adapter_) {
    std::lock_guard nt4_lk(nt4_reconfig_mu_);
    nt4_adapter_->Reconfigure(nt_cfg);
    // Sync authoritative camera health sets AFTER camera configs commit and
    // Reconfigure() clears prior sets, BEFORE Start() opens a new connection.
    SyncNt4Health();
    if (nt_cfg.enabled) {
      nt4_adapter_->Start();
    } else {
      nt4_adapter_->Stop();
    }
  } else {
    SyncNt4Health();
  }
  SyncSlamActiveState();
  WakeFusionLoop();
  BumpStateVersion();
  if (http_status) *http_status = kHttpStatusOk;
  return true;
}

void VisionServer::ClearFaultScenario() {
  health_monitor_.ClearSimulatedOverrides();
  const auto cams = SnapshotCameras();
  const int64_t now_ns = NowNs();
  for (const auto& cam : cams) {
    if (!cam) continue;
    if (cam->runner) {
      cam->runner->WithSourceSnapshot([](CameraSource* src) {
        if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
          syn->ClearFaultInjection();
        }
      });
    }
    std::lock_guard lk(cam->mu);
    cam->port_swapped = false;
    cam->unhealthy_nt_published = false;
    cam->last_reopen_ns = now_ns;
  }
  ClearAllCameraQuarantines();

  FaultBackup backup;
  std::shared_ptr<CameraSlot> cal_cam;
  std::vector<std::pair<std::shared_ptr<CameraSlot>, CameraControls>>
      ctrl_restores;
  {
    std::lock_guard lock(config_mu_);
    backup = std::move(fault_backup_);
    fault_backup_ = FaultBackup{};
    if (backup.active) {
      if (backup.nt4_modified) {
        PopulateNt4LayoutFieldsLocked(backup.nt4_config);
      }
      if (!backup.cal_camera_key.empty() &&
          backup.saved_calibration.has_value()) {
        if (auto it = camera_by_key_.find(backup.cal_camera_key);
            it != camera_by_key_.end()) {
          cal_cam = it->second;
        }
      }
      for (const auto& [ckey, ctrl] : backup.saved_controls) {
        if (auto it = camera_by_key_.find(ckey); it != camera_by_key_.end()) {
          ctrl_restores.emplace_back(it->second, ctrl);
        }
      }
    }
    active_fault_scenario_ = "none";
    active_fault_camera_.clear();
  }

  if (backup.active) {
    if (cal_cam && backup.saved_calibration.has_value()) {
      {
        std::lock_guard lk(cal_cam->mu);
        cal_cam->config.calibrations[backup.cal_res_key] =
            *backup.saved_calibration;
      }
      SyncCameraCalibrationState(cal_cam.get());
    }
    for (const auto& [cam, ctrl] : ctrl_restores) {
      {
        std::lock_guard lk(cam->mu);
        cam->config.controls = ctrl;
      }
      if (cam->runner) {
        cam->runner->WithSource([&](CameraSource* src) {
          if (src) src->SetControls(ctrl);
        });
      }
    }
    if (backup.nt4_modified && nt4_adapter_) {
      std::lock_guard nt4_lk(nt4_reconfig_mu_);
      nt4_adapter_->Reconfigure(backup.nt4_config);
      SyncNt4Health();
      if (backup.nt4_config.enabled) {
        nt4_adapter_->Start();
      } else {
        nt4_adapter_->Stop();
      }
    } else {
      SyncNt4Health();
    }
  } else {
    SyncNt4Health();
  }
  WakeFusionLoop();
  BumpStateVersion();
}

bool VisionServer::ApplyFaultScenario(const std::string& scenario,
                                      const std::string& camera_key,
                                      int* http_status,
                                      std::string* error) {
  if (!config_.demo_mode || !config_.replay_dir.empty()) {
    if (http_status) *http_status = kHttpStatusForbidden;
    if (error) {
      *error = "Fault simulation is disabled in live/replay mode.";
    }
    return false;
  }

  std::lock_guard fault_lk(fault_mu_);
  if (IsMatchLocked()) {
    if (http_status) *http_status = kHttpStatusLocked;
    if (error) *error = "Match Lock is active.";
    return false;
  }

  ClearFaultScenario();

  if (scenario.empty() || scenario == "none") {
    if (http_status) *http_status = kHttpStatusOk;
    return true;
  }

  const auto cams = SnapshotCameras();
  std::shared_ptr<CameraSlot> target;
  if (!camera_key.empty()) {
    target = FindCamera(camera_key);
    if (!target) {
      if (http_status) *http_status = kHttpStatusBadRequest;
      if (error) *error = "Unknown camera_key: " + camera_key;
      return false;
    }
  } else if (!cams.empty()) {
    target = cams[0];
  }

  auto require_target = [&]() -> bool {
    if (!target) {
      if (http_status) *http_status = kHttpStatusBadRequest;
      if (error) *error = "No cameras available for scenario " + scenario;
      return false;
    }
    return true;
  };

  auto with_syn = [](const std::shared_ptr<CameraSlot>& cam, auto&& fn) {
    if (!cam || !cam->runner) return;
    cam->runner->WithSource([&](CameraSource* src) {
      if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
        fn(*syn);
      }
    });
  };

  std::string next_active_camera;
  if (scenario == "unplug") {
    if (!require_target()) return false;
    with_syn(target, [](SyntheticCameraSource& syn) {
      SyntheticFaultInjection fi;
      fi.os_fault = CameraFault::kBusDropped;
      fi.freeze_frames = true;
      fi.fault_message = "USB camera unplugged / dropped off the bus.";
      syn.SetFaultInjection(fi);
    });
    next_active_camera = target->stable_key;
  } else if (scenario == "swap_ports") {
    if (cams.size() < 2) {
      if (http_status) *http_status = kHttpStatusBadRequest;
      if (error) *error = "swap_ports requires at least 2 cameras";
      return false;
    }
    auto c0 = cams[0];
    auto c1 = cams[1];
    std::optional<CameraExtrinsics> e0, e1;
    {
      std::lock_guard lk0(c0->mu);
      e0 = c0->config.extrinsics;
      c0->port_swapped = true;
    }
    {
      std::lock_guard lk1(c1->mu);
      e1 = c1->config.extrinsics;
      c1->port_swapped = true;
    }
    if (!e0.has_value()) {
      with_syn(c0,
               [&](SyntheticCameraSource& syn) { e0 = syn.GetExtrinsics(); });
    }
    if (!e1.has_value()) {
      with_syn(c1,
               [&](SyntheticCameraSource& syn) { e1 = syn.GetExtrinsics(); });
    }
    with_syn(c0, [&](SyntheticCameraSource& syn) {
      SyntheticFaultInjection fi0;
      fi0.render_extrinsics_override = e1;
      syn.SetFaultInjection(fi0);
    });
    with_syn(c1, [&](SyntheticCameraSource& syn) {
      SyntheticFaultInjection fi1;
      fi1.render_extrinsics_override = e0;
      syn.SetFaultInjection(fi1);
    });
    next_active_camera = c0->stable_key;
  } else if (scenario == "half_fps") {
    if (!require_target()) return false;
    with_syn(target, [](SyntheticCameraSource& syn) {
      SyntheticFaultInjection fi;
      fi.fps_multiplier = kFaultHalfFpsMultiplier;
      syn.SetFaultInjection(fi);
    });
    next_active_camera = target->stable_key;
  } else if (scenario == "ignore_exposure") {
    if (!require_target()) return false;
    CameraControls saved_ctrl;
    CameraControls forced_ctrl;
    {
      std::lock_guard lk(target->mu);
      saved_ctrl = target->config.controls;
      target->config.controls.auto_exposure = false;
      target->config.controls.exposure_ms = kDemoExposureMs;
      forced_ctrl = target->config.controls;
    }
    {
      std::lock_guard lock(config_mu_);
      fault_backup_.active = true;
      fault_backup_.saved_controls[target->stable_key] = saved_ctrl;
    }
    if (target->runner) {
      target->runner->WithSource([&](CameraSource* src) {
        if (src) src->SetControls(forced_ctrl);
        if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
          SyntheticFaultInjection fi;
          fi.ignore_manual_exposure = true;
          fi.manual_exposure_supported = false;
          fi.forced_actual_exposure_ms = vision::kDefaultFallbackExposureMs;
          syn->SetFaultInjection(fi);
        }
      });
    }
    next_active_camera = target->stable_key;
  } else if (scenario == "permission_denied") {
    if (!require_target()) return false;
    with_syn(target, [](SyntheticCameraSource& syn) {
      SyntheticFaultInjection fi;
      fi.os_fault = CameraFault::kPermissionDenied;
      fi.freeze_frames = true;
      fi.fault_message = std::string(
          CameraFaultDescription(CameraFault::kPermissionDenied));
      syn.SetFaultInjection(fi);
    });
    next_active_camera = target->stable_key;
  } else if (scenario == "device_in_use") {
    if (!require_target()) return false;
    with_syn(target, [](SyntheticCameraSource& syn) {
      SyntheticFaultInjection fi;
      fi.os_fault = CameraFault::kDeviceInUse;
      fi.freeze_frames = true;
      fi.fault_message =
          std::string(CameraFaultDescription(CameraFault::kDeviceInUse));
      syn.SetFaultInjection(fi);
    });
    next_active_camera = target->stable_key;
  } else if (scenario == "robot_offline" || scenario == "wrong_team") {
    if (config_.robot_transport == "talos" ||
        config_.external_transport != nullptr) {
      if (http_status) *http_status = kHttpStatusBadRequest;
      if (error) {
        *error =
            "NT4 fault scenarios are unavailable while talOS transport is active";
      }
      return false;
    }
    std::lock_guard nt4_lk(nt4_reconfig_mu_);
    auto prev_cfg = nt4_adapter_->GetConfig();
    {
      std::lock_guard lock(config_mu_);
      fault_backup_.active = true;
      fault_backup_.nt4_config = prev_cfg;
      fault_backup_.nt4_modified = true;
    }
    auto cfg = prev_cfg;
    cfg.enabled = true;
    cfg.server_host.clear();
    cfg.team_number =
        (scenario == "wrong_team")
            ? kFaultWrongTeamNumber
            : (cfg.team_number > 0 ? cfg.team_number : kFaultDefaultTeamNumber);
    cfg.server_port = vision::kDefaultNt4Port;
    {
      std::lock_guard lock(config_mu_);
      PopulateNt4LayoutFieldsLocked(cfg);
    }
    nt4_adapter_->Reconfigure(cfg);
    SyncNt4Health();
    nt4_adapter_->Start();
  } else if (scenario == "no_calibration") {
    if (!require_target()) return false;
    CameraMode neg;
    if (target->runner) {
      target->runner->WithSource([&](CameraSource* src) {
        if (src) neg = src->NegotiatedMode();
      });
    }
    std::string rkey;
    std::optional<CalibrationRecord> saved_cal;
    {
      std::lock_guard lk(target->mu);
      const uint32_t w =
          neg.width > 0 ? neg.width : target->config.requested_mode.width;
      const uint32_t h =
          neg.height > 0 ? neg.height : target->config.requested_mode.height;
      rkey = CameraConfigEntry::ResolutionKey(w, h);
      auto it = target->config.calibrations.find(rkey);
      if (it != target->config.calibrations.end()) {
        saved_cal = it->second;
        target->config.calibrations.erase(it);
      }
    }
    {
      std::lock_guard lock(config_mu_);
      fault_backup_.active = true;
      fault_backup_.cal_camera_key = target->stable_key;
      fault_backup_.cal_res_key = rkey;
      fault_backup_.saved_calibration = saved_cal;
    }
    SyncCameraCalibrationState(target.get());
    next_active_camera = target->stable_key;
  } else if (scenario == "wrong_layout") {
    for (const auto& cam : cams) {
      with_syn(cam, [](SyntheticCameraSource& syn) {
        SyntheticFaultInjection fi;
        fi.inject_unknown_tags = true;
        fi.unknown_tag_id_offset = kFaultUnknownTagIdOffset;
        syn.SetFaultInjection(fi);
      });
    }
  } else if (scenario == "steep_angle") {
    if (!require_target()) return false;
    with_syn(target, [](SyntheticCameraSource& syn) {
      SyntheticFaultInjection fi;
      fi.inject_steep_angle_tag = true;
      syn.SetFaultInjection(fi);
    });
    next_active_camera = target->stable_key;
  } else if (scenario == "pose_disagree") {
    auto perturb =
        (!camera_key.empty() && target)
            ? target
            : (cams.size() >= 2 ? cams[1] : target);
    if (!perturb) {
      if (http_status) *http_status = kHttpStatusBadRequest;
      if (error) *error = "No camera available for pose_disagree";
      return false;
    }
    with_syn(perturb, [](SyntheticCameraSource& syn) {
      SyntheticFaultInjection fi;
      fi.inject_extrinsics_offset = true;
      fi.extrinsics_offset = CameraExtrinsics::FromXyzYprDeg(
          kFaultDisagreeOffsetXM, kFaultDisagreeOffsetYM, 0.0,
          kFaultDisagreeOffsetYawDeg, 0.0, 0.0);
      syn.SetFaultInjection(fi);
    });
    next_active_camera = perturb->stable_key;
  } else if (scenario == "reboot_mid_match") {
    health_monitor_.SetSimulatedReboot(true, vision::kDefaultSimulatedOsUptimeS,
                                       vision::kDefaultSimulatedProcessUptimeS);
  } else {
    if (http_status) *http_status = kHttpStatusBadRequest;
    if (error) *error = "Unknown fault scenario: " + scenario;
    return false;
  }

  {
    std::lock_guard lock(config_mu_);
    active_fault_scenario_ = scenario;
    active_fault_camera_ = std::move(next_active_camera);
  }
  SyncNt4Health();
  WakeFusionLoop();
  BumpStateVersion();
  if (http_status) *http_status = kHttpStatusOk;
  return true;
}

void VisionServer::HandleHttpClient(int cfd, std::string pre_read_req,
                                    std::shared_ptr<HttpWorker> worker) {
  bool transferred_to_ws = false;
  struct HttpFdAndWorkerGuard {
    VisionServer* self;
    int fd;
    bool& transferred;
    std::shared_ptr<HttpWorker> w;
    ~HttpFdAndWorkerGuard() {
      if (!transferred) {
        {
          std::lock_guard lk(self->http_workers_mu_);
          self->active_http_fds_.erase(fd);
        }
        if (fd >= 0) ::close(fd);
      }
      if (w) {
        w->done.store(true, std::memory_order_release);
      }
    }
  } guard{this, cfd, transferred_to_ws, std::move(worker)};

  try {
    HandleHttpClientImpl(cfd, std::move(pre_read_req), transferred_to_ws);
  } catch (const std::exception& e) {
    if (!transferred_to_ws) {
      SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
    }
  } catch (...) {
    if (!transferred_to_ws) {
      SendJson(cfd, kHttpStatusBadRequest,
               {{"error", "malformed HTTP request"}});
    }
  }
}

void VisionServer::HandleHttpClientImpl(int cfd, std::string pre_read_req,
                                        bool& fd_transferred_to_ws) {
  if (stopping_.load(std::memory_order_acquire)) return;

  timeval rcv_tv{.tv_sec = kHttpSocketRecvTimeoutS, .tv_usec = 0};
  timeval snd_tv{.tv_sec = kHttpSocketSendTimeoutS, .tv_usec = 0};
  ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
  ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));
  if (config_.http_send_buf_bytes > 0) {
    int sndbuf = config_.http_send_buf_bytes;
    ::setsockopt(cfd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
  }

  std::string req = std::move(pre_read_req);
  char buf[kHttpRecvChunkBytes];
  size_t header_end = req.find("\r\n\r\n");
  while (header_end == std::string::npos && req.size() < kMaxHttpHeaderBytes) {
    if (stopping_.load(std::memory_order_acquire)) return;
    const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    req.append(buf, static_cast<size_t>(n));
    header_end = req.find("\r\n\r\n");
  }
  if (header_end == std::string::npos) {
    return;
  }

  const std::string hdr_block = req.substr(0, header_end + 2);
  const auto first_line_end = hdr_block.find("\r\n");
  const std::string first_line =
      (first_line_end == std::string::npos)
          ? hdr_block
          : hdr_block.substr(0, first_line_end);
  std::istringstream fls(first_line);
  std::string method, raw_target;
  fls >> method >> raw_target;
  const auto qpos = raw_target.find('?');
  const std::string path =
      (qpos == std::string::npos) ? raw_target : raw_target.substr(0, qpos);
  const std::string query =
      (qpos == std::string::npos) ? std::string() : raw_target.substr(qpos + 1);

  const bool is_model_upload_route =
      (method == "POST" && path == kModelUploadRoutePath);
  const bool is_field_mesh_upload_route =
      (method == "POST" && path == kFieldMeshUploadRoutePath);
  const size_t max_body_bytes =
      is_model_upload_route
          ? kMaxModelUploadBytes
          : (is_field_mesh_upload_route ? kMaxFieldMeshUploadBytes
                                        : kMaxHttpBodyBytes);

  const HttpFramingResult framing = ParseHttpFraming(hdr_block, max_body_bytes);
  if (framing.status != HttpFramingStatus::kOk) {
    const int status =
        (framing.status == HttpFramingStatus::kPayloadTooLarge)
            ? kHttpStatusPayloadTooLarge
            : ((framing.status == HttpFramingStatus::kNotImplemented)
                   ? kHttpStatusNotImplemented
                   : kHttpStatusBadRequest);
    SendJson(cfd, status, {{"error", framing.error}});
    return;
  }
  const size_t content_len = framing.content_length;

  const std::string origin = ExtractHeader(hdr_block, "Origin");
  const std::string host = ExtractHeader(hdr_block, "Host");

  const bool is_mutating =
      (method == "POST" || method == "DELETE" || method == "PUT" ||
       method == "PATCH");
  const bool is_api_or_ws =
      (path == "/ws" || path == "/api" || path.rfind("/api/", 0) == 0);

  if (is_model_upload_route || is_field_mesh_upload_route) {
    if (!IsValidUtf8String(raw_target) || !IsValidUtf8String(path) ||
        !IsValidUtf8String(UrlDecodePath(path))) {
      SendJson(cfd, kHttpStatusBadRequest,
               {{"error", "invalid UTF-8 in request URI"}});
      return;
    }
    if (!IsAllowedHostHeader(host, cfd)) {
      SendJson(cfd, kHttpStatusForbidden, {{"error", "forbidden Host header"}});
      return;
    }
    if (!origin.empty() && !IsSameOrigin(origin, host)) {
      SendJson(cfd, kHttpStatusForbidden,
               {{"error", "cross-origin request forbidden"}});
      return;
    }
    if (IsMatchLocked()) {
      SendMatchLocked(cfd);
      return;
    }

    const auto params = ParseQueryParams(query);
    const auto fit = params.find("filename");
    if (fit == params.end() || fit->second.empty()) {
      SendJson(cfd, kHttpStatusBadRequest,
               {{"error", "missing filename query parameter"}});
      return;
    }
    const std::string filename = fit->second;
    if (!IsValidUtf8String(filename)) {
      SendJson(cfd, kHttpStatusBadRequest,
               {{"error", "invalid UTF-8 in filename query parameter"}});
      return;
    }
    // Validate filename strictly BEFORE reading large binary payloads off the
    // wire so bad filenames fail fast without allocating memory or stalling.
    {
      std::string fn_err;
      const bool fn_ok =
          is_model_upload_route
              ? ValidateModelUploadFilename(filename, &fn_err)
              : ValidateFieldMeshFilename(filename, &fn_err);
      if (!fn_ok) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", fn_err.empty() ? "invalid filename" : fn_err}});
        return;
      }
    }
    if (content_len == 0) {
      SendJson(cfd, kHttpStatusBadRequest,
               {{"error", is_model_upload_route
                              ? "uploaded model payload is empty"
                              : "uploaded field mesh payload is empty"}});
      return;
    }

    // Bound concurrent large binary uploads to protect coprocessor RAM.
    int prev_uploads = active_large_uploads_.load(std::memory_order_acquire);
    while (true) {
      if (prev_uploads >= kMaxConcurrentLargeUploads) {
        SendJson(cfd, kHttpStatusServiceUnavailable,
                 {{"error", "too many concurrent large uploads; retry shortly"}});
        return;
      }
      if (active_large_uploads_.compare_exchange_weak(
              prev_uploads, prev_uploads + 1, std::memory_order_acq_rel,
              std::memory_order_acquire)) {
        break;
      }
    }
    struct ActiveUploadGuard {
      std::atomic<int>* counter;
      ~ActiveUploadGuard() {
        counter->fetch_sub(1, std::memory_order_acq_rel);
      }
    } upload_slot_guard{&active_large_uploads_};

    timeval upload_rcv_tv{.tv_sec = kHttpModelUploadRecvTimeoutS, .tv_usec = 0};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &upload_rcv_tv,
                 sizeof(upload_rcv_tv));

    std::vector<uint8_t> upload_bytes;
    upload_bytes.reserve(
        std::min<size_t>(content_len, kInitialUploadReserveCapBytes));
    const size_t body_offset = header_end + kHttpHeaderTerminatorBytes;
    if (req.size() > body_offset) {
      const size_t pre_len = std::min(content_len, req.size() - body_offset);
      const auto* pre_ptr =
          reinterpret_cast<const uint8_t*>(req.data() + body_offset);
      upload_bytes.insert(upload_bytes.end(), pre_ptr, pre_ptr + pre_len);
    }
    req.clear();
    req.shrink_to_fit();

    const int64_t upload_deadline_ns = NowNs() + kMaxUploadDurationNs;
    bool upload_timed_out = false;
    std::vector<uint8_t> chunk(kHttpUploadRecvChunkBytes);
    while (upload_bytes.size() < content_len) {
      if (stopping_.load(std::memory_order_acquire)) return;
      if (NowNs() > upload_deadline_ns) {
        upload_timed_out = true;
        break;
      }
      const size_t want =
          std::min(chunk.size(), content_len - upload_bytes.size());
      const ssize_t n = ::recv(cfd, chunk.data(), want, 0);
      if (n < 0 && errno == EINTR) continue;
      if (n <= 0) break;
      upload_bytes.insert(upload_bytes.end(), chunk.begin(),
                          chunk.begin() + n);
    }
    if (upload_timed_out) {
      if (!stopping_.load(std::memory_order_acquire)) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "upload timed out before full body received"}});
      }
      return;
    }
    if (upload_bytes.size() < content_len) {
      if (!stopping_.load(std::memory_order_acquire)) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "incomplete HTTP request body"}});
      }
      return;
    }

    if (is_model_upload_route) {
      // Stage, validate, unzip, and audit completely outside
      // `match_lock_gate_mu_` so Match Lock toggles are never stalled by large
      // disk writes or unzip; only acquire `match_lock_gate_mu_` around the
      // final atomic rename commit.
      bool locked = false;
      const ModelUploadResult upload_res = SaveUploadedModel(
          config_.models_dir, filename, upload_bytes,
          [&](std::function<bool()> commit_fn) -> bool {
            std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
            if (IsMatchLocked()) {
              locked = true;
              return false;
            }
            return commit_fn();
          });
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      if (upload_res.status != ModelUploadStatus::kOk) {
        const int status =
            (upload_res.status == ModelUploadStatus::kPayloadTooLarge)
                ? kHttpStatusPayloadTooLarge
                : ((upload_res.status == ModelUploadStatus::kIoError)
                       ? kHttpStatusInternalError
                       : kHttpStatusBadRequest);
        SendJson(cfd, status,
                 {{"error", upload_res.error.empty() ? "failed saving model"
                                                     : upload_res.error}});
        return;
      }

      nlohmann::json models_arr = nlohmann::json::array();
      for (const auto& m : ListModelsInDirectory(config_.models_dir)) {
        models_arr.push_back(m.ToJson());
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk,
               {{"model", upload_res.model.ToJson()},
                {"models", std::move(models_arr)}});
      return;
    }

    // POST /api/field/mesh/upload?filename=<name>.glb[&activate=1]
    bool activate = false;
    if (auto ait = params.find("activate"); ait != params.end()) {
      const std::string lower_act = ToLowerAscii(ait->second);
      activate = (lower_act == "1" || lower_act == "true");
    }

    bool locked = false;
    const FieldMeshUploadResult upload_res = SaveUploadedFieldMesh(
        config_.fields_dir, filename, upload_bytes,
        [&](std::function<bool()> commit_fn) -> bool {
          std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
          if (IsMatchLocked()) {
            locked = true;
            return false;
          }
          return commit_fn();
        });
    if (locked) {
      SendMatchLocked(cfd);
      return;
    }
    if (upload_res.status != FieldMeshUploadStatus::kOk) {
      const int status =
          (upload_res.status == FieldMeshUploadStatus::kPayloadTooLarge)
              ? kHttpStatusPayloadTooLarge
              : ((upload_res.status == FieldMeshUploadStatus::kIoError)
                     ? kHttpStatusInternalError
                     : kHttpStatusBadRequest);
      SendJson(cfd, status,
               {{"error", upload_res.error.empty() ? "failed saving field mesh"
                                                   : upload_res.error}});
      return;
    }

    if (activate) {
      std::filesystem::path resolved_path;
      std::string err;
      if (!ResolveFieldMeshPath(config_.fields_dir, upload_res.mesh.name,
                                &resolved_path, &err)) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", err}});
        return;
      }
      if (!ApplyFieldMeshToSyntheticCameras(resolved_path, &err)) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", err}});
        return;
      }
      bool lock_race = false;
      std::filesystem::path authoritative_path;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          lock_race = true;
          std::lock_guard lock(config_mu_);
          authoritative_path = active_field_mesh_path_;
        } else {
          std::lock_guard lock(config_mu_);
          active_field_mesh_name_ = upload_res.mesh.name;
          active_field_mesh_path_ = resolved_path;
          field_mesh_explicitly_disabled_ = false;
        }
      }
      if (lock_race) {
        (void)ApplyFieldMeshToSyntheticCameras(authoritative_path, nullptr);
        SendMatchLocked(cfd);
        return;
      }
    }

    BumpStateVersion();
    SendJson(cfd, kHttpStatusOk,
             {{"mesh", upload_res.mesh.ToJson()},
              {"field_3d", BuildField3dJson()}});
    return;
  }

  while (req.size() < header_end + kHttpHeaderTerminatorBytes + content_len) {
    if (stopping_.load(std::memory_order_acquire)) return;
    const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    req.append(buf, static_cast<size_t>(n));
  }
  if (req.size() - (header_end + kHttpHeaderTerminatorBytes) < content_len) {
    if (!stopping_.load(std::memory_order_acquire)) {
      SendJson(cfd, kHttpStatusBadRequest,
               {{"error", "incomplete HTTP request body"}});
    }
    return;
  }

  const std::string body =
      req.substr(header_end + kHttpHeaderTerminatorBytes, content_len);

  if (!IsValidUtf8String(raw_target) || !IsValidUtf8String(path) ||
      !IsValidUtf8String(UrlDecodePath(path))) {
    SendJson(cfd, kHttpStatusBadRequest,
             {{"error", "invalid UTF-8 in request URI"}});
    return;
  }

  if ((method == "OPTIONS" || is_mutating || is_api_or_ws) &&
      !IsAllowedHostHeader(host, cfd)) {
    SendJson(cfd, kHttpStatusForbidden, {{"error", "forbidden Host header"}});
    return;
  }

  if (method == "OPTIONS") {
    if (!origin.empty() && !IsSameOrigin(origin, host)) {
      SendJson(cfd, kHttpStatusForbidden,
               {{"error", "cross-origin request forbidden"}});
      return;
    }
    std::string cors_hdrs;
    if (!origin.empty()) {
      cors_hdrs = "Access-Control-Allow-Origin: " + origin +
                  "\r\nVary: Origin\r\n"
                  "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
                  "Access-Control-Allow-Headers: Content-Type\r\n";
    }
    SendHttpResponse(cfd, kHttpStatusNoContent, "text/plain", nullptr, 0,
                     cors_hdrs);
    return;
  }

  if ((is_mutating || path == "/ws") && !origin.empty() &&
      !IsSameOrigin(origin, host)) {
    SendJson(cfd, kHttpStatusForbidden,
             {{"error", "cross-origin request forbidden"}});
    return;
  }

  // WebSocket upgrade at /ws
  if (path == "/ws") {
    if (method != "GET") {
      SendJson(cfd, kHttpStatusBadRequest,
               {{"error", "WebSocket upgrade requires GET"}});
      return;
    }
    const std::string upgrade_hdr = ExtractHeader(hdr_block, "Upgrade");
    const std::string ws_ver =
        ExtractHeader(hdr_block, "Sec-WebSocket-Version");
    const std::string ws_key = ExtractHeader(hdr_block, "Sec-WebSocket-Key");
    if (!HeaderHasTokenCaseInsensitive(upgrade_hdr, "websocket") ||
        ws_ver != "13") {
      SendJson(cfd, kHttpStatusBadRequest,
               {{"error",
                 "WebSocket upgrade requires Upgrade: websocket and "
                 "Sec-WebSocket-Version: 13"}});
      return;
    }
    if (ws_key.empty()) {
      SendJson(cfd, kHttpStatusBadRequest,
               {{"error", "missing Sec-WebSocket-Key"}});
      return;
    }
    const size_t ws_tail_offset = header_end + kHttpHeaderTerminatorBytes;
    const size_t ws_tail_bytes =
        (req.size() > ws_tail_offset) ? (req.size() - ws_tail_offset) : 0u;
    if (ws_tail_bytes > kMaxWsControlRxBytes) {
      SendJson(cfd, kHttpStatusPayloadTooLarge,
               {{"error", "websocket initial frame too large"}});
      return;
    }
    bool ws_full = false;
    {
      std::lock_guard lock(ws_mu_);
      if (ws_clients_.size() + ws_pending_upgrades_ >= kMaxWsClients) {
        ws_full = true;
      } else {
        ++ws_pending_upgrades_;
      }
    }
    if (ws_full) {
      SendJson(cfd, kHttpStatusServiceUnavailable,
               {{"error", "too many websocket clients"}});
      return;
    }
    struct PendingWsUpgradeGuard {
      VisionServer* self;
      bool armed{true};
      ~PendingWsUpgradeGuard() {
        if (armed) {
          std::lock_guard lock(self->ws_mu_);
          if (self->ws_pending_upgrades_ > 0) --self->ws_pending_upgrades_;
        }
      }
    } upgrade_guard{this};

    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " +
        nt4::ComputeWebSocketAcceptKey(ws_key) + "\r\n\r\n";
    if (!SendAllFd(cfd, reinterpret_cast<const uint8_t*>(resp.data()),
                   resp.size(), kDefaultSocketSendTimeoutMs, &stopping_)) {
      return;
    }
    const int flags = ::fcntl(cfd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(cfd, F_SETFL, flags | O_NONBLOCK);

    auto client = std::make_shared<WsClient>();
    client->fd = cfd;
    client->view = "overview";
    client->last_heartbeat_ns = NowNs();
    if (ws_tail_bytes > 0u) {
      client->rx_buf.assign(
          reinterpret_cast<const uint8_t*>(req.data() + ws_tail_offset),
          reinterpret_cast<const uint8_t*>(req.data() + req.size()));
    }
    auto cams = SnapshotCameras();
    if (!cams.empty()) {
      client->selected_camera_key = cams[0]->stable_key;
    }
    {
      std::lock_guard hw_lock(http_workers_mu_);
      if (stopping_.load(std::memory_order_acquire)) {
        return;
      }
      active_http_fds_.erase(cfd);
      std::lock_guard lock(ws_mu_);
      if (ws_pending_upgrades_ > 0) --ws_pending_upgrades_;
      upgrade_guard.armed = false;
      if (ws_clients_.size() >= kMaxWsClients) {
        return;
      }
      ws_clients_.push_back(std::move(client));
      has_ws_clients_.store(true, std::memory_order_release);
      fd_transferred_to_ws = true;
    }
    {
      std::lock_guard slk(stop_mu_);
    }
    stop_cv_.notify_all();
    return;  // Socket now owned by ws_clients_
  }

  // ---- Primary State & Legacy Read Endpoints ----
  if (method == "GET" && path == "/api/state") {
    SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
    return;
  }

  if (method == "GET" && path == "/api/models") {
    SendJson(cfd, kHttpStatusOk, BuildMlCapabilitiesJson());
    return;
  }

  // ---- SHA-256 Asset Catalog Endpoints ----
  if (method == "GET" && path == "/api/catalog") {
    SendJson(cfd, kHttpStatusOk,
             {{"assets", catalog_downloader_
                             ? catalog_downloader_->BuildStatusJson()
                             : nlohmann::json::array()}});
    return;
  }

  if (method == "POST" && path == "/api/catalog/download") {
    if (IsMatchLocked()) {
      SendMatchLocked(cfd);
      return;
    }
    try {
      const auto j = nlohmann::json::parse(body);
      if (!j.is_object()) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "catalog download payload must be a JSON object"}});
        return;
      }
      const bool has_id = j.contains("id");
      const bool has_sync = j.contains("sync_defaults");
      if (!has_id && !has_sync) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "expected 'id' or 'sync_defaults' field"}});
        return;
      }
      std::string asset_id;
      bool sync_defaults = false;
      if (has_id) {
        if (!j["id"].is_string() || j["id"].get<std::string>().empty()) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", "'id' must be a non-empty string"}});
          return;
        }
        asset_id = j["id"].get<std::string>();
      }
      if (has_sync) {
        if (!j["sync_defaults"].is_boolean()) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", "'sync_defaults' must be a boolean"}});
          return;
        }
        sync_defaults = j["sync_defaults"].get<bool>();
      }
      if (!asset_id.empty() && sync_defaults) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "specify either 'id' or 'sync_defaults', not both"}});
        return;
      }
      if (asset_id.empty() && !sync_defaults) {
        SendJson(
            cfd, kHttpStatusBadRequest,
            {{"error", "expected non-empty 'id' or 'sync_defaults': true"}});
        return;
      }
      if (!catalog_downloader_) {
        SendJson(cfd, kHttpStatusServiceUnavailable,
                 {{"error", "asset catalog downloader unavailable"}});
        return;
      }

      bool locked = false;
      CatalogDownloadStartResult start_res;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else {
          start_res = sync_defaults
                          ? catalog_downloader_->StartSyncDefaults()
                          : catalog_downloader_->StartDownload(asset_id);
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      if (start_res.status == CatalogDownloadStartStatus::kNotFound) {
        SendJson(cfd, kHttpStatusNotFound, {{"error", start_res.error}});
        return;
      }
      if (start_res.status == CatalogDownloadStartStatus::kStopped) {
        SendJson(cfd, kHttpStatusServiceUnavailable,
                 {{"error", start_res.error}});
        return;
      }
      const int http_status =
          (start_res.status == CatalogDownloadStartStatus::kStarted)
              ? kHttpStatusAccepted
              : kHttpStatusOk;
      nlohmann::json resp = {
          {"accepted", true},
          {"assets", std::move(start_res.assets)},
      };
      if (!start_res.asset.is_null()) {
        resp["asset"] = std::move(start_res.asset);
      }
      SendJson(cfd, http_status, std::move(resp));
    } catch (const std::exception& e) {
      SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
    }
    return;
  }

  // ---- 3D Field CAD (.glb) Endpoints ----
  if (method == "GET" && path == "/api/field/meshes") {
    SendJson(cfd, kHttpStatusOk, BuildField3dJson());
    return;
  }

  if (method == "GET" && path == "/api/field/mesh.glb") {
    std::filesystem::path mesh_path;
    {
      std::lock_guard lock(config_mu_);
      mesh_path = active_field_mesh_path_;
    }
    if (mesh_path.empty() ||
        !StreamRegularFileHttp(cfd, mesh_path, "model/gltf-binary",
                               kMaxFieldMeshUploadBytes,
                               /*allow_empty=*/false, &stopping_)) {
      SendJson(cfd, kHttpStatusNotFound,
               {{"error", "active .glb field mesh is unavailable"}});
    }
    return;
  }

  if (method == "POST" && path == "/api/field/mesh/select") {
    try {
      const auto j = nlohmann::json::parse(body);
      if (!j.is_object() || !j.contains("mesh") || !j["mesh"].is_string()) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "expected JSON object with string field 'mesh'"}});
        return;
      }
      const std::string mesh_name = j["mesh"].get<std::string>();
      if (IsMatchLocked()) {
        SendMatchLocked(cfd);
        return;
      }

      std::filesystem::path next_path;
      if (!mesh_name.empty()) {
        std::string err;
        if (!ResolveFieldMeshPath(config_.fields_dir, mesh_name, &next_path,
                                  &err)) {
          const bool not_found =
              (err.rfind("field mesh not found:", 0) == 0);
          SendJson(cfd,
                   not_found ? kHttpStatusNotFound : kHttpStatusBadRequest,
                   {{"error", err}});
          return;
        }
      }

      std::string load_err;
      if (!ApplyFieldMeshToSyntheticCameras(next_path, &load_err)) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", load_err.empty() ? "failed loading 3D field mesh"
                                             : load_err}});
        return;
      }

      bool locked = false;
      std::filesystem::path authoritative_path;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
          std::lock_guard lock(config_mu_);
          authoritative_path = active_field_mesh_path_;
        } else {
          std::lock_guard lock(config_mu_);
          active_field_mesh_name_ = mesh_name;
          active_field_mesh_path_ = next_path;
          field_mesh_explicitly_disabled_ = mesh_name.empty();
        }
      }
      if (locked) {
        (void)ApplyFieldMeshToSyntheticCameras(authoritative_path, nullptr);
        SendMatchLocked(cfd);
        return;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk, BuildField3dJson());
    } catch (const std::exception& e) {
      SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
    }
    return;
  }

  // ---- Hybrid 2D/3D SLAM Mapping Endpoints ----
  if (method == "GET" && path == "/api/slam/grid") {
    const nlohmann::json grid =
        slam_mapper_ ? slam_mapper_->GetGridJson(NowNs())
                     : nlohmann::json::object();
    SendJson(cfd, kHttpStatusOk, grid);
    return;
  }

  if (method == "GET" && path == "/api/slam/cloud") {
    const std::vector<uint8_t> cloud =
        slam_mapper_ ? slam_mapper_->EncodeCloudBinary(NowNs())
                     : std::vector<uint8_t>{};
    SendHttpResponse(cfd, kHttpStatusOk, "application/octet-stream",
                     cloud.data(), cloud.size());
    return;
  }

  if (method == "POST" && path == "/api/slam/reset") {
    bool locked = false;
    {
      std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
      if (IsMatchLocked()) {
        locked = true;
      } else if (slam_mapper_) {
        slam_mapper_->Reset();
      }
    }
    if (locked) {
      SendMatchLocked(cfd);
      return;
    }
    BumpStateVersion();
    SendJson(cfd, kHttpStatusOk, BuildSlamSummaryJson(NowNs()));
    return;
  }

  if (method == "POST" && path == "/api/slam/config") {
    try {
      const auto j = nlohmann::json::parse(body);
      if (!j.is_object()) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "SLAM config payload must be a JSON object"}});
        return;
      }
      bool locked = false;
      bool ok = false;
      std::string err;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else if (slam_mapper_) {
          ok = slam_mapper_->UpdateConfig(j, &err);
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      if (!ok) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", err.empty() ? "invalid SLAM config" : err}});
        return;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk, BuildSlamSummaryJson(NowNs()));
    } catch (const std::exception& e) {
      SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
    }
    return;
  }

  if (method == "GET" && path == "/api/status") {
    const auto s = BuildLegacyStatusJson();
    SendHttpResponse(cfd, kHttpStatusOk, "application/json; charset=utf-8",
                     reinterpret_cast<const uint8_t*>(s.data()), s.size());
    return;
  }

  if (method == "GET" && path == "/api/cameras") {
    const auto s = BuildLegacyCamerasJson();
    SendHttpResponse(cfd, kHttpStatusOk, "application/json; charset=utf-8",
                     reinterpret_cast<const uint8_t*>(s.data()), s.size());
    return;
  }

  if (method == "POST" && path == "/api/cameras/rescan") {
    bool locked = false;
    {
      std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
      if (IsMatchLocked()) {
        locked = true;
      } else {
        if (stopping_.load(std::memory_order_acquire)) return;
        RescanLiveCameras(/*force_reopen=*/true);
      }
    }
    if (locked) {
      SendMatchLocked(cfd);
      return;
    }
    if (stopping_.load(std::memory_order_acquire)) return;
    SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
    return;
  }

  // ---- Persistence, Export, Import, Match Lock ----
  if (method == "GET" && path == "/api/config/export") {
    VisionConfig vc;
    {
      std::lock_guard lock(config_mu_);
      vc = BuildVisionConfigLocked();
    }
    const std::string json_str = ExportJsonString(vc, kExportJsonIndentSpaces);
    SendHttpResponse(
        cfd, kHttpStatusOk, "application/json; charset=utf-8",
        reinterpret_cast<const uint8_t*>(json_str.data()), json_str.size(),
        "Content-Disposition: attachment; filename=\"vision-config.json\"\r\n");
    return;
  }

  if (method == "POST" && path == "/api/config/save") {
    std::string err;
    bool was_locked = false;
    bool ok = false;
    {
      std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
      ok = SaveConfig(&err, /*check_match_lock=*/true, &was_locked);
    }
    if (was_locked) {
      SendMatchLocked(cfd);
      return;
    }
    if (!ok) {
      SendJson(cfd, kHttpStatusInternalError,
               {{"error", err.empty() ? "failed to save config" : err}});
    } else {
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
    }
    return;
  }

  if (method == "POST" && path == "/api/config/import") {
    if (IsMatchLocked()) {
      SendMatchLocked(cfd);
      return;
    }
    try {
      const auto j = nlohmann::json::parse(body);
      VisionConfig imported;
      std::string err;
      if (!ImportJson(j, &imported, &err)) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", err}});
        return;
      }
      // Changing Match Lock state via /api/config/import requires the same
      // authorization as /api/config/match-lock; active Match Lock always fails
      // closed with HTTP 423.
      bool allow_match_lock_change = false;
      int auth_status = kHttpStatusForbidden;
      std::string auth_err;
      if (imported.match_lock) {
        const bool is_loopback = config_.peer_is_loopback
                                     ? config_.peer_is_loopback(cfd)
                                     : IsSocketPeerLoopback(cfd);
        const std::string header_tok =
            ExtractHeader(hdr_block, "X-Vision-Unlock-Token");
        std::string tok_copy;
        {
          std::lock_guard lock(config_mu_);
          tok_copy = unlock_token_;
        }
        allow_match_lock_change = EvaluateMatchLockAuth(
            is_loopback, tok_copy, header_tok, j, &auth_status, &auth_err);
      }

      int status = kHttpStatusBadRequest;
      bool applied = false;
      {
        std::unique_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          status = kHttpStatusLocked;
        } else if (imported.match_lock && !allow_match_lock_change) {
          status = auth_status;
          err = auth_err;
        } else {
          applied = ApplyImportedConfig(imported, &err, &j, &status,
                                        allow_match_lock_change);
        }
      }
      if (!applied) {
        if (status == kHttpStatusLocked) {
          SendMatchLocked(cfd);
        } else {
          SendJson(cfd, status, {{"error", err}});
        }
        return;
      }
      SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
    }
    return;
  }

  if (method == "POST" && path == "/api/config/match-lock") {
    try {
      const auto j = body.empty() ? nlohmann::json::object()
                                  : nlohmann::json::parse(body);
      if (!j.contains("locked") || !j["locked"].is_boolean()) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "expected boolean field 'locked'"}});
        return;
      }
      const bool target_locked = j["locked"].get<bool>();
      {
        const bool is_loopback = config_.peer_is_loopback
                                     ? config_.peer_is_loopback(cfd)
                                     : IsSocketPeerLoopback(cfd);
        const std::string header_tok =
            ExtractHeader(hdr_block, "X-Vision-Unlock-Token");
        std::string tok_copy;
        {
          std::lock_guard lock(config_mu_);
          tok_copy = unlock_token_;
        }
        int auth_status = kHttpStatusForbidden;
        std::string auth_err;
        if (!EvaluateMatchLockAuth(is_loopback, tok_copy, header_tok, j,
                                   &auth_status, &auth_err)) {
          SendJson(cfd, auth_status, {{"error", auth_err}});
          return;
        }
      }
      {
        // Wait for all in-flight mutating REST operations to finish before
        // flipping match_lock_ so zero mutations can commit after 200 OK.
        std::unique_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        std::lock_guard lock(config_mu_);
        match_lock_ = target_locked;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
    }
    return;
  }

  // ---- talOS, NT4, Field Layout, Fusion, Fault Simulation ----
  if (method == "POST" && path == "/api/talos") {
    if (IsMatchLocked()) {
      SendMatchLocked(cfd);
      return;
    }
    if (config_.robot_transport != "talos") {
      SendJson(cfd, kHttpStatusBadRequest,
               {{"error", "talOS transport is not active"}});
      return;
    }
    try {
      const auto j = nlohmann::json::parse(body);
      if (!j.is_object()) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "talos payload must be a JSON object"}});
        return;
      }
      if (!j.contains("use_imu_prior") || !j["use_imu_prior"].is_boolean()) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "use_imu_prior must be a boolean"}});
        return;
      }
      const bool use_imu_prior = j["use_imu_prior"].get<bool>();
      bool locked = false;
      bool ok = true;
      std::string toggle_err;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else if (config_.on_talos_imu_toggle) {
          ok = config_.on_talos_imu_toggle(use_imu_prior, &toggle_err);
        } else {
          ok = false;
          toggle_err = "talOS IMU toggle handler not configured";
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      if (!ok) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", toggle_err.empty()
                                ? "failed to update talOS IMU prior setting"
                                : toggle_err}});
        return;
      }
      WakeFusionLoop();
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
    }
    return;
  }

  if (method == "POST" && path == "/api/nt4") {
    if (IsMatchLocked()) {
      SendMatchLocked(cfd);
      return;
    }
    if (config_.robot_transport == "talos" ||
        config_.external_transport != nullptr) {
      SendJson(cfd, kHttpStatusBadRequest,
               {{"error",
                 "NT4 configuration is disabled while talOS transport is active"}});
      return;
    }
    try {
      const auto j = nlohmann::json::parse(body);
      Nt4PatchUpdate patch;
      std::string val_err;
      if (!ValidateNt4PatchJson(j, &patch, &val_err)) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", val_err}});
        return;
      }
      const bool replay_mode = !config_.replay_dir.empty();
      if (replay_mode && !config_.replay_publish_nt &&
          patch.enabled.has_value() && *patch.enabled) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error",
                   "NT4 publishing is disabled during replay; restart with "
                   "--replay-publish-nt to opt in"}});
        return;
      }
      std::optional<std::string> next_sim_pose_topic;
      if (j.contains("sim_robot_pose_topic")) {
        if (!j["sim_robot_pose_topic"].is_string()) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", "sim_robot_pose_topic must be a string"}});
          return;
        }
        const std::string topic = j["sim_robot_pose_topic"].get<std::string>();
        if (!IsValidOptionalNtTopic(topic)) {
          SendJson(
              cfd, kHttpStatusBadRequest,
              {{"error",
                "sim_robot_pose_topic must be empty (for default) or a "
                "non-blank topic without leading/trailing whitespace or "
                "control characters"}});
          return;
        }
        next_sim_pose_topic = topic;
      }

      bool locked = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else {
          std::lock_guard nt4_lk(nt4_reconfig_mu_);
          auto cfg = nt4_adapter_->GetConfig();
          if (patch.enabled.has_value()) cfg.enabled = *patch.enabled;
          if (replay_mode && !config_.replay_publish_nt) {
            cfg.enabled = false;
          }
          if (patch.server_host.has_value()) {
            cfg.server_host = *patch.server_host;
          } else if (patch.team_number.has_value() && *patch.team_number > 0) {
            // Setting an FRC team number without an explicit server_host clears
            // a default loopback host so NT4 immediately targets 10.TE.AM.2.
            const std::string cur_host =
                ToLowerAscii(TrimAscii(cfg.server_host));
            if (cur_host == "127.0.0.1" || cur_host == "localhost") {
              cfg.server_host.clear();
            }
          }
          if (patch.server_port.has_value()) {
            cfg.server_port = *patch.server_port;
          }
          if (patch.team_number.has_value()) {
            cfg.team_number = *patch.team_number;
          }
          if (patch.table_prefix.has_value()) {
            cfg.table_prefix = *patch.table_prefix;
          }
          if (patch.publish_detections_json.has_value()) {
            cfg.publish_detections_json = *patch.publish_detections_json;
          }
          if (patch.use_imu_prior.has_value()) {
            cfg.use_imu_prior = *patch.use_imu_prior;
          }
          if (patch.gyro_rotation2d_topic.has_value()) {
            cfg.gyro_rotation2d_topic = *patch.gyro_rotation2d_topic;
          }
          if (next_sim_pose_topic.has_value()) {
            cfg.sim_robot_pose_topic = *next_sim_pose_topic;
          }
          cfg.demo_mode = config_.demo_mode && !replay_mode;
          cfg.replay_mode = replay_mode;
          cfg.clock_fn = config_.clock_fn;
          {
            std::lock_guard lock(config_mu_);
            PopulateNt4LayoutFieldsLocked(cfg);
          }
          nt4_adapter_->Reconfigure(cfg);
          SyncNt4Health();
          if (cfg.enabled) {
            nt4_adapter_->Start();
          } else {
            nt4_adapter_->Stop();
          }
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
    }
    return;
  }

  if (method == "POST" && path == "/api/fms/stream-policy") {
    if (IsMatchLocked()) {
      SendMatchLocked(cfd);
      return;
    }
    try {
      const auto j = nlohmann::json::parse(body);
      if (!j.is_object()) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "fms stream policy payload must be a JSON object"}});
        return;
      }
      if (!j.contains("fms_stream_policy") ||
          !j["fms_stream_policy"].is_string()) {
        SendJson(
            cfd, kHttpStatusBadRequest,
            {{"error",
              "fms_stream_policy must be a string ('low_bw', 'shed', or 'normal')"}});
        return;
      }
      const std::string next_policy =
          j["fms_stream_policy"].get<std::string>();
      if (!vision::IsValidFmsStreamPolicy(next_policy)) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error",
                   "invalid fms_stream_policy '" + next_policy +
                       "' (expected 'low_bw', 'shed', or 'normal')"}});
        return;
      }
      bool locked = false;
      std::string active_mode;
      bool stream_shed = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        std::lock_guard lock(config_mu_);
        if (match_lock_) {
          locked = true;
        } else {
          fms_stream_policy_ = next_policy;
          const std::string_view mode =
              ActiveFmsStreamMode(latest_fms_, fms_stream_policy_);
          active_mode = std::string(mode);
          stream_shed = (mode == vision::kFmsStreamPolicyShed);
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk,
               {{"ok", true},
                {"fms_stream_policy", next_policy},
                {"fms_stream_mode_active", active_mode},
                {"stream_shed_for_fms", stream_shed}});
    } catch (const std::exception& e) {
      SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
    }
    return;
  }

  if (method == "POST" && path == "/api/fusion") {
    if (IsMatchLocked()) {
      SendMatchLocked(cfd);
      return;
    }
    try {
      const auto j = nlohmann::json::parse(body);
      if (!j.is_object()) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "fusion payload must be a JSON object"}});
        return;
      }
      std::optional<double> next_m;
      std::optional<double> next_deg;
      std::string val_err;
      if (j.contains("disagreement_threshold_m")) {
        double v = 0.0;
        if (!ParseStrictDoubleInRange(j, "disagreement_threshold_m",
                                      kMinRuntimeDisagreementThresholdM,
                                      kMaxRuntimeDisagreementThresholdM, &v,
                                      &val_err)) {
          SendJson(cfd, kHttpStatusBadRequest, {{"error", val_err}});
          return;
        }
        next_m = v;
      }
      if (j.contains("disagreement_threshold_deg")) {
        double v = 0.0;
        if (!ParseStrictDoubleInRange(j, "disagreement_threshold_deg",
                                      kMinRuntimeDisagreementThresholdDeg,
                                      kMaxRuntimeDisagreementThresholdDeg, &v,
                                      &val_err)) {
          SendJson(cfd, kHttpStatusBadRequest, {{"error", val_err}});
          return;
        }
        next_deg = v;
      }
      bool locked = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        std::lock_guard lock(config_mu_);
        if (match_lock_) {
          locked = true;
        } else {
          if (next_m.has_value()) disagreement_threshold_m_ = *next_m;
          if (next_deg.has_value()) disagreement_threshold_deg_ = *next_deg;
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
    }
    return;
  }

  if (method == "POST" && path == "/api/layout") {
    if (IsMatchLocked()) {
      SendMatchLocked(cfd);
      return;
    }
    try {
      const auto j = nlohmann::json::parse(body);
      FieldLayout new_layout;
      std::string new_path;
      std::string custom_raw_json;
      std::string err;
      bool ok = false;
      if (j.contains("preset") && j["preset"].is_string()) {
        ok = LoadPresetFieldLayout(j["preset"].get<std::string>(), &new_layout,
                                   &new_path, &err);
      } else if (j.contains("json")) {
        std::string raw_json = j["json"].is_string()
                                   ? j["json"].get<std::string>()
                                   : j["json"].dump();
        ok = LoadFieldLayoutFromJson(raw_json, vision::kFrcAprilTagSizeM,
                                     &new_layout, &err);
        if (ok) {
          if (j.contains("name") && j["name"].is_string() &&
              !j["name"].get<std::string>().empty()) {
            new_layout.name = j["name"].get<std::string>();
          }
          custom_raw_json = std::move(raw_json);
        }
      } else if (j.contains("field-tags") || j.contains("tags")) {
        ok = LoadFieldLayoutFromJson(body, vision::kFrcAprilTagSizeM,
                                     &new_layout, &err);
        if (ok) {
          custom_raw_json = body;
        }
      } else {
        err = "Expected 'preset' or 'json' field layout payload";
      }

      if (!ok) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", err}});
        return;
      }
      // Probe & validate a default `.glb` candidate strictly off-lock (never
      // while holding `match_lock_gate_mu_` or `config_mu_`) when no `.glb` is
      // active and the user has not explicitly turned 3D CAD off.
      std::optional<std::pair<std::string, std::filesystem::path>> auto_mesh;
      {
        bool should_try_auto_mesh = false;
        {
          std::lock_guard lock(config_mu_);
          should_try_auto_mesh = config_.field_3d_path.empty() &&
                                 active_field_mesh_path_.empty() &&
                                 !field_mesh_explicitly_disabled_;
        }
        if (should_try_auto_mesh) {
          std::string auto_name;
          std::filesystem::path auto_path;
          if (SelectBestDefaultFieldMesh(config_.fields_dir, new_layout,
                                         new_path, &auto_name, &auto_path)) {
            auto_mesh.emplace(std::move(auto_name), std::move(auto_path));
          }
        }
      }
      bool locked = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else {
          if (!custom_raw_json.empty()) {
            const auto custom_p = CustomLayoutPath();
            std::string werr;
            if (WriteAtomicallyToFile(custom_p, custom_raw_json, &werr)) {
              new_path = custom_p.string();
            } else {
              new_path = "custom:" + new_layout.name;
            }
          }
          ApplyFieldLayout(new_layout, new_path,
                           /*update_synthetic_sources=*/true,
                           /*clear_layout_error=*/true,
                           auto_mesh ? &*auto_mesh : nullptr);
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
    }
    return;
  }

  if (method == "POST" && path == "/api/sim/fault") {
    try {
      const auto j = body.empty() ? nlohmann::json::object()
                                  : nlohmann::json::parse(body);
      const std::string scenario = j.value("scenario", std::string("none"));
      const std::string cam_key = j.value("camera_key", std::string(""));
      int status = kHttpStatusOk;
      std::string err;
      bool ok = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        ok = ApplyFaultScenario(scenario, cam_key, &status, &err);
      }
      if (!ok) {
        if (status == kHttpStatusLocked) {
          SendMatchLocked(cfd);
        } else {
          SendJson(cfd, status, {{"error", err}});
        }
        return;
      }
      SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
    }
    return;
  }

  if (method == "DELETE" && path == "/api/cameras/offline") {
    int status = kHttpStatusOk;
    std::string err;
    bool ok = false;
    {
      std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
      ok = DeleteOfflineCameraSlots(&status, &err);
    }
    if (!ok) {
      if (status == kHttpStatusLocked) {
        SendMatchLocked(cfd);
      } else {
        SendJson(cfd, status, {{"error", err}});
      }
      return;
    }
    SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
    return;
  }

  // ---- Per-Camera Routes (/api/cameras/<stable_key>[/...]) ----
  std::string cam_key, cam_suffix;
  if (ParseCameraRoute(path, cam_key, cam_suffix)) {
    if (method == "DELETE" && cam_suffix.empty()) {
      int status = kHttpStatusOk;
      std::string err;
      bool ok = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        ok = DeleteCameraSlot(cam_key, &status, &err);
      }
      if (!ok) {
        if (status == kHttpStatusLocked) {
          SendMatchLocked(cfd);
        } else {
          SendJson(cfd, status, {{"error", err}});
        }
        return;
      }
      SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
      return;
    }

    if (method == "POST" && cam_suffix == "/rebind") {
      if (IsMatchLocked()) {
        SendMatchLocked(cfd);
        return;
      }
      try {
        const auto j = nlohmann::json::parse(body);
        if (!j.is_object()) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", "rebind payload must be a JSON object"}});
          return;
        }
        if (!j.contains("target_stable_key") ||
            !j["target_stable_key"].is_string()) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", "target_stable_key must be a non-empty string"}});
          return;
        }
        const std::string target_key =
            j["target_stable_key"].get<std::string>();
        if (target_key.empty() || target_key == cam_key) {
          SendJson(
              cfd, kHttpStatusBadRequest,
              {{"error",
                "target_stable_key must be non-empty and differ from source key"}});
          return;
        }
        bool include_calibrations = true;
        if (j.contains("include_calibrations")) {
          if (!j["include_calibrations"].is_boolean()) {
            SendJson(cfd, kHttpStatusBadRequest,
                     {{"error", "include_calibrations must be a boolean"}});
            return;
          }
          include_calibrations = j["include_calibrations"].get<bool>();
        }

        int status = kHttpStatusBadRequest;
        std::string err;
        nlohmann::json resp_json;
        bool ok = false;
        {
          std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
          ok = RebindCameraSlot(cam_key, target_key, include_calibrations,
                                &resp_json, &status, &err);
        }
        if (!ok) {
          if (status == kHttpStatusLocked) {
            SendMatchLocked(cfd);
          } else {
            SendJson(cfd, status, {{"error", err}});
          }
          return;
        }
        SendJson(cfd, kHttpStatusOk, std::move(resp_json));
      } catch (const std::exception& e) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
      }
      return;
    }

    auto cam = FindCamera(cam_key);
    if (!cam) {
      SendJson(cfd, kHttpStatusNotFound,
               {{"error", "Camera not found: " + cam_key}});
      return;
    }

    if (method == "GET" && cam_suffix == "/calibrate/export") {
      const auto params = ParseQueryParams(query);
      std::string fmt = "opencv";
      if (auto it = params.find("format"); it != params.end()) {
        fmt = it->second;
      }
      if (fmt != "opencv" && fmt != "photonvision") {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error",
                   "Unsupported export format; expected 'opencv' or "
                   "'photonvision'"}});
        return;
      }
      uint32_t w = 0;
      uint32_t h = 0;
      const auto wit = params.find("width");
      const auto hit = params.find("height");
      if ((wit != params.end()) != (hit != params.end())) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", "Both width and height query params are required"}});
        return;
      }
      if (wit != params.end()) {
        if (!ParsePositiveUint32Strict(wit->second, &w) ||
            !ParsePositiveUint32Strict(hit->second, &h)) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", "Invalid width or height query parameter"}});
          return;
        }
      } else {
        CameraMode mode;
        if (cam->runner) {
          cam->runner->WithSource([&](CameraSource* src) {
            if (src) mode = src->NegotiatedMode();
          });
        }
        std::lock_guard lk(cam->mu);
        w = mode.width > 0 ? mode.width : cam->config.requested_mode.width;
        h = mode.height > 0 ? mode.height : cam->config.requested_mode.height;
      }
      std::optional<CalibrationRecord> rec_copy;
      {
        std::lock_guard lk(cam->mu);
        if (const auto* cal = cam->config.FindCalibration(w, h)) {
          rec_copy = *cal;
        }
      }
      if (!rec_copy.has_value()) {
        SendJson(cfd, kHttpStatusNotFound,
                 {{"error", "No calibration found for resolution " +
                                CameraConfigEntry::ResolutionKey(w, h)}});
        return;
      }
      const nlohmann::json out_json =
          (fmt == "photonvision")
              ? ExportPhotonVisionCalibrationJson(*rec_copy)
              : ExportOpenCvCalibrationJson(*rec_copy);
      SendJson(cfd, kHttpStatusOk, out_json);
      return;
    }

    if (method == "GET" && cam_suffix == "/frame.bmp") {
      std::shared_ptr<const Frame> frame_copy;
      {
        std::lock_guard lk(cam->mu);
        frame_copy = cam->latest_frame;
      }
      std::vector<uint8_t> bmp;
      if (frame_copy && frame_copy->holds_image()) {
        std::vector<uint8_t> gray_scratch;
        if (const uint8_t* gray = frame_copy->AsGray8(gray_scratch)) {
          bmp = EncodeGray8Bmp(gray, frame_copy->width(), frame_copy->height());
        }
      }
      if (bmp.empty()) {
        SendJson(cfd, kHttpStatusServiceUnavailable,
                 {{"error", "no frame available yet"}});
      } else {
        SendHttpResponse(cfd, kHttpStatusOk, "image/bmp", bmp.data(),
                         bmp.size());
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/identify") {
      {
        std::lock_guard lk(cam->mu);
        cam->identify_until_ns = NowNs() + kIdentifyPulseDurationNs;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
      return;
    }

    if (method == "POST" && cam_suffix == "/snapshot") {
      bool locked = false;
      bool ok = false;
      uint64_t frames_written = 0;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else {
          std::shared_ptr<const Frame> frame_copy;
          FrameResult res_copy;
          std::optional<Pose2d> truth_copy;
          std::string cam_name_copy;
          {
            std::lock_guard lk(cam->mu);
            if (cam->latest_frame && cam->latest_frame->holds_image() &&
                recorder_) {
              frame_copy = cam->latest_frame;
              res_copy = cam->latest_result;
              truth_copy = cam->latest_truth;
              cam_name_copy = cam->config.name;
            }
          }
          if (frame_copy && recorder_ && cam->runner &&
              cam->runner->pipeline()) {
            auto pcfg = cam->runner->pipeline()->GetConfigSnapshot();
            if (!cam_name_copy.empty()) {
              pcfg.camera_name = cam_name_copy;
              res_copy.camera_name = cam_name_copy;
            }
            ok = recorder_->WriteNow(*frame_copy, res_copy, pcfg, "sampled",
                                     truth_copy);
          }
          frames_written = recorder_ ? recorder_->frames_written() : 0;
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      SendJson(cfd, ok ? kHttpStatusOk : kHttpStatusInternalError,
               {{"saved", ok}, {"frames_written", frames_written}});
      return;
    }

    // All remaining camera routes mutate configuration / calibration -> Match Lock!
    if (IsMatchLocked()) {
      SendMatchLocked(cfd);
      return;
    }

    if (method == "POST" && cam_suffix == "/config") {
      try {
        const auto j = nlohmann::json::parse(body);
        if (!j.is_object()) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", "config patch must be a JSON object"}});
          return;
        }
        if (j.contains("distortion_model")) {
          SendJson(
              cfd, kHttpStatusBadRequest,
              {{"error",
                "distortion_model cannot be changed directly via /config; use "
                "/calibrate/start + /calibrate/solve, /api/config/import, or "
                "/copy-from"}});
          return;
        }
        const bool replay_mode = !config_.replay_dir.empty();
        if (j.contains("auto_record")) {
          if (!j["auto_record"].is_boolean()) {
            SendJson(cfd, kHttpStatusBadRequest,
                     {{"error", "auto_record must be boolean"}});
            return;
          }
          if (replay_mode && j["auto_record"].get<bool>()) {
            // Fail closed: never record replayed frames back to disk.
            SendJson(cfd, kHttpStatusBadRequest,
                     {{"error",
                       "auto_record is disabled during replay mode; replayed "
                       "frames cannot be recorded back to disk"}});
            return;
          }
        }

        int err_status = 0;
        std::string err_msg;
        bool locked = false;
        {
          std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
          if (IsMatchLocked()) {
            locked = true;
          } else {
            // Serialize read-modify-write config patches per camera so
            // concurrent POST /config calls cannot clobber each other or race
            // ConfigureStagesFromSpecs.
            std::lock_guard<std::mutex> edit_lk(cam->config_edit_mu);
            CameraConfigEntry candidate;
            bool cal_active = false;
            std::string old_name;
            {
              std::lock_guard lk(cam->mu);
              candidate = cam->config;
              old_name = cam->config.name;
              cal_active = cam->calibration_session.IsActive();
            }

            bool name_changed = false;
            bool enabled_changed = false;
            bool mode_changed = false;
            bool controls_changed = false;
            bool detector_changed = false;
            bool stages_changed = false;
            bool extrinsics_changed = false;
            bool latency_changed = false;
            const bool prev_needs_color =
                vision::PipelineNeedsColorFrames(candidate.pipeline_stages);
            std::string val_err;

            if (j.contains("name")) {
              if (!j["name"].is_string() ||
                  j["name"].get<std::string>().empty()) {
                err_status = kHttpStatusBadRequest;
                err_msg = "camera.name must be a non-empty string";
              } else {
                const auto nm = j["name"].get<std::string>();
                if (nm != candidate.name) {
                  candidate.name = nm;
                  name_changed = true;
                }
              }
            }
            if (err_status == 0 && j.contains("enabled")) {
              if (!j["enabled"].is_boolean()) {
                err_status = kHttpStatusBadRequest;
                err_msg = "camera.enabled must be boolean";
              } else {
                const bool en = j["enabled"].get<bool>();
                enabled_changed = (en != candidate.enabled);
                candidate.enabled = en;
              }
            }
            if (err_status == 0 && j.contains("requested_mode")) {
              if (cal_active) {
                err_status = kHttpStatusConflict;
                err_msg =
                    "Cannot change requested_mode while calibration "
                    "session is active";
              } else if (!CameraModeFromJson(j["requested_mode"],
                                             &candidate.requested_mode,
                                             &val_err)) {
                err_status = kHttpStatusBadRequest;
                err_msg = val_err;
              } else {
                mode_changed = true;
              }
            }
            if (err_status == 0 && j.contains("controls")) {
              if (!CameraControlsFromJson(j["controls"], &candidate.controls,
                                          &val_err)) {
                err_status = kHttpStatusBadRequest;
                err_msg = val_err;
              } else {
                controls_changed = true;
              }
            }
            if (err_status == 0) {
              if (j.contains("detector")) {
                if (!j["detector"].is_object()) {
                  err_status = kHttpStatusBadRequest;
                  err_msg = "camera.detector must be a JSON object";
                } else {
                  candidate.detector.ApplyJsonPatch(j["detector"]);
                  detector_changed = true;
                }
              } else if (j.contains("min_decision_margin") ||
                         j.contains("quad_decimate") ||
                         j.contains("backend") || j.contains("family") ||
                         j.contains("max_single_tag_ambiguity") ||
                         j.contains("high_ambiguity_warning_threshold") ||
                         j.contains("reject_single_tag_poses") ||
                         j.contains("single_tag_trust_scale") ||
                         j.contains("max_tag_range_m") ||
                         j.contains("max_reproj_error_px")) {
                candidate.detector.ApplyJsonPatch(j);
                detector_changed = true;
              }
            }
            if (err_status == 0 && j.contains("pipeline_stages")) {
              if (!j["pipeline_stages"].is_array()) {
                err_status = kHttpStatusBadRequest;
                err_msg = "camera.pipeline_stages must be a JSON array";
              } else if (j["pipeline_stages"].size() > kMaxPipelineStages) {
                err_status = kHttpStatusBadRequest;
                err_msg = "camera.pipeline_stages exceeds maximum of " +
                          std::to_string(kMaxPipelineStages) + " stages";
              } else {
                std::vector<PipelineStageSpec> next_stages;
                next_stages.reserve(j["pipeline_stages"].size());
                std::unordered_set<std::string> seen_stage_ids;
                for (size_t i = 0; i < j["pipeline_stages"].size(); ++i) {
                  PipelineStageSpec spec;
                  std::string stage_err;
                  if (!PipelineStageSpecFromJson(j["pipeline_stages"][i], &spec,
                                                 &stage_err)) {
                    err_status = kHttpStatusBadRequest;
                    err_msg = "camera.pipeline_stages[" + std::to_string(i) +
                              "]: " + stage_err;
                    break;
                  }
                  const std::string eff_id =
                      spec.id.empty() ? spec.kind : spec.id;
                  if (!seen_stage_ids.insert(eff_id).second) {
                    err_status = kHttpStatusBadRequest;
                    err_msg = "camera.pipeline_stages[" + std::to_string(i) +
                              "]: duplicate pipeline stage id: " + eff_id;
                    break;
                  }
                  next_stages.push_back(std::move(spec));
                }
                if (err_status == 0 && !vision::HasAnyEnabledStage(next_stages)) {
                  err_status = kHttpStatusBadRequest;
                  err_msg =
                      "camera.pipeline_stages must include at least one "
                      "enabled stage";
                } else if (err_status == 0) {
                  candidate.pipeline_stages = std::move(next_stages);
                  stages_changed = true;
                }
              }
            }
            if (err_status == 0 && j.contains("stream")) {
              if (!StreamSettingsFromJson(j["stream"], &candidate.stream,
                                          &val_err)) {
                err_status = kHttpStatusBadRequest;
                err_msg = val_err;
              }
            }
            if (err_status == 0 && j.contains("extrinsics")) {
              if (!ApplyCameraExtrinsicsUpdate(j["extrinsics"], &candidate,
                                               &val_err)) {
                err_status = kHttpStatusBadRequest;
                err_msg = val_err;
              } else {
                extrinsics_changed = true;
              }
            }
            if (err_status == 0 && j.contains("extrinsics_valid")) {
              if (!j["extrinsics_valid"].is_boolean()) {
                err_status = kHttpStatusBadRequest;
                err_msg = "camera.extrinsics_valid must be boolean";
              } else if (j["extrinsics_valid"].get<bool>() !=
                         candidate.HasValidExtrinsics()) {
                err_status = kHttpStatusBadRequest;
                err_msg =
                    "camera.extrinsics_valid is computed from extrinsics "
                    "and cannot be set directly";
              }
            }
            if (err_status == 0 && j.contains("latency_offset_ms")) {
              double lat_ms = 0.0;
              if (!ParseStrictDoubleInRange(j, "latency_offset_ms",
                                            -vision::kMaxLatencyOffsetMs,
                                            vision::kMaxLatencyOffsetMs,
                                            &lat_ms, &val_err)) {
                err_status = kHttpStatusBadRequest;
                err_msg = "camera." + val_err;
              } else {
                candidate.latency_offset_ms = lat_ms;
                latency_changed = true;
              }
            }

            auto pipe = cam->runner ? cam->runner->pipeline() : nullptr;
            if (err_status == 0 && stages_changed && pipe) {
              std::string stage_err;
              if (!pipe->ConfigureStagesFromSpecs(candidate.pipeline_stages,
                                                  &stage_err)) {
                err_status = kHttpStatusBadRequest;
                err_msg = stage_err.empty()
                              ? "invalid pipeline_stages configuration"
                              : stage_err;
              }
            }

            if (err_status == 0) {
              // Atomic commit after full validation
              {
                std::lock_guard lk(cam->mu);
                if (stages_changed) {
                  candidate.pipeline_stages_valid = true;
                  candidate.pipeline_stages_error.clear();
                  candidate.raw_invalid_pipeline_stages.reset();
                }
                cam->config = candidate;
                cam->pipeline_stages_valid = candidate.pipeline_stages_valid;
                cam->pipeline_stages_error = candidate.pipeline_stages_error;
                if (stages_changed &&
                    !vision::HasEnabledAprilTagStage(
                        candidate.pipeline_stages)) {
                  cam->latest_result.pose.valid = false;
                  cam->latest_result.pose.tag_count = 0;
                  cam->latest_result.pose_trust = "no_apriltag";
                  cam->latest_result.tags.clear();
                  cam->recent_results.clear();
                }
                if (stages_changed &&
                    !HasEnabledDepthStage(candidate.pipeline_stages)) {
                  cam->recent_frames.clear();
                }
                if (!candidate.stream.enabled) {
                  cam->bitrate_tracker.Clear();
                }
              }

              if (j.contains("auto_record") && j["auto_record"].is_boolean() &&
                  worker_deps_) {
                const bool ar = !replay_mode && j["auto_record"].get<bool>();
                worker_deps_->auto_record.store(ar);
                for (const auto& c : SnapshotCameras()) {
                  if (c && c->runner) {
                    c->runner->SetRecorder(replay_mode ? nullptr : recorder_,
                                           ar);
                  }
                }
              }

              if (name_changed) {
                if (cam->runner) {
                  cam->runner->SetPipelineCameraName(candidate.name);
                }
                if (nt4_adapter_ && !old_name.empty() &&
                    !IsCameraNameStillInUse(old_name)) {
                  nt4_adapter_->UnpublishCamera(old_name);
                }
              }
              if (detector_changed && pipe) {
                pipe->UpdateDetectorSettings(candidate.detector);
              }
              if (extrinsics_changed) {
                ClearCameraQuarantine(cam->stable_key, cam);
                if (pipe) pipe->UpdateExtrinsics(candidate.extrinsics);
                if (cam->runner && candidate.HasValidExtrinsics()) {
                  cam->runner->WithSourceSnapshot([&](CameraSource* src) {
                    if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
                      syn->UpdateExtrinsics(*candidate.extrinsics);
                    }
                  });
                }
              }
              if (latency_changed && pipe) {
                pipe->UpdateLatencyOffsetMs(candidate.latency_offset_ms);
              }
              const bool disabling_now = enabled_changed && !candidate.enabled;
              if (disabling_now && cam->runner) {
                cam->runner->SetEnabled(false);
                cam->runner->WithSourceSnapshot([](CameraSource* src) {
                  if (src) src->Stop();
                });
              }
              const bool next_needs_color =
                  vision::PipelineNeedsColorFrames(candidate.pipeline_stages);
              if (mode_changed ||
                  (stages_changed && prev_needs_color != next_needs_color)) {
                if (cam->runner) {
                  cam->runner->WithSourceSnapshot([&](CameraSource* src) {
                    if (!src) return;
                    const CameraMode effective_mode =
                        EffectiveCaptureModeForSource(candidate, src);
                    if (mode_changed || effective_mode != src->RequestedMode()) {
                      src->SetMode(effective_mode);
                    }
                  });
                }
                if (mode_changed) {
                  SyncCameraCalibrationState(cam.get());
                }
              }
              if (controls_changed && cam->runner) {
                cam->runner->WithSourceSnapshot([&](CameraSource* src) {
                  if (src) src->SetControls(candidate.controls);
                });
                cam->runner->ResetBlurCappedExposure();
              }
              if (enabled_changed && cam->runner) {
                if (candidate.enabled) {
                  std::lock_guard lk(cam->mu);
                  cam->latest_result.pose.valid = false;
                  cam->latest_result.pose.tag_count = 0;
                  cam->latest_result.pose_trust = "invalid";
                  cam->latest_result.tags.clear();
                  cam->recent_results.clear();
                  cam->recent_frames.clear();
                  cam->last_reopen_ns = NowNs();
                  cam->unhealthy_nt_published = false;
                }
                if (!disabling_now) {
                  cam->runner->SetEnabled(true);
                  cam->runner->WithSourceSnapshot([](CameraSource* src) {
                    if (src) src->Start();
                  });
                }
                if (!candidate.enabled) {
                  {
                    std::lock_guard lk(cam->mu);
                    cam->latest_result.pose.valid = false;
                    cam->latest_result.pose.tag_count = 0;
                    cam->latest_result.pose_trust = "invalid";
                    cam->latest_result.tags.clear();
                    cam->recent_results.clear();
                    cam->recent_frames.clear();
                  }
                  if (nt4_adapter_ && !IsCameraNameStillInUse(candidate.name)) {
                    nt4_adapter_->UnpublishCamera(candidate.name);
                  }
                }
              }

              if (extrinsics_changed || stages_changed || enabled_changed ||
                  name_changed) {
                if (extrinsics_changed || stages_changed) {
                  std::lock_guard lock(config_mu_);
                  if (extrinsics_changed) {
                    ClearExtrinsicsWarningsLocked(cam->stable_key);
                  }
                  if (stages_changed) {
                    ClearPipelineStagesWarningsLocked(cam->stable_key);
                  }
                }
                if (stages_changed || enabled_changed) {
                  SyncSlamActiveState();
                }
                SyncNt4Health();
                WakeFusionLoop();
              }
            }
          }
        }
        if (locked) {
          SendMatchLocked(cfd);
          return;
        }
        if (err_status != 0) {
          SendJson(cfd, err_status, {{"error", err_msg}});
          return;
        }
        BumpStateVersion();
        SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/extrinsics") {
      try {
        const auto j = nlohmann::json::parse(body);
        if (!j.is_object()) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", "extrinsics payload must be a JSON object"}});
          return;
        }
        const auto& ext_json = j.contains("extrinsics") ? j["extrinsics"] : j;
        bool locked = false;
        int err_status = 0;
        std::string err_msg;
        {
          std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
          if (IsMatchLocked()) {
            locked = true;
          } else {
            // Serialize read-modify-write patches per camera with POST /config
            // and POST /controls so concurrent requests cannot lose updates.
            std::lock_guard<std::mutex> edit_lk(cam->config_edit_mu);
            CameraConfigEntry candidate;
            {
              std::lock_guard lk(cam->mu);
              candidate = cam->config;
            }
            std::string val_err;
            if (!ApplyCameraExtrinsicsUpdate(ext_json, &candidate, &val_err)) {
              err_status = kHttpStatusBadRequest;
              err_msg = val_err;
            } else if (j.contains("extrinsics_valid")) {
              if (!j["extrinsics_valid"].is_boolean()) {
                err_status = kHttpStatusBadRequest;
                err_msg = "extrinsics_valid must be boolean";
              } else if (j["extrinsics_valid"].get<bool>() !=
                         candidate.HasValidExtrinsics()) {
                err_status = kHttpStatusBadRequest;
                err_msg =
                    "extrinsics_valid is computed from extrinsics and "
                    "cannot be set directly";
              }
            }
            if (err_status == 0) {
              const std::optional<CameraExtrinsics> next_ext =
                  candidate.extrinsics;
              {
                std::lock_guard lk(cam->mu);
                cam->config.extrinsics = candidate.extrinsics;
                cam->config.raw_invalid_extrinsics =
                    candidate.raw_invalid_extrinsics;
                cam->config.extrinsics_error = candidate.extrinsics_error;
              }
              {
                std::lock_guard lock(config_mu_);
                ClearExtrinsicsWarningsLocked(cam->stable_key);
              }
              ClearCameraQuarantine(cam->stable_key, cam);
              if (cam->runner) {
                if (auto pipe = cam->runner->pipeline()) {
                  pipe->UpdateExtrinsics(next_ext);
                }
                if (HasValidExtrinsics(next_ext)) {
                  cam->runner->WithSourceSnapshot([&](CameraSource* src) {
                    if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
                      syn->UpdateExtrinsics(*next_ext);
                    }
                  });
                }
              }
              SyncNt4Health();
              WakeFusionLoop();
            }
          }
        }
        if (locked) {
          SendMatchLocked(cfd);
          return;
        }
        if (err_status != 0) {
          SendJson(cfd, err_status, {{"error", err_msg}});
          return;
        }
        BumpStateVersion();
        SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/controls") {
      try {
        const auto j = nlohmann::json::parse(body);
        if (!j.is_object()) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", "controls payload must be a JSON object"}});
          return;
        }
        const auto& ctrl_json = j.contains("controls") ? j["controls"] : j;
        bool locked = false;
        int err_status = 0;
        std::string err_msg;
        {
          std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
          if (IsMatchLocked()) {
            locked = true;
          } else {
            std::lock_guard<std::mutex> edit_lk(cam->config_edit_mu);
            CameraControls next_controls;
            {
              std::lock_guard lk(cam->mu);
              next_controls = cam->config.controls;
            }
            std::string val_err;
            if (!CameraControlsFromJson(ctrl_json, &next_controls, &val_err)) {
              err_status = kHttpStatusBadRequest;
              err_msg = val_err;
            } else {
              {
                std::lock_guard lk(cam->mu);
                cam->config.controls = next_controls;
              }
              if (cam->runner) {
                cam->runner->WithSourceSnapshot([&](CameraSource* src) {
                  if (src) src->SetControls(next_controls);
                });
                cam->runner->ResetBlurCappedExposure();
              }
            }
          }
        }
        if (locked) {
          SendMatchLocked(cfd);
          return;
        }
        if (err_status != 0) {
          SendJson(cfd, err_status, {{"error", err_msg}});
          return;
        }
        BumpStateVersion();
        SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/quarantine/clear") {
      bool locked = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else {
          ClearCameraQuarantine(cam->stable_key, cam);
          SyncNt4Health();
          WakeFusionLoop();
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk,
               {{"ok", true},
                {"stable_key", cam->stable_key},
                {"quarantined", false}});
      return;
    }

    if (method == "POST" && cam_suffix == "/latency-calibration/start") {
      bool locked = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else {
          const int64_t now_ns = NowNs();
          std::lock_guard lk(cam->mu);
          cam->latency_cal.active = true;
          cam->latency_cal.started_ns = now_ns;
          cam->latency_cal.base_latency_offset_ms =
              cam->config.latency_offset_ms;
          cam->latency_cal.vision_samples.clear();
          cam->latency_cal.gyro_samples.clear();
          cam->latency_cal.last_gyro_ts_ns = 0;
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk,
               {{"ok", true},
                {"stable_key", cam->stable_key},
                {"active", true},
                {"sample_count", 0}});
      return;
    }

    if (method == "POST" && cam_suffix == "/latency-calibration/cancel") {
      bool locked = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else {
          std::lock_guard lk(cam->mu);
          cam->latency_cal = CameraSlot::LatencyCalibrationSession{};
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk,
               {{"ok", true},
                {"stable_key", cam->stable_key},
                {"active", false}});
      return;
    }

    if (method == "POST" && cam_suffix == "/latency-calibration/finish") {
      bool apply_result = false;
      if (!TrimAscii(body).empty()) {
        try {
          const auto j = nlohmann::json::parse(body);
          if (!j.is_object()) {
            SendJson(cfd, kHttpStatusBadRequest,
                     {{"error",
                       "latency-calibration finish body must be a JSON object"}});
            return;
          }
          if (j.contains("apply")) {
            if (!j["apply"].is_boolean()) {
              SendJson(cfd, kHttpStatusBadRequest,
                       {{"error", "apply must be boolean"}});
              return;
            }
            apply_result = j["apply"].get<bool>();
          }
        } catch (const std::exception& e) {
          SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
          return;
        }
      }

      bool locked = false;
      bool was_active = false;
      int64_t started_ns = 0;
      double base_latency_ms = 0.0;
      std::vector<vision::LatencyCalSample> vision_samples;
      std::vector<vision::GyroYawSample> gyro_samples;
      int64_t last_gyro_ts_ns = 0;
      vision::LatencyCalResult cal_res;
      bool applied = false;
      bool missing_gyro = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else {
          std::vector<vision::GyroYawSample> latest_gyro;
          if (nt4_adapter_) {
            latest_gyro = nt4_adapter_->gyro_history().SnapshotSamples();
          }
          {
            std::lock_guard lk(cam->mu);
            was_active = cam->latency_cal.active;
            started_ns = cam->latency_cal.started_ns;
            base_latency_ms = cam->latency_cal.base_latency_offset_ms;
            vision_samples = std::move(cam->latency_cal.vision_samples);
            gyro_samples = std::move(cam->latency_cal.gyro_samples);
            last_gyro_ts_ns = cam->latency_cal.last_gyro_ts_ns;
            cam->latency_cal = CameraSlot::LatencyCalibrationSession{};
          }
          if (was_active) {
            const int64_t min_ts_ns =
                started_ns > kLatencyCalGyroLeadWindowNs
                    ? (started_ns - kLatencyCalGyroLeadWindowNs)
                    : 0;
            for (const auto& gs : latest_gyro) {
              if (gyro_samples.size() >= kMaxLatencyCalGyroSamples) break;
              if (gs.timestamp_ns < min_ts_ns ||
                  gs.timestamp_ns <= last_gyro_ts_ns ||
                  !std::isfinite(gs.yaw_rad)) {
                continue;
              }
              gyro_samples.push_back(gs);
              last_gyro_ts_ns = gs.timestamp_ns;
            }
            if (gyro_samples.empty()) {
              missing_gyro = true;
              cal_res.ok = false;
              cal_res.sample_count = vision_samples.size();
              cal_res.error =
                  "No robot gyro samples received (enable NT4 IMU gyro topic "
                  "and spin robot >= 30 deg/s)";
            } else {
              cal_res = vision::LatencyCalibrator::Solve(
                  vision_samples, gyro_samples, base_latency_ms);
            }
            if (cal_res.ok && apply_result) {
              {
                std::lock_guard lk(cam->mu);
                cam->config.latency_offset_ms =
                    cal_res.solved_latency_offset_ms;
              }
              if (cam->runner) {
                if (auto pipe = cam->runner->pipeline()) {
                  pipe->UpdateLatencyOffsetMs(cal_res.solved_latency_offset_ms);
                }
              }
              applied = true;
            }
          }
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      if (!was_active) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"ok", false},
                  {"error", "Latency calibration session is not active"}});
        return;
      }
      BumpStateVersion();
      if (!cal_res.ok || missing_gyro) {
        SendJson(cfd, kHttpStatusUnprocessableEntity,
                 {{"ok", false},
                  {"stable_key", cam->stable_key},
                  {"error", cal_res.error},
                  {"sample_count", cal_res.sample_count},
                  {"peak_omega_deg_s", cal_res.peak_omega_deg_s},
                  {"r_squared", cal_res.r_squared}});
        return;
      }
      SendJson(cfd, kHttpStatusOk,
               {{"ok", true},
                {"stable_key", cam->stable_key},
                {"solved_latency_offset_ms", cal_res.solved_latency_offset_ms},
                {"delta_latency_ms", cal_res.delta_latency_ms},
                {"r_squared", cal_res.r_squared},
                {"peak_omega_deg_s", cal_res.peak_omega_deg_s},
                {"sample_count", cal_res.sample_count},
                {"applied", applied}});
      return;
    }

    if (method == "POST" && cam_suffix == "/copy-from") {
      try {
        const auto j = nlohmann::json::parse(body);
        const std::string src_key = j.value("source_key", std::string(""));
        auto src = FindCamera(src_key);
        if (!src) {
          SendJson(cfd, kHttpStatusNotFound,
                   {{"error", "Source camera not found: " + src_key}});
          return;
        }
        const bool copy_det = j.value("copy_detector", false);
        const bool copy_stream = j.value("copy_stream", false);
        const bool copy_ctrl = j.value("copy_controls", false);
        const bool copy_cal = j.value("copy_calibration", false);
        const bool confirm_cal = j.value("confirm_calibration_warning", false);

        if (copy_cal && src->stable_key != cam->stable_key && !confirm_cal) {
          SendJson(
              cfd, kHttpStatusBadRequest,
              {{"error",
                "Copying lens calibration between different physical cameras "
                "requires explicit confirmation (confirm_calibration_warning: "
                "true) because each lens/sensor unit has unique intrinsics."},
               {"requires_confirmation", true}});
          return;
        }

        bool locked = false;
        {
          std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
          if (IsMatchLocked()) {
            locked = true;
          } else {
            CameraConfigEntry src_cfg;
            {
              std::lock_guard lk(src->mu);
              src_cfg = src->config;
            }
            {
              std::lock_guard lk(cam->mu);
              if (copy_det) cam->config.detector = src_cfg.detector;
              if (copy_stream) cam->config.stream = src_cfg.stream;
              if (copy_ctrl) cam->config.controls = src_cfg.controls;
              if (copy_cal) cam->config.calibrations = src_cfg.calibrations;
            }
            if (copy_det && cam->runner && cam->runner->pipeline()) {
              cam->runner->pipeline()->UpdateDetectorSettings(src_cfg.detector);
            }
            if (copy_ctrl && cam->runner) {
              cam->runner->WithSource([&](CameraSource* s) {
                if (s) s->SetControls(src_cfg.controls);
              });
              cam->runner->ResetBlurCappedExposure();
            }
            if (copy_cal) {
              SyncCameraCalibrationState(cam.get());
            }
          }
        }
        if (locked) {
          SendMatchLocked(cfd);
          return;
        }
        BumpStateVersion();
        SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/start") {
      try {
        const auto j = body.empty() ? nlohmann::json::object()
                                    : nlohmann::json::parse(body);
        CalibrationSessionOptions opts;
        std::string parse_err;
        if (!ParseCalibrationStartOptions(j, cam->stable_key, &opts,
                                          &parse_err)) {
          SendJson(cfd, kHttpStatusBadRequest, {{"error", parse_err}});
          return;
        }
        bool locked = false;
        {
          std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
          if (IsMatchLocked()) {
            locked = true;
          } else {
            CameraMode mode;
            if (cam->runner) {
              cam->runner->WithSource([&](CameraSource* src) {
                if (src) mode = src->NegotiatedMode();
              });
            }
            std::lock_guard lk(cam->mu);
            opts.width =
                mode.width > 0 ? mode.width : cam->config.requested_mode.width;
            opts.height = mode.height > 0 ? mode.height
                                          : cam->config.requested_mode.height;
            cam->calibration_session.Start(opts);
            cam->demo_cal_step = 0;
            cam->last_cal_capture_seq = 0;
            cam->last_image_cal_preview_ns = 0;
          }
        }
        if (locked) {
          SendMatchLocked(cfd);
          return;
        }
        BumpStateVersion();
        SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/capture") {
      try {
        const auto j = body.empty() ? nlohmann::json::object()
                                    : nlohmann::json::parse(body);
        if (!j.is_object()) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", "Calibration capture body must be a JSON object"}});
          return;
        }
        const int64_t now_ns = NowNs();
        // Parse and validate any manual point payload completely outside
        // match_lock_gate_mu_ and cam->mu so large/malformed payloads never
        // stall camera updates or fail inside a critical section.
        std::optional<CalibrationFrameSample> manual_sample;
        if (j.contains("points")) {
          if (!j["points"].is_array()) {
            SendJson(cfd, kHttpStatusBadRequest,
                     {{"error", "points must be a JSON array"}});
            return;
          }
          if (j["points"].size() > kMaxManualCalibrationPoints) {
            SendJson(cfd, kHttpStatusBadRequest,
                     {{"error",
                       "points exceeds maximum of " +
                           std::to_string(kMaxManualCalibrationPoints) +
                           " entries"}});
            return;
          }
          CalibrationFrameSample sample;
          sample.timestamp_ns = now_ns;
          sample.points.reserve(j["points"].size());
          for (size_t pi = 0; pi < j["points"].size(); ++pi) {
            const auto& pt = j["points"][pi];
            if (!pt.is_object() || !pt.contains("obj_x_m") ||
                !pt.contains("obj_y_m") || !pt.contains("img_u_px") ||
                !pt.contains("img_v_px") || !pt["obj_x_m"].is_number() ||
                !pt["obj_y_m"].is_number() || !pt["img_u_px"].is_number() ||
                !pt["img_v_px"].is_number()) {
              SendJson(cfd, kHttpStatusBadRequest,
                       {{"error",
                         "points[" + std::to_string(pi) +
                             "] must contain numeric obj_x_m, obj_y_m, "
                             "img_u_px, img_v_px"}});
              return;
            }
            const double ox = pt["obj_x_m"].get<double>();
            const double oy = pt["obj_y_m"].get<double>();
            const double iu = pt["img_u_px"].get<double>();
            const double iv = pt["img_v_px"].get<double>();
            if (!std::isfinite(ox) || !std::isfinite(oy) ||
                !std::isfinite(iu) || !std::isfinite(iv)) {
              SendJson(cfd, kHttpStatusBadRequest,
                       {{"error",
                         "points[" + std::to_string(pi) +
                             "] coordinates must be finite"}});
              return;
            }
            sample.points.push_back(CalibrationPoint{ox, oy, iu, iv});
          }
          manual_sample = std::move(sample);
        }
        CalibrationSampleResult sres;
        bool is_synthetic = false;
        bool locked = false;
        int err_status = 0;
        std::string err_msg;
        {
          std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
          if (IsMatchLocked()) {
            locked = true;
          } else {
            if (cam->runner) {
              cam->runner->WithSource([&](CameraSource* src) {
                is_synthetic =
                    (dynamic_cast<SyntheticCameraSource*>(src) != nullptr);
              });
            }
            const auto rstats =
                cam->runner ? cam->runner->GetStats() : CameraRunnerStats{};
            std::shared_ptr<const Frame> img_capture_frame;
            uint64_t img_capture_seq = 0;
            {
              std::lock_guard lk(cam->mu);
              if (!cam->calibration_session.IsActive()) {
                err_status = kHttpStatusBadRequest;
                err_msg = "Calibration session is not active";
              } else if (manual_sample.has_value()) {
                sres = cam->calibration_session.AddFrameSample(*manual_sample);
              } else if (is_synthetic) {
                const auto opts = cam->calibration_session.options();
                const auto cam_model =
                    DefaultCameraModelForSize(opts.width, opts.height);
                auto sample = GenerateDemoCalibrationSample(
                    cam_model, cam->calibration_session, cam->demo_cal_step++,
                    now_ns);
                sres = cam->calibration_session.AddFrameSample(sample);
              } else {
                const auto opts = cam->calibration_session.options();
                const bool is_image_based =
                    cam->calibration_session.IsImageBasedBoard();
                // Live camera: require fresh frame (<= 1.5s), deduplicate
                // sequence number, and verify resolution matches active session.
                if (rstats.frames_processed == 0 &&
                    cam->latest_result.sequence_number == 0) {
                  err_status = kHttpStatusBadRequest;
                  err_msg = "No camera frame processed yet";
                } else if (is_image_based &&
                           (!cam->latest_frame ||
                            !cam->latest_frame->holds_image())) {
                  err_status = kHttpStatusBadRequest;
                  err_msg = "No camera image frame available yet";
                } else if (rstats.last_frame_rx_ns <= 0 ||
                           (now_ns - rstats.last_frame_rx_ns) >
                               kCalibrationMaxFrameAgeNs) {
                  err_status = kHttpStatusBadRequest;
                  err_msg =
                      "Camera frame is stale (> 1.5 s old); ensure camera "
                      "is streaming";
                } else {
                  const uint64_t frame_seq =
                      is_image_based
                          ? ((cam->latest_frame->sequence_number() > 0)
                                 ? cam->latest_frame->sequence_number()
                                 : cam->latest_result.sequence_number)
                          : cam->latest_result.sequence_number;
                  const uint32_t frame_w =
                      is_image_based ? cam->latest_frame->width()
                                     : cam->latest_result.width;
                  const uint32_t frame_h =
                      is_image_based ? cam->latest_frame->height()
                                     : cam->latest_result.height;
                  if (frame_seq > 0 && frame_seq == cam->last_cal_capture_seq) {
                    err_status = kHttpStatusConflict;
                    err_msg =
                        "Frame already captured for calibration; wait for a "
                        "new frame";
                  } else if (frame_w != opts.width || frame_h != opts.height) {
                    err_status = kHttpStatusConflict;
                    err_msg =
                        "Camera frame resolution does not match calibration "
                        "session resolution";
                  } else if (is_image_based) {
                    // Snapshot shared_ptr under `cam->mu` and run image-based
                    // board detection completely outside `cam->mu`.
                    img_capture_frame = cam->latest_frame;
                    img_capture_seq = frame_seq;
                  } else {
                    sres = cam->calibration_session.AddTagDetectionsSample(
                        cam->latest_result.tags, now_ns);
                    if (sres.accepted &&
                        cam->latest_result.sequence_number > 0) {
                      cam->last_cal_capture_seq =
                          cam->latest_result.sequence_number;
                    }
                  }
                }
              }
            }

            if (img_capture_frame) {
              std::vector<uint8_t> gray_scratch;
              uint32_t stride_bytes = 0;
              const auto gray_span = ExtractGray8Span(
                  *img_capture_frame, gray_scratch, &stride_bytes);
              if (gray_span.empty()) {
                err_status = kHttpStatusBadRequest;
                err_msg = "Failed to extract grayscale image from live frame";
              } else {
                sres = cam->calibration_session.AddImageSample(
                    gray_span, img_capture_frame->width(),
                    img_capture_frame->height(), stride_bytes, now_ns);
                if (sres.accepted && img_capture_seq > 0) {
                  std::lock_guard lk(cam->mu);
                  if (cam->calibration_session.IsActive()) {
                    cam->last_cal_capture_seq = img_capture_seq;
                  }
                }
              }
            }
          }
        }
        if (locked) {
          SendMatchLocked(cfd);
          return;
        }
        if (err_status != 0) {
          SendJson(cfd, err_status, {{"error", err_msg}});
          return;
        }
        if (!sres.accepted && !is_synthetic) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", sres.reason.empty()
                                  ? "Calibration sample rejected"
                                  : sres.reason}});
          return;
        }
        BumpStateVersion();
        SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/solve") {
      if (stopping_.load(std::memory_order_acquire)) return;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          gate_lk.unlock();
          SendMatchLocked(cfd);
          return;
        }
      }
      // Run the nonlinear LM + cross-validation solve completely outside
      // `cam->mu` and `match_lock_gate_mu_` so camera frame updates,
      // `/api/state`, VIS2 streaming, and Match Lock activation never stall.
      CalibrationSolveResult solve_res =
          cam->calibration_session.Solve(nullptr);
      if (stopping_.load(std::memory_order_acquire)) return;
      if (!solve_res.success) {
        SendJson(cfd, kHttpStatusBadRequest,
                 {{"error", solve_res.error.empty()
                                ? "Calibration solve failed"
                                : solve_res.error}});
        return;
      }
      bool locked = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else {
          bool applied = false;
          {
            std::lock_guard lk(cam->mu);
            applied = cam->calibration_session.TryApplySolveResult(
                &solve_res, &cam->config);
          }
          if (applied) {
            SyncCameraCalibrationState(cam.get());
          }
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/cancel") {
      bool locked = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else {
          std::lock_guard lk(cam->mu);
          cam->calibration_session.Cancel();
          cam->last_cal_capture_seq = 0;
          cam->last_image_cal_preview_ns = 0;
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk, BuildAppSnapshotJson());
      return;
    }

    if (method == "DELETE" &&
        cam_suffix.rfind("/calibrate/samples/", 0) == 0) {
      const std::string id_str =
          cam_suffix.substr(std::strlen("/calibrate/samples/"));
      uint64_t sample_id = 0;
      if (!ParseUint64Strict(id_str, &sample_id) || sample_id == 0) {
        SendJson(cfd, kHttpStatusNotFound,
                 {{"error", "Calibration sample not found: " + id_str}});
        return;
      }
      bool locked = false;
      bool removed = false;
      nlohmann::json cal_status;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        if (IsMatchLocked()) {
          locked = true;
        } else {
          std::lock_guard lk(cam->mu);
          removed = cam->calibration_session.RemoveSample(sample_id);
          if (removed) {
            cal_status = cam->calibration_session.StatusJson();
          }
        }
      }
      if (locked) {
        SendMatchLocked(cfd);
        return;
      }
      if (!removed) {
        SendJson(cfd, kHttpStatusNotFound,
                 {{"error", "Calibration sample not found: " + id_str}});
        return;
      }
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk,
               {{"ok", true}, {"calibration", std::move(cal_status)}});
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/import") {
      try {
        const auto j = nlohmann::json::parse(body);
        if (!j.is_object()) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", "Calibration import body must be a JSON object"}});
          return;
        }
        std::string fmt = "auto";
        if (j.contains("format")) {
          if (!j["format"].is_string()) {
            SendJson(cfd, kHttpStatusBadRequest,
                     {{"error", "format must be a string"}});
            return;
          }
          fmt = j["format"].get<std::string>();
        }
        if (fmt != "auto" && fmt != "opencv" && fmt != "photonvision") {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error",
                     "Unsupported calibration import format; expected "
                     "'opencv', 'photonvision', or 'auto'"}});
          return;
        }
        const nlohmann::json* payload = &j;
        if (j.contains("data")) {
          if (!j["data"].is_object()) {
            SendJson(cfd, kHttpStatusBadRequest,
                     {{"error", "data must be a JSON object"}});
            return;
          }
          payload = &j["data"];
        }
        CalibrationRecord rec;
        std::string err;
        bool ok = false;
        if (fmt == "opencv") {
          ok = ImportOpenCvCalibrationJson(*payload, &rec, &err);
        } else if (fmt == "photonvision") {
          ok = ImportPhotonVisionCalibrationJson(*payload, &rec, &err);
        } else {
          if (payload->contains("cameraIntrinsics") ||
              payload->contains("distCoeffs") ||
              payload->contains("resolution") ||
              payload->contains("lensModel")) {
            ok = ImportPhotonVisionCalibrationJson(*payload, &rec, &err);
          } else if (payload->contains("camera_matrix") ||
                     payload->contains("dist_coeffs") ||
                     payload->contains("image_width")) {
            ok = ImportOpenCvCalibrationJson(*payload, &rec, &err);
          } else {
            ok = ImportOpenCvCalibrationJson(*payload, &rec, &err);
            if (!ok) {
              std::string pv_err;
              if (ImportPhotonVisionCalibrationJson(*payload, &rec, &pv_err)) {
                ok = true;
              } else if (!pv_err.empty()) {
                err = err + "; " + pv_err;
              }
            }
          }
        }
        if (!ok) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error", err.empty() ? "Invalid calibration JSON" : err}});
          return;
        }
        if (IsPoorCalibrationQuality(rec)) {
          SendJson(cfd, kHttpStatusBadRequest,
                   {{"error",
                     "Imported calibration quality is Poor; refusing to apply "
                     "poor calibration"}});
          return;
        }
        const std::string res_key = CameraConfigEntry::ResolutionKey(
            static_cast<uint32_t>(rec.camera_model.width),
            static_cast<uint32_t>(rec.camera_model.height));
        bool locked = false;
        bool saved = false;
        std::string save_err;
        {
          std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
          if (IsMatchLocked()) {
            locked = true;
          } else {
            bool had_prev_cal = false;
            CalibrationRecord prev_cal;
            {
              std::lock_guard lk(cam->mu);
              if (auto it = cam->config.calibrations.find(res_key);
                  it != cam->config.calibrations.end()) {
                had_prev_cal = true;
                prev_cal = it->second;
              }
              cam->config.calibrations[res_key] = rec;
            }
            SyncCameraCalibrationState(cam.get());
            bool was_locked = false;
            saved = SaveConfig(&save_err, /*check_match_lock=*/true,
                               &was_locked);
            if (was_locked) locked = true;
            if (!saved) {
              // Roll back in-memory calibration and live pipeline state so
              // failed persistence never diverges memory from disk.
              {
                std::lock_guard lk(cam->mu);
                if (had_prev_cal) {
                  cam->config.calibrations[res_key] = std::move(prev_cal);
                } else {
                  cam->config.calibrations.erase(res_key);
                }
              }
              SyncCameraCalibrationState(cam.get());
            }
          }
        }
        if (locked) {
          SendMatchLocked(cfd);
          return;
        }
        if (!saved) {
          SendJson(cfd, kHttpStatusInternalError,
                   {{"error",
                     save_err.empty() ? "Failed to save config" : save_err}});
          return;
        }
        BumpStateVersion();
        nlohmann::json resp = {
            {"ok", true},
            {"resolution", res_key},
            {"calibration_record", rec.ToJson()},
        };
        if (rec.quality_label == "Unknown") {
          resp["quality_warning"] =
              "Imported calibration has unknown RMS reprojection error; verify "
              "accuracy before competition";
        }
        SendJson(cfd, kHttpStatusOk, std::move(resp));
      } catch (const std::exception& e) {
        SendJson(cfd, kHttpStatusBadRequest, {{"error", e.what()}});
      }
      return;
    }
  }

  // ---- Recordings ----
  // ---- Crash-Safe FMS Match Video Recorder Endpoints ----
  if (path == "/api/matches" || path.rfind("/api/matches/", 0) == 0) {
    MatchRouteContext mctx;
    mctx.client_fd = cfd;
    mctx.method = method;
    mctx.path = path;
    mctx.body = body;
    const std::string range_hdr = ExtractHeader(hdr_block, "Range");
    mctx.range_header = range_hdr;
    mctx.stopping = &stopping_;
    mctx.recorder = match_recorder_;
    mctx.now_ns = [this]() { return NowNs(); };
    mctx.is_match_locked = [this]() { return IsMatchLocked(); };
    mctx.run_under_match_lock_gate =
        [this](const std::function<void()>& action) -> bool {
      std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
      if (IsMatchLocked()) return false;
      if (action) action();
      return true;
    };
    mctx.apply_config_patch =
        [this](const nlohmann::json& patch, int* http_status_out,
               std::string* error_out, nlohmann::json* snapshot_out) -> bool {
      vision::MatchRecordingSettings next_cfg;
      {
        std::lock_guard lock(config_mu_);
        next_cfg = match_recording_settings_;
      }
      if (!vision::MatchRecordingSettingsFromJson(patch, &next_cfg, error_out)) {
        if (http_status_out) *http_status_out = kHttpStatusBadRequest;
        return false;
      }
      bool locked = false;
      {
        std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
        std::lock_guard lock(config_mu_);
        if (match_lock_) {
          locked = true;
        } else {
          match_recording_settings_ = next_cfg;
        }
      }
      if (locked) {
        if (http_status_out) *http_status_out = kHttpStatusLocked;
        return false;
      }
      if (match_recorder_) {
        (void)match_recorder_->UpdateConfig(next_cfg);
      }
      BumpStateVersion();
      if (snapshot_out) *snapshot_out = BuildAppSnapshotJson();
      return true;
    };
    mctx.bump_state_version = [this]() { BumpStateVersion(); };
    mctx.send_json = [this, cfd](int status, const nlohmann::json& j) {
      SendJson(cfd, status, j);
    };
    mctx.send_match_locked = [this, cfd]() { SendMatchLocked(cfd); };
    if (HandleMatchHttpRoute(mctx)) {
      return;
    }
  }

  if (method == "GET" && path == "/api/recordings") {
    auto entries = LoadRecordedFrames(config_.record_dir);
    nlohmann::json arr = nlohmann::json::array();
    for (const auto& e : entries) {
      arr.push_back({
          {"id", e.id},
          {"image_url", "/api/recordings/" + e.image_path.filename().string()},
          {"metadata", e.metadata},
      });
    }
    SendJson(cfd, kHttpStatusOk, arr);
    return;
  }

  if (method == "DELETE" && path.rfind("/api/recordings/", 0) == 0) {
    const std::string fname =
        UrlDecodePath(path.substr(std::strlen("/api/recordings/")));
    bool locked = false;
    bool deleted = false;
    uint64_t frames_written = 0;
    uint64_t bytes_written = 0;
    {
      std::shared_lock<std::shared_mutex> gate_lk(match_lock_gate_mu_);
      if (IsMatchLocked()) {
        locked = true;
      } else {
        deleted = recorder_ && recorder_->DeleteRecording(fname);
        if (deleted && recorder_) {
          frames_written = recorder_->frames_written();
          bytes_written = recorder_->bytes_written();
        }
      }
    }
    if (locked) {
      SendMatchLocked(cfd);
      return;
    }
    if (!deleted) {
      SendJson(cfd, kHttpStatusNotFound, {{"error", "recording not found"}});
    } else {
      BumpStateVersion();
      SendJson(cfd, kHttpStatusOk,
               {{"deleted", true},
                {"frames_written", frames_written},
                {"bytes_written", bytes_written}});
    }
    return;
  }

  if (method == "GET" && path.rfind("/api/recordings/", 0) == 0) {
    const std::string fname =
        UrlDecodePath(path.substr(std::strlen("/api/recordings/")));
    const std::string lower_ext =
        ToLowerAscii(std::filesystem::path(fname).extension().string());
    const bool allowed_ext =
        (lower_ext == ".bmp" || lower_ext == ".png" || lower_ext == ".json");
    if (allowed_ext && !fname.empty() && fname.front() != '.' &&
        fname.find("..") == std::string::npos &&
        fname.find('/') == std::string::npos &&
        fname.find('\\') == std::string::npos &&
        fname.find('\0') == std::string::npos) {
      const auto fpath = config_.record_dir / fname;
      if (IsPathInsideDir(fpath, config_.record_dir) &&
          StreamRegularFileHttp(cfd, fpath, MimeTypeForPath(fpath),
                                kMaxRecordingServeBytes,
                                /*allow_empty=*/true, &stopping_)) {
        return;
      }
    }
    SendJson(cfd, kHttpStatusNotFound, {{"error", "recording not found"}});
    return;
  }

  // Never fall back to index.html for unmatched /api routes.
  if (path.rfind("/api/", 0) == 0 || path == "/api") {
    SendJson(cfd, kHttpStatusNotFound, {{"error", "not found"}, {"path", path}});
    return;
  }

  // ---- Static Web UI from web_dir (canonical component containment) ----
  if (method == "GET") {
    const bool is_root = (path == "/" || path.empty());
    // Reject protocol-relative / leading double-slash paths like //etc/passwd
    if (!is_root && (path.size() < 2 || path[0] != '/' || path[1] == '/')) {
      SendJson(cfd, kHttpStatusNotFound,
               {{"error", "not found"}, {"path", path}});
      return;
    }

    const std::string rel_str =
        is_root ? std::string("index.html") : UrlDecodePath(path.substr(1));
    if (rel_str.empty() || rel_str[0] == '/' ||
        rel_str.find('\\') != std::string::npos ||
        rel_str.find('\0') != std::string::npos) {
      SendJson(cfd, kHttpStatusNotFound,
               {{"error", "not found"}, {"path", path}});
      return;
    }

    const std::filesystem::path rel_path(rel_str);
    bool has_dotdot = rel_path.is_absolute();
    for (const auto& comp : rel_path) {
      if (comp == "..") {
        has_dotdot = true;
        break;
      }
    }
    if (has_dotdot) {
      SendJson(cfd, kHttpStatusNotFound,
               {{"error", "not found"}, {"path", path}});
      return;
    }

    std::error_code ec;
    const auto web_root = std::filesystem::weakly_canonical(config_.web_dir, ec);
    if (!ec && !web_root.empty()) {
      auto target = web_root / rel_path;
      const bool target_exists = std::filesystem::exists(target, ec);
      if (target_exists && !IsPathInsideDir(target, web_root)) {
        // Symlink escape or outside web_dir
        SendJson(cfd, kHttpStatusNotFound,
                 {{"error", "not found"}, {"path", path}});
        return;
      }
      if (!std::filesystem::is_regular_file(target, ec)) {
        target = web_root / "index.html";
      }
      if (IsPathInsideDir(target, web_root) &&
          std::filesystem::is_regular_file(target, ec)) {
        std::ifstream in(target, std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
        SendHttpResponse(cfd, kHttpStatusOk, MimeTypeForPath(target),
                         bytes.data(), bytes.size());
        return;
      }
    }
  }

  SendJson(cfd, kHttpStatusNotFound, {{"error", "not found"}, {"path", path}});
}

}  // namespace vision::server
