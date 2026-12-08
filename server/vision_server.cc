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
#include <unistd.h>
#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

#include "adapters/networktables/nt4_wire.hpp"
#include "core/pipeline_stage.hpp"
#include "core/sha256.hpp"
#include "core/time.hpp"

namespace vision::server {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr int64_t kIdentifyPulseDurationNs = 5'000'000'000LL;
constexpr double kStaleFrameThresholdMs = 500.0;
constexpr double kThumbnailFps = 2.5;
constexpr uint32_t kThumbnailMaxWidth = 320;
constexpr int kMaxConcurrentHttpWorkers = 32;
constexpr size_t kMaxPendingHttpConns = 96;
constexpr size_t kMaxWsClients = 32;
constexpr size_t kMaxHttpHeaderBytes = 65536;
constexpr size_t kMaxHttpBodyBytes = 2u * 1024u * 1024u;
constexpr int64_t kWsHeartbeatIntervalNs = 500'000'000LL;
constexpr int64_t kWsSendStallTimeoutNs = 1'500'000'000LL;
constexpr int64_t kCalibrationMaxFrameAgeNs = 1'500'000'000LL;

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
  std::vector<char> buf(4096);
  for (int attempt = 0; attempt < 4; ++attempt) {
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
  if (p.empty() || p.size() > 5) return false;
  uint32_t v = 0;
  for (unsigned char c : p) {
    if (c < '0' || c > '9') return false;
    v = v * 10u + static_cast<uint32_t>(c - '0');
  }
  return v >= 1u && v <= 65535u;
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
      std::memcpy(&mapped, host_v6->s6_addr + 12, 4);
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
      std::memcpy(&mapped, sin6->sin6_addr.s6_addr + 12, 4);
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
  const std::filesystem::path tmp_path =
      path.string() + ".tmp." + std::to_string(::getpid());
  const int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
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
    case 200:
      return "OK";
    case 204:
      return "No Content";
    case 400:
      return "Bad Request";
    case 403:
      return "Forbidden";
    case 404:
      return "Not Found";
    case 409:
      return "Conflict";
    case 423:
      return "Locked";
    case 500:
      return "Internal Server Error";
    case 503:
      return "Service Unavailable";
    default:
      return "Error";
  }
}

bool SendAllFd(int fd, const uint8_t* data, size_t len, int timeout_ms = 5000,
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
      const int pr = ::poll(&pfd, 1, 25);
      if (stop && stop->load(std::memory_order_acquire)) return false;
      if (pr < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return false;
      }
      waited_ms += 25;
      continue;
    }
    return false;
  }
  return true;
}

void SendHttpResponse(int fd, int status, const std::string& content_type,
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
  if (!SendAllFd(fd, reinterpret_cast<const uint8_t*>(h.data()), h.size(), 5000,
                 stop)) {
    return;
  }
  if (body && body_len > 0) SendAllFd(fd, body, body_len, 5000, stop);
}

void SendJson(int fd, int status, const nlohmann::json& j,
              const std::string& extra_headers = "") {
  const std::string s =
      j.dump(-1, ' ', false, nlohmann::json::error_handler_t::replace);
  SendHttpResponse(fd, status, "application/json; charset=utf-8",
                   reinterpret_cast<const uint8_t*>(s.data()), s.size(),
                   extra_headers);
}

void SendMatchLocked(int fd) {
  SendJson(fd, 423,
           {{"error",
             "Match Lock is active. Unlock Match Lock before changing camera, "
             "calibration, field layout, recording, or NetworkTables settings."},
            {"match_lock", true}});
}

std::string MimeTypeForPath(const std::filesystem::path& p) {
  const auto ext = p.extension().string();
  if (ext == ".html") return "text/html; charset=utf-8";
  if (ext == ".js" || ext == ".mjs") return "application/javascript; charset=utf-8";
  if (ext == ".css") return "text/css; charset=utf-8";
  if (ext == ".svg") return "image/svg+xml";
  if (ext == ".json") return "application/json; charset=utf-8";
  if (ext == ".png") return "image/png";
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

gpu_apriltags::DistortionModel DistortionModelFromString(std::string_view s) {
  if (s == "pinhole" || s == "none") return gpu_apriltags::DistortionModel::None;
  if (s == "kannala_brandt" || s == "fisheye") {
    return gpu_apriltags::DistortionModel::KannalaBrandt;
  }
  return gpu_apriltags::DistortionModel::BrownConrady;
}

gpu_apriltags::CameraModel DefaultCameraModelForSize(uint32_t w, uint32_t h) {
  const double scale = static_cast<double>(w) / 1280.0;
  return gpu_apriltags::CameraModel::make_brown_conrady(
      820.0 * scale, 820.0 * scale, static_cast<double>(w) * 0.5,
      static_cast<double>(h) * 0.5, static_cast<int>(w), static_cast<int>(h),
      -0.06, 0.015, 0.0, 0.0);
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
      {"quality_label", rec.quality_label == "Uncalibrated" ? "Poor"
                                                            : rec.quality_label},
      {"timestamp_iso", rec.timestamp_iso},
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
      {"roll_deg", ext.roll_rad * kRadToDeg},
      {"pitch_deg", ext.pitch_rad * kRadToDeg},
      {"yaw_deg", ext.yaw_rad * kRadToDeg},
  };
}

nlohmann::json CalibrationSessionForFrontend(const CalibrationSession& sess) {
  const auto& grid = sess.coverage_grid();
  nlohmann::json flat_grid = nlohmann::json::array();
  for (int r = 0; r < 3; ++r) {
    for (int c = 0; c < 3; ++c) {
      flat_grid.push_back(grid[static_cast<size_t>(r)][static_cast<size_t>(c)]);
    }
  }
  const auto& opts = sess.options();
  const auto& bspec = sess.board_spec();
  const std::string res_key =
      (opts.width > 0 && opts.height > 0)
          ? CameraConfigEntry::ResolutionKey(opts.width, opts.height)
          : "";

  nlohmann::json last_err = nullptr;
  nlohmann::json last_qual = nullptr;
  nlohmann::json err_str = nullptr;
  nlohmann::json per_view_errors = nlohmann::json::array();
  bool has_per_view = false;
  if (sess.last_result().has_value()) {
    const auto& lr = *sess.last_result();
    if (lr.success) {
      last_err = lr.record.reproj_error_px;
      last_qual = lr.record.quality_label;
      if (!lr.per_view_reproj_error_px.empty()) {
        per_view_errors = lr.per_view_reproj_error_px;
        has_per_view = true;
      }
    } else if (!lr.error.empty()) {
      err_str = lr.error;
    }
  }

  nlohmann::json out = {
      {"active", sess.IsActive()},
      {"resolution_key", res_key},
      {"samples_captured", sess.sample_count()},
      {"min_samples", opts.min_samples},
      {"coverage_grid", std::move(flat_grid)},
      {"scale_buckets",
       {{"near", sess.scale_near_count()},
        {"mid", sess.scale_mid_count()},
        {"far", sess.scale_far_count()}}},
      {"skew_diversity_ok", sess.skewed_count() >= opts.min_skewed_samples},
      {"ready_to_solve", sess.ready_to_solve()},
      {"guidance", sess.guidance()},
      {"last_reproj_error_px", last_err},
      {"last_quality_label", last_qual},
      {"error", err_str},
      {"board_spec",
       {
           {"board_type", bspec.board_type},
           {"cols", bspec.cols},
           {"rows", bspec.rows},
           {"tag_size_m", bspec.tag_size_m},
           {"tag_spacing_ratio", bspec.tag_spacing_ratio},
           {"first_tag_id", bspec.first_tag_id},
       }},
      {"distortion_model", DistortionModelToString(opts.distortion_model)},
      {"samples", sess.StatusJson().value("samples", nlohmann::json::array())},
      {"live_board_detected", sess.live_board_detected()},
      {"live_matched_tags", sess.live_matched_tags()},
      {"live_matched_corners", sess.live_matched_corners()},
  };
  if (has_per_view) {
    out["per_view_errors_px"] = std::move(per_view_errors);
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
  CalibrationFrameSample sample;
  sample.timestamp_ns = now_ns;

  int target_r = static_cast<int>((step / 3u) % 3u);
  int target_c = static_cast<int>(step % 3u);
  const auto& grid = session.coverage_grid();
  bool found_empty = false;
  for (int r = 0; r < 3 && !found_empty; ++r) {
    for (int c = 0; c < 3 && !found_empty; ++c) {
      if (grid[static_cast<size_t>(r)][static_cast<size_t>(c)] == 0) {
        target_r = r;
        target_c = c;
        found_empty = true;
      }
    }
  }

  double z_m = 1.45;
  if (session.scale_near_count() < 3 && (step % 3 == 0)) {
    z_m = 0.85;
  } else if (session.scale_far_count() < 3 && (step % 3 == 2)) {
    z_m = 2.15;
  } else {
    static constexpr double kDepths[3] = {0.90, 1.40, 2.05};
    z_m = kDepths[step % 3];
  }

  const double u_frac = (target_c == 0) ? 0.24 : (target_c == 1 ? 0.50 : 0.76);
  const double v_frac = (target_r == 0) ? 0.25 : (target_r == 1 ? 0.50 : 0.75);
  const double cx_target = (u_frac * cam.width - cam.cx) * z_m / cam.fx;
  const double cy_target = (v_frac * cam.height - cam.cy) * z_m / cam.fy;

  const double tilt_x =
      ((step % 2 == 0) ? 1.0 : -1.0) * (0.34 + 0.08 * (step % 3));
  const double tilt_y =
      ((step % 3 == 1) ? -1.0 : 1.0) * (0.30 + 0.07 * ((step + 1) % 3));
  const double tilt_z = 0.12 * std::sin(static_cast<double>(step) * 1.1);

  const double cx = std::cos(tilt_x), sx = std::sin(tilt_x);
  const double cy = std::cos(tilt_y), sy = std::sin(tilt_y);
  const double cz = std::cos(tilt_z), sz = std::sin(tilt_z);
  const double r00 = cz * cy;
  const double r01 = cz * sy * sx - sz * cx;
  const double r10 = sz * cy;
  const double r11 = sz * sy * sx + cz * cx;
  const double r20 = -sy;
  const double r21 = cy * sx;

  constexpr int kCols = 5;
  constexpr int kRows = 4;
  constexpr double kStepM = 0.11;
  uint32_t rng = 0x9E3779B9u ^ (step * 2654435761u);
  auto next_noise_px = [&]() -> double {
    rng = rng * 1664525u + 1013904223u;
    const double u01 = static_cast<double>((rng >> 8) & 0xFFFFu) / 65535.0;
    return (u01 - 0.5) * 0.22;
  };

  for (int r = 0; r < kRows; ++r) {
    for (int c = 0; c < kCols; ++c) {
      const double ox = (c - (kCols - 1) * 0.5) * kStepM;
      const double oy = (r - (kRows - 1) * 0.5) * kStepM;
      const double X = r00 * ox + r01 * oy + cx_target;
      const double Y = r10 * ox + r11 * oy + cy_target;
      const double Z = r20 * ox + r21 * oy + z_m;
      if (Z <= 0.15) continue;
      const auto proj = cam.project({X, Y, Z});
      if (!proj.valid) continue;
      const double u = proj.u + next_noise_px();
      const double v = proj.v + next_noise_px();
      if (u >= 8.0 && u < cam.width - 8.0 && v >= 8.0 && v < cam.height - 8.0) {
        sample.points.push_back(CalibrationPoint{ox, oy, u, v});
      }
    }
  }
  return sample;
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
  return s;
}

std::string FindBundled2026LayoutPath() {
  std::vector<std::filesystem::path> candidates = {
      "core/data/2026-rebuilt-welded.json",
      "../core/data/2026-rebuilt-welded.json",
  };
  if (const char* bwd = std::getenv("BUILD_WORKING_DIRECTORY"); bwd && *bwd) {
    candidates.emplace_back(std::filesystem::path(bwd) / "core" / "data" /
                            "2026-rebuilt-welded.json");
  }
  if (const char* bws = std::getenv("BUILD_WORKSPACE_DIRECTORY"); bws && *bws) {
    candidates.emplace_back(std::filesystem::path(bws) / "core" / "data" /
                            "2026-rebuilt-welded.json");
  }
  if (const char* srcdir = std::getenv("TEST_SRCDIR")) {
    candidates.emplace_back(std::filesystem::path(srcdir) / "_main" / "core" /
                            "data" / "2026-rebuilt-welded.json");
    candidates.emplace_back(std::filesystem::path(srcdir) / "core" / "data" /
                            "2026-rebuilt-welded.json");
  }
  if (const char* runfiles = std::getenv("RUNFILES_DIR")) {
    candidates.emplace_back(std::filesystem::path(runfiles) / "_main" / "core" /
                            "data" / "2026-rebuilt-welded.json");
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
    decoded_key_out = UrlDecode(rest);
    suffix_out.clear();
    return !decoded_key_out.empty();
  }
  if (slash == 0) return false;
  decoded_key_out = UrlDecode(rest.substr(0, slash));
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
        params[UrlDecode(pair)] = "";
      } else {
        params[UrlDecode(pair.substr(0, eq))] = UrlDecode(pair.substr(eq + 1));
      }
    }
    if (amp == std::string_view::npos) break;
    pos = amp + 1;
  }
  return params;
}

bool ParsePositiveUint32Strict(std::string_view s, uint32_t* out) {
  if (s.empty() || !out) return false;
  uint64_t val = 0;
  for (char c : s) {
    if (c < '0' || c > '9') return false;
    val = val * 10ULL + static_cast<uint64_t>(c - '0');
    if (val > 16384ULL) return false;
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
  std::array<uint8_t, 65536> buf{};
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
  const std::string_view val = req_headers.substr(val_start, val_end - val_start);
  if (val.find('\r') != std::string_view::npos ||
      val.find('\n') != std::string_view::npos) {
    return "";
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
        std::memcpy(&mapped, host_v6.s6_addr + 12, 4);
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

  char hn_buf[256]{};
  if (::gethostname(hn_buf, sizeof(hn_buf) - 1) == 0) {
    std::string hn = ToLowerAscii(hn_buf);
    while (!hn.empty() && hn.back() == '.') hn.pop_back();
    if (!hn.empty()) {
      if (host == hn) return true;
      if (hn.size() < 6 || hn.compare(hn.size() - 6, 6, ".local") != 0) {
        if (host == hn + ".local") return true;
      }
      const size_t dot = hn.find('.');
      if (dot != std::string::npos && dot > 0) {
        const std::string short_hn = hn.substr(0, dot);
        if (host == short_hn || host == short_hn + ".local") return true;
      }
    }
  }
  return false;
}

bool IsSameOrigin(std::string_view origin, std::string_view host_header) {
  if (origin.empty()) return true;
  if (origin == "null") return false;
  size_t scheme_end = std::string_view::npos;
  if (origin.rfind("http://", 0) == 0) {
    scheme_end = 7;
  } else if (origin.rfind("https://", 0) == 0) {
    scheme_end = 8;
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
    return (addr >> 24) == 0x7Fu;  // 127.0.0.0/8
  }
  if (ss.ss_family == AF_INET6) {
    const auto* sin6 = reinterpret_cast<const sockaddr_in6*>(&ss);
    if (IN6_IS_ADDR_LOOPBACK(&sin6->sin6_addr)) return true;
    if (IN6_IS_ADDR_V4MAPPED(&sin6->sin6_addr)) {
      in_addr mapped{};
      std::memcpy(&mapped, sin6->sin6_addr.s6_addr + 12, 4);
      const uint32_t addr = ntohl(mapped.s_addr);
      return (addr >> 24) == 0x7Fu;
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
    if (http_status_out) *http_status_out = 200;
    if (error_out) error_out->clear();
    return true;
  }
  if (configured_token.empty()) {
    if (http_status_out) *http_status_out = 403;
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
    if (http_status_out) *http_status_out = 403;
    if (error_out) *error_out = "unlock_token_required";
    return false;
  }
  if (!ConstantTimeEquals(provided, configured_token)) {
    if (http_status_out) *http_status_out = 403;
    if (error_out) *error_out = "invalid_unlock_token";
    return false;
  }
  if (http_status_out) *http_status_out = 200;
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
      worker_deps_(std::make_shared<WorkerDeps>()) {
  worker_deps_->demo_objects_enabled.store(config_.demo_objects_enabled,
                                           std::memory_order_relaxed);
  worker_deps_->clock_fn = config_.clock_fn;
  config_.web_dir = ResolveInputPath(config_.web_dir, "index.html");
  if (!config_.replay_dir.empty()) {
    config_.replay_dir = ResolveInputPath(config_.replay_dir);
  }
  config_.record_dir = config_.record_dir.empty()
                           ? DefaultRecordDir()
                           : ResolveOutputPath(config_.record_dir);
  config_path_ = config_.config_path.empty()
                     ? DefaultConfigPath()
                     : ResolveOutputPath(config_.config_path);
  if (!config_.unlock_token_file.empty()) {
    config_.unlock_token_file = ResolveInputPath(config_.unlock_token_file);
  }
  if (config_.binary_sha256.empty()) {
    config_.binary_sha256 = ComputeRunningExecutableSha256();
  }
}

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
                                         std::string* error) const {
  if (!out) return false;
  if (preset == "demo-arena" || preset == "demo") {
    *out = MakeDefaultDemoFieldLayout(0.1651);
    if (resolved_path) *resolved_path = "demo-arena";
    return true;
  }
  if (preset == "2026-rebuilt-welded" ||
      preset == "2026-rebuilt-welded.json") {
    const std::string p = FindBundled2026LayoutPath();
    if (!p.empty() && LoadFieldLayoutFromFile(p, 0.1651, out, error)) {
      if (resolved_path) *resolved_path = p;
      return true;
    }
    if (error && error->empty()) {
      *error = "2026-rebuilt-welded.json not found on disk";
    }
    return false;
  }
  const auto resolved = ResolveInputPath(std::filesystem::path(preset));
  if (LoadFieldLayoutFromFile(resolved.string(), 0.1651, out, error)) {
    if (resolved_path) *resolved_path = resolved.string();
    return true;
  }
  return false;
}

std::shared_ptr<vision::CameraRunner> VisionServer::CreateCameraRunnerForSlot(
    const std::shared_ptr<CameraSlot>& slot,
    PipelineConfig pcfg,
    std::unique_ptr<CameraSource> initial_source,
    bool enabled) {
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
  rcfg.initial_source = std::move(initial_source);
  rcfg.clock_fn = config_.clock_fn;
  rcfg.recorder = replay_mode ? nullptr : recorder_;
  rcfg.auto_record =
      !replay_mode && worker_deps_ &&
      worker_deps_->auto_record.load(std::memory_order_relaxed);
  rcfg.enabled = enabled;
  rcfg.manage_source_reconnect = false;
  rcfg.stop_timeout_ms =
      std::clamp(config_.camera_stop_timeout_ms, 20, 60000);
  rcfg.imu_lookup = [deps = worker_deps_](int64_t effective_capture_ns)
      -> std::optional<gpu_apriltags::ImuPrior> {
    std::shared_ptr<nt4::NetworkTablesAdapter> nt4;
    {
      std::lock_guard dlk(deps->mu);
      if (deps->alive) nt4 = deps->nt4;
    }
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
        if (cam->runner) {
          cam->runner->WithSource([&](CameraSource* src) {
            if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
              truth = syn->LatestGroundTruthPose();
            }
          });
        }

        FrameResult res = update.result;
        CameraTelemetry tel;
        bool ext_ok = true;
        {
          std::lock_guard lk(cam->mu);
          res.camera_name = cam->config.name;
          res.calibrated_for_resolution = cam->calibrated_for_resolution;
          if (!cam->calibrated_for_resolution) {
            res.pose.valid = false;
            res.pose_trust = "uncalibrated";
          }
          ext_ok = cam->config.HasValidExtrinsics();
          if (!ext_ok) {
            res.pose.valid = false;
            res.pose_trust = "invalid";
            res.error_message = "invalid_extrinsics";
          }

          if (cam->calibration_session.IsActive()) {
            cam->calibration_session.UpdateLivePreview(res.tags);
          }

          uint32_t valid_tags = 0;
          for (const auto& t : res.tags) {
            if (t.valid) ++valid_tags;
          }

          const bool src_healthy =
              (update.fault == CameraFault::kNone) && update.source_connected;
          tel.camera_id = cam->camera_id;
          tel.camera_name = cam->config.name;
          tel.healthy = res.success && src_healthy && ext_ok;
          tel.frames_captured = update.frames_captured;
          tel.frames_processed = update.frames_processed;
          tel.frames_dropped = update.dropped_frames;
          tel.fps = update.actual_fps > 0.0 ? update.actual_fps
                                            : update.negotiated_fps;
          tel.latency_ms = res.process_time_us / 1000.0;
          tel.visible_tag_count = valid_tags;
          tel.controls_applied = update.controls_applied;

          cam->latest_result = res;
          if (cam->recent_results.size() >= 16) {
            cam->recent_results.pop_front();
          }
          cam->recent_results.push_back(res);
          cam->latest_telemetry = tel;
          cam->latest_truth = truth;
          if (update.frame && update.frame->holds_image()) {
            cam->latest_frame = update.frame;
          }
        }

        std::shared_ptr<nt4::NetworkTablesAdapter> pub_nt4;
        if (deps) {
          std::lock_guard dlk(deps->mu);
          if (deps->alive) pub_nt4 = deps->nt4;
        }
        if (pub_nt4) {
          pub_nt4->PublishFrame(res, tel);
        }
      });
  return runner;
}

void VisionServer::AttachLiveSource(const std::shared_ptr<CameraSlot>& slot,
                                    const CaptureDevice& dev) {
  if (stopping_.load(std::memory_order_acquire) || !slot || !slot->runner) {
    return;
  }
  CameraSourceConfig scfg;
  bool should_start = true;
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
    scfg.format = slot->config.requested_mode.format;
    scfg.controls = slot->config.controls;
    should_start = slot->config.enabled;
  }

  auto new_src = config_.camera_source_factory
                     ? config_.camera_source_factory(scfg)
                     : CreatePlatformCameraSource(scfg);
  if (stopping_.load(std::memory_order_acquire)) {
    if (new_src) new_src->Stop();
    return;
  }

  slot->runner->SetEnabled(should_start);
  slot->runner->AttachSource(std::move(new_src),
                             /*start_if_enabled=*/should_start);
  if (!slot->runner->IsRunning() && !stopping_.load(std::memory_order_acquire)) {
    slot->runner->Start();
  }

  {
    std::lock_guard lk(slot->mu);
    slot->persisted_offline = false;
    slot->last_reopen_ns = NowNs();
  }
  SyncCameraCalibrationState(slot.get());
}

bool VisionServer::Start() {
  if (running_.exchange(true)) return true;
  stopping_.store(false, std::memory_order_release);
  start_time_ns_ = NowNs();
  {
    std::lock_guard lock(config_mu_);
    config_corrupt_dirty_ = false;
    config_load_error_.clear();
    config_warnings_.clear();
    layout_load_error_.clear();
    unlock_token_.clear();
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
          layout_loaded = LoadFieldLayoutFromFile(custom_p.string(), 0.1651,
                                                  &layout_, &err);
          if (layout_loaded) layout_path_ = custom_p.string();
        }
      } else {
        layout_loaded =
            LoadPresetFieldLayout(layout_source, &layout_, &layout_path_, &err);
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
        layout_ = MakeDefaultDemoFieldLayout(0.1651);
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
      layout_ = MakeDefaultDemoFieldLayout(0.1651);
      layout_path_ = "demo-arena";
    } else {
      layout_ = FieldLayout{};
      layout_path_.clear();
    }
    std::lock_guard lock(config_mu_);
    layout_load_error_ = std::string("Field layout error: ") + e.what();
  }

  if (persisted) {
    match_lock_ = persisted->match_lock;
    disagreement_threshold_m_ = persisted->disagreement_threshold_m;
    disagreement_threshold_deg_ = persisted->disagreement_threshold_deg;
  }

  // 3. Recorder + NT4 adapter (CLI flags override persisted NT4 settings)
  recorder_ = std::make_shared<FrameRecorder>(
      FrameRecorder::Options{.output_dir = config_.record_dir});

  nt4::NetworkTablesConfig nt_cfg = config_.nt4_config;
  if (persisted) {
    nt_cfg = Nt4ConfigFromSettings(persisted->nt4);
    nt_cfg.gyro_rotation2d_topic = config_.nt4_config.gyro_rotation2d_topic;
    if (!config_.nt4_config.enabled || config_.nt4_enabled_override) {
      nt_cfg.enabled = config_.nt4_config.enabled;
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
  if (replay_mode && !config_.replay_publish_nt) {
    // Replay must never publish recorded poses to a live robot NT4 server
    // unless explicitly opted in with --replay-publish-nt.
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
    worker_deps_->nt4 = nt4_adapter_;
    worker_deps_->recorder = replay_mode ? nullptr : recorder_;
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
      ccfg.stream = StreamSettings{
          .max_fps = 15.0, .scale = 0.5, .quality = 72, .enabled = true};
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
    const int cam_count = std::clamp(config_.demo_camera_count, 1, 4);
    auto rig_opts = MakeDemoRigOptions(layout_, config_.width, config_.height,
                                       config_.fps, cam_count, demo_epoch_ns);

    for (size_t i = 0; i < rig_opts.size(); ++i) {
      auto& sopts = rig_opts[i];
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
      ccfg.controls.exposure_ms = 4.0;
      ccfg.controls.auto_gain = false;
      ccfg.controls.gain = 2.0;
      ccfg.detector = DetectorSettings{};
      ccfg.detector.min_decision_margin = 18.0;
      ccfg.stream = StreamSettings{
          .max_fps = 15.0, .scale = 0.5, .quality = 72, .enabled = true};
      ccfg.extrinsics = sopts.extrinsics;

      const auto res_key = CameraConfigEntry::ResolutionKey(
          ccfg.requested_mode.width, ccfg.requested_mode.height);
      CalibrationRecord cal_rec;
      cal_rec.camera_model = sopts.camera_model;
      cal_rec.reproj_error_px = 0.21 + 0.03 * static_cast<double>(i);
      cal_rec.quality_label =
          QualityLabelFromReprojError(cal_rec.reproj_error_px);
      cal_rec.timestamp_iso = CurrentUtcIso8601();
      cal_rec.sample_count = 16;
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
      pcfg.latency_offset_ms = ccfg.latency_offset_ms;

      auto syn = std::make_unique<SyntheticCameraSource>(sopts);
      slot->runner = CreateCameraRunnerForSlot(
          slot, std::move(pcfg), std::move(syn), slot->config.enabled);

      if (i == 0 && slot->runner && slot->runner->pipeline()) {
        slot->runner->pipeline()->AddCustomDetector(
            "demo_game_piece",
            [deps = worker_deps_](const Frame& f, const uint8_t*) {
              std::vector<GenericDetection> out;
              if (!deps ||
                  !deps->demo_objects_enabled.load(std::memory_order_relaxed)) {
                return out;
              }
              const double t = static_cast<double>(f.sequence_number()) * 0.06;
              const double cx = f.width() * (0.28 + 0.12 * std::sin(t));
              const double cy = f.height() * (0.72 + 0.05 * std::cos(t * 1.3));
              GenericDetection d;
              d.kind = DetectionKind::kObject2D;
              d.id = 1;
              d.label = "game_piece";
              d.confidence = 0.91 + 0.05 * std::sin(t * 0.7);
              d.bbox_px = {cx - 48.0, cy - 34.0, 96.0, 68.0};
              d.metrics["area_px"] = 96.0 * 68.0;
              d.metrics["yaw_deg"] =
                  ((cx - f.width() * 0.5) / f.width()) * 62.0;
              out.push_back(std::move(d));
              return out;
            });
      }

      SyncCameraCalibrationState(slot.get());
      add_camera_slot(std::move(slot));
    }
  } else {
    // Live platform cameras keyed by stable_key (AVFoundation uniqueID / USB port)
    std::vector<CaptureDevice> live_devs;
    if (!config_.camera_device.empty()) {
      CaptureDevice d;
      d.id = config_.camera_device;
      d.stable_key = config_.camera_device;
      d.name = config_.camera_name;
      live_devs.push_back(std::move(d));
    } else {
      live_devs = config_.enumerate_devices_fn ? config_.enumerate_devices_fn()
                                               : EnumerateCaptureDevices();
    }

    for (const auto& dev : live_devs) {
      auto slot = std::make_shared<CameraSlot>();
      slot->camera_id = next_camera_id_.fetch_add(1, std::memory_order_relaxed);
      slot->stable_key = dev.stable_key.empty() ? dev.id : dev.stable_key;
      slot->last_reopen_ns = start_time_ns_;

      CameraConfigEntry ccfg;
      ccfg.stable_key = slot->stable_key;
      ccfg.name = dev.name.empty()
                      ? ("camera-" + std::to_string(slot->camera_id + 1))
                      : dev.name;
      ccfg.usb_port = dev.usb_port.empty() ? slot->stable_key : dev.usb_port;
      ccfg.enabled = true;
      ccfg.requested_mode = CameraMode{config_.width, config_.height,
                                       config_.fps, PixelFormat::kGray8};
      ccfg.detector.backend = "auto";
      ccfg.stream = StreamSettings{
          .max_fps = 15.0, .scale = 0.5, .quality = 72, .enabled = true};
      ccfg.extrinsics = std::nullopt;
      ccfg.extrinsics_error = "camera mount extrinsics not configured";

      if (persisted) {
        auto pit = persisted->cameras.find(slot->stable_key);
        if (pit != persisted->cameras.end()) {
          ccfg = pit->second;
          ccfg.stable_key = slot->stable_key;
          if (ccfg.usb_port.empty()) ccfg.usb_port = dev.usb_port;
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
      pcfg.latency_offset_ms = ccfg.latency_offset_ms;
      slot->runner = CreateCameraRunnerForSlot(
          slot, std::move(pcfg), nullptr, ccfg.enabled);

      AttachLiveSource(slot, dev);
      add_camera_slot(std::move(slot));
    }
  }

  // Preserve ALL persisted cameras that are currently absent at boot so their
  // saved calibrations/extrinsics are surfaced in UI and never lost on Save!
  if (persisted && !replay_mode) {
    for (const auto& [pkey, pentry] : persisted->cameras) {
      bool exists = false;
      {
        std::lock_guard lock(config_mu_);
        exists = (camera_by_key_.find(pkey) != camera_by_key_.end());
      }
      if (exists) continue;

      auto slot = std::make_shared<CameraSlot>();
      slot->camera_id = next_camera_id_.fetch_add(1, std::memory_order_relaxed);
      slot->stable_key = pkey;
      slot->last_reopen_ns = start_time_ns_;
      slot->persisted_offline = true;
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
      pcfg.latency_offset_ms = pentry.latency_offset_ms;
      slot->runner = CreateCameraRunnerForSlot(
          slot, std::move(pcfg), nullptr, false);

      add_camera_slot(std::move(slot));
    }
  }

  // Record clean baseline hash for unsaved-changes tracking and sync NT4
  // per-camera health.
  {
    std::lock_guard lock(config_mu_);
    saved_config_hash_ = ConfigContentHash(BuildVisionConfigLocked());
    SyncNt4HealthLocked();
  }

  // 5. Bind HTTP + WebSocket listening socket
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
  } else {
    ::inet_pton(AF_INET, config_.bind_address.c_str(), &addr.sin_addr);
  }
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(listen_fd_, 64) != 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    Stop();
    return false;
  }
  socklen_t alen = sizeof(addr);
  if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
    bound_port_.store(ntohs(addr.sin_port), std::memory_order_release);
  }

  // 6. Start NT4 adapter (after SyncNt4HealthLocked populated authoritative
  //    camera health sets), camera runners, fusion, hotplug, accept, and WS.
  if (nt_cfg.enabled && nt4_adapter_) {
    nt4_adapter_->Start();
  }
  for (auto& cam : SnapshotCameras()) {
    if (cam->runner && !cam->persisted_offline && !cam->runner->IsRunning()) {
      cam->runner->Start();
    }
  }
  fusion_thread_ = std::thread([this]() { FusionAndNtLoop(); });
  if (!replay_mode && !effective_demo_mode &&
      config_.camera_device != "synthetic") {
    hotplug_thread_ = std::thread([this]() { HotplugLoop(); });
  }
  accept_thread_ = std::thread([this]() { AcceptLoop(); });
  broadcast_thread_ = std::thread([this]() { BroadcastLoop(); });
  return true;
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

  if (hotplug_thread_.joinable()) hotplug_thread_.join();
  if (fusion_thread_.joinable()) fusion_thread_.join();
  if (broadcast_thread_.joinable()) broadcast_thread_.join();

  auto cams = SnapshotCameras();
  const int stop_timeout_ms =
      std::clamp(config_.camera_stop_timeout_ms, 20, 60000);
  for (auto& cam : cams) {
    if (cam && cam->runner) {
      cam->runner->Stop(stop_timeout_ms);
    }
  }

  if (worker_deps_) {
    std::lock_guard dlk(worker_deps_->mu);
    worker_deps_->alive = false;
    worker_deps_->nt4.reset();
    worker_deps_->recorder.reset();
  }

  if (nt4_adapter_) {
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

void VisionServer::RescanLiveCameras(bool force_reopen) {
  if (stopping_.load(std::memory_order_acquire)) return;
  if (!config_.replay_dir.empty() || config_.demo_mode ||
      config_.camera_device == "synthetic") {
    return;
  }
  const auto devs = config_.enumerate_devices_fn
                        ? config_.enumerate_devices_fn()
                        : EnumerateCaptureDevices();
  if (stopping_.load(std::memory_order_acquire)) return;
  const int64_t now_ns = NowNs();
  // Give the camera backend's own capture-stall watchdog & backoff reconnect
  // thread room to recover before background hotplug forces a Stop/Start.
  constexpr int64_t kReopenCooldownNs = 6'000'000'000LL;
  bool changed = false;

  for (const auto& dev : devs) {
    if (stopping_.load(std::memory_order_acquire)) return;
    const std::string key = dev.stable_key.empty() ? dev.id : dev.stable_key;
    if (key.empty()) continue;

    std::shared_ptr<CameraSlot> existing;
    {
      std::lock_guard lock(config_mu_);
      if (stopping_.load(std::memory_order_acquire)) return;
      auto it = camera_by_key_.find(key);
      if (it != camera_by_key_.end()) existing = it->second;
    }

    if (existing) {
      bool need_attach = false;
      bool need_reopen = false;
      const bool has_source = existing->runner && existing->runner->HasSource();
      const auto rstats =
          existing->runner ? existing->runner->GetStats() : CameraRunnerStats{};
      {
        std::lock_guard lk(existing->mu);
        if (existing->persisted_offline || !has_source) {
          need_attach = true;
        } else if (existing->config.enabled) {
          const CameraFault fault = rstats.fault;
          const bool connected = rstats.connected;
          const int64_t ref_ns = (rstats.last_frame_rx_ns > 0)
                                     ? rstats.last_frame_rx_ns
                                     : rstats.started_ns;
          const double age_ms =
              (ref_ns > 0 && now_ns > ref_ns)
                  ? static_cast<double>(now_ns - ref_ns) * 1e-6
                  : 0.0;
          const double stale_threshold_ms =
              std::max(4500.0, 5.0 * existing->config.controls.exposure_ms);
          const bool stream_stalled =
              fault != CameraFault::kPermissionDenied &&
              fault != CameraFault::kDeviceInUse &&
              age_ms > stale_threshold_ms;
          const int64_t cooldown_ref_ns =
              std::max(rstats.started_ns, existing->last_reopen_ns);
          const bool cooldown_elapsed =
              (now_ns - cooldown_ref_ns) >= kReopenCooldownNs;
          if ((fault == CameraFault::kBusDropped || !connected ||
               stream_stalled) &&
              (force_reopen || cooldown_elapsed)) {
            need_reopen = true;
          }
        }
      }
      if ((need_attach || need_reopen) &&
          !stopping_.load(std::memory_order_acquire)) {
        AttachLiveSource(existing, dev);
        {
          std::lock_guard lock(config_mu_);
          SyncNt4HealthLocked();
        }
        changed = true;
      }
      continue;
    }

    // Brand-new camera plugged in after startup: adopt keyed by stable_key!
    FieldLayout layout_copy;
    {
      std::lock_guard lock(config_mu_);
      if (stopping_.load(std::memory_order_acquire)) return;
      layout_copy = layout_;
    }

    auto slot = std::make_shared<CameraSlot>();
    slot->camera_id = next_camera_id_.fetch_add(1, std::memory_order_relaxed);
    slot->stable_key = key;
    slot->last_reopen_ns = NowNs();

    CameraConfigEntry ccfg;
    ccfg.stable_key = key;
    ccfg.name = dev.name.empty()
                    ? ("camera-" + std::to_string(slot->camera_id + 1))
                    : dev.name;
    ccfg.usb_port = dev.usb_port.empty() ? key : dev.usb_port;
    ccfg.enabled = true;
    ccfg.requested_mode = CameraMode{config_.width, config_.height,
                                     config_.fps, PixelFormat::kGray8};
    ccfg.detector.backend = "auto";
    ccfg.stream = StreamSettings{
          .max_fps = 15.0, .scale = 0.5, .quality = 72, .enabled = true};
    ccfg.extrinsics = std::nullopt;
    ccfg.extrinsics_error = "camera mount extrinsics not configured";
    slot->config = ccfg;
    slot->calibrated_for_resolution = false;

    PipelineConfig pcfg;
    pcfg.camera_id = slot->camera_id;
    pcfg.camera_name = ccfg.name;
    pcfg.detector = ccfg.detector;
    pcfg.pipeline_stages = ccfg.pipeline_stages;
    pcfg.camera_model = DefaultCameraModelForSize(ccfg.requested_mode.width,
                                                  ccfg.requested_mode.height);
    pcfg.extrinsics = ccfg.extrinsics;
    pcfg.layout = layout_copy;
    pcfg.calibrated = false;
    slot->runner = CreateCameraRunnerForSlot(
        slot, std::move(pcfg), nullptr, ccfg.enabled);

    AttachLiveSource(slot, dev);
    bool inserted = false;
    {
      std::lock_guard lock(config_mu_);
      if (!stopping_.load(std::memory_order_acquire)) {
        camera_by_key_[slot->stable_key] = slot;
        cameras_.push_back(slot);
        SyncNt4HealthLocked();
        inserted = true;
      }
    }
    if (!inserted) {
      if (slot->runner) {
        slot->runner->Stop(
            std::clamp(config_.camera_stop_timeout_ms, 20, 60000));
      }
      return;
    }
    changed = true;
  }

  if (changed) BumpStateVersion();
}

void VisionServer::HotplugLoop() {
  while (running_.load(std::memory_order_acquire)) {
    {
      std::unique_lock lk(stop_mu_);
      stop_cv_.wait_for(lk, std::chrono::milliseconds(2000), [&]() {
        return !running_.load(std::memory_order_acquire);
      });
    }
    if (!running_.load(std::memory_order_acquire)) break;
    RescanLiveCameras();
  }
}

bool VisionServer::DeleteCameraSlot(const std::string& stable_key,
                                    int* http_status, std::string* error) {
  std::shared_ptr<CameraSlot> removed;
  std::string removed_name;
  {
    std::lock_guard lock(config_mu_);
    if (match_lock_) {
      if (http_status) *http_status = 423;
      if (error) *error = "Match Lock is active.";
      return false;
    }
    auto it = camera_by_key_.find(stable_key);
    if (it == camera_by_key_.end()) {
      if (http_status) *http_status = 404;
      if (error) *error = "Camera not found: " + stable_key;
      return false;
    }
    auto cam = it->second;
    const bool src_connected =
        cam->runner && cam->runner->GetStats().connected;
    bool is_live_connected = false;
    {
      std::lock_guard lk(cam->mu);
      removed_name = cam->config.name;
      is_live_connected = !cam->persisted_offline && src_connected;
    }
    if (is_live_connected) {
      if (http_status) *http_status = 409;
      if (error) {
        *error =
            "Cannot remove a live connected camera. Unplug the camera first "
            "before removing its saved configuration.";
      }
      return false;
    }

    removed = std::move(cam);
    camera_by_key_.erase(it);
    cameras_.erase(
        std::remove_if(cameras_.begin(), cameras_.end(),
                       [&](const std::shared_ptr<CameraSlot>& c) {
                         return c->stable_key == stable_key;
                       }),
        cameras_.end());
    ClearExtrinsicsWarningsLocked(stable_key);
    ClearPipelineStagesWarningsLocked(stable_key);
    SyncNt4HealthLocked();
  }

  if (removed) {
    if (removed->runner) {
      removed->runner->Stop(
          std::clamp(config_.camera_stop_timeout_ms, 20, 60000));
    }
    if (nt4_adapter_ && !removed_name.empty()) {
      nt4_adapter_->UnpublishCamera(removed_name);
    }
    BumpStateVersion();
  }
  if (http_status) *http_status = 200;
  return true;
}

void VisionServer::SyncCameraCalibrationState(CameraSlot* cam,
                                              uint32_t hint_w,
                                              uint32_t hint_h) {
  if (!cam) return;
  CameraMode mode;
  if ((hint_w == 0 || hint_h == 0) && cam->runner) {
    cam->runner->WithSource([&](CameraSource* src) {
      if (src) mode = src->NegotiatedMode();
    });
  }
  gpu_apriltags::CameraModel active_model;
  bool is_cal = false;
  uint32_t w = hint_w, h = hint_h;
  {
    std::lock_guard lk(cam->mu);
    if (w == 0) w = mode.width > 0 ? mode.width : cam->config.requested_mode.width;
    if (h == 0) h = mode.height > 0 ? mode.height : cam->config.requested_mode.height;
    const auto* cal = cam->config.FindUsableCalibration(w, h);
    is_cal = (cal != nullptr);
    cam->calibrated_for_resolution = is_cal;
    cam->last_cal_check_w = w;
    cam->last_cal_check_h = h;
    active_model = is_cal ? cal->camera_model : DefaultCameraModelForSize(w, h);
  }
  if (cam->runner) {
    cam->runner->WithSource([&](CameraSource* src) {
      if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
        syn->UpdateCameraModel(active_model);
      }
    });
    if (auto pipe = cam->runner->pipeline()) {
      pipe->UpdateCalibration(active_model, is_cal);
    }
  }
}

void VisionServer::FusionAndNtLoop() {
  std::unordered_map<std::string, uint64_t> last_frames_succeeded;
  while (running_.load(std::memory_order_acquire)) {
    {
      std::unique_lock lk(stop_mu_);
      stop_cv_.wait_for(lk, std::chrono::milliseconds(30), [&]() {
        return !running_.load(std::memory_order_acquire);
      });
    }
    if (!running_.load(std::memory_order_acquire)) break;

    const int64_t now_ns = NowNs();
    FieldLayout layout_copy;
    double thresh_m = 0.25;
    double thresh_deg = 8.0;
    std::vector<std::shared_ptr<CameraSlot>> cams;
    {
      std::lock_guard lock(config_mu_);
      layout_copy = layout_;
      thresh_m = disagreement_threshold_m_;
      thresh_deg = disagreement_threshold_deg_;
      cams = cameras_;
    }

    std::vector<PerCameraFusionInput> inputs;
    inputs.reserve(cams.size());
    std::vector<std::vector<FrameResult>> per_cam_recent;
    per_cam_recent.reserve(cams.size());
    bool all_shared_clock = true;
    bool any_camera_progressed = false;
    std::string clock_domain_str = "host_monotonic";
    std::optional<Pose2d> demo_truth;
    int64_t newest_cap_ns = 0;
    double max_period_ms = 0.0;

    for (const auto& cam : cams) {
      PerCameraFusionInput in;
      in.stable_key = cam->stable_key;
      in.camera_id = cam->camera_id;

      bool src_connected = false;
      CameraFault fault = CameraFault::kNone;
      CameraMode neg_mode;
      const auto rstats =
          cam->runner ? cam->runner->GetStats() : CameraRunnerStats{};
      if (cam->runner) {
        cam->runner->WithSource([&](CameraSource* src) {
          if (src) {
            src_connected = src->IsConnected();
            fault = src->fault();
            neg_mode = src->NegotiatedMode();
            if (!src->shared_clock()) all_shared_clock = false;
            clock_domain_str =
                std::string(ClockDomainToString(src->clock_domain()));
          } else {
            fault = CameraFault::kBusDropped;
          }
        });
      } else {
        fault = CameraFault::kBusDropped;
      }

      std::vector<FrameResult> recent_copy;
      bool cam_prog_eligible = false;
      bool cam_persisted_offline = false;
      bool cam_ext_valid = false;
      {
        std::lock_guard lk(cam->mu);
        in.name = cam->config.name;
        in.enabled = cam->config.enabled;
        cam_persisted_offline = cam->persisted_offline;
        cam_prog_eligible = cam->config.enabled && !cam->persisted_offline &&
                            cam->pipeline_stages_valid;
        in.fault_active = cam->persisted_offline || !cam->pipeline_stages_valid ||
                          (fault != CameraFault::kNone) || !src_connected;
        in.calibrated_for_resolution = cam->calibrated_for_resolution;
        cam_ext_valid = cam->config.HasValidExtrinsics();
        const double eff_fps =
            neg_mode.fps > 0.0 ? neg_mode.fps : cam->config.requested_mode.fps;
        in.frame_period_ms = 1000.0 / std::max(1.0, eff_fps);
        if (rstats.last_frame_rx_ns > 0) {
          in.frame_age_ms = std::max(
              0.0, static_cast<double>(now_ns - rstats.last_frame_rx_ns) * 1e-6);
        } else {
          in.frame_age_ms =
              static_cast<double>(now_ns - rstats.started_ns) * 1e-6;
        }
        in.capture_time_ns = cam->latest_result.capture_time_ns;
        if (in.enabled && !cam_persisted_offline) {
          newest_cap_ns = std::max(newest_cap_ns, in.capture_time_ns);
        }
        in.pose_trust = cam->latest_result.pose_trust;
        in.extrinsics = cam->config.extrinsics;
        in.result = cam->latest_result;
        recent_copy.assign(cam->recent_results.begin(),
                           cam->recent_results.end());
        const uint32_t mw = neg_mode.width > 0 ? neg_mode.width
                                               : cam->config.requested_mode.width;
        const uint32_t mh = neg_mode.height > 0 ? neg_mode.height
                                                : cam->config.requested_mode.height;
        if (const auto* cal = cam->config.FindUsableCalibration(mw, mh)) {
          in.camera_model = cal->camera_model;
        } else {
          in.camera_model = DefaultCameraModelForSize(mw, mh);
        }
        if (!demo_truth.has_value() && cam->latest_truth.has_value()) {
          demo_truth = cam->latest_truth;
        }
      }
      {
        auto& prev_succ = last_frames_succeeded[cam->stable_key];
        if (cam_prog_eligible && rstats.frames_succeeded > prev_succ) {
          any_camera_progressed = true;
        }
        prev_succ = rstats.frames_succeeded;
      }
      if (in.enabled && !in.fault_active && cam_ext_valid &&
          in.calibrated_for_resolution) {
        max_period_ms = std::max(max_period_ms, in.frame_period_ms);
      }
      inputs.push_back(std::move(in));
      per_cam_recent.push_back(std::move(recent_copy));
    }

    // Pair nearest valid frames across eligible cameras within the bounded
    // effective sync window.
    const double sync_spread_ms = EffectiveSyncSpreadMs(50.0, max_period_ms);
    const int64_t sync_window_ns =
        static_cast<int64_t>(std::llround(sync_spread_ms * 1e6));
    const int64_t fresh_ns =
        static_cast<int64_t>(std::llround(kStaleFrameThresholdMs * 1e6));

    auto is_pairable_result = [&](size_t cam_idx, const FrameResult& r) {
      const auto& in = inputs[cam_idx];
      if (!in.enabled || in.fault_active || !HasValidExtrinsics(in.extrinsics) ||
          !in.calibrated_for_resolution) {
        return false;
      }
      if (!r.pose.valid || r.pose.tag_count == 0 ||
          r.pose_trust == "high_ambiguity" ||
          r.pose_trust == "uncalibrated" ||
          r.error_message == "invalid_extrinsics" || r.capture_time_ns <= 0) {
        return false;
      }
      if (now_ns > r.capture_time_ns && (now_ns - r.capture_time_ns) > fresh_ns) {
        return false;
      }
      return true;
    };

    std::vector<int64_t> candidate_anchors;
    for (size_t ci = 0; ci < inputs.size(); ++ci) {
      for (const auto& r : per_cam_recent[ci]) {
        if (is_pairable_result(ci, r)) {
          candidate_anchors.push_back(r.capture_time_ns);
        }
      }
    }
    if (!candidate_anchors.empty()) {
      std::sort(candidate_anchors.rbegin(), candidate_anchors.rend());
      candidate_anchors.erase(
          std::unique(candidate_anchors.begin(), candidate_anchors.end()),
          candidate_anchors.end());

      size_t best_count = 0;
      int64_t best_anchor = 0;
      int64_t best_spread = std::numeric_limits<int64_t>::max();
      for (int64_t anchor : candidate_anchors) {
        size_t matched = 0;
        int64_t min_t = std::numeric_limits<int64_t>::max();
        int64_t max_t = std::numeric_limits<int64_t>::min();
        for (size_t ci = 0; ci < inputs.size(); ++ci) {
          int64_t best_dt = std::numeric_limits<int64_t>::max();
          int64_t best_ts = 0;
          for (const auto& r : per_cam_recent[ci]) {
            if (!is_pairable_result(ci, r)) continue;
            const int64_t dt = std::abs(r.capture_time_ns - anchor);
            if (dt <= sync_window_ns && dt < best_dt) {
              best_dt = dt;
              best_ts = r.capture_time_ns;
            }
          }
          if (best_dt <= sync_window_ns) {
            ++matched;
            min_t = std::min(min_t, best_ts);
            max_t = std::max(max_t, best_ts);
          }
        }
        const int64_t spread = (matched >= 2) ? (max_t - min_t) : 0;
        if (matched >= 2 && spread <= sync_window_ns &&
            (matched > best_count ||
             (matched == best_count && spread < best_spread))) {
          best_count = matched;
          best_anchor = anchor;
          best_spread = spread;
          if (best_count == inputs.size() && best_spread == 0) break;
        }
      }

      if (best_count >= 2) {
        newest_cap_ns = 0;
        for (size_t ci = 0; ci < inputs.size(); ++ci) {
          const FrameResult* best_r = nullptr;
          int64_t best_dt = std::numeric_limits<int64_t>::max();
          for (const auto& r : per_cam_recent[ci]) {
            if (!is_pairable_result(ci, r)) continue;
            const int64_t dt = std::abs(r.capture_time_ns - best_anchor);
            if (dt <= sync_window_ns && dt < best_dt) {
              best_dt = dt;
              best_r = &r;
            }
          }
          if (best_r != nullptr) {
            inputs[ci].result = *best_r;
            inputs[ci].capture_time_ns = best_r->capture_time_ns;
            inputs[ci].pose_trust = best_r->pose_trust;
            newest_cap_ns = std::max(newest_cap_ns, best_r->capture_time_ns);
          }
        }
      }
    }

    auto imu_prior =
        nt4_adapter_
            ? nt4_adapter_->ImuPriorAt(newest_cap_ns > 0 ? newest_cap_ns : now_ns)
            : std::nullopt;
    FusionSnapshot fused = ComputeMultiCameraFusion(
        inputs, layout_copy, thresh_m, thresh_deg,
        imu_prior ? &(*imu_prior) : nullptr, kStaleFrameThresholdMs, 50.0,
        now_ns);
    fused.truth = demo_truth;

    ClockSyncSnapshot csync =
        ComputeClockSync(inputs, all_shared_clock, clock_domain_str,
                         kStaleFrameThresholdMs, now_ns);

    {
      std::lock_guard lock(config_mu_);
      latest_fusion_ = fused;
      latest_clock_sync_ = csync;
    }

    if (nt4_adapter_) {
      nt4::FusedPoseUpdate up;
      up.valid = fused.valid;
      // Never stamp invalid fused ticks with wall-clock `now_ns`: use the
      // capture-time domain (`fused.timestamp_ns` when valid, else the latest
      // camera capture timestamp) so real ntcore never drops the next valid
      // observation as out-of-order.
      up.timestamp_ns = fused.valid
                            ? fused.timestamp_ns
                            : (fused.timestamp_ns > 0 ? fused.timestamp_ns
                                                      : newest_cap_ns);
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
             ci < inputs.size() && ci < fused.per_camera_poses.size(); ++ci) {
          if (!fused.per_camera_poses[ci].included_in_fusion) continue;
          for (const auto& t : inputs[ci].result.tags) {
            if (t.valid && t.tag_id >= 0) {
              unique_tags.insert(t.tag_id);
            }
          }
          if (std::isfinite(inputs[ci].result.pose.ambiguity_ratio)) {
            min_amb = std::min(min_amb, inputs[ci].result.pose.ambiguity_ratio);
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
      nt4_adapter_->PublishFusedPose(up);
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
    (void)::send(fd, kBusy.data(), kBusy.size(),
#ifdef MSG_NOSIGNAL
                 MSG_NOSIGNAL
#else
                 0
#endif
    );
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

    const int pr = ::poll(pfds.data(), static_cast<nfds_t>(pfds.size()), 50);
    if (pr < 0) {
      if (errno == EINTR) continue;
      break;
    }

    if (has_wake && (pfds[1].revents & POLLIN)) {
      uint8_t wbuf[64];
      while (::read(accept_wakeup_fds_[0], wbuf, sizeof(wbuf)) > 0) {
      }
      if (!running_.load(std::memory_order_acquire)) break;
    }

    const int64_t now_ns = NowNs();

    // Accept all queued incoming TCP connections non-blockingly.
    if (pfds[0].revents & POLLIN) {
      for (int accepted = 0; accepted < 64; ++accepted) {
        const int cfd = ::accept(listen_fd_, nullptr, nullptr);
        if (cfd < 0) break;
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
        pc.deadline_ns = now_ns + 2'000'000'000LL;
        pending.push_back(std::move(pc));
      }
    }

    // Advance non-blocking HTTP request reads; dispatch complete requests to
    // the bounded worker pool without ever blocking accept_thread_.
    for (size_t i = 0; i < pending.size();) {
      auto& c = pending[i];
      const short rev =
          (conn_offset + i < pfds.size()) ? pfds[conn_offset + i].revents : 0;
      bool drop = false;
      bool ready = false;

      if (now_ns > c.deadline_ns || (rev & (POLLERR | POLLHUP | POLLNVAL))) {
        drop = true;
      } else if (rev & POLLIN) {
        char buf[4096];
        for (int reads = 0; reads < 8; ++reads) {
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
              const std::string cl_str =
                  ExtractHeader(c.rx.substr(0, c.header_end + 2), "Content-Length");
              if (!cl_str.empty()) {
                try {
                  c.content_len =
                      std::min<size_t>(std::stoul(cl_str), kMaxHttpBodyBytes);
                } catch (...) {
                  c.content_len = 0;
                }
              }
            }
            if (c.header_end != std::string::npos &&
                c.rx.size() >= c.header_end + 4 + c.content_len) {
              ready = true;
              break;
            }
          } else if (n == 0) {
            drop = true;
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

        // Restore blocking mode with bounded timeouts before handing to worker.
        const int fl = ::fcntl(ready_fd, F_GETFL, 0);
        if (fl >= 0) ::fcntl(ready_fd, F_SETFL, fl & ~O_NONBLOCK);

        reap_finished_workers();
        bool spawned = false;
        {
          std::lock_guard lk(http_workers_mu_);
          if (http_workers_.size() < kMaxConcurrentHttpWorkers &&
              running_.load(std::memory_order_acquire) &&
              !stopping_.load(std::memory_order_acquire)) {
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

VisionConfig VisionServer::BuildVisionConfigLocked() const {
  VisionConfig vc;
  vc.schema_version = kConfigSchemaVersion;
  vc.match_lock = match_lock_;
  vc.disagreement_threshold_m = disagreement_threshold_m_;
  vc.disagreement_threshold_deg = disagreement_threshold_deg_;
  vc.field_layout_path = layout_path_;
  if (nt4_adapter_) {
    vc.nt4 = Nt4SettingsFromConfig(nt4_adapter_->GetConfig());
  }
  for (const auto& cam : cameras_) {
    std::lock_guard lk(cam->mu);
    vc.cameras[cam->stable_key] = cam->config;
  }
  return vc;
}

nlohmann::json VisionServer::BuildCameraStateJsonLocked(
    CameraSlot* cam, int64_t now_ns) const {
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
    cam->runner->WithSource([&](CameraSource* src) {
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
          : (rstats.last_frame_rx_ns > 0
                 ? std::max(0.0,
                            static_cast<double>(now_ns - rstats.last_frame_rx_ns) *
                                1e-6)
                 : std::max(0.0,
                            static_cast<double>(now_ns - rstats.started_ns) *
                                1e-6));

  const bool fps_window_valid = (rstats.actual_fps > 0.0);
  double live_fps = rstats.actual_fps;
  if (!cam->config.enabled || cam->persisted_offline ||
      fault != CameraFault::kNone || !src_connected || frame_age_ms > 1000.0) {
    live_fps = 0.0;
  } else if (!fps_window_valid && rstats.frames_processed > 0) {
    live_fps = neg_mode.fps;
  }

  const bool fps_degraded =
      cam->config.enabled && !cam->persisted_offline &&
      fault == CameraFault::kNone && src_connected &&
      ((neg_mode.fps < req_mode.fps * 0.85) ||
       (fps_window_valid && frame_age_ms <= kStaleFrameThresholdMs &&
        live_fps > 0.1 && live_fps < req_mode.fps * 0.72));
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
          ? static_cast<double>(cam->identify_until_ns - now_ns) * 1e-6
          : 0.0;

  const bool ext_valid = cam->config.HasValidExtrinsics();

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
  } else if (frame_age_ms > kStaleFrameThresholdMs &&
             (rstats.last_frame_rx_ns > 0 ||
              (now_ns - rstats.started_ns) > 1'500'000'000LL)) {
    status = "stale";
    if (fault_msg.empty()) {
      fault_msg = "Camera stream frozen (no new frames received).";
    }
  } else if (mode_mismatch || exposure_ignored || gain_ignored ||
             !cam->calibrated_for_resolution || !ext_valid ||
             cam->port_swapped ||
             !cam->latest_result.unknown_tag_ids.empty() ||
             cam->latest_result.pose_trust == "high_ambiguity") {
    status = "degraded";
    if (fault_msg.empty()) {
      if (cam->port_swapped) {
        fault_msg =
            "Physical USB port swap detected — verify mounts with Identify.";
      } else if (!ext_valid) {
        fault_msg =
            "Camera extrinsics invalid or out of range — pose publishing disabled.";
      } else if (!cam->calibrated_for_resolution) {
        fault_msg = "No lens calibration for active resolution " +
                    CameraConfigEntry::ResolutionKey(neg_mode.width,
                                                     neg_mode.height) +
                    ".";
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
    if (latest_res_json.contains("tags") && latest_res_json["tags"].is_array()) {
      for (auto& tj : latest_res_json["tags"]) {
        const int32_t tid = tj.value("tag_id", -1);
        tj["in_layout"] = (layout_.FindTag(tid) != nullptr);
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
      {"device_id", device_id},
      {"enabled", cam->config.enabled},
      {"persisted_offline", cam->persisted_offline},
      {"status", status},
      {"os_fault", std::string(CameraFaultToString(fault))},
      {"fault_message", fault_msg},
      {"port_swapped", cam->port_swapped},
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

nlohmann::json VisionServer::BuildAppSnapshotJson() const {
  const int64_t now_ns = NowNs();
  const SystemHealth health = health_monitor_.Sample();
  const auto nt_cfg = nt4_adapter_->GetConfig();
  const bool nt_connected = nt4_adapter_->is_connected();
  const bool nt_clock_synced = nt4_adapter_->clock_synced();
  const bool nt_publishing = nt4_adapter_->publishing_active();
  const std::string nt_addr = nt4_adapter_->resolved_address();

  std::lock_guard lock(config_mu_);

  nlohmann::json devices_arr = nlohmann::json::array();
  for (const auto& cam : cameras_) {
    std::lock_guard lk(cam->mu);
    devices_arr.push_back({{"id", cam->stable_key}, {"name", cam->config.name}});
  }

  nlohmann::json tags_arr = nlohmann::json::array();
  for (const auto& t : layout_.tags) {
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
  double total_kbps = 0.0;
  for (const auto& cam : cameras_) {
    auto cj = BuildCameraStateJsonLocked(cam.get(), now_ns);
    total_kbps += cj.value("estimated_bitrate_kbps", 0.0);
    cameras_arr.push_back(std::move(cj));
  }

  std::string nt_warning;
  if (nt_cfg.enabled && !nt_connected) {
    if (active_fault_scenario_ == "wrong_team") {
      nt_warning = "Wrong FRC team number (" +
                   std::to_string(nt_cfg.team_number) + ") — cannot reach " +
                   nt_addr;
    } else {
      nt_warning = "Robot NT4 server unreachable at " + nt_addr +
                   " (robot code offline or network disconnected)";
    }
  } else if (nt_cfg.enabled && nt_connected && !nt_clock_synced) {
    nt_warning =
        "Connected to NT4 — waiting for RTT clock sync before publishing poses";
  } else if (nt_cfg.enabled && nt_connected && !nt_publishing) {
    nt_warning = "Connected to NT4 but not actively publishing vision poses";
  }

  const bool unsaved =
      config_corrupt_dirty_ ||
      IsConfigDirty(BuildVisionConfigLocked(), saved_config_hash_);

  nlohmann::json snap = {
      {"version", "1.1.0"},
      {"bundle_id", config_.bundle_id},
      {"binary_sha256", config_.binary_sha256},
      {"gpu_available", VisionPipeline::IsGpuBackendAvailable()},
      {"demo_mode", config_.demo_mode && config_.replay_dir.empty()},
      {"replay_mode", !config_.replay_dir.empty()},
      {"match_lock", match_lock_},
      {"match_lock_unlock_requires_token", !unlock_token_.empty()},
      {"unsaved_changes", unsaved},
      {"config_warnings", config_warnings_},
      {"config_path", config_path_.string()},
      {"bandwidth_kbps", total_kbps},
      {"bandwidth_cap_kbps", config_.bandwidth_cap_kbps},
      {"active_fault_scenario", active_fault_scenario_},
      {"active_fault_camera",
       active_fault_camera_.empty() ? nlohmann::json(nullptr)
                                    : nlohmann::json(active_fault_camera_)},
      {"system_health",
       {
           {"os_uptime_s", health.os_uptime_s},
           {"process_uptime_s", health.process_uptime_s},
           {"rebooted_recently", health.rebooted_recently},
           {"thermal_state",
            std::string(ThermalStateToString(health.thermal_state))},
           {"cpu_pct", health.cpu_pct},
           {"memory_mb", health.memory_mb},
       }},
      {"field",
       {
           {"name", layout_.name},
           {"length_m", layout_.length_m},
           {"width_m", layout_.width_m},
           {"layout_version", layout_.layout_version},
           {"layout_sha256", layout_.layout_sha256()},
           {"layout_hash", layout_.layout_hash_short()},
           {"tags", std::move(tags_arr)},
       }},
      {"nt4",
       {
           {"enabled", nt_cfg.enabled},
           {"connected", nt_connected},
           {"clock_synced", nt_clock_synced},
           {"publish_detections_json", nt_cfg.publish_detections_json},
           {"resolved_address", nt_addr},
           {"server_host", nt_cfg.server_host},
           {"server_port", nt_cfg.server_port},
           {"team_number", nt_cfg.team_number},
           {"table_prefix", nt_cfg.table_prefix},
           {"publishing_active", nt_publishing},
           {"last_publish_age_ms", nt4_adapter_->last_publish_age_ms()},
           {"server_offset_us", nt4_adapter_->server_time_offset_us()},
           {"frames_published", nt4_adapter_->frames_published()},
           {"warning", nt_warning.empty() ? nlohmann::json(nullptr)
                                          : nlohmann::json(nt_warning)},
       }},
      {"clock_sync", ToJson(latest_clock_sync_)},
      {"fusion", ToJson(latest_fusion_)},
      {"devices", std::move(devices_arr)},
      {"recording",
       {
           {"output_dir", config_.record_dir.string()},
           {"dir", config_.record_dir.string()},
           {"frames_written", recorder_ ? recorder_->frames_written() : 0},
           {"bytes_written", recorder_ ? recorder_->bytes_written() : 0},
           {"max_bytes", recorder_ ? recorder_->max_bytes() : 0},
       }},
      {"cameras", std::move(cameras_arr)},
  };
  if (!config_load_error_.empty()) {
    snap["config_load_error"] = config_load_error_;
  }
  if (!layout_load_error_.empty()) {
    snap["layout_load_error"] = layout_load_error_;
  }
  return snap;
}

std::string VisionServer::BuildLegacyStatusJson() const {
  auto snap = BuildAppSnapshotJson();
  snap["uptime_s"] = snap["system_health"]["process_uptime_s"];
  snap["demo_objects_enabled"] =
      worker_deps_ ? worker_deps_->demo_objects_enabled.load() : true;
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

std::vector<uint8_t> VisionServer::BuildVis2PacketForCamera(
    CameraSlot* cam, bool is_thumb, int64_t now_ns, uint64_t& seq_out,
    bool& has_fresh_frame_out) {
  std::shared_ptr<const Frame> frame_copy;
  uint32_t src_w = 0, src_h = 0;
  double stream_scale = 0.5;
  int stream_quality = 80;
  bool stream_enabled = true;
  nlohmann::json meta;
  bool send_pixels = false;

  FusionSnapshot fusion_copy;
  double total_kbps = 0.0;
  {
    std::lock_guard lock(config_mu_);
    fusion_copy = latest_fusion_;
    for (const auto& c : cameras_) {
      std::lock_guard lk(c->mu);
      if (c->config.stream.enabled) {
        total_kbps += c->bitrate_tracker.EstimateKbps(now_ns);
      }
    }
    auto cam_state = BuildCameraStateJsonLocked(cam, now_ns);

    std::lock_guard lk(cam->mu);
    seq_out = cam->latest_result.sequence_number;
    stream_enabled = cam->config.stream.enabled;
    stream_scale = std::clamp(cam->config.stream.scale, 0.2, 1.0);
    stream_quality = std::clamp(cam->config.stream.quality, 10, 100);
    const std::string st = cam_state.value("status", "ok");
    const bool live_ok =
        cam->config.enabled && !cam->persisted_offline && st != "disconnected" &&
        st != "fault" && st != "stale" && cam->latest_frame &&
        cam->latest_frame->holds_image();
    has_fresh_frame_out = live_ok;
    send_pixels = live_ok && stream_enabled;
    if (send_pixels) {
      frame_copy = cam->latest_frame;
      src_w = frame_copy->width();
      src_h = frame_copy->height();
    } else {
      src_w = cam->config.requested_mode.width;
      src_h = cam->config.requested_mode.height;
    }

    meta = {
        {"stable_key", cam->stable_key},
        {"camera_name", cam->config.name},
        {"is_thumb", is_thumb},
        {"stream_enabled", stream_enabled},
        {"source_width", src_w},
        {"source_height", src_h},
        {"frame_age_ms", cam_state["frame_age_ms"]},
        {"actual_fps", cam_state["actual_fps"]},
        {"latency_ms", cam_state["latency_ms"]},
        {"estimated_bitrate_kbps", cam_state["estimated_bitrate_kbps"]},
        {"total_bandwidth_kbps", total_kbps},
        {"status", cam_state["status"]},
        {"os_fault", cam_state["os_fault"]},
        {"identify_active", cam_state["identify_active"]},
        {"calibrated_for_resolution", cam_state["calibrated_for_resolution"]},
        {"result", cam_state["latest_result"].is_null()
                       ? cam->latest_result.ToJson()
                       : cam_state["latest_result"]},
    };
    if (!is_thumb || cam->camera_id == 0) {
      meta["fusion"] = ToJson(fusion_copy);
    }
    if (cam->latest_truth.has_value()) {
      meta["truth"] = {{"x_m", cam->latest_truth->x_m},
                       {"y_m", cam->latest_truth->y_m},
                       {"yaw_rad", cam->latest_truth->yaw_rad}};
    }
  }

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
        dst_w = std::min(src_w, kThumbnailMaxWidth);
        dst_h = std::max<uint32_t>(
            90u, static_cast<uint32_t>(std::round(
                     static_cast<double>(dst_w) * src_h / src_w)) &
                     ~1u);
      } else {
        dst_w = std::max<uint32_t>(
            160u, static_cast<uint32_t>(std::round(src_w * stream_scale)) & ~1u);
        dst_h = std::max<uint32_t>(
            90u, static_cast<uint32_t>(std::round(src_h * stream_scale)) & ~1u);
      }
      DownsampleGray8(src_gray, src_w, src_h, dst_w, dst_h, dst_gray);

      const int q = is_thumb ? std::min(stream_quality, 52) : stream_quality;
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
  while (running_.load(std::memory_order_acquire)) {
    {
      std::unique_lock lk(stop_mu_);
      stop_cv_.wait_for(lk, std::chrono::milliseconds(16), [&]() {
        return !running_.load(std::memory_order_acquire);
      });
    }
    if (!running_.load(std::memory_order_acquire)) break;
    const int64_t now_ns = NowNs();
    const uint64_t cur_state_ver =
        state_version_.load(std::memory_order_acquire);

    // Snapshot shared client handles without holding ws_mu_ across network I/O,
    // JSON building, or JPEG encoding.
    std::vector<std::shared_ptr<WsClient>> clients;
    {
      std::lock_guard ws_lock(ws_mu_);
      clients = ws_clients_;
    }
    if (clients.empty()) continue;

    // 1. Poll & parse inbound control frames from all WS clients
    for (auto& c : clients) {
      if (!c || c->dead || c->fd < 0) continue;
      pollfd pfd{.fd = c->fd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 0) > 0) {
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
          c->dead = true;
          continue;
        }
        if (pfd.revents & POLLIN) {
          uint8_t tmp[4096];
          for (int reads = 0; reads < 4; ++reads) {
            const ssize_t n = ::recv(c->fd, tmp, sizeof(tmp), 0);
            if (n > 0) {
              c->rx_buf.insert(c->rx_buf.end(), tmp, tmp + n);
            } else if (n == 0) {
              c->dead = true;
              break;
            } else {
              if (errno != EAGAIN && errno != EWOULDBLOCK) c->dead = true;
              break;
            }
          }
          try {
            nt4::WsFrame ws_frame;
            while (!c->dead && nt4::TryDecodeWsFrame(c->rx_buf, ws_frame)) {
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
                      if (v == "detail" || v == "overview") {
                        c->view = v;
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
                c->tx_queue.push_back(
                    WsClient::OutFrame{std::move(pong), {}, false});
              } else if (ws_frame.opcode == nt4::WsOpcode::kClose) {
                const size_t code_len =
                    ws_frame.payload.size() >= 2 ? 2u : 0u;
                auto close_reply = nt4::EncodeWsFrame(
                    nt4::WsOpcode::kClose,
                    code_len ? ws_frame.payload.data() : nullptr, code_len,
                    /*masked=*/false);
                SendAllFd(c->fd, close_reply.data(), close_reply.size(), 100);
                c->dead = true;
              }
            }
          } catch (...) {
            c->dead = true;
          }
        }
      }
    }

    auto enqueue_video = [](WsClient& c, std::vector<uint8_t> bytes,
                            const std::string& cam_key) {
      constexpr size_t kMaxQueuedVideoFrames = 3;
      size_t vid_count = 0;
      for (const auto& f : c.tx_queue) {
        if (f.is_video) ++vid_count;
      }
      if (vid_count >= kMaxQueuedVideoFrames) {
        // Drop oldest unsent queued video frame (skipping index 0 if partially
        // transmitted) so slow clients never stall fast clients or bloat RAM.
        for (size_t idx = (c.tx_offset > 0 ? 1 : 0); idx < c.tx_queue.size();
             ++idx) {
          if (c.tx_queue[idx].is_video) {
            c.tx_queue.erase(c.tx_queue.begin() +
                             static_cast<std::ptrdiff_t>(idx));
            break;
          }
        }
      }
      c.tx_queue.push_back(
          WsClient::OutFrame{std::move(bytes), cam_key, true});
    };

    // 2. Push JSON state snapshots (every 2s or on mutation) and 500ms heartbeats
    std::optional<std::vector<uint8_t>> state_ws_frame;
    std::optional<std::vector<uint8_t>> heartbeat_ws_frame;
    for (auto& c : clients) {
      if (!c || c->dead) continue;
      const bool need_state =
          (c->last_state_version_sent != cur_state_ver) ||
          (now_ns - c->last_state_push_ns >= 2'000'000'000LL);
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
        c->tx_queue.push_back(WsClient::OutFrame{*state_ws_frame, {}, false});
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
        c->tx_queue.push_back(
            WsClient::OutFrame{*heartbeat_ws_frame, {}, false});
        c->last_heartbeat_ns = now_ns;
      }
    }

    // 3. Stream JPEG VIS2 packets per camera with primary vs thumbnail policy
    auto cams = SnapshotCameras();
    std::unordered_map<std::string, std::shared_ptr<CameraSlot>> cam_by_k;
    cam_by_k.reserve(cams.size());
    for (const auto& cam : cams) {
      cam_by_k[cam->stable_key] = cam;

      double primary_fps = 20.0;
      bool stream_enabled = true;
      {
        std::lock_guard lk(cam->mu);
        primary_fps = std::clamp(cam->config.stream.max_fps, 1.0, 60.0);
        stream_enabled = cam->config.stream.enabled;
        if (!stream_enabled) {
          cam->bitrate_tracker.Clear();
        }
      }
      if (!stream_enabled) continue;  // Zero video wire bandwidth when paused!

      const int64_t primary_interval_ns =
          static_cast<int64_t>(1e9 / primary_fps);
      const int64_t thumb_interval_ns =
          static_cast<int64_t>(1e9 / kThumbnailFps);

      std::vector<uint8_t> primary_ws, thumb_ws;
      uint64_t primary_seq = 0, thumb_seq = 0;
      bool primary_built = false, thumb_built = false;
      bool primary_fresh = false, thumb_fresh = false;

      for (auto& c : clients) {
        if (!c || c->dead) continue;
        const bool is_primary =
            (c->view == "detail" && c->selected_camera_key == cam->stable_key);
        const int64_t interval_ns =
            is_primary ? primary_interval_ns : thumb_interval_ns;
        const int64_t last_ns = c->last_sent_ns[cam->stable_key];
        if (now_ns - last_ns < interval_ns) {
          continue;
        }

        if (is_primary && !primary_built) {
          auto pkt = BuildVis2PacketForCamera(cam.get(), false, now_ns,
                                              primary_seq, primary_fresh);
          primary_ws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, pkt.data(),
                                          pkt.size(), false);
          primary_built = true;
        } else if (!is_primary && !thumb_built) {
          auto pkt = BuildVis2PacketForCamera(cam.get(), true, now_ns,
                                              thumb_seq, thumb_fresh);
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
        if (!is_fresh && (now_ns - last_ns < 500'000'000LL)) {
          continue;
        }

        enqueue_video(*c, ws_bytes, cam->stable_key);
        c->last_sent_ns[cam->stable_key] = now_ns;
        if (is_fresh) c->last_sent_seq[cam->stable_key] = cur_seq;
      }
    }

    // 4. Non-blocking per-client outbound flush + true multi-client bitrate metering
    for (auto& c : clients) {
      if (!c || c->dead) continue;
      while (!c->tx_queue.empty()) {
        auto& front = c->tx_queue.front();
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
          if (front.is_video && !front.camera_key.empty()) {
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
          }
        } else if (n < 0 && errno == EINTR) {
          continue;
        } else if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
          if (c->tx_stalled_since_ns == 0) {
            c->tx_stalled_since_ns = now_ns;
          } else if (now_ns - c->tx_stalled_since_ns > kWsSendStallTimeoutNs) {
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
    }
  }
}

bool VisionServer::SaveConfigLocked(std::string* error_out) {
  const auto cfg = BuildVisionConfigLocked();
  if (!SaveToFile(config_path_, cfg, error_out)) {
    return false;
  }
  saved_config_hash_ = ConfigContentHash(cfg);
  config_corrupt_dirty_ = false;
  config_load_error_.clear();
  std::vector<std::string> retained_warnings;
  for (const auto& cam : cameras_) {
    bool ext_valid = true;
    bool stages_valid = true;
    std::string stages_err;
    {
      std::lock_guard lk(cam->mu);
      ext_valid = cam->config.HasValidExtrinsics();
      stages_valid = cam->pipeline_stages_valid;
      stages_err = cam->pipeline_stages_error;
    }
    if (!ext_valid) {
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

void VisionServer::SyncNt4HealthLocked() const {
  if (!nt4_adapter_) return;
  std::vector<std::string> invalid_ext_cams;
  std::vector<std::string> stage_fault_cams;
  std::vector<std::string> healthy_cams;
  for (const auto& cam : cameras_) {
    std::lock_guard lk(cam->mu);
    if (!cam->config.enabled || cam->persisted_offline) continue;
    if (!cam->config.HasValidExtrinsics()) {
      invalid_ext_cams.push_back(cam->config.name);
    } else if (!cam->pipeline_stages_valid) {
      stage_fault_cams.push_back(cam->config.name);
    } else {
      healthy_cams.push_back(cam->config.name);
    }
  }
  nt4_adapter_->SetCameraHealthSets(std::move(invalid_ext_cams),
                                      std::move(stage_fault_cams),
                                      std::move(healthy_cams));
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

void VisionServer::ApplyFieldLayoutLocked(const FieldLayout& layout,
                                          const std::string& path,
                                          bool update_synthetic_sources) {
  layout_ = layout;
  layout_path_ = path;
  for (const auto& cam : cameras_) {
    if (!cam->runner) continue;
    if (auto pipe = cam->runner->pipeline()) {
      pipe->UpdateFieldLayout(layout_);
    }
    if (update_synthetic_sources) {
      cam->runner->WithSource([&](CameraSource* src) {
        if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
          syn->UpdateFieldLayout(layout_);
        }
      });
    }
  }
  if (nt4_adapter_) {
    nt4_adapter_->SetLayoutStatus(layout_load_error_.empty(),
                                  layout_load_error_, layout_.name,
                                  layout_.layout_version,
                                  layout_.layout_sha256());
  }
  BumpStateVersion();
}

bool VisionServer::ApplyImportedConfigLocked(const VisionConfig& imported,
                                             std::string* error,
                                             const nlohmann::json* raw_json) {
  // Pre-validate every camera's pipeline stages before mutating any live state
  // so a rejected stage configuration cannot corrupt the running server.
  for (const auto& cam : cameras_) {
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

  match_lock_ = imported.match_lock;
  disagreement_threshold_m_ = imported.disagreement_threshold_m;
  disagreement_threshold_deg_ = imported.disagreement_threshold_deg;

  if (!imported.field_layout_path.empty() &&
      imported.field_layout_path != layout_path_) {
    FieldLayout fl;
    std::string rpath, err;
    if (LoadPresetFieldLayout(imported.field_layout_path, &fl, &rpath, &err)) {
      layout_load_error_.clear();
      ApplyFieldLayoutLocked(fl, rpath, true);
    }
  }

  if (nt4_adapter_) {
    auto nt_cfg = Nt4ConfigFromSettings(imported.nt4);
    const bool replay_mode = !config_.replay_dir.empty();
    nt_cfg.demo_mode = config_.demo_mode && !replay_mode;
    nt_cfg.replay_mode = replay_mode;
    if (replay_mode && !config_.replay_publish_nt) {
      nt_cfg.enabled = false;
    }
    nt_cfg.clock_fn = config_.clock_fn;
    PopulateNt4LayoutFieldsLocked(nt_cfg);
    nt4_adapter_->Reconfigure(nt_cfg);
    if (nt_cfg.enabled) {
      nt4_adapter_->Start();
    } else {
      nt4_adapter_->Stop();
    }
  }

  for (const auto& cam : cameras_) {
    auto it = imported.cameras.find(cam->stable_key);
    if (it == imported.cameras.end()) continue;
    const auto& src = it->second;

    bool json_has_ext_or_flag = true;
    if (raw_json && raw_json->is_object() && raw_json->contains("cameras") &&
        (*raw_json)["cameras"].is_object() &&
        (*raw_json)["cameras"].contains(cam->stable_key)) {
      const auto& jc = (*raw_json)["cameras"][cam->stable_key];
      json_has_ext_or_flag =
          jc.is_object() &&
          (jc.contains("extrinsics") || jc.contains("extrinsics_valid"));
    }

    std::optional<CameraExtrinsics> next_ext;
    std::optional<nlohmann::json> next_raw_invalid_ext;
    std::string next_ext_error;
    {
      std::lock_guard lk(cam->mu);
      if (src.HasValidExtrinsics()) {
        next_ext = src.extrinsics;
        next_raw_invalid_ext.reset();
        next_ext_error.clear();
      } else if (json_has_ext_or_flag) {
        next_ext = std::nullopt;
        next_raw_invalid_ext = src.raw_invalid_extrinsics;
        next_ext_error = src.extrinsics_error.empty()
                             ? std::string("mount extrinsics absent")
                             : src.extrinsics_error;
      } else if (cam->config.HasValidExtrinsics()) {
        next_ext = cam->config.extrinsics;
        next_raw_invalid_ext.reset();
        next_ext_error.clear();
      } else {
        next_ext = std::nullopt;
        next_raw_invalid_ext = cam->config.raw_invalid_extrinsics;
        next_ext_error = cam->config.extrinsics_error;
      }
    }

    bool was_enabled = false;
    bool stages_changed = false;
    {
      std::lock_guard lk(cam->mu);
      stages_changed = !cam->pipeline_stages_valid ||
                       (src.pipeline_stages != cam->config.pipeline_stages);
    }
    if (cam->runner) {
      if (auto pipe = cam->runner->pipeline()) {
        if (stages_changed) {
          std::string stage_err;
          if (!pipe->ConfigureStagesFromSpecs(src.pipeline_stages, &stage_err)) {
            if (error) {
              *error = "camera '" + cam->stable_key + "': " +
                       (stage_err.empty() ? "invalid pipeline_stages" : stage_err);
            }
            return false;
          }
        }
        pipe->UpdateDetectorSettings(src.detector);
        pipe->UpdateExtrinsics(next_ext);
        pipe->UpdateLatencyOffsetMs(src.latency_offset_ms);
      }
    }
    {
      std::lock_guard lk(cam->mu);
      was_enabled = cam->config.enabled;
      cam->config = src;
      cam->config.stable_key = cam->stable_key;
      cam->config.extrinsics = next_ext;
      cam->config.raw_invalid_extrinsics = next_raw_invalid_ext;
      cam->config.extrinsics_error = next_ext_error;
      cam->config.pipeline_stages_valid = true;
      cam->config.pipeline_stages_error.clear();
      cam->config.raw_invalid_pipeline_stages.reset();
      cam->pipeline_stages_valid = true;
      cam->pipeline_stages_error.clear();
    }
    if (cam->runner) {
      cam->runner->SetEnabled(src.enabled);
      cam->runner->WithSource([&](CameraSource* csrc) {
        if (csrc) {
          csrc->SetMode(src.requested_mode);
          csrc->SetControls(src.controls);
          if (src.enabled && !was_enabled) {
            csrc->Start();
          } else if (!src.enabled && was_enabled) {
            csrc->Stop();
          }
        }
        if (auto* syn = dynamic_cast<SyntheticCameraSource*>(csrc)) {
          if (HasValidExtrinsics(next_ext)) {
            syn->UpdateExtrinsics(*next_ext);
          }
          if (const auto* cal = src.FindUsableCalibration(
                  src.requested_mode.width, src.requested_mode.height)) {
            syn->UpdateCameraModel(cal->camera_model);
          }
        }
      });
    }
    SyncCameraCalibrationState(cam.get());
    ClearPipelineStagesWarningsLocked(cam->stable_key);
    {
      const std::string cal_prefix =
          "cameras[" + cam->stable_key + "].calibrations[";
      config_warnings_.erase(
          std::remove_if(config_warnings_.begin(), config_warnings_.end(),
                         [&](const std::string& w) {
                           return w.rfind(cal_prefix, 0) == 0;
                         }),
          config_warnings_.end());
      for (const auto& [res_key, cal] : src.calibrations) {
        if (cal.quality_label == "Unknown" || cal.reproj_error_px < 0.0) {
          config_warnings_.push_back(
              cal_prefix + res_key +
              "] has unknown RMS reprojection error; verify accuracy before "
              "competition");
        }
      }
    }
    if (HasValidExtrinsics(next_ext)) {
      ClearExtrinsicsWarningsLocked(cam->stable_key);
    } else {
      const std::string prefix = "cameras[" + cam->stable_key + "].extrinsics";
      bool has_w = false;
      for (const auto& w : config_warnings_) {
        if (w.rfind(prefix, 0) == 0) {
          has_w = true;
          break;
        }
      }
      if (!has_w) {
        config_warnings_.push_back(prefix + "_valid is false; marked invalid");
      }
    }
  }
  SyncNt4HealthLocked();
  BumpStateVersion();
  return true;
}

void VisionServer::ClearFaultScenarioLocked() {
  health_monitor_.ClearSimulatedOverrides();
  for (const auto& cam : cameras_) {
    if (cam->runner) {
      cam->runner->WithSource([](CameraSource* src) {
        if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
          syn->ClearFaultInjection();
        }
      });
    }
    std::lock_guard lk(cam->mu);
    cam->port_swapped = false;
  }

  if (fault_backup_.active) {
    if (fault_backup_.nt4_modified && nt4_adapter_) {
      PopulateNt4LayoutFieldsLocked(fault_backup_.nt4_config);
      nt4_adapter_->Reconfigure(fault_backup_.nt4_config);
      if (fault_backup_.nt4_config.enabled) {
        nt4_adapter_->Start();
      } else {
        nt4_adapter_->Stop();
      }
      SyncNt4HealthLocked();
    }
    if (!fault_backup_.cal_camera_key.empty() &&
        fault_backup_.saved_calibration.has_value()) {
      auto it = camera_by_key_.find(fault_backup_.cal_camera_key);
      if (it != camera_by_key_.end()) {
        {
          std::lock_guard lk(it->second->mu);
          it->second->config.calibrations[fault_backup_.cal_res_key] =
              *fault_backup_.saved_calibration;
        }
        SyncCameraCalibrationState(it->second.get());
      }
    }
    for (const auto& [ckey, ctrl] : fault_backup_.saved_controls) {
      auto it = camera_by_key_.find(ckey);
      if (it != camera_by_key_.end()) {
        {
          std::lock_guard lk(it->second->mu);
          it->second->config.controls = ctrl;
        }
        if (it->second->runner) {
          it->second->runner->WithSource([&](CameraSource* src) {
            if (src) src->SetControls(ctrl);
          });
        }
      }
    }
    fault_backup_ = FaultBackup{};
  }
  active_fault_scenario_ = "none";
  active_fault_camera_.clear();
  BumpStateVersion();
}

bool VisionServer::ApplyFaultScenario(const std::string& scenario,
                                      const std::string& camera_key,
                                      int* http_status,
                                      std::string* error) {
  if (!config_.demo_mode || !config_.replay_dir.empty()) {
    if (http_status) *http_status = 403;
    if (error) {
      *error = "Fault simulation is disabled in live/replay mode.";
    }
    return false;
  }

  std::lock_guard lock(config_mu_);
  if (match_lock_) {
    if (http_status) *http_status = 423;
    if (error) *error = "Match Lock is active.";
    return false;
  }

  ClearFaultScenarioLocked();

  if (scenario.empty() || scenario == "none") {
    if (http_status) *http_status = 200;
    return true;
  }

  std::shared_ptr<CameraSlot> target;
  if (!camera_key.empty()) {
    auto it = camera_by_key_.find(camera_key);
    if (it != camera_by_key_.end()) {
      target = it->second;
    } else {
      for (const auto& c : cameras_) {
        std::lock_guard lk(c->mu);
        if (c->config.name == camera_key) {
          target = c;
          break;
        }
      }
    }
    if (!target) {
      if (http_status) *http_status = 400;
      if (error) *error = "Unknown camera_key: " + camera_key;
      return false;
    }
  } else if (!cameras_.empty()) {
    target = cameras_[0];
  }

  auto require_target = [&]() -> bool {
    if (!target) {
      if (http_status) *http_status = 400;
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

  if (scenario == "unplug") {
    if (!require_target()) return false;
    with_syn(target, [](SyntheticCameraSource& syn) {
      SyntheticFaultInjection fi;
      fi.os_fault = CameraFault::kBusDropped;
      fi.freeze_frames = true;
      fi.fault_message = "USB camera unplugged / dropped off the bus.";
      syn.SetFaultInjection(fi);
    });
    active_fault_camera_ = target->stable_key;
  } else if (scenario == "swap_ports") {
    if (cameras_.size() < 2) {
      if (http_status) *http_status = 400;
      if (error) *error = "swap_ports requires at least 2 cameras";
      return false;
    }
    auto c0 = cameras_[0];
    auto c1 = cameras_[1];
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
    active_fault_camera_ = c0->stable_key;
  } else if (scenario == "half_fps") {
    if (!require_target()) return false;
    with_syn(target, [](SyntheticCameraSource& syn) {
      SyntheticFaultInjection fi;
      fi.fps_multiplier = 0.5;
      syn.SetFaultInjection(fi);
    });
    active_fault_camera_ = target->stable_key;
  } else if (scenario == "ignore_exposure") {
    if (!require_target()) return false;
    fault_backup_.active = true;
    CameraControls forced_ctrl;
    {
      std::lock_guard lk(target->mu);
      fault_backup_.saved_controls[target->stable_key] = target->config.controls;
      target->config.controls.auto_exposure = false;
      target->config.controls.exposure_ms = 4.0;
      forced_ctrl = target->config.controls;
    }
    if (target->runner) {
      target->runner->WithSource([&](CameraSource* src) {
        if (src) src->SetControls(forced_ctrl);
        if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
          SyntheticFaultInjection fi;
          fi.ignore_manual_exposure = true;
          fi.manual_exposure_supported = false;
          fi.forced_actual_exposure_ms = 16.6;
          syn->SetFaultInjection(fi);
        }
      });
    }
    active_fault_camera_ = target->stable_key;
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
    active_fault_camera_ = target->stable_key;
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
    active_fault_camera_ = target->stable_key;
  } else if (scenario == "robot_offline") {
    fault_backup_.active = true;
    fault_backup_.nt4_config = nt4_adapter_->GetConfig();
    fault_backup_.nt4_modified = true;
    auto cfg = fault_backup_.nt4_config;
    cfg.enabled = true;
    cfg.server_host.clear();
    cfg.team_number = cfg.team_number > 0 ? cfg.team_number : 5687;
    cfg.server_port = 5810;
    nt4_adapter_->Reconfigure(cfg);
    nt4_adapter_->Start();
  } else if (scenario == "wrong_team") {
    fault_backup_.active = true;
    fault_backup_.nt4_config = nt4_adapter_->GetConfig();
    fault_backup_.nt4_modified = true;
    auto cfg = fault_backup_.nt4_config;
    cfg.enabled = true;
    cfg.server_host.clear();
    cfg.team_number = 9999;
    cfg.server_port = 5810;
    nt4_adapter_->Reconfigure(cfg);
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
    {
      std::lock_guard lk(target->mu);
      const uint32_t w =
          neg.width > 0 ? neg.width : target->config.requested_mode.width;
      const uint32_t h =
          neg.height > 0 ? neg.height : target->config.requested_mode.height;
      rkey = CameraConfigEntry::ResolutionKey(w, h);
      fault_backup_.active = true;
      fault_backup_.cal_camera_key = target->stable_key;
      fault_backup_.cal_res_key = rkey;
      auto it = target->config.calibrations.find(rkey);
      if (it != target->config.calibrations.end()) {
        fault_backup_.saved_calibration = it->second;
        target->config.calibrations.erase(it);
      }
    }
    SyncCameraCalibrationState(target.get());
    active_fault_camera_ = target->stable_key;
  } else if (scenario == "wrong_layout") {
    for (const auto& cam : cameras_) {
      with_syn(cam, [](SyntheticCameraSource& syn) {
        SyntheticFaultInjection fi;
        fi.inject_unknown_tags = true;
        fi.unknown_tag_id_offset = 50;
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
    active_fault_camera_ = target->stable_key;
  } else if (scenario == "pose_disagree") {
    auto perturb =
        (!camera_key.empty() && target)
            ? target
            : (cameras_.size() >= 2 ? cameras_[1] : target);
    if (!perturb) {
      if (http_status) *http_status = 400;
      if (error) *error = "No camera available for pose_disagree";
      return false;
    }
    with_syn(perturb, [](SyntheticCameraSource& syn) {
      SyntheticFaultInjection fi;
      fi.inject_extrinsics_offset = true;
      fi.extrinsics_offset =
          CameraExtrinsics::FromXyzYprDeg(0.65, 0.28, 0.0, 18.0, 0.0, 0.0);
      syn.SetFaultInjection(fi);
    });
    active_fault_camera_ = perturb->stable_key;
  } else if (scenario == "reboot_mid_match") {
    health_monitor_.SetSimulatedReboot(true, 18.0, 4.0);
  } else {
    if (http_status) *http_status = 400;
    if (error) *error = "Unknown fault scenario: " + scenario;
    return false;
  }

  active_fault_scenario_ = scenario;
  BumpStateVersion();
  if (http_status) *http_status = 200;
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
      SendJson(cfd, 400, {{"error", e.what()}});
    }
  } catch (...) {
    if (!transferred_to_ws) {
      SendJson(cfd, 400, {{"error", "malformed HTTP request"}});
    }
  }
}

void VisionServer::HandleHttpClientImpl(int cfd, std::string pre_read_req,
                                        bool& fd_transferred_to_ws) {
  if (stopping_.load(std::memory_order_acquire)) return;

  timeval rcv_tv{.tv_sec = 2, .tv_usec = 0};
  timeval snd_tv{.tv_sec = 5, .tv_usec = 0};
  ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &rcv_tv, sizeof(rcv_tv));
  ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &snd_tv, sizeof(snd_tv));
  if (config_.http_send_buf_bytes > 0) {
    int sndbuf = config_.http_send_buf_bytes;
    ::setsockopt(cfd, SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
  }

  std::string req = std::move(pre_read_req);
  char buf[4096];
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

  const std::string cl_str =
      ExtractHeader(req.substr(0, header_end + 2), "Content-Length");
  size_t content_len = 0;
  if (!cl_str.empty()) {
    try {
      content_len = std::min<size_t>(std::stoul(cl_str), kMaxHttpBodyBytes);
    } catch (...) {
    }
  }
  while (req.size() < header_end + 4 + content_len) {
    if (stopping_.load(std::memory_order_acquire)) return;
    const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    req.append(buf, static_cast<size_t>(n));
  }

  const std::string body = req.substr(
      header_end + 4, std::min(content_len, req.size() - (header_end + 4)));
  const auto first_line_end = req.find("\r\n");
  const std::string first_line = req.substr(0, first_line_end);
  std::istringstream fls(first_line);
  std::string method, raw_target;
  fls >> method >> raw_target;
  const auto qpos = raw_target.find('?');
  const std::string path =
      (qpos == std::string::npos) ? raw_target : raw_target.substr(0, qpos);
  const std::string query =
      (qpos == std::string::npos) ? std::string() : raw_target.substr(qpos + 1);

  if (!IsValidUtf8String(raw_target) || !IsValidUtf8String(path) ||
      !IsValidUtf8String(UrlDecode(path))) {
    SendJson(cfd, 400, {{"error", "invalid UTF-8 in request URI"}});
    return;
  }

  const std::string hdr_block = req.substr(0, header_end + 2);
  const std::string origin = ExtractHeader(hdr_block, "Origin");
  const std::string host = ExtractHeader(hdr_block, "Host");

  const bool is_mutating =
      (method == "POST" || method == "DELETE" || method == "PUT" ||
       method == "PATCH");
  const bool is_api_or_ws =
      (path == "/ws" || path == "/api" || path.rfind("/api/", 0) == 0);

  if ((method == "OPTIONS" || is_mutating || is_api_or_ws) &&
      !IsAllowedHostHeader(host, cfd)) {
    SendJson(cfd, 403, {{"error", "forbidden Host header"}});
    return;
  }

  if (method == "OPTIONS") {
    if (!origin.empty() && !IsSameOrigin(origin, host)) {
      SendJson(cfd, 403, {{"error", "cross-origin request forbidden"}});
      return;
    }
    std::string cors_hdrs;
    if (!origin.empty()) {
      cors_hdrs = "Access-Control-Allow-Origin: " + origin +
                  "\r\nVary: Origin\r\n"
                  "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
                  "Access-Control-Allow-Headers: Content-Type\r\n";
    }
    SendHttpResponse(cfd, 204, "text/plain", nullptr, 0, cors_hdrs);
    return;
  }

  if ((is_mutating || path == "/ws") && !origin.empty() &&
      !IsSameOrigin(origin, host)) {
    SendJson(cfd, 403, {{"error", "cross-origin request forbidden"}});
    return;
  }

  // WebSocket upgrade at /ws
  if (path == "/ws") {
    {
      std::lock_guard lock(ws_mu_);
      if (ws_clients_.size() >= kMaxWsClients) {
        SendJson(cfd, 503, {{"error", "too many websocket clients"}});
        return;
      }
    }
    const std::string ws_key = ExtractHeader(hdr_block, "Sec-WebSocket-Key");
    if (ws_key.empty()) {
      SendJson(cfd, 400, {{"error", "missing Sec-WebSocket-Key"}});
      return;
    }
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " +
        nt4::ComputeWebSocketAcceptKey(ws_key) + "\r\n\r\n";
    if (!SendAllFd(cfd, reinterpret_cast<const uint8_t*>(resp.data()),
                   resp.size())) {
      return;
    }
    const int flags = ::fcntl(cfd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(cfd, F_SETFL, flags | O_NONBLOCK);

    auto client = std::make_shared<WsClient>();
    client->fd = cfd;
    client->view = "overview";
    client->last_heartbeat_ns = NowNs();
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
      if (ws_clients_.size() >= kMaxWsClients) {
        return;
      }
      ws_clients_.push_back(std::move(client));
      fd_transferred_to_ws = true;
    }
    return;  // Socket now owned by ws_clients_
  }

  // ---- Primary State & Legacy Read Endpoints ----
  if (method == "GET" && path == "/api/state") {
    SendJson(cfd, 200, BuildAppSnapshotJson());
    return;
  }

  if (method == "GET" && path == "/api/status") {
    const auto s = BuildLegacyStatusJson();
    SendHttpResponse(cfd, 200, "application/json; charset=utf-8",
                     reinterpret_cast<const uint8_t*>(s.data()), s.size());
    return;
  }

  if (method == "GET" && path == "/api/cameras") {
    const auto s = BuildLegacyCamerasJson();
    SendHttpResponse(cfd, 200, "application/json; charset=utf-8",
                     reinterpret_cast<const uint8_t*>(s.data()), s.size());
    return;
  }

  if (method == "POST" && path == "/api/cameras/rescan") {
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        return;
      }
    }
    if (stopping_.load(std::memory_order_acquire)) return;
    RescanLiveCameras(/*force_reopen=*/true);
    if (stopping_.load(std::memory_order_acquire)) return;
    SendJson(cfd, 200, BuildAppSnapshotJson());
    return;
  }

  // ---- Persistence, Export, Import, Match Lock ----
  if (method == "GET" && path == "/api/config/export") {
    std::string json_str;
    {
      std::lock_guard lock(config_mu_);
      json_str = ExportJsonString(BuildVisionConfigLocked(), 2);
    }
    SendHttpResponse(
        cfd, 200, "application/json; charset=utf-8",
        reinterpret_cast<const uint8_t*>(json_str.data()), json_str.size(),
        "Content-Disposition: attachment; filename=\"vision-config.json\"\r\n");
    return;
  }

  if (method == "POST" && path == "/api/config/save") {
    std::string err;
    bool ok = false;
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        return;
      }
      ok = SaveConfigLocked(&err);
    }
    if (!ok) {
      SendJson(cfd, 500,
               {{"error", err.empty() ? "failed to save config" : err}});
    } else {
      BumpStateVersion();
      SendJson(cfd, 200, BuildAppSnapshotJson());
    }
    return;
  }

  if (method == "POST" && path == "/api/config/import") {
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        return;
      }
    }
    try {
      const auto j = nlohmann::json::parse(body);
      VisionConfig imported;
      std::string err;
      if (!ImportJson(j, &imported, &err)) {
        SendJson(cfd, 400, {{"error", err}});
        return;
      }
      {
        std::lock_guard lock(config_mu_);
        if (!ApplyImportedConfigLocked(imported, &err, &j)) {
          SendJson(cfd, 400, {{"error", err}});
          return;
        }
      }
      SendJson(cfd, 200, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, 400, {{"error", e.what()}});
    }
    return;
  }

  if (method == "POST" && path == "/api/config/match-lock") {
    try {
      const auto j = body.empty() ? nlohmann::json::object()
                                  : nlohmann::json::parse(body);
      if (!j.contains("locked") || !j["locked"].is_boolean()) {
        SendJson(cfd, 400, {{"error", "expected boolean field 'locked'"}});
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
        int auth_status = 403;
        std::string auth_err;
        if (!EvaluateMatchLockAuth(is_loopback, tok_copy, header_tok, j,
                                   &auth_status, &auth_err)) {
          SendJson(cfd, auth_status, {{"error", auth_err}});
          return;
        }
      }
      {
        std::lock_guard lock(config_mu_);
        match_lock_ = target_locked;
      }
      BumpStateVersion();
      SendJson(cfd, 200, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, 400, {{"error", e.what()}});
    }
    return;
  }

  // ---- NT4, Field Layout, Fusion, Fault Simulation ----
  if (method == "POST" && path == "/api/nt4") {
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        return;
      }
    }
    try {
      const auto j = nlohmann::json::parse(body);
      const bool replay_mode = !config_.replay_dir.empty();
      if (replay_mode && !config_.replay_publish_nt &&
          j.contains("enabled") && j["enabled"].is_boolean() &&
          j["enabled"].get<bool>()) {
        SendJson(cfd, 400,
                 {{"error",
                   "NT4 publishing is disabled during replay; restart with "
                   "--replay-publish-nt to opt in"}});
        return;
      }
      auto cfg = nt4_adapter_->GetConfig();
      if (j.contains("enabled")) cfg.enabled = j["enabled"].get<bool>();
      if (replay_mode && !config_.replay_publish_nt) {
        cfg.enabled = false;
      }
      if (j.contains("server_host")) {
        cfg.server_host = j["server_host"].get<std::string>();
      }
      if (j.contains("server_port")) {
        cfg.server_port = j["server_port"].get<uint16_t>();
      }
      if (j.contains("team_number")) {
        cfg.team_number = j["team_number"].get<int>();
      }
      if (j.contains("table_prefix")) {
        cfg.table_prefix = j["table_prefix"].get<std::string>();
      }
      if (j.contains("publish_detections_json")) {
        cfg.publish_detections_json = j["publish_detections_json"].get<bool>();
      }
      if (j.contains("gyro_rotation2d_topic")) {
        cfg.gyro_rotation2d_topic =
            j["gyro_rotation2d_topic"].get<std::string>();
      }
      cfg.demo_mode = config_.demo_mode && !replay_mode;
      cfg.replay_mode = replay_mode;
      cfg.clock_fn = config_.clock_fn;
      {
        std::lock_guard lock(config_mu_);
        PopulateNt4LayoutFieldsLocked(cfg);
      }
      nt4_adapter_->Reconfigure(cfg);
      {
        std::lock_guard lock(config_mu_);
        SyncNt4HealthLocked();
      }
      if (cfg.enabled) {
        nt4_adapter_->Start();
      } else {
        nt4_adapter_->Stop();
      }
      BumpStateVersion();
      SendJson(cfd, 200, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, 400, {{"error", e.what()}});
    }
    return;
  }

  if (method == "POST" && path == "/api/fusion") {
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        return;
      }
    }
    try {
      const auto j = nlohmann::json::parse(body);
      {
        std::lock_guard lock(config_mu_);
        if (j.contains("disagreement_threshold_m")) {
          disagreement_threshold_m_ = std::clamp(
              j["disagreement_threshold_m"].get<double>(), 0.02, 5.0);
        }
        if (j.contains("disagreement_threshold_deg")) {
          disagreement_threshold_deg_ = std::clamp(
              j["disagreement_threshold_deg"].get<double>(), 0.5, 90.0);
        }
      }
      BumpStateVersion();
      SendJson(cfd, 200, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, 400, {{"error", e.what()}});
    }
    return;
  }

  if (method == "POST" && path == "/api/layout") {
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        return;
      }
    }
    try {
      const auto j = nlohmann::json::parse(body);
      FieldLayout new_layout;
      std::string new_path;
      std::string err;
      bool ok = false;
      if (j.contains("preset") && j["preset"].is_string()) {
        ok = LoadPresetFieldLayout(j["preset"].get<std::string>(), &new_layout,
                                   &new_path, &err);
      } else if (j.contains("json")) {
        std::string raw_json = j["json"].is_string()
                                   ? j["json"].get<std::string>()
                                   : j["json"].dump();
        ok = LoadFieldLayoutFromJson(raw_json, 0.1651, &new_layout, &err);
        if (ok) {
          if (j.contains("name") && j["name"].is_string() &&
              !j["name"].get<std::string>().empty()) {
            new_layout.name = j["name"].get<std::string>();
          }
          const auto custom_p = CustomLayoutPath();
          std::string werr;
          if (WriteAtomicallyToFile(custom_p, raw_json, &werr)) {
            new_path = custom_p.string();
          } else {
            new_path = "custom:" + new_layout.name;
          }
        }
      } else if (j.contains("field-tags") || j.contains("tags")) {
        ok = LoadFieldLayoutFromJson(body, 0.1651, &new_layout, &err);
        if (ok) {
          const auto custom_p = CustomLayoutPath();
          std::string werr;
          if (WriteAtomicallyToFile(custom_p, body, &werr)) {
            new_path = custom_p.string();
          } else {
            new_path = "custom:" + new_layout.name;
          }
        }
      } else {
        err = "Expected 'preset' or 'json' field layout payload";
      }

      if (!ok) {
        SendJson(cfd, 400, {{"error", err}});
        return;
      }
      {
        std::lock_guard lock(config_mu_);
        layout_load_error_.clear();
        ApplyFieldLayoutLocked(new_layout, new_path, true);
      }
      SendJson(cfd, 200, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, 400, {{"error", e.what()}});
    }
    return;
  }

  if (method == "POST" && path == "/api/sim/fault") {
    try {
      const auto j = body.empty() ? nlohmann::json::object()
                                  : nlohmann::json::parse(body);
      const std::string scenario = j.value("scenario", std::string("none"));
      const std::string cam_key = j.value("camera_key", std::string(""));
      int status = 200;
      std::string err;
      if (!ApplyFaultScenario(scenario, cam_key, &status, &err)) {
        if (status == 423) {
          SendMatchLocked(cfd);
        } else {
          SendJson(cfd, status, {{"error", err}});
        }
        return;
      }
      SendJson(cfd, 200, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, 400, {{"error", e.what()}});
    }
    return;
  }

  // ---- Per-Camera Routes (/api/cameras/<stable_key>[/...]) ----
  std::string cam_key, cam_suffix;
  if (ParseCameraRoute(path, cam_key, cam_suffix)) {
    if (method == "DELETE" && cam_suffix.empty()) {
      int status = 200;
      std::string err;
      if (!DeleteCameraSlot(cam_key, &status, &err)) {
        if (status == 423) {
          SendMatchLocked(cfd);
        } else {
          SendJson(cfd, status, {{"error", err}});
        }
        return;
      }
      SendJson(cfd, 200, BuildAppSnapshotJson());
      return;
    }

    auto cam = FindCamera(cam_key);
    if (!cam) {
      SendJson(cfd, 404, {{"error", "Camera not found: " + cam_key}});
      return;
    }

    if (method == "GET" && cam_suffix == "/calibrate/export") {
      const auto params = ParseQueryParams(query);
      std::string fmt = "opencv";
      if (auto it = params.find("format"); it != params.end()) {
        fmt = it->second;
      }
      if (fmt != "opencv" && fmt != "photonvision") {
        SendJson(cfd, 400,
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
        SendJson(cfd, 400,
                 {{"error", "Both width and height query params are required"}});
        return;
      }
      if (wit != params.end()) {
        if (!ParsePositiveUint32Strict(wit->second, &w) ||
            !ParsePositiveUint32Strict(hit->second, &h)) {
          SendJson(cfd, 400,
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
        SendJson(cfd, 404,
                 {{"error", "No calibration found for resolution " +
                                CameraConfigEntry::ResolutionKey(w, h)}});
        return;
      }
      const nlohmann::json out_json =
          (fmt == "photonvision")
              ? ExportPhotonVisionCalibrationJson(*rec_copy)
              : ExportOpenCvCalibrationJson(*rec_copy);
      SendJson(cfd, 200, out_json);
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
        SendJson(cfd, 503, {{"error", "no frame available yet"}});
      } else {
        SendHttpResponse(cfd, 200, "image/bmp", bmp.data(), bmp.size(), "",
                         &stopping_);
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/identify") {
      {
        std::lock_guard lk(cam->mu);
        cam->identify_until_ns = NowNs() + kIdentifyPulseDurationNs;
      }
      BumpStateVersion();
      SendJson(cfd, 200, BuildAppSnapshotJson());
      return;
    }

    if (method == "POST" && cam_suffix == "/snapshot") {
      {
        std::lock_guard lock(config_mu_);
        if (match_lock_) {
          SendMatchLocked(cfd);
          return;
        }
      }
      bool ok = false;
      std::shared_ptr<const Frame> frame_copy;
      FrameResult res_copy;
      std::optional<Pose2d> truth_copy;
      {
        std::lock_guard lk(cam->mu);
        if (cam->latest_frame && cam->latest_frame->holds_image() && recorder_) {
          frame_copy = cam->latest_frame;
          res_copy = cam->latest_result;
          truth_copy = cam->latest_truth;
        }
      }
      if (frame_copy && recorder_ && cam->runner && cam->runner->pipeline()) {
        ok = recorder_->WriteNow(*frame_copy, res_copy,
                                 cam->runner->pipeline()->GetConfigSnapshot(),
                                 "sampled", truth_copy);
      }
      SendJson(cfd, ok ? 200 : 500,
               {{"saved", ok},
                {"frames_written", recorder_ ? recorder_->frames_written() : 0}});
      return;
    }

    // All remaining camera routes mutate configuration / calibration -> Match Lock!
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        return;
      }
    }

    if (method == "POST" && cam_suffix == "/config") {
      try {
        const auto j = nlohmann::json::parse(body);
        if (!j.is_object()) {
          SendJson(cfd, 400, {{"error", "config patch must be a JSON object"}});
          return;
        }
        if (j.contains("distortion_model")) {
          SendJson(
              cfd, 400,
              {{"error",
                "distortion_model cannot be changed directly via /config; use "
                "/calibrate/start + /calibrate/solve, /api/config/import, or "
                "/copy-from"}});
          return;
        }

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
        std::string val_err;

        if (j.contains("name")) {
          if (!j["name"].is_string() || j["name"].get<std::string>().empty()) {
            SendJson(cfd, 400, {{"error", "camera.name must be a non-empty string"}});
            return;
          }
          const auto nm = j["name"].get<std::string>();
          if (nm != candidate.name) {
            candidate.name = nm;
            name_changed = true;
          }
        }
        if (j.contains("enabled")) {
          if (!j["enabled"].is_boolean()) {
            SendJson(cfd, 400, {{"error", "camera.enabled must be boolean"}});
            return;
          }
          const bool en = j["enabled"].get<bool>();
          enabled_changed = (en != candidate.enabled);
          candidate.enabled = en;
        }
        if (j.contains("requested_mode")) {
          if (cal_active) {
            SendJson(cfd, 409,
                     {{"error",
                       "Cannot change requested_mode while calibration "
                       "session is active"}});
            return;
          }
          if (!CameraModeFromJson(j["requested_mode"], &candidate.requested_mode,
                                  &val_err)) {
            SendJson(cfd, 400, {{"error", val_err}});
            return;
          }
          mode_changed = true;
        }
        if (j.contains("controls")) {
          if (!CameraControlsFromJson(j["controls"], &candidate.controls,
                                      &val_err)) {
            SendJson(cfd, 400, {{"error", val_err}});
            return;
          }
          controls_changed = true;
        }
        if (j.contains("detector")) {
          if (!j["detector"].is_object()) {
            SendJson(cfd, 400, {{"error", "camera.detector must be a JSON object"}});
            return;
          }
          candidate.detector.ApplyJsonPatch(j["detector"]);
          detector_changed = true;
        } else if (j.contains("min_decision_margin") ||
                   j.contains("quad_decimate") || j.contains("backend") ||
                   j.contains("family")) {
          candidate.detector.ApplyJsonPatch(j);
          detector_changed = true;
        }
        if (j.contains("pipeline_stages")) {
          if (!j["pipeline_stages"].is_array()) {
            SendJson(cfd, 400,
                     {{"error", "camera.pipeline_stages must be a JSON array"}});
            return;
          }
          if (j["pipeline_stages"].size() > kMaxPipelineStages) {
            SendJson(cfd, 400,
                     {{"error", "camera.pipeline_stages exceeds maximum of " +
                                    std::to_string(kMaxPipelineStages) +
                                    " stages"}});
            return;
          }
          std::vector<PipelineStageSpec> next_stages;
          next_stages.reserve(j["pipeline_stages"].size());
          for (size_t i = 0; i < j["pipeline_stages"].size(); ++i) {
            PipelineStageSpec spec;
            std::string stage_err;
            if (!PipelineStageSpecFromJson(j["pipeline_stages"][i], &spec,
                                           &stage_err)) {
              SendJson(cfd, 400,
                       {{"error", "camera.pipeline_stages[" +
                                      std::to_string(i) + "]: " + stage_err}});
              return;
            }
            next_stages.push_back(std::move(spec));
          }
          if (!HasEnabledAprilTagStage(next_stages)) {
            SendJson(
                cfd, 400,
                {{"error",
                  "camera.pipeline_stages must include at least one enabled "
                  "'apriltag' stage"}});
            return;
          }
          candidate.pipeline_stages = std::move(next_stages);
          stages_changed = true;
        }
        if (j.contains("stream")) {
          if (!StreamSettingsFromJson(j["stream"], &candidate.stream, &val_err)) {
            SendJson(cfd, 400, {{"error", val_err}});
            return;
          }
        }
        if (j.contains("extrinsics")) {
          if (!ApplyCameraExtrinsicsUpdate(j["extrinsics"], &candidate,
                                           &val_err)) {
            SendJson(cfd, 400, {{"error", val_err}});
            return;
          }
          extrinsics_changed = true;
        }
        if (j.contains("extrinsics_valid")) {
          if (!j["extrinsics_valid"].is_boolean()) {
            SendJson(cfd, 400,
                     {{"error", "camera.extrinsics_valid must be boolean"}});
            return;
          }
          if (j["extrinsics_valid"].get<bool>() !=
              candidate.HasValidExtrinsics()) {
            SendJson(cfd, 400,
                     {{"error",
                       "camera.extrinsics_valid is computed from extrinsics "
                       "and cannot be set directly"}});
            return;
          }
        }
        if (j.contains("latency_offset_ms")) {
          if (!j["latency_offset_ms"].is_number() ||
              !std::isfinite(j["latency_offset_ms"].get<double>())) {
            SendJson(cfd, 400,
                     {{"error", "camera.latency_offset_ms must be a finite number"}});
            return;
          }
          candidate.latency_offset_ms = std::clamp(
              j["latency_offset_ms"].get<double>(), -500.0, 500.0);
          latency_changed = true;
        }

        auto pipe = cam->runner ? cam->runner->pipeline() : nullptr;
        if (stages_changed && pipe) {
          std::string stage_err;
          if (!pipe->ConfigureStagesFromSpecs(candidate.pipeline_stages,
                                              &stage_err)) {
            SendJson(cfd, 400,
                     {{"error", stage_err.empty()
                                    ? "invalid pipeline_stages configuration"
                                    : stage_err}});
            return;
          }
        }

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
          if (!candidate.stream.enabled) {
            cam->bitrate_tracker.Clear();
          }
        }

        if (j.contains("demo_objects_enabled") &&
            j["demo_objects_enabled"].is_boolean() && worker_deps_) {
          worker_deps_->demo_objects_enabled.store(
              j["demo_objects_enabled"].get<bool>());
        }
        if (j.contains("auto_record") && j["auto_record"].is_boolean() &&
            worker_deps_) {
          const bool ar = j["auto_record"].get<bool>();
          worker_deps_->auto_record.store(ar);
          for (const auto& c : SnapshotCameras()) {
            if (c && c->runner) {
              c->runner->SetRecorder(recorder_, ar);
            }
          }
        }

        if (name_changed && nt4_adapter_ && !old_name.empty()) {
          nt4_adapter_->UnpublishCamera(old_name);
        }
        if (detector_changed && pipe) {
          pipe->UpdateDetectorSettings(candidate.detector);
        }
        if (extrinsics_changed) {
          if (pipe) pipe->UpdateExtrinsics(candidate.extrinsics);
          if (cam->runner && candidate.HasValidExtrinsics()) {
            cam->runner->WithSource([&](CameraSource* src) {
              if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
                syn->UpdateExtrinsics(*candidate.extrinsics);
              }
            });
          }
        }
        if (latency_changed && pipe) {
          pipe->UpdateLatencyOffsetMs(candidate.latency_offset_ms);
        }
        if (mode_changed) {
          if (cam->runner) {
            cam->runner->WithSource([&](CameraSource* src) {
              if (src) src->SetMode(candidate.requested_mode);
            });
          }
          SyncCameraCalibrationState(cam.get());
        }
        if (controls_changed && cam->runner) {
          cam->runner->WithSource([&](CameraSource* src) {
            if (src) src->SetControls(candidate.controls);
          });
        }
        if (enabled_changed && cam->runner) {
          cam->runner->SetEnabled(candidate.enabled);
          cam->runner->WithSource([&](CameraSource* src) {
            if (!src) return;
            if (candidate.enabled) {
              src->Start();
            } else {
              src->Stop();
            }
          });
          if (!candidate.enabled && nt4_adapter_) {
            nt4_adapter_->UnpublishCamera(candidate.name);
          }
        }

        if (extrinsics_changed || stages_changed || enabled_changed ||
            name_changed) {
          std::lock_guard lock(config_mu_);
          if (extrinsics_changed) {
            ClearExtrinsicsWarningsLocked(cam->stable_key);
          }
          if (stages_changed) {
            ClearPipelineStagesWarningsLocked(cam->stable_key);
          }
          SyncNt4HealthLocked();
        }
        BumpStateVersion();
        SendJson(cfd, 200, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, 400, {{"error", e.what()}});
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/extrinsics") {
      try {
        const auto j = nlohmann::json::parse(body);
        if (!j.is_object()) {
          SendJson(cfd, 400,
                   {{"error", "extrinsics payload must be a JSON object"}});
          return;
        }
        const auto& ext_json = j.contains("extrinsics") ? j["extrinsics"] : j;
        CameraConfigEntry candidate;
        {
          std::lock_guard lk(cam->mu);
          candidate = cam->config;
        }
        std::string val_err;
        if (!ApplyCameraExtrinsicsUpdate(ext_json, &candidate, &val_err)) {
          SendJson(cfd, 400, {{"error", val_err}});
          return;
        }
        if (j.contains("extrinsics_valid")) {
          if (!j["extrinsics_valid"].is_boolean()) {
            SendJson(cfd, 400,
                     {{"error", "extrinsics_valid must be boolean"}});
            return;
          }
          if (j["extrinsics_valid"].get<bool>() !=
              candidate.HasValidExtrinsics()) {
            SendJson(cfd, 400,
                     {{"error",
                       "extrinsics_valid is computed from extrinsics and "
                       "cannot be set directly"}});
            return;
          }
        }
        const std::optional<CameraExtrinsics> next_ext = candidate.extrinsics;
        {
          std::lock_guard lk(cam->mu);
          cam->config.extrinsics = candidate.extrinsics;
          cam->config.raw_invalid_extrinsics = candidate.raw_invalid_extrinsics;
          cam->config.extrinsics_error = candidate.extrinsics_error;
        }
        {
          std::lock_guard lock(config_mu_);
          ClearExtrinsicsWarningsLocked(cam->stable_key);
          SyncNt4HealthLocked();
        }
        if (cam->runner) {
          if (auto pipe = cam->runner->pipeline()) {
            pipe->UpdateExtrinsics(next_ext);
          }
          if (HasValidExtrinsics(next_ext)) {
            cam->runner->WithSource([&](CameraSource* src) {
              if (auto* syn = dynamic_cast<SyntheticCameraSource*>(src)) {
                syn->UpdateExtrinsics(*next_ext);
              }
            });
          }
        }
        BumpStateVersion();
        SendJson(cfd, 200, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, 400, {{"error", e.what()}});
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/copy-from") {
      try {
        const auto j = nlohmann::json::parse(body);
        const std::string src_key = j.value("source_key", std::string(""));
        auto src = FindCamera(src_key);
        if (!src) {
          SendJson(cfd, 404, {{"error", "Source camera not found: " + src_key}});
          return;
        }
        const bool copy_det = j.value("copy_detector", false);
        const bool copy_stream = j.value("copy_stream", false);
        const bool copy_ctrl = j.value("copy_controls", false);
        const bool copy_cal = j.value("copy_calibration", false);
        const bool confirm_cal = j.value("confirm_calibration_warning", false);

        if (copy_cal && src->stable_key != cam->stable_key && !confirm_cal) {
          SendJson(
              cfd, 400,
              {{"error",
                "Copying lens calibration between different physical cameras "
                "requires explicit confirmation (confirm_calibration_warning: "
                "true) because each lens/sensor unit has unique intrinsics."},
               {"requires_confirmation", true}});
          return;
        }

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
        }
        if (copy_cal) {
          SyncCameraCalibrationState(cam.get());
        }
        BumpStateVersion();
        SendJson(cfd, 200, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, 400, {{"error", e.what()}});
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/start") {
      try {
        const auto j = body.empty() ? nlohmann::json::object()
                                    : nlohmann::json::parse(body);
        CameraMode mode;
        if (cam->runner) {
          cam->runner->WithSource([&](CameraSource* src) {
            if (src) mode = src->NegotiatedMode();
          });
        }
        CalibrationSessionOptions opts;
        opts.camera_key = cam->stable_key;
        {
          std::lock_guard lk(cam->mu);
          opts.width =
              mode.width > 0 ? mode.width : cam->config.requested_mode.width;
          opts.height =
              mode.height > 0 ? mode.height : cam->config.requested_mode.height;
        }
        if (j.contains("board_type") && j["board_type"].is_string()) {
          const auto bt = j["board_type"].get<std::string>();
          if (bt == "aprilgrid" || bt == "single_tag") opts.board_type = bt;
        }
        if (j.contains("cols")) {
          opts.cols = std::clamp(j["cols"].get<int>(), 2, 12);
        }
        if (j.contains("rows")) {
          opts.rows = std::clamp(j["rows"].get<int>(), 2, 12);
        }
        if (j.contains("tag_size_m")) {
          opts.tag_size_m =
              std::clamp(j["tag_size_m"].get<double>(), 0.01, 1.0);
        }
        if (j.contains("tag_spacing_ratio")) {
          opts.tag_spacing_ratio =
              std::clamp(j["tag_spacing_ratio"].get<double>(), 0.05, 2.0);
        }
        if (j.contains("first_tag_id")) {
          opts.first_tag_id = std::clamp(j["first_tag_id"].get<int32_t>(), 0, 500);
        }
        if (j.contains("distortion_model") &&
            j["distortion_model"].is_string()) {
          opts.distortion_model =
              DistortionModelFromString(j["distortion_model"].get<std::string>());
        }
        if (j.contains("min_samples")) {
          opts.min_samples =
              std::clamp(j["min_samples"].get<uint32_t>(), 6u, 40u);
        }
        {
          std::lock_guard lk(cam->mu);
          cam->calibration_session.Start(opts);
          cam->demo_cal_step = 0;
          cam->last_cal_capture_seq = 0;
        }
        BumpStateVersion();
        SendJson(cfd, 200, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, 400, {{"error", e.what()}});
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/capture") {
      try {
        const auto j = body.empty() ? nlohmann::json::object()
                                    : nlohmann::json::parse(body);
        const int64_t now_ns = NowNs();
        CalibrationSampleResult sres;
        bool is_synthetic = false;
        if (cam->runner) {
          cam->runner->WithSource([&](CameraSource* src) {
            is_synthetic =
                (dynamic_cast<SyntheticCameraSource*>(src) != nullptr);
          });
        }
        const auto rstats =
            cam->runner ? cam->runner->GetStats() : CameraRunnerStats{};
        {
          std::lock_guard lk(cam->mu);
          if (!cam->calibration_session.IsActive()) {
            SendJson(cfd, 400, {{"error", "Calibration session is not active"}});
            return;
          }
          if (j.contains("points") && j["points"].is_array()) {
            CalibrationFrameSample sample;
            sample.timestamp_ns = now_ns;
            for (const auto& pt : j["points"]) {
              sample.points.push_back(CalibrationPoint{
                  pt.at("obj_x_m").get<double>(),
                  pt.at("obj_y_m").get<double>(),
                  pt.at("img_u_px").get<double>(),
                  pt.at("img_v_px").get<double>()});
            }
            sres = cam->calibration_session.AddFrameSample(sample);
          } else if (is_synthetic) {
            const auto& opts = cam->calibration_session.options();
            const auto cam_model =
                DefaultCameraModelForSize(opts.width, opts.height);
            auto sample = GenerateDemoCalibrationSample(
                cam_model, cam->calibration_session, cam->demo_cal_step++,
                now_ns);
            sres = cam->calibration_session.AddFrameSample(sample);
          } else {
            // Live camera: require fresh frame (<= 1.5s), deduplicate sequence
            // number, and verify resolution matches active session.
            if (rstats.frames_processed == 0 &&
                cam->latest_result.sequence_number == 0) {
              SendJson(cfd, 400, {{"error", "No camera frame processed yet"}});
              return;
            }
            if (rstats.last_frame_rx_ns <= 0 ||
                (now_ns - rstats.last_frame_rx_ns) > kCalibrationMaxFrameAgeNs) {
              SendJson(cfd, 400,
                       {{"error",
                         "Camera frame is stale (> 1.5 s old); ensure camera "
                         "is streaming"}});
              return;
            }
            if (cam->latest_result.sequence_number > 0 &&
                cam->latest_result.sequence_number == cam->last_cal_capture_seq) {
              SendJson(cfd, 409,
                       {{"error",
                         "Frame already captured for calibration; wait for a "
                         "new frame"}});
              return;
            }
            const auto& opts = cam->calibration_session.options();
            if (cam->latest_result.width != opts.width ||
                cam->latest_result.height != opts.height) {
              SendJson(cfd, 409,
                       {{"error",
                         "Camera frame resolution does not match calibration "
                         "session resolution"}});
              return;
            }
            sres = cam->calibration_session.AddTagDetectionsSample(
                cam->latest_result.tags, now_ns);
            if (sres.accepted && cam->latest_result.sequence_number > 0) {
              cam->last_cal_capture_seq = cam->latest_result.sequence_number;
            }
          }
        }
        if (!sres.accepted && !sres.reason.empty() && !is_synthetic) {
          SendJson(cfd, 400, {{"error", sres.reason}});
          return;
        }
        BumpStateVersion();
        SendJson(cfd, 200, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, 400, {{"error", e.what()}});
      }
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/solve") {
      if (stopping_.load(std::memory_order_acquire)) return;
      CalibrationSolveResult solve_res;
      {
        std::lock_guard lk(cam->mu);
        solve_res = cam->calibration_session.Solve(&cam->config);
      }
      if (stopping_.load(std::memory_order_acquire)) return;
      if (!solve_res.success) {
        SendJson(cfd, 400,
                 {{"error", solve_res.error.empty()
                                ? "Calibration solve failed"
                                : solve_res.error}});
        return;
      }
      SyncCameraCalibrationState(cam.get());
      BumpStateVersion();
      SendJson(cfd, 200, BuildAppSnapshotJson());
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/cancel") {
      {
        std::lock_guard lk(cam->mu);
        cam->calibration_session.Cancel();
        cam->last_cal_capture_seq = 0;
      }
      BumpStateVersion();
      SendJson(cfd, 200, BuildAppSnapshotJson());
      return;
    }

    if (method == "DELETE" &&
        cam_suffix.rfind("/calibrate/samples/", 0) == 0) {
      const std::string id_str =
          cam_suffix.substr(std::strlen("/calibrate/samples/"));
      uint64_t sample_id = 0;
      if (!ParseUint64Strict(id_str, &sample_id) || sample_id == 0) {
        SendJson(cfd, 404,
                 {{"error", "Calibration sample not found: " + id_str}});
        return;
      }
      nlohmann::json cal_status;
      {
        std::lock_guard lk(cam->mu);
        if (!cam->calibration_session.RemoveSample(sample_id)) {
          SendJson(cfd, 404,
                   {{"error", "Calibration sample not found: " + id_str}});
          return;
        }
        cal_status = cam->calibration_session.StatusJson();
      }
      BumpStateVersion();
      SendJson(cfd, 200, {{"ok", true}, {"calibration", std::move(cal_status)}});
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/import") {
      try {
        const auto j = nlohmann::json::parse(body);
        if (!j.is_object()) {
          SendJson(cfd, 400,
                   {{"error", "Calibration import body must be a JSON object"}});
          return;
        }
        std::string fmt = "auto";
        if (j.contains("format")) {
          if (!j["format"].is_string()) {
            SendJson(cfd, 400, {{"error", "format must be a string"}});
            return;
          }
          fmt = j["format"].get<std::string>();
        }
        if (fmt != "auto" && fmt != "opencv" && fmt != "photonvision") {
          SendJson(cfd, 400,
                   {{"error",
                     "Unsupported calibration import format; expected "
                     "'opencv', 'photonvision', or 'auto'"}});
          return;
        }
        const nlohmann::json* payload = &j;
        if (j.contains("data")) {
          if (!j["data"].is_object()) {
            SendJson(cfd, 400, {{"error", "data must be a JSON object"}});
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
          SendJson(cfd, 400, {{"error", err.empty() ? "Invalid calibration JSON" : err}});
          return;
        }
        if (IsPoorCalibrationQuality(rec)) {
          SendJson(cfd, 400,
                   {{"error",
                     "Imported calibration quality is Poor; refusing to apply "
                     "poor calibration"}});
          return;
        }
        const std::string res_key = CameraConfigEntry::ResolutionKey(
            static_cast<uint32_t>(rec.camera_model.width),
            static_cast<uint32_t>(rec.camera_model.height));
        {
          std::lock_guard lk(cam->mu);
          cam->config.calibrations[res_key] = rec;
        }
        SyncCameraCalibrationState(cam.get());
        std::string save_err;
        {
          std::lock_guard lock(config_mu_);
          if (!SaveConfigLocked(&save_err)) {
            SendJson(cfd, 500,
                     {{"error",
                       save_err.empty() ? "Failed to save config" : save_err}});
            return;
          }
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
        SendJson(cfd, 200, std::move(resp));
      } catch (const std::exception& e) {
        SendJson(cfd, 400, {{"error", e.what()}});
      }
      return;
    }
  }

  // ---- Recordings ----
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
    SendJson(cfd, 200, arr);
    return;
  }

  if (method == "DELETE" && path.rfind("/api/recordings/", 0) == 0) {
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        return;
      }
    }
    const std::string fname =
        UrlDecode(path.substr(std::strlen("/api/recordings/")));
    const bool deleted = recorder_ && recorder_->DeleteRecording(fname);
    if (!deleted) {
      SendJson(cfd, 404, {{"error", "recording not found"}});
    } else {
      BumpStateVersion();
      SendJson(cfd, 200,
               {{"deleted", true},
                {"frames_written", recorder_->frames_written()},
                {"bytes_written", recorder_->bytes_written()}});
    }
    return;
  }

  if (method == "GET" && path.rfind("/api/recordings/", 0) == 0) {
    const std::string fname =
        UrlDecode(path.substr(std::strlen("/api/recordings/")));
    if (!fname.empty() && fname.find("..") == std::string::npos &&
        fname.find('/') == std::string::npos &&
        fname.find('\\') == std::string::npos &&
        fname.find('\0') == std::string::npos) {
      const auto fpath = config_.record_dir / fname;
      if (IsPathInsideDir(fpath, config_.record_dir)) {
        std::ifstream in(fpath, std::ios::binary);
        if (in.is_open()) {
          std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                     std::istreambuf_iterator<char>());
          SendHttpResponse(cfd, 200, MimeTypeForPath(fpath), bytes.data(),
                           bytes.size());
          return;
        }
      }
    }
    SendJson(cfd, 404, {{"error", "recording not found"}});
    return;
  }

  // Never fall back to index.html for unmatched /api routes.
  if (path.rfind("/api/", 0) == 0 || path == "/api") {
    SendJson(cfd, 404, {{"error", "not found"}, {"path", path}});
    return;
  }

  // ---- Static Web UI from web_dir (canonical component containment) ----
  if (method == "GET") {
    const bool is_root = (path == "/" || path.empty());
    // Reject protocol-relative / leading double-slash paths like //etc/passwd
    if (!is_root && (path.size() < 2 || path[0] != '/' || path[1] == '/')) {
      SendJson(cfd, 404, {{"error", "not found"}, {"path", path}});
      return;
    }

    const std::string rel_str =
        is_root ? std::string("index.html") : UrlDecode(path.substr(1));
    if (rel_str.empty() || rel_str[0] == '/' ||
        rel_str.find('\\') != std::string::npos ||
        rel_str.find('\0') != std::string::npos) {
      SendJson(cfd, 404, {{"error", "not found"}, {"path", path}});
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
      SendJson(cfd, 404, {{"error", "not found"}, {"path", path}});
      return;
    }

    std::error_code ec;
    const auto web_root = std::filesystem::weakly_canonical(config_.web_dir, ec);
    if (!ec && !web_root.empty()) {
      auto target = web_root / rel_path;
      const bool target_exists = std::filesystem::exists(target, ec);
      if (target_exists && !IsPathInsideDir(target, web_root)) {
        // Symlink escape or outside web_dir
        SendJson(cfd, 404, {{"error", "not found"}, {"path", path}});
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
        SendHttpResponse(cfd, 200, MimeTypeForPath(target), bytes.data(),
                         bytes.size());
        return;
      }
    }
  }

  SendJson(cfd, 404, {{"error", "not found"}, {"path", path}});
}

}  // namespace vision::server
