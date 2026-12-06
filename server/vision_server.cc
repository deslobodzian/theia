#include "server/vision_server.hpp"

#include <arpa/inet.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <set>
#include <sstream>

#include "adapters/networktables/nt4_wire.hpp"
#include "core/time.hpp"

namespace vision::server {
namespace {

constexpr double kPi = 3.14159265358979323846;
constexpr double kRadToDeg = 180.0 / kPi;
constexpr double kDegToRad = kPi / 180.0;
constexpr int64_t kIdentifyPulseDurationNs = 5'000'000'000LL;
constexpr double kStaleFrameThresholdMs = 500.0;
constexpr double kThumbnailFps = 2.5;
constexpr uint32_t kThumbnailMaxWidth = 320;
constexpr int kMaxConcurrentHttpWorkers = 32;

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

bool SendAllFd(int fd, const uint8_t* data, size_t len, int timeout_ms = 1000) {
  size_t off = 0;
  int waited_ms = 0;
  while (off < len) {
    const ssize_t n = ::send(fd, data + off, len - off,
#ifdef MSG_NOSIGNAL
                             MSG_NOSIGNAL
#else
                             0
#endif
    );
    if (n > 0) {
      off += static_cast<size_t>(n);
      waited_ms = 0;
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
      if (waited_ms >= timeout_ms) return false;
      pollfd pfd{.fd = fd, .events = POLLOUT, .revents = 0};
      const int pr = ::poll(&pfd, 1, 50);
      if (pr < 0) {
        if (errno == EINTR) continue;
        return false;
      }
      waited_ms += 50;
      continue;
    }
    return false;
  }
  return true;
}

void SendHttpResponse(int fd, int status, const std::string& content_type,
                      const uint8_t* body, size_t body_len,
                      const std::string& extra_headers = "") {
  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << " " << StatusTextForCode(status) << "\r\n"
      << "Content-Type: " << content_type << "\r\n"
      << "Content-Length: " << body_len << "\r\n"
      << "Access-Control-Allow-Origin: *\r\n"
      << "Access-Control-Allow-Methods: GET, POST, DELETE, OPTIONS\r\n"
      << "Access-Control-Allow-Headers: Content-Type\r\n"
      << "Cache-Control: no-store\r\n";
  if (!extra_headers.empty()) {
    hdr << extra_headers;
  }
  hdr << "Connection: close\r\n\r\n";
  const std::string h = hdr.str();
  SendAllFd(fd, reinterpret_cast<const uint8_t*>(h.data()), h.size());
  if (body && body_len > 0) SendAllFd(fd, body, body_len);
}

void SendJson(int fd, int status, const nlohmann::json& j,
              const std::string& extra_headers = "") {
  const std::string s = j.dump();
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

std::string ExtractHeader(const std::string& req, const std::string& name) {
  std::string lower_req = req;
  std::transform(lower_req.begin(), lower_req.end(), lower_req.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  std::string lower_name = name;
  std::transform(lower_name.begin(), lower_name.end(), lower_name.begin(),
                 [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
  const std::string needle = "\r\n" + lower_name + ":";
  const auto pos = lower_req.find(needle);
  if (pos == std::string::npos) return "";
  size_t val_start = pos + needle.size();
  while (val_start < req.size() && (req[val_start] == ' ' || req[val_start] == '\t')) {
    ++val_start;
  }
  const auto val_end = req.find("\r\n", val_start);
  if (val_end == std::string::npos) return "";
  return req.substr(val_start, val_end - val_start);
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
  if (sess.last_result().has_value()) {
    const auto& lr = *sess.last_result();
    if (lr.success) {
      last_err = lr.record.reproj_error_px;
      last_qual = lr.record.quality_label;
    } else if (!lr.error.empty()) {
      err_str = lr.error;
    }
  }

  return {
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
      {"live_board_detected", sess.live_board_detected()},
      {"live_matched_tags", sess.live_matched_tags()},
      {"live_matched_corners", sess.live_matched_corners()},
  };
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

}  // namespace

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
      demo_objects_enabled_(config_.demo_objects_enabled) {
  config_.web_dir = ResolveInputPath(config_.web_dir, "index.html");
  config_.record_dir = config_.record_dir.empty()
                           ? DefaultRecordDir()
                           : ResolveOutputPath(config_.record_dir);
  config_path_ = config_.config_path.empty()
                     ? DefaultConfigPath()
                     : ResolveOutputPath(config_.config_path);
}

VisionServer::~VisionServer() { Stop(); }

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

void VisionServer::AttachLiveSource(const std::shared_ptr<CameraSlot>& slot,
                                    const CaptureDevice& dev) {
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

  auto new_src = CreatePlatformCameraSource(scfg);
  {
    std::lock_guard slk(slot->source_mu);
    if (slot->source) {
      slot->source->Stop();
    }
    slot->source = std::move(new_src);
    slot->synthetic_source = nullptr;
    if (slot->source) {
      slot->mailbox.Reserve(static_cast<size_t>(scfg.width) * scfg.height);
      std::weak_ptr<CameraSlot> weak_slot = slot;
      slot->source->SetFrameCallback([weak_slot](const Frame& f) {
        if (auto s = weak_slot.lock()) {
          {
            std::lock_guard lk(s->mu);
            ++s->frames_captured;
            s->last_frame_rx_ns = steady_now_ns();
          }
          s->mailbox.Publish(f);
        }
      });
      if (should_start) {
        slot->source->Start();
      }
    }
  }

  {
    std::lock_guard lk(slot->mu);
    slot->persisted_offline = false;
    slot->started_ns = steady_now_ns();
    slot->last_reopen_ns = slot->started_ns;
    slot->last_fps_window_ns = slot->started_ns;
    slot->last_fps_frames = slot->frames_processed;
    slot->fps_window_valid = false;
  }
  SyncCameraCalibrationState(slot.get());
}

bool VisionServer::Start() {
  if (running_.exchange(true)) return true;
  start_time_ns_ = steady_now_ns();

  // 1. Optional persisted config load
  std::optional<VisionConfig> persisted;
  if (config_.load_persisted_config && !config_path_.empty()) {
    std::error_code ec;
    if (std::filesystem::is_regular_file(config_path_, ec)) {
      VisionConfig loaded;
      std::string lerr;
      if (LoadFromFile(config_path_, &loaded, &lerr)) {
        persisted = std::move(loaded);
      }
    }
  }

  // 2. Load field layout
  std::string err;
  std::string layout_source = config_.field_layout_path;
  if (layout_source.empty() && persisted && !persisted->field_layout_path.empty()) {
    layout_source = persisted->field_layout_path;
  }
  bool layout_loaded = false;
  if (!layout_source.empty()) {
    layout_loaded =
        LoadPresetFieldLayout(layout_source, &layout_, &layout_path_, &err);
  }
  if (!layout_loaded) {
    if (!LoadPresetFieldLayout("2026-rebuilt-welded", &layout_, &layout_path_,
                               &err)) {
      layout_ = MakeDefaultDemoFieldLayout(0.1651);
      layout_path_ = "demo-arena";
    }
  }

  if (persisted) {
    match_lock_ = persisted->match_lock;
    disagreement_threshold_m_ = persisted->disagreement_threshold_m;
    disagreement_threshold_deg_ = persisted->disagreement_threshold_deg;
  }

  // 3. Recorder + NT4 adapter
  recorder_ = std::make_unique<FrameRecorder>(
      FrameRecorder::Options{.output_dir = config_.record_dir});

  nt4::NetworkTablesConfig nt_cfg = config_.nt4_config;
  if (persisted && config_.nt4_config.enabled) {
    nt_cfg = Nt4ConfigFromSettings(persisted->nt4);
  }
  nt4_adapter_ = std::make_unique<nt4::NetworkTablesAdapter>(nt_cfg);
  if (nt_cfg.enabled) {
    nt4_adapter_->Start();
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

  if (config_.demo_mode || config_.camera_device == "synthetic") {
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
      slot->started_ns = start_time_ns_;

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
      ccfg.detector.backend = "auto";
      ccfg.detector.gpu_pipeline_mode =
          gpu_apriltags::PipelineMode::SparseMegakernel;
      ccfg.detector.gpu_roi_mode = gpu_apriltags::RoiMode::DirectEsmTracking;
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
          sopts.extrinsics = ccfg.extrinsics;
          if (const auto* cal = ccfg.FindCalibration(
                  ccfg.requested_mode.width, ccfg.requested_mode.height)) {
            sopts.camera_model = cal->camera_model;
          }
        }
      }

      slot->config = ccfg;
      const auto* active_cal = ccfg.FindCalibration(
          ccfg.requested_mode.width, ccfg.requested_mode.height);
      slot->calibrated_for_resolution = (active_cal != nullptr);

      PipelineConfig pcfg;
      pcfg.camera_id = slot->camera_id;
      pcfg.camera_name = ccfg.name;
      pcfg.detector = ccfg.detector;
      pcfg.camera_model =
          active_cal ? active_cal->camera_model
                     : DefaultCameraModelForSize(ccfg.requested_mode.width,
                                                 ccfg.requested_mode.height);
      pcfg.extrinsics = ccfg.extrinsics;
      pcfg.layout = layout_;
      pcfg.calibrated = slot->calibrated_for_resolution;
      slot->pipeline = std::make_unique<VisionPipeline>(pcfg);

      if (i == 0) {
        slot->pipeline->AddCustomDetector(
            "demo_game_piece", [this](const Frame& f, const uint8_t*) {
              std::vector<GenericDetection> out;
              if (!demo_objects_enabled_.load(std::memory_order_relaxed)) {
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

      slot->mailbox.Reserve(static_cast<size_t>(ccfg.requested_mode.width) *
                            ccfg.requested_mode.height);
      auto syn = std::make_unique<SyntheticCameraSource>(sopts);
      slot->synthetic_source = syn.get();
      slot->source = std::move(syn);

      std::weak_ptr<CameraSlot> weak_slot = slot;
      slot->source->SetFrameCallback([weak_slot](const Frame& f) {
        if (auto s = weak_slot.lock()) {
          {
            std::lock_guard lk(s->mu);
            ++s->frames_captured;
            s->last_frame_rx_ns = steady_now_ns();
          }
          s->mailbox.Publish(f);
        }
      });
      if (slot->config.enabled) {
        slot->source->Start();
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
      live_devs = EnumerateCaptureDevices();
    }

    for (const auto& dev : live_devs) {
      auto slot = std::make_shared<CameraSlot>();
      slot->camera_id = next_camera_id_.fetch_add(1, std::memory_order_relaxed);
      slot->stable_key = dev.stable_key.empty() ? dev.id : dev.stable_key;
      slot->started_ns = start_time_ns_;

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
      ccfg.extrinsics =
          CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -5.0, 0.0);

      if (persisted) {
        auto pit = persisted->cameras.find(slot->stable_key);
        if (pit != persisted->cameras.end()) {
          ccfg = pit->second;
          ccfg.stable_key = slot->stable_key;
          if (ccfg.usb_port.empty()) ccfg.usb_port = dev.usb_port;
        }
      }
      slot->config = ccfg;
      const auto* active_cal = ccfg.FindCalibration(
          ccfg.requested_mode.width, ccfg.requested_mode.height);
      slot->calibrated_for_resolution = (active_cal != nullptr);

      PipelineConfig pcfg;
      pcfg.camera_id = slot->camera_id;
      pcfg.camera_name = ccfg.name;
      pcfg.detector = ccfg.detector;
      pcfg.camera_model =
          active_cal ? active_cal->camera_model
                     : DefaultCameraModelForSize(ccfg.requested_mode.width,
                                                 ccfg.requested_mode.height);
      pcfg.extrinsics = ccfg.extrinsics;
      pcfg.layout = layout_;
      pcfg.calibrated = slot->calibrated_for_resolution;
      slot->pipeline = std::make_unique<VisionPipeline>(pcfg);

      AttachLiveSource(slot, dev);
      add_camera_slot(std::move(slot));
    }
  }

  // Preserve ALL persisted cameras that are currently absent at boot so their
  // saved calibrations/extrinsics are surfaced in UI and never lost on Save!
  if (persisted) {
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
      slot->started_ns = start_time_ns_;
      slot->persisted_offline = true;
      slot->config = pentry;
      slot->config.stable_key = pkey;
      const auto* active_cal = pentry.FindCalibration(
          pentry.requested_mode.width, pentry.requested_mode.height);
      slot->calibrated_for_resolution = (active_cal != nullptr);

      PipelineConfig pcfg;
      pcfg.camera_id = slot->camera_id;
      pcfg.camera_name = pentry.name;
      pcfg.detector = pentry.detector;
      pcfg.camera_model =
          active_cal ? active_cal->camera_model
                     : DefaultCameraModelForSize(pentry.requested_mode.width,
                                                 pentry.requested_mode.height);
      pcfg.extrinsics = pentry.extrinsics;
      pcfg.layout = layout_;
      pcfg.calibrated = slot->calibrated_for_resolution;
      slot->pipeline = std::make_unique<VisionPipeline>(pcfg);

      add_camera_slot(std::move(slot));
    }
  }

  // Record clean baseline hash for unsaved-changes tracking
  {
    std::lock_guard lock(config_mu_);
    saved_config_hash_ = ConfigContentHash(BuildVisionConfigLocked());
  }

  // 5. Bind HTTP + WebSocket listening socket
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    Stop();
    return false;
  }
  int one = 1;
  ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(config_.port);
  if (config_.bind_address.empty() || config_.bind_address == "0.0.0.0") {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  } else {
    ::inet_pton(AF_INET, config_.bind_address.c_str(), &addr.sin_addr);
  }
  if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(listen_fd_, 32) != 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    Stop();
    return false;
  }
  socklen_t alen = sizeof(addr);
  if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
    bound_port_.store(ntohs(addr.sin_port), std::memory_order_release);
  }

  // 6. Start camera worker threads + fusion + hotplug + accept + WS broadcast
  for (auto& cam : SnapshotCameras()) {
    cam->worker_thread = std::thread([this, cam]() { CameraWorkerLoop(cam); });
  }
  fusion_thread_ = std::thread([this]() { FusionAndNtLoop(); });
  if (!config_.demo_mode && config_.camera_device != "synthetic") {
    hotplug_thread_ = std::thread([this]() { HotplugLoop(); });
  }
  accept_thread_ = std::thread([this]() { AcceptLoop(); });
  broadcast_thread_ = std::thread([this]() { BroadcastLoop(); });
  return true;
}

void VisionServer::Stop() {
  if (!running_.exchange(false)) return;
  if (listen_fd_ >= 0) {
    ::shutdown(listen_fd_, SHUT_RDWR);
    ::close(listen_fd_);
    listen_fd_ = -1;
  }

  auto cams = SnapshotCameras();
  for (auto& cam : cams) {
    cam->stop_requested.store(true, std::memory_order_release);
    std::lock_guard slk(cam->source_mu);
    if (cam->source) cam->source->Stop();
  }
  if (nt4_adapter_) {
    nt4_adapter_->Stop();
  }
  if (hotplug_thread_.joinable()) hotplug_thread_.join();
  if (accept_thread_.joinable()) accept_thread_.join();

  // Wait for any in-flight detached HTTP worker threads before destroying state.
  {
    std::unique_lock lk(http_workers_mu_);
    http_workers_cv_.wait(lk, [this]() { return active_http_workers_ == 0; });
  }

  for (auto& cam : cams) {
    if (cam->worker_thread.joinable()) cam->worker_thread.join();
  }
  if (fusion_thread_.joinable()) fusion_thread_.join();
  if (broadcast_thread_.joinable()) broadcast_thread_.join();

  {
    std::lock_guard lock(ws_mu_);
    for (auto& c : ws_clients_) {
      if (c.fd >= 0) ::close(c.fd);
    }
    ws_clients_.clear();
  }

  for (auto& cam : cams) {
    std::lock_guard slk(cam->source_mu);
    cam->source.reset();
    cam->synthetic_source = nullptr;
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
  if (config_.demo_mode || config_.camera_device == "synthetic") return;
  const auto devs = EnumerateCaptureDevices();
  const int64_t now_ns = steady_now_ns();
  // Give the camera backend's own capture-stall watchdog & backoff reconnect
  // thread room to recover before background hotplug forces a Stop/Start.
  constexpr int64_t kReopenCooldownNs = 6'000'000'000LL;
  bool changed = false;

  for (const auto& dev : devs) {
    const std::string key = dev.stable_key.empty() ? dev.id : dev.stable_key;
    if (key.empty()) continue;

    std::shared_ptr<CameraSlot> existing;
    {
      std::lock_guard lock(config_mu_);
      auto it = camera_by_key_.find(key);
      if (it != camera_by_key_.end()) existing = it->second;
    }

    if (existing) {
      bool need_attach = false;
      bool need_reopen = false;
      {
        std::lock_guard slk(existing->source_mu);
        std::lock_guard lk(existing->mu);
        if (existing->persisted_offline || !existing->source) {
          need_attach = true;
        } else if (existing->config.enabled) {
          const CameraFault fault = existing->source->fault();
          const bool connected = existing->source->IsConnected();
          const int64_t ref_ns = (existing->last_frame_rx_ns > 0)
                                     ? existing->last_frame_rx_ns
                                     : existing->started_ns;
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
              std::max(existing->started_ns, existing->last_reopen_ns);
          const bool cooldown_elapsed =
              (now_ns - cooldown_ref_ns) >= kReopenCooldownNs;
          if ((fault == CameraFault::kBusDropped || !connected ||
               stream_stalled) &&
              (force_reopen || cooldown_elapsed)) {
            need_reopen = true;
          }
        }
      }
      if (need_attach) {
        AttachLiveSource(existing, dev);
        changed = true;
      } else if (need_reopen) {
        {
          std::lock_guard slk(existing->source_mu);
          if (existing->source) {
            existing->source->Stop();
            existing->source->Start();
          }
        }
        {
          std::lock_guard lk(existing->mu);
          const int64_t reopen_ns = steady_now_ns();
          existing->last_reopen_ns = reopen_ns;
          existing->started_ns = reopen_ns;
          existing->last_fps_window_ns = reopen_ns;
          existing->last_fps_frames = existing->frames_processed;
          existing->fps_window_valid = false;
        }
        SyncCameraCalibrationState(existing.get());
        changed = true;
      }
      continue;
    }

    // Brand-new camera plugged in after startup: adopt keyed by stable_key!
    FieldLayout layout_copy;
    {
      std::lock_guard lock(config_mu_);
      layout_copy = layout_;
    }

    auto slot = std::make_shared<CameraSlot>();
    slot->camera_id = next_camera_id_.fetch_add(1, std::memory_order_relaxed);
    slot->stable_key = key;
    slot->started_ns = steady_now_ns();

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
    ccfg.extrinsics =
        CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -5.0, 0.0);
    slot->config = ccfg;
    slot->calibrated_for_resolution = false;

    PipelineConfig pcfg;
    pcfg.camera_id = slot->camera_id;
    pcfg.camera_name = ccfg.name;
    pcfg.detector = ccfg.detector;
    pcfg.camera_model = DefaultCameraModelForSize(ccfg.requested_mode.width,
                                                  ccfg.requested_mode.height);
    pcfg.extrinsics = ccfg.extrinsics;
    pcfg.layout = layout_copy;
    pcfg.calibrated = false;
    slot->pipeline = std::make_unique<VisionPipeline>(pcfg);

    AttachLiveSource(slot, dev);
    slot->worker_thread = std::thread([this, slot]() { CameraWorkerLoop(slot); });
    {
      std::lock_guard lock(config_mu_);
      camera_by_key_[slot->stable_key] = slot;
      cameras_.push_back(std::move(slot));
    }
    changed = true;
  }

  if (changed) BumpStateVersion();
}

void VisionServer::HotplugLoop() {
  while (running_.load(std::memory_order_acquire)) {
    for (int i = 0; i < 20 && running_.load(std::memory_order_acquire); ++i) {
      std::this_thread::sleep_for(std::chrono::milliseconds(100));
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
    bool is_live_connected = false;
    {
      std::lock_guard slk(cam->source_mu);
      std::lock_guard lk(cam->mu);
      removed_name = cam->config.name;
      is_live_connected =
          !cam->persisted_offline && cam->source && cam->source->IsConnected();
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
  }

  if (removed) {
    removed->stop_requested.store(true, std::memory_order_release);
    {
      std::lock_guard slk(removed->source_mu);
      if (removed->source) {
        removed->source->Stop();
        removed->source.reset();
        removed->synthetic_source = nullptr;
      }
    }
    if (removed->worker_thread.joinable()) {
      removed->worker_thread.join();
    }
    if (nt4_adapter_ && !removed_name.empty()) {
      nt4_adapter_->UnpublishCamera(removed_name);
    }
    BumpStateVersion();
  }
  if (http_status) *http_status = 200;
  return true;
}

void VisionServer::SyncCameraCalibrationState(CameraSlot* cam) {
  gpu_apriltags::CameraModel active_model;
  bool is_cal = false;
  uint32_t w = 0, h = 0;
  {
    std::lock_guard slk(cam->source_mu);
    CameraMode mode;
    if (cam->source) {
      mode = cam->source->NegotiatedMode();
    }
    std::lock_guard lk(cam->mu);
    w = mode.width > 0 ? mode.width : cam->config.requested_mode.width;
    h = mode.height > 0 ? mode.height : cam->config.requested_mode.height;
    const auto* cal = cam->config.FindCalibration(w, h);
    is_cal = (cal != nullptr);
    cam->calibrated_for_resolution = is_cal;
    cam->last_cal_check_w = w;
    cam->last_cal_check_h = h;
    active_model = is_cal ? cal->camera_model : DefaultCameraModelForSize(w, h);
    if (cam->synthetic_source) {
      cam->synthetic_source->UpdateCameraModel(active_model);
    }
  }
  if (cam->pipeline) {
    cam->pipeline->UpdateCalibration(active_model, is_cal);
  }
}

void VisionServer::CameraWorkerLoop(std::shared_ptr<CameraSlot> cam) {
  std::vector<uint8_t> gray_buf;
  {
    std::lock_guard lk(cam->mu);
    cam->last_fps_window_ns = steady_now_ns();
  }

  while (running_.load(std::memory_order_acquire) &&
         !cam->stop_requested.load(std::memory_order_acquire)) {
    bool active = true;
    {
      std::lock_guard lk(cam->mu);
      active = cam->config.enabled && !cam->persisted_offline;
    }
    if (!active) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      continue;
    }

    const Frame* f = cam->mailbox.TakeNewest();
    if (!f) {
      std::this_thread::sleep_for(std::chrono::milliseconds(3));
      continue;
    }

    // Re-sync calibration if negotiated frame dimensions changed dynamically!
    bool size_changed = false;
    {
      std::lock_guard lk(cam->mu);
      size_changed = (f->width() != cam->last_cal_check_w ||
                      f->height() != cam->last_cal_check_h);
    }
    if (size_changed) {
      SyncCameraCalibrationState(cam.get());
    }

    // Timestamp-interpolated IMU gyro prior at hardware capture time!
    auto imu_prior =
        nt4_adapter_ ? nt4_adapter_->ImuPriorAt(f->capture_time_ns())
                     : std::nullopt;
    auto res =
        cam->pipeline->ProcessFrame(*f, imu_prior ? &(*imu_prior) : nullptr);

    const uint8_t* gray = f->AsGray8(gray_buf);
    const size_t nbytes = static_cast<size_t>(f->width()) * f->height();
    const int64_t now_ns = steady_now_ns();

    std::optional<Pose2d> truth;
    bool src_healthy = true;
    uint64_t src_dropped = 0;
    double neg_fps = 30.0;
    bool ctrl_applied = true;
    {
      std::lock_guard slk(cam->source_mu);
      if (cam->synthetic_source) {
        truth = cam->synthetic_source->LatestGroundTruthPose();
      }
      if (cam->source) {
        src_healthy = (cam->source->fault() == CameraFault::kNone) &&
                      cam->source->IsConnected();
        src_dropped = cam->source->dropped_frames();
        neg_fps = cam->source->NegotiatedMode().fps;
        ctrl_applied = cam->source->controls_applied();
      }
    }

    CameraTelemetry tel;
    {
      std::lock_guard lk(cam->mu);
      res.camera_name = cam->config.name;
      res.calibrated_for_resolution = cam->calibrated_for_resolution;
      if (!cam->calibrated_for_resolution) {
        res.pose.valid = false;
        res.pose_trust = "uncalibrated";
      }

      // Live calibration board detection feedback when session is active
      if (cam->calibration_session.IsActive()) {
        cam->calibration_session.UpdateLivePreview(res.tags);
      }

      ++cam->frames_processed;
      if (cam->frames_processed == 1 || cam->last_fps_window_ns == 0) {
        cam->last_fps_window_ns = now_ns;
        cam->last_fps_frames = cam->frames_processed;
        cam->fps_window_valid = false;
      } else {
        const int64_t dt_ns = now_ns - cam->last_fps_window_ns;
        if (dt_ns >= 400'000'000LL) {
          cam->actual_fps =
              static_cast<double>(cam->frames_processed - cam->last_fps_frames) /
              (static_cast<double>(dt_ns) * 1e-9);
          cam->last_fps_window_ns = now_ns;
          cam->last_fps_frames = cam->frames_processed;
          cam->fps_window_valid = true;
        }
      }

      uint32_t valid_tags = 0;
      for (const auto& t : res.tags) {
        if (t.valid) ++valid_tags;
      }

      tel.camera_id = cam->camera_id;
      tel.camera_name = cam->config.name;
      tel.healthy = res.success && src_healthy;
      tel.frames_captured = cam->frames_captured;
      tel.frames_processed = cam->frames_processed;
      tel.frames_dropped = cam->mailbox.dropped() + src_dropped;
      tel.fps = cam->actual_fps > 0.0 ? cam->actual_fps : neg_fps;
      tel.latency_ms = res.process_time_us / 1000.0;
      tel.visible_tag_count = valid_tags;
      tel.controls_applied = ctrl_applied;

      cam->latest_result = res;
      cam->latest_telemetry = tel;
      cam->latest_truth = truth;
      if (gray && nbytes > 0) {
        cam->latest_gray.assign(gray, gray + nbytes);
        cam->latest_w = f->width();
        cam->latest_h = f->height();
      }
    }

    if (nt4_adapter_) {
      nt4_adapter_->PublishFrame(res, tel);
    }
    if (auto_record_.load(std::memory_order_relaxed) && recorder_) {
      recorder_->MaybeRecord(*f, res, cam->pipeline->GetConfigSnapshot(), truth);
    }
  }
}

void VisionServer::FusionAndNtLoop() {
  while (running_.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(30));

    const int64_t now_ns = steady_now_ns();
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
    bool all_shared_clock = true;
    std::string clock_domain_str = "host_monotonic";
    std::optional<Pose2d> demo_truth;
    int64_t newest_cap_ns = 0;

    for (const auto& cam : cams) {
      PerCameraFusionInput in;
      in.stable_key = cam->stable_key;
      in.camera_id = cam->camera_id;

      bool src_connected = false;
      CameraFault fault = CameraFault::kNone;
      CameraMode neg_mode;
      {
        std::lock_guard slk(cam->source_mu);
        if (cam->source) {
          src_connected = cam->source->IsConnected();
          fault = cam->source->fault();
          neg_mode = cam->source->NegotiatedMode();
          if (!cam->source->shared_clock()) all_shared_clock = false;
          clock_domain_str =
              std::string(ClockDomainToString(cam->source->clock_domain()));
        } else {
          fault = CameraFault::kBusDropped;
        }
      }

      {
        std::lock_guard lk(cam->mu);
        in.name = cam->config.name;
        in.enabled = cam->config.enabled;
        in.fault_active =
            cam->persisted_offline || (fault != CameraFault::kNone) || !src_connected;
        in.calibrated_for_resolution = cam->calibrated_for_resolution;
        if (cam->last_frame_rx_ns > 0) {
          in.frame_age_ms = std::max(
              0.0, static_cast<double>(now_ns - cam->last_frame_rx_ns) * 1e-6);
        } else {
          in.frame_age_ms =
              static_cast<double>(now_ns - cam->started_ns) * 1e-6;
        }
        in.capture_time_ns = cam->latest_result.capture_time_ns;
        newest_cap_ns = std::max(newest_cap_ns, in.capture_time_ns);
        in.pose_trust = cam->latest_result.pose_trust;
        in.extrinsics = cam->config.extrinsics;
        in.result = cam->latest_result;
        const uint32_t mw = neg_mode.width > 0 ? neg_mode.width
                                               : cam->config.requested_mode.width;
        const uint32_t mh = neg_mode.height > 0 ? neg_mode.height
                                                : cam->config.requested_mode.height;
        if (const auto* cal = cam->config.FindCalibration(mw, mh)) {
          in.camera_model = cal->camera_model;
        } else {
          in.camera_model = DefaultCameraModelForSize(mw, mh);
        }
        if (!demo_truth.has_value() && cam->latest_truth.has_value()) {
          demo_truth = cam->latest_truth;
        }
      }
      inputs.push_back(std::move(in));
    }

    auto imu_prior =
        nt4_adapter_
            ? nt4_adapter_->ImuPriorAt(newest_cap_ns > 0 ? newest_cap_ns : now_ns)
            : std::nullopt;
    FusionSnapshot fused = ComputeMultiCameraFusion(
        inputs, layout_copy, thresh_m, thresh_deg,
        imu_prior ? &(*imu_prior) : nullptr, kStaleFrameThresholdMs);
    fused.truth = demo_truth;

    ClockSyncSnapshot csync =
        ComputeClockSync(inputs, all_shared_clock, clock_domain_str,
                         kStaleFrameThresholdMs);

    {
      std::lock_guard lock(config_mu_);
      latest_fusion_ = fused;
      latest_clock_sync_ = csync;
    }

    if (nt4_adapter_) {
      nt4::FusedPoseUpdate up;
      up.valid = fused.valid;
      up.timestamp_ns = fused.timestamp_ns > 0 ? fused.timestamp_ns : now_ns;
      up.pose_3d = fused.pose_3d;
      up.pose_2d = fused.pose_2d;
      up.x_std_m = fused.x_std_m;
      up.y_std_m = fused.y_std_m;
      up.yaw_std_rad = fused.yaw_std_rad;
      up.max_disagreement_m = fused.max_disagreement_m;
      up.max_disagreement_deg = fused.max_disagreement_deg;
      up.disagreement_alert = fused.disagreement_alert;
      up.contributing_cameras = fused.contributing_cameras;
      nt4_adapter_->PublishFusedPose(up);
    }
  }
}

void VisionServer::AcceptLoop() {
  while (running_.load(std::memory_order_acquire)) {
    pollfd pfd{.fd = listen_fd_, .events = POLLIN, .revents = 0};
    if (::poll(&pfd, 1, 100) <= 0) continue;
    const int cfd = ::accept(listen_fd_, nullptr, nullptr);
    if (cfd < 0) continue;
    int one = 1;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
#ifdef SO_NOSIGPIPE
    ::setsockopt(cfd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif

    // Dispatch HTTP handling on bounded worker threads so one slow/stalled
    // client socket never blocks REST API calls or WS upgrades.
    bool spawned = false;
    {
      std::lock_guard lk(http_workers_mu_);
      if (active_http_workers_ < kMaxConcurrentHttpWorkers &&
          running_.load(std::memory_order_acquire)) {
        ++active_http_workers_;
        spawned = true;
      }
    }
    if (spawned) {
      std::thread([this, cfd]() {
        HandleHttpClient(cfd);
        {
          std::lock_guard lk(http_workers_mu_);
          --active_http_workers_;
        }
        http_workers_cv_.notify_all();
      }).detach();
    } else {
      HandleHttpClient(cfd);
    }
  }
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

  {
    std::lock_guard slk(cam->source_mu);
    if (cam->source) {
      has_source = true;
      req_mode = cam->source->RequestedMode();
      neg_mode = cam->source->NegotiatedMode();
      src_mode_mismatch = cam->source->mode_mismatch();
      caps = cam->source->GetControlCapabilities();
      ctrl_rb = cam->source->GetActualControls();
      fault = cam->source->fault();
      src_fault_msg = cam->source->fault_message();
      src_connected = cam->source->IsConnected();
      device_id = cam->source->device_id();
      supported_modes = cam->source->SupportedModes();
    }
  }
  const std::string backend_name =
      cam->pipeline ? cam->pipeline->ActiveBackendName() : "";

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
          : (cam->last_frame_rx_ns > 0
                 ? std::max(0.0,
                            static_cast<double>(now_ns - cam->last_frame_rx_ns) *
                                1e-6)
                 : std::max(0.0,
                            static_cast<double>(now_ns - cam->started_ns) *
                                1e-6));

  double live_fps = cam->actual_fps;
  if (!cam->config.enabled || cam->persisted_offline ||
      fault != CameraFault::kNone || !src_connected || frame_age_ms > 1000.0) {
    live_fps = 0.0;
  } else if (!cam->fps_window_valid && cam->frames_processed > 0) {
    live_fps = neg_mode.fps;
  }

  const bool fps_degraded =
      cam->config.enabled && !cam->persisted_offline &&
      fault == CameraFault::kNone && src_connected &&
      ((neg_mode.fps < req_mode.fps * 0.85) ||
       (cam->fps_window_valid && frame_age_ms <= kStaleFrameThresholdMs &&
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
             (cam->last_frame_rx_ns > 0 ||
              (now_ns - cam->started_ns) > 1'500'000'000LL)) {
    status = "stale";
    if (fault_msg.empty()) {
      fault_msg = "Camera stream frozen (no new frames received).";
    }
  } else if (mode_mismatch || exposure_ignored || gain_ignored ||
             !cam->calibrated_for_resolution || cam->port_swapped ||
             !cam->latest_result.unknown_tag_ids.empty() ||
             cam->latest_result.pose_trust == "high_ambiguity") {
    status = "degraded";
    if (fault_msg.empty()) {
      if (cam->port_swapped) {
        fault_msg =
            "Physical USB port swap detected — verify mounts with Identify.";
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
  if (cam->frames_processed > 0 || cam->latest_result.sequence_number > 0) {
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

  return {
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
      {"frames_captured", cam->frames_captured},
      {"frames_processed", cam->frames_processed},
      {"frames_dropped", cam->latest_telemetry.frames_dropped},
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
      {"extrinsics", ExtrinsicsForFrontend(cam->config.extrinsics)},
      {"detector", cam->config.detector.ToJson()},
      {"stream", cam->config.stream.ToJson()},
      {"latest_result", std::move(latest_res_json)},
  };
}

nlohmann::json VisionServer::BuildAppSnapshotJson() const {
  const int64_t now_ns = steady_now_ns();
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
      IsConfigDirty(BuildVisionConfigLocked(), saved_config_hash_);

  return {
      {"version", "1.1.0"},
      {"gpu_available", VisionPipeline::IsGpuBackendAvailable()},
      {"demo_mode", config_.demo_mode},
      {"match_lock", match_lock_},
      {"unsaved_changes", unsaved},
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
}

std::string VisionServer::BuildLegacyStatusJson() const {
  auto snap = BuildAppSnapshotJson();
  snap["uptime_s"] = snap["system_health"]["process_uptime_s"];
  snap["demo_objects_enabled"] = demo_objects_enabled_.load();
  snap["auto_record"] = auto_record_.load();
  auto cams = SnapshotCameras();
  if (!cams.empty()) {
    snap["active_backend"] = cams[0]->pipeline->ActiveBackendName();
    snap["detector"] = snap["cameras"][0]["detector"];
  }
  return snap.dump();
}

std::string VisionServer::BuildLegacyCamerasJson() const {
  auto snap = BuildAppSnapshotJson();
  return snap["cameras"].dump();
}

std::vector<uint8_t> VisionServer::BuildVis2PacketForCamera(
    CameraSlot* cam, bool is_thumb, int64_t now_ns, uint64_t& seq_out,
    bool& has_fresh_frame_out) {
  std::vector<uint8_t> src_gray;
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
        st != "fault" && st != "stale" && !cam->latest_gray.empty() &&
        cam->latest_w > 0 && cam->latest_h > 0;
    has_fresh_frame_out = live_ok;
    send_pixels = live_ok && stream_enabled;
    if (send_pixels) {
      src_w = cam->latest_w;
      src_h = cam->latest_h;
      src_gray = cam->latest_gray;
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

  std::vector<uint8_t> dst_gray;
  std::vector<uint8_t> jpeg_bytes;
  uint32_t dst_w = 0, dst_h = 0;
  uint32_t flags = is_thumb ? kVis2FlagThumb : 0u;
  const uint8_t* payload_ptr = nullptr;
  size_t payload_len = 0;

  if (send_pixels && src_w > 0 && src_h > 0) {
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
    DownsampleGray8(src_gray.data(), src_w, src_h, dst_w, dst_h, dst_gray);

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

  meta["stream_width"] = dst_w;
  meta["stream_height"] = dst_h;
  return EncodeVis2Packet(flags, dst_w, dst_h, meta.dump(), payload_ptr,
                          payload_len);
}

void VisionServer::BroadcastLoop() {
  while (running_.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(16));
    const int64_t now_ns = steady_now_ns();
    const uint64_t cur_state_ver =
        state_version_.load(std::memory_order_acquire);

    std::lock_guard ws_lock(ws_mu_);
    if (ws_clients_.empty()) continue;

    // 1. Poll & parse inbound control frames from all WS clients
    for (auto it = ws_clients_.begin(); it != ws_clients_.end();) {
      bool alive = true;
      pollfd pfd{.fd = it->fd, .events = POLLIN, .revents = 0};
      if (::poll(&pfd, 1, 0) > 0) {
        if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
          alive = false;
        } else if (pfd.revents & POLLIN) {
          uint8_t tmp[4096];
          for (int reads = 0; reads < 4; ++reads) {
            const ssize_t n = ::recv(it->fd, tmp, sizeof(tmp), 0);
            if (n > 0) {
              it->rx_buf.insert(it->rx_buf.end(), tmp, tmp + n);
            } else if (n == 0) {
              alive = false;
              break;
            } else {
              if (errno != EAGAIN && errno != EWOULDBLOCK) alive = false;
              break;
            }
          }
          nt4::WsFrame ws_frame;
          while (alive && nt4::TryDecodeWsFrame(it->rx_buf, ws_frame)) {
            if (ws_frame.opcode == nt4::WsOpcode::kText) {
              try {
                const auto j = nlohmann::json::parse(ws_frame.payload.begin(),
                                                     ws_frame.payload.end());
                if (j.is_object()) {
                  if (j.contains("select_camera") &&
                      j["select_camera"].is_string()) {
                    it->selected_camera_key =
                        j["select_camera"].get<std::string>();
                    it->last_sent_ns.erase(it->selected_camera_key);
                    it->last_sent_seq.erase(it->selected_camera_key);
                  }
                  if (j.contains("view") && j["view"].is_string()) {
                    const auto v = j["view"].get<std::string>();
                    if (v == "detail" || v == "overview") {
                      it->view = v;
                      it->last_sent_ns.clear();
                      it->last_sent_seq.clear();
                    }
                  }
                }
              } catch (...) {
              }
            } else if (ws_frame.opcode == nt4::WsOpcode::kPing) {
              auto pong = nt4::EncodeWsFrame(
                  nt4::WsOpcode::kPong, ws_frame.payload.data(),
                  ws_frame.payload.size(), /*masked=*/false);
              if (!SendAllFd(it->fd, pong.data(), pong.size(), 200)) {
                alive = false;
              }
            } else if (ws_frame.opcode == nt4::WsOpcode::kClose) {
              const size_t code_len = ws_frame.payload.size() >= 2 ? 2u : 0u;
              auto close_reply = nt4::EncodeWsFrame(
                  nt4::WsOpcode::kClose,
                  code_len ? ws_frame.payload.data() : nullptr, code_len,
                  /*masked=*/false);
              SendAllFd(it->fd, close_reply.data(), close_reply.size(), 100);
              alive = false;
            }
          }
        }
      }

      if (!alive) {
        ::close(it->fd);
        it = ws_clients_.erase(it);
      } else {
        ++it;
      }
    }

    if (ws_clients_.empty()) continue;

    // 2. Push JSON state snapshots every 2s (0.5 Hz) or immediately on mutation
    std::optional<std::vector<uint8_t>> state_ws_frame;
    for (auto it = ws_clients_.begin(); it != ws_clients_.end();) {
      const bool need_state =
          (it->last_state_version_sent != cur_state_ver) ||
          (now_ns - it->last_state_push_ns >= 2'000'000'000LL);
      if (need_state) {
        if (!state_ws_frame.has_value()) {
          nlohmann::json msg = {
              {"type", "state"},
              {"snapshot", BuildAppSnapshotJson()},
          };
          const std::string s = msg.dump();
          state_ws_frame = nt4::EncodeWsFrame(
              nt4::WsOpcode::kText,
              reinterpret_cast<const uint8_t*>(s.data()), s.size(), false);
        }
        if (!SendAllFd(it->fd, state_ws_frame->data(), state_ws_frame->size(),
                       300)) {
          ::close(it->fd);
          it = ws_clients_.erase(it);
          continue;
        }
        it->last_state_push_ns = now_ns;
        it->last_state_version_sent = cur_state_ver;
      }
      ++it;
    }

    if (ws_clients_.empty()) continue;

    // 3. Stream JPEG VIS2 packets per camera with primary vs thumbnail policy
    auto cams = SnapshotCameras();
    for (const auto& cam : cams) {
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
      size_t primary_wire_bytes = 0, thumb_wire_bytes = 0;
      bool recorded_primary_bw = false, recorded_thumb_bw = false;

      for (auto it = ws_clients_.begin(); it != ws_clients_.end();) {
        const bool is_primary =
            (it->view == "detail" && it->selected_camera_key == cam->stable_key);
        const int64_t interval_ns =
            is_primary ? primary_interval_ns : thumb_interval_ns;
        const int64_t last_ns = it->last_sent_ns[cam->stable_key];
        if (now_ns - last_ns < interval_ns) {
          ++it;
          continue;
        }

        if (is_primary && !primary_built) {
          auto pkt = BuildVis2PacketForCamera(cam.get(), false, now_ns,
                                              primary_seq, primary_fresh);
          primary_ws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, pkt.data(),
                                          pkt.size(), false);
          primary_wire_bytes = primary_ws.size();
          primary_built = true;
        } else if (!is_primary && !thumb_built) {
          auto pkt = BuildVis2PacketForCamera(cam.get(), true, now_ns,
                                              thumb_seq, thumb_fresh);
          thumb_ws = nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, pkt.data(),
                                        pkt.size(), false);
          thumb_wire_bytes = thumb_ws.size();
          thumb_built = true;
        }

        const auto& ws_bytes = is_primary ? primary_ws : thumb_ws;
        const uint64_t cur_seq = is_primary ? primary_seq : thumb_seq;
        const bool is_fresh = is_primary ? primary_fresh : thumb_fresh;
        const size_t wire_bytes =
            is_primary ? primary_wire_bytes : thumb_wire_bytes;

        if (is_fresh && it->last_sent_seq[cam->stable_key] == cur_seq &&
            cur_seq > 0) {
          ++it;
          continue;
        }
        if (!is_fresh && (now_ns - last_ns < 500'000'000LL)) {
          ++it;
          continue;
        }

        if (!SendAllFd(it->fd, ws_bytes.data(), ws_bytes.size(), 300)) {
          ::close(it->fd);
          it = ws_clients_.erase(it);
          continue;
        }

        it->last_sent_ns[cam->stable_key] = now_ns;
        if (is_fresh) it->last_sent_seq[cam->stable_key] = cur_seq;

        // Record TRUE post-encode WebSocket wire bytes!
        if (is_primary && !recorded_primary_bw) {
          std::lock_guard lk(cam->mu);
          cam->bitrate_tracker.RecordBytes(now_ns, wire_bytes);
          recorded_primary_bw = true;
        } else if (!is_primary && !recorded_thumb_bw) {
          std::lock_guard lk(cam->mu);
          cam->bitrate_tracker.RecordBytes(now_ns, wire_bytes);
          recorded_thumb_bw = true;
        }
        ++it;
      }
    }
  }
}

void VisionServer::ApplyFieldLayoutLocked(const FieldLayout& layout,
                                          const std::string& path,
                                          bool update_synthetic_sources) {
  layout_ = layout;
  layout_path_ = path;
  for (const auto& cam : cameras_) {
    if (cam->pipeline) cam->pipeline->UpdateFieldLayout(layout_);
    if (update_synthetic_sources) {
      std::lock_guard slk(cam->source_mu);
      if (cam->synthetic_source) {
        cam->synthetic_source->UpdateFieldLayout(layout_);
      }
    }
  }
  BumpStateVersion();
}

void VisionServer::ApplyImportedConfigLocked(const VisionConfig& imported) {
  match_lock_ = imported.match_lock;
  disagreement_threshold_m_ = imported.disagreement_threshold_m;
  disagreement_threshold_deg_ = imported.disagreement_threshold_deg;

  if (!imported.field_layout_path.empty() &&
      imported.field_layout_path != layout_path_) {
    FieldLayout fl;
    std::string rpath, err;
    if (LoadPresetFieldLayout(imported.field_layout_path, &fl, &rpath, &err)) {
      ApplyFieldLayoutLocked(fl, rpath, true);
    }
  }

  if (nt4_adapter_) {
    auto nt_cfg = Nt4ConfigFromSettings(imported.nt4);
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
    bool was_enabled = false;
    {
      std::lock_guard lk(cam->mu);
      was_enabled = cam->config.enabled;
      cam->config = src;
      cam->config.stable_key = cam->stable_key;
    }
    if (cam->pipeline) {
      cam->pipeline->UpdateDetectorSettings(src.detector);
      cam->pipeline->UpdateExtrinsics(src.extrinsics);
    }
    {
      std::lock_guard slk(cam->source_mu);
      if (cam->source) {
        cam->source->SetMode(src.requested_mode);
        cam->source->SetControls(src.controls);
        if (src.enabled && !was_enabled) {
          cam->source->Start();
        } else if (!src.enabled && was_enabled) {
          cam->source->Stop();
        }
      }
      if (cam->synthetic_source) {
        cam->synthetic_source->UpdateExtrinsics(src.extrinsics);
        if (const auto* cal = src.FindCalibration(src.requested_mode.width,
                                                  src.requested_mode.height)) {
          cam->synthetic_source->UpdateCameraModel(cal->camera_model);
        }
      }
    }
    SyncCameraCalibrationState(cam.get());
  }
  BumpStateVersion();
}

void VisionServer::ClearFaultScenarioLocked() {
  health_monitor_.ClearSimulatedOverrides();
  const int64_t now_ns = steady_now_ns();
  for (const auto& cam : cameras_) {
    {
      std::lock_guard slk(cam->source_mu);
      if (cam->synthetic_source) {
        cam->synthetic_source->ClearFaultInjection();
      }
    }
    std::lock_guard lk(cam->mu);
    cam->port_swapped = false;
    cam->last_fps_window_ns = now_ns;
    cam->last_fps_frames = cam->frames_processed;
    cam->fps_window_valid = false;
  }

  if (fault_backup_.active) {
    if (fault_backup_.nt4_modified && nt4_adapter_) {
      nt4_adapter_->Reconfigure(fault_backup_.nt4_config);
      if (fault_backup_.nt4_config.enabled) {
        nt4_adapter_->Start();
      } else {
        nt4_adapter_->Stop();
      }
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
        std::lock_guard slk(it->second->source_mu);
        if (it->second->source) it->second->source->SetControls(ctrl);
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
  if (!config_.demo_mode) {
    if (http_status) *http_status = 403;
    if (error) {
      *error = "Fault simulation is disabled in live robot mode.";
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

  if (scenario == "unplug") {
    if (!require_target()) return false;
    std::lock_guard slk(target->source_mu);
    if (target->synthetic_source) {
      SyntheticFaultInjection fi;
      fi.os_fault = CameraFault::kBusDropped;
      fi.freeze_frames = true;
      fi.fault_message = "USB camera unplugged / dropped off the bus.";
      target->synthetic_source->SetFaultInjection(fi);
    }
    active_fault_camera_ = target->stable_key;
  } else if (scenario == "swap_ports") {
    if (cameras_.size() < 2) {
      if (http_status) *http_status = 400;
      if (error) *error = "swap_ports requires at least 2 cameras";
      return false;
    }
    auto c0 = cameras_[0];
    auto c1 = cameras_[1];
    CameraExtrinsics e0, e1;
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
    {
      std::lock_guard slk(c0->source_mu);
      if (c0->synthetic_source) {
        SyntheticFaultInjection fi0;
        fi0.render_extrinsics_override = e1;
        c0->synthetic_source->SetFaultInjection(fi0);
      }
    }
    {
      std::lock_guard slk(c1->source_mu);
      if (c1->synthetic_source) {
        SyntheticFaultInjection fi1;
        fi1.render_extrinsics_override = e0;
        c1->synthetic_source->SetFaultInjection(fi1);
      }
    }
    active_fault_camera_ = c0->stable_key;
  } else if (scenario == "half_fps") {
    if (!require_target()) return false;
    std::lock_guard slk(target->source_mu);
    if (target->synthetic_source) {
      SyntheticFaultInjection fi;
      fi.fps_multiplier = 0.5;
      target->synthetic_source->SetFaultInjection(fi);
    }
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
    {
      std::lock_guard slk(target->source_mu);
      if (target->source) target->source->SetControls(forced_ctrl);
      if (target->synthetic_source) {
        SyntheticFaultInjection fi;
        fi.ignore_manual_exposure = true;
        fi.manual_exposure_supported = false;
        fi.forced_actual_exposure_ms = 16.6;
        target->synthetic_source->SetFaultInjection(fi);
      }
    }
    active_fault_camera_ = target->stable_key;
  } else if (scenario == "permission_denied") {
    if (!require_target()) return false;
    std::lock_guard slk(target->source_mu);
    if (target->synthetic_source) {
      SyntheticFaultInjection fi;
      fi.os_fault = CameraFault::kPermissionDenied;
      fi.freeze_frames = true;
      fi.fault_message = std::string(
          CameraFaultDescription(CameraFault::kPermissionDenied));
      target->synthetic_source->SetFaultInjection(fi);
    }
    active_fault_camera_ = target->stable_key;
  } else if (scenario == "device_in_use") {
    if (!require_target()) return false;
    std::lock_guard slk(target->source_mu);
    if (target->synthetic_source) {
      SyntheticFaultInjection fi;
      fi.os_fault = CameraFault::kDeviceInUse;
      fi.freeze_frames = true;
      fi.fault_message =
          std::string(CameraFaultDescription(CameraFault::kDeviceInUse));
      target->synthetic_source->SetFaultInjection(fi);
    }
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
    {
      std::lock_guard slk(target->source_mu);
      if (target->source) neg = target->source->NegotiatedMode();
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
      std::lock_guard slk(cam->source_mu);
      if (cam->synthetic_source) {
        SyntheticFaultInjection fi;
        fi.inject_unknown_tags = true;
        fi.unknown_tag_id_offset = 50;
        cam->synthetic_source->SetFaultInjection(fi);
      }
    }
  } else if (scenario == "steep_angle") {
    if (!require_target()) return false;
    std::lock_guard slk(target->source_mu);
    if (target->synthetic_source) {
      SyntheticFaultInjection fi;
      fi.inject_steep_angle_tag = true;
      target->synthetic_source->SetFaultInjection(fi);
    }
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
    std::lock_guard slk(perturb->source_mu);
    if (perturb->synthetic_source) {
      SyntheticFaultInjection fi;
      fi.inject_extrinsics_offset = true;
      fi.extrinsics_offset =
          CameraExtrinsics::FromXyzYprDeg(0.65, 0.28, 0.0, 18.0, 0.0, 0.0);
      perturb->synthetic_source->SetFaultInjection(fi);
    }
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

void VisionServer::HandleHttpClient(int cfd) {
  timeval tv{.tv_sec = 2, .tv_usec = 0};
  ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
  ::setsockopt(cfd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

  std::string req;
  char buf[4096];
  size_t header_end = std::string::npos;
  while (req.size() < 65536) {
    const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    req.append(buf, static_cast<size_t>(n));
    header_end = req.find("\r\n\r\n");
    if (header_end != std::string::npos) break;
  }
  if (header_end == std::string::npos) {
    ::close(cfd);
    return;
  }

  const std::string cl_str =
      ExtractHeader(req.substr(0, header_end + 2), "Content-Length");
  size_t content_len = 0;
  if (!cl_str.empty()) {
    try {
      content_len = std::min<size_t>(std::stoul(cl_str), 2u * 1024u * 1024u);
    } catch (...) {
    }
  }
  while (req.size() < header_end + 4 + content_len) {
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

  if (method == "OPTIONS") {
    SendHttpResponse(cfd, 204, "text/plain", nullptr, 0);
    ::close(cfd);
    return;
  }

  // WebSocket upgrade at /ws
  if (path == "/ws") {
    const std::string ws_key =
        ExtractHeader(req.substr(0, header_end + 2), "Sec-WebSocket-Key");
    if (ws_key.empty()) {
      SendJson(cfd, 400, {{"error", "missing Sec-WebSocket-Key"}});
      ::close(cfd);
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
      ::close(cfd);
      return;
    }
    const int flags = ::fcntl(cfd, F_GETFL, 0);
    if (flags >= 0) ::fcntl(cfd, F_SETFL, flags | O_NONBLOCK);

    WsClient client;
    client.fd = cfd;
    client.view = "overview";
    auto cams = SnapshotCameras();
    if (!cams.empty()) {
      client.selected_camera_key = cams[0]->stable_key;
    }
    std::lock_guard lock(ws_mu_);
    ws_clients_.push_back(std::move(client));
    return;  // Socket now owned by ws_clients_
  }

  // ---- Primary State & Legacy Read Endpoints ----
  if (method == "GET" && path == "/api/state") {
    SendJson(cfd, 200, BuildAppSnapshotJson());
    ::close(cfd);
    return;
  }

  if (method == "GET" && path == "/api/status") {
    const auto s = BuildLegacyStatusJson();
    SendHttpResponse(cfd, 200, "application/json; charset=utf-8",
                     reinterpret_cast<const uint8_t*>(s.data()), s.size());
    ::close(cfd);
    return;
  }

  if (method == "GET" && path == "/api/cameras") {
    const auto s = BuildLegacyCamerasJson();
    SendHttpResponse(cfd, 200, "application/json; charset=utf-8",
                     reinterpret_cast<const uint8_t*>(s.data()), s.size());
    ::close(cfd);
    return;
  }

  if (method == "POST" && path == "/api/cameras/rescan") {
    RescanLiveCameras(/*force_reopen=*/true);
    SendJson(cfd, 200, BuildAppSnapshotJson());
    ::close(cfd);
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
    ::close(cfd);
    return;
  }

  if (method == "POST" && path == "/api/config/save") {
    std::string err;
    bool ok = false;
    {
      std::lock_guard lock(config_mu_);
      const auto cfg = BuildVisionConfigLocked();
      ok = SaveToFile(config_path_, cfg, &err);
      if (ok) {
        saved_config_hash_ = ConfigContentHash(cfg);
      }
    }
    if (!ok) {
      SendJson(cfd, 500,
               {{"error", err.empty() ? "failed to save config" : err}});
    } else {
      BumpStateVersion();
      SendJson(cfd, 200, BuildAppSnapshotJson());
    }
    ::close(cfd);
    return;
  }

  if (method == "POST" && path == "/api/config/import") {
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        ::close(cfd);
        return;
      }
    }
    try {
      const auto j = nlohmann::json::parse(body);
      VisionConfig imported;
      std::string err;
      if (!ImportJson(j, &imported, &err)) {
        SendJson(cfd, 400, {{"error", err}});
        ::close(cfd);
        return;
      }
      {
        std::lock_guard lock(config_mu_);
        ApplyImportedConfigLocked(imported);
      }
      SendJson(cfd, 200, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, 400, {{"error", e.what()}});
    }
    ::close(cfd);
    return;
  }

  if (method == "POST" && path == "/api/config/match-lock") {
    try {
      const auto j = body.empty() ? nlohmann::json::object()
                                  : nlohmann::json::parse(body);
      if (!j.contains("locked") || !j["locked"].is_boolean()) {
        SendJson(cfd, 400, {{"error", "expected boolean field 'locked'"}});
        ::close(cfd);
        return;
      }
      {
        std::lock_guard lock(config_mu_);
        match_lock_ = j["locked"].get<bool>();
      }
      BumpStateVersion();
      SendJson(cfd, 200, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, 400, {{"error", e.what()}});
    }
    ::close(cfd);
    return;
  }

  // ---- NT4, Field Layout, Fusion, Fault Simulation ----
  if (method == "POST" && path == "/api/nt4") {
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        ::close(cfd);
        return;
      }
    }
    try {
      const auto j = nlohmann::json::parse(body);
      auto cfg = nt4_adapter_->GetConfig();
      if (j.contains("enabled")) cfg.enabled = j["enabled"].get<bool>();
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
      nt4_adapter_->Reconfigure(cfg);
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
    ::close(cfd);
    return;
  }

  if (method == "POST" && path == "/api/fusion") {
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        ::close(cfd);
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
    ::close(cfd);
    return;
  }

  if (method == "POST" && path == "/api/layout") {
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        ::close(cfd);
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
          new_path = "custom:" + new_layout.name;
        }
      } else if (j.contains("field-tags") || j.contains("tags")) {
        ok = LoadFieldLayoutFromJson(body, 0.1651, &new_layout, &err);
        new_path = "custom:" + new_layout.name;
      } else {
        err = "Expected 'preset' or 'json' field layout payload";
      }

      if (!ok) {
        SendJson(cfd, 400, {{"error", err}});
        ::close(cfd);
        return;
      }
      {
        std::lock_guard lock(config_mu_);
        ApplyFieldLayoutLocked(new_layout, new_path, true);
      }
      SendJson(cfd, 200, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, 400, {{"error", e.what()}});
    }
    ::close(cfd);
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
        ::close(cfd);
        return;
      }
      SendJson(cfd, 200, BuildAppSnapshotJson());
    } catch (const std::exception& e) {
      SendJson(cfd, 400, {{"error", e.what()}});
    }
    ::close(cfd);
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
        ::close(cfd);
        return;
      }
      SendJson(cfd, 200, BuildAppSnapshotJson());
      ::close(cfd);
      return;
    }

    auto cam = FindCamera(cam_key);
    if (!cam) {
      SendJson(cfd, 404, {{"error", "Camera not found: " + cam_key}});
      ::close(cfd);
      return;
    }

    if (method == "GET" && cam_suffix == "/frame.bmp") {
      std::vector<uint8_t> bmp;
      {
        std::lock_guard lk(cam->mu);
        if (!cam->latest_gray.empty() && cam->latest_w > 0 &&
            cam->latest_h > 0) {
          bmp = EncodeGray8Bmp(cam->latest_gray.data(), cam->latest_w,
                               cam->latest_h);
        }
      }
      if (bmp.empty()) {
        SendJson(cfd, 503, {{"error", "no frame available yet"}});
      } else {
        SendHttpResponse(cfd, 200, "image/bmp", bmp.data(), bmp.size());
      }
      ::close(cfd);
      return;
    }

    if (method == "POST" && cam_suffix == "/identify") {
      {
        std::lock_guard lk(cam->mu);
        cam->identify_until_ns = steady_now_ns() + kIdentifyPulseDurationNs;
      }
      BumpStateVersion();
      SendJson(cfd, 200, BuildAppSnapshotJson());
      ::close(cfd);
      return;
    }

    if (method == "POST" && cam_suffix == "/snapshot") {
      bool ok = false;
      FrameMetadata meta;
      std::vector<uint8_t> gray_copy;
      FrameResult res_copy;
      std::optional<Pose2d> truth_copy;
      {
        std::lock_guard lk(cam->mu);
        if (!cam->latest_gray.empty() && recorder_) {
          meta.camera_id = cam->camera_id;
          meta.sequence_number = cam->latest_result.sequence_number;
          meta.capture_time_ns = cam->latest_result.capture_time_ns;
          meta.width = cam->latest_w;
          meta.height = cam->latest_h;
          meta.stride = cam->latest_w;
          meta.format = PixelFormat::kGray8;
          gray_copy = cam->latest_gray;
          res_copy = cam->latest_result;
          truth_copy = cam->latest_truth;
        }
      }
      if (!gray_copy.empty() && recorder_) {
        auto f = Frame::Borrowed(meta, gray_copy.data(), gray_copy.size());
        ok = recorder_->WriteNow(f, res_copy,
                                 cam->pipeline->GetConfigSnapshot(), "sampled",
                                 truth_copy);
      }
      SendJson(cfd, ok ? 200 : 500,
               {{"saved", ok},
                {"frames_written", recorder_ ? recorder_->frames_written() : 0}});
      ::close(cfd);
      return;
    }

    // All remaining camera routes mutate configuration / calibration -> Match Lock!
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        ::close(cfd);
        return;
      }
    }

    if (method == "POST" && cam_suffix == "/config") {
      try {
        const auto j = nlohmann::json::parse(body);
        std::string old_name;
        bool name_changed = false;
        bool enabled_changed = false;
        bool new_enabled = true;
        bool mode_changed = false;
        CameraMode new_mode;
        bool controls_changed = false;
        CameraControls new_controls;
        bool detector_changed = false;
        DetectorSettings new_detector;
        bool extrinsics_changed = false;
        CameraExtrinsics new_extrinsics;
        bool model_changed = false;
        gpu_apriltags::CameraModel new_model;

        {
          std::lock_guard lk(cam->mu);
          old_name = cam->config.name;
          if (j.contains("name") && j["name"].is_string()) {
            const auto nm = j["name"].get<std::string>();
            if (!nm.empty() && nm != cam->config.name) {
              cam->config.name = nm;
              name_changed = true;
            }
          }
          if (j.contains("enabled") && j["enabled"].is_boolean()) {
            new_enabled = j["enabled"].get<bool>();
            enabled_changed = (new_enabled != cam->config.enabled);
            cam->config.enabled = new_enabled;
          }
          if (j.contains("requested_mode") && j["requested_mode"].is_object()) {
            new_mode = cam->config.requested_mode;
            const auto& m = j["requested_mode"];
            if (m.contains("width")) new_mode.width = m["width"].get<uint32_t>();
            if (m.contains("height")) new_mode.height = m["height"].get<uint32_t>();
            if (m.contains("fps")) new_mode.fps = m["fps"].get<double>();
            if (m.contains("format") && m["format"].is_string()) {
              PixelFormat pf = new_mode.format;
              if (PixelFormatFromString(m["format"].get<std::string>(), &pf)) {
                new_mode.format = pf;
              }
            }
            cam->config.requested_mode = new_mode;
            mode_changed = true;
          }
          if (j.contains("controls") && j["controls"].is_object()) {
            new_controls = cam->config.controls;
            const auto& c = j["controls"];
            if (c.contains("exposure_ms")) {
              new_controls.exposure_ms = c["exposure_ms"].get<double>();
            }
            if (c.contains("gain")) new_controls.gain = c["gain"].get<double>();
            if (c.contains("auto_exposure")) {
              new_controls.auto_exposure = c["auto_exposure"].get<bool>();
            }
            if (c.contains("auto_gain")) {
              new_controls.auto_gain = c["auto_gain"].get<bool>();
            }
            cam->config.controls = new_controls;
            controls_changed = true;
          }
          if (j.contains("detector") && j["detector"].is_object()) {
            cam->config.detector.ApplyJsonPatch(j["detector"]);
            new_detector = cam->config.detector;
            detector_changed = true;
          } else if (j.contains("min_decision_margin") ||
                     j.contains("quad_decimate") || j.contains("backend") ||
                     j.contains("family")) {
            cam->config.detector.ApplyJsonPatch(j);
            new_detector = cam->config.detector;
            detector_changed = true;
          }
          if (j.contains("stream") && j["stream"].is_object()) {
            const auto& s = j["stream"];
            if (s.contains("enabled") && s["enabled"].is_boolean()) {
              cam->config.stream.enabled = s["enabled"].get<bool>();
              if (!cam->config.stream.enabled) {
                cam->bitrate_tracker.Clear();
              }
            }
            if (s.contains("max_fps")) {
              cam->config.stream.max_fps =
                  std::clamp(s["max_fps"].get<double>(), 1.0, 60.0);
            }
            if (s.contains("scale")) {
              cam->config.stream.scale =
                  std::clamp(s["scale"].get<double>(), 0.2, 1.0);
            }
            if (s.contains("quality")) {
              cam->config.stream.quality =
                  std::clamp(s["quality"].get<int>(), 10, 100);
            }
          }
          if (j.contains("extrinsics") && j["extrinsics"].is_object()) {
            new_extrinsics = cam->config.extrinsics;
            const auto& e = j["extrinsics"];
            if (e.contains("x_m")) new_extrinsics.x_m = e["x_m"].get<double>();
            if (e.contains("y_m")) new_extrinsics.y_m = e["y_m"].get<double>();
            if (e.contains("z_m")) new_extrinsics.z_m = e["z_m"].get<double>();
            if (e.contains("roll_deg")) {
              new_extrinsics.roll_rad = e["roll_deg"].get<double>() * kDegToRad;
            } else if (e.contains("roll_rad")) {
              new_extrinsics.roll_rad = e["roll_rad"].get<double>();
            }
            if (e.contains("pitch_deg")) {
              new_extrinsics.pitch_rad =
                  e["pitch_deg"].get<double>() * kDegToRad;
            } else if (e.contains("pitch_rad")) {
              new_extrinsics.pitch_rad = e["pitch_rad"].get<double>();
            }
            if (e.contains("yaw_deg")) {
              new_extrinsics.yaw_rad = e["yaw_deg"].get<double>() * kDegToRad;
            } else if (e.contains("yaw_rad")) {
              new_extrinsics.yaw_rad = e["yaw_rad"].get<double>();
            }
            cam->config.extrinsics = new_extrinsics;
            extrinsics_changed = true;
          }
          if (j.contains("distortion_model") &&
              j["distortion_model"].is_string()) {
            const auto dm = j["distortion_model"].get<std::string>();
            const auto w = static_cast<int>(cam->config.requested_mode.width);
            const auto h = static_cast<int>(cam->config.requested_mode.height);
            if (dm == "pinhole") {
              new_model = gpu_apriltags::CameraModel::make_pinhole(
                  820.0, 820.0, w * 0.5, h * 0.5, w, h);
            } else if (dm == "kannala_brandt") {
              new_model = gpu_apriltags::CameraModel::make_kannala_brandt(
                  520.0, 520.0, w * 0.5, h * 0.5, w, h, -0.04, 0.008, -0.001,
                  0.0002);
            } else {
              new_model = DefaultCameraModelForSize(static_cast<uint32_t>(w),
                                                    static_cast<uint32_t>(h));
            }
            const auto rkey = CameraConfigEntry::ResolutionKey(
                static_cast<uint32_t>(w), static_cast<uint32_t>(h));
            auto& rec = cam->config.calibrations[rkey];
            rec.camera_model = new_model;
            if (rec.quality_label == "Uncalibrated") rec.quality_label = "Good";
            model_changed = true;
          }
        }

        if (j.contains("demo_objects_enabled")) {
          demo_objects_enabled_.store(j["demo_objects_enabled"].get<bool>());
        }
        if (j.contains("auto_record")) {
          auto_record_.store(j["auto_record"].get<bool>());
        }

        if (name_changed && nt4_adapter_ && !old_name.empty()) {
          nt4_adapter_->UnpublishCamera(old_name);
        }
        if (detector_changed && cam->pipeline) {
          cam->pipeline->UpdateDetectorSettings(new_detector);
        }
        if (extrinsics_changed) {
          if (cam->pipeline) cam->pipeline->UpdateExtrinsics(new_extrinsics);
          std::lock_guard slk(cam->source_mu);
          if (cam->synthetic_source) {
            cam->synthetic_source->UpdateExtrinsics(new_extrinsics);
          }
        }
        if (mode_changed) {
          {
            // Safe SetMode without calling mailbox.Reserve while running!
            std::lock_guard slk(cam->source_mu);
            if (cam->source) cam->source->SetMode(new_mode);
          }
          SyncCameraCalibrationState(cam.get());
        }
        if (controls_changed) {
          std::lock_guard slk(cam->source_mu);
          if (cam->source) cam->source->SetControls(new_controls);
        }
        if (model_changed) {
          if (cam->pipeline) cam->pipeline->UpdateCalibration(new_model, true);
          std::lock_guard slk(cam->source_mu);
          if (cam->synthetic_source) {
            cam->synthetic_source->UpdateCameraModel(new_model);
          }
        }
        if (enabled_changed) {
          std::lock_guard slk(cam->source_mu);
          if (cam->source) {
            if (new_enabled) {
              {
                std::lock_guard lk(cam->mu);
                cam->started_ns = steady_now_ns();
              }
              cam->source->Start();
            } else {
              cam->source->Stop();
              if (nt4_adapter_) {
                std::string cname;
                {
                  std::lock_guard lk(cam->mu);
                  cname = cam->config.name;
                }
                nt4_adapter_->UnpublishCamera(cname);
              }
            }
          }
        }

        BumpStateVersion();
        SendJson(cfd, 200, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, 400, {{"error", e.what()}});
      }
      ::close(cfd);
      return;
    }

    if (method == "POST" && cam_suffix == "/copy-from") {
      try {
        const auto j = nlohmann::json::parse(body);
        const std::string src_key = j.value("source_key", std::string(""));
        auto src = FindCamera(src_key);
        if (!src) {
          SendJson(cfd, 404, {{"error", "Source camera not found: " + src_key}});
          ::close(cfd);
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
          ::close(cfd);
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
        if (copy_det && cam->pipeline) {
          cam->pipeline->UpdateDetectorSettings(src_cfg.detector);
        }
        if (copy_ctrl) {
          std::lock_guard slk(cam->source_mu);
          if (cam->source) cam->source->SetControls(src_cfg.controls);
        }
        if (copy_cal) {
          SyncCameraCalibrationState(cam.get());
        }
        BumpStateVersion();
        SendJson(cfd, 200, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, 400, {{"error", e.what()}});
      }
      ::close(cfd);
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/start") {
      try {
        const auto j = body.empty() ? nlohmann::json::object()
                                    : nlohmann::json::parse(body);
        CameraMode mode;
        {
          std::lock_guard slk(cam->source_mu);
          if (cam->source) mode = cam->source->NegotiatedMode();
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
        }
        BumpStateVersion();
        SendJson(cfd, 200, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, 400, {{"error", e.what()}});
      }
      ::close(cfd);
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/capture") {
      try {
        const auto j = body.empty() ? nlohmann::json::object()
                                    : nlohmann::json::parse(body);
        const int64_t now_ns = steady_now_ns();
        CalibrationSampleResult sres;
        bool is_synthetic = false;
        {
          std::lock_guard slk(cam->source_mu);
          is_synthetic = (cam->synthetic_source != nullptr);
        }
        {
          std::lock_guard lk(cam->mu);
          if (!cam->calibration_session.IsActive()) {
            SendJson(cfd, 400, {{"error", "Calibration session is not active"}});
            ::close(cfd);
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
            // Live camera: uses session's configured AprilGrid or SingleTag board_spec!
            sres = cam->calibration_session.AddTagDetectionsSample(
                cam->latest_result.tags, now_ns);
          }
        }
        if (!sres.accepted && !sres.reason.empty() && !is_synthetic) {
          SendJson(cfd, 400, {{"error", sres.reason}});
          ::close(cfd);
          return;
        }
        BumpStateVersion();
        SendJson(cfd, 200, BuildAppSnapshotJson());
      } catch (const std::exception& e) {
        SendJson(cfd, 400, {{"error", e.what()}});
      }
      ::close(cfd);
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/solve") {
      CalibrationSolveResult solve_res;
      {
        std::lock_guard lk(cam->mu);
        solve_res = cam->calibration_session.Solve(&cam->config);
      }
      if (!solve_res.success) {
        SendJson(cfd, 400,
                 {{"error", solve_res.error.empty()
                                ? "Calibration solve failed"
                                : solve_res.error}});
        ::close(cfd);
        return;
      }
      SyncCameraCalibrationState(cam.get());
      BumpStateVersion();
      SendJson(cfd, 200, BuildAppSnapshotJson());
      ::close(cfd);
      return;
    }

    if (method == "POST" && cam_suffix == "/calibrate/cancel") {
      {
        std::lock_guard lk(cam->mu);
        cam->calibration_session.Cancel();
      }
      BumpStateVersion();
      SendJson(cfd, 200, BuildAppSnapshotJson());
      ::close(cfd);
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
    ::close(cfd);
    return;
  }

  if (method == "DELETE" && path.rfind("/api/recordings/", 0) == 0) {
    {
      std::lock_guard lock(config_mu_);
      if (match_lock_) {
        SendMatchLocked(cfd);
        ::close(cfd);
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
    ::close(cfd);
    return;
  }

  if (method == "GET" && path.rfind("/api/recordings/", 0) == 0) {
    const std::string fname =
        UrlDecode(path.substr(std::strlen("/api/recordings/")));
    if (fname.find("..") == std::string::npos &&
        fname.find('/') == std::string::npos) {
      const auto fpath = config_.record_dir / fname;
      std::ifstream in(fpath, std::ios::binary);
      if (in.is_open()) {
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
        SendHttpResponse(cfd, 200, MimeTypeForPath(fpath), bytes.data(),
                         bytes.size());
        ::close(cfd);
        return;
      }
    }
    SendJson(cfd, 404, {{"error", "recording not found"}});
    ::close(cfd);
    return;
  }

  // ---- Static Web UI from web_dir ----
  if (method == "GET") {
    std::string rel =
        (path == "/" || path.empty()) ? "index.html" : path.substr(1);
    if (rel.find("..") == std::string::npos) {
      auto target = config_.web_dir / rel;
      std::error_code ec;
      if (!std::filesystem::is_regular_file(target, ec) &&
          path.rfind("/api/", 0) != 0) {
        target = config_.web_dir / "index.html";
      }
      if (std::filesystem::is_regular_file(target, ec)) {
        std::ifstream in(target, std::ios::binary);
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
        SendHttpResponse(cfd, 200, MimeTypeForPath(target), bytes.data(),
                         bytes.size());
        ::close(cfd);
        return;
      }
    }
  }

  SendJson(cfd, 404, {{"error", "not found"}, {"path", path}});
  ::close(cfd);
}

}  // namespace vision::server
