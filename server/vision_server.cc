#include "server/vision_server.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <nlohmann/json.hpp>
#include <sstream>

#include "adapters/networktables/nt4_wire.hpp"
#include "core/time.hpp"

namespace vision::server {
namespace {

bool SendAllFd(int fd, const uint8_t* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::send(fd, data + off, len - off,
#ifdef MSG_NOSIGNAL
                             MSG_NOSIGNAL
#else
                             0
#endif
    );
    if (n <= 0) return false;
    off += static_cast<size_t>(n);
  }
  return true;
}

void SendHttpResponse(int fd, int status, const std::string& status_text,
                      const std::string& content_type, const uint8_t* body,
                      size_t body_len) {
  std::ostringstream hdr;
  hdr << "HTTP/1.1 " << status << " " << status_text << "\r\n"
      << "Content-Type: " << content_type << "\r\n"
      << "Content-Length: " << body_len << "\r\n"
      << "Access-Control-Allow-Origin: *\r\n"
      << "Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n"
      << "Access-Control-Allow-Headers: Content-Type\r\n"
      << "Cache-Control: no-store\r\n"
      << "Connection: close\r\n\r\n";
  const std::string h = hdr.str();
  SendAllFd(fd, reinterpret_cast<const uint8_t*>(h.data()), h.size());
  if (body && body_len > 0) SendAllFd(fd, body, body_len);
}

void SendJson(int fd, int status, const nlohmann::json& j) {
  const std::string s = j.dump();
  SendHttpResponse(fd, status, status == 200 ? "OK" : "Error",
                   "application/json; charset=utf-8",
                   reinterpret_cast<const uint8_t*>(s.data()), s.size());
}

std::string MimeTypeForPath(const std::filesystem::path& p) {
  const auto ext = p.extension().string();
  if (ext == ".html") return "text/html; charset=utf-8";
  if (ext == ".js" || ext == ".mjs") return "application/javascript; charset=utf-8";
  if (ext == ".css") return "text/css; charset=utf-8";
  if (ext == ".svg") return "image/svg+xml";
  if (ext == ".json") return "application/json; charset=utf-8";
  if (ext == ".png") return "image/png";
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

}  // namespace

VisionServer::VisionServer(ServerConfig config)
    : config_(std::move(config)),
      demo_objects_enabled_(config_.demo_objects_enabled) {}

VisionServer::~VisionServer() { Stop(); }

bool VisionServer::Start() {
  if (running_.exchange(true)) return true;
  start_time_ns_ = steady_now_ns();

  // 1. Load field layout
  std::string err;
  if (!config_.field_layout_path.empty() &&
      LoadFieldLayoutFromFile(config_.field_layout_path, 0.1651, &layout_,
                              &err)) {
    // Loaded custom field layout
  } else {
    layout_ = MakeDefaultDemoFieldLayout(0.1651);
  }

  // 2. Configure camera model, extrinsics, and pipeline
  const auto cam_model = gpu_apriltags::CameraModel::make_brown_conrady(
      820.0, 820.0, config_.width * 0.5, config_.height * 0.5,
      static_cast<int>(config_.width), static_cast<int>(config_.height),
      -0.06, 0.015, 0.0, 0.0);
  const auto extrinsics =
      CameraExtrinsics::FromXyzYprDeg(0.25, 0.0, 0.48, 0.0, -5.0, 0.0);

  PipelineConfig pcfg;
  pcfg.camera_id = 0;
  pcfg.camera_name = config_.camera_name;
  pcfg.detector.backend = "auto";
  pcfg.detector.gpu_pipeline_mode = gpu_apriltags::PipelineMode::SparseMegakernel;
  pcfg.detector.gpu_roi_mode = gpu_apriltags::RoiMode::DirectEsmTracking;
  pcfg.detector.min_decision_margin = 18.0;
  pcfg.camera_model = cam_model;
  pcfg.extrinsics = extrinsics;
  pcfg.layout = layout_;
  pipeline_ = std::make_unique<VisionPipeline>(pcfg);

  // Demo extensible object detector (demonstrates non-AprilTag 2D detections
  // rendered cleanly alongside AprilTag quads in the UI & NT4 JSON!).
  pipeline_->AddCustomDetector(
      "demo_game_piece", [this](const Frame& f, const uint8_t*) {
        std::vector<GenericDetection> out;
        if (!demo_objects_enabled_.load(std::memory_order_relaxed)) return out;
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
        d.metrics["yaw_deg"] = ((cx - f.width() * 0.5) / f.width()) * 62.0;
        out.push_back(std::move(d));
        return out;
      });

  recorder_ = std::make_unique<FrameRecorder>(
      FrameRecorder::Options{.output_dir = config_.record_dir});

  nt4_adapter_ = std::make_unique<nt4::NetworkTablesAdapter>(config_.nt4_config);
  if (config_.nt4_config.enabled) {
    nt4_adapter_->Start();
  }

  // 3. Create camera source (live OS capture or synthetic animated 3D demo)
  mailbox_.Reserve(static_cast<size_t>(config_.width) * config_.height);
  if (config_.demo_mode || config_.camera_device.empty() ||
      config_.camera_device == "synthetic") {
    SyntheticCameraSource::Options sopts;
    sopts.source.camera_id = 0;
    sopts.source.name = config_.camera_name;
    sopts.source.width = config_.width;
    sopts.source.height = config_.height;
    sopts.source.fps = config_.fps;
    sopts.camera_model = cam_model;
    sopts.extrinsics = extrinsics;
    sopts.layout = layout_;
    auto syn = std::make_unique<SyntheticCameraSource>(std::move(sopts));
    synthetic_source_ = syn.get();
    source_ = std::move(syn);
  } else {
    CameraSourceConfig scfg;
    scfg.camera_id = 0;
    scfg.name = config_.camera_name;
    scfg.device_path = config_.camera_device;
    scfg.width = config_.width;
    scfg.height = config_.height;
    scfg.fps = config_.fps;
    source_ = CreatePlatformCameraSource(scfg);
  }

  if (source_) {
    source_->SetFrameCallback([this](const Frame& f) {
      {
        std::lock_guard lock(state_mu_);
        ++frames_captured_;
      }
      mailbox_.Publish(f);
    });
    source_->Start();
  }

  // 4. Bind HTTP + WebSocket listening socket
  listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd_ < 0) {
    running_.store(false);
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
      ::listen(listen_fd_, 16) != 0) {
    ::close(listen_fd_);
    listen_fd_ = -1;
    running_.store(false);
    return false;
  }
  socklen_t alen = sizeof(addr);
  if (::getsockname(listen_fd_, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
    bound_port_.store(ntohs(addr.sin_port), std::memory_order_release);
  }

  pipeline_thread_ = std::thread([this]() { PipelineLoop(); });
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
  if (source_) {
    source_->Stop();
    source_.reset();
    synthetic_source_ = nullptr;
  }
  if (nt4_adapter_) {
    nt4_adapter_->Stop();
  }
  if (pipeline_thread_.joinable()) pipeline_thread_.join();
  if (accept_thread_.joinable()) accept_thread_.join();
  if (broadcast_thread_.joinable()) broadcast_thread_.join();

  std::lock_guard lock(ws_mu_);
  for (auto& c : ws_clients_) {
    if (c.fd >= 0) ::close(c.fd);
  }
  ws_clients_.clear();
}

void VisionServer::PipelineLoop() {
  std::vector<uint8_t> gray_buf;
  last_fps_ns_ = steady_now_ns();
  double smoothed_fps = 0.0;

  while (running_.load(std::memory_order_acquire)) {
    const Frame* f = mailbox_.TakeNewest();
    if (!f) {
      std::this_thread::sleep_for(std::chrono::milliseconds(2));
      continue;
    }

    auto imu_prior = nt4_adapter_ ? nt4_adapter_->LatestImuPrior() : std::nullopt;
    const auto res =
        pipeline_->ProcessFrame(*f, imu_prior ? &(*imu_prior) : nullptr);

    const uint8_t* gray = f->AsGray8(gray_buf);
    const size_t nbytes = static_cast<size_t>(f->width()) * f->height();

    const int64_t now_ns = steady_now_ns();
    uint64_t proc = 0;
    CameraTelemetry tel;
    std::optional<Pose2d> truth;
    if (synthetic_source_) {
      truth = synthetic_source_->LatestGroundTruthPose();
    }

    {
      std::lock_guard lock(state_mu_);
      ++frames_processed_;
      proc = frames_processed_;
      const int64_t dt_ns = now_ns - last_fps_ns_;
      if (dt_ns >= 500'000'000LL) {
        smoothed_fps = static_cast<double>(proc - last_fps_frames_) /
                       (static_cast<double>(dt_ns) * 1e-9);
        last_fps_ns_ = now_ns;
        last_fps_frames_ = proc;
      }

      uint32_t valid_tags = 0;
      for (const auto& t : res.tags) {
        if (t.valid) ++valid_tags;
      }

      tel.camera_id = res.camera_id;
      tel.camera_name = res.camera_name;
      tel.healthy = res.success && (source_ ? source_->IsConnected() : true);
      tel.frames_captured = frames_captured_;
      tel.frames_processed = frames_processed_;
      tel.frames_dropped =
          mailbox_.dropped() + (source_ ? source_->dropped_frames() : 0);
      tel.fps = smoothed_fps > 0.0 ? smoothed_fps : config_.fps;
      tel.latency_ms = res.process_time_us / 1000.0;
      tel.visible_tag_count = valid_tags;

      latest_result_ = res;
      latest_telemetry_ = tel;
      latest_truth_ = truth;
      if (gray && nbytes > 0) {
        latest_gray_.assign(gray, gray + nbytes);
        latest_w_ = f->width();
        latest_h_ = f->height();
      }
    }

    if (nt4_adapter_) {
      nt4_adapter_->PublishFrame(res, tel);
    }
    if (auto_record_.load(std::memory_order_relaxed) && recorder_) {
      recorder_->MaybeRecord(*f, res, pipeline_->GetConfigSnapshot(), truth);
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
    HandleHttpClient(cfd);
  }
}

std::string VisionServer::BuildStatusJson() const {
  const auto pcfg = pipeline_->GetConfigSnapshot();
  const auto nt_cfg = nt4_adapter_->GetConfig();

  nlohmann::json tags_arr = nlohmann::json::array();
  for (const auto& t : pcfg.layout.tags) {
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

  nlohmann::json devices_arr = nlohmann::json::array();
  devices_arr.push_back({{"id", "synthetic"}, {"name", "Synthetic 3D Arena Demo"}});
  for (const auto& d : EnumerateCaptureDevices()) {
    devices_arr.push_back({{"id", d.id}, {"name", d.name}});
  }

  const double uptime_s =
      static_cast<double>(steady_now_ns() - start_time_ns_) * 1e-9;

  std::string dist_name = "brown_conrady";
  if (pcfg.camera_model.distortion_model ==
      gpu_apriltags::DistortionModel::None) {
    dist_name = "pinhole";
  } else if (pcfg.camera_model.distortion_model ==
             gpu_apriltags::DistortionModel::KannalaBrandt) {
    dist_name = "kannala_brandt";
  }

  nlohmann::json j = {
      {"version", "0.1.0"},
      {"uptime_s", uptime_s},
      {"gpu_available", VisionPipeline::IsGpuBackendAvailable()},
      {"active_backend", pipeline_->ActiveBackendName()},
      {"demo_mode", synthetic_source_ != nullptr},
      {"demo_objects_enabled", demo_objects_enabled_.load()},
      {"auto_record", auto_record_.load()},
      {"devices", devices_arr},
      {"field",
       {
           {"name", pcfg.layout.name},
           {"length_m", pcfg.layout.length_m},
           {"width_m", pcfg.layout.width_m},
           {"tags", tags_arr},
       }},
      {"detector", pcfg.detector.ToJson()},
      {"camera_model",
       {
           {"distortion_model", dist_name},
           {"width", pcfg.camera_model.width},
           {"height", pcfg.camera_model.height},
           {"fx", pcfg.camera_model.fx},
           {"fy", pcfg.camera_model.fy},
           {"cx", pcfg.camera_model.cx},
           {"cy", pcfg.camera_model.cy},
       }},
      {"nt4",
       {
           {"enabled", nt_cfg.enabled},
           {"connected", nt4_adapter_->is_connected()},
           {"server_host", nt_cfg.server_host},
           {"server_port", nt_cfg.server_port},
           {"team_number", nt_cfg.team_number},
           {"table_prefix", nt_cfg.table_prefix},
           {"server_offset_us", nt4_adapter_->server_time_offset_us()},
           {"frames_published", nt4_adapter_->frames_published()},
       }},
      {"recording",
       {
           {"output_dir", config_.record_dir.string()},
           {"frames_written", recorder_ ? recorder_->frames_written() : 0},
           {"bytes_written", recorder_ ? recorder_->bytes_written() : 0},
       }},
  };
  return j.dump();
}

std::string VisionServer::BuildCamerasJson() const {
  std::lock_guard lock(state_mu_);
  nlohmann::json cam = {
      {"id", latest_telemetry_.camera_id},
      {"name", latest_telemetry_.camera_name},
      {"healthy", latest_telemetry_.healthy},
      {"fps", latest_telemetry_.fps},
      {"latency_ms", latest_telemetry_.latency_ms},
      {"frames_captured", latest_telemetry_.frames_captured},
      {"frames_processed", latest_telemetry_.frames_processed},
      {"frames_dropped", latest_telemetry_.frames_dropped},
      {"visible_tag_count", latest_telemetry_.visible_tag_count},
      {"result", latest_result_.ToJson()},
  };
  if (latest_truth_.has_value()) {
    cam["truth"] = {{"x_m", latest_truth_->x_m},
                    {"y_m", latest_truth_->y_m},
                    {"yaw_rad", latest_truth_->yaw_rad}};
  }
  return nlohmann::json::array({cam}).dump();
}

std::vector<uint8_t> VisionServer::BuildWsBinaryPacket(uint32_t /*cam_id*/,
                                                       uint64_t& seq_out) {
  std::vector<uint8_t> gray;
  uint32_t w = 0, h = 0;
  nlohmann::json meta;
  {
    std::lock_guard lock(state_mu_);
    seq_out = latest_result_.sequence_number;
    if (latest_gray_.empty() || latest_w_ == 0 || latest_h_ == 0) return {};
    w = latest_w_;
    h = latest_h_;
    gray = latest_gray_;
    meta = {
        {"result", latest_result_.ToJson()},
        {"telemetry",
         {
             {"healthy", latest_telemetry_.healthy},
             {"fps", latest_telemetry_.fps},
             {"latency_ms", latest_telemetry_.latency_ms},
             {"frames_captured", latest_telemetry_.frames_captured},
             {"frames_processed", latest_telemetry_.frames_processed},
             {"frames_dropped", latest_telemetry_.frames_dropped},
             {"visible_tag_count", latest_telemetry_.visible_tag_count},
         }},
        {"nt4_connected", nt4_adapter_ ? nt4_adapter_->is_connected() : false},
        {"nt4_frames", nt4_adapter_ ? nt4_adapter_->frames_published() : 0},
        {"recording_count", recorder_ ? recorder_->frames_written() : 0},
    };
    if (latest_truth_.has_value()) {
      meta["truth"] = {{"x_m", latest_truth_->x_m},
                       {"y_m", latest_truth_->y_m},
                       {"yaw_rad", latest_truth_->yaw_rad}};
    }
  }

  const std::string json_str = meta.dump();
  const uint32_t jlen = static_cast<uint32_t>(json_str.size());
  std::vector<uint8_t> pkt(20 + jlen + gray.size());
  auto put32 = [&](size_t off, uint32_t v) {
    pkt[off + 0] = static_cast<uint8_t>(v & 0xFFu);
    pkt[off + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    pkt[off + 2] = static_cast<uint8_t>((v >> 16) & 0xFFu);
    pkt[off + 3] = static_cast<uint8_t>((v >> 24) & 0xFFu);
  };
  put32(0, 0x31534956u);  // "VIS1"
  put32(4, 0u);
  put32(8, w);
  put32(12, h);
  put32(16, jlen);
  std::memcpy(pkt.data() + 20, json_str.data(), jlen);
  std::memcpy(pkt.data() + 20 + jlen, gray.data(), gray.size());
  return pkt;
}

void VisionServer::BroadcastLoop() {
  while (running_.load(std::memory_order_acquire)) {
    std::this_thread::sleep_for(std::chrono::milliseconds(40));  // ~25 Hz UI stream

    std::lock_guard lock(ws_mu_);
    if (ws_clients_.empty()) continue;

    uint64_t cur_seq = 0;
    auto pkt = BuildWsBinaryPacket(0, cur_seq);
    if (pkt.empty()) continue;

    auto ws_bytes =
        nt4::EncodeWsFrame(nt4::WsOpcode::kBinary, pkt.data(), pkt.size(), false);

    for (auto it = ws_clients_.begin(); it != ws_clients_.end();) {
      if (it->last_seq_sent == cur_seq) {
        ++it;
        continue;
      }
      if (!SendAllFd(it->fd, ws_bytes.data(), ws_bytes.size())) {
        ::close(it->fd);
        it = ws_clients_.erase(it);
      } else {
        it->last_seq_sent = cur_seq;
        ++it;
      }
    }
  }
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
    if (n <= 0) break;
    req.append(buf, static_cast<size_t>(n));
    header_end = req.find("\r\n\r\n");
    if (header_end != std::string::npos) break;
  }
  if (header_end == std::string::npos) {
    ::close(cfd);
    return;
  }

  // Read remaining body if Content-Length is present
  const std::string cl_str = ExtractHeader(req.substr(0, header_end + 2), "Content-Length");
  size_t content_len = 0;
  if (!cl_str.empty()) {
    try {
      content_len = std::min<size_t>(std::stoul(cl_str), 262144);
    } catch (...) {
    }
  }
  while (req.size() < header_end + 4 + content_len) {
    const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
    if (n <= 0) break;
    req.append(buf, static_cast<size_t>(n));
  }

  const std::string body =
      req.substr(header_end + 4, std::min(content_len, req.size() - (header_end + 4)));
  const auto first_line_end = req.find("\r\n");
  const std::string first_line = req.substr(0, first_line_end);
  std::istringstream fls(first_line);
  std::string method, raw_target;
  fls >> method >> raw_target;
  const auto qpos = raw_target.find('?');
  const std::string path =
      (qpos == std::string::npos) ? raw_target : raw_target.substr(0, qpos);

  if (method == "OPTIONS") {
    SendHttpResponse(cfd, 204, "No Content", "text/plain", nullptr, 0);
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
    std::lock_guard lock(ws_mu_);
    ws_clients_.push_back(WsClient{cfd, 0, 0});
    return;  // Keep socket open in ws_clients_
  }

  if (method == "GET" && path == "/api/status") {
    const auto s = BuildStatusJson();
    SendHttpResponse(cfd, 200, "OK", "application/json; charset=utf-8",
                     reinterpret_cast<const uint8_t*>(s.data()), s.size());
    ::close(cfd);
    return;
  }

  if (method == "GET" && path == "/api/cameras") {
    const auto s = BuildCamerasJson();
    SendHttpResponse(cfd, 200, "OK", "application/json; charset=utf-8",
                     reinterpret_cast<const uint8_t*>(s.data()), s.size());
    ::close(cfd);
    return;
  }

  if (method == "GET" && path == "/api/cameras/0/frame.bmp") {
    std::vector<uint8_t> bmp;
    {
      std::lock_guard lock(state_mu_);
      if (!latest_gray_.empty() && latest_w_ > 0 && latest_h_ > 0) {
        bmp = EncodeGray8Bmp(latest_gray_.data(), latest_w_, latest_h_);
      }
    }
    if (bmp.empty()) {
      SendJson(cfd, 503, {{"error", "no frame available yet"}});
    } else {
      SendHttpResponse(cfd, 200, "OK", "image/bmp", bmp.data(), bmp.size());
    }
    ::close(cfd);
    return;
  }

  if (method == "POST" && path == "/api/cameras/0/config") {
    try {
      const auto j = nlohmann::json::parse(body);
      auto cfg = pipeline_->GetConfigSnapshot();
      if (j.contains("detector")) {
        cfg.detector.ApplyJsonPatch(j["detector"]);
        pipeline_->UpdateDetectorSettings(cfg.detector);
      } else {
        cfg.detector.ApplyJsonPatch(j);
        pipeline_->UpdateDetectorSettings(cfg.detector);
      }
      if (j.contains("demo_objects_enabled")) {
        demo_objects_enabled_.store(j["demo_objects_enabled"].get<bool>());
      }
      if (j.contains("auto_record")) {
        auto_record_.store(j["auto_record"].get<bool>());
      }
      if (j.contains("distortion_model")) {
        const auto dm = j["distortion_model"].get<std::string>();
        auto cm = cfg.camera_model;
        if (dm == "pinhole") {
          cm = gpu_apriltags::CameraModel::make_pinhole(
              820.0, 820.0, cm.width * 0.5, cm.height * 0.5, cm.width, cm.height);
        } else if (dm == "kannala_brandt") {
          cm = gpu_apriltags::CameraModel::make_kannala_brandt(
              520.0, 520.0, cm.width * 0.5, cm.height * 0.5, cm.width, cm.height,
              -0.04, 0.008, -0.001, 0.0002);
        } else {
          cm = gpu_apriltags::CameraModel::make_brown_conrady(
              820.0, 820.0, cm.width * 0.5, cm.height * 0.5, cm.width, cm.height,
              -0.06, 0.015, 0.0, 0.0);
        }
        pipeline_->UpdateCameraModel(cm);
        if (synthetic_source_) synthetic_source_->UpdateCameraModel(cm);
      }
      const auto s = BuildStatusJson();
      SendHttpResponse(cfd, 200, "OK", "application/json; charset=utf-8",
                       reinterpret_cast<const uint8_t*>(s.data()), s.size());
    } catch (const std::exception& e) {
      SendJson(cfd, 400, {{"error", e.what()}});
    }
    ::close(cfd);
    return;
  }

  if (method == "POST" && path == "/api/nt4") {
    try {
      const auto j = nlohmann::json::parse(body);
      auto cfg = nt4_adapter_->GetConfig();
      if (j.contains("enabled")) cfg.enabled = j["enabled"].get<bool>();
      if (j.contains("server_host")) cfg.server_host = j["server_host"].get<std::string>();
      if (j.contains("server_port")) cfg.server_port = j["server_port"].get<uint16_t>();
      if (j.contains("team_number")) cfg.team_number = j["team_number"].get<int>();
      if (j.contains("table_prefix")) cfg.table_prefix = j["table_prefix"].get<std::string>();
      nt4_adapter_->Reconfigure(cfg);
      if (cfg.enabled) {
        nt4_adapter_->Start();
      } else {
        nt4_adapter_->Stop();
      }
      const auto s = BuildStatusJson();
      SendHttpResponse(cfd, 200, "OK", "application/json; charset=utf-8",
                       reinterpret_cast<const uint8_t*>(s.data()), s.size());
    } catch (const std::exception& e) {
      SendJson(cfd, 400, {{"error", e.what()}});
    }
    ::close(cfd);
    return;
  }

  if (method == "POST" && path == "/api/cameras/0/snapshot") {
    bool ok = false;
    {
      std::lock_guard lock(state_mu_);
      if (!latest_gray_.empty() && recorder_) {
        FrameMetadata meta;
        meta.camera_id = 0;
        meta.sequence_number = latest_result_.sequence_number;
        meta.capture_time_ns = latest_result_.capture_time_ns;
        meta.width = latest_w_;
        meta.height = latest_h_;
        meta.stride = latest_w_;
        meta.format = PixelFormat::kGray8;
        auto f = Frame::Borrowed(meta, latest_gray_.data(), latest_gray_.size());
        ok = recorder_->WriteNow(f, latest_result_,
                                 pipeline_->GetConfigSnapshot(), "sampled",
                                 latest_truth_);
      }
    }
    SendJson(cfd, ok ? 200 : 500,
             {{"saved", ok},
              {"frames_written", recorder_ ? recorder_->frames_written() : 0}});
    ::close(cfd);
    return;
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
    SendJson(cfd, 200, arr);
    ::close(cfd);
    return;
  }

  if (method == "GET" && path.rfind("/api/recordings/", 0) == 0) {
    const std::string fname = path.substr(std::strlen("/api/recordings/"));
    if (fname.find("..") == std::string::npos && fname.find('/') == std::string::npos) {
      const auto fpath = config_.record_dir / fname;
      std::ifstream in(fpath, std::ios::binary);
      if (in.is_open()) {
        std::vector<uint8_t> bytes((std::istreambuf_iterator<char>(in)),
                                   std::istreambuf_iterator<char>());
        SendHttpResponse(cfd, 200, "OK", MimeTypeForPath(fpath), bytes.data(),
                         bytes.size());
        ::close(cfd);
        return;
      }
    }
    SendJson(cfd, 404, {{"error", "recording not found"}});
    ::close(cfd);
    return;
  }

  // Static files from web_dir
  if (method == "GET") {
    std::string rel = (path == "/" || path.empty()) ? "index.html" : path.substr(1);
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
        SendHttpResponse(cfd, 200, "OK", MimeTypeForPath(target), bytes.data(),
                         bytes.size());
        ::close(cfd);
        return;
      }
    }
    const std::string fallback =
        "<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Vision Server</title></head>"
        "<body style='font-family:system-ui;background:#0d1117;color:#e6edf3;padding:2rem'>"
        "<h1>Vision Server Running</h1>"
        "<p>API is active at <a href='/api/status' style='color:#48e1cf'>/api/status</a>.</p>"
        "<p>Build the web UI with: <code>cd web && pnpm install && pnpm build</code></p>"
        "</body></html>";
    SendHttpResponse(cfd, 200, "OK", "text/html; charset=utf-8",
                     reinterpret_cast<const uint8_t*>(fallback.data()),
                     fallback.size());
    ::close(cfd);
    return;
  }

  SendJson(cfd, 404, {{"error", "not found"}});
  ::close(cfd);
}

}  // namespace vision::server
