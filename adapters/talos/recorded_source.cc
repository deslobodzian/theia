#include "talos_vision/recorded_source.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "core/capture/camera_factory.hpp"
#include "core/frame.hpp"
#include "core/recording.hpp"
#include "core/time.hpp"

namespace talos_vision {
namespace {

std::string_view TrimAscii(std::string_view sv) noexcept {
  while (!sv.empty() &&
         std::isspace(static_cast<unsigned char>(sv.front()))) {
    sv.remove_prefix(1);
  }
  while (!sv.empty() &&
         std::isspace(static_cast<unsigned char>(sv.back()))) {
    sv.remove_suffix(1);
  }
  return sv;
}

bool ParseInt64Strict(std::string_view sv, std::int64_t* out) noexcept {
  sv = TrimAscii(sv);
  if (sv.empty()) return false;
  std::int64_t value = 0;
  const char* begin = sv.data();
  const char* end = sv.data() + sv.size();
  const auto [ptr, ec] = std::from_chars(begin, end, value);
  if (ec != std::errc{} || ptr != end) return false;
  *out = value;
  return true;
}

std::uint16_t ReadLe16(const std::uint8_t* p) noexcept {
  return static_cast<std::uint16_t>(p[0]) |
         (static_cast<std::uint16_t>(p[1]) << 8);
}

std::uint32_t ReadLe32(const std::uint8_t* p) noexcept {
  return static_cast<std::uint32_t>(p[0]) |
         (static_cast<std::uint32_t>(p[1]) << 8) |
         (static_cast<std::uint32_t>(p[2]) << 16) |
         (static_cast<std::uint32_t>(p[3]) << 24);
}

// Decodes an uncompressed 8-bit grayscale (or 24/32-bit BGR/BGRA) BMP file
// produced by vision::EncodeGray8Bmp into tightly-packed 8-bit grayscale
// pixels.
bool DecodeGray8Bmp(const std::filesystem::path& path, std::uint32_t* width_out,
                    std::uint32_t* height_out,
                    std::vector<std::uint8_t>* gray_out,
                    std::string* error = nullptr) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    if (error) *error = "cannot open image " + path.string();
    return false;
  }
  const auto sz = in.tellg();
  if (sz < 54) {
    if (error) *error = "truncated BMP header in " + path.string();
    return false;
  }
  in.seekg(0, std::ios::beg);
  std::vector<std::uint8_t> buf(static_cast<std::size_t>(sz));
  if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) {
    if (error) *error = "failed reading " + path.string();
    return false;
  }
  if (buf[0] != 'B' || buf[1] != 'M') {
    if (error) *error = "not a BMP file: " + path.string();
    return false;
  }
  const std::uint32_t pixel_offset = ReadLe32(buf.data() + 10);
  const std::uint32_t header_size = ReadLe32(buf.data() + 14);
  if (header_size < 40 || buf.size() < 14u + header_size) {
    if (error) *error = "unsupported BMP DIB header in " + path.string();
    return false;
  }
  const std::int32_t raw_w =
      static_cast<std::int32_t>(ReadLe32(buf.data() + 18));
  const std::int32_t raw_h =
      static_cast<std::int32_t>(ReadLe32(buf.data() + 22));
  const std::uint16_t bpp = ReadLe16(buf.data() + 28);
  const std::uint32_t compression = ReadLe32(buf.data() + 30);
  if (raw_w <= 0 || raw_h == 0 || compression != 0 ||
      (bpp != 8 && bpp != 24 && bpp != 32)) {
    if (error) *error = "unsupported BMP format in " + path.string();
    return false;
  }
  const bool top_down = raw_h < 0;
  const std::uint32_t w = static_cast<std::uint32_t>(raw_w);
  const std::uint32_t h =
      static_cast<std::uint32_t>(top_down ? -static_cast<std::int64_t>(raw_h)
                                          : static_cast<std::int64_t>(raw_h));
  const std::size_t bytes_per_px = bpp / 8;
  const std::size_t row_stride =
      ((static_cast<std::size_t>(w) * bytes_per_px) + 3u) & ~std::size_t{3u};
  if (pixel_offset > buf.size() || row_stride == 0 ||
      static_cast<std::size_t>(h) > (buf.size() - pixel_offset) / row_stride) {
    if (error) *error = "truncated BMP pixel data in " + path.string();
    return false;
  }

  gray_out->resize(static_cast<std::size_t>(w) * h);
  for (std::uint32_t y = 0; y < h; ++y) {
    const std::uint32_t src_y = top_down ? y : (h - 1u - y);
    const std::uint8_t* src = buf.data() + pixel_offset +
                              static_cast<std::size_t>(src_y) * row_stride;
    std::uint8_t* dst = gray_out->data() + static_cast<std::size_t>(y) * w;
    if (bpp == 8) {
      std::memcpy(dst, src, w);
    } else {
      for (std::uint32_t x = 0; x < w; ++x) {
        const std::uint32_t b = src[x * bytes_per_px + 0];
        const std::uint32_t g = src[x * bytes_per_px + 1];
        const std::uint32_t r = src[x * bytes_per_px + 2];
        dst[x] = static_cast<std::uint8_t>((77u * r + 150u * g + 29u * b) >> 8);
      }
    }
  }
  if (width_out) *width_out = w;
  if (height_out) *height_out = h;
  return true;
}

}  // namespace

struct RecordedCameraSource::Impl {
  struct Entry {
    std::filesystem::path path;
    std::int64_t pts_ns{0};
    std::int64_t rel_ns{0};
  };

  Impl(const vision::CameraSourceConfig& config, Pacing pacing,
       HostClock host_clock, std::string recording_camera_name)
      : config_(config),
        pacing_(pacing),
        host_clock_(std::move(host_clock)),
        recording_camera_name_(std::move(recording_camera_name)) {
    if (config_.device_path.starts_with(kRecordingDevicePrefix)) {
      config_.device_path.erase(0, kRecordingDevicePrefix.size());
    }
  }

  ~Impl() { Stop(); }

  vision::CameraMode CurrentMode() const {
    std::lock_guard lock(state_mutex_);
    return vision::CameraMode{width_ > 0 ? width_ : config_.width,
                              height_ > 0 ? height_ : config_.height,
                              config_.fps, vision::PixelFormat::kGray8};
  }

  void SetFrameCallback(vision::FrameCallback callback) {
    std::lock_guard lock(callback_mutex_);
    frame_callback_ = std::move(callback);
  }

  void SetConnectionCallback(vision::ConnectionCallback callback) {
    std::lock_guard lock(callback_mutex_);
    connection_callback_ = std::move(callback);
  }

  bool Start() {
    Stop();
    std::string error;
    std::vector<Entry> entries;
    if (!LoadSequence(&entries, &error)) {
      Report(vision::ConnectionState::kError, error);
      return false;
    }

    std::uint32_t w = 0;
    std::uint32_t h = 0;
    std::vector<std::uint8_t> first_pixels;
    if (!DecodeGray8Bmp(entries[0].path, &w, &h, &first_pixels, &error)) {
      Report(vision::ConnectionState::kError, error);
      return false;
    }
    if ((config_.width > 0 && w != config_.width) ||
        (config_.height > 0 && h != config_.height)) {
      Report(vision::ConnectionState::kError,
             "recording dimensions do not match configured camera size");
      return false;
    }

    std::int64_t mean_period_ns =
        static_cast<std::int64_t>(1.0e9 / std::max(1.0, config_.fps));
    if (entries.size() >= 2) {
      const std::int64_t span = entries.back().pts_ns - entries.front().pts_ns;
      if (span > 0) {
        mean_period_ns = span / static_cast<std::int64_t>(entries.size() - 1);
      }
    }
    const std::int64_t base_pts = entries.front().pts_ns;
    for (auto& e : entries) {
      e.rel_ns = std::max<std::int64_t>(0, e.pts_ns - base_pts);
    }

    {
      std::lock_guard lock(state_mutex_);
      entries_ = std::move(entries);
      width_ = w;
      height_ = h;
      mean_period_ns_ = mean_period_ns;
      end_rel_ns_ = entries_.back().rel_ns + mean_period_ns_;
      manual_start_ns_.reset();
      first_pts_ns_.reset();
      first_emit_node_ns_.reset();
      next_ = 0;
      ++session_;
    }

    {
      std::lock_guard lock(stop_mutex_);
      stop_ = false;
    }
    running_.store(true, std::memory_order_release);
    connected_.store(true, std::memory_order_release);
    Report(vision::ConnectionState::kConnected, "");

    if (pacing_ == Pacing::kRealtime) {
      play_thread_ = std::thread([this]() { PlayRealtime(); });
    }
    return true;
  }

  void Stop() {
    {
      std::lock_guard lock(stop_mutex_);
      stop_ = true;
    }
    stop_cv_.notify_all();
    running_.store(false, std::memory_order_release);
    connected_.store(false, std::memory_order_release);
    if (play_thread_.joinable() &&
        play_thread_.get_id() != std::this_thread::get_id()) {
      play_thread_.join();
    }
  }

  bool IsRunning() const { return running_.load(std::memory_order_acquire); }
  bool IsConnected() const {
    return connected_.load(std::memory_order_acquire);
  }
  std::uint64_t dropped_frames() const {
    return dropped_.load(std::memory_order_relaxed);
  }

  std::size_t DeliverUntil(std::int64_t now_ns, std::size_t max_frames) {
    if (pacing_ != Pacing::kManual || !IsRunning()) return 0;
    std::size_t delivered = 0;
    bool finished = false;
    while (delivered < max_frames) {
      std::vector<std::size_t> due;
      std::uint32_t w = 0;
      std::uint32_t h = 0;
      std::uint64_t session = 0;
      {
        std::lock_guard lock(state_mutex_);
        if (!manual_start_ns_.has_value()) manual_start_ns_ = now_ns;
        const std::int64_t start_ns = *manual_start_ns_;
        w = width_;
        h = height_;
        session = session_;
        const std::size_t limit =
            first_emit_node_ns_.has_value() ? (max_frames - delivered) : 1u;
        while (next_ < entries_.size() && due.size() < limit &&
               start_ns + entries_[next_].rel_ns <= now_ns) {
          due.push_back(next_);
          ++next_;
        }
        if (due.empty()) {
          if (next_ >= entries_.size() && now_ns >= start_ns + end_rel_ns_) {
            finished = true;
          }
          break;
        }
      }

      const bool anchored_before = HasFirstEmitAnchor();
      for (const std::size_t idx : due) {
        if (EmitFrame(idx, now_ns, session, w, h)) {
          ++delivered;
        }
      }
      if (anchored_before) break;
    }
    if (finished) {
      connected_.store(false, std::memory_order_release);
      running_.store(false, std::memory_order_release);
      Report(vision::ConnectionState::kDisconnected, "recording ended");
    }
    return delivered;
  }

  bool HasDueFrame(std::int64_t now_ns) const {
    if (pacing_ != Pacing::kManual || !IsRunning()) return false;
    std::lock_guard lock(state_mutex_);
    if (entries_.empty()) return false;
    if (!manual_start_ns_.has_value()) return true;
    const std::int64_t start_ns = *manual_start_ns_;
    if (next_ < entries_.size()) {
      return start_ns + entries_[next_].rel_ns <= now_ns;
    }
    return now_ns >= start_ns + end_rel_ns_;
  }

  std::size_t frame_count() const {
    std::lock_guard lock(state_mutex_);
    return entries_.size();
  }

  std::int64_t NowNs() const {
    return host_clock_ ? host_clock_() : vision::steady_now_ns();
  }

  bool LoadSequence(std::vector<Entry>* out, std::string* error) const {
    const std::filesystem::path dir(config_.device_path);
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
      if (error) *error = "recording directory not found: " + dir.string();
      return false;
    }

    const auto csv = dir / "timestamps.csv";
    if (std::filesystem::is_regular_file(csv, ec)) {
      std::ifstream in(csv);
      std::string line;
      while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (TrimAscii(line).empty()) continue;
        const auto comma = line.find(',');
        if (comma == std::string::npos) {
          if (error) *error = "invalid row in timestamps.csv: " + line;
          return false;
        }
        const std::string_view file =
            TrimAscii(std::string_view(line).substr(0, comma));
        const std::string_view pts_str =
            TrimAscii(std::string_view(line).substr(comma + 1));
        if (file == "file") continue;  // header row
        if (file.empty()) {
          if (error) *error = "empty filename in timestamps.csv: " + line;
          return false;
        }
        std::int64_t pts = 0;
        if (!ParseInt64Strict(pts_str, &pts)) {
          if (error) *error = "invalid timestamp in timestamps.csv: " + line;
          return false;
        }
        out->push_back(Entry{dir / std::string(file), pts, 0});
      }
      if (!out->empty()) {
        std::stable_sort(
            out->begin(), out->end(),
            [](const Entry& a, const Entry& b) { return a.pts_ns < b.pts_ns; });
      }
    } else {
      // Support vision::FrameRecorder directories (<...>.bmp + .json sidecar)
      // with their exact capture_ns timeline, filtering multi-camera sidecars
      // by explicit recording_camera_name or camera_name / camera_id (with
      // single-camera auto-fallback and fail-closed multi-camera diagnostic).
      const auto recorded = vision::LoadRecordedFrames(dir);
      if (!recorded.empty()) {
        struct SidecarCandidate {
          std::filesystem::path image_path;
          std::int64_t capture_ns{0};
          std::string cam_name;
          std::optional<std::int64_t> cam_id;
        };
        std::vector<SidecarCandidate> candidates;
        std::vector<std::pair<std::string, std::optional<std::int64_t>>>
            distinct_cameras;
        for (const auto& rec : recorded) {
          if (rec.image_path.extension() != ".bmp") continue;
          if (!rec.metadata.contains("capture_ns") ||
              !rec.metadata["capture_ns"].is_number_integer()) {
            continue;
          }
          std::string rec_cam_name;
          if (rec.metadata.contains("camera_name") &&
              rec.metadata["camera_name"].is_string()) {
            rec_cam_name = rec.metadata["camera_name"].get<std::string>();
          } else if (rec.metadata.contains("camera") &&
                     rec.metadata["camera"].is_string()) {
            rec_cam_name = rec.metadata["camera"].get<std::string>();
          }
          std::optional<std::int64_t> rec_cam_id;
          if (rec.metadata.contains("camera_id") &&
              rec.metadata["camera_id"].is_number_integer()) {
            rec_cam_id = rec.metadata["camera_id"].get<std::int64_t>();
          }
          candidates.push_back(SidecarCandidate{
              rec.image_path,
              rec.metadata["capture_ns"].get<std::int64_t>(),
              rec_cam_name,
              rec_cam_id,
          });
          const auto cam_key = std::pair{rec_cam_name, rec_cam_id};
          if (std::find(distinct_cameras.begin(), distinct_cameras.end(),
                        cam_key) == distinct_cameras.end()) {
            distinct_cameras.push_back(cam_key);
          }
        }

        auto format_found_cameras = [&]() {
          std::string summary;
          for (std::size_t i = 0; i < distinct_cameras.size(); ++i) {
            if (i > 0) summary += ", ";
            const auto& [name, id] = distinct_cameras[i];
            summary += "camera_name=";
            summary += name.empty() ? "<unset>" : ("'" + name + "'");
            summary += " camera_id=";
            summary += id.has_value() ? std::to_string(*id) : "<unset>";
          }
          return summary;
        };

        if (!recording_camera_name_.empty()) {
          for (const auto& c : candidates) {
            if (c.cam_name == recording_camera_name_) {
              out->push_back(Entry{c.image_path, c.capture_ns, 0});
            }
          }
          if (out->empty() && !candidates.empty()) {
            if (error) {
              *error = "no recorded frames matched recording_camera_name '" +
                       recording_camera_name_ + "' in " + dir.string() +
                       "; found: [" + format_found_cameras() + "]";
            }
            return false;
          }
        } else {
          for (const auto& c : candidates) {
            if (!config_.name.empty() && !c.cam_name.empty() &&
                c.cam_name != "camera") {
              if (c.cam_name != config_.name) continue;
            } else if (c.cam_id.has_value()) {
              if (*c.cam_id != static_cast<std::int64_t>(config_.camera_id)) {
                continue;
              }
            }
            out->push_back(Entry{c.image_path, c.capture_ns, 0});
          }
          if (out->empty() && !candidates.empty()) {
            if (distinct_cameras.size() == 1) {
              for (const auto& c : candidates) {
                out->push_back(Entry{c.image_path, c.capture_ns, 0});
              }
            } else {
              if (error) {
                *error = "no recorded frames matched camera '" + config_.name +
                         "' (camera_id=" + std::to_string(config_.camera_id) +
                         ") in " + dir.string() +
                         "; found multiple cameras: [" +
                         format_found_cameras() +
                         "] (set recording_camera_name to select one)";
              }
              return false;
            }
          }
        }
        if (!out->empty()) {
          std::stable_sort(
              out->begin(), out->end(),
              [](const Entry& a, const Entry& b) { return a.pts_ns < b.pts_ns; });
        }
      } else {
        std::vector<std::filesystem::path> files;
        for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
          if (entry.is_regular_file() && entry.path().extension() == ".bmp") {
            files.push_back(entry.path());
          }
        }
        std::sort(files.begin(), files.end());
        const std::int64_t step_ns =
            static_cast<std::int64_t>(1.0e9 / std::max(1.0, config_.fps));
        for (std::size_t i = 0; i < files.size(); ++i) {
          out->push_back(
              Entry{files[i], static_cast<std::int64_t>(i) * step_ns, 0});
        }
      }
    }

    if (out->empty()) {
      if (error) *error = "recording directory has no frames: " + dir.string();
      return false;
    }
    return true;
  }

  bool HasFirstEmitAnchor() const {
    std::lock_guard lock(state_mutex_);
    return first_emit_node_ns_.has_value();
  }

  bool EmitFrame(std::size_t idx, std::int64_t emit_node_ns,
                 std::uint64_t session, std::uint32_t expected_w,
                 std::uint32_t expected_h) {
    std::filesystem::path path;
    std::int64_t pts_ns = 0;
    {
      std::lock_guard lock(state_mutex_);
      if (idx >= entries_.size()) return false;
      path = entries_[idx].path;
      pts_ns = entries_[idx].pts_ns;
    }
    std::uint32_t w = 0;
    std::uint32_t h = 0;
    std::vector<std::uint8_t> pixels;
    if (!DecodeGray8Bmp(path, &w, &h, &pixels) || w != expected_w ||
        h != expected_h) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    vision::FrameCallback cb;
    {
      std::lock_guard lock(callback_mutex_);
      cb = frame_callback_;
    }
    if (!cb) return false;
    std::int64_t mapped_ns = pts_ns;
    {
      // Capture a fixed offset once at the first emitted frame
      // (offset = first_emit_node_ns - first_pts_ns) so capture_time_ns is
      // mapped onto the node clock while preserving exact recorded
      // inter-frame spacing without clock-drift rebasing, and raw_timestamp_ns
      // retains the original recorded pts_ns.
      std::lock_guard lock(state_mutex_);
      if (!first_pts_ns_.has_value()) {
        first_pts_ns_ = pts_ns;
        first_emit_node_ns_ = emit_node_ns;
        if (pacing_ == Pacing::kManual) {
          manual_start_ns_ = emit_node_ns - entries_[idx].rel_ns;
        }
      }
      const __int128 delta =
          static_cast<__int128>(pts_ns) - static_cast<__int128>(*first_pts_ns_);
      const __int128 sum = static_cast<__int128>(*first_emit_node_ns_) + delta;
      mapped_ns = static_cast<std::int64_t>(std::clamp<__int128>(
          sum, std::numeric_limits<std::int64_t>::min(),
          std::numeric_limits<std::int64_t>::max()));
    }
    vision::FrameMetadata meta;
    meta.camera_id = config_.camera_id;
    meta.session_id = session;
    meta.sequence_number = idx + 1;
    meta.capture_time_ns = mapped_ns;
    meta.raw_timestamp_ns = pts_ns;
    meta.clock_domain = vision::ClockDomain::kHostMonotonic;
    meta.timestamp_kind = vision::TimestampKind::kPresentation;
    meta.mapping_quality = vision::TimestampMappingQuality::kEstimated;
    meta.width = w;
    meta.height = h;
    meta.stride = w;
    meta.format = vision::PixelFormat::kGray8;
    cb(vision::Frame::Owned(meta, std::move(pixels)));
    return true;
  }

  void PlayRealtime() {
    if (config_.on_thread_start) {
      config_.on_thread_start("recorded_camera");
    }
    std::vector<Entry> entries;
    std::uint32_t w = 0;
    std::uint32_t h = 0;
    std::uint64_t session = 0;
    std::int64_t end_rel_ns = 0;
    {
      std::lock_guard lock(state_mutex_);
      entries = entries_;
      w = width_;
      h = height_;
      session = session_;
      end_rel_ns = end_rel_ns_;
    }
    std::int64_t start_ns = NowNs();
    bool anchored = false;
    for (std::size_t i = 0; i < entries.size(); ++i) {
      const std::int64_t due_ns = start_ns + entries[i].rel_ns;
      if (!WaitUntil(due_ns)) return;
      {
        std::lock_guard lock(stop_mutex_);
        if (stop_) return;
      }
      if (EmitFrame(i, NowNs(), session, w, h) && !anchored) {
        std::lock_guard lock(state_mutex_);
        if (first_emit_node_ns_.has_value()) {
          start_ns = *first_emit_node_ns_ - entries[i].rel_ns;
          anchored = true;
        }
      }
    }
    if (!WaitUntil(start_ns + end_rel_ns)) return;
    connected_.store(false, std::memory_order_release);
    running_.store(false, std::memory_order_release);
    Report(vision::ConnectionState::kDisconnected, "recording ended");
  }

  bool WaitUntil(std::int64_t due_ns) {
    const std::int64_t max_slice_ns = host_clock_ ? 2'000'000LL : 50'000'000LL;
    while (true) {
      const std::int64_t now_ns = NowNs();
      if (now_ns >= due_ns) return true;
      const std::int64_t wait_ns =
          std::min<std::int64_t>(due_ns - now_ns, max_slice_ns);
      std::unique_lock lock(stop_mutex_);
      if (stop_cv_.wait_for(lock, std::chrono::nanoseconds(wait_ns),
                            [this] { return stop_; })) {
        return false;
      }
    }
  }

  void Report(vision::ConnectionState state, std::string_view reason) {
    vision::ConnectionCallback cb;
    {
      std::lock_guard lock(callback_mutex_);
      cb = connection_callback_;
    }
    if (cb) cb(state, reason);
  }

  vision::CameraSourceConfig config_;
  Pacing pacing_;
  HostClock host_clock_;
  std::string recording_camera_name_;

  mutable std::mutex state_mutex_;
  std::vector<Entry> entries_;
  std::uint32_t width_{0};
  std::uint32_t height_{0};
  std::int64_t mean_period_ns_{16'666'667LL};
  std::int64_t end_rel_ns_{0};
  std::optional<std::int64_t> manual_start_ns_;
  std::optional<std::int64_t> first_pts_ns_;
  std::optional<std::int64_t> first_emit_node_ns_;
  std::size_t next_{0};
  std::uint64_t session_{0};

  std::mutex callback_mutex_;
  vision::FrameCallback frame_callback_;
  vision::ConnectionCallback connection_callback_;

  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  std::atomic<std::uint64_t> dropped_{0};

  std::mutex stop_mutex_;
  std::condition_variable stop_cv_;
  bool stop_{false};
  std::thread play_thread_;
};

RecordedCameraSource::RecordedCameraSource(
    const vision::CameraSourceConfig& config, Pacing pacing,
    HostClock host_clock, std::string recording_camera_name)
    : impl_(std::make_unique<Impl>(config, pacing, std::move(host_clock),
                                   std::move(recording_camera_name))) {}

RecordedCameraSource::~RecordedCameraSource() = default;

std::uint32_t RecordedCameraSource::camera_id() const {
  return impl_->config_.camera_id;
}

std::string RecordedCameraSource::device_id() const {
  return impl_->config_.device_path;
}

std::string RecordedCameraSource::name() const { return "recording"; }

std::vector<vision::CameraMode> RecordedCameraSource::SupportedModes() const {
  return {impl_->CurrentMode()};
}

vision::CameraMode RecordedCameraSource::CurrentMode() const {
  return impl_->CurrentMode();
}

bool RecordedCameraSource::SetMode(const vision::CameraMode&) { return true; }

vision::CameraControls RecordedCameraSource::GetControls() const {
  return impl_->config_.controls;
}

bool RecordedCameraSource::SetControls(const vision::CameraControls&) {
  return true;
}

bool RecordedCameraSource::controls_applied() const { return true; }

void RecordedCameraSource::SetFrameCallback(vision::FrameCallback callback) {
  impl_->SetFrameCallback(std::move(callback));
}

void RecordedCameraSource::SetConnectionCallback(
    vision::ConnectionCallback callback) {
  impl_->SetConnectionCallback(std::move(callback));
}

bool RecordedCameraSource::Start() { return impl_->Start(); }

void RecordedCameraSource::Stop() { impl_->Stop(); }

bool RecordedCameraSource::IsRunning() const { return impl_->IsRunning(); }

bool RecordedCameraSource::IsConnected() const { return impl_->IsConnected(); }

std::uint64_t RecordedCameraSource::dropped_frames() const {
  return impl_->dropped_frames();
}

vision::ClockDomain RecordedCameraSource::clock_domain() const {
  return vision::ClockDomain::kHostMonotonic;
}

std::size_t RecordedCameraSource::DeliverUntil(std::int64_t now_ns,
                                               std::size_t max_frames) {
  return impl_->DeliverUntil(now_ns, max_frames);
}

bool RecordedCameraSource::HasDueFrame(std::int64_t now_ns) const {
  return impl_->HasDueFrame(now_ns);
}

std::size_t RecordedCameraSource::frame_count() const {
  return impl_->frame_count();
}

std::unique_ptr<vision::CameraSource> CreateRobotCameraSource(
    const vision::CameraSourceConfig& config) {
  if (config.device_path.starts_with(kRecordingDevicePrefix)) {
    return std::make_unique<RecordedCameraSource>(
        config, RecordedCameraSource::Pacing::kRealtime);
  }
  return vision::CreatePlatformCameraSource(config);
}

}  // namespace talos_vision
