#include "core/recording_source.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "core/frame.hpp"
#include "core/persistence.hpp"
#include "core/recording.hpp"
#include "core/time.hpp"

namespace vision {
namespace {

// Matches FrameRecorder's UTC filename prefix: "YYYYMMDDTHHMMSSZ_" (16 + '_').
constexpr size_t kWallClockPrefixDateLen = 8;
constexpr size_t kWallClockPrefixTimeStart = 9;
constexpr size_t kWallClockPrefixTimeEnd = 15;
constexpr size_t kWallClockPrefixLen = 16;
constexpr size_t kWallClockPrefixWithSepLen = 17;

// Recording replay pacing defaults and bounds.
constexpr double kDefaultEstimatedRecordingFps = 30.0;
constexpr int64_t kMinReplayStepNs = kNsPerMs;
constexpr int64_t kMaxContinuousStepNs = 60LL * kNsPerS;
constexpr int64_t kDefaultMeanPeriod60FpsNs = 16'666'667LL;  // ~1/60 s
constexpr int64_t kCustomClockWaitSliceNs = 2LL * kNsPerMs;
constexpr int64_t kSteadyClockWaitSliceNs = 50LL * kNsPerMs;
// Hard cap on frames emitted per manual DeliverUntil() call to prevent huge
// clock jumps from stalling callers in unbounded catch-up loops.
constexpr size_t kMaxDeliverFramesPerCall = 1024u;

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

bool ParseInt64Strict(std::string_view sv, int64_t* out) noexcept {
  sv = TrimAscii(sv);
  if (sv.empty()) return false;
  int64_t value = 0;
  const char* begin = sv.data();
  const char* end = sv.data() + sv.size();
  const auto [ptr, ec] = std::from_chars(begin, end, value);
  if (ec != std::errc{} || ptr != end) return false;
  *out = value;
  return true;
}

uint16_t ReadLe16(const uint8_t* p) noexcept {
  return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

uint32_t ReadLe32(const uint8_t* p) noexcept {
  return static_cast<uint32_t>(p[0]) |
         (static_cast<uint32_t>(p[1]) << 8) |
         (static_cast<uint32_t>(p[2]) << 16) |
         (static_cast<uint32_t>(p[3]) << 24);
}

bool ProbeBmpDimensions(const std::filesystem::path& path, uint32_t* width_out,
                        uint32_t* height_out, std::string* error = nullptr) {
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (error) *error = "cannot open image " + path.string();
    return false;
  }
  uint8_t hdr[kBmpMinHeaderBytes]{};
  if (!in.read(reinterpret_cast<char*>(hdr), sizeof(hdr))) {
    if (error) *error = "truncated BMP header in " + path.string();
    return false;
  }
  if (hdr[0] != 'B' || hdr[1] != 'M') {
    if (error) *error = "not a BMP file: " + path.string();
    return false;
  }
  const uint32_t header_size = ReadLe32(hdr + kBmpOffsetDibHeaderSize);
  if (header_size < kBmpInfoHeaderBytes) {
    if (error) *error = "unsupported BMP DIB header in " + path.string();
    return false;
  }
  const int32_t raw_w = static_cast<int32_t>(ReadLe32(hdr + kBmpOffsetWidth));
  const int32_t raw_h = static_cast<int32_t>(ReadLe32(hdr + kBmpOffsetHeight));
  const uint16_t bpp = ReadLe16(hdr + kBmpOffsetBitsPerPixel);
  const uint32_t compression = ReadLe32(hdr + kBmpOffsetCompression);
  if (raw_w <= 0 || raw_h == 0 || compression != kBmpCompressionRgb ||
      (bpp != kBmpBitsPerPixelGray8 && bpp != kBmpBitsPerPixelBgr24 &&
       bpp != kBmpBitsPerPixelBgra32)) {
    if (error) *error = "unsupported BMP format in " + path.string();
    return false;
  }
  const uint32_t w = static_cast<uint32_t>(raw_w);
  const uint32_t h = static_cast<uint32_t>(
      raw_h < 0 ? -static_cast<int64_t>(raw_h) : static_cast<int64_t>(raw_h));
  if (width_out) *width_out = w;
  if (height_out) *height_out = h;
  return true;
}

// Decodes an uncompressed 8-bit grayscale (or 24/32-bit BGR/BGRA) BMP file
// produced by vision::EncodeGray8Bmp into tightly-packed 8-bit grayscale
// pixels.
bool DecodeGray8Bmp(const std::filesystem::path& path, uint32_t* width_out,
                    uint32_t* height_out, std::vector<uint8_t>* gray_out,
                    std::string* error = nullptr) {
  std::ifstream in(path, std::ios::binary | std::ios::ate);
  if (!in.is_open()) {
    if (error) *error = "cannot open image " + path.string();
    return false;
  }
  const auto sz = in.tellg();
  if (sz < static_cast<std::streampos>(kBmpMinHeaderBytes)) {
    if (error) *error = "truncated BMP header in " + path.string();
    return false;
  }
  in.seekg(0, std::ios::beg);
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) {
    if (error) *error = "failed reading " + path.string();
    return false;
  }
  if (buf[0] != 'B' || buf[1] != 'M') {
    if (error) *error = "not a BMP file: " + path.string();
    return false;
  }
  const uint32_t pixel_offset = ReadLe32(buf.data() + kBmpOffsetPixelData);
  const uint32_t header_size = ReadLe32(buf.data() + kBmpOffsetDibHeaderSize);
  if (header_size < kBmpInfoHeaderBytes ||
      buf.size() < static_cast<size_t>(kBmpFileHeaderBytes) + header_size) {
    if (error) *error = "unsupported BMP DIB header in " + path.string();
    return false;
  }
  const int32_t raw_w =
      static_cast<int32_t>(ReadLe32(buf.data() + kBmpOffsetWidth));
  const int32_t raw_h =
      static_cast<int32_t>(ReadLe32(buf.data() + kBmpOffsetHeight));
  const uint16_t bpp = ReadLe16(buf.data() + kBmpOffsetBitsPerPixel);
  const uint32_t compression = ReadLe32(buf.data() + kBmpOffsetCompression);
  if (raw_w <= 0 || raw_h == 0 || compression != kBmpCompressionRgb ||
      (bpp != kBmpBitsPerPixelGray8 && bpp != kBmpBitsPerPixelBgr24 &&
       bpp != kBmpBitsPerPixelBgra32)) {
    if (error) *error = "unsupported BMP format in " + path.string();
    return false;
  }
  const bool top_down = raw_h < 0;
  const uint32_t w = static_cast<uint32_t>(raw_w);
  const uint32_t h = static_cast<uint32_t>(
      top_down ? -static_cast<int64_t>(raw_h) : static_cast<int64_t>(raw_h));
  const size_t bytes_per_px = bpp / kBmpBitsPerPixelGray8;
  const size_t row_align_mask = static_cast<size_t>(kBmpRowAlignBytes - 1u);
  const size_t row_stride =
      ((static_cast<size_t>(w) * bytes_per_px) + row_align_mask) &
      ~row_align_mask;
  if (pixel_offset > buf.size() || row_stride == 0 ||
      static_cast<size_t>(h) > (buf.size() - pixel_offset) / row_stride) {
    if (error) *error = "truncated BMP pixel data in " + path.string();
    return false;
  }

  gray_out->resize(static_cast<size_t>(w) * h);
  for (uint32_t y = 0; y < h; ++y) {
    const uint32_t src_y = top_down ? y : (h - 1u - y);
    const uint8_t* src = buf.data() + pixel_offset +
                         static_cast<size_t>(src_y) * row_stride;
    uint8_t* dst = gray_out->data() + static_cast<size_t>(y) * w;
    if (bpp == kBmpBitsPerPixelGray8) {
      std::memcpy(dst, src, w);
    } else {
      for (uint32_t x = 0; x < w; ++x) {
        const uint32_t b = src[x * bytes_per_px + 0];
        const uint32_t g = src[x * bytes_per_px + 1];
        const uint32_t r = src[x * bytes_per_px + 2];
        dst[x] = RgbToLumaBt601(r, g, b);
      }
    }
  }
  if (width_out) *width_out = w;
  if (height_out) *height_out = h;
  return true;
}

bool ParseCsvTimestamps(const std::filesystem::path& dir,
                        const std::filesystem::path& csv,
                        std::vector<std::pair<std::filesystem::path, int64_t>>* out,
                        std::string* error) {
  std::ifstream in(csv);
  if (!in.is_open()) {
    if (error) *error = "cannot open timestamps.csv: " + csv.string();
    return false;
  }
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
    if (file == "file") continue;
    if (file.empty() || file.front() == '.' ||
        file.find('/') != std::string_view::npos ||
        file.find('\\') != std::string_view::npos ||
        file.find('\0') != std::string_view::npos ||
        file.find("..") != std::string_view::npos) {
      if (error) *error = "invalid filename in timestamps.csv: " + line;
      return false;
    }
    int64_t pts = 0;
    if (!ParseInt64Strict(pts_str, &pts)) {
      if (error) *error = "invalid timestamp in timestamps.csv: " + line;
      return false;
    }
    out->emplace_back(dir / std::string(file), pts);
  }
  if (!out->empty()) {
    std::stable_sort(
        out->begin(), out->end(),
        [](const auto& a, const auto& b) { return a.second < b.second; });
  }
  return true;
}

bool HasWallClockFilenamePrefix(std::string_view fname) noexcept {
  // Matches FrameRecorder's UTC prefix: YYYYMMDDTHHMMSSZ_
  if (fname.size() < kWallClockPrefixWithSepLen) return false;
  for (size_t i = 0; i < kWallClockPrefixDateLen; ++i) {
    if (!std::isdigit(static_cast<unsigned char>(fname[i]))) return false;
  }
  if (fname[kWallClockPrefixDateLen] != 'T') return false;
  for (size_t i = kWallClockPrefixTimeStart; i < kWallClockPrefixTimeEnd; ++i) {
    if (!std::isdigit(static_cast<unsigned char>(fname[i]))) return false;
  }
  return fname[kWallClockPrefixTimeEnd] == 'Z' &&
         fname[kWallClockPrefixLen] == '_';
}

bool CompareRecordedFrameChronological(const std::filesystem::path& path_a,
                                       int64_t pts_a,
                                       const std::filesystem::path& path_b,
                                       int64_t pts_b) {
  const std::string fa = path_a.filename().string();
  const std::string fb = path_b.filename().string();
  if (HasWallClockFilenamePrefix(fa) && HasWallClockFilenamePrefix(fb)) {
    const std::string_view pa(fa.data(), kWallClockPrefixLen);
    const std::string_view pb(fb.data(), kWallClockPrefixLen);
    if (pa != pb) return pa < pb;
    if (pts_a != pts_b) return pts_a < pts_b;
    return fa < fb;
  }
  if (pts_a != pts_b) return pts_a < pts_b;
  return fa < fb;
}

}  // namespace

std::vector<RecordedCameraInfo> DiscoverRecordedCameras(
    const std::filesystem::path& dir, std::string* error) {
  std::vector<RecordedCameraInfo> out;
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    if (error) *error = "recording directory not found: " + dir.string();
    return out;
  }

  const auto csv = dir / "timestamps.csv";
  if (std::filesystem::is_regular_file(csv, ec)) {
    std::vector<std::pair<std::filesystem::path, int64_t>> rows;
    if (!ParseCsvTimestamps(dir, csv, &rows, error)) {
      return out;
    }
    if (rows.empty()) {
      if (error) *error = "timestamps.csv contains no frames: " + dir.string();
      return out;
    }
    uint32_t w = 0, h = 0;
    if (!ProbeBmpDimensions(rows.front().first, &w, &h, error)) {
      return out;
    }
    double fps = kDefaultEstimatedRecordingFps;
    if (rows.size() >= 2) {
      const int64_t span = rows.back().second - rows.front().second;
      if (span > 0) {
        fps = static_cast<double>(rows.size() - 1) /
              (static_cast<double>(span) * kSecondsPerNs);
      }
    }
    RecordedCameraInfo info;
    info.camera_name =
        dir.filename().empty() ? "recording" : dir.filename().string();
    info.frame_count = rows.size();
    info.width = w;
    info.height = h;
    info.estimated_fps = fps;
    out.push_back(std::move(info));
    return out;
  }

  const auto recorded = LoadRecordedFrames(dir);
  if (!recorded.empty()) {
    struct Group {
      RecordedCameraInfo info;
      std::vector<int64_t> timestamps;
      std::filesystem::path first_image;
    };
    std::map<std::pair<std::string, std::optional<int64_t>>, Group> groups;

    for (const auto& rec : recorded) {
      if (rec.image_path.extension() != ".bmp") continue;
      if (!rec.metadata.contains("capture_ns") ||
          !rec.metadata["capture_ns"].is_number_integer()) {
        continue;
      }
      std::string cam_name;
      if (rec.metadata.contains("camera_name") &&
          rec.metadata["camera_name"].is_string()) {
        cam_name = rec.metadata["camera_name"].get<std::string>();
      } else if (rec.metadata.contains("camera") &&
                 rec.metadata["camera"].is_string()) {
        cam_name = rec.metadata["camera"].get<std::string>();
      }
      std::optional<int64_t> cam_id;
      if (rec.metadata.contains("camera_id") &&
          rec.metadata["camera_id"].is_number_integer()) {
        cam_id = rec.metadata["camera_id"].get<int64_t>();
      }
      const auto key = std::pair{cam_name, cam_id};
      auto& g = groups[key];
      if (g.timestamps.empty()) {
        g.info.camera_name = cam_name;
        g.info.camera_id = cam_id;
        g.first_image = rec.image_path;
        if (rec.metadata.contains("width") &&
            rec.metadata["width"].is_number_unsigned()) {
          g.info.width = rec.metadata["width"].get<uint32_t>();
        }
        if (rec.metadata.contains("height") &&
            rec.metadata["height"].is_number_unsigned()) {
          g.info.height = rec.metadata["height"].get<uint32_t>();
        }
        if (rec.metadata.contains("intrinsics") &&
            rec.metadata["intrinsics"].is_object()) {
          gpu_apriltags::CameraModel cm;
          if (CameraModelFromJson(rec.metadata["intrinsics"], &cm)) {
            g.info.camera_model = cm;
          }
        }
        if (rec.metadata.contains("mounting") &&
            rec.metadata["mounting"].is_object()) {
          if (auto ext = ParseOrMergeCameraExtrinsicsJson(
                  rec.metadata["mounting"], /*base=*/std::nullopt)) {
            g.info.extrinsics = *ext;
          }
        }
      }
      g.timestamps.push_back(rec.metadata["capture_ns"].get<int64_t>());
    }

    for (auto& [key, g] : groups) {
      std::sort(g.timestamps.begin(), g.timestamps.end());
      g.info.frame_count = g.timestamps.size();
      if (g.info.width == 0 || g.info.height == 0) {
        (void)ProbeBmpDimensions(g.first_image, &g.info.width, &g.info.height);
      }
      double fps = kDefaultEstimatedRecordingFps;
      if (g.timestamps.size() >= 2) {
        const int64_t span = g.timestamps.back() - g.timestamps.front();
        if (span > 0) {
          fps = static_cast<double>(g.timestamps.size() - 1) /
                (static_cast<double>(span) * kSecondsPerNs);
        }
      }
      g.info.estimated_fps = fps;
      out.push_back(std::move(g.info));
    }
    if (!out.empty()) return out;
  }

  std::vector<std::filesystem::path> files;
  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (entry.is_regular_file() && entry.path().extension() == ".bmp") {
      files.push_back(entry.path());
    }
  }
  std::sort(files.begin(), files.end());
  if (!files.empty()) {
    uint32_t w = 0, h = 0;
    if (!ProbeBmpDimensions(files.front(), &w, &h, error)) {
      return out;
    }
    RecordedCameraInfo info;
    info.camera_name =
        dir.filename().empty() ? "recording" : dir.filename().string();
    info.frame_count = files.size();
    info.width = w;
    info.height = h;
    info.estimated_fps = kDefaultEstimatedRecordingFps;
    out.push_back(std::move(info));
    return out;
  }

  if (error) *error = "recording directory has no frames: " + dir.string();
  return out;
}

struct RecordedCameraSource::Impl {
  struct Entry {
    std::filesystem::path path;
    int64_t pts_ns{0};
    int64_t rel_ns{0};
  };

  Impl(const CameraSourceConfig& config, Options options)
      : config_(config), options_(std::move(options)) {
    if (config_.device_path.starts_with(kRecordingDevicePrefix)) {
      config_.device_path.erase(0, kRecordingDevicePrefix.size());
    }
  }

  ~Impl() { Stop(); }

  CameraMode CurrentMode() const {
    std::lock_guard lock(state_mutex_);
    const double fps =
        (options_.replay_fps > 0.0)
            ? options_.replay_fps
            : (entries_.size() >= 2 && mean_period_ns_ > 0
                   ? static_cast<double>(kNsPerS) /
                         static_cast<double>(mean_period_ns_)
                   : config_.fps);
    return CameraMode{width_ > 0 ? width_ : config_.width,
                      height_ > 0 ? height_ : config_.height,
                      fps, PixelFormat::kGray8};
  }

  void SetFrameCallback(FrameCallback callback) {
    std::lock_guard lock(callback_mutex_);
    frame_callback_ = std::move(callback);
  }

  void SetConnectionCallback(ConnectionCallback callback) {
    std::lock_guard lock(callback_mutex_);
    connection_callback_ = std::move(callback);
  }

  bool Start() {
    Stop();
    std::string error;
    std::vector<Entry> entries;
    if (!LoadSequence(&entries, &error)) {
      {
        std::lock_guard lock(state_mutex_);
        last_error_ = error;
      }
      fault_.store(CameraFault::kOpenFailed, std::memory_order_release);
      Report(ConnectionState::kError, error);
      return false;
    }

    uint32_t w = 0;
    uint32_t h = 0;
    std::vector<uint8_t> first_pixels;
    if (!DecodeGray8Bmp(entries[0].path, &w, &h, &first_pixels, &error)) {
      {
        std::lock_guard lock(state_mutex_);
        last_error_ = error;
      }
      fault_.store(CameraFault::kOpenFailed, std::memory_order_release);
      Report(ConnectionState::kError, error);
      return false;
    }
    if ((config_.width > 0 && w != config_.width) ||
        (config_.height > 0 && h != config_.height)) {
      error = "recording dimensions do not match configured camera size";
      {
        std::lock_guard lock(state_mutex_);
        last_error_ = error;
      }
      fault_.store(CameraFault::kOpenFailed, std::memory_order_release);
      Report(ConnectionState::kError, error);
      return false;
    }

    int64_t mean_period_ns = static_cast<int64_t>(
        static_cast<double>(kNsPerS) /
        std::max(1.0, options_.replay_fps > 0.0 ? options_.replay_fps
                                                : config_.fps));
    if (options_.replay_fps > 0.0) {
      const int64_t step_ns = std::max(kMinReplayStepNs, mean_period_ns);
      mean_period_ns = step_ns;
      for (size_t i = 0; i < entries.size(); ++i) {
        entries[i].rel_ns = static_cast<int64_t>(i) * step_ns;
      }
    } else {
      if (entries.size() >= 2) {
        int64_t pos_sum = 0;
        size_t pos_count = 0;
        for (size_t i = 1; i < entries.size(); ++i) {
          const int64_t a = entries[i - 1].pts_ns;
          const int64_t b = entries[i].pts_ns;
          if (b > a) {
            const uint64_t dt_u =
                static_cast<uint64_t>(b) - static_cast<uint64_t>(a);
            if (dt_u <= static_cast<uint64_t>(kMaxContinuousStepNs)) {
              pos_sum += static_cast<int64_t>(dt_u);
              ++pos_count;
            }
          }
        }
        if (pos_count > 0) {
          mean_period_ns = pos_sum / static_cast<int64_t>(pos_count);
        }
      }
      mean_period_ns = std::max(kMinReplayStepNs, mean_period_ns);
      entries[0].rel_ns = 0;
      for (size_t i = 1; i < entries.size(); ++i) {
        const int64_t a = entries[i - 1].pts_ns;
        const int64_t b = entries[i].pts_ns;
        int64_t step = mean_period_ns;
        if (b >= a) {
          const uint64_t dt_u =
              static_cast<uint64_t>(b) - static_cast<uint64_t>(a);
          if (dt_u <= static_cast<uint64_t>(kMaxContinuousStepNs)) {
            step = static_cast<int64_t>(dt_u);
          }
        }
        entries[i].rel_ns = entries[i - 1].rel_ns + step;
      }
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
      last_error_.clear();
    }
    frames_emitted_.store(0, std::memory_order_relaxed);
    loop_count_.store(0, std::memory_order_relaxed);
    fault_.store(CameraFault::kNone, std::memory_order_release);

    {
      std::lock_guard lock(stop_mutex_);
      stop_ = false;
    }
    running_.store(true, std::memory_order_release);
    connected_.store(true, std::memory_order_release);
    Report(ConnectionState::kConnected, "");

    if (options_.pacing == Pacing::kRealtime) {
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
  uint64_t dropped_frames() const {
    return dropped_.load(std::memory_order_relaxed);
  }
  CameraFault fault() const { return fault_.load(std::memory_order_acquire); }
  std::string fault_message() const {
    std::lock_guard lock(state_mutex_);
    return last_error_;
  }

  size_t DeliverUntil(int64_t now_ns, size_t max_frames) {
    if (options_.pacing != Pacing::kManual || !IsRunning()) return 0;
    const size_t capped_max_frames =
        std::min(max_frames, kMaxDeliverFramesPerCall);
    size_t delivered = 0;
    bool finished = false;
    while (delivered < capped_max_frames) {
      std::vector<std::pair<size_t, uint64_t>> due;
      uint32_t w = 0;
      uint32_t h = 0;
      uint64_t session = 0;
      {
        std::lock_guard lock(state_mutex_);
        if (!manual_start_ns_.has_value()) manual_start_ns_ = now_ns;
        w = width_;
        h = height_;
        session = session_;
        const size_t limit =
            first_emit_node_ns_.has_value()
                ? (capped_max_frames - delivered)
                : 1u;
        while (due.size() < limit) {
          if (next_ < entries_.size()) {
            const int64_t start_ns = *manual_start_ns_;
            const int64_t rel_ns = entries_[next_].rel_ns;
            const bool due_now =
                (now_ns >= start_ns) &&
                (static_cast<uint64_t>(now_ns) -
                     static_cast<uint64_t>(start_ns) >=
                 static_cast<uint64_t>(std::max<int64_t>(0, rel_ns)));
            if (due_now) {
              due.emplace_back(next_,
                               loop_count_.load(std::memory_order_relaxed));
              ++next_;
            } else {
              break;
            }
          } else {
            const int64_t start_ns = *manual_start_ns_;
            const bool reached_end =
                (now_ns >= start_ns) &&
                (static_cast<uint64_t>(now_ns) -
                     static_cast<uint64_t>(start_ns) >=
                 static_cast<uint64_t>(std::max<int64_t>(0, end_rel_ns_)));
            if (reached_end) {
              if (options_.loop && end_rel_ns_ > 0) {
                // Fast-forward in O(1) if `now_ns` jumped ahead by multiple
                // complete loop periods (instead of spinning loop-by-loop).
                const uint64_t elapsed_u =
                    static_cast<uint64_t>(now_ns) -
                    static_cast<uint64_t>(start_ns);
                const uint64_t period_u = static_cast<uint64_t>(end_rel_ns_);
                const uint64_t advance_loops =
                    std::max<uint64_t>(1u, elapsed_u / period_u);
                const uint64_t max_headroom =
                    static_cast<uint64_t>(std::numeric_limits<int64_t>::max()) -
                    static_cast<uint64_t>(start_ns);
                if (advance_loops > max_headroom / period_u) {
                  break;
                }
                const uint64_t delta_u = advance_loops * period_u;
                *manual_start_ns_ =
                    static_cast<int64_t>(static_cast<uint64_t>(start_ns) +
                                         delta_u);
                next_ = 0;
                loop_count_.fetch_add(advance_loops,
                                      std::memory_order_relaxed);
                continue;
              }
              finished = true;
            }
            break;
          }
        }
        if (due.empty()) break;
      }

      const bool anchored_before = HasFirstEmitAnchor();
      for (const auto& [idx, loop_idx] : due) {
        if (EmitFrame(idx, now_ns, session, w, h, loop_idx)) {
          ++delivered;
        }
      }
      if (anchored_before && !options_.loop) break;
    }
    if (finished) {
      connected_.store(false, std::memory_order_release);
      running_.store(false, std::memory_order_release);
      Report(ConnectionState::kDisconnected, "recording ended");
    }
    return delivered;
  }

  bool HasDueFrame(int64_t now_ns) const {
    if (options_.pacing != Pacing::kManual || !IsRunning()) return false;
    std::lock_guard lock(state_mutex_);
    if (entries_.empty()) return false;
    if (!manual_start_ns_.has_value()) return true;
    const int64_t start_ns = *manual_start_ns_;
    if (next_ < entries_.size()) {
      return start_ns + entries_[next_].rel_ns <= now_ns;
    }
    return now_ns >= start_ns + end_rel_ns_;
  }

  size_t frame_count() const {
    std::lock_guard lock(state_mutex_);
    return entries_.size();
  }

  uint64_t frames_emitted() const {
    return frames_emitted_.load(std::memory_order_relaxed);
  }

  uint64_t loop_count() const {
    return loop_count_.load(std::memory_order_relaxed);
  }

  std::string last_error() const {
    std::lock_guard lock(state_mutex_);
    return last_error_;
  }

  int64_t NowNs() const {
    return options_.host_clock ? options_.host_clock() : steady_now_ns();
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
      std::vector<std::pair<std::filesystem::path, int64_t>> rows;
      if (!ParseCsvTimestamps(dir, csv, &rows, error)) {
        return false;
      }
      for (auto& [path, pts] : rows) {
        out->push_back(Entry{std::move(path), pts, 0});
      }
    } else {
      const auto recorded = LoadRecordedFrames(dir);
      if (!recorded.empty()) {
        struct SidecarCandidate {
          std::filesystem::path image_path;
          int64_t capture_ns{0};
          std::string cam_name;
          std::optional<int64_t> cam_id;
        };
        std::vector<SidecarCandidate> candidates;
        std::vector<std::pair<std::string, std::optional<int64_t>>>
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
          std::optional<int64_t> rec_cam_id;
          if (rec.metadata.contains("camera_id") &&
              rec.metadata["camera_id"].is_number_integer()) {
            rec_cam_id = rec.metadata["camera_id"].get<int64_t>();
          }
          candidates.push_back(SidecarCandidate{
              rec.image_path,
              rec.metadata["capture_ns"].get<int64_t>(),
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
          for (size_t i = 0; i < distinct_cameras.size(); ++i) {
            if (i > 0) summary += ", ";
            const auto& [name, id] = distinct_cameras[i];
            summary += "camera_name=";
            summary += name.empty() ? "<unset>" : ("'" + name + "'");
            summary += " camera_id=";
            summary += id.has_value() ? std::to_string(*id) : "<unset>";
          }
          return summary;
        };

        if (!options_.recording_camera_name.empty()) {
          for (const auto& c : candidates) {
            if (c.cam_name == options_.recording_camera_name) {
              out->push_back(Entry{c.image_path, c.capture_ns, 0});
            }
          }
          if (out->empty() && !candidates.empty()) {
            if (error) {
              *error = "no recorded frames matched recording_camera_name '" +
                       options_.recording_camera_name + "' in " +
                       dir.string() + "; found: [" + format_found_cameras() +
                       "]";
            }
            return false;
          }
        } else {
          for (const auto& c : candidates) {
            if (!config_.name.empty() && !c.cam_name.empty() &&
                c.cam_name != "camera") {
              if (c.cam_name != config_.name) continue;
            } else if (c.cam_id.has_value()) {
              if (*c.cam_id != static_cast<int64_t>(config_.camera_id)) {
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
          // Sort multi-boot FrameRecorder recordings chronologically by UTC
          // wall-clock filename prefix first (not raw monotonic PTS, which
          // resets across reboots), breaking ties within a second by PTS.
          std::stable_sort(out->begin(), out->end(),
                           [](const Entry& a, const Entry& b) {
                             return CompareRecordedFrameChronological(
                                 a.path, a.pts_ns, b.path, b.pts_ns);
                           });
        }
      } else {
        std::vector<std::filesystem::path> files;
        for (const auto& entry :
             std::filesystem::directory_iterator(dir, ec)) {
          if (entry.is_regular_file() && entry.path().extension() == ".bmp") {
            files.push_back(entry.path());
          }
        }
        std::sort(files.begin(), files.end());
        const double eff_fps =
            (options_.replay_fps > 0.0) ? options_.replay_fps : config_.fps;
        const int64_t step_ns = static_cast<int64_t>(
            static_cast<double>(kNsPerS) / std::max(1.0, eff_fps));
        for (size_t i = 0; i < files.size(); ++i) {
          out->push_back(
              Entry{files[i], static_cast<int64_t>(i) * step_ns, 0});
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

  bool EmitFrame(size_t idx, int64_t emit_node_ns, uint64_t session,
                 uint32_t expected_w, uint32_t expected_h, uint64_t loop_idx) {
    std::filesystem::path path;
    int64_t pts_ns = 0;
    int64_t rel_ns = 0;
    int64_t end_rel_ns = 0;
    {
      std::lock_guard lock(state_mutex_);
      if (idx >= entries_.size()) return false;
      path = entries_[idx].path;
      pts_ns = entries_[idx].pts_ns;
      rel_ns = entries_[idx].rel_ns;
      end_rel_ns = end_rel_ns_;
    }
    uint32_t w = 0;
    uint32_t h = 0;
    std::vector<uint8_t> pixels;
    if (!DecodeGray8Bmp(path, &w, &h, &pixels) || w != expected_w ||
        h != expected_h) {
      dropped_.fetch_add(1, std::memory_order_relaxed);
      return false;
    }
    FrameCallback cb;
    {
      std::lock_guard lock(callback_mutex_);
      cb = frame_callback_;
    }
    if (!cb) return false;
    int64_t mapped_ns = pts_ns;
    {
      std::lock_guard lock(state_mutex_);
      if (!first_pts_ns_.has_value()) {
        first_pts_ns_ = pts_ns;
        first_emit_node_ns_ = emit_node_ns;
        if (options_.pacing == Pacing::kManual) {
          manual_start_ns_ = emit_node_ns - rel_ns;
        }
      }
      const int64_t base_ns = *first_emit_node_ns_;
      const uint64_t max_i64 =
          static_cast<uint64_t>(std::numeric_limits<int64_t>::max());
      const uint64_t rel_u =
          static_cast<uint64_t>(std::max<int64_t>(0, rel_ns));
      const uint64_t period_u =
          static_cast<uint64_t>(std::max<int64_t>(0, end_rel_ns));
      uint64_t total_add = rel_u;
      bool overflow = false;
      if (loop_idx > 0 && period_u > 0) {
        if (loop_idx > (std::numeric_limits<uint64_t>::max() - rel_u) /
                           period_u) {
          overflow = true;
        } else {
          total_add += loop_idx * period_u;
        }
      }
      if (overflow) {
        mapped_ns = std::numeric_limits<int64_t>::max();
      } else {
        const uint64_t headroom =
            (base_ns >= 0) ? (max_i64 - static_cast<uint64_t>(base_ns))
                           : (max_i64 + static_cast<uint64_t>(-(base_ns + 1)) + 1u);
        if (total_add >= headroom) {
          mapped_ns = std::numeric_limits<int64_t>::max();
        } else {
          mapped_ns =
              static_cast<int64_t>(static_cast<uint64_t>(base_ns) + total_add);
        }
      }
    }
    const uint64_t seq =
        frames_emitted_.fetch_add(1, std::memory_order_relaxed) + 1;
    FrameMetadata meta;
    meta.camera_id = config_.camera_id;
    meta.session_id = session;
    meta.sequence_number = seq;
    meta.capture_time_ns = mapped_ns;
    meta.raw_timestamp_ns = pts_ns;
    meta.clock_domain = ClockDomain::kHostMonotonic;
    meta.timestamp_kind = TimestampKind::kPresentation;
    meta.mapping_quality = TimestampMappingQuality::kEstimated;
    meta.width = w;
    meta.height = h;
    meta.stride = w;
    meta.format = PixelFormat::kGray8;
    cb(Frame::Owned(meta, std::move(pixels)));
    return true;
  }

  void PlayRealtime() {
    if (config_.on_thread_start) {
      config_.on_thread_start("recorded_camera");
    }
    std::vector<Entry> entries;
    uint32_t w = 0;
    uint32_t h = 0;
    uint64_t session = 0;
    int64_t end_rel_ns = 0;
    {
      std::lock_guard lock(state_mutex_);
      entries = entries_;
      w = width_;
      h = height_;
      session = session_;
      end_rel_ns = end_rel_ns_;
    }
    int64_t start_ns = NowNs();
    bool anchored = false;
    uint64_t loop_idx = 0;
    while (true) {
      for (size_t i = 0; i < entries.size(); ++i) {
        const int64_t due_ns = start_ns + entries[i].rel_ns;
        if (!WaitUntil(due_ns)) return;
        {
          std::lock_guard lock(stop_mutex_);
          if (stop_) return;
        }
        if (EmitFrame(i, NowNs(), session, w, h, loop_idx) && !anchored) {
          std::lock_guard lock(state_mutex_);
          if (first_emit_node_ns_.has_value()) {
            start_ns = *first_emit_node_ns_ - entries[i].rel_ns;
            anchored = true;
          }
        }
      }
      if (!WaitUntil(start_ns + end_rel_ns)) return;
      if (!options_.loop) break;
      start_ns += end_rel_ns;
      ++loop_idx;
      loop_count_.store(loop_idx, std::memory_order_relaxed);
    }
    connected_.store(false, std::memory_order_release);
    running_.store(false, std::memory_order_release);
    Report(ConnectionState::kDisconnected, "recording ended");
  }

  bool WaitUntil(int64_t due_ns) {
    const int64_t max_slice_ns =
        options_.host_clock ? kCustomClockWaitSliceNs : kSteadyClockWaitSliceNs;
    while (true) {
      const int64_t now_ns = NowNs();
      if (now_ns >= due_ns) return true;
      const int64_t wait_ns =
          std::min<int64_t>(due_ns - now_ns, max_slice_ns);
      std::unique_lock lock(stop_mutex_);
      if (stop_cv_.wait_for(lock, std::chrono::nanoseconds(wait_ns),
                            [this] { return stop_; })) {
        return false;
      }
    }
  }

  void Report(ConnectionState state, std::string_view reason) {
    ConnectionCallback cb;
    {
      std::lock_guard lock(callback_mutex_);
      cb = connection_callback_;
    }
    if (cb) cb(state, reason);
  }

  CameraSourceConfig config_;
  Options options_;

  mutable std::mutex state_mutex_;
  std::vector<Entry> entries_;
  uint32_t width_{0};
  uint32_t height_{0};
  int64_t mean_period_ns_{kDefaultMeanPeriod60FpsNs};
  int64_t end_rel_ns_{0};
  std::optional<int64_t> manual_start_ns_;
  std::optional<int64_t> first_pts_ns_;
  std::optional<int64_t> first_emit_node_ns_;
  size_t next_{0};
  uint64_t session_{0};
  std::string last_error_;

  std::mutex callback_mutex_;
  FrameCallback frame_callback_;
  ConnectionCallback connection_callback_;

  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  std::atomic<uint64_t> dropped_{0};
  std::atomic<uint64_t> frames_emitted_{0};
  std::atomic<uint64_t> loop_count_{0};
  std::atomic<CameraFault> fault_{CameraFault::kNone};

  std::mutex stop_mutex_;
  std::condition_variable stop_cv_;
  bool stop_{false};
  std::thread play_thread_;
};

RecordedCameraSource::RecordedCameraSource(const CameraSourceConfig& config)
    : RecordedCameraSource(config, Options{}) {}

RecordedCameraSource::RecordedCameraSource(const CameraSourceConfig& config,
                                           Options options)
    : impl_(std::make_unique<Impl>(config, std::move(options))) {}

RecordedCameraSource::RecordedCameraSource(const CameraSourceConfig& config,
                                           Pacing pacing, HostClock host_clock,
                                           std::string recording_camera_name)
    : RecordedCameraSource(
          config, Options{.pacing = pacing,
                          .host_clock = std::move(host_clock),
                          .recording_camera_name =
                              std::move(recording_camera_name)}) {}

RecordedCameraSource::~RecordedCameraSource() = default;

uint32_t RecordedCameraSource::camera_id() const {
  return impl_->config_.camera_id;
}

std::string RecordedCameraSource::device_id() const {
  return impl_->config_.device_path;
}

std::string RecordedCameraSource::name() const { return "recording"; }

std::vector<CameraMode> RecordedCameraSource::SupportedModes() const {
  return {impl_->CurrentMode()};
}

CameraMode RecordedCameraSource::CurrentMode() const {
  return impl_->CurrentMode();
}

CameraMode RecordedCameraSource::RequestedMode() const {
  return impl_->CurrentMode();
}

CameraMode RecordedCameraSource::NegotiatedMode() const {
  return impl_->CurrentMode();
}

bool RecordedCameraSource::SetMode(const CameraMode&) { return true; }

CameraControls RecordedCameraSource::GetControls() const {
  return impl_->config_.controls;
}

bool RecordedCameraSource::SetControls(const CameraControls&) { return true; }

bool RecordedCameraSource::controls_applied() const { return true; }

void RecordedCameraSource::SetFrameCallback(FrameCallback callback) {
  impl_->SetFrameCallback(std::move(callback));
}

void RecordedCameraSource::SetConnectionCallback(ConnectionCallback callback) {
  impl_->SetConnectionCallback(std::move(callback));
}

bool RecordedCameraSource::Start() { return impl_->Start(); }

void RecordedCameraSource::Stop() { impl_->Stop(); }

bool RecordedCameraSource::IsRunning() const { return impl_->IsRunning(); }

bool RecordedCameraSource::IsConnected() const { return impl_->IsConnected(); }

uint64_t RecordedCameraSource::dropped_frames() const {
  return impl_->dropped_frames();
}

CameraFault RecordedCameraSource::fault() const { return impl_->fault(); }

std::string RecordedCameraSource::fault_message() const {
  return impl_->fault_message();
}

ClockDomain RecordedCameraSource::clock_domain() const {
  return ClockDomain::kHostMonotonic;
}

size_t RecordedCameraSource::DeliverUntil(int64_t now_ns, size_t max_frames) {
  return impl_->DeliverUntil(now_ns, max_frames);
}

bool RecordedCameraSource::HasDueFrame(int64_t now_ns) const {
  return impl_->HasDueFrame(now_ns);
}

size_t RecordedCameraSource::frame_count() const {
  return impl_->frame_count();
}

uint64_t RecordedCameraSource::frames_emitted() const {
  return impl_->frames_emitted();
}

uint64_t RecordedCameraSource::loop_count() const {
  return impl_->loop_count();
}

std::string RecordedCameraSource::last_error() const {
  return impl_->last_error();
}

}  // namespace vision
