#include "core/recording.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>

#include "core/time.hpp"

namespace vision {
namespace {

constexpr size_t kMaxSanitizedTokenLen = 24;
constexpr size_t kUtcPrefixBufBytes = 32;
constexpr int kSidecarJsonIndentSpaces = 2;
constexpr int kTimestampFilenamePadWidth = 20;
constexpr mode_t kRecordingFileMode = 0644;

bool WriteFileAtomic(const std::filesystem::path& path, const void* data,
                     size_t len) {
  static std::atomic<uint64_t> tmp_seq{0};
  const uint64_t seq = tmp_seq.fetch_add(1, std::memory_order_relaxed);
  const std::filesystem::path tmp_path =
      path.string() + ".tmp." + std::to_string(::getpid()) + "." +
      std::to_string(seq);
  const int fd = ::open(tmp_path.c_str(),
                        O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                        kRecordingFileMode);
  if (fd < 0) return false;
  size_t off = 0;
  bool ok = true;
  const auto* bytes = static_cast<const uint8_t*>(data);
  while (off < len) {
    const ssize_t n = ::write(fd, bytes + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      ok = false;
      break;
    }
    off += static_cast<size_t>(n);
  }
  if (ok) {
    ok = (::fsync(fd) == 0);
  }
  ::close(fd);
  std::error_code ec;
  if (!ok) {
    std::filesystem::remove(tmp_path, ec);
    return false;
  }
  if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
    std::filesystem::remove(tmp_path, ec);
    return false;
  }
  return true;
}

std::string DistortionModelName(gpu_apriltags::DistortionModel m) {
  switch (m) {
    case gpu_apriltags::DistortionModel::None:
      return "pinhole";
    case gpu_apriltags::DistortionModel::BrownConrady:
      return "brown_conrady";
    case gpu_apriltags::DistortionModel::KannalaBrandt:
      return "kannala_brandt";
  }
  return "pinhole";
}

nlohmann::json SerializeIntrinsics(const gpu_apriltags::CameraModel& cam) {
  nlohmann::json j = {
      {"model", DistortionModelName(cam.distortion_model)},
      {"width", cam.width},
      {"height", cam.height},
      {"fx", cam.fx},
      {"fy", cam.fy},
      {"cx", cam.cx},
      {"cy", cam.cy},
  };
  if (cam.distortion_model == gpu_apriltags::DistortionModel::KannalaBrandt) {
    j["k1"] = cam.fisheye_k[0];
    j["k2"] = cam.fisheye_k[1];
    j["k3"] = cam.fisheye_k[2];
    j["k4"] = cam.fisheye_k[3];
  } else {
    j["k1"] = cam.k1;
    j["k2"] = cam.k2;
    j["k3"] = cam.k3;
    j["p1"] = cam.p1;
    j["p2"] = cam.p2;
    if (cam.k4 != 0.0 || cam.k5 != 0.0 || cam.k6 != 0.0) {
      j["k4"] = cam.k4;
      j["k5"] = cam.k5;
      j["k6"] = cam.k6;
    }
  }
  if (cam.readout_time_s > 0.0) {
    j["readout_time_s"] = cam.readout_time_s;
  }
  return j;
}

bool SanitizeStem(std::string_view input, std::string* stem_out) {
  if (input.empty() || !stem_out) return false;
  if (input.find('/') != std::string_view::npos ||
      input.find('\\') != std::string_view::npos ||
      input.find("..") != std::string_view::npos) {
    return false;
  }
  std::filesystem::path p(input);
  std::string stem = p.stem().string();
  if (stem.empty() || stem == "." || stem == "..") return false;
  *stem_out = std::move(stem);
  return true;
}

std::string SanitizeToken(std::string_view raw, std::string_view fallback) {
  std::string out;
  out.reserve(std::min<size_t>(raw.size(), kMaxSanitizedTokenLen));
  for (char c : raw) {
    if (out.size() >= kMaxSanitizedTokenLen) break;
    const unsigned char uc = static_cast<unsigned char>(c);
    if (std::isalnum(uc)) {
      out.push_back(static_cast<char>(std::tolower(uc)));
    } else if (c == '_' || c == '-') {
      if (out.empty() || out.back() != '_') out.push_back('_');
    }
  }
  while (!out.empty() && out.back() == '_') out.pop_back();
  if (out.empty()) return std::string(fallback);
  return out;
}

std::string WallClockPrefixUtc() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  gmtime_r(&now, &utc);
  char buf[kUtcPrefixBufBytes];
  std::strftime(buf, sizeof(buf), "%Y%m%dT%H%M%SZ", &utc);
  return std::string(buf);
}

bool EncodeBmpAndJson(const Frame& frame, const FrameResult& result,
                      const PipelineConfig& config, std::string_view reason,
                      std::optional<Pose2d> truth,
                      std::vector<uint8_t>& gray_scratch,
                      std::vector<uint8_t>& bmp_out,
                      std::string& json_out) {
  if (!frame.holds_image()) return false;
  const uint8_t* gray = frame.AsGray8(gray_scratch);
  if (!gray) return false;
  const uint32_t stride =
      (frame.format() == PixelFormat::kGray8 && frame.stride() == frame.width())
          ? frame.stride()
          : frame.width();
  bmp_out = EncodeGray8Bmp(gray, frame.width(), frame.height(), stride);
  if (bmp_out.empty()) return false;
  json_out = BuildFrameSidecarJson(result, config, reason, truth)
                 .dump(kSidecarJsonIndentSpaces);
  return true;
}

}  // namespace

nlohmann::json BuildFrameSidecarJson(const FrameResult& result,
                                     const PipelineConfig& config,
                                     std::string_view reason,
                                     std::optional<Pose2d> truth) {
  nlohmann::json j = result.ToJson();
  j["format_version"] = kRecordingFormatVersion;
  j["camera"] = config.camera_name;
  j["reason"] = std::string(reason);
  j["intrinsics"] = SerializeIntrinsics(config.camera_model);
  if (HasValidExtrinsics(config.extrinsics)) {
    const auto& ext = *config.extrinsics;
    j["mounting"] = {
        {"x_m", ext.x_m},
        {"y_m", ext.y_m},
        {"z_m", ext.z_m},
        {"roll_rad", ext.roll_rad},
        {"pitch_rad", ext.pitch_rad},
        {"yaw_rad", ext.yaw_rad},
    };
  } else {
    j["mounting"] = nullptr;
  }
  j["detector"] = config.detector.ToJson();
  j["detections"] = j["tags"];
  j["observation"] = j["pose"];
  if (truth.has_value()) {
    j["truth"] = {
        {"x_m", truth->x_m},
        {"y_m", truth->y_m},
        {"yaw_rad", truth->yaw_rad},
    };
  } else {
    j["truth"] = nullptr;
  }
  return j;
}

FrameRecorder::FrameRecorder(Options options) : options_(std::move(options)) {
  auto sanitize_hz = [](double hz) noexcept -> double {
    if (!std::isfinite(hz) || hz <= 0.0) return 0.0;
    return std::max(hz, kMinPositiveRecordingHz);
  };
  options_.sample_hz = sanitize_hz(options_.sample_hz);
  options_.rejected_hz = sanitize_hz(options_.rejected_hz);
  {
    std::lock_guard lock(disk_mu_);
    if (!options_.output_dir.empty()) {
      std::error_code ec;
      std::filesystem::create_directories(options_.output_dir, ec);
      ScanExistingDiskLocked();
    }
  }
  if (!options_.output_dir.empty()) {
    writer_thread_ = std::thread([this]() { WriterLoop(); });
  }
}

FrameRecorder::~FrameRecorder() {
  {
    std::lock_guard lock(queue_mu_);
    stopping_ = true;
  }
  queue_cv_.notify_all();
  if (writer_thread_.joinable()) {
    writer_thread_.join();
  }
}

void FrameRecorder::FlushQueueLocked(std::unique_lock<std::mutex>& queue_lock) {
  flush_cv_.wait(queue_lock, [this]() {
    return write_queue_.empty() && !write_in_progress_;
  });
}

void FrameRecorder::Flush() {
  std::unique_lock lock(queue_mu_);
  FlushQueueLocked(lock);
}

void FrameRecorder::WriterLoop() {
  std::vector<uint8_t> worker_scratch;
  while (true) {
    PendingWrite item;
    {
      std::unique_lock lock(queue_mu_);
      queue_cv_.wait(lock, [this]() {
        return stopping_ || !write_queue_.empty();
      });
      if (write_queue_.empty()) {
        if (stopping_) break;
        continue;
      }
      item = std::move(write_queue_.front());
      write_queue_.pop_front();
      write_in_progress_ = true;
    }

    std::vector<uint8_t> bmp;
    std::string json_str;
    if (EncodeBmpAndJson(item.frame, item.result, item.config, item.reason,
                         item.truth, worker_scratch, bmp, json_str)) {
      std::lock_guard lock(disk_mu_);
      (void)WriteEncodedDiskLocked(item.frame, bmp, json_str, item.config,
                                   item.reason);
    }

    {
      std::lock_guard lock(queue_mu_);
      write_in_progress_ = false;
    }
    flush_cv_.notify_all();
  }
}

void FrameRecorder::ScanExistingDiskLocked() {
  uint64_t total_bytes = 0;
  uint64_t pair_count = 0;
  std::error_code ec;
  if (!std::filesystem::is_directory(options_.output_dir, ec)) {
    bytes_written_.store(0, std::memory_order_relaxed);
    frames_written_.store(0, std::memory_order_relaxed);
    return;
  }
  for (const auto& entry :
       std::filesystem::directory_iterator(options_.output_dir, ec)) {
    if (!entry.is_regular_file()) continue;
    const auto ext = entry.path().extension();
    if (ext == ".bmp" || ext == ".png" || ext == ".json") {
      std::error_code sz_ec;
      const auto sz = entry.file_size(sz_ec);
      if (!sz_ec) total_bytes += sz;
      if (ext == ".json") ++pair_count;
    }
  }
  bytes_written_.store(total_bytes, std::memory_order_relaxed);
  frames_written_.store(pair_count, std::memory_order_relaxed);
}

void FrameRecorder::PruneOldestDiskLocked(uint64_t incoming_bytes) {
  if (options_.max_bytes == 0 || options_.output_dir.empty()) return;
  uint64_t cur = bytes_written_.load(std::memory_order_relaxed);
  if (cur + incoming_bytes <= options_.max_bytes) return;

  // Group existing files by stem (filenames start with zero-padded timestamp
  // so lexicographic order is oldest-first).
  struct StemGroup {
    std::vector<std::filesystem::path> files;
    uint64_t bytes{0};
  };
  std::map<std::string, StemGroup> groups;
  std::error_code ec;
  for (const auto& entry :
       std::filesystem::directory_iterator(options_.output_dir, ec)) {
    if (!entry.is_regular_file()) continue;
    const auto ext = entry.path().extension();
    if (ext != ".bmp" && ext != ".png" && ext != ".json") continue;
    std::error_code sz_ec;
    const uint64_t sz = entry.file_size(sz_ec);
    auto& g = groups[entry.path().stem().string()];
    g.files.push_back(entry.path());
    if (!sz_ec) g.bytes += sz;
  }

  for (const auto& [stem, g] : groups) {
    if (cur + incoming_bytes <= options_.max_bytes) break;
    bool removed_json = false;
    uint64_t removed_bytes = 0;
    for (const auto& f : g.files) {
      std::error_code sz_ec;
      const uint64_t fsz = std::filesystem::file_size(f, sz_ec);
      std::error_code rm_ec;
      if (std::filesystem::remove(f, rm_ec) && !rm_ec) {
        if (!sz_ec) removed_bytes += fsz;
        if (f.extension() == ".json") removed_json = true;
      }
    }
    cur = (cur > removed_bytes) ? (cur - removed_bytes) : 0;
    if (removed_json) {
      const uint64_t fw = frames_written_.load(std::memory_order_relaxed);
      if (fw > 0) {
        frames_written_.store(fw - 1, std::memory_order_relaxed);
      }
    }
  }
  bytes_written_.store(cur, std::memory_order_relaxed);
}

bool FrameRecorder::MaybeRecord(const Frame& frame, const FrameResult& result,
                                const PipelineConfig& config,
                                std::optional<Pose2d> truth) {
  std::string chosen_reason;
  {
    std::lock_guard lock(queue_mu_);
    if (options_.output_dir.empty() || stopping_ || !frame.holds_image()) {
      return false;
    }
    const std::string cam_key =
        config.camera_name.empty() ? std::to_string(config.camera_id)
                                   : config.camera_name;
    auto& rate = rate_by_camera_[cam_key];
    const bool has_rejected = (result.pose.rejected_tag_count > 0);
    const int64_t now = frame.capture_time_ns();
    if (has_rejected && options_.rejected_hz > 0.0) {
      const int64_t period_ns = static_cast<int64_t>(
          static_cast<double>(kNsPerS) / options_.rejected_hz);
      if (rate.last_rejected_ns == 0 ||
          now < rate.last_rejected_ns ||
          now - rate.last_rejected_ns >= period_ns) {
        rate.last_rejected_ns = now;
        chosen_reason = "rejected";
      }
    }
    if (chosen_reason.empty() && options_.sample_hz > 0.0) {
      const int64_t period_ns = static_cast<int64_t>(
          static_cast<double>(kNsPerS) / options_.sample_hz);
      if (rate.last_sampled_ns == 0 ||
          now < rate.last_sampled_ns ||
          now - rate.last_sampled_ns >= period_ns) {
        rate.last_sampled_ns = now;
        chosen_reason = "sampled";
      }
    }
    if (chosen_reason.empty()) return false;

    const size_t max_q = std::max<size_t>(1, options_.max_queue_size);
    if (write_queue_.size() >= max_q) {
      return false;
    }
  }
  // Clone frame pixel buffer outside `queue_mu_` so Flush()/WriterLoop() are
  // never blocked by multi-megabyte buffer copies.
  Frame cloned = frame.Clone();
  {
    std::lock_guard lock(queue_mu_);
    const size_t max_q = std::max<size_t>(1, options_.max_queue_size);
    if (stopping_ || write_queue_.size() >= max_q) {
      return false;
    }
    write_queue_.push_back(PendingWrite{
        std::move(cloned), result, config, std::move(chosen_reason), truth});
  }
  queue_cv_.notify_one();
  return true;
}

bool FrameRecorder::WriteNow(const Frame& frame, const FrameResult& result,
                             const PipelineConfig& config,
                             std::string_view reason,
                             std::optional<Pose2d> truth) {
  Flush();
  std::lock_guard lock(disk_mu_);
  return WriteNowDiskLocked(frame, result, config, reason, truth);
}

bool FrameRecorder::WriteEncodedDiskLocked(const Frame& frame,
                                           const std::vector<uint8_t>& bmp,
                                           const std::string& json_str,
                                           const PipelineConfig& config,
                                           std::string_view reason) {
  if (options_.output_dir.empty() || bmp.empty()) return false;
  const uint64_t total_new = bmp.size() + json_str.size();
  if (options_.max_bytes > 0 && total_new > options_.max_bytes) {
    return false;
  }
  PruneOldestDiskLocked(total_new);

  std::error_code ec;
  std::filesystem::create_directories(options_.output_dir, ec);

  const std::string cam_tok = SanitizeToken(
      config.camera_name.empty() ? std::to_string(config.camera_id)
                                 : config.camera_name,
      "cam");
  const std::string reason_tok = SanitizeToken(reason, "frame");
  std::ostringstream base_stem;
  base_stem << WallClockPrefixUtc() << "_"
            << std::setw(kTimestampFilenamePadWidth) << std::setfill('0')
            << static_cast<uint64_t>(
                   std::max<int64_t>(0, frame.capture_time_ns()))
            << "_" << cam_tok << "_" << reason_tok;

  std::string stem = base_stem.str();
  auto img_path = options_.output_dir / (stem + ".bmp");
  auto json_path = options_.output_dir / (stem + ".json");
  while (std::filesystem::exists(img_path, ec) ||
         std::filesystem::exists(json_path, ec)) {
    stem = base_stem.str() + "_" + std::to_string(++write_seq_);
    img_path = options_.output_dir / (stem + ".bmp");
    json_path = options_.output_dir / (stem + ".json");
  }

  if (!WriteFileAtomic(img_path, bmp.data(), bmp.size())) {
    return false;
  }
  if (!WriteFileAtomic(json_path, json_str.data(), json_str.size())) {
    std::error_code rm_ec;
    std::filesystem::remove(img_path, rm_ec);
    return false;
  }

  frames_written_.fetch_add(1, std::memory_order_relaxed);
  bytes_written_.fetch_add(total_new, std::memory_order_relaxed);
  return true;
}

bool FrameRecorder::WriteNowDiskLocked(const Frame& frame,
                                       const FrameResult& result,
                                       const PipelineConfig& config,
                                       std::string_view reason,
                                       std::optional<Pose2d> truth) {
  if (options_.output_dir.empty() || !frame.holds_image()) return false;
  std::vector<uint8_t> bmp;
  std::string json_str;
  if (!EncodeBmpAndJson(frame, result, config, reason, truth, gray_scratch_,
                        bmp, json_str)) {
    return false;
  }
  return WriteEncodedDiskLocked(frame, bmp, json_str, config, reason);
}

bool FrameRecorder::DeleteRecording(std::string_view id_or_filename) {
  Flush();
  std::lock_guard lock(disk_mu_);
  if (options_.output_dir.empty()) return false;
  uint64_t freed = 0;
  if (!DeleteRecordedFrame(options_.output_dir, id_or_filename, &freed)) {
    return false;
  }
  const uint64_t cur = bytes_written_.load(std::memory_order_relaxed);
  bytes_written_.store(cur > freed ? (cur - freed) : 0,
                       std::memory_order_relaxed);
  const uint64_t fw = frames_written_.load(std::memory_order_relaxed);
  if (fw > 0) {
    frames_written_.store(fw - 1, std::memory_order_relaxed);
  }
  return true;
}

bool DeleteRecordedFrame(const std::filesystem::path& dir,
                         std::string_view id_or_filename,
                         uint64_t* bytes_freed) {
  if (bytes_freed) *bytes_freed = 0;
  if (dir.empty()) return false;
  std::string stem;
  if (!SanitizeStem(id_or_filename, &stem)) return false;

  bool removed_any = false;
  uint64_t freed = 0;
  for (const char* ext : {".bmp", ".png", ".json"}) {
    const auto p = dir / (stem + ext);
    std::error_code ec;
    if (std::filesystem::is_regular_file(p, ec)) {
      std::error_code sz_ec;
      const uint64_t sz = std::filesystem::file_size(p, sz_ec);
      if (std::filesystem::remove(p, ec)) {
        removed_any = true;
        if (!sz_ec) freed += sz;
      }
    }
  }
  if (bytes_freed) *bytes_freed = freed;
  return removed_any;
}

std::vector<RecordedFrameEntry> LoadRecordedFrames(
    const std::filesystem::path& dir) {
  std::vector<RecordedFrameEntry> out;
  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) return out;

  for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
    if (!entry.is_regular_file()) continue;
    if (entry.path().extension() != ".json") continue;
    auto stem = entry.path().stem().string();
    auto bmp_path = dir / (stem + ".bmp");
    auto png_path = dir / (stem + ".png");
    std::filesystem::path img_path;
    if (std::filesystem::is_regular_file(bmp_path, ec)) {
      img_path = bmp_path;
    } else if (std::filesystem::is_regular_file(png_path, ec)) {
      img_path = png_path;
    } else {
      continue;
    }
    try {
      std::ifstream in(entry.path());
      nlohmann::json meta = nlohmann::json::parse(in);
      out.push_back(RecordedFrameEntry{std::move(stem), std::move(img_path),
                                       entry.path(), std::move(meta)});
    } catch (...) {
      continue;
    }
  }
  std::sort(out.begin(), out.end(),
            [](const RecordedFrameEntry& a, const RecordedFrameEntry& b) {
              return a.id < b.id;
            });
  return out;
}

}  // namespace vision
