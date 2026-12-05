#include "core/recording.hpp"

#include <algorithm>
#include <cstdio>
#include <fstream>
#include <iomanip>
#include <map>
#include <sstream>

namespace vision {
namespace {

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
  j["mounting"] = {
      {"x_m", config.extrinsics.x_m},
      {"y_m", config.extrinsics.y_m},
      {"z_m", config.extrinsics.z_m},
      {"roll_rad", config.extrinsics.roll_rad},
      {"pitch_rad", config.extrinsics.pitch_rad},
      {"yaw_rad", config.extrinsics.yaw_rad},
  };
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
  std::lock_guard lock(mutex_);
  if (!options_.output_dir.empty()) {
    std::error_code ec;
    std::filesystem::create_directories(options_.output_dir, ec);
    ScanExistingLocked();
  }
}

void FrameRecorder::ScanExistingLocked() {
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

void FrameRecorder::PruneOldestLocked(uint64_t incoming_bytes) {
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
    for (const auto& f : g.files) {
      std::error_code rm_ec;
      std::filesystem::remove(f, rm_ec);
    }
    cur = (cur > g.bytes) ? (cur - g.bytes) : 0;
  }
  bytes_written_.store(cur, std::memory_order_relaxed);
}

bool FrameRecorder::MaybeRecord(const Frame& frame, const FrameResult& result,
                                const PipelineConfig& config,
                                std::optional<Pose2d> truth) {
  std::lock_guard lock(mutex_);
  if (options_.output_dir.empty()) return false;
  const bool has_rejected = (result.pose.rejected_tag_count > 0);
  const int64_t now = frame.capture_time_ns();
  if (has_rejected && options_.rejected_hz > 0.0) {
    const int64_t period_ns =
        static_cast<int64_t>(1e9 / options_.rejected_hz);
    if (last_rejected_ns_ == 0 || now - last_rejected_ns_ >= period_ns) {
      last_rejected_ns_ = now;
      return WriteNowLocked(frame, result, config, "rejected", truth);
    }
  }
  if (options_.sample_hz > 0.0) {
    const int64_t period_ns = static_cast<int64_t>(1e9 / options_.sample_hz);
    if (last_sampled_ns_ == 0 || now - last_sampled_ns_ >= period_ns) {
      last_sampled_ns_ = now;
      return WriteNowLocked(frame, result, config, "sampled", truth);
    }
  }
  return false;
}

bool FrameRecorder::WriteNow(const Frame& frame, const FrameResult& result,
                             const PipelineConfig& config,
                             std::string_view reason,
                             std::optional<Pose2d> truth) {
  std::lock_guard lock(mutex_);
  return WriteNowLocked(frame, result, config, reason, truth);
}

bool FrameRecorder::WriteNowLocked(const Frame& frame,
                                   const FrameResult& result,
                                   const PipelineConfig& config,
                                   std::string_view reason,
                                   std::optional<Pose2d> truth) {
  if (options_.output_dir.empty() || !frame.holds_image()) return false;
  const uint8_t* gray = frame.AsGray8(gray_scratch_);
  if (!gray) return false;
  const uint32_t stride =
      (frame.format() == PixelFormat::kGray8 && frame.stride() == frame.width())
          ? frame.stride()
          : frame.width();
  auto bmp = EncodeGray8Bmp(gray, frame.width(), frame.height(), stride);
  auto json_str = BuildFrameSidecarJson(result, config, reason, truth).dump(2);

  const uint64_t total_new = bmp.size() + json_str.size();
  if (options_.max_bytes > 0 && total_new > options_.max_bytes) {
    return false;
  }
  PruneOldestLocked(total_new);

  std::error_code ec;
  std::filesystem::create_directories(options_.output_dir, ec);

  std::ostringstream stem;
  stem << std::setw(20) << std::setfill('0')
       << static_cast<uint64_t>(std::max<int64_t>(0, frame.capture_time_ns()))
       << "_" << reason;
  const auto img_path = options_.output_dir / (stem.str() + ".bmp");
  const auto json_path = options_.output_dir / (stem.str() + ".json");

  {
    std::ofstream img_out(img_path, std::ios::binary);
    if (!img_out.is_open()) return false;
    img_out.write(reinterpret_cast<const char*>(bmp.data()),
                  static_cast<std::streamsize>(bmp.size()));
    if (!img_out.good()) return false;
  }
  {
    std::ofstream j_out(json_path);
    if (!j_out.is_open()) return false;
    j_out << json_str;
    if (!j_out.good()) return false;
  }

  frames_written_.fetch_add(1, std::memory_order_relaxed);
  bytes_written_.fetch_add(total_new, std::memory_order_relaxed);
  return true;
}

bool FrameRecorder::DeleteRecording(std::string_view id_or_filename) {
  std::lock_guard lock(mutex_);
  if (options_.output_dir.empty()) return false;
  uint64_t freed = 0;
  if (!DeleteRecordedFrame(options_.output_dir, id_or_filename, &freed)) {
    return false;
  }
  const uint64_t cur = bytes_written_.load(std::memory_order_relaxed);
  bytes_written_.store(cur > freed ? (cur - freed) : 0,
                       std::memory_order_relaxed);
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
