#include "core/persistence.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <sstream>
#include <unistd.h>

namespace vision {
namespace {

bool IsFiniteNumber(const nlohmann::json& j, double* out) {
  if (!j.is_number()) return false;
  const double v = j.get<double>();
  if (!std::isfinite(v)) return false;
  if (out) *out = v;
  return true;
}

std::string DistortionModelToString(gpu_apriltags::DistortionModel m) {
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

bool DistortionModelFromString(std::string_view s,
                               gpu_apriltags::DistortionModel* out) {
  if (!out) return false;
  if (s == "pinhole" || s == "none" || s == "None") {
    *out = gpu_apriltags::DistortionModel::None;
    return true;
  }
  if (s == "brown_conrady" || s == "BrownConrady" || s == "opencv" ||
      s == "plumb_bob") {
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

uint64_t Fnv1a64(std::string_view data) noexcept {
  uint64_t hash = 14695981039346656037ULL;
  for (unsigned char c : data) {
    hash ^= static_cast<uint64_t>(c);
    hash *= 1099511628211ULL;
  }
  return hash;
}

bool WriteAllFd(int fd, const char* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::write(fd, data + off, len - off);
    if (n < 0) {
      if (errno == EINTR) continue;
      return false;
    }
    off += static_cast<size_t>(n);
  }
  return true;
}

}  // namespace

std::string QualityLabelFromReprojError(double reproj_error_px) {
  if (!std::isfinite(reproj_error_px) || reproj_error_px < 0.0) {
    return "Poor";
  }
  if (reproj_error_px < 0.35) return "Good";
  if (reproj_error_px < 0.80) return "Fair";
  return "Poor";
}

std::string CurrentUtcIso8601() {
  const std::time_t now = std::time(nullptr);
  std::tm utc{};
  gmtime_r(&now, &utc);
  std::ostringstream oss;
  oss << std::put_time(&utc, "%Y-%m-%dT%H:%M:%SZ");
  return oss.str();
}

std::string PixelFormatToConfigString(PixelFormat format) {
  return std::string(PixelFormatToString(format));
}

bool PixelFormatFromString(std::string_view s, PixelFormat* out) {
  if (!out) return false;
  if (s == "Gray8" || s == "gray8" || s == "GRAY8") {
    *out = PixelFormat::kGray8;
    return true;
  }
  if (s == "Rgb8" || s == "rgb8" || s == "RGB8") {
    *out = PixelFormat::kRgb8;
    return true;
  }
  if (s == "Bgr8" || s == "bgr8" || s == "BGR8") {
    *out = PixelFormat::kBgr8;
    return true;
  }
  if (s == "Yuyv" || s == "yuyv" || s == "YUYV") {
    *out = PixelFormat::kYuyv;
    return true;
  }
  if (s == "Bgra8" || s == "bgra8" || s == "BGRA8") {
    *out = PixelFormat::kBgra8;
    return true;
  }
  return false;
}

nlohmann::json CameraModelToJson(const gpu_apriltags::CameraModel& cam) {
  nlohmann::json j = {
      {"distortion_model", DistortionModelToString(cam.distortion_model)},
      {"width", cam.width},
      {"height", cam.height},
      {"fx", cam.fx},
      {"fy", cam.fy},
      {"cx", cam.cx},
      {"cy", cam.cy},
  };
  if (cam.distortion_model == gpu_apriltags::DistortionModel::KannalaBrandt) {
    j["fisheye_k"] = {cam.fisheye_k[0], cam.fisheye_k[1], cam.fisheye_k[2],
                      cam.fisheye_k[3]};
    j["k1"] = cam.fisheye_k[0];
    j["k2"] = cam.fisheye_k[1];
    j["k3"] = cam.fisheye_k[2];
    j["k4"] = cam.fisheye_k[3];
  } else {
    j["k1"] = cam.k1;
    j["k2"] = cam.k2;
    j["p1"] = cam.p1;
    j["p2"] = cam.p2;
    j["k3"] = cam.k3;
    if (cam.k4 != 0.0 || cam.k5 != 0.0 || cam.k6 != 0.0) {
      j["k4"] = cam.k4;
      j["k5"] = cam.k5;
      j["k6"] = cam.k6;
    }
  }
  if (cam.readout_time_s > 0.0) {
    j["readout_time_s"] = cam.readout_time_s;
    j["readout_axis"] =
        (cam.readout_axis == gpu_apriltags::ReadoutAxis::Columns) ? "columns"
                                                                  : "rows";
  }
  return j;
}

bool CameraModelFromJson(const nlohmann::json& j,
                         gpu_apriltags::CameraModel* out, std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "camera_model must be a JSON object";
    return false;
  }

  gpu_apriltags::CameraModel cam;
  if (!j.contains("width") || !j["width"].is_number_integer() ||
      !j.contains("height") || !j["height"].is_number_integer()) {
    if (error) *error = "camera_model requires integer width and height";
    return false;
  }
  cam.width = j["width"].get<int>();
  cam.height = j["height"].get<int>();
  if (cam.width <= 0 || cam.height <= 0 || cam.width > 16384 ||
      cam.height > 16384) {
    if (error) *error = "camera_model width/height out of valid range";
    return false;
  }

  if (!j.contains("fx") || !IsFiniteNumber(j["fx"], &cam.fx) ||
      !j.contains("fy") || !IsFiniteNumber(j["fy"], &cam.fy) ||
      !j.contains("cx") || !IsFiniteNumber(j["cx"], &cam.cx) ||
      !j.contains("cy") || !IsFiniteNumber(j["cy"], &cam.cy)) {
    if (error) *error = "camera_model requires finite fx, fy, cx, cy";
    return false;
  }
  if (cam.fx <= 0.0 || cam.fy <= 0.0) {
    if (error) *error = "camera_model fx and fy must be positive";
    return false;
  }

  std::string model_str = "pinhole";
  if (j.contains("distortion_model") && j["distortion_model"].is_string()) {
    model_str = j["distortion_model"].get<std::string>();
  } else if (j.contains("model") && j["model"].is_string()) {
    model_str = j["model"].get<std::string>();
  }
  if (!DistortionModelFromString(model_str, &cam.distortion_model)) {
    if (error) *error = "unknown distortion_model: " + model_str;
    return false;
  }

  auto read_opt_double = [&](const char* key, double& dst) -> bool {
    if (!j.contains(key)) return true;
    if (!IsFiniteNumber(j[key], &dst)) {
      if (error) {
        *error = std::string("camera_model.") + key + " must be a finite number";
      }
      return false;
    }
    return true;
  };

  if (cam.distortion_model == gpu_apriltags::DistortionModel::KannalaBrandt) {
    if (j.contains("fisheye_k")) {
      if (!j["fisheye_k"].is_array() || j["fisheye_k"].size() != 4) {
        if (error) *error = "camera_model.fisheye_k must be a 4-element array";
        return false;
      }
      for (size_t i = 0; i < 4; ++i) {
        if (!IsFiniteNumber(j["fisheye_k"][i], &cam.fisheye_k[i])) {
          if (error) *error = "camera_model.fisheye_k contains non-finite value";
          return false;
        }
      }
    } else {
      if (!read_opt_double("k1", cam.fisheye_k[0]) ||
          !read_opt_double("k2", cam.fisheye_k[1]) ||
          !read_opt_double("k3", cam.fisheye_k[2]) ||
          !read_opt_double("k4", cam.fisheye_k[3])) {
        return false;
      }
    }
  } else if (cam.distortion_model ==
             gpu_apriltags::DistortionModel::BrownConrady) {
    if (!read_opt_double("k1", cam.k1) || !read_opt_double("k2", cam.k2) ||
        !read_opt_double("p1", cam.p1) || !read_opt_double("p2", cam.p2) ||
        !read_opt_double("k3", cam.k3) || !read_opt_double("k4", cam.k4) ||
        !read_opt_double("k5", cam.k5) || !read_opt_double("k6", cam.k6)) {
      return false;
    }
  }

  if (!read_opt_double("readout_time_s", cam.readout_time_s)) return false;
  if (cam.readout_time_s < 0.0) {
    if (error) *error = "camera_model.readout_time_s must be non-negative";
    return false;
  }
  if (j.contains("readout_axis") && j["readout_axis"].is_string()) {
    cam.readout_axis = (j["readout_axis"].get<std::string>() == "columns")
                           ? gpu_apriltags::ReadoutAxis::Columns
                           : gpu_apriltags::ReadoutAxis::Rows;
  }

  *out = cam;
  return true;
}

nlohmann::json CameraModeToJson(const CameraMode& mode) {
  return {
      {"width", mode.width},
      {"height", mode.height},
      {"fps", mode.fps},
      {"format", PixelFormatToConfigString(mode.format)},
  };
}

bool CameraModeFromJson(const nlohmann::json& j, CameraMode* out,
                        std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "camera mode must be a JSON object";
    return false;
  }
  CameraMode m = *out;
  if (j.contains("width")) {
    if (!j["width"].is_number_integer() || j["width"].get<int64_t>() <= 0 ||
        j["width"].get<int64_t>() > 16384) {
      if (error) *error = "camera mode width out of range";
      return false;
    }
    m.width = j["width"].get<uint32_t>();
  }
  if (j.contains("height")) {
    if (!j["height"].is_number_integer() || j["height"].get<int64_t>() <= 0 ||
        j["height"].get<int64_t>() > 16384) {
      if (error) *error = "camera mode height out of range";
      return false;
    }
    m.height = j["height"].get<uint32_t>();
  }
  if (j.contains("fps")) {
    if (!IsFiniteNumber(j["fps"], &m.fps) || m.fps <= 0.0 || m.fps > 1000.0) {
      if (error) *error = "camera mode fps must be in (0, 1000]";
      return false;
    }
  }
  if (j.contains("format")) {
    if (!j["format"].is_string() ||
        !PixelFormatFromString(j["format"].get<std::string>(), &m.format)) {
      if (error) *error = "invalid camera mode format";
      return false;
    }
  }
  *out = m;
  return true;
}

nlohmann::json CameraControlsToJson(const CameraControls& controls) {
  return {
      {"exposure_ms", controls.exposure_ms},
      {"gain", controls.gain},
      {"auto_exposure", controls.auto_exposure},
      {"auto_gain", controls.auto_gain},
  };
}

bool CameraControlsFromJson(const nlohmann::json& j, CameraControls* out,
                            std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "controls must be a JSON object";
    return false;
  }
  CameraControls c = *out;
  if (j.contains("exposure_ms")) {
    if (!IsFiniteNumber(j["exposure_ms"], &c.exposure_ms) ||
        c.exposure_ms < 0.0 || c.exposure_ms > 2000.0) {
      if (error) *error = "controls.exposure_ms must be in [0, 2000]";
      return false;
    }
  }
  if (j.contains("gain")) {
    if (!IsFiniteNumber(j["gain"], &c.gain) || c.gain < 0.0 ||
        c.gain > 1000.0) {
      if (error) *error = "controls.gain must be in [0, 1000]";
      return false;
    }
  }
  if (j.contains("auto_exposure")) {
    if (!j["auto_exposure"].is_boolean()) {
      if (error) *error = "controls.auto_exposure must be boolean";
      return false;
    }
    c.auto_exposure = j["auto_exposure"].get<bool>();
  }
  if (j.contains("auto_gain")) {
    if (!j["auto_gain"].is_boolean()) {
      if (error) *error = "controls.auto_gain must be boolean";
      return false;
    }
    c.auto_gain = j["auto_gain"].get<bool>();
  }
  *out = c;
  return true;
}

nlohmann::json CameraExtrinsicsToJson(const CameraExtrinsics& ext) {
  return {
      {"x_m", ext.x_m},
      {"y_m", ext.y_m},
      {"z_m", ext.z_m},
      {"roll_rad", ext.roll_rad},
      {"pitch_rad", ext.pitch_rad},
      {"yaw_rad", ext.yaw_rad},
  };
}

bool CameraExtrinsicsFromJson(const nlohmann::json& j, CameraExtrinsics* out,
                              std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "extrinsics must be a JSON object";
    return false;
  }
  CameraExtrinsics e = *out;
  auto read_d = [&](const char* k, double& v) -> bool {
    if (!j.contains(k)) return true;
    if (!IsFiniteNumber(j[k], &v)) {
      if (error) {
        *error = std::string("extrinsics.") + k + " must be a finite number";
      }
      return false;
    }
    return true;
  };
  if (!read_d("x_m", e.x_m) || !read_d("y_m", e.y_m) || !read_d("z_m", e.z_m) ||
      !read_d("roll_rad", e.roll_rad) || !read_d("pitch_rad", e.pitch_rad) ||
      !read_d("yaw_rad", e.yaw_rad)) {
    return false;
  }
  *out = e;
  return true;
}

nlohmann::json StreamSettings::ToJson() const {
  return {
      {"enabled", enabled},
      {"max_fps", max_fps},
      {"scale", scale},
      {"quality", quality},
  };
}

bool StreamSettingsFromJson(const nlohmann::json& j, StreamSettings* out,
                            std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "stream settings must be a JSON object";
    return false;
  }
  StreamSettings s = *out;
  if (j.contains("enabled")) {
    if (!j["enabled"].is_boolean()) {
      if (error) *error = "stream.enabled must be boolean";
      return false;
    }
    s.enabled = j["enabled"].get<bool>();
  }
  if (j.contains("max_fps")) {
    if (!IsFiniteNumber(j["max_fps"], &s.max_fps) || s.max_fps <= 0.0 ||
        s.max_fps > 240.0) {
      if (error) *error = "stream.max_fps must be in (0, 240]";
      return false;
    }
  }
  if (j.contains("scale")) {
    if (!IsFiniteNumber(j["scale"], &s.scale) || s.scale <= 0.05 ||
        s.scale > 1.0) {
      if (error) *error = "stream.scale must be in (0.05, 1.0]";
      return false;
    }
  }
  if (j.contains("quality")) {
    if (!j["quality"].is_number_integer()) {
      if (error) *error = "stream.quality must be an integer";
      return false;
    }
    const int q = j["quality"].get<int>();
    if (q < 1 || q > 100) {
      if (error) *error = "stream.quality must be in [1, 100]";
      return false;
    }
    s.quality = q;
  }
  *out = s;
  return true;
}

nlohmann::json CalibrationRecord::ToJson() const {
  nlohmann::json j = CameraModelToJson(camera_model);
  j["camera_model"] = CameraModelToJson(camera_model);
  j["reproj_error_px"] = reproj_error_px;
  j["quality_label"] = quality_label;
  j["timestamp_iso"] = timestamp_iso;
  j["sample_count"] = sample_count;
  return j;
}

bool CalibrationRecordFromJson(const nlohmann::json& j, CalibrationRecord* out,
                               std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "calibration record must be a JSON object";
    return false;
  }
  CalibrationRecord rec;
  const nlohmann::json& model_json =
      (j.contains("camera_model") && j["camera_model"].is_object())
          ? j["camera_model"]
          : j;
  if (!CameraModelFromJson(model_json, &rec.camera_model, error)) {
    return false;
  }
  if (j.contains("reproj_error_px")) {
    if (!IsFiniteNumber(j["reproj_error_px"], &rec.reproj_error_px) ||
        rec.reproj_error_px < 0.0) {
      if (error) *error = "calibration.reproj_error_px must be non-negative";
      return false;
    }
  }
  if (j.contains("quality_label") && j["quality_label"].is_string()) {
    rec.quality_label = j["quality_label"].get<std::string>();
    if (rec.quality_label != "Good" && rec.quality_label != "Fair" &&
        rec.quality_label != "Poor" && rec.quality_label != "Uncalibrated") {
      if (error) {
        *error = "calibration.quality_label must be Good, Fair, Poor, or Uncalibrated";
      }
      return false;
    }
  } else {
    rec.quality_label = QualityLabelFromReprojError(rec.reproj_error_px);
  }
  if (j.contains("timestamp_iso")) {
    if (!j["timestamp_iso"].is_string()) {
      if (error) *error = "calibration.timestamp_iso must be a string";
      return false;
    }
    rec.timestamp_iso = j["timestamp_iso"].get<std::string>();
  }
  if (j.contains("sample_count")) {
    if (!j["sample_count"].is_number_unsigned() &&
        !j["sample_count"].is_number_integer()) {
      if (error) *error = "calibration.sample_count must be an integer";
      return false;
    }
    const int64_t sc = j["sample_count"].get<int64_t>();
    if (sc < 0) {
      if (error) *error = "calibration.sample_count must be non-negative";
      return false;
    }
    rec.sample_count = static_cast<uint32_t>(sc);
  }
  *out = rec;
  return true;
}

std::string CameraConfigEntry::ResolutionKey(uint32_t width, uint32_t height) {
  return std::to_string(width) + "x" + std::to_string(height);
}

const CalibrationRecord* CameraConfigEntry::FindCalibration(
    uint32_t width, uint32_t height) const noexcept {
  const auto it = calibrations.find(ResolutionKey(width, height));
  if (it == calibrations.end()) return nullptr;
  return &it->second;
}

nlohmann::json CameraConfigEntry::ToJson() const {
  nlohmann::json cals = nlohmann::json::object();
  for (const auto& [res_key, rec] : calibrations) {
    cals[res_key] = rec.ToJson();
  }
  return {
      {"stable_key", stable_key},
      {"name", name},
      {"usb_port", usb_port},
      {"enabled", enabled},
      {"requested_mode", CameraModeToJson(requested_mode)},
      {"controls", CameraControlsToJson(controls)},
      {"detector", detector.ToJson()},
      {"stream", stream.ToJson()},
      {"extrinsics", CameraExtrinsicsToJson(extrinsics)},
      {"calibrations", std::move(cals)},
  };
}

bool CameraConfigEntryFromJson(const nlohmann::json& j, CameraConfigEntry* out,
                               std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "camera config entry must be a JSON object";
    return false;
  }
  CameraConfigEntry e;
  if (j.contains("stable_key")) {
    if (!j["stable_key"].is_string()) {
      if (error) *error = "camera.stable_key must be a string";
      return false;
    }
    e.stable_key = j["stable_key"].get<std::string>();
  }
  if (j.contains("name")) {
    if (!j["name"].is_string() || j["name"].get<std::string>().empty()) {
      if (error) *error = "camera.name must be a non-empty string";
      return false;
    }
    e.name = j["name"].get<std::string>();
  }
  if (j.contains("usb_port")) {
    if (!j["usb_port"].is_string()) {
      if (error) *error = "camera.usb_port must be a string";
      return false;
    }
    e.usb_port = j["usb_port"].get<std::string>();
  }
  if (j.contains("enabled")) {
    if (!j["enabled"].is_boolean()) {
      if (error) *error = "camera.enabled must be boolean";
      return false;
    }
    e.enabled = j["enabled"].get<bool>();
  }
  if (j.contains("requested_mode")) {
    if (!CameraModeFromJson(j["requested_mode"], &e.requested_mode, error)) {
      return false;
    }
  }
  if (j.contains("controls")) {
    if (!CameraControlsFromJson(j["controls"], &e.controls, error)) {
      return false;
    }
  }
  if (j.contains("detector")) {
    if (!j["detector"].is_object()) {
      if (error) *error = "camera.detector must be a JSON object";
      return false;
    }
    try {
      e.detector.ApplyJsonPatch(j["detector"]);
    } catch (const std::exception& ex) {
      if (error) *error = std::string("invalid camera.detector: ") + ex.what();
      return false;
    }
  }
  if (j.contains("stream")) {
    if (!StreamSettingsFromJson(j["stream"], &e.stream, error)) {
      return false;
    }
  }
  if (j.contains("extrinsics")) {
    if (!CameraExtrinsicsFromJson(j["extrinsics"], &e.extrinsics, error)) {
      return false;
    }
  }
  if (j.contains("calibrations")) {
    if (!j["calibrations"].is_object()) {
      if (error) *error = "camera.calibrations must be a JSON object";
      return false;
    }
    for (auto it = j["calibrations"].begin(); it != j["calibrations"].end();
         ++it) {
      CalibrationRecord rec;
      std::string cal_err;
      if (!CalibrationRecordFromJson(it.value(), &rec, &cal_err)) {
        if (error) {
          *error = "camera.calibrations[" + it.key() + "]: " + cal_err;
        }
        return false;
      }
      const std::string expected_key = CameraConfigEntry::ResolutionKey(
          static_cast<uint32_t>(rec.camera_model.width),
          static_cast<uint32_t>(rec.camera_model.height));
      if (it.key() != expected_key) {
        if (error) {
          *error = "calibration key '" + it.key() +
                   "' does not match camera_model resolution '" + expected_key +
                   "'";
        }
        return false;
      }
      e.calibrations[it.key()] = std::move(rec);
    }
  }
  *out = std::move(e);
  return true;
}

nlohmann::json Nt4Settings::ToJson() const {
  return {
      {"enabled", enabled},
      {"server_host", server_host},
      {"server_port", server_port},
      {"team_number", team_number},
      {"client_name", client_name},
      {"table_prefix", table_prefix},
      {"reconnect_interval_ms", reconnect_interval_ms},
      {"rtt_sync_interval_ms", rtt_sync_interval_ms},
      {"publish_detections_json", publish_detections_json},
  };
}

bool Nt4SettingsFromJson(const nlohmann::json& j, Nt4Settings* out,
                         std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "nt4 must be a JSON object";
    return false;
  }
  Nt4Settings n = *out;
  if (j.contains("enabled")) {
    if (!j["enabled"].is_boolean()) {
      if (error) *error = "nt4.enabled must be boolean";
      return false;
    }
    n.enabled = j["enabled"].get<bool>();
  }
  if (j.contains("server_host")) {
    if (!j["server_host"].is_string()) {
      if (error) *error = "nt4.server_host must be a string";
      return false;
    }
    n.server_host = j["server_host"].get<std::string>();
  }
  if (j.contains("server_port")) {
    if (!j["server_port"].is_number_integer()) {
      if (error) *error = "nt4.server_port must be an integer";
      return false;
    }
    const int64_t p = j["server_port"].get<int64_t>();
    if (p < 1 || p > 65535) {
      if (error) *error = "nt4.server_port must be in [1, 65535]";
      return false;
    }
    n.server_port = static_cast<uint16_t>(p);
  }
  if (j.contains("team_number")) {
    if (!j["team_number"].is_number_integer()) {
      if (error) *error = "nt4.team_number must be an integer";
      return false;
    }
    const int64_t t = j["team_number"].get<int64_t>();
    if (t < 0 || t > 99999) {
      if (error) *error = "nt4.team_number must be in [0, 99999]";
      return false;
    }
    n.team_number = static_cast<int>(t);
  }
  if (j.contains("client_name")) {
    if (!j["client_name"].is_string()) {
      if (error) *error = "nt4.client_name must be a string";
      return false;
    }
    n.client_name = j["client_name"].get<std::string>();
  }
  if (j.contains("table_prefix")) {
    if (!j["table_prefix"].is_string()) {
      if (error) *error = "nt4.table_prefix must be a string";
      return false;
    }
    n.table_prefix = j["table_prefix"].get<std::string>();
  }
  if (j.contains("reconnect_interval_ms")) {
    if (!j["reconnect_interval_ms"].is_number_integer() ||
        j["reconnect_interval_ms"].get<int>() < 50) {
      if (error) *error = "nt4.reconnect_interval_ms must be >= 50";
      return false;
    }
    n.reconnect_interval_ms = j["reconnect_interval_ms"].get<int>();
  }
  if (j.contains("rtt_sync_interval_ms")) {
    if (!j["rtt_sync_interval_ms"].is_number_integer() ||
        j["rtt_sync_interval_ms"].get<int>() < 100) {
      if (error) *error = "nt4.rtt_sync_interval_ms must be >= 100";
      return false;
    }
    n.rtt_sync_interval_ms = j["rtt_sync_interval_ms"].get<int>();
  }
  if (j.contains("publish_detections_json")) {
    if (!j["publish_detections_json"].is_boolean()) {
      if (error) *error = "nt4.publish_detections_json must be boolean";
      return false;
    }
    n.publish_detections_json = j["publish_detections_json"].get<bool>();
  }
  *out = std::move(n);
  return true;
}

nlohmann::json ExportJson(const VisionConfig& config) {
  nlohmann::json cams = nlohmann::json::object();
  for (const auto& [key, entry] : config.cameras) {
    nlohmann::json ej = entry.ToJson();
    if (entry.stable_key.empty()) {
      ej["stable_key"] = key;
    }
    cams[key] = std::move(ej);
  }
  return {
      {"schema_version", config.schema_version},
      {"match_lock", config.match_lock},
      {"disagreement_threshold_m", config.disagreement_threshold_m},
      {"disagreement_threshold_deg", config.disagreement_threshold_deg},
      {"field_layout_path", config.field_layout_path},
      {"nt4", config.nt4.ToJson()},
      {"cameras", std::move(cams)},
  };
}

std::string ExportJsonString(const VisionConfig& config, int indent) {
  return ExportJson(config).dump(indent);
}

bool ImportJson(const nlohmann::json& j, VisionConfig* out,
                std::string* error) {
  if (!out) return false;
  if (!j.is_object()) {
    if (error) *error = "config root must be a JSON object";
    return false;
  }

  VisionConfig cfg;
  if (j.contains("schema_version")) {
    if (!j["schema_version"].is_number_integer() ||
        j["schema_version"].get<int64_t>() < 1 ||
        j["schema_version"].get<int64_t>() >
            static_cast<int64_t>(kConfigSchemaVersion)) {
      if (error) *error = "unsupported config schema_version";
      return false;
    }
    cfg.schema_version = j["schema_version"].get<uint32_t>();
  }
  if (j.contains("match_lock")) {
    if (!j["match_lock"].is_boolean()) {
      if (error) *error = "match_lock must be boolean";
      return false;
    }
    cfg.match_lock = j["match_lock"].get<bool>();
  }
  if (j.contains("disagreement_threshold_m")) {
    if (!IsFiniteNumber(j["disagreement_threshold_m"],
                        &cfg.disagreement_threshold_m) ||
        cfg.disagreement_threshold_m <= 0.0 ||
        cfg.disagreement_threshold_m > 20.0) {
      if (error) *error = "disagreement_threshold_m must be in (0, 20]";
      return false;
    }
  }
  if (j.contains("disagreement_threshold_deg")) {
    if (!IsFiniteNumber(j["disagreement_threshold_deg"],
                        &cfg.disagreement_threshold_deg) ||
        cfg.disagreement_threshold_deg <= 0.0 ||
        cfg.disagreement_threshold_deg > 180.0) {
      if (error) *error = "disagreement_threshold_deg must be in (0, 180]";
      return false;
    }
  }
  if (j.contains("field_layout_path")) {
    if (!j["field_layout_path"].is_string()) {
      if (error) *error = "field_layout_path must be a string";
      return false;
    }
    cfg.field_layout_path = j["field_layout_path"].get<std::string>();
  }
  if (j.contains("nt4")) {
    if (!Nt4SettingsFromJson(j["nt4"], &cfg.nt4, error)) {
      return false;
    }
  }
  if (j.contains("cameras")) {
    if (!j["cameras"].is_object()) {
      if (error) {
        *error =
            "cameras must be a JSON object keyed by stable_key (never an array/index)";
      }
      return false;
    }
    for (auto it = j["cameras"].begin(); it != j["cameras"].end(); ++it) {
      if (it.key().empty()) {
        if (error) *error = "cameras contains an empty stable_key";
        return false;
      }
      CameraConfigEntry entry;
      std::string cam_err;
      if (!CameraConfigEntryFromJson(it.value(), &entry, &cam_err)) {
        if (error) *error = "cameras[" + it.key() + "]: " + cam_err;
        return false;
      }
      if (entry.stable_key.empty()) {
        entry.stable_key = it.key();
      } else if (entry.stable_key != it.key()) {
        if (error) {
          *error = "cameras[" + it.key() + "].stable_key ('" +
                   entry.stable_key + "') must match map key";
        }
        return false;
      }
      cfg.cameras[it.key()] = std::move(entry);
    }
  }

  *out = std::move(cfg);
  return true;
}

bool ImportJsonString(std::string_view json_text, VisionConfig* out,
                      std::string* error) {
  nlohmann::json parsed;
  try {
    parsed = nlohmann::json::parse(json_text.begin(), json_text.end());
  } catch (const std::exception& e) {
    if (error) *error = std::string("JSON parse error: ") + e.what();
    return false;
  }
  return ImportJson(parsed, out, error);
}

bool SaveToFile(const std::filesystem::path& path, const VisionConfig& config,
                std::string* error) {
  if (path.empty()) {
    if (error) *error = "config file path is empty";
    return false;
  }
  std::error_code ec;
  if (path.has_parent_path()) {
    std::filesystem::create_directories(path.parent_path(), ec);
    if (ec) {
      if (error) {
        *error = "failed to create parent directory: " + ec.message();
      }
      return false;
    }
  }

  const std::string payload = ExportJsonString(config, 2) + "\n";
  const std::filesystem::path tmp_path =
      path.string() + ".tmp." + std::to_string(::getpid());

  const int fd =
      ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
  if (fd < 0) {
    if (error) {
      *error = "failed to open temp config file '" + tmp_path.string() +
               "': " + std::strerror(errno);
    }
    return false;
  }

  const bool wrote = WriteAllFd(fd, payload.data(), payload.size());
  const bool synced = wrote && (::fsync(fd) == 0);
  const int saved_errno = errno;
  ::close(fd);

  if (!wrote || !synced) {
    std::filesystem::remove(tmp_path, ec);
    if (error) {
      *error = "failed to write/fsync temp config file: " +
               std::string(std::strerror(saved_errno));
    }
    return false;
  }

  if (::rename(tmp_path.c_str(), path.c_str()) != 0) {
    const int ren_errno = errno;
    std::filesystem::remove(tmp_path, ec);
    if (error) {
      *error = "atomic rename failed: " + std::string(std::strerror(ren_errno));
    }
    return false;
  }
  return true;
}

bool LoadFromFile(const std::filesystem::path& path, VisionConfig* out,
                  std::string* error) {
  if (!out) return false;
  std::ifstream in(path);
  if (!in.is_open()) {
    if (error) *error = "failed to open config file: " + path.string();
    return false;
  }
  std::ostringstream ss;
  ss << in.rdbuf();
  return ImportJsonString(ss.str(), out, error);
}

uint64_t ConfigContentHash(const VisionConfig& config) {
  // nlohmann::json uses std::map internally so dump() is canonical & sorted.
  const std::string canonical = ExportJson(config).dump();
  return Fnv1a64(canonical);
}

bool IsConfigDirty(const VisionConfig& current, uint64_t saved_hash) {
  return ConfigContentHash(current) != saved_hash;
}

std::filesystem::path DefaultConfigPath() {
  const char* env_override = std::getenv("VISION_CONFIG_PATH");
  if (env_override && env_override[0] != '\0') {
    return std::filesystem::path(env_override);
  }
  const char* home = std::getenv("HOME");
  std::filesystem::path base =
      (home && home[0] != '\0') ? std::filesystem::path(home)
                                : std::filesystem::temp_directory_path();
#if defined(__APPLE__)
  return base / "Library" / "Application Support" / "frc-vision" /
         "config.json";
#else
  return base / ".config" / "frc-vision" / "config.json";
#endif
}

}  // namespace vision
