#include "core/capture/camera_factory.hpp"
#include "core/time.hpp"

#if defined(__linux__)
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <time.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <set>
#include <thread>
#include <tuple>
#include <vector>

extern "C" {
#include "common/image_u8.h"
#include "common/pjpeg.h"
}

namespace vision {
namespace {

// V4L2 mode ranking, mmap buffer pool, and poll/timestamp timing constants.
constexpr double kFpsTenthsScale = 10.0;
constexpr double kFormatPenaltySecondary = 0.1;
constexpr double kFormatPenaltyTertiary = 0.2;
constexpr double kInitialBestScore = 1e18;
constexpr double kModeScoreDimWeight = 100.0;
constexpr double kModeScoreFpsWeight = 10.0;
constexpr uint32_t kV4l2MmapBufferCount = 4;
constexpr int kV4l2PollTimeoutMs = 200;

int Xioctl(int fd, unsigned long request, void* arg) {
  int r;
  do {
    r = ioctl(fd, request, arg);
  } while (r == -1 && errno == EINTR);
  return r;
}

int64_t ClockMonotonicNs() noexcept {
  timespec ts{};
  if (::clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
    return static_cast<int64_t>(ts.tv_sec) * kNsPerS +
           static_cast<int64_t>(ts.tv_nsec);
  }
  return steady_now_ns();
}

std::vector<CameraMode> QueryV4L2Modes(int fd) {
  std::vector<CameraMode> modes;
  std::set<std::tuple<uint32_t, uint32_t, int>> seen;
  for (uint32_t fourcc :
       {V4L2_PIX_FMT_GREY, V4L2_PIX_FMT_YUYV, V4L2_PIX_FMT_MJPEG}) {
    v4l2_frmsizeenum sz{};
    sz.pixel_format = fourcc;
    for (; Xioctl(fd, VIDIOC_ENUM_FRAMESIZES, &sz) == 0; ++sz.index) {
      if (sz.type != V4L2_FRMSIZE_TYPE_DISCRETE) break;
      const uint32_t w = sz.discrete.width;
      const uint32_t h = sz.discrete.height;
      v4l2_frmivalenum iv{};
      iv.pixel_format = fourcc;
      iv.width = w;
      iv.height = h;
      for (; Xioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, &iv) == 0; ++iv.index) {
        if (iv.type != V4L2_FRMIVAL_TYPE_DISCRETE ||
            iv.discrete.numerator == 0) {
          break;
        }
        const double fps = static_cast<double>(iv.discrete.denominator) /
                           static_cast<double>(iv.discrete.numerator);
        const int key_fps = static_cast<int>(std::lround(fps * kFpsTenthsScale));
        if (seen.insert({w, h, key_fps}).second) {
          const PixelFormat pf =
              (fourcc == V4L2_PIX_FMT_YUYV) ? PixelFormat::kYuyv
                                            : PixelFormat::kGray8;
          modes.push_back(CameraMode{
              w, h, std::round(fps * kFpsTenthsScale) / kFpsTenthsScale, pf});
        }
      }
    }
  }
  std::sort(modes.begin(), modes.end(),
            [](const CameraMode& a, const CameraMode& b) {
              if (a.width != b.width) return a.width > b.width;
              if (a.height != b.height) return a.height > b.height;
              return a.fps > b.fps;
            });
  return modes;
}

uint32_t EffectiveV4L2Caps(const v4l2_capability& cap) noexcept {
  return (cap.capabilities & V4L2_CAP_DEVICE_CAPS) ? cap.device_caps
                                                    : cap.capabilities;
}

std::string ResolveV4L2DevicePath(const CameraSourceConfig& cfg) {
  const std::string primary =
      cfg.device_path.empty() ? "/dev/video0" : cfg.device_path;
  const std::string wanted_bus =
      !cfg.usb_port.empty() ? cfg.usb_port : cfg.stable_key;
  const bool require_bus_match =
      !wanted_bus.empty() &&
      (!cfg.usb_port.empty() || wanted_bus.rfind("/dev/", 0) != 0);
  auto matches_capture = [&](const std::string& p,
                             std::string* bus_out = nullptr) -> bool {
    const int fd = ::open(p.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return false;
    v4l2_capability cap{};
    const bool ok = (Xioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) &&
                    ((EffectiveV4L2Caps(cap) & V4L2_CAP_VIDEO_CAPTURE) != 0) &&
                    ((EffectiveV4L2Caps(cap) & V4L2_CAP_STREAMING) != 0);
    if (ok && bus_out) {
      *bus_out = reinterpret_cast<const char*>(cap.bus_info);
    }
    ::close(fd);
    return ok;
  };

  std::string primary_bus;
  if (matches_capture(primary, &primary_bus)) {
    if (!require_bus_match || primary_bus == wanted_bus) {
      return primary;
    }
  }

  // Reopen fallback: resolve stable bus_info / stable_key across /dev/video*.
  if (!wanted_bus.empty()) {
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator("/dev", ec)) {
      const auto name = entry.path().filename().string();
      if (name.rfind("video", 0) != 0) continue;
      std::string bus;
      if (matches_capture(entry.path().string(), &bus) &&
          bus == wanted_bus) {
        return entry.path().string();
      }
    }
    // Fail closed when a specific physical USB bus_info was requested and is
    // no longer present; never fall back to opening a different camera at
    // `primary` (e.g. /dev/video0 after USB re-enumeration).
    if (require_bus_match) {
      return "";
    }
  }
  return primary;
}

constexpr size_t kUsbHexIdDigits = 4u;

std::string ReadSysfsUsbVidPid(std::string_view dev_node_name) {
  auto read_hex4 = [](const std::filesystem::path& p) -> std::string {
    std::ifstream in(p);
    std::string raw;
    if (!in.is_open() || !(in >> raw)) return "";
    if (raw.size() != kUsbHexIdDigits) return "";
    for (char& ch : raw) {
      if (ch >= 'A' && ch <= 'F') ch = static_cast<char>(ch - 'A' + 'a');
      const bool ok =
          (ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f');
      if (!ok) return "";
    }
    if (raw == "0000") return "";
    return raw;
  };
  const auto base =
      std::filesystem::path("/sys/class/video4linux") / std::string(dev_node_name) /
      "device";
  for (const auto& candidate : {base / "..", base / "../.." }) {
    const std::string vid = read_hex4(candidate / "idVendor");
    const std::string pid = read_hex4(candidate / "idProduct");
    if (!vid.empty() && !pid.empty()) {
      return "usb:" + vid + ":" + pid;
    }
  }
  return "";
}

std::vector<uint32_t> RankV4L2Fourccs(int fd, const CameraMode& req_mode) {
  struct Cand {
    uint32_t fourcc;
    double score;
  };
  const std::array<uint32_t, 3> candidates = {
      V4L2_PIX_FMT_GREY, V4L2_PIX_FMT_MJPEG, V4L2_PIX_FMT_YUYV};
  std::vector<Cand> ranked;

  for (uint32_t fourcc : candidates) {
    double fmt_penalty = 0.0;
    if (req_mode.format == PixelFormat::kYuyv) {
      fmt_penalty = (fourcc == V4L2_PIX_FMT_YUYV)
                        ? 0.0
                        : (fourcc == V4L2_PIX_FMT_GREY ? kFormatPenaltySecondary
                                                       : kFormatPenaltyTertiary);
    } else {
      fmt_penalty = (fourcc == V4L2_PIX_FMT_GREY)
                        ? 0.0
                        : (fourcc == V4L2_PIX_FMT_MJPEG
                               ? kFormatPenaltySecondary
                               : kFormatPenaltyTertiary);
    }

    double best_score = kInitialBestScore;
    bool found_enum = false;
    v4l2_frmsizeenum sz{};
    sz.pixel_format = fourcc;
    for (; Xioctl(fd, VIDIOC_ENUM_FRAMESIZES, &sz) == 0; ++sz.index) {
      if (sz.type != V4L2_FRMSIZE_TYPE_DISCRETE) break;
      found_enum = true;
      const double w = static_cast<double>(sz.discrete.width);
      const double h = static_cast<double>(sz.discrete.height);
      const double res_err =
          std::abs(w - req_mode.width) + std::abs(h - req_mode.height);

      double max_fps = 0.0;
      double best_fps_err = 0.0;
      bool has_iv = false;
      v4l2_frmivalenum iv{};
      iv.pixel_format = fourcc;
      iv.width = sz.discrete.width;
      iv.height = sz.discrete.height;
      for (; Xioctl(fd, VIDIOC_ENUM_FRAMEINTERVALS, &iv) == 0; ++iv.index) {
        if (iv.type != V4L2_FRMIVAL_TYPE_DISCRETE ||
            iv.discrete.numerator == 0) {
          break;
        }
        has_iv = true;
        const double fps = static_cast<double>(iv.discrete.denominator) /
                           static_cast<double>(iv.discrete.numerator);
        max_fps = std::max(max_fps, fps);
      }
      if (has_iv) {
        best_fps_err = std::max(0.0, req_mode.fps - max_fps);
      }
      const double score = res_err * kModeScoreDimWeight +
                           best_fps_err * kModeScoreFpsWeight + fmt_penalty;
      best_score = std::min(best_score, score);
    }

    if (found_enum) {
      ranked.push_back(Cand{fourcc, best_score});
    } else {
      // Fallback for drivers without discrete frame enumeration: probe TRY_FMT.
      v4l2_format try_fmt{};
      try_fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      try_fmt.fmt.pix.width = req_mode.width;
      try_fmt.fmt.pix.height = req_mode.height;
      try_fmt.fmt.pix.pixelformat = fourcc;
      try_fmt.fmt.pix.field = V4L2_FIELD_NONE;
      if (Xioctl(fd, VIDIOC_TRY_FMT, &try_fmt) == 0 &&
          try_fmt.fmt.pix.pixelformat == fourcc) {
        const double res_err =
            std::abs(static_cast<double>(try_fmt.fmt.pix.width) - req_mode.width) +
            std::abs(static_cast<double>(try_fmt.fmt.pix.height) - req_mode.height);
        ranked.push_back(
            Cand{fourcc, res_err * kModeScoreDimWeight + fmt_penalty});
      }
    }
  }

  std::sort(ranked.begin(), ranked.end(),
            [](const Cand& a, const Cand& b) { return a.score < b.score; });

  std::vector<uint32_t> order;
  order.reserve(ranked.size() + 3);
  for (const auto& c : ranked) order.push_back(c.fourcc);
  for (uint32_t fallback :
       {V4L2_PIX_FMT_GREY, V4L2_PIX_FMT_MJPEG, V4L2_PIX_FMT_YUYV}) {
    if (std::find(order.begin(), order.end(), fallback) == order.end()) {
      order.push_back(fallback);
    }
  }
  return order;
}

class V4L2CameraSource final : public CameraSource {
 public:
  explicit V4L2CameraSource(CameraSourceConfig config)
      : config_(std::move(config)),
        requested_mode_{config_.width, config_.height, config_.fps,
                        config_.format},
        negotiated_mode_{requested_mode_},
        requested_controls_(config_.controls),
        actual_controls_(config_.controls) {}

  ~V4L2CameraSource() override { Stop(); }

  uint32_t camera_id() const override { return config_.camera_id; }
  std::string device_id() const override { return config_.device_path; }
  std::string name() const override { return config_.name; }
  std::string stable_key() const override {
    return config_.stable_key.empty() ? config_.device_path : config_.stable_key;
  }
  std::string usb_port() const override { return config_.usb_port; }

  std::vector<CameraMode> SupportedModes() const override {
    {
      std::lock_guard lock(mutex_);
      if (!cached_supported_modes_.empty()) {
        return cached_supported_modes_;
      }
    }
    const std::string path = ResolveV4L2DevicePath(config_);
    if (path.empty()) return {NegotiatedMode()};
    const int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) return {NegotiatedMode()};
    auto modes = QueryV4L2Modes(fd);
    ::close(fd);
    if (modes.empty()) modes.push_back(NegotiatedMode());
    return modes;
  }
  CameraMode CurrentMode() const override { return NegotiatedMode(); }
  CameraMode RequestedMode() const override {
    std::lock_guard lock(mutex_);
    return requested_mode_;
  }
  CameraMode NegotiatedMode() const override {
    std::lock_guard lock(mutex_);
    return negotiated_mode_;
  }
  bool SetMode(const CameraMode& mode) override {
    std::lock_guard life_lock(lifecycle_mu_);
    bool was_running = false;
    {
      std::lock_guard lock(mutex_);
      requested_mode_ = mode;
      negotiated_mode_ = mode;
      was_running = running_.load(std::memory_order_acquire);
    }
    if (was_running) {
      running_.store(false, std::memory_order_release);
      if (thread_.joinable()) thread_.join();
      running_.store(true, std::memory_order_release);
      thread_ = std::thread([this]() { RunLoop(); });
    }
    return true;
  }
  CameraControls GetControls() const override {
    std::lock_guard lock(mutex_);
    return requested_controls_;
  }
  bool SetControls(const CameraControls& controls) override {
    if (!std::isfinite(controls.exposure_ms) || !std::isfinite(controls.gain)) {
      return false;
    }
    {
      std::lock_guard lock(mutex_);
      requested_controls_ = controls;
    }
    std::lock_guard fd_lock(fd_mu_);
    const int open_fd = active_fd_.load(std::memory_order_acquire);
    if (open_fd >= 0) {
      return ApplyAndReadControls(open_fd, controls);
    }
    return true;
  }
  ControlCapabilities GetControlCapabilities() const override {
    std::lock_guard lock(mutex_);
    return capabilities_;
  }
  ControlReadback GetActualControls() const override {
    std::lock_guard lock(mutex_);
    ControlReadback rb;
    rb.requested = requested_controls_;
    rb.actual = actual_controls_;
    rb.actual.blur_capped_ae = requested_controls_.blur_capped_ae;
    rb.actual.max_auto_exposure_ms = requested_controls_.max_auto_exposure_ms;
    if (!requested_controls_.auto_exposure) {
      if (!capabilities_.manual_exposure_supported || exp_apply_failed_) {
        rb.exposure_mismatch = true;
      } else {
        const double tol =
            ExposureReadbackToleranceMs(requested_controls_.exposure_ms);
        rb.exposure_mismatch =
            actual_controls_.auto_exposure ||
            std::abs(actual_controls_.exposure_ms -
                     requested_controls_.exposure_ms) > tol;
      }
    } else if (exp_apply_failed_) {
      rb.exposure_mismatch = true;
    }
    if (!requested_controls_.auto_gain) {
      if (!capabilities_.manual_gain_supported || gain_apply_failed_) {
        rb.gain_mismatch = true;
      } else {
        rb.gain_mismatch =
            actual_controls_.auto_gain ||
            std::abs(actual_controls_.gain - requested_controls_.gain) >
                kGainReadbackAbsTol;
      }
    } else if (gain_apply_failed_) {
      rb.gain_mismatch = true;
    }
    if (rb.exposure_mismatch) {
      rb.warning = "V4L2 exposure readback differs from requested value.";
    } else if (rb.gain_mismatch) {
      rb.warning = "V4L2 gain readback differs from requested value.";
    }
    return rb;
  }
  void SetFrameCallback(FrameCallback callback) override {
    std::lock_guard lock(mutex_);
    frame_cb_ = std::move(callback);
  }
  void SetConnectionCallback(ConnectionCallback callback) override {
    std::lock_guard lock(mutex_);
    conn_cb_ = std::move(callback);
  }

  bool Start() override {
    std::lock_guard lock(lifecycle_mu_);
    if (running_.load(std::memory_order_acquire)) return true;
    if (thread_.joinable()) thread_.join();
    running_.store(true, std::memory_order_release);
    thread_ = std::thread([this]() { RunLoop(); });
    return true;
  }

  void Stop() override {
    std::lock_guard lock(lifecycle_mu_);
    running_.store(false, std::memory_order_release);
    if (thread_.joinable()) thread_.join();
  }

  bool IsRunning() const override {
    return running_.load(std::memory_order_acquire);
  }
  bool IsConnected() const override {
    return connected_.load(std::memory_order_acquire);
  }
  uint64_t dropped_frames() const override {
    return dropped_.load(std::memory_order_relaxed);
  }
  CameraFault fault() const override {
    std::lock_guard lock(mutex_);
    return fault_;
  }
  std::string fault_message() const override {
    std::lock_guard lock(mutex_);
    return fault_message_;
  }

 private:
  struct MmapBuffer {
    void* start{nullptr};
    size_t length{0};
  };

  void SetFault(CameraFault f, std::string msg) {
    std::lock_guard lock(mutex_);
    fault_ = f;
    fault_message_ = std::move(msg);
  }

  void NotifyConn(ConnectionState st, const std::string& msg) {
    ConnectionCallback cb;
    {
      std::lock_guard lock(mutex_);
      cb = conn_cb_;
    }
    if (cb) cb(st, msg);
  }

  void ProbeCapabilities(int fd) {
    ControlCapabilities caps;
    caps.manual_exposure_supported = false;
    caps.manual_gain_supported = false;

    v4l2_queryctrl q{};
    q.id = V4L2_CID_EXPOSURE_ABSOLUTE;
    if (Xioctl(fd, VIDIOC_QUERYCTRL, &q) == 0 &&
        !(q.flags & V4L2_CTRL_FLAG_DISABLED)) {
      caps.manual_exposure_supported = true;
      caps.min_exposure_ms =
          static_cast<double>(q.minimum) / kUvcExposureUnitsPerMs;
      caps.max_exposure_ms =
          static_cast<double>(q.maximum) / kUvcExposureUnitsPerMs;
    }

    q = {};
    q.id = V4L2_CID_GAIN;
    if (Xioctl(fd, VIDIOC_QUERYCTRL, &q) == 0 &&
        !(q.flags & V4L2_CTRL_FLAG_DISABLED)) {
      caps.manual_gain_supported = true;
      caps.min_gain = static_cast<double>(q.minimum);
      caps.max_gain = static_cast<double>(q.maximum);
    }

    std::lock_guard lock(mutex_);
    capabilities_ = caps;
  }

  bool ApplyAndReadControls(int fd, const CameraControls& req) {
    ControlCapabilities caps;
    {
      std::lock_guard lock(mutex_);
      caps = capabilities_;
    }

    bool exp_ok = true;
    bool gain_ok = true;

    // 1. Exposure mode + absolute exposure (100 us units)
    v4l2_control ae{};
    ae.id = V4L2_CID_EXPOSURE_AUTO;
    ae.value = req.auto_exposure ? V4L2_EXPOSURE_APERTURE_PRIORITY
                                 : V4L2_EXPOSURE_MANUAL;
    bool ae_set = (Xioctl(fd, VIDIOC_S_CTRL, &ae) == 0);
    if (!ae_set && req.auto_exposure) {
      ae.value = V4L2_EXPOSURE_AUTO;
      ae_set = (Xioctl(fd, VIDIOC_S_CTRL, &ae) == 0);
    }
    if (!req.auto_exposure) {
      if (!caps.manual_exposure_supported || !std::isfinite(req.exposure_ms)) {
        exp_ok = false;
      } else {
        v4l2_queryctrl q{};
        q.id = V4L2_CID_EXPOSURE_ABSOLUTE;
        if (Xioctl(fd, VIDIOC_QUERYCTRL, &q) == 0 &&
            !(q.flags & V4L2_CTRL_FLAG_DISABLED)) {
          const double scaled_exp = std::clamp(
              req.exposure_ms * kUvcExposureUnitsPerMs,
              static_cast<double>(q.minimum), static_cast<double>(q.maximum));
          v4l2_control exp{};
          exp.id = V4L2_CID_EXPOSURE_ABSOLUTE;
          exp.value = static_cast<int32_t>(
              std::clamp<long>(std::lround(scaled_exp), q.minimum, q.maximum));
          exp_ok = (Xioctl(fd, VIDIOC_S_CTRL, &exp) == 0);
        } else {
          exp_ok = false;
        }
      }
    } else if (caps.manual_exposure_supported && !ae_set) {
      exp_ok = false;
    }

    // 2. Auto gain + manual gain
    v4l2_control ag{};
    ag.id = V4L2_CID_AUTOGAIN;
    ag.value = req.auto_gain ? 1 : 0;
    const bool ag_set = (Xioctl(fd, VIDIOC_S_CTRL, &ag) == 0);
    if (!req.auto_gain) {
      if (!caps.manual_gain_supported || !std::isfinite(req.gain)) {
        gain_ok = false;
      } else {
        v4l2_queryctrl q{};
        q.id = V4L2_CID_GAIN;
        if (Xioctl(fd, VIDIOC_QUERYCTRL, &q) == 0 &&
            !(q.flags & V4L2_CTRL_FLAG_DISABLED)) {
          const double clamped_gain = std::clamp(
              req.gain, static_cast<double>(q.minimum),
              static_cast<double>(q.maximum));
          v4l2_control g{};
          g.id = V4L2_CID_GAIN;
          g.value = static_cast<int32_t>(std::clamp<long>(
              std::lround(clamped_gain), q.minimum, q.maximum));
          gain_ok = (Xioctl(fd, VIDIOC_S_CTRL, &g) == 0);
        } else {
          gain_ok = false;
        }
      }
    } else if (caps.manual_gain_supported && !ag_set) {
      gain_ok = false;
    }

    // Readback actual driver values; fail closed on G_CTRL errors rather than
    // masking failed transfers with requested values.
    CameraControls actual = req;
    bool exp_rb_ok = true;
    bool gain_rb_ok = true;
    v4l2_control rb{};
    rb.id = V4L2_CID_EXPOSURE_AUTO;
    if (Xioctl(fd, VIDIOC_G_CTRL, &rb) == 0) {
      actual.auto_exposure = (rb.value != V4L2_EXPOSURE_MANUAL &&
                              rb.value != V4L2_EXPOSURE_SHUTTER_PRIORITY);
    } else if (caps.manual_exposure_supported) {
      exp_rb_ok = false;
    }
    rb = {};
    rb.id = V4L2_CID_EXPOSURE_ABSOLUTE;
    if (Xioctl(fd, VIDIOC_G_CTRL, &rb) == 0) {
      actual.exposure_ms =
          static_cast<double>(rb.value) / kUvcExposureUnitsPerMs;
    } else if (!req.auto_exposure && caps.manual_exposure_supported) {
      exp_rb_ok = false;
    }
    rb = {};
    rb.id = V4L2_CID_AUTOGAIN;
    if (Xioctl(fd, VIDIOC_G_CTRL, &rb) == 0) {
      actual.auto_gain = (rb.value != 0);
    } else if (caps.manual_gain_supported) {
      gain_rb_ok = false;
    }
    rb = {};
    rb.id = V4L2_CID_GAIN;
    if (Xioctl(fd, VIDIOC_G_CTRL, &rb) == 0) {
      actual.gain = static_cast<double>(rb.value);
    } else if (!req.auto_gain && caps.manual_gain_supported) {
      gain_rb_ok = false;
    }

    std::lock_guard lock(mutex_);
    exp_apply_failed_ = (!exp_ok || !exp_rb_ok);
    gain_apply_failed_ = (!gain_ok || !gain_rb_ok);
    actual_controls_ = actual;
    return exp_ok && gain_ok && exp_rb_ok && gain_rb_ok;
  }

  void RunLoop() {
    if (config_.on_thread_start) {
      config_.on_thread_start("vision_v4l2_capture");
    }
    const std::string path = ResolveV4L2DevicePath(config_);
    if (path.empty()) {
      running_.store(false);
      SetFault(CameraFault::kBusDropped,
               "V4L2 device missing for configured USB bus: " +
                   config_.usb_port);
      NotifyConn(ConnectionState::kDisconnected, fault_message());
      return;
    }
    const int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) {
      const int err = errno;
      running_.store(false);
      if (err == EACCES || err == EPERM) {
        SetFault(CameraFault::kPermissionDenied,
                 "V4L2 permission denied: " + path);
      } else if (err == EBUSY) {
        SetFault(CameraFault::kDeviceInUse, "V4L2 device busy: " + path);
      } else if (err == ENOENT || err == ENODEV) {
        SetFault(CameraFault::kBusDropped, "V4L2 device missing: " + path);
      } else {
        SetFault(CameraFault::kOpenFailed, "V4L2 open failed: " + path);
      }
      NotifyConn(ConnectionState::kError, fault_message());
      return;
    }

    v4l2_capability cap{};
    if (Xioctl(fd, VIDIOC_QUERYCAP, &cap) != 0 ||
        (EffectiveV4L2Caps(cap) & V4L2_CAP_VIDEO_CAPTURE) == 0) {
      ::close(fd);
      running_.store(false);
      SetFault(CameraFault::kOpenFailed,
               "V4L2 device is not a video capture node: " + path);
      NotifyConn(ConnectionState::kError, fault_message());
      return;
    }

    CameraMode req_mode;
    CameraControls req_ctrls;
    {
      std::lock_guard lock(mutex_);
      req_mode = requested_mode_;
      req_ctrls = requested_controls_;
    }

    uint32_t chosen_fourcc = 0;
    v4l2_format fmt{};
    const auto ranked_fourccs = RankV4L2Fourccs(fd, req_mode);
    for (uint32_t fourcc : ranked_fourccs) {
      fmt = {};
      fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      fmt.fmt.pix.width = req_mode.width;
      fmt.fmt.pix.height = req_mode.height;
      fmt.fmt.pix.pixelformat = fourcc;
      fmt.fmt.pix.field = V4L2_FIELD_NONE;
      if (Xioctl(fd, VIDIOC_S_FMT, &fmt) == 0 &&
          fmt.fmt.pix.pixelformat == fourcc) {
        chosen_fourcc = fourcc;
        break;
      }
    }
    if (chosen_fourcc == 0) {
      ::close(fd);
      running_.store(false);
      SetFault(CameraFault::kOpenFailed, "V4L2 format negotiation failed");
      NotifyConn(ConnectionState::kError, fault_message());
      return;
    }

    // Negotiate requested FPS via VIDIOC_S_PARM and read back granted rate.
    double granted_fps = req_mode.fps;
    v4l2_streamparm parm{};
    parm.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    parm.parm.capture.timeperframe.numerator = 1;
    parm.parm.capture.timeperframe.denominator =
        static_cast<uint32_t>(std::max(1.0, std::round(req_mode.fps)));
    if (Xioctl(fd, VIDIOC_S_PARM, &parm) == 0 &&
        parm.parm.capture.timeperframe.numerator > 0 &&
        parm.parm.capture.timeperframe.denominator > 0) {
      granted_fps =
          static_cast<double>(parm.parm.capture.timeperframe.denominator) /
          static_cast<double>(parm.parm.capture.timeperframe.numerator);
    }

    {
      auto cached_modes = QueryV4L2Modes(fd);
      std::lock_guard lock(mutex_);
      negotiated_mode_.width = fmt.fmt.pix.width;
      negotiated_mode_.height = fmt.fmt.pix.height;
      negotiated_mode_.fps = granted_fps;
      negotiated_mode_.format =
          (chosen_fourcc == V4L2_PIX_FMT_YUYV) ? PixelFormat::kYuyv
                                               : PixelFormat::kGray8;
      if (!cached_modes.empty()) {
        cached_supported_modes_ = std::move(cached_modes);
      }
    }

    ProbeCapabilities(fd);

    v4l2_requestbuffers req{};
    req.count = kV4l2MmapBufferCount;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (Xioctl(fd, VIDIOC_REQBUFS, &req) < 0 || req.count == 0) {
      ::close(fd);
      running_.store(false);
      SetFault(CameraFault::kOpenFailed, "V4L2 REQBUFS failed");
      NotifyConn(ConnectionState::kError, fault_message());
      return;
    }

    std::vector<MmapBuffer> bufs(req.count);
    auto unmap_all = [&]() {
      for (auto& b : bufs) {
        if (b.start && b.start != MAP_FAILED) {
          munmap(b.start, b.length);
          b.start = nullptr;
        }
      }
    };
    for (uint32_t i = 0; i < req.count; ++i) {
      v4l2_buffer buf{};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      buf.index = i;
      if (Xioctl(fd, VIDIOC_QUERYBUF, &buf) < 0) {
        unmap_all();
        ::close(fd);
        running_.store(false);
        SetFault(CameraFault::kOpenFailed, "V4L2 QUERYBUF failed");
        NotifyConn(ConnectionState::kError, fault_message());
        return;
      }
      void* mapped = mmap(nullptr, buf.length, PROT_READ | PROT_WRITE,
                          MAP_SHARED, fd, buf.m.offset);
      if (mapped == MAP_FAILED) {
        unmap_all();
        ::close(fd);
        running_.store(false);
        SetFault(CameraFault::kOpenFailed, "V4L2 mmap failed");
        NotifyConn(ConnectionState::kError, fault_message());
        return;
      }
      bufs[i].length = buf.length;
      bufs[i].start = mapped;
      if (Xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
        unmap_all();
        ::close(fd);
        running_.store(false);
        SetFault(CameraFault::kOpenFailed, "V4L2 QBUF failed");
        NotifyConn(ConnectionState::kError, fault_message());
        return;
      }
    }

    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (Xioctl(fd, VIDIOC_STREAMON, &type) < 0) {
      unmap_all();
      ::close(fd);
      running_.store(false);
      SetFault(CameraFault::kOpenFailed, "V4L2 STREAMON failed");
      NotifyConn(ConnectionState::kError, fault_message());
      return;
    }

    // Apply UVC/V4L2 controls AFTER STREAMON so driver/VS_COMMIT does not
    // reset manual exposure or gain registers.
    {
      std::lock_guard fd_lock(fd_mu_);
      ApplyAndReadControls(fd, req_ctrls);
      active_fd_.store(fd, std::memory_order_release);
    }

    SetFault(CameraFault::kNone, "");
    connected_.store(true);
    NotifyConn(ConnectionState::kConnected, "V4L2 camera streaming");

    uint64_t seq = 0;
    std::optional<uint32_t> prev_driver_seq;
    while (running_.load(std::memory_order_acquire)) {
      pollfd pfd{.fd = fd, .events = POLLIN, .revents = 0};
      const int pr = ::poll(&pfd, 1, kV4l2PollTimeoutMs);
      if (pr < 0) {
        if (errno == EINTR) continue;
        SetFault(CameraFault::kBusDropped, "V4L2 poll failed");
        break;
      }
      if (pr == 0) continue;
      if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
        SetFault(CameraFault::kBusDropped, "V4L2 camera disconnected");
        break;
      }

      v4l2_buffer buf{};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      if (Xioctl(fd, VIDIOC_DQBUF, &buf) < 0) {
        if (errno == EAGAIN || errno == EINTR) continue;
        SetFault(CameraFault::kBusDropped, "V4L2 camera disconnected or I/O error");
        break;
      }

      if (prev_driver_seq.has_value() && buf.sequence > *prev_driver_seq + 1) {
        dropped_.fetch_add(buf.sequence - *prev_driver_seq - 1,
                           std::memory_order_relaxed);
      }
      prev_driver_seq = buf.sequence;

      if (buf.flags & V4L2_BUF_FLAG_ERROR) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
        if (Xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
          SetFault(CameraFault::kBusDropped, "V4L2 QBUF failed after frame error");
          break;
        }
        continue;
      }

      // Use V4L2 kernel CLOCK_MONOTONIC hardware timestamp mapped to steady_now_ns.
      const int64_t delivery_steady_ns = steady_now_ns();
      int64_t ts_ns = delivery_steady_ns;
      int64_t raw_ts_ns = delivery_steady_ns;
      TimestampKind ts_kind = TimestampKind::kDelivery;
      TimestampMappingQuality map_qual = TimestampMappingQuality::kEstimated;
      if ((buf.flags & V4L2_BUF_FLAG_TIMESTAMP_MASK) ==
          V4L2_BUF_FLAG_TIMESTAMP_MONOTONIC) {
        const int64_t mono_now_ns = ClockMonotonicNs();
        const int64_t buf_mono_ns =
            static_cast<int64_t>(buf.timestamp.tv_sec) * kNsPerS +
            static_cast<int64_t>(buf.timestamp.tv_usec) * kNsPerUs;
        raw_ts_ns = buf_mono_ns;
        const int64_t age_ns = mono_now_ns - buf_mono_ns;
        if (age_ns >= 0 && age_ns <= kStaleFrameThresholdNs) {
          ts_ns = delivery_steady_ns - age_ns;
          const uint32_t tstamp_src = buf.flags & V4L2_BUF_FLAG_TSTAMP_SRC_MASK;
          if (tstamp_src == V4L2_BUF_FLAG_TSTAMP_SRC_SOE) {
            ts_kind = TimestampKind::kStartOfExposure;
          } else if (tstamp_src == V4L2_BUF_FLAG_TSTAMP_SRC_EOF) {
            ts_kind = TimestampKind::kEndOfFrame;
          } else {
            ts_kind = TimestampKind::kDelivery;
          }
          map_qual = TimestampMappingQuality::kExact;
        }
      }

      FrameCallback cb;
      uint64_t frame_exposure_ns = 0;
      {
        std::lock_guard lock(mutex_);
        cb = frame_cb_;
        if (!actual_controls_.auto_exposure &&
            actual_controls_.exposure_ms > 0.0) {
          frame_exposure_ns = static_cast<uint64_t>(std::llround(
              actual_controls_.exposure_ms * static_cast<double>(kNsPerMs)));
        }
      }

      if (cb && buf.index < bufs.size() && bufs[buf.index].start &&
          bufs[buf.index].start != MAP_FAILED && buf.bytesused > 0 &&
          buf.bytesused <= bufs[buf.index].length) {
        const auto* raw = static_cast<const uint8_t*>(bufs[buf.index].start);
        FrameMetadata meta;
        meta.camera_id = config_.camera_id;
        meta.session_id = 1;
        meta.sequence_number = ++seq;
        meta.capture_time_ns = ts_ns;
        meta.raw_timestamp_ns = raw_ts_ns;
        meta.clock_domain = ClockDomain::kHostMonotonic;
        meta.timestamp_kind = ts_kind;
        meta.mapping_quality = map_qual;
        meta.exposure_ns = frame_exposure_ns;
        meta.width = fmt.fmt.pix.width;
        meta.height = fmt.fmt.pix.height;

        if (chosen_fourcc == V4L2_PIX_FMT_MJPEG) {
          size_t jpeg_len = buf.bytesused;
          // Trim trailing zero padding added by uvcvideo after JPEG EOI.
          while (jpeg_len > 0 && raw[jpeg_len - 1] == 0) --jpeg_len;
          int err = 0;
          pjpeg_t* pj =
              (jpeg_len > 0)
                  ? pjpeg_create_from_buffer(const_cast<uint8_t*>(raw),
                                             static_cast<int>(jpeg_len),
                                             PJPEG_MJPEG, &err)
                  : nullptr;
          if (pj && err == 0) {
            image_u8_t* img = pjpeg_to_u8_baseline(pj);
            if (img && img->width == static_cast<int>(meta.width) &&
                img->height == static_cast<int>(meta.height)) {
              meta.format = PixelFormat::kGray8;
              meta.stride = static_cast<uint32_t>(img->stride);
              cb(Frame::Borrowed(
                  meta, img->buf,
                  static_cast<size_t>(img->stride) * img->height));
            } else {
              dropped_.fetch_add(1, std::memory_order_relaxed);
            }
            if (img) image_u8_destroy(img);
            pjpeg_destroy(pj);
          } else {
            if (pj) pjpeg_destroy(pj);
            dropped_.fetch_add(1, std::memory_order_relaxed);
          }
        } else {
          meta.format = (chosen_fourcc == V4L2_PIX_FMT_GREY)
                            ? PixelFormat::kGray8
                            : PixelFormat::kYuyv;
          meta.stride = fmt.fmt.pix.bytesperline;
          const Frame frame = Frame::Borrowed(meta, raw, buf.bytesused);
          if (frame.holds_image()) {
            cb(frame);
          } else {
            dropped_.fetch_add(1, std::memory_order_relaxed);
          }
        }
      } else if (cb) {
        dropped_.fetch_add(1, std::memory_order_relaxed);
      }

      if (Xioctl(fd, VIDIOC_QBUF, &buf) < 0) {
        SetFault(CameraFault::kBusDropped, "V4L2 QBUF failed");
        break;
      }
    }

    running_.store(false, std::memory_order_release);
    {
      // Serialize active_fd_ invalidation + close with SetControls() so no
      // ioctl can ever target a closed or recycled file descriptor.
      std::lock_guard fd_lock(fd_mu_);
      active_fd_.store(-1, std::memory_order_release);
      Xioctl(fd, VIDIOC_STREAMOFF, &type);
      for (auto& b : bufs) {
        if (b.start && b.start != MAP_FAILED) munmap(b.start, b.length);
      }
      ::close(fd);
    }
    connected_.store(false);
    NotifyConn(ConnectionState::kDisconnected, "V4L2 camera stopped");
  }

  CameraSourceConfig config_;
  std::mutex lifecycle_mu_;
  // Serializes active_fd_ ioctls in SetControls() against ::close(fd) in
  // RunLoop(); lock order: lifecycle_mu_ -> fd_mu_ -> mutex_.
  std::mutex fd_mu_;
  mutable std::mutex mutex_;
  CameraMode requested_mode_;
  CameraMode negotiated_mode_;
  std::vector<CameraMode> cached_supported_modes_;
  CameraControls requested_controls_;
  CameraControls actual_controls_;
  bool exp_apply_failed_{false};
  bool gain_apply_failed_{false};
  ControlCapabilities capabilities_;
  CameraFault fault_{CameraFault::kNone};
  std::string fault_message_;
  FrameCallback frame_cb_;
  ConnectionCallback conn_cb_;
  std::atomic<int> active_fd_{-1};
  std::atomic<bool> running_{false};
  std::atomic<bool> connected_{false};
  std::atomic<uint64_t> dropped_{0};
  std::thread thread_;
};

}  // namespace

std::vector<CaptureDevice> EnumerateCaptureDevices() {
  std::vector<CaptureDevice> out;
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator("/dev", ec)) {
    const auto name = entry.path().filename().string();
    if (name.rfind("video", 0) != 0) continue;
    const int fd = ::open(entry.path().c_str(), O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) continue;
    v4l2_capability cap{};
    if (Xioctl(fd, VIDIOC_QUERYCAP, &cap) == 0) {
      const uint32_t caps = EffectiveV4L2Caps(cap);
      if ((caps & V4L2_CAP_VIDEO_CAPTURE) != 0 &&
          (caps & V4L2_CAP_STREAMING) != 0) {
        CaptureDevice cd;
        cd.id = entry.path().string();
        cd.name = reinterpret_cast<const char*>(cap.card);
        cd.usb_port = reinterpret_cast<const char*>(cap.bus_info);
        cd.stable_key = cd.usb_port.empty() ? cd.id : cd.usb_port;
        cd.hardware_id = ReadSysfsUsbVidPid(name);
        cd.modes = QueryV4L2Modes(fd);
        out.push_back(std::move(cd));
      }
    }
    ::close(fd);
  }
  return out;
}

std::unique_ptr<CameraSource> CreatePlatformCameraSource(
    const CameraSourceConfig& config) {
  return std::make_unique<V4L2CameraSource>(config);
}

}  // namespace vision
#else
namespace vision {
std::vector<CaptureDevice> EnumerateCaptureDevices() { return {}; }
std::unique_ptr<CameraSource> CreatePlatformCameraSource(
    const CameraSourceConfig&) {
  return nullptr;
}
}  // namespace vision
#endif
