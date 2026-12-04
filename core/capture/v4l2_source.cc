#include "core/capture/camera_factory.hpp"

#if defined(__linux__)
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <poll.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <mutex>
#include <thread>
#include <vector>

extern "C" {
#include "common/image_u8.h"
#include "common/pjpeg.h"
}

namespace vision {
namespace {

int Xioctl(int fd, unsigned long request, void* arg) {
  int r;
  do {
    r = ioctl(fd, request, arg);
  } while (r == -1 && errno == EINTR);
  return r;
}

class V4L2CameraSource final : public CameraSource {
 public:
  explicit V4L2CameraSource(CameraSourceConfig config)
      : config_(std::move(config)),
        mode_{config_.width, config_.height, config_.fps, PixelFormat::kGray8},
        controls_(config_.controls) {}

  ~V4L2CameraSource() override { Stop(); }

  uint32_t camera_id() const override { return config_.camera_id; }
  std::string device_id() const override { return config_.device_path; }
  std::string name() const override { return config_.name; }

  std::vector<CameraMode> SupportedModes() const override {
    return {mode_};
  }
  CameraMode CurrentMode() const override {
    std::lock_guard lock(mutex_);
    return mode_;
  }
  bool SetMode(const CameraMode& mode) override {
    std::lock_guard lock(mutex_);
    mode_ = mode;
    return true;
  }
  CameraControls GetControls() const override {
    std::lock_guard lock(mutex_);
    return controls_;
  }
  bool SetControls(const CameraControls& controls) override {
    std::lock_guard lock(mutex_);
    controls_ = controls;
    return true;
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
    if (running_.exchange(true)) return true;
    thread_ = std::thread([this]() { RunLoop(); });
    return true;
  }

  void Stop() override {
    if (!running_.exchange(false)) return;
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

 private:
  struct MmapBuffer {
    void* start{nullptr};
    size_t length{0};
  };

  void NotifyConn(ConnectionState st, const std::string& msg) {
    ConnectionCallback cb;
    {
      std::lock_guard lock(mutex_);
      cb = conn_cb_;
    }
    if (cb) cb(st, msg);
  }

  void RunLoop() {
    if (config_.on_thread_start) {
      config_.on_thread_start("vision_v4l2_capture");
    }
    const std::string path =
        config_.device_path.empty() ? "/dev/video0" : config_.device_path;
    const int fd = ::open(path.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) {
      running_.store(false);
      NotifyConn(ConnectionState::kError, "V4L2 open failed: " + path);
      return;
    }

    uint32_t chosen_fourcc = 0;
    v4l2_format fmt{};
    for (uint32_t fourcc :
         {V4L2_PIX_FMT_GREY, V4L2_PIX_FMT_YUYV, V4L2_PIX_FMT_MJPEG}) {
      fmt = {};
      fmt.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      fmt.fmt.pix.width = mode_.width;
      fmt.fmt.pix.height = mode_.height;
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
      NotifyConn(ConnectionState::kError, "V4L2 format negotiation failed");
      return;
    }

    v4l2_requestbuffers req{};
    req.count = 4;
    req.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    req.memory = V4L2_MEMORY_MMAP;
    if (Xioctl(fd, VIDIOC_REQBUFS, &req) < 0 || req.count == 0) {
      ::close(fd);
      running_.store(false);
      NotifyConn(ConnectionState::kError, "V4L2 REQBUFS failed");
      return;
    }

    std::vector<MmapBuffer> bufs(req.count);
    for (uint32_t i = 0; i < req.count; ++i) {
      v4l2_buffer buf{};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      buf.index = i;
      if (Xioctl(fd, VIDIOC_QUERYBUF, &buf) < 0) continue;
      bufs[i].length = buf.length;
      bufs[i].start = mmap(nullptr, buf.length, PROT_READ | PROT_WRITE,
                           MAP_SHARED, fd, buf.m.offset);
      Xioctl(fd, VIDIOC_QBUF, &buf);
    }

    v4l2_buf_type type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
    if (Xioctl(fd, VIDIOC_STREAMON, &type) < 0) {
      for (auto& b : bufs) {
        if (b.start && b.start != MAP_FAILED) munmap(b.start, b.length);
      }
      ::close(fd);
      running_.store(false);
      NotifyConn(ConnectionState::kError, "V4L2 STREAMON failed");
      return;
    }

    connected_.store(true);
    NotifyConn(ConnectionState::kConnected, "V4L2 camera streaming");

    uint64_t seq = 0;
    while (running_.load(std::memory_order_acquire)) {
      pollfd pfd{.fd = fd, .events = POLLIN, .revents = 0};
      const int pr = ::poll(&pfd, 1, 200);
      if (pr <= 0) continue;

      v4l2_buffer buf{};
      buf.type = V4L2_BUF_TYPE_VIDEO_CAPTURE;
      buf.memory = V4L2_MEMORY_MMAP;
      if (Xioctl(fd, VIDIOC_DQBUF, &buf) < 0) continue;

      const int64_t ts_ns = steady_now_ns();
      FrameCallback cb;
      {
        std::lock_guard lock(mutex_);
        cb = frame_cb_;
      }

      if (cb && buf.index < bufs.size() && bufs[buf.index].start) {
        const auto* raw = static_cast<const uint8_t*>(bufs[buf.index].start);
        FrameMetadata meta;
        meta.camera_id = config_.camera_id;
        meta.session_id = 1;
        meta.sequence_number = ++seq;
        meta.capture_time_ns = ts_ns;
        meta.raw_timestamp_ns = ts_ns;
        meta.clock_domain = ClockDomain::kHostMonotonic;
        meta.timestamp_kind = TimestampKind::kDelivery;
        meta.width = fmt.fmt.pix.width;
        meta.height = fmt.fmt.pix.height;

        if (chosen_fourcc == V4L2_PIX_FMT_MJPEG) {
          int err = 0;
          pjpeg_t* pj = pjpeg_create_from_buffer(
              const_cast<uint8_t*>(raw), static_cast<int>(buf.bytesused), 0, &err);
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
            dropped_.fetch_add(1, std::memory_order_relaxed);
          }
        } else {
          meta.format = (chosen_fourcc == V4L2_PIX_FMT_GREY)
                            ? PixelFormat::kGray8
                            : PixelFormat::kYuyv;
          meta.stride = fmt.fmt.pix.bytesperline;
          cb(Frame::Borrowed(meta, raw, buf.bytesused));
        }
      }

      Xioctl(fd, VIDIOC_QBUF, &buf);
    }

    Xioctl(fd, VIDIOC_STREAMOFF, &type);
    for (auto& b : bufs) {
      if (b.start && b.start != MAP_FAILED) munmap(b.start, b.length);
    }
    ::close(fd);
    connected_.store(false);
    NotifyConn(ConnectionState::kDisconnected, "V4L2 camera stopped");
  }

  CameraSourceConfig config_;
  mutable std::mutex mutex_;
  CameraMode mode_;
  CameraControls controls_;
  FrameCallback frame_cb_;
  ConnectionCallback conn_cb_;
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
    const int fd = ::open(entry.path().c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) continue;
    v4l2_capability cap{};
    if (Xioctl(fd, VIDIOC_QUERYCAP, &cap) == 0 &&
        (cap.capabilities & V4L2_CAP_VIDEO_CAPTURE)) {
      CaptureDevice cd;
      cd.id = entry.path().string();
      cd.name = reinterpret_cast<const char*>(cap.card);
      out.push_back(std::move(cd));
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
