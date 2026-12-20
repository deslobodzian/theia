#include "core/backends/cpu_apriltag_backend.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <mutex>

extern "C" {
#include "apriltag.h"
#include "common/image_u8.h"
#include "common/workerpool.h"
#include "tag16h5.h"
#include "tag25h9.h"
#include "tag36h11.h"
#include "tagStandard41h12.h"
}

namespace vision {
namespace {

// Standard AprilTag3 decode sharpening factor (matches library default).
constexpr double kCpuDecodeSharpening = 0.25;

apriltag_family_t* MakeFamily(const std::string& name) {
  if (name == "tag36h11") return tag36h11_create();
  if (name == "tag25h9") return tag25h9_create();
  if (name == "tag16h5") return tag16h5_create();
  if (name == "tagStandard41h12") return tagStandard41h12_create();
  return tag36h11_create();
}

void FreeFamily(const std::string& name, apriltag_family_t* fam) {
  if (!fam) return;
  if (name == "tag36h11") {
    tag36h11_destroy(fam);
  } else if (name == "tag25h9") {
    tag25h9_destroy(fam);
  } else if (name == "tag16h5") {
    tag16h5_destroy(fam);
  } else if (name == "tagStandard41h12") {
    tagStandard41h12_destroy(fam);
  } else {
    tag36h11_destroy(fam);
  }
}

class CpuAprilTagBackendImpl final : public DetectorBackend {
 public:
  CpuAprilTagBackendImpl(const DetectorSettings& settings,
                         ThreadInitHook on_thread_start)
      : settings_(settings), on_thread_start_(std::move(on_thread_start)) {
    RebuildLocked();
  }

  ~CpuAprilTagBackendImpl() override { DestroyLocked(); }

  std::string name() const override { return "cpu-apriltag3"; }
  bool is_gpu() const override { return false; }

  void UpdateSettings(const DetectorSettings& settings) override {
    std::lock_guard lock(mutex_);
    const bool family_changed = (settings.family != settings_.family);
    const bool threads_changed = (settings.cpu_threads != settings_.cpu_threads);
    const bool hamming_changed =
        (std::clamp(settings.max_hamming, kMinHamming, kMaxHamming) !=
         std::clamp(settings_.max_hamming, kMinHamming, kMaxHamming));
    settings_ = settings;
    if (family_changed || threads_changed || hamming_changed || !td_) {
      RebuildLocked();
    } else {
      ApplyDetectorParamsLocked();
    }
  }

  BackendDetectionOutput Detect(
      const uint8_t* gray, uint32_t width, uint32_t height, uint32_t stride,
      const gpu_apriltags::CameraModel& /*camera*/) override {
    BackendDetectionOutput out;
    if (!gray || width == 0 || height == 0) return out;
    const uint32_t effective_stride = (stride == 0) ? width : stride;
    constexpr uint32_t kMaxInt32U32 =
        static_cast<uint32_t>(std::numeric_limits<int32_t>::max());
    if (width > kMaxFrameDimensionPx || height > kMaxFrameDimensionPx ||
        effective_stride < width || effective_stride > kMaxInt32U32) {
      return out;
    }

    std::lock_guard lock(mutex_);
    if (!td_) RebuildLocked();

    if (on_thread_start_ && td_->nthreads > 1 && !pool_initialized_) {
      if (!td_->wp) td_->wp = workerpool_create(td_->nthreads);
      pool_initialized_ = true;
    }

    image_u8_t img{
        .width = static_cast<int32_t>(width),
        .height = static_cast<int32_t>(height),
        .stride = static_cast<int32_t>(effective_stride),
        .buf = const_cast<uint8_t*>(gray),
    };

    zarray_t* detections = apriltag_detector_detect(td_, &img);
    if (!detections) return out;

    const int n = zarray_size(detections);
    out.tags.reserve(static_cast<size_t>(n));
    for (int i = 0; i < n; ++i) {
      apriltag_detection_t* det = nullptr;
      zarray_get(detections, i, &det);
      if (!det) continue;

      TagDetection td;
      td.tag_id = det->id;
      td.family = settings_.family;
      td.hamming = det->hamming;
      td.decision_margin = static_cast<double>(det->decision_margin);
      td.center_px = {det->c[0], det->c[1]};
      double max_edge = 0.0;
      for (int c = 0; c < 4; ++c) {
        td.corners_px[static_cast<size_t>(c)] = {det->p[c][0], det->p[c][1]};
        const int next = (c + 1) % 4;
        const double edge = std::hypot(det->p[next][0] - det->p[c][0],
                                       det->p[next][1] - det->p[c][1]);
        max_edge = std::max(max_edge, edge);
      }
      if (settings_.min_tag_px > 0 &&
          max_edge < static_cast<double>(settings_.min_tag_px)) {
        continue;
      }
      out.tags.push_back(std::move(td));
    }
    apriltag_detections_destroy(detections);
    return out;
  }

 private:
  void ApplyDetectorParamsLocked() {
    if (!td_) return;
    td_->quad_decimate = std::max(kMinQuadDecimate, settings_.quad_decimate);
    td_->quad_sigma = std::max(kMinQuadSigma, settings_.quad_sigma);
    td_->nthreads = std::max(kMinCpuThreads, settings_.cpu_threads);
    td_->refine_edges = settings_.refine_edges ? 1 : 0;
    td_->decode_sharpening = kCpuDecodeSharpening;
  }

  void DestroyLocked() {
    if (td_) {
      apriltag_detector_destroy(td_);
      td_ = nullptr;
    }
    if (fam_) {
      FreeFamily(fam_name_, fam_);
      fam_ = nullptr;
    }
    pool_initialized_ = false;
  }

  void RebuildLocked() {
    DestroyLocked();
    td_ = apriltag_detector_create();
    fam_name_ = settings_.family;
    fam_ = MakeFamily(fam_name_);
    const int bits_corrected =
        std::clamp(settings_.max_hamming, kMinHamming, kMaxHamming);
    apriltag_detector_add_family_bits(td_, fam_, bits_corrected);
    ApplyDetectorParamsLocked();
  }

  mutable std::mutex mutex_;
  DetectorSettings settings_;
  ThreadInitHook on_thread_start_;
  apriltag_detector_t* td_{nullptr};
  apriltag_family_t* fam_{nullptr};
  std::string fam_name_{"tag36h11"};
  bool pool_initialized_{false};
};

}  // namespace

std::shared_ptr<DetectorBackend> CreateCpuAprilTagBackend(
    const DetectorSettings& settings, ThreadInitHook on_thread_start) {
  return std::make_shared<CpuAprilTagBackendImpl>(settings,
                                                  std::move(on_thread_start));
}

}  // namespace vision
