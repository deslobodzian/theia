#include "core/backends/ml_postprocess.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace vision {
namespace {

constexpr double kMinValidDivisor = 1e-9;
constexpr double kPixelScaleInv = 1.0 / 255.0;
constexpr double kNormalizedCoordHeuristicMax = 2.0;
constexpr double kScoreLogitMinProbability = -0.001;
constexpr double kScoreLogitThreshold = 1.001;
constexpr int64_t kMaxScoreLogitProbeElements = 4096;
constexpr int64_t kMaxYoloCoordProbeAnchors = 256;
constexpr int64_t kInitialCandidateReserve = 128;
constexpr double kQuantileP10 = 0.10;
constexpr double kQuantileP50 = 0.50;
constexpr double kQuantileP90 = 0.90;
// Up to 8,192 pixels, compute exact O(N) quantiles via std::nth_element; for
// dense full-res depth maps (> 8,192 px), use a deterministic ~4,096-pixel
// strided sample + std::nth_element (avoiding a 4 ms 200k-element full sort).
constexpr size_t kExactQuantileMaxPixels = 8192u;
constexpr size_t kStridedQuantileTargetSamples = 4096u;
constexpr float kMinDepthSpan = 1e-6f;
constexpr float kPreviewMaxByteValue = 255.0f;
constexpr uint8_t kOpaqueAlpha = 255;
constexpr int kBilinearFixedBits = 8;
constexpr int kBilinearFixedScale = 1 << kBilinearFixedBits;
constexpr int kBilinearRoundHalf = 1 << (2 * kBilinearFixedBits - 1);
constexpr int kBilinearShiftFinal = 2 * kBilinearFixedBits;
constexpr int kMaxRgbByte = 255;

// Reads a single pixel (x, y) from any supported Frame format into RGB [0..255].
inline void SampleFrameRgb(const Frame& frame, uint32_t x, uint32_t y,
                           uint8_t* r_out, uint8_t* g_out, uint8_t* b_out) {
  const uint32_t w = frame.width();
  const uint32_t h = frame.height();
  const uint32_t cx = std::min(x, w - 1);
  const uint32_t cy = std::min(y, h - 1);
  const uint8_t* row = frame.data() + static_cast<size_t>(cy) * frame.stride();

  switch (frame.format()) {
    case PixelFormat::kGray8: {
      const uint8_t v = row[cx];
      *r_out = v;
      *g_out = v;
      *b_out = v;
      return;
    }
    case PixelFormat::kRgb8: {
      const uint8_t* p = row + static_cast<size_t>(cx) * 3;
      *r_out = p[0];
      *g_out = p[1];
      *b_out = p[2];
      return;
    }
    case PixelFormat::kBgr8: {
      const uint8_t* p = row + static_cast<size_t>(cx) * 3;
      *r_out = p[2];
      *g_out = p[1];
      *b_out = p[0];
      return;
    }
    case PixelFormat::kBgra8: {
      const uint8_t* p = row + static_cast<size_t>(cx) * 4;
      *r_out = p[2];
      *g_out = p[1];
      *b_out = p[0];
      return;
    }
    case PixelFormat::kYuyv: {
      SampleYuyvPixelRgb(row, frame.stride(), cx, r_out, g_out, b_out);
      return;
    }
  }
  *r_out = 0;
  *g_out = 0;
  *b_out = 0;
}

inline void SampleFrameRgbBilinear(const Frame& frame, double sx, double sy,
                                   double* r_out, double* g_out,
                                   double* b_out) {
  const double max_x = static_cast<double>(frame.width() - 1);
  const double max_y = static_cast<double>(frame.height() - 1);
  const double cx = std::clamp(sx, 0.0, max_x);
  const double cy = std::clamp(sy, 0.0, max_y);
  const uint32_t x0 = static_cast<uint32_t>(std::floor(cx));
  const uint32_t y0 = static_cast<uint32_t>(std::floor(cy));
  const uint32_t x1 = std::min(x0 + 1, frame.width() - 1);
  const uint32_t y1 = std::min(y0 + 1, frame.height() - 1);
  const double fx = cx - static_cast<double>(x0);
  const double fy = cy - static_cast<double>(y0);

  uint8_t r00, g00, b00, r10, g10, b10, r01, g01, b01, r11, g11, b11;
  SampleFrameRgb(frame, x0, y0, &r00, &g00, &b00);
  SampleFrameRgb(frame, x1, y0, &r10, &g10, &b10);
  SampleFrameRgb(frame, x0, y1, &r01, &g01, &b01);
  SampleFrameRgb(frame, x1, y1, &r11, &g11, &b11);

  const double w00 = (1.0 - fx) * (1.0 - fy);
  const double w10 = fx * (1.0 - fy);
  const double w01 = (1.0 - fx) * fy;
  const double w11 = fx * fy;

  *r_out = w00 * r00 + w10 * r10 + w01 * r01 + w11 * r11;
  *g_out = w00 * g00 + w10 * g10 + w01 * g01 + w11 * g11;
  *b_out = w00 * b00 + w10 * b10 + w01 * b01 + w11 * b11;
}

inline double Sigmoid(double x) noexcept {
  if (x >= 0.0) {
    const double z = std::exp(-x);
    return 1.0 / (1.0 + z);
  }
  const double z = std::exp(x);
  return z / (1.0 + z);
}

inline double BoxIou(const std::array<double, 4>& a,
                     const std::array<double, 4>& b) noexcept {
  const double ax1 = a[0];
  const double ay1 = a[1];
  const double ax2 = a[0] + std::max(0.0, a[2]);
  const double ay2 = a[1] + std::max(0.0, a[3]);
  const double bx1 = b[0];
  const double by1 = b[1];
  const double bx2 = b[0] + std::max(0.0, b[2]);
  const double by2 = b[1] + std::max(0.0, b[3]);

  const double ix1 = std::max(ax1, bx1);
  const double iy1 = std::max(ay1, by1);
  const double ix2 = std::min(ax2, bx2);
  const double iy2 = std::min(ay2, by2);
  const double iw = std::max(0.0, ix2 - ix1);
  const double ih = std::max(0.0, iy2 - iy1);
  const double inter = iw * ih;
  if (inter <= 0.0) return 0.0;
  const double area_a = std::max(0.0, a[2]) * std::max(0.0, a[3]);
  const double area_b = std::max(0.0, b[2]) * std::max(0.0, b[3]);
  const double denom = area_a + area_b - inter;
  return denom > kMinValidDivisor ? (inter / denom) : 0.0;
}

std::string ResolveLabel(int class_id, const MlModelSpec& spec,
                         const std::vector<std::string>& embedded_labels) {
  if (class_id >= 0) {
    const size_t idx = static_cast<size_t>(class_id);
    if (idx < spec.labels.size() && !spec.labels[idx].empty()) {
      return spec.labels[idx];
    }
    if (idx < embedded_labels.size() && !embedded_labels[idx].empty()) {
      return embedded_labels[idx];
    }
  }
  return "class_" + std::to_string(class_id);
}

void ApplyClassAwareNms(std::vector<MlRawDetection>& candidates,
                        double iou_threshold, int max_detections,
                        std::vector<MlRawDetection>* out) {
  out->clear();
  std::sort(candidates.begin(), candidates.end(),
            [](const MlRawDetection& a, const MlRawDetection& b) {
              if (a.confidence != b.confidence) {
                return a.confidence > b.confidence;
              }
              return a.class_id < b.class_id;
            });

  const size_t cap =
      static_cast<size_t>(std::clamp(max_detections, 1, kMaxMlDetections));
  out->reserve(std::min(candidates.size(), cap));

  for (const auto& cand : candidates) {
    if (out->size() >= cap) break;
    bool suppressed = false;
    for (const auto& kept : *out) {
      if (kept.class_id == cand.class_id &&
          BoxIou(kept.bbox_norm, cand.bbox_norm) > iou_threshold) {
        suppressed = true;
        break;
      }
    }
    if (!suppressed) {
      out->push_back(cand);
    }
  }
}

const MlTensor* FindTensorByName(const std::vector<MlTensor>& tensors,
                                 std::string_view target) {
  for (const auto& t : tensors) {
    if (t.name == target) return &t;
  }
  return nullptr;
}

// Squeeze leading/trailing unit batch dims to get [rows, cols] for 2D matrix
// tensor outputs such as [1, C+4, N], [1, N, C+4], or [N, 4].
// When `allow_zero_dim` is true, permits valid 0-detection dynamic shapes such
// as [0, 4], [1, 0, C], or [1, C+4, 0] while still rejecting negative dims.
bool Extract2DMatrixDims(const MlTensor& t, int64_t* rows_out,
                         int64_t* cols_out, bool allow_zero_dim = false) {
  std::vector<int64_t> squeezed;
  for (size_t i = 0; i < t.shape.size(); ++i) {
    if (t.shape[i] < 0) return false;
    if (i == 0 && t.shape[i] == 1 && t.shape.size() > 2) continue;
    squeezed.push_back(t.shape[i]);
  }
  if (squeezed.size() != 2) return false;
  if (!allow_zero_dim && (squeezed[0] <= 0 || squeezed[1] <= 0)) {
    return false;
  }
  if (squeezed[0] < 0 || squeezed[1] < 0) return false;
  const size_t r = static_cast<size_t>(squeezed[0]);
  const size_t c = static_cast<size_t>(squeezed[1]);
  if (r > 0 && c > std::numeric_limits<size_t>::max() / r) {
    return false;
  }
  const size_t expected = r * c;
  if (t.float_data.size() < expected) return false;
  *rows_out = squeezed[0];
  *cols_out = squeezed[1];
  return true;
}

// Decodes CoreML NMS / RT-DETR paired box + score tensors:
//   coords: [N, 4] (cx, cy, w, h) or [1, N, 4]
//   scores: [N, C] or [1, N, C]
bool DecodePairedBoxScoreTensors(
    const MlTensor& coords, const MlTensor& scores,
    const MlLetterboxTransform& tf, const MlModelSpec& spec,
    const std::vector<std::string>& embedded_labels, bool apply_nms,
    std::vector<MlRawDetection>* out, std::string* error) {
  int64_t n_box = 0;
  int64_t box_dim = 0;
  int64_t n_cls = 0;
  int64_t num_classes = 0;
  if (!Extract2DMatrixDims(coords, &n_box, &box_dim, /*allow_zero_dim=*/true) ||
      box_dim != 4 ||
      !Extract2DMatrixDims(scores, &n_cls, &num_classes,
                           /*allow_zero_dim=*/true) ||
      n_box != n_cls || num_classes <= 0) {
    if (error) {
      *error = "paired box/score tensors have incompatible shapes";
    }
    return false;
  }
  if (n_box == 0) {
    out->clear();
    return true;
  }

  // Detect whether coordinates are already normalized [0, 1] or in model input px.
  double max_abs_coord = 0.0;
  for (int64_t i = 0; i < n_box * 4; ++i) {
    const double v = static_cast<double>(coords.float_data[static_cast<size_t>(i)]);
    if (std::isfinite(v)) max_abs_coord = std::max(max_abs_coord, std::abs(v));
  }
  const bool coords_norm = max_abs_coord <= kNormalizedCoordHeuristicMax;

  // Detect raw logits vs probabilities in score tensor.
  bool looks_like_logits = false;
  for (int64_t i = 0;
       i < std::min<int64_t>(n_cls * num_classes, kMaxScoreLogitProbeElements);
       ++i) {
    const double v =
        static_cast<double>(scores.float_data[static_cast<size_t>(i)]);
    if (std::isfinite(v) &&
        (v < kScoreLogitMinProbability || v > kScoreLogitThreshold)) {
      looks_like_logits = true;
      break;
    }
  }

  std::vector<MlRawDetection> candidates;
  candidates.reserve(
      static_cast<size_t>(std::min<int64_t>(n_box, kInitialCandidateReserve)));
  for (int64_t i = 0; i < n_box; ++i) {
    int best_cls = -1;
    double best_score = -std::numeric_limits<double>::infinity();
    const size_t score_row = static_cast<size_t>(i * num_classes);
    for (int64_t c = 0; c < num_classes; ++c) {
      double s = static_cast<double>(
          scores.float_data[score_row + static_cast<size_t>(c)]);
      if (!std::isfinite(s)) continue;
      if (looks_like_logits) s = Sigmoid(s);
      if (s > best_score) {
        best_score = s;
        best_cls = static_cast<int>(c);
      }
    }
    if (best_cls < 0 || !std::isfinite(best_score) ||
        best_score < spec.confidence_threshold) {
      continue;
    }

    const size_t box_row = static_cast<size_t>(i * 4);
    const double cx = static_cast<double>(coords.float_data[box_row + 0]);
    const double cy = static_cast<double>(coords.float_data[box_row + 1]);
    const double bw = static_cast<double>(coords.float_data[box_row + 2]);
    const double bh = static_cast<double>(coords.float_data[box_row + 3]);
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(bw) ||
        !std::isfinite(bh) || bw <= 0.0 || bh <= 0.0) {
      continue;
    }

    const auto bbox = MapMlBoxToSourceNorm(cx - bw * 0.5, cy - bh * 0.5,
                                           cx + bw * 0.5, cy + bh * 0.5,
                                           coords_norm, tf);
    if (bbox[2] <= 0.0 || bbox[3] <= 0.0) continue;

    MlRawDetection det;
    det.class_id = best_cls;
    det.label = ResolveLabel(best_cls, spec, embedded_labels);
    det.confidence = std::clamp(best_score, 0.0, 1.0);
    det.bbox_norm = bbox;
    candidates.push_back(std::move(det));
  }

  if (apply_nms) {
    ApplyClassAwareNms(candidates, spec.nms_iou_threshold, spec.max_detections,
                       out);
  } else {
    std::sort(candidates.begin(), candidates.end(),
              [](const MlRawDetection& a, const MlRawDetection& b) {
                return a.confidence > b.confidence;
              });
    const size_t cap = static_cast<size_t>(
        std::clamp(spec.max_detections, 1, kMaxMlDetections));
    if (candidates.size() > cap) candidates.resize(cap);
    *out = std::move(candidates);
  }
  return true;
}

// Decodes single-tensor YOLO outputs:
//   yolov8: [1, 4+C, N] (channel-first) or [1, N, 4+C] (row-major)
//   yolov5: [1, N, 5+C] (cx, cy, w, h, obj_conf, cls_scores...)
bool DecodeYoloSingleTensor(const MlTensor& tensor,
                            const MlLetterboxTransform& tf,
                            const MlModelSpec& spec,
                            const std::vector<std::string>& embedded_labels,
                            bool has_objectness,
                            std::vector<MlRawDetection>* out,
                            std::string* error) {
  int64_t rows = 0;
  int64_t cols = 0;
  if (!Extract2DMatrixDims(tensor, &rows, &cols, /*allow_zero_dim=*/true)) {
    if (error) {
      *error = "YOLO output tensor '" + tensor.name + "' is not 2D/3D matrix";
    }
    return false;
  }

  const int64_t box_fields = has_objectness ? 5 : 4;
  // Valid dynamic 0-detection YOLO output (e.g. [1, 0, 84] or [1, 84, 0]).
  if ((rows == 0 && cols > box_fields) || (cols == 0 && rows > box_fields)) {
    out->clear();
    return true;
  }
  if (rows <= 0 || cols <= 0) {
    if (error) {
      *error = "YOLO output tensor has insufficient channels for box+classes";
    }
    return false;
  }
  // Heuristic: proposals N is normally much larger than channels (4+C), e.g.
  // [84, 8400] -> channel_first = true; [8400, 84] -> channel_first = false.
  bool channel_first = false;
  if (!has_objectness) {
    const int64_t label_hint =
        static_cast<int64_t>(std::max(spec.labels.size(), embedded_labels.size()));
    if (label_hint > 0 && rows == 4 + label_hint && cols != 4 + label_hint) {
      channel_first = true;
    } else if (label_hint > 0 && cols == 4 + label_hint &&
               rows != 4 + label_hint) {
      channel_first = false;
    } else if (cols <= box_fields && rows > box_fields) {
      channel_first = true;
    } else if (rows <= box_fields && cols > box_fields) {
      channel_first = false;
    } else {
      channel_first = (rows < cols);
    }
  } else {
    if (cols <= box_fields && rows > box_fields) {
      channel_first = true;
    } else if (rows <= box_fields && cols > box_fields) {
      channel_first = false;
    } else {
      channel_first = (rows < cols);
    }
  }

  const int64_t num_channels = channel_first ? rows : cols;
  const int64_t num_anchors = channel_first ? cols : rows;
  const int64_t num_classes = num_channels - box_fields;
  if (num_classes <= 0 || num_anchors <= 0) {
    if (error) {
      *error = "YOLO output tensor has insufficient channels for box+classes";
    }
    return false;
  }

  auto at = [&](int64_t anchor, int64_t ch) -> double {
    const size_t idx = channel_first
                           ? static_cast<size_t>(ch * num_anchors + anchor)
                           : static_cast<size_t>(anchor * num_channels + ch);
    return static_cast<double>(tensor.float_data[idx]);
  };

  // Detect normalized [0, 1] vs input-pixel box coordinates.
  double max_coord = 0.0;
  const int64_t probe = std::min<int64_t>(num_anchors, kMaxYoloCoordProbeAnchors);
  for (int64_t i = 0; i < probe; ++i) {
    for (int64_t c = 0; c < 4; ++c) {
      const double v = at(i, c);
      if (std::isfinite(v)) max_coord = std::max(max_coord, std::abs(v));
    }
  }
  const bool coords_norm = max_coord <= kNormalizedCoordHeuristicMax;

  std::vector<MlRawDetection> candidates;
  candidates.reserve(static_cast<size_t>(kInitialCandidateReserve));
  for (int64_t i = 0; i < num_anchors; ++i) {
    double obj_conf = 1.0;
    if (has_objectness) {
      obj_conf = at(i, 4);
      if (!std::isfinite(obj_conf) || obj_conf < spec.confidence_threshold) {
        continue;
      }
    }

    int best_cls = -1;
    double best_cls_score = -std::numeric_limits<double>::infinity();
    for (int64_t c = 0; c < num_classes; ++c) {
      const double s = at(i, box_fields + c);
      if (std::isfinite(s) && s > best_cls_score) {
        best_cls_score = s;
        best_cls = static_cast<int>(c);
      }
    }
    const double score = obj_conf * best_cls_score;
    if (best_cls < 0 || !std::isfinite(score) ||
        score < spec.confidence_threshold) {
      continue;
    }

    const double cx = at(i, 0);
    const double cy = at(i, 1);
    const double bw = at(i, 2);
    const double bh = at(i, 3);
    if (!std::isfinite(cx) || !std::isfinite(cy) || !std::isfinite(bw) ||
        !std::isfinite(bh) || bw <= 0.0 || bh <= 0.0) {
      continue;
    }

    const auto bbox = MapMlBoxToSourceNorm(cx - bw * 0.5, cy - bh * 0.5,
                                           cx + bw * 0.5, cy + bh * 0.5,
                                           coords_norm, tf);
    if (bbox[2] <= 0.0 || bbox[3] <= 0.0) continue;

    MlRawDetection det;
    det.class_id = best_cls;
    det.label = ResolveLabel(best_cls, spec, embedded_labels);
    det.confidence = std::clamp(score, 0.0, 1.0);
    det.bbox_norm = bbox;
    candidates.push_back(std::move(det));
  }

  ApplyClassAwareNms(candidates, spec.nms_iou_threshold, spec.max_detections,
                     out);
  return true;
}

bool Extract2DDepthDims(const MlTensor& t, uint32_t* width_out,
                        uint32_t* height_out) {
  std::vector<int64_t> non_unit;
  for (int64_t d : t.shape) {
    if (d <= 0) return false;
    if (d > 1) non_unit.push_back(d);
  }
  if (non_unit.size() != 2) return false;
  const int64_t h = non_unit[0];
  const int64_t w = non_unit[1];
  if (h <= 0 || w <= 0 || h > kMaxMlInputDimensionPx ||
      w > kMaxMlInputDimensionPx) {
    return false;
  }
  if (t.float_data.size() < static_cast<size_t>(h * w)) return false;
  *height_out = static_cast<uint32_t>(h);
  *width_out = static_cast<uint32_t>(w);
  return true;
}

}  // namespace

MlLetterboxTransform ComputeMlLetterboxTransform(uint32_t src_w, uint32_t src_h,
                                                 int dst_w, int dst_h,
                                                 MlResizeMode mode) noexcept {
  MlLetterboxTransform tf;
  tf.source_width_px = src_w;
  tf.source_height_px = src_h;
  tf.input_width_px = dst_w;
  tf.input_height_px = dst_h;
  tf.is_letterbox = (mode == MlResizeMode::kLetterbox);
  if (src_w == 0 || src_h == 0 || dst_w <= 0 || dst_h <= 0) {
    return tf;
  }

  const double sx = static_cast<double>(dst_w) / static_cast<double>(src_w);
  const double sy = static_cast<double>(dst_h) / static_cast<double>(src_h);
  if (mode == MlResizeMode::kLetterbox) {
    const double s = std::min(sx, sy);
    tf.scale_x = s;
    tf.scale_y = s;
    tf.pad_x_px = (static_cast<double>(dst_w) - static_cast<double>(src_w) * s) *
                  0.5;
    tf.pad_y_px = (static_cast<double>(dst_h) - static_cast<double>(src_h) * s) *
                  0.5;
  } else {
    tf.scale_x = sx;
    tf.scale_y = sy;
    tf.pad_x_px = 0.0;
    tf.pad_y_px = 0.0;
  }
  return tf;
}

std::array<double, 4> MapMlBoxToSourceNorm(
    double x1, double y1, double x2, double y2, bool coords_normalized,
    const MlLetterboxTransform& tf) noexcept {
  if (!std::isfinite(x1) || !std::isfinite(y1) || !std::isfinite(x2) ||
      !std::isfinite(y2)) {
    return {0.0, 0.0, 0.0, 0.0};
  }
  if (tf.input_width_px <= 0 || tf.input_height_px <= 0 ||
      tf.source_width_px == 0 || tf.source_height_px == 0 ||
      tf.scale_x <= kMinValidDivisor || tf.scale_y <= kMinValidDivisor) {
    const double cx1 = std::clamp(std::min(x1, x2), 0.0, 1.0);
    const double cy1 = std::clamp(std::min(y1, y2), 0.0, 1.0);
    const double cx2 = std::clamp(std::max(x1, x2), 0.0, 1.0);
    const double cy2 = std::clamp(std::max(y1, y2), 0.0, 1.0);
    return {cx1, cy1, std::max(0.0, cx2 - cx1), std::max(0.0, cy2 - cy1)};
  }

  double in_x1 = coords_normalized ? x1 * tf.input_width_px : x1;
  double in_y1 = coords_normalized ? y1 * tf.input_height_px : y1;
  double in_x2 = coords_normalized ? x2 * tf.input_width_px : x2;
  double in_y2 = coords_normalized ? y2 * tf.input_height_px : y2;

  const double src_x1 =
      (std::min(in_x1, in_x2) - tf.pad_x_px) / tf.scale_x;
  const double src_y1 =
      (std::min(in_y1, in_y2) - tf.pad_y_px) / tf.scale_y;
  const double src_x2 =
      (std::max(in_x1, in_x2) - tf.pad_x_px) / tf.scale_x;
  const double src_y2 =
      (std::max(in_y1, in_y2) - tf.pad_y_px) / tf.scale_y;

  const double nx1 =
      std::clamp(src_x1 / static_cast<double>(tf.source_width_px), 0.0, 1.0);
  const double ny1 =
      std::clamp(src_y1 / static_cast<double>(tf.source_height_px), 0.0, 1.0);
  const double nx2 =
      std::clamp(src_x2 / static_cast<double>(tf.source_width_px), 0.0, 1.0);
  const double ny2 =
      std::clamp(src_y2 / static_cast<double>(tf.source_height_px), 0.0, 1.0);
  return {nx1, ny1, std::max(0.0, nx2 - nx1), std::max(0.0, ny2 - ny1)};
}

bool PreprocessFrameToFloatTensor(const Frame& frame, int dst_w, int dst_h,
                                  MlResizeMode mode,
                                  const std::array<double, 3>& mean,
                                  const std::array<double, 3>& std_dev,
                                  bool bgr_input, bool nchw,
                                  std::vector<float>* out,
                                  MlLetterboxTransform* tf_out,
                                  std::string* error) {
  if (!out) return false;
  if (!frame.holds_image()) {
    if (error) *error = "invalid or empty frame";
    return false;
  }
  if (dst_w < kMinMlInputDimensionPx || dst_w > kMaxMlInputDimensionPx ||
      dst_h < kMinMlInputDimensionPx || dst_h > kMaxMlInputDimensionPx) {
    if (error) *error = "invalid ML model input dimensions";
    return false;
  }
  for (int c = 0; c < 3; ++c) {
    if (!std::isfinite(mean[c]) || !std::isfinite(std_dev[c]) ||
        std::abs(std_dev[c]) < kMinValidDivisor) {
      if (error) *error = "invalid ML normalization mean/std";
      return false;
    }
  }

  const MlLetterboxTransform tf = ComputeMlLetterboxTransform(
      frame.width(), frame.height(), dst_w, dst_h, mode);
  if (tf_out) *tf_out = tf;

  const size_t plane =
      static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h);
  out->resize(plane * 3);

  const double pad_norm =
      static_cast<double>(kMlLetterboxPadValue) * kPixelScaleInv;
  const float pad_c[3] = {
      static_cast<float>((pad_norm - mean[0]) / std_dev[0]),
      static_cast<float>((pad_norm - mean[1]) / std_dev[1]),
      static_cast<float>((pad_norm - mean[2]) / std_dev[2]),
  };

  const double x_min_valid = tf.pad_x_px;
  const double x_max_valid =
      tf.pad_x_px + static_cast<double>(frame.width()) * tf.scale_x;
  const double y_min_valid = tf.pad_y_px;
  const double y_max_valid =
      tf.pad_y_px + static_cast<double>(frame.height()) * tf.scale_y;

  for (int y = 0; y < dst_h; ++y) {
    const double dy = static_cast<double>(y) + 0.5;
    const bool in_y = (dy >= y_min_valid && dy < y_max_valid);
    const double sy = (dy - tf.pad_y_px) / tf.scale_y - 0.5;
    for (int x = 0; x < dst_w; ++x) {
      const double dx = static_cast<double>(x) + 0.5;
      float c0 = pad_c[0];
      float c1 = pad_c[1];
      float c2 = pad_c[2];
      if (in_y && dx >= x_min_valid && dx < x_max_valid) {
        const double sx = (dx - tf.pad_x_px) / tf.scale_x - 0.5;
        double r = 0.0, g = 0.0, b = 0.0;
        SampleFrameRgbBilinear(frame, sx, sy, &r, &g, &b);
        const double ch0 = (bgr_input ? b : r) * kPixelScaleInv;
        const double ch1 = g * kPixelScaleInv;
        const double ch2 = (bgr_input ? r : b) * kPixelScaleInv;
        c0 = static_cast<float>((ch0 - mean[0]) / std_dev[0]);
        c1 = static_cast<float>((ch1 - mean[1]) / std_dev[1]);
        c2 = static_cast<float>((ch2 - mean[2]) / std_dev[2]);
      }

      const size_t pix_idx =
          static_cast<size_t>(y) * static_cast<size_t>(dst_w) +
          static_cast<size_t>(x);
      if (nchw) {
        (*out)[pix_idx] = c0;
        (*out)[plane + pix_idx] = c1;
        (*out)[2 * plane + pix_idx] = c2;
      } else {
        const size_t base = pix_idx * 3;
        (*out)[base + 0] = c0;
        (*out)[base + 1] = c1;
        (*out)[base + 2] = c2;
      }
    }
  }
  return true;
}

bool PreprocessFrameToBgra8(const Frame& frame, int dst_w, int dst_h,
                            MlResizeMode mode, std::vector<uint8_t>* out,
                            MlLetterboxTransform* tf_out, std::string* error) {
  if (!out) return false;
  if (!frame.holds_image()) {
    if (error) *error = "invalid or empty frame";
    return false;
  }
  if (dst_w < kMinMlInputDimensionPx || dst_w > kMaxMlInputDimensionPx ||
      dst_h < kMinMlInputDimensionPx || dst_h > kMaxMlInputDimensionPx) {
    if (error) *error = "invalid ML model input dimensions";
    return false;
  }

  const MlLetterboxTransform tf = ComputeMlLetterboxTransform(
      frame.width(), frame.height(), dst_w, dst_h, mode);
  if (tf_out) *tf_out = tf;

  out->resize(static_cast<size_t>(dst_w) * static_cast<size_t>(dst_h) * 4u);
  const double x_min_valid = tf.pad_x_px;
  const double x_max_valid =
      tf.pad_x_px + static_cast<double>(frame.width()) * tf.scale_x;
  const double y_min_valid = tf.pad_y_px;
  const double y_max_valid =
      tf.pad_y_px + static_cast<double>(frame.height()) * tf.scale_y;

  // Precompute horizontal source pixel indices and Q8 interpolation weights.
  struct AxisSample {
    uint32_t i0{0};
    uint32_t i1{0};
    int w1{0};
    bool valid{false};
  };
  const uint32_t src_w = frame.width();
  const uint32_t src_h = frame.height();
  const double max_sx = static_cast<double>(src_w - 1u);
  const double max_sy = static_cast<double>(src_h - 1u);

  std::vector<AxisSample> x_lut(static_cast<size_t>(dst_w));
  for (int x = 0; x < dst_w; ++x) {
    const double dx = static_cast<double>(x) + 0.5;
    if (dx >= x_min_valid && dx < x_max_valid) {
      const double sx =
          std::clamp((dx - tf.pad_x_px) / tf.scale_x - 0.5, 0.0, max_sx);
      const uint32_t x0 = static_cast<uint32_t>(sx);
      const uint32_t x1 = std::min(x0 + 1u, src_w - 1u);
      const int wx = std::clamp(
          static_cast<int>(std::lround((sx - static_cast<double>(x0)) *
                                       kBilinearFixedScale)),
          0, kBilinearFixedScale);
      x_lut[static_cast<size_t>(x)] = AxisSample{x0, x1, wx, true};
    }
  }

  const uint8_t* src_base = frame.data();
  const size_t src_stride = frame.stride();
  const PixelFormat fmt = frame.format();

  for (int y = 0; y < dst_h; ++y) {
    uint8_t* dst_row =
        out->data() + static_cast<size_t>(y) * static_cast<size_t>(dst_w) * 4u;
    const double dy = static_cast<double>(y) + 0.5;
    if (dy < y_min_valid || dy >= y_max_valid) {
      for (int x = 0; x < dst_w; ++x) {
        uint8_t* dst = dst_row + static_cast<size_t>(x) * 4u;
        dst[0] = kMlLetterboxPadValue;
        dst[1] = kMlLetterboxPadValue;
        dst[2] = kMlLetterboxPadValue;
        dst[3] = kOpaqueAlpha;
      }
      continue;
    }

    const double sy =
        std::clamp((dy - tf.pad_y_px) / tf.scale_y - 0.5, 0.0, max_sy);
    const uint32_t y0 = static_cast<uint32_t>(sy);
    const uint32_t y1 = std::min(y0 + 1u, src_h - 1u);
    const int wy1 = std::clamp(
        static_cast<int>(std::lround((sy - static_cast<double>(y0)) *
                                     kBilinearFixedScale)),
        0, kBilinearFixedScale);
    const int wy0 = kBilinearFixedScale - wy1;
    const uint8_t* row0 = src_base + static_cast<size_t>(y0) * src_stride;
    const uint8_t* row1 = src_base + static_cast<size_t>(y1) * src_stride;

    if (fmt == PixelFormat::kBgra8) {
      for (int x = 0; x < dst_w; ++x) {
        uint8_t* dst = dst_row + static_cast<size_t>(x) * 4u;
        const AxisSample& xs = x_lut[static_cast<size_t>(x)];
        if (!xs.valid) {
          dst[0] = kMlLetterboxPadValue;
          dst[1] = kMlLetterboxPadValue;
          dst[2] = kMlLetterboxPadValue;
          dst[3] = kOpaqueAlpha;
          continue;
        }
        const int wx1 = xs.w1;
        const int wx0 = kBilinearFixedScale - wx1;
        const int w00 = wx0 * wy0;
        const int w10 = wx1 * wy0;
        const int w01 = wx0 * wy1;
        const int w11 = wx1 * wy1;
        const uint8_t* p00 = row0 + static_cast<size_t>(xs.i0) * 4u;
        const uint8_t* p10 = row0 + static_cast<size_t>(xs.i1) * 4u;
        const uint8_t* p01 = row1 + static_cast<size_t>(xs.i0) * 4u;
        const uint8_t* p11 = row1 + static_cast<size_t>(xs.i1) * 4u;
        dst[0] = static_cast<uint8_t>(
            (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0] +
             kBilinearRoundHalf) >>
            kBilinearShiftFinal);
        dst[1] = static_cast<uint8_t>(
            (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1] +
             kBilinearRoundHalf) >>
            kBilinearShiftFinal);
        dst[2] = static_cast<uint8_t>(
            (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2] +
             kBilinearRoundHalf) >>
            kBilinearShiftFinal);
        dst[3] = kOpaqueAlpha;
      }
    } else if (fmt == PixelFormat::kRgb8 || fmt == PixelFormat::kBgr8) {
      const bool is_bgr = (fmt == PixelFormat::kBgr8);
      for (int x = 0; x < dst_w; ++x) {
        uint8_t* dst = dst_row + static_cast<size_t>(x) * 4u;
        const AxisSample& xs = x_lut[static_cast<size_t>(x)];
        if (!xs.valid) {
          dst[0] = kMlLetterboxPadValue;
          dst[1] = kMlLetterboxPadValue;
          dst[2] = kMlLetterboxPadValue;
          dst[3] = kOpaqueAlpha;
          continue;
        }
        const int wx1 = xs.w1;
        const int wx0 = kBilinearFixedScale - wx1;
        const int w00 = wx0 * wy0;
        const int w10 = wx1 * wy0;
        const int w01 = wx0 * wy1;
        const int w11 = wx1 * wy1;
        const uint8_t* p00 = row0 + static_cast<size_t>(xs.i0) * 3u;
        const uint8_t* p10 = row0 + static_cast<size_t>(xs.i1) * 3u;
        const uint8_t* p01 = row1 + static_cast<size_t>(xs.i0) * 3u;
        const uint8_t* p11 = row1 + static_cast<size_t>(xs.i1) * 3u;
        const uint8_t c0 = static_cast<uint8_t>(
            (w00 * p00[0] + w10 * p10[0] + w01 * p01[0] + w11 * p11[0] +
             kBilinearRoundHalf) >>
            kBilinearShiftFinal);
        const uint8_t c1 = static_cast<uint8_t>(
            (w00 * p00[1] + w10 * p10[1] + w01 * p01[1] + w11 * p11[1] +
             kBilinearRoundHalf) >>
            kBilinearShiftFinal);
        const uint8_t c2 = static_cast<uint8_t>(
            (w00 * p00[2] + w10 * p10[2] + w01 * p01[2] + w11 * p11[2] +
             kBilinearRoundHalf) >>
            kBilinearShiftFinal);
        dst[0] = is_bgr ? c0 : c2;
        dst[1] = c1;
        dst[2] = is_bgr ? c2 : c0;
        dst[3] = kOpaqueAlpha;
      }
    } else if (fmt == PixelFormat::kGray8) {
      for (int x = 0; x < dst_w; ++x) {
        uint8_t* dst = dst_row + static_cast<size_t>(x) * 4u;
        const AxisSample& xs = x_lut[static_cast<size_t>(x)];
        if (!xs.valid) {
          dst[0] = kMlLetterboxPadValue;
          dst[1] = kMlLetterboxPadValue;
          dst[2] = kMlLetterboxPadValue;
          dst[3] = kOpaqueAlpha;
          continue;
        }
        const int wx1 = xs.w1;
        const int wx0 = kBilinearFixedScale - wx1;
        const uint8_t v = static_cast<uint8_t>(
            ((wx0 * wy0) * row0[xs.i0] + (wx1 * wy0) * row0[xs.i1] +
             (wx0 * wy1) * row1[xs.i0] + (wx1 * wy1) * row1[xs.i1] +
             kBilinearRoundHalf) >>
            kBilinearShiftFinal);
        dst[0] = v;
        dst[1] = v;
        dst[2] = v;
        dst[3] = kOpaqueAlpha;
      }
    } else {
      for (int x = 0; x < dst_w; ++x) {
        uint8_t* dst = dst_row + static_cast<size_t>(x) * 4u;
        const AxisSample& xs = x_lut[static_cast<size_t>(x)];
        if (!xs.valid) {
          dst[0] = kMlLetterboxPadValue;
          dst[1] = kMlLetterboxPadValue;
          dst[2] = kMlLetterboxPadValue;
          dst[3] = kOpaqueAlpha;
          continue;
        }
        const double sx = (static_cast<double>(x) + 0.5 - tf.pad_x_px) /
                              tf.scale_x -
                          0.5;
        double r = 0.0, g = 0.0, b = 0.0;
        SampleFrameRgbBilinear(frame, sx, sy, &r, &g, &b);
        dst[0] = static_cast<uint8_t>(std::clamp(std::lround(b), 0l, 255l));
        dst[1] = static_cast<uint8_t>(std::clamp(std::lround(g), 0l, 255l));
        dst[2] = static_cast<uint8_t>(std::clamp(std::lround(r), 0l, 255l));
        dst[3] = kOpaqueAlpha;
      }
    }
  }
  return true;
}

bool DecodeMlObjectDetections(const MlTensorOutput& output,
                              const MlModelSpec& spec,
                              const std::vector<std::string>& embedded_labels,
                              std::vector<MlRawDetection>* out,
                              std::string* error) {
  if (!out) return false;
  out->clear();

  if (!output.native_detections.empty()) {
    std::vector<MlRawDetection> filtered;
    filtered.reserve(output.native_detections.size());
    for (auto det : output.native_detections) {
      if (!std::isfinite(det.confidence) ||
          det.confidence < spec.confidence_threshold) {
        continue;
      }
      bool box_ok = true;
      for (double v : det.bbox_norm) {
        if (!std::isfinite(v)) box_ok = false;
      }
      if (!box_ok) continue;
      if (!det.keypoints_norm.empty()) {
        std::vector<std::array<double, 2>> finite_kps;
        finite_kps.reserve(det.keypoints_norm.size());
        for (const auto& kp : det.keypoints_norm) {
          if (std::isfinite(kp[0]) && std::isfinite(kp[1])) {
            finite_kps.push_back(kp);
          }
        }
        det.keypoints_norm = std::move(finite_kps);
      }
      if (det.label.empty()) {
        det.label = ResolveLabel(det.class_id, spec, embedded_labels);
      }
      filtered.push_back(std::move(det));
    }
    const size_t cap = static_cast<size_t>(
        std::clamp(spec.max_detections, 1, kMaxMlDetections));
    if (filtered.size() > cap) filtered.resize(cap);
    *out = std::move(filtered);
    return true;
  }

  if (output.tensors.empty()) {
    // Valid zero-detection frame (e.g. CoreML NMS with 0 surviving boxes).
    return true;
  }

  const std::string& fmt = spec.output_format;
  const MlTensor* coords_tensor = FindTensorByName(output.tensors, "coordinates");
  const MlTensor* conf_tensor = FindTensorByName(output.tensors, "confidence");

  if (fmt == "coreml_nms" ||
      (fmt == "auto" && coords_tensor != nullptr && conf_tensor != nullptr)) {
    if (!coords_tensor || !conf_tensor) {
      if (error) {
        *error =
            "coreml_nms decoder requires 'coordinates' and 'confidence' outputs";
      }
      return false;
    }
    if (coords_tensor->ElementCount() == 0 || conf_tensor->ElementCount() == 0) {
      return true;
    }
    // CoreML NMS exports already ran NMS; keep cap & sort cleanly.
    return DecodePairedBoxScoreTensors(*coords_tensor, *conf_tensor,
                                       output.transform, spec, embedded_labels,
                                       /*apply_nms=*/false, out, error);
  }

  if (fmt == "rtdetr" ||
      (fmt == "auto" && output.tensors.size() == 2 &&
       FindTensorByName(output.tensors, "boxes") != nullptr)) {
    const MlTensor* boxes = FindTensorByName(output.tensors, "boxes");
    const MlTensor* scores = FindTensorByName(output.tensors, "scores");
    if (!scores) scores = FindTensorByName(output.tensors, "logits");
    if (!boxes || !scores) {
      // Fallback: match by [N, 4] shape vs [N, C] shape without aliasing an
      // already-matched tensor to both `boxes` and `scores`.
      for (const auto& t : output.tensors) {
        if (&t == boxes || &t == scores) continue;
        int64_t r = 0, c = 0;
        if (Extract2DMatrixDims(t, &r, &c, /*allow_zero_dim=*/true)) {
          if (c == 4 && !boxes) {
            boxes = &t;
          } else if (!scores) {
            scores = &t;
          }
        }
      }
    }
    if (!boxes || !scores || boxes == scores) {
      if (error) *error = "rtdetr decoder could not locate boxes/scores tensors";
      return false;
    }
    return DecodePairedBoxScoreTensors(*boxes, *scores, output.transform, spec,
                                       embedded_labels, /*apply_nms=*/false,
                                       out, error);
  }

  const MlTensor* primary = nullptr;
  if (!spec.output_name.empty()) {
    primary = FindTensorByName(output.tensors, spec.output_name);
    if (!primary) {
      if (error) {
        *error = "configured output_name '" + spec.output_name +
                 "' not found in ML model outputs";
      }
      return false;
    }
  } else {
    primary = &output.tensors[0];
  }

  if (fmt == "yolov5") {
    return DecodeYoloSingleTensor(*primary, output.transform, spec,
                                  embedded_labels, /*has_objectness=*/true, out,
                                  error);
  }
  if (fmt == "yolov8" || fmt == "auto") {
    return DecodeYoloSingleTensor(*primary, output.transform, spec,
                                  embedded_labels, /*has_objectness=*/false,
                                  out, error);
  }

  if (error) {
    *error = "unsupported ML object output_format: " + fmt;
  }
  return false;
}

void ResizeMlFloatBuffer(std::vector<float>* out, size_t count) {
  if (out) out->resize(count);
}

bool DecodeMlDepthMap(const MlTensorOutput& output,
                      const DepthDecodeOptions& opts, DecodedDepthMap* out,
                      std::string* error) {
  if (!out) return false;
  if (output.tensors.empty()) {
    if (error) *error = "ML depth model produced no output tensors";
    return false;
  }

  const MlTensor* depth_tensor = nullptr;
  if (!opts.output_name.empty()) {
    depth_tensor = FindTensorByName(output.tensors, opts.output_name);
    if (!depth_tensor) {
      if (error) {
        *error = "configured depth output_name '" + opts.output_name +
                 "' not found";
      }
      return false;
    }
  } else {
    for (const auto& t : output.tensors) {
      uint32_t w = 0, h = 0;
      if (Extract2DDepthDims(t, &w, &h)) {
        depth_tensor = &t;
        break;
      }
    }
  }

  uint32_t w = 0;
  uint32_t h = 0;
  if (!depth_tensor || !Extract2DDepthDims(*depth_tensor, &w, &h)) {
    if (error) {
      *error = "ML depth model output is not a valid 2D depth map tensor";
    }
    return false;
  }

  if (!std::isfinite(opts.depth_scale) || !std::isfinite(opts.depth_shift)) {
    if (error) *error = "depth_scale and depth_shift must be finite";
    return false;
  }

  const size_t n = static_cast<size_t>(w) * static_cast<size_t>(h);
  DecodedDepthMap decoded;
  decoded.width = w;
  decoded.height = h;
  if (opts.inverse_depth_to_meters || opts.interpretation == "metric_m") {
    decoded.unit = "meters";
  } else if (opts.interpretation == "inverse_depth") {
    decoded.unit = "inverse_depth";
  } else {
    decoded.unit = "relative";
  }

  const bool has_upper_clamp =
      std::isfinite(opts.max_depth_clamp) && opts.max_depth_clamp > 0.0;
  const double lower_clamp =
      std::isfinite(opts.min_depth_clamp) ? opts.min_depth_clamp : 0.0;
  const bool identity_pass =
      (!opts.inverse_depth_to_meters && opts.depth_scale == 1.0 &&
       opts.depth_shift == 0.0 && lower_clamp <= 0.0 && !has_upper_clamp);

  float min_val = std::numeric_limits<float>::infinity();
  float max_val = -std::numeric_limits<float>::infinity();
  size_t finite_count = 0;

  const float* src_ptr = depth_tensor->float_data.data();

  if (identity_pass) {
    // Copy directly without zero-initializing 800+ KB first, then run a clean
    // branch-light min/max/finiteness pass.
    decoded.values.assign(src_ptr, src_ptr + n);
    float* dst_ptr = decoded.values.data();
    for (size_t i = 0; i < n; ++i) {
      const float fv = dst_ptr[i];
      if (!std::isfinite(fv)) {
        dst_ptr[i] = std::numeric_limits<float>::quiet_NaN();
        continue;
      }
      if (fv < min_val) min_val = fv;
      if (fv > max_val) max_val = fv;
      ++finite_count;
    }
  } else {
    decoded.values.resize(n);
    float* dst_ptr = decoded.values.data();
    for (size_t i = 0; i < n; ++i) {
      double v = static_cast<double>(src_ptr[i]);
      if (!std::isfinite(v)) {
        dst_ptr[i] = std::numeric_limits<float>::quiet_NaN();
        continue;
      }
      if (opts.inverse_depth_to_meters) {
        const double denom = v + opts.depth_shift;
        if (denom <= kMinValidDivisor) {
          dst_ptr[i] = std::numeric_limits<float>::quiet_NaN();
          continue;
        }
        v = opts.depth_scale / denom;
      } else {
        v = v * opts.depth_scale + opts.depth_shift;
      }
      if (lower_clamp > 0.0) v = std::max(v, lower_clamp);
      if (has_upper_clamp) v = std::min(v, opts.max_depth_clamp);
      if (!std::isfinite(v)) {
        dst_ptr[i] = std::numeric_limits<float>::quiet_NaN();
        continue;
      }
      const float fv = static_cast<float>(v);
      dst_ptr[i] = fv;
      if (fv < min_val) min_val = fv;
      if (fv > max_val) max_val = fv;
      ++finite_count;
    }
  }

  if (finite_count == 0u) {
    if (error) *error = "ML depth map contained no finite depth values";
    return false;
  }

  const float* dst_ptr = decoded.values.data();
  const size_t sample_stride =
      (n <= kExactQuantileMaxPixels)
          ? 1u
          : std::max<size_t>(1u, n / kStridedQuantileTargetSamples);
  std::vector<float> quantile_samples;
  quantile_samples.reserve(
      (n <= kExactQuantileMaxPixels) ? n : (n / sample_stride + 1u));
  for (size_t i = 0; i < n; i += sample_stride) {
    const float fv = dst_ptr[i];
    if (std::isfinite(fv)) quantile_samples.push_back(fv);
  }

  // Fallback if sparse finite values fell between strided sample positions.
  if (quantile_samples.empty()) {
    quantile_samples.reserve(
        std::min(finite_count, kStridedQuantileTargetSamples));
    for (size_t i = 0;
         i < n && quantile_samples.size() < kStridedQuantileTargetSamples;
         ++i) {
      if (std::isfinite(dst_ptr[i])) quantile_samples.push_back(dst_ptr[i]);
    }
  }

  decoded.min_value = min_val;
  decoded.max_value = max_val;

  // O(M) partial selection via 3x std::nth_element (M <= ~4,096 for full-res).
  const size_t m = quantile_samples.size();
  const size_t idx10 = static_cast<size_t>(
      std::clamp(kQuantileP10 * static_cast<double>(m - 1u), 0.0,
                 static_cast<double>(m - 1u)));
  const size_t idx50 = static_cast<size_t>(
      std::clamp(kQuantileP50 * static_cast<double>(m - 1u), 0.0,
                 static_cast<double>(m - 1u)));
  const size_t idx90 = static_cast<size_t>(
      std::clamp(kQuantileP90 * static_cast<double>(m - 1u), 0.0,
                 static_cast<double>(m - 1u)));

  std::nth_element(quantile_samples.begin(),
                   quantile_samples.begin() + static_cast<ptrdiff_t>(idx90),
                   quantile_samples.end());
  decoded.p90_value = quantile_samples[idx90];

  if (idx50 < idx90) {
    std::nth_element(quantile_samples.begin(),
                     quantile_samples.begin() + static_cast<ptrdiff_t>(idx50),
                     quantile_samples.begin() + static_cast<ptrdiff_t>(idx90));
  }
  decoded.p50_value = quantile_samples[idx50];

  if (idx10 < idx50) {
    std::nth_element(quantile_samples.begin(),
                     quantile_samples.begin() + static_cast<ptrdiff_t>(idx10),
                     quantile_samples.begin() + static_cast<ptrdiff_t>(idx50));
  }
  decoded.p10_value = quantile_samples[idx10];

  const float center_raw =
      decoded.values[static_cast<size_t>(h / 2) * w + static_cast<size_t>(w / 2)];
  decoded.center_value =
      std::isfinite(center_raw) ? center_raw : decoded.p50_value;

  if (opts.generate_preview) {
    const uint32_t max_pw = std::min(w, kMaxDepthPreviewDimensionPx);
    const uint32_t min_pw = std::min(kMinDepthPreviewDimensionPx, max_pw);
    const uint32_t pw = std::clamp(opts.preview_width, min_pw, max_pw);
    const uint32_t max_ph = std::min(h, kMaxDepthPreviewDimensionPx);
    const uint32_t min_ph = std::min(kMinDepthPreviewDimensionPx, max_ph);
    const uint32_t ph = std::clamp(opts.preview_height, min_ph, max_ph);
    decoded.preview_width = pw;
    decoded.preview_height = ph;
    decoded.preview_grid.resize(static_cast<size_t>(pw) *
                                static_cast<size_t>(ph));

    // Use robust [p10, p90] (fallback [min, max]) so outliers don't wash out
    // the visual heatmap. Convention: 255 = closest, 0 = farthest.
    float lo = decoded.p10_value;
    float hi = decoded.p90_value;
    if (hi - lo < kMinDepthSpan) {
      lo = decoded.min_value;
      hi = decoded.max_value;
    }
    const float inv_span = 1.0f / std::max(hi - lo, kMinDepthSpan);
    const bool larger_is_closer =
        (decoded.unit == "inverse_depth" ||
         opts.interpretation == "inverse_depth") &&
        !opts.inverse_depth_to_meters;

    std::vector<uint32_t> sx_lut(pw);
    for (uint32_t px = 0; px < pw; ++px) {
      sx_lut[px] = std::min(
          w - 1u, static_cast<uint32_t>(
                      ((static_cast<double>(px) + 0.5) * w) / pw));
    }

    for (uint32_t py = 0; py < ph; ++py) {
      const uint32_t sy = std::min(
          h - 1u, static_cast<uint32_t>(
                      ((static_cast<double>(py) + 0.5) * h) / ph));
      const float* src_row = dst_ptr + static_cast<size_t>(sy) * w;
      uint8_t* dst_row = decoded.preview_grid.data() + static_cast<size_t>(py) * pw;
      for (uint32_t px = 0; px < pw; ++px) {
        const float v = src_row[sx_lut[px]];
        float norm = 0.0f;
        if (std::isfinite(v)) {
          norm = std::clamp((v - lo) * inv_span, 0.0f, 1.0f);
          if (!larger_is_closer) norm = 1.0f - norm;
        }
        dst_row[px] = static_cast<uint8_t>(
            std::clamp(static_cast<int>(norm * kPreviewMaxByteValue + 0.5f), 0,
                       kMaxRgbByte));
      }
    }
  }

  *out = std::move(decoded);
  return true;
}

TensorObjectBackendAdapter::TensorObjectBackendAdapter(
    std::unique_ptr<MlTensorSession> session)
    : session_(std::move(session)) {}

std::string TensorObjectBackendAdapter::name() const {
  return session_ ? session_->name() : "uninitialized-tensor-ml";
}

bool TensorObjectBackendAdapter::Load(const MlModelSpec& spec,
                                      std::string* error) {
  if (!session_) {
    if (error) *error = "tensor ML session is null";
    return false;
  }
  if (!session_->Load(spec, error)) return false;
  spec_ = spec;
  meta_ = session_->Metadata();
  return true;
}

bool TensorObjectBackendAdapter::Infer(const Frame& frame,
                                       std::vector<MlRawDetection>& out,
                                       std::string* error) {
  out.clear();
  if (!session_) {
    if (error) *error = "tensor ML session is null";
    return false;
  }
  MlTensorOutput tensor_out;
  if (!session_->Run(frame, &tensor_out, error)) return false;
  return DecodeMlObjectDetections(tensor_out, spec_, meta_.embedded_labels,
                                  &out, error);
}

}  // namespace vision
