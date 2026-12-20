#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <nlohmann/json.hpp>
#include <optional>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "core/camera_runner.hpp"
#include "core/camera_source.hpp"
#include "core/detector.hpp"
#include "core/field_layout.hpp"
#include "core/frame.hpp"
#include "core/gyro_history.hpp"
#include "core/persistence.hpp"
#include "core/recording.hpp"
#include "core/time.hpp"
#include "geometry/geometry_generated.h"
#include "gpu_apriltags/camera_model.hpp"
#include "gpu_apriltags/pose.hpp"
#include "sim/sim_generated.h"
#include "sim/topics.h"
#include "talOS/node/node.h"
#include "talOS/process/process.h"
#include "talos_vision/camera_node.hpp"
#include "talos_vision/recorded_source.hpp"
#include "vision/vision_generated.h"

namespace talos_vision {
namespace {

thread_local std::uint64_t t_current_detect_capture_ns = 0;

// Stack-only IPPE-Square, 4-corner LM refinement, and single-tag ambiguity
// numerical tolerances and dimensions.
constexpr int kHomographyDof = 8;
constexpr int kTagCornerCount = 4;
constexpr int kSe3Dof = 6;
constexpr int kVec3Dim = 3;
constexpr double kLinearPivotEps = 1e-15;
constexpr double kSvdSingularValueEps = 1e-15;
constexpr double kMinTagHalfSizeM = 1e-9;
constexpr double kMinHomographyDepth = 1e-9;
constexpr double kMinViewRaySqNorm = 1e-18;
constexpr double kMinIppeDetEps = 1e-12;
constexpr double kMinIppeSingularValue = 1e-12;
constexpr double kMinPositiveDepthM = 1e-6;
constexpr double kMinProjectDepthM = 1e-4;
constexpr double kLmInitialLambda = 1e-4;
constexpr int kTagRefineMaxIters = 10;
constexpr int kDirectSolveMaxIters = 15;
constexpr double kLmDiagFloor = 1e-6;
constexpr double kLmRejectScale = 10.0;
constexpr double kLmMaxLambda = 1e8;
constexpr double kLmAcceptScale = 0.3;
constexpr double kLmMinLambda = 1e-9;
constexpr double kLmCostTol = 1e-12;
constexpr double kLmStepConvergenceTol = 1e-9;
constexpr double kFallbackInvalidRmsPx = 1e9;
constexpr double kAmbiguityMergeTranslationM = 0.02;
constexpr double kAmbiguityMergeRotationRad = 0.01;
constexpr double kAmbiguityMinSecondErrorPx = 1e-12;

// FNV-1a 32-bit standard offset basis and prime for camera name hashing.
constexpr std::uint32_t kFnv1a32OffsetBasis = 2166136261u;
constexpr std::uint32_t kFnv1a32Prime = 16777619u;

// talOS camera node parameter defaults, validation bounds, and simulation
// constants (exact existing runtime contracts).
constexpr double kDefaultImuMaxAgeMs =
    static_cast<double>(vision::kDefaultGyroMaxAgeNs) * vision::kMsPerNs;
constexpr int kDefaultTalosDetectorThreads = 1;
constexpr double kDefaultTalosMinDecisionMargin = 30.0;
constexpr int kMaxTalosHamming = 2;
constexpr double kDefaultTalosRecordingSampleHz = 1.0;
constexpr double kDefaultTalosRecordingRejectedHz = 1.0;
constexpr double kDefaultTalosMinTagPx = 12.0;
constexpr double kDefaultFacingMinCos = 0.2;
constexpr double kDefaultTalosPixelStdPx = 0.33;
constexpr double kDefaultHuberDeltaPx = 2.0;
constexpr int kMaxCameraId = 31;
constexpr int kMinCameraWidthPx = 160;
constexpr int kMaxCameraWidthPx = 4096;
constexpr int kMinCameraHeightPx = 120;
constexpr int kMaxCameraHeightPx = 2160;
constexpr double kMaxDurationParamUs = vision::kUsPerS;
// Matches vision::kMaxLatencyOffsetMs (500 ms) so sim and live never diverge.
constexpr double kMaxLatencyOffsetUs =
    vision::kMaxLatencyOffsetMs * vision::kUsPerMs;
constexpr double kDefaultFrameTimeoutUs =
    vision::kStaleFrameThresholdMs * vision::kUsPerMs;
constexpr double kMaxFrameTimeoutUs = 10.0 * vision::kUsPerS;
// Exposure/gain parameter caps so conversions to signed 32-bit driver units
// (tenths of ms for UVC/V4L2 exposure, int32 for gain) cannot overflow.
constexpr double kMaxExposureParamMs = 214748364.0;
constexpr double kMaxGainParam = 2147483647.0;
constexpr std::size_t kMountErrorDof = 6;
constexpr std::size_t kMinDirectObsReserve = 64;
constexpr int kMaxConfigAncestorDepth = 4;
constexpr std::size_t kQueueErrorBufBytes = 256;
constexpr std::int32_t kMaxTagMaskId = 64;
constexpr double kMinSimPhysicalMaxRangeM = 15.0;
constexpr double kMinSimTagRangeM = 0.1;
constexpr double kMinSimCornerDepthM = 0.05;
constexpr double kSimRasterMinTagEdgePx = 4.0;
constexpr double kMinSimExposureGain = 0.5;
constexpr double kMaxSimExposureGain = 1.5;
constexpr long kMaxGray8Value = 255L;
constexpr int kRunnerStopTimeoutMs = 1000;
constexpr std::uint8_t kInitialSimReadySlot = 2u;

// Stack-only, zero-allocation IPPE-Square + 4-corner LM ambiguity calculator
// matching gpu_apriltags::solve_single_tag / VisionPipeline::ProcessFrame.
bool SolveLinear8x8(std::array<double, kHomographyDof * kHomographyDof> A,
                    std::array<double, kHomographyDof> b,
                    std::array<double, kHomographyDof>& x) noexcept {
  for (int col = 0; col < kHomographyDof; ++col) {
    int pivot = col;
    double best = std::abs(A[col * kHomographyDof + col]);
    for (int row = col + 1; row < kHomographyDof; ++row) {
      const double v = std::abs(A[row * kHomographyDof + col]);
      if (v > best) {
        best = v;
        pivot = row;
      }
    }
    if (best < kLinearPivotEps) return false;
    if (pivot != col) {
      for (int j = col; j < kHomographyDof; ++j) {
        std::swap(A[col * kHomographyDof + j], A[pivot * kHomographyDof + j]);
      }
      std::swap(b[col], b[pivot]);
    }
    const double inv_diag = 1.0 / A[col * kHomographyDof + col];
    for (int row = col + 1; row < kHomographyDof; ++row) {
      const double factor = A[row * kHomographyDof + col] * inv_diag;
      for (int j = col + 1; j < kHomographyDof; ++j) {
        A[row * kHomographyDof + j] -= factor * A[col * kHomographyDof + j];
      }
      b[row] -= factor * b[col];
    }
  }
  for (int row = kHomographyDof - 1; row >= 0; --row) {
    double sum = b[row];
    for (int j = row + 1; j < kHomographyDof; ++j) {
      sum -= A[row * kHomographyDof + j] * x[j];
    }
    x[row] = sum / A[row * kHomographyDof + row];
  }
  return true;
}

void Svd2x2Proper(const std::array<double, 4>& B, std::array<double, 4>& U,
                  double& s1, double& s2, std::array<double, 4>& V) noexcept {
  const double g00 = B[0] * B[0] + B[2] * B[2];
  const double g01 = B[0] * B[1] + B[2] * B[3];
  const double g11 = B[1] * B[1] + B[3] * B[3];
  const double theta = 0.5 * std::atan2(2.0 * g01, g00 - g11);
  const double cv = std::cos(theta);
  const double sv = std::sin(theta);
  double v00 = cv, v01 = -sv;
  double v10 = sv, v11 = cv;
  const double l0 = g00 * v00 * v00 + 2.0 * g01 * v00 * v10 + g11 * v10 * v10;
  const double l1 = g00 * v01 * v01 + 2.0 * g01 * v01 * v11 + g11 * v11 * v11;
  if (l1 > l0) {
    const double nv00 = v01, nv10 = v11;
    const double nv01 = -v00, nv11 = -v10;
    v00 = nv00;
    v10 = nv10;
    v01 = nv01;
    v11 = nv11;
  }
  V = {v00, v01, v10, v11};
  const double bv0_x = B[0] * v00 + B[1] * v10;
  const double bv0_y = B[2] * v00 + B[3] * v10;
  const double bv1_x = B[0] * v01 + B[1] * v11;
  const double bv1_y = B[2] * v01 + B[3] * v11;
  s1 = std::hypot(bv0_x, bv0_y);
  s2 = std::hypot(bv1_x, bv1_y);
  if (s1 > kSvdSingularValueEps) {
    const double u0x = bv0_x / s1;
    const double u0y = bv0_y / s1;
    const double u1x = -u0y;
    const double u1y = u0x;
    if (u1x * bv1_x + u1y * bv1_y < 0.0) s2 = -s2;
    U = {u0x, u1x, u0y, u1y};
  } else {
    U = {1.0, 0.0, 0.0, 1.0};
    s1 = 0.0;
    s2 = 0.0;
  }
}

bool SolveOptimalTranslation(
    const gpu_apriltags::Mat3& R,
    const std::array<gpu_apriltags::Vec3, kTagCornerCount>& pts_3d,
    const std::array<gpu_apriltags::Vec2, kTagCornerCount>& rays_2d,
    gpu_apriltags::Vec3& t_out) noexcept {
  gpu_apriltags::Mat3 M = gpu_apriltags::mat3_zero();
  gpu_apriltags::Vec3 rhs{0.0, 0.0, 0.0};
  for (int i = 0; i < kTagCornerCount; ++i) {
    const auto q = gpu_apriltags::mat3_vec(R, pts_3d[i]);
    const double x = rays_2d[i][0];
    const double y = rays_2d[i][1];
    const double bx = x * q[2] - q[0];
    const double by = y * q[2] - q[1];
    M[0] += 1.0;
    M[2] += -x;
    M[4] += 1.0;
    M[5] += -y;
    M[6] += -x;
    M[7] += -y;
    M[8] += x * x + y * y;
    rhs[0] += bx;
    rhs[1] += by;
    rhs[2] += -x * bx - y * by;
  }
  return gpu_apriltags::cholesky_solve_3x3(M, rhs, t_out);
}

bool SolveIppeSquareZeroAlloc(
    const std::array<gpu_apriltags::Vec2, kTagCornerCount>& norm_corners,
    double tag_size_m, gpu_apriltags::SE3& T1,
    gpu_apriltags::SE3& T2) noexcept {
  const double h = 0.5 * tag_size_m;
  if (!(h > kMinTagHalfSizeM)) return false;
  constexpr double kU[kTagCornerCount] = {-1.0, 1.0, 1.0, -1.0};
  constexpr double kV[kTagCornerCount] = {1.0, 1.0, -1.0, -1.0};
  std::array<double, kHomographyDof * kHomographyDof> A{};
  std::array<double, kHomographyDof> b{};
  for (int i = 0; i < kTagCornerCount; ++i) {
    const double u = kU[i];
    const double v = kV[i];
    const double x = norm_corners[i][0];
    const double y = norm_corners[i][1];
    const int r0 = 2 * i;
    A[r0 * kHomographyDof + 0] = u;
    A[r0 * kHomographyDof + 1] = v;
    A[r0 * kHomographyDof + 2] = 1.0;
    A[r0 * kHomographyDof + 6] = -u * x;
    A[r0 * kHomographyDof + 7] = -v * x;
    b[r0] = x;
    const int r1 = 2 * i + 1;
    A[r1 * kHomographyDof + 3] = u;
    A[r1 * kHomographyDof + 4] = v;
    A[r1 * kHomographyDof + 5] = 1.0;
    A[r1 * kHomographyDof + 6] = -u * y;
    A[r1 * kHomographyDof + 7] = -v * y;
    b[r1] = y;
  }
  std::array<double, kHomographyDof> hv{};
  if (!SolveLinear8x8(A, b, hv)) return false;
  for (int i = 0; i < kTagCornerCount; ++i) {
    if (!(hv[6] * kU[i] + hv[7] * kV[i] + 1.0 > kMinHomographyDepth)) {
      return false;
    }
  }
  const double inv_h = 1.0 / h;
  const double h00 = hv[0] * inv_h, h01 = hv[1] * inv_h, h02 = hv[2];
  const double h10 = hv[3] * inv_h, h11 = hv[4] * inv_h, h12 = hv[5];
  const double h20 = hv[6] * inv_h, h21 = hv[7] * inv_h;
  const double vx = h02, vy = h12;
  const double J00 = h00 - h20 * vx, J01 = h01 - h21 * vx;
  const double J10 = h10 - h20 * vy, J11 = h11 - h21 * vy;
  const double r2_v = vx * vx + vy * vy;
  const double tn = std::sqrt(r2_v + 1.0);
  gpu_apriltags::Mat3 Rv = gpu_apriltags::mat3_identity();
  if (r2_v > kMinViewRaySqNorm) {
    const double s = std::sqrt(r2_v);
    const double ax = vy / s, ay = -vx / s;
    const double ca = 1.0 / tn, sa = s / tn, omc = 1.0 - ca;
    Rv = {ca + ax * ax * omc,
          ax * ay * omc,
          ay * sa,
          ax * ay * omc,
          ca + ay * ay * omc,
          -ax * sa,
          -ay * sa,
          ax * sa,
          ca};
  }
  const double a00 = Rv[0] - vx * Rv[2], a01 = Rv[3] - vx * Rv[5];
  const double a10 = Rv[1] - vy * Rv[2], a11 = Rv[4] - vy * Rv[5];
  const double detA = a00 * a11 - a01 * a10;
  if (std::abs(detA) < kMinIppeDetEps) return false;
  const double inv_detA = 1.0 / detA;
  const double ia00 = a11 * inv_detA, ia01 = -a01 * inv_detA;
  const double ia10 = -a10 * inv_detA, ia11 = a00 * inv_detA;
  const std::array<double, 4> B = {
      ia00 * J00 + ia01 * J10, ia00 * J01 + ia01 * J11,
      ia10 * J00 + ia11 * J10, ia10 * J01 + ia11 * J11};
  std::array<double, 4> U2{}, V2{};
  double s1 = 0.0, s2 = 0.0;
  Svd2x2Proper(B, U2, s1, s2, V2);
  if (!(s1 > kMinIppeSingularValue)) return false;
  const double cos_beta = std::clamp(s2 / s1, -1.0, 1.0);
  const double sin_beta = std::sqrt(std::max(0.0, 1.0 - cos_beta * cos_beta));
  const gpu_apriltags::Mat3 U3 = {U2[0], U2[1], 0.0, U2[2], U2[3],
                                  0.0,   0.0,   0.0, 1.0};
  const gpu_apriltags::Mat3 Vt3 = {V2[0], V2[2], 0.0, V2[1], V2[3],
                                   0.0,   0.0,   0.0, 1.0};
  const gpu_apriltags::Mat3 Rtilde1 = {1.0, 0.0,       0.0,       0.0, cos_beta,
                                       -sin_beta, 0.0, sin_beta, cos_beta};
  const gpu_apriltags::Mat3 Rtilde2 = {1.0,  0.0,       0.0,       0.0, cos_beta,
                                       sin_beta, 0.0, -sin_beta, cos_beta};
  const gpu_apriltags::Mat3 RvT_U3 =
      gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(Rv), U3);
  T1.R = gpu_apriltags::mat3_mul(gpu_apriltags::mat3_mul(RvT_U3, Rtilde1), Vt3);
  T2.R = gpu_apriltags::mat3_mul(gpu_apriltags::mat3_mul(RvT_U3, Rtilde2), Vt3);
  const auto obj_corners = gpu_apriltags::tag_object_corners(tag_size_m);
  if (!SolveOptimalTranslation(T1.R, obj_corners, norm_corners, T1.t) ||
      !SolveOptimalTranslation(T2.R, obj_corners, norm_corners, T2.t)) {
    return false;
  }
  return (T1.t[2] > kMinPositiveDepthM) || (T2.t[2] > kMinPositiveDepthM);
}

bool RefineTagPoseZeroAlloc(
    const gpu_apriltags::SE3& seed,
    const std::array<gpu_apriltags::Vec3, kTagCornerCount>& obj,
    const std::array<std::array<double, 2>, kTagCornerCount>& corners,
    const gpu_apriltags::CameraModel& camera, gpu_apriltags::SE3& out_pose,
    double& out_rms_px) noexcept {
  gpu_apriltags::SE3 T = seed;
  auto eval_rms = [&](const gpu_apriltags::SE3& cand, double& rms_out) -> bool {
    double sum_sq = 0.0;
    for (int i = 0; i < kTagCornerCount; ++i) {
      const auto pc = cand.transform_point(obj[i]);
      if (pc[2] <= kMinProjectDepthM) return false;
      const auto pr = camera.project(pc);
      if (!pr.valid) return false;
      const double du = pr.u - corners[i][0];
      const double dv = pr.v - corners[i][1];
      sum_sq += du * du + dv * dv;
    }
    rms_out = std::sqrt(sum_sq / static_cast<double>(kTagCornerCount));
    return std::isfinite(rms_out);
  };
  double cur_rms = 0.0;
  if (!eval_rms(T, cur_rms)) return false;
  double lambda = kLmInitialLambda;
  for (int iter = 0; iter < kTagRefineMaxIters; ++iter) {
    gpu_apriltags::Mat6 H = gpu_apriltags::mat6_zero();
    gpu_apriltags::Vec6 g{};
    bool ok = true;
    for (int i = 0; i < kTagCornerCount; ++i) {
      const auto pc = T.transform_point(obj[i]);
      if (pc[2] <= kMinProjectDepthM) {
        ok = false;
        break;
      }
      const auto pj = camera.project_with_jacobian(pc);
      if (!pj.valid) {
        ok = false;
        break;
      }
      const double ru = pj.u - corners[i][0];
      const double rv = pj.v - corners[i][1];
      // Left perturbation T' = exp([rho; phi]^) * T => dp_c = rho - [p_c]_x phi.
      const gpu_apriltags::Mat3 skew_pc = gpu_apriltags::skew(pc);
      std::array<double, kSe3Dof> ju{};
      std::array<double, kSe3Dof> jv{};
      for (int k = 0; k < kVec3Dim; ++k) {
        ju[k] = pj.jacobian[k];
        jv[k] = pj.jacobian[kVec3Dim + k];
        ju[kVec3Dim + k] = -(pj.jacobian[0] * skew_pc[0 * kVec3Dim + k] +
                             pj.jacobian[1] * skew_pc[1 * kVec3Dim + k] +
                             pj.jacobian[2] * skew_pc[2 * kVec3Dim + k]);
        jv[kVec3Dim + k] = -(pj.jacobian[3] * skew_pc[0 * kVec3Dim + k] +
                             pj.jacobian[4] * skew_pc[1 * kVec3Dim + k] +
                             pj.jacobian[5] * skew_pc[2 * kVec3Dim + k]);
      }
      for (int a = 0; a < kSe3Dof; ++a) {
        g[a] += ju[a] * ru + jv[a] * rv;
        for (int b = a; b < kSe3Dof; ++b) {
          const double v = ju[a] * ju[b] + jv[a] * jv[b];
          H[a * kSe3Dof + b] += v;
          if (a != b) H[b * kSe3Dof + a] += v;
        }
      }
    }
    if (!ok) return false;
    gpu_apriltags::Mat6 H_damped = H;
    for (int i = 0; i < kSe3Dof; ++i) {
      H_damped[i * kSe3Dof + i] +=
          lambda * std::max(H[i * kSe3Dof + i], kLmDiagFloor);
    }
    gpu_apriltags::Vec6 neg_g{};
    for (int i = 0; i < kSe3Dof; ++i) neg_g[i] = -g[i];
    gpu_apriltags::Vec6 step{};
    if (!gpu_apriltags::cholesky_solve_6x6(H_damped, neg_g, step)) {
      lambda = std::min(lambda * kLmRejectScale, kLmMaxLambda);
      continue;
    }
    double step_norm = 0.0;
    for (double v : step) step_norm += v * v;
    step_norm = std::sqrt(step_norm);
    if (!std::isfinite(step_norm)) break;
    const gpu_apriltags::SE3 cand = gpu_apriltags::exp_se3(step).compose(T);
    double cand_rms = 0.0;
    if (eval_rms(cand, cand_rms) && cand_rms <= cur_rms + kLmCostTol) {
      T = cand;
      cur_rms = cand_rms;
      lambda = std::max(lambda * kLmAcceptScale, kLmMinLambda);
      if (step_norm < kLmStepConvergenceTol) break;
    } else {
      lambda = std::min(lambda * kLmRejectScale, kLmMaxLambda);
    }
  }
  out_pose = T;
  out_rms_px = cur_rms;
  return true;
}

double ComputeSingleTagAmbiguityZeroAlloc(
    double tag_size_m,
    const std::array<std::array<double, 2>, kTagCornerCount>& corners_px,
    const gpu_apriltags::CameraModel& camera) noexcept {
  std::array<gpu_apriltags::Vec2, kTagCornerCount> norm_corners{};
  for (int i = 0; i < kTagCornerCount; ++i) {
    const auto ray = camera.unproject(corners_px[i][0], corners_px[i][1]);
    norm_corners[i] = {ray[0], ray[1]};
  }
  gpu_apriltags::SE3 seed1, seed2;
  if (!SolveIppeSquareZeroAlloc(norm_corners, tag_size_m, seed1, seed2)) {
    return 0.0;
  }
  const auto obj = gpu_apriltags::tag_object_corners(tag_size_m);
  std::array<gpu_apriltags::SE3, 2> poses{};
  std::array<double, 2> rms{};
  int count = 0;
  for (const auto& seed : {seed1, seed2}) {
    if (!(seed.t[2] > kMinProjectDepthM)) continue;
    gpu_apriltags::SE3 refined;
    double refined_rms = 0.0;
    if (!RefineTagPoseZeroAlloc(seed, obj, corners_px, camera, refined,
                                refined_rms)) {
      continue;
    }
    bool merged = false;
    for (int k = 0; k < count; ++k) {
      const double t_diff = gpu_apriltags::vec3_norm(
          gpu_apriltags::vec3_sub(poses[k].t, refined.t));
      const double r_diff = gpu_apriltags::vec3_norm(gpu_apriltags::log_so3(
          gpu_apriltags::mat3_mul(gpu_apriltags::mat3_transpose(poses[k].R),
                                  refined.R)));
      if (t_diff < kAmbiguityMergeTranslationM &&
          r_diff < kAmbiguityMergeRotationRad) {
        if (refined_rms < rms[k]) {
          poses[k] = refined;
          rms[k] = refined_rms;
        }
        merged = true;
        break;
      }
    }
    if (!merged && count < 2) {
      poses[count] = refined;
      rms[count] = refined_rms;
      ++count;
    }
  }
  if (count < 2) return 0.0;
  const double e1 = std::min(rms[0], rms[1]);
  const double e2 = std::max(rms[0], rms[1]);
  if (e2 > kAmbiguityMinSecondErrorPx) return std::clamp(e1 / e2, 0.0, 1.0);
  return 1.0;
}

class NotifyingCameraSource final : public vision::CameraSource {
 public:
  using FrameHook = std::function<void(const vision::Frame&,
                                       const vision::FrameCallback&)>;
  using ConnectionHook = std::function<void(vision::ConnectionState,
                                            std::string_view,
                                            const vision::ConnectionCallback&)>;

  NotifyingCameraSource(std::unique_ptr<vision::CameraSource> inner,
                        FrameHook on_frame, ConnectionHook on_connection)
      : inner_(std::move(inner)),
        on_frame_(std::move(on_frame)),
        on_connection_(std::move(on_connection)) {}

  std::uint32_t camera_id() const override { return inner_->camera_id(); }
  std::string device_id() const override { return inner_->device_id(); }
  std::string name() const override { return inner_->name(); }
  std::string stable_key() const override { return inner_->stable_key(); }
  std::string usb_port() const override { return inner_->usb_port(); }

  std::vector<vision::CameraMode> SupportedModes() const override {
    return inner_->SupportedModes();
  }
  vision::CameraMode CurrentMode() const override {
    return inner_->CurrentMode();
  }
  vision::CameraMode RequestedMode() const override {
    return inner_->RequestedMode();
  }
  vision::CameraMode NegotiatedMode() const override {
    return inner_->NegotiatedMode();
  }
  bool mode_mismatch() const override { return inner_->mode_mismatch(); }
  bool SetMode(const vision::CameraMode& mode) override {
    return inner_->SetMode(mode);
  }

  vision::CameraControls GetControls() const override {
    return inner_->GetControls();
  }
  bool SetControls(const vision::CameraControls& controls) override {
    return inner_->SetControls(controls);
  }
  vision::ControlCapabilities GetControlCapabilities() const override {
    return inner_->GetControlCapabilities();
  }
  vision::ControlReadback GetActualControls() const override {
    return inner_->GetActualControls();
  }

  void SetFrameCallback(vision::FrameCallback callback) override {
    inner_->SetFrameCallback(
        [cb = std::move(callback), hook = on_frame_](const vision::Frame& f) {
          if (hook) {
            hook(f, cb);
          } else if (cb) {
            cb(f);
          }
        });
  }
  void SetConnectionCallback(vision::ConnectionCallback callback) override {
    inner_->SetConnectionCallback(
        [cb = std::move(callback), hook = on_connection_](
            vision::ConnectionState st, std::string_view reason) {
          if (hook) {
            hook(st, reason, cb);
          } else if (cb) {
            cb(st, reason);
          }
        });
  }

  bool Start() override { return inner_->Start(); }
  void Stop() override { inner_->Stop(); }
  bool IsRunning() const override { return inner_->IsRunning(); }
  bool IsConnected() const override { return inner_->IsConnected(); }
  bool IsRecovering() const override { return inner_->IsRecovering(); }
  bool IsStarting() const override { return inner_->IsStarting(); }
  std::uint64_t dropped_frames() const override {
    return inner_->dropped_frames();
  }
  bool controls_applied() const override { return inner_->controls_applied(); }
  vision::CameraFault fault() const override { return inner_->fault(); }
  std::string fault_message() const override { return inner_->fault_message(); }
  vision::ClockDomain clock_domain() const override {
    return inner_->clock_domain();
  }
  bool shared_clock() const override { return inner_->shared_clock(); }

 private:
  std::unique_ptr<vision::CameraSource> inner_;
  FrameHook on_frame_;
  ConnectionHook on_connection_;
};

}  // namespace

struct CameraNode::Impl {
  struct Core : std::enable_shared_from_this<Core> {
    struct Completed {
      explicit Completed(std::uint64_t stamp = 0)
          : observation(stamp, geometry::Pose2d{}, 0.0, 0.0, 0.0, 0, false),
            capture_ns(stamp) {}
      geometry::PoseObservation observation;
      std::uint64_t capture_ns{0};
      std::uint64_t received_ns{0};
      std::uint32_t visible{0};
      std::uint32_t rejected_range{0};
      bool success{false};
      bool shared_clock{true};
      bool timestamp_valid{true};
    };
    static_assert(std::is_trivially_copyable_v<Completed>);

    struct SimPose6d {
      std::uint64_t sample_time_ns{0};
      double x_m{0.0};
      double y_m{0.0};
      double z_m{0.0};
      double roll_rad{0.0};
      double pitch_rad{0.0};
      double yaw_rad{0.0};
    };
    static_assert(std::is_trivially_copyable_v<SimPose6d>);

    struct SimRequest {
      SimPose6d truth{};
      std::optional<std::uint64_t> visible_tag_mask{};
      std::uint64_t epoch{0};
      std::uint64_t sequence{0};
      std::uint64_t post_seq{0};
    };
    static_assert(std::is_trivially_copyable_v<SimRequest>);

    struct Finished {
      Completed completed;
      std::uint64_t epoch{0};
      bool frame{true};
    };
    static_assert(std::is_trivially_copyable_v<Finished>);

    struct DirectTagObs {
      const vision::FieldTag* tag{nullptr};
      std::array<std::array<double, 2>, 4> corners_px{};
      double range_m{0.0};
    };

    static constexpr std::int64_t kFirstRetryNs = vision::kDefaultFirstRetryNs;
    static constexpr std::int64_t kMaxRetryNs = vision::kDefaultMaxRetryNs;
    static constexpr std::int64_t kFirstFrameTimeoutNs =
        vision::kDefaultFirstFrameTimeoutNs;
    static constexpr std::int64_t kStartupGraceNs =
        vision::kDefaultStartupGraceNs;
    static constexpr std::chrono::milliseconds kShutdownTimeout{1500};

    Core(talos::Node& node, std::optional<vision::FieldLayout> layout_override,
         SourceFactory source_factory,
         std::shared_ptr<vision::DetectorBackend> backend)
        : node_(&node),
          node_name_(node.name()),
          sim_camera_id_(Fnv1a32(node.name())),
          has_custom_source_factory_(static_cast<bool>(source_factory)),
          rasterize_(node.param<bool>("rasterize", false)),
          tag_size_(node.param<double>("tag_size_m", vision::kFrcAprilTagSizeM)),
          camera_id_(node.param<int>("camera.id")),
          device_(node.param<std::string>("camera.device", "")),
          injected_backend_(std::move(backend)) {
      state_.emplace(node.publish<geometry::PoseObservation>("state"));
      status_.emplace(node.publish<vision::VisionStatus>("status"));
      const bool is_recording = device_.starts_with(kRecordingDevicePrefix);
      simulated_ =
          node.simulation() && !has_custom_source_factory_ && !is_recording;
      empty_device_error_ =
          !simulated_ && !has_custom_source_factory_ && device_.empty();

      if (simulated_) {
        truth_.emplace(node.subscribe<geometry::OdometrySample>(
            sim::topics::kState, {.optional = true}));
        chassis_truth_.emplace(node.subscribe<sim::ChassisPose>(
            sim::topics::kChassis, {.optional = true}));
        vision_visibility_.emplace(node.subscribe<sim::VisionVisibility>(
            sim::topics::kVision, {.optional = true}));
      }

      imu_yaw_topic_ = node.param<std::string>("imu_yaw_topic", "");
      use_imu_prior_ =
          node.param<bool>("use_imu_prior", !imu_yaw_topic_.empty());
      imu_yaw_std_rad_ =
          node.param<double>("imu_yaw_std_rad", vision::kDefaultGyroSigmaYawRad);
      imu_max_age_ms_ =
          node.param<double>("imu_max_age_ms", kDefaultImuMaxAgeMs);
      if (use_imu_prior_ && imu_yaw_topic_.empty()) {
        throw std::invalid_argument(
            std::string(node.name()) +
            ": use_imu_prior requires a non-empty imu_yaw_topic");
      }
      if (!std::isfinite(imu_yaw_std_rad_) || imu_yaw_std_rad_ <= 0.0) {
        throw std::invalid_argument(std::string(node.name()) +
                                    ": imu_yaw_std_rad must be finite and positive");
      }
      if (!std::isfinite(imu_max_age_ms_) || imu_max_age_ms_ <= 0.0) {
        throw std::invalid_argument(std::string(node.name()) +
                                    ": imu_max_age_ms must be finite and positive");
      }
      if (use_imu_prior_ && !imu_yaw_topic_.empty()) {
        gyro_history_ = std::make_shared<vision::GyroHistoryBuffer>();
        imu_sub_.emplace(node.subscribe<geometry::OdometrySample>(
            imu_yaw_topic_,
            [history = gyro_history_](const geometry::OdometrySample& sample) {
              if (!std::isfinite(sample.pose().yaw_rad()) ||
                  !std::isfinite(sample.velocity().omega_radps())) {
                return;
              }
              history->AddSample(
                  static_cast<std::int64_t>(sample.sample_time_ns()),
                  sample.pose().yaw_rad(), sample.velocity().omega_radps());
            },
            talos::Wake::kAtDrain, {.optional = true}));
      }

      const auto cam_rec_name = FindStringParam("camera.recording_camera_name");
      const auto top_rec_name = FindStringParam("recording_camera_name");
      recording_camera_name_ =
          cam_rec_name.value_or(top_rec_name.value_or(""));

      if (has_custom_source_factory_) {
        source_factory_ = std::move(source_factory);
      } else if (is_recording && node.simulation()) {
        manual_recorded_ = true;
        source_factory_ = [rec_name = recording_camera_name_](
                              const vision::CameraSourceConfig& cfg) {
          return std::make_unique<RecordedCameraSource>(
              cfg, RecordedCameraSource::Pacing::kManual,
              RecordedCameraSource::HostClock{}, rec_name);
        };
      } else if (is_recording) {
        source_factory_ = [rec_name = recording_camera_name_](
                              const vision::CameraSourceConfig& cfg) {
          return std::make_unique<RecordedCameraSource>(
              cfg, RecordedCameraSource::Pacing::kRealtime,
              RecordedCameraSource::HostClock{}, rec_name);
        };
      } else {
        source_factory_ = CreateRobotCameraSource;
      }

      if (!node.describing() && empty_device_error_) {
        std::fprintf(stderr,
                     "%s: camera.device must be set to a stable device id "
                     "(AVFoundation uniqueID on macOS, /dev/v4l/by-id/... on "
                     "Linux, or recording:<dir>); live capture disabled\n",
                     node_name_.c_str());
      }

    if (!std::isfinite(tag_size_) || tag_size_ <= 0.0) {
      throw std::invalid_argument(std::string(node.name()) +
                                  ": tag_size_m must be finite and positive");
    }

    const std::string layout_path =
        node.param<std::string>("field_layout_path", "");
    if (layout_override.has_value()) {
      layout_ = *layout_override;
      if (!std::isfinite(layout_.length_m) || layout_.length_m <= 0.0 ||
          !std::isfinite(layout_.width_m) || layout_.width_m <= 0.0) {
        throw std::invalid_argument(
            std::string(node.name()) +
            ": field layout must specify finite positive field-dimensions "
            "(length and width)");
      }
      if (layout_.tags.empty()) {
        throw std::invalid_argument(
            std::string(node.name()) +
            ": field layout must contain at least one tag");
      }
    } else {
      if (layout_path.empty()) {
        throw std::invalid_argument(
            std::string(node.name()) +
            ": field_layout_path must be set to a field layout JSON file");
      }
      const std::string resolved =
          ResolveFieldLayoutPath(layout_path, node.config_path());
      LoadValidatedFieldLayout(resolved, tag_size_, &layout_);
    }

    LoadCamera();

    if (simulated_ && sim_timestamp_lag_ns_ > 0) {
      constexpr std::size_t kMargin = 2;
      const auto frames =
          std::ceil(static_cast<long double>(sim_timestamp_lag_ns_) *
                    capture_config_.fps /
                    static_cast<long double>(vision::kNsPerS));
      RequireQueueSize(
          frames + kMargin, "camera.sim_timestamp_lag_us",
          static_cast<long double>(sim_timestamp_lag_ns_) /
              static_cast<long double>(vision::kNsPerUs),
          "delayed observations");
      sim_pending_.resize(static_cast<std::size_t>(frames) + kMargin);
    }

    pixel_std_px_ = node.param<double>("pixel_std_px", pixel_std_px_);
    floor_z_std_m_ = node.param<double>("floor_z_std_m", floor_z_std_m_);
    floor_tilt_std_rad_ =
        node.param<double>("floor_tilt_std_rad", floor_tilt_std_rad_);
    huber_delta_px_ = node.param<double>("huber_delta_px", huber_delta_px_);
    min_xy_std_m_ = node.param<double>("min_xy_std_m", min_xy_std_m_);
    min_yaw_std_rad_ = node.param<double>("min_yaw_std_rad", min_yaw_std_rad_);

    auto require_solver = [&](bool valid, const char* key,
                              const char* problem) {
      if (!valid) {
        throw std::invalid_argument(std::string(node.name()) + ": " + key +
                                    " " + problem);
      }
    };
    require_solver(std::isfinite(pixel_std_px_) && pixel_std_px_ > 0.0,
                   "pixel_std_px", "must be finite and positive");
    require_solver(std::isfinite(floor_z_std_m_) && floor_z_std_m_ > 0.0,
                   "floor_z_std_m", "must be finite and positive");
    require_solver(
        std::isfinite(floor_tilt_std_rad_) && floor_tilt_std_rad_ > 0.0,
        "floor_tilt_std_rad", "must be finite and positive");
    require_solver(std::isfinite(huber_delta_px_) && huber_delta_px_ > 0.0,
                   "huber_delta_px", "must be finite and positive");
    require_solver(std::isfinite(min_xy_std_m_) && min_xy_std_m_ >= 0.0,
                   "min_xy_std_m", "must be finite and nonnegative");
    require_solver(std::isfinite(min_yaw_std_rad_) && min_yaw_std_rad_ >= 0.0,
                   "min_yaw_std_rad", "must be finite and nonnegative");

    rng_.seed(rng_seed_);

    // Support both `detector.backend` (takes precedence) and top-level
    // `backend` (2026-robot vision.toml). Validate both if present.
    const auto det_backend = FindStringParam("detector.backend");
    const auto top_backend = FindStringParam("backend");
    auto is_valid_backend = [](std::string_view name) {
      return name == "auto" || name == "cpu" || name == "metal" ||
             name == "sparse" || name == "esm";
    };
    if (det_backend.has_value()) {
      require_solver(is_valid_backend(*det_backend), "detector.backend",
                     "must be one of auto, cpu, metal, sparse, esm");
    }
    if (top_backend.has_value()) {
      require_solver(is_valid_backend(*top_backend), "backend",
                     "must be one of auto, cpu, metal, sparse, esm");
    }
    const std::string backend_name =
        det_backend.value_or(top_backend.value_or("auto"));
    const std::string family =
        node.param<std::string>("detector.family", "tag36h11");
    const float decimate = static_cast<float>(node.param<double>(
        "detector.decimate", static_cast<double>(vision::kDefaultQuadDecimate)));
    const float sigma = static_cast<float>(node.param<double>(
        "detector.sigma", static_cast<double>(vision::kDefaultQuadSigma)));
    const int threads =
        node.param<int>("detector.threads", kDefaultTalosDetectorThreads);
    const bool refine_edges = node.param<bool>("detector.refine_edges", true);
    const bool refine_photometric_interior =
        node.param<bool>("detector.refine_photometric_interior", false);
    const int hamming_threshold =
        node.param<int>("detector.hamming_threshold", vision::kDefaultMaxHamming);
    const double min_decision_margin = node.param<double>(
        "detector.min_decision_margin", kDefaultTalosMinDecisionMargin);

    require_solver(!family.empty(), "detector.family", "must be non-empty");
    require_solver(std::isfinite(decimate) &&
                       decimate >= vision::kMinQuadDecimate &&
                       decimate <= vision::kMaxQuadDecimate,
                   "detector.decimate", "must be finite in [1, 8]");
    require_solver(
        threads >= vision::kMinCpuThreads && threads <= vision::kMaxCpuThreads,
        "detector.threads", "must be in [1, 16]");
    require_solver(std::isfinite(sigma) && sigma >= vision::kMinQuadSigma &&
                       sigma < vision::kMaxQuadSigma,
                   "detector.sigma", "must be finite in [0, 5)");
    require_solver(hamming_threshold >= vision::kMinHamming &&
                       hamming_threshold <= kMaxTalosHamming,
                   "detector.hamming_threshold", "must be in [0, 2]");
    require_solver(std::isfinite(min_decision_margin) &&
                       min_decision_margin >= vision::kMinDecisionMargin,
                   "detector.min_decision_margin",
                   "must be finite and nonnegative");

    // Read & validate optional recording.* TOML keys; fail closed on
    // recording.enabled = true until FrameRecorder support lands.
    const bool recording_enabled = node.param<bool>("recording.enabled", false);
    const double recording_sample_hz = node.param<double>(
        "recording.sample_hz", kDefaultTalosRecordingSampleHz);
    const double recording_rejected_hz = node.param<double>(
        "recording.rejected_hz", kDefaultTalosRecordingRejectedHz);
    const std::int64_t recording_max_bytes = node.param<std::int64_t>(
        "recording.max_bytes",
        static_cast<std::int64_t>(vision::kDefaultRecordingMaxBytes));
    if (recording_enabled) {
      throw std::invalid_argument(
          std::string(node.name()) +
          ": recording.enabled = true is not yet supported in @talos_vision");
    }
    require_solver(
        std::isfinite(recording_sample_hz) && recording_sample_hz >= 0.0,
        "recording.sample_hz", "must be finite and nonnegative");
    require_solver(
        std::isfinite(recording_rejected_hz) && recording_rejected_hz >= 0.0,
        "recording.rejected_hz", "must be finite and nonnegative");
    require_solver(recording_max_bytes >= 0, "recording.max_bytes",
                   "must be nonnegative");

    pipeline_cfg_.camera_id = static_cast<std::uint32_t>(camera_id_);
    pipeline_cfg_.camera_name = std::string{node.name()};
    pipeline_cfg_.detector.backend = backend_name;
    pipeline_cfg_.detector.family = family;
    pipeline_cfg_.detector.quad_decimate = decimate;
    pipeline_cfg_.detector.quad_sigma = sigma;
    pipeline_cfg_.detector.cpu_threads = threads;
    pipeline_cfg_.detector.refine_edges = refine_edges;
    pipeline_cfg_.detector.refine_photometric_interior =
        refine_photometric_interior;
    pipeline_cfg_.detector.max_hamming = hamming_threshold;
    pipeline_cfg_.detector.min_decision_margin = min_decision_margin;
    pipeline_cfg_.detector.min_tag_px = static_cast<std::uint32_t>(
        std::clamp(std::lround(min_tag_px_), 0L,
                   static_cast<long>(vision::kMaxTagPx)));
    pipeline_cfg_.camera_model = camera_model_;
    pipeline_cfg_.camera_model.readout_time_s =
        simulated_ ? 0.0
                   : static_cast<double>(readout_ns_) * vision::kSecondsPerNs;
    pipeline_cfg_.extrinsics = extrinsics_;
    pipeline_cfg_.layout = layout_;
    pipeline_cfg_.max_tag_range_m = max_range_m_;
    pipeline_cfg_.max_single_tag_ambiguity =
        vision::kDefaultMaxSingleTagAmbiguity;
    pipeline_cfg_.max_reproj_error_px = kDefaultMaxReprojErrorPx;
    pipeline_cfg_.default_corner_sigma_px = pixel_std_px_;
    pipeline_cfg_.mount_angle_std_rad = mount_angle_std_rad_;
    pipeline_cfg_.mount_translation_std_m = mount_translation_std_m_;
    pipeline_cfg_.min_xy_std_m = min_xy_std_m_;
    pipeline_cfg_.min_yaw_std_rad = min_yaw_std_rad_;
    pipeline_cfg_.enforce_calibrated_size = true;
    pipeline_cfg_.calibrated = true;
    pipeline_cfg_.use_floor_constraint_without_imu = true;
    pipeline_cfg_.floor_z_m = vision::kDefaultFloorZM;
    pipeline_cfg_.floor_z_std_m = floor_z_std_m_;
    pipeline_cfg_.floor_tilt_std_rad = floor_tilt_std_rad_;
    pipeline_cfg_.enable_pose_sanity_gates = true;
    pipeline_cfg_.field_margin_m = 0.0;
    pipeline_cfg_.correct_capture_midpoint = true;
    pipeline_cfg_.latency_offset_ms =
        simulated_ ? 0.0
                   : static_cast<double>(latency_offset_ns_) * vision::kMsPerNs;
    pipeline_cfg_.on_thread_start = [](std::string_view) {
      talos::process::ConfigureBackgroundThread();
    };

    const std::string pipeline_stages_json =
        node.param<std::string>("pipeline_stages_json", "");
    if (!pipeline_stages_json.empty()) {
      nlohmann::json parsed;
      try {
        parsed = nlohmann::json::parse(pipeline_stages_json);
      } catch (const std::exception& e) {
        throw std::invalid_argument(
            node_name_ + ": pipeline_stages_json parse error: " + e.what());
      }
      if (!parsed.is_array() || parsed.empty()) {
        throw std::invalid_argument(
            node_name_ +
            ": pipeline_stages_json must be a non-empty JSON array");
      }
      if (parsed.size() > vision::kMaxPipelineStages) {
        throw std::invalid_argument(
            node_name_ + ": pipeline_stages_json exceeds maximum of " +
            std::to_string(vision::kMaxPipelineStages) + " stages");
      }
      std::vector<vision::PipelineStageSpec> specs;
      specs.reserve(parsed.size());
      for (const auto& elem : parsed) {
        vision::PipelineStageSpec spec;
        std::string err;
        if (!vision::PipelineStageSpecFromJson(elem, &spec, &err)) {
          throw std::invalid_argument(node_name_ +
                                      ": pipeline_stages_json: " + err);
        }
        specs.push_back(std::move(spec));
      }
      if (!vision::HasEnabledAprilTagStage(specs)) {
        throw std::invalid_argument(
            node_name_ +
            ": pipeline_stages_json must include at least one enabled "
            "'apriltag' stage");
      }
      pipeline_cfg_.pipeline_stages = std::move(specs);
    }

    {
      constexpr std::size_t kMargin = 2;
      const auto period_s =
          std::chrono::duration<long double>{node.period()}.count();
      const auto frames = std::ceil(2.0L * period_s * capture_config_.fps);
      RequireQueueSize(
          frames + kMargin, "period_us",
          period_s * static_cast<long double>(vision::kUsPerS),
          "queued results");
      finished_.resize(static_cast<std::size_t>(frames) + kMargin);
      collected_.resize(finished_.size());
    }

    if (node.describing()) return;

    if (simulated_ && rasterize_) {
      pixels_.resize(static_cast<std::size_t>(camera_model_.width) *
                     static_cast<std::size_t>(camera_model_.height));
    }
    // Pre-reserve direct-projection scratch so update() allocates nothing.
    direct_obs_.reserve(
        std::max<std::size_t>(layout_.tags.size(), kMinDirectObsReserve));
  }

  void StartWorkers() {
    if (node_ == nullptr || node_->describing()) return;
    if (CanLiveCapture()) {
      InitRunner();
      worker_exited_ = false;
      auto self = shared_from_this();
      worker_ = std::thread([self = std::move(self)]() {
        talos::process::ConfigureBackgroundThread();
        self->Work();
      });
    } else if (simulated_ && rasterize_) {
      worker_exited_ = false;
      auto self = shared_from_this();
      worker_ = std::thread([self = std::move(self)]() {
        talos::process::ConfigureBackgroundThread();
        self->SimWork();
      });
    }
  }

  void Shutdown() {
    stopping_.store(true, std::memory_order_seq_cst);
    {
      std::lock_guard lock(runner_mu_);
      if (runner_) {
        runner_->RequestStop();
      }
    }
    live_wake_seq_.fetch_add(1, std::memory_order_seq_cst);
    live_wake_seq_.notify_one();
    sim_wake_seq_.fetch_add(1, std::memory_order_seq_cst);
    sim_wake_seq_.notify_one();
    if (worker_.joinable()) {
      std::unique_lock lock(exit_mutex_);
      const bool exited = exit_cv_.wait_for(
          lock, kShutdownTimeout, [this] { return worker_exited_; });
      lock.unlock();
      if (exited) {
        worker_.join();
      } else {
        std::fprintf(stderr,
                     "%s: camera worker did not exit within %lld ms; "
                     "detaching wedged worker\n",
                     node_name_.c_str(),
                     static_cast<long long>(kShutdownTimeout.count()));
        worker_.detach();
      }
    }
    std::shared_ptr<vision::CameraRunner> runner;
    {
      std::lock_guard lock(runner_mu_);
      runner = std::move(runner_);
    }
    if (runner) {
      runner->Stop(kRunnerStopTimeoutMs);
    }
    source_factory_ = nullptr;
    // Worker threads hold shared_ptr<Core> (via shared_from_this() in
    // StartWorkers()) and CameraRunner/CameraSource callbacks hold
    // weak_from_this(), so Core and all worker-touched members remain alive
    // until any detached worker exits. talos::Publisher/Subscription handles
    // have trivial destructors (holding only a non-owning Node* + index) and
    // are accessed solely by Update() on the node loop thread, so clearing
    // node_ under publisher_mu_ suffices.
    std::lock_guard pub_lock(publisher_mu_);
    node_ = nullptr;
  }

  bool WaitForSimWorker(std::chrono::milliseconds timeout) {
    const auto target = sim_posted_seq_.load(std::memory_order_acquire);
    std::unique_lock lock(mutex_);
    return sim_idle_.wait_for(lock, timeout, [this, target] {
      return stopping_.load(std::memory_order_acquire) ||
             sim_completed_seq_ >= target;
    });
  }

  bool WaitForLiveWorker(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    return live_idle_.wait_for(lock, timeout, [this] {
      return stopping_.load(std::memory_order_acquire) ||
             (!live_busy_ &&
              live_serviced_ns_ ==
                  worker_now_ns_.load(std::memory_order_acquire) &&
              live_serviced_conn_seq_ ==
                  connection_event_seq_.load(std::memory_order_acquire) &&
              live_serviced_frame_seq_ ==
                  frame_arrival_seq_.load(std::memory_order_acquire));
    });
  }

  void Update() {
    std::lock_guard pub_lock(publisher_mu_);
    if (stopping_.load(std::memory_order_acquire) || node_ == nullptr ||
        !state_.has_value() || !status_.has_value()) {
      return;
    }
    const auto now = node_->now();
    const auto now_ns = static_cast<std::uint64_t>(now.nanos());
    bool worker_stalled = false;
    std::optional<Completed> completed;
    if (truth_.has_value()) {
      const bool chassis_fresh = chassis_truth_.has_value() &&
                                 chassis_truth_->fresh() &&
                                 IsFiniteChassis(chassis_truth_->value());
      const bool odom_fresh = truth_->fresh();
      if (chassis_fresh || odom_fresh) {
        truth_outage_ = false;
        DrainSimPending(now_ns);
        if (rasterize_) CollectSimResults(now_ns);
        const SimPose6d pose = chassis_fresh
                                   ? MakeSimPose6d(chassis_truth_->value())
                                   : MakeSimPose2d(truth_->value());
        if (SimCaptureDue(pose.sample_time_ns)) {
          const auto visible_tag_mask = ResolveVisibleTagMask();
          if (rasterize_) {
            PostSimRequest(pose, visible_tag_mask);
          } else {
            AdmitSimCapture(SimulateDirect(pose, visible_tag_mask), now_ns);
          }
          ++captured_;
        }
        DrainSimPending(now_ns);
      } else {
        processed_ -= sim_pending_count_;
        dropped_ += sim_pending_count_;
        sim_pending_count_ = 0;
        const std::uint64_t last_stamp =
            chassis_truth_.has_value() && chassis_truth_->has_value() &&
                    (!truth_->has_value() ||
                     chassis_truth_->value().sample_time_ns() >=
                         truth_->value().sample_time_ns())
                ? chassis_truth_->value().sample_time_ns()
                : (truth_->has_value() ? truth_->value().sample_time_ns() : 0);
        completed = Completed{last_stamp};
        if (!truth_outage_) {
          ++sim_epoch_;
          ++sim_truth_outage_count_;
          truth_outage_ = true;
        }
      }
    } else if (!CanLiveCapture()) {
      completed = Completed{now_ns};
    } else {
      const std::uint64_t hb_seq =
          worker_heartbeat_seq_.load(std::memory_order_acquire);
      const std::int64_t hb_ns =
          worker_heartbeat_ns_.load(std::memory_order_acquire);
      const bool in_progress =
          worker_in_progress_.load(std::memory_order_acquire);
      const bool has_pending_frame =
          frame_arrival_seq_.load(std::memory_order_acquire) !=
          worker_serviced_frame_seq_.load(std::memory_order_acquire);
      if (pending_since_ns_.has_value() && hb_seq != last_seen_hb_seq_) {
        last_seen_hb_seq_ = hb_seq;
        if (hb_ns >= last_posted_now_ns_ && !in_progress &&
            !has_pending_frame) {
          pending_since_ns_.reset();
        } else {
          pending_since_ns_ = now.nanos();
        }
      }
      worker_now_ns_.store(now.nanos(), std::memory_order_seq_cst);
      last_posted_now_ns_ = now.nanos();
      if (!pending_since_ns_.has_value()) {
        pending_since_ns_ = now.nanos();
      }
      live_wake_seq_.fetch_add(1, std::memory_order_seq_cst);
      live_wake_seq_.notify_one();

      const bool startup_or_recovery_grace =
          source_starting_.load(std::memory_order_acquire) ||
          source_recovering_.load(std::memory_order_acquire);
      const std::int64_t stall_limit_ns = std::max(
          frame_timeout_ns_,
          startup_or_recovery_grace ? kStartupGraceNs : kFirstFrameTimeoutNs);
      worker_stalled =
          pending_since_ns_.has_value() &&
          now.nanos() >= *pending_since_ns_ &&
          (now.nanos() - *pending_since_ns_) >= stall_limit_ns;

      std::size_t collected = 0;
      {
        std::unique_lock lock(mutex_, std::try_to_lock);
        if (lock.owns_lock()) {
          collected = TakeFinished();
          captured_ = runner_captured_.load(std::memory_order_relaxed);
          dropped_ = runner_dropped_.load(std::memory_order_relaxed) +
                     finished_overflow_;
        }
      }
      for (std::size_t i = 0; i < collected; ++i) {
        const auto& result = collected_[i];
        if (result.frame) {
          RecordProcessed(result.completed.capture_ns);
          rejected_range_ += result.completed.rejected_range;
        }
        PublishObservation(result.completed, now_ns);
      }
    }
    if (completed) PublishObservation(*completed, now_ns);
    const bool healthy =
        healthy_ && !empty_device_error_ && !worker_stalled &&
        (simulated_ || connected_.load(std::memory_order_acquire));
    status_->send(vision::VisionStatus{
        captured_,
        processed_,
        dropped_,
        frame_period_us_,
        last_latency_us_,
        rejected_range_,
        visible_,
        healthy,
        reconnects_.load(std::memory_order_relaxed),
        stalls_.load(std::memory_order_relaxed),
        control_failures_.load(std::memory_order_relaxed),
        controls_applied_.load(std::memory_order_relaxed),
        sim_truth_outage_count_,
        stale_timestamp_count_,
        stale_stamps_,
        empty_device_error_,
        worker_stalled,
    });
  }

  bool CanLiveCapture() const noexcept {
    return !simulated_ && (!device_.empty() || has_custom_source_factory_);
  }

  std::optional<double> FindDoubleParam(std::string_view key) const {
    const double a = node_->param<double>(key, 0.0);
    if (a != 0.0) return a;
    const double b = node_->param<double>(key, 1.0);
    if (b != 1.0) return a;
    return std::nullopt;
  }

  std::optional<std::string> FindStringParam(std::string_view key) const {
    const std::string a = node_->param<std::string>(key, "a");
    if (a != "a") return a;
    const std::string b = node_->param<std::string>(key, "b");
    if (b != "b") return a;
    return std::nullopt;
  }

  void LoadValidatedFieldLayout(const std::string& path, double tag_size_m,
                                vision::FieldLayout* out) const {
    std::ifstream in(path);
    if (!in.is_open()) {
      throw std::invalid_argument(node_name_ +
                                  ": field_layout_path: failed to open " +
                                  path);
    }
    std::ostringstream ss;
    ss << in.rdbuf();
    const std::string json_text = ss.str();

    nlohmann::json root;
    try {
      root = nlohmann::json::parse(json_text);
    } catch (const std::exception& e) {
      throw std::invalid_argument(
          node_name_ + ": field_layout_path JSON parse error: " + e.what());
    }
    if (!root.is_object()) {
      throw std::invalid_argument(
          node_name_ + ": field_layout_path root must be a JSON object");
    }

    const nlohmann::json* dims = nullptr;
    if (root.contains("field-dimensions") &&
        root["field-dimensions"].is_object()) {
      dims = &root["field-dimensions"];
    } else if (root.contains("field") && root["field"].is_object()) {
      dims = &root["field"];
    }
    if (dims == nullptr || !dims->contains("length") ||
        !dims->contains("width") || !(*dims)["length"].is_number() ||
        !(*dims)["width"].is_number()) {
      throw std::invalid_argument(
          node_name_ + ": field_layout_path '" + path +
          "' must specify numeric field-dimensions (length and width)");
    }
    const double length_m = (*dims)["length"].get<double>();
    const double width_m = (*dims)["width"].get<double>();
    if (!std::isfinite(length_m) || length_m <= 0.0 ||
        !std::isfinite(width_m) || width_m <= 0.0) {
      throw std::invalid_argument(
          node_name_ + ": field_layout_path '" + path +
          "' field-dimensions length and width must be finite and positive");
    }

    std::string err;
    if (!vision::LoadFieldLayoutFromJson(json_text, tag_size_m, out, &err)) {
      throw std::invalid_argument(node_name_ + ": field_layout_path: " + err);
    }
  }

  static std::string ResolvePathFromConfigOrRunfiles(
      const std::string& raw, const std::string& config_path,
      bool want_directory) {
    namespace fs = std::filesystem;
    std::error_code ec;
    const fs::path p(raw);
    auto exists = [&](const fs::path& candidate) {
      ec.clear();
      return want_directory ? fs::is_directory(candidate, ec)
                            : fs::is_regular_file(candidate, ec);
    };
    if (p.is_absolute()) return raw;

    if (!config_path.empty()) {
      ec.clear();
      const fs::path abs_cfg = fs::absolute(fs::path(config_path), ec);
      const fs::path cfg_dir = (!ec ? abs_cfg : fs::path(config_path))
                                   .lexically_normal()
                                   .parent_path();
      if (!cfg_dir.empty()) {
        const fs::path beside_cfg = cfg_dir / p;
        if (exists(beside_cfg)) return beside_cfg.string();
        const fs::path in_subsystems = cfg_dir / "subsystems" / p;
        if (exists(in_subsystems)) return in_subsystems.string();
        // Walk up ancestors (e.g. main_processor/configuration -> repo root)
        // so repo-relative paths like "main_processor/vision/data/..." resolve
        // regardless of the process working directory.
        fs::path ancestor = cfg_dir;
        for (int depth = 0;
             depth < kMaxConfigAncestorDepth && ancestor.has_parent_path();
             ++depth) {
          const fs::path parent = ancestor.parent_path();
          if (parent == ancestor) break;
          ancestor = parent;
          const fs::path candidate = ancestor / p;
          if (exists(candidate)) return candidate.string();
        }
      }
    }
    if (exists(p)) return p.string();

    for (const char* env_name : {"RUNFILES_DIR", "TEST_SRCDIR"}) {
      const char* root = std::getenv(env_name);
      if (!root || root[0] == '\0') continue;
      const fs::path rf(root);
      const fs::path direct = rf / p;
      if (exists(direct)) return direct.string();
      const fs::path under_main = rf / "_main" / p;
      if (exists(under_main)) return under_main.string();
    }
    return raw;
  }

  static std::string ResolveFieldLayoutPath(const std::string& raw,
                                            const std::string& config_path) {
    return ResolvePathFromConfigOrRunfiles(raw, config_path,
                                           /*want_directory=*/false);
  }

  void EnsurePipeline() {
    if (!pipeline_) {
      pipeline_ = std::make_unique<vision::VisionPipeline>(pipeline_cfg_,
                                                           injected_backend_);
      pipeline_initialized_.store(true, std::memory_order_release);
    }
  }

  void RequireQueueSize(long double slots, const char* key, long double value,
                        const char* what) const {
    if (slots <= static_cast<long double>(kMaxQueuedFrames)) return;
    char message[kQueueErrorBufBytes];
    std::snprintf(message, sizeof(message),
                  ": camera.fps = %.6Lg with %s = %.6Lg needs %.6Lg %s; at "
                  "most %zu",
                  static_cast<long double>(capture_config_.fps), key, value,
                  slots, what, kMaxQueuedFrames);
    throw std::invalid_argument(node_name_ + message);
  }

  bool SimCaptureDue(std::uint64_t stamp) {
    if (!first_sim_capture_ns_) {
      first_sim_capture_ns_ = stamp;
      last_sim_capture_ns_ = stamp;
      return true;
    }
    if (stamp <= last_sim_capture_ns_) return false;
    const auto frame =
        std::floor(static_cast<long double>(stamp - *first_sim_capture_ns_) *
                   capture_config_.fps /
                   static_cast<long double>(vision::kNsPerS));
    if (frame < next_sim_capture_frame_) return false;
    const auto skipped = frame - next_sim_capture_frame_;
    dropped_ += static_cast<std::uint64_t>(std::min(
        skipped, static_cast<long double>(
                     std::numeric_limits<std::uint64_t>::max() - dropped_)));
    next_sim_capture_frame_ = frame + 1;
    last_sim_capture_ns_ = stamp;
    return true;
  }

  static constexpr std::uint32_t Fnv1a32(std::string_view text) noexcept {
    std::uint32_t h = kFnv1a32OffsetBasis;
    for (const char c : text) {
      h ^= static_cast<unsigned char>(c);
      h *= kFnv1a32Prime;
    }
    return h;
  }

  static bool IsFiniteChassis(const sim::ChassisPose& pose) noexcept {
    return std::isfinite(pose.x_m()) && std::isfinite(pose.y_m()) &&
           std::isfinite(pose.z_m()) && std::isfinite(pose.roll_rad()) &&
           std::isfinite(pose.pitch_rad()) && std::isfinite(pose.yaw_rad());
  }

  static SimPose6d MakeSimPose6d(const sim::ChassisPose& pose) noexcept {
    return SimPose6d{
        pose.sample_time_ns(), pose.x_m(),       pose.y_m(),     pose.z_m(),
        pose.roll_rad(),       pose.pitch_rad(), pose.yaw_rad(),
    };
  }

  static SimPose6d MakeSimPose2d(
      const geometry::OdometrySample& truth) noexcept {
    const auto& pose = truth.pose();
    return SimPose6d{
        truth.sample_time_ns(), pose.x_m(), pose.y_m(), 0.0, 0.0, 0.0,
        pose.yaw_rad(),
    };
  }

  static gpu_apriltags::SE3 MakeFieldRobotPose6d(
      const SimPose6d& pose) noexcept {
    gpu_apriltags::SE3 T;
    T.R = gpu_apriltags::mat3_mul(
        RotationZ(pose.yaw_rad),
        gpu_apriltags::mat3_mul(RotationY(pose.pitch_rad),
                                RotationX(pose.roll_rad)));
    T.t = {pose.x_m, pose.y_m, pose.z_m};
    return T;
  }

  static bool TagVisibleInMask(
      std::int32_t tag_id,
      std::optional<std::uint64_t> visible_tag_mask) noexcept {
    if (!visible_tag_mask.has_value()) return true;
    if (tag_id < 1 || tag_id > kMaxTagMaskId) return false;
    return ((*visible_tag_mask >> static_cast<unsigned>(tag_id - 1)) & 1ULL) !=
           0ULL;
  }

  std::optional<std::uint64_t> ResolveVisibleTagMask() const noexcept {
    if (!vision_visibility_.has_value() || !vision_visibility_->fresh()) {
      return std::nullopt;
    }
    const auto& vis = vision_visibility_->value();
    const auto* ids = vis.camera_id();
    const auto* masks = vis.visible_tag_mask();
    if (ids == nullptr || masks == nullptr) return std::nullopt;
    const std::uint32_t count = std::min<std::uint32_t>(
        vis.camera_count(), static_cast<std::uint32_t>(ids->size()));
    for (std::uint32_t i = 0; i < count; ++i) {
      if (ids->Get(i) == sim_camera_id_) {
        return masks->Get(i);
      }
    }
    return std::nullopt;
  }

  static gpu_apriltags::Mat3 RotationX(double a) noexcept {
    const double c = std::cos(a);
    const double s = std::sin(a);
    return {1.0, 0.0, 0.0, 0.0, c, -s, 0.0, s, c};
  }
  static gpu_apriltags::Mat3 RotationY(double a) noexcept {
    const double c = std::cos(a);
    const double s = std::sin(a);
    return {c, 0.0, s, 0.0, 1.0, 0.0, -s, 0.0, c};
  }
  static gpu_apriltags::Mat3 RotationZ(double a) noexcept {
    const double c = std::cos(a);
    const double s = std::sin(a);
    return {c, -s, 0.0, s, c, 0.0, 0.0, 0.0, 1.0};
  }

  void LoadCamera() {
    auto number = [&](const char* key, double fallback) {
      return node_->param<double>(std::string("camera.") + key, fallback);
    };
    auto require = [&](bool valid, const char* key) {
      if (!valid) {
        throw std::invalid_argument(node_name_ + ": invalid " + key);
      }
    };

    // Require explicit camera mount extrinsics: `camera.*` takes precedence
    // over `mount.*`; both are declared and validated if present.
    auto required_mount = [&](const char* leaf) -> double {
      const std::string cam_key = std::string("camera.") + leaf;
      const std::string mount_key = std::string("mount.") + leaf;
      const auto cam_val = FindDoubleParam(cam_key);
      const auto mount_val = FindDoubleParam(mount_key);
      if (cam_val.has_value()) {
        require(std::isfinite(*cam_val), cam_key.c_str());
      }
      if (mount_val.has_value()) {
        require(std::isfinite(*mount_val), mount_key.c_str());
      }
      if (cam_val.has_value()) return *cam_val;
      if (mount_val.has_value()) return *mount_val;
      throw std::invalid_argument(node_name_ + ": missing " + cam_key +
                                  " (or " + mount_key + ")");
    };
    extrinsics_ = {
        required_mount("x_m"),       required_mount("y_m"),
        required_mount("z_m"),       required_mount("roll_rad"),
        required_mount("pitch_rad"), required_mount("yaw_rad"),
    };

    const int width = node_->param<int>(
        "camera.width", static_cast<int>(vision::kDefaultCameraWidthPx));
    const int height = node_->param<int>(
        "camera.height", static_cast<int>(vision::kDefaultCameraHeightPx));
    const double fx = node_->param<double>("camera.fx");
    const double fy = node_->param<double>("camera.fy");
    const double cx = node_->param<double>("camera.cx");
    const double cy = node_->param<double>("camera.cy");
    const std::string dist_model =
        node_->param<std::string>("camera.distortion_model", "brown_conrady");
    const double k1 = number("k1", 0.0);
    const double k2 = number("k2", 0.0);
    const double k3 = number("k3", 0.0);
    const double k4 = number("k4", 0.0);
    const double p1 = number("p1", 0.0);
    const double p2 = number("p2", 0.0);

    max_range_m_ = number("max_range_m", vision::kDefaultMaxTagRangeM);
    min_tag_px_ = number("min_tag_px", kDefaultTalosMinTagPx);
    facing_min_ = number("facing_min", kDefaultFacingMinCos);
    pixel_noise_std_ = number("pixel_noise_std", 0.0);
    sensor_noise_std_gray_ = number("sensor_noise_std_gray", 0.0);
    exposure_gain_std_ = number("exposure_gain_std", 0.0);
    exposure_ms_ = number("exposure_ms", 0.0);
    mount_angle_std_rad_ = number("mount_angle_std_rad", mount_angle_std_rad_);
    mount_translation_std_m_ =
        number("mount_translation_std_m", mount_translation_std_m_);
    const auto seed = node_->param<std::int64_t>("camera.rng_seed", 0);

    auto duration_ns = [&](const char* key) {
      const auto value = number(key, 0.0);
      const auto qualified_key = std::string("camera.") + key;
      require(std::isfinite(value) && value >= 0.0 && value < kMaxDurationParamUs,
              qualified_key.c_str());
      return static_cast<std::uint64_t>(value *
                                        static_cast<double>(vision::kNsPerUs));
    };
    const auto latency_offset_us = number("latency_offset_us", 0.0);
    require(std::isfinite(latency_offset_us) && latency_offset_us >= 0.0 &&
                latency_offset_us <= kMaxLatencyOffsetUs,
            "camera.latency_offset_us");
    latency_offset_ns_ = static_cast<std::uint64_t>(
        latency_offset_us * static_cast<double>(vision::kNsPerUs));
    sim_timestamp_lag_ns_ = duration_ns("sim_timestamp_lag_us");
    readout_ns_ = duration_ns("readout_us");
    const auto timeout_us = number("frame_timeout_us", kDefaultFrameTimeoutUs);
    require(std::isfinite(timeout_us) && timeout_us > 0.0 &&
                timeout_us <= kMaxFrameTimeoutUs,
            "camera.frame_timeout_us");
    frame_timeout_ns_ = static_cast<std::int64_t>(
        timeout_us * static_cast<double>(vision::kNsPerUs));

    require(camera_id_ >= 0 && camera_id_ <= kMaxCameraId, "camera.id");
    require(width >= kMinCameraWidthPx && width <= kMaxCameraWidthPx,
            "camera.width");
    require(height >= kMinCameraHeightPx && height <= kMaxCameraHeightPx,
            "camera.height");
    require(std::isfinite(mount_angle_std_rad_) && mount_angle_std_rad_ >= 0.0,
            "camera.mount_angle_std_rad");
    require(std::isfinite(mount_translation_std_m_) &&
                mount_translation_std_m_ >= 0.0,
            "camera.mount_translation_std_m");
    require(std::isfinite(fx) && fx > 0.0, "camera.fx");
    require(std::isfinite(fy) && fy > 0.0, "camera.fy");
    require(std::isfinite(cx) && cx > 0.0 && cx < width, "camera.cx");
    require(std::isfinite(cy) && cy > 0.0 && cy < height, "camera.cy");
    require(dist_model == "brown_conrady" || dist_model == "pinhole" ||
                dist_model == "none" || dist_model == "kannala_brandt" ||
                dist_model == "fisheye",
            "camera.distortion_model");
    for (const auto& [key, value] : {
             std::pair{"camera.k1", k1},
             std::pair{"camera.k2", k2},
             std::pair{"camera.k3", k3},
             std::pair{"camera.k4", k4},
             std::pair{"camera.p1", p1},
             std::pair{"camera.p2", p2},
             std::pair{"camera.x_m", extrinsics_.x_m},
             std::pair{"camera.y_m", extrinsics_.y_m},
             std::pair{"camera.z_m", extrinsics_.z_m},
             std::pair{"camera.roll_rad", extrinsics_.roll_rad},
             std::pair{"camera.pitch_rad", extrinsics_.pitch_rad},
             std::pair{"camera.yaw_rad", extrinsics_.yaw_rad},
         }) {
      require(std::isfinite(value), key);
    }
    require(std::isfinite(max_range_m_) && max_range_m_ > 0.0,
            "camera.max_range_m");
    require(std::isfinite(min_tag_px_) && min_tag_px_ >= 0.0,
            "camera.min_tag_px");
    require(
        std::isfinite(facing_min_) && facing_min_ >= 0.0 && facing_min_ <= 1.0,
        "camera.facing_min");
    require(std::isfinite(pixel_noise_std_) && pixel_noise_std_ >= 0.0,
            "camera.pixel_noise_std");
    require(
        std::isfinite(sensor_noise_std_gray_) && sensor_noise_std_gray_ >= 0.0,
        "camera.sensor_noise_std_gray");
    require(std::isfinite(exposure_gain_std_) && exposure_gain_std_ >= 0.0,
            "camera.exposure_gain_std");
    require(std::isfinite(exposure_ms_) && exposure_ms_ >= 0.0 &&
                exposure_ms_ < kMaxExposureParamMs,
            "camera.exposure_ms");
    require(seed >= 0, "camera.rng_seed");
    rng_seed_ = static_cast<std::uint64_t>(seed);

    if (dist_model == "kannala_brandt" || dist_model == "fisheye") {
      camera_model_ = gpu_apriltags::CameraModel::make_kannala_brandt(
          fx, fy, cx, cy, width, height, k1, k2, k3, k4);
    } else if (dist_model == "pinhole" || dist_model == "none" ||
               (k1 == 0.0 && k2 == 0.0 && k3 == 0.0 && p1 == 0.0 &&
                p2 == 0.0)) {
      camera_model_ = gpu_apriltags::CameraModel::make_pinhole(fx, fy, cx, cy,
                                                               width, height);
    } else {
      camera_model_ = gpu_apriltags::CameraModel::make_brown_conrady(
          fx, fy, cx, cy, width, height, k1, k2, p1, p2, k3);
    }
    std::string model_err;
    if (!vision::ValidateNonFoldingCameraModel(camera_model_, {}, &model_err)) {
      throw std::invalid_argument(node_name_ + ": invalid camera model: " +
                                  model_err);
    }

    std::string resolved_device = device_;
    if (resolved_device.starts_with(kRecordingDevicePrefix)) {
      const std::string raw_dir =
          resolved_device.substr(kRecordingDevicePrefix.size());
      const std::string resolved_dir = ResolvePathFromConfigOrRunfiles(
          raw_dir, node_->config_path(), /*want_directory=*/true);
      resolved_device = std::string(kRecordingDevicePrefix) + resolved_dir;
    }

    capture_config_.camera_id = static_cast<std::uint32_t>(camera_id_);
    capture_config_.name = node_name_;
    capture_config_.device_path = resolved_device;
    capture_config_.stable_key = resolved_device;
    capture_config_.width = static_cast<std::uint32_t>(width);
    capture_config_.height = static_cast<std::uint32_t>(height);
    capture_config_.controls.exposure_ms = exposure_ms_;
    capture_config_.controls.gain = number("gain", 0.0);
    require(std::isfinite(capture_config_.controls.gain) &&
                capture_config_.controls.gain >= 0.0 &&
                capture_config_.controls.gain < kMaxGainParam,
            "camera.gain");
    capture_config_.controls.auto_exposure =
        node_->param<bool>("camera.auto_exposure", exposure_ms_ == 0.0);
    capture_config_.controls.auto_gain = node_->param<bool>(
        "camera.auto_gain", capture_config_.controls.gain == 0.0);
    capture_config_.fps =
        node_->param<double>("camera.fps", vision::kDefaultCameraFps);
    if (!std::isfinite(capture_config_.fps) || capture_config_.fps <= 0.0) {
      throw std::invalid_argument(node_name_ +
                                  ": camera.fps must be finite and positive");
    }
    capture_config_.on_thread_start = [](std::string_view) {
      talos::process::ConfigureBackgroundThread();
    };

    T_robot_cam_believed_ = extrinsics_.ToRobotFromCamera();
    T_robot_cam_sim_ = T_robot_cam_believed_;

    // Always declare sim_mount_error_* keys so `--describe-only` accepts them
    // in shared configs, while only validating/applying them in simulation.
    constexpr std::array<const char*, kMountErrorDof> kMountErrKeys = {
        "sim_mount_error_x_m",       "sim_mount_error_y_m",
        "sim_mount_error_z_m",       "sim_mount_error_roll_rad",
        "sim_mount_error_pitch_rad", "sim_mount_error_yaw_rad"};
    std::array<double, kMountErrorDof> err{};
    for (std::size_t i = 0; i < err.size(); ++i) {
      err[i] = number(kMountErrKeys[i], 0.0);
      if (simulated_) {
        const std::string qualified = std::string("camera.") + kMountErrKeys[i];
        require(std::isfinite(err[i]), qualified.c_str());
      }
    }
    if (simulated_) {
      // Compose in the mount's NWU frame before the optical-axis mapping.
      gpu_apriltags::SE3 T_opt_to_nwu;
      T_opt_to_nwu.R =
          gpu_apriltags::mat3_transpose(vision::kRotationNwuFromOptical);
      gpu_apriltags::SE3 T_delta_nwu;
      T_delta_nwu.R = gpu_apriltags::mat3_mul(
          RotationZ(err[5]),
          gpu_apriltags::mat3_mul(RotationY(err[4]), RotationX(err[3])));
      T_delta_nwu.t = {err[0], err[1], err[2]};
      gpu_apriltags::SE3 T_nwu_to_opt;
      T_nwu_to_opt.R = vision::kRotationNwuFromOptical;
      T_robot_cam_sim_ = T_robot_cam_believed_.compose(T_opt_to_nwu)
                             .compose(T_delta_nwu)
                             .compose(T_nwu_to_opt);
    }
  }

  // Zero-allocation direct-projection simulator + FP64 Huber SE(3) LM solver.
  // Runs inline inside update() when rasterize = false; deterministic and
  // allocation-free once direct_obs_ is reserved at construction.
  Completed SimulateDirect(const SimPose6d& truth,
                           std::optional<std::uint64_t> visible_tag_mask) {
    Completed out{truth.sample_time_ns};
    out.success = true;

    const auto T_field_robot_true = MakeFieldRobotPose6d(truth);
    const auto T_field_cam_true = T_field_robot_true.compose(T_robot_cam_sim_);
    const auto T_cam_field_true = T_field_cam_true.inverse();

    const double W = static_cast<double>(camera_model_.width);
    const double H = static_cast<double>(camera_model_.height);
    const double physical_max_range =
        std::max(kMinSimPhysicalMaxRangeM, max_range_m_);
    std::normal_distribution<double> px_noise(0.0, pixel_noise_std_);

    direct_obs_.clear();
    std::uint32_t range_rejected = 0;

    for (const auto& tag : layout_.tags) {
      if (!TagVisibleInMask(tag.id, visible_tag_mask)) continue;
      const auto T_cam_at = T_cam_field_true.compose(tag.T_field_tag_at);
      const double z = T_cam_at.t[2];
      const double range = gpu_apriltags::vec3_norm(T_cam_at.t);
      if (z <= kMinSimTagRangeM || range < kMinSimTagRangeM ||
          range > physical_max_range) {
        continue;
      }

      const gpu_apriltags::Vec3 tag_z_in_cam = {T_cam_at.R[2], T_cam_at.R[5],
                                                T_cam_at.R[8]};
      const gpu_apriltags::Vec3 ray_dir =
          gpu_apriltags::vec3_scale(T_cam_at.t, 1.0 / range);
      const double facing = gpu_apriltags::vec3_dot(tag_z_in_cam, ray_dir);
      if (facing < facing_min_) continue;

      const auto obj_corners =
          gpu_apriltags::tag_object_corners(tag.tag_size_m);
      std::array<std::array<double, 2>, kTagCornerCount> corners_px{};
      bool all_in = true;
      for (int c = 0; c < kTagCornerCount; ++c) {
        const auto p_cam = T_cam_at.transform_point(obj_corners[c]);
        if (p_cam[2] <= kMinSimCornerDepthM) {
          all_in = false;
          break;
        }
        const auto pr = camera_model_.project(p_cam);
        if (!pr.valid || pr.u < 0.0 || pr.u >= W || pr.v < 0.0 || pr.v >= H) {
          all_in = false;
          break;
        }
        double u = pr.u;
        double v = pr.v;
        if (pixel_noise_std_ > 0.0) {
          u += px_noise(rng_);
          v += px_noise(rng_);
        }
        corners_px[c] = {u, v};
      }
      if (!all_in) continue;

      double max_edge = 0.0;
      for (int c = 0; c < kTagCornerCount; ++c) {
        const int nxt = (c + 1) % kTagCornerCount;
        max_edge = std::max(max_edge,
                            std::hypot(corners_px[nxt][0] - corners_px[c][0],
                                       corners_px[nxt][1] - corners_px[c][1]));
      }
      if (max_edge < min_tag_px_) continue;

      if (range > max_range_m_) {
        ++range_rejected;
        continue;
      }
      direct_obs_.push_back(DirectTagObs{&tag, corners_px, range});
    }

    out.rejected_range = range_rejected;
    out.visible = static_cast<std::uint32_t>(direct_obs_.size());
    if (direct_obs_.empty()) return out;

    if (direct_obs_.size() == 1) {
      const double ambiguity = ComputeSingleTagAmbiguityZeroAlloc(
          direct_obs_[0].tag->tag_size_m, direct_obs_[0].corners_px,
          camera_model_);
      if (ambiguity > pipeline_cfg_.max_single_tag_ambiguity) {
        out.visible = 0;
        return out;
      }
    }

    // Seed from camera optical pose composed with the believed mount so any
    // sim_mount_error_* produces the exact physical observation bias.
    gpu_apriltags::SE3 T =
        T_field_cam_true.compose(T_robot_cam_believed_.inverse());
    const auto T_cam_robot = T_robot_cam_believed_.inverse();

    const double inv_px_var = 1.0 / (pixel_std_px_ * pixel_std_px_);
    const double inv_z_var = 1.0 / (floor_z_std_m_ * floor_z_std_m_);
    const double inv_tilt_var =
        1.0 / (floor_tilt_std_rad_ * floor_tilt_std_rad_);

    const bool apply_floor_prior = (direct_obs_.size() == 1);
    auto evaluate_cost = [&](const gpu_apriltags::SE3& cand,
                             double* reproj_rms_out) -> double {
      const auto T_cam_field = T_cam_robot.compose(cand.inverse());
      double cost = 0.0;
      double sum_sq_px = 0.0;
      int corner_count = 0;
      for (const auto& obs : direct_obs_) {
        const auto obj = gpu_apriltags::tag_object_corners(obs.tag->tag_size_m);
        for (int c = 0; c < kTagCornerCount; ++c) {
          const auto p_f = obs.tag->T_field_tag_at.transform_point(obj[c]);
          const auto p_c = T_cam_field.transform_point(p_f);
          const auto pr = camera_model_.project(p_c);
          if (!pr.valid) return std::numeric_limits<double>::infinity();
          const double ru = pr.u - obs.corners_px[c][0];
          const double rv = pr.v - obs.corners_px[c][1];
          const double r2 = ru * ru + rv * rv;
          sum_sq_px += r2;
          ++corner_count;
          const double r = std::sqrt(r2);
          if (r <= huber_delta_px_) {
            cost += 0.5 * r2 * inv_px_var;
          } else {
            cost += huber_delta_px_ * (r - 0.5 * huber_delta_px_) * inv_px_var;
          }
        }
      }
      if (apply_floor_prior) {
        const double rz = cand.t[2];
        const double rtx = cand.R[2];
        const double rty = cand.R[5];
        cost += 0.5 *
                (rz * rz * inv_z_var + (rtx * rtx + rty * rty) * inv_tilt_var);
      }
      if (reproj_rms_out) {
        *reproj_rms_out = corner_count > 0 ? std::sqrt(sum_sq_px / corner_count)
                                           : kFallbackInvalidRmsPx;
      }
      return cost;
    };

    double current_rms = 0.0;
    double current_cost = evaluate_cost(T, &current_rms);
    if (!std::isfinite(current_cost)) return out;

    double lambda = kLmInitialLambda;
    gpu_apriltags::Mat6 H_final = gpu_apriltags::mat6_zero();

    for (int iter = 0; iter < kDirectSolveMaxIters; ++iter) {
      gpu_apriltags::Mat6 H = gpu_apriltags::mat6_zero();
      gpu_apriltags::Vec6 g = {0.0, 0.0, 0.0, 0.0, 0.0, 0.0};

      const auto R_cf = gpu_apriltags::mat3_mul(
          T_cam_robot.R, gpu_apriltags::mat3_transpose(T.R));
      const auto T_cam_field = T_cam_robot.compose(T.inverse());

      bool proj_ok = true;
      for (const auto& obs : direct_obs_) {
        const auto obj = gpu_apriltags::tag_object_corners(obs.tag->tag_size_m);
        for (int c = 0; c < kTagCornerCount; ++c) {
          const auto p_f = obs.tag->T_field_tag_at.transform_point(obj[c]);
          const auto p_c = T_cam_field.transform_point(p_f);
          const auto pj = camera_model_.project_with_jacobian(p_c);
          if (!pj.valid) {
            proj_ok = false;
            break;
          }
          const double ru = pj.u - obs.corners_px[c][0];
          const double rv = pj.v - obs.corners_px[c][1];
          const double r = std::hypot(ru, rv);
          const double w =
              (r > huber_delta_px_ ? (huber_delta_px_ / r) : 1.0) * inv_px_var;

          const gpu_apriltags::Vec3 q = gpu_apriltags::vec3_sub(p_f, T.t);
          const gpu_apriltags::Mat3 R_cf_skew_q =
              gpu_apriltags::mat3_mul(R_cf, gpu_apriltags::skew(q));

          // 2x6 Jacobian J = J_proj * [-R_cf, R_cf * skew(q)]
          std::array<double, kSe3Dof> ju{};
          std::array<double, kSe3Dof> jv{};
          for (int k = 0; k < kVec3Dim; ++k) {
            ju[k] = -(pj.jacobian[0] * R_cf[0 * kVec3Dim + k] +
                      pj.jacobian[1] * R_cf[1 * kVec3Dim + k] +
                      pj.jacobian[2] * R_cf[2 * kVec3Dim + k]);
            jv[k] = -(pj.jacobian[3] * R_cf[0 * kVec3Dim + k] +
                      pj.jacobian[4] * R_cf[1 * kVec3Dim + k] +
                      pj.jacobian[5] * R_cf[2 * kVec3Dim + k]);
            ju[kVec3Dim + k] = pj.jacobian[0] * R_cf_skew_q[0 * kVec3Dim + k] +
                               pj.jacobian[1] * R_cf_skew_q[1 * kVec3Dim + k] +
                               pj.jacobian[2] * R_cf_skew_q[2 * kVec3Dim + k];
            jv[kVec3Dim + k] = pj.jacobian[3] * R_cf_skew_q[0 * kVec3Dim + k] +
                               pj.jacobian[4] * R_cf_skew_q[1 * kVec3Dim + k] +
                               pj.jacobian[5] * R_cf_skew_q[2 * kVec3Dim + k];
          }
          for (int a = 0; a < kSe3Dof; ++a) {
            g[a] += w * (ju[a] * ru + jv[a] * rv);
            for (int b = a; b < kSe3Dof; ++b) {
              const double v = w * (ju[a] * ju[b] + jv[a] * jv[b]);
              H[a * kSe3Dof + b] += v;
              if (a != b) H[b * kSe3Dof + a] += v;
            }
          }
        }
        if (!proj_ok) break;
      }
      if (!proj_ok) return out;

      // Floor prior (single-tag only, matching VisionPipeline::ProcessFrame):
      // z ~ 0, R[:,2] ~ [0, 0, 1].
      if (apply_floor_prior) {
        H[2 * kSe3Dof + 2] += inv_z_var;
        g[2] += inv_z_var * T.t[2];

        const double uz0 = T.R[2];
        const double uz1 = T.R[5];
        const double uz2 = T.R[8];
        const std::array<double, kSe3Dof> jtx = {0.0, 0.0, 0.0, 0.0, uz2, -uz1};
        const std::array<double, kSe3Dof> jty = {0.0, 0.0, 0.0, -uz2, 0.0, uz0};
        for (int a = kVec3Dim; a < kSe3Dof; ++a) {
          g[a] += inv_tilt_var * (jtx[a] * uz0 + jty[a] * uz1);
          for (int b = a; b < kSe3Dof; ++b) {
            const double v = inv_tilt_var * (jtx[a] * jtx[b] + jty[a] * jty[b]);
            H[a * kSe3Dof + b] += v;
            if (a != b) H[b * kSe3Dof + a] += v;
          }
        }
      }
      H_final = H;

      gpu_apriltags::Mat6 H_damped = H;
      for (int i = 0; i < kSe3Dof; ++i) {
        H_damped[i * kSe3Dof + i] +=
            lambda * std::max(H[i * kSe3Dof + i], kLmDiagFloor);
      }
      gpu_apriltags::Vec6 neg_g{};
      for (int i = 0; i < kSe3Dof; ++i) neg_g[i] = -g[i];
      gpu_apriltags::Vec6 step{};
      if (!gpu_apriltags::cholesky_solve_6x6(H_damped, neg_g, step)) {
        lambda *= kLmRejectScale;
        if (lambda > kLmMaxLambda) break;
        continue;
      }
      const double step_norm =
          std::sqrt(step[0] * step[0] + step[1] * step[1] + step[2] * step[2] +
                    step[3] * step[3] + step[4] * step[4] + step[5] * step[5]);
      if (!std::isfinite(step_norm)) break;

      gpu_apriltags::SE3 cand = T;
      cand.t[0] += step[0];
      cand.t[1] += step[1];
      cand.t[2] += step[2];
      cand.R = gpu_apriltags::project_to_so3(gpu_apriltags::mat3_mul(
          gpu_apriltags::exp_so3({step[3], step[4], step[5]}), T.R));

      double cand_rms = 0.0;
      const double cand_cost = evaluate_cost(cand, &cand_rms);
      if (std::isfinite(cand_cost) && cand_cost <= current_cost + kLmCostTol) {
        T = cand;
        current_cost = cand_cost;
        current_rms = cand_rms;
        lambda = std::max(lambda * kLmAcceptScale, kLmMinLambda);
        if (step_norm < kLmStepConvergenceTol) break;
      } else {
        lambda = std::min(lambda * kLmRejectScale, kLmMaxLambda);
      }
    }

    if (!std::isfinite(current_rms) || current_rms > kDefaultMaxReprojErrorPx) {
      return out;
    }

    const double x = T.t[0];
    const double y = T.t[1];
    const double z = T.t[2];
    const double yaw = std::atan2(T.R[3], T.R[0]);
    const double cos_tilt = std::clamp(T.R[8], -1.0, 1.0);
    const double tilt_rad = std::acos(cos_tilt);
    const bool out_of_bounds = !layout_.IsPointInsideField(x, y);
    const bool failed_sanity_gates =
        pipeline_cfg_.enable_pose_sanity_gates &&
        ((pipeline_cfg_.max_robot_z_m > 0.0 &&
          std::abs(z - pipeline_cfg_.floor_z_m) >
              pipeline_cfg_.max_robot_z_m) ||
         (pipeline_cfg_.max_robot_tilt_rad > 0.0 &&
          tilt_rad > pipeline_cfg_.max_robot_tilt_rad));
    if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
        !std::isfinite(yaw) || !std::isfinite(tilt_rad) || out_of_bounds ||
        failed_sanity_gates) {
      return out;
    }

    const auto cov = gpu_apriltags::invert_fim_6x6(H_final);
    double mean_range = 0.0;
    for (const auto& obs : direct_obs_) mean_range += obs.range_m;
    mean_range /= static_cast<double>(direct_obs_.size());

    const double mount_xy_var =
        mount_translation_std_m_ * mount_translation_std_m_ +
        (mean_range * mount_angle_std_rad_) *
            (mean_range * mount_angle_std_rad_);
    const double mount_yaw_var = mount_angle_std_rad_ * mount_angle_std_rad_;

    const double x_std = std::max(
        min_xy_std_m_,
        std::sqrt(std::max(0.0, cov[0 * kSe3Dof + 0]) + mount_xy_var));
    const double y_std = std::max(
        min_xy_std_m_,
        std::sqrt(std::max(0.0, cov[1 * kSe3Dof + 1]) + mount_xy_var));
    const double yaw_std = std::max(
        min_yaw_std_rad_,
        std::sqrt(std::max(0.0, cov[5 * kSe3Dof + 5]) + mount_yaw_var));
    if (!std::isfinite(x_std) || !(x_std > 0.0) || !std::isfinite(y_std) ||
        !(y_std > 0.0) || !std::isfinite(yaw_std) || !(yaw_std > 0.0)) {
      return out;
    }

    out.observation = geometry::PoseObservation{
        truth.sample_time_ns,
        geometry::Pose2d{x, y, yaw},
        x_std,
        y_std,
        yaw_std,
        static_cast<std::uint32_t>(direct_obs_.size()),
        true};
    return out;
  }

  Completed BuildCompletedFromResult(const vision::FrameResult& res,
                                     std::uint64_t capture_ns,
                                     std::uint64_t received_ns,
                                     bool shared_clock, bool timestamp_valid,
                                     bool size_rejected) const {
    if (size_rejected) {
      Completed dropped{capture_ns};
      dropped.received_ns = received_ns;
      dropped.shared_clock = shared_clock;
      dropped.timestamp_valid = timestamp_valid;
      return dropped;
    }

    Completed out{capture_ns};
    out.received_ns = received_ns;
    out.success = res.success;
    out.shared_clock = shared_clock;
    out.timestamp_valid = timestamp_valid;

    std::uint32_t visible = 0;
    std::uint32_t range_rejected = 0;
    for (const auto& t : res.tags) {
      if (t.valid) {
        ++visible;
      } else if (t.reject_reason == "range") {
        ++range_rejected;
      }
    }
    out.visible = visible;
    out.rejected_range = range_rejected;

    const auto& p = res.pose;
    const bool in_bounds =
        layout_.IsPointInsideField(p.pose_2d.x_m, p.pose_2d.y_m);
    const bool pose_ok =
        res.success && p.valid && res.pose_trust != "high_ambiguity" &&
        std::isfinite(p.pose_2d.x_m) && std::isfinite(p.pose_2d.y_m) &&
        std::isfinite(p.pose_2d.yaw_rad) && std::isfinite(p.reproj_rms_px) &&
        p.reproj_rms_px <= kDefaultMaxReprojErrorPx &&
        std::isfinite(p.x_std_m) && p.x_std_m > 0.0 &&
        std::isfinite(p.y_std_m) && p.y_std_m > 0.0 &&
        std::isfinite(p.yaw_std_rad) && p.yaw_std_rad > 0.0 && in_bounds;
    if (pose_ok) {
      out.observation = geometry::PoseObservation{
          capture_ns,
          geometry::Pose2d{p.pose_2d.x_m, p.pose_2d.y_m, p.pose_2d.yaw_rad},
          p.x_std_m,
          p.y_std_m,
          p.yaw_std_rad,
          p.tag_count,
          true};
    }
    return out;
  }

  Completed Process(const vision::Frame& frame) {
    EnsurePipeline();
    const auto size_rejected_before = pipeline_->frame_size_rejected_count();
    vision::FrameResult res;
    {
      struct CaptureGuard {
        std::uint64_t prev;
        explicit CaptureGuard(std::uint64_t cur)
            : prev(t_current_detect_capture_ns) {
          t_current_detect_capture_ns = cur;
        }
        ~CaptureGuard() { t_current_detect_capture_ns = prev; }
      } guard(static_cast<std::uint64_t>(
          std::max<std::int64_t>(0, frame.capture_time_ns())));
      std::optional<gpu_apriltags::ImuPrior> imu_prior;
      if (gyro_history_) {
        const std::int64_t midpoint_ns = vision::ComputeEffectiveCaptureNs(
            frame, pipeline_cfg_.camera_model.readout_time_s,
            pipeline_cfg_.latency_offset_ms,
            pipeline_cfg_.correct_capture_midpoint);
        if (midpoint_ns >= 0) {
          imu_prior = gyro_history_->Interpolate(
              midpoint_ns,
              static_cast<std::int64_t>(imu_max_age_ms_ *
                                        static_cast<double>(vision::kNsPerMs)),
              imu_yaw_std_rad_, floor_tilt_std_rad_, vision::kDefaultFloorZM,
              floor_z_std_m_);
        }
      }
      res = pipeline_->ProcessFrame(
          frame, imu_prior.has_value() ? &*imu_prior : nullptr);
    }

    const bool shared_clock = (frame.metadata().clock_domain ==
                               vision::ClockDomain::kHostMonotonic);
    const std::uint64_t capture_ns =
        static_cast<std::uint64_t>(std::max<std::int64_t>(0, res.capture_time_ns));
    const bool size_rejected =
        pipeline_->frame_size_rejected_count() > size_rejected_before;
    return BuildCompletedFromResult(res, capture_ns, 0, shared_clock, true,
                                    size_rejected);
  }

  // Worker-only raster simulation.
  Completed SimulateRaster(const SimPose6d& truth,
                           std::optional<std::uint64_t> visible_tag_mask,
                           std::uint64_t sequence) {
    const auto T_field_robot_true = MakeFieldRobotPose6d(truth);
    // Shift T_field_robot so T_sim_robot * extrinsics_.ToRobotFromCamera()
    // equals T_field_robot_true * T_robot_cam_sim_.
    const auto T_sim_robot = T_field_robot_true.compose(T_robot_cam_sim_)
                                 .compose(T_robot_cam_believed_.inverse());

    vision::SyntheticRenderOptions opts;
    opts.noise_sigma = sensor_noise_std_gray_;
    opts.rng_seed = rng_();
    opts.min_range_m = kMinSimTagRangeM;
    opts.max_range_m = std::max(kMinSimPhysicalMaxRangeM, max_range_m_);
    opts.min_facing_cos = facing_min_;
    // Allow grazing tags to render and let the detector/pipeline filter them.
    opts.min_tag_edge_px = kSimRasterMinTagEdgePx;
    opts.visible_tag_mask = visible_tag_mask;

    vision::RenderFieldTagsGray8(layout_, camera_model_, extrinsics_,
                                 T_sim_robot, pixels_, opts);
    if (exposure_gain_std_ > 0.0) {
      std::normal_distribution<double> gain_dist(1.0, exposure_gain_std_);
      const double g = std::clamp(gain_dist(rng_), kMinSimExposureGain,
                                  kMaxSimExposureGain);
      for (std::uint8_t& px : pixels_) {
        px = static_cast<std::uint8_t>(std::clamp(
            std::lround(static_cast<double>(px) * g), 0L, kMaxGray8Value));
      }
    }

    vision::FrameMetadata meta;
    meta.camera_id = static_cast<std::uint32_t>(camera_id_);
    meta.session_id = 1;
    meta.sequence_number = sequence;
    meta.capture_time_ns = static_cast<std::int64_t>(truth.sample_time_ns);
    meta.raw_timestamp_ns = meta.capture_time_ns;
    meta.width = static_cast<std::uint32_t>(camera_model_.width);
    meta.height = static_cast<std::uint32_t>(camera_model_.height);
    meta.stride = meta.width;
    meta.format = vision::PixelFormat::kGray8;
    meta.timestamp_kind = vision::TimestampKind::kExposure;

    const auto frame =
        vision::Frame::Borrowed(meta, pixels_.data(), pixels_.size());
    return Process(frame);
  }

  void AdmitSimCapture(const Completed& capture, std::uint64_t now_ns) {
    RecordProcessed(capture.capture_ns);
    rejected_range_ += capture.rejected_range;
    if (sim_pending_.empty()) {
      PublishObservation(capture, now_ns);
      return;
    }
    if (sim_pending_count_ == sim_pending_.size()) {
      sim_pending_head_ = (sim_pending_head_ + 1) % sim_pending_.size();
      --sim_pending_count_;
      --processed_;
      ++dropped_;
    }
    sim_pending_[(sim_pending_head_ + sim_pending_count_) %
                 sim_pending_.size()] = capture;
    ++sim_pending_count_;
  }

  void PostSimRequest(const SimPose6d& truth,
                      std::optional<std::uint64_t> visible_tag_mask) {
    const auto post_seq = sim_next_post_seq_++;
    sim_request_slots_[sim_write_slot_] = SimRequest{
        truth, visible_tag_mask, sim_epoch_, captured_ + 1, post_seq};
    const auto next = static_cast<std::uint8_t>(
        (sim_write_slot_ << kSimSlotShift) | kSimReadyBit);
    const auto prev = sim_ready_.exchange(next, std::memory_order_seq_cst);
    sim_write_slot_ = prev >> kSimSlotShift;
    if ((prev & kSimReadyBit) != 0) ++dropped_;
    sim_posted_seq_.store(post_seq, std::memory_order_release);
    sim_wake_seq_.fetch_add(1, std::memory_order_seq_cst);
    sim_wake_seq_.notify_one();
  }

  void PushFinished(const Finished& result) {
    if (finished_count_ == finished_.size()) {
      if (finished_[finished_head_].frame) {
        ++finished_overflow_;
      }
      finished_head_ = (finished_head_ + 1) % finished_.size();
      --finished_count_;
    }
    finished_[(finished_head_ + finished_count_) % finished_.size()] = result;
    ++finished_count_;
  }

  std::size_t TakeFinished() {
    const auto count = finished_count_;
    for (std::size_t i = 0; i < count; ++i) {
      collected_[i] = finished_[(finished_head_ + i) % finished_.size()];
    }
    finished_head_ = (finished_head_ + count) % finished_.size();
    finished_count_ = 0;
    return count;
  }

  void CollectSimResults(std::uint64_t now_ns) {
    std::size_t collected = 0;
    {
      std::unique_lock lock(mutex_, std::try_to_lock);
      if (!lock.owns_lock()) return;
      collected = TakeFinished();
      dropped_ += std::exchange(finished_overflow_, 0);
    }
    for (std::size_t i = 0; i < collected; ++i) {
      const auto& result = collected_[i];
      const auto capture_ns = result.completed.capture_ns;
      if (result.epoch != sim_epoch_ ||
          (capture_ns <= now_ns &&
           now_ns - capture_ns >
               static_cast<std::uint64_t>(frame_timeout_ns_))) {
        ++dropped_;
        continue;
      }
      AdmitSimCapture(result.completed, now_ns);
    }
  }

  void SimWork() {
    struct ExitGuard {
      Core* self;
      ~ExitGuard() {
        {
          std::lock_guard lock(self->exit_mutex_);
          self->worker_exited_ = true;
        }
        self->exit_cv_.notify_all();
      }
    } exit_guard{this};
    while (true) {
      if (stopping_.load(std::memory_order_seq_cst)) break;
      const auto seen_wake = sim_wake_seq_.load(std::memory_order_seq_cst);
      const auto prev = sim_ready_.exchange(
          static_cast<std::uint8_t>(sim_read_slot_ << kSimSlotShift),
          std::memory_order_seq_cst);
      sim_read_slot_ = prev >> kSimSlotShift;
      if ((prev & kSimReadyBit) == 0) {
        if (stopping_.load(std::memory_order_seq_cst)) break;
        sim_wake_seq_.wait(seen_wake, std::memory_order_seq_cst);
        continue;
      }
      const SimRequest request = sim_request_slots_[sim_read_slot_];
      Completed result;
      try {
        result = SimulateRaster(request.truth, request.visible_tag_mask,
                                request.sequence);
      } catch (const std::exception&) {
        result = Completed{request.truth.sample_time_ns};
      }
      {
        std::lock_guard lock(mutex_);
        PushFinished(Finished{result, request.epoch, true});
        sim_completed_seq_ = request.post_seq;
      }
      sim_idle_.notify_all();
    }
    sim_idle_.notify_all();
  }

  void RecordProcessed(std::uint64_t capture_ns) {
    if (period_samples_ == 0) first_capture_ns_ = capture_ns;
    ++period_samples_;
    ++processed_;
    frame_period_us_ =
        period_samples_ > 1 && capture_ns >= first_capture_ns_
            ? (capture_ns - first_capture_ns_) / (period_samples_ - 1) /
                  static_cast<std::uint64_t>(vision::kNsPerUs)
            : 0;
  }

  void DrainSimPending(std::uint64_t now_ns) {
    while (sim_pending_count_ > 0) {
      const auto& capture = sim_pending_[sim_pending_head_];
      const auto delivery_ns =
          CorrectCaptureTimestamp(capture.capture_ns, 0, sim_timestamp_lag_ns_);
      if (delivery_ns && *delivery_ns > now_ns) break;
      PublishObservation(capture, now_ns);
      sim_pending_head_ = (sim_pending_head_ + 1) % sim_pending_.size();
      --sim_pending_count_;
    }
  }

  void PublishObservation(const Completed& completed, std::uint64_t now_ns) {
    const std::optional<std::uint64_t> stamp =
        simulated_
            ? CorrectCaptureTimestamp(completed.capture_ns, latency_offset_ns_,
                                      sim_timestamp_lag_ns_)
            : (completed.timestamp_valid
                   ? std::optional<std::uint64_t>{completed.capture_ns}
                   : std::nullopt);
    const bool timestamp_valid =
        stamp && (!completed.shared_clock || *stamp <= now_ns);
    const std::uint64_t age_ns =
        timestamp_valid
            ? (completed.shared_clock
                   ? now_ns - *stamp
                   : (now_ns >= completed.received_ns
                          ? now_ns - completed.received_ns
                          : 0))
            : 0;
    const bool stale = !simulated_ && timestamp_valid &&
                       age_ns > static_cast<std::uint64_t>(frame_timeout_ns_);
    if (stale) ++stale_timestamp_count_;
    stale_stamps_ = stale;
    const auto& observation = completed.observation;
    last_latency_us_ = age_ns / static_cast<std::uint64_t>(vision::kNsPerUs);
    visible_ = completed.visible;
    healthy_ = completed.success;
    if (!state_.has_value()) return;
    state_->send(geometry::PoseObservation{
        stamp.value_or(0), observation.pose(), observation.x_std_m(),
        observation.y_std_m(), observation.yaw_std_rad(),
        observation.tag_count(),
        observation.valid() && timestamp_valid && !stale});
  }

  void ReportConnection(vision::ConnectionState state,
                        std::string_view reason) {
    std::lock_guard lock(connection_mutex_);
    if (logged_connection_ == state) return;
    logged_connection_ = state;
    const auto name = vision::ConnectionStateToString(state);
    std::fprintf(stderr, "%s: camera %.*s%s%.*s\n", node_name_.c_str(),
                 static_cast<int>(name.size()), name.data(),
                 reason.empty() ? "" : ": ", static_cast<int>(reason.size()),
                 reason.data());
  }

  void PulseWorkerHeartbeat(std::int64_t ns, bool in_progress) noexcept {
    worker_in_progress_.store(in_progress, std::memory_order_release);
    worker_heartbeat_ns_.store(ns, std::memory_order_release);
    worker_heartbeat_seq_.fetch_add(1, std::memory_order_acq_rel);
  }

  Completed ConvertRunnerUpdate(const vision::CameraRunnerUpdate& u,
                                bool size_rejected) const {
    std::uint64_t capture_ns = 0;
    bool timestamp_valid = false;
    if (u.frame && u.frame->capture_time_ns() >= 0) {
      const std::uint64_t eff_readout_ns =
          u.frame->readout_ns() > 0 ? u.frame->readout_ns() : readout_ns_;
      const std::uint64_t applied_lat_ns = static_cast<std::uint64_t>(
          std::llround(std::clamp(pipeline_cfg_.latency_offset_ms, 0.0,
                                  vision::kMaxLatencyOffsetMs) *
                       static_cast<double>(vision::kNsPerMs)));
      const auto mid = vision::CaptureMidpoint(
          static_cast<std::uint64_t>(u.frame->capture_time_ns()),
          u.frame->timestamp_kind(), u.frame->exposure_ns(), eff_readout_ns,
          applied_lat_ns);
      if (mid.has_value() && u.result.capture_time_ns >= 0) {
        timestamp_valid = true;
        capture_ns = static_cast<std::uint64_t>(u.result.capture_time_ns);
      }
    }
    const std::uint64_t received_ns =
        static_cast<std::uint64_t>(std::max<std::int64_t>(0, u.received_ns));
    return BuildCompletedFromResult(u.result, capture_ns, received_ns,
                                    u.shared_clock, timestamp_valid,
                                    size_rejected);
  }

  void OnRunnerFrameUpdate(
      const vision::CameraRunnerUpdate& u,
      const std::weak_ptr<vision::VisionPipeline>& weak_pipeline) {
    last_frame_update_seq_.fetch_add(1, std::memory_order_relaxed);
    std::uint64_t rejected_now = 0;
    if (auto pipeline = weak_pipeline.lock()) {
      rejected_now = pipeline->frame_size_rejected_count();
    }
    const bool size_rejected = rejected_now > pipeline_size_drops_seen_;
    if (size_rejected) {
      pipeline_size_drops_seen_ = rejected_now;
    }
    runner_captured_.store(u.frames_captured, std::memory_order_relaxed);
    runner_dropped_.store(u.dropped_frames, std::memory_order_relaxed);

    const Completed completed = ConvertRunnerUpdate(u, size_rejected);
    std::lock_guard lock(mutex_);
    PushFinished(Finished{completed, 0, !size_rejected});
  }

  void InitRunner() {
    vision::CameraRunner::Config rcfg;
    rcfg.pipeline_config = pipeline_cfg_;
    rcfg.custom_backend = injected_backend_;
    rcfg.source_config = capture_config_;
    rcfg.manage_source_reconnect = true;
    rcfg.frame_timeout_ns = frame_timeout_ns_;
    rcfg.first_frame_timeout_ns = kFirstFrameTimeoutNs;
    rcfg.startup_grace_ns = kStartupGraceNs;
    rcfg.first_retry_ns = kFirstRetryNs;
    rcfg.max_retry_ns = kMaxRetryNs;
    rcfg.stop_timeout_ms = static_cast<int>(kShutdownTimeout.count());

    const std::weak_ptr<Core> weak = weak_from_this();
    rcfg.clock_fn = [weak]() -> std::int64_t {
      auto self = weak.lock();
      if (!self) return vision::steady_now_ns();
      const std::int64_t now =
          self->worker_now_ns_.load(std::memory_order_acquire);
      return now >= 0 ? now : vision::steady_now_ns();
    };
    if (gyro_history_) {
      const std::int64_t max_age_ns = static_cast<std::int64_t>(
          imu_max_age_ms_ * static_cast<double>(vision::kNsPerMs));
      const double yaw_std = imu_yaw_std_rad_;
      const double tilt_std = floor_tilt_std_rad_;
      const double z_std = floor_z_std_m_;
      rcfg.imu_lookup =
          [history = gyro_history_, max_age_ns, yaw_std, tilt_std, z_std](
              std::int64_t midpoint_ns) -> std::optional<gpu_apriltags::ImuPrior> {
        if (midpoint_ns < 0) return std::nullopt;
        return history->Interpolate(midpoint_ns, max_age_ns, yaw_std, tilt_std,
                                    vision::kDefaultFloorZM, z_std);
      };
    }

    if (manual_recorded_) {
      rcfg.source_factory = source_factory_;
    } else {
      const auto base_factory = source_factory_;
      const auto controls_cfg = capture_config_.controls;
      rcfg.source_factory =
          [base_factory, weak, controls_cfg](
              const vision::CameraSourceConfig& cfg)
              -> std::unique_ptr<vision::CameraSource> {
        auto inner = base_factory ? base_factory(cfg) : nullptr;
        if (!inner) return nullptr;
        auto* inner_raw = inner.get();
        return std::make_unique<NotifyingCameraSource>(
            std::move(inner),
            [weak, inner_raw, controls_cfg](
                const vision::Frame& frame,
                const vision::FrameCallback& runner_cb) {
              vision::Frame effective_frame = frame;
              if (effective_frame.exposure_ns() == 0 &&
                  inner_raw->controls_applied() &&
                  !controls_cfg.auto_exposure &&
                  controls_cfg.exposure_ms > 0.0) {
                effective_frame.mutable_metadata().exposure_ns =
                    static_cast<std::uint64_t>(std::llround(
                        controls_cfg.exposure_ms *
                        static_cast<double>(vision::kNsPerMs)));
              }
              if (runner_cb) runner_cb(effective_frame);
              if (auto self = weak.lock()) {
                self->frame_arrival_seq_.fetch_add(1,
                                                   std::memory_order_seq_cst);
                self->live_wake_seq_.fetch_add(1, std::memory_order_seq_cst);
                self->live_wake_seq_.notify_one();
              }
            },
            [weak](vision::ConnectionState state, std::string_view reason,
                   const vision::ConnectionCallback& runner_cb) {
              if (runner_cb) runner_cb(state, reason);
              if (auto self = weak.lock()) {
                self->connection_event_seq_.fetch_add(
                    1, std::memory_order_seq_cst);
                self->live_wake_seq_.fetch_add(1, std::memory_order_seq_cst);
                self->live_wake_seq_.notify_one();
              }
            });
      };
    }

    auto runner = std::make_shared<vision::CameraRunner>(std::move(rcfg));
    {
      std::lock_guard lock(runner_mu_);
      runner_ = runner;
    }
    pipeline_initialized_.store(true, std::memory_order_release);
    runner->SetOnConnectionEvent(
        [weak](vision::ConnectionState state, std::string_view reason) {
          if (auto self = weak.lock()) {
            self->ReportConnection(state, reason);
          }
        });
    const std::weak_ptr<vision::VisionPipeline> weak_pipeline =
        runner->pipeline();
    runner->SetOnFrameUpdate(
        [weak, weak_pipeline](const vision::CameraRunnerUpdate& u) {
          if (auto self = weak.lock()) {
            self->OnRunnerFrameUpdate(u, weak_pipeline);
          }
        });
  }

  void Work() {
    struct ExitGuard {
      Core* self;
      ~ExitGuard() {
        {
          std::lock_guard lock(self->exit_mutex_);
          self->worker_exited_ = true;
        }
        self->exit_cv_.notify_all();
      }
    } exit_guard{this};

    std::shared_ptr<vision::CameraRunner> runner;
    {
      std::lock_guard lock(runner_mu_);
      runner = runner_;
    }
    if (!runner) return;

    std::int64_t serviced_ns = -1;
    std::uint32_t serviced_conn_seq = 0;
    std::uint64_t serviced_frame_seq = 0;
    bool prev_connected = false;
    bool prev_had_source = false;
    bool published_initial_state = false;

    auto is_manual_due = [this, &runner](std::int64_t ns) -> bool {
      if (!manual_recorded_ || ns < 0) return false;
      return runner->WithSource([ns](vision::CameraSource* s) {
        auto* rec = dynamic_cast<RecordedCameraSource*>(s);
        return rec != nullptr && rec->IsRunning() && rec->HasDueFrame(ns);
      });
    };

    while (!stopping_.load(std::memory_order_seq_cst)) {
      const std::uint32_t seen_wake =
          live_wake_seq_.load(std::memory_order_seq_cst);
      const std::uint64_t frame_seq =
          frame_arrival_seq_.load(std::memory_order_seq_cst);
      const std::int64_t now_cur =
          worker_now_ns_.load(std::memory_order_seq_cst);
      const std::uint32_t conn_seq =
          connection_event_seq_.load(std::memory_order_seq_cst);
      const bool has_manual_due = is_manual_due(now_cur);

      if (stopping_.load(std::memory_order_seq_cst)) break;
      if (frame_seq == serviced_frame_seq && !has_manual_due &&
          now_cur == serviced_ns && conn_seq == serviced_conn_seq) {
        if (serviced_ns >= 0) {
          PulseWorkerHeartbeat(serviced_ns, false);
        }
        worker_serviced_frame_seq_.store(serviced_frame_seq,
                                         std::memory_order_release);
        {
          std::lock_guard lock(mutex_);
          live_busy_ = false;
          live_serviced_ns_ = serviced_ns;
          live_serviced_conn_seq_ = serviced_conn_seq;
          live_serviced_frame_seq_ = serviced_frame_seq;
        }
        live_idle_.notify_all();
        if (stopping_.load(std::memory_order_seq_cst)) break;
        const std::int64_t latest_now =
            worker_now_ns_.load(std::memory_order_seq_cst);
        if (frame_arrival_seq_.load(std::memory_order_seq_cst) ==
                serviced_frame_seq &&
            !is_manual_due(latest_now) &&
            latest_now == serviced_ns &&
            connection_event_seq_.load(std::memory_order_seq_cst) ==
                serviced_conn_seq) {
          live_wake_seq_.wait(seen_wake, std::memory_order_seq_cst);
        }
        continue;
      }

      {
        std::lock_guard lock(mutex_);
        live_busy_ = true;
      }
      serviced_ns = now_cur;
      serviced_conn_seq = conn_seq;
      serviced_frame_seq = frame_seq;
      if (serviced_ns < 0) continue;
      PulseWorkerHeartbeat(serviced_ns, true);

      const std::uint64_t update_seq_before =
          last_frame_update_seq_.load(std::memory_order_relaxed);
      bool runner_threw = false;
      try {
        runner->RunStepOnce(serviced_ns);
      } catch (const std::exception& e) {
        runner_threw = true;
        std::fprintf(stderr, "%s: worker step threw: %s\n", node_name_.c_str(),
                     e.what());
      } catch (...) {
        runner_threw = true;
        std::fprintf(stderr, "%s: worker step threw unknown exception\n",
                     node_name_.c_str());
      }
      if (runner_threw) {
        exception_stalls_.fetch_add(1, std::memory_order_relaxed);
        std::lock_guard lock(mutex_);
        PushFinished(Finished{
            Completed{static_cast<std::uint64_t>(serviced_ns)}, 0, false});
      }

      if (stopping_.load(std::memory_order_seq_cst)) break;

      const auto stats = runner->GetStats();
      connected_.store(stats.connected, std::memory_order_release);
      source_starting_.store(stats.starting, std::memory_order_release);
      source_recovering_.store(stats.recovering, std::memory_order_release);
      controls_applied_.store(stats.controls_applied,
                              std::memory_order_relaxed);
      reconnects_.store(stats.reconnects, std::memory_order_relaxed);
      stalls_.store(
          stats.stalls + exception_stalls_.load(std::memory_order_relaxed),
          std::memory_order_relaxed);
      control_failures_.store(stats.control_failures,
                              std::memory_order_relaxed);
      runner_captured_.store(stats.frames_captured, std::memory_order_relaxed);
      runner_dropped_.store(stats.dropped_frames, std::memory_order_relaxed);

      const bool has_source_now = runner->HasSource();
      const bool frame_update_ran =
          last_frame_update_seq_.load(std::memory_order_relaxed) !=
          update_seq_before;
      if (!frame_update_ran &&
          ((prev_connected && !stats.connected) ||
           (prev_had_source && !has_source_now) ||
           (!published_initial_state && !stats.connected))) {
        published_initial_state = true;
        std::lock_guard lock(mutex_);
        PushFinished(Finished{
            Completed{static_cast<std::uint64_t>(serviced_ns)}, 0, false});
      } else if (frame_update_ran || stats.connected) {
        published_initial_state = true;
      }
      prev_connected = stats.connected;
      prev_had_source = has_source_now;

      worker_serviced_frame_seq_.store(serviced_frame_seq,
                                       std::memory_order_release);
      PulseWorkerHeartbeat(serviced_ns, false);
    }

    connected_.store(false, std::memory_order_release);
    source_starting_.store(false, std::memory_order_release);
    source_recovering_.store(false, std::memory_order_release);
    {
      std::lock_guard lock(mutex_);
      live_busy_ = false;
    }
    live_idle_.notify_all();
  }

  SourceFactory source_factory_;
  std::mutex publisher_mu_;
  talos::Node* node_{nullptr};
  std::string node_name_;
  std::uint32_t sim_camera_id_{0};
  bool has_custom_source_factory_{false};
  bool simulated_{false};
  bool empty_device_error_{false};
  bool rasterize_{false};
  double tag_size_{vision::kFrcAprilTagSizeM};
  int camera_id_{0};
  std::string device_;
  std::string recording_camera_name_;
  std::string imu_yaw_topic_;
  bool use_imu_prior_{false};
  double imu_yaw_std_rad_{vision::kDefaultGyroSigmaYawRad};
  double imu_max_age_ms_{kDefaultImuMaxAgeMs};
  std::shared_ptr<vision::GyroHistoryBuffer> gyro_history_;
  std::optional<talos::Subscription<geometry::OdometrySample>> truth_;
  std::optional<talos::Subscription<sim::ChassisPose>> chassis_truth_;
  std::optional<talos::Subscription<sim::VisionVisibility>> vision_visibility_;
  std::optional<talos::Subscription<geometry::OdometrySample>> imu_sub_;
  bool truth_outage_{false};
  std::optional<std::uint64_t> first_sim_capture_ns_;
  std::uint64_t last_sim_capture_ns_{0};
  long double next_sim_capture_frame_{1};
  std::uint64_t latency_offset_ns_{0};
  std::uint64_t sim_timestamp_lag_ns_{0};
  std::vector<Completed> sim_pending_;
  std::size_t sim_pending_head_{0};
  std::size_t sim_pending_count_{0};
  std::optional<talos::Publisher<geometry::PoseObservation>> state_;
  std::optional<talos::Publisher<vision::VisionStatus>> status_;

  vision::FieldLayout layout_;
  gpu_apriltags::CameraModel camera_model_;
  vision::CameraExtrinsics extrinsics_;
  gpu_apriltags::SE3 T_robot_cam_believed_;
  gpu_apriltags::SE3 T_robot_cam_sim_;
  vision::CameraSourceConfig capture_config_;
  vision::PipelineConfig pipeline_cfg_;
  std::shared_ptr<vision::DetectorBackend> injected_backend_;
  std::unique_ptr<vision::VisionPipeline> pipeline_;
  std::atomic<bool> pipeline_initialized_{false};

  double max_range_m_{vision::kDefaultMaxTagRangeM};
  double min_tag_px_{kDefaultTalosMinTagPx};
  double facing_min_{kDefaultFacingMinCos};
  double pixel_noise_std_{0.0};
  double sensor_noise_std_gray_{0.0};
  double exposure_gain_std_{0.0};
  double exposure_ms_{0.0};
  std::uint64_t rng_seed_{0};

  double pixel_std_px_{kDefaultTalosPixelStdPx};
  double floor_z_std_m_{vision::kDefaultFloorZStdM};
  double floor_tilt_std_rad_{vision::kDefaultFloorTiltStdRad};
  double huber_delta_px_{kDefaultHuberDeltaPx};
  double min_xy_std_m_{kDefaultMinXyStdM};
  double min_yaw_std_rad_{kDefaultMinYawStdRad};
  double mount_angle_std_rad_{vision::kDefaultMountAngleStdRad};
  double mount_translation_std_m_{vision::kDefaultMountTranslationStdM};

  std::mt19937_64 rng_;
  std::vector<std::uint8_t> pixels_;
  std::vector<DirectTagObs> direct_obs_;

  bool manual_recorded_{false};
  std::mutex runner_mu_;
  std::shared_ptr<vision::CameraRunner> runner_;
  std::uint64_t readout_ns_{0};
  std::int64_t frame_timeout_ns_{vision::kStaleFrameThresholdNs};
  std::atomic<std::uint64_t> reconnects_{0};
  std::atomic<std::uint64_t> stalls_{0};
  std::atomic<std::uint64_t> exception_stalls_{0};
  std::atomic<std::uint64_t> control_failures_{0};
  std::atomic<bool> controls_applied_{true};
  std::atomic<std::uint64_t> runner_captured_{0};
  std::atomic<std::uint64_t> runner_dropped_{0};
  std::thread worker_;
  std::mutex mutex_;
  std::uint64_t pipeline_size_drops_seen_{0};
  std::atomic<std::uint32_t> connection_event_seq_{0};
  std::atomic<std::uint64_t> frame_arrival_seq_{0};
  std::atomic<std::uint64_t> worker_serviced_frame_seq_{0};
  std::atomic<std::uint64_t> last_frame_update_seq_{0};
  std::mutex connection_mutex_;
  std::optional<vision::ConnectionState> logged_connection_;
  std::vector<Finished> finished_;
  std::size_t finished_head_{0};
  std::size_t finished_count_{0};
  std::vector<Finished> collected_;
  bool healthy_{false};
  bool stale_stamps_{false};
  std::atomic<bool> stopping_{false};
  std::atomic<bool> connected_{false};
  std::atomic<bool> source_starting_{false};
  std::atomic<bool> source_recovering_{false};
  std::atomic<std::int64_t> worker_now_ns_{-1};
  std::atomic<std::int64_t> worker_heartbeat_ns_{-1};
  std::atomic<std::uint64_t> worker_heartbeat_seq_{0};
  std::atomic<bool> worker_in_progress_{false};
  std::uint64_t last_seen_hb_seq_{0};
  std::int64_t last_posted_now_ns_{-1};
  std::optional<std::int64_t> pending_since_ns_;
  std::mutex exit_mutex_;
  std::condition_variable exit_cv_;
  bool worker_exited_{true};
  std::atomic<std::uint32_t> live_wake_seq_{0};
  std::int64_t live_serviced_ns_{-1};
  std::uint32_t live_serviced_conn_seq_{0};
  std::uint64_t live_serviced_frame_seq_{0};
  bool live_busy_{false};
  std::condition_variable live_idle_;

  static constexpr std::uint8_t kSimReadyBit = 1u;
  static constexpr std::uint8_t kSimSlotShift = 1u;
  std::array<SimRequest, vision::kFrameMailboxSlotCount> sim_request_slots_{};
  std::uint8_t sim_write_slot_{0};
  std::uint8_t sim_read_slot_{1};
  std::atomic<std::uint8_t> sim_ready_{
      static_cast<std::uint8_t>(kInitialSimReadySlot << kSimSlotShift)};
  std::atomic<std::uint32_t> sim_wake_seq_{0};
  std::uint64_t sim_next_post_seq_{1};
  std::atomic<std::uint64_t> sim_posted_seq_{0};
  std::uint64_t sim_completed_seq_{0};
  std::condition_variable sim_idle_;
  std::uint64_t finished_overflow_{0};
  std::uint64_t sim_epoch_{0};
  std::uint64_t sim_truth_outage_count_{0};
  std::uint64_t stale_timestamp_count_{0};
  std::uint64_t captured_{0};
  std::uint64_t processed_{0};
  std::uint64_t dropped_{0};
  std::uint64_t rejected_range_{0};
  std::uint64_t first_capture_ns_{0};
  std::uint64_t period_samples_{0};
  std::uint64_t frame_period_us_{0};
  std::uint64_t last_latency_us_{0};
  std::uint32_t visible_{0};
  };  // struct Core

  Impl(talos::Node& node, std::optional<vision::FieldLayout> layout_override,
       SourceFactory source_factory,
       std::shared_ptr<vision::DetectorBackend> backend)
      : core_(std::make_shared<Core>(node, std::move(layout_override),
                                     std::move(source_factory),
                                     std::move(backend))) {
    core_->StartWorkers();
  }

  ~Impl() { core_->Shutdown(); }

  std::shared_ptr<Core> core_;
};

CameraNode::CameraNode(talos::Node& node,
                       std::optional<vision::FieldLayout> layout_override,
                       SourceFactory source_factory,
                       std::shared_ptr<vision::DetectorBackend> backend)
    : impl_(std::make_unique<Impl>(node, std::move(layout_override),
                                   std::move(source_factory),
                                   std::move(backend))) {}

CameraNode::~CameraNode() = default;

bool CameraNode::CanCapture(bool simulated, std::string_view device) noexcept {
  return !simulated && !device.empty();
}

std::optional<std::uint64_t> CameraNode::CorrectCaptureTimestamp(
    std::uint64_t capture_ns, std::uint64_t offset_ns,
    std::uint64_t lag_ns) noexcept {
  if (capture_ns > std::numeric_limits<std::uint64_t>::max() - lag_ns) {
    return std::nullopt;
  }
  const auto stamped_ns = capture_ns + lag_ns;
  if (stamped_ns < offset_ns) return std::nullopt;
  return stamped_ns - offset_ns;
}

std::uint64_t CameraNode::CurrentDetectFrameCaptureNs() noexcept {
  return t_current_detect_capture_ns;
}

bool CameraNode::pipeline_initialized() const noexcept {
  return impl_->core_->pipeline_initialized_.load(std::memory_order_acquire);
}

const vision::PipelineConfig& CameraNode::pipeline_config() const noexcept {
  return impl_->core_->pipeline_cfg_;
}

const vision::CameraSourceConfig& CameraNode::capture_config() const noexcept {
  return impl_->core_->capture_config_;
}

std::uint64_t CameraNode::latency_offset_ns() const noexcept {
  return impl_->core_->latency_offset_ns_;
}

std::uint64_t CameraNode::sim_timestamp_lag_ns() const noexcept {
  return impl_->core_->sim_timestamp_lag_ns_;
}

bool CameraNode::rasterize() const noexcept { return impl_->core_->rasterize_; }

bool CameraNode::simulated() const noexcept { return impl_->core_->simulated_; }

bool CameraNode::WaitForSimWorker(std::chrono::milliseconds timeout) {
  return impl_->core_->WaitForSimWorker(timeout);
}

bool CameraNode::WaitForLiveWorker(std::chrono::milliseconds timeout) {
  return impl_->core_->WaitForLiveWorker(timeout);
}

void CameraNode::update() { impl_->core_->Update(); }

}  // namespace talos_vision
