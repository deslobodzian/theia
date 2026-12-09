#include "core/calibration_session.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <unordered_set>

#include "gpu_apriltags/pose.hpp"

namespace vision {
namespace {

// Linear algebra & planar initialization numerical tolerances.
constexpr int kJacobiMaxSweeps = 60;
constexpr double kJacobiOffDiagTol = 1e-15;
constexpr double kLinearPivotEps = 1e-14;
constexpr size_t kMinPlanarCorners = 4;
constexpr double kDltMinObjSpreadM = 1e-9;
constexpr double kDltMinImgSpreadPx = 1e-6;
constexpr double kHomographyDegenerateEps = 1e-12;

// Zhang (2000) planar intrinsics initialization heuristics and plausibility bounds.
constexpr size_t kZhangMinHomographies = 3;
constexpr double kZhangDefaultFocalRatio = 0.85;
constexpr double kZhangPositiveEps = 1e-12;
constexpr double kZhangMinFocalRatio = 0.2;
constexpr double kZhangMaxFocalRatio = 5.0;
constexpr double kZhangMinPrincipalRatio = 0.1;
constexpr double kZhangMaxPrincipalRatio = 0.9;
constexpr double kMinInitBoardDepthM = 0.05;
constexpr double kFallbackInitBoardDepthM = 1.0;

// Levenberg-Marquardt / Schur-complement bundle adjustment & cross-validation.
constexpr double kInvalidProjectionPenaltyPx2 = 1e8;
constexpr double kCvInvalidProjectionPenaltyPx2 = 1e4;
constexpr double kKannalaBrandtRegWeightK3 = 10.0;
constexpr double kKannalaBrandtRegWeightK4 = 50.0;
constexpr double kSmallRadiusSqEps = 1e-16;
constexpr double kLmInitialLambda = 1e-3;
constexpr double kLmMinLambda = 1e-9;
constexpr double kLmMaxLambda = 1e9;
constexpr double kLmLambdaIncreaseFactor = 10.0;
constexpr double kLmLambdaDecreaseFactor = 0.3;
constexpr int kLmMaxInnerTrials = 8;
constexpr double kLmMinDiagFloor = 1e-6;
constexpr double kLmRelImprovementTol = 1e-10;
constexpr double kLmMinFocalPx = 50.0;
constexpr double kLmMaxFocalRatio = 20.0;
constexpr double kLmPrincipalMarginRatio = 0.5;
constexpr double kLmMinBoardDepthM = 0.02;
constexpr double kHuberDeltaPx = 1.5;
constexpr double kDistortionRegWeight = 1e-6;
constexpr int kStage1PinholeMaxIters = 20;
constexpr int kStage2DistortionMaxIters = 50;
constexpr int kStage2PinholeMaxIters = 20;
constexpr int kFinalPolishMaxIters = 30;
constexpr int kOutlierPoseRefineIters = 15;
constexpr size_t kCvMaxFolds = 5;
constexpr int kCvStage1Iters = 15;
constexpr int kCvStage2DistIters = 30;
constexpr int kCvFinalPolishIters = 15;
constexpr int kCvTestPoseRefineIters = 20;
constexpr double kMinConvergedFocalPx = 10.0;
constexpr double kOutlierRmsFloorPx = 2.5;
constexpr double kOutlierMedianRmsMultiplier = 3.5;
constexpr double kMaxWorstViewRmsPx = 25.0;

// Sample acceptance, spatial/scale/skew coverage, and grading thresholds.
constexpr int kMaxCalibrationTagHamming = 1;
constexpr double kMinBoardSpanPx = 12.0;
constexpr double kFarScaleSpanThreshold = 0.22;
constexpr double kMidScaleSpanThreshold = 0.42;
constexpr double kSkewedScoreThreshold = 0.12;
constexpr double kSkewGeometryEps = 1e-6;
constexpr double kGoodMaxRelFocalUncertainty = 0.02;
constexpr double kGoodMaxCornerUncertaintyPx = 2.5;
constexpr double kFairMaxRelFocalUncertainty = 0.05;
constexpr double kFairMaxCornerUncertaintyPx = 5.0;

std::string DistortionModelName(gpu_apriltags::DistortionModel m) {
  switch (m) {
    case gpu_apriltags::DistortionModel::None:
      return "pinhole";
    case gpu_apriltags::DistortionModel::BrownConrady:
      return "brown_conrady";
    case gpu_apriltags::DistortionModel::KannalaBrandt:
      return "kannala_brandt";
  }
  return "brown_conrady";
}

// Symmetric cyclic Jacobi eigensolver for 5x5 matrix (used for zero-skew Zhang B).
bool JacobiEigen5x5(const std::array<double, 25>& A_in,
                    std::array<double, 5>& evals,
                    std::array<double, 25>& evecs) noexcept {
  std::array<double, 25> A = A_in;
  evecs.fill(0.0);
  for (int i = 0; i < 5; ++i) evecs[i * 5 + i] = 1.0;

  for (int sweep = 0; sweep < kJacobiMaxSweeps; ++sweep) {
    double max_off = 0.0;
    for (int p = 0; p < 5; ++p) {
      for (int q = p + 1; q < 5; ++q) {
        max_off = std::max(max_off, std::abs(A[p * 5 + q]));
      }
    }
    if (max_off < kJacobiOffDiagTol) break;

    for (int p = 0; p < 5; ++p) {
      for (int q = p + 1; q < 5; ++q) {
        const double apq = A[p * 5 + q];
        if (std::abs(apq) < kJacobiOffDiagTol) continue;
        const double app = A[p * 5 + p];
        const double aqq = A[q * 5 + q];
        const double tau = (aqq - app) / (2.0 * apq);
        const double t =
            (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                         : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
        const double c = 1.0 / std::sqrt(1.0 + t * t);
        const double s = t * c;

        A[p * 5 + p] = app - t * apq;
        A[q * 5 + q] = aqq + t * apq;
        A[p * 5 + q] = 0.0;
        A[q * 5 + p] = 0.0;

        for (int r = 0; r < 5; ++r) {
          if (r == p || r == q) continue;
          const double arp = A[r * 5 + p];
          const double arq = A[r * 5 + q];
          A[r * 5 + p] = A[p * 5 + r] = c * arp - s * arq;
          A[r * 5 + q] = A[q * 5 + r] = s * arp + c * arq;
        }
        for (int r = 0; r < 5; ++r) {
          const double vrp = evecs[r * 5 + p];
          const double vrq = evecs[r * 5 + q];
          evecs[r * 5 + p] = c * vrp - s * vrq;
          evecs[r * 5 + q] = s * vrp + c * vrq;
        }
      }
    }
  }

  for (int i = 0; i < 5; ++i) evals[i] = A[i * 5 + i];
  for (int i = 0; i < 5; ++i) {
    int best = i;
    for (int j = i + 1; j < 5; ++j) {
      if (evals[j] < evals[best]) best = j;
    }
    if (best != i) {
      std::swap(evals[i], evals[best]);
      for (int r = 0; r < 5; ++r) {
        std::swap(evecs[r * 5 + i], evecs[r * 5 + best]);
      }
    }
  }
  return true;
}

// Solves small N x N linear system A * x = b via Gaussian elimination with
// partial pivoting (N <= 9).
bool SolveLinearSmall(int n, std::vector<double> A, std::vector<double> b,
                      std::vector<double>& x) {
  x.assign(static_cast<size_t>(n), 0.0);
  for (int k = 0; k < n; ++k) {
    int piv = k;
    double best = std::abs(A[static_cast<size_t>(k * n + k)]);
    for (int r = k + 1; r < n; ++r) {
      const double v = std::abs(A[static_cast<size_t>(r * n + k)]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (!(best > kLinearPivotEps) || !std::isfinite(best)) return false;
    if (piv != k) {
      for (int c = k; c < n; ++c) {
        std::swap(A[static_cast<size_t>(k * n + c)],
                  A[static_cast<size_t>(piv * n + c)]);
      }
      std::swap(b[static_cast<size_t>(k)], b[static_cast<size_t>(piv)]);
    }
    const double diag = A[static_cast<size_t>(k * n + k)];
    for (int r = k + 1; r < n; ++r) {
      const double f = A[static_cast<size_t>(r * n + k)] / diag;
      for (int c = k; c < n; ++c) {
        A[static_cast<size_t>(r * n + c)] -=
            f * A[static_cast<size_t>(k * n + c)];
      }
      b[static_cast<size_t>(r)] -= f * b[static_cast<size_t>(k)];
    }
  }
  for (int k = n - 1; k >= 0; --k) {
    double sum = b[static_cast<size_t>(k)];
    for (int c = k + 1; c < n; ++c) {
      sum -= A[static_cast<size_t>(k * n + c)] * x[static_cast<size_t>(c)];
    }
    const double diag = A[static_cast<size_t>(k * n + k)];
    if (!(std::abs(diag) > kLinearPivotEps)) return false;
    x[static_cast<size_t>(k)] = sum / diag;
    if (!std::isfinite(x[static_cast<size_t>(k)])) return false;
  }
  return true;
}

bool InvertSpd6x6(const gpu_apriltags::Mat6& A,
                  gpu_apriltags::Mat6& A_inv) noexcept {
  for (int col = 0; col < 6; ++col) {
    gpu_apriltags::Vec6 e{};
    e.fill(0.0);
    e[static_cast<size_t>(col)] = 1.0;
    gpu_apriltags::Vec6 sol{};
    if (!gpu_apriltags::cholesky_solve_6x6(A, e, sol)) return false;
    for (int row = 0; row < 6; ++row) {
      A_inv[static_cast<size_t>(row * 6 + col)] = sol[static_cast<size_t>(row)];
    }
  }
  return true;
}

bool InvertSymmetricSmall(int n, const std::vector<double>& A_in,
                          std::vector<double>& A_inv) {
  A_inv.assign(static_cast<size_t>(n * n), 0.0);
  for (int col = 0; col < n; ++col) {
    std::vector<double> e(static_cast<size_t>(n), 0.0);
    e[static_cast<size_t>(col)] = 1.0;
    std::vector<double> x;
    if (!SolveLinearSmall(n, A_in, std::move(e), x)) return false;
    for (int row = 0; row < n; ++row) {
      A_inv[static_cast<size_t>(row * n + col)] = x[static_cast<size_t>(row)];
    }
  }
  for (int i = 0; i < n; ++i) {
    for (int j = i; j < n; ++j) {
      const double sym = 0.5 * (A_inv[static_cast<size_t>(i * n + j)] +
                                A_inv[static_cast<size_t>(j * n + i)]);
      A_inv[static_cast<size_t>(i * n + j)] = sym;
      A_inv[static_cast<size_t>(j * n + i)] = sym;
    }
    if (!std::isfinite(A_inv[static_cast<size_t>(i * n + i)]) ||
        A_inv[static_cast<size_t>(i * n + i)] <= 0.0) {
      return false;
    }
  }
  return true;
}

bool EstimateHomographyDLT(const std::vector<CalibrationPoint>& pts,
                           gpu_apriltags::Mat3& H_out) {
  if (pts.size() < kMinPlanarCorners) return false;
  const double inv_n = 1.0 / static_cast<double>(pts.size());

  double mx = 0.0, my = 0.0, mu = 0.0, mv = 0.0;
  for (const auto& p : pts) {
    mx += p.obj_x_m;
    my += p.obj_y_m;
    mu += p.img_u_px;
    mv += p.img_v_px;
  }
  mx *= inv_n;
  my *= inv_n;
  mu *= inv_n;
  mv *= inv_n;

  double do_sum = 0.0, di_sum = 0.0;
  for (const auto& p : pts) {
    do_sum += std::hypot(p.obj_x_m - mx, p.obj_y_m - my);
    di_sum += std::hypot(p.img_u_px - mu, p.img_v_px - mv);
  }
  const double do_mean = do_sum * inv_n;
  const double di_mean = di_sum * inv_n;
  if (!(do_mean > kDltMinObjSpreadM) || !(di_mean > kDltMinImgSpreadPx)) {
    return false;
  }

  const double so = std::sqrt(2.0) / do_mean;
  const double si = std::sqrt(2.0) / di_mean;

  const gpu_apriltags::Mat3 T_obj = {so, 0.0, -so * mx, 0.0, so, -so * my,
                                     0.0, 0.0, 1.0};
  const gpu_apriltags::Mat3 T_img_inv = {1.0 / si, 0.0, mu,  0.0, 1.0 / si,
                                         mv,       0.0, 0.0, 1.0};

  std::array<double, 81> M{};
  M.fill(0.0);
  for (const auto& p : pts) {
    const double x = so * (p.obj_x_m - mx);
    const double y = so * (p.obj_y_m - my);
    const double u = si * (p.img_u_px - mu);
    const double v = si * (p.img_v_px - mv);

    const std::array<double, 9> r1 = {-x, -y, -1.0, 0.0, 0.0, 0.0,
                                      u * x, u * y, u};
    const std::array<double, 9> r2 = {0.0, 0.0, 0.0, -x, -y, -1.0,
                                      v * x, v * y, v};
    for (int i = 0; i < 9; ++i) {
      for (int j = i; j < 9; ++j) {
        M[static_cast<size_t>(i * 9 + j)] += r1[i] * r1[j] + r2[i] * r2[j];
      }
    }
  }
  for (int i = 0; i < 9; ++i) {
    for (int j = 0; j < i; ++j) {
      M[static_cast<size_t>(i * 9 + j)] = M[static_cast<size_t>(j * 9 + i)];
    }
  }

  std::array<double, 9> evals{};
  std::array<double, 81> evecs{};
  if (!gpu_apriltags::jacobi_eigen_symmetric_9x9(M, evals, evecs)) {
    return false;
  }

  gpu_apriltags::Mat3 H_norm{};
  for (int i = 0; i < 9; ++i) {
    H_norm[static_cast<size_t>(i)] = evecs[static_cast<size_t>(i * 9 + 0)];
  }
  gpu_apriltags::Mat3 H =
      gpu_apriltags::mat3_mul(T_img_inv, gpu_apriltags::mat3_mul(H_norm, T_obj));

  if (std::abs(H[8]) > kHomographyDegenerateEps) {
    const double inv = 1.0 / H[8];
    for (double& v : H) v *= inv;
  }
  const double det = gpu_apriltags::mat3_det(H);
  if (!std::isfinite(det) || std::abs(det) < kHomographyDegenerateEps) {
    return false;
  }
  H_out = H;
  return true;
}

std::array<double, 5> ZhangVij(const gpu_apriltags::Mat3& H, int i, int j) {
  const double hi0 = H[0 * 3 + i], hi1 = H[1 * 3 + i], hi2 = H[2 * 3 + i];
  const double hj0 = H[0 * 3 + j], hj1 = H[1 * 3 + j], hj2 = H[2 * 3 + j];
  return {
      hi0 * hj0,
      hi1 * hj1,
      hi0 * hj2 + hi2 * hj0,
      hi1 * hj2 + hi2 * hj1,
      hi2 * hj2,
  };
}

void InitializeIntrinsicsZhang(const std::vector<gpu_apriltags::Mat3>& Hs,
                               int width, int height,
                               gpu_apriltags::CameraModel& cam) {
  const double cx0 = 0.5 * static_cast<double>(width);
  const double cy0 = 0.5 * static_cast<double>(height);
  const double scale = 0.5 * static_cast<double>(std::max(width, height));

  cam.fx = kZhangDefaultFocalRatio * static_cast<double>(width);
  cam.fy = kZhangDefaultFocalRatio * static_cast<double>(width);
  cam.cx = cx0;
  cam.cy = cy0;

  if (Hs.size() < kZhangMinHomographies) return;

  const gpu_apriltags::Mat3 S = {1.0 / scale, 0.0,         -cx0 / scale,
                                 0.0,         1.0 / scale, -cy0 / scale,
                                 0.0,         0.0,         1.0};

  std::array<double, 25> VtV{};
  VtV.fill(0.0);

  for (const auto& H : Hs) {
    const gpu_apriltags::Mat3 Hn = gpu_apriltags::mat3_mul(S, H);
    const auto v12 = ZhangVij(Hn, 0, 1);
    const auto v11 = ZhangVij(Hn, 0, 0);
    const auto v22 = ZhangVij(Hn, 1, 1);
    std::array<double, 5> diff{};
    for (int k = 0; k < 5; ++k) diff[k] = v11[k] - v22[k];

    for (int r = 0; r < 5; ++r) {
      for (int c = r; c < 5; ++c) {
        VtV[static_cast<size_t>(r * 5 + c)] += v12[r] * v12[c] + diff[r] * diff[c];
      }
    }
  }
  for (int r = 0; r < 5; ++r) {
    for (int c = 0; c < r; ++c) {
      VtV[static_cast<size_t>(r * 5 + c)] = VtV[static_cast<size_t>(c * 5 + r)];
    }
  }

  std::array<double, 5> evals{};
  std::array<double, 25> evecs{};
  if (!JacobiEigen5x5(VtV, evals, evecs)) return;

  std::array<double, 5> b{};
  for (int i = 0; i < 5; ++i) b[i] = evecs[static_cast<size_t>(i * 5 + 0)];
  if (b[0] < 0.0) {
    for (double& v : b) v = -v;
  }

  if (!(b[0] > kZhangPositiveEps) || !(b[1] > kZhangPositiveEps)) return;
  const double cx_n = -b[2] / b[0];
  const double cy_n = -b[3] / b[1];
  const double lambda = b[4] - (b[2] * b[2]) / b[0] - (b[3] * b[3]) / b[1];
  if (!(lambda > kZhangPositiveEps)) return;

  const double fx = scale * std::sqrt(lambda / b[0]);
  const double fy = scale * std::sqrt(lambda / b[1]);
  const double cx = scale * cx_n + cx0;
  const double cy = scale * cy_n + cy0;

  if (std::isfinite(fx) && std::isfinite(fy) && std::isfinite(cx) &&
      std::isfinite(cy) && fx > kZhangMinFocalRatio * width &&
      fx < kZhangMaxFocalRatio * width && fy > kZhangMinFocalRatio * height &&
      fy < kZhangMaxFocalRatio * height &&
      cx > kZhangMinPrincipalRatio * width &&
      cx < kZhangMaxPrincipalRatio * width &&
      cy > kZhangMinPrincipalRatio * height &&
      cy < kZhangMaxPrincipalRatio * height) {
    cam.fx = fx;
    cam.fy = fy;
    cam.cx = cx;
    cam.cy = cy;
  }
}

gpu_apriltags::SE3 PoseFromHomography(const gpu_apriltags::Mat3& H,
                                      const gpu_apriltags::CameraModel& cam) {
  const gpu_apriltags::Mat3 K_inv = {1.0 / cam.fx, 0.0,          -cam.cx / cam.fx,
                                     0.0,          1.0 / cam.fy, -cam.cy / cam.fy,
                                     0.0,          0.0,          1.0};
  const gpu_apriltags::Vec3 h1 = {H[0], H[3], H[6]};
  const gpu_apriltags::Vec3 h2 = {H[1], H[4], H[7]};
  const gpu_apriltags::Vec3 h3 = {H[2], H[5], H[8]};

  const gpu_apriltags::Vec3 a1 = gpu_apriltags::mat3_vec(K_inv, h1);
  const gpu_apriltags::Vec3 a2 = gpu_apriltags::mat3_vec(K_inv, h2);
  const gpu_apriltags::Vec3 a3 = gpu_apriltags::mat3_vec(K_inv, h3);

  const double n1 = gpu_apriltags::vec3_norm(a1);
  const double n2 = gpu_apriltags::vec3_norm(a2);
  double s = (n1 + n2 > kHomographyDegenerateEps) ? (2.0 / (n1 + n2)) : 1.0;
  if (s * a3[2] < 0.0) s = -s;

  const gpu_apriltags::Vec3 r1 = gpu_apriltags::vec3_scale(a1, s);
  const gpu_apriltags::Vec3 r2 = gpu_apriltags::vec3_scale(a2, s);
  const gpu_apriltags::Vec3 r3 = gpu_apriltags::vec3_cross(r1, r2);
  const gpu_apriltags::Vec3 t = gpu_apriltags::vec3_scale(a3, s);

  gpu_apriltags::SE3 T;
  T.R = gpu_apriltags::project_to_so3(
      {r1[0], r2[0], r3[0], r1[1], r2[1], r3[1], r1[2], r2[2], r3[2]});
  T.t = t;
  if (!(T.t[2] > kMinInitBoardDepthM)) T.t[2] = kFallbackInitBoardDepthM;
  return T;
}

double HuberLoss(double e, double delta) noexcept {
  if (!(delta > 0.0) || e <= delta) return 0.5 * e * e;
  return delta * (e - 0.5 * delta);
}

double HuberWeight(double e, double delta) noexcept {
  if (!(delta > 0.0) || e <= delta) return 1.0;
  return delta / e;
}

// Tikhonov prior weights (in pixel^2 cost units) for Kannala-Brandt fisheye
// distortion coefficients [k1, k2, k3, k4]. Because the odd-power basis
// {theta^3, theta^5, theta^7, theta^9} is strongly collinear at moderate
// calibration angles (theta <= ~45 deg), an unscaled 1e-5 weight on k3/k4
// allows alternating-sign Runge oscillations that blow up corner distortion by
// tens to hundreds of pixels while barely changing interior RMS. In pixel^2
// units (sigma_px ~ 0.15-0.25 px), w_k3 = 10.0 and w_k4 = 50.0 correspond to
// physical priors sigma(k3) ~ 0.05-0.08 and sigma(k4) ~ 0.02-0.035, damping
// unexcited high-order modes while leaving wide-FOV (>60 deg) fits unbiased.
std::array<double, 4> KannalaBrandtRegWeights(double dist_reg_weight) noexcept {
  if (!(dist_reg_weight > 0.0)) return {0.0, 0.0, 0.0, 0.0};
  return {dist_reg_weight, dist_reg_weight, kKannalaBrandtRegWeightK3,
          kKannalaBrandtRegWeightK4};
}

double ComputeReprojCost(const std::vector<CalibrationFrameSample>& samples,
                         const gpu_apriltags::CameraModel& cam,
                         const std::vector<gpu_apriltags::SE3>& poses,
                         double dist_reg_weight, double huber_delta_px,
                         size_t* out_point_count = nullptr,
                         double* out_raw_sq_sum = nullptr,
                         std::vector<double>* out_frame_rms = nullptr) {
  double loss_sum = 0.0;
  double raw_sq_sum = 0.0;
  size_t count = 0;
  if (out_frame_rms) out_frame_rms->assign(samples.size(), 0.0);

  for (size_t k = 0; k < samples.size(); ++k) {
    const auto& T = poses[k];
    double f_sq = 0.0;
    size_t f_cnt = 0;
    for (const auto& pt : samples[k].points) {
      const gpu_apriltags::Vec3 pc =
          T.transform_point({pt.obj_x_m, pt.obj_y_m, 0.0});
      const auto pr = cam.project(pc);
      if (!pr.valid) {
        loss_sum += kInvalidProjectionPenaltyPx2;
        raw_sq_sum += kInvalidProjectionPenaltyPx2;
        f_sq += kInvalidProjectionPenaltyPx2;
      } else {
        const double ru = pr.u - pt.img_u_px;
        const double rv = pr.v - pt.img_v_px;
        const double sq = ru * ru + rv * rv;
        loss_sum += HuberLoss(std::sqrt(sq), huber_delta_px);
        raw_sq_sum += sq;
        f_sq += sq;
      }
      ++count;
      ++f_cnt;
    }
    if (out_frame_rms && f_cnt > 0) {
      (*out_frame_rms)[k] = std::sqrt(f_sq / static_cast<double>(f_cnt));
    }
  }
  if (out_point_count) *out_point_count = count;
  if (out_raw_sq_sum) *out_raw_sq_sum = raw_sq_sum;

  double reg = 0.0;
  if (dist_reg_weight > 0.0) {
    if (cam.distortion_model == gpu_apriltags::DistortionModel::BrownConrady) {
      reg = 0.5 * dist_reg_weight *
            (cam.k1 * cam.k1 + cam.k2 * cam.k2 + cam.p1 * cam.p1 +
             cam.p2 * cam.p2 + 2.0 * cam.k3 * cam.k3);
    } else if (cam.distortion_model ==
               gpu_apriltags::DistortionModel::KannalaBrandt) {
      const auto dweights = KannalaBrandtRegWeights(dist_reg_weight);
      for (int d = 0; d < 4; ++d) {
        reg += 0.5 * dweights[d] * cam.fisheye_k[d] * cam.fisheye_k[d];
      }
    }
  }
  return loss_sum + reg;
}

void ComputeIntrinsicJacobian(const gpu_apriltags::CameraModel& cam,
                              const gpu_apriltags::Vec3& pc, bool has_dist,
                              std::array<double, 9>& Jc_u,
                              std::array<double, 9>& Jc_v) noexcept {
  Jc_u.fill(0.0);
  Jc_v.fill(0.0);
  const double inv_z = 1.0 / pc[2];
  const double x = pc[0] * inv_z;
  const double y = pc[1] * inv_z;
  double xd = 0.0, yd = 0.0;
  cam.distort_normalized(x, y, xd, yd, nullptr);

  Jc_u[0] = xd;
  Jc_v[0] = 0.0;
  Jc_u[1] = 0.0;
  Jc_v[1] = yd;
  Jc_u[2] = 1.0;
  Jc_v[2] = 0.0;
  Jc_u[3] = 0.0;
  Jc_v[3] = 1.0;

  if (has_dist) {
    if (cam.distortion_model == gpu_apriltags::DistortionModel::BrownConrady) {
      const double x2 = x * x;
      const double y2 = y * y;
      const double xy = x * y;
      const double r2 = x2 + y2;
      const double r4 = r2 * r2;
      const double r6 = r4 * r2;
      Jc_u[4] = cam.fx * x * r2;
      Jc_v[4] = cam.fy * y * r2;
      Jc_u[5] = cam.fx * x * r4;
      Jc_v[5] = cam.fy * y * r4;
      Jc_u[6] = cam.fx * 2.0 * xy;
      Jc_v[6] = cam.fy * (r2 + 2.0 * y2);
      Jc_u[7] = cam.fx * (r2 + 2.0 * x2);
      Jc_v[7] = cam.fy * 2.0 * xy;
      Jc_u[8] = cam.fx * x * r6;
      Jc_v[8] = cam.fy * y * r6;
    } else if (cam.distortion_model ==
               gpu_apriltags::DistortionModel::KannalaBrandt) {
      const double r2 = x * x + y * y;
      if (r2 > kSmallRadiusSqEps) {
        const double r = std::sqrt(r2);
        const double th = std::atan(r);
        const double t2 = th * th;
        double tp = th * t2 / r;  // theta^3 / r
        for (int d = 0; d < 4; ++d) {
          Jc_u[4 + d] = cam.fx * x * tp;
          Jc_v[4 + d] = cam.fy * y * tp;
          tp *= t2;
        }
      } else {
        Jc_u[4] = cam.fx * x * r2;
        Jc_v[4] = cam.fy * y * r2;
      }
    }
  }
}

// Schur-complement Huber-IRLS Levenberg-Marquardt joint intrinsic+extrinsic BA.
// Supports Pinhole (P=4), Brown-Conrady k1,k2,p1,p2,k3 (P=9), and
// Kannala-Brandt fk1..fk4 (P=8).
void RunBundleAdjustmentLM(const std::vector<CalibrationFrameSample>& samples,
                           gpu_apriltags::CameraModel& cam,
                           std::vector<gpu_apriltags::SE3>& poses,
                           bool optimize_distortion, int max_iters,
                           double dist_reg_weight, double huber_delta_px) {
  const bool has_dist =
      optimize_distortion &&
      cam.distortion_model != gpu_apriltags::DistortionModel::None;
  const int P = !has_dist
                    ? 4
                    : (cam.distortion_model ==
                               gpu_apriltags::DistortionModel::BrownConrady
                           ? 9
                           : 8);
  const size_t M = samples.size();

  double lambda = kLmInitialLambda;
  double current_cost = ComputeReprojCost(
      samples, cam, poses, has_dist ? dist_reg_weight : 0.0, huber_delta_px);

  for (int iter = 0; iter < max_iters; ++iter) {
    std::vector<double> U(static_cast<size_t>(P * P), 0.0);
    std::vector<double> gc(static_cast<size_t>(P), 0.0);
    std::vector<gpu_apriltags::Mat6> Vs(M, gpu_apriltags::mat6_zero());
    std::vector<gpu_apriltags::Vec6> gks(M, gpu_apriltags::Vec6{});
    std::vector<std::vector<double>> Ws(
        M, std::vector<double>(static_cast<size_t>(P * 6), 0.0));

    for (size_t k = 0; k < M; ++k) {
      const auto& T = poses[k];
      auto& Vk = Vs[k];
      auto& gk = gks[k];
      auto& Wk = Ws[k];

      for (const auto& pt : samples[k].points) {
        const gpu_apriltags::Vec3 pc =
            T.transform_point({pt.obj_x_m, pt.obj_y_m, 0.0});
        const auto pj = cam.project_with_jacobian(pc);
        if (!pj.valid) continue;

        const double ru = pj.u - pt.img_u_px;
        const double rv = pj.v - pt.img_v_px;
        const double w = HuberWeight(std::hypot(ru, rv), huber_delta_px);

        const double X = pc[0], Y = pc[1], Z = pc[2];
        std::array<double, 9> Jc_u{};
        std::array<double, 9> Jc_v{};
        ComputeIntrinsicJacobian(cam, pc, has_dist, Jc_u, Jc_v);

        // Extrinsic Jacobian (2 x 6) for left SE(3) perturbation
        const auto& Jp = pj.jacobian;
        const std::array<double, 6> Je_u = {
            Jp[0],
            Jp[1],
            Jp[2],
            -Jp[1] * Z + Jp[2] * Y,
            Jp[0] * Z - Jp[2] * X,
            -Jp[0] * Y + Jp[1] * X,
        };
        const std::array<double, 6> Je_v = {
            Jp[3],
            Jp[4],
            Jp[5],
            -Jp[4] * Z + Jp[5] * Y,
            Jp[3] * Z - Jp[5] * X,
            -Jp[3] * Y + Jp[4] * X,
        };

        for (int i = 0; i < P; ++i) {
          gc[static_cast<size_t>(i)] += w * (Jc_u[i] * ru + Jc_v[i] * rv);
          for (int j = 0; j < P; ++j) {
            U[static_cast<size_t>(i * P + j)] +=
                w * (Jc_u[i] * Jc_u[j] + Jc_v[i] * Jc_v[j]);
          }
          for (int j = 0; j < 6; ++j) {
            Wk[static_cast<size_t>(i * 6 + j)] +=
                w * (Jc_u[i] * Je_u[j] + Jc_v[i] * Je_v[j]);
          }
        }
        for (int i = 0; i < 6; ++i) {
          gk[static_cast<size_t>(i)] += w * (Je_u[i] * ru + Je_v[i] * rv);
          for (int j = 0; j < 6; ++j) {
            Vk[static_cast<size_t>(i * 6 + j)] +=
                w * (Je_u[i] * Je_u[j] + Je_v[i] * Je_v[j]);
          }
        }
      }
    }

    if (has_dist && dist_reg_weight > 0.0) {
      if (cam.distortion_model ==
          gpu_apriltags::DistortionModel::BrownConrady) {
        const std::array<double, 5> dvals = {cam.k1, cam.k2, cam.p1, cam.p2,
                                             cam.k3};
        const std::array<double, 5> dweights = {
            dist_reg_weight, dist_reg_weight, dist_reg_weight, dist_reg_weight,
            2.0 * dist_reg_weight};
        for (int d = 0; d < 5; ++d) {
          U[static_cast<size_t>((4 + d) * P + (4 + d))] += dweights[d];
          gc[static_cast<size_t>(4 + d)] += dweights[d] * dvals[d];
        }
      } else {
        const auto dweights = KannalaBrandtRegWeights(dist_reg_weight);
        for (int d = 0; d < 4; ++d) {
          U[static_cast<size_t>((4 + d) * P + (4 + d))] += dweights[d];
          gc[static_cast<size_t>(4 + d)] += dweights[d] * cam.fisheye_k[d];
        }
      }
    }

    bool accepted = false;
    for (int trial = 0; trial < kLmMaxInnerTrials; ++trial) {
      std::vector<double> S = U;
      for (int i = 0; i < P; ++i) {
        const double d =
            std::max(S[static_cast<size_t>(i * P + i)], kLmMinDiagFloor);
        S[static_cast<size_t>(i * P + i)] += lambda * d;
      }
      std::vector<double> rhs(static_cast<size_t>(P), 0.0);
      for (int i = 0; i < P; ++i) {
        rhs[static_cast<size_t>(i)] = -gc[static_cast<size_t>(i)];
      }

      std::vector<gpu_apriltags::Mat6> Vinv(M);
      bool all_spd = true;
      for (size_t k = 0; k < M; ++k) {
        gpu_apriltags::Mat6 Vd = Vs[k];
        for (int i = 0; i < 6; ++i) {
          const double d =
              std::max(Vd[static_cast<size_t>(i * 6 + i)], kLmMinDiagFloor);
          Vd[static_cast<size_t>(i * 6 + i)] += lambda * d;
        }
        if (!InvertSpd6x6(Vd, Vinv[k])) {
          all_spd = false;
          break;
        }

        std::vector<double> Yk(static_cast<size_t>(P * 6), 0.0);
        const auto& Wk = Ws[k];
        for (int i = 0; i < P; ++i) {
          for (int j = 0; j < 6; ++j) {
            double s = 0.0;
            for (int l = 0; l < 6; ++l) {
              s += Wk[static_cast<size_t>(i * 6 + l)] *
                   Vinv[k][static_cast<size_t>(l * 6 + j)];
            }
            Yk[static_cast<size_t>(i * 6 + j)] = s;
          }
        }
        for (int i = 0; i < P; ++i) {
          for (int j = 0; j < P; ++j) {
            double s = 0.0;
            for (int l = 0; l < 6; ++l) {
              s += Yk[static_cast<size_t>(i * 6 + l)] *
                   Wk[static_cast<size_t>(j * 6 + l)];
            }
            S[static_cast<size_t>(i * P + j)] -= s;
          }
          double g_contrib = 0.0;
          for (int l = 0; l < 6; ++l) {
            g_contrib += Yk[static_cast<size_t>(i * 6 + l)] *
                         gks[k][static_cast<size_t>(l)];
          }
          rhs[static_cast<size_t>(i)] += g_contrib;
        }
      }

      std::vector<double> dc;
      if (!all_spd || !SolveLinearSmall(P, S, rhs, dc)) {
        lambda = std::min(lambda * kLmLambdaIncreaseFactor, kLmMaxLambda);
        continue;
      }

      gpu_apriltags::CameraModel cand_cam = cam;
      cand_cam.fx += dc[0];
      cand_cam.fy += dc[1];
      cand_cam.cx += dc[2];
      cand_cam.cy += dc[3];
      if (has_dist) {
        if (cand_cam.distortion_model ==
            gpu_apriltags::DistortionModel::BrownConrady) {
          cand_cam.k1 += dc[4];
          cand_cam.k2 += dc[5];
          cand_cam.p1 += dc[6];
          cand_cam.p2 += dc[7];
          cand_cam.k3 += dc[8];
        } else if (cand_cam.distortion_model ==
                   gpu_apriltags::DistortionModel::KannalaBrandt) {
          cand_cam.fisheye_k[0] += dc[4];
          cand_cam.fisheye_k[1] += dc[5];
          cand_cam.fisheye_k[2] += dc[6];
          cand_cam.fisheye_k[3] += dc[7];
        }
      }

      const bool cam_sane =
          std::isfinite(cand_cam.fx) && std::isfinite(cand_cam.fy) &&
          std::isfinite(cand_cam.cx) && std::isfinite(cand_cam.cy) &&
          cand_cam.fx > kLmMinFocalPx && cand_cam.fy > kLmMinFocalPx &&
          cand_cam.fx < kLmMaxFocalRatio * cam.width &&
          cand_cam.fy < kLmMaxFocalRatio * cam.height &&
          cand_cam.cx > -kLmPrincipalMarginRatio * cam.width &&
          cand_cam.cx < (1.0 + kLmPrincipalMarginRatio) * cam.width &&
          cand_cam.cy > -kLmPrincipalMarginRatio * cam.height &&
          cand_cam.cy < (1.0 + kLmPrincipalMarginRatio) * cam.height;
      if (!cam_sane) {
        lambda = std::min(lambda * kLmLambdaIncreaseFactor, kLmMaxLambda);
        continue;
      }

      std::vector<gpu_apriltags::SE3> cand_poses = poses;
      bool poses_sane = true;
      for (size_t k = 0; k < M; ++k) {
        gpu_apriltags::Vec6 b_k{};
        for (int i = 0; i < 6; ++i) {
          double w_dc = 0.0;
          for (int p = 0; p < P; ++p) {
            w_dc += Ws[k][static_cast<size_t>(p * 6 + i)] *
                    dc[static_cast<size_t>(p)];
          }
          b_k[static_cast<size_t>(i)] = -(gks[k][static_cast<size_t>(i)] + w_dc);
        }
        const gpu_apriltags::Vec6 xi = gpu_apriltags::mat6_vec(Vinv[k], b_k);
        cand_poses[k] = gpu_apriltags::exp_se3(xi).compose(poses[k]);
        if (!(cand_poses[k].t[2] > kLmMinBoardDepthM)) {
          poses_sane = false;
          break;
        }
      }
      if (!poses_sane) {
        lambda = std::min(lambda * kLmLambdaIncreaseFactor, kLmMaxLambda);
        continue;
      }

      const double cand_cost = ComputeReprojCost(
          samples, cand_cam, cand_poses, has_dist ? dist_reg_weight : 0.0,
          huber_delta_px);
      if (cand_cost < current_cost) {
        const double rel_imp =
            (current_cost - cand_cost) / std::max(1.0, current_cost);
        cam = cand_cam;
        poses = std::move(cand_poses);
        current_cost = cand_cost;
        lambda = std::max(lambda * kLmLambdaDecreaseFactor, kLmMinLambda);
        accepted = true;
        if (rel_imp < kLmRelImprovementTol) return;
        break;
      }
      lambda = std::min(lambda * kLmLambdaIncreaseFactor, kLmMaxLambda);
    }

    if (!accepted) break;
  }
}

struct SchurUncertaintyStats {
  bool valid{false};
  double fx_uncertainty_px{0.0};
  double fy_uncertainty_px{0.0};
  double cx_uncertainty_px{0.0};
  double cy_uncertainty_px{0.0};
  double max_corner_uncertainty_px{0.0};
};

// Extracts and inverts the undamped P x P Schur complement S from the final L2
// solution to obtain Cov_intr = sigma^2 * S^{-1}, parameter standard
// deviations, and worst-case corner projection uncertainty across sample
// corners via J_proj * Cov_intr * J_proj^T.
SchurUncertaintyStats ComputeSchurUncertainty(
    const std::vector<CalibrationFrameSample>& samples,
    const gpu_apriltags::CameraModel& cam,
    const std::vector<gpu_apriltags::SE3>& poses, double dist_reg_weight,
    double raw_sq_sum, size_t total_pts) {
  SchurUncertaintyStats stats;
  const bool has_dist =
      cam.distortion_model != gpu_apriltags::DistortionModel::None;
  const int P = !has_dist
                    ? 4
                    : (cam.distortion_model ==
                               gpu_apriltags::DistortionModel::BrownConrady
                           ? 9
                           : 8);
  const size_t M = samples.size();
  if (M == 0 || total_pts == 0 || !std::isfinite(raw_sq_sum)) {
    return stats;
  }

  std::vector<double> U(static_cast<size_t>(P * P), 0.0);
  std::vector<gpu_apriltags::Mat6> Vs(M, gpu_apriltags::mat6_zero());
  std::vector<std::vector<double>> Ws(
      M, std::vector<double>(static_cast<size_t>(P * 6), 0.0));

  for (size_t k = 0; k < M; ++k) {
    const auto& T = poses[k];
    auto& Vk = Vs[k];
    auto& Wk = Ws[k];
    for (const auto& pt : samples[k].points) {
      const gpu_apriltags::Vec3 pc =
          T.transform_point({pt.obj_x_m, pt.obj_y_m, 0.0});
      const auto pj = cam.project_with_jacobian(pc);
      if (!pj.valid) continue;

      const double X = pc[0], Y = pc[1], Z = pc[2];
      std::array<double, 9> Jc_u{};
      std::array<double, 9> Jc_v{};
      ComputeIntrinsicJacobian(cam, pc, has_dist, Jc_u, Jc_v);

      const auto& Jp = pj.jacobian;
      const std::array<double, 6> Je_u = {
          Jp[0],
          Jp[1],
          Jp[2],
          -Jp[1] * Z + Jp[2] * Y,
          Jp[0] * Z - Jp[2] * X,
          -Jp[0] * Y + Jp[1] * X,
      };
      const std::array<double, 6> Je_v = {
          Jp[3],
          Jp[4],
          Jp[5],
          -Jp[4] * Z + Jp[5] * Y,
          Jp[3] * Z - Jp[5] * X,
          -Jp[3] * Y + Jp[4] * X,
      };

      for (int i = 0; i < P; ++i) {
        for (int j = 0; j < P; ++j) {
          U[static_cast<size_t>(i * P + j)] +=
              Jc_u[i] * Jc_u[j] + Jc_v[i] * Jc_v[j];
        }
        for (int j = 0; j < 6; ++j) {
          Wk[static_cast<size_t>(i * 6 + j)] +=
              Jc_u[i] * Je_u[j] + Jc_v[i] * Je_v[j];
        }
      }
      for (int i = 0; i < 6; ++i) {
        for (int j = 0; j < 6; ++j) {
          Vk[static_cast<size_t>(i * 6 + j)] +=
              Je_u[i] * Je_u[j] + Je_v[i] * Je_v[j];
        }
      }
    }
  }

  if (has_dist && dist_reg_weight > 0.0) {
    if (cam.distortion_model == gpu_apriltags::DistortionModel::BrownConrady) {
      const std::array<double, 5> dweights = {
          dist_reg_weight, dist_reg_weight, dist_reg_weight, dist_reg_weight,
          2.0 * dist_reg_weight};
      for (int d = 0; d < 5; ++d) {
        U[static_cast<size_t>((4 + d) * P + (4 + d))] += dweights[d];
      }
    } else {
      const auto dweights = KannalaBrandtRegWeights(dist_reg_weight);
      for (int d = 0; d < 4; ++d) {
        U[static_cast<size_t>((4 + d) * P + (4 + d))] += dweights[d];
      }
    }
  }

  std::vector<double> S = std::move(U);
  for (size_t k = 0; k < M; ++k) {
    gpu_apriltags::Mat6 V_inv{};
    if (!InvertSpd6x6(Vs[k], V_inv)) {
      return stats;
    }
    std::vector<double> Yk(static_cast<size_t>(P * 6), 0.0);
    const auto& Wk = Ws[k];
    for (int i = 0; i < P; ++i) {
      for (int j = 0; j < 6; ++j) {
        double s = 0.0;
        for (int l = 0; l < 6; ++l) {
          s += Wk[static_cast<size_t>(i * 6 + l)] *
               V_inv[static_cast<size_t>(l * 6 + j)];
        }
        Yk[static_cast<size_t>(i * 6 + j)] = s;
      }
    }
    for (int i = 0; i < P; ++i) {
      for (int j = 0; j < P; ++j) {
        double s = 0.0;
        for (int l = 0; l < 6; ++l) {
          s += Yk[static_cast<size_t>(i * 6 + l)] *
               Wk[static_cast<size_t>(j * 6 + l)];
        }
        S[static_cast<size_t>(i * P + j)] -= s;
      }
    }
  }
  for (int i = 0; i < P; ++i) {
    for (int j = i + 1; j < P; ++j) {
      const double sym = 0.5 * (S[static_cast<size_t>(i * P + j)] +
                                S[static_cast<size_t>(j * P + i)]);
      S[static_cast<size_t>(i * P + j)] = sym;
      S[static_cast<size_t>(j * P + i)] = sym;
    }
  }

  std::vector<double> S_inv;
  if (!InvertSymmetricSmall(P, S, S_inv)) {
    return stats;
  }

  const size_t n_scalar_res = 2 * total_pts;
  const size_t n_params = static_cast<size_t>(P) + 6 * M;
  const size_t dof =
      (n_scalar_res > n_params) ? (n_scalar_res - n_params) : 1u;
  const double sigma2 = std::max(0.0, raw_sq_sum / static_cast<double>(dof));

  std::vector<double> Cov(static_cast<size_t>(P * P), 0.0);
  for (size_t i = 0; i < Cov.size(); ++i) {
    Cov[i] = sigma2 * S_inv[i];
  }

  stats.fx_uncertainty_px = std::sqrt(std::max(0.0, Cov[0 * P + 0]));
  stats.fy_uncertainty_px = std::sqrt(std::max(0.0, Cov[1 * P + 1]));
  stats.cx_uncertainty_px = std::sqrt(std::max(0.0, Cov[2 * P + 2]));
  stats.cy_uncertainty_px = std::sqrt(std::max(0.0, Cov[3 * P + 3]));

  double max_corner_unc = 0.0;
  for (size_t k = 0; k < M; ++k) {
    const auto& T = poses[k];
    for (const auto& pt : samples[k].points) {
      const gpu_apriltags::Vec3 pc =
          T.transform_point({pt.obj_x_m, pt.obj_y_m, 0.0});
      if (!(pc[2] > kLmMinDiagFloor)) continue;
      std::array<double, 9> Jc_u{};
      std::array<double, 9> Jc_v{};
      ComputeIntrinsicJacobian(cam, pc, has_dist, Jc_u, Jc_v);

      double var_u = 0.0;
      double var_v = 0.0;
      for (int i = 0; i < P; ++i) {
        double cu_i = 0.0;
        double cv_i = 0.0;
        for (int j = 0; j < P; ++j) {
          const double cij = Cov[static_cast<size_t>(i * P + j)];
          cu_i += cij * Jc_u[j];
          cv_i += cij * Jc_v[j];
        }
        var_u += Jc_u[i] * cu_i;
        var_v += Jc_v[i] * cv_i;
      }
      const double unc = std::sqrt(std::max(0.0, var_u + var_v));
      if (std::isfinite(unc)) {
        max_corner_unc = std::max(max_corner_unc, unc);
      }
    }
  }
  stats.max_corner_uncertainty_px = max_corner_unc;
  stats.valid = std::isfinite(stats.fx_uncertainty_px) &&
                std::isfinite(stats.fy_uncertainty_px) &&
                std::isfinite(stats.cx_uncertainty_px) &&
                std::isfinite(stats.cy_uncertainty_px) &&
                std::isfinite(stats.max_corner_uncertainty_px);
  return stats;
}

// Refines only the 6-DOF extrinsics of a single view against fixed intrinsics.
double RefinePoseOnlyLM(const CalibrationFrameSample& sample,
                        const gpu_apriltags::CameraModel& cam,
                        gpu_apriltags::SE3& T, int max_iters) {
  auto eval_cost = [&](const gpu_apriltags::SE3& pose, double* out_sq,
                       size_t* out_cnt) -> double {
    double sq_sum = 0.0;
    size_t cnt = 0;
    for (const auto& pt : sample.points) {
      const gpu_apriltags::Vec3 pc =
          pose.transform_point({pt.obj_x_m, pt.obj_y_m, 0.0});
      const auto pr = cam.project(pc);
      if (!pr.valid) {
        sq_sum += kInvalidProjectionPenaltyPx2;
      } else {
        const double ru = pr.u - pt.img_u_px;
        const double rv = pr.v - pt.img_v_px;
        sq_sum += ru * ru + rv * rv;
      }
      ++cnt;
    }
    if (out_sq) *out_sq = sq_sum;
    if (out_cnt) *out_cnt = cnt;
    return 0.5 * sq_sum;
  };

  double current_cost = eval_cost(T, nullptr, nullptr);
  double lambda = kLmInitialLambda;

  for (int iter = 0; iter < max_iters; ++iter) {
    gpu_apriltags::Mat6 V = gpu_apriltags::mat6_zero();
    gpu_apriltags::Vec6 g{};
    g.fill(0.0);

    for (const auto& pt : sample.points) {
      const gpu_apriltags::Vec3 pc =
          T.transform_point({pt.obj_x_m, pt.obj_y_m, 0.0});
      const auto pj = cam.project_with_jacobian(pc);
      if (!pj.valid) continue;

      const double ru = pj.u - pt.img_u_px;
      const double rv = pj.v - pt.img_v_px;
      const double X = pc[0], Y = pc[1], Z = pc[2];
      const auto& Jp = pj.jacobian;
      const std::array<double, 6> Je_u = {
          Jp[0],
          Jp[1],
          Jp[2],
          -Jp[1] * Z + Jp[2] * Y,
          Jp[0] * Z - Jp[2] * X,
          -Jp[0] * Y + Jp[1] * X,
      };
      const std::array<double, 6> Je_v = {
          Jp[3],
          Jp[4],
          Jp[5],
          -Jp[4] * Z + Jp[5] * Y,
          Jp[3] * Z - Jp[5] * X,
          -Jp[3] * Y + Jp[4] * X,
      };

      for (int i = 0; i < 6; ++i) {
        g[static_cast<size_t>(i)] += Je_u[i] * ru + Je_v[i] * rv;
        for (int j = 0; j < 6; ++j) {
          V[static_cast<size_t>(i * 6 + j)] +=
              Je_u[i] * Je_u[j] + Je_v[i] * Je_v[j];
        }
      }
    }

    bool accepted = false;
    for (int trial = 0; trial < kLmMaxInnerTrials; ++trial) {
      gpu_apriltags::Mat6 Vd = V;
      gpu_apriltags::Vec6 rhs{};
      for (int i = 0; i < 6; ++i) {
        const double d =
            std::max(Vd[static_cast<size_t>(i * 6 + i)], kLmMinDiagFloor);
        Vd[static_cast<size_t>(i * 6 + i)] += lambda * d;
        rhs[static_cast<size_t>(i)] = -g[static_cast<size_t>(i)];
      }
      gpu_apriltags::Vec6 xi{};
      if (!gpu_apriltags::cholesky_solve_6x6(Vd, rhs, xi)) {
        lambda = std::min(lambda * kLmLambdaIncreaseFactor, kLmMaxLambda);
        continue;
      }
      const gpu_apriltags::SE3 cand = gpu_apriltags::exp_se3(xi).compose(T);
      if (!(cand.t[2] > kLmMinBoardDepthM)) {
        lambda = std::min(lambda * kLmLambdaIncreaseFactor, kLmMaxLambda);
        continue;
      }
      const double cand_cost = eval_cost(cand, nullptr, nullptr);
      if (cand_cost < current_cost) {
        const double rel_imp =
            (current_cost - cand_cost) / std::max(1.0, current_cost);
        T = cand;
        current_cost = cand_cost;
        lambda = std::max(lambda * kLmLambdaDecreaseFactor, kLmMinLambda);
        accepted = true;
        if (rel_imp < kLmRelImprovementTol) break;
        break;
      }
      lambda = std::min(lambda * kLmLambdaIncreaseFactor, kLmMaxLambda);
    }
    if (!accepted) break;
  }

  double sq = 0.0;
  size_t cnt = 0;
  eval_cost(T, &sq, &cnt);
  return (cnt > 0) ? std::sqrt(sq / static_cast<double>(cnt))
                   : kUnknownReprojErrorPx;
}

// Runs K-fold (K = min(kCvMaxFolds, num_active_views)) held-out cross-validation:
// fits intrinsics on K-1 folds, refines only extrinsics on the held-out fold,
// and returns RMS reprojection error across all held-out points.
double ComputeHeldOutCrossValidationRms(
    const std::vector<CalibrationFrameSample>& samples,
    const std::vector<gpu_apriltags::Mat3>& Hs, int width, int height,
    gpu_apriltags::DistortionModel target_model) {
  const size_t M = samples.size();
  if (M < 2 || Hs.size() != M) return kUnknownReprojErrorPx;
  const size_t K = std::min(kCvMaxFolds, M);

  double cv_sq_sum = 0.0;
  size_t cv_cnt = 0;

  for (size_t f = 0; f < K; ++f) {
    std::vector<CalibrationFrameSample> train_samples;
    std::vector<gpu_apriltags::Mat3> train_Hs;
    std::vector<size_t> test_indices;
    train_samples.reserve(M);
    train_Hs.reserve(M);
    // Use contiguous block folds rather than interleaved (i % K) so temporally
    // adjacent views from a slow board sweep do not leak into both train and
    // test sets.
    const size_t fold_begin = (f * M) / K;
    const size_t fold_end = ((f + 1) * M) / K;
    for (size_t i = 0; i < M; ++i) {
      if (i >= fold_begin && i < fold_end) {
        test_indices.push_back(i);
      } else {
        train_samples.push_back(samples[i]);
        train_Hs.push_back(Hs[i]);
      }
    }
    if (train_samples.empty() || test_indices.empty()) continue;

    gpu_apriltags::CameraModel fold_cam;
    fold_cam.width = width;
    fold_cam.height = height;
    fold_cam.distortion_model = target_model;
    InitializeIntrinsicsZhang(train_Hs, width, height, fold_cam);

    std::vector<gpu_apriltags::SE3> train_poses;
    train_poses.reserve(train_Hs.size());
    for (const auto& H : train_Hs) {
      train_poses.push_back(PoseFromHomography(H, fold_cam));
    }

    fold_cam.distortion_model = gpu_apriltags::DistortionModel::None;
    RunBundleAdjustmentLM(train_samples, fold_cam, train_poses, false,
                          kCvStage1Iters, 0.0, kHuberDeltaPx);
    fold_cam.distortion_model = target_model;
    if (target_model != gpu_apriltags::DistortionModel::None) {
      RunBundleAdjustmentLM(train_samples, fold_cam, train_poses, true,
                            kCvStage2DistIters, kDistortionRegWeight,
                            kHuberDeltaPx);
      RunBundleAdjustmentLM(train_samples, fold_cam, train_poses, true,
                            kCvFinalPolishIters, kDistortionRegWeight, 0.0);
    } else {
      RunBundleAdjustmentLM(train_samples, fold_cam, train_poses, false,
                            kCvFinalPolishIters, 0.0, 0.0);
    }

    if (!std::isfinite(fold_cam.fx) || !std::isfinite(fold_cam.fy) ||
        !(fold_cam.fx > kMinConvergedFocalPx) ||
        !(fold_cam.fy > kMinConvergedFocalPx)) {
      for (size_t idx : test_indices) {
        cv_sq_sum += kCvInvalidProjectionPenaltyPx2 *
                     static_cast<double>(samples[idx].points.size());
        cv_cnt += samples[idx].points.size();
      }
      continue;
    }

    for (size_t idx : test_indices) {
      gpu_apriltags::SE3 T_test = PoseFromHomography(Hs[idx], fold_cam);
      (void)RefinePoseOnlyLM(samples[idx], fold_cam, T_test,
                             kCvTestPoseRefineIters);
      for (const auto& pt : samples[idx].points) {
        const gpu_apriltags::Vec3 pc =
            T_test.transform_point({pt.obj_x_m, pt.obj_y_m, 0.0});
        const auto pr = fold_cam.project(pc);
        if (!pr.valid) {
          cv_sq_sum += kCvInvalidProjectionPenaltyPx2;
        } else {
          const double ru = pr.u - pt.img_u_px;
          const double rv = pr.v - pt.img_v_px;
          cv_sq_sum += ru * ru + rv * rv;
        }
        ++cv_cnt;
      }
    }
  }

  return (cv_cnt > 0) ? std::sqrt(cv_sq_sum / static_cast<double>(cv_cnt))
                      : kUnknownReprojErrorPx;
}

const char* CellName(int row, int col) noexcept {
  static constexpr const char* kNames[kCalibrationCoverageGridDim]
                                     [kCalibrationCoverageGridDim] = {
      {"top-left corner", "top-center", "top-right corner"},
      {"middle-left edge", "center", "middle-right edge"},
      {"bottom-left corner", "bottom-center", "bottom-right corner"},
  };
  return kNames[std::clamp(row, 0, kCalibrationCoverageGridDim - 1)]
               [std::clamp(col, 0, kCalibrationCoverageGridDim - 1)];
}

double ComputeSkewScore(const std::vector<CalibrationPoint>& pts,
                        const gpu_apriltags::Mat3& H) {
  double xmin = std::numeric_limits<double>::infinity();
  double xmax = -std::numeric_limits<double>::infinity();
  double ymin = std::numeric_limits<double>::infinity();
  double ymax = -std::numeric_limits<double>::infinity();
  for (const auto& p : pts) {
    xmin = std::min(xmin, p.obj_x_m);
    xmax = std::max(xmax, p.obj_x_m);
    ymin = std::min(ymin, p.obj_y_m);
    ymax = std::max(ymax, p.obj_y_m);
  }
  const double obj_w = xmax - xmin;
  const double obj_h = ymax - ymin;
  if (!(obj_w > kSkewGeometryEps) || !(obj_h > kSkewGeometryEps)) return 0.0;

  const std::array<std::array<double, 2>, 4> obj_quad = {{
      {xmin, ymax},
      {xmax, ymax},
      {xmax, ymin},
      {xmin, ymin},
  }};
  std::array<std::array<double, 2>, 4> q{};
  for (int i = 0; i < 4; ++i) {
    const double x = obj_quad[i][0];
    const double y = obj_quad[i][1];
    const double w = H[6] * x + H[7] * y + H[8];
    if (std::abs(w) < kHomographyDegenerateEps) return 0.0;
    q[i] = {(H[0] * x + H[1] * y + H[2]) / w,
            (H[3] * x + H[4] * y + H[5]) / w};
  }

  auto dist = [](const std::array<double, 2>& a,
                 const std::array<double, 2>& b) {
    return std::hypot(b[0] - a[0], b[1] - a[1]);
  };
  const double l_bot = dist(q[0], q[1]);
  const double l_right = dist(q[1], q[2]);
  const double l_top = dist(q[2], q[3]);
  const double l_left = dist(q[3], q[0]);
  if (!(l_bot > 1.0 && l_right > 1.0 && l_top > 1.0 && l_left > 1.0)) {
    return 0.0;
  }

  const double horiz_f =
      std::abs(l_left - l_right) / std::max(l_left, l_right);
  const double vert_f = std::abs(l_top - l_bot) / std::max(l_top, l_bot);

  double max_abs_cos = 0.0;
  for (int i = 0; i < 4; ++i) {
    const auto& prev = q[(i + 3) % 4];
    const auto& cur = q[i];
    const auto& next = q[(i + 1) % 4];
    const double e1x = prev[0] - cur[0], e1y = prev[1] - cur[1];
    const double e2x = next[0] - cur[0], e2y = next[1] - cur[1];
    const double denom = std::hypot(e1x, e1y) * std::hypot(e2x, e2y);
    if (denom > kSkewGeometryEps) {
      max_abs_cos =
          std::max(max_abs_cos, std::abs((e1x * e2x + e1y * e2y) / denom));
    }
  }

  const double obj_aspect = obj_w / obj_h;
  const double img_aspect = (0.5 * (l_top + l_bot)) / (0.5 * (l_left + l_right));
  const double aspect_dev =
      (img_aspect > kSkewGeometryEps && obj_aspect > kSkewGeometryEps)
          ? std::abs(std::log(img_aspect / obj_aspect))
          : 0.0;

  return std::max({horiz_f, vert_f, max_abs_cos, aspect_dev});
}

bool ValidateNonFoldingCameraModel(
    const gpu_apriltags::CameraModel& cam,
    const std::vector<CalibrationFrameSample>& samples, std::string* err) {
  std::vector<std::array<double, 2>> sample_pts;
  for (const auto& s : samples) {
    for (const auto& pt : s.points) {
      sample_pts.push_back({pt.img_u_px, pt.img_v_px});
    }
  }
  return vision::ValidateNonFoldingCameraModel(cam, sample_pts, err);
}

uint32_t ExtractBoardPoints(const std::vector<TagDetection>& tags,
                            const CalibrationBoardSpec& board,
                            std::vector<CalibrationPoint>* out_pts) {
  uint32_t matched_tags = 0;
  if (!board.tags.empty()) {
    std::unordered_set<int32_t> seen_ids;
    for (const auto& det : tags) {
      if (det.hamming > kMaxCalibrationTagHamming) continue;
      if (!seen_ids.insert(det.tag_id).second) continue;
      for (const auto& bt : board.tags) {
        if (bt.tag_id != det.tag_id) continue;
        ++matched_tags;
        if (out_pts) {
          const double h = 0.5 * bt.tag_size_m;
          const std::array<std::array<double, 2>, 4> local = {{
              {bt.center_x_m - h, bt.center_y_m + h},
              {bt.center_x_m + h, bt.center_y_m + h},
              {bt.center_x_m + h, bt.center_y_m - h},
              {bt.center_x_m - h, bt.center_y_m - h},
          }};
          for (size_t i = 0; i < 4; ++i) {
            out_pts->push_back(CalibrationPoint{
                local[i][0], local[i][1], det.corners_px[i][0],
                det.corners_px[i][1]});
          }
        }
        break;
      }
    }
  } else {
    const TagDetection* best = nullptr;
    double best_area = 0.0;
    for (const auto& det : tags) {
      if (det.hamming > kMaxCalibrationTagHamming) continue;
      double area2 = 0.0;
      for (int i = 0; i < 4; ++i) {
        const int j = (i + 1) % 4;
        area2 += det.corners_px[static_cast<size_t>(i)][0] *
                     det.corners_px[static_cast<size_t>(j)][1] -
                 det.corners_px[static_cast<size_t>(j)][0] *
                     det.corners_px[static_cast<size_t>(i)][1];
      }
      const double area = 0.5 * std::abs(area2);
      if (area > best_area) {
        best_area = area;
        best = &det;
      }
    }
    if (best) {
      matched_tags = 1;
      if (out_pts) {
        const double sz =
            board.tag_size_m > 0.0 ? board.tag_size_m : board.default_tag_size_m;
        const double h = 0.5 * sz;
        const std::array<std::array<double, 2>, 4> local = {{
            {-h, h},
            {h, h},
            {h, -h},
            {-h, -h},
        }};
        for (size_t i = 0; i < 4; ++i) {
          out_pts->push_back(CalibrationPoint{
              local[i][0], local[i][1], best->corners_px[i][0],
              best->corners_px[i][1]});
        }
      }
    }
  }
  return matched_tags;
}

}  // namespace

CalibrationBoardSpec CalibrationBoardSpec::MakeSingleTag(double tag_size_m) {
  CalibrationBoardSpec spec;
  spec.name = "single_tag";
  spec.board_type = "single_tag";
  spec.cols = 1;
  spec.rows = 1;
  spec.tag_size_m = tag_size_m > 0.0 ? tag_size_m : kFrcAprilTagSizeM;
  spec.tag_spacing_ratio = 0.0;
  spec.first_tag_id = 0;
  spec.default_tag_size_m = spec.tag_size_m;
  return spec;
}

CalibrationBoardSpec CalibrationBoardSpec::MakeAprilGrid(int cols, int rows,
                                                         double tag_size_m,
                                                         double tag_spacing_m,
                                                         int32_t first_id) {
  const int c_clamped = std::clamp(cols, kMinAprilGridDim, kMaxAprilGridDim);
  const int r_clamped = std::clamp(rows, kMinAprilGridDim, kMaxAprilGridDim);
  const double sz =
      tag_size_m > 0.0 ? tag_size_m : kDefaultAprilGridTagSizeM;
  const double sp = std::max(0.0, tag_spacing_m);

  CalibrationBoardSpec spec;
  spec.name =
      "aprilgrid_" + std::to_string(c_clamped) + "x" + std::to_string(r_clamped);
  spec.board_type = "aprilgrid";
  spec.cols = c_clamped;
  spec.rows = r_clamped;
  spec.tag_size_m = sz;
  spec.tag_spacing_ratio = sp / sz;
  spec.first_tag_id = first_id;
  spec.default_tag_size_m = sz;

  const double pitch = sz + sp;
  const double x0 = -0.5 * static_cast<double>(c_clamped - 1) * pitch;
  const double y0 = -0.5 * static_cast<double>(r_clamped - 1) * pitch;
  int32_t id = first_id;
  for (int r = 0; r < r_clamped; ++r) {
    for (int c = 0; c < c_clamped; ++c) {
      CalibrationBoardTag t;
      t.tag_id = id++;
      t.center_x_m = x0 + static_cast<double>(c) * pitch;
      t.center_y_m = y0 + static_cast<double>(r) * pitch;
      t.tag_size_m = sz;
      spec.tags.push_back(t);
    }
  }
  return spec;
}

CalibrationBoardSpec CalibrationBoardSpec::MakeAprilGridByRatio(
    int cols, int rows, double tag_size_m, double tag_spacing_ratio,
    int32_t first_id) {
  const double sz =
      tag_size_m > 0.0 ? tag_size_m : kDefaultAprilGridTagSizeM;
  const double ratio = std::clamp(tag_spacing_ratio, kMinAprilGridSpacingRatio,
                                  kMaxAprilGridSpacingRatio);
  return MakeAprilGrid(cols, rows, sz, sz * ratio, first_id);
}

nlohmann::json CalibrationBoardSpec::ToJson() const {
  return {
      {"board_type", board_type},
      {"cols", cols},
      {"rows", rows},
      {"tag_size_m", tag_size_m},
      {"tag_spacing_ratio", tag_spacing_ratio},
      {"first_tag_id", first_tag_id},
  };
}

CalibrationBoardSpec CalibrationSessionOptions::BuildBoardSpec() const {
  if (board_type == "single_tag") {
    return CalibrationBoardSpec::MakeSingleTag(
        tag_size_m > 0.0 ? tag_size_m : kFrcAprilTagSizeM);
  }
  return CalibrationBoardSpec::MakeAprilGridByRatio(
      cols, rows, tag_size_m > 0.0 ? tag_size_m : kDefaultAprilGridTagSizeM,
      tag_spacing_ratio, first_tag_id);
}

void CalibrationSession::Start(const CalibrationSessionOptions& options) {
  options_ = options;
  if (options_.board_type != "single_tag") {
    options_.board_type = "aprilgrid";
  }
  options_.cols = std::clamp(options_.cols, kMinAprilGridDim, kMaxAprilGridDim);
  options_.rows = std::clamp(options_.rows, kMinAprilGridDim, kMaxAprilGridDim);
  if (!(options_.tag_size_m > 0.0)) {
    options_.tag_size_m = (options_.board_type == "single_tag")
                              ? kFrcAprilTagSizeM
                              : kDefaultAprilGridTagSizeM;
  }
  options_.tag_spacing_ratio =
      std::clamp(options_.tag_spacing_ratio, kMinAprilGridSpacingRatio,
                 kMaxAprilGridSpacingRatio);
  if (options_.min_solve_samples < kHardMinSolveSamples) {
    options_.min_solve_samples = kHardMinSolveSamples;
  }
  if (options_.min_samples < options_.min_solve_samples) {
    options_.min_samples = options_.min_solve_samples;
  }
  board_spec_ = options_.BuildBoardSpec();
  state_ = CalibrationSessionState::kCapturing;
  samples_.clear();
  for (auto& row : coverage_grid_) row.fill(0);
  scale_near_ = 0;
  scale_mid_ = 0;
  scale_far_ = 0;
  skewed_count_ = 0;
  flat_count_ = 0;
  live_board_detected_ = false;
  live_matched_tags_ = 0;
  live_matched_corners_ = 0;
  last_result_.reset();
}

void CalibrationSession::Start(std::string camera_key, uint32_t width,
                               uint32_t height,
                               gpu_apriltags::DistortionModel model) {
  CalibrationSessionOptions opts;
  opts.camera_key = std::move(camera_key);
  opts.width = width;
  opts.height = height;
  opts.distortion_model = model;
  Start(opts);
}

void CalibrationSession::Cancel() {
  state_ = CalibrationSessionState::kIdle;
  samples_.clear();
  for (auto& row : coverage_grid_) row.fill(0);
  scale_near_ = 0;
  scale_mid_ = 0;
  scale_far_ = 0;
  skewed_count_ = 0;
  flat_count_ = 0;
  live_board_detected_ = false;
  live_matched_tags_ = 0;
  live_matched_corners_ = 0;
}

void CalibrationSession::UpdateLivePreview(
    const std::vector<TagDetection>& tags) {
  if (state_ != CalibrationSessionState::kCapturing) {
    live_board_detected_ = false;
    live_matched_tags_ = 0;
    live_matched_corners_ = 0;
    return;
  }
  const uint32_t matched = ExtractBoardPoints(tags, board_spec_, nullptr);
  live_matched_tags_ = matched;
  live_matched_corners_ = matched * 4u;
  const uint32_t min_req =
      (board_spec_.board_type == "aprilgrid" && board_spec_.tags.size() >= 2)
          ? 2u
          : 1u;
  live_board_detected_ = (matched >= min_req);
}

uint32_t CalibrationSession::cells_covered() const noexcept {
  uint32_t covered = 0;
  for (const auto& row : coverage_grid_) {
    for (uint32_t c : row) {
      if (c > 0) ++covered;
    }
  }
  return covered;
}

bool CalibrationSession::ready_to_solve() const noexcept {
  if (state_ != CalibrationSessionState::kCapturing) return false;
  if (samples_.size() < options_.min_samples) return false;
  if (cells_covered() < options_.min_cells_covered) return false;
  const uint32_t scale_buckets_hit = (scale_near_ > 0 ? 1u : 0u) +
                                     (scale_mid_ > 0 ? 1u : 0u) +
                                     (scale_far_ > 0 ? 1u : 0u);
  if (scale_buckets_hit < kMinScaleBucketsRequired) return false;
  if (skewed_count_ < options_.min_skewed_samples) return false;
  return true;
}

std::string CalibrationSession::guidance() const {
  if (state_ == CalibrationSessionState::kIdle) {
    return "Start calibration to begin capturing samples.";
  }
  if (state_ == CalibrationSessionState::kSolved && last_result_.has_value()) {
    return "Calibration complete (" + last_result_->record.quality_label +
           " quality).";
  }
  if (state_ == CalibrationSessionState::kFailed && last_result_.has_value()) {
    return "Calibration failed: " + last_result_->error;
  }
  if (samples_.empty()) {
    return "Hold the calibration board in the center of the view and capture a sample.";
  }

  constexpr std::array<std::pair<int, int>, 4> kCorners = {
      {{0, 0}, {0, 2}, {2, 0}, {2, 2}}};
  for (const auto& [r, c] : kCorners) {
    if (coverage_grid_[static_cast<size_t>(r)][static_cast<size_t>(c)] == 0) {
      return std::string("Move board to ") + CellName(r, c);
    }
  }

  if (scale_near_ == 0) {
    return "Move board closer to the camera (fill ~50% of frame)";
  }
  if (scale_far_ == 0) {
    return "Move board farther from the camera for a far sample";
  }
  if (scale_mid_ == 0) {
    return "Hold board at mid-range distance from the camera";
  }

  if (skewed_count_ < options_.min_skewed_samples) {
    return "Tilt the board 25-35 degrees (left/right or up/down) for perspective skew";
  }

  if (cells_covered() < options_.min_cells_covered) {
    for (int r = 0; r < 3; ++r) {
      for (int c = 0; c < 3; ++c) {
        if (coverage_grid_[static_cast<size_t>(r)][static_cast<size_t>(c)] ==
            0) {
          return std::string("Move board to ") + CellName(r, c);
        }
      }
    }
  }

  if (samples_.size() < options_.min_samples) {
    const uint32_t rem =
        options_.min_samples - static_cast<uint32_t>(samples_.size());
    return "Capture " + std::to_string(rem) +
           " more varied sample(s) across angles and distances";
  }

  return "Great coverage! Ready to solve calibration (or capture more samples).";
}

CalibrationSampleResult CalibrationSession::AddFrameSample(
    const CalibrationFrameSample& sample) {
  CalibrationSampleResult out;
  if (state_ != CalibrationSessionState::kCapturing) {
    out.accepted = false;
    out.reason = "calibration session is not active";
    out.guidance = guidance();
    return out;
  }
  if (sample.points.size() < kMinPlanarCorners) {
    out.accepted = false;
    out.reason = "need at least 4 planar board/tag corners per frame";
    out.guidance = guidance();
    return out;
  }

  const double W = static_cast<double>(options_.width);
  const double H_img = static_cast<double>(options_.height);
  if (!(W > 0.0 && H_img > 0.0)) {
    out.accepted = false;
    out.reason = "invalid session image dimensions";
    out.guidance = guidance();
    return out;
  }

  double sum_u = 0.0, sum_v = 0.0;
  double u_min = std::numeric_limits<double>::infinity();
  double u_max = -std::numeric_limits<double>::infinity();
  double v_min = std::numeric_limits<double>::infinity();
  double v_max = -std::numeric_limits<double>::infinity();

  for (const auto& pt : sample.points) {
    if (!std::isfinite(pt.obj_x_m) || !std::isfinite(pt.obj_y_m) ||
        !std::isfinite(pt.img_u_px) || !std::isfinite(pt.img_v_px)) {
      out.accepted = false;
      out.reason = "sample contains non-finite coordinates";
      out.guidance = guidance();
      return out;
    }
    sum_u += pt.img_u_px;
    sum_v += pt.img_v_px;
    u_min = std::min(u_min, pt.img_u_px);
    u_max = std::max(u_max, pt.img_u_px);
    v_min = std::min(v_min, pt.img_v_px);
    v_max = std::max(v_max, pt.img_v_px);
  }

  const double mean_u = sum_u / static_cast<double>(sample.points.size());
  const double mean_v = sum_v / static_cast<double>(sample.points.size());
  if (mean_u < 0.0 || mean_u >= W || mean_v < 0.0 || mean_v >= H_img) {
    out.accepted = false;
    out.reason = "sample centroid lies outside image bounds";
    out.guidance = guidance();
    return out;
  }
  if ((u_max - u_min) < kMinBoardSpanPx || (v_max - v_min) < kMinBoardSpanPx) {
    out.accepted = false;
    out.reason = "board/tag appears too small in frame (< 12 px)";
    out.guidance = guidance();
    return out;
  }

  gpu_apriltags::Mat3 H_est{};
  if (!EstimateHomographyDLT(sample.points, H_est)) {
    out.accepted = false;
    out.reason = "degenerate or collinear corners";
    out.guidance = guidance();
    return out;
  }

  const int col = std::clamp(
      static_cast<int>(mean_u * static_cast<double>(kCalibrationCoverageGridDim) /
                       W),
      0, kCalibrationCoverageGridDim - 1);
  const int row = std::clamp(
      static_cast<int>(mean_v * static_cast<double>(kCalibrationCoverageGridDim) /
                       H_img),
      0, kCalibrationCoverageGridDim - 1);
  coverage_grid_[static_cast<size_t>(row)][static_cast<size_t>(col)] += 1;

  const double span = std::max((u_max - u_min) / W, (v_max - v_min) / H_img);
  if (span < kFarScaleSpanThreshold) {
    ++scale_far_;
    out.scale_bucket = "far";
  } else if (span < kMidScaleSpanThreshold) {
    ++scale_mid_;
    out.scale_bucket = "mid";
  } else {
    ++scale_near_;
    out.scale_bucket = "near";
  }

  const double skew = ComputeSkewScore(sample.points, H_est);
  const bool is_skewed = (skew >= kSkewedScoreThreshold);
  if (is_skewed) {
    ++skewed_count_;
  } else {
    ++flat_count_;
  }

  RecordedSample rec;
  rec.id = next_sample_id_++;
  rec.sample = sample;
  rec.cell_row = row;
  rec.cell_col = col;
  rec.scale_bucket = out.scale_bucket;
  rec.skewed = is_skewed;
  rec.skew_score = skew;
  rec.reproj_error_px = kUnknownReprojErrorPx;
  samples_.push_back(std::move(rec));

  out.accepted = true;
  out.sample_id = samples_.back().id;
  out.reason = "accepted";
  out.cell_row = row;
  out.cell_col = col;
  out.skewed = is_skewed;
  out.skew_score = skew;
  out.guidance = guidance();
  return out;
}

void CalibrationSession::RecomputeCoverageStats() {
  for (auto& row : coverage_grid_) row.fill(0);
  scale_near_ = 0;
  scale_mid_ = 0;
  scale_far_ = 0;
  skewed_count_ = 0;
  flat_count_ = 0;
  for (const auto& s : samples_) {
    if (s.cell_row >= 0 && s.cell_row < 3 && s.cell_col >= 0 &&
        s.cell_col < 3) {
      coverage_grid_[static_cast<size_t>(s.cell_row)]
                    [static_cast<size_t>(s.cell_col)] += 1;
    }
    if (s.scale_bucket == "far") {
      ++scale_far_;
    } else if (s.scale_bucket == "mid") {
      ++scale_mid_;
    } else {
      ++scale_near_;
    }
    if (s.skewed) {
      ++skewed_count_;
    } else {
      ++flat_count_;
    }
  }
}

bool CalibrationSession::RemoveSample(uint64_t sample_id) {
  auto it = std::find_if(samples_.begin(), samples_.end(),
                         [sample_id](const RecordedSample& s) {
                           return s.id == sample_id;
                         });
  if (it == samples_.end()) return false;
  samples_.erase(it);
  for (auto& s : samples_) {
    s.reproj_error_px = kUnknownReprojErrorPx;
  }
  RecomputeCoverageStats();
  last_result_.reset();
  if (samples_.empty()) {
    state_ = CalibrationSessionState::kIdle;
    live_board_detected_ = false;
    live_matched_tags_ = 0;
    live_matched_corners_ = 0;
  } else {
    state_ = CalibrationSessionState::kCapturing;
  }
  return true;
}

CalibrationSampleResult CalibrationSession::AddTagDetectionsSample(
    const std::vector<TagDetection>& tags, int64_t timestamp_ns) {
  UpdateLivePreview(tags);
  return AddTagDetectionsSample(tags, board_spec_, timestamp_ns);
}

CalibrationSampleResult CalibrationSession::AddTagDetectionsSample(
    const std::vector<TagDetection>& tags, const CalibrationBoardSpec& board,
    int64_t timestamp_ns) {
  CalibrationFrameSample sample;
  sample.timestamp_ns = timestamp_ns;
  const uint32_t matched = ExtractBoardPoints(tags, board, &sample.points);
  if (board.board_type == "aprilgrid" && board.tags.size() >= 2 &&
      matched < 2u) {
    CalibrationSampleResult out;
    out.accepted = false;
    out.reason = "need at least 2 matching AprilGrid tags visible (saw " +
                 std::to_string(matched) + ")";
    out.guidance = guidance();
    return out;
  }
  return AddFrameSample(sample);
}

CalibrationSolveResult CalibrationSession::Solve(
    CameraConfigEntry* save_target) {
  CalibrationSolveResult res;
  if (state_ != CalibrationSessionState::kCapturing &&
      state_ != CalibrationSessionState::kSolved) {
    res.success = false;
    res.error = "calibration session is not active";
    last_result_ = res;
    return res;
  }
  const uint32_t scale_buckets_hit = (scale_near_ > 0 ? 1u : 0u) +
                                     (scale_mid_ > 0 ? 1u : 0u) +
                                     (scale_far_ > 0 ? 1u : 0u);
  if (samples_.size() < options_.min_samples ||
      cells_covered() < options_.min_cells_covered ||
      scale_buckets_hit < kMinScaleBucketsRequired ||
      skewed_count_ < options_.min_skewed_samples) {
    res.success = false;
    if (samples_.size() < options_.min_samples) {
      res.error = "need at least " + std::to_string(options_.min_samples) +
                  " samples to solve (currently have " +
                  std::to_string(samples_.size()) + ")";
    } else if (cells_covered() < options_.min_cells_covered) {
      res.error = "need at least " +
                  std::to_string(options_.min_cells_covered) +
                  " grid cells covered (currently " +
                  std::to_string(cells_covered()) + ")";
    } else if (scale_buckets_hit < kMinScaleBucketsRequired) {
      res.error = "need samples across at least 2 distance buckets (near/mid/far)";
    } else {
      res.error = "need at least " +
                  std::to_string(options_.min_skewed_samples) +
                  " tilted/skewed samples (currently " +
                  std::to_string(skewed_count_) + ")";
    }
    last_result_ = res;
    return res;
  }

  std::vector<gpu_apriltags::Mat3> Hs;
  std::vector<CalibrationFrameSample> valid_samples;
  std::vector<size_t> valid_sample_indices;
  Hs.reserve(samples_.size());
  valid_samples.reserve(samples_.size());
  valid_sample_indices.reserve(samples_.size());
  for (size_t i = 0; i < samples_.size(); ++i) {
    gpu_apriltags::Mat3 H{};
    if (EstimateHomographyDLT(samples_[i].sample.points, H)) {
      Hs.push_back(H);
      valid_samples.push_back(samples_[i].sample);
      valid_sample_indices.push_back(i);
    }
  }
  if (valid_samples.size() < options_.min_solve_samples) {
    res.success = false;
    res.error = "too few non-degenerate planar samples to solve";
    state_ = CalibrationSessionState::kFailed;
    last_result_ = res;
    return res;
  }

  gpu_apriltags::CameraModel cam;
  cam.width = static_cast<int>(options_.width);
  cam.height = static_cast<int>(options_.height);
  cam.distortion_model = options_.distortion_model;

  InitializeIntrinsicsZhang(Hs, cam.width, cam.height, cam);

  std::vector<gpu_apriltags::SE3> poses;
  poses.reserve(valid_samples.size());
  for (const auto& H : Hs) {
    poses.push_back(PoseFromHomography(H, cam));
  }

  // Stage 1: optimize pinhole intrinsics + per-view poses (Huber IRLS).
  const auto target_model = cam.distortion_model;
  cam.distortion_model = gpu_apriltags::DistortionModel::None;
  RunBundleAdjustmentLM(valid_samples, cam, poses, false,
                        kStage1PinholeMaxIters, 0.0, kHuberDeltaPx);

  // Stage 2: jointly optimize intrinsics + distortion (including k3) + poses
  // with Huber IRLS so single corrupted frames cannot hijack the solve.
  cam.distortion_model = target_model;
  if (target_model != gpu_apriltags::DistortionModel::None) {
    RunBundleAdjustmentLM(valid_samples, cam, poses, true,
                          kStage2DistortionMaxIters, kDistortionRegWeight,
                          kHuberDeltaPx);
  } else {
    RunBundleAdjustmentLM(valid_samples, cam, poses, false,
                          kStage2PinholeMaxIters, 0.0, kHuberDeltaPx);
  }

  // Per-frame outlier rejection: drop frames whose RMS dramatically exceeds
  // the cohort median while retaining at least `min_solve_samples`.
  std::vector<double> frame_rms;
  size_t total_pts = 0;
  double raw_sq_sum = 0.0;
  ComputeReprojCost(valid_samples, cam, poses, 0.0, 0.0, &total_pts,
                    &raw_sq_sum, &frame_rms);

  uint32_t outliers_rejected = 0;
  std::vector<size_t> rejected_sample_indices;
  if (valid_samples.size() > options_.min_solve_samples &&
      frame_rms.size() == valid_samples.size()) {
    std::vector<double> sorted_rms = frame_rms;
    std::sort(sorted_rms.begin(), sorted_rms.end());
    const double median_rms = sorted_rms[sorted_rms.size() / 2];
    const double outlier_thresh =
        std::max(kOutlierRmsFloorPx, kOutlierMedianRmsMultiplier * median_rms);

    std::vector<size_t> inlier_idxs;
    inlier_idxs.reserve(valid_samples.size());
    for (size_t k = 0; k < valid_samples.size(); ++k) {
      if (frame_rms[k] <= outlier_thresh) {
        inlier_idxs.push_back(k);
      }
    }
    if (inlier_idxs.size() >= options_.min_solve_samples &&
        inlier_idxs.size() < valid_samples.size()) {
      outliers_rejected =
          static_cast<uint32_t>(valid_samples.size() - inlier_idxs.size());
      std::vector<CalibrationFrameSample> inlier_samples;
      std::vector<gpu_apriltags::SE3> inlier_poses;
      std::vector<gpu_apriltags::Mat3> inlier_Hs;
      std::vector<size_t> inlier_sample_indices;
      inlier_samples.reserve(inlier_idxs.size());
      inlier_poses.reserve(inlier_idxs.size());
      inlier_Hs.reserve(inlier_idxs.size());
      inlier_sample_indices.reserve(inlier_idxs.size());
      size_t cursor = 0;
      for (size_t k = 0; k < valid_samples.size(); ++k) {
        if (cursor < inlier_idxs.size() && inlier_idxs[cursor] == k) {
          inlier_samples.push_back(std::move(valid_samples[k]));
          inlier_poses.push_back(poses[k]);
          inlier_Hs.push_back(Hs[k]);
          inlier_sample_indices.push_back(valid_sample_indices[k]);
          ++cursor;
        } else {
          rejected_sample_indices.push_back(valid_sample_indices[k]);
        }
      }
      valid_samples = std::move(inlier_samples);
      poses = std::move(inlier_poses);
      Hs = std::move(inlier_Hs);
      valid_sample_indices = std::move(inlier_sample_indices);
    }
  }

  // Final L2 polish on clean active views (also runs when zero outliers were
  // rejected so Schur covariance & residuals are evaluated at the L2 optimum).
  const double final_reg =
      (target_model != gpu_apriltags::DistortionModel::None)
          ? kDistortionRegWeight
          : 0.0;
  RunBundleAdjustmentLM(
      valid_samples, cam, poses,
      target_model != gpu_apriltags::DistortionModel::None,
      kFinalPolishMaxIters, final_reg, 0.0);
  ComputeReprojCost(valid_samples, cam, poses, 0.0, 0.0, &total_pts,
                    &raw_sq_sum, &frame_rms);

  if (total_pts == 0 || !std::isfinite(raw_sq_sum) || !std::isfinite(cam.fx) ||
      !std::isfinite(cam.fy) || !(cam.fx > kMinConvergedFocalPx) ||
      !(cam.fy > kMinConvergedFocalPx)) {
    res.success = false;
    res.error = "calibration optimization did not converge to valid intrinsics";
    state_ = CalibrationSessionState::kFailed;
    last_result_ = res;
    return res;
  }

  std::string model_err;
  if (!ValidateNonFoldingCameraModel(cam, valid_samples, &model_err)) {
    res.success = false;
    res.error = model_err;
    state_ = CalibrationSessionState::kFailed;
    last_result_ = res;
    return res;
  }

  double worst_view_rms = 0.0;
  for (double vr : frame_rms) {
    if (!std::isfinite(vr)) {
      res.success = false;
      res.error = "calibration produced non-finite per-view residual";
      state_ = CalibrationSessionState::kFailed;
      last_result_ = res;
      return res;
    }
    worst_view_rms = std::max(worst_view_rms, vr);
  }
  if (worst_view_rms > kMaxWorstViewRmsPx) {
    res.success = false;
    res.error = "calibration worst-view reprojection error too high (" +
                std::to_string(worst_view_rms) + " px)";
    state_ = CalibrationSessionState::kFailed;
    last_result_ = res;
    return res;
  }

  const double reproj_rms_px =
      std::sqrt(raw_sq_sum / static_cast<double>(total_pts));

  // Populate per-snapshot reprojection errors (inliers + rejected outliers).
  for (auto& s : samples_) {
    s.reproj_error_px = kUnknownReprojErrorPx;
  }
  for (size_t k = 0; k < valid_sample_indices.size(); ++k) {
    samples_[valid_sample_indices[k]].reproj_error_px = frame_rms[k];
  }
  for (size_t rej_idx : rejected_sample_indices) {
    gpu_apriltags::Mat3 H_rej{};
    if (EstimateHomographyDLT(samples_[rej_idx].sample.points, H_rej)) {
      gpu_apriltags::SE3 T_rej = PoseFromHomography(H_rej, cam);
      samples_[rej_idx].reproj_error_px = RefinePoseOnlyLM(
          samples_[rej_idx].sample, cam, T_rej, kOutlierPoseRefineIters);
    }
  }

  // Schur-complement intrinsic parameter & corner projection uncertainty.
  const SchurUncertaintyStats schur = ComputeSchurUncertainty(
      valid_samples, cam, poses, final_reg, raw_sq_sum, total_pts);

  // K-fold (K = min(5, num_active_views)) held-out cross-validation.
  const double held_out_rms = ComputeHeldOutCrossValidationRms(
      valid_samples, Hs, cam.width, cam.height, target_model);

  CalibrationRecord rec;
  rec.camera_model = cam;
  rec.reproj_error_px = reproj_rms_px;
  rec.held_out_reproj_error_px = held_out_rms;
  rec.max_corner_uncertainty_px = schur.max_corner_uncertainty_px;
  rec.fx_uncertainty_px = schur.fx_uncertainty_px;
  rec.fy_uncertainty_px = schur.fy_uncertainty_px;
  rec.cx_uncertainty_px = schur.cx_uncertainty_px;
  rec.cy_uncertainty_px = schur.cy_uncertainty_px;

  const bool is_single_tag_board =
      (options_.board_type == "single_tag") ||
      (board_spec_.board_type == "single_tag") ||
      board_spec_.tags.empty() ||
      (board_spec_.tags.size() <= 1) ||
      (board_spec_.cols * board_spec_.rows <= 1);

  const double effective_reproj =
      (held_out_rms >= 0.0) ? std::max(reproj_rms_px, held_out_rms)
                            : reproj_rms_px;
  const double rel_fx_unc =
      (cam.fx > 0.0) ? (rec.fx_uncertainty_px / cam.fx) : 1.0;
  const double rel_fy_unc =
      (cam.fy > 0.0) ? (rec.fy_uncertainty_px / cam.fy) : 1.0;
  const double rel_f_unc = std::max(rel_fx_unc, rel_fy_unc);

  if (is_single_tag_board) {
    // Single-tag (or 1x1 AprilGrid) planar calibration under-constrains
    // full-frame distortion; never mark as Good/Fair primary calibration.
    rec.quality_label = "Poor";
  } else if (!schur.valid) {
    rec.quality_label = "Poor";
  } else if (effective_reproj < kGoodCalibrationRmsThresholdPx &&
             rel_f_unc < kGoodMaxRelFocalUncertainty &&
             rec.max_corner_uncertainty_px < kGoodMaxCornerUncertaintyPx) {
    rec.quality_label = "Good";
  } else if (effective_reproj < kPoorCalibrationRmsThresholdPx &&
             rel_f_unc < kFairMaxRelFocalUncertainty &&
             rec.max_corner_uncertainty_px < kFairMaxCornerUncertaintyPx) {
    rec.quality_label = "Fair";
  } else {
    rec.quality_label = "Poor";
  }
  rec.timestamp_iso = CurrentUtcIso8601();
  rec.sample_count = static_cast<uint32_t>(valid_samples.size());

  bool applied_to_config = false;
  std::string apply_rejected_reason;
  if (is_single_tag_board) {
    apply_rejected_reason =
        "single_tag calibrations cannot be applied to active camera config; "
        "use a multi-tag AprilGrid";
  } else if (rec.quality_label == "Poor") {
    apply_rejected_reason =
        "calibration quality is Poor (held_out_reproj=" +
        std::to_string(rec.held_out_reproj_error_px) +
        " px, max_corner_unc=" +
        std::to_string(rec.max_corner_uncertainty_px) +
        " px); existing camera config preserved";
  } else if (save_target != nullptr) {
    const std::string res_key =
        CameraConfigEntry::ResolutionKey(options_.width, options_.height);
    save_target->calibrations[res_key] = rec;
    applied_to_config = true;
  }

  res.success = true;
  res.record = std::move(rec);
  res.samples_used = static_cast<uint32_t>(valid_samples.size());
  res.outliers_rejected = outliers_rejected;
  res.total_corners = static_cast<uint32_t>(total_pts);
  res.per_view_reproj_error_px = std::move(frame_rms);
  res.applied_to_config = applied_to_config;
  res.apply_rejected_reason = std::move(apply_rejected_reason);
  state_ = CalibrationSessionState::kSolved;
  last_result_ = res;
  return res;
}

nlohmann::json CalibrationSession::StatusJson() const {
  nlohmann::json grid_flat = nlohmann::json::array();
  nlohmann::json grid_2d = nlohmann::json::array();
  for (int r = 0; r < 3; ++r) {
    nlohmann::json row_arr = nlohmann::json::array();
    for (int c = 0; c < 3; ++c) {
      const uint32_t cnt =
          coverage_grid_[static_cast<size_t>(r)][static_cast<size_t>(c)];
      grid_flat.push_back(cnt);
      row_arr.push_back(cnt);
    }
    grid_2d.push_back(std::move(row_arr));
  }

  nlohmann::json samples_arr = nlohmann::json::array();
  for (const auto& s : samples_) {
    samples_arr.push_back({
        {"id", s.id},
        {"cell_row", s.cell_row},
        {"cell_col", s.cell_col},
        {"scale_bucket", s.scale_bucket},
        {"skewed", s.skewed},
        {"reproj_error_px", s.reproj_error_px},
    });
  }

  nlohmann::json last_j = nullptr;
  nlohmann::json last_reproj = nullptr;
  nlohmann::json last_quality = nullptr;
  nlohmann::json last_err = nullptr;
  double held_out_reproj = kUnknownReprojErrorPx;
  double max_corner_unc = 0.0;
  double fx_unc = 0.0;
  double fy_unc = 0.0;
  double cx_unc = 0.0;
  double cy_unc = 0.0;
  bool applied_to_config = false;
  std::string apply_rejected_reason;
  if (last_result_.has_value()) {
    applied_to_config = last_result_->applied_to_config;
    apply_rejected_reason = last_result_->apply_rejected_reason;
    if (last_result_->success) {
      last_reproj = last_result_->record.reproj_error_px;
      last_quality = last_result_->record.quality_label;
      held_out_reproj = last_result_->record.held_out_reproj_error_px;
      max_corner_unc = last_result_->record.max_corner_uncertainty_px;
      fx_unc = last_result_->record.fx_uncertainty_px;
      fy_unc = last_result_->record.fy_uncertainty_px;
      cx_unc = last_result_->record.cx_uncertainty_px;
      cy_unc = last_result_->record.cy_uncertainty_px;
      last_j = {
          {"success", true},
          {"reproj_error_px", last_result_->record.reproj_error_px},
          {"held_out_reproj_error_px", held_out_reproj},
          {"max_corner_uncertainty_px", max_corner_unc},
          {"fx_uncertainty_px", fx_unc},
          {"fy_uncertainty_px", fy_unc},
          {"cx_uncertainty_px", cx_unc},
          {"cy_uncertainty_px", cy_unc},
          {"quality_label", last_result_->record.quality_label},
          {"timestamp_iso", last_result_->record.timestamp_iso},
          {"samples_used", last_result_->samples_used},
          {"outliers_rejected", last_result_->outliers_rejected},
          {"total_corners", last_result_->total_corners},
          {"per_view_errors_px", last_result_->per_view_reproj_error_px},
          {"camera_model", CameraModelToJson(last_result_->record.camera_model)},
          {"applied_to_config", last_result_->applied_to_config},
          {"apply_rejected_reason", last_result_->apply_rejected_reason},
      };
    } else {
      last_err = last_result_->error;
      last_j = {
          {"success", false},
          {"error", last_result_->error},
          {"applied_to_config", false},
          {"apply_rejected_reason", last_result_->apply_rejected_reason},
      };
    }
  }

  const std::string res_key =
      (options_.width > 0 && options_.height > 0)
          ? CameraConfigEntry::ResolutionKey(options_.width, options_.height)
          : "";

  return {
      {"active", IsActive()},
      {"state", std::string(CalibrationSessionStateToString(state_))},
      {"camera_key", options_.camera_key},
      {"width", options_.width},
      {"height", options_.height},
      {"resolution_key", res_key},
      {"distortion_model", DistortionModelName(options_.distortion_model)},
      {"board_spec", board_spec_.ToJson()},
      {"live_board_detected", live_board_detected_},
      {"live_matched_tags", live_matched_tags_},
      {"live_matched_corners", live_matched_corners_},
      {"samples_captured", sample_count()},
      {"sample_count", sample_count()},
      {"samples", std::move(samples_arr)},
      {"min_samples", options_.min_samples},
      {"coverage_grid", std::move(grid_flat)},
      {"coverage_grid_2d", std::move(grid_2d)},
      {"cells_covered", cells_covered()},
      {"scale_buckets",
       {{"near", scale_near_}, {"mid", scale_mid_}, {"far", scale_far_}}},
      {"skew_counts", {{"flat", flat_count_}, {"skewed", skewed_count_}}},
      {"skew_diversity_ok", skewed_count_ >= options_.min_skewed_samples},
      {"ready_to_solve", ready_to_solve()},
      {"guidance", guidance()},
      {"last_reproj_error_px", std::move(last_reproj)},
      {"held_out_reproj_error_px", held_out_reproj},
      {"max_corner_uncertainty_px", max_corner_unc},
      {"fx_uncertainty_px", fx_unc},
      {"fy_uncertainty_px", fy_unc},
      {"cx_uncertainty_px", cx_unc},
      {"cy_uncertainty_px", cy_unc},
      {"last_quality_label", std::move(last_quality)},
      {"applied_to_config", applied_to_config},
      {"apply_rejected_reason", std::move(apply_rejected_reason)},
      {"error", std::move(last_err)},
      {"last_result", std::move(last_j)},
  };
}

}  // namespace vision
