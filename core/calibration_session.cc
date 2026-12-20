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
// Duplicate/near-identical board pose capture gate: require at least
// max(4.0 px, 0.4% of image diagonal) RMS corner displacement between views.
constexpr double kBoardPointMatchTolM = 1e-6;
constexpr double kDuplicatePoseMinCornerDispFloorPx = 4.0;
constexpr double kDuplicatePoseMinCornerDispDiagFrac = 0.004;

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
  } else if (board.board_type == "single_tag") {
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

bool IsImageBasedBoardType(std::string_view board_type) noexcept {
  return board_type == "checkerboard" || board_type == "charuco" ||
         board_type == "asymmetric_circles";
}

bool IsSingleTagBoard(const CalibrationSessionOptions& opts,
                      const CalibrationBoardSpec& spec) noexcept {
  if (opts.board_type == "single_tag" || spec.board_type == "single_tag") {
    return true;
  }
  if (opts.board_type == "checkerboard" && spec.board_type == "checkerboard") {
    return spec.cols < kMinCheckerboardDim || spec.rows < kMinCheckerboardDim;
  }
  if (opts.board_type == "charuco" && spec.board_type == "charuco") {
    return spec.cols < kMinCharucoSquares || spec.rows < kMinCharucoSquares;
  }
  if (opts.board_type == "asymmetric_circles" &&
      spec.board_type == "asymmetric_circles") {
    return spec.cols < kMinCirclesGridCols || spec.rows < kMinCirclesGridRows;
  }
  return spec.tags.empty() || (spec.tags.size() <= 1) ||
         (spec.cols * spec.rows <= 1);
}

struct ImageBoardDetection {
  bool found{false};
  uint32_t matched_tags{0};
  std::vector<std::array<double, 2>> preview_corners_px;
  std::vector<int32_t> preview_corner_ids;
  std::vector<CalibrationPoint> points;
  std::string reason;
};

// Runs pixel-based calibration target detection off-lock for any image-based
// board type ("checkerboard", "charuco", or "asymmetric_circles").
ImageBoardDetection DetectImageBoardOffLock(const CalibrationBoardSpec& spec,
                                            std::span<const uint8_t> gray_pixels,
                                            uint32_t width, uint32_t height,
                                            uint32_t stride_bytes) {
  ImageBoardDetection out;
  if (spec.board_type == "checkerboard") {
    const CheckerboardDetectionResult det = DetectCheckerboard(
        gray_pixels, width, height, spec.cols, spec.rows, stride_bytes);
    const size_t expected_corners =
        static_cast<size_t>(spec.cols) * static_cast<size_t>(spec.rows);
    if (!det.found || det.cols != spec.cols || det.rows != spec.rows ||
        det.corners_px.size() != expected_corners ||
        !std::isfinite(spec.square_size_m) || !(spec.square_size_m > 0.0)) {
      out.reason =
          det.reason.empty() ? "checkerboard not detected" : det.reason;
      return out;
    }
    out.found = true;
    out.matched_tags = 0;
    out.preview_corners_px = det.corners_px;
    out.points.reserve(expected_corners);
    for (int r = 0; r < det.rows; ++r) {
      for (int c = 0; c < det.cols; ++c) {
        const size_t idx = static_cast<size_t>(r * det.cols + c);
        out.points.push_back(CalibrationPoint{
            static_cast<double>(c) * spec.square_size_m,
            static_cast<double>(r) * spec.square_size_m,
            det.corners_px[idx][0],
            det.corners_px[idx][1],
        });
      }
    }
    return out;
  }

  if (spec.board_type == "charuco") {
    const auto dict = ParseArucoDictionaryId(spec.aruco_dictionary);
    if (!dict.has_value()) {
      out.reason = "unsupported ChArUco ArUco dictionary";
      return out;
    }
    constexpr uint32_t kMaxInt =
        static_cast<uint32_t>(std::numeric_limits<int>::max());
    if (width > kMaxInt || height > kMaxInt || stride_bytes > kMaxInt) {
      out.reason = "frame dimensions or stride overflow signed int range";
      return out;
    }
    CharucoBoardConfig cfg;
    cfg.squares_x = spec.cols;
    cfg.squares_y = spec.rows;
    cfg.square_size_m = spec.square_size_m;
    cfg.marker_size_m = spec.marker_size_m;
    cfg.dictionary = *dict;
    cfg.legacy_pattern = spec.legacy_pattern;
    const CharucoDetectionResult det = DetectCharucoBoard(
        gray_pixels, static_cast<int>(width), static_cast<int>(height), cfg,
        static_cast<int>(stride_bytes));
    if (!det.found || det.corners.size() < kMinCharucoDetectedCorners) {
      out.reason = det.reason.empty() ? "ChArUco board not detected" : det.reason;
      return out;
    }
    out.found = true;
    out.matched_tags = det.markers_detected;
    out.preview_corners_px.reserve(det.corners.size());
    out.preview_corner_ids.reserve(det.corners.size());
    out.points.reserve(det.corners.size());
    for (const auto& corner : det.corners) {
      if (!std::isfinite(corner.obj_x_m) || !std::isfinite(corner.obj_y_m) ||
          !std::isfinite(corner.img_u_px) || !std::isfinite(corner.img_v_px)) {
        out.found = false;
        out.preview_corners_px.clear();
        out.preview_corner_ids.clear();
        out.points.clear();
        out.reason = "ChArUco detection produced non-finite coordinates";
        return out;
      }
      out.preview_corners_px.push_back({corner.img_u_px, corner.img_v_px});
      out.preview_corner_ids.push_back(corner.corner_id);
      out.points.push_back(CalibrationPoint{
          corner.obj_x_m,
          corner.obj_y_m,
          corner.img_u_px,
          corner.img_v_px,
      });
    }
    return out;
  }

  if (spec.board_type == "asymmetric_circles") {
    CirclesGridConfig cfg;
    cfg.cols = spec.cols;
    cfg.rows = spec.rows;
    cfg.spacing_m = spec.spacing_m;
    const CirclesGridDetectionResult det = DetectAsymmetricCirclesGrid(
        gray_pixels, width, height, cfg, stride_bytes);
    const size_t expected_pts =
        static_cast<size_t>(spec.cols) * static_cast<size_t>(spec.rows);
    if (!det.found || det.cols != spec.cols || det.rows != spec.rows ||
        det.points.size() != expected_pts) {
      out.reason = det.reason.empty() ? "asymmetric circles grid not detected"
                                      : det.reason;
      return out;
    }
    out.found = true;
    out.matched_tags = 0;
    out.preview_corners_px.reserve(det.points.size());
    out.points.reserve(det.points.size());
    for (const auto& pt : det.points) {
      if (!std::isfinite(pt.obj_x_m) || !std::isfinite(pt.obj_y_m) ||
          !std::isfinite(pt.img_u_px) || !std::isfinite(pt.img_v_px)) {
        out.found = false;
        out.preview_corners_px.clear();
        out.points.clear();
        out.reason = "circles grid detection produced non-finite coordinates";
        return out;
      }
      out.preview_corners_px.push_back({pt.img_u_px, pt.img_v_px});
      out.points.push_back(CalibrationPoint{
          pt.obj_x_m,
          pt.obj_y_m,
          pt.img_u_px,
          pt.img_v_px,
      });
    }
    return out;
  }

  out.reason = "calibration session is not configured for an image-based board";
  return out;
}

}  // namespace

CalibrationBoardSpec CalibrationBoardSpec::MakeSingleTag(double tag_size_m) {
  CalibrationBoardSpec spec;
  spec.name = "single_tag";
  spec.board_type = "single_tag";
  spec.cols = 1;
  spec.rows = 1;
  spec.tag_size_m =
      (std::isfinite(tag_size_m) && tag_size_m > 0.0) ? tag_size_m
                                                      : kFrcAprilTagSizeM;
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
  const double sz = (std::isfinite(tag_size_m) && tag_size_m > 0.0)
                        ? tag_size_m
                        : kDefaultAprilGridTagSizeM;
  const double sp = std::isfinite(tag_spacing_m)
                        ? std::max(0.0, tag_spacing_m)
                        : (sz * kDefaultAprilGridSpacingRatio);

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
  const double sz = (std::isfinite(tag_size_m) && tag_size_m > 0.0)
                        ? tag_size_m
                        : kDefaultAprilGridTagSizeM;
  const double ratio =
      std::isfinite(tag_spacing_ratio)
          ? std::clamp(tag_spacing_ratio, kMinAprilGridSpacingRatio,
                       kMaxAprilGridSpacingRatio)
          : kDefaultAprilGridSpacingRatio;
  return MakeAprilGrid(cols, rows, sz, sz * ratio, first_id);
}

CalibrationBoardSpec CalibrationBoardSpec::MakeCheckerboard(
    int cols, int rows, double square_size_m) {
  const int c_clamped =
      std::clamp(cols, kMinCheckerboardDim, kMaxCheckerboardDim);
  const int r_clamped =
      std::clamp(rows, kMinCheckerboardDim, kMaxCheckerboardDim);
  const double sq =
      (std::isfinite(square_size_m) && square_size_m > 0.0)
          ? std::clamp(square_size_m, kMinCheckerboardSquareSizeM,
                       kMaxCheckerboardSquareSizeM)
          : kDefaultCheckerboardSquareSizeM;

  CalibrationBoardSpec spec;
  spec.name = "checkerboard_" + std::to_string(c_clamped) + "x" +
              std::to_string(r_clamped);
  spec.board_type = "checkerboard";
  spec.cols = c_clamped;
  spec.rows = r_clamped;
  spec.square_size_m = sq;
  spec.tag_size_m = sq;
  spec.tag_spacing_ratio = 0.0;
  spec.first_tag_id = 0;
  spec.default_tag_size_m = sq;
  return spec;
}

CalibrationBoardSpec CalibrationBoardSpec::MakeCharuco(
    int cols, int rows, double square_size_m, double marker_size_m,
    std::string_view aruco_dictionary, bool legacy_pattern) {
  const int c_clamped =
      std::clamp(cols, kMinCharucoSquares, kMaxCharucoSquares);
  const int r_clamped =
      std::clamp(rows, kMinCharucoSquares, kMaxCharucoSquares);
  const double sq =
      (std::isfinite(square_size_m) && square_size_m > 0.0)
          ? std::clamp(square_size_m, kMinCharucoSquareSizeM,
                       kMaxCharucoSquareSizeM)
          : kDefaultCharucoSquareSizeM;
  const double max_marker = sq * kMaxCharucoMarkerToSquareRatio;
  const double mk =
      (std::isfinite(marker_size_m) && marker_size_m > 0.0)
          ? std::min(marker_size_m, max_marker)
          : (sq * kDefaultCharucoMarkerToSquareRatio);
  const ArucoDictionaryId dict =
      ParseArucoDictionaryId(aruco_dictionary)
          .value_or(ArucoDictionaryId::k5x5_100);

  CalibrationBoardSpec spec;
  spec.name = "charuco_" + std::to_string(c_clamped) + "x" +
              std::to_string(r_clamped);
  spec.board_type = "charuco";
  spec.cols = c_clamped;
  spec.rows = r_clamped;
  spec.square_size_m = sq;
  spec.marker_size_m = mk;
  spec.aruco_dictionary = std::string(ArucoDictionaryIdToString(dict));
  spec.legacy_pattern = legacy_pattern;
  spec.tag_size_m = mk;
  spec.tag_spacing_ratio = 0.0;
  spec.first_tag_id = 0;
  spec.default_tag_size_m = mk;
  return spec;
}

CalibrationBoardSpec CalibrationBoardSpec::MakeAsymmetricCircles(
    int cols, int rows, double spacing_m, double circle_diameter_m) {
  const int c_clamped =
      std::clamp(cols, kMinCirclesGridCols, kMaxCirclesGridCols);
  const int r_clamped =
      std::clamp(rows, kMinCirclesGridRows, kMaxCirclesGridRows);
  const double sp =
      (std::isfinite(spacing_m) && spacing_m > 0.0)
          ? std::clamp(spacing_m, kMinCirclesGridSpacingM,
                       kMaxCirclesGridSpacingM)
          : kDefaultCirclesGridSpacingM;
  const double min_diam = sp * kMinCirclesGridDiameterRatio;
  const double max_diam = sp * kMaxCirclesGridDiameterRatio;
  const double default_diam =
      std::clamp(sp * (kDefaultCirclesGridDiameterM /
                       kDefaultCirclesGridSpacingM),
                 min_diam, max_diam);
  const double diam =
      (std::isfinite(circle_diameter_m) && circle_diameter_m > 0.0)
          ? std::clamp(circle_diameter_m, min_diam, max_diam)
          : default_diam;

  CalibrationBoardSpec spec;
  spec.name = "asymmetric_circles_" + std::to_string(c_clamped) + "x" +
              std::to_string(r_clamped);
  spec.board_type = "asymmetric_circles";
  spec.cols = c_clamped;
  spec.rows = r_clamped;
  spec.spacing_m = sp;
  spec.circle_diameter_m = diam;
  spec.tag_spacing_ratio = 0.0;
  spec.first_tag_id = 0;
  return spec;
}

nlohmann::json CalibrationBoardSpec::ToJson() const {
  if (board_type == "charuco") {
    return {
        {"name", name},
        {"board_type", board_type},
        {"cols", cols},
        {"rows", rows},
        {"square_size_m", square_size_m},
        {"marker_size_m", marker_size_m},
        {"aruco_dictionary", aruco_dictionary},
        {"legacy_pattern", legacy_pattern},
    };
  }
  if (board_type == "asymmetric_circles") {
    return {
        {"name", name},
        {"board_type", board_type},
        {"cols", cols},
        {"rows", rows},
        {"spacing_m", spacing_m},
        {"circle_diameter_m", circle_diameter_m},
    };
  }
  return {
      {"name", name},
      {"board_type", board_type},
      {"cols", cols},
      {"rows", rows},
      {"square_size_m", square_size_m},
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
  if (board_type == "checkerboard") {
    return CalibrationBoardSpec::MakeCheckerboard(cols, rows, square_size_m);
  }
  if (board_type == "charuco") {
    return CalibrationBoardSpec::MakeCharuco(cols, rows, square_size_m,
                                             marker_size_m, aruco_dictionary,
                                             legacy_pattern);
  }
  if (board_type == "asymmetric_circles") {
    return CalibrationBoardSpec::MakeAsymmetricCircles(cols, rows, spacing_m,
                                                       circle_diameter_m);
  }
  return CalibrationBoardSpec::MakeAprilGridByRatio(
      cols, rows, tag_size_m > 0.0 ? tag_size_m : kDefaultAprilGridTagSizeM,
      tag_spacing_ratio, first_tag_id);
}

void CalibrationSession::Start(const CalibrationSessionOptions& options) {
  if (options.width == 0 || options.height == 0 ||
      static_cast<int64_t>(options.width) > kMaxImageDimensionPx ||
      static_cast<int64_t>(options.height) > kMaxImageDimensionPx) {
    throw std::invalid_argument(
        "calibration session width/height must be in [1, 16384]");
  }
  constexpr uint32_t kTotalCoverageCells = 9u;
  if (options.min_cells_covered > kTotalCoverageCells) {
    throw std::invalid_argument(
        "calibration session min_cells_covered cannot exceed 9");
  }
  const std::string req_board =
      options.board_type.empty() ? std::string("aprilgrid") : options.board_type;
  if (req_board != "aprilgrid" && req_board != "single_tag" &&
      !IsImageBasedBoardType(req_board)) {
    throw std::invalid_argument("unknown calibration board_type '" +
                                options.board_type + "'");
  }
  if (req_board == "charuco" && !options.aruco_dictionary.empty() &&
      !ParseArucoDictionaryId(options.aruco_dictionary).has_value()) {
    throw std::invalid_argument("unknown ChArUco aruco_dictionary '" +
                                options.aruco_dictionary + "'");
  }

  std::lock_guard lock(mu_);
  options_ = options;
  options_.board_type = req_board;
  if (options_.board_type == "checkerboard") {
    options_.cols =
        std::clamp(options_.cols, kMinCheckerboardDim, kMaxCheckerboardDim);
    options_.rows =
        std::clamp(options_.rows, kMinCheckerboardDim, kMaxCheckerboardDim);
    if (!std::isfinite(options_.square_size_m) ||
        !(options_.square_size_m > 0.0)) {
      options_.square_size_m = kDefaultCheckerboardSquareSizeM;
    } else {
      options_.square_size_m =
          std::clamp(options_.square_size_m, kMinCheckerboardSquareSizeM,
                     kMaxCheckerboardSquareSizeM);
    }
  } else if (options_.board_type == "charuco") {
    options_.cols =
        std::clamp(options_.cols, kMinCharucoSquares, kMaxCharucoSquares);
    options_.rows =
        std::clamp(options_.rows, kMinCharucoSquares, kMaxCharucoSquares);
    if (!std::isfinite(options_.square_size_m) ||
        !(options_.square_size_m > 0.0)) {
      options_.square_size_m = kDefaultCharucoSquareSizeM;
    } else {
      options_.square_size_m =
          std::clamp(options_.square_size_m, kMinCharucoSquareSizeM,
                     kMaxCharucoSquareSizeM);
    }
    const double max_marker =
        options_.square_size_m * kMaxCharucoMarkerToSquareRatio;
    if (!std::isfinite(options_.marker_size_m) ||
        !(options_.marker_size_m > 0.0)) {
      options_.marker_size_m =
          options_.square_size_m * kDefaultCharucoMarkerToSquareRatio;
    } else {
      options_.marker_size_m = std::min(options_.marker_size_m, max_marker);
    }
    const ArucoDictionaryId dict =
        ParseArucoDictionaryId(options_.aruco_dictionary)
            .value_or(ArucoDictionaryId::k5x5_100);
    options_.aruco_dictionary = std::string(ArucoDictionaryIdToString(dict));
  } else if (options_.board_type == "asymmetric_circles") {
    options_.cols =
        std::clamp(options_.cols, kMinCirclesGridCols, kMaxCirclesGridCols);
    options_.rows =
        std::clamp(options_.rows, kMinCirclesGridRows, kMaxCirclesGridRows);
    if (!std::isfinite(options_.spacing_m) || !(options_.spacing_m > 0.0)) {
      options_.spacing_m = kDefaultCirclesGridSpacingM;
    } else {
      options_.spacing_m = std::clamp(
          options_.spacing_m, kMinCirclesGridSpacingM, kMaxCirclesGridSpacingM);
    }
    const double min_diam = options_.spacing_m * kMinCirclesGridDiameterRatio;
    const double max_diam = options_.spacing_m * kMaxCirclesGridDiameterRatio;
    if (!std::isfinite(options_.circle_diameter_m) ||
        !(options_.circle_diameter_m > 0.0)) {
      options_.circle_diameter_m =
          std::clamp(options_.spacing_m * (kDefaultCirclesGridDiameterM /
                                           kDefaultCirclesGridSpacingM),
                     min_diam, max_diam);
    } else {
      options_.circle_diameter_m =
          std::clamp(options_.circle_diameter_m, min_diam, max_diam);
    }
  } else {
    options_.cols =
        std::clamp(options_.cols, kMinAprilGridDim, kMaxAprilGridDim);
    options_.rows =
        std::clamp(options_.rows, kMinAprilGridDim, kMaxAprilGridDim);
    if (!std::isfinite(options_.tag_size_m) || !(options_.tag_size_m > 0.0)) {
      options_.tag_size_m = (options_.board_type == "single_tag")
                                ? kFrcAprilTagSizeM
                                : kDefaultAprilGridTagSizeM;
    }
    options_.tag_spacing_ratio =
        std::isfinite(options_.tag_spacing_ratio)
            ? std::clamp(options_.tag_spacing_ratio, kMinAprilGridSpacingRatio,
                         kMaxAprilGridSpacingRatio)
            : kDefaultAprilGridSpacingRatio;
  }
  if (options_.min_solve_samples < kHardMinSolveSamples) {
    options_.min_solve_samples = kHardMinSolveSamples;
  }
  if (options_.min_samples < options_.min_solve_samples) {
    options_.min_samples = options_.min_solve_samples;
  }
  board_spec_ = options_.BuildBoardSpec();
  state_ = CalibrationSessionState::kCapturing;
  samples_.clear();
  ++session_version_;
  ++mutation_version_;
  for (auto& row : coverage_grid_) row.fill(0);
  scale_near_ = 0;
  scale_mid_ = 0;
  scale_far_ = 0;
  skewed_count_ = 0;
  flat_count_ = 0;
  live_board_detected_ = false;
  live_matched_tags_ = 0;
  live_matched_corners_ = 0;
  live_preview_corners_.clear();
  live_preview_corner_ids_.clear();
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
  std::lock_guard lock(mu_);
  state_ = CalibrationSessionState::kIdle;
  samples_.clear();
  ++session_version_;
  ++mutation_version_;
  for (auto& row : coverage_grid_) row.fill(0);
  scale_near_ = 0;
  scale_mid_ = 0;
  scale_far_ = 0;
  skewed_count_ = 0;
  flat_count_ = 0;
  live_board_detected_ = false;
  live_matched_tags_ = 0;
  live_matched_corners_ = 0;
  live_preview_corners_.clear();
  live_preview_corner_ids_.clear();
}

void CalibrationSession::UpdateLivePreview(
    const std::vector<TagDetection>& tags) {
  CalibrationBoardSpec spec_copy;
  uint64_t snap_version = 0;
  {
    std::lock_guard lock(mu_);
    if (state_ != CalibrationSessionState::kCapturing) {
      live_board_detected_ = false;
      live_matched_tags_ = 0;
      live_matched_corners_ = 0;
      live_preview_corners_.clear();
      live_preview_corner_ids_.clear();
      return;
    }
    if (IsImageBasedBoardType(board_spec_.board_type)) {
      return;
    }
    spec_copy = board_spec_;
    snap_version = mutation_version_;
  }
  const uint32_t matched = ExtractBoardPoints(tags, spec_copy, nullptr);
  const uint32_t min_req =
      (spec_copy.board_type == "aprilgrid" && spec_copy.tags.size() >= 2)
          ? 2u
          : 1u;

  std::lock_guard lock(mu_);
  if (state_ != CalibrationSessionState::kCapturing ||
      mutation_version_ != snap_version ||
      IsImageBasedBoardType(board_spec_.board_type)) {
    return;
  }
  live_matched_tags_ = matched;
  live_matched_corners_ = matched * 4u;
  live_board_detected_ = (matched >= min_req);
  live_preview_corners_.clear();
  live_preview_corner_ids_.clear();
}

void CalibrationSession::UpdateLiveImagePreview(
    std::span<const uint8_t> gray_pixels, uint32_t width, uint32_t height,
    uint32_t stride_bytes) {
  CalibrationBoardSpec snap_spec;
  uint32_t opt_width = 0;
  uint32_t opt_height = 0;
  uint64_t snap_session_version = 0;
  uint64_t snap_mutation_version = 0;
  {
    std::lock_guard lock(mu_);
    if (state_ != CalibrationSessionState::kCapturing) {
      live_board_detected_ = false;
      live_matched_tags_ = 0;
      live_matched_corners_ = 0;
      live_preview_corners_.clear();
      live_preview_corner_ids_.clear();
      return;
    }
    if (!IsImageBasedBoardType(board_spec_.board_type)) {
      return;
    }
    snap_spec = board_spec_;
    opt_width = options_.width;
    opt_height = options_.height;
    snap_session_version = session_version_;
    snap_mutation_version = mutation_version_;
  }

  // Run full-frame pixel detection completely off-lock so StatusJson() and
  // concurrent callers never block on pixel scans.
  ImageBoardDetection det;
  if (width == opt_width && height == opt_height) {
    det = DetectImageBoardOffLock(snap_spec, gray_pixels, width, height,
                                  stride_bytes);
  }

  std::lock_guard lock(mu_);
  if (state_ != CalibrationSessionState::kCapturing ||
      session_version_ != snap_session_version ||
      mutation_version_ != snap_mutation_version ||
      board_spec_.board_type != snap_spec.board_type) {
    return;
  }
  if (det.found) {
    live_board_detected_ = true;
    live_matched_tags_ = det.matched_tags;
    live_matched_corners_ =
        static_cast<uint32_t>(det.preview_corners_px.size());
    live_preview_corners_ = std::move(det.preview_corners_px);
    live_preview_corner_ids_ = std::move(det.preview_corner_ids);
  } else {
    live_board_detected_ = false;
    live_matched_tags_ = 0;
    live_matched_corners_ = 0;
    live_preview_corners_.clear();
    live_preview_corner_ids_.clear();
  }
}

void CalibrationSession::UpdateLiveCheckerboardPreview(
    std::span<const uint8_t> gray_pixels, uint32_t width, uint32_t height,
    uint32_t stride_bytes) {
  {
    std::lock_guard lock(mu_);
    if (state_ == CalibrationSessionState::kCapturing &&
        board_spec_.board_type != "checkerboard") {
      return;
    }
  }
  UpdateLiveImagePreview(gray_pixels, width, height, stride_bytes);
}

bool CalibrationSession::IsActive() const noexcept {
  std::lock_guard lock(mu_);
  return state_ == CalibrationSessionState::kCapturing;
}

bool CalibrationSession::IsImageBasedBoard() const noexcept {
  std::lock_guard lock(mu_);
  return IsImageBasedBoardType(board_spec_.board_type);
}

bool CalibrationSession::is_solving() const noexcept {
  std::lock_guard lock(mu_);
  return solving_;
}

CalibrationSessionState CalibrationSession::state() const noexcept {
  std::lock_guard lock(mu_);
  return state_;
}

CalibrationSessionOptions CalibrationSession::options() const {
  std::lock_guard lock(mu_);
  return options_;
}

CalibrationBoardSpec CalibrationSession::board_spec() const {
  std::lock_guard lock(mu_);
  return board_spec_;
}

uint32_t CalibrationSession::sample_count() const noexcept {
  std::lock_guard lock(mu_);
  return static_cast<uint32_t>(samples_.size());
}

std::array<std::array<uint32_t, kCalibrationCoverageGridDim>,
           kCalibrationCoverageGridDim>
CalibrationSession::coverage_grid() const noexcept {
  std::lock_guard lock(mu_);
  return coverage_grid_;
}

uint32_t CalibrationSession::CellsCoveredLocked() const noexcept {
  uint32_t covered = 0;
  for (const auto& row : coverage_grid_) {
    for (uint32_t c : row) {
      if (c > 0) ++covered;
    }
  }
  return covered;
}

uint32_t CalibrationSession::cells_covered() const noexcept {
  std::lock_guard lock(mu_);
  return CellsCoveredLocked();
}

uint32_t CalibrationSession::scale_near_count() const noexcept {
  std::lock_guard lock(mu_);
  return scale_near_;
}

uint32_t CalibrationSession::scale_mid_count() const noexcept {
  std::lock_guard lock(mu_);
  return scale_mid_;
}

uint32_t CalibrationSession::scale_far_count() const noexcept {
  std::lock_guard lock(mu_);
  return scale_far_;
}

uint32_t CalibrationSession::skewed_count() const noexcept {
  std::lock_guard lock(mu_);
  return skewed_count_;
}

uint32_t CalibrationSession::flat_count() const noexcept {
  std::lock_guard lock(mu_);
  return flat_count_;
}

bool CalibrationSession::live_board_detected() const noexcept {
  std::lock_guard lock(mu_);
  return live_board_detected_;
}

uint32_t CalibrationSession::live_matched_tags() const noexcept {
  std::lock_guard lock(mu_);
  return live_matched_tags_;
}

uint32_t CalibrationSession::live_matched_corners() const noexcept {
  std::lock_guard lock(mu_);
  return live_matched_corners_;
}

std::vector<std::array<double, 2>> CalibrationSession::live_preview_corners()
    const {
  std::lock_guard lock(mu_);
  return live_preview_corners_;
}

std::vector<int32_t> CalibrationSession::live_preview_corner_ids() const {
  std::lock_guard lock(mu_);
  return live_preview_corner_ids_;
}

bool CalibrationSession::ReadyToSolveLocked() const noexcept {
  if (state_ != CalibrationSessionState::kCapturing) return false;
  if (samples_.size() < options_.min_samples) return false;
  if (CellsCoveredLocked() < options_.min_cells_covered) return false;
  const uint32_t scale_buckets_hit = (scale_near_ > 0 ? 1u : 0u) +
                                     (scale_mid_ > 0 ? 1u : 0u) +
                                     (scale_far_ > 0 ? 1u : 0u);
  if (scale_buckets_hit < kMinScaleBucketsRequired) return false;
  if (skewed_count_ < options_.min_skewed_samples) return false;
  return true;
}

bool CalibrationSession::ready_to_solve() const noexcept {
  std::lock_guard lock(mu_);
  return ReadyToSolveLocked();
}

std::string CalibrationSession::GuidanceLocked() const {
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
  const bool is_checkerboard = (board_spec_.board_type == "checkerboard");
  const bool is_charuco = (board_spec_.board_type == "charuco");
  const bool is_circles = (board_spec_.board_type == "asymmetric_circles");
  const std::string target_noun =
      is_checkerboard
          ? "checkerboard"
          : (is_charuco ? "ChArUco board"
                        : (is_circles ? "circles grid" : "board"));

  if (samples_.empty()) {
    if (is_checkerboard) {
      return "Hold the printed checkerboard flat in the center of the view and "
             "capture a sample.";
    }
    if (is_charuco) {
      return "Hold the printed ChArUco board flat in the center of the view "
             "and capture a sample.";
    }
    if (is_circles) {
      return "Hold the printed circles grid flat in the center of the view and "
             "capture a sample.";
    }
    return "Hold the calibration board in the center of the view and capture a sample.";
  }

  constexpr std::array<std::pair<int, int>, 4> kCorners = {
      {{0, 0}, {0, 2}, {2, 0}, {2, 2}}};
  for (const auto& [r, c] : kCorners) {
    if (coverage_grid_[static_cast<size_t>(r)][static_cast<size_t>(c)] == 0) {
      return "Move " + target_noun + " to " + CellName(r, c);
    }
  }

  if (scale_near_ == 0) {
    return "Move " + target_noun +
           " closer to the camera (fill ~50% of frame)";
  }
  if (scale_far_ == 0) {
    return "Move " + target_noun +
           " farther from the camera for a far sample";
  }
  if (scale_mid_ == 0) {
    return "Hold " + target_noun +
           " at mid-range distance from the camera";
  }

  if (skewed_count_ < options_.min_skewed_samples) {
    return "Tilt the " + target_noun +
           " 25-35 degrees (left/right or up/down) for perspective skew";
  }

  if (CellsCoveredLocked() < options_.min_cells_covered) {
    for (int r = 0; r < kCalibrationCoverageGridDim; ++r) {
      for (int c = 0; c < kCalibrationCoverageGridDim; ++c) {
        if (coverage_grid_[static_cast<size_t>(r)][static_cast<size_t>(c)] ==
            0) {
          return "Move " + target_noun + " to " + CellName(r, c);
        }
      }
    }
  }

  if (samples_.size() < options_.min_samples) {
    const uint32_t rem =
        options_.min_samples - static_cast<uint32_t>(samples_.size());
    if (is_checkerboard || is_charuco || is_circles) {
      return "Capture " + std::to_string(rem) + " more varied " + target_noun +
             " sample(s) across angles and distances";
    }
    return "Capture " + std::to_string(rem) +
           " more varied sample(s) across angles and distances";
  }

  return "Great coverage! Ready to solve calibration (or capture more samples).";
}

std::string CalibrationSession::guidance() const {
  std::lock_guard lock(mu_);
  return GuidanceLocked();
}

std::optional<CalibrationSolveResult> CalibrationSession::GetLastResult()
    const {
  std::lock_guard lock(mu_);
  return last_result_;
}

bool CalibrationSession::IsDuplicatePoseLocked(
    const CalibrationFrameSample& candidate) const noexcept {
  if (samples_.empty()) return false;
  const double diag_px = std::hypot(static_cast<double>(options_.width),
                                    static_cast<double>(options_.height));
  const double min_disp_px =
      std::max(kDuplicatePoseMinCornerDispFloorPx,
               kDuplicatePoseMinCornerDispDiagFrac * diag_px);
  const double min_disp_sq_px2 = min_disp_px * min_disp_px;

  for (const auto& existing : samples_) {
    double sum_sq = 0.0;
    size_t matched = 0;
    for (const auto& c_pt : candidate.points) {
      for (const auto& e_pt : existing.sample.points) {
        if (std::abs(c_pt.obj_x_m - e_pt.obj_x_m) <= kBoardPointMatchTolM &&
            std::abs(c_pt.obj_y_m - e_pt.obj_y_m) <= kBoardPointMatchTolM) {
          const double du = c_pt.img_u_px - e_pt.img_u_px;
          const double dv = c_pt.img_v_px - e_pt.img_v_px;
          sum_sq += du * du + dv * dv;
          ++matched;
          break;
        }
      }
    }
    if (matched >= kMinPlanarCorners) {
      const double mean_sq = sum_sq / static_cast<double>(matched);
      if (std::isfinite(mean_sq) && mean_sq < min_disp_sq_px2) {
        return true;
      }
      continue;
    }

    // Fallback when two views observe disjoint tag subsets of the same board:
    // project candidate board coordinates through the existing view homography.
    const auto& H = existing.homography;
    double proj_sum_sq = 0.0;
    size_t proj_valid = 0;
    for (const auto& c_pt : candidate.points) {
      const double denom = H[6] * c_pt.obj_x_m + H[7] * c_pt.obj_y_m + H[8];
      if (!std::isfinite(denom) ||
          std::abs(denom) <= kHomographyDegenerateEps) {
        proj_valid = 0;
        break;
      }
      const double pred_u =
          (H[0] * c_pt.obj_x_m + H[1] * c_pt.obj_y_m + H[2]) / denom;
      const double pred_v =
          (H[3] * c_pt.obj_x_m + H[4] * c_pt.obj_y_m + H[5]) / denom;
      if (!std::isfinite(pred_u) || !std::isfinite(pred_v)) {
        proj_valid = 0;
        break;
      }
      const double du = c_pt.img_u_px - pred_u;
      const double dv = c_pt.img_v_px - pred_v;
      proj_sum_sq += du * du + dv * dv;
      ++proj_valid;
    }
    if (proj_valid >= kMinPlanarCorners) {
      const double mean_sq = proj_sum_sq / static_cast<double>(proj_valid);
      if (std::isfinite(mean_sq) && mean_sq < min_disp_sq_px2) {
        return true;
      }
    }
  }
  return false;
}

CalibrationSampleResult CalibrationSession::AddFrameSample(
    const CalibrationFrameSample& sample) {
  std::lock_guard lock(mu_);
  return AddFrameSampleLocked(sample);
}

CalibrationSampleResult CalibrationSession::AddFrameSampleLocked(
    const CalibrationFrameSample& sample) {
  CalibrationSampleResult out;
  if (state_ != CalibrationSessionState::kCapturing) {
    out.accepted = false;
    out.reason = "calibration session is not active";
    out.guidance = GuidanceLocked();
    return out;
  }
  if (sample.points.size() < kMinPlanarCorners) {
    out.accepted = false;
    out.reason = "need at least 4 planar board/tag corners per frame";
    out.guidance = GuidanceLocked();
    return out;
  }

  const double W = static_cast<double>(options_.width);
  const double H_img = static_cast<double>(options_.height);
  if (!(W > 0.0 && H_img > 0.0)) {
    out.accepted = false;
    out.reason = "invalid session image dimensions";
    out.guidance = GuidanceLocked();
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
      out.guidance = GuidanceLocked();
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
    out.guidance = GuidanceLocked();
    return out;
  }
  if ((u_max - u_min) < kMinBoardSpanPx || (v_max - v_min) < kMinBoardSpanPx) {
    out.accepted = false;
    out.reason = "board/tag appears too small in frame (< 12 px)";
    out.guidance = GuidanceLocked();
    return out;
  }

  gpu_apriltags::Mat3 H_est{};
  if (!EstimateHomographyDLT(sample.points, H_est)) {
    out.accepted = false;
    out.reason = "degenerate or collinear corners";
    out.guidance = GuidanceLocked();
    return out;
  }

  if (IsDuplicatePoseLocked(sample)) {
    out.accepted = false;
    out.reason =
        "board pose is too similar to an existing sample; move or tilt the "
        "board before capturing";
    out.guidance = GuidanceLocked();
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
  rec.homography = H_est;
  rec.cell_row = row;
  rec.cell_col = col;
  rec.scale_bucket = out.scale_bucket;
  rec.skewed = is_skewed;
  rec.skew_score = skew;
  rec.reproj_error_px = kUnknownReprojErrorPx;
  samples_.push_back(std::move(rec));
  ++mutation_version_;

  out.accepted = true;
  out.sample_id = samples_.back().id;
  out.reason = "accepted";
  out.cell_row = row;
  out.cell_col = col;
  out.skewed = is_skewed;
  out.skew_score = skew;
  out.guidance = GuidanceLocked();
  return out;
}

void CalibrationSession::RecomputeCoverageStatsLocked() {
  for (auto& row : coverage_grid_) row.fill(0);
  scale_near_ = 0;
  scale_mid_ = 0;
  scale_far_ = 0;
  skewed_count_ = 0;
  flat_count_ = 0;
  for (const auto& s : samples_) {
    if (s.cell_row >= 0 && s.cell_row < kCalibrationCoverageGridDim &&
        s.cell_col >= 0 && s.cell_col < kCalibrationCoverageGridDim) {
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
  std::lock_guard lock(mu_);
  auto it = std::find_if(samples_.begin(), samples_.end(),
                         [sample_id](const RecordedSample& s) {
                           return s.id == sample_id;
                         });
  if (it == samples_.end()) return false;
  samples_.erase(it);
  ++mutation_version_;
  for (auto& s : samples_) {
    s.reproj_error_px = kUnknownReprojErrorPx;
  }
  RecomputeCoverageStatsLocked();
  last_result_.reset();
  if (samples_.empty()) {
    state_ = CalibrationSessionState::kIdle;
    live_board_detected_ = false;
    live_matched_tags_ = 0;
    live_matched_corners_ = 0;
    live_preview_corners_.clear();
    live_preview_corner_ids_.clear();
  } else {
    state_ = CalibrationSessionState::kCapturing;
  }
  return true;
}

CalibrationSampleResult CalibrationSession::AddTagDetectionsSample(
    const std::vector<TagDetection>& tags, int64_t timestamp_ns) {
  UpdateLivePreview(tags);
  const CalibrationBoardSpec spec = board_spec();
  return AddTagDetectionsSample(tags, spec, timestamp_ns);
}

CalibrationSampleResult CalibrationSession::AddTagDetectionsSample(
    const std::vector<TagDetection>& tags, const CalibrationBoardSpec& board,
    int64_t timestamp_ns) {
  if (IsImageBasedBoardType(board.board_type)) {
    CalibrationSampleResult out;
    out.accepted = false;
    out.reason =
        "active calibration session uses an image-based board; use "
        "AddImageSample instead of tag detections";
    out.guidance = guidance();
    return out;
  }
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

CalibrationSampleResult CalibrationSession::AddImageSample(
    std::span<const uint8_t> gray_pixels, uint32_t width, uint32_t height,
    uint32_t stride_bytes, int64_t timestamp_ns) {
  CalibrationBoardSpec snap_spec;
  uint64_t snap_session_version = 0;
  {
    std::lock_guard lock(mu_);
    CalibrationSampleResult out;
    if (state_ != CalibrationSessionState::kCapturing) {
      out.accepted = false;
      out.reason = "calibration session is not active";
      out.guidance = GuidanceLocked();
      return out;
    }
    if (!IsImageBasedBoardType(board_spec_.board_type)) {
      out.accepted = false;
      out.reason =
          "active calibration session is not configured for an image-based "
          "board";
      out.guidance = GuidanceLocked();
      return out;
    }
    if (width != options_.width || height != options_.height) {
      out.accepted = false;
      out.reason = "frame dimensions (" + std::to_string(width) + "x" +
                   std::to_string(height) +
                   ") do not match calibration session (" +
                   std::to_string(options_.width) + "x" +
                   std::to_string(options_.height) + ")";
      out.guidance = GuidanceLocked();
      return out;
    }
    snap_spec = board_spec_;
    snap_session_version = session_version_;
  }

  // Run pixel-based detection completely off-lock so concurrent StatusJson()
  // and preview readers never block on full-frame pixel scans.
  ImageBoardDetection det = DetectImageBoardOffLock(snap_spec, gray_pixels,
                                                    width, height, stride_bytes);

  CalibrationFrameSample sample;
  sample.timestamp_ns = timestamp_ns;
  if (det.found) {
    sample.points = std::move(det.points);
  }

  std::lock_guard lock(mu_);
  if (state_ != CalibrationSessionState::kCapturing ||
      session_version_ != snap_session_version ||
      board_spec_.board_type != snap_spec.board_type) {
    CalibrationSampleResult out;
    out.accepted = false;
    out.reason = "calibration session changed during image capture";
    out.guidance = GuidanceLocked();
    return out;
  }

  if (!det.found) {
    live_board_detected_ = false;
    live_matched_tags_ = 0;
    live_matched_corners_ = 0;
    live_preview_corners_.clear();
    live_preview_corner_ids_.clear();
    CalibrationSampleResult out;
    out.accepted = false;
    out.reason = det.reason.empty() ? "calibration target not detected"
                                    : det.reason;
    out.guidance = GuidanceLocked();
    return out;
  }

  live_board_detected_ = true;
  live_matched_tags_ = det.matched_tags;
  live_matched_corners_ =
      static_cast<uint32_t>(det.preview_corners_px.size());
  live_preview_corners_ = std::move(det.preview_corners_px);
  live_preview_corner_ids_ = std::move(det.preview_corner_ids);
  return AddFrameSampleLocked(sample);
}

CalibrationSampleResult CalibrationSession::AddCheckerboardImageSample(
    std::span<const uint8_t> gray_pixels, uint32_t width, uint32_t height,
    uint32_t stride_bytes, int64_t timestamp_ns) {
  {
    std::lock_guard lock(mu_);
    if (state_ == CalibrationSessionState::kCapturing &&
        board_spec_.board_type != "checkerboard") {
      CalibrationSampleResult out;
      out.accepted = false;
      out.reason =
          "active calibration session is not configured for checkerboard";
      out.guidance = GuidanceLocked();
      return out;
    }
  }
  return AddImageSample(gray_pixels, width, height, stride_bytes, timestamp_ns);
}

CalibrationSolveResult CalibrationSession::Solve(
    CameraConfigEntry* save_target) {
  CalibrationSolveResult res;
  CalibrationSessionOptions snap_options;
  CalibrationBoardSpec snap_board_spec;
  std::vector<CalibrationFrameSample> snap_samples;
  uint64_t snap_version = 0;

  {
    std::lock_guard lock(mu_);
    if (solving_) {
      res.success = false;
      res.error = "calibration solve already in progress";
      return res;
    }
    if (state_ != CalibrationSessionState::kCapturing &&
        state_ != CalibrationSessionState::kSolved) {
      res.success = false;
      res.error = "calibration session is not active";
      return res;
    }
    const uint32_t covered = CellsCoveredLocked();
    const uint32_t scale_buckets_hit = (scale_near_ > 0 ? 1u : 0u) +
                                       (scale_mid_ > 0 ? 1u : 0u) +
                                       (scale_far_ > 0 ? 1u : 0u);
    if (samples_.size() < options_.min_samples ||
        covered < options_.min_cells_covered ||
        scale_buckets_hit < kMinScaleBucketsRequired ||
        skewed_count_ < options_.min_skewed_samples) {
      res.success = false;
      if (samples_.size() < options_.min_samples) {
        res.error = "need at least " + std::to_string(options_.min_samples) +
                    " samples to solve (currently have " +
                    std::to_string(samples_.size()) + ")";
      } else if (covered < options_.min_cells_covered) {
        res.error = "need at least " +
                    std::to_string(options_.min_cells_covered) +
                    " grid cells covered (currently " +
                    std::to_string(covered) + ")";
      } else if (scale_buckets_hit < kMinScaleBucketsRequired) {
        res.error =
            "need samples across at least 2 distance buckets (near/mid/far)";
      } else {
        res.error = "need at least " +
                    std::to_string(options_.min_skewed_samples) +
                    " tilted/skewed samples (currently " +
                    std::to_string(skewed_count_) + ")";
      }
      last_result_ = res;
      return res;
    }
    snap_options = options_;
    snap_board_spec = board_spec_;
    snap_version = mutation_version_;
    snap_samples.reserve(samples_.size());
    for (const auto& rec : samples_) {
      snap_samples.push_back(rec.sample);
    }
    solving_ = true;
  }

  struct SolvingGuard {
    std::mutex& mu;
    bool& flag;
    bool active{true};
    ~SolvingGuard() {
      if (active) {
        std::lock_guard lock(mu);
        flag = false;
      }
    }
  } solving_guard{mu_, solving_, true};

  auto commit_failure = [&](std::string err_msg) -> CalibrationSolveResult {
    res.success = false;
    res.error = std::move(err_msg);
    std::lock_guard lock(mu_);
    solving_ = false;
    solving_guard.active = false;
    if (mutation_version_ == snap_version) {
      state_ = CalibrationSessionState::kFailed;
      last_result_ = res;
    } else {
      res.error = "calibration session was modified during solve";
    }
    return res;
  };

  // Lock-free nonlinear solve phase (Zhang initialization + Huber-LM +
  // outlier rejection + L2 polish + Schur covariance + K-fold CV).
  std::vector<gpu_apriltags::Mat3> Hs;
  std::vector<CalibrationFrameSample> valid_samples;
  std::vector<size_t> valid_sample_indices;
  Hs.reserve(snap_samples.size());
  valid_samples.reserve(snap_samples.size());
  valid_sample_indices.reserve(snap_samples.size());
  for (size_t i = 0; i < snap_samples.size(); ++i) {
    gpu_apriltags::Mat3 H{};
    if (EstimateHomographyDLT(snap_samples[i].points, H)) {
      Hs.push_back(H);
      valid_samples.push_back(snap_samples[i]);
      valid_sample_indices.push_back(i);
    }
  }
  if (valid_samples.size() < snap_options.min_solve_samples) {
    return commit_failure("too few non-degenerate planar samples to solve");
  }

  gpu_apriltags::CameraModel cam;
  cam.width = static_cast<int>(snap_options.width);
  cam.height = static_cast<int>(snap_options.height);
  cam.distortion_model = snap_options.distortion_model;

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
  if (valid_samples.size() > snap_options.min_solve_samples &&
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
    if (inlier_idxs.size() >= snap_options.min_solve_samples &&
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
    return commit_failure(
        "calibration optimization did not converge to valid intrinsics");
  }

  std::string model_err;
  if (!ValidateNonFoldingCameraModel(cam, valid_samples, &model_err)) {
    return commit_failure(model_err);
  }

  double worst_view_rms = 0.0;
  for (double vr : frame_rms) {
    if (!std::isfinite(vr)) {
      return commit_failure("calibration produced non-finite per-view residual");
    }
    worst_view_rms = std::max(worst_view_rms, vr);
  }
  if (worst_view_rms > kMaxWorstViewRmsPx) {
    return commit_failure("calibration worst-view reprojection error too high (" +
                          std::to_string(worst_view_rms) + " px)");
  }

  const double reproj_rms_px =
      std::sqrt(raw_sq_sum / static_cast<double>(total_pts));

  // Compute per-snapshot reprojection errors (inliers + rejected outliers)
  // completely off-lock using the snapshotted samples.
  std::vector<double> snap_reproj_errors(snap_samples.size(),
                                         kUnknownReprojErrorPx);
  for (size_t k = 0; k < valid_sample_indices.size(); ++k) {
    snap_reproj_errors[valid_sample_indices[k]] = frame_rms[k];
  }
  for (size_t rej_idx : rejected_sample_indices) {
    gpu_apriltags::Mat3 H_rej{};
    if (EstimateHomographyDLT(snap_samples[rej_idx].points, H_rej)) {
      gpu_apriltags::SE3 T_rej = PoseFromHomography(H_rej, cam);
      snap_reproj_errors[rej_idx] = RefinePoseOnlyLM(
          snap_samples[rej_idx], cam, T_rej, kOutlierPoseRefineIters);
    }
  }

  // Schur-complement intrinsic parameter & corner projection uncertainty.
  const SchurUncertaintyStats schur = ComputeSchurUncertainty(
      valid_samples, cam, poses, final_reg, raw_sq_sum, total_pts);

  // K-fold (K = min(5, num_active_views)) held-out cross-validation.
  const double held_out_rms = ComputeHeldOutCrossValidationRms(
      valid_samples, Hs, cam.width, cam.height, target_model);

  if (!std::isfinite(reproj_rms_px) ||
      (!std::isfinite(held_out_rms) && held_out_rms != kUnknownReprojErrorPx)) {
    return commit_failure(
        "calibration produced non-finite reprojection error");
  }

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
      IsSingleTagBoard(snap_options, snap_board_spec);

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
        "use a multi-tag AprilGrid, checkerboard, ChArUco, or circles grid";
  } else if (rec.quality_label == "Poor") {
    apply_rejected_reason =
        "calibration quality is Poor (held_out_reproj=" +
        std::to_string(rec.held_out_reproj_error_px) +
        " px, max_corner_unc=" +
        std::to_string(rec.max_corner_uncertainty_px) +
        " px); existing camera config preserved";
  }

  // Commit phase under internal mutex: abort cleanly if the session changed
  // while Solve() was executing lock-free.
  std::lock_guard lock(mu_);
  solving_ = false;
  solving_guard.active = false;
  if (mutation_version_ != snap_version) {
    res.success = false;
    res.error = "calibration session was modified during solve";
    res.applied_to_config = false;
    return res;
  }

  for (size_t i = 0; i < samples_.size() && i < snap_reproj_errors.size();
       ++i) {
    samples_[i].reproj_error_px = snap_reproj_errors[i];
  }
  if (apply_rejected_reason.empty() && save_target != nullptr) {
    const std::string res_key =
        CameraConfigEntry::ResolutionKey(snap_options.width,
                                         snap_options.height);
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
  solved_version_ = snap_version;
  last_result_ = res;
  return res;
}

bool CalibrationSession::TryApplySolveResult(
    CalibrationSolveResult* solve_result, CameraConfigEntry* save_target) {
  if (!solve_result || !save_target || !solve_result->success) {
    return false;
  }
  if (!solve_result->apply_rejected_reason.empty() ||
      IsPoorCalibrationQuality(solve_result->record)) {
    return false;
  }
  std::lock_guard lock(mu_);
  if (state_ != CalibrationSessionState::kSolved ||
      !last_result_.has_value() || !last_result_->success ||
      solved_version_ != mutation_version_) {
    return false;
  }
  const bool is_single_tag_board = IsSingleTagBoard(options_, board_spec_);
  if (is_single_tag_board) {
    return false;
  }
  const std::string res_key =
      CameraConfigEntry::ResolutionKey(options_.width, options_.height);
  save_target->calibrations[res_key] = solve_result->record;
  solve_result->applied_to_config = true;
  last_result_->applied_to_config = true;
  return true;
}

nlohmann::json CalibrationSession::StatusJson() const {
  std::lock_guard lock(mu_);
  nlohmann::json grid_flat = nlohmann::json::array();
  nlohmann::json grid_2d = nlohmann::json::array();
  for (int r = 0; r < kCalibrationCoverageGridDim; ++r) {
    nlohmann::json row_arr = nlohmann::json::array();
    for (int c = 0; c < kCalibrationCoverageGridDim; ++c) {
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
  const uint32_t count = static_cast<uint32_t>(samples_.size());

  nlohmann::json preview_corners = nlohmann::json::array();
  nlohmann::json preview_corner_ids = nlohmann::json::array();
  if (live_board_detected_ && !live_preview_corners_.empty()) {
    for (const auto& pt : live_preview_corners_) {
      preview_corners.push_back({pt[0], pt[1]});
    }
    for (int32_t cid : live_preview_corner_ids_) {
      preview_corner_ids.push_back(cid);
    }
  }

  return {
      {"active", state_ == CalibrationSessionState::kCapturing},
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
      {"live_preview_corners", std::move(preview_corners)},
      {"live_preview_corner_ids", std::move(preview_corner_ids)},
      {"samples_captured", count},
      {"sample_count", count},
      {"samples", std::move(samples_arr)},
      {"min_samples", options_.min_samples},
      {"coverage_grid", std::move(grid_flat)},
      {"coverage_grid_2d", std::move(grid_2d)},
      {"cells_covered", CellsCoveredLocked()},
      {"scale_buckets",
       {{"near", scale_near_}, {"mid", scale_mid_}, {"far", scale_far_}}},
      {"skew_counts", {{"flat", flat_count_}, {"skewed", skewed_count_}}},
      {"skew_diversity_ok", skewed_count_ >= options_.min_skewed_samples},
      {"ready_to_solve", ReadyToSolveLocked()},
      {"guidance", GuidanceLocked()},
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
