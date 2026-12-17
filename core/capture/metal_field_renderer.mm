#import <CoreGraphics/CoreGraphics.h>
#import <Foundation/Foundation.h>
#import <ImageIO/ImageIO.h>
#import <Metal/Metal.h>
#import <simd/simd.h>

#include "core/capture/metal_field_renderer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <random>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/capture/gltf_loader.hpp"

namespace vision {
namespace {

// Perspective clipping planes (meters).
constexpr float kNearClipM = 0.08f;
constexpr float kFarClipM = 120.0f;

// AprilTag occlusion & supersampling geometry constants.
constexpr int32_t kMaxVisibilityMaskTagId = 64;
constexpr double kTagMinCornerDepthM = 0.10;
constexpr double kTagImageMarginPx = 4.0;
constexpr double kTagMinOuterDepthM = 0.05;
constexpr double kTagQuietZoneScale = 1.15;
constexpr int kTagBboxPadPx = 2;
constexpr double kTagRayPlaneEps = 1e-9;
constexpr double kTagSupersampleWeight = 0.25;
// Forward depth bias (12 mm) preventing Z-fighting for tags mounted flush on
// real CAD walls/hubs (covering minor Welded vs AndyMark tolerances) while
// preserving full 3D occlusion behind solid hubs, walls, and trenches.
constexpr double kTagDepthBiasM = 0.012;
constexpr size_t kBgraBytesPerPixel = 4u;
constexpr size_t kCgBitsPerComponent = 8u;
constexpr uint8_t kOpaqueAlphaByte = 255u;
constexpr long kColorByteMin = 0L;
constexpr long kColorByteMax = 255L;
constexpr double kPixelCenterOffsetPx = 0.5;
constexpr double kOverscanBorderPadPx = 1.0;
constexpr double kDistortionOverscanMarginTan = 0.04;
constexpr double kDistortionMaxTanCoord = 4.5;
constexpr uint32_t kMaxDecodedTextureDimPx = 2048u;
constexpr double kCameraModelEps = 1e-9;
constexpr double kMaxZoneLineM = 4.0;
constexpr double kZoneLineLengthFraction = 0.28;
constexpr double kArenaClearR = 0.055;
constexpr double kArenaClearG = 0.068;
constexpr double kArenaClearB = 0.095;

// Camera frustum culling constants (Gribb-Hartmann planes in field NWU meters).
constexpr size_t kNumFrustumPlanes = 6u;
constexpr float kFrustumCullSafetyMarginM = 0.02f;
constexpr float kFrustumPlaneMinNorm = 1e-6f;
constexpr size_t kMinVisibleInstanceBufCap = 64u;
constexpr uint64_t kHashCombineMagic = 0x9E3779B97F4A7C15ULL;

// Embedded Metal Shading Language (MSL) PBR 3D arena + distortion warp shaders.
static NSString* const kFieldPbrShaderSource = @R"(
#include <metal_stdlib>
using namespace metal;

struct VertexIn {
  packed_float3 position_m;
  packed_float3 normal;
  packed_float2 uv;
  packed_float4 color;
};

struct FrameUniforms {
  float4x4 view_matrix;
  float4x4 proj_matrix;
  float4 camera_pos_m;
  float4 field_bounds_m;  // (min_x, max_x, min_y, max_y)
  float4 field_flags;     // x: blue_on_pos_x (0 or 1), y: zone_line_m
};

struct MaterialUniforms {
  float4 base_color;
  float4 emissive_pad;
  float4 pbr_params;  // x: metallic, y: roughness, z: has_texture, w: procedural_kind
};

struct InstanceData {
  float4x4 model_matrix;
  float4x4 normal_matrix;
  float4 bound_sphere;
};

struct VertexOut {
  float4 clip_pos [[position]];
  float3 world_pos;
  float3 world_normal;
  float2 uv;
  float4 vertex_color;
  float view_z;
};

struct FragmentOut {
  float4 color [[color(0)]];
  float depth_m [[color(1)]];
};

vertex VertexOut field_vertex_main(
    uint vid [[vertex_id]],
    uint iid [[instance_id]],
    const device VertexIn* vertices [[buffer(0)]],
    constant FrameUniforms& frame [[buffer(1)]],
    const device InstanceData* instances [[buffer(3)]]) {
  VertexIn v = vertices[vid];
  InstanceData inst = instances[iid];
  float3 wp = (inst.model_matrix * float4(float3(v.position_m), 1.0)).xyz;
  float4 vp = frame.view_matrix * float4(wp, 1.0);
  VertexOut out;
  out.clip_pos = frame.proj_matrix * vp;
  out.world_pos = wp;
  out.world_normal = (inst.normal_matrix * float4(float3(v.normal), 0.0)).xyz;
  out.uv = float2(v.uv);
  out.vertex_color = float4(v.color);
  out.view_z = vp.z;
  return out;
}

static float hash21(float2 p) {
  p = fract(p * float2(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

static float3 apply_carpet_pattern(float3 base_rgb, float3 wp,
                                   float4 bounds, float4 flags) {
  float min_x = bounds.x;
  float max_x = bounds.y;
  float min_y = bounds.z;
  float max_y = bounds.w;
  float field_l = max(0.5, max_x - min_x);
  float field_w = max(0.5, max_y - min_y);
  float fx = wp.x - min_x;
  float fy = wp.y - min_y;
  float half_l = 0.5 * field_l;
  float half_w = 0.5 * field_w;
  float zone_line = flags.y;
  bool blue_pos_x = (flags.x > 0.5);

  // Subtle alliance zone carpet tinting (red vs blue vs neutral charcoal).
  float3 rgb = base_rgb;
  bool in_min_zone = (fx < zone_line);
  bool in_max_zone = (fx > field_l - zone_line);
  if (in_min_zone) {
    rgb = blue_pos_x ? mix(rgb, float3(0.32, 0.16, 0.17), 0.30)
                     : mix(rgb, float3(0.15, 0.21, 0.34), 0.30);
  } else if (in_max_zone) {
    rgb = blue_pos_x ? mix(rgb, float3(0.15, 0.21, 0.34), 0.30)
                     : mix(rgb, float3(0.32, 0.16, 0.17), 0.30);
  }

  // Multi-scale carpet weave grain + faint 1 m carpet seam strips.
  float grain = (hash21(floor(wp.xy * 18.0)) - 0.5) * 0.032 +
                (hash21(floor(wp.xy * 5.0)) - 0.5) * 0.018;
  rgb += grain;

  float2 grid_frac = fract(float2(fx, fy));
  if (grid_frac.x < 0.014 || grid_frac.x > 0.986 ||
      grid_frac.y < 0.014 || grid_frac.y > 0.986) {
    rgb *= 1.07;
  }

  // Crisp FRC field gaffer tape markings.
  bool on_border = (fx < 0.055 || fx > field_l - 0.055 ||
                    fy < 0.055 || fy > field_w - 0.055);
  bool on_center = (abs(fx - half_l) < 0.035);
  bool on_zone_min = (abs(fx - zone_line) < 0.032);
  bool on_zone_max = (abs(fx - (field_l - zone_line)) < 0.032);
  float center_r = length(float2(fx - half_l, fy - half_w));
  bool on_circle = (abs(center_r - 1.25) < 0.034);

  if (on_border || on_center || on_circle) {
    rgb = float3(0.84, 0.85, 0.86);
  } else if (on_zone_min) {
    rgb = blue_pos_x ? float3(0.76, 0.16, 0.16) : float3(0.14, 0.36, 0.80);
  } else if (on_zone_max) {
    rgb = blue_pos_x ? float3(0.14, 0.36, 0.80) : float3(0.76, 0.16, 0.16);
  }
  return max(rgb, float3(0.01));
}

static float3 shade_arena_light(float3 N, float3 V, float3 L, float3 LC,
                                float3 diffuse_albedo, float3 F0,
                                float spec_pow, float spec_norm) {
  float ndl = max(dot(N, L), 0.0);
  float3 H = normalize(L + V);
  float ndh = max(dot(N, H), 0.0);
  float vdh = max(dot(V, H), 0.0);
  float3 F = F0 + (1.0 - F0) * pow(1.0 - vdh, 5.0);
  float spec = pow(ndh, spec_pow) * spec_norm;
  return (diffuse_albedo * (1.0 - F) + F * spec) * LC * ndl;
}

fragment FragmentOut field_fragment_main(
    VertexOut in [[stage_in]],
    constant FrameUniforms& frame [[buffer(1)]],
    constant MaterialUniforms& mat [[buffer(2)]],
    texture2d<float> base_tex [[texture(0)]],
    sampler linear_samp [[sampler(0)]]) {
  float3 V = normalize(frame.camera_pos_m.xyz - in.world_pos);
  float3 N = normalize(in.world_normal);
  // Orient normals toward camera for two-sided rendering so both single-sided
  // thin sheets and negative-determinant mirrored CAD instances shade cleanly.
  if (dot(N, V) < 0.0) N = -N;

  float4 albedo = mat.base_color * in.vertex_color;
  if (mat.pbr_params.z > 0.5) {
    albedo *= base_tex.sample(linear_samp, in.uv);
  }

  int proc_kind = int(round(mat.pbr_params.w));
  if (proc_kind == 1) {
    albedo.rgb = apply_carpet_pattern(albedo.rgb, in.world_pos,
                                      frame.field_bounds_m, frame.field_flags);
  } else if (proc_kind == 2) {
    float tile = (hash21(floor(in.world_pos.xy * 0.5)) - 0.5) * 0.025 +
                 (hash21(floor(in.world_pos.xy * 6.0)) - 0.5) * 0.015;
    albedo.rgb = max(float3(0.02), albedo.rgb + tile);
  } else if (proc_kind == 3) {
    // Subtle architectural panel seams & brushed aluminum sheen variation.
    float seam = (fract(in.uv.x * 0.54) < 0.016 || fract(in.uv.y * 0.95) < 0.018)
                     ? 0.82
                     : 1.0;
    float brush = (hash21(floor(in.uv * float2(12.0, 48.0))) - 0.5) * 0.025;
    albedo.rgb = max(float3(0.02), albedo.rgb * seam + brush);
  }

  float metallic = clamp(mat.pbr_params.x, 0.0, 1.0);
  float roughness = clamp(mat.pbr_params.y, 0.05, 1.0);
  float3 F0 = mix(float3(0.04), albedo.rgb, metallic);
  float3 diffuse_albedo = albedo.rgb * (1.0 - metallic);

  // Two overhead indoor arena stadium lights + floor bounce.
  float3 L1 = normalize(float3(0.32, 0.24, 0.91));
  float3 C1 = float3(1.18, 1.15, 1.10);
  float3 L2 = normalize(float3(-0.46, -0.34, 0.82));
  float3 C2 = float3(0.62, 0.67, 0.78);

  float spec_pow = mix(96.0, 8.0, roughness * roughness);
  float spec_norm = (spec_pow + 2.0) / 16.0;

  float3 lit =
      shade_arena_light(N, V, L1, C1, diffuse_albedo, F0, spec_pow, spec_norm) +
      shade_arena_light(N, V, L2, C2, diffuse_albedo, F0, spec_pow, spec_norm);

  // Hemisphere studio/arena ambient + environment reflection for metals.
  float hemi = 0.5 * N.z + 0.5;
  float3 sky_amb = float3(0.42, 0.46, 0.54);
  float3 gnd_amb = float3(0.18, 0.19, 0.21);
  float3 env_amb = mix(gnd_amb, sky_amb, hemi);
  float3 R = reflect(-V, N);
  float3 env_refl = mix(gnd_amb, float3(0.70, 0.75, 0.82), 0.5 * R.z + 0.5);
  float ndv = max(dot(N, V), 0.0);
  float3 F_env = F0 + (max(float3(1.0 - roughness), F0) - F0) * pow(1.0 - ndv, 5.0);
  lit += diffuse_albedo * env_amb * 0.75 + F_env * env_refl * (0.45 + 0.35 * metallic);

  // Ground contact ambient occlusion for vertical walls/hubs/objects near z=0.
  float vertical_factor = clamp(1.0 - abs(N.z), 0.0, 1.0);
  float contact_ao = mix(1.0, smoothstep(0.0, 0.26, max(in.world_pos.z, 0.0)) * 0.38 + 0.62,
                         vertical_factor);
  lit *= contact_ao;

  lit += mat.emissive_pad.xyz;

  // Gentle indoor arena distance haze beyond 16 m.
  float fog = clamp((in.view_z - 16.0) * 0.018, 0.0, 0.35);
  lit = mix(lit, float3(0.08, 0.10, 0.13), fog);

  // Reinhard/filmic tone curve + sRGB gamma encode.
  float3 mapped = lit / (lit + float3(0.85));
  float3 srgb = pow(clamp(mapped, 0.0, 1.0), float3(1.0 / 2.2));

  FragmentOut out;
  out.color = float4(srgb, albedo.a);
  out.depth_m = max(in.view_z, 0.001);
  return out;
}

struct WarpVertexOut {
  float4 clip_pos [[position]];
  float2 uv;
};

vertex WarpVertexOut distortion_warp_vertex(uint vid [[vertex_id]]) {
  float2 uv = float2((vid == 1) ? 2.0 : 0.0, (vid == 2) ? 2.0 : 0.0);
  WarpVertexOut out;
  out.uv = uv;
  out.clip_pos = float4(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, 0.0, 1.0);
  return out;
}

fragment FragmentOut distortion_warp_fragment(
    WarpVertexOut in [[stage_in]],
    texture2d<float> src_color [[texture(0)]],
    texture2d<float> src_depth [[texture(1)]],
    texture2d<float> remap_uv [[texture(2)]],
    sampler linear_samp [[sampler(0)]],
    sampler nearest_samp [[sampler(1)]]) {
  float2 mapped = remap_uv.sample(nearest_samp, in.uv).xy;
  FragmentOut out;
  if (mapped.x < 0.0 || mapped.x > 1.0 || mapped.y < 0.0 || mapped.y > 1.0) {
    out.color = float4(0.055, 0.068, 0.095, 1.0);
    out.depth_m = 1000.0;
    return out;
  }
  out.color = src_color.sample(linear_samp, mapped);
  out.depth_m = src_depth.sample(nearest_samp, mapped).x;
  return out;
}
)";

struct FrameUniforms {
  simd_float4x4 view_matrix;
  simd_float4x4 proj_matrix;
  simd_float4 camera_pos_m;
  simd_float4 field_bounds_m;
  simd_float4 field_flags;
};

struct MaterialUniforms {
  simd_float4 base_color;
  simd_float4 emissive_pad;
  simd_float4 pbr_params;
};

simd_float4x4 BuildViewMatrix(const gpu_apriltags::SE3& T_cam_field) noexcept {
  const auto& R = T_cam_field.R;
  const auto& t = T_cam_field.t;
  simd_float4x4 m;
  m.columns[0] = simd_make_float4(static_cast<float>(R[0]), static_cast<float>(R[3]),
                                  static_cast<float>(R[6]), 0.0f);
  m.columns[1] = simd_make_float4(static_cast<float>(R[1]), static_cast<float>(R[4]),
                                  static_cast<float>(R[7]), 0.0f);
  m.columns[2] = simd_make_float4(static_cast<float>(R[2]), static_cast<float>(R[5]),
                                  static_cast<float>(R[8]), 0.0f);
  m.columns[3] = simd_make_float4(static_cast<float>(t[0]), static_cast<float>(t[1]),
                                  static_cast<float>(t[2]), 1.0f);
  return m;
}

simd_float4x4 BuildProjectionMatrix(double fx, double fy, double cx, double cy,
                                    int width, int height, float near_m,
                                    float far_m) noexcept {
  const float w = static_cast<float>(std::max(1, width));
  const float h = static_cast<float>(std::max(1, height));
  const float sx = static_cast<float>(2.0 * fx) / w;
  const float sy = static_cast<float>(2.0 * fy) / h;
  const float ox = static_cast<float>(2.0 * cx) / w - 1.0f;
  const float oy = 1.0f - static_cast<float>(2.0 * cy) / h;
  const float q = far_m / (far_m - near_m);
  const float qn = -(far_m * near_m) / (far_m - near_m);

  simd_float4x4 p;
  p.columns[0] = simd_make_float4(sx, 0.0f, 0.0f, 0.0f);
  p.columns[1] = simd_make_float4(0.0f, -sy, 0.0f, 0.0f);
  p.columns[2] = simd_make_float4(ox, oy, q, 1.0f);
  p.columns[3] = simd_make_float4(0.0f, 0.0f, qn, 0.0f);
  return p;
}

bool SameCameraModel(const gpu_apriltags::CameraModel& a,
                     const gpu_apriltags::CameraModel& b) noexcept {
  return a.width == b.width && a.height == b.height &&
         a.distortion_model == b.distortion_model &&
         std::abs(a.fx - b.fx) <= kCameraModelEps &&
         std::abs(a.fy - b.fy) <= kCameraModelEps &&
         std::abs(a.cx - b.cx) <= kCameraModelEps &&
         std::abs(a.cy - b.cy) <= kCameraModelEps &&
         std::abs(a.k1 - b.k1) <= kCameraModelEps &&
         std::abs(a.k2 - b.k2) <= kCameraModelEps &&
         std::abs(a.p1 - b.p1) <= kCameraModelEps &&
         std::abs(a.p2 - b.p2) <= kCameraModelEps &&
         std::abs(a.k3 - b.k3) <= kCameraModelEps &&
         std::abs(a.k4 - b.k4) <= kCameraModelEps &&
         std::abs(a.k5 - b.k5) <= kCameraModelEps &&
         std::abs(a.k6 - b.k6) <= kCameraModelEps &&
         std::abs(a.fisheye_k[0] - b.fisheye_k[0]) <= kCameraModelEps &&
         std::abs(a.fisheye_k[1] - b.fisheye_k[1]) <= kCameraModelEps &&
         std::abs(a.fisheye_k[2] - b.fisheye_k[2]) <= kCameraModelEps &&
         std::abs(a.fisheye_k[3] - b.fisheye_k[3]) <= kCameraModelEps;
}

id<MTLTexture> DecodeTextureWithImageIO(id<MTLDevice> device,
                                        const FieldTextureImage& img) {
  if (!device || img.encoded_bytes.empty()) return nil;
  @autoreleasepool {
    NSData* data = [NSData dataWithBytes:img.encoded_bytes.data()
                                  length:img.encoded_bytes.size()];
    CGImageSourceRef src =
        CGImageSourceCreateWithData((__bridge CFDataRef)data, nullptr);
    if (!src) return nil;
    CGImageRef cg_img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!cg_img) return nil;

    const size_t raw_w = CGImageGetWidth(cg_img);
    const size_t raw_h = CGImageGetHeight(cg_img);
    if (raw_w == 0 || raw_h == 0) {
      CGImageRelease(cg_img);
      return nil;
    }
    const double scale = std::min(
        1.0,
        static_cast<double>(kMaxDecodedTextureDimPx) /
            static_cast<double>(std::max(raw_w, raw_h)));
    const size_t w = std::max<size_t>(1u, static_cast<size_t>(std::lround(raw_w * scale)));
    const size_t h = std::max<size_t>(1u, static_cast<size_t>(std::lround(raw_h * scale)));

    std::vector<uint8_t> rgba(w * h * kBgraBytesPerPixel, 0u);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    const uint32_t bitmap_info =
        static_cast<uint32_t>(kCGImageAlphaPremultipliedLast) |
        static_cast<uint32_t>(kCGBitmapByteOrder32Big);
    CGContextRef ctx = CGBitmapContextCreate(
        rgba.data(), w, h, kCgBitsPerComponent, w * kBgraBytesPerPixel, cs,
        bitmap_info);
    CGColorSpaceRelease(cs);
    if (!ctx) {
      CGImageRelease(cg_img);
      return nil;
    }
    CGContextSetInterpolationQuality(ctx, kCGInterpolationMedium);
    CGContextDrawImage(ctx, CGRectMake(0, 0, static_cast<CGFloat>(w), static_cast<CGFloat>(h)),
                       cg_img);
    CGContextRelease(ctx);
    CGImageRelease(cg_img);

    MTLTextureDescriptor* desc = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm_sRGB
                                     width:w
                                    height:h
                                 mipmapped:NO];
    desc.storageMode = MTLStorageModeShared;
    desc.usage = MTLTextureUsageShaderRead;
    id<MTLTexture> tex = [device newTextureWithDescriptor:desc];
    if (!tex) return nil;
    [tex replaceRegion:MTLRegionMake2D(0, 0, w, h)
           mipmapLevel:0
             withBytes:rgba.data()
           bytesPerRow:w * kBgraBytesPerPixel];
    return tex;
  }
}

// Extracts 6 inward-facing normalized frustum planes in field NWU coordinates
// from Metal view-projection matrix (NDC x,y in [-1, 1], z in [0, 1]).
std::array<simd_float4, kNumFrustumPlanes> ExtractFrustumPlanes(
    const simd_float4x4& view_proj) noexcept {
  const simd_float4 row0 = simd_make_float4(
      view_proj.columns[0].x, view_proj.columns[1].x,
      view_proj.columns[2].x, view_proj.columns[3].x);
  const simd_float4 row1 = simd_make_float4(
      view_proj.columns[0].y, view_proj.columns[1].y,
      view_proj.columns[2].y, view_proj.columns[3].y);
  const simd_float4 row2 = simd_make_float4(
      view_proj.columns[0].z, view_proj.columns[1].z,
      view_proj.columns[2].z, view_proj.columns[3].z);
  const simd_float4 row3 = simd_make_float4(
      view_proj.columns[0].w, view_proj.columns[1].w,
      view_proj.columns[2].w, view_proj.columns[3].w);

  std::array<simd_float4, kNumFrustumPlanes> planes = {{
      row3 + row0,  // Left   (clip.w + clip.x >= 0)
      row3 - row0,  // Right  (clip.w - clip.x >= 0)
      row3 + row1,  // Bottom (clip.w + clip.y >= 0)
      row3 - row1,  // Top    (clip.w - clip.y >= 0)
      row2,         // Near   (clip.z >= 0)
      row3 - row2,  // Far    (clip.w - clip.z >= 0)
  }};
  for (auto& p : planes) {
    const float len = std::sqrt(p.x * p.x + p.y * p.y + p.z * p.z);
    if (std::isfinite(len) && len > kFrustumPlaneMinNorm) {
      p /= len;
    } else {
      // Degenerate plane: fail open so we never falsely cull valid geometry.
      p = simd_make_float4(0.0f, 0.0f, 0.0f, 1.0f);
    }
  }
  return planes;
}

bool SphereIntersectsFrustum(
    const std::array<simd_float4, kNumFrustumPlanes>& planes,
    const FieldInstance3D& inst) noexcept {
  if (!(inst.bound_radius_m > 0.0f) || !std::isfinite(inst.bound_radius_m) ||
      !std::isfinite(inst.bound_cx) || !std::isfinite(inst.bound_cy) ||
      !std::isfinite(inst.bound_cz)) {
    return true;
  }
  const float neg_r = -(inst.bound_radius_m + kFrustumCullSafetyMarginM);
  for (const auto& p : planes) {
    const float dist =
        p.x * inst.bound_cx + p.y * inst.bound_cy + p.z * inst.bound_cz + p.w;
    if (dist < neg_r) return false;
  }
  return true;
}

uint64_t DoubleToStableBits(double v) noexcept {
  const double norm = (v == 0.0) ? 0.0 : v;
  return std::bit_cast<uint64_t>(norm);
}

void HashCombineU64(size_t& seed, uint64_t v) noexcept {
  seed ^= static_cast<size_t>(v) + static_cast<size_t>(kHashCombineMagic) +
          (seed << 6u) + (seed >> 2u);
}

struct GpuScene {
  id<MTLBuffer> vertex_buffer = nil;
  id<MTLBuffer> index_buffer = nil;
  std::vector<FieldInstance3D> cpu_instances;
  std::vector<FieldMaterial3D> materials;
  std::vector<FieldSubmesh3D> submeshes;
  std::vector<id<MTLTexture>> textures;
  uint64_t total_instanced_triangles{0};
  bool valid{false};
};

std::shared_ptr<const GpuScene> UploadSceneToMetal(id<MTLDevice> device,
                                                   const FieldSceneMesh& mesh) {
  auto gpu = std::make_shared<GpuScene>();
  if (!device || mesh.vertices.empty() || mesh.indices.empty()) return gpu;
  @autoreleasepool {
    gpu->vertex_buffer = [device
        newBufferWithBytes:mesh.vertices.data()
                    length:mesh.vertices.size() * sizeof(FieldVertex3D)
                   options:MTLResourceStorageModeShared];
    gpu->index_buffer = [device
        newBufferWithBytes:mesh.indices.data()
                    length:mesh.indices.size() * sizeof(uint32_t)
                   options:MTLResourceStorageModeShared];
    if (!gpu->vertex_buffer || !gpu->index_buffer) {
      gpu->vertex_buffer = nil;
      gpu->index_buffer = nil;
      return gpu;
    }
    if (mesh.instances.empty()) {
      gpu->cpu_instances = {FieldInstance3D{}};
    } else {
      gpu->cpu_instances = mesh.instances;
    }
    gpu->materials = mesh.materials;
    gpu->submeshes = mesh.submeshes;
    gpu->total_instanced_triangles = mesh.total_instanced_triangles;
    gpu->textures.reserve(mesh.textures.size());
    for (const auto& img : mesh.textures) {
      gpu->textures.push_back(DecodeTextureWithImageIO(device, img));
    }
    gpu->valid = true;
  }
  return gpu;
}

// Process-wide immutable GPU scene cache keyed by device, canonical file
// identity (path + size + mtime), and FieldLayout alignment bounds. Weak
// references ensure Metal buffers/textures release immediately once no
// MetalFieldRenderer retains the scene; singleflight coalesces concurrent
// multi-camera loads of the same .glb file.
struct GpuSceneCacheKey {
  uintptr_t device_addr{0};
  std::string canonical_path;
  uint64_t file_size_bytes{0};
  int64_t file_mtime_ticks{0};
  int origin_convention{0};
  uint64_t length_bits{0};
  uint64_t width_bits{0};
  uint64_t min_x_bits{0};
  uint64_t min_y_bits{0};
  uint64_t max_x_bits{0};
  uint64_t max_y_bits{0};

  bool operator==(const GpuSceneCacheKey& o) const noexcept = default;
};

struct GpuSceneCacheKeyHash {
  size_t operator()(const GpuSceneCacheKey& k) const noexcept {
    size_t seed = std::hash<std::string>{}(k.canonical_path);
    HashCombineU64(seed, static_cast<uint64_t>(k.device_addr));
    HashCombineU64(seed, k.file_size_bytes);
    HashCombineU64(seed, static_cast<uint64_t>(k.file_mtime_ticks));
    HashCombineU64(seed, static_cast<uint64_t>(k.origin_convention));
    HashCombineU64(seed, k.length_bits);
    HashCombineU64(seed, k.width_bits);
    HashCombineU64(seed, k.min_x_bits);
    HashCombineU64(seed, k.min_y_bits);
    HashCombineU64(seed, k.max_x_bits);
    HashCombineU64(seed, k.max_y_bits);
    return seed;
  }
};

struct SharedGpuSceneCache {
  struct InFlight {
    std::mutex mu;
    std::condition_variable cv;
    bool done{false};
    std::shared_ptr<const GpuScene> scene;
    std::string error;
  };

  std::mutex mu;
  std::unordered_map<GpuSceneCacheKey, std::weak_ptr<const GpuScene>,
                     GpuSceneCacheKeyHash>
      entries;
  std::unordered_map<GpuSceneCacheKey, std::shared_ptr<InFlight>,
                     GpuSceneCacheKeyHash>
      in_flight;
};

SharedGpuSceneCache& GetSharedGpuSceneCache() {
  static auto* cache = new SharedGpuSceneCache();
  return *cache;
}

bool BuildGpuSceneCacheKey(id<MTLDevice> device,
                           const std::filesystem::path& path,
                           const FieldLayout& layout, GpuSceneCacheKey* out,
                           std::string* error) {
  std::error_code ec;
  const auto status = std::filesystem::symlink_status(path, ec);
  if (ec || !std::filesystem::exists(status) ||
      !std::filesystem::is_regular_file(status)) {
    if (error) *error = "glb: file does not exist or is not a regular file";
    return false;
  }
  const uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec || size < kGlbHeaderBytes || size > kMaxGlbFileBytes) {
    if (error) *error = "glb: file size invalid or exceeds 128 MiB cap";
    return false;
  }
  const auto mtime = std::filesystem::last_write_time(path, ec);
  const int64_t mtime_ticks =
      ec ? int64_t{0} : static_cast<int64_t>(mtime.time_since_epoch().count());
  std::filesystem::path canon = std::filesystem::weakly_canonical(path, ec);
  if (ec || canon.empty()) {
    canon = std::filesystem::absolute(path, ec).lexically_normal();
  }

  out->device_addr = reinterpret_cast<uintptr_t>((__bridge const void*)device);
  out->canonical_path = canon.string();
  out->file_size_bytes = static_cast<uint64_t>(size);
  out->file_mtime_ticks = mtime_ticks;
  out->origin_convention = static_cast<int>(layout.origin_convention);
  out->length_bits = DoubleToStableBits(layout.length_m);
  out->width_bits = DoubleToStableBits(layout.width_m);
  out->min_x_bits = DoubleToStableBits(layout.min_x_m());
  out->min_y_bits = DoubleToStableBits(layout.min_y_m());
  out->max_x_bits = DoubleToStableBits(layout.max_x_m());
  out->max_y_bits = DoubleToStableBits(layout.max_y_m());
  return true;
}

}  // namespace

struct MetalFieldRenderer::Impl {
  std::mutex mu_;
  id<MTLDevice> device = nil;
  id<MTLCommandQueue> queue = nil;
  id<MTLRenderPipelineState> opaque_pso = nil;
  id<MTLRenderPipelineState> blend_pso = nil;
  id<MTLRenderPipelineState> warp_pso = nil;
  id<MTLDepthStencilState> opaque_dss = nil;
  id<MTLDepthStencilState> blend_dss = nil;
  id<MTLSamplerState> linear_sampler = nil;
  id<MTLSamplerState> nearest_sampler = nil;
  id<MTLTexture> fallback_white_tex = nil;

  // Cached render targets by output (width, height).
  int target_w = 0;
  int target_h = 0;
  id<MTLTexture> out_color_tex = nil;
  id<MTLTexture> out_depth_tex = nil;
  id<MTLTexture> depth_stencil_tex = nil;
  id<MTLTexture> overscan_color_tex = nil;
  id<MTLTexture> overscan_depth_tex = nil;

  // Cached distortion remap texture & pixel-center unprojected rays keyed by CameraModel.
  bool has_remap = false;
  gpu_apriltags::CameraModel remap_cam{};
  double overscan_fx = 0.0;
  double overscan_fy = 0.0;
  double overscan_cx = 0.0;
  double overscan_cy = 0.0;
  id<MTLTexture> remap_uv_tex = nil;
  std::shared_ptr<const std::vector<std::array<float, 2>>> remap_rays_xy;

  // Scene state & persistent per-renderer frustum-culling scratch buffers.
  struct VisibleDrawBatch {
    size_t submesh_idx{0};
    uint32_t first_instance{0};
    uint32_t instance_count{0};
  };

  FieldLayout layout = MakeDefaultDemoFieldLayout();
  std::string cached_procedural_hash;
  std::string active_glb_path;
  std::shared_ptr<const GpuScene> scene;
  std::vector<uint8_t> scratch_inst_visible;
  std::vector<FieldInstance3D> scratch_visible_instances;
  std::vector<VisibleDrawBatch> scratch_draw_batches;
  id<MTLBuffer> visible_instance_buf = nil;
  size_t visible_instance_cap = 0;
  MetalRenderStats last_stats{};

  bool available = false;

  Impl() {
    @autoreleasepool {
      device = MTLCreateSystemDefaultDevice();
      if (!device) return;
      queue = [device newCommandQueue];
      if (!queue) return;

      NSError* ns_err = nil;
      id<MTLLibrary> lib = [device newLibraryWithSource:kFieldPbrShaderSource
                                                options:nil
                                                  error:&ns_err];
      if (!lib) return;

      id<MTLFunction> vert_fn = [lib newFunctionWithName:@"field_vertex_main"];
      id<MTLFunction> frag_fn = [lib newFunctionWithName:@"field_fragment_main"];
      id<MTLFunction> warp_v =
          [lib newFunctionWithName:@"distortion_warp_vertex"];
      id<MTLFunction> warp_f =
          [lib newFunctionWithName:@"distortion_warp_fragment"];
      if (!vert_fn || !frag_fn || !warp_v || !warp_f) return;

      MTLRenderPipelineDescriptor* pso_desc =
          [[MTLRenderPipelineDescriptor alloc] init];
      pso_desc.vertexFunction = vert_fn;
      pso_desc.fragmentFunction = frag_fn;
      pso_desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
      pso_desc.colorAttachments[1].pixelFormat = MTLPixelFormatR32Float;
      pso_desc.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
      opaque_pso = [device newRenderPipelineStateWithDescriptor:pso_desc
                                                          error:&ns_err];
      if (!opaque_pso) return;

      // Translucent pass (polycarbonate windows): alpha-blended color, preserves opaque depth.
      pso_desc.colorAttachments[0].blendingEnabled = YES;
      pso_desc.colorAttachments[0].rgbBlendOperation = MTLBlendOperationAdd;
      pso_desc.colorAttachments[0].alphaBlendOperation = MTLBlendOperationAdd;
      pso_desc.colorAttachments[0].sourceRGBBlendFactor = MTLBlendFactorSourceAlpha;
      pso_desc.colorAttachments[0].destinationRGBBlendFactor =
          MTLBlendFactorOneMinusSourceAlpha;
      pso_desc.colorAttachments[0].sourceAlphaBlendFactor = MTLBlendFactorOne;
      pso_desc.colorAttachments[0].destinationAlphaBlendFactor =
          MTLBlendFactorOneMinusSourceAlpha;
      pso_desc.colorAttachments[1].writeMask = MTLColorWriteMaskNone;
      blend_pso = [device newRenderPipelineStateWithDescriptor:pso_desc
                                                         error:&ns_err];
      if (!blend_pso) return;

      // Distortion warp post-pass pipeline.
      MTLRenderPipelineDescriptor* warp_desc =
          [[MTLRenderPipelineDescriptor alloc] init];
      warp_desc.vertexFunction = warp_v;
      warp_desc.fragmentFunction = warp_f;
      warp_desc.colorAttachments[0].pixelFormat = MTLPixelFormatBGRA8Unorm;
      warp_desc.colorAttachments[1].pixelFormat = MTLPixelFormatR32Float;
      warp_pso = [device newRenderPipelineStateWithDescriptor:warp_desc
                                                        error:&ns_err];
      if (!warp_pso) return;

      MTLDepthStencilDescriptor* dss_desc =
          [[MTLDepthStencilDescriptor alloc] init];
      dss_desc.depthCompareFunction = MTLCompareFunctionLess;
      dss_desc.depthWriteEnabled = YES;
      opaque_dss = [device newDepthStencilStateWithDescriptor:dss_desc];
      dss_desc.depthWriteEnabled = NO;
      blend_dss = [device newDepthStencilStateWithDescriptor:dss_desc];

      MTLSamplerDescriptor* ls = [[MTLSamplerDescriptor alloc] init];
      ls.minFilter = MTLSamplerMinMagFilterLinear;
      ls.magFilter = MTLSamplerMinMagFilterLinear;
      ls.sAddressMode = MTLSamplerAddressModeRepeat;
      ls.tAddressMode = MTLSamplerAddressModeRepeat;
      linear_sampler = [device newSamplerStateWithDescriptor:ls];

      MTLSamplerDescriptor* ns = [[MTLSamplerDescriptor alloc] init];
      ns.minFilter = MTLSamplerMinMagFilterNearest;
      ns.magFilter = MTLSamplerMinMagFilterNearest;
      ns.sAddressMode = MTLSamplerAddressModeClampToEdge;
      ns.tAddressMode = MTLSamplerAddressModeClampToEdge;
      nearest_sampler = [device newSamplerStateWithDescriptor:ns];

      // 1x1 white fallback texture bound when a material has no baseColorTexture.
      MTLTextureDescriptor* wtd = [MTLTextureDescriptor
          texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm
                                       width:1
                                      height:1
                                   mipmapped:NO];
      wtd.storageMode = MTLStorageModeShared;
      wtd.usage = MTLTextureUsageShaderRead;
      fallback_white_tex = [device newTextureWithDescriptor:wtd];
      const uint8_t white_px[4] = {255u, 255u, 255u, 255u};
      [fallback_white_tex replaceRegion:MTLRegionMake2D(0, 0, 1, 1)
                            mipmapLevel:0
                              withBytes:white_px
                            bytesPerRow:4];

      available = (opaque_dss != nil && blend_dss != nil &&
                   linear_sampler != nil && nearest_sampler != nil &&
                   fallback_white_tex != nil);
    }
  }

  bool EnsureRenderTargetsLocked(int w, int h, bool need_overscan) {
    if (w <= 0 || h <= 0) return false;
    const bool size_changed = (w != target_w || h != target_h || !out_color_tex);
    if (size_changed) {
      target_w = w;
      target_h = h;
      MTLTextureDescriptor* color_desc = [MTLTextureDescriptor
          texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                       width:static_cast<NSUInteger>(w)
                                      height:static_cast<NSUInteger>(h)
                                   mipmapped:NO];
      color_desc.storageMode = MTLStorageModeShared;
      color_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
      out_color_tex = [device newTextureWithDescriptor:color_desc];

      MTLTextureDescriptor* depth_f_desc = [MTLTextureDescriptor
          texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                       width:static_cast<NSUInteger>(w)
                                      height:static_cast<NSUInteger>(h)
                                   mipmapped:NO];
      depth_f_desc.storageMode = MTLStorageModeShared;
      depth_f_desc.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
      out_depth_tex = [device newTextureWithDescriptor:depth_f_desc];

      MTLTextureDescriptor* ds_desc = [MTLTextureDescriptor
          texture2DDescriptorWithPixelFormat:MTLPixelFormatDepth32Float
                                       width:static_cast<NSUInteger>(w)
                                      height:static_cast<NSUInteger>(h)
                                   mipmapped:NO];
      ds_desc.storageMode = MTLStorageModePrivate;
      ds_desc.usage = MTLTextureUsageRenderTarget;
      depth_stencil_tex = [device newTextureWithDescriptor:ds_desc];

      overscan_color_tex = nil;
      overscan_depth_tex = nil;
    }
    if (need_overscan && (!overscan_color_tex || !overscan_depth_tex)) {
      MTLTextureDescriptor* os_c = [MTLTextureDescriptor
          texture2DDescriptorWithPixelFormat:MTLPixelFormatBGRA8Unorm
                                       width:static_cast<NSUInteger>(w)
                                      height:static_cast<NSUInteger>(h)
                                   mipmapped:NO];
      os_c.storageMode = MTLStorageModePrivate;
      os_c.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
      overscan_color_tex = [device newTextureWithDescriptor:os_c];

      MTLTextureDescriptor* os_d = [MTLTextureDescriptor
          texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                       width:static_cast<NSUInteger>(w)
                                      height:static_cast<NSUInteger>(h)
                                   mipmapped:NO];
      os_d.storageMode = MTLStorageModePrivate;
      os_d.usage = MTLTextureUsageRenderTarget | MTLTextureUsageShaderRead;
      overscan_depth_tex = [device newTextureWithDescriptor:os_d];
    }
    return out_color_tex != nil && out_depth_tex != nil &&
           depth_stencil_tex != nil &&
           (!need_overscan ||
            (overscan_color_tex != nil && overscan_depth_tex != nil));
  }

  bool EnsureDistortionRemapLocked(const gpu_apriltags::CameraModel& camera) {
    if (has_remap && SameCameraModel(remap_cam, camera) && remap_uv_tex != nil) {
      return true;
    }
    const int w = camera.width;
    const int h = camera.height;
    double min_xn = std::numeric_limits<double>::infinity();
    double max_xn = -std::numeric_limits<double>::infinity();
    double min_yn = std::numeric_limits<double>::infinity();
    double max_yn = -std::numeric_limits<double>::infinity();

    // Sample image border rays to establish exact overscan pinhole FOV.
    constexpr int kBorderSamples = 32;
    auto update_bounds = [&](double u, double v) {
      const auto ray = camera.unproject(u, v);
      if (!std::isfinite(ray[0]) || !std::isfinite(ray[1])) return;
      const double xn =
          std::clamp(ray[0], -kDistortionMaxTanCoord, kDistortionMaxTanCoord);
      const double yn =
          std::clamp(ray[1], -kDistortionMaxTanCoord, kDistortionMaxTanCoord);
      min_xn = std::min(min_xn, xn);
      max_xn = std::max(max_xn, xn);
      min_yn = std::min(min_yn, yn);
      max_yn = std::max(max_yn, yn);
    };
    for (int i = 0; i <= kBorderSamples; ++i) {
      const double t = static_cast<double>(i) / static_cast<double>(kBorderSamples);
      update_bounds(t * w, 0.5);
      update_bounds(t * w, static_cast<double>(h) - 0.5);
      update_bounds(0.5, t * h);
      update_bounds(static_cast<double>(w) - 0.5, t * h);
    }
    if (!std::isfinite(min_xn) || !(max_xn > min_xn) || !(max_yn > min_yn)) {
      return false;
    }
    min_xn -= kDistortionOverscanMarginTan;
    max_xn += kDistortionOverscanMarginTan;
    min_yn -= kDistortionOverscanMarginTan;
    max_yn += kDistortionOverscanMarginTan;

    overscan_fx =
        (static_cast<double>(w) - 2.0 * kOverscanBorderPadPx) / (max_xn - min_xn);
    overscan_fy =
        (static_cast<double>(h) - 2.0 * kOverscanBorderPadPx) / (max_yn - min_yn);
    overscan_cx = -min_xn * overscan_fx + kOverscanBorderPadPx;
    overscan_cy = -min_yn * overscan_fy + kOverscanBorderPadPx;

    std::vector<float> uv_data(static_cast<size_t>(w) * static_cast<size_t>(h) * 2u);
    auto rays_xy = std::make_shared<std::vector<std::array<float, 2>>>(
        static_cast<size_t>(w) * static_cast<size_t>(h));
    const double inv_w = 1.0 / static_cast<double>(w);
    const double inv_h = 1.0 / static_cast<double>(h);
    for (int py = 0; py < h; ++py) {
      for (int px = 0; px < w; ++px) {
        const auto ray =
            camera.unproject(static_cast<double>(px) + kPixelCenterOffsetPx,
                             static_cast<double>(py) + kPixelCenterOffsetPx);
        const size_t pix_idx =
            static_cast<size_t>(py) * static_cast<size_t>(w) +
            static_cast<size_t>(px);
        const size_t idx = pix_idx * 2u;
        if (std::isfinite(ray[0]) && std::isfinite(ray[1])) {
          uv_data[idx + 0u] =
              static_cast<float>((overscan_fx * ray[0] + overscan_cx) * inv_w);
          uv_data[idx + 1u] =
              static_cast<float>((overscan_fy * ray[1] + overscan_cy) * inv_h);
          (*rays_xy)[pix_idx] = {static_cast<float>(ray[0]),
                                 static_cast<float>(ray[1])};
        } else {
          uv_data[idx + 0u] = -1.0f;
          uv_data[idx + 1u] = -1.0f;
          (*rays_xy)[pix_idx] = {std::numeric_limits<float>::quiet_NaN(),
                                 std::numeric_limits<float>::quiet_NaN()};
        }
      }
    }

    MTLTextureDescriptor* td = [MTLTextureDescriptor
        texture2DDescriptorWithPixelFormat:MTLPixelFormatRG32Float
                                     width:static_cast<NSUInteger>(w)
                                    height:static_cast<NSUInteger>(h)
                                 mipmapped:NO];
    td.storageMode = MTLStorageModeShared;
    td.usage = MTLTextureUsageShaderRead;
    remap_uv_tex = [device newTextureWithDescriptor:td];
    if (!remap_uv_tex) return false;
    [remap_uv_tex replaceRegion:MTLRegionMake2D(0, 0, static_cast<NSUInteger>(w),
                                                static_cast<NSUInteger>(h))
                    mipmapLevel:0
                      withBytes:uv_data.data()
                    bytesPerRow:static_cast<NSUInteger>(w) * 2u * sizeof(float)];
    remap_rays_xy = std::move(rays_xy);
    remap_cam = camera;
    has_remap = true;
    return true;
  }

  bool EnsureVisibleInstanceBufferLocked(size_t needed_count) {
    if (needed_count == 0u) return true;
    if (visible_instance_buf != nil && needed_count <= visible_instance_cap) {
      return true;
    }
    const size_t next_cap = std::max(
        needed_count, std::max(kMinVisibleInstanceBufCap, visible_instance_cap * 2u));
    id<MTLBuffer> next_buf = [device
        newBufferWithLength:next_cap * sizeof(FieldInstance3D)
                    options:MTLResourceStorageModeShared];
    if (!next_buf) return false;
    visible_instance_buf = next_buf;
    visible_instance_cap = next_cap;
    return true;
  }

  void EnsureProceduralSceneLocked(const FieldLayout& req_layout) {
    if (!active_glb_path.empty() && scene && scene->valid) return;
    const std::string hash = req_layout.layout_sha256();
    if (scene && scene->valid && cached_procedural_hash == hash) return;
    const FieldSceneMesh mesh = BuildProceduralFieldSceneMesh(req_layout);
    scene = UploadSceneToMetal(device, mesh);
    cached_procedural_hash = hash;
  }
};

bool IsMetalFieldRendererAvailable() noexcept {
  static const bool kAvailable = []() {
    @autoreleasepool {
      id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
      return dev != nil;
    }
  }();
  return kAvailable;
}

MetalFieldRenderer::MetalFieldRenderer() : impl_(std::make_unique<Impl>()) {}

MetalFieldRenderer::~MetalFieldRenderer() = default;

bool MetalFieldRenderer::IsAvailable() const noexcept {
  return impl_ && impl_->available;
}

void MetalFieldRenderer::SetFieldLayout(const FieldLayout& layout) {
  std::lock_guard lock(impl_->mu_);
  impl_->layout = layout;
  if (impl_->active_glb_path.empty()) {
    impl_->cached_procedural_hash.clear();
  }
}

bool MetalFieldRenderer::LoadGlbFile(const std::filesystem::path& path,
                                     std::string* error) {
  if (!IsAvailable()) {
    if (error) *error = "Metal 3D field renderer is unavailable";
    return false;
  }
  // Snapshot layout & device under brief lock; never hold `impl_->mu_` across
  // disk stat/read, GLB parsing, texture decode, or shared-cache coordination.
  FieldLayout layout_snap;
  id<MTLDevice> dev = nil;
  {
    std::lock_guard lock(impl_->mu_);
    layout_snap = impl_->layout;
    dev = impl_->device;
  }

  GpuSceneCacheKey cache_key;
  if (!BuildGpuSceneCacheKey(dev, path, layout_snap, &cache_key, error)) {
    return false;
  }

  SharedGpuSceneCache& cache = GetSharedGpuSceneCache();
  std::shared_ptr<const GpuScene> loaded_scene;
  bool cache_hit = false;

  std::shared_ptr<SharedGpuSceneCache::InFlight> leader_flight;
  std::shared_ptr<SharedGpuSceneCache::InFlight> wait_flight;
  {
    std::lock_guard cache_lock(cache.mu);
    if (const auto it = cache.entries.find(cache_key);
        it != cache.entries.end()) {
      if (auto existing = it->second.lock(); existing && existing->valid) {
        loaded_scene = std::move(existing);
        cache_hit = true;
      }
    }
    if (!loaded_scene) {
      if (const auto fit = cache.in_flight.find(cache_key);
          fit != cache.in_flight.end()) {
        wait_flight = fit->second;
      } else {
        leader_flight = std::make_shared<SharedGpuSceneCache::InFlight>();
        cache.in_flight.emplace(cache_key, leader_flight);
      }
    }
  }

  if (wait_flight) {
    std::unique_lock fl_lock(wait_flight->mu);
    wait_flight->cv.wait(fl_lock, [&]() { return wait_flight->done; });
    if (!wait_flight->scene || !wait_flight->scene->valid) {
      if (error) {
        *error = wait_flight->error.empty()
                     ? "Metal failed to load shared .glb scene"
                     : wait_flight->error;
      }
      return false;
    }
    loaded_scene = wait_flight->scene;
    cache_hit = true;
  } else if (leader_flight) {
    std::string local_err;
    GlbLoadOptions opts;
    opts.align_layout = &layout_snap;
    opts.align_to_field_bounds = true;
    FieldSceneMesh parsed;
    if (LoadGlbFromFile(path, opts, &parsed, &local_err)) {
      auto uploaded = UploadSceneToMetal(dev, parsed);
      if (uploaded && uploaded->valid) {
        loaded_scene = std::move(uploaded);
      } else {
        local_err = "Metal failed to upload parsed .glb geometry buffers";
      }
    }

    {
      std::lock_guard cache_lock(cache.mu);
      for (auto it = cache.entries.begin(); it != cache.entries.end();) {
        if (it->second.expired()) {
          it = cache.entries.erase(it);
        } else {
          ++it;
        }
      }
      if (loaded_scene && loaded_scene->valid) {
        cache.entries[cache_key] = loaded_scene;
      }
      cache.in_flight.erase(cache_key);
    }
    {
      std::lock_guard fl_lock(leader_flight->mu);
      leader_flight->scene = loaded_scene;
      leader_flight->error = local_err;
      leader_flight->done = true;
    }
    leader_flight->cv.notify_all();

    if (!loaded_scene || !loaded_scene->valid) {
      if (error) *error = local_err;
      return false;
    }
  }

  std::lock_guard lock(impl_->mu_);
  impl_->scene = std::move(loaded_scene);
  impl_->active_glb_path = path.string();
  impl_->cached_procedural_hash.clear();
  impl_->last_stats.last_load_cache_hit = cache_hit;
  return true;
}

void MetalFieldRenderer::ClearGlbFile() {
  std::lock_guard lock(impl_->mu_);
  impl_->active_glb_path.clear();
  impl_->scene.reset();
  impl_->cached_procedural_hash.clear();
  impl_->last_stats.last_load_cache_hit = false;
}

std::string MetalFieldRenderer::ActiveGlbPath() const {
  std::lock_guard lock(impl_->mu_);
  return impl_->active_glb_path;
}

MetalRenderStats MetalFieldRenderer::LastRenderStats() const {
  std::lock_guard lock(impl_->mu_);
  return impl_->last_stats;
}

std::vector<RenderedTagGroundTruth> MetalFieldRenderer::RenderFrame(
    const FieldLayout& layout, const gpu_apriltags::CameraModel& camera,
    const CameraExtrinsics& extrinsics,
    const gpu_apriltags::SE3& T_field_robot,
    const SyntheticRenderOptions& opts, std::vector<uint8_t>& bgra_out,
    std::vector<float>* depth_m_out) {
  std::vector<RenderedTagGroundTruth> visible;
  if (camera.width <= 0 || camera.height <= 0 || !IsAvailable()) {
    return visible;
  }

  const int W = camera.width;
  const int H = camera.height;
  const size_t pixel_count = static_cast<size_t>(W) * static_cast<size_t>(H);
  bgra_out.resize(pixel_count * kBgraBytesPerPixel);

  const auto T_field_cam = T_field_robot.compose(extrinsics.ToRobotFromCamera());
  const auto T_cam_field = T_field_cam.inverse();

  std::vector<float> depth_buf;
  std::shared_ptr<const std::vector<std::array<float, 2>>> cached_rays_xy;
  {
    std::lock_guard lock(impl_->mu_);
    @autoreleasepool {
      impl_->EnsureProceduralSceneLocked(layout);
      const std::shared_ptr<const GpuScene> scene = impl_->scene;
      const bool distorted =
          (camera.distortion_model != gpu_apriltags::DistortionModel::None);
      const bool use_warp =
          distorted && impl_->EnsureDistortionRemapLocked(camera);
      if (!impl_->EnsureRenderTargetsLocked(W, H, use_warp) || !scene ||
          !scene->valid) {
        return visible;
      }
      if (use_warp) {
        cached_rays_xy = impl_->remap_rays_xy;
      }

      FrameUniforms fu{};
      fu.view_matrix = BuildViewMatrix(T_cam_field);
      if (use_warp) {
        fu.proj_matrix = BuildProjectionMatrix(
            impl_->overscan_fx, impl_->overscan_fy, impl_->overscan_cx,
            impl_->overscan_cy, W, H, kNearClipM, kFarClipM);
      } else {
        fu.proj_matrix = BuildProjectionMatrix(
            camera.fx, camera.fy, camera.cx, camera.cy, W, H, kNearClipM,
            kFarClipM);
      }
      fu.camera_pos_m = simd_make_float4(
          static_cast<float>(T_field_cam.t[0]),
          static_cast<float>(T_field_cam.t[1]),
          static_cast<float>(T_field_cam.t[2]), 1.0f);
      const double min_x = layout.min_x_m();
      const double max_x = layout.max_x_m();
      const double min_y = layout.min_y_m();
      const double max_y = layout.max_y_m();
      const double field_l = (max_x > min_x) ? (max_x - min_x) : kDefaultFieldLengthM;
      fu.field_bounds_m = simd_make_float4(
          static_cast<float>(min_x), static_cast<float>(max_x),
          static_cast<float>(min_y), static_cast<float>(max_y));
      fu.field_flags = simd_make_float4(
          (layout.origin_convention == FieldOriginConvention::kFieldCenter2027)
              ? 1.0f
              : 0.0f,
          static_cast<float>(
              std::min(kMaxZoneLineM, kZoneLineLengthFraction * field_l)),
          0.0f, 0.0f);

      // Per-instance camera frustum culling against world bounding spheres
      // (automatically covers overscan FOV when lens distortion warp is active).
      const simd_float4x4 view_proj = simd_mul(fu.proj_matrix, fu.view_matrix);
      const auto frustum_planes = ExtractFrustumPlanes(view_proj);

      const size_t total_inst_count = scene->cpu_instances.size();
      impl_->scratch_inst_visible.resize(total_inst_count);
      uint64_t visible_unique_instances = 0;
      for (size_t i = 0; i < total_inst_count; ++i) {
        const bool vis =
            SphereIntersectsFrustum(frustum_planes, scene->cpu_instances[i]);
        impl_->scratch_inst_visible[i] = vis ? 1u : 0u;
        if (vis) ++visible_unique_instances;
      }

      impl_->scratch_visible_instances.clear();
      impl_->scratch_draw_batches.clear();
      uint64_t visible_instanced_tris = 0;
      for (size_t si = 0; si < scene->submeshes.size(); ++si) {
        const auto& sm = scene->submeshes[si];
        if (sm.index_count == 0u || sm.material_index >= scene->materials.size()) {
          continue;
        }
        const size_t inst_start = sm.first_instance;
        const size_t inst_end =
            std::min(total_inst_count,
                     inst_start + static_cast<size_t>(
                                      std::max<uint32_t>(1u, sm.instance_count)));
        if (inst_start >= inst_end) continue;
        const uint32_t out_first =
            static_cast<uint32_t>(impl_->scratch_visible_instances.size());
        for (size_t ii = inst_start; ii < inst_end; ++ii) {
          if (impl_->scratch_inst_visible[ii] != 0u) {
            impl_->scratch_visible_instances.push_back(scene->cpu_instances[ii]);
          }
        }
        const uint32_t out_cnt =
            static_cast<uint32_t>(impl_->scratch_visible_instances.size()) -
            out_first;
        if (out_cnt > 0u) {
          impl_->scratch_draw_batches.push_back(Impl::VisibleDrawBatch{
              .submesh_idx = si,
              .first_instance = out_first,
              .instance_count = out_cnt,
          });
          visible_instanced_tris +=
              static_cast<uint64_t>(sm.index_count / 3u) * out_cnt;
        }
      }

      if (!impl_->EnsureVisibleInstanceBufferLocked(
              impl_->scratch_visible_instances.size())) {
        return visible;
      }
      if (!impl_->scratch_visible_instances.empty()) {
        std::memcpy([impl_->visible_instance_buf contents],
                    impl_->scratch_visible_instances.data(),
                    impl_->scratch_visible_instances.size() *
                        sizeof(FieldInstance3D));
      }

      impl_->last_stats.total_instances = total_inst_count;
      impl_->last_stats.visible_instances = visible_unique_instances;
      impl_->last_stats.total_submeshes = scene->submeshes.size();
      impl_->last_stats.visible_submeshes = impl_->scratch_draw_batches.size();
      impl_->last_stats.total_instanced_triangles =
          scene->total_instanced_triangles;
      impl_->last_stats.visible_instanced_triangles = visible_instanced_tris;

      id<MTLCommandBuffer> cmd = [impl_->queue commandBuffer];
      if (!cmd) return visible;

      // Pass 1: Render 3D PBR field geometry into color + exact optical Z depth.
      MTLRenderPassDescriptor* rpd = [MTLRenderPassDescriptor renderPassDescriptor];
      rpd.colorAttachments[0].texture =
          use_warp ? impl_->overscan_color_tex : impl_->out_color_tex;
      rpd.colorAttachments[0].loadAction = MTLLoadActionClear;
      rpd.colorAttachments[0].storeAction = MTLStoreActionStore;
      rpd.colorAttachments[0].clearColor =
          MTLClearColorMake(kArenaClearR, kArenaClearG, kArenaClearB, 1.0);

      rpd.colorAttachments[1].texture =
          use_warp ? impl_->overscan_depth_tex : impl_->out_depth_tex;
      rpd.colorAttachments[1].loadAction = MTLLoadActionClear;
      rpd.colorAttachments[1].storeAction = MTLStoreActionStore;
      rpd.colorAttachments[1].clearColor =
          MTLClearColorMake(kMetalFieldFarDepthM, 0.0, 0.0, 0.0);

      rpd.depthAttachment.texture = impl_->depth_stencil_tex;
      rpd.depthAttachment.loadAction = MTLLoadActionClear;
      rpd.depthAttachment.storeAction = MTLStoreActionDontCare;
      rpd.depthAttachment.clearDepth = 1.0;

      id<MTLRenderCommandEncoder> enc =
          [cmd renderCommandEncoderWithDescriptor:rpd];
      if (!impl_->scratch_draw_batches.empty()) {
        [enc setCullMode:MTLCullModeNone];
        [enc setVertexBuffer:scene->vertex_buffer offset:0 atIndex:0];
        [enc setVertexBytes:&fu length:sizeof(fu) atIndex:1];
        [enc setVertexBuffer:impl_->visible_instance_buf offset:0 atIndex:3];
        [enc setFragmentBytes:&fu length:sizeof(fu) atIndex:1];
        [enc setFragmentSamplerState:impl_->linear_sampler atIndex:0];

        bool current_blend = false;
        [enc setRenderPipelineState:impl_->opaque_pso];
        [enc setDepthStencilState:impl_->opaque_dss];

        for (const auto& batch : impl_->scratch_draw_batches) {
          const auto& sm = scene->submeshes[batch.submesh_idx];
          const auto& mat = scene->materials[sm.material_index];
          if (mat.alpha_blend != current_blend) {
            current_blend = mat.alpha_blend;
            [enc setRenderPipelineState:current_blend ? impl_->blend_pso
                                                      : impl_->opaque_pso];
            [enc setDepthStencilState:current_blend ? impl_->blend_dss
                                                    : impl_->opaque_dss];
          }
          id<MTLTexture> tex = impl_->fallback_white_tex;
          bool has_tex = false;
          if (mat.base_color_texture_index >= 0 &&
              static_cast<size_t>(mat.base_color_texture_index) <
                  scene->textures.size() &&
              scene->textures[static_cast<size_t>(
                  mat.base_color_texture_index)] != nil) {
            tex = scene->textures[static_cast<size_t>(
                mat.base_color_texture_index)];
            has_tex = true;
          }
          MaterialUniforms mu_data{};
          mu_data.base_color =
              simd_make_float4(mat.base_color[0], mat.base_color[1],
                               mat.base_color[2], mat.base_color[3]);
          mu_data.emissive_pad = simd_make_float4(
              mat.emissive[0], mat.emissive[1], mat.emissive[2], 0.0f);
          mu_data.pbr_params = simd_make_float4(
              mat.metallic, mat.roughness, has_tex ? 1.0f : 0.0f,
              static_cast<float>(mat.procedural_kind));
          [enc setFragmentBytes:&mu_data length:sizeof(mu_data) atIndex:2];
          [enc setFragmentTexture:tex atIndex:0];
          [enc drawIndexedPrimitives:MTLPrimitiveTypeTriangle
                          indexCount:sm.index_count
                           indexType:MTLIndexTypeUInt32
                         indexBuffer:scene->index_buffer
                   indexBufferOffset:static_cast<NSUInteger>(sm.first_index) *
                                     sizeof(uint32_t)
                       instanceCount:static_cast<NSUInteger>(batch.instance_count)
                          baseVertex:0
                        baseInstance:static_cast<NSUInteger>(
                                         batch.first_instance)];
        }
      }
      [enc endEncoding];

      // Pass 2 (optional): Warp overscan render into exact CameraModel distortion.
      if (use_warp) {
        MTLRenderPassDescriptor* wpd =
            [MTLRenderPassDescriptor renderPassDescriptor];
        wpd.colorAttachments[0].texture = impl_->out_color_tex;
        wpd.colorAttachments[0].loadAction = MTLLoadActionDontCare;
        wpd.colorAttachments[0].storeAction = MTLStoreActionStore;
        wpd.colorAttachments[1].texture = impl_->out_depth_tex;
        wpd.colorAttachments[1].loadAction = MTLLoadActionDontCare;
        wpd.colorAttachments[1].storeAction = MTLStoreActionStore;

        id<MTLRenderCommandEncoder> wenc =
            [cmd renderCommandEncoderWithDescriptor:wpd];
        [wenc setRenderPipelineState:impl_->warp_pso];
        [wenc setFragmentTexture:impl_->overscan_color_tex atIndex:0];
        [wenc setFragmentTexture:impl_->overscan_depth_tex atIndex:1];
        [wenc setFragmentTexture:impl_->remap_uv_tex atIndex:2];
        [wenc setFragmentSamplerState:impl_->linear_sampler atIndex:0];
        [wenc setFragmentSamplerState:impl_->nearest_sampler atIndex:1];
        [wenc drawPrimitives:MTLPrimitiveTypeTriangle vertexStart:0 vertexCount:3];
        [wenc endEncoding];
      }

      [cmd commit];
      [cmd waitUntilCompleted];

      // Zero-blit unified-memory readback of color (BGRA8) and linear optical Z (m).
      [impl_->out_color_tex
             getBytes:bgra_out.data()
          bytesPerRow:static_cast<NSUInteger>(W) * kBgraBytesPerPixel
           fromRegion:MTLRegionMake2D(0, 0, static_cast<NSUInteger>(W),
                                      static_cast<NSUInteger>(H))
          mipmapLevel:0];

      depth_buf.resize(pixel_count);
      [impl_->out_depth_tex
             getBytes:depth_buf.data()
          bytesPerRow:static_cast<NSUInteger>(W) * sizeof(float)
           fromRegion:MTLRegionMake2D(0, 0, static_cast<NSUInteger>(W),
                                      static_cast<NSUInteger>(H))
          mipmapLevel:0];
    }
  }

  // Pass 3 (CPU, off-lock): Composite crisp, sub-pixel exact AprilTags with
  // depth-buffer occlusion against the rendered 3D field geometry!
  const auto& family_spec = gpu_apriltags::get_builtin_family(opts.family);
  const int tw = static_cast<int>(family_spec.total_width);
  const int wb = static_cast<int>(family_spec.width_at_border);
  const double outer_scale = static_cast<double>(tw) / static_cast<double>(wb);

  struct Candidate {
    const FieldTag* tag;
    gpu_apriltags::SE3 T_cam_at;
    double range_m;
    std::array<std::array<double, 2>, 4> corners_px;
  };
  std::vector<Candidate> candidates;

  for (const auto& tag : layout.tags) {
    if (opts.visible_tag_mask.has_value()) {
      if (tag.id < 1 || tag.id > kMaxVisibilityMaskTagId ||
          ((*opts.visible_tag_mask >> static_cast<unsigned>(tag.id - 1)) &
           1ULL) == 0ULL) {
        continue;
      }
    }
    const auto T_cam_at = T_cam_field.compose(tag.T_field_tag_at);
    const double z = T_cam_at.t[2];
    const double range = gpu_apriltags::vec3_norm(T_cam_at.t);
    if (z <= opts.min_range_m || range < opts.min_range_m ||
        range > opts.max_range_m) {
      continue;
    }
    const gpu_apriltags::Vec3 tag_z_in_cam = {T_cam_at.R[2], T_cam_at.R[5],
                                              T_cam_at.R[8]};
    const gpu_apriltags::Vec3 ray_dir =
        gpu_apriltags::vec3_scale(T_cam_at.t, 1.0 / range);
    const double facing = gpu_apriltags::vec3_dot(tag_z_in_cam, ray_dir);
    if (facing < opts.min_facing_cos) continue;

    const auto obj_corners = gpu_apriltags::tag_object_corners(tag.tag_size_m);
    std::array<std::array<double, 2>, 4> img_corners{};
    bool all_in = true;
    for (int i = 0; i < 4; ++i) {
      const auto p_cam = T_cam_at.transform_point(obj_corners[i]);
      if (p_cam[2] <= kTagMinCornerDepthM) {
        all_in = false;
        break;
      }
      const auto proj = camera.project(p_cam);
      if (!proj.valid || proj.u < kTagImageMarginPx ||
          proj.u >= static_cast<double>(W) - kTagImageMarginPx ||
          proj.v < kTagImageMarginPx ||
          proj.v >= static_cast<double>(H) - kTagImageMarginPx) {
        all_in = false;
        break;
      }
      img_corners[i] = {proj.u, proj.v};
    }
    if (!all_in) continue;

    double min_edge = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i) {
      const int j = (i + 1) % 4;
      const double dx = img_corners[j][0] - img_corners[i][0];
      const double dy = img_corners[j][1] - img_corners[i][1];
      min_edge = std::min(min_edge, std::hypot(dx, dy));
    }
    if (min_edge < opts.min_tag_edge_px) continue;

    candidates.push_back(Candidate{&tag, T_cam_at, range, img_corners});
  }

  std::sort(candidates.begin(), candidates.end(),
            [](const Candidate& a, const Candidate& b) {
              return a.range_m > b.range_m;
            });

  constexpr std::array<double, 2> kSub = {-0.25, 0.25};
  for (const auto& c : candidates) {
    const double half_border = 0.5 * c.tag->tag_size_m;
    const double half_outer = half_border * outer_scale * kTagQuietZoneScale;
    const std::array<gpu_apriltags::Vec3, 4> outer_pts = {{
        {-half_outer, half_outer, 0.0},
        {half_outer, half_outer, 0.0},
        {half_outer, -half_outer, 0.0},
        {-half_outer, -half_outer, 0.0},
    }};
    double umin = static_cast<double>(W);
    double umax = 0.0;
    double vmin = static_cast<double>(H);
    double vmax = 0.0;
    for (const auto& op : outer_pts) {
      const auto pc = c.T_cam_at.transform_point(op);
      if (pc[2] > kTagMinOuterDepthM) {
        const auto pr = camera.project(pc);
        if (pr.valid) {
          umin = std::min(umin, pr.u);
          umax = std::max(umax, pr.u);
          vmin = std::min(vmin, pr.v);
          vmax = std::max(vmax, pr.v);
        }
      }
    }
    const int x0 = std::max(0, static_cast<int>(std::floor(umin)) - kTagBboxPadPx);
    const int x1 =
        std::min(W - 1, static_cast<int>(std::ceil(umax)) + kTagBboxPadPx);
    const int y0 = std::max(0, static_cast<int>(std::floor(vmin)) - kTagBboxPadPx);
    const int y1 =
        std::min(H - 1, static_cast<int>(std::ceil(vmax)) + kTagBboxPadPx);

    const auto T_at_cam = c.T_cam_at.inverse();
    const auto grid = BuildAprilTagGrid(family_spec, c.tag->id);
    const double cell_m = c.tag->tag_size_m / static_cast<double>(wb);
    const double half_total_m = 0.5 * static_cast<double>(tw) * cell_m;

    uint32_t total_inner_hits = 0;
    uint32_t visible_inner_hits = 0;

    const bool have_cached_rays =
        (cached_rays_xy != nullptr && cached_rays_xy->size() == pixel_count &&
         W >= 2 && H >= 2);
    const std::array<float, 2>* rays_ptr =
        have_cached_rays ? cached_rays_xy->data() : nullptr;

    for (int py = y0; py <= y1; ++py) {
      uint8_t* bgra_row =
          bgra_out.data() + static_cast<size_t>(py) * W * kBgraBytesPerPixel;
      float* z_row = depth_buf.data() + static_cast<size_t>(py) * W;
      const int py_prev = std::max(0, py - 1);
      const int py_next = std::min(H - 1, py + 1);
      const double inv_dy_span = 1.0 / static_cast<double>(py_next - py_prev);
      for (int px = x0; px <= x1; ++px) {
        const double scene_z = static_cast<double>(z_row[px]);
        double accum = 0.0;
        int visible_hits = 0;
        double min_hit_s = std::numeric_limits<double>::infinity();

        // Fast O(1) local Jacobian unprojection from cached distortion ray map
        // (~1e-5 px accuracy over +/-0.25 px supersamples vs 30-iter Newton).
        bool use_local_ray = false;
        double r0_x = 0.0;
        double r0_y = 0.0;
        double drx_du = 0.0;
        double dry_du = 0.0;
        double drx_dv = 0.0;
        double dry_dv = 0.0;
        if (rays_ptr != nullptr) {
          const int px_prev = std::max(0, px - 1);
          const int px_next = std::min(W - 1, px + 1);
          const double inv_dx_span =
              1.0 / static_cast<double>(px_next - px_prev);
          const auto& rc = rays_ptr[static_cast<size_t>(py) * W + px];
          const auto& rl = rays_ptr[static_cast<size_t>(py) * W + px_prev];
          const auto& rr = rays_ptr[static_cast<size_t>(py) * W + px_next];
          const auto& ru = rays_ptr[static_cast<size_t>(py_prev) * W + px];
          const auto& rd = rays_ptr[static_cast<size_t>(py_next) * W + px];
          if (std::isfinite(rc[0]) && std::isfinite(rc[1]) &&
              std::isfinite(rl[0]) && std::isfinite(rl[1]) &&
              std::isfinite(rr[0]) && std::isfinite(rr[1]) &&
              std::isfinite(ru[0]) && std::isfinite(ru[1]) &&
              std::isfinite(rd[0]) && std::isfinite(rd[1])) {
            r0_x = rc[0];
            r0_y = rc[1];
            drx_du = (static_cast<double>(rr[0]) - rl[0]) * inv_dx_span;
            dry_du = (static_cast<double>(rr[1]) - rl[1]) * inv_dx_span;
            drx_dv = (static_cast<double>(rd[0]) - ru[0]) * inv_dy_span;
            dry_dv = (static_cast<double>(rd[1]) - ru[1]) * inv_dy_span;
            use_local_ray = true;
          }
        }

        for (double dy : kSub) {
          for (double dx : kSub) {
            const gpu_apriltags::Vec3 ray =
                use_local_ray
                    ? gpu_apriltags::Vec3{r0_x + dx * drx_du + dy * drx_dv,
                                          r0_y + dx * dry_du + dy * dry_dv, 1.0}
                    : camera.unproject(
                          static_cast<double>(px) + kPixelCenterOffsetPx + dx,
                          static_cast<double>(py) + kPixelCenterOffsetPx + dy);
            const gpu_apriltags::Vec3 D_tag =
                gpu_apriltags::mat3_vec(T_at_cam.R, ray);
            if (std::abs(D_tag[2]) < kTagRayPlaneEps) continue;
            const double s = -T_at_cam.t[2] / D_tag[2];
            if (s <= 0.0) continue;
            const double tx = T_at_cam.t[0] + s * D_tag[0];
            const double ty = T_at_cam.t[1] + s * D_tag[1];
            if (std::abs(tx) <= half_outer && std::abs(ty) <= half_outer) {
              const bool inner =
                  (std::abs(tx) < half_total_m && std::abs(ty) < half_total_m);
              if (inner) ++total_inner_hits;
              // Depth-buffer occlusion check with small forward bias (~3 mm).
              if (s > scene_z + kTagDepthBiasM) continue;
              ++visible_hits;
              if (inner) ++visible_inner_hits;
              min_hit_s = std::min(min_hit_s, s);
              if (inner) {
                const int gx = std::clamp(
                    static_cast<int>(std::floor((tx + half_total_m) / cell_m)),
                    0, tw - 1);
                const int gy = std::clamp(
                    static_cast<int>(std::floor((ty + half_total_m) / cell_m)),
                    0, tw - 1);
                const uint8_t bit = grid[static_cast<size_t>(gy * tw + gx)];
                accum += bit ? static_cast<double>(opts.white_level)
                             : static_cast<double>(opts.black_level);
              } else {
                accum += static_cast<double>(opts.white_level);
              }
            }
          }
        }
        if (visible_hits > 0) {
          uint8_t* dst = bgra_row + static_cast<size_t>(px) * kBgraBytesPerPixel;
          const double miss_w = static_cast<double>(4 - visible_hits);
          for (size_t ch = 0; ch < 3u; ++ch) {
            const double val =
                (accum + miss_w * static_cast<double>(dst[ch])) *
                kTagSupersampleWeight;
            dst[ch] = static_cast<uint8_t>(
                std::clamp(std::lround(val), kColorByteMin, kColorByteMax));
          }
          dst[3] = kOpaqueAlphaByte;
          if (std::isfinite(min_hit_s) && min_hit_s < scene_z) {
            z_row[px] = static_cast<float>(min_hit_s);
          }
        }
      }
    }

    if (total_inner_hits > 0 && visible_inner_hits * 2u >= total_inner_hits) {
      visible.push_back(
          RenderedTagGroundTruth{c.tag->id, c.corners_px, c.range_m});
    }
  }

  if (opts.noise_sigma > 0.0 && std::isfinite(opts.noise_sigma)) {
    std::mt19937_64 rng(opts.rng_seed);
    std::normal_distribution<double> dist(0.0, opts.noise_sigma);
    for (size_t i = 0; i < pixel_count; ++i) {
      const double n = dist(rng);
      uint8_t* px = bgra_out.data() + i * kBgraBytesPerPixel;
      for (size_t ch = 0; ch < 3u; ++ch) {
        px[ch] = static_cast<uint8_t>(std::clamp(
            std::lround(static_cast<double>(px[ch]) + n), kColorByteMin,
            kColorByteMax));
      }
    }
  }

  if (depth_m_out) {
    *depth_m_out = std::move(depth_buf);
  }
  return visible;
}

}  // namespace vision
