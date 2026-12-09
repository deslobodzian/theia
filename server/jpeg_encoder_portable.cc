#include "server/jpeg_encoder.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <numbers>

namespace vision::server {
namespace {

// ITU-T T.81 / ISO 10918-1 baseline JPEG block geometry, markers, and limits.
constexpr int kDctBlockDim = 8;
constexpr int kDctBlockSize = kDctBlockDim * kDctBlockDim;
constexpr uint32_t kMaxJpegDimensionPx = 65535u;  // SOF0 16-bit dimension limit
constexpr int kJpegMidpointQuality = 50;
constexpr int kMinQuantValue = 1;
constexpr int kMaxQuantValue = 255;
constexpr float kDctLevelShiftCenter = 128.0f;
constexpr size_t kReserveCompressionDivisor = 6;
constexpr size_t kReserveHeaderOverheadBytes = 512;

constexpr uint8_t kJpegMarkerPrefix = 0xFFu;
constexpr uint8_t kJpegByteStuffZero = 0x00u;
constexpr uint8_t kJpegMarkerSoi = 0xD8u;
constexpr uint8_t kJpegMarkerDqt = 0xDBu;
constexpr uint8_t kJpegMarkerSof0 = 0xC0u;
constexpr uint8_t kJpegMarkerDht = 0xC4u;
constexpr uint8_t kJpegMarkerSos = 0xDAu;
constexpr uint8_t kJpegMarkerEoi = 0xD9u;
constexpr uint8_t kJpegPrecisionBits = 8u;
constexpr uint8_t kJpegGrayComponents = 1u;
constexpr uint8_t kJpegSampling1x1 = 0x11u;
constexpr uint8_t kJpegDhtDcClassTable0 = 0x00u;
constexpr uint8_t kJpegDhtAcClassTable0 = 0x10u;
constexpr uint8_t kJpegSymEob = 0x00u;
constexpr uint8_t kJpegSymZrl = 0xF0u;  // 16 consecutive zero AC coefficients
constexpr int kJpegZrlRunLength = 16;
constexpr uint8_t kJpegSosSpectralEnd = 63u;

// Standard JPEG Annex K luminance quantization table (50% quality baseline).
constexpr uint8_t kStdLumaQuant[kDctBlockSize] = {
    16, 11, 10, 16,  24,  40,  51,  61,
    12, 12, 14, 19,  26,  58,  60,  55,
    14, 13, 16, 24,  40,  57,  69,  56,
    14, 17, 22, 29,  51,  87,  80,  62,
    18, 22, 37, 56,  68, 109, 103,  77,
    24, 35, 55, 64,  81, 104, 113,  92,
    49, 64, 78, 87, 103, 121, 120, 101,
    72, 92, 95, 98, 112, 100, 103,  99,
};

constexpr uint8_t kZigZag[64] = {
     0,  1,  8, 16,  9,  2,  3, 10,
    17, 24, 32, 25, 18, 11,  4,  5,
    12, 19, 26, 33, 40, 48, 41, 34,
    27, 20, 13,  6,  7, 14, 21, 28,
    35, 42, 49, 56, 57, 50, 43, 36,
    29, 22, 15, 23, 30, 37, 44, 51,
    58, 59, 52, 45, 38, 31, 39, 46,
    53, 60, 61, 54, 47, 55, 62, 63,
};

// Standard JPEG Annex K DC luminance Huffman table.
constexpr uint8_t kDcBits[16] = {
    0, 1, 5, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0};
constexpr uint8_t kDcVals[12] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};

// Standard JPEG Annex K AC luminance Huffman table.
constexpr uint8_t kAcBits[16] = {
    0, 2, 1, 3, 3, 2, 4, 3, 5, 5, 4, 4, 0, 0, 1, 0x7d};
constexpr uint8_t kAcVals[162] = {
    0x01, 0x02, 0x03, 0x00, 0x04, 0x11, 0x05, 0x12,
    0x21, 0x31, 0x41, 0x06, 0x13, 0x51, 0x61, 0x07,
    0x22, 0x71, 0x14, 0x32, 0x81, 0x91, 0xa1, 0x08,
    0x23, 0x42, 0xb1, 0xc1, 0x15, 0x52, 0xd1, 0xf0,
    0x24, 0x33, 0x62, 0x72, 0x82, 0x09, 0x0a, 0x16,
    0x17, 0x18, 0x19, 0x1a, 0x25, 0x26, 0x27, 0x28,
    0x29, 0x2a, 0x34, 0x35, 0x36, 0x37, 0x38, 0x39,
    0x3a, 0x43, 0x44, 0x45, 0x46, 0x47, 0x48, 0x49,
    0x4a, 0x53, 0x54, 0x55, 0x56, 0x57, 0x58, 0x59,
    0x5a, 0x63, 0x64, 0x65, 0x66, 0x67, 0x68, 0x69,
    0x6a, 0x73, 0x74, 0x75, 0x76, 0x77, 0x78, 0x79,
    0x7a, 0x83, 0x84, 0x85, 0x86, 0x87, 0x88, 0x89,
    0x8a, 0x92, 0x93, 0x94, 0x95, 0x96, 0x97, 0x98,
    0x99, 0x9a, 0xa2, 0xa3, 0xa4, 0xa5, 0xa6, 0xa7,
    0xa8, 0xa9, 0xaa, 0xb2, 0xb3, 0xb4, 0xb5, 0xb6,
    0xb7, 0xb8, 0xb9, 0xba, 0xc2, 0xc3, 0xc4, 0xc5,
    0xc6, 0xc7, 0xc8, 0xc9, 0xca, 0xd2, 0xd3, 0xd4,
    0xd5, 0xd6, 0xd7, 0xd8, 0xd9, 0xda, 0xe1, 0xe2,
    0xe3, 0xe4, 0xe5, 0xe6, 0xe7, 0xe8, 0xe9, 0xea,
    0xf1, 0xf2, 0xf3, 0xf4, 0xf5, 0xf6, 0xf7, 0xf8,
    0xf9, 0xfa,
};

struct HuffTable {
  uint16_t code[256]{};
  uint8_t size[256]{};

  void Build(const uint8_t bits[16], const uint8_t* vals) {
    uint16_t cur = 0;
    size_t idx = 0;
    for (int len = 1; len <= 16; ++len) {
      for (int i = 0; i < bits[len - 1]; ++i) {
        const uint8_t sym = vals[idx++];
        code[sym] = cur++;
        size[sym] = static_cast<uint8_t>(len);
      }
      cur <<= 1;
    }
  }
};

struct BitWriter {
  std::vector<uint8_t>& out;
  uint32_t buf{0};
  int bits{0};

  void PutBits(uint32_t val, int n) {
    buf = (buf << n) | (val & ((1u << n) - 1u));
    bits += n;
    while (bits >= 8) {
      bits -= 8;
      const uint8_t b = static_cast<uint8_t>((buf >> bits) & 0xFFu);
      out.push_back(b);
      if (b == kJpegMarkerPrefix) {
        out.push_back(kJpegByteStuffZero);  // Byte-stuffing
      }
    }
  }

  void Flush() {
    if (bits > 0) {
      PutBits((1u << (8 - bits)) - 1u, 8 - bits);
    }
  }
};

int BitLength(int v) noexcept {
  int a = v < 0 ? -v : v;
  int n = 0;
  while (a > 0) {
    a >>= 1;
    ++n;
  }
  return n;
}

const std::array<std::array<float, kDctBlockDim>, kDctBlockDim>& CosTable() {
  static const auto kCos = []() {
    std::array<std::array<float, kDctBlockDim>, kDctBlockDim> t{};
    for (int u = 0; u < kDctBlockDim; ++u) {
      const double alpha = (u == 0) ? (1.0 / std::sqrt(2.0)) : 1.0;
      for (int x = 0; x < kDctBlockDim; ++x) {
        t[u][x] = static_cast<float>(
            0.5 * alpha *
            std::cos(((2.0 * x + 1.0) * u * std::numbers::pi) /
                     (2.0 * kDctBlockDim)));
      }
    }
    return t;
  }();
  return kCos;
}

void ForwardDct8x8(const float in[64], float out[64]) {
  const auto& C = CosTable();
  float tmp[64];
  for (int r = 0; r < 8; ++r) {
    for (int u = 0; u < 8; ++u) {
      float sum = 0.0f;
      for (int c = 0; c < 8; ++c) sum += in[r * 8 + c] * C[u][c];
      tmp[r * 8 + u] = sum;
    }
  }
  for (int u = 0; u < 8; ++u) {
    for (int v = 0; v < 8; ++v) {
      float sum = 0.0f;
      for (int r = 0; r < 8; ++r) sum += tmp[r * 8 + u] * C[v][r];
      out[v * 8 + u] = sum;
    }
  }
}

void PutBe16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
}

}  // namespace

bool EncodeGray8Jpeg(const uint8_t* gray, uint32_t width, uint32_t height,
                     int quality, std::vector<uint8_t>& out) {
  out.clear();
  if (!gray || width == 0 || height == 0 || width > kMaxJpegDimensionPx ||
      height > kMaxJpegDimensionPx) {
    return false;
  }

  static const HuffTable dc_ht = []() {
    HuffTable t;
    t.Build(kDcBits, kDcVals);
    return t;
  }();
  static const HuffTable ac_ht = []() {
    HuffTable t;
    t.Build(kAcBits, kAcVals);
    return t;
  }();

  const int q = std::clamp(quality, kMinJpegQuality, kMaxJpegQuality);
  const int scale = (q < kJpegMidpointQuality)
                        ? (kJpegMidpointQuality * kMaxJpegQuality / q)
                        : (2 * kMaxJpegQuality - 2 * q);
  uint8_t qtable[kDctBlockSize];
  float inv_qtable[kDctBlockSize];
  for (int i = 0; i < kDctBlockSize; ++i) {
    int qv = (kStdLumaQuant[i] * scale + kJpegMidpointQuality) / kMaxJpegQuality;
    qv = std::clamp(qv, kMinQuantValue, kMaxQuantValue);
    qtable[i] = static_cast<uint8_t>(qv);
    inv_qtable[i] = 1.0f / static_cast<float>(qv);
  }

  out.reserve(static_cast<size_t>(width) * height / kReserveCompressionDivisor +
              kReserveHeaderOverheadBytes);

  // SOI
  out.push_back(kJpegMarkerPrefix);
  out.push_back(kJpegMarkerSoi);

  // DQT (single 8-bit luma table id=0 in zigzag order)
  out.push_back(kJpegMarkerPrefix);
  out.push_back(kJpegMarkerDqt);
  PutBe16(out, static_cast<uint16_t>(2 + 1 + kDctBlockSize));
  out.push_back(0x00u);
  for (int i = 0; i < kDctBlockSize; ++i) out.push_back(qtable[kZigZag[i]]);

  // SOF0 (Baseline DCT, 8-bit, 1 grayscale component)
  out.push_back(kJpegMarkerPrefix);
  out.push_back(kJpegMarkerSof0);
  PutBe16(out, 2 + 1 + 2 + 2 + 1 + 3);
  out.push_back(kJpegPrecisionBits);
  PutBe16(out, static_cast<uint16_t>(height));
  PutBe16(out, static_cast<uint16_t>(width));
  out.push_back(kJpegGrayComponents);  // 1 component (grayscale)
  out.push_back(1);                    // component id
  out.push_back(kJpegSampling1x1);     // 1x1 sampling
  out.push_back(0);                    // quant table 0

  // DHT DC table 0
  out.push_back(kJpegMarkerPrefix);
  out.push_back(kJpegMarkerDht);
  PutBe16(out,
          static_cast<uint16_t>(2 + 1 + sizeof(kDcBits) + sizeof(kDcVals)));
  out.push_back(kJpegDhtDcClassTable0);
  out.insert(out.end(), kDcBits, kDcBits + sizeof(kDcBits));
  out.insert(out.end(), kDcVals, kDcVals + sizeof(kDcVals));

  // DHT AC table 0
  out.push_back(kJpegMarkerPrefix);
  out.push_back(kJpegMarkerDht);
  PutBe16(out,
          static_cast<uint16_t>(2 + 1 + sizeof(kAcBits) + sizeof(kAcVals)));
  out.push_back(kJpegDhtAcClassTable0);
  out.insert(out.end(), kAcBits, kAcBits + sizeof(kAcBits));
  out.insert(out.end(), kAcVals, kAcVals + sizeof(kAcVals));

  // SOS
  out.push_back(kJpegMarkerPrefix);
  out.push_back(kJpegMarkerSos);
  PutBe16(out, 2 + 1 + 2 + 3);
  out.push_back(kJpegGrayComponents);  // 1 component
  out.push_back(1);                    // component id
  out.push_back(0x00u);                // DC table 0, AC table 0
  out.push_back(0);
  out.push_back(kJpegSosSpectralEnd);
  out.push_back(0);

  BitWriter bw{out};
  int prev_dc = 0;
  float block[kDctBlockSize];
  float dct[kDctBlockSize];
  int zz[kDctBlockSize];

  for (uint32_t by = 0; by < height; by += kDctBlockDim) {
    for (uint32_t bx = 0; bx < width; bx += kDctBlockDim) {
      for (int r = 0; r < kDctBlockDim; ++r) {
        const uint32_t sy = std::min(height - 1, by + static_cast<uint32_t>(r));
        const uint8_t* row = gray + static_cast<size_t>(sy) * width;
        for (int c = 0; c < kDctBlockDim; ++c) {
          const uint32_t sx = std::min(width - 1, bx + static_cast<uint32_t>(c));
          block[r * kDctBlockDim + c] =
              static_cast<float>(row[sx]) - kDctLevelShiftCenter;
        }
      }
      ForwardDct8x8(block, dct);
      for (int i = 0; i < kDctBlockSize; ++i) {
        const int idx = kZigZag[i];
        zz[i] = static_cast<int>(std::lround(dct[idx] * inv_qtable[idx]));
      }

      // DC coefficient
      const int dc_diff = zz[0] - prev_dc;
      prev_dc = zz[0];
      const int dc_cat = BitLength(dc_diff);
      bw.PutBits(dc_ht.code[dc_cat], dc_ht.size[dc_cat]);
      if (dc_cat > 0) {
        const uint32_t bits =
            dc_diff < 0 ? static_cast<uint32_t>(dc_diff + (1 << dc_cat) - 1)
                        : static_cast<uint32_t>(dc_diff);
        bw.PutBits(bits, dc_cat);
      }

      // AC coefficients
      int zero_run = 0;
      for (int i = 1; i < kDctBlockSize; ++i) {
        if (zz[i] == 0) {
          ++zero_run;
        } else {
          while (zero_run >= kJpegZrlRunLength) {
            bw.PutBits(ac_ht.code[kJpegSymZrl], ac_ht.size[kJpegSymZrl]);
            zero_run -= kJpegZrlRunLength;
          }
          const int cat = BitLength(zz[i]);
          const uint8_t sym = static_cast<uint8_t>((zero_run << 4) | cat);
          bw.PutBits(ac_ht.code[sym], ac_ht.size[sym]);
          const uint32_t bits =
              zz[i] < 0 ? static_cast<uint32_t>(zz[i] + (1 << cat) - 1)
                        : static_cast<uint32_t>(zz[i]);
          bw.PutBits(bits, cat);
          zero_run = 0;
        }
      }
      if (zero_run > 0) {
        bw.PutBits(ac_ht.code[kJpegSymEob], ac_ht.size[kJpegSymEob]);  // EOB
      }
    }
  }
  bw.Flush();

  // EOI
  out.push_back(kJpegMarkerPrefix);
  out.push_back(kJpegMarkerEoi);
  return true;
}

}  // namespace vision::server
