#include "adapters/networktables/nt4_wire.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>

namespace vision::nt4 {
namespace {

constexpr unsigned kBitsPerByte = 8u;
constexpr uint8_t kByteMask = 0xFFu;

// RFC 3174 SHA-1 constants (used solely for RFC 6455 Sec-WebSocket-Accept).
constexpr size_t kSha1DigestBytes = 20;
constexpr size_t kSha1BlockBytes = 64;
constexpr size_t kSha1PadLengthOffsetBytes = 56;
constexpr int kSha1ScheduleWords = 80;
constexpr int kSha1InitialWords = 16;
constexpr int kSha1StateWords = 5;
constexpr unsigned kSha1WordBits = 32u;
constexpr uint8_t kSha1PadMarker = 0x80u;
constexpr uint32_t kSha1InitH0 = 0x67452301u;
constexpr uint32_t kSha1InitH1 = 0xEFCDAB89u;
constexpr uint32_t kSha1InitH2 = 0x98BADCFEu;
constexpr uint32_t kSha1InitH3 = 0x10325476u;
constexpr uint32_t kSha1InitH4 = 0xC3D2E1F0u;
constexpr int kSha1Round1End = 20;
constexpr int kSha1Round2End = 40;
constexpr int kSha1Round3End = 60;
constexpr uint32_t kSha1RoundK0 = 0x5A827999u;
constexpr uint32_t kSha1RoundK1 = 0x6ED9EBA1u;
constexpr uint32_t kSha1RoundK2 = 0x8F1BBCDCu;
constexpr uint32_t kSha1RoundK3 = 0xCA62C1D6u;
constexpr unsigned kSha1RotateA = 5u;
constexpr unsigned kSha1RotateB = 30u;

// MessagePack format tags, masks, and fix-encoding limits (msgpack spec).
constexpr int64_t kMpPosFixintMax = 127;
constexpr uint8_t kMpPosFixintTagMax = 0x7Fu;
constexpr int64_t kMpNegFixintMin = -32;
constexpr uint8_t kMpNegFixintTagMin = 0xE0u;
constexpr uint8_t kMpFixArrayMask = 0xF0u;
constexpr uint8_t kMpFixArrayPrefix = 0x90u;
constexpr uint8_t kMpFixArrayLenMask = 0x0Fu;
constexpr size_t kMpFixArrayMax = 15;
constexpr uint8_t kMpFixStrMask = 0xE0u;
constexpr uint8_t kMpFixStrPrefix = 0xA0u;
constexpr uint8_t kMpFixStrLenMask = 0x1Fu;
constexpr size_t kMpFixStrMax = 31;
constexpr uint8_t kMpFalse = 0xC2u;
constexpr uint8_t kMpTrue = 0xC3u;
constexpr uint8_t kMpBin8 = 0xC4u;
constexpr uint8_t kMpBin16 = 0xC5u;
constexpr uint8_t kMpBin32 = 0xC6u;
constexpr uint8_t kMpFloat32 = 0xCAu;
constexpr uint8_t kMpFloat64 = 0xCBu;
constexpr uint8_t kMpUint8 = 0xCCu;
constexpr uint8_t kMpUint16 = 0xCDu;
constexpr uint8_t kMpUint32 = 0xCEu;
constexpr uint8_t kMpUint64 = 0xCFu;
constexpr uint8_t kMpInt8 = 0xD0u;
constexpr uint8_t kMpInt16 = 0xD1u;
constexpr uint8_t kMpInt32 = 0xD2u;
constexpr uint8_t kMpInt64 = 0xD3u;
constexpr uint8_t kMpStr8 = 0xD9u;
constexpr uint8_t kMpStr16 = 0xDAu;
constexpr uint8_t kMpStr32 = 0xDBu;
constexpr uint8_t kMpArray16 = 0xDCu;
constexpr uint8_t kMpArray32 = 0xDDu;
constexpr size_t kNt4DataFrameReserveBytes = 64;

// RFC 4648 Base64 encoding constants.
constexpr size_t kBase64InputGroupBytes = 3;
constexpr size_t kBase64OutputGroupChars = 4;
constexpr uint32_t kBase64SextetMask = 0x3Fu;
constexpr unsigned kBase64Shift0 = 18u;
constexpr unsigned kBase64Shift1 = 12u;
constexpr unsigned kBase64Shift2 = 6u;

// FRC static RoboRIO IPv4 mapping: 10.(team / 100).(team % 100).2.
constexpr int kTeamNumberOctetDivisor = 100;

// RFC 6455 WebSocket wire framing constants.
constexpr size_t kWsMinHeaderBytes = 2;
constexpr size_t kWsMaxHeaderBytes = 14;  // 2 base + 8 ext len + 4 mask
constexpr uint8_t kWsFinBit = 0x80u;
constexpr uint8_t kWsMaskBit = 0x80u;
constexpr uint8_t kWsOpcodeMask = 0x0Fu;
constexpr uint8_t kWsPayloadLenMask = 0x7Fu;
constexpr size_t kWsShortPayloadMaxBytes = 125;
constexpr uint8_t kWsExtendedLen16Marker = 126u;
constexpr uint8_t kWsExtendedLen64Marker = 127u;
constexpr size_t kWsMaskKeyBytes = 4;
constexpr size_t kWsMaskIndexMask = kWsMaskKeyBytes - 1;
// Deterministic non-cryptographic client masking PRNG seed for local NT4 link.
constexpr uint32_t kWsMaskPrngSeed = 0x5A17BEEFu;

// Self-contained RFC 3174 SHA-1 for RFC 6455 Sec-WebSocket-Accept.
std::array<uint8_t, kSha1DigestBytes> Sha1(const uint8_t* data, size_t len) {
  auto rol = [](uint32_t v, unsigned bits) noexcept -> uint32_t {
    return (v << bits) | (v >> (kSha1WordBits - bits));
  };

  uint32_t h0 = kSha1InitH0;
  uint32_t h1 = kSha1InitH1;
  uint32_t h2 = kSha1InitH2;
  uint32_t h3 = kSha1InitH3;
  uint32_t h4 = kSha1InitH4;

  const uint64_t bit_len = static_cast<uint64_t>(len) * kBitsPerByte;
  std::vector<uint8_t> msg(data, data + len);
  msg.push_back(kSha1PadMarker);
  while ((msg.size() % kSha1BlockBytes) != kSha1PadLengthOffsetBytes) {
    msg.push_back(0x00u);
  }
  for (int i = static_cast<int>(sizeof(uint64_t)) - 1; i >= 0; --i) {
    msg.push_back(static_cast<uint8_t>((bit_len >> (i * kBitsPerByte)) & kByteMask));
  }

  for (size_t offset = 0; offset < msg.size(); offset += kSha1BlockBytes) {
    uint32_t w[kSha1ScheduleWords];
    for (int i = 0; i < kSha1InitialWords; ++i) {
      const size_t base = offset + static_cast<size_t>(i) * sizeof(uint32_t);
      w[i] = (static_cast<uint32_t>(msg[base + 0]) << (3u * kBitsPerByte)) |
             (static_cast<uint32_t>(msg[base + 1]) << (2u * kBitsPerByte)) |
             (static_cast<uint32_t>(msg[base + 2]) << kBitsPerByte) |
             (static_cast<uint32_t>(msg[base + 3]));
    }
    for (int i = kSha1InitialWords; i < kSha1ScheduleWords; ++i) {
      w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    }

    uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
    for (int i = 0; i < kSha1ScheduleWords; ++i) {
      uint32_t f = 0, k = 0;
      if (i < kSha1Round1End) {
        f = (b & c) | ((~b) & d);
        k = kSha1RoundK0;
      } else if (i < kSha1Round2End) {
        f = b ^ c ^ d;
        k = kSha1RoundK1;
      } else if (i < kSha1Round3End) {
        f = (b & c) | (b & d) | (c & d);
        k = kSha1RoundK2;
      } else {
        f = b ^ c ^ d;
        k = kSha1RoundK3;
      }
      const uint32_t temp = rol(a, kSha1RotateA) + f + e + k + w[i];
      e = d;
      d = c;
      c = rol(b, kSha1RotateB);
      b = a;
      a = temp;
    }
    h0 += a;
    h1 += b;
    h2 += c;
    h3 += d;
    h4 += e;
  }

  std::array<uint8_t, kSha1DigestBytes> digest{};
  const uint32_t hs[kSha1StateWords] = {h0, h1, h2, h3, h4};
  for (int i = 0; i < kSha1StateWords; ++i) {
    const size_t base = static_cast<size_t>(i) * sizeof(uint32_t);
    digest[base + 0] = static_cast<uint8_t>((hs[i] >> (3u * kBitsPerByte)) & kByteMask);
    digest[base + 1] = static_cast<uint8_t>((hs[i] >> (2u * kBitsPerByte)) & kByteMask);
    digest[base + 2] = static_cast<uint8_t>((hs[i] >> kBitsPerByte) & kByteMask);
    digest[base + 3] = static_cast<uint8_t>(hs[i] & kByteMask);
  }
  return digest;
}

void AppendLeDouble(std::vector<uint8_t>& out, double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (size_t i = 0; i < sizeof(bits); ++i) {
    out.push_back(static_cast<uint8_t>((bits >> (i * kBitsPerByte)) & kByteMask));
  }
}

double ReadLeDouble(const uint8_t* p) {
  uint64_t bits = 0;
  for (size_t i = 0; i < sizeof(bits); ++i) {
    bits |= static_cast<uint64_t>(p[i]) << (i * kBitsPerByte);
  }
  double v = 0.0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

void AppendLeI64(std::vector<uint8_t>& out, int64_t v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (size_t i = 0; i < sizeof(bits); ++i) {
    out.push_back(static_cast<uint8_t>((bits >> (i * kBitsPerByte)) & kByteMask));
  }
}

int64_t ReadLeI64(const uint8_t* p) {
  uint64_t bits = 0;
  for (size_t i = 0; i < sizeof(bits); ++i) {
    bits |= static_cast<uint64_t>(p[i]) << (i * kBitsPerByte);
  }
  int64_t v = 0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

void AppendLeI32(std::vector<uint8_t>& out, int32_t v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (size_t i = 0; i < sizeof(bits); ++i) {
    out.push_back(static_cast<uint8_t>((bits >> (i * kBitsPerByte)) & kByteMask));
  }
}

int32_t ReadLeI32(const uint8_t* p) {
  uint32_t bits = 0;
  for (size_t i = 0; i < sizeof(bits); ++i) {
    bits |= static_cast<uint32_t>(p[i]) << (i * kBitsPerByte);
  }
  int32_t v = 0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

// MessagePack big-endian helpers
void MpWriteU16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>((v >> kBitsPerByte) & kByteMask));
  out.push_back(static_cast<uint8_t>(v & kByteMask));
}
void MpWriteU32(std::vector<uint8_t>& out, uint32_t v) {
  for (int i = static_cast<int>(sizeof(uint32_t)) - 1; i >= 0; --i) {
    out.push_back(static_cast<uint8_t>((v >> (i * kBitsPerByte)) & kByteMask));
  }
}
void MpWriteU64(std::vector<uint8_t>& out, uint64_t v) {
  for (int i = static_cast<int>(sizeof(uint64_t)) - 1; i >= 0; --i) {
    out.push_back(static_cast<uint8_t>((v >> (i * kBitsPerByte)) & kByteMask));
  }
}

void MpWriteInt(std::vector<uint8_t>& out, int64_t v) {
  if (v >= 0 && v <= kMpPosFixintMax) {
    out.push_back(static_cast<uint8_t>(v));
  } else if (v < 0 && v >= kMpNegFixintMin) {
    out.push_back(static_cast<uint8_t>(static_cast<int8_t>(v)));
  } else if (v >= 0) {
    if (v <= std::numeric_limits<uint8_t>::max()) {
      out.push_back(kMpUint8);
      out.push_back(static_cast<uint8_t>(v));
    } else if (v <= std::numeric_limits<uint16_t>::max()) {
      out.push_back(kMpUint16);
      MpWriteU16(out, static_cast<uint16_t>(v));
    } else if (v <= std::numeric_limits<uint32_t>::max()) {
      out.push_back(kMpUint32);
      MpWriteU32(out, static_cast<uint32_t>(v));
    } else {
      out.push_back(kMpUint64);
      MpWriteU64(out, static_cast<uint64_t>(v));
    }
  } else {
    if (v >= std::numeric_limits<int8_t>::min()) {
      out.push_back(kMpInt8);
      out.push_back(static_cast<uint8_t>(static_cast<int8_t>(v)));
    } else if (v >= std::numeric_limits<int16_t>::min()) {
      out.push_back(kMpInt16);
      MpWriteU16(out, static_cast<uint16_t>(static_cast<int16_t>(v)));
    } else if (v >= std::numeric_limits<int32_t>::min()) {
      out.push_back(kMpInt32);
      MpWriteU32(out, static_cast<uint32_t>(static_cast<int32_t>(v)));
    } else {
      out.push_back(kMpInt64);
      MpWriteU64(out, static_cast<uint64_t>(v));
    }
  }
}

void MpWriteDouble(std::vector<uint8_t>& out, double v) {
  out.push_back(kMpFloat64);
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  MpWriteU64(out, bits);
}

void MpWriteFloat(std::vector<uint8_t>& out, float v) {
  out.push_back(kMpFloat32);
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  MpWriteU32(out, bits);
}

void MpWriteString(std::vector<uint8_t>& out, const std::string& s) {
  const size_t n = s.size();
  if (n <= kMpFixStrMax) {
    out.push_back(static_cast<uint8_t>(kMpFixStrPrefix | n));
  } else if (n <= std::numeric_limits<uint8_t>::max()) {
    out.push_back(kMpStr8);
    out.push_back(static_cast<uint8_t>(n));
  } else if (n <= std::numeric_limits<uint16_t>::max()) {
    out.push_back(kMpStr16);
    MpWriteU16(out, static_cast<uint16_t>(n));
  } else {
    out.push_back(kMpStr32);
    MpWriteU32(out, static_cast<uint32_t>(n));
  }
  out.insert(out.end(), s.begin(), s.end());
}

void MpWriteBin(std::vector<uint8_t>& out, const std::vector<uint8_t>& b) {
  const size_t n = b.size();
  if (n <= std::numeric_limits<uint8_t>::max()) {
    out.push_back(kMpBin8);
    out.push_back(static_cast<uint8_t>(n));
  } else if (n <= std::numeric_limits<uint16_t>::max()) {
    out.push_back(kMpBin16);
    MpWriteU16(out, static_cast<uint16_t>(n));
  } else {
    out.push_back(kMpBin32);
    MpWriteU32(out, static_cast<uint32_t>(n));
  }
  out.insert(out.end(), b.begin(), b.end());
}

void MpWriteArrayHeader(std::vector<uint8_t>& out, size_t n) {
  if (n <= kMpFixArrayMax) {
    out.push_back(static_cast<uint8_t>(kMpFixArrayPrefix | n));
  } else if (n <= std::numeric_limits<uint16_t>::max()) {
    out.push_back(kMpArray16);
    MpWriteU16(out, static_cast<uint16_t>(n));
  } else {
    out.push_back(kMpArray32);
    MpWriteU32(out, static_cast<uint32_t>(n));
  }
}

bool IsMpStringTag(uint8_t tag) noexcept {
  return (tag & kMpFixStrMask) == kMpFixStrPrefix || tag == kMpStr8 ||
         tag == kMpStr16 || tag == kMpStr32;
}

bool IsMpBinTag(uint8_t tag) noexcept {
  return tag == kMpBin8 || tag == kMpBin16 || tag == kMpBin32;
}

bool IsMpArrayTag(uint8_t tag) noexcept {
  return (tag & kMpFixArrayMask) == kMpFixArrayPrefix || tag == kMpArray16 ||
         tag == kMpArray32;
}

}  // namespace

bool MpReader::ReadArrayLen(size_t& n) {
  if (!Has(1)) return false;
  const uint8_t b = U8();
  if ((b & kMpFixArrayMask) == kMpFixArrayPrefix) {
    n = b & kMpFixArrayLenMask;
    return true;
  }
  if (b == kMpArray16 && Has(sizeof(uint16_t))) {
    n = U16();
    return true;
  }
  if (b == kMpArray32 && Has(sizeof(uint32_t))) {
    n = U32();
    return true;
  }
  return false;
}

bool MpReader::ReadInt(int64_t& out) {
  if (!Has(1)) return false;
  const uint8_t b = U8();
  if (b <= kMpPosFixintTagMax) {
    out = b;
    return true;
  }
  if (b >= kMpNegFixintTagMin) {
    out = static_cast<int8_t>(b);
    return true;
  }
  switch (b) {
    case kMpUint8:
      if (!Has(sizeof(uint8_t))) return false;
      out = U8();
      return true;
    case kMpUint16:
      if (!Has(sizeof(uint16_t))) return false;
      out = U16();
      return true;
    case kMpUint32:
      if (!Has(sizeof(uint32_t))) return false;
      out = U32();
      return true;
    case kMpUint64: {
      if (!Has(sizeof(uint64_t))) return false;
      const uint64_t uv = U64();
      if (uv > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        return false;
      }
      out = static_cast<int64_t>(uv);
      return true;
    }
    case kMpInt8:
      if (!Has(sizeof(int8_t))) return false;
      out = static_cast<int8_t>(U8());
      return true;
    case kMpInt16:
      if (!Has(sizeof(int16_t))) return false;
      out = static_cast<int16_t>(U16());
      return true;
    case kMpInt32:
      if (!Has(sizeof(int32_t))) return false;
      out = static_cast<int32_t>(U32());
      return true;
    case kMpInt64:
      if (!Has(sizeof(int64_t))) return false;
      out = static_cast<int64_t>(U64());
      return true;
    default:
      return false;
  }
}

bool MpReader::ReadDouble(double& out) {
  if (!Has(1)) return false;
  const uint8_t b = data[pos];
  if (b == kMpFloat64) {
    pos++;
    if (!Has(sizeof(double))) return false;
    const uint64_t bits = U64();
    std::memcpy(&out, &bits, sizeof(out));
    return true;
  }
  if (b == kMpFloat32) {
    pos++;
    if (!Has(sizeof(float))) return false;
    const uint32_t bits = U32();
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    out = static_cast<double>(f);
    return true;
  }
  int64_t iv = 0;
  if (ReadInt(iv)) {
    out = static_cast<double>(iv);
    return true;
  }
  return false;
}

bool MpReader::ReadString(std::string& out) {
  if (!Has(1)) return false;
  const uint8_t b = U8();
  size_t n = 0;
  if ((b & kMpFixStrMask) == kMpFixStrPrefix) {
    n = b & kMpFixStrLenMask;
  } else if (b == kMpStr8 && Has(sizeof(uint8_t))) {
    n = U8();
  } else if (b == kMpStr16 && Has(sizeof(uint16_t))) {
    n = U16();
  } else if (b == kMpStr32 && Has(sizeof(uint32_t))) {
    n = U32();
  } else {
    return false;
  }
  if (!Has(n)) return false;
  out.assign(reinterpret_cast<const char*>(data + pos), n);
  pos += n;
  return true;
}

bool MpReader::ReadValue(Nt4Value& out, int32_t hint_type_id) {
  if (!Has(1)) return false;
  const uint8_t b = data[pos];
  if (b == kMpFalse) {
    pos++;
    out = false;
    return true;
  }
  if (b == kMpTrue) {
    pos++;
    out = true;
    return true;
  }
  if (b == kMpFloat64) {
    double d = 0.0;
    if (!ReadDouble(d)) return false;
    out = d;
    return true;
  }
  if (b == kMpFloat32) {
    pos++;
    if (!Has(sizeof(float))) return false;
    const uint32_t bits = U32();
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    out = f;
    return true;
  }
  if (IsMpStringTag(b)) {
    std::string s;
    if (!ReadString(s)) return false;
    out = std::move(s);
    return true;
  }
  if (IsMpBinTag(b)) {
    pos++;
    size_t n = 0;
    if (b == kMpBin8 && Has(sizeof(uint8_t))) {
      n = U8();
    } else if (b == kMpBin16 && Has(sizeof(uint16_t))) {
      n = U16();
    } else if (b == kMpBin32 && Has(sizeof(uint32_t))) {
      n = U32();
    } else {
      return false;
    }
    if (n > kMaxNt4ArrayElements || !Has(n)) return false;
    std::vector<uint8_t> bin(data + pos, data + pos + n);
    pos += n;
    out = std::move(bin);
    return true;
  }
  if (IsMpArrayTag(b)) {
    size_t n = 0;
    if (!ReadArrayLen(n)) return false;
    auto read_bool_array = [&]() -> bool {
      std::vector<bool> barr;
      barr.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        if (!Has(1)) return false;
        const uint8_t elem = U8();
        if (elem == kMpFalse) {
          barr.push_back(false);
        } else if (elem == kMpTrue) {
          barr.push_back(true);
        } else {
          return false;
        }
      }
      out = std::move(barr);
      return true;
    };
    auto read_string_array = [&]() -> bool {
      std::vector<std::string> sarr;
      sarr.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        std::string elem;
        if (!ReadString(elem)) return false;
        sarr.push_back(std::move(elem));
      }
      out = std::move(sarr);
      return true;
    };
    auto read_double_array = [&]() -> bool {
      std::vector<double> darr;
      darr.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        double elem = 0.0;
        if (!ReadDouble(elem)) return false;
        darr.push_back(elem);
      }
      out = std::move(darr);
      return true;
    };
    auto read_int_array = [&]() -> bool {
      std::vector<int64_t> iarr;
      iarr.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        int64_t elem = 0;
        if (!ReadInt(elem)) return false;
        iarr.push_back(elem);
      }
      out = std::move(iarr);
      return true;
    };

    if (n > kMaxNt4ArrayElements || !Has(n)) return false;
    if (hint_type_id == static_cast<int32_t>(Nt4TypeId::kBooleanArray)) {
      return read_bool_array();
    }
    if (hint_type_id == static_cast<int32_t>(Nt4TypeId::kStringArray)) {
      return read_string_array();
    }
    if (hint_type_id == static_cast<int32_t>(Nt4TypeId::kDoubleArray) ||
        hint_type_id == static_cast<int32_t>(Nt4TypeId::kFloatArray)) {
      return read_double_array();
    }
    if (hint_type_id == static_cast<int32_t>(Nt4TypeId::kIntArray)) {
      return read_int_array();
    }
    if (n == 0) {
      out = std::vector<double>{};
      return true;
    }
    const uint8_t elem0 = data[pos];
    if (elem0 == kMpFalse || elem0 == kMpTrue) {
      return read_bool_array();
    }
    if (IsMpStringTag(elem0)) {
      return read_string_array();
    }
    if (elem0 == kMpFloat64 || elem0 == kMpFloat32) {
      return read_double_array();
    }
    return read_int_array();
  }
  int64_t iv = 0;
  if (ReadInt(iv)) {
    out = iv;
    return true;
  }
  return false;
}

std::string Base64Encode(const uint8_t* data, size_t len) {
  static constexpr char kTab[] =
      "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  std::string out;
  out.reserve(((len + (kBase64InputGroupBytes - 1)) / kBase64InputGroupBytes) *
              kBase64OutputGroupChars);
  for (size_t i = 0; i < len; i += kBase64InputGroupBytes) {
    const uint32_t b0 = data[i];
    const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0u;
    const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0u;
    const uint32_t triple =
        (b0 << (2u * kBitsPerByte)) | (b1 << kBitsPerByte) | b2;
    out.push_back(kTab[(triple >> kBase64Shift0) & kBase64SextetMask]);
    out.push_back(kTab[(triple >> kBase64Shift1) & kBase64SextetMask]);
    out.push_back((i + 1 < len)
                      ? kTab[(triple >> kBase64Shift2) & kBase64SextetMask]
                      : '=');
    out.push_back((i + 2 < len) ? kTab[triple & kBase64SextetMask] : '=');
  }
  return out;
}

std::string ComputeWebSocketAcceptKey(std::string_view client_key) {
  static constexpr std::string_view kGuid =
      "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
  std::string combined;
  combined.reserve(client_key.size() + kGuid.size());
  combined.append(client_key);
  combined.append(kGuid);
  const auto hash = Sha1(reinterpret_cast<const uint8_t*>(combined.data()),
                         combined.size());
  return Base64Encode(hash.data(), hash.size());
}

std::string TeamNumberToRoboRioIp(int team_number) {
  if (team_number <= 0 || team_number > kMaxFrcTeamNumber) return "127.0.0.1";
  const int hi = team_number / kTeamNumberOctetDivisor;
  const int lo = team_number % kTeamNumberOctetDivisor;
  return "10." + std::to_string(hi) + "." + std::to_string(lo) + ".2";
}

std::string NormalizeNt4TablePrefix(std::string_view raw) {
  while (!raw.empty() && raw.front() == '/') raw.remove_prefix(1);
  while (!raw.empty() && raw.back() == '/') raw.remove_suffix(1);
  if (raw.empty()) return "/vision";
  std::string out;
  out.reserve(raw.size() + 1);
  out.push_back('/');
  out.append(raw);
  return out;
}

std::string SanitizeNt4TopicSegment(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  bool prev_us = false;
  for (unsigned char c : raw) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
        (c >= '0' && c <= '9') || c == '-' || c == '_') {
      out.push_back(static_cast<char>(c));
      prev_us = (c == '_');
    } else if (!prev_us && !out.empty()) {
      out.push_back('_');
      prev_us = true;
    }
  }
  while (!out.empty() && out.back() == '_') out.pop_back();
  return out.empty() ? std::string("camera") : out;
}

std::vector<uint8_t> EncodeWpilibRotation2dStruct(double yaw_rad) {
  std::vector<uint8_t> out;
  out.reserve(kWpilibRotation2dBytes);
  AppendLeDouble(out, yaw_rad);
  return out;
}

std::optional<double> DecodeWpilibRotation2dStruct(const uint8_t* data,
                                                   size_t len) {
  if (!data || len != kWpilibRotation2dBytes) return std::nullopt;
  const double yaw_rad = ReadLeDouble(data);
  if (!std::isfinite(yaw_rad)) return std::nullopt;
  return yaw_rad;
}

std::vector<uint8_t> EncodeWpilibPose2dStruct(const Pose2d& p) {
  std::vector<uint8_t> out;
  out.reserve(kWpilibPose2dBytes);
  AppendLeDouble(out, p.x_m);
  AppendLeDouble(out, p.y_m);
  AppendLeDouble(out, p.yaw_rad);
  return out;
}

std::vector<uint8_t> EncodeWpilibPose3dStruct(const Pose3d& p) {
  std::vector<uint8_t> out;
  out.reserve(kWpilibPose3dBytes);
  AppendLeDouble(out, p.x_m);
  AppendLeDouble(out, p.y_m);
  AppendLeDouble(out, p.z_m);
  AppendLeDouble(out, p.qw);
  AppendLeDouble(out, p.qx);
  AppendLeDouble(out, p.qy);
  AppendLeDouble(out, p.qz);
  return out;
}

std::optional<Pose2d> DecodeWpilibPose2dStruct(const uint8_t* data, size_t len) {
  if (!data || len != kWpilibPose2dBytes) return std::nullopt;
  const Pose2d p{ReadLeDouble(data + kWpilibPose2dXOffset),
                 ReadLeDouble(data + kWpilibPose2dYOffset),
                 ReadLeDouble(data + kWpilibPose2dYawOffset)};
  if (!std::isfinite(p.x_m) || !std::isfinite(p.y_m) ||
      !std::isfinite(p.yaw_rad)) {
    return std::nullopt;
  }
  return p;
}

std::optional<Pose3d> DecodeWpilibPose3dStruct(const uint8_t* data, size_t len) {
  if (!data || len != kWpilibPose3dBytes) return std::nullopt;
  const Pose3d p{ReadLeDouble(data + kWpilibPose3dXOffset),
                 ReadLeDouble(data + kWpilibPose3dYOffset),
                 ReadLeDouble(data + kWpilibPose3dZOffset),
                 ReadLeDouble(data + kWpilibPose3dQwOffset),
                 ReadLeDouble(data + kWpilibPose3dQxOffset),
                 ReadLeDouble(data + kWpilibPose3dQyOffset),
                 ReadLeDouble(data + kWpilibPose3dQzOffset)};
  if (!std::isfinite(p.x_m) || !std::isfinite(p.y_m) || !std::isfinite(p.z_m) ||
      !std::isfinite(p.qw) || !std::isfinite(p.qx) || !std::isfinite(p.qy) ||
      !std::isfinite(p.qz)) {
    return std::nullopt;
  }
  return p;
}

std::vector<uint8_t> EncodeWpilibChassisSpeedsStruct(
    const WpilibChassisSpeeds& speeds) {
  std::vector<uint8_t> out;
  out.reserve(kWpilibChassisSpeedsBytes);
  AppendLeDouble(out, speeds.vx_mps);
  AppendLeDouble(out, speeds.vy_mps);
  AppendLeDouble(out, speeds.omega_rad_s);
  return out;
}

std::optional<WpilibChassisSpeeds> DecodeWpilibChassisSpeedsStruct(
    const uint8_t* data, size_t len) {
  if (!data || len != kWpilibChassisSpeedsBytes) return std::nullopt;
  const double vx_mps = ReadLeDouble(data + kWpilibChassisSpeedsVxOffset);
  const double vy_mps = ReadLeDouble(data + kWpilibChassisSpeedsVyOffset);
  const double omega_rad_s =
      ReadLeDouble(data + kWpilibChassisSpeedsOmegaOffset);
  if (!std::isfinite(vx_mps) || !std::isfinite(vy_mps) ||
      !std::isfinite(omega_rad_s)) {
    return std::nullopt;
  }
  return WpilibChassisSpeeds{vx_mps, vy_mps, omega_rad_s};
}

std::vector<uint8_t> EncodeWpilibVisionObservationStruct(
    const VisionObservationWire& obs) {
  std::vector<uint8_t> out;
  out.reserve(kVisionObservationWireBytes);
  AppendLeI64(out, obs.capture_time_us);
  AppendLeDouble(out, obs.pose_x_m);
  AppendLeDouble(out, obs.pose_y_m);
  AppendLeDouble(out, obs.pose_z_m);
  AppendLeDouble(out, obs.pose_qw);
  AppendLeDouble(out, obs.pose_qx);
  AppendLeDouble(out, obs.pose_qy);
  AppendLeDouble(out, obs.pose_qz);
  AppendLeDouble(out, obs.std_x_m);
  AppendLeDouble(out, obs.std_y_m);
  AppendLeDouble(out, obs.std_yaw_rad);
  AppendLeDouble(out, obs.ambiguity);
  AppendLeI32(out, obs.tag_count);
  for (size_t i = 0; i < kVisionObservationMaxTags; ++i) {
    AppendLeI32(out, obs.tag_ids[i]);
  }
  out.push_back(obs.valid ? 1u : 0u);
  out.push_back(static_cast<uint8_t>(obs.source));
  return out;
}

std::optional<VisionObservationWire> DecodeWpilibVisionObservationStruct(
    const uint8_t* data, size_t len) {
  if (!data || len != kVisionObservationWireBytes) return std::nullopt;
  const uint8_t raw_source = data[kVisionObservationSourceOffset];
  if (raw_source > static_cast<uint8_t>(ObservationSource::kReplay)) {
    return std::nullopt;
  }
  VisionObservationWire obs;
  obs.capture_time_us = ReadLeI64(data + kVisionObservationCaptureTimeOffset);
  obs.pose_x_m =
      ReadLeDouble(data + kVisionObservationPoseOffset + kWpilibPose3dXOffset);
  obs.pose_y_m =
      ReadLeDouble(data + kVisionObservationPoseOffset + kWpilibPose3dYOffset);
  obs.pose_z_m =
      ReadLeDouble(data + kVisionObservationPoseOffset + kWpilibPose3dZOffset);
  obs.pose_qw =
      ReadLeDouble(data + kVisionObservationPoseOffset + kWpilibPose3dQwOffset);
  obs.pose_qx =
      ReadLeDouble(data + kVisionObservationPoseOffset + kWpilibPose3dQxOffset);
  obs.pose_qy =
      ReadLeDouble(data + kVisionObservationPoseOffset + kWpilibPose3dQyOffset);
  obs.pose_qz =
      ReadLeDouble(data + kVisionObservationPoseOffset + kWpilibPose3dQzOffset);
  obs.std_x_m = ReadLeDouble(data + kVisionObservationStdXOffset);
  obs.std_y_m = ReadLeDouble(data + kVisionObservationStdYOffset);
  obs.std_yaw_rad = ReadLeDouble(data + kVisionObservationStdYawOffset);
  obs.ambiguity = ReadLeDouble(data + kVisionObservationAmbiguityOffset);
  if (!std::isfinite(obs.pose_x_m) || !std::isfinite(obs.pose_y_m) ||
      !std::isfinite(obs.pose_z_m) || !std::isfinite(obs.pose_qw) ||
      !std::isfinite(obs.pose_qx) || !std::isfinite(obs.pose_qy) ||
      !std::isfinite(obs.pose_qz) || !std::isfinite(obs.std_x_m) ||
      !std::isfinite(obs.std_y_m) || !std::isfinite(obs.std_yaw_rad) ||
      !std::isfinite(obs.ambiguity)) {
    return std::nullopt;
  }
  obs.tag_count = ReadLeI32(data + kVisionObservationTagCountOffset);
  for (size_t i = 0; i < kVisionObservationMaxTags; ++i) {
    obs.tag_ids[i] = ReadLeI32(
        data + kVisionObservationTagIdsOffset + i * sizeof(int32_t));
  }
  obs.valid = (data[kVisionObservationValidOffset] != 0);
  obs.source = static_cast<ObservationSource>(raw_source);
  return obs;
}

std::vector<uint8_t> EncodeNt4DataFrame(const Nt4BinaryFrame& frame) {
  std::vector<uint8_t> out;
  out.reserve(kNt4DataFrameReserveBytes);
  MpWriteArrayHeader(out, kNt4DataFrameElements);
  MpWriteInt(out, frame.topic_id);
  MpWriteInt(out, frame.timestamp_us);
  MpWriteInt(out, frame.type_id);
  std::visit(
      [&](const auto& val) {
        using T = std::decay_t<decltype(val)>;
        if constexpr (std::is_same_v<T, bool>) {
          out.push_back(val ? kMpTrue : kMpFalse);
        } else if constexpr (std::is_same_v<T, double>) {
          MpWriteDouble(out, val);
        } else if constexpr (std::is_same_v<T, int64_t>) {
          MpWriteInt(out, val);
        } else if constexpr (std::is_same_v<T, float>) {
          MpWriteFloat(out, val);
        } else if constexpr (std::is_same_v<T, std::string>) {
          MpWriteString(out, val);
        } else if constexpr (std::is_same_v<T, std::vector<uint8_t>>) {
          MpWriteBin(out, val);
        } else if constexpr (std::is_same_v<T, std::vector<bool>>) {
          MpWriteArrayHeader(out, val.size());
          for (bool b : val) out.push_back(b ? kMpTrue : kMpFalse);
        } else if constexpr (std::is_same_v<T, std::vector<double>>) {
          MpWriteArrayHeader(out, val.size());
          for (double d : val) MpWriteDouble(out, d);
        } else if constexpr (std::is_same_v<T, std::vector<int64_t>>) {
          MpWriteArrayHeader(out, val.size());
          for (int64_t i : val) MpWriteInt(out, i);
        } else if constexpr (std::is_same_v<T, std::vector<std::string>>) {
          MpWriteArrayHeader(out, val.size());
          for (const auto& s : val) MpWriteString(out, s);
        }
      },
      frame.value);
  return out;
}

bool DecodeNt4DataFrames(const uint8_t* data, size_t len,
                         std::vector<Nt4BinaryFrame>& out) {
  if (!data && len > 0) return false;
  MpReader r{data, len, 0};
  size_t decoded_frames = 0;
  while (r.pos < r.len) {
    if (++decoded_frames > kMaxNt4FramesPerMessage) {
      return false;
    }
    size_t arr_len = 0;
    if (!r.ReadArrayLen(arr_len) || arr_len != kNt4DataFrameElements) {
      return false;
    }
    Nt4BinaryFrame f;
    int64_t type_id = 0;
    if (!r.ReadInt(f.topic_id) || !r.ReadInt(f.timestamp_us) ||
        !r.ReadInt(type_id) ||
        type_id < static_cast<int64_t>(std::numeric_limits<int32_t>::min()) ||
        type_id > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) ||
        !r.ReadValue(f.value, static_cast<int32_t>(type_id))) {
      return false;
    }
    f.type_id = static_cast<int32_t>(type_id);
    out.push_back(std::move(f));
  }
  return true;
}

std::vector<uint8_t> EncodeWsFrame(WsOpcode opcode, const uint8_t* payload,
                                   size_t len, bool masked) {
  std::vector<uint8_t> out;
  out.reserve(len + kWsMaxHeaderBytes);
  out.push_back(static_cast<uint8_t>(kWsFinBit | static_cast<uint8_t>(opcode)));
  const uint8_t mask_bit = masked ? kWsMaskBit : 0x00u;
  if (len <= kWsShortPayloadMaxBytes) {
    out.push_back(static_cast<uint8_t>(mask_bit | len));
  } else if (len <= std::numeric_limits<uint16_t>::max()) {
    out.push_back(static_cast<uint8_t>(mask_bit | kWsExtendedLen16Marker));
    out.push_back(static_cast<uint8_t>((len >> kBitsPerByte) & kByteMask));
    out.push_back(static_cast<uint8_t>(len & kByteMask));
  } else {
    out.push_back(static_cast<uint8_t>(mask_bit | kWsExtendedLen64Marker));
    for (int i = static_cast<int>(sizeof(uint64_t)) - 1; i >= 0; --i) {
      out.push_back(static_cast<uint8_t>(
          (static_cast<uint64_t>(len) >> (i * kBitsPerByte)) & kByteMask));
    }
  }
  if (masked) {
    thread_local std::mt19937 rng{kWsMaskPrngSeed};
    const uint32_t m = rng();
    const uint8_t mask[kWsMaskKeyBytes] = {
        static_cast<uint8_t>((m >> (3u * kBitsPerByte)) & kByteMask),
        static_cast<uint8_t>((m >> (2u * kBitsPerByte)) & kByteMask),
        static_cast<uint8_t>((m >> kBitsPerByte) & kByteMask),
        static_cast<uint8_t>(m & kByteMask),
    };
    out.insert(out.end(), mask, mask + kWsMaskKeyBytes);
    const size_t base = out.size();
    out.resize(base + len);
    for (size_t i = 0; i < len; ++i) {
      out[base + i] = payload[i] ^ mask[i & kWsMaskIndexMask];
    }
  } else if (len > 0) {
    out.insert(out.end(), payload, payload + len);
  }
  return out;
}

bool TryDecodeWsFrame(std::vector<uint8_t>& buffer, WsFrame& out) {
  if (buffer.size() < kWsMinHeaderBytes) return false;
  const uint8_t b0 = buffer[0];
  const uint8_t b1 = buffer[1];
  const bool masked = (b1 & kWsMaskBit) != 0;
  uint64_t plen = b1 & kWsPayloadLenMask;
  size_t off = kWsMinHeaderBytes;
  if (plen == kWsExtendedLen16Marker) {
    if (buffer.size() - off < sizeof(uint16_t)) return false;
    plen = (static_cast<uint64_t>(buffer[off]) << kBitsPerByte) | buffer[off + 1];
    off += sizeof(uint16_t);
  } else if (plen == kWsExtendedLen64Marker) {
    if (buffer.size() - off < sizeof(uint64_t)) return false;
    plen = 0;
    for (size_t i = 0; i < sizeof(uint64_t); ++i) {
      plen = (plen << kBitsPerByte) | buffer[off + i];
    }
    off += sizeof(uint64_t);
  }
  if (plen > kMaxWsPayloadBytes) {
    buffer.clear();
    return false;
  }
  uint8_t mask[kWsMaskKeyBytes] = {0, 0, 0, 0};
  if (masked) {
    if (buffer.size() - off < kWsMaskKeyBytes) return false;
    std::memcpy(mask, buffer.data() + off, kWsMaskKeyBytes);
    off += kWsMaskKeyBytes;
  }
  if (off > buffer.size() || plen > buffer.size() - off) return false;

  const size_t payload_len = static_cast<size_t>(plen);
  out.fin = (b0 & kWsFinBit) != 0;
  out.opcode = static_cast<WsOpcode>(b0 & kWsOpcodeMask);
  out.payload.resize(payload_len);
  for (size_t i = 0; i < payload_len; ++i) {
    out.payload[i] =
        masked ? (buffer[off + i] ^ mask[i & kWsMaskIndexMask]) : buffer[off + i];
  }
  buffer.erase(buffer.begin(),
               buffer.begin() + static_cast<std::ptrdiff_t>(off + payload_len));
  return true;
}

}  // namespace vision::nt4
