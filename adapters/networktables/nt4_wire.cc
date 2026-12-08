#include "adapters/networktables/nt4_wire.hpp"

#include <algorithm>
#include <cstring>
#include <random>

namespace vision::nt4 {
namespace {

// Self-contained RFC 3174 SHA-1 for RFC 6455 Sec-WebSocket-Accept.
std::array<uint8_t, 20> Sha1(const uint8_t* data, size_t len) {
  auto rol = [](uint32_t v, unsigned bits) noexcept -> uint32_t {
    return (v << bits) | (v >> (32u - bits));
  };

  uint32_t h0 = 0x67452301u;
  uint32_t h1 = 0xEFCDAB89u;
  uint32_t h2 = 0x98BADCFEu;
  uint32_t h3 = 0x10325476u;
  uint32_t h4 = 0xC3D2E1F0u;

  const uint64_t bit_len = static_cast<uint64_t>(len) * 8ULL;
  std::vector<uint8_t> msg(data, data + len);
  msg.push_back(0x80u);
  while ((msg.size() % 64u) != 56u) msg.push_back(0x00u);
  for (int i = 7; i >= 0; --i) {
    msg.push_back(static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu));
  }

  for (size_t offset = 0; offset < msg.size(); offset += 64u) {
    uint32_t w[80];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<uint32_t>(msg[offset + i * 4 + 0]) << 24) |
             (static_cast<uint32_t>(msg[offset + i * 4 + 1]) << 16) |
             (static_cast<uint32_t>(msg[offset + i * 4 + 2]) << 8) |
             (static_cast<uint32_t>(msg[offset + i * 4 + 3]));
    }
    for (int i = 16; i < 80; ++i) {
      w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
    }

    uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
    for (int i = 0; i < 80; ++i) {
      uint32_t f = 0, k = 0;
      if (i < 20) {
        f = (b & c) | ((~b) & d);
        k = 0x5A827999u;
      } else if (i < 40) {
        f = b ^ c ^ d;
        k = 0x6ED9EBA1u;
      } else if (i < 60) {
        f = (b & c) | (b & d) | (c & d);
        k = 0x8F1BBCDCu;
      } else {
        f = b ^ c ^ d;
        k = 0xCA62C1D6u;
      }
      const uint32_t temp = rol(a, 5) + f + e + k + w[i];
      e = d;
      d = c;
      c = rol(b, 30);
      b = a;
      a = temp;
    }
    h0 += a;
    h1 += b;
    h2 += c;
    h3 += d;
    h4 += e;
  }

  std::array<uint8_t, 20> digest{};
  const uint32_t hs[5] = {h0, h1, h2, h3, h4};
  for (int i = 0; i < 5; ++i) {
    digest[i * 4 + 0] = static_cast<uint8_t>((hs[i] >> 24) & 0xFFu);
    digest[i * 4 + 1] = static_cast<uint8_t>((hs[i] >> 16) & 0xFFu);
    digest[i * 4 + 2] = static_cast<uint8_t>((hs[i] >> 8) & 0xFFu);
    digest[i * 4 + 3] = static_cast<uint8_t>(hs[i] & 0xFFu);
  }
  return digest;
}

void AppendLeDouble(std::vector<uint8_t>& out, double v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu));
  }
}

double ReadLeDouble(const uint8_t* p) {
  uint64_t bits = 0;
  for (int i = 0; i < 8; ++i) {
    bits |= static_cast<uint64_t>(p[i]) << (i * 8);
  }
  double v = 0.0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

void AppendLeI64(std::vector<uint8_t>& out, int64_t v) {
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (int i = 0; i < 8; ++i) {
    out.push_back(static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu));
  }
}

int64_t ReadLeI64(const uint8_t* p) {
  uint64_t bits = 0;
  for (int i = 0; i < 8; ++i) {
    bits |= static_cast<uint64_t>(p[i]) << (i * 8);
  }
  int64_t v = 0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

void AppendLeI32(std::vector<uint8_t>& out, int32_t v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  for (int i = 0; i < 4; ++i) {
    out.push_back(static_cast<uint8_t>((bits >> (i * 8)) & 0xFFu));
  }
}

int32_t ReadLeI32(const uint8_t* p) {
  uint32_t bits = 0;
  for (int i = 0; i < 4; ++i) {
    bits |= static_cast<uint32_t>(p[i]) << (i * 8);
  }
  int32_t v = 0;
  std::memcpy(&v, &bits, sizeof(v));
  return v;
}

// MessagePack big-endian helpers
void MpWriteU16(std::vector<uint8_t>& out, uint16_t v) {
  out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFu));
  out.push_back(static_cast<uint8_t>(v & 0xFFu));
}
void MpWriteU32(std::vector<uint8_t>& out, uint32_t v) {
  for (int i = 3; i >= 0; --i) {
    out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
  }
}
void MpWriteU64(std::vector<uint8_t>& out, uint64_t v) {
  for (int i = 7; i >= 0; --i) {
    out.push_back(static_cast<uint8_t>((v >> (i * 8)) & 0xFFu));
  }
}

void MpWriteInt(std::vector<uint8_t>& out, int64_t v) {
  if (v >= 0 && v <= 127) {
    out.push_back(static_cast<uint8_t>(v));
  } else if (v < 0 && v >= -32) {
    out.push_back(static_cast<uint8_t>(static_cast<int8_t>(v)));
  } else if (v >= 0) {
    if (v <= 0xFF) {
      out.push_back(0xCCu);
      out.push_back(static_cast<uint8_t>(v));
    } else if (v <= 0xFFFF) {
      out.push_back(0xCDu);
      MpWriteU16(out, static_cast<uint16_t>(v));
    } else if (v <= 0xFFFFFFFFLL) {
      out.push_back(0xCEu);
      MpWriteU32(out, static_cast<uint32_t>(v));
    } else {
      out.push_back(0xCFu);
      MpWriteU64(out, static_cast<uint64_t>(v));
    }
  } else {
    if (v >= -128) {
      out.push_back(0xD0u);
      out.push_back(static_cast<uint8_t>(static_cast<int8_t>(v)));
    } else if (v >= -32768) {
      out.push_back(0xD1u);
      MpWriteU16(out, static_cast<uint16_t>(static_cast<int16_t>(v)));
    } else if (v >= INT32_MIN) {
      out.push_back(0xD2u);
      MpWriteU32(out, static_cast<uint32_t>(static_cast<int32_t>(v)));
    } else {
      out.push_back(0xD3u);
      MpWriteU64(out, static_cast<uint64_t>(v));
    }
  }
}

void MpWriteDouble(std::vector<uint8_t>& out, double v) {
  out.push_back(0xCBu);
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  MpWriteU64(out, bits);
}

void MpWriteFloat(std::vector<uint8_t>& out, float v) {
  out.push_back(0xCAu);
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  MpWriteU32(out, bits);
}

void MpWriteString(std::vector<uint8_t>& out, const std::string& s) {
  const size_t n = s.size();
  if (n <= 31) {
    out.push_back(static_cast<uint8_t>(0xA0u | n));
  } else if (n <= 0xFF) {
    out.push_back(0xD9u);
    out.push_back(static_cast<uint8_t>(n));
  } else if (n <= 0xFFFF) {
    out.push_back(0xDAu);
    MpWriteU16(out, static_cast<uint16_t>(n));
  } else {
    out.push_back(0xDBu);
    MpWriteU32(out, static_cast<uint32_t>(n));
  }
  out.insert(out.end(), s.begin(), s.end());
}

void MpWriteBin(std::vector<uint8_t>& out, const std::vector<uint8_t>& b) {
  const size_t n = b.size();
  if (n <= 0xFF) {
    out.push_back(0xC4u);
    out.push_back(static_cast<uint8_t>(n));
  } else if (n <= 0xFFFF) {
    out.push_back(0xC5u);
    MpWriteU16(out, static_cast<uint16_t>(n));
  } else {
    out.push_back(0xC6u);
    MpWriteU32(out, static_cast<uint32_t>(n));
  }
  out.insert(out.end(), b.begin(), b.end());
}

void MpWriteArrayHeader(std::vector<uint8_t>& out, size_t n) {
  if (n <= 15) {
    out.push_back(static_cast<uint8_t>(0x90u | n));
  } else if (n <= 0xFFFF) {
    out.push_back(0xDCu);
    MpWriteU16(out, static_cast<uint16_t>(n));
  } else {
    out.push_back(0xDDu);
    MpWriteU32(out, static_cast<uint32_t>(n));
  }
}

}  // namespace

bool MpReader::ReadArrayLen(size_t& n) {
  if (!Has(1)) return false;
  const uint8_t b = U8();
  if ((b & 0xF0u) == 0x90u) {
    n = b & 0x0Fu;
    return true;
  }
  if (b == 0xDCu && Has(2)) {
    n = U16();
    return true;
  }
  if (b == 0xDDu && Has(4)) {
    n = U32();
    return true;
  }
  return false;
}

bool MpReader::ReadInt(int64_t& out) {
  if (!Has(1)) return false;
  const uint8_t b = U8();
  if (b <= 0x7Fu) {
    out = b;
    return true;
  }
  if (b >= 0xE0u) {
    out = static_cast<int8_t>(b);
    return true;
  }
  switch (b) {
    case 0xCCu:
      if (!Has(1)) return false;
      out = U8();
      return true;
    case 0xCDu:
      if (!Has(2)) return false;
      out = U16();
      return true;
    case 0xCEu:
      if (!Has(4)) return false;
      out = U32();
      return true;
    case 0xCFu:
      if (!Has(8)) return false;
      out = static_cast<int64_t>(U64());
      return true;
    case 0xD0u:
      if (!Has(1)) return false;
      out = static_cast<int8_t>(U8());
      return true;
    case 0xD1u:
      if (!Has(2)) return false;
      out = static_cast<int16_t>(U16());
      return true;
    case 0xD2u:
      if (!Has(4)) return false;
      out = static_cast<int32_t>(U32());
      return true;
    case 0xD3u:
      if (!Has(8)) return false;
      out = static_cast<int64_t>(U64());
      return true;
    default:
      return false;
  }
}

bool MpReader::ReadDouble(double& out) {
  if (!Has(1)) return false;
  const uint8_t b = data[pos];
  if (b == 0xCBu) {
    pos++;
    if (!Has(8)) return false;
    const uint64_t bits = U64();
    std::memcpy(&out, &bits, sizeof(out));
    return true;
  }
  if (b == 0xCAu) {
    pos++;
    if (!Has(4)) return false;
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
  if ((b & 0xE0u) == 0xA0u) {
    n = b & 0x1Fu;
  } else if (b == 0xD9u && Has(1)) {
    n = U8();
  } else if (b == 0xDAu && Has(2)) {
    n = U16();
  } else if (b == 0xDBu && Has(4)) {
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
  if (b == 0xC2u) {
    pos++;
    out = false;
    return true;
  }
  if (b == 0xC3u) {
    pos++;
    out = true;
    return true;
  }
  if (b == 0xCBu) {
    double d = 0.0;
    if (!ReadDouble(d)) return false;
    out = d;
    return true;
  }
  if (b == 0xCAu) {
    pos++;
    if (!Has(4)) return false;
    const uint32_t bits = U32();
    float f = 0.0f;
    std::memcpy(&f, &bits, sizeof(f));
    out = f;
    return true;
  }
  if ((b & 0xE0u) == 0xA0u || b == 0xD9u || b == 0xDAu || b == 0xDBu) {
    std::string s;
    if (!ReadString(s)) return false;
    out = std::move(s);
    return true;
  }
  if (b == 0xC4u || b == 0xC5u || b == 0xC6u) {
    pos++;
    size_t n = 0;
    if (b == 0xC4u && Has(1)) {
      n = U8();
    } else if (b == 0xC5u && Has(2)) {
      n = U16();
    } else if (b == 0xC6u && Has(4)) {
      n = U32();
    } else {
      return false;
    }
    if (!Has(n)) return false;
    std::vector<uint8_t> bin(data + pos, data + pos + n);
    pos += n;
    out = std::move(bin);
    return true;
  }
  if ((b & 0xF0u) == 0x90u || b == 0xDCu || b == 0xDDu) {
    size_t n = 0;
    if (!ReadArrayLen(n)) return false;
    if (n == 0) {
      if (hint_type_id == static_cast<int32_t>(Nt4TypeId::kStringArray)) {
        out = std::vector<std::string>{};
      } else if (hint_type_id == static_cast<int32_t>(Nt4TypeId::kIntArray)) {
        out = std::vector<int64_t>{};
      } else {
        out = std::vector<double>{};
      }
      return true;
    }
    if (!Has(n)) return false;
    const uint8_t elem0 = data[pos];
    if ((elem0 & 0xE0u) == 0xA0u || elem0 == 0xD9u || elem0 == 0xDAu ||
        elem0 == 0xDBu) {
      std::vector<std::string> sarr;
      sarr.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        std::string elem;
        if (!ReadString(elem)) return false;
        sarr.push_back(std::move(elem));
      }
      out = std::move(sarr);
      return true;
    }
    if (elem0 == 0xCBu || elem0 == 0xCAu) {
      std::vector<double> arr;
      arr.reserve(n);
      for (size_t i = 0; i < n; ++i) {
        double elem = 0.0;
        if (!ReadDouble(elem)) return false;
        arr.push_back(elem);
      }
      out = std::move(arr);
      return true;
    }
    std::vector<int64_t> iarr;
    iarr.reserve(n);
    for (size_t i = 0; i < n; ++i) {
      int64_t elem = 0;
      if (!ReadInt(elem)) return false;
      iarr.push_back(elem);
    }
    out = std::move(iarr);
    return true;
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
  out.reserve(((len + 2) / 3) * 4);
  for (size_t i = 0; i < len; i += 3) {
    const uint32_t b0 = data[i];
    const uint32_t b1 = (i + 1 < len) ? data[i + 1] : 0u;
    const uint32_t b2 = (i + 2 < len) ? data[i + 2] : 0u;
    const uint32_t triple = (b0 << 16) | (b1 << 8) | b2;
    out.push_back(kTab[(triple >> 18) & 0x3Fu]);
    out.push_back(kTab[(triple >> 12) & 0x3Fu]);
    out.push_back((i + 1 < len) ? kTab[(triple >> 6) & 0x3Fu] : '=');
    out.push_back((i + 2 < len) ? kTab[triple & 0x3Fu] : '=');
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
  if (team_number <= 0) return "127.0.0.1";
  const int hi = team_number / 100;
  const int lo = team_number % 100;
  return "10." + std::to_string(hi) + "." + std::to_string(lo) + ".2";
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
  out.reserve(8);
  AppendLeDouble(out, yaw_rad);
  return out;
}

std::optional<double> DecodeWpilibRotation2dStruct(const uint8_t* data,
                                                   size_t len) {
  if (!data || len < 8) return std::nullopt;
  return ReadLeDouble(data);
}

std::vector<uint8_t> EncodeWpilibPose2dStruct(const Pose2d& p) {
  std::vector<uint8_t> out;
  out.reserve(24);
  AppendLeDouble(out, p.x_m);
  AppendLeDouble(out, p.y_m);
  AppendLeDouble(out, p.yaw_rad);
  return out;
}

std::vector<uint8_t> EncodeWpilibPose3dStruct(const Pose3d& p) {
  std::vector<uint8_t> out;
  out.reserve(56);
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
  if (!data || len < 24) return std::nullopt;
  return Pose2d{ReadLeDouble(data + 0), ReadLeDouble(data + 8),
                ReadLeDouble(data + 16)};
}

std::optional<Pose3d> DecodeWpilibPose3dStruct(const uint8_t* data, size_t len) {
  if (!data || len < 56) return std::nullopt;
  return Pose3d{ReadLeDouble(data + 0),  ReadLeDouble(data + 8),
                ReadLeDouble(data + 16), ReadLeDouble(data + 24),
                ReadLeDouble(data + 32), ReadLeDouble(data + 40),
                ReadLeDouble(data + 48)};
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
  if (!data || len < kVisionObservationWireBytes) return std::nullopt;
  VisionObservationWire obs;
  obs.capture_time_us = ReadLeI64(data + kVisionObservationCaptureTimeOffset);
  obs.pose_x_m = ReadLeDouble(data + kVisionObservationPoseOffset + 0);
  obs.pose_y_m = ReadLeDouble(data + kVisionObservationPoseOffset + 8);
  obs.pose_z_m = ReadLeDouble(data + kVisionObservationPoseOffset + 16);
  obs.pose_qw = ReadLeDouble(data + kVisionObservationPoseOffset + 24);
  obs.pose_qx = ReadLeDouble(data + kVisionObservationPoseOffset + 32);
  obs.pose_qy = ReadLeDouble(data + kVisionObservationPoseOffset + 40);
  obs.pose_qz = ReadLeDouble(data + kVisionObservationPoseOffset + 48);
  obs.std_x_m = ReadLeDouble(data + kVisionObservationStdDevsOffset + 0);
  obs.std_y_m = ReadLeDouble(data + kVisionObservationStdDevsOffset + 8);
  obs.std_yaw_rad = ReadLeDouble(data + kVisionObservationStdDevsOffset + 16);
  obs.ambiguity = ReadLeDouble(data + kVisionObservationAmbiguityOffset);
  obs.tag_count = ReadLeI32(data + kVisionObservationTagCountOffset);
  for (size_t i = 0; i < kVisionObservationMaxTags; ++i) {
    obs.tag_ids[i] = ReadLeI32(
        data + kVisionObservationTagIdsOffset + i * sizeof(int32_t));
  }
  obs.valid = (data[kVisionObservationValidOffset] != 0);
  obs.source = static_cast<ObservationSource>(
      data[kVisionObservationSourceOffset]);
  return obs;
}

std::vector<uint8_t> EncodeNt4DataFrame(const Nt4BinaryFrame& frame) {
  std::vector<uint8_t> out;
  out.reserve(64);
  MpWriteArrayHeader(out, 4);
  MpWriteInt(out, frame.topic_id);
  MpWriteInt(out, frame.timestamp_us);
  MpWriteInt(out, frame.type_id);
  std::visit(
      [&](const auto& val) {
        using T = std::decay_t<decltype(val)>;
        if constexpr (std::is_same_v<T, bool>) {
          out.push_back(val ? 0xC3u : 0xC2u);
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
  while (r.pos < r.len) {
    size_t arr_len = 0;
    if (!r.ReadArrayLen(arr_len) || arr_len != 4) return false;
    Nt4BinaryFrame f;
    int64_t type_id = 0;
    if (!r.ReadInt(f.topic_id) || !r.ReadInt(f.timestamp_us) ||
        !r.ReadInt(type_id) ||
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
  out.reserve(len + 14);
  out.push_back(static_cast<uint8_t>(0x80u | static_cast<uint8_t>(opcode)));
  const uint8_t mask_bit = masked ? 0x80u : 0x00u;
  if (len <= 125) {
    out.push_back(static_cast<uint8_t>(mask_bit | len));
  } else if (len <= 0xFFFF) {
    out.push_back(static_cast<uint8_t>(mask_bit | 126u));
    out.push_back(static_cast<uint8_t>((len >> 8) & 0xFFu));
    out.push_back(static_cast<uint8_t>(len & 0xFFu));
  } else {
    out.push_back(static_cast<uint8_t>(mask_bit | 127u));
    for (int i = 7; i >= 0; --i) {
      out.push_back(static_cast<uint8_t>((static_cast<uint64_t>(len) >> (i * 8)) & 0xFFu));
    }
  }
  if (masked) {
    thread_local std::mt19937 rng{0x5A17BEEFu};
    const uint32_t m = rng();
    const uint8_t mask[4] = {
        static_cast<uint8_t>((m >> 24) & 0xFFu),
        static_cast<uint8_t>((m >> 16) & 0xFFu),
        static_cast<uint8_t>((m >> 8) & 0xFFu),
        static_cast<uint8_t>(m & 0xFFu),
    };
    out.insert(out.end(), mask, mask + 4);
    const size_t base = out.size();
    out.resize(base + len);
    for (size_t i = 0; i < len; ++i) {
      out[base + i] = payload[i] ^ mask[i & 3u];
    }
  } else if (len > 0) {
    out.insert(out.end(), payload, payload + len);
  }
  return out;
}

bool TryDecodeWsFrame(std::vector<uint8_t>& buffer, WsFrame& out) {
  if (buffer.size() < 2) return false;
  const uint8_t b0 = buffer[0];
  const uint8_t b1 = buffer[1];
  const bool masked = (b1 & 0x80u) != 0;
  uint64_t plen = b1 & 0x7Fu;
  size_t off = 2;
  if (plen == 126) {
    if (buffer.size() - off < 2) return false;
    plen = (static_cast<uint64_t>(buffer[off]) << 8) | buffer[off + 1];
    off += 2;
  } else if (plen == 127) {
    if (buffer.size() - off < 8) return false;
    plen = 0;
    for (int i = 0; i < 8; ++i) plen = (plen << 8) | buffer[off + i];
    off += 8;
  }
  if (plen > kMaxWsPayloadBytes) {
    buffer.clear();
    return false;
  }
  uint8_t mask[4] = {0, 0, 0, 0};
  if (masked) {
    if (buffer.size() - off < 4) return false;
    std::memcpy(mask, buffer.data() + off, 4);
    off += 4;
  }
  if (off > buffer.size() || plen > buffer.size() - off) return false;

  const size_t payload_len = static_cast<size_t>(plen);
  out.fin = (b0 & 0x80u) != 0;
  out.opcode = static_cast<WsOpcode>(b0 & 0x0Fu);
  out.payload.resize(payload_len);
  for (size_t i = 0; i < payload_len; ++i) {
    out.payload[i] = masked ? (buffer[off + i] ^ mask[i & 3u]) : buffer[off + i];
  }
  buffer.erase(buffer.begin(),
               buffer.begin() + static_cast<std::ptrdiff_t>(off + payload_len));
  return true;
}

}  // namespace vision::nt4
