#include "core/sha256.hpp"

#include <algorithm>
#include <cstring>

namespace vision {
namespace {

inline uint32_t Ror(uint32_t v, unsigned n) noexcept {
  return (v >> n) | (v << (32u - n));
}

}  // namespace

void Sha256State::Update(const uint8_t* data, size_t len) noexcept {
  if (!data || len == 0) return;
  total_bytes_ += len;
  size_t i = 0;
  if (buf_len_ > 0) {
    const size_t take = std::min(len, static_cast<size_t>(64u - buf_len_));
    std::memcpy(buf_ + buf_len_, data, take);
    buf_len_ += static_cast<uint32_t>(take);
    i += take;
    if (buf_len_ == 64u) {
      Compress(buf_);
      buf_len_ = 0;
    }
  }
  while (i + 64u <= len) {
    Compress(data + i);
    i += 64u;
  }
  if (i < len) {
    buf_len_ = static_cast<uint32_t>(len - i);
    std::memcpy(buf_, data + i, buf_len_);
  }
}

void Sha256State::Update(std::string_view data) noexcept {
  Update(reinterpret_cast<const uint8_t*>(data.data()), data.size());
}

std::array<uint8_t, kSha256DigestBytes> Sha256State::Finalize() noexcept {
  const uint64_t bit_len = total_bytes_ * 8ULL;
  buf_[buf_len_++] = 0x80u;
  constexpr uint32_t kPadThresholdBytes = 56u;
  if (buf_len_ > kPadThresholdBytes) {
    while (buf_len_ < kSha256BlockBytes) buf_[buf_len_++] = 0x00u;
    Compress(buf_);
    buf_len_ = 0;
  }
  while (buf_len_ < kPadThresholdBytes) buf_[buf_len_++] = 0x00u;
  for (int i = 7; i >= 0; --i) {
    buf_[buf_len_++] = static_cast<uint8_t>((bit_len >> (i * 8)) & 0xFFu);
  }
  Compress(buf_);

  std::array<uint8_t, kSha256DigestBytes> out{};
  for (int i = 0; i < 8; ++i) {
    out[static_cast<size_t>(i * 4 + 0)] =
        static_cast<uint8_t>((h_[i] >> 24) & 0xFFu);
    out[static_cast<size_t>(i * 4 + 1)] =
        static_cast<uint8_t>((h_[i] >> 16) & 0xFFu);
    out[static_cast<size_t>(i * 4 + 2)] =
        static_cast<uint8_t>((h_[i] >> 8) & 0xFFu);
    out[static_cast<size_t>(i * 4 + 3)] =
        static_cast<uint8_t>(h_[i] & 0xFFu);
  }
  return out;
}

void Sha256State::Compress(const uint8_t* block) noexcept {
  static constexpr uint32_t kK[64] = {
      0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu,
      0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u,
      0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u,
      0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu,
      0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau, 0x983e5152u,
      0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u,
      0x06ca6351u, 0x14292967u, 0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu,
      0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
      0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u,
      0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u,
      0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
      0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u,
      0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
  };
  uint32_t w[64]{};
  for (int i = 0; i < 16; ++i) {
    w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
           (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
           (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
           static_cast<uint32_t>(block[i * 4 + 3]);
  }
  for (int i = 16; i < 64; ++i) {
    const uint32_t s0 =
        Ror(w[i - 15], 7) ^ Ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
    const uint32_t s1 =
        Ror(w[i - 2], 17) ^ Ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
    w[i] = w[i - 16] + s0 + w[i - 7] + s1;
  }
  uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
  uint32_t e = h_[4], f = h_[5], g = h_[6], h = h_[7];
  for (int i = 0; i < 64; ++i) {
    const uint32_t S1 = Ror(e, 6) ^ Ror(e, 11) ^ Ror(e, 25);
    const uint32_t ch = (e & f) ^ ((~e) & g);
    const uint32_t temp1 = h + S1 + ch + kK[i] + w[i];
    const uint32_t S0 = Ror(a, 2) ^ Ror(a, 13) ^ Ror(a, 22);
    const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
    const uint32_t temp2 = S0 + maj;
    h = g;
    g = f;
    f = e;
    e = d + temp1;
    d = c;
    c = b;
    b = a;
    a = temp1 + temp2;
  }
  h_[0] += a;
  h_[1] += b;
  h_[2] += c;
  h_[3] += d;
  h_[4] += e;
  h_[5] += f;
  h_[6] += g;
  h_[7] += h;
}

std::string Sha256Hex(const uint8_t* data, size_t len) {
  Sha256State st;
  st.Update(data, len);
  const auto digest = st.Finalize();
  static constexpr char kHex[] = "0123456789abcdef";
  std::string out(kSha256HexLength, '0');
  for (size_t i = 0; i < kSha256DigestBytes; ++i) {
    out[i * 2 + 0] = kHex[(digest[i] >> 4) & 0x0Fu];
    out[i * 2 + 1] = kHex[digest[i] & 0x0Fu];
  }
  return out;
}

std::string Sha256Hex(std::string_view data) {
  return Sha256Hex(reinterpret_cast<const uint8_t*>(data.data()), data.size());
}

}  // namespace vision
