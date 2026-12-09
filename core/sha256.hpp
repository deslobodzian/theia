#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace vision {

// RFC 6234 SHA-256 digest and block layout sizes.
inline constexpr size_t kSha256DigestBytes = 32;
inline constexpr size_t kSha256HexLength = kSha256DigestBytes * 2;
inline constexpr size_t kSha256BlockBytes = 64;

// RFC 6234 incremental SHA-256 hasher (zero external dependencies).
class Sha256State {
 public:
  void Update(const uint8_t* data, size_t len) noexcept;
  void Update(std::string_view data) noexcept;
  std::array<uint8_t, kSha256DigestBytes> Finalize() noexcept;

 private:
  void Compress(const uint8_t* block) noexcept;

  uint64_t total_bytes_{0};
  uint32_t buf_len_{0};
  uint8_t buf_[kSha256BlockBytes]{};
  uint32_t h_[8]{
      0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
      0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u,
  };
};

// Returns lowercase 64-character hex SHA-256 digest of `data[0..len)`.
std::string Sha256Hex(const uint8_t* data, size_t len);
std::string Sha256Hex(std::string_view data);

}  // namespace vision
