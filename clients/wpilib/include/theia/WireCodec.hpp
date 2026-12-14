#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace theia {

// Default NT4 table prefix published by the Theia vision coprocessor.
inline constexpr std::string_view kDefaultTablePrefix = "/vision";
// Fallback NT4 topic segment when a raw camera name contains no valid characters.
inline constexpr std::string_view kDefaultCameraTopicSlug = "camera";

namespace detail {

inline constexpr unsigned kBitsPerByte = 8u;
inline constexpr uint8_t kByteMask = 0xFFu;

}  // namespace detail

// Endian-safe little-endian fixed-width binary codecs for WPILib NT4 structs.
constexpr void WriteLeU32(uint8_t* dst, uint32_t value) noexcept {
  for (size_t i = 0; i < sizeof(uint32_t); ++i) {
    dst[i] = static_cast<uint8_t>((value >> (i * detail::kBitsPerByte)) &
                                  detail::kByteMask);
  }
}

constexpr uint32_t ReadLeU32(const uint8_t* src) noexcept {
  uint32_t value = 0;
  for (size_t i = 0; i < sizeof(uint32_t); ++i) {
    value |= static_cast<uint32_t>(src[i]) << (i * detail::kBitsPerByte);
  }
  return value;
}

constexpr void WriteLeI32(uint8_t* dst, int32_t value) noexcept {
  WriteLeU32(dst, std::bit_cast<uint32_t>(value));
}

constexpr int32_t ReadLeI32(const uint8_t* src) noexcept {
  return std::bit_cast<int32_t>(ReadLeU32(src));
}

constexpr void WriteLeU64(uint8_t* dst, uint64_t value) noexcept {
  for (size_t i = 0; i < sizeof(uint64_t); ++i) {
    dst[i] = static_cast<uint8_t>((value >> (i * detail::kBitsPerByte)) &
                                  detail::kByteMask);
  }
}

constexpr uint64_t ReadLeU64(const uint8_t* src) noexcept {
  uint64_t value = 0;
  for (size_t i = 0; i < sizeof(uint64_t); ++i) {
    value |= static_cast<uint64_t>(src[i]) << (i * detail::kBitsPerByte);
  }
  return value;
}

constexpr void WriteLeI64(uint8_t* dst, int64_t value) noexcept {
  WriteLeU64(dst, std::bit_cast<uint64_t>(value));
}

constexpr int64_t ReadLeI64(const uint8_t* src) noexcept {
  return std::bit_cast<int64_t>(ReadLeU64(src));
}

constexpr void WriteLeDouble(uint8_t* dst, double value) noexcept {
  WriteLeU64(dst, std::bit_cast<uint64_t>(value));
}

constexpr double ReadLeDouble(const uint8_t* src) noexcept {
  return std::bit_cast<double>(ReadLeU64(src));
}

// Normalizes an NT4 table prefix to have a single leading '/' and no trailing
// '/'. Empty or slash-only inputs fall back to kDefaultTablePrefix ("/vision").
inline std::string NormalizeTablePrefix(std::string_view prefix) {
  while (!prefix.empty() && prefix.front() == '/') {
    prefix.remove_prefix(1);
  }
  while (!prefix.empty() && prefix.back() == '/') {
    prefix.remove_suffix(1);
  }
  if (prefix.empty()) {
    return std::string(kDefaultTablePrefix);
  }
  std::string out;
  out.reserve(prefix.size() + 1);
  out.push_back('/');
  out.append(prefix);
  return out;
}

// Sanitizes a camera name into the exact NT4 topic segment used by Theia:
// retains [a-zA-Z0-9_-], collapses runs of other characters into a single '_',
// trims trailing '_', and falls back to "camera" if empty.
inline std::string SanitizeTopicSegment(std::string_view raw) {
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
  while (!out.empty() && out.back() == '_') {
    out.pop_back();
  }
  return out.empty() ? std::string(kDefaultCameraTopicSlug) : out;
}

// Lowercases ASCII A-Z characters without locale dependency (used for hex
// field layout hash normalization).
inline std::string ToLowerAscii(std::string_view input) {
  std::string out(input);
  for (char& ch : out) {
    if (ch >= 'A' && ch <= 'Z') {
      ch = static_cast<char>(ch - 'A' + 'a');
    }
  }
  return out;
}

}  // namespace theia
