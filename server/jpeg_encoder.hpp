#pragma once

#include <cstdint>
#include <vector>

namespace vision::server {

// JPEG encoder quality clamp bounds shared across macOS ImageIO, portable
// baseline encoder, and runtime WebSocket stream delivery.
inline constexpr int kMinJpegQuality = 10;
inline constexpr int kMaxJpegQuality = 100;

// Encodes a tightly packed 8-bit grayscale image (width * height bytes) into
// standard baseline JPEG bytes (SOI 0xFF 0xD8 .. EOI 0xFF 0xD9).
// quality is clamped to [kMinJpegQuality, kMaxJpegQuality].
// Uses native ImageIO/CoreGraphics on macOS and a portable baseline encoder on
// non-macOS platforms (zero third-party dependencies).
bool EncodeGray8Jpeg(const uint8_t* gray, uint32_t width, uint32_t height,
                     int quality, std::vector<uint8_t>& out);

}  // namespace vision::server
