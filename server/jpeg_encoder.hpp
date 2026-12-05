#pragma once

#include <cstdint>
#include <vector>

namespace vision::server {

// Encodes a tightly packed 8-bit grayscale image (width * height bytes) into
// standard baseline JPEG bytes (SOI 0xFF 0xD8 .. EOI 0xFF 0xD9).
// quality is clamped to [10, 100].
// Uses native ImageIO/CoreGraphics on macOS and a portable baseline encoder on
// non-macOS platforms (zero third-party dependencies).
bool EncodeGray8Jpeg(const uint8_t* gray, uint32_t width, uint32_t height,
                     int quality, std::vector<uint8_t>& out);

}  // namespace vision::server
