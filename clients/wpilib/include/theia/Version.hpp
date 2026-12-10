#pragma once

#include <cstdint>
#include <string_view>

namespace theia {

// Semantic version of the header-only WPILib 2027 C++23 TheiaLib client.
inline constexpr int kVersionMajor = 2027;
inline constexpr int kVersionMinor = 0;
inline constexpr int kVersionPatch = 1;
inline constexpr std::string_view kVersionString = "2027.0.1";

// Packed NT4 VisionObservation struct wire protocol version (134 bytes LE).
inline constexpr uint32_t kWireProtocolVersion = 1u;

}  // namespace theia
