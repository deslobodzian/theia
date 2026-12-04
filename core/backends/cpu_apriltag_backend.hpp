#pragma once

#include <memory>

#include "core/detector.hpp"

namespace vision {

// Cross-platform CPU AprilTag 3.4.5 detector backend (Linux + macOS fallback).
std::shared_ptr<DetectorBackend> CreateCpuAprilTagBackend(
    const DetectorSettings& settings, ThreadInitHook on_thread_start = {});

}  // namespace vision
