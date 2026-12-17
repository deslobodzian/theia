#pragma once

#include <memory>

#include "core/ml_backend.hpp"

namespace vision {

// Returns true when running on macOS with the native CoreML ObjC++ backend
// linked in.
bool IsCoreMlBackendAvailable() noexcept;

// Creates a CoreML MlTensorSession (native Apple Silicon ANE/GPU/CPU on macOS,
// fail-closed unavailable stub on non-macOS platforms).
std::unique_ptr<MlTensorSession> CreateCoreMlTensorSession();

}  // namespace vision
