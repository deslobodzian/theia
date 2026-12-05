#import <Foundation/Foundation.h>

#include "core/system_health.hpp"

namespace vision {

ThermalState QueryPlatformThermalState() noexcept {
  @autoreleasepool {
    const NSProcessInfoThermalState state =
        [[NSProcessInfo processInfo] thermalState];
    switch (state) {
      case NSProcessInfoThermalStateNominal:
        return ThermalState::kNominal;
      case NSProcessInfoThermalStateFair:
        return ThermalState::kFair;
      case NSProcessInfoThermalStateSerious:
        return ThermalState::kSerious;
      case NSProcessInfoThermalStateCritical:
        return ThermalState::kCritical;
    }
    return ThermalState::kNominal;
  }
}

}  // namespace vision
