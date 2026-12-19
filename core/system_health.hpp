#pragma once

#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

#include "core/time.hpp"

namespace vision {

inline constexpr double kRecentOsRebootThresholdS = 180.0;
inline constexpr double kRecentProcessRestartThresholdS = 30.0;

// Linux sysfs thermal_zone0 temperature cutoffs (degrees Celsius).
inline constexpr double kThermalFairTempC = 70.0;
inline constexpr double kThermalSeriousTempC = 80.0;
inline constexpr double kThermalCriticalTempC = 90.0;

// Default simulated fault-injection reboot uptimes (seconds).
inline constexpr double kDefaultSimulatedOsUptimeS = 18.0;
inline constexpr double kDefaultSimulatedProcessUptimeS = 4.0;

enum class ThermalState : uint32_t {
  kNominal = 0,
  kFair = 1,
  kSerious = 2,
  kCritical = 3,
};

constexpr std::string_view ThermalStateToString(ThermalState state) noexcept {
  switch (state) {
    case ThermalState::kNominal:
      return "Nominal";
    case ThermalState::kFair:
      return "Fair";
    case ThermalState::kSerious:
      return "Serious";
    case ThermalState::kCritical:
      return "Critical";
  }
  return "Nominal";
}

struct SystemHealth {
  double os_uptime_s{0.0};
  double process_uptime_s{0.0};
  bool rebooted_recently{false};
  ThermalState thermal_state{ThermalState::kNominal};
  double cpu_pct{0.0};
  double process_cpu_pct{0.0};
  double load_avg_1m{0.0};
  double memory_mb{0.0};
  int64_t sampled_at_ns{0};

  nlohmann::json ToJson() const;
};

// Queries a point-in-time snapshot of OS uptime, process uptime, thermal state,
// CPU load, and memory RSS. If process_start_ns is std::nullopt, uses a
// process-wide steady timestamp recorded on first call. Any explicit int64_t
// timestamp (including zero or negative values on freshly booted hosts) is
// accepted verbatim.
SystemHealth QuerySystemHealth(
    std::optional<int64_t> process_start_ns = std::nullopt);

// Stateful, thread-safe system health monitor that computes accurate CPU tick
// deltas across samples and supports deterministic fault simulation (e.g.
// mid-match Mac mini reboot).
class SystemHealthMonitor {
 public:
  explicit SystemHealthMonitor(
      std::optional<int64_t> process_start_ns = std::nullopt);

  SystemHealth Sample();

  int64_t process_start_ns() const noexcept { return process_start_ns_; }

  // Simulation hooks for testing / live demo fault injection.
  void SetSimulatedReboot(
      bool active, double simulated_os_uptime_s = kDefaultSimulatedOsUptimeS,
      double simulated_process_uptime_s = kDefaultSimulatedProcessUptimeS);
  void SetSimulatedThermalState(std::optional<ThermalState> state);
  void ClearSimulatedOverrides();

 private:
  int64_t process_start_ns_{0};

  mutable std::mutex mutex_;
  bool has_prev_host_ticks_{false};
  uint64_t prev_host_busy_ticks_{0};
  uint64_t prev_host_total_ticks_{0};

  bool has_prev_proc_cpu_{false};
  int64_t prev_proc_wall_ns_{0};
  double prev_proc_cpu_s_{0.0};
  bool has_process_cpu_pct_{false};
  double last_process_cpu_pct_{0.0};

  bool simulated_reboot_active_{false};
  int64_t simulated_reboot_started_ns_{0};
  double simulated_os_uptime_base_s_{kDefaultSimulatedOsUptimeS};
  double simulated_process_uptime_base_s_{kDefaultSimulatedProcessUptimeS};
  std::optional<ThermalState> simulated_thermal_state_;
};

// Internal platform hook implemented in system_health_macos.mm on macOS.
ThermalState QueryPlatformThermalState() noexcept;

}  // namespace vision
