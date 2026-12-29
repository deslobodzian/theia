#include "core/system_health.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#else
#include <sys/resource.h>
#include <sys/time.h>
#include <unistd.h>
#endif

#if defined(__APPLE__)
#include <mach/mach.h>
#include <mach/mach_host.h>
#include <mach/processor_info.h>
#include <sys/sysctl.h>
#endif

namespace vision {
namespace {

constexpr double kBytesPerMiB = 1024.0 * 1024.0;
constexpr double kPercentScale = 100.0;
// Minimum wall-time window (250 ms) between process CPU % baseline advances so
// rapid back-to-back Sample() polls do not collapse getrusage() deltas to 0%.
constexpr double kProcCpuSampleWindowS = 0.25;
// Minimum elapsed wall time (1 ms) before accepting an early initial non-zero
// process CPU % reading prior to the first full 250 ms window.
constexpr double kMinProcCpuSampleDtS = 1e-3;
#if defined(__linux__)
constexpr double kKiBPerMiB = 1024.0;
// Linux sysfs thermal_zone0 reports millidegrees C when reading > 1000.
constexpr double kSysfsMilliCelsiusThreshold = 1000.0;
#endif

int64_t DefaultProcessStartNs() noexcept {
  static const int64_t kStartNs = steady_now_ns();
  return kStartNs;
}

double ElapsedSeconds(int64_t now_ns, int64_t start_ns) noexcept {
  if (now_ns <= start_ns) return 0.0;
  const uint64_t diff_ns =
      static_cast<uint64_t>(now_ns) - static_cast<uint64_t>(start_ns);
  return static_cast<double>(diff_ns) * kSecondsPerNs;
}

double QueryOsUptimeSeconds() noexcept {
#if defined(__APPLE__)
  struct timeval boottime {};
  size_t len = sizeof(boottime);
  int mib[2] = {CTL_KERN, KERN_BOOTTIME};
  if (::sysctl(mib, 2, &boottime, &len, nullptr, 0) == 0 &&
      boottime.tv_sec > 0) {
    struct timeval now {};
    if (::gettimeofday(&now, nullptr) == 0) {
      const double sec = static_cast<double>(now.tv_sec - boottime.tv_sec) +
                         static_cast<double>(now.tv_usec - boottime.tv_usec) *
                             kSecondsPerUs;
      return std::max(0.0, sec);
    }
  }
  return 0.0;
#elif defined(__linux__)
  std::ifstream in("/proc/uptime");
  double uptime = 0.0;
  if (in >> uptime && std::isfinite(uptime)) {
    return std::max(0.0, uptime);
  }
  return 0.0;
#elif defined(_WIN32)
  return static_cast<double>(::GetTickCount64()) / kMsPerS;
#else
  return 0.0;
#endif
}

double QueryMemoryRssMb() noexcept {
#if defined(__APPLE__)
  mach_task_basic_info_data_t info{};
  mach_msg_type_number_t count = MACH_TASK_BASIC_INFO_COUNT;
  if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
    return static_cast<double>(info.resident_size) / kBytesPerMiB;
  }
  struct rusage ru {};
  if (::getrusage(RUSAGE_SELF, &ru) == 0) {
    // On macOS ru_maxrss is in bytes.
    return static_cast<double>(ru.ru_maxrss) / kBytesPerMiB;
  }
  return 0.0;
#elif defined(__linux__)
  std::ifstream statm("/proc/self/statm");
  uint64_t size_pages = 0;
  uint64_t rss_pages = 0;
  if (statm >> size_pages >> rss_pages) {
    const long page_size = ::sysconf(_SC_PAGESIZE);
    if (page_size > 0) {
      return static_cast<double>(rss_pages) * static_cast<double>(page_size) /
             kBytesPerMiB;
    }
  }
  struct rusage ru {};
  if (::getrusage(RUSAGE_SELF, &ru) == 0) {
    // On Linux ru_maxrss is in KiB.
    return static_cast<double>(ru.ru_maxrss) / kKiBPerMiB;
  }
  return 0.0;
#elif defined(_WIN32)
  PROCESS_MEMORY_COUNTERS pmc{};
  if (::GetProcessMemoryInfo(::GetCurrentProcess(), &pmc, sizeof(pmc))) {
    return static_cast<double>(pmc.WorkingSetSize) / kBytesPerMiB;
  }
  return 0.0;
#else
  return 0.0;
#endif
}

double QueryLoadAvg1m() noexcept {
#if defined(_WIN32)
  return 0.0;
#else
  double loads[3] = {0.0, 0.0, 0.0};
  if (::getloadavg(loads, 1) == 1 && std::isfinite(loads[0])) {
    return std::max(0.0, loads[0]);
  }
  return 0.0;
#endif
}

double QueryProcessCpuSeconds() noexcept {
#if defined(_WIN32)
  constexpr double kSecondsPer100Ns = 1e-7;
  FILETIME create_ft{}, exit_ft{}, kernel_ft{}, user_ft{};
  if (::GetProcessTimes(::GetCurrentProcess(), &create_ft, &exit_ft, &kernel_ft,
                        &user_ft)) {
    const uint64_t kernel_100ns =
        (static_cast<uint64_t>(kernel_ft.dwHighDateTime) << 32) |
        static_cast<uint64_t>(kernel_ft.dwLowDateTime);
    const uint64_t user_100ns =
        (static_cast<uint64_t>(user_ft.dwHighDateTime) << 32) |
        static_cast<uint64_t>(user_ft.dwLowDateTime);
    return static_cast<double>(kernel_100ns + user_100ns) * kSecondsPer100Ns;
  }
  return 0.0;
#else
  struct rusage ru {};
  if (::getrusage(RUSAGE_SELF, &ru) == 0) {
    const double user_s =
        static_cast<double>(ru.ru_utime.tv_sec) +
        static_cast<double>(ru.ru_utime.tv_usec) * kSecondsPerUs;
    const double sys_s =
        static_cast<double>(ru.ru_stime.tv_sec) +
        static_cast<double>(ru.ru_stime.tv_usec) * kSecondsPerUs;
    return std::max(0.0, user_s + sys_s);
  }
  return 0.0;
#endif
}

bool QueryHostCpuTicks(uint64_t* busy_ticks, uint64_t* total_ticks) noexcept {
  if (!busy_ticks || !total_ticks) return false;
#if defined(__APPLE__)
  host_cpu_load_info_data_t cpu_info{};
  mach_msg_type_number_t count = HOST_CPU_LOAD_INFO_COUNT;
  if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO,
                      reinterpret_cast<host_info_t>(&cpu_info),
                      &count) != KERN_SUCCESS) {
    return false;
  }
  const uint64_t user = cpu_info.cpu_ticks[CPU_STATE_USER];
  const uint64_t sys = cpu_info.cpu_ticks[CPU_STATE_SYSTEM];
  const uint64_t nice = cpu_info.cpu_ticks[CPU_STATE_NICE];
  const uint64_t idle = cpu_info.cpu_ticks[CPU_STATE_IDLE];
  *busy_ticks = user + sys + nice;
  *total_ticks = user + sys + nice + idle;
  return true;
#elif defined(__linux__)
  std::ifstream in("/proc/stat");
  std::string cpu_label;
  uint64_t user = 0, nice = 0, sys = 0, idle = 0, iowait = 0, irq = 0,
           softirq = 0, steal = 0;
  if (!(in >> cpu_label >> user >> nice >> sys >> idle >> iowait >> irq >>
        softirq >> steal) ||
      cpu_label != "cpu") {
    return false;
  }
  const uint64_t idle_all = idle + iowait;
  const uint64_t non_idle = user + nice + sys + irq + softirq + steal;
  *busy_ticks = non_idle;
  *total_ticks = idle_all + non_idle;
  return true;
#elif defined(_WIN32)
  FILETIME idle_ft{}, kernel_ft{}, user_ft{};
  if (!::GetSystemTimes(&idle_ft, &kernel_ft, &user_ft)) {
    return false;
  }
  auto to_u64 = [](const FILETIME& ft) noexcept -> uint64_t {
    return (static_cast<uint64_t>(ft.dwHighDateTime) << 32) |
           static_cast<uint64_t>(ft.dwLowDateTime);
  };
  const uint64_t idle = to_u64(idle_ft);
  const uint64_t kernel = to_u64(kernel_ft);
  const uint64_t user = to_u64(user_ft);
  const uint64_t total = kernel + user;
  *busy_ticks = (total > idle) ? (total - idle) : 0u;
  *total_ticks = total;
  return true;
#else
  return false;
#endif
}

double FallbackCpuPctFromLoad(double load_1m) noexcept {
#if defined(_WIN32)
  const unsigned hw = std::thread::hardware_concurrency();
  const double cores = (hw > 0u) ? static_cast<double>(hw) : 1.0;
#else
  const long ncpu = ::sysconf(_SC_NPROCESSORS_ONLN);
  const double cores = (ncpu > 0) ? static_cast<double>(ncpu) : 1.0;
#endif
  return std::clamp((load_1m / cores) * kPercentScale, 0.0, kPercentScale);
}

}  // namespace

#if !defined(__APPLE__)
ThermalState QueryPlatformThermalState() noexcept {
#if defined(__linux__)
  std::ifstream in("/sys/class/thermal/thermal_zone0/temp");
  double milli_c = 0.0;
  if (in >> milli_c && std::isfinite(milli_c) && milli_c > 0.0) {
    const double c = (milli_c > kSysfsMilliCelsiusThreshold)
                         ? (milli_c / kSysfsMilliCelsiusThreshold)
                         : milli_c;
    if (c >= kThermalCriticalTempC) return ThermalState::kCritical;
    if (c >= kThermalSeriousTempC) return ThermalState::kSerious;
    if (c >= kThermalFairTempC) return ThermalState::kFair;
  }
#endif
  return ThermalState::kNominal;
}
#endif

nlohmann::json SystemHealth::ToJson() const {
  auto finite_or_zero = [](double v) noexcept -> double {
    return std::isfinite(v) ? v : 0.0;
  };
  return {
      {"os_uptime_s", finite_or_zero(os_uptime_s)},
      {"process_uptime_s", finite_or_zero(process_uptime_s)},
      {"rebooted_recently", rebooted_recently},
      {"thermal_state", std::string(ThermalStateToString(thermal_state))},
      {"cpu_pct", finite_or_zero(cpu_pct)},
      {"process_cpu_pct", finite_or_zero(process_cpu_pct)},
      {"load_avg_1m", finite_or_zero(load_avg_1m)},
      {"memory_mb", finite_or_zero(memory_mb)},
  };
}

SystemHealth QuerySystemHealth(std::optional<int64_t> process_start_ns) {
  const int64_t now_ns = steady_now_ns();
  const int64_t start_ns =
      process_start_ns.value_or(DefaultProcessStartNs());
  SystemHealth h;
  h.sampled_at_ns = now_ns;
  h.os_uptime_s = QueryOsUptimeSeconds();
  h.process_uptime_s = ElapsedSeconds(now_ns, start_ns);
  h.rebooted_recently = (h.os_uptime_s < kRecentOsRebootThresholdS) ||
                        (h.process_uptime_s < kRecentProcessRestartThresholdS);
  h.thermal_state = QueryPlatformThermalState();
  h.load_avg_1m = QueryLoadAvg1m();
  h.cpu_pct = FallbackCpuPctFromLoad(h.load_avg_1m);
  h.memory_mb = QueryMemoryRssMb();
  return h;
}

SystemHealthMonitor::SystemHealthMonitor(
    std::optional<int64_t> process_start_ns)
    : process_start_ns_(process_start_ns.value_or(steady_now_ns())) {
  uint64_t busy = 0;
  uint64_t total = 0;
  if (QueryHostCpuTicks(&busy, &total)) {
    has_prev_host_ticks_ = true;
    prev_host_busy_ticks_ = busy;
    prev_host_total_ticks_ = total;
  }
  prev_proc_wall_ns_ = steady_now_ns();
  prev_proc_cpu_s_ = QueryProcessCpuSeconds();
  has_prev_proc_cpu_ = true;
}

void SystemHealthMonitor::SetSimulatedReboot(
    bool active, double simulated_os_uptime_s,
    double simulated_process_uptime_s) {
  std::lock_guard lock(mutex_);
  simulated_reboot_active_ = active;
  simulated_reboot_started_ns_ = steady_now_ns();
  simulated_os_uptime_base_s_ = std::max(0.0, simulated_os_uptime_s);
  simulated_process_uptime_base_s_ = std::max(0.0, simulated_process_uptime_s);
}

void SystemHealthMonitor::SetSimulatedThermalState(
    std::optional<ThermalState> state) {
  std::lock_guard lock(mutex_);
  simulated_thermal_state_ = state;
}

void SystemHealthMonitor::ClearSimulatedOverrides() {
  std::lock_guard lock(mutex_);
  simulated_reboot_active_ = false;
  simulated_thermal_state_.reset();
}

SystemHealth SystemHealthMonitor::Sample() {
  std::lock_guard lock(mutex_);
  const int64_t now_ns = steady_now_ns();

  SystemHealth h;
  h.sampled_at_ns = now_ns;
  h.os_uptime_s = QueryOsUptimeSeconds();
  h.process_uptime_s = ElapsedSeconds(now_ns, process_start_ns_);
  h.thermal_state = QueryPlatformThermalState();
  h.load_avg_1m = QueryLoadAvg1m();
  h.memory_mb = QueryMemoryRssMb();

  // Compute host CPU % from tick delta if available, else load average fallback.
  uint64_t busy = 0;
  uint64_t total = 0;
  if (QueryHostCpuTicks(&busy, &total)) {
    if (has_prev_host_ticks_ && total > prev_host_total_ticks_ &&
        busy >= prev_host_busy_ticks_) {
      const uint64_t d_busy = busy - prev_host_busy_ticks_;
      const uint64_t d_total = total - prev_host_total_ticks_;
      h.cpu_pct = std::clamp(
          kPercentScale * static_cast<double>(d_busy) /
              static_cast<double>(d_total),
          0.0, kPercentScale);
    } else {
      h.cpu_pct = FallbackCpuPctFromLoad(h.load_avg_1m);
    }
    prev_host_busy_ticks_ = busy;
    prev_host_total_ticks_ = total;
    has_prev_host_ticks_ = true;
  } else {
    h.cpu_pct = FallbackCpuPctFromLoad(h.load_avg_1m);
  }

  // Compute vision process CPU % over a >= 250 ms rolling baseline window so
  // rapid back-to-back Sample() calls retain the last valid reading instead of
  // resetting getrusage() ticks to 0.0%.
  const double proc_cpu_s = QueryProcessCpuSeconds();
  if (!has_prev_proc_cpu_) {
    prev_proc_wall_ns_ = now_ns;
    prev_proc_cpu_s_ = proc_cpu_s;
    has_prev_proc_cpu_ = true;
  } else if (now_ns > prev_proc_wall_ns_) {
    const double dt_s =
        static_cast<double>(now_ns - prev_proc_wall_ns_) * kSecondsPerNs;
    const double d_cpu = std::max(0.0, proc_cpu_s - prev_proc_cpu_s_);
    if (dt_s >= kProcCpuSampleWindowS) {
      last_process_cpu_pct_ = std::max(0.0, (d_cpu / dt_s) * kPercentScale);
      has_process_cpu_pct_ = true;
      prev_proc_wall_ns_ = now_ns;
      prev_proc_cpu_s_ = proc_cpu_s;
    } else if (!has_process_cpu_pct_ && dt_s >= kMinProcCpuSampleDtS &&
               d_cpu > 0.0) {
      // Early first non-zero reading before the initial 250 ms window completes;
      // keep the original baseline intact so the full window stays accurate.
      last_process_cpu_pct_ = std::max(0.0, (d_cpu / dt_s) * kPercentScale);
      has_process_cpu_pct_ = true;
    }
  }
  h.process_cpu_pct = last_process_cpu_pct_;

  if (simulated_reboot_active_) {
    const double sim_elapsed_s =
        ElapsedSeconds(now_ns, simulated_reboot_started_ns_);
    h.os_uptime_s = simulated_os_uptime_base_s_ + sim_elapsed_s;
    h.process_uptime_s = simulated_process_uptime_base_s_ + sim_elapsed_s;
  }
  if (simulated_thermal_state_.has_value()) {
    h.thermal_state = *simulated_thermal_state_;
  }

  h.rebooted_recently = (h.os_uptime_s < kRecentOsRebootThresholdS) ||
                        (h.process_uptime_s < kRecentProcessRestartThresholdS);
  return h;
}

}  // namespace vision
