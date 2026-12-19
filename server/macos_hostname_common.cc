#include "server/macos_hostname.hpp"

#include <arpa/inet.h>
#include <netinet/in.h>

#include <cctype>
#include <cerrno>
#include <cstring>
#include <string>
#include <string_view>

namespace vision::server {
namespace {

constexpr std::string_view kLocalDomainSuffix = ".local";
constexpr size_t kIpv4MappedOffsetBytes = 12u;
constexpr size_t kIpv4AddrBytes = 4u;
constexpr uint32_t kIpv4LoopbackOctet = 0x7Fu;  // 127.0.0.0/8
constexpr unsigned kIpv4FirstOctetShiftBits = 24u;
constexpr uint32_t kByteMask = 0xFFu;

std::string NormalizeHostnameLower(std::string_view raw) {
  std::string out;
  out.reserve(raw.size());
  for (unsigned char c : raw) {
    out.push_back(static_cast<char>(std::tolower(c)));
  }
  while (!out.empty() && out.back() == '.') {
    out.pop_back();
  }
  return out;
}

bool EndsWith(std::string_view s, std::string_view suffix) noexcept {
  return s.size() >= suffix.size() &&
         s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

std::string ExtractHostPartFromResolvedAddr(std::string_view resolved_addr) {
  while (!resolved_addr.empty() && resolved_addr.front() == ' ') {
    resolved_addr.remove_prefix(1);
  }
  while (!resolved_addr.empty() && resolved_addr.back() == ' ') {
    resolved_addr.remove_suffix(1);
  }
  if (resolved_addr.empty()) return {};
  if (resolved_addr.front() == '[') {
    const size_t close = resolved_addr.find(']');
    if (close == std::string_view::npos || close <= 1u) return {};
    return NormalizeHostnameLower(resolved_addr.substr(1u, close - 1u));
  }
  const size_t colon = resolved_addr.find(':');
  if (colon != std::string_view::npos &&
      resolved_addr.find(':', colon + 1u) == std::string_view::npos) {
    return NormalizeHostnameLower(resolved_addr.substr(0, colon));
  }
  return NormalizeHostnameLower(resolved_addr);
}

bool IsLoopbackResolvedAddress(std::string_view resolved_addr) noexcept {
  const std::string host = ExtractHostPartFromResolvedAddr(resolved_addr);
  if (host.empty()) return false;
  if (host == "localhost" || host == "127.0.0.1" || host == "::1") {
    return true;
  }
  in_addr v4{};
  if (::inet_pton(AF_INET, host.c_str(), &v4) == 1) {
    const uint32_t host_order = ntohl(v4.s_addr);
    return ((host_order >> kIpv4FirstOctetShiftBits) & kByteMask) ==
           kIpv4LoopbackOctet;
  }
  in6_addr v6{};
  if (::inet_pton(AF_INET6, host.c_str(), &v6) == 1) {
    if (IN6_IS_ADDR_LOOPBACK(&v6)) return true;
    if (IN6_IS_ADDR_V4MAPPED(&v6)) {
      in_addr mapped{};
      std::memcpy(&mapped, v6.s6_addr + kIpv4MappedOffsetBytes, kIpv4AddrBytes);
      const uint32_t host_order = ntohl(mapped.s_addr);
      return ((host_order >> kIpv4FirstOctetShiftBits) & kByteMask) ==
             kIpv4LoopbackOctet;
    }
  }
  return false;
}

}  // namespace

bool IsAllowedHostnameForCandidates(
    std::string_view host_lower,
    std::span<const std::string_view> candidates) {
  const std::string host = NormalizeHostnameLower(host_lower);
  if (host.empty()) return false;

  for (std::string_view raw_cand : candidates) {
    const std::string cand = NormalizeHostnameLower(raw_cand);
    if (cand.empty() || cand.front() == '.') continue;

    if (host == cand) return true;
    if (!EndsWith(cand, kLocalDomainSuffix) &&
        host == cand + std::string(kLocalDomainSuffix)) {
      return true;
    }

    const size_t dot = cand.find('.');
    if (dot != std::string::npos && dot > 0u) {
      const std::string short_cand = cand.substr(0, dot);
      if (host == short_cand ||
          host == short_cand + std::string(kLocalDomainSuffix)) {
        return true;
      }
    }
  }
  return false;
}

std::string BuildNt4DisconnectedWarning(std::string_view resolved_addr,
                                        int last_connect_errno,
                                        bool is_macos) {
  const bool maybe_local_network_blocked =
      is_macos && !IsLoopbackResolvedAddress(resolved_addr) &&
      (last_connect_errno == EHOSTUNREACH || last_connect_errno == EPERM ||
       last_connect_errno == EACCES);
  if (maybe_local_network_blocked) {
    return "Robot NT4 server unreachable at " + std::string(resolved_addr) +
           " (check robot power/network, and on macOS verify System Settings → "
           "Privacy & Security → Local Network → FRCVisionServer is enabled)";
  }
  return "Robot NT4 server unreachable at " + std::string(resolved_addr) +
         " (robot code offline or network disconnected)";
}

}  // namespace vision::server
