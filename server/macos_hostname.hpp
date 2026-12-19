#pragma once

#include <span>
#include <string>
#include <string_view>

namespace vision::server {

// Returns the current macOS Bonjour LocalHostName (without `.local`) via
// `SCDynamicStoreCopyLocalHostName`, or an empty string on non-macOS platforms
// or when unavailable.
std::string GetMacOsLocalHostName();

// Returns true iff `host_lower` (port already stripped) matches any hostname
// candidate in `candidates` (case-insensitively), accepting `<name>`,
// `<name>.local`, and first-label `<short>` / `<short>.local` forms while
// failing closed on empty or unrelated hostnames.
bool IsAllowedHostnameForCandidates(
    std::string_view host_lower,
    std::span<const std::string_view> candidates);

// Formats the NT4 disconnected warning string for `/api/state`. On macOS when
// TCP connect failed with `EHOSTUNREACH`, `EPERM`, or `EACCES` against a
// non-loopback address, includes an actionable Local Network privacy hint.
std::string BuildNt4DisconnectedWarning(std::string_view resolved_addr,
                                        int last_connect_errno,
                                        bool is_macos);

}  // namespace vision::server
