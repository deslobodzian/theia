#include "server/macos_hostname.hpp"

#import <CoreFoundation/CoreFoundation.h>
#import <SystemConfiguration/SystemConfiguration.h>

#include <string>
#include <vector>

namespace vision::server {
namespace {

constexpr CFIndex kMinHostnameUtf8BufBytes = 256;

}  // namespace

std::string GetMacOsLocalHostName() {
  @autoreleasepool {
    CFStringRef cf_name = SCDynamicStoreCopyLocalHostName(nullptr);
    if (cf_name == nullptr) {
      return {};
    }
    std::string result;
    const CFIndex len = CFStringGetLength(cf_name);
    const CFIndex max_size =
        CFStringGetMaximumSizeForEncoding(len, kCFStringEncodingUTF8) + 1;
    const CFIndex buf_size =
        (max_size > kMinHostnameUtf8BufBytes) ? max_size
                                              : kMinHostnameUtf8BufBytes;
    std::vector<char> buf(static_cast<size_t>(buf_size), '\0');
    if (CFStringGetCString(cf_name, buf.data(), buf_size,
                           kCFStringEncodingUTF8)) {
      result = std::string(buf.data());
    }
    CFRelease(cf_name);
    return result;
  }
}

}  // namespace vision::server
