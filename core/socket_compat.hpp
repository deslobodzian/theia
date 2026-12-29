#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

namespace vision::net {

#if defined(_WIN32)
using SocketPollFd = WSAPOLLFD;
using NativeSocket = SOCKET;
using SockLen = int;

inline void EnsureWinsockInitialized() noexcept {
  static const bool kInitialized = []() noexcept -> bool {
    WSADATA wsa{};
    return ::WSAStartup(MAKEWORD(2, 2), &wsa) == 0;
  }();
  (void)kInitialized;
}

inline NativeSocket ToNativeSocket(int fd) noexcept {
  return (fd < 0) ? INVALID_SOCKET
                  : static_cast<NativeSocket>(static_cast<uintptr_t>(fd));
}

inline int FromNativeSocket(NativeSocket s) noexcept {
  if (s == INVALID_SOCKET) return -1;
  if (s > static_cast<NativeSocket>(std::numeric_limits<int>::max())) {
    ::closesocket(s);
    return -1;
  }
  return static_cast<int>(s);
}
#else
using SocketPollFd = pollfd;
using NativeSocket = int;
using SockLen = socklen_t;

inline void EnsureWinsockInitialized() noexcept {}

inline NativeSocket ToNativeSocket(int fd) noexcept { return fd; }
inline int FromNativeSocket(NativeSocket s) noexcept { return s; }
#endif

inline SocketPollFd MakePollFd(int fd, short events) noexcept {
  SocketPollFd pfd{};
  pfd.fd = ToNativeSocket(fd);
  pfd.events = events;
  pfd.revents = 0;
  return pfd;
}

inline int SocketPoll(SocketPollFd* pfds, size_t count,
                      int timeout_ms) noexcept {
  if (!pfds || count == 0u) return 0;
#if defined(_WIN32)
  EnsureWinsockInitialized();
  return ::WSAPoll(pfds, static_cast<ULONG>(count), timeout_ms);
#else
  return ::poll(pfds, static_cast<nfds_t>(count), timeout_ms);
#endif
}

inline int LastSocketError() noexcept {
#if defined(_WIN32)
  return ::WSAGetLastError();
#else
  return errno;
#endif
}

inline bool IsSocketInterrupted(int err) noexcept {
#if defined(_WIN32)
  return err == WSAEINTR;
#else
  return err == EINTR;
#endif
}

inline bool IsSocketWouldBlock(int err) noexcept {
#if defined(_WIN32)
  return err == WSAEWOULDBLOCK;
#else
  return err == EAGAIN || err == EWOULDBLOCK;
#endif
}

inline bool IsSocketInProgress(int err) noexcept {
#if defined(_WIN32)
  return err == WSAEWOULDBLOCK || err == WSAEINPROGRESS;
#else
  return err == EINPROGRESS;
#endif
}

inline int SocketTimeoutErrorCode() noexcept {
#if defined(_WIN32)
  return WSAETIMEDOUT;
#else
  return ETIMEDOUT;
#endif
}

inline int SocketCreate(int domain, int type, int protocol) noexcept {
  EnsureWinsockInitialized();
  const NativeSocket s = ::socket(domain, type, protocol);
  const int fd = FromNativeSocket(s);
  if (fd < 0) return -1;
#if defined(_WIN32)
  (void)::SetHandleInformation(reinterpret_cast<HANDLE>(s),
                               HANDLE_FLAG_INHERIT, 0);
#else
  const int fdfl = ::fcntl(fd, F_GETFD, 0);
  if (fdfl >= 0) ::fcntl(fd, F_SETFD, fdfl | FD_CLOEXEC);
#endif
  return fd;
}

inline int SocketAccept(int listen_fd) noexcept {
  if (listen_fd < 0) return -1;
  const NativeSocket s = ::accept(ToNativeSocket(listen_fd), nullptr, nullptr);
  const int fd = FromNativeSocket(s);
  if (fd < 0) return -1;
#if defined(_WIN32)
  (void)::SetHandleInformation(reinterpret_cast<HANDLE>(s),
                               HANDLE_FLAG_INHERIT, 0);
#else
  const int fdfl = ::fcntl(fd, F_GETFD, 0);
  if (fdfl >= 0) ::fcntl(fd, F_SETFD, fdfl | FD_CLOEXEC);
#endif
  return fd;
}

inline void SocketClose(int fd) noexcept {
  if (fd < 0) return;
#if defined(_WIN32)
  ::closesocket(ToNativeSocket(fd));
#else
  ::close(fd);
#endif
}

inline void SocketShutdown(int fd) noexcept {
  if (fd < 0) return;
#if defined(_WIN32)
  ::shutdown(ToNativeSocket(fd), SD_BOTH);
#else
  ::shutdown(fd, SHUT_RDWR);
#endif
}

inline bool SetSocketNonBlocking(int fd, bool non_blocking) noexcept {
  if (fd < 0) return false;
#if defined(_WIN32)
  u_long mode = non_blocking ? 1UL : 0UL;
  return ::ioctlsocket(ToNativeSocket(fd), FIONBIO, &mode) == 0;
#else
  const int fl = ::fcntl(fd, F_GETFL, 0);
  if (fl < 0) return false;
  const int next = non_blocking ? (fl | O_NONBLOCK) : (fl & ~O_NONBLOCK);
  return ::fcntl(fd, F_SETFL, next) == 0;
#endif
}

inline void SetSocketIntOpt(int fd, int level, int optname, int val) noexcept {
  if (fd < 0) return;
#if defined(_WIN32)
  ::setsockopt(ToNativeSocket(fd), level, optname,
               reinterpret_cast<const char*>(&val),
               static_cast<int>(sizeof(val)));
#else
  ::setsockopt(fd, level, optname, &val, sizeof(val));
#endif
}

inline void SetSocketNoDelay(int fd) noexcept {
  SetSocketIntOpt(fd, IPPROTO_TCP, TCP_NODELAY, 1);
}

inline void SetSocketNoSigpipe(int fd) noexcept {
#if defined(SO_NOSIGPIPE)
  SetSocketIntOpt(fd, SOL_SOCKET, SO_NOSIGPIPE, 1);
#else
  (void)fd;
#endif
}

inline void SetSocketReuseAddr(int fd) noexcept {
#if defined(_WIN32)
  // Avoid Windows SO_REUSEADDR multi-bind hijacking; use exclusive bind.
  SetSocketIntOpt(fd, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, 1);
#else
  SetSocketIntOpt(fd, SOL_SOCKET, SO_REUSEADDR, 1);
#endif
}

inline void SetSocketTimeoutMs(int fd, int optname, int timeout_ms) noexcept {
  if (fd < 0) return;
#if defined(_WIN32)
  const DWORD ms = static_cast<DWORD>(std::max(0, timeout_ms));
  ::setsockopt(ToNativeSocket(fd), SOL_SOCKET, optname,
               reinterpret_cast<const char*>(&ms),
               static_cast<int>(sizeof(ms)));
#else
  constexpr int kMsPerSec = 1000;
  constexpr int kUsPerMs = 1000;
  const int clamped = std::max(0, timeout_ms);
  timeval tv{};
  tv.tv_sec = clamped / kMsPerSec;
  tv.tv_usec = (clamped % kMsPerSec) * kUsPerMs;
  ::setsockopt(fd, SOL_SOCKET, optname, &tv, sizeof(tv));
#endif
}

inline bool GetSocketErrorOpt(int fd, int* so_err_out) noexcept {
  if (fd < 0 || !so_err_out) return false;
  int so_err = 0;
  SockLen len = static_cast<SockLen>(sizeof(so_err));
#if defined(_WIN32)
  const int rc = ::getsockopt(ToNativeSocket(fd), SOL_SOCKET, SO_ERROR,
                              reinterpret_cast<char*>(&so_err), &len);
#else
  const int rc = ::getsockopt(fd, SOL_SOCKET, SO_ERROR, &so_err, &len);
#endif
  if (rc != 0) return false;
  *so_err_out = so_err;
  return true;
}

inline int64_t SocketSend(int fd, const void* data, size_t len,
                          bool non_blocking_hint = false) noexcept {
  if (fd < 0) return -1;
#if defined(_WIN32)
  (void)non_blocking_hint;
  const int chunk = static_cast<int>(
      std::min<size_t>(len, static_cast<size_t>(std::numeric_limits<int>::max())));
  return static_cast<int64_t>(::send(ToNativeSocket(fd),
                                     static_cast<const char*>(data), chunk, 0));
#else
  int flags = 0;
  if (non_blocking_hint) flags |= MSG_DONTWAIT;
#ifdef MSG_NOSIGNAL
  flags |= MSG_NOSIGNAL;
#endif
  return static_cast<int64_t>(::send(fd, data, len, flags));
#endif
}

inline int64_t SocketRecv(int fd, void* buf, size_t len) noexcept {
  if (fd < 0) return -1;
#if defined(_WIN32)
  const int chunk = static_cast<int>(
      std::min<size_t>(len, static_cast<size_t>(std::numeric_limits<int>::max())));
  return static_cast<int64_t>(
      ::recv(ToNativeSocket(fd), static_cast<char*>(buf), chunk, 0));
#else
  return static_cast<int64_t>(::recv(fd, buf, len, 0));
#endif
}

inline bool SendAllSocketChunked(int fd, const uint8_t* data, size_t len,
                                 int timeout_ms, int poll_step_ms,
                                 const std::atomic<bool>* stop = nullptr) {
  size_t off = 0;
  int waited_ms = 0;
  while (off < len) {
    if (stop && stop->load(std::memory_order_acquire)) return false;
#if defined(_WIN32)
    // Poll writability before sending bounded chunks so this works identically
    // on both blocking HTTP sockets and non-blocking WebSocket sockets without
    // mutating FIONBIO state (Windows lacks MSG_DONTWAIT).
    constexpr size_t kWinSendChunkBytes = 65536u;
    SocketPollFd pfd = MakePollFd(fd, POLLOUT);
    const int pr0 = SocketPoll(&pfd, 1, 0);
    if (pr0 < 0) {
      if (IsSocketInterrupted(LastSocketError())) continue;
      return false;
    }
    if (pr0 == 0) {
      if (waited_ms >= timeout_ms) return false;
      pfd = MakePollFd(fd, POLLOUT);
      const int pr = SocketPoll(&pfd, 1, poll_step_ms);
      if (stop && stop->load(std::memory_order_acquire)) return false;
      if (pr < 0) {
        if (IsSocketInterrupted(LastSocketError())) continue;
        return false;
      }
      if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return false;
      }
      waited_ms += poll_step_ms;
      continue;
    }
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL)) {
      return false;
    }
    const size_t want = std::min(len - off, kWinSendChunkBytes);
    const int64_t n = SocketSend(fd, data + off, want, /*non_blocking_hint=*/true);
#else
    const int64_t n =
        SocketSend(fd, data + off, len - off, /*non_blocking_hint=*/true);
#endif
    if (n > 0) {
      off += static_cast<size_t>(n);
      waited_ms = 0;
      continue;
    }
    const int err = LastSocketError();
    if (n < 0 && IsSocketInterrupted(err)) continue;
    if (n < 0 && IsSocketWouldBlock(err)) {
      if (waited_ms >= timeout_ms) return false;
      SocketPollFd pfd = MakePollFd(fd, POLLOUT);
      const int pr = SocketPoll(&pfd, 1, poll_step_ms);
      if (stop && stop->load(std::memory_order_acquire)) return false;
      if (pr < 0) {
        if (IsSocketInterrupted(LastSocketError())) continue;
        return false;
      }
      if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return false;
      }
      waited_ms += poll_step_ms;
      continue;
    }
    return false;
  }
  return true;
}

inline bool CreateWakeupPair(int fds[2]) noexcept {
  fds[0] = -1;
  fds[1] = -1;
#if defined(_WIN32)
  EnsureWinsockInitialized();
  const int listener = SocketCreate(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (listener < 0) return false;
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  addr.sin_port = 0;
  SockLen alen = static_cast<SockLen>(sizeof(addr));
  if (::bind(ToNativeSocket(listener), reinterpret_cast<sockaddr*>(&addr),
             alen) != 0 ||
      ::listen(ToNativeSocket(listener), 1) != 0 ||
      ::getsockname(ToNativeSocket(listener),
                    reinterpret_cast<sockaddr*>(&addr), &alen) != 0) {
    SocketClose(listener);
    return false;
  }
  const int writer = SocketCreate(AF_INET, SOCK_STREAM, IPPROTO_TCP);
  if (writer < 0) {
    SocketClose(listener);
    return false;
  }
  if (::connect(ToNativeSocket(writer), reinterpret_cast<sockaddr*>(&addr),
                alen) != 0) {
    SocketClose(writer);
    SocketClose(listener);
    return false;
  }
  const int reader = SocketAccept(listener);
  SocketClose(listener);
  if (reader < 0) {
    SocketClose(writer);
    return false;
  }
  SetSocketNoDelay(reader);
  SetSocketNoDelay(writer);
  SetSocketNonBlocking(reader, true);
  SetSocketNonBlocking(writer, true);
  fds[0] = reader;
  fds[1] = writer;
  return true;
#else
  if (::pipe(fds) != 0) {
    fds[0] = -1;
    fds[1] = -1;
    return false;
  }
  for (int i = 0; i < 2; ++i) {
    const int fl = ::fcntl(fds[i], F_GETFL, 0);
    if (fl >= 0) ::fcntl(fds[i], F_SETFL, fl | O_NONBLOCK);
    const int fdfl = ::fcntl(fds[i], F_GETFD, 0);
    if (fdfl >= 0) ::fcntl(fds[i], F_SETFD, fdfl | FD_CLOEXEC);
  }
  return true;
#endif
}

inline void SignalWakeupPair(int write_fd) noexcept {
  if (write_fd < 0) return;
  const uint8_t b = 1;
#if defined(_WIN32)
  (void)SocketSend(write_fd, &b, 1, /*non_blocking_hint=*/true);
#else
  (void)::write(write_fd, &b, 1);
#endif
}

inline void DrainWakeupPair(int read_fd) noexcept {
  if (read_fd < 0) return;
  constexpr size_t kWakeupDrainBufBytes = 64u;
  uint8_t buf[kWakeupDrainBufBytes];
#if defined(_WIN32)
  while (SocketRecv(read_fd, buf, sizeof(buf)) > 0) {
  }
#else
  while (::read(read_fd, buf, sizeof(buf)) > 0) {
  }
#endif
}

inline void CloseWakeupPair(int fds[2]) noexcept {
  for (int i = 0; i < 2; ++i) {
    if (fds[i] >= 0) {
#if defined(_WIN32)
      SocketClose(fds[i]);
#else
      ::close(fds[i]);
#endif
      fds[i] = -1;
    }
  }
}

}  // namespace vision::net
