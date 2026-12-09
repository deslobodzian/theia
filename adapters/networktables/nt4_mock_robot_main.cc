#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <nlohmann/json.hpp>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "adapters/networktables/nt4_wire.hpp"
#include "core/time.hpp"

namespace {

// Mock NT4 robot server defaults, timeouts, topic IDs, and buffer sizes.
constexpr int64_t kDefaultMockClockOffsetUs = 125'000LL;
constexpr int kListenBacklog = 8;
constexpr int kAcceptPollTimeoutMs = 50;
constexpr suseconds_t kClientRecvTimeoutUs = 50'000;
constexpr size_t kHttpHandshakeChunkBytes = 2048;
constexpr size_t kMaxHttpHandshakeHeaderBytes = 8192;
constexpr size_t kCrlfBytes = 2;
constexpr size_t kSocketRxBufBytes = 8192;
constexpr int64_t kMockGyroDoubleTopicId = 42;
constexpr int64_t kMockGyroRot2dTopicId = 43;
constexpr int64_t kMockGyroPublishPeriodNs = 20LL * vision::kNsPerMs;  // 50 Hz
constexpr int64_t kStatusPrintIntervalNs = 1LL * vision::kNsPerS;      // 1 Hz

std::atomic<bool> g_stop{false};
void HandleSignal(int) { g_stop.store(true, std::memory_order_release); }

bool SendAllFd(int fd, const uint8_t* data, size_t len) {
  size_t off = 0;
  while (off < len) {
    const ssize_t n = ::send(fd, data + off, len - off,
#ifdef MSG_NOSIGNAL
                             MSG_NOSIGNAL
#else
                             0
#endif
    );
    if (n > 0) {
      off += static_cast<size_t>(n);
      continue;
    }
    if (n < 0 && errno == EINTR) continue;
    return false;
  }
  return true;
}

std::string ExtractHeader(const std::string& req, const std::string& name) {
  std::string lower_req = req;
  for (char& c : lower_req) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  std::string lower_name = name;
  for (char& c : lower_name) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
  const std::string needle = "\r\n" + lower_name + ":";
  const auto pos = lower_req.find(needle);
  if (pos == std::string::npos) return "";
  size_t vs = pos + needle.size();
  while (vs < req.size() && (req[vs] == ' ' || req[vs] == '\t')) ++vs;
  const auto ve = req.find("\r\n", vs);
  if (ve == std::string::npos) return "";
  return req.substr(vs, ve - vs);
}

struct MockOptions {
  uint16_t port{vision::nt4::kDefaultNt4Port};
  int64_t clock_offset_us{kDefaultMockClockOffsetUs};
  double gyro_yaw_deg{0.0};
  std::string table_prefix{"/vision"};
  int duration_s{0};
};

void PrintUsage() {
  std::printf(
      "Usage: nt4_mock_robot [options]\n"
      "  --port <N>              NT4.1 WebSocket listen port (default 5810)\n"
      "  --clock-offset-us <us>  Simulated FPGA clock offset vs steady (default 125000)\n"
      "  --gyro-yaw-deg <deg>    Gyro yaw angle to publish (default 0.0)\n"
      "  --table-prefix <path>   NT4 table prefix (default /vision)\n"
      "  --duration-s <S>        Exit automatically after S seconds (0 = until signal)\n");
}

}  // namespace

int main(int argc, char** argv) {
  std::signal(SIGINT, HandleSignal);
  std::signal(SIGTERM, HandleSignal);
#ifdef SIGPIPE
  std::signal(SIGPIPE, SIG_IGN);
#endif

  MockOptions opts;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    auto next = [&](const char* flag, std::string& out) -> bool {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", flag);
        return false;
      }
      out = argv[++i];
      return true;
    };
    if (arg == "--port") {
      std::string v;
      if (!next("--port", v)) return 1;
      opts.port = static_cast<uint16_t>(std::stoi(v));
    } else if (arg == "--clock-offset-us") {
      std::string v;
      if (!next("--clock-offset-us", v)) return 1;
      opts.clock_offset_us = std::stoll(v);
    } else if (arg == "--gyro-yaw-deg") {
      std::string v;
      if (!next("--gyro-yaw-deg", v)) return 1;
      opts.gyro_yaw_deg = std::stod(v);
    } else if (arg == "--table-prefix") {
      if (!next("--table-prefix", opts.table_prefix)) return 1;
    } else if (arg == "--duration-s") {
      std::string v;
      if (!next("--duration-s", v)) return 1;
      opts.duration_s = std::stoi(v);
    } else if (arg == "--help" || arg == "-h") {
      PrintUsage();
      return 0;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
      PrintUsage();
      return 1;
    }
  }

  const int listen_fd = ::socket(AF_INET, SOCK_STREAM, 0);
  if (listen_fd < 0) {
    std::perror("socket");
    return 1;
  }
  int one = 1;
  ::setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  sockaddr_in addr{};
  addr.sin_family = AF_INET;
  addr.sin_port = htons(opts.port);
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  if (::bind(listen_fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
      ::listen(listen_fd, kListenBacklog) != 0) {
    std::perror("bind/listen");
    ::close(listen_fd);
    return 1;
  }
  socklen_t alen = sizeof(addr);
  if (::getsockname(listen_fd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0) {
    opts.port = ntohs(addr.sin_port);
  }

  std::printf(
      "nt4_mock_robot listening on port %u (offset=%lld us, prefix=%s)\n",
      opts.port, static_cast<long long>(opts.clock_offset_us),
      opts.table_prefix.c_str());
  std::fflush(stdout);

  const int64_t start_ns = vision::steady_now_ns();
  const double gyro_yaw_rad = opts.gyro_yaw_deg * vision::kDegToRad;

  while (!g_stop.load(std::memory_order_acquire)) {
    if (opts.duration_s > 0 &&
        (vision::steady_now_ns() - start_ns) >=
            static_cast<int64_t>(opts.duration_s) * vision::kNsPerS) {
      break;
    }

    pollfd lpfd{.fd = listen_fd, .events = POLLIN, .revents = 0};
    if (::poll(&lpfd, 1, kAcceptPollTimeoutMs) <= 0) continue;
    const int cfd = ::accept(listen_fd, nullptr, nullptr);
    if (cfd < 0) continue;
    ::setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

    std::string req;
    char hbuf[kHttpHandshakeChunkBytes];
    timeval tv{.tv_sec = 0, .tv_usec = kClientRecvTimeoutUs};
    ::setsockopt(cfd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    while (req.find("\r\n\r\n") == std::string::npos &&
           req.size() < kMaxHttpHandshakeHeaderBytes) {
      const ssize_t n = ::recv(cfd, hbuf, sizeof(hbuf), 0);
      if (n <= 0) break;
      req.append(hbuf, static_cast<size_t>(n));
    }
    const auto hdr_end = req.find("\r\n\r\n");
    if (hdr_end == std::string::npos) {
      ::close(cfd);
      continue;
    }
    const std::string hdrs = req.substr(0, hdr_end + kCrlfBytes);
    const std::string ws_key = ExtractHeader(hdrs, "Sec-WebSocket-Key");
    if (ws_key.empty()) {
      ::close(cfd);
      continue;
    }
    const std::string proto = ExtractHeader(hdrs, "Sec-WebSocket-Protocol");
    const std::string chosen_proto =
        (proto.find("v4.1.networktables.first.wpi.edu") != std::string::npos)
            ? "v4.1.networktables.first.wpi.edu"
            : "networktables.first.wpi.edu";
    const std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " +
        vision::nt4::ComputeWebSocketAcceptKey(ws_key) +
        "\r\nSec-WebSocket-Protocol: " + chosen_proto + "\r\n\r\n";
    if (!SendAllFd(cfd, reinterpret_cast<const uint8_t*>(resp.data()),
                   resp.size())) {
      ::close(cfd);
      continue;
    }

    // Announce inbound gyro topics from mock robot -> vision client
    const std::string gyro_dbl_topic = opts.table_prefix + "/gyro_yaw_rad";
    const std::string gyro_r2d_topic = opts.table_prefix + "/gyro_rotation2d";
    const std::string ann_str = nlohmann::json::array({
        {{"method", "announce"},
         {"params",
          {{"name", gyro_dbl_topic},
           {"id", kMockGyroDoubleTopicId},
           {"type", "double"}}}},
        {{"method", "announce"},
         {"params",
          {{"name", gyro_r2d_topic},
           {"id", kMockGyroRot2dTopicId},
           {"type", "struct:Rotation2d"}}}},
    }).dump();
    auto ann_ws = vision::nt4::EncodeWsFrame(
        vision::nt4::WsOpcode::kText,
        reinterpret_cast<const uint8_t*>(ann_str.data()), ann_str.size(),
        false);
    SendAllFd(cfd, ann_ws.data(), ann_ws.size());

    std::unordered_map<int32_t, std::string> pubuid_to_name;
    std::vector<uint8_t> rx;
    int64_t last_gyro_ns = 0;
    int64_t last_print_ns = 0;
    bool fused_has_target = false;
    vision::Pose3d fused_pose3d{};
    std::vector<double> fused_stddevs;

    while (!g_stop.load(std::memory_order_acquire)) {
      const int64_t now_ns = vision::steady_now_ns();
      if (opts.duration_s > 0 &&
          (now_ns - start_ns) >=
              static_cast<int64_t>(opts.duration_s) * vision::kNsPerS) {
        break;
      }

      if (now_ns - last_gyro_ns >= kMockGyroPublishPeriodNs) {
        const int64_t srv_us = (now_ns / vision::kNsPerUs) + opts.clock_offset_us;
        auto d_mp = vision::nt4::EncodeNt4DataFrame(vision::nt4::Nt4BinaryFrame{
            kMockGyroDoubleTopicId, srv_us,
            static_cast<int32_t>(vision::nt4::Nt4TypeId::kDouble),
            gyro_yaw_rad});
        auto r_mp = vision::nt4::EncodeNt4DataFrame(vision::nt4::Nt4BinaryFrame{
            kMockGyroRot2dTopicId, srv_us,
            static_cast<int32_t>(vision::nt4::Nt4TypeId::kRaw),
            vision::nt4::EncodeWpilibRotation2dStruct(gyro_yaw_rad)});
        d_mp.insert(d_mp.end(), r_mp.begin(), r_mp.end());
        auto g_ws = vision::nt4::EncodeWsFrame(
            vision::nt4::WsOpcode::kBinary, d_mp.data(), d_mp.size(), false);
        if (!SendAllFd(cfd, g_ws.data(), g_ws.size())) break;
        last_gyro_ns = now_ns;
      }

      uint8_t buf[kSocketRxBufBytes];
      const ssize_t n = ::recv(cfd, buf, sizeof(buf), 0);
      if (n == 0) break;
      if (n > 0) {
        rx.insert(rx.end(), buf, buf + n);
        vision::nt4::WsFrame wf;
        while (vision::nt4::TryDecodeWsFrame(rx, wf)) {
          if (wf.opcode == vision::nt4::WsOpcode::kText) {
            try {
              auto arr = nlohmann::json::parse(wf.payload.begin(),
                                               wf.payload.end());
              if (arr.is_array()) {
                for (const auto& m : arr) {
                  const auto method = m.value("method", std::string());
                  if (method == "publish" && m.contains("params")) {
                    const auto& p = m["params"];
                    pubuid_to_name[p.value("pubuid", -1)] =
                        p.value("name", std::string());
                  }
                }
              }
            } catch (...) {
            }
          } else if (wf.opcode == vision::nt4::WsOpcode::kBinary) {
            std::vector<vision::nt4::Nt4BinaryFrame> dfs;
            if (vision::nt4::DecodeNt4DataFrames(wf.payload.data(),
                                                 wf.payload.size(), dfs)) {
              for (const auto& df : dfs) {
                if (df.topic_id == vision::nt4::kNt4RttSyncTopicId &&
                    std::holds_alternative<int64_t>(df.value)) {
                  const int64_t tx_us = std::get<int64_t>(df.value);
                  const int64_t srv_us =
                      (vision::steady_now_ns() / vision::kNsPerUs) +
                      opts.clock_offset_us;
                  auto rmp = vision::nt4::EncodeNt4DataFrame(
                      vision::nt4::Nt4BinaryFrame{
                          vision::nt4::kNt4RttSyncTopicId, srv_us,
                          static_cast<int32_t>(vision::nt4::Nt4TypeId::kInt),
                          tx_us});
                  auto rws = vision::nt4::EncodeWsFrame(
                      vision::nt4::WsOpcode::kBinary, rmp.data(), rmp.size(),
                      false);
                  SendAllFd(cfd, rws.data(), rws.size());
                  continue;
                }
                auto it =
                    pubuid_to_name.find(static_cast<int32_t>(df.topic_id));
                if (it == pubuid_to_name.end()) continue;
                const std::string& tname = it->second;
                if (tname == opts.table_prefix + "/fused/has_target" &&
                    std::holds_alternative<bool>(df.value)) {
                  fused_has_target = std::get<bool>(df.value);
                } else if (tname == opts.table_prefix + "/fused/pose3d" &&
                           std::holds_alternative<std::vector<uint8_t>>(
                               df.value)) {
                  const auto& raw =
                      std::get<std::vector<uint8_t>>(df.value);
                  if (auto p = vision::nt4::DecodeWpilibPose3dStruct(
                          raw.data(), raw.size())) {
                    fused_pose3d = *p;
                  }
                } else if (tname == opts.table_prefix + "/fused/stddevs" &&
                           std::holds_alternative<std::vector<double>>(
                               df.value)) {
                  fused_stddevs = std::get<std::vector<double>>(df.value);
                }
              }
            }
          } else if (wf.opcode == vision::nt4::WsOpcode::kPing) {
            auto pong = vision::nt4::EncodeWsFrame(
                vision::nt4::WsOpcode::kPong, wf.payload.data(),
                wf.payload.size(), false);
            SendAllFd(cfd, pong.data(), pong.size());
          } else if (wf.opcode == vision::nt4::WsOpcode::kClose) {
            ::close(cfd);
            goto next_client;
          }
        }
      }

      if (now_ns - last_print_ns >= kStatusPrintIntervalNs) {
        std::printf(
            "fused has_target=%s pose=(%.3f, %.3f, %.3f) std=(%.3f, %.3f, %.3f)\n",
            fused_has_target ? "true" : "false", fused_pose3d.x_m,
            fused_pose3d.y_m, fused_pose3d.z_m,
            fused_stddevs.size() > 0 ? fused_stddevs[0] : 0.0,
            fused_stddevs.size() > 1 ? fused_stddevs[1] : 0.0,
            fused_stddevs.size() > 2 ? fused_stddevs[2] : 0.0);
        std::fflush(stdout);
        last_print_ns = now_ns;
      }
    }
    ::close(cfd);
  next_client:;
  }

  ::close(listen_fd);
  return 0;
}
