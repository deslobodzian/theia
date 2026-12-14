// Testonly driver binary that feeds raw NT4 topic snapshots & struct bytes
// captured from real pyntcore directly into VisionNt4Consumer::Periodic().

#include <cstdint>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "deploy/wpilib_2027/wpilib_2027_shim.hpp"
#include "deploy/wpilib_2027/VisionNt4Consumer.hpp"

namespace {

constexpr int kHexAlphaBaseValue = 10;
constexpr unsigned kHexNibbleBits = 4u;
constexpr size_t kSwerveModuleCount = 4;

int HexNibble(char c) noexcept {
  if (c >= '0' && c <= '9') return c - '0';
  if (c >= 'a' && c <= 'f') return kHexAlphaBaseValue + (c - 'a');
  if (c >= 'A' && c <= 'F') return kHexAlphaBaseValue + (c - 'A');
  return -1;
}

std::vector<uint8_t> DecodeHex(const std::string& hex) {
  std::vector<uint8_t> out;
  if (hex.size() % 2 != 0) return out;
  out.reserve(hex.size() / 2);
  for (size_t i = 0; i < hex.size(); i += 2) {
    const int hi = HexNibble(hex[i]);
    const int lo = HexNibble(hex[i + 1]);
    if (hi < 0 || lo < 0) return {};
    out.push_back(static_cast<uint8_t>((hi << kHexNibbleBits) | lo));
  }
  return out;
}

}  // namespace

int main() {
  const std::string input((std::istreambuf_iterator<char>(std::cin)),
                          std::istreambuf_iterator<char>());
  const auto req = nlohmann::json::parse(input);

  auto inst = wpi::nt::NetworkTableInstance::GetDefault();
  auto st = inst.state();

  vision::wpilib2027::VisionNt4ConsumerConfig cfg;
  cfg.table_prefix = req.value("table_prefix", "/vision");
  cfg.expected_layout_hash = req.value("expected_layout_hash", "");
  vision::wpilib2027::VisionNt4Consumer consumer(inst, cfg);
  wpi::math::SwerveDrivePoseEstimator<kSwerveModuleCount> estimator;

  const std::string prefix = cfg.table_prefix;
  nlohmann::json results = nlohmann::json::array();

  for (const auto& step : req.at("steps")) {
    const int64_t now_us = step.at("now_us").get<int64_t>();
    st->ints[prefix + "/heartbeat"] = step.value("heartbeat", int64_t{0});
    st->bools[prefix + "/healthy"] = step.value("healthy", false);
    st->bools[prefix + "/demo"] = step.value("demo", false);
    st->bools[prefix + "/replay"] = step.value("replay", false);
    st->strings[prefix + "/source"] = step.value("source", std::string(""));
    st->bools[prefix + "/fused/disagreement_alert"] =
        step.value("disagreement_alert", false);
    st->strings[prefix + "/field_layout_hash"] =
        step.value("layout_hash", std::string(""));

    if (step.contains("observations_hex")) {
      for (const auto& hex : step.at("observations_hex")) {
        auto raw = DecodeHex(hex.get<std::string>());
        st->raw_queues[prefix + "/fused/observation"].push_back(
            wpi::nt::TimestampedObject<std::vector<uint8_t>>{now_us,
                                                             std::move(raw)});
      }
    }

    const auto now_ns = wpi::units::nanosecond_t{
        static_cast<double>(now_us * vision::wpilib2027::kNsPerUs)};
    const size_t accepted =
        consumer.Periodic(estimator, wpi::math::Rotation2d{0.0}, now_ns);

    results.push_back({
        {"accepted", accepted},
        {"total_accepted", consumer.AcceptedCount()},
        {"heartbeat_alive", consumer.IsHeartbeatAlive(now_ns)},
        {"latest_heartbeat", consumer.LatestHeartbeat()},
        {"live_source", consumer.IsLiveSource()},
        {"healthy", consumer.IsHealthy(now_ns)},
    });
  }

  std::cout << results.dump() << "\n";
  return 0;
}
