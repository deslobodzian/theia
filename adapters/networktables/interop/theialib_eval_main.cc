// Testonly driver binary that feeds raw NT4 topic snapshots & struct bytes
// captured from real pyntcore directly into theia::TheiaVision and
// theia::TheiaCamera.

#include <cstdint>
#include <iostream>
#include <iterator>
#include <nlohmann/json.hpp>
#include <string>
#include <vector>

#include "clients/wpilib/tests/wpilib_2027_test_shim.hpp"
#include "theia/TheiaCamera.hpp"
#include "theia/TheiaVision.hpp"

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

  theia::Config cfg;
  cfg.table_prefix = req.value("table_prefix", "/vision");
  cfg.expected_layout_hash = req.value("expected_layout_hash", "");
  cfg.allow_demo_source = req.value("allow_demo_source", false);
  cfg.allow_replay_source = req.value("allow_replay_source", false);

  theia::TheiaVision vision(inst, cfg);
  wpi::math::SwerveDrivePoseEstimator<kSwerveModuleCount> estimator;

  const std::string camera_name = req.value("camera_name", "");
  theia::TheiaCamera cam;
  const bool has_cam = !camera_name.empty();
  if (has_cam) {
    cam = vision.GetCamera(camera_name);
  }

  const std::string prefix = vision.TablePrefix();
  nlohmann::json results = nlohmann::json::array();

  for (const auto& step : req.at("steps")) {
    const int64_t now_us = step.at("now_us").get<int64_t>();
    const int64_t now_ns_i64 = now_us * theia::kNsPerUs;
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
            wpi::nt::Timestamped<std::vector<uint8_t>>{now_ns_i64, now_ns_i64,
                                                       std::move(raw)});
      }
    }

    const auto now_ns =
        wpi::units::nanosecond_t{static_cast<double>(now_ns_i64)};
    const size_t accepted =
        vision.UpdatePoseEstimator(estimator, wpi::math::Rotation2d{0.0}, now_ns);
    const theia::SystemStatus status = vision.GetStatus(now_ns);

    bool cam_obs_valid = false;
    if (has_cam) {
      st->bools[cam.TopicPrefix() + "/healthy"] =
          step.value("camera_healthy", false);
      if (step.contains("camera_observation_hex")) {
        st->raw_latest[cam.TopicPrefix() + "/observation"] =
            DecodeHex(step.at("camera_observation_hex").get<std::string>());
      }
      cam_obs_valid = cam.LatestValidObservation(now_ns).has_value();
    }

    results.push_back({
        {"accepted", accepted},
        {"total_accepted", status.accepted_count},
        {"rejected", status.rejected_count},
        {"heartbeat_alive", status.connected},
        {"connected", status.connected},
        {"healthy", status.healthy},
        {"latest_heartbeat", status.latest_heartbeat},
        {"source_allowed", status.source_allowed},
        {"last_rejection_reason",
         std::string(theia::RejectionReasonToString(
             status.last_rejection_reason))},
        {"camera_obs_valid", cam_obs_valid},
    });
  }

  std::cout << results.dump() << "\n";
  return 0;
}
