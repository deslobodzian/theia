#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <string>
#include <string_view>

#include <nlohmann/json.hpp>

namespace vision {

// WPILib /FMSInfo/FMSControlData bitmask constants (HAL_ControlWord layout).
inline constexpr int32_t kFmsControlEnabledBit = 0x01;
inline constexpr int32_t kFmsControlAutonomousBit = 0x02;
inline constexpr int32_t kFmsControlTestBit = 0x04;
inline constexpr int32_t kFmsControlEmergencyStopBit = 0x08;
inline constexpr int32_t kFmsControlFmsAttachedBit = 0x10;
inline constexpr int32_t kFmsControlDsAttachedBit = 0x20;

// WPILib /FMSInfo/MatchType enum values.
inline constexpr int32_t kFmsMatchTypeNone = 0;
inline constexpr int32_t kFmsMatchTypePractice = 1;
inline constexpr int32_t kFmsMatchTypeQualification = 2;
inline constexpr int32_t kFmsMatchTypeElimination = 3;

// Maximum sanitized match label length embedded into match directory IDs.
inline constexpr size_t kMaxFmsSanitizedLabelLen = 48u;

struct FmsState {
  bool connected{false};
  int32_t control_word{0};
  std::string event_name;
  int32_t match_type{kFmsMatchTypeNone};
  int32_t match_number{0};
  int32_t replay_number{0};
  bool is_red_alliance{false};
  int64_t last_update_ns{0};

  [[nodiscard]] bool enabled() const noexcept {
    return connected && ((control_word & kFmsControlEnabledBit) != 0);
  }
  [[nodiscard]] bool autonomous() const noexcept {
    return connected && ((control_word & kFmsControlAutonomousBit) != 0);
  }
  [[nodiscard]] bool test_mode() const noexcept {
    return connected && ((control_word & kFmsControlTestBit) != 0);
  }
  [[nodiscard]] bool e_stopped() const noexcept {
    return connected && ((control_word & kFmsControlEmergencyStopBit) != 0);
  }
  [[nodiscard]] bool fms_attached() const noexcept {
    return connected && ((control_word & kFmsControlFmsAttachedBit) != 0);
  }
  [[nodiscard]] bool ds_attached() const noexcept {
    return connected && ((control_word & kFmsControlDsAttachedBit) != 0);
  }

  [[nodiscard]] std::string MatchTypeLabel() const {
    switch (match_type) {
      case kFmsMatchTypePractice:
        return "Practice";
      case kFmsMatchTypeQualification:
        return "Qualification";
      case kFmsMatchTypeElimination:
        return "Elimination";
      default:
        return "None";
    }
  }

  [[nodiscard]] std::string MatchLabel() const {
    std::string ev = TrimAscii(event_name);
    std::string code;
    if (match_number > 0) {
      switch (match_type) {
        case kFmsMatchTypePractice:
          code = ev.empty() ? ("Practice " + std::to_string(match_number))
                            : ("P" + std::to_string(match_number));
          break;
        case kFmsMatchTypeQualification:
          code = "Q" + std::to_string(match_number);
          break;
        case kFmsMatchTypeElimination:
          code = "E" + std::to_string(match_number);
          break;
        default:
          code = "M" + std::to_string(match_number);
          break;
      }
      if (replay_number > 0) {
        code += " r" + std::to_string(replay_number);
      }
    }
    if (!ev.empty() && !code.empty()) {
      return ev + " " + code;
    }
    return !ev.empty() ? ev : code;
  }

  [[nodiscard]] std::string SanitizedFileLabel() const {
    return SanitizeLabelForFilename(MatchLabel());
  }

  [[nodiscard]] nlohmann::json ToJson() const {
    return {
        {"connected", connected},
        {"control_word", control_word},
        {"enabled", enabled()},
        {"autonomous", autonomous()},
        {"test_mode", test_mode()},
        {"e_stopped", e_stopped()},
        {"fms_attached", fms_attached()},
        {"ds_attached", ds_attached()},
        {"event_name", event_name},
        {"match_type", match_type},
        {"match_type_label", MatchTypeLabel()},
        {"match_number", match_number},
        {"replay_number", replay_number},
        {"is_red_alliance", is_red_alliance},
        {"match_label", MatchLabel()},
    };
  }

  static FmsState FromJson(const nlohmann::json& j) {
    FmsState s;
    if (!j.is_object()) return s;
    if (j.contains("connected") && j["connected"].is_boolean()) {
      s.connected = j["connected"].get<bool>();
    }
    if (j.contains("control_word") && j["control_word"].is_number_integer()) {
      s.control_word = j["control_word"].get<int32_t>();
    }
    if (j.contains("event_name") && j["event_name"].is_string()) {
      s.event_name = j["event_name"].get<std::string>();
    }
    if (j.contains("match_type") && j["match_type"].is_number_integer()) {
      s.match_type = j["match_type"].get<int32_t>();
    }
    if (j.contains("match_number") && j["match_number"].is_number_integer()) {
      s.match_number = std::max<int32_t>(0, j["match_number"].get<int32_t>());
    }
    if (j.contains("replay_number") && j["replay_number"].is_number_integer()) {
      s.replay_number = std::max<int32_t>(0, j["replay_number"].get<int32_t>());
    }
    if (j.contains("is_red_alliance") && j["is_red_alliance"].is_boolean()) {
      s.is_red_alliance = j["is_red_alliance"].get<bool>();
    }
    return s;
  }

  static std::string SanitizeLabelForFilename(
      std::string_view raw, size_t max_len = kMaxFmsSanitizedLabelLen) {
    std::string out;
    out.reserve(std::min(raw.size(), max_len));
    bool prev_underscore = true;
    for (char ch : raw) {
      const unsigned char uc = static_cast<unsigned char>(ch);
      if (std::isalnum(uc) != 0 || ch == '-') {
        out.push_back(ch);
        prev_underscore = false;
      } else if (!prev_underscore) {
        out.push_back('_');
        prev_underscore = true;
      }
      if (out.size() >= max_len) break;
    }
    while (!out.empty() && (out.back() == '_' || out.back() == '-')) {
      out.pop_back();
    }
    while (!out.empty() && (out.front() == '_' || out.front() == '-')) {
      out.erase(out.begin());
    }
    return out;
  }

  bool operator==(const FmsState&) const = default;

 private:
  static std::string TrimAscii(std::string_view s) {
    size_t start = 0;
    while (start < s.size() &&
           std::isspace(static_cast<unsigned char>(s[start])) != 0) {
      ++start;
    }
    size_t end = s.size();
    while (end > start &&
           std::isspace(static_cast<unsigned char>(s[end - 1])) != 0) {
      --end;
    }
    return std::string(s.substr(start, end - start));
  }
};

// Compares observable FMS fields (ignoring last_update_ns) for state-version
// change detection in VisionServer.
inline bool FmsLogicalStateEqual(const FmsState& a,
                                 const FmsState& b) noexcept {
  return a.connected == b.connected && a.control_word == b.control_word &&
         a.event_name == b.event_name && a.match_type == b.match_type &&
         a.match_number == b.match_number &&
         a.replay_number == b.replay_number &&
         a.is_red_alliance == b.is_red_alliance;
}

}  // namespace vision
