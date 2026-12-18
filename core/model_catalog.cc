#include "core/model_catalog.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <fstream>
#include <unordered_set>

#include "core/sha256.hpp"

namespace vision {
namespace {

constexpr std::string_view kHttpsPrefix = "https://";
constexpr size_t kMaxAssetIdLength = 128u;
constexpr size_t kMaxAssetNameLength = 200u;
constexpr size_t kMaxRelPathLength = 512u;
constexpr size_t kMaxUrlLength = 2048u;
constexpr unsigned char kMinPrintableAscii = 0x21u;
constexpr unsigned char kMaxPrintableAscii = 0x7Eu;
constexpr char kHexDigits[] = "0123456789abcdef";

bool IsValidAssetId(std::string_view id) noexcept {
  if (id.empty() || id.size() > kMaxAssetIdLength) return false;
  if (!std::isalnum(static_cast<unsigned char>(id.front()))) return false;
  for (char c : id) {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (!(std::isalnum(uc) || c == '-' || c == '_' || c == '.')) {
      return false;
    }
  }
  return true;
}

bool EndsWithIgnoreCase(std::string_view s, std::string_view suffix) noexcept {
  if (s.size() < suffix.size()) return false;
  const size_t offset = s.size() - suffix.size();
  for (size_t i = 0; i < suffix.size(); ++i) {
    const unsigned char a = static_cast<unsigned char>(s[offset + i]);
    const unsigned char b = static_cast<unsigned char>(suffix[i]);
    if (std::tolower(a) != std::tolower(b)) return false;
  }
  return true;
}

bool HasAllowedExtensionForTargetDir(std::string_view name,
                                     std::string_view target_dir) noexcept {
  if (target_dir == "models") {
    return EndsWithIgnoreCase(name, ".mlpackage") ||
           EndsWithIgnoreCase(name, ".mlmodelc") ||
           EndsWithIgnoreCase(name, ".mlmodel") ||
           EndsWithIgnoreCase(name, ".onnx");
  }
  if (target_dir == "fields") {
    return EndsWithIgnoreCase(name, ".glb");
  }
  return false;
}

bool IsValidCatalogKind(std::string_view kind) noexcept {
  return kind == "ml_depth" || kind == "ml_object" || kind == "field_3d";
}

bool IsValidTargetDir(std::string_view target_dir) noexcept {
  return target_dir == "models" || target_dir == "fields";
}

bool ReadRequiredString(const nlohmann::json& obj, const char* key,
                        std::string* out, std::string* error) {
  if (!obj.contains(key) || !obj[key].is_string()) {
    if (error) {
      *error = std::string("model_catalog: missing or non-string field '") +
               key + "'";
    }
    return false;
  }
  *out = obj[key].get<std::string>();
  return true;
}

bool ReadRequiredPositiveU64(const nlohmann::json& obj, const char* key,
                             uint64_t* out, std::string* error) {
  if (!obj.contains(key) || !obj[key].is_number_integer()) {
    if (error) {
      *error = std::string("model_catalog: missing or non-integer field '") +
               key + "'";
    }
    return false;
  }
  if (obj[key].is_number_unsigned()) {
    const uint64_t v = obj[key].get<uint64_t>();
    if (v == 0u) {
      if (error) {
        *error = std::string("model_catalog: field '") + key +
                 "' must be positive";
      }
      return false;
    }
    *out = v;
    return true;
  }
  const int64_t v = obj[key].get<int64_t>();
  if (v <= 0) {
    if (error) {
      *error = std::string("model_catalog: field '") + key +
               "' must be positive";
    }
    return false;
  }
  *out = static_cast<uint64_t>(v);
  return true;
}

// Verifies that every path component relative to `root` down to `rel_path`
// exists without traversing any symlinks, ending in a regular non-empty file.
bool IsRegularNonSymlinkUnderRoot(const std::filesystem::path& root,
                                  std::string_view rel_path) noexcept {
  std::error_code ec;
  std::filesystem::path cur = root;
  size_t pos = 0;
  while (pos < rel_path.size()) {
    const size_t slash = rel_path.find('/', pos);
    const std::string_view seg = (slash == std::string_view::npos)
                                     ? rel_path.substr(pos)
                                     : rel_path.substr(pos, slash - pos);
    cur /= std::filesystem::path(seg);
    const auto st = std::filesystem::symlink_status(cur, ec);
    if (ec || !std::filesystem::exists(st) ||
        std::filesystem::is_symlink(st)) {
      return false;
    }
    const bool is_last = (slash == std::string_view::npos);
    if (is_last) {
      if (!std::filesystem::is_regular_file(st)) return false;
      const uintmax_t sz = std::filesystem::file_size(cur, ec);
      return !ec && sz > 0u;
    }
    if (!std::filesystem::is_directory(st)) return false;
    pos = slash + 1u;
  }
  return false;
}

}  // namespace

nlohmann::json ModelCatalogFile::ToJson() const {
  return nlohmann::json{
      {"rel_path", rel_path},
      {"url", url},
      {"sha256", sha256},
      {"size_bytes", size_bytes},
  };
}

nlohmann::json ModelCatalogEntry::ToJson() const {
  nlohmann::json j = {
      {"id", id},
      {"name", name},
      {"display_name", display_name},
      {"description", description},
      {"kind", kind},
      {"runtime", runtime},
      {"target_dir", target_dir},
      {"default_sync", default_sync},
      {"size_bytes", size_bytes},
      {"recommended_config", recommended_config},
  };
  switch (source_type) {
    case ModelCatalogSourceType::kDirectFile:
      j["url"] = url;
      j["sha256"] = sha256;
      break;
    case ModelCatalogSourceType::kZipArchive:
      j["archive_url"] = archive_url;
      j["archive_sha256"] = archive_sha256;
      j["archive_size_bytes"] = archive_size_bytes;
      break;
    case ModelCatalogSourceType::kMultiFile: {
      nlohmann::json arr = nlohmann::json::array();
      for (const auto& f : files) {
        arr.push_back(f.ToJson());
      }
      j["files"] = std::move(arr);
      break;
    }
  }
  return j;
}

const ModelCatalogEntry* ModelCatalog::FindById(
    std::string_view id) const noexcept {
  for (const auto& a : assets) {
    if (a.id == id) return &a;
  }
  return nullptr;
}

const ModelCatalogEntry* ModelCatalog::FindByName(
    std::string_view name) const noexcept {
  for (const auto& a : assets) {
    if (a.name == name) return &a;
  }
  return nullptr;
}

nlohmann::json ModelCatalog::ToJson() const {
  nlohmann::json arr = nlohmann::json::array();
  for (const auto& a : assets) {
    arr.push_back(a.ToJson());
  }
  return nlohmann::json{
      {"schema_version", schema_version},
      {"assets", std::move(arr)},
  };
}

bool IsValidSha256Hex(std::string_view hex) noexcept {
  if (hex.size() != kSha256HexLength) return false;
  for (char c : hex) {
    const bool digit = (c >= '0' && c <= '9');
    const bool lower_hex = (c >= 'a' && c <= 'f');
    if (!digit && !lower_hex) return false;
  }
  return true;
}

bool IsSafeCatalogAssetName(std::string_view name) noexcept {
  if (name.empty() || name.size() > kMaxAssetNameLength) return false;
  if (name == "." || name == ".." || name.front() == '.' ||
      name.front() == '-') {
    return false;
  }
  if (name.find("..") != std::string_view::npos) return false;
  for (char c : name) {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (uc < kMinPrintableAscii || uc > kMaxPrintableAscii) return false;
    if (c == '/' || c == '\\' || c == ':') return false;
  }
  return true;
}

bool IsSafeCatalogRelPath(std::string_view rel_path) noexcept {
  if (rel_path.empty() || rel_path.size() > kMaxRelPathLength) return false;
  if (rel_path.front() == '/' || rel_path.back() == '/') return false;
  for (char c : rel_path) {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (uc < kMinPrintableAscii || uc > kMaxPrintableAscii) return false;
    if (c == '\\' || c == ':') return false;
  }
  size_t pos = 0;
  while (pos < rel_path.size()) {
    const size_t slash = rel_path.find('/', pos);
    const std::string_view seg = (slash == std::string_view::npos)
                                     ? rel_path.substr(pos)
                                     : rel_path.substr(pos, slash - pos);
    if (seg.empty() || seg == "." || seg == "..") return false;
    if (slash == std::string_view::npos) break;
    pos = slash + 1u;
  }
  return true;
}

bool IsAllowedCatalogHttpsUrl(std::string_view url) noexcept {
  if (url.size() <= kHttpsPrefix.size() || url.size() > kMaxUrlLength) {
    return false;
  }
  if (url.substr(0, kHttpsPrefix.size()) != kHttpsPrefix) return false;
  for (char c : url) {
    const unsigned char uc = static_cast<unsigned char>(c);
    if (uc < kMinPrintableAscii || uc > kMaxPrintableAscii) return false;
  }
  const std::string_view rest = url.substr(kHttpsPrefix.size());
  const size_t slash = rest.find('/');
  const std::string_view authority =
      (slash == std::string_view::npos) ? rest : rest.substr(0, slash);
  // Require a non-empty host with no embedded userinfo credentials ('@') and a
  // non-empty path component after the host.
  if (authority.empty() || authority.find('@') != std::string_view::npos ||
      authority.front() == '.' || authority.back() == '.') {
    return false;
  }
  if (slash == std::string_view::npos || slash + 1u >= rest.size()) {
    return false;
  }
  return true;
}

bool LoadModelCatalogFromJson(const nlohmann::json& doc, ModelCatalog* out,
                              std::string* error) {
  if (!out) {
    if (error) *error = "model_catalog: null output pointer";
    return false;
  }
  if (!doc.is_object()) {
    if (error) *error = "model_catalog: root must be a JSON object";
    return false;
  }
  if (!doc.contains("schema_version") ||
      !doc["schema_version"].is_number_integer()) {
    if (error) *error = "model_catalog: missing integer schema_version";
    return false;
  }
  const int version = doc["schema_version"].get<int>();
  if (version != kModelCatalogSchemaVersion) {
    if (error) {
      *error = "model_catalog: unsupported schema_version " +
               std::to_string(version);
    }
    return false;
  }
  if (!doc.contains("assets") || !doc["assets"].is_array()) {
    if (error) *error = "model_catalog: missing 'assets' array";
    return false;
  }

  ModelCatalog parsed;
  parsed.schema_version = version;
  parsed.assets.reserve(doc["assets"].size());

  std::unordered_set<std::string> seen_ids;
  std::unordered_set<std::string> seen_targets;

  for (size_t idx = 0; idx < doc["assets"].size(); ++idx) {
    const auto& aj = doc["assets"][idx];
    if (!aj.is_object()) {
      if (error) {
        *error = "model_catalog: assets[" + std::to_string(idx) +
                 "] must be a JSON object";
      }
      return false;
    }

    ModelCatalogEntry entry;
    if (!ReadRequiredString(aj, "id", &entry.id, error) ||
        !ReadRequiredString(aj, "name", &entry.name, error) ||
        !ReadRequiredString(aj, "display_name", &entry.display_name, error) ||
        !ReadRequiredString(aj, "description", &entry.description, error) ||
        !ReadRequiredString(aj, "kind", &entry.kind, error) ||
        !ReadRequiredString(aj, "runtime", &entry.runtime, error) ||
        !ReadRequiredString(aj, "target_dir", &entry.target_dir, error) ||
        !ReadRequiredPositiveU64(aj, "size_bytes", &entry.size_bytes, error)) {
      return false;
    }
    if (!aj.contains("default_sync") || !aj["default_sync"].is_boolean()) {
      if (error) {
        *error = "model_catalog: asset '" + entry.id +
                 "' missing boolean default_sync";
      }
      return false;
    }
    entry.default_sync = aj["default_sync"].get<bool>();

    if (!IsValidAssetId(entry.id)) {
      if (error) *error = "model_catalog: invalid asset id '" + entry.id + "'";
      return false;
    }
    if (!IsValidCatalogKind(entry.kind)) {
      if (error) {
        *error = "model_catalog: unsupported kind '" + entry.kind +
                 "' for asset '" + entry.id + "'";
      }
      return false;
    }
    if (!IsValidTargetDir(entry.target_dir)) {
      if (error) {
        *error = "model_catalog: invalid target_dir '" + entry.target_dir +
                 "' for asset '" + entry.id + "'";
      }
      return false;
    }
    const bool kind_matches_dir =
        (entry.kind == "field_3d" && entry.target_dir == "fields") ||
        (entry.kind != "field_3d" && entry.target_dir == "models");
    if (!kind_matches_dir) {
      if (error) {
        *error = "model_catalog: kind '" + entry.kind +
                 "' does not match target_dir '" + entry.target_dir + "'";
      }
      return false;
    }
    if (!IsSafeCatalogAssetName(entry.name) ||
        !HasAllowedExtensionForTargetDir(entry.name, entry.target_dir)) {
      if (error) {
        *error = "model_catalog: unsafe or unsupported asset name '" +
                 entry.name + "'";
      }
      return false;
    }
    if (!seen_ids.insert(entry.id).second) {
      if (error) *error = "model_catalog: duplicate asset id '" + entry.id + "'";
      return false;
    }
    if (!seen_targets.insert(entry.target_dir + "/" + entry.name).second) {
      if (error) {
        *error = "model_catalog: duplicate asset name '" + entry.name + "'";
      }
      return false;
    }

    if (aj.contains("recommended_config")) {
      if (!aj["recommended_config"].is_object()) {
        if (error) {
          *error = "model_catalog: recommended_config must be an object for '" +
                   entry.id + "'";
        }
        return false;
      }
      entry.recommended_config = aj["recommended_config"];
    } else {
      entry.recommended_config = nlohmann::json::object();
    }

    const bool has_direct = aj.contains("url") || aj.contains("sha256");
    const bool has_archive = aj.contains("archive_url") ||
                             aj.contains("archive_sha256") ||
                             aj.contains("archive_size_bytes");
    const bool has_files = aj.contains("files");
    const int source_count = (has_direct ? 1 : 0) + (has_archive ? 1 : 0) +
                             (has_files ? 1 : 0);
    if (source_count != 1) {
      if (error) {
        *error = "model_catalog: asset '" + entry.id +
                 "' must specify exactly one source (url+sha256, "
                 "archive_url+archive_sha256+archive_size_bytes, or files[])";
      }
      return false;
    }

    if (has_direct) {
      entry.source_type = ModelCatalogSourceType::kDirectFile;
      if (!ReadRequiredString(aj, "url", &entry.url, error) ||
          !ReadRequiredString(aj, "sha256", &entry.sha256, error)) {
        return false;
      }
      if (!IsAllowedCatalogHttpsUrl(entry.url)) {
        if (error) {
          *error = "model_catalog: non-https or invalid url for '" + entry.id +
                   "'";
        }
        return false;
      }
      if (!IsValidSha256Hex(entry.sha256)) {
        if (error) {
          *error = "model_catalog: invalid sha256 for '" + entry.id + "'";
        }
        return false;
      }
    } else if (has_archive) {
      entry.source_type = ModelCatalogSourceType::kZipArchive;
      if (!ReadRequiredString(aj, "archive_url", &entry.archive_url, error) ||
          !ReadRequiredString(aj, "archive_sha256", &entry.archive_sha256,
                              error) ||
          !ReadRequiredPositiveU64(aj, "archive_size_bytes",
                                   &entry.archive_size_bytes, error)) {
        return false;
      }
      if (!IsAllowedCatalogHttpsUrl(entry.archive_url)) {
        if (error) {
          *error = "model_catalog: non-https or invalid archive_url for '" +
                   entry.id + "'";
        }
        return false;
      }
      if (!IsValidSha256Hex(entry.archive_sha256)) {
        if (error) {
          *error = "model_catalog: invalid archive_sha256 for '" + entry.id +
                   "'";
        }
        return false;
      }
    } else {
      entry.source_type = ModelCatalogSourceType::kMultiFile;
      if (!aj["files"].is_array() || aj["files"].empty()) {
        if (error) {
          *error = "model_catalog: files must be a non-empty array for '" +
                   entry.id + "'";
        }
        return false;
      }
      std::unordered_set<std::string> seen_rels;
      entry.files.reserve(aj["files"].size());
      for (const auto& fj : aj["files"]) {
        if (!fj.is_object()) {
          if (error) {
            *error = "model_catalog: file entry must be an object for '" +
                     entry.id + "'";
          }
          return false;
        }
        ModelCatalogFile f;
        if (!ReadRequiredString(fj, "rel_path", &f.rel_path, error) ||
            !ReadRequiredString(fj, "url", &f.url, error) ||
            !ReadRequiredString(fj, "sha256", &f.sha256, error) ||
            !ReadRequiredPositiveU64(fj, "size_bytes", &f.size_bytes, error)) {
          return false;
        }
        if (!IsSafeCatalogRelPath(f.rel_path)) {
          if (error) {
            *error = "model_catalog: unsafe rel_path '" + f.rel_path +
                     "' for '" + entry.id + "'";
          }
          return false;
        }
        if (!seen_rels.insert(f.rel_path).second) {
          if (error) {
            *error = "model_catalog: duplicate rel_path '" + f.rel_path +
                     "' for '" + entry.id + "'";
          }
          return false;
        }
        if (!IsAllowedCatalogHttpsUrl(f.url)) {
          if (error) {
            *error = "model_catalog: non-https or invalid file url for '" +
                     entry.id + "'";
          }
          return false;
        }
        if (!IsValidSha256Hex(f.sha256)) {
          if (error) {
            *error = "model_catalog: invalid file sha256 for '" + entry.id +
                     "'";
          }
          return false;
        }
        entry.files.push_back(std::move(f));
      }
    }

    parsed.assets.push_back(std::move(entry));
  }

  *out = std::move(parsed);
  return true;
}

bool LoadModelCatalogFromFile(const std::filesystem::path& path,
                              ModelCatalog* out, std::string* error) {
  std::error_code ec;
  // Use status() (not symlink_status) so Bazel runfiles and app-bundle
  // symlinks to shipped core/data/model_catalog.json load cleanly.
  const auto st = std::filesystem::status(path, ec);
  if (ec || !std::filesystem::exists(st) ||
      !std::filesystem::is_regular_file(st)) {
    if (error) {
      *error = "model_catalog: file does not exist or is not a regular file: " +
               path.string();
    }
    return false;
  }
  const uintmax_t size = std::filesystem::file_size(path, ec);
  if (ec || size == 0u || size > kMaxModelCatalogFileBytes) {
    if (error) {
      *error = "model_catalog: file is empty or exceeds 4 MiB cap";
    }
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (error) *error = "model_catalog: failed to open " + path.string();
    return false;
  }
  std::string raw(static_cast<size_t>(size), '\0');
  in.read(raw.data(), static_cast<std::streamsize>(size));
  if (!in || static_cast<size_t>(in.gcount()) != raw.size()) {
    if (error) *error = "model_catalog: failed to read " + path.string();
    return false;
  }
  const nlohmann::json doc =
      nlohmann::json::parse(raw.begin(), raw.end(), nullptr,
                            /*allow_exceptions=*/false);
  if (doc.is_discarded()) {
    if (error) *error = "model_catalog: invalid JSON in " + path.string();
    return false;
  }
  return LoadModelCatalogFromJson(doc, out, error);
}

bool ComputeFileSha256(const std::filesystem::path& path, std::string* hex_out,
                       std::string* error) {
  if (!hex_out) {
    if (error) *error = "sha256: null output string pointer";
    return false;
  }
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(path, ec);
  if (ec || !std::filesystem::exists(st) || std::filesystem::is_symlink(st) ||
      !std::filesystem::is_regular_file(st)) {
    if (error) {
      *error = "sha256: path is missing, a symlink, or not a regular file: " +
               path.string();
    }
    return false;
  }
  std::ifstream in(path, std::ios::binary);
  if (!in.is_open()) {
    if (error) *error = "sha256: failed to open file: " + path.string();
    return false;
  }
  Sha256State state;
  std::array<uint8_t, kModelCatalogSha256ChunkBytes> buf{};
  while (in.good()) {
    in.read(reinterpret_cast<char*>(buf.data()),
            static_cast<std::streamsize>(buf.size()));
    const std::streamsize got = in.gcount();
    if (got > 0) {
      state.Update(buf.data(), static_cast<size_t>(got));
    }
  }
  if (!in.eof() && in.fail()) {
    if (error) *error = "sha256: I/O error reading file: " + path.string();
    return false;
  }
  const auto digest = state.Finalize();
  std::string hex;
  hex.reserve(kSha256HexLength);
  for (uint8_t byte : digest) {
    hex.push_back(kHexDigits[(byte >> 4u) & 0x0Fu]);
    hex.push_back(kHexDigits[byte & 0x0Fu]);
  }
  *hex_out = std::move(hex);
  return true;
}

bool VerifyFileSha256(const std::filesystem::path& path,
                      std::string_view expected_sha256,
                      std::string* actual_out, std::string* error) {
  if (!IsValidSha256Hex(expected_sha256)) {
    if (error) *error = "sha256: expected digest is not valid 64-char hex";
    return false;
  }
  std::string actual;
  if (!ComputeFileSha256(path, &actual, error)) {
    return false;
  }
  if (actual_out) *actual_out = actual;
  if (actual != expected_sha256) {
    if (error) {
      *error = "sha256: digest mismatch (expected " +
               std::string(expected_sha256) + ", got " + actual + ")";
    }
    return false;
  }
  return true;
}

std::filesystem::path ResolveCatalogEntryPath(
    const ModelCatalogEntry& entry, const std::filesystem::path& models_dir,
    const std::filesystem::path& fields_dir) {
  const std::filesystem::path& root =
      (entry.target_dir == "fields") ? fields_dir : models_dir;
  return root / entry.name;
}

bool IsCatalogEntryInstalled(const ModelCatalogEntry& entry,
                             const std::filesystem::path& models_dir,
                             const std::filesystem::path& fields_dir) noexcept {
  if (!IsSafeCatalogAssetName(entry.name) ||
      !IsValidTargetDir(entry.target_dir)) {
    return false;
  }
  const std::filesystem::path target =
      ResolveCatalogEntryPath(entry, models_dir, fields_dir);
  std::error_code ec;
  const auto st = std::filesystem::symlink_status(target, ec);
  if (ec || !std::filesystem::exists(st) || std::filesystem::is_symlink(st)) {
    return false;
  }

  switch (entry.source_type) {
    case ModelCatalogSourceType::kDirectFile: {
      if (!std::filesystem::is_regular_file(st)) return false;
      const uintmax_t sz = std::filesystem::file_size(target, ec);
      return !ec && sz > 0u;
    }
    case ModelCatalogSourceType::kMultiFile: {
      if (!std::filesystem::is_directory(st) || entry.files.empty()) {
        return false;
      }
      for (const auto& f : entry.files) {
        if (!IsRegularNonSymlinkUnderRoot(target, f.rel_path)) {
          return false;
        }
      }
      return true;
    }
    case ModelCatalogSourceType::kZipArchive: {
      if (EndsWithIgnoreCase(entry.name, ".mlpackage")) {
        if (!std::filesystem::is_directory(st)) return false;
        return IsRegularNonSymlinkUnderRoot(target, "Manifest.json");
      }
      if (EndsWithIgnoreCase(entry.name, ".mlmodelc")) {
        if (!std::filesystem::is_directory(st)) return false;
        const auto it = std::filesystem::directory_iterator(target, ec);
        return !ec && it != std::filesystem::directory_iterator{};
      }
      if (!std::filesystem::is_regular_file(st)) return false;
      const uintmax_t sz = std::filesystem::file_size(target, ec);
      return !ec && sz > 0u;
    }
  }
  return false;
}

}  // namespace vision
