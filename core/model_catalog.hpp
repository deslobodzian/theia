#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace vision {

// Current model & 3D field asset catalog schema version.
inline constexpr int kModelCatalogSchemaVersion = 1;
// Maximum accepted model_catalog.json file size (4 MiB).
inline constexpr size_t kMaxModelCatalogFileBytes = 4u * 1024u * 1024u;
// Streaming read chunk size for file SHA-256 verification (64 KiB).
inline constexpr size_t kModelCatalogSha256ChunkBytes = 64u * 1024u;

enum class ModelCatalogSourceType {
  kDirectFile,  // Single file via `url` + `sha256`
  kZipArchive,  // Zip archive via `archive_url` + `archive_sha256` + `archive_size_bytes`
  kMultiFile,   // Multi-file bundle via `files[]`
};

struct ModelCatalogFile {
  std::string rel_path;
  std::string url;
  std::string sha256;
  uint64_t size_bytes{0};

  nlohmann::json ToJson() const;
};

struct ModelCatalogEntry {
  std::string id;
  std::string name;
  std::string display_name;
  std::string description;
  std::string kind;        // "ml_depth" | "ml_object" | "field_3d"
  std::string runtime;     // e.g. "coreml", "onnx", "metal"
  std::string target_dir;  // "models" | "fields"
  bool default_sync{false};
  uint64_t size_bytes{0};
  nlohmann::json recommended_config = nlohmann::json::object();

  ModelCatalogSourceType source_type{ModelCatalogSourceType::kDirectFile};
  // Populated when source_type == kDirectFile.
  std::string url;
  std::string sha256;
  // Populated when source_type == kZipArchive.
  std::string archive_url;
  std::string archive_sha256;
  uint64_t archive_size_bytes{0};
  // Populated when source_type == kMultiFile.
  std::vector<ModelCatalogFile> files;

  nlohmann::json ToJson() const;
};

struct ModelCatalog {
  int schema_version{kModelCatalogSchemaVersion};
  std::vector<ModelCatalogEntry> assets;

  const ModelCatalogEntry* FindById(std::string_view id) const noexcept;
  const ModelCatalogEntry* FindByName(std::string_view name) const noexcept;
  nlohmann::json ToJson() const;
};

// Fail-closed validation helpers for SHA-256 digests, asset names, relative
// bundle paths, and HTTPS download URLs.
bool IsValidSha256Hex(std::string_view hex) noexcept;
bool IsSafeCatalogAssetName(std::string_view name) noexcept;
bool IsSafeCatalogRelPath(std::string_view rel_path) noexcept;
bool IsAllowedCatalogHttpsUrl(std::string_view url) noexcept;

// Parses and validates a catalog from JSON or disk. Fails closed on malformed
// schemas, traversal paths, non-https URLs, invalid SHA-256 digests, or
// duplicate asset IDs/names.
bool LoadModelCatalogFromJson(const nlohmann::json& doc, ModelCatalog* out,
                              std::string* error = nullptr);
bool LoadModelCatalogFromFile(const std::filesystem::path& path,
                              ModelCatalog* out, std::string* error = nullptr);

// Streams a non-symlink regular file through //core:sha256 and outputs its
// lowercase 64-character hex digest.
bool ComputeFileSha256(const std::filesystem::path& path, std::string* hex_out,
                       std::string* error = nullptr);

// Computes SHA-256 of `path` and verifies exact match with `expected_sha256`
// (which must be a valid 64-character lowercase hex string).
bool VerifyFileSha256(const std::filesystem::path& path,
                      std::string_view expected_sha256,
                      std::string* actual_out = nullptr,
                      std::string* error = nullptr);

// Returns the expected local filesystem path for `entry` under `models_dir`
// (for target_dir == "models") or `fields_dir` (for target_dir == "fields").
std::filesystem::path ResolveCatalogEntryPath(
    const ModelCatalogEntry& entry, const std::filesystem::path& models_dir,
    const std::filesystem::path& fields_dir);

// Checks whether `entry` is cleanly installed on disk without symlinks.
bool IsCatalogEntryInstalled(const ModelCatalogEntry& entry,
                             const std::filesystem::path& models_dir,
                             const std::filesystem::path& fields_dir) noexcept;

}  // namespace vision
