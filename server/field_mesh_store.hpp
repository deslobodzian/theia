#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace vision::server {

// Maximum uploaded 3D field CAD (.glb) payload size (128 MiB).
inline constexpr size_t kMaxFieldMeshUploadBytes = 128u * 1024u * 1024u;
// Maximum number of top-level .glb meshes returned by directory scans.
inline constexpr size_t kMaxListedFieldMeshes = 256u;
// Maximum field mesh filename length in bytes (POSIX NAME_MAX).
inline constexpr size_t kMaxFieldMeshFilenameBytes = 255u;
// Minimum alphanumeric token length when matching .glb stems to FieldLayout
// names/paths (avoids spurious single-character token matches).
inline constexpr size_t kMinFieldMeshTokenLen = 2u;

// glTF 2.0 binary container (.glb) 12-byte little-endian header contract:
//   [0..3]  uint32 magic   == 0x46546C67 ("glTF")
//   [4..7]  uint32 version == 2
//   [8..11] uint32 length  == total file length in bytes (>= 12)
inline constexpr size_t kGlbHeaderBytes = 12u;
inline constexpr uint32_t kGlbMagic = 0x46546C67u;
inline constexpr uint32_t kGlbVersion2 = 2u;
static_assert(kGlbHeaderBytes == 3u * sizeof(uint32_t));

struct FieldMeshEntry {
  std::string name;
  std::string path;
  uint64_t size_bytes{0};
  std::string modified_iso;

  nlohmann::json ToJson() const;
};

enum class FieldMeshUploadStatus : uint8_t {
  kOk = 0,
  kInvalidRequest = 1,
  kPayloadTooLarge = 2,
  kIoError = 3,
  kAborted = 4,
};

struct FieldMeshUploadResult {
  FieldMeshUploadStatus status{FieldMeshUploadStatus::kOk};
  FieldMeshEntry mesh{};
  std::string error;
};

// Optional synchronization gate invoked ONLY around the final atomic rename
// commit step (never during disk writes or fsync). Returning false aborts the
// commit cleanly and deletes staged temporary files.
using FieldMeshCommitGateFn =
    std::function<bool(std::function<bool()> commit_fn)>;

// Default persistent 3D field CAD mesh directory (~/.config/frc-vision/fields).
std::filesystem::path DefaultFieldsDir();

// Validates a `.glb` field mesh filename (basename only, no traversal,
// dotfiles, control chars, or non-.glb extension) before reading request
// bodies.
bool ValidateFieldMeshFilename(std::string_view raw_filename,
                               std::string* error = nullptr);

// Validates the 12-byte glTF 2.0 .glb binary header (magic, version 2, and
// non-truncated declared length).
bool ValidateGlbHeader(std::span<const uint8_t> bytes,
                       std::string* error = nullptr);

// Scans top-level regular .glb files in `dir`. Returns empty if `dir` does not
// exist; skips dotfiles and never follows symlinks.
std::vector<FieldMeshEntry> ListFieldMeshesInDirectory(
    const std::filesystem::path& dir);

// Validates and atomically saves an uploaded glTF 2.0 .glb file into
// `fields_dir`. Fails closed on path traversal, dotfiles, control characters,
// non-.glb extensions, invalid GLB header, empty payload, or oversized payload.
// All disk write/fsync work executes strictly outside `commit_gate`.
FieldMeshUploadResult SaveUploadedFieldMesh(
    const std::filesystem::path& fields_dir,
    std::string_view raw_filename,
    std::span<const uint8_t> bytes,
    FieldMeshCommitGateFn commit_gate = {});

// Safely resolves a basename `.glb` file strictly inside `fields_dir`, failing
// closed on traversal, dotfiles, symlinks, non-regular files, or missing files.
bool ResolveFieldMeshPath(const std::filesystem::path& fields_dir,
                          std::string_view mesh_name,
                          std::filesystem::path* resolved_out,
                          std::string* error = nullptr);

// Ranks candidate `.glb` meshes for automatic selection against an active
// FieldLayout's `layout_name` and `layout_path` stem. Prefers meshes whose
// lowercase stem shares the most tokens (e.g. "2026" + "rebuilt") with the
// layout, breaks positive ties by fewer unmatched stem tokens, and falls back
// to deterministic lexicographical filename order.
std::vector<FieldMeshEntry> RankFieldMeshesForLayout(
    std::vector<FieldMeshEntry> entries,
    std::string_view layout_name,
    std::string_view layout_path);

}  // namespace vision::server
