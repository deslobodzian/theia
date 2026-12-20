#include "server/field_mesh_store.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <mutex>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vision::server {
namespace {

constexpr mode_t kFieldMeshFileMode = 0644;
constexpr unsigned char kMinPrintableAscii = 0x20u;
constexpr unsigned char kAsciiDel = 0x7Fu;
constexpr std::string_view kGlbExtension = ".glb";
constexpr size_t kIsoTimestampBufBytes = 32u;

std::mutex& FieldMeshSwapMutex() {
  static std::mutex mu;
  return mu;
}

uint64_t NextTempSequence() noexcept {
  static std::atomic<uint64_t> seq{0};
  return seq.fetch_add(1, std::memory_order_relaxed);
}

std::string ToLowerAscii(std::string_view s) {
  std::string out(s);
  std::transform(out.begin(), out.end(), out.begin(), [](unsigned char c) {
    return static_cast<char>(std::tolower(c));
  });
  return out;
}

std::string FormatUtcIso8601(std::time_t unix_s) {
  std::tm utc_tm{};
  if (::gmtime_r(&unix_s, &utc_tm) == nullptr) {
    return "";
  }
  char buf[kIsoTimestampBufBytes];
  const size_t n =
      std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &utc_tm);
  return (n > 0) ? std::string(buf, n) : std::string{};
}

uint32_t ReadLeU32(const uint8_t* ptr) noexcept {
  return static_cast<uint32_t>(ptr[0]) |
         (static_cast<uint32_t>(ptr[1]) << 8) |
         (static_cast<uint32_t>(ptr[2]) << 16) |
         (static_cast<uint32_t>(ptr[3]) << 24);
}

bool IsPathStrictlyInsideDir(const std::filesystem::path& candidate,
                             const std::filesystem::path& dir) {
  std::error_code ec;
  const auto canon_dir = std::filesystem::weakly_canonical(dir, ec);
  if (ec || canon_dir.empty()) return false;
  const auto canon_target = std::filesystem::weakly_canonical(candidate, ec);
  if (ec || canon_target.empty()) return false;
  const auto rel = canon_target.lexically_relative(canon_dir);
  if (rel.empty() || rel == ".") return false;
  auto it = rel.begin();
  if (it == rel.end() || *it == "..") return false;
  return true;
}

void FsyncDirectoryBestEffort(const std::filesystem::path& dir) noexcept {
  const int dir_fd = ::open(dir.c_str(), O_RDONLY | O_CLOEXEC);
  if (dir_fd >= 0) {
    (void)::fsync(dir_fd);
    ::close(dir_fd);
  }
}

bool WriteTempFileAndSync(const std::filesystem::path& tmp_path,
                          std::span<const uint8_t> bytes,
                          std::string* error) {
  const int fd = ::open(tmp_path.c_str(),
                        O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC,
                        kFieldMeshFileMode);
  if (fd < 0) {
    if (error) {
      *error = "failed creating temporary field mesh file: " +
               std::string(std::strerror(errno));
    }
    return false;
  }
  size_t offset = 0;
  bool ok = true;
  while (offset < bytes.size()) {
    const ssize_t n =
        ::write(fd, bytes.data() + offset, bytes.size() - offset);
    if (n < 0) {
      if (errno == EINTR) continue;
      if (error) {
        *error = "failed writing field mesh data: " +
                 std::string(std::strerror(errno));
      }
      ok = false;
      break;
    }
    offset += static_cast<size_t>(n);
  }
  if (ok) {
#if defined(__APPLE__)
    if (::fcntl(fd, F_FULLFSYNC) != 0) {
      ok = (::fsync(fd) == 0);
    }
#else
    ok = (::fsync(fd) == 0);
#endif
    if (!ok && error) {
      *error = "failed syncing field mesh file to disk: " +
               std::string(std::strerror(errno));
    }
  }
  ::close(fd);
  if (!ok) {
    std::error_code ec;
    std::filesystem::remove(tmp_path, ec);
  }
  return ok;
}

bool InspectFieldMeshEntry(const std::filesystem::path& fields_dir,
                           const std::string& entry_name,
                           FieldMeshEntry* out) {
  if (!out || !ValidateFieldMeshFilename(entry_name, nullptr)) return false;
  const std::filesystem::path entry_path = fields_dir / entry_name;
  struct stat st {};
  if (::lstat(entry_path.c_str(), &st) != 0) return false;
  if (S_ISLNK(st.st_mode) || !S_ISREG(st.st_mode)) return false;

  out->name = entry_name;
  out->path = entry_name;
  out->size_bytes = st.st_size > 0 ? static_cast<uint64_t>(st.st_size) : 0u;
  out->modified_iso = FormatUtcIso8601(st.st_mtime);
  return true;
}

struct ScopedPathCleanup {
  std::filesystem::path path;
  ~ScopedPathCleanup() {
    if (!path.empty()) {
      std::error_code ec;
      std::filesystem::remove(path, ec);
    }
  }
};

std::unordered_set<std::string> TokenizeFieldNameLower(std::string_view text) {
  std::unordered_set<std::string> tokens;
  std::string cur;
  enum class CharClass : uint8_t { kOther, kAlpha, kDigit };
  CharClass prev_class = CharClass::kOther;
  auto flush = [&]() {
    if (cur.size() >= kMinFieldMeshTokenLen) {
      tokens.insert(cur);
    }
    cur.clear();
  };
  for (unsigned char ch : text) {
    CharClass cls = CharClass::kOther;
    char lowered = static_cast<char>(ch);
    if (ch >= 'A' && ch <= 'Z') {
      cls = CharClass::kAlpha;
      lowered = static_cast<char>(ch - 'A' + 'a');
    } else if (ch >= 'a' && ch <= 'z') {
      cls = CharClass::kAlpha;
    } else if (ch >= '0' && ch <= '9') {
      cls = CharClass::kDigit;
    }
    if (cls == CharClass::kOther) {
      flush();
      prev_class = CharClass::kOther;
      continue;
    }
    // Split on alpha<->digit transitions so both "2026_rebuilt" and
    // "2026Rebuilt" produce {"2026", "rebuilt"}.
    if (prev_class != CharClass::kOther && cls != prev_class) {
      flush();
    }
    cur.push_back(lowered);
    prev_class = cls;
  }
  flush();
  return tokens;
}

}  // namespace

bool ValidateFieldMeshFilename(std::string_view raw_filename,
                               std::string* error) {
  if (raw_filename.empty()) {
    if (error) *error = "field mesh filename is required";
    return false;
  }
  if (raw_filename.size() > kMaxFieldMeshFilenameBytes) {
    if (error) *error = "field mesh filename exceeds maximum length";
    return false;
  }
  if (raw_filename.front() == '.') {
    if (error) *error = "hidden dotfiles are not allowed";
    return false;
  }
  if (raw_filename.front() == ' ' || raw_filename.back() == ' ') {
    if (error) {
      *error = "field mesh filename cannot start or end with whitespace";
    }
    return false;
  }
  if (raw_filename.find("..") != std::string_view::npos) {
    if (error) *error = "field mesh filename cannot contain '..'";
    return false;
  }
  for (unsigned char c : raw_filename) {
    if (c < kMinPrintableAscii || c == kAsciiDel) {
      if (error) *error = "field mesh filename contains control characters";
      return false;
    }
    if (c == '/' || c == '\\' || c == ':' || c == '*' || c == '?' ||
        c == '"' || c == '<' || c == '>' || c == '|') {
      if (error) {
        *error = "field mesh filename must be a plain basename without path "
                 "separators or reserved characters";
      }
      return false;
    }
  }
  const std::string lower = ToLowerAscii(raw_filename);
  if (!lower.ends_with(kGlbExtension) ||
      lower.size() <= kGlbExtension.size()) {
    if (error) *error = "field mesh filename must have a .glb extension";
    return false;
  }
  return true;
}

nlohmann::json FieldMeshEntry::ToJson() const {
  return nlohmann::json{
      {"name", name},
      {"path", path},
      {"size_bytes", size_bytes},
      {"modified_iso", modified_iso},
  };
}

std::filesystem::path DefaultFieldsDir() {
  if (const char* home = std::getenv("HOME"); home && *home) {
    return std::filesystem::path(home) / ".config" / "frc-vision" / "fields";
  }
  return std::filesystem::temp_directory_path() / "frc-vision-fields";
}

bool ValidateGlbHeader(std::span<const uint8_t> bytes, std::string* error) {
  if (bytes.size() < kGlbHeaderBytes) {
    if (error) {
      *error = "invalid .glb file: payload shorter than 12-byte glTF header";
    }
    return false;
  }
  const uint32_t magic = ReadLeU32(bytes.data());
  if (magic != kGlbMagic) {
    if (error) {
      *error = "invalid .glb file: missing glTF binary magic header";
    }
    return false;
  }
  const uint32_t version = ReadLeU32(bytes.data() + sizeof(uint32_t));
  if (version != kGlbVersion2) {
    if (error) {
      *error = "unsupported .glb version: expected glTF 2.0 (version 2)";
    }
    return false;
  }
  const uint32_t declared_length =
      ReadLeU32(bytes.data() + 2u * sizeof(uint32_t));
  if (declared_length < kGlbHeaderBytes || declared_length > bytes.size()) {
    if (error) {
      *error = "invalid .glb file: header length does not match payload size";
    }
    return false;
  }
  return true;
}

std::vector<FieldMeshEntry> ListFieldMeshesInDirectory(
    const std::filesystem::path& dir) {
  std::vector<FieldMeshEntry> meshes;
  if (dir.empty()) return meshes;

  std::error_code ec;
  if (!std::filesystem::is_directory(dir, ec)) {
    return meshes;
  }

  std::vector<std::string> candidate_names;
  for (std::filesystem::directory_iterator it(dir, ec), end; !ec && it != end;
       it.increment(ec)) {
    const std::string name = it->path().filename().string();
    if (!ValidateFieldMeshFilename(name, nullptr)) continue;
    candidate_names.push_back(name);
  }
  std::sort(candidate_names.begin(), candidate_names.end());

  for (const std::string& name : candidate_names) {
    if (meshes.size() >= kMaxListedFieldMeshes) break;
    FieldMeshEntry entry;
    if (InspectFieldMeshEntry(dir, name, &entry)) {
      meshes.push_back(std::move(entry));
    }
  }
  return meshes;
}

FieldMeshUploadResult SaveUploadedFieldMesh(
    const std::filesystem::path& fields_dir,
    std::string_view raw_filename,
    std::span<const uint8_t> bytes,
    FieldMeshCommitGateFn commit_gate) {
  FieldMeshUploadResult result;

  if (fields_dir.empty()) {
    result.status = FieldMeshUploadStatus::kIoError;
    result.error = "fields directory is not configured";
    return result;
  }
  if (!ValidateFieldMeshFilename(raw_filename, &result.error)) {
    result.status = FieldMeshUploadStatus::kInvalidRequest;
    return result;
  }
  if (bytes.empty()) {
    result.status = FieldMeshUploadStatus::kInvalidRequest;
    result.error = "uploaded field mesh payload is empty";
    return result;
  }
  if (bytes.size() > kMaxFieldMeshUploadBytes) {
    result.status = FieldMeshUploadStatus::kPayloadTooLarge;
    result.error = "uploaded field mesh exceeds maximum size of " +
                   std::to_string(kMaxFieldMeshUploadBytes) + " bytes";
    return result;
  }
  if (!ValidateGlbHeader(bytes, &result.error)) {
    result.status = FieldMeshUploadStatus::kInvalidRequest;
    return result;
  }

  std::error_code ec;
  std::filesystem::create_directories(fields_dir, ec);
  if (ec) {
    result.status = FieldMeshUploadStatus::kIoError;
    result.error = "failed creating fields directory: " + ec.message();
    return result;
  }
  const std::filesystem::path canon_fields_dir =
      std::filesystem::weakly_canonical(fields_dir, ec);
  if (ec || canon_fields_dir.empty()) {
    result.status = FieldMeshUploadStatus::kIoError;
    result.error = "failed resolving fields directory: " + ec.message();
    return result;
  }

  const std::string target_name(raw_filename);
  const std::filesystem::path final_path = canon_fields_dir / target_name;
  if (!IsPathStrictlyInsideDir(final_path, canon_fields_dir)) {
    result.status = FieldMeshUploadStatus::kInvalidRequest;
    result.error = "target field mesh path escapes fields directory";
    return result;
  }

  const std::string uniq =
      std::to_string(::getpid()) + "." + std::to_string(NextTempSequence());
  const std::filesystem::path tmp_path =
      canon_fields_dir / (".upload." + uniq + ".glb.tmp");
  ScopedPathCleanup tmp_guard{tmp_path};

  // Stage and fsync temporary file strictly outside commit_gate & swap mutex.
  if (!WriteTempFileAndSync(tmp_path, bytes, &result.error)) {
    result.status = FieldMeshUploadStatus::kIoError;
    return result;
  }

  auto do_commit = [&]() -> bool {
    std::lock_guard<std::mutex> lk(FieldMeshSwapMutex());
    struct stat existing_st {};
    if (::lstat(final_path.c_str(), &existing_st) == 0 &&
        (S_ISDIR(existing_st.st_mode) || S_ISLNK(existing_st.st_mode))) {
      result.status = FieldMeshUploadStatus::kInvalidRequest;
      result.error =
          "existing target path is not a regular file: " + target_name;
      return false;
    }
    if (::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
      result.status = FieldMeshUploadStatus::kIoError;
      result.error = "failed moving uploaded field mesh into place: " +
                     std::string(std::strerror(errno));
      return false;
    }
    tmp_guard.path.clear();
    return true;
  };

  bool committed = false;
  if (commit_gate) {
    bool ran_commit = false;
    bool commit_ok = false;
    const bool gate_ok = commit_gate([&]() -> bool {
      ran_commit = true;
      commit_ok = do_commit();
      return commit_ok;
    });
    if (!ran_commit) {
      result.status = FieldMeshUploadStatus::kAborted;
      result.error = "field mesh upload aborted before commit";
      return result;
    }
    committed = gate_ok && commit_ok;
  } else {
    committed = do_commit();
  }
  if (!committed) {
    return result;
  }

  FsyncDirectoryBestEffort(canon_fields_dir);

  if (!InspectFieldMeshEntry(canon_fields_dir, target_name, &result.mesh)) {
    result.status = FieldMeshUploadStatus::kIoError;
    result.error = "failed inspecting saved field mesh entry";
    return result;
  }
  result.status = FieldMeshUploadStatus::kOk;
  return result;
}

bool ResolveFieldMeshPath(const std::filesystem::path& fields_dir,
                          std::string_view mesh_name,
                          std::filesystem::path* resolved_out,
                          std::string* error) {
  if (resolved_out) resolved_out->clear();
  if (fields_dir.empty()) {
    if (error) *error = "fields directory is not configured";
    return false;
  }
  if (!ValidateFieldMeshFilename(mesh_name, error)) {
    return false;
  }

  std::error_code ec;
  if (!std::filesystem::is_directory(fields_dir, ec)) {
    if (error) *error = "field mesh not found: " + std::string(mesh_name);
    return false;
  }
  const std::filesystem::path canon_fields_dir =
      std::filesystem::weakly_canonical(fields_dir, ec);
  if (ec || canon_fields_dir.empty()) {
    if (error) *error = "failed resolving fields directory";
    return false;
  }

  const std::filesystem::path candidate =
      canon_fields_dir / std::string(mesh_name);
  struct stat st {};
  if (::lstat(candidate.c_str(), &st) != 0) {
    if (error) *error = "field mesh not found: " + std::string(mesh_name);
    return false;
  }
  if (S_ISLNK(st.st_mode)) {
    if (error) *error = "symlink field meshes are not allowed";
    return false;
  }
  if (!S_ISREG(st.st_mode)) {
    if (error) *error = "field mesh path is not a regular file";
    return false;
  }
  if (!IsPathStrictlyInsideDir(candidate, canon_fields_dir)) {
    if (error) *error = "field mesh path escapes fields directory";
    return false;
  }
  if (resolved_out) *resolved_out = candidate;
  return true;
}

std::vector<FieldMeshEntry> RankFieldMeshesForLayout(
    std::vector<FieldMeshEntry> entries,
    std::string_view layout_name,
    std::string_view layout_path) {
  if (entries.size() <= 1u) return entries;

  std::unordered_set<std::string> layout_tokens =
      TokenizeFieldNameLower(layout_name);
  if (!layout_path.empty()) {
    const std::string path_stem =
        std::filesystem::path(layout_path).stem().string();
    for (const auto& tok : TokenizeFieldNameLower(path_stem)) {
      layout_tokens.insert(tok);
    }
  }

  struct ScoredEntry {
    FieldMeshEntry entry;
    size_t matched_tokens{0};
    size_t unmatched_tokens{0};
  };
  std::vector<ScoredEntry> scored;
  scored.reserve(entries.size());
  for (auto& entry : entries) {
    const std::string stem = std::filesystem::path(entry.name).stem().string();
    const auto mesh_tokens = TokenizeFieldNameLower(stem);
    size_t matched = 0;
    for (const auto& tok : mesh_tokens) {
      if (layout_tokens.find(tok) != layout_tokens.end()) {
        ++matched;
      }
    }
    const size_t unmatched =
        (mesh_tokens.size() >= matched) ? (mesh_tokens.size() - matched) : 0u;
    scored.push_back(ScoredEntry{
        .entry = std::move(entry),
        .matched_tokens = matched,
        .unmatched_tokens = unmatched,
    });
  }

  std::stable_sort(scored.begin(), scored.end(),
                   [](const ScoredEntry& a, const ScoredEntry& b) {
                     if (a.matched_tokens != b.matched_tokens) {
                       return a.matched_tokens > b.matched_tokens;
                     }
                     // For positive token matches, prefer tighter stem matches;
                     // when no tokens match, fall back to deterministic
                     // alphabetical order.
                     if (a.matched_tokens > 0u &&
                         a.unmatched_tokens != b.unmatched_tokens) {
                       return a.unmatched_tokens < b.unmatched_tokens;
                     }
                     return a.entry.name < b.entry.name;
                   });

  std::vector<FieldMeshEntry> ranked;
  ranked.reserve(scored.size());
  for (auto& item : scored) {
    ranked.push_back(std::move(item.entry));
  }
  return ranked;
}

}  // namespace vision::server
