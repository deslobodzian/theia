#include "core/model_catalog.hpp"

#include <gtest/gtest.h>

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/sha256.hpp"

namespace vision {
namespace {

constexpr const char* kValidSha256A =
    "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";

nlohmann::json MakeValidDirectCatalogJson() {
  return nlohmann::json{
      {"schema_version", 1},
      {"assets",
       {
           {
               {"id", "test-field"},
               {"name", "test_field.glb"},
               {"display_name", "Test Field"},
               {"description", "Test 3D field"},
               {"kind", "field_3d"},
               {"runtime", "metal"},
               {"target_dir", "fields"},
               {"default_sync", true},
               {"size_bytes", 1024},
               {"url", "https://example.com/releases/test_field.glb"},
               {"sha256", kValidSha256A},
               {"recommended_config", {{"field_layout", "2026-rebuilt-welded"}}},
           },
       }},
  };
}

void WriteBytes(const std::filesystem::path& p, const std::string& content) {
  std::filesystem::create_directories(p.parent_path());
  std::ofstream out(p, std::ios::binary);
  ASSERT_TRUE(out.is_open());
  out.write(content.data(), static_cast<std::streamsize>(content.size()));
  ASSERT_TRUE(out.good());
}

TEST(ModelCatalogTest, LoadsShippedCatalogAndRoundTripsJson) {
  ModelCatalog catalog;
  std::string err;
  ASSERT_TRUE(LoadModelCatalogFromFile("core/data/model_catalog.json", &catalog,
                                       &err))
      << err;
  EXPECT_EQ(catalog.schema_version, kModelCatalogSchemaVersion);
  ASSERT_EQ(catalog.assets.size(), 7u);

  const auto* p6 = catalog.FindById("depth-anything-v2-small-f16p6");
  ASSERT_NE(p6, nullptr);
  EXPECT_EQ(p6->name, "DepthAnythingV2SmallF16P6.mlpackage");
  EXPECT_EQ(p6->kind, "ml_depth");
  EXPECT_EQ(p6->target_dir, "models");
  EXPECT_TRUE(p6->default_sync);
  EXPECT_EQ(p6->source_type, ModelCatalogSourceType::kMultiFile);
  ASSERT_EQ(p6->files.size(), 3u);

  const auto* yolo_n = catalog.FindById("yolo26n-depth-768x576-f16");
  ASSERT_NE(yolo_n, nullptr);
  EXPECT_EQ(yolo_n->name, "yolo26n-depth-768x576-f16.mlpackage");
  EXPECT_TRUE(yolo_n->default_sync);
  EXPECT_EQ(yolo_n->source_type, ModelCatalogSourceType::kZipArchive);
  EXPECT_GT(yolo_n->archive_size_bytes, 0u);

  const auto* glb = catalog.FindByName("2026_rebuilt.glb");
  ASSERT_NE(glb, nullptr);
  EXPECT_EQ(glb->id, "2026-rebuilt-field-glb");
  EXPECT_EQ(glb->kind, "field_3d");
  EXPECT_EQ(glb->target_dir, "fields");
  EXPECT_TRUE(glb->default_sync);
  EXPECT_EQ(glb->source_type, ModelCatalogSourceType::kDirectFile);

  // Non-default models are present and explicitly default_sync == false.
  for (const char* opt_id :
       {"depth-anything-v2-small-f16", "depth-anything-v2-small-f16p8",
        "yolo26s-depth-768x576-f16", "yolo26n-depth-512x384-f16"}) {
    const auto* e = catalog.FindById(opt_id);
    ASSERT_NE(e, nullptr) << opt_id;
    EXPECT_FALSE(e->default_sync) << opt_id;
  }

  // Round-trip serialization passes strict validation identically.
  ModelCatalog roundtrip;
  ASSERT_TRUE(LoadModelCatalogFromJson(catalog.ToJson(), &roundtrip, &err))
      << err;
  EXPECT_EQ(roundtrip.assets.size(), catalog.assets.size());
}

TEST(ModelCatalogTest, RejectsUnsafeUrlsDigestsTraversalsAndMalformedSchemas) {
  ModelCatalog out;
  std::string err;

  // Non-https URLs rejected.
  for (const char* bad_url : {
           "http://example.com/a.glb",
           "file:///etc/passwd",
           "ftp://example.com/a.glb",
           "https://user:pass@example.com/a.glb",
           "https://example.com",
           "https://example.com/bad space.glb",
       }) {
    auto doc = MakeValidDirectCatalogJson();
    doc["assets"][0]["url"] = bad_url;
    EXPECT_FALSE(LoadModelCatalogFromJson(doc, &out, &err)) << bad_url;
  }

  // Invalid SHA-256 digests rejected (short, uppercase, non-hex).
  for (const char* bad_sha : {
           "deadbeef",
           "BA7816BF8F01CFEA414140DE5DAE2223B00361A396177A9CB410FF61F20015AD",
           "zz7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad",
       }) {
    auto doc = MakeValidDirectCatalogJson();
    doc["assets"][0]["sha256"] = bad_sha;
    EXPECT_FALSE(LoadModelCatalogFromJson(doc, &out, &err)) << bad_sha;
  }

  // Path traversal and disallowed extensions in asset name rejected.
  for (const char* bad_name : {
           "../escape.glb",
           "sub/escape.glb",
           ".hidden.glb",
           "-dash.glb",
           "evil.sh",
           "model.mlpackage",  // wrong extension for target_dir=fields
       }) {
    auto doc = MakeValidDirectCatalogJson();
    doc["assets"][0]["name"] = bad_name;
    EXPECT_FALSE(LoadModelCatalogFromJson(doc, &out, &err)) << bad_name;
  }

  // Unsafe rel_path in files[] rejected.
  for (const char* bad_rel : {
           "../Manifest.json",
           "/etc/passwd",
           "Data//model.mlmodel",
           "Data/./model.mlmodel",
           "Data\\model.mlmodel",
       }) {
    nlohmann::json doc = {
        {"schema_version", 1},
        {"assets",
         {{
             {"id", "m1"},
             {"name", "m1.mlpackage"},
             {"display_name", "M1"},
             {"description", "desc"},
             {"kind", "ml_depth"},
             {"runtime", "coreml"},
             {"target_dir", "models"},
             {"default_sync", false},
             {"size_bytes", 10},
             {"files",
              {{{"rel_path", bad_rel},
                {"url", "https://example.com/a"},
                {"sha256", kValidSha256A},
                {"size_bytes", 10}}}},
         }}},
    };
    EXPECT_FALSE(LoadModelCatalogFromJson(doc, &out, &err)) << bad_rel;
  }

  // Kind/target_dir mismatch, ambiguous sources, duplicate IDs, bad schema.
  {
    auto doc = MakeValidDirectCatalogJson();
    doc["assets"][0]["target_dir"] = "models";
    EXPECT_FALSE(LoadModelCatalogFromJson(doc, &out, &err));
  }
  {
    auto doc = MakeValidDirectCatalogJson();
    doc["assets"][0]["archive_url"] = "https://example.com/x.zip";
    doc["assets"][0]["archive_sha256"] = kValidSha256A;
    doc["assets"][0]["archive_size_bytes"] = 100;
    EXPECT_FALSE(LoadModelCatalogFromJson(doc, &out, &err));
  }
  {
    auto doc = MakeValidDirectCatalogJson();
    doc["assets"].push_back(doc["assets"][0]);
    EXPECT_FALSE(LoadModelCatalogFromJson(doc, &out, &err));
  }
  {
    auto doc = MakeValidDirectCatalogJson();
    doc["schema_version"] = 99;
    EXPECT_FALSE(LoadModelCatalogFromJson(doc, &out, &err));
  }
}

TEST(ModelCatalogTest, VerifiesFileSha256AndRejectsSymlinks) {
  const std::filesystem::path root =
      std::filesystem::path(testing::TempDir()) / "model_catalog_sha_test";
  std::filesystem::remove_all(root);
  std::filesystem::create_directories(root);

  const std::filesystem::path f_abc = root / "abc.bin";
  WriteBytes(f_abc, "abc");
  std::string actual;
  std::string err;
  EXPECT_TRUE(VerifyFileSha256(f_abc, kValidSha256A, &actual, &err)) << err;
  EXPECT_EQ(actual, kValidSha256A);

  // Wrong expected digest fails closed and reports actual digest.
  const std::string wrong_sha(kSha256HexLength, '0');
  EXPECT_FALSE(VerifyFileSha256(f_abc, wrong_sha, &actual, &err));
  EXPECT_EQ(actual, kValidSha256A);

  // Multi-chunk (> 64 KiB) streaming matches in-memory Sha256Hex.
  std::string big(150'000u, '\0');
  for (size_t i = 0; i < big.size(); ++i) {
    big[i] = static_cast<char>((i * 31u + 7u) & 0xFFu);
  }
  const std::filesystem::path f_big = root / "big.bin";
  WriteBytes(f_big, big);
  EXPECT_TRUE(VerifyFileSha256(f_big, Sha256Hex(big), &actual, &err)) << err;

  // Symlink must be rejected fail-closed.
  const std::filesystem::path sym = root / "link.bin";
  std::filesystem::create_symlink(f_abc, sym);
  EXPECT_FALSE(VerifyFileSha256(sym, kValidSha256A, &actual, &err));
}

TEST(ModelCatalogTest, ChecksInstallationWithoutSymlinksAcrossSourceTypes) {
  const std::filesystem::path root =
      std::filesystem::path(testing::TempDir()) / "model_catalog_install_test";
  std::filesystem::remove_all(root);
  const std::filesystem::path models_dir = root / "models";
  const std::filesystem::path fields_dir = root / "fields";
  std::filesystem::create_directories(models_dir);
  std::filesystem::create_directories(fields_dir);

  ModelCatalog catalog;
  std::string err;
  ASSERT_TRUE(LoadModelCatalogFromFile("core/data/model_catalog.json", &catalog,
                                       &err))
      << err;

  const auto* glb = catalog.FindById("2026-rebuilt-field-glb");
  const auto* multi = catalog.FindById("depth-anything-v2-small-f16p6");
  const auto* zip_pkg = catalog.FindById("yolo26n-depth-768x576-f16");
  ASSERT_NE(glb, nullptr);
  ASSERT_NE(multi, nullptr);
  ASSERT_NE(zip_pkg, nullptr);

  EXPECT_FALSE(IsCatalogEntryInstalled(*glb, models_dir, fields_dir));
  EXPECT_FALSE(IsCatalogEntryInstalled(*multi, models_dir, fields_dir));
  EXPECT_FALSE(IsCatalogEntryInstalled(*zip_pkg, models_dir, fields_dir));

  // Direct file: symlink rejected, regular non-empty file accepted.
  const auto external = root / "outside.glb";
  WriteBytes(external, "glTF");
  const auto glb_path = ResolveCatalogEntryPath(*glb, models_dir, fields_dir);
  std::filesystem::create_symlink(external, glb_path);
  EXPECT_FALSE(IsCatalogEntryInstalled(*glb, models_dir, fields_dir));
  std::filesystem::remove(glb_path);
  WriteBytes(glb_path, "glTF");
  EXPECT_TRUE(IsCatalogEntryInstalled(*glb, models_dir, fields_dir));

  // Multi-file bundle: partial files rejected, symlinked file rejected, full
  // regular bundle accepted.
  const auto multi_dir = ResolveCatalogEntryPath(*multi, models_dir, fields_dir);
  WriteBytes(multi_dir / "Manifest.json", "{}");
  EXPECT_FALSE(IsCatalogEntryInstalled(*multi, models_dir, fields_dir));
  WriteBytes(multi_dir / "Data/com.apple.CoreML/model.mlmodel", "ml");
  std::filesystem::create_directories(multi_dir / "Data/com.apple.CoreML/weights");
  std::filesystem::create_symlink(
      external, multi_dir / "Data/com.apple.CoreML/weights/weight.bin");
  EXPECT_FALSE(IsCatalogEntryInstalled(*multi, models_dir, fields_dir));
  std::filesystem::remove(multi_dir / "Data/com.apple.CoreML/weights/weight.bin");
  WriteBytes(multi_dir / "Data/com.apple.CoreML/weights/weight.bin", "weights");
  EXPECT_TRUE(IsCatalogEntryInstalled(*multi, models_dir, fields_dir));

  // Zip-archive .mlpackage: requires non-symlink directory containing Manifest.json.
  const auto zip_dir = ResolveCatalogEntryPath(*zip_pkg, models_dir, fields_dir);
  std::filesystem::create_directories(zip_dir);
  EXPECT_FALSE(IsCatalogEntryInstalled(*zip_pkg, models_dir, fields_dir));
  WriteBytes(zip_dir / "Manifest.json", "{}");
  EXPECT_TRUE(IsCatalogEntryInstalled(*zip_pkg, models_dir, fields_dir));
}

}  // namespace
}  // namespace vision
