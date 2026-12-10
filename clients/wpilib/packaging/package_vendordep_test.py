#!/usr/bin/env python3
"""Hermetic unit tests and Python 3.14 stdlib AST gate for package_vendordep.py."""

from __future__ import annotations

import ast
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import tempfile
import unittest
import uuid
import xml.etree.ElementTree as ET
import zipfile

PACKAGING_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PACKAGING_DIR))
import package_vendordep as pkg  # noqa: E402

# Minimum Python version required for Theia laptop/Bazel tooling.
MIN_PYTHON_VERSION: tuple[int, int] = (3, 14)

# Allowlisted Python standard library top-level modules for package_vendordep.py.
STDLIB_MODULES: frozenset[str] = frozenset({
    "__future__",
    "argparse",
    "collections",
    "dataclasses",
    "datetime",
    "hashlib",
    "html",
    "json",
    "os",
    "pathlib",
    "re",
    "sys",
    "tempfile",
    "urllib",
    "uuid",
    "xml",
    "zipfile",
})

SAMPLE_LICENSE_TEXT = "MIT License\n\nCopyright (c) 2026 Test\n"
FIXED_TIMESTAMP_1 = "20261210010203"
FIXED_TIMESTAMP_2 = "20261210040506"


def _make_sample_headers(
    include_dir: Path,
    version: str = "2027.0.1",
    major: int = 2027,
    minor: int = 0,
    patch: int = 1,
    extra_headers: dict[str, str] | None = None,
) -> None:
    include_dir.mkdir(parents=True, exist_ok=True)
    (include_dir / "Version.hpp").write_text(
        "#pragma once\n"
        "#include <cstdint>\n"
        "#include <string_view>\n"
        "// Note: wire layout matches adapters/networktables/nt4_wire.hpp (comment allowed).\n"
        "namespace theia {\n"
        f"inline constexpr int kVersionMajor = {major};\n"
        f"inline constexpr int kVersionMinor = {minor};\n"
        f"inline constexpr int kVersionPatch = {patch};\n"
        f'inline constexpr std::string_view kVersionString = "{version}";\n'
        "inline constexpr uint32_t kWireProtocolVersion = 1;\n"
        "}  // namespace theia\n",
        encoding="utf-8",
    )
    (include_dir / "TheiaVision.hpp").write_text(
        "#pragma once\n"
        '#include "theia/Version.hpp"\n'
        "#include <wpi/apriltag/AprilTagFieldLayout.hpp>\n"
        "#include <wpi/math/geometry/Pose3d.hpp>\n"
        "#include <wpi/nt/StructTopic.hpp>\n"
        "/* Block comment mentioning core/frame.hpp and Metal/Metal.h is safe */\n"
        "namespace theia { struct TheiaVision {}; }\n",
        encoding="utf-8",
    )
    if extra_headers:
        for rel_name, text in extra_headers.items():
            target = include_dir / rel_name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")


class PackageVendordepStdlibAstGateTest(unittest.TestCase):
    def test_python314_stdlib_only(self) -> None:
        self.assertGreaterEqual(
            sys.version_info,
            MIN_PYTHON_VERSION,
            f"package_vendordep requires Python >= {MIN_PYTHON_VERSION}, got {sys.version}",
        )
        stdlib_names = sys.stdlib_module_names | {"__future__"}
        self.assertTrue(
            STDLIB_MODULES.issubset(stdlib_names),
            f"non-stdlib entries in allowlist: {STDLIB_MODULES - stdlib_names}",
        )
        src_path = PACKAGING_DIR / "package_vendordep.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"), filename=str(src_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".", 1)[0], STDLIB_MODULES)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".", 1)[0], STDLIB_MODULES)


class PackageVendordepSchemaAndArtifactsTest(unittest.TestCase):
    def _assert_all_checksums_valid(self, artifact_path: Path) -> None:
        raw = artifact_path.read_bytes()
        for suffix, algo in pkg.CHECKSUM_ALGORITHMS:
            sidecar = Path(f"{artifact_path}.{suffix}")
            self.assertTrue(sidecar.is_file(), f"missing checksum file {sidecar}")
            actual = sidecar.read_text(encoding="ascii")
            expected = hashlib.new(algo, raw).hexdigest()
            self.assertEqual(actual, expected, f"checksum mismatch for {sidecar}")
            self.assertEqual(actual, actual.strip())

    def test_full_site_generation_schema_checksums_and_zips(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inc = root / "include" / "theia"
            lic = root / "LICENSE"
            out = root / "site"
            _make_sample_headers(inc, version="2027.0.1")
            lic.write_text(SAMPLE_LICENSE_TEXT, encoding="utf-8")

            res = pkg.package_vendordep(
                include_dir=inc,
                license_path=lic,
                output_dir=out,
                wpilib_year="2027_alpha7",
                base_url="https://deslobodzian.github.io/theia-vendordep/",
                timestamp=FIXED_TIMESTAMP_1,
            )
            self.assertEqual(res.version, "2027.0.1")
            self.assertEqual(res.base_url, "https://deslobodzian.github.io/theia-vendordep")
            self.assertEqual(res.all_versions, ("2027.0.1",))

            # 1. TheiaLib.json schema and pinned v4 UUID stability.
            vendordep = json.loads((out / "TheiaLib.json").read_text(encoding="utf-8"))
            self.assertEqual(vendordep["fileName"], "TheiaLib.json")
            self.assertEqual(vendordep["name"], "TheiaLib")
            self.assertEqual(vendordep["version"], "2027.0.1")
            self.assertEqual(vendordep["uuid"], pkg.VENDORDEP_UUID)
            parsed_uuid = uuid.UUID(vendordep["uuid"])
            self.assertEqual(parsed_uuid.version, 4)
            self.assertEqual(vendordep["wpilibYear"], "2027_alpha7")
            self.assertEqual(
                vendordep["mavenUrls"],
                ["https://deslobodzian.github.io/theia-vendordep/maven"],
            )
            self.assertEqual(
                vendordep["jsonUrl"],
                "https://deslobodzian.github.io/theia-vendordep/TheiaLib.json",
            )
            self.assertEqual(vendordep["javaDependencies"], [])
            self.assertEqual(vendordep["jniDependencies"], [])
            self.assertEqual(len(vendordep["cppDependencies"]), 1)
            cpp_dep = vendordep["cppDependencies"][0]
            self.assertEqual(cpp_dep["groupId"], "com.github.deslobodzian.theia")
            self.assertEqual(cpp_dep["artifactId"], "theialib-cpp")
            self.assertEqual(cpp_dep["version"], "2027.0.1")
            self.assertEqual(cpp_dep["libName"], "theialib")
            self.assertEqual(cpp_dep["headerClassifier"], "headers")
            self.assertEqual(cpp_dep["sourcesClassifier"], "sources")
            self.assertIs(cpp_dep["sharedLibrary"], False)
            self.assertIs(cpp_dep["skipInvalidPlatforms"], True)
            self.assertEqual(cpp_dep["binaryPlatforms"], ["linuxsystemcore"])

            # 2. Maven directory paths, POM XML validity, and checksums.
            art_dir = out / "maven" / "com" / "github" / "deslobodzian" / "theia" / "theialib-cpp"
            ver_dir = art_dir / "2027.0.1"
            pom_path = ver_dir / "theialib-cpp-2027.0.1.pom"
            self.assertTrue(pom_path.is_file())
            self._assert_all_checksums_valid(pom_path)

            pom_root = ET.fromstring(pom_path.read_text(encoding="utf-8"))
            ns = {"m": pkg.MAVEN_POM_XMLNS}
            self.assertEqual(pom_root.findtext("m:modelVersion", namespaces=ns), "4.0.0")
            self.assertEqual(pom_root.findtext("m:groupId", namespaces=ns), "com.github.deslobodzian.theia")
            self.assertEqual(pom_root.findtext("m:artifactId", namespaces=ns), "theialib-cpp")
            self.assertEqual(pom_root.findtext("m:version", namespaces=ns), "2027.0.1")
            self.assertEqual(pom_root.findtext("m:packaging", namespaces=ns), "pom")

            # 3. Header/sources zips and SystemCore header-only placeholder zips.
            for classifier in ("headers", "sources"):
                zpath = ver_dir / f"theialib-cpp-2027.0.1-{classifier}.zip"
                self.assertTrue(zpath.is_file())
                self._assert_all_checksums_valid(zpath)
                with zipfile.ZipFile(zpath, "r") as zf:
                    self.assertIsNone(zf.testzip())
                    self.assertEqual(
                        zf.namelist(),
                        ["LICENSE", "theia/TheiaVision.hpp", "theia/Version.hpp"],
                    )
                    for info in zf.infolist():
                        self.assertEqual(info.date_time, (1980, 2, 1, 0, 0, 0))
                    self.assertEqual(zf.read("LICENSE").decode("utf-8"), SAMPLE_LICENSE_TEXT)

            for classifier in ("linuxsystemcorestatic", "linuxsystemcorestaticdebug"):
                zpath = ver_dir / f"theialib-cpp-2027.0.1-{classifier}.zip"
                self.assertTrue(zpath.is_file())
                self._assert_all_checksums_valid(zpath)
                with zipfile.ZipFile(zpath, "r") as zf:
                    self.assertIsNone(zf.testzip())
                    self.assertEqual(zf.namelist(), ["LICENSE"])
                    for name in zf.namelist():
                        self.assertFalse(name.endswith((".a", ".lib", ".so", ".dylib")))

            # 4. maven-metadata.xml + checksums.
            meta_path = art_dir / "maven-metadata.xml"
            self.assertTrue(meta_path.is_file())
            self._assert_all_checksums_valid(meta_path)
            meta_root = ET.fromstring(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(meta_root.findtext("groupId"), "com.github.deslobodzian.theia")
            self.assertEqual(meta_root.findtext("artifactId"), "theialib-cpp")
            self.assertEqual(meta_root.findtext("versioning/latest"), "2027.0.1")
            self.assertEqual(meta_root.findtext("versioning/release"), "2027.0.1")
            self.assertEqual(meta_root.findtext("versioning/lastUpdated"), FIXED_TIMESTAMP_1)

            # 5. GitHub Pages site files (.nojekyll, README.md, zero-CDN index.html).
            self.assertEqual((out / ".nojekyll").read_bytes(), b"")
            readme_text = (out / "README.md").read_text(encoding="utf-8")
            self.assertIn("https://deslobodzian.github.io/theia-vendordep/TheiaLib.json", readme_text)
            self.assertIn("2027.0.1", readme_text)

            index_html = (out / "index.html").read_text(encoding="utf-8")
            self.assertIn("https://deslobodzian.github.io/theia-vendordep/TheiaLib.json", index_html)
            self.assertIn("2027_alpha7", index_html)
            # Zero external CDN scripts, stylesheets, or font imports allowed.
            self.assertIsNone(re.search(r'<script[^>]+src=', index_html, re.IGNORECASE))
            self.assertIsNone(re.search(r'<link[^>]+href=["\']https?://', index_html, re.IGNORECASE))
            self.assertIsNone(re.search(r'@import\b', index_html, re.IGNORECASE))

    def test_deterministic_reproducible_zips_and_site(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inc = root / "include" / "theia"
            lic = root / "LICENSE"
            out_a = root / "site_a"
            out_b = root / "site_b"
            _make_sample_headers(inc, version="2027.0.1")
            lic.write_text(SAMPLE_LICENSE_TEXT, encoding="utf-8")

            pkg.package_vendordep(
                include_dir=inc,
                license_path=lic,
                output_dir=out_a,
                timestamp=FIXED_TIMESTAMP_1,
            )
            # Mutate filesystem mtimes on all inputs to verify zero timestamp leakage into zips.
            for f in list(inc.rglob("*")) + [lic]:
                os.utime(f, (1_700_000_000, 1_700_000_000))

            pkg.package_vendordep(
                include_dir=inc,
                license_path=lic,
                output_dir=out_b,
                timestamp=FIXED_TIMESTAMP_1,
            )

            files_a = sorted(p.relative_to(out_a) for p in out_a.rglob("*") if p.is_file())
            files_b = sorted(p.relative_to(out_b) for p in out_b.rglob("*") if p.is_file())
            self.assertEqual(files_a, files_b)
            for rel in files_a:
                self.assertEqual(
                    (out_a / rel).read_bytes(),
                    (out_b / rel).read_bytes(),
                    f"non-deterministic output in {rel}",
                )

    def test_maven_metadata_multi_version_merge_and_preserve_old_versions(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lic = root / "LICENSE"
            lic.write_text(SAMPLE_LICENSE_TEXT, encoding="utf-8")
            out = root / "site"

            releases = [
                ("2027.0.1", 2027, 0, 1, FIXED_TIMESTAMP_1),
                ("2027.0.2", 2027, 0, 2, FIXED_TIMESTAMP_1),
                ("2027.0.10-alpha.1", 2027, 0, 10, FIXED_TIMESTAMP_2),
            ]
            for ver, maj, min_, pat, ts in releases:
                inc = root / f"inc_{ver}" / "theia"
                _make_sample_headers(inc, version=ver, major=maj, minor=min_, patch=pat)
                pkg.package_vendordep(
                    include_dir=inc,
                    license_path=lic,
                    output_dir=out,
                    timestamp=ts,
                )

            art_dir = out / "maven" / "com" / "github" / "deslobodzian" / "theia" / "theialib-cpp"
            meta_root = ET.fromstring((art_dir / "maven-metadata.xml").read_text(encoding="utf-8"))
            versions = [el.text for el in meta_root.findall("versioning/versions/version")]
            self.assertEqual(versions, ["2027.0.1", "2027.0.2", "2027.0.10-alpha.1"])
            self.assertEqual(meta_root.findtext("versioning/latest"), "2027.0.10-alpha.1")
            # Stable release tag stays on latest non-prerelease until 2027.0.10 ships.
            self.assertEqual(meta_root.findtext("versioning/release"), "2027.0.2")
            self.assertEqual(meta_root.findtext("versioning/lastUpdated"), FIXED_TIMESTAMP_2)

            # Previously published version directories are preserved intact.
            self.assertTrue((art_dir / "2027.0.1" / "theialib-cpp-2027.0.1-headers.zip").is_file())
            self.assertTrue((art_dir / "2027.0.2" / "theialib-cpp-2027.0.2-headers.zip").is_file())

            # Publishing stable 2027.0.10 advances both <latest> and <release>.
            inc_final = root / "inc_final" / "theia"
            _make_sample_headers(inc_final, version="2027.0.10", major=2027, minor=0, patch=10)
            res_final = pkg.package_vendordep(
                include_dir=inc_final,
                license_path=lic,
                output_dir=out,
                timestamp=FIXED_TIMESTAMP_2,
            )
            self.assertEqual(
                res_final.all_versions,
                ("2027.0.1", "2027.0.2", "2027.0.10-alpha.1", "2027.0.10"),
            )
            meta_root_2 = ET.fromstring((art_dir / "maven-metadata.xml").read_text(encoding="utf-8"))
            self.assertEqual(meta_root_2.findtext("versioning/latest"), "2027.0.10")
            self.assertEqual(meta_root_2.findtext("versioning/release"), "2027.0.10")
            # UUID stays permanently identical across releases.
            vendordep = json.loads((out / "TheiaLib.json").read_text(encoding="utf-8"))
            self.assertEqual(vendordep["uuid"], pkg.VENDORDEP_UUID)

    def test_corrupt_existing_maven_metadata_fails_closed(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inc = root / "include" / "theia"
            lic = root / "LICENSE"
            out = root / "site"
            _make_sample_headers(inc, version="2027.0.1")
            lic.write_text(SAMPLE_LICENSE_TEXT, encoding="utf-8")

            meta_path = (
                out / "maven" / "com" / "github" / "deslobodzian" / "theia" / "theialib-cpp" / "maven-metadata.xml"
            )
            meta_path.parent.mkdir(parents=True, exist_ok=True)
            meta_path.write_text("<metadata><broken", encoding="utf-8")

            with self.assertRaises(pkg.PackagingError):
                pkg.package_vendordep(include_dir=inc, license_path=lic, output_dir=out)
            self.assertFalse((out / "TheiaLib.json").exists())


class SourceLeakAndVersionGuardTest(unittest.TestCase):
    def test_forbidden_includes_fail_closed_without_writing_output(self) -> None:
        bad_includes = [
            '#include "core/frame.hpp"',
            '#include <core/persistence.hpp>',
            '#include "server/vision_server.hpp"',
            '#include "adapters/networktables/nt4_wire.hpp"',
            '#include "gpu_apriltags/pose.hpp"',
            '#include <nlohmann/json.hpp>',
            '#include <opencv2/core.hpp>',
            '#include <Metal/Metal.h>',
            '#include <AVFoundation/AVFoundation.h>',
            '#include "deploy/wpilib_2027/wpilib_2027_shim.hpp"',
            '#include <apriltag/apriltag.h>',
            '#include "../private.hpp"',
            '#include /* sneaky */ "core/time.hpp"',
            '#include \\\n "adapters/networktables/nt4_wire.hpp"',
            '#import <Foundation/Foundation.h>',
            '#include COMPUTED_HEADER_MACRO',
        ]
        for directive in bad_includes:
            with self.subTest(directive=directive), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                inc = root / "include" / "theia"
                lic = root / "LICENSE"
                out = root / "site"
                _make_sample_headers(
                    inc,
                    version="2027.0.1",
                    extra_headers={"BadHeader.hpp": f"#pragma once\n{directive}\n"},
                )
                lic.write_text(SAMPLE_LICENSE_TEXT, encoding="utf-8")
                with self.assertRaises(pkg.PackagingError):
                    pkg.package_vendordep(include_dir=inc, license_path=lic, output_dir=out)
                # Fail-closed guarantee: output_dir must remain untouched.
                self.assertFalse(out.exists(), f"output_dir should not be created on leak: {directive}")

    def test_non_header_source_files_and_symlinks_rejected(self) -> None:
        for bad_filename in ("leak.cc", "leak.cpp", "leak.mm", "script.py", ".DS_Store", "BUILD.bazel"):
            with self.subTest(filename=bad_filename), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                inc = root / "include" / "theia"
                lic = root / "LICENSE"
                out = root / "site"
                _make_sample_headers(inc, version="2027.0.1")
                (inc / bad_filename).write_text("int leak = 1;\n", encoding="utf-8")
                lic.write_text(SAMPLE_LICENSE_TEXT, encoding="utf-8")
                with self.assertRaises(pkg.PackagingError):
                    pkg.package_vendordep(include_dir=inc, license_path=lic, output_dir=out)
                self.assertFalse(out.exists())

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inc = root / "include" / "theia"
            lic = root / "LICENSE"
            out = root / "site"
            secret = root / "secret.hpp"
            secret.write_text("#pragma once\n// secret\n", encoding="utf-8")
            _make_sample_headers(inc, version="2027.0.1")
            os.symlink(secret, inc / "SymlinkLeak.hpp")
            lic.write_text(SAMPLE_LICENSE_TEXT, encoding="utf-8")
            with self.assertRaises(pkg.PackagingError):
                pkg.package_vendordep(include_dir=inc, license_path=lic, output_dir=out)
            self.assertFalse(out.exists())

    def test_version_sync_guard_and_explicit_override(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inc = root / "include" / "theia"
            lic = root / "LICENSE"
            out = root / "site"
            _make_sample_headers(inc, version="2027.0.1", major=2027, minor=0, patch=1)
            lic.write_text(SAMPLE_LICENSE_TEXT, encoding="utf-8")

            # Mismatch rejected by default.
            with self.assertRaises(pkg.PackagingError) as ctx:
                pkg.package_vendordep(
                    include_dir=inc,
                    license_path=lic,
                    output_dir=out,
                    version="2027.0.2",
                )
            self.assertIn("Version mismatch", str(ctx.exception))
            self.assertFalse(out.exists())

            # Explicit override succeeds.
            res = pkg.package_vendordep(
                include_dir=inc,
                license_path=lic,
                output_dir=out,
                version="2027.0.2",
                allow_version_mismatch=True,
                timestamp=FIXED_TIMESTAMP_1,
            )
            self.assertEqual(res.version, "2027.0.2")

    def test_version_hpp_internal_drift_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inc = root / "include" / "theia"
            lic = root / "LICENSE"
            out = root / "site"
            _make_sample_headers(inc, version="2027.0.2", major=2027, minor=0, patch=1)
            lic.write_text(SAMPLE_LICENSE_TEXT, encoding="utf-8")
            with self.assertRaises(pkg.PackagingError) as ctx:
                pkg.package_vendordep(include_dir=inc, license_path=lic, output_dir=out)
            self.assertIn("internal version drift", str(ctx.exception))

    def test_invalid_cli_parameters_rejected(self) -> None:
        for bad_ver in ("", "2027.1", "2027.0.1\n", "../2027.0.1", "v2027.0.1"):
            with self.assertRaises(pkg.PackagingError):
                pkg.validate_version(bad_ver)
        for bad_year in ("", "2027/alpha", "2027 alpha", "alpha7"):
            with self.assertRaises(pkg.PackagingError):
                pkg.validate_wpilib_year(bad_year)
        for bad_url in (
            "",
            "javascript:alert(1)",
            "ftp://example.com/repo",
            "https://example.com/foo?x=1",
            "https://example.com/foo bar",
            "https://example.com/foo\n",
        ):
            with self.assertRaises(pkg.PackagingError):
                pkg.validate_base_url(bad_url)
        for bad_ts in ("", "20261210", "20261399000000", "2026121001020a"):
            with self.assertRaises(pkg.PackagingError):
                pkg.validate_timestamp(bad_ts)

    def test_cli_main_exit_codes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            inc = root / "include" / "theia"
            lic = root / "LICENSE"
            out = root / "site"
            _make_sample_headers(inc, version="2027.0.1")
            lic.write_text(SAMPLE_LICENSE_TEXT, encoding="utf-8")

            stdout_buf, stderr_buf = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(stdout_buf), contextlib.redirect_stderr(stderr_buf):
                rc_ok = pkg.main([
                    "--include-dir", str(inc),
                    "--license", str(lic),
                    "--output-dir", str(out),
                    "--timestamp", FIXED_TIMESTAMP_1,
                ])
            self.assertEqual(rc_ok, 0, stderr_buf.getvalue())
            self.assertIn("Packaged TheiaLib 2027.0.1", stdout_buf.getvalue())

            # Version mismatch returns exit code 1.
            stderr_err = io.StringIO()
            with contextlib.redirect_stderr(stderr_err):
                rc_err = pkg.main([
                    "--include-dir", str(inc),
                    "--license", str(lic),
                    "--output-dir", str(root / "site_bad"),
                    "--version", "2027.9.9",
                ])
            self.assertEqual(rc_err, 1)
            self.assertIn("Version mismatch", stderr_err.getvalue())

            # Missing required --output-dir returns usage exit code 2.
            with contextlib.redirect_stderr(io.StringIO()):
                rc_usage = pkg.main([])
            self.assertEqual(rc_usage, 2)

    def test_real_repo_headers_package_cleanly(self) -> None:
        """Package the real clients/wpilib/include/theia headers and verify zero leaks."""
        real_inc = PACKAGING_DIR.parent / "include" / "theia"
        self.assertTrue(
            (real_inc / "Version.hpp").is_file(),
            f"missing real TheiaLib Version.hpp at {real_inc / 'Version.hpp'}",
        )

        repo_license = PACKAGING_DIR.parents[2] / "LICENSE"
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            lic_path = repo_license if repo_license.is_file() else root / "LICENSE"
            if not lic_path.is_file():
                lic_path.write_text(SAMPLE_LICENSE_TEXT, encoding="utf-8")
            out = root / "site"
            res = pkg.package_vendordep(
                include_dir=real_inc,
                license_path=lic_path,
                output_dir=out,
                timestamp=FIXED_TIMESTAMP_1,
            )
            expected_headers = {
                "theia/Version.hpp",
                "theia/WireCodec.hpp",
                "theia/VisionObservation.hpp",
                "theia/Types.hpp",
                "theia/TheiaCamera.hpp",
                "theia/TheiaVision.hpp",
            }
            self.assertTrue(
                expected_headers.issubset(set(res.header_files)),
                f"missing expected headers: {expected_headers - set(res.header_files)}",
            )
            vendordep = json.loads((out / "TheiaLib.json").read_text(encoding="utf-8"))
            self.assertEqual(vendordep["version"], pkg.parse_version_header(real_inc / "Version.hpp"))
            self.assertEqual(vendordep["uuid"], pkg.VENDORDEP_UUID)


if __name__ == "__main__":
    unittest.main()
