#!/usr/bin/env python3
"""Packages TheiaLib as a WPILib 2027 C++-only header-only vendordep site.

Produces a deterministic GitHub Pages site directory ready to publish to
`deslobodzian/theia-vendordep` so FRC teams can install `TheiaLib.json` via
WPILib online vendor libraries without access to the private `theia` repo.

Requires Python >= 3.14 and uses only the Python standard library.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import html
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from urllib.parse import urlsplit
import uuid
import xml.etree.ElementTree as ET
import zipfile

# Minimum supported Python runtime for Theia laptop/Bazel tooling (AGENTS.md).
MIN_PYTHON_VERSION: tuple[int, int] = (3, 14)

# Exit codes matching deploy/vision_cli.py conventions.
EXIT_CODE_OK = 0
EXIT_CODE_ERROR = 1
EXIT_CODE_USAGE_ERROR = 2

# Permanent WPILib vendordep identity (UUID v4 generated once and never rotated).
VENDORDEP_FILE_NAME = "TheiaLib.json"
VENDORDEP_NAME = "TheiaLib"
VENDORDEP_UUID = "85ae14d8-1f4a-4256-92b2-dc22226dfb3c"
DEFAULT_WPILIB_YEAR = "2027_alpha7"
DEFAULT_BASE_URL = "https://deslobodzian.github.io/theia-vendordep"

# Maven coordinates and WPILib native-utils classifiers.
MAVEN_SUBDIR = "maven"
MAVEN_GROUP_ID = "com.github.deslobodzian.theia"
MAVEN_ARTIFACT_ID = "theialib-cpp"
CPP_LIB_NAME = "theialib"
HEADER_CLASSIFIER = "headers"
SOURCES_CLASSIFIER = "sources"
MAVEN_POM_SCHEMA_LOCATION = (
    "http://maven.apache.org/POM/4.0.0 https://maven.apache.org/xsd/maven-4.0.0.xsd"
)
MAVEN_POM_XMLNS = "http://maven.apache.org/POM/4.0.0"
MAVEN_XSI_XMLNS = "http://www.w3.org/2001/XMLSchema-instance"
MAVEN_MODEL_VERSION = "4.0.0"

# WPILib 2027 native-utils (`WPIVendorDepsExtension.CppArtifact.useInRio()`)
# only wires a C++ vendordep onto SystemCore (`linuxsystemcore`) targets when
# `binaryPlatforms` contains `"linuxsystemcore"`. With `sharedLibrary: false`
# and `skipInvalidPlatforms: true`:
# - Desktop targets (`osxuniversal`, `windowsx86-64`, `linuxx86-64`, etc.)
#   skip platform binary downloads and resolve headers + sources only.
# - SystemCore targets fetch `linuxsystemcorestatic.zip` (release) or
#   `linuxsystemcorestaticdebug.zip` (debug); because those placeholder zips
#   contain only `LICENSE` (zero `.a`/`.lib` files), `WPIStaticMavenDependency`
#   matches zero link inputs while still adding `-headers.zip` to include paths.
SYSTEMCORE_PLATFORM = "linuxsystemcore"
BINARY_PLATFORMS: tuple[str, ...] = (SYSTEMCORE_PLATFORM,)
STATIC_PLACEHOLDER_CLASSIFIERS: tuple[str, ...] = (
    f"{SYSTEMCORE_PLATFORM}static",
    f"{SYSTEMCORE_PLATFORM}staticdebug",
)

# Archive layout and deterministic zip metadata (1980-02-01 matches WPILib zips).
ZIP_HEADER_ROOT = "theia"
ZIP_LICENSE_ENTRY = "LICENSE"
ZIP_DETERMINISTIC_DATE_TIME: tuple[int, int, int, int, int, int] = (1980, 2, 1, 0, 0, 0)
ZIP_UNIX_CREATE_SYSTEM = 3
ZIP_FILE_UNIX_MODE = 0o100644
ZIP_EXTERNAL_ATTR_SHIFT_BITS = 16

# JSON formatting indentation for TheiaLib.json (matches WPILib vendordeps/*.json).
JSON_INDENT_SPACES = 2

# Maven metadata timestamp format (UTC YYYYMMDDHHMMSS).
MAVEN_TIMESTAMP_FORMAT = "%Y%m%d%H%M%S"
MAVEN_TIMESTAMP_LEN = 14

# Standard Maven artifact checksum sidecars.
CHECKSUM_ALGORITHMS: tuple[tuple[str, str], ...] = (
    ("md5", "md5"),
    ("sha1", "sha1"),
    ("sha256", "sha256"),
    ("sha512", "sha512"),
)

# Source-leak guard policy: only C++ header files under include/theia/ may ship.
VERSION_HEADER_NAME = "Version.hpp"
ALLOWED_HEADER_SUFFIXES: tuple[str, ...] = (".hpp", ".h")
ALLOWED_BASE_URL_SCHEMES: frozenset[str] = frozenset({"https", "http", "file"})
FORBIDDEN_URL_CHARS: frozenset[str] = frozenset({' ', '\t', '\r', '\n', '"', "'", '<', '>'})

# Strict semantic version (`MAJOR.MINOR.PATCH[-PRERELEASE]`).
SEMVER_RE = re.compile(
    r"^(?P<major>0|[1-9][0-9]*)\.(?P<minor>0|[1-9][0-9]*)\.(?P<patch>0|[1-9][0-9]*)"
    r"(?:-(?P<prerelease>[0-9A-Za-z]+(?:[.-][0-9A-Za-z]+)*))?\Z"
)
# Strict WPILib year tag (e.g. `2027`, `2027_alpha7`, `2027-beta-1`).
WPILIB_YEAR_RE = re.compile(r"^[0-9]{4}(?:[_-][0-9A-Za-z]+(?:[_-][0-9A-Za-z]+)*)?\Z")
# C++ Version.hpp constant extractors.
VERSION_STRING_RE = re.compile(
    r'\bkVersionString\b\s*(?:\[\s*\])?\s*=\s*"([^"]+)"\s*;'
)
VERSION_MAJOR_RE = re.compile(r"\bkVersionMajor\b\s*=\s*([0-9]+)\s*;")
VERSION_MINOR_RE = re.compile(r"\bkVersionMinor\b\s*=\s*([0-9]+)\s*;")
VERSION_PATCH_RE = re.compile(r"\bkVersionPatch\b\s*=\s*([0-9]+)\s*;")

# Preprocessor directive matchers applied after stripping C/C++ comments.
PREPROCESSOR_INCLUDE_RE = re.compile(r'^[ \t]*#[ \t]*include[ \t]+(.+?)[ \t]*$')
PREPROCESSOR_IMPORT_RE = re.compile(r'^[ \t]*#[ \t]*import\b')
INCLUDE_DELIMITED_RE = re.compile(r'^(?:"([^"]+)"|<([^>]+)>)$')

# Forbidden internal repo paths, private deps, and platform SDKs that must
# never leak into the public TheiaLib vendordep headers.
FORBIDDEN_INCLUDE_RULES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("parent path traversal ('..')", re.compile(r"(?:^|/)\.\.(?:/|$)")),
    ("absolute path", re.compile(r"^[/\\]")),
    ("backslash path separator", re.compile(r"\\")),
    ("Theia core/ internal header", re.compile(r"(?:^|/)core(?:/|$)", re.IGNORECASE)),
    ("Theia server/ internal header", re.compile(r"(?:^|/)server(?:/|$)", re.IGNORECASE)),
    ("Theia adapters/ internal header", re.compile(r"(?:^|/)adapters(?:/|$)", re.IGNORECASE)),
    ("Theia deploy/ internal header", re.compile(r"(?:^|/)deploy(?:/|$)", re.IGNORECASE)),
    ("Theia tests/ internal header", re.compile(r"(?:^|/)tests(?:/|$)", re.IGNORECASE)),
    ("Theia third_party/ internal header", re.compile(r"(?:^|/)third_party(?:/|$)", re.IGNORECASE)),
    ("gpu_apriltags internal dependency", re.compile(r"(?:^|/)gpu_apriltags(?:[/._-]|$)", re.IGNORECASE)),
    ("nlohmann/json dependency", re.compile(r"(?:^|/)nlohmann(?:/|$)", re.IGNORECASE)),
    ("OpenCV dependency", re.compile(r"(?:^|/)opencv\d*(?:/|\.|$)", re.IGNORECASE)),
    ("Apple Metal / macOS framework", re.compile(
        r"(?:^|/)(?:Metal|MetalKit|AVFoundation|IOKit|CoreVideo|CoreMedia|ImageIO|Accelerate|Foundation|Cocoa)(?:/|\.)",
    )),
    ("internal C apriltag library", re.compile(r"^(?:apriltag(?:/|\.)|tag36h11\.h$)", re.IGNORECASE)),
    ("GoogleTest / GoogleMock test header", re.compile(r"(?:^|/)(?:gtest|gmock)(?:/|$)", re.IGNORECASE)),
)


class PackagingError(ValueError):
    """Fail-closed validation or packaging error."""


@dataclass(frozen=True)
class HeaderEntry:
    """Validated public header file to include in the vendordep archives."""

    rel_posix: str
    archive_name: str
    source_path: Path
    content_bytes: bytes


@dataclass(frozen=True)
class PackageResult:
    """Summary of files generated for a packaged TheiaLib release."""

    version: str
    wpilib_year: str
    base_url: str
    output_dir: Path
    vendordep_json_path: Path
    maven_artifact_dir: Path
    maven_metadata_path: Path
    all_versions: tuple[str, ...]
    header_files: tuple[str, ...]
    generated_files: tuple[Path, ...]


def validate_version(version: str) -> str:
    """Validate semantic version format and reject whitespace/path chars."""
    if not isinstance(version, str) or not SEMVER_RE.match(version):
        raise PackagingError(
            f"Invalid semantic version {version!r}; expected MAJOR.MINOR.PATCH[-prerelease]"
        )
    return version


def validate_wpilib_year(wpilib_year: str) -> str:
    """Validate WPILib year string (e.g. '2027_alpha7' or '2027')."""
    if not isinstance(wpilib_year, str) or not WPILIB_YEAR_RE.match(wpilib_year):
        raise PackagingError(
            f"Invalid wpilibYear {wpilib_year!r}; expected e.g. '2027_alpha7' or '2027'"
        )
    return wpilib_year


def validate_base_url(base_url: str) -> str:
    """Validate and normalize the GitHub Pages base URL (without trailing slash)."""
    if not isinstance(base_url, str) or not base_url:
        raise PackagingError("Base URL must be a non-empty string")
    if any(ch in FORBIDDEN_URL_CHARS for ch in base_url) or any(ord(ch) < 32 for ch in base_url):
        raise PackagingError(f"Base URL contains forbidden whitespace or HTML characters: {base_url!r}")
    normalized = base_url.rstrip("/")
    parsed = urlsplit(normalized)
    if parsed.scheme not in ALLOWED_BASE_URL_SCHEMES:
        raise PackagingError(
            f"Base URL scheme must be one of {sorted(ALLOWED_BASE_URL_SCHEMES)}: {base_url!r}"
        )
    if parsed.scheme in {"http", "https"} and not parsed.netloc:
        raise PackagingError(f"HTTP(S) base URL must include a host: {base_url!r}")
    if parsed.scheme == "file" and not parsed.path:
        raise PackagingError(f"file:// base URL must include a path: {base_url!r}")
    if parsed.query or parsed.fragment:
        raise PackagingError(f"Base URL must not contain query or fragment components: {base_url!r}")
    return normalized


def validate_timestamp(timestamp: str | None) -> str:
    """Validate or synthesize a UTC YYYYMMDDHHMMSS Maven lastUpdated timestamp."""
    if timestamp is None:
        return datetime.now(timezone.utc).strftime(MAVEN_TIMESTAMP_FORMAT)
    if len(timestamp) != MAVEN_TIMESTAMP_LEN or not timestamp.isdigit():
        raise PackagingError(
            f"Invalid --timestamp {timestamp!r}; expected {MAVEN_TIMESTAMP_LEN}-digit UTC YYYYMMDDHHMMSS"
        )
    try:
        datetime.strptime(timestamp, MAVEN_TIMESTAMP_FORMAT)
    except ValueError as exc:
        raise PackagingError(f"Invalid calendar date in --timestamp {timestamp!r}: {exc}") from exc
    return timestamp


def validate_uuid_v4(uuid_str: str) -> str:
    """Verify the pinned vendordep UUID is a canonical lowercase RFC 4122 v4 UUID."""
    try:
        parsed = uuid.UUID(uuid_str)
    except ValueError as exc:
        raise PackagingError(f"Invalid UUID {uuid_str!r}: {exc}") from exc
    if parsed.version != 4 or str(parsed) != uuid_str:
        raise PackagingError(f"Vendordep UUID must be canonical lowercase v4: {uuid_str!r}")
    return uuid_str


def _version_sort_key(version: str) -> tuple[int, int, int, int, tuple[tuple[int, int | str], ...]]:
    """SemVer sort key ordering prereleases before their matching stable release."""
    match = SEMVER_RE.match(version)
    if match is None:
        raise PackagingError(f"Cannot order non-SemVer version {version!r}")
    major = int(match.group("major"))
    minor = int(match.group("minor"))
    patch = int(match.group("patch"))
    prerelease = match.group("prerelease")
    if prerelease is None:
        return (major, minor, patch, 1, ())
    tokens: list[tuple[int, int | str]] = []
    for part in re.split(r"[.-]", prerelease):
        if part.isdigit():
            tokens.append((0, int(part)))
        else:
            tokens.append((1, part))
    return (major, minor, patch, 0, tuple(tokens))


def strip_cpp_comments(source: str) -> str:
    """Remove C/C++ line and block comments while preserving line structure.

    Handles backslash-newline continuations and string/char literals so
    commented-out `#include` examples do not false-positive while obfuscated
    directives like `#include /* comment */ "core/foo.hpp"` are still caught.
    """
    # Join physical backslash-newline continuations first (C++ translation phase 2).
    logical = re.sub(r"\\\r?\n", "", source)
    out: list[str] = []
    i = 0
    n = len(logical)
    while i < n:
        ch = logical[i]
        nxt = logical[i + 1] if i + 1 < n else ""
        # String literal
        if ch == '"':
            out.append(ch)
            i += 1
            while i < n:
                c = logical[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(logical[i + 1])
                    i += 2
                    continue
                i += 1
                if c == '"':
                    break
            continue
        # Character literal
        if ch == "'":
            out.append(ch)
            i += 1
            while i < n:
                c = logical[i]
                out.append(c)
                if c == "\\" and i + 1 < n:
                    out.append(logical[i + 1])
                    i += 2
                    continue
                i += 1
                if c == "'":
                    break
            continue
        # Line comment
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and logical[i] != "\n":
                i += 1
            continue
        # Block comment (replaced with space, preserving embedded newlines)
        if ch == "/" and nxt == "*":
            i += 2
            out.append(" ")
            while i < n:
                if logical[i] == "*" and i + 1 < n and logical[i + 1] == "/":
                    i += 2
                    break
                if logical[i] == "\n":
                    out.append("\n")
                i += 1
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def parse_version_header(version_hpp_path: Path) -> str:
    """Extract and validate `kVersionString` (and numeric parts) from Version.hpp."""
    if not version_hpp_path.is_file():
        raise PackagingError(f"Missing required version header: {version_hpp_path}")
    try:
        raw_text = version_hpp_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise PackagingError(f"Failed reading {version_hpp_path}: {exc}") from exc

    stripped = strip_cpp_comments(raw_text)
    str_matches = VERSION_STRING_RE.findall(stripped)
    if len(str_matches) != 1:
        raise PackagingError(
            f"Expected exactly one kVersionString definition in {version_hpp_path}, found {len(str_matches)}"
        )
    header_version = validate_version(str_matches[0])

    # Cross-check kVersionMajor/Minor/Patch if all three are defined in Version.hpp.
    major_m = VERSION_MAJOR_RE.findall(stripped)
    minor_m = VERSION_MINOR_RE.findall(stripped)
    patch_m = VERSION_PATCH_RE.findall(stripped)
    if major_m or minor_m or patch_m:
        if len(major_m) != 1 or len(minor_m) != 1 or len(patch_m) != 1:
            raise PackagingError(
                f"Inconsistent numeric version constants in {version_hpp_path}: "
                f"major={major_m}, minor={minor_m}, patch={patch_m}"
            )
        numeric_prefix = f"{int(major_m[0])}.{int(minor_m[0])}.{int(patch_m[0])}"
        base_semver = header_version.split("-", 1)[0]
        if base_semver != numeric_prefix:
            raise PackagingError(
                f"{version_hpp_path} internal version drift: kVersionString={header_version!r} "
                f"does not match kVersionMajor/Minor/Patch={numeric_prefix!r}"
            )
    return header_version


def check_header_text_for_leaks(rel_posix: str, header_text: str) -> list[str]:
    """Return all fail-closed source-leak violations found in a single header."""
    violations: list[str] = []
    stripped = strip_cpp_comments(header_text)
    for line_no, line in enumerate(stripped.splitlines(), start=1):
        if PREPROCESSOR_IMPORT_RE.match(line):
            violations.append(f"{rel_posix}:{line_no}: forbidden Objective-C #import directive")
            continue
        inc_match = PREPROCESSOR_INCLUDE_RE.match(line)
        if inc_match is None:
            continue
        target_expr = inc_match.group(1).strip()
        delim_match = INCLUDE_DELIMITED_RE.match(target_expr)
        if delim_match is None:
            violations.append(
                f"{rel_posix}:{line_no}: non-literal #include expression is forbidden: {target_expr!r}"
            )
            continue
        include_path = delim_match.group(1) if delim_match.group(1) is not None else delim_match.group(2)
        for reason, pattern in FORBIDDEN_INCLUDE_RULES:
            if pattern.search(include_path):
                violations.append(
                    f"{rel_posix}:{line_no}: forbidden include {include_path!r} ({reason})"
                )
                break
    return violations


def collect_and_validate_headers(include_dir: Path) -> list[HeaderEntry]:
    """Walk include_dir strictly (fail-closed) and validate every public header."""
    if not include_dir.is_dir():
        raise PackagingError(f"Include directory does not exist: {include_dir}")
    if include_dir.is_symlink():
        raise PackagingError(f"Include directory must not be a symlink: {include_dir}")

    resolved_root = include_dir.resolve()
    entries: list[HeaderEntry] = []
    violations: list[str] = []

    for dirpath, dirnames, filenames in os.walk(include_dir, followlinks=False):
        dirnames.sort()
        filenames.sort()
        cur_dir = Path(dirpath)
        for dn in dirnames:
            sub = cur_dir / dn
            if sub.is_symlink():
                violations.append(f"symlink directory forbidden in include tree: {sub}")
        for fn in filenames:
            fpath = cur_dir / fn
            rel_posix = fpath.relative_to(include_dir).as_posix()
            if fpath.is_symlink():
                violations.append(f"{rel_posix}: symlink file forbidden in include tree")
                continue
            if not fpath.is_file():
                violations.append(f"{rel_posix}: non-regular file forbidden in include tree")
                continue
            resolved_file = fpath.resolve()
            if resolved_root not in resolved_file.parents:
                violations.append(f"{rel_posix}: resolved path escapes include root")
                continue
            if not any(fn.endswith(suffix) for suffix in ALLOWED_HEADER_SUFFIXES):
                violations.append(
                    f"{rel_posix}: non-header file forbidden in vendordep include tree "
                    f"(allowed suffixes: {ALLOWED_HEADER_SUFFIXES})"
                )
                continue
            try:
                content_bytes = fpath.read_bytes()
                header_text = content_bytes.decode("utf-8")
            except (OSError, UnicodeDecodeError) as exc:
                violations.append(f"{rel_posix}: unreadable or non-UTF-8 header ({exc})")
                continue
            if not header_text.strip():
                violations.append(f"{rel_posix}: empty header file")
                continue
            violations.extend(check_header_text_for_leaks(rel_posix, header_text))
            entries.append(
                HeaderEntry(
                    rel_posix=rel_posix,
                    archive_name=f"{ZIP_HEADER_ROOT}/{rel_posix}",
                    source_path=fpath,
                    content_bytes=content_bytes,
                )
            )

    if violations:
        formatted = "\n  - ".join(violations)
        raise PackagingError(f"Source-leak / header hygiene check failed:\n  - {formatted}")
    if not entries:
        raise PackagingError(f"No public C++ headers ({ALLOWED_HEADER_SUFFIXES}) found in {include_dir}")

    entries.sort(key=lambda e: e.archive_name)
    return entries


def build_vendordep_dict(version: str, wpilib_year: str, base_url: str) -> dict[str, object]:
    """Construct the official WPILib 2027 C++-only header-only TheiaLib.json payload."""
    validate_uuid_v4(VENDORDEP_UUID)
    return {
        "fileName": VENDORDEP_FILE_NAME,
        "name": VENDORDEP_NAME,
        "version": version,
        "uuid": VENDORDEP_UUID,
        "wpilibYear": wpilib_year,
        "mavenUrls": [f"{base_url}/{MAVEN_SUBDIR}"],
        "jsonUrl": f"{base_url}/{VENDORDEP_FILE_NAME}",
        "javaDependencies": [],
        "jniDependencies": [],
        "cppDependencies": [
            {
                "groupId": MAVEN_GROUP_ID,
                "artifactId": MAVEN_ARTIFACT_ID,
                "version": version,
                "libName": CPP_LIB_NAME,
                "headerClassifier": HEADER_CLASSIFIER,
                "sourcesClassifier": SOURCES_CLASSIFIER,
                "sharedLibrary": False,
                "skipInvalidPlatforms": True,
                "binaryPlatforms": list(BINARY_PLATFORMS),
            }
        ],
    }


def render_pom_xml(version: str, base_url: str) -> str:
    """Render a valid Maven 4.0.0 POM matching WPILib native-cpp conventions."""
    esc_group = html.escape(MAVEN_GROUP_ID)
    esc_artifact = html.escape(MAVEN_ARTIFACT_ID)
    esc_version = html.escape(version)
    esc_name = html.escape(VENDORDEP_NAME)
    esc_url = html.escape(base_url)
    return (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        f'<project xsi:schemaLocation="{MAVEN_POM_SCHEMA_LOCATION}" '
        f'xmlns="{MAVEN_POM_XMLNS}"\n'
        f'    xmlns:xsi="{MAVEN_XSI_XMLNS}">\n'
        f"  <modelVersion>{MAVEN_MODEL_VERSION}</modelVersion>\n"
        f"  <groupId>{esc_group}</groupId>\n"
        f"  <artifactId>{esc_artifact}</artifactId>\n"
        f"  <version>{esc_version}</version>\n"
        "  <packaging>pom</packaging>\n"
        f"  <name>{esc_name}</name>\n"
        "  <description>Header-only C++23 WPILib 2027 client library for Theia FRC vision.</description>\n"
        f"  <url>{esc_url}</url>\n"
        "  <licenses>\n"
        "    <license>\n"
        "      <name>MIT License</name>\n"
        "      <url>https://opensource.org/licenses/MIT</url>\n"
        "    </license>\n"
        "  </licenses>\n"
        "</project>\n"
    )


def parse_existing_maven_metadata(metadata_path: Path) -> list[str]:
    """Read previously published versions from maven-metadata.xml (fail-closed on corruption)."""
    if not metadata_path.exists():
        return []
    try:
        root = ET.fromstring(metadata_path.read_text(encoding="utf-8"))
    except (OSError, ET.ParseError, UnicodeDecodeError) as exc:
        raise PackagingError(f"Existing maven-metadata.xml is invalid ({metadata_path}): {exc}") from exc

    if root.tag != "metadata":
        raise PackagingError(f"Existing {metadata_path} has unexpected root tag <{root.tag}>")
    existing_group = (root.findtext("groupId") or "").strip()
    existing_artifact = (root.findtext("artifactId") or "").strip()
    if existing_group != MAVEN_GROUP_ID or existing_artifact != MAVEN_ARTIFACT_ID:
        raise PackagingError(
            f"Existing {metadata_path} coordinates ({existing_group}:{existing_artifact}) "
            f"do not match expected {MAVEN_GROUP_ID}:{MAVEN_ARTIFACT_ID}"
        )

    versions: list[str] = []
    versions_el = root.find("versioning/versions")
    if versions_el is not None:
        for ver_el in versions_el.findall("version"):
            text = (ver_el.text or "").strip()
            if text:
                validate_version(text)
                versions.append(text)
    return versions


def render_maven_metadata_xml(versions: Sequence[str], timestamp: str) -> tuple[str, tuple[str, ...]]:
    """Merge, sort, and render Maven maven-metadata.xml for all published versions."""
    unique_sorted = tuple(sorted(set(versions), key=_version_sort_key))
    if not unique_sorted:
        raise PackagingError("Cannot render maven-metadata.xml with zero versions")
    latest = unique_sorted[-1]
    stable = [v for v in unique_sorted if "-" not in v]
    release = stable[-1] if stable else latest

    version_lines = "\n".join(
        f"      <version>{html.escape(ver)}</version>" for ver in unique_sorted
    )
    xml_text = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        "<metadata>\n"
        f"  <groupId>{html.escape(MAVEN_GROUP_ID)}</groupId>\n"
        f"  <artifactId>{html.escape(MAVEN_ARTIFACT_ID)}</artifactId>\n"
        "  <versioning>\n"
        f"    <latest>{html.escape(latest)}</latest>\n"
        f"    <release>{html.escape(release)}</release>\n"
        "    <versions>\n"
        f"{version_lines}\n"
        "    </versions>\n"
        f"    <lastUpdated>{html.escape(timestamp)}</lastUpdated>\n"
        "  </versioning>\n"
        "</metadata>\n"
    )
    return xml_text, unique_sorted


def render_site_readme(version: str, wpilib_year: str, base_url: str, headers: Sequence[HeaderEntry]) -> str:
    """Render README.md for the public deslobodzian/theia-vendordep GitHub Pages repo."""
    json_url = f"{base_url}/{VENDORDEP_FILE_NAME}"
    header_bullets = "\n".join(f"- `#include <{entry.archive_name}>`" for entry in headers)
    return (
        "# TheiaLib (WPILib 2027 C++ Vendordep)\n\n"
        "Header-only C++23 client library for consuming [Theia](https://github.com/deslobodzian/theia) "
        "vision pose estimates, camera health telemetry, and closed-loop simulation topics over "
        "WPILib 2027 NetworkTables 4 (NT4).\n\n"
        f"- **Current Version:** `{version}`\n"
        f"- **WPILib Year:** `{wpilib_year}`\n"
        "- **Language:** C++23 (header-only; zero extra native binaries required)\n"
        f"- **Online Install URL:** `{json_url}`\n\n"
        "## Install in WPILib VS Code\n\n"
        "1. Open your WPILib 2027 C++ robot project in VS Code.\n"
        "2. Press `Ctrl+Shift+P` (macOS: `Cmd+Shift+P`) and run **WPILib: Manage Vendor Libraries**.\n"
        "3. Choose **Install new libraries (online)** and paste:\n\n"
        "```text\n"
        f"{json_url}\n"
        "```\n\n"
        "Or install from the command line with GradleRIO:\n\n"
        "```sh\n"
        f"./gradlew vendordep --url={json_url}\n"
        "```\n\n"
        "## Quick Start (C++23)\n\n"
        "```cpp\n"
        "#include <theia/TheiaVision.hpp>\n\n"
        "// In your drivetrain / vision subsystem:\n"
        "theia::TheiaVision vision_{theia::Config{\n"
        "    .table_prefix = \"/vision\",\n"
        "}};\n\n"
        "// Inside Periodic():\n"
        "// Pass robot-relative ChassisVelocities for SE(2) multi-camera skew compensation\n"
        "// (or omit the third argument if only sending gyro heading):\n"
        "vision_.UpdatePoseEstimator(pose_estimator_, gyro_.GetRotation2d(), chassis_velocities);\n"
        "```\n\n"
        "## Packaged Public Headers\n\n"
        f"{header_bullets}\n\n"
        "## License\n\n"
        "MIT License. See `LICENSE` inside the Maven header archive.\n"
    )


def render_index_html(
    version: str,
    wpilib_year: str,
    base_url: str,
    headers: Sequence[HeaderEntry],
    all_versions: Sequence[str],
) -> str:
    """Render a zero-CDN, offline-safe GitHub Pages landing page."""
    json_url = f"{base_url}/{VENDORDEP_FILE_NAME}"
    metadata_rel = (
        f"./{MAVEN_SUBDIR}/"
        f"{MAVEN_GROUP_ID.replace('.', '/')}/{MAVEN_ARTIFACT_ID}/maven-metadata.xml"
    )
    esc_ver = html.escape(version)
    esc_year = html.escape(wpilib_year)
    esc_json_url = html.escape(json_url)
    esc_metadata_rel = html.escape(metadata_rel)
    header_items = "\n".join(
        f"          <li><code>#include &lt;{html.escape(e.archive_name)}&gt;</code></li>"
        for e in headers
    )
    version_items = "\n".join(
        f"          <li><code>{html.escape(v)}</code></li>"
        for v in reversed(all_versions)
    )
    snippet = html.escape(
        '#include <theia/TheiaVision.hpp>\n'
        '\n'
        'class SwerveVisionSubsystem {\n'
        ' public:\n'
        '  void Periodic(auto& pose_estimator, const wpi::math::Rotation2d& heading,\n'
        '                const theia::ChassisVelocities& robot_relative_velocities) {\n'
        '    vision_.UpdatePoseEstimator(pose_estimator, heading,\n'
        '                                robot_relative_velocities);\n'
        '  }\n'
        '\n'
        ' private:\n'
        '  theia::TheiaVision vision_{theia::Config{\n'
        '      .table_prefix = "/vision",\n'
        '  }};\n'
        '};'
    )
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>TheiaLib — WPILib 2027 C++ Vendordep</title>
  <style>
    :root {{
      color-scheme: light dark;
      --bg: #0f1419;
      --card: #182028;
      --border: #2c3845;
      --text: #e8eef5;
      --muted: #9eb0c2;
      --accent: #38bdf8;
      --accent-dark: #0284c7;
      --code-bg: #0b0f14;
      --ok: #34d399;
    }}
    @media (prefers-color-scheme: light) {{
      :root {{
        --bg: #f6f8fa;
        --card: #ffffff;
        --border: #d0d7de;
        --text: #1f2328;
        --muted: #59636e;
        --accent: #0969da;
        --accent-dark: #0550ae;
        --code-bg: #f0f3f6;
        --ok: #1a7f37;
      }}
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 2rem 1rem 4rem;
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.55;
    }}
    main {{
      max-width: 820px;
      margin: 0 auto;
    }}
    .badges {{
      display: flex;
      flex-wrap: wrap;
      gap: 0.5rem;
      margin: 0.75rem 0 1.5rem;
    }}
    .badge {{
      display: inline-block;
      padding: 0.2rem 0.65rem;
      border-radius: 999px;
      border: 1px solid var(--border);
      background: var(--card);
      font-size: 0.85rem;
      color: var(--muted);
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 1.25rem 1.5rem;
      margin-bottom: 1.25rem;
    }}
    h1 {{ margin: 0; font-size: 2rem; }}
    h2 {{ margin-top: 0; font-size: 1.2rem; }}
    p.lead {{ color: var(--muted); margin: 0.4rem 0 0; }}
    .url-row {{
      display: flex;
      gap: 0.5rem;
      flex-wrap: wrap;
      align-items: stretch;
    }}
    .url-input {{
      flex: 1 1 320px;
      padding: 0.6rem 0.75rem;
      border: 1px solid var(--border);
      border-radius: 6px;
      background: var(--code-bg);
      color: var(--text);
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
      font-size: 0.92rem;
    }}
    button {{
      padding: 0.6rem 1rem;
      border: 0;
      border-radius: 6px;
      background: var(--accent);
      color: #ffffff;
      font-weight: 600;
      cursor: pointer;
    }}
    button:hover {{ background: var(--accent-dark); }}
    .status {{
      margin-left: 0.5rem;
      font-size: 0.9rem;
      color: var(--ok);
      align-self: center;
    }}
    pre {{
      background: var(--code-bg);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 0.9rem 1rem;
      overflow-x: auto;
      font-size: 0.88rem;
    }}
    code {{
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    a {{ color: var(--accent); }}
    ul {{ padding-left: 1.25rem; }}
  </style>
</head>
<body>
  <main>
    <header>
      <h1>TheiaLib</h1>
      <p class="lead">Header-only C++23 WPILib 2027 vendordep for Theia FRC vision over NetworkTables 4.</p>
      <div class="badges">
        <span class="badge">Version: <strong>{esc_ver}</strong></span>
        <span class="badge">WPILib Year: <strong>{esc_year}</strong></span>
        <span class="badge">C++23 Header-Only</span>
        <span class="badge">MIT License</span>
      </div>
    </header>

    <section class="card">
      <h2>1-Click Online Vendor Library URL</h2>
      <div class="url-row">
        <input id="vendordep-url" class="url-input" type="text" readonly value="{esc_json_url}" aria-label="TheiaLib.json URL">
        <button id="copy-btn" type="button">Copy URL</button>
        <span id="copy-status" class="status" role="status" aria-live="polite"></span>
      </div>
      <p>
        In WPILib VS Code: <strong>WPILib: Manage Vendor Libraries &rarr; Install new libraries (online)</strong> and paste the URL above,
        or download <a href="./{VENDORDEP_FILE_NAME}">{VENDORDEP_FILE_NAME}</a> directly.
      </p>
      <pre><code>./gradlew vendordep --url={esc_json_url}</code></pre>
    </section>

    <section class="card">
      <h2>Quick Start (C++23)</h2>
      <pre><code>{snippet}</code></pre>
    </section>

    <section class="card">
      <h2>Packaged Headers &amp; Maven Artifacts</h2>
      <ul>
{header_items}
      </ul>
      <p>
        Maven metadata: <a href="{esc_metadata_rel}"><code>maven-metadata.xml</code></a>
      </p>
      <h3>Published Versions</h3>
      <ul>
{version_items}
      </ul>
    </section>
  </main>
  <script>
    (function () {{
      var btn = document.getElementById("copy-btn");
      var input = document.getElementById("vendordep-url");
      var status = document.getElementById("copy-status");
      if (!btn || !input || !status) return;
      btn.addEventListener("click", function () {{
        var text = input.value;
        if (navigator.clipboard && navigator.clipboard.writeText) {{
          navigator.clipboard.writeText(text).then(function () {{
            status.textContent = "Copied!";
          }}).catch(function () {{
            input.select();
            document.execCommand("copy");
            status.textContent = "Copied!";
          }});
        }} else {{
          input.select();
          document.execCommand("copy");
          status.textContent = "Copied!";
        }}
      }});
    }})();
  </script>
</body>
</html>
"""


def _write_bytes_atomic(target: Path, data: bytes) -> None:
    """Atomically write bytes to target via a sibling temp file + os.replace()."""
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_deterministic_zip(target: Path, archive_items: Sequence[tuple[str, bytes]]) -> bytes:
    """Build a reproducible zip archive with sorted entries and fixed 1980-02-01 mtime."""
    sorted_items = sorted(archive_items, key=lambda pair: pair[0])
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    tmp_path = Path(tmp_name)
    try:
        os.close(fd)
        with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arcname, payload in sorted_items:
                info = zipfile.ZipInfo(filename=arcname, date_time=ZIP_DETERMINISTIC_DATE_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.create_system = ZIP_UNIX_CREATE_SYSTEM
                info.external_attr = ZIP_FILE_UNIX_MODE << ZIP_EXTERNAL_ATTR_SHIFT_BITS
                zf.writestr(info, payload)
        zip_bytes = tmp_path.read_bytes()
        os.replace(tmp_path, target)
        return zip_bytes
    except BaseException:
        tmp_path.unlink(missing_ok=True)
        raise


def _write_checksums(artifact_path: Path, data: bytes) -> list[Path]:
    """Write .md5, .sha1, .sha256, and .sha512 bare-hex Maven checksum sidecars."""
    written: list[Path] = []
    for suffix, algo_name in CHECKSUM_ALGORITHMS:
        digest = hashlib.new(algo_name, data).hexdigest()
        sidecar = Path(f"{artifact_path}.{suffix}")
        _write_bytes_atomic(sidecar, digest.encode("ascii"))
        written.append(sidecar)
    return written


def package_vendordep(
    *,
    include_dir: Path,
    license_path: Path,
    output_dir: Path,
    version: str | None = None,
    wpilib_year: str = DEFAULT_WPILIB_YEAR,
    base_url: str = DEFAULT_BASE_URL,
    allow_version_mismatch: bool = False,
    timestamp: str | None = None,
) -> PackageResult:
    """Validate headers/version and emit a complete GitHub Pages vendordep directory."""
    # Phase 1: Validate all inputs BEFORE touching output_dir (fail-closed).
    norm_year = validate_wpilib_year(wpilib_year)
    norm_base_url = validate_base_url(base_url)
    norm_timestamp = validate_timestamp(timestamp)

    if not license_path.is_file():
        raise PackagingError(f"Missing LICENSE file: {license_path}")
    license_bytes = license_path.read_bytes()
    if not license_bytes.strip():
        raise PackagingError(f"LICENSE file is empty: {license_path}")

    headers = collect_and_validate_headers(include_dir)
    header_version = parse_version_header(include_dir / VERSION_HEADER_NAME)

    if version is None:
        effective_version = header_version
    else:
        effective_version = validate_version(version)
        if effective_version != header_version and not allow_version_mismatch:
            raise PackagingError(
                f"Version mismatch: --version={effective_version!r} does not match "
                f"{VERSION_HEADER_NAME} kVersionString={header_version!r} "
                f"(pass --allow-version-mismatch to override explicitly)"
            )

    maven_group_rel = Path(*MAVEN_GROUP_ID.split("."))
    maven_artifact_dir = output_dir / MAVEN_SUBDIR / maven_group_rel / MAVEN_ARTIFACT_ID
    maven_version_dir = maven_artifact_dir / effective_version
    maven_metadata_path = maven_artifact_dir / "maven-metadata.xml"

    existing_versions = parse_existing_maven_metadata(maven_metadata_path)
    metadata_xml, all_versions = render_maven_metadata_xml(
        [*existing_versions, effective_version],
        norm_timestamp,
    )
    pom_xml = render_pom_xml(effective_version, norm_base_url)
    vendordep_payload = build_vendordep_dict(effective_version, norm_year, norm_base_url)
    vendordep_json_bytes = (
        json.dumps(vendordep_payload, indent=JSON_INDENT_SPACES) + "\n"
    ).encode("utf-8")
    readme_bytes = render_site_readme(effective_version, norm_year, norm_base_url, headers).encode("utf-8")
    index_html_bytes = render_index_html(
        effective_version, norm_year, norm_base_url, headers, all_versions
    ).encode("utf-8")

    # Phase 2: Materialize artifacts atomically.
    output_dir.mkdir(parents=True, exist_ok=True)
    generated: list[Path] = []

    header_archive_items: list[tuple[str, bytes]] = [(ZIP_LICENSE_ENTRY, license_bytes)]
    header_archive_items.extend((entry.archive_name, entry.content_bytes) for entry in headers)

    placeholder_archive_items: list[tuple[str, bytes]] = [(ZIP_LICENSE_ENTRY, license_bytes)]

    zip_specs: list[tuple[str, list[tuple[str, bytes]]]] = [
        (HEADER_CLASSIFIER, header_archive_items),
        (SOURCES_CLASSIFIER, header_archive_items),
    ]
    for classifier in STATIC_PLACEHOLDER_CLASSIFIERS:
        zip_specs.append((classifier, placeholder_archive_items))

    for classifier, items in zip_specs:
        zip_path = maven_version_dir / f"{MAVEN_ARTIFACT_ID}-{effective_version}-{classifier}.zip"
        zip_bytes = _write_deterministic_zip(zip_path, items)
        generated.append(zip_path)
        generated.extend(_write_checksums(zip_path, zip_bytes))

    pom_path = maven_version_dir / f"{MAVEN_ARTIFACT_ID}-{effective_version}.pom"
    pom_bytes = pom_xml.encode("utf-8")
    _write_bytes_atomic(pom_path, pom_bytes)
    generated.append(pom_path)
    generated.extend(_write_checksums(pom_path, pom_bytes))

    metadata_bytes = metadata_xml.encode("utf-8")
    _write_bytes_atomic(maven_metadata_path, metadata_bytes)
    generated.append(maven_metadata_path)
    generated.extend(_write_checksums(maven_metadata_path, metadata_bytes))

    vendordep_json_path = output_dir / VENDORDEP_FILE_NAME
    _write_bytes_atomic(vendordep_json_path, vendordep_json_bytes)
    generated.append(vendordep_json_path)

    nojekyll_path = output_dir / ".nojekyll"
    _write_bytes_atomic(nojekyll_path, b"")
    generated.append(nojekyll_path)

    readme_path = output_dir / "README.md"
    _write_bytes_atomic(readme_path, readme_bytes)
    generated.append(readme_path)

    index_path = output_dir / "index.html"
    _write_bytes_atomic(index_path, index_html_bytes)
    generated.append(index_path)

    return PackageResult(
        version=effective_version,
        wpilib_year=norm_year,
        base_url=norm_base_url,
        output_dir=output_dir,
        vendordep_json_path=vendordep_json_path,
        maven_artifact_dir=maven_artifact_dir,
        maven_metadata_path=maven_metadata_path,
        all_versions=all_versions,
        header_files=tuple(entry.archive_name for entry in headers),
        generated_files=tuple(generated),
    )


def _default_repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser."""
    repo_root = _default_repo_root()
    parser = argparse.ArgumentParser(
        description=(
            "Package TheiaLib C++23 headers into a WPILib 2027 GitHub Pages "
            "vendordep repository (deslobodzian/theia-vendordep)."
        )
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Destination directory for the GitHub Pages site (preserves older Maven versions).",
    )
    parser.add_argument(
        "--version",
        default=None,
        help="Semantic version to publish (defaults to kVersionString in Version.hpp).",
    )
    parser.add_argument(
        "--allow-version-mismatch",
        action="store_true",
        help="Explicitly allow --version to differ from Version.hpp kVersionString.",
    )
    parser.add_argument(
        "--wpilib-year",
        default=DEFAULT_WPILIB_YEAR,
        help=f"WPILib vendordep wpilibYear field (default: {DEFAULT_WPILIB_YEAR}).",
    )
    parser.add_argument(
        "--base-url",
        default=DEFAULT_BASE_URL,
        help=f"Public GitHub Pages base URL (default: {DEFAULT_BASE_URL}).",
    )
    parser.add_argument(
        "--include-dir",
        type=Path,
        default=repo_root / "clients" / "wpilib" / "include" / ZIP_HEADER_ROOT,
        help="Directory containing public theia/*.hpp headers.",
    )
    parser.add_argument(
        "--license",
        dest="license_path",
        type=Path,
        default=repo_root / "LICENSE",
        help="Path to the MIT LICENSE file bundled in each archive.",
    )
    parser.add_argument(
        "--timestamp",
        default=None,
        help="Optional UTC YYYYMMDDHHMMSS timestamp for deterministic maven-metadata.xml.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint."""
    if sys.version_info < MIN_PYTHON_VERSION:
        print(
            f"error: package_vendordep requires Python >= {MIN_PYTHON_VERSION[0]}.{MIN_PYTHON_VERSION[1]}",
            file=sys.stderr,
        )
        return EXIT_CODE_ERROR

    parser = build_arg_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        code = exc.code if isinstance(exc.code, int) else EXIT_CODE_USAGE_ERROR
        return code

    try:
        result = package_vendordep(
            include_dir=args.include_dir,
            license_path=args.license_path,
            output_dir=args.output_dir,
            version=args.version,
            wpilib_year=args.wpilib_year,
            base_url=args.base_url,
            allow_version_mismatch=args.allow_version_mismatch,
            timestamp=args.timestamp,
        )
    except PackagingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CODE_ERROR

    print(
        f"Packaged {VENDORDEP_NAME} {result.version} (wpilibYear={result.wpilib_year}) -> "
        f"{result.output_dir} ({len(result.header_files)} headers, "
        f"{len(result.generated_files)} files written, "
        f"{len(result.all_versions)} version(s) in maven-metadata.xml)"
    )
    return EXIT_CODE_OK


if __name__ == "__main__":
    sys.exit(main())
