# Publishing `TheiaLib` to `deslobodzian/theia-vendordep`

`TheiaLib` is distributed as a public, header-only C++23 WPILib 2027 vendordep via
GitHub Pages at:

- Landing page: `https://deslobodzian.github.io/theia-vendordep/`
- Online vendordep URL: `https://deslobodzian.github.io/theia-vendordep/TheiaLib.json`
- Maven repository: `https://deslobodzian.github.io/theia-vendordep/maven`

Publishing through `deslobodzian/theia-vendordep` lets students install `TheiaLib.json`
directly in WPILib VS Code or GradleRIO without needing access to the private
`deslobodzian/theia` repository.

---

## Prerequisites

- Python `>= 3.14` (e.g. `/opt/homebrew/bin/python3` on macOS).
- Local clone of this repository (`theia`) and a sibling clone of the public
  distribution repository (`theia-vendordep`):

```sh
git clone https://github.com/deslobodzian/theia-vendordep.git ../theia-vendordep
```

---

## Step-by-Step Release Procedure

### 1. Bump the Version in `Version.hpp` and Run Checks

Update `kVersionMajor`, `kVersionMinor`, `kVersionPatch`, and `kVersionString` in
`clients/wpilib/include/theia/Version.hpp`, then verify the C++ library and packager
tests pass:

```sh
bazel test --nocache_test_results --test_output=errors //clients/wpilib/...
```

`package_vendordep.py` parses `Version.hpp` automatically and **fails closed** if
`--version` disagrees with `kVersionString` (unless `--allow-version-mismatch` is
explicitly passed) or if any internal `core/`, `server/`, `adapters/`, `deploy/`,
`gpu_apriltags/`, `nlohmann/`, `opencv`, or `Metal` header leaks into
`clients/wpilib/include/theia/`.

### 2. Package Into the `theia-vendordep` Working Tree

Pull the latest `main` in `../theia-vendordep` first so previously published versions
in `maven/com/github/deslobodzian/theia/theialib-cpp/` and `maven-metadata.xml` are
preserved and merged cleanly:

```sh
git -C ../theia-vendordep checkout main
git -C ../theia-vendordep pull --ff-only

/opt/homebrew/bin/python3 clients/wpilib/packaging/package_vendordep.py \
  --output-dir ../theia-vendordep \
  --wpilib-year 2027_alpha7
```

Useful flags:
- `--version <semver>`: explicitly assert the release version (checked against `Version.hpp`).
- `--wpilib-year <year>`: set `wpilibYear` in `TheiaLib.json` (update from `2027_alpha7` to `2027` once WPILib 2027 reaches GA).
- `--base-url <url>`: override `https://deslobodzian.github.io/theia-vendordep` for staging or local `file://` Gradle testing.
- `--timestamp <YYYYMMDDHHMMSS>`: pin UTC `lastUpdated` in `maven-metadata.xml` for reproducible builds.

### 3. Inspect the Generated Site Before Pushing

Confirm that only public headers, `LICENSE`, Maven metadata/checksums, `TheiaLib.json`,
`.nojekyll`, `README.md`, and `index.html` were written:

```sh
git -C ../theia-vendordep status
unzip -l ../theia-vendordep/maven/com/github/deslobodzian/theia/theialib-cpp/*/theialib-cpp-*-headers.zip
cat ../theia-vendordep/TheiaLib.json
```

Verify:
- `uuid` in `TheiaLib.json` remains permanently pinned to `85ae14d8-1f4a-4256-92b2-dc22226dfb3c`.
- Older `<version>/` folders under `maven/com/github/deslobodzian/theia/theialib-cpp/`
  are still intact so teams pinned to earlier versions keep building.
- Every `.zip`, `.pom`, and `maven-metadata.xml` has `.md5`, `.sha1`, `.sha256`, and `.sha512` sidecars.

### 4. Commit and Push to `deslobodzian/theia-vendordep`

```sh
VERSION="$(/opt/homebrew/bin/python3 -c '
import json
print(json.load(open("../theia-vendordep/TheiaLib.json"))["version"])
')"

git -C ../theia-vendordep add -A
git -C ../theia-vendordep commit -m "Release TheiaLib ${VERSION}"
git -C ../theia-vendordep tag -a "v${VERSION}" -m "TheiaLib ${VERSION}"
git -C ../theia-vendordep push origin main --tags
```

### 5. One-Time GitHub Pages Configuration

1. Open `https://github.com/deslobodzian/theia-vendordep/settings/pages`.
2. Under **Build and deployment**:
   - **Source:** `Deploy from a branch`
   - **Branch:** `main`, folder `/ (root)`
3. Click **Save** and wait ~1 minute for GitHub Pages to publish.
4. Verify live endpoints:

```sh
curl -fsSL https://deslobodzian.github.io/theia-vendordep/TheiaLib.json
curl -fsSL https://deslobodzian.github.io/theia-vendordep/maven/com/github/deslobodzian/theia/theialib-cpp/maven-metadata.xml
```

Students can then install in WPILib VS Code via **WPILib: Manage Vendor Libraries ->
Install new libraries (online)** using:

```text
https://deslobodzian.github.io/theia-vendordep/TheiaLib.json
```

Or via GradleRIO CLI:

```sh
./gradlew vendordep --url=https://deslobodzian.github.io/theia-vendordep/TheiaLib.json
```

---

## Technical Note: WPILib 2027 Header-Only Resolution in GradleRIO

In WPILib 2027 (`native-utils-2027.14.3`), `WPIVendorDepsExtension.CppArtifact.useInRio()`
checks `Arrays.asList(binaryPlatforms).contains("linuxsystemcore")`. If `binaryPlatforms`
were empty (`[]`), desktop simulation targets would still receive `theia/*.hpp`, but
SystemCore (`linuxsystemcore`) robot builds would drop the vendordep completely and fail
with missing headers.

To stay 100% header-only while working natively on **both** SystemCore and desktop
simulation/unit tests:

- `TheiaLib.json` sets `"sharedLibrary": false`, `"skipInvalidPlatforms": true`, and
  `"binaryPlatforms": ["linuxsystemcore"]`.
- Desktop targets (`osxuniversal`, `windowsx86-64`, `windowsarm64`, `linuxx86-64`,
  `linuxarm64`) skip platform binary downloads via `skipInvalidPlatforms: true` and mount
  only `-headers.zip` and `-sources.zip`.
- SystemCore targets (`linuxsystemcore` release and debug) resolve `-headers.zip`,
  `-sources.zip`, and tiny header-only placeholder zips
  (`-linuxsystemcorestatic.zip` / `-linuxsystemcorestaticdebug.zip`) that contain only
  `LICENSE` and **zero** `.a`/`.lib` files, so `WPIStaticMavenDependency` adds zero
  linker inputs while wiring `theia/*.hpp` cleanly onto the SystemCore include path.
