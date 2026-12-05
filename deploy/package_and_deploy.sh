#!/usr/bin/env bash
# Builds an optimized (-c opt) release bundle of vision_server + web/dist +
# 2026 field layout + LaunchAgent plist, optionally signs the binary for stable
# macOS TCC camera permissions, and optionally deploys via rsync/ssh to a Mac mini.
#
# Usage:
#   ./deploy/package_and_deploy.sh [--out dist/frc-vision] [--sign "Developer ID Application: ..."] \
#       [--host robot@10.56.87.11] [--skip-web] [--skip-bazel]

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

OUT_DIR="${REPO_ROOT}/dist/frc-vision"
SIGN_IDENTITY=""
REMOTE_HOST=""
REMOTE_DIR="/opt/frc-vision"
SKIP_WEB=0
SKIP_BAZEL=0
BAZEL_EXTRA_FLAGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out)
      OUT_DIR="${2:?missing output dir}"
      shift 2
      ;;
    --sign)
      SIGN_IDENTITY="${2:?missing codesign identity}"
      shift 2
      ;;
    --host)
      REMOTE_HOST="${2:?missing ssh host (e.g. robot@10.56.87.11)}"
      shift 2
      ;;
    --remote-dir)
      REMOTE_DIR="${2:?missing remote directory}"
      shift 2
      ;;
    --skip-web)
      SKIP_WEB=1
      shift
      ;;
    --skip-bazel)
      SKIP_BAZEL=1
      shift
      ;;
    -h|--help)
      sed -n '2,9p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

echo "=== Packaging FRC Vision Server ==="
echo "Repo:   ${REPO_ROOT}"
echo "Bundle: ${OUT_DIR}"

# 1. Build frontend production bundle (zero-CDN local static assets)
if [[ "$SKIP_WEB" -eq 0 ]]; then
  echo ""
  echo "[1/4] Building Web UI (pnpm build)..."
  (cd "${REPO_ROOT}/web" && pnpm build)
fi

if [[ ! -f "${REPO_ROOT}/web/dist/index.html" ]]; then
  echo "Error: ${REPO_ROOT}/web/dist/index.html missing. Run 'cd web && pnpm build'." >&2
  exit 1
fi

# 2. Build optimized C++/Metal vision_server binary
if [[ "$SKIP_BAZEL" -eq 0 ]]; then
  echo ""
  echo "[2/4] Building optimized vision_server (bazel build -c opt //server:vision_server)..."
  (cd "${REPO_ROOT}" && bazel ${BAZEL_EXTRA_FLAGS[@]+"${BAZEL_EXTRA_FLAGS[@]}"} build -c opt //server:vision_server)
fi

BIN_PATH="${REPO_ROOT}/bazel-bin/server/vision_server"
if [[ ! -x "$BIN_PATH" ]]; then
  echo "Error: binary not found at ${BIN_PATH}" >&2
  exit 1
fi

# 3. Assemble self-contained bundle
echo ""
echo "[3/4] Assembling bundle in ${OUT_DIR}..."
rm -rf "${OUT_DIR}"
mkdir -p "${OUT_DIR}/web" "${OUT_DIR}/config" "${OUT_DIR}/recordings" "${OUT_DIR}/logs"

cp "${BIN_PATH}" "${OUT_DIR}/vision_server"
chmod 755 "${OUT_DIR}/vision_server"
cp -R "${REPO_ROOT}/web/dist" "${OUT_DIR}/web/dist"
cp "${REPO_ROOT}/core/data/2026-rebuilt-welded.json" "${OUT_DIR}/2026-rebuilt-welded.json"
cp "${SCRIPT_DIR}/com.frc.vision.plist" "${OUT_DIR}/com.frc.vision.plist"
cp "${SCRIPT_DIR}/setup_mac_mini.sh" "${OUT_DIR}/setup_mac_mini.sh"
chmod 755 "${OUT_DIR}/setup_mac_mini.sh"

# Sign with a consistent identity so macOS TCC retains Camera permission across deploys.
if [[ -n "$SIGN_IDENTITY" ]]; then
  echo "Signing vision_server with identity: ${SIGN_IDENTITY}"
  codesign --force --options runtime --timestamp --sign "${SIGN_IDENTITY}" "${OUT_DIR}/vision_server"
  codesign --verify --verbose=2 "${OUT_DIR}/vision_server"
else
  echo "Note: No --sign identity provided (ad-hoc signature). Pass --sign \"<identity>\" on macOS to preserve TCC Camera approval across rebuilds."
fi

# 4. Optional SSH deploy + LaunchAgent reload
if [[ -n "$REMOTE_HOST" ]]; then
  echo ""
  echo "[4/4] Deploying to ${REMOTE_HOST}:${REMOTE_DIR}..."
  ssh "${REMOTE_HOST}" "mkdir -p '${REMOTE_DIR}/web' '${REMOTE_DIR}/config' '${REMOTE_DIR}/recordings' '${REMOTE_DIR}/logs' ~/Library/LaunchAgents"
  rsync -av --delete "${OUT_DIR}/web/dist/" "${REMOTE_HOST}:${REMOTE_DIR}/web/dist/"
  rsync -av \
    "${OUT_DIR}/vision_server" \
    "${OUT_DIR}/2026-rebuilt-welded.json" \
    "${OUT_DIR}/com.frc.vision.plist" \
    "${OUT_DIR}/setup_mac_mini.sh" \
    "${REMOTE_HOST}:${REMOTE_DIR}/"
  ssh "${REMOTE_HOST}" "cp '${REMOTE_DIR}/com.frc.vision.plist' ~/Library/LaunchAgents/com.frc.vision.plist && \
    launchctl bootout gui/\$(id -u)/com.frc.vision 2>/dev/null || true; \
    launchctl bootstrap gui/\$(id -u) ~/Library/LaunchAgents/com.frc.vision.plist && \
    launchctl kickstart -k gui/\$(id -u)/com.frc.vision"
  echo "Deployed and restarted com.frc.vision on ${REMOTE_HOST}."
else
  echo ""
  echo "[4/4] Bundle ready at ${OUT_DIR} (pass --host robot@10.TE.AM.11 to deploy over SSH)."
fi
