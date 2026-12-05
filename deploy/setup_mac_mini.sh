#!/usr/bin/env bash
# Provision a headless Apple Silicon Mac mini for FRC competition use.
#
# Configures:
#   1. Power management (auto-boot after power loss, disable all sleep/USB suspend)
#   2. Static FRC Ethernet IP 10.TE.AM.11/24 and disables Wi-Fi (FMS compliance)
#   3. Creates /opt/frc-vision directories owned by current robot user
#   4. Checks FileVault / Auto-Login / macOS TCC Camera permission prerequisites
#
# Usage:
#   ./setup_mac_mini.sh --team 5687 [--eth-service "Ethernet"] [--ip-octet 11] [--dry-run]

set -euo pipefail

TEAM=""
ETH_SERVICE="Ethernet"
IP_OCTET="11"
DRY_RUN=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --team)
      TEAM="${2:?missing team number}"
      shift 2
      ;;
    --eth-service)
      ETH_SERVICE="${2:?missing network service name}"
      shift 2
      ;;
    --ip-octet)
      IP_OCTET="${2:?missing host octet}"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    -h|--help)
      sed -n '2,12p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $1" >&2
      exit 1
      ;;
  esac
done

if [[ -z "$TEAM" || ! "$TEAM" =~ ^[0-9]+$ || "$TEAM" -le 0 || "$TEAM" -gt 25599 ]]; then
  echo "Error: provide a valid FRC team number via --team <N> (e.g. --team 5687)" >&2
  exit 1
fi

HI=$((TEAM / 100))
LO=$((TEAM % 100))
STATIC_IP="10.${HI}.${LO}.${IP_OCTET}"
ROUTER_IP="10.${HI}.${LO}.1"
SUBNET="255.255.255.0"

run_cmd() {
  echo "+ $*"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$@"
  fi
}

echo "=== FRC Mac mini Provisioning (Team ${TEAM} -> ${STATIC_IP}/24) ==="

# 1. Power management: reboot immediately after breaker trip & never sleep.
echo ""
echo "[1/4] Configuring pmset (auto-restart on power loss, no sleep)..."
run_cmd sudo pmset -a \
  autorestart 1 \
  sleep 0 \
  disksleep 0 \
  displaysleep 0 \
  powernap 0 \
  standby 0 \
  autopoweroff 0 \
  womp 1

# 2. Static Ethernet IP and disable Wi-Fi (FMS forbids active robot Wi-Fi).
echo ""
echo "[2/4] Configuring static Ethernet (${ETH_SERVICE} -> ${STATIC_IP}) & disabling Wi-Fi..."
if [[ "$DRY_RUN" -eq 0 ]] && ! networksetup -listallnetworkservices 2>/dev/null | grep -Fxq "$ETH_SERVICE"; then
  echo "WARNING: Network service '${ETH_SERVICE}' not found. Available services:" >&2
  networksetup -listallnetworkservices >&2
  echo "Re-run with --eth-service \"<exact name>\" (e.g. \"USB 10/100/1000 LAN\")." >&2
  exit 1
fi
run_cmd sudo networksetup -setmanual "$ETH_SERVICE" "$STATIC_IP" "$SUBNET" "$ROUTER_IP"
run_cmd sudo networksetup -setdnsservers "$ETH_SERVICE" empty

WIFI_DEV="$(networksetup -listallhardwareports 2>/dev/null | awk '/Wi-Fi|AirPort/{getline; print $2; exit}' || true)"
if [[ -n "$WIFI_DEV" ]]; then
  run_cmd sudo networksetup -setairportpower "$WIFI_DEV" off
fi

# 3. Runtime directories under /opt/frc-vision.
echo ""
echo "[3/4] Creating /opt/frc-vision directories for user $(whoami)..."
run_cmd sudo mkdir -p /opt/frc-vision/config /opt/frc-vision/recordings /opt/frc-vision/logs /opt/frc-vision/web
run_cmd sudo chown -R "$(whoami)":staff /opt/frc-vision

# 4. Interactive macOS headless checklist (FileVault, Auto-Login, TCC Camera).
echo ""
echo "[4/4] Verifying headless boot & TCC camera prerequisites..."
if command -v fdesetup >/dev/null 2>&1; then
  FV_STATUS="$(fdesetup status 2>/dev/null || true)"
  echo "  FileVault: ${FV_STATUS}"
  if echo "$FV_STATUS" | grep -qi "On"; then
    echo "  ACTION REQUIRED: Turn FileVault OFF so Mac mini boots straight into macOS without a password prompt after power loss."
  fi
fi

cat <<EOF

=== Manual Checklist (one-time via monitor or Screen Sharing) ===
1. System Settings -> Users & Groups -> Automatically log in as: $(whoami)
   (Required so ~/Library/LaunchAgents/com.frc.vision.plist runs in an Aqua session.)
2. System Settings -> Privacy & Security -> Camera:
   Run /opt/frc-vision/vision_server --live once interactively and click "Allow"
   on the macOS Camera permission prompt (verify com.frc.vision.server is toggled ON).
   NOTE: Always sign deploys with the same codesign identity (--sign) so rebuilds
   preserve TCC Camera approval!
3. Install & load the LaunchAgent:
   cp /opt/frc-vision/com.frc.vision.plist ~/Library/LaunchAgents/com.frc.vision.plist
   launchctl bootout gui/\$(id -u)/com.frc.vision 2>/dev/null || true
   launchctl bootstrap gui/\$(id -u) ~/Library/LaunchAgents/com.frc.vision.plist
4. Verify live dashboard at http://${STATIC_IP}:5805/ (FMS allowed port 5805)
   and NT4 target 10.${HI}.${LO}.2:5810 (FMS allowed port 5810).
EOF
