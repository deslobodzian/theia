#!/usr/bin/env python3
"""Standalone macOS FRC network management CLI (Python 3.9+ stdlib only).

Zero external or repo-specific imports so this single file can run standalone
on any Mac or be dropped unmodified into other FRC repositories (e.g. talOS).
Streams itself over SSH stdin to manage remote Mac minis with zero remote setup.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import ipaddress
import json
import os
import platform
import re
import secrets
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple


# --- Named constants with explicit physical units ----------------------------

MIN_FRC_TEAM_NUMBER = 1
# 10.TE.AM.2 IPv4 octet limit: TE <= 255, AM <= 99.
MAX_FRC_TEAM_NUMBER = 25599
FRC_TEAM_OCTET_DIVISOR = 100
DEFAULT_FRC_COPROCESSOR_OCTET = 11
MIN_FRC_COPROCESSOR_OCTET = 3
MAX_FRC_COPROCESSOR_OCTET = 254
FRC_RADIO_OCTET = 1
FRC_ROBORIO_OCTET = 2
RESERVED_FRC_OCTETS = frozenset((0, FRC_RADIO_OCTET, FRC_ROBORIO_OCTET, 255))
DEFAULT_FRC_NETMASK = "255.255.255.0"

DEFAULT_ROLLBACK_TIMEOUT_S = 45
MIN_ROLLBACK_TIMEOUT_S = 10
MAX_ROLLBACK_TIMEOUT_S = 300
DEFAULT_APPLY_DELAY_S = 1.5
WATCHDOG_POLL_INTERVAL_S = 1.0
WATCHDOG_MIN_SLEEP_S = 0.05
CONFIRM_POLL_INTERVAL_S = 1.5
CONFIRM_SAFETY_MARGIN_S = 5.0
CONFIRM_MIN_DEADLINE_S = 5.0
CONFIRM_INITIAL_SETTLE_S = 0.5

SSH_CONNECT_TIMEOUT_S = 10
SSH_CONFIRM_TIMEOUT_S = 5
SSH_SERVER_ALIVE_INTERVAL_S = 5
SSH_SERVER_ALIVE_COUNT_MAX = 2
REMOTE_CMD_TIMEOUT_S = 30
LOCAL_CMD_TIMEOUT_S = 15

SCAN_PING_TIMEOUT_MS = 250
SCAN_PING_TIMEOUT_LINUX_S = 1
SCAN_PING_PROCESS_TIMEOUT_S = 2.0
SCAN_PORT_PROBE_TIMEOUT_S = 0.25
SCAN_MAX_WORKERS = 48
SCAN_HOST_MIN_OCTET = 1
SCAN_HOST_MAX_OCTET = 254

PORT_SSH = 22
PORT_VISION_HTTP = 5805
PORT_NT4 = 5810
PORT_VNC = 5900
FRC_SCAN_PORTS = (
    (PORT_SSH, "SSH"),
    (PORT_VISION_HTTP, "Theia"),
    (PORT_NT4, "NT4"),
    (PORT_VNC, "VNC"),
)

MAX_RFC1123_HOSTNAME_LEN = 63
MIN_IPV4_PREFIX_LEN = 1
MAX_IPV4_PREFIX_LEN = 31
MAX_IPV4_OCTET = 255
ASCII_PRINTABLE_MIN = 0x20
ASCII_DEL = 0x7F
TX_BASE_DIR = "/tmp"
TX_ID_BYTES = 8
TX_TOKEN_BYTES = 16
TX_FILE_MODE = 0o600
COMMIT_FILE_MODE = 0o644
MAX_COMMIT_FILE_BYTES = 256
S_IFMT_MASK = 0o170000
S_IFREG_MODE = 0o100000
SSH_TRANSPORT_ERROR_EXIT_CODE = 255
IPV4_LIMITED_BROADCAST = ipaddress.IPv4Address("255.255.255.255")
EXIT_CODE_USAGE_ERROR = 2
EXIT_CODE_SIGINT = 130

BREW_EXTRA_PATHS = ("/opt/homebrew/bin", "/usr/local/bin")
RFC1123_LABEL_RE = re.compile(r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$")
TX_ID_RE = re.compile(r"^[0-9a-f]{16}$")
NON_WIRED_PORT_TOKENS = (
    "wi-fi",
    "wifi",
    "airport",
    "bluetooth",
    "thunderbolt bridge",
    "iphone",
    "ipad",
    "usb modem",
    "vpn",
)
WIRED_ETH_TOKENS = (
    "ethernet",
    "lan",
    "10/100",
    "10g",
    "ax88",
    "realtek",
    "belkin",
    "asix",
)


# --- Output helpers ----------------------------------------------------------

def _use_color() -> bool:
    return sys.stdout.isatty() and os.environ.get("NO_COLOR") is None


def _style(text: str, code: str) -> str:
    if not _use_color():
        return text
    return f"\033[{code}m{text}\033[0m"


def _bold(text: str) -> str:
    return _style(text, "1")


def _green(text: str) -> str:
    return _style(text, "32")


def _yellow(text: str) -> str:
    return _style(text, "33")


def _red(text: str) -> str:
    return _style(text, "31")


def _say(msg: str) -> None:
    print(f"frc-net: {msg}", flush=True)


def _warn(msg: str) -> None:
    print(f"frc-net: {_yellow('warning')}: {msg}", file=sys.stderr, flush=True)


def _fail(msg: str) -> None:
    print(f"frc-net: {_red('error')}: {msg}", file=sys.stderr, flush=True)


def _format_cmd(argv: Sequence[str]) -> str:
    return " ".join(shlex.quote(a) for a in argv)


# --- Fail-closed validators & FRC IP math ------------------------------------

def validate_team_number(team: int) -> int:
    if isinstance(team, bool) or not isinstance(team, int):
        raise ValueError(f"team number must be an integer, got {team!r}")
    if team < MIN_FRC_TEAM_NUMBER or team > MAX_FRC_TEAM_NUMBER:
        raise ValueError(
            f"FRC team number must be in {MIN_FRC_TEAM_NUMBER}..{MAX_FRC_TEAM_NUMBER} "
            f"(10.TE.AM.x IPv4 limit), got {team}"
        )
    return team


def validate_coprocessor_octet(octet: int) -> int:
    if isinstance(octet, bool) or not isinstance(octet, int):
        raise ValueError(f"coprocessor octet must be an integer, got {octet!r}")
    if octet in RESERVED_FRC_OCTETS:
        raise ValueError(
            f"octet .{octet} is reserved on FRC subnets "
            "(.0 network, .1 robot radio, .2 roboRIO, .255 broadcast); "
            f"choose {MIN_FRC_COPROCESSOR_OCTET}..{MAX_FRC_COPROCESSOR_OCTET}"
        )
    if octet < MIN_FRC_COPROCESSOR_OCTET or octet > MAX_FRC_COPROCESSOR_OCTET:
        raise ValueError(
            f"coprocessor octet must be in "
            f"{MIN_FRC_COPROCESSOR_OCTET}..{MAX_FRC_COPROCESSOR_OCTET}, got {octet}"
        )
    return octet


def derive_frc_static_network(
    team: int,
    octet: int = DEFAULT_FRC_COPROCESSOR_OCTET,
) -> Dict[str, str]:
    valid_team = validate_team_number(team)
    valid_octet = validate_coprocessor_octet(octet)
    te = valid_team // FRC_TEAM_OCTET_DIVISOR
    am = valid_team % FRC_TEAM_OCTET_DIVISOR
    subnet = f"10.{te}.{am}"
    return {
        "team": str(valid_team),
        "subnet": subnet,
        "ip": f"{subnet}.{valid_octet}",
        "mask": DEFAULT_FRC_NETMASK,
        "router": f"{subnet}.{FRC_RADIO_OCTET}",
    }


def validate_ipv4(value: str, label: str = "IPv4 address") -> str:
    raw = (value or "").strip()
    if not raw:
        raise ValueError(f"{label} must not be empty")
    try:
        addr = ipaddress.IPv4Address(raw)
    except ValueError as exc:
        raise ValueError(f"invalid {label} {value!r}: {exc}") from exc
    if addr.is_unspecified or addr.is_multicast or addr == IPV4_LIMITED_BROADCAST:
        raise ValueError(f"invalid {label} {value!r}: unusable host address")
    return str(addr)


def validate_netmask(value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        raise ValueError("subnet mask must not be empty")
    try:
        addr = ipaddress.IPv4Address(raw)
        net = ipaddress.IPv4Network(f"0.0.0.0/{addr}", strict=False)
    except ValueError as exc:
        raise ValueError(f"invalid contiguous subnet mask {value!r}: {exc}") from exc
    if net.prefixlen < MIN_IPV4_PREFIX_LEN or net.prefixlen > MAX_IPV4_PREFIX_LEN:
        raise ValueError(
            f"subnet mask {raw!r} must have prefix length in /{MIN_IPV4_PREFIX_LEN}../{MAX_IPV4_PREFIX_LEN}"
        )
    return str(net.netmask)


def validate_hostname(value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        raise ValueError("hostname must not be empty")
    if len(raw) > MAX_RFC1123_HOSTNAME_LEN or not RFC1123_LABEL_RE.match(raw):
        raise ValueError(
            f"invalid RFC-1123 hostname {value!r} "
            f"(1..{MAX_RFC1123_HOSTNAME_LEN} ASCII letters, digits, or interior hyphens)"
        )
    return raw


def validate_interface_name(value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        raise ValueError("interface service name must not be empty")
    if raw.startswith("-"):
        raise ValueError(f"invalid interface service name {value!r}: must not start with '-'")
    if any(ord(ch) < ASCII_PRINTABLE_MIN or ord(ch) == ASCII_DEL for ch in raw):
        raise ValueError(f"invalid interface service name {value!r}: contains control characters")
    return raw


def validate_rollback_timeout_s(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"rollback timeout must be an integer, got {value!r}")
    if value < MIN_ROLLBACK_TIMEOUT_S or value > MAX_ROLLBACK_TIMEOUT_S:
        raise ValueError(
            f"--rollback-s must be in {MIN_ROLLBACK_TIMEOUT_S}..{MAX_ROLLBACK_TIMEOUT_S}, got {value}"
        )
    return value


def validate_subnet_prefix(value: str) -> str:
    raw = (value or "").strip()
    if raw.endswith(".0/24"):
        raw = raw[:-5]
    elif raw.endswith("/24"):
        parts_slash = raw[:-3].split(".")
        if len(parts_slash) == 4:
            raw = ".".join(parts_slash[:3])
    parts = raw.split(".")
    if len(parts) != 3:
        raise ValueError(f"subnet must be 'a.b.c' (e.g. 10.56.87), got {value!r}")
    octets: List[str] = []
    for part in parts:
        if not part.isdigit():
            raise ValueError(f"invalid subnet octet {part!r} in {value!r}")
        num = int(part)
        if num < 0 or num > MAX_IPV4_OCTET:
            raise ValueError(f"subnet octet out of range 0..{MAX_IPV4_OCTET} in {value!r}")
        octets.append(str(num))
    return ".".join(octets)


def validate_ssh_host(value: str) -> str:
    raw = (value or "").strip()
    if not raw:
        raise ValueError("SSH host must not be empty")
    if raw.startswith("-"):
        raise ValueError(f"invalid SSH host {value!r}: must not start with '-'")
    if any(ch.isspace() or ord(ch) < ASCII_PRINTABLE_MIN or ord(ch) == ASCII_DEL for ch in raw):
        raise ValueError(f"invalid SSH host {value!r}: contains whitespace or control chars")
    return raw


def validate_tx_id(value: str) -> str:
    if not TX_ID_RE.match(value or ""):
        raise ValueError(f"invalid transaction id {value!r}")
    return value


def split_user_host(target: str) -> Tuple[str, str]:
    if "@" in target:
        user, host = target.split("@", 1)
        return user, host
    return "", target


# --- Pure macOS command-output parsers ---------------------------------------

def parse_network_service_order(text: str) -> List[Dict[str, Any]]:
    """Parse `networksetup -listnetworkserviceorder` into structured services."""
    services: List[Dict[str, Any]] = []
    current: Optional[Dict[str, Any]] = None
    hdr_re = re.compile(r"^\((\*|\d+)\)\s+(.+)$")
    hw_re = re.compile(r"^\(Hardware Port:\s*(.+?),\s*Device:\s*([^)]+)\)$")

    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m_hdr = hdr_re.match(line)
        if m_hdr:
            current = {
                "service": m_hdr.group(2).strip(),
                "enabled": m_hdr.group(1) != "*",
                "hardware_port": "",
                "device": "",
            }
            services.append(current)
            continue
        m_hw = hw_re.match(line)
        if m_hw and current is not None:
            current["hardware_port"] = m_hw.group(1).strip()
            current["device"] = m_hw.group(2).strip()
    return services


def parse_network_service_info(text: str) -> Dict[str, str]:
    """Parse `networksetup -getinfo <service>` output."""
    info: Dict[str, str] = {
        "mode": "unknown",
        "ip": "",
        "mask": "",
        "router": "",
        "mac": "",
    }
    for raw_line in text.splitlines():
        line = raw_line.strip()
        lower = line.lower()
        if "dhcp configuration" in lower:
            info["mode"] = "dhcp"
        elif "manual configuration" in lower:
            info["mode"] = "manual"
        elif ":" in line:
            key, val = line.split(":", 1)
            k = key.strip().lower()
            v = val.strip()
            if v.lower() in ("", "none", "(null)"):
                v = ""
            if k == "ip address":
                info["ip"] = v
            elif k == "subnet mask":
                info["mask"] = v
            elif k == "router":
                info["router"] = v
            elif k in ("ethernet id", "ethernet address", "wi-fi id", "wi-fi address"):
                info["mac"] = v
    return info


def parse_dns_servers(text: str) -> List[str]:
    """Parse `networksetup -getdnsservers <service>` output."""
    servers: List[str] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or "aren't any dns servers" in line.lower():
            continue
        try:
            servers.append(str(ipaddress.ip_address(line)))
        except ValueError:
            continue
    return servers


def parse_ifconfig_link(text: str) -> Dict[str, str]:
    """Parse link status, media speed, active IPv4, and netmask from `ifconfig <dev>`."""
    out = {"status": "unknown", "media": "", "inet": "", "netmask": ""}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("status:"):
            out["status"] = line.split(":", 1)[1].strip()
        elif line.startswith("media:"):
            out["media"] = line.split(":", 1)[1].strip()
        elif line.startswith("inet "):
            parts = line.split()
            if len(parts) >= 2:
                out["inet"] = parts[1]
            if "netmask" in parts:
                idx = parts.index("netmask")
                if idx + 1 < len(parts):
                    raw_mask = parts[idx + 1]
                    try:
                        if raw_mask.startswith(("0x", "0X")):
                            out["netmask"] = str(ipaddress.IPv4Address(int(raw_mask, 16)))
                        else:
                            out["netmask"] = str(ipaddress.IPv4Address(raw_mask))
                    except ValueError:
                        pass
    return out


def parse_bluetooth_profiler(text: str) -> str:
    """Extract Bluetooth controller state ('On', 'Off', or 'Unknown')."""
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith("State:"):
            val = line.split(":", 1)[1].strip().lower()
            if "on" in val:
                return "On"
            if "off" in val:
                return "Off"
    return "Unknown"


def parse_arp_table(
    text: str,
    subnet_prefix: Optional[str] = None,
) -> Dict[str, Dict[str, str]]:
    """Parse `arp -a` entries into `{ip: {mac, hostname, interface}}`."""
    entries: Dict[str, Dict[str, str]] = {}
    line_re = re.compile(
        r"^(\S+)\s+\((\d+\.\d+\.\d+\.\d+)\)\s+at\s+(\S+)\s+on\s+(\S+)"
    )
    for raw_line in text.splitlines():
        m = line_re.match(raw_line.strip())
        if not m:
            continue
        host, ip, mac, iface = m.group(1), m.group(2), m.group(3), m.group(4)
        if mac.lower() in ("(incomplete)", "ff:ff:ff:ff:ff:ff"):
            continue
        if subnet_prefix and not ip.startswith(subnet_prefix + "."):
            continue
        entries[ip] = {
            "hostname": "" if host == "?" else host,
            "mac": mac.lower(),
            "interface": iface,
        }
    return entries


def is_non_wired_service(svc: Dict[str, Any]) -> bool:
    combined = f"{svc.get('service', '')} {svc.get('hardware_port', '')}".lower()
    return any(tok in combined for tok in NON_WIRED_PORT_TOKENS)


def is_wired_ethernet_service(svc: Dict[str, Any]) -> bool:
    if is_non_wired_service(svc):
        return False
    combined = f"{svc.get('service', '')} {svc.get('hardware_port', '')}".lower()
    return any(tok in combined for tok in WIRED_ETH_TOKENS)


def detect_primary_ethernet_service(
    services: Sequence[Dict[str, Any]],
    requested: str = "",
) -> Dict[str, Any]:
    """Select the wired Ethernet network service, failing closed on Wi-Fi or ambiguity."""
    if requested:
        req = validate_interface_name(requested)
        match: Optional[Dict[str, Any]] = None
        for svc in services:
            if svc.get("service") == req:
                match = svc
                break
        if match is None:
            for svc in services:
                if str(svc.get("service", "")).lower() == req.lower():
                    match = svc
                    break
        if match is None:
            avail = ", ".join(str(s.get("service", "")) for s in services) or "none"
            raise ValueError(f"macOS network service {req!r} not found (available: {avail})")
        if is_non_wired_service(match):
            raise ValueError(
                f"refusing non-Ethernet service {match['service']!r} "
                f"(Hardware Port: {match.get('hardware_port') or 'unknown'}) for wired FRC configuration"
            )
        return match

    enabled_wired = [s for s in services if s.get("enabled") and is_wired_ethernet_service(s)]
    if len(enabled_wired) == 1:
        return enabled_wired[0]
    if len(enabled_wired) > 1:
        names = ", ".join(f"{s['service']!r} ({s.get('device') or '?'})" for s in enabled_wired)
        raise ValueError(
            f"multiple wired Ethernet services found ({names}); pass --interface <name> explicitly"
        )
    avail = ", ".join(str(s.get("service", "")) for s in services) or "none"
    raise ValueError(f"no enabled wired Ethernet service found (available: {avail})")


def find_wifi_service(services: Sequence[Dict[str, Any]]) -> Optional[Dict[str, Any]]:
    for svc in services:
        combined = f"{svc.get('service', '')} {svc.get('hardware_port', '')}".lower()
        if "wi-fi" in combined or "airport" in combined:
            return svc
    return None


# --- Subprocess helpers ------------------------------------------------------

def _env_with_brew_path() -> Dict[str, str]:
    env = dict(os.environ)
    cur = env.get("PATH", "")
    parts = [p for p in cur.split(":") if p]
    for extra in BREW_EXTRA_PATHS:
        if extra not in parts:
            parts.insert(0, extra)
    env["PATH"] = ":".join(parts)
    return env


def run_cmd(
    argv: Sequence[str],
    *,
    timeout_s: Optional[float] = LOCAL_CMD_TIMEOUT_S,
    input_bytes: Optional[bytes] = None,
    env: Optional[Dict[str, str]] = None,
) -> subprocess.CompletedProcess:
    return subprocess.run(
        list(argv),
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        timeout=timeout_s,
        env=env,
        check=False,
    )


def _decode(data: Optional[bytes]) -> str:
    if not data:
        return ""
    return data.decode("utf-8", errors="replace")


def _require_macos(action: str) -> None:
    if os.environ.get("FRC_NET_ALLOW_NON_MACOS") == "1":
        return
    if platform.system() != "Darwin":
        raise RuntimeError(f"{action} requires macOS (Darwin), running on {platform.system()}")


# --- Local macOS probes & mutators -------------------------------------------

def _scutil_get(key: str) -> str:
    p = run_cmd(["scutil", "--get", key])
    if p.returncode != 0:
        return ""
    return _decode(p.stdout).strip()


def _probe_screen_sharing_status() -> str:
    p = run_cmd(["launchctl", "print", "system/com.apple.screensharing"])
    if p.returncode == 0:
        out = _decode(p.stdout)
        if "state = running" in out:
            return "running"
        return "enabled"
    return "off"


def _probe_ssh_status() -> str:
    p = run_cmd(["launchctl", "print", "system/com.openssh.sshd"])
    if p.returncode == 0:
        return "enabled"
    return "off"


def _probe_bluetooth_state() -> Tuple[str, str]:
    env = _env_with_brew_path()
    blueutil = shutil.which("blueutil", path=env["PATH"])
    if blueutil:
        p = run_cmd([blueutil, "--power"], env=env)
        if p.returncode == 0:
            val = _decode(p.stdout).strip()
            if val == "0":
                return "Off", "blueutil"
            if val == "1":
                return "On", "blueutil"
    sp = run_cmd(["system_profiler", "SPBluetoothDataType"], timeout_s=LOCAL_CMD_TIMEOUT_S)
    return parse_bluetooth_profiler(_decode(sp.stdout)), "system_profiler"


def _probe_wifi_state(wifi_svc: Optional[Dict[str, Any]]) -> Dict[str, str]:
    if not wifi_svc or not wifi_svc.get("device"):
        return {"device": "", "service": "", "power": "Unavailable"}
    dev = str(wifi_svc["device"])
    p = run_cmd(["networksetup", "-getairportpower", dev])
    out = (_decode(p.stdout) + " " + _decode(p.stderr)).strip()
    power = "Unknown"
    if ": Off" in out:
        power = "Off"
    elif ": On" in out:
        power = "On"
    return {"device": dev, "service": str(wifi_svc.get("service", "")), "power": power}


def _wifi_ssh_is_active(wifi_dev: str) -> bool:
    ssh_conn = os.environ.get("SSH_CONNECTION", "").strip()
    parts = ssh_conn.split()
    if len(parts) < 3 or not wifi_dev:
        return False
    dst_ip = parts[2]
    p = run_cmd(["ipconfig", "getifaddr", wifi_dev])
    wifi_ip = _decode(p.stdout).strip()
    return bool(wifi_ip and wifi_ip == dst_ip)


def collect_local_status(interface_filter: str = "") -> Dict[str, Any]:
    _require_macos("local network status")
    order_res = run_cmd(["networksetup", "-listnetworkserviceorder"])
    if order_res.returncode != 0:
        raise RuntimeError(f"networksetup -listnetworkserviceorder failed: {_decode(order_res.stderr).strip()}")
    services = parse_network_service_order(_decode(order_res.stdout))

    enriched: List[Dict[str, Any]] = []
    for svc in services:
        item = dict(svc)
        info_res = run_cmd(["networksetup", "-getinfo", str(svc["service"])])
        item["info"] = parse_network_service_info(_decode(info_res.stdout))
        dns_res = run_cmd(["networksetup", "-getdnsservers", str(svc["service"])])
        item["dns"] = parse_dns_servers(_decode(dns_res.stdout))
        dev = str(svc.get("device") or "")
        if dev:
            if_res = run_cmd(["ifconfig", dev])
            item["link"] = parse_ifconfig_link(_decode(if_res.stdout))
        else:
            item["link"] = {"status": "unknown", "media": "", "inet": "", "netmask": ""}
        enriched.append(item)

    primary_eth: Optional[Dict[str, Any]] = None
    primary_eth_error = ""
    try:
        primary_eth = detect_primary_ethernet_service(enriched, requested=interface_filter)
    except ValueError as exc:
        primary_eth_error = str(exc)

    wifi_svc = find_wifi_service(enriched)
    wifi_state = _probe_wifi_state(wifi_svc)
    bt_state, bt_source = _probe_bluetooth_state()

    warnings: List[str] = []
    if wifi_state["power"] == "On":
        warnings.append(f"Wi-Fi ({wifi_state['device']}) is ON (turn OFF for FRC competition radio compliance)")
    if bt_state != "Off":
        warnings.append(f"Bluetooth is {bt_state} (turn OFF for FRC competition radio compliance)")

    local_hn = _scutil_get("LocalHostName")
    host_hn = _scutil_get("HostName")
    comp_hn = _scutil_get("ComputerName")
    kernel_hn = socket.gethostname()
    if local_hn and kernel_hn and kernel_hn.lower() not in (local_hn.lower(), f"{local_hn.lower()}.local"):
        warnings.append(
            f"kernel hostname ({kernel_hn}) differs from Bonjour LocalHostName ({local_hn}.local)"
        )

    return {
        "ok": True,
        "platform": platform.system(),
        "arch": platform.machine(),
        "hostnames": {
            "gethostname": kernel_hn,
            "local_hostname": local_hn,
            "bonjour": f"{local_hn}.local" if local_hn else "",
            "hostname": host_hn,
            "computer_name": comp_hn,
        },
        "primary_ethernet": primary_eth,
        "primary_ethernet_error": primary_eth_error,
        "services": enriched,
        "radios": {
            "wifi": wifi_state,
            "bluetooth": {"power": bt_state, "source": bt_source},
        },
        "remote_access": {
            "ssh": _probe_ssh_status(),
            "screen_sharing": _probe_screen_sharing_status(),
        },
        "warnings": warnings,
    }


def _snapshot_service_and_hostnames(service_name: str) -> Dict[str, Any]:
    info_res = run_cmd(["networksetup", "-getinfo", service_name])
    if info_res.returncode != 0:
        raise RuntimeError(f"failed to snapshot {service_name!r}: {_decode(info_res.stderr).strip()}")
    info = parse_network_service_info(_decode(info_res.stdout))
    dns_res = run_cmd(["networksetup", "-getdnsservers", service_name])
    dns = parse_dns_servers(_decode(dns_res.stdout))
    return {
        "service": service_name,
        "info": info,
        "dns": dns,
        "hostnames": {
            "LocalHostName": _scutil_get("LocalHostName"),
            "HostName": _scutil_get("HostName"),
            "ComputerName": _scutil_get("ComputerName"),
        },
    }


def build_static_commands(
    service: str,
    ip: str,
    mask: str,
    router: str = "",
    dns: Optional[Sequence[str]] = None,
    hostname: str = "",
) -> List[List[str]]:
    cmds: List[List[str]] = []
    if router:
        cmds.append(["networksetup", "-setmanual", service, ip, mask, router])
    else:
        cmds.append(["networksetup", "-setmanual", service, ip, mask])
    if dns is not None:
        if dns:
            cmds.append(["networksetup", "-setdnsservers", service] + list(dns))
        else:
            cmds.append(["networksetup", "-setdnsservers", service, "Empty"])
    if hostname:
        cmds.extend(build_hostname_commands(hostname))
    return cmds


def build_dhcp_commands(service: str) -> List[List[str]]:
    return [
        ["networksetup", "-setdhcp", service],
        ["networksetup", "-setdnsservers", service, "Empty"],
    ]


def build_hostname_commands(hostname: str) -> List[List[str]]:
    valid = validate_hostname(hostname)
    return [
        ["scutil", "--set", "LocalHostName", valid],
        ["scutil", "--set", "HostName", valid],
        ["scutil", "--set", "ComputerName", valid],
    ]


def _restore_snapshot(snap: Dict[str, Any]) -> List[str]:
    errors: List[str] = []
    service = str(snap.get("service") or "")
    info = snap.get("info") or {}
    dns = snap.get("dns") or []
    if service:
        mode = info.get("mode")
        if mode == "manual" and info.get("ip") and info.get("mask"):
            cmds = build_static_commands(
                service,
                str(info["ip"]),
                str(info["mask"]),
                router=str(info.get("router") or ""),
                dns=list(dns),
            )
        else:
            cmds = build_dhcp_commands(service)
        for cmd in cmds:
            p = run_cmd(cmd)
            if p.returncode != 0:
                errors.append(f"{_format_cmd(cmd)}: {_decode(p.stderr).strip()}")

    hostnames = snap.get("hostnames") or {}
    for key in ("LocalHostName", "HostName", "ComputerName"):
        if key not in hostnames:
            continue
        val = str(hostnames.get(key) or "")
        if val:
            p = run_cmd(["scutil", "--set", key, val])
            if p.returncode != 0:
                errors.append(f"scutil --set {key} {val}: {_decode(p.stderr).strip()}")
        elif key == "HostName":
            # HostName is unset by default on macOS; clear it on rollback so a
            # newly set HostName does not stick around after reverting.
            p = run_cmd(["scutil", "--set", "HostName", ""])
            if p.returncode != 0:
                errors.append(f"scutil --set HostName '': {_decode(p.stderr).strip()}")
    return errors


def _apply_commands_locally(cmds: Sequence[Sequence[str]]) -> None:
    for cmd in cmds:
        p = run_cmd(cmd)
        if p.returncode != 0:
            raise RuntimeError(
                f"command failed ({_format_cmd(cmd)}): "
                f"{(_decode(p.stderr) or _decode(p.stdout)).strip()}"
            )


# --- Transactional rollback files & worker (runs on target Mac mini) ---------

def _tx_base_dir() -> str:
    return os.environ.get("FRC_NET_TX_DIR") or TX_BASE_DIR


def _tx_paths(tx_id: str) -> Dict[str, str]:
    valid = validate_tx_id(tx_id)
    base = _tx_base_dir()
    return {
        "spec": os.path.join(base, f"frc_net_tx_{valid}.spec.json"),
        "commit": os.path.join(base, f"frc_net_tx_{valid}.commit"),
        "script": os.path.join(base, f"frc_net_tx_{valid}.py"),
    }


def _write_private_json(path: str, data: Dict[str, Any]) -> None:
    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags, TX_FILE_MODE)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, sort_keys=True)
            f.flush()
            os.fsync(f.fileno())
    except Exception:
        try:
            os.unlink(path)
        except OSError:
            pass
        raise


def _check_commit_file(commit_path: str, expected_token: str) -> bool:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    try:
        fd = os.open(commit_path, flags)
    except OSError:
        return False
    try:
        st = os.fstat(fd)
        if (st.st_mode & S_IFMT_MASK) != S_IFREG_MODE:
            return False
        if st.st_size > MAX_COMMIT_FILE_BYTES:
            return False
        with os.fdopen(fd, "r", encoding="utf-8") as f:
            fd = -1
            content = f.read(MAX_COMMIT_FILE_BYTES + 1).strip()
        return secrets.compare_digest(content, expected_token)
    except OSError:
        return False
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass


def _cleanup_tx_files(paths: Dict[str, str], *, keep_script: bool = False) -> None:
    for key, p in paths.items():
        if keep_script and key == "script":
            continue
        try:
            if os.path.lexists(p):
                os.unlink(p)
        except OSError:
            pass


def run_internal_tx_worker(tx_id: str) -> int:
    """Detached root worker: wait apply_delay, apply network commands, auto-revert unless committed."""
    signal.signal(signal.SIGHUP, signal.SIG_IGN)
    paths = _tx_paths(tx_id)
    try:
        with open(paths["spec"], encoding="utf-8") as f:
            spec = json.load(f)
    except Exception:
        _cleanup_tx_files(paths)
        return 1

    apply_delay_s = float(spec.get("apply_delay_s", DEFAULT_APPLY_DELAY_S))
    rollback_s = float(spec.get("rollback_s", DEFAULT_ROLLBACK_TIMEOUT_S))
    tx_token = str(spec.get("tx_token") or "")
    commands = spec.get("commands") or []
    snapshot = spec.get("snapshot") or {}

    try:
        if apply_delay_s > 0:
            time.sleep(apply_delay_s)

        apply_failed = False
        for cmd in commands:
            p = run_cmd(cmd)
            if p.returncode != 0:
                apply_failed = True
                break

        if apply_failed:
            _restore_snapshot(snapshot)
            return 1

        deadline = time.monotonic() + rollback_s
        while time.monotonic() < deadline:
            if _check_commit_file(paths["commit"], tx_token):
                return 0
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(min(WATCHDOG_POLL_INTERVAL_S, remaining))

        if _check_commit_file(paths["commit"], tx_token):
            return 0

        _restore_snapshot(snapshot)
        return 0
    finally:
        _cleanup_tx_files(paths)


def write_tx_commit_token(tx_id: str, tx_token: str) -> None:
    paths = _tx_paths(tx_id)
    commit_path = paths["commit"]
    if os.path.islink(commit_path):
        raise RuntimeError(f"refusing symlink commit path {commit_path}")
    parent = os.path.dirname(commit_path)
    fd, tmp_path = tempfile.mkstemp(prefix=f".frc_net_commit_{tx_id}_", dir=parent)
    try:
        os.fchmod(fd, COMMIT_FILE_MODE)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(tx_token + "\n")
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, commit_path)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise


def start_local_transaction(
    *,
    service: str,
    commands: List[List[str]],
    rollback_s: int,
    tx_id: str,
    tx_token: str,
    script_path: str,
) -> Dict[str, Any]:
    _require_macos("network transaction")
    snapshot = _snapshot_service_and_hostnames(service)
    apply_delay_s = float(
        os.environ.get("FRC_NET_TEST_APPLY_DELAY_S", str(DEFAULT_APPLY_DELAY_S))
    )
    paths = _tx_paths(tx_id)
    spec = {
        "tx_id": tx_id,
        "tx_token": tx_token,
        "rollback_s": validate_rollback_timeout_s(rollback_s),
        "apply_delay_s": apply_delay_s,
        "snapshot": snapshot,
        "commands": commands,
    }
    _write_private_json(paths["spec"], spec)

    worker_script = script_path
    if not worker_script or not os.path.isfile(worker_script):
        raise RuntimeError("staged script path required to spawn rollback watchdog")

    subprocess.Popen(
        [sys.executable, worker_script, "--internal-tx-worker", tx_id],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
        close_fds=True,
    )
    return {
        "ok": True,
        "tx_id": tx_id,
        "service": service,
        "rollback_s": rollback_s,
        "snapshot": snapshot,
        "commands": commands,
    }


# --- Remote SSH streaming runner (zero remote installation) ------------------

def _self_source_bytes() -> bytes:
    path = os.path.realpath(__file__)
    with open(path, "rb") as f:
        return f.read()


def _ssh_base_opts(
    *,
    connect_timeout_s: int = SSH_CONNECT_TIMEOUT_S,
    host_key_alias: str = "",
    batch_mode: bool = False,
    port: Optional[int] = None,
    identity_files: Optional[Sequence[str]] = None,
    identities_only: bool = False,
) -> List[str]:
    opts = [
        "-o", f"ConnectTimeout={connect_timeout_s}",
        "-o", f"ServerAliveInterval={SSH_SERVER_ALIVE_INTERVAL_S}",
        "-o", f"ServerAliveCountMax={SSH_SERVER_ALIVE_COUNT_MAX}",
    ]
    if batch_mode:
        opts.extend(["-o", "BatchMode=yes"])
    if host_key_alias:
        opts.extend(["-o", f"HostKeyAlias={host_key_alias}"])
    if port is not None and port != PORT_SSH:
        opts.extend(["-p", str(port)])
    if identities_only:
        opts.extend(["-o", "IdentitiesOnly=yes"])
    if identity_files:
        for id_file in identity_files:
            if id_file:
                opts.extend(["-i", id_file])
    return opts


def _resolve_ssh_alias_info(target: str) -> Dict[str, Any]:
    """Resolve effective SSH user, canonical hostname, HostKeyAlias, port, and identity keys via `ssh -G`."""
    user, bare = split_user_host(target)
    info: Dict[str, Any] = {
        "user": user,
        "hostname": bare,
        "host_key_alias": bare,
        "port": None,
        "identity_files": [],
        "identities_only": False,
    }
    p = run_cmd(["ssh", "-G", "--", target], timeout_s=SSH_CONNECT_TIMEOUT_S)
    if p.returncode != 0:
        return info
    explicit_alias = ""
    seen_identities: Set[str] = set()
    for raw in _decode(p.stdout).splitlines():
        parts = raw.strip().split(None, 1)
        if len(parts) != 2:
            continue
        k, v = parts[0].lower(), parts[1].strip()
        if k == "user" and not info["user"]:
            info["user"] = v
        elif k == "hostname":
            info["hostname"] = v
        elif k == "hostkeyalias" and v.lower() != "none":
            explicit_alias = v
        elif k == "port":
            try:
                parsed_port = int(v)
                if parsed_port != PORT_SSH and parsed_port > 0:
                    info["port"] = parsed_port
            except ValueError:
                pass
        elif k == "identityfile" and v and v.lower() != "none":
            expanded = os.path.expanduser(v)
            if expanded not in seen_identities:
                seen_identities.add(expanded)
                info["identity_files"].append(expanded)
        elif k == "identitiesonly":
            info["identities_only"] = (v.lower() == "yes")
    info["host_key_alias"] = explicit_alias or info["hostname"] or bare
    return info


_REMOTE_STAGE_SCRIPT_PY = (
    "import os, sys\n"
    "base, tid, make_res = sys.argv[1], sys.argv[2], sys.argv[3] == '1'\n"
    "path = os.path.join(base, f'frc_net_tx_{tid}.py')\n"
    "data = sys.stdin.buffer.read()\n"
    "flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, 'O_NOFOLLOW', 0)\n"
    "fd = os.open(path, flags, 0o700)\n"
    "with os.fdopen(fd, 'wb') as f:\n"
    "    f.write(data)\n"
    "    f.flush()\n"
    "    os.fsync(f.fileno())\n"
    "rpath = ''\n"
    "if make_res:\n"
    "    rpath = os.path.join(base, f'frc_net_res_{tid}.json')\n"
    "    rfd = os.open(rpath, flags, 0o600)\n"
    "    os.close(rfd)\n"
    "print(path)\n"
    "print(rpath)\n"
)

_REMOTE_READ_RESULT_PY = (
    "import os, sys\n"
    "p = sys.argv[1]\n"
    "with open(p, encoding='utf-8') as f:\n"
    "    data = f.read()\n"
    "os.unlink(p)\n"
    "print(data)\n"
)

_REMOTE_CLEANUP_PATHS_PY = (
    "import os, sys\n"
    "for p in sys.argv[1:]:\n"
    "    try:\n"
    "        if os.path.lexists(p):\n"
    "            os.unlink(p)\n"
    "    except OSError:\n"
    "        pass\n"
)


def _parse_json_stdout(stdout: str, target: str) -> Dict[str, Any]:
    """Parse a JSON object from remote stdout, tolerating multi-line JSON and leading banners."""
    text = (stdout or "").strip()
    if not text:
        raise RuntimeError(f"remote command on {target} returned empty output")
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    search_idx = 0
    while True:
        pos = text.find("{", search_idx)
        if pos < 0:
            break
        try:
            obj, end_idx = decoder.raw_decode(text, pos)
            if isinstance(obj, dict) and not text[end_idx:].strip():
                return obj
        except json.JSONDecodeError:
            pass
        search_idx = pos + 1
    raise RuntimeError(f"invalid JSON from {target}: {text[:200]}")


def _best_effort_cleanup_remote_paths(
    target: str,
    paths: Sequence[str],
    *,
    host_key_alias: str = "",
) -> None:
    clean_paths = [p for p in paths if p]
    if not clean_paths:
        return
    try:
        remote_cmd = _format_cmd(["/usr/bin/python3", "-c", _REMOTE_CLEANUP_PATHS_PY] + clean_paths)
        run_cmd(
            ["ssh"] + _ssh_base_opts(host_key_alias=host_key_alias) + ["--", target, remote_cmd],
            timeout_s=SSH_CONNECT_TIMEOUT_S,
        )
    except Exception:
        pass


def run_remote_readonly_json(
    target: str,
    remote_args: Sequence[str],
    *,
    host_key_alias: str = "",
    port: Optional[int] = None,
    identity_files: Optional[Sequence[str]] = None,
    identities_only: bool = False,
    timeout_s: int = REMOTE_CMD_TIMEOUT_S,
) -> Dict[str, Any]:
    """Stream frc_net.py over SSH stdin for non-sudo execution returning JSON."""
    remote_cmd = _format_cmd(["/usr/bin/python3", "-"] + list(remote_args))
    argv = (
        ["ssh"]
        + _ssh_base_opts(
            connect_timeout_s=min(SSH_CONNECT_TIMEOUT_S, timeout_s),
            host_key_alias=host_key_alias,
            port=port,
            identity_files=identity_files,
            identities_only=identities_only,
        )
        + ["--", target, remote_cmd]
    )
    res = run_cmd(argv, timeout_s=timeout_s, input_bytes=_self_source_bytes())
    stdout = _decode(res.stdout).strip()
    stderr = _decode(res.stderr).strip()
    if res.returncode != 0:
        raise RuntimeError(f"remote command on {target} failed (exit {res.returncode}): {stderr or stdout}")
    return _parse_json_stdout(stdout, target)


def _stage_script_on_remote(
    target: str,
    tx_id: str,
    *,
    create_result_file: bool = False,
    host_key_alias: str = "",
) -> Tuple[str, str]:
    """Copy frc_net.py atomically onto remote /tmp/frc_net_tx_<tx_id>.py via stdin."""
    remote_cmd = _format_cmd([
        "/usr/bin/python3", "-c", _REMOTE_STAGE_SCRIPT_PY,
        TX_BASE_DIR, tx_id, "1" if create_result_file else "0",
    ])
    argv = (
        ["ssh"]
        + _ssh_base_opts(host_key_alias=host_key_alias)
        + ["--", target, remote_cmd]
    )
    res = run_cmd(argv, timeout_s=REMOTE_CMD_TIMEOUT_S, input_bytes=_self_source_bytes())
    if res.returncode != 0:
        raise RuntimeError(
            f"failed to stage frc_net.py on {target}: {_decode(res.stderr).strip() or _decode(res.stdout).strip()}"
        )
    lines = _decode(res.stdout).splitlines()
    if not lines:
        raise RuntimeError(f"failed to stage frc_net.py on {target}: empty response")
    expected_script = os.path.join(TX_BASE_DIR, f"frc_net_tx_{tx_id}.py")
    expected_res = os.path.join(TX_BASE_DIR, f"frc_net_res_{tx_id}.json") if create_result_file else ""
    staged_path = lines[-2].strip() if len(lines) >= 2 else lines[-1].strip()
    res_path = lines[-1].strip() if len(lines) >= 2 else ""
    if staged_path != expected_script or res_path != expected_res:
        raise RuntimeError(
            f"unexpected remote staging output on {target}: "
            f"got ({staged_path!r}, {res_path!r})"
        )
    return staged_path, res_path


def _remote_sudo_needs_tty(target: str, *, host_key_alias: str = "") -> bool:
    probe = run_cmd(
        ["ssh"] + _ssh_base_opts(host_key_alias=host_key_alias) + ["--", target, "sudo -n true"],
        timeout_s=SSH_CONNECT_TIMEOUT_S,
    )
    if probe.returncode == SSH_TRANSPORT_ERROR_EXIT_CODE:
        detail = (_decode(probe.stderr) or _decode(probe.stdout)).strip()
        raise RuntimeError(
            f"SSH connection to {target} failed"
            + (f": {detail}" if detail else f" (exit {probe.returncode})")
        )
    return probe.returncode != 0


def run_remote_sudo_json(
    target: str,
    remote_args: Sequence[str],
    *,
    tx_id: str = "",
    keep_staged_script: bool = False,
    host_key_alias: str = "",
) -> Dict[str, Any]:
    """Execute frc_net.py with sudo on target, supporting both passwordless and TTY sudo."""
    eff_tx = tx_id or secrets.token_hex(TX_ID_BYTES)
    needs_tty = _remote_sudo_needs_tty(target, host_key_alias=host_key_alias)
    if needs_tty and not sys.stdin.isatty():
        raise RuntimeError(
            f"sudo on {target} requires a password, but stdin is not a TTY; "
            "run interactively in a terminal"
        )
    # Skip creating/reading a separate result file over a 2nd old-IP SSH hop for
    # rollback transactions (keep_staged_script=True), avoiding any race against apply_delay_s.
    create_result_file = needs_tty and not keep_staged_script
    staged_path, res_path = _stage_script_on_remote(
        target, eff_tx, create_result_file=create_result_file, host_key_alias=host_key_alias
    )

    extra_flags: List[str] = []
    if not keep_staged_script:
        extra_flags.append("--internal-cleanup-self")

    if not needs_tty:
        remote_cmd = _format_cmd(
            ["sudo", "-n", "/usr/bin/python3", staged_path]
            + extra_flags
            + list(remote_args)
        )
        argv = ["ssh"] + _ssh_base_opts(host_key_alias=host_key_alias) + ["--", target, remote_cmd]
        res = run_cmd(argv, timeout_s=REMOTE_CMD_TIMEOUT_S)
        stdout = _decode(res.stdout).strip()
        stderr = _decode(res.stderr).strip()
        if res.returncode != 0:
            _best_effort_cleanup_remote_paths(target, [staged_path], host_key_alias=host_key_alias)
            raise RuntimeError(f"remote sudo command on {target} failed: {stderr or stdout}")
        return _parse_json_stdout(stdout, target)

    # Interactive sudo requires a TTY.
    sudo_argv = ["sudo", "/usr/bin/python3", staged_path]
    if res_path:
        sudo_argv.extend(["--internal-result-file", res_path])
    sudo_argv.extend(extra_flags)
    sudo_argv.extend(remote_args)
    argv_tty = (
        ["ssh", "-t"]
        + _ssh_base_opts(host_key_alias=host_key_alias)
        + ["--", target, _format_cmd(sudo_argv)]
    )
    proc = subprocess.run(argv_tty, check=False)
    if proc.returncode != 0:
        _best_effort_cleanup_remote_paths(
            target, [staged_path, res_path], host_key_alias=host_key_alias
        )
        raise RuntimeError(f"remote sudo command on {target} exited with status {proc.returncode}")

    if not res_path:
        return {"ok": True, "tx_id": eff_tx}

    read_remote_cmd = _format_cmd(["/usr/bin/python3", "-c", _REMOTE_READ_RESULT_PY, res_path])
    read_res = run_cmd(
        ["ssh"] + _ssh_base_opts(host_key_alias=host_key_alias)
        + ["--", target, read_remote_cmd],
        timeout_s=SSH_CONNECT_TIMEOUT_S,
    )
    if read_res.returncode != 0:
        _best_effort_cleanup_remote_paths(target, [res_path], host_key_alias=host_key_alias)
        raise RuntimeError(f"failed to read remote result on {target}: {_decode(read_res.stderr).strip()}")
    return _parse_json_stdout(_decode(read_res.stdout), target)


def confirm_remote_transaction(
    confirm_target: str,
    tx_id: str,
    tx_token: str,
    *,
    rollback_s: int,
    host_key_alias: str,
    port: Optional[int] = None,
    identity_files: Optional[Sequence[str]] = None,
    identities_only: bool = False,
    verify_ip: str = "",
    interface_name: str = "",
) -> Tuple[bool, str]:
    """Reconnect to the new host address and write the commit token before rollback fires."""
    deadline_s = max(CONFIRM_MIN_DEADLINE_S, float(rollback_s) - CONFIRM_SAFETY_MARGIN_S)
    deadline = time.monotonic() + deadline_s
    last_err = "no response before rollback deadline"

    # Give the detached worker a moment to apply the network switch.
    initial_wait_s = float(
        os.environ.get("FRC_NET_TEST_APPLY_DELAY_S", str(DEFAULT_APPLY_DELAY_S))
    )
    if initial_wait_s > 0:
        time.sleep(initial_wait_s + CONFIRM_INITIAL_SETTLE_S)

    while time.monotonic() < deadline:
        try:
            rem_args = ["--internal-confirm-tx", tx_id, "--tx-token", tx_token]
            if interface_name:
                rem_args.extend(["--interface", interface_name])
            res = run_remote_readonly_json(
                confirm_target,
                rem_args,
                host_key_alias=host_key_alias,
                port=port,
                identity_files=identity_files,
                identities_only=identities_only,
                timeout_s=SSH_CONFIRM_TIMEOUT_S,
            )
            if res.get("ok") and res.get("confirmed"):
                actual_ip = str(res.get("actual_ip") or "")
                if verify_ip and actual_ip and actual_ip != verify_ip:
                    last_err = f"reconnected, but IP is {actual_ip!r} (expected {verify_ip!r})"
                else:
                    return True, actual_ip or confirm_target
            else:
                last_err = str(res.get("error") or res)
        except Exception as exc:
            last_err = str(exc)
        remaining = deadline - time.monotonic()
        if remaining > 0:
            time.sleep(min(CONFIRM_POLL_INTERVAL_S, max(WATCHDOG_MIN_SLEEP_S, remaining)))
    return False, last_err


# --- Local FRC Subnet Scanner ------------------------------------------------

def _ping_host(ip: str) -> bool:
    if platform.system() == "Darwin":
        argv = ["ping", "-c", "1", "-W", str(SCAN_PING_TIMEOUT_MS), ip]
    else:
        argv = ["ping", "-c", "1", "-W", str(SCAN_PING_TIMEOUT_LINUX_S), ip]
    try:
        p = run_cmd(argv, timeout_s=SCAN_PING_PROCESS_TIMEOUT_S)
        return p.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _probe_tcp_port(ip: str, port: int, timeout_s: float = SCAN_PORT_PROBE_TIMEOUT_S) -> bool:
    try:
        with socket.create_connection((ip, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def classify_frc_host(ip: str, open_ports: Sequence[int]) -> str:
    last_octet = int(ip.rsplit(".", 1)[-1])
    port_set = set(open_ports)
    if last_octet == FRC_RADIO_OCTET:
        return "Robot Radio (.1)"
    if last_octet == FRC_ROBORIO_OCTET:
        return "roboRIO (.2)"
    if PORT_VISION_HTTP in port_set:
        return "Theia Vision Coprocessor"
    if PORT_NT4 in port_set:
        return "NT4 Server / Simulator"
    if PORT_SSH in port_set or PORT_VNC in port_set:
        return "Coprocessor / Host"
    return "Network Device"


def scan_frc_subnet(
    subnet_prefix: str,
    *,
    ping_fn: Callable[[str], bool] = _ping_host,
    port_probe_fn: Callable[[str, int], bool] = _probe_tcp_port,
    arp_fn: Optional[Callable[[], str]] = None,
) -> Dict[str, Any]:
    prefix = validate_subnet_prefix(subnet_prefix)
    ips = [f"{prefix}.{octet}" for octet in range(SCAN_HOST_MIN_OCTET, SCAN_HOST_MAX_OCTET + 1)]

    alive: Set[str] = set()
    with ThreadPoolExecutor(max_workers=SCAN_MAX_WORKERS) as pool:
        futs = {pool.submit(ping_fn, ip): ip for ip in ips}
        for fut in as_completed(futs):
            ip = futs[fut]
            try:
                if fut.result():
                    alive.add(ip)
            except Exception:
                pass

    arp_text = ""
    if arp_fn is not None:
        arp_text = arp_fn()
    else:
        arp_res = run_cmd(["arp", "-a"], timeout_s=LOCAL_CMD_TIMEOUT_S)
        if arp_res.returncode == 0:
            arp_text = _decode(arp_res.stdout)
    arp_map = parse_arp_table(arp_text, subnet_prefix=prefix)
    candidate_ips = sorted(
        alive | set(arp_map.keys()),
        key=lambda x: int(x.rsplit(".", 1)[-1]),
    )

    open_ports_by_ip: Dict[str, List[int]] = {ip: [] for ip in candidate_ips}
    if candidate_ips:
        with ThreadPoolExecutor(max_workers=min(SCAN_MAX_WORKERS, len(candidate_ips) * len(FRC_SCAN_PORTS))) as pool:
            pfuts = {
                pool.submit(port_probe_fn, ip, port): (ip, port)
                for ip in candidate_ips
                for port, _ in FRC_SCAN_PORTS
            }
            for fut in as_completed(pfuts):
                ip, port = pfuts[fut]
                try:
                    if fut.result():
                        open_ports_by_ip[ip].append(port)
                except Exception:
                    pass

    hosts: List[Dict[str, Any]] = []
    for ip in candidate_ips:
        ports = sorted(open_ports_by_ip[ip])
        arp_entry = arp_map.get(ip, {})
        hosts.append({
            "ip": ip,
            "ping_ok": ip in alive,
            "mac": arp_entry.get("mac", ""),
            "hostname": arp_entry.get("hostname", ""),
            "interface": arp_entry.get("interface", ""),
            "open_ports": ports,
            "services": [label for port, label in FRC_SCAN_PORTS if port in ports],
            "role": classify_frc_host(ip, ports),
        })

    return {"ok": True, "subnet": f"{prefix}.0/24", "hosts": hosts}


def _infer_local_frc_subnet() -> Optional[str]:
    if platform.system() != "Darwin":
        return None
    try:
        st = collect_local_status()
        eth = st.get("primary_ethernet") or {}
        ip = (eth.get("info") or {}).get("ip") or (eth.get("link") or {}).get("inet") or ""
        if ip.startswith("10."):
            return ".".join(ip.split(".")[:3])
    except Exception:
        pass
    return None


# --- Formatting printers -----------------------------------------------------

def _print_status_report(data: Dict[str, Any], target_label: str) -> None:
    hn = data.get("hostnames") or {}
    eth = data.get("primary_ethernet")
    radios = data.get("radios") or {}
    remote = data.get("remote_access") or {}

    print(_bold(f"=== FRC Network Status: {target_label} ({data.get('platform')} {data.get('arch')}) ==="))
    print(
        f"  Hostnames:      gethostname={hn.get('gethostname') or '?'} | "
        f"Bonjour={hn.get('bonjour') or 'unset'} | "
        f"ComputerName={hn.get('computer_name') or 'unset'}"
    )
    if eth:
        info = eth.get("info") or {}
        link = eth.get("link") or {}
        mode = str(info.get("mode") or "unknown").upper()
        ip_str = info.get("ip") or link.get("inet") or "none"
        mask_str = info.get("mask") or link.get("netmask") or "none"
        gw_str = info.get("router") or "none"
        dns_list = eth.get("dns") or []
        print(
            f"  Ethernet:       {eth.get('service')} ({eth.get('device') or '?'}) — "
            f"{mode} {ip_str}/{mask_str} gw {gw_str}"
        )
        print(
            f"  Link / DNS:     status={link.get('status') or '?'} "
            f"media={link.get('media') or '?'} | dns={', '.join(dns_list) or 'default'}"
        )
    else:
        print(f"  Ethernet:       {_yellow(data.get('primary_ethernet_error') or 'not detected')}")

    wifi = radios.get("wifi") or {}
    bt = radios.get("bluetooth") or {}
    wifi_txt = _green("Off") if wifi.get("power") == "Off" else _yellow(str(wifi.get("power") or "?"))
    bt_txt = _green("Off") if bt.get("power") == "Off" else _yellow(str(bt.get("power") or "?"))
    print(
        f"  Radios:         Wi-Fi ({wifi.get('device') or 'none'})={wifi_txt} | "
        f"Bluetooth={bt_txt}"
    )
    print(
        f"  Remote Access:  SSH={remote.get('ssh') or '?'} | "
        f"Screen Sharing={remote.get('screen_sharing') or '?'}"
    )

    services = data.get("services") or []
    if services:
        print(_bold("  Network Services:"))
        for svc in services:
            s_info = svc.get("info") or {}
            s_link = svc.get("link") or {}
            state_tag = "enabled" if svc.get("enabled") else "disabled"
            ip_disp = s_info.get("ip") or s_link.get("inet") or "-"
            mode_disp = str(s_info.get("mode") or "-").upper()
            print(
                f"    - {svc.get('service'):24s} [{state_tag:8s}] dev={svc.get('device') or '-':5s} "
                f"link={s_link.get('status') or '-':8s} {mode_disp:7s} {ip_disp}"
            )

    for w in data.get("warnings") or []:
        _warn(str(w))


def _print_scan_report(report: Dict[str, Any]) -> None:
    hosts = report.get("hosts") or []
    print(_bold(f"=== FRC Subnet Scan: {report.get('subnet')} ({len(hosts)} host(s)) ==="))
    if not hosts:
        print("  (no responsive hosts found)")
        return
    print(f"  {'IP':16s} {'ROLE':26s} {'PORTS':20s} {'MAC':18s} HOSTNAME")
    for h in hosts:
        svc_str = ",".join(h.get("services") or []) or "-"
        print(
            f"  {h['ip']:16s} {h['role']:26s} {svc_str:20s} "
            f"{(h.get('mac') or '-'):18s} {h.get('hostname') or ''}"
        )


# --- Command handlers --------------------------------------------------------

def _resolve_static_spec(args: argparse.Namespace) -> Dict[str, Any]:
    if args.team is not None and args.ip:
        raise ValueError("specify either --team or --ip, not both")
    if args.team is None and not args.ip:
        raise ValueError("static requires either --team <1..25599> or --ip <ipv4>")

    if args.team is not None:
        octet = args.octet if args.octet is not None else DEFAULT_FRC_COPROCESSOR_OCTET
        derived = derive_frc_static_network(args.team, octet=octet)
        ip = derived["ip"]
        mask = validate_netmask(args.mask) if args.mask else derived["mask"]
        router = validate_ipv4(args.router, "router") if args.router else derived["router"]
    else:
        if args.octet is not None:
            raise ValueError("--octet can only be used with --team")
        ip = validate_ipv4(args.ip, "IP address")
        mask = validate_netmask(args.mask or DEFAULT_FRC_NETMASK)
        router = validate_ipv4(args.router, "router") if args.router else ""

    dns_list: Optional[List[str]] = None
    if args.dns:
        dns_list = [validate_ipv4(d, "DNS server") for d in args.dns]

    hostname = validate_hostname(args.hostname) if args.hostname else ""
    rollback_s = validate_rollback_timeout_s(args.rollback_s)
    interface = validate_interface_name(args.interface) if args.interface else ""
    return {
        "ip": ip,
        "mask": mask,
        "router": router,
        "dns": dns_list,
        "hostname": hostname,
        "rollback_s": rollback_s,
        "interface": interface,
    }


def _confirm_prompt(prompt: str, assume_yes: bool) -> bool:
    if assume_yes:
        return True
    if not sys.stdin.isatty():
        return True
    ans = input(f"frc-net: {prompt} [y/N] ").strip().lower()
    return ans in ("y", "yes")


def cmd_status(args: argparse.Namespace) -> int:
    iface = validate_interface_name(args.interface) if args.interface else ""
    if args.local and args.host:
        raise ValueError("cannot pass both a remote host and --local")
    if args.local or not args.host:
        data = collect_local_status(interface_filter=iface)
        target_label = "local"
    else:
        target = validate_ssh_host(args.host)
        rem_args = ["--local", "status", "--json"]
        if iface:
            rem_args.extend(["--interface", iface])
        data = run_remote_readonly_json(target, rem_args)
        target_label = target

    if args.json:
        print(json.dumps(data, indent=2, sort_keys=True))
    else:
        _print_status_report(data, target_label)
    return 0


def cmd_static(args: argparse.Namespace) -> int:
    spec = _resolve_static_spec(args)

    if args.local:
        if args.host:
            raise ValueError("cannot pass both a remote host and --local")
        _require_macos("static network configuration")
        order_res = run_cmd(["networksetup", "-listnetworkserviceorder"])
        if order_res.returncode != 0:
            raise RuntimeError(f"networksetup failed: {_decode(order_res.stderr).strip()}")
        services = parse_network_service_order(_decode(order_res.stdout))
        eth = detect_primary_ethernet_service(services, requested=spec["interface"])
        service_name = str(eth["service"])
        cmds = build_static_commands(
            service_name,
            spec["ip"],
            spec["mask"],
            router=spec["router"],
            dns=spec["dns"],
            hostname=spec["hostname"],
        )
        if args.dry_run:
            _say(f"dry-run (local): would configure {service_name!r} -> {spec['ip']}/{spec['mask']} gw {spec['router'] or 'none'}")
            for cmd in cmds:
                _say(f"  {_format_cmd(cmd)}")
            return 0
        if getattr(args, "internal_tx_id", ""):
            res = start_local_transaction(
                service=service_name,
                commands=cmds,
                rollback_s=spec["rollback_s"],
                tx_id=args.internal_tx_id,
                tx_token=args.internal_tx_token,
                script_path=os.path.realpath(__file__),
            )
            return _emit_internal_result(args, res)
        if not _confirm_prompt(
            f"Apply static IP {spec['ip']}/{spec['mask']} (gw {spec['router'] or 'none'}) to local {service_name!r}?",
            bool(args.yes),
        ):
            _say("cancelled")
            return 1
        _apply_commands_locally(cmds)
        if getattr(args, "internal_json_out", False):
            return _emit_internal_result(args, {"ok": True, "service": service_name, "ip": spec["ip"]})
        _say(_green(f"configured local {service_name!r} -> {spec['ip']}/{spec['mask']}"))
        return 0

    # Remote SSH flow.
    if not args.host:
        raise ValueError("static requires <host> or --local")
    target = validate_ssh_host(args.host)
    ssh_info = _resolve_ssh_alias_info(target)
    status = run_remote_readonly_json(target, ["--local", "status", "--json"])
    eth = detect_primary_ethernet_service(status.get("services") or [], requested=spec["interface"])
    service_name = str(eth["service"])
    cmds = build_static_commands(
        service_name,
        spec["ip"],
        spec["mask"],
        router=spec["router"],
        dns=spec["dns"],
        hostname=spec["hostname"],
    )

    if args.dry_run:
        _say(
            f"dry-run ({target}): would configure {service_name!r} -> "
            f"{spec['ip']}/{spec['mask']} gw {spec['router'] or 'none'}"
            + (f", hostname={spec['hostname']}" if spec["hostname"] else "")
            + (" (NO rollback)" if args.no_rollback else f" ({spec['rollback_s']}s auto-rollback)")
        )
        for cmd in cmds:
            _say(f"  sudo {_format_cmd(cmd)}")
        return 0

    if not _confirm_prompt(
        f"Configure {target} ({service_name}) -> {spec['ip']}/{spec['mask']} "
        f"(gw {spec['router'] or 'none'})"
        + (" WITHOUT rollback?" if args.no_rollback else f" with {spec['rollback_s']}s auto-rollback?"),
        bool(args.yes),
    ):
        _say("cancelled")
        return 1

    remote_args = [
        "--local", "static",
        "--interface", service_name,
        "--ip", spec["ip"],
        "--mask", spec["mask"],
        "--yes",
    ]
    if spec["router"]:
        remote_args.extend(["--router", spec["router"]])
    if spec["dns"]:
        for d in spec["dns"]:
            remote_args.extend(["--dns", d])
    if spec["hostname"]:
        remote_args.extend(["--hostname", spec["hostname"]])

    if args.no_rollback:
        remote_args.extend(["--no-rollback", "--internal-json-out"])
        run_remote_sudo_json(target, remote_args)
        _say(_green(f"applied static IP {spec['ip']}/{spec['mask']} on {target} ({service_name})"))
        return 0

    tx_id = secrets.token_hex(TX_ID_BYTES)
    tx_token = secrets.token_hex(TX_TOKEN_BYTES)
    remote_args.extend([
        "--rollback-s", str(spec["rollback_s"]),
        "--internal-tx-id", tx_id,
        "--internal-tx-token", tx_token,
    ])
    _say(
        f"applying static IP {spec['ip']}/{spec['mask']} to {target} ({service_name}) "
        f"with {spec['rollback_s']}s automatic rollback..."
    )
    tx_res = run_remote_sudo_json(
        target,
        remote_args,
        tx_id=tx_id,
        keep_staged_script=True,
    )
    if not tx_res.get("ok"):
        raise RuntimeError(f"remote transaction setup failed: {tx_res}")

    eff_user = ssh_info["user"]
    new_target = f"{eff_user}@{spec['ip']}" if eff_user else spec["ip"]
    _say(
        f"reconnecting to {new_target} (HostKeyAlias={ssh_info['host_key_alias']}) "
        f"to confirm transaction {tx_id}..."
    )
    ok, detail = confirm_remote_transaction(
        new_target,
        tx_id,
        tx_token,
        rollback_s=spec["rollback_s"],
        host_key_alias=ssh_info["host_key_alias"],
        port=ssh_info.get("port"),
        identity_files=ssh_info.get("identity_files"),
        identities_only=bool(ssh_info.get("identities_only")),
        verify_ip=spec["ip"],
        interface_name=service_name,
    )
    if not ok:
        _fail(
            f"could not confirm new IP {new_target} ({detail}); "
            f"target Mac mini will automatically revert to its previous network config in <= {spec['rollback_s']}s"
        )
        return 1
    _say(_green(f"confirmed static IP {spec['ip']}/{spec['mask']} on {new_target} (transaction {tx_id} committed)"))
    return 0


def cmd_dhcp(args: argparse.Namespace) -> int:
    iface = validate_interface_name(args.interface) if args.interface else ""
    rollback_s = validate_rollback_timeout_s(args.rollback_s)

    if args.local:
        if args.host:
            raise ValueError("cannot pass both a remote host and --local")
        _require_macos("DHCP network configuration")
        order_res = run_cmd(["networksetup", "-listnetworkserviceorder"])
        if order_res.returncode != 0:
            raise RuntimeError(f"networksetup failed: {_decode(order_res.stderr).strip()}")
        services = parse_network_service_order(_decode(order_res.stdout))
        eth = detect_primary_ethernet_service(services, requested=iface)
        service_name = str(eth["service"])
        cmds = build_dhcp_commands(service_name)
        if args.dry_run:
            _say(f"dry-run (local): would switch {service_name!r} to DHCP")
            for cmd in cmds:
                _say(f"  {_format_cmd(cmd)}")
            return 0
        if getattr(args, "internal_tx_id", ""):
            res = start_local_transaction(
                service=service_name,
                commands=cmds,
                rollback_s=rollback_s,
                tx_id=args.internal_tx_id,
                tx_token=args.internal_tx_token,
                script_path=os.path.realpath(__file__),
            )
            return _emit_internal_result(args, res)
        if not _confirm_prompt(f"Switch local {service_name!r} to DHCP?", bool(args.yes)):
            _say("cancelled")
            return 1
        _apply_commands_locally(cmds)
        if getattr(args, "internal_json_out", False):
            return _emit_internal_result(args, {"ok": True, "service": service_name, "mode": "dhcp"})
        _say(_green(f"switched local {service_name!r} to DHCP"))
        return 0

    if not args.host:
        raise ValueError("dhcp requires <host> or --local")
    target = validate_ssh_host(args.host)
    ssh_info = _resolve_ssh_alias_info(target)
    status = run_remote_readonly_json(target, ["--local", "status", "--json"])
    eth = detect_primary_ethernet_service(status.get("services") or [], requested=iface)
    service_name = str(eth["service"])
    bonjour = str((status.get("hostnames") or {}).get("bonjour") or "")
    cmds = build_dhcp_commands(service_name)

    if args.dry_run:
        _say(
            f"dry-run ({target}): would switch {service_name!r} to DHCP"
            + (" (NO rollback)" if args.no_rollback else f" ({rollback_s}s auto-rollback via {bonjour or target})")
        )
        for cmd in cmds:
            _say(f"  sudo {_format_cmd(cmd)}")
        return 0

    if not _confirm_prompt(
        f"Switch {target} ({service_name}) to DHCP"
        + (" WITHOUT rollback?" if args.no_rollback else f" with {rollback_s}s auto-rollback?"),
        bool(args.yes),
    ):
        _say("cancelled")
        return 1

    remote_args = ["--local", "dhcp", "--interface", service_name, "--yes"]
    if args.no_rollback:
        remote_args.extend(["--no-rollback", "--internal-json-out"])
        run_remote_sudo_json(target, remote_args)
        _say(_green(f"switched {target} ({service_name}) to DHCP"))
        return 0

    tx_id = secrets.token_hex(TX_ID_BYTES)
    tx_token = secrets.token_hex(TX_TOKEN_BYTES)
    remote_args.extend([
        "--rollback-s", str(rollback_s),
        "--internal-tx-id", tx_id,
        "--internal-tx-token", tx_token,
    ])
    _say(f"switching {target} ({service_name}) to DHCP with {rollback_s}s automatic rollback...")
    tx_res = run_remote_sudo_json(target, remote_args, tx_id=tx_id, keep_staged_script=True)
    if not tx_res.get("ok"):
        raise RuntimeError(f"remote transaction setup failed: {tx_res}")

    eff_user = ssh_info["user"]
    confirm_host = bonjour or ssh_info["hostname"]
    confirm_target = f"{eff_user}@{confirm_host}" if eff_user else confirm_host
    _say(f"reconnecting via {confirm_target} to confirm DHCP transaction {tx_id}...")
    ok, detail = confirm_remote_transaction(
        confirm_target,
        tx_id,
        tx_token,
        rollback_s=rollback_s,
        host_key_alias=ssh_info["host_key_alias"],
        port=ssh_info.get("port"),
        identity_files=ssh_info.get("identity_files"),
        identities_only=bool(ssh_info.get("identities_only")),
        interface_name=service_name,
    )
    if not ok:
        _fail(
            f"could not confirm DHCP host at {confirm_target} ({detail}); "
            f"target Mac mini will automatically revert in <= {rollback_s}s "
            "(pass --no-rollback if Bonjour .local is unreachable across VLANs)"
        )
        return 1
    _say(_green(f"confirmed DHCP on {confirm_target} (IP: {detail}, transaction {tx_id} committed)"))
    return 0


def cmd_hostname(args: argparse.Namespace) -> int:
    # Support both `hostname --local <name>` and `hostname <host> <name>`.
    if args.local:
        if args.name:
            raise ValueError("with --local, pass only <name> (no remote host)")
        target_host = ""
        new_name = validate_hostname(args.host_or_name)
    else:
        if not args.name:
            raise ValueError("hostname requires '<host> <name>' or '--local <name>'")
        target_host = validate_ssh_host(args.host_or_name)
        new_name = validate_hostname(args.name)

    cmds = build_hostname_commands(new_name)
    if args.dry_run:
        scope = "local" if not target_host else target_host
        _say(f"dry-run ({scope}): would set LocalHostName/HostName/ComputerName -> {new_name}")
        for cmd in cmds:
            _say(f"  sudo {_format_cmd(cmd)}")
        return 0

    if not target_host:
        _require_macos("hostname configuration")
        _apply_commands_locally(cmds)
        if getattr(args, "internal_json_out", False):
            return _emit_internal_result(args, {"ok": True, "hostname": new_name})
        _say(_green(f"set local hostname -> {new_name} ({new_name}.local)"))
        return 0

    run_remote_sudo_json(
        target_host,
        ["--local", "hostname", new_name, "--internal-json-out"],
    )
    _say(_green(f"set hostname on {target_host} -> {new_name} ({new_name}.local)"))
    return 0


def _apply_local_radios(
    *,
    wifi_action: str,
    bt_off: bool,
    force: bool,
    dry_run: bool,
) -> Dict[str, Any]:
    _require_macos("radio configuration")
    order_res = run_cmd(["networksetup", "-listnetworkserviceorder"])
    if order_res.returncode != 0:
        raise RuntimeError(f"networksetup failed: {_decode(order_res.stderr).strip()}")
    services = parse_network_service_order(_decode(order_res.stdout))
    wifi_svc = find_wifi_service(services)
    wifi_dev = str(wifi_svc.get("device") or "") if wifi_svc else ""

    planned: List[List[str]] = []
    notes: List[str] = []
    if wifi_action in ("off", "on"):
        if not wifi_dev:
            notes.append("no Wi-Fi hardware port found")
        else:
            if wifi_action == "off" and not force and _wifi_ssh_is_active(wifi_dev):
                raise RuntimeError(
                    f"refusing to disable Wi-Fi ({wifi_dev}): active SSH session arrived over Wi-Fi; "
                    "connect over Ethernet first (or pass --force)"
                )
            planned.append(["networksetup", "-setairportpower", wifi_dev, wifi_action])

    env = _env_with_brew_path()
    blueutil = shutil.which("blueutil", path=env["PATH"])
    if bt_off:
        if blueutil:
            planned.append([blueutil, "--power", "0"])
        else:
            planned.append([
                "defaults", "write", "/Library/Preferences/com.apple.Bluetooth",
                "ControllerPowerState", "-int", "0",
            ])
            notes.append("blueutil not installed; wrote Bluetooth preference (verify in System Settings > Bluetooth)")

    if dry_run:
        return {"ok": True, "dry_run": True, "commands": planned, "notes": notes}

    for cmd in planned:
        p = run_cmd(cmd, env=env)
        if p.returncode != 0:
            raise RuntimeError(
                f"radio command failed ({_format_cmd(cmd)}): "
                f"{(_decode(p.stderr) or _decode(p.stdout)).strip()}"
            )
    if bt_off and not blueutil:
        run_cmd(["killall", "-HUP", "bluetoothd"])
    return {"ok": True, "dry_run": False, "commands": planned, "notes": notes}


def cmd_radios(args: argparse.Namespace) -> int:
    if args.wifi_off and args.wifi_on:
        raise ValueError("--wifi-off and --wifi-on cannot be combined")
    if args.off and args.wifi_on:
        raise ValueError("--off and --wifi-on cannot be combined")

    wifi_action = ""
    if args.off or args.wifi_off:
        wifi_action = "off"
    elif args.wifi_on:
        wifi_action = "on"
    bt_off = bool(args.off or args.bt_off)
    if not wifi_action and not bt_off:
        raise ValueError("radios requires one of --off, --wifi-off, --wifi-on, or --bt-off")

    if args.local:
        if args.host:
            raise ValueError("cannot pass both a remote host and --local")
        res = _apply_local_radios(
            wifi_action=wifi_action,
            bt_off=bt_off,
            force=bool(args.force),
            dry_run=bool(args.dry_run),
        )
        if getattr(args, "internal_json_out", False):
            return _emit_internal_result(args, res)
        if args.dry_run:
            _say("dry-run (local): would run radio commands:")
            for cmd in res["commands"]:
                _say(f"  {_format_cmd(cmd)}")
        else:
            _say(_green("updated local radio power states"))
        for note in res.get("notes") or []:
            _warn(note)
        return 0

    if not args.host:
        raise ValueError("radios requires <host> or --local")
    target = validate_ssh_host(args.host)
    remote_args = ["--local", "radios", "--internal-json-out"]
    if args.off:
        remote_args.append("--off")
    if args.wifi_off:
        remote_args.append("--wifi-off")
    if args.wifi_on:
        remote_args.append("--wifi-on")
    if args.bt_off:
        remote_args.append("--bt-off")
    if args.force:
        remote_args.append("--force")
    if args.dry_run:
        remote_args.append("--dry-run")
        res = run_remote_readonly_json(target, remote_args)
        _say(f"dry-run ({target}): would run radio commands:")
        for cmd in res.get("commands") or []:
            _say(f"  sudo {_format_cmd(cmd)}")
        for note in res.get("notes") or []:
            _warn(note)
        return 0

    res = run_remote_sudo_json(target, remote_args)
    _say(_green(f"updated radio power states on {target}"))
    for note in res.get("notes") or []:
        _warn(note)
    return 0


def cmd_scan(args: argparse.Namespace) -> int:
    if args.team is not None and args.subnet:
        raise ValueError("specify either --team or --subnet, not both")
    if args.team is not None:
        subnet = derive_frc_static_network(args.team)["subnet"]
    elif args.subnet:
        subnet = validate_subnet_prefix(args.subnet)
    else:
        inferred = _infer_local_frc_subnet()
        if not inferred:
            raise ValueError("scan requires --team <1..25599> or --subnet <a.b.c>")
        subnet = inferred

    report = scan_frc_subnet(subnet)
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        _print_scan_report(report)
    return 0


def _emit_internal_result(args: argparse.Namespace, payload: Dict[str, Any]) -> int:
    res_file = getattr(args, "internal_result_file", "")
    text = json.dumps(payload, sort_keys=True)
    if res_file:
        flags = os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(res_file, flags)
        except OSError as exc:
            raise RuntimeError(f"refusing unsafe result file {res_file}: {exc}") from exc
        try:
            st = os.fstat(fd)
            if (st.st_mode & S_IFMT_MASK) != S_IFREG_MODE:
                raise RuntimeError(f"refusing non-regular result file {res_file}")
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                fd = -1
                f.write(text + "\n")
                f.flush()
                os.fsync(f.fileno())
        finally:
            if fd >= 0:
                try:
                    os.close(fd)
                except OSError:
                    pass
    else:
        print(text, flush=True)
    return 0


def _handle_internal_confirm_tx(args: argparse.Namespace) -> int:
    tx_id = validate_tx_id(args.internal_confirm_tx)
    tx_token = (args.tx_token or "").strip()
    if not tx_token:
        raise ValueError("--tx-token is required for --internal-confirm-tx")
    write_tx_commit_token(tx_id, tx_token)
    actual_ip = ""
    if args.interface and platform.system() == "Darwin":
        p = run_cmd(["networksetup", "-getinfo", validate_interface_name(args.interface)])
        if p.returncode == 0:
            actual_ip = parse_network_service_info(_decode(p.stdout)).get("ip", "")
    print(json.dumps({"ok": True, "confirmed": True, "tx_id": tx_id, "actual_ip": actual_ip}), flush=True)
    return 0


# --- CLI parser & reusable subparser registration ----------------------------

def add_network_subcommands(subparsers: Any) -> None:
    """Register status/static/dhcp/hostname/radios/scan subcommands onto an argparse subparser."""
    p_st = subparsers.add_parser("status", help="Inspect Ethernet mode/IP, Bonjour LocalHostName, radios, and SSH/VNC")
    p_st.add_argument("host", nargs="?", default=None, help="Remote SSH host (omit or use --local for local Mac)")
    p_st.add_argument("--local", action="store_true", help="Run on local macOS host")
    p_st.add_argument("--interface", default="", help="macOS network service name (default: auto-detect Ethernet)")
    p_st.add_argument("--json", action="store_true", help="Output JSON")

    p_stat = subparsers.add_parser("static", help="Configure FRC static Ethernet IP (10.TE.AM.octet) with safe auto-rollback")
    p_stat.add_argument("host", nargs="?", default=None, help="Remote SSH host (omit or use --local for local Mac)")
    p_stat.add_argument("--local", action="store_true", help="Run on local macOS host")
    p_stat.add_argument("--team", type=int, default=None, help="FRC team number (1..25599 -> 10.TE.AM.<octet>)")
    p_stat.add_argument("--octet", type=int, default=None, help=f"Last IPv4 octet with --team (3..254, default {DEFAULT_FRC_COPROCESSOR_OCTET})")
    p_stat.add_argument("--ip", default="", help="Explicit static IPv4 address")
    p_stat.add_argument("--mask", default="", help=f"Subnet mask (default {DEFAULT_FRC_NETMASK})")
    p_stat.add_argument("--router", default="", help="Gateway/router IPv4 (default 10.TE.AM.1 with --team)")
    p_stat.add_argument("--dns", action="append", default=None, help="Optional DNS server IPv4 (repeatable)")
    p_stat.add_argument("--hostname", default="", help="Optional RFC-1123 hostname (sets LocalHostName/HostName/ComputerName)")
    p_stat.add_argument("--interface", default="", help="macOS network service name (default: auto-detect Ethernet)")
    p_stat.add_argument("--rollback-s", type=int, default=DEFAULT_ROLLBACK_TIMEOUT_S, help=f"Auto-rollback timeout seconds ({MIN_ROLLBACK_TIMEOUT_S}..{MAX_ROLLBACK_TIMEOUT_S}, default {DEFAULT_ROLLBACK_TIMEOUT_S})")
    p_stat.add_argument("--no-rollback", action="store_true", help="Apply immediately without rollback safety timer")
    p_stat.add_argument("--dry-run", action="store_true", help="Print planned commands without modifying host")
    p_stat.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt")
    p_stat.add_argument("--internal-tx-id", default="", help=argparse.SUPPRESS)
    p_stat.add_argument("--internal-tx-token", default="", help=argparse.SUPPRESS)
    p_stat.add_argument("--internal-json-out", action="store_true", help=argparse.SUPPRESS)

    p_dhcp = subparsers.add_parser("dhcp", help="Switch wired Ethernet back to DHCP with safe auto-rollback")
    p_dhcp.add_argument("host", nargs="?", default=None, help="Remote SSH host (omit or use --local for local Mac)")
    p_dhcp.add_argument("--local", action="store_true", help="Run on local macOS host")
    p_dhcp.add_argument("--interface", default="", help="macOS network service name (default: auto-detect Ethernet)")
    p_dhcp.add_argument("--rollback-s", type=int, default=DEFAULT_ROLLBACK_TIMEOUT_S, help=f"Auto-rollback timeout seconds ({MIN_ROLLBACK_TIMEOUT_S}..{MAX_ROLLBACK_TIMEOUT_S}, default {DEFAULT_ROLLBACK_TIMEOUT_S})")
    p_dhcp.add_argument("--no-rollback", action="store_true", help="Apply immediately without rollback safety timer")
    p_dhcp.add_argument("--dry-run", action="store_true", help="Print planned commands without modifying host")
    p_dhcp.add_argument("--yes", action="store_true", help="Skip interactive confirmation prompt")
    p_dhcp.add_argument("--internal-tx-id", default="", help=argparse.SUPPRESS)
    p_dhcp.add_argument("--internal-tx-token", default="", help=argparse.SUPPRESS)
    p_dhcp.add_argument("--internal-json-out", action="store_true", help=argparse.SUPPRESS)

    p_hn = subparsers.add_parser("hostname", help="Set macOS LocalHostName, HostName, and ComputerName consistently")
    p_hn.add_argument("host_or_name", help="Remote SSH host (or hostname when --local is passed)")
    p_hn.add_argument("name", nargs="?", default="", help="RFC-1123 hostname (when configuring a remote host)")
    p_hn.add_argument("--local", action="store_true", help="Run on local macOS host")
    p_hn.add_argument("--dry-run", action="store_true", help="Print planned scutil commands without modifying host")
    p_hn.add_argument("--internal-json-out", action="store_true", help=argparse.SUPPRESS)

    p_rad = subparsers.add_parser("radios", help="Manage Wi-Fi & Bluetooth power for FRC competition compliance")
    p_rad.add_argument("host", nargs="?", default=None, help="Remote SSH host (omit or use --local for local Mac)")
    p_rad.add_argument("--local", action="store_true", help="Run on local macOS host")
    p_rad.add_argument("--off", action="store_true", help="Turn OFF both Wi-Fi and Bluetooth")
    p_rad.add_argument("--wifi-off", action="store_true", help="Turn OFF Wi-Fi")
    p_rad.add_argument("--wifi-on", action="store_true", help="Turn ON Wi-Fi")
    p_rad.add_argument("--bt-off", action="store_true", help="Turn OFF Bluetooth")
    p_rad.add_argument("--force", action="store_true", help="Allow disabling Wi-Fi even if SSH arrived over Wi-Fi")
    p_rad.add_argument("--dry-run", action="store_true", help="Print planned radio commands without modifying host")
    p_rad.add_argument("--internal-json-out", action="store_true", help=argparse.SUPPRESS)

    p_scan = subparsers.add_parser("scan", help="Discover FRC robot radio, roboRIO, and coprocessors on a local subnet")
    p_scan.add_argument("--team", type=int, default=None, help="FRC team number (1..25599 -> 10.TE.AM.0/24)")
    p_scan.add_argument("--subnet", default="", help="IPv4 /24 subnet prefix (e.g. 10.56.87)")
    p_scan.add_argument("--json", action="store_true", help="Output JSON")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="frc_net.py",
        description="Standalone macOS FRC network management CLI (Python 3.9+ stdlib only)",
    )
    p.add_argument("--local", action="store_true", dest="global_local", help="Run on local macOS host")
    p.add_argument("--internal-tx-worker", default="", help=argparse.SUPPRESS)
    p.add_argument("--internal-confirm-tx", default="", help=argparse.SUPPRESS)
    p.add_argument("--tx-token", default="", help=argparse.SUPPRESS)
    p.add_argument("--interface", default="", dest="global_interface", help=argparse.SUPPRESS)
    p.add_argument("--internal-result-file", default="", help=argparse.SUPPRESS)
    p.add_argument("--internal-cleanup-self", action="store_true", help=argparse.SUPPRESS)
    sub = p.add_subparsers(dest="net_cmd")
    add_network_subcommands(sub)
    return p


def dispatch(args: argparse.Namespace) -> int:
    if getattr(args, "global_local", False) and hasattr(args, "local"):
        args.local = True
    cmd = getattr(args, "net_cmd", None)
    handlers = {
        "status": cmd_status,
        "static": cmd_static,
        "dhcp": cmd_dhcp,
        "hostname": cmd_hostname,
        "radios": cmd_radios,
        "scan": cmd_scan,
    }
    if cmd not in handlers:
        raise ValueError("missing network subcommand (choose status, static, dhcp, hostname, radios, or scan)")
    return handlers[cmd](args)


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    cleanup_self = bool(getattr(args, "internal_cleanup_self", False))
    try:
        if args.internal_tx_worker:
            return run_internal_tx_worker(args.internal_tx_worker)
        if args.internal_confirm_tx:
            args.interface = getattr(args, "global_interface", "")
            return _handle_internal_confirm_tx(args)
        if not args.net_cmd:
            parser.print_help()
            return EXIT_CODE_USAGE_ERROR
        return dispatch(args)
    except (ValueError, RuntimeError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        _fail(str(exc))
        return 1
    except KeyboardInterrupt:
        _fail("interrupted")
        return EXIT_CODE_SIGINT
    finally:
        if cleanup_self:
            try:
                self_path = os.path.realpath(__file__)
                if os.path.basename(self_path).startswith("frc_net_tx_") and os.path.isfile(self_path):
                    os.unlink(self_path)
            except OSError:
                pass


if __name__ == "__main__":
    sys.exit(main())
