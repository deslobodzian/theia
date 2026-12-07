#!/usr/bin/env python3
"""Stdlib-only Python 3.9+ remote host agent for standalone FRC Vision.

Runs on the target vision coprocessor (Apple Silicon macOS Mac mini or Linux),
staged by deploy/vision_cli.py to ~/.cache/frc-vision/agent-<sha>.py.

Every privileged and unprivileged action uses fixed-argv subprocess calls and
exchanges JSON parameters through --request / --result files (no shell
interpolation).

Keep this file strictly Python 3.9 standard-library only (verified by
deploy/vision_agent_test.py's AST gate) so it runs immediately on a fresh Mac
mini as soon as Xcode Command Line Tools are present.
"""

import argparse
import datetime
import grp
import hashlib
import ipaddress
import json
import os
import platform
import plistlib
import pwd
import re
import secrets
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Tuple


LABEL_MACOS = "com.frc.vision"
BUNDLE_IDENTIFIER = "com.frc.vision.server"
SYSTEMD_UNIT = "frc-vision.service"

SAFE_PATH_RE = re.compile(r"^[A-Za-z0-9._/+:-]+$")
USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}$")
HOSTNAME_RE = re.compile(r"^[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?$")
IFACE_RE = re.compile(r"^[A-Za-z0-9 ._/-]{1,64}$")
TX_ID_RE = re.compile(r"^[a-f0-9]{8,64}$")
LAYOUT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.json$")
SIGN_ID_RE = re.compile(r"^[A-Za-z0-9 .,:_()/@+-]{1,128}$")
BUNDLE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,96}$")

NET_TX_DIR = os.environ.get("VISION_NET_TX_DIR", "/var/tmp")

# Competition-hardened pmset targets matching talOS so a Mac mini running
# vision-only today passes talOS boot-check cleanly if robot code moves here later.
PMSET_REQUIRED = [
    ("autorestart", "1"),
    ("sleep", "0"),
    ("displaysleep", "0"),
    ("disksleep", "0"),
    ("powernap", "0"),
    ("standby", "0"),
    ("womp", "0"),
    ("tcpkeepalive", "0"),
    ("ttyskeepawake", "1"),
]

SU_PREFS = "/Library/Preferences/com.apple.SoftwareUpdate"
SU_REQUIRED_OFF = [
    "AutomaticallyInstallMacOSUpdates",
    "CriticalUpdateInstall",
    "ConfigDataInstall",
    "SplatEnabled",
]
SU_RECOMMENDED_OFF = [
    "AutomaticCheckEnabled",
    "AutomaticDownload",
]


def log(msg: str) -> None:
    sys.stderr.write(f"vision-agent: {msg}\n")
    sys.stderr.flush()


def host_os() -> str:
    return os.environ.get("VISION_HOST_OS_OVERRIDE") or platform.system()


def host_arch() -> str:
    return os.environ.get("VISION_HOST_ARCH_OVERRIDE") or platform.machine()


def _with_brew_path(env: Optional[Dict[str, str]] = None) -> Dict[str, str]:
    out = dict(os.environ if env is None else env)
    cur = out.get("PATH", "")
    parts = [p for p in cur.split(":") if p]
    for extra in ("/opt/homebrew/bin", "/opt/homebrew/sbin", "/usr/local/bin"):
        if extra not in parts:
            parts.insert(0, extra)
    out["PATH"] = ":".join(parts)
    return out


def run_cmd(
    argv: List[str],
    timeout: Optional[float] = 60.0,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[str] = None,
    capture: bool = True,
) -> subprocess.CompletedProcess:
    merged_env = _with_brew_path(env)
    try:
        if capture:
            return subprocess.run(
                argv,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout,
                env=merged_env,
                cwd=cwd,
                check=False,
            )
        return subprocess.run(
            argv,
            timeout=timeout,
            env=merged_env,
            cwd=cwd,
            check=False,
        )
    except FileNotFoundError:
        return subprocess.CompletedProcess(argv, 127, "", f"{argv[0]}: not found")
    except subprocess.TimeoutExpired as exc:
        return subprocess.CompletedProcess(argv, 124, "", f"timeout after {timeout}s: {exc}")


# --- Input validation --------------------------------------------------------

def validate_prefix(prefix: str) -> str:
    if (
        not isinstance(prefix, str)
        or not prefix.startswith("/")
        or prefix == "/"
        or ".." in prefix.split("/")
        or not SAFE_PATH_RE.match(prefix)
    ):
        raise ValueError(f"invalid prefix {prefix!r}")
    return prefix.rstrip("/")


def validate_user(user: str) -> str:
    if not isinstance(user, str) or user == "root" or not USER_RE.match(user):
        raise ValueError(f"invalid vision user {user!r}: must be a non-root POSIX username")
    return user


def validate_ipv4_host(value: str, label: str) -> str:
    try:
        addr = ipaddress.IPv4Address(value)
    except ValueError as exc:
        raise ValueError(f"invalid {label} {value!r}: expected IPv4 address") from exc
    if addr.is_unspecified or addr.is_multicast:
        raise ValueError(f"invalid {label} {value!r}: unusable host address")
    return str(addr)


def validate_netmask(value: str) -> str:
    try:
        ipaddress.IPv4Network(f"0.0.0.0/{value}", strict=False)
        ipaddress.IPv4Address(value)
    except ValueError as exc:
        raise ValueError(f"invalid netmask {value!r}") from exc
    return value


def validate_hostname(value: str) -> str:
    if not isinstance(value, str) or not HOSTNAME_RE.match(value):
        raise ValueError(f"invalid hostname {value!r}: expected RFC-1123 label")
    return value


def validate_interface(value: str) -> str:
    if not isinstance(value, str) or not IFACE_RE.match(value) or value.startswith("-"):
        raise ValueError(f"invalid network interface {value!r}")
    return value


def validate_port(value: Any, label: str) -> int:
    try:
        p = int(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {label} {value!r}") from exc
    if not (1 <= p <= 65535):
        raise ValueError(f"invalid {label} {p}: must be 1..65535")
    return p


def validate_layout_name(name: str) -> str:
    if not isinstance(name, str) or not LAYOUT_NAME_RE.match(name) or "/" in name or ".." in name:
        raise ValueError(f"invalid layout filename {name!r}: expected <name>.json")
    return name


def validate_sign_identity(value: str) -> str:
    if not value:
        return ""
    if value == "-":
        return "-"
    if not isinstance(value, str) or value.startswith("-") or not SIGN_ID_RE.match(value):
        raise ValueError(f"invalid codesign identity {value!r}")
    return value


def validate_team(value: Any) -> Optional[int]:
    if value is None or value == "":
        return None
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 25599):
        raise ValueError(f"invalid nt_team {value!r}: expected integer 1..25599")
    return value


# --- User & path helpers -----------------------------------------------------

def current_user_name() -> str:
    override = os.environ.get("VISION_CURRENT_USER_OVERRIDE")
    if override:
        return override
    try:
        return pwd.getpwuid(os.geteuid()).pw_name
    except KeyError:
        return os.environ.get("USER", "")


def user_home_dir(user: str) -> str:
    override = os.environ.get("VISION_HOME_OVERRIDE")
    if override:
        return override
    try:
        return pwd.getpwnam(user).pw_dir
    except KeyError:
        return os.path.expanduser(f"~{user}")


def user_uid(user: str) -> int:
    override = os.environ.get("VISION_UID_OVERRIDE")
    if override and override.isdigit():
        return int(override)
    return pwd.getpwnam(user).pw_uid


def user_primary_group(user: str) -> str:
    try:
        return grp.getgrgid(pwd.getpwnam(user).pw_gid).gr_name
    except KeyError:
        return "staff" if host_os() == "Darwin" else user


def resolve_vision_user(req: Dict[str, Any]) -> str:
    u = str(req.get("user") or "")
    if not u:
        inv = current_user_name()
        if inv == "root":
            su = os.environ.get("SUDO_USER", "")
            if su and su != "root":
                u = su
            else:
                raise ValueError("refusing root as vision account; set vision_host.ssh_user")
        else:
            u = inv
    return validate_user(u)


def run_as_user(user: str, argv: List[str], timeout: float = 60.0) -> subprocess.CompletedProcess:
    if current_user_name() == user:
        return run_cmd(argv, timeout=timeout)
    return run_cmd(["sudo", "-H", "-u", user, "--"] + argv, timeout=timeout)


def _resolve_home_rel(rel: str, label: str) -> str:
    if not isinstance(rel, str) or not rel or rel.startswith("/") or ".." in rel.split("/"):
        raise ValueError(f"invalid {label} {rel!r}: expected safe home-relative path")
    if not SAFE_PATH_RE.match(rel):
        raise ValueError(f"unsafe characters in {label} {rel!r}")
    home = os.path.realpath(os.path.expanduser("~"))
    full = os.path.realpath(os.path.join(home, rel))
    if full != home and not full.startswith(home + os.sep):
        raise ValueError(f"{label} escapes home directory")
    return full


# --- Parsers (unit-tested with macOS fixtures) -------------------------------

def parse_pmset_g(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for line in text.splitlines():
        m = re.match(r"^\s*([a-zA-Z0-9_]+)\s+([^\s(]+)", line)
        if m:
            out[m.group(1).lower()] = m.group(2)
    return out


def parse_hardware_ports(text: str) -> Dict[str, str]:
    ports: Dict[str, str] = {}
    cur_port: Optional[str] = None
    for line in text.splitlines():
        line = line.strip()
        if line.startswith("Hardware Port:"):
            cur_port = line.split(":", 1)[1].strip()
        elif line.startswith("Device:") and cur_port:
            ports[cur_port] = line.split(":", 1)[1].strip()
            cur_port = None
    return ports


def parse_network_services(text: str) -> Dict[str, str]:
    services: Dict[str, str] = {}
    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("An asterisk"):
            continue
        if line.startswith("*"):
            services[line[1:].strip()] = "disabled"
        else:
            services[line] = "enabled"
    return services


def parse_networksetup_getinfo(text: str) -> Dict[str, Optional[str]]:
    info: Dict[str, Optional[str]] = {
        "mode": "unknown",
        "ip": None,
        "mask": None,
        "router": None,
    }
    for raw in text.splitlines():
        line = raw.strip()
        if line.startswith("Manual Configuration"):
            info["mode"] = "manual"
        elif line.startswith("DHCP Configuration"):
            info["mode"] = "dhcp"
        elif line.startswith("IP address:"):
            v = line.split(":", 1)[1].strip()
            info["ip"] = None if v.lower() == "none" or not v else v
        elif line.startswith("Subnet mask:"):
            v = line.split(":", 1)[1].strip()
            info["mask"] = None if v.lower() == "none" or not v else v
        elif line.startswith("Router:"):
            v = line.split(":", 1)[1].strip()
            info["router"] = None if v.lower() == "none" or not v else v
    return info


def parse_bluetooth_profiler(text: str) -> str:
    for line in text.splitlines():
        m = re.match(r"^\s*State:\s*(\S+)", line)
        if m:
            return m.group(1)
    return "Unknown"


def parse_macos_version(ver: str) -> Optional[Tuple[int, int]]:
    m = re.match(r"^(\d+)\.(\d+)", ver.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def parse_df_free_gib(text: str) -> Optional[int]:
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return None
    parts = lines[-1].split()
    if len(parts) < 4 or not parts[3].isdigit():
        return None
    return int(parts[3]) // (1024 * 1024)


def parse_launchctl_pid(text: str) -> Optional[int]:
    m = re.search(r"\bpid\s*=\s*(\d+)", text)
    if m:
        return int(m.group(1))
    return None


def parse_camera_profiler(text: str) -> List[str]:
    cams: List[str] = []
    in_section = False
    for line in text.splitlines():
        if line.strip() == "Camera:":
            in_section = True
            continue
        if not in_section:
            continue
        m = re.match(r"^\s{4}([^:]+):\s*$", line)
        if m:
            cams.append(m.group(1).strip())
    return cams


# --- Binary / hashing helpers ------------------------------------------------

def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(65536)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def sha256_tree(root_dir: str) -> str:
    h = hashlib.sha256()
    for dirpath, dirnames, filenames in os.walk(root_dir):
        dirnames.sort()
        filenames.sort()
        for fn in filenames:
            full = os.path.join(dirpath, fn)
            rel = os.path.relpath(full, root_dir).replace(os.sep, "/")
            h.update(rel.encode("utf-8") + b"\0")
            h.update(sha256_file(full).encode("ascii") + b"\n")
    return h.hexdigest()


def check_binary_arch(binary_path: str, target_os: str, target_arch: str) -> None:
    """Verify compiled binary matches host OS + CPU architecture."""
    if not os.path.isfile(binary_path):
        raise RuntimeError(f"vision_server binary missing at {binary_path}")
    with open(binary_path, "rb") as f:
        hdr = f.read(28)
    if len(hdr) < 20:
        raise RuntimeError(f"binary too short: {binary_path}")
    magic = hdr[:4]
    if target_os == "Darwin":
        # Apple <mach/machine.h>: CPU_ARCH_ABI64 = 0x01000000; X86 = 7, ARM = 12.
        CPU_TYPE_X86_64 = 0x01000007
        CPU_TYPE_ARM64 = 0x0100000c
        want_cpu = CPU_TYPE_ARM64 if target_arch == "arm64" else CPU_TYPE_X86_64
        if magic == b"\xcf\xfa\xed\xfe":
            cputype = struct.unpack("<I", hdr[4:8])[0]
            if cputype == want_cpu:
                return
            raise RuntimeError(
                f"{binary_path} Mach-O cputype 0x{cputype:x} != target {target_arch}"
            )
        if magic == b"\xca\xfe\xba\xbe":
            nfat = struct.unpack(">I", hdr[4:8])[0]
            with open(binary_path, "rb") as f:
                data = f.read(8 + 20 * min(nfat, 16))
            for i in range(min(nfat, 16)):
                off = 8 + i * 20
                if off + 4 <= len(data) and struct.unpack(">I", data[off:off + 4])[0] == want_cpu:
                    return
            raise RuntimeError(f"universal binary {binary_path} lacks {target_arch} slice")
        raise RuntimeError(f"{binary_path} is not a macOS Mach-O executable")
    if target_os == "Linux":
        if magic != b"\x7fELF":
            raise RuntimeError(f"{binary_path} is not a Linux ELF executable")
        e_machine = struct.unpack("<H", hdr[18:20])[0]
        want_m = 183 if target_arch in ("aarch64", "arm64") else 62
        if e_machine != want_m:
            raise RuntimeError(f"{binary_path} ELF machine {e_machine} != target {target_arch}")


def dir_size_bytes(path: str) -> int:
    total = 0
    if not os.path.exists(path):
        return 0
    if os.path.isfile(path) or os.path.islink(path):
        try:
            return os.lstat(path).st_size
        except OSError:
            return 0
    for dirpath, _dirnames, filenames in os.walk(path):
        for fn in filenames:
            try:
                total += os.lstat(os.path.join(dirpath, fn)).st_size
            except OSError:
                pass
    return total


# --- Live HTTP state & safety gate -------------------------------------------

def fetch_json(url: str, timeout: float = 2.0) -> Tuple[Optional[int], Any, str]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            return resp.status, json.loads(raw), ""
    except urllib.error.HTTPError as exc:
        return exc.code, None, f"HTTP {exc.code}"
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        return None, None, str(exc)


def read_current_bundle_manifest(prefix: str) -> Tuple[str, Optional[Dict[str, Any]]]:
    cur_link = os.path.join(prefix, "current")
    if not os.path.lexists(cur_link):
        return "", None
    target = os.path.realpath(cur_link)
    manifest_path = os.path.join(target, "bundle_manifest.json")
    if not os.path.isfile(manifest_path):
        return target, None
    try:
        with open(manifest_path, encoding="utf-8") as f:
            data = json.load(f)
        return target, data if isinstance(data, dict) else None
    except (OSError, ValueError):
        return target, None


def service_runtime_state(user: str) -> Dict[str, Any]:
    sysname = host_os()
    if sysname == "Darwin":
        try:
            uid = user_uid(user)
        except KeyError:
            return {"manager": "launchd-agent", "aqua_session": False, "loaded": False, "running": False, "pid": None}
        gui = run_cmd(["launchctl", "print", f"gui/{uid}"])
        aqua_active = gui.returncode == 0
        if not aqua_active:
            return {"manager": "launchd-agent", "aqua_session": False, "loaded": False, "running": False, "pid": None}
        svc = run_cmd(["launchctl", "print", f"gui/{uid}/{LABEL_MACOS}"])
        if svc.returncode != 0:
            return {"manager": "launchd-agent", "aqua_session": True, "loaded": False, "running": False, "pid": None}
        out = svc.stdout
        pid = parse_launchctl_pid(out)
        running = ("state = running" in out) or (pid is not None and pid > 0)
        return {
            "manager": "launchd-agent",
            "aqua_session": True,
            "loaded": True,
            "running": running,
            "pid": pid,
        }
    if sysname == "Linux":
        p = run_cmd(["systemctl", "show", SYSTEMD_UNIT, "-p", "LoadState,ActiveState,MainPID"])
        kv: Dict[str, str] = {}
        for line in p.stdout.splitlines():
            if "=" in line:
                k, v = line.split("=", 1)
                kv[k.strip()] = v.strip()
        pid = int(kv["MainPID"]) if kv.get("MainPID", "").isdigit() and int(kv["MainPID"]) > 0 else None
        return {
            "manager": "systemd",
            "aqua_session": True,
            "loaded": kv.get("LoadState") == "loaded",
            "running": kv.get("ActiveState") == "active",
            "pid": pid,
        }
    return {"manager": "unknown", "aqua_session": False, "loaded": False, "running": False, "pid": None}


def evaluate_safety_gate(port: int, user: str) -> Dict[str, Any]:
    """Check whether vision_server is Match-Locked or has unsaved UI edits."""
    rt = service_runtime_state(user)
    code, state, err = fetch_json(f"http://127.0.0.1:{port}/api/state", timeout=1.5)
    if code == 200 and isinstance(state, dict):
        if state.get("match_lock") is True:
            return {
                "classification": "REFUSED",
                "code": "MATCH_LOCKED",
                "detail": "vision_server has Match Lock ON (unlock in Web UI or pass --force)",
                "runtime": rt,
                "state": state,
            }
        if state.get("unsaved_changes") is True:
            return {
                "classification": "REFUSED",
                "code": "UNSAVED_CHANGES",
                "detail": "vision_server has unsaved calibration/config changes in RAM (click Save to Mac mini or pass --force)",
                "runtime": rt,
                "state": state,
            }
        return {
            "classification": "CONFIRMED_SAFE",
            "code": "UNLOCKED_SAVED",
            "detail": "vision_server live, Match Lock OFF, no unsaved changes",
            "runtime": rt,
            "state": state,
        }
    if not rt["running"]:
        return {
            "classification": "CONFIRMED_SAFE",
            "code": "SERVICE_STOPPED",
            "detail": "vision_server service is not running",
            "runtime": rt,
            "state": None,
        }
    return {
        "classification": "UNKNOWN",
        "code": "HTTP_UNREACHABLE",
        "detail": f"vision_server service appears running (pid={rt.get('pid')}) but http://127.0.0.1:{port}/api/state failed ({err})",
        "runtime": rt,
        "state": None,
    }


def _gate_allowed(port: int, user: str, force: bool) -> Tuple[bool, Dict[str, Any]]:
    gate = evaluate_safety_gate(port, user)
    if gate["classification"] == "CONFIRMED_SAFE":
        return True, gate
    if force:
        return True, gate
    return False, gate


# --- Platform probe & hardening items ---------------------------------------

class Item(NamedTuple):
    id: str
    probe: Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]
    apply: Optional[Callable[[Dict[str, Any], Dict[str, Any]], Optional[str]]]


def _item_res(
    item_id: str,
    status: str,
    actual: Any,
    expected: Any = None,
    detail: str = "",
    fix: str = "",
) -> Dict[str, Any]:
    return {
        "id": item_id,
        "status": status,
        "actual": actual,
        "expected": expected,
        "detail": detail,
        "fix": fix,
    }


def build_macos_ctx(req: Dict[str, Any]) -> Dict[str, Any]:
    pm = run_cmd(["pmset", "-g"])
    hp = run_cmd(["networksetup", "-listallhardwareports"])
    ns = run_cmd(["networksetup", "-listallnetworkservices"])
    iface = validate_interface(req.get("interface") or "Ethernet")
    ni = run_cmd(["networksetup", "-getinfo", iface])
    ports = parse_hardware_ports(hp.stdout)
    return {
        "pmset": parse_pmset_g(pm.stdout),
        "hwports": ports,
        "wifi_dev": ports.get("Wi-Fi", ""),
        "services": parse_network_services(ns.stdout),
        "eth_info": parse_networksetup_getinfo(ni.stdout) if ni.returncode == 0 else None,
        "user": resolve_vision_user(req),
        "prefix": validate_prefix(req.get("prefix") or "/opt/frc-vision"),
    }


def _mac_probe_platform(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    arch = host_arch()
    sv = run_cmd(["sw_vers", "-productVersion"])
    ver_str = sv.stdout.strip()
    parsed = parse_macos_version(ver_str)
    if parsed is None:
        return _item_res("platform.os", "fail", f"{arch} macOS {ver_str or 'unknown'}", ">= 13.4")
    if parsed < (13, 4):
        return _item_res("platform.os", "fail", f"{arch} macOS {ver_str}", "arm64 macOS >= 13.4")
    if arch != "arm64":
        return _item_res("platform.os", "warn", f"{arch} macOS {ver_str}", "arm64 macOS >= 13.4",
                         "Apple Silicon (arm64) recommended for Metal AprilTag detector")
    return _item_res("platform.os", "ok", f"{arch} macOS {ver_str}", "arm64 macOS >= 13.4")


def _probe_disk(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    min_gib = int(req.get("min_free_gib") or 30)
    df = run_cmd(["df", "-k", "/"])
    free_gib = parse_df_free_gib(df.stdout)
    if free_gib is None:
        return _item_res("disk.free_gib", "warn", "unknown", f">= {min_gib} GiB")
    if free_gib < 10:
        return _item_res("disk.free_gib", "fail", f"{free_gib} GiB", f">= {min_gib} GiB",
                         "critically low free disk space", "run: ./vision clean")
    if free_gib < min_gib:
        return _item_res("disk.free_gib", "warn", f"{free_gib} GiB", f">= {min_gib} GiB",
                         "below recommended headroom", "run: ./vision clean")
    return _item_res("disk.free_gib", "ok", f"{free_gib} GiB", f">= {min_gib} GiB")


def _mac_probe_clt(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    p = run_cmd(["xcode-select", "-p"])
    if p.returncode != 0 or not p.stdout.strip():
        return _item_res("macos.clt", "fail", "missing", "Xcode Command Line Tools",
                         fix="run: ./vision provision (or xcode-select --install)")
    return _item_res("macos.clt", "ok", p.stdout.strip())


def _mac_probe_filevault(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    p = run_cmd(["fdesetup", "status"])
    st = (p.stdout or p.stderr).strip()
    if st == "FileVault is Off.":
        return _item_res("macos.filevault", "ok", st, "FileVault is Off.")
    return _item_res(
        "macos.filevault",
        "fail",
        st or "unknown",
        "FileVault is Off.",
        "FileVault blocks headless boot after power loss",
        "System Settings > Privacy & Security > FileVault > Turn Off, decrypt, reboot",
    )


def _mac_probe_autologin(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    user = ctx["user"]
    p = run_cmd(["defaults", "read", "/Library/Preferences/com.apple.loginwindow", "autoLoginUser"])
    actual = p.stdout.strip() if p.returncode == 0 else ""
    if actual == user:
        return _item_res("macos.autologin", "ok", actual, user)
    return _item_res(
        "macos.autologin",
        "warn",
        actual or "disabled",
        user,
        "AVFoundation USB camera access requires an Aqua GUI session via Auto-Login",
        f"System Settings > Users & Groups > Automatically log in as: {user}",
    )


def _mac_probe_account(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    user = ctx["user"]
    if run_cmd(["id", "-u", user]).returncode != 0:
        return _item_res("account.single", "fail", f"missing user {user}", user)
    ds = run_cmd(["dscl", ".", "list", "/Users", "UniqueID"])
    accts: List[str] = []
    for line in ds.stdout.splitlines():
        parts = line.split()
        if len(parts) == 2 and parts[1].isdigit():
            uid = int(parts[1])
            if 500 <= uid < 65534 and not parts[0].startswith("_"):
                accts.append(parts[0])
    if len(accts) > 1:
        return _item_res("account.single", "warn", ", ".join(accts), "1 interactive account",
                         "keeping the competition Mac mini single-account also prepares it for talOS")
    return _item_res("account.single", "ok", accts[0] if accts else user, "1 interactive account")


def _mac_probe_pmset(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    pm = ctx["pmset"]
    mismatches: List[str] = []
    for k, want in PMSET_REQUIRED:
        have = pm.get(k, "unset")
        if have != want:
            mismatches.append(f"{k}={have} (want {want})")
    if "powermode" in pm:
        if pm["powermode"] == "1":
            mismatches.append("powermode=1 (Low Power Mode active, want 0)")
    elif "lowpowermode" in pm and pm["lowpowermode"] != "0":
        mismatches.append(f"lowpowermode={pm['lowpowermode']} (want 0)")
    if mismatches:
        return _item_res("macos.pmset", "fail", "; ".join(mismatches), "deterministic AC power",
                         fix="run: ./vision provision")
    return _item_res("macos.pmset", "ok", "all deterministic AC settings active")


def _mac_apply_pmset(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    argv = ["pmset", "-a"]
    for k, v in PMSET_REQUIRED:
        argv.extend([k, v])
    argv.extend(["lowpowermode", "0"])
    p = run_cmd(argv)
    if p.returncode != 0:
        return f"pmset failed: {p.stderr.strip()}"
    return None


def _mac_probe_software_update(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    bad_req: List[str] = []
    bad_rec: List[str] = []
    for k in SU_REQUIRED_OFF:
        p = run_cmd(["defaults", "read", SU_PREFS, k])
        val = p.stdout.strip() if p.returncode == 0 else "unset"
        if val != "0":
            bad_req.append(f"{k}={val}")
    for k in SU_RECOMMENDED_OFF:
        p = run_cmd(["defaults", "read", SU_PREFS, k])
        val = p.stdout.strip() if p.returncode == 0 else "unset"
        if val != "0":
            bad_rec.append(f"{k}={val}")
    if bad_req:
        return _item_res("macos.software_update", "fail", ", ".join(bad_req + bad_rec), "all 0",
                         fix="run: ./vision provision")
    if bad_rec:
        return _item_res("macos.software_update", "warn", ", ".join(bad_rec), "all 0",
                         fix="run: ./vision provision")
    return _item_res("macos.software_update", "ok", "all disabled (0)")


def _mac_apply_software_update(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    for k in SU_REQUIRED_OFF + SU_RECOMMENDED_OFF:
        p = run_cmd(["defaults", "write", SU_PREFS, k, "-bool", "false"])
        if p.returncode != 0:
            return f"defaults write SoftwareUpdate {k} failed: {p.stderr.strip()}"
    return None


def _mac_probe_apfs_bg(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    notes: List[str] = []
    fix_parts: List[str] = []
    md = run_cmd(["mdutil", "-s", "/"])
    if "Indexing enabled" in (md.stdout + md.stderr):
        notes.append("Spotlight indexing enabled")
        fix_parts.append("run: ./vision provision")
    tm_auto = run_cmd(["defaults", "read", "/Library/Preferences/com.apple.TimeMachine", "AutoBackup"])
    if tm_auto.returncode == 0 and tm_auto.stdout.strip() != "0":
        notes.append(f"Time Machine AutoBackup={tm_auto.stdout.strip()}")
        if "run: ./vision provision" not in fix_parts:
            fix_parts.append("run: ./vision provision")
    tm_snaps = run_cmd(["tmutil", "listlocalsnapshots", "/"])
    snaps = [ln.strip() for ln in tm_snaps.stdout.splitlines() if ln.strip().startswith("com.apple.")]
    if snaps:
        notes.append(f"{len(snaps)} APFS local snapshot(s)")
        fix_parts.append("sudo tmutil deletelocalsnapshots /")
    if notes:
        return _item_res("macos.apfs_background", "warn", "; ".join(notes),
                         "Spotlight off, Time Machine off, 0 snapshots",
                         fix="; ".join(fix_parts))
    return _item_res("macos.apfs_background", "ok", "Spotlight off, Time Machine off, 0 snapshots")


def _mac_apply_apfs_bg(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    errs: List[str] = []
    if shutil.which("mdutil"):
        p = run_cmd(["mdutil", "-i", "off", "/"])
        if p.returncode != 0:
            errs.append(f"mdutil -i off / failed: {(p.stderr or p.stdout).strip()}")
    if shutil.which("tmutil"):
        p = run_cmd(["tmutil", "disable"])
        if p.returncode != 0:
            errs.append(f"tmutil disable failed: {(p.stderr or p.stdout).strip()}")
    return "; ".join(errs) if errs else None


def _mac_probe_user_prefs(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    user = ctx["user"]
    home = user_home_dir(user)
    if current_user_name() == user:
        an = run_cmd(["defaults", "read", "-g", "NSAppSleepDisabled"])
        cr = run_cmd(["defaults", "read", "com.apple.CrashReporter", "DialogType"])
    else:
        an = run_cmd(["defaults", "read", os.path.join(home, "Library/Preferences/.GlobalPreferences"), "NSAppSleepDisabled"])
        cr = run_cmd(["defaults", "read", os.path.join(home, "Library/Preferences/com.apple.CrashReporter"), "DialogType"])
    an_v = an.stdout.strip() if an.returncode == 0 else "unset"
    cr_v = cr.stdout.strip() if cr.returncode == 0 else "unset"
    bad: List[str] = []
    if an_v != "1":
        bad.append(f"NSAppSleepDisabled={an_v}")
    if cr_v != "none":
        bad.append(f"CrashReporter={cr_v}")
    if bad:
        return _item_res("macos.user_prefs", "warn", ", ".join(bad),
                         "NSAppSleepDisabled=1, CrashReporter=none",
                         fix="run: ./vision provision")
    return _item_res("macos.user_prefs", "ok", "App Nap off, CrashReporter none")


def _mac_apply_user_prefs(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    user = ctx["user"]
    p1 = run_as_user(user, ["defaults", "write", "-g", "NSAppSleepDisabled", "-bool", "true"])
    if p1.returncode != 0:
        return f"NSAppSleepDisabled failed: {p1.stderr.strip()}"
    p2 = run_as_user(user, ["defaults", "write", "com.apple.CrashReporter", "DialogType", "none"])
    if p2.returncode != 0:
        return f"CrashReporter DialogType failed: {p2.stderr.strip()}"
    return None


def _mac_probe_ssh(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    lc = run_cmd(["launchctl", "print", "system/com.openssh.sshd"])
    if lc.returncode != 0:
        return _item_res("ssh.remote_login", "fail", "disabled", "enabled",
                         fix="System Settings > General > Sharing > Remote Login")
    home = user_home_dir(ctx["user"])
    ak = os.path.join(home, ".ssh", "authorized_keys")
    if not os.path.isfile(ak) or os.path.getsize(ak) == 0:
        return _item_res("ssh.remote_login", "warn", "sshd on, no authorized_keys", "sshd on + key",
                         fix="run: ./vision provision")
    return _item_res("ssh.remote_login", "ok", f"sshd on ({ak})")


def _apply_authorized_key(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    pubkey = (req.get("ssh_public_key") or "").strip()
    if not pubkey:
        return None
    if "\n" in pubkey or "\r" in pubkey:
        return "refusing multi-line ssh_public_key"
    user = ctx["user"]
    home = user_home_dir(user)
    ssh_dir = os.path.join(home, ".ssh")
    ak = os.path.join(ssh_dir, "authorized_keys")
    os.makedirs(ssh_dir, mode=0o700, exist_ok=True)
    existing = ""
    if os.path.isfile(ak):
        with open(ak, encoding="utf-8") as f:
            existing = f.read()
    if pubkey not in [ln.strip() for ln in existing.splitlines()]:
        with open(ak, "a", encoding="utf-8") as f:
            if existing and not existing.endswith("\n"):
                f.write("\n")
            f.write(pubkey + "\n")
    os.chmod(ssh_dir, 0o700)
    os.chmod(ak, 0o600)
    grp_name = user_primary_group(user)
    if current_user_name() == "root":
        run_cmd(["chown", "-R", f"{user}:{grp_name}", ssh_dir])
    return None


def _wifi_ssh_is_active(wifi_dev: str, req: Optional[Dict[str, Any]] = None) -> bool:
    raw = str((req or {}).get("ssh_connection") or "") or os.environ.get("SSH_CONNECTION", "")
    conn = raw.split()
    if len(conn) < 3 or not wifi_dev:
        return False
    server_ip = conn[2]
    p = run_cmd(["ipconfig", "getifaddr", wifi_dev])
    wifi_ip = p.stdout.strip() if p.returncode == 0 else ""
    return bool(wifi_ip and wifi_ip == server_ip)


def _mac_probe_radios(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    strict = bool(req.get("competition_radios_off"))
    wifi_dev = ctx["wifi_dev"]
    issues: List[str] = []
    if wifi_dev:
        wp = run_cmd(["networksetup", "-getairportpower", wifi_dev])
        out = (wp.stdout + wp.stderr).strip()
        if ": Off" in out:
            pass
        elif ": On" in out:
            issues.append(f"Wi-Fi ({wifi_dev}) is On")
        else:
            issues.append(f"Wi-Fi ({wifi_dev}) state unreadable: {out or 'no output'}")
    bt_state = "Unknown"
    if shutil.which("blueutil", path=_with_brew_path()["PATH"]):
        bp = run_cmd(["blueutil", "--power"])
        if bp.returncode == 0:
            bt_state = "Off" if bp.stdout.strip() == "0" else ("On" if bp.stdout.strip() == "1" else "Unknown")
    else:
        sp = run_cmd(["system_profiler", "SPBluetoothDataType"])
        bt_state = parse_bluetooth_profiler(sp.stdout)
    if bt_state != "Off":
        issues.append(f"Bluetooth is {bt_state}")
    if issues:
        st = "fail" if strict else "warn"
        return _item_res("macos.radios", st, "; ".join(issues), "Wi-Fi Off, Bluetooth Off",
                         fix="run: ./vision provision --radios-off (and System Settings > Bluetooth > Off if needed)")
    return _item_res("macos.radios", "ok", "Wi-Fi Off, Bluetooth Off")


def _mac_apply_radios(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    if not req.get("competition_radios_off"):
        return None
    wifi_dev = ctx["wifi_dev"]
    if wifi_dev:
        if _wifi_ssh_is_active(wifi_dev, req):
            return (f"refusing to disable Wi-Fi ({wifi_dev}): current SSH session arrived over Wi-Fi; "
                    "connect over Ethernet first")
        p = run_cmd(["networksetup", "-setairportpower", wifi_dev, "off"])
        if p.returncode != 0:
            return f"networksetup -setairportpower {wifi_dev} off failed: {p.stderr.strip()}"
    if shutil.which("blueutil", path=_with_brew_path()["PATH"]):
        bp = run_cmd(["blueutil", "--power", "0"])
        if bp.returncode != 0:
            return f"blueutil --power 0 failed: {bp.stderr.strip()}"
    else:
        sp = run_cmd(["system_profiler", "SPBluetoothDataType"])
        bt_state = parse_bluetooth_profiler(sp.stdout)
        if bt_state != "Off":
            return (
                f"Bluetooth is {bt_state} and blueutil is not installed; "
                "turn Bluetooth Off in System Settings > Bluetooth (or install blueutil via Homebrew)"
            )
    return None


def _mac_probe_network(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    iface = req.get("interface") or "Ethernet"
    want_ip = req.get("ip") or ""
    want_mask = req.get("mask") or "255.255.255.0"
    want_router = req.get("router") or ""
    svc_state = ctx["services"].get(iface, "missing")
    want_desc = f"manual {want_ip}/{want_mask}" + (f" gw {want_router}" if want_router else "")
    if svc_state != "enabled":
        st = "fail" if want_ip else "warn"
        return _item_res("network.ethernet", st, f"{iface}: {svc_state}",
                         want_desc if want_ip else "enabled")
    info = ctx["eth_info"] or {}
    actual = f"{info.get('mode', '?')} {info.get('ip') or 'none'}/{info.get('mask') or 'none'} gw {info.get('router') or 'none'}"
    if not want_ip:
        return _item_res("network.ethernet", "info", actual)
    router_ok = (not want_router) or (info.get("router") == want_router)
    if (
        info.get("mode") == "manual"
        and info.get("ip") == want_ip
        and info.get("mask") == want_mask
        and router_ok
    ):
        return _item_res("network.ethernet", "ok", actual, want_desc)
    return _item_res("network.ethernet", "fail", actual, want_desc,
                     fix="run: ./vision provision --network")


def _mac_probe_hostname(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    want = req.get("hostname") or ""
    if not want:
        return _item_res("network.hostname", "info", "not requested")
    lh = run_cmd(["scutil", "--get", "LocalHostName"]).stdout.strip()
    hn = run_cmd(["scutil", "--get", "HostName"]).stdout.strip()
    if lh == want and hn == want:
        return _item_res("network.hostname", "ok", want, want)
    return _item_res("network.hostname", "fail",
                     f"LocalHostName={lh or 'unset'}, HostName={hn or 'unset'}",
                     want, fix="run: ./vision provision --network")


def _mac_probe_cameras(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    sp = run_cmd(["system_profiler", "SPCameraDataType"])
    cams = parse_camera_profiler(sp.stdout)
    if not cams:
        return _item_res("macos.cameras", "info", "no USB cameras detected right now")
    return _item_res("macos.cameras", "info", f"{len(cams)} camera(s): {', '.join(cams)}")


def _probe_toolchain(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    if not req.get("build_host"):
        return _item_res("build_host.toolchain", "info", "not requested")
    path_str = _with_brew_path()["PATH"]
    bazel = shutil.which("bazel", path=path_str)
    if not bazel:
        return _item_res("build_host.toolchain", "fail", "bazel/bazelisk not found",
                         "bazelisk on PATH", fix="run: ./vision provision")
    return _item_res("build_host.toolchain", "ok", f"bazel at {bazel}")


def _probe_storage(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    prefix = ctx["prefix"]
    req_dirs = [
        prefix,
        os.path.join(prefix, "bundles"),
        os.path.join(prefix, "config"),
        os.path.join(prefix, "logs"),
        os.path.join(prefix, "recordings"),
    ]
    missing = [d for d in req_dirs if not os.path.isdir(d)]
    if missing:
        return _item_res("storage.prefix", "fail", f"missing: {', '.join(missing)}", prefix,
                         fix="run: ./vision provision")
    return _item_res("storage.prefix", "ok", f"{prefix}/{{bundles,config,logs,recordings}} present", prefix)


def _apply_storage(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    prefix = ctx["prefix"]
    user = ctx["user"]
    grp_name = user_primary_group(user)
    dirs = [
        prefix,
        os.path.join(prefix, "bundles"),
        os.path.join(prefix, "config"),
        os.path.join(prefix, "logs"),
        os.path.join(prefix, "recordings"),
    ]
    for d in dirs:
        os.makedirs(d, mode=0o755, exist_ok=True)
        os.chmod(d, 0o755)
        if current_user_name() == "root":
            p = run_cmd(["chown", f"{user}:{grp_name}", d])
            if p.returncode != 0:
                return f"chown {user}:{grp_name} {d} failed: {p.stderr.strip()}"
    return None


def _linux_probe_platform(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    return _item_res("platform.os", "ok", f"Linux {host_arch()}")


def _linux_probe_unmanaged(item_id: str, note: str) -> Callable[[Dict[str, Any], Dict[str, Any]], Dict[str, Any]]:
    def _fn(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
        return _item_res(item_id, "unmanaged", note)
    return _fn


MACOS_ITEMS: List[Item] = [
    Item("platform.os", _mac_probe_platform, None),
    Item("disk.free_gib", _probe_disk, None),
    Item("macos.clt", _mac_probe_clt, None),
    Item("macos.filevault", _mac_probe_filevault, None),
    Item("macos.autologin", _mac_probe_autologin, None),
    Item("account.single", _mac_probe_account, None),
    Item("macos.pmset", _mac_probe_pmset, _mac_apply_pmset),
    Item("macos.software_update", _mac_probe_software_update, _mac_apply_software_update),
    Item("macos.apfs_background", _mac_probe_apfs_bg, _mac_apply_apfs_bg),
    Item("macos.user_prefs", _mac_probe_user_prefs, _mac_apply_user_prefs),
    Item("ssh.remote_login", _mac_probe_ssh, _apply_authorized_key),
    Item("macos.radios", _mac_probe_radios, _mac_apply_radios),
    Item("network.ethernet", _mac_probe_network, None),
    Item("network.hostname", _mac_probe_hostname, None),
    Item("storage.prefix", _probe_storage, _apply_storage),
    Item("build_host.toolchain", _probe_toolchain, None),
    Item("macos.cameras", _mac_probe_cameras, None),
]

LINUX_ITEMS: List[Item] = [
    Item("platform.os", _linux_probe_platform, None),
    Item("disk.free_gib", _probe_disk, None),
    Item("ssh.authorized_keys", _linux_probe_unmanaged("ssh.authorized_keys", "managed via apply"), _apply_authorized_key),
    Item("storage.prefix", _probe_storage, _apply_storage),
    Item("build_host.toolchain", _probe_toolchain, None),
    Item("power.management", _linux_probe_unmanaged("power.management", "not managed on Linux"), None),
    Item("network.ethernet", _linux_probe_unmanaged("network.ethernet", "not managed on Linux"), None),
]


# --- Build host bootstrap (Stage 1, non-root user TTY) -----------------------

def verb_setup_build_host(req: Dict[str, Any]) -> Dict[str, Any]:
    """Install only what standalone vision needs (Homebrew + Bazelisk on macOS)."""
    sysname = host_os()
    env = _with_brew_path()
    if sysname == "Darwin":
        if not shutil.which("brew", path=env["PATH"]):
            log("Homebrew not found; installing Homebrew (requires sudo password once)...")
            pv = run_cmd(["sudo", "-v"], timeout=None, capture=False)
            if pv.returncode != 0:
                return {"ok": False, "error": "sudo authentication failed before Homebrew install"}
            brew_url = "https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh"
            env_brew = dict(env)
            env_brew["NONINTERACTIVE"] = "1"
            p_dl = run_cmd(["curl", "-fsSL", brew_url], timeout=60.0)
            if p_dl.returncode != 0 or not p_dl.stdout:
                return {"ok": False, "error": f"failed to download Homebrew installer: {p_dl.stderr.strip()}"}
            p_ins = subprocess.run(["/bin/bash", "-c", p_dl.stdout], env=env_brew, check=False)
            if p_ins.returncode != 0:
                return {"ok": False, "error": f"Homebrew install failed (exit {p_ins.returncode})"}
            env = _with_brew_path()

        brew_bin = shutil.which("brew", path=env["PATH"])
        if not brew_bin:
            return {"ok": False, "error": "brew still not on PATH after install"}

        bazel_bin = shutil.which("bazel", path=env["PATH"])
        need_bazelisk = True
        if bazel_bin:
            try:
                real = os.path.realpath(bazel_bin)
                if "bazelisk" in os.path.basename(real):
                    need_bazelisk = False
                else:
                    with open(real, "rb") as f:
                        if b"BAZELISK_SKIP_WRAPPER" in f.read(1024 * 1024):
                            need_bazelisk = False
            except OSError:
                pass
        if need_bazelisk:
            log("installing bazelisk via Homebrew...")
            p = run_cmd([brew_bin, "install", "bazelisk"], timeout=None, env=env, capture=False)
            if p.returncode != 0:
                return {"ok": False, "error": f"brew install bazelisk failed (exit {p.returncode})"}

        return {"ok": True, "bazel": shutil.which("bazel", path=_with_brew_path()["PATH"]) or ""}

    if sysname == "Linux":
        missing = [c for c in ("git", "curl", "bazel") if not shutil.which(c, path=env["PATH"])]
        if missing:
            return {"ok": False, "error": f"missing Linux build tools: {', '.join(missing)}"}
        return {"ok": True, "bazel": shutil.which("bazel", path=env["PATH"]) or ""}

    return {"ok": False, "error": f"unsupported build host OS: {sysname}"}


# --- Probe / Apply verbs -----------------------------------------------------

def verb_probe(req: Dict[str, Any]) -> Dict[str, Any]:
    sysname = host_os()
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    user = resolve_vision_user(req)
    port = validate_port(req.get("port") or 5805, "port")
    if sysname == "Darwin":
        ctx = build_macos_ctx(req)
        items = [it.probe(req, ctx) for it in MACOS_ITEMS]
    else:
        ctx = {"user": user, "prefix": prefix}
        items = [it.probe(req, ctx) for it in LINUX_ITEMS]

    cur_target, manifest = read_current_bundle_manifest(prefix)
    gate = evaluate_safety_gate(port, user)
    fails = [i for i in items if i["status"] == "fail"]
    return {
        "ok": not fails,
        "platform": sysname,
        "arch": host_arch(),
        "items": items,
        "prefix": prefix,
        "current_bundle": cur_target,
        "bundle_manifest": manifest,
        "gate": gate,
        "runtime": gate.get("runtime"),
        "live_state": gate.get("state"),
    }


def verb_apply(req: Dict[str, Any]) -> Dict[str, Any]:
    sysname = host_os()
    if sysname == "Darwin":
        ctx = build_macos_ctx(req)
        table = MACOS_ITEMS
    else:
        ctx = {
            "user": resolve_vision_user(req),
            "prefix": validate_prefix(req.get("prefix") or "/opt/frc-vision"),
        }
        table = LINUX_ITEMS

    applied: List[str] = []
    errors: List[str] = []
    for it in table:
        if it.apply is None:
            continue
        before = it.probe(req, ctx)
        if before["status"] == "ok" and it.id not in ("ssh.remote_login", "ssh.authorized_keys"):
            continue
        err = it.apply(req, ctx)
        if err:
            errors.append(f"{it.id}: {err}")
        else:
            applied.append(it.id)

    after = verb_probe(req)
    non_net_fails = [
        i for i in after["items"]
        if i["status"] == "fail" and not i["id"].startswith("network.")
    ]
    return {
        "ok": (not errors) and (not non_net_fails),
        "platform": sysname,
        "applied": applied,
        "errors": errors,
        "items": after["items"],
        "runtime": after.get("runtime"),
    }


# --- Transactional static Ethernet + hostname (45s auto-rollback) ------------

def _net_tx_path(tx_id: str) -> str:
    if not TX_ID_RE.match(tx_id):
        raise ValueError(f"invalid tx_id {tx_id!r}")
    return os.path.join(NET_TX_DIR, f"frc_vision_net_tx_{tx_id}.pending")


def _net_ack_path(tx_id: str) -> str:
    if not TX_ID_RE.match(tx_id):
        raise ValueError(f"invalid tx_id {tx_id!r}")
    return os.path.join(NET_TX_DIR, f"frc_vision_net_tx_{tx_id}.ack")


def _setmanual_argv(iface: str, ip: str, mask: str, router: str) -> List[str]:
    argv = ["networksetup", "-setmanual", iface, ip, mask]
    if router:
        argv.append(router)
    return argv


def _restore_network_state(
    iface: str,
    prev_net: Dict[str, Any],
    prev_host: Dict[str, Any],
    restore_net: bool = True,
    restore_host: bool = True,
) -> None:
    if restore_net:
        if prev_net.get("mode") == "manual" and prev_net.get("ip"):
            run_cmd(_setmanual_argv(
                iface,
                prev_net["ip"],
                prev_net.get("mask") or "255.255.255.0",
                prev_net.get("router") or "",
            ))
        elif prev_net.get("mode") == "dhcp":
            run_cmd(["networksetup", "-setdhcp", iface])
    if restore_host:
        for k in ("ComputerName", "LocalHostName", "HostName"):
            if prev_host.get(k):
                run_cmd(["scutil", "--set", k, prev_host[k]])


def _tx_is_confirmed(token_path: str, ack_path: str, tx_id: str) -> bool:
    if not os.path.exists(token_path):
        return True
    if not ack_path or not tx_id or not os.path.lexists(ack_path):
        return False
    try:
        st = os.lstat(ack_path)
        if not stat.S_ISREG(st.st_mode):
            return False
        fd = os.open(ack_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "r", encoding="utf-8") as f:
            return f.read().strip() == tx_id
    except OSError:
        return False


def _cleanup_tx_files(token_path: str, ack_path: str = "") -> None:
    for p in (token_path, ack_path):
        if p:
            try:
                os.unlink(p)
            except OSError:
                pass


def _run_rollback_timer(token_path: str, delay_s: int) -> int:
    if not os.path.exists(token_path):
        return 0
    try:
        with open(token_path, encoding="utf-8") as f:
            st = json.load(f)
    except OSError:
        return 0
    ack_path = str(st.get("ack_path") or "")
    tx_id = str(st.get("tx_id") or "")
    deadline = time.monotonic() + max(0, delay_s)
    while True:
        if _tx_is_confirmed(token_path, ack_path, tx_id):
            _cleanup_tx_files(token_path, ack_path)
            return 0
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        time.sleep(min(0.25, rem))
    if _tx_is_confirmed(token_path, ack_path, tx_id):
        _cleanup_tx_files(token_path, ack_path)
        return 0
    _restore_network_state(st["iface"], st.get("prev_net") or {}, st.get("prev_host") or {})
    _cleanup_tx_files(token_path, ack_path)
    return 0


def _run_commit_network(token_path: str, apply_delay_s: int, rollback_timeout_s: int) -> int:
    if apply_delay_s > 0:
        time.sleep(apply_delay_s)
    if not os.path.exists(token_path):
        return 0
    try:
        with open(token_path, encoding="utf-8") as f:
            st = json.load(f)
    except OSError:
        return 0
    iface = st["iface"]
    prev_net = st.get("prev_net") or {}
    prev_host = st.get("prev_host") or {}
    want_net = st.get("want_net") or {}
    want_host = str(st.get("want_host") or "")
    ack_path = str(st.get("ack_path") or "")

    host_dirty = False
    if want_host:
        for k in ("ComputerName", "LocalHostName", "HostName"):
            p = run_cmd(["scutil", "--set", k, want_host])
            if p.returncode != 0:
                if host_dirty:
                    _restore_network_state(iface, prev_net, prev_host, restore_net=False, restore_host=True)
                _cleanup_tx_files(token_path, ack_path)
                return 1
            host_dirty = True
    if want_net.get("ip"):
        p = run_cmd(_setmanual_argv(iface, want_net["ip"], want_net["mask"], want_net.get("router") or ""))
        if p.returncode != 0:
            if host_dirty:
                _restore_network_state(iface, prev_net, prev_host, restore_net=False, restore_host=True)
            _cleanup_tx_files(token_path, ack_path)
            return 1
    return _run_rollback_timer(token_path, rollback_timeout_s)


def verb_apply_network(req: Dict[str, Any]) -> Dict[str, Any]:
    if host_os() != "Darwin":
        return {"ok": True, "unmanaged": True, "detail": "static network configuration is not managed on Linux"}

    iface = validate_interface(req.get("interface") or "Ethernet")
    want_ip = validate_ipv4_host(req["ip"], "ip") if req.get("ip") else ""
    want_mask = validate_netmask(req.get("mask") or "255.255.255.0") if want_ip else ""
    want_router = validate_ipv4_host(req["router"], "router") if (want_ip and req.get("router")) else ""
    want_host = validate_hostname(req["hostname"]) if req.get("hostname") else ""
    tx_id = str(req.get("tx_id") or "")
    timeout_s = int(req.get("rollback_timeout_s") or 45)
    if timeout_s < 1 or timeout_s > 300:
        raise ValueError(f"invalid rollback_timeout_s {timeout_s}")
    raw_delay = req.get("apply_delay_s")
    apply_delay_s = 2 if raw_delay is None else int(raw_delay)
    if apply_delay_s < 0 or apply_delay_s > 15:
        raise ValueError(f"invalid apply_delay_s {apply_delay_s}")
    token_path = _net_tx_path(tx_id)
    ack_path = _net_ack_path(tx_id)

    svcs = parse_network_services(run_cmd(["networksetup", "-listallnetworkservices"]).stdout)
    if want_ip and svcs.get(iface) != "enabled":
        return {"ok": False, "error": f"network service {iface!r} is {svcs.get(iface, 'missing')}"}

    prev_net = parse_networksetup_getinfo(run_cmd(["networksetup", "-getinfo", iface]).stdout)
    prev_host = {
        "ComputerName": run_cmd(["scutil", "--get", "ComputerName"]).stdout.strip(),
        "LocalHostName": run_cmd(["scutil", "--get", "LocalHostName"]).stdout.strip(),
        "HostName": run_cmd(["scutil", "--get", "HostName"]).stdout.strip(),
    }

    already_ok = True
    router_ok = (not want_router) or (prev_net["router"] == want_router)
    if want_ip and not (
        prev_net["mode"] == "manual"
        and prev_net["ip"] == want_ip
        and prev_net["mask"] == want_mask
        and router_ok
    ):
        already_ok = False
    if want_host and not (prev_host["LocalHostName"] == want_host and prev_host["HostName"] == want_host):
        already_ok = False
    if already_ok:
        return {"ok": True, "changed": False, "tx_id": tx_id, "previous": prev_net}

    flags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
    fd_ack = os.open(ack_path, flags, 0o600)
    os.close(fd_ack)
    if current_user_name() == "root":
        user = resolve_vision_user(req)
        grp_name = user_primary_group(user)
        p_ch = run_cmd(["chown", f"{user}:{grp_name}", ack_path])
        if p_ch.returncode != 0:
            _cleanup_tx_files("", ack_path)
            return {"ok": False, "error": f"chown {ack_path} failed: {p_ch.stderr.strip()}"}

    try:
        fd = os.open(token_path, flags, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({
                "tx_id": tx_id,
                "ack_path": ack_path,
                "iface": iface,
                "prev_net": prev_net,
                "prev_host": prev_host,
                "want_net": {"ip": want_ip, "mask": want_mask, "router": want_router},
                "want_host": want_host,
            }, f)
    except Exception:
        _cleanup_tx_files(token_path, ack_path)
        raise

    if apply_delay_s > 0:
        if not req.get("no_rollback_timer"):
            subprocess.Popen(
                [
                    sys.executable,
                    os.path.realpath(__file__),
                    "_commit-network",
                    token_path,
                    str(apply_delay_s),
                    str(timeout_s),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                start_new_session=True,
            )
        return {
            "ok": True,
            "changed": True,
            "deferred": True,
            "apply_delay_s": apply_delay_s,
            "tx_id": tx_id,
            "rollback_timeout_s": timeout_s,
            "previous": prev_net,
            "requested": {"iface": iface, "ip": want_ip, "mask": want_mask, "router": want_router, "hostname": want_host},
        }

    timer_proc = None
    if not req.get("no_rollback_timer"):
        timer_proc = subprocess.Popen(
            [sys.executable, os.path.realpath(__file__), "_rollback-network", token_path, str(timeout_s)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,
        )

    def _abort_tx(err_msg: str, host_dirty: bool) -> Dict[str, Any]:
        _cleanup_tx_files(token_path, ack_path)
        if timer_proc is not None:
            try:
                timer_proc.terminate()
            except OSError:
                pass
        if host_dirty:
            _restore_network_state(iface, prev_net, prev_host, restore_net=False, restore_host=True)
        return {"ok": False, "error": err_msg}

    host_dirty = False
    if want_host:
        for k in ("ComputerName", "LocalHostName", "HostName"):
            p = run_cmd(["scutil", "--set", k, want_host])
            if p.returncode != 0:
                return _abort_tx(f"scutil --set {k} failed: {p.stderr.strip()}", host_dirty)
            host_dirty = True
    if want_ip:
        p = run_cmd(_setmanual_argv(iface, want_ip, want_mask, want_router))
        if p.returncode != 0:
            return _abort_tx(f"networksetup -setmanual failed: {p.stderr.strip()}", host_dirty)

    return {
        "ok": True,
        "changed": True,
        "deferred": False,
        "apply_delay_s": 0,
        "tx_id": tx_id,
        "rollback_timeout_s": timeout_s,
        "previous": prev_net,
        "requested": {"iface": iface, "ip": want_ip, "mask": want_mask, "router": want_router, "hostname": want_host},
    }


def verb_confirm_network(req: Dict[str, Any]) -> Dict[str, Any]:
    """Confirm a pending network transaction without requiring root/sudo."""
    tx_id = str(req.get("tx_id") or "")
    token_path = _net_tx_path(tx_id)
    ack_path = _net_ack_path(tx_id)
    iface = validate_interface(req.get("interface") or "Ethernet")
    actual = parse_networksetup_getinfo(run_cmd(["networksetup", "-getinfo", iface]).stdout)
    if not (os.path.lexists(token_path) and os.path.lexists(ack_path)):
        return {
            "ok": False,
            "confirmed": False,
            "error": f"transaction {tx_id} is not pending (unknown or already rolled back)",
            "actual": actual,
        }
    want_ip = str(req.get("ip") or "")
    if want_ip and (actual.get("mode") != "manual" or actual.get("ip") != want_ip):
        return {
            "ok": False,
            "confirmed": False,
            "error": f"{iface} is {actual.get('mode')!r} {actual.get('ip')!r}, not manual {want_ip!r}",
            "actual": actual,
        }
    want_host = str(req.get("hostname") or "")
    if want_host:
        lh = run_cmd(["scutil", "--get", "LocalHostName"]).stdout.strip()
        hn = run_cmd(["scutil", "--get", "HostName"]).stdout.strip()
        if lh != want_host or hn != want_host:
            return {
                "ok": False,
                "confirmed": False,
                "error": f"hostname is LocalHostName={lh!r}, HostName={hn!r}, not {want_host!r}",
                "actual": actual,
            }
    st = os.lstat(ack_path)
    if not stat.S_ISREG(st.st_mode):
        return {"ok": False, "confirmed": False, "error": f"refusing non-regular ack file {ack_path}"}
    fd = os.open(ack_path, os.O_WRONLY | os.O_TRUNC | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(tx_id + "\n")
        f.flush()
        os.fsync(f.fileno())
    return {"ok": True, "confirmed": True, "tx_id": tx_id, "actual": actual}


# --- Atomic bundle assembly, codesigning, install, rollback ------------------

def _atomic_symlink(target: str, link_path: str) -> None:
    parent = os.path.dirname(link_path)
    tmp_link = os.path.join(parent, f".{os.path.basename(link_path)}.tmp.{secrets.token_hex(6)}")
    try:
        os.symlink(target, tmp_link)
        os.replace(tmp_link, link_path)
    except Exception:
        try:
            os.unlink(tmp_link)
        except OSError:
            pass
        raise


def _make_readonly_tree(root_dir: str) -> None:
    for dirpath, dirnames, filenames in os.walk(root_dir):
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            if not os.path.islink(p):
                mode = stat.S_IMODE(os.lstat(p).st_mode)
                os.chmod(p, mode & ~0o222)
        for dn in dirnames:
            p = os.path.join(dirpath, dn)
            if not os.path.islink(p):
                mode = stat.S_IMODE(os.lstat(p).st_mode)
                os.chmod(p, mode & ~0o222)
    mode = stat.S_IMODE(os.lstat(root_dir).st_mode)
    os.chmod(root_dir, mode & ~0o222)


def _rmtree_readonly(path: str) -> None:
    if not os.path.lexists(path):
        return
    if os.path.islink(path) or os.path.isfile(path):
        os.unlink(path)
        return
    for dirpath, dirnames, filenames in os.walk(path, topdown=True):
        try:
            os.chmod(dirpath, stat.S_IMODE(os.lstat(dirpath).st_mode) | 0o700)
        except OSError:
            pass
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            if not os.path.islink(p):
                try:
                    os.chmod(p, stat.S_IMODE(os.lstat(p).st_mode) | 0o600)
                except OSError:
                    pass
    shutil.rmtree(path)


def _render_run_sh(
    prefix: str,
    port: int,
    layout: str,
    nt_team: Optional[int],
    nt_host: str,
    nt_port: int,
) -> str:
    args = [
        '"$DIR/vision_server"',
        "--live",
        "--port", str(port),
        "--web-dir", '"$DIR/web/dist"',
        "--layout", f'"$DIR/layouts/{layout}"',
        "--config", f'"{prefix}/config/vision_config.json"',
        "--record-dir", f'"{prefix}/recordings"',
        "--nt-port", str(nt_port),
    ]
    if nt_host:
        args.extend(["--nt-host", f'"{nt_host}"'])
    elif nt_team is not None:
        args.extend(["--nt-team", str(nt_team)])
    args.append('"$@"')
    joined = " \\\n  ".join(args)
    return (
        "#!/usr/bin/env bash\n"
        "# Managed by vision deploy (immutable bundle launcher).\n"
        "set -euo pipefail\n"
        'DIR="$(cd "$(dirname "$0")" && pwd -P)"\n'
        f"exec {joined}\n"
    )


def _codesign_macos_binary(binary_path: str, sign_identity: str) -> Tuple[Optional[str], str]:
    """Sign binary on macOS offline (never --timestamp, which fails without internet).

    When Hardened Runtime (`--options runtime`) is enabled for a real signing
    identity, embeds the `com.apple.security.device.camera` entitlement so macOS
    TCC / AVFoundation allows live USB camera capture.
    """
    if host_os() != "Darwin":
        return None, ""
    if not shutil.which("codesign"):
        return None, "codesign unavailable"
    ent_path = ""
    try:
        if sign_identity and sign_identity != "-":
            fd, ent_path = tempfile.mkstemp(prefix="vision-ent-", suffix=".plist")
            with os.fdopen(fd, "wb") as ef:
                plistlib.dump({"com.apple.security.device.camera": True}, ef, fmt=plistlib.FMT_XML)
            argv = [
                "codesign", "--force", "--options", "runtime",
                "--entitlements", ent_path,
                "--sign", sign_identity, binary_path,
            ]
            used = sign_identity
        else:
            argv = ["codesign", "--force", "--identifier", BUNDLE_IDENTIFIER, "--sign", "-", binary_path]
            used = f"ad-hoc ({BUNDLE_IDENTIFIER})"
        p = run_cmd(argv, timeout=30.0)
        if p.returncode != 0:
            return f"codesign failed ({used}): {(p.stderr or p.stdout).strip()}", used
        v = run_cmd(["codesign", "--verify", "--verbose=1", binary_path], timeout=30.0)
        if v.returncode != 0:
            return f"codesign verify failed: {(v.stderr or v.stdout).strip()}", used
        return None, used
    finally:
        if ent_path:
            try:
                os.unlink(ent_path)
            except OSError:
                pass


def _install_bundle_from_parts(
    prefix: str,
    user: str,
    port: int,
    binary_src: str,
    web_dist_src: str,
    layouts_src_dir: str,
    layout_name: str,
    nt_team: Optional[int],
    nt_host: str,
    nt_port: int,
    sign_identity: str,
    git_revision: str,
    git_dirty: bool,
    gpu_apriltags_revision: str,
    force: bool,
) -> Dict[str, Any]:
    prefix = validate_prefix(prefix)
    layout_name = validate_layout_name(layout_name)
    sign_identity = validate_sign_identity(sign_identity)
    nt_team = validate_team(nt_team)
    if nt_host:
        nt_host = validate_ipv4_host(nt_host, "nt_host")
    nt_port = validate_port(nt_port, "nt_port")
    port = validate_port(port, "port")

    # 1. Verify inputs before touching <prefix>.
    check_binary_arch(binary_src, host_os(), host_arch())
    if not os.path.isfile(os.path.join(web_dist_src, "index.html")):
        return {"ok": False, "error": f"web/dist/index.html missing in {web_dist_src}"}
    layout_src = os.path.join(layouts_src_dir, layout_name)
    if not os.path.isfile(layout_src):
        return {"ok": False, "error": f"field layout {layout_name!r} missing in {layouts_src_dir}"}

    # 2. Re-check safety gate before mutating <prefix>/current.
    allowed, gate = _gate_allowed(port, user, force)
    if not allowed:
        return {
            "ok": False,
            "gate": gate,
            "error": f"REFUSED install (safety gate): {gate['code']} ({gate.get('detail', '')})",
        }

    for d in (
        prefix,
        os.path.join(prefix, "bundles"),
        os.path.join(prefix, "config"),
        os.path.join(prefix, "logs"),
        os.path.join(prefix, "recordings"),
    ):
        os.makedirs(d, mode=0o755, exist_ok=True)

    rev_short = re.sub(r"[^a-zA-Z0-9]", "", git_revision)[:12] or "nogit"
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    bundle_id = f"{stamp}-{rev_short}"
    bundle_dir = os.path.join(prefix, "bundles", bundle_id)
    if os.path.exists(bundle_dir):
        bundle_id = f"{stamp}-{rev_short}-{secrets.token_hex(2)}"
        bundle_dir = os.path.join(prefix, "bundles", bundle_id)

    try:
        os.makedirs(os.path.join(bundle_dir, "layouts"), mode=0o755)
        bin_dst = os.path.join(bundle_dir, "vision_server")
        shutil.copy2(binary_src, bin_dst)
        os.chmod(bin_dst, 0o755)

        sign_err, sign_used = _codesign_macos_binary(bin_dst, sign_identity)
        if sign_err:
            raise RuntimeError(sign_err)

        web_dst = os.path.join(bundle_dir, "web", "dist")
        shutil.copytree(web_dist_src, web_dst)

        for entry in sorted(os.listdir(layouts_src_dir)):
            if entry.endswith(".json"):
                src = os.path.join(layouts_src_dir, entry)
                if os.path.isfile(src):
                    shutil.copy2(src, os.path.join(bundle_dir, "layouts", entry))

        run_sh_path = os.path.join(bundle_dir, "run.sh")
        with open(run_sh_path, "w", encoding="utf-8") as f:
            f.write(_render_run_sh(prefix, port, layout_name, nt_team, nt_host, nt_port))
        os.chmod(run_sh_path, 0o755)

        # Warm-up & self-check: run --help from final path so macOS pays its
        # first-exec charge outside LaunchAgent startup and proves binary runs.
        probe = run_cmd([bin_dst, "--help"], timeout=15.0)
        if probe.returncode != 0:
            raise RuntimeError(
                f"installed binary self-check (--help) failed (exit {probe.returncode}): "
                f"{(probe.stderr or probe.stdout).strip()}"
            )

        bin_sha = sha256_file(bin_dst)
        web_sha = sha256_tree(web_dst)
        manifest = {
            "bundle_id": bundle_id,
            "git_revision": git_revision,
            "git_dirty": bool(git_dirty),
            "gpu_apriltags_revision": gpu_apriltags_revision,
            "binary_sha256": bin_sha,
            "web_sha256": web_sha,
            "os": host_os(),
            "arch": host_arch(),
            "port": port,
            "layout": layout_name,
            "nt_team": nt_team,
            "nt_host": nt_host,
            "nt_port": nt_port,
            "sign_identity": sign_used,
            "installed_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        with open(os.path.join(bundle_dir, "bundle_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
            f.write("\n")

        _make_readonly_tree(bundle_dir)
        run_cmd(["sync"], timeout=15.0)

        # Atomic previous/current swap.
        cur_link = os.path.join(prefix, "current")
        prev_link = os.path.join(prefix, "previous")
        old_target = ""
        if os.path.lexists(cur_link):
            old_target = os.readlink(cur_link) if os.path.islink(cur_link) else os.path.realpath(cur_link)
            if old_target and os.path.exists(os.path.join(prefix, old_target) if not os.path.isabs(old_target) else old_target):
                _atomic_symlink(old_target, prev_link)
        _atomic_symlink(os.path.join("bundles", bundle_id), cur_link)

        return {
            "ok": True,
            "bundle_id": bundle_id,
            "bundle_path": bundle_dir,
            "manifest": manifest,
            "previous": old_target,
            "sign_used": sign_used,
        }
    except Exception as exc:
        _rmtree_readonly(bundle_dir)
        return {"ok": False, "error": str(exc)}


def verb_install(req: Dict[str, Any]) -> Dict[str, Any]:
    """Install a staged push-mode bundle (binary + web/dist + layouts) into <prefix>."""
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    user = resolve_vision_user(req)
    stage_abs = _resolve_home_rel(str(req.get("stage_rel") or ""), "stage_rel")
    cleanup = True if req.get("cleanup_stage") is None else bool(req.get("cleanup_stage"))
    try:
        return _install_bundle_from_parts(
            prefix=prefix,
            user=user,
            port=validate_port(req.get("port") or 5805, "port"),
            binary_src=os.path.join(stage_abs, "vision_server"),
            web_dist_src=os.path.join(stage_abs, "web", "dist"),
            layouts_src_dir=os.path.join(stage_abs, "layouts"),
            layout_name=str(req.get("layout") or "2026-rebuilt-welded.json"),
            nt_team=req.get("nt_team"),
            nt_host=str(req.get("nt_host") or ""),
            nt_port=validate_port(req.get("nt_port") or 5810, "nt_port"),
            sign_identity=str(req.get("sign_identity") or ""),
            git_revision=str(req.get("git_revision") or ""),
            git_dirty=bool(req.get("git_dirty")),
            gpu_apriltags_revision=str(req.get("gpu_apriltags_revision") or ""),
            force=bool(req.get("force")),
        )
    finally:
        if cleanup and os.path.isdir(stage_abs):
            shutil.rmtree(stage_abs, ignore_errors=True)


def verb_remote_build(req: Dict[str, Any]) -> Dict[str, Any]:
    """Build //server:vision_server natively on the host with capped disk cache, optionally install."""
    build_root = _resolve_home_rel(".cache/frc-vision-remote-build", "build_root")
    repo_name = str(req.get("repo_name") or "vision")
    if not SAFE_PATH_RE.match(repo_name) or "/" in repo_name or ".." in repo_name:
        raise ValueError(f"invalid repo_name {repo_name!r}")
    repo_dir = os.path.join(build_root, repo_name)
    if not os.path.isdir(repo_dir):
        return {"ok": False, "error": f"synced vision repo not found at {repo_dir}"}

    disk_cache = _resolve_home_rel(".cache/frc-vision-bazel-disk", "disk_cache")
    os.makedirs(disk_cache, exist_ok=True)
    max_gb = int(req.get("disk_cache_max_gb") or 20)
    if max_gb < 2 or max_gb > 500:
        raise ValueError(f"invalid disk_cache_max_gb {max_gb}")

    env = _with_brew_path()
    bazel_bin = shutil.which("bazel", path=env["PATH"])
    if not bazel_bin:
        return {"ok": False, "error": "bazel/bazelisk not found on PATH; run ./vision provision first"}

    base_flags = [
        f"--disk_cache={disk_cache}",
        f"--experimental_disk_cache_gc_max_size={max_gb}G",
        "-c", "opt",
    ]

    log("building //server:vision_server (-c opt) on target host...")
    p = run_cmd([bazel_bin, "build"] + base_flags + ["//server:vision_server"],
                timeout=None, env=env, cwd=repo_dir, capture=False)
    if p.returncode != 0:
        return {"ok": False, "error": f"bazel build //server:vision_server failed (exit {p.returncode})"}

    if req.get("verify_nofetch"):
        log("verifying offline --nofetch rebuild...")
        p2 = run_cmd([bazel_bin, "build", "--nofetch"] + base_flags + ["//server:vision_server"],
                     timeout=None, env=env, cwd=repo_dir, capture=False)
        if p2.returncode != 0:
            return {"ok": False, "error": f"offline --nofetch build failed (exit {p2.returncode})"}

    bin_path = os.path.join(repo_dir, "bazel-bin", "server", "vision_server")
    if not os.path.isfile(bin_path):
        return {"ok": False, "error": f"built binary missing at {bin_path}"}

    if not req.get("install", False):
        return {"ok": True, "binary_path": bin_path, "installed": False}

    web_dist = os.path.join(repo_dir, "web", "dist")
    layouts_dir = os.path.join(repo_dir, "core", "data")
    inst = _install_bundle_from_parts(
        prefix=validate_prefix(req.get("prefix") or "/opt/frc-vision"),
        user=resolve_vision_user(req),
        port=validate_port(req.get("port") or 5805, "port"),
        binary_src=bin_path,
        web_dist_src=web_dist,
        layouts_src_dir=layouts_dir,
        layout_name=str(req.get("layout") or "2026-rebuilt-welded.json"),
        nt_team=req.get("nt_team"),
        nt_host=str(req.get("nt_host") or ""),
        nt_port=validate_port(req.get("nt_port") or 5810, "nt_port"),
        sign_identity=str(req.get("sign_identity") or ""),
        git_revision=str(req.get("git_revision") or ""),
        git_dirty=bool(req.get("git_dirty")),
        gpu_apriltags_revision=str(req.get("gpu_apriltags_revision") or ""),
        force=bool(req.get("force")),
    )
    inst["installed"] = bool(inst.get("ok"))
    return inst


def verb_rollback(req: Dict[str, Any]) -> Dict[str, Any]:
    """Atomically swap current and previous bundles after verifying previous."""
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    user = resolve_vision_user(req)
    port = validate_port(req.get("port") or 5805, "port")
    force = bool(req.get("force"))

    allowed, gate = _gate_allowed(port, user, force)
    if not allowed:
        return {
            "ok": False,
            "gate": gate,
            "error": f"REFUSED rollback (safety gate): {gate['code']} ({gate.get('detail', '')})",
        }

    cur_link = os.path.join(prefix, "current")
    prev_link = os.path.join(prefix, "previous")
    if not os.path.lexists(cur_link) or not os.path.lexists(prev_link):
        return {"ok": False, "error": f"cannot rollback: current or previous link missing under {prefix}"}

    cur_raw = os.readlink(cur_link) if os.path.islink(cur_link) else os.path.realpath(cur_link)
    prev_raw = os.readlink(prev_link) if os.path.islink(prev_link) else os.path.realpath(prev_link)
    prev_abs = os.path.realpath(prev_link)
    if not os.path.isdir(prev_abs):
        return {"ok": False, "error": f"previous bundle directory missing: {prev_abs}"}

    prev_bin = os.path.join(prev_abs, "vision_server")
    try:
        check_binary_arch(prev_bin, host_os(), host_arch())
    except RuntimeError as exc:
        return {"ok": False, "error": f"previous bundle binary invalid: {exc}"}
    probe = run_cmd([prev_bin, "--help"], timeout=15.0)
    if probe.returncode != 0:
        return {"ok": False, "error": f"previous bundle binary self-check failed (exit {probe.returncode})"}

    _atomic_symlink(prev_raw, cur_link)
    _atomic_symlink(cur_raw, prev_link)
    _, manifest = read_current_bundle_manifest(prefix)
    return {
        "ok": True,
        "current": prev_raw,
        "previous": cur_raw,
        "manifest": manifest,
    }


# --- Service lifecycle (macOS Aqua LaunchAgent / Linux systemd) --------------

def _macos_plist_path(user: str) -> str:
    return os.path.join(user_home_dir(user), "Library", "LaunchAgents", f"{LABEL_MACOS}.plist")


def _write_macos_launch_agent(user: str, prefix: str) -> str:
    plist_path = _macos_plist_path(user)
    os.makedirs(os.path.dirname(plist_path), mode=0o755, exist_ok=True)
    plist_data = {
        "Label": LABEL_MACOS,
        "LimitLoadToSessionType": "Aqua",
        "ProcessType": "Interactive",
        "ProgramArguments": [f"{prefix}/current/run.sh"],
        "WorkingDirectory": prefix,
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": 2,
        "StandardOutPath": f"{prefix}/logs/vision_server.out.log",
        "StandardErrorPath": f"{prefix}/logs/vision_server.err.log",
        "EnvironmentVariables": {
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        },
    }
    tmp = f"{plist_path}.tmp.{secrets.token_hex(4)}"
    with open(tmp, "wb") as f:
        plistlib.dump(plist_data, f, fmt=plistlib.FMT_XML, sort_keys=True)
    os.chmod(tmp, 0o644)
    os.replace(tmp, plist_path)
    return plist_path


def _write_linux_systemd_unit(user: str, prefix: str) -> str:
    unit_path = os.environ.get("VISION_SYSTEMD_UNIT_PATH", f"/etc/systemd/system/{SYSTEMD_UNIT}")
    content = (
        "[Unit]\n"
        "Description=Standalone FRC Vision Server\n"
        "After=network-online.target\n"
        "Wants=network-online.target\n\n"
        "[Service]\n"
        "Type=simple\n"
        f"User={user}\n"
        f"WorkingDirectory={prefix}\n"
        f"ExecStart={prefix}/current/run.sh\n"
        "Restart=always\n"
        "RestartSec=2\n"
        f"StandardOutput=append:{prefix}/logs/vision_server.out.log\n"
        f"StandardError=append:{prefix}/logs/vision_server.err.log\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )
    os.makedirs(os.path.dirname(unit_path), mode=0o755, exist_ok=True)
    with open(unit_path, "w", encoding="utf-8") as f:
        f.write(content)
    os.chmod(unit_path, 0o644)
    return unit_path


def verb_gate_and_restart(req: Dict[str, Any]) -> Dict[str, Any]:
    """Re-check safety gate, optionally write boot plist/unit, and restart vision_server."""
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    user = resolve_vision_user(req)
    port = validate_port(req.get("port") or 5805, "port")
    enable_boot = bool(req.get("enable_boot"))
    force = bool(req.get("force"))

    allowed, gate = _gate_allowed(port, user, force)
    if not allowed:
        return {
            "ok": False,
            "gate": gate,
            "error": f"REFUSED restart (safety gate): {gate['code']} ({gate.get('detail', '')})",
        }

    pre_pid = (gate.get("runtime") or {}).get("pid")
    sysname = host_os()

    if sysname == "Darwin":
        plist_path = _macos_plist_path(user)
        plist_written = False
        if enable_boot or not os.path.isfile(plist_path):
            plist_path = _write_macos_launch_agent(user, prefix)
            plist_written = True
        uid = user_uid(user)
        gui = run_cmd(["launchctl", "print", f"gui/{uid}"])
        if gui.returncode != 0:
            return {
                "ok": False,
                "aqua_session_active": False,
                "plist": plist_path,
                "error": (
                    f"LaunchAgent written to {plist_path}, but no Aqua GUI session is active for {user} (gui/{uid}). "
                    f"Enable Auto-Login (System Settings > Users & Groups > Automatically log in as: {user}) and log in once, "
                    "then re-run ./vision deploy."
                ),
            }
        svc_target = f"gui/{uid}/{LABEL_MACOS}"
        already_loaded = (run_cmd(["launchctl", "print", svc_target], timeout=10.0).returncode == 0)

        # If the job is already loaded and the plist did not change, kickstart -k
        # atomically stops the old process and starts the new current/run.sh without
        # a bootout/bootstrap race.
        if already_loaded and not plist_written:
            p_kick = run_cmd(["launchctl", "kickstart", "-k", svc_target], timeout=15.0)
            if p_kick.returncode != 0:
                return {
                    "ok": False,
                    "error": f"launchctl kickstart failed: {(p_kick.stderr or p_kick.stdout).strip()}",
                }
            return {
                "ok": True,
                "manager": "launchd-agent",
                "plist": plist_path,
                "pre_pid": pre_pid,
            }

        # Otherwise cleanly unload first and wait for teardown before bootstrapping.
        if already_loaded:
            run_cmd(["launchctl", "bootout", svc_target], timeout=15.0)
            unload_deadline = time.monotonic() + 5.0
            while time.monotonic() < unload_deadline:
                if run_cmd(["launchctl", "print", svc_target], timeout=5.0).returncode != 0:
                    break
                time.sleep(0.1)
            # Brief grace for TCP socket & USB camera teardown before RunAtLoad spawn.
            time.sleep(0.25)

        p_boot = run_cmd(["launchctl", "bootstrap", f"gui/{uid}", plist_path], timeout=15.0)
        if p_boot.returncode != 0:
            return {
                "ok": False,
                "error": f"launchctl bootstrap failed: {(p_boot.stderr or p_boot.stdout).strip()}",
            }
        # RunAtLoad=True launches immediately on bootstrap; only kickstart (no -k)
        # if launchd did not spawn a process yet.
        post = run_cmd(["launchctl", "print", svc_target], timeout=10.0)
        if post.returncode == 0 and parse_launchctl_pid(post.stdout) is None and "state = running" not in post.stdout:
            p_kick = run_cmd(["launchctl", "kickstart", svc_target], timeout=15.0)
            if p_kick.returncode != 0:
                return {
                    "ok": False,
                    "error": f"launchctl kickstart failed: {(p_kick.stderr or p_kick.stdout).strip()}",
                }
        return {
            "ok": True,
            "manager": "launchd-agent",
            "plist": plist_path,
            "pre_pid": pre_pid,
        }

    if sysname == "Linux":
        if enable_boot:
            _write_linux_systemd_unit(user, prefix)
            run_cmd(["systemctl", "daemon-reload"], timeout=30.0)
            p_en = run_cmd(["systemctl", "enable", SYSTEMD_UNIT], timeout=30.0)
            if p_en.returncode != 0:
                return {"ok": False, "error": f"systemctl enable failed: {p_en.stderr.strip()}"}
        p_re = run_cmd(["systemctl", "restart", SYSTEMD_UNIT], timeout=30.0)
        if p_re.returncode != 0:
            return {"ok": False, "error": f"systemctl restart failed: {p_re.stderr.strip()}"}
        return {"ok": True, "manager": "systemd", "pre_pid": pre_pid}

    return {"ok": False, "error": f"unsupported OS for service restart: {sysname}"}


def verb_verify_service(req: Dict[str, Any]) -> Dict[str, Any]:
    """Poll /api/state after restart and verify bundle identity and healthy startup."""
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    user = resolve_vision_user(req)
    port = validate_port(req.get("port") or 5805, "port")
    expected_bundle_id = str(req.get("expected_bundle_id") or "")
    pre_pid = req.get("pre_pid")
    timeout_s = float(req.get("timeout_s") or 15.0)

    _, manifest = read_current_bundle_manifest(prefix)
    if expected_bundle_id and (not manifest or manifest.get("bundle_id") != expected_bundle_id):
        return {
            "ok": False,
            "error": f"current bundle mismatch: expected {expected_bundle_id!r}, got {(manifest or {}).get('bundle_id')!r}",
            "manifest": manifest,
        }

    deadline = time.monotonic() + timeout_s
    last_err = "timed out waiting for vision_server /api/state"
    while time.monotonic() < deadline:
        rt = service_runtime_state(user)
        code, state, err = fetch_json(f"http://127.0.0.1:{port}/api/state", timeout=1.5)
        if code == 200 and isinstance(state, dict) and rt.get("running"):
            pid = rt.get("pid")
            uptime = (state.get("system_health") or {}).get("process_uptime_s")
            uptime_fresh = isinstance(uptime, (int, float)) and uptime < max(30.0, timeout_s + 5.0)
            if pre_pid is not None:
                is_fresh = (pid is not None) and (pid != pre_pid)
            else:
                is_fresh = (pid is not None) and (uptime is None or uptime_fresh)
            if is_fresh:
                return {
                    "ok": True,
                    "runtime": rt,
                    "manifest": manifest,
                    "live_state": state,
                }
            last_err = f"old process pid={pid} still answering (pre_pid={pre_pid}, uptime={uptime}s)"
        else:
            last_err = err or f"service running={rt.get('running')} HTTP={code}"
        time.sleep(0.5)

    return {"ok": False, "error": last_err, "manifest": manifest}


# --- Logs & clean verbs ------------------------------------------------------

def verb_logs(req: Dict[str, Any]) -> Dict[str, Any]:
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    lines = max(1, min(2000, int(req.get("lines") or 80)))
    logs_dir = os.path.join(prefix, "logs")
    out: Dict[str, str] = {}
    for name in ("vision_server.out.log", "vision_server.err.log"):
        p = os.path.join(logs_dir, name)
        if os.path.isfile(p):
            try:
                with open(p, encoding="utf-8", errors="replace") as f:
                    all_lines = f.readlines()
                out[name] = "".join(all_lines[-lines:])
            except OSError as exc:
                out[name] = f"<unreadable: {exc}>"
        else:
            out[name] = ""
    return {"ok": True, "logs_dir": logs_dir, "files": out}


def verb_clean(req: Dict[str, Any]) -> Dict[str, Any]:
    """Prune old bundles (keeping current, previous, and newest --keep N) and build/Bazel caches.

    NEVER deletes <prefix>/config, <prefix>/logs, or <prefix>/recordings.
    """
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    keep = max(1, int(req.get("keep") or 3))
    apply_del = bool(req.get("apply"))

    bundles_dir = os.path.join(prefix, "bundles")
    protected = set()
    for link_name in ("current", "previous"):
        lp = os.path.join(prefix, link_name)
        if os.path.lexists(lp):
            protected.add(os.path.realpath(lp))

    candidates: List[Tuple[float, str]] = []
    if os.path.isdir(bundles_dir):
        for entry in os.scandir(bundles_dir):
            if not entry.is_dir(follow_symlinks=False):
                continue
            try:
                mtime = entry.stat(follow_symlinks=False).st_mtime
            except OSError:
                mtime = 0.0
            candidates.append((mtime, os.path.realpath(entry.path)))
    candidates.sort(key=lambda t: t[0], reverse=True)
    kept_newest = {p for _, p in candidates[:keep]}
    prune_bundles: List[Dict[str, Any]] = []
    for _, bpath in candidates:
        if bpath in protected or bpath in kept_newest:
            continue
        prune_bundles.append({"path": bpath, "bytes": dir_size_bytes(bpath)})

    cache_paths = [
        _resolve_home_rel(".cache/frc-vision-remote-build", "remote_build"),
        _resolve_home_rel(".cache/frc-vision-bazel-disk", "bazel_disk"),
    ]
    agent_dir = _resolve_home_rel(".cache/frc-vision", "agent_dir")
    self_real = os.path.realpath(__file__)
    if os.path.isdir(agent_dir):
        for entry in os.scandir(agent_dir):
            if entry.name.startswith("agent-") and entry.name.endswith(".py"):
                if os.path.realpath(entry.path) != self_real:
                    cache_paths.append(entry.path)

    cache_targets: List[Dict[str, Any]] = []
    for cp in cache_paths:
        if os.path.exists(cp):
            cache_targets.append({"path": cp, "bytes": dir_size_bytes(cp)})

    total_bytes = sum(x["bytes"] for x in prune_bundles) + sum(x["bytes"] for x in cache_targets)
    removed: List[str] = []
    if apply_del:
        for b in prune_bundles:
            _rmtree_readonly(b["path"])
            removed.append(b["path"])
        for c in cache_targets:
            _rmtree_readonly(c["path"])
            removed.append(c["path"])

    return {
        "ok": True,
        "applied": apply_del,
        "bundles": prune_bundles,
        "cache_targets": cache_targets,
        "total_bytes": total_bytes,
        "removed": removed,
        "preserved": [
            os.path.join(prefix, "config"),
            os.path.join(prefix, "logs"),
            os.path.join(prefix, "recordings"),
        ],
    }


# --- CLI dispatch ------------------------------------------------------------

VERBS: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "probe": verb_probe,
    "apply": verb_apply,
    "setup-build-host": verb_setup_build_host,
    "apply-network": verb_apply_network,
    "confirm-network": verb_confirm_network,
    "install": verb_install,
    "remote-build": verb_remote_build,
    "rollback": verb_rollback,
    "gate-and-restart": verb_gate_and_restart,
    "verify-service": verb_verify_service,
    "logs": verb_logs,
    "clean": verb_clean,
}


def main(argv: Optional[List[str]] = None) -> int:
    args_list = sys.argv[1:] if argv is None else argv
    if len(args_list) >= 3 and args_list[0] == "_rollback-network":
        return _run_rollback_timer(args_list[1], int(args_list[2]))
    if len(args_list) >= 4 and args_list[0] == "_commit-network":
        return _run_commit_network(args_list[1], int(args_list[2]), int(args_list[3]))

    p = argparse.ArgumentParser(prog="vision_agent")
    p.add_argument("verb", choices=sorted(VERBS.keys()))
    p.add_argument("--request", required=True, help="JSON request file path")
    p.add_argument("--result", required=True, help="JSON result file path")
    ns = p.parse_args(args_list)

    try:
        with open(ns.request, encoding="utf-8") as f:
            req = json.load(f)
        if not isinstance(req, dict):
            raise ValueError("request payload must be a JSON object")
        res = VERBS[ns.verb](req)
    except Exception as exc:
        res = {"ok": False, "error": str(exc)}

    tmp_res = f"{ns.result}.tmp.{secrets.token_hex(4)}"
    with open(tmp_res, "w", encoding="utf-8") as f:
        json.dump(res, f, indent=2, sort_keys=True)
    os.chmod(tmp_res, 0o600)
    if os.geteuid() == 0:
        su = os.environ.get("SUDO_USER", "")
        if su and su != "root":
            try:
                pw = pwd.getpwnam(su)
                os.chown(tmp_res, pw.pw_uid, pw.pw_gid)
            except (KeyError, OSError):
                pass
    os.replace(tmp_res, ns.result)
    return 0 if res.get("ok") else 1


if __name__ == "__main__":
    sys.exit(main())
