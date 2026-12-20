#!/usr/bin/env python3
"""Theia — universal standalone provisioning, deployment, and operations CLI for FRC Vision.

Runs on Linux, WSL2, or macOS (Python 3.14+ stdlib only) and manages a standalone
vision coprocessor (Apple Silicon Mac mini or Linux) publishing AprilTag poses to
WPILib SystemCore / RoboRIO over NetworkTables 4.1. Streams the Python 3.9+
stdlib-only remote host agent (deploy/vision_agent.py) over stdin to stock
/usr/bin/python3 on the coprocessor.

Reads static host facts from ./deploy.toml in the vision repository root
(separate from runtime /opt/frc-vision/config/vision_config.json calibrations).

Verbs:
  dev        Run vision_server + Vite hot-reload UI (--demo/--sim/--live/--replay) locally
  run        Run production-like -c opt vision_server + built web/dist (--demo/--sim/--live/--replay) locally
  models     List or sync SHA-256 verified ML models and 3D field CAD (.glb) assets
  network    Manage macOS FRC Ethernet IP, DHCP, hostnames, radios, and subnet scan
  provision  Harden coprocessor, SSH key, signing cert, build tools, and --network
  deploy     Build (auto push vs remote-build), gate, install, restart, verify
  status     Inspect service, bundle manifest, GPU, cameras, NT4, and Match Lock
  check      Read-only host audit with exact fix commands
  rollback   Safe pre-gated atomic rollback to previous bundle + live verify
  logs       Tail vision_server stdout/stderr logs (read-only)
  fetch      Copy logs + vision_config.json backup (+ optional --recordings)
  clean      Preview sizes and prune old bundles & build caches (never config/logs/recordings)
  setup-signing  Create & unlock local macOS code signing identity for TCC persistence
"""

import argparse
import getpass
import ipaddress
import json
import os
import platform
import re
import secrets
import shlex
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable
from typing import Any, Self

_DEPLOY_DIR = os.path.dirname(os.path.realpath(__file__))
if _DEPLOY_DIR not in sys.path:
    sys.path.insert(0, _DEPLOY_DIR)
import frc_net  # noqa: E402
import local_dev  # noqa: E402
import model_assets  # noqa: E402


HOST_RE = re.compile(r"^(?:[a-z_][a-z0-9_-]{0,31}@)?[A-Za-z0-9][A-Za-z0-9._-]{0,252}\Z")
USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}\Z")
HOSTNAME_RE = re.compile(r"^[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\Z")
IFACE_RE = re.compile(r"^[A-Za-z0-9 ._/-]{1,64}\Z")
SAFE_PATH_RE = re.compile(r"^[A-Za-z0-9._/+:-]+\Z")
LAYOUT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.json\Z")
SIGN_ID_RE = re.compile(r"^[A-Za-z0-9 .,:_()/@+-]{1,128}\Z")
PROFILE_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}\Z")

KNOWN_SECTIONS: dict[str, set[str]] = {
    "robot": {"team"},
    "vision_host": {
        "address",
        "mask",
        "router",
        "ssh_user",
        "hostname",
        "prefix",
        "interface",
        "port",
        "nt_host",
        "nt_port",
        "layout",
        "sign_identity",
        "build_host",
        "disk_cache_max_gb",
    },
}
KNOWN_PROFILE_KEYS: set[str] = KNOWN_SECTIONS["vision_host"] | KNOWN_SECTIONS["robot"]

# Ports, TCP bounds, and FRC team limits (shared with local_dev where overlapping).
DEFAULT_HTTP_PORT = local_dev.DEFAULT_HTTP_PORT
DEFAULT_NT4_PORT = local_dev.DEFAULT_NT4_PORT
MIN_TCP_PORT = local_dev.MIN_TCP_PORT
MAX_TCP_PORT = local_dev.MAX_TCP_PORT
MIN_FRC_TEAM_NUMBER = local_dev.MIN_FRC_TEAM_NUMBER
MAX_FRC_TEAM_NUMBER = local_dev.MAX_FRC_TEAM_NUMBER
FRC_TEAM_OCTET_DIVISOR = local_dev.FRC_TEAM_OCTET_DIVISOR

# Remote Bazel disk cache cap bounds.
DEFAULT_DISK_CACHE_MAX_GB = 20
MIN_DISK_CACHE_MAX_GB = 2
MAX_DISK_CACHE_MAX_GB = 500

# SSH ControlMaster options, defaults, and remote RPC/command timeouts.
SSH_DEFAULT_PORT = 22
_SSH_DEFAULT_IDENTITY_FILES = frozenset({
    "~/.ssh/id_rsa",
    "~/.ssh/id_ecdsa",
    "~/.ssh/id_ecdsa_sk",
    "~/.ssh/id_ed25519",
    "~/.ssh/id_ed25519_sk",
    "~/.ssh/id_xmss",
    "~/.ssh/id_dsa",
    "~/.ssh/id_mldsa44_ed25519",
})
SSH_CONTROL_PERSIST_S = 60
SSH_CONNECT_TIMEOUT_S = 10
SSH_SERVER_ALIVE_INTERVAL_S = 15
SSH_SERVER_ALIVE_COUNT_MAX = 3
SSH_CONST_CMD_TIMEOUT_S = 30.0
SSH_CONFIG_RESOLVE_TIMEOUT_S = 5.0
SUDO_NONINTERACTIVE_CHECK_TIMEOUT_S = 10.0
AGENT_DEFAULT_TIMEOUT_S = 180.0
AGENT_TTY_STAGE_TIMEOUT_S = 30.0
AGENT_APPLY_TIMEOUT_S = 300.0
AGENT_SERVICE_OP_TIMEOUT_S = 60.0
DEFAULT_VERIFY_SERVICE_TIMEOUT_S = 15.0
DEFAULT_ROLLBACK_VERIFY_TIMEOUT_S = 10.0  # Matches vision_agent.DEFAULT_ROLLBACK_VERIFY_TIMEOUT_S.
# Worst-case remote auto-rollback budget: rollback self-check (<=15s) + restart (~20s) + rollback verify (10s).
VERIFY_ROLLBACK_BUDGET_S = 45.0
AGENT_RPC_SLACK_S = 15.0  # SSH + remote agent overhead beyond service verification deadline.
AGENT_VERIFY_RPC_TIMEOUT_S = DEFAULT_VERIFY_SERVICE_TIMEOUT_S + AGENT_RPC_SLACK_S

# Transactional static network change defaults, timings, and token entropy.
DEFAULT_NETWORK_ROLLBACK_TIMEOUT_S = 45
DEFAULT_NETWORK_APPLY_DELAY_S = 2
NETWORK_CONFIRM_DEADLINE_S = 35.0  # Must confirm before the 45s auto-rollback timer fires.
NETWORK_CONFIRM_RPC_TIMEOUT_S = 15.0
NETWORK_CONFIRM_POLL_INTERVAL_S = 1.0
NETWORK_TX_ID_BYTES = 12  # 96-bit hex transaction identifier.
STAGE_DIR_TOKEN_BYTES = 8
MIN_IPV4_PREFIX_LEN = 1
MAX_IPV4_PREFIX_LEN = 31
IPV4_LIMITED_BROADCAST = ipaddress.IPv4Address("255.255.255.255")
SSH_TRANSPORT_ERROR_EXIT_CODE = 255

# Mach-O (<mach-o/loader.h>, <mach-o/fat.h>, <mach/machine.h>) & ELF (<elf.h>) binary inspection.
BINARY_HEADER_READ_BYTES = 28  # Covers Mach-O header and ELF e_machine field (bytes 18..20).
BINARY_HEADER_MIN_BYTES = 20   # Minimum header length to inspect ELF e_machine / Mach-O cputype.
BINARY_MAGIC_BYTES = 4
MACHO_MAGIC_64_LE = b"\xcf\xfa\xed\xfe"  # MH_MAGIC_64 (little-endian 64-bit Mach-O).
MACHO_MAGIC_FAT_BE = b"\xca\xfe\xba\xbe"  # FAT_MAGIC (big-endian universal binary).
MACHO_UINT32_BYTES = 4
MACHO_CPUTYPE_OFFSET_BYTES = 4  # Offset of mach_header_64.cputype and fat_header.nfat_arch.
MACHO_FAT_HEADER_BYTES = 8      # sizeof(struct fat_header): magic + nfat_arch.
MACHO_FAT_ARCH_STRUCT_BYTES = 20  # sizeof(struct fat_arch).
MACHO_FAT_MAX_SLICES = 16       # Cap inspected universal slices to bound header read.
# Apple <mach/machine.h>: CPU_ARCH_ABI64 = 0x01000000; CPU_TYPE_X86 = 7, CPU_TYPE_ARM = 12.
MACHO_CPU_TYPE_X86_64 = 0x01000007
MACHO_CPU_TYPE_ARM64 = 0x0100000C
ELF_MAGIC = b"\x7fELF"
ELF_E_MACHINE_OFFSET_BYTES = 18  # Offset of Elf64_Ehdr.e_machine.
ELF_E_MACHINE_BYTES = 2
ELF_MACHINE_X86_64 = 62    # EM_X86_64.
ELF_MACHINE_AARCH64 = 183  # EM_AARCH64.

# CLI defaults, formatting limits, POSIX permissions, and exit codes.
DEFAULT_LOG_TAIL_LINES = 80
DEFAULT_CLEAN_KEEP_BUNDLES = 3
GIT_SHORT_REV_LEN = 12
GIT_DIRTY_PREVIEW_MAX_LINES = 5
BYTES_PER_MIB = 1024.0 * 1024.0
MODE_DIR_PRIVATE = 0o700
MODE_FILE_PRIVATE = 0o600
MODE_FILE_PUBLIC = 0o644
MODE_PERM_MASK = 0o777
EXIT_CODE_USAGE_ERROR = 2
EXIT_CODE_SIGINT = 130  # POSIX 128 + SIGINT(2).


# --- Output helpers ----------------------------------------------------------

def _use_color() -> bool:
    return sys.stdout.isatty() and not os.environ.get("NO_COLOR")


def _c(code: str, s: str) -> str:
    return f"\033[{code}m{s}\033[0m" if _use_color() else s


def _bold(s: str) -> str:
    return _c("1", s)


def _green(s: str) -> str:
    return _c("32", s)


def _yellow(s: str) -> str:
    return _c("33", s)


def _red(s: str) -> str:
    return _c("31", s)


def say(msg: str) -> None:
    print(f"vision: {msg}", flush=True)


def warn(msg: str) -> None:
    print(f"vision: {_yellow('warning')}: {msg}", file=sys.stderr, flush=True)


def fail(msg: str) -> None:
    print(f"vision: {_red('error')}: {msg}", file=sys.stderr, flush=True)


# --- Validation --------------------------------------------------------------

def validate_team(team: int) -> int:
    if (
        not isinstance(team, int)
        or isinstance(team, bool)
        or not (MIN_FRC_TEAM_NUMBER <= team <= MAX_FRC_TEAM_NUMBER)
    ):
        raise ValueError(
            f"invalid FRC team number {team!r}: must be "
            f"{MIN_FRC_TEAM_NUMBER}..{MAX_FRC_TEAM_NUMBER}"
        )
    return team


def is_ipv4_literal(value: str) -> bool:
    try:
        ipaddress.IPv4Address(value)
        return True
    except ValueError:
        return False


def validate_ipv4_host(value: str, label: str) -> str:
    try:
        addr = ipaddress.IPv4Address(value)
    except ValueError as exc:
        raise ValueError(f"invalid {label} {value!r}: expected IPv4 address") from exc
    if addr.is_unspecified or addr.is_multicast or addr == IPV4_LIMITED_BROADCAST:
        raise ValueError(f"invalid {label} {value!r}: unusable host address")
    return str(addr)


def validate_netmask(value: str) -> str:
    try:
        ipaddress.IPv4Address(value)
        net = ipaddress.IPv4Network(f"0.0.0.0/{value}", strict=False)
    except ValueError as exc:
        raise ValueError(f"invalid netmask {value!r}") from exc
    if net.prefixlen < MIN_IPV4_PREFIX_LEN or net.prefixlen > MAX_IPV4_PREFIX_LEN:
        raise ValueError(
            f"invalid netmask {value!r}: prefix length must be in "
            f"/{MIN_IPV4_PREFIX_LEN}../{MAX_IPV4_PREFIX_LEN}"
        )
    return str(net.netmask)


def validate_prefix(p: str) -> str:
    if not isinstance(p, str) or not p.startswith("/") or p == "/" or ".." in p.split("/") or not SAFE_PATH_RE.match(p):
        raise ValueError(f"invalid prefix {p!r}: must be an absolute path of A-Za-z0-9._/+:-")
    return p.rstrip("/")


def validate_user(u: str) -> str:
    if not isinstance(u, str) or u == "root" or not USER_RE.match(u):
        raise ValueError(f"invalid ssh_user {u!r}: must be a non-root POSIX username")
    return u


def validate_host(raw: str) -> str:
    if not isinstance(raw, str) or not raw or raw.startswith("-"):
        raise ValueError(f"invalid host {raw!r}")
    if not HOST_RE.match(raw):
        raise ValueError(f"invalid host {raw!r}: disallowed characters")
    if "@" in raw:
        user, _ = raw.split("@", 1)
        validate_user(user)
    return raw


def validate_port(val: Any, label: str) -> int:
    if (
        isinstance(val, bool)
        or not isinstance(val, int)
        or not (MIN_TCP_PORT <= val <= MAX_TCP_PORT)
    ):
        raise ValueError(
            f"invalid {label} {val!r}: expected {MIN_TCP_PORT}..{MAX_TCP_PORT}"
        )
    return val


def validate_layout_name(name: str) -> str:
    if not isinstance(name, str) or not LAYOUT_NAME_RE.match(name) or "/" in name or ".." in name:
        raise ValueError(f"invalid layout {name!r}: expected <filename>.json")
    return name


def validate_sign_identity(val: str) -> str:
    if not val:
        return ""
    if val == "-":
        return "-"
    if not isinstance(val, str) or val.startswith("-") or not SIGN_ID_RE.match(val):
        raise ValueError(f"invalid sign_identity {val!r}")
    return val


def validate_profile_name(name: str) -> str:
    if not isinstance(name, str) or not PROFILE_NAME_RE.match(name):
        raise ValueError(f"invalid profile name {name!r}: expected [A-Za-z0-9][A-Za-z0-9_-]{{0,63}}")
    return name


# --- Local subnet check before Stage 4 --network -----------------------------

def _local_ipv4_networks() -> list[ipaddress.IPv4Network]:
    nets: list[ipaddress.IPv4Network] = []
    if shutil.which("ip"):
        p = subprocess.run(["ip", "-4", "-o", "addr", "show"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in p.stdout.splitlines():
            m = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+/\d+)", line)
            if m:
                try:
                    nets.append(ipaddress.IPv4Interface(m.group(1)).network)
                except ValueError:
                    pass
    elif shutil.which("ifconfig"):
        p = subprocess.run(["ifconfig"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        for line in p.stdout.splitlines():
            m = re.search(r"\binet\s+(\d+\.\d+\.\d+\.\d+)\s+netmask\s+(0x[0-9a-fA-F]+|\d+\.\d+\.\d+\.\d+)", line)
            if m:
                ip_s, mask_s = m.group(1), m.group(2)
                try:
                    if mask_s.startswith("0x"):
                        mask_s = str(ipaddress.IPv4Address(int(mask_s, 16)))
                    nets.append(ipaddress.IPv4Interface(f"{ip_s}/{mask_s}").network)
                except ValueError:
                    pass
    return nets


def _check_local_subnet_reachable(target_ip: str, target_mask: str) -> None:
    if os.environ.get("VISION_SKIP_SUBNET_CHECK") == "1":
        return
    target_addr = ipaddress.IPv4Address(target_ip)
    target_net = ipaddress.IPv4Network(f"{target_ip}/{target_mask}", strict=False)
    local_nets = _local_ipv4_networks()
    non_loopback = [ln for ln in local_nets if not ln.is_loopback]
    if not non_loopback:
        raise ValueError(
            f"--network targets {target_ip}/{target_net.prefixlen}, but no local non-loopback IPv4 "
            f"networks were detected (connect to the target subnet or set VISION_SKIP_SUBNET_CHECK=1 to bypass)."
        )
    for ln in non_loopback:
        if target_addr in ln or ln.overlaps(target_net):
            return
    shown = ", ".join(sorted({str(n) for n in non_loopback}))
    raise ValueError(
        f"--network targets {target_ip}/{target_net.prefixlen}, which is not on any local interface "
        f"(local subnets: {shown}). Re-run without --network on your shop LAN, configure a local "
        f"IP on {target_net}, or set VISION_SKIP_SUBNET_CHECK=1 (e.g. WSL2 NAT) before applying."
    )


# --- Strict TOML parser (Python 3.14 stdlib tomllib) -------------------------

def parse_deploy_toml(text: str) -> dict[str, Any]:
    try:
        raw = tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"deploy.toml: {exc}") from exc
    root: dict[str, Any] = {}
    for sec, kv in raw.items():
        if not isinstance(kv, dict):
            raise ValueError(f"deploy.toml: key {sec!r} outside section")
        if sec == "profiles":
            profiles_map: dict[str, dict[str, bool | int | str]] = {}
            for prof_name, prof_kv in kv.items():
                if not isinstance(prof_kv, dict):
                    raise ValueError(
                        f"deploy.toml: expected table [profiles.{prof_name}], "
                        f"got {type(prof_kv).__name__}"
                    )
                validate_profile_name(prof_name)
                prof_entries: dict[str, bool | int | str] = {}
                for k, val in prof_kv.items():
                    if not isinstance(val, (bool, int, str)):
                        raise ValueError(
                            f"deploy.toml: unsupported value type for [profiles.{prof_name}].{k}: "
                            f"{type(val).__name__}"
                        )
                    prof_entries[k] = val
                profiles_map[prof_name] = prof_entries
            root["profiles"] = profiles_map
            continue
        section_map: dict[str, bool | int | str] = {}
        for k, val in kv.items():
            if not isinstance(val, (bool, int, str)):
                raise ValueError(
                    f"deploy.toml: unsupported value type for [{sec}].{k}: "
                    f"{type(val).__name__}"
                )
            section_map[k] = val
        root[sec] = section_map
    return root


def load_deploy_toml(repo_dir: str) -> tuple[dict[str, Any], str]:
    path = os.path.join(repo_dir, "deploy.toml")
    if not os.path.isfile(path):
        return {}, path
    with open(path, encoding="utf-8") as f:
        data = parse_deploy_toml(f.read())
    for sec, kv in data.items():
        if sec == "profiles":
            if not isinstance(kv, dict):
                raise ValueError(f"{path}: [profiles] must contain named profile tables")
            for prof_name, prof_kv in kv.items():
                validate_profile_name(prof_name)
                if not isinstance(prof_kv, dict):
                    raise ValueError(f"{path}: [profiles.{prof_name}] must be a table")
                for k in prof_kv:
                    if k not in KNOWN_PROFILE_KEYS:
                        raise ValueError(f"{path}: unknown key [profiles.{prof_name}].{k}")
            continue
        if sec not in KNOWN_SECTIONS or not isinstance(kv, dict):
            raise ValueError(f"{path}: unknown section [{sec}]")
        for k in kv:
            if k not in KNOWN_SECTIONS[sec]:
                raise ValueError(f"{path}: unknown key [{sec}].{k}")
    return data, path


def resolve_config(
    repo_dir: str,
    host_override: str | None = None,
    sign_override: str | None = None,
    profile: str | None = None,
) -> dict[str, Any]:
    raw, toml_path = load_deploy_toml(repo_dir)
    r_sec = dict(raw.get("robot", {}))
    v_sec = dict(raw.get("vision_host", {}))
    profiles = raw.get("profiles", {})

    profile_name = ""
    if profile is not None:
        profile_name = validate_profile_name(profile)
        if profile_name not in profiles:
            avail = ", ".join(sorted(profiles)) or "none"
            raise ValueError(
                f"{toml_path}: unknown profile {profile_name!r} (available: {avail})"
            )
        p_sec = profiles[profile_name]
        for k, val in p_sec.items():
            if k in KNOWN_SECTIONS["robot"]:
                r_sec[k] = val
            else:
                v_sec[k] = val

    team = validate_team(r_sec["team"]) if "team" in r_sec else None
    configured_addr = str(v_sec.get("address") or "")
    address = host_override or configured_addr
    ssh_user = str(v_sec.get("ssh_user") or "")
    if ssh_user:
        validate_user(ssh_user)
    hostname = str(v_sec.get("hostname") or "")
    if hostname and not HOSTNAME_RE.match(hostname):
        raise ValueError(f"{toml_path}: invalid vision_host.hostname {hostname!r}")
    prefix = validate_prefix(str(v_sec.get("prefix") or "/opt/frc-vision"))
    iface = str(v_sec.get("interface") or "Ethernet")
    if not IFACE_RE.match(iface) or iface.startswith("-"):
        raise ValueError(f"{toml_path}: invalid vision_host.interface {iface!r}")

    static_ip = configured_addr if (configured_addr and is_ipv4_literal(configured_addr)) else ""
    mask = validate_netmask(str(v_sec.get("mask") or "255.255.255.0"))
    router = str(v_sec.get("router") or "")
    if router:
        validate_ipv4_host(router, "router")

    port = validate_port(v_sec.get("port", DEFAULT_HTTP_PORT), "port")
    nt_host = str(v_sec.get("nt_host") or "")
    if nt_host:
        validate_ipv4_host(nt_host, "nt_host")
    nt_port = validate_port(v_sec.get("nt_port", DEFAULT_NT4_PORT), "nt_port")
    layout = validate_layout_name(str(v_sec.get("layout") or "2026-rebuilt-welded.json"))
    raw_sign = v_sec.get("sign_identity")
    sign_identity = validate_sign_identity(
        sign_override if sign_override is not None else (str(raw_sign) if raw_sign is not None else "auto")
    )
    raw_build_host = v_sec.get("build_host", True)
    if not isinstance(raw_build_host, bool):
        raise ValueError(f"{toml_path}: invalid build_host {raw_build_host!r}: expected bool")
    build_host = raw_build_host
    raw_cache_gb = v_sec.get("disk_cache_max_gb", DEFAULT_DISK_CACHE_MAX_GB)
    if isinstance(raw_cache_gb, bool) or not isinstance(raw_cache_gb, int):
        raise ValueError(f"{toml_path}: invalid disk_cache_max_gb {raw_cache_gb!r}: expected int")
    disk_cache_max_gb = raw_cache_gb
    if not (MIN_DISK_CACHE_MAX_GB <= disk_cache_max_gb <= MAX_DISK_CACHE_MAX_GB):
        raise ValueError(f"{toml_path}: invalid disk_cache_max_gb {disk_cache_max_gb}")

    return {
        "toml_path": toml_path,
        "raw": raw,
        "profile": profile_name,
        "team": team,
        "address": address,
        "static_ip": static_ip,
        "mask": mask,
        "router": router,
        "ssh_user": ssh_user,
        "hostname": hostname,
        "prefix": prefix,
        "interface": iface,
        "port": port,
        "nt_host": nt_host,
        "nt_port": nt_port,
        "layout": layout,
        "sign_identity": sign_identity,
        "build_host": build_host,
        "disk_cache_max_gb": disk_cache_max_gb,
    }


def _format_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    return json.dumps(str(val))


def _insert_toml_key(existing_text: str, section: str, key: str, value: Any) -> str:
    line_str = f"{key} = {_format_toml_value(value)}"
    if not existing_text.strip():
        return f"[{section}]\n{line_str}\n"
    lines = existing_text.splitlines(keepends=True)
    header_re = re.compile(r"^\s*\[" + re.escape(section) + r"\]\s*(?:#.*)?$")
    any_sec_re = re.compile(r"^\s*\[[^\]]+\]\s*(?:#.*)?$")
    sec_start: int | None = None
    sec_end = len(lines)
    for idx, ln in enumerate(lines):
        if sec_start is None:
            if header_re.match(ln):
                sec_start = idx
        else:
            if any_sec_re.match(ln):
                sec_end = idx
                break
    if sec_start is None:
        sep = "" if existing_text.endswith("\n") else "\n"
        return existing_text + sep + f"\n[{section}]\n{line_str}\n"
    insert_at = sec_end
    while insert_at > sec_start + 1 and not lines[insert_at - 1].strip():
        insert_at -= 1
    lines.insert(insert_at, line_str + "\n")
    return "".join(lines)


def _atomic_write_text(path: str, content: str, *, mode: int | None = None) -> None:
    if os.path.islink(path):
        raise ValueError(f"refusing to overwrite symlink {path}")
    effective_mode = mode
    if effective_mode is None:
        try:
            effective_mode = os.stat(path).st_mode & MODE_PERM_MASK
        except OSError:
            effective_mode = MODE_FILE_PUBLIC
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(path)}.tmp.",
        dir=parent,
    )
    try:
        os.fchmod(fd, effective_mode)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, path)
        tmp_path = ""
    finally:
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        if tmp_path and os.path.lexists(tmp_path):
            try:
                os.unlink(tmp_path)
            except OSError:
                pass


def require_fact(
    cfg: dict[str, Any],
    section: str,
    key: str,
    prompt: str,
    example: str,
    validator: Callable[[str], Any],
) -> Any:
    if not sys.stdin.isatty():
        raise ValueError(
            f"missing required [{section}].{key} in {cfg['toml_path']} "
            f"(pass host on CLI or set {key} = {example} in deploy.toml)"
        )
    while True:
        raw = input(f"vision: {prompt} (e.g. {example}): ").strip()
        try:
            val = validator(raw)
        except ValueError as exc:
            warn(str(exc))
            continue
        ans = input(f"vision: save [{section}] {key} = {val!r} to {cfg['toml_path']}? [y/N]: ").strip().lower()
        if ans in ("y", "yes"):
            old_txt = ""
            if os.path.isfile(cfg["toml_path"]):
                with open(cfg["toml_path"], encoding="utf-8") as f:
                    old_txt = f.read()
            new_txt = _insert_toml_key(old_txt, section, key, val)
            _atomic_write_text(cfg["toml_path"], new_txt)
            say(f"saved [{section}].{key} to {cfg['toml_path']} (not auto-committed)")
        return val


def confirm_action(prompt: str) -> bool:
    if not sys.stdin.isatty():
        return False
    return input(f"vision: {prompt} [y/N]: ").strip().lower() in ("y", "yes")


# --- SSH ControlMaster transport ---------------------------------------------

def _quote_remote_argv(argv: list[str]) -> str:
    return " ".join(shlex.quote(a) for a in argv)


def _split_user_host(addr: str, default_user: str = "") -> tuple[str, str]:
    if "@" in addr:
        user, host = addr.split("@", 1)
        return user, host
    return default_user, addr


def _ssh_target(cfg: dict[str, Any]) -> str:
    addr = cfg["address"]
    if "@" in addr:
        return validate_host(addr)
    if cfg["ssh_user"]:
        return validate_host(f"{cfg['ssh_user']}@{addr}")
    return validate_host(addr)


def _agent_source_path() -> str:
    p = os.path.join(os.path.dirname(os.path.realpath(__file__)), "vision_agent.py")
    if not os.path.isfile(p):
        raise FileNotFoundError(f"vision_agent.py not found at {p}")
    return p


_REMOTE_STDIN_LOADER = (
    "import json,sys\n"
    "def _rx(n):\n"
    " b=bytearray()\n"
    " while len(b)<n:\n"
    "  c=sys.stdin.buffer.read(n-len(b))\n"
    "  if not c:raise EOFError('truncated agent stdin')\n"
    "  b.extend(c)\n"
    " return bytes(b)\n"
    "h=sys.stdin.buffer.readline().decode('ascii').split()\n"
    "assert len(h)==3 and h[0]=='FRC_AGENT_STDIN_V1','bad agent framing'\n"
    "ab=_rx(int(h[1]));rb=_rx(int(h[2]))\n"
    "ns={'__name__':'__frc_vision_agent__'}\n"
    "exec(compile(ab,'vision_agent.py','exec'),ns)\n"
    "sys.exit(ns['run_stdin_framed'](sys.argv[1],json.loads(rb.decode('utf-8')),ab.decode('utf-8')))\n"
)

REMOTE_TTY_STAGE_DIR_PREFIX = "frc-vision-tty-"
REMOTE_TTY_STAGE_MARKER = "FRC_AGENT_TTY_DIR_V1 "

_REMOTE_TTY_STAGE_LOADER = (
    "import os,sys,tempfile\n"
    "def _rx(n):\n"
    " b=bytearray()\n"
    " while len(b)<n:\n"
    "  c=sys.stdin.buffer.read(n-len(b))\n"
    "  if not c:raise EOFError('truncated stage stdin')\n"
    "  b.extend(c)\n"
    " return bytes(b)\n"
    "h=sys.stdin.buffer.readline().decode('ascii').split()\n"
    "assert len(h)==3 and h[0]=='FRC_AGENT_STDIN_V1','bad stage framing'\n"
    "ab=_rx(int(h[1]));rb=_rx(int(h[2]))\n"
    f"td=tempfile.mkdtemp(prefix={REMOTE_TTY_STAGE_DIR_PREFIX!r})\n"
    "os.chmod(td,0o700)\n"
    "for fn,data in (('agent.py',ab),('req.json',rb)):\n"
    " fd=os.open(os.path.join(td,fn),os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)\n"
    " with os.fdopen(fd,'wb') as f:f.write(data)\n"
    f"sys.stdout.write({REMOTE_TTY_STAGE_MARKER!r}+td+'\\n')\n"
)

_REMOTE_TTY_COLLECT_LOADER = (
    "import os,shutil,stat,sys\n"
    "td=sys.argv[1]\n"
    f"if (not td.startswith('/') or '..' in td.split('/') or not os.path.basename(td).startswith({REMOTE_TTY_STAGE_DIR_PREFIX!r})):\n"
    " sys.stderr.write('refusing unsafe tty stage dir\\n');sys.exit(2)\n"
    "if not os.path.lexists(td):sys.exit(0)\n"
    "st_d=os.lstat(td)\n"
    "if stat.S_ISLNK(st_d.st_mode) or not stat.S_ISDIR(st_d.st_mode):\n"
    " sys.stderr.write('refusing symlink or non-directory tty stage dir\\n');sys.exit(2)\n"
    "rp=os.path.join(td,'res.json')\n"
    "try:\n"
    " try:\n"
    "  fd=os.open(rp,os.O_RDONLY|getattr(os,'O_NOFOLLOW',0))\n"
    " except OSError:\n"
    "  fd=-1\n"
    " if fd>=0:\n"
    "  try:\n"
    "   if stat.S_ISREG(os.fstat(fd).st_mode):\n"
    "    with os.fdopen(fd,'rb') as f:\n"
    "     fd=-1\n"
    "     sys.stdout.buffer.write(f.read())\n"
    "  finally:\n"
    "   if fd>=0:os.close(fd)\n"
    "finally:\n"
    " shutil.rmtree(td,ignore_errors=True)\n"
)

AGENT_VERB_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,63}\Z")


def _build_framed_agent_stdin(agent_bytes: bytes, payload: dict[str, Any]) -> bytes:
    req_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    hdr = f"FRC_AGENT_STDIN_V1 {len(agent_bytes)} {len(req_bytes)}\n".encode("ascii")
    return hdr + agent_bytes + req_bytes


class SshSession:
    """Manages one SSH ControlMaster socket and stdin-framed vision_agent calls."""

    def __init__(
        self,
        target: str,
        dry_run: bool = False,
        host_key_alias: str = "",
        port: int | None = None,
        identity_files: list[str] | None = None,
        identities_only: bool = False,
    ):
        validate_host(target)
        self.target = target
        self.dry_run = dry_run
        self.host_key_alias = host_key_alias
        self.port = validate_port(port, "ssh_port") if port is not None else None
        self.identity_files = list(identity_files) if identity_files else []
        self.identities_only = bool(identities_only)
        self._ctl_dir = tempfile.mkdtemp(prefix="vision-ssh-")
        os.chmod(self._ctl_dir, MODE_DIR_PRIVATE)
        self._ctl_path = os.path.join(self._ctl_dir, "ctl")
        self._opened = False

    def __enter__(self) -> Self:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def ssh_opts(self) -> list[str]:
        opts = [
            "-o", "ControlMaster=auto",
            "-o", f"ControlPath={self._ctl_path}",
            "-o", f"ControlPersist={SSH_CONTROL_PERSIST_S}",
            "-o", f"ConnectTimeout={SSH_CONNECT_TIMEOUT_S}",
            "-o", f"ServerAliveInterval={SSH_SERVER_ALIVE_INTERVAL_S}",
            "-o", f"ServerAliveCountMax={SSH_SERVER_ALIVE_COUNT_MAX}",
        ]
        if self.host_key_alias:
            opts.extend(["-o", f"HostKeyAlias={self.host_key_alias}"])
        if self.port is not None:
            opts.extend(["-o", f"Port={self.port}"])
        if self.identities_only:
            opts.extend(["-o", "IdentitiesOnly=yes"])
        for ident in self.identity_files:
            opts.extend(["-o", f"IdentityFile={ident}"])
        if not sys.stdin.isatty():
            opts.extend(["-o", "BatchMode=yes"])
        return opts

    def close(self) -> None:
        if self._opened:
            subprocess.run(
                ["ssh", "-o", f"ControlPath={self._ctl_path}", "-O", "exit", "--", self.target],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                check=False,
            )
            self._opened = False
        shutil.rmtree(self._ctl_dir, ignore_errors=True)

    def run_const(
        self,
        argv: list[str],
        check: bool = False,
        timeout: float | None = SSH_CONST_CMD_TIMEOUT_S,
        tty: bool = False,
    ) -> subprocess.CompletedProcess[str]:
        cmd = ["ssh"] + (["-tt"] if tty else []) + self.ssh_opts() + ["--", self.target, _quote_remote_argv(argv)]
        self._opened = True
        p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=timeout)
        if check and p.returncode != 0:
            raise RuntimeError(f"SSH command failed ({' '.join(argv)}): {(p.stderr or p.stdout).strip()}")
        return p

    def rsync_cmd(self, extra_args: list[str], timeout: float | None = None) -> None:
        rsh = "ssh " + " ".join(shlex.quote(o) for o in self.ssh_opts())
        cmd = ["rsync", "-e", rsh] + extra_args
        self._opened = True
        p = subprocess.run(cmd, timeout=timeout)
        if p.returncode != 0:
            raise RuntimeError(f"rsync failed (exit {p.returncode})")

    def stage0_probe(self) -> dict[str, Any]:
        """Constant-command Stage 0 probe BEFORE invoking remote /usr/bin/python3."""
        u = self.run_const(["uname", "-sm"], check=True)
        parts = u.stdout.strip().split()
        os_name = parts[0] if parts else "unknown"
        arch = parts[1] if len(parts) > 1 else "unknown"
        ssh_conn = self.run_const(["printenv", "SSH_CONNECTION"]).stdout.strip()
        remote_user = self.run_const(["id", "-un"]).stdout.strip()
        info: dict[str, Any] = {
            "os": os_name,
            "arch": arch,
            "user": remote_user,
            "clt_ok": True,
            "filevault": "",
            "macos_version": "",
            "ssh_connection": ssh_conn,
        }
        if os_name == "Darwin":
            sv = self.run_const(["sw_vers", "-productVersion"])
            info["macos_version"] = sv.stdout.strip()
            clt = self.run_const(["xcode-select", "-p"])
            py = self.run_const(["/usr/bin/python3", "--version"])
            info["clt_ok"] = (clt.returncode == 0 and bool(clt.stdout.strip()) and py.returncode == 0)
            fv = self.run_const(["fdesetup", "status"])
            info["filevault"] = (fv.stdout or fv.stderr).strip()
        return info

    def _call_agent_tty(
        self,
        verb: str,
        agent_bytes: bytes,
        payload: dict[str, Any],
        timeout: float | None = AGENT_DEFAULT_TIMEOUT_S,
    ) -> dict[str, Any]:
        """Run a non-root agent verb attached to the local interactive TTY via ssh -tt.

        Stages vision_agent.py + request JSON into a private 0700 ephemeral temp
        directory (never ~/.cache/frc-vision and never under sudo), executes the
        verb with inherited terminal stdio so interactive prompts (such as
        Homebrew's `sudo -v`) have a real controlling PTY, then collects the
        private 0600 result JSON and removes the temp directory in a finally block.
        """
        if not AGENT_VERB_RE.match(verb):
            raise ValueError(f"invalid agent verb {verb!r}")
        stdin_bytes = _build_framed_agent_stdin(agent_bytes, payload)
        stage_argv = ["/usr/bin/python3", "-c", _REMOTE_TTY_STAGE_LOADER]
        stage_cmd = ["ssh"] + self.ssh_opts() + ["--", self.target, _quote_remote_argv(stage_argv)]
        self._opened = True
        stage_proc = subprocess.run(
            stage_cmd,
            input=stdin_bytes,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=AGENT_TTY_STAGE_TIMEOUT_S,
        )
        stage_out = (stage_proc.stdout or b"").decode("utf-8", errors="replace").strip()
        stage_err = (stage_proc.stderr or b"").decode("utf-8", errors="replace").strip()
        if stage_proc.returncode != 0 or not stage_out:
            return {
                "ok": False,
                "error": f"failed to stage interactive agent ({verb}) (exit {stage_proc.returncode})"
                + (f": {stage_err}" if stage_err else ""),
            }
        marker_lines = [
            ln[len(REMOTE_TTY_STAGE_MARKER):].strip()
            for ln in stage_out.splitlines()
            if ln.startswith(REMOTE_TTY_STAGE_MARKER)
        ]
        if len(marker_lines) != 1:
            return {
                "ok": False,
                "error": (
                    f"remote stage did not return a unique {REMOTE_TTY_STAGE_MARKER.strip()} marker "
                    f"(got {len(marker_lines)} match(es))"
                ),
            }
        remote_dir = marker_lines[0]
        if (
            not remote_dir.startswith("/")
            or ".." in remote_dir.split("/")
            or not SAFE_PATH_RE.match(remote_dir)
            or not os.path.basename(remote_dir).startswith(REMOTE_TTY_STAGE_DIR_PREFIX)
        ):
            return {
                "ok": False,
                "error": f"remote stage returned unsafe directory path {remote_dir!r}",
            }

        res_bytes = b""
        collect_err = ""
        run_rc = 1
        try:
            run_argv = [
                "/usr/bin/python3",
                f"{remote_dir}/agent.py",
                "_run-tty",
                verb,
                f"{remote_dir}/req.json",
                f"{remote_dir}/res.json",
            ]
            run_cmd = ["ssh", "-tt"] + self.ssh_opts() + ["--", self.target, _quote_remote_argv(run_argv)]
            run_proc = subprocess.run(run_cmd, timeout=timeout)
            run_rc = run_proc.returncode
        finally:
            collect_argv = ["/usr/bin/python3", "-c", _REMOTE_TTY_COLLECT_LOADER, remote_dir]
            collect_cmd = ["ssh"] + self.ssh_opts() + ["--", self.target, _quote_remote_argv(collect_argv)]
            try:
                collect_proc = subprocess.run(
                    collect_cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=AGENT_TTY_STAGE_TIMEOUT_S,
                )
                res_bytes = collect_proc.stdout or b""
                collect_err = (collect_proc.stderr or b"").decode("utf-8", errors="replace").strip()
            except (OSError, subprocess.TimeoutExpired) as exc:
                collect_err = str(exc)

        stdout_text = res_bytes.decode("utf-8", errors="replace")
        if not stdout_text.strip():
            return {
                "ok": False,
                "error": f"remote agent ({verb}) exited {run_rc} without writing result"
                + (f": {collect_err}" if collect_err else ""),
            }
        try:
            data = json.loads(stdout_text)
        except ValueError as exc:
            err_detail = collect_err or stdout_text.strip()
            return {
                "ok": False,
                "error": f"remote agent ({verb}) returned invalid JSON ({exc}): {err_detail}",
            }
        return data if isinstance(data, dict) else {"ok": False, "error": "non-object agent result"}

    def call_agent(
        self,
        verb: str,
        payload: dict[str, Any],
        use_sudo: bool = False,
        timeout: float | None = AGENT_DEFAULT_TIMEOUT_S,
        tty_if_interactive: bool = False,
        stream_output: bool = False,
    ) -> dict[str, Any]:
        agent_src = _agent_source_path()
        with open(agent_src, "rb") as f:
            agent_bytes = f.read()

        # Never execute a user-staged temp file under sudo; use ephemeral TTY
        # staging only for interactive non-root verbs that need a real PTY.
        if tty_if_interactive and not use_sudo and sys.stdin.isatty():
            return self._call_agent_tty(verb, agent_bytes, payload, timeout=timeout)

        stdin_bytes = _build_framed_agent_stdin(agent_bytes, payload)

        py_cmd = ["/usr/bin/python3", "-c", _REMOTE_STDIN_LOADER, verb]
        sudo_pw = ""
        call_stdin = stdin_bytes
        if use_sudo:
            sudo_probe = None
            if sys.stdin.isatty():
                sudo_probe = self.run_const(
                    ["sudo", "-n", "true"],
                    timeout=SUDO_NONINTERACTIVE_CHECK_TIMEOUT_S,
                )
                if sudo_probe.returncode == SSH_TRANSPORT_ERROR_EXIT_CODE:
                    err_txt = (sudo_probe.stderr or sudo_probe.stdout or "").strip()
                    return {
                        "ok": False,
                        "error": f"SSH connection to {self.target} failed"
                        + (f": {err_txt}" if err_txt else f" (exit {sudo_probe.returncode})"),
                    }
            if sudo_probe is not None and sudo_probe.returncode != 0:
                sudo_pw = getpass.getpass(f"[sudo] password for {self.target}: ")
                # Pre-validate credentials with `sudo -S -v` passing ONLY the password
                # line so a mistyped password fails immediately on attempt 1 instead of
                # feeding framed agent lines as sudo password retries 2 and 3.
                auth_cmd = ["ssh"] + self.ssh_opts() + ["--", self.target, _quote_remote_argv(["sudo", "-S", "-p", "", "-v"])]
                self._opened = True
                auth_proc = subprocess.run(
                    auth_cmd,
                    input=sudo_pw.encode("utf-8") + b"\n",
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=SUDO_NONINTERACTIVE_CHECK_TIMEOUT_S,
                )
                if auth_proc.returncode != 0:
                    auth_err = (auth_proc.stderr or auth_proc.stdout or b"").decode("utf-8", errors="replace").strip()
                    if sudo_pw:
                        auth_err = auth_err.replace(sudo_pw, "<redacted>")
                    return {
                        "ok": False,
                        "error": f"sudo authentication failed for {self.target}"
                        + (f": {auth_err}" if auth_err else f" (exit {auth_proc.returncode})"),
                    }
                # macOS sudoers scopes non-TTY credentials per parent PID, so a
                # second SSH exec cannot reuse `sudo -v` via `sudo -n`. Using
                # `sudo -k -S -p ""` ignores any cached timestamp and consumes
                # exactly one password line from stdin before exec'ing Python.
                remote_argv = ["sudo", "-k", "-S", "-p", ""] + py_cmd
                call_stdin = sudo_pw.encode("utf-8") + b"\n" + stdin_bytes
            else:
                remote_argv = ["sudo", "-n"] + py_cmd
        else:
            remote_argv = py_cmd

        cmd = ["ssh"] + self.ssh_opts() + ["--", self.target, _quote_remote_argv(remote_argv)]
        self._opened = True
        if stream_output:
            proc = subprocess.run(cmd, input=call_stdin, stdout=subprocess.PIPE, stderr=None, timeout=timeout)
            stderr_text = ""
        else:
            proc = subprocess.run(
                cmd,
                input=call_stdin,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                timeout=timeout,
            )
            stderr_text = (proc.stderr or b"").decode("utf-8", errors="replace").strip()

        stdout_text = (proc.stdout or b"").decode("utf-8", errors="replace")
        if sudo_pw:
            stderr_text = stderr_text.replace(sudo_pw, "<redacted>")

        if not stdout_text.strip():
            return {
                "ok": False,
                "error": f"remote agent ({verb}) exited {proc.returncode} without writing result"
                + (f": {stderr_text}" if stderr_text else ""),
            }
        try:
            data = json.loads(stdout_text)
        except ValueError as exc:
            err_detail = stderr_text or stdout_text.strip()
            if sudo_pw:
                err_detail = err_detail.replace(sudo_pw, "<redacted>")
            return {
                "ok": False,
                "error": f"remote agent ({verb}) returned invalid JSON ({exc}): {err_detail}",
            }
        return data if isinstance(data, dict) else {"ok": False, "error": "non-object agent result"}


# --- Local repository & build helpers ----------------------------------------

def check_git_clean(repo_dir: str, allow_dirty: bool) -> tuple[str, bool, str]:
    """Return (git_revision, git_dirty, gpu_apriltags_revision); fail if dirty without --allow-dirty."""
    rev = ""
    dirty = False
    gpu_rev = ""
    p = subprocess.run(["git", "-C", repo_dir, "rev-parse", "HEAD"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if p.returncode == 0:
        rev = p.stdout.strip()
        st = subprocess.run(["git", "-C", repo_dir, "status", "--porcelain"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        lines = [ln for ln in st.stdout.splitlines() if ln.strip() and not ln.strip().endswith("deploy.toml")]
        dirty = bool(lines)
        if dirty and not allow_dirty:
            preview = "; ".join(lines[:GIT_DIRTY_PREVIEW_MAX_LINES])
            raise RuntimeError(f"working tree has uncommitted changes ({preview}); commit or pass --allow-dirty")
    gpu_dir = os.path.join(repo_dir, "third_party", "gpu-apriltags")
    if os.path.isfile(os.path.join(gpu_dir, "MODULE.bazel")):
        gp = subprocess.run(["git", "-C", gpu_dir, "rev-parse", "HEAD"], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        if gp.returncode == 0:
            gpu_rev = gp.stdout.strip()
    return rev, dirty, gpu_rev


def ensure_submodules_present(repo_dir: str) -> None:
    gpu_module = os.path.join(repo_dir, "third_party", "gpu-apriltags", "MODULE.bazel")
    if not os.path.isfile(gpu_module):
        raise RuntimeError(
            f"third_party/gpu-apriltags submodule is not initialized ({gpu_module} missing); "
            "run: git submodule update --init --recursive"
        )


def check_local_binary_arch(binary_path: str, target_os: str, target_arch: str) -> None:
    if not os.path.isfile(binary_path):
        raise RuntimeError(f"built binary missing at {binary_path}")
    with open(binary_path, "rb") as f:
        hdr = f.read(BINARY_HEADER_READ_BYTES)
    if len(hdr) < BINARY_HEADER_MIN_BYTES:
        raise RuntimeError(f"binary too short: {binary_path}")
    magic = hdr[:BINARY_MAGIC_BYTES]
    if target_os == "Darwin":
        want_cpu = MACHO_CPU_TYPE_ARM64 if target_arch == "arm64" else MACHO_CPU_TYPE_X86_64
        cputype_end = MACHO_CPUTYPE_OFFSET_BYTES + MACHO_UINT32_BYTES
        if magic == MACHO_MAGIC_64_LE:
            if struct.unpack("<I", hdr[MACHO_CPUTYPE_OFFSET_BYTES:cputype_end])[0] == want_cpu:
                return
            raise RuntimeError(f"{binary_path} Mach-O arch != {target_arch}; use --mode remote-build")
        if magic == MACHO_MAGIC_FAT_BE:
            nfat = struct.unpack(">I", hdr[MACHO_CPUTYPE_OFFSET_BYTES:cputype_end])[0]
            slice_count = min(nfat, MACHO_FAT_MAX_SLICES)
            with open(binary_path, "rb") as f:
                data = f.read(MACHO_FAT_HEADER_BYTES + MACHO_FAT_ARCH_STRUCT_BYTES * slice_count)
            for i in range(slice_count):
                off = MACHO_FAT_HEADER_BYTES + i * MACHO_FAT_ARCH_STRUCT_BYTES
                if (
                    off + MACHO_UINT32_BYTES <= len(data)
                    and struct.unpack(">I", data[off:off + MACHO_UINT32_BYTES])[0] == want_cpu
                ):
                    return
        raise RuntimeError(f"{binary_path} is not a {target_os}/{target_arch} binary; use --mode remote-build")
    if target_os == "Linux":
        if magic != ELF_MAGIC:
            raise RuntimeError(f"{binary_path} is not a Linux ELF binary; use --mode remote-build")
        e_machine_end = ELF_E_MACHINE_OFFSET_BYTES + ELF_E_MACHINE_BYTES
        e_machine = struct.unpack("<H", hdr[ELF_E_MACHINE_OFFSET_BYTES:e_machine_end])[0]
        want_m = ELF_MACHINE_AARCH64 if target_arch in ("aarch64", "arm64") else ELF_MACHINE_X86_64
        if e_machine != want_m:
            raise RuntimeError(f"{binary_path} ELF arch != {target_arch}; use --mode remote-build")


def ensure_web_dist_built(repo_dir: str, skip_web: bool, nofetch: bool = False) -> str:
    web_dir = os.path.join(repo_dir, "web")
    dist_dir = os.path.join(web_dir, "dist")
    index_html = os.path.join(dist_dir, "index.html")
    if skip_web:
        if not os.path.isfile(index_html):
            raise RuntimeError(f"--skip-web requested, but {index_html} does not exist; build it with `cd web && pnpm build`")
        return dist_dir
    pnpm = shutil.which("pnpm")
    if not pnpm:
        if os.path.isfile(index_html):
            warn("pnpm not found locally; reusing existing web/dist")
            return dist_dir
        raise RuntimeError("pnpm not found on PATH and web/dist/index.html is missing; install pnpm or pass --skip-web after building web/dist")
    if not os.path.isdir(os.path.join(web_dir, "node_modules")):
        install_cmd = [pnpm, "install", "--frozen-lockfile"] + (["--offline"] if nofetch else [])
        say(f"installing web UI dependencies (pnpm {' '.join(install_cmd[1:])})...")
        p_in = subprocess.run(install_cmd, cwd=web_dir)
        if p_in.returncode != 0:
            if nofetch:
                hint = (
                    "pass --skip-web to reuse existing web/dist or run pnpm install while online"
                    if os.path.isfile(index_html)
                    else "run pnpm install while online before offline --nofetch deploys"
                )
                raise RuntimeError(
                    f"offline pnpm install --frozen-lockfile --offline failed in {web_dir} "
                    f"(exit {p_in.returncode}); {hint}"
                )
            raise RuntimeError(f"pnpm install failed in {web_dir} (exit {p_in.returncode})")
    say("building zero-CDN web UI (pnpm build)...")
    p_b = subprocess.run([pnpm, "build"], cwd=web_dir)
    if p_b.returncode != 0 or not os.path.isfile(index_html):
        raise RuntimeError(f"pnpm build failed in {web_dir} (exit {p_b.returncode})")
    return dist_dir


def _find_local_ssh_pubkey() -> tuple[str, str]:
    ssh_dir = os.path.expanduser("~/.ssh")
    for fn in ("id_ed25519.pub", "id_ecdsa.pub", "id_rsa.pub"):
        p = os.path.join(ssh_dir, fn)
        if os.path.isfile(p):
            with open(p, encoding="utf-8") as f:
                txt = f.read().strip()
            if txt and "\n" not in txt:
                return p, txt
    return "", ""


def _write_or_print_ssh_stanza(alias: str, ip: str, user: str, write_flag: bool) -> None:
    eff_user, bare_host = _split_user_host(ip, user)
    stanza = f"Host {alias}\n  HostName {bare_host}\n" + (f"  User {eff_user}\n" if eff_user else "")
    if not write_flag:
        say("SSH config stanza (add to ~/.ssh/config or re-run with --write-ssh-config):\n" + stanza.rstrip())
        return
    ssh_dir = os.path.expanduser("~/.ssh")
    conf_d = os.path.join(ssh_dir, "config.d")
    os.makedirs(conf_d, mode=MODE_DIR_PRIVATE, exist_ok=True)
    own_file = os.path.join(conf_d, f"vision-{alias}.conf")
    _atomic_write_text(
        own_file,
        "# Managed by FRC vision provision\n" + stanza,
        mode=MODE_FILE_PRIVATE,
    )
    main_cfg = os.path.join(ssh_dir, "config")
    inc_line = "Include config.d/vision-*.conf"
    existing = ""
    if os.path.isfile(main_cfg):
        with open(main_cfg, encoding="utf-8") as f:
            existing = f.read()
    if inc_line not in existing.splitlines():
        _atomic_write_text(
            main_cfg,
            inc_line + "\n\n" + existing,
            mode=MODE_FILE_PRIVATE,
        )
    say(f"wrote SSH config snippet {own_file}")


def _sync_vision_for_remote_build(ssh: SshSession, repo_dir: str, web_dist_dir: str | None) -> str:
    repo_abs = os.path.realpath(repo_dir)
    ensure_submodules_present(repo_abs)
    remote_root = ".cache/frc-vision-remote-build"
    remote_repo = f"{remote_root}/vision"
    ssh.run_const(["mkdir", "-p", remote_repo], check=True)
    excludes = [
        "--exclude", "/bazel-*",
        "--exclude", "/.git",
        "--exclude", "/third_party/gpu-apriltags/.git",
        "--exclude", "/web/node_modules",
        "--exclude", "/web/dist",
        "--exclude", "/dist",
        "--exclude", "/adapters/talos/.bazel*",
        "--exclude", ".DS_Store",
    ]
    say(f"syncing vision (+ gpu-apriltags) -> {ssh.target}:{remote_repo}")
    ssh.rsync_cmd(["-a", "--delete"] + excludes + ["--", repo_abs + "/", f"{ssh.target}:{remote_repo}/"])
    if web_dist_dir and os.path.isfile(os.path.join(web_dist_dir, "index.html")):
        remote_web = f"{remote_repo}/web/dist"
        ssh.run_const(["mkdir", "-p", remote_web], check=True)
        say(f"syncing built web/dist -> {ssh.target}:{remote_web}")
        ssh.rsync_cmd(["-a", "--delete", "--", web_dist_dir + "/", f"{ssh.target}:{remote_web}/"])
    return "vision"


def _clt_softwareupdate_script() -> str:
    # Match ONLY the `* Label: Command Line Tools...` (or legacy `* Command Line Tools...`)
    # line, never the following indented `Title: Command Line Tools...` line on macOS 13.4+.
    return (
        "touch /tmp/.com.apple.dt.CommandLineTools.installondemand.in-progress && "
        "pkg=$(softwareupdate -l 2>/dev/null | "
        "sed -n 's/^[[:space:]]*\\*[[:space:]]*\\(Label:[[:space:]]*\\)\\{0,1\\}\\(.*Command Line Tools.*\\)/\\2/p' | "
        "tail -n 1) && "
        "[ -n \"$pkg\" ] && softwareupdate -i \"$pkg\" --verbose; "
        "rc=$?; rm -f /tmp/.com.apple.dt.CommandLineTools.installondemand.in-progress; exit $rc"
    )


def _print_probe_items(items: list[dict[str, Any]]) -> None:
    for r in items:
        st = r.get("status", "info")
        tag = {
            "ok": _green("ok       "),
            "warn": _yellow("WARN     "),
            "fail": _red("FAIL     "),
            "unmanaged": "unmanaged",
            "info": "info     ",
        }.get(st, st)
        exp = f" (want: {r['expected']})" if st in ("fail", "warn") and r.get("expected") else ""
        say(f"  {tag}  {r['id']}: {r.get('actual', '')}{exp}")
        if st in ("fail", "warn") and r.get("fix"):
            say(f"             fix: {r['fix']}")


def _print_live_summary(
    cfg: dict[str, Any],
    live: dict[str, Any] | None,
    manifest: dict[str, Any] | None,
    rt: dict[str, Any] | None,
) -> None:
    if manifest:
        rev = (manifest.get("git_revision") or "unknown")[:GIT_SHORT_REV_LEN]
        dirty = " (dirty)" if manifest.get("git_dirty") else ""
        say(f"bundle:   {manifest.get('bundle_id', '?')} rev={rev}{dirty} sign={manifest.get('sign_identity') or 'none'}")
    else:
        say("bundle:   none installed yet")
    if rt:
        say(f"service:  manager={rt.get('manager')} loaded={rt.get('loaded')} running={rt.get('running')} pid={rt.get('pid')}")
    if not isinstance(live, dict):
        return
    gpu = "Metal GPU" if live.get("gpu_available") else "CPU fallback"
    cams = live.get("cameras") or []
    nt = live.get("nt4") or {}
    health = live.get("system_health") or {}
    say(
        f"runtime:  {gpu}, cameras={len(cams)}, match_lock={live.get('match_lock')}, "
        f"unsaved={live.get('unsaved_changes')}, uptime={health.get('process_uptime_s', '?')}s, "
        f"thermal={health.get('thermal_state', '?')}"
    )
    nt_addr = nt.get("resolved_address") or "disabled"
    say(
        f"nt4:      enabled={nt.get('enabled')} target={nt_addr} connected={nt.get('connected')} "
        f"clock_synced={nt.get('clock_synced')} publishing={nt.get('publishing_active')}"
    )
    for cam in cams:
        if not isinstance(cam, dict) or cam.get("enabled") is False:
            continue
        os_fault = str(cam.get("os_fault") or "")
        cam_status = str(cam.get("status") or "")
        cname = str(cam.get("name") or cam.get("stable_key") or cam.get("camera_id") or "camera")
        if os_fault == "permission_denied":
            warn(
                f"camera {cname!r} has macOS Camera TCC permission_denied; open Screen Sharing on the Mini, "
                "click Allow for FRCVisionServer (or enable in System Settings > Privacy & Security > Camera), "
                "then restart the service"
            )
        elif cam_status == "fault" or os_fault in ("open_failed", "device_in_use"):
            msg = str(cam.get("fault_message") or "")
            warn(f"camera {cname!r} fault (status={cam_status}, os_fault={os_fault}" + (f": {msg}" if msg else "") + ")")
    if nt.get("warning"):
        warn(f"NT4: {nt['warning']}")
    # Flag if persisted vision_config.json NT4 target differs from deploy.toml.
    if cfg.get("nt_host") and nt.get("server_host") and nt.get("server_host") != cfg["nt_host"]:
        warn(
            f"persisted vision_config.json NT4 host ({nt.get('server_host')}) differs from deploy.toml "
            f"nt_host ({cfg['nt_host']}); update in Web UI and click Save to Mac mini if intended"
        )
    elif cfg.get("team") and not cfg.get("nt_host") and nt.get("team_number") and nt.get("team_number") != cfg["team"]:
        warn(
            f"persisted vision_config.json NT4 team ({nt.get('team_number')}) differs from deploy.toml "
            f"team ({cfg['team']}); update in Web UI and click Save to Mac mini if intended"
        )


def _print_verify_failure_guidance(err_msg: str, failure_kind: str = "") -> None:
    low = err_msg.lower()
    if failure_kind == "nt_unreachable" or "nt4 not connected" in low:
        say(
            "hint: robot NT4 server is unreachable (is the robot powered off?). "
            "Re-run with --allow-no-nt (marks deploy installed_unverified while still checking bundle & cameras) "
            "or --no-rollback."
        )
    elif failure_kind == "camera_tcc_permission_denied" or "os_fault=permission_denied" in low:
        say(
            "hint: macOS Camera TCC approval is required once for FRCVisionServer.app. "
            "Open Screen Sharing on the Mini, click Allow for FRCVisionServer, and re-run "
            "(or pass --allow-no-camera while granting TCC, then run ./vision status)."
        )


def _resolve_ssh_connection_config(target: str, fallback_host: str) -> dict[str, Any]:
    """Resolve effective HostName/HostKeyAlias/Port/IdentityFile via `ssh -G`."""
    resolved: dict[str, Any] = {
        "hostname": fallback_host,
        "host_key_alias": fallback_host,
        "port": None,
        "identity_files": [],
        "identities_only": False,
    }
    try:
        p = subprocess.run(
            ["ssh", "-G", "--", target],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=SSH_CONFIG_RESOLVE_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired):
        return resolved
    if p.returncode != 0:
        return resolved

    explicit_alias = ""
    hostname = ""
    port: int | None = None
    identities_only = False
    all_identities: list[str] = []
    expanded_defaults = {os.path.expanduser(d) for d in _SSH_DEFAULT_IDENTITY_FILES}

    for ln in p.stdout.splitlines():
        parts = ln.strip().split(" ", 1)
        if len(parts) != 2:
            continue
        key, val = parts[0].lower(), parts[1].strip()
        if not val:
            continue
        if key == "hostname":
            hostname = val
        elif key == "hostkeyalias" and val.lower() != "none":
            explicit_alias = val
        elif key == "port":
            try:
                parsed_port = int(val)
                if MIN_TCP_PORT <= parsed_port <= MAX_TCP_PORT and parsed_port != SSH_DEFAULT_PORT:
                    port = parsed_port
            except ValueError:
                pass
        elif key == "identitiesonly":
            identities_only = (val.lower() == "yes")
        elif key == "identityfile":
            if val not in all_identities:
                all_identities.append(val)

    if hostname:
        resolved["hostname"] = hostname
    resolved["host_key_alias"] = explicit_alias or hostname or fallback_host
    resolved["port"] = port
    resolved["identities_only"] = identities_only
    if identities_only:
        resolved["identity_files"] = all_identities
    else:
        resolved["identity_files"] = [
            ident
            for ident in all_identities
            if ident not in _SSH_DEFAULT_IDENTITY_FILES
            and os.path.expanduser(ident) not in expanded_defaults
        ]
    return resolved


def _display_host(target: str, default_user: str = "") -> str:
    """Resolve SSH Host alias to its HostName for clickable http:// URLs."""
    _, bare = _split_user_host(target, default_user)
    if is_ipv4_literal(bare) or "." in bare:
        return bare
    return str(_resolve_ssh_connection_config(target, bare)["hostname"] or bare)


def _expected_nt_address(cfg: dict[str, Any]) -> str:
    if cfg.get("nt_host"):
        return f"{cfg['nt_host']}:{cfg['nt_port']}"
    if cfg.get("team"):
        t = int(cfg["team"])
        return f"10.{t // FRC_TEAM_OCTET_DIVISOR}.{t % FRC_TEAM_OCTET_DIVISOR}.2:{cfg['nt_port']}"
    return ""


def _select_deploy_mode(requested_mode: str, target_os: str, target_arch: str) -> str:
    if requested_mode != "auto":
        return requested_mode
    local_os = platform.system()
    local_arch = platform.machine()
    norm = lambda a: "arm64" if a in ("arm64", "aarch64") else a
    if local_os == target_os and norm(local_arch) == norm(target_arch):
        return "push"
    return "remote-build"


def _resolve_profile_arg(args: argparse.Namespace) -> str | None:
    vals = [
        v
        for v in (
            getattr(args, "global_profile", None),
            getattr(args, "profile", None),
            getattr(args, "net_sub_profile", None),
        )
        if v
    ]
    unique = list(dict.fromkeys(vals))
    if len(unique) > 1:
        raise ValueError(f"conflicting --profile values: {unique[0]!r} vs {unique[1]!r}")
    return unique[0] if unique else None


def _has_explicit_toml_key(cfg: dict[str, Any], section: str, key: str) -> bool:
    raw = cfg.get("raw") or {}
    prof = cfg.get("profile") or ""
    if prof:
        prof_sec = (raw.get("profiles") or {}).get(prof) or {}
        if key in prof_sec:
            return True
    sec = raw.get(section) or {}
    return key in sec


def _host_section_for_cfg(cfg: dict[str, Any]) -> str:
    return f"profiles.{cfg['profile']}" if cfg.get("profile") else "vision_host"


def _verify_service_rpc_timeout_s(verify_timeout_s: float, auto_rollback: bool) -> float:
    """Compute SSH RPC timeout covering verify-service plus worst-case remote auto-rollback."""
    rollback_budget = VERIFY_ROLLBACK_BUDGET_S if auto_rollback else 0.0
    return float(verify_timeout_s) + rollback_budget + AGENT_RPC_SLACK_S


def _verify_rolled_back_service(
    ssh: SshSession,
    cfg: dict[str, Any],
    eff_user: str,
    rb_manifest: dict[str, Any],
    rb_pre_pid: Any,
) -> dict[str, Any]:
    """Verify the rolled-back service comes back alive and serving the previous bundle."""
    return ssh.call_agent(
        "verify-service",
        {
            "prefix": cfg["prefix"],
            "user": eff_user,
            "port": cfg["port"],
            "expected_bundle_id": str(rb_manifest.get("bundle_id") or ""),
            "expected_binary_sha256": str(rb_manifest.get("binary_sha256") or ""),
            "expected_nt_address": _expected_nt_address(cfg),
            "allow_no_camera": True,
            "allow_no_nt": True,
            "auto_rollback": False,
            "pre_pid": rb_pre_pid,
            "timeout_s": DEFAULT_VERIFY_SERVICE_TIMEOUT_S,
        },
        use_sudo=False,
        timeout=_verify_service_rpc_timeout_s(DEFAULT_VERIFY_SERVICE_TIMEOUT_S, auto_rollback=False),
    )


def _report_rollback_health(
    reason_prefix: str,
    rb_current: str,
    rb_verify: dict[str, Any] | None,
) -> None:
    if isinstance(rb_verify, dict):
        if rb_verify.get("ok"):
            fail(f"{reason_prefix}; rolled back to {rb_current} (service health verified)")
            unv = [str(r) for r in (rb_verify.get("unverified_reasons") or []) if r]
            if unv:
                warn("rollback health note: " + "; ".join(unv))
        else:
            fail(
                f"CRITICAL: {reason_prefix}; rolled back to {rb_current}, "
                f"but rolled-back service health check FAILED: {rb_verify.get('error') or 'unknown error'}"
            )
    else:
        fail(f"{reason_prefix}; rolled back to {rb_current}")


# --- Verb handlers -----------------------------------------------------------

def cmd_provision(args: argparse.Namespace, repo_dir: str) -> int:
    cfg = resolve_config(repo_dir, host_override=args.host, profile=_resolve_profile_arg(args))
    if not cfg["address"]:
        cfg["address"] = require_fact(
            cfg, _host_section_for_cfg(cfg), "address", "Vision host IP or SSH host", "10.0.0.253", validate_host
        )
    build_host = bool(args.build_host or cfg["build_host"])
    do_network = bool(args.network)
    if do_network and not (cfg["static_ip"] or cfg["hostname"]):
        fail("--network requires an IPv4 [vision_host].address and/or hostname in deploy.toml")
        return 1
    if do_network and cfg["static_ip"]:
        _check_local_subnet_reachable(cfg["static_ip"], cfg["mask"])
    target = _ssh_target(cfg)
    eff_user, orig_bare_host = _split_user_host(target, cfg["ssh_user"])

    prof_tag = f" [profile={cfg['profile']}]" if cfg.get("profile") else ""
    plan = [
        f"Target vision host: {target}{prof_tag} (prefix {cfg['prefix']}, port {cfg['port']})",
        "Stage 0: constant-command preflight (OS, arch, Xcode CLT, FileVault)",
    ]
    if build_host:
        plan.append("Stage 1 [user TTY, streaming]: install Homebrew + Bazelisk (no Node/pnpm needed on host)")
    plan.append(
        "Stage 2 [sudo]: install SSH public key, harden macOS pmset/updates/Spotlight/TimeMachine/AppNap, "
        f"create {cfg['prefix']}/{{bundles,config,logs,recordings}}"
        + (" + disable Wi-Fi/Bluetooth" if args.radios_off else "")
    )
    if build_host and not args.skip_build_proof:
        plan.append("Stage 3 [streaming]: sync vision + warm Bazel cache + verify offline --nofetch //server:vision_server build")
    if do_network:
        plan.append(
            f"Stage 4 [sudo apply + non-root confirm, {DEFAULT_NETWORK_ROLLBACK_TIMEOUT_S}s auto-rollback]: "
            f"set {cfg['interface']} "
            f"{cfg['static_ip'] or '(unchanged)'} / {cfg['mask']}"
            + (f" gw {cfg['router']}" if cfg["router"] else "")
            + (f", hostname={cfg['hostname']}" if cfg["hostname"] else "")
        )
    if args.write_ssh_config:
        plan.append("Write ~/.ssh/config.d/vision-<hostname>.conf snippet")

    say(_bold("Plan:"))
    for step in plan:
        say(f"  - {step}")
    if args.dry_run:
        say("dry-run complete: no changes made to laptop or vision host")
        return 0

    with SshSession(target, dry_run=False) as ssh:
        s0 = ssh.stage0_probe()
        if not eff_user and s0.get("user"):
            eff_user = validate_user(str(s0["user"]))
        say(f"connected: {s0['os']} {s0['arch']}" + (f" macOS {s0.get('macos_version', '')}" if s0["os"] == "Darwin" else ""))

        if s0["os"] == "Darwin":
            if s0.get("filevault") and s0["filevault"] != "FileVault is Off.":
                warn(
                    f"FileVault is '{s0['filevault']}': turn off in System Settings > Privacy & Security > FileVault, "
                    "wait for decryption, reboot, then re-run this command."
                )
            if not s0["clt_ok"]:
                say("Xcode Command Line Tools are not installed (macOS /usr/bin/python3 stub cannot run yet).")
                if args.yes or confirm_action("Attempt headless Command Line Tools install via softwareupdate (needs internet + sudo)?"):
                    clt_script = _clt_softwareupdate_script()
                    tty = ["-tt"] if sys.stdin.isatty() else []
                    sudo_argv = (["sudo"] if sys.stdin.isatty() else ["sudo", "-n"]) + ["sh", "-c", clt_script]
                    p = subprocess.run(["ssh"] + tty + ssh.ssh_opts() + ["--", target, _quote_remote_argv(sudo_argv)])
                    if p.returncode != 0:
                        fail("headless CLT install failed; run `xcode-select --install` on the Mini, then re-run this command")
                        return 1
                else:
                    fail("run `xcode-select --install` on the Mini, then re-run this command")
                    return 1

        if build_host:
            say("Stage 1: checking/installing Homebrew + Bazelisk in user session...")
            bh = ssh.call_agent("setup-build-host", {}, use_sudo=False, timeout=None, tty_if_interactive=True, stream_output=True)
            if not bh.get("ok"):
                fail(bh.get("error") or "build-host setup failed")
                return 1

        key_path, pubkey = _find_local_ssh_pubkey()
        if key_path:
            say(f"using existing SSH public key {key_path}")

        apply_req = {
            "prefix": cfg["prefix"],
            "user": eff_user,
            "port": cfg["port"],
            "ip": cfg["static_ip"] if do_network else "",
            "mask": cfg["mask"],
            "router": cfg["router"] if do_network else "",
            "interface": cfg["interface"],
            "hostname": cfg["hostname"] if do_network else "",
            "competition_radios_off": bool(args.radios_off),
            "build_host": build_host,
            "sign_identity": cfg["sign_identity"],
            "ssh_public_key": pubkey,
            "ssh_connection": s0.get("ssh_connection", ""),
        }
        say("Stage 2: hardening host and preparing storage...")
        res = ssh.call_agent("apply", apply_req, use_sudo=True, timeout=AGENT_APPLY_TIMEOUT_S)
        _print_probe_items(res.get("items", []))
        if res.get("error"):
            fail(str(res["error"]))
        for err in res.get("errors", []):
            fail(err)
        stage2_failed = not bool(res.get("ok"))
        if stage2_failed:
            failing_ids = [
                str(item.get("id"))
                for item in (res.get("items") or [])
                if isinstance(item, dict) and item.get("status") == "fail" and item.get("id")
            ]
            if failing_ids:
                fail(f"Stage 2 failing check(s): {', '.join(failing_ids)}")

        if build_host and not args.skip_build_proof and not stage2_failed:
            say("Stage 3: syncing vision and proving offline --nofetch build on host...")
            repo_name = _sync_vision_for_remote_build(ssh, repo_dir, web_dist_dir=None)
            bres = ssh.call_agent(
                "remote-build",
                {
                    "repo_name": repo_name,
                    "disk_cache_max_gb": cfg["disk_cache_max_gb"],
                    "verify_nofetch": True,
                    "install": False,
                },
                use_sudo=False,
                timeout=None,
                stream_output=True,
            )
            if not bres.get("ok"):
                fail(f"offline --nofetch verification build failed: {bres.get('error', 'unknown error')}")
                return 1
            say("verified offline --nofetch //server:vision_server build succeeded")

        if do_network and stage2_failed:
            fail("skipping Stage 4 (--network) because Stage 2 failed; resolve errors above and re-run")
            return 1

        if do_network and s0["os"] == "Darwin" and (cfg["static_ip"] or cfg["hostname"]):
            orig_ssh_cfg = _resolve_ssh_connection_config(target, orig_bare_host)
            confirm_host_key_alias = str(orig_ssh_cfg["host_key_alias"] or orig_bare_host)
            confirm_ssh_kwargs: dict[str, Any] = {}
            if orig_ssh_cfg.get("port") is not None:
                confirm_ssh_kwargs["port"] = orig_ssh_cfg["port"]
            if orig_ssh_cfg.get("identity_files"):
                confirm_ssh_kwargs["identity_files"] = orig_ssh_cfg["identity_files"]
            if orig_ssh_cfg.get("identities_only"):
                confirm_ssh_kwargs["identities_only"] = True

            tx_id = secrets.token_hex(NETWORK_TX_ID_BYTES)
            apply_delay_s = int(
                os.environ.get("VISION_TEST_APPLY_DELAY_S", str(DEFAULT_NETWORK_APPLY_DELAY_S))
            )
            net_req = {
                "user": eff_user,
                "interface": cfg["interface"],
                "ip": cfg["static_ip"],
                "mask": cfg["mask"],
                "router": cfg["router"],
                "hostname": cfg["hostname"],
                "tx_id": tx_id,
                "rollback_timeout_s": DEFAULT_NETWORK_ROLLBACK_TIMEOUT_S,
                "apply_delay_s": apply_delay_s,
            }
            say(
                "Stage 4: applying transactional static network "
                f"(auto-reverts in {DEFAULT_NETWORK_ROLLBACK_TIMEOUT_S}s unless confirmed)..."
            )
            nres = ssh.call_agent(
                "apply-network",
                net_req,
                use_sudo=True,
                timeout=AGENT_SERVICE_OP_TIMEOUT_S,
            )
            if not nres.get("ok"):
                fail(f"network change failed: {nres.get('error')}")
                return 1
            if nres.get("changed"):
                ssh.close()
                if apply_delay_s > 0:
                    time.sleep(apply_delay_s)
                new_target = f"{eff_user}@{cfg['static_ip']}" if (cfg["static_ip"] and eff_user) else (cfg["static_ip"] or target)
                say(f"reconnecting to {new_target} (HostKeyAlias={confirm_host_key_alias}) to confirm {tx_id} (no sudo required)...")
                confirmed = False
                last_err = "no response before deadline"
                deadline = time.monotonic() + NETWORK_CONFIRM_DEADLINE_S
                while time.monotonic() < deadline:
                    try:
                        with SshSession(new_target, host_key_alias=confirm_host_key_alias, **confirm_ssh_kwargs) as ssh2:
                            cres = ssh2.call_agent(
                                "confirm-network",
                                {
                                    "tx_id": tx_id,
                                    "interface": cfg["interface"],
                                    "ip": cfg["static_ip"],
                                    "hostname": cfg["hostname"],
                                },
                                use_sudo=False,
                                timeout=NETWORK_CONFIRM_RPC_TIMEOUT_S,
                            )
                            if cres.get("ok") and cres.get("confirmed"):
                                confirmed = True
                                say(f"confirmed static network on {new_target}: {cres.get('actual')}")
                                break
                            last_err = str(cres.get("error") or cres)
                    except Exception as exc:
                        last_err = str(exc)
                    time.sleep(NETWORK_CONFIRM_POLL_INTERVAL_S)
                if not confirmed:
                    fail(
                        f"could not confirm network at {new_target} ({last_err}); "
                        f"host will auto-revert in <= {DEFAULT_NETWORK_ROLLBACK_TIMEOUT_S}s"
                    )
                    return 1
        elif do_network and s0["os"] != "Darwin":
            warn("--network static Ethernet configuration is not managed on Linux")

        if cfg["hostname"] and (cfg["static_ip"] or cfg["address"]):
            _write_or_print_ssh_stanza(cfg["hostname"], cfg["static_ip"] or cfg["address"], eff_user, bool(args.write_ssh_config))

        if not res.get("ok"):
            fail("provisioning finished with failing check(s) above; resolve them and re-run")
            return 1
        say(_green(f"vision host {target} provisioned cleanly"))
        if s0["os"] == "Darwin":
            say("Next: ensure Auto-Login is enabled for Aqua camera access (System Settings > Users & Groups), then run `./vision deploy --enable-boot`.")
        return 0


def _sync_assets_to_host(
    ssh: SshSession,
    *,
    models_dir: str | None = None,
    fields_dir: str | None = None,
) -> tuple[int, int]:
    """Sync installed laptop models/fields to the target host for offline competition use."""
    local_models = models_dir if models_dir is not None else model_assets.default_models_dir()
    local_fields = fields_dir if fields_dir is not None else model_assets.default_fields_dir()
    dirs_to_sync: list[tuple[str, str, int]] = []
    for sub, local_dir in (("models", local_models), ("fields", local_fields)):
        if os.path.isdir(local_dir):
            items = [e for e in os.listdir(local_dir) if not e.startswith(".")]
            if items:
                dirs_to_sync.append((sub, local_dir, len(items)))
    if not dirs_to_sync:
        say("no local ~/.config/frc-vision/{models,fields} assets to sync (run `./vision models sync` first)")
        return 0, 0

    remote_subdirs = [f".config/frc-vision/{sub}" for sub, _, _ in dirs_to_sync]
    ssh.run_const(["mkdir", "-p"] + remote_subdirs, check=True)
    synced_models = 0
    synced_fields = 0
    for sub, local_dir, count in dirs_to_sync:
        say(f"syncing {count} {sub} asset(s) -> {ssh.target}:~/.config/frc-vision/{sub}/")
        ssh.rsync_cmd([
            "-a",
            "--exclude", ".DS_Store",
            "--exclude", ".*.tmp.*",
            "--exclude", ".*.staging.*",
            "--exclude", ".*.old.*",
            "--",
            local_dir.rstrip("/") + "/",
            f"{ssh.target}:.config/frc-vision/{sub}/",
        ])
        if sub == "models":
            synced_models = count
        else:
            synced_fields = count
    return synced_models, synced_fields


def cmd_models(args: argparse.Namespace, repo_dir: str) -> int:
    catalog = model_assets.load_catalog(repo_dir)
    models_dir = args.models_dir or model_assets.default_models_dir()
    fields_dir = args.fields_dir or model_assets.default_fields_dir()

    if args.models_cmd == "list":
        rows: list[dict[str, Any]] = []
        for entry in catalog["assets"]:
            installed = model_assets.is_entry_installed(entry, models_dir, fields_dir)
            rows.append({
                "id": entry["id"],
                "name": entry["name"],
                "kind": entry["kind"],
                "runtime": entry["runtime"],
                "target_dir": entry["target_dir"],
                "default_sync": entry["default_sync"],
                "size_bytes": entry["size_bytes"],
                "installed": installed,
                "path": model_assets.resolve_entry_path(entry, models_dir, fields_dir),
            })
        if args.json:
            print(json.dumps({"models_dir": models_dir, "fields_dir": fields_dir, "assets": rows}, indent=2))
            return 0
        say(f"Asset directories: models={models_dir}, fields={fields_dir}")
        header = f"  {'ID':32s} {'KIND':9s} {'DEF':4s} {'SIZE':10s} {'STATUS':10s} NAME"
        print(_bold(header))
        for r in rows:
            raw_status = f"{'installed' if r['installed'] else 'missing':10s}"
            status_str = _green(raw_status) if r["installed"] else _yellow(raw_status)
            def_str = "yes" if r["default_sync"] else "no"
            size_str = model_assets.format_size_mib(int(r["size_bytes"]))
            print(
                f"  {r['id']:32s} {r['kind']:9s} {def_str:4s} {size_str:10s} "
                f"{status_str} {r['name']}"
            )
        return 0

    if args.models_cmd == "sync":
        if args.all and args.id:
            fail("--all cannot be combined with --id")
            return EXIT_CODE_USAGE_ERROR
        res = model_assets.sync_catalog(
            catalog,
            models_dir,
            fields_dir,
            all_assets=bool(args.all),
            ids=args.id or None,
            offline_check=bool(args.offline_check),
            log_fn=say,
            warn_fn=warn,
        )
        if args.offline_check:
            if res["ok"]:
                say(_green(f"offline-check OK: {len(res['installed'])} asset(s) verified"))
                return 0
            fail(f"offline-check FAILED: {len(res['missing'])} asset(s) missing or invalid")
            return 1
        say(
            _green(
                f"models sync complete: {len(res['downloaded'])} downloaded, "
                f"{len(res['installed'])} already installed"
            )
        )
        return 0

    fail(f"unknown models subcommand: {args.models_cmd}")
    return EXIT_CODE_USAGE_ERROR


def cmd_deploy(args: argparse.Namespace, repo_dir: str) -> int:
    if args.enable_boot and args.no_restart:
        fail("--enable-boot activates the boot service and cannot be combined with --no-restart")
        return EXIT_CODE_USAGE_ERROR

    cfg = resolve_config(
        repo_dir,
        host_override=args.host,
        sign_override=args.sign,
        profile=_resolve_profile_arg(args),
    )
    if not cfg["address"]:
        cfg["address"] = require_fact(
            cfg, _host_section_for_cfg(cfg), "address", "Vision host IP or SSH host", "10.0.0.253", validate_host
        )
    target = _ssh_target(cfg)
    eff_user, _ = _split_user_host(target, cfg["ssh_user"])

    git_rev, git_dirty, gpu_rev = check_git_clean(repo_dir, allow_dirty=bool(args.allow_dirty))
    nt_desc = (
        f"--nt-host {cfg['nt_host']}:{cfg['nt_port']}"
        if cfg["nt_host"]
        else (f"--nt-team {cfg['team']} (port {cfg['nt_port']})" if cfg["team"] else f"default localhost:{cfg['nt_port']}")
    )

    sign_desc = (
        "auto (FRC Vision Local Signer)"
        if cfg["sign_identity"] == "auto"
        else (cfg["sign_identity"] or "ad-hoc (com.frc.vision.server)")
    )
    prof_tag = f" [profile={cfg['profile']}]" if cfg.get("profile") else ""
    plan = [
        f"Target vision host: {target}{prof_tag} (prefix {cfg['prefix']}, HTTP :{cfg['port']}, NT4 {nt_desc})",
        f"Source revision:    {git_rev[:GIT_SHORT_REV_LEN] or 'nogit'}" + (" (dirty)" if git_dirty else ""),
        f"Web UI:             {'reuse existing web/dist (--skip-web)' if args.skip_web else ('build locally offline via pnpm (--nofetch)' if args.nofetch else 'build locally via pnpm build')}",
        f"Build mode:         {args.mode}" + (" --nofetch" if args.nofetch else "") + " (auto: push on matching OS/arch, remote-build across OS/arch)",
        f"Layout & signing:   {cfg['layout']}, sign={sign_desc}",
        f"Offline assets:     {'skip (--skip-assets)' if getattr(args, 'skip_assets', False) else 'rsync ~/.config/frc-vision/{models,fields} -> target host'}",
        "Safety gate:        refuse if Match Lock ON or unsaved Web UI changes (override with --force)",
        "Activation:         " + ("install only (--no-restart)" if args.no_restart else ("install + enable boot + kickstart + live /api/state verify" if args.enable_boot else "install + kickstart + live /api/state verify")),
    ]
    say(_bold("Plan:"))
    for step in plan:
        say(f"  - {step}")
    if args.dry_run:
        say("dry-run complete: nothing built or deployed")
        return 0

    web_dist_dir = ensure_web_dist_built(repo_dir, skip_web=bool(args.skip_web), nofetch=bool(args.nofetch))

    with SshSession(target, dry_run=False) as ssh:
        s0 = ssh.stage0_probe()
        if not eff_user and s0.get("user"):
            eff_user = validate_user(str(s0["user"]))
        if s0["os"] == "Darwin" and not s0["clt_ok"]:
            fail("Xcode Command Line Tools missing on target; run `./vision provision` first")
            return 1

        # Pre-build safety gate.
        probe = ssh.call_agent(
            "probe",
            {"prefix": cfg["prefix"], "user": eff_user, "port": cfg["port"]},
            use_sudo=False,
        )
        gate = probe.get("gate") or {}
        if not gate:
            fail(probe.get("error") or "pre-build probe failed without safety gate verdict")
            return 1
        if gate.get("classification") != "CONFIRMED_SAFE" and not args.force:
            fail(f"REFUSED deploy (pre-build safety gate): {gate.get('code')} ({gate.get('detail')})")
            return 1

        mode = _select_deploy_mode(args.mode, s0["os"], s0["arch"])
        say(f"selected deploy mode: {mode} (local {platform.system()}/{platform.machine()} -> target {s0['os']}/{s0['arch']})")

        common_install_req: dict[str, Any] = {
            "prefix": cfg["prefix"],
            "user": eff_user,
            "port": cfg["port"],
            "layout": cfg["layout"],
            "nt_team": cfg["team"],
            "nt_host": cfg["nt_host"],
            "nt_port": cfg["nt_port"],
            "sign_identity": cfg["sign_identity"],
            "git_revision": git_rev,
            "git_dirty": git_dirty,
            "gpu_apriltags_revision": gpu_rev,
            "force": bool(args.force),
        }

        if mode == "push":
            say("building //server:vision_server (-c opt" + (", --nofetch" if args.nofetch else "") + ") locally...")
            bazel_bin = local_dev.find_bazel()
            build_cmd = [bazel_bin, "build"] + (["--nofetch"] if args.nofetch else []) + ["-c", "opt", "//server:vision_server"]
            pb = subprocess.run(build_cmd, cwd=repo_dir)
            if pb.returncode != 0:
                fail(f"local bazel build failed (exit {pb.returncode})")
                return 1
            bin_dir = local_dev.resolve_bazel_bin_dir(repo_dir, bazel_bin, opt=True)
            bin_local = os.path.join(bin_dir, "server", "vision_server")
            check_local_binary_arch(bin_local, s0["os"], s0["arch"])

            stage_rel = f".cache/frc-vision-remote-build/stage_{secrets.token_hex(STAGE_DIR_TOKEN_BYTES)}"
            ssh.run_const(["mkdir", "-p", f"{stage_rel}/web/dist", f"{stage_rel}/layouts"], check=True)
            say(f"uploading binary + web/dist + layouts -> {target}:{stage_rel}")
            ssh.rsync_cmd(["-a", "--", bin_local, f"{target}:{stage_rel}/vision_server"])
            ssh.rsync_cmd(["-a", "--delete", "--", web_dist_dir + "/", f"{target}:{stage_rel}/web/dist/"])
            ssh.rsync_cmd(["-a", "--", os.path.join(repo_dir, "core", "data") + "/", f"{target}:{stage_rel}/layouts/"])

            inst_req = dict(common_install_req, stage_rel=stage_rel, cleanup_stage=True)
            inst = ssh.call_agent("install", inst_req, use_sudo=False, timeout=AGENT_DEFAULT_TIMEOUT_S)
        else:
            repo_name = _sync_vision_for_remote_build(ssh, repo_dir, web_dist_dir=web_dist_dir)
            rb_req = dict(
                common_install_req,
                repo_name=repo_name,
                disk_cache_max_gb=cfg["disk_cache_max_gb"],
                verify_nofetch=False,
                nofetch=bool(args.nofetch),
                install=True,
            )
            inst = ssh.call_agent("remote-build", rb_req, use_sudo=False, timeout=None, stream_output=True)

        if not inst.get("ok"):
            fail(inst.get("error") or "install failed")
            return 1
        bundle_id = str(inst.get("bundle_id") or "")
        expected_sha = str((inst.get("manifest") or {}).get("binary_sha256") or "")
        say(f"installed bundle {bundle_id} (config/logs/recordings preserved)")

        if not getattr(args, "skip_assets", False):
            _sync_assets_to_host(ssh)

        if args.no_restart:
            say("bundle staged as current (--no-restart); service was not restarted")
            return 0

        # macOS Aqua LaunchAgent runs as the robot user (no sudo!). Linux systemd needs sudo.
        need_sudo_restart = (s0["os"] != "Darwin")
        auto_rb = not bool(args.no_rollback)
        try:
            rres = ssh.call_agent(
                "gate-and-restart",
                {
                    "prefix": cfg["prefix"],
                    "user": eff_user,
                    "port": cfg["port"],
                    "enable_boot": bool(args.enable_boot),
                    "force": bool(args.force),
                },
                use_sudo=need_sudo_restart,
                timeout=AGENT_SERVICE_OP_TIMEOUT_S,
            )
        except (subprocess.TimeoutExpired, OSError) as exc:
            rres = {
                "ok": False,
                "error": f"gate-and-restart transport/timeout error: {exc}",
            }
        if not rres.get("ok"):
            restart_err = str(rres.get("error") or "service restart failed")
            if not auto_rb:
                warn(
                    f"installed_unverified: service restart failed ({restart_err}); "
                    f"keeping bundle {bundle_id} (--no-rollback)"
                )
            elif inst.get("previous"):
                gate_cls = str((rres.get("gate") or {}).get("classification") or "")
                gate_refused = gate_cls in ("REFUSED", "UNKNOWN")
                no_aqua = (rres.get("aqua_session_active") is False)
                warn(f"service restart failed ({restart_err}); rolling back current -> {inst.get('previous')}...")
                rb = ssh.call_agent(
                    "rollback",
                    {"prefix": cfg["prefix"], "user": eff_user, "port": cfg["port"], "force": True},
                    use_sudo=False,
                )
                if not rb.get("ok"):
                    fail(
                        f"CRITICAL: service restart failed ({restart_err}); "
                        f"rollback also failed: {rb.get('error')}"
                    )
                    return 1
                rb_current = str(rb.get("current") or inst.get("previous"))
                rb_manifest = rb.get("manifest") or {}
                if gate_refused or no_aqua:
                    fail(
                        f"service restart failed ({restart_err}); "
                        f"restored current symlink to {rb_current} without restarting live service"
                    )
                else:
                    r_rb = ssh.call_agent(
                        "gate-and-restart",
                        {"prefix": cfg["prefix"], "user": eff_user, "port": cfg["port"], "enable_boot": False, "force": True},
                        use_sudo=need_sudo_restart,
                        timeout=AGENT_SERVICE_OP_TIMEOUT_S,
                    )
                    if not r_rb.get("ok"):
                        fail(
                            f"CRITICAL: service restart failed ({restart_err}); "
                            f"rolled back symlink to {rb_current} but rollback restart failed: {r_rb.get('error')}"
                        )
                        return 1
                    rb_verify = _verify_rolled_back_service(ssh, cfg, eff_user, rb_manifest, r_rb.get("pre_pid"))
                    _report_rollback_health(f"service restart failed ({restart_err})", rb_current, rb_verify)
            else:
                fail(restart_err)
            return 1

        disp_host = _display_host(target, cfg["ssh_user"])
        if args.skip_verify:
            say(_yellow(
                f"installed_unverified: http://{disp_host}:{cfg['port']}/ "
                "(post-restart verification skipped via --skip-verify; run ./vision status to verify)"
            ))
            warn(
                "WARNING: --skip-verify used — deployment was NOT verified "
                "(cameras, NT4, and running SHA-256 unchecked)!"
            )
            return 0

        say("verifying live vision_server /api/state after restart...")
        verify_rpc_timeout_s = _verify_service_rpc_timeout_s(
            DEFAULT_VERIFY_SERVICE_TIMEOUT_S,
            auto_rollback=auto_rb,
        )
        try:
            vres = ssh.call_agent(
                "verify-service",
                {
                    "prefix": cfg["prefix"],
                    "user": eff_user,
                    "port": cfg["port"],
                    "expected_bundle_id": bundle_id,
                    "expected_binary_sha256": expected_sha,
                    "expected_nt_address": _expected_nt_address(cfg),
                    "allow_no_camera": bool(args.allow_no_camera),
                    "allow_no_nt": bool(args.allow_no_nt),
                    "auto_rollback": auto_rb,
                    "pre_pid": rres.get("pre_pid"),
                    "timeout_s": DEFAULT_VERIFY_SERVICE_TIMEOUT_S,
                },
                use_sudo=False,
                timeout=verify_rpc_timeout_s,
            )
        except subprocess.TimeoutExpired:
            fail(
                f"verify-service timed out after {verify_rpc_timeout_s:g}s while waiting for "
                "post-restart verification/rollback; probing live host status..."
            )
            try:
                status_probe = ssh.call_agent(
                    "probe",
                    {"prefix": cfg["prefix"], "user": eff_user, "port": cfg["port"]},
                    use_sudo=False,
                    timeout=AGENT_SERVICE_OP_TIMEOUT_S,
                )
            except (OSError, RuntimeError, subprocess.TimeoutExpired) as probe_exc:
                fail(
                    f"unable to probe active bundle after verify-service timeout ({probe_exc}); "
                    "run `./vision status` to inspect host state"
                )
            else:
                if status_probe.get("error") and not status_probe.get("bundle_manifest") and not status_probe.get("runtime"):
                    fail(
                        f"status probe failed after verify-service timeout ({status_probe['error']}); "
                        "run `./vision status` to inspect host state"
                    )
                else:
                    active_manifest = status_probe.get("bundle_manifest")
                    active_bundle = (
                        (active_manifest or {}).get("bundle_id")
                        or status_probe.get("current_bundle")
                        or "unknown"
                    )
                    say(f"post-timeout host status: active bundle is {active_bundle}")
                    _print_live_summary(
                        cfg,
                        status_probe.get("live_state"),
                        active_manifest,
                        status_probe.get("runtime"),
                    )
            return 1
        if not vres.get("ok"):
            err_text = str(vres.get("error") or "unknown verification error")
            failure_kind = str(vres.get("failure_kind") or "")
            if not auto_rb:
                warn(
                    f"installed_unverified: post-restart verification failed ({err_text}); "
                    f"keeping bundle {bundle_id} (--no-rollback)"
                )
                _print_verify_failure_guidance(err_text, failure_kind)
            elif vres.get("rolled_back"):
                rb = vres.get("rollback") or {}
                rb_current = str(rb.get("current") or "previous")
                rb_manifest = rb.get("manifest") or {}
                rb_restart = vres.get("rollback_restart") or {}
                rb_verify = vres.get("rollback_verify")
                if not rb_restart.get("ok"):
                    r_rb = ssh.call_agent(
                        "gate-and-restart",
                        {"prefix": cfg["prefix"], "user": eff_user, "port": cfg["port"], "enable_boot": False, "force": True},
                        use_sudo=need_sudo_restart,
                        timeout=AGENT_SERVICE_OP_TIMEOUT_S,
                    )
                    if not r_rb.get("ok"):
                        fail(
                            f"CRITICAL: post-restart verification failed ({err_text}); "
                            f"auto-rolled back to {rb_current} "
                            f"but restart failed: {r_rb.get('error')}"
                        )
                        _print_verify_failure_guidance(err_text, failure_kind)
                        return 1
                    rb_verify = _verify_rolled_back_service(ssh, cfg, eff_user, rb_manifest, r_rb.get("pre_pid"))
                elif rb_verify is None:
                    rb_verify = _verify_rolled_back_service(ssh, cfg, eff_user, rb_manifest, rb_restart.get("pre_pid"))
                _report_rollback_health(
                    f"post-restart verification failed ({err_text})",
                    rb_current,
                    rb_verify,
                )
                _print_verify_failure_guidance(err_text, failure_kind)
            elif inst.get("previous"):
                warn(f"post-restart verification failed ({err_text}); rolling back to previous bundle...")
                rb = ssh.call_agent(
                    "rollback",
                    {"prefix": cfg["prefix"], "user": eff_user, "port": cfg["port"], "force": True},
                    use_sudo=False,
                )
                if rb.get("ok"):
                    rb_current = str(rb.get("current") or inst.get("previous"))
                    rb_manifest = rb.get("manifest") or {}
                    r_rb = ssh.call_agent(
                        "gate-and-restart",
                        {"prefix": cfg["prefix"], "user": eff_user, "port": cfg["port"], "enable_boot": False, "force": True},
                        use_sudo=need_sudo_restart,
                        timeout=AGENT_SERVICE_OP_TIMEOUT_S,
                    )
                    if not r_rb.get("ok"):
                        fail(
                            f"CRITICAL: post-restart verification failed ({err_text}); "
                            f"rolled back symlink to {rb_current} but restart failed: {r_rb.get('error')}"
                        )
                    else:
                        rb_verify = _verify_rolled_back_service(ssh, cfg, eff_user, rb_manifest, r_rb.get("pre_pid"))
                        _report_rollback_health(
                            f"post-restart verification failed ({err_text})",
                            rb_current,
                            rb_verify,
                        )
                else:
                    fail(f"CRITICAL: post-restart verification failed ({err_text}); rollback also failed: {rb.get('error')}")
                _print_verify_failure_guidance(err_text, failure_kind)
            else:
                fail(f"post-restart verification failed: {err_text}")
                _print_verify_failure_guidance(err_text, failure_kind)
            return 1
        _print_live_summary(cfg, vres.get("live_state"), vres.get("manifest"), vres.get("runtime"))
        if vres.get("verification_status") == "installed_unverified":
            reasons = [str(r) for r in (vres.get("unverified_reasons") or []) if r]
            if reasons:
                warn("installed_unverified: " + "; ".join(reasons))
            say(_yellow(
                f"installed_unverified: http://{disp_host}:{cfg['port']}/ "
                "(re-run ./vision status once robot/cameras are ready)"
            ))
        else:
            say(_green(f"deployed and verified: http://{disp_host}:{cfg['port']}/"))
        return 0


def cmd_status(args: argparse.Namespace, repo_dir: str) -> int:
    cfg = resolve_config(repo_dir, host_override=args.host, profile=_resolve_profile_arg(args))
    if not cfg["address"]:
        cfg["address"] = require_fact(
            cfg, _host_section_for_cfg(cfg), "address", "Vision host IP or SSH host", "10.0.0.253", validate_host
        )
    target = _ssh_target(cfg)
    eff_user, _ = _split_user_host(target, cfg["ssh_user"])
    if args.dry_run:
        say(f"dry-run: would probe {target} (prefix={cfg['prefix']}, port={cfg['port']})")
        return 0
    with SshSession(target) as ssh:
        s0 = ssh.stage0_probe()
        if not eff_user and s0.get("user"):
            eff_user = validate_user(str(s0["user"]))
        if s0["os"] == "Darwin" and not s0["clt_ok"]:
            fail("Xcode Command Line Tools missing on target; run `./vision provision` first")
            return 1
        res = ssh.call_agent(
            "probe",
            {
                "prefix": cfg["prefix"],
                "user": eff_user,
                "port": cfg["port"],
                "interface": cfg["interface"],
                "ip": cfg["static_ip"],
                "mask": cfg["mask"],
                "router": cfg["router"],
                "hostname": cfg["hostname"],
                "build_host": cfg["build_host"],
            },
            use_sudo=False,
        )
        if res.get("error") and not res.get("items"):
            fail(str(res["error"]))
            return 1
        disp_host = _display_host(target, cfg["ssh_user"])
        say(_bold(f"Vision host: {target} ({res.get('platform')} {res.get('arch')}) — http://{disp_host}:{cfg['port']}/"))
        _print_live_summary(cfg, res.get("live_state"), res.get("bundle_manifest"), res.get("runtime"))
        gate = res.get("gate") or {}
        say(f"gate:     {gate.get('classification', '?')} ({gate.get('code', '?')}) — {gate.get('detail', '')}")
        bad = [i for i in res.get("items", []) if i.get("status") in ("fail", "warn")]
        if bad:
            say(_bold("Host warnings/failures:"))
            _print_probe_items(bad)
        return 0 if (res.get("runtime") or {}).get("running") else 1


def cmd_check(args: argparse.Namespace, repo_dir: str) -> int:
    cfg = resolve_config(repo_dir, host_override=args.host, profile=_resolve_profile_arg(args))
    if not cfg["address"]:
        cfg["address"] = require_fact(
            cfg, _host_section_for_cfg(cfg), "address", "Vision host IP or SSH host", "10.0.0.253", validate_host
        )
    target = _ssh_target(cfg)
    eff_user, _ = _split_user_host(target, cfg["ssh_user"])
    with SshSession(target) as ssh:
        s0 = ssh.stage0_probe()
        if not eff_user and s0.get("user"):
            eff_user = validate_user(str(s0["user"]))
        if s0["os"] == "Darwin" and not s0["clt_ok"]:
            fail("Xcode Command Line Tools missing on target; run `./vision provision` first")
            return 1
        res = ssh.call_agent(
            "probe",
            {
                "prefix": cfg["prefix"],
                "user": eff_user,
                "port": cfg["port"],
                "interface": cfg["interface"],
                "ip": cfg["static_ip"],
                "mask": cfg["mask"],
                "router": cfg["router"],
                "hostname": cfg["hostname"],
                "competition_radios_off": bool(args.radios_off),
                "build_host": cfg["build_host"],
            },
            use_sudo=False,
        )
        if res.get("error") and not res.get("items"):
            fail(str(res["error"]))
            return 1
        say(_bold(f"Audit: {target} ({res.get('platform')} {res.get('arch')})"))
        _print_probe_items(res.get("items", []))
        return 0 if res.get("ok") else 1


def cmd_rollback(args: argparse.Namespace, repo_dir: str) -> int:
    cfg = resolve_config(repo_dir, host_override=args.host, profile=_resolve_profile_arg(args))
    if not cfg["address"]:
        cfg["address"] = require_fact(
            cfg, _host_section_for_cfg(cfg), "address", "Vision host IP or SSH host", "10.0.0.253", validate_host
        )
    target = _ssh_target(cfg)
    eff_user, _ = _split_user_host(target, cfg["ssh_user"])
    if args.dry_run:
        say(f"dry-run: would gate, swap {cfg['prefix']}/current <-> previous, and restart on {target}")
        return 0
    with SshSession(target) as ssh:
        s0 = ssh.stage0_probe()
        if not eff_user and s0.get("user"):
            eff_user = validate_user(str(s0["user"]))
        rb = ssh.call_agent(
            "rollback",
            {"prefix": cfg["prefix"], "user": eff_user, "port": cfg["port"], "force": bool(args.force)},
            use_sudo=False,
        )
        if not rb.get("ok"):
            fail(rb.get("error") or "rollback failed")
            return 1
        manifest = rb.get("manifest") or {}
        say(f"rolled back current -> {rb.get('current')} (bundle {manifest.get('bundle_id', '?')})")
        if args.no_restart:
            return 0
        rres = ssh.call_agent(
            "gate-and-restart",
            {"prefix": cfg["prefix"], "user": eff_user, "port": cfg["port"], "enable_boot": False, "force": bool(args.force)},
            use_sudo=(s0["os"] != "Darwin"),
        )
        if not rres.get("ok"):
            fail(rres.get("error") or "restart after rollback failed")
            return 1
        if args.skip_verify:
            say(_yellow("rollback installed_unverified (post-restart verification skipped via --skip-verify)"))
            warn(
                "WARNING: --skip-verify used — rollback was NOT verified "
                "(cameras, NT4, and running SHA-256 unchecked)!"
            )
            return 0
        vres = ssh.call_agent(
            "verify-service",
            {
                "prefix": cfg["prefix"],
                "user": eff_user,
                "port": cfg["port"],
                "expected_bundle_id": str(manifest.get("bundle_id") or ""),
                "expected_binary_sha256": str(manifest.get("binary_sha256") or ""),
                "expected_nt_address": _expected_nt_address(cfg),
                "allow_no_camera": bool(args.allow_no_camera),
                "allow_no_nt": bool(args.allow_no_nt),
                "auto_rollback": False,
                "pre_pid": rres.get("pre_pid"),
                "timeout_s": DEFAULT_VERIFY_SERVICE_TIMEOUT_S,
            },
            use_sudo=False,
            timeout=_verify_service_rpc_timeout_s(DEFAULT_VERIFY_SERVICE_TIMEOUT_S, auto_rollback=False),
        )
        if not vres.get("ok"):
            err_text = str(vres.get("error") or "unknown verification error")
            fail(f"verification after rollback failed: {err_text}")
            _print_verify_failure_guidance(err_text, str(vres.get("failure_kind") or ""))
            return 1
        _print_live_summary(cfg, vres.get("live_state"), vres.get("manifest"), vres.get("runtime"))
        if vres.get("verification_status") == "installed_unverified":
            reasons = [str(r) for r in (vres.get("unverified_reasons") or []) if r]
            if reasons:
                warn("installed_unverified: " + "; ".join(reasons))
            say(_yellow("rollback installed_unverified (re-run ./vision status once robot/cameras are ready)"))
        else:
            say(_green("rollback verified live"))
        return 0


def cmd_logs(args: argparse.Namespace, repo_dir: str) -> int:
    cfg = resolve_config(repo_dir, host_override=args.host, profile=_resolve_profile_arg(args))
    if not cfg["address"]:
        cfg["address"] = require_fact(
            cfg, _host_section_for_cfg(cfg), "address", "Vision host IP or SSH host", "10.0.0.253", validate_host
        )
    target = _ssh_target(cfg)
    if args.dry_run:
        rot_note = " (with rotation/truncation)" if args.rotate else ""
        say(f"dry-run: would read last {args.lines} lines{rot_note} of {cfg['prefix']}/logs/vision_server.{{out,err}}.log on {target}")
        return 0
    with SshSession(target) as ssh:
        res = ssh.call_agent(
            "logs",
            {"prefix": cfg["prefix"], "lines": args.lines, "rotate": bool(args.rotate)},
            use_sudo=False,
        )
        if not res.get("ok"):
            fail(res.get("error") or "logs failed")
            return 1
        rotated = res.get("rotated") or []
        if rotated:
            say(f"rotated log file(s): {', '.join(str(r) for r in rotated)}")
        oversized = res.get("oversized_files") or {}
        if isinstance(oversized, dict) and oversized:
            summary = ", ".join(
                f"{fname} ({size / BYTES_PER_MIB:.1f} MiB)"
                for fname, size in sorted(oversized.items())
            )
            warn(f"oversized log file(s) detected: {summary}; run `./vision logs --rotate` to rotate & truncate safely")
        for name, text in (res.get("files") or {}).items():
            print(_bold(f"=== {res.get('logs_dir')}/{name} ==="))
            print(text.rstrip() if text.strip() else "(empty)")
        return 0


def cmd_fetch(args: argparse.Namespace, repo_dir: str) -> int:
    cfg = resolve_config(repo_dir, host_override=args.host, profile=_resolve_profile_arg(args))
    if not cfg["address"]:
        cfg["address"] = require_fact(
            cfg, _host_section_for_cfg(cfg), "address", "Vision host IP or SSH host", "10.0.0.253", validate_host
        )
    target = _ssh_target(cfg)
    dest = os.path.abspath(args.dest)
    if args.dry_run:
        say(
            f"dry-run: would copy {target}:{cfg['prefix']}/{{logs,config}}"
            + (" + recordings" if args.recordings else "")
            + f" -> {dest}"
        )
        return 0
    os.makedirs(dest, exist_ok=True)
    with SshSession(target) as ssh:
        for sub in ("logs", "config") + (("recordings",) if args.recordings else ()):
            sub_dest = os.path.join(dest, sub)
            os.makedirs(sub_dest, exist_ok=True)
            say(f"fetching {target}:{cfg['prefix']}/{sub}/ -> {sub_dest}/")
            ssh.rsync_cmd(["-a", "--", f"{target}:{cfg['prefix']}/{sub}/", sub_dest + "/"])
    say(_green(f"fetched into {dest}"))
    return 0


def cmd_clean(args: argparse.Namespace, repo_dir: str) -> int:
    if args.include_cache and (args.bundles_only or args.keep_cache):
        fail("--include-cache cannot be combined with --bundles-only or --keep-cache")
        return EXIT_CODE_USAGE_ERROR

    cfg = resolve_config(repo_dir, host_override=args.host, profile=_resolve_profile_arg(args))
    if not cfg["address"]:
        cfg["address"] = require_fact(
            cfg, _host_section_for_cfg(cfg), "address", "Vision host IP or SSH host", "10.0.0.253", validate_host
        )
    target = _ssh_target(cfg)
    clean_opts = {
        "prefix": cfg["prefix"],
        "keep": args.keep,
        "bundles_only": bool(args.bundles_only),
        "keep_cache": bool(args.keep_cache),
        "include_cache": bool(args.include_cache),
    }
    with SshSession(target) as ssh:
        preview = ssh.call_agent("clean", dict(clean_opts, apply=False), use_sudo=False)
        if not preview.get("ok"):
            fail(preview.get("error") or "clean preview failed")
            return 1
        bundles = preview.get("bundles", [])
        caches = preview.get("cache_targets", [])
        preserved_caches = preview.get("preserved_caches", [])
        total_mb = preview.get("total_bytes", 0) / BYTES_PER_MIB
        if preserved_caches:
            pres_mb = sum(c.get("bytes", 0) for c in preserved_caches) / BYTES_PER_MIB
            say(
                f"preserving {len(preserved_caches)} offline build/Bazel cache(s) ({pres_mb:.1f} MiB; "
                "pass --include-cache to remove them)"
            )
        if not bundles and not caches:
            say("nothing to clean (config, logs, recordings, and offline caches preserved)")
            return 0
        if args.include_cache and caches:
            warn(
                "including offline build/Bazel caches (--include-cache): removing them breaks "
                "offline --nofetch deploys until rebuilt with internet"
            )
        say(_bold(f"Clean preview ({total_mb:.1f} MiB; config/logs/recordings preserved):"))
        for b in bundles:
            say(f"  bundle: {b['path']} ({b['bytes'] / BYTES_PER_MIB:.1f} MiB)")
        for c in caches:
            say(f"  cache:  {c['path']} ({c['bytes'] / BYTES_PER_MIB:.1f} MiB)")
        if args.dry_run:
            say("dry-run complete: nothing deleted")
            return 0
        if caches:
            prompt = f"Remove {len(bundles)} old bundle(s) and {len(caches)} cache path(s)?"
        else:
            prompt = f"Remove {len(bundles)} old bundle(s)?"
        if not args.yes and not confirm_action(prompt):
            say("cancelled; nothing deleted")
            return 1
        res = ssh.call_agent("clean", dict(clean_opts, apply=True), use_sudo=False)
        if not res.get("ok"):
            fail(res.get("error") or "clean failed")
            return 1
        say(_green(f"removed {len(res.get('removed', []))} item(s) ({total_mb:.1f} MiB); config/logs/recordings preserved"))
        return 0


def cmd_network(args: argparse.Namespace, repo_dir: str) -> int:
    """Delegate `./vision network ...` to standalone deploy/frc_net.py with deploy.toml defaults."""
    profile = _resolve_profile_arg(args)
    net_cmd = getattr(args, "net_cmd", "")
    is_local = bool(getattr(args, "local", False))

    if is_local and profile:
        raise ValueError("--profile cannot be combined with --local")

    if net_cmd == "scan":
        cfg = resolve_config(repo_dir, profile=profile)
        if args.team is None and not args.subnet and cfg["team"] is not None:
            args.team = cfg["team"]
        return frc_net.dispatch(args)

    if is_local:
        if net_cmd == "static" and args.team is None and not args.ip:
            cfg = resolve_config(repo_dir)
            if cfg["team"] is not None:
                args.team = cfg["team"]
        return frc_net.dispatch(args)

    if net_cmd == "hostname":
        if args.name:
            cfg = resolve_config(repo_dir, host_override=args.host_or_name, profile=profile)
            args.host_or_name = _ssh_target(cfg)
        else:
            cfg = resolve_config(repo_dir, profile=profile)
            if cfg["address"] and "@" not in args.host_or_name:
                args.name = args.host_or_name
                args.host_or_name = _ssh_target(cfg)
        return frc_net.dispatch(args)

    # Remote status / static / dhcp / radios: inherit host, explicit interface, and team from deploy.toml.
    cli_host = getattr(args, "host", None)
    cfg = resolve_config(repo_dir, host_override=cli_host, profile=profile)
    if cfg["address"]:
        args.host = _ssh_target(cfg)
    if (
        hasattr(args, "interface")
        and not args.interface
        and _has_explicit_toml_key(cfg, "vision_host", "interface")
    ):
        args.interface = cfg["interface"]
    if net_cmd == "static" and args.team is None and not args.ip and cfg["team"] is not None:
        args.team = cfg["team"]
    return frc_net.dispatch(args)


def cmd_setup_signing(args: argparse.Namespace, repo_dir: str) -> int:
    cfg = resolve_config(
        repo_dir,
        host_override=args.host,
        sign_override=args.sign,
        profile=_resolve_profile_arg(args),
    )
    if not cfg["address"]:
        cfg["address"] = require_fact(
            cfg, _host_section_for_cfg(cfg), "address", "Vision host IP or SSH host", "10.0.0.253", validate_host
        )
    target = _ssh_target(cfg)
    eff_user, _ = _split_user_host(target, cfg["ssh_user"])
    if args.dry_run:
        say(
            f"dry-run: would create & unlock local macOS codesigning identity ({cfg['sign_identity']}) "
            f"and install System.keychain codeSign trust on {target} (via sudo)"
        )
        return 0
    with SshSession(target) as ssh:
        s0 = ssh.stage0_probe()
        if not eff_user and s0.get("user"):
            eff_user = validate_user(str(s0["user"]))
        if s0["os"] != "Darwin":
            say(f"signing setup skipped: {target} is {s0['os']} (macOS only)")
            return 0
        res = ssh.call_agent(
            "ensure-signing",
            {"user": eff_user, "sign_identity": cfg["sign_identity"], "trust_system": True},
            use_sudo=True,
            timeout=AGENT_SERVICE_OP_TIMEOUT_S,
        )
        if not res.get("ok"):
            fail(res.get("error") or "ensure-signing failed")
            return 1
        say(_green(f"signing identity ready on {target}: {res.get('sign_identity')}"))
        if res.get("system_trusted"):
            say("System.keychain codeSign trust: installed (prevents Local Network privacy re-prompts across deploys)")
        if res.get("keychain"):
            say(f"keychain: {res['keychain']} (first deploy with this identity requires one user Allow click at the screen for Camera/Local Network)")
        return 0


# --- CLI parser --------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="vision",
        description="Theia — FRC Vision local dev, provisioning, and deployment CLI",
    )
    p.add_argument("--repo", default="", help="Vision repository root (defaults to cwd)")
    p.add_argument(
        "--profile",
        dest="global_profile",
        metavar="PROFILE",
        default=None,
        help="Named host profile from [profiles.<name>] in deploy.toml (overrides [vision_host]/[robot] defaults)",
    )
    sub = p.add_subparsers(dest="verb", required=True)

    local_dev.register_subparsers(sub)

    p_models = sub.add_parser("models", help="List or sync SHA-256 verified ML models and 3D field CAD (.glb) assets")
    models_sub = p_models.add_subparsers(dest="models_cmd", required=True)
    p_m_list = models_sub.add_parser("list", help="List catalog assets and local installation status")
    p_m_list.add_argument("--models-dir", default=None, help="Override local ML models directory")
    p_m_list.add_argument("--fields-dir", default=None, help="Override local 3D fields directory")
    p_m_list.add_argument("--json", action="store_true", help="Output JSON")

    p_m_sync = models_sub.add_parser("sync", help="Download and SHA-256 verify catalog assets locally")
    p_m_sync.add_argument("--all", action="store_true", help="Download all catalog assets (not just defaults)")
    p_m_sync.add_argument("--id", action="append", default=[], metavar="ID", help="Specific asset ID or filename to sync (repeatable)")
    p_m_sync.add_argument("--offline-check", action="store_true", help="Verify installed assets offline without network access")
    p_m_sync.add_argument("--models-dir", default=None, help="Override local ML models directory")
    p_m_sync.add_argument("--fields-dir", default=None, help="Override local 3D fields directory")

    def _add_profile_arg(sp: argparse.ArgumentParser) -> None:
        sp.add_argument(
            "--profile",
            default=None,
            help="Named host profile from [profiles.<name>] in deploy.toml",
        )

    p_net = sub.add_parser(
        "network",
        help="Manage macOS FRC Ethernet IP, DHCP, hostnames, radios, and subnet scan (delegates to deploy/frc_net.py)",
    )
    _add_profile_arg(p_net)
    net_sub = p_net.add_subparsers(dest="net_cmd", required=True)
    frc_net.add_network_subcommands(net_sub)
    for sp in net_sub.choices.values():
        sp.add_argument(
            "--profile",
            dest="net_sub_profile",
            default=None,
            help="Named host profile from [profiles.<name>] in deploy.toml",
        )

    p_prov = sub.add_parser("provision", help="Harden vision host, SSH key, Bazelisk toolchain, and optional --network")
    p_prov.add_argument("host", nargs="?", default=None, help="Override vision_host.address (e.g. outliers@10.0.0.253)")
    _add_profile_arg(p_prov)
    p_prov.add_argument("--dry-run", action="store_true")
    p_prov.add_argument("--build-host", action="store_true", help="Install Homebrew + Bazelisk toolchain")
    p_prov.add_argument("--skip-build-proof", action="store_true", help="Skip Stage 3 offline --nofetch build proof")
    p_prov.add_argument(
        "--network",
        action="store_true",
        help=(
            "Apply static Ethernet IP/hostname from deploy.toml "
            f"({DEFAULT_NETWORK_ROLLBACK_TIMEOUT_S}s rollback)"
        ),
    )
    p_prov.add_argument("--radios-off", action="store_true", help="Disable competition radios (Wi-Fi/BT)")
    p_prov.add_argument("--write-ssh-config", action="store_true", help="Write ~/.ssh/config.d/vision-<host>.conf")
    p_prov.add_argument("--yes", action="store_true", help="Accept non-destructive prompts (e.g. headless CLT)")

    p_dep = sub.add_parser("deploy", help="Build web UI + vision_server, gate, install atomically, restart, verify")
    p_dep.add_argument("host", nargs="?", default=None, help="Override vision_host.address")
    _add_profile_arg(p_dep)
    p_dep.add_argument("--mode", choices=("auto", "push", "remote-build"), default="auto")
    p_dep.add_argument("--enable-boot", action="store_true", help="Write/update LaunchAgent or systemd unit and start")
    p_dep.add_argument("--no-restart", action="store_true", help="Install bundle as current without restarting service")
    p_dep.add_argument("--skip-web", action="store_true", help="Reuse existing web/dist instead of running pnpm build")
    p_dep.add_argument("--skip-assets", action="store_true", help="Skip syncing local ~/.config/frc-vision/{models,fields} assets to target host")
    p_dep.add_argument("--nofetch", action="store_true", help="Build offline without fetching Bazel or web UI (pnpm --offline) dependencies")
    p_dep.add_argument("--allow-no-camera", action="store_true", help="Allow post-deploy verification even if cameras report fault/absent (marks installed_unverified)")
    p_dep.add_argument("--allow-no-nt", action="store_true", help="Allow post-deploy verification even if NT4 server is not connected (marks installed_unverified)")
    p_dep.add_argument("--no-rollback", action="store_true", help="Keep newly installed bundle as installed_unverified if post-restart verification fails")
    p_dep.add_argument("--skip-verify", action="store_true", help="Skip post-restart /api/state verification and report installed_unverified")
    p_dep.add_argument("--sign", default=None, help="macOS codesign identity (overrides deploy.toml sign_identity)")
    p_dep.add_argument("--allow-dirty", action="store_true", help="Allow deploying with uncommitted local edits")
    p_dep.add_argument("--force", action="store_true", help="Override Match Lock / unsaved Web UI changes safety gate")
    p_dep.add_argument("--dry-run", action="store_true")

    p_st = sub.add_parser("status", help="Inspect vision service, bundle manifest, GPU, cameras, NT4, Match Lock")
    p_st.add_argument("host", nargs="?", default=None)
    _add_profile_arg(p_st)
    p_st.add_argument("--dry-run", action="store_true")

    p_chk = sub.add_parser("check", help="Read-only host audit with exact fix commands")
    p_chk.add_argument("host", nargs="?", default=None)
    _add_profile_arg(p_chk)
    p_chk.add_argument("--radios-off", action="store_true")

    p_rb = sub.add_parser("rollback", help="Safe pre-gated atomic rollback to previous bundle + live verify")
    p_rb.add_argument("host", nargs="?", default=None)
    _add_profile_arg(p_rb)
    p_rb.add_argument("--no-restart", action="store_true")
    p_rb.add_argument("--allow-no-camera", action="store_true")
    p_rb.add_argument("--allow-no-nt", action="store_true")
    p_rb.add_argument("--skip-verify", action="store_true")
    p_rb.add_argument("--force", action="store_true")
    p_rb.add_argument("--dry-run", action="store_true")

    p_logs = sub.add_parser("logs", help="Read bounded tail of vision_server stdout/stderr logs (+ optional --rotate)")
    p_logs.add_argument("host", nargs="?", default=None)
    _add_profile_arg(p_logs)
    p_logs.add_argument("--lines", type=int, default=DEFAULT_LOG_TAIL_LINES)
    p_logs.add_argument(
        "--rotate",
        action="store_true",
        help="Safely rotate & truncate active vision_server log files before printing tail",
    )
    p_logs.add_argument("--dry-run", action="store_true")

    p_fetch = sub.add_parser("fetch", help="Copy logs + vision_config.json backup (+ optional --recordings)")
    p_fetch.add_argument("dest", help="Local destination directory")
    p_fetch.add_argument("host", nargs="?", default=None)
    _add_profile_arg(p_fetch)
    p_fetch.add_argument("--recordings", action="store_true", help="Also copy /opt/frc-vision/recordings")
    p_fetch.add_argument("--dry-run", action="store_true")

    p_clean = sub.add_parser(
        "clean",
        help="Preview sizes and prune old bundles (preserves offline build caches unless --include-cache; never config/logs/recordings)",
    )
    p_clean.add_argument("host", nargs="?", default=None)
    _add_profile_arg(p_clean)
    p_clean.add_argument(
        "--keep",
        type=int,
        default=DEFAULT_CLEAN_KEEP_BUNDLES,
        help=f"Number of newest bundles to keep (default: {DEFAULT_CLEAN_KEEP_BUNDLES})",
    )
    p_clean.add_argument(
        "--bundles-only",
        action="store_true",
        help="Prune old bundles only (preserve all cache directories)",
    )
    p_clean.add_argument(
        "--keep-cache",
        action="store_true",
        help="Explicitly preserve offline remote-build and Bazel disk caches (default safe behavior)",
    )
    p_clean.add_argument(
        "--include-cache",
        action="store_true",
        help="Also remove ~/.cache/frc-vision-{remote-build,bazel-disk,bazel-repo} (requires internet before next --nofetch deploy)",
    )
    p_clean.add_argument("--yes", action="store_true")
    p_clean.add_argument("--dry-run", action="store_true")

    p_sign = sub.add_parser("setup-signing", help="Create & unlock local macOS code signing identity for TCC persistence")
    p_sign.add_argument("host", nargs="?", default=None)
    _add_profile_arg(p_sign)
    p_sign.add_argument("--sign", default=None, help="Override sign_identity (default: deploy.toml / auto)")
    p_sign.add_argument("--dry-run", action="store_true")

    return p


def main(argv: list[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    cli_argv, extra_args = local_dev.split_passthrough_argv(raw_argv)
    parser = build_parser()
    args = parser.parse_args(cli_argv)
    repo_dir = args.repo or os.environ.get("BUILD_WORKSPACE_DIRECTORY") or os.getcwd()
    if extra_args and args.verb not in ("dev", "run"):
        fail(f"extra `--` pass-through arguments are only supported for `dev` and `run`, not `{args.verb}`")
        return EXIT_CODE_USAGE_ERROR
    if getattr(args, "global_profile", None) and args.verb in ("dev", "run", "models"):
        fail(f"--profile is only supported for remote host verbs, not `{args.verb}`")
        return EXIT_CODE_USAGE_ERROR
    handlers = {
        "dev": lambda a, r: local_dev.cmd_dev(a, r, extra_args=extra_args),
        "run": lambda a, r: local_dev.cmd_run(a, r, extra_args=extra_args),
        "models": cmd_models,
        "network": cmd_network,
        "provision": cmd_provision,
        "deploy": cmd_deploy,
        "status": cmd_status,
        "check": cmd_check,
        "rollback": cmd_rollback,
        "logs": cmd_logs,
        "fetch": cmd_fetch,
        "clean": cmd_clean,
        "setup-signing": cmd_setup_signing,
    }
    try:
        return handlers[args.verb](args, repo_dir)
    except (ValueError, RuntimeError, FileNotFoundError, subprocess.TimeoutExpired) as exc:
        fail(str(exc))
        return 1
    except KeyboardInterrupt:
        fail("interrupted")
        return EXIT_CODE_SIGINT


if __name__ == "__main__":
    sys.exit(main())
