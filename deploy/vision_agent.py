#!/usr/bin/env python3
"""Stdlib-only Python 3.9+ remote host agent for standalone FRC Vision.

Runs on the target vision coprocessor (Apple Silicon macOS Mac mini or Linux),
streamed over stdin by deploy/vision_cli.py (no remote agent or request/result
files written to user-owned ~/.cache).

Every privileged and unprivileged action uses fixed-argv subprocess calls (no
shell interpolation).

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
import signal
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
TALOS_AGENT_LABEL_MACOS = "org.talos.robot"
BUNDLE_IDENTIFIER = "com.frc.vision.server"
CANONICAL_APP_BUNDLE_NAME = "FRCVisionServer.app"
BUNDLE_APP_PAYLOAD_DIR = "app_payload"
SYSTEMD_UNIT = "frc-vision.service"

SAFE_PATH_RE = re.compile(r"^[A-Za-z0-9._/+:-]+\Z")
USER_RE = re.compile(r"^[a-z_][a-z0-9_-]{0,31}\Z")
HOSTNAME_RE = re.compile(r"^[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?\Z")
IFACE_RE = re.compile(r"^[A-Za-z0-9 ._/-]{1,64}\Z")
TX_ID_RE = re.compile(r"^[a-f0-9]{8,64}\Z")
LAYOUT_NAME_RE = re.compile(r"^[A-Za-z0-9._-]+\.json\Z")
SIGN_ID_RE = re.compile(r"^[A-Za-z0-9 .,:_()/@+-]{1,128}\Z")
BUNDLE_ID_RE = re.compile(r"^[A-Za-z0-9._-]{1,96}\Z")
STAGE_REL_RE = re.compile(r"^\.cache/frc-vision-remote-build/stage_[0-9a-f]{12,}\Z")
MIN_IPV4_PREFIX_LEN = 1
MAX_IPV4_PREFIX_LEN = 31
IPV4_LIMITED_BROADCAST = ipaddress.IPv4Address("255.255.255.255")

NET_TX_DIR = os.environ.get("VISION_NET_TX_DIR", "/var/db/frc-vision")
NET_RECOVER_LABEL = "com.frc.vision.net-recover"
NET_RECOVER_PLIST = os.environ.get(
    "VISION_NET_RECOVER_PLIST",
    "/Library/LaunchDaemons/com.frc.vision.net-recover.plist",
)
NET_RECOVER_AGENT = os.environ.get(
    "VISION_NET_RECOVER_AGENT",
    "/Library/Application Support/FRCVision/vision_agent.py",
)

DEFAULT_SIGN_IDENTITY_NAME = "FRC Vision Local Signer"
SIGNING_KEYCHAIN_NAME = "frc-vision-signing.keychain-db"
SYSTEM_KEYCHAIN_PATH = "/Library/Keychains/System.keychain"
CODESIGN_POLICY_OID = "1.2.840.113635.100.1.3"  # Apple X.509 Code Signing Policy OID.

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
    "AutomaticDownload",
    "AutomaticallyInstallMacOSUpdates",
    "CriticalUpdateInstall",
    "SplatEnabled",
]
SU_RECOMMENDED_OFF = [
    "AutomaticCheckEnabled",
    "ConfigDataInstall",
]

# Network ports, TCP bounds, and FRC team limits (kept in sync with vision_cli.py/local_dev.py;
# vision_agent.py is streamed standalone over stdin and must not import sibling modules).
DEFAULT_HTTP_PORT = 5805  # FRC team-use range 5800-5810 for vision dashboard/API.
DEFAULT_NT4_PORT = 5810   # WPILib NetworkTables 4 standard TCP port.
MIN_TCP_PORT = 1
MAX_TCP_PORT = 65535      # 16-bit unsigned TCP port ceiling.
MIN_FRC_TEAM_NUMBER = 1
MAX_FRC_TEAM_NUMBER = 25599  # 10.TE.AM.2 IPv4 octet limit (TE <= 255, AM <= 99).
FRC_TEAM_OCTET_DIVISOR = 100  # Splits team number into 10.(team // 100).(team % 100).2.

# Subprocess command timeouts and POSIX/GNU shell exit codes.
CMD_DEFAULT_TIMEOUT_S = 60.0
CMD_KILL_DRAIN_TIMEOUT_S = 5.0
CMD_KILL_WAIT_TIMEOUT_S = 1.0
USER_OP_TIMEOUT_S = 120.0
SYSCTL_TIMEOUT_S = 5.0
BINARY_SELF_CHECK_TIMEOUT_S = 15.0
SYNC_CMD_TIMEOUT_S = 15.0
EXIT_CODE_USAGE_ERROR = 2
EXIT_CODE_TIMEOUT = 124        # Matches GNU timeout exit status.
EXIT_CODE_CMD_NOT_FOUND = 127  # POSIX shell command-not-found exit status.

# Local HTTP probing and post-restart service verification timings.
HTTP_OK_STATUS = 200
FETCH_JSON_DEFAULT_TIMEOUT_S = 2.0
LOCAL_API_STATE_TIMEOUT_S = 1.5
DEFAULT_VERIFY_SERVICE_TIMEOUT_S = 15.0
DEFAULT_ROLLBACK_VERIFY_TIMEOUT_S = 10.0  # Post-rollback health confirmation window.
VERIFY_SERVICE_POLL_INTERVAL_S = 0.5
VERIFY_MIN_FRESH_UPTIME_WINDOW_S = 30.0
VERIFY_FRESH_UPTIME_MARGIN_S = 5.0

# Service manager (launchd / systemd) restart policies and control timeouts.
LAUNCHD_THROTTLE_INTERVAL_S = 2
SYSTEMD_RESTART_SEC_S = 2
LAUNCHCTL_PRINT_TIMEOUT_S = 10.0
LAUNCHCTL_MUTATE_TIMEOUT_S = 15.0
LAUNCHCTL_UNLOAD_TIMEOUT_S = 5.0
LAUNCHCTL_UNLOAD_PROBE_TIMEOUT_S = 5.0
LAUNCHCTL_UNLOAD_POLL_INTERVAL_S = 0.1
LAUNCHCTL_TEARDOWN_GRACE_S = 0.25  # Grace for TCP socket & USB camera release before bootstrap.
SYSTEMCTL_CMD_TIMEOUT_S = 30.0

# Codesigning, keychain, certificate, and secret/temp token parameters.
SECURITY_INTERACTIVE_DEFAULT_TIMEOUT_S = 30.0
KEYCHAIN_CMD_TIMEOUT_S = 15.0
KEYCHAIN_LOCK_TIMEOUT_S = 3600  # 1 hour auto-lock for dedicated signing keychain.
OPENSSL_CMD_TIMEOUT_S = 30.0
CODESIGN_CMD_TIMEOUT_S = 30.0
SIGNING_RSA_KEY_BITS = 2048
SIGNING_CERT_VALIDITY_DAYS = 3650  # ~10-year self-signed local codesigning certificate.
SECRET_TOKEN_BYTES = 24            # 192-bit hex passphrase / Match Lock unlock token.
P12_EXPORT_PASSWORD_BYTES = 16     # 128-bit transient PKCS#12 export password.
TMP_SUFFIX_BYTES = 6
PLIST_TMP_SUFFIX_BYTES = 4
BUNDLE_COLLISION_SUFFIX_BYTES = 2

# Transactional static network configuration defaults and bounds.
DEFAULT_NETWORK_ROLLBACK_TIMEOUT_S = 45
MIN_NETWORK_ROLLBACK_TIMEOUT_S = 1
MAX_NETWORK_ROLLBACK_TIMEOUT_S = 300
DEFAULT_NETWORK_APPLY_DELAY_S = 2
MIN_NETWORK_APPLY_DELAY_S = 0
MAX_NETWORK_APPLY_DELAY_S = 15
NETWORK_ROLLBACK_POLL_INTERVAL_S = 0.25
MAX_COMPUTER_NAME_LEN = 255

# Host audit, disk, cache, hashing, log tail, and bundle retention bounds.
MIN_MACOS_VERSION = (15, 0)  # Apple Silicon Metal production floor (macOS 15.0+).
DEFAULT_MIN_FREE_DISK_GIB = 30
CRITICAL_FREE_DISK_GIB = 10
KIB_PER_GIB = 1024 * 1024  # df -k reports 1 KiB blocks.
DF_MIN_LINES = 2
DF_AVAILABLE_COL_IDX = 3
DF_MIN_COLS = 4
SSH_CONNECTION_SERVER_IP_IDX = 2
SSH_CONNECTION_MIN_FIELDS = 3
MACOS_INTERACTIVE_UID_MIN = 500  # Open Directory interactive user UIDs start at 501 (>= 500).
MACOS_NOBODY_UID = 65534         # Exclude nobody (65534) and system daemon accounts.
DEFAULT_DISK_CACHE_MAX_GB = 20
MIN_DISK_CACHE_MAX_GB = 2
MAX_DISK_CACHE_MAX_GB = 500
SHA256_READ_CHUNK_BYTES = 65536              # 64 KiB streaming hash buffer.
BAZELISK_WRAPPER_SCAN_BYTES = 1024 * 1024    # Scan first 1 MiB for bazelisk wrapper marker.
GIT_SHORT_REV_LEN = 12
DEFAULT_LOG_TAIL_LINES = 80
MIN_LOG_TAIL_LINES = 1
MAX_LOG_TAIL_LINES = 2000
LOG_TAIL_READ_CHUNK_BYTES = 8192             # 8 KiB backward read chunk for bounded log tailing.
MAX_LOG_TAIL_BYTES = 256 * 1024              # 256 KiB per-file tail cap so logs never OOM or bloat SSH JSON.
MAX_LOG_FILE_BYTES = 50 * 1024 * 1024        # 50 MiB per-stream threshold before safe copy-truncate rotation.
MAX_LOG_BACKUP_BYTES = 10 * 1024 * 1024      # 10 MiB max tail retained per rotated backup file.
MAX_ROTATED_LOG_BACKUPS = 3                  # Keep .1..3 rotated backups per stream (~30 MiB max history).
LOG_ROTATE_COPY_CHUNK_BYTES = 65536          # 64 KiB streaming copy buffer during log rotation.
LOG_STREAM_FILENAMES = ("vision_server.out.log", "vision_server.err.log")
SHA1_HEX_LEN = 40                            # 40-hex-char SHA-1 certificate fingerprint length.
APPLE_ISSUED_IDENTITY_PREFIXES = (
    "Developer ID ",
    "Apple Development",
    "Apple Distribution",
    "Mac Developer",
    "3rd Party Mac Developer",
)
DEFAULT_CLEAN_KEEP_BUNDLES = 3
MIN_CLEAN_KEEP_BUNDLES = 1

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

# POSIX permission modes and masks.
MODE_DIR_PRIVATE = 0o700
MODE_DIR_PUBLIC = 0o755
MODE_FILE_PRIVATE = 0o600
MODE_FILE_PUBLIC = 0o644
MODE_GROUP_WORLD_MASK = 0o077
MODE_GROUP_WORLD_WRITE_MASK = 0o022
MODE_ALL_WRITE_MASK = 0o222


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
    timeout: Optional[float] = CMD_DEFAULT_TIMEOUT_S,
    env: Optional[Dict[str, str]] = None,
    cwd: Optional[str] = None,
    capture: bool = True,
    stdin_text: Optional[str] = None,
    user: Optional[int] = None,
    group: Optional[int] = None,
    extra_groups: Optional[List[int]] = None,
) -> subprocess.CompletedProcess:
    merged_env = _with_brew_path(env)
    # Interactive TTY commands (capture=False, timeout=None, e.g. sudo -v) need the
    # controlling terminal; all timed/captured commands run in their own session
    # so timeout cleanup can kill the entire process group without orphans.
    use_new_session = capture or (timeout is not None) or (stdin_text is not None)
    popen_kwargs: Dict[str, Any] = {}
    if user is not None:
        popen_kwargs["user"] = user
    if group is not None:
        popen_kwargs["group"] = group
    if extra_groups is not None:
        popen_kwargs["extra_groups"] = extra_groups
    proc: Optional[subprocess.Popen] = None
    try:
        proc = subprocess.Popen(
            argv,
            stdin=subprocess.PIPE if stdin_text is not None else None,
            stdout=subprocess.PIPE if capture else None,
            stderr=subprocess.PIPE if capture else None,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=merged_env,
            cwd=cwd,
            start_new_session=use_new_session,
            **popen_kwargs,
        )
        out, err = proc.communicate(input=stdin_text, timeout=timeout)
        return subprocess.CompletedProcess(
            argv,
            proc.returncode,
            out if out is not None else "",
            err if err is not None else "",
        )
    except FileNotFoundError:
        return subprocess.CompletedProcess(argv, EXIT_CODE_CMD_NOT_FOUND, "", f"{argv[0]}: not found")
    except subprocess.TimeoutExpired as exc:
        if proc is not None:
            if use_new_session:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                except OSError:
                    try:
                        proc.kill()
                    except OSError:
                        pass
            else:
                try:
                    proc.kill()
                except OSError:
                    pass
            try:
                proc.communicate(timeout=CMD_KILL_DRAIN_TIMEOUT_S)
            except (OSError, subprocess.TimeoutExpired):
                try:
                    proc.wait(timeout=CMD_KILL_WAIT_TIMEOUT_S)
                except (OSError, subprocess.TimeoutExpired):
                    pass
        return subprocess.CompletedProcess(argv, EXIT_CODE_TIMEOUT, "", f"timeout after {timeout}s: {exc}")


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


def validate_hostname(value: str) -> str:
    if not isinstance(value, str) or not HOSTNAME_RE.match(value):
        raise ValueError(f"invalid hostname {value!r}: expected RFC-1123 label")
    return value


def validate_interface(value: str) -> str:
    if not isinstance(value, str) or not IFACE_RE.match(value) or value.startswith("-"):
        raise ValueError(f"invalid network interface {value!r}")
    return value


def _find_bazel_bin(path_str: str) -> Optional[str]:
    for name in ("bazel", "bazelisk"):
        found = shutil.which(name, path=path_str)
        if found:
            return found
    return None


def validate_port(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"invalid {label} {value!r}: expected integer {MIN_TCP_PORT}..{MAX_TCP_PORT}"
        )
    if not (MIN_TCP_PORT <= value <= MAX_TCP_PORT):
        raise ValueError(f"invalid {label} {value}: must be {MIN_TCP_PORT}..{MAX_TCP_PORT}")
    return value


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
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or not (MIN_FRC_TEAM_NUMBER <= value <= MAX_FRC_TEAM_NUMBER)
    ):
        raise ValueError(
            f"invalid nt_team {value!r}: expected integer "
            f"{MIN_FRC_TEAM_NUMBER}..{MAX_FRC_TEAM_NUMBER}"
        )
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


def user_gid(user: str) -> int:
    override = os.environ.get("VISION_GID_OVERRIDE")
    if override and override.isdigit():
        return int(override)
    try:
        return pwd.getpwnam(user).pw_gid
    except KeyError:
        if os.environ.get("VISION_UID_OVERRIDE"):
            return os.getgid()
        raise


_IN_MEMORY_AGENT_SOURCE: Optional[str] = None

_USER_OP_STDIN_LOADER = (
    "import json,sys\n"
    "def _rx(n):\n"
    " b=bytearray()\n"
    " while len(b)<n:\n"
    "  c=sys.stdin.buffer.read(n-len(b))\n"
    "  if not c:raise EOFError('truncated user-op stdin')\n"
    "  b.extend(c)\n"
    " return bytes(b)\n"
    "h=sys.stdin.buffer.readline().decode('ascii').split()\n"
    "assert len(h)==3 and h[0]=='FRC_USEROP_STDIN_V1','bad user-op framing'\n"
    "ab=_rx(int(h[1]));rb=_rx(int(h[2]))\n"
    "ns={'__name__':'__frc_vision_agent__'}\n"
    "exec(compile(ab,'vision_agent.py','exec'),ns)\n"
    "sys.exit(ns['_handle_user_op_json'](sys.argv[1],json.loads(rb.decode('utf-8'))))\n"
)


def _is_running_as_root() -> bool:
    if os.environ.get("VISION_CURRENT_USER_OVERRIDE"):
        return current_user_name() == "root"
    return os.geteuid() == 0


def _need_privilege_drop(user: str) -> bool:
    return bool(user and user != "root" and current_user_name() == "root")


def _run_as_dropped_user_op(user: str, op: str, payload: Dict[str, Any]) -> Dict[str, Any]:
    """Execute a user-home filesystem/keychain op with dropped uid/gid so root never touches ~ paths."""
    user = validate_user(user)
    uid = user_uid(user)
    gid = user_gid(user)
    home = user_home_dir(user)
    child_env = dict(os.environ)
    child_env.pop("TMPDIR", None)
    child_env["HOME"] = home
    child_env["USER"] = user
    child_env["LOGNAME"] = user
    child_env["VISION_HOME_OVERRIDE"] = home
    child_env["VISION_CURRENT_USER_OVERRIDE"] = user
    child_env["VISION_UID_OVERRIDE"] = str(uid)
    child_env["VISION_GID_OVERRIDE"] = str(gid)
    if _IN_MEMORY_AGENT_SOURCE is not None:
        agent_bytes = _IN_MEMORY_AGENT_SOURCE.encode("utf-8")
        req_json = json.dumps(payload, ensure_ascii=True)
        req_bytes = req_json.encode("utf-8")
        cmd_argv = [sys.executable, "-c", _USER_OP_STDIN_LOADER, op]
        stdin_str = f"FRC_USEROP_STDIN_V1 {len(agent_bytes)} {len(req_bytes)}\n{_IN_MEMORY_AGENT_SOURCE}{req_json}"
    else:
        cmd_argv = [sys.executable, os.path.realpath(__file__), "_user-op", op]
        stdin_str = json.dumps(payload)
    p = run_cmd(
        cmd_argv,
        timeout=USER_OP_TIMEOUT_S,
        env=child_env,
        stdin_text=stdin_str,
        user=uid,
        group=gid,
        extra_groups=[],
    )
    data: Optional[Dict[str, Any]] = None
    if p.stdout.strip():
        try:
            parsed = json.loads(p.stdout)
            if isinstance(parsed, dict):
                data = parsed
        except ValueError:
            data = None
    if p.returncode != 0 or not (data and data.get("ok")):
        err = (data or {}).get("error") or (p.stderr or p.stdout).strip() or f"_user-op {op} failed (exit {p.returncode})"
        raise RuntimeError(err)
    return data


def _open_dir_nofollow(path: str) -> int:
    flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
    return os.open(path, flags)


def _stat_in_dir_nofollow(dir_fd: int, name: str) -> Optional[os.stat_result]:
    try:
        return os.stat(name, dir_fd=dir_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None


def _ensure_no_symlink_components_under(root_abs: str, target_abs: str, leaf_mode: int, ancestor_mode: int) -> None:
    if os.path.lexists(root_abs):
        st = os.lstat(root_abs)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"refusing symlink or non-directory path component {root_abs}")
    else:
        os.makedirs(root_abs, mode=MODE_DIR_PUBLIC, exist_ok=True)
    rel = os.path.relpath(target_abs, root_abs)
    cur = root_abs
    parts = [] if rel == "." else rel.split(os.sep)
    for idx, part in enumerate(parts):
        cur = os.path.join(cur, part)
        if not os.path.lexists(cur):
            os.mkdir(cur, leaf_mode if idx == len(parts) - 1 else ancestor_mode)
        else:
            st = os.lstat(cur)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                raise RuntimeError(f"refusing symlink or non-directory path component {cur}")
    dir_fd = _open_dir_nofollow(target_abs)
    try:
        os.fchmod(dir_fd, leaf_mode)
    finally:
        os.close(dir_fd)


def _makedirs_owned_under_home_local(
    target_dir: str,
    home: str,
    leaf_mode: int = MODE_DIR_PRIVATE,
    ancestor_mode: int = MODE_DIR_PUBLIC,
) -> None:
    """Create target_dir verifying no component under home is a symlink (runs as target user)."""
    home_abs = os.path.abspath(home)
    target_abs = os.path.abspath(target_dir)
    if target_abs == home_abs or target_abs.startswith(home_abs + os.sep):
        _ensure_no_symlink_components_under(home_abs, target_abs, leaf_mode, ancestor_mode)
        return

    # Path outside home (e.g. test override): find deepest existing ancestor,
    # refuse symlinks in any component from there down, and create missing dirs.
    missing: List[str] = []
    cur = target_abs
    while cur and cur != os.path.dirname(cur) and not os.path.lexists(cur):
        missing.append(os.path.basename(cur))
        cur = os.path.dirname(cur)
    if os.path.lexists(cur):
        st = os.lstat(cur)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"refusing symlink or non-directory path component {cur}")
    for idx, part in enumerate(reversed(missing)):
        cur = os.path.join(cur, part)
        mode = leaf_mode if idx == len(missing) - 1 else ancestor_mode
        os.mkdir(cur, mode)
    dir_fd = _open_dir_nofollow(target_abs)
    try:
        os.fchmod(dir_fd, leaf_mode)
    finally:
        os.close(dir_fd)


def _makedirs_owned_under_home(
    target_dir: str,
    home: str,
    user: str,
    leaf_mode: int = MODE_DIR_PRIVATE,
    ancestor_mode: int = MODE_DIR_PUBLIC,
) -> None:
    """Create target_dir under home; drop privileges to user when running as root."""
    if _need_privilege_drop(user):
        _run_as_dropped_user_op(
            user,
            "makedirs",
            {
                "target_dir": target_dir,
                "home": home,
                "leaf_mode": leaf_mode,
                "ancestor_mode": ancestor_mode,
            },
        )
        return
    _makedirs_owned_under_home_local(target_dir, home, leaf_mode=leaf_mode, ancestor_mode=ancestor_mode)


def _read_or_create_secret_file_local(
    secret_path: str,
    home: str,
    validator: Optional[Callable[[str], str]] = None,
) -> Tuple[str, bool]:
    """Read an existing non-symlink 0600 secret file or create one via O_CREAT|O_EXCL|O_NOFOLLOW + fchmod."""
    abs_path = os.path.abspath(secret_path)
    if os.path.lexists(abs_path):
        st0 = os.lstat(abs_path)
        if stat.S_ISLNK(st0.st_mode) or not stat.S_ISREG(st0.st_mode):
            raise RuntimeError(f"refusing symlink or non-regular secret file {abs_path}")

    parent_dir = os.path.dirname(abs_path)
    base_name = os.path.basename(abs_path)
    _makedirs_owned_under_home_local(
        parent_dir,
        home,
        leaf_mode=MODE_DIR_PRIVATE,
        ancestor_mode=MODE_DIR_PUBLIC,
    )

    dir_fd = _open_dir_nofollow(parent_dir)
    try:
        st = _stat_in_dir_nofollow(dir_fd, base_name)
        if st is not None:
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise RuntimeError(f"refusing symlink or non-regular secret file {abs_path}")
            rfd = os.open(base_name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
            fst = os.fstat(rfd)
            if not stat.S_ISREG(fst.st_mode):
                os.close(rfd)
                raise RuntimeError(f"refusing non-regular secret file {abs_path}")
            if (fst.st_mode & MODE_GROUP_WORLD_MASK) != 0:
                os.fchmod(rfd, MODE_FILE_PRIVATE)
            with os.fdopen(rfd, "r", encoding="utf-8") as rf:
                existing = rf.read().strip()
            if existing:
                if validator is not None:
                    existing = validator(existing)
                return existing, False

            # Empty regular file: replace atomically using O_CREAT|O_EXCL|O_NOFOLLOW temp file.
            secret_val = secrets.token_hex(SECRET_TOKEN_BYTES)
            tmp_name = f".{base_name}.tmp.{secrets.token_hex(TMP_SUFFIX_BYTES)}"
            cflags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
            tfd = os.open(tmp_name, cflags, MODE_FILE_PRIVATE, dir_fd=dir_fd)
            try:
                os.fchmod(tfd, MODE_FILE_PRIVATE)
                with os.fdopen(tfd, "w", encoding="utf-8") as tf:
                    tf.write(secret_val + "\n")
                    tf.flush()
                    os.fsync(tf.fileno())
                os.rename(tmp_name, base_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
            except Exception:
                try:
                    os.unlink(tmp_name, dir_fd=dir_fd)
                except OSError:
                    pass
                raise
            return secret_val, True

        secret_val = secrets.token_hex(SECRET_TOKEN_BYTES)
        cflags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        try:
            fd = os.open(base_name, cflags, MODE_FILE_PRIVATE, dir_fd=dir_fd)
        except FileExistsError:
            st_race = _stat_in_dir_nofollow(dir_fd, base_name)
            if st_race is not None and (stat.S_ISLNK(st_race.st_mode) or not stat.S_ISREG(st_race.st_mode)):
                raise RuntimeError(f"refusing symlink or non-regular secret file {abs_path}")
            raise
        os.fchmod(fd, MODE_FILE_PRIVATE)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(secret_val + "\n")
            f.flush()
            os.fsync(f.fileno())
        return secret_val, True
    finally:
        os.close(dir_fd)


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


def run_as_user(
    user: str,
    argv: List[str],
    timeout: float = CMD_DEFAULT_TIMEOUT_S,
) -> subprocess.CompletedProcess:
    if current_user_name() == user:
        return run_cmd(argv, timeout=timeout)
    return run_cmd(["sudo", "-H", "-u", user, "--"] + argv, timeout=timeout)


def _resolve_ack_user_home_and_uid(user: str) -> Tuple[str, Optional[int]]:
    """Validate user via USER_RE + pwd.getpwnam (respecting test env overrides)."""
    user = validate_user(user)
    home_override = os.environ.get("VISION_HOME_OVERRIDE")
    uid_override = os.environ.get("VISION_UID_OVERRIDE")
    try:
        pw = pwd.getpwnam(user)
        home = home_override or pw.pw_dir
        uid = int(uid_override) if (uid_override and uid_override.isdigit()) else pw.pw_uid
        return home, uid
    except KeyError as exc:
        if home_override:
            uid = int(uid_override) if (uid_override and uid_override.isdigit()) else None
            return home_override, uid
        raise ValueError(f"unknown user {user!r} in passwd database") from exc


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
    if len(lines) < DF_MIN_LINES:
        return None
    parts = lines[-1].split()
    if len(parts) < DF_MIN_COLS or not parts[DF_AVAILABLE_COL_IDX].isdigit():
        return None
    return int(parts[DF_AVAILABLE_COL_IDX]) // KIB_PER_GIB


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
            chunk = f.read(SHA256_READ_CHUNK_BYTES)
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
        hdr = f.read(BINARY_HEADER_READ_BYTES)
    if len(hdr) < BINARY_HEADER_MIN_BYTES:
        raise RuntimeError(f"binary too short: {binary_path}")
    magic = hdr[:BINARY_MAGIC_BYTES]
    if target_os == "Darwin":
        want_cpu = MACHO_CPU_TYPE_ARM64 if target_arch == "arm64" else MACHO_CPU_TYPE_X86_64
        cputype_end = MACHO_CPUTYPE_OFFSET_BYTES + MACHO_UINT32_BYTES
        if magic == MACHO_MAGIC_64_LE:
            cputype = struct.unpack("<I", hdr[MACHO_CPUTYPE_OFFSET_BYTES:cputype_end])[0]
            if cputype == want_cpu:
                return
            raise RuntimeError(
                f"{binary_path} Mach-O cputype 0x{cputype:x} != target {target_arch}"
            )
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
            raise RuntimeError(f"universal binary {binary_path} lacks {target_arch} slice")
        raise RuntimeError(f"{binary_path} is not a macOS Mach-O executable")
    if target_os == "Linux":
        if magic != ELF_MAGIC:
            raise RuntimeError(f"{binary_path} is not a Linux ELF executable")
        e_machine_end = ELF_E_MACHINE_OFFSET_BYTES + ELF_E_MACHINE_BYTES
        e_machine = struct.unpack("<H", hdr[ELF_E_MACHINE_OFFSET_BYTES:e_machine_end])[0]
        want_m = ELF_MACHINE_AARCH64 if target_arch in ("aarch64", "arm64") else ELF_MACHINE_X86_64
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

def fetch_json(
    url: str,
    timeout: float = FETCH_JSON_DEFAULT_TIMEOUT_S,
) -> Tuple[Optional[int], Any, str]:
    req = urllib.request.Request(url, headers={"Accept": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(req, timeout=timeout) as resp:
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
    code, state, err = fetch_json(
        f"http://127.0.0.1:{port}/api/state",
        timeout=LOCAL_API_STATE_TIMEOUT_S,
    )
    if code == HTTP_OK_STATUS and isinstance(state, dict):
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
    min_ver_str = f"{MIN_MACOS_VERSION[0]}.{MIN_MACOS_VERSION[1]}"
    if parsed is None:
        return _item_res("platform.os", "fail", f"{arch} macOS {ver_str or 'unknown'}", f">= {min_ver_str}")
    if parsed < MIN_MACOS_VERSION:
        return _item_res("platform.os", "fail", f"{arch} macOS {ver_str}", f"arm64 macOS >= {min_ver_str}")
    if arch != "arm64":
        return _item_res("platform.os", "warn", f"{arch} macOS {ver_str}", f"arm64 macOS >= {min_ver_str}",
                         "Apple Silicon (arm64) recommended for Metal AprilTag detector")
    return _item_res("platform.os", "ok", f"{arch} macOS {ver_str}", f"arm64 macOS >= {min_ver_str}")


def _probe_disk(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    min_gib = int(req.get("min_free_gib") or DEFAULT_MIN_FREE_DISK_GIB)
    df = run_cmd(["df", "-k", "/"])
    free_gib = parse_df_free_gib(df.stdout)
    if free_gib is None:
        return _item_res("disk.free_gib", "warn", "unknown", f">= {min_gib} GiB")
    if free_gib < CRITICAL_FREE_DISK_GIB:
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
            if MACOS_INTERACTIVE_UID_MIN <= uid < MACOS_NOBODY_UID and not parts[0].startswith("_"):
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
    md_out = md.stdout + md.stderr
    if md.returncode != 0:
        notes.append(f"mdutil status unreadable: {md_out.strip() or f'exit {md.returncode}'}")
    elif "Indexing enabled" in md_out:
        notes.append("Spotlight indexing enabled")
        fix_parts.append("run: ./vision provision")
    tm_auto = run_cmd(["defaults", "read", "/Library/Preferences/com.apple.TimeMachine", "AutoBackup"])
    if tm_auto.returncode == 0:
        if tm_auto.stdout.strip() != "0":
            notes.append(f"Time Machine AutoBackup={tm_auto.stdout.strip()}")
            if "run: ./vision provision" not in fix_parts:
                fix_parts.append("run: ./vision provision")
    else:
        tm_err = (tm_auto.stderr + tm_auto.stdout).strip()
        if "does not exist" not in tm_err.lower():
            notes.append(f"Time Machine AutoBackup unreadable: {tm_err or f'exit {tm_auto.returncode}'}")
            if "run: ./vision provision" not in fix_parts:
                fix_parts.append("run: ./vision provision")
    tm_snaps = run_cmd(["tmutil", "listlocalsnapshots", "/"])
    if tm_snaps.returncode != 0:
        notes.append(f"tmutil listlocalsnapshots error: {(tm_snaps.stderr or tm_snaps.stdout).strip() or f'exit {tm_snaps.returncode}'}")
    else:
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
    # Always query through the target user's cfprefsd domain (matching _mac_apply_user_prefs)
    # rather than reading raw plist paths as root, which can return stale cached values.
    an = run_as_user(user, ["defaults", "read", "-g", "NSAppSleepDisabled"])
    cr = run_as_user(user, ["defaults", "read", "com.apple.CrashReporter", "DialogType"])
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


def _apply_authorized_key_local(user: str, pubkey: str) -> None:
    home = user_home_dir(user)
    ssh_dir = os.path.join(home, ".ssh")
    ak = os.path.join(ssh_dir, "authorized_keys")
    if os.path.lexists(ak):
        st0 = os.lstat(ak)
        if stat.S_ISLNK(st0.st_mode) or not stat.S_ISREG(st0.st_mode):
            raise RuntimeError(f"refusing symlink or non-regular authorized_keys file {ak}")
    _makedirs_owned_under_home_local(
        ssh_dir,
        home,
        leaf_mode=MODE_DIR_PRIVATE,
        ancestor_mode=MODE_DIR_PUBLIC,
    )
    dir_fd = _open_dir_nofollow(ssh_dir)
    try:
        st = _stat_in_dir_nofollow(dir_fd, "authorized_keys")
        existing = ""
        if st is not None:
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
                raise RuntimeError(f"refusing symlink or non-regular authorized_keys file {ak}")
            rfd = os.open("authorized_keys", os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
            fst = os.fstat(rfd)
            if not stat.S_ISREG(fst.st_mode):
                os.close(rfd)
                raise RuntimeError(f"refusing non-regular authorized_keys file {ak}")
            if (fst.st_mode & MODE_GROUP_WORLD_MASK) != 0:
                os.fchmod(rfd, MODE_FILE_PRIVATE)
            with os.fdopen(rfd, "r", encoding="utf-8") as rf:
                existing = rf.read()
        if pubkey not in [ln.strip() for ln in existing.splitlines()]:
            new_body = existing
            if new_body and not new_body.endswith("\n"):
                new_body += "\n"
            new_body += pubkey + "\n"
            cflags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
            if st is None:
                fd = os.open("authorized_keys", cflags, MODE_FILE_PRIVATE, dir_fd=dir_fd)
                os.fchmod(fd, MODE_FILE_PRIVATE)
                with os.fdopen(fd, "w", encoding="utf-8") as wf:
                    wf.write(new_body)
                    wf.flush()
                    os.fsync(wf.fileno())
            else:
                tmp_name = f".authorized_keys.tmp.{secrets.token_hex(TMP_SUFFIX_BYTES)}"
                tfd = os.open(tmp_name, cflags, MODE_FILE_PRIVATE, dir_fd=dir_fd)
                try:
                    os.fchmod(tfd, MODE_FILE_PRIVATE)
                    with os.fdopen(tfd, "w", encoding="utf-8") as tf:
                        tf.write(new_body)
                        tf.flush()
                        os.fsync(tf.fileno())
                    os.rename(tmp_name, "authorized_keys", src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                except Exception:
                    try:
                        os.unlink(tmp_name, dir_fd=dir_fd)
                    except OSError:
                        pass
                    raise
    finally:
        os.close(dir_fd)


def _apply_authorized_key(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    pubkey = (req.get("ssh_public_key") or "").strip()
    if not pubkey:
        return None
    if "\n" in pubkey or "\r" in pubkey:
        return "refusing multi-line ssh_public_key"
    user = ctx["user"]
    try:
        if _need_privilege_drop(user):
            _run_as_dropped_user_op(user, "apply-authorized-key", {"user": user, "pubkey": pubkey})
        else:
            _apply_authorized_key_local(user, pubkey)
    except Exception as exc:
        return str(exc)
    return None


def _wifi_ssh_is_active(wifi_dev: str, req: Optional[Dict[str, Any]] = None) -> bool:
    raw = str((req or {}).get("ssh_connection") or "") or os.environ.get("SSH_CONNECTION", "")
    conn = raw.split()
    if len(conn) < SSH_CONNECTION_MIN_FIELDS or not wifi_dev:
        return False
    server_ip = conn[SSH_CONNECTION_SERVER_IP_IDX]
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


def _mac_firewall_target_paths(prefix: str) -> List[str]:
    cands = [
        os.path.join(prefix, "FRCVisionServer.app", "Contents", "MacOS", "vision_server"),
        os.path.join(prefix, "FRCVisionServer.app"),
        os.path.join(prefix, "current", "FRCVisionServer.app", "Contents", "MacOS", "vision_server"),
        os.path.join(prefix, "current", "vision_server"),
    ]
    out: List[str] = []
    seen = set()
    for p in cands:
        if os.path.exists(p):
            rp = os.path.realpath(p)
            for cand in (p, rp):
                if cand not in seen:
                    seen.add(cand)
                    out.append(cand)
    return out


def _mac_probe_firewall(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    fw_bin = os.environ.get("VISION_SOCKETFILTERFW", "/usr/libexec/ApplicationFirewall/socketfilterfw")
    if not os.path.isfile(fw_bin):
        return _item_res("macos.firewall", "info", "socketfilterfw absent")
    p = run_cmd([fw_bin, "--getglobalstate"])
    out = (p.stdout + p.stderr).strip()
    if p.returncode != 0:
        return _item_res(
            "macos.firewall",
            "fail",
            out or f"socketfilterfw --getglobalstate exit {p.returncode}",
            "readable Application Firewall state",
            "socketfilterfw --getglobalstate failed",
            fix="check macOS Application Firewall permissions / run with sudo",
        )
    if "State = 0" in out or "disabled" in out.lower():
        return _item_res("macos.firewall", "ok", "disabled (trusted robot VLAN)")
    port = validate_port(req.get("port") or DEFAULT_HTTP_PORT, "port")
    prefix = ctx.get("prefix") or "/opt/frc-vision"
    la = run_cmd([fw_bin, "--listapps"])
    la_out = (la.stdout + la.stderr).strip()
    if la.returncode != 0:
        return _item_res(
            "macos.firewall",
            "fail",
            la_out or f"socketfilterfw --listapps exit {la.returncode}",
            "readable Application Firewall app list",
            "socketfilterfw --listapps failed",
            fix="check macOS Application Firewall permissions / run with sudo",
        )
    targets = _mac_firewall_target_paths(prefix)
    matched_app = False
    for line in la_out.splitlines():
        low = line.lower()
        is_our_app = (
            "frcvisionserver.app" in low
            or "vision_server" in low
            or any(t.lower() in low for t in targets)
        )
        if is_our_app:
            matched_app = True
            if "allow incoming connections" in low:
                return _item_res("macos.firewall", "ok", "enabled (FRCVisionServer allowed)")
        elif matched_app and (line.startswith(" ") or line.startswith("\t")):
            if "allow incoming connections" in low:
                return _item_res("macos.firewall", "ok", "enabled (FRCVisionServer allowed)")
        else:
            matched_app = False
    if not targets:
        return _item_res(
            "macos.firewall",
            "warn",
            f"{out or 'enabled'} (no bundle installed yet; deferred until deploy)",
            f"disabled or FRCVisionServer allowed on TCP {port}",
            "macOS Application Firewall is enabled; bundle registration is deferred until ./vision deploy installs FRCVisionServer.app",
            fix="run: ./vision deploy, then ./vision provision (or System Settings > Network > Firewall)",
        )
    return _item_res(
        "macos.firewall",
        "warn",
        out or "enabled",
        f"disabled or FRCVisionServer allowed on TCP {port}",
        "macOS Application Firewall may block or prompt for incoming dashboard connections",
        fix="run: ./vision provision (after deploying bundle) or System Settings > Network > Firewall",
    )


def _mac_apply_firewall(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    fw_bin = os.environ.get("VISION_SOCKETFILTERFW", "/usr/libexec/ApplicationFirewall/socketfilterfw")
    if not os.path.isfile(fw_bin):
        return None
    p = run_cmd([fw_bin, "--getglobalstate"])
    out = (p.stdout + p.stderr).strip()
    if p.returncode != 0:
        return f"socketfilterfw --getglobalstate failed (exit {p.returncode}): {out}"
    if "State = 0" in out or "disabled" in out.lower():
        return None
    prefix = ctx.get("prefix") or "/opt/frc-vision"
    targets = _mac_firewall_target_paths(prefix)
    if not targets:
        log(
            f"macOS Application Firewall is enabled, but no bundle exists under {prefix} yet; "
            "deferring app firewall registration until after ./vision deploy"
        )
        return None
    for tgt in targets:
        p_add = run_cmd([fw_bin, "--add", tgt])
        if p_add.returncode != 0:
            return f"socketfilterfw --add {tgt} failed: {(p_add.stderr or p_add.stdout).strip()}"
        p_unb = run_cmd([fw_bin, "--unblockapp", tgt])
        if p_unb.returncode != 0:
            return f"socketfilterfw --unblockapp {tgt} failed: {(p_unb.stderr or p_unb.stdout).strip()}"
    return None


HEX_PW_RE = re.compile(r"^[0-9a-f]+\Z")


def _validate_hex_pw(pw: str, label: str = "keychain passphrase") -> str:
    if not isinstance(pw, str) or not HEX_PW_RE.match(pw):
        raise ValueError(f"invalid {label}: must be lowercase hex")
    return pw


def _security_quote(arg: str) -> str:
    if any(ch in arg for ch in ('"', "\\", "\n", "\r", "\0")):
        raise ValueError(f"unsafe character in security -i argument {arg!r}")
    return f'"{arg}"'


def _extract_security_secrets(cmd_line: str) -> List[str]:
    found: List[str] = []
    is_part = cmd_line.lstrip().startswith("set-key-partition-list")
    flags = ("-p", "-P", "-k") if is_part else ("-p", "-P")
    pattern = r"(?:^|\s)(" + "|".join(re.escape(f) for f in flags) + r')\s+(?:"([^"]*)"|(\S+))'
    for m in re.finditer(pattern, cmd_line):
        val = m.group(2) if m.group(2) is not None else m.group(3)
        if val:
            found.append(val)
    return found


def _redact_secrets(text: str, secrets_list: List[str]) -> str:
    out = text
    for s in sorted({x for x in secrets_list if x}, key=len, reverse=True):
        out = out.replace(s, "<redacted>")
    return out


def _run_security_interactive(
    cmd_line: str,
    timeout: float = SECURITY_INTERACTIVE_DEFAULT_TIMEOUT_S,
    secrets_to_redact: Optional[List[str]] = None,
) -> subprocess.CompletedProcess:
    redact = list(secrets_to_redact or []) + _extract_security_secrets(cmd_line)
    try:
        p = run_cmd(["security", "-i"], timeout=timeout, stdin_text=cmd_line + "\n")
    except Exception as exc:
        raise RuntimeError(_redact_secrets(str(exc), redact)) from None
    out = _redact_secrets(p.stdout or "", redact)
    err = _redact_secrets(p.stderr or "", redact)
    if p.returncode == 0:
        combined = f"{err}\n{out}"
        if re.search(r"(?:^|\n)\s*(?:security:\s|[^:\n]+:\s+returned\s+-?[1-9]\d*\b)", combined):
            return subprocess.CompletedProcess(
                p.args,
                1,
                out,
                err or "security -i reported subcommand error",
            )
    return subprocess.CompletedProcess(p.args, p.returncode, out, err)


def _signing_keychain_paths(user: str) -> Tuple[str, str]:
    kc_override = os.environ.get("VISION_SIGNING_KEYCHAIN")
    pw_override = os.environ.get("VISION_SIGNING_PASS_FILE")
    home = user_home_dir(user)
    kc_path = kc_override or os.path.join(home, "Library", "Keychains", SIGNING_KEYCHAIN_NAME)
    pw_path = pw_override or os.path.join(home, ".config", "frc-vision", "signing-keychain.pass")
    return kc_path, pw_path


def _read_or_create_signing_passphrase(pw_path: str, user: str) -> str:
    if _need_privilege_drop(user):
        res = _run_as_dropped_user_op(
            user,
            "ensure-signing-passphrase",
            {"pw_path": pw_path, "user": user},
        )
        return _validate_hex_pw(str(res.get("passphrase") or ""), "signing passphrase")
    home = user_home_dir(user)
    val, _ = _read_or_create_secret_file_local(
        pw_path,
        home,
        validator=lambda s: _validate_hex_pw(s, "existing signing passphrase"),
    )
    return val


def _check_regular_no_symlink(path: str, label: str) -> Optional[str]:
    if not os.path.lexists(path):
        return None
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return f"refusing symlink or non-regular {label} {path}"
    return None


def _check_no_symlink_ancestors_under(home: str, path: str, label: str) -> Optional[str]:
    home_abs = os.path.abspath(home)
    path_abs = os.path.abspath(path)
    if path_abs != home_abs and path_abs.startswith(home_abs + os.sep):
        rel = os.path.relpath(path_abs, home_abs)
        cur = home_abs
        for part in rel.split(os.sep):
            cur = os.path.join(cur, part)
            if os.path.lexists(cur):
                st = os.lstat(cur)
                if stat.S_ISLNK(st.st_mode):
                    return f"refusing symlink {label} component {cur}"
    return None


def _fchmod_regular_nofollow(path: str, mode: int, label: str) -> None:
    err = _check_regular_no_symlink(path, label)
    if err:
        raise RuntimeError(err)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise RuntimeError(f"refusing non-regular {label} {path}")
        os.fchmod(fd, mode)
    finally:
        os.close(fd)


def _unlock_signing_keychain_local(user: str) -> Tuple[Optional[str], str]:
    kc_path, pw_path = _signing_keychain_paths(user)
    home = user_home_dir(user)
    for p_chk, lbl in ((kc_path, "signing keychain"), (pw_path, "signing passphrase file")):
        anc_err = _check_no_symlink_ancestors_under(home, p_chk, lbl)
        if anc_err:
            return anc_err, ""
    kc_err = _check_regular_no_symlink(kc_path, "signing keychain")
    if kc_err:
        return kc_err, ""
    pw_err = _check_regular_no_symlink(pw_path, "signing passphrase file")
    if pw_err:
        return pw_err, ""
    if not (os.path.isfile(kc_path) and os.path.isfile(pw_path)):
        return None, ""
    fd = os.open(pw_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    with os.fdopen(fd, "r", encoding="utf-8") as f:
        pw = f.read().strip()
    if not pw:
        return f"empty signing keychain passphrase at {pw_path}", ""
    _validate_hex_pw(pw, "signing passphrase")
    p = _run_security_interactive(
        f"unlock-keychain -p {pw} {_security_quote(kc_path)}",
        timeout=KEYCHAIN_CMD_TIMEOUT_S,
        secrets_to_redact=[pw],
    )
    if p.returncode != 0:
        return f"security unlock-keychain {kc_path} failed: {(p.stderr or p.stdout).strip()}", ""
    return None, kc_path


def _unlock_signing_keychain(user: str) -> Tuple[Optional[str], str]:
    if _need_privilege_drop(user):
        res = _run_as_dropped_user_op(user, "unlock-signing-keychain", {"user": user})
        return res.get("err"), str(res.get("kc_path") or "")
    return _unlock_signing_keychain_local(user)


_IDENTITY_LINE_RE = re.compile(r'^\s*\d+\)\s+([0-9A-Fa-f]+)\s+"([^"]+)"')
_SHA1_HEX_RE = re.compile(r"^[0-9A-Fa-f]{40}\Z")


def _is_apple_issued_identity(identity: str) -> bool:
    return any(identity.startswith(prefix) for prefix in APPLE_ISSUED_IDENTITY_PREFIXES)


def _identity_output_matches(stdout: str, identity: str) -> bool:
    want_sha1 = identity.upper() if (len(identity) == SHA1_HEX_LEN and _SHA1_HEX_RE.match(identity)) else ""
    for line in stdout.splitlines():
        m = _IDENTITY_LINE_RE.match(line)
        if not m:
            continue
        sha1_hex, cn = m.group(1), m.group(2)
        if cn == identity:
            return True
        if want_sha1 and sha1_hex.upper() == want_sha1:
            return True
    return False


def _identity_exists_in_keychain(identity: str, kc_path: str = "") -> bool:
    argv_v = ["security", "find-identity", "-v", "-p", "codesigning"]
    if kc_path:
        argv_v.append(kc_path)
    p = run_cmd(argv_v, timeout=KEYCHAIN_CMD_TIMEOUT_S)
    if p.returncode == 0 and _identity_output_matches(p.stdout, identity):
        return True
    if identity == DEFAULT_SIGN_IDENTITY_NAME or kc_path:
        argv_all = ["security", "find-identity", "-p", "codesigning"]
        if kc_path:
            argv_all.append(kc_path)
        p2 = run_cmd(argv_all, timeout=KEYCHAIN_CMD_TIMEOUT_S)
        if p2.returncode == 0 and _identity_output_matches(p2.stdout, identity):
            return True
    return False


def _find_signing_identity_local(user: str, target_id: str) -> Tuple[Optional[str], bool, str]:
    """Locate a codesigning identity across default user keychains and the isolated signing keychain.

    For custom identities (such as Apple Developer ID certificates installed in
    login.keychain-db), check the default user keychain search list BEFORE the
    dedicated frc-vision-signing.keychain-db so existing local signing keychains
    never shadow Developer ID certs.
    """
    if target_id != DEFAULT_SIGN_IDENTITY_NAME:
        if _identity_exists_in_keychain(target_id, ""):
            return None, True, ""
        unlock_err, unlocked_kc = _unlock_signing_keychain_local(user)
        if unlock_err:
            return unlock_err, False, ""
        if unlocked_kc and _identity_exists_in_keychain(target_id, unlocked_kc):
            return None, True, unlocked_kc
        return None, False, ""

    unlock_err, unlocked_kc = _unlock_signing_keychain_local(user)
    if unlock_err:
        return unlock_err, False, ""
    if unlocked_kc and _identity_exists_in_keychain(target_id, unlocked_kc):
        return None, True, unlocked_kc
    if _identity_exists_in_keychain(target_id, ""):
        return None, True, ""
    return None, False, ""


def _ensure_local_signing_identity_local(
    user: str,
    identity_name: str = DEFAULT_SIGN_IDENTITY_NAME,
) -> Tuple[Optional[str], str, str]:
    kc_path, pw_path = _signing_keychain_paths(user)
    if identity_name == DEFAULT_SIGN_IDENTITY_NAME:
        kc_err = _check_regular_no_symlink(kc_path, "signing keychain")
        if kc_err:
            return kc_err, identity_name, ""
        pw_err = _check_regular_no_symlink(pw_path, "signing passphrase file")
        if pw_err:
            return pw_err, identity_name, ""

    find_err, found, found_kc = _find_signing_identity_local(user, identity_name)
    if find_err:
        return find_err, identity_name, ""
    if found:
        if found_kc and os.path.lexists(found_kc):
            _fchmod_regular_nofollow(found_kc, MODE_FILE_PRIVATE, "signing keychain")
        return None, identity_name, found_kc

    if _is_apple_issued_identity(identity_name):
        return (
            f"Apple codesigning identity {identity_name!r} not found in user keychains; "
            "install the certificate in the user's login keychain (or use sign_identity = 'auto' for a local signer)"
        ), identity_name, ""

    kc_err = _check_regular_no_symlink(kc_path, "signing keychain")
    if kc_err:
        return kc_err, identity_name, ""
    pw_err = _check_regular_no_symlink(pw_path, "signing passphrase file")
    if pw_err:
        return pw_err, identity_name, ""

    pw = _read_or_create_signing_passphrase(pw_path, user)
    home = user_home_dir(user)
    kc_dir = os.path.dirname(kc_path)
    _makedirs_owned_under_home_local(
        kc_dir,
        home,
        leaf_mode=MODE_DIR_PUBLIC,
        ancestor_mode=MODE_DIR_PUBLIC,
    )
    kc_err2 = _check_regular_no_symlink(kc_path, "signing keychain")
    if kc_err2:
        return kc_err2, identity_name, ""
    if not os.path.lexists(kc_path):
        p_ck = _run_security_interactive(
            f"create-keychain -p {pw} {_security_quote(kc_path)}",
            timeout=KEYCHAIN_CMD_TIMEOUT_S,
            secrets_to_redact=[pw],
        )
        if p_ck.returncode != 0:
            return f"security create-keychain failed: {(p_ck.stderr or p_ck.stdout).strip()}", identity_name, ""
    if os.path.lexists(kc_path):
        _fchmod_regular_nofollow(kc_path, MODE_FILE_PRIVATE, "signing keychain")
    run_cmd(
        ["security", "set-keychain-settings", "-t", str(KEYCHAIN_LOCK_TIMEOUT_S), "-l", kc_path],
        timeout=KEYCHAIN_CMD_TIMEOUT_S,
    )
    p_ul = _run_security_interactive(
        f"unlock-keychain -p {pw} {_security_quote(kc_path)}",
        timeout=KEYCHAIN_CMD_TIMEOUT_S,
        secrets_to_redact=[pw],
    )
    if p_ul.returncode != 0:
        return f"security unlock-keychain failed: {(p_ul.stderr or p_ul.stdout).strip()}", identity_name, ""

    td = tempfile.mkdtemp(prefix="vision-cert-")
    os.chmod(td, MODE_DIR_PRIVATE)
    try:
        cnf_path = os.path.join(td, "openssl.cnf")
        key_path = os.path.join(td, "signer.key")
        cert_path = os.path.join(td, "signer.crt")
        p12_path = os.path.join(td, "signer.p12")
        p12_pw_path = os.path.join(td, "p12.pass")
        p12_pw = secrets.token_hex(P12_EXPORT_PASSWORD_BYTES)
        with open(p12_pw_path, "w", encoding="utf-8") as f:
            f.write(p12_pw)
        os.chmod(p12_pw_path, MODE_FILE_PRIVATE)
        with open(cnf_path, "w", encoding="utf-8") as f:
            f.write(
                "[req]\n"
                "distinguished_name = dn\n"
                "prompt = no\n"
                "x509_extensions = v3_codesign\n\n"
                "[dn]\n"
                f"CN = {identity_name}\n"
                "O = FRC Vision\n\n"
                "[v3_codesign]\n"
                "basicConstraints = critical, CA:false\n"
                "keyUsage = critical, digitalSignature\n"
                "extendedKeyUsage = critical, codeSigning\n"
                "subjectKeyIdentifier = hash\n"
            )
        p_req = run_cmd(
            [
                "openssl", "req", "-x509", "-newkey", f"rsa:{SIGNING_RSA_KEY_BITS}", "-nodes",
                "-days", str(SIGNING_CERT_VALIDITY_DAYS), "-keyout", key_path, "-out", cert_path,
                "-config", cnf_path, "-extensions", "v3_codesign",
            ],
            timeout=OPENSSL_CMD_TIMEOUT_S,
        )
        if p_req.returncode != 0:
            return f"openssl req failed: {(p_req.stderr or p_req.stdout).strip()}", identity_name, ""

        p_p12 = run_cmd(
            [
                "openssl", "pkcs12", "-export",
                "-inkey", key_path, "-in", cert_path, "-out", p12_path,
                "-passout", f"file:{p12_pw_path}",
            ],
            timeout=OPENSSL_CMD_TIMEOUT_S,
        )
        if p_p12.returncode != 0:
            return f"openssl pkcs12 failed: {(p_p12.stderr or p_p12.stdout).strip()}", identity_name, ""

        p_imp = _run_security_interactive(
            f"import {_security_quote(p12_path)} -k {_security_quote(kc_path)} "
            f"-P {p12_pw} -T /usr/bin/codesign -T /usr/bin/security",
            timeout=SECURITY_INTERACTIVE_DEFAULT_TIMEOUT_S,
            secrets_to_redact=[p12_pw],
        )
        if p_imp.returncode != 0:
            return f"security import failed: {(p_imp.stderr or p_imp.stdout).strip()}", identity_name, ""

        p_part = _run_security_interactive(
            f"set-key-partition-list -S apple-tool:,apple:,codesign: -s -k {pw} {_security_quote(kc_path)}",
            timeout=SECURITY_INTERACTIVE_DEFAULT_TIMEOUT_S,
            secrets_to_redact=[pw],
        )
        if p_part.returncode != 0:
            return f"security set-key-partition-list failed: {(p_part.stderr or p_part.stdout).strip()}", identity_name, ""
    finally:
        shutil.rmtree(td, ignore_errors=True)

    if os.path.lexists(kc_path):
        _fchmod_regular_nofollow(kc_path, MODE_FILE_PRIVATE, "signing keychain")

    if not _identity_exists_in_keychain(identity_name, kc_path):
        return f"created signing certificate {identity_name!r} but codesigning identity not visible in {kc_path}", identity_name, kc_path
    return None, identity_name, kc_path


_CERT_SHA1_RE = re.compile(r"SHA-1 hash:\s*([0-9A-Fa-f]{40})")
_PEM_CERT_RE = re.compile(
    r"-----BEGIN CERTIFICATE-----\s+[\s\S]+?-----END CERTIFICATE-----"
)
_TRUST_CERT_HDR_RE = re.compile(r"^Cert\s+\d+:\s*(.+?)\s*$")
_TRUST_COUNT_RE = re.compile(r"^\s*Number of trust settings\s*:\s*(\d+)\s*$")
_TRUST_SETTING_HDR_RE = re.compile(r"^\s*Trust Setting\s+\d+:\s*$")
_TRUST_KV_RE = re.compile(r"^\s*([^:]+?)\s*:\s*(.*?)\s*$")


def _extract_cert_pem_and_sha1(stdout: str) -> Tuple[Optional[str], str, str]:
    """Extract only public X.509 certificate PEM and optional SHA-1 hash."""
    if "PRIVATE KEY" in stdout:
        return "refusing unexpected private key material in certificate export", "", ""
    m_pem = _PEM_CERT_RE.search(stdout)
    if not m_pem:
        return "no PEM certificate found in security find-certificate output", "", ""
    pem_text = m_pem.group(0).strip() + "\n"
    m_sha1 = _CERT_SHA1_RE.search(stdout)
    cert_sha1 = m_sha1.group(1).upper() if m_sha1 else ""
    return None, pem_text, cert_sha1


def _resolve_identity_cn_local(identity_name: str, kc_path: str = "") -> str:
    """Resolve a 40-char SHA-1 identity selector to its Common Name when needed."""
    if not (len(identity_name) == SHA1_HEX_LEN and _SHA1_HEX_RE.match(identity_name)):
        return identity_name
    want_sha1 = identity_name.upper()
    argv = ["security", "find-identity", "-p", "codesigning"]
    if kc_path:
        argv.append(kc_path)
    p = run_cmd(argv, timeout=KEYCHAIN_CMD_TIMEOUT_S)
    if p.returncode == 0:
        for line in p.stdout.splitlines():
            m = _IDENTITY_LINE_RE.match(line)
            if m and m.group(1).upper() == want_sha1:
                return m.group(2)
    return identity_name


def _export_signing_cert_pem_local(
    user: str,
    identity_name: str,
    kc_path: str = "",
) -> Tuple[Optional[str], str, str, str]:
    """Export ONLY the public certificate PEM (+ SHA-1 and CN) for identity_name."""
    eff_kc = kc_path
    if not eff_kc:
        find_err, found, found_kc = _find_signing_identity_local(user, identity_name)
        if find_err:
            return find_err, "", "", ""
        if not found:
            return None, "", "", ""
        eff_kc = found_kc

    if eff_kc:
        anc_err = _check_no_symlink_ancestors_under(user_home_dir(user), eff_kc, "signing keychain")
        if anc_err:
            return anc_err, "", "", ""
        kc_err = _check_regular_no_symlink(eff_kc, "signing keychain")
        if kc_err:
            return kc_err, "", "", ""

    cert_cn = _resolve_identity_cn_local(identity_name, eff_kc)
    argv = ["security", "find-certificate", "-c", cert_cn, "-Z", "-p"]
    if eff_kc:
        argv.append(eff_kc)
    p = run_cmd(argv, timeout=KEYCHAIN_CMD_TIMEOUT_S)
    if p.returncode != 0:
        return (
            f"security find-certificate failed for {cert_cn!r}: {(p.stderr or p.stdout).strip()}",
            "",
            "",
            cert_cn,
        )
    parse_err, pem_text, cert_sha1 = _extract_cert_pem_and_sha1(p.stdout or "")
    if parse_err:
        return parse_err, "", "", cert_cn
    return None, pem_text, cert_sha1, cert_cn


def _export_signing_cert_pem(
    user: str,
    identity_name: str,
    kc_path: str = "",
) -> Tuple[Optional[str], str, str, str]:
    if _need_privilege_drop(user):
        try:
            res = _run_as_dropped_user_op(
                user,
                "export-signing-cert-pem",
                {"user": user, "identity_name": identity_name, "kc_path": kc_path},
            )
            return (
                res.get("err"),
                str(res.get("pem") or ""),
                str(res.get("sha1") or ""),
                str(res.get("cert_cn") or identity_name),
            )
        except Exception as exc:
            return str(exc), "", "", identity_name
    return _export_signing_cert_pem_local(user, identity_name, kc_path)


def _parse_admin_codesign_trust_settings(dump_stdout: str, cert_cn: str) -> bool:
    """Return True if security dump-trust-settings -d trusts cert_cn for codeSign."""
    in_matching_cert = False
    in_setting = False
    setting_policy = ""
    setting_result = ""

    def _setting_grants_codesign(policy: str, result_type: str) -> bool:
        p_lo = policy.lower()
        r_lo = result_type.lower()
        policy_ok = (
            not p_lo
            or "code sign" in p_lo
            or "codesign" in p_lo
            or CODESIGN_POLICY_OID in p_lo
        )
        if not policy_ok:
            return False
        if "deny" in r_lo or "unspecified" in r_lo:
            return False
        # Apple Security.framework omits Result Type when kSecTrustSettingsResultTrustRoot.
        return (
            not r_lo
            or "trustroot" in r_lo
            or "trustasroot" in r_lo
            or "trust root" in r_lo
            or "trust as root" in r_lo
        )

    for raw_line in dump_stdout.splitlines():
        m_hdr = _TRUST_CERT_HDR_RE.match(raw_line)
        if m_hdr:
            if in_matching_cert and in_setting and _setting_grants_codesign(setting_policy, setting_result):
                return True
            in_matching_cert = (m_hdr.group(1).strip() == cert_cn)
            in_setting = False
            setting_policy = ""
            setting_result = ""
            continue
        if not in_matching_cert:
            continue
        m_cnt = _TRUST_COUNT_RE.match(raw_line)
        if m_cnt:
            if int(m_cnt.group(1)) == 0:
                # Empty trust settings array in Security.framework means unconditional TrustRoot.
                return True
            continue
        if _TRUST_SETTING_HDR_RE.match(raw_line):
            if in_setting and _setting_grants_codesign(setting_policy, setting_result):
                return True
            in_setting = True
            setting_policy = ""
            setting_result = ""
            continue
        if in_setting:
            m_kv = _TRUST_KV_RE.match(raw_line)
            if m_kv:
                key_lo = m_kv.group(1).strip().lower()
                val = m_kv.group(2).strip()
                if key_lo == "policy oid":
                    setting_policy = val
                elif key_lo == "result type":
                    setting_result = val

    if in_matching_cert and in_setting and _setting_grants_codesign(setting_policy, setting_result):
        return True
    return False


def _is_system_codesign_trusted(cert_cn: str, cert_sha1: str = "") -> Tuple[Optional[str], bool]:
    """Check whether cert_cn (and cert_sha1 if given) is trusted for codeSign in System domain."""
    p_dump = run_cmd(["security", "dump-trust-settings", "-d"], timeout=KEYCHAIN_CMD_TIMEOUT_S)
    dump_out = p_dump.stdout or ""
    dump_err = (p_dump.stderr or "").strip()
    if p_dump.returncode != 0:
        combined = f"{dump_out}\n{dump_err}".lower()
        if "no trust settings were found" in combined:
            return None, False
        return f"security dump-trust-settings -d failed: {dump_err or dump_out.strip()}", False
    if not _parse_admin_codesign_trust_settings(dump_out, cert_cn):
        return None, False
    if cert_sha1:
        want = cert_sha1.upper()
        p_sys = run_cmd(
            ["security", "find-certificate", "-a", "-Z", "-c", cert_cn, SYSTEM_KEYCHAIN_PATH],
            timeout=KEYCHAIN_CMD_TIMEOUT_S,
        )
        if p_sys.returncode != 0:
            return None, False
        sys_hashes = {m.group(1).upper() for m in _CERT_SHA1_RE.finditer(p_sys.stdout or "")}
        if want not in sys_hashes:
            return None, False
    return None, True


def _ensure_system_codesign_trust(
    user: str,
    identity_name: str,
    kc_path: str = "",
) -> Optional[str]:
    """Idempotently install public-cert codeSign trust into /Library/Keychains/System.keychain."""
    err, pem_text, cert_sha1, cert_cn = _export_signing_cert_pem(user, identity_name, kc_path)
    if err:
        return err
    if not pem_text:
        return f"signing certificate {identity_name!r} not found in user keychains"
    chk_err, already_trusted = _is_system_codesign_trusted(cert_cn, cert_sha1)
    if chk_err:
        return chk_err
    if already_trusted:
        return None

    td = tempfile.mkdtemp(prefix="vision-trust-")
    try:
        os.chmod(td, MODE_DIR_PRIVATE)
        cert_path = os.path.join(td, "signer.pem")
        fd = os.open(cert_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, MODE_FILE_PRIVATE)
        with os.fdopen(fd, "w", encoding="utf-8") as cf:
            cf.write(pem_text)
        p_add = run_cmd(
            [
                "security", "add-trusted-cert",
                "-d", "-r", "trustRoot", "-p", "codeSign",
                "-k", SYSTEM_KEYCHAIN_PATH,
                cert_path,
            ],
            timeout=KEYCHAIN_CMD_TIMEOUT_S,
        )
        if p_add.returncode != 0:
            return (
                f"security add-trusted-cert failed for {cert_cn!r}: "
                f"{(p_add.stderr or p_add.stdout).strip()}"
            )
        return None
    finally:
        shutil.rmtree(td, ignore_errors=True)


def ensure_local_signing_identity(
    user: str,
    identity_name: str = DEFAULT_SIGN_IDENTITY_NAME,
    trust_system: bool = False,
) -> Tuple[Optional[str], str, str]:
    """Non-interactively ensure a self-signed macOS code signing identity exists & is unlocked.

    Never mutates /Library/Keychains/System.keychain unless trust_system=True
    (opt-in for sudo setup-signing / provision).
    """
    if host_os() != "Darwin":
        return None, "", ""
    if not shutil.which("security") or not shutil.which("openssl"):
        return "security and openssl are required to create local signing identity", identity_name, ""
    if _need_privilege_drop(user):
        try:
            res = _run_as_dropped_user_op(
                user,
                "ensure-signing-identity",
                {"user": user, "identity_name": identity_name},
            )
            err = res.get("err")
            used_id = str(res.get("identity_name") or identity_name)
            kc_path = str(res.get("kc_path") or "")
        except Exception as exc:
            return str(exc), identity_name, ""
    else:
        err, used_id, kc_path = _ensure_local_signing_identity_local(user, identity_name=identity_name)
    if err:
        return err, used_id, kc_path
    if trust_system and not _is_apple_issued_identity(used_id):
        if not _is_running_as_root():
            return (
                f"installing System.keychain codeSign trust for {used_id!r} requires root (sudo)",
                used_id,
                kc_path,
            )
        trust_err = _ensure_system_codesign_trust(user, used_id, kc_path)
        if trust_err:
            return trust_err, used_id, kc_path
    return None, used_id, kc_path


def _mac_probe_signing(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    req_id = validate_sign_identity(str(req.get("sign_identity") or "auto"))
    if req_id == "-":
        return _item_res("macos.signing", "info", "ad-hoc signing requested (-)")
    target_id = DEFAULT_SIGN_IDENTITY_NAME if req_id in ("", "auto") else req_id
    user = ctx["user"]
    if _need_privilege_drop(user):
        try:
            res = _run_as_dropped_user_op(
                user,
                "probe-signing",
                {"user": user, "target_id": target_id},
            )
            if res.get("found"):
                return _item_res("macos.signing", "ok", f"{target_id} ({res.get('loc') or 'user keychain'})")
            if res.get("err"):
                return _item_res("macos.signing", "fail", str(res["err"]), target_id)
        except Exception as exc:
            return _item_res("macos.signing", "fail", str(exc), target_id)
    else:
        find_err, found, found_kc = _find_signing_identity_local(user, target_id)
        if find_err:
            return _item_res("macos.signing", "fail", find_err, target_id)
        if found:
            loc = found_kc or "user keychain"
            return _item_res("macos.signing", "ok", f"{target_id} ({loc})")
    return _item_res(
        "macos.signing",
        "warn",
        f"missing {target_id!r}",
        target_id,
        "local code signing certificate preserves macOS Camera TCC approval across deploys",
        fix="run: ./vision provision (or ./vision setup-signing)",
    )


def _mac_apply_signing(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    req_id = validate_sign_identity(str(req.get("sign_identity") or "auto"))
    if req_id == "-":
        return None
    target_id = DEFAULT_SIGN_IDENTITY_NAME if req_id in ("", "auto") else req_id
    err, _, _ = ensure_local_signing_identity(
        ctx["user"],
        identity_name=target_id,
    )
    return err


def _mac_probe_signing_trust(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    req_id = validate_sign_identity(str(req.get("sign_identity") or "auto"))
    if req_id == "-":
        return _item_res("macos.signing_trust", "info", "ad-hoc signing requested (-)")
    target_id = DEFAULT_SIGN_IDENTITY_NAME if req_id in ("", "auto") else req_id
    if _is_apple_issued_identity(target_id):
        return _item_res("macos.signing_trust", "ok", f"{target_id} (Apple-issued trust chain)")
    err, pem_text, cert_sha1, cert_cn = _export_signing_cert_pem(ctx["user"], target_id, "")
    if err:
        return _item_res(
            "macos.signing_trust",
            "fail",
            err,
            "trusted for codeSign in System.keychain",
        )
    if not pem_text:
        return _item_res(
            "macos.signing_trust",
            "warn",
            f"{target_id!r} not present yet (not trusted in System.keychain)",
            "trusted for codeSign in System.keychain",
            "System codeSign trust prevents macOS Local Network privacy re-prompts across deploys",
            fix="run: ./vision setup-signing",
        )
    chk_err, trusted = _is_system_codesign_trusted(cert_cn or target_id, cert_sha1)
    if chk_err:
        return _item_res(
            "macos.signing_trust",
            "fail",
            chk_err,
            "trusted for codeSign in System.keychain",
        )
    if trusted:
        return _item_res(
            "macos.signing_trust",
            "ok",
            f"{cert_cn or target_id} trusted for codeSign in System.keychain",
        )
    return _item_res(
        "macos.signing_trust",
        "warn",
        f"{cert_cn or target_id!r} not trusted for codeSign in System.keychain",
        "trusted for codeSign in System.keychain",
        "System codeSign trust prevents macOS Local Network privacy re-prompts across deploys",
        fix="run: ./vision setup-signing",
    )


def _mac_apply_signing_trust(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    req_id = validate_sign_identity(str(req.get("sign_identity") or "auto"))
    if req_id == "-":
        return None
    target_id = DEFAULT_SIGN_IDENTITY_NAME if req_id in ("", "auto") else req_id
    if _is_apple_issued_identity(target_id):
        return None
    err, _, _ = ensure_local_signing_identity(
        ctx["user"],
        identity_name=target_id,
        trust_system=True,
    )
    return err


def _unlock_token_path(user: str) -> str:
    override = os.environ.get("VISION_UNLOCK_TOKEN_FILE")
    if override:
        return override
    home = user_home_dir(user)
    return os.path.join(home, ".config", "frc-vision", "unlock.token")


def _ensure_unlock_token(user: str) -> str:
    tok_path = _unlock_token_path(user)
    if _need_privilege_drop(user):
        res = _run_as_dropped_user_op(
            user,
            "ensure-unlock-token",
            {"user": user, "tok_path": tok_path},
        )
        return str(res.get("tok_path") or tok_path)
    home = user_home_dir(user)
    _read_or_create_secret_file_local(tok_path, home)
    return tok_path


def _probe_unlock_token_local(tok_path: str, home: str = "") -> Dict[str, Any]:
    if home:
        anc_err = _check_no_symlink_ancestors_under(home, tok_path, "unlock token")
        if anc_err:
            return _item_res("security.unlock_token", "fail", anc_err, tok_path)
    if not os.path.lexists(tok_path):
        return _item_res(
            "security.unlock_token",
            "warn",
            "missing",
            tok_path,
            "Match Lock unlock token not provisioned yet",
            fix="run: ./vision provision",
        )
    st = os.lstat(tok_path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        return _item_res("security.unlock_token", "fail", "non-regular file", tok_path)
    if (st.st_mode & MODE_GROUP_WORLD_MASK) != 0:
        return _item_res(
            "security.unlock_token",
            "warn",
            f"mode {oct(stat.S_IMODE(st.st_mode))}",
            oct(MODE_FILE_PRIVATE),
            "unlock token permissions too permissive",
            fix="run: ./vision provision",
        )
    try:
        fd = os.open(tok_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            os.close(fd)
            return _item_res("security.unlock_token", "fail", "non-regular file", tok_path)
        with os.fdopen(fd, encoding="utf-8") as f:
            if not f.read().strip():
                return _item_res("security.unlock_token", "warn", "empty", "non-empty token", fix="run: ./vision provision")
    except OSError as exc:
        return _item_res("security.unlock_token", "fail", str(exc), tok_path)
    return _item_res("security.unlock_token", "ok", tok_path)


def _probe_unlock_token(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    tok_path = _unlock_token_path(ctx["user"])
    home = user_home_dir(ctx["user"])
    if _need_privilege_drop(ctx["user"]):
        try:
            res = _run_as_dropped_user_op(
                ctx["user"],
                "probe-unlock-token",
                {"tok_path": tok_path, "home": home},
            )
            return res["item"]
        except Exception as exc:
            return _item_res("security.unlock_token", "fail", str(exc), tok_path)
    return _probe_unlock_token_local(tok_path, home=home)


def _apply_unlock_token(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    try:
        _ensure_unlock_token(ctx["user"])
        return None
    except Exception as exc:
        return str(exc)


def _probe_toolchain(req: Dict[str, Any], ctx: Dict[str, Any]) -> Dict[str, Any]:
    if not req.get("build_host"):
        return _item_res("build_host.toolchain", "info", "not requested")
    path_str = _with_brew_path()["PATH"]
    bazel = _find_bazel_bin(path_str)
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
    bad_links: List[str] = []
    missing: List[str] = []
    for d in req_dirs:
        if not os.path.lexists(d):
            missing.append(d)
        else:
            st = os.lstat(d)
            if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                bad_links.append(d)
    if bad_links:
        return _item_res("storage.prefix", "fail", f"symlink or non-directory: {', '.join(bad_links)}", prefix,
                         fix="remove symlink/non-directory and re-run: ./vision provision")
    if missing:
        return _item_res("storage.prefix", "fail", f"missing: {', '.join(missing)}", prefix,
                         fix="run: ./vision provision")
    return _item_res("storage.prefix", "ok", f"{prefix}/{{bundles,config,logs,recordings}} present", prefix)


def _apply_storage(req: Dict[str, Any], ctx: Dict[str, Any]) -> Optional[str]:
    prefix = ctx["prefix"]
    user = ctx["user"]
    is_root = (current_user_name() == "root")
    parent = os.path.dirname(prefix)
    if parent and not os.path.lexists(parent):
        os.makedirs(parent, mode=MODE_DIR_PUBLIC, exist_ok=True)

    if os.path.lexists(prefix):
        st_p = os.lstat(prefix)
        if stat.S_ISLNK(st_p.st_mode) or not stat.S_ISDIR(st_p.st_mode):
            return f"refusing symlink or non-directory storage path {prefix}"
        prefix_created = False
    else:
        try:
            os.mkdir(prefix, MODE_DIR_PUBLIC)
            prefix_created = True
        except FileExistsError:
            st_p = os.lstat(prefix)
            if stat.S_ISLNK(st_p.st_mode) or not stat.S_ISDIR(st_p.st_mode):
                return f"refusing symlink or non-directory storage path {prefix}"
            prefix_created = False

    try:
        prefix_fd = _open_dir_nofollow(prefix)
    except OSError as exc:
        return f"refusing symlink or non-directory storage path {prefix}: {exc}"

    try:
        pfst = os.fstat(prefix_fd)
        if not stat.S_ISDIR(pfst.st_mode):
            return f"refusing non-directory storage path {prefix}"
        os.fchmod(prefix_fd, MODE_DIR_PUBLIC)
        if is_root and (prefix_created or pfst.st_uid == 0):
            uid = user_uid(user)
            gid = user_gid(user)
            if pfst.st_uid != uid or pfst.st_gid != gid:
                os.fchown(prefix_fd, uid, gid)

        dir_flags = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | getattr(os, "O_NOFOLLOW", 0)
        for sub in ("bundles", "config", "logs", "recordings"):
            d = os.path.join(prefix, sub)
            st = _stat_in_dir_nofollow(prefix_fd, sub)
            if st is not None:
                if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                    return f"refusing symlink or non-directory storage path {d}"
                sub_created = False
            else:
                try:
                    os.mkdir(sub, MODE_DIR_PUBLIC, dir_fd=prefix_fd)
                    sub_created = True
                except FileExistsError:
                    st = _stat_in_dir_nofollow(prefix_fd, sub)
                    if st is None or stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
                        return f"refusing symlink or non-directory storage path {d}"
                    sub_created = False

            try:
                sub_fd = os.open(sub, dir_flags, dir_fd=prefix_fd)
            except OSError as exc:
                return f"refusing symlink or non-directory storage path {d}: {exc}"
            try:
                sfst = os.fstat(sub_fd)
                if not stat.S_ISDIR(sfst.st_mode):
                    return f"refusing non-directory storage path {d}"
                os.fchmod(sub_fd, MODE_DIR_PUBLIC)
                if is_root and (sub_created or sfst.st_uid == 0):
                    uid = user_uid(user)
                    gid = user_gid(user)
                    if sfst.st_uid != uid or sfst.st_gid != gid:
                        os.fchown(sub_fd, uid, gid)
            finally:
                os.close(sub_fd)
    finally:
        os.close(prefix_fd)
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
    Item("macos.firewall", _mac_probe_firewall, _mac_apply_firewall),
    Item("macos.signing", _mac_probe_signing, _mac_apply_signing),
    Item("macos.signing_trust", _mac_probe_signing_trust, _mac_apply_signing_trust),
    Item("ssh.remote_login", _mac_probe_ssh, _apply_authorized_key),
    Item("macos.radios", _mac_probe_radios, _mac_apply_radios),
    Item("network.ethernet", _mac_probe_network, None),
    Item("network.hostname", _mac_probe_hostname, None),
    Item("storage.prefix", _probe_storage, _apply_storage),
    Item("security.unlock_token", _probe_unlock_token, _apply_unlock_token),
    Item("build_host.toolchain", _probe_toolchain, None),
    Item("macos.cameras", _mac_probe_cameras, None),
]

LINUX_ITEMS: List[Item] = [
    Item("platform.os", _linux_probe_platform, None),
    Item("disk.free_gib", _probe_disk, None),
    Item("ssh.authorized_keys", _linux_probe_unmanaged("ssh.authorized_keys", "managed via apply"), _apply_authorized_key),
    Item("storage.prefix", _probe_storage, _apply_storage),
    Item("security.unlock_token", _probe_unlock_token, _apply_unlock_token),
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
            pv_cached = run_cmd(["sudo", "-n", "-v"], timeout=CMD_DEFAULT_TIMEOUT_S)
            if pv_cached.returncode != 0:
                if not sys.stdin.isatty():
                    return {
                        "ok": False,
                        "error": (
                            "sudo authentication failed before Homebrew install "
                            "(no interactive TTY available; re-run from an interactive terminal)"
                        ),
                    }
                pv = run_cmd(["sudo", "-v"], timeout=None, capture=False)
                if pv.returncode != 0:
                    return {"ok": False, "error": "sudo authentication failed before Homebrew install"}
            brew_url = "https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh"
            env_brew = dict(env)
            env_brew["NONINTERACTIVE"] = "1"
            p_dl = run_cmd(["curl", "-fsSL", brew_url], timeout=CMD_DEFAULT_TIMEOUT_S)
            if p_dl.returncode != 0 or not p_dl.stdout:
                return {"ok": False, "error": f"failed to download Homebrew installer: {p_dl.stderr.strip()}"}
            p_ins = subprocess.run(["/bin/bash", "-c", p_dl.stdout], env=env_brew, check=False)
            if p_ins.returncode != 0:
                return {"ok": False, "error": f"Homebrew install failed (exit {p_ins.returncode})"}
            env = _with_brew_path()

        brew_bin = shutil.which("brew", path=env["PATH"])
        if not brew_bin:
            return {"ok": False, "error": "brew still not on PATH after install"}

        bazel_bin = _find_bazel_bin(env["PATH"])
        need_bazelisk = True
        if bazel_bin:
            try:
                real = os.path.realpath(bazel_bin)
                if "bazelisk" in os.path.basename(real):
                    need_bazelisk = False
                else:
                    with open(real, "rb") as f:
                        if b"BAZELISK_SKIP_WRAPPER" in f.read(BAZELISK_WRAPPER_SCAN_BYTES):
                            need_bazelisk = False
            except OSError:
                pass
        if need_bazelisk:
            log("installing bazelisk via Homebrew...")
            p = run_cmd([brew_bin, "install", "bazelisk"], timeout=None, env=env, capture=False)
            if p.returncode != 0:
                return {"ok": False, "error": f"brew install bazelisk failed (exit {p.returncode})"}

        return {"ok": True, "bazel": _find_bazel_bin(_with_brew_path()["PATH"]) or ""}

    if sysname == "Linux":
        missing = [c for c in ("git", "curl") if not shutil.which(c, path=env["PATH"])]
        bazel_bin = _find_bazel_bin(env["PATH"])
        if not bazel_bin:
            missing.append("bazel/bazelisk")
        if missing:
            return {"ok": False, "error": f"missing Linux build tools: {', '.join(missing)}"}
        return {"ok": True, "bazel": bazel_bin}

    return {"ok": False, "error": f"unsupported build host OS: {sysname}"}


# --- Probe / Apply verbs -----------------------------------------------------

def verb_probe(req: Dict[str, Any]) -> Dict[str, Any]:
    sysname = host_os()
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    user = resolve_vision_user(req)
    port = validate_port(req.get("port") or DEFAULT_HTTP_PORT, "port")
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
    apply_ids = {it.id for it in table if it.apply is not None}
    # Items whose apply() is intentionally a no-op unless an opt-in flag/input
    # was supplied stay advisory warnings when that opt-in was not requested.
    if not req.get("competition_radios_off"):
        apply_ids.discard("macos.radios")
    if not str(req.get("ssh_public_key") or "").strip():
        apply_ids.discard("ssh.remote_login")
        apply_ids.discard("ssh.authorized_keys")
    if sysname == "Darwin" and not _mac_firewall_target_paths(ctx["prefix"]):
        # Pre-deploy fresh host: no FRCVisionServer.app exists yet to register
        # with socketfilterfw. Keep macos.firewall as an advisory warning until
        # after ./vision deploy installs the bundle; real socketfilterfw errors
        # still return status="fail" and fail Stage 2 closed.
        apply_ids.discard("macos.firewall")

    non_net_fails = []
    for i in after["items"]:
        if i["id"].startswith("network."):
            continue
        if i["status"] == "fail":
            non_net_fails.append(i)
        elif i["status"] == "warn" and i["id"] in apply_ids:
            non_net_fails.append(i)
            msg = f"{i['id']}: still warn after apply ({i.get('actual', '')})"
            if not any(e.startswith(f"{i['id']}:") for e in errors):
                errors.append(msg)

    return {
        "ok": (not errors) and (not non_net_fails),
        "platform": sysname,
        "applied": applied,
        "errors": errors,
        "items": after["items"],
        "runtime": after.get("runtime"),
    }


# --- Transactional static Ethernet + hostname (45s auto-rollback) ------------

def _ensure_secure_net_tx_dir(tx_dir: Optional[str] = None) -> str:
    root = tx_dir or NET_TX_DIR
    if os.path.lexists(root):
        st = os.lstat(root)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"refusing non-directory network tx dir {root}")
        if os.geteuid() == 0 and st.st_uid != 0:
            raise RuntimeError(f"refusing non-root network tx dir {root} (uid={st.st_uid})")
        os.chmod(root, MODE_DIR_PRIVATE)
    else:
        os.makedirs(root, mode=MODE_DIR_PRIVATE, exist_ok=True)
        os.chmod(root, MODE_DIR_PRIVATE)
        st = os.lstat(root)
        if stat.S_ISLNK(st.st_mode) or not stat.S_ISDIR(st.st_mode):
            raise RuntimeError(f"refusing non-directory network tx dir {root}")
        if os.geteuid() == 0 and st.st_uid != 0:
            raise RuntimeError(f"refusing non-root network tx dir {root} (uid={st.st_uid})")
    return root


def _net_tx_path(tx_id: str, tx_dir: Optional[str] = None) -> str:
    if not TX_ID_RE.match(tx_id):
        raise ValueError(f"invalid tx_id {tx_id!r}")
    return os.path.join(tx_dir or NET_TX_DIR, f"frc_vision_net_tx_{tx_id}.pending")


def _net_ack_dir(user: str) -> str:
    home, _ = _resolve_ack_user_home_and_uid(user)
    return os.path.join(home, ".cache", "frc-vision", "net_ack")


def _net_ack_path(tx_id: str, user: str) -> str:
    if not TX_ID_RE.match(tx_id):
        raise ValueError(f"invalid tx_id {tx_id!r}")
    return os.path.join(_net_ack_dir(user), f"frc_vision_net_tx_{tx_id}.ack")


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
) -> bool:
    ok = True
    if restore_net:
        if prev_net.get("mode") == "manual" and prev_net.get("ip"):
            p = run_cmd(_setmanual_argv(
                iface,
                prev_net["ip"],
                prev_net.get("mask") or "255.255.255.0",
                prev_net.get("router") or "",
            ))
        else:
            # Handle "dhcp", "unknown", or IP-less prior state by restoring DHCP
            # so a failed/unconfirmed static IP never leaves the host locked out.
            p = run_cmd(["networksetup", "-setdhcp", iface])
        if p.returncode != 0:
            log(f"network restore failed on {iface}: {(p.stderr or p.stdout).strip()}")
            ok = False
    if restore_host:
        for k in ("ComputerName", "LocalHostName", "HostName"):
            if prev_host.get(k):
                p = run_cmd(["scutil", "--set", k, prev_host[k]])
                if p.returncode != 0:
                    log(f"hostname restore failed for {k}: {(p.stderr or p.stdout).strip()}")
                    ok = False
            elif k == "HostName" and k in prev_host:
                # Fresh macOS hosts typically have HostName unset (empty); clear it back
                # to unset instead of leaving the unconfirmed hostname active.
                p = run_cmd(["scutil", "--set", k, ""])
                if p.returncode != 0:
                    log(f"hostname clear failed for {k}: {(p.stderr or p.stdout).strip()}")
                    ok = False
    return ok


def _macos_boot_epoch_s() -> Optional[int]:
    if host_os() != "Darwin":
        return None
    p = run_cmd(["sysctl", "-n", "kern.boottime"], timeout=SYSCTL_TIMEOUT_S)
    if p.returncode != 0:
        return None
    m = re.search(r"sec\s*=\s*(\d+)", p.stdout)
    return int(m.group(1)) if m else None


def _copy_file(src: str, dst: str) -> str:
    """Copy file bytes and mode bits without chflags (avoids macOS EPERM on flagged files)."""
    shutil.copyfile(src, dst)
    os.chmod(dst, stat.S_IMODE(os.stat(src).st_mode))
    return dst


def _ensure_network_recovery_daemon() -> bool:
    """Install root LaunchDaemon on macOS to recover pending network tx after reboot.

    Returns True when the rollback recovery agent script is staged and usable
    on disk (or on non-Darwin/non-root test hosts where no LaunchDaemon install
    is performed), and False if staging failed.
    """
    if host_os() != "Darwin" or os.geteuid() != 0:
        return True
    try:
        agent_dir = os.path.dirname(NET_RECOVER_AGENT)
        os.makedirs(agent_dir, mode=MODE_DIR_PUBLIC, exist_ok=True)
        if _IN_MEMORY_AGENT_SOURCE is not None:
            tmp_ag = f"{NET_RECOVER_AGENT}.tmp.{secrets.token_hex(PLIST_TMP_SUFFIX_BYTES)}"
            with open(tmp_ag, "w", encoding="utf-8") as af:
                af.write(_IN_MEMORY_AGENT_SOURCE)
            os.chmod(tmp_ag, MODE_DIR_PUBLIC)
            os.replace(tmp_ag, NET_RECOVER_AGENT)
        else:
            src_self = os.path.realpath(__file__)
            if src_self != os.path.realpath(NET_RECOVER_AGENT) and os.path.isfile(src_self):
                tmp_ag = f"{NET_RECOVER_AGENT}.tmp.{secrets.token_hex(PLIST_TMP_SUFFIX_BYTES)}"
                _copy_file(src_self, tmp_ag)
                os.chmod(tmp_ag, MODE_DIR_PUBLIC)
                os.replace(tmp_ag, NET_RECOVER_AGENT)

        plist_dir = os.path.dirname(NET_RECOVER_PLIST)
        os.makedirs(plist_dir, mode=MODE_DIR_PUBLIC, exist_ok=True)
        plist_data = {
            "Label": NET_RECOVER_LABEL,
            "ProgramArguments": ["/usr/bin/python3", NET_RECOVER_AGENT, "_recover-network"],
            "RunAtLoad": True,
            "KeepAlive": False,
        }
        tmp_pl = f"{NET_RECOVER_PLIST}.tmp.{secrets.token_hex(PLIST_TMP_SUFFIX_BYTES)}"
        with open(tmp_pl, "wb") as f:
            plistlib.dump(plist_data, f, fmt=plistlib.FMT_XML, sort_keys=True)
        os.chmod(tmp_pl, MODE_FILE_PUBLIC)
        os.replace(tmp_pl, NET_RECOVER_PLIST)
        return os.path.isfile(NET_RECOVER_AGENT)
    except OSError as exc:
        log(f"error: failed to install network recovery daemon: {exc}")
        return False


def _validate_prev_host(prev_host: Any) -> Dict[str, str]:
    if not isinstance(prev_host, dict):
        raise ValueError("prev_host must be an object")
    out: Dict[str, str] = {}
    for k in ("LocalHostName", "HostName"):
        v = str(prev_host.get(k) or "")
        if v:
            out[k] = validate_hostname(v)
    cn = str(prev_host.get("ComputerName") or "")
    if cn:
        if len(cn) > MAX_COMPUTER_NAME_LEN or cn.startswith("-") or any(c in cn for c in ("\n", "\r", "\0")):
            raise ValueError(f"invalid prev_host.ComputerName {cn!r}")
        out["ComputerName"] = cn
    return out


def _validate_prev_net(prev_net: Any) -> Dict[str, Any]:
    if not isinstance(prev_net, dict):
        raise ValueError("prev_net must be an object")
    mode = str(prev_net.get("mode") or "unknown")
    if mode not in ("manual", "dhcp", "unknown"):
        raise ValueError(f"invalid prev_net.mode {mode!r}")
    out: Dict[str, Any] = {"mode": mode, "ip": None, "mask": None, "router": None}
    if prev_net.get("ip"):
        out["ip"] = validate_ipv4_host(str(prev_net["ip"]), "prev_net.ip")
    if prev_net.get("mask"):
        out["mask"] = validate_netmask(str(prev_net["mask"]))
    if prev_net.get("router"):
        out["router"] = validate_ipv4_host(str(prev_net["router"]), "prev_net.router")
    return out


def _read_and_validate_tx_token(token_path: str) -> Optional[Dict[str, Any]]:
    try:
        st_stat = os.lstat(token_path)
    except OSError:
        return None
    if stat.S_ISLNK(st_stat.st_mode) or not stat.S_ISREG(st_stat.st_mode):
        log(f"refusing non-regular network tx token {token_path}")
        return None
    if os.geteuid() == 0:
        if st_stat.st_uid != 0:
            log(f"refusing non-root network tx token {token_path} (uid={st_stat.st_uid})")
            return None
        if (st_stat.st_mode & MODE_GROUP_WORLD_MASK) != 0:
            log(f"refusing group/world-accessible network tx token {token_path} (mode={oct(stat.S_IMODE(st_stat.st_mode))})")
            return None
    try:
        fd = os.open(token_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "r", encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError) as exc:
        log(f"unreadable network tx token {token_path}: {exc}")
        return None
    if not isinstance(data, dict):
        log(f"invalid non-object network tx token {token_path}")
        return None

    tx_id = str(data.get("tx_id") or "")
    if not TX_ID_RE.match(tx_id):
        log(f"refusing network tx token {token_path} with invalid tx_id {tx_id!r}")
        return None
    base = os.path.basename(token_path)
    if base.startswith("frc_vision_net_tx_") and base.endswith(".pending"):
        stem = base[len("frc_vision_net_tx_"):-len(".pending")]
        if stem != tx_id:
            log(f"refusing network tx token {token_path}: filename tx_id {stem!r} != {tx_id!r}")
            return None

    try:
        user = str(data.get("user") or "")
        _resolve_ack_user_home_and_uid(user)
        iface = validate_interface(str(data.get("iface") or ""))
        prev_net = _validate_prev_net(data.get("prev_net") or {})
        prev_host = _validate_prev_host(data.get("prev_host") or {})
        ack_path = _net_ack_path(tx_id, user)
    except ValueError as exc:
        log(f"refusing invalid network tx token {token_path}: {exc}")
        return None

    return {
        "tx_id": tx_id,
        "user": user,
        "ack_path": ack_path,  # Derived deterministically from (user, tx_id); never from JSON.
        "iface": iface,
        "prev_net": prev_net,
        "prev_host": prev_host,
        "want_net": data.get("want_net") if isinstance(data.get("want_net"), dict) else {},
        "want_host": str(data.get("want_host") or ""),
        "created_at": float(data.get("created_at") or 0.0),
        "expires_at": float(data.get("expires_at") or 0.0),
    }


def recover_pending_network_transactions(
    tx_dir: Optional[str] = None,
    assume_boot: bool = False,
) -> List[Dict[str, Any]]:
    """Recover or clean up persisted network transactions after a reboot or expiry."""
    root = tx_dir or NET_TX_DIR
    if not os.path.lexists(root):
        return []
    try:
        root_st = os.lstat(root)
    except OSError:
        return []
    if stat.S_ISLNK(root_st.st_mode) or not stat.S_ISDIR(root_st.st_mode):
        log(f"refusing non-directory network tx root {root}")
        return []
    if os.geteuid() == 0 and root_st.st_uid != 0:
        log(f"refusing non-root network tx root {root} (uid={root_st.st_uid})")
        return []
    now_epoch = time.time()
    boot_epoch = _macos_boot_epoch_s()
    results: List[Dict[str, Any]] = []
    for entry in sorted(os.listdir(root)):
        if not (entry.startswith("frc_vision_net_tx_") and entry.endswith(".pending")):
            continue
        token_path = os.path.join(root, entry)
        st = _read_and_validate_tx_token(token_path)
        if st is None:
            continue
        tx_id = st["tx_id"]
        user = st["user"]
        ack_path = st["ack_path"]
        if _tx_is_confirmed(token_path, ack_path, tx_id, user=user):
            _cleanup_tx_files(token_path, ack_path)
            results.append({"tx_id": tx_id, "action": "cleaned_confirmed"})
            continue
        created_at = st["created_at"]
        expires_at = st["expires_at"]
        rebooted_since = (boot_epoch is not None and created_at > 0.0 and boot_epoch > created_at)
        expired = (expires_at > 0.0 and now_epoch >= expires_at)
        if assume_boot or rebooted_since or expired or created_at == 0.0:
            restored = _restore_network_state(
                st["iface"],
                st["prev_net"],
                st["prev_host"],
            )
            if restored:
                _cleanup_tx_files(token_path, ack_path)
                results.append({"tx_id": tx_id, "action": "rolled_back"})
            else:
                results.append({"tx_id": tx_id, "action": "rollback_failed"})
    return results


def _tx_is_confirmed(token_path: str, ack_path: str, tx_id: str, user: str = "") -> bool:
    if not os.path.lexists(token_path):
        return True
    if not ack_path or not tx_id or not os.path.lexists(ack_path):
        return False
    try:
        st = os.lstat(ack_path)
        if not stat.S_ISREG(st.st_mode):
            return False
        if (st.st_mode & MODE_GROUP_WORLD_WRITE_MASK) != 0:
            return False
        if os.geteuid() == 0 and user:
            _, expected_uid = _resolve_ack_user_home_and_uid(user)
            if expected_uid is not None and st.st_uid != expected_uid:
                return False
        fd = os.open(ack_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "r", encoding="utf-8") as f:
            return f.read().strip() == tx_id
    except (OSError, ValueError):
        return False


def _cleanup_tx_files(token_path: str, ack_path: str = "") -> None:
    for p in (token_path, ack_path):
        if p:
            try:
                os.unlink(p)
            except OSError:
                pass


def _run_rollback_timer(token_path: str, delay_s: int) -> int:
    if not os.path.lexists(token_path):
        return 0
    st = _read_and_validate_tx_token(token_path)
    if st is None:
        return 1
    ack_path = st["ack_path"]
    tx_id = st["tx_id"]
    user = st["user"]
    deadline = time.monotonic() + max(0, delay_s)
    while True:
        if _tx_is_confirmed(token_path, ack_path, tx_id, user=user):
            _cleanup_tx_files(token_path, ack_path)
            return 0
        rem = deadline - time.monotonic()
        if rem <= 0:
            break
        time.sleep(min(NETWORK_ROLLBACK_POLL_INTERVAL_S, rem))
    if _tx_is_confirmed(token_path, ack_path, tx_id, user=user):
        _cleanup_tx_files(token_path, ack_path)
        return 0
    restored = _restore_network_state(st["iface"], st["prev_net"], st["prev_host"])
    if restored:
        _cleanup_tx_files(token_path, ack_path)
        return 0
    return 1


def _run_commit_network(token_path: str, apply_delay_s: int, rollback_timeout_s: int) -> int:
    if apply_delay_s > 0:
        time.sleep(apply_delay_s)
    if not os.path.lexists(token_path):
        return 0
    st = _read_and_validate_tx_token(token_path)
    if st is None:
        return 1
    iface = st["iface"]
    prev_net = st["prev_net"]
    prev_host = st["prev_host"]
    want_net = st["want_net"]
    want_host = st["want_host"]
    ack_path = st["ack_path"]

    host_dirty = False
    if want_host:
        want_host = validate_hostname(want_host)
        for k in ("ComputerName", "LocalHostName", "HostName"):
            p = run_cmd(["scutil", "--set", k, want_host])
            if p.returncode != 0:
                if host_dirty:
                    _restore_network_state(iface, prev_net, prev_host, restore_net=False, restore_host=True)
                _cleanup_tx_files(token_path, ack_path)
                return 1
            host_dirty = True
    if want_net.get("ip"):
        w_ip = validate_ipv4_host(str(want_net["ip"]), "want_net.ip")
        w_mask = validate_netmask(str(want_net.get("mask") or "255.255.255.0"))
        w_router = validate_ipv4_host(str(want_net["router"]), "want_net.router") if want_net.get("router") else ""
        p = run_cmd(_setmanual_argv(iface, w_ip, w_mask, w_router))
        if p.returncode != 0:
            if host_dirty:
                _restore_network_state(iface, prev_net, prev_host, restore_net=False, restore_host=True)
            _cleanup_tx_files(token_path, ack_path)
            return 1
    return _run_rollback_timer(token_path, rollback_timeout_s)


def verb_apply_network(req: Dict[str, Any]) -> Dict[str, Any]:
    if host_os() != "Darwin":
        return {"ok": True, "unmanaged": True, "detail": "static network configuration is not managed on Linux"}

    user = resolve_vision_user(req)
    _resolve_ack_user_home_and_uid(user)
    iface = validate_interface(req.get("interface") or "Ethernet")
    want_ip = validate_ipv4_host(req["ip"], "ip") if req.get("ip") else ""
    want_mask = validate_netmask(req.get("mask") or "255.255.255.0") if want_ip else ""
    want_router = validate_ipv4_host(req["router"], "router") if (want_ip and req.get("router")) else ""
    want_host = validate_hostname(req["hostname"]) if req.get("hostname") else ""
    tx_id = str(req.get("tx_id") or "")
    timeout_s = int(req.get("rollback_timeout_s") or DEFAULT_NETWORK_ROLLBACK_TIMEOUT_S)
    if timeout_s < MIN_NETWORK_ROLLBACK_TIMEOUT_S or timeout_s > MAX_NETWORK_ROLLBACK_TIMEOUT_S:
        raise ValueError(f"invalid rollback_timeout_s {timeout_s}")
    raw_delay = req.get("apply_delay_s")
    apply_delay_s = DEFAULT_NETWORK_APPLY_DELAY_S if raw_delay is None else int(raw_delay)
    if apply_delay_s < MIN_NETWORK_APPLY_DELAY_S or apply_delay_s > MAX_NETWORK_APPLY_DELAY_S:
        raise ValueError(f"invalid apply_delay_s {apply_delay_s}")

    _ensure_secure_net_tx_dir()
    token_path = _net_tx_path(tx_id)
    ack_path = _net_ack_path(tx_id, user)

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
    now_epoch = time.time()
    try:
        fd = os.open(token_path, flags, MODE_FILE_PRIVATE)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({
                "tx_id": tx_id,
                "user": user,
                "iface": iface,
                "prev_net": prev_net,
                "prev_host": prev_host,
                "want_net": {"ip": want_ip, "mask": want_mask, "router": want_router},
                "want_host": want_host,
                "created_at": now_epoch,
                "expires_at": now_epoch + float(timeout_s + apply_delay_s),
            }, f)
            f.flush()
            os.fsync(f.fileno())
        os.chmod(token_path, MODE_FILE_PRIVATE)
    except Exception:
        _cleanup_tx_files(token_path, ack_path)
        raise

    recovery_ok = True
    if not req.get("no_rollback_timer"):
        recovery_ok = _ensure_network_recovery_daemon()

    script_path = (
        NET_RECOVER_AGENT
        if (_IN_MEMORY_AGENT_SOURCE is not None and os.path.isfile(NET_RECOVER_AGENT))
        else (os.path.realpath(__file__) if "__file__" in globals() else "")
    )
    if not req.get("no_rollback_timer") and (
        not recovery_ok or not script_path or not os.path.isfile(script_path)
    ):
        _cleanup_tx_files(token_path, ack_path)
        return {
            "ok": False,
            "error": (
                "refusing to apply network changes: failed to stage rollback "
                f"recovery script ({NET_RECOVER_AGENT})"
            ),
        }

    if apply_delay_s > 0:
        if not req.get("no_rollback_timer"):
            subprocess.Popen(
                [
                    sys.executable,
                    script_path,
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
            [sys.executable, script_path, "_rollback-network", token_path, str(timeout_s)],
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
    user = resolve_vision_user(req)
    token_path = _net_tx_path(tx_id)
    ack_dir = _net_ack_dir(user)
    ack_path = _net_ack_path(tx_id, user)
    iface = validate_interface(req.get("interface") or "Ethernet")
    actual = parse_networksetup_getinfo(run_cmd(["networksetup", "-getinfo", iface]).stdout)
    # NET_TX_DIR is root-owned 0o700 so non-root confirm cannot stat inside it
    # (PermissionError); FileNotFoundError proves no transaction is pending.
    try:
        os.lstat(token_path)
    except PermissionError:
        pass
    except FileNotFoundError:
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
    home, _ = _resolve_ack_user_home_and_uid(user)
    if _need_privilege_drop(user):
        _run_as_dropped_user_op(
            user,
            "write-net-ack",
            {"user": user, "tx_id": tx_id, "ack_path": ack_path, "ack_dir": ack_dir},
        )
    else:
        _write_net_ack_local(home, ack_dir, ack_path, tx_id)
    return {"ok": True, "confirmed": True, "tx_id": tx_id, "actual": actual}


def _write_net_ack_local(home: str, ack_dir: str, ack_path: str, tx_id: str) -> None:
    if os.path.lexists(ack_path):
        st0 = os.lstat(ack_path)
        if stat.S_ISLNK(st0.st_mode) or not stat.S_ISREG(st0.st_mode):
            raise RuntimeError(f"refusing non-regular ack file {ack_path}")
    _makedirs_owned_under_home_local(
        ack_dir,
        home,
        leaf_mode=MODE_DIR_PRIVATE,
        ancestor_mode=MODE_DIR_PUBLIC,
    )
    dir_fd = _open_dir_nofollow(ack_dir)
    base_name = os.path.basename(ack_path)
    try:
        st = _stat_in_dir_nofollow(dir_fd, base_name)
        if st is not None and (stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode)):
            raise RuntimeError(f"refusing non-regular ack file {ack_path}")
        tmp_name = f".{base_name}.tmp.{secrets.token_hex(TMP_SUFFIX_BYTES)}"
        cflags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp_name, cflags, MODE_FILE_PRIVATE, dir_fd=dir_fd)
        try:
            os.fchmod(fd, MODE_FILE_PRIVATE)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(tx_id + "\n")
                f.flush()
                os.fsync(f.fileno())
            os.rename(tmp_name, base_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except Exception:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
            raise
    finally:
        os.close(dir_fd)


# --- Atomic bundle assembly, codesigning, install, rollback ------------------

def _atomic_symlink(target: str, link_path: str) -> None:
    parent = os.path.dirname(link_path)
    tmp_link = os.path.join(parent, f".{os.path.basename(link_path)}.tmp.{secrets.token_hex(TMP_SUFFIX_BYTES)}")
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
                os.chmod(p, mode & ~MODE_ALL_WRITE_MASK)
        for dn in dirnames:
            p = os.path.join(dirpath, dn)
            if not os.path.islink(p):
                mode = stat.S_IMODE(os.lstat(p).st_mode)
                os.chmod(p, mode & ~MODE_ALL_WRITE_MASK)
    mode = stat.S_IMODE(os.lstat(root_dir).st_mode)
    os.chmod(root_dir, mode & ~MODE_ALL_WRITE_MASK)


def _rmtree_readonly(path: str) -> None:
    if not os.path.lexists(path):
        return
    if os.path.islink(path) or os.path.isfile(path):
        os.unlink(path)
        return
    for dirpath, dirnames, filenames in os.walk(path, topdown=True):
        try:
            os.chmod(dirpath, stat.S_IMODE(os.lstat(dirpath).st_mode) | MODE_DIR_PRIVATE)
        except OSError:
            pass
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            if not os.path.islink(p):
                try:
                    os.chmod(p, stat.S_IMODE(os.lstat(p).st_mode) | MODE_FILE_PRIVATE)
                except OSError:
                    pass
    shutil.rmtree(path)


def _build_bundle_info_plist(bundle_id: str) -> Dict[str, Any]:
    """Generate Info.plist dict for FRCVisionServer.app (matching core/capture/Info.plist)."""
    return {
        "CFBundleDevelopmentRegion": "en",
        "CFBundleIdentifier": BUNDLE_IDENTIFIER,
        "CFBundleName": "FRCVisionServer",
        "CFBundlePackageType": "APPL",
        "NSCameraUsageDescription": "Vision captures camera frames for AprilTag detection and pose estimation.",
        "NSLocalNetworkUsageDescription": (
            "Theia connects to the FRC roboRIO over NetworkTables 4 "
            "and serves the local vision dashboard."
        ),
        "CFBundleExecutable": "vision_server",
        "CFBundleInfoDictionaryVersion": "6.0",
        "CFBundleShortVersionString": "1.1.0",
        "CFBundleVersion": bundle_id,
    }


def _render_run_sh(
    prefix: str,
    port: int,
    layout: str,
    nt_team: Optional[int],
    nt_host: str,
    nt_port: int,
    bundle_id: str = "",
    is_macos: bool = False,
    unlock_token_file: str = "",
) -> str:
    if is_macos:
        app_root = f"{prefix}/{CANONICAL_APP_BUNDLE_NAME}"
        bin_expr = f'"{app_root}/Contents/MacOS/vision_server"'
        web_expr = f'"{app_root}/Contents/Resources/web/dist"'
        layout_expr = f'"{app_root}/Contents/Resources/layouts/{layout}"'
    else:
        bin_expr = '"$DIR/vision_server"'
        web_expr = '"$DIR/web/dist"'
        layout_expr = f'"$DIR/layouts/{layout}"'
    args = [
        bin_expr,
        "--live",
        "--port", str(port),
        "--web-dir", web_expr,
        "--layout", layout_expr,
        "--config", f'"{prefix}/config/vision_config.json"',
        "--record-dir", f'"{prefix}/recordings"',
        "--nt-port", str(nt_port),
    ]
    if nt_host:
        args.extend(["--nt-host", f'"{nt_host}"'])
    elif nt_team is not None:
        args.extend(["--nt-team", str(nt_team)])
    if unlock_token_file:
        args.extend(["--unlock-token-file", f'"{unlock_token_file}"'])
    args.append('"$@"')
    joined = " \\\n  ".join(args)
    env_lines = ""
    if bundle_id:
        env_lines += f'export VISION_BUNDLE_ID="{bundle_id}"\n'
    return (
        "#!/usr/bin/env bash\n"
        "# Managed by vision deploy (immutable bundle launcher).\n"
        "set -euo pipefail\n"
        'DIR="$(cd "$(dirname "$0")" && pwd -P)"\n'
        f"{env_lines}"
        f"exec {joined}\n"
    )


def _codesign_macos_bundle(
    target_path: str,
    sign_identity: str,
    user: str = "",
) -> Tuple[Optional[str], str]:
    """Sign .app bundle (or binary) on macOS offline (never --timestamp).

    When Hardened Runtime (`--options runtime`) is enabled for a real signing
    identity, embeds the `com.apple.security.device.camera` entitlement so macOS
    TCC / AVFoundation allows live USB camera capture.
    """
    if host_os() != "Darwin":
        return None, ""
    if not shutil.which("codesign"):
        return None, "codesign unavailable"

    eff_identity = sign_identity
    kc_path = ""
    if eff_identity == "auto":
        eff_user = user or resolve_vision_user({})
        err, resolved_id, kc_path = ensure_local_signing_identity(
            eff_user,
            identity_name=DEFAULT_SIGN_IDENTITY_NAME,
        )
        if err:
            return err, resolved_id
        eff_identity = resolved_id
    elif eff_identity and eff_identity != "-":
        eff_user = user or ""
        if eff_user:
            kc_cand, pw_cand = _signing_keychain_paths(eff_user)
            if os.path.isfile(kc_cand) and os.path.isfile(pw_cand):
                if eff_identity != DEFAULT_SIGN_IDENTITY_NAME and _identity_exists_in_keychain(eff_identity, ""):
                    # Custom identity (e.g. Developer ID) lives in default user keychain;
                    # do NOT restrict codesign to frc-vision-signing.keychain-db.
                    kc_path = ""
                else:
                    unlock_err, unlocked_kc = _unlock_signing_keychain(eff_user)
                    if unlock_err:
                        return unlock_err, eff_identity
                    if unlocked_kc and _identity_exists_in_keychain(eff_identity, unlocked_kc):
                        kc_path = unlocked_kc
                    else:
                        kc_path = ""

    ent_path = ""
    try:
        if eff_identity and eff_identity != "-":
            fd, ent_path = tempfile.mkstemp(prefix="vision-ent-", suffix=".plist")
            with os.fdopen(fd, "wb") as ef:
                plistlib.dump({"com.apple.security.device.camera": True}, ef, fmt=plistlib.FMT_XML)
            argv = [
                "codesign", "--force", "--deep", "--options", "runtime",
                "--entitlements", ent_path,
            ]
            if kc_path:
                argv.extend(["--keychain", kc_path])
            argv.extend(["--sign", eff_identity, target_path])
            used = eff_identity
        else:
            argv = [
                "codesign", "--force", "--deep",
                "--identifier", BUNDLE_IDENTIFIER,
                "--sign", "-", target_path,
            ]
            used = f"ad-hoc ({BUNDLE_IDENTIFIER})"
        p = run_cmd(argv, timeout=CODESIGN_CMD_TIMEOUT_S)
        if p.returncode != 0:
            return f"codesign failed ({used}): {(p.stderr or p.stdout).strip()}", used
        v = run_cmd(
            ["codesign", "--verify", "--deep", "--strict", "--verbose=1", target_path],
            timeout=CODESIGN_CMD_TIMEOUT_S,
        )
        if v.returncode != 0:
            return f"codesign verify failed: {(v.stderr or v.stdout).strip()}", used
        return None, used
    finally:
        if ent_path:
            try:
                os.unlink(ent_path)
            except OSError:
                pass


def _codesign_macos_binary(binary_path: str, sign_identity: str) -> Tuple[Optional[str], str]:
    """Backwards-compatible wrapper around _codesign_macos_bundle."""
    return _codesign_macos_bundle(binary_path, sign_identity)


def _bundle_macos_payload_dir(bundle_dir: str) -> str:
    """Return the archived macOS app payload directory for a bundle (new or legacy)."""
    new_payload = os.path.join(bundle_dir, BUNDLE_APP_PAYLOAD_DIR)
    if os.path.isdir(new_payload) and not os.path.islink(new_payload):
        return new_payload
    legacy_app = os.path.join(bundle_dir, CANONICAL_APP_BUNDLE_NAME)
    if os.path.isdir(legacy_app) and not os.path.islink(legacy_app):
        return legacy_app
    return ""


def _swap_canonical_macos_app(prefix: str, staging_app: str) -> str:
    """Atomically swap staging_app into the real directory <prefix>/FRCVisionServer.app.

    Handles both an existing real directory and a legacy symlink, keeping a
    temporary .old.<hex> backup until the swap completes and restoring it on
    error. On macOS APFS/BSD, renaming a read-only directory requires u+w on the
    directory itself, so write permission is granted only across the rename and
    restored immediately afterward. Returns the backup path (or "" if no
    previous entry existed).
    """
    canonical_app = os.path.join(prefix, CANONICAL_APP_BUNDLE_NAME)
    backup_app = ""
    moved_old = False
    old_is_real_dir = False
    orig_old_mode = 0
    staging_orig_mode = stat.S_IMODE(os.lstat(staging_app).st_mode)
    try:
        if os.path.lexists(canonical_app):
            st_old = os.lstat(canonical_app)
            old_is_real_dir = (not stat.S_ISLNK(st_old.st_mode)) and stat.S_ISDIR(st_old.st_mode)
            orig_old_mode = stat.S_IMODE(st_old.st_mode)
            if old_is_real_dir and not (orig_old_mode & stat.S_IWUSR):
                os.chmod(canonical_app, orig_old_mode | stat.S_IWUSR)
            backup_app = os.path.join(
                prefix,
                f".{CANONICAL_APP_BUNDLE_NAME}.old.{secrets.token_hex(TMP_SUFFIX_BYTES)}",
            )
            os.rename(canonical_app, backup_app)
            moved_old = True
        if not (staging_orig_mode & stat.S_IWUSR):
            os.chmod(staging_app, staging_orig_mode | stat.S_IWUSR)
        os.rename(staging_app, canonical_app)
        if not (staging_orig_mode & stat.S_IWUSR):
            os.chmod(canonical_app, staging_orig_mode)
        return backup_app
    except Exception:
        if moved_old and backup_app and os.path.lexists(backup_app):
            try:
                if os.path.lexists(canonical_app):
                    _rmtree_readonly(canonical_app)
                os.rename(backup_app, canonical_app)
                if old_is_real_dir:
                    os.chmod(canonical_app, orig_old_mode)
            except OSError as restore_exc:
                log(f"warning: failed to restore {canonical_app} after swap error: {restore_exc}")
        elif old_is_real_dir and os.path.lexists(canonical_app):
            try:
                os.chmod(canonical_app, orig_old_mode)
            except OSError:
                pass
        if os.path.lexists(staging_app) and not (staging_orig_mode & stat.S_IWUSR):
            try:
                os.chmod(staging_app, staging_orig_mode)
            except OSError:
                pass
        raise


def _migrate_legacy_bundle_apps(prefix: str) -> int:
    """Rename legacy <prefix>/bundles/*/FRCVisionServer.app dirs to app_payload/.

    Eliminates duplicate .app bundles under <prefix>/bundles/ so macOS
    LaunchServices and nehelper see exactly one canonical FRCVisionServer.app.
    Also rewrites any legacy run.sh references to "$DIR/FRCVisionServer.app/..."
    so rolling back to a migrated bundle executes the canonical app cleanly.
    """
    bundles_dir = os.path.join(prefix, "bundles")
    if not os.path.isdir(bundles_dir):
        return 0
    migrated = 0
    legacy_ref = f'"$DIR/{CANONICAL_APP_BUNDLE_NAME}/'
    canonical_ref = f'"{prefix}/{CANONICAL_APP_BUNDLE_NAME}/'
    for name in sorted(os.listdir(bundles_dir)):
        bdir = os.path.join(bundles_dir, name)
        try:
            st_b = os.lstat(bdir)
        except OSError:
            continue
        if stat.S_ISLNK(st_b.st_mode) or not stat.S_ISDIR(st_b.st_mode):
            continue
        old_app = os.path.join(bdir, CANONICAL_APP_BUNDLE_NAME)
        if not os.path.lexists(old_app):
            continue
        try:
            st_old = os.lstat(old_app)
        except OSError:
            continue
        if stat.S_ISLNK(st_old.st_mode) or not stat.S_ISDIR(st_old.st_mode):
            continue
        new_payload = os.path.join(bdir, BUNDLE_APP_PAYLOAD_DIR)
        orig_bdir_mode = stat.S_IMODE(st_b.st_mode)
        orig_old_mode = stat.S_IMODE(st_old.st_mode)
        try:
            os.chmod(bdir, orig_bdir_mode | MODE_DIR_PRIVATE)
            try:
                if not os.path.lexists(new_payload):
                    if not (orig_old_mode & stat.S_IWUSR):
                        os.chmod(old_app, orig_old_mode | stat.S_IWUSR)
                    try:
                        os.rename(old_app, new_payload)
                    except Exception:
                        if os.path.lexists(old_app):
                            os.chmod(old_app, orig_old_mode)
                        raise
                    if not (orig_old_mode & stat.S_IWUSR):
                        os.chmod(new_payload, orig_old_mode)
                else:
                    _rmtree_readonly(old_app)
                run_sh = os.path.join(bdir, "run.sh")
                if os.path.isfile(run_sh) and not os.path.islink(run_sh):
                    with open(run_sh, "r", encoding="utf-8") as rf:
                        old_run = rf.read()
                    if legacy_ref in old_run:
                        orig_run_mode = stat.S_IMODE(os.lstat(run_sh).st_mode)
                        os.chmod(run_sh, orig_run_mode | stat.S_IWUSR)
                        try:
                            with open(run_sh, "w", encoding="utf-8") as wf:
                                wf.write(old_run.replace(legacy_ref, canonical_ref))
                        finally:
                            os.chmod(run_sh, orig_run_mode)
                migrated += 1
            finally:
                os.chmod(bdir, orig_bdir_mode)
        except OSError as exc:
            log(f"warning: failed to migrate legacy {old_app} to {BUNDLE_APP_PAYLOAD_DIR}: {exc}")
    return migrated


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
        if os.path.lexists(d):
            st_d = os.lstat(d)
            if stat.S_ISLNK(st_d.st_mode) or not stat.S_ISDIR(st_d.st_mode):
                return {"ok": False, "error": f"refusing symlink or non-directory storage path {d}"}
        else:
            os.makedirs(d, mode=MODE_DIR_PUBLIC, exist_ok=True)

    rev_short = re.sub(r"[^a-zA-Z0-9]", "", git_revision)[:GIT_SHORT_REV_LEN] or "nogit"
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    bundle_id = f"{stamp}-{rev_short}"
    bundle_dir = os.path.join(prefix, "bundles", bundle_id)
    if os.path.exists(bundle_dir):
        bundle_id = f"{stamp}-{rev_short}-{secrets.token_hex(BUNDLE_COLLISION_SUFFIX_BYTES)}"
        bundle_dir = os.path.join(prefix, "bundles", bundle_id)

    is_darwin = (host_os() == "Darwin")
    cur_link = os.path.join(prefix, "current")
    prev_link = os.path.join(prefix, "previous")
    old_target = ""
    old_prev_target = ""
    swapped_prev = False
    swapped_current = False
    staging_app = ""
    backup_app = ""
    try:
        if is_darwin:
            staging_app = os.path.join(
                prefix,
                f".{CANONICAL_APP_BUNDLE_NAME}.staging.{secrets.token_hex(TMP_SUFFIX_BYTES)}",
            )
            contents_dir = os.path.join(staging_app, "Contents")
            macos_dir = os.path.join(contents_dir, "MacOS")
            res_dir = os.path.join(contents_dir, "Resources")
            layouts_dst = os.path.join(res_dir, "layouts")
            web_dst = os.path.join(res_dir, "web", "dist")
            os.makedirs(bundle_dir, mode=MODE_DIR_PUBLIC)
            os.makedirs(macos_dir, mode=MODE_DIR_PUBLIC)
            os.makedirs(layouts_dst, mode=MODE_DIR_PUBLIC)
            os.makedirs(os.path.dirname(web_dst), mode=MODE_DIR_PUBLIC)

            bin_dst = os.path.join(macos_dir, "vision_server")
            _copy_file(binary_src, bin_dst)
            os.chmod(bin_dst, MODE_DIR_PUBLIC)

            shutil.copytree(web_dist_src, web_dst, copy_function=_copy_file)
            for entry in sorted(os.listdir(layouts_src_dir)):
                if entry.endswith(".json"):
                    src = os.path.join(layouts_src_dir, entry)
                    if os.path.isfile(src):
                        _copy_file(src, os.path.join(layouts_dst, entry))

            info_plist_path = os.path.join(contents_dir, "Info.plist")
            with open(info_plist_path, "wb") as pf:
                plistlib.dump(_build_bundle_info_plist(bundle_id), pf, fmt=plistlib.FMT_XML, sort_keys=True)
            os.chmod(info_plist_path, MODE_FILE_PUBLIC)

            sign_err, sign_used = _codesign_macos_bundle(staging_app, sign_identity, user=user)
            if sign_err:
                raise RuntimeError(sign_err)
        else:
            os.makedirs(os.path.join(bundle_dir, "layouts"), mode=MODE_DIR_PUBLIC)
            bin_dst = os.path.join(bundle_dir, "vision_server")
            _copy_file(binary_src, bin_dst)
            os.chmod(bin_dst, MODE_DIR_PUBLIC)
            sign_used = ""

            web_dst = os.path.join(bundle_dir, "web", "dist")
            shutil.copytree(web_dist_src, web_dst, copy_function=_copy_file)

            for entry in sorted(os.listdir(layouts_src_dir)):
                if entry.endswith(".json"):
                    src = os.path.join(layouts_src_dir, entry)
                    if os.path.isfile(src):
                        _copy_file(src, os.path.join(bundle_dir, "layouts", entry))

        bin_sha = sha256_file(bin_dst)
        web_sha = sha256_tree(web_dst)
        unlock_token_path = _ensure_unlock_token(user)

        run_sh_path = os.path.join(bundle_dir, "run.sh")
        with open(run_sh_path, "w", encoding="utf-8") as f:
            f.write(_render_run_sh(
                prefix,
                port,
                layout_name,
                nt_team,
                nt_host,
                nt_port,
                bundle_id=bundle_id,
                is_macos=is_darwin,
                unlock_token_file=unlock_token_path,
            ))
        os.chmod(run_sh_path, MODE_DIR_PUBLIC)

        # Warm-up & self-check: run --help before swapping so macOS pays its
        # first-exec charge outside LaunchAgent startup and proves binary runs.
        probe = run_cmd([bin_dst, "--help"], timeout=BINARY_SELF_CHECK_TIMEOUT_S)
        if probe.returncode != 0:
            raise RuntimeError(
                f"installed binary self-check (--help) failed (exit {probe.returncode}): "
                f"{(probe.stderr or probe.stdout).strip()}"
            )

        if is_darwin:
            # Archive the signed payload under a non-.app directory name so
            # LaunchServices/nehelper never sees duplicate .app bundles while
            # keeping immutable versioned snapshots for atomic rollback.
            payload_dst = os.path.join(bundle_dir, BUNDLE_APP_PAYLOAD_DIR)
            shutil.copytree(staging_app, payload_dst, symlinks=True, copy_function=_copy_file)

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
        if is_darwin:
            manifest["app_bundle"] = CANONICAL_APP_BUNDLE_NAME
            manifest["app_payload"] = BUNDLE_APP_PAYLOAD_DIR
        with open(os.path.join(bundle_dir, "bundle_manifest.json"), "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2, sort_keys=True)
            f.write("\n")

        _make_readonly_tree(bundle_dir)
        if is_darwin:
            _make_readonly_tree(staging_app)
        run_cmd(["sync"], timeout=SYNC_CMD_TIMEOUT_S)

        # Atomic previous/current swap and canonical <prefix>/FRCVisionServer.app swap.
        if os.path.lexists(prev_link):
            old_prev_target = os.readlink(prev_link) if os.path.islink(prev_link) else os.path.realpath(prev_link)
        if os.path.lexists(cur_link):
            old_target = os.readlink(cur_link) if os.path.islink(cur_link) else os.path.realpath(cur_link)
            if old_target and os.path.exists(os.path.join(prefix, old_target) if not os.path.isabs(old_target) else old_target):
                _atomic_symlink(old_target, prev_link)
                swapped_prev = True
        _atomic_symlink(os.path.join("bundles", bundle_id), cur_link)
        swapped_current = True
        if is_darwin:
            backup_app = _swap_canonical_macos_app(prefix, staging_app)
            staging_app = ""
            _migrate_legacy_bundle_apps(prefix)
            if backup_app:
                old_backup = backup_app
                backup_app = ""
                try:
                    _rmtree_readonly(old_backup)
                except OSError as rm_exc:
                    log(f"warning: failed to remove previous app backup {old_backup}: {rm_exc}")

        return {
            "ok": True,
            "bundle_id": bundle_id,
            "bundle_path": bundle_dir,
            "manifest": manifest,
            "previous": old_target,
            "sign_used": sign_used,
        }
    except Exception as exc:
        if is_darwin and backup_app and os.path.lexists(backup_app):
            canonical_app = os.path.join(prefix, CANONICAL_APP_BUNDLE_NAME)
            try:
                if os.path.lexists(canonical_app):
                    _rmtree_readonly(canonical_app)
                os.rename(backup_app, canonical_app)
            except OSError as restore_exc:
                log(f"warning: failed to restore {canonical_app} from {backup_app} after install error: {restore_exc}")
        if swapped_current:
            try:
                if old_target:
                    _atomic_symlink(old_target, cur_link)
                elif os.path.islink(cur_link):
                    os.unlink(cur_link)
            except OSError as restore_exc:
                log(f"warning: failed to restore {cur_link} after install error: {restore_exc}")
        if swapped_prev:
            try:
                if old_prev_target:
                    _atomic_symlink(old_prev_target, prev_link)
                elif os.path.islink(prev_link):
                    os.unlink(prev_link)
            except OSError as restore_exc:
                log(f"warning: failed to restore {prev_link} after install error: {restore_exc}")
        if staging_app:
            try:
                _rmtree_readonly(staging_app)
            except OSError:
                pass
        _rmtree_readonly(bundle_dir)
        return {"ok": False, "error": str(exc)}


def _resolve_stage_dir(raw_stage_rel: str) -> str:
    """Validate and resolve a push-mode ephemeral stage directory strictly under ~/.cache/frc-vision-remote-build/."""
    if not isinstance(raw_stage_rel, str) or not STAGE_REL_RE.match(raw_stage_rel):
        raise ValueError(
            f"invalid stage_rel {raw_stage_rel!r}: must match "
            ".cache/frc-vision-remote-build/stage_<hex>"
        )
    home = os.path.realpath(os.path.expanduser("~"))
    cur = home
    for part in raw_stage_rel.split("/"):
        cur = os.path.join(cur, part)
        if os.path.islink(cur):
            raise ValueError(f"refusing symlink component in stage_rel: {cur}")
    stage_abs = os.path.abspath(cur)
    if os.path.commonpath([home, stage_abs]) != home or stage_abs == home:
        raise ValueError(f"stage_rel escapes home directory: {raw_stage_rel!r}")
    return stage_abs


def verb_install(req: Dict[str, Any]) -> Dict[str, Any]:
    """Install a staged push-mode bundle (binary + web/dist + layouts) into <prefix>."""
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    user = resolve_vision_user(req)
    stage_abs = _resolve_stage_dir(str(req.get("stage_rel") or ""))
    cleanup = True if req.get("cleanup_stage") is None else bool(req.get("cleanup_stage"))
    try:
        return _install_bundle_from_parts(
            prefix=prefix,
            user=user,
            port=validate_port(req.get("port") or DEFAULT_HTTP_PORT, "port"),
            binary_src=os.path.join(stage_abs, "vision_server"),
            web_dist_src=os.path.join(stage_abs, "web", "dist"),
            layouts_src_dir=os.path.join(stage_abs, "layouts"),
            layout_name=str(req.get("layout") or "2026-rebuilt-welded.json"),
            nt_team=req.get("nt_team"),
            nt_host=str(req.get("nt_host") or ""),
            nt_port=validate_port(req.get("nt_port") or DEFAULT_NT4_PORT, "nt_port"),
            sign_identity=str(req.get("sign_identity") or ""),
            git_revision=str(req.get("git_revision") or ""),
            git_dirty=bool(req.get("git_dirty")),
            gpu_apriltags_revision=str(req.get("gpu_apriltags_revision") or ""),
            force=bool(req.get("force")),
        )
    finally:
        if cleanup and not os.path.islink(stage_abs) and os.path.isdir(stage_abs):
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
    repo_cache = _resolve_home_rel(".cache/frc-vision-bazel-repo", "repo_cache")
    os.makedirs(disk_cache, exist_ok=True)
    os.makedirs(repo_cache, exist_ok=True)
    max_gb = int(req.get("disk_cache_max_gb") or DEFAULT_DISK_CACHE_MAX_GB)
    if max_gb < MIN_DISK_CACHE_MAX_GB or max_gb > MAX_DISK_CACHE_MAX_GB:
        raise ValueError(f"invalid disk_cache_max_gb {max_gb}")

    env = _with_brew_path()
    bazel_bin = _find_bazel_bin(env["PATH"])
    if not bazel_bin:
        return {"ok": False, "error": "bazel/bazelisk not found on PATH; run ./vision provision first"}

    base_flags = [
        f"--disk_cache={disk_cache}",
        f"--repository_cache={repo_cache}",
        f"--experimental_disk_cache_gc_max_size={max_gb}G",
        "-c", "opt",
    ]
    nofetch = bool(req.get("nofetch"))
    build_argv = [bazel_bin, "build"] + (["--nofetch"] if nofetch else []) + base_flags + ["//server:vision_server"]

    log("building //server:vision_server (-c opt" + (", --nofetch" if nofetch else "") + ") on target host...")
    p = run_cmd(build_argv, timeout=None, env=env, cwd=repo_dir, capture=False)
    if p.returncode != 0:
        return {"ok": False, "error": f"bazel build //server:vision_server failed (exit {p.returncode})"}

    if req.get("verify_nofetch") and not nofetch:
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
        port=validate_port(req.get("port") or DEFAULT_HTTP_PORT, "port"),
        binary_src=bin_path,
        web_dist_src=web_dist,
        layouts_src_dir=layouts_dir,
        layout_name=str(req.get("layout") or "2026-rebuilt-welded.json"),
        nt_team=req.get("nt_team"),
        nt_host=str(req.get("nt_host") or ""),
        nt_port=validate_port(req.get("nt_port") or DEFAULT_NT4_PORT, "nt_port"),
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
    port = validate_port(req.get("port") or DEFAULT_HTTP_PORT, "port")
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
    cur_abs = os.path.realpath(cur_link)
    prev_abs = os.path.realpath(prev_link)
    if not os.path.isdir(prev_abs):
        return {"ok": False, "error": f"previous bundle directory missing: {prev_abs}"}
    if cur_abs == prev_abs:
        return {
            "ok": False,
            "error": f"cannot rollback: current and previous point to the same bundle ({prev_abs})",
        }

    is_darwin = (host_os() == "Darwin")
    prev_payload_dir = _bundle_macos_payload_dir(prev_abs) if is_darwin else ""
    prev_flat_bin = os.path.join(prev_abs, "vision_server")
    if is_darwin and prev_payload_dir:
        prev_bin = os.path.join(prev_payload_dir, "Contents", "MacOS", "vision_server")
    else:
        prev_bin = prev_flat_bin
    try:
        check_binary_arch(prev_bin, host_os(), host_arch())
    except RuntimeError as exc:
        return {"ok": False, "error": f"previous bundle binary invalid: {exc}"}
    probe = run_cmd([prev_bin, "--help"], timeout=BINARY_SELF_CHECK_TIMEOUT_S)
    if probe.returncode != 0:
        return {"ok": False, "error": f"previous bundle binary self-check failed (exit {probe.returncode})"}

    staging_app = ""
    swapped_links = False
    try:
        if is_darwin and prev_payload_dir:
            staging_app = os.path.join(
                prefix,
                f".{CANONICAL_APP_BUNDLE_NAME}.staging.{secrets.token_hex(TMP_SUFFIX_BYTES)}",
            )
            shutil.copytree(prev_payload_dir, staging_app, symlinks=True, copy_function=_copy_file)
            _make_readonly_tree(staging_app)

        _atomic_symlink(prev_raw, cur_link)
        _atomic_symlink(cur_raw, prev_link)
        swapped_links = True

        if is_darwin:
            canonical_app = os.path.join(prefix, CANONICAL_APP_BUNDLE_NAME)
            if staging_app:
                backup_app = _swap_canonical_macos_app(prefix, staging_app)
                staging_app = ""
                if backup_app:
                    try:
                        _rmtree_readonly(backup_app)
                    except OSError as rm_exc:
                        log(f"warning: failed to remove previous app backup {backup_app}: {rm_exc}")
            elif os.path.islink(canonical_app):
                try:
                    os.unlink(canonical_app)
                except OSError:
                    pass
    except Exception as exc:
        if swapped_links:
            try:
                _atomic_symlink(cur_raw, cur_link)
                _atomic_symlink(prev_raw, prev_link)
            except OSError as restore_exc:
                log(f"warning: failed to restore links after rollback error: {restore_exc}")
        if staging_app:
            try:
                _rmtree_readonly(staging_app)
            except OSError:
                pass
        return {"ok": False, "error": f"rollback failed: {exc}"}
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


def _build_macos_launch_agent_plist(prefix: str) -> Dict[str, Any]:
    return {
        "Label": LABEL_MACOS,
        "AssociatedBundleIdentifiers": [BUNDLE_IDENTIFIER],
        "LimitLoadToSessionType": "Aqua",
        "ProcessType": "Interactive",
        "ProgramArguments": [f"{prefix}/current/run.sh"],
        "WorkingDirectory": prefix,
        "RunAtLoad": True,
        "KeepAlive": True,
        "ThrottleInterval": LAUNCHD_THROTTLE_INTERVAL_S,
        "StandardOutPath": f"{prefix}/logs/vision_server.out.log",
        "StandardErrorPath": f"{prefix}/logs/vision_server.err.log",
        "EnvironmentVariables": {
            "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin",
        },
    }


def _macos_launch_agent_needs_update(plist_path: str, prefix: str) -> bool:
    """Return True if the LaunchAgent plist is missing, unreadable, or stale."""
    if not os.path.lexists(plist_path) or os.path.islink(plist_path) or not os.path.isfile(plist_path):
        return True
    try:
        fd = os.open(plist_path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(fd, "rb") as f:
            existing = plistlib.load(f)
    except (OSError, plistlib.InvalidFileException, ValueError, TypeError):
        return True
    return existing != _build_macos_launch_agent_plist(prefix)


def _macos_launch_agent_needs_update_for_user(user: str, prefix: str) -> bool:
    if _need_privilege_drop(user):
        res = _run_as_dropped_user_op(user, "check-launch-agent", {"user": user, "prefix": prefix})
        return bool(res.get("needs_update", True))
    return _macos_launch_agent_needs_update(_macos_plist_path(user), prefix)


def _write_macos_launch_agent_local(user: str, prefix: str) -> str:
    plist_path = _macos_plist_path(user)
    plist_dir = os.path.dirname(plist_path)
    plist_name = os.path.basename(plist_path)
    _makedirs_owned_under_home_local(
        plist_dir,
        user_home_dir(user),
        leaf_mode=MODE_DIR_PUBLIC,
        ancestor_mode=MODE_DIR_PUBLIC,
    )
    plist_data = _build_macos_launch_agent_plist(prefix)
    dir_fd = _open_dir_nofollow(plist_dir)
    try:
        st = _stat_in_dir_nofollow(dir_fd, plist_name)
        if st is not None and (stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode)):
            raise RuntimeError(f"refusing non-regular LaunchAgent plist {plist_path}")
        tmp_name = f".{plist_name}.tmp.{secrets.token_hex(PLIST_TMP_SUFFIX_BYTES)}"
        cflags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        fd = os.open(tmp_name, cflags, MODE_FILE_PUBLIC, dir_fd=dir_fd)
        try:
            os.fchmod(fd, MODE_FILE_PUBLIC)
            with os.fdopen(fd, "wb") as f:
                plistlib.dump(plist_data, f, fmt=plistlib.FMT_XML, sort_keys=True)
                f.flush()
                os.fsync(f.fileno())
            os.rename(tmp_name, plist_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
        except Exception:
            try:
                os.unlink(tmp_name, dir_fd=dir_fd)
            except OSError:
                pass
            raise
    finally:
        os.close(dir_fd)
    return plist_path


def _write_macos_launch_agent(user: str, prefix: str) -> str:
    if _need_privilege_drop(user):
        res = _run_as_dropped_user_op(user, "write-launch-agent", {"user": user, "prefix": prefix})
        return str(res.get("plist_path") or _macos_plist_path(user))
    return _write_macos_launch_agent_local(user, prefix)


def _linux_systemd_unit_path() -> str:
    return os.environ.get("VISION_SYSTEMD_UNIT_PATH", f"/etc/systemd/system/{SYSTEMD_UNIT}")


def _write_linux_systemd_unit(user: str, prefix: str) -> str:
    unit_path = _linux_systemd_unit_path()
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
        f"RestartSec={SYSTEMD_RESTART_SEC_S}\n"
        f"StandardOutput=append:{prefix}/logs/vision_server.out.log\n"
        f"StandardError=append:{prefix}/logs/vision_server.err.log\n\n"
        "[Install]\n"
        "WantedBy=multi-user.target\n"
    )
    unit_dir = os.path.dirname(unit_path)
    os.makedirs(unit_dir, mode=MODE_DIR_PUBLIC, exist_ok=True)
    if os.path.islink(unit_path):
        raise ValueError(f"refusing symlink systemd unit path {unit_path}")
    fd, tmp_path = tempfile.mkstemp(
        prefix=f".{os.path.basename(unit_path)}.tmp.",
        dir=unit_dir,
    )
    try:
        os.fchmod(fd, MODE_FILE_PUBLIC)
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            fd = -1
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp_path, unit_path)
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
    return unit_path


def verb_gate_and_restart(req: Dict[str, Any]) -> Dict[str, Any]:
    """Re-check safety gate, optionally write boot plist/unit, and restart vision_server."""
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    user = resolve_vision_user(req)
    port = validate_port(req.get("port") or DEFAULT_HTTP_PORT, "port")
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
    _ensure_unlock_token(user)
    try:
        rotated_logs = _rotate_oversized_logs(prefix)
        if rotated_logs:
            log(f"rotated oversized log file(s) before restart: {', '.join(rotated_logs)}")
    except OSError as exc:
        log(f"warning: log rotation check failed: {exc}")
    sysname = host_os()

    if sysname == "Darwin":
        plist_path = _macos_plist_path(user)
        plist_written = False
        if enable_boot or _macos_launch_agent_needs_update_for_user(user, prefix):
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
        talos_plist = os.path.join(os.path.dirname(plist_path), f"{TALOS_AGENT_LABEL_MACOS}.plist")
        if os.path.exists(talos_plist):
            talos_target = f"gui/{uid}/{TALOS_AGENT_LABEL_MACOS}"
            run_cmd(["launchctl", "disable", talos_target], timeout=LAUNCHCTL_MUTATE_TIMEOUT_S)
            if run_cmd(["launchctl", "print", talos_target], timeout=LAUNCHCTL_PRINT_TIMEOUT_S).returncode == 0:
                run_cmd(["launchctl", "bootout", talos_target], timeout=LAUNCHCTL_MUTATE_TIMEOUT_S)
                talos_deadline = time.monotonic() + LAUNCHCTL_UNLOAD_TIMEOUT_S
                while time.monotonic() < talos_deadline:
                    if (
                        run_cmd(
                            ["launchctl", "print", talos_target],
                            timeout=LAUNCHCTL_UNLOAD_PROBE_TIMEOUT_S,
                        ).returncode != 0
                    ):
                        break
                    time.sleep(LAUNCHCTL_UNLOAD_POLL_INTERVAL_S)
                else:
                    return {
                        "ok": False,
                        "error": f"conflicting LaunchAgent {talos_target} did not finish unloading after launchctl bootout",
                    }
                time.sleep(LAUNCHCTL_TEARDOWN_GRACE_S)
            run_cmd(["launchctl", "enable", svc_target], timeout=LAUNCHCTL_MUTATE_TIMEOUT_S)
        already_loaded = (
            run_cmd(["launchctl", "print", svc_target], timeout=LAUNCHCTL_PRINT_TIMEOUT_S).returncode == 0
        )

        # If the job is already loaded and the plist did not change, kickstart -k
        # atomically stops the old process and starts the new current/run.sh without
        # a bootout/bootstrap race.
        if already_loaded and not plist_written:
            p_kick = run_cmd(
                ["launchctl", "kickstart", "-k", svc_target],
                timeout=LAUNCHCTL_MUTATE_TIMEOUT_S,
            )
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
            run_cmd(["launchctl", "bootout", svc_target], timeout=LAUNCHCTL_MUTATE_TIMEOUT_S)
            unload_deadline = time.monotonic() + LAUNCHCTL_UNLOAD_TIMEOUT_S
            while time.monotonic() < unload_deadline:
                if (
                    run_cmd(
                        ["launchctl", "print", svc_target],
                        timeout=LAUNCHCTL_UNLOAD_PROBE_TIMEOUT_S,
                    ).returncode != 0
                ):
                    break
                time.sleep(LAUNCHCTL_UNLOAD_POLL_INTERVAL_S)
            # Brief grace for TCP socket & USB camera teardown before RunAtLoad spawn.
            time.sleep(LAUNCHCTL_TEARDOWN_GRACE_S)

        p_boot = run_cmd(
            ["launchctl", "bootstrap", f"gui/{uid}", plist_path],
            timeout=LAUNCHCTL_MUTATE_TIMEOUT_S,
        )
        if p_boot.returncode != 0:
            return {
                "ok": False,
                "error": f"launchctl bootstrap failed: {(p_boot.stderr or p_boot.stdout).strip()}",
            }
        # RunAtLoad=True launches immediately on bootstrap; only kickstart (no -k)
        # if launchd did not spawn a process yet.
        post = run_cmd(["launchctl", "print", svc_target], timeout=LAUNCHCTL_PRINT_TIMEOUT_S)
        if post.returncode == 0 and parse_launchctl_pid(post.stdout) is None and "state = running" not in post.stdout:
            p_kick = run_cmd(
                ["launchctl", "kickstart", svc_target],
                timeout=LAUNCHCTL_MUTATE_TIMEOUT_S,
            )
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
        unit_path = _linux_systemd_unit_path()
        if enable_boot or not os.path.isfile(unit_path):
            _write_linux_systemd_unit(user, prefix)
            p_dr = run_cmd(["systemctl", "daemon-reload"], timeout=SYSTEMCTL_CMD_TIMEOUT_S)
            if p_dr.returncode != 0:
                return {
                    "ok": False,
                    "error": f"systemctl daemon-reload failed: {(p_dr.stderr or p_dr.stdout).strip()}",
                }
            if enable_boot:
                p_en = run_cmd(["systemctl", "enable", SYSTEMD_UNIT], timeout=SYSTEMCTL_CMD_TIMEOUT_S)
                if p_en.returncode != 0:
                    return {
                        "ok": False,
                        "error": f"systemctl enable failed: {(p_en.stderr or p_en.stdout).strip()}",
                    }
        p_re = run_cmd(["systemctl", "restart", SYSTEMD_UNIT], timeout=SYSTEMCTL_CMD_TIMEOUT_S)
        if p_re.returncode != 0:
            return {
                "ok": False,
                "error": f"systemctl restart failed: {(p_re.stderr or p_re.stdout).strip()}",
            }
        return {"ok": True, "manager": "systemd", "pre_pid": pre_pid}

    return {"ok": False, "error": f"unsupported OS for service restart: {sysname}"}


def _expected_nt_address(
    nt_host: str = "",
    nt_team: Optional[int] = None,
    nt_port: int = DEFAULT_NT4_PORT,
) -> str:
    if nt_host:
        return f"{nt_host}:{nt_port}"
    if nt_team is not None and not isinstance(nt_team, bool):
        t = int(nt_team)
        if t > 0:
            return f"10.{t // FRC_TEAM_OCTET_DIVISOR}.{t % FRC_TEAM_OCTET_DIVISOR}.2:{nt_port}"
    return ""


def _check_functional_api_state(
    state: Dict[str, Any],
    expected_bundle_id: str,
    expected_binary_sha256: str,
    allow_no_camera: bool,
    expected_nt_address: str = "",
    allow_no_nt: bool = False,
) -> Optional[str]:
    """Validate live /api/state identity, active camera frames, and NT4 status."""
    reported_bundle = state.get("bundle_id")
    if expected_bundle_id:
        if not isinstance(reported_bundle, str) or not reported_bundle:
            return f"live /api/state missing bundle_id (expected {expected_bundle_id!r})"
        if reported_bundle != expected_bundle_id:
            return f"live /api/state bundle_id={reported_bundle!r} != expected {expected_bundle_id!r}"

    reported_sha = state.get("binary_sha256")
    if expected_binary_sha256:
        if not isinstance(reported_sha, str) or not reported_sha:
            return f"live /api/state missing binary_sha256 (expected {expected_binary_sha256!r})"
        if reported_sha != expected_binary_sha256:
            return f"live /api/state binary_sha256={reported_sha!r} != expected {expected_binary_sha256!r}"

    if not allow_no_camera:
        cams = state.get("cameras")
        if not isinstance(cams, list):
            return "live /api/state missing cameras list"
        enabled_cams = [
            c for c in cams
            if isinstance(c, dict)
            and c.get("enabled") is not False
            and str(c.get("status") or "") != "disabled"
        ]
        if not enabled_cams:
            return "live /api/state reports no active enabled cameras (pass --allow-no-camera to bypass)"
        for cam in enabled_cams:
            os_fault = str(cam.get("os_fault") or "")
            cam_status = str(cam.get("status") or "")
            cam_name = str(cam.get("name") or cam.get("stable_key") or cam.get("camera_id") or "camera")
            if os_fault in ("permission_denied", "open_failed", "device_in_use") or cam_status == "fault":
                msg = str(cam.get("fault_message") or "")
                return f"camera {cam_name!r} fault (status={cam_status}, os_fault={os_fault}" + (f": {msg}" if msg else "") + ")"
            if cam_status not in ("ok", "degraded"):
                return f"camera {cam_name!r} unhealthy (status={cam_status!r})"
            if cam.get("extrinsics_valid") is False:
                return f"camera {cam_name!r} invalid_extrinsics (extrinsics_valid=False, status={cam_status!r})"
            captured = int(cam.get("frames_captured") or 0)
            processed = int(cam.get("frames_processed") or 0)
            if captured <= 0 or processed <= 0:
                return (
                    f"camera {cam_name!r} has not captured/processed frames yet "
                    f"(frames_captured={captured}, frames_processed={processed})"
                )

    nt4 = state.get("nt4")
    if expected_nt_address and not allow_no_nt:
        if not isinstance(nt4, dict):
            return "live /api/state missing nt4 object"
        if nt4.get("enabled") is not True:
            return "live /api/state nt4 is disabled despite configured target"
        addr = str(nt4.get("resolved_address") or "").strip()
        if addr != expected_nt_address:
            return f"live /api/state nt4 resolved_address={addr!r} != expected {expected_nt_address!r}"
        if nt4.get("connected") is not True:
            return f"live /api/state nt4 not connected to {expected_nt_address} (connected={nt4.get('connected')!r})"
    elif "nt4" in state:
        if not isinstance(nt4, dict):
            return "live /api/state nt4 field is not an object"
        if nt4.get("enabled") is True:
            addr = str(nt4.get("resolved_address") or "").strip()
            if not addr:
                return "live /api/state nt4 enabled without resolved_address"
    return None


def _classify_verify_failure(err_msg: str) -> str:
    low = err_msg.lower()
    if "nt4 not connected" in low:
        return "nt_unreachable"
    if "os_fault=permission_denied" in low:
        return "camera_tcc_permission_denied"
    if "invalid_extrinsics" in low:
        return "invalid_extrinsics"
    if "camera " in low or "cameras" in low:
        return "camera_fault"
    if "old process pid=" in low:
        return "process_stale"
    if "bundle" in low or "binary_sha256" in low:
        return "bundle_mismatch"
    return "service_unhealthy"


def verb_verify_service(req: Dict[str, Any]) -> Dict[str, Any]:
    """Poll /api/state after restart and verify bundle identity, cameras, NT4, and auto-rollback."""
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    user = resolve_vision_user(req)
    port = validate_port(req.get("port") or DEFAULT_HTTP_PORT, "port")
    expected_bundle_id = str(req.get("expected_bundle_id") or "")
    pre_pid = req.get("pre_pid")
    timeout_s = float(req.get("timeout_s") or DEFAULT_VERIFY_SERVICE_TIMEOUT_S)
    allow_no_camera = bool(req.get("allow_no_camera"))
    allow_no_nt = bool(req.get("allow_no_nt"))
    auto_rollback = bool(req.get("auto_rollback"))

    _, manifest = read_current_bundle_manifest(prefix)
    expected_sha = str(req.get("expected_binary_sha256") or (manifest or {}).get("binary_sha256") or "")
    expected_nt_address = str(req.get("expected_nt_address") or "").strip()
    if not expected_nt_address:
        expected_nt_address = _expected_nt_address(
            nt_host=str(req.get("nt_host") or (manifest or {}).get("nt_host") or ""),
            nt_team=req.get("nt_team") if req.get("nt_team") is not None else (manifest or {}).get("nt_team"),
            nt_port=int(req.get("nt_port") or (manifest or {}).get("nt_port") or DEFAULT_NT4_PORT),
        )

    def _fail_with_optional_rollback(err_msg: str) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "ok": False,
            "error": err_msg,
            "failure_kind": _classify_verify_failure(err_msg),
            "manifest": manifest,
            "rolled_back": False,
        }
        if auto_rollback and os.path.lexists(os.path.join(prefix, "previous")):
            rb = verb_rollback({"prefix": prefix, "user": user, "port": port, "force": True})
            out["rollback"] = rb
            if rb.get("ok"):
                out["rolled_back"] = True
                if host_os() == "Darwin" or os.geteuid() == 0:
                    rb_restart = verb_gate_and_restart({
                        "prefix": prefix,
                        "user": user,
                        "port": port,
                        "enable_boot": False,
                        "force": True,
                    })
                    out["rollback_restart"] = rb_restart
                    if rb_restart.get("ok"):
                        rb_manifest = rb.get("manifest") or {}
                        out["rollback_verify"] = verb_verify_service({
                            "prefix": prefix,
                            "user": user,
                            "port": port,
                            "expected_bundle_id": str(rb_manifest.get("bundle_id") or ""),
                            "expected_binary_sha256": str(rb_manifest.get("binary_sha256") or ""),
                            "allow_no_camera": True,
                            "allow_no_nt": True,
                            "auto_rollback": False,
                            "pre_pid": rb_restart.get("pre_pid"),
                            "timeout_s": min(timeout_s, DEFAULT_ROLLBACK_VERIFY_TIMEOUT_S),
                        })
        return out

    if expected_bundle_id and (not manifest or manifest.get("bundle_id") != expected_bundle_id):
        return _fail_with_optional_rollback(
            f"current bundle mismatch: expected {expected_bundle_id!r}, got {(manifest or {}).get('bundle_id')!r}"
        )

    deadline = time.monotonic() + timeout_s
    last_err = "timed out waiting for vision_server /api/state"
    while time.monotonic() < deadline:
        rt = service_runtime_state(user)
        code, state, err = fetch_json(
            f"http://127.0.0.1:{port}/api/state",
            timeout=LOCAL_API_STATE_TIMEOUT_S,
        )
        if code == HTTP_OK_STATUS and isinstance(state, dict) and rt.get("running"):
            pid = rt.get("pid")
            uptime = (state.get("system_health") or {}).get("process_uptime_s")
            fresh_window_s = max(
                VERIFY_MIN_FRESH_UPTIME_WINDOW_S,
                timeout_s + VERIFY_FRESH_UPTIME_MARGIN_S,
            )
            uptime_fresh = isinstance(uptime, (int, float)) and uptime < fresh_window_s
            if pre_pid is not None:
                is_fresh = (pid is not None) and (pid != pre_pid)
            else:
                is_fresh = (pid is not None) and (uptime is None or uptime_fresh)
            if not is_fresh:
                last_err = f"old process pid={pid} still answering (pre_pid={pre_pid}, uptime={uptime}s)"
            else:
                func_err = _check_functional_api_state(
                    state,
                    expected_bundle_id=expected_bundle_id,
                    expected_binary_sha256=expected_sha,
                    allow_no_camera=allow_no_camera,
                    expected_nt_address=expected_nt_address,
                    allow_no_nt=allow_no_nt,
                )
                if func_err is None:
                    unverified_reasons: List[str] = []
                    if allow_no_camera:
                        cam_err = _check_functional_api_state(
                            state,
                            expected_bundle_id="",
                            expected_binary_sha256="",
                            allow_no_camera=False,
                            expected_nt_address="",
                            allow_no_nt=True,
                        )
                        if cam_err:
                            unverified_reasons.append(cam_err)
                    if allow_no_nt and expected_nt_address:
                        nt_err = _check_functional_api_state(
                            state,
                            expected_bundle_id="",
                            expected_binary_sha256="",
                            allow_no_camera=True,
                            expected_nt_address=expected_nt_address,
                            allow_no_nt=False,
                        )
                        if nt_err:
                            unverified_reasons.append(nt_err)
                    ver_status = "installed_unverified" if unverified_reasons else "verified"
                    return {
                        "ok": True,
                        "verification_status": ver_status,
                        "unverified_reasons": unverified_reasons,
                        "runtime": rt,
                        "manifest": manifest,
                        "live_state": state,
                    }
                last_err = func_err
        else:
            last_err = err or f"service running={rt.get('running')} HTTP={code}"
        time.sleep(VERIFY_SERVICE_POLL_INTERVAL_S)

    return _fail_with_optional_rollback(last_err)


# --- Logs & clean verbs ------------------------------------------------------

def _read_log_tail(
    path: str,
    max_lines: int,
    max_bytes: int = MAX_LOG_TAIL_BYTES,
) -> Tuple[str, bool, int]:
    """Read at most max_lines / max_bytes from the end of a regular log file without slurping."""
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise OSError(f"refusing symlink or non-regular log file {path}")
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        fst = os.fstat(fd)
        if not stat.S_ISREG(fst.st_mode):
            raise OSError(f"refusing non-regular log file {path}")
        file_size = fst.st_size
        if file_size <= 0:
            return "", False, 0
        with os.fdopen(fd, "rb") as f:
            fd = -1  # Ownership transferred to file object.
            pos = file_size
            bytes_read = 0
            chunks: List[bytes] = []
            newline_count = 0
            while pos > 0 and bytes_read < max_bytes and newline_count <= max_lines:
                step = min(LOG_TAIL_READ_CHUNK_BYTES, pos, max_bytes - bytes_read)
                pos -= step
                f.seek(pos)
                chunk = f.read(step)
                if not chunk:
                    break
                chunks.append(chunk)
                bytes_read += len(chunk)
                newline_count += chunk.count(b"\n")
    finally:
        if fd >= 0:
            os.close(fd)

    buf = b"".join(reversed(chunks))
    hit_byte_cap = pos > 0 and bytes_read >= max_bytes and newline_count <= max_lines
    if pos > 0:
        first_nl = buf.find(b"\n")
        if first_nl != -1:
            buf = buf[first_nl + 1:]
    text = buf.decode("utf-8", errors="replace")
    tail_lines = text.splitlines(keepends=True)[-max_lines:]
    return "".join(tail_lines), hit_byte_cap, file_size


def _rotate_log_file(
    path: str,
    max_bytes: int = MAX_LOG_FILE_BYTES,
    max_backups: int = MAX_ROTATED_LOG_BACKUPS,
    backup_max_bytes: int = MAX_LOG_BACKUP_BYTES,
    force: bool = False,
) -> bool:
    """Safely rotate an oversized regular log file via bounded copy + in-place ftruncate."""
    if not os.path.lexists(path):
        return False
    st = os.lstat(path)
    if stat.S_ISLNK(st.st_mode) or not stat.S_ISREG(st.st_mode):
        raise OSError(f"refusing symlink or non-regular log file {path}")
    file_size = st.st_size
    if not force and file_size < max_bytes:
        return False
    if file_size <= 0:
        return False

    logs_dir = os.path.dirname(os.path.abspath(path))
    base_name = os.path.basename(path)
    dir_fd = _open_dir_nofollow(logs_dir)
    try:
        # Shift older regular backups .N-1 -> .N, dropping backups beyond max_backups.
        if max_backups >= 1:
            oldest_name = f"{base_name}.{max_backups}"
            st_old = _stat_in_dir_nofollow(dir_fd, oldest_name)
            if st_old is not None:
                if stat.S_ISLNK(st_old.st_mode) or not stat.S_ISREG(st_old.st_mode):
                    raise OSError(f"refusing non-regular rotated log {oldest_name}")
                os.unlink(oldest_name, dir_fd=dir_fd)
            for idx in range(max_backups - 1, 0, -1):
                src_name = f"{base_name}.{idx}"
                dst_name = f"{base_name}.{idx + 1}"
                st_src = _stat_in_dir_nofollow(dir_fd, src_name)
                if st_src is None:
                    continue
                if stat.S_ISLNK(st_src.st_mode) or not stat.S_ISREG(st_src.st_mode):
                    raise OSError(f"refusing non-regular rotated log {src_name}")
                os.rename(src_name, dst_name, src_dir_fd=dir_fd, dst_dir_fd=dir_fd)

            # Write bounded trailing slice to temp file and atomically publish as .1.
            rfd = os.open(base_name, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
            try:
                rfst = os.fstat(rfd)
                if not stat.S_ISREG(rfst.st_mode):
                    raise OSError(f"refusing non-regular log file {path}")
                actual_size = rfst.st_size
                start_offset = max(0, actual_size - backup_max_bytes)
                tmp_name = f".{base_name}.rot.{secrets.token_hex(TMP_SUFFIX_BYTES)}"
                cflags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
                tfd = os.open(tmp_name, cflags, MODE_FILE_PUBLIC, dir_fd=dir_fd)
                try:
                    os.fchmod(tfd, MODE_FILE_PUBLIC)
                    with os.fdopen(rfd, "rb") as rf:
                        rfd = -1
                        with os.fdopen(tfd, "wb") as tf:
                            tfd = -1
                            if start_offset > 0:
                                marker = (
                                    f"[... truncated {start_offset} earlier bytes during log rotation ...]\n"
                                ).encode("utf-8")
                                tf.write(marker)
                                rf.seek(start_offset)
                            remaining = actual_size - start_offset
                            while remaining > 0:
                                chunk = rf.read(min(LOG_ROTATE_COPY_CHUNK_BYTES, remaining))
                                if not chunk:
                                    break
                                tf.write(chunk)
                                remaining -= len(chunk)
                            tf.flush()
                            os.fsync(tf.fileno())
                    os.rename(tmp_name, f"{base_name}.1", src_dir_fd=dir_fd, dst_dir_fd=dir_fd)
                except Exception:
                    if tfd >= 0:
                        os.close(tfd)
                    try:
                        os.unlink(tmp_name, dir_fd=dir_fd)
                    except OSError:
                        pass
                    raise
            finally:
                if rfd >= 0:
                    os.close(rfd)

        # Truncate active log file in-place so open O_APPEND launchd/systemd FDs remain valid.
        wfd = os.open(base_name, os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0), dir_fd=dir_fd)
        try:
            wfst = os.fstat(wfd)
            if not stat.S_ISREG(wfst.st_mode):
                raise OSError(f"refusing non-regular log file {path}")
            os.ftruncate(wfd, 0)
        finally:
            os.close(wfd)
    finally:
        os.close(dir_fd)
    return True


def _rotate_oversized_logs(
    prefix: str,
    max_bytes: int = MAX_LOG_FILE_BYTES,
    max_backups: int = MAX_ROTATED_LOG_BACKUPS,
    backup_max_bytes: int = MAX_LOG_BACKUP_BYTES,
    force: bool = False,
) -> List[str]:
    logs_dir = os.path.join(prefix, "logs")
    if not os.path.isdir(logs_dir) or os.path.islink(logs_dir):
        return []
    rotated: List[str] = []
    for name in LOG_STREAM_FILENAMES:
        p = os.path.join(logs_dir, name)
        if _rotate_log_file(
            p,
            max_bytes=max_bytes,
            max_backups=max_backups,
            backup_max_bytes=backup_max_bytes,
            force=force,
        ):
            rotated.append(name)
    return rotated


def _parse_bounded_int_req(
    raw: Any,
    label: str,
    *,
    default: int,
    min_val: int,
    max_val: Optional[int] = None,
) -> int:
    if raw is None:
        return default
    if isinstance(raw, bool):
        raise ValueError(f"invalid {label} {raw!r}: expected integer")
    try:
        val = int(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"invalid {label} {raw!r}: expected integer") from exc
    if isinstance(raw, float) and float(val) != raw:
        raise ValueError(f"invalid {label} {raw!r}: expected integer")
    if val < min_val or (max_val is not None and val > max_val):
        hi = f"..{max_val}" if max_val is not None else "+"
        raise ValueError(f"invalid {label} {val}: must be in {min_val}{hi}")
    return val


def verb_logs(req: Dict[str, Any]) -> Dict[str, Any]:
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    lines = _parse_bounded_int_req(
        req.get("lines"),
        "lines",
        default=DEFAULT_LOG_TAIL_LINES,
        min_val=MIN_LOG_TAIL_LINES,
        max_val=MAX_LOG_TAIL_LINES,
    )
    do_rotate = bool(req.get("rotate", False))
    logs_dir = os.path.join(prefix, "logs")
    rotated: List[str] = []
    if do_rotate:
        rotated = _rotate_oversized_logs(prefix, force=True)

    out: Dict[str, str] = {}
    sizes_bytes: Dict[str, int] = {}
    truncated_by_byte_cap: Dict[str, bool] = {}
    oversized_files: Dict[str, int] = {}
    for name in LOG_STREAM_FILENAMES:
        p = os.path.join(logs_dir, name)
        if os.path.lexists(p):
            try:
                tail_text, capped, size_bytes = _read_log_tail(p, lines, max_bytes=MAX_LOG_TAIL_BYTES)
                out[name] = tail_text
                sizes_bytes[name] = size_bytes
                truncated_by_byte_cap[name] = capped
                if size_bytes >= MAX_LOG_FILE_BYTES:
                    oversized_files[name] = size_bytes
            except OSError as exc:
                out[name] = f"<unreadable: {exc}>"
                sizes_bytes[name] = 0
                truncated_by_byte_cap[name] = False
        else:
            out[name] = ""
            sizes_bytes[name] = 0
            truncated_by_byte_cap[name] = False
    return {
        "ok": True,
        "logs_dir": logs_dir,
        "files": out,
        "sizes_bytes": sizes_bytes,
        "truncated_by_byte_cap": truncated_by_byte_cap,
        "oversized_files": oversized_files,
        "rotated": rotated,
    }


def verb_clean(req: Dict[str, Any]) -> Dict[str, Any]:
    """Prune old bundles (keeping current, previous, and newest --keep N).

    Preserves offline pit build/Bazel caches (~/.cache/frc-vision-remote-build,
    ~/.cache/frc-vision-bazel-disk, and ~/.cache/frc-vision-bazel-repo) by
    default (and when keep_cache or bundles_only is set) so offline --nofetch
    competition deploys keep working.
    Pass include_cache=True to explicitly remove offline build/Bazel caches.

    NEVER deletes <prefix>/config, <prefix>/logs, or <prefix>/recordings.
    """
    prefix = validate_prefix(req.get("prefix") or "/opt/frc-vision")
    keep = _parse_bounded_int_req(
        req.get("keep"),
        "keep",
        default=DEFAULT_CLEAN_KEEP_BUNDLES,
        min_val=MIN_CLEAN_KEEP_BUNDLES,
    )
    apply_del = bool(req.get("apply"))
    include_cache = bool(req.get("include_cache", False))
    keep_cache = bool(req.get("keep_cache", False))
    bundles_only = bool(req.get("bundles_only", False))
    if include_cache and (keep_cache or bundles_only):
        raise ValueError("cannot combine include_cache with keep_cache or bundles_only")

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

    offline_cache_paths = [
        _resolve_home_rel(".cache/frc-vision-remote-build", "remote_build"),
        _resolve_home_rel(".cache/frc-vision-bazel-disk", "bazel_disk"),
        _resolve_home_rel(".cache/frc-vision-bazel-repo", "bazel_repo"),
    ]
    cache_paths: List[str] = []
    preserved_caches: List[Dict[str, Any]] = []
    if include_cache:
        cache_paths.extend(offline_cache_paths)
    else:
        for cp in offline_cache_paths:
            if os.path.exists(cp):
                preserved_caches.append({"path": cp, "bytes": dir_size_bytes(cp)})

    if not bundles_only:
        agent_dir = _resolve_home_rel(".cache/frc-vision", "agent_dir")
        self_real = os.path.realpath(__file__) if "__file__" in globals() else ""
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
        "preserved_caches": preserved_caches,
        "total_bytes": total_bytes,
        "removed": removed,
        "preserved": [
            os.path.join(prefix, "config"),
            os.path.join(prefix, "logs"),
            os.path.join(prefix, "recordings"),
        ],
    }


def verb_ensure_signing(req: Dict[str, Any]) -> Dict[str, Any]:
    """Ensure local macOS code signing identity, unlocked keychain, and optional System trust."""
    if host_os() != "Darwin":
        return {"ok": True, "unmanaged": True, "detail": "codesigning is not used on Linux"}
    user = resolve_vision_user(req)
    req_id = validate_sign_identity(str(req.get("sign_identity") or "auto"))
    if req_id == "-":
        return {"ok": True, "sign_identity": "-", "detail": "ad-hoc signing selected"}
    target_id = DEFAULT_SIGN_IDENTITY_NAME if req_id in ("", "auto") else req_id
    trust_system = bool(req.get("trust_system"))
    err, used_id, kc_path = ensure_local_signing_identity(
        user,
        identity_name=target_id,
        trust_system=trust_system,
    )
    if err:
        return {"ok": False, "error": err}
    return {
        "ok": True,
        "sign_identity": used_id,
        "keychain": kc_path,
        "system_trusted": bool(trust_system and not _is_apple_issued_identity(used_id)),
    }


def verb_recover_network(req: Dict[str, Any]) -> Dict[str, Any]:
    """Recover any persisted unconfirmed network transactions."""
    actions = recover_pending_network_transactions(
        tx_dir=req.get("tx_dir"),
        assume_boot=bool(req.get("assume_boot")),
    )
    return {"ok": True, "actions": actions}


# --- CLI dispatch ------------------------------------------------------------

VERBS: Dict[str, Callable[[Dict[str, Any]], Dict[str, Any]]] = {
    "probe": verb_probe,
    "apply": verb_apply,
    "setup-build-host": verb_setup_build_host,
    "ensure-signing": verb_ensure_signing,
    "apply-network": verb_apply_network,
    "confirm-network": verb_confirm_network,
    "recover-network": verb_recover_network,
    "install": verb_install,
    "remote-build": verb_remote_build,
    "rollback": verb_rollback,
    "gate-and-restart": verb_gate_and_restart,
    "verify-service": verb_verify_service,
    "logs": verb_logs,
    "clean": verb_clean,
}


def _handle_user_op_json(op: str, payload: Any) -> int:
    try:
        if not isinstance(payload, dict):
            raise ValueError("user-op payload must be a JSON object")
        out: Dict[str, Any] = {"ok": True}
        if op == "makedirs":
            _makedirs_owned_under_home_local(
                str(payload["target_dir"]),
                str(payload["home"]),
                leaf_mode=int(payload.get("leaf_mode", MODE_DIR_PRIVATE)),
                ancestor_mode=int(payload.get("ancestor_mode", MODE_DIR_PUBLIC)),
            )
        elif op == "ensure-signing-passphrase":
            pw_path = str(payload["pw_path"])
            user = validate_user(str(payload["user"]))
            pw, _ = _read_or_create_secret_file_local(
                pw_path,
                user_home_dir(user),
                validator=lambda s: _validate_hex_pw(s, "existing signing passphrase"),
            )
            out["passphrase"] = pw
        elif op == "ensure-unlock-token":
            user = validate_user(str(payload["user"]))
            tok_path = str(payload.get("tok_path") or _unlock_token_path(user))
            _read_or_create_secret_file_local(tok_path, user_home_dir(user))
            out["tok_path"] = tok_path
        elif op == "probe-unlock-token":
            out["item"] = _probe_unlock_token_local(
                str(payload["tok_path"]),
                home=str(payload.get("home") or ""),
            )
        elif op == "unlock-signing-keychain":
            user = validate_user(str(payload["user"]))
            err, kc_path = _unlock_signing_keychain_local(user)
            out["err"] = err
            out["kc_path"] = kc_path
        elif op == "ensure-signing-identity":
            user = validate_user(str(payload["user"]))
            ident = str(payload.get("identity_name") or DEFAULT_SIGN_IDENTITY_NAME)
            err, used_id, kc_path = _ensure_local_signing_identity_local(user, identity_name=ident)
            out["err"] = err
            out["identity_name"] = used_id
            out["kc_path"] = kc_path
        elif op == "probe-signing":
            user = validate_user(str(payload["user"]))
            target_id = str(payload["target_id"])
            err, found, found_kc = _find_signing_identity_local(user, target_id)
            if err:
                out["err"] = err
                out["found"] = False
            else:
                out["found"] = found
                out["loc"] = found_kc or "user keychain"
        elif op == "apply-authorized-key":
            user = validate_user(str(payload["user"]))
            _apply_authorized_key_local(user, str(payload["pubkey"]))
        elif op == "write-net-ack":
            user = validate_user(str(payload["user"]))
            home, _ = _resolve_ack_user_home_and_uid(user)
            _write_net_ack_local(home, str(payload["ack_dir"]), str(payload["ack_path"]), str(payload["tx_id"]))
        elif op == "export-signing-cert-pem":
            user = validate_user(str(payload["user"]))
            ident = str(payload.get("identity_name") or DEFAULT_SIGN_IDENTITY_NAME)
            kc_path = str(payload.get("kc_path") or "")
            err, pem_text, cert_sha1, cert_cn = _export_signing_cert_pem_local(
                user, ident, kc_path=kc_path
            )
            out["err"] = err
            out["pem"] = pem_text
            out["sha1"] = cert_sha1
            out["cert_cn"] = cert_cn
        elif op == "check-launch-agent":
            user = validate_user(str(payload["user"]))
            prefix = validate_prefix(str(payload["prefix"]))
            out["needs_update"] = _macos_launch_agent_needs_update(
                _macos_plist_path(user), prefix
            )
        elif op == "write-launch-agent":
            user = validate_user(str(payload["user"]))
            prefix = validate_prefix(str(payload["prefix"]))
            out["plist_path"] = _write_macos_launch_agent_local(user, prefix)
        else:
            raise ValueError(f"unknown _user-op {op!r}")
        sys.stdout.write(json.dumps(out))
        sys.stdout.flush()
        return 0
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}))
        sys.stdout.flush()
        return 1


def _handle_user_op_cli(op: str) -> int:
    try:
        raw = sys.stdin.read()
        payload = json.loads(raw) if raw.strip() else {}
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": str(exc)}))
        sys.stdout.flush()
        return 1
    return _handle_user_op_json(op, payload)


def run_stdin_framed(verb: str, req: Any, agent_source: str = "") -> int:
    """Execute one agent verb from an in-memory stdin-framed invocation (zero temp files)."""
    global _IN_MEMORY_AGENT_SOURCE
    prev_source = _IN_MEMORY_AGENT_SOURCE
    if agent_source:
        _IN_MEMORY_AGENT_SOURCE = agent_source
    saved_fd = os.dup(1)
    try:
        sys.stdout.flush()
        os.dup2(2, 1)
        try:
            if verb not in VERBS:
                raise ValueError(f"unknown verb {verb!r}")
            if not isinstance(req, dict):
                raise ValueError("request payload must be a JSON object")
            res = VERBS[verb](req)
        except Exception as exc:
            res = {"ok": False, "error": str(exc)}
        sys.stdout.flush()
        sys.stderr.flush()
    finally:
        os.dup2(saved_fd, 1)
        os.close(saved_fd)
        _IN_MEMORY_AGENT_SOURCE = prev_source
    sys.stdout.write(json.dumps(res, sort_keys=True) + "\n")
    sys.stdout.flush()
    return 0 if res.get("ok") else 1


def _run_tty_verb(verb: str, req_path: str, res_path: str) -> int:
    """Execute one non-root agent verb attached to an interactive TTY and write result JSON."""
    res_abs = os.path.abspath(res_path)
    res_dir = os.path.dirname(res_abs)
    res_name = os.path.basename(res_abs)
    try:
        req_abs = os.path.abspath(req_path)
        req_st = os.lstat(req_abs)
        if stat.S_ISLNK(req_st.st_mode) or not stat.S_ISREG(req_st.st_mode):
            raise RuntimeError(f"refusing symlink or non-regular request file {req_abs}")
        rfd = os.open(req_abs, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
        with os.fdopen(rfd, "r", encoding="utf-8") as rf:
            req = json.load(rf)
        if verb not in VERBS:
            raise ValueError(f"unknown verb {verb!r}")
        if not isinstance(req, dict):
            raise ValueError("request payload must be a JSON object")
        res = VERBS[verb](req)
    except Exception as exc:
        res = {"ok": False, "error": str(exc)}

    try:
        dir_fd = _open_dir_nofollow(res_dir)
    except OSError as exc:
        log(f"refusing symlink or inaccessible result directory {res_dir}: {exc}")
        return 1
    try:
        st_existing = _stat_in_dir_nofollow(dir_fd, res_name)
        if st_existing is not None:
            log(f"refusing pre-existing or symlink result path {res_abs}")
            return 1
        cflags = os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_NOFOLLOW", 0)
        wfd = os.open(res_name, cflags, MODE_FILE_PRIVATE, dir_fd=dir_fd)
        os.fchmod(wfd, MODE_FILE_PRIVATE)
        with os.fdopen(wfd, "w", encoding="utf-8") as wf:
            wf.write(json.dumps(res, sort_keys=True) + "\n")
            wf.flush()
            os.fsync(wf.fileno())
    except OSError as exc:
        log(f"failed writing tty agent result {res_abs}: {exc}")
        return 1
    finally:
        os.close(dir_fd)
    return 0 if res.get("ok") else 1


def main(argv: Optional[List[str]] = None) -> int:
    args_list = sys.argv[1:] if argv is None else argv
    if len(args_list) == 4 and args_list[0] == "_run-tty":
        return _run_tty_verb(args_list[1], args_list[2], args_list[3])
    if len(args_list) >= 2 and args_list[0] == "_user-op":
        return _handle_user_op_cli(args_list[1])
    if len(args_list) >= 3 and args_list[0] == "_rollback-network":
        return _run_rollback_timer(args_list[1], int(args_list[2]))
    if len(args_list) >= 4 and args_list[0] == "_commit-network":
        return _run_commit_network(args_list[1], int(args_list[2]), int(args_list[3]))
    if len(args_list) >= 1 and args_list[0] == "_recover-network":
        recover_pending_network_transactions(assume_boot=True)
        return 0

    sys.stderr.write(
        "vision_agent: direct --request/--result invocation was removed; "
        "use deploy/vision_cli.py stdin framing or internal recovery verbs.\n"
    )
    return EXIT_CODE_USAGE_ERROR


if __name__ == "__main__":
    sys.exit(main())
