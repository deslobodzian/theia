#!/usr/bin/env python3
"""Theia — local development and standalone runner verbs (`dev`, `run`) for ./vision.

Python 3.14+ stdlib only (no third-party packages). Keeps Bazel in charge of
building while orchestrating multi-process local workflows:
  - `./vision dev`: fastbuild C++ + Vite hot-reload (:5173) + optional --sim / --mock-nt
  - `./vision run`: -c opt C++ + static web/dist (:5805) + optional --sim / --mock-nt
"""

import argparse
import math
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence

_DEPLOY_DIR = os.path.dirname(os.path.realpath(__file__))
if _DEPLOY_DIR not in sys.path:
    sys.path.insert(0, _DEPLOY_DIR)
import model_assets  # noqa: E402


DEFAULT_LAYOUT_REL = os.path.join("core", "data", "2026-rebuilt-welded.json")
VISION_SERVER_TARGET = "//server:vision_server"
NT4_MOCK_TARGET = "//adapters/networktables:nt4_mock_robot"
VISION_SERVER_BIN_REL = os.path.join("server", "vision_server")
NT4_MOCK_BIN_REL = os.path.join("adapters", "networktables", "nt4_mock_robot")

# Network ports, TCP bounds, and FRC team limits.
DEFAULT_HTTP_PORT = 5805  # FRC team-use range 5800-5810 for vision dashboard/API.
DEFAULT_NT4_PORT = 5810   # WPILib NetworkTables 4 standard TCP port.
DEFAULT_VITE_PORT = 5173  # Vite HMR dev server default port.
MIN_TCP_PORT = 1
MAX_TCP_PORT = 65535      # 16-bit unsigned TCP port ceiling.
MIN_FRC_TEAM_NUMBER = 1
MAX_FRC_TEAM_NUMBER = 25599  # 10.TE.AM.2 IPv4 octet limit (TE <= 255, AM <= 99).
FRC_TEAM_OCTET_DIVISOR = 100  # Splits team number into 10.(team // 100).(team % 100).2.
MIN_CLI_FRC_TEAM_NUMBER = 0

# Local simulation & validation defaults/bounds.
DEFAULT_SIM_NT_HOST = "127.0.0.1"  # WPILib desktop robot simulator default NT4 server host.
DEFAULT_SIM_POSE_TOPIC = "/vision/sim/robot_pose"  # Matches TheiaVision::PublishSimRobotPose default topic.
LOCALHOST_HOSTS = frozenset({DEFAULT_SIM_NT_HOST, "localhost", "::1"})
DEFAULT_MOCK_NT_CLOCK_OFFSET_US = 75_000  # Simulated 75 ms FPGA clock offset for --mock-nt.
DEFAULT_MOCK_NT_GYRO_YAW_DEG = 0.0
MIN_DEMO_CAMERAS = 1
MAX_DEMO_CAMERAS = 4  # Synthetic multi-camera rig ceiling in vision_server.
DEFAULT_DEMO_CAMERAS = 3
MAX_REPLAY_FPS = 1000.0  # Upper sanity bound for offline recording playback speed.
ASCII_PRINTABLE_MIN = 0x20
ASCII_DEL = 0x7F

# Subprocess, probe, readiness, and shutdown timings.
GIT_SUBMODULE_STATUS_TIMEOUT_S = 5.0
TCP_PROBE_TIMEOUT_S = 0.08
TCP_POLL_INTERVAL_S = 0.08
HTTP_PROBE_TIMEOUT_S = 0.5
HTTP_POLL_INTERVAL_S = 0.1
HTTP_OK_MIN_STATUS = 200
HTTP_OK_MAX_STATUS_EXCLUSIVE = 300
SUPERVISOR_POLL_INTERVAL_S = 0.1
DEFAULT_SHUTDOWN_GRACE_S = 3.0
SHUTDOWN_POLL_INTERVAL_S = 0.05
SIGKILL_REAP_TIMEOUT_S = 1.0
OUTPUT_READER_JOIN_TIMEOUT_S = 0.5
MOCK_NT_READY_TIMEOUT_S = 5.0
SERVER_READY_TIMEOUT_S = 15.0
VITE_READY_TIMEOUT_S = 15.0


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


def _cyan(s: str) -> str:
    return _c("36", s)


def _magenta(s: str) -> str:
    return _c("35", s)


def _say(msg: str) -> None:
    print(f"vision: {msg}", flush=True)


def _warn(msg: str) -> None:
    print(f"vision: {_yellow('WARN:')} {msg}", file=sys.stderr, flush=True)


def _fail(msg: str) -> None:
    print(f"vision: {_red('ERROR:')} {msg}", file=sys.stderr, flush=True)


def format_cmd(argv: Sequence[str]) -> str:
    return " ".join(shlex.quote(a) for a in argv)


# --- CLI argument splitting & parser registration ----------------------------

def split_passthrough_argv(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split CLI argv at the first standalone `--` into (cli_argv, extra_args)."""
    items = list(argv)
    try:
        idx = items.index("--")
    except ValueError:
        return items, []
    return items[:idx], items[idx + 1 :]


def _add_common_local_args(p: argparse.ArgumentParser, is_dev: bool) -> None:
    mode = p.add_mutually_exclusive_group()
    mode.add_argument(
        "--demo",
        action="store_true",
        help="Run synthetic multi-camera AprilTag rig (default)",
    )
    mode.add_argument(
        "--sim",
        action="store_true",
        help=(
            "Run synthetic multi-camera rig driven by robot simulator pose over NT4 "
            f"(default {DEFAULT_SIM_NT_HOST}:{DEFAULT_NT4_PORT}, topic {DEFAULT_SIM_POSE_TOPIC})"
        ),
    )
    mode.add_argument(
        "--live",
        action="store_true",
        help="Enumerate and open all native OS cameras",
    )
    mode.add_argument(
        "--camera",
        default=None,
        metavar="DEVICE",
        help="Open a single native OS camera (AVFoundation ID or /dev/videoX)",
    )
    mode.add_argument(
        "--replay",
        default=None,
        metavar="DIR",
        help="Replay a FrameRecorder / BMP recording directory",
    )

    p.add_argument(
        "--demo-cameras",
        type=int,
        default=None,
        metavar="N",
        help=(
            f"Number of synthetic demo cameras {MIN_DEMO_CAMERAS}..{MAX_DEMO_CAMERAS} "
            f"(default: {DEFAULT_DEMO_CAMERAS})"
        ),
    )
    p.add_argument(
        "--sim-cameras",
        type=int,
        default=None,
        metavar="N",
        help=(
            f"Number of synthetic sim cameras {MIN_DEMO_CAMERAS}..{MAX_DEMO_CAMERAS} "
            f"(default: {DEFAULT_DEMO_CAMERAS}; requires --sim)"
        ),
    )
    p.add_argument(
        "--sim-pose-topic",
        default=None,
        metavar="TOPIC",
        help=(
            "NT4 struct:Pose3d/Pose2d robot pose topic driving synthetic cameras "
            f"(default: {DEFAULT_SIM_POSE_TOPIC}; valid in --sim or --demo)"
        ),
    )
    p.add_argument(
        "--replay-fps",
        type=float,
        default=None,
        metavar="FPS",
        help="Override replay FPS (requires --replay)",
    )
    p.add_argument(
        "--replay-loop",
        action="store_true",
        help="Loop playback continuously (requires --replay)",
    )
    p.add_argument(
        "--replay-publish-nt",
        action="store_true",
        help="Allow NT4 publishing during --replay (off by default)",
    )

    p.add_argument(
        "--port",
        type=int,
        default=DEFAULT_HTTP_PORT,
        metavar="N",
        help=f"vision_server HTTP/WebSocket port (default: {DEFAULT_HTTP_PORT})",
    )
    p.add_argument(
        "--layout",
        default=None,
        metavar="PATH",
        help="WPILib AprilTag field layout JSON or preset",
    )
    p.add_argument(
        "--config",
        default=None,
        metavar="FILE",
        help="Persistent JSON config path for vision_server",
    )
    p.add_argument(
        "--no-load-config",
        action="store_true",
        help="Do not load persisted config on startup",
    )
    p.add_argument(
        "--record-dir",
        default=None,
        metavar="DIR",
        help="Snapshot/recording output directory",
    )

    p.add_argument(
        "--mock-nt",
        action="store_true",
        help="Also build and launch local nt4_mock_robot on 127.0.0.1:<nt-port>",
    )
    p.add_argument(
        "--mock-nt-clock-offset-us",
        type=int,
        default=DEFAULT_MOCK_NT_CLOCK_OFFSET_US,
        metavar="US",
        help=(
            "Simulated FPGA clock offset for --mock-nt in us "
            f"(default: {DEFAULT_MOCK_NT_CLOCK_OFFSET_US})"
        ),
    )
    p.add_argument(
        "--mock-nt-gyro-yaw-deg",
        type=float,
        default=DEFAULT_MOCK_NT_GYRO_YAW_DEG,
        metavar="DEG",
        help=(
            "Initial gyro yaw angle for --mock-nt in degrees "
            f"(default: {DEFAULT_MOCK_NT_GYRO_YAW_DEG})"
        ),
    )
    p.add_argument(
        "--nt-team",
        type=int,
        default=None,
        metavar="TEAM",
        help="Connect to FRC robot NT4 server at 10.TE.AM.2",
    )
    p.add_argument(
        "--nt-host",
        default=None,
        metavar="IP",
        help="Connect to explicit NetworkTables 4 server IP",
    )
    p.add_argument(
        "--nt-port",
        type=int,
        default=DEFAULT_NT4_PORT,
        metavar="N",
        help=f"NetworkTables 4 TCP port (default: {DEFAULT_NT4_PORT})",
    )
    p.add_argument(
        "--use-imu",
        action="store_true",
        help="Enable robot IMU/gyro heading prior for pose estimation (off by default)",
    )
    p.add_argument(
        "--no-imu",
        action="store_true",
        help="Disable robot IMU/gyro heading prior (overrides persisted config)",
    )
    p.add_argument(
        "--no-nt",
        action="store_true",
        help="Disable NetworkTables 4 adapter (default unless --sim/--mock-nt/--nt-team/--nt-host)",
    )

    if is_dev:
        p.add_argument(
            "--ui-port",
            type=int,
            default=DEFAULT_VITE_PORT,
            metavar="N",
            help=f"Vite dev server port (default: {DEFAULT_VITE_PORT})",
        )
        p.add_argument(
            "--opt",
            action="store_true",
            help="Build C++ targets with -c opt instead of fastbuild",
        )
        p.add_argument(
            "--no-vite",
            action="store_true",
            help="Skip Vite dev server and serve built web/dist on --port",
        )
    else:
        p.add_argument(
            "--fastbuild",
            action="store_true",
            help="Build C++ targets with fastbuild instead of -c opt",
        )
        p.add_argument(
            "--skip-web",
            action="store_true",
            help="Reuse existing web/dist without checking freshness or running pnpm build",
        )
        p.add_argument(
            "--rebuild-web",
            action="store_true",
            help="Always run pnpm build even if web/dist appears up to date",
        )

    p.add_argument(
        "--no-build",
        action="store_true",
        help="Skip bazel build and reuse existing bazel-bin binaries",
    )
    p.add_argument(
        "--no-asset-sync",
        action="store_true",
        help="Skip best-effort auto-sync of missing default ML models & 3D field assets",
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print planned build/run commands and exit without executing",
    )


def register_subparsers(sub: argparse._SubParsersAction) -> None:
    p_dev = sub.add_parser(
        "dev",
        description=(
            "Run Theia (vision_server + Vite hot-reload UI; supports --demo, --sim, "
            "--live, --camera, --replay, and optional --mock-nt) locally"
        ),
        help="Run Theia vision_server + Vite hot-reload UI (--demo/--sim/--live/--replay) locally",
        epilog=(
            f"Examples: `./vision dev --sim` (connect to robot simulator NT4 on "
            f"{DEFAULT_SIM_NT_HOST}:{DEFAULT_NT4_PORT}); pass extra vision_server flags "
            "after `--`, e.g.: `./vision dev --live -- --width 1280 --fps 120`"
        ),
    )
    _add_common_local_args(p_dev, is_dev=True)

    p_run = sub.add_parser(
        "run",
        description=(
            "Run Theia (production-like -c opt vision_server + built web/dist; supports "
            "--demo, --sim, --live, --camera, --replay, and optional --mock-nt) locally"
        ),
        help="Run Theia production-like -c opt vision_server + built web/dist (--demo/--sim/--live/--replay) locally",
        epilog=(
            f"Examples: `./vision run --sim` (connect to robot simulator NT4 on "
            f"{DEFAULT_SIM_NT_HOST}:{DEFAULT_NT4_PORT}); pass extra vision_server flags "
            "after `--`, e.g.: `./vision run --live -- --width 1280 --fps 120`"
        ),
    )
    _add_common_local_args(p_run, is_dev=False)


# --- Validation & command planning ------------------------------------------

def _effective_mode(args: argparse.Namespace) -> str:
    if args.sim:
        return "sim"
    if args.live:
        return "live"
    if args.camera is not None:
        return "camera"
    if args.replay is not None:
        return "replay"
    return "demo"


def _resolve_sim_nt_target(args: argparse.Namespace) -> tuple[str, str | None]:
    """Return (display_endpoint, probe_host_or_none) for --sim NT4 target."""
    if args.nt_host is not None:
        host = args.nt_host.strip()
        return f"{host}:{args.nt_port}", host
    if args.nt_team is not None:
        if args.nt_team == 0:
            return f"{DEFAULT_SIM_NT_HOST}:{args.nt_port}", DEFAULT_SIM_NT_HOST
        if MIN_FRC_TEAM_NUMBER <= args.nt_team <= MAX_FRC_TEAM_NUMBER:
            hi = args.nt_team // FRC_TEAM_OCTET_DIVISOR
            lo = args.nt_team % FRC_TEAM_OCTET_DIVISOR
            return f"10.{hi}.{lo}.2:{args.nt_port}", None
        return f"team {args.nt_team}:{args.nt_port}", None
    return f"{DEFAULT_SIM_NT_HOST}:{args.nt_port}", DEFAULT_SIM_NT_HOST


def _use_opt(args: argparse.Namespace, is_dev: bool) -> bool:
    if is_dev:
        return bool(getattr(args, "opt", False))
    return not bool(getattr(args, "fastbuild", False))


def _use_vite(args: argparse.Namespace, is_dev: bool) -> bool:
    return is_dev and not bool(getattr(args, "no_vite", False))


def validate_local_args(args: argparse.Namespace, is_dev: bool) -> None:
    mode = _effective_mode(args)
    use_vite = _use_vite(args, is_dev)

    if not (MIN_TCP_PORT <= args.port <= MAX_TCP_PORT):
        raise ValueError(f"--port must be in {MIN_TCP_PORT}..{MAX_TCP_PORT}, got {args.port}")
    if not (MIN_TCP_PORT <= args.nt_port <= MAX_TCP_PORT):
        raise ValueError(f"--nt-port must be in {MIN_TCP_PORT}..{MAX_TCP_PORT}, got {args.nt_port}")
    if use_vite:
        ui_port = args.ui_port
        if not (MIN_TCP_PORT <= ui_port <= MAX_TCP_PORT):
            raise ValueError(f"--ui-port must be in {MIN_TCP_PORT}..{MAX_TCP_PORT}, got {ui_port}")
        if ui_port == args.port:
            raise ValueError(f"--ui-port ({ui_port}) cannot match --port ({args.port})")
        if args.mock_nt and ui_port == args.nt_port:
            raise ValueError(f"--ui-port ({ui_port}) cannot match --nt-port ({args.nt_port})")

    if args.mock_nt and args.port == args.nt_port:
        raise ValueError(f"--port ({args.port}) cannot match --nt-port ({args.nt_port}) with --mock-nt")

    if mode == "sim":
        if args.no_nt:
            raise ValueError(
                "--sim requires NetworkTables 4 to receive the robot simulator pose; remove --no-nt"
            )
        if args.mock_nt:
            raise ValueError(
                "--sim connects to your robot simulator's NT4 server "
                f"(e.g. WPILib desktop sim on {DEFAULT_SIM_NT_HOST}:{DEFAULT_NT4_PORT}); "
                "use --demo --mock-nt for standalone mock NT4"
            )

    if args.sim_cameras is not None and args.demo_cameras is not None:
        raise ValueError("Choose at most one of --sim-cameras or --demo-cameras")
    if args.sim_cameras is not None:
        if not (MIN_DEMO_CAMERAS <= args.sim_cameras <= MAX_DEMO_CAMERAS):
            raise ValueError(
                f"--sim-cameras must be in {MIN_DEMO_CAMERAS}..{MAX_DEMO_CAMERAS}, "
                f"got {args.sim_cameras}"
            )
        if mode != "sim":
            raise ValueError("--sim-cameras can only be used in --sim mode")

    if args.demo_cameras is not None:
        if not (MIN_DEMO_CAMERAS <= args.demo_cameras <= MAX_DEMO_CAMERAS):
            raise ValueError(
                f"--demo-cameras must be in {MIN_DEMO_CAMERAS}..{MAX_DEMO_CAMERAS}, "
                f"got {args.demo_cameras}"
            )
        if mode not in ("demo", "sim"):
            raise ValueError("--demo-cameras can only be used in --demo or --sim mode")

    if args.sim_pose_topic is not None:
        if (
            not args.sim_pose_topic.strip()
            or "\n" in args.sim_pose_topic
            or "\r" in args.sim_pose_topic
        ):
            raise ValueError("--sim-pose-topic requires a non-empty single-line topic path")
        if mode not in ("sim", "demo"):
            raise ValueError("--sim-pose-topic can only be used in --sim or --demo mode")

    if mode != "replay":
        if args.replay_fps is not None:
            raise ValueError("--replay-fps requires --replay <dir>")
        if args.replay_loop:
            raise ValueError("--replay-loop requires --replay <dir>")
        if args.replay_publish_nt:
            raise ValueError("--replay-publish-nt requires --replay <dir>")
    else:
        if not args.replay or not args.replay.strip():
            raise ValueError("--replay requires a non-empty directory path")
        if args.replay_fps is not None and not (0.0 < args.replay_fps <= MAX_REPLAY_FPS):
            raise ValueError(f"--replay-fps must be in (0, {MAX_REPLAY_FPS:g}], got {args.replay_fps}")
        if not args.dry_run and not os.path.isdir(args.replay):
            raise ValueError(f"--replay directory does not exist: {args.replay}")

    if args.camera is not None and not args.camera.strip():
        raise ValueError("--camera requires a non-empty device identifier")

    nt_sources = sum(
        1
        for active in (args.mock_nt, args.nt_team is not None, args.nt_host is not None)
        if active
    )
    if nt_sources > 1:
        raise ValueError("Choose at most one of --mock-nt, --nt-team, or --nt-host")
    if args.no_nt and nt_sources > 0:
        raise ValueError("--no-nt cannot be combined with --mock-nt, --nt-team, or --nt-host")
    if args.use_imu and args.no_imu:
        raise ValueError("--use-imu cannot be combined with --no-imu")
    if args.use_imu and args.no_nt:
        raise ValueError("--use-imu cannot be combined with --no-nt")
    if args.no_nt and args.replay_publish_nt:
        raise ValueError("--no-nt cannot be combined with --replay-publish-nt")
    if args.nt_team is not None and not (MIN_CLI_FRC_TEAM_NUMBER <= args.nt_team <= MAX_FRC_TEAM_NUMBER):
        raise ValueError(
            f"--nt-team must be in {MIN_CLI_FRC_TEAM_NUMBER}..{MAX_FRC_TEAM_NUMBER}, "
            f"got {args.nt_team}"
        )
    if not math.isfinite(args.mock_nt_gyro_yaw_deg):
        raise ValueError(
            f"--mock-nt-gyro-yaw-deg must be finite, got {args.mock_nt_gyro_yaw_deg!r}"
        )
    if args.nt_host is not None:
        raw_nt_host = args.nt_host
        nt_host_stripped = raw_nt_host.strip()
        if (
            not nt_host_stripped
            or nt_host_stripped.startswith("-")
            or any(
                ch.isspace() or ord(ch) < ASCII_PRINTABLE_MIN or ord(ch) == ASCII_DEL
                for ch in raw_nt_host
            )
        ):
            raise ValueError("--nt-host requires a valid single-token hostname or IP")

    if mode == "sim":
        _, probe_host = _resolve_sim_nt_target(args)
        if probe_host in LOCALHOST_HOSTS:
            if args.port == args.nt_port:
                raise ValueError(
                    f"--port ({args.port}) cannot match --nt-port ({args.nt_port}) "
                    f"in --sim mode on {probe_host}"
                )
            if use_vite and args.ui_port == args.nt_port:
                raise ValueError(
                    f"--ui-port ({args.ui_port}) cannot match --nt-port ({args.nt_port}) "
                    f"in --sim mode on {probe_host}"
                )

    if not is_dev and args.skip_web and args.rebuild_web:
        raise ValueError("--skip-web and --rebuild-web cannot be combined")


def find_bazel() -> str:
    for name in ("bazel", "bazelisk"):
        p = shutil.which(name)
        if p:
            return p
    raise FileNotFoundError("bazel (or bazelisk) not found on PATH")


def find_pnpm() -> str | None:
    return shutil.which("pnpm")


def build_bazel_command(bazel_bin: str, opt: bool, mock_nt: bool) -> list[str]:
    cmd = [bazel_bin, "build"]
    if opt:
        cmd.extend(["-c", "opt"])
    cmd.append(VISION_SERVER_TARGET)
    if mock_nt:
        cmd.append(NT4_MOCK_TARGET)
    return cmd


def build_mock_nt_command(binary_path: str, args: argparse.Namespace) -> list[str]:
    return [
        binary_path,
        "--port",
        str(args.nt_port),
        "--clock-offset-us",
        str(args.mock_nt_clock_offset_us),
        "--gyro-yaw-deg",
        f"{args.mock_nt_gyro_yaw_deg:g}",
    ]


def build_vision_server_command(
    binary_path: str,
    repo_dir: str,
    args: argparse.Namespace,
    extra_args: Sequence[str],
) -> list[str]:
    mode = _effective_mode(args)
    cmd = [binary_path, "--port", str(args.port)]

    if mode == "sim":
        cmd.append("--sim")
        sim_cameras = args.sim_cameras if args.sim_cameras is not None else args.demo_cameras
        if sim_cameras is not None:
            cmd.extend(["--demo-cameras", str(sim_cameras)])
        if args.sim_pose_topic is not None:
            cmd.extend(["--sim-pose-topic", args.sim_pose_topic.strip()])
    elif mode == "demo":
        cmd.append("--demo")
        if args.demo_cameras is not None:
            cmd.extend(["--demo-cameras", str(args.demo_cameras)])
        if args.sim_pose_topic is not None:
            cmd.extend(["--sim-pose-topic", args.sim_pose_topic.strip()])
    elif mode == "live":
        cmd.append("--live")
    elif mode == "camera":
        cmd.extend(["--camera", args.camera])
    elif mode == "replay":
        cmd.extend(["--replay", args.replay])
        if args.replay_fps is not None:
            cmd.extend(["--replay-fps", f"{args.replay_fps:g}"])
        if args.replay_loop:
            cmd.append("--replay-loop")
        if args.replay_publish_nt:
            cmd.append("--replay-publish-nt")

    layout_path = args.layout
    if layout_path is None and mode in ("sim", "live", "camera"):
        default_layout = os.path.join(repo_dir, DEFAULT_LAYOUT_REL)
        if os.path.isfile(default_layout):
            layout_path = default_layout
    if layout_path:
        cmd.extend(["--layout", layout_path])

    if args.config:
        cmd.extend(["--config", args.config])
    if args.no_load_config:
        cmd.append("--no-load-config")
    if args.record_dir:
        cmd.extend(["--record-dir", args.record_dir])

    web_dist = os.path.join(repo_dir, "web", "dist")
    cmd.extend(["--web-dir", web_dist])

    if args.mock_nt:
        cmd.extend(["--nt-host", DEFAULT_SIM_NT_HOST, "--nt-port", str(args.nt_port)])
    elif args.nt_team is not None:
        cmd.extend(["--nt-team", str(args.nt_team), "--nt-port", str(args.nt_port)])
    elif args.nt_host is not None:
        cmd.extend(["--nt-host", args.nt_host.strip(), "--nt-port", str(args.nt_port)])
    elif mode == "sim":
        cmd.extend(["--nt-host", DEFAULT_SIM_NT_HOST, "--nt-port", str(args.nt_port)])
    elif args.no_nt or not args.replay_publish_nt:
        cmd.append("--no-nt")

    if args.use_imu:
        cmd.append("--use-imu")
    elif args.no_imu:
        cmd.append("--no-imu")

    if extra_args:
        cmd.extend(extra_args)

    return cmd


def build_vite_command(pnpm_bin: str, ui_port: int) -> list[str]:
    return [pnpm_bin, "dev", "--port", str(ui_port), "--strictPort"]


# --- Preflight & web freshness helpers --------------------------------------

def check_submodule_status(repo_dir: str) -> None:
    """Warn if gpu-apriltags drifted from HEAD; fail if uninitialized."""
    git_dir = os.path.join(repo_dir, ".git")
    git_bin = shutil.which("git")
    if not os.path.exists(git_dir) or not git_bin:
        return
    try:
        res = subprocess.run(
            [git_bin, "-C", repo_dir, "submodule", "status", "third_party/gpu-apriltags"],
            capture_output=True,
            text=True,
            timeout=GIT_SUBMODULE_STATUS_TIMEOUT_S,
        )
    except (OSError, subprocess.SubprocessError):
        return
    if res.returncode != 0:
        return
    line = res.stdout.strip("\r\n")
    if not line:
        return
    prefix = line[0]
    if prefix == "-":
        raise RuntimeError(
            "third_party/gpu-apriltags submodule is not initialized; "
            "run `git submodule update --init --recursive`"
        )
    if prefix == "+":
        _warn(
            "third_party/gpu-apriltags working tree differs from HEAD pin; "
            "run `git submodule update` if the build fails"
        )


def is_web_dist_stale(repo_dir: str) -> bool:
    """Return True if web/dist/index.html is missing or older than web source files."""
    web_dir = os.path.join(repo_dir, "web")
    index_html = os.path.join(web_dir, "dist", "index.html")
    if not os.path.isfile(index_html):
        return True
    try:
        dist_mtime = os.path.getmtime(index_html)
    except OSError:
        return True

    top_files = (
        "index.html",
        "package.json",
        "pnpm-lock.yaml",
        "tsconfig.json",
        "vite.config.ts",
    )
    for fn in top_files:
        p = os.path.join(web_dir, fn)
        if os.path.isfile(p):
            try:
                if os.path.getmtime(p) > dist_mtime:
                    return True
            except OSError:
                return True

    src_dir = os.path.join(web_dir, "src")
    if os.path.isdir(src_dir):
        for root, _, files in os.walk(src_dir):
            for fn in files:
                p = os.path.join(root, fn)
                try:
                    if os.path.getmtime(p) > dist_mtime:
                        return True
                except OSError:
                    return True
    return False


def ensure_web_node_modules(repo_dir: str, pnpm_bin: str) -> None:
    web_dir = os.path.join(repo_dir, "web")
    if os.path.isdir(os.path.join(web_dir, "node_modules")):
        return
    cmd = [pnpm_bin, "install", "--frozen-lockfile"]
    _say(f"running: (cd web && {format_cmd(cmd)})")
    res = subprocess.run(cmd, cwd=web_dir)
    if res.returncode != 0:
        raise RuntimeError(f"pnpm install failed in {web_dir} (exit {res.returncode})")


def ensure_web_dist_fresh(
    repo_dir: str,
    skip_web: bool,
    rebuild_web: bool,
) -> str:
    web_dir = os.path.join(repo_dir, "web")
    dist_dir = os.path.join(web_dir, "dist")
    index_html = os.path.join(dist_dir, "index.html")

    if skip_web:
        if not os.path.isfile(index_html):
            raise RuntimeError(
                f"--skip-web requested, but {index_html} does not exist; "
                "build it with `(cd web && pnpm build)`"
            )
        return dist_dir

    stale = rebuild_web or is_web_dist_stale(repo_dir)
    if not stale:
        _say("web/dist is up to date (pass --rebuild-web to force rebuild)")
        return dist_dir

    pnpm_bin = find_pnpm()
    if not pnpm_bin:
        if os.path.isfile(index_html):
            _warn("pnpm not found on PATH; reusing existing web/dist")
            return dist_dir
        raise RuntimeError(
            "pnpm not found on PATH and web/dist/index.html is missing; "
            "install pnpm or build web/dist first"
        )

    ensure_web_node_modules(repo_dir, pnpm_bin)
    cmd = [pnpm_bin, "build"]
    _say(f"running: (cd web && {format_cmd(cmd)})")
    res = subprocess.run(cmd, cwd=web_dir)
    if res.returncode != 0 or not os.path.isfile(index_html):
        raise RuntimeError(f"pnpm build failed in {web_dir} (exit {res.returncode})")
    return dist_dir


def resolve_bazel_bin_dir(repo_dir: str, bazel_bin: str, opt: bool) -> str:
    cmd = [bazel_bin, "info"]
    if opt:
        cmd.extend(["-c", "opt"])
    cmd.append("bazel-bin")
    res = subprocess.run(cmd, cwd=repo_dir, capture_output=True, text=True)
    if res.returncode == 0:
        out = res.stdout.strip()
        if out:
            return out
    return os.path.join(repo_dir, "bazel-bin")


def is_tcp_endpoint_reachable(
    host: str,
    port: int,
    timeout_s: float = TCP_PROBE_TIMEOUT_S,
) -> bool:
    """Return True if a TCP listener accepts connections at (host, port)."""
    try:
        with socket.create_connection((host, port), timeout=timeout_s):
            return True
    except OSError:
        return False


def is_port_in_use(port: int) -> bool:
    """Return True if anything is currently accepting TCP connections on localhost:port."""
    targets = (
        (socket.AF_INET, (DEFAULT_SIM_NT_HOST, port)),
        (socket.AF_INET6, ("::1", port, 0, 0)),
    )
    for family, addr in targets:
        try:
            sock = socket.socket(family, socket.SOCK_STREAM)
        except OSError:
            continue
        try:
            sock.settimeout(TCP_PROBE_TIMEOUT_S)
            if sock.connect_ex(addr) == 0:
                return True
        except OSError:
            pass
        finally:
            sock.close()
    return False


def check_ports_available(port_specs: Sequence[tuple[int, str]]) -> None:
    for port, label in port_specs:
        if is_port_in_use(port):
            raise RuntimeError(
                f"port {port} ({label}) is already in use; stop the existing process "
                f"or pass a different port flag"
            )


def wait_for_tcp(
    port: int,
    timeout_s: float,
    proc: subprocess.Popen[str] | None = None,
    stop_event: threading.Event | None = None,
) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if stop_event and stop_event.is_set():
            return False
        if proc is not None and proc.poll() is not None:
            return False
        if is_port_in_use(port):
            return True
        time.sleep(TCP_POLL_INTERVAL_S)
    return is_port_in_use(port)


def wait_for_http_ok(
    url: str,
    timeout_s: float,
    proc: subprocess.Popen[str] | None = None,
    stop_event: threading.Event | None = None,
) -> bool:
    deadline = time.monotonic() + timeout_s
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    while time.monotonic() < deadline:
        if stop_event and stop_event.is_set():
            return False
        if proc is not None and proc.poll() is not None:
            return False
        try:
            with opener.open(url, timeout=HTTP_PROBE_TIMEOUT_S) as resp:
                if HTTP_OK_MIN_STATUS <= resp.status < HTTP_OK_MAX_STATUS_EXCLUSIVE:
                    return True
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(HTTP_POLL_INTERVAL_S)
    return False


# --- Multi-process supervisor ------------------------------------------------

class ManagedProcess:
    def __init__(
        self,
        name: str,
        tag_fn: Callable[[str], str],
        proc: subprocess.Popen[str],
    ) -> None:
        self.name = name
        self.tag_fn = tag_fn
        self.proc = proc
        self.reader: threading.Thread | None = None


class ProcessSupervisor:
    """Starts child process groups, prefixes output, and tears down cleanly."""

    def __init__(self, stop_event: threading.Event | None = None) -> None:
        self.stop_event = stop_event or threading.Event()
        self._children: list[ManagedProcess] = []
        self._print_lock = threading.Lock()

    def spawn(
        self,
        name: str,
        tag_fn: Callable[[str], str],
        argv: Sequence[str],
        cwd: str,
        env: dict[str, str] | None = None,
    ) -> subprocess.Popen[str]:
        _say(f"starting [{name}]: {format_cmd(argv)}")
        proc = subprocess.Popen(
            list(argv),
            cwd=cwd,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )
        mp = ManagedProcess(name=name, tag_fn=tag_fn, proc=proc)
        t = threading.Thread(target=self._pump_output, args=(mp,), daemon=True)
        mp.reader = t
        self._children.append(mp)
        t.start()
        return proc

    def _pump_output(self, mp: ManagedProcess) -> None:
        stream = mp.proc.stdout
        if stream is None:
            return
        prefix = mp.tag_fn(f"[{mp.name}]")
        try:
            for line in stream:
                with self._print_lock:
                    sys.stdout.write(f"{prefix} {line}")
                    if not line.endswith("\n"):
                        sys.stdout.write("\n")
                    sys.stdout.flush()
        except ValueError:
            pass
        finally:
            try:
                stream.close()
            except OSError:
                pass

    def wait_until_exit(self) -> int:
        """Block until stop_event is set or any child exits unexpectedly."""
        while not self.stop_event.is_set():
            for mp in self._children:
                rc = mp.proc.poll()
                if rc is not None:
                    if not self.stop_event.is_set():
                        _fail(f"[{mp.name}] exited unexpectedly (code {rc}); shutting down...")
                    return rc if rc != 0 else 1
            time.sleep(SUPERVISOR_POLL_INTERVAL_S)
        return 0

    def shutdown_all(self, grace_s: float = DEFAULT_SHUTDOWN_GRACE_S) -> None:
        alive = [mp for mp in self._children if mp.proc.poll() is None]
        if alive:
            for mp in reversed(alive):
                _signal_process_group(mp.proc, signal.SIGTERM)

            deadline = time.monotonic() + grace_s
            while time.monotonic() < deadline:
                if all(mp.proc.poll() is not None for mp in alive):
                    break
                time.sleep(SHUTDOWN_POLL_INTERVAL_S)

            for mp in reversed(alive):
                if mp.proc.poll() is None:
                    _warn(f"[{mp.name}] did not exit within {grace_s:g}s; sending SIGKILL")
                    _signal_process_group(mp.proc, signal.SIGKILL)
            for mp in alive:
                try:
                    mp.proc.wait(timeout=SIGKILL_REAP_TIMEOUT_S)
                except subprocess.TimeoutExpired:
                    pass
        for mp in self._children:
            if mp.reader is not None:
                mp.reader.join(timeout=OUTPUT_READER_JOIN_TIMEOUT_S)
            if mp.proc.stdout is not None and not mp.proc.stdout.closed:
                try:
                    mp.proc.stdout.close()
                except OSError:
                    pass


def _signal_process_group(proc: subprocess.Popen[str], sig: int) -> None:
    try:
        pgid = os.getpgid(proc.pid)
        os.killpg(pgid, sig)
    except ProcessLookupError:
        pass
    except OSError:
        try:
            proc.send_signal(sig)
        except OSError:
            pass


# --- Command handlers --------------------------------------------------------

def _run_local(
    args: argparse.Namespace,
    repo_dir: str,
    is_dev: bool,
    extra_args: Sequence[str],
) -> int:
    validate_local_args(args, is_dev=is_dev)
    opt = _use_opt(args, is_dev=is_dev)
    use_vite = _use_vite(args, is_dev=is_dev)
    mode = _effective_mode(args)

    bazel_bin = "bazel" if args.dry_run else find_bazel()
    pnpm_bin: str | None = "pnpm" if args.dry_run else find_pnpm()

    if use_vite and not pnpm_bin:
        raise RuntimeError(
            "pnpm not found on PATH; install pnpm or run with --no-vite / `./vision run`"
        )

    if mode == "replay" and args.mock_nt and not args.replay_publish_nt:
        _warn("vision_server suppresses NT4 publishing during --replay unless --replay-publish-nt is also passed")

    bazel_cmd = build_bazel_command(bazel_bin, opt=opt, mock_nt=args.mock_nt)

    if args.dry_run:
        bin_root = os.path.join(repo_dir, "bazel-bin")
        server_bin = os.path.join(bin_root, VISION_SERVER_BIN_REL)
        mock_bin = os.path.join(bin_root, NT4_MOCK_BIN_REL)
        _say(f"Theia dry-run ({'dev' if is_dev else 'run'}, mode={mode}, opt={opt}, vite={use_vite}):")
        if mode == "sim":
            sim_target, _ = _resolve_sim_nt_target(args)
            sim_topic = (
                args.sim_pose_topic.strip()
                if args.sim_pose_topic is not None
                else DEFAULT_SIM_POSE_TOPIC
            )
            _say("  Mode:           sim (robot-driven pose via NT4)")
            _say(f"  NT4 robot sim:  {sim_target}")
            _say(f"  Sim pose topic: {sim_topic}")
        if not args.no_build:
            _say(f"  1. {format_cmd(bazel_cmd)}")
        if not use_vite and not getattr(args, "skip_web", False):
            if getattr(args, "rebuild_web", False) or is_web_dist_stale(repo_dir):
                _say("  2. (cd web && pnpm build)")
        if args.mock_nt:
            _say(f"  [nt4]    {format_cmd(build_mock_nt_command(mock_bin, args))}")
        _say(
            f"  [server] {format_cmd(build_vision_server_command(server_bin, repo_dir, args, extra_args))}"
        )
        if use_vite:
            vite_cmd = build_vite_command(pnpm_bin or "pnpm", args.ui_port)
            _say(
                f"  [vite]   VITE_VISION_SERVER=http://127.0.0.1:{args.port} "
                f"(cd web && {format_cmd(vite_cmd)})"
            )
        return 0

    check_submodule_status(repo_dir)

    port_specs: list[tuple[int, str]] = [(args.port, "vision_server")]
    if args.mock_nt:
        port_specs.append((args.nt_port, "nt4_mock_robot"))
    if use_vite:
        port_specs.append((args.ui_port, "Vite dev server"))
    check_ports_available(port_specs)

    if use_vite:
        assert pnpm_bin is not None
        ensure_web_node_modules(repo_dir, pnpm_bin)
    else:
        ensure_web_dist_fresh(
            repo_dir,
            skip_web=bool(getattr(args, "skip_web", False)),
            rebuild_web=bool(getattr(args, "rebuild_web", False)),
        )

    if not args.no_build:
        _say(f"building: {format_cmd(bazel_cmd)}")
        build_res = subprocess.run(bazel_cmd, cwd=repo_dir)
        if build_res.returncode != 0:
            raise RuntimeError(f"bazel build failed (exit {build_res.returncode})")

    if not getattr(args, "no_asset_sync", False):
        model_assets.auto_sync_default_assets(
            repo_dir,
            timeout_s=model_assets.AUTO_SYNC_CONNECT_TIMEOUT_S,
            log_fn=_say,
            warn_fn=_warn,
        )

    bin_root = resolve_bazel_bin_dir(repo_dir, bazel_bin, opt=opt)
    server_bin = os.path.join(bin_root, VISION_SERVER_BIN_REL)
    if not os.path.isfile(server_bin):
        raise RuntimeError(
            f"vision_server binary not found at {server_bin}; "
            "run without --no-build to compile it first"
        )
    mock_bin = os.path.join(bin_root, NT4_MOCK_BIN_REL)
    if args.mock_nt and not os.path.isfile(mock_bin):
        raise RuntimeError(
            f"nt4_mock_robot binary not found at {mock_bin}; "
            "run without --no-build to compile it first"
        )

    stop_event = threading.Event()
    prev_sigint = signal.getsignal(signal.SIGINT)
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_signal(_signum: int, _frame: object) -> None:
        # Never call print()/I/O inside a signal handler (re-entrant stdout lock).
        stop_event.set()

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)

    sup = ProcessSupervisor(stop_event=stop_event)
    try:
        if args.mock_nt:
            nt_cmd = build_mock_nt_command(mock_bin, args)
            nt_proc = sup.spawn("nt4", _magenta, nt_cmd, cwd=repo_dir)
            if not wait_for_tcp(
                args.nt_port,
                timeout_s=MOCK_NT_READY_TIMEOUT_S,
                proc=nt_proc,
                stop_event=stop_event,
            ):
                if stop_event.is_set():
                    return 0
                raise RuntimeError(f"nt4_mock_robot failed to listen on port {args.nt_port}")

        server_cmd = build_vision_server_command(server_bin, repo_dir, args, extra_args)
        server_proc = sup.spawn("server", _cyan, server_cmd, cwd=repo_dir)
        state_url = f"http://127.0.0.1:{args.port}/api/state"
        if not wait_for_http_ok(
            state_url,
            timeout_s=SERVER_READY_TIMEOUT_S,
            proc=server_proc,
            stop_event=stop_event,
        ):
            if stop_event.is_set():
                return 0
            raise RuntimeError(f"vision_server did not become ready at {state_url}")

        if use_vite:
            assert pnpm_bin is not None
            vite_env = dict(os.environ)
            vite_env["VITE_VISION_SERVER"] = f"http://127.0.0.1:{args.port}"
            vite_cmd = build_vite_command(pnpm_bin, args.ui_port)
            vite_proc = sup.spawn(
                "vite",
                _green,
                vite_cmd,
                cwd=os.path.join(repo_dir, "web"),
                env=vite_env,
            )
            if not wait_for_tcp(
                args.ui_port,
                timeout_s=VITE_READY_TIMEOUT_S,
                proc=vite_proc,
                stop_event=stop_event,
            ):
                if stop_event.is_set():
                    return 0
                raise RuntimeError(f"Vite dev server did not become ready on port {args.ui_port}")

        _say(_bold(_green("Theia ready!")))
        if mode == "sim":
            sim_target, probe_host = _resolve_sim_nt_target(args)
            sim_topic = (
                args.sim_pose_topic.strip()
                if args.sim_pose_topic is not None
                else DEFAULT_SIM_POSE_TOPIC
            )
            if probe_host is not None:
                detected = is_tcp_endpoint_reachable(probe_host, args.nt_port)
                sim_state = (
                    _green("detected")
                    if detected
                    else _yellow("waiting for robot sim to start")
                )
            else:
                sim_state = f"via --nt-team {args.nt_team}"
            _say("  Mode:           sim (robot-driven pose via NT4)")
            _say(f"  NT4 robot sim:  {sim_target} ({sim_state})")
            _say(f"  Sim pose topic: {sim_topic}")
        if use_vite:
            _say(f"  Web UI (HMR):   http://localhost:{args.ui_port}")
            _say(f"  API / Server:   http://localhost:{args.port}")
        else:
            _say(f"  Web UI & API:   http://localhost:{args.port}")
        if args.mock_nt:
            _say(f"  NT4 Mock:       {DEFAULT_SIM_NT_HOST}:{args.nt_port}")
        _say("Press Ctrl-C to stop.")

        return sup.wait_until_exit()
    finally:
        if stop_event.is_set():
            _say("shutting down...")
        sup.shutdown_all()
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)


def cmd_dev(
    args: argparse.Namespace,
    repo_dir: str,
    extra_args: Sequence[str] = (),
) -> int:
    return _run_local(args, repo_dir, is_dev=True, extra_args=extra_args)


def cmd_run(
    args: argparse.Namespace,
    repo_dir: str,
    extra_args: Sequence[str] = (),
) -> int:
    return _run_local(args, repo_dir, is_dev=False, extra_args=extra_args)
