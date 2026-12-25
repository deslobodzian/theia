#!/usr/bin/env python3
"""Unit and integration tests for deploy/vision_agent.py."""

import ast
import http.server
import json
import os
import plistlib
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import vision_agent as agent  # noqa: E402


STDLIB_MODULES = {
    "argparse", "datetime", "grp", "hashlib", "ipaddress", "json", "os",
    "platform", "plistlib", "pwd", "re", "secrets", "shutil", "signal", "stat",
    "struct", "subprocess", "sys", "tempfile", "time", "typing", "urllib",
}


class _StateHandler(http.server.BaseHTTPRequestHandler):
    payload = {}

    def do_GET(self):  # noqa: N802
        if self.path == "/api/state":
            body = json.dumps(self.payload).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def log_message(self, _fmt, *_args):
        pass


def _make_elf_script(path: str, arch: str = "x86_64") -> None:
    """Write a minimal executable stub that passes ELF header check or runs --help."""
    # Note: for real exec + ELF check, copy /bin/true or python3? We test ELF check
    # separately from exec, OR use the real /usr/bin/env / /bin/sh binary when testing exec!
    e_machine = 183 if arch in ("arm64", "aarch64") else 62
    hdr = b"\x7fELF" + b"\x02\x01\x01" + b"\x00" * 9 + struct.pack("<HH", 2, e_machine) + b"\x00" * 16
    with open(path, "wb") as f:
        f.write(hdr)
    os.chmod(path, 0o755)


def _make_macho_stub(path: str, arm64: bool = True) -> None:
    # Apple <mach/machine.h>: CPU_TYPE_ARM64 = 0x0100000c, CPU_TYPE_X86_64 = 0x01000007.
    cputype = 0x0100000c if arm64 else 0x01000007
    hdr = b"\xcf\xfa\xed\xfe" + struct.pack("<I", cputype) + b"\x00" * 24
    with open(path, "wb") as f:
        f.write(hdr)
    os.chmod(path, 0o755)


def _make_fat_macho_stub(path: str, cputypes) -> None:
    buf = bytearray(b"\xca\xfe\xba\xbe" + struct.pack(">I", len(cputypes)))
    for ct in cputypes:
        buf.extend(struct.pack(">IIIII", ct, 0, 0, 0, 0))
    with open(path, "wb") as f:
        f.write(buf)
    os.chmod(path, 0o755)


def _copy_file(src: str, dst: str) -> str:
    shutil.copyfile(src, dst)
    os.chmod(dst, stat.S_IMODE(os.stat(src).st_mode))
    return dst


def _find_native_help_binary() -> str:
    """Return a native compiled binary on this host that exits 0 on --help."""
    for cand in ("/bin/true", "/usr/bin/true", "/bin/ls", "/usr/bin/env"):
        if os.path.isfile(cand):
            real = os.path.realpath(cand)
            with open(real, "rb") as f:
                magic = f.read(4)
            if magic in (b"\x7fELF", b"\xcf\xfa\xed\xfe", b"\xca\xfe\xba\xbe"):
                return real
    raise RuntimeError("no native binary found for test")


# Python 3.10+ stdlib symbols forbidden in Python 3.9 remote agent.
FORBIDDEN_310_PLUS_SYMBOLS = {
    "typing": {
        "Concatenate", "ParamSpec", "ParamSpecArgs", "ParamSpecKwargs",
        "TypeAlias", "TypeGuard", "is_typeddict",
        "Self", "LiteralString", "Never", "Required", "NotRequired", "Unpack",
        "TypeVarTuple", "assert_never", "assert_type", "dataclass_transform",
        "reveal_type", "TypeAliasType", "override", "TypeIs", "ReadOnly",
        "NoDefault",
    },
    "datetime": {"UTC"},
    "sys": {"stdlib_module_names", "exception"},
    "os": {"login_tty", "process_cpu_count"},
    "itertools": {"pairwise", "batched"},
}


def _audit_python39_source(source: str, filename: str = "<test>") -> list:
    """Return list of Python 3.9 compatibility / stdlib-allowlist violations."""
    violations = []
    tree = ast.parse(source, filename=filename)
    imported_mod_aliases = {}

    def _check_bitor_union(expr, context: str) -> None:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                violations.append(f"Python 3.10+ X | Y union forbidden in {context}")
                return

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top not in STDLIB_MODULES:
                    violations.append(f"non-stdlib import {alias.name}")
                imported_mod_aliases[alias.asname or alias.name] = alias.name
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top not in STDLIB_MODULES:
                violations.append(f"non-stdlib import {node.module}")
            forbidden = FORBIDDEN_310_PLUS_SYMBOLS.get(node.module)
            if forbidden:
                for alias in node.names:
                    if alias.name in forbidden:
                        violations.append(
                            f"Python 3.10+ stdlib symbol {node.module}.{alias.name} forbidden"
                        )
        node_name = type(node).__name__
        if node_name == "Match":
            violations.append("Python 3.10+ match syntax forbidden")
        elif node_name == "TryStar":
            violations.append("Python 3.11+ except* syntax forbidden")
        elif node_name == "TypeAlias":
            violations.append("Python 3.12+ type statement (TypeAlias) forbidden")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arg_nodes = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
            if node.args.vararg is not None:
                arg_nodes.append(node.args.vararg)
            if node.args.kwarg is not None:
                arg_nodes.append(node.args.kwarg)
            for arg in arg_nodes:
                if arg.annotation is not None:
                    _check_bitor_union(arg.annotation, f"function arg {arg.arg}")
            if node.returns is not None:
                _check_bitor_union(node.returns, f"function return {node.name}")
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            _check_bitor_union(node.annotation, "AnnAssign annotation")
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in ("isinstance", "issubclass"):
                if len(node.args) >= 2:
                    _check_bitor_union(node.args[1], f"{node.func.id}() type union")
            elif isinstance(node.func, ast.Name) and node.func.id == "zip":
                if any(kw.arg == "strict" for kw in node.keywords):
                    violations.append("Python 3.10+ zip(..., strict=...) forbidden")
        elif isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            mod_name = imported_mod_aliases.get(node.value.id, node.value.id)
            forbidden = FORBIDDEN_310_PLUS_SYMBOLS.get(mod_name)
            if forbidden and node.attr in forbidden:
                violations.append(f"Python 3.10+ stdlib symbol {mod_name}.{node.attr} forbidden")
    return violations


class StdlibAstGateTest(unittest.TestCase):
    def test_python39_stdlib_only(self):
        src_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "vision_agent.py")
        with open(src_path, encoding="utf-8") as f:
            violations = _audit_python39_source(f.read(), filename=src_path)
        self.assertEqual(violations, [], f"vision_agent.py failed Python 3.9 AST gate: {violations}")

    def test_ast_gate_rejects_python310_plus_constructs(self):
        # Always parseable on Python 3.9+ and MUST be caught by _audit_python39_source.
        always_parseable_bad = [
            "x: int | str = 1\n",
            "def f(*args: int | str): pass\n",
            "def f(**kwargs: str | None): pass\n",
            "isinstance(x, int | str)\n",
            "issubclass(c, int | str)\n",
            "from typing import Self\n",
            "from typing import TypeGuard\n",
            "from typing import TypeAlias\n",
            "from datetime import UTC\n",
            "import typing\nx: typing.Self\n",
            "import datetime\nt = datetime.UTC\n",
            "zip([1], [2], strict=True)\n",
        ]
        for snippet in always_parseable_bad:
            violations = _audit_python39_source(snippet)
            self.assertTrue(violations, f"AST gate missed forbidden construct: {snippet!r}")

        # Syntax added in 3.10/3.11/3.12: SyntaxError on older Python, AST violation on newer Python.
        syntax_bad = [
            "match x:\n    case 1: pass\n",
            "try:\n    pass\nexcept* ValueError:\n    pass\n",
            "type MyInt = int\n",
        ]
        for snippet in syntax_bad:
            try:
                violations = _audit_python39_source(snippet)
            except SyntaxError:
                continue
            self.assertTrue(violations, f"AST gate missed forbidden syntax: {snippet!r}")


class ValidationAndParserTest(unittest.TestCase):
    def test_validation_rejects_unsafe_inputs(self):
        with self.assertRaises(ValueError):
            agent.validate_user("root")
        with self.assertRaises(ValueError):
            agent.validate_user("bad;user")
        with self.assertRaises(ValueError):
            agent.validate_prefix("/")
        with self.assertRaises(ValueError):
            agent.validate_prefix("/opt/../etc")
        with self.assertRaises(ValueError):
            agent.validate_interface("-evil")
        with self.assertRaises(ValueError):
            agent.validate_layout_name("../evil.json")
        with self.assertRaises(ValueError):
            agent.validate_sign_identity("--evil")
        self.assertEqual(agent.validate_sign_identity("-"), "-")
        self.assertEqual(agent.validate_sign_identity("Developer ID Application: Team 5687"), "Developer ID Application: Team 5687")
        self.assertEqual(agent.validate_user("outlies"), "outlies")
        self.assertEqual(agent.validate_team(5687), 5687)
        self.assertIsNone(agent.validate_team(None))
        for bad_team in ("5687; id", True, 0, 99999):
            with self.assertRaises(ValueError):
                agent.validate_team(bad_team)
        for fn, bad in (
            (agent.validate_user, "outlies\n"),
            (agent.validate_prefix, "/opt/frc-vision\n"),
            (agent.validate_interface, "Ethernet\n"),
            (agent.validate_hostname, "vision-mini\n"),
            (agent.validate_layout_name, "2026-rebuilt-welded.json\n"),
            (agent.validate_sign_identity, "FRC Vision Local Signer\n"),
            (agent._net_tx_path, "0123456789abcdef\n"),
        ):
            with self.assertRaises(ValueError):
                fn(bad)
        self.assertIsNone(agent.SAFE_PATH_RE.match("/opt/frc-vision\n"))
        self.assertIsNone(agent.BUNDLE_ID_RE.match("20261207-abc\n"))

    def test_parsers(self):
        pm = agent.parse_pmset_g("System-wide power settings:\n autorestart          1\n sleep                0\n powermode            0\n")
        self.assertEqual(pm["autorestart"], "1")
        self.assertEqual(pm["sleep"], "0")
        self.assertEqual(pm["powermode"], "0")

        svcs = agent.parse_network_services("An asterisk (*) denotes disabled.\nEthernet\n*Wi-Fi\n")
        self.assertEqual(svcs, {"Ethernet": "enabled", "Wi-Fi": "disabled"})

        ni = agent.parse_networksetup_getinfo(
            "Manual Configuration\nIP address: 10.56.87.11\nSubnet mask: 255.255.255.0\nRouter: 10.56.87.1\n"
        )
        self.assertEqual(ni, {"mode": "manual", "ip": "10.56.87.11", "mask": "255.255.255.0", "router": "10.56.87.1"})

        cams = agent.parse_camera_profiler("Camera:\n\n    Arducam OV9281 USB Camera:\n\n      Model ID: UVC\n")
        self.assertEqual(cams, ["Arducam OV9281 USB Camera"])

    def test_binary_arch_checks(self):
        with tempfile.TemporaryDirectory() as td:
            macho_arm = os.path.join(td, "arm64")
            macho_x86 = os.path.join(td, "macho_x86")
            fat_uni = os.path.join(td, "fat_uni")
            fat_x86_only = os.path.join(td, "fat_x86")
            elf_x86 = os.path.join(td, "x86")
            _make_macho_stub(macho_arm, arm64=True)
            _make_macho_stub(macho_x86, arm64=False)
            _make_fat_macho_stub(fat_uni, [0x01000007, 0x0100000c])
            _make_fat_macho_stub(fat_x86_only, [0x01000007])
            _make_elf_script(elf_x86, arch="x86_64")

            agent.check_binary_arch(macho_arm, "Darwin", "arm64")
            agent.check_binary_arch(macho_x86, "Darwin", "x86_64")
            agent.check_binary_arch(fat_uni, "Darwin", "arm64")
            agent.check_binary_arch(elf_x86, "Linux", "x86_64")

            with self.assertRaises(RuntimeError):
                agent.check_binary_arch(macho_x86, "Darwin", "arm64")
            with self.assertRaises(RuntimeError):
                agent.check_binary_arch(macho_arm, "Darwin", "x86_64")
            with self.assertRaises(RuntimeError):
                agent.check_binary_arch(fat_x86_only, "Darwin", "arm64")
            with self.assertRaises(RuntimeError):
                agent.check_binary_arch(elf_x86, "Darwin", "arm64")
            with self.assertRaises(RuntimeError):
                agent.check_binary_arch(macho_arm, "Linux", "x86_64")


class SafetyGateHttpTest(unittest.TestCase):
    def setUp(self):
        self.srv = http.server.HTTPServer(("127.0.0.1", 0), _StateHandler)
        self.port = self.srv.server_address[1]
        self.thr = threading.Thread(target=self.srv.serve_forever, daemon=True)
        self.thr.start()

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()

    def test_match_lock_and_unsaved_gate(self):
        fake_rt = {"manager": "launchd-agent", "aqua_session": True, "loaded": True, "running": True, "pid": 1234}
        with mock.patch.object(agent, "service_runtime_state", return_value=fake_rt):
            _StateHandler.payload = {"match_lock": True, "unsaved_changes": False}
            allowed, gate = agent._gate_allowed(self.port, "outlies", force=False)
            self.assertFalse(allowed)
            self.assertEqual(gate["code"], "MATCH_LOCKED")
            allowed_f, _ = agent._gate_allowed(self.port, "outlies", force=True)
            self.assertTrue(allowed_f)

            _StateHandler.payload = {"match_lock": False, "unsaved_changes": True}
            allowed2, gate2 = agent._gate_allowed(self.port, "outlies", force=False)
            self.assertFalse(allowed2)
            self.assertEqual(gate2["code"], "UNSAVED_CHANGES")

            _StateHandler.payload = {"match_lock": False, "unsaved_changes": False}
            allowed3, gate3 = agent._gate_allowed(self.port, "outlies", force=False)
            self.assertTrue(allowed3)
            self.assertEqual(gate3["code"], "UNLOCKED_SAVED")

        # Stopped service is CONFIRMED_SAFE even when HTTP port is down.
        stopped_rt = {"manager": "launchd-agent", "aqua_session": True, "loaded": False, "running": False, "pid": None}
        with mock.patch.object(agent, "service_runtime_state", return_value=stopped_rt):
            allowed_s, gate_s = agent._gate_allowed(1, "outlies", force=False)
            self.assertTrue(allowed_s)
            self.assertEqual(gate_s["code"], "SERVICE_STOPPED")

        # Running service with unreachable HTTP fails closed (UNKNOWN) without --force.
        with mock.patch.object(agent, "service_runtime_state", return_value=fake_rt):
            allowed_u, gate_u = agent._gate_allowed(1, "outlies", force=False)
            self.assertFalse(allowed_u)
            self.assertEqual(gate_u["code"], "HTTP_UNREACHABLE")

    def test_verify_service_rejects_stale_pid_even_with_low_uptime(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = os.path.join(td, "opt", "frc-vision")
            bdir = os.path.join(prefix, "bundles", "b1")
            os.makedirs(bdir)
            with open(os.path.join(bdir, "bundle_manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"bundle_id": "b1"}, f)
            os.symlink(os.path.join("bundles", "b1"), os.path.join(prefix, "current"))

            _StateHandler.payload = {
                "bundle_id": "b1",
                "match_lock": False,
                "system_health": {"process_uptime_s": 1.0},
                "cameras": [{
                    "name": "cam0",
                    "enabled": True,
                    "status": "ok",
                    "os_fault": "none",
                    "frames_captured": 10,
                    "frames_processed": 10,
                }],
                "nt4": {"enabled": True, "connected": True, "resolved_address": "127.0.0.1:5810"},
            }
            stale_rt = {"manager": "launchd-agent", "aqua_session": True, "loaded": True, "running": True, "pid": 555}
            with mock.patch.object(agent, "service_runtime_state", return_value=stale_rt):
                res = agent.verb_verify_service({
                    "prefix": prefix,
                    "user": "outlies",
                    "port": self.port,
                    "expected_bundle_id": "b1",
                    "pre_pid": 555,
                    "timeout_s": 0.3,
                })
                self.assertFalse(res["ok"])
                self.assertIn("old process pid=555", res["error"])

            fresh_rt = {"manager": "launchd-agent", "aqua_session": True, "loaded": True, "running": True, "pid": 777}
            with mock.patch.object(agent, "service_runtime_state", return_value=fresh_rt):
                res_ok = agent.verb_verify_service({
                    "prefix": prefix,
                    "user": "outlies",
                    "port": self.port,
                    "expected_bundle_id": "b1",
                    "pre_pid": 555,
                    "timeout_s": 1.0,
                })
                self.assertTrue(res_ok["ok"], res_ok)


class BundleInstallRollbackCleanTest(unittest.TestCase):
    def test_install_preserves_state_swaps_atomically_rolls_back_and_cleans(self):
        native_bin = _find_native_help_binary()
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            prefix = os.path.join(td, "opt", "frc-vision")
            stage1 = os.path.join(td, "stage1")
            stage2 = os.path.join(td, "stage2")
            stage3 = os.path.join(td, "stage3")
            os.makedirs(home)
            os.makedirs(os.path.join(prefix, "config"), exist_ok=True)
            os.makedirs(os.path.join(prefix, "logs"), exist_ok=True)
            os.makedirs(os.path.join(prefix, "recordings"), exist_ok=True)

            # Live mutable user state that MUST NEVER be touched.
            cfg_file = os.path.join(prefix, "config", "vision_config.json")
            log_file = os.path.join(prefix, "logs", "vision_server.out.log")
            rec_file = os.path.join(prefix, "recordings", "snap.jpg")
            with open(cfg_file, "w", encoding="utf-8") as f:
                f.write('{"calibrated": true}\n')
            with open(log_file, "w", encoding="utf-8") as f:
                f.write("line1\nline2\n")
            with open(rec_file, "wb") as f:
                f.write(b"jpeg-bytes")

            def _prep_stage(sdir: str, tag: str) -> None:
                os.makedirs(os.path.join(sdir, "web", "dist"))
                os.makedirs(os.path.join(sdir, "layouts"))
                _copy_file(native_bin, os.path.join(sdir, "vision_server"))
                with open(os.path.join(sdir, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                    f.write(f"<html>{tag}</html>")
                with open(os.path.join(sdir, "layouts", "2026-rebuilt-welded.json"), "w", encoding="utf-8") as f:
                    f.write('{"tags":[]}')

            _prep_stage(stage1, "v1")
            _prep_stage(stage2, "v2")
            _prep_stage(stage3, "v3")

            def _fake_linux_run(argv, **_kw):
                if argv[0] == "sync":
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                if len(argv) == 2 and argv[1] == "--help":
                    ok = os.path.isfile(argv[0]) and os.access(argv[0], os.X_OK)
                    return mock.MagicMock(returncode=0 if ok else 126, stdout="", stderr="")
                return subprocess.run(
                    argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, timeout=_kw.get("timeout"), check=False,
                )

            stopped_rt = {"manager": "systemd", "aqua_session": True, "loaded": False, "running": False, "pid": None}
            with mock.patch.object(agent, "check_binary_arch", return_value=None), \
                 mock.patch.object(agent, "service_runtime_state", return_value=stopped_rt), \
                 mock.patch.object(agent, "fetch_json", return_value=(None, None, "connection refused")), \
                 mock.patch.object(agent, "run_cmd", side_effect=_fake_linux_run), \
                 mock.patch.dict(os.environ, {
                     "HOME": home,
                     "VISION_HOST_OS_OVERRIDE": "Linux",
                     "VISION_HOME_OVERRIDE": home,
                     "VISION_UID_OVERRIDE": "1000",
                     "VISION_CURRENT_USER_OVERRIDE": "vision",
                 }):
                r1 = agent._install_bundle_from_parts(
                    prefix=prefix, user="vision", port=5999,
                    binary_src=os.path.join(stage1, "vision_server"),
                    web_dist_src=os.path.join(stage1, "web", "dist"),
                    layouts_src_dir=os.path.join(stage1, "layouts"),
                    layout_name="2026-rebuilt-welded.json",
                    nt_team=5687, nt_host="", nt_port=5810,
                    sign_identity="", git_revision="aaaa1111bbbb", git_dirty=False,
                    gpu_apriltags_revision="1234", force=False,
                )
                self.assertTrue(r1["ok"], r1)
                b1 = r1["bundle_id"]
                # Verify bundle is read-only and run.sh carries --nt-team 5687.
                b1_dir = os.path.join(prefix, "bundles", b1)
                self.assertEqual(stat.S_IMODE(os.lstat(b1_dir).st_mode) & 0o222, 0)
                with open(os.path.join(b1_dir, "run.sh"), encoding="utf-8") as f:
                    run_sh = f.read()
                self.assertIn("--nt-team \\\n  5687", run_sh)
                self.assertIn("--unlock-token-file", run_sh)
                self.assertIn(f'"{prefix}/config/vision_config.json"', run_sh)
                tok_file = os.path.join(home, ".config", "frc-vision", "unlock.token")
                self.assertTrue(os.path.isfile(tok_file))
                self.assertEqual(stat.S_IMODE(os.lstat(tok_file).st_mode), 0o600)
                with open(tok_file, encoding="utf-8") as tf:
                    tok_val = tf.read()

                r2 = agent._install_bundle_from_parts(
                    prefix=prefix, user="vision", port=5999,
                    binary_src=os.path.join(stage2, "vision_server"),
                    web_dist_src=os.path.join(stage2, "web", "dist"),
                    layouts_src_dir=os.path.join(stage2, "layouts"),
                    layout_name="2026-rebuilt-welded.json",
                    nt_team=None, nt_host="10.56.87.2", nt_port=5810,
                    sign_identity="", git_revision="cccc2222dddd", git_dirty=False,
                    gpu_apriltags_revision="1234", force=False,
                )
                self.assertTrue(r2["ok"], r2)
                b2 = r2["bundle_id"]
                self.assertEqual(os.readlink(os.path.join(prefix, "current")), os.path.join("bundles", b2))
                self.assertEqual(os.readlink(os.path.join(prefix, "previous")), os.path.join("bundles", b1))
                # Unlock token is preserved across bundle upgrades.
                with open(tok_file, encoding="utf-8") as tf:
                    self.assertEqual(tf.read(), tok_val)

                # Install bundle 3 so we have 3 bundles, then rollback to b2 and test clean --keep 1.
                r3 = agent._install_bundle_from_parts(
                    prefix=prefix, user="vision", port=5999,
                    binary_src=os.path.join(stage3, "vision_server"),
                    web_dist_src=os.path.join(stage3, "web", "dist"),
                    layouts_src_dir=os.path.join(stage3, "layouts"),
                    layout_name="2026-rebuilt-welded.json",
                    nt_team=5687, nt_host="", nt_port=5810,
                    sign_identity="", git_revision="eeee3333ffff", git_dirty=False,
                    gpu_apriltags_revision="1234", force=False,
                )
                self.assertTrue(r3["ok"], r3)
                b3 = r3["bundle_id"]

                # Missing web/dist fails without changing current.
                bad = agent._install_bundle_from_parts(
                    prefix=prefix, user="vision", port=5999,
                    binary_src=os.path.join(stage3, "vision_server"),
                    web_dist_src=td,
                    layouts_src_dir=os.path.join(stage3, "layouts"),
                    layout_name="2026-rebuilt-welded.json",
                    nt_team=5687, nt_host="", nt_port=5810,
                    sign_identity="", git_revision="deadbeef", git_dirty=False,
                    gpu_apriltags_revision="1234", force=False,
                )
                self.assertFalse(bad["ok"])
                self.assertEqual(os.readlink(os.path.join(prefix, "current")), os.path.join("bundles", b3))

                # Rollback swaps current (b3) <-> previous (b2).
                rb = agent.verb_rollback({"prefix": prefix, "user": "vision", "port": 5999})
                self.assertTrue(rb["ok"], rb)
                self.assertEqual(os.readlink(os.path.join(prefix, "current")), os.path.join("bundles", b2))
                self.assertEqual(os.readlink(os.path.join(prefix, "previous")), os.path.join("bundles", b3))

                # Clean --keep 1 removes only b1 (b2=current and b3=previous are protected).
                cl = agent.verb_clean({"prefix": prefix, "keep": 1, "apply": True})
                self.assertTrue(cl["ok"], cl)
                self.assertFalse(os.path.exists(b1_dir))
                self.assertTrue(os.path.isdir(os.path.join(prefix, "bundles", b2)))
                self.assertTrue(os.path.isdir(os.path.join(prefix, "bundles", b3)))

                # Mutable config, logs, and recordings are completely untouched!
                with open(cfg_file, encoding="utf-8") as f:
                    self.assertEqual(f.read(), '{"calibrated": true}\n')
                with open(log_file, encoding="utf-8") as f:
                    self.assertEqual(f.read(), "line1\nline2\n")
                with open(rec_file, "rb") as f:
                    self.assertEqual(f.read(), b"jpeg-bytes")

                # Logs verb reads them cleanly.
                lg = agent.verb_logs({"prefix": prefix, "lines": 10})
                self.assertTrue(lg["ok"])
                self.assertIn("line2", lg["files"]["vision_server.out.log"])


class MacosLaunchAgentAndWifiGuardTest(unittest.TestCase):
    def test_aqua_plist_written_and_inactive_session_fails_loudly(self):
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            os.makedirs(home)
            prefix = os.path.join(td, "opt", "frc-vision")
            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_HOME_OVERRIDE": home,
                "VISION_UID_OVERRIDE": "501",
            }), mock.patch.object(agent, "run_cmd") as m_run, \
                mock.patch.object(agent, "_gate_allowed", return_value=(True, {"runtime": {"pid": None}})):
                # launchctl print gui/501 fails -> Aqua session not logged in.
                m_run.return_value = mock.MagicMock(returncode=1, stdout="", stderr="not found")
                res = agent.verb_gate_and_restart({
                    "prefix": prefix, "user": "outlies", "port": 5805, "enable_boot": True,
                })
                self.assertFalse(res["ok"])
                self.assertFalse(res["aqua_session_active"])
                self.assertIn("Auto-Login", res["error"])
                plist_path = os.path.join(home, "Library", "LaunchAgents", "com.frc.vision.plist")
                self.assertTrue(os.path.isfile(plist_path))
                with open(plist_path, "rb") as f:
                    pl = plistlib.load(f)
                self.assertEqual(pl["LimitLoadToSessionType"], "Aqua")
                self.assertEqual(pl["AssociatedBundleIdentifiers"], ["com.frc.vision.server"])
                self.assertEqual(pl["ProgramArguments"], [f"{prefix}/current/run.sh"])
                self.assertTrue(pl["KeepAlive"])

                # Reference LaunchAgent template must stay synchronized per Apple TN3179.
                ref_plist_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "com.frc.vision.plist")
                with open(ref_plist_path, "rb") as rf:
                    ref_pl = plistlib.load(rf)
                self.assertEqual(ref_pl["AssociatedBundleIdentifiers"], ["com.frc.vision.server"])

    def test_wifi_ssh_guard_refuses_disabling_active_wifi(self):
        with mock.patch.object(agent, "run_cmd") as m_run:
            m_run.return_value = mock.MagicMock(returncode=0, stdout="10.0.0.253\n", stderr="")
            req = {"competition_radios_off": True, "ssh_connection": "10.0.0.10 51234 10.0.0.253 22"}
            err = agent._mac_apply_radios(req, {"wifi_dev": "en0"})
            self.assertIsNotNone(err)
            self.assertIn("refusing to disable Wi-Fi", err)

    def test_codesign_never_uses_timestamp_and_embeds_camera_entitlement(self):
        captured_ent = {}

        def _fake_codesign(argv, **_kw):
            if argv[0] == "codesign" and "--entitlements" in argv:
                ent_file = argv[argv.index("--entitlements") + 1]
                with open(ent_file, "rb") as ef:
                    captured_ent.update(plistlib.load(ef))
            return mock.MagicMock(returncode=0, stdout="", stderr="")

        with mock.patch.dict(os.environ, {"VISION_HOST_OS_OVERRIDE": "Darwin"}), \
             mock.patch.object(agent.shutil, "which", return_value="/usr/bin/codesign"), \
             mock.patch.object(agent, "run_cmd", side_effect=_fake_codesign) as m_run:
            err, used = agent._codesign_macos_binary("/tmp/vision_server", "Developer ID Application: Team")
            self.assertIsNone(err)
            self.assertEqual(used, "Developer ID Application: Team")
            sign_argv = m_run.call_args_list[0][0][0]
            self.assertNotIn("--timestamp", sign_argv)
            self.assertIn("--entitlements", sign_argv)
            self.assertTrue(captured_ent.get("com.apple.security.device.camera"))

    def test_launchagent_restart_avoids_bootout_race_when_already_loaded(self):
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            prefix = os.path.join(td, "opt", "frc-vision")
            plist_dir = os.path.join(home, "Library", "LaunchAgents")
            os.makedirs(plist_dir)
            with open(os.path.join(plist_dir, "com.frc.vision.plist"), "wb") as f:
                plistlib.dump(agent._build_macos_launch_agent_plist(prefix), f, fmt=plistlib.FMT_XML, sort_keys=True)
            seen_cmds = []

            def _fake_launchctl(argv, **_kw):
                seen_cmds.append(argv)
                return mock.MagicMock(returncode=0, stdout="state = running\npid = 900\n", stderr="")

            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_HOME_OVERRIDE": home,
                "VISION_UID_OVERRIDE": "501",
            }), mock.patch.object(agent, "run_cmd", side_effect=_fake_launchctl), \
                mock.patch.object(agent, "_gate_allowed", return_value=(True, {"runtime": {"pid": 900}})):
                res = agent.verb_gate_and_restart({
                    "prefix": prefix,
                    "user": "outlies",
                    "port": 5805,
                    "enable_boot": False,
                })
                self.assertTrue(res["ok"], res)
                self.assertIn(["launchctl", "kickstart", "-k", "gui/501/com.frc.vision"], seen_cmds)
                self.assertFalse(any(c[1] == "bootout" for c in seen_cmds))

    def test_launchagent_hands_over_conflicting_talos_agent_without_sudo(self):
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            prefix = os.path.join(td, "opt", "frc-vision")
            plist_dir = os.path.join(home, "Library", "LaunchAgents")
            os.makedirs(plist_dir)
            with open(os.path.join(plist_dir, "org.talos.robot.plist"), "w", encoding="utf-8") as f:
                f.write("<plist/>\n")
            seen_cmds = []
            state = {"talos_loaded": True}

            def _fake_launchctl(argv, **_kw):
                seen_cmds.append(list(argv))
                if argv == ["launchctl", "print", "gui/501"]:
                    return mock.MagicMock(returncode=0, stdout="gui/501 = {}\n", stderr="")
                if argv == ["launchctl", "print", "gui/501/org.talos.robot"]:
                    return mock.MagicMock(
                        returncode=0 if state["talos_loaded"] else 113,
                        stdout="state = running\n" if state["talos_loaded"] else "",
                        stderr="",
                    )
                if argv == ["launchctl", "bootout", "gui/501/org.talos.robot"]:
                    state["talos_loaded"] = False
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                if argv == ["launchctl", "print", "gui/501/com.frc.vision"]:
                    return mock.MagicMock(returncode=113, stdout="", stderr="")
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_HOME_OVERRIDE": home,
                "VISION_UID_OVERRIDE": "501",
            }), mock.patch.object(agent, "run_cmd", side_effect=_fake_launchctl), \
                mock.patch.object(agent.time, "sleep"), \
                mock.patch.object(agent, "_gate_allowed", return_value=(True, {"runtime": {"pid": None}})):
                res = agent.verb_gate_and_restart({
                    "prefix": prefix,
                    "user": "outliers",
                    "port": 5805,
                    "enable_boot": True,
                })
                self.assertTrue(res["ok"], res)
                self.assertIn(["launchctl", "disable", "gui/501/org.talos.robot"], seen_cmds)
                self.assertIn(["launchctl", "bootout", "gui/501/org.talos.robot"], seen_cmds)
                self.assertIn(["launchctl", "enable", "gui/501/com.frc.vision"], seen_cmds)
                self.assertFalse(any(c[0] == "sudo" for c in seen_cmds), seen_cmds)

    def test_launchagent_rewrites_outdated_plist_even_without_enable_boot(self):
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            prefix = os.path.join(td, "opt", "frc-vision")
            plist_dir = os.path.join(home, "Library", "LaunchAgents")
            os.makedirs(plist_dir)
            plist_path = os.path.join(plist_dir, "com.frc.vision.plist")
            # Simulate a pre-TN3179 LaunchAgent plist missing AssociatedBundleIdentifiers.
            stale_plist = agent._build_macos_launch_agent_plist(prefix)
            stale_plist.pop("AssociatedBundleIdentifiers")
            with open(plist_path, "wb") as f:
                plistlib.dump(stale_plist, f, fmt=plistlib.FMT_XML, sort_keys=True)
            self.assertTrue(agent._macos_launch_agent_needs_update(plist_path, prefix))

            seen_cmds = []
            state = {"booted_out": False}

            def _fake_launchctl(argv, **_kw):
                seen_cmds.append(argv)
                if argv == ["launchctl", "print", "gui/501"]:
                    return mock.MagicMock(returncode=0, stdout="gui/501 = {\n", stderr="")
                if argv == ["launchctl", "bootout", "gui/501/com.frc.vision"]:
                    state["booted_out"] = True
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                if argv == ["launchctl", "print", "gui/501/com.frc.vision"]:
                    if state["booted_out"]:
                        return mock.MagicMock(returncode=113, stdout="", stderr="Could not find service")
                    return mock.MagicMock(returncode=0, stdout="state = running\npid = 900\n", stderr="")
                if argv[:2] == ["launchctl", "bootstrap"]:
                    state["booted_out"] = False
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                return mock.MagicMock(returncode=0, stdout="state = running\npid = 901\n", stderr="")

            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_HOME_OVERRIDE": home,
                "VISION_UID_OVERRIDE": "501",
                "VISION_CURRENT_USER_OVERRIDE": "outlies",
            }), mock.patch.object(agent, "run_cmd", side_effect=_fake_launchctl), \
                mock.patch.object(agent, "_gate_allowed", return_value=(True, {"runtime": {"pid": 900}})), \
                mock.patch.object(agent.time, "sleep", return_value=None):
                res = agent.verb_gate_and_restart({
                    "prefix": prefix,
                    "user": "outlies",
                    "port": 5805,
                    "enable_boot": False,
                })
                self.assertTrue(res["ok"], res)
                self.assertFalse(agent._macos_launch_agent_needs_update(plist_path, prefix))
                with open(plist_path, "rb") as f:
                    reloaded = plistlib.load(f)
                self.assertEqual(reloaded["AssociatedBundleIdentifiers"], ["com.frc.vision.server"])
                self.assertIn(["launchctl", "bootout", "gui/501/com.frc.vision"], seen_cmds)
                self.assertIn(["launchctl", "bootstrap", "gui/501", plist_path], seen_cmds)
                self.assertNotIn(["launchctl", "kickstart", "-k", "gui/501/com.frc.vision"], seen_cmds)

    def test_launchagent_enable_boot_waits_for_bootout_before_bootstrap(self):
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            os.makedirs(home)
            seen_cmds = []
            state = {"print_calls": 0}

            def _fake_launchctl(argv, **_kw):
                seen_cmds.append(argv)
                if argv == ["launchctl", "print", "gui/501"]:
                    return mock.MagicMock(returncode=0, stdout="gui/501\n", stderr="")
                if argv == ["launchctl", "print", "gui/501/com.frc.vision"]:
                    state["print_calls"] += 1
                    # Call 1: loaded before bootout; Call 2: still tearing down;
                    # Call 3: unloaded; Call 4 (post-bootstrap): running with pid.
                    if state["print_calls"] in (1, 2):
                        return mock.MagicMock(returncode=0, stdout="state = running\npid = 900\n", stderr="")
                    if state["print_calls"] == 3:
                        return mock.MagicMock(returncode=113, stdout="", stderr="not found")
                    return mock.MagicMock(returncode=0, stdout="state = running\npid = 901\n", stderr="")
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_HOME_OVERRIDE": home,
                "VISION_UID_OVERRIDE": "501",
            }), mock.patch.object(agent, "run_cmd", side_effect=_fake_launchctl), \
                mock.patch.object(agent, "_gate_allowed", return_value=(True, {"runtime": {"pid": 900}})), \
                mock.patch.object(agent.time, "sleep", return_value=None):
                res = agent.verb_gate_and_restart({
                    "prefix": os.path.join(td, "opt", "frc-vision"),
                    "user": "outlies",
                    "port": 5805,
                    "enable_boot": True,
                })
                self.assertTrue(res["ok"], res)
                ops = [c[1] for c in seen_cmds]
                self.assertIn("bootout", ops)
                self.assertIn("bootstrap", ops)
                self.assertLess(ops.index("bootout"), ops.index("bootstrap"))
                # RunAtLoad already spawned pid 901, so kickstart -k is NOT called.
                self.assertNotIn("kickstart", ops)

    def test_radios_off_surfaces_error_when_blueutil_absent_and_bt_on(self):
        def _fake_cmd(argv, **_kw):
            if argv[:2] == ["system_profiler", "SPBluetoothDataType"]:
                return mock.MagicMock(returncode=0, stdout="Bluetooth:\n  Controller:\n    State: On\n", stderr="")
            return mock.MagicMock(returncode=0, stdout="", stderr="")

        with mock.patch.object(agent.shutil, "which", return_value=None), \
             mock.patch.object(agent, "run_cmd", side_effect=_fake_cmd):
            err = agent._mac_apply_radios({"competition_radios_off": True}, {"wifi_dev": ""})
            self.assertIsNotNone(err)
            self.assertIn("Bluetooth is On", err)
            self.assertIn("blueutil", err)

    def test_network_transaction_confirm_rejects_mismatch_and_timer_rolls_back(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as home:
            old_dir = agent.NET_TX_DIR
            agent.NET_TX_DIR = td
            try:
                tx_id = "abcdef0123456789"
                state = {"mode": "Manual Configuration", "ip": "10.56.87.11", "host": "vision-mini"}
                restored_cmds = []

                def _fake_cmd(argv, **_kw):
                    restored_cmds.append(argv)
                    if argv[:2] == ["networksetup", "-listallnetworkservices"]:
                        return mock.MagicMock(returncode=0, stdout="Ethernet\n", stderr="")
                    if argv[:2] == ["networksetup", "-getinfo"]:
                        return mock.MagicMock(
                            returncode=0,
                            stdout=f"{state['mode']}\nIP address: {state['ip']}\nSubnet mask: 255.255.255.0\nRouter: 10.56.87.1\n",
                            stderr="",
                        )
                    if argv[:2] == ["scutil", "--get"]:
                        return mock.MagicMock(returncode=0, stdout=f"{state['host']}\n", stderr="")
                    return mock.MagicMock(returncode=0, stdout="", stderr="")

                with mock.patch.dict(os.environ, {
                    "VISION_HOST_OS_OVERRIDE": "Darwin",
                    "VISION_HOME_OVERRIDE": home,
                    "VISION_CURRENT_USER_OVERRIDE": "outlies",
                }), mock.patch.object(agent, "run_cmd", side_effect=_fake_cmd):
                    state["host"] = "old-host"
                    ap = agent.verb_apply_network({
                        "user": "outlies",
                        "interface": "Ethernet",
                        "ip": "10.56.87.11",
                        "mask": "255.255.255.0",
                        "router": "10.56.87.1",
                        "hostname": "vision-mini",
                        "tx_id": tx_id,
                        "apply_delay_s": 0,
                        "no_rollback_timer": True,
                    })
                    self.assertTrue(ap["ok"], ap)
                    self.assertEqual(stat.S_IMODE(os.lstat(td).st_mode), 0o700)
                    # .pending lives in NET_TX_DIR without ack_path; .ack lives in user home cache.
                    with open(agent._net_tx_path(tx_id), encoding="utf-8") as tf:
                        tok_json = json.load(tf)
                    self.assertEqual(tok_json["user"], "outlies")
                    self.assertNotIn("ack_path", tok_json)
                    # Rejects wrong hostname.
                    cf_bad_host = agent.verb_confirm_network({
                        "tx_id": tx_id, "interface": "Ethernet", "ip": "10.56.87.11", "hostname": "vision-mini",
                    })
                    self.assertFalse(cf_bad_host["confirmed"])
                    # Rejects DHCP mode even if IP matches.
                    state["host"] = "vision-mini"
                    state["mode"] = "DHCP Configuration"
                    cf_dhcp = agent.verb_confirm_network({
                        "tx_id": tx_id, "interface": "Ethernet", "ip": "10.56.87.11", "hostname": "vision-mini",
                    })
                    self.assertFalse(cf_dhcp["confirmed"])
                    # Succeeds once manual IP + hostname both match.
                    state["mode"] = "Manual Configuration"
                    cf = agent.verb_confirm_network({
                        "tx_id": tx_id, "interface": "Ethernet", "ip": "10.56.87.11", "hostname": "vision-mini",
                    })
                    self.assertTrue(cf["ok"], cf)
                    self.assertTrue(cf["confirmed"])
                    ack_path = agent._net_ack_path(tx_id, "outlies")
                    self.assertTrue(ack_path.startswith(os.path.join(home, ".cache", "frc-vision", "net_ack")))
                    self.assertFalse(os.path.exists(os.path.join(td, f"frc_vision_net_tx_{tx_id}.ack")))
                    self.assertTrue(agent._tx_is_confirmed(agent._net_tx_path(tx_id), ack_path, tx_id, user="outlies"))

                    # Unconfirmed transaction rolls back automatically when timer expires.
                    tx2 = "1122334455667788"
                    state["mode"] = "DHCP Configuration"
                    state["ip"] = "10.0.0.253"
                    state["host"] = "orig-mini"
                    ap2 = agent.verb_apply_network({
                        "user": "outlies",
                        "interface": "Ethernet",
                        "ip": "10.56.87.11",
                        "mask": "255.255.255.0",
                        "router": "10.56.87.1",
                        "hostname": "vision-mini",
                        "tx_id": tx2,
                        "apply_delay_s": 0,
                        "no_rollback_timer": True,
                    })
                    self.assertTrue(ap2["ok"], ap2)
                    restored_cmds.clear()
                    rc_timer = agent._run_rollback_timer(agent._net_tx_path(tx2), 0)
                    self.assertEqual(rc_timer, 0)
                    self.assertIn(["networksetup", "-setdhcp", "Ethernet"], restored_cmds)
                    self.assertIn(["scutil", "--set", "HostName", "orig-mini"], restored_cmds)
                    self.assertFalse(os.path.exists(agent._net_tx_path(tx2)))
            finally:
                agent.NET_TX_DIR = old_dir

    def test_unknown_prior_mode_restores_dhcp_and_reboot_recovery_rolls_back(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as home:
            old_dir = agent.NET_TX_DIR
            agent.NET_TX_DIR = td
            try:
                cmds = []

                def _fake_cmd(argv, **_kw):
                    cmds.append(argv)
                    return mock.MagicMock(returncode=0, stdout="", stderr="")

                with mock.patch.object(agent, "run_cmd", side_effect=_fake_cmd):
                    ok_r = agent._restore_network_state(
                        "Ethernet",
                        {"mode": "unknown", "ip": None, "mask": None, "router": None},
                        {"HostName": "orig-mini"},
                    )
                    self.assertTrue(ok_r)
                    self.assertIn(["networksetup", "-setdhcp", "Ethernet"], cmds)
                    self.assertIn(["scutil", "--set", "HostName", "orig-mini"], cmds)

                cmds.clear()
                tx_id = "deadbeef00112233"
                tpath = agent._net_tx_path(tx_id)
                with mock.patch.dict(os.environ, {"VISION_HOME_OVERRIDE": home}):
                    apath = agent._net_ack_path(tx_id, "outlies")
                    os.makedirs(os.path.dirname(apath), mode=0o700, exist_ok=True)
                    with open(apath, "w", encoding="utf-8") as f:
                        f.write("")
                    with open(tpath, "w", encoding="utf-8") as f:
                        json.dump({
                            "tx_id": tx_id,
                            "user": "outlies",
                            "iface": "Ethernet",
                            "prev_net": {"mode": "unknown"},
                            "prev_host": {"LocalHostName": "orig-mini"},
                            "created_at": time.time() - 5.0,
                            "expires_at": time.time() + 40.0,
                        }, f)
                    os.chmod(tpath, 0o600)
                    with mock.patch.object(agent, "run_cmd", side_effect=_fake_cmd):
                        actions = agent.recover_pending_network_transactions(tx_dir=td, assume_boot=True)
                self.assertEqual(actions, [{"tx_id": tx_id, "action": "rolled_back"}])
                self.assertIn(["networksetup", "-setdhcp", "Ethernet"], cmds)
                self.assertFalse(os.path.exists(tpath))
                self.assertFalse(os.path.exists(apath))
            finally:
                agent.NET_TX_DIR = old_dir


class MacosAppBundleSigningAndVerifyTest(unittest.TestCase):
    def test_darwin_app_bundle_layout_info_plist_codesign_and_rollback(self):
        native_bin = _find_native_help_binary()
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            prefix = os.path.join(td, "opt", "frc-vision")
            stage1 = os.path.join(td, "stage1")
            stage2 = os.path.join(td, "stage2")
            for sdir, tag in ((stage1, "v1"), (stage2, "v2")):
                os.makedirs(os.path.join(sdir, "web", "dist"))
                os.makedirs(os.path.join(sdir, "layouts"))
                _copy_file(native_bin, os.path.join(sdir, "vision_server"))
                with open(os.path.join(sdir, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                    f.write(f"<html>{tag}</html>")
                with open(os.path.join(sdir, "layouts", "2026-rebuilt-welded.json"), "w", encoding="utf-8") as f:
                    f.write('{"tags":[]}')

            codesign_calls = []
            captured_ent = {}

            def _fake_run(argv, **_kw):
                if argv[0] == "codesign":
                    codesign_calls.append(list(argv))
                    if "--entitlements" in argv:
                        ent_file = argv[argv.index("--entitlements") + 1]
                        with open(ent_file, "rb") as ef:
                            captured_ent.update(plistlib.load(ef))
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                if argv[0] == "sync":
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                if argv[1:] == ["--help"]:
                    ok = os.path.isfile(argv[0]) and os.access(argv[0], os.X_OK)
                    return mock.MagicMock(returncode=0 if ok else 126, stdout="", stderr="")
                return subprocess.run(
                    argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                    text=True, timeout=_kw.get("timeout"), check=False,
                )

            stopped_rt = {"manager": "launchd-agent", "aqua_session": True, "loaded": False, "running": False, "pid": None}
            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_HOME_OVERRIDE": home,
                "VISION_UID_OVERRIDE": "501",
                "VISION_CURRENT_USER_OVERRIDE": "vision",
            }), mock.patch.object(agent, "check_binary_arch", return_value=None), \
                mock.patch.object(agent, "service_runtime_state", return_value=stopped_rt), \
                mock.patch.object(agent, "fetch_json", return_value=(None, None, "connection refused")), \
                mock.patch.object(agent.shutil, "which", return_value="/usr/bin/codesign"), \
                mock.patch.object(agent, "run_cmd", side_effect=_fake_run):

                r1 = agent._install_bundle_from_parts(
                    prefix=prefix, user="vision", port=5805,
                    binary_src=os.path.join(stage1, "vision_server"),
                    web_dist_src=os.path.join(stage1, "web", "dist"),
                    layouts_src_dir=os.path.join(stage1, "layouts"),
                    layout_name="2026-rebuilt-welded.json",
                    nt_team=5687, nt_host="", nt_port=5810,
                    sign_identity="FRC Vision Local Signer",
                    git_revision="1111aaaa2222", git_dirty=False,
                    gpu_apriltags_revision="abcd", force=False,
                )
                self.assertTrue(r1["ok"], r1)
                b1 = r1["bundle_id"]
                b1_dir = os.path.join(prefix, "bundles", b1)
                payload1 = os.path.join(b1_dir, "app_payload")
                canonical_app = os.path.join(prefix, "FRCVisionServer.app")
                # Archived payload lives under app_payload/ (NOT FRCVisionServer.app) so
                # LaunchServices/nehelper never sees duplicate .app bundles.
                self.assertFalse(os.path.lexists(os.path.join(b1_dir, "FRCVisionServer.app")))
                self.assertTrue(os.path.isdir(payload1) and not os.path.islink(payload1))
                self.assertTrue(os.path.isdir(canonical_app) and not os.path.islink(canonical_app))
                self.assertTrue(os.path.isfile(os.path.join(canonical_app, "Contents", "MacOS", "vision_server")))
                self.assertTrue(os.path.isfile(os.path.join(canonical_app, "Contents", "Resources", "web", "dist", "index.html")))
                self.assertTrue(os.path.isfile(os.path.join(canonical_app, "Contents", "Resources", "layouts", "2026-rebuilt-welded.json")))
                self.assertTrue(os.path.isfile(os.path.join(payload1, "Contents", "MacOS", "vision_server")))
                with open(os.path.join(canonical_app, "Contents", "Info.plist"), "rb") as pf:
                    pl = plistlib.load(pf)
                self.assertEqual(pl["CFBundleDevelopmentRegion"], "en")
                self.assertEqual(pl["CFBundleIdentifier"], "com.frc.vision.server")
                self.assertEqual(pl["CFBundleName"], "FRCVisionServer")
                self.assertEqual(pl["CFBundlePackageType"], "APPL")
                self.assertEqual(pl["CFBundleExecutable"], "vision_server")
                self.assertEqual(pl["CFBundleInfoDictionaryVersion"], "6.0")
                self.assertEqual(pl["CFBundleShortVersionString"], "1.1.0")
                self.assertEqual(pl["CFBundleVersion"], b1)
                self.assertIn("AprilTag", pl["NSCameraUsageDescription"])
                self.assertEqual(
                    pl["NSLocalNetworkUsageDescription"],
                    "Theia connects to the FRC roboRIO over NetworkTables 4 and serves the local vision dashboard.",
                )

                # Verify codesign ran on staging .app with --deep, --options runtime, --strict verify, no --timestamp.
                sign_argv = codesign_calls[0]
                verify_argv = codesign_calls[1]
                self.assertIn("--deep", sign_argv)
                self.assertIn("runtime", sign_argv)
                self.assertNotIn("--timestamp", sign_argv)
                self.assertTrue(
                    os.path.basename(sign_argv[-1]).startswith(".FRCVisionServer.app.staging."),
                    sign_argv[-1],
                )
                self.assertEqual(os.path.dirname(sign_argv[-1]), prefix)
                self.assertTrue(captured_ent.get("com.apple.security.device.camera"))
                self.assertIn("--deep", verify_argv)
                self.assertIn("--strict", verify_argv)

                # Verify run.sh launches fixed canonical <prefix>/FRCVisionServer.app paths.
                with open(os.path.join(b1_dir, "run.sh"), encoding="utf-8") as rf:
                    run_sh = rf.read()
                self.assertIn(f'export VISION_BUNDLE_ID="{b1}"', run_sh)
                self.assertNotIn("VISION_BINARY_SHA256", run_sh)
                self.assertIn(f'"{canonical_app}/Contents/MacOS/vision_server"', run_sh)
                self.assertIn(f'"{canonical_app}/Contents/Resources/web/dist"', run_sh)
                self.assertIn(f'"{canonical_app}/Contents/Resources/layouts/2026-rebuilt-welded.json"', run_sh)
                self.assertNotIn("$DIR/FRCVisionServer.app", run_sh)

                # Install second bundle (ad-hoc "-") and verify canonical directory swaps cleanly
                # with still only ONE .app anywhere under prefix, and rollback restores b1.
                codesign_calls.clear()
                r2 = agent._install_bundle_from_parts(
                    prefix=prefix, user="vision", port=5805,
                    binary_src=os.path.join(stage2, "vision_server"),
                    web_dist_src=os.path.join(stage2, "web", "dist"),
                    layouts_src_dir=os.path.join(stage2, "layouts"),
                    layout_name="2026-rebuilt-welded.json",
                    nt_team=5687, nt_host="", nt_port=5810,
                    sign_identity="-",
                    git_revision="3333bbbb4444", git_dirty=False,
                    gpu_apriltags_revision="abcd", force=False,
                )
                self.assertTrue(r2["ok"], r2)
                b2 = r2["bundle_id"]
                self.assertIn("--identifier", codesign_calls[0])
                self.assertIn("com.frc.vision.server", codesign_calls[0])
                self.assertEqual(os.readlink(os.path.join(prefix, "current")), os.path.join("bundles", b2))
                self.assertTrue(os.path.isdir(canonical_app) and not os.path.islink(canonical_app))
                with open(os.path.join(canonical_app, "Contents", "Info.plist"), "rb") as pf:
                    self.assertEqual(plistlib.load(pf)["CFBundleVersion"], b2)
                with open(os.path.join(canonical_app, "Contents", "Resources", "web", "dist", "index.html"), encoding="utf-8") as wf:
                    self.assertEqual(wf.read(), "<html>v2</html>")
                found_apps = [
                    os.path.join(dp, dn)
                    for dp, dns, _ in os.walk(prefix)
                    for dn in dns
                    if dn.endswith(".app")
                ]
                self.assertEqual(found_apps, [canonical_app])

                rb = agent.verb_rollback({"prefix": prefix, "user": "vision", "port": 5805})
                self.assertTrue(rb["ok"], rb)
                self.assertEqual(os.readlink(os.path.join(prefix, "current")), os.path.join("bundles", b1))
                self.assertTrue(os.path.isdir(canonical_app) and not os.path.islink(canonical_app))
                with open(os.path.join(canonical_app, "Contents", "Info.plist"), "rb") as pf:
                    self.assertEqual(plistlib.load(pf)["CFBundleVersion"], b1)
                with open(os.path.join(canonical_app, "Contents", "Resources", "web", "dist", "index.html"), encoding="utf-8") as wf:
                    self.assertEqual(wf.read(), "<html>v1</html>")

    def test_darwin_install_migrates_legacy_symlink_and_duplicate_apps_and_rolls_back(self):
        native_bin = _find_native_help_binary()
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            prefix = os.path.join(td, "opt", "frc-vision")
            stage_new = os.path.join(td, "stage_new")
            os.makedirs(home)
            os.makedirs(os.path.join(stage_new, "web", "dist"))
            os.makedirs(os.path.join(stage_new, "layouts"))
            _copy_file(native_bin, os.path.join(stage_new, "vision_server"))
            with open(os.path.join(stage_new, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                f.write("<html>new</html>")
            with open(os.path.join(stage_new, "layouts", "2026-rebuilt-welded.json"), "w", encoding="utf-8") as f:
                f.write('{"tags":[]}')

            # Build two pre-existing read-only legacy bundles containing duplicate FRCVisionServer.app dirs.
            for legacy_id in ("legacy1", "legacy2"):
                bdir = os.path.join(prefix, "bundles", legacy_id)
                lapp = os.path.join(bdir, "FRCVisionServer.app")
                os.makedirs(os.path.join(lapp, "Contents", "MacOS"))
                os.makedirs(os.path.join(lapp, "Contents", "Resources", "web", "dist"))
                _copy_file(native_bin, os.path.join(lapp, "Contents", "MacOS", "vision_server"))
                with open(os.path.join(lapp, "Contents", "Resources", "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                    f.write(f"<html>{legacy_id}</html>")
                with open(os.path.join(lapp, "Contents", "Info.plist"), "wb") as pf:
                    plistlib.dump(agent._build_bundle_info_plist(legacy_id), pf, fmt=plistlib.FMT_XML, sort_keys=True)
                with open(os.path.join(bdir, "run.sh"), "w", encoding="utf-8") as rf:
                    rf.write(
                        '#!/usr/bin/env bash\n'
                        'exec "$DIR/FRCVisionServer.app/Contents/MacOS/vision_server" '
                        '--web-dir "$DIR/FRCVisionServer.app/Contents/Resources/web/dist"\n'
                    )
                os.chmod(os.path.join(bdir, "run.sh"), 0o755)
                with open(os.path.join(bdir, "bundle_manifest.json"), "w", encoding="utf-8") as mf:
                    json.dump({"bundle_id": legacy_id}, mf)
                agent._make_readonly_tree(bdir)

            os.symlink(os.path.join("bundles", "legacy1"), os.path.join(prefix, "current"))
            os.symlink(os.path.join("current", "FRCVisionServer.app"), os.path.join(prefix, "FRCVisionServer.app"))

            def _fake_run(argv, **_kw):
                if argv[0] in ("codesign", "sync"):
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                if argv[1:] == ["--help"]:
                    ok = os.path.isfile(argv[0]) and os.access(argv[0], os.X_OK)
                    return mock.MagicMock(returncode=0 if ok else 126, stdout="", stderr="")
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_HOME_OVERRIDE": home,
                "VISION_UID_OVERRIDE": "501",
                "VISION_CURRENT_USER_OVERRIDE": "vision",
            }), mock.patch.object(agent, "check_binary_arch", return_value=None), \
                mock.patch.object(agent, "_gate_allowed", return_value=(True, {"classification": "CONFIRMED_SAFE", "code": "OK"})), \
                mock.patch.object(agent.shutil, "which", return_value="/usr/bin/codesign"), \
                mock.patch.object(agent, "run_cmd", side_effect=_fake_run):

                res = agent._install_bundle_from_parts(
                    prefix=prefix, user="vision", port=5805,
                    binary_src=os.path.join(stage_new, "vision_server"),
                    web_dist_src=os.path.join(stage_new, "web", "dist"),
                    layouts_src_dir=os.path.join(stage_new, "layouts"),
                    layout_name="2026-rebuilt-welded.json",
                    nt_team=5687, nt_host="", nt_port=5810,
                    sign_identity="-", git_revision="9999eeee8888",
                    git_dirty=False, gpu_apriltags_revision="abcd", force=False,
                )
                self.assertTrue(res["ok"], res)
                canonical_app = os.path.join(prefix, "FRCVisionServer.app")
                self.assertTrue(os.path.isdir(canonical_app) and not os.path.islink(canonical_app))
                # Legacy bundles must have had FRCVisionServer.app migrated to app_payload/.
                for legacy_id in ("legacy1", "legacy2"):
                    bdir = os.path.join(prefix, "bundles", legacy_id)
                    self.assertFalse(os.path.lexists(os.path.join(bdir, "FRCVisionServer.app")))
                    self.assertTrue(os.path.isdir(os.path.join(bdir, "app_payload")))
                    self.assertEqual(stat.S_IMODE(os.lstat(bdir).st_mode), 0o555)
                # Legacy run.sh must be rewritten to the canonical app path so rollback executes cleanly.
                with open(os.path.join(prefix, "bundles", "legacy1", "run.sh"), encoding="utf-8") as rf:
                    migrated_run = rf.read()
                self.assertIn(f'"{canonical_app}/Contents/MacOS/vision_server"', migrated_run)
                self.assertNotIn("$DIR/FRCVisionServer.app", migrated_run)
                # Exactly one .app bundle remains under the entire prefix.
                found_apps = [
                    os.path.join(dp, dn)
                    for dp, dns, _ in os.walk(prefix)
                    for dn in dns
                    if dn.endswith(".app")
                ]
                self.assertEqual(found_apps, [canonical_app])

                # Rollback to migrated legacy1 restores legacy1 into real canonical FRCVisionServer.app.
                rb = agent.verb_rollback({"prefix": prefix, "user": "vision", "port": 5805})
                self.assertTrue(rb["ok"], rb)
                self.assertEqual(os.readlink(os.path.join(prefix, "current")), os.path.join("bundles", "legacy1"))
                self.assertTrue(os.path.isdir(canonical_app) and not os.path.islink(canonical_app))
                with open(os.path.join(canonical_app, "Contents", "Info.plist"), "rb") as pf:
                    self.assertEqual(plistlib.load(pf)["CFBundleVersion"], "legacy1")

                # Also verify rollback fallback when previous bundle still has an unmigrated FRCVisionServer.app.
                b_unmig = os.path.join(prefix, "bundles", "legacy_unmigrated")
                uapp = os.path.join(b_unmig, "FRCVisionServer.app")
                os.makedirs(os.path.join(uapp, "Contents", "MacOS"))
                _copy_file(native_bin, os.path.join(uapp, "Contents", "MacOS", "vision_server"))
                with open(os.path.join(uapp, "Contents", "Info.plist"), "wb") as pf:
                    plistlib.dump(agent._build_bundle_info_plist("legacy_unmigrated"), pf, fmt=plistlib.FMT_XML, sort_keys=True)
                agent._atomic_symlink(os.path.join("bundles", "legacy_unmigrated"), os.path.join(prefix, "previous"))
                rb2 = agent.verb_rollback({"prefix": prefix, "user": "vision", "port": 5805})
                self.assertTrue(rb2["ok"], rb2)
                self.assertTrue(os.path.isdir(canonical_app) and not os.path.islink(canonical_app))
                with open(os.path.join(canonical_app, "Contents", "Info.plist"), "rb") as pf:
                    self.assertEqual(plistlib.load(pf)["CFBundleVersion"], "legacy_unmigrated")

    def test_verify_service_checks_bundle_sha_cameras_nt4_and_auto_rollbacks(self):
        native_bin = _find_native_help_binary()
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            os.makedirs(home)
            prefix = os.path.join(td, "opt", "frc-vision")
            b1_dir = os.path.join(prefix, "bundles", "b1")
            b2_dir = os.path.join(prefix, "bundles", "b2")
            for bid, bdir in (("b1", b1_dir), ("b2", b2_dir)):
                os.makedirs(bdir)
                _copy_file(native_bin, os.path.join(bdir, "vision_server"))
                with open(os.path.join(bdir, "bundle_manifest.json"), "w", encoding="utf-8") as f:
                    json.dump({"bundle_id": bid, "binary_sha256": f"sha_{bid}"}, f)
            os.symlink(os.path.join("bundles", "b2"), os.path.join(prefix, "current"))
            os.symlink(os.path.join("bundles", "b1"), os.path.join(prefix, "previous"))

            srv = http.server.HTTPServer(("127.0.0.1", 0), _StateHandler)
            port = srv.server_address[1]
            thr = threading.Thread(target=srv.serve_forever, daemon=True)
            thr.start()
            try:
                fresh_rt = {"manager": "launchd-agent", "aqua_session": True, "loaded": True, "running": True, "pid": 888}
                # 1. Camera permission_denied triggers failure and auto-rollback to b1!
                _StateHandler.payload = {
                    "bundle_id": "b2",
                    "binary_sha256": "sha_b2",
                    "match_lock": False,
                    "system_health": {"process_uptime_s": 1.0},
                    "cameras": [{"name": "cam0", "enabled": True, "status": "fault", "os_fault": "permission_denied"}],
                    "nt4": {"enabled": True, "resolved_address": "10.56.87.2:5810"},
                }
                def _fake_rb_run(argv, **_kw):
                    if argv[1:] == ["--help"]:
                        ok = os.path.isfile(argv[0]) and os.access(argv[0], os.X_OK)
                        return mock.MagicMock(returncode=0 if ok else 126, stdout="", stderr="")
                    return mock.MagicMock(returncode=0, stdout="", stderr="")

                with mock.patch.dict(os.environ, {
                    "VISION_HOST_OS_OVERRIDE": "Darwin",
                    "VISION_HOME_OVERRIDE": home,
                    "VISION_UID_OVERRIDE": "501",
                    "VISION_CURRENT_USER_OVERRIDE": "vision",
                }), mock.patch.object(agent, "service_runtime_state", return_value=fresh_rt), \
                    mock.patch.object(agent, "check_binary_arch", return_value=None), \
                    mock.patch.object(agent, "run_cmd", side_effect=_fake_rb_run), \
                    mock.patch.object(agent, "verb_gate_and_restart", return_value={"ok": True, "manager": "launchd-agent"}) as m_restart:
                    res = agent.verb_verify_service({
                        "prefix": prefix,
                        "user": "vision",
                        "port": port,
                        "expected_bundle_id": "b2",
                        "expected_binary_sha256": "sha_b2",
                        "pre_pid": 111,
                        "timeout_s": 0.3,
                        "auto_rollback": True,
                    })
                self.assertFalse(res["ok"])
                self.assertIn("permission_denied", res["error"])
                self.assertTrue(res["rolled_back"])
                self.assertEqual(os.readlink(os.path.join(prefix, "current")), os.path.join("bundles", "b1"))
                m_restart.assert_called_once()

                # 2. Bundle/sha mismatch rejected.
                _StateHandler.payload = {
                    "bundle_id": "b1",
                    "binary_sha256": "wrong_sha",
                    "match_lock": False,
                    "system_health": {"process_uptime_s": 1.0},
                    "cameras": [{
                        "name": "cam0",
                        "enabled": True,
                        "status": "ok",
                        "os_fault": "none",
                        "frames_captured": 10,
                        "frames_processed": 10,
                    }],
                    "nt4": {"enabled": True, "connected": True, "resolved_address": "10.56.87.2:5810"},
                }
                with mock.patch.dict(os.environ, {
                    "VISION_HOST_OS_OVERRIDE": "Darwin",
                    "VISION_HOME_OVERRIDE": home,
                    "VISION_UID_OVERRIDE": "501",
                    "VISION_CURRENT_USER_OVERRIDE": "vision",
                }), mock.patch.object(agent, "service_runtime_state", return_value=fresh_rt):
                    res_sha = agent.verb_verify_service({
                        "prefix": prefix,
                        "user": "vision",
                        "port": port,
                        "expected_bundle_id": "b1",
                        "expected_binary_sha256": "sha_b1",
                        "pre_pid": 111,
                        "timeout_s": 0.3,
                    })
                self.assertFalse(res_sha["ok"])
                self.assertIn("binary_sha256", res_sha["error"])

                # 3. Healthy /api/state passes.
                _StateHandler.payload["binary_sha256"] = "sha_b1"
                with mock.patch.dict(os.environ, {
                    "VISION_HOST_OS_OVERRIDE": "Darwin",
                    "VISION_HOME_OVERRIDE": home,
                    "VISION_UID_OVERRIDE": "501",
                    "VISION_CURRENT_USER_OVERRIDE": "vision",
                }), mock.patch.object(agent, "service_runtime_state", return_value=fresh_rt):
                    res_ok = agent.verb_verify_service({
                        "prefix": prefix,
                        "user": "vision",
                        "port": port,
                        "expected_bundle_id": "b1",
                        "expected_binary_sha256": "sha_b1",
                        "pre_pid": 111,
                        "timeout_s": 0.5,
                    })
                self.assertTrue(res_ok["ok"], res_ok)
            finally:
                srv.shutdown()
                srv.server_close()

    def test_ensure_local_signing_identity_creates_and_unlocks_keychain(self):
        with tempfile.TemporaryDirectory() as td:
            kc = os.path.join(td, "frc-vision-signing.keychain-db")
            pw_file = os.path.join(td, ".config", "frc-vision", "signing-keychain.pass")
            seen_argv = []
            seen_stdin = []
            state = {"imported": False}

            def _fake_run(argv, **kw):
                seen_argv.append(list(argv))
                if kw.get("stdin_text"):
                    seen_stdin.append(kw["stdin_text"])
                    if "import " in kw["stdin_text"]:
                        state["imported"] = True
                    if "create-keychain " in kw["stdin_text"]:
                        with open(kc, "w", encoding="utf-8") as kf:
                            kf.write("kc")
                if argv[:3] == ["security", "find-identity", "-v"]:
                    out = '  1) ABCDEF "FRC Vision Local Signer"\n' if state["imported"] else "  0 valid identities found\n"
                    return mock.MagicMock(returncode=0, stdout=out, stderr="")
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_SIGNING_KEYCHAIN": kc,
                "VISION_SIGNING_PASS_FILE": pw_file,
                "VISION_HOME_OVERRIDE": td,
                "VISION_UID_OVERRIDE": "501",
                "VISION_GID_OVERRIDE": "20",
                "VISION_CURRENT_USER_OVERRIDE": "vision",
            }), mock.patch.object(agent.shutil, "which", return_value="/usr/bin/tool"), \
                mock.patch.object(agent.os, "geteuid", return_value=501), \
                mock.patch.object(agent, "run_cmd", side_effect=_fake_run):
                err, ident, used_kc = agent.ensure_local_signing_identity("vision")
            self.assertIsNone(err)
            self.assertEqual(ident, "FRC Vision Local Signer")
            self.assertEqual(used_kc, kc)
            self.assertTrue(os.path.isfile(pw_file))
            self.assertEqual(stat.S_IMODE(os.lstat(kc).st_mode), 0o600)
            with open(pw_file, encoding="utf-8") as f:
                pw_val = f.read().strip()

            # Never mutate System.keychain, never call add-trusted-cert, never add to search list,
            # never call chown, and never pass passphrases on process argv.
            self.assertFalse(any("System.keychain" in " ".join(c) for c in seen_argv))
            self.assertFalse(any("add-trusted-cert" in c for c in seen_argv))
            self.assertFalse(any("list-keychains" in c for c in seen_argv))
            self.assertFalse(any(c and c[0] == "chown" for c in seen_argv))
            self.assertFalse(any(pw_val in " ".join(c) for c in seen_argv))
            self.assertFalse(any("-P" in c for c in seen_argv))
            self.assertTrue(any("create-keychain -p " in s for s in seen_stdin))
            self.assertTrue(any("set-key-partition-list " in s for s in seen_stdin))
            self.assertTrue(any(c[:3] == ["security", "set-keychain-settings", "-t"] and "-l" in c for c in seen_argv))
            self.assertTrue(any(c[:2] == ["openssl", "req"] for c in seen_argv))
            self.assertTrue(any(c[:2] == ["openssl", "pkcs12"] for c in seen_argv))

            # Under root, ensure_local_signing_identity MUST drop privileges via _user-op (never chown as root).
            dropped_calls = []

            def _fake_root_drop(argv, **kw):
                dropped_calls.append((list(argv), kw.get("user"), kw.get("group"), kw.get("extra_groups")))
                return mock.MagicMock(
                    returncode=0,
                    stdout=json.dumps({"ok": True, "err": None, "identity_name": "FRC Vision Local Signer", "kc_path": kc}),
                    stderr="",
                )

            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_SIGNING_KEYCHAIN": kc,
                "VISION_SIGNING_PASS_FILE": pw_file,
                "VISION_HOME_OVERRIDE": td,
                "VISION_UID_OVERRIDE": "501",
                "VISION_GID_OVERRIDE": "20",
                "VISION_CURRENT_USER_OVERRIDE": "root",
            }), mock.patch.object(agent.shutil, "which", return_value="/usr/bin/tool"), \
                mock.patch.object(agent.os, "geteuid", return_value=0), \
                mock.patch.object(agent, "run_cmd", side_effect=_fake_root_drop):
                err_r, ident_r, used_kc_r = agent.ensure_local_signing_identity("vision")
            self.assertIsNone(err_r)
            self.assertEqual(ident_r, "FRC Vision Local Signer")
            self.assertEqual(used_kc_r, kc)
            self.assertEqual(len(dropped_calls), 1)
            self.assertEqual(dropped_calls[0][0][-2:], ["_user-op", "ensure-signing-identity"])
            self.assertEqual(dropped_calls[0][1:], (501, 20, []))

            # Non-root user keychain cert where -v hides (CSSMERR_TP_NOT_TRUSTED) still succeeds via fallback!
            def _fake_untrusted_run(argv, **_kw):
                if argv[:3] == ["security", "find-identity", "-v"]:
                    return mock.MagicMock(returncode=0, stdout="  0 valid identities found\n", stderr="")
                if argv[:3] == ["security", "find-identity", "-p"]:
                    return mock.MagicMock(
                        returncode=0,
                        stdout='  1) ABCDEF "FRC Vision Local Signer" (CSSMERR_TP_NOT_TRUSTED)\n     1 valid identities found\n',
                        stderr="",
                    )
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_SIGNING_KEYCHAIN": kc,
                "VISION_SIGNING_PASS_FILE": pw_file,
                "VISION_HOME_OVERRIDE": td,
                "VISION_UID_OVERRIDE": "501",
                "VISION_CURRENT_USER_OVERRIDE": "vision",
            }), mock.patch.object(agent.shutil, "which", return_value="/usr/bin/tool"), \
                mock.patch.object(agent.os, "geteuid", return_value=501), \
                mock.patch.object(agent, "run_cmd", side_effect=_fake_untrusted_run):
                err2, ident2, used_kc2 = agent.ensure_local_signing_identity("vision")
                probe_res = agent._mac_probe_signing({"sign_identity": "auto"}, {"user": "vision"})
            self.assertIsNone(err2)
            self.assertEqual(ident2, "FRC Vision Local Signer")
            self.assertEqual(used_kc2, kc)
            self.assertEqual(probe_res["status"], "ok")

    def test_system_codesign_trust_opt_in_idempotent_and_probe(self):
        fake_sha1 = "AABBCCDD11223344556677889900AABBCCDD1122"
        other_sha1 = "0000111122223333444455556666777788889999"
        fake_pem = (
            "-----BEGIN CERTIFICATE-----\n"
            "MIIBIjANBgkqhkiG9w0BAQEFAAOCAQ8AMIIBCgKCAQEAtestcert\n"
            "-----END CERTIFICATE-----\n"
        )
        with tempfile.TemporaryDirectory() as td:
            kc = os.path.join(td, "Library", "Keychains", "frc-vision-signing.keychain-db")
            pw_file = os.path.join(td, ".config", "frc-vision", "signing-keychain.pass")
            os.makedirs(os.path.dirname(kc), exist_ok=True)
            os.makedirs(os.path.dirname(pw_file), exist_ok=True)
            with open(kc, "wb") as kf:
                kf.write(b"fake-kc")
            os.chmod(kc, 0o600)
            with open(pw_file, "w", encoding="utf-8") as pf:
                pf.write("0" * 48 + "\n")
            os.chmod(pw_file, 0o600)

            # 1. trust_system=True without root MUST fail closed and never invoke add-trusted-cert.
            non_root_cmds = []

            def _fake_non_root(argv, **_kw):
                non_root_cmds.append(list(argv))
                if argv[:3] == ["security", "find-identity", "-v"]:
                    return mock.MagicMock(
                        returncode=0,
                        stdout=f'  1) {fake_sha1} "FRC Vision Local Signer"\n',
                        stderr="",
                    )
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_SIGNING_KEYCHAIN": kc,
                "VISION_SIGNING_PASS_FILE": pw_file,
                "VISION_HOME_OVERRIDE": td,
                "VISION_UID_OVERRIDE": "501",
                "VISION_CURRENT_USER_OVERRIDE": "vision",
            }), mock.patch.object(agent.shutil, "which", return_value="/usr/bin/tool"), \
                mock.patch.object(agent, "run_cmd", side_effect=_fake_non_root):
                err_nr, _, _ = agent.ensure_local_signing_identity("vision", trust_system=True)
            self.assertIsNotNone(err_nr)
            self.assertIn("root", err_nr.lower())
            self.assertFalse(any("add-trusted-cert" in c for c in non_root_cmds))

            # 2. trust_system=True as root: exports public cert PEM via dropped user-op, installs
            #    codeSign-only trust into /Library/Keychains/System.keychain, and is idempotent.
            state = {"trusted_in_dump": False, "sys_sha1": ""}
            seen_cmds = []
            written_cert_contents = []
            written_cert_paths = []

            def _fake_root_run(argv, **_kw):
                seen_cmds.append(list(argv))
                if argv[:3] == ["security", "dump-trust-settings", "-d"]:
                    if not state["trusted_in_dump"]:
                        return mock.MagicMock(
                            returncode=1,
                            stdout="",
                            stderr="SecTrustSettingsCopyCertificates: No Trust Settings were found.\n",
                        )
                    return mock.MagicMock(
                        returncode=0,
                        stdout=(
                            "Number of trusted certs = 1\n"
                            "Cert 0: FRC Vision Local Signer\n"
                            "   Number of trust settings : 1\n"
                            "   Trust Setting 0:\n"
                            "      Policy OID            : Code Signing\n"
                            "      Result Type           : kSecTrustSettingsResultTrustRoot\n"
                        ),
                        stderr="",
                    )
                if argv[:2] == ["security", "find-certificate"] and agent.SYSTEM_KEYCHAIN_PATH in argv:
                    if not state["sys_sha1"]:
                        return mock.MagicMock(returncode=44, stdout="", stderr="not found")
                    return mock.MagicMock(
                        returncode=0,
                        stdout=f"SHA-1 hash: {state['sys_sha1']}\n",
                        stderr="",
                    )
                if argv[:2] == ["security", "add-trusted-cert"]:
                    cert_file = argv[-1]
                    written_cert_paths.append(cert_file)
                    with open(cert_file, "r", encoding="utf-8") as cf:
                        written_cert_contents.append(cf.read())
                    state["trusted_in_dump"] = True
                    state["sys_sha1"] = fake_sha1
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            def _fake_user_op(user, op, payload):
                if op == "ensure-signing-identity":
                    return {"ok": True, "err": None, "identity_name": "FRC Vision Local Signer", "kc_path": kc}
                if op == "export-signing-cert-pem":
                    return {
                        "ok": True,
                        "err": None,
                        "pem": fake_pem,
                        "sha1": fake_sha1,
                        "cert_cn": "FRC Vision Local Signer",
                    }
                raise AssertionError(f"unexpected user-op {op}")

            root_env = {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_HOME_OVERRIDE": td,
                "VISION_UID_OVERRIDE": "501",
                "VISION_GID_OVERRIDE": "20",
                "VISION_CURRENT_USER_OVERRIDE": "root",
            }
            with mock.patch.dict(os.environ, root_env), \
                 mock.patch.object(agent.shutil, "which", return_value="/usr/bin/tool"), \
                 mock.patch.object(agent, "_run_as_dropped_user_op", side_effect=_fake_user_op), \
                 mock.patch.object(agent, "run_cmd", side_effect=_fake_root_run):
                # Probe reports warn before trust is installed.
                p_before = agent._mac_probe_signing_trust({"sign_identity": "auto"}, {"user": "vision"})
                self.assertEqual(p_before["status"], "warn")
                self.assertIn("setup-signing", p_before["fix"])

                # First verb_ensure_signing(trust_system=True) installs codeSign trust.
                res1 = agent.verb_ensure_signing({
                    "user": "vision",
                    "sign_identity": "auto",
                    "trust_system": True,
                })
                self.assertTrue(res1["ok"], res1)
                self.assertTrue(res1["system_trusted"])
                add_calls = [c for c in seen_cmds if c[:2] == ["security", "add-trusted-cert"]]
                self.assertEqual(len(add_calls), 1)
                self.assertEqual(
                    add_calls[0][:-1],
                    [
                        "security", "add-trusted-cert",
                        "-d", "-r", "trustRoot", "-p", "codeSign",
                        "-k", "/Library/Keychains/System.keychain",
                    ],
                )
                self.assertEqual(written_cert_contents, [fake_pem])
                self.assertNotIn("PRIVATE KEY", written_cert_contents[0])
                # Temp PEM file must be removed immediately after add-trusted-cert.
                self.assertFalse(os.path.exists(written_cert_paths[0]))
                # Never modifies keychain search list.
                self.assertFalse(any("list-keychains" in c for c in seen_cmds))

                # Probe now reports ok.
                p_after = agent._mac_probe_signing_trust({"sign_identity": "auto"}, {"user": "vision"})
                self.assertEqual(p_after["status"], "ok")

                # Second call is idempotent: skips add-trusted-cert.
                seen_cmds.clear()
                err2, _, _ = agent.ensure_local_signing_identity("vision", trust_system=True)
                self.assertIsNone(err2)
                self.assertFalse(any(c[:2] == ["security", "add-trusted-cert"] for c in seen_cmds))

                # If System.keychain only has a stale cert SHA-1, probe warns and apply re-installs trust.
                state["sys_sha1"] = other_sha1
                p_stale = agent._mac_probe_signing_trust({"sign_identity": "auto"}, {"user": "vision"})
                self.assertEqual(p_stale["status"], "warn")
                seen_cmds.clear()
                err3, _, _ = agent.ensure_local_signing_identity("vision", trust_system=True)
                self.assertIsNone(err3)
                self.assertEqual(len([c for c in seen_cmds if c[:2] == ["security", "add-trusted-cert"]]), 1)

                # Apple-issued identity and ad-hoc "-" handled cleanly by probe.
                p_apple = agent._mac_probe_signing_trust(
                    {"sign_identity": "Developer ID Application: Team 5687"},
                    {"user": "vision"},
                )
                self.assertEqual(p_apple["status"], "ok")
                p_adhoc = agent._mac_probe_signing_trust({"sign_identity": "-"}, {"user": "vision"})
                self.assertEqual(p_adhoc["status"], "info")

            # 3. Private-key leakage guard in _extract_cert_pem_and_sha1 fails closed.
            leak_err, _, _ = agent._extract_cert_pem_and_sha1(
                fake_pem + "-----BEGIN PRIVATE KEY-----\nabc\n-----END PRIVATE KEY-----\n"
            )
            self.assertIsNotNone(leak_err)
            self.assertIn("private key", leak_err.lower())

    def test_firewall_probe_software_update_keys_and_nofetch_remote_build(self):
        self.assertIn("AutomaticDownload", agent.SU_REQUIRED_OFF)
        self.assertIn("ConfigDataInstall", agent.SU_RECOMMENDED_OFF)

        with tempfile.TemporaryDirectory() as td:
            fw_stub = os.path.join(td, "socketfilterfw")
            with open(fw_stub, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\n")
            with mock.patch.dict(os.environ, {"VISION_SOCKETFILTERFW": fw_stub}), \
                 mock.patch.object(agent, "run_cmd") as m_run:
                m_run.side_effect = [
                    mock.MagicMock(returncode=0, stdout="Firewall is enabled. (State = 1)\n", stderr=""),
                    mock.MagicMock(returncode=0, stdout="ALF: total number of apps = 0\n", stderr=""),
                ]
                res_w = agent._mac_probe_firewall({"port": 5805}, {"prefix": td})
                self.assertEqual(res_w["status"], "warn")

                m_run.side_effect = [
                    mock.MagicMock(returncode=0, stdout="Firewall is enabled. (State = 1)\n", stderr=""),
                    mock.MagicMock(returncode=0, stdout="1 : /opt/frc-vision/FRCVisionServer.app\n\t(Allow incoming connections)\n", stderr=""),
                ]
                res_ok = agent._mac_probe_firewall({"port": 5805}, {"prefix": td})
                self.assertEqual(res_ok["status"], "ok")

            # remote-build --nofetch passes --nofetch to bazel build.
            repo_dir = os.path.join(td, ".cache", "frc-vision-remote-build", "vision")
            bin_dir = os.path.join(repo_dir, "bazel-bin", "server")
            os.makedirs(bin_dir)
            with open(os.path.join(bin_dir, "vision_server"), "wb") as f:
                f.write(b"\x00")
            baz_cmds = []

            def _fake_baz(argv, **_kw):
                baz_cmds.append(list(argv))
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            with mock.patch.dict(os.environ, {"HOME": td}), \
                 mock.patch.object(agent.shutil, "which", return_value="/opt/homebrew/bin/bazel"), \
                 mock.patch.object(agent, "run_cmd", side_effect=_fake_baz):
                rb = agent.verb_remote_build({"repo_name": "vision", "nofetch": True, "install": False})
            self.assertTrue(rb["ok"], rb)
            self.assertIn("--nofetch", baz_cmds[0])
            expected_repo_cache = os.path.join(
                os.path.realpath(td), ".cache", "frc-vision-bazel-repo"
            )
            self.assertIn(f"--repository_cache={expected_repo_cache}", baz_cmds[0])
            self.assertTrue(os.path.isdir(expected_repo_cache))


class P1M2DeployHardeningTests(unittest.TestCase):
    def test_default_net_tx_dir_is_var_db_frc_vision(self):
        if "VISION_NET_TX_DIR" not in os.environ:
            self.assertEqual(agent.NET_TX_DIR, "/var/db/frc-vision")

    def test_root_token_checks_refuse_symlink_non_root_and_permissive_mode_and_ignore_json_ack_path(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as home:
            old_dir = agent.NET_TX_DIR
            agent.NET_TX_DIR = td
            try:
                tx_id = "aabbccddeeff0011"
                tpath = agent._net_tx_path(tx_id)
                forged_ack = os.path.join(td, "forged.ack")
                with open(forged_ack, "w", encoding="utf-8") as f:
                    f.write(tx_id + "\n")

                with mock.patch.dict(os.environ, {"VISION_HOME_OVERRIDE": home, "VISION_UID_OVERRIDE": "501"}):
                    real_ack = agent._net_ack_path(tx_id, "outlies")
                    os.makedirs(os.path.dirname(real_ack), mode=0o700, exist_ok=True)
                    with open(real_ack, "w", encoding="utf-8") as f:
                        f.write("not-confirmed\n")

                    # Write token with forged json "ack_path" pointing at forged_ack.
                    with open(tpath, "w", encoding="utf-8") as f:
                        json.dump({
                            "tx_id": tx_id,
                            "user": "outlies",
                            "ack_path": forged_ack,
                            "iface": "Ethernet",
                            "prev_net": {"mode": "dhcp"},
                            "prev_host": {"LocalHostName": "orig-mini"},
                            "created_at": time.time() - 5.0,
                            "expires_at": time.time() + 40.0,
                        }, f)
                    os.chmod(tpath, 0o600)

                    # 1. Forged JSON ack_path is completely ignored: derived path is not confirmed,
                    # so recovery rolls back instead of treating forged_ack as confirmation.
                    with mock.patch.object(agent, "run_cmd", return_value=mock.MagicMock(returncode=0, stdout="", stderr="")), \
                         mock.patch.object(agent.os, "geteuid", return_value=1000):
                        parsed = agent._read_and_validate_tx_token(tpath)
                        self.assertIsNotNone(parsed)
                        self.assertEqual(parsed["ack_path"], real_ack)
                        actions = agent.recover_pending_network_transactions(tx_dir=td, assume_boot=True)
                    self.assertEqual(actions, [{"tx_id": tx_id, "action": "rolled_back"}])
                    self.assertTrue(os.path.exists(forged_ack))  # Forged path untouched.

                    # 2. Under root (euid==0), refuse group/world-readable token and non-root token.
                    with open(tpath, "w", encoding="utf-8") as f:
                        json.dump({
                            "tx_id": tx_id,
                            "user": "outlies",
                            "iface": "Ethernet",
                            "prev_net": {"mode": "dhcp"},
                            "prev_host": {},
                            "created_at": time.time() - 5.0,
                        }, f)
                    os.chmod(tpath, 0o644)
                    with mock.patch.object(agent.os, "geteuid", return_value=0):
                        self.assertIsNone(agent._read_and_validate_tx_token(tpath))
                    os.chmod(tpath, 0o600)
                    fake_stat_nonroot = os.stat_result((stat.S_IFREG | 0o600, 0, 0, 1, 501, 20, 10, 0, 0, 0))
                    with mock.patch.object(agent.os, "geteuid", return_value=0), \
                         mock.patch.object(agent.os, "lstat", return_value=fake_stat_nonroot):
                        self.assertIsNone(agent._read_and_validate_tx_token(tpath))

                    # 3. Symlink token refused.
                    os.unlink(tpath)
                    target_file = os.path.join(td, "real.json")
                    with open(target_file, "w", encoding="utf-8") as f:
                        f.write("{}")
                    os.symlink(target_file, tpath)
                    self.assertIsNone(agent._read_and_validate_tx_token(tpath))
                    os.unlink(tpath)

                    # 4. Unknown user (pwd.getpwnam fails without VISION_HOME_OVERRIDE) refused.
                    with open(tpath, "w", encoding="utf-8") as f:
                        json.dump({
                            "tx_id": tx_id,
                            "user": "nonexistent_frc_user_xyz",
                            "iface": "Ethernet",
                            "prev_net": {"mode": "dhcp"},
                            "prev_host": {},
                        }, f)
                    os.chmod(tpath, 0o600)
                    env_no_home = {k: v for k, v in os.environ.items() if k != "VISION_HOME_OVERRIDE"}
                    with mock.patch.dict(os.environ, env_no_home, clear=True):
                        self.assertIsNone(agent._read_and_validate_tx_token(tpath))
            finally:
                agent.NET_TX_DIR = old_dir

    def test_restore_network_state_failure_keeps_token_and_ack(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as home:
            old_dir = agent.NET_TX_DIR
            agent.NET_TX_DIR = td
            try:
                tx_id = "0123456789abcdef"
                tpath = agent._net_tx_path(tx_id)
                with mock.patch.dict(os.environ, {"VISION_HOME_OVERRIDE": home}):
                    apath = agent._net_ack_path(tx_id, "outlies")
                    os.makedirs(os.path.dirname(apath), mode=0o700, exist_ok=True)
                    with open(apath, "w", encoding="utf-8") as f:
                        f.write("")
                    with open(tpath, "w", encoding="utf-8") as f:
                        json.dump({
                            "tx_id": tx_id,
                            "user": "outlies",
                            "iface": "Ethernet",
                            "prev_net": {"mode": "dhcp"},
                            "prev_host": {"LocalHostName": "orig-mini"},
                            "created_at": time.time() - 5.0,
                            "expires_at": time.time() - 1.0,
                        }, f)
                    os.chmod(tpath, 0o600)
                    failing_run = mock.MagicMock(returncode=1, stdout="", stderr="networksetup failed")
                    with mock.patch.object(agent, "run_cmd", return_value=failing_run), \
                         mock.patch.object(agent.os, "geteuid", return_value=1000):
                        rc = agent._run_rollback_timer(tpath, 0)
                        self.assertEqual(rc, 1)
                        self.assertTrue(os.path.exists(tpath))
                        self.assertTrue(os.path.exists(apath))
                        actions = agent.recover_pending_network_transactions(tx_dir=td, assume_boot=True)
                        self.assertEqual(actions, [{"tx_id": tx_id, "action": "rollback_failed"}])
                        self.assertTrue(os.path.exists(tpath))
            finally:
                agent.NET_TX_DIR = old_dir

    def test_verify_requires_frames_gt_zero_and_nt_connected(self):
        base_state = {
            "bundle_id": "b1",
            "binary_sha256": "sha_b1",
            "cameras": [{
                "name": "cam0",
                "enabled": True,
                "status": "ok",
                "os_fault": "none",
                "frames_captured": 5,
                "frames_processed": 5,
            }],
            "nt4": {
                "enabled": True,
                "connected": True,
                "resolved_address": "10.56.87.2:5810",
            },
        }
        self.assertIsNone(agent._check_functional_api_state(
            base_state, "b1", "sha_b1", allow_no_camera=False, expected_nt_address="10.56.87.2:5810"
        ))

        # Empty cameras fails unless allow_no_camera=True.
        no_cams = dict(base_state, cameras=[])
        self.assertIsNotNone(agent._check_functional_api_state(
            no_cams, "b1", "sha_b1", allow_no_camera=False, expected_nt_address="10.56.87.2:5810"
        ))
        self.assertIsNone(agent._check_functional_api_state(
            no_cams, "b1", "sha_b1", allow_no_camera=True, expected_nt_address="10.56.87.2:5810"
        ))

        # frames_captured == 0 or frames_processed == 0 fails.
        zero_frames = dict(base_state, cameras=[dict(base_state["cameras"][0], frames_processed=0)])
        self.assertIn("frames", agent._check_functional_api_state(
            zero_frames, "b1", "sha_b1", allow_no_camera=False, expected_nt_address="10.56.87.2:5810"
        ))

        # Unknown status fails even without os_fault.
        unknown_cam = dict(base_state, cameras=[dict(base_state["cameras"][0], status="unknown")])
        self.assertIn("unhealthy", agent._check_functional_api_state(
            unknown_cam, "b1", "sha_b1", allow_no_camera=False, expected_nt_address="10.56.87.2:5810"
        ))

        # Missing binary_sha256 fails when expected_binary_sha256 is set.
        no_sha = dict(base_state, binary_sha256="")
        self.assertIn("binary_sha256", agent._check_functional_api_state(
            no_sha, "b1", "sha_b1", allow_no_camera=False, expected_nt_address="10.56.87.2:5810"
        ))

        # NT4 disconnected or wrong resolved_address fails unless allow_no_nt=True.
        nt_disc = dict(base_state, nt4={"enabled": True, "connected": False, "resolved_address": "10.56.87.2:5810"})
        self.assertIn("not connected", agent._check_functional_api_state(
            nt_disc, "b1", "sha_b1", allow_no_camera=False, expected_nt_address="10.56.87.2:5810"
        ))
        self.assertIsNone(agent._check_functional_api_state(
            nt_disc, "b1", "sha_b1", allow_no_camera=False, expected_nt_address="10.56.87.2:5810", allow_no_nt=True
        ))
        nt_wrong = dict(base_state, nt4={"enabled": True, "connected": True, "resolved_address": "127.0.0.1:5810"})
        self.assertIn("resolved_address", agent._check_functional_api_state(
            nt_wrong, "b1", "sha_b1", allow_no_camera=False, expected_nt_address="10.56.87.2:5810"
        ))

    def test_apfs_probe_distinguishes_unset_vs_unreadable_and_verb_apply_fails_on_persistent_warn(self):
        # 1. "does not exist" -> ok; Permission denied -> warn.
        def _fake_unset(argv, **_kw):
            if argv[:2] == ["defaults", "read"]:
                return mock.MagicMock(returncode=1, stdout="", stderr="The domain/default pair of (/Library/Preferences/com.apple.TimeMachine, AutoBackup) does not exist")
            return mock.MagicMock(returncode=0, stdout="", stderr="")

        with mock.patch.object(agent, "run_cmd", side_effect=_fake_unset):
            res_ok = agent._mac_probe_apfs_bg({}, {})
        self.assertEqual(res_ok["status"], "ok")

        def _fake_perm(argv, **_kw):
            if argv[:2] == ["defaults", "read"]:
                return mock.MagicMock(returncode=1, stdout="", stderr="Permission denied")
            return mock.MagicMock(returncode=0, stdout="", stderr="")

        with mock.patch.object(agent, "run_cmd", side_effect=_fake_perm):
            res_warn = agent._mac_probe_apfs_bg({}, {})
        self.assertEqual(res_warn["status"], "warn")
        self.assertIn("unreadable", res_warn["actual"])

        # 2. verb_apply fails (ok=False) if an apply-capable item stays warn after apply().
        with tempfile.TemporaryDirectory() as home:
            stub_items = [
                agent.Item(
                    "macos.apfs_background",
                    lambda _r, _c: agent._item_res("macos.apfs_background", "warn", "still warn"),
                    lambda _r, _c: None,
                ),
            ]
            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Linux",
                "VISION_HOME_OVERRIDE": home,
                "VISION_CURRENT_USER_OVERRIDE": "vision",
            }), mock.patch.object(agent, "LINUX_ITEMS", stub_items), \
                mock.patch.object(agent, "evaluate_safety_gate", return_value={"classification": "CONFIRMED_SAFE", "code": "SERVICE_STOPPED", "runtime": {"running": False}}), \
                mock.patch.object(agent, "read_current_bundle_manifest", return_value=("", None)):
                res = agent.verb_apply({"prefix": os.path.join(home, "opt"), "user": "vision", "port": 5805})
            self.assertFalse(res["ok"])
            self.assertTrue(any("macos.apfs_background" in e for e in res["errors"]))

    def test_run_cmd_timeout_kills_process_group_without_orphans(self):
        with tempfile.TemporaryDirectory() as td:
            pid_file = os.path.join(td, "grandchild.pid")
            script = (
                "import os, subprocess, sys, time; "
                "p = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                f"open({pid_file!r}, 'w').write(str(p.pid)); "
                "time.sleep(30)"
            )
            t0 = time.monotonic()
            res = agent.run_cmd([sys.executable, "-c", script], timeout=0.4)
            elapsed = time.monotonic() - t0
            self.assertEqual(res.returncode, 124)
            self.assertLess(elapsed, 3.0)
            if os.path.isfile(pid_file):
                with open(pid_file, encoding="utf-8") as pf:
                    gpid = int(pf.read().strip())
                # Give kernel brief moment to reap killed process group, then verify ESRCH.
                for _ in range(20):
                    try:
                        os.kill(gpid, 0)
                        time.sleep(0.05)
                    except ProcessLookupError:
                        break
                with self.assertRaises(ProcessLookupError):
                    os.kill(gpid, 0)


class PrivilegeDropAndSymlinkSafetyTests(unittest.TestCase):
    def _run_user_op_in_child_without_setuid(self, recorded_drops):
        def _fake_run(argv, **kw):
            recorded_drops.append((list(argv), kw.get("user"), kw.get("group"), kw.get("extra_groups")))
            self.assertNotEqual(argv[0], "chown", "root must never run chown on user home files")
            if len(argv) >= 3 and argv[-2] == "_user-op":
                # Execute the real _user-op child without uid/gid switch (test runs unprivileged).
                return subprocess.run(
                    argv,
                    input=kw.get("stdin_text"),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    env=kw.get("env"),
                    check=False,
                )
            raise AssertionError(f"unexpected root command while touching user home: {argv}")
        return _fake_run

    def test_dangling_symlinks_for_signing_pass_and_unlock_token_are_refused(self):
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            outside = os.path.join(td, "outside")
            cfg_dir = os.path.join(home, ".config", "frc-vision")
            os.makedirs(cfg_dir)
            os.makedirs(outside)

            outside_pass = os.path.join(outside, "zshenv_pass")
            outside_tok = os.path.join(outside, "zshenv_tok")
            pw_link = os.path.join(cfg_dir, "signing-keychain.pass")
            tok_link = os.path.join(cfg_dir, "unlock.token")
            os.symlink(outside_pass, pw_link)
            os.symlink(outside_tok, tok_link)

            # 1. Direct non-root call refuses both dangling symlinks; target files are NOT created.
            with mock.patch.dict(os.environ, {
                "VISION_HOME_OVERRIDE": home,
                "VISION_CURRENT_USER_OVERRIDE": "vision",
                "VISION_SIGNING_PASS_FILE": pw_link,
                "VISION_UNLOCK_TOKEN_FILE": tok_link,
            }):
                with self.assertRaises(RuntimeError):
                    agent._read_or_create_signing_passphrase(pw_link, "vision")
                with self.assertRaises(RuntimeError):
                    agent._ensure_unlock_token("vision")
            self.assertFalse(os.path.lexists(outside_pass))
            self.assertFalse(os.path.lexists(outside_tok))

            # 2. Root call MUST drop privileges via _user-op (user=501, group=20, extra_groups=[]),
            #    refuse dangling symlinks, never call chown, and never create outside targets.
            drops = []
            with mock.patch.dict(os.environ, {
                "VISION_HOME_OVERRIDE": home,
                "VISION_UID_OVERRIDE": "501",
                "VISION_GID_OVERRIDE": "20",
                "VISION_CURRENT_USER_OVERRIDE": "root",
                "VISION_SIGNING_PASS_FILE": pw_link,
                "VISION_UNLOCK_TOKEN_FILE": tok_link,
            }), mock.patch.object(agent, "run_cmd", side_effect=self._run_user_op_in_child_without_setuid(drops)):
                with self.assertRaises(RuntimeError):
                    agent._read_or_create_signing_passphrase(pw_link, "vision")
                with self.assertRaises(RuntimeError):
                    agent._ensure_unlock_token("vision")
            self.assertEqual([d[0][-2:] for d in drops], [
                ["_user-op", "ensure-signing-passphrase"],
                ["_user-op", "ensure-unlock-token"],
            ])
            for _, uid, gid, extra in drops:
                self.assertEqual((uid, gid, extra), (501, 20, []))
            self.assertFalse(os.path.lexists(outside_pass))
            self.assertFalse(os.path.lexists(outside_tok))

    def test_symlinked_parent_dir_and_existing_target_and_keychain_symlink_refused(self):
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            outside = os.path.join(td, "outside")
            os.makedirs(os.path.join(home, ".config"))
            os.makedirs(outside)
            existing_target = os.path.join(outside, "existing.txt")
            with open(existing_target, "w", encoding="utf-8") as f:
                f.write("deadbeef01234567\n")
            os.chmod(existing_target, 0o644)

            # Parent directory symlink ~/.config/frc-vision -> outside
            cfg_link = os.path.join(home, ".config", "frc-vision")
            os.symlink(outside, cfg_link)
            drops = []
            with mock.patch.dict(os.environ, {
                "VISION_HOME_OVERRIDE": home,
                "VISION_UID_OVERRIDE": "501",
                "VISION_GID_OVERRIDE": "20",
                "VISION_CURRENT_USER_OVERRIDE": "root",
                "VISION_UNLOCK_TOKEN_FILE": os.path.join(cfg_link, "unlock.token"),
            }), mock.patch.object(agent, "run_cmd", side_effect=self._run_user_op_in_child_without_setuid(drops)):
                with self.assertRaises(RuntimeError):
                    agent._makedirs_owned_under_home(cfg_link, home, "vision")
                with self.assertRaises(RuntimeError):
                    agent._ensure_unlock_token("vision")
                probe_res = agent._probe_unlock_token({}, {"user": "vision"})
                self.assertEqual(probe_res["status"], "fail")
            self.assertFalse(os.path.lexists(os.path.join(outside, "unlock.token")))

            # Leaf symlink to existing file is also refused and target mode/content untouched.
            os.unlink(cfg_link)
            os.makedirs(cfg_link)
            pw_link = os.path.join(cfg_link, "signing-keychain.pass")
            os.symlink(existing_target, pw_link)
            with mock.patch.dict(os.environ, {
                "VISION_HOME_OVERRIDE": home,
                "VISION_CURRENT_USER_OVERRIDE": "vision",
                "VISION_SIGNING_PASS_FILE": pw_link,
            }):
                with self.assertRaises(RuntimeError):
                    agent._read_or_create_signing_passphrase(pw_link, "vision")
            self.assertEqual(stat.S_IMODE(os.lstat(existing_target).st_mode), 0o644)
            with open(existing_target, encoding="utf-8") as f:
                self.assertEqual(f.read(), "deadbeef01234567\n")

            # Symlink at signing keychain path is refused without calling security.
            kc_dir = os.path.join(home, "Library", "Keychains")
            os.makedirs(kc_dir)
            kc_link = os.path.join(kc_dir, "frc-vision-signing.keychain-db")
            os.symlink(os.path.join(outside, "evil.keychain-db"), kc_link)
            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_HOME_OVERRIDE": home,
                "VISION_CURRENT_USER_OVERRIDE": "vision",
                "VISION_SIGNING_KEYCHAIN": kc_link,
                "VISION_SIGNING_PASS_FILE": os.path.join(cfg_link, "real.pass"),
            }), mock.patch.object(agent.shutil, "which", return_value="/usr/bin/tool"), \
                mock.patch.object(agent, "run_cmd") as m_run:
                err, _, _ = agent.ensure_local_signing_identity("vision")
            self.assertIsNotNone(err)
            self.assertIn("refusing symlink", err)
            m_run.assert_not_called()

    def test_security_interactive_fails_closed_on_zero_exit_with_error_output(self):
        with mock.patch.object(
            agent,
            "run_cmd",
            return_value=mock.MagicMock(
                returncode=0,
                stdout="",
                stderr="security: SecKeychainUnlock /tmp/x: The specified keychain could not be found.\nunlock-keychain: returned -25294\n",
            ),
        ):
            p = agent._run_security_interactive("unlock-keychain -p abc /tmp/x")
            self.assertNotEqual(p.returncode, 0)

    def test_verify_service_reports_installed_unverified_and_failure_kinds(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = os.path.join(td, "opt", "frc-vision")
            bdir = os.path.join(prefix, "bundles", "b1")
            os.makedirs(bdir)
            with open(os.path.join(bdir, "bundle_manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"bundle_id": "b1", "binary_sha256": "sha_b1"}, f)
            os.symlink(os.path.join("bundles", "b1"), os.path.join(prefix, "current"))

            srv = http.server.HTTPServer(("127.0.0.1", 0), _StateHandler)
            port = srv.server_address[1]
            thr = threading.Thread(target=srv.serve_forever, daemon=True)
            thr.start()
            try:
                fresh_rt = {"manager": "launchd-agent", "aqua_session": True, "loaded": True, "running": True, "pid": 888}
                _StateHandler.payload = {
                    "bundle_id": "b1",
                    "binary_sha256": "sha_b1",
                    "match_lock": False,
                    "system_health": {"process_uptime_s": 1.0},
                    "cameras": [{
                        "name": "cam0",
                        "enabled": True,
                        "status": "ok",
                        "os_fault": "none",
                        "frames_captured": 10,
                        "frames_processed": 10,
                    }],
                    "nt4": {"enabled": True, "connected": False, "resolved_address": "10.56.87.2:5810"},
                }
                with mock.patch.object(agent, "service_runtime_state", return_value=fresh_rt):
                    # Strict verification still fails and classifies nt_unreachable.
                    res_strict = agent.verb_verify_service({
                        "prefix": prefix, "user": "vision", "port": port,
                        "expected_bundle_id": "b1", "expected_binary_sha256": "sha_b1",
                        "expected_nt_address": "10.56.87.2:5810",
                        "pre_pid": 111, "timeout_s": 0.2,
                    })
                    self.assertFalse(res_strict["ok"])
                    self.assertEqual(res_strict["failure_kind"], "nt_unreachable")

                    # With allow_no_nt=True while NT4 is disconnected -> installed_unverified.
                    res_unv = agent.verb_verify_service({
                        "prefix": prefix, "user": "vision", "port": port,
                        "expected_bundle_id": "b1", "expected_binary_sha256": "sha_b1",
                        "expected_nt_address": "10.56.87.2:5810",
                        "allow_no_nt": True,
                        "pre_pid": 111, "timeout_s": 0.4,
                    })
                    self.assertTrue(res_unv["ok"], res_unv)
                    self.assertEqual(res_unv["verification_status"], "installed_unverified")
                    self.assertTrue(any("nt4 not connected" in r for r in res_unv["unverified_reasons"]))

                    # Once NT4 connects -> verified.
                    _StateHandler.payload["nt4"]["connected"] = True
                    res_ver = agent.verb_verify_service({
                        "prefix": prefix, "user": "vision", "port": port,
                        "expected_bundle_id": "b1", "expected_binary_sha256": "sha_b1",
                        "expected_nt_address": "10.56.87.2:5810",
                        "allow_no_nt": True,
                        "pre_pid": 111, "timeout_s": 0.4,
                    })
                    self.assertTrue(res_ver["ok"], res_ver)
                    self.assertEqual(res_ver["verification_status"], "verified")
                    self.assertEqual(res_ver["unverified_reasons"], [])
            finally:
                srv.shutdown()
                srv.server_close()


class Issue483HardeningTests(unittest.TestCase):
    def test_apply_storage_refuses_symlinks_without_chmod_or_chown(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = os.path.join(td, "opt", "frc-vision")
            os.makedirs(prefix, mode=0o755)
            os.makedirs(os.path.join(prefix, "bundles"), mode=0o755)
            os.makedirs(os.path.join(prefix, "config"), mode=0o755)
            os.makedirs(os.path.join(prefix, "recordings"), mode=0o755)
            # Regression: logs -> /etc must be refused by _probe_storage and _apply_storage
            # without ever calling chmod/chown/fchmod/fchown on the symlink or /etc.
            logs_link = os.path.join(prefix, "logs")
            os.symlink("/etc", logs_link)

            probe_res = agent._probe_storage({}, {"prefix": prefix, "user": "vision"})
            self.assertEqual(probe_res["status"], "fail")
            self.assertIn("symlink", probe_res["actual"])

            with mock.patch.dict(os.environ, {
                "VISION_CURRENT_USER_OVERRIDE": "root",
                "VISION_UID_OVERRIDE": "501",
                "VISION_GID_OVERRIDE": "20",
            }), mock.patch.object(agent.os, "chown", side_effect=AssertionError("os.chown must not be called")), \
                mock.patch.object(agent.os, "chmod", side_effect=AssertionError("os.chmod must not be called")), \
                mock.patch.object(agent, "run_cmd", side_effect=AssertionError("chown subprocess must not be called")):
                err = agent._apply_storage({}, {"prefix": prefix, "user": "vision"})
            self.assertIsNotNone(err)
            self.assertIn("refusing symlink", err)
            self.assertIn(logs_link, err)

            # Also verify symlink at prefix itself is refused.
            outside = os.path.join(td, "outside_target")
            os.makedirs(outside, mode=0o700)
            prefix_link = os.path.join(td, "opt", "linked-prefix")
            os.symlink(outside, prefix_link)
            with mock.patch.dict(os.environ, {
                "VISION_CURRENT_USER_OVERRIDE": "root",
                "VISION_UID_OVERRIDE": "501",
                "VISION_GID_OVERRIDE": "20",
            }), mock.patch.object(agent.os, "fchown", side_effect=AssertionError("os.fchown must not be called")):
                err2 = agent._apply_storage({}, {"prefix": prefix_link, "user": "vision"})
            self.assertIsNotNone(err2)
            self.assertIn("refusing symlink", err2)
            self.assertEqual(stat.S_IMODE(os.lstat(outside).st_mode), 0o700)

    def test_apply_storage_creates_dirs_with_fchmod_and_fchown_only_when_root_created(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = os.path.join(td, "opt", "frc-vision")
            fchown_calls = []
            target_uid = os.getuid() + 1
            target_gid = os.getgid() + 1

            def _rec_fchown(fd, uid, gid):
                fchown_calls.append((fd, uid, gid))

            with mock.patch.dict(os.environ, {
                "VISION_CURRENT_USER_OVERRIDE": "root",
                "VISION_UID_OVERRIDE": str(target_uid),
                "VISION_GID_OVERRIDE": str(target_gid),
            }), mock.patch.object(agent.os, "fchown", side_effect=_rec_fchown), \
                mock.patch.object(agent, "run_cmd", side_effect=AssertionError("subprocess chown forbidden")):
                err = agent._apply_storage({}, {"prefix": prefix, "user": "vision"})
            self.assertIsNone(err)
            # prefix + bundles + config + logs + recordings = 5 newly created directories.
            self.assertEqual(len(fchown_calls), 5)
            for _fd, uid, gid in fchown_calls:
                self.assertEqual((uid, gid), (target_uid, target_gid))
            for d in (
                prefix,
                os.path.join(prefix, "bundles"),
                os.path.join(prefix, "config"),
                os.path.join(prefix, "logs"),
                os.path.join(prefix, "recordings"),
            ):
                self.assertTrue(os.path.isdir(d))
                self.assertFalse(os.path.islink(d))
                self.assertEqual(stat.S_IMODE(os.lstat(d).st_mode), 0o755)

            # Second run when existing dirs are not root-owned (uid != 0) does NOT chown them.
            fchown_calls.clear()
            with mock.patch.dict(os.environ, {
                "VISION_CURRENT_USER_OVERRIDE": "root",
                "VISION_UID_OVERRIDE": str(target_uid),
                "VISION_GID_OVERRIDE": str(target_gid),
            }), mock.patch.object(agent.os, "fchown", side_effect=_rec_fchown):
                if os.geteuid() != 0:
                    err2 = agent._apply_storage({}, {"prefix": prefix, "user": "vision"})
                    self.assertIsNone(err2)
                    self.assertEqual(fchown_calls, [])

    def test_verify_rejects_invalid_extrinsics_even_when_degraded(self):
        base_state = {
            "bundle_id": "b1",
            "binary_sha256": "sha_b1",
            "match_lock": False,
            "system_health": {"process_uptime_s": 1.0},
            "cameras": [{
                "name": "cam0",
                "enabled": True,
                "status": "degraded",
                "os_fault": "none",
                "extrinsics_valid": False,
                "frames_captured": 10,
                "frames_processed": 10,
            }],
            "nt4": {"enabled": True, "connected": True, "resolved_address": "10.56.87.2:5810"},
        }
        err = agent._check_functional_api_state(
            base_state, "b1", "sha_b1", allow_no_camera=False, expected_nt_address="10.56.87.2:5810"
        )
        self.assertIsNotNone(err)
        self.assertIn("invalid_extrinsics", err)

        # Disabled camera with extrinsics_valid=False is ignored when enabled camera is valid.
        disabled_bad = dict(base_state, cameras=[
            {"name": "cam_dis", "enabled": False, "status": "disabled", "extrinsics_valid": False},
            {
                "name": "cam0",
                "enabled": True,
                "status": "ok",
                "os_fault": "none",
                "extrinsics_valid": True,
                "frames_captured": 10,
                "frames_processed": 10,
            },
        ])
        self.assertIsNone(agent._check_functional_api_state(
            disabled_bad, "b1", "sha_b1", allow_no_camera=False, expected_nt_address="10.56.87.2:5810"
        ))

        with tempfile.TemporaryDirectory() as td:
            prefix = os.path.join(td, "opt", "frc-vision")
            bdir = os.path.join(prefix, "bundles", "b1")
            os.makedirs(bdir)
            with open(os.path.join(bdir, "bundle_manifest.json"), "w", encoding="utf-8") as f:
                json.dump({"bundle_id": "b1", "binary_sha256": "sha_b1"}, f)
            os.symlink(os.path.join("bundles", "b1"), os.path.join(prefix, "current"))
            srv = http.server.HTTPServer(("127.0.0.1", 0), _StateHandler)
            port = srv.server_address[1]
            thr = threading.Thread(target=srv.serve_forever, daemon=True)
            thr.start()
            try:
                _StateHandler.payload = base_state
                fresh_rt = {"manager": "launchd-agent", "aqua_session": True, "loaded": True, "running": True, "pid": 888}
                with mock.patch.object(agent, "service_runtime_state", return_value=fresh_rt):
                    res = agent.verb_verify_service({
                        "prefix": prefix,
                        "user": "vision",
                        "port": port,
                        "expected_bundle_id": "b1",
                        "expected_binary_sha256": "sha_b1",
                        "expected_nt_address": "10.56.87.2:5810",
                        "pre_pid": 111,
                        "timeout_s": 0.2,
                    })
                self.assertFalse(res["ok"])
                self.assertEqual(res["failure_kind"], "invalid_extrinsics")
                self.assertIn("invalid_extrinsics", res["error"])
            finally:
                srv.shutdown()
                srv.server_close()

    def test_security_interactive_redacts_passphrases_in_output_and_exceptions(self):
        pw = "deadbeef12345678"
        with mock.patch.object(
            agent,
            "run_cmd",
            return_value=mock.MagicMock(
                returncode=50,
                stdout=f"echoed {pw} in stdout",
                stderr=f"unlock-keychain -p {pw} failed",
            ),
        ):
            p = agent._run_security_interactive(f"unlock-keychain -p {pw} /tmp/test.keychain-db")
        self.assertEqual(p.returncode, 50)
        self.assertNotIn(pw, p.stdout)
        self.assertNotIn(pw, p.stderr)
        self.assertIn("<redacted>", p.stdout)
        self.assertIn("<redacted>", p.stderr)

        p12_pw = "cafe001122334455"
        with mock.patch.object(
            agent,
            "run_cmd",
            return_value=mock.MagicMock(
                returncode=0,
                stdout="",
                stderr=f"security: import -P {p12_pw} returned -25294",
            ),
        ):
            p2 = agent._run_security_interactive(f'import "/tmp/s.p12" -k "/tmp/k" -P {p12_pw}')
        self.assertEqual(p2.returncode, 1)
        self.assertNotIn(p12_pw, p2.stderr)
        self.assertIn("<redacted>", p2.stderr)

        part_pw = "aabbccddeeff9988"
        with mock.patch.object(
            agent,
            "run_cmd",
            side_effect=OSError(f"failed running with {part_pw}"),
        ):
            with self.assertRaises(RuntimeError) as ctx:
                agent._run_security_interactive(f'set-key-partition-list -S apple: -s -k {part_pw} "/tmp/k"')
        self.assertNotIn(part_pw, str(ctx.exception))
        self.assertIn("<redacted>", str(ctx.exception))

    def test_apply_network_fails_before_mutating_network_if_rollback_script_staging_fails(self):
        with tempfile.TemporaryDirectory() as td:
            net_root = os.path.join(td, "net_tx")
            os.makedirs(net_root, mode=0o700)
            missing_recover = os.path.join(td, "nonexistent", "net_recover.py")
            cmd_calls = []

            def fake_run_cmd(argv, **_kw):
                cmd_calls.append(list(argv))
                if argv[:2] == ["networksetup", "-listallnetworkservices"]:
                    return mock.MagicMock(
                        returncode=0,
                        stdout="An asterisk (*) denotes that a network service is disabled.\nEthernet\n",
                        stderr="",
                    )
                if argv[:2] == ["networksetup", "-getinfo"]:
                    return mock.MagicMock(
                        returncode=0,
                        stdout="DHCP Configuration\nIP address: 10.0.0.50\nSubnet mask: 255.255.255.0\nRouter: 10.0.0.1\n",
                        stderr="",
                    )
                if argv[:2] == ["scutil", "--get"]:
                    return mock.MagicMock(returncode=0, stdout="old-host\n", stderr="")
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            with (
                mock.patch.object(agent, "NET_TX_DIR", net_root),
                mock.patch.object(agent, "NET_RECOVER_AGENT", missing_recover),
                mock.patch.object(agent, "_IN_MEMORY_AGENT_SOURCE", "# stdin source\n"),
                mock.patch.object(agent, "_ensure_network_recovery_daemon", return_value=False),
                mock.patch.object(agent, "run_cmd", side_effect=fake_run_cmd),
                mock.patch.object(agent, "host_os", return_value="Darwin"),
            ):
                res = agent.verb_apply_network({
                    "tx_id": "aabbccddeeff0011",
                    "iface": "Ethernet",
                    "ip": "10.56.87.11",
                    "mask": "255.255.255.0",
                    "router": "10.56.87.1",
                    "hostname": "vision-mini",
                    "user": __import__("pwd").getpwuid(os.getuid()).pw_name,
                    "rollback_timeout_s": 30,
                })

            self.assertFalse(res["ok"])
            self.assertIn("rollback recovery script", res["error"])
            # Must NEVER invoke scutil --set or networksetup -setmanual when rollback staging failed!
            for call_argv in cmd_calls:
                self.assertNotIn("--set", call_argv)
                self.assertNotIn("-setmanual", call_argv)
            # Pending tx file cleaned up on failure.
            self.assertEqual(os.listdir(net_root), [])

    def test_legacy_cli_request_result_mode_removed(self):
        rc = agent.main(["probe", "--request", "/tmp/req.json", "--result", "/tmp/res.json"])
        self.assertEqual(rc, 2)

    def test_mac_probe_platform_requires_macos_15_0_and_recovery_daemon_returns_false_on_oserror(self):
        with (
            mock.patch.object(agent, "host_arch", return_value="arm64"),
            mock.patch.object(agent, "run_cmd", return_value=mock.MagicMock(returncode=0, stdout="14.7\n", stderr="")),
        ):
            r14 = agent._mac_probe_platform({}, {})
        self.assertEqual(r14["status"], "fail")
        self.assertIn("15.0", r14["expected"])

        with (
            mock.patch.object(agent, "host_arch", return_value="arm64"),
            mock.patch.object(agent, "run_cmd", return_value=mock.MagicMock(returncode=0, stdout="15.0\n", stderr="")),
        ):
            r15 = agent._mac_probe_platform({}, {})
        self.assertEqual(r15["status"], "ok")

        with (
            mock.patch.object(agent, "host_os", return_value="Darwin"),
            mock.patch.object(agent.os, "geteuid", return_value=0),
            mock.patch.object(agent.os, "makedirs", side_effect=PermissionError("read-only fs")),
        ):
            self.assertFalse(agent._ensure_network_recovery_daemon())

    def test_setup_build_host_checks_sudo_noninteractive_and_tty_safely(self):
        # 1. Batch mode (no TTY) without passwordless sudo fails cleanly without running interactive sudo -v.
        seen_cmds = []

        def _fake_batch_cmd(argv, **kw):
            seen_cmds.append((list(argv), dict(kw)))
            if argv[:3] == ["sudo", "-n", "-v"]:
                return mock.MagicMock(returncode=1, stdout="", stderr="sudo: a password is required")
            raise AssertionError(f"unexpected interactive command in batch mode: {argv}")

        with mock.patch.object(agent, "host_os", return_value="Darwin"), \
             mock.patch.object(agent.shutil, "which", return_value=None), \
             mock.patch.object(agent.sys.stdin, "isatty", return_value=False), \
             mock.patch.object(agent, "run_cmd", side_effect=_fake_batch_cmd):
            res_batch = agent.verb_setup_build_host({})
        self.assertFalse(res_batch["ok"])
        self.assertIn("TTY", res_batch["error"])
        self.assertEqual([c[0] for c in seen_cmds], [["sudo", "-n", "-v"]])

        # 2. Interactive TTY runs sudo -v with capture=False, timeout=None when sudo -n -v fails.
        seen_cmds.clear()

        def _fake_tty_cmd(argv, **kw):
            seen_cmds.append((list(argv), dict(kw)))
            if argv[:3] == ["sudo", "-n", "-v"]:
                return mock.MagicMock(returncode=1, stdout="", stderr="password required")
            if argv == ["sudo", "-v"]:
                return mock.MagicMock(returncode=1, stdout="", stderr="auth failed")
            return mock.MagicMock(returncode=0, stdout="", stderr="")

        with mock.patch.object(agent, "host_os", return_value="Darwin"), \
             mock.patch.object(agent.shutil, "which", return_value=None), \
             mock.patch.object(agent.sys.stdin, "isatty", return_value=True), \
             mock.patch.object(agent, "run_cmd", side_effect=_fake_tty_cmd):
            res_tty = agent.verb_setup_build_host({})
        self.assertFalse(res_tty["ok"])
        self.assertEqual([c[0] for c in seen_cmds], [["sudo", "-n", "-v"], ["sudo", "-v"]])
        self.assertFalse(seen_cmds[1][1].get("capture", True))
        self.assertIsNone(seen_cmds[1][1].get("timeout"))

    def test_run_tty_executes_verb_and_rejects_symlinks(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = os.path.join(td, "opt", "frc-vision")
            os.makedirs(os.path.join(prefix, "logs"))
            with open(os.path.join(prefix, "logs", "vision_server.out.log"), "w", encoding="utf-8") as f:
                f.write("hello tty\n")
            req_path = os.path.join(td, "req.json")
            res_path = os.path.join(td, "res.json")
            with open(req_path, "w", encoding="utf-8") as f:
                json.dump({"prefix": prefix, "lines": 5}, f)
            rc = agent.main(["_run-tty", "logs", req_path, res_path])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(res_path))
            self.assertEqual(stat.S_IMODE(os.lstat(res_path).st_mode), 0o600)
            with open(res_path, encoding="utf-8") as f:
                data = json.load(f)
            self.assertTrue(data["ok"])
            self.assertIn("hello tty", data["files"]["vision_server.out.log"])

            # Symlink result path refused.
            outside = os.path.join(td, "outside.json")
            res_link = os.path.join(td, "res_link.json")
            os.symlink(outside, res_link)
            rc_bad = agent.main(["_run-tty", "logs", req_path, res_link])
            self.assertNotEqual(rc_bad, 0)
            self.assertFalse(os.path.exists(outside))

    def test_stage2_firewall_fresh_host_defers_cleanly_and_fails_closed_on_real_error(self):
        with tempfile.TemporaryDirectory() as td:
            fw_stub = os.path.join(td, "socketfilterfw")
            with open(fw_stub, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\n")
            prefix = os.path.join(td, "opt", "frc-vision")
            os.makedirs(prefix)

            def _fake_fw_enabled(argv, **_kw):
                if argv[-1] == "--getglobalstate":
                    return mock.MagicMock(returncode=0, stdout="Firewall is enabled. (State = 1)\n", stderr="")
                if argv[-1] == "--listapps":
                    return mock.MagicMock(returncode=0, stdout="ALF: total number of apps = 0\n", stderr="")
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            fw_only_items = [agent.Item("macos.firewall", agent._mac_probe_firewall, agent._mac_apply_firewall)]
            fake_ctx = {"user": "vision", "prefix": prefix}

            # 1. Fresh host (no bundle yet): probe reports advisory warn, Stage 2 apply succeeds cleanly!
            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_SOCKETFILTERFW": fw_stub,
                "VISION_HOME_OVERRIDE": td,
                "VISION_CURRENT_USER_OVERRIDE": "vision",
            }), mock.patch.object(agent, "MACOS_ITEMS", fw_only_items), \
                mock.patch.object(agent, "build_macos_ctx", return_value=fake_ctx), \
                mock.patch.object(agent, "evaluate_safety_gate", return_value={"classification": "CONFIRMED_SAFE", "code": "SERVICE_STOPPED", "runtime": {"running": False}}), \
                mock.patch.object(agent, "read_current_bundle_manifest", return_value=("", None)), \
                mock.patch.object(agent, "run_cmd", side_effect=_fake_fw_enabled):
                res_fresh = agent.verb_apply({"prefix": prefix, "user": "vision", "port": 5805})
            self.assertTrue(res_fresh["ok"], res_fresh)
            self.assertEqual(res_fresh["errors"], [])
            self.assertEqual(res_fresh["items"][0]["status"], "warn")
            self.assertIn("deploy", res_fresh["items"][0]["detail"].lower())

            # 2. Real socketfilterfw error on fresh host MUST still fail closed!
            def _fake_fw_error(argv, **_kw):
                return mock.MagicMock(returncode=1, stdout="", stderr="permission denied")

            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_SOCKETFILTERFW": fw_stub,
                "VISION_HOME_OVERRIDE": td,
                "VISION_CURRENT_USER_OVERRIDE": "vision",
            }), mock.patch.object(agent, "MACOS_ITEMS", fw_only_items), \
                mock.patch.object(agent, "build_macos_ctx", return_value=fake_ctx), \
                mock.patch.object(agent, "evaluate_safety_gate", return_value={"classification": "CONFIRMED_SAFE", "code": "SERVICE_STOPPED", "runtime": {"running": False}}), \
                mock.patch.object(agent, "read_current_bundle_manifest", return_value=("", None)), \
                mock.patch.object(agent, "run_cmd", side_effect=_fake_fw_error):
                res_err = agent.verb_apply({"prefix": prefix, "user": "vision", "port": 5805})
            self.assertFalse(res_err["ok"])
            self.assertEqual(res_err["items"][0]["status"], "fail")

            # 3. Once bundle DOES exist, persistent unallowed firewall MUST fail closed!
            os.makedirs(os.path.join(prefix, "FRCVisionServer.app", "Contents", "MacOS"))
            with open(os.path.join(prefix, "FRCVisionServer.app", "Contents", "MacOS", "vision_server"), "w", encoding="utf-8") as f:
                f.write("bin")
            with mock.patch.dict(os.environ, {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_SOCKETFILTERFW": fw_stub,
                "VISION_HOME_OVERRIDE": td,
                "VISION_CURRENT_USER_OVERRIDE": "vision",
            }), mock.patch.object(agent, "MACOS_ITEMS", fw_only_items), \
                mock.patch.object(agent, "build_macos_ctx", return_value=fake_ctx), \
                mock.patch.object(agent, "evaluate_safety_gate", return_value={"classification": "CONFIRMED_SAFE", "code": "SERVICE_STOPPED", "runtime": {"running": False}}), \
                mock.patch.object(agent, "read_current_bundle_manifest", return_value=("", None)), \
                mock.patch.object(agent, "run_cmd", side_effect=_fake_fw_enabled):
                res_post = agent.verb_apply({"prefix": prefix, "user": "vision", "port": 5805})
            self.assertFalse(res_post["ok"])
            self.assertTrue(any("macos.firewall" in e for e in res_post["errors"]))

    def test_clean_preserves_offline_pit_caches_by_default_and_respects_flags(self):
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            prefix = os.path.join(td, "opt", "frc-vision")
            for sub in ("bundles/b1", "bundles/b2", "bundles/b3", "config", "logs", "recordings"):
                os.makedirs(os.path.join(prefix, sub))
            os.symlink(os.path.join("bundles", "b3"), os.path.join(prefix, "current"))
            os.symlink(os.path.join("bundles", "b2"), os.path.join(prefix, "previous"))
            # Ensure b1 is oldest.
            os.utime(os.path.join(prefix, "bundles", "b1"), (1000, 1000))
            os.utime(os.path.join(prefix, "bundles", "b2"), (2000, 2000))
            os.utime(os.path.join(prefix, "bundles", "b3"), (3000, 3000))

            rb_cache = os.path.join(home, ".cache", "frc-vision-remote-build", "vision")
            bz_cache = os.path.join(home, ".cache", "frc-vision-bazel-disk", "cas")
            repo_cache = os.path.join(home, ".cache", "frc-vision-bazel-repo", "content_addressable")
            ag_dir = os.path.join(home, ".cache", "frc-vision")
            os.makedirs(rb_cache)
            os.makedirs(bz_cache)
            os.makedirs(repo_cache)
            os.makedirs(ag_dir)
            with open(os.path.join(rb_cache, "src.cc"), "w", encoding="utf-8") as f:
                f.write("cached repo\n")
            with open(os.path.join(bz_cache, "obj.bin"), "wb") as f:
                f.write(b"bazel-disk-cache")
            with open(os.path.join(repo_cache, "mod.tar.gz"), "wb") as f:
                f.write(b"bazel-repo-cache")
            stale_agent = os.path.join(ag_dir, "agent-old.py")
            with open(stale_agent, "w", encoding="utf-8") as f:
                f.write("# old\n")

            with mock.patch.dict(os.environ, {"HOME": home}):
                # 1. --bundles-only preserves ALL offline build caches AND stale agent files.
                cl_bo = agent.verb_clean({"prefix": prefix, "keep": 1, "bundles_only": True, "apply": True})
                self.assertTrue(cl_bo["ok"], cl_bo)
                self.assertFalse(os.path.exists(os.path.join(prefix, "bundles", "b1")))
                self.assertTrue(os.path.isdir(rb_cache))
                self.assertTrue(os.path.isdir(bz_cache))
                self.assertTrue(os.path.isdir(repo_cache))
                self.assertTrue(os.path.isfile(stale_agent))
                self.assertEqual(cl_bo["cache_targets"], [])
                self.assertEqual(len(cl_bo["preserved_caches"]), 3)

                # 2. Default clean (and --keep-cache) STILL preserves offline build/Bazel caches!
                cl_def = agent.verb_clean({"prefix": prefix, "keep": 1, "apply": True})
                self.assertTrue(cl_def["ok"], cl_def)
                self.assertTrue(os.path.isdir(rb_cache))
                self.assertTrue(os.path.isdir(bz_cache))
                self.assertTrue(os.path.isdir(repo_cache))
                self.assertEqual(len(cl_def["preserved_caches"]), 3)

                cl_kc = agent.verb_clean({"prefix": prefix, "keep": 1, "keep_cache": True, "apply": True})
                self.assertTrue(cl_kc["ok"], cl_kc)
                self.assertTrue(os.path.isdir(rb_cache))
                self.assertTrue(os.path.isdir(bz_cache))
                self.assertTrue(os.path.isdir(repo_cache))

                # 3. Conflicting include_cache + keep_cache/bundles_only fails closed.
                with self.assertRaises(ValueError):
                    agent.verb_clean({"prefix": prefix, "keep": 1, "include_cache": True, "keep_cache": True})
                with self.assertRaises(ValueError):
                    agent.verb_clean({"prefix": prefix, "keep": 1, "include_cache": True, "bundles_only": True})

                # 4. Explicit include_cache=True removes offline build/Bazel caches while preserving config/logs/recordings.
                cl_inc = agent.verb_clean({"prefix": prefix, "keep": 1, "include_cache": True, "apply": True})
                self.assertTrue(cl_inc["ok"], cl_inc)
                self.assertFalse(os.path.exists(os.path.join(home, ".cache", "frc-vision-remote-build")))
                self.assertFalse(os.path.exists(os.path.join(home, ".cache", "frc-vision-bazel-disk")))
                self.assertFalse(os.path.exists(os.path.join(home, ".cache", "frc-vision-bazel-repo")))
                self.assertTrue(os.path.isdir(os.path.join(prefix, "config")))
                self.assertTrue(os.path.isdir(os.path.join(prefix, "logs")))
                self.assertTrue(os.path.isdir(os.path.join(prefix, "recordings")))

    def test_logs_reads_bounded_tail_without_slurping_and_rotates_oversized_logs(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = os.path.join(td, "opt", "frc-vision")
            logs_dir = os.path.join(prefix, "logs")
            os.makedirs(logs_dir)
            out_log = os.path.join(logs_dir, "vision_server.out.log")
            err_log = os.path.join(logs_dir, "vision_server.err.log")

            # Write > 400 KiB of log lines so reading the tail must seek from end
            # rather than calling f.readlines() on the entire file.
            line_payload = "x" * 100
            with open(out_log, "w", encoding="utf-8") as f:
                for idx in range(4000):
                    f.write(f"line-{idx:05d} {line_payload}\n")

            res = agent.verb_logs({"prefix": prefix, "lines": 5})
            self.assertTrue(res["ok"], res)
            got_lines = res["files"]["vision_server.out.log"].splitlines()
            self.assertEqual(len(got_lines), 5)
            self.assertTrue(got_lines[0].startswith("line-03995 "))
            self.assertTrue(got_lines[-1].startswith("line-03999 "))
            self.assertGreater(res["sizes_bytes"]["vision_server.out.log"], 400_000)

            # Single giant line exceeding byte cap is bounded (never slurps unbounded bytes).
            with open(err_log, "w", encoding="utf-8") as f:
                f.write("A" * 600_000)
            res_cap = agent.verb_logs({"prefix": prefix, "lines": 20})
            self.assertTrue(res_cap["ok"], res_cap)
            self.assertLessEqual(
                len(res_cap["files"]["vision_server.err.log"].encode("utf-8")),
                agent.MAX_LOG_TAIL_BYTES,
            )
            self.assertTrue(res_cap["truncated_by_byte_cap"]["vision_server.err.log"])

            # Symlink log file is refused safely.
            secret_file = os.path.join(td, "secret.txt")
            with open(secret_file, "w", encoding="utf-8") as f:
                f.write("do-not-read\n")
            os.unlink(err_log)
            os.symlink(secret_file, err_log)
            res_sym = agent.verb_logs({"prefix": prefix, "lines": 5})
            self.assertNotIn("do-not-read", res_sym["files"]["vision_server.err.log"])
            os.unlink(err_log)

            # Safe rotation guard: rotates oversized log, keeps bounded tail backup,
            # truncates active file in-place (preserving inode for O_APPEND FDs).
            orig_ino = os.stat(out_log).st_ino
            rotated = agent._rotate_oversized_logs(
                prefix,
                max_bytes=100_000,
                max_backups=2,
                backup_max_bytes=16_384,
            )
            self.assertIn("vision_server.out.log", rotated)
            self.assertEqual(os.stat(out_log).st_ino, orig_ino)
            self.assertEqual(os.stat(out_log).st_size, 0)
            backup1 = out_log + ".1"
            self.assertTrue(os.path.isfile(backup1))
            self.assertLessEqual(os.stat(backup1).st_size, 16_384 + 256)
            with open(backup1, encoding="utf-8") as bf:
                b_txt = bf.read()
            self.assertIn("line-03999", b_txt)
            self.assertIn("truncated", b_txt.lower())

            # Second rotation shifts .1 -> .2 and never exceeds max_backups=2.
            with open(out_log, "w", encoding="utf-8") as f:
                f.write("B" * 120_000)
            agent._rotate_oversized_logs(prefix, max_bytes=100_000, max_backups=2, backup_max_bytes=16_384)
            self.assertTrue(os.path.isfile(out_log + ".1"))
            self.assertTrue(os.path.isfile(out_log + ".2"))
            self.assertFalse(os.path.exists(out_log + ".3"))

    def test_verify_service_auto_rollback_verifies_rolled_back_service_health(self):
        native_bin = _find_native_help_binary()
        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            os.makedirs(home)
            prefix = os.path.join(td, "opt", "frc-vision")
            b1_dir = os.path.join(prefix, "bundles", "b1")
            b2_dir = os.path.join(prefix, "bundles", "b2")
            for bid, bdir in (("b1", b1_dir), ("b2", b2_dir)):
                os.makedirs(bdir)
                _copy_file(native_bin, os.path.join(bdir, "vision_server"))
                with open(os.path.join(bdir, "bundle_manifest.json"), "w", encoding="utf-8") as f:
                    json.dump({"bundle_id": bid, "binary_sha256": f"sha_{bid}"}, f)
            os.symlink(os.path.join("bundles", "b2"), os.path.join(prefix, "current"))
            os.symlink(os.path.join("bundles", "b1"), os.path.join(prefix, "previous"))

            srv = http.server.HTTPServer(("127.0.0.1", 0), _StateHandler)
            port = srv.server_address[1]
            thr = threading.Thread(target=srv.serve_forever, daemon=True)
            thr.start()
            try:
                pid_state = {"pid": 888}
                _StateHandler.payload = {
                    "bundle_id": "b2",
                    "binary_sha256": "sha_b2",
                    "match_lock": False,
                    "system_health": {"process_uptime_s": 1.0},
                    "cameras": [{"name": "cam0", "enabled": True, "status": "fault", "os_fault": "open_failed"}],
                    "nt4": {"enabled": True, "connected": True, "resolved_address": "10.56.87.2:5810"},
                }

                def _fake_rt(_user):
                    return {"manager": "launchd-agent", "aqua_session": True, "loaded": True, "running": True, "pid": pid_state["pid"]}

                def _fake_restart(_req):
                    # Simulate rollback restart bringing b1 up under a new PID.
                    pid_state["pid"] = 999
                    _StateHandler.payload = {
                        "bundle_id": "b1",
                        "binary_sha256": "sha_b1",
                        "match_lock": False,
                        "system_health": {"process_uptime_s": 0.5},
                        "cameras": [{
                            "name": "cam0",
                            "enabled": True,
                            "status": "ok",
                            "os_fault": "none",
                            "frames_captured": 5,
                            "frames_processed": 5,
                        }],
                        "nt4": {"enabled": True, "connected": True, "resolved_address": "10.56.87.2:5810"},
                    }
                    return {"ok": True, "manager": "launchd-agent", "pre_pid": 888}

                def _fake_run(argv, **_kw):
                    if argv[1:] == ["--help"]:
                        return mock.MagicMock(returncode=0, stdout="", stderr="")
                    return mock.MagicMock(returncode=0, stdout="", stderr="")

                with mock.patch.dict(os.environ, {
                    "VISION_HOST_OS_OVERRIDE": "Darwin",
                    "VISION_HOME_OVERRIDE": home,
                    "VISION_UID_OVERRIDE": "501",
                    "VISION_CURRENT_USER_OVERRIDE": "vision",
                }), mock.patch.object(agent, "service_runtime_state", side_effect=_fake_rt), \
                    mock.patch.object(agent, "check_binary_arch", return_value=None), \
                    mock.patch.object(agent, "run_cmd", side_effect=_fake_run), \
                    mock.patch.object(agent, "verb_gate_and_restart", side_effect=_fake_restart):
                    res = agent.verb_verify_service({
                        "prefix": prefix,
                        "user": "vision",
                        "port": port,
                        "expected_bundle_id": "b2",
                        "expected_binary_sha256": "sha_b2",
                        "pre_pid": 111,
                        "timeout_s": 0.3,
                        "auto_rollback": True,
                    })
                self.assertFalse(res["ok"])
                self.assertTrue(res["rolled_back"])
                self.assertIn("rollback_verify", res)
                self.assertTrue(res["rollback_verify"]["ok"], res["rollback_verify"])
                self.assertEqual(res["rollback_verify"]["manifest"]["bundle_id"], "b1")
            finally:
                srv.shutdown()
                srv.server_close()

    def test_custom_developer_id_lookup_prefers_user_keychain_even_when_local_signing_keychain_exists(self):
        dev_id = "Developer ID Application: Team 5687 (ABCDE12345)"
        dev_sha1 = "0123456789ABCDEF0123456789ABCDEF01234567"
        with tempfile.TemporaryDirectory() as td:
            kc = os.path.join(td, "Library", "Keychains", agent.SIGNING_KEYCHAIN_NAME)
            pw_file = os.path.join(td, ".config", "frc-vision", "signing-keychain.pass")
            os.makedirs(os.path.dirname(kc), exist_ok=True)
            os.makedirs(os.path.dirname(pw_file), exist_ok=True)
            with open(kc, "w", encoding="utf-8") as f:
                f.write("local-kc")
            os.chmod(kc, 0o600)
            with open(pw_file, "w", encoding="utf-8") as f:
                f.write("deadbeef01234567\n")
            os.chmod(pw_file, 0o600)

            seen_cmds = []

            def _fake_dev_id_run(argv, **_kw):
                seen_cmds.append(list(argv))
                if argv[:4] == ["security", "find-identity", "-v", "-p"]:
                    # Dedicated local keychain has ONLY local signer; default user keychain has Developer ID.
                    if len(argv) == 6 and argv[5] == kc:
                        return mock.MagicMock(returncode=0, stdout='  1) 111111 "FRC Vision Local Signer"\n', stderr="")
                    return mock.MagicMock(
                        returncode=0,
                        stdout=f'  1) {dev_sha1} "{dev_id}"\n     1 valid identities found\n',
                        stderr="",
                    )
                if argv[:3] == ["security", "find-identity", "-p"]:
                    if len(argv) == 5 and argv[4] == kc:
                        return mock.MagicMock(returncode=0, stdout='  1) 111111 "FRC Vision Local Signer"\n', stderr="")
                    return mock.MagicMock(
                        returncode=0,
                        stdout=f'  1) {dev_sha1} "{dev_id}"\n',
                        stderr="",
                    )
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            env_patch = {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_SIGNING_KEYCHAIN": kc,
                "VISION_SIGNING_PASS_FILE": pw_file,
                "VISION_HOME_OVERRIDE": td,
                "VISION_UID_OVERRIDE": "501",
                "VISION_CURRENT_USER_OVERRIDE": "vision",
            }
            with mock.patch.dict(os.environ, env_patch), \
                 mock.patch.object(agent.shutil, "which", return_value="/usr/bin/tool"), \
                 mock.patch.object(agent, "run_cmd", side_effect=_fake_dev_id_run):
                # 1. _codesign_macos_bundle MUST NOT pass --keychain <local_kc> for Developer ID in login keychain!
                err, used = agent._codesign_macos_bundle("/tmp/FRCVisionServer.app", dev_id, user="vision")
                self.assertIsNone(err)
                self.assertEqual(used, dev_id)
                cs_cmds = [c for c in seen_cmds if c and c[0] == "codesign" and "--sign" in c]
                self.assertEqual(len(cs_cmds), 1)
                self.assertNotIn("--keychain", cs_cmds[0])

                # 2. _mac_probe_signing finds Developer ID in user keychain even when local signing keychain exists!
                probe = agent._mac_probe_signing({"sign_identity": dev_id}, {"user": "vision"})
                self.assertEqual(probe["status"], "ok", probe)

                # 3. ensure_local_signing_identity finds Developer ID without forging a self-signed cert via openssl!
                seen_cmds.clear()
                err_e, used_e, kc_e = agent.ensure_local_signing_identity("vision", identity_name=dev_id)
                self.assertIsNone(err_e)
                self.assertEqual(used_e, dev_id)
                self.assertEqual(kc_e, "")
                self.assertFalse(any(c and c[0] == "openssl" for c in seen_cmds))

                # 4. 40-char SHA-1 fingerprint lookup matches identity cleanly.
                self.assertTrue(agent._identity_exists_in_keychain(dev_sha1))

                # 5. Missing Apple Developer ID MUST fail closed instead of forging a self-signed cert!
                seen_cmds.clear()
                err_m, _, _ = agent.ensure_local_signing_identity(
                    "vision",
                    identity_name="Developer ID Application: Missing Team (9999999999)",
                )
                self.assertIsNotNone(err_m)
                self.assertIn("not found", err_m.lower())
                self.assertFalse(any(c and c[0] == "openssl" for c in seen_cmds))


class DeployAuditHardeningTest(unittest.TestCase):
    def test_fetch_json_bypasses_http_proxy_on_loopback(self):
        class _Handler(_StateHandler):
            payload = {"ok": True, "proxy_bypass": "yes"}

        srv = http.server.HTTPServer(("127.0.0.1", 0), _Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            proxy_env = {
                "HTTP_PROXY": "http://127.0.0.1:1",
                "http_proxy": "http://127.0.0.1:1",
                "NO_PROXY": "",
                "no_proxy": "",
            }
            with mock.patch.dict(os.environ, proxy_env):
                code, data, err = agent.fetch_json(f"http://127.0.0.1:{port}/api/state", timeout=2.0)
            self.assertEqual(code, 200, err)
            self.assertEqual(data, {"ok": True, "proxy_bypass": "yes"})
        finally:
            srv.shutdown()
            srv.server_close()

    def test_validate_port_rejects_bool_and_non_int(self):
        self.assertEqual(agent.validate_port(5805, "port"), 5805)
        for bad in (True, False, "5805", 5805.0, None, 0, -1, 65536):
            with self.assertRaises(ValueError, msg=f"expected ValueError for {bad!r}"):
                agent.validate_port(bad, "port")

    def test_restore_network_state_clears_previously_unset_hostname(self):
        cmds = []

        def _fake_cmd(argv, **_kw):
            cmds.append(list(argv))
            return mock.MagicMock(returncode=0, stdout="", stderr="")

        with mock.patch.object(agent, "run_cmd", side_effect=_fake_cmd):
            ok = agent._restore_network_state(
                "Ethernet",
                {"mode": "dhcp"},
                {"ComputerName": "Mac", "LocalHostName": "Mac", "HostName": ""},
            )
        self.assertTrue(ok)
        self.assertIn(["scutil", "--set", "ComputerName", "Mac"], cmds)
        self.assertIn(["scutil", "--set", "LocalHostName", "Mac"], cmds)
        self.assertIn(["scutil", "--set", "HostName", ""], cmds)

    def test_install_restores_current_symlink_on_post_swap_failure(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = os.path.join(td, "opt", "frc-vision")
            home = os.path.join(td, "home")
            stage = os.path.join(td, "stage")
            os.makedirs(home)
            os.makedirs(os.path.join(prefix, "bundles", "b_old"))
            os.makedirs(os.path.join(prefix, "bundles", "b_older"))
            os.symlink(os.path.join("bundles", "b_old"), os.path.join(prefix, "current"))
            os.symlink(os.path.join("bundles", "b_older"), os.path.join(prefix, "previous"))
            # Pre-existing real read-only canonical FRCVisionServer.app directory.
            canonical_app = os.path.join(prefix, "FRCVisionServer.app")
            os.makedirs(os.path.join(canonical_app, "Contents"))
            with open(os.path.join(canonical_app, "Contents", "Info.plist"), "wb") as pf:
                plistlib.dump(agent._build_bundle_info_plist("b_old"), pf, fmt=plistlib.FMT_XML, sort_keys=True)
            agent._make_readonly_tree(canonical_app)

            os.makedirs(os.path.join(stage, "web", "dist"))
            os.makedirs(os.path.join(stage, "layouts"))
            _make_macho_stub(os.path.join(stage, "vision_server"), arm64=True)
            with open(os.path.join(stage, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                f.write("<html>ok</html>")
            with open(os.path.join(stage, "layouts", "2026-rebuilt-welded.json"), "w", encoding="utf-8") as f:
                f.write("{}")

            real_rename = os.rename

            def _fail_on_staging_rename(src, dst):
                if os.path.basename(src).startswith(".FRCVisionServer.app.staging.") and dst == canonical_app:
                    raise OSError("simulated canonical .app swap failure")
                return real_rename(src, dst)

            env = {
                "VISION_HOST_OS_OVERRIDE": "Darwin",
                "VISION_HOST_ARCH_OVERRIDE": "arm64",
                "VISION_HOME_OVERRIDE": home,
                "VISION_CURRENT_USER_OVERRIDE": "vision",
            }
            with mock.patch.dict(os.environ, env), \
                 mock.patch.object(agent, "run_cmd", return_value=mock.MagicMock(returncode=0, stdout="", stderr="")), \
                 mock.patch.object(agent, "_codesign_macos_bundle", return_value=(None, "ad-hoc")), \
                 mock.patch.object(agent, "_gate_allowed", return_value=(True, {"classification": "CONFIRMED_SAFE", "code": "OK"})), \
                 mock.patch.object(agent.os, "rename", side_effect=_fail_on_staging_rename):
                res = agent._install_bundle_from_parts(
                    prefix=prefix, user="vision", port=5805,
                    binary_src=os.path.join(stage, "vision_server"),
                    web_dist_src=os.path.join(stage, "web", "dist"),
                    layouts_src_dir=os.path.join(stage, "layouts"),
                    layout_name="2026-rebuilt-welded.json",
                    nt_team=5687, nt_host="", nt_port=5810,
                    sign_identity="-", git_revision="deadbeef1234",
                    git_dirty=False, gpu_apriltags_revision="abcd", force=False,
                )
            self.assertFalse(res["ok"])
            self.assertEqual(os.readlink(os.path.join(prefix, "current")), os.path.join("bundles", "b_old"))
            self.assertEqual(os.readlink(os.path.join(prefix, "previous")), os.path.join("bundles", "b_older"))
            self.assertTrue(os.path.isdir(os.path.realpath(os.path.join(prefix, "current"))))
            # Pre-existing canonical FRCVisionServer.app must be restored intact with original version & mode.
            self.assertTrue(os.path.isdir(canonical_app) and not os.path.islink(canonical_app))
            self.assertEqual(stat.S_IMODE(os.lstat(canonical_app).st_mode), 0o555)
            with open(os.path.join(canonical_app, "Contents", "Info.plist"), "rb") as pf:
                self.assertEqual(plistlib.load(pf)["CFBundleVersion"], "b_old")
            leftovers = [n for n in os.listdir(prefix) if n.startswith(".FRCVisionServer.app.")]
            self.assertEqual(leftovers, [])

    def test_rollback_fails_closed_when_current_equals_previous(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = os.path.join(td, "opt", "frc-vision")
            os.makedirs(os.path.join(prefix, "bundles", "b1"))
            os.symlink(os.path.join("bundles", "b1"), os.path.join(prefix, "current"))
            os.symlink(os.path.join("bundles", "b1"), os.path.join(prefix, "previous"))
            with mock.patch.object(agent, "_gate_allowed", return_value=(True, {"classification": "CONFIRMED_SAFE", "code": "OK"})):
                rb = agent.verb_rollback({"prefix": prefix, "user": "vision", "port": 5805})
            self.assertFalse(rb["ok"])
            self.assertIn("same bundle", rb["error"])

    def test_linux_gate_and_restart_autowrites_missing_unit_and_checks_daemon_reload(self):
        with tempfile.TemporaryDirectory() as td:
            prefix = os.path.join(td, "opt", "frc-vision")
            home = os.path.join(td, "home")
            unit_path = os.path.join(td, "systemd", "frc-vision.service")
            os.makedirs(prefix)
            os.makedirs(home)

            seen_cmds = []

            def _fake_ok(argv, **_kw):
                seen_cmds.append(list(argv))
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            env = {
                "VISION_HOST_OS_OVERRIDE": "Linux",
                "VISION_HOME_OVERRIDE": home,
                "VISION_CURRENT_USER_OVERRIDE": "vision",
                "VISION_SYSTEMD_UNIT_PATH": unit_path,
            }
            with mock.patch.dict(os.environ, env), \
                 mock.patch.object(agent, "_gate_allowed", return_value=(True, {"classification": "CONFIRMED_SAFE", "code": "OK", "runtime": {"pid": 11}})), \
                 mock.patch.object(agent, "run_cmd", side_effect=_fake_ok):
                res = agent.verb_gate_and_restart({"prefix": prefix, "user": "vision", "port": 5805, "enable_boot": False})
            self.assertTrue(res["ok"], res)
            self.assertTrue(os.path.isfile(unit_path))
            self.assertEqual(seen_cmds, [
                ["systemctl", "daemon-reload"],
                ["systemctl", "restart", agent.SYSTEMD_UNIT],
            ])

            # daemon-reload failure must fail closed without calling systemctl restart.
            os.unlink(unit_path)
            seen_cmds.clear()

            def _fake_dr_fail(argv, **_kw):
                seen_cmds.append(list(argv))
                if argv == ["systemctl", "daemon-reload"]:
                    return mock.MagicMock(returncode=1, stdout="", stderr="dbus unavailable")
                return mock.MagicMock(returncode=0, stdout="", stderr="")

            with mock.patch.dict(os.environ, env), \
                 mock.patch.object(agent, "_gate_allowed", return_value=(True, {"classification": "CONFIRMED_SAFE", "code": "OK", "runtime": {}})), \
                 mock.patch.object(agent, "run_cmd", side_effect=_fake_dr_fail):
                res_fail = agent.verb_gate_and_restart({"prefix": prefix, "user": "vision", "port": 5805, "enable_boot": False})
            self.assertFalse(res_fail["ok"])
            self.assertIn("daemon-reload", res_fail["error"])
            self.assertEqual(seen_cmds, [["systemctl", "daemon-reload"]])

    def test_mac_probe_user_prefs_queries_via_run_as_user(self):
        seen_cmds = []

        def _fake_cmd(argv, **_kw):
            seen_cmds.append(list(argv))
            if "NSAppSleepDisabled" in argv:
                return mock.MagicMock(returncode=0, stdout="1\n", stderr="")
            if "DialogType" in argv:
                return mock.MagicMock(returncode=0, stdout="none\n", stderr="")
            return mock.MagicMock(returncode=0, stdout="", stderr="")

        with mock.patch.dict(os.environ, {"VISION_CURRENT_USER_OVERRIDE": "root"}), \
             mock.patch.object(agent, "run_cmd", side_effect=_fake_cmd):
            res = agent._mac_probe_user_prefs({}, {"user": "vision"})
        self.assertEqual(res["status"], "ok", res)
        self.assertEqual(seen_cmds, [
            ["sudo", "-H", "-u", "vision", "--", "defaults", "read", "-g", "NSAppSleepDisabled"],
            ["sudo", "-H", "-u", "vision", "--", "defaults", "read", "com.apple.CrashReporter", "DialogType"],
        ])

    def test_bazelisk_fallback_in_toolchain_setup_and_remote_build(self):
        def _only_bazelisk(name, path=None):
            del path
            return {"git": "/usr/bin/git", "curl": "/usr/bin/curl", "bazelisk": "/usr/local/bin/bazelisk"}.get(name)

        with mock.patch.object(agent.shutil, "which", side_effect=_only_bazelisk):
            probe = agent._probe_toolchain({"build_host": True}, {})
            self.assertEqual(probe["status"], "ok", probe)
            self.assertIn("bazelisk", probe["actual"])

            with mock.patch.dict(os.environ, {"VISION_HOST_OS_OVERRIDE": "Linux"}):
                bh = agent.verb_setup_build_host({})
            self.assertTrue(bh["ok"], bh)
            self.assertEqual(bh["bazel"], "/usr/local/bin/bazelisk")

            with tempfile.TemporaryDirectory() as td:
                repo_dir = os.path.join(td, ".cache", "frc-vision-remote-build", "vision")
                bin_dir = os.path.join(repo_dir, "bazel-bin", "server")
                os.makedirs(bin_dir)
                with open(os.path.join(bin_dir, "vision_server"), "wb") as f:
                    f.write(b"\x00")
                cmds = []
                with mock.patch.dict(os.environ, {"HOME": td}), \
                     mock.patch.object(agent, "run_cmd", side_effect=lambda argv, **_kw: (cmds.append(list(argv)), mock.MagicMock(returncode=0, stdout="", stderr=""))[1]):
                    rb = agent.verb_remote_build({"repo_name": "vision", "install": False})
                self.assertTrue(rb["ok"], rb)
                self.assertEqual(cmds[0][0], "/usr/local/bin/bazelisk")

    def test_verb_install_constrains_stage_rel_and_never_wipes_home(self):
        with tempfile.TemporaryDirectory() as td:
            sentinel = os.path.join(td, "keep.txt")
            with open(sentinel, "w", encoding="utf-8") as f:
                f.write("important")
            docs_dir = os.path.join(td, "Documents")
            os.makedirs(docs_dir)
            doc_sentinel = os.path.join(docs_dir, "notes.txt")
            with open(doc_sentinel, "w", encoding="utf-8") as f:
                f.write("notes")
            with mock.patch.dict(os.environ, {"HOME": td}):
                for bad_rel in ("", ".", "..", "Documents", ".cache/frc-vision-remote-build/stage_short", ".cache/other/stage_0123456789abcdef"):
                    with self.assertRaises(ValueError, msg=f"stage_rel={bad_rel!r} should be rejected"):
                        agent.verb_install({"prefix": "/opt/frc-vision", "stage_rel": bad_rel, "cleanup_stage": True})
                # Symlink inside .cache must also be rejected before touching filesystem.
                os.makedirs(os.path.join(td, ".cache", "frc-vision-remote-build"), exist_ok=True)
                sym_stage = os.path.join(td, ".cache", "frc-vision-remote-build", "stage_0123456789abcdef")
                os.symlink(docs_dir, sym_stage)
                with self.assertRaises(ValueError):
                    agent.verb_install({
                        "prefix": "/opt/frc-vision",
                        "stage_rel": ".cache/frc-vision-remote-build/stage_0123456789abcdef",
                        "cleanup_stage": True,
                    })
            self.assertTrue(os.path.isfile(sentinel))
            self.assertTrue(os.path.isfile(doc_sentinel))

    def test_netmask_ipv4_logs_clean_and_systemd_unit_hardening(self):
        with self.assertRaises(ValueError):
            agent.validate_ipv4_host("255.255.255.255", "ip")
        for bad_mask in ("0.0.0.0", "255.255.255.255", "255.0.255.0"):
            with self.assertRaises(ValueError):
                agent.validate_netmask(bad_mask)
        self.assertEqual(agent.validate_netmask("255.255.255.0"), "255.255.255.0")

        with tempfile.TemporaryDirectory() as td:
            for bad_lines in (0, -5, True, agent.MAX_LOG_TAIL_LINES + 1, "abc"):
                with self.assertRaises(ValueError):
                    agent.verb_logs({"prefix": td, "lines": bad_lines})
            for bad_keep in (0, -1, True, "abc"):
                with self.assertRaises(ValueError):
                    agent.verb_clean({"prefix": td, "keep": bad_keep})

            unit_path = os.path.join(td, "frc-vision.service")
            with mock.patch.dict(os.environ, {"VISION_SYSTEMD_UNIT_PATH": unit_path}):
                written = agent._write_linux_systemd_unit("vision", "/opt/frc-vision")
                self.assertEqual(written, unit_path)
                self.assertEqual(stat.S_IMODE(os.stat(unit_path).st_mode), 0o644)

                sym_unit = os.path.join(td, "sym.service")
                os.symlink(unit_path, sym_unit)
            with mock.patch.dict(os.environ, {"VISION_SYSTEMD_UNIT_PATH": sym_unit}):
                with self.assertRaises(ValueError):
                    agent._write_linux_systemd_unit("vision", "/opt/frc-vision")


if __name__ == "__main__":
    unittest.main()
