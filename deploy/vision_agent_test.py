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
import sys
import tempfile
import threading
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import vision_agent as agent  # noqa: E402


STDLIB_MODULES = {
    "argparse", "datetime", "grp", "hashlib", "ipaddress", "json", "os",
    "platform", "plistlib", "pwd", "re", "secrets", "shutil", "stat",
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


class StdlibAstGateTest(unittest.TestCase):
    def test_python39_stdlib_only(self):
        src_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "vision_agent.py")
        with open(src_path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=src_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    self.assertIn(top, STDLIB_MODULES, f"non-stdlib import {alias.name}")
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                self.assertIn(top, STDLIB_MODULES, f"non-stdlib import {node.module}")
            self.assertNotEqual(type(node).__name__, "Match", "Python 3.10+ match syntax forbidden")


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
                "match_lock": False,
                "system_health": {"process_uptime_s": 1.0},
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
                shutil.copy2(native_bin, os.path.join(sdir, "vision_server"))
                with open(os.path.join(sdir, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                    f.write(f"<html>{tag}</html>")
                with open(os.path.join(sdir, "layouts", "2026-rebuilt-welded.json"), "w", encoding="utf-8") as f:
                    f.write('{"tags":[]}')

            _prep_stage(stage1, "v1")
            _prep_stage(stage2, "v2")
            _prep_stage(stage3, "v3")

            stopped_rt = {"manager": "systemd", "aqua_session": True, "loaded": False, "running": False, "pid": None}
            with mock.patch.object(agent, "service_runtime_state", return_value=stopped_rt), \
                 mock.patch.dict(os.environ, {"HOME": home}):
                r1 = agent._install_bundle_from_parts(
                    prefix=prefix, user="outlies", port=5999,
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
                self.assertIn(f'"{prefix}/config/vision_config.json"', run_sh)

                r2 = agent._install_bundle_from_parts(
                    prefix=prefix, user="outlies", port=5999,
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

                # Install bundle 3 so we have 3 bundles, then rollback to b2 and test clean --keep 1.
                r3 = agent._install_bundle_from_parts(
                    prefix=prefix, user="outlies", port=5999,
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
                    prefix=prefix, user="outlies", port=5999,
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
                rb = agent.verb_rollback({"prefix": prefix, "user": "outlies", "port": 5999})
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
                self.assertEqual(pl["ProgramArguments"], [f"{prefix}/current/run.sh"])
                self.assertTrue(pl["KeepAlive"])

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
            plist_dir = os.path.join(home, "Library", "LaunchAgents")
            os.makedirs(plist_dir)
            with open(os.path.join(plist_dir, "com.frc.vision.plist"), "w", encoding="utf-8") as f:
                f.write("<plist/>")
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
                    "prefix": os.path.join(td, "opt", "frc-vision"),
                    "user": "outlies",
                    "port": 5805,
                    "enable_boot": False,
                })
                self.assertTrue(res["ok"], res)
                self.assertIn(["launchctl", "kickstart", "-k", "gui/501/com.frc.vision"], seen_cmds)
                self.assertFalse(any(c[1] == "bootout" for c in seen_cmds))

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
        with tempfile.TemporaryDirectory() as td:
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

                with mock.patch.dict(os.environ, {"VISION_HOST_OS_OVERRIDE": "Darwin"}), \
                     mock.patch.object(agent, "run_cmd", side_effect=_fake_cmd):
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
                    self.assertTrue(agent._tx_is_confirmed(agent._net_tx_path(tx_id), agent._net_ack_path(tx_id), tx_id))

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
                    agent._run_rollback_timer(agent._net_tx_path(tx2), 0)
                    self.assertIn(["networksetup", "-setdhcp", "Ethernet"], restored_cmds)
                    self.assertIn(["scutil", "--set", "HostName", "orig-mini"], restored_cmds)
                    self.assertFalse(os.path.exists(agent._net_tx_path(tx2)))
            finally:
                agent.NET_TX_DIR = old_dir


if __name__ == "__main__":
    unittest.main()
