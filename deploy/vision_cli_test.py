#!/usr/bin/env python3
"""Unit tests for deploy/vision_cli.py."""

import ast
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import vision_cli as cli  # noqa: E402


STDLIB_MODULES = {
    "argparse", "hashlib", "ipaddress", "json", "os", "platform", "re",
    "secrets", "shlex", "shutil", "socket", "struct", "subprocess", "sys",
    "tempfile", "time", "typing",
}


class CliStdlibAstGateTest(unittest.TestCase):
    def test_python39_stdlib_only(self):
        src_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "vision_cli.py")
        with open(src_path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=src_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".", 1)[0], STDLIB_MODULES)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".", 1)[0], STDLIB_MODULES)
            self.assertNotEqual(type(node).__name__, "Match")


class TomlAndConfigTest(unittest.TestCase):
    def test_strict_toml_and_comment_preserving_insert(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "deploy.toml")
            orig = "# Header comment\n[robot]\nteam = 5687\n\n[vision_host]\n# keep this comment\naddress = \"10.56.87.11\"\n"
            with open(p, "w", encoding="utf-8") as f:
                f.write(orig)
            cfg = cli.resolve_config(td)
            self.assertEqual(cfg["team"], 5687)
            self.assertEqual(cfg["static_ip"], "10.56.87.11")
            self.assertEqual(cfg["prefix"], "/opt/frc-vision")
            self.assertEqual(cfg["port"], 5805)
            self.assertEqual(cfg["nt_port"], 5810)

            updated = cli._insert_toml_key(orig, "vision_host", "ssh_user", "outlies")
            self.assertIn("# keep this comment", updated)
            self.assertIn('ssh_user = "outlies"', updated)
            parsed = cli.parse_deploy_toml(updated)
            self.assertEqual(parsed["vision_host"]["ssh_user"], "outlies")

    def test_unknown_key_refused(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write("[vision_host]\nbogus_key = 1\n")
            with self.assertRaises(ValueError):
                cli.resolve_config(td)

    def test_root_ssh_user_refused(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write('[vision_host]\nssh_user = "root"\n')
            with self.assertRaises(ValueError):
                cli.resolve_config(td)
        with self.assertRaises(ValueError):
            cli.validate_host("root@10.0.0.253")

    def test_host_key_alias_added_in_ssh_opts(self):
        sess = cli.SshSession("outlies@10.56.87.11", host_key_alias="10.0.0.253")
        try:
            opts = sess.ssh_opts()
            self.assertIn("HostKeyAlias=10.0.0.253", opts)
        finally:
            sess.close()


class CliFlowTest(unittest.TestCase):
    def test_enable_boot_and_no_restart_rejected(self):
        rc = cli.main(["--repo", "/tmp", "deploy", "outlies@10.0.0.253", "--enable-boot", "--no-restart"])
        self.assertEqual(rc, 2)

    def test_select_deploy_mode(self):
        with mock.patch.object(cli.platform, "system", return_value="Linux"), \
             mock.patch.object(cli.platform, "machine", return_value="x86_64"):
            self.assertEqual(cli._select_deploy_mode("auto", "Darwin", "arm64"), "remote-build")
            self.assertEqual(cli._select_deploy_mode("auto", "Linux", "x86_64"), "push")
            self.assertEqual(cli._select_deploy_mode("push", "Darwin", "arm64"), "push")

    def test_dry_run_verbs_succeed_without_network(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write("[robot]\nteam = 5687\n[vision_host]\nprefix = \"/opt/frc-vision\"\n")
            for argv in (
                ["--repo", td, "provision", "outlies@10.0.0.253", "--dry-run"],
                ["--repo", td, "deploy", "outlies@10.0.0.253", "--allow-dirty", "--dry-run"],
                ["--repo", td, "status", "outlies@10.0.0.253", "--dry-run"],
                ["--repo", td, "rollback", "outlies@10.0.0.253", "--dry-run"],
                ["--repo", td, "logs", "outlies@10.0.0.253", "--dry-run"],
                ["--repo", td, "fetch", os.path.join(td, "out"), "outlies@10.0.0.253", "--dry-run"],
            ):
                self.assertEqual(cli.main(argv), 0, f"failed for {argv}")

    def test_dirty_tree_rejected_without_allow_dirty(self):
        with tempfile.TemporaryDirectory() as td:
            subprocess.run(["git", "-C", td, "init", "-q"], check=True)
            subprocess.run(["git", "-C", td, "config", "user.email", "t@example.com"], check=True)
            subprocess.run(["git", "-C", td, "config", "user.name", "T"], check=True)
            f1 = os.path.join(td, "a.txt")
            with open(f1, "w", encoding="utf-8") as f:
                f.write("1\n")
            subprocess.run(["git", "-C", td, "add", "a.txt"], check=True)
            subprocess.run(["git", "-C", td, "commit", "-q", "-m", "init"], check=True)
            with open(f1, "w", encoding="utf-8") as f:
                f.write("2\n")
            with self.assertRaises(RuntimeError):
                cli.check_git_clean(td, allow_dirty=False)
            rev, dirty, _ = cli.check_git_clean(td, allow_dirty=True)
            self.assertTrue(rev)
            self.assertTrue(dirty)

    def test_network_provision_uses_host_key_alias_on_confirm(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write(
                    '[vision_host]\naddress = "10.56.87.11"\nmask = "255.255.255.0"\n'
                    'router = "10.56.87.1"\nssh_user = "outlies"\nhostname = "vision-mini"\nbuild_host = false\n'
                )
            seen_sessions = []

            class FakeSession:
                def __init__(self, target, dry_run=False, host_key_alias=""):
                    self.target = target
                    self.host_key_alias = host_key_alias
                    seen_sessions.append((target, host_key_alias))

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return None

                def close(self):
                    pass

                def stage0_probe(self):
                    return {"os": "Darwin", "arch": "arm64", "clt_ok": True, "filevault": "FileVault is Off.", "ssh_connection": ""}

                def call_agent(self, verb, payload, **_kw):
                    if verb == "apply":
                        return {"ok": True, "items": [], "errors": []}
                    if verb == "apply-network":
                        return {"ok": True, "changed": True, "tx_id": payload["tx_id"]}
                    if verb == "confirm-network":
                        return {"ok": True, "confirmed": True, "actual": {"ip": "10.56.87.11"}}
                    return {"ok": True}

            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.dict(os.environ, {"VISION_SKIP_SUBNET_CHECK": "1", "VISION_TEST_APPLY_DELAY_S": "0"}):
                rc = cli.main(["--repo", td, "provision", "outlies@10.0.0.253", "--network"])
            self.assertEqual(rc, 0)
            self.assertEqual(seen_sessions, [
                ("outlies@10.0.0.253", ""),
                ("outlies@10.56.87.11", "10.0.0.253"),
            ])

    def test_deploy_refuses_match_lock_and_uses_non_sudo_launchagent_on_macos(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "web", "dist"))
            os.makedirs(os.path.join(td, "third_party", "gpu-apriltags"))
            with open(os.path.join(td, "third_party", "gpu-apriltags", "MODULE.bazel"), "w", encoding="utf-8") as f:
                f.write('module(name = "gpu_apriltags")\n')
            with open(os.path.join(td, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                f.write("<html>ok</html>")
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write('[robot]\nteam = 5687\n[vision_host]\nssh_user = "outlies"\n')

            calls = []

            class FakeSession:
                def __init__(self, target, dry_run=False, host_key_alias=""):
                    self.target = target

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return None

                def run_const(self, argv, **_kw):
                    return mock.MagicMock(returncode=0, stdout="", stderr="")

                def rsync_cmd(self, extra_args, **_kw):
                    pass

                def stage0_probe(self):
                    return {"os": "Darwin", "arch": "arm64", "clt_ok": True, "filevault": "FileVault is Off.", "ssh_connection": ""}

                def call_agent(self, verb, payload, use_sudo=False, **_kw):
                    calls.append((verb, use_sudo, payload))
                    if verb == "probe":
                        return {"ok": True, "gate": gate_verdict}
                    if verb == "remote-build":
                        return {"ok": True, "bundle_id": "20261207-abc", "installed": True}
                    if verb == "gate-and-restart":
                        return {"ok": True, "pre_pid": 100}
                    if verb == "verify-service":
                        return {
                            "ok": True,
                            "runtime": {"manager": "launchd-agent", "loaded": True, "running": True, "pid": 200},
                            "manifest": {"bundle_id": "20261207-abc", "git_revision": "abcdef123456"},
                            "live_state": {"gpu_available": True, "cameras": [], "match_lock": False, "nt4": {"enabled": True}},
                        }
                    return {"ok": True}

            # 1. Match-locked host is refused before build/install.
            gate_verdict = {"classification": "REFUSED", "code": "MATCH_LOCKED", "detail": "locked"}
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")):
                rc_refused = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web"])
            self.assertEqual(rc_refused, 1)
            self.assertEqual([c[0] for c in calls], ["probe"])

            # 2. Unlocked host deploys via remote-build and restarts LaunchAgent WITHOUT sudo.
            calls.clear()
            gate_verdict = {"classification": "CONFIRMED_SAFE", "code": "UNLOCKED_SAVED", "detail": "ok"}
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                 mock.patch.object(cli.platform, "system", return_value="Linux"), \
                 mock.patch.object(cli.platform, "machine", return_value="x86_64"):
                rc_ok = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web", "--enable-boot"])
            self.assertEqual(rc_ok, 0)
            self.assertEqual([(c[0], c[1]) for c in calls], [
                ("probe", False),
                ("remote-build", False),
                ("gate-and-restart", False),
                ("verify-service", False),
            ])

    def test_clt_softwareupdate_extraction_handles_multiline_macos_output(self):
        sample = (
            "Software Update Tool\n"
            "Finding available software\n"
            "Software Update found the following new or updated software:\n"
            "* Label: Command Line Tools for Xcode-16.2\n"
            "\tTitle: Command Line Tools for Xcode, Version: 16.2, Size: 750000KiB, Recommended: YES, \n"
        )
        script = cli._clt_softwareupdate_script()
        sed_expr = script.split("sed -n '", 1)[1].split("' |", 1)[0]
        p = subprocess.run(["sed", "-n", sed_expr], input=sample, text=True, stdout=subprocess.PIPE, check=True)
        self.assertEqual(p.stdout.strip().splitlines()[-1], "Command Line Tools for Xcode-16.2")

    def test_stage2_top_level_error_blocks_stage3_and_stage4(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write('[vision_host]\naddress = "10.56.87.11"\nssh_user = "outlies"\nbuild_host = true\n')
            verbs = []

            class FakeSession:
                def __init__(self, target, **_kw):
                    self.target = target
                def __enter__(self): return self
                def __exit__(self, *a): return None
                def stage0_probe(self):
                    return {"os": "Darwin", "arch": "arm64", "clt_ok": True, "filevault": "FileVault is Off.", "ssh_connection": ""}
                def call_agent(self, verb, payload, **_kw):
                    verbs.append(verb)
                    if verb == "setup-build-host":
                        return {"ok": True}
                    if verb == "apply":
                        return {"ok": False, "error": "sudo: a password is required"}
                    return {"ok": True}

            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.dict(os.environ, {"VISION_SKIP_SUBNET_CHECK": "1"}):
                rc = cli.main(["--repo", td, "provision", "outlies@10.0.0.253", "--network"])
            self.assertEqual(rc, 1)
            self.assertEqual(verbs, ["setup-build-host", "apply"])

    def test_empty_gpu_apriltags_submodule_refused(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "third_party", "gpu-apriltags"))
            with self.assertRaises(RuntimeError):
                cli.ensure_submodules_present(td)

    def test_cli_check_local_binary_arch_arm64_vs_x86_64(self):
        import struct
        with tempfile.TemporaryDirectory() as td:
            arm_bin = os.path.join(td, "arm")
            x86_bin = os.path.join(td, "x86")
            with open(arm_bin, "wb") as f:
                f.write(b"\xcf\xfa\xed\xfe" + struct.pack("<I", 0x0100000c) + b"\x00" * 24)
            with open(x86_bin, "wb") as f:
                f.write(b"\xcf\xfa\xed\xfe" + struct.pack("<I", 0x01000007) + b"\x00" * 24)
            cli.check_local_binary_arch(arm_bin, "Darwin", "arm64")
            cli.check_local_binary_arch(x86_bin, "Darwin", "x86_64")
            with self.assertRaises(RuntimeError):
                cli.check_local_binary_arch(x86_bin, "Darwin", "arm64")


if __name__ == "__main__":
    unittest.main()
