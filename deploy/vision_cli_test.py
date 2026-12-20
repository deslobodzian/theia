#!/usr/bin/env python3
"""Unit tests for deploy/vision_cli.py."""

import ast
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import vision_cli as cli  # noqa: E402


MIN_PYTHON_VERSION = (3, 14)

STDLIB_MODULES = {
    "argparse", "collections", "getpass", "ipaddress", "json", "os",
    "platform", "re", "secrets", "shlex", "shutil", "socket", "struct",
    "subprocess", "sys", "tempfile", "time", "tomllib", "typing",
}
LOCAL_SIBLING_MODULES = {"frc_net", "local_dev", "model_assets"}
MODEL_ASSETS_STDLIB_MODULES = {
    "collections", "hashlib", "json", "os", "shutil", "stat",
    "tempfile", "typing", "urllib", "zipfile",
}


class CliStdlibAstGateTest(unittest.TestCase):
    def test_python314_stdlib_only(self):
        self.assertGreaterEqual(
            sys.version_info,
            MIN_PYTHON_VERSION,
            f"vision_cli requires Python >= {MIN_PYTHON_VERSION}, got {sys.version}",
        )
        self.assertTrue(
            STDLIB_MODULES.issubset(sys.stdlib_module_names),
            f"non-stdlib entries in allowlist: {STDLIB_MODULES - sys.stdlib_module_names}",
        )
        self.assertTrue(
            MODEL_ASSETS_STDLIB_MODULES.issubset(sys.stdlib_module_names),
            f"non-stdlib entries in model_assets allowlist: {MODEL_ASSETS_STDLIB_MODULES - sys.stdlib_module_names}",
        )
        src_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "vision_cli.py")
        with open(src_path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=src_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".", 1)[0], STDLIB_MODULES | LOCAL_SIBLING_MODULES)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".", 1)[0], STDLIB_MODULES | LOCAL_SIBLING_MODULES)

        ma_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "model_assets.py")
        with open(ma_path, encoding="utf-8") as f:
            ma_tree = ast.parse(f.read(), filename=ma_path)
        for node in ast.walk(ma_tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".", 1)[0], MODEL_ASSETS_STDLIB_MODULES)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".", 1)[0], MODEL_ASSETS_STDLIB_MODULES)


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

    def test_parse_deploy_toml_rejects_malformed_or_unsupported_constructs(self):
        bad_docs = [
            "team = 5687\n",  # key outside section
            "[robot]\nteam = 5687\n[robot]\nteam = 1234\n",  # duplicate section
            "[robot]\nteam = 5687\nteam = 1234\n",  # duplicate key
            "[vision_host]\nport = [5805]\n",  # array value unsupported
            "[vision_host]\nport = 5805.0\n",  # float value unsupported
            "[vision_host.nested]\nport = 5805\n",  # nested table unsupported
            "not valid toml = = =\n",  # syntax error
        ]
        for doc in bad_docs:
            with self.assertRaises(ValueError, msg=f"expected ValueError for {doc!r}"):
                cli.parse_deploy_toml(doc)

    def test_vision_wrapper_discovers_python314_and_fails_closed_on_bad_override(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        wrapper = os.path.join(repo_root, "vision")
        self.assertTrue(os.path.isfile(wrapper), f"missing ./vision wrapper at {wrapper}")

        with tempfile.TemporaryDirectory() as td:
            fake_old_dir = os.path.join(td, "old_bin")
            good_dir = os.path.join(td, "good_bin")
            os.makedirs(fake_old_dir)
            os.makedirs(good_dir)

            # Fake python3 shim that always fails the >= 3.14 version probe (like pyenv 3.10 or macOS 3.9).
            fake_old = os.path.join(fake_old_dir, "python3")
            with open(fake_old, "w", encoding="utf-8") as f:
                f.write("#!/bin/sh\nexit 1\n")
            os.chmod(fake_old, 0o755)

            good_py = os.path.join(good_dir, "python3.14")
            os.symlink(sys.executable, good_py)

            # 1. PATH with stale python3 first still discovers python3.14 later on PATH.
            env = {
                "PATH": f"{fake_old_dir}:{good_dir}:/usr/bin:/bin",
                "HOME": os.environ.get("HOME", td),
            }
            p_ok = subprocess.run(
                [wrapper, "--help"],
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(p_ok.returncode, 0, p_ok.stderr)
            self.assertIn("FRC Vision", p_ok.stdout)

            # 2. Explicit VISION_PYTHON pointing at an older/failing interpreter fails closed.
            env_bad = dict(env, VISION_PYTHON=fake_old)
            p_bad = subprocess.run(
                [wrapper, "--help"],
                env=env_bad,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertNotEqual(p_bad.returncode, 0)
            self.assertIn("VISION_PYTHON", p_bad.stderr)
            self.assertIn("3.14", p_bad.stderr)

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
            self.assertIn(f"ControlPersist={cli.SSH_CONTROL_PERSIST_S}", opts)
            self.assertIn(f"ConnectTimeout={cli.SSH_CONNECT_TIMEOUT_S}", opts)
            self.assertIn(f"ServerAliveInterval={cli.SSH_SERVER_ALIVE_INTERVAL_S}", opts)
            self.assertIn(f"ServerAliveCountMax={cli.SSH_SERVER_ALIVE_COUNT_MAX}", opts)
        finally:
            sess.close()

    def test_shared_constants_in_sync_across_deploy_modules(self):
        import local_dev as ld
        import vision_agent as agent

        for name in (
            "DEFAULT_HTTP_PORT",
            "DEFAULT_NT4_PORT",
            "MIN_TCP_PORT",
            "MAX_TCP_PORT",
            "MIN_FRC_TEAM_NUMBER",
            "MAX_FRC_TEAM_NUMBER",
            "FRC_TEAM_OCTET_DIVISOR",
        ):
            self.assertEqual(getattr(cli, name), getattr(ld, name), name)
            self.assertEqual(getattr(cli, name), getattr(agent, name), name)

        for name in (
            "FRC_TEAM_OCTET_DIVISOR",
            "DEFAULT_DISK_CACHE_MAX_GB",
            "MIN_DISK_CACHE_MAX_GB",
            "MAX_DISK_CACHE_MAX_GB",
            "DEFAULT_VERIFY_SERVICE_TIMEOUT_S",
            "DEFAULT_ROLLBACK_VERIFY_TIMEOUT_S",
            "DEFAULT_NETWORK_ROLLBACK_TIMEOUT_S",
            "DEFAULT_NETWORK_APPLY_DELAY_S",
            "DEFAULT_LOG_TAIL_LINES",
            "DEFAULT_CLEAN_KEEP_BUNDLES",
            "GIT_SHORT_REV_LEN",
            "BINARY_HEADER_READ_BYTES",
            "BINARY_HEADER_MIN_BYTES",
            "BINARY_MAGIC_BYTES",
            "MACHO_MAGIC_64_LE",
            "MACHO_MAGIC_FAT_BE",
            "MACHO_UINT32_BYTES",
            "MACHO_CPUTYPE_OFFSET_BYTES",
            "MACHO_FAT_HEADER_BYTES",
            "MACHO_FAT_ARCH_STRUCT_BYTES",
            "MACHO_FAT_MAX_SLICES",
            "MACHO_CPU_TYPE_X86_64",
            "MACHO_CPU_TYPE_ARM64",
            "ELF_MAGIC",
            "ELF_E_MACHINE_OFFSET_BYTES",
            "ELF_E_MACHINE_BYTES",
            "ELF_MACHINE_X86_64",
            "ELF_MACHINE_AARCH64",
            "MODE_DIR_PRIVATE",
            "MODE_FILE_PRIVATE",
            "EXIT_CODE_USAGE_ERROR",
        ):
            self.assertEqual(getattr(cli, name), getattr(agent, name), name)

        self.assertEqual(ld.DEFAULT_HTTP_PORT, 5805)
        self.assertEqual(ld.DEFAULT_NT4_PORT, 5810)
        self.assertEqual(ld.DEFAULT_VITE_PORT, 5173)
        self.assertEqual(ld.MIN_TCP_PORT, 1)
        self.assertEqual(ld.MAX_TCP_PORT, 65535)
        self.assertEqual(ld.DEFAULT_MOCK_NT_CLOCK_OFFSET_US, 75_000)
        self.assertEqual(ld.DEFAULT_SIM_NT_HOST, "127.0.0.1")
        self.assertEqual(ld.DEFAULT_SIM_POSE_TOPIC, "/vision/sim/robot_pose")
        self.assertEqual(ld.MAX_FRC_TEAM_NUMBER, 25599)
        self.assertEqual(cli.MAX_FRC_TEAM_NUMBER, 25599)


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

    def test_subnet_guard_fails_closed_when_local_networks_empty_and_allows_escape_hatch(self):
        import ipaddress
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("VISION_SKIP_SUBNET_CHECK", None)
            with mock.patch.object(cli, "_local_ipv4_networks", return_value=[]):
                with self.assertRaises(ValueError) as ctx:
                    cli._check_local_subnet_reachable("10.56.87.11", "255.255.255.0")
                self.assertIn("VISION_SKIP_SUBNET_CHECK=1", str(ctx.exception))

            with mock.patch.object(
                cli,
                "_local_ipv4_networks",
                return_value=[ipaddress.IPv4Network("127.0.0.0/8")],
            ):
                with self.assertRaises(ValueError):
                    cli._check_local_subnet_reachable("10.56.87.11", "255.255.255.0")

        with mock.patch.dict(os.environ, {"VISION_SKIP_SUBNET_CHECK": "1"}), \
             mock.patch.object(cli, "_local_ipv4_networks", return_value=[]):
            cli._check_local_subnet_reachable("10.56.87.11", "255.255.255.0")

    def test_deploy_nofetch_and_auto_rollback_on_verify_failure(self):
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
                        return {"ok": True, "gate": {"classification": "CONFIRMED_SAFE", "code": "UNLOCKED_SAVED", "detail": "ok"}}
                    if verb == "remote-build":
                        return {
                            "ok": True,
                            "bundle_id": "b2",
                            "previous": "bundles/b1",
                            "manifest": {"bundle_id": "b2", "binary_sha256": "deadbeef"},
                            "installed": True,
                        }
                    if verb == "gate-and-restart":
                        return {"ok": True, "pre_pid": 100}
                    if verb == "verify-service":
                        return {
                            "ok": False,
                            "error": "camera 'cam0' fault (status=fault, os_fault=permission_denied)",
                            "rolled_back": False,
                        }
                    if verb == "rollback":
                        return {"ok": True, "current": "bundles/b1", "manifest": {"bundle_id": "b1"}}
                    return {"ok": True}

            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                 mock.patch.object(cli.platform, "system", return_value="Linux"), \
                 mock.patch.object(cli.platform, "machine", return_value="x86_64"):
                rc = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web", "--nofetch"])
            self.assertEqual(rc, 1)
            verbs = [c[0] for c in calls]
            self.assertEqual(verbs, ["probe", "remote-build", "gate-and-restart", "verify-service", "rollback", "gate-and-restart", "verify-service"])
            rb_payload = dict(calls[1][2])
            self.assertTrue(rb_payload["nofetch"])
            verify_payload = dict(calls[3][2])
            self.assertEqual(verify_payload["expected_binary_sha256"], "deadbeef")
            self.assertTrue(verify_payload["auto_rollback"])
            rb_verify_payload = dict(calls[6][2])
            self.assertFalse(rb_verify_payload["auto_rollback"])
            self.assertEqual(rb_verify_payload["expected_bundle_id"], "b1")

    def test_setup_signing_dry_run_and_sudo_system_trust_agent_call(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write('[vision_host]\naddress = "10.0.0.253"\n')
            rc = cli.main(["--repo", td, "setup-signing", "--dry-run"])
            self.assertEqual(rc, 0)

            calls = []

            class FakeSession:
                def __init__(self, target, dry_run=False, host_key_alias=""):
                    self.target = target

                def __enter__(self):
                    return self

                def __exit__(self, *a):
                    return None

                def stage0_probe(self):
                    return {"os": "Darwin", "arch": "arm64", "user": "outliers", "clt_ok": True}

                def call_agent(self, verb, payload, use_sudo=False, **_kw):
                    calls.append((verb, use_sudo, payload))
                    return {
                        "ok": True,
                        "sign_identity": "FRC Vision Local Signer",
                        "keychain": "/Users/outliers/Library/Keychains/frc-vision-signing.keychain-db",
                        "system_trusted": True,
                    }

            with mock.patch.object(cli, "SshSession", FakeSession):
                rc2 = cli.main(["--repo", td, "setup-signing", "outliers@10.0.0.253"])
            self.assertEqual(rc2, 0)
            self.assertEqual(
                calls,
                [("ensure-signing", True, {"user": "outliers", "sign_identity": "auto", "trust_system": True})],
            )

    def test_linux_auto_rollback_restarts_service_with_sudo(self):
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
                    return {"os": "Linux", "arch": "x86_64", "clt_ok": True, "filevault": "", "ssh_connection": ""}

                def call_agent(self, verb, payload, use_sudo=False, **_kw):
                    calls.append((verb, use_sudo, payload))
                    if verb == "probe":
                        return {"ok": True, "gate": {"classification": "CONFIRMED_SAFE", "code": "UNLOCKED_SAVED", "detail": "ok"}}
                    if verb == "remote-build":
                        return {
                            "ok": True,
                            "bundle_id": "b2",
                            "previous": "bundles/b1",
                            "manifest": {"bundle_id": "b2", "binary_sha256": "deadbeef"},
                            "installed": True,
                        }
                    if verb == "gate-and-restart":
                        return {"ok": True, "pre_pid": 100}
                    if verb == "verify-service":
                        return {
                            "ok": False,
                            "error": "camera 'cam0' fault (status=fault, os_fault=open_failed)",
                            "rolled_back": True,
                            "rollback": {"ok": True, "current": "bundles/b1"},
                        }
                    return {"ok": True}

            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                 mock.patch.object(cli.platform, "system", return_value="Darwin"), \
                 mock.patch.object(cli.platform, "machine", return_value="arm64"):
                rc = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web"])
            self.assertEqual(rc, 1)
            self.assertEqual([(c[0], c[1]) for c in calls], [
                ("probe", False),
                ("remote-build", False),
                ("gate-and-restart", True),
                ("verify-service", False),
                ("gate-and-restart", True),
                ("verify-service", False),
            ])
            self.assertFalse(calls[5][2]["auto_rollback"])

    def test_validators_reject_trailing_newline(self):
        for fn, valid in (
            (cli.validate_user, "outlies\n"),
            (cli.validate_host, "outlies@10.0.0.253\n"),
            (cli.validate_prefix, "/opt/frc-vision\n"),
            (cli.validate_layout_name, "2026-rebuilt-welded.json\n"),
            (cli.validate_sign_identity, "FRC Vision Local Signer\n"),
        ):
            with self.assertRaises(ValueError):
                fn(valid)
        self.assertIsNone(cli.IFACE_RE.match("Ethernet\n"))
        self.assertIsNone(cli.HOSTNAME_RE.match("vision-mini\n"))
        self.assertIsNone(cli.SAFE_PATH_RE.match("/opt/frc-vision\n"))

    def test_deploy_passes_expected_nt_address_and_allow_no_nt_flag(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "web", "dist"))
            os.makedirs(os.path.join(td, "third_party", "gpu-apriltags"))
            with open(os.path.join(td, "third_party", "gpu-apriltags", "MODULE.bazel"), "w", encoding="utf-8") as f:
                f.write('module(name = "gpu_apriltags")\n')
            with open(os.path.join(td, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                f.write("<html>ok</html>")
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write('[robot]\nteam = 5687\n[vision_host]\nssh_user = "outlies"\n')

            verify_payloads = []

            class FakeSession:
                def __init__(self, target, **_kw):
                    self.target = target
                def __enter__(self): return self
                def __exit__(self, *a): return None
                def run_const(self, argv, **_kw):
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                def rsync_cmd(self, extra_args, **_kw):
                    pass
                def stage0_probe(self):
                    return {"os": "Darwin", "arch": "arm64", "clt_ok": True, "filevault": "FileVault is Off.", "ssh_connection": ""}
                def call_agent(self, verb, payload, **_kw):
                    if verb == "probe":
                        return {"ok": True, "gate": {"classification": "CONFIRMED_SAFE", "code": "UNLOCKED_SAVED", "detail": "ok"}}
                    if verb == "remote-build":
                        return {"ok": True, "bundle_id": "b1", "manifest": {"bundle_id": "b1", "binary_sha256": "abc"}, "installed": True}
                    if verb == "gate-and-restart":
                        return {"ok": True, "pre_pid": 10}
                    if verb == "verify-service":
                        verify_payloads.append(dict(payload))
                        return {"ok": True, "runtime": {"running": True, "pid": 20}, "manifest": {"bundle_id": "b1"}, "live_state": {}}
                    return {"ok": True}

            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                 mock.patch.object(cli.platform, "system", return_value="Linux"), \
                 mock.patch.object(cli.platform, "machine", return_value="x86_64"):
                rc = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web", "--allow-no-nt"])
            self.assertEqual(rc, 0)
            self.assertEqual(verify_payloads[0]["expected_nt_address"], "10.56.87.2:5810")
            self.assertTrue(verify_payloads[0]["allow_no_nt"])

    def test_deploy_reports_installed_unverified_skip_verify_and_no_rollback_guidance(self):
        import contextlib
        import io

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
            verify_reply = {}

            class FakeSession:
                def __init__(self, target, **_kw):
                    self.target = target
                def __enter__(self): return self
                def __exit__(self, *a): return None
                def run_const(self, argv, **_kw):
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                def rsync_cmd(self, extra_args, **_kw):
                    pass
                def stage0_probe(self):
                    return {"os": "Darwin", "arch": "arm64", "clt_ok": True, "filevault": "FileVault is Off.", "ssh_connection": ""}
                def call_agent(self, verb, payload, **_kw):
                    calls.append((verb, dict(payload)))
                    if verb == "probe":
                        return {"ok": True, "gate": {"classification": "CONFIRMED_SAFE", "code": "UNLOCKED_SAVED", "detail": "ok"}}
                    if verb == "remote-build":
                        return {"ok": True, "bundle_id": "b2", "previous": "bundles/b1", "manifest": {"bundle_id": "b2", "binary_sha256": "abc"}, "installed": True}
                    if verb == "gate-and-restart":
                        return {"ok": True, "pre_pid": 10}
                    if verb == "verify-service":
                        return dict(verify_reply)
                    return {"ok": True}

            # 1. --allow-no-nt with verification_status="installed_unverified" prints installed_unverified (not "deployed and verified").
            verify_reply.update({
                "ok": True,
                "verification_status": "installed_unverified",
                "unverified_reasons": ["live /api/state nt4 not connected to 10.56.87.2:5810 (connected=False)"],
                "runtime": {"running": True, "pid": 20},
                "manifest": {"bundle_id": "b2"},
                "live_state": {},
            })
            out1, err1 = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                 mock.patch.object(cli.platform, "system", return_value="Linux"), \
                 mock.patch.object(cli.platform, "machine", return_value="x86_64"), \
                 contextlib.redirect_stdout(out1), contextlib.redirect_stderr(err1):
                rc1 = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web", "--allow-no-nt"])
            self.assertEqual(rc1, 0)
            self.assertIn("installed_unverified", out1.getvalue())
            self.assertNotIn("deployed and verified", out1.getvalue())

            # 2. --skip-verify skips verify-service and prints installed_unverified + loud WARNING.
            calls.clear()
            out2, err2 = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                 mock.patch.object(cli.platform, "system", return_value="Linux"), \
                 mock.patch.object(cli.platform, "machine", return_value="x86_64"), \
                 contextlib.redirect_stdout(out2), contextlib.redirect_stderr(err2):
                rc2 = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web", "--skip-verify"])
            self.assertEqual(rc2, 0)
            self.assertEqual([c[0] for c in calls], ["probe", "remote-build", "gate-and-restart"])
            self.assertIn("installed_unverified", out2.getvalue())
            self.assertIn("WARNING: --skip-verify used", err2.getvalue())
            self.assertIn("NOT verified", err2.getvalue())

            # 3. --no-rollback passes auto_rollback=False and prints nt_unreachable hint without calling rollback.
            calls.clear()
            verify_reply.clear()
            verify_reply.update({
                "ok": False,
                "error": "live /api/state nt4 not connected to 10.56.87.2:5810 (connected=False)",
                "failure_kind": "nt_unreachable",
                "rolled_back": False,
            })
            out3, err3 = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                 mock.patch.object(cli.platform, "system", return_value="Linux"), \
                 mock.patch.object(cli.platform, "machine", return_value="x86_64"), \
                 contextlib.redirect_stdout(out3), contextlib.redirect_stderr(err3):
                rc3 = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web", "--no-rollback"])
            self.assertEqual(rc3, 1)
            self.assertEqual([c[0] for c in calls], ["probe", "remote-build", "gate-and-restart", "verify-service"])
            self.assertFalse(calls[3][1]["auto_rollback"])
            self.assertIn("--allow-no-nt", out3.getvalue())
            self.assertIn("installed_unverified", err3.getvalue())

    def test_rollback_skip_verify_prints_loud_warning(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write('[vision_host]\naddress = "10.0.0.253"\nssh_user = "outlies"\n')

            class FakeSession:
                def __init__(self, target, **_kw):
                    self.target = target
                def __enter__(self): return self
                def __exit__(self, *a): return None
                def stage0_probe(self):
                    return {"os": "Darwin", "arch": "arm64", "user": "outlies", "clt_ok": True}
                def call_agent(self, verb, _payload, **_kw):
                    if verb == "rollback":
                        return {"ok": True, "current": "bundles/b1", "manifest": {"bundle_id": "b1"}}
                    if verb == "gate-and-restart":
                        return {"ok": True, "pre_pid": 10}
                    raise AssertionError(f"unexpected verb {verb}")

            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = cli.main(["--repo", td, "rollback", "outlies@10.0.0.253", "--skip-verify"])
            self.assertEqual(rc, 0)
            self.assertIn("rollback installed_unverified", out.getvalue())
            self.assertIn("WARNING: --skip-verify used", err.getvalue())
            self.assertIn("NOT verified", err.getvalue())

    def test_call_agent_uses_stdin_framing_without_remote_cache_files_and_executes_cleanly(self):
        import shlex
        with tempfile.TemporaryDirectory() as td:
            prefix = os.path.join(td, "opt", "frc-vision")
            logs_dir = os.path.join(prefix, "logs")
            os.makedirs(logs_dir)
            with open(os.path.join(logs_dir, "vision_server.out.log"), "w", encoding="utf-8") as f:
                f.write("hello from stdin agent\n")

            seen_ssh_cmds = []
            real_subprocess_run = subprocess.run

            def _local_ssh_sim(cmd, **kw):
                seen_ssh_cmds.append(list(cmd))
                # Never stage or execute anything under ~/.cache/frc-vision.
                remote_cmd = cmd[-1]
                self.assertNotIn(".cache/frc-vision", remote_cmd)
                self.assertIn("/usr/bin/python3 -c", remote_cmd)
                # Strip ssh wrapper and execute locally with the current python3 interpreter.
                argv = shlex.split(remote_cmd)
                if argv[0] == "sudo":
                    # For sudo test, inspect argv and simulate without elevating.
                    idx = argv.index("/usr/bin/python3")
                    argv = [sys.executable] + argv[idx + 1:]
                elif argv[0] == "/usr/bin/python3":
                    argv = [sys.executable] + argv[1:]
                return real_subprocess_run(
                    argv,
                    input=kw.get("input"),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    timeout=kw.get("timeout"),
                    check=False,
                )

            sess = cli.SshSession("outlies@10.0.0.253")
            try:
                self.assertFalse(hasattr(sess, "ensure_staged"))
                with mock.patch.object(cli.subprocess, "run", side_effect=_local_ssh_sim), \
                     mock.patch.object(sess, "rsync_cmd", side_effect=AssertionError("rsync must not be called")), \
                     mock.patch.object(cli.sys.stdin, "isatty", return_value=False):
                    res = sess.call_agent("logs", {"prefix": prefix, "lines": 10}, use_sudo=False)
                self.assertTrue(res["ok"], res)
                self.assertIn("hello from stdin agent", res["files"]["vision_server.out.log"])

                # Verify use_sudo=True passes sudo -n /usr/bin/python3 -c ... (not ~/.cache/frc-vision).
                seen_ssh_cmds.clear()
                with mock.patch.object(cli.subprocess, "run", side_effect=_local_ssh_sim), \
                     mock.patch.object(cli.sys.stdin, "isatty", return_value=False):
                    res_sudo = sess.call_agent("logs", {"prefix": prefix, "lines": 5}, use_sudo=True)
                self.assertTrue(res_sudo["ok"], res_sudo)
                remote_tokens = shlex.split(seen_ssh_cmds[0][-1])
                self.assertEqual(remote_tokens[:4], ["sudo", "-n", "/usr/bin/python3", "-c"])
            finally:
                sess.close()

    def test_in_memory_agent_handles_dropped_user_op_and_stream_output(self):
        agent_src_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "vision_agent.py")
        with open(agent_src_path, "rb") as f:
            agent_bytes = f.read()

        with tempfile.TemporaryDirectory() as td:
            home = os.path.join(td, "home")
            os.makedirs(home)
            # 1. Verify _user-op runs via stdin framing when agent was loaded in-memory (no __file__ needed).
            payload = {
                "user": "vision",
                "tok_path": os.path.join(home, ".config", "frc-vision", "unlock.token"),
            }
            # Run a real python3 -c invocation simulating run_stdin_framed + _IN_MEMORY_AGENT_SOURCE calling _user-op.
            framed = cli._build_framed_agent_stdin(agent_bytes, {"prefix": td, "lines": 5})
            proc = subprocess.run(
                [sys.executable, "-c", cli._REMOTE_STDIN_LOADER, "logs"],
                input=framed,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))
            parsed = json.loads(proc.stdout.decode("utf-8"))
            self.assertTrue(parsed["ok"])

            # 2. Verify _USER_OP_STDIN_LOADER inside vision_agent executes _handle_user_op_json cleanly.
            sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
            import vision_agent as agent  # noqa: E402
            u_req = json.dumps(payload).encode("utf-8")
            u_framed = (
                f"FRC_USEROP_STDIN_V1 {len(agent_bytes)} {len(u_req)}\n".encode("ascii")
                + agent_bytes
                + u_req
            )
            env = dict(os.environ)
            env["VISION_HOME_OVERRIDE"] = home
            u_proc = subprocess.run(
                [sys.executable, "-c", agent._USER_OP_STDIN_LOADER, "ensure-unlock-token"],
                input=u_framed,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                check=False,
            )
            self.assertEqual(u_proc.returncode, 0, u_proc.stderr.decode("utf-8", errors="replace"))
            u_parsed = json.loads(u_proc.stdout.decode("utf-8"))
            self.assertTrue(u_parsed["ok"], u_parsed)
            self.assertTrue(os.path.isfile(payload["tok_path"]))

    def test_call_agent_tty_if_interactive_allocates_pty_without_piping_stdin_and_cleans_up(self):
        import shlex

        with tempfile.TemporaryDirectory() as td:
            prefix = os.path.join(td, "opt", "frc-vision")
            logs_dir = os.path.join(prefix, "logs")
            os.makedirs(logs_dir)
            with open(os.path.join(logs_dir, "vision_server.out.log"), "w", encoding="utf-8") as f:
                f.write("tty path ok\n")

            seen_calls = []
            staged_dirs = []
            real_subprocess_run = subprocess.run

            def _local_tty_ssh_sim(cmd, **kw):
                seen_calls.append((list(cmd), dict(kw)))
                remote_cmd = cmd[-1]
                self.assertNotIn(".cache/frc-vision", remote_cmd)
                argv = shlex.split(remote_cmd)
                if argv[0] == "/usr/bin/python3":
                    argv = [sys.executable] + argv[1:]
                proc = real_subprocess_run(
                    argv,
                    input=kw.get("input"),
                    stdout=subprocess.PIPE if kw.get("stdout") == subprocess.PIPE else None,
                    stderr=subprocess.PIPE if kw.get("stderr") == subprocess.PIPE else None,
                    timeout=kw.get("timeout"),
                    check=False,
                )
                if kw.get("stdout") == subprocess.PIPE and proc.stdout:
                    for raw_ln in proc.stdout.decode("utf-8", errors="replace").splitlines():
                        if raw_ln.startswith(cli.REMOTE_TTY_STAGE_MARKER):
                            cand = raw_ln[len(cli.REMOTE_TTY_STAGE_MARKER):].strip()
                            if cand.startswith("/") and os.path.isdir(cand):
                                staged_dirs.append(cand)
                return proc

            sess = cli.SshSession("outlies@10.0.0.253")
            try:
                # 1. Interactive TTY + use_sudo=False + tty_if_interactive=True allocates -tt PTY without piping stdin.
                with mock.patch.object(cli.subprocess, "run", side_effect=_local_tty_ssh_sim), \
                     mock.patch.object(cli.sys.stdin, "isatty", return_value=True):
                    res = sess.call_agent(
                        "logs",
                        {"prefix": prefix, "lines": 10},
                        use_sudo=False,
                        tty_if_interactive=True,
                        stream_output=True,
                    )
                self.assertTrue(res["ok"], res)
                self.assertIn("tty path ok", res["files"]["vision_server.out.log"])
                tty_calls = [(c, kw) for c, kw in seen_calls if "-tt" in c]
                self.assertEqual(len(tty_calls), 1, f"expected 1 ssh -tt invocation, got {seen_calls}")
                self.assertIsNone(tty_calls[0][1].get("input"))
                self.assertIsNone(tty_calls[0][1].get("stdout"))
                self.assertIsNone(tty_calls[0][1].get("stderr"))
                self.assertTrue(staged_dirs, "expected ephemeral staging dir to be created")
                for sd in staged_dirs:
                    self.assertFalse(os.path.exists(sd), f"ephemeral TTY dir leaked: {sd}")

                # 2. Non-TTY batch mode keeps stdin framing and never passes -tt.
                seen_calls.clear()
                with mock.patch.object(cli.subprocess, "run", side_effect=_local_tty_ssh_sim), \
                     mock.patch.object(cli.sys.stdin, "isatty", return_value=False):
                    res_batch = sess.call_agent(
                        "logs",
                        {"prefix": prefix, "lines": 10},
                        use_sudo=False,
                        tty_if_interactive=True,
                        stream_output=True,
                    )
                self.assertTrue(res_batch["ok"], res_batch)
                self.assertFalse(any("-tt" in c for c, _ in seen_calls))
                self.assertEqual(len(seen_calls), 1)

                # 3. Unmarked or non-frc-vision-tty- stage output fails closed WITHOUT running -tt or collect/rmtree!
                victim_dir = os.path.join(td, "important_dir")
                os.makedirs(victim_dir)
                for bad_stage_out in (
                    f"{victim_dir}\n".encode("utf-8"),
                    f"Welcome MOTD\n/Users/robot\n".encode("utf-8"),
                    f"{cli.REMOTE_TTY_STAGE_MARKER}{victim_dir}\n".encode("utf-8"),
                ):
                    bad_calls = []

                    def _fake_bad_stage(cmd, **kw):
                        bad_calls.append(list(cmd))
                        return mock.MagicMock(returncode=0, stdout=bad_stage_out, stderr=b"")

                    with mock.patch.object(cli.subprocess, "run", side_effect=_fake_bad_stage), \
                         mock.patch.object(cli.sys.stdin, "isatty", return_value=True):
                        res_bad = sess.call_agent("logs", {"prefix": prefix}, use_sudo=False, tty_if_interactive=True)
                    self.assertFalse(res_bad["ok"], res_bad)
                    # Must abort right after stage — NEVER invoke ssh -tt or collect/rmtree!
                    self.assertEqual(len(bad_calls), 1, f"unexpected follow-up calls for {bad_stage_out!r}: {bad_calls}")
                    self.assertTrue(os.path.isdir(victim_dir))

                # 4. _REMOTE_TTY_COLLECT_LOADER itself refuses to delete non-frc-vision-tty- paths
                #    and refuses symlink res.json via O_NOFOLLOW + fstat!
                p_refuse = real_subprocess_run(
                    [sys.executable, "-c", cli._REMOTE_TTY_COLLECT_LOADER, victim_dir],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                self.assertNotEqual(p_refuse.returncode, 0)
                self.assertTrue(os.path.isdir(victim_dir))

                sym_tty_dir = os.path.join(td, "frc-vision-tty-symtest")
                os.makedirs(sym_tty_dir)
                secret_out = os.path.join(victim_dir, "secret.json")
                with open(secret_out, "w", encoding="utf-8") as sf:
                    sf.write('{"secret":true}\n')
                os.symlink(secret_out, os.path.join(sym_tty_dir, "res.json"))
                p_sym = real_subprocess_run(
                    [sys.executable, "-c", cli._REMOTE_TTY_COLLECT_LOADER, sym_tty_dir],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    check=False,
                )
                self.assertEqual(p_sym.returncode, 0)
                self.assertEqual(p_sym.stdout, b"")
                self.assertFalse(os.path.exists(sym_tty_dir))
                self.assertTrue(os.path.isfile(secret_out))
            finally:
                sess.close()

    def test_clean_cli_protects_offline_caches_and_rejects_conflicting_flags(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write('[vision_host]\naddress = "10.0.0.253"\nssh_user = "outlies"\n')

            # Conflicting cache flags fail closed with usage error (2).
            self.assertEqual(
                cli.main(["--repo", td, "clean", "--include-cache", "--keep-cache"]),
                cli.EXIT_CODE_USAGE_ERROR,
            )
            self.assertEqual(
                cli.main(["--repo", td, "clean", "--include-cache", "--bundles-only"]),
                cli.EXIT_CODE_USAGE_ERROR,
            )

            seen_payloads = []

            class FakeSession:
                def __init__(self, target, **_kw):
                    self.target = target
                def __enter__(self): return self
                def __exit__(self, *a): return None
                def call_agent(self, verb, payload, **_kw):
                    seen_payloads.append((verb, dict(payload)))
                    if payload.get("include_cache"):
                        return {
                            "ok": True,
                            "bundles": [{"path": "/opt/frc-vision/bundles/old", "bytes": 1024 * 1024}],
                            "cache_targets": [{"path": "/Users/outlies/.cache/frc-vision-bazel-disk", "bytes": 5 * 1024 * 1024}],
                            "preserved_caches": [],
                            "total_bytes": 6 * 1024 * 1024,
                            "removed": ["/opt/frc-vision/bundles/old", "/Users/outlies/.cache/frc-vision-bazel-disk"] if payload.get("apply") else [],
                        }
                    return {
                        "ok": True,
                        "bundles": [{"path": "/opt/frc-vision/bundles/old", "bytes": 1024 * 1024}],
                        "cache_targets": [],
                        "preserved_caches": [{"path": "/Users/outlies/.cache/frc-vision-bazel-disk", "bytes": 5 * 1024 * 1024}],
                        "total_bytes": 1024 * 1024,
                        "removed": ["/opt/frc-vision/bundles/old"] if payload.get("apply") else [],
                    }

            out_def, err_def = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 contextlib.redirect_stdout(out_def), contextlib.redirect_stderr(err_def):
                rc_def = cli.main(["--repo", td, "clean", "--yes"])
            self.assertEqual(rc_def, 0)
            self.assertFalse(seen_payloads[0][1]["include_cache"])
            self.assertIn("--include-cache", out_def.getvalue())

            seen_payloads.clear()
            with mock.patch.object(cli, "SshSession", FakeSession):
                rc_bo = cli.main(["--repo", td, "clean", "--bundles-only", "--yes"])
                rc_kc = cli.main(["--repo", td, "clean", "--keep-cache", "--yes"])
            self.assertEqual(rc_bo, 0)
            self.assertEqual(rc_kc, 0)
            self.assertTrue(seen_payloads[0][1]["bundles_only"])
            self.assertFalse(seen_payloads[0][1]["include_cache"])
            self.assertTrue(seen_payloads[2][1]["keep_cache"])
            self.assertFalse(seen_payloads[2][1]["include_cache"])

            seen_payloads.clear()
            out_inc, err_inc = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 contextlib.redirect_stdout(out_inc), contextlib.redirect_stderr(err_inc):
                rc_inc = cli.main(["--repo", td, "clean", "--include-cache", "--yes"])
            self.assertEqual(rc_inc, 0)
            self.assertTrue(seen_payloads[0][1]["include_cache"])
            self.assertIn("--nofetch", err_inc.getvalue())

    def test_ensure_web_dist_built_propagates_nofetch_as_pnpm_offline(self):
        with tempfile.TemporaryDirectory() as td:
            web_dir = os.path.join(td, "web")
            dist_dir = os.path.join(web_dir, "dist")
            os.makedirs(dist_dir)
            index_html = os.path.join(dist_dir, "index.html")
            with open(index_html, "w", encoding="utf-8") as f:
                f.write("<html>existing</html>")

            cmds = []

            def _fake_pnpm(argv, cwd=None, **_kw):
                cmds.append((list(argv), cwd))
                return mock.MagicMock(returncode=0)

            with mock.patch.object(cli.shutil, "which", return_value="/usr/local/bin/pnpm"), \
                 mock.patch.object(cli.subprocess, "run", side_effect=_fake_pnpm):
                out_dir = cli.ensure_web_dist_built(td, skip_web=False, nofetch=True)
            self.assertEqual(out_dir, dist_dir)
            self.assertEqual(
                cmds,
                [
                    (["/usr/local/bin/pnpm", "install", "--frozen-lockfile", "--offline"], web_dir),
                    (["/usr/local/bin/pnpm", "build"], web_dir),
                ],
            )

            # Offline install failure fails closed and hints at --skip-web when web/dist already exists.
            with mock.patch.object(cli.shutil, "which", return_value="/usr/local/bin/pnpm"), \
                 mock.patch.object(cli.subprocess, "run", return_value=mock.MagicMock(returncode=1)):
                with self.assertRaises(RuntimeError) as ctx:
                    cli.ensure_web_dist_built(td, skip_web=False, nofetch=True)
            self.assertIn("--offline", str(ctx.exception))
            self.assertIn("--skip-web", str(ctx.exception))

            # Online (nofetch=False) keeps standard frozen-lockfile install.
            cmds.clear()
            with mock.patch.object(cli.shutil, "which", return_value="/usr/local/bin/pnpm"), \
                 mock.patch.object(cli.subprocess, "run", side_effect=_fake_pnpm):
                cli.ensure_web_dist_built(td, skip_web=False, nofetch=False)
            self.assertEqual(
                cmds[0][0],
                ["/usr/local/bin/pnpm", "install", "--frozen-lockfile"],
            )

    def test_logs_cli_supports_rotate_and_warns_on_oversized_logs(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write('[vision_host]\naddress = "10.0.0.253"\nssh_user = "outlies"\n')

            seen = []

            class FakeSession:
                def __init__(self, target, **_kw):
                    self.target = target
                def __enter__(self): return self
                def __exit__(self, *a): return None
                def call_agent(self, verb, payload, **_kw):
                    seen.append((verb, dict(payload)))
                    return {
                        "ok": True,
                        "logs_dir": "/opt/frc-vision/logs",
                        "files": {"vision_server.out.log": "tail line\n", "vision_server.err.log": ""},
                        "oversized_files": {"vision_server.out.log": 60 * 1024 * 1024} if not payload.get("rotate") else {},
                        "rotated": ["vision_server.out.log"] if payload.get("rotate") else [],
                    }

            out1, err1 = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 contextlib.redirect_stdout(out1), contextlib.redirect_stderr(err1):
                rc1 = cli.main(["--repo", td, "logs", "--lines", "40"])
            self.assertEqual(rc1, 0)
            self.assertEqual(seen[-1][1]["lines"], 40)
            self.assertFalse(seen[-1][1].get("rotate", False))
            self.assertIn("--rotate", err1.getvalue())

            out2, err2 = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 contextlib.redirect_stdout(out2), contextlib.redirect_stderr(err2):
                rc2 = cli.main(["--repo", td, "logs", "--rotate"])
            self.assertEqual(rc2, 0)
            self.assertTrue(seen[-1][1]["rotate"])
            self.assertIn("rotated", out2.getvalue().lower())

    def test_deploy_rolls_back_and_verifies_health_when_gate_and_restart_fails(self):
        import contextlib
        import io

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
            scenario = {"restart_count": 0, "gate_refused": False, "rb_verify_ok": True}

            class FakeSession:
                def __init__(self, target, **_kw):
                    self.target = target
                def __enter__(self): return self
                def __exit__(self, *a): return None
                def run_const(self, argv, **_kw):
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                def rsync_cmd(self, extra_args, **_kw):
                    pass
                def stage0_probe(self):
                    return {"os": "Darwin", "arch": "arm64", "clt_ok": True, "filevault": "FileVault is Off.", "ssh_connection": ""}
                def call_agent(self, verb, payload, use_sudo=False, **_kw):
                    calls.append((verb, use_sudo, dict(payload)))
                    if verb == "probe":
                        return {"ok": True, "gate": {"classification": "CONFIRMED_SAFE", "code": "UNLOCKED_SAVED", "detail": "ok"}}
                    if verb == "remote-build":
                        return {
                            "ok": True,
                            "bundle_id": "b2",
                            "previous": "bundles/b1",
                            "manifest": {"bundle_id": "b2", "binary_sha256": "sha_b2"},
                            "installed": True,
                        }
                    if verb == "gate-and-restart":
                        scenario["restart_count"] += 1
                        if scenario["restart_count"] == 1:
                            if scenario["gate_refused"]:
                                return {
                                    "ok": False,
                                    "gate": {"classification": "REFUSED", "code": "MATCH_LOCKED", "detail": "locked"},
                                    "error": "REFUSED restart (safety gate): MATCH_LOCKED",
                                }
                            return {"ok": False, "error": "launchctl kickstart failed: exit 3"}
                        return {"ok": True, "pre_pid": 100}
                    if verb == "rollback":
                        return {
                            "ok": True,
                            "current": "bundles/b1",
                            "manifest": {"bundle_id": "b1", "binary_sha256": "sha_b1"},
                        }
                    if verb == "verify-service":
                        if scenario["rb_verify_ok"]:
                            return {
                                "ok": True,
                                "verification_status": "verified",
                                "runtime": {"running": True, "pid": 200},
                                "manifest": {"bundle_id": "b1", "binary_sha256": "sha_b1"},
                                "live_state": {},
                            }
                        return {"ok": False, "error": "timed out waiting for vision_server /api/state"}
                    return {"ok": True}

            # 1. Restart failure triggers rollback -> restart -> post-rollback health verify.
            out1, err1 = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                 mock.patch.object(cli.platform, "system", return_value="Linux"), \
                 mock.patch.object(cli.platform, "machine", return_value="x86_64"), \
                 contextlib.redirect_stdout(out1), contextlib.redirect_stderr(err1):
                rc1 = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web"])
            self.assertEqual(rc1, 1)
            self.assertEqual(
                [c[0] for c in calls],
                ["probe", "remote-build", "gate-and-restart", "rollback", "gate-and-restart", "verify-service"],
            )
            self.assertFalse(calls[-1][2]["auto_rollback"])
            self.assertEqual(calls[-1][2]["expected_bundle_id"], "b1")
            self.assertEqual(calls[-1][2]["expected_binary_sha256"], "sha_b1")
            self.assertIn("verified", err1.getvalue().lower() + out1.getvalue().lower())

            # 2. Failed post-rollback health verify surfaces CRITICAL error.
            calls.clear()
            scenario["restart_count"] = 0
            scenario["rb_verify_ok"] = False
            out2, err2 = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                 mock.patch.object(cli.platform, "system", return_value="Linux"), \
                 mock.patch.object(cli.platform, "machine", return_value="x86_64"), \
                 contextlib.redirect_stdout(out2), contextlib.redirect_stderr(err2):
                rc2 = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web"])
            self.assertEqual(rc2, 1)
            self.assertIn("CRITICAL", err2.getvalue())

            # 3. Safety-gate refusal during restart rolls back symlink WITHOUT restarting live match-locked service!
            calls.clear()
            scenario["restart_count"] = 0
            scenario["gate_refused"] = True
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                 mock.patch.object(cli.platform, "system", return_value="Linux"), \
                 mock.patch.object(cli.platform, "machine", return_value="x86_64"):
                rc3 = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web"])
            self.assertEqual(rc3, 1)
            self.assertEqual([c[0] for c in calls], ["probe", "remote-build", "gate-and-restart", "rollback"])

    def test_deploy_toml_named_profiles_override_defaults_and_fail_closed(self):
        with tempfile.TemporaryDirectory() as td:
            toml_path = os.path.join(td, "deploy.toml")
            with open(toml_path, "w", encoding="utf-8") as f:
                f.write(
                    '[robot]\n'
                    'team = 5687\n\n'
                    '[vision_host]\n'
                    'address = "10.56.87.11"\n'
                    'ssh_user = "robot"\n'
                    'port = 5805\n'
                    'sign_identity = "auto"\n\n'
                    '[profiles.bench]\n'
                    'address = "10.0.0.253"\n'
                    'ssh_user = "outliers"\n'
                    'nt_host = "127.0.0.1"\n'
                    'port = 5806\n\n'
                    '[profiles.practice]\n'
                    'team = 9999\n'
                    'address = "10.99.99.11"\n'
                )

            # 1. Default (no profile): 100% backward-compatible with base [robot]/[vision_host].
            base_cfg = cli.resolve_config(td)
            self.assertEqual(base_cfg["address"], "10.56.87.11")
            self.assertEqual(base_cfg["ssh_user"], "robot")
            self.assertEqual(base_cfg["port"], 5805)
            self.assertEqual(base_cfg["team"], 5687)
            self.assertEqual(base_cfg["profile"], "")

            # 2. Named profile overrides specified fields while inheriting defaults.
            bench_cfg = cli.resolve_config(td, profile="bench")
            self.assertEqual(bench_cfg["profile"], "bench")
            self.assertEqual(bench_cfg["address"], "10.0.0.253")
            self.assertEqual(bench_cfg["static_ip"], "10.0.0.253")
            self.assertEqual(bench_cfg["ssh_user"], "outliers")
            self.assertEqual(bench_cfg["nt_host"], "127.0.0.1")
            self.assertEqual(bench_cfg["port"], 5806)
            self.assertEqual(bench_cfg["team"], 5687)
            self.assertEqual(bench_cfg["sign_identity"], "auto")

            # 3. Profile overriding team + CLI host/sign still take highest precedence.
            prac_cfg = cli.resolve_config(td, host_override="dev@10.1.2.3", sign_override="-", profile="practice")
            self.assertEqual(prac_cfg["team"], 9999)
            self.assertEqual(prac_cfg["address"], "dev@10.1.2.3")
            self.assertEqual(prac_cfg["static_ip"], "10.99.99.11")
            self.assertEqual(prac_cfg["sign_identity"], "-")

            # 4. Unknown or invalid profile fails closed.
            with self.assertRaises(ValueError):
                cli.resolve_config(td, profile="nonexistent")
            with self.assertRaises(ValueError):
                cli.resolve_config(td, profile="../evil")

            # 5. CLI accepts --profile both before and after the verb; rejects conflicts and local verbs.
            self.assertEqual(cli.main(["--repo", td, "--profile", "bench", "status", "--dry-run"]), 0)
            self.assertEqual(cli.main(["--repo", td, "status", "--profile", "bench", "--dry-run"]), 0)
            self.assertEqual(cli.main(["--repo", td, "--profile", "bench", "status", "--profile", "practice", "--dry-run"]), 1)
            self.assertEqual(cli.main(["--repo", td, "--profile", "bench", "dev", "--dry-run"]), cli.EXIT_CODE_USAGE_ERROR)

            # 6. Strict TOML validation rejects unknown keys or nested sub-tables inside [profiles.*].
            for bad_toml in (
                "[profiles.bench]\nbogus_key = 1\n",
                "[profiles]\naddress = \"10.0.0.1\"\n",
                "[profiles.bench.nested]\nport = 5805\n",
                "[profiles.bench]\nport = 5805.5\n",
            ):
                with self.assertRaises(ValueError, msg=f"expected ValueError for {bad_toml!r}"):
                    with open(toml_path, "w", encoding="utf-8") as f:
                        f.write(bad_toml)
                    cli.resolve_config(td, profile="bench")

        # 7. Repository root deploy.toml parses cleanly with zero errors.
        repo_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        if os.path.isfile(os.path.join(repo_root, "deploy.toml")):
            repo_cfg = cli.resolve_config(repo_root)
            self.assertEqual(repo_cfg["prefix"], "/opt/frc-vision")
            self.assertEqual(repo_cfg["port"], cli.DEFAULT_HTTP_PORT)

    def test_verify_service_rpc_timeout_and_timeout_status_probe(self):
        import contextlib
        import io

        self.assertEqual(cli._verify_service_rpc_timeout_s(15.0, auto_rollback=False), 30.0)
        self.assertEqual(cli._verify_service_rpc_timeout_s(15.0, auto_rollback=True), 75.0)

        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "web", "dist"))
            os.makedirs(os.path.join(td, "third_party", "gpu-apriltags"))
            with open(os.path.join(td, "third_party", "gpu-apriltags", "MODULE.bazel"), "w", encoding="utf-8") as f:
                f.write('module(name = "gpu_apriltags")\n')
            with open(os.path.join(td, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                f.write("<html>ok</html>")
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write('[robot]\nteam = 5687\n[vision_host]\nssh_user = "outlies"\n')

            verify_timeouts = []
            probe_calls = []

            class FakeSession:
                def __init__(self, target, **_kw):
                    self.target = target
                def __enter__(self): return self
                def __exit__(self, *a): return None
                def run_const(self, argv, **_kw):
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                def rsync_cmd(self, extra_args, **_kw):
                    pass
                def stage0_probe(self):
                    return {"os": "Darwin", "arch": "arm64", "clt_ok": True, "filevault": "FileVault is Off.", "ssh_connection": ""}
                def call_agent(self, verb, payload, **kw):
                    if verb == "probe":
                        probe_calls.append(dict(payload))
                        if len(probe_calls) == 1:
                            return {"ok": True, "gate": {"classification": "CONFIRMED_SAFE", "code": "UNLOCKED_SAVED", "detail": "ok"}}
                        return {
                            "ok": True,
                            "current_bundle": "/opt/frc-vision/bundles/b1-rolled-back",
                            "bundle_manifest": {"bundle_id": "b1-rolled-back", "git_revision": "1111aaaa"},
                            "runtime": {"manager": "launchd-agent", "loaded": True, "running": True, "pid": 42},
                            "live_state": {"gpu_available": True, "cameras": [], "nt4": {}, "system_health": {}},
                        }
                    if verb == "remote-build":
                        return {"ok": True, "bundle_id": "b2", "previous": "bundles/b1-rolled-back", "manifest": {"bundle_id": "b2", "binary_sha256": "abc"}, "installed": True}
                    if verb == "gate-and-restart":
                        return {"ok": True, "pre_pid": 10}
                    if verb == "verify-service":
                        verify_timeouts.append(kw.get("timeout"))
                        raise subprocess.TimeoutExpired(cmd=["ssh"], timeout=kw.get("timeout"))
                    return {"ok": True}

            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                 mock.patch.object(cli.platform, "system", return_value="Linux"), \
                 mock.patch.object(cli.platform, "machine", return_value="x86_64"), \
                 contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web"])
            self.assertEqual(rc, 1)
            self.assertEqual(verify_timeouts, [75.0])
            self.assertEqual(len(probe_calls), 2)
            self.assertIn("b1-rolled-back", out.getvalue())
            self.assertIn("timed out", err.getvalue())

    def test_sudo_prevalidation_and_json_safe_redaction(self):
        import shlex

        sess = cli.SshSession("outlies@10.0.0.253")
        try:
            # 1. Password matching JSON keys ("ok") must NOT corrupt parsed JSON stdout,
            #    while sudo -S -v receives ONLY b"ok\n" and the agent exec uses
            #    `sudo -k -S -p ""` with b"ok\n" prepended to the framed agent stdin
            #    (so macOS per-ppid sudoers never fails with `sudo: a password is required`).
            seen_calls = []

            def _fake_ssh_ok(cmd, **kw):
                remote = shlex.split(cmd[-1])
                seen_calls.append((remote, kw.get("input")))
                if remote == ["sudo", "-n", "true"]:
                    return mock.MagicMock(returncode=1, stdout="", stderr="sudo: a password is required")
                if remote == ["sudo", "-S", "-p", "", "-v"]:
                    return mock.MagicMock(returncode=0, stdout=b"", stderr=b"")
                return mock.MagicMock(returncode=0, stdout=b'{"ok":true,"status":"ok"}', stderr=b"")

            with mock.patch.object(cli.sys.stdin, "isatty", return_value=True), \
                 mock.patch.object(cli.getpass, "getpass", return_value="ok"), \
                 mock.patch.object(cli.subprocess, "run", side_effect=_fake_ssh_ok):
                res = sess.call_agent("apply", {"prefix": "/opt/frc-vision"}, use_sudo=True)
            self.assertEqual(res, {"ok": True, "status": "ok"})
            self.assertEqual(seen_calls[1][0], ["sudo", "-S", "-p", "", "-v"])
            self.assertEqual(seen_calls[1][1], b"ok\n")
            self.assertEqual(seen_calls[2][0][:7], ["sudo", "-k", "-S", "-p", "", "/usr/bin/python3", "-c"])
            self.assertTrue(seen_calls[2][1].startswith(b"ok\nFRC_AGENT_STDIN_V1 "))

            # 2. Failed sudo -S -v fails immediately on attempt 1 without streaming the agent.
            seen_calls.clear()

            def _fake_ssh_bad_pw(cmd, **kw):
                remote = shlex.split(cmd[-1])
                seen_calls.append((remote, kw.get("input")))
                if remote == ["sudo", "-n", "true"]:
                    return mock.MagicMock(returncode=1, stdout="", stderr="")
                if remote == ["sudo", "-S", "-p", "", "-v"]:
                    return mock.MagicMock(returncode=1, stdout=b"", stderr=b"Sorry, bad secretpw")
                raise AssertionError("agent must not be streamed after sudo -v failure")

            with mock.patch.object(cli.sys.stdin, "isatty", return_value=True), \
                 mock.patch.object(cli.getpass, "getpass", return_value="secretpw"), \
                 mock.patch.object(cli.subprocess, "run", side_effect=_fake_ssh_bad_pw):
                res_bad = sess.call_agent("apply", {}, use_sudo=True)
            self.assertFalse(res_bad["ok"])
            self.assertNotIn("secretpw", res_bad["error"])
            self.assertIn("<redacted>", res_bad["error"])
            self.assertEqual(len(seen_calls), 2)

            # 3. Unparseable JSON stdout containing sudo_pw still redacts sudo_pw in error output.
            def _fake_ssh_bad_json(cmd, **kw):
                remote = shlex.split(cmd[-1])
                if remote == ["sudo", "-n", "true"]:
                    return mock.MagicMock(returncode=1, stdout="", stderr="")
                if remote == ["sudo", "-S", "-p", "", "-v"]:
                    return mock.MagicMock(returncode=0, stdout=b"", stderr=b"")
                return mock.MagicMock(returncode=1, stdout=b"not json secretpw", stderr=b"")

            with mock.patch.object(cli.sys.stdin, "isatty", return_value=True), \
                 mock.patch.object(cli.getpass, "getpass", return_value="secretpw"), \
                 mock.patch.object(cli.subprocess, "run", side_effect=_fake_ssh_bad_json):
                res_err = sess.call_agent("apply", {}, use_sudo=True)
            self.assertFalse(res_err["ok"])
            self.assertNotIn("secretpw", res_err["error"])
            self.assertIn("<redacted>", res_err["error"])
        finally:
            sess.close()

    def test_provision_aborts_stage3_and_stage4_on_probe_only_stage2_failure(self):
        import contextlib
        import io

        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write(
                    '[vision_host]\naddress = "10.56.87.11"\nmask = "255.255.255.0"\n'
                    'router = "10.56.87.1"\nssh_user = "outlies"\nhostname = "vision-mini"\nbuild_host = true\n'
                )
            seen_verbs = []

            class FakeSession:
                def __init__(self, target, **_kw):
                    self.target = target
                def __enter__(self): return self
                def __exit__(self, *a): return None
                def close(self): pass
                def stage0_probe(self):
                    return {"os": "Darwin", "arch": "arm64", "clt_ok": True, "filevault": "FileVault is On.", "ssh_connection": ""}
                def call_agent(self, verb, _payload, **_kw):
                    seen_verbs.append(verb)
                    if verb == "setup-build-host":
                        return {"ok": True}
                    if verb == "apply":
                        # Probe-only item failed: errors=[] but ok=False!
                        return {
                            "ok": False,
                            "errors": [],
                            "items": [
                                {"id": "macos.filevault", "status": "fail", "actual": "FileVault is On.", "expected": "FileVault is Off."},
                            ],
                        }
                    raise AssertionError(f"Stage 3/4 verb {verb!r} must not run after Stage 2 probe-only failure")

            out, err = io.StringIO(), io.StringIO()
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.dict(os.environ, {"VISION_SKIP_SUBNET_CHECK": "1", "VISION_TEST_APPLY_DELAY_S": "0"}), \
                 contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                rc = cli.main(["--repo", td, "provision", "outlies@10.0.0.253", "--network"])
            self.assertEqual(rc, 1)
            self.assertEqual(seen_verbs, ["setup-build-host", "apply"])
            self.assertIn("macos.filevault", err.getvalue())

    def test_provision_stage4_resolves_ssh_alias_hostname_port_and_identity(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write(
                    '[vision_host]\naddress = "10.56.87.11"\nmask = "255.255.255.0"\n'
                    'router = "10.56.87.1"\nssh_user = "outlies"\nhostname = "vision-mini"\nbuild_host = false\n'
                )
            seen_sessions = []

            class FakeSession:
                def __init__(self, target, dry_run=False, host_key_alias="", **kw):
                    self.target = target
                    seen_sessions.append((target, host_key_alias, dict(kw)))
                def __enter__(self): return self
                def __exit__(self, *a): return None
                def close(self): pass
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

            ssh_g_out = (
                "user outlies\n"
                "hostname 10.0.0.253\n"
                "port 2222\n"
                "identitiesonly no\n"
                "identityfile ~/.ssh/id_rsa\n"
                "identityfile ~/.ssh/id_vision_custom\n"
            )
            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli.subprocess, "run", return_value=mock.MagicMock(returncode=0, stdout=ssh_g_out, stderr="")), \
                 mock.patch.dict(os.environ, {"VISION_SKIP_SUBNET_CHECK": "1", "VISION_TEST_APPLY_DELAY_S": "0"}):
                rc = cli.main(["--repo", td, "provision", "vision-mini", "--network"])
            self.assertEqual(rc, 0)
            self.assertEqual(seen_sessions[1], (
                "outlies@10.56.87.11",
                "10.0.0.253",
                {"port": 2222, "identity_files": ["~/.ssh/id_vision_custom"]},
            ))

            # Verify real SshSession propagates HostKeyAlias, Port, and IdentityFile into ssh_opts().
            real_sess = cli.SshSession(
                "outlies@10.56.87.11",
                host_key_alias="10.0.0.253",
                port=2222,
                identity_files=["~/.ssh/id_vision_custom"],
            )
            try:
                opts = real_sess.ssh_opts()
                self.assertIn("HostKeyAlias=10.0.0.253", opts)
                self.assertIn("Port=2222", opts)
                self.assertIn("IdentityFile=~/.ssh/id_vision_custom", opts)
            finally:
                real_sess.close()

    def test_deploy_push_mode_uses_bazelisk_and_resolve_bazel_bin_dir(self):
        import struct

        with tempfile.TemporaryDirectory() as td:
            custom_bin = os.path.join(td, "custom-bazel-bin")
            bin_path = os.path.join(custom_bin, "server", "vision_server")
            os.makedirs(os.path.dirname(bin_path))
            with open(bin_path, "wb") as f:
                f.write(b"\x7fELF" + b"\x02\x01\x01" + b"\x00" * 9 + struct.pack("<HH", 2, 62) + b"\x00" * 16)
            os.makedirs(os.path.join(td, "web", "dist"))
            with open(os.path.join(td, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                f.write("<html>ok</html>")
            os.makedirs(os.path.join(td, "core", "data"))
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write('[vision_host]\nssh_user = "outlies"\n')

            seen_build_cmds = []

            class FakeSession:
                def __init__(self, target, **_kw):
                    self.target = target
                def __enter__(self): return self
                def __exit__(self, *a): return None
                def run_const(self, argv, **_kw):
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                def rsync_cmd(self, extra_args, **_kw):
                    pass
                def stage0_probe(self):
                    return {"os": "Linux", "arch": "x86_64", "clt_ok": True, "filevault": "", "ssh_connection": ""}
                def call_agent(self, verb, _payload, **_kw):
                    if verb == "probe":
                        return {"ok": True, "gate": {"classification": "CONFIRMED_SAFE", "code": "OK", "detail": "ok"}}
                    if verb == "install":
                        return {"ok": True, "bundle_id": "b1", "manifest": {"bundle_id": "b1", "binary_sha256": "abc"}}
                    return {"ok": True}

            def _fake_build(cmd, **_kw):
                seen_build_cmds.append(list(cmd))
                return mock.MagicMock(returncode=0)

            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                 mock.patch.object(cli.local_dev, "find_bazel", return_value="/usr/local/bin/bazelisk"), \
                 mock.patch.object(cli.local_dev, "resolve_bazel_bin_dir", return_value=custom_bin) as mock_bin_dir, \
                 mock.patch.object(cli.subprocess, "run", side_effect=_fake_build), \
                 mock.patch.object(cli.platform, "system", return_value="Linux"), \
                 mock.patch.object(cli.platform, "machine", return_value="x86_64"):
                rc = cli.main(["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web", "--no-restart"])
            self.assertEqual(rc, 0)
            self.assertEqual(seen_build_cmds[0], ["/usr/local/bin/bazelisk", "build", "-c", "opt", "//server:vision_server"])
            mock_bin_dir.assert_called_once_with(td, "/usr/local/bin/bazelisk", opt=True)


class ModelAssetsAndCliTest(unittest.TestCase):
    @staticmethod
    def _sha256_bytes(data: bytes) -> str:
        import hashlib
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _make_zip_bytes(entries: list[tuple[str, bytes, int | None]]) -> bytes:
        import io
        import zipfile
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, payload, mode in entries:
                zi = zipfile.ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
                if mode is not None:
                    zi.external_attr = (mode & 0xFFFF) << 16
                zf.writestr(zi, payload)
        return buf.getvalue()

    def test_load_shipped_catalog(self):
        repo_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
        catalog = cli.model_assets.load_catalog(repo_root)
        self.assertEqual(catalog["schema_version"], 1)
        assets = catalog["assets"]
        self.assertEqual(len(assets), 7)
        default_ids = {e["id"] for e in assets if e["default_sync"]}
        self.assertEqual(
            default_ids,
            {
                "yolo26n-depth-768x576-f16",
                "depth-anything-v2-small-f16p6",
                "2026-rebuilt-field-glb",
            },
        )

    def test_models_list_sync_offline_check_all_three_source_types(self):
        import contextlib
        import http.server
        import io
        import threading

        glb_bytes = b"glTF\x02\x00\x00\x00fake-glb-payload"
        hf_manifest = b'{"fileFormatVersion":"1.0.0","itemInfoEntries":{}}'
        hf_model = b"fake-coreml-model-bytes"
        zip_manifest = b'{"fileFormatVersion":"1.0.0","rootModelIdentifier":"zip"}'
        zip_weights = b"fake-weights-12345678"
        zip_bytes = self._make_zip_bytes([
            ("OptZip.mlpackage/Manifest.json", zip_manifest, 0o100644),
            ("OptZip.mlpackage/Data/com.apple.CoreML/weights/weight.bin", zip_weights, 0o100644),
        ])

        routes = {
            "/field.glb": glb_bytes,
            "/hf/Manifest.json": hf_manifest,
            "/hf/Data/com.apple.CoreML/model.mlmodel": hf_model,
            "/opt.mlpackage.zip": zip_bytes,
        }
        hits: list[str] = []

        class _AssetHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                hits.append(self.path)
                payload = routes.get(self.path)
                if payload is None:
                    self.send_response(404)
                    self.end_headers()
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, _fmt, *_args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), _AssetHandler)
        port = srv.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                catalog_doc = {
                    "schema_version": 1,
                    "assets": [
                        {
                            "id": "direct-field",
                            "name": "test_field.glb",
                            "kind": "field_3d",
                            "runtime": "metal_glb",
                            "target_dir": "fields",
                            "default_sync": True,
                            "size_bytes": len(glb_bytes),
                            "url": f"{base_url}/field.glb",
                            "sha256": self._sha256_bytes(glb_bytes),
                        },
                        {
                            "id": "multi-hf-model",
                            "name": "MultiBundle.mlpackage",
                            "kind": "ml_depth",
                            "runtime": "coreml",
                            "target_dir": "models",
                            "default_sync": True,
                            "size_bytes": len(hf_manifest) + len(hf_model),
                            "files": [
                                {
                                    "rel_path": "Manifest.json",
                                    "url": f"{base_url}/hf/Manifest.json",
                                    "sha256": self._sha256_bytes(hf_manifest),
                                    "size_bytes": len(hf_manifest),
                                },
                                {
                                    "rel_path": "Data/com.apple.CoreML/model.mlmodel",
                                    "url": f"{base_url}/hf/Data/com.apple.CoreML/model.mlmodel",
                                    "sha256": self._sha256_bytes(hf_model),
                                    "size_bytes": len(hf_model),
                                },
                            ],
                        },
                        {
                            "id": "opt-zip-model",
                            "name": "OptZip.mlpackage",
                            "kind": "ml_depth",
                            "runtime": "coreml",
                            "target_dir": "models",
                            "default_sync": False,
                            "size_bytes": len(zip_manifest) + len(zip_weights),
                            "archive_url": f"{base_url}/opt.mlpackage.zip",
                            "archive_sha256": self._sha256_bytes(zip_bytes),
                            "archive_size_bytes": len(zip_bytes),
                        },
                    ],
                }
                cat_path = os.path.join(td, "core", "data", "model_catalog.json")
                os.makedirs(os.path.dirname(cat_path), exist_ok=True)
                with open(cat_path, "w", encoding="utf-8") as f:
                    json.dump(catalog_doc, f)

                models_dir = os.path.join(td, "models")
                fields_dir = os.path.join(td, "fields")

                # Allow localhost HTTP only within this hermetic test.
                orig_load = cli.model_assets.load_catalog
                orig_sync = cli.model_assets.sync_catalog

                def _test_load(rdir, **_kw):
                    return orig_load(rdir, allow_http_localhost=True)

                def _test_sync(*a, **kw):
                    kw["allow_http_localhost"] = True
                    return orig_sync(*a, **kw)

                with mock.patch.object(cli.model_assets, "load_catalog", side_effect=_test_load), \
                     mock.patch.object(cli.model_assets, "sync_catalog", side_effect=_test_sync):
                    # 1. Initially all 3 missing.
                    out_list = io.StringIO()
                    with contextlib.redirect_stdout(out_list):
                        rc = cli.main([
                            "--repo", td, "models", "list", "--json",
                            "--models-dir", models_dir, "--fields-dir", fields_dir,
                        ])
                    self.assertEqual(rc, 0)
                    listed = json.loads(out_list.getvalue())
                    self.assertEqual([a["installed"] for a in listed["assets"]], [False, False, False])

                    # 2. Default sync fetches only the 2 default_sync assets.
                    out_sync = io.StringIO()
                    with contextlib.redirect_stdout(out_sync):
                        rc = cli.main([
                            "--repo", td, "models", "sync",
                            "--models-dir", models_dir, "--fields-dir", fields_dir,
                        ])
                    self.assertEqual(rc, 0)
                    self.assertEqual(len(hits), 3)  # 1 direct + 2 multi-file
                    self.assertTrue(os.path.isfile(os.path.join(fields_dir, "test_field.glb")))
                    self.assertTrue(os.path.isfile(os.path.join(models_dir, "MultiBundle.mlpackage", "Manifest.json")))
                    self.assertFalse(os.path.exists(os.path.join(models_dir, "OptZip.mlpackage")))

                    # 3. Re-running default sync is idempotent (zero new HTTP hits).
                    with contextlib.redirect_stdout(io.StringIO()):
                        rc = cli.main([
                            "--repo", td, "models", "sync",
                            "--models-dir", models_dir, "--fields-dir", fields_dir,
                        ])
                    self.assertEqual(rc, 0)
                    self.assertEqual(len(hits), 3)

                    # 4. Offline check passes for defaults, fails for --all.
                    with contextlib.redirect_stdout(io.StringIO()):
                        rc_ok = cli.main([
                            "--repo", td, "models", "sync", "--offline-check",
                            "--models-dir", models_dir, "--fields-dir", fields_dir,
                        ])
                    self.assertEqual(rc_ok, 0)
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                        rc_all = cli.main([
                            "--repo", td, "models", "sync", "--all", "--offline-check",
                            "--models-dir", models_dir, "--fields-dir", fields_dir,
                        ])
                    self.assertEqual(rc_all, 1)

                    # 5. Sync optional zip archive by --id.
                    with contextlib.redirect_stdout(io.StringIO()):
                        rc_opt = cli.main([
                            "--repo", td, "models", "sync", "--id", "opt-zip-model",
                            "--models-dir", models_dir, "--fields-dir", fields_dir,
                        ])
                    self.assertEqual(rc_opt, 0)
                    self.assertEqual(len(hits), 4)
                    extracted_weights = os.path.join(
                        models_dir, "OptZip.mlpackage", "Data", "com.apple.CoreML", "weights", "weight.bin"
                    )
                    with open(extracted_weights, "rb") as wf:
                        self.assertEqual(wf.read(), zip_weights)

                    # 6. Human-readable list and JSON list both reflect all 3 installed.
                    out_tbl = io.StringIO()
                    with contextlib.redirect_stdout(out_tbl):
                        rc_tbl = cli.main([
                            "--repo", td, "models", "list",
                            "--models-dir", models_dir, "--fields-dir", fields_dir,
                        ])
                    self.assertEqual(rc_tbl, 0)
                    self.assertIn("installed", out_tbl.getvalue())

                    # 7. Tampering installed direct file causes offline-check to fail closed.
                    with open(os.path.join(fields_dir, "test_field.glb"), "wb") as tf:
                        tf.write(b"corrupted-bytes")
                    err_tamper = io.StringIO()
                    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err_tamper):
                        rc_bad = cli.main([
                            "--repo", td, "models", "sync", "--offline-check",
                            "--models-dir", models_dir, "--fields-dir", fields_dir,
                        ])
                    self.assertEqual(rc_bad, 1)
                    self.assertIn("sha256 mismatch", err_tamper.getvalue())
        finally:
            srv.shutdown()
            srv.server_close()

    def test_sync_fail_closed_security_rejections(self):
        import contextlib
        import http.server
        import io
        import stat
        import threading

        bad_sha_payload = b"wrong-payload"
        zip_slip_bytes = self._make_zip_bytes([("../escape.txt", b"pwned", 0o100644)])
        zip_symlink_bytes = self._make_zip_bytes([
            ("Sym.mlpackage/Manifest.json", b"/etc/passwd", stat.S_IFLNK | 0o777),
        ])

        routes = {
            "/bad.glb": bad_sha_payload,
            "/slip.zip": zip_slip_bytes,
            "/sym.zip": zip_symlink_bytes,
        }

        class _SecHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                payload = routes.get(self.path, b"")
                self.send_response(200 if self.path in routes else 404)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, _fmt, *_args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), _SecHandler)
        port = srv.server_address[1]
        base_url = f"http://127.0.0.1:{port}"
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                models_dir = os.path.join(td, "models")
                fields_dir = os.path.join(td, "fields")

                # 1. Non-HTTPS URL rejected by default validator.
                with self.assertRaises(ValueError):
                    cli.model_assets.validate_catalog({
                        "schema_version": 1,
                        "assets": [{
                            "id": "insecure",
                            "name": "a.glb",
                            "kind": "field_3d",
                            "runtime": "metal_glb",
                            "target_dir": "fields",
                            "default_sync": True,
                            "size_bytes": 10,
                            "url": f"{base_url}/bad.glb",
                            "sha256": "0" * 64,
                        }],
                    })

                # 2. SHA-256 mismatch fails closed and leaves no temp/target file.
                with self.assertRaises(ValueError) as ctx_sha:
                    cli.model_assets.sync_catalog_entry(
                        {
                            "id": "bad-sha",
                            "name": "bad.glb",
                            "kind": "field_3d",
                            "runtime": "metal_glb",
                            "target_dir": "fields",
                            "default_sync": True,
                            "size_bytes": len(bad_sha_payload),
                            "url": f"{base_url}/bad.glb",
                            "sha256": "0" * 64,
                        },
                        models_dir,
                        fields_dir,
                        allow_http_localhost=True,
                    )
                self.assertIn("SHA-256 mismatch", str(ctx_sha.exception))
                self.assertEqual(os.listdir(fields_dir), [])

                # 3. Zip-slip archive rejected.
                with self.assertRaises(ValueError) as ctx_slip:
                    cli.model_assets.sync_catalog_entry(
                        {
                            "id": "slip",
                            "name": "Slip.mlpackage",
                            "kind": "ml_depth",
                            "runtime": "coreml",
                            "target_dir": "models",
                            "default_sync": True,
                            "size_bytes": 10,
                            "archive_url": f"{base_url}/slip.zip",
                            "archive_sha256": self._sha256_bytes(zip_slip_bytes),
                            "archive_size_bytes": len(zip_slip_bytes),
                        },
                        models_dir,
                        fields_dir,
                        allow_http_localhost=True,
                    )
                self.assertIn("unsafe member path", str(ctx_slip.exception))
                self.assertFalse(os.path.exists(os.path.join(td, "escape.txt")))

                # 4. Symlink member in zip rejected.
                with self.assertRaises(ValueError) as ctx_sym:
                    cli.model_assets.sync_catalog_entry(
                        {
                            "id": "sym",
                            "name": "Sym.mlpackage",
                            "kind": "ml_depth",
                            "runtime": "coreml",
                            "target_dir": "models",
                            "default_sync": True,
                            "size_bytes": 10,
                            "archive_url": f"{base_url}/sym.zip",
                            "archive_sha256": self._sha256_bytes(zip_symlink_bytes),
                            "archive_size_bytes": len(zip_symlink_bytes),
                        },
                        models_dir,
                        fields_dir,
                        allow_http_localhost=True,
                    )
                self.assertIn("symlink", str(ctx_sym.exception))

                # 5. CLI usage rejections (--all + --id, unknown --id, --profile on models).
                repo_root = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
                with contextlib.redirect_stderr(io.StringIO()):
                    rc_conflict = cli.main(["--repo", repo_root, "models", "sync", "--all", "--id", "x"])
                self.assertEqual(rc_conflict, 2)
                with contextlib.redirect_stderr(io.StringIO()):
                    rc_unknown = cli.main(["--repo", repo_root, "models", "sync", "--id", "does-not-exist"])
                self.assertEqual(rc_unknown, 1)
                with contextlib.redirect_stderr(io.StringIO()):
                    rc_prof = cli.main(["--profile", "lab", "--repo", repo_root, "models", "list"])
                self.assertEqual(rc_prof, 2)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_deploy_offline_asset_sync_and_skip_assets(self):
        import contextlib
        import io
        import struct

        with tempfile.TemporaryDirectory() as td:
            models_dir = os.path.join(td, "local_models")
            fields_dir = os.path.join(td, "local_fields")
            os.makedirs(models_dir)
            os.makedirs(fields_dir)

            mkdir_calls: list[list[str]] = []
            rsync_calls: list[list[str]] = []

            class FakeAssetSsh:
                target = "outlies@10.56.87.11"

                def run_const(self, argv, **_kw):
                    mkdir_calls.append(list(argv))
                    return mock.MagicMock(returncode=0, stdout="", stderr="")

                def rsync_cmd(self, extra_args, **_kw):
                    rsync_calls.append(list(extra_args))

            # 1. Empty dirs -> no-op.
            with contextlib.redirect_stdout(io.StringIO()):
                counts_empty = cli._sync_assets_to_host(FakeAssetSsh(), models_dir=models_dir, fields_dir=fields_dir)
            self.assertEqual(counts_empty, (0, 0))
            self.assertEqual(mkdir_calls, [])
            self.assertEqual(rsync_calls, [])

            # 2. Populated dirs -> mkdir + rsync with safe excludes and no --delete.
            os.makedirs(os.path.join(models_dir, "Demo.mlpackage"))
            with open(os.path.join(fields_dir, "2026_rebuilt.glb"), "wb") as f:
                f.write(b"glTF")
            with contextlib.redirect_stdout(io.StringIO()):
                counts = cli._sync_assets_to_host(FakeAssetSsh(), models_dir=models_dir, fields_dir=fields_dir)
            self.assertEqual(counts, (1, 1))
            self.assertEqual(mkdir_calls, [["mkdir", "-p", ".config/frc-vision/models", ".config/frc-vision/fields"]])
            self.assertEqual(len(rsync_calls), 2)
            for call_args in rsync_calls:
                self.assertIn("-a", call_args)
                self.assertIn(".DS_Store", call_args)
                self.assertNotIn("--delete", call_args)
            self.assertIn("outlies@10.56.87.11:.config/frc-vision/models/", rsync_calls[0])
            self.assertIn("outlies@10.56.87.11:.config/frc-vision/fields/", rsync_calls[1])

            # 3. cmd_deploy invokes _sync_assets_to_host by default, and skips it with --skip-assets.
            custom_bin = os.path.join(td, "custom-bazel-bin")
            bin_path = os.path.join(custom_bin, "server", "vision_server")
            os.makedirs(os.path.dirname(bin_path))
            with open(bin_path, "wb") as f:
                f.write(b"\x7fELF" + b"\x02\x01\x01" + b"\x00" * 9 + struct.pack("<HH", 2, 62) + b"\x00" * 16)
            os.makedirs(os.path.join(td, "web", "dist"))
            with open(os.path.join(td, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                f.write("<html>ok</html>")
            os.makedirs(os.path.join(td, "core", "data"))
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write('[vision_host]\nssh_user = "outlies"\n')

            class FakeDeploySession:
                def __init__(self, target, **_kw):
                    self.target = target
                def __enter__(self): return self
                def __exit__(self, *a): return None
                def run_const(self, _argv, **_kw):
                    return mock.MagicMock(returncode=0, stdout="", stderr="")
                def rsync_cmd(self, _extra_args, **_kw):
                    pass
                def stage0_probe(self):
                    return {"os": "Linux", "arch": "x86_64", "clt_ok": True, "filevault": "", "ssh_connection": ""}
                def call_agent(self, verb, _payload, **_kw):
                    if verb == "probe":
                        return {"ok": True, "gate": {"classification": "CONFIRMED_SAFE", "code": "OK", "detail": "ok"}}
                    if verb == "install":
                        return {"ok": True, "bundle_id": "b1", "manifest": {"bundle_id": "b1", "binary_sha256": "abc"}}
                    return {"ok": True}

            for extra_flag, expected_calls in (([], 1), (["--skip-assets"], 0)):
                with mock.patch.object(cli, "SshSession", FakeDeploySession), \
                     mock.patch.object(cli, "check_git_clean", return_value=("abcdef123456", False, "")), \
                     mock.patch.object(cli.local_dev, "find_bazel", return_value="/usr/local/bin/bazelisk"), \
                     mock.patch.object(cli.local_dev, "resolve_bazel_bin_dir", return_value=custom_bin), \
                     mock.patch.object(cli.subprocess, "run", return_value=mock.MagicMock(returncode=0)), \
                     mock.patch.object(cli.platform, "system", return_value="Linux"), \
                     mock.patch.object(cli.platform, "machine", return_value="x86_64"), \
                     mock.patch.object(cli, "_sync_assets_to_host", return_value=(1, 1)) as mock_sync, \
                     contextlib.redirect_stdout(io.StringIO()):
                    rc = cli.main(
                        ["--repo", td, "deploy", "outlies@10.0.0.253", "--skip-web", "--no-restart"] + extra_flag
                    )
                self.assertEqual(rc, 0)
                self.assertEqual(mock_sync.call_count, expected_calls)


class NetworkSubcommandDelegationTest(unittest.TestCase):
    SAMPLE_TOML = """\
[robot]
team = 5687

[vision_host]
address = "10.0.0.253"
ssh_user = "outliers"
interface = "Ethernet"

[profiles.comp]
team = 254
address = "10.2.54.11"
ssh_user = "frc"
interface = "USB 10/100/1000 LAN"
"""

    def test_network_status_static_dhcp_hostname_radios_scan_inherit_deploy_toml(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write(self.SAMPLE_TOML)

            captured: list[object] = []

            def fake_dispatch(ns):
                captured.append(ns)
                return 0

            with mock.patch.object(cli.frc_net, "dispatch", side_effect=fake_dispatch):
                # 1. status inherits ssh_user@address + explicit interface.
                self.assertEqual(cli.main(["--repo", td, "network", "status"]), 0)
                self.assertEqual(captured[-1].host, "outliers@10.0.0.253")
                self.assertEqual(captured[-1].interface, "Ethernet")

                # 2. status --local ignores remote host & interface from deploy.toml.
                self.assertEqual(cli.main(["--repo", td, "network", "status", "--local"]), 0)
                self.assertTrue(captured[-1].local)
                self.assertIsNone(captured[-1].host)
                self.assertEqual(captured[-1].interface, "")

                # 3. static inherits host, team, and explicit interface.
                self.assertEqual(cli.main(["--repo", td, "network", "static", "--dry-run"]), 0)
                self.assertEqual(captured[-1].host, "outliers@10.0.0.253")
                self.assertEqual(captured[-1].team, 5687)
                self.assertEqual(captured[-1].interface, "Ethernet")

                # 4. static --ip does NOT inject deploy.toml team (avoids mutual exclusion error).
                self.assertEqual(
                    cli.main(["--repo", td, "network", "static", "--ip", "10.56.87.20", "--dry-run"]),
                    0,
                )
                self.assertIsNone(captured[-1].team)
                self.assertEqual(captured[-1].ip, "10.56.87.20")

                # 5. dhcp and radios inherit host & explicit interface.
                self.assertEqual(cli.main(["--repo", td, "network", "dhcp", "--dry-run"]), 0)
                self.assertEqual(captured[-1].host, "outliers@10.0.0.253")
                self.assertEqual(captured[-1].interface, "Ethernet")

                self.assertEqual(cli.main(["--repo", td, "network", "radios", "--off", "--dry-run"]), 0)
                self.assertEqual(captured[-1].host, "outliers@10.0.0.253")

                # 6. hostname single-arg form inherits host from deploy.toml; two-arg form preserves explicit host.
                self.assertEqual(cli.main(["--repo", td, "network", "hostname", "vision-mini", "--dry-run"]), 0)
                self.assertEqual(captured[-1].host_or_name, "outliers@10.0.0.253")
                self.assertEqual(captured[-1].name, "vision-mini")

                self.assertEqual(
                    cli.main(["--repo", td, "network", "hostname", "other@10.0.0.99", "vision-mini", "--dry-run"]),
                    0,
                )
                self.assertEqual(captured[-1].host_or_name, "other@10.0.0.99")
                self.assertEqual(captured[-1].name, "vision-mini")

                # 7. scan inherits team unless --subnet is passed.
                self.assertEqual(cli.main(["--repo", td, "network", "scan"]), 0)
                self.assertEqual(captured[-1].team, 5687)
                self.assertEqual(captured[-1].subnet, "")

                self.assertEqual(cli.main(["--repo", td, "network", "scan", "--subnet", "10.0.0"]), 0)
                self.assertIsNone(captured[-1].team)
                self.assertEqual(captured[-1].subnet, "10.0.0")

    def test_network_profile_positions_and_fail_closed_conflicts(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write(self.SAMPLE_TOML)

            captured: list[object] = []

            def fake_dispatch(ns):
                captured.append(ns)
                return 0

            with mock.patch.object(cli.frc_net, "dispatch", side_effect=fake_dispatch):
                for argv in (
                    ["--repo", td, "--profile", "comp", "network", "static", "--dry-run"],
                    ["--repo", td, "network", "--profile", "comp", "static", "--dry-run"],
                    ["--repo", td, "network", "static", "--profile", "comp", "--dry-run"],
                ):
                    self.assertEqual(cli.main(argv), 0, f"failed for {argv}")
                    self.assertEqual(captured[-1].host, "frc@10.2.54.11")
                    self.assertEqual(captured[-1].team, 254)
                    self.assertEqual(captured[-1].interface, "USB 10/100/1000 LAN")

                # scan with --profile inherits profile team.
                self.assertEqual(cli.main(["--repo", td, "network", "scan", "--profile", "comp"]), 0)
                self.assertEqual(captured[-1].team, 254)

            # Fail closed on --profile combined with --local.
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = cli.main(["--repo", td, "network", "status", "--local", "--profile", "comp"])
            self.assertEqual(rc, 1)
            self.assertIn("--profile cannot be combined with --local", err.getvalue())

            # Fail closed on conflicting --profile values.
            err2 = io.StringIO()
            with contextlib.redirect_stderr(err2):
                rc2 = cli.main(["--repo", td, "--profile", "comp", "network", "--profile", "other", "status"])
            self.assertEqual(rc2, 1)
            self.assertIn("conflicting --profile", err2.getvalue())

    def test_network_omitted_toml_interface_preserves_frc_net_autodetect(self):
        with tempfile.TemporaryDirectory() as td:
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write('[vision_host]\naddress = "10.0.0.253"\nssh_user = "outliers"\n')

            captured: list[object] = []
            with mock.patch.object(cli.frc_net, "dispatch", side_effect=lambda ns: (captured.append(ns), 0)[1]):
                self.assertEqual(cli.main(["--repo", td, "network", "status"]), 0)
            self.assertEqual(captured[-1].host, "outliers@10.0.0.253")
            # Must stay empty so frc_net.py auto-detects the actual wired Ethernet service.
            self.assertEqual(captured[-1].interface, "")


class DeployHardeningRegressionTest(unittest.TestCase):
    def test_netmask_and_broadcast_validation(self):
        with self.assertRaises(ValueError):
            cli.validate_ipv4_host("255.255.255.255", "address")
        for bad_mask in ("0.0.0.0", "255.255.255.255", "255.0.255.0"):
            with self.assertRaises(ValueError):
                cli.validate_netmask(bad_mask)
        self.assertEqual(cli.validate_netmask("255.255.255.0"), "255.255.255.0")

    def test_sudo_probe_ssh_255_fails_fast_without_prompting(self):
        ssh = cli.SshSession("vision@10.56.87.11")
        fake_stdin = mock.MagicMock()
        fake_stdin.isatty.return_value = True
        with mock.patch.object(sys, "stdin", fake_stdin), \
             mock.patch.object(
                 ssh,
                 "run_const",
                 return_value=mock.MagicMock(returncode=255, stdout="", stderr="No route to host"),
             ), \
             mock.patch.object(cli.getpass, "getpass") as getpass_mock:
            res = ssh.call_agent("gate-and-restart", {"prefix": "/opt/frc-vision"}, use_sudo=True)
        self.assertFalse(res["ok"])
        self.assertIn("No route to host", res["error"])
        getpass_mock.assert_not_called()

    def test_gate_and_restart_timeout_triggers_rollback_recovery(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, "web", "dist"))
            with open(os.path.join(td, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                f.write("<html></html>\n")
            with open(os.path.join(td, "deploy.toml"), "w", encoding="utf-8") as f:
                f.write(
                    "[robot]\nteam = 5687\n\n"
                    "[vision_host]\naddress = \"10.56.87.11\"\nssh_user = \"vision\"\n"
                )
            verbs: list[str] = []
            restart_calls = {"n": 0}

            class FakeSession:
                def __init__(self, target, **_kw):
                    self.target = target

                def __enter__(self):
                    return self

                def __exit__(self, *_a):
                    self.close()
                    return False

                def close(self):
                    pass

                def run_const(self, *_a, **_kw):
                    return mock.MagicMock(returncode=0, stdout="", stderr="")

                def rsync_cmd(self, *_a, **_kw):
                    return None

                def stage0_probe(self):
                    return {"os": "Darwin", "arch": "arm64", "clt_ok": True, "filevault": "FileVault is Off.", "ssh_connection": ""}

                def call_agent(self, verb, _payload, **_kw):
                    verbs.append(verb)
                    if verb == "probe":
                        return {
                            "ok": True,
                            "gate": {"classification": "CONFIRMED_SAFE", "code": "UNLOCKED_SAVED", "detail": "ok"},
                        }
                    if verb == "remote-build":
                        return {
                            "ok": True,
                            "bundle_id": "new-b2",
                            "previous": "bundles/old-b1",
                            "manifest": {"bundle_id": "new-b2", "binary_sha256": "a" * 64},
                        }
                    if verb == "gate-and-restart":
                        restart_calls["n"] += 1
                        if restart_calls["n"] == 1:
                            raise subprocess.TimeoutExpired(cmd=["ssh"], timeout=60)
                        return {"ok": True, "pre_pid": 123}
                    if verb == "rollback":
                        return {
                            "ok": True,
                            "current": "bundles/old-b1",
                            "manifest": {"bundle_id": "old-b1", "binary_sha256": "b" * 64},
                        }
                    if verb == "verify-service":
                        return {"ok": True, "live_state": {}, "manifest": {"bundle_id": "old-b1"}}
                    return {"ok": True}

            with mock.patch.object(cli, "SshSession", FakeSession), \
                 mock.patch.object(cli, "check_git_clean", return_value=("deadbeef", False, "")), \
                 mock.patch.object(cli, "ensure_submodules_present"), \
                 mock.patch.object(cli.platform, "system", return_value="Linux"), \
                 mock.patch.object(cli.platform, "machine", return_value="x86_64"):
                rc = cli.main(["--repo", td, "deploy", "vision@10.56.87.11", "--skip-assets", "--skip-web"])
            self.assertEqual(rc, 1)
            self.assertEqual(
                verbs,
                ["probe", "remote-build", "gate-and-restart", "rollback", "gate-and-restart", "verify-service"],
            )

    def test_model_assets_safe_redirect_handler_blocks_downgrade_and_sets_0644(self):
        import hashlib
        import http.server
        import stat
        import threading

        import model_assets

        handler = model_assets._SafeRedirectHandler(allow_http_localhost=False)
        req = model_assets.urllib.request.Request("https://example.com/model.onnx")
        with self.assertRaises(ValueError):
            handler.redirect_request(req, None, 302, "Found", {}, "http://169.254.169.254/latest/meta-data")

        payload = b"hello-verified-model"
        digest = hashlib.sha256(payload).hexdigest()

        class _RedirectAndServe(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                if self.path == "/bad-redirect":
                    self.send_response(302)
                    self.send_header("Location", "http://example.com/evil.onnx")
                    self.end_headers()
                    return
                if self.path == "/good.onnx":
                    self.send_response(200)
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, _fmt, *_args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), _RedirectAndServe)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            with tempfile.TemporaryDirectory() as td:
                dst = os.path.join(td, "model.onnx")
                with self.assertRaises(ValueError):
                    model_assets._download_verified_file(
                        f"http://127.0.0.1:{port}/bad-redirect",
                        digest,
                        dst,
                        timeout_s=2.0,
                        allow_http_localhost=True,
                    )
                self.assertFalse(os.path.exists(dst))

                n = model_assets._download_verified_file(
                    f"http://127.0.0.1:{port}/good.onnx",
                    digest,
                    dst,
                    timeout_s=2.0,
                    allow_http_localhost=True,
                )
                self.assertEqual(n, len(payload))
                self.assertEqual(stat.S_IMODE(os.stat(dst).st_mode), 0o644)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
