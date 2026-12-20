#!/usr/bin/env python3
"""Unit and integration tests for deploy/frc_net.py (Python 3.9+ compatible)."""

import ast
import contextlib
import io
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import frc_net  # noqa: E402


ALLOWED_STDLIB_MODULES = {
    "argparse",
    "concurrent",
    "ipaddress",
    "json",
    "os",
    "platform",
    "re",
    "secrets",
    "shlex",
    "shutil",
    "signal",
    "socket",
    "subprocess",
    "sys",
    "tempfile",
    "time",
    "typing",
}

FORBIDDEN_310_PLUS_SYMBOLS = {
    "typing": {"Self", "TypeGuard", "TypeIs", "ParamSpec", "Concatenate", "Unpack", "Never", "assert_never"},
    "sys": {"stdlib_module_names", "exception"},
    "os": {"login_tty", "process_cpu_count"},
}


def _cp(stdout: str = "", stderr: str = "", returncode: int = 0) -> subprocess.CompletedProcess:
    return subprocess.CompletedProcess(
        args=["mock"],
        returncode=returncode,
        stdout=stdout.encode("utf-8"),
        stderr=stderr.encode("utf-8"),
    )


def _audit_python39_standalone(source: str, filename: str = "<test>") -> list:
    violations = []
    tree = ast.parse(source, filename=filename)

    def _check_bitor(expr, context: str) -> None:
        for sub in ast.walk(expr):
            if isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.BitOr):
                violations.append(f"Python 3.10+ X | Y union forbidden in {context}")
                return

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".", 1)[0]
                if top not in ALLOWED_STDLIB_MODULES:
                    violations.append(f"disallowed import {alias.name}")
        elif isinstance(node, ast.ImportFrom) and node.module:
            top = node.module.split(".", 1)[0]
            if top not in ALLOWED_STDLIB_MODULES:
                violations.append(f"disallowed import from {node.module}")
            forbidden = FORBIDDEN_310_PLUS_SYMBOLS.get(node.module)
            if forbidden:
                for alias in node.names:
                    if alias.name in forbidden:
                        violations.append(f"Python 3.10+ symbol {node.module}.{alias.name} forbidden")
        node_name = type(node).__name__
        if node_name in ("Match", "TryStar", "TypeAlias"):
            violations.append(f"Python 3.10+ syntax {node_name} forbidden")
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            arg_nodes = list(node.args.posonlyargs) + list(node.args.args) + list(node.args.kwonlyargs)
            if node.args.vararg is not None:
                arg_nodes.append(node.args.vararg)
            if node.args.kwarg is not None:
                arg_nodes.append(node.args.kwarg)
            for arg in arg_nodes:
                if arg.annotation is not None:
                    _check_bitor(arg.annotation, f"arg {arg.arg}")
            if node.returns is not None:
                _check_bitor(node.returns, f"return of {node.name}")
        elif isinstance(node, ast.AnnAssign) and node.annotation is not None:
            _check_bitor(node.annotation, "AnnAssign")
        elif isinstance(node, ast.Call):
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    violations.append("subprocess shell=True is forbidden")
    return violations


class StandaloneAndAstComplianceTest(unittest.TestCase):
    def test_python39_stdlib_only_and_zero_theia_imports(self):
        src_path = os.path.realpath(frc_net.__file__)
        with open(src_path, encoding="utf-8") as f:
            source = f.read()
        self.assertTrue(source.startswith("#!/usr/bin/env python3\n"))
        st = os.stat(src_path)
        self.assertTrue(bool(st.st_mode & stat.S_IXUSR), "frc_net.py must be user-executable")

        violations = _audit_python39_standalone(source, src_path)
        self.assertEqual(violations, [], f"AST compliance failures: {violations}")

        # Verify auditor catches bad Python 3.10+ constructs & repo imports.
        self.assertTrue(_audit_python39_standalone("import vision_cli\n"))
        self.assertTrue(_audit_python39_standalone("def f(x: int | str) -> None:\n    pass\n"))
        self.assertTrue(_audit_python39_standalone("import subprocess\nsubprocess.run(['echo'], shell=True)\n"))

    def test_standalone_copy_runs_in_isolated_directory(self):
        """Copying frc_net.py alone into an empty dir (like talOS) works with zero siblings."""
        src_path = os.path.realpath(frc_net.__file__)
        with tempfile.TemporaryDirectory() as td:
            copied = os.path.join(td, "frc_net.py")
            shutil.copy2(src_path, copied)
            proc = subprocess.run(
                [sys.executable, copied, "--help"],
                cwd=td,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertIn("status", proc.stdout)
            self.assertIn("static", proc.stdout)
            self.assertIn("dhcp", proc.stdout)
            self.assertIn("hostname", proc.stdout)
            self.assertIn("radios", proc.stdout)
            self.assertIn("scan", proc.stdout)


class ValidatorsAndFrcIpMathTest(unittest.TestCase):
    def test_derive_frc_static_network(self):
        self.assertEqual(
            frc_net.derive_frc_static_network(5687),
            {
                "team": "5687",
                "subnet": "10.56.87",
                "ip": "10.56.87.11",
                "mask": "255.255.255.0",
                "router": "10.56.87.1",
            },
        )
        self.assertEqual(
            frc_net.derive_frc_static_network(1),
            {
                "team": "1",
                "subnet": "10.0.1",
                "ip": "10.0.1.11",
                "mask": "255.255.255.0",
                "router": "10.0.1.1",
            },
        )
        self.assertEqual(
            frc_net.derive_frc_static_network(25599, octet=254),
            {
                "team": "25599",
                "subnet": "10.255.99",
                "ip": "10.255.99.254",
                "mask": "255.255.255.0",
                "router": "10.255.99.1",
            },
        )

    def test_fail_closed_team_and_octet_validation(self):
        for bad_team in (0, -5, 25600, 99999, True, "5687"):
            with self.assertRaises(ValueError, msg=f"team={bad_team!r} should fail"):
                frc_net.derive_frc_static_network(bad_team)  # type: ignore[arg-type]

        for bad_octet in (0, 1, 2, 255, 256, -1, True):
            with self.assertRaises(ValueError, msg=f"octet={bad_octet!r} should fail"):
                frc_net.derive_frc_static_network(5687, octet=bad_octet)  # type: ignore[arg-type]

    def test_fail_closed_ipv4_mask_hostname_interface_rollback_subnet_host(self):
        self.assertEqual(frc_net.validate_ipv4("10.56.87.11"), "10.56.87.11")
        for bad_ip in ("", "999.1.1.1", "10.56.87", "fe80::1", "10.56.87.11/24"):
            with self.assertRaises(ValueError):
                frc_net.validate_ipv4(bad_ip)

        self.assertEqual(frc_net.validate_netmask("255.255.255.0"), "255.255.255.0")
        self.assertEqual(frc_net.validate_netmask("255.0.0.0"), "255.0.0.0")
        for bad_mask in ("0.0.0.0", "255.255.255.255", "255.0.255.0", "bad"):
            with self.assertRaises(ValueError):
                frc_net.validate_netmask(bad_mask)

        self.assertEqual(frc_net.validate_hostname("vision-mini-1"), "vision-mini-1")
        self.assertEqual(frc_net.validate_hostname("a"), "a")
        for bad_hn in ("", "-lead", "trail-", "bad.dot", "has space", "bad_under", "a" * 64):
            with self.assertRaises(ValueError):
                frc_net.validate_hostname(bad_hn)

        self.assertEqual(frc_net.validate_interface_name("USB 10/100/1000 LAN"), "USB 10/100/1000 LAN")
        for bad_if in ("", "   ", "-setmanual", "eth\n0"):
            with self.assertRaises(ValueError):
                frc_net.validate_interface_name(bad_if)

        self.assertEqual(frc_net.validate_rollback_timeout_s(45), 45)
        for bad_rb in (0, 9, 301, -10, True):
            with self.assertRaises(ValueError):
                frc_net.validate_rollback_timeout_s(bad_rb)  # type: ignore[arg-type]

        self.assertEqual(frc_net.validate_subnet_prefix("10.56.87"), "10.56.87")
        self.assertEqual(frc_net.validate_subnet_prefix("10.56.87.0/24"), "10.56.87")
        for bad_sub in ("", "10.56", "10.56.256", "10.56.87.1", "a.b.c"):
            with self.assertRaises(ValueError):
                frc_net.validate_subnet_prefix(bad_sub)

        self.assertEqual(frc_net.validate_ssh_host("outliers@10.56.87.11"), "outliers@10.56.87.11")
        for bad_host in ("", "-oProxyCommand=id", "bad host", "host\nname"):
            with self.assertRaises(ValueError):
                frc_net.validate_ssh_host(bad_host)


SAMPLE_SERVICE_ORDER = """\
An asterisk (*) denotes that a network service is disabled.
(1) Ethernet
(Hardware Port: Ethernet, Device: en0)

(2) Wi-Fi
(Hardware Port: Wi-Fi, Device: en1)

(*) USB 10/100/1000 LAN
(Hardware Port: USB 10/100/1000 LAN, Device: en5)

(3) Thunderbolt Bridge
(Hardware Port: Thunderbolt Bridge, Device: bridge0)

(4) Tailscale
"""


class MacOsParsersAndServiceDetectionTest(unittest.TestCase):
    def test_parse_network_service_order(self):
        svcs = frc_net.parse_network_service_order(SAMPLE_SERVICE_ORDER)
        self.assertEqual(len(svcs), 5)
        self.assertEqual(
            svcs[0],
            {"service": "Ethernet", "enabled": True, "hardware_port": "Ethernet", "device": "en0"},
        )
        self.assertEqual(svcs[2]["service"], "USB 10/100/1000 LAN")
        self.assertFalse(svcs[2]["enabled"])
        self.assertEqual(svcs[4], {"service": "Tailscale", "enabled": True, "hardware_port": "", "device": ""})

    def test_detect_primary_ethernet_service_rules(self):
        svcs = frc_net.parse_network_service_order(SAMPLE_SERVICE_ORDER)
        # Only one enabled wired Ethernet ('Ethernet', since USB LAN is disabled '*').
        eth = frc_net.detect_primary_ethernet_service(svcs)
        self.assertEqual(eth["service"], "Ethernet")
        self.assertEqual(eth["device"], "en0")

        # Refuses Wi-Fi and Thunderbolt Bridge even when explicitly requested.
        with self.assertRaises(ValueError):
            frc_net.detect_primary_ethernet_service(svcs, requested="Wi-Fi")
        with self.assertRaises(ValueError):
            frc_net.detect_primary_ethernet_service(svcs, requested="Thunderbolt Bridge")

        # Ambiguous when two wired Ethernet services are enabled; explicit --interface succeeds.
        svcs_multi = [
            {"service": "Ethernet", "enabled": True, "hardware_port": "Ethernet", "device": "en0"},
            {"service": "USB 10/100/1000 LAN", "enabled": True, "hardware_port": "USB 10/100/1000 LAN", "device": "en5"},
            {"service": "Wi-Fi", "enabled": True, "hardware_port": "Wi-Fi", "device": "en1"},
        ]
        with self.assertRaises(ValueError):
            frc_net.detect_primary_ethernet_service(svcs_multi)
        chosen = frc_net.detect_primary_ethernet_service(svcs_multi, requested="USB 10/100/1000 LAN")
        self.assertEqual(chosen["device"], "en5")

        # Missing wired Ethernet fails closed.
        with self.assertRaises(ValueError):
            frc_net.detect_primary_ethernet_service([svcs_multi[2]])

    def test_parse_network_service_info_and_dns_and_ifconfig(self):
        manual_txt = (
            "Manual Configuration\n"
            "IP address: 10.56.87.11\n"
            "Subnet mask: 255.255.255.0\n"
            "Router: 10.56.87.1\n"
            "Ethernet Address: 00:e0:4c:69:11:3b\n"
        )
        self.assertEqual(
            frc_net.parse_network_service_info(manual_txt),
            {
                "mode": "manual",
                "ip": "10.56.87.11",
                "mask": "255.255.255.0",
                "router": "10.56.87.1",
                "mac": "00:e0:4c:69:11:3b",
            },
        )
        dhcp_txt = (
            "DHCP Configuration\n"
            "IP address: 10.0.0.253\n"
            "Subnet mask: 255.255.255.0\n"
            "Router: none\n"
            "Ethernet ID: aa:bb:cc:dd:ee:ff\n"
        )
        self.assertEqual(frc_net.parse_network_service_info(dhcp_txt)["mode"], "dhcp")
        self.assertEqual(frc_net.parse_network_service_info(dhcp_txt)["router"], "")
        self.assertEqual(frc_net.parse_network_service_info(dhcp_txt)["mac"], "aa:bb:cc:dd:ee:ff")

        self.assertEqual(
            frc_net.parse_dns_servers("There aren't any DNS Servers set on Ethernet.\n"),
            [],
        )
        self.assertEqual(frc_net.parse_dns_servers("1.1.1.1\n8.8.8.8\n"), ["1.1.1.1", "8.8.8.8"])

        ifconfig_txt = (
            "en9: flags=8863<UP,BROADCAST,SMART,RUNNING> mtu 1500\n"
            "\tinet 10.56.87.202 netmask 0xffffff00 broadcast 10.56.87.255\n"
            "\tmedia: autoselect (1000baseT <full-duplex>)\n"
            "\tstatus: active\n"
        )
        self.assertEqual(
            frc_net.parse_ifconfig_link(ifconfig_txt),
            {
                "status": "active",
                "media": "autoselect (1000baseT <full-duplex>)",
                "inet": "10.56.87.202",
                "netmask": "255.255.255.0",
            },
        )

        self.assertEqual(frc_net.parse_bluetooth_profiler("Bluetooth Controller:\n  State: Off\n"), "Off")
        self.assertEqual(frc_net.parse_bluetooth_profiler("Bluetooth Controller:\n  State: On\n"), "On")
        self.assertEqual(frc_net.parse_bluetooth_profiler("no state here\n"), "Unknown")

    def test_parse_arp_table(self):
        arp_txt = (
            "? (10.56.87.1) at aa:bb:cc:11:22:33 on en0 ifscope [ethernet]\n"
            "roborio-5687-frc.local (10.56.87.2) at 00:80:2f:22:33:44 on en0 ifscope [ethernet]\n"
            "? (10.56.87.50) at (incomplete) on en0 ifscope [ethernet]\n"
            "? (10.56.87.255) at ff:ff:ff:ff:ff:ff on en0 ifscope [ethernet]\n"
            "? (192.168.0.1) at 11:22:33:44:55:66 on en1 ifscope [ethernet]\n"
        )
        parsed = frc_net.parse_arp_table(arp_txt, subnet_prefix="10.56.87")
        self.assertEqual(set(parsed.keys()), {"10.56.87.1", "10.56.87.2"})
        self.assertEqual(parsed["10.56.87.1"]["hostname"], "")
        self.assertEqual(parsed["10.56.87.2"]["hostname"], "roborio-5687-frc.local")
        self.assertEqual(parsed["10.56.87.2"]["mac"], "00:80:2f:22:33:44")


class DryRunAndSafetyGuardsTest(unittest.TestCase):
    def test_local_static_dry_run_never_mutates(self):
        calls = []

        def fake_run(argv, **_kwargs):
            calls.append(list(argv))
            if argv[:2] == ["networksetup", "-listnetworkserviceorder"]:
                return _cp(SAMPLE_SERVICE_ORDER)
            raise AssertionError(f"unexpected mutating call: {argv}")

        out = io.StringIO()
        with mock.patch.object(frc_net, "run_cmd", side_effect=fake_run), \
             mock.patch.dict(os.environ, {"FRC_NET_ALLOW_NON_MACOS": "1"}), \
             contextlib.redirect_stdout(out):
            rc = frc_net.main(["static", "--local", "--team", "5687", "--hostname", "vision-mini", "--dry-run"])

        self.assertEqual(rc, 0)
        self.assertEqual(len(calls), 1)
        txt = out.getvalue()
        self.assertIn("networksetup -setmanual Ethernet 10.56.87.11 255.255.255.0 10.56.87.1", txt)
        self.assertIn("scutil --set LocalHostName vision-mini", txt)
        self.assertIn("scutil --set HostName vision-mini", txt)
        self.assertIn("scutil --set ComputerName vision-mini", txt)

    def test_mutating_commands_require_host_or_local(self):
        for argv in (
            ["static", "--team", "5687", "--dry-run"],
            ["dhcp", "--dry-run"],
            ["radios", "--off", "--dry-run"],
            ["hostname", "vision-mini", "--dry-run"],
            ["static", "outliers@10.0.0.253", "--local", "--team", "5687", "--dry-run"],
            ["status", "outliers@10.0.0.253", "--local"],
        ):
            err = io.StringIO()
            with contextlib.redirect_stderr(err):
                rc = frc_net.main(argv)
            self.assertEqual(rc, 1, f"expected failure for {argv}")

    def test_wifi_ssh_guard_refuses_unless_forced(self):
        def fake_run(argv, **_kwargs):
            if argv[:2] == ["networksetup", "-listnetworkserviceorder"]:
                return _cp(SAMPLE_SERVICE_ORDER)
            if argv[:2] == ["ipconfig", "getifaddr"]:
                return _cp("192.168.1.50\n")
            return _cp()

        with mock.patch.object(frc_net, "run_cmd", side_effect=fake_run), \
             mock.patch.dict(os.environ, {"FRC_NET_ALLOW_NON_MACOS": "1", "SSH_CONNECTION": "192.168.1.10 51234 192.168.1.50 22"}):
            with self.assertRaises(RuntimeError) as cm:
                frc_net._apply_local_radios(wifi_action="off", bt_off=False, force=False, dry_run=True)
            self.assertIn("active SSH session arrived over Wi-Fi", str(cm.exception))

            forced = frc_net._apply_local_radios(wifi_action="off", bt_off=False, force=True, dry_run=True)
            self.assertEqual(forced["commands"], [["networksetup", "-setairportpower", "en1", "off"]])

    def test_remote_static_dry_run_uses_readonly_probe_only(self):
        fake_status = {
            "ok": True,
            "services": frc_net.parse_network_service_order(SAMPLE_SERVICE_ORDER),
            "hostnames": {"bonjour": "vision-mini.local"},
        }
        out = io.StringIO()
        with mock.patch.object(frc_net, "_resolve_ssh_alias_info", return_value={"user": "outliers", "hostname": "10.0.0.253", "host_key_alias": "10.0.0.253", "port": None}), \
             mock.patch.object(frc_net, "run_remote_readonly_json", return_value=fake_status) as ro_mock, \
             mock.patch.object(frc_net, "run_remote_sudo_json") as sudo_mock, \
             contextlib.redirect_stdout(out):
            rc = frc_net.main(["static", "outliers@10.0.0.253", "--team", "5687", "--octet", "12", "--dry-run"])

        self.assertEqual(rc, 0)
        ro_mock.assert_called_once()
        sudo_mock.assert_not_called()
        self.assertIn("10.56.87.12/255.255.255.0 gw 10.56.87.1", out.getvalue())
        self.assertIn("45s auto-rollback", out.getvalue())


class RollbackTransactionTest(unittest.TestCase):
    def _write_test_tx_spec(self, td: str, tx_id: str, tx_token: str, rollback_s: float) -> None:
        spec = {
            "tx_id": tx_id,
            "tx_token": tx_token,
            "rollback_s": rollback_s,
            "apply_delay_s": 0.0,
            "commands": [
                ["networksetup", "-setmanual", "Ethernet", "10.56.87.11", "255.255.255.0", "10.56.87.1"],
                ["scutil", "--set", "LocalHostName", "vision-mini"],
            ],
            "snapshot": {
                "service": "Ethernet",
                "info": {"mode": "manual", "ip": "10.0.0.253", "mask": "255.255.255.0", "router": "10.0.0.1"},
                "dns": ["1.1.1.1"],
                "hostnames": {"LocalHostName": "old-mini", "HostName": "old-mini", "ComputerName": "Old Mini"},
            },
        }
        with mock.patch.dict(os.environ, {"FRC_NET_TX_DIR": td}):
            paths = frc_net._tx_paths(tx_id)
            frc_net._write_private_json(paths["spec"], spec)

    def test_tx_worker_commits_on_valid_token_without_revert(self):
        tx_id = "0123456789abcdef"
        tx_token = "secret-commit-token-1234"
        executed = []

        def fake_run(argv, **_kwargs):
            executed.append(list(argv))
            return _cp()

        with tempfile.TemporaryDirectory() as td:
            self._write_test_tx_spec(td, tx_id, tx_token, rollback_s=2.0)

            def writer():
                time.sleep(0.08)
                with mock.patch.dict(os.environ, {"FRC_NET_TX_DIR": td}):
                    frc_net.write_tx_commit_token(tx_id, tx_token)

            t = threading.Thread(target=writer)
            t.start()
            with mock.patch.dict(os.environ, {"FRC_NET_TX_DIR": td}), \
                 mock.patch.object(frc_net, "run_cmd", side_effect=fake_run):
                rc = frc_net.run_internal_tx_worker(tx_id)
            t.join()

            self.assertEqual(rc, 0)
            self.assertEqual(
                executed,
                [
                    ["networksetup", "-setmanual", "Ethernet", "10.56.87.11", "255.255.255.0", "10.56.87.1"],
                    ["scutil", "--set", "LocalHostName", "vision-mini"],
                ],
            )
            # Transaction files must be cleaned up.
            with mock.patch.dict(os.environ, {"FRC_NET_TX_DIR": td}):
                for p in frc_net._tx_paths(tx_id).values():
                    self.assertFalse(os.path.exists(p))

    def test_tx_worker_reverts_on_timeout_and_rejects_wrong_token(self):
        tx_id = "fedcba9876543210"
        tx_token = "expected-secret-token"
        executed = []

        def fake_run(argv, **_kwargs):
            executed.append(list(argv))
            return _cp()

        with tempfile.TemporaryDirectory() as td:
            self._write_test_tx_spec(td, tx_id, tx_token, rollback_s=0.12)
            with mock.patch.dict(os.environ, {"FRC_NET_TX_DIR": td}):
                # Write a wrong token — worker must ignore it and auto-revert.
                frc_net.write_tx_commit_token(tx_id, "wrong-token")
                with mock.patch.object(frc_net, "run_cmd", side_effect=fake_run):
                    rc = frc_net.run_internal_tx_worker(tx_id)

            self.assertEqual(rc, 0)
            self.assertIn(
                ["networksetup", "-setmanual", "Ethernet", "10.0.0.253", "255.255.255.0", "10.0.0.1"],
                executed,
            )
            self.assertIn(["networksetup", "-setdnsservers", "Ethernet", "1.1.1.1"], executed)
            self.assertIn(["scutil", "--set", "LocalHostName", "old-mini"], executed)
            self.assertIn(["scutil", "--set", "HostName", "old-mini"], executed)
            self.assertIn(["scutil", "--set", "ComputerName", "Old Mini"], executed)

    def test_tx_worker_reverts_immediately_on_apply_failure(self):
        tx_id = "abcdef0123456789"
        executed = []

        def fake_run(argv, **_kwargs):
            executed.append(list(argv))
            if argv[:2] == ["scutil", "--set"] and argv[3] == "vision-mini":
                return _cp(stderr="permission error", returncode=1)
            return _cp()

        with tempfile.TemporaryDirectory() as td:
            self._write_test_tx_spec(td, tx_id, "tok", rollback_s=5.0)
            with mock.patch.dict(os.environ, {"FRC_NET_TX_DIR": td}), \
                 mock.patch.object(frc_net, "run_cmd", side_effect=fake_run):
                rc = frc_net.run_internal_tx_worker(tx_id)

            self.assertEqual(rc, 1)
            self.assertIn(
                ["networksetup", "-setmanual", "Ethernet", "10.0.0.253", "255.255.255.0", "10.0.0.1"],
                executed,
            )

    def test_remote_static_rollback_commit_and_revert_flows(self):
        fake_status = {
            "ok": True,
            "services": frc_net.parse_network_service_order(SAMPLE_SERVICE_ORDER),
            "hostnames": {"bonjour": "vision-mini.local"},
        }
        ssh_info = {"user": "outliers", "hostname": "10.0.0.253", "host_key_alias": "10.0.0.253", "port": 2222}

        # 1) Confirm succeeds -> commits on new IP with preserved HostKeyAlias & port.
        out = io.StringIO()
        with mock.patch.object(frc_net, "_resolve_ssh_alias_info", return_value=ssh_info), \
             mock.patch.object(frc_net, "run_remote_readonly_json", return_value=fake_status), \
             mock.patch.object(frc_net, "run_remote_sudo_json", return_value={"ok": True, "tx_id": "tx1"}) as sudo_mock, \
             mock.patch.object(frc_net, "confirm_remote_transaction", return_value=(True, "10.56.87.11")) as conf_mock, \
             contextlib.redirect_stdout(out):
            rc = frc_net.main(["static", "outliers@10.0.0.253", "--team", "5687", "--rollback-s", "30", "--yes"])

        self.assertEqual(rc, 0)
        self.assertTrue(sudo_mock.call_args[1]["keep_staged_script"])
        self.assertEqual(conf_mock.call_args[0][0], "outliers@10.56.87.11")
        self.assertEqual(conf_mock.call_args[1]["host_key_alias"], "10.0.0.253")
        self.assertEqual(conf_mock.call_args[1]["port"], 2222)
        self.assertEqual(conf_mock.call_args[1]["verify_ip"], "10.56.87.11")
        self.assertIn("confirmed static IP 10.56.87.11/255.255.255.0", out.getvalue())

        # 2) Confirm fails -> returns 1 and reports auto-revert clearly.
        out_fail = io.StringIO()
        err = io.StringIO()
        with mock.patch.object(frc_net, "_resolve_ssh_alias_info", return_value=ssh_info), \
             mock.patch.object(frc_net, "run_remote_readonly_json", return_value=fake_status), \
             mock.patch.object(frc_net, "run_remote_sudo_json", return_value={"ok": True, "tx_id": "tx2"}), \
             mock.patch.object(frc_net, "confirm_remote_transaction", return_value=(False, "connection refused")), \
             contextlib.redirect_stdout(out_fail), \
             contextlib.redirect_stderr(err):
            rc = frc_net.main(["static", "outliers@10.0.0.253", "--team", "5687", "--rollback-s", "30", "--yes"])

        self.assertEqual(rc, 1)
        self.assertIn("automatically revert", err.getvalue())
        self.assertIn("<= 30s", err.getvalue())

    def test_confirm_remote_transaction_retries_and_verifies_ip(self):
        attempts = [0]

        def fake_ro(_target, rem_args, **_kwargs):
            attempts[0] += 1
            self.assertIn("--internal-confirm-tx", rem_args)
            if attempts[0] == 1:
                raise RuntimeError("transient connection refused")
            return {"ok": True, "confirmed": True, "actual_ip": "10.56.87.11"}

        with mock.patch.object(frc_net, "run_remote_readonly_json", side_effect=fake_ro), \
             mock.patch.object(frc_net, "CONFIRM_POLL_INTERVAL_S", 0.01), \
             mock.patch.dict(os.environ, {"FRC_NET_TEST_APPLY_DELAY_S": "0"}):
            ok, detail = frc_net.confirm_remote_transaction(
                "outliers@10.56.87.11",
                "0123456789abcdef",
                "tok",
                rollback_s=15,
                host_key_alias="10.0.0.253",
                verify_ip="10.56.87.11",
                interface_name="Ethernet",
            )
        self.assertTrue(ok)
        self.assertEqual(detail, "10.56.87.11")
        self.assertEqual(attempts[0], 2)

    def test_run_remote_sudo_json_passwordless_and_non_tty_guard(self):
        captured = []

        def fake_run(argv, **_kwargs):
            captured.append(list(argv))
            return _cp('{"ok": true, "mode": "dhcp"}\n')

        with mock.patch.object(frc_net, "_remote_sudo_needs_tty", return_value=False), \
             mock.patch.object(frc_net, "_stage_script_on_remote", return_value=("/tmp/frc_net_tx_1.py", "")), \
             mock.patch.object(frc_net, "run_cmd", side_effect=fake_run):
            res = frc_net.run_remote_sudo_json(
                "outliers@10.0.0.253",
                ["--local", "dhcp", "--interface", "USB 10/100/1000 LAN", "--yes"],
                tx_id="0123456789abcdef",
            )
        self.assertTrue(res["ok"])
        self.assertIn("--internal-cleanup-self", captured[0][-1])
        self.assertIn("'USB 10/100/1000 LAN'", captured[0][-1])

        # Password-required sudo fails closed when stdin is not a TTY.
        fake_stdin = mock.MagicMock()
        fake_stdin.isatty.return_value = False
        with mock.patch.object(frc_net, "_remote_sudo_needs_tty", return_value=True), \
             mock.patch.object(sys, "stdin", fake_stdin):
            with self.assertRaises(RuntimeError) as cm:
                frc_net.run_remote_sudo_json("outliers@10.0.0.253", ["--local", "dhcp"])
            self.assertIn("not a TTY", str(cm.exception))

    def test_run_remote_readonly_json_handles_multiline_and_motd_banner(self):
        payload = {
            "ok": True,
            "platform": "Darwin",
            "arch": "arm64",
            "hostnames": {"bonjour": "vision-mini.local"},
            "services": [{"service": "Ethernet", "device": "en0", "enabled": True}],
        }
        pretty = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        with mock.patch.object(frc_net, "run_cmd", return_value=_cp(pretty)):
            got = frc_net.run_remote_readonly_json("outliers@10.0.0.253", ["--local", "status", "--json"])
        self.assertEqual(got, payload)

        banner_plus_pretty = "Welcome to Mac mini {maintenance}\nLast login: Fri\n" + pretty
        with mock.patch.object(frc_net, "run_cmd", return_value=_cp(banner_plus_pretty)):
            got2 = frc_net.run_remote_readonly_json("outliers@10.0.0.253", ["--local", "status", "--json"])
        self.assertEqual(got2, payload)

        with mock.patch.object(frc_net, "run_cmd", return_value=_cp('{"truncated": true')):
            with self.assertRaises(RuntimeError) as cm:
                frc_net.run_remote_readonly_json("outliers@10.0.0.253", ["--local", "status", "--json"])
            self.assertIn("invalid JSON", str(cm.exception))

    def test_remote_stage_script_writes_full_payload_without_truncation(self):
        payload = frc_net._self_source_bytes()
        self.assertGreater(len(payload), 65536, "test assumes frc_net.py exceeds 64 KiB single write size")
        with tempfile.TemporaryDirectory() as td:
            tx_id = "0123456789abcdef"
            proc = subprocess.run(
                [sys.executable, "-c", frc_net._REMOTE_STAGE_SCRIPT_PY, td, tx_id, "1"],
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr.decode("utf-8", errors="replace"))
            lines = proc.stdout.decode("utf-8").splitlines()
            self.assertEqual(len(lines), 2)
            staged_path, res_path = lines[0], lines[1]
            with open(staged_path, "rb") as f:
                written = f.read()
            self.assertEqual(written, payload)
            self.assertEqual(stat.S_IMODE(os.stat(staged_path).st_mode), 0o700)
            self.assertEqual(stat.S_IMODE(os.stat(res_path).st_mode), 0o600)

            # Verify _REMOTE_READ_RESULT_PY reads & unlinks res_path.
            with open(res_path, "w", encoding="utf-8") as f:
                f.write('{"ok": true}\n')
            rproc = subprocess.run(
                [sys.executable, "-c", frc_net._REMOTE_READ_RESULT_PY, res_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(rproc.returncode, 0, rproc.stderr)
            self.assertEqual(json.loads(rproc.stdout), {"ok": True})
            self.assertFalse(os.path.exists(res_path))

            # Verify _REMOTE_CLEANUP_PATHS_PY removes staged_path cleanly.
            cproc = subprocess.run(
                [sys.executable, "-c", frc_net._REMOTE_CLEANUP_PATHS_PY, staged_path],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                check=False,
            )
            self.assertEqual(cproc.returncode, 0, cproc.stderr)
            self.assertFalse(os.path.exists(staged_path))

            # Verify make_res='0' creates only the script and prints an empty 2nd line.
            proc0 = subprocess.run(
                [sys.executable, "-c", frc_net._REMOTE_STAGE_SCRIPT_PY, td, "fedcba9876543210", "0"],
                input=payload,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                check=False,
            )
            self.assertEqual(proc0.returncode, 0, proc0.stderr.decode("utf-8", errors="replace"))
            lines0 = proc0.stdout.decode("utf-8").splitlines()
            self.assertEqual(len(lines0), 2)
            self.assertEqual(lines0[1], "")
            self.assertTrue(os.path.isfile(lines0[0]))

    def test_run_remote_sudo_json_tty_rollback_skips_second_old_ip_ssh_and_cleans_up(self):
        fake_stdin = mock.MagicMock()
        fake_stdin.isatty.return_value = True

        # 1) TTY rollback (keep_staged_script=True): no result file, no 2nd old-IP SSH call!
        with mock.patch.object(frc_net, "_remote_sudo_needs_tty", return_value=True), \
             mock.patch.object(sys, "stdin", fake_stdin), \
             mock.patch.object(frc_net, "_stage_script_on_remote", return_value=("/tmp/frc_net_tx_a.py", "")) as stage_mock, \
             mock.patch.object(frc_net.subprocess, "run", return_value=_cp()) as tty_run_mock, \
             mock.patch.object(frc_net, "run_cmd") as ro_read_mock:
            res = frc_net.run_remote_sudo_json(
                "outliers@10.0.0.253",
                ["--local", "static", "--yes"],
                tx_id="0123456789abcdef",
                keep_staged_script=True,
            )
        self.assertEqual(res, {"ok": True, "tx_id": "0123456789abcdef"})
        self.assertFalse(stage_mock.call_args[1]["create_result_file"])
        self.assertNotIn("--internal-result-file", tty_run_mock.call_args[0][0][-1])
        ro_read_mock.assert_not_called()

        # 2) TTY failure cleans up orphaned staged script and result file.
        with mock.patch.object(frc_net, "_remote_sudo_needs_tty", return_value=True), \
             mock.patch.object(sys, "stdin", fake_stdin), \
             mock.patch.object(frc_net, "_stage_script_on_remote", return_value=("/tmp/frc_net_tx_b.py", "/tmp/frc_net_res_b.json")), \
             mock.patch.object(frc_net.subprocess, "run", return_value=_cp(returncode=1)), \
             mock.patch.object(frc_net, "_best_effort_cleanup_remote_paths") as cleanup_mock:
            with self.assertRaises(RuntimeError):
                frc_net.run_remote_sudo_json("outliers@10.0.0.253", ["--local", "radios", "--off"])
        cleanup_mock.assert_called_once_with(
            "outliers@10.0.0.253",
            ["/tmp/frc_net_tx_b.py", "/tmp/frc_net_res_b.json"],
            host_key_alias="",
        )

        # 3) Passwordless sudo failure also cleans up staged script.
        with mock.patch.object(frc_net, "_remote_sudo_needs_tty", return_value=False), \
             mock.patch.object(frc_net, "_stage_script_on_remote", return_value=("/tmp/frc_net_tx_c.py", "")), \
             mock.patch.object(frc_net, "run_cmd", return_value=_cp(stderr="sudo failed", returncode=1)), \
             mock.patch.object(frc_net, "_best_effort_cleanup_remote_paths") as cleanup_mock2:
            with self.assertRaises(RuntimeError):
                frc_net.run_remote_sudo_json("outliers@10.0.0.253", ["--local", "dhcp"])
        cleanup_mock2.assert_called_once_with(
            "outliers@10.0.0.253",
            ["/tmp/frc_net_tx_c.py"],
            host_key_alias="",
        )

    def test_remote_dhcp_confirms_via_bonjour_local(self):
        fake_status = {
            "ok": True,
            "services": frc_net.parse_network_service_order(SAMPLE_SERVICE_ORDER),
            "hostnames": {"bonjour": "vision-mini.local"},
        }
        ssh_info = {"user": "outliers", "hostname": "10.56.87.11", "host_key_alias": "10.56.87.11", "port": None}

        out = io.StringIO()
        with mock.patch.object(frc_net, "_resolve_ssh_alias_info", return_value=ssh_info), \
             mock.patch.object(frc_net, "run_remote_readonly_json", return_value=fake_status), \
             mock.patch.object(frc_net, "run_remote_sudo_json", return_value={"ok": True}), \
             mock.patch.object(frc_net, "confirm_remote_transaction", return_value=(True, "10.0.0.253")) as conf_mock, \
             contextlib.redirect_stdout(out):
            rc = frc_net.main(["dhcp", "outliers@10.56.87.11", "--yes"])

        self.assertEqual(rc, 0)
        self.assertEqual(conf_mock.call_args[0][0], "outliers@vision-mini.local")
        self.assertIn("confirmed DHCP", out.getvalue())

    def test_ssh_remote_argv_quotes_interface_with_spaces(self):
        captured = []

        def fake_run(argv, **_kwargs):
            captured.append(list(argv))
            return _cp('{"ok": true}\n')

        with mock.patch.object(frc_net, "run_cmd", side_effect=fake_run):
            res = frc_net.run_remote_readonly_json(
                "outliers@10.0.0.253",
                ["--local", "status", "--interface", "USB 10/100/1000 LAN", "--json"],
            )
        self.assertTrue(res["ok"])
        remote_cmd = captured[0][-1]
        self.assertIn("'USB 10/100/1000 LAN'", remote_cmd)
        self.assertIn("--", captured[0])


class SubnetScanTest(unittest.TestCase):
    def test_classify_frc_host(self):
        self.assertEqual(frc_net.classify_frc_host("10.56.87.1", [80]), "Robot Radio (.1)")
        self.assertEqual(frc_net.classify_frc_host("10.56.87.2", [22, 5810]), "roboRIO (.2)")
        self.assertEqual(frc_net.classify_frc_host("10.56.87.11", [22, 5805, 5900]), "Theia Vision Coprocessor")
        self.assertEqual(frc_net.classify_frc_host("10.56.87.15", [5810]), "NT4 Server / Simulator")
        self.assertEqual(frc_net.classify_frc_host("10.56.87.12", [22]), "Coprocessor / Host")
        self.assertEqual(frc_net.classify_frc_host("10.56.87.99", []), "Network Device")

    def test_scan_frc_subnet_merges_ping_arp_and_ports(self):
        alive_ips = {"10.56.87.1", "10.56.87.2", "10.56.87.11"}
        open_ports = {
            ("10.56.87.2", 22),
            ("10.56.87.2", 5810),
            ("10.56.87.11", 22),
            ("10.56.87.11", 5805),
            ("10.56.87.11", 5900),
            ("10.56.87.12", 22),
        }
        arp_text = (
            "? (10.56.87.1) at aa:bb:cc:00:00:01 on en0 ifscope [ethernet]\n"
            "roborio-5687-frc.local (10.56.87.2) at 00:80:2f:00:00:02 on en0 ifscope [ethernet]\n"
            "vision-mini.local (10.56.87.11) at 14:98:77:00:00:11 on en0 ifscope [ethernet]\n"
            "helper-pi.local (10.56.87.12) at dc:a6:32:00:00:12 on en0 ifscope [ethernet]\n"
        )

        report = frc_net.scan_frc_subnet(
            "10.56.87",
            ping_fn=lambda ip: ip in alive_ips,
            port_probe_fn=lambda ip, port: (ip, port) in open_ports,
            arp_fn=lambda: arp_text,
        )
        self.assertTrue(report["ok"])
        self.assertEqual(report["subnet"], "10.56.87.0/24")
        hosts = {h["ip"]: h for h in report["hosts"]}
        self.assertEqual(list(hosts.keys()), ["10.56.87.1", "10.56.87.2", "10.56.87.11", "10.56.87.12"])
        self.assertEqual(hosts["10.56.87.1"]["role"], "Robot Radio (.1)")
        self.assertEqual(hosts["10.56.87.2"]["role"], "roboRIO (.2)")
        self.assertEqual(hosts["10.56.87.2"]["services"], ["SSH", "NT4"])
        self.assertEqual(hosts["10.56.87.11"]["role"], "Theia Vision Coprocessor")
        self.assertEqual(hosts["10.56.87.11"]["services"], ["SSH", "Theia", "VNC"])
        self.assertEqual(hosts["10.56.87.12"]["role"], "Coprocessor / Host")
        self.assertFalse(hosts["10.56.87.12"]["ping_ok"])

        # CLI JSON dispatch for scan --team.
        out = io.StringIO()
        with mock.patch.object(frc_net, "scan_frc_subnet", return_value=report) as scan_mock, \
             contextlib.redirect_stdout(out):
            rc = frc_net.main(["scan", "--team", "5687", "--json"])
        self.assertEqual(rc, 0)
        scan_mock.assert_called_once_with("10.56.87")
        parsed_out = json.loads(out.getvalue())
        self.assertEqual(parsed_out["subnet"], "10.56.87.0/24")

    def test_hardening_ipv4_hostname_restore_ssh_identity_and_transport_errors(self):
        # 1. Non-unicast host IPv4 addresses fail closed.
        for bad_ip in ("0.0.0.0", "224.0.0.1", "255.255.255.255"):
            with self.assertRaises(ValueError):
                frc_net.validate_ipv4(bad_ip)

        # 2. _restore_snapshot clears HostName when snapshot recorded empty HostName.
        seen_cmds = []
        with mock.patch.object(frc_net, "run_cmd", side_effect=lambda argv, **_kw: (seen_cmds.append(list(argv)), _cp())[1]):
            errs = frc_net._restore_snapshot({
                "service": "Ethernet",
                "info": {"mode": "dhcp"},
                "dns": [],
                "hostnames": {"LocalHostName": "orig-mini", "HostName": "", "ComputerName": "orig-mini"},
            })
        self.assertEqual(errs, [])
        self.assertIn(["scutil", "--set", "HostName", ""], seen_cmds)

        # 3. _resolve_ssh_alias_info preserves IdentityFile & IdentitiesOnly.
        fake_ssh_g = (
            "user outliers\n"
            "hostname 10.56.87.11\n"
            "port 2222\n"
            "identityfile ~/.ssh/id_frc\n"
            "identitiesonly yes\n"
        )
        with mock.patch.object(frc_net, "run_cmd", return_value=_cp(fake_ssh_g)):
            info = frc_net._resolve_ssh_alias_info("vision-mini")
        self.assertTrue(info["identities_only"])
        self.assertEqual(info["identity_files"], [os.path.expanduser("~/.ssh/id_frc")])
        opts = frc_net._ssh_base_opts(
            port=info["port"],
            identity_files=info["identity_files"],
            identities_only=info["identities_only"],
        )
        self.assertIn("IdentitiesOnly=yes", opts)
        self.assertIn("-i", opts)
        self.assertIn(os.path.expanduser("~/.ssh/id_frc"), opts)

        # 4. SSH exit 255 in _remote_sudo_needs_tty raises RuntimeError (not TTY prompt).
        with mock.patch.object(frc_net, "run_cmd", return_value=_cp(stderr="Connection refused", returncode=255)):
            with self.assertRaises(RuntimeError) as cm:
                frc_net._remote_sudo_needs_tty("outliers@10.56.87.11")
            self.assertIn("Connection refused", str(cm.exception))

        # 5. Empty or unexpected staging stdout raises RuntimeError (no IndexError).
        with mock.patch.object(frc_net, "run_cmd", return_value=_cp(stdout="", returncode=0)):
            with self.assertRaises(RuntimeError):
                frc_net._stage_script_on_remote("outliers@10.56.87.11", "0123456789abcdef")

        # 6. _emit_internal_result refuses symlinks via O_NOFOLLOW.
        with tempfile.TemporaryDirectory() as td:
            real_target = os.path.join(td, "real.json")
            with open(real_target, "w", encoding="utf-8") as f:
                f.write("original")
            sym_res = os.path.join(td, "sym.json")
            os.symlink(real_target, sym_res)
            fake_args = mock.MagicMock(internal_result_file=sym_res)
            with self.assertRaises(RuntimeError):
                frc_net._emit_internal_result(fake_args, {"ok": True})
            with open(real_target, encoding="utf-8") as f:
                self.assertEqual(f.read(), "original")


if __name__ == "__main__":
    unittest.main()
