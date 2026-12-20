#!/usr/bin/env python3
"""Unit tests for deploy/local_dev.py and `./vision dev` / `./vision run`."""

import ast
import io
import os
import socket
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
import local_dev as ld  # noqa: E402
import vision_cli as cli  # noqa: E402


MIN_PYTHON_VERSION = (3, 14)

STDLIB_MODULES = {
    "argparse", "collections", "math", "os", "shlex", "shutil", "signal", "socket",
    "subprocess", "sys", "threading", "time", "urllib",
}
LOCAL_SIBLING_MODULES = {"model_assets"}


class LocalDevStdlibAstGateTest(unittest.TestCase):
    def test_python314_stdlib_only(self):
        self.assertGreaterEqual(
            sys.version_info,
            MIN_PYTHON_VERSION,
            f"local_dev requires Python >= {MIN_PYTHON_VERSION}, got {sys.version}",
        )
        self.assertTrue(
            STDLIB_MODULES.issubset(sys.stdlib_module_names),
            f"non-stdlib entries in allowlist: {STDLIB_MODULES - sys.stdlib_module_names}",
        )
        src_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "local_dev.py")
        with open(src_path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=src_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    self.assertIn(alias.name.split(".", 1)[0], STDLIB_MODULES | LOCAL_SIBLING_MODULES)
            elif isinstance(node, ast.ImportFrom) and node.module:
                self.assertIn(node.module.split(".", 1)[0], STDLIB_MODULES | LOCAL_SIBLING_MODULES)


class ArgumentSplittingAndValidationTest(unittest.TestCase):
    def _parse(self, argv):
        cli_argv, extra = ld.split_passthrough_argv(argv)
        args = cli.build_parser().parse_args(cli_argv)
        return args, extra

    def test_split_passthrough(self):
        self.assertEqual(ld.split_passthrough_argv(["dev", "--live"]), (["dev", "--live"], []))
        self.assertEqual(
            ld.split_passthrough_argv(["dev", "--live", "--", "--width", "1280", "--fps", "120"]),
            (["dev", "--live"], ["--width", "1280", "--fps", "120"]),
        )
        self.assertEqual(
            ld.split_passthrough_argv(["run", "--", "--a", "--", "--b"]),
            (["run"], ["--a", "--", "--b"]),
        )

    def test_non_local_verb_rejects_passthrough(self):
        err = io.StringIO()
        with redirect_stderr(err):
            rc = cli.main(["status", "outliers", "--dry-run", "--", "--extra"])
        self.assertEqual(rc, 2)
        self.assertIn("only supported for `dev` and `run`", err.getvalue())

    def test_validation_rejects_conflicting_flags(self):
        bad_cases = [
            (["dev", "--mock-nt", "--nt-team", "5687"], True),
            (["dev", "--no-nt", "--nt-host", "10.56.87.2"], True),
            (["dev", "--nt-team", "5687", "--nt-host", "10.56.87.2"], True),
            (["dev", "--port", "5173", "--ui-port", "5173"], True),
            (["dev", "--port", "5810", "--mock-nt", "--nt-port", "5810"], True),
            (["dev", "--ui-port", "5810", "--mock-nt", "--nt-port", "5810"], True),
            (["dev", "--live", "--demo-cameras", "2"], True),
            (["dev", "--demo-cameras", "5"], True),
            (["dev", "--replay-loop"], True),
            (["dev", "--replay-fps", "30"], True),
            (["dev", "--replay-publish-nt"], True),
            (["run", "--skip-web", "--rebuild-web"], False),
            (["run", "--replay", "/tmp", "--replay-publish-nt", "--no-nt", "--dry-run"], False),
            (["run", "--port", "0"], False),
            (["run", "--nt-team", "25600"], False),
            (["run", "--nt-team", "100000"], False),
        ]
        for argv, is_dev in bad_cases:
            args, _ = self._parse(argv)
            with self.assertRaises(ValueError, msg=f"expected ValueError for {argv}"):
                ld.validate_local_args(args, is_dev=is_dev)

    def test_command_builders(self):
        with tempfile.TemporaryDirectory() as td:
            layout_path = os.path.join(td, ld.DEFAULT_LAYOUT_REL)
            os.makedirs(os.path.dirname(layout_path), exist_ok=True)
            with open(layout_path, "w", encoding="utf-8") as f:
                f.write("{}")

            # dev default: fastbuild, --demo, --no-nt
            args, extra = self._parse(["dev", "--demo-cameras", "2", "--", "--fps", "60"])
            ld.validate_local_args(args, is_dev=True)
            self.assertEqual(
                ld.build_bazel_command("bazel", opt=ld._use_opt(args, True), mock_nt=args.mock_nt),
                ["bazel", "build", ld.VISION_SERVER_TARGET],
            )
            srv_cmd = ld.build_vision_server_command("/bin/vision_server", td, args, extra)
            self.assertIn("--demo", srv_cmd)
            self.assertIn("--demo-cameras", srv_cmd)
            self.assertIn("--no-nt", srv_cmd)
            self.assertEqual(srv_cmd[-2:], ["--fps", "60"])

            # run default: -c opt, --live auto-layout, --mock-nt
            args2, extra2 = self._parse(["run", "--live", "--mock-nt", "--nt-port", "5819"])
            ld.validate_local_args(args2, is_dev=False)
            self.assertEqual(
                ld.build_bazel_command("bazel", opt=ld._use_opt(args2, False), mock_nt=args2.mock_nt),
                ["bazel", "build", "-c", "opt", ld.VISION_SERVER_TARGET, ld.NT4_MOCK_TARGET],
            )
            srv_cmd2 = ld.build_vision_server_command("/bin/vision_server", td, args2, extra2)
            self.assertIn("--live", srv_cmd2)
            self.assertIn(layout_path, srv_cmd2)
            self.assertIn("--nt-host", srv_cmd2)
            self.assertIn("127.0.0.1", srv_cmd2)
            self.assertIn("5819", srv_cmd2)
            self.assertNotIn("--no-nt", srv_cmd2)

            mock_cmd = ld.build_mock_nt_command("/bin/nt4_mock_robot", args2)
            self.assertEqual(
                mock_cmd,
                [
                    "/bin/nt4_mock_robot",
                    "--port", "5819",
                    "--clock-offset-us", "75000",
                    "--gyro-yaw-deg", "0",
                ],
            )

    def test_sim_mode_defaults_and_overrides(self):
        self.assertEqual(ld.DEFAULT_SIM_NT_HOST, "127.0.0.1")
        self.assertEqual(ld.DEFAULT_SIM_POSE_TOPIC, "/vision/sim/robot_pose")

        with tempfile.TemporaryDirectory() as td:
            layout_path = os.path.join(td, ld.DEFAULT_LAYOUT_REL)
            os.makedirs(os.path.dirname(layout_path), exist_ok=True)
            with open(layout_path, "w", encoding="utf-8") as f:
                f.write("{}")

            # 1. Default `run --sim` and `dev --sim`: --sim, auto-layout, NT4 127.0.0.1:5810, never --no-nt.
            for verb, is_dev in (("run", False), ("dev", True)):
                args, extra = self._parse([verb, "--sim"])
                ld.validate_local_args(args, is_dev=is_dev)
                self.assertEqual(ld._effective_mode(args), "sim")
                self.assertEqual(
                    ld.build_bazel_command("bazel", opt=ld._use_opt(args, is_dev), mock_nt=args.mock_nt),
                    ["bazel", "build", "-c", "opt", ld.VISION_SERVER_TARGET]
                    if not is_dev
                    else ["bazel", "build", ld.VISION_SERVER_TARGET],
                )
                cmd = ld.build_vision_server_command("/bin/vision_server", td, args, extra)
                self.assertIn("--sim", cmd)
                self.assertNotIn("--demo", cmd)
                self.assertNotIn("--no-nt", cmd)
                self.assertNotIn("--sim-pose-topic", cmd)
                self.assertEqual(cmd[cmd.index("--layout") + 1], layout_path)
                self.assertEqual(cmd[cmd.index("--nt-host") + 1], "127.0.0.1")
                self.assertEqual(cmd[cmd.index("--nt-port") + 1], "5810")

            # 2. --sim with --sim-cameras, --sim-pose-topic, explicit --nt-host/--nt-port, and extra passthrough.
            args_host, extra_host = self._parse([
                "run", "--sim", "--sim-cameras", "2",
                "--sim-pose-topic", "/SmartDashboard/RobotPose",
                "--nt-host", "192.168.1.50", "--nt-port", "5819",
                "--layout", "/custom/field.json",
                "--", "--width", "1280",
            ])
            ld.validate_local_args(args_host, is_dev=False)
            cmd_host = ld.build_vision_server_command("/bin/vision_server", td, args_host, extra_host)
            self.assertIn("--sim", cmd_host)
            self.assertEqual(cmd_host[cmd_host.index("--demo-cameras") + 1], "2")
            self.assertEqual(cmd_host[cmd_host.index("--sim-pose-topic") + 1], "/SmartDashboard/RobotPose")
            self.assertEqual(cmd_host[cmd_host.index("--nt-host") + 1], "192.168.1.50")
            self.assertEqual(cmd_host[cmd_host.index("--nt-port") + 1], "5819")
            self.assertEqual(cmd_host[cmd_host.index("--layout") + 1], "/custom/field.json")
            self.assertNotIn("--no-nt", cmd_host)
            self.assertEqual(cmd_host[-2:], ["--width", "1280"])

            # 3. --sim accepts --demo-cameras alias and --nt-team override.
            args_team, extra_team = self._parse([
                "dev", "--sim", "--demo-cameras", "4", "--nt-team", "5687", "--nt-port", "5815",
            ])
            ld.validate_local_args(args_team, is_dev=True)
            cmd_team = ld.build_vision_server_command("/bin/vision_server", td, args_team, extra_team)
            self.assertIn("--sim", cmd_team)
            self.assertEqual(cmd_team[cmd_team.index("--demo-cameras") + 1], "4")
            self.assertEqual(cmd_team[cmd_team.index("--nt-team") + 1], "5687")
            self.assertEqual(cmd_team[cmd_team.index("--nt-port") + 1], "5815")
            self.assertNotIn("--nt-host", cmd_team)
            self.assertNotIn("--no-nt", cmd_team)

            # 4. --demo also forwards explicit --sim-pose-topic.
            args_demo, extra_demo = self._parse([
                "dev", "--demo", "--sim-pose-topic", "/AdvantageKit/RealOutputs/RobotPose",
            ])
            ld.validate_local_args(args_demo, is_dev=True)
            cmd_demo = ld.build_vision_server_command("/bin/vision_server", td, args_demo, extra_demo)
            self.assertIn("--demo", cmd_demo)
            self.assertNotIn("--use-imu", cmd_demo)
            self.assertNotIn("--no-imu", cmd_demo)
            self.assertEqual(
                cmd_demo[cmd_demo.index("--sim-pose-topic") + 1],
                "/AdvantageKit/RealOutputs/RobotPose",
            )

            # 5. --use-imu and --no-imu forward cleanly to vision_server.
            args_imu, extra_imu = self._parse(["run", "--sim", "--use-imu"])
            ld.validate_local_args(args_imu, is_dev=False)
            cmd_imu = ld.build_vision_server_command("/bin/vision_server", td, args_imu, extra_imu)
            self.assertIn("--use-imu", cmd_imu)
            self.assertNotIn("--no-imu", cmd_imu)

            args_no_imu, extra_no_imu = self._parse(["run", "--sim", "--no-imu"])
            ld.validate_local_args(args_no_imu, is_dev=False)
            cmd_no_imu = ld.build_vision_server_command("/bin/vision_server", td, args_no_imu, extra_no_imu)
            self.assertIn("--no-imu", cmd_no_imu)
            self.assertNotIn("--use-imu", cmd_no_imu)

    def test_sim_mode_fail_closed_rejections(self):
        args_no_nt, _ = self._parse(["run", "--sim", "--no-nt"])
        with self.assertRaises(ValueError) as ctx_no_nt:
            ld.validate_local_args(args_no_nt, is_dev=False)
        self.assertIn("--sim requires NetworkTables 4", str(ctx_no_nt.exception))
        self.assertIn("--no-nt", str(ctx_no_nt.exception))

        args_mock_nt, _ = self._parse(["dev", "--sim", "--mock-nt"])
        with self.assertRaises(ValueError) as ctx_mock_nt:
            ld.validate_local_args(args_mock_nt, is_dev=True)
        self.assertIn("--demo --mock-nt", str(ctx_mock_nt.exception))

        bad_cases = [
            (["run", "--sim", "--sim-cameras", "2", "--demo-cameras", "2"], False),
            (["dev", "--sim", "--sim-cameras", "0"], True),
            (["dev", "--sim", "--sim-cameras", "5"], True),
            (["dev", "--demo", "--sim-cameras", "2"], True),
            (["dev", "--live", "--sim-cameras", "2"], True),
            (["run", "--camera", "/dev/video0", "--sim-cameras", "2"], False),
            (["run", "--replay", "/tmp", "--dry-run", "--sim-cameras", "2"], False),
            (["run", "--sim", "--sim-pose-topic", ""], False),
            (["run", "--sim", "--sim-pose-topic", "   \t "], False),
            (["run", "--sim", "--sim-pose-topic", "/vision/sim/robot_pose\n"], False),
            (["dev", "--live", "--sim-pose-topic", "/SmartDashboard/Pose"], True),
            (["run", "--camera", "/dev/video0", "--sim-pose-topic", "/SmartDashboard/Pose"], False),
            (["run", "--replay", "/tmp", "--dry-run", "--sim-pose-topic", "/SmartDashboard/Pose"], False),
            (["run", "--sim", "--nt-host", "127.0.0.1", "--nt-team", "5687"], False),
            (["run", "--sim", "--port", "5810", "--nt-port", "5810"], False),
            (["dev", "--sim", "--ui-port", "5810", "--nt-port", "5810"], True),
            (["run", "--sim", "--use-imu", "--no-imu"], False),
            (["dev", "--demo", "--use-imu", "--no-nt"], True),
        ]
        for argv, is_dev in bad_cases:
            args, _ = self._parse(argv)
            with self.assertRaises(ValueError, msg=f"expected ValueError for {argv}"):
                ld.validate_local_args(args, is_dev=is_dev)

        # Remote --nt-host on same port number as local --port is permitted.
        args_remote_port, _ = self._parse(["run", "--sim", "--nt-host", "10.56.87.2", "--port", "5810", "--nt-port", "5810"])
        ld.validate_local_args(args_remote_port, is_dev=False)

        # Mutually exclusive mode flags with --sim rejected by argparse.
        for bad_mutex in (
            ["run", "--sim", "--demo"],
            ["run", "--sim", "--live"],
            ["dev", "--sim", "--camera", "cam0"],
            ["dev", "--sim", "--replay", "/tmp"],
        ):
            err = io.StringIO()
            with redirect_stderr(err), self.assertRaises(SystemExit) as cm:
                self._parse(bad_mutex)
            self.assertEqual(cm.exception.code, 2, f"expected argparse exit 2 for {bad_mutex}")


class WebStalenessAndPreflightTest(unittest.TestCase):
    def test_is_web_dist_stale(self):
        with tempfile.TemporaryDirectory() as td:
            web_dir = os.path.join(td, "web")
            src_dir = os.path.join(web_dir, "src")
            dist_dir = os.path.join(web_dir, "dist")
            os.makedirs(src_dir)
            src_file = os.path.join(src_dir, "App.tsx")
            with open(src_file, "w", encoding="utf-8") as f:
                f.write("export {};\n")

            # Missing dist -> stale
            self.assertTrue(ld.is_web_dist_stale(td))

            # Build dist newer than src -> fresh
            os.makedirs(dist_dir)
            dist_file = os.path.join(dist_dir, "index.html")
            with open(dist_file, "w", encoding="utf-8") as f:
                f.write("<html></html>\n")
            os.utime(src_file, (1000, 1000))
            os.utime(dist_file, (2000, 2000))
            self.assertFalse(ld.is_web_dist_stale(td))

            # Touch src newer than dist -> stale
            os.utime(src_file, (3000, 3000))
            self.assertTrue(ld.is_web_dist_stale(td))

    def test_check_submodule_status_modes(self):
        with tempfile.TemporaryDirectory() as td:
            os.makedirs(os.path.join(td, ".git"))

            def fake_run(stdout_text):
                return mock.Mock(returncode=0, stdout=stdout_text)

            with mock.patch.object(ld.shutil, "which", return_value="/usr/bin/git"):
                with mock.patch.object(ld.subprocess, "run", return_value=fake_run("-81d036c third_party/gpu-apriltags\n")):
                    with self.assertRaises(RuntimeError):
                        ld.check_submodule_status(td)

                err = io.StringIO()
                with mock.patch.object(ld.subprocess, "run", return_value=fake_run("+81d036c third_party/gpu-apriltags\n")), \
                     redirect_stderr(err):
                    ld.check_submodule_status(td)
                self.assertIn("differs from HEAD pin", err.getvalue())

                err2 = io.StringIO()
                with mock.patch.object(ld.subprocess, "run", return_value=fake_run(" 3618122 third_party/gpu-apriltags\n")), \
                     redirect_stderr(err2):
                    ld.check_submodule_status(td)
                self.assertEqual(err2.getvalue(), "")


class DryRunAndOrchestrationTest(unittest.TestCase):
    def test_dry_run_verbs(self):
        with tempfile.TemporaryDirectory() as td:
            for argv in (
                ["--repo", td, "dev", "--dry-run"],
                ["--repo", td, "dev", "--mock-nt", "--live", "--dry-run", "--", "--width", "1280"],
                ["--repo", td, "run", "--dry-run"],
                ["--repo", td, "run", "--fastbuild", "--skip-web", "--dry-run"],
            ):
                out = io.StringIO()
                with redirect_stdout(out):
                    rc = cli.main(argv)
                self.assertEqual(rc, 0, f"failed for {argv}")
                self.assertIn("dry-run", out.getvalue())

    def test_dev_orchestration_order(self):
        with tempfile.TemporaryDirectory() as td:
            bin_dir = os.path.join(td, "bazel-bin")
            srv_bin = os.path.join(bin_dir, ld.VISION_SERVER_BIN_REL)
            mock_bin = os.path.join(bin_dir, ld.NT4_MOCK_BIN_REL)
            os.makedirs(os.path.dirname(srv_bin), exist_ok=True)
            os.makedirs(os.path.dirname(mock_bin), exist_ok=True)
            os.makedirs(os.path.join(td, "web", "node_modules"), exist_ok=True)
            with open(srv_bin, "w", encoding="utf-8") as f:
                f.write("")
            with open(mock_bin, "w", encoding="utf-8") as f:
                f.write("")

            events = []

            def fake_run(cmd, **_kw):
                events.append(("run", cmd))
                return mock.Mock(returncode=0, stdout=bin_dir + "\n")

            class FakeSupervisor:
                def __init__(self, stop_event=None):
                    self.stop_event = stop_event

                def spawn(self, name, _tag_fn, argv, cwd, env=None):
                    events.append(("spawn", name, list(argv), cwd, (env or {}).get("VITE_VISION_SERVER")))
                    return mock.Mock()

                def wait_until_exit(self):
                    events.append(("wait",))
                    return 0

                def shutdown_all(self, grace_s=3.0):
                    del grace_s
                    events.append(("shutdown",))

            with mock.patch.object(ld, "find_bazel", return_value="/usr/bin/bazel"), \
                 mock.patch.object(ld, "find_pnpm", return_value="/usr/bin/pnpm"), \
                 mock.patch.object(ld, "check_submodule_status"), \
                 mock.patch.object(ld, "check_ports_available"), \
                 mock.patch.object(ld.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(ld, "ProcessSupervisor", FakeSupervisor), \
                 mock.patch.object(ld, "wait_for_tcp", return_value=True), \
                 mock.patch.object(ld, "wait_for_http_ok", return_value=True), \
                 redirect_stdout(io.StringIO()):
                rc = cli.main(["--repo", td, "dev", "--mock-nt", "--port", "5815", "--ui-port", "5179"])

            self.assertEqual(rc, 0)
            self.assertEqual(
                events[0],
                ("run", ["/usr/bin/bazel", "build", ld.VISION_SERVER_TARGET, ld.NT4_MOCK_TARGET]),
            )
            spawn_names = [e[1] for e in events if e[0] == "spawn"]
            self.assertEqual(spawn_names, ["nt4", "server", "vite"])
            vite_event = [e for e in events if e[0] == "spawn" and e[1] == "vite"][0]
            self.assertEqual(vite_event[4], "http://127.0.0.1:5815")
            self.assertEqual(events[-1], ("shutdown",))

    def test_sim_dry_run_skips_probe_and_prints_sim_plan(self):
        with tempfile.TemporaryDirectory() as td:
            layout_path = os.path.join(td, ld.DEFAULT_LAYOUT_REL)
            os.makedirs(os.path.dirname(layout_path), exist_ok=True)
            with open(layout_path, "w", encoding="utf-8") as f:
                f.write("{}")

            with mock.patch.object(
                ld, "is_tcp_endpoint_reachable", side_effect=AssertionError("must not probe during --dry-run")
            ):
                for argv, expected_tokens in (
                    (
                        ["--repo", td, "run", "--sim", "--dry-run"],
                        ["mode=sim", "--sim", "--nt-host 127.0.0.1", "--nt-port 5810", "/vision/sim/robot_pose"],
                    ),
                    (
                        ["--repo", td, "dev", "--sim", "--dry-run"],
                        ["mode=sim", "--sim", "--nt-host 127.0.0.1", "--nt-port 5810", "sim (robot-driven pose via NT4)"],
                    ),
                    (
                        [
                            "--repo", td, "run", "--sim",
                            "--sim-pose-topic", "/SmartDashboard/RobotPose",
                            "--sim-cameras", "2", "--dry-run",
                        ],
                        ["--sim", "--demo-cameras 2", "--sim-pose-topic /SmartDashboard/RobotPose"],
                    ),
                ):
                    out = io.StringIO()
                    with redirect_stdout(out):
                        rc = cli.main(argv)
                    self.assertEqual(rc, 0, f"failed for {argv}")
                    text = out.getvalue()
                    self.assertNotIn("--no-nt", text)
                    for tok in expected_tokens:
                        self.assertIn(tok, text, f"missing {tok!r} for {argv}")

    def test_sim_orchestration_allows_bound_nt_port_and_reports_banner(self):
        with tempfile.TemporaryDirectory() as td:
            bin_dir = os.path.join(td, "bazel-bin")
            srv_bin = os.path.join(bin_dir, ld.VISION_SERVER_BIN_REL)
            os.makedirs(os.path.dirname(srv_bin), exist_ok=True)
            os.makedirs(os.path.join(td, "web", "dist"), exist_ok=True)
            with open(srv_bin, "w", encoding="utf-8") as f:
                f.write("")
            with open(os.path.join(td, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                f.write("<html></html>")

            # Reserve an unused HTTP port (closed immediately) and keep a real TCP listener
            # bound on nt_port to simulate an already-running WPILib desktop robot simulator.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free_sock:
                free_sock.bind(("127.0.0.1", 0))
                http_port = free_sock.getsockname()[1]

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed_nt_sock:
                closed_nt_sock.bind(("127.0.0.1", 0))
                unbound_nt_port = closed_nt_sock.getsockname()[1]

            def fake_run(_cmd, **_kw):
                return mock.Mock(returncode=0, stdout=bin_dir + "\n")

            spawned_cmds = []

            class FakeSupervisor:
                def __init__(self, stop_event=None):
                    self.stop_event = stop_event

                def spawn(self, name, _tag_fn, argv, cwd, env=None):
                    del cwd, env
                    spawned_cmds.append((name, list(argv)))
                    return mock.Mock()

                def wait_until_exit(self):
                    return 0

                def shutdown_all(self, grace_s=3.0):
                    del grace_s

            # 1. Bound robot simulator NT4 port is ALLOWED by port preflight and detected in banner.
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sim_listener:
                sim_listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                sim_listener.bind(("127.0.0.1", 0))
                sim_listener.listen(1)
                bound_nt_port = sim_listener.getsockname()[1]

                out_detected = io.StringIO()
                with mock.patch.object(ld, "find_bazel", return_value="/usr/bin/bazel"), \
                     mock.patch.object(ld, "check_submodule_status"), \
                     mock.patch.object(ld.subprocess, "run", side_effect=fake_run), \
                     mock.patch.object(ld, "ProcessSupervisor", FakeSupervisor), \
                     mock.patch.object(ld, "wait_for_http_ok", return_value=True), \
                     redirect_stdout(out_detected):
                    rc = cli.main([
                        "--repo", td, "run", "--sim",
                        "--port", str(http_port),
                        "--nt-port", str(bound_nt_port),
                        "--skip-web",
                    ])
                self.assertEqual(rc, 0)
                self.assertEqual(len(spawned_cmds), 1)
                self.assertEqual(spawned_cmds[0][0], "server")
                self.assertIn("--sim", spawned_cmds[0][1])
                self.assertNotIn("--no-nt", spawned_cmds[0][1])
                banner = out_detected.getvalue()
                self.assertIn("sim (robot-driven pose via NT4)", banner)
                self.assertIn(f"127.0.0.1:{bound_nt_port} (detected)", banner)
                self.assertIn("/vision/sim/robot_pose", banner)

            # 2. Unbound NT4 port prints waiting status and custom sim pose topic.
            out_waiting = io.StringIO()
            with mock.patch.object(ld, "find_bazel", return_value="/usr/bin/bazel"), \
                 mock.patch.object(ld, "check_submodule_status"), \
                 mock.patch.object(ld.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(ld, "ProcessSupervisor", FakeSupervisor), \
                 mock.patch.object(ld, "wait_for_http_ok", return_value=True), \
                 redirect_stdout(out_waiting):
                rc2 = cli.main([
                    "--repo", td, "run", "--sim",
                    "--port", str(http_port),
                    "--nt-port", str(unbound_nt_port),
                    "--sim-pose-topic", "/SmartDashboard/RobotPose",
                    "--skip-web",
                ])
            self.assertEqual(rc2, 0)
            banner2 = out_waiting.getvalue()
            self.assertIn(f"127.0.0.1:{unbound_nt_port} (waiting for robot sim to start)", banner2)
            self.assertIn("/SmartDashboard/RobotPose", banner2)

            # 3. --nt-team skips direct probe and reports team-resolved target.
            out_team = io.StringIO()
            with mock.patch.object(ld, "find_bazel", return_value="/usr/bin/bazel"), \
                 mock.patch.object(ld, "check_submodule_status"), \
                 mock.patch.object(ld.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(ld, "ProcessSupervisor", FakeSupervisor), \
                 mock.patch.object(ld, "wait_for_http_ok", return_value=True), \
                 mock.patch.object(
                     ld, "is_tcp_endpoint_reachable", side_effect=AssertionError("must not probe external --nt-team")
                 ), \
                 redirect_stdout(out_team):
                rc3 = cli.main([
                    "--repo", td, "run", "--sim",
                    "--port", str(http_port),
                    "--nt-team", "5687",
                    "--skip-web",
                ])
            self.assertEqual(rc3, 0)
            self.assertIn("10.56.87.2:5810", out_team.getvalue())

    def test_auto_sync_default_assets_and_no_asset_sync_flag(self):
        import json

        with tempfile.TemporaryDirectory() as td:
            bin_dir = os.path.join(td, "bazel-bin")
            srv_bin = os.path.join(bin_dir, ld.VISION_SERVER_BIN_REL)
            os.makedirs(os.path.dirname(srv_bin), exist_ok=True)
            os.makedirs(os.path.join(td, "web", "dist"), exist_ok=True)
            with open(srv_bin, "w", encoding="utf-8") as f:
                f.write("")
            with open(os.path.join(td, "web", "dist", "index.html"), "w", encoding="utf-8") as f:
                f.write("<html></html>")

            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as free_sock:
                free_sock.bind(("127.0.0.1", 0))
                http_port = free_sock.getsockname()[1]

            def fake_run(_cmd, **_kw):
                return mock.Mock(returncode=0, stdout=bin_dir + "\n")

            events: list[str] = []

            class FakeSupervisor:
                def __init__(self, stop_event=None):
                    self.stop_event = stop_event

                def spawn(self, name, _tag_fn, _argv, cwd, env=None):
                    del cwd, env
                    events.append(f"spawn:{name}")
                    return mock.Mock()

                def wait_until_exit(self):
                    return 0

                def shutdown_all(self, grace_s=3.0):
                    del grace_s

            def fake_auto_sync(_repo_dir, **_kw):
                events.append("auto_sync")
                return {"ok": True, "installed": [], "downloaded": [], "missing": [], "errors": {}}

            # 1. Default `run` invokes auto_sync BEFORE spawning vision_server.
            with mock.patch.object(ld, "find_bazel", return_value="/usr/bin/bazel"), \
                 mock.patch.object(ld, "check_submodule_status"), \
                 mock.patch.object(ld.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(ld, "ProcessSupervisor", FakeSupervisor), \
                 mock.patch.object(ld, "wait_for_http_ok", return_value=True), \
                 mock.patch.object(ld.model_assets, "auto_sync_default_assets", side_effect=fake_auto_sync), \
                 redirect_stdout(io.StringIO()):
                rc = cli.main(["--repo", td, "run", "--port", str(http_port), "--skip-web"])
            self.assertEqual(rc, 0)
            self.assertEqual(events, ["auto_sync", "spawn:server"])

            # 2. `--no-asset-sync` skips auto_sync cleanly.
            events.clear()
            with mock.patch.object(ld, "find_bazel", return_value="/usr/bin/bazel"), \
                 mock.patch.object(ld, "check_submodule_status"), \
                 mock.patch.object(ld.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(ld, "ProcessSupervisor", FakeSupervisor), \
                 mock.patch.object(ld, "wait_for_http_ok", return_value=True), \
                 mock.patch.object(
                     ld.model_assets,
                     "auto_sync_default_assets",
                     side_effect=AssertionError("auto_sync must be skipped with --no-asset-sync"),
                 ), \
                 redirect_stdout(io.StringIO()):
                rc2 = cli.main([
                    "--repo", td, "run", "--port", str(http_port), "--skip-web", "--no-asset-sync",
                ])
            self.assertEqual(rc2, 0)
            self.assertEqual(events, ["spawn:server"])

            # 3. Offline / unreachable download in auto_sync_default_assets warns and does not block startup.
            cat_path = os.path.join(td, "core", "data", "model_catalog.json")
            os.makedirs(os.path.dirname(cat_path), exist_ok=True)
            with open(cat_path, "w", encoding="utf-8") as f:
                json.dump({
                    "schema_version": 1,
                    "assets": [{
                        "id": "offline-test",
                        "name": "offline_field.glb",
                        "kind": "field_3d",
                        "runtime": "metal_glb",
                        "target_dir": "fields",
                        "default_sync": True,
                        "size_bytes": 1234,
                        "url": "https://example.invalid/offline_field.glb",
                        "sha256": "0" * 64,
                    }],
                }, f)

            err_buf = io.StringIO()
            models_dir = os.path.join(td, "empty_models")
            fields_dir = os.path.join(td, "empty_fields")
            with mock.patch.object(ld.model_assets, "default_models_dir", return_value=models_dir), \
                 mock.patch.object(ld.model_assets, "default_fields_dir", return_value=fields_dir), \
                 mock.patch.object(
                     ld.model_assets,
                     "sync_catalog_entry",
                     side_effect=OSError("network unreachable"),
                 ), \
                 mock.patch.object(ld, "find_bazel", return_value="/usr/bin/bazel"), \
                 mock.patch.object(ld, "check_submodule_status"), \
                 mock.patch.object(ld.subprocess, "run", side_effect=fake_run), \
                 mock.patch.object(ld, "ProcessSupervisor", FakeSupervisor), \
                 mock.patch.object(ld, "wait_for_http_ok", return_value=True), \
                 redirect_stdout(io.StringIO()), \
                 redirect_stderr(err_buf):
                rc3 = cli.main(["--repo", td, "run", "--port", str(http_port), "--skip-web"])
            self.assertEqual(rc3, 0)
            self.assertIn("asset auto-sync skipped", err_buf.getvalue())
            self.assertIn("./vision models sync", err_buf.getvalue())


class ProcessSupervisorLiveTest(unittest.TestCase):
    def test_clean_shutdown_on_stop_event(self):
        stop = threading.Event()
        sup = ld.ProcessSupervisor(stop_event=stop)
        out = io.StringIO()
        try:
            with redirect_stdout(out):
                p1 = sup.spawn("a", lambda s: s, [sys.executable, "-c", "import time; print('hi-a', flush=True); time.sleep(30)"], cwd=".")
                p2 = sup.spawn("b", lambda s: s, [sys.executable, "-c", "import time; print('hi-b', flush=True); time.sleep(30)"], cwd=".")
                threading.Timer(0.25, stop.set).start()
                rc = sup.wait_until_exit()
        finally:
            sup.shutdown_all(grace_s=2.0)

        self.assertEqual(rc, 0)
        self.assertIsNotNone(p1.poll())
        self.assertIsNotNone(p2.poll())
        self.assertIn("[a] hi-a", out.getvalue())
        self.assertIn("[b] hi-b", out.getvalue())

    def test_unexpected_child_crash_stops_siblings(self):
        sup = ld.ProcessSupervisor()
        out = io.StringIO()
        err = io.StringIO()
        try:
            with redirect_stdout(out), redirect_stderr(err):
                p_long = sup.spawn("long", lambda s: s, [sys.executable, "-c", "import time; time.sleep(30)"], cwd=".")
                sup.spawn("crash", lambda s: s, [sys.executable, "-c", "import sys, time; time.sleep(0.15); sys.exit(7)"], cwd=".")
                rc = sup.wait_until_exit()
        finally:
            sup.shutdown_all(grace_s=2.0)

        self.assertEqual(rc, 7)
        self.assertIsNotNone(p_long.poll())
        self.assertIn("exited unexpectedly (code 7)", err.getvalue())

    def test_wait_for_http_ok_bypasses_http_proxy(self):
        import http.server

        class _OkHandler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"{}")

            def log_message(self, _fmt, *_args):
                pass

        srv = http.server.HTTPServer(("127.0.0.1", 0), _OkHandler)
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
                ok = ld.wait_for_http_ok(f"http://127.0.0.1:{port}/api/state", timeout_s=2.0)
            self.assertTrue(ok)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_signal_handler_does_not_print_reentrantly(self):
        src_path = os.path.join(os.path.dirname(os.path.realpath(__file__)), "local_dev.py")
        with open(src_path, encoding="utf-8") as f:
            tree = ast.parse(f.read(), filename=src_path)
        on_sig_fns = [
            node for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "_on_signal"
        ]
        self.assertEqual(len(on_sig_fns), 1)
        called_names = {
            sub.func.id
            for sub in ast.walk(on_sig_fns[0])
            if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name)
        }
        self.assertNotIn("_say", called_names)
        self.assertNotIn("print", called_names)

    def test_rejects_non_finite_gyro_yaw_and_invalid_nt_host(self):
        for bad_yaw in ("nan", "inf", "-inf"):
            cli_argv, _ = ld.split_passthrough_argv(
                ["dev", "--demo", "--mock-nt", f"--mock-nt-gyro-yaw-deg={bad_yaw}"]
            )
            args = cli.build_parser().parse_args(cli_argv)
            with self.assertRaises(ValueError):
                ld.validate_local_args(args, is_dev=True)

        for bad_host in ("-oBad", "10.0.0.1 extra", "10.0.0.1\n"):
            cli_argv, _ = ld.split_passthrough_argv(
                ["dev", "--demo", f"--nt-host={bad_host}"]
            )
            args = cli.build_parser().parse_args(cli_argv)
            with self.assertRaises(ValueError):
                ld.validate_local_args(args, is_dev=True)


if __name__ == "__main__":
    unittest.main()
