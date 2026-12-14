"""Real pyntcore (WPILib ntcore) interop test against vision_server (--demo and --replay)."""

import json
import math
import os
import re
import socket
import struct
import subprocess
import tempfile
import time
import unittest
import urllib.request

import ntcore
from python.runfiles import Runfiles


EXPECTED_VISION_OBSERVATION_SCHEMA = (
    "int64 capture_time_us;double pose_x_m;double pose_y_m;double pose_z_m;"
    "double pose_qw;double pose_qx;double pose_qy;double pose_qz;"
    "double std_x_m;double std_y_m;double std_yaw_rad;double ambiguity;"
    "int32 tag_count;int32 tag_ids[8];bool valid;uint8 source"
)
VISION_OBSERVATION_STRUCT_FMT = "<q7d3ddi8iBB"
assert struct.calcsize(VISION_OBSERVATION_STRUCT_FMT) == 134


def pick_unused_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def read_log_file(path: str | None) -> str:
    if not path or not os.path.exists(path):
        return ""
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def start_logged_proc(
    args: list[str],
    log_stem: str,
    procs: list[tuple[subprocess.Popen, list]],
) -> tuple[subprocess.Popen, str, str]:
    stdout_path = f"{log_stem}.stdout.log"
    stderr_path = f"{log_stem}.stderr.log"
    out_f = open(stdout_path, "w", encoding="utf-8")
    err_f = open(stderr_path, "w", encoding="utf-8")
    try:
        proc = subprocess.Popen(args, stdout=out_f, stderr=err_f, text=True)
    except Exception:
        out_f.close()
        err_f.close()
        raise
    procs.append((proc, [out_f, err_f]))
    return proc, stdout_path, stderr_path


def wait_for_http_port(
    proc: subprocess.Popen,
    stdout_path: str,
    stderr_path: str,
    timeout_s: float = 15.0,
) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        text = read_log_file(stdout_path)
        m = re.search(r"http://localhost:(\d+)", text)
        if m:
            return int(m.group(1))
        if proc.poll() is not None:
            err = read_log_file(stderr_path)
            raise AssertionError(
                f"vision_server exited early ({proc.returncode}):\n"
                f"STDOUT:\n{text}\nSTDERR:\n{err}"
            )
        time.sleep(0.02)
    text = read_log_file(stdout_path)
    err = read_log_file(stderr_path)
    raise AssertionError(
        f"Timed out waiting for vision_server HTTP port ({timeout_s}s):\n"
        f"STDOUT:\n{text}\nSTDERR:\n{err}"
    )


def http_json(port: int, method: str, path: str, body: dict | None = None) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=data,
        method=method,
        headers={"Content-Type": "application/json"} if data is not None else {},
    )
    try:
        with urllib.request.urlopen(req, timeout=5.0) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def stop_proc(proc: subprocess.Popen | None, extra_files: list | None = None) -> None:
    if proc is not None:
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass
    for fh in extra_files or []:
        try:
            fh.close()
        except OSError:
            pass


class Nt4PyntcoreInteropTest(unittest.TestCase):
    def _bin(self, env_var: str) -> str:
        rf = Runfiles.Create()
        self.assertIsNotNone(rf)
        rel_bin = os.environ[env_var]
        path = rf.Rlocation(rel_bin)
        self.assertTrue(path and os.path.exists(path), f"Missing binary: {path}")
        return path

    def _run_consumer_eval(self, payload: dict) -> list[dict]:
        eval_bin = self._bin("VISION_CONSUMER_EVAL_BIN")
        res = subprocess.run(
            [eval_bin],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return json.loads(res.stdout)

    def _run_theialib_eval(self, payload: dict) -> list[dict]:
        eval_bin = self._bin("THEIALIB_EVAL_BIN")
        res = subprocess.run(
            [eval_bin],
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        return json.loads(res.stdout)

    def test_demo_and_replay_publish_semantics_and_exact_struct_fields(self) -> None:
        server_bin = self._bin("VISION_SERVER_BIN")
        tmpdir_ctx = tempfile.TemporaryDirectory()
        procs: list[tuple[subprocess.Popen, list]] = []
        insts: list[ntcore.NetworkTableInstance] = []
        try:
            tmpdir = tmpdir_ctx.name
            rec_dir = os.path.join(tmpdir, "recordings")
            os.makedirs(rec_dir, exist_ok=True)

            # ---- Phase 1: --demo against real pyntcore ----
            nt_port = pick_unused_tcp_port()
            inst = ntcore.NetworkTableInstance.create()
            insts.append(inst)
            inst.startServer(os.path.join(tmpdir, "nt4_demo.json"), "127.0.0.1", 0, nt_port)

            rot_schema_pub = inst.getRawTopic("/.schema/struct:Rotation2d").publish(
                "structschema", ntcore.PubSubOptions()
            )
            rot_schema_pub.set(b"double value")
            gyro_pub = inst.getRawTopic("/vision/gyro_rotation2d").publish(
                "struct:Rotation2d", ntcore.PubSubOptions(keepDuplicates=True)
            )
            gyro_pub.set(struct.pack("<d", 0.0))

            schema_sub = inst.getRawTopic("/.schema/struct:VisionObservation").subscribe(
                "structschema", b""
            )
            obs_sub = inst.getRawTopic("/vision/fused/observation").subscribe(
                "struct:VisionObservation", b"", ntcore.PubSubOptions(pollStorage=32)
            )
            hb_sub = inst.getIntegerTopic("/vision/heartbeat").subscribe(0)
            demo_sub = inst.getBooleanTopic("/vision/demo").subscribe(False)
            replay_sub = inst.getBooleanTopic("/vision/replay").subscribe(False)
            source_sub = inst.getStringTopic("/vision/source").subscribe("")
            layout_hash_sub = inst.getStringTopic("/vision/field_layout_hash").subscribe("")
            layout_ver_sub = inst.getStringTopic("/vision/field_layout_version").subscribe("")
            healthy_sub = inst.getBooleanTopic("/vision/healthy").subscribe(False)

            has_target_sub = inst.getBooleanTopic("/vision/fused/has_target").subscribe(False)
            pose3d_sub = inst.getRawTopic("/vision/fused/pose3d").subscribe(
                "struct:Pose3d", b"", ntcore.PubSubOptions(pollStorage=32)
            )
            pose2d_sub = inst.getRawTopic("/vision/fused/pose2d").subscribe(
                "struct:Pose2d", b"", ntcore.PubSubOptions(pollStorage=32)
            )
            stddevs_sub = inst.getDoubleArrayTopic("/vision/fused/stddevs").subscribe(
                [], ntcore.PubSubOptions(pollStorage=32)
            )
            contrib_sub = inst.getStringArrayTopic(
                "/vision/fused/contributing_cameras"
            ).subscribe([])

            demo_proc, demo_out, demo_err = start_logged_proc(
                [
                    server_bin,
                    "--demo",
                    "--demo-cameras",
                    "1",
                    "--width",
                    "640",
                    "--height",
                    "360",
                    "--fps",
                    "15",
                    "--port",
                    "0",
                    "--no-load-config",
                    "--layout",
                    "demo-arena",
                    "--config",
                    os.path.join(tmpdir, "demo_config.json"),
                    "--record-dir",
                    rec_dir,
                    "--nt-host",
                    "127.0.0.1",
                    "--nt-port",
                    str(nt_port),
                ],
                os.path.join(tmpdir, "phase1_demo"),
                procs,
            )
            demo_http_port = wait_for_http_port(demo_proc, demo_out, demo_err)

            obs_by_ts: dict[int, tuple] = {}
            obs_raw_by_ts: dict[int, bytes] = {}
            pose3d_by_ts: dict[int, tuple] = {}
            pose2d_by_ts: dict[int, tuple] = {}
            stddevs_by_ts: dict[int, list[float]] = {}

            deadline = time.monotonic() + 15.0
            first_hb = None
            advancing_hb = None
            matched_ts = None
            schema_bytes = b""

            while time.monotonic() < deadline:
                gyro_pub.set(struct.pack("<d", 0.0))
                inst.flush()

                schema_bytes = schema_sub.get()
                hb = hb_sub.get()
                if hb > 0:
                    if first_hb is None:
                        first_hb = hb
                    elif hb > first_hb:
                        advancing_hb = hb

                for item in obs_sub.readQueue():
                    if len(item.value) == 134:
                        u = struct.unpack(VISION_OBSERVATION_STRUCT_FMT, item.value)
                        if u[21] == 1:
                            obs_by_ts[item.time] = u
                            obs_raw_by_ts[item.time] = bytes(item.value)
                for item in pose3d_sub.readQueue():
                    if len(item.value) == 56:
                        pose3d_by_ts[item.time] = struct.unpack("<7d", item.value)
                for item in pose2d_sub.readQueue():
                    if len(item.value) == 24:
                        pose2d_by_ts[item.time] = struct.unpack("<3d", item.value)
                for item in stddevs_sub.readQueue():
                    if len(item.value) == 3:
                        stddevs_by_ts[item.time] = list(item.value)

                common = (
                    obs_by_ts.keys()
                    & pose3d_by_ts.keys()
                    & pose2d_by_ts.keys()
                    & stddevs_by_ts.keys()
                )
                if common:
                    matched_ts = max(common)

                if (
                    schema_bytes == EXPECTED_VISION_OBSERVATION_SCHEMA.encode("utf-8")
                    and advancing_hb is not None
                    and matched_ts is not None
                    and demo_sub.get()
                    and not replay_sub.get()
                    and source_sub.get() == "demo"
                    and healthy_sub.get()
                    and len(layout_hash_sub.get()) == 16
                    and len(layout_ver_sub.get()) > 0
                    and has_target_sub.get()
                    and len(contrib_sub.get()) >= 1
                ):
                    break
                time.sleep(0.05)

            self.assertEqual(
                schema_bytes.decode("utf-8", errors="replace"),
                EXPECTED_VISION_OBSERVATION_SCHEMA,
            )
            self.assertTrue(demo_sub.get())
            self.assertFalse(replay_sub.get())
            self.assertEqual(source_sub.get(), "demo")
            self.assertTrue(healthy_sub.get())
            self.assertIsNotNone(first_hb)
            self.assertIsNotNone(advancing_hb)
            self.assertGreater(advancing_hb, first_hb)

            lhash = layout_hash_sub.get()
            self.assertEqual(len(lhash), 16)
            int(lhash, 16)
            self.assertTrue(len(layout_ver_sub.get()) > 0)

            self.assertIsNotNone(matched_ts)
            decoded_obs = obs_by_ts[matched_ts]
            pose3d_vals = pose3d_by_ts[matched_ts]
            pose2d_vals = pose2d_by_ts[matched_ts]
            std_vals = stddevs_by_ts[matched_ts]

            cap_us = decoded_obs[0]
            pose_xyzq = decoded_obs[1:8]
            stddevs = decoded_obs[8:11]
            ambiguity = decoded_obs[11]
            tag_count = decoded_obs[12]
            tag_ids = decoded_obs[13:21]
            valid = decoded_obs[21]
            source = decoded_obs[22]

            self.assertGreater(cap_us, 0)
            self.assertEqual(valid, 1)
            self.assertEqual(source, 1)  # ObservationSource::kDemo
            self.assertGreaterEqual(tag_count, 1)
            self.assertTrue(math.isfinite(ambiguity) and ambiguity >= 0.0)
            self.assertGreaterEqual(tag_ids[0], 0)

            # Bit-exact same-timestamp agreement across VisionObservation, Pose3d,
            # Pose2d, and stddevs (catches any field swap or byte-offset bug).
            for a, b in zip(pose_xyzq, pose3d_vals):
                self.assertAlmostEqual(a, b, places=12)
            for a, b in zip(stddevs, std_vals):
                self.assertAlmostEqual(a, b, places=12)
            self.assertAlmostEqual(pose_xyzq[0], pose2d_vals[0], places=12)
            self.assertAlmostEqual(pose_xyzq[1], pose2d_vals[1], places=12)
            qw, qx, qy, qz = pose_xyzq[3:7]
            self.assertAlmostEqual(
                math.sqrt(qw * qw + qx * qx + qy * qy + qz * qz), 1.0, places=6
            )
            obs_yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
            yaw_err = abs(math.atan2(math.sin(obs_yaw - pose2d_vals[2]), math.cos(obs_yaw - pose2d_vals[2])))
            self.assertLess(yaw_err, 1e-4)

            self.assertEqual(
                inst.getTopic("/vision/fused/observation").getTypeString(),
                "struct:VisionObservation",
            )

            # Feed the exact real pyntcore demo observation & topics into
            # VisionNt4Consumer.hpp -> helper MUST refuse --demo observations!
            demo_obs_raw = obs_raw_by_ts[matched_ts]
            demo_eval = self._run_consumer_eval(
                {
                    "expected_layout_hash": lhash,
                    "steps": [
                        {
                            "now_us": cap_us + 10_000,
                            "heartbeat": int(advancing_hb),
                            "healthy": bool(healthy_sub.get()),
                            "demo": bool(demo_sub.get()),
                            "replay": bool(replay_sub.get()),
                            "source": source_sub.get(),
                            "disagreement_alert": False,
                            "layout_hash": lhash,
                            "observations_hex": [demo_obs_raw.hex()],
                        }
                    ],
                }
            )
            self.assertEqual(demo_eval[0]["accepted"], 0)
            self.assertFalse(demo_eval[0]["live_source"])
            self.assertTrue(demo_eval[0]["heartbeat_alive"])

            # Even if /vision/demo and /vision/source were forged to live, the
            # real 134-byte struct wire byte (source=1) still causes refusal!
            demo_wire_only_eval = self._run_consumer_eval(
                {
                    "expected_layout_hash": lhash,
                    "steps": [
                        {
                            "now_us": cap_us + 10_000,
                            "heartbeat": int(advancing_hb),
                            "healthy": True,
                            "demo": False,
                            "replay": False,
                            "source": "live",
                            "disagreement_alert": False,
                            "layout_hash": lhash,
                            "observations_hex": [demo_obs_raw.hex()],
                        }
                    ],
                }
            )
            self.assertEqual(demo_wire_only_eval[0]["accepted"], 0)
            self.assertTrue(demo_wire_only_eval[0]["live_source"])

            # Record 2 real AprilTag snapshots from cam0 for Phase 2 & 3 replay tests.
            st_code, st_json = http_json(demo_http_port, "GET", "/api/state")
            self.assertEqual(st_code, 200)
            cam_key = st_json["cameras"][0]["stable_key"]
            for _ in range(2):
                sc, sb = http_json(demo_http_port, "POST", f"/api/cameras/{cam_key}/snapshot", {})
                self.assertEqual(sc, 200)
                self.assertTrue(sb.get("saved"))
                time.sleep(0.06)

            stop_proc(demo_proc)

            # ---- Phase 2: Default --replay MUST NOT connect/publish to NT4 ----
            nt_port_def = pick_unused_tcp_port()
            inst_def = ntcore.NetworkTableInstance.create()
            insts.append(inst_def)
            inst_def.startServer(os.path.join(tmpdir, "nt4_rep_def.json"), "127.0.0.1", 0, nt_port_def)
            def_hb_sub = inst_def.getIntegerTopic("/vision/heartbeat").subscribe(0)
            def_obs_sub = inst_def.getRawTopic("/vision/fused/observation").subscribe(
                "struct:VisionObservation", b""
            )

            rep_def_proc, rep_def_out, rep_def_err = start_logged_proc(
                [
                    server_bin,
                    "--replay",
                    rec_dir,
                    "--replay-loop",
                    "--replay-fps",
                    "20",
                    "--layout",
                    "demo-arena",
                    "--port",
                    "0",
                    "--no-load-config",
                    "--config",
                    os.path.join(tmpdir, "rep_def_config.json"),
                    "--record-dir",
                    os.path.join(tmpdir, "rep_def_out"),
                    "--nt-host",
                    "127.0.0.1",
                    "--nt-port",
                    str(nt_port_def),
                ],
                os.path.join(tmpdir, "phase2_rep_def"),
                procs,
            )
            rep_def_http = wait_for_http_port(rep_def_proc, rep_def_out, rep_def_err)

            rep_ready = False
            for _ in range(100):
                sc, st = http_json(rep_def_http, "GET", "/api/state")
                self.assertEqual(sc, 200)
                if st["replay_mode"] and st["fusion"]["valid"]:
                    rep_ready = True
                    self.assertFalse(st["nt4"]["enabled"])
                    self.assertFalse(st["nt4"]["connected"])
                    break
                time.sleep(0.05)
            self.assertTrue(rep_ready)
            # Confirm zero NT4 connections or frames arrived on real pyntcore.
            self.assertEqual(len(inst_def.getConnections()), 0)
            self.assertEqual(def_hb_sub.get(), 0)
            self.assertEqual(def_obs_sub.get(), b"")
            stop_proc(rep_def_proc)

            # ---- Phase 3: --replay --replay-publish-nt publishes tagged kReplay
            #      and matches /api/state exact non-symmetric pose values ----
            nt_port_pub = pick_unused_tcp_port()
            inst_pub = ntcore.NetworkTableInstance.create()
            insts.append(inst_pub)
            inst_pub.startServer(os.path.join(tmpdir, "nt4_rep_pub.json"), "127.0.0.1", 0, nt_port_pub)

            pub_obs_sub = inst_pub.getRawTopic("/vision/fused/observation").subscribe(
                "struct:VisionObservation", b"", ntcore.PubSubOptions(pollStorage=16)
            )
            pub_demo_sub = inst_pub.getBooleanTopic("/vision/demo").subscribe(True)
            pub_replay_sub = inst_pub.getBooleanTopic("/vision/replay").subscribe(False)
            pub_source_sub = inst_pub.getStringTopic("/vision/source").subscribe("")

            rep_pub_proc, rep_pub_out, rep_pub_err = start_logged_proc(
                [
                    server_bin,
                    "--replay",
                    rec_dir,
                    "--replay-loop",
                    "--replay-fps",
                    "20",
                    "--replay-publish-nt",
                    "--layout",
                    "demo-arena",
                    "--port",
                    "0",
                    "--no-load-config",
                    "--config",
                    os.path.join(tmpdir, "rep_pub_config.json"),
                    "--record-dir",
                    os.path.join(tmpdir, "rep_pub_out"),
                    "--nt-host",
                    "127.0.0.1",
                    "--nt-port",
                    str(nt_port_pub),
                ],
                os.path.join(tmpdir, "phase3_rep_pub"),
                procs,
            )
            rep_pub_http = wait_for_http_port(rep_pub_proc, rep_pub_out, rep_pub_err)

            rep_obs = None
            rep_obs_raw = b""
            pub_hb_sub = inst_pub.getIntegerTopic("/vision/heartbeat").subscribe(0)
            pub_healthy_sub = inst_pub.getBooleanTopic("/vision/healthy").subscribe(False)
            pub_lhash_sub = inst_pub.getStringTopic("/vision/field_layout_hash").subscribe("")
            deadline_pub = time.monotonic() + 15.0
            while time.monotonic() < deadline_pub:
                raw = pub_obs_sub.get()
                if len(raw) == 134:
                    u = struct.unpack(VISION_OBSERVATION_STRUCT_FMT, raw)
                    if u[21] == 1:
                        rep_obs = u
                        rep_obs_raw = bytes(raw)
                if (
                    rep_obs is not None
                    and pub_hb_sub.get() > 0
                    and pub_healthy_sub.get()
                    and not pub_demo_sub.get()
                    and pub_replay_sub.get()
                    and pub_source_sub.get() == "replay"
                ):
                    break
                time.sleep(0.05)

            self.assertIsNotNone(rep_obs)
            self.assertFalse(pub_demo_sub.get())
            self.assertTrue(pub_replay_sub.get())
            self.assertEqual(pub_source_sub.get(), "replay")
            self.assertEqual(rep_obs[21], 1)  # valid
            self.assertEqual(rep_obs[22], 2)  # ObservationSource::kReplay

            # Feed the exact real pyntcore replay observation & topics into
            # VisionNt4Consumer.hpp -> helper MUST refuse --replay observations!
            rep_eval = self._run_consumer_eval(
                {
                    "expected_layout_hash": pub_lhash_sub.get(),
                    "steps": [
                        {
                            "now_us": rep_obs[0] + 10_000,
                            "heartbeat": int(pub_hb_sub.get()),
                            "healthy": bool(pub_healthy_sub.get()),
                            "demo": bool(pub_demo_sub.get()),
                            "replay": bool(pub_replay_sub.get()),
                            "source": pub_source_sub.get(),
                            "disagreement_alert": False,
                            "layout_hash": pub_lhash_sub.get(),
                            "observations_hex": [rep_obs_raw.hex()],
                        }
                    ],
                }
            )
            self.assertEqual(rep_eval[0]["accepted"], 0)
            self.assertFalse(rep_eval[0]["live_source"])

            # Cross-check decoded VisionObservation against /api/state JSON pose
            # from the same replay server (catches x/y or qw/qz swaps across all
            # binary encoders).
            sc, api_st = http_json(rep_pub_http, "GET", "/api/state")
            self.assertEqual(sc, 200)
            self.assertTrue(api_st["fusion"]["valid"])
            api_p3 = api_st["fusion"]["pose_3d"]
            self.assertAlmostEqual(rep_obs[1], api_p3["x_m"], delta=0.5)
            self.assertAlmostEqual(rep_obs[2], api_p3["y_m"], delta=0.5)
            self.assertAlmostEqual(rep_obs[3], api_p3["z_m"], delta=0.2)
            # Sign-invariant quaternion dot product near 1.0
            dot = abs(
                rep_obs[4] * api_p3["qw"]
                + rep_obs[5] * api_p3["qx"]
                + rep_obs[6] * api_p3["qy"]
                + rep_obs[7] * api_p3["qz"]
            )
            self.assertGreater(dot, 0.95)
            stop_proc(rep_pub_proc)

            # ---- Phase 4: Mid-match vision_server restart against the SAME
            #      real pyntcore server -> heartbeat resets (e.g. >=10 -> 1..3)
            #      and VisionNt4Consumer recovers immediately within its
            #      staleness window! ----
            nt_port_rst = pick_unused_tcp_port()
            inst_rst = ntcore.NetworkTableInstance.create()
            insts.append(inst_rst)
            inst_rst.startServer(os.path.join(tmpdir, "nt4_rst.json"), "127.0.0.1", 0, nt_port_rst)
            rst_hb_sub = inst_rst.getIntegerTopic("/vision/heartbeat").subscribe(
                0, ntcore.PubSubOptions(pollStorage=32)
            )
            rst_obs_sub = inst_rst.getRawTopic("/vision/fused/observation").subscribe(
                "struct:VisionObservation", b"", ntcore.PubSubOptions(pollStorage=32)
            )

            def launch_server(cfg_name: str) -> subprocess.Popen:
                p, p_out, p_err = start_logged_proc(
                    [
                        server_bin,
                        "--demo",
                        "--demo-cameras",
                        "1",
                        "--width",
                        "640",
                        "--height",
                        "360",
                        "--fps",
                        "15",
                        "--port",
                        "0",
                        "--no-load-config",
                        "--layout",
                        "demo-arena",
                        "--config",
                        os.path.join(tmpdir, cfg_name),
                        "--record-dir",
                        os.path.join(tmpdir, f"rec_{cfg_name}"),
                        "--nt-host",
                        "127.0.0.1",
                        "--nt-port",
                        str(nt_port_rst),
                    ],
                    os.path.join(tmpdir, f"phase4_{cfg_name}"),
                    procs,
                )
                wait_for_http_port(p, p_out, p_err)
                return p

            # Instance 1: let heartbeat climb >= 10 and capture a real observation.
            p1 = launch_server("rst1.json")
            hb1 = 0
            obs1_raw = b""
            deadline_r1 = time.monotonic() + 15.0
            while time.monotonic() < deadline_r1:
                hb1 = max(hb1, int(rst_hb_sub.get()))
                raw = rst_obs_sub.get()
                if len(raw) == 134 and raw[132] == 1:
                    obs1_raw = bytes(raw)
                if hb1 >= 10 and len(obs1_raw) == 134:
                    break
                time.sleep(0.03)
            self.assertGreaterEqual(hb1, 10)
            self.assertEqual(len(obs1_raw), 134)
            stop_proc(p1)

            # Instance 2: fresh vision_server connects to the SAME pyntcore
            # server; observe its first low heartbeat (< hb1) via readQueue!
            _ = rst_hb_sub.readQueue()
            p2 = launch_server("rst2.json")
            hb2 = None
            obs2_raw = b""
            deadline_r2 = time.monotonic() + 15.0
            while time.monotonic() < deadline_r2:
                for item in rst_hb_sub.readQueue():
                    if 0 < item.value < hb1 and hb2 is None:
                        hb2 = int(item.value)
                raw = rst_obs_sub.get()
                if len(raw) == 134 and raw[132] == 1:
                    obs2_raw = bytes(raw)
                if hb2 is not None and len(obs2_raw) == 134:
                    break
                time.sleep(0.01)
            self.assertIsNotNone(hb2, f"Expected restarted heartbeat < {hb1}")
            self.assertLess(hb2, hb1)
            self.assertEqual(len(obs2_raw), 134)
            stop_proc(p2)

            # Feed the exact pyntcore restart timeline (hb1 -> 600 ms outage ->
            # hb2 < hb1) with live source byte to prove immediate recovery in
            # VisionNt4Consumer.hpp!
            live_obs1 = bytearray(obs1_raw)
            live_obs1[133] = 0
            live_obs2 = bytearray(obs2_raw)
            live_obs2[133] = 0
            ts1 = struct.unpack(VISION_OBSERVATION_STRUCT_FMT, bytes(live_obs1))[0]
            ts2 = struct.unpack(VISION_OBSERVATION_STRUCT_FMT, bytes(live_obs2))[0]
            rst_eval = self._run_consumer_eval(
                {
                    "steps": [
                        {
                            "now_us": ts1 + 10_000,
                            "heartbeat": hb1,
                            "healthy": True,
                            "demo": False,
                            "replay": False,
                            "source": "live",
                            "observations_hex": [bytes(live_obs1).hex()],
                        },
                        {
                            "now_us": ts1 + 600_000,
                            "heartbeat": hb1,
                            "healthy": True,
                            "demo": False,
                            "replay": False,
                            "source": "live",
                            "observations_hex": [],
                        },
                        {
                            "now_us": ts2 + 10_000,
                            "heartbeat": hb2,
                            "healthy": True,
                            "demo": False,
                            "replay": False,
                            "source": "live",
                            "observations_hex": [bytes(live_obs2).hex()],
                        },
                    ]
                }
            )
            self.assertEqual(rst_eval[0]["accepted"], 1)
            self.assertTrue(rst_eval[0]["heartbeat_alive"])
            self.assertFalse(rst_eval[1]["heartbeat_alive"])
            self.assertTrue(rst_eval[2]["heartbeat_alive"])
            self.assertEqual(rst_eval[2]["latest_heartbeat"], hb2)
            self.assertEqual(rst_eval[2]["accepted"], 1)
            self.assertEqual(rst_eval[2]["total_accepted"], 2)

            # Validate the exact same pyntcore restart timeline in TheiaLib
            # (TheiaVision::UpdatePoseEstimator + TheiaCamera::LatestValidObservation).
            theia_rst_eval = self._run_theialib_eval(
                {
                    "camera_name": "front-left",
                    "steps": [
                        {
                            "now_us": ts1 + 10_000,
                            "heartbeat": hb1,
                            "healthy": True,
                            "demo": False,
                            "replay": False,
                            "source": "live",
                            "observations_hex": [bytes(live_obs1).hex()],
                            "camera_healthy": True,
                            "camera_observation_hex": bytes(live_obs1).hex(),
                        },
                        {
                            "now_us": ts1 + 600_000,
                            "heartbeat": hb1,
                            "healthy": True,
                            "demo": False,
                            "replay": False,
                            "source": "live",
                            "observations_hex": [],
                            "camera_healthy": True,
                            "camera_observation_hex": bytes(live_obs1).hex(),
                        },
                        {
                            "now_us": ts2 + 10_000,
                            "heartbeat": hb2,
                            "healthy": True,
                            "demo": False,
                            "replay": False,
                            "source": "live",
                            "observations_hex": [bytes(live_obs2).hex()],
                            "camera_healthy": True,
                            "camera_observation_hex": bytes(live_obs2).hex(),
                        },
                    ],
                }
            )
            self.assertEqual(theia_rst_eval[0]["accepted"], 1)
            self.assertTrue(theia_rst_eval[0]["heartbeat_alive"])
            self.assertTrue(theia_rst_eval[0]["camera_obs_valid"])
            self.assertFalse(theia_rst_eval[1]["heartbeat_alive"])
            self.assertFalse(theia_rst_eval[1]["healthy"])
            self.assertFalse(theia_rst_eval[1]["camera_obs_valid"])
            self.assertTrue(theia_rst_eval[2]["heartbeat_alive"])
            self.assertEqual(theia_rst_eval[2]["latest_heartbeat"], hb2)
            self.assertEqual(theia_rst_eval[2]["accepted"], 1)
            self.assertEqual(theia_rst_eval[2]["total_accepted"], 2)
            self.assertTrue(theia_rst_eval[2]["camera_obs_valid"])

            # ---- Phase 5 (#500.1): Departed demo server MUST NOT permanently
            #      lock out a running live adapter against real pyntcore! ----
            nt_port_p5 = pick_unused_tcp_port()
            inst_p5 = ntcore.NetworkTableInstance.create()
            insts.append(inst_p5)
            inst_p5.startServer(os.path.join(tmpdir, "nt4_p5.json"), "127.0.0.1", 0, nt_port_p5)

            p5_obs_sub = inst_p5.getRawTopic("/vision/fused/observation").subscribe(
                "struct:VisionObservation", b"", ntcore.PubSubOptions(pollStorage=32)
            )
            p5_hb_sub = inst_p5.getIntegerTopic("/vision/heartbeat").subscribe(0)
            p5_healthy_sub = inst_p5.getBooleanTopic("/vision/healthy").subscribe(False)
            p5_demo_sub = inst_p5.getBooleanTopic("/vision/demo").subscribe(False)
            p5_replay_sub = inst_p5.getBooleanTopic("/vision/replay").subscribe(False)
            p5_source_sub = inst_p5.getStringTopic("/vision/source").subscribe("")

            live_pub_bin = self._bin("VISION_LIVE_PUB_BIN")
            live_err_f = open(
                os.path.join(tmpdir, "phase5_live.stderr.log"), "w", encoding="utf-8"
            )
            live_proc = subprocess.Popen(
                [
                    live_pub_bin,
                    "--nt-host",
                    "127.0.0.1",
                    "--nt-port",
                    str(nt_port_p5),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=live_err_f,
                text=True,
            )
            procs.append((live_proc, [live_err_f]))
            assert live_proc.stdout is not None and live_proc.stdin is not None
            ready_line = live_proc.stdout.readline().strip()
            self.assertEqual(ready_line, "ready")

            def pub_live_once() -> int:
                live_proc.stdin.write("pub\n")
                live_proc.stdin.flush()
                ack = live_proc.stdout.readline().strip()
                self.assertTrue(ack.startswith("published "), f"Unexpected ack: {ack!r}")
                return int(ack.split()[1])

            # 1. Live adapter publishes first live observation.
            live1_cap_hint = pub_live_once()
            live1_obs_raw = b""
            live1_cap_us = 0
            live1_hb = 0
            deadline_p5_1 = time.monotonic() + 10.0
            while time.monotonic() < deadline_p5_1:
                for item in p5_obs_sub.readQueue():
                    if len(item.value) == 134:
                        u = struct.unpack(VISION_OBSERVATION_STRUCT_FMT, item.value)
                        if u[21] == 1 and u[22] == 0:
                            live1_obs_raw = bytes(item.value)
                            live1_cap_us = u[0]
                hb_now = int(p5_hb_sub.get())
                if (
                    len(live1_obs_raw) == 134
                    and hb_now >= 1
                    and p5_healthy_sub.get()
                    and not p5_demo_sub.get()
                    and not p5_replay_sub.get()
                    and p5_source_sub.get() == "live"
                ):
                    live1_hb = hb_now
                    break
                time.sleep(0.02)
            self.assertEqual(len(live1_obs_raw), 134)
            self.assertGreater(live1_cap_us, 0)
            self.assertGreater(live1_cap_hint, 0)

            # 2. Demo server briefly connects to the SAME pyntcore server and
            #    writes demo=true, source="demo" + kDemo observation.
            demo_overlap_proc, p5_demo_out, p5_demo_err = start_logged_proc(
                [
                    server_bin,
                    "--demo",
                    "--demo-cameras",
                    "1",
                    "--width",
                    "640",
                    "--height",
                    "360",
                    "--fps",
                    "15",
                    "--port",
                    "0",
                    "--no-load-config",
                    "--layout",
                    "demo-arena",
                    "--config",
                    os.path.join(tmpdir, "p5_demo_config.json"),
                    "--record-dir",
                    os.path.join(tmpdir, "rec_p5_demo"),
                    "--nt-host",
                    "127.0.0.1",
                    "--nt-port",
                    str(nt_port_p5),
                ],
                os.path.join(tmpdir, "phase5_demo"),
                procs,
            )
            wait_for_http_port(demo_overlap_proc, p5_demo_out, p5_demo_err)

            demo_obs_raw = b""
            demo_cap_us = 0
            demo_hb = 0
            saw_demo_flags = False
            deadline_p5_2 = time.monotonic() + 15.0
            while time.monotonic() < deadline_p5_2:
                for item in p5_obs_sub.readQueue():
                    if len(item.value) == 134:
                        u = struct.unpack(VISION_OBSERVATION_STRUCT_FMT, item.value)
                        if u[21] == 1 and u[22] == 1:
                            demo_obs_raw = bytes(item.value)
                            demo_cap_us = u[0]
                if p5_demo_sub.get() and p5_source_sub.get() == "demo":
                    saw_demo_flags = True
                if (
                    saw_demo_flags
                    and len(demo_obs_raw) == 134
                    and int(p5_hb_sub.get()) > 0
                    and int(p5_hb_sub.get()) != live1_hb
                ):
                    demo_hb = int(p5_hb_sub.get())
                    break
                time.sleep(0.02)
            self.assertTrue(saw_demo_flags)
            self.assertEqual(len(demo_obs_raw), 134)

            # 3. Demo server exits; live adapter publishes next frame -> must
            #    re-assert demo=false, replay=false, source="live" with zero lockout!
            stop_proc(demo_overlap_proc)
            _ = p5_obs_sub.readQueue()

            pub_live_once()

            live2_obs_raw = b""
            live2_cap_us = 0
            live2_hb = 0
            bumped_hb = False
            deadline_p5_3 = time.monotonic() + 10.0
            while time.monotonic() < deadline_p5_3:
                for item in p5_obs_sub.readQueue():
                    if len(item.value) == 134:
                        u = struct.unpack(VISION_OBSERVATION_STRUCT_FMT, item.value)
                        if u[21] == 1 and u[22] == 0 and u[0] > live1_cap_us:
                            live2_obs_raw = bytes(item.value)
                            live2_cap_us = u[0]
                hb_now = int(p5_hb_sub.get())
                if len(live2_obs_raw) == 134 and hb_now == demo_hb and not bumped_hb:
                    bumped_hb = True
                    pub_live_once()
                    time.sleep(0.02)
                    continue
                if (
                    len(live2_obs_raw) == 134
                    and hb_now > 0
                    and hb_now != demo_hb
                    and p5_healthy_sub.get()
                    and not p5_demo_sub.get()
                    and not p5_replay_sub.get()
                    and p5_source_sub.get() == "live"
                ):
                    live2_hb = hb_now
                    break
                time.sleep(0.02)

            self.assertEqual(len(live2_obs_raw), 134)
            self.assertGreater(live2_cap_us, live1_cap_us)
            self.assertFalse(p5_demo_sub.get())
            self.assertFalse(p5_replay_sub.get())
            self.assertEqual(p5_source_sub.get(), "live")

            p5_eval = self._run_consumer_eval(
                {
                    "steps": [
                        {
                            "now_us": live1_cap_us + 10_000,
                            "heartbeat": live1_hb,
                            "healthy": True,
                            "demo": False,
                            "replay": False,
                            "source": "live",
                            "observations_hex": [live1_obs_raw.hex()],
                        },
                        {
                            "now_us": demo_cap_us + 10_000,
                            "heartbeat": demo_hb,
                            "healthy": True,
                            "demo": True,
                            "replay": False,
                            "source": "demo",
                            "observations_hex": [demo_obs_raw.hex()],
                        },
                        {
                            "now_us": live2_cap_us + 10_000,
                            "heartbeat": live2_hb,
                            "healthy": bool(p5_healthy_sub.get()),
                            "demo": bool(p5_demo_sub.get()),
                            "replay": bool(p5_replay_sub.get()),
                            "source": p5_source_sub.get(),
                            "observations_hex": [live2_obs_raw.hex()],
                        },
                    ]
                }
            )
            self.assertEqual(p5_eval[0]["accepted"], 1)
            self.assertTrue(p5_eval[0]["live_source"])
            self.assertEqual(p5_eval[1]["accepted"], 0)
            self.assertFalse(p5_eval[1]["live_source"])
            self.assertEqual(p5_eval[2]["accepted"], 1)
            self.assertTrue(p5_eval[2]["live_source"])
            self.assertEqual(p5_eval[2]["total_accepted"], 2)

            # Validate the exact same pyntcore demo-overlap / live-recovery
            # timeline in TheiaLib (rejecting demo by default, recovering live).
            theia_p5_eval = self._run_theialib_eval(
                {
                    "camera_name": "front-left",
                    "steps": [
                        {
                            "now_us": live1_cap_us + 10_000,
                            "heartbeat": live1_hb,
                            "healthy": True,
                            "demo": False,
                            "replay": False,
                            "source": "live",
                            "observations_hex": [live1_obs_raw.hex()],
                            "camera_healthy": True,
                            "camera_observation_hex": live1_obs_raw.hex(),
                        },
                        {
                            "now_us": demo_cap_us + 10_000,
                            "heartbeat": demo_hb,
                            "healthy": True,
                            "demo": True,
                            "replay": False,
                            "source": "demo",
                            "observations_hex": [demo_obs_raw.hex()],
                            "camera_healthy": True,
                            "camera_observation_hex": demo_obs_raw.hex(),
                        },
                        {
                            "now_us": live2_cap_us + 10_000,
                            "heartbeat": live2_hb,
                            "healthy": bool(p5_healthy_sub.get()),
                            "demo": bool(p5_demo_sub.get()),
                            "replay": bool(p5_replay_sub.get()),
                            "source": p5_source_sub.get(),
                            "observations_hex": [live2_obs_raw.hex()],
                            "camera_healthy": True,
                            "camera_observation_hex": live2_obs_raw.hex(),
                        },
                    ],
                }
            )
            self.assertEqual(theia_p5_eval[0]["accepted"], 1)
            self.assertTrue(theia_p5_eval[0]["source_allowed"])
            self.assertTrue(theia_p5_eval[0]["camera_obs_valid"])
            self.assertEqual(theia_p5_eval[1]["accepted"], 0)
            self.assertFalse(theia_p5_eval[1]["source_allowed"])
            self.assertEqual(
                theia_p5_eval[1]["last_rejection_reason"], "disallowed_source"
            )
            self.assertFalse(theia_p5_eval[1]["camera_obs_valid"])
            self.assertEqual(theia_p5_eval[2]["accepted"], 1)
            self.assertTrue(theia_p5_eval[2]["source_allowed"])
            self.assertEqual(theia_p5_eval[2]["total_accepted"], 2)
            self.assertTrue(theia_p5_eval[2]["camera_obs_valid"])

            # 4. Once live adapter also disconnects, non-retained /demo, /replay,
            #    and /source clear back to subscriber defaults cleanly.
            live_proc.stdin.write("quit\n")
            live_proc.stdin.flush()
            live_proc.stdin.close()
            stop_proc(live_proc)
            deadline_p5_4 = time.monotonic() + 3.0
            while time.monotonic() < deadline_p5_4:
                if (
                    not p5_demo_sub.get()
                    and not p5_replay_sub.get()
                    and p5_source_sub.get() == ""
                ):
                    break
                time.sleep(0.02)
            self.assertFalse(p5_demo_sub.get())
            self.assertFalse(p5_replay_sub.get())
            self.assertEqual(p5_source_sub.get(), "")
        finally:
            for p, fhs in procs:
                stop_proc(p, fhs)
            for inst_i in insts:
                ntcore.NetworkTableInstance.destroy(inst_i)
            tmpdir_ctx.cleanup()


if __name__ == "__main__":
    unittest.main()
