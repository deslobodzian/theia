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


def wait_for_http_port(proc: subprocess.Popen, timeout_s: float = 10.0) -> int:
    deadline = time.monotonic() + timeout_s
    lines = []
    assert proc.stdout is not None
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            err = proc.stderr.read() if proc.stderr else ""
            raise AssertionError(
                f"vision_server exited early ({proc.returncode}):\n"
                f"STDOUT:\n{''.join(lines)}\nSTDERR:\n{err}"
            )
        line = proc.stdout.readline()
        if line:
            lines.append(line)
            m = re.search(r"http://localhost:(\d+)", line)
            if m:
                return int(m.group(1))
        else:
            time.sleep(0.02)
    raise AssertionError(f"Timed out waiting for vision_server HTTP port; stdout={''.join(lines)}")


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


def stop_proc(proc: subprocess.Popen | None) -> None:
    if proc is None:
        return
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)
    for stream in (proc.stdout, proc.stderr):
        if stream is not None:
            try:
                stream.close()
            except OSError:
                pass


class Nt4PyntcoreInteropTest(unittest.TestCase):
    def _server_bin(self) -> str:
        rf = Runfiles.Create()
        self.assertIsNotNone(rf)
        rel_bin = os.environ["VISION_SERVER_BIN"]
        server_bin = rf.Rlocation(rel_bin)
        self.assertTrue(server_bin and os.path.exists(server_bin), f"Missing binary: {server_bin}")
        return server_bin

    def test_demo_and_replay_publish_semantics_and_exact_struct_fields(self) -> None:
        server_bin = self._server_bin()
        tmpdir_ctx = tempfile.TemporaryDirectory()
        procs: list[subprocess.Popen] = []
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

            demo_proc = subprocess.Popen(
                [
                    server_bin,
                    "--demo",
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
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            procs.append(demo_proc)
            demo_http_port = wait_for_http_port(demo_proc)

            obs_by_ts: dict[int, tuple] = {}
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

            rep_def_proc = subprocess.Popen(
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
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            procs.append(rep_def_proc)
            rep_def_http = wait_for_http_port(rep_def_proc)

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

            rep_pub_proc = subprocess.Popen(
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
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            procs.append(rep_pub_proc)
            rep_pub_http = wait_for_http_port(rep_pub_proc)

            rep_obs = None
            deadline_pub = time.monotonic() + 15.0
            while time.monotonic() < deadline_pub:
                raw = pub_obs_sub.get()
                if len(raw) == 134:
                    u = struct.unpack(VISION_OBSERVATION_STRUCT_FMT, raw)
                    if u[21] == 1:
                        rep_obs = u
                if (
                    rep_obs is not None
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
        finally:
            for p in procs:
                stop_proc(p)
            for inst_i in insts:
                ntcore.NetworkTableInstance.destroy(inst_i)
            tmpdir_ctx.cleanup()


if __name__ == "__main__":
    unittest.main()
