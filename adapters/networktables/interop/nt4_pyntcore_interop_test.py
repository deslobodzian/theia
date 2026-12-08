"""Real pyntcore (WPILib ntcore) interop test against vision_server --demo."""

import math
import os
import socket
import struct
import subprocess
import tempfile
import time
import unittest

import ntcore
from python.runfiles import Runfiles


EXPECTED_VISION_OBSERVATION_SCHEMA = (
    "int64 capture_time_us;double pose_x_m;double pose_y_m;double pose_z_m;"
    "double pose_qw;double pose_qx;double pose_qy;double pose_qz;"
    "double std_x_m;double std_y_m;double std_yaw_rad;double ambiguity;"
    "int32 tag_count;int32 tag_ids[8];bool valid"
)
VISION_OBSERVATION_STRUCT_FMT = "<q7d3ddi8iB"
assert struct.calcsize(VISION_OBSERVATION_STRUCT_FMT) == 133


def pick_unused_tcp_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class Nt4PyntcoreInteropTest(unittest.TestCase):
    def test_vision_server_publishes_vision_observation_and_legacy_topics(self) -> None:
        rf = Runfiles.Create()
        self.assertIsNotNone(rf)
        rel_bin = os.environ["VISION_SERVER_BIN"]
        server_bin = rf.Rlocation(rel_bin)
        self.assertTrue(server_bin and os.path.exists(server_bin), f"Missing binary: {server_bin}")

        nt_port = pick_unused_tcp_port()
        inst = ntcore.NetworkTableInstance.create()
        proc = None
        tmpdir_ctx = tempfile.TemporaryDirectory()
        try:
            tmpdir = tmpdir_ctx.name
            persist_file = os.path.join(tmpdir, "nt4_persist.json")
            # port3 = 0 disables NT3; port4 = nt_port starts real NT4 server.
            inst.startServer(persist_file, "127.0.0.1", 0, nt_port)

            # Publish Rotation2d struct schema + gyro heading via real pyntcore.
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
                "struct:VisionObservation", b"", ntcore.PubSubOptions(pollStorage=8)
            )
            hb_sub = inst.getIntegerTopic("/vision/heartbeat").subscribe(0)
            layout_hash_sub = inst.getStringTopic("/vision/field_layout_hash").subscribe("")
            layout_ver_sub = inst.getStringTopic("/vision/field_layout_version").subscribe("")
            healthy_sub = inst.getBooleanTopic("/vision/healthy").subscribe(False)

            has_target_sub = inst.getBooleanTopic("/vision/fused/has_target").subscribe(False)
            pose3d_sub = inst.getRawTopic("/vision/fused/pose3d").subscribe(
                "struct:Pose3d", b""
            )
            pose2d_sub = inst.getRawTopic("/vision/fused/pose2d").subscribe(
                "struct:Pose2d", b""
            )
            stddevs_sub = inst.getDoubleArrayTopic("/vision/fused/stddevs").subscribe([])
            contrib_sub = inst.getStringArrayTopic(
                "/vision/fused/contributing_cameras"
            ).subscribe([])

            cmd = [
                server_bin,
                "--demo",
                "--port",
                "0",
                "--no-load-config",
                "--config",
                os.path.join(tmpdir, "vision_config.json"),
                "--record-dir",
                os.path.join(tmpdir, "recordings"),
                "--nt-host",
                "127.0.0.1",
                "--nt-port",
                str(nt_port),
            ]
            proc = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            deadline = time.monotonic() + 15.0
            first_hb = None
            advancing_hb = None
            decoded_obs = None
            schema_bytes = b""

            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    out, err = proc.communicate()
                    self.fail(
                        f"vision_server exited early with {proc.returncode}:\nSTDOUT:\n{out}\nSTDERR:\n{err}"
                    )

                gyro_pub.set(struct.pack("<d", 0.0))
                inst.flush()

                schema_bytes = schema_sub.get()
                hb = hb_sub.get()
                if hb > 0:
                    if first_hb is None:
                        first_hb = hb
                    elif hb > first_hb:
                        advancing_hb = hb

                obs_bytes = obs_sub.get()
                if len(obs_bytes) == 133:
                    unpacked = struct.unpack(VISION_OBSERVATION_STRUCT_FMT, obs_bytes)
                    if unpacked[-1] == 1:
                        decoded_obs = unpacked

                if (
                    schema_bytes == EXPECTED_VISION_OBSERVATION_SCHEMA.encode("utf-8")
                    and advancing_hb is not None
                    and decoded_obs is not None
                    and healthy_sub.get()
                    and len(layout_hash_sub.get()) == 16
                    and len(layout_ver_sub.get()) > 0
                    and has_target_sub.get()
                    and len(pose3d_sub.get()) == 56
                    and len(pose2d_sub.get()) == 24
                    and len(stddevs_sub.get()) == 3
                    and len(contrib_sub.get()) >= 1
                ):
                    break

                time.sleep(0.05)

            self.assertEqual(
                schema_bytes.decode("utf-8", errors="replace"),
                EXPECTED_VISION_OBSERVATION_SCHEMA,
            )
            self.assertTrue(healthy_sub.get())
            self.assertIsNotNone(first_hb)
            self.assertIsNotNone(advancing_hb)
            self.assertGreater(advancing_hb, first_hb)

            lhash = layout_hash_sub.get()
            self.assertEqual(len(lhash), 16)
            int(lhash, 16)  # valid lowercase hex
            self.assertTrue(len(layout_ver_sub.get()) > 0)

            self.assertIsNotNone(decoded_obs)
            cap_us = decoded_obs[0]
            pose_xyzq = decoded_obs[1:8]
            stddevs = decoded_obs[8:11]
            ambiguity = decoded_obs[11]
            tag_count = decoded_obs[12]
            tag_ids = decoded_obs[13:21]
            valid = decoded_obs[21]

            self.assertGreater(cap_us, 0)
            self.assertEqual(valid, 1)
            self.assertGreaterEqual(tag_count, 1)
            self.assertTrue(all(math.isfinite(v) for v in pose_xyzq))
            self.assertTrue(all(math.isfinite(s) and s > 0.0 for s in stddevs))
            self.assertTrue(math.isfinite(ambiguity) and ambiguity >= 0.0)
            self.assertGreaterEqual(tag_ids[0], 0)

            # Verify legacy topics are also populated cleanly.
            self.assertTrue(has_target_sub.get())
            self.assertEqual(len(pose3d_sub.get()), 56)
            self.assertEqual(len(pose2d_sub.get()), 24)
            self.assertEqual(len(stddevs_sub.get()), 3)
            self.assertGreaterEqual(len(contrib_sub.get()), 1)

            self.assertEqual(
                inst.getTopic("/vision/fused/observation").getTypeString(),
                "struct:VisionObservation",
            )
        finally:
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            ntcore.NetworkTableInstance.destroy(inst)
            tmpdir_ctx.cleanup()


if __name__ == "__main__":
    unittest.main()
