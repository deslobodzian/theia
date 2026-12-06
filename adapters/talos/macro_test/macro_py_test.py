"""Verifies talos_vision_cameras Python consumers avoid the `vision` package split."""

import unittest

from vision import VisionStatus
from vision_topics import topics


class TalosVisionMacroPyTest(unittest.TestCase):
    def test_vision_status_and_topics_import_together(self) -> None:
        self.assertEqual(
            topics.FRONT_LEFT_CAMERA_STATE,
            "/front_left_camera/state",
        )
        self.assertEqual(
            topics.FRONT_LEFT_CAMERA_STATUS,
            "/front_left_camera/status",
        )
        self.assertEqual(
            topics.FRONT_RIGHT_CAMERA_STATE,
            "/front_right_camera/state",
        )
        self.assertEqual(
            topics.FRONT_RIGHT_CAMERA_STATUS,
            "/front_right_camera/status",
        )
        self.assertTrue(hasattr(VisionStatus, "VisionStatus"))
        self.assertEqual(
            VisionStatus.VisionStatus.TALOS_SCHEMA_NAME,
            "vision.VisionStatus",
        )


if __name__ == "__main__":
    unittest.main()
