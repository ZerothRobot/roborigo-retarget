# Copyright (c) 2026-2027 zh
"""人体关键点自动姿态校准测试。"""

from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from scripts.smpl_replay import REPLAY_BODY_NAMES, align_unified_motion_heading, calibrate_keypoint_orientations, select_auto_reference_frame


class AutomaticCalibrationTest(unittest.TestCase):
  def test_reference_frame_is_selected_from_low_motion_interval(self) -> None:
    positions = np.zeros((8, 2, 3), dtype=np.float32)
    positions[:, 0, 0] = [0, 1, 2, 2, 2, 2, 3, 4]
    positions[:, 1, 0] = positions[:, 0, 0]
    quaternions = np.zeros((8, 2, 4), dtype=np.float32)
    quaternions[..., 0] = 1.0
    frame, details = select_auto_reference_frame(positions, quaternions, 10.0)
    self.assertIn(frame, {2, 3, 4})
    self.assertEqual(details["window_frames"], 3)


  def test_heading_alignment_maps_source_lateral_axis_to_robot_lateral_axis(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      robot = root / "robot.xml"
      robot.write_text(
        '<mujoco><worldbody><body name="base_link"><body name="left_body" pos="-1 0 0"/>'
        '<body name="right_body" pos="1 0 0"/></body></worldbody></mujoco>',
        encoding="utf-8",
      )
      config = root / "robot.yaml"
      config.write_text(
        "robot_links:\n  left_shoulder: [base_link, left_body]\n  right_shoulder: [base_link, right_body]\n",
        encoding="utf-8",
      )
      names = REPLAY_BODY_NAMES
      positions = np.zeros((2, len(names), 3), dtype=np.float32)
      positions[:, names.index("hips_mean"), 0] = 1.0
      positions[:, names.index("left_shoulder"), 1] = -1.0
      positions[:, names.index("right_shoulder"), 1] = 1.0
      quaternions = np.zeros((2, len(names), 4), dtype=np.float32)
      quaternions[..., 0] = 1.0
      aligned_positions, aligned_quaternions, report = align_unified_motion_heading(
        positions, quaternions, config, robot, 30.0
      )
      np.testing.assert_allclose(
        aligned_positions[:, names.index("hips_mean"), :2],
        np.array([[0.0, -1.0], [0.0, -1.0]], dtype=np.float32),
        atol=1e-6,
      )
      np.testing.assert_allclose(report["robot_lateral_xy"], [1.0, 0.0], atol=1e-6)
      self.assertAlmostEqual(report["yaw_alignment_deg"], -90.0, places=5)
      self.assertAlmostEqual(abs(float(aligned_quaternions[0, 0, 3])), np.sqrt(0.5), places=5)

  def test_reference_pose_is_automatically_aligned_to_robot_zero_pose(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      robot = root / "robot.xml"
      target = Rotation.from_euler("y", 27.0, degrees=True).as_quat()
      robot.write_text(
        '<mujoco><worldbody><body name="base_link" quat="'
        + " ".join(str(value) for value in target[[3, 0, 1, 2]])
        + '"/></worldbody></mujoco>',
        encoding="utf-8",
      )
      config = root / "robot.yaml"
      config.write_text('ik_match_table: {hips_mean: [base_link, 10, 1]}\n', encoding="utf-8")
      source = Rotation.from_euler("x", 71.0, degrees=True).as_quat()
      quaternions = np.tile(source[[3, 0, 1, 2]], (5, 1, 1)).astype(np.float32)
      positions = np.zeros((5, 1, 3), dtype=np.float32)
      calibrated, report = calibrate_keypoint_orientations(
        positions,
        quaternions,
        ["hips_mean"],
        30.0,
        config,
        robot,
      )
      reference = report["reference_frame"]
      calibrated_xyzw = calibrated[reference, 0, [1, 2, 3, 0]]
      residual = (Rotation.from_quat(calibrated_xyzw).inv() * Rotation.from_quat(target)).magnitude()
      self.assertLess(residual, 1e-6)
      self.assertGreater(report["mean_orientation_error_before_rad"], 0.5)
      self.assertLess(report["mean_orientation_error_after_rad"], 1e-6)
      self.assertEqual(report["calibrated_keypoints"], ["hips_mean"])


if __name__ == "__main__":
  unittest.main()
