# Copyright (c) 2026-2027 zh
"""机器人配置结构校验测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from roborigo_retarget.config import validate_robot_config


class RobotConfigValidationTest(unittest.TestCase):
  def _write(self, root: Path, text: str) -> Path:
    path = root / "robot.yaml"
    path.write_text(text, encoding="utf-8")
    return path

  def test_valid_target_config_passes(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      path = self._write(Path(directory), (
        'robot_xml_path: "asset/robot/roborigo/mjcf/roborigo.xml"\n'
        "robot_links: {left_hip: [base_link, left_thigh_roll_link]}\n"
        "ik_match_table: {hips_mean: [base_link, 10, 0]}\n"
        "virtual_frames: {left_forearm_tip: {parent: left_elbow_pitch_link, pos: [0, 0, -0.167]}}\n"
        "posture_cost: {_arm_: 10.0}\n"
        "posture_cost_by_source: {bvh: {thigh_yaw_joint: 5.0}}\n"
        "posture_target_joint_map_by_source: {e1: {torso_joint: waist_yaw_joint, left_elbow_pitch_joint: {source: left_elbow_joint, scale: 1.0}}}\n"
        "ik_orientation_cost_by_source: {e1: {hips_mean: 8.0}}\n"
      ))
      result = validate_robot_config(path, role="target")
      self.assertTrue(result["ok"], result["errors"])

  def test_unknown_key_and_bad_entry_fail(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      path = self._write(Path(directory), (
        'robot_xml_path: "asset/robot/roborigo/mjcf/roborigo.xml"\n'
        "unexpected_field: 1\n"
        "robot_links: {left_hip: [base_link]}\n"
        "ik_match_table: {hips_mean: [base_link, 10]}\n"
      ))
      result = validate_robot_config(path, role="target")
      self.assertFalse(result["ok"])
      self.assertTrue(any("未知顶层字段" in error for error in result["errors"]))
      self.assertTrue(any("left_hip" in error for error in result["errors"]))
      self.assertTrue(any("hips_mean" in error for error in result["errors"]))

  def test_target_contact_parameters_warn(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      path = self._write(Path(directory), (
        'robot_xml_path: "asset/robot/roborigo/mjcf/roborigo.xml"\n'
        "robot_links: {left_hip: [base_link, left_thigh_roll_link]}\n"
        "ik_match_table: {hips_mean: [base_link, 10, 0]}\n"
        "contact_vel_threshold: 0.5\n"
      ))
      result = validate_robot_config(path, role="target")
      self.assertTrue(result["ok"], result["errors"])
      self.assertTrue(any("contact_vel_threshold" in warning for warning in result["warnings"]))

  def test_contact_frames_and_collision_constraints_validate(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      path = self._write(Path(directory), (
        'robot_xml_path: "asset/robot/roborigo/mjcf/roborigo.xml"\n'
        "robot_links: {left_hip: [base_link, left_thigh_roll_link]}\n"
        "ik_match_table: {hips_mean: [base_link, 10, 0]}\n"
        "contact_frame_targets: {left_hand: {frame: left_forearm_tip, frame_type: site, source_keypoint: left_hand, position_cost: 80}}\n"
        "ik_max_joint_step_degrees: {knee_joint: 8}\n"
        "ik_max_root_step: {joint: root, translation_m: 0.06, rotation_deg: 10}\n"
        "ik_temporal_posture_cost: 0.5\n"
        "collision_avoidance: {enabled: true, ground_margin_m: 0, self_margin_m: 0, activation_distance_m: 0.05, gain: 0.85}\n"
        "ground_clearance_postprocess: false\n"
      ))
      result = validate_robot_config(path, role="target")
      self.assertTrue(result["ok"], result["errors"])


if __name__ == "__main__":
  unittest.main()
