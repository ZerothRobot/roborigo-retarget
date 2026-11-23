# Copyright (c) 2026-2027 zh
"""无头重定向任务编排测试。"""

from pathlib import Path
from roborigo_retarget.pipeline import infer_bvh_source_unit
import json
import os
import pickle
import subprocess
import sys
import tempfile
import textwrap
import unittest

import mujoco
import numpy as np
import yaml

from scripts.analyze_retarget_jumps import (
  analyze_arm_limit_reachability,
  analyze_root_heading,
  analyze_root_rotation_steps,
)
from scripts.robot_retarget import RobotRetarget
from scripts.smpl_replay import compute_robot_link_lengths, load_virtual_frames_config


class RetargetTaskTest(unittest.TestCase):

  def test_ik_error_ignores_zero_weight_task_dimensions(self) -> None:
    class WeightedTask:
      cost = np.array([0.0, 1.0])

      def compute_error(self, _configuration: object) -> np.ndarray:
        return np.array([100.0, 2.0])

    retarget = object.__new__(RobotRetarget)
    retarget.configuration = None
    retarget.tasks = [WeightedTask()]
    self.assertEqual(retarget.error(), 2.0)

  def test_bvh_unit_inference_ignores_root_world_offset(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory) / "unit_probe.bvh"
      path.write_text(
        "HIERARCHY\nROOT Hips\n{\n OFFSET 1200 0 900\n"
        " JOINT LeftLeg\n {\n OFFSET 43.5 0 0\n }\n}\nMOTION\nFrames: 1\nFrame Time: 0.033333\n0 0 0\n",
        encoding="utf-8",
      )
      self.assertEqual(infer_bvh_source_unit(path), ("cm", 43.5))
      path.write_text(path.read_text(encoding="utf-8").replace("43.5", "0.435"), encoding="utf-8")
      self.assertEqual(infer_bvh_source_unit(path), ("m", 0.435))
      path.write_text(path.read_text(encoding="utf-8").replace("0.435", "435"), encoding="utf-8")
      self.assertEqual(infer_bvh_source_unit(path), ("mm", 435.0))

  def test_arm_posture_regularizer_only_weights_arm_joints(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      model = root / "robot.xml"
      model.write_text(
        "<mujoco><worldbody><body name=\"base\"><joint name=\"left_arm_pitch_joint\" type=\"hinge\" axis=\"0 1 0\"/><joint name=\"torso_joint\" type=\"hinge\" axis=\"0 0 1\"/><geom type=\"sphere\" size=\"0.1\"/></body></worldbody></mujoco>",
        encoding="utf-8",
      )
      keypoints = root / "keypoints.pkl"
      with keypoints.open("wb") as file:
        pickle.dump({
          "keypoint_names": [],
          "positions": np.zeros((1, 0, 3), dtype=np.float32),
          "quaternions": np.zeros((1, 0, 4), dtype=np.float32),
          "contact_names": [],
          "contact_states": np.zeros((1, 0), dtype=bool),
          "fps": 30.0,
        }, file)
      retarget = RobotRetarget(
        str(model), str(keypoints), {}, render_debug=False, arm_posture_cost=1.0
      )
      self.assertIsNotNone(retarget.arm_posture_task)
      self.assertIn(retarget.arm_posture_task, retarget.tasks)
      arm_dof = int(retarget.model.jnt_dofadr[0])
      torso_dof = int(retarget.model.jnt_dofadr[1])
      self.assertEqual(retarget.arm_posture_task.cost[arm_dof], 1.0)
      self.assertEqual(retarget.arm_posture_task.cost[torso_dof], 0.0)

  def test_mirrored_knee_limits_are_offset_per_side(self) -> None:
    root = Path(__file__).resolve().parents[1]
    config = yaml.safe_load((root / "config/robot/roborigo.yaml").read_text(encoding="utf-8"))
    retarget = RobotRetarget.__new__(RobotRetarget)
    retarget.model = mujoco.MjModel.from_xml_path(str(root / "asset/robot/roborigo/mjcf/roborigo.xml"))
    retarget.joints_limit_offset_degrees = config["joints_limit_offset_degrees"]
    retarget.verbose = False
    retarget._apply_joints_limit_offset()

    def joint_range(name: str) -> tuple[float, float]:
      joint_id = mujoco.mj_name2id(retarget.model, mujoco.mjtObj.mjOBJ_JOINT, name)
      return tuple(float(value) for value in retarget.model.jnt_range[joint_id])

    left_lower, left_upper = joint_range("left_knee_joint")
    right_lower, right_upper = joint_range("right_knee_joint")
    self.assertAlmostEqual(left_lower, 0.1745, places=4)
    self.assertAlmostEqual(left_upper, 1.2217, places=4)
    self.assertAlmostEqual(right_lower, -1.2217, places=4)
    self.assertAlmostEqual(right_upper, -0.1745, places=4)

  def test_roborigo_forearm_tip_is_a_virtual_position_target(self) -> None:
    root = Path(__file__).resolve().parents[1]
    config_path = root / "config/robot/roborigo.yaml"
    mjcf_path = root / "asset/robot/roborigo/mjcf/roborigo.xml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    virtual_frames = load_virtual_frames_config(config_path)
    lengths = compute_robot_link_lengths(config_path, mjcf_path)

    for side in ("left", "right"):
      elbow_name = f"{side}_elbow_pitch_link"
      tip_name = f"{side}_forearm_tip"
      # 前臂远端不是机器人资产里的物理 body，只在运行期作为 site 存在。
      self.assertLess(mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, tip_name), 0)
      self.assertEqual(virtual_frames[tip_name][0], elbow_name)
      self.assertAlmostEqual(float(virtual_frames[tip_name][1][2]), -0.167168, places=6)
      self.assertEqual(config["robot_links"][f"{side}_fore_arm"], [elbow_name, tip_name])
      self.assertEqual(config["ik_match_table"][f"{side}_fore_arm"], [tip_name, 60, 0])
      self.assertAlmostEqual(lengths[f"{side}_fore_arm"], 0.167168, places=6)

  def test_roborigo_elbow_zero_pose_is_not_g1_zero_pose(self) -> None:
    root = Path(__file__).resolve().parents[1]
    virtual_frames = load_virtual_frames_config(root / "config/robot/roborigo.yaml")
    models = {
      "g1": (root / "asset/robot/g1_description/mjcf/g1.xml", "shoulder_roll_link", "elbow_link", "wrist_yaw_link"),
      "roborigo": (root / "asset/robot/roborigo/mjcf/roborigo.xml", "arm_roll_link", "elbow_pitch_link", None),
    }
    included_angles = {}

    for robot, (model_path, shoulder_suffix, elbow_suffix, wrist_suffix) in models.items():
      model = mujoco.MjModel.from_xml_path(str(model_path))
      data = mujoco.MjData(model)
      mujoco.mj_forward(model, data)
      segment_angles = []
      for side in ("left", "right"):
        shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{shoulder_suffix}")
        elbow_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{elbow_suffix}")
        if wrist_suffix is not None:
          tip_position = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_{wrist_suffix}")]
        else:
          parent_name, local_position = virtual_frames[f"{side}_forearm_tip"]
          parent_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, parent_name)
          tip_position = data.xpos[parent_id] + data.xmat[parent_id].reshape(3, 3) @ local_position
        upper = data.xpos[elbow_id] - data.xpos[shoulder_id]
        forearm = tip_position - data.xpos[elbow_id]
        cosine = float(np.dot(upper, forearm) / (np.linalg.norm(upper) * np.linalg.norm(forearm)))
        segment_angles.append(float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))) )
      included_angles[robot] = float(np.mean(segment_angles))

    self.assertAlmostEqual(included_angles["g1"], 81.96, delta=1.0)
    self.assertAlmostEqual(included_angles["roborigo"], 9.57, delta=1.0)
    self.assertGreater(included_angles["g1"] - included_angles["roborigo"], 70.0)

  def test_root_heading_analysis_detects_a_180_degree_mismatch(self) -> None:
    positions = np.zeros((3, 3, 3), dtype=np.float64)
    positions[:, 0, 2] = 0.0
    positions[:, 1] = [0.0, 1.0, 1.0]
    positions[:, 2] = [0.0, -1.0, 1.0]
    heading = np.tile(np.array([0.0, 0.0, 1.0, 0.0]), (3, 1))

    result = analyze_root_heading(
      {"Hips": 0, "LeftShoulder": 1, "RightShoulder": 2}, positions, heading
    )
    self.assertAlmostEqual(result["median_deg"], 180.0, places=5)
    self.assertEqual(result["frames_over_90_deg"], 3)

    rotation_steps = analyze_root_rotation_steps(
      np.asarray([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 0.0]])
    )
    self.assertAlmostEqual(rotation_steps["max_deg"], 180.0, places=5)
    self.assertEqual(rotation_steps["steps_over_90_deg"], 1)

  def test_arm_limit_analysis_reports_unreachable_source_bend(self) -> None:
    root = Path(__file__).resolve().parents[1]
    model = mujoco.MjModel.from_xml_path(str(root / "asset/robot/roborigo/mjcf/roborigo.xml"))
    source_names = ["LeftArm", "LeftForeArm", "LeftHand", "RightArm", "RightForeArm", "RightHand"]
    positions = np.zeros((4, len(source_names), 3), dtype=np.float64)
    for frame in range(len(positions)):
      for offset, side in ((0, "left"), (3, "right")):
        positions[frame, offset] = [0.0, 0.0, 1.0]
        positions[frame, offset + 1] = [0.0, 0.129, 1.0]
        positions[frame, offset + 2] = [0.167 * np.sin(np.radians(120)), 0.129 - 0.167 * 0.5, 1.0]
        if side == "right":
          positions[frame, offset + 1:offset + 3, 1] *= -1.0
    robot_motion = np.tile(model.qpos0, (len(positions), 1))
    virtual_frames = load_virtual_frames_config(root / "config/robot/roborigo.yaml")

    result = analyze_arm_limit_reachability(source_names, positions, robot_motion, model, virtual_frames)

    self.assertGreater(result["left"]["source_frames_above_target_range"], 0)
    self.assertGreater(result["right"]["source_frames_above_target_range"], 0)
    self.assertAlmostEqual(result["left"]["target_reachable_included_angle_max_deg"], 95.46, delta=0.2)

  def test_runner_executes_replay_retarget_metrics_and_writes_report(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      retarget = root / "roborigo-retarget"
      (retarget / ".venv/bin").mkdir(parents=True)
      os.symlink(sys.executable, retarget / ".venv/bin/python")
      (retarget / "config/robot").mkdir(parents=True)
      (retarget / "config/skeleton").mkdir(parents=True)
      (retarget / "asset/robot/roborigo/mjcf").mkdir(parents=True)
      (retarget / "asset/robot/roborigo/mjcf/roborigo.xml").write_text("<mujoco model=\"roborigo\"/>", encoding="utf-8")
      (retarget / "config/robot/g1.yaml").write_text(
        'robot_xml_path: "asset/robot/roborigo/mjcf/roborigo.xml"\n'
        "robot_links: {left_hip: [base_link, left_thigh_roll_link]}\n",
        encoding="utf-8",
      )
      (retarget / "config/robot/roborigo.yaml").write_text(
        'robot_xml_path: "asset/robot/roborigo/mjcf/roborigo.xml"\n'
        "robot_links: {left_hip: [base_link, left_thigh_roll_link]}\n"
        "ik_match_table: {hips_mean: [base_link, 10, 0]}\n",
        encoding="utf-8",
      )
      (retarget / "config/skeleton/skeleton.yaml").write_text("", encoding="utf-8")
      (retarget / "scripts").mkdir()
      (retarget / "tool").mkdir()
      (retarget / "scripts/robot_replay.py").write_text(textwrap.dedent('''
        import argparse
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--no-viewer", action="store_true")
        parser.add_argument("--motion-file")
        parser.add_argument("--source-robot-config")
        parser.add_argument("--target-robot-config")
        parser.add_argument("--fps")
        parser.add_argument("--output-path")
        args = parser.parse_args()
        Path(args.output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output_path).write_bytes(b"keypoints")
      '''), encoding="utf-8")
      (retarget / "scripts/robot_retarget.py").write_text(textwrap.dedent('''
        import argparse
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--config")
        parser.add_argument("--keypoints-name")
        parser.add_argument("--posture-profile")
        parser.add_argument("--no-render-debug", action="store_true")
        args = parser.parse_args()
        output = Path("output_data/robot_motion") / f"{args.keypoints_name}_roborigo.csv"
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text("0,0,0\\n", encoding="utf-8")
      '''), encoding="utf-8")
      (retarget / "tool/motion_metrics.py").write_text(textwrap.dedent('''
        import argparse, json
        from pathlib import Path
        parser = argparse.ArgumentParser()
        parser.add_argument("--motion")
        parser.add_argument("--robots", nargs="+")
        parser.add_argument("--json", type=Path)
        args = parser.parse_args()
        args.json.write_text(json.dumps([{"nan_frames": 0, "ik_pos_err_m::ALL": 0.01}]), encoding="utf-8")
      '''), encoding="utf-8")
      source = root / "walk.csv"
      source.write_text("0,0,0,0,0,0,1,0\n", encoding="utf-8")
      report = root / "report.json"
      runner = Path(__file__).parents[1] / "scripts/retarget_task.py"
      result = subprocess.run([sys.executable, str(runner), "--retarget-root", str(retarget), "--source", str(source), "--source-type", "robot", "--report", str(report)], capture_output=True, text=True, check=False)
      self.assertEqual(result.returncode, 0, result.stderr)
      data = json.loads(report.read_text(encoding="utf-8"))
      self.assertEqual(data["status"], "succeeded")
      self.assertEqual([stage["name"] for stage in data["stages"]], ["replay", "retarget", "metrics"])
      self.assertEqual(data["metrics"][0]["nan_frames"], 0)
      self.assertTrue(data["target_model"].endswith("roborigo.xml"))
      self.assertTrue((retarget / "output_data/robot_motion/walk_from_g1_roborigo.csv").is_file())
      preview_report = root / "preview-report.json"
      preview_result = subprocess.run(
        [sys.executable, str(runner), "--retarget-root", str(retarget), "--source", str(source), "--source-type", "robot", "--name", "preview_only", "--prepare-only", "--report", str(preview_report)],
        capture_output=True,
        text=True,
        check=False,
      )
      self.assertEqual(preview_result.returncode, 0, preview_result.stderr)
      preview_data = json.loads(preview_report.read_text(encoding="utf-8"))
      self.assertEqual(preview_data["status"], "prepared")
      self.assertEqual([stage["name"] for stage in preview_data["stages"]], ["replay"])


if __name__ == "__main__":
  unittest.main()
