# Copyright (c) 2026-2027 zh
"""动作发现、检查与 Web 预览 payload 测试。"""

from pathlib import Path
import json
import math
import pickle
import tempfile
import unittest

import numpy as np

from roborigo_retarget.motion import discover_sources, validate_source
from roborigo_retarget.preview import build_payload, build_source_preview_payload


JOINTS = '''joints:
  - name: left_hip
    axis: [0, 1, 0]
    lower: -1.0
    upper: 1.0
  - name: left_knee
    axis: [0, 1, 0]
    lower: 0.0
    upper: 2.0

initial_state:
  left_hip: 0.0
  left_knee: 0.0
'''


class MotionPreviewTest(unittest.TestCase):
  def _workspace(self, root: Path) -> Path:
    (root / "roborigo-description/config").mkdir(parents=True)
    (root / "roborigo-description/config/joints.yaml").write_text(JOINTS, encoding="utf-8")
    (root / "roborigo-retarget/output_data/robot_motion").mkdir(parents=True)
    return root

  def test_discover_sources_lists_csv_and_npz(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = Path(directory)
      dataset = workspace / "roborigo-retarget/dataset/robot"
      dataset.mkdir(parents=True)
      (dataset / "walk.csv").write_text("0,0,0,0,0,0,1,0\n", encoding="utf-8")
      (dataset / "run.npz").write_bytes(b"")
      data = discover_sources(workspace)
      self.assertEqual(data["counts"], {"total": 2, "csv": 1, "npz": 1, "bvh": 0, "glb": 0})
      self.assertEqual([item["name"] for item in data["files"]], ["run.npz", "walk.csv"])



  def test_unified_skeleton_npz_is_validated_as_human_motion(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = self._workspace(Path(directory))
      motion = workspace / "human_motion.npz"
      np.savez(
        motion,
        bone_names=np.array(["Hips", "LeftUpLeg"]),
        positions=np.zeros((4, 2, 3), dtype=np.float32),
        quaternions=np.tile(np.array([0, 0, 0, 1], dtype=np.float32), (4, 2, 1)),
        framerate=np.array(30.0),
        up_axis=np.array("Z"),
      )
      result = validate_source(motion, "smplx", workspace)
      self.assertTrue(result["ok"], result["reason"])
      self.assertEqual(result["frame_count"], 4)
      self.assertIn("统一骨架", result["reason"])

  def test_bvh_and_animated_glb_are_validated(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      root = self._workspace(Path(directory))
      bvh = root / "walk.bvh"
      bvh.write_text(
        "HIERARCHY\nROOT Hips { OFFSET 0 0 0 CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation }\n"
        "MOTION\nFrames: 2\nFrame Time: 0.0333333\n0 0 0 0 0 0\n0 0 0 0 0 0\n",
        encoding="utf-8",
      )
      glb = root / "walk.glb"
      import struct
      import json as json_module
      document = json_module.dumps({"animations": [{"channels": []}], "skins": [{"joints": [0]}]}).encode()
      document += b" " * ((4 - len(document) % 4) % 4)
      glb.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(document)) + struct.pack("<II", len(document), 0x4E4F534A) + document)
      self.assertTrue(validate_source(bvh, "bvh", root)["ok"])
      self.assertTrue(validate_source(glb, "glb", root)["ok"])
      self.assertEqual(validate_source(bvh, "bvh", root)["frame_count"], 2)

  def test_smplx_model_is_rejected_as_motion(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = self._workspace(Path(directory))
      model = workspace / "roborigo-retarget/asset/smplx/SMPLX_NEUTRAL.npz"
      model.parent.mkdir(parents=True)
      import zipfile
      with zipfile.ZipFile(model, "w") as archive:
        archive.writestr("shapedirs.npy", b"")
        archive.writestr("posedirs.npy", b"")
        archive.writestr("v_template.npy", b"")
      result = validate_source(model, "smplx", workspace)
      self.assertFalse(result["ok"])
      self.assertIn("人体模型", result["reason"])

  def test_robot_csv_is_valid_source(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = self._workspace(Path(directory))
      motion = workspace / "walk.csv"
      motion.write_text("0,0,0,0,0,0,1,0\n", encoding="utf-8")
      result = validate_source(motion, "robot", workspace)
      self.assertTrue(result["ok"])
      self.assertEqual(result["frame_count"], 1)


  def test_source_preview_pairs_human_tracks_with_static_robot_frames(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = self._workspace(Path(directory))
      keypoints = workspace / "roborigo-retarget/output_data/keypoints/roborigo/source_keypoints.pkl"
      keypoints.parent.mkdir(parents=True, exist_ok=True)
      positions = np.zeros((5, 3, 3), dtype=np.float32)
      positions[:, 0, 2] = 0.4
      positions[:, 1, 0] = -0.1
      positions[:, 2, 0] = 0.1
      positions[:, 2, 2] = 0.8
      with keypoints.open("wb") as file:
        pickle.dump({"keypoint_names": ["hips_mean", "left_arm", "right_arm"], "positions": positions, "contact_names": ["left_foot"], "contact_states": np.zeros((5, 1), dtype=bool)}, file)
      payload = build_source_preview_payload(workspace, keypoints, max_frames=3)
      self.assertEqual(payload["kind"], "roborigo_human_source_preview")
      self.assertEqual(payload["frame_count"], 5)
      self.assertEqual(payload["sampled_count"], 3)
      self.assertEqual(payload["frames"][-1]["index"], 4)
      self.assertEqual(payload["frames"][0]["joints"], [0.0, 0.0])
      self.assertEqual(payload["source"]["contact_names"], ["left_foot"])
      self.assertAlmostEqual(min(point[2] for point in payload["source"]["frames"][0]["positions"]), 0.02)

  def test_payload_reports_nan_and_limit_frames(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = self._workspace(Path(directory))
      motion = workspace / "roborigo-retarget/output_data/robot_motion/walk_roborigo.csv"
      motion.write_text(
        "0,0,0.3,0,0,0,1,0,0\n"
        "0,0,0.3,0,0,0,1,0,2.5\n"
        "0,0,0.3,0,0,0,1,0.2," + str(math.nan) + "\n",
        encoding="utf-8",
      )
      payload = build_payload(workspace, motion, fps=30, max_frames=10)
      self.assertEqual(payload["frame_count"], 3)
      self.assertEqual(payload["sampled_count"], 3)
      self.assertEqual(payload["joint_names"], ["left_hip", "left_knee"])
      self.assertEqual(payload["issues"]["limit_violation_count"], 1)
      self.assertEqual(payload["issues"]["nan_frame_count"], 1)
      self.assertEqual(payload["frames"][1]["root_pos"], [0.0, 0.0, 0.3])
      self.assertEqual(payload["frames"][1]["joints"], [0.0, 2.5])

  def test_payload_downsample_keeps_last_frame(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = self._workspace(Path(directory))
      motion = workspace / "roborigo-retarget/output_data/robot_motion/walk_roborigo.csv"
      rows = [f"0,0,0.3,0,0,0,1,0,{index / 10}\n" for index in range(101)]
      motion.write_text("".join(rows), encoding="utf-8")
      payload = build_payload(workspace, motion, fps=30, max_frames=10)
      self.assertEqual(payload["frame_count"], 101)
      self.assertEqual(payload["sampled_count"], 10)
      self.assertEqual(payload["frames"][-1]["index"], 100)

  def test_payload_full_frames_when_max_zero(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = self._workspace(Path(directory))
      motion = workspace / "roborigo-retarget/output_data/robot_motion/walk_roborigo.csv"
      rows = [f"0,0,0.3,0,0,0,1,0,{index / 10}\n" for index in range(101)]
      motion.write_text("".join(rows), encoding="utf-8")
      payload = build_payload(workspace, motion, fps=30, max_frames=0)
      self.assertEqual(payload["sampled_count"], 101)
      self.assertEqual(payload["sample_step"], 1)
      self.assertEqual(payload["frames"][-1]["index"], 100)

  def test_metrics_selects_matching_robot(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = self._workspace(Path(directory))
      motion = workspace / "roborigo-retarget/output_data/robot_motion/walk_roborigo.csv"
      motion.write_text("0,0,0.3,0,0,0,1,0,0\n", encoding="utf-8")
      metrics = Path(directory) / "metrics.json"
      metrics.write_text(json.dumps([{"robot": "g1", "value": 1}, {"robot": "roborigo", "value": 2}]), encoding="utf-8")
      payload = build_payload(workspace, motion, fps=30, metrics_path=metrics)
      self.assertEqual(payload["metrics"]["value"], 2)


if __name__ == "__main__":
  unittest.main()
