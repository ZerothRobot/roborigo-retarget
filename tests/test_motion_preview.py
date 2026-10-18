# Copyright (c) 2026-2027 zh
"""动作发现、检查与 Web 预览 payload 测试。"""

from pathlib import Path
import json
import math
import tempfile
import unittest

from origo_retarget.motion import discover_sources, validate_source
from origo_retarget.preview import build_payload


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
    (root / "origo-description/config").mkdir(parents=True)
    (root / "origo-description/config/joints.yaml").write_text(JOINTS, encoding="utf-8")
    (root / "origo-retarget/output_data/robot_motion").mkdir(parents=True)
    return root

  def test_discover_sources_lists_csv_and_npz(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = Path(directory)
      dataset = workspace / "origo-retarget/dataset/robot"
      dataset.mkdir(parents=True)
      (dataset / "walk.csv").write_text("0,0,0,0,0,0,1,0\n", encoding="utf-8")
      (dataset / "run.npz").write_bytes(b"")
      data = discover_sources(workspace)
      self.assertEqual(data["counts"], {"total": 2, "csv": 1, "npz": 1})
      self.assertEqual([item["name"] for item in data["files"]], ["run.npz", "walk.csv"])

  def test_smplx_model_is_rejected_as_motion(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = self._workspace(Path(directory))
      model = workspace / "origo-retarget/asset/smplx/SMPLX_NEUTRAL.npz"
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

  def test_payload_reports_nan_and_limit_frames(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = self._workspace(Path(directory))
      motion = workspace / "origo-retarget/output_data/robot_motion/walk_origo.csv"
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
      motion = workspace / "origo-retarget/output_data/robot_motion/walk_origo.csv"
      rows = [f"0,0,0.3,0,0,0,1,0,{index / 10}\n" for index in range(101)]
      motion.write_text("".join(rows), encoding="utf-8")
      payload = build_payload(workspace, motion, fps=30, max_frames=10)
      self.assertEqual(payload["frame_count"], 101)
      self.assertEqual(payload["sampled_count"], 10)
      self.assertEqual(payload["frames"][-1]["index"], 100)

  def test_payload_full_frames_when_max_zero(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = self._workspace(Path(directory))
      motion = workspace / "origo-retarget/output_data/robot_motion/walk_origo.csv"
      rows = [f"0,0,0.3,0,0,0,1,0,{index / 10}\n" for index in range(101)]
      motion.write_text("".join(rows), encoding="utf-8")
      payload = build_payload(workspace, motion, fps=30, max_frames=0)
      self.assertEqual(payload["sampled_count"], 101)
      self.assertEqual(payload["sample_step"], 1)
      self.assertEqual(payload["frames"][-1]["index"], 100)

  def test_metrics_selects_matching_robot(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      workspace = self._workspace(Path(directory))
      motion = workspace / "origo-retarget/output_data/robot_motion/walk_origo.csv"
      motion.write_text("0,0,0.3,0,0,0,1,0,0\n", encoding="utf-8")
      metrics = Path(directory) / "metrics.json"
      metrics.write_text(json.dumps([{"robot": "g1", "value": 1}, {"robot": "origo", "value": 2}]), encoding="utf-8")
      payload = build_payload(workspace, motion, fps=30, metrics_path=metrics)
      self.assertEqual(payload["metrics"]["value"], 2)


if __name__ == "__main__":
  unittest.main()
