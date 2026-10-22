# Copyright (c) 2026-2027 zh
"""重定向质量门禁测试。"""

from __future__ import annotations

import json
import pickle
import tempfile
import unittest
from pathlib import Path

from scripts.check_regression import check_report


class RegressionGateTest(unittest.TestCase):
  def _write(self, root: Path, metrics: dict, status: str = "succeeded", **extra: object) -> Path:
    path = root / "report.json"
    path.write_text(json.dumps({"status": status, "metrics": [metrics], **extra}), encoding="utf-8")
    return path

  def _metrics(self, **extra: object) -> dict:
    metrics = {
      "num_frames": 10,
      "nan_frames": 0,
      "joint_limit_violations": 0,
      "ik_pos_err_m::ALL": 0.02,
      "ik_rot_err_deg::ALL": 10.0,
      "contact_sole_mean_m::left": 0.008,
      "contact_sole_mean_m::right": 0.006,
    }
    metrics.update(extra)
    return metrics

  def test_good_report_passes(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      path = self._write(Path(directory), self._metrics())
      result = check_report(path, max_pos_err=0.05, max_rot_err=20.0, max_contact_float=0.03)
      self.assertTrue(result["ok"], result["failures"])

  def test_failures_are_reported(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      path = self._write(Path(directory), self._metrics(
        nan_frames=1,
        joint_limit_violations=2,
        **{"ik_pos_err_m::ALL": 0.08, "ik_rot_err_deg::ALL": 30.0, "contact_sole_mean_m::left": 0.05},
      ), status="failed")
      result = check_report(path, max_pos_err=0.05, max_rot_err=20.0, max_contact_float=0.03)
      self.assertFalse(result["ok"])
      self.assertGreaterEqual(len(result["failures"]), 5)

  def test_joint_jump_and_root_z_jitter_fail(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      motion = root / "motion.csv"
      motion.write_text(
        "0,0,0.30,0,0,0,1,0,0\n"
        "0,0,0.30,0,0,0,1,0.1,0\n"
        "0,0,0.40,0,0,0,1,2.0,0\n",
        encoding="utf-8",
      )
      path = self._write(root, self._metrics(), motion_csv=str(motion))
      result = check_report(
        path, max_pos_err=0.05, max_rot_err=20.0, max_contact_float=0.03,
        max_joint_jump_deg=70.0, max_root_z_jitter=0.05,
      )
      self.assertFalse(result["ok"])
      self.assertGreater(result["values"]["joint_jump_frames"], 0)
      self.assertGreater(result["values"]["max_root_z_jitter_m"], 0.05)

  def test_single_side_contact_fails(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      keypoints = root / "keypoints.pkl"
      with keypoints.open("wb") as file:
        pickle.dump({
          "contact_names": ["left_foot_end", "right_foot_end"],
          "contact_states": [[True, False], [True, False]],
        }, file)
      path = self._write(root, self._metrics(), keypoints=str(keypoints))
      result = check_report(
        path, max_pos_err=0.05, max_rot_err=20.0, max_contact_float=0.03,
        require_both_foot_contacts=True,
      )
      self.assertFalse(result["ok"])
      self.assertTrue(any("right 足" in failure for failure in result["failures"]))

  def test_jump_analysis_events_fail(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      analysis = root / "jump.json"
      analysis.write_text(json.dumps({
        "event_count": 20,
        "root_heading_alignment": {"max_deg": 120.0},
      }), encoding="utf-8")
      path = self._write(root, self._metrics())
      result = check_report(
        path, max_pos_err=0.05, max_rot_err=20.0, max_contact_float=0.03,
        jump_analysis=analysis, max_jump_events=10.0, max_root_heading_deg=90.0,
      )
      self.assertFalse(result["ok"])
      self.assertEqual(result["values"]["jump_event_count"], 20)


if __name__ == "__main__":
  unittest.main()
