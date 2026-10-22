# Copyright (c) 2026-2027 zh
"""重定向质量门禁测试。"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from scripts.check_regression import check_report


class RegressionGateTest(unittest.TestCase):
  def _write(self, root: Path, metrics: dict, status: str = "succeeded") -> Path:
    path = root / "report.json"
    path.write_text(json.dumps({"status": status, "metrics": [metrics]}), encoding="utf-8")
    return path

  def test_good_report_passes(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      path = self._write(Path(directory), {
        "num_frames": 10,
        "nan_frames": 0,
        "joint_limit_violations": 0,
        "ik_pos_err_m::ALL": 0.02,
        "ik_rot_err_deg::ALL": 10.0,
        "contact_sole_mean_m::left": 0.008,
        "contact_sole_mean_m::right": 0.006,
      })
      result = check_report(path, max_pos_err=0.05, max_rot_err=20.0, max_contact_float=0.03)
      self.assertTrue(result["ok"], result["failures"])

  def test_failures_are_reported(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      path = self._write(Path(directory), {
        "num_frames": 10,
        "nan_frames": 1,
        "joint_limit_violations": 2,
        "ik_pos_err_m::ALL": 0.08,
        "ik_rot_err_deg::ALL": 30.0,
        "contact_sole_mean_m::left": 0.05,
      }, status="failed")
      result = check_report(path, max_pos_err=0.05, max_rot_err=20.0, max_contact_float=0.03)
      self.assertFalse(result["ok"])
      self.assertGreaterEqual(len(result["failures"]), 5)


if __name__ == "__main__":
  unittest.main()
