# Copyright (c) 2026-2027 zh
"""端到端冒烟测试：真实 pipeline 跑一小段机器人 CSV，并通过质量门禁。"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from scripts.check_regression import check_report

ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / "tests/fixtures/source_motions/robot/dance1_subject2_g1.csv"


class EndToEndRobotTest(unittest.TestCase):
  @unittest.skipUnless(FIXTURE.is_file() and (ROOT / ".venv/bin/python").is_file(), "缺少机器人 CSV 样本或 .venv")
  def test_robot_slice_runs_and_passes_gate(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      work = Path(directory) / "roborigo-retarget"
      work.mkdir()
      for name in ("config", "asset", "scripts", "src"):
        os.symlink(ROOT / name, work / name)
      # tool/motion_metrics.py 用 Path(__file__).resolve() 推导仓库根；必须复制而不是软链，
      # 否则它会去真实仓库的 output_data 找刚生成的 CSV。
      shutil.copytree(ROOT / "tool", work / "tool")
      # 直接链接真实 .venv，保留其 site-packages；只链 python 可执行文件会回落到系统解释器。
      os.symlink(ROOT / ".venv", work / ".venv")
      report = Path(directory) / "report.json"
      result = subprocess.run(
        [
          sys.executable,
          str(ROOT / "scripts/retarget_task.py"),
          "--retarget-root", str(work),
          "--source", str(FIXTURE),
          "--source-type", "robot",
          "--source-robot", "g1",
          "--target-robot", "roborigo",
          "--name", "e2e_robot",
          "--start-frame", "600",
          "--end-frame", "619",
          "--report", str(report),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
      )
      self.assertEqual(result.returncode, 0, result.stderr[-2000:])
      payload = json.loads(report.read_text(encoding="utf-8"))
      self.assertEqual(payload["status"], "succeeded")
      metrics = payload["metrics"][0]
      self.assertEqual(metrics["num_frames"], 20)
      self.assertEqual(metrics["nan_frames"], 0)
      self.assertEqual(metrics["joint_limit_violations"], 0)
      gate = check_report(report, max_pos_err=0.05, max_rot_err=20.0, max_contact_float=0.05)
      self.assertTrue(gate["ok"], gate["failures"])


if __name__ == "__main__":
  unittest.main()
