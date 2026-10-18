# Copyright (c) 2026-2027 zh
"""无头重定向任务编排测试。"""

from pathlib import Path
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest


class RetargetTaskTest(unittest.TestCase):
  def test_runner_executes_replay_retarget_metrics_and_writes_report(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      root = Path(directory)
      retarget = root / "origo-retarget"
      (retarget / ".venv/bin").mkdir(parents=True)
      os.symlink(sys.executable, retarget / ".venv/bin/python")
      (retarget / "config/robot").mkdir(parents=True)
      (retarget / "config/skeleton").mkdir(parents=True)
      (retarget / "asset/robot/origo/mjcf").mkdir(parents=True)
      (retarget / "asset/robot/origo/mjcf/origo.xml").write_text("<mujoco model=\"origo\"/>", encoding="utf-8")
      (retarget / "config/robot/g1.yaml").write_text("", encoding="utf-8")
      (retarget / "config/robot/origo.yaml").write_text('robot_xml_path: "asset/robot/origo/mjcf/origo.xml"\n', encoding="utf-8")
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
        parser.add_argument("--no-render-debug", action="store_true")
        args = parser.parse_args()
        output = Path("output_data/robot_motion") / f"{args.keypoints_name}_origo.csv"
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
      self.assertTrue(data["target_model"].endswith("origo.xml"))
      self.assertTrue((retarget / "output_data/robot_motion/walk_from_g1_origo.csv").is_file())


if __name__ == "__main__":
  unittest.main()
