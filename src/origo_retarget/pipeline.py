# Copyright (c) 2026-2027 zh
"""
内容：
    以受控、可复现的方式调用 origo-retarget 现有流水线：
    源动作 → 关键点 → IK 重定向 → 定量指标 → 报告。
    不修改 origo-retarget 代码，不启动可视化窗口。

用法：
    python scripts/retarget_task.py --retarget-root /path/to/origo-retarget \
      --source /path/to/g1.csv --source-type robot --source-robot g1 \
      --target-robot origo --report /path/to/report.json
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .motion import validate_source

SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


def _now() -> str:
  return datetime.now(timezone.utc).isoformat()


def _tail(text: str, limit: int = 4000) -> str:
  return text[-limit:] if len(text) > limit else text


def _git_commit(root: Path) -> str | None:
  try:
    result = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=False)
  except OSError:
    return None
  return result.stdout.strip() or None


def _find_python(root: Path, explicit: str | None) -> Path | None:
  if explicit:
    candidate = Path(explicit).expanduser().resolve()
    return candidate if candidate.is_file() else None
  candidates = [
    root / ".venv/bin/python",
    Path.home() / "miniconda3/envs/edu3_retarget/bin/python",
    Path.home() / "miniconda3/envs/origo_retarget/bin/python",
  ]
  for candidate in candidates:
    if candidate.is_file():
      return candidate
  return None


def _write_report(path: Path, report: dict[str, Any]) -> None:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _run_stage(name: str, command: list[str], cwd: Path, report: dict[str, Any], stages: list[dict[str, Any]]) -> int:
  printable = " ".join(str(item) for item in command)
  print(f"[retarget] {name}: {printable}", flush=True)
  try:
    result = subprocess.run(command, cwd=str(cwd), capture_output=True, text=True, check=False)
  except OSError as error:
    stages.append({"name": name, "command": command, "returncode": 127, "stdout": "", "stderr": str(error)})
    report["status"] = "failed"
    report["error"] = str(error)
    return 127
  if result.stdout:
    print(result.stdout, end="", flush=True)
  if result.stderr:
    print(result.stderr, end="", file=sys.stderr, flush=True)
  stages.append({"name": name, "command": command, "returncode": result.returncode, "stdout": _tail(result.stdout), "stderr": _tail(result.stderr)})
  return result.returncode


def _add_replay_range(command: list[str], args: argparse.Namespace) -> None:
  if args.start_frame is not None:
    command.extend(["--start-frame", str(args.start_frame)])
  if args.end_frame is not None:
    command.extend(["--end-frame", str(args.end_frame)])
  if args.stride is not None:
    command.extend(["--stride", str(args.stride)])


def main() -> int:
  parser = argparse.ArgumentParser(description="Run the Origo retarget pipeline headlessly.")
  parser.add_argument("--retarget-root", type=Path, default=Path(__file__).resolve().parents[2])
  parser.add_argument("--source", type=Path, required=True)
  parser.add_argument("--source-type", choices=("robot", "smplx"), required=True)
  parser.add_argument("--source-robot", default="g1")
  parser.add_argument("--target-robot", default="origo")
  parser.add_argument("--name", default=None)
  parser.add_argument("--fps", type=float, default=None)
  parser.add_argument("--start-frame", type=int, default=None)
  parser.add_argument("--end-frame", type=int, default=None)
  parser.add_argument("--stride", type=int, default=None)
  parser.add_argument("--python", default=None, help="重定向环境解释器；默认自动查找 .venv 或 conda 环境")
  parser.add_argument("--report", type=Path, required=True)
  args = parser.parse_args()

  root = args.retarget_root.expanduser().resolve()
  source = args.source.expanduser().resolve()
  report_path = args.report.expanduser().resolve()
  report_path.parent.mkdir(parents=True, exist_ok=True)
  report: dict[str, Any] = {
    "schema_version": "1.0",
    "kind": "origo_retarget_task",
    "created_at": _now(),
    "status": "running",
    "retarget_root": str(root),
    "source": str(source),
    "source_type": args.source_type,
    "source_robot": args.source_robot,
    "target_robot": args.target_robot,
    "stages": [],
    "git_commit": _git_commit(root),
  }

  def fail(message: str) -> int:
    report["status"] = "failed"
    report["error"] = message
    report["finished_at"] = _now()
    _write_report(report_path, report)
    print(f"[retarget] FAILED: {message}", file=sys.stderr, flush=True)
    print(f"REPORT_PATH={report_path}", flush=True)
    return 1

  if not root.is_dir():
    return fail(f"重定向仓库不存在：{root}")
  if not source.is_file():
    return fail(f"源动作文件不存在：{source}")
  if args.source_type == "robot" and source.suffix.lower() != ".csv":
    return fail("源机器人路线需要 .csv 动作文件")
  if args.source_type == "smplx" and source.suffix.lower() != ".npz":
    return fail("SMPL-X 路线需要 .npz 动作文件")
  python = _find_python(root, args.python)
  if python is None:
    return fail("未找到重定向环境解释器；请安装 origo-retarget/.venv 或设置 --python")
  report["python"] = str(python)

  source_config = root / "config/robot" / f"{args.source_robot}.yaml"
  target_config = root / "config/robot" / f"{args.target_robot}.yaml"
  if args.source_type == "robot" and not source_config.is_file():
    return fail(f"源机器人配置不存在：{source_config}")
  if not target_config.is_file():
    return fail(f"目标机器人配置不存在：{target_config}")
  try:
    config_text = target_config.read_text(encoding="utf-8")
    model_match = re.search(r"^robot_xml_path:\s*[\"']?([^\"'\n]+)", config_text, re.MULTILINE)
    if not model_match:
      return fail("目标机器人配置缺少 robot_xml_path")
    target_model = (root / model_match.group(1).strip()).resolve()
  except OSError as error:
    return fail(f"无法读取目标机器人配置：{error}")
  if not target_model.is_file():
    return fail(f"目标机器人模型不存在：{target_model}")
  report["target_config"] = str(target_config)
  report["target_model"] = str(target_model)
  if args.source_type == "smplx" and not (root / "asset/smplx/SMPLX_NEUTRAL.npz").is_file():
    return fail("未找到 SMPL-X 模型：origo-retarget/asset/smplx/SMPLX_NEUTRAL.npz")
  validation = validate_source(source, args.source_type, root.parent)
  report["source_validation"] = validation
  if not validation["ok"]:
    return fail(validation["reason"])

  source_stem = source.stem
  name = args.name or source_stem
  name = SAFE_NAME.sub("_", name).strip("._") or source_stem
  fps = args.fps if args.fps is not None else (30.0 if args.source_type == "robot" else 120.0)

  if args.source_type == "robot":
    keypoint_stem = f"{name}_from_{args.source_robot}"
    keypoints_path = root / "output_data/keypoints" / args.target_robot / f"{keypoint_stem}_keypoints.pkl"
  else:
    keypoint_stem = name
    keypoints_path = root / "output_data/keypoints" / args.target_robot / f"{keypoint_stem}_keypoints.pkl"

  motion_csv = root / "output_data/robot_motion" / f"{keypoint_stem}_{args.target_robot}.csv"
  metrics_path = report_path.parent / "metrics.json"
  report.update({
    "name": name,
    "fps": fps,
    "keypoints": str(keypoints_path),
    "motion_csv": str(motion_csv),
    "metrics_path": str(metrics_path),
  })

  if args.source_type == "robot":
    replay = [str(python), "scripts/robot_replay.py", "--no-viewer", "--motion-file", str(source), "--source-robot-config", str(source_config), "--target-robot-config", str(target_config), "--fps", str(fps), "--output-path", str(keypoints_path)]
    _add_replay_range(replay, args)
  else:
    replay = [str(python), "scripts/smpl_replay.py", "--no-viewer", "--motion_file", str(source), "--robot-config", str(target_config), "--skeleton-config", str(root / "config/skeleton/skeleton.yaml"), "--fps", str(fps)]
    _add_replay_range(replay, args)
  code = _run_stage("replay", replay, root, report, report["stages"])
  if code != 0:
    return fail(f"关键点生成失败，退出码 {code}")

  if args.source_type == "smplx":
    derived = root / "output_data/keypoints" / args.target_robot / f"{source_stem}_keypoints.pkl"
    if derived != keypoints_path and derived.is_file():
      keypoints_path.parent.mkdir(parents=True, exist_ok=True)
      shutil.copyfile(derived, keypoints_path)
  if not keypoints_path.is_file():
    return fail(f"未生成关键点文件：{keypoints_path}")

  retarget = [str(python), "scripts/robot_retarget.py", "--config", str(target_config), "--keypoints-name", keypoint_stem, "--no-render-debug"]
  code = _run_stage("retarget", retarget, root, report, report["stages"])
  if code != 0:
    return fail(f"IK 重定向失败，退出码 {code}")
  if not motion_csv.is_file():
    return fail(f"未生成重定向动作：{motion_csv}")

  metrics = [str(python), "tool/motion_metrics.py", "--motion", keypoint_stem, "--robots", args.target_robot, "--json", str(metrics_path)]
  code = _run_stage("metrics", metrics, root, report, report["stages"])
  if code != 0:
    return fail(f"动作指标计算失败，退出码 {code}")
  if metrics_path.is_file():
    try:
      report["metrics"] = json.loads(metrics_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
      report["metrics_error"] = str(error)

  report["status"] = "succeeded"
  report["finished_at"] = _now()
  _write_report(report_path, report)
  print(f"REPORT_PATH={report_path}", flush=True)
  print(f"MOTION_CSV={motion_csv}", flush=True)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
