# Copyright (c) 2026-2027 zh
"""
内容：
    以受控、可复现的方式编排动作导入、关键点生成、IK 重定向、指标和报告。
    人体 BVH / GLB 由本仓库内的解析器规范化，再复用 RoboRigo 关键点与 IK 流程。

用法：
    python scripts/retarget_task.py --retarget-root /path/to/roborigo-retarget \
      --source /path/to/g1.csv --source-type robot --source-robot g1 \
      --target-robot roborigo --report /path/to/report.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import pickle
import re
import shutil
import subprocess
import struct
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

from .config import validate_robot_config
from .importers import import_motion_to_npz, infer_bvh_source_unit
from .motion import validate_source

SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


def _now() -> str:
  return datetime.now(timezone.utc).isoformat()


def _tail(text: str, limit: int = 4000) -> str:
  return text[-limit:] if len(text) > limit else text


def _sha256(path: Path | None) -> str | None:
  if path is None or not path.is_file():
    return None
  try:
    digest = hashlib.sha256()
    with path.open("rb") as file:
      for chunk in iter(lambda: file.read(1 << 20), b""):
        digest.update(chunk)
    return digest.hexdigest()
  except OSError:
    return None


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
    Path.home() / "miniconda3/envs/roborigo_retarget/bin/python",
  ]
  for candidate in candidates:
    if candidate.is_file():
      return candidate
  return None


def _input_fps(path: Path, source_type: str) -> float:
  if source_type == "robot":
    return 30.0
  import numpy as np

  with np.load(path, allow_pickle=True) as motion_archive:
    for field in ("framerate", "mocap_frame_rate"):
      if field in motion_archive.files:
        fps = float(np.asarray(motion_archive[field]).reshape(-1)[0])
        if fps > 0:
          return fps
  raise ValueError(f"无法从动作文件读取有效 FPS：{path}")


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
  parser = argparse.ArgumentParser(description="Run the RoboRigo retarget pipeline headlessly.")
  parser.add_argument("--retarget-root", type=Path, default=Path(__file__).resolve().parents[2])
  parser.add_argument("--source", type=Path, required=True)
  parser.add_argument("--source-type", choices=("robot", "smplx", "bvh", "glb"), required=True)
  parser.add_argument("--source-robot", default="g1")
  parser.add_argument("--target-robot", default="roborigo")
  parser.add_argument("--name", default=None)
  parser.add_argument("--prepare-only", action="store_true", help="只生成重定向关键点，用于源动作预览")
  parser.add_argument("--fps", type=float, default=None)
  parser.add_argument("--start-frame", type=int, default=None)
  parser.add_argument("--end-frame", type=int, default=None)
  parser.add_argument("--stride", type=int, default=None)
  parser.add_argument("--source-unit", choices=("auto", "cm", "mm", "m"), default="auto", help="BVH 源长度单位；默认根据非根骨段尺寸自动识别")
  parser.add_argument("--auto-calibration", dest="auto_calibration", action="store_true", default=True, help="统一骨架输入：启用自动姿态校准（默认）")
  parser.add_argument("--no-auto-calibration", dest="auto_calibration", action="store_false", help="统一骨架输入：关闭自动姿态校准，便于开/关对照")
  parser.add_argument("--python", default=None, help="重定向环境解释器；默认自动查找 .venv 或 conda 环境")
  parser.add_argument("--report", type=Path, required=True)
  args = parser.parse_args()

  root = args.retarget_root.expanduser().resolve()
  source = args.source.expanduser().resolve()
  report_path = args.report.expanduser().resolve()
  report_path.parent.mkdir(parents=True, exist_ok=True)
  report: dict[str, Any] = {
    "schema_version": "1.0",
    "kind": "roborigo_retarget_task",
    "created_at": _now(),
    "status": "running",
    "retarget_root": str(root),
    "source": str(source),
    "source_type": args.source_type,
    "source_unit": args.source_unit if args.source_type == "bvh" else ("m" if args.source_type == "glb" else None),
    "source_robot": args.source_robot,
    "target_robot": args.target_robot,
    "stages": [],
    "git_commit": _git_commit(root),
    "roborigo_description_commit": _git_commit(root.parent / "roborigo-description"),
    "source_sha256": _sha256(source),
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
  if args.source_type == "bvh" and source.suffix.lower() != ".bvh":
    return fail("BVH 路线需要 .bvh 动作文件")
  if args.source_type == "glb" and source.suffix.lower() not in {".glb", ".gltf"}:
    return fail("GLB 路线需要带骨架动画的 .glb 或 .gltf 文件")
  python = _find_python(root, args.python)
  if python is None:
    return fail("未找到重定向环境解释器；请安装 roborigo-retarget/.venv 或设置 --python")
  report["python"] = str(python)

  source_config = root / "config/robot" / f"{args.source_robot}.yaml"
  target_config = root / "config/robot" / f"{args.target_robot}.yaml"
  if args.source_type == "robot" and not source_config.is_file():
    return fail(f"源机器人配置不存在：{source_config}")
  if not target_config.is_file():
    return fail(f"目标机器人配置不存在：{target_config}")
  if args.source_type == "robot":
    source_config_validation = validate_robot_config(source_config, role="source")
    report["source_config_validation"] = source_config_validation
    if not source_config_validation["ok"]:
      return fail("源机器人配置校验失败：" + "; ".join(source_config_validation["errors"]))
  target_config_validation = validate_robot_config(target_config, role="target")
  report["target_config_validation"] = target_config_validation
  if not target_config_validation["ok"]:
    return fail("目标机器人配置校验失败：" + "; ".join(target_config_validation["errors"]))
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
  report["target_config_sha256"] = _sha256(target_config)
  report["target_model_sha256"] = _sha256(target_model)
  try:
    target_config_data = yaml.safe_load(config_text) or {}
  except yaml.YAMLError as error:
    return fail(f"目标机器人配置不是有效 YAML：{error}")
  if not isinstance(target_config_data, dict):
    return fail("目标机器人配置顶层必须是映射")
  report["ik_settings"] = {
    "ik_step_size": target_config_data.get("ik_step_size"),
    "ik_max_iter": target_config_data.get("ik_max_iter"),
    "ik_convergence_threshold": target_config_data.get("ik_convergence_threshold"),
  }
  base_posture = target_config_data.get("posture_cost") or (
    {"arm_posture_cost": target_config_data.get("arm_posture_cost")} if target_config_data.get("arm_posture_cost") else {}
  )
  profile_posture = (target_config_data.get("posture_cost_by_source") or {}).get(args.source_type, {})
  merged_posture = {**base_posture, **(profile_posture if isinstance(profile_posture, dict) else {})}
  report["posture_cost"] = merged_posture or None
  report["posture_profile"] = args.source_type
  report["virtual_frames"] = sorted((target_config_data.get("virtual_frames") or {}).keys())
  model_file = None
  if args.source_type == "smplx":
    try:
      import zipfile
      with zipfile.ZipFile(source) as archive:
        archive_fields = set(archive.namelist())
      unified_fields = {"bone_names.npy", "positions.npy", "quaternions.npy", "framerate.npy", "up_axis.npy"}
      if unified_fields <= archive_fields:
        report["source_format"] = "unified_skeleton_npz"
      else:
        import numpy as np
        with np.load(source, allow_pickle=True) as motion_archive:
          model_type = str(np.asarray(motion_archive["surface_model_type"]).item()).strip().lower()
          gender = str(np.asarray(motion_archive["gender"]).item()).strip().lower()
        if model_type not in {"smpl", "smplh", "smplx"}:
          return fail(f"不支持的 SMPL 系模型类型：{model_type}")
        if gender not in {"female", "male", "neutral"}:
          gender = "neutral"
        model_root = root / "asset/smplx"
        extensions = ("pkl", "npz") if model_type == "smpl" else ("npz", "pkl")
        candidates = [model_root / f"{model_type.upper()}_{gender.upper()}.{extension}" for extension in extensions]
        model_file = next((candidate for candidate in candidates if candidate.is_file()), None)
        if model_file is None:
          return fail(f"未找到 {model_type.upper()} {gender} 人体模型，预期文件：{', '.join(map(str, candidates))}")
        report["surface_model_type"] = model_type
        report["gender"] = gender
        report["smpl_model"] = str(model_file)
    except (OSError, KeyError, ValueError, ImportError, zipfile.BadZipFile) as error:
      return fail(f"无法识别 SMPL 系或统一骨架动作 NPZ：{error}")
  validation = validate_source(source, args.source_type, root.parent)
  report["source_validation"] = validation
  if not validation["ok"]:
    return fail(validation["reason"])

  replay_source = source
  if args.source_type in {"bvh", "glb"}:
    converted_dir = report_path.parent / "converted"
    converted_path = converted_dir / f"{source.stem}.npz"
    try:
      conversion = import_motion_to_npz(
        source,
        converted_path,
        source_unit=args.source_unit,
        target_fps=args.fps,
      )
    except (OSError, ValueError, KeyError, IndexError, struct.error) as error:
      return fail(f"{source.suffix[1:].upper()} 原生动作解析失败：{error}")
    source_unit = conversion["unit"]["unit"]
    report["source_unit"] = source_unit
    report["unit_detection"] = conversion["unit"]
    report["converted_source"] = conversion["output"]
    report["conversion"] = {"frame_count": conversion["frame_count"], "fps": conversion["fps"], "implementation": "roborigo_retarget.importers"}
    report["stages"].append({
      "name": "convert",
      "command": ["roborigo_retarget.importers", str(source), "--unit", source_unit],
      "returncode": 0,
      "stdout": f"Native conversion generated {conversion['frame_count']} frames at {conversion['fps']:.6g} FPS.",
      "stderr": "",
    })
    replay_source = converted_path

  try:
    fps = float(args.fps) if args.fps is not None else _input_fps(replay_source, args.source_type)
  except (OSError, ValueError, ImportError) as error:
    return fail(f"无法确定动作 FPS：{error}")

  source_stem = source.stem
  name = args.name or source_stem
  name = SAFE_NAME.sub("_", name).strip("._") or source_stem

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
    "output_fps": fps / max(1, int(args.stride or 1)),
    "keypoints": str(keypoints_path),
    "motion_csv": str(motion_csv),
    "metrics_path": str(metrics_path),
    "auto_calibration_requested": bool(args.auto_calibration) if args.source_type != "robot" else None,
    "posture_profile": args.source_type,
  })

  if args.source_type == "robot":
    replay = [str(python), "scripts/robot_replay.py", "--no-viewer", "--motion-file", str(source), "--source-robot-config", str(source_config), "--target-robot-config", str(target_config), "--fps", str(fps), "--output-path", str(keypoints_path)]
    _add_replay_range(replay, args)
  else:
    replay = [str(python), "scripts/smpl_replay.py", "--no-viewer", "--motion_file", str(replay_source), "--smpl-model-path", str(model_file) if model_file is not None else str(root / "asset/smplx/SMPLX_NEUTRAL.npz"), "--robot-config", str(target_config), "--skeleton-config", str(root / "config/skeleton/skeleton.yaml"), "--fps", str(args.fps if args.fps is not None else 0.0)]
    replay.append("--auto-calibration" if args.auto_calibration else "--no-auto-calibration")
    _add_replay_range(replay, args)
  code = _run_stage("replay", replay, root, report, report["stages"])
  if code != 0:
    return fail(f"关键点生成失败，退出码 {code}")

  if args.source_type in {"smplx", "bvh", "glb"}:
    derived = root / "output_data/keypoints" / args.target_robot / f"{source_stem}_keypoints.pkl"
    if derived != keypoints_path and derived.is_file():
      keypoints_path.parent.mkdir(parents=True, exist_ok=True)
      shutil.copyfile(derived, keypoints_path)
  if not keypoints_path.is_file():
    return fail(f"未生成关键点文件：{keypoints_path}")
  try:
    with keypoints_path.open("rb") as keypoint_file:
      keypoint_payload = pickle.load(keypoint_file)
    if keypoint_payload.get("auto_calibration"):
      report["auto_calibration"] = keypoint_payload["auto_calibration"]
    if keypoint_payload.get("heading_alignment"):
      report["heading_alignment"] = keypoint_payload["heading_alignment"]
  except (OSError, pickle.UnpicklingError, AttributeError, EOFError) as error:
    report["auto_calibration_read_error"] = str(error)
  if args.prepare_only:
    report["status"] = "prepared"
    report["finished_at"] = _now()
    _write_report(report_path, report)
    print(f"PREVIEW_READY={keypoints_path}", flush=True)
    print(f"REPORT_PATH={report_path}", flush=True)
    return 0

  retarget = [str(python), "scripts/robot_retarget.py", "--config", str(target_config), "--keypoints-name", keypoint_stem, "--no-render-debug", "--posture-profile", args.source_type]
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
