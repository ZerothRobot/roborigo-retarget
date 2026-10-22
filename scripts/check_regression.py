# Copyright (c) 2026-2027 zh
"""
内容：
    对重定向任务报告做阈值门禁：状态、NaN、关节越限、IK 位置/姿态残差、
    单侧足接触、关节帧间跳变、根朝向步长、根 z 抖动与跳变分析事件数。
    供本地回归和 CI 在四条路线跑完后统一判定，不重新计算 IK。

用法：
    python scripts/check_regression.py \
      --report output_data/runs/run_robot/report.json \
      --max-pos-err 0.05 --max-rot-err 20 --max-contact-float 0.03 \
      --require-both-foot-contacts --max-joint-jump-deg 70 \
      --max-root-step-deg 90 --max-root-z-jitter 0.05
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import pickle
import sys
from pathlib import Path


def _metrics(report: dict) -> dict:
  metrics = report.get("metrics")
  if isinstance(metrics, list):
    return metrics[0] if metrics and isinstance(metrics[0], dict) else {}
  return metrics if isinstance(metrics, dict) else {}


def _quat_step_deg(first: list[float], second: list[float]) -> float:
  dot = abs(sum(a * b for a, b in zip(first, second)))
  return math.degrees(2.0 * math.acos(min(1.0, max(-1.0, dot))))


def _read_qpos(path: Path) -> list[list[float]]:
  rows: list[list[float]] = []
  with path.open(newline="", encoding="utf-8-sig") as file:
    for row in csv.reader(file):
      if row:
        rows.append([float(value) for value in row])
  return rows


def _check_motion_csv(
  values: dict,
  failures: list[str],
  motion_csv: str | None,
  max_joint_jump_deg: float | None,
  max_root_step_deg: float | None,
  max_root_z_jitter: float | None,
) -> None:
  if motion_csv is None:
    if max_joint_jump_deg is not None or max_root_step_deg is not None or max_root_z_jitter is not None:
      failures.append("报告缺少 motion_csv，无法检查跳变/根抖动")
    return
  path = Path(motion_csv)
  if not path.is_file():
    if max_joint_jump_deg is not None or max_root_step_deg is not None or max_root_z_jitter is not None:
      failures.append(f"motion_csv 不存在：{path}")
    return
  try:
    rows = _read_qpos(path)
  except (OSError, ValueError) as error:
    failures.append(f"motion_csv 无法读取：{error}")
    return
  if len(rows) < 2:
    return

  joint_jump_count = 0
  max_joint_jump = 0.0
  for previous, current in zip(rows[:-1], rows[1:]):
    delta = max((abs(b - a) for a, b in zip(previous[7:], current[7:])), default=0.0)
    max_joint_jump = max(max_joint_jump, math.degrees(delta))
    if max_joint_jump_deg is not None and math.degrees(delta) > max_joint_jump_deg:
      joint_jump_count += 1
  values["max_joint_jump_deg"] = max_joint_jump
  values["joint_jump_frames"] = joint_jump_count
  if max_joint_jump_deg is not None and joint_jump_count:
    failures.append(f"关节帧间跳变 {joint_jump_count} 次 > {max_joint_jump_deg:.1f}°（最大 {max_joint_jump:.1f}°）")

  max_root_step = max((_quat_step_deg(previous[3:7], current[3:7]) for previous, current in zip(rows[:-1], rows[1:])), default=0.0)
  values["max_root_step_deg"] = max_root_step
  if max_root_step_deg is not None and max_root_step > max_root_step_deg:
    failures.append(f"根朝向步长 {max_root_step:.2f}° > {max_root_step_deg:.2f}°")

  root_z = [row[2] for row in rows]
  if len(root_z) >= 3:
    max_z_jitter = max(abs(root_z[index + 1] - 2.0 * root_z[index] + root_z[index - 1]) for index in range(1, len(root_z) - 1))
    values["max_root_z_jitter_m"] = max_z_jitter
    if max_root_z_jitter is not None and max_z_jitter > max_root_z_jitter:
      failures.append(f"根 z 二阶差分 {max_z_jitter:.4f} m > {max_root_z_jitter:.4f} m")


def _check_contacts(
  values: dict,
  failures: list[str],
  keypoints_path: str | None,
  require_both_foot_contacts: bool,
) -> None:
  if keypoints_path is None or not Path(keypoints_path).is_file():
    if require_both_foot_contacts:
      failures.append(f"关键点文件不存在，无法检查单侧足接触：{keypoints_path}")
    return
  try:
    with Path(keypoints_path).open("rb") as file:
      payload = pickle.load(file)
  except (OSError, pickle.UnpicklingError) as error:
    failures.append(f"关键点文件无法读取：{error}")
    return
  names = [str(name) for name in payload.get("contact_names", [])]
  states = payload.get("contact_states")
  if states is None or not names:
    if require_both_foot_contacts:
      failures.append("关键点缺少 contact_names / contact_states")
    return
  for side in ("left", "right"):
    indices = [
      index for index, name in enumerate(names)
      if name.startswith(side) and ("foot" in name or "toe" in name)
    ]
    if not indices:
      continue
    count = sum(1 for frame in states if any(bool(frame[index]) for index in indices))
    values[f"contact_frames::{side}"] = count
    if require_both_foot_contacts and count == 0:
      failures.append(f"{side} 足在整段动作中没有任何接触帧")


def _check_jump_analysis(
  values: dict,
  failures: list[str],
  jump_analysis: Path | None,
  max_jump_events: float | None,
  max_root_heading_deg: float | None,
) -> None:
  if jump_analysis is None:
    return
  if not jump_analysis.is_file():
    failures.append(f"跳变分析不存在：{jump_analysis}")
    return
  try:
    data = json.loads(jump_analysis.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError) as error:
    failures.append(f"跳变分析无法读取：{error}")
    return
  event_count = data.get("event_count")
  values["jump_event_count"] = event_count
  if max_jump_events is not None and event_count is not None and event_count > max_jump_events:
    failures.append(f"关节跳变事件 {event_count} > {max_jump_events:.0f}")
  heading = (data.get("root_heading_alignment") or {}).get("max_deg")
  values["root_heading_max_deg"] = heading
  if max_root_heading_deg is not None and heading is not None and heading > max_root_heading_deg:
    failures.append(f"躯干正面与根 +X 最大夹角 {heading:.2f}° > {max_root_heading_deg:.2f}°")


def check_report(
  path: Path,
  max_pos_err: float,
  max_rot_err: float,
  max_contact_float: float | None,
  *,
  require_both_foot_contacts: bool = False,
  max_joint_jump_deg: float | None = None,
  max_root_step_deg: float | None = None,
  max_root_z_jitter: float | None = None,
  jump_analysis: Path | None = None,
  max_jump_events: float | None = None,
  max_root_heading_deg: float | None = None,
) -> dict:
  """检查单个报告，返回 ok / failures / values。"""
  failures: list[str] = []
  values: dict = {}
  try:
    report = json.loads(path.read_text(encoding="utf-8"))
  except (OSError, json.JSONDecodeError) as error:
    return {"report": str(path), "ok": False, "failures": [f"无法读取报告：{error}"], "values": values}
  if report.get("status") != "succeeded":
    failures.append(f"任务状态不是 succeeded：{report.get('status')}")
  metrics = _metrics(report)
  if not metrics:
    failures.append("报告缺少 metrics")
    return {"report": str(path), "ok": False, "failures": failures, "values": values}

  values["status"] = report.get("status")
  values["num_frames"] = metrics.get("num_frames")
  values["nan_frames"] = metrics.get("nan_frames")
  values["joint_limit_violations"] = metrics.get("joint_limit_violations")
  values["ik_pos_err_m"] = metrics.get("ik_pos_err_m::ALL")
  values["ik_rot_err_deg"] = metrics.get("ik_rot_err_deg::ALL")
  if values["nan_frames"]:
    failures.append(f"存在 NaN 帧：{values['nan_frames']}")
  if values["joint_limit_violations"]:
    failures.append(f"存在关节越限：{values['joint_limit_violations']}")
  if values["ik_pos_err_m"] is not None and values["ik_pos_err_m"] > max_pos_err:
    failures.append(f"IK 位置残差 {values['ik_pos_err_m']:.4f} m > {max_pos_err:.4f} m")
  if values["ik_rot_err_deg"] is not None and values["ik_rot_err_deg"] > max_rot_err:
    failures.append(f"IK 姿态残差 {values['ik_rot_err_deg']:.2f}° > {max_rot_err:.2f}°")
  if max_contact_float is not None:
    for side in ("left", "right"):
      key = f"contact_sole_mean_m::{side}"
      value = metrics.get(key)
      values[key] = value
      if value is not None and value > max_contact_float:
        failures.append(f"{key} {value:+.4f} m > {max_contact_float:.4f} m")

  _check_motion_csv(values, failures, report.get("motion_csv"), max_joint_jump_deg, max_root_step_deg, max_root_z_jitter)
  _check_contacts(values, failures, report.get("keypoints"), require_both_foot_contacts)
  _check_jump_analysis(values, failures, jump_analysis, max_jump_events, max_root_heading_deg)
  return {"report": str(path), "ok": not failures, "failures": failures, "values": values}


def main() -> int:
  parser = argparse.ArgumentParser(description="Check retarget task reports against quality thresholds.")
  parser.add_argument("--report", type=Path, nargs="+", required=True)
  parser.add_argument("--max-pos-err", type=float, default=0.05, help="IK 位置残差上限（米）")
  parser.add_argument("--max-rot-err", type=float, default=20.0, help="IK 姿态残差上限（度）")
  parser.add_argument("--max-contact-float", type=float, default=None, help="接触相足底悬空上限（米）；默认不检查")
  parser.add_argument("--require-both-foot-contacts", action="store_true", help="要求左右足都至少有一帧接触")
  parser.add_argument("--max-joint-jump-deg", type=float, default=70.0, help="单帧关节跳变上限（度）；默认 70")
  parser.add_argument("--max-root-step-deg", type=float, default=90.0, help="根朝向单帧步长上限（度）；默认 90")
  parser.add_argument("--max-root-z-jitter", type=float, default=0.05, help="根 z 二阶差分上限（米）；默认 0.05")
  parser.add_argument("--jump-analysis", type=Path, nargs="*", default=None, help="与 --report 一一对应的 jump_analysis.json")
  parser.add_argument("--max-jump-events", type=float, default=10.0, help="跳变分析事件数上限；默认 10")
  parser.add_argument("--max-root-heading-deg", type=float, default=90.0, help="躯干正面与根 +X 夹角上限；默认 90")
  parser.add_argument("--json", type=Path, default=None, help="把门禁结果写入 JSON")
  args = parser.parse_args()

  analyses = args.jump_analysis or []
  if analyses and len(analyses) != len(args.report):
    parser.error("--jump-analysis 的数量必须与 --report 一致")
  results = []
  for index, path in enumerate(args.report):
    results.append(check_report(
      path,
      args.max_pos_err,
      args.max_rot_err,
      args.max_contact_float,
      require_both_foot_contacts=args.require_both_foot_contacts,
      max_joint_jump_deg=args.max_joint_jump_deg,
      max_root_step_deg=args.max_root_step_deg,
      max_root_z_jitter=args.max_root_z_jitter,
      jump_analysis=analyses[index] if analyses else None,
      max_jump_events=args.max_jump_events,
      max_root_heading_deg=args.max_root_heading_deg,
    ))
  for result in results:
    status = "PASS" if result["ok"] else "FAIL"
    print(f"[{status}] {result['report']}")
    for failure in result["failures"]:
      print(f"  - {failure}")
  if args.json:
    args.json.parent.mkdir(parents=True, exist_ok=True)
    args.json.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
  return 0 if all(result["ok"] for result in results) else 1


if __name__ == "__main__":
  raise SystemExit(main())
