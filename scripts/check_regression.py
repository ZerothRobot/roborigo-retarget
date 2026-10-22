# Copyright (c) 2026-2027 zh
"""
内容：
    对重定向任务报告做阈值门禁：状态、NaN、关节越限、IK 位置/姿态残差。
    供本地回归和 CI 在四条路线跑完后统一判定，不重新计算指标。

用法：
    python scripts/check_regression.py \
      --report output_data/runs/run_robot_dance1_subject2/report.json \
      --max-pos-err 0.05 --max-rot-err 20 --max-contact-float 0.03
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _metrics(report: dict) -> dict:
  metrics = report.get("metrics")
  if isinstance(metrics, list):
    return metrics[0] if metrics and isinstance(metrics[0], dict) else {}
  return metrics if isinstance(metrics, dict) else {}


def check_report(
  path: Path,
  max_pos_err: float,
  max_rot_err: float,
  max_contact_float: float | None,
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
  return {"report": str(path), "ok": not failures, "failures": failures, "values": values}


def main() -> int:
  parser = argparse.ArgumentParser(description="Check retarget task reports against quality thresholds.")
  parser.add_argument("--report", type=Path, nargs="+", required=True)
  parser.add_argument("--max-pos-err", type=float, default=0.05, help="IK 位置残差上限（米）")
  parser.add_argument("--max-rot-err", type=float, default=20.0, help="IK 姿态残差上限（度）")
  parser.add_argument("--max-contact-float", type=float, default=None, help="接触相足底悬空上限（米）；默认不检查")
  parser.add_argument("--json", type=Path, default=None, help="把门禁结果写入 JSON")
  args = parser.parse_args()

  results = [check_report(path, args.max_pos_err, args.max_rot_err, args.max_contact_float) for path in args.report]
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
