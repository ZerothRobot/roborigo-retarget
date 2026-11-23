#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# 本文件由 RoboRigo 编写，非上游 ccrpRepo/robot_retargeter 的内容。
# 见 THIRD_PARTY_NOTICES.md 的「本仓库所做的修改」一节。
# ---------------------------------------------------------------------------
"""对重定向输出的关节轨迹做定量校验，输出脚底高度、IK 残差与限位统计。

与 ``tool/render_compare.py`` 的分工：本工具只做数值统计，不渲染。输入是
``output_data/robot_motion/<motion>_<robot>.csv``（与对应的关键点 pkl），
逐帧 ``mj_forward`` 后统计：

* 关节轨迹的 NaN / inf 与越限次数（越限按**未施加 joints_limit_offset_degrees
  补偿**的模型原始 ''jnt_range'' 判定）；
* 各脚「足底」最低点高度：取该脚 body 上全部可视 mesh geom 顶点的世界 z 最小值，
  这是与地面直接比较的量（body 原点在踝上，不能当作足底）；
* 接触相（由关键点 pkl 的 ``contact_states`` 判定）内足底高度的均值 / 分位数，
  正值为悬空、负值为下陷；
* ``ik_match_table`` 中每个位置权重非零条目对应的 body 位置残差与姿态残差。

依赖：``mujoco``、``numpy``、``scipy``、``pyyaml``。

用法::

    python tool/motion_metrics.py --motion Form_1_stageii --robots g1 roborigo
    python tool/motion_metrics.py --motion dance1_subject2_from_g1 --robots g1 roborigo --json out.json
    python tool/motion_metrics.py --motion amp_fallAndGetUp1_subject1_from_g1_optimized --robots roborigo \
        --keypoints output_data/keypoints/roborigo/amp_fallAndGetUp1_subject1_from_g1_optimized_keypoints.pkl
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import mujoco
import numpy as np
import yaml
from scipy.spatial.transform import Rotation

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# ---------- 配置与文件 ----------


def load_robot_config(robot: str) -> dict:
    config_path = PROJECT_ROOT / "config" / "robot" / f"{robot}.yaml"
    if not config_path.is_file():
        raise SystemExit(f"[error] robot config not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_qpos_csv(path: Path, model: mujoco.MjModel) -> np.ndarray:
    """读取重定向输出的 qpos CSV；前 7 列为 pos + xyzw 四元数，转成 wxyz。

    与 ``scripts/multi_robot_visualize.py`` / ``tool/render_compare.py`` 同一约定。
    """
    rows = []
    with path.open("r", encoding="utf-8") as handle:
        for row in csv.reader(handle):
            if row:
                rows.append([float(value) for value in row])
    qpos = np.asarray(rows, dtype=np.float64)
    if qpos.shape[1] != model.nq:
        raise SystemExit(f"[error] {path.name} 列数 {qpos.shape[1]} != 模型 nq {model.nq}")
    quat_xyzw = qpos[:, 3:7].copy()  # 必须复制：下面就地写回 qpos，视图会被覆盖
    qpos[:, 3] = quat_xyzw[:, 3]
    qpos[:, 4] = quat_xyzw[:, 0]
    qpos[:, 5] = quat_xyzw[:, 1]
    qpos[:, 6] = quat_xyzw[:, 2]
    return qpos


def load_keypoints(path: Path) -> dict:
    import pickle

    if not path.is_file():
        return {}
    with path.open("rb") as handle:
        return pickle.load(handle)


# ---------- 几何 ----------


def is_foot_body(name: str) -> bool:
    """判断一个 body 名是否属于足部（足端 / 足尖 / 踝 / 足底）。"""
    lower = name.lower()
    return any(token in lower for token in ("foot", "toe", "ankle", "sole"))


def foot_mesh_vertices(model: mujoco.MjModel, body_ids: list[int]) -> list[tuple[int, int, object]]:
    """收集若干 body 上全部可视 geom（跳过碰撞代理），用于求足底最低点。

    返回 ``(geom_id, geom_type, payload)`` 列表：mesh 为顶点数组，sphere 为半径，
    capsule / cylinder 为 ``(半径, 半长)``，box 为三边半长。这样两种机器人（RoboRigo
    足底是网格、g1 足底既有网格也有足底标记球）都能覆盖。
    """
    entries: list[tuple[int, int, object]] = []
    for geom_id in range(model.ngeom):
        if model.geom_bodyid[geom_id] not in body_ids:
            continue
        if model.geom_contype[geom_id] != 0 or model.geom_conaffinity[geom_id] != 0:
            continue  # 跳过碰撞代理
        geom_type = model.geom_type[geom_id]
        if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_id = model.geom_dataid[geom_id]
            start = model.mesh_vertadr[mesh_id]
            count = model.mesh_vertnum[mesh_id]
            payload = np.asarray(model.mesh_vert[start : start + count], dtype=np.float64)
        elif geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
            payload = float(model.geom_size[geom_id][0])
        elif geom_type in (mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_CYLINDER):
            payload = (float(model.geom_size[geom_id][0]), float(model.geom_size[geom_id][1]))
        elif geom_type == mujoco.mjtGeom.mjGEOM_BOX:
            payload = np.asarray(model.geom_size[geom_id], dtype=np.float64)
        else:
            continue  # 足部不出现 ellipsoid / plane，直接跳过
        entries.append((geom_id, int(geom_type), payload))
    return entries


def geom_lowest_z(data: mujoco.MjData, geom_id: int, geom_type: int, payload) -> float:
    """求单个 geom 在世界系的最低 z（足底高度）。"""
    rot = data.geom_xmat[geom_id].reshape(3, 3)
    center_z = float(data.geom_xpos[geom_id][2])
    if geom_type == mujoco.mjtGeom.mjGEOM_MESH:
        return float((center_z + payload @ rot[2, :]).min())
    if geom_type == mujoco.mjtGeom.mjGEOM_SPHERE:
        return center_z - float(payload)
    if geom_type == mujoco.mjtGeom.mjGEOM_CAPSULE:
        radius, half_length = payload
        return center_z - abs(rot[2, 2]) * half_length - radius
    if geom_type == mujoco.mjtGeom.mjGEOM_CYLINDER:
        radius, half_length = payload
        return center_z - abs(rot[2, 2]) * half_length - radius * float(np.sqrt(max(0.0, 1.0 - rot[2, 2] ** 2)))
    if geom_type == mujoco.mjtGeom.mjGEOM_BOX:
        return center_z - float(np.abs(rot[2, :]) @ payload)
    return float("nan")


def quat_angle_deg(a_wxyz: np.ndarray, b_wxyz: np.ndarray) -> float:
    a = Rotation.from_quat([a_wxyz[1], a_wxyz[2], a_wxyz[3], a_wxyz[0]])
    b = Rotation.from_quat([b_wxyz[1], b_wxyz[2], b_wxyz[3], b_wxyz[0]])
    return float(np.degrees((a.inv() * b).magnitude()))


def resolve_frame_pose(model: mujoco.MjModel, data: mujoco.MjData, frame_name: str, virtual_frames: dict) -> tuple[np.ndarray, np.ndarray] | None:
    """解析 IK 目标帧位姿：优先真实 body，其次配置声明的 virtual_frames。"""
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, frame_name)
    if body_id >= 0:
        return data.xpos[body_id].copy(), data.xquat[body_id].copy()
    spec = virtual_frames.get(frame_name)
    if not isinstance(spec, dict) or "parent" not in spec or "pos" not in spec:
        return None
    parent_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, str(spec["parent"]))
    if parent_id < 0:
        return None
    local = np.asarray(spec["pos"], dtype=np.float64)
    position = data.xpos[parent_id] + data.xmat[parent_id].reshape(3, 3) @ local
    return position, data.xquat[parent_id].copy()


def included_angle_deg(first: np.ndarray, second: np.ndarray, third: np.ndarray) -> np.ndarray:
    """三点链在中间点处的夹角（度）；支持逐帧数组。"""
    upper = second - first
    forearm = third - second
    upper_norm = np.linalg.norm(upper, axis=-1)
    forearm_norm = np.linalg.norm(forearm, axis=-1)
    valid = (upper_norm > 1e-8) & (forearm_norm > 1e-8)
    cosine = np.sum(upper * forearm, axis=-1) / np.where(valid, upper_norm * forearm_norm, 1.0)
    angles = np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0)))
    return angles[valid] if angles.ndim > 0 else angles


def arm_reachability(model: mujoco.MjModel, keypoint_names: list[str], positions: np.ndarray, config: dict) -> dict:
    """统计关键点肘内角与 RoboRigo 肘关节几何可达范围的对比。"""
    index = {name: idx for idx, name in enumerate(keypoint_names)}
    virtual_frames = config.get("virtual_frames") or {}
    report: dict = {}
    for side in ("left", "right"):
        names = (f"{side}_shoulder", f"{side}_arm", f"{side}_fore_arm")
        if not all(name in index for name in names):
            continue
        first, second, third = (positions[:, index[name]] for name in names)
        source_angles = included_angle_deg(first, second, third)
        if source_angles.size == 0:
            continue
        shoulder_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_arm_roll_link")
        elbow_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_elbow_pitch_link")
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{side}_elbow_pitch_joint")
        if min(shoulder_id, elbow_id, joint_id) < 0:
            continue
        data = mujoco.MjData(model)
        qpos_address = int(model.jnt_qposadr[joint_id])
        joint_range = model.jnt_range[joint_id]
        target_angles = []
        for joint_position in np.linspace(joint_range[0], joint_range[1], 101):
            data.qpos[:] = model.qpos0
            data.qpos[qpos_address] = joint_position
            mujoco.mj_forward(model, data)
            tip_pose = resolve_frame_pose(model, data, f"{side}_forearm_tip", virtual_frames)
            if tip_pose is None:
                break
            target_angles.append(float(included_angle_deg(
                data.xpos[shoulder_id], data.xpos[elbow_id], tip_pose[0]
            )))
        if not target_angles:
            continue
        target_max = float(max(target_angles))
        above = int(np.count_nonzero(source_angles > target_max + 1e-3))
        report[f"arm_reach_p50_deg::{side}"] = float(np.percentile(source_angles, 50))
        report[f"arm_reach_p95_deg::{side}"] = float(np.percentile(source_angles, 95))
        report[f"arm_reach_max_deg::{side}"] = float(np.max(source_angles))
        report[f"arm_reach_target_max_deg::{side}"] = target_max
        report[f"arm_frames_above_target::{side}"] = above
        report[f"arm_fraction_above_target::{side}"] = float(above / source_angles.size)
    return report


# ---------- 逐帧统计 ----------


def evaluate(robot: str, motion: str, keypoints_path: Path | None) -> dict:
    config = load_robot_config(robot)
    xml_path = PROJECT_ROOT / str(config["robot_xml_path"])
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)

    csv_path = PROJECT_ROOT / "output_data" / "robot_motion" / f"{motion}_{robot}.csv"
    if not csv_path.is_file():
        raise SystemExit(f"[error] motion csv not found: {csv_path}")
    qpos = load_qpos_csv(csv_path, model)

    if keypoints_path is None:
        keypoints_path = PROJECT_ROOT / "output_data" / "keypoints" / robot / f"{motion}_keypoints.pkl"
    keypoints = load_keypoints(keypoints_path)
    keypoint_index = {name: idx for idx, name in enumerate(keypoints.get("keypoint_names", []))}

    # 原始限位（不含 joints_limit_offset_degrees 补偿），用于统计真实越限
    original_range = np.asarray(model.jnt_range, dtype=np.float64).copy()

    # 足部 body：ik_match_table 里 *_calf 指向的踝体（承载整只脚的网格），
    # 加上 contact_links 里名字含 foot / toe / ankle / sole 的 body，按左右分组。
    side_body_ids: dict[str, list[int]] = {}
    foot_body_names = [
        str(entry[0])
        for key, entry in (config.get("ik_match_table") or {}).items()
        if "calf" in key or "foot" in key
    ]
    foot_body_names += [name for name in config.get("contact_links", []) if is_foot_body(str(name))]
    for name in dict.fromkeys(foot_body_names):
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        if body_id < 0:
            continue
        side = "left" if "left" in name.lower() else "right" if "right" in name.lower() else name
        side_body_ids.setdefault(side, []).append(body_id)
    side_geoms = {
        side: foot_mesh_vertices(model, body_ids) for side, body_ids in side_body_ids.items()
    }

    # IK 残差条目
    virtual_frames = config.get("virtual_frames") or {}
    ik_entries = []
    for keypoint_name, entry in (config.get("ik_match_table") or {}).items():
        body_name, pos_weight, rot_weight = entry
        if pos_weight == 0 and rot_weight == 0:
            continue
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, body_name)
        if body_id < 0 and body_name not in virtual_frames:
            continue
        ik_entries.append((keypoint_name, body_name, body_id, float(pos_weight), float(rot_weight)))

    num_frames = qpos.shape[0]
    has_contacts = bool(keypoints)
    contact_states = keypoints.get("contact_states") if has_contacts else None
    contact_name_to_idx = {
        name: idx for idx, name in enumerate(keypoints.get("contact_names", []))
    }

    sole_z = {side: np.full(num_frames, np.nan) for side in side_geoms}
    pos_err = {keypoint_name: np.zeros(num_frames) for keypoint_name, *_ in ik_entries}
    rot_err = {keypoint_name: np.zeros(num_frames) for keypoint_name, *_ in ik_entries}
    root_z = np.zeros(num_frames)
    limit_violation_count = 0
    limit_violation_max = 0.0
    outer_joint_ids = [jid for jid in range(model.njnt) if model.jnt_type[jid] != mujoco.mjtJoint.mjJNT_FREE]

    for frame_idx in range(num_frames):
        data.qpos[:] = qpos[frame_idx]
        mujoco.mj_forward(model, data)

        root_z[frame_idx] = data.qpos[2]
        for side, geoms in side_geoms.items():
            if not geoms:
                continue
            sole_z[side][frame_idx] = min(
                geom_lowest_z(data, geom_id, geom_type, payload)
                for geom_id, geom_type, payload in geoms
            )

        for keypoint_name, body_name, _body_id, _pos_w, _rot_w in ik_entries:
            if keypoint_name not in keypoint_index:
                continue
            frame_pose = resolve_frame_pose(model, data, body_name, virtual_frames)
            if frame_pose is None:
                continue
            idx = keypoint_index[keypoint_name]
            target_pos = keypoints["positions"][frame_idx, idx]
            target_quat = keypoints["quaternions"][frame_idx, idx]
            pos_err[keypoint_name][frame_idx] = float(np.linalg.norm(frame_pose[0] - target_pos))
            rot_err[keypoint_name][frame_idx] = quat_angle_deg(target_quat, frame_pose[1])

        for joint_id in outer_joint_ids:
            value = data.qpos[model.jnt_qposadr[joint_id]]
            low, high = original_range[joint_id]
            excess = max(low - value, value - high, 0.0)
            if excess > 1e-6:
                limit_violation_count += 1
                limit_violation_max = max(limit_violation_max, float(np.degrees(excess)))

    # 接触相的足底高度：一只脚只要 foot_end / toe 任一接触即算该脚接触
    report: dict = {
        "robot": robot,
        "motion": motion,
        "num_frames": int(num_frames),
        "nan_frames": int(np.count_nonzero(~np.all(np.isfinite(qpos), axis=1))),
        "joint_limit_violations": int(limit_violation_count),
        "joint_limit_max_excess_deg": float(limit_violation_max),
        "root_z_mean": float(np.mean(root_z)),
        "root_z_min": float(np.min(root_z)),
        "root_z_max": float(np.max(root_z)),
        "csv_path": str(csv_path.relative_to(PROJECT_ROOT)),
    }

    for keypoint_name, body_name, *_ in ik_entries:
        report[f"ik_pos_err_m::{keypoint_name}"] = float(np.mean(pos_err[keypoint_name]))
    report["ik_pos_err_m::ALL"] = float(
        np.mean([np.mean(values) for values in pos_err.values()])
    )
    # 姿态残差只对旋转权重非零的条目取均值，避免与「无姿态约束」的条目混在一起
    active_rot_errors = []
    for keypoint_name, _body, _bid, _pos_w, rot_w in ik_entries:
        if rot_w <= 0:
            continue
        report[f"ik_rot_err_deg::{keypoint_name}"] = float(np.mean(rot_err[keypoint_name]))
        active_rot_errors.append(float(np.mean(rot_err[keypoint_name])))
    report["ik_rot_err_deg::ALL"] = float(np.mean(active_rot_errors)) if active_rot_errors else 0.0

    for side, values in sole_z.items():
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue
        report[f"sole_min_m::{side}"] = float(np.min(finite))
        report[f"sole_p5_m::{side}"] = float(np.percentile(finite, 5))
        report[f"sole_median_m::{side}"] = float(np.median(finite))

    if contact_states is not None:
        side_specs = {"left": ("left_foot_end", "left_toe"), "right": ("right_foot_end", "right_toe")}
        for side, contact_names in side_specs.items():
            indices = [contact_name_to_idx[n] for n in contact_names if n in contact_name_to_idx]
            if not indices or side not in sole_z:
                continue
            mask = np.any(np.asarray(contact_states)[:, indices], axis=1)
            contact_values = sole_z[side][mask & np.isfinite(sole_z[side])]
            if contact_values.size == 0:
                continue
            report[f"contact_frames::{side}"] = int(contact_values.size)
            report[f"contact_sole_mean_m::{side}"] = float(np.mean(contact_values))
            report[f"contact_sole_p5_m::{side}"] = float(np.percentile(contact_values, 5))
            report[f"contact_sole_min_m::{side}"] = float(np.min(contact_values))
            report[f"contact_sole_max_m::{side}"] = float(np.max(contact_values))

    if keypoints:
        report.update(arm_reachability(
            model,
            keypoints.get("keypoint_names", []),
            np.asarray(keypoints.get("positions"), dtype=np.float64),
            config,
        ))

    return report


# ---------- 输出 ----------


def print_report(reports: list[dict]) -> None:
    def row(label: str, key: str, fmt: str = "{:+.4f}") -> None:
        values = [report.get(key) for report in reports]
        cells = ["  n/a  " if value is None else fmt.format(value) for value in values]
        print(f"{label:<34}" + "".join(f"{cell:>13}" for cell in cells))

    header = "metric".ljust(34) + "".join(f"{report['robot']:>13}" for report in reports)
    print(header)
    print("-" * len(header))
    row("frames", "num_frames", "{:d}")
    row("NaN frames", "nan_frames", "{:d}")
    row("joint limit violations", "joint_limit_violations", "{:d}")
    row("joint limit max excess (deg)", "joint_limit_max_excess_deg", "{:.3f}")
    row("root z mean (m)", "root_z_mean", "{:.4f}")
    row("root z min (m)", "root_z_min", "{:.4f}")
    row("IK pos error mean (m)", "ik_pos_err_m::ALL", "{:.4f}")
    row("IK rot error mean (deg)", "ik_rot_err_deg::ALL", "{:.2f}")
    for key in sorted(reports[0].keys()):
        if key.startswith("ik_pos_err_m::") and not key.endswith("::ALL"):
            row("  pos err " + key.split("::")[1], key, "{:.4f}")
    for key in sorted(reports[0].keys()):
        if key.startswith("ik_rot_err_deg::") and not key.endswith("::ALL"):
            row("  rot err " + key.split("::")[1] + " (deg)", key, "{:.2f}")
    for key in sorted(reports[0].keys()):
        if key.startswith("sole_"):
            row("  " + key, key, "{:+.4f}")
    for key in sorted(reports[0].keys()):
        if key.startswith("contact_"):
            row("  " + key, key, "{:+.4f}" if "frames" not in key else "{:d}")
    for key in sorted(reports[0].keys()):
        if key.startswith("arm_reach_") and "max_deg" in key:
            row("  " + key, key, "{:.2f}")
    for key in sorted(reports[0].keys()):
        if key.startswith("arm_frames_above_target::"):
            row("  " + key, key, "{:d}")
    for key in sorted(reports[0].keys()):
        if key.startswith("arm_fraction_above_target::"):
            row("  " + key, key, "{:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="重定向输出定量校验（脚底高度 / IK 残差 / 限位）")
    parser.add_argument("--motion", required=True, help="动作名（output_data/robot_motion/<motion>_<robot>.csv）")
    parser.add_argument("--robots", nargs="+", required=True, help="要统计的机器人列表")
    parser.add_argument(
        "--keypoints",
        type=Path,
        default=None,
        help="关键点 pkl；缺省时按 output_data/keypoints/<robot>/<motion>_keypoints.pkl 查找",
    )
    parser.add_argument("--json", type=Path, default=None, help="把统计结果写入 JSON")
    args = parser.parse_args()

    reports = [evaluate(robot, args.motion, args.keypoints) for robot in args.robots]

    print_report(reports)
    if args.json:
        args.json.write_text(json.dumps(reports, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"\n[done] JSON written to {args.json}")


if __name__ == "__main__":
    sys.exit(main())
