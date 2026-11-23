#!/usr/bin/env python3
# Copyright (c) 2026-2027 zh
"""
内容：
    对跌倒自起动作的重定向基线和优化结果进行全身地面、自碰撞、支撑与连续性统计。

用法：
    python tool/recovery_quality_metrics.py --baseline baseline.csv --optimized optimized.csv \
      --keypoints motion_keypoints.pkl --output metrics.json
"""

from __future__ import annotations

import argparse
import csv
import json
import pickle
from pathlib import Path

import mujoco
import numpy as np
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_model(config: dict) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(PROJECT_ROOT / config["robot_xml_path"]))
    for name, frame in (config.get("virtual_frames") or {}).items():
        parent = spec.body(str(frame["parent"]))
        if parent is None:
            raise ValueError(f"Missing virtual frame parent: {frame['parent']}")
        parent.add_site(name=str(name), pos=[float(value) for value in frame["pos"]], size=[0.004] * 3)
    spec.worldbody.add_geom(
        name="recovery_metrics_ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        contype=1,
        conaffinity=1,
    )
    return spec.compile()


def load_motion(path: Path, model: mujoco.MjModel) -> np.ndarray:
    with path.open("r", encoding="utf-8") as handle:
        motion = np.asarray([[float(value) for value in row] for row in csv.reader(handle) if row], dtype=np.float64)
    if motion.ndim != 2 or motion.shape[1] != model.nq:
        raise ValueError(f"{path} shape {motion.shape} does not match model nq={model.nq}")
    qpos = motion.copy()
    quaternion_xyzw = qpos[:, 3:7].copy()
    qpos[:, 3] = quaternion_xyzw[:, 3]
    qpos[:, 4:7] = quaternion_xyzw[:, :3]
    return qpos


def visible_geometry(model: mujoco.MjModel) -> list[tuple[int, str, int, object]]:
    entries = []
    for geom_id in range(model.ngeom):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id) or ""
        if model.geom_bodyid[geom_id] == 0 or model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]:
            continue
        geom_type = int(model.geom_type[geom_id])
        if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh_id = int(model.geom_dataid[geom_id])
            start = int(model.mesh_vertadr[mesh_id])
            count = int(model.mesh_vertnum[mesh_id])
            payload = np.asarray(model.mesh_vert[start : start + count], dtype=np.float64)
        elif geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
            payload = float(model.geom_size[geom_id, 0])
        elif geom_type in (int(mujoco.mjtGeom.mjGEOM_CAPSULE), int(mujoco.mjtGeom.mjGEOM_CYLINDER)):
            payload = (float(model.geom_size[geom_id, 0]), float(model.geom_size[geom_id, 1]))
        elif geom_type in (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_ELLIPSOID)):
            payload = np.asarray(model.geom_size[geom_id], dtype=np.float64)
        else:
            continue
        body_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[geom_id])) or ""
        entries.append((geom_id, body_name, geom_type, payload))
    return entries


def geometry_lowest_z(data: mujoco.MjData, geom_id: int, geom_type: int, payload: object) -> float:
    rotation = data.geom_xmat[geom_id].reshape(3, 3)
    center_z = float(data.geom_xpos[geom_id, 2])
    if geom_type == int(mujoco.mjtGeom.mjGEOM_MESH):
        return float(np.min(center_z + np.asarray(payload) @ rotation[2, :]))
    if geom_type == int(mujoco.mjtGeom.mjGEOM_SPHERE):
        return center_z - float(payload)
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
        radius, half_length = payload
        return center_z - abs(rotation[2, 2]) * half_length - radius
    if geom_type == int(mujoco.mjtGeom.mjGEOM_CYLINDER):
        radius, half_length = payload
        radial = radius * np.sqrt(max(0.0, 1.0 - rotation[2, 2] ** 2))
        return center_z - abs(rotation[2, 2]) * half_length - radial
    return center_z - float(np.abs(rotation[2, :]) @ np.asarray(payload))


def bodies_are_parent_child(model: mujoco.MjModel, body_a: int, body_b: int) -> bool:
    weld_a = int(model.body_weldid[body_a])
    weld_b = int(model.body_weldid[body_b])
    parent_a = int(model.body_parentid[weld_a])
    parent_b = int(model.body_parentid[weld_b])
    return (
        weld_a == int(model.body_weldid[parent_b])
        or weld_b == int(model.body_weldid[parent_a])
    )


def analyze_motion(
    path: Path,
    model: mujoco.MjModel,
    entries: list[tuple[int, str, int, object]],
    keypoints: dict,
    config: dict,
) -> dict:
    qpos = load_motion(path, model)
    data = mujoco.MjData(model)
    body_depth = {
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, body_id) or "": np.zeros(len(qpos))
        for body_id in range(1, model.nbody)
    }
    frame_depth = np.zeros(len(qpos))
    ground_penetration_frames = np.zeros(len(qpos), dtype=bool)
    ground_max_penetration = 0.0
    self_frame_depths = np.zeros(len(qpos))
    self_pairs: dict[str, dict] = {}
    hand_positions = {
        str(spec["frame"]): np.zeros((len(qpos), 3), dtype=np.float64)
        for spec in (config.get("contact_frame_targets") or {}).values()
    }
    site_ids = {
        name: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, str(spec["frame"]))
        for name, spec in (config.get("contact_frame_targets") or {}).items()
    }
    if any(site_id < 0 for site_id in site_ids.values()):
        raise ValueError("Configured contact site is missing from the diagnostic model")

    ground_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "recovery_metrics_ground")
    for frame_idx, frame in enumerate(qpos):
        data.qpos[:] = frame
        mujoco.mj_forward(model, data)
        for geom_id, body_name, geom_type, payload in entries:
            low = geometry_lowest_z(data, geom_id, geom_type, payload)
            body_depth[body_name][frame_idx] = min(body_depth[body_name][frame_idx], low)
            frame_depth[frame_idx] = max(frame_depth[frame_idx], -low)
        for name, site_id in site_ids.items():
            frame_name = str(config["contact_frame_targets"][name]["frame"])
            hand_positions[frame_name][frame_idx] = data.site_xpos[site_id]

        for contact_idx in range(data.ncon):
            contact = data.contact[contact_idx]
            depth = max(0.0, -float(contact.dist))
            if depth <= 0.0:
                continue
            geom_a, geom_b = int(contact.geom1), int(contact.geom2)
            if ground_id in (geom_a, geom_b):
                ground_penetration_frames[frame_idx] = True
                ground_max_penetration = max(ground_max_penetration, depth)
                continue
            body_a, body_b = int(model.geom_bodyid[geom_a]), int(model.geom_bodyid[geom_b])
            if body_a == body_b or bodies_are_parent_child(model, body_a, body_b):
                continue
            self_frame_depths[frame_idx] = max(self_frame_depths[frame_idx], depth)
            name_a = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_a) or str(geom_a)
            name_b = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_b) or str(geom_b)
            pair_name = " | ".join(sorted((name_a, name_b)))
            pair = self_pairs.setdefault(pair_name, {"frame_ids": set(), "max_penetration_m": 0.0})
            pair["frame_ids"].add(frame_idx)
            pair["max_penetration_m"] = max(pair["max_penetration_m"], depth)

    frame_depth = np.maximum(frame_depth, 0.0)
    body_summary = []
    for body_name, lows in body_depth.items():
        penetration = np.maximum(-lows, 0.0)
        if not np.any(penetration > 0.0):
            continue
        body_summary.append({
            "body": body_name,
            "frames_below_5mm": int(np.count_nonzero(penetration > 0.005)),
            "max_penetration_m": float(np.max(penetration)),
            "p95_penetration_m": float(np.percentile(penetration, 95)),
        })
    body_summary.sort(key=lambda row: row["max_penetration_m"], reverse=True)

    thresholds = (0.001, 0.005, 0.02, 0.05)
    temporal = {}
    joint_names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, joint_id) or str(joint_id)
        for joint_id in range(model.njnt)
        if int(model.jnt_type[joint_id]) != int(mujoco.mjtJoint.mjJNT_FREE)
    ]
    joint_delta = np.abs(np.diff(qpos[:, 7:], axis=0))
    maximum_by_frame = np.degrees(np.max(joint_delta, axis=1)) if len(joint_delta) else np.empty(0)
    root_translation = np.linalg.norm(np.diff(qpos[:, :3], axis=0), axis=1)
    quaternions = qpos[:, 3:7]
    quaternions = quaternions / np.linalg.norm(quaternions, axis=1, keepdims=True)
    quaternion_dots = np.clip(
        np.abs(np.sum(quaternions[1:] * quaternions[:-1], axis=1)), 0.0, 1.0
    )
    root_rotation = np.degrees(2.0 * np.arccos(quaternion_dots))
    for pattern in ("knee_joint", "thigh_yaw_joint"):
        indices = [index for index, name in enumerate(joint_names) if pattern in name]
        values = np.degrees(joint_delta[:, indices]) if indices else np.empty((len(joint_delta), 0))
        temporal[pattern] = float(np.max(values)) if values.size else 0.0
    flat_events = []
    for transition, joint_index in np.argwhere(np.degrees(joint_delta) >= 5.0):
        flat_events.append({
            "frame": int(transition + 1),
            "joint": joint_names[int(joint_index)],
            "delta_deg": float(np.degrees(joint_delta[transition, joint_index])),
        })
    flat_events.sort(key=lambda event: event["delta_deg"], reverse=True)
    key_transition_diagnostics = {}
    for frame_number in (1161, 1706):
        transition = frame_number - 1
        if transition < 0 or transition >= len(joint_delta):
            continue
        key_transition_diagnostics[str(frame_number)] = {
            name: float(np.degrees(joint_delta[transition, index]))
            for index, name in enumerate(joint_names)
            if name in {"left_knee_joint", "left_thigh_yaw_joint"}
        }

    hand_contact_summary = {}
    contact_names = list(keypoints.get("contact_names", []))
    contact_index = {name: index for index, name in enumerate(contact_names)}
    keypoint_index = {name: index for index, name in enumerate(keypoints.get("keypoint_names", []))}
    states = np.asarray(keypoints.get("contact_states", np.zeros((len(qpos), 0))), dtype=bool)
    source_positions = np.asarray(keypoints.get("positions", np.zeros((len(qpos), 0, 3))), dtype=np.float64)
    for contact_name, spec in (config.get("contact_frame_targets") or {}).items():
        if contact_name not in contact_index or spec["source_keypoint"] not in keypoint_index:
            continue
        active = states[:, contact_index[contact_name]]
        intervals = []
        starts = np.flatnonzero(active & np.concatenate(([True], ~active[:-1])))
        ends = np.flatnonzero(active & np.concatenate((~active[1:], [True]))) + 1
        horizontal_drifts = []
        target_errors = []
        for start, end in zip(starts, ends):
            target = hand_positions[str(spec["frame"])][start:end]
            source = source_positions[start:end, keypoint_index[spec["source_keypoint"]]]
            target_mean = np.mean(target, axis=0)
            source_mean = np.mean(source, axis=0)
            horizontal_drifts.extend(np.linalg.norm(target[:, :2] - target[0, :2], axis=1).tolist())
            target_errors.extend(np.linalg.norm(target - source_mean, axis=1).tolist())
            intervals.append({
                "start_frame": int(start),
                "end_frame_exclusive": int(end),
                "frames": int(end - start),
                "site_drift_xy_m": float(np.linalg.norm(target[-1, :2] - target[0, :2])),
                "site_target_error_mean_m": float(np.mean(np.linalg.norm(target - source_mean, axis=1))),
                "site_mean_height_m": float(target_mean[2]),
            })
        hand_contact_summary[contact_name] = {
            "frames": int(np.count_nonzero(active)),
            "intervals": intervals,
            "max_horizontal_drift_from_interval_start_m": float(max(horizontal_drifts, default=0.0)),
            "mean_error_to_source_support_mean_m": float(np.mean(target_errors)) if target_errors else None,
        }

    self_pair_summary = [
        {"pair": name, "frames": len(values["frame_ids"]), "max_penetration_m": values["max_penetration_m"]}
        for name, values in self_pairs.items()
    ]
    return {
        "motion": str(path),
        "frames": int(len(qpos)),
        "fps": float(keypoints.get("fps", 0.0)),
        "duration_s": float(len(qpos) / keypoints.get("fps", 1.0)),
        "temporal": {
            "max_joint_step_deg": float(np.max(maximum_by_frame)) if maximum_by_frame.size else 0.0,
            "p95_frame_max_joint_step_deg": float(np.percentile(maximum_by_frame, 95)) if maximum_by_frame.size else 0.0,
            "max_target_joint_step_deg": temporal,
            "root_translation_step_m": {
                "max": float(np.max(root_translation)) if root_translation.size else 0.0,
                "p95": float(np.percentile(root_translation, 95)) if root_translation.size else 0.0,
                "max_frame": int(np.argmax(root_translation) + 1) if root_translation.size else 0,
            },
            "root_rotation_step_deg": {
                "max": float(np.max(root_rotation)) if root_rotation.size else 0.0,
                "p95": float(np.percentile(root_rotation, 95)) if root_rotation.size else 0.0,
                "max_frame": int(np.argmax(root_rotation) + 1) if root_rotation.size else 0,
            },
            "key_transition_joint_steps_deg": key_transition_diagnostics,
            "largest_events_at_least_5deg": flat_events[:20],
        },
        "visible_mesh_ground": {
            "threshold_frames": {
                f"below_{threshold * 1000:g}mm": int(np.count_nonzero(frame_depth > threshold))
                for threshold in thresholds
            },
            "max_penetration_m": float(np.max(frame_depth)),
            "p95_frame_penetration_m": float(np.percentile(frame_depth, 95)),
            "bodies": body_summary[:12],
        },
        "collision_proxy": {
            "ground_frames_with_penetrating_contact": int(np.count_nonzero(ground_penetration_frames)),
            "ground_max_penetration_m": float(ground_max_penetration),
            "self_collision_frames": int(np.count_nonzero(self_frame_depths > 0.0)),
            "self_collision_max_penetration_m": float(np.max(self_frame_depths)),
            "self_collision_top_pairs": sorted(
                self_pair_summary,
                key=lambda row: row["max_penetration_m"],
                reverse=True,
            )[:20],
        },
        "hand_support": hand_contact_summary,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="对跌倒自起动作执行全身重定向质量统计")
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--optimized", type=Path, required=True)
    parser.add_argument("--keypoints", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    config = yaml.safe_load((PROJECT_ROOT / "config/robot/roborigo.yaml").read_text(encoding="utf-8"))
    with args.keypoints.open("rb") as handle:
        keypoints = pickle.load(handle)
    model = load_model(config)
    entries = visible_geometry(model)
    report = {
        "baseline": analyze_motion(args.baseline, model, entries, keypoints, config),
        "optimized": analyze_motion(args.optimized, model, entries, keypoints, config),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        "[recovery metrics] "
        f"frames={report['optimized']['frames']} fps={report['optimized']['fps']:.2f} "
        f"ground_max={report['optimized']['visible_mesh_ground']['max_penetration_m']:.4f} m "
        f"self_collision_max={report['optimized']['collision_proxy']['self_collision_max_penetration_m']:.4f} m "
        f"json={args.output}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
