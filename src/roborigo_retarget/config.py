# Copyright (c) 2026-2027 zh
"""
内容：
    机器人 YAML 配置的结构校验：未知字段、缺失段、类型错误与目标侧无效字段告警。
    只做轻量结构检查，不加载 MuJoCo 模型；body / geom 是否存在由运行时负责。
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

# 现有 g1 / e1_source / roborigo 配置的并集。新增顶层字段必须先登记在这里。
KNOWN_ROBOT_CONFIG_KEYS = {
    "robot_xml_path",
    "verbose",
    "render_debug",
    "keypoints_path",
    "keypoints_idx",
    "knee_angle_offset_degrees",
    "joints_limit_offset_degrees",
    "robot_links",
    "derived_bodies",
    "virtual_frames",
    "key_frame_config",
    "ik_match_table",
    "contact_links",
    "contact_points",
    "contact_frame_targets",
    "contact_vel_calculate_window",
    "contact_vel_threshold",
    "contact_height_threshold",
    "contact_height_lpf_alpha",
    "contact_pos_fixed_factor",
    "ground_clearance_m",
    "ground_clearance_contact_aware",
    "ground_clearance_max_drop_m",
    "arm_posture_cost",
    "posture_cost",
    "posture_cost_by_source",
    "posture_target_joint_map_by_source",
    "ik_orientation_cost_by_source",
    "ik_step_size",
    "ik_max_iter",
    "ik_convergence_threshold",
    "ik_max_joint_step_degrees",
    "ik_max_root_step",
    "ik_temporal_posture_cost",
    "collision_avoidance",
    "ground_clearance_postprocess",
}

# 这四个 contact_* 实际由源侧配置读取；写在目标配置里不会生效。
TARGET_IGNORED_CONTACT_KEYS = {
    "contact_vel_calculate_window",
    "contact_vel_threshold",
    "contact_height_threshold",
    "contact_height_lpf_alpha",
}


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_body_pairs(data: dict[str, Any], section: str, errors: list[str]) -> None:
    value = data.get(section)
    if value is None:
        return
    if not isinstance(value, dict):
        errors.append(f"{section} 必须是映射")
        return
    for name, pair in value.items():
        if not isinstance(pair, (list, tuple)) or len(pair) != 2 or not all(isinstance(item, str) for item in pair):
            errors.append(f"{section}.{name} 必须是两个字符串组成的列表")


def _validate_virtual_frames(data: dict[str, Any], errors: list[str]) -> None:
    value = data.get("virtual_frames")
    if value is None:
        return
    if not isinstance(value, dict):
        errors.append("virtual_frames 必须是映射")
        return
    for name, entry in value.items():
        if not isinstance(entry, dict) or "parent" not in entry or "pos" not in entry:
            errors.append(f"virtual_frames.{name} 必须包含 parent 与 pos")
            continue
        if not isinstance(entry["parent"], str):
            errors.append(f"virtual_frames.{name}.parent 必须是字符串")
        position = entry["pos"]
        if not isinstance(position, (list, tuple)) or len(position) != 3 or not all(_is_number(item) for item in position):
            errors.append(f"virtual_frames.{name}.pos 必须是 3 个数值")


def _validate_ik_match_table(data: dict[str, Any], errors: list[str]) -> None:
    value = data.get("ik_match_table")
    if value is None:
        errors.append("缺少 ik_match_table")
        return
    if not isinstance(value, dict):
        errors.append("ik_match_table 必须是映射")
        return
    for name, entry in value.items():
        if not isinstance(entry, (list, tuple)) or len(entry) != 3:
            errors.append(f"ik_match_table.{name} 必须是 [frame, 位置权重, 旋转权重]")
            continue
        if not isinstance(entry[0], str) or not _is_number(entry[1]) or not _is_number(entry[2]):
            errors.append(f"ik_match_table.{name} 的 frame/权重类型无效")


def _validate_posture_target_joint_map(data: dict[str, Any], errors: list[str]) -> None:
    value = data.get("posture_target_joint_map_by_source")
    if value is not None:
        if not isinstance(value, dict):
            errors.append("posture_target_joint_map_by_source 必须是按源类型分组的映射")
        else:
            for profile, mapping in value.items():
                if not isinstance(profile, str) or not isinstance(mapping, dict):
                    errors.append(f"posture_target_joint_map_by_source.{profile} 必须是关节映射")
                    continue
                for target_name, spec in mapping.items():
                    if not isinstance(target_name, str) or not target_name:
                        errors.append(f"posture_target_joint_map_by_source.{profile} 含有无效目标关节名")
                    elif isinstance(spec, str) and spec:
                        continue
                    elif isinstance(spec, dict) and isinstance(spec.get("source"), str) and spec["source"]:
                        for field in ("scale", "offset"):
                            if field in spec and not _is_number(spec[field]):
                                errors.append(f"posture_target_joint_map_by_source.{profile}.{target_name}.{field} 必须是数值")
                    else:
                        errors.append(f"posture_target_joint_map_by_source.{profile}.{target_name} 必须是源关节名或 source/scale/offset 映射")

    orientation_costs = data.get("ik_orientation_cost_by_source")
    if orientation_costs is not None:
        if not isinstance(orientation_costs, dict):
            errors.append("ik_orientation_cost_by_source 必须是按源类型分组的映射")
        else:
            for profile, costs in orientation_costs.items():
                if not isinstance(profile, str) or not isinstance(costs, dict):
                    errors.append(f"ik_orientation_cost_by_source.{profile} 必须是关键点到权重的映射")
                    continue
                for keypoint, weight in costs.items():
                    if not isinstance(keypoint, str) or not keypoint or not _is_number(weight) or weight < 0:
                        errors.append(f"ik_orientation_cost_by_source.{profile}.{keypoint} 必须是非负数值")


def _validate_posture_cost(data: dict[str, Any], errors: list[str]) -> None:
    value = data.get("posture_cost")
    if value is not None:
        if not isinstance(value, dict):
            errors.append("posture_cost 必须是映射")
        else:
            for name, weight in value.items():
                if not isinstance(name, str) or not _is_number(weight) or weight < 0:
                    errors.append(f"posture_cost.{name} 必须是非负数值")

    by_source = data.get("posture_cost_by_source")
    if by_source is None:
        return
    if not isinstance(by_source, dict):
        errors.append("posture_cost_by_source 必须是映射")
        return
    for profile, weights in by_source.items():
        if not isinstance(profile, str) or not isinstance(weights, dict):
            errors.append(f"posture_cost_by_source.{profile} 必须是 关节->权重 映射")
            continue
        for name, weight in weights.items():
            if not isinstance(name, str) or not _is_number(weight) or weight < 0:
                errors.append(f"posture_cost_by_source.{profile}.{name} 必须是非负数值")


def _validate_contact_points(data: dict[str, Any], errors: list[str]) -> None:
    value = data.get("contact_points")
    if value is None:
        return
    if not isinstance(value, dict):
        errors.append("contact_points 必须是映射")
        return
    for name, entry in value.items():
        if isinstance(entry, str):
            continue
        if not isinstance(entry, dict):
            errors.append(f"contact_points.{name} 必须是字符串或映射")
            continue
        if "body" in entry and not isinstance(entry["body"], str):
            errors.append(f"contact_points.{name}.body 必须是字符串")
        if "geom" in entry and not isinstance(entry["geom"], str):
            errors.append(f"contact_points.{name}.geom 必须是字符串")
        if "body" not in entry and "geom" not in entry and "local_offset" not in entry:
            errors.append(f"contact_points.{name} 必须声明 body 或 geom")


def _validate_contact_frame_targets(data: dict[str, Any], errors: list[str]) -> None:
    value = data.get("contact_frame_targets")
    if value is None:
        return
    if not isinstance(value, dict):
        errors.append("contact_frame_targets 必须是映射")
        return
    for name, entry in value.items():
        if not isinstance(entry, dict):
            errors.append(f"contact_frame_targets.{name} 必须是映射")
            continue
        if not isinstance(entry.get("frame"), str) or not entry["frame"].strip():
            errors.append(f"contact_frame_targets.{name}.frame 必须是非空字符串")
        if entry.get("frame_type") not in {"body", "site"}:
            errors.append(f"contact_frame_targets.{name}.frame_type 必须是 body 或 site")
        if not isinstance(entry.get("source_keypoint"), str) or not entry["source_keypoint"].strip():
            errors.append(f"contact_frame_targets.{name}.source_keypoint 必须是非空字符串")
        if "position_cost" in entry and (
            not _is_number(entry["position_cost"]) or entry["position_cost"] < 0
        ):
            errors.append(f"contact_frame_targets.{name}.position_cost 必须是非负数值")


def _validate_collision_avoidance(data: dict[str, Any], errors: list[str]) -> None:
    value = data.get("collision_avoidance")
    if value is None:
        return
    if not isinstance(value, dict):
        errors.append("collision_avoidance 必须是映射")
        return
    for key in ("enabled", "ground_enabled", "self_collision_enabled"):
        if key in value and not isinstance(value[key], bool):
            errors.append(f"collision_avoidance.{key} 必须是布尔值")
    for key in ("ground_margin_m", "self_margin_m", "activation_distance_m"):
        if key in value and (not _is_number(value[key]) or value[key] < 0):
            errors.append(f"collision_avoidance.{key} 必须是非负数值")
    for key in ("gain", "recovery_gain"):
        if key in value and (
            not _is_number(value[key]) or not 0 < value[key] <= 1
        ):
            errors.append(f"collision_avoidance.{key} 必须在 (0, 1] 范围内")
    if "ground_geom" in value and (
        not isinstance(value["ground_geom"], str) or not value["ground_geom"].strip()
    ):
        errors.append("collision_avoidance.ground_geom 必须是非空字符串")
    pairs = value.get("exclude_self_collision_pairs", [])
    if not isinstance(pairs, list):
        errors.append("collision_avoidance.exclude_self_collision_pairs 必须是列表")
    else:
        for index, pair in enumerate(pairs):
            if (
                not isinstance(pair, (list, tuple))
                or len(pair) != 2
                or not all(isinstance(name, str) and name.strip() for name in pair)
            ):
                errors.append(
                    f"collision_avoidance.exclude_self_collision_pairs[{index}] 必须是两个几何体名称"
                )


def validate_robot_config(path: Path, role: str = "target") -> dict[str, Any]:
    """校验机器人配置文件，返回 ok / errors / warnings。"""
    result: dict[str, Any] = {"ok": False, "role": role, "path": str(path), "errors": [], "warnings": []}
    errors: list[str] = result["errors"]
    warnings: list[str] = result["warnings"]
    if not path.is_file():
        errors.append(f"配置文件不存在：{path}")
        return result
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as error:
        errors.append(f"配置不是有效 YAML：{error}")
        return result
    if not isinstance(data, dict):
        errors.append("配置顶层必须是映射")
        return result

    unknown = sorted(set(data) - KNOWN_ROBOT_CONFIG_KEYS)
    if unknown:
        errors.append("未知顶层字段：" + ", ".join(unknown))

    robot_xml_path = data.get("robot_xml_path")
    if not isinstance(robot_xml_path, str) or not robot_xml_path.strip():
        errors.append("缺少 robot_xml_path 或类型不是字符串")
    if "robot_links" not in data:
        errors.append("缺少 robot_links")
    if "contact_links" in data and not isinstance(data["contact_links"], (list, tuple)):
        errors.append("contact_links 必须是列表")
    _validate_body_pairs(data, "robot_links", errors)
    _validate_body_pairs(data, "derived_bodies", errors)
    _validate_virtual_frames(data, errors)
    if role == "target":
        _validate_ik_match_table(data, errors)
    _validate_posture_cost(data, errors)
    _validate_posture_target_joint_map(data, errors)
    _validate_contact_points(data, errors)
    _validate_contact_frame_targets(data, errors)
    _validate_collision_avoidance(data, errors)

    step_limits = data.get("ik_max_joint_step_degrees")
    if step_limits is not None:
        if not isinstance(step_limits, dict):
            errors.append("ik_max_joint_step_degrees 必须是关节名称子串到角度的映射")
        else:
            for pattern, degrees in step_limits.items():
                if not isinstance(pattern, str) or not pattern.strip() or not _is_number(degrees) or degrees <= 0:
                    errors.append(f"ik_max_joint_step_degrees.{pattern} 必须是正数")

    if "ik_temporal_posture_cost" in data and (
        not _is_number(data["ik_temporal_posture_cost"])
        or data["ik_temporal_posture_cost"] < 0
    ):
        errors.append("ik_temporal_posture_cost 必须是非负数值")
    root_step_limit = data.get("ik_max_root_step")
    if root_step_limit is not None:
        if not isinstance(root_step_limit, dict):
            errors.append("ik_max_root_step 必须是映射")
        else:
            if "joint" in root_step_limit and (
                not isinstance(root_step_limit["joint"], str) or not root_step_limit["joint"].strip()
            ):
                errors.append("ik_max_root_step.joint 必须是非空字符串")
            for key in ("translation_m", "rotation_deg"):
                if key in root_step_limit and (
                    not _is_number(root_step_limit[key]) or root_step_limit[key] <= 0
                ):
                    errors.append(f"ik_max_root_step.{key} 必须是正数")
    if "ground_clearance_postprocess" in data and not isinstance(data["ground_clearance_postprocess"], bool):
        errors.append("ground_clearance_postprocess 必须是布尔值")

    for key in ("ik_step_size", "ik_convergence_threshold"):
        if key in data and not _is_number(data[key]):
            errors.append(f"{key} 必须是数值")
    if "ik_max_iter" in data and (not isinstance(data["ik_max_iter"], int) or data["ik_max_iter"] <= 0):
        errors.append("ik_max_iter 必须是正整数")

    if role == "target":
        for key in sorted(TARGET_IGNORED_CONTACT_KEYS & set(data)):
            warnings.append(f"{key} 在目标配置中不生效；实际值由源侧配置读取")

    result["ok"] = not errors
    return result
