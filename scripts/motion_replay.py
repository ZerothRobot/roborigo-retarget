#!/usr/bin/env python3
# Copyright (c) 2026-2027 zh
"""
内容：
    把 BVH / GLB / 统一骨架 NPZ 规范化为重定向关键点 pkl。
    复用 scripts/smpl_replay.py 的缩放、接触高度对齐与导出函数，不修改上游脚本。

用法：
    python scripts/motion_replay.py \
      --motion-file /path/to/motion.bvh \
      --robot-config config/robot/roborigo.yaml
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))
sys.path.insert(0, str(SCRIPTS_DIR.parent / "src"))

import mujoco
import numpy as np
import yaml

import smpl_replay
from roborigo_retarget import build_replay_bodies, contact_sequence, load_bundle
from roborigo_retarget.unified import align_link_quaternions, calibrate_keypoint_orientations


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Retarget BVH / GLB / unified-skeleton motion to a robot keypoint payload."
    )
    parser.add_argument("--motion-file", type=Path, required=True, help="源动作文件：.bvh / .glb / .gltf / .npz")
    parser.add_argument(
        "--source-type",
        choices=("auto", "bvh", "gltf", "unified"),
        default="auto",
        help="源格式；默认按扩展名判断",
    )
    parser.add_argument("--robot-config", type=Path, default=Path("config/robot/roborigo.yaml"))
    parser.add_argument("--skeleton-config", type=Path, default=Path("config/skeleton/skeleton.yaml"))
    parser.add_argument(
        "--aliases",
        type=Path,
        default=Path("config/skeleton/source_bone_mappings.yaml"),
        help="骨骼别名表",
    )
    parser.add_argument("--fps", type=float, default=0.0, help="目标帧率；0 表示保持源帧率")
    parser.add_argument("--unit", choices=("auto", "m", "cm", "mm"), default="auto", help="BVH 长度单位")
    parser.add_argument("--up-axis", choices=("auto", "y", "z"), default="auto", help="源坐标系上轴")
    parser.add_argument("--clip", type=int, default=0, help="GLB 动画片段下标")
    parser.add_argument("--sole-offset-m", type=float, default=0.055, help="足底相对踝关节的下移量")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=0, help="0 表示到最后一帧")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument(
        "--orientation-calibration",
        choices=("auto", "on", "off"),
        default="auto",
        help="关键点姿态校准：auto 对 GLB 开启、BVH/统一骨架关闭",
    )
    parser.add_argument("--output-path", type=Path, default=None)
    parser.add_argument("--print-summary", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    robot_config_path = args.robot_config.expanduser().resolve()
    skeleton_config_path = args.skeleton_config.expanduser().resolve()
    robot_mjcf_path = smpl_replay.load_path_config(robot_config_path, "robot_xml_path").expanduser().resolve()

    bundle = load_bundle(
        args.motion_file.expanduser().resolve(),
        source_format=args.source_type,
        unit=args.unit,
        up_axis=args.up_axis,
        fps=args.fps if args.fps > 0.0 else None,
        clip=args.clip,
    )
    end = args.end_frame if args.end_frame > 0 else None
    if args.start_frame or end or args.stride > 1:
        bundle = bundle.select(args.start_frame, end, args.stride)
    fps = float(bundle.framerate)

    positions, quaternions, resolved = build_replay_bodies(
        bundle,
        aliases_path=args.aliases.expanduser().resolve(),
        sole_offset_m=args.sole_offset_m,
    )
    quaternions, axis_alignment = align_link_quaternions(positions, quaternions, fps)

    contact_links = smpl_replay.load_yaml_body_list_config(skeleton_config_path, "contact_links")
    vel_window = smpl_replay.load_scalar_int_config(
        skeleton_config_path, "contact_vel_calculate_window", default=6
    )
    vel_threshold = smpl_replay.load_scalar_float_config(
        skeleton_config_path, "contact_vel_threshold", default=0.5
    )
    height_threshold = smpl_replay.load_scalar_float_config(
        skeleton_config_path, "contact_height_threshold", default=0.05
    )
    height_lpf_alpha = smpl_replay.load_scalar_float_config(
        skeleton_config_path, "contact_height_lpf_alpha", default=0.2
    )
    contact_positions, contact_speeds, contact_states = contact_sequence(
        positions,
        contact_names=contact_links,
        fps=fps,
        sole_offset_m=args.sole_offset_m,
        vel_window=vel_window,
        vel_threshold=vel_threshold,
        height_threshold=height_threshold,
    )

    robot_link_lengths = smpl_replay.compute_robot_link_lengths(
        config_path=robot_config_path,
        robot_mjcf_path=robot_mjcf_path,
    )
    (
        retarget_keypoints,
        retarget_quaternions,
        skeleton_link_vectors,
        _link_scales,
        _link_scale_is_static,
    ) = smpl_replay.build_retarget_keypoints(
        skeleton_positions=positions,
        skeleton_quaternions=quaternions,
        robot_link_lengths=robot_link_lengths,
        robot_config_path=robot_config_path,
        skeleton_config_path=skeleton_config_path,
    )
    robot_links = smpl_replay.load_robot_links_config(robot_config_path)
    knee_angle_offset_degrees = smpl_replay.load_scalar_float_config(
        robot_config_path, "knee_angle_offset_degrees", default=15.0
    )
    (
        retarget_keypoints,
        retarget_quaternions,
        extra_keypoint_names,
    ) = smpl_replay.append_robot_foot_keypoints(
        keypoints=retarget_keypoints,
        keypoint_quaternions=retarget_quaternions,
        robot_links=robot_links,
        robot_config_path=robot_config_path,
        robot_mjcf_path=robot_mjcf_path,
    )
    displacement_scale, robot_leg_length, skeleton_leg_length = smpl_replay.compute_leg_displacement_scale(
        robot_link_lengths=robot_link_lengths,
        skeleton_link_vectors=skeleton_link_vectors,
        knee_angle_offset_degrees=knee_angle_offset_degrees,
    )
    retarget_keypoints = smpl_replay.scale_keypoint_frame_displacements(
        keypoints=retarget_keypoints,
        displacement_scale=displacement_scale,
        root_keypoint_idx=0,
    )
    keypoint_names = ["hips_mean", *list(robot_links.keys()), *extra_keypoint_names]
    calibration: dict[str, object] | None = None
    apply_calibration = args.orientation_calibration == "on" or (
        args.orientation_calibration == "auto" and bundle.source_format in {"glb", "gltf"}
    )
    if apply_calibration:
        robot_model = mujoco.MjModel.from_xml_path(str(robot_mjcf_path))
        ik_match_table = yaml.safe_load(robot_config_path.read_text(encoding="utf-8")).get(
            "ik_match_table", {}
        )
        retarget_quaternions, calibration = calibrate_keypoint_orientations(
            retarget_keypoints,
            retarget_quaternions,
            keypoint_names,
            fps,
            robot_model,
            ik_match_table,
        )
    retarget_keypoints, _contact_height_offsets = smpl_replay.offset_keypoints_by_contact_height(
        keypoints=retarget_keypoints,
        keypoint_names=keypoint_names,
        contact_names=contact_links,
        contact_positions=contact_positions,
        contact_states=contact_states,
        height_lpf_alpha=height_lpf_alpha,
    )

    output_path = args.output_path
    if output_path is None:
        output_path = (
            Path("output_data/keypoints")
            / robot_config_path.stem
            / f"{args.motion_file.expanduser().resolve().stem}_keypoints.pkl"
        )
    smpl_replay.save_keypoints_pkl(
        output_path=output_path,
        keypoint_names=keypoint_names,
        positions=retarget_keypoints,
        quaternions=retarget_quaternions,
        fps=fps,
        contact_names=contact_links,
        contact_positions=contact_positions,
        contact_speeds=contact_speeds,
        contact_states=contact_states,
        contact_vel_window=vel_window,
        contact_vel_threshold=vel_threshold,
        contact_height_threshold=height_threshold,
    )

    print(f"source: {args.motion_file} ({bundle.source_format})")
    print(f"mapped_bones: {len(resolved)} / {len(bundle.bone_names)}  fps: {fps:g}  frames: {bundle.positions.shape[0]}")
    print(
        "displacement_scale: "
        f"{displacement_scale:.4f}  robot_leg: {robot_leg_length:.4f}  skeleton_leg: {skeleton_leg_length:.4f}"
    )
    print(f"contact_frames: {contact_states.sum(axis=0).tolist()}")
    print(f"axis_alignment_max_deg: {max(axis_alignment.values()):.2f}" if axis_alignment else "axis_alignment: skipped")
    if calibration is not None:
        print(
            "orientation_calibration: "
            f"reference_frame={calibration.get('reference_frame')} "
            f"keypoints={len(calibration.get('calibrated_keypoints', []))}"
        )
    else:
        print("orientation_calibration: disabled")
    print(f"Saved keypoints to: {output_path}")
    if args.print_summary:
        missing = [name for name in smpl_replay.REPLAY_BODY_NAMES if name not in resolved]
        print(f"derived_or_synthesized: {missing}")


if __name__ == "__main__":
    main()
