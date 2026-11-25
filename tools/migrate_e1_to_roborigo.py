#!/usr/bin/env python3
# Copyright (c) 2026-2027 zh
"""
内容：
    使用当前 RoboRigo 重定向算法，将 E1 AMP 动作转换为 RoboRigo AMP 训练数据。
    读取 E1 npz，生成中间 CSV，执行关键点重定向和 IK，并输出 RoboRigo npz。
    默认按 --fps-in/--fps-out 固定帧率；--use-source-fps 按每个源文件的 fps 处理。

用法：
    python tools/migrate_e1_to_roborigo.py --use-source-fps --output-dir <dir>
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_DIR = Path("dataset/e1_amp")
DEFAULT_E1_XML = Path("asset/robot/e1_description/mjcf/e1.xml")
DEFAULT_OUTPUT_DIR = REPO_ROOT.parent / "roborigo-rl-mjlab/src/roborigo_rl_mjlab/assets/motions/roborigo/amp_omni"
ROBORIGO_XML = REPO_ROOT / "asset/robot/roborigo/mjcf/roborigo.xml"
ROBORIGO_JOINT_NAMES = (
    "left_thigh_pitch_joint", "left_thigh_roll_joint", "left_thigh_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_thigh_pitch_joint", "right_thigh_roll_joint",
    "right_thigh_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "torso_joint", "left_arm_pitch_joint", "left_arm_roll_joint", "left_arm_yaw_joint",
    "left_elbow_pitch_joint", "right_arm_pitch_joint", "right_arm_roll_joint", "right_arm_yaw_joint",
    "right_elbow_pitch_joint",
)
ROBORIGO_BODY_NAMES = (
    "base_link", "left_thigh_roll_link", "left_knee_link", "left_ankle_roll_link", "right_thigh_roll_link",
    "right_knee_link", "right_ankle_roll_link", "torso_link", "left_arm_roll_link", "left_elbow_pitch_link",
    "right_arm_roll_link", "right_elbow_pitch_link",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Migrate E1 AMP motions to RoboRigo AMP assets.")
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR, help="E1 AMP 数据目录；默认读取仓库内的 dataset/e1_amp。")
    parser.add_argument("--e1-xml", type=Path, default=DEFAULT_E1_XML)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fps-in", type=int, default=100)
    parser.add_argument("--fps-out", type=int, default=30)
    parser.add_argument(
        "--use-source-fps",
        action="store_true",
        help="按每个 E1 源 npz 自带的 fps 重定向并导出，不再统一使用 --fps-in/--fps-out。",
    )
    parser.add_argument(
        "--work-suffix",
        type=str,
        default="",
        help="中间 CSV/关键点文件名后缀，避免覆盖 output_data/robot_motion 下已有结果。",
    )
    parser.add_argument("--motion", nargs="*", help="Only process these input stems.")
    parser.add_argument("--keep-work", action="store_true", help="Keep intermediate files under the output directory.")
    return parser.parse_args()


def joint_names(xml_path: Path) -> tuple[str, ...]:
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    return tuple(model.joint(i).name for i in range(model.njnt) if model.jnt_type[i] != mujoco.mjtJoint.mjJNT_FREE)


def write_source_csv(source_path: Path, output_path: Path, expected_names: tuple[str, ...]) -> None:
    data = np.load(source_path)
    names = tuple(str(name) for name in data["joint_names"])
    if names != expected_names:
        raise ValueError(f"{source_path.name}: E1 joint order mismatch")
    values = np.concatenate((data["body_pos_w"][:, 0, :], data["body_quat_w"][:, 0][:, [1, 2, 3, 0]], data["joint_pos"]), axis=1)
    np.savetxt(output_path, values, delimiter=",", fmt="%.8f")


def write_config(template: Path, output_path: Path, replacements: dict[str, str]) -> None:
    text = template.read_text(encoding="utf-8")
    for key, value in replacements.items():
        replacement = f'{key}: "{value}"'
        text, count = re.subn(rf"(?m)^{re.escape(key)}:.*$", replacement, text, count=1)
        if count != 1:
            raise ValueError(f"Missing scalar config field: {key}")
    output_path.write_text(text, encoding="utf-8")


def run_command(command: list[str], cwd: Path) -> None:
    print("Running:", " ".join(command), flush=True)
    subprocess.run(command, cwd=cwd, check=True)


def csv_to_npz(csv_path: Path, output_path: Path, fps: int) -> None:
    data = np.loadtxt(csv_path, delimiter=",")
    data = data[None, :] if data.ndim == 1 else data
    if data.shape[1] != 7 + len(ROBORIGO_JOINT_NAMES):
        raise ValueError(f"{csv_path}: unexpected retarget CSV shape {data.shape}")
    qpos = np.empty_like(data)
    qpos[:, :3] = data[:, :3]
    qpos[:, 3:7] = data[:, [6, 3, 4, 5]]
    qpos[:, 7:] = data[:, 7:]
    if joint_names(ROBORIGO_XML) != ROBORIGO_JOINT_NAMES:
        raise ValueError("RoboRigo joint order mismatch")
    model = mujoco.MjModel.from_xml_path(str(ROBORIGO_XML))
    body_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name) for name in ROBORIGO_BODY_NAMES]
    if any(body_id < 0 for body_id in body_ids):
        raise ValueError("Missing RoboRigo body in MJCF")
    body_pos = np.empty((len(qpos), len(body_ids), 3), dtype=np.float32)
    body_quat = np.empty((len(qpos), len(body_ids), 4), dtype=np.float32)
    mj_data = mujoco.MjData(model)
    for frame, frame_qpos in enumerate(qpos):
        mj_data.qpos[:] = frame_qpos
        mujoco.mj_forward(model, mj_data)
        body_pos[frame] = mj_data.xpos[body_ids]
        body_quat[frame] = mj_data.xquat[body_ids]
    joint_pos = qpos[:, 7:].astype(np.float32)
    dt = 1.0 / fps
    joint_vel = np.gradient(joint_pos, dt, axis=0).astype(np.float32)
    body_lin_vel = np.gradient(body_pos, dt, axis=0).astype(np.float32)
    body_ang_vel = np.zeros_like(body_pos)
    if len(body_quat) > 2:
        for index in range(1, len(body_quat) - 1):
            prev, nxt = body_quat[index - 1], body_quat[index + 1]
            vec = prev[:, 0, None] * nxt[:, 1:] - nxt[:, 0, None] * prev[:, 1:] - np.cross(nxt[:, 1:], prev[:, 1:])
            norm = np.linalg.norm(vec, axis=1, keepdims=True)
            body_ang_vel[index] = vec / np.maximum(norm, 1e-8) * (2.0 * np.arctan2(norm[:, 0], np.clip(np.sum(prev * nxt, axis=1), -1.0, 1.0)) / (2.0 * dt))[:, None]
        body_ang_vel[0] = body_ang_vel[1]
        body_ang_vel[-1] = body_ang_vel[-2]
    np.savez_compressed(output_path, fps=np.asarray(fps), joint_pos=joint_pos, joint_vel=joint_vel,
                        body_pos_w=body_pos, body_quat_w=body_quat, body_lin_vel_w=body_lin_vel,
                        body_ang_vel_w=body_ang_vel, joint_names=np.asarray(ROBORIGO_JOINT_NAMES),
                        body_names=np.asarray(ROBORIGO_BODY_NAMES))


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.expanduser().resolve()
    e1_xml = args.e1_xml.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    expected_e1_joints = joint_names(e1_xml)
    sources = sorted(source_dir.glob("*.npz"))
    if args.motion:
        sources = [path for path in sources if path.stem in set(args.motion)]
    if not sources:
        raise FileNotFoundError(f"No E1 npz files found in {source_dir}")
    with tempfile.TemporaryDirectory(prefix="roborigo_e1_migration_") as temporary:
        work = Path(temporary)
        source_config = work / "e1.yaml"
        target_config = work / "roborigo.yaml"
        write_config(REPO_ROOT / "config/robot/e1_source.yaml", source_config, {
            "robot_xml_path": str(e1_xml), "keypoints_path": str(work / "unused_keypoints.pkl")})
        for source in sources:
            stem = source.stem
            work_stem = f"{stem}{args.work_suffix}"
            source_fps = float(np.asarray(np.load(source)["fps"]).reshape(-1)[0])
            fps_in = source_fps if args.use_source_fps else float(args.fps_in)
            fps_out = source_fps if args.use_source_fps else float(args.fps_out)
            if not np.isfinite(fps_in) or fps_in <= 0.0 or not np.isfinite(fps_out) or fps_out <= 0.0:
                raise ValueError(f"{source.name}: invalid fps in={fps_in} out={fps_out}")
            source_csv = work / f"{work_stem}_e1.csv"
            keypoints = work / f"{work_stem}_keypoints.pkl"
            write_config(REPO_ROOT / "config/robot/roborigo.yaml", target_config, {
                "robot_xml_path": str(ROBORIGO_XML), "keypoints_path": str(keypoints)})
            write_source_csv(source, source_csv, expected_e1_joints)
            print(f"[migrate] {stem}: source_fps={source_fps:g} fps_in={fps_in:g} fps_out={fps_out:g}", flush=True)
            run_command([sys.executable, str(REPO_ROOT / "scripts/robot_replay.py"), "--no-viewer", "--motion-file", str(source_csv), "--source-robot-config", str(source_config), "--target-robot-config", str(target_config), "--fps", f"{fps_in:g}", "--output-path", str(keypoints)], REPO_ROOT)
            run_command([sys.executable, str(REPO_ROOT / "scripts/robot_retarget.py"), "--config", str(target_config), "--no-render-debug", "--posture-profile", "e1"], REPO_ROOT)
            generated = REPO_ROOT / "output_data/robot_motion" / f"{work_stem}_roborigo.csv"
            if not generated.exists():
                raise FileNotFoundError(f"Retarget output not found: {generated}")
            csv_to_npz(generated, output_dir / f"{stem}.npz", fps_out)
            print(f"Wrote {output_dir / f'{stem}.npz'} ({fps_out:g} fps)", flush=True)
        if args.keep_work:
            kept = output_dir / ".migration_work"
            if kept.exists():
                shutil.rmtree(kept)
            shutil.copytree(work, kept)


if __name__ == "__main__":
    main()
