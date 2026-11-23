#!/usr/bin/env python3
# Copyright (c) 2026-2027 zh
"""
内容：
    使用 roborigo-retarget 将 PartyMimic G1 NPZ 动作转换为 RoboRigo NPZ 轨迹。
    逐片段执行 G1 关键点回放、RoboRigo IK、关节限位检查和 PartyMimic 格式导出。

用法：
    python tools/migrate_g1_to_roborigo.py --source-dir <G1动作目录> --output-dir <输出目录>
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import mujoco
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE_CONFIG = REPO_ROOT / "config/robot/g1.yaml"
DEFAULT_TARGET_CONFIG = REPO_ROOT / "config/robot/roborigo.yaml"
DEFAULT_TARGET_XML = REPO_ROOT / "asset/robot/roborigo/mjcf/roborigo.xml"
DEFAULT_G1_XML = REPO_ROOT / "asset/robot/g1_description/mjcf/g1.xml"
G1_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
    "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="将 PartyMimic G1 NPZ 动作重定向为 RoboRigo NPZ")
    parser.add_argument("--source-dir", type=Path, required=True, help="包含 G1 NPZ 动作的目录")
    parser.add_argument("--output-dir", type=Path, required=True, help="RoboRigo NPZ 输出目录")
    parser.add_argument("--work-dir", type=Path, default=None, help="中间文件目录；默认使用系统临时目录")
    parser.add_argument("--source-fps", type=float, default=50.0, help="仅对 qpos 格式输入使用的源帧率")
    parser.add_argument("--motion", nargs="*", help="只处理指定动作文件名，不含扩展名")
    parser.add_argument("--limit", type=int, default=0, help="最多处理的动作数；0 表示全部")
    parser.add_argument("--workers", type=int, default=8, help="并行动作处理进程数")
    parser.add_argument("--resume", action="store_true", help="跳过已存在且通过校验的输出文件")
    parser.add_argument("--keep-work", action="store_true", help="保留逐片段 CSV、关键点和 IK 输出")
    return parser.parse_args()


def scalar_config(text: str, key: str, value: str) -> str:
    lines = text.splitlines()
    prefix = f"{key}:"
    matches = [index for index, line in enumerate(lines) if line.startswith(prefix)]
    if len(matches) != 1:
        raise ValueError(f"Expected one {key} entry in RoboRigo config, found {len(matches)}")
    lines[matches[0]] = f'{key}: "{value}"'
    return "\n".join(lines) + "\n"


def model_joint_names(model: mujoco.MjModel) -> tuple[str, ...]:
    return tuple(
        model.joint(index).name
        for index in range(model.njnt)
        if model.jnt_type[index] != mujoco.mjtJoint.mjJNT_FREE
    )


def load_source(path: Path, g1_model: mujoco.MjModel, g1_names: tuple[str, ...], fallback_fps: float) -> tuple[np.ndarray, float]:
    with np.load(path) as data:
        has_pose_arrays = {"body_pos_w", "body_quat_w", "joint_pos"}.issubset(data.files)
        if has_pose_arrays:
            fps = float(np.asarray(data["fps"]).reshape(-1)[0]) if "fps" in data.files else fallback_fps
            root_pos = np.asarray(data["body_pos_w"][:, 0], dtype=np.float64)
            root_quat = np.asarray(data["body_quat_w"][:, 0], dtype=np.float64)
            joint_pos = np.asarray(data["joint_pos"], dtype=np.float64)
            if "joint_names" in data.files:
                stored_names = tuple(str(name) for name in data["joint_names"])
                if stored_names != g1_names:
                    raise ValueError("Source joint_names do not match the G1 model order")
        elif "qpos" in data.files:
            fps = fallback_fps
            qpos = np.asarray(data["qpos"], dtype=np.float64)
            if qpos.ndim != 2 or qpos.shape[1] != 7 + len(g1_names):
                raise ValueError(f"Unexpected raw qpos shape: {qpos.shape}")
            root_pos, root_quat, joint_pos = qpos[:, :3], qpos[:, 3:7], qpos[:, 7:]
        else:
            raise ValueError("NPZ must contain PartyMimic pose arrays or raw qpos")
    if not np.isfinite(fps) or fps <= 0.0:
        raise ValueError(f"Invalid source fps: {fps}")
    if root_pos.shape != (len(joint_pos), 3) or root_quat.shape != (len(joint_pos), 4):
        raise ValueError("Root pose and joint trajectory frame counts do not match")
    if joint_pos.shape[1] != len(g1_names) or g1_model.nq != 7 + len(g1_names):
        raise ValueError(f"G1 joint dimension mismatch: joints={joint_pos.shape}, model nq={g1_model.nq}")
    qpos = np.concatenate((root_pos, root_quat, joint_pos), axis=1)
    if len(qpos) < 2 or not np.isfinite(qpos).all():
        raise ValueError("Source trajectory is incomplete or contains non-finite values")
    return qpos, fps


def validate_target_qpos(qpos: np.ndarray, model: mujoco.MjModel) -> None:
    if qpos.ndim != 2 or qpos.shape[1] != model.nq or len(qpos) < 2:
        raise ValueError(f"Unexpected RoboRigo qpos shape: {qpos.shape}")
    if not np.isfinite(qpos).all():
        raise ValueError("RoboRigo trajectory contains non-finite values")
    for joint_id in range(model.njnt):
        if model.jnt_type[joint_id] == mujoco.mjtJoint.mjJNT_FREE:
            continue
        address = int(model.jnt_qposadr[joint_id])
        lower, upper = model.jnt_range[joint_id]
        values = qpos[:, address]
        if np.any(values < lower - 1e-5) or np.any(values > upper + 1e-5):
            raise ValueError(f"Joint limit violation: {model.joint(joint_id).name}")


def save_party_motion(path: Path, qpos: np.ndarray, fps: float, joint_names: tuple[str, ...]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    root_pos = qpos[:, None, :3].astype(np.float32)
    root_quat = qpos[:, None, 3:7].astype(np.float32)
    joint_pos = qpos[:, 7:].astype(np.float32)
    np.savez_compressed(
        path,
        fps=np.asarray([fps], dtype=np.float32),
        body_pos_w=root_pos,
        body_quat_w=root_quat,
        joint_pos=joint_pos,
        joint_names=np.asarray(joint_names),
        qpos=qpos.astype(np.float32),
    )


def run(command: list[str], log_path: Path) -> None:
    with log_path.open("w", encoding="utf-8") as log:
        result = subprocess.run(command, cwd=REPO_ROOT, stdout=log, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
        raise RuntimeError(f"Command failed ({result.returncode}): {' '.join(command)}\n" + "\n".join(tail))


def process_motion(
    source: Path,
    output: Path,
    work_root: Path,
    g1_model: mujoco.MjModel,
    g1_names: tuple[str, ...],
    target_model: mujoco.MjModel,
    target_names: tuple[str, ...],
    target_config_text: str,
    keep_work: bool,
    resume: bool,
    source_fps: float,
) -> dict:
    qpos, fps = load_source(source, g1_model, g1_names, source_fps)
    if len(target_names) != 21 or target_model.nq != 28:
        raise ValueError("RoboRigo model must have 21 active joints and nq=28")
    if target_names != model_joint_names(target_model):
        raise ValueError("RoboRigo joint order mismatch")
    if resume and output.is_file():
        with np.load(output) as data:
            required = {"fps", "body_pos_w", "body_quat_w", "joint_pos", "qpos", "joint_names"}
            if required.issubset(data.files):
                existing_qpos = np.asarray(data["qpos"], dtype=np.float64)
                existing_names = tuple(str(name) for name in data["joint_names"])
                existing_fps = float(np.asarray(data["fps"]).reshape(-1)[0])
                validate_target_qpos(existing_qpos, target_model)
                if (
                    existing_qpos.shape[0] == len(qpos)
                    and existing_names == target_names
                    and abs(existing_fps - fps) < 1e-6
                ):
                    return {"name": source.stem, "frames": len(qpos), "fps": fps, "status": "skipped"}

    stem = f"{source.stem}_from_g1"
    motion_work = work_root / source.stem
    motion_work.mkdir(parents=True, exist_ok=True)
    source_csv = motion_work / "source_g1.csv"
    keypoints = motion_work / f"{stem}_keypoints.pkl"
    target_config = motion_work / "roborigo.yaml"
    source_csv_values = qpos.copy()
    source_csv_values[:, 3:7] = qpos[:, [4, 5, 6, 3]]
    np.savetxt(source_csv, source_csv_values, delimiter=",", fmt="%.8f")
    config_text = scalar_config(target_config_text, "keypoints_path", str(keypoints.resolve()))
    target_config.write_text(config_text, encoding="utf-8")

    run([
        sys.executable, str(REPO_ROOT / "scripts/robot_replay.py"), "--no-viewer",
        "--motion-file", str(source_csv), "--source-robot-config", str(DEFAULT_SOURCE_CONFIG),
        "--target-robot-config", str(target_config), "--fps", f"{fps:g}",
        "--output-path", str(keypoints),
    ], motion_work / "replay.log")
    run([
        sys.executable, str(REPO_ROOT / "scripts/robot_retarget.py"),
        "--config", str(target_config), "--no-render-debug",
    ], motion_work / "retarget.log")
    target_csv = REPO_ROOT / "output_data/robot_motion" / f"{stem}_roborigo.csv"
    if not target_csv.is_file():
        raise FileNotFoundError(f"Retarget output was not generated: {target_csv}")
    csv_values = np.loadtxt(target_csv, delimiter=",", ndmin=2)
    if csv_values.shape[1] != target_model.nq:
        raise ValueError(f"Unexpected target CSV width: {csv_values.shape}")
    qpos_target = csv_values.copy()
    qpos_target[:, 3:7] = csv_values[:, [6, 3, 4, 5]]
    validate_target_qpos(qpos_target, target_model)
    save_party_motion(output, qpos_target, fps, target_names)
    if not keep_work:
        target_csv.unlink(missing_ok=True)
        for path in (source_csv, keypoints, target_config):
            path.unlink(missing_ok=True)
        try:
            motion_work.rmdir()
        except OSError:
            pass
    return {"name": source.stem, "frames": len(qpos_target), "fps": fps, "status": "written"}


def main() -> None:
    args = parse_args()
    source_dir = args.source_dir.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    sources = sorted(source_dir.glob("*.npz"))
    if args.motion:
        requested = set(args.motion)
        sources = [path for path in sources if path.stem in requested]
        missing = requested - {path.stem for path in sources}
        if missing:
            raise SystemExit(f"Missing requested motions: {sorted(missing)}")
    if args.limit > 0:
        sources = sources[:args.limit]
    if not sources:
        raise SystemExit(f"No source NPZ motions found under {source_dir}")

    g1_model = mujoco.MjModel.from_xml_path(str(DEFAULT_G1_XML))
    target_model = mujoco.MjModel.from_xml_path(str(DEFAULT_TARGET_XML))
    g1_names = model_joint_names(g1_model)
    if g1_names != G1_JOINT_NAMES:
        raise ValueError("G1 MJCF joint order differs from the PartyMimic 29-joint motion format")
    target_names = model_joint_names(target_model)
    target_config_text = DEFAULT_TARGET_CONFIG.read_text(encoding="utf-8")
    target_config = yaml.safe_load(target_config_text) or {}
    target_config["robot_xml_path"] = str(DEFAULT_TARGET_XML)
    target_config_text = target_config_text.replace(
        f'robot_xml_path: "{yaml.safe_load(DEFAULT_TARGET_CONFIG.read_text(encoding="utf-8"))["robot_xml_path"]}"',
        f'robot_xml_path: "{DEFAULT_TARGET_XML}"',
        1,
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    work_parent = args.work_dir.expanduser().resolve() if args.work_dir else None
    failures = []
    results = []

    if args.keep_work:
        work_root = work_parent or (output_dir / ".work")
        work_root.mkdir(parents=True, exist_ok=True)
        temporary_context = None
    else:
        if work_parent:
            work_parent.mkdir(parents=True, exist_ok=True)
            temporary_context = tempfile.TemporaryDirectory(prefix="roborigo_retarget_", dir=work_parent)
        else:
            temporary_context = tempfile.TemporaryDirectory(prefix="roborigo_retarget_")
        work_root = Path(temporary_context.__enter__())

    try:
        if args.workers < 1:
            raise SystemExit("--workers must be at least 1")

        def process(source: Path) -> dict:
            return process_motion(
                source, output_dir / f"{source.stem}.npz", work_root,
                g1_model, g1_names, target_model, target_names,
                target_config_text, args.keep_work, args.resume, args.source_fps,
            )

        with ThreadPoolExecutor(max_workers=args.workers) as executor:
            pending = {executor.submit(process, source): source for source in sources}
            for index, future in enumerate(as_completed(pending), start=1):
                source = pending[future]
                try:
                    result = future.result()
                    results.append(result)
                    print(f"[{index}/{len(sources)}] {source.name}: {result['status']} ({result['frames']} frames)", flush=True)
                except Exception as error:
                    failures.append({"name": source.stem, "error": f"{type(error).__name__}: {error}"})
                    print(f"[{index}/{len(sources)}] {source.name}: failed: {error}", flush=True)
    finally:
        if temporary_context is not None:
            temporary_context.cleanup()

    manifest_path = output_dir / "manifest.json"
    manifest_path.write_text(json.dumps({
        "robot": "roborigo",
        "dataset": "PartyMimic G1 motions retargeted with roborigo-retarget",
        "fps_by_motion": True,
        "joint_names": list(target_names),
        "source_dir": str(source_dir),
        "num_requested": len(sources),
        "num_written_or_skipped": len(results),
        "num_failed": len(failures),
        "clips": results,
        "failures": failures,
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if failures:
        raise SystemExit(f"Retargeting failed for {len(failures)} of {len(sources)} motions; see {manifest_path}")


if __name__ == "__main__":
    main()
