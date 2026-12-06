"""用 FRDV 2.0 把动作重定向到 RoboRigo（训练版模型），输出与训练兼容的 npz。

为什么用 FRDV
    - 逐帧 SQP + 位置跟踪，只吃位置目标（Targets.X），不依赖源骨架朝向
      —— 这正好绕开 CMU AMC 的朝向约定问题
    - scale.mode=limbs：按每段肢体的比例逐段缩放，比例天然匹配机器人
      —— 这解决了 GMR 逐骨朝向匹配导致的膝内扣
    - foot_points 每只脚 4 个角点 + ground_points=auto + capsule_ground
      —— 脚掌贴平和防穿地是求解器内建的，不用我再后处理
    - 原生支持整段并行，速度约 2 µs/帧

实现要点
    - 复用 FRDV 自己的 ik_config / per_clip_setup / build_targets，保证与它的 CLI 同一条路径
    - 不用 hydra：把 yaml 读成普通 dict 直接喂给 run 逻辑
    - qpos -> 训练 npz 用 MuJoCo FK，字段与 convert_roborigo_motions.py 对齐
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
from robot_model import mjcf_path

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

LIBS = Path(os.environ.get("FRDV_LIB", ""))
REPO = Path(__file__).resolve().parent.parent
XML = mjcf_path()
ROBOT_YAML = REPO / "config" / "robot" / "roborigo.yaml"

sys.path.insert(0, str(LIBS))

import yaml  # noqa: E402
from frdv import motion as M  # noqa: E402
from frdv.retarget import Retargeter  # noqa: E402
from frdv.cli.common import (  # noqa: E402
    ik_config, per_clip_setup, robot_height, robot_points, target_offset,
    validate_robot,
)
from frdv.cli.retarget import _loader_opts  # noqa: E402

CONF = LIBS / "frdv" / "conf"

JOINT_NAMES = (
    "left_thigh_pitch_joint", "left_thigh_roll_joint", "left_thigh_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_thigh_pitch_joint", "right_thigh_roll_joint", "right_thigh_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "torso_joint", "left_arm_pitch_joint", "left_arm_roll_joint", "left_arm_yaw_joint",
    "left_elbow_pitch_joint", "right_arm_pitch_joint", "right_arm_roll_joint",
    "right_arm_yaw_joint", "right_elbow_pitch_joint",
)
BODY_NAMES = (
    "base_link", "left_thigh_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_thigh_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_arm_roll_link", "left_elbow_pitch_link", "right_arm_roll_link", "right_elbow_pitch_link",
)


def load_yaml(p: Path) -> dict:
    return yaml.safe_load(Path(p).read_text(encoding="utf-8")) or {}


def build_cfg(dataset: str, data_glob: str, fps_out: float) -> dict:
    ds = load_yaml(CONF / "dataset" / f"{dataset}.yaml")
    scale = load_yaml(CONF / "scaling" / "auto.yaml")
    # scaling/*.yaml 顶部的 "@package dataset.scale" 只是 hydra 指令，这里手工合并
    ds["scale"] = {k: v for k, v in scale.items() if not str(k).startswith("@")}
    ds.setdefault("manual_scale", None)
    # FRDV 默认 ground.mode=frame0（只按首帧接地），整段动作会漂起来；
    # 改成 clip（整段最低点接地）后 p5 从 +45mm 落到 0 附近。
    ds["ground"] = {"mode": "clip", "margin": 0.0}
    # 手臂链有 3 个关节（roll/yaw/elbow）但只有肩、肘两个位置约束，
    # 欠定的那 1 个自由度会被正则项压回零位，导致肘关节恒为 0。
    # 开启 augmentation 引入前臂方向标记后，肘关节才可解。
    ds["augmentation"] = True
    if isinstance(ds.get("scale"), dict) and str(ds["scale"].get("value", "")).startswith("${"):
        ds["scale"]["value"] = None
    rb = load_yaml(ROBOT_YAML)
    solver = load_yaml(CONF / "solver" / "default.yaml")
    return {"dataset": ds, "robot": rb, "solver": solver, "data": data_glob}


def retarget_one(path: Path, cfg: dict, motion_format: str) -> np.ndarray:
    ds, rb, solver = cfg["dataset"], cfg["robot"], cfg["solver"]
    mot = M.load(str(path), motion_format, **_loader_opts(ds))
    tg = M.build_targets(
        mot, ds, robot_height(rb), list(rb["keypoints"]),
        extra_offset=target_offset(rb, ds), robot_points=robot_points(rb),
    )
    r = Retargeter(ik_config(rb, solver, tg.keypoints, ds, calibration=None))
    per_clip_setup(r, solver, tg.fps)
    return np.asarray(r.run(tg.X), dtype=np.float64)


def qpos_to_npz(qpos: np.ndarray, fps: float, xml: Path, dst: Path,
                resample_to: float | None = None) -> int:
    """qpos 轨迹 -> 训练兼容 npz。

    fps 是 qpos 轨迹自身的帧率；resample_to 给定时先重采样到该帧率再写出，
    保证与训练侧约定（50 Hz）一致。CMU 源有 60/120 两种帧率，必须显式重采样。
    """
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    joints = np.stack([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES])
    qadr = np.array([m.jnt_qposadr[j] for j in joints])
    dadr = np.array([m.jnt_dofadr[j] for j in joints])
    bidx = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in BODY_NAMES])
    T = len(qpos)
    jp = np.zeros((T, 21), np.float32)
    jv = np.zeros((T, 21), np.float32)
    bp = np.zeros((T, 12, 3), np.float32)
    bq = np.zeros((T, 12, 4), np.float32)
    bl = np.zeros((T, 12, 3), np.float32)
    ba = np.zeros((T, 12, 3), np.float32)
    for t in range(T):
        d.qpos[:] = qpos[t]
        mujoco.mj_forward(m, d)
        jp[t] = d.qpos[qadr]
        jv[t] = d.qvel[dadr]
        bp[t] = d.xpos[bidx]
        bq[t] = d.xquat[bidx]
        bl[t] = d.cvel[bidx][:, 3:6]
        ba[t] = d.cvel[bidx][:, 0:3]
    if T > 1:
        jv[0] = jv[1]
    if resample_to is not None and abs(float(resample_to) - float(fps)) > 1e-6:
        import sys as _sys
        _sys.path.insert(0, str(Path(__file__).resolve().parent))
        from resample_fps import resample as _rs
        out = _rs(dict(fps=np.float64(fps), joint_pos=jp, joint_vel=jv,
                       body_pos_w=bp, body_quat_w=bq,
                       body_lin_vel_w=bl, body_ang_vel_w=ba), float(resample_to))
        jp = out["joint_pos"]; jv = out["joint_vel"]
        bp = out["body_pos_w"]; bq = out["body_quat_w"]
        bl = out["body_lin_vel_w"]; ba = out["body_ang_vel_w"]
        fps = float(resample_to); T = len(jp)
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        dst, fps=np.float64(fps), joint_pos=jp, joint_vel=jv,
        body_pos_w=bp, body_quat_w=bq, body_lin_vel_w=bl, body_ang_vel_w=ba,
        joint_names=np.array(JOINT_NAMES), body_names=np.array(BODY_NAMES),
    )
    return T


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="lafan1")
    ap.add_argument("--format", default="bvh")
    ap.add_argument("--src", type=Path, required=True, help="BVH 目录或单个文件")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=50.0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="只跑首段并打印诊断")
    a = ap.parse_args()

    cfg = build_cfg(a.dataset, str(a.src), a.fps)
    probs = validate_robot(cfg["robot"])
    if probs:
        print("机器人配置问题:")
        for p in probs:
            print("  -", p)

    files = [a.src] if a.src.is_file() else sorted(a.src.glob("*.bvh"))
    if a.limit:
        files = files[: a.limit]
    a.out.mkdir(parents=True, exist_ok=True)
    ok = fail = 0
    for i, f in enumerate(files, 1):
        dst = a.out / f"{f.stem}.npz"
        if dst.exists() and dst.stat().st_size > 1024:
            ok += 1
            continue
        try:
            q = retarget_one(f, cfg, a.format)
            n = qpos_to_npz(q, a.fps, XML, dst)
            ok += 1
            if a.check:
                print(f"  {f.stem}: {len(q)} 帧 -> npz {n} 帧")
                print(f"    根高 p50 {np.median(q[:, 2]):.3f} m")
                print(f"    关节范围 左膝 [{q[:, 7 + 3].min():.3f}, {q[:, 7 + 3].max():.3f}]")
                return 0
            if i % 10 == 0 or i == len(files):
                print(f"  {i}/{len(files)}  ok={ok} fail={fail}", flush=True)
        except Exception as exc:  # noqa: BLE001
            fail += 1
            print(f"  {f.stem} 失败: {type(exc).__name__}: {str(exc)[:120]}")
    print(f"完成 {ok}/{len(files)}（失败 {fail}）-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
