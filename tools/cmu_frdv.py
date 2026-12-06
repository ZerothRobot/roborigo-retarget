"""CMU MoCap 子集重定向（BVH 源）。

用法
    set CMU_ROOT=D:\\cmu-mocap          # 目录下需有 bvh\\*.bvh
    python tools/cmu_frdv.py --list data/cmu/manifests/locomotion_manifest.json \
                            --out out/loco_raw --fps 50

说明
    * 只支持 cgspeed 转换的 CMU BVH（单位：厘米级原始值，髋高约 17.9）。
      实测换算系数 0.056444：原始值 x 0.056444 = 米。
      注意不是 0.01（那是 LAFAN1 BVH 的系数），用错会让人体骨架小 5.6 倍。
    * CMU 的 AMC 源已弃用：ASF+AMC 正向运动学得到的腕点位置与机器人前臂长度不匹配，
      肘关节会被压到限位。需要这些片段时请改用手腕骨骼完整的 BVH 源。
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

REPO = Path(__file__).resolve().parent.parent
TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))

import yaml  # noqa: E402

from frdv import motion as M  # noqa: E402
from frdv.cli.common import (  # noqa: E402
    ik_config, per_clip_setup, robot_height, robot_points, target_offset,
)
from frdv.cli.retarget import _loader_opts  # noqa: E402
from frdv.retarget import Retargeter  # noqa: E402

import frdv_batch as FB  # noqa: E402

CMU_ROOT = Path(os.environ.get("CMU_ROOT", r"C:\cmu-mocap"))
ROBOT_YAML = REPO / "config" / "robot" / "roborigo.yaml"
XML = mjcf_path()

# Y-up -> Z-up：(x, y, z) -> (x, -z, y)
R_YUP2ZUP = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]

# CMU 骨架（cgspeed BVH 命名）-> 语义关键点
CMU_KEYPOINTS = {
    "pelvis": "Hips", "spine": "Spine",
    "left_hip": "LeftUpLeg", "left_knee": "LeftLeg",
    "left_ankle": "LeftFoot", "left_toe": "LeftToeBase",
    "right_hip": "RightUpLeg", "right_knee": "RightLeg",
    "right_ankle": "RightFoot", "right_toe": "RightToeBase",
    "left_shoulder": "LeftArm", "left_elbow": "LeftForeArm", "left_wrist": "LeftHand",
    "right_shoulder": "RightArm", "right_elbow": "RightForeArm", "right_wrist": "RightHand",
}


def dataset() -> dict:
    return {
        "name": "cmu",
        "format": "bvh",
        "units": 0.056444,          # 原始单位 -> 米
        "rotation": R_YUP2ZUP,
        "root": "Hips",
        "keypoints": dict(CMU_KEYPOINTS),
        "height": {"source": "frame0", "exclude": [], "margin": 0.0},
        "ground": {"mode": "clip", "margin": 0.0},
        "augmentation": True,
        "scale": {"mode": "limbs", "value": None, "per_axis": [1.0, 1.0, 1.0]},
        # 前臂/上臂方向标记：augmentation 打开时提供朝向约束
        "markers": [
            {"name": "LeftArmUp", "parent": "LeftArm", "offset": [0, 0, 3]},
            {"name": "LeftArmDown", "parent": "LeftArm", "offset": [0, 0, -3]},
            {"name": "LeftForeArmUp", "parent": "LeftForeArm", "offset": [0, 0, 3]},
            {"name": "LeftForeArmDown", "parent": "LeftForeArm", "offset": [0, 0, -3]},
            {"name": "RightArmUp", "parent": "RightArm", "offset": [0, 0, 3]},
            {"name": "RightArmDown", "parent": "RightArm", "offset": [0, 0, -3]},
            {"name": "RightForeArmUp", "parent": "RightForeArm", "offset": [0, 0, 3]},
            {"name": "RightForeArmDown", "parent": "RightForeArm", "offset": [0, 0, -3]},
        ],
        "upper_body_joints": ["Spine1", "Spine2", "Neck", "Neck1", "Head",
                              "LeftShoulder", "LeftArm", "LeftForeArm", "LeftHand",
                              "RightShoulder", "RightArm", "RightForeArm", "RightHand"],
        "manual_scale": None,
    }


def bvh_path(clip: str) -> Path:
    for cand in (CMU_ROOT / "bvh" / f"{clip}.bvh", CMU_ROOT / f"{clip}.bvh"):
        if cand.is_file():
            return cand
    raise FileNotFoundError(f"找不到 {clip}.bvh（CMU_ROOT={CMU_ROOT}）")


def build(clip: str, ds: dict, solver: dict, rb: dict) -> np.ndarray:
    mot = M.load(str(bvh_path(clip)), "bvh", **_loader_opts(ds))
    tg = M.build_targets(mot, ds, robot_height(rb), list(rb["keypoints"]),
                         extra_offset=target_offset(rb, ds),
                         robot_points=robot_points(rb))
    r = Retargeter(ik_config(rb, solver, tg.keypoints, ds, calibration=None))
    per_clip_setup(r, solver, tg.fps)
    return np.asarray(r.run(tg.X), dtype=np.float64)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", type=Path, required=True, help="子集清单 json")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--fps", type=float, default=50.0, help="输出帧率（训练约定 50）")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--check", action="store_true", help="只跑首段并打印诊断")
    a = ap.parse_args()

    rows = json.loads(a.list.read_text(encoding="utf-8"))
    if a.limit:
        rows = rows[: a.limit]
    rb = yaml.safe_load(ROBOT_YAML.read_text(encoding="utf-8"))
    solver = yaml.safe_load(
        (Path(os.environ.get("FRDV_LIB", "")) / "frdv" / "conf" / "solver" / "default.yaml")
        .read_text(encoding="utf-8"))
    ds = dataset()
    a.out.mkdir(parents=True, exist_ok=True)

    ok = fail = 0
    for i, rec in enumerate(rows, 1):
        clip = rec["clip"] if isinstance(rec, dict) else str(rec)
        dst = a.out / f"{clip}.npz"
        if dst.exists() and dst.stat().st_size > 1024:
            ok += 1
            continue
        try:
            q = build(clip, ds, solver, rb)
            src_fps = 120.0 if (isinstance(rec, dict) and rec.get("fps") == 120) else 60.0
            FB.qpos_to_npz(q, src_fps, XML, dst, resample_to=a.fps)
            ok += 1
            if a.check:
                print(f"  {clip}  {len(q)} 帧(源 {src_fps:.0f}Hz) -> "
                      f"{a.fps:.0f}Hz  根高p50 {np.median(q[:, 2]):.3f} m")
                print(f"    左膝 [{q[:, 10].min():.3f},{q[:, 10].max():.3f}]  "
                      f"左肘 [{q[:, 17].min():.3f},{q[:, 17].max():.3f}]")
                return 0
            if i % 20 == 0 or i == len(rows):
                print(f"  {i}/{len(rows)}  ok={ok} fail={fail}", flush=True)
        except Exception as exc:  # noqa: BLE001
            fail += 1
            print(f"  {clip} 失败: {type(exc).__name__}: {str(exc)[:110]}")
    print(f"完成 {ok}/{len(rows)}（失败 {fail}）-> {a.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
