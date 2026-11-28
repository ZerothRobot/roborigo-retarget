#!/usr/bin/env python3
# Copyright (c) 2026-2027 zh
"""
内容：
    把重定向动作 CSV 或原始动作骨架（BVH / GLB / 统一骨架 NPZ）渲染为并排 MP4。
    机器人视图使用机器人 MJCF；骨架视图使用胶囊与关节球绘制，二者可混合对比。

用法：
    python tool/render_video.py --out output_data/preview/demo.mp4 \
      --view robot:roborigo=output_data/robot_motion/walk_roborigo.csv \
      --view skeleton=/path/to/motion.bvh --fps 30 --stride 2
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
import yaml
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from roborigo_retarget import load_bundle  # noqa: E402

CAPSULE_RADIUS = 0.02
JOINT_RADIUS = 0.025
LEG_COLOR = np.array([0.22, 0.52, 0.92, 1.0], dtype=np.float32)
ARM_COLOR = np.array([0.95, 0.55, 0.20, 1.0], dtype=np.float32)
SPINE_COLOR = np.array([0.78, 0.80, 0.84, 1.0], dtype=np.float32)
ROOT_COLOR = np.array([1.00, 0.85, 0.20, 1.0], dtype=np.float32)


def build_stage():
    """空场景：地面、天空盒与三盏方向光。"""
    spec = mujoco.MjSpec()
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        pos=[0, 0, 0],
        rgba=[0.45, 0.45, 0.47, 1],
        contype=0,
        conaffinity=0,
    )
    spec.add_texture(
        name="skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.25, 0.32, 0.45],
        rgb2=[0.86, 0.89, 0.93],
        width=64,
        height=512,
    )
    for pos, direction, diffuse in (
        ([2.0, -3.0, 4.0], [-0.4, 0.6, -1.0], [0.75, 0.75, 0.75]),
        ([-3.0, -1.0, 2.0], [1.0, 0.3, -0.6], [0.30, 0.30, 0.34]),
        ([0.0, 3.0, 3.0], [0.0, -1.0, -0.8], [0.22, 0.22, 0.26]),
    ):
        spec.worldbody.add_light(
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=pos,
            dir=direction,
            diffuse=diffuse,
            specular=[0.1, 0.1, 0.1],
        )
    spec.visual.headlight.ambient = [0.18, 0.18, 0.20]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 1024
    return spec.compile()


def load_robot_model(config_rel: str) -> mujoco.MjModel:
    config = yaml.safe_load((ROOT / config_rel).read_text(encoding="utf-8"))
    spec = mujoco.MjSpec.from_file(str(ROOT / config["robot_xml_path"]))
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        pos=[0, 0, 0],
        rgba=[0.45, 0.45, 0.47, 1],
        contype=0,
        conaffinity=0,
    )
    spec.add_texture(
        name="skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.25, 0.32, 0.45],
        rgb2=[0.86, 0.89, 0.93],
        width=64,
        height=512,
    )
    for pos, direction, diffuse in (
        ([2.0, -3.0, 4.0], [-0.4, 0.6, -1.0], [0.75, 0.75, 0.75]),
        ([-3.0, -1.0, 2.0], [1.0, 0.3, -0.6], [0.30, 0.30, 0.34]),
        ([0.0, 3.0, 3.0], [0.0, -1.0, -0.8], [0.22, 0.22, 0.26]),
    ):
        spec.worldbody.add_light(
            type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
            pos=pos,
            dir=direction,
            diffuse=diffuse,
            specular=[0.1, 0.1, 0.1],
        )
    spec.visual.headlight.ambient = [0.18, 0.18, 0.20]
    spec.visual.headlight.diffuse = [0.25, 0.25, 0.25]
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 1024
    return spec.compile()


def camera(distance: float, azimuth: float, elevation: float) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = distance
    cam.azimuth = azimuth
    cam.elevation = elevation
    return cam


def label(image: np.ndarray, text: str) -> np.ndarray:
    frame = Image.fromarray(image)
    draw = ImageDraw.Draw(frame, "RGBA")
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 24)
    except OSError:
        font = ImageFont.load_default()
    box = draw.textbbox((14, 12), text, font=font)
    draw.rectangle([box[0] - 8, box[1] - 6, box[2] + 8, box[3] + 6], fill=(0, 0, 0, 140))
    draw.text((14, 12), text, fill=(255, 255, 255, 255), font=font)
    return np.asarray(frame)


def load_qpos_csv(path: Path) -> np.ndarray:
    rows = [[float(value) for value in row] for row in csv.reader(path.open()) if row]
    qpos = np.asarray(rows, dtype=np.float64)
    qpos[:, 3:7] = qpos[:, [6, 3, 4, 5]]  # xyzw -> wxyz
    return qpos


class RobotView:
    def __init__(self, config_rel: str, csv_path: Path, text: str, width: int, height: int,
                 distance: float, azimuth: float, elevation: float, start: int, end: int | None, stride: int):
        self.model = load_robot_model(config_rel)
        self.data = mujoco.MjData(self.model)
        self.qpos = load_qpos_csv(ROOT / csv_path)[start:end][::stride]
        self.cam = camera(distance, azimuth, elevation)
        self.cam.trackbodyid = -1
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.text = text
        self.base_id = next(
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in ("base_link", "pelvis", "torso_link")
            if mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name) >= 0
        )

    def frames(self) -> int:
        return len(self.qpos)

    def frame(self, index: int) -> np.ndarray:
        self.data.qpos[:] = self.qpos[index]
        mujoco.mj_forward(self.model, self.data)
        base = self.data.xpos[self.base_id]
        self.cam.lookat[:] = [base[0], base[1], base[2] + 0.25]
        self.renderer.update_scene(self.data, camera=self.cam)
        return label(self.renderer.render().copy(), self.text)

    def close(self) -> None:
        self.renderer.close()


class SkeletonView:
    def __init__(self, motion_path: Path, text: str, width: int, height: int,
                 distance: float, azimuth: float, elevation: float, start: int, end: int | None, stride: int):
        self.bundle = load_bundle(ROOT / motion_path).select(start, end, stride)
        self.model = build_stage()
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.cam = camera(distance, azimuth, elevation)
        self.renderer = mujoco.Renderer(self.model, height=height, width=width)
        self.text = text
        self.parents = self.bundle.parents
        self.colors = []
        for bone_index, name in enumerate(self.bundle.bone_names):
            parent = int(self.parents[bone_index])
            if name.startswith("EndSite") and parent >= 0:
                self.colors.append(self.colors[parent])
            else:
                self.colors.append(self._color_for(name))
        self.radius = 0.02

    @staticmethod
    def _color_for(name: str) -> np.ndarray:
        lower = name.lower()
        if any(key in lower for key in ("leg", "hip", "knee", "ankle", "foot", "toe", "upleg")):
            return LEG_COLOR
        if any(key in lower for key in ("arm", "elbow", "wrist", "hand", "shoulder", "collar")):
            return ARM_COLOR
        if any(key in lower for key in ("root", "pelvis", "hips")):
            return ROOT_COLOR
        return SPINE_COLOR

    def frames(self) -> int:
        return self.bundle.positions.shape[0]

    def _draw(self, scene: mujoco.MjvScene, index: int) -> None:
        positions = self.bundle.positions[index]
        for bone_index, parent in enumerate(self.parents):
            if parent < 0:
                continue
            start = positions[parent]
            end = positions[bone_index]
            delta = end - start
            length = float(np.linalg.norm(delta))
            if length < 1e-4:
                continue
            direction = delta / length
            rotation = self._rotation_to(direction)
            half = max(0.002, 0.5 * length - self.radius * 0.5)
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom,
                type=mujoco.mjtGeom.mjGEOM_CAPSULE,
                size=np.array([self.radius, half, 0.0], dtype=np.float64),
                pos=(0.5 * (start + end)).astype(np.float64),
                mat=rotation,
                rgba=self.colors[bone_index],
            )
            scene.ngeom += 1
            if scene.ngeom >= scene.maxgeom:
                return
        for bone_index, position in enumerate(positions):
            if scene.ngeom >= scene.maxgeom:
                return
            geom = scene.geoms[scene.ngeom]
            mujoco.mjv_initGeom(
                geom,
                type=mujoco.mjtGeom.mjGEOM_SPHERE,
                size=np.array([self.radius * 1.1, 0.0, 0.0], dtype=np.float64),
                pos=position.astype(np.float64),
                mat=np.eye(3).flatten(),
                rgba=self.colors[bone_index],
            )
            scene.ngeom += 1

    @staticmethod
    def _rotation_to(direction: np.ndarray) -> np.ndarray:
        source = np.array([0.0, 0.0, 1.0])
        cross = np.cross(source, direction)
        dot = float(np.clip(np.dot(source, direction), -1.0, 1.0))
        if np.linalg.norm(cross) < 1e-9:
            matrix = np.eye(3) if dot > 0 else np.diag([1.0, -1.0, -1.0])
        else:
            matrix = Rotation.from_rotvec(cross / np.linalg.norm(cross) * np.arccos(dot)).as_matrix()
        return matrix.flatten()

    def frame(self, index: int) -> np.ndarray:
        root = self.bundle.positions[index, self.bundle.root_index]
        self.cam.lookat[:] = [root[0], root[1], max(0.7, 0.55 * root[2] + 0.45)]
        self.renderer.update_scene(self.data, camera=self.cam)
        self._draw(self.renderer.scene, index)
        return label(self.renderer.render().copy(), self.text)

    def close(self) -> None:
        self.renderer.close()


def parse_view(spec: str) -> tuple[str, str, str]:
    if ":" in spec:
        kind, rest = spec.split(":", 1)
    elif "=" in spec:
        kind, rest = spec.split("=", 1)
    else:
        raise ValueError(f"视图参数缺少分隔符：{spec}")
    if kind == "robot":
        name, path = rest.split("=", 1)
        return "robot", name, path
    if kind == "skeleton":
        return "skeleton", "", rest
    raise ValueError(f"未知视图类型：{kind}（应为 robot:<name>=<csv> 或 skeleton:<path>）")


def main() -> None:
    parser = argparse.ArgumentParser(description="Render robot retarget CSV and/or raw motion skeletons to MP4.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--view", action="append", required=True, help="robot:<name>=<csv> 或 skeleton:<bvh|glb|npz>")
    parser.add_argument("--label", action="append", default=[])
    parser.add_argument("--distance", action="append", type=float, default=[])
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--azimuth", type=float, default=135.0)
    parser.add_argument("--elevation", type=float, default=-8.0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--start", type=int, default=0)
    parser.add_argument("--end", type=int, default=0)
    parser.add_argument("--stride", type=int, default=1)
    args = parser.parse_args()

    end = args.end if args.end > 0 else None
    views = []
    for index, spec in enumerate(args.view):
        kind, name, path = parse_view(spec)
        text = args.label[index] if index < len(args.label) else (name or Path(path).stem)
        default_distance = 2.0 if kind == "robot" else 3.0
        distance = args.distance[index] if index < len(args.distance) else default_distance
        if kind == "robot":
            views.append(RobotView(f"config/robot/{name}.yaml", Path(path), text, args.width, args.height,
                                   distance, args.azimuth, args.elevation, args.start, end, args.stride))
        else:
            views.append(SkeletonView(Path(path), text, args.width, args.height,
                                      distance, args.azimuth, args.elevation, args.start, end, args.stride))

    total = min(view.frames() for view in views)
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(str(out_path), fps=args.fps / args.stride, codec="libx264", quality=7,
                                macro_block_size=None)
    try:
        for index in range(total):
            frames = [view.frame(index) for view in views]
            writer.append_data(frames[0] if len(frames) == 1 else np.hstack(frames))
    finally:
        writer.close()
        for view in views:
            view.close()
    print(f"wrote {args.out}: {total} frames, {args.fps / args.stride:g} fps")


if __name__ == "__main__":
    main()
