#!/usr/bin/env python3
# ---------------------------------------------------------------------------
# 本文件由 RoboRigo 编写，非上游 ccrpRepo/robot_retargeter 的内容。
# 见 THIRD_PARTY_NOTICES.md 的「本仓库所做的修改」一节。
# ---------------------------------------------------------------------------
"""把多个目标机器人的重定向结果并排渲染成 MP4 / 拼图，供人工校验。

场景构建沿用 ``scripts/multi_robot_visualize.py`` 的做法（合并 MJCF、网格地面、
前缀挂载、关闭碰撞），区别是不打开交互式窗口，而是离屏渲染（EGL）并加了相机
跟随，便于把 g1 与 RoboRigo 放进同一画面逐帧对比。

渲染只显示可视网格：合并场景时把碰撞几何（box / capsule 等凸包代理）统一改判到
专用渲染组并整组关闭，避免它们盖住可视网格。需要时可用 ``--show-collision`` 打开。

依赖：``mujoco``、``numpy``，视频模式另需 ``Pillow`` 与 ``imageio``（含
``imageio-ffmpeg``）。无显示器时需 ``MUJOCO_GL=egl``。

用法::

    # 全片段 MP4（g1 在左、RoboRigo 在右）
    MUJOCO_GL=egl python tool/render_compare.py \
        --motion dance1_subject2_from_g1 --robots g1 roborigo \
        --out output_data/preview/g1_vs_roborigo.mp4

    # 只渲染上半身特写片段
    MUJOCO_GL=egl python tool/render_compare.py \
        --motion dance1_subject2_from_g1 --start 1200 --end 1800 \
        --distance 2.8 --elevation -6 --lookat-z 0.5 \
        --out output_data/preview/arms_closeup.mp4

    # 抽帧拼图（PNG）
    MUJOCO_GL=egl python tool/render_compare.py --mode sheet --sheet-frames 8 \
        --out output_data/preview/contact_sheet.png
"""

from __future__ import annotations

import argparse
import math
import os
import sys
from pathlib import Path

import mujoco
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ROBOT_XML = {
    "g1": "asset/robot/g1_description/mjcf/g1.xml",
    "roborigo": "asset/robot/roborigo/mjcf/roborigo.xml",
}

# 碰撞体在合并场景时统一改判到该渲染组并整组关闭。本工具只做运动学预览，
# 碰撞几何是 box / capsule 等凸包代理，会盖住可视网格且与动作无关。
# 各模型的碰撞体原本都在 group 0，可视体在 group 1（g1）或 group 2（RoboRigo）；
# 这里按 contype/conaffinity 判定碰撞体，不依赖上游的分组习惯。
COLLISION_GEOM_GROUP = 3


def robot_xml_path(robot: str) -> Path:
    """按机器人名取 MJCF 路径；未知机器人时回落到 config/robot/<name>.yaml 的声明。"""
    if robot in ROBOT_XML:
        return PROJECT_ROOT / ROBOT_XML[robot]
    import yaml

    config_path = PROJECT_ROOT / "config" / "robot" / f"{robot}.yaml"
    if not config_path.is_file():
        raise SystemExit(f"[error] 未知机器人 {robot!r}：{config_path} 不存在")
    declared = yaml.safe_load(config_path.read_text(encoding="utf-8")).get("robot_xml_path")
    if not declared:
        raise SystemExit(f"[error] {config_path} 未声明 robot_xml_path")
    return PROJECT_ROOT / declared


def build_combined_spec(robots: list[str], offwidth: int, offheight: int) -> mujoco.MjSpec:
    """把多个机器人合并进一个场景（每个模型加 ``<robot>_`` 前缀，碰撞关闭）。"""
    spec = mujoco.MjSpec()
    spec.modelname = "multi_robot"
    spec.visual.global_.offwidth = offwidth
    spec.visual.global_.offheight = offheight
    spec.visual.headlight.ambient = [0.5, 0.5, 0.5]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.specular = [0.3, 0.3, 0.3]

    spec.add_texture(
        name="skybox",
        type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
        builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
        rgb1=[0.3, 0.5, 0.7],
        rgb2=[0.0, 0.0, 0.0],
        width=512,
        height=512,
    )

    grid_res, line_px = 256, 3
    grid = np.zeros((grid_res, grid_res, 4), dtype=np.uint8)
    grid[:, :, :3] = (100, 100, 100)
    grid[:, :, 3] = 255
    for sl in (np.s_[:line_px], np.s_[-line_px:], np.s_[:, :line_px], np.s_[:, -line_px:]):
        grid[sl][..., :3] = (50, 50, 50)
    tex = spec.add_texture(
        name="groundplane",
        type=mujoco.mjtTexture.mjTEXTURE_2D,
        width=grid_res,
        height=grid_res,
        nchannel=4,
    )
    tex.data = grid.reshape(-1).tobytes()
    spec.add_material(
        name="groundplane",
        textures=["", "groundplane"],
        texrepeat=[10, 10],
        texuniform=True,
        reflectance=0.0,
    )
    spec.worldbody.add_light(
        pos=[0, 0, 20.0],
        dir=[0, 0, -1],
        type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL,
        diffuse=[0.7, 0.7, 0.7],
        specular=[0.3, 0.3, 0.3],
    )
    spec.worldbody.add_geom(
        name="ground",
        type=mujoco.mjtGeom.mjGEOM_PLANE,
        size=[0, 0, 0.05],
        material="groundplane",
        pos=[0, 0, 0],
        # 显式关掉碰撞标记：下方按 contype/conaffinity 判定碰撞体，
        # 否则这块地面会被一并归入碰撞组而在渲染中消失。
        contype=0,
        conaffinity=0,
    )

    for robot in robots:
        robot_spec = mujoco.MjSpec.from_file(str(robot_xml_path(robot)))
        for joint in robot_spec.joints:
            if joint.type == mujoco.mjtJoint.mjJNT_FREE:
                joint.name = "floating_base_joint"
                break
        spec.attach(robot_spec, prefix=f"{robot}_", frame=spec.worldbody.add_frame())

    # 碰撞体（contype/conaffinity 非零者）归入专用渲染组并关闭碰撞；
    # 可视体保持原有分组不动。
    for geom in spec.geoms:
        if geom.contype or geom.conaffinity:
            geom.group = COLLISION_GEOM_GROUP
        geom.contype = 0
        geom.conaffinity = 0
    return spec


def load_motion(csv_path: Path) -> np.ndarray:
    """读入重定向输出的 CSV，并把基座四元数由 xyzw 换成 MuJoCo 的 wxyz。"""
    data = np.loadtxt(csv_path, delimiter=",")
    if data.ndim == 1:
        data = data[None, :]
    if data.shape[1] < 7:
        raise SystemExit(f"[error] {csv_path} 至少需要 7 列（pos3 + quat4）")
    qpos = data.copy()
    xyzw = data[:, 3:7]
    qpos[:, 3] = xyzw[:, 3]
    qpos[:, 4] = xyzw[:, 0]
    qpos[:, 5] = xyzw[:, 1]
    qpos[:, 6] = xyzw[:, 2]
    return qpos


def main() -> None:
    parser = argparse.ArgumentParser(
        description="并排渲染多个目标机器人的重定向结果（MP4 或抽帧拼图）。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--motion", default="dance1_subject2_from_g1",
                        help="output_data/robot_motion 下的动作名（默认 dance1_subject2_from_g1）")
    parser.add_argument("--robots", nargs="+", default=["g1", "roborigo"],
                        help="参与对比的机器人（默认 g1 roborigo），按给定顺序从左到右摆放")
    parser.add_argument("--mode", choices=["video", "sheet"], default="video",
                        help="video=写 MP4；sheet=抽帧拼成 PNG")
    parser.add_argument("--out", required=True, help="输出文件路径")
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--start", type=int, default=0, help="起始帧（含）")
    parser.add_argument("--end", type=int, default=-1, help="结束帧（不含），默认到片段末尾")
    parser.add_argument("--stride", type=int, default=1, help="每 N 帧取 1 帧")
    parser.add_argument("--fps", type=float, default=30.0, help="源数据帧率")
    parser.add_argument("--sheet-frames", type=int, default=8, help="sheet 模式的抽帧数量")
    parser.add_argument("--sheet-cols", type=int, default=4, help="sheet 模式的列数")
    parser.add_argument("--distance", type=float, default=4.2, help="相机距离（米）")
    parser.add_argument("--azimuth", type=float, default=90.0, help="相机方位角（度）")
    parser.add_argument("--elevation", type=float, default=-10.0, help="相机俯仰角（度）")
    parser.add_argument("--lookat-z", type=float, default=0.55, help="相机注视点高度（米）")
    parser.add_argument("--spacing", type=float, default=2.0, help="机器人之间的横向间距（米）")
    parser.add_argument("--label", action="store_true", help="在画面左上角标注帧号与机器人")
    parser.add_argument(
        "--show-collision",
        action="store_true",
        help="同时显示碰撞体（默认关闭：只显示可视网格）",
    )
    args = parser.parse_args()

    motion_dir = PROJECT_ROOT / "output_data" / "robot_motion"
    robots = list(args.robots)
    missing = [r for r in robots if not (motion_dir / f"{args.motion}_{r}.csv").is_file()]
    if missing:
        raise SystemExit(
            "[error] 缺少重定向输出："
            + ", ".join(str(motion_dir / f'{args.motion}_{r}.csv') for r in missing)
            + "\n        先跑 bash/retarget_from_robot.sh，或 bash/retarget_from_smplx.sh"
        )
    motions = {r: load_motion(motion_dir / f"{args.motion}_{r}.csv") for r in robots}
    n_frames = min(m.shape[0] for m in motions.values())
    end = n_frames if args.end < 0 else min(args.end, n_frames)

    off_w = max(1920, args.width)
    off_h = max(1080, args.height)
    model = build_combined_spec(robots, off_w, off_h).compile()
    data = mujoco.MjData(model)

    starts: dict[str, int] = {}
    dims: dict[str, int] = {}
    offsets: dict[str, tuple[float, float]] = {}
    cols = max(1, math.ceil(math.sqrt(len(robots))))
    rows = math.ceil(len(robots) / cols)
    for idx, robot in enumerate(robots):
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{robot}_floating_base_joint")
        if joint_id < 0:
            raise SystemExit(f"[error] 合并后的模型中找不到 {robot} 的浮动基座关节")
        starts[robot] = model.jnt_qposadr[joint_id]
        dims[robot] = motions[robot].shape[1]
        offsets[robot] = (
            (idx % cols - (cols - 1) / 2.0) * args.spacing,
            (idx // cols - (rows - 1) / 2.0) * args.spacing,
        )

    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    camera.distance = args.distance
    camera.azimuth = args.azimuth
    camera.elevation = args.elevation
    renderer = mujoco.Renderer(model, height=args.height, width=args.width)

    # 关掉碰撞体所在的渲染组（默认 geomgroup 全开）
    scene_option = mujoco.MjvOption()
    scene_option.geomgroup[COLLISION_GEOM_GROUP] = 1 if args.show_collision else 0

    try:
        from PIL import Image, ImageDraw
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(f"[error] 需要 Pillow：{exc}") from exc

    def render_frame(idx: int) -> Image.Image:
        xs, ys = [], []
        for robot in robots:
            start, dim = starts[robot], dims[robot]
            data.qpos[start : start + dim] = motions[robot][idx]
            data.qpos[start] += offsets[robot][0]
            data.qpos[start + 1] += offsets[robot][1]
            xs.append(data.qpos[start])
            ys.append(data.qpos[start + 1])
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        camera.lookat[:] = [float(np.mean(xs)), float(np.mean(ys)), args.lookat_z]
        renderer.update_scene(data, camera=camera, scene_option=scene_option)
        image = Image.fromarray(renderer.render().copy())
        if args.label:
            draw = ImageDraw.Draw(image)
            draw.rectangle([4, 4, 560, 26], fill=(0, 0, 0))
            draw.text(
                (10, 10),
                f"左→右: {', '.join(robots)}    frame={idx}  {idx / args.fps:.1f}s",
                fill=(255, 255, 0),
            )
        return image

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if args.mode == "video":
        import imageio.v2 as imageio

        frames = list(range(args.start, end, args.stride))
        if not frames:
            raise SystemExit("[error] 帧区间为空，检查 --start / --end / --stride")
        writer = imageio.get_writer(str(out_path), fps=args.fps / args.stride, macro_block_size=1, quality=8)
        try:
            for done, idx in enumerate(frames):
                writer.append_data(np.asarray(render_frame(idx)))
                if done % 400 == 0:
                    print(f"  {done}/{len(frames)}", flush=True)
        finally:
            writer.close()
        print(f"[done] {out_path}  frames={len(frames)}  {args.width}x{args.height}")
    else:
        idxs = np.linspace(args.start, end - 1, args.sheet_frames).astype(int)
        tiles = [render_frame(int(i)) for i in idxs]
        cols_n = max(1, args.sheet_cols)
        rows_n = math.ceil(len(tiles) / cols_n)
        tile_w, tile_h = tiles[0].size
        sheet = Image.new("RGB", (cols_n * tile_w, rows_n * tile_h))
        draw = ImageDraw.Draw(sheet)
        for k, (idx, tile) in enumerate(zip(idxs, tiles)):
            r, c = divmod(k, cols_n)
            sheet.paste(tile, (c * tile_w, r * tile_h))
            draw.rectangle([c * tile_w + 4, r * tile_h + 4, c * tile_w + 150, r * tile_h + 24], fill=(0, 0, 0))
            draw.text((c * tile_w + 8, r * tile_h + 8), f"f={idx}  {idx / args.fps:.1f}s", fill=(255, 255, 0))
        sheet.save(out_path)
        print(f"[done] {out_path}  frames={[int(i) for i in idxs]}")


if __name__ == "__main__":
    sys.exit(main())
