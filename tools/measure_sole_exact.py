"""精确测量脚底高度：用脚部几何体的真实网格顶点（世界系最低点）。

之前用刚体原点量是错的：脚踝原点到脚底本来就有约 4.5 cm。
这里把所有 foot 相关 geom 的顶点变换到世界系，取最低 z。
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
from robot_model import mjcf_path

import os

import argparse
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
XML = mjcf_path()


def foot_geom_ids(m) -> list[int]:
    out = []
    for g in range(m.ngeom):
        nm = (mujoco_name(m, g) or "").lower()
        if "foot" in nm or "ankle" in nm:
            out.append(g)
    return out


def mujoco_name(m, g: int) -> str:
    import mujoco
    return mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g)


def world_min_z(m, d, geoms: list[int]) -> float:
    """所有脚部 geom 的世界系最低顶点 z。"""
    import mujoco
    zmin = 1e9
    for g in geoms:
        R = d.geom_xmat[g].reshape(3, 3)
        o = d.geom_xpos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            if mid < 0:
                continue
            adr, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            v = m.mesh_vert[adr:adr + n]
            z = (v @ R.T + o)[:, 2]
            zmin = min(zmin, float(z.min()))
        else:
            if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
                r = float(np.linalg.norm(m.geom_size[g]))
            else:
                r = float(m.geom_size[g][0])
            zmin = min(zmin, float(o[2]) - r)
    return zmin


def main() -> int:
    import mujoco
    ap = argparse.ArgumentParser(description="用脚部网格真实顶点测脚底最低点")
    ap.add_argument("src", type=Path, help="npz 目录")
    ap.add_argument("limit", nargs="?", type=int, default=0)
    _a = ap.parse_args()
    src = _a.src
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    m = mujoco.MjModel.from_xml_path(str(XML))
    d = mujoco.MjData(m)
    geoms = foot_geom_ids(m)
    print(f"脚部 geom {len(geoms)} 个")
    files = sorted(Path(src).glob("*.npz"))
    if limit:
        files = files[:limit]
    print(f"{'片段':<24}{'脚底p5':>9}{'脚底p50':>9}{'悬空%':>8}{'穿地%':>8}")
    allp5, allp50, allair, allpen = [], [], [], []
    for f in files:
        with np.load(f) as z:
            jp = z["joint_pos"]; root_p = z["body_pos_w"][:, 0]; root_q = z["body_quat_w"][:, 0]
        step = max(1, len(jp) // 60)
        zs = []
        for t in range(0, len(jp), step):
            d.qpos[:3] = root_p[t]; d.qpos[3:7] = root_q[t]; d.qpos[7:28] = jp[t]
            mujoco.mj_forward(m, d)
            zs.append(world_min_z(m, d, geoms))
        zs = np.asarray(zs)
        p5, p50 = float(np.percentile(zs, 5)), float(np.percentile(zs, 50))
        air = float((zs > 0.02).mean() * 100)
        pen = float((zs < -0.01).mean() * 100)
        allp5.append(p5); allp50.append(p50); allair.append(air); allpen.append(pen)
        print(f"{f.stem:<24}{p5:>+9.3f}{p50:>+9.3f}{air:>7.1f}%{pen:>7.1f}%")
    if allp5:
        print(f"\n合计 {len(allp5)} 段: 脚底p5 中位 {np.median(allp5):+.3f} m, "
              f"p50 中位 {np.median(allp50):+.3f} m")
        print(f"  悬空帧(>2cm) 中位 {np.median(allair):.1f}%   穿地帧(<-1cm) 中位 {np.median(allpen):.1f}%")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
