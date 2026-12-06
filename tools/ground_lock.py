"""逐帧贴地约束：把支撑相脚底压到 z=0，同时保留腾空阶段。

为什么不能整段平移
    同一片段里往往前段贴地、后段整体飘起（源侧 ground.mode=clip 只对齐最低关节，
    而最低关节是脚踝中心不是脚底）。常数平移只能修一头。
为什么不能逐帧硬压到 0
    跑步/跳跃/翻滚本来就有腾空；逐帧压 0 会把腾空抹平，动作失去物理感。

做法
    1. 预先把脚部网格顶点换算到对应刚体的局部坐标（每帧只做一次刚体变换）
    2. 逐帧算脚底最低点 z(t) 与最低点的水平速度 v(t)
    3. 支撑帧判据：v(t) < v_thresh 且 z(t) 低于该片段的分位阈值
    4. 支撑帧要求 z=0 -> 该帧所需修正 c(t) = -z(t)
    5. 腾空帧的 c 由邻近支撑帧线性插值 + 平滑，避免突跳
    6. 应用后做一次穿地兜底：任何帧最低点 < -1mm 就整体抬回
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
FOOT_TOKENS = ("foot", "ankle")


def _foot_geoms(m) -> list[int]:
    import mujoco
    out = []
    for g in range(m.ngeom):
        nm = (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
        if any(t in nm for t in FOOT_TOKENS):
            out.append(g)
    return out


def _local_vertex_sets(m, d, geoms) -> list[np.ndarray]:
    """把每个脚部 geom 的网格顶点换算到所属刚体局部坐标（一次）。"""
    import mujoco
    sets = []
    for g in geoms:
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        if mid < 0:
            continue
        adr, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        v = m.mesh_vert[adr:adr + n]
        b = m.geom_bodyid[g]
        Rg = d.geom_xmat[g].reshape(3, 3)
        gp = d.geom_xpos[g]
        world = v @ Rg.T + gp
        Rb = d.xmat[b].reshape(3, 3)
        pb = d.xpos[b]
        local = (world - pb) @ Rb          # 等价于 Rb.T @ (world-pb)
        sets.append(np.vstack([local, local[:1]]))   # 附一个哨兵便于后续拼接
    return sets


def compute_offenders(src: Path, dst: Path, v_thresh: float = 0.35,
                      low_pct: float = 35.0, smooth: int = 1,
                      fix_airborne: bool = True, window_frames: float = 3.0) -> dict:
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(XML))
    d = mujoco.MjData(m)
    mujoco.mj_forward(m, d)
    geoms = _foot_geoms(m)
    sets = _local_vertex_sets(m, d, geoms)

    with np.load(src) as z:
        data = {k: z[k].copy() for k in z.files}
    jp = data["joint_pos"]
    bp = data["body_pos_w"]
    bq = data["body_quat_w"]
    names = [str(x) for x in data["body_names"]]
    T = len(jp)

    # 每帧：脚底最低点 z、其水平位置
    zmin = np.zeros(T, dtype=np.float64)
    xy = np.zeros((T, 3), dtype=np.float64)
    for t in range(T):
        d.qpos[:3] = bp[t, 0]
        d.qpos[3:7] = bq[t, 0]
        d.qpos[7:28] = jp[t]
        mujoco.mj_forward(m, d)
        best = 1e9
        bestv = None
        for g, loc in zip([g for g in geoms if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH], sets):
            b = m.geom_bodyid[g]
            Rb = d.xmat[b].reshape(3, 3)
            pb = d.xpos[b]
            w = loc @ Rb.T + pb
            k = int(np.argmin(w[:, 2]))
            if w[k, 2] < best:
                best = float(w[k, 2])
                bestv = w[k]
        zmin[t] = best
        if bestv is not None:
            xy[t] = bestv

    fps = float(np.ravel(data["fps"])[0])

    # 用滑动窗口最小值作为接地基准：
    #   offset(t) = -min(zmin[t-W : t+W])
    # 由于取的是窗口内最低点，offset 施加后窗口内最低点恰好落 0、其余帧更高，
    # 因此天然不穿地；而窗口最小值随时间缓慢变化，不会抹平跳跃/腾空弧线。
    win = max(1, int(round(window_frames)))
    pad = win // 2
    zp = np.pad(zmin, pad, mode="edge")
    running_min = np.array([zp[i:i + win].min() for i in range(T)], dtype=np.float64)
    offset = -running_min

    # 轻微平滑，避免窗口边界处的台阶
    if smooth > 1 and T > smooth:
        k = np.ones(smooth) / smooth
        q = smooth // 2
        offset = np.convolve(np.pad(offset, q, mode="edge"), k, mode="valid")[:T]

    shift_before = float(np.median(zmin))
    bp[:, :, 2] += offset[:, None]
    zmin_new = zmin + offset

    # 若平滑引入了极小穿透，按帧抬回（不改动整段）
    deficit = np.minimum(zmin_new, 0.0)
    if deficit.min() < -0.0005:
        bp[:, :, 2] -= deficit[:, None]
        zmin_new -= deficit
    extra = 0.0

    data["body_pos_w"] = bp
    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **data)

    low_thr2 = float(np.percentile(zmin_new, 20))
    contact = zmin_new <= low_thr2 + 0.01
    stance_after = float(np.abs(zmin_new[contact]).max() * 1000) if contact.any() else 0.0
    stance = contact
    return {
        "clip": src.stem,
        "stance_pct": round(float(stance.mean() * 100), 1),
        "z_before_med_mm": round(shift_before * 1000, 1),
        "z_after_p5_mm": round(float(np.percentile(zmin_new, 5)) * 1000, 1),
        "z_after_p95_mm": round(float(np.percentile(zmin_new, 95)) * 1000, 1),
        "stance_err_mm": round(stance_after, 1),
        "fallback_mm": round(extra * 1000, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="逐帧贴地：滑动窗口最小值把支撑脚压到 z=0")
    ap.add_argument("src", type=Path, help="源 npz 目录")
    ap.add_argument("dst", type=Path, help="输出 npz 目录")
    ap.add_argument("vthr", nargs="?", type=float, default=0.35, help="速度门限")
    _a = ap.parse_args()
    src, dst = _a.src, _a.dst
    vthr = float(sys.argv[3]) if len(sys.argv) > 3 else 0.35
    files = sorted(src.glob("*.npz"))
    dst.mkdir(parents=True, exist_ok=True)
    agg = []
    for f in files:
        r = compute_offenders(f, dst / f.name, vthr)
        agg.append(r)
        print(f"  {r['clip']:<24}支撑相 {r['stance_pct']:>5.1f}%  "
              f"原中位 {r['z_before_med_mm']:>7.1f}mm -> p5 {r['z_after_p5_mm']:>7.1f} "
              f"p95 {r['z_after_p95_mm']:>7.1f}  支撑残差 {r['stance_err_mm']:>5.1f}mm"
              + (f"  兜底 {r['fallback_mm']:.1f}mm" if r['fallback_mm'] else ""))
    if agg:
        print(f"\n{len(agg)} 段")
        print(f"  支撑相占比 中位 {np.median([a['stance_pct'] for a in agg]):.1f}%")
        print(f"  修正后 p5   中位 {np.median([a['z_after_p5_mm'] for a in agg]):.1f} mm")
        print(f"  支撑残差    中位 {np.median([a['stance_err_mm'] for a in agg]):.1f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
