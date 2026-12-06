"""扫描 ground_lock 的窗口/平滑参数，找「支撑帧贴地最紧」的组合。

评价口径改成更严格的：
    penetration  = min(z) < -2mm 的帧占比
    planted      = |z| <= 2mm 的帧占比（真正踩实）
    float10      = z > 10mm 的帧占比（明显悬空）
    float20      = z > 20mm 的帧占比
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
from robot_model import mjcf_path

import os

import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
XML = mjcf_path()
sys.path.insert(0, str(REPO / "tools"))


def sole_series(npz: Path) -> np.ndarray:
    import mujoco
    m = mujoco.MjModel.from_xml_path(str(XML))
    d = mujoco.MjData(m)
    geoms = [g for g in range(m.ngeom)
             if any(t in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
                    for t in ("foot", "ankle"))]
    with np.load(npz) as z:
        jp = z["joint_pos"]; bp = z["body_pos_w"]; bq = z["body_quat_w"]
    # 参考位姿下把顶点转到 body 局部
    d.qpos[:3] = bp[0, 0]; d.qpos[3:7] = bq[0, 0]; d.qpos[7:28] = jp[0]
    mujoco.mj_forward(m, d)
    local = []
    for g in geoms:
        if m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        mid = m.geom_dataid[g]
        if mid < 0:
            continue
        adr, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
        v = m.mesh_vert[adr:adr + n]
        b = m.geom_bodyid[g]
        Rb = d.xmat[b].reshape(3, 3); pb = d.xpos[b]
        Rg = d.geom_xmat[g].reshape(3, 3); gp = d.geom_xpos[g]
        local.append((b, ((v @ Rg.T + gp) - pb) @ Rb))
    out = np.zeros(len(jp))
    for t in range(len(jp)):
        d.qpos[:3] = bp[t, 0]; d.qpos[3:7] = bq[t, 0]; d.qpos[7:28] = jp[t]
        mujoco.mj_forward(m, d)
        zmin = 1e9
        for b, lv in local:
            Rb = d.xmat[b].reshape(3, 3); pb = d.xpos[b]
            zmin = min(zmin, float((lv @ Rb.T + pb)[:, 2].min()))
        out[t] = zmin
    return out


def apply_offset(z: np.ndarray, win: int, smooth: int) -> np.ndarray:
    T = len(z)
    pad = max(1, win) // 2
    zp = np.pad(z, pad, mode="edge")
    rmin = np.array([zp[i:i + win].min() for i in range(T)])
    off = -rmin
    if smooth > 1:
        k = np.ones(smooth) / smooth
        q = smooth // 2
        off = np.convolve(np.pad(off, q, mode="edge"), k, mode="valid")[:T]
    out = z + off
    deficit = np.minimum(out, 0.0)
    out = out - deficit
    return out


def report(tag: str, v: np.ndarray) -> None:
    mm = v * 1000
    print(f"  {tag:<22}穿地{(mm < -2).mean()*100:5.1f}%  "
          f"踩实(|z|<=2mm){(np.abs(mm) <= 2).mean()*100:5.1f}%  "
          f"悬空>10mm{(mm > 10).mean()*100:5.1f}%  "
          f">20mm{(mm > 20).mean()*100:5.1f}%  "
          f"中位{np.median(mm):5.1f}mm")


def main() -> int:
    d = Path(sys.argv[1])
    files = sorted(d.glob("*.npz"))
    if len(sys.argv) > 2:
        files = files[:int(sys.argv[2])]
    series = {f.stem: sole_series(f) for f in files}
    print(f"{len(files)} 段")
    for f in files[:1]:
        z = series[f.stem]
        report("原始", z)
        for win, sm in ((25, 9), (7, 5), (5, 3), (3, 1), (2, 1), (1, 1)):
            report(f"win={win} smooth={sm}", apply_offset(z, win, sm))
    print("\n全池对比（各参数下所有段平均）:")
    for win, sm in ((25, 9), (7, 5), (5, 3), (3, 1), (2, 1), (1, 1)):
        pen, pl, f10, f20, med = [], [], [], [], []
        for z in series.values():
            v = apply_offset(z, win, sm) * 1000
            pen.append((v < -2).mean() * 100); pl.append((np.abs(v) <= 2).mean() * 100)
            f10.append((v > 10).mean() * 100); f20.append((v > 20).mean() * 100)
            med.append(float(np.median(v)))
        print(f"  win={win:<3} smooth={sm:<2}  穿地{np.mean(pen):5.1f}%  "
              f"踩实{np.mean(pl):5.1f}%  >10mm{np.mean(f10):5.1f}%  "
              f">20mm{np.mean(f20):5.1f}%  中位{np.median(med):5.1f}mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
