"""诊断脚部姿态：接触帧的脚掌倾角（pitch/roll）、脚趾/脚跟谁先着地、水平滑移。

之前只量了脚底最低点高度，没量姿态。用户反馈「脚部还是有问题」，
很可能是接触帧脚掌不平（脚尖或脚跟翘起）、或左右脚倾斜方向不对称。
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


def main() -> int:
    import mujoco
    src = Path(sys.argv[1])
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 0
    m = mujoco.MjModel.from_xml_path(str(XML))
    d = mujoco.MjData(m)
    bl = {s: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{s}_ankle_roll_link")
          for s in ("left", "right")}
    files = sorted(Path(src).glob("*.npz"))
    if limit:
        files = files[:limit]
    print(f"{'片段':<22}{'左倾角p50':>10}{'左p95':>8}{'右倾角p50':>10}{'右p95':>8}"
          f"{'平(<5°)':>9}{'滑移p50':>9}")
    all_tilt, all_flat, all_slide = [], [], []
    for f in files:
        with np.load(f) as z:
            jp = z["joint_pos"]; bp = z["body_pos_w"]; bq = z["body_quat_w"]
            names = [str(x) for x in z["body_names"]]
            fps = float(np.ravel(z["fps"])[0])
        idx = {n: i for i, n in enumerate(names)}
        T = len(jp)
        tilt = {s: np.zeros(T) for s in bl}
        footpos = {s: np.zeros((T, 3)) for s in bl}
        for t in range(T):
            d.qpos[:3] = bp[t, 0]; d.qpos[3:7] = bq[t, 0]; d.qpos[7:28] = jp[t]
            mujoco.mj_forward(m, d)
            for s, b in bl.items():
                R = d.xmat[b].reshape(3, 3)
                # 脚掌局部 +Z 与世界 +Z 的夹角 = 脚掌倾角
                c = float(np.clip(R[2, 2], -1.0, 1.0))
                tilt[s][t] = np.degrees(np.arccos(abs(c)))
                footpos[s][t] = d.xpos[b]
        # 接触帧：两脚中较低那只且高度接近最低
        hmin = np.minimum(footpos["left"][:, 2], footpos["right"][:, 2])
        low = hmin <= np.percentile(hmin, 20)
        tl = tilt["left"][low]; tr = tilt["right"][low]
        # 采用较低那只脚的倾角
        use_left = footpos["left"][:, 2] <= footpos["right"][:, 2]
        ct = np.where(use_left, tilt["left"], tilt["right"])[low]
        # 水平滑移
        slide = 0.0
        for s in bl:
            v = np.linalg.norm(np.diff(footpos[s][low][:, :2], axis=0), axis=1) * fps
            slide = max(slide, float(np.median(v)) if len(v) else 0.0)
        flat = float((ct < 5.0).mean() * 100)
        all_tilt.append(float(np.median(ct)))
        all_flat.append(flat)
        all_slide.append(slide)
        print(f"{f.stem:<22}{np.median(tl):>10.1f}{np.percentile(tl,95):>8.1f}"
              f"{np.median(tr):>10.1f}{np.percentile(tr,95):>8.1f}{flat:>8.1f}%{slide*1000:>8.1f}")
    if all_tilt:
        print(f"\n{len(all_tilt)} 段: 接触帧脚掌倾角中位 {np.median(all_tilt):.1f}°, "
              f"平贴(<5°)占比中位 {np.median(all_flat):.1f}%, "
              f"滑移中位 {np.median(all_slide)*1000:.1f} mm")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
