"""把 npz 动作池重采样到目标帧率（训练约定 50 Hz）。

为什么需要
    cmu_frdv.py 之前把**源帧率**直接写进了 npz（CMU 有 60 与 120 两种），
    而训练侧约定是 50 Hz（SIM_DT 0.005 × DECIMATION 4 = 0.02）。
    帧率不一致会让播放速度错、速度量纲错、RL 的 dt 与数据不匹配。

做法
    * 位置/四元数：按时间线性插值（四元数插值后归一化）
    * 速度：由重采样后的位置重新差分，保证与目标帧率自洽
    * fps 字段写成目标值

用法
    python tools/resample_fps.py <src> <dst> [--fps 50]
    python tools/resample_fps.py <src> <dst> --in-place
"""
from __future__ import annotations

import os

import argparse
import shutil
from pathlib import Path

import numpy as np


def _lerp_idx(T: int, T2: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    src = np.linspace(0.0, T - 1, T2)
    i0 = np.floor(src).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    return i0, i1, (src - i0)[:, None]


def resample(data: dict, fps_out: float) -> dict:
    fps_in = float(np.ravel(data["fps"])[0])
    jp = data["joint_pos"]; bp = data["body_pos_w"]; bq = data["body_quat_w"]
    T = len(jp)
    if abs(fps_in - fps_out) < 1e-6:
        return dict(data)
    T2 = max(2, int(round((T - 1) * fps_out / fps_in)) + 1)
    i0, i1, w = _lerp_idx(T, T2)

    def lerp(a):
        a2 = a.reshape(T, -1)
        return (a2[i0] * (1 - w) + a2[i1] * w).reshape((T2,) + a.shape[1:])

    jp2 = lerp(jp); bp2 = lerp(bp); bq2 = lerp(bq)
    n = np.linalg.norm(bq2, axis=-1, keepdims=True)
    bq2 = bq2 / np.maximum(n, 1e-9)
    # 速度由重采样后的位置重新差分，量纲与 fps_out 自洽
    jv2 = np.zeros_like(jp2)
    if T2 > 1:
        jv2[:-1] = np.diff(jp2, axis=0) * fps_out
        jv2[-1] = jv2[-2]
    blv2 = np.zeros_like(bp2)
    if T2 > 1:
        blv2[:-1] = np.diff(bp2, axis=0) * fps_out
        blv2[-1] = blv2[-2]
    # 角速度：四元数相邻差 -> 轴角 / dt
    bav2 = np.zeros_like(bp2)
    if T2 > 1:
        q0 = bq2[:-1]; q1 = bq2[1:]
        # 相对旋转 q = q0^-1 * q1
        w0, x0, y0, z0 = (q0[..., i] for i in range(4))
        w1, x1, y1, z1 = (q1[..., i] for i in range(4))
        ww = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
        wx = w0 * x1 - x0 * w1 - y0 * z1 + z0 * y1
        wy = w0 * y1 + x0 * z1 - y0 * w1 - z0 * x1
        wz = w0 * z1 - x0 * y1 + y0 * x1 - z0 * w1
        sgn = np.where(ww < 0, -1.0, 1.0)[..., None]
        v = np.stack([wx, wy, wz], axis=-1) * sgn
        vn = np.linalg.norm(v, axis=-1, keepdims=True)
        ang = 2.0 * np.arctan2(vn, np.abs(ww)[..., None])
        axis = np.where(vn > 1e-9, v / np.maximum(vn, 1e-9), 0.0)
        bav2[:-1] = axis * ang * fps_out
        bav2[-1] = bav2[-2]

    out = dict(data)
    out["joint_pos"] = jp2.astype(np.float32)
    out["joint_vel"] = jv2.astype(np.float32)
    out["body_pos_w"] = bp2.astype(np.float32)
    out["body_quat_w"] = bq2.astype(np.float32)
    out["body_lin_vel_w"] = blv2.astype(np.float32)
    out["body_ang_vel_w"] = bav2.astype(np.float32)
    out["fps"] = np.float32(fps_out)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--fps", type=float, default=50.0)
    ap.add_argument("--in-place", action="store_true")
    a = ap.parse_args()
    src = a.src
    dst = src if a.in_place else a.dst
    dst.mkdir(parents=True, exist_ok=True)

    from collections import Counter
    before = Counter()
    rows = []
    for f in sorted(src.glob("*.npz")):
        with np.load(f) as z:
            data = {k: z[k] for k in z.files}
        f0 = float(np.ravel(data["fps"])[0])
        before[f0] += 1
        out = resample(data, a.fps)
        np.savez_compressed(dst / f.name, **out)
        rows.append((f.stem, f0, len(data["joint_pos"]), len(out["joint_pos"])))
    after = Counter({a.fps: len(rows)})
    print(f"{len(rows)} 段 -> {dst}")
    print(f"  帧率: {dict(before)} -> {dict(after)}")
    print(f"  帧数: {sum(r[2] for r in rows)} -> {sum(r[3] for r in rows)}")
    ch = [r for r in rows if abs(r[1] - a.fps) > 1e-6]
    print(f"  实际重采样 {len(ch)} 段")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
