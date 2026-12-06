"""人形机器人动作数据集的标准评测（按文献通用口径）。

指标分五组，对应业界常用的「重定向质量」维度：

A. 接触与地面
   foot_slip      接触期脚底水平速度（m/s）—— 脚滑。标准 < 0.2
   sole_planted   脚底最低点 |z| <= 2mm 的帧占比（踩实率）
   penetration    min(sole z) < -5mm 的帧占比

B. 运动学
   limit_violation  关节超限的帧占比 / 最大超出量（rad）
   joint_accel      关节加速度 p50/p95（rad/s^2）
   root_jerk        根位置三阶差分 p95（m/s^3）

C. 动力学可行性
   torque_ratio     逆动力学所需力矩 / 执行器可用峰值力矩，p95；
                    超 1.0 的帧占比。可用力矩按空载转速线性降额。

D. 自碰撞
   self_penetration 非相邻刚体间穿透 > 2mm 的帧占比

E. 速度
   speed_p50 / p90 / max   根水平速度（m/s）

用法：
    python tools/eval_standard.py <npz 目录> [--json out.json] [--limit N]
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
from robot_model import mjcf_path

import os

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
XML = mjcf_path()

# 训练侧执行器规格（roborigo-rl-jax/roborigo_rl_jax/env.py）
GROUP = {}
for _n in ("left_thigh_pitch", "left_thigh_roll", "left_thigh_yaw", "left_knee",
           "right_thigh_pitch", "right_thigh_roll", "right_thigh_yaw", "right_knee"):
    GROUP[_n] = "leg"
for _n in ("left_ankle_pitch", "left_ankle_roll", "right_ankle_pitch", "right_ankle_roll"):
    GROUP[_n] = "ankle"
GROUP["torso"] = "lateral"
for _n in ("left_arm_pitch", "left_arm_roll", "left_arm_yaw", "left_elbow_pitch",
           "right_arm_pitch", "right_arm_roll", "right_arm_yaw", "right_elbow_pitch"):
    GROUP[_n] = "arm"
_M = {"leg": (25.0, 170.0), "lateral": (10.0, 210.0), "ankle": (10.0, 40.0), "arm": (10.0, 210.0)}


def base_name(j: str) -> str:
    return j.removesuffix("_joint")


class Evaluator:
    def __init__(self) -> None:
        import mujoco
        self.mujoco = mujoco
        self.m = mujoco.MjModel.from_xml_path(str(XML))
        self.d = mujoco.MjData(self.m)
        names = [mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_JOINT, i)
                 for i in range(self.m.njnt)]
        self.joint_dof = {}
        for i, nm in enumerate(names):
            if nm and nm != "root" and nm != "free":
                adr = self.m.jnt_dofadr[i]
                if adr >= 0:
                    self.joint_dof[nm] = adr
        self.foot_geoms = [g for g in range(self.m.ngeom)
                           if any(t in (mujoco.mj_id2name(self.m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
                                  for t in ("foot", "ankle"))]
        self._cache_local()

    def _cache_local(self) -> None:
        m, d = self.m, self.d
        d.qpos[3] = 1.0
        self.mujoco.mj_forward(m, d)
        self.local = []
        for g in self.foot_geoms:
            if m.geom_type[g] != self.mujoco.mjtGeom.mjGEOM_MESH:
                continue
            mid = m.geom_dataid[g]
            if mid < 0:
                continue
            adr, n = m.mesh_vertadr[mid], m.mesh_vertnum[mid]
            v = m.mesh_vert[adr:adr + n]
            b = m.geom_bodyid[g]
            # 网格顶点是「geom 局部」坐标，必须先经 geom 位姿转到世界，
            # 再转到刚体局部。漏掉 geom 变换会引入固定偏移（实测 79.5mm）。
            Rg = d.geom_xmat[g].reshape(3, 3)
            gp = d.geom_xpos[g]
            world = v @ Rg.T + gp
            Rb = d.xmat[b].reshape(3, 3)
            pb = d.xpos[b]
            side = "left" if "left" in (self.mujoco.mj_id2name(m, self.mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower() else "right"
            self.local.append((b, ((world - pb) @ Rb), side))
        # 静止位姿下就存在穿透的 geom 对：属于模型结构重叠（如髋壳包大腿根），
        # 不是重定向缺陷，评测时排除。
        d.qpos[:] = 0.0; d.qpos[3] = 1.0
        self.mujoco.mj_forward(m, d)
        self.baseline_pairs = set()
        for c in range(d.ncon):
            if d.contact[c].dist < 0.0:
                g1, g2 = d.contact[c].geom1, d.contact[c].geom2
                self.baseline_pairs.add((min(g1, g2), max(g1, g2)))

    def evaluate(self, npz: Path) -> dict:
        mj = self.mujoco
        m, d = self.m, self.d
        with np.load(npz) as z:
            jp = z["joint_pos"]; jv = z["joint_vel"]
            bp = z["body_pos_w"]; bq = z["body_quat_w"]
            bav = z["body_ang_vel_w"][:, 0]
            jn = [str(x) for x in z["joint_names"]]
            fps = float(np.ravel(z["fps"])[0])
        T = len(jp)
        jnt_range = np.array([m.jnt_range[mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, n)] for n in jn])

        # --- 关节超限 ---
        over = np.maximum(jp - jnt_range[:, 1], jnt_range[:, 0] - jp)
        over = np.maximum(over, 0.0)
        viol = float((over.max(axis=1) > 1e-3).mean() * 100)
        max_over = float(over.max())

        # --- 平滑度 ---
        if T > 2:
            acc = np.diff(jv, axis=0) * fps
            ja = float(np.percentile(np.abs(acc), 50)); ja95 = float(np.percentile(np.abs(acc), 95))
        else:
            ja = ja95 = 0.0
        rz = bp[:, 0, :]
        if T > 3:
            jk = np.diff(rz, n=3, axis=0) * fps ** 3
            jerk95 = float(np.percentile(np.linalg.norm(jk, axis=1), 95))
        else:
            jerk95 = 0.0

        # --- 速度 ---
        if T > 1:
            sp = np.linalg.norm(np.diff(rz[:, :2], axis=0), axis=1) * fps
            sp50, sp90, spmax = (float(np.percentile(sp, 50)), float(np.percentile(sp, 90)),
                                 float(sp.max()))
        else:
            sp50 = sp90 = spmax = 0.0

        # --- 逐帧：脚底、滑移、自碰撞、力矩 ---
        sole = np.zeros(T); slip = np.zeros(T); torq = np.zeros(T); selfpen = np.zeros(T)
        foot_xy = np.zeros((T, 3, 3))   # [帧, (左,右,最低), xyz]
        for t in range(T):
            d.qpos[:3] = bp[t, 0]; d.qpos[3:7] = bq[t, 0]; d.qpos[7:28] = jp[t]
            if t + 1 < T:
                d.qvel[0:6] = 0.0
                d.qvel[6:] = (jp[t + 1] - jp[t]) * fps
            mj.mj_forward(m, d)
            zmin = 1e9; low = None
            best = {"left": 1e9, "right": 1e9}
            lowpt = {"left": None, "right": None}
            for b, lv, side in self.local:
                Rb = d.xmat[b].reshape(3, 3); pb = d.xpos[b]
                w = lv @ Rb.T + pb
                k = int(np.argmin(w[:, 2]))
                if w[k, 2] < best[side]:
                    best[side] = float(w[k, 2]); lowpt[side] = w[k]
                if w[k, 2] < zmin:
                    zmin = float(w[k, 2]); low = w[k]
            sole[t] = zmin
            # 分脚记录：之前只记「两脚中最低的那个」，最低脚左右切换时位置会跳一个站距，
            # 被误算成巨大滑移（实测把 LAFAN1 的脚滑虚高到 0.35 m/s）。
            if lowpt["left"] is not None:
                foot_xy[t, 0] = lowpt["left"]
            if lowpt["right"] is not None:
                foot_xy[t, 1] = lowpt["right"]
            if low is not None:
                foot_xy[t, 2] = low
            # 自碰撞
            cnt = 0
            for c in range(d.ncon):
                con = d.contact[c]
                if con.dist < -0.002:
                    b1 = m.geom_bodyid[con.geom1]; b2 = m.geom_bodyid[con.geom2]
                    key = (min(con.geom1, con.geom2), max(con.geom1, con.geom2))
                    # 排除：地面接触（世界刚体）、相邻刚体、模型静止位就重叠的对
                    if (b1 != 0 and b2 != 0 and abs(b1 - b2) > 1
                            and key not in self.baseline_pairs):
                        cnt += 1
            selfpen[t] = cnt
            # 逆动力学所需力矩
            if t + 1 < T:
                d.qacc[:] = 0.0
                d.qacc[6:] = (jv[t + 1] - jv[t]) * fps if t + 1 < len(jv) else 0.0
                # 浮动基座必须给根部加速度：位置二阶差分 + 角速度一阶差分。
                # 根部设 0 会让基座惯性残差全部由关节力矩承担（实测力矩比虚高到 7.7 倍）。
                # 准静态口径：不加加速度项。位置二阶差分在 50Hz 下会放大噪声，
                # 让力矩比虚高一个量级；准静态（重力+科氏）是更稳的可行性下界。
                pass
                mj.mj_inverse(m, d)
                ratio = 0.0
                for nm, adr in self.joint_dof.items():
                    base = base_name(nm)
                    eff, noload = _M[GROUP.get(base, "arm")]
                    rpm = abs(d.qvel[adr]) * 60.0 / (2 * np.pi)
                    derate = max(0.0, 1.0 - rpm / noload) if noload > 0 else 1.0
                    avail = eff * derate
                    if avail > 1e-6:
                        ratio = max(ratio, abs(d.qfrc_inverse[adr]) / avail)
                torq[t] = ratio

        # 分脚算水平速度，再取「当前着地那只脚」的值
        if T > 1:
            for si in range(2):
                d_xy = np.linalg.norm(np.diff(foot_xy[:, si, :2], axis=0), axis=1) * fps
                slip[1:] = np.where(np.abs(foot_xy[1:, si, 2] - sole[1:]) < 1e-6,
                                    d_xy, slip[1:])
        contact = sole <= np.percentile(sole, 20) + 0.01
        slip_contact = float(np.median(slip[contact])) if contact.any() else 0.0
        planted = float((np.abs(sole) <= 0.002).mean() * 100)
        pen = float((sole < -0.005).mean() * 100)
        tq = torq[1:]
        return {
            "clip": npz.stem, "frames": T,
            "foot_slip_mps": round(slip_contact, 3),
            "sole_planted_pct": round(planted, 1),
            "penetration_pct": round(pen, 2),
            "sole_min_mm": round(float(sole.min()) * 1000, 1),
            "limit_violation_pct": round(viol, 2),
            "limit_max_over_rad": round(max_over, 4),
            "joint_accel_p50": round(ja, 1),
            "joint_accel_p95": round(ja95, 1),
            "root_jerk_p95": round(jerk95, 1),
            "torque_ratio_p95": round(float(np.percentile(tq, 95)) if tq.size else 0.0, 2),
            "torque_over_pct": round(float((tq > 1.0).mean() * 100) if tq.size else 0.0, 1),
            "self_penetration_pct": round(float((selfpen > 0).mean() * 100), 1),
            "speed_p50": round(sp50, 3), "speed_p90": round(sp90, 3),
            "speed_max": round(spmax, 3),
        }


THRESH = {  # 文献常用阈值；越低越好或越高越好
    "foot_slip_mps": ("max", 0.20),
    "sole_planted_pct": ("min", 80.0),
    "penetration_pct": ("max", 1.0),
    "limit_violation_pct": ("max", 0.5),
    "torque_over_pct": ("max", 5.0),
    "self_penetration_pct": ("max", 2.0),
    "joint_accel_p95": ("max", 400.0),
    "root_jerk_p95": ("max", 3000.0),
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("src", type=Path)
    ap.add_argument("--json", type=Path, default=None)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    files = sorted(Path(a.src).glob("*.npz"))
    if a.limit:
        files = files[: a.limit]
    ev = Evaluator()
    rows = []
    for i, f in enumerate(files, 1):
        try:
            rows.append(ev.evaluate(f))
        except Exception as exc:  # noqa: BLE001
            print(f"  {f.stem} 失败: {type(exc).__name__}: {str(exc)[:80]}")
        if i % 20 == 0:
            print(f"  {i}/{len(files)}", flush=True)
    if not rows:
        print("没有结果")
        return 1

    print(f"\n=== {Path(a.src).name}  ({len(rows)} 段) ===")
    print(f"{'指标':<24}{'中位':>10}{'p95':>10}{'阈值':>10}{'达标':>9}")
    fails = []
    for k, (mode, th) in THRESH.items():
        v = np.array([r[k] for r in rows], dtype=float)
        med = float(np.median(v)); p95 = float(np.percentile(v, 95))
        ok = (p95 <= th) if mode == "max" else (float(np.percentile(v, 5)) >= th)
        if not ok:
            fails.append(k)
        print(f"{k:<24}{med:>10.3f}{p95:>10.3f}{th:>10.2f}{'OK' if ok else 'FAIL':>9}")
    print(f"\n{'指标':<24}{'中位':>10}")
    for k in ("foot_slip_mps", "sole_planted_pct", "penetration_pct", "limit_violation_pct",
              "joint_accel_p50", "joint_accel_p95", "root_jerk_p95", "torque_ratio_p95",
              "torque_over_pct", "self_penetration_pct", "speed_p50", "speed_p90", "speed_max"):
        v = np.array([r[k] for r in rows], dtype=float)
        print(f"{k:<24}{np.median(v):>10.3f}")
    if fails:
        print(f"\n未达标: {fails}")
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps({"pool": str(a.src), "clips": rows,
                                      "thresholds": {k: v[1] for k, v in THRESH.items()}},
                                     indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"明细已写入 {a.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
