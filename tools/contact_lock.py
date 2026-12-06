"""接触期锁定脚的水平位置 + 脚掌贴平（锁趾不锁跟）。

依据 Orange Duck 足锁配方：把「脚滑」视为脚在世界空间的速度与源动画不一致，
用最小旋转的腿部 IK 把脚钉到目标位姿；**锁趾不锁跟**。

与 contact_ik.py 的差别
  contact_ik  只锁朝向（脚掌贴平），水平位置仍跟人体走 → 仍有滑步
  本工具      同时锁住接触段内的水平位置（anchor），并把朝向归平

算法
  第 1 遍：逐帧求脚底接触点，切出连续接触段（>=3 帧），
           每段取踝水平位置的**中位**作为锚点 anchor，
           同时记录该段内踝的 z 轨迹（保留高度变化，不硬压）
  第 2 遍：对每帧每只接触脚，目标位姿 =
             x,y = anchor（该接触段的锚点）
             z   = 原始踝 z（保留起落）
             朝向 = 保留 yaw、俯仰横滚归零
           用阻尼最小二乘解该腿 6 个自由度，每步投影到限位
  收尾：重做 FK，整段平移让脚底中位归零

用法：
  python tools/contact_lock.py --src 源池 --dst 目标池 [--workers 8] [--passes 2]
"""
from __future__ import annotations

import sys as _sys
from pathlib import Path as _P
_sys.path.insert(0, str(_P(__file__).resolve().parent))
from robot_model import mjcf_path

import os

import argparse
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parent.parent
XML = mjcf_path()

BODY_NAMES = (
    "base_link", "left_thigh_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_thigh_roll_link", "right_knee_link", "right_ankle_roll_link", "torso_link",
    "left_arm_roll_link", "left_elbow_pitch_link", "right_arm_roll_link", "right_elbow_pitch_link",
)
JOINT_NAMES = (
    "left_thigh_pitch_joint", "left_thigh_roll_joint", "left_thigh_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_thigh_pitch_joint", "right_thigh_roll_joint", "right_thigh_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "torso_joint", "left_arm_pitch_joint", "left_arm_roll_joint", "left_arm_yaw_joint",
    "left_elbow_pitch_joint", "right_arm_pitch_joint", "right_arm_roll_joint",
    "right_arm_yaw_joint", "right_elbow_pitch_joint",
)
LEGS = [
    ("left_ankle_roll_link",
     ["left_thigh_pitch_joint", "left_thigh_roll_joint", "left_thigh_yaw_joint",
      "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint"]),
    ("right_ankle_roll_link",
     ["right_thigh_pitch_joint", "right_thigh_roll_joint", "right_thigh_yaw_joint",
      "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint"]),
]

CTX = 0.006
MIN_RUN = 3
ITERS = 30
LAM = 1e-3
ROT_W = 1.0
POS_W = 1.0
LOCK_W = 1.6       # 水平锁定权重高于 z，优先消滑步

_M = _D = None
_ANK = None
_G = None
_LEG = None


def _setup() -> None:
    global _M, _D, _ANK, _G, _LEG
    if _M is not None:
        return
    _M = mujoco.MjModel.from_xml_path(str(XML))
    _D = mujoco.MjData(_M)
    _ANK = [mujoco.mj_name2id(_M, mujoco.mjtObj.mjOBJ_BODY, ln) for ln, _ in LEGS]
    _G = {b: [g for g in range(_M.ngeom) if _M.geom_bodyid[g] == b
              and _M.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH] for b in _ANK}
    _LEG = []
    for link, jn in LEGS:
        bid = mujoco.mj_name2id(_M, mujoco.mjtObj.mjOBJ_BODY, link)
        adr, dof, lo, hi = [], [], [], []
        for j in jn:
            jid = mujoco.mj_name2id(_M, mujoco.mjtObj.mjOBJ_JOINT, j)
            adr.append(int(_M.jnt_qposadr[jid]))
            dof.append(int(_M.jnt_dofadr[jid]))
            lo.append(float(_M.jnt_range[jid][0]))
            hi.append(float(_M.jnt_range[jid][1]))
        _LEG.append(dict(bid=bid, adr=np.array(adr), dof=np.array(dof),
                         lo=np.array(lo), hi=np.array(hi)))


def _sole(k: int) -> float:
    b = _ANK[k]
    lo = 9.9
    for g in _G[b]:
        mid = _M.geom_dataid[g]
        s, c = _M.mesh_vertadr[mid], _M.mesh_vertnum[mid]
        v = _M.mesh_vert[s : s + c]
        rot = _D.geom_xmat[g].reshape(3, 3)
        lo = min(lo, float((v @ rot.T + _D.geom_xpos[g])[:, 2].min()))
    return lo


def _flat_target(R: np.ndarray) -> np.ndarray:
    fwd = R[:, 0].copy()
    fwd[2] = 0.0
    n = np.linalg.norm(fwd)
    fwd = np.array([1.0, 0.0, 0.0]) if n < 1e-6 else fwd / n
    up = np.array([0.0, 0.0, 1.0])
    left = np.cross(up, fwd)
    left /= max(np.linalg.norm(left), 1e-9)
    return np.column_stack([fwd, left, up])


def _lowest_vertex_local(k: int) -> np.ndarray:
    """当前姿态下，脚底最低顶点在踝 body 坐标系中的位置。"""
    b = _ANK[k]
    best = None
    R = _D.xmat[b].reshape(3, 3)
    origin = _D.xpos[b]
    for g in _G[b]:
        mid = _M.geom_dataid[g]
        s, c = _M.mesh_vertadr[mid], _M.mesh_vertnum[mid]
        v = _M.mesh_vert[s : s + c]
        w = v @ _D.geom_xmat[g].reshape(3, 3).T + _D.geom_xpos[g]
        i = int(np.argmin(w[:, 2]))
        if best is None or w[i, 2] < best[0]:
            best = (float(w[i, 2]), w[i].astype(np.float64))
    return R.T @ (best[1] - origin)


def _detect(q: np.ndarray, relative: bool = False) -> list[list[tuple[int, int]]]:
    """返回每只脚的接触段列表 [(起始帧, 结束帧)]。

    relative=True 时用「相对滚动最小值」判据，适用于楼梯/台阶等地面高度不为 0 的场景
    （此时绝对 z 判据会失效，一个接触段都检不出来）。
    """
    raw = [[], []]
    for i in range(len(q)):
        _D.qpos[:] = q[i]
        mujoco.mj_forward(_M, _D)
        for k in range(2):
            raw[k].append(_sole(k))
    masks = [[], []]
    W = 9
    for k in range(2):
        s = np.array(raw[k])
        if relative:
            lo = np.array([s[max(0, i - W): i + W + 1].min() for i in range(len(s))])
            masks[k] = list(s - lo < CTX)
        else:
            masks[k] = list(s < CTX)
    out: list[list[tuple[int, int]]] = [[], []]
    for k in range(2):
        mk = masks[k]
        i = 0
        while i < len(mk):
            if not mk[i]:
                i += 1
                continue
            j = i
            while j + 1 < len(mk) and mk[j + 1]:
                j += 1
            if j - i + 1 >= MIN_RUN:
                out[k].append((i, j))
            i = j + 1
    return out


def _solve_frame(q: np.ndarray, i: int, k: int, target_p: np.ndarray,
                 flat: bool) -> None:
    spec = _LEG[k]
    _D.qpos[:] = q[i]
    mujoco.mj_forward(_M, _D)
    target_R = _flat_target(_D.xmat[spec["bid"]].reshape(3, 3)) if flat else None
    for _ in range(ITERS):
        cur_p = _D.xpos[spec["bid"]]
        ep = target_p - cur_p
        errs = [LOCK_W * ep[0], LOCK_W * ep[1], POS_W * ep[2]]
        if target_R is not None:
            cur_R = _D.xmat[spec["bid"]].reshape(3, 3)
            eR = target_R @ cur_R.T
            ang = np.arccos(np.clip((np.trace(eR) - 1) / 2, -1, 1))
            if ang < 1e-6:
                er = np.zeros(3)
            else:
                ax = np.array([eR[2, 1] - eR[1, 2], eR[0, 2] - eR[2, 0], eR[1, 0] - eR[0, 1]])
                nrm = np.linalg.norm(ax)
                er = ax / nrm * ang if nrm > 1e-9 else np.zeros(3)
            err = np.concatenate([np.array(errs), ROT_W * er])
        else:
            err = np.array(errs)
        if np.linalg.norm(err) < 5e-5:
            return
        jacp = np.zeros((3, _M.nv))
        jacr = np.zeros((3, _M.nv))
        mujoco.mj_jacBody(_M, _D, jacp, jacr, spec["bid"])
        rows = [LOCK_W * jacp[0:1], LOCK_W * jacp[1:2], POS_W * jacp[2:3]]
        if target_R is not None:
            rows.append(ROT_W * jacr)
        J = np.vstack(rows)[:, spec["dof"]]
        dq = J.T @ np.linalg.solve(J @ J.T + LAM * np.eye(J.shape[0]), err)
        q[i, spec["adr"]] = np.clip(q[i, spec["adr"]] + dq, spec["lo"], spec["hi"])
        _D.qpos[:] = q[i]
        mujoco.mj_forward(_M, _D)


def process(job: dict) -> dict:
    src, dst, name = Path(job["src"]), Path(job["dst"]), job["name"]
    dst.mkdir(parents=True, exist_ok=True)
    out = dst / name
    if out.exists() and out.stat().st_size > 0:
        return {"name": name, "skipped": True}
    _setup()
    with np.load(src / name) as z:
        data = {k: z[k] for k in z.files}
    bp = data["body_pos_w"].astype(np.float64).copy()
    bq = data["body_quat_w"].astype(np.float64)
    jp = data["joint_pos"].astype(np.float64)
    q = np.concatenate([bp[:, 0, :3], bq[:, 0, :4], jp], axis=1)

    segs = _detect(q, relative=bool(job.get("relative_contact")))
    # 每段记录锚点与 z 轨迹：锚点取段内踝水平位置的中位（实测比锚定顶点更稳，
    # 顶点锚定会因贴平改变脚掌姿态而使 z 目标失配，反而制造新的接触段）
    plan: list[dict] = []
    for k in range(2):
        bid = _LEG[k]["bid"]
        for (a, b) in segs[k]:
            xs, ys, zs = [], [], []
            for i in range(a, b + 1):
                _D.qpos[:] = q[i]
                mujoco.mj_forward(_M, _D)
                xs.append(_D.xpos[bid][0]); ys.append(_D.xpos[bid][1])
                zs.append(_D.xpos[bid][2])
            # 锚点用段首（触地瞬间）位置，而不是段中位：
            # 高速片段接触段只有 2~3 帧，中位会被后续滑动带偏；
            # 冻结到触地点才是真实脚掌行为（P1 改进）。
            anchor_i = 0 if job.get("anchor", "median") == "first" else len(xs) // 2
            # 速度门限：段内平均水平速度已经低于门限就不动它，
            # 避免 IK 在本来没滑的段上制造新误差。
            span_v = float(np.hypot(xs[-1] - xs[0], ys[-1] - ys[0])
                           / max(1, b - a) * float(np.ravel(data["fps"])[0]))
            if span_v < float(job.get("vel_gate", 0.0)) and b - a >= 1:
                continue
            plan.append(dict(k=k, a=a, b=b,
                             ax=float(xs[anchor_i]), ay=float(ys[anchor_i]),
                             zs=np.array(zs)))

    for p in plan:
        for i in range(p["a"], p["b"] + 1):
            tp = np.array([p["ax"], p["ay"], p["zs"][i - p["a"]]])
            _solve_frame(q, i, p["k"], tp, flat=True)

    bidx = [mujoco.mj_name2id(_M, mujoco.mjtObj.mjOBJ_BODY, b) for b in BODY_NAMES]
    jidx = [mujoco.mj_name2id(_M, mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINT_NAMES]
    jadr = [_M.jnt_qposadr[j] for j in jidx]
    T, B = len(q), len(bidx)
    nbp = np.empty((T, B, 3)); nbq = np.empty((T, B, 4)); njp = np.empty((T, len(jidx)))
    for i in range(T):
        _D.qpos[:] = q[i]
        mujoco.mj_forward(_M, _D)
        nbp[i] = _D.xpos[bidx]; nbq[i] = _D.xquat[bidx]; njp[i] = q[i][jadr]

    lows = np.empty(T)
    for i in range(T):
        _D.qpos[:] = np.concatenate([nbp[i, 0], nbq[i, 0], njp[i]])
        mujoco.mj_forward(_M, _D)
        lows[i] = min(_sole(0), _sole(1))
    if job.get("keep_z"):
        pass          # 地形：保留垂直运动
    else:
        nbp[:, :, 2] += -float(np.median(lows))
    fps = float(np.ravel(data["fps"])[0])
    data["body_pos_w"] = nbp.astype(np.float32)
    data["body_quat_w"] = nbq.astype(np.float32)
    data["joint_pos"] = njp.astype(np.float32)
    data["body_lin_vel_w"] = np.gradient(nbp, 1.0 / fps, axis=0).astype(np.float32)
    data["joint_vel"] = np.gradient(njp, 1.0 / fps, axis=0).astype(np.float32)
    np.savez_compressed(out, **data)
    return {"name": name, "segments": len(plan)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=Path, required=True)
    ap.add_argument("--dst", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--relative-contact", action="store_true",
                    help="用相对滚动最小值判接触（地形/台阶必须加）")
    ap.add_argument("--anchor", choices=("first", "median"), default="first",
                    help="锚点取接触段首帧（触地冻结）还是中位")
    ap.add_argument("--vel-gate", type=float, default=0.0,
                    help="段内平均水平速度低于此值(m/s)就不改动")
    ap.add_argument("--keep-z", action="store_true",
                    help="保留垂直运动（地形/倒地片段必须加，避免抹平爬升）")
    a = ap.parse_args()
    files = sorted(p.name for p in a.src.glob("*.npz"))
    if a.limit:
        files = files[: a.limit]
    if not files:
        print("空池")
        return 1
    jobs = [{"src": str(a.src), "dst": str(a.dst), "name": n,
             "keep_z": bool(getattr(a, "keep_z", False)),
             "relative_contact": bool(getattr(a, "relative_contact", False)),
        "anchor": a.anchor, "vel_gate": float(a.vel_gate)} for n in files]
    from multiprocessing import Pool
    seg = 0
    with Pool(a.workers) as pool:
        for i, r in enumerate(pool.imap_unordered(process, jobs, chunksize=1), 1):
            seg += r.get("segments", 0)
            if i % 50 == 0 or i == len(jobs):
                print(f"  {i}/{len(jobs)}", flush=True)
    print(f"\n共处理 {len(jobs)} 段，锁定 {seg} 个接触段")
    print(f"-> {a.dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
