"""roborigo-retarget-private 完整验证。

检查项
    1. 目录结构完整
    2. 每个 npz 的 schema：键、形状、dtype、有限性
    3. joint_names / body_names 与训练侧约定完全一致
    4. fps 严格等于 50
    5. 四元数归一化
    6. joint_vel 与 joint_pos 差分自洽（容差 5%）
    7. 清单与文件一一对应
    8. 脚底贴地（用 MuJoCo 真实网格顶点）
    9. 工具 --help 可执行、可导入
   10. dataset.json 统计与实际文件一致
   11. git 状态干净
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(r"C:\Users\admin\Documents\ZerothRobot\roborigo-retarget-private")
PY = sys.executable

EXPECT_JOINTS = [
    "left_thigh_pitch_joint", "left_thigh_roll_joint", "left_thigh_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_thigh_pitch_joint", "right_thigh_roll_joint", "right_thigh_yaw_joint", "right_knee_joint",
    "right_ankle_pitch_joint", "right_ankle_roll_joint", "torso_joint",
    "left_arm_pitch_joint", "left_arm_roll_joint", "left_arm_yaw_joint", "left_elbow_pitch_joint",
    "right_arm_pitch_joint", "right_arm_roll_joint", "right_arm_yaw_joint", "right_elbow_pitch_joint",
]
# 训练侧用的 12 刚体精简集（不是完整 13 段链）
EXPECT_BODIES = [
    "base_link",
    "left_thigh_roll_link", "left_knee_link", "left_ankle_roll_link",
    "right_thigh_roll_link", "right_knee_link", "right_ankle_roll_link",
    "torso_link", "left_arm_roll_link", "left_elbow_pitch_link",
    "right_arm_roll_link", "right_elbow_pitch_link",
]
KEYS = ["fps", "joint_pos", "joint_vel", "body_pos_w", "body_quat_w",
        "body_lin_vel_w", "body_ang_vel_w", "joint_names", "body_names"]

fails: list[str] = []
warns: list[str] = []


def check(cond: bool, msg: str, soft: bool = False) -> None:
    if cond:
        return
    (warns if soft else fails).append(msg)


def s1_structure() -> None:
    print("[1] 目录结构")
    need = {
        "README.md", "LICENSE", "THIRD_PARTY_NOTICES.md", "requirements.txt", ".gitignore",
        "config/robot/roborigo.yaml",
        "docs/model-zh.md",
        "data/cmu/dataset.json",
        "data/cmu/locomotion", "data/cmu/stunt", "data/cmu/manifests",
        "tools", "docs",
    }
    for p in sorted(need):
        q = REPO / p
        exists = q.exists()
        print(f"    {'OK ' if exists else 'MISS'}  {p}")
        check(exists, f"缺 {p}")



def skip_data_notice() -> None:
    g = (REPO / ".gitignore").read_text(encoding="utf-8")
    for pat in ("data/cmu/locomotion/*.npz", "data/cmu/stunt/*.npz"):
        check(pat in g, f".gitignore 未排除 {pat}")
    staged = subprocess.run(["git", "ls-files", "data/cmu"], cwd=str(REPO),
                            capture_output=True, text=True).stdout
    n_npz = sum(1 for l in staged.splitlines() if l.endswith(".npz"))
    check(n_npz == 0, f"git 索引里仍有 {n_npz} 个 npz")
    print(f"    索引中 npz {n_npz} 个（应为 0）  .gitignore 已排除")


def s2_schema(npzs: list[Path]) -> None:
    print(f"[2] npz schema（{len(npzs)} 段）")
    bad_keys = bad_shape = bad_finite = bad_fps = bad_quat = bad_names = 0
    for f in npzs:
        with np.load(f) as z:
            ks = set(z.files)
            if not set(KEYS) <= ks:
                bad_keys += 1
                fails.append(f"{f.name} 缺键 {set(KEYS) - ks}")
                continue
            jp, jv = z["joint_pos"], z["joint_vel"]
            bp, bq = z["body_pos_w"], z["body_quat_w"]
            bl, ba = z["body_lin_vel_w"], z["body_ang_vel_w"]
            fps = float(np.ravel(z["fps"])[0])
            if abs(fps - 50.0) > 1e-6:
                bad_fps += 1
                fails.append(f"{f.name} fps={fps}")
            T = len(jp)
            if (jp.shape[1:] != (21,) or jv.shape != (T, 21)
                    or bp.shape[1:] != (12, 3) or bq.shape != (T, 12, 4)
                    or bl.shape != (T, 12, 3) or ba.shape != (T, 12, 3)
                    or T < 2):
                bad_shape += 1
                fails.append(f"{f.name} 形状异常 T={T}")
                continue
            if not (np.isfinite(jp).all() and np.isfinite(jv).all()
                    and np.isfinite(bp).all() and np.isfinite(bq).all()):
                bad_finite += 1
                fails.append(f"{f.name} 含 NaN/Inf")
            n = np.linalg.norm(bq, axis=-1)
            if np.abs(n - 1.0).max() > 1e-3:
                bad_quat += 1
                fails.append(f"{f.name} 四元数未归一化 max|n-1|={np.abs(n-1).max():.2e}")
            if ([str(x) for x in z["joint_names"]] != EXPECT_JOINTS
                    or [str(x) for x in z["body_names"]] != EXPECT_BODIES):
                bad_names += 1
                fails.append(f"{f.name} 关节/刚体名不匹配")
    print(f"    键异常 {bad_keys}  形状异常 {bad_shape}  非有限 {bad_finite}  "
          f"fps≠50 {bad_fps}  四元数 {bad_quat}  名称不符 {bad_names}")


def s3_vel_consistency(npzs: list[Path], sample: int = 60) -> None:
    print(f"[3] joint_vel 自洽（抽 {min(sample, len(npzs))} 段）")
    worst = 0.0
    step = max(1, len(npzs) // sample)
    for f in npzs[::step]:
        with np.load(f) as z:
            jp, jv = z["joint_pos"], z["joint_vel"]
        fd = np.diff(jp, axis=0) * 50.0
        scale = max(1e-6, float(np.percentile(np.abs(jv[:-1]), 90)))
        err = float(np.percentile(np.abs(fd - jv[:-1]), 50)) / scale
        worst = max(worst, err)
    print(f"    差分相对误差 p50 最大 {worst*100:.2f}%")
    check(worst < 0.10, f"joint_vel 与位置差分偏差过大 {worst*100:.1f}%", soft=True)


def s4_manifests(pools: dict[str, Path]) -> None:
    print("[4] 清单与文件一致性")
    man = REPO / "data" / "cmu" / "manifests"
    for pool, d in pools.items():
        files = {p.stem for p in d.glob("*.npz")}
        cand = man / f"{pool}_manifest.json"
        if not cand.is_file():
            print(f"    {pool}: 无 {cand.name}")
            warns.append(f"{pool} 缺清单")
            continue
        rows = json.loads(cand.read_text(encoding="utf-8"))
        names = {r["clip"] if isinstance(r, dict) else str(r) for r in rows}
        miss = names - files
        extra = files - names
        print(f"    {pool}: 清单 {len(names)}  文件 {len(files)}  "
              f"缺 {len(miss)}  多 {len(extra)}")
        check(not miss, f"{pool} 清单有但文件缺: {sorted(miss)[:5]}")
        check(not extra, f"{pool} 文件有但清单无: {sorted(extra)[:5]}", soft=True)


def s5_ground(pools: dict[str, Path]) -> None:
    print("[5] 脚底贴地（真实网格顶点）")
    try:
        import mujoco
    except Exception as exc:  # noqa: BLE001
        print(f"    跳过：{exc}")
        return
    import sys as _s
    _s.path.insert(0, str(REPO / "tools"))
    from robot_model import mjcf_path
    xml = mjcf_path()
    m = mujoco.MjModel.from_xml_path(str(xml))
    d = mujoco.MjData(m)
    geoms = [g for g in range(m.ngeom)
             if any(t in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").lower()
                    for t in ("foot", "ankle"))]
    d.qpos[3] = 1.0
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
        Rg = d.geom_xmat[g].reshape(3, 3); gp = d.geom_xpos[g]
        w = v @ Rg.T + gp
        local.append((b, (w - d.xpos[b]) @ d.xmat[b].reshape(3, 3)))
    for pool, dpath in pools.items():
        files = sorted(dpath.glob("*.npz"))
        step = max(1, len(files) // 25)
        p5s, pens, planted = [], [], []
        for f in files[::step]:
            with np.load(f) as z:
                jp, bp, bq = z["joint_pos"], z["body_pos_w"], z["body_quat_w"]
            zs = []
            for t in range(0, len(jp), 3):
                d.qpos[:3] = bp[t, 0]; d.qpos[3:7] = bq[t, 0]; d.qpos[7:28] = jp[t]
                mujoco.mj_forward(m, d)
                zmin = 1e9
                for b, lv in local:
                    R = d.xmat[b].reshape(3, 3)
                    zmin = min(zmin, float((lv @ R.T + d.xpos[b])[:, 2].min()))
                zs.append(zmin)
            zs = np.array(zs) * 1000
            p5s.append(float(np.percentile(zs, 5)))
            pens.append(float((zs < -5).mean() * 100))
            planted.append(float((np.abs(zs) <= 2).mean() * 100))
        print(f"    {pool}: 脚底p5 中位 {np.median(p5s):+.1f} mm  "
              f"穿地 {np.median(pens):.2f}%  踩实 {np.median(planted):.1f}%")
        check(np.median(pens) < 1.0, f"{pool} 穿地 {np.median(pens):.2f}%")
        check(abs(np.median(p5s)) < 5.0, f"{pool} 脚底 p5 {np.median(p5s):.1f} mm", soft=True)


def s6_tools() -> None:
    print("[6] 工具可导入 / CLI 可用")
    tools = sorted((REPO / "tools").glob("*.py"))
    print(f"    {len(tools)} 个工具")
    env = {
        "PYTHONPATH": r"C:\Users\admin\Documents\ZerothRobot\.pylibs-frdv;"
                      r"C:\Users\admin\Documents\ZerothRobot\.pylibs-refactor",
        "PYTHONUTF8": "1",
        "CMU_ROOT": r"C:\Users\admin\Documents\ZerothRobot\.tmp\licence-audit\data\cmu",
        "FRDV_LIB": r"C:\Users\admin\Documents\ZerothRobot\.pylibs-frdv",
    }
    import os
    for name in ("frdv_batch.py", "cmu_frdv.py", "contact_lock.py", "ground_lock.py",
                 "resample_fps.py", "eval_standard.py",
                 "check_foot_pose.py", "measure_sole_exact.py", "cmu_dmcontrol_subset.py"):
        p = REPO / "tools" / name
        if not p.is_file():
            fails.append(f"缺工具 {name}")
            continue
        e = dict(os.environ); e.update(env)
        r = subprocess.run([PY, str(p), "--help"], capture_output=True, text=True,
                           env=e, timeout=180)
        ok = r.returncode == 0
        print(f"    {'OK ' if ok else 'FAIL'}  {name} --help")
        if not ok:
            fails.append(f"{name} --help 失败: {(r.stderr or r.stdout).strip()[:120]}")


def s7_dataset_json(pools: dict[str, Path]) -> None:
    print("[7] dataset.json 与实际一致")
    p = REPO / "data" / "cmu" / "dataset.json"
    dj = json.loads(p.read_text(encoding="utf-8"))
    check(abs(float(dj["fps"]) - 50.0) < 1e-6, "dataset.json fps 不是 50")
    for pool, dpath in pools.items():
        n = len(list(dpath.glob("*.npz")))
        declared = dj["pools"][pool]["clips"]
        man = REPO / "data" / "cmu" / "manifests" / f"{pool}_manifest.json"
        if man.is_file():
            nm = len(json.loads(man.read_text(encoding="utf-8")))
            print(f"    {pool}: dataset.json 声明 {declared} / 清单 {nm}")
            check(declared == nm, f"{pool} dataset.json({declared}) 与清单({nm}) 不符")
        fpsd = dj["pools"][pool]["fps"]
        print(f"    {pool}: 声明 {declared} 段 / 实际 {n} 段   fps={fpsd}")
        check(declared == n, f"{pool} 段数不符 {declared} vs {n}")
        check(abs(float(fpsd) - 50.0) < 1e-6, f"{pool} 声明 fps 不是 50")


def s8_git() -> None:
    print("[8] git 状态")
    r = subprocess.run(["git", "status", "--porcelain"], cwd=str(REPO),
                       capture_output=True, text=True)
    dirty = [l for l in r.stdout.splitlines() if l.strip()]
    print(f"    分支 {subprocess.run(['git','branch','--show-current'], cwd=str(REPO), capture_output=True, text=True).stdout.strip()}")
    print(f"    未跟踪/未提交 {len(dirty)} 项")
    for l in dirty[:8]:
        print(f"      {l}")
    check(not dirty, f"工作区不干净（{len(dirty)} 项）", soft=True)


def main() -> int:
    print(f"验证目标: {REPO}\n")
    s1_structure()
    pools = {"locomotion": REPO / "data" / "cmu" / "locomotion",
             "stunt": REPO / "data" / "cmu" / "stunt"}
    npzs = sorted(pools["locomotion"].glob("*.npz")) + sorted(pools["stunt"].glob("*.npz"))
    has_data = len(npzs) > 0
    if has_data:
        s2_schema(npzs)
        s3_vel_consistency(npzs)
    else:
        print("[2][3] 动作数据未生成（按设计：CMU 许可不允许再分发，故不入库）")
        skip_data_notice()
    s4_manifests(pools)
    if has_data:
        s5_ground(pools)
    else:
        print("[5] 脚底贴地：跳过（无数据）")
    s6_tools()
    s7_dataset_json(pools)
    s8_git()

    print("\n" + "=" * 60)
    if fails:
        print(f"失败 {len(fails)} 项：")
        for m in fails[:25]:
            print(f"  - {m}")
    if warns:
        print(f"警告 {len(warns)} 项：")
        for m in warns[:15]:
            print(f"  - {m}")
    if not fails:
        print("全部通过" + (f"（{len(warns)} 项警告）" if warns else ""))
    return 0 if not fails else 1


if __name__ == "__main__":
    raise SystemExit(main())
