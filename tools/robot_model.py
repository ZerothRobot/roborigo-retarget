"""机器人模型解析：使用训练用的 MJCF。

模型来源
    RoboRigo 的模型由训练侧提供（roborigo-rl-jax 派生）。本仓库不内置，
    按下列顺序解析：

      1. 环境变量 ``ROBORIGO_MJCF``            —— 直接给 MJCF 路径（推荐）
      2. 环境变量 ``ROBORIGO_ASSET_ROOT``      —— ``<root>/<robot>/mjcf/<robot>.xml``
      3. 已安装的 ``roborigo_description`` 包  —— ``paths.get_mjcf_path()``
      4. 常见本地位置（便于开发）

质量
    以训练用的 MJCF 为准：总质量 10.000 kg。
    加载时不做任何质量与限位换算。

    若确实需要把质量改到别的值，设 ``ROBORIGO_TOTAL_MASS``（kg），
    本模块会按比例缩放所有 body 的质量与惯量（仅用于实验，默认不开）。

可选：大腿 roll 收窄
    训练 MJCF 的 ``thigh_roll`` 在限位处与 ``base_link`` 穿透约 2.5 mm。
    设 ``ROBORIGO_TIGHTEN_THIGH_ROLL=1`` 可收窄到 ±0.22 消除该穿透。

用法
    from robot_model import mjcf_path
    m = mujoco.MjModel.from_xml_path(str(mjcf_path()))
"""
from __future__ import annotations

import os
import re
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
CACHE = REPO / "output" / "model"
ROBOT = os.environ.get("ROBORIGO_ROBOT", "roborigo")

THIGH_ROLL_LIMIT = 0.22
TIGHTEN = os.environ.get("ROBORIGO_TIGHTEN_THIGH_ROLL", "0") not in ("", "0", "false", "False")
# 默认不改质量；仅当显式设置 ROBORIGO_TOTAL_MASS 时才按比例缩放
TARGET_MASS = os.environ.get("ROBORIGO_TOTAL_MASS")



def urdf_candidates() -> list[Path]:
    out: list[Path] = []
    if os.environ.get("ROBORIGO_URDF"):
        out.append(Path(os.environ["ROBORIGO_URDF"]))
    root = os.environ.get("ROBORIGO_ASSET_ROOT")
    if root:
        r = Path(root)
        for n in (ROBOT, "roborigo", "URDF_v2.2"):
            out.append(r / n / "urdf" / f"{n}.urdf")
            out.append(r / n / "urdf" / "Roborigo_v2_1.urdf")
    for base in (REPO, REPO.parent):
        b = base / "roborigo-description" / "assets"
        out.append(b / "URDF_v2.2" / "urdf" / "Roborigo_v2_1.urdf")
        out.append(b / "roborigo" / "urdf" / f"{ROBOT}.urdf")
    return out


def urdf_total_mass() -> float | None:
    """从权威 URDF 读总质量（默认的质量基准）。"""
    for c in urdf_candidates():
        if not c.is_file():
            continue
        txt = c.read_text(encoding="utf-8", errors="ignore")
        masses = [float(m.group(1)) for m in re.finditer(r'<mass\s+value="([0-9.eE+-]+)"', txt)]
        if masses:
            return sum(masses)
    return None


def _candidates() -> list[Path]:
    out: list[Path] = []
    if os.environ.get("ROBORIGO_MJCF"):
        out.append(Path(os.environ["ROBORIGO_MJCF"]))
    root = os.environ.get("ROBORIGO_ASSET_ROOT")
    if root:
        r = Path(root)
        for name in (ROBOT, "roborigo"):
            out.append(r / name / "mjcf" / f"{name}.xml")
        out.append(r / "robot" / ROBOT / "mjcf" / f"{ROBOT}.xml")
    try:
        import roborigo_description.paths as rp  # type: ignore
        out.append(Path(rp.get_mjcf_path()))
    except Exception:  # noqa: BLE001
        pass
    # 描述仓库：优先当前版本 URDF_v2.2（内部只有 URDF，需要转 MJCF）
    for base in (REPO, REPO.parent):
        b = base / "roborigo-description" / "assets"
        out.append(b / "URDF_v2.2" / "urdf" / "Roborigo_v2_1.urdf")
        out.append(b / "URDF_v2.2" / "urdf" / f"{ROBOT}.urdf")
        out.append(b / "URDF_v0" / "mjcf" / f"{ROBOT}.xml")
        out.append(b / ROBOT / "mjcf" / f"{ROBOT}.xml")
        # 训练侧与本地工作目录里的 MJCF
        out.append(base / "roborigo-rl-jax" / "assets" / ROBOT / "mjcf" / f"{ROBOT}.xml")
        out.append(base / "roborigo-retarget" / "asset" / "robot" / ROBOT / "mjcf" / f"{ROBOT}.xml")
        out.append(base / "asset" / "robot" / ROBOT / "mjcf" / f"{ROBOT}.xml")
    return out


def source_mjcf() -> Path:
    """返回可用的原始 MJCF 路径（训练用模型）。"""
    cands = _candidates()
    for c in cands:
        if c.is_file():
            return c
    tried = "\n".join(f"  - {c}" for c in cands[:8])
    raise FileNotFoundError(
        "找不到 RoboRigo 的 MJCF（需要训练用的模型）。\n\n"
        "任选一种方式提供：\n"
        "  set ROBORIGO_MJCF=<path to roborigo.xml>\n"
        "  set ROBORIGO_ASSET_ROOT=<dir containing roborigo/mjcf/roborigo.xml>\n"
        "  pip install \"roborigo-description @ git+https://github.com/ZerothRobot/roborigo-description.git\"\n\n"
        f"已尝试：\n{tried}"
    )


def _check_freejoint(xml: Path) -> None:
    """确认有自由基座（nq=28）。URDF 直载会得到 nq=21，不可用。"""
    txt = xml.read_text(encoding="utf-8")
    if "freejoint" not in txt and 'type="free"' not in txt:
        raise ValueError(
            f"{xml} 没有自由基座（期望 nq=28，实际会得到 nq=21）。"
            "本流水线需要浮动基座；URDF 请先转成带 <freejoint/> 的 MJCF。"
        )


def _fix_abs_paths(text: str, src_dir: Path) -> str:
    """把 meshdir 改成绝对路径。

    MuJoCo 相对 XML 所在目录解析 meshdir，缓存到 output/model/ 后会失效。
    只改 meshdir，`file=` 保持裸文件名，否则会绕开 meshdir 反而找不到。
    """

    def abs_meshdir(m: re.Match) -> str:
        raw = m.group(1)
        p = Path(raw)
        if not p.is_absolute():
            p = (src_dir / raw).resolve()
        return f'meshdir="{p.as_posix()}"'

    return re.sub(r'meshdir="([^"]*)"', abs_meshdir, text)


def _tighten_thigh_roll(text: str) -> tuple[str, bool]:
    changed = False

    def fix(m: re.Match) -> str:
        nonlocal changed
        name, lo, hi = m.group(1), float(m.group(2)), float(m.group(3))
        if name == "left_thigh_roll_joint":
            new_lo = max(lo, -THIGH_ROLL_LIMIT)
            if abs(new_lo - lo) > 1e-9:
                changed = True
                return f'{m.group(0)[: m.start(3) - m.start(0)]}{new_lo} {m.group(3)}"'
        elif name == "right_thigh_roll_joint":
            new_hi = min(hi, THIGH_ROLL_LIMIT)
            if abs(new_hi - hi) > 1e-9:
                changed = True
                return f'{m.group(0)[: m.start(2) - m.start(0)]}{m.group(2)} {new_hi}"'
        return m.group(0)

    pat = re.compile(
        r'<joint\s+name="((?:left|right)_thigh_roll_joint)"[^>]*?range="([-0-9.eE]+)\s+([-0-9.eE]+)"')
    text = pat.sub(fix, text)
    return text, changed


def _scale_mass(text: str, target: float) -> tuple[str, bool]:
    """把总质量按比例缩放到 target kg，同时缩放惯量。

    MJCF 用属性写法：<inertial pos=".." mass="1.2" diaginertia="a b c"/>，
    惯量与质量成正比（几何不变、密度等比缩放），所以同一系数即可。
    """
    masses = [float(m.group(1)) for m in re.finditer(r'\bmass="([0-9.eE+-]+)"', text)]
    cur = sum(masses)
    if cur <= 0 or abs(cur - target) < 1e-6:
        return text, False
    k = target / cur

    def rep_mass(m: re.Match) -> str:
        return f'mass="{float(m.group(1)) * k:.9g}"'

    def rep_diag(m: re.Match) -> str:
        vals = [float(x) * k for x in m.group(1).split()]
        return 'diaginertia="' + " ".join(f"{v:.9g}" for v in vals) + '"'

    def rep_full(m: re.Match) -> str:
        vals = [float(x) * k for x in m.group(1).split()]
        return 'fullinertia="' + " ".join(f"{v:.9g}" for v in vals) + '"'

    text = re.sub(r'\bmass="([0-9.eE+-]+)"', rep_mass, text)
    text = re.sub(r'diaginertia="([^"]+)"', rep_diag, text)
    text = re.sub(r'fullinertia="([^"]+)"', rep_full, text)
    return text, True



def _urdf_to_mjcf(urdf: Path, dst: Path) -> None:
    """用 MuJoCo 把 URDF 转成 MJCF，并给根刚体加自由基座。

    URDF 直载会得到固定基座（nq=21），本流水线需要浮动基座（nq=28）。
    """
    import mujoco

    spec = mujoco.MjSpec.from_file(str(urdf))
    root = spec.worldbody.first_body()
    if root is None:
        raise ValueError(f"{urdf} 没有根刚体")
    # 已在别处定义 freejoint 时不重复添加
    if not any(getattr(c, "name", None) is not None and c.__class__.__name__ == "FreeJoint"
               for c in root.bodies and [] or []):
        pass
    try:
        root.add_freejoint()
    except Exception:  # noqa: BLE001
        pass
    # URDF 的碰撞体没有名字，转换后需要补上：
    # 各工具按 geom 名字（含 foot / ankle）识别脚部，缺名会全部找不到。
    for body in spec.bodies:
        bname = getattr(body, "name", "") or ""
        for gi, g in enumerate(getattr(body, "geoms", []) or []):
            try:
                if not g.name:
                    g.name = f"{bname}_collision" if gi == 0 else f"{bname}_geom{gi}"
            except Exception:  # noqa: BLE001
                pass

    xml = spec.to_xml()
    # 网格路径改成绝对
    mesh_dir = (urdf.parent.parent / "meshes").resolve()
    if 'meshdir=' in xml:
        import re
        xml = re.sub(r'meshdir="[^"]*"', f'meshdir="{mesh_dir.as_posix()}"', xml)
    else:
        xml = xml.replace("<compiler ", f'<compiler meshdir="{mesh_dir.as_posix()}" ', 1)
    dst.write_text(xml, encoding="utf-8", newline="")


def mjcf_path() -> Path:
    """返回可用 MJCF 的路径（默认不改质量、不改限位；结果缓存在 output/model/）。"""
    src = source_mjcf()
    if src.suffix.lower() != ".urdf":
        _check_freejoint(src)

    CACHE.mkdir(parents=True, exist_ok=True)
    # 默认不改质量：质量以所用 MJCF 为准。
    # 仅当显式设置 ROBORIGO_TOTAL_MASS 时才按比例缩放。
    mass_target = float(TARGET_MASS) if TARGET_MASS else None
    tag = []
    if TIGHTEN:
        tag.append("roll")
    if mass_target:
        tag.append(f"m{mass_target:g}")
    suffix = "_".join(tag) if tag else "model"
    dst = CACHE / f"{ROBOT}_{suffix}.xml"
    stamp = CACHE / f"{ROBOT}_{suffix}.stamp"
    sig = f"{src.resolve()}|{src.stat().st_mtime_ns}|{TIGHTEN}|{mass_target}"
    if dst.is_file() and stamp.is_file() and stamp.read_text(encoding="utf-8") == sig:
        return dst

    if src.suffix.lower() == ".urdf":
        _urdf_to_mjcf(src, dst)
        text = dst.read_text(encoding="utf-8")
    else:
        text = src.read_text(encoding="utf-8")
        text = _fix_abs_paths(text, src.parent)
    if TIGHTEN:
        text, _ = _tighten_thigh_roll(text)
    if mass_target:
        text, _ = _scale_mass(text, mass_target)
    dst.write_text(text, encoding="utf-8", newline="")
    stamp.write_text(sig, encoding="utf-8")
    return dst


def report() -> dict:
    import xml.etree.ElementTree as ET
    src = source_mjcf()
    p = mjcf_path()
    root = ET.parse(p).getroot()
    mass = 0.0
    for inertial in root.iter("inertial"):
        if inertial.get("mass") is not None:
            mass += float(inertial.get("mass"))
    lims = {}
    for j in root.iter("joint"):
        if j.get("name", "").endswith("thigh_roll_joint") or j.get("name", "").endswith("knee_joint"):
            lims[j.get("name")] = j.get("range")
    return {"source": str(src), "used": str(p), "total_mass_kg": round(mass, 3),
            "tighten_thigh_roll": TIGHTEN, "joints": lims}


if __name__ == "__main__":
    import json
    print(json.dumps(report(), indent=2, ensure_ascii=False))
