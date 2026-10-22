#!/usr/bin/env python3
"""Strict provenance and cross-format checks for the ORIGO nqj13 package."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import xml.etree.ElementTree as ET
from pathlib import Path

import build_trainable_origo as build_contract
from build_trainable_origo import ANKLE_LINK_OFFSETS, ANKLE_PATCH, AXIS_OVERRIDES, JOINT_MAP, LINK_MAP, armature


def vec(text: str) -> list[float]:
    return [float(x) for x in text.split()]


def close_vec(a: str, b: str, tol: float = 2e-5) -> bool:
    va, vb = vec(a), vec(b)
    return len(va) == len(vb) and max(abs(x-y) for x, y in zip(va, vb)) <= tol

def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()



def collision_signature(link: ET.Element) -> list[tuple]:
    out = []
    for c in link.findall("collision"):
        origin = c.find("origin")
        box, sphere = c.find("geometry/box"), c.find("geometry/sphere")
        if box is not None:
            shape = ("box", tuple(vec(box.attrib["size"])))
        elif sphere is not None:
            shape = ("sphere", float(sphere.attrib["radius"]))
        else:
            shape = ("unsupported",)
        out.append((tuple(vec(origin.attrib.get("xyz", "0 0 0"))),
                    tuple(vec(origin.attrib.get("rpy", "0 0 0"))), shape))
    return out


def inertial_signature(link: ET.Element) -> list[float]:
    node = link.find("inertial")
    inertia = node.find("inertia").attrib
    return (vec(node.find("origin").attrib.get("xyz", "0 0 0"))
            + vec(node.find("origin").attrib.get("rpy", "0 0 0"))
            + [float(node.find("mass").attrib["value"])]
            + [float(inertia[k]) for k in ("ixx", "ixy", "ixz", "iyy", "iyz", "izz")])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", type=Path, required=True)
    ap.add_argument("--reference", type=Path, required=True)
    ap.add_argument("--package", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--description-root", type=Path, default=build_contract._default_description_root())
    args = ap.parse_args()
    build_contract.configure_description_contract(args.description_root.resolve())
    raw = ET.parse(args.raw).getroot()
    ref = ET.parse(args.reference).getroot()
    gen = ET.parse(args.package / "urdf" / "origo.urdf").getroot()
    mj = ET.parse(args.package / "mjcf" / "origo.xml").getroot()
    errors, notes = [], []

    raw_links = {x.attrib["name"]: x for x in raw.findall("link")}
    gen_links = {x.attrib["name"]: x for x in gen.findall("link")}
    ref_links = {x.attrib["name"]: x for x in ref.findall("link")}
    raw_joints = {x.attrib["name"]: x for x in raw.findall("joint")}
    gen_joints = {x.attrib["name"]: x for x in gen.findall("joint")}
    ref_joints = {x.attrib["name"]: x for x in ref.findall("joint")}

    if set(gen_links) != set(LINK_MAP.values()): errors.append("semantic link set mismatch")
    if set(gen_joints) != set(JOINT_MAP.values()): errors.append("semantic joint set mismatch")
    raw_mass = sum(float(x.attrib["value"]) for x in raw.findall(".//mass"))
    gen_mass = sum(float(x.attrib["value"]) for x in gen.findall(".//mass"))
    if abs(raw_mass-gen_mass) > 1e-12: errors.append(f"mass changed {raw_mass}->{gen_mass}")

    for old, new in LINK_MAP.items():
        ri, gi = inertial_signature(raw_links[old]), inertial_signature(gen_links[new])
        expected = list(ri)
        if old in ANKLE_LINK_OFFSETS:
            for i, delta in enumerate(ANKLE_LINK_OFFSETS[old]):
                expected[i] += delta
        if any(abs(a-b) > 2e-9 for a, b in zip(expected, gi)):
            errors.append(f"raw-derived inertial mismatch: {old}->{new}")
        raw_visuals = raw_links[old].findall("visual")
        gen_visuals = gen_links[new].findall("visual")
        if len(raw_visuals) != len(gen_visuals):
            errors.append(f"visual count mismatch: {old}->{new}")
        for rv, gv in zip(raw_visuals, gen_visuals):
            raw_xyz = vec(rv.find("origin").attrib.get("xyz", "0 0 0"))
            if old in ANKLE_LINK_OFFSETS:
                for i, delta in enumerate(ANKLE_LINK_OFFSETS[old]):
                    raw_xyz[i] += delta
            if not close_vec(gv.find("origin").attrib.get("xyz", "0 0 0"), " ".join(map(str, raw_xyz)), 2e-9):
                errors.append(f"raw-derived visual xyz mismatch: {old}->{new}")
            if not close_vec(gv.find("origin").attrib.get("rpy", "0 0 0"), rv.find("origin").attrib.get("rpy", "0 0 0"), 1e-12):
                errors.append(f"raw visual rpy mismatch: {old}->{new}")
            rm, gm = rv.find("geometry/mesh"), gv.find("geometry/mesh")
            if rm is None or gm is None:
                errors.append(f"visual mesh missing: {old}->{new}")
            elif Path(rm.attrib["filename"]).name != Path(gm.attrib["filename"]).name:
                errors.append(f"visual mesh identity mismatch: {old}->{new}")
        refi = inertial_signature(ref_links[new])
        if any(abs(a-b) > 2e-9 for a, b in zip(gi, refi)):
            errors.append(f"reference inertial mismatch: {new}")
        if collision_signature(gen_links[new]) != collision_signature(ref_links[new]):
            errors.append(f"collision proxy mismatch: {new}")

    for old, new in JOINT_MAP.items():
        rj, gj, vj = raw_joints[old], gen_joints[new], ref_joints[new]
        if gj.find("parent").attrib["link"] != LINK_MAP[rj.find("parent").attrib["link"]]:
            errors.append(f"parent mismatch: {new}")
        if gj.find("child").attrib["link"] != LINK_MAP[rj.find("child").attrib["link"]]:
            errors.append(f"child mismatch: {new}")
        expected_origin = ANKLE_PATCH[old][0] if old in ANKLE_PATCH else rj.find("origin").attrib["xyz"]
        expected_axis = ANKLE_PATCH[old][1] if old in ANKLE_PATCH else AXIS_OVERRIDES.get(old, rj.find("axis").attrib["xyz"])
        if not close_vec(gj.find("origin").attrib["xyz"], expected_origin, 1e-10): errors.append(f"origin mismatch: {new}")
        if not close_vec(gj.find("axis").attrib["xyz"], expected_axis, 1e-10): errors.append(f"axis mismatch: {new}")
        if not close_vec(gj.find("origin").attrib["xyz"], vj.find("origin").attrib["xyz"]): errors.append(f"reference origin mismatch: {new}")
        if not close_vec(gj.find("axis").attrib["xyz"], vj.find("axis").attrib["xyz"]): errors.append(f"reference axis mismatch: {new}")
        lo, hi, effort, velocity = build_contract.LIMITS[new]
        lim = gj.find("limit").attrib
        actual = tuple(float(lim[k]) for k in ("lower", "upper", "effort", "velocity"))
        if any(abs(a-b) > 1e-8 for a, b in zip(actual, (lo, hi, effort, velocity))): errors.append(f"limit contract mismatch: {new}")
        dyn = gj.find("dynamics").attrib
        friction, damping = build_contract.measured_dynamics(new)
        if abs(float(dyn["friction"])-friction) > 1e-9 or abs(float(dyn["damping"])-damping) > 1e-9: errors.append(f"measured dynamics mismatch: {new}")
        ref_lim = vj.find("limit").attrib
        if abs(float(ref_lim["lower"])-lo) > 1e-8 or abs(float(ref_lim["upper"])-hi) > 1e-8:
            errors.append(f"reference ROM mismatch: {new}")

    mj_joints = {x.attrib["name"]: x for x in mj.findall(".//joint") if "name" in x.attrib}
    motors = {x.attrib["joint"]: x for x in list(mj.find("actuator"))}
    if set(mj_joints) != set(gen_joints): errors.append("MJCF joint name set mismatch")
    if set(motors) != set(gen_joints): errors.append("MJCF actuator set mismatch")
    for name, joint in mj_joints.items():
        lo, hi, effort, _ = build_contract.LIMITS[name]
        if not close_vec(joint.attrib["range"], f"{lo} {hi}", 1e-8): errors.append(f"MJCF range mismatch: {name}")
        friction, damping = build_contract.measured_dynamics(name)
        if abs(float(joint.attrib["frictionloss"])-friction) > 1e-9 or abs(float(joint.attrib["damping"])-damping) > 1e-9: errors.append(f"MJCF measured dynamics mismatch: {name}")
        if abs(float(joint.attrib["armature"])-armature(name)) > 1e-9: errors.append(f"MJCF armature mismatch: {name}")
        sim_effort = build_contract.SIM_EFFORT_LIMITS[name]
        cr = vec(motors[name].attrib["ctrlrange"])
        fr = vec(motors[name].attrib["forcerange"])
        if max(abs(cr[0]+sim_effort), abs(cr[1]-sim_effort), abs(fr[0]+sim_effort), abs(fr[1]-sim_effort)) > 1e-8:
            errors.append(f"MJCF simulation effort mismatch: {name}")

    # 世界放置与场景几何：根 body 必须置于站立高度，worldbody 不得携带地面等场景几何。
    mj_world = mj.find("worldbody")
    root_bodies = mj_world.findall("body")
    expected_root_pos = f"0 0 {build_contract.fmt(build_contract.ROOT_STAND_HEIGHT)}"
    if not root_bodies or root_bodies[0].attrib.get("name") != build_contract.ROOT_LINK_NAME:
        errors.append("MJCF root body missing or misnamed")
    elif not close_vec(root_bodies[0].attrib.get("pos", "0 0 0"), expected_root_pos, 1e-9):
        errors.append(f"MJCF root body placement mismatch: {root_bodies[0].attrib.get('pos')} != {expected_root_pos}")
    imu_cfg = build_contract.IMU_CONFIG
    site = mj.find(f".//site[@name='{imu_cfg['name']}']")
    expected_imu_pos = " ".join(build_contract.fmt(float(value)) for value in imu_cfg["pos"])
    expected_imu_quat = " ".join(build_contract.fmt(float(value)) for value in imu_cfg["quat_wxyz"])
    if site is None or not close_vec(site.attrib.get("pos", "0 0 0"), expected_imu_pos, 1e-9):
        errors.append("MJCF IMU site position mismatch")
    elif not close_vec(site.attrib.get("quat", "1 0 0 0"), expected_imu_quat, 1e-9):
        errors.append("MJCF IMU site orientation mismatch")
    for sensor_key in ("quaternion", "gyro", "velocimeter", "accelerometer"):
        sensor_name = imu_cfg["sensors"][sensor_key]
        if mj.find(f"./sensor/*[@name='{sensor_name}']") is None:
            errors.append(f"MJCF IMU sensor missing: {sensor_name}")
    root_inertial = gen_links["base_link"].find("inertial/origin")
    if not close_vec(root_inertial.attrib.get("xyz", "0 0 0"), expected_imu_pos, 1e-8):
        errors.append("IMU position differs from URDF base_link inertial origin")
    manifest = json.loads((args.package / "asset_manifest.json").read_text(encoding="utf-8"))
    if manifest.get("root_stand_height") != build_contract.ROOT_STAND_HEIGHT:
        errors.append("manifest root stand height mismatch")
    if manifest.get("initial_state") != build_contract.INITIAL_STATE:
        errors.append("manifest initial state mismatch")
    manifest_imu = manifest.get("imu", {})
    imu_matches = (
        manifest_imu.get("name", manifest_imu.get("site")) == build_contract.IMU_CONFIG["name"]
        and manifest_imu.get("parent_link") == build_contract.IMU_CONFIG["parent_link"]
        and manifest_imu.get("pos") == list(build_contract.IMU_CONFIG["pos"])
        and manifest_imu.get("quat_wxyz") == list(build_contract.IMU_CONFIG["quat_wxyz"])
        and manifest_imu.get("update_rate_hz") == build_contract.IMU_CONFIG["update_rate_hz"]
        and manifest_imu.get("sensors") == build_contract.IMU_CONFIG["sensors"]
    )
    if not imu_matches:
        errors.append("manifest IMU definition mismatch")
    for name, values in build_contract.LIMITS.items():
        actual = manifest.get("limits", {}).get(name, {})
        if abs(float(actual.get("effort_limit", -1)) - values[2]) > 1e-8:
            errors.append(f"manifest hardware effort mismatch: {name}")
        if abs(float(actual.get("effort_limit_sim", -1)) - build_contract.SIM_EFFORT_LIMITS[name]) > 1e-8:
            errors.append(f"manifest simulation effort mismatch: {name}")
        if abs(float(actual.get("velocity", -1)) - values[3]) > 1e-8:
            errors.append(f"manifest velocity mismatch: {name}")
    scene_geoms = [g.attrib.get("name", "?") for g in mj_world.findall("geom")]
    if scene_geoms:
        errors.append(f"MJCF worldbody must not carry scene geoms: {scene_geoms}")
    for stale in list(mj_world.findall("light")) + list(mj_world.findall("camera")):
        errors.append(f"MJCF worldbody must not carry scene {stale.tag}")

    source_mesh_dir = args.raw.parent.parent / "meshes"
    expected_meshes = {Path(x.attrib["filename"]).name for x in raw.findall(".//visual//mesh")}
    packaged_meshes = {p.name for p in (args.package / "meshes").glob("*.STL")}
    if expected_meshes != packaged_meshes:
        errors.append(f"mesh file set mismatch: expected={sorted(expected_meshes)} packaged={sorted(packaged_meshes)}")
    for name in expected_meshes:
        if not (source_mesh_dir / name).exists() or not (args.package / "meshes" / name).exists():
            errors.append(f"mesh missing: {name}")
        elif sha256(source_mesh_dir / name) != sha256(args.package / "meshes" / name):
            errors.append(f"mesh byte hash mismatch: {name}")

    notes.extend([
        f"Raw source: {args.raw}",
        f"Raw/Generated mass: {raw_mass:.10f}/{gen_mass:.10f} kg",
        "Reference is used only for semantic validation and collision-proxy comparison.",
        "Measured dynamics: 25Nm group 0.51Nm/0.0432Nm*s/rad; 10Nm group 0.146Nm/0.0306Nm*s/rad.",
        "Intentional CAD-to-training transform: coincident ankle pitch/roll universal-joint abstraction.",
    ])
    status = "PASS" if not errors else "FAIL"
    report = [f"# ORIGO nqj13 trainable asset verification: {status}", "", "## Evidence", ""]
    report += [f"- {x}" for x in notes]
    report += ["", "## Errors", ""] + ([f"- {x}" for x in errors] if errors else ["- None"])
    args.report.write_text("\n".join(report)+"\n", encoding="utf-8")
    print(json.dumps({"status": status, "errors": errors, "report": str(args.report)}, ensure_ascii=False))
    if errors: raise SystemExit(1)


if __name__ == "__main__":
    main()
