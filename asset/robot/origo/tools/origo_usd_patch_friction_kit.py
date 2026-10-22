from pathlib import Path
import json
import math

from isaaclab.app import AppLauncher

app_launcher = AppLauncher({"headless": True})
simulation_app = app_launcher.app

from pxr import Sdf, Usd, UsdPhysics

ASSET_ROOT = Path(__file__).resolve().parents[1]
USD = ASSET_ROOT / "usd" / "origo_body_trainable_fullbody.usd"
MANIFEST = json.loads((ASSET_ROOT / "asset_manifest.json").read_text(encoding="utf-8"))
stage = Usd.Stage.Open(str(USD))
if stage is None:
    raise RuntimeError(f"Cannot open {USD}")

count = 0
for prim in stage.Traverse():
    if not prim.IsA(UsdPhysics.RevoluteJoint):
        continue
    name = prim.GetName()
    limits = MANIFEST["limits"][name]
    coulomb = float(limits["coulomb_friction_nm"])
    viscous = float(limits["viscous_damping_nm_s_per_rad"])
    prim.GetAttribute("drive:angular:physics:maxForce").Set(float(limits["effort_limit"]))
    max_velocity = prim.GetAttribute("physxJoint:maxJointVelocity")
    if not max_velocity:
        max_velocity = prim.CreateAttribute("physxJoint:maxJointVelocity", Sdf.ValueTypeNames.Float)
    max_velocity.Set(math.degrees(float(limits["velocity"])))

    legacy = prim.GetAttribute("physxJoint:jointFriction")
    if not legacy:
        legacy = prim.CreateAttribute("physxJoint:jointFriction", Sdf.ValueTypeNames.Float)
    legacy.Set(0.0)

    drive_damping = prim.GetAttribute("drive:angular:physics:damping")
    if drive_damping:
        drive_damping.Set(0.0)

    prim.CreateAttribute("orig:measuredCoulombFrictionNm", Sdf.ValueTypeNames.Float, custom=True).Set(coulomb)
    prim.CreateAttribute("orig:measuredViscousDampingNmSecPerRad", Sdf.ValueTypeNames.Float, custom=True).Set(viscous)
    count += 1

stage.GetRootLayer().Save()
print(f"ORIGO_USD_ACTUATOR_FRICTION_PATCH=PASS joints={count} effort=hardware_limit velocity=velocity_limit legacy=0", flush=True)
simulation_app.close()
