# Copyright (c) 2026-2027 zh
"""BVH / GLB 原生动作导入测试。"""

from pathlib import Path
import json
import struct
import tempfile
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from roborigo_retarget.importers import _bvh_to_arrays, import_motion_to_npz, infer_bvh_source_unit


class NativeImporterTest(unittest.TestCase):
  def test_bvh_root_offset_is_rest_offset_not_added_to_root_channels(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      source = Path(directory) / "walk.bvh"
      source.write_text(
        "HIERARCHY\nROOT Hips {\n OFFSET 900 0 700\n"
        " CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n"
        " JOINT LeftUpLeg {\n OFFSET 0 20 0\n CHANNELS 3 Zrotation Yrotation Xrotation\n }\n}\n"
        "MOTION\nFrames: 2\nFrame Time: 0.033333\n100 200 300 0 0 0 0 0 0\n"
        "200 200 300 0 0 0 0 0 0\n",
        encoding="utf-8",
      )
      self.assertEqual(infer_bvh_source_unit(source), ("cm", 20.0))
      output = Path(directory) / "walk.npz"
      result = import_motion_to_npz(source, output)
      self.assertEqual(result["frame_count"], 2)
      with np.load(output) as motion:
        names = motion["bone_names"].astype(str).tolist()
        hips = motion["positions"][:, names.index("Hips")]
        left_leg = motion["positions"][:, names.index("LeftUpLeg")]
        np.testing.assert_allclose(hips[0], [1.0, -3.0, 2.0], atol=1e-6)
        np.testing.assert_allclose(hips[1], [2.0, -3.0, 2.0], atol=1e-6)
        np.testing.assert_allclose(left_leg[0] - hips[0], [0.0, 0.0, 0.2], atol=1e-6)
        self.assertAlmostEqual(float(motion["framerate"]), 1 / 0.033333, places=4)

  def test_bvh_rotation_channels_follow_intrinsic_channel_order(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      source = Path(directory) / "rotating_arm.bvh"
      source.write_text(
        "HIERARCHY\nROOT Hips {\n OFFSET 0 0 0\n"
        " CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation\n"
        " JOINT RightArm {\n OFFSET 1 0 0\n"
        " CHANNELS 3 Zrotation Yrotation Xrotation\n }\n}\n"
        "MOTION\nFrames: 1\nFrame Time: 0.033333\n"
        "0 0 0 10 25 40 30 45 60\n",
        encoding="utf-8",
      )
      names, _, quaternions, _ = _bvh_to_arrays(source, "m")
      root_rotation = Rotation.from_euler("ZYX", [10, 25, 40], degrees=True)
      arm_rotation = Rotation.from_euler("ZYX", [30, 45, 60], degrees=True)
      up_rotation = Rotation.from_euler("x", 90.0, degrees=True)
      expected = up_rotation * root_rotation * arm_rotation
      actual = Rotation.from_quat(quaternions[0, names.index("RightArm")])
      self.assertLess((expected.inv() * actual).magnitude(), 1e-6)

  def test_glb_skin_animation_is_imported_natively_at_sixty_fps(self) -> None:
    with tempfile.TemporaryDirectory() as directory:
      source = Path(directory) / "walk.glb"
      arrays = [
        np.asarray([0.0, 0.5], dtype="<f4"),
        np.asarray([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype="<f4"),
        np.asarray([[0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]], dtype="<f4"),
      ]
      payload = bytearray()
      views = []
      accessors = []
      for array, kind, minimum, maximum in (
        (arrays[0], "SCALAR", [0.0], [0.5]),
        (arrays[1], "VEC3", None, None),
        (arrays[2], "VEC4", None, None),
      ):
        payload.extend(b"\x00" * ((4 - len(payload) % 4) % 4))
        offset = len(payload)
        raw = array.tobytes()
        payload.extend(raw)
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(raw)})
        accessor = {"bufferView": len(views) - 1, "componentType": 5126, "count": len(array), "type": kind}
        if minimum is not None:
          accessor.update({"min": minimum, "max": maximum})
        accessors.append(accessor)
      document = {
        "asset": {"version": "2.0"},
        "buffers": [{"byteLength": len(payload)}],
        "bufferViews": views,
        "accessors": accessors,
        "nodes": [{"name": "Hips", "children": [1]}, {"name": "LeftUpLeg", "translation": [0, 0.2, 0]}],
        "skins": [{"joints": [0, 1]}],
        "animations": [{"samplers": [{"input": 0, "output": 1}, {"input": 0, "output": 2}], "channels": [
          {"sampler": 0, "target": {"node": 0, "path": "translation"}},
          {"sampler": 1, "target": {"node": 1, "path": "rotation"}},
        ]}],
      }
      json_chunk = json.dumps(document, separators=(",", ":")).encode("utf-8")
      json_chunk += b" " * ((4 - len(json_chunk) % 4) % 4)
      binary_chunk = bytes(payload) + b"\x00" * ((4 - len(payload) % 4) % 4)
      total_length = 12 + 8 + len(json_chunk) + 8 + len(binary_chunk)
      source.write_bytes(
        struct.pack("<4sII", b"glTF", 2, total_length)
        + struct.pack("<II", len(json_chunk), 0x4E4F534A) + json_chunk
        + struct.pack("<II", len(binary_chunk), 0x004E4942) + binary_chunk
      )
      output = Path(directory) / "walk.npz"
      result = import_motion_to_npz(source, output)
      self.assertEqual(result["fps"], 60.0)
      self.assertEqual(result["frame_count"], 31)
      with np.load(output) as motion:
        names = motion["bone_names"].astype(str).tolist()
        hips_x = motion["positions"][:, names.index("Hips"), 0]
        np.testing.assert_allclose(hips_x[[0, -1]], [0.0, 1.0], atol=1e-6)


if __name__ == "__main__":
  unittest.main()
