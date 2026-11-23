# Copyright (c) 2026-2027 zh
"""逐帧关节位移与 MuJoCo 地面距离约束测试。"""

from __future__ import annotations

import unittest

import mink
import mujoco
import numpy as np

from roborigo_retarget.collision import DistancePairLimit, build_collision_avoidance_limits
from roborigo_retarget.temporal import FrameFreeJointStepLimit, FrameJointStepLimit


class KinematicConstraintTest(unittest.TestCase):
  def _model(self) -> mujoco.MjModel:
    xml = """
    <mujoco>
      <worldbody>
        <geom name="ground" type="plane" size="0 0 0.1" contype="1" conaffinity="1"/>
        <body name="slider" pos="0 0 -0.05">
          <joint name="knee_joint" type="slide" axis="0 0 1"/>
          <geom name="part_visual_0" type="sphere" size="0.1" contype="0" conaffinity="0"/>
          <geom name="part_collision_0" type="sphere" size="0.1" contype="1" conaffinity="1"/>
        </body>
        <body name="other" pos="0.4 0 0.2">
          <joint name="other_joint" type="hinge" axis="0 1 0"/>
          <geom name="other_collision_0" type="sphere" size="0.05" contype="1" conaffinity="1"/>
        </body>
      </worldbody>
    </mujoco>
    """
    return mujoco.MjModel.from_xml_string(xml)

  def test_joint_step_limit_uses_remaining_frame_window(self) -> None:
    model = self._model()
    configuration = mink.Configuration(model)
    limit = FrameJointStepLimit.from_name_patterns(model, {"other_joint": np.rad2deg(0.1)})
    self.assertIsNotNone(limit)
    limit.set_reference(configuration.q)

    knee_qpos = int(model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "other_joint")])
    qpos = configuration.q.copy()
    qpos[knee_qpos] = 0.05
    configuration.update(qpos)
    constraint = limit.compute_qp_inequalities(configuration, dt=0.01)

    np.testing.assert_allclose(constraint.h, np.array([0.05, 0.15]), atol=1e-8)
    self.assertFalse(np.all(constraint.G @ np.array([0.0, 0.1]) <= constraint.h))
    self.assertTrue(np.all(constraint.G @ np.array([0.0, -0.1]) <= constraint.h))

  def test_ground_limit_allows_recovery_upward_and_blocks_deeper_penetration(self) -> None:
    model = self._model()
    configuration = mink.Configuration(model)
    limits = build_collision_avoidance_limits(
      model,
      {
        "enabled": True,
        "ground_enabled": True,
        "self_collision_enabled": False,
        "activation_distance_m": 0.05,
        "ground_margin_m": 0.0,
      },
    )
    self.assertEqual(len(limits), 1)
    self.assertIsInstance(limits[0][1], DistancePairLimit)
    constraint = limits[0][1].compute_qp_inequalities(configuration, dt=0.01)
    self.assertGreaterEqual(constraint.G.shape[0], 1)
    self.assertLess(float(constraint.h[0]), 0.0)

    slide_dof = int(model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "knee_joint")])
    geom_ground = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "ground")
    geom_part = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "part_visual_0")
    fromto = np.empty(6)
    distance_before = mujoco.mj_geomDistance(
      model, configuration.data, geom_ground, geom_part, 0.05, fromto
    )
    qpos_plus = configuration.q.copy()
    qpos_minus = configuration.q.copy()
    epsilon = 1e-6
    mujoco.mj_integratePos(model, qpos_plus, np.array([epsilon, 0.0]), 1.0)
    mujoco.mj_integratePos(model, qpos_minus, np.array([-epsilon, 0.0]), 1.0)
    data_plus = mujoco.MjData(model)
    data_minus = mujoco.MjData(model)
    data_plus.qpos[:] = qpos_plus
    data_minus.qpos[:] = qpos_minus
    mujoco.mj_forward(model, data_plus)
    mujoco.mj_forward(model, data_minus)
    distance_plus = mujoco.mj_geomDistance(model, data_plus, geom_ground, geom_part, 0.05, fromto)
    distance_minus = mujoco.mj_geomDistance(model, data_minus, geom_ground, geom_part, 0.05, fromto)
    finite_difference = (distance_plus - distance_minus) / (2.0 * epsilon)
    self.assertLess(distance_before, 0.0)
    self.assertAlmostEqual(float(constraint.G[0, slide_dof]), -finite_difference, places=5)

    upward = np.zeros(model.nv)
    upward[slide_dof] = 1.0
    downward = -upward
    self.assertTrue(np.all(constraint.G @ upward <= constraint.h))
    self.assertFalse(np.all(constraint.G @ downward <= constraint.h))

  def test_self_collision_limit_filters_adjacent_pairs(self) -> None:
    model = self._model()
    limits = build_collision_avoidance_limits(
      model,
      {
        "enabled": True,
        "ground_enabled": False,
        "self_collision_enabled": True,
        "activation_distance_m": 0.05,
      },
    )
    self.assertEqual(len(limits), 1)
    self.assertIsInstance(limits[0][1], DistancePairLimit)
    self.assertEqual(len(limits[0][1].geom_id_pairs), 1)

  def test_free_joint_step_limit_bounds_translation_and_rotation(self) -> None:
    model = mujoco.MjModel.from_xml_string(
      """
      <mujoco>
        <worldbody>
          <body name="root">
            <joint name="root" type="free"/>
            <geom name="root_geom" type="sphere" size="0.05"/>
          </body>
        </worldbody>
      </mujoco>
      """
    )
    configuration = mink.Configuration(model)
    limit = FrameFreeJointStepLimit.from_config(
      model, {"translation_m": 0.1, "rotation_deg": 10.0}
    )
    self.assertIsNotNone(limit)
    limit.set_reference(configuration.q)

    qpos = configuration.q.copy()
    qpos[0] = 0.5
    qpos[3:7] = np.array([np.cos(np.deg2rad(15.0)), np.sin(np.deg2rad(15.0)), 0.0, 0.0])
    configuration.update(qpos)
    constraint = limit.compute_qp_inequalities(configuration, dt=0.01)

    np.testing.assert_allclose(
      constraint.h[:6], np.array([-0.4, 0.6, 0.1, 0.1, 0.1, 0.1]), atol=1e-8
    )
    np.testing.assert_allclose(
      constraint.h[6:],
      np.array(
        [
          np.deg2rad(10.0) - np.deg2rad(30.0),
          np.deg2rad(10.0) + np.deg2rad(30.0),
        ]
      ),
      atol=1e-8,
    )
    self.assertEqual(constraint.G.shape, (8, model.nv))
    self.assertFalse(
      np.all(constraint.G @ np.array([0.5, 0, 0, -0.5, 0, 0]) <= constraint.h)
    )
    self.assertTrue(
      np.all(constraint.G @ np.array([-0.5, 0, 0, -0.5, 0, 0]) <= constraint.h)
    )


if __name__ == "__main__":
  unittest.main()
