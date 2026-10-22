# Copyright (c) 2026-2027 zh
"""统一骨架接触点与身体前向测试。"""

from __future__ import annotations

import unittest

import numpy as np

from scripts.smpl_replay import (
  REPLAY_BODY_NAMES,
  UNIFIED_SOLE_OFFSET_M,
  compute_contact_sequence,
  compute_unified_forward,
  resolve_unified_contact_positions,
)


class UnifiedContactTest(unittest.TestCase):
  def _positions(self) -> tuple[np.ndarray, dict[str, int]]:
    positions = np.zeros((2, len(REPLAY_BODY_NAMES), 3), dtype=np.float32)
    slots = {name: index for index, name in enumerate(REPLAY_BODY_NAMES)}
    positions[:, slots["left_up_leg"], 1] = 0.1
    positions[:, slots["right_up_leg"], 1] = -0.1
    positions[:, slots["left_foot"], 2] = 0.1
    positions[:, slots["right_foot"], 2] = 0.12
    positions[:, slots["left_toe"], 2] = 0.1
    positions[:, slots["right_toe"], 2] = 0.12
    return positions, slots

  def test_forward_is_derived_from_pelvis_lateral_axis(self) -> None:
    positions, _ = self._positions()
    forward = compute_unified_forward(positions)
    np.testing.assert_allclose(forward, np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]), atol=1e-6)

  def test_foot_end_offsets_are_symmetric_and_toe_is_used_as_is(self) -> None:
    positions, _ = self._positions()
    contacts = resolve_unified_contact_positions(
      positions, ("left_foot_end", "left_toe", "right_foot_end", "right_toe")
    )
    self.assertAlmostEqual(float(contacts[0, 0, 2]), 0.1 - UNIFIED_SOLE_OFFSET_M, places=6)
    self.assertAlmostEqual(float(contacts[0, 2, 2]), 0.12 - UNIFIED_SOLE_OFFSET_M, places=6)
    self.assertAlmostEqual(float(contacts[0, 1, 2]), 0.1, places=6)
    self.assertAlmostEqual(float(contacts[0, 3, 2]), 0.12, places=6)

  def test_unified_contact_sequence_marks_both_feet(self) -> None:
    positions, _ = self._positions()
    positions[:, :, 2] -= 0.06
    quaternions = np.zeros((2, len(REPLAY_BODY_NAMES), 4), dtype=np.float32)
    quaternions[..., 0] = 1.0
    _, _, states = compute_contact_sequence(
      positions,
      quaternions,
      ("left_foot_end", "left_toe", "right_foot_end", "right_toe"),
      skeleton_mjcf_path=None,
      fps=30.0,
      vel_window=1,
      vel_threshold=1.0,
      height_threshold=0.075,
      unified_source=True,
    )
    self.assertTrue(np.all(states))


if __name__ == "__main__":
  unittest.main()
