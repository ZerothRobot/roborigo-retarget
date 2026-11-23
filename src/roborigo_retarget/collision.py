# Copyright (c) 2026-2027 zh
"""
内容：
    从 MuJoCo 几何体构造地面与自碰撞的逐步距离约束。
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import mink
import mujoco
import numpy as np


class DistancePairLimit(mink.Limit):
    """对激活的几何体对施加防止穿透并逐步恢复间距的线性约束。"""

    def __init__(
        self,
        model: mujoco.MjModel,
        geom_id_pairs: Sequence[tuple[int, int]],
        gain: float,
        recovery_gain: float,
        minimum_distance: float,
        detection_distance: float,
        ground_plane: bool = False,
    ) -> None:
        self.model = model
        self.geom_id_pairs = tuple((int(first), int(second)) for first, second in geom_id_pairs)
        self.gain = float(gain)
        self.recovery_gain = float(recovery_gain)
        self.minimum_distance = float(minimum_distance)
        self.detection_distance = float(detection_distance)
        self.ground_plane = bool(ground_plane)
        self.fromto = np.empty(6, dtype=np.float64)
        self.normal = np.empty(3, dtype=np.float64)
        self.jacobian_first = np.empty((3, model.nv), dtype=np.float64)
        self.jacobian_second = np.empty((3, model.nv), dtype=np.float64)

    def compute_qp_inequalities(
        self,
        configuration: mink.Configuration,
        dt: float,
    ) -> mink.Constraint:
        if not np.isfinite(dt) or dt <= 0.0:
            raise ValueError(f"Integration timestep must be positive, got {dt}")
        model = self.model
        data = configuration.data
        rows = []
        bounds = []
        for geom_first, geom_second in self.geom_id_pairs:
            if self._is_outside_broadphase(data, geom_first, geom_second):
                continue
            distance = mujoco.mj_geomDistance(
                model,
                data,
                geom_first,
                geom_second,
                self.detection_distance,
                self.fromto,
            )
            if distance >= self.detection_distance:
                continue
            self.normal[:] = self.fromto[3:] - self.fromto[:3]
            if mujoco.mju_normalize3(self.normal) <= 1e-12:
                continue
            body_first = int(model.geom_bodyid[geom_first])
            body_second = int(model.geom_bodyid[geom_second])
            if body_first == 0:
                self.jacobian_first.fill(0.0)
            else:
                mujoco.mj_jac(
                    model, data, self.jacobian_first, None, self.fromto[:3], body_first
                )
            if body_second == 0:
                self.jacobian_second.fill(0.0)
            else:
                mujoco.mj_jac(
                    model, data, self.jacobian_second, None, self.fromto[3:], body_second
                )
            normal_jacobian = self.normal @ (self.jacobian_second - self.jacobian_first)
            sign = -1.0 if distance >= 0.0 else 1.0
            rows.append(sign * normal_jacobian)
            if distance >= self.minimum_distance:
                bounds.append(self.gain * (distance - self.minimum_distance))
            else:
                bounds.append(-self.recovery_gain * (self.minimum_distance - distance))
        if not rows:
            return mink.Constraint()
        return mink.Constraint(G=np.asarray(rows), h=np.asarray(bounds))

    def _is_outside_broadphase(
        self,
        data: mujoco.MjData,
        geom_first: int,
        geom_second: int,
    ) -> bool:
        rbound = self.model.geom_rbound
        if self.ground_plane:
            other = geom_second if self.model.geom_type[geom_first] == mujoco.mjtGeom.mjGEOM_PLANE else geom_first
            return data.geom_xpos[other, 2] - rbound[other] > self.detection_distance
        centers = data.geom_xpos[[geom_first, geom_second]]
        maximum_distance = rbound[geom_first] + rbound[geom_second] + self.detection_distance
        return float(np.linalg.norm(centers[0] - centers[1])) > maximum_distance


def build_collision_avoidance_limits(
    model: mujoco.MjModel,
    settings: Mapping[str, object] | None,
) -> list[tuple[str, mink.Limit]]:
    """根据配置构造地面和自碰撞约束，地面约束使用可视几何与碰撞代理。"""
    config = dict(settings or {})
    if not config.get("enabled", False):
        return []

    ground_name = str(config.get("ground_geom", "ground"))
    ground_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, ground_name)
    if ground_id < 0:
        raise ValueError(f"Missing ground geom for collision avoidance: {ground_name}")

    collision_geom_ids = []
    ground_geom_ids = []
    for geom_id in range(model.ngeom):
        geom_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_id)
        if not geom_name or geom_name == ground_name or model.geom_bodyid[geom_id] == 0:
            continue
        if "_collision_" in geom_name and (model.geom_contype[geom_id] or model.geom_conaffinity[geom_id]):
            collision_geom_ids.append(geom_id)
            ground_geom_ids.append(geom_id)
        elif "_visual_" in geom_name:
            ground_geom_ids.append(geom_id)
    if not collision_geom_ids:
        raise ValueError("Collision avoidance is enabled but no active collision proxies were found")

    activation_distance = float(config.get("activation_distance_m", 0.05))
    gain = float(config.get("gain", 0.85))
    recovery_gain = float(config.get("recovery_gain", 0.1))
    if activation_distance < 0.0:
        raise ValueError("collision_avoidance.activation_distance_m must be non-negative")
    if not 0.0 < gain <= 1.0 or not 0.0 < recovery_gain <= 1.0:
        raise ValueError("collision_avoidance gain and recovery_gain must be in (0, 1]")

    limits: list[tuple[str, mink.Limit]] = []
    if bool(config.get("ground_enabled", True)):
        ground_limit = DistancePairLimit(
            model=model,
            geom_id_pairs=[(ground_id, geom_id) for geom_id in ground_geom_ids],
            gain=gain,
            recovery_gain=recovery_gain,
            minimum_distance=float(config.get("ground_margin_m", 0.002)),
            detection_distance=activation_distance,
            ground_plane=True,
        )
        limits.append(("ground", ground_limit))

    if bool(config.get("self_collision_enabled", True)):
        excluded_pairs = _normalize_excluded_pairs(config.get("exclude_self_collision_pairs", []))
        pairs = []
        for index, geom_a in enumerate(collision_geom_ids):
            name_a = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_a) or ""
            for geom_b in collision_geom_ids[index + 1 :]:
                name_b = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, geom_b) or ""
                if tuple(sorted((name_a, name_b))) in excluded_pairs:
                    continue
                if not _collision_pair_is_eligible(model, geom_a, geom_b):
                    continue
                pairs.append((geom_a, geom_b))
        self_limit = DistancePairLimit(
            model=model,
            geom_id_pairs=pairs,
            gain=gain,
            recovery_gain=recovery_gain,
            minimum_distance=float(config.get("self_margin_m", 0.0)),
            detection_distance=activation_distance,
        )
        limits.append(("self_collision", self_limit))
    return limits


def _collision_pair_is_eligible(model: mujoco.MjModel, geom_a: int, geom_b: int) -> bool:
    body_a = int(model.geom_bodyid[geom_a])
    body_b = int(model.geom_bodyid[geom_b])
    if model.body_weldid[body_a] == model.body_weldid[body_b]:
        return False
    if _are_direct_parent_child(model, body_a, body_b):
        return False
    type_affinity = bool(model.geom_contype[geom_a] & model.geom_conaffinity[geom_b])
    affinity_type = bool(model.geom_contype[geom_b] & model.geom_conaffinity[geom_a])
    return type_affinity or affinity_type


def _are_direct_parent_child(model: mujoco.MjModel, body_a: int, body_b: int) -> bool:
    weld_a = int(model.body_weldid[body_a])
    weld_b = int(model.body_weldid[body_b])
    parent_a = int(model.body_parentid[weld_a])
    parent_b = int(model.body_parentid[weld_b])
    return (
        weld_a == int(model.body_weldid[parent_b])
        or weld_b == int(model.body_weldid[parent_a])
    )


def _normalize_excluded_pairs(value: object) -> set[tuple[str, str]]:
    if value is None:
        return set()
    if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
        raise ValueError("collision_avoidance.exclude_self_collision_pairs must be a list")
    pairs = set()
    for index, pair in enumerate(value):
        if not isinstance(pair, Sequence) or isinstance(pair, (str, bytes)) or len(pair) != 2:
            raise ValueError(f"collision_avoidance.exclude_self_collision_pairs[{index}] must contain two geom names")
        names = tuple(str(name).strip() for name in pair)
        if not all(names):
            raise ValueError(f"collision_avoidance.exclude_self_collision_pairs[{index}] contains an empty name")
        pairs.add(tuple(sorted(names)))
    return pairs
