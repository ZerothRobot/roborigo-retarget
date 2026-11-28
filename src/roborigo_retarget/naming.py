# Copyright (c) 2026-2027 zh
"""
内容：
    源骨骼到 SMPL 语义节点的名称映射：规范化、别名解析与缺失报告。
    语义节点与 scripts/smpl_replay.py 的 SKELETON_TO_SMPL 保持一致。
"""

from __future__ import annotations

import re
from pathlib import Path

import yaml

# 与 scripts/smpl_replay.py::SKELETON_TO_SMPL 的键顺序一致
CANONICAL_BONES = (
    "hips",
    "left_up_leg",
    "left_leg",
    "left_foot",
    "left_toe",
    "right_up_leg",
    "right_leg",
    "right_foot",
    "right_toe",
    "spine1",
    "spine2",
    "chest",
    "neck",
    "head",
    "left_shoulder",
    "left_arm",
    "left_fore_arm",
    "left_hand",
    "right_shoulder",
    "right_arm",
    "right_fore_arm",
    "right_hand",
)

DERIVED_BONES = ("hips_mean", "shoulder_mean")
REPLAY_BODY_NAMES = CANONICAL_BONES + DERIVED_BONES

# toe / hand 允许在源骨架缺失时由相邻骨骼合成
SYNTHESIZABLE_BONES = ("left_toe", "right_toe", "left_hand", "right_hand")

DEFAULT_ALIAS_PATH = Path("config/skeleton/source_bone_mappings.yaml")

_NON_ALNUM = re.compile(r"[^a-z0-9]+")


def normalize_bone_name(name: str) -> str:
    """去掉命名空间与大小写差异：mixamorig:LeftArm -> leftarm。"""
    text = str(name).split(":")[-1].split("|")[-1]
    return _NON_ALNUM.sub("", text.lower())


def load_aliases(path: Path = DEFAULT_ALIAS_PATH) -> dict[str, tuple[str, ...]]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"骨骼别名配置不存在：{path}")
    payload = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    raw = payload.get("canonical_bones")
    if not isinstance(raw, dict):
        raise ValueError(f"骨骼别名配置缺少 canonical_bones：{path}")
    aliases: dict[str, tuple[str, ...]] = {}
    for canonical, values in raw.items():
        if isinstance(values, str):
            values = [values]
        aliases[str(canonical)] = tuple(str(value) for value in values)
    return aliases


def resolve_canonical_bones(
    bone_names: list[str],
    aliases: dict[str, tuple[str, ...]],
) -> tuple[dict[str, int], dict[str, list[str]]]:
    """返回（语义名 -> 源骨骼下标，缺失项 -> 候选别名）。"""
    lookup: dict[str, int] = {}
    for index, name in enumerate(bone_names):
        lookup.setdefault(normalize_bone_name(name), index)

    resolved: dict[str, int] = {}
    used: set[int] = set()
    missing: dict[str, list[str]] = {}
    for canonical in CANONICAL_BONES:
        candidates = aliases.get(canonical, (canonical,))
        index = None
        for alias in candidates:
            candidate_index = lookup.get(normalize_bone_name(alias))
            if candidate_index is not None and candidate_index not in used:
                index = candidate_index
                break
        if index is None:
            if canonical not in SYNTHESIZABLE_BONES:
                missing[canonical] = list(candidates)
            continue
        resolved[canonical] = index
        used.add(index)
    return resolved, missing
