"""CMU MoCap 子集挑选的公共部分。

CMU 的 trials.json 是从 CMU 官网抓取的试验清单，含每个 trial 的受试者类别描述。
它不是 CMU 数据包的一部分，需要自行准备；本模块只负责路径查找与骨架可用性判断。
"""
from __future__ import annotations

import json
import os
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
OUT_DEFAULT = REPO / "data" / "cmu" / "manifests"


def cmu_root() -> Path:
    return Path(os.environ.get("CMU_ROOT", r"C:\cmu-mocap"))


def find_trials(root: Path, given: Path | None = None) -> Path | None:
    if given is not None:
        return given if given.is_file() else None
    for c in (root / "trials.json", root / "data" / "cmu" / "trials.json",
              root.parent / "trials.json"):
        if c.is_file():
            return c
    return None


def load_trials(path: Path) -> list[dict]:
    return json.loads(path.read_text(encoding="utf-8"))["trials"]


def available_clips(root: Path) -> set[str]:
    """返回本地有 BVH 的片段名集合。"""
    for cand in (root / "bvh", root / "data" / "cmu" / "bvh"):
        if cand.is_dir():
            return {p.stem for p in cand.glob("*.bvh")}
    return set()


def write_manifest(rows: list[dict], out_dir: Path, name: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    p = out_dir / name
    p.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return p


def summarize(rows: list[dict], key: str = "group") -> str:
    c = Counter(r[key] for r in rows)
    return "  ".join(f"{k} {v}" for k, v in c.most_common())
