#!/usr/bin/env python3
# Copyright (c) 2026-2027 zh
"""
内容：
    把 BVH / GLB / glTF 动作转换为统一骨架 NPZ（骨骼名、父节点、世界位置与姿态）。
    便于复用、回归与单独渲染，不做骨骼语义映射。

用法：
    python scripts/import_motion.py --motion-file /path/to/motion.bvh \
      --output output_data/unified/motion.npz
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roborigo_retarget import load_bundle


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import BVH / GLB motion into a unified skeleton NPZ.")
    parser.add_argument("--motion-file", type=Path, required=True)
    parser.add_argument("--source-type", choices=("auto", "bvh", "gltf"), default="auto")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--fps", type=float, default=0.0, help="目标帧率；0 表示保持源帧率（GLB 缺省 30）")
    parser.add_argument("--unit", choices=("auto", "m", "cm", "mm"), default="auto")
    parser.add_argument("--up-axis", choices=("auto", "y", "z"), default="auto")
    parser.add_argument("--clip", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.motion_file.expanduser().resolve()
    bundle = load_bundle(
        source,
        source_format=args.source_type,
        unit=args.unit,
        up_axis=args.up_axis,
        fps=args.fps if args.fps > 0.0 else None,
        clip=args.clip,
    )
    output = args.output or (Path("output_data/unified") / f"{source.stem}.npz")
    bundle.save(output)
    print(
        json.dumps(
            {
                "source": str(source),
                "output": str(output),
                "source_format": bundle.source_format,
                "frame_count": int(bundle.positions.shape[0]),
                "bone_count": len(bundle.bone_names),
                "fps": bundle.framerate,
                "root_bone": bundle.bone_names[bundle.root_index],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
