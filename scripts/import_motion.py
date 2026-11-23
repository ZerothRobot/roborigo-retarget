# Copyright (c) 2026-2027 zh
"""
内容：
    使用 roborigo-retarget 内置解析器将 BVH / GLB / glTF 转换为统一骨架 NPZ。
    不调用外部动作处理工程。

用法：
    python scripts/import_motion.py motion.bvh --output output_data/imported/motion.npz
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roborigo_retarget.importers import import_motion_to_npz


def main() -> int:
  parser = argparse.ArgumentParser(description="Import BVH / GLB / glTF into the RoboRigo unified skeleton format.")
  parser.add_argument("source", type=Path)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--source-unit", choices=("auto", "cm", "mm", "m"), default="auto")
  parser.add_argument("--fps", type=float, default=None)
  args = parser.parse_args()
  result = import_motion_to_npz(args.source, args.output, source_unit=args.source_unit, target_fps=args.fps)
  print(f"Imported {result['frame_count']} frames at {result['fps']:.6g} FPS.")
  print(f"Output: {result['output']}")
  print(f"Length unit: {result['unit']['unit']}")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
