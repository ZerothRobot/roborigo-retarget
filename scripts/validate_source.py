# Copyright (c) 2026-2027 zh
"""
内容：
    校验重定向源文件是否为可读取的动作序列。
    不启动重定向，只返回 ok / reason / frame_count。

用法：
    python scripts/validate_source.py --workspace /path/to/Zeroth-RoboRigo \
      --path motion.npz --source-type smplx
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roborigo_retarget.motion import validate_source


def main() -> int:
  parser = argparse.ArgumentParser(description="Validate a retarget source motion.")
  parser.add_argument("--workspace", type=Path, required=True)
  parser.add_argument("--path", type=Path, required=True)
  parser.add_argument("--source-type", choices=("robot", "smplx", "bvh", "glb"), required=True)
  args = parser.parse_args()
  result = validate_source(args.path, args.source_type, args.workspace)
  print(json.dumps(result, ensure_ascii=False))
  return 0 if result["ok"] else 1


if __name__ == "__main__":
  raise SystemExit(main())
