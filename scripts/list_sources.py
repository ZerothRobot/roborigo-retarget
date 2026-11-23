# Copyright (c) 2026-2027 zh
"""
内容：
    列出工作区内可用的重定向源动作文件。

用法：
    python scripts/list_sources.py --workspace /path/to/Zeroth-RoboRigo --path dataset/lafan1_g1
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roborigo_retarget.motion import discover_sources


def main() -> int:
  parser = argparse.ArgumentParser(description="List retarget source motions.")
  parser.add_argument("--workspace", type=Path, required=True)
  parser.add_argument("--path", default=None)
  args = parser.parse_args()
  print(json.dumps(discover_sources(args.workspace, args.path), ensure_ascii=False))
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
