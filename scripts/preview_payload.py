# Copyright (c) 2026-2027 zh
"""
内容：
    生成 Web 三维回放 payload。

用法：
    python scripts/preview_payload.py --workspace /path/to/Zeroth-RoboRigo \
      --motion motion.csv --fps 30 --output /tmp/preview.json
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roborigo_retarget.preview import main

if __name__ == "__main__":
  raise SystemExit(main())
