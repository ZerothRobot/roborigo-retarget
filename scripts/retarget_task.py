# Copyright (c) 2026-2027 zh
"""
内容：
    无头重定向任务入口：源动作 → 关键点 → IK → 指标 → report.json。

用法：
    python scripts/retarget_task.py --source motion.csv --source-type robot \
      --source-robot g1 --target-robot roborigo --report /tmp/report.json
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from roborigo_retarget.pipeline import main

if __name__ == "__main__":
  raise SystemExit(main())
