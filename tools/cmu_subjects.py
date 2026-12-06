"""列出 CMU 受试者类别与本地可用片段数。"""
from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmu_common import available_clips, cmu_root, find_trials, load_trials


def main() -> int:
    ap = argparse.ArgumentParser(description="列出 CMU 受试者类别")
    ap.add_argument("--trials", type=Path, default=None)
    ap.add_argument("--cmu-root", type=Path, default=None)
    a = ap.parse_args()
    root = a.cmu_root or cmu_root()
    tj = find_trials(root, a.trials)
    if tj is None:
        print("找不到 trials.json，用 --trials 指定")
        return 2
    have = available_clips(root)
    agg = defaultdict(lambda: {"n": 0, "avail": 0, "desc": ""})
    for t in load_trials(tj):
        s = str(t["subject"])
        agg[s]["n"] += 1
        agg[s]["desc"] = t.get("subject_desc", "") or ""
        if t["clip"] in have:
            agg[s]["avail"] += 1
    print(f"{'subj':<6}{'trials':>7}{'avail':>7}  description")
    for s in sorted(agg, key=lambda x: int(x)):
        d = agg[s]
        print(f"{s:<6}{d['n']:>7}{d['avail']:>7}  {d['desc'][:62]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
