"""CMU 舞蹈 / 特技 / 交互子集（与 dm_control 的移动池分开，便于独立配比）。"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmu_common import (available_clips, cmu_root, find_trials, load_trials,
                        summarize, write_manifest, OUT_DEFAULT)

SUBSETS = {
    "15": ("dance", "各种日常行为 + 舞蹈动作"), "93": ("dance", "Charleston 舞"),
    "94": ("dance", "印度舞"), "103": ("dance", "Charleston 舞"),
    "131": ("dance", "Michael Jackson 风格"), "137": ("dance", "风格化动作"),
    "49": ("stunt", "现代舞 + 体操"), "55": ("stunt", "剑术"), "56": ("stunt", "武术"),
    "75": ("stunt", "跳跃 / 跳房子"), "88": ("stunt", "杂技"), "89": ("stunt", "杂技"),
    "90": ("stunt", "侧手翻 / 杂技 / 舞蹈"), "118": ("stunt", "跳跃"),
    "127": ("stunt", "跑跳闪避翻滚"), "128": ("stunt", "跑跳闪避翻滚"),
    "135": ("stunt", "武术步法"),
    "18": ("interact", "双人：握手/拉扯/抵抗/争吵"),
    "19": ("interact", "双人：握手/拉扯/抵抗/争吵"),
    "20": ("interact", "双人：游戏/队形"), "21": ("interact", "双人：游戏/队形"),
    "22": ("interact", "双人：对话/拍桌/指点"), "23": ("interact", "双人：对话/拍桌/指点"),
    "33": ("interact", "抛接橄榄球 A"), "34": ("interact", "抛接橄榄球 B"),
    "123": ("interact", "提行李箱（变重量）"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description="CMU 舞蹈/特技/交互子集")
    ap.add_argument("--trials", type=Path, default=None)
    ap.add_argument("--cmu-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    a = ap.parse_args()
    root = a.cmu_root or cmu_root()
    tj = find_trials(root, a.trials)
    if tj is None:
        print("找不到 trials.json，用 --trials 指定")
        return 2
    have = available_clips(root)
    rows = []
    for t in load_trials(tj):
        s = str(t["subject"])
        if s not in SUBSETS or t["clip"] not in have:
            continue
        g, note = SUBSETS[s]
        rows.append({"clip": t["clip"], "group": g, "subject": s,
                     "source_format": "bvh", "desc": t.get("desc", ""), "note": note})
    rows.sort(key=lambda r: (r["group"], r["clip"]))
    p = write_manifest(rows, a.out, "dsi_candidates_448.json")
    print(f"{len(rows)} 段 -> {p.name}   {summarize(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
