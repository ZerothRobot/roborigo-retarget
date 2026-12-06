"""按 CMU 官方受试者类别挑选通用子集（移动 / 特技 / 起身 / 交互）。

CMU 全量 2400+ 段里大量是社交、育儿、乐器、球类、游泳，对人形机器人 Mimic 训练
无用或有害（无腿动作、多人重叠、道具依赖）。这里按类别挑四个池。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cmu_common import (available_clips, cmu_root, find_trials, load_trials,
                        summarize, write_manifest, OUT_DEFAULT)

SUBSETS = {
    "03": ("locomotion", "不平地面行走"), "07": ("locomotion", "行走"),
    "08": ("locomotion", "行走"), "09": ("locomotion", "跑步"),
    "16": ("locomotion", "跑/跳/走"), "35": ("locomotion", "走/跑"),
    "38": ("locomotion", "走/跑"), "91": ("locomotion", "行走与转身"),
    "107": ("locomotion", "障碍行走 1"), "108": ("locomotion", "障碍行走 2"),
    "122": ("locomotion", "变高度变步长台阶"),
    "139": ("locomotion", "动作走：潜行/受伤/张望"), "143": ("locomotion", "综合采集"),
    "49": ("stunt", "体操"), "55": ("stunt", "剑术"), "56": ("stunt", "武术"),
    "88": ("stunt", "杂技"), "89": ("stunt", "杂技"),
    "90": ("stunt", "侧手翻/杂技/舞蹈"), "118": ("stunt", "跳跃"),
    "127": ("stunt", "跑跳闪避翻滚"), "128": ("stunt", "跑跳闪避翻滚"),
    "135": ("stunt", "武术步法"),
    "140": ("recovery", "从地面起身"),
    "18": ("interact", "双人：握手/拉扯/抵抗/争吵"),
    "19": ("interact", "双人：握手/拉扯/抵抗/争吵"),
    "22": ("interact", "双人：对话/拍桌/指点"),
    "23": ("interact", "双人：对话/拍桌/指点"),
    "123": ("interact", "提行李箱（变重量）"),
}


def main() -> int:
    ap = argparse.ArgumentParser(description="按受试者类别挑选 CMU 子集")
    ap.add_argument("--trials", type=Path, default=None)
    ap.add_argument("--cmu-root", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=OUT_DEFAULT)
    a = ap.parse_args()
    root = a.cmu_root or cmu_root()
    tj = find_trials(root, a.trials)
    if tj is None:
        print("找不到 trials.json，用 --trials 指定（CMU 官网试验清单）")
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
    p = write_manifest(rows, a.out, "category_subsets_448.json")
    print(f"{len(rows)} 段 -> {p.name}   {summarize(rows)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
