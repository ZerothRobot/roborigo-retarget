"""从 dm_control 的 cmu_subsets.py 提取社区公认的 CMU 命名子集。

dm_control（DeepMind）在 locomotion/tasks/reference_pose/cmu_subsets.py 里定义了
五个 ClipCollection：GET_UP / LOCOMOTION_SMALL / WALK_TINY / RUN_JUMP_TINY / ALL。
这是目前最接近「社区公认可直接调用的 CMU 子集」的官方参照。

条目格式为 'CMU_139_16'（受试者补到 3 位），这里统一转成本地文件名 `139_16`。
"""
from __future__ import annotations

import os

import json
import re
from pathlib import Path

SRC = Path(r"C:\Users\admin\Documents\ZerothRobot\dm_control\dm_control\locomotion"
           r"\tasks\reference_pose\cmu_subsets.py")
AUDIT = Path(os.environ.get("CMU_ROOT", r"C:\cmu-mocap"))
OUT = Path(__file__).resolve().parent.parent / "data" / "cmu" / "manifests"
ORDER = ("WALK_TINY", "RUN_JUMP_TINY", "GET_UP", "LOCOMOTION_SMALL", "ALL")


def parse() -> dict[str, list[str]]:
    text = SRC.read_text(encoding="utf-8")
    out: dict[str, list[str]] = {}
    for name in ORDER:
        key = f"{name} = ClipCollection("
        if key not in text:
            continue
        seg = text[text.index(key):]
        seg = seg[: seg.index(")")]
        ids = re.findall(r"CMU_(\d{1,3})_(\d{1,2})", seg)
        out[name] = [f"{int(s):02d}_{int(t):02d}" for s, t in ids]
    return out


def main() -> int:
    subs = parse()
    bvh = {p.stem for p in (AUDIT / "data" / "cmu" / "bvh").glob("*.bvh")}
    amc = {p.stem for p in (AUDIT / "data" / "cmu").rglob("*.amc")}

    print("dm_control 命名子集")
    for name in ORDER:
        if name not in subs:
            continue
        clips = subs[name]
        have_b = sum(1 for c in clips if c in bvh)
        have_a = sum(1 for c in clips if c in amc)
        print(f"  {name:<18}{len(clips):>5} 段   BVH {have_b:>4}  AMC {have_a:>4}  "
              f"本地可取 {len({c for c in clips if c in bvh or c in amc}):>4}")
    print(f"  CMU_SUBSETS_DICT 键: {list(subs)}")

    # 推荐组合：训练用 LOCOMOTION_SMALL（约 40 分钟多样化移动）+ GET_UP（起身）
    rec: list[str] = []
    for name in ("LOCOMOTION_SMALL", "GET_UP", "RUN_JUMP_TINY"):
        if name in subs:
            for c in subs[name]:
                if c not in rec:
                    rec.append(c)
    avail = [c for c in rec if c in bvh or c in amc]
    print(f"\n推荐子集（LOCOMOTION_SMALL + RUN_JUMP_TINY + GET_UP，去重）: "
          f"{len(rec)} 段，本地可取 {len(avail)} 段")
    miss = [c for c in rec if c not in bvh and c not in amc]
    if miss:
        print(f"  缺数据 {len(miss)} 段: {miss[:12]}")

    rows = []
    for name in ("LOCOMOTION_SMALL", "RUN_JUMP_TINY", "GET_UP"):
        for c in subs.get(name, []):
            if c not in bvh and c not in amc:
                continue
            rows.append({"clip": c, "group": name,
                         "source_format": "bvh" if c in bvh else "amc"})
    seen, uniq = set(), []
    for r in rows:
        if r["clip"] in seen:
            continue
        seen.add(r["clip"])
        uniq.append(r)
    (OUT / "cmu_dmcontrol_subset.json").write_text(
        json.dumps(uniq, indent=1, ensure_ascii=False), encoding="utf-8")
    (OUT / "cmu_dmcontrol_clips.json").write_text(
        json.dumps([r["clip"] for r in uniq], indent=1), encoding="utf-8")
    print(f"已写入 cmu_dmcontrol_subset.json（{len(uniq)} 段）")

    all_ = set()
    for v in subs.values():
        all_.update(v)
    print(f"\n所有命名子集并集 {len(all_)} 段；"
          f"本地可取 {len({c for c in all_ if c in bvh or c in amc})} 段")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
