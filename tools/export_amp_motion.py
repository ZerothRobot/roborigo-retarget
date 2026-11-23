#!/usr/bin/env python3
# Copyright (c) 2026-2027 zh
"""
内容：
    将 RoboRigo 重定向 CSV 导出为 AMP 训练 npz；可选按根节点高度切分 fall→getup 片段。
    输出包含 joint_pos / joint_vel / body_pos_w / body_quat_w / body_lin_vel_w /
    body_ang_vel_w / fps / joint_names / body_names，供 roborigo-rl-mjlab 的 AMPLoader 使用。

用法：
    python tools/export_amp_motion.py \
        --csv output_data/robot_motion/amp_fallAndGetUp1_subject1_from_g1_optimized_roborigo.csv \
        --output-dir ../roborigo-rl-mjlab/src/roborigo_rl_mjlab/assets/motions/roborigo/amp_recovery_roborigo_20261023 \
        --fps 50 --prefix fallAndGetUp_roborigo --segment-getup
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from migrate_e1_to_roborigo import csv_to_npz  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export an RoboRigo retarget CSV to AMP npz.")
    parser.add_argument("--csv", type=Path, required=True, help="RoboRigo 重定向 CSV")
    parser.add_argument("--output-dir", type=Path, required=True, help="npz 输出目录")
    parser.add_argument("--fps", type=float, required=True, help="CSV 的真实帧率")
    parser.add_argument("--prefix", type=str, default="motion", help="输出文件名前缀")
    parser.add_argument(
        "--segment-getup",
        action="store_true",
        help="按根高切分 fall→getup 周期；不启用时整段导出为一个 npz",
    )
    parser.add_argument("--stand-threshold", type=float, default=0.30, help="站立判定根高")
    parser.add_argument("--min-stand-frames", type=int, default=20, help="最短站立区间")
    parser.add_argument("--merge-gap-frames", type=int, default=30, help="合并邻近站立区间")
    parser.add_argument("--min-segment-frames", type=int, default=60, help="最短 getup 片段")
    return parser.parse_args()


def intervals(mask: np.ndarray) -> list[tuple[int, int]]:
    edges = np.diff(np.concatenate(([False], mask, [False])).astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def merge_intervals(
    values: list[tuple[int, int]], max_gap: int
) -> list[tuple[int, int]]:
    merged: list[tuple[int, int]] = []
    for start, end in values:
        if merged and start - merged[-1][1] <= max_gap:
            merged[-1] = (merged[-1][0], end)
        else:
            merged.append((start, end))
    return merged


def getup_segments(
    root_z: np.ndarray,
    stand_threshold: float,
    min_stand_frames: int,
    merge_gap_frames: int,
    min_segment_frames: int,
) -> list[tuple[int, int]]:
    stands = [
        (start, end)
        for start, end in intervals(root_z > stand_threshold)
        if end - start >= min_stand_frames
    ]
    stands = merge_intervals(stands, merge_gap_frames)
    if len(stands) < 2:
        return [(0, len(root_z))]
    segments: list[tuple[int, int]] = []
    previous_end = 0
    for index, (_, end) in enumerate(stands):
        if index == 0:
            previous_end = end
            continue
        if end - previous_end >= min_segment_frames:
            segments.append((previous_end, end))
        previous_end = end
    if len(root_z) - previous_end >= min_segment_frames:
        segments.append((previous_end, len(root_z)))
    return segments


def main() -> int:
    args = parse_args()
    csv_path = args.csv.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = np.loadtxt(csv_path, delimiter=",")
    rows = rows[None, :] if rows.ndim == 1 else rows
    if args.segment_getup:
        segments = getup_segments(
            rows[:, 2],
            args.stand_threshold,
            args.min_stand_frames,
            args.merge_gap_frames,
            args.min_segment_frames,
        )
    else:
        segments = [(0, len(rows))]

    print(f"[export] {csv_path} frames={len(rows)} fps={args.fps:g} segments={len(segments)}")
    with tempfile.TemporaryDirectory(prefix="roborigo_amp_export_") as temporary:
        work = Path(temporary)
        for index, (start, end) in enumerate(segments, start=1):
            clip_csv = work / f"{args.prefix}_{index:02d}.csv"
            np.savetxt(clip_csv, rows[start:end], delimiter=",", fmt="%.8f")
            clip_npz = output_dir / f"{args.prefix}_{index:02d}.npz"
            csv_to_npz(clip_csv, clip_npz, args.fps)
            print(
                f"[export] {clip_npz.name}: frames={end - start} "
                f"range=[{start},{end}) root_z=[{rows[start:end, 2].min():.3f},"
                f"{rows[start:end, 2].max():.3f}]"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
