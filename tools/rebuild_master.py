"""从已有的单片段 mp4 目录重建「合集 + 总览」。"""
from __future__ import annotations

import argparse

import os

import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

V = Path(__file__).resolve().parent.parent / "output" / "videos"


def font(size: int, bold: bool = False):
    for n in ("C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
              "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf"):
        try:
            return ImageFont.truetype(n, size)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


def build_master(d: Path, out: Path, fps: int = 25) -> None:
    """用 ffmpeg concat 流复制拼接，不重新编码。

    之前是逐帧读入再写，速度慢且中途被打断会留下没有 moov atom 的坏文件
    （播放器直接报 moov atom not found）。流复制是秒级且原子性更好。
    """
    import subprocess
    files = sorted(d.glob("*.mp4"))
    if not files:
        print(f"{d.name}: 没有视频")
        return
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        ff = get_ffmpeg_exe()
    except Exception:  # noqa: BLE001
        ff = "ffmpeg"
    lst = out.with_suffix(".concat.txt")
    lst.write_text("\n".join(f"file '{f.as_posix()}'" for f in files) + "\n",
                   encoding="utf-8")
    out.unlink(missing_ok=True)
    cmd = [ff, "-hide_banner", "-loglevel", "error", "-f", "concat", "-safe", "0",
           "-i", str(lst), "-c", "copy", "-movflags", "+faststart", str(out)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0 or not out.exists():
        print(f"{out.name} 生成失败: {(r.stderr or r.stdout)[-200:]}")
        return
    lst.unlink(missing_ok=True)
    # 校验：全片解码一遍
    chk = subprocess.run([ff, "-hide_banner", "-v", "error", "-i", str(out),
                          "-f", "null", "-"], capture_output=True, text=True)
    ok = "完整" if not chk.stderr.strip() else f"有错误 {chk.stderr.strip()[:80]}"
    print(f"{out.name}  {len(files)} 段  {out.stat().st_size / 1048576:.1f} MB  解码{ok}")


def build_sheet(d: Path, out: Path, title: str, per_row: int = 5, step: int = 1) -> None:
    files = sorted(d.glob("*.mp4"))[::step]
    if not files:
        return
    tiles = []
    for f in files:
        rd = imageio.get_reader(str(f))
        try:
            n = rd.count_frames()
            frames = [rd.get_data(min(n - 1, int(n * k))) for k in (0.3, 0.6)]
        except Exception:  # noqa: BLE001
            continue
        finally:
            rd.close()
        tiles.append((np.hstack(frames), f.stem))
    if not tiles:
        return
    scale, pad, lab = 0.50, 6, 26
    tw, th = int(tiles[0][0].shape[1] * scale), int(tiles[0][0].shape[0] * scale)
    cols = per_row
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * (tw + pad) + pad, rows * (th + lab + pad) + pad + 40),
                      (12, 13, 16))
    dr = ImageDraw.Draw(sheet)
    dr.text((pad, 10), title, font=font(18, True), fill=(255, 255, 255))
    for k, (img, name) in enumerate(tiles):
        r_, c_ = divmod(k, cols)
        x, y = pad + c_ * (tw + pad), 40 + r_ * (th + lab + pad)
        sheet.paste(Image.fromarray(img).resize((tw, th), Image.LANCZOS), (x, y + lab))
        dr.rectangle([x, y, x + tw, y + lab - 2], fill=(24, 26, 32))
        dr.text((x + 5, y + 2), name, font=font(11, True), fill=(255, 205, 70))
    sheet.save(out)
    print(f"{out.name}  {sheet.size}")


def main() -> int:
    ap = argparse.ArgumentParser(description="把逐段 mp4 合成合集与总览图")
    ap.add_argument("tags", nargs="*", default=["final"],
                    help="视频子目录名，可给多个；默认为 final")
    tags = ap.parse_args().tags or ["final"]
    for tag in tags:
        d = V / tag
        if not d.is_dir():
            print(f"{tag}: 目录不存在")
            continue
        n = len(list(d.glob("*.mp4")))
        build_master(d, V / f"{tag}_合集.mp4")
        build_sheet(d, V / f"{tag}_总览.png", f"{tag} · {n} 段（左人体 右机器人）",
                    step=max(1, n // 20))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
