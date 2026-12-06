"""统一的视频写入器：优先用 NVENC（独显硬件编码），失败自动回落 libx264。

为什么
    之前三个渲染脚本都写死 codec="libx264"，纯 CPU 编码，是导出耗时的大头。
    机器上有 RTX 5070，ffmpeg 带 h264_nvenc，换过去可快 3~5 倍且几乎不占 CPU。

另一个瓶颈（MuJoCo 离屏渲染走核显）不是编码能解决的：
    Windows 下 MuJoCo 只能用 WGL，默认 GL 设备常被分到核显。
    要绑独显需在系统里给 python.exe 设「高性能」偏好，见 tools/gpu_preference.py。

用法
    from video import writer
    with writer(path, fps=25) as w:
        w.append_data(frame)
"""
from __future__ import annotations

import os
from contextlib import contextmanager

import imageio.v2 as imageio

# NVENC 质量参数：p4 平衡档 + VBR + cq 23，与 libx264 quality=8 观感接近
_NVENC = {
    "codec": "h264_nvenc",
    "quality": None,
    "output_params": ["-preset", "p4", "-rc", "vbr", "-cq", "23", "-b:v", "0"],
}
_X264 = {"codec": "libx264", "quality": 8, "output_params": None}

_ENV = os.environ.get("ROBORIGO_VIDEO_CODEC", "auto").lower()


def _params(kind: str) -> dict:
    base = {"macro_block_size": None, "pixelformat": "yuv420p"}
    spec = _NVENC if kind == "nvenc" else _X264
    if spec["quality"] is not None:
        base["quality"] = spec["quality"]
    if spec["output_params"]:
        base["output_params"] = spec["output_params"]
    base["codec"] = spec["codec"]
    return base


@contextmanager
def writer(path, fps: float = 25.0, prefer: str | None = None):
    """打开视频写入器；NVENC 不可用（或无独显）时自动回落 libx264。"""
    kind = (prefer or _ENV).lower()
    order = ["x264"] if kind == "x264" else (["nvenc"] if kind == "nvenc" else ["nvenc", "x264"])
    last = None
    for k in order:
        try:
            w = imageio.get_writer(str(path), fps=fps, **_params(k))
        except Exception as exc:  # noqa: BLE001
            last = exc
            continue
        try:
            yield w
            return
        finally:
            try:
                w.close()
            except Exception:  # noqa: BLE001
                pass
    raise RuntimeError(f"无法创建视频写入器 {path}: {last}")


def write_frames(path, frames, fps: float = 25.0, prefer: str | None = None) -> None:
    with writer(path, fps=fps, prefer=prefer) as w:
        for f in frames:
            w.append_data(f)


def available() -> dict:
    """探测可用编码器（供自检）。"""
    import subprocess
    out = {"nvenc": False, "x264": True, "detail": ""}
    try:
        from imageio_ffmpeg import get_ffmpeg_exe
        exe = get_ffmpeg_exe()
        r = subprocess.run([exe, "-hide_banner", "-encoders"],
                           capture_output=True, text=True, timeout=30)
        out["nvenc"] = "h264_nvenc" in r.stdout
        out["detail"] = exe
    except Exception as exc:  # noqa: BLE001
        out["detail"] = f"探测失败: {exc}"
    return out
