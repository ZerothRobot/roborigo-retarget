"""用 FRDV 注册 RoboRigo：从 MJCF 生成 FRDV 的重定向机器人配置。

用法
    python tools/frdv_register.py                     # 输出到 output/frdv_conf
    python tools/frdv_register.py --out some/dir
    python tools/frdv_register.py --xml /path/to/roborigo.xml

环境变量
    FRDV_LIB      FRDV 源码/安装目录（若未安装到当前 Python 环境）
    ROBORIGO_MJCF 机器人 MJCF 路径（见 tools/robot_model.py）
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from robot_model import mjcf_path  # noqa: E402

DEFAULT_OUT = Path(__file__).resolve().parent.parent / "output" / "frdv_conf"


def main() -> int:
    ap = argparse.ArgumentParser(description="用 FRDV 注册 RoboRigo 机器人配置")
    ap.add_argument("--xml", type=Path, default=None, help="MJCF 路径（默认用 robot_model 解析）")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT, help="输出目录")
    ap.add_argument("--name", default="roborigo", help="机器人名")
    a = ap.parse_args()

    libs = os.environ.get("FRDV_LIB", "")
    if libs:
        sys.path.insert(0, libs)
    try:
        from frdv.cli.new_robot import main as new_robot_main
    except ImportError as exc:
        print(f"未找到 frdv：{exc}\n请 pip install \"frdv @ git+https://github.com/DARoSLab/FRDV.git\""
              " 或设置 FRDV_LIB")
        return 2

    xml = a.xml or mjcf_path()
    a.out.mkdir(parents=True, exist_ok=True)
    return int(new_robot_main([str(xml), "--name", a.name,
                               "--out", str(a.out), "--force"]) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
