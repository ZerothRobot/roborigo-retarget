# 贡献指南

## 环境

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
pip install "frdv @ git+https://github.com/DARoSLab/FRDV.git"
```

机器人模型通过 `ROBORIGO_MJCF` 或 `ROBORIGO_ASSET_ROOT` 提供，见 README。

## 改动的验收

提交前请跑：

```bash
python tools/verify_repo.py
```

它会检查仓库结构、npz schema、帧率、四元数归一化、速度自洽、清单一致性、
脚底贴地、工具 CLI 与 git 状态。

## 代码风格

- Python 3.10+，`from __future__ import annotations`
- 工具一律用 `argparse`（`--help` 需可用）
- 路径不写死路径；用 `Path(__file__).resolve().parent.parent` 或环境变量
- 数值口径变化时同步更新对应的 `docs/` 文档

## 数据与模型

不要提交动作数据（`data/cmu/*/*.npz`）、机器人模型或渲染产物。
CMU 数据不可作为数据集本身再分发；机器人模型由外部仓库维护。
