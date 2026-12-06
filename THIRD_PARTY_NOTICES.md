# 第三方声明

本仓库包含或依赖以下第三方组件与数据。分发前请自行核对各条款。

## 1. FRDV（重定向引擎）

- 项目：https://github.com/DARoSLab/FRDV
- 许可：MIT License
- 版权：Copyright (c) 2026 Dynamic and Autonomous Robotic Systems Lab
- 用途：本仓库的重定向流程（目标生成、SQP 逐帧 IK、动力学验证）基于 FRDV 的
  `frdv.motion.build_targets` 与 `frdv.retarget.Retargeter`。
- MIT 允许商用、修改、再分发，需保留版权声明与许可全文。

## 2. CMU Graphics Lab Motion Capture Database（动作数据）

- 项目：http://mocap.cs.cmu.edu/
- 条款要点（据 CMU 官网说明）：
  - 数据免费用于所有用途，包括研究项目与商业产品；
  - 不得转售或作为数据集本身再分发；
  - 使用需在成果中致谢 CMU Graphics Lab。
- 本仓库的 `data/cmu/` 是从 CMU 数据重定向得到的机器人关节轨迹（npz），
  不是原始 ASF/AMC/BVH。建议保持仓库私有，避免被视为数据再分发。
- 若需公开，建议只公开转换脚本与指标，数据由使用者自行从 CMU 下载后生成。

## 3. 机器人模型（外部依赖）

- 权威来源：https://github.com/ZerothRobot/roborigo-description
- 本仓库不复制模型，通过 ROBORIGO_MJCF / ROBORIGO_ASSET_ROOT / 描述包提供
- 口径：结构、限位、质量与惯量均取自所用模型（优先 `assets/URDF_v2.2`），
  加载时不做换算；URDF 会转成带自由基座的 MJCF 后使用
- 	high_roll 限位收窄到 ±0.22（训练 MJCF 已含，原因见 docs/p2-limit-fix-final-zh.md）

## 4. Python 依赖

| 包 | 许可 |
|---|---|
| numpy | BSD-3-Clause |
| scipy | BSD-3-Clause |
| mujoco | Apache-2.0 |
| omegaconf | BSD-3-Clause |
| Pillow | HPND |
| imageio / imageio-ffmpeg | BSD-2-Clause |
| frdv | MIT |

## 5. 未包含的数据（已从本仓库移除）

| 数据 | 许可 | 说明 |
|---|---|---|
| LAFAN1 | CC BY-NC-ND 4.0 | 禁止商用、禁止演绎 |
| AMASS | 自定义非商用 | 需单独申请 |
| 100STYLE | CC BY-NC 4.0 | 禁止商用 |
| ACCAD | 非商用 | |
| BONES-SEED | bones-seed-license | 商用需单独确认 |
