# Third-Party Notices

本仓库的代码、机器人描述与动作数据来自多个来源。本文件列出这些来源、版权归属，
以及本仓库在上游基础上所做的修改。

---

## 1. 代码来源

### ccrpRepo/robot_retargeter

- **来源**：<https://github.com/ccrpRepo/robot_retargeter>
- **版权**：ccrpRepo / ZSTU Robotics © 2026。
- **许可证**：上游仓库未声明 `LICENSE` / `NOTICE` 文件。使用、修改与再分发的范围
  以上游作者与实际使用方之间的约定为准，本仓库不另行主张或转授任何权利。
- **迁移内容**：
  - `scripts/`（`smpl_replay.py`、`robot_replay.py`、`robot_retarget.py`、
    `multi_robot_visualize.py`、`convert_bones_to_lafan1.py`）
  - `bash/`（`retarget_from_robot.sh`、`retarget_from_smplx.sh`）
  - `config/skeleton/skeleton.yaml`、`config/robot/g1.yaml`
  - `docs/retargeting-en.md`、`docs/retargeting-zh.md`（上游 `README.md` / `README_zh.md`）
    与 `docs/figures/` 中的插图
  - `asset/robot/g1_description/`（Unitree G1 描述，见第 2 节）
  - `requirements.txt`、`.gitignore`、`.gitattributes`

- **本仓库所做的修改**：
  1. 删除上游除 G1 以外的全部机器人配置（`config/robot/*.yaml`）与资产。
  2. `scripts/robot_retarget.py`、`robot_replay.py`、`smpl_replay.py` 的默认配置路径
     与 docstring 示例由 `h2.yaml` / `t800.yaml` / `DR02.yaml` / `agibot_x2.yaml`
     改为 `roborigo.yaml`。
  3. `scripts/multi_robot_visualize.py` 的 `--robots` 默认值改为 `["g1", "roborigo"]`。
  4. `bash/*.sh` 的 `VIS_ROBOTS` 默认值改为 `g1 roborigo`。
  5. 上游 `setup.py` 改为本仓库的 `pyproject.toml`。
  6. 新增 `config/robot/roborigo.yaml`、`asset/robot/roborigo/` 与
     `asset/robot/roborigo/mjcf/roborigo_retarget.xml`（由 RoboRigo 描述派生的重定向模型，
     见第 2 节），均非上游内容。
  7. 重写 `README.md`；上游 README 保留为 `docs/retargeting-en.md` / `docs/retargeting-zh.md`。
  8. `scripts/smpl_replay.py` 增加 BVH 源适配接缝：`build_replay_buffers` 先调用
     本仓库 provider，命中时返回 24 个重定向节点；`main` 用 provider 的接触位置/状态覆盖
     上游接触序列。
  9. 新增 `config/skeleton/source_bone_mappings.yaml`、`src/roborigo_retarget/` 包与
     `tool/render_video.py`，均非上游内容。

  除以上配置默认值、文档、新增 RoboRigo 资产与第 8 条的源适配接缝外，`scripts/` 与
  `bash/` 的算法与行为与上游一致。

---

## 2. 机器人描述资产

### Unitree G1（源机器人）

- **位置**：`asset/robot/g1_description/`
- **来源**：Unitree 官方 G1 机器人描述资产
- **许可证**：本仓库未随附许可证文本；使用前请以取得该资产的官方仓库条款为准。

### RoboRigo（目标机器人）

- **位置**：`asset/robot/roborigo/`
- **来源**：自有资产，权威值为 [`../roborigo-description/assets/roborigo`](../roborigo-description/assets/roborigo)。
  `mjcf/roborigo.xml`、`meshes/`、`urdf/` 为该目录内容的副本。
- **许可证**：自有资产。
- **派生模型**：`mjcf/roborigo_retarget.xml` 以 `mjcf/roborigo.xml` 为基础，追加以下
  无关节辅助 body（与上游 G1 模型的约定一致，均为固定体 + 不可见球体 geom）：

  | 辅助 body | 父 body | 位置（m） | 用途 |
  |---|---|---|---|
  | `left_foot_end_link` | `left_ankle_roll_link` | `-0.06770 0 -0.04287` | 左足跟接触点 |
  | `left_toe_link` | `left_ankle_roll_link` | `0.08230 0 -0.04287` | 左足尖接触点 |
  | `right_foot_end_link` | `right_ankle_roll_link` | `-0.06770 0 -0.04287` | 右足跟接触点 |
  | `right_toe_link` | `right_ankle_roll_link` | `0.08230 0 -0.04287` | 右足尖接触点 |
  | `neck_sphere` | `torso_link` | `0.007587 -0.000024 0.147067` | 肩带中心参考点 |
  | `head_sphere` | `neck_sphere` | `0 0 0.11` | 头部参考点 |
  | `left_hand_link` | `left_elbow_pitch_link` | `0 0 -0.167168` | 左前臂远端 |
  | `right_hand_link` | `right_elbow_pitch_link` | `0 0 -0.167168` | 右前臂远端 |

  基础模型更新后，需按上表重新生成本文件。

---

## 3. 动作数据集

### 100STYLE（外部验证数据，不入库）

- **来源**：<https://www.ianxmason.com/100style/>（Mason, Starke, Komura，
  *Real-Time Style Modelling of Human Locomotion via Feature-Wise Transformations
  and Local Motion Phases*，2022）
- **位置**：本地 `/home/zero/Documents/100STYLE`（不在本仓库内）
- **许可证**：CC BY 4.0
- **用途**：验证 `scripts/smpl_replay.py` 的 BVH 路线并录制对比视频；
  视频与中间产物位于 `output_data/`（不入库），本仓库不分发数据本身。

| 位置 | 来源 | 许可证 |
|---|---|---|
| `dataset/lafan1_g1/` | Ubisoft LAFAN1 重定向到 G1 的 CSV，<https://github.com/ubisoft/ubisoft-laforge-animation-dataset> | LAFAN1 CC BY-NC-ND 4.0 |
| `dataset/bones_g1/`、`dataset/bones_g1_origin/` | BONES-SEED，<https://huggingface.co/datasets/bones-studio/seed> | BONES-SEED License（见 <https://bones.studio/info/seed-license>） |
| `dataset/ACCAD/` | AMASS / ACCAD，<https://amass.is.tue.mpg.de/> | AMASS 自有许可，仅限非商业研究；SMPL-X 模型文件不随仓库分发 |

分发或商用前应逐项核对上述数据集条款。

---

## 4. Python 依赖

以下依赖经由 `pyproject.toml` / `requirements.txt` 引入，不在本仓库内嵌：

| 组件 | 许可证 | 用途 |
|---|---|---|
| [mink](https://github.com/kevinzakka/mink) | Apache-2.0 | 基于 MuJoCo 的逆运动学求解 |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Apache-2.0 | 物理仿真与可视化 |
| [smplx](https://github.com/vchoutas/smplx) | 见上游（模型文件另有限制） | SMPL-X 人体模型加载 |
| [trimesh](https://github.com/mikedh/trimesh) | MIT | 网格处理 |
| [PyYAML](https://github.com/yaml/pyyaml) | MIT | 配置解析 |
| [SciPy](https://github.com/scipy/scipy) | BSD-3-Clause | 数值计算 |
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause | 张量计算 |
| [tqdm](https://github.com/tqdm/tqdm) | MIT / MPL-2.0 | 进度条 |
| [pyGLFW](https://github.com/FlorianRhiem/pyGLFW) | MIT | 键盘回调 |
| [NumPy](https://github.com/numpy/numpy) | BSD-3-Clause | 数组计算 |
