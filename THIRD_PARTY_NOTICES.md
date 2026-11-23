# Third-Party Notices

本仓库（`roborigo-retarget`）的代码、机器人描述与动作数据来自多个来源。
本文件列出这些来源、许可证与版权声明，以及本仓库对它们所做的修改。

**任何引入或移除第三方代码、数据集、机器人描述的改动，都必须同步更新本文件。**
同一份清单也登记在 [`../roborigo/THIRD_PARTY_NOTICES.md`](../roborigo/THIRD_PARTY_NOTICES.md)（全工作区总表）。

---

## 1. 代码来源

### ccrpRepo/robot_retargeter —— 本仓库代码的主要迁移来源

- **来源**：<https://github.com/ccrpRepo/robot_retargeter>
- **版权**：ccrpRepo © 2026。备注：`robot_retargeter` 自身未标注版权主体，
  同组织下的 [`wbc_fsm`](https://github.com/ccrpRepo/wbc_fsm) 在 License 一节自署为
  「ccrpRepo / ZSTU Robotics © 2026」，此处按同一主体归属。
- **许可证**：**上游未声明任何许可证。** 经核对：仓库根目录没有 `LICENSE` / `NOTICE` / `COPYING` 文件，
  中英文 README 中也没有许可证章节，GitHub 的 license 字段为空。
  按著作权法默认规则，这属于「保留所有权利」，**不等于可以自由使用、修改或再分发**。
- **迁移内容**：
  - `scripts/*.py`（`smpl_replay.py`、`robot_replay.py`、`robot_retarget.py`、`multi_robot_visualize.py`、`convert_bones_to_lafan1.py`）
  - `bash/*.sh`（`retarget_from_robot.sh`、`retarget_from_smplx.sh`）
  - `config/skeleton/skeleton.yaml`、`config/robot/g1.yaml`
  - `requirements.txt`、`.gitignore`、`.gitattributes`
  - `docs/retargeting-en.md`、`docs/retargeting-zh.md`（即上游的 `README.md` / `README_zh.md`）
  - `docs/figures/*`（上游 README 使用的插图与预览 GIF）
  - `asset/skeleton/`（SMPL-X 骨架 URDF/MJCF）
- **本仓库所做的修改**（Apache-2.0 意义上的「声明修改」，此处如实列出）：
  1. 裁剪：删除除 G1 与 RoboRigo 之外的全部机器人配置（`config/robot/*.yaml`）与资产（`asset/robot/*`）。
  2. `bash/*.sh` 的 `VIS_ROBOTS` 默认值改为 `g1 roborigo`，示例注释同步更新。
  3. `scripts/multi_robot_visualize.py` 的 `--robots` 默认值由硬编码机器人列表改为 `["g1", "roborigo"]`。
  4. `scripts/robot_retarget.py`、`robot_replay.py`、`smpl_replay.py` 的 argparse 默认配置路径
     与 docstring 示例由 `h2.yaml` / `t800.yaml` / `agibot_x2.yaml` / `DR02.yaml` 改为 `roborigo.yaml`。
  5. 每个迁移文件头部新增溯源头注释。
  6. 上游 `setup.py` 改写为本仓库的 `pyproject.toml`。
  7. 新增 `config/robot/roborigo.yaml`（草稿）与 `asset/robot/roborigo/`，均非上游内容。
  8. 修正 `bash/retarget_from_robot.sh` 中「Step 1 跑 smpl_replay」的注释笔误（实际调用 `robot_replay.py`）。
  9. 修正 `scripts/smpl_replay.py::scale_keypoint_frame_displacements`：根节点首帧锚点的高度改为
     按 `displacement_scale` 缩放（原先只缩放逐帧增量、保留源侧绝对高度），水平锚点不变。
     该函数由 `robot_replay.py` 与 `smpl_replay.py` 共用。
  10. `scripts/smpl_replay.py` 新增 `load_derived_body_centers_config` 与
      `resolve_target_body_position`，使 `compute_robot_link_lengths` 支持目标侧的派生参考点
      （两个 body 的中点，与源侧既有的 `DERIVED_BODY_CENTERS` 同一概念）；配置缺省时行为不变。
  11. 新增 `tool/render_compare.py`（RoboRigo 自行编写，非上游内容）：把多个目标机器人的重定向结果
      并排离屏渲染成 MP4 / 抽帧拼图，供人工校验；上游仅有 `scripts/multi_robot_visualize.py`
      的交互式窗口版本。
  12. 新增 `tool/motion_metrics.py`（RoboRigo 自行编写，非上游内容）：逐帧 `mj_forward` 统计足底
      最低点、接触相足底高度、`ik_match_table` 各条目的位置 / 姿态残差、关节越限与 NaN。
  13. `scripts/smpl_replay.py` 新增 `load_contact_points_config` 与
      `compute_contact_point_offset_in_anchor_frame`；`append_robot_foot_keypoints` 与
      `robot_replay.py::append_target_contact_keypoints` 改为优先读取机器人配置里新增的
      可选段 `contact_points`（源接触名 -> 目标 body + 局部偏移，或 MJCF 球体 geom 的最低点），
      使目标机器人无需新增 body 也能声明足底接触点；未声明该段时行为不变。
  14. `scripts/robot_retarget.py::setup_contact_targets` 由「`contact_links` 与源接触名等长、
      逐一配对」改为**按目标 body 分组**：多个源接触名可指向同一个 body，每个 body 只建一个
      `FrameTask`，接触状态取各接触名的逻辑或；单接触名单 body 的情形与上游完全等价。
  15. `config/robot/roborigo.yaml` 新增 `contact_points` 段，并按其实际效果重标定
      `ik_match_table` 的髋 / 踝位置权重（30 -> 60）与 `joints_limit_offset_degrees` 的
      肘关节抬升（[20, 0] -> [0, 0]）。
  16. 新增 `docs/contact-points-zh.md`（RoboRigo 自行编写，非上游内容）：记录上述接触点设计与实测。
  17. `scripts/smpl_replay.py` 统一骨架分支新增 `compute_unified_forward` 与
      `resolve_unified_contact_positions`：合成 toe 由骨盆横向轴推导的身体前向生成，
      足端接触点改用世界系足底偏移，不再复用 SMPL 的局部偏移。
  18. `config/robot/roborigo.yaml` 新增 `virtual_frames`；`scripts/smpl_replay.py` 的
      `resolve_target_body_position` / `compute_robot_link_lengths` 与
      `scripts/robot_retarget.py` 支持把虚拟参考点在运行期作为 MuJoCo site 加入内存模型。
      `asset/robot/roborigo/mjcf/roborigo.xml` 因此不再私加 `forearm_tip` body，与
      `roborigo-description` 保持逐字节一致。
  19. `scripts/robot_retarget.py` 新增 `posture_cost` / `posture_cost_by_source`
      （按关节名子串分组的姿态正则，可按源类型启用）、`ik_step_size` / `ik_max_iter` /
      `ik_convergence_threshold`，以及接触感知的 `ground_clearance_contact_aware` /
      `ground_clearance_max_drop_m`。
  20. 新增 `src/roborigo_retarget/config.py`（配置结构校验）、`scripts/check_regression.py`
      （质量门禁）；`src/roborigo_retarget/pipeline.py` 增加源文件 / 配置 / 模型 SHA-256 与
      `roborigo-description` commit 记录。
  21. `scripts/smpl_replay.py` 与 `src/roborigo_retarget/pipeline.py` 增加
      `--auto-calibration / --no-auto-calibration`；`--start-frame / --end-frame / --stride`
      现在裁剪关键点与 CSV，并按 stride 折算导出帧率。
  22. `tool/motion_metrics.py` 增加关键点肘内角与 RoboRigo 可达范围对比（`arm_reach_*`）；
      `scripts/record_retarget_diagnostic.py` 增加 3/4 视角、相机高度与逐帧接触状态显示。
  23. `config/robot/roborigo.yaml` 的膝关节限位补偿改为按侧配置
      （`left_knee_joint [10, 0]` / `right_knee_joint [0, -10]`），避免右侧镜像关节在
      抬 lower bound 时仍停在伸直奇异位。
  24. `scripts/smpl_replay.py::append_robot_foot_keypoints` 增加 `world_contact_offsets`；
      统一骨架的目标侧足端关键点改用世界系足底偏移，不再用源踝四元数旋转 SMPL 局部偏移。
  25. `scripts/check_regression.py` 增加单侧足接触、关节帧间跳变、根朝向步长、根 z 二阶
      差分与 `jump_analysis.json` 事件数检查；`tests/fixtures/source_motions/` 的来源与
      许可登记补充到本文件与 fixture README。
- **⚠️ 使用限制**：在取得上游作者书面授权之前，本仓库**仅限内部使用**，不得对外发布、再分发或商用。

---

## 2. 动作数据集

### LAFAN1（Ubisoft La Forge Animation Dataset）

- **位置**：`dataset/lafan1_g1/`（41 个 CSV）
- **来源**：<https://github.com/ubisoft/ubisoft-laforge-animation-dataset>
- **许可证**：**CC BY-NC-ND 4.0**（署名 — 非商业性使用 — 禁止演绎）
- **说明**：这些 CSV 是把 LAFAN1 动作重定向到 Unitree G1 后的结果（根节点四元数 + 米，关节弧度），
  作为 `retarget_from_robot.sh` 的源机器人动作输入。
- **⚠️ 注意**：NC 禁止商业使用；**ND 禁止演绎**，而「重定向到 G1」本身已构成演绎作品，
  因此**这些 CSV 不宜对外分发**，仅限内部研究使用。

### DroidUpE1_mjlab E1 AMP 动作数据

- **来源项目**：<https://github.com/Anwei-Saw/DroidUpE1_mjlab>
- **位置**：迁移输入目录由 `tools/migrate_e1_to_roborigo.py` 的 `--source-dir` 参数指定；本仓库不复制源数据。
- **用途**：作为 E1 源机器人动作输入，使用本仓库的 RoboRigo 重定向算法转换为 `roborigo-rl-mjlab` 的 AMP 动作资产。
- **致谢**：感谢 DroidUpE1_mjlab 项目作者公开数据集、训练框架及相关实现。
- **许可证**：以来源项目及其所包含数据的实际许可证和使用条款为准。使用、修改或再分发前应核对来源项目当前条款；本仓库不对来源项目的许可范围作额外解释。

### AMASS / ACCAD

- **位置**：`dataset/ACCAD/`（2 个 `.npz`：`Form_1_stageii.npz`、`C17_-_run_change_direction_stageii.npz`）
- **来源**：<https://amass.is.tue.mpg.de/>（ACCAD 子集）
- **许可证**：AMASS 自有许可，需注册并同意条款，**仅限非商业研究用途**；SMPL-X 模型文件本身未随本仓库分发
  （见上游 README「SMPL-X models (downloaded separately)」一节）
- **说明**：作为 `retarget_from_smplx.sh` 的人体动作输入。

### BONES-SEED（Bones Studio）

- **位置**：`dataset/bones_g1/`（已转换为 LAFAN1 格式）、`dataset/bones_g1_origin/`（原始 G1 格式）
- **来源**：<https://huggingface.co/datasets/bones-studio/seed>
- **许可证**：BONES-SEED License（HuggingFace 标注为 `license: other`），
  条款见 <https://bones.studio/info/seed-license>；面向学术非商用用户，或年营收低于 100 万美元的公司
- **说明**：原始格式（根节点欧拉角/厘米、关节角度制）需先用 `scripts/convert_bones_to_lafan1.py`
  转换成本项目要求的 LAFAN1 格式。

### 测试样本（tests/fixtures/source_motions）

测试样本只用于解析、重定向和诊断回归，**不对外分发**。逐文件来源与许可如下：

| 文件 | 来源 | 许可证 / 状态 |
|---|---|---|
| `LAFAN/dance1_subject2.bvh` | 复制自 `Roboparty/human-humanoid-tools` 的 `assets/motions/mimic/LAFAN/`，原始数据为 Ubisoft LAFAN1 | LAFAN1 **CC BY-NC-ND 4.0**；仅限内部非商业研究，不再分发 |
| `GLB/cranberry.glb` | 复制自 `Roboparty/human-humanoid-tools` 的 `assets/motions/mimic/GLB/` | 该仓库代码为 Apache-2.0，但**未单独声明该动作资产的许可证**；状态**未确认**，仅限内部测试，不再分发 |
| `SMPLX/Form_1_stageii.npz` | 复制自本仓库 `dataset/ACCAD/`，原始数据为 AMASS / ACCAD | AMASS 自有许可，**仅限非商业研究**；SMPL-X 模型权重未随仓库分发 |
| `robot/dance1_subject2_g1.csv` | 复制自本仓库 `dataset/lafan1_g1/`，LAFAN1 重定向到 G1 的结果 | LAFAN1 **CC BY-NC-ND 4.0**；仅限内部研究，不再分发 |

**⚠️ 处理要求**：

1. 在取得明确授权前，上述 fixture 不得随公开发行版或对外镜像分发；
2. Cranberry GLB 的动作资产许可未确认，若后续无法确认，应替换为合成样本或改为下载脚本；
3. 新增 fixture 必须在此表登记来源、许可证和是否可再分发。

---

## 3. 机器人描述资产

### Unitree G1（源机器人）

- **位置**：`asset/robot/g1_description/`（MJCF `g1_29dof_rev_1_0` + 64 个 STL）
- **来源**：Unitree 官方 G1 机器人描述资产
- **许可证**：本仓库未随附该资产的许可证文本；Unitree 官方机器人描述仓库通常以 BSD-3-Clause 提供，
  **使用前请以实际取得该资产的官方仓库条款为准**
- **用途**：作为 LAFAN1 / BONES-SEED 动作的源机器人，同时也可作为重定向的目标机器人之一。

### RoboRigo（本项目的目标机器人）

- **位置**：`asset/robot/roborigo/`
- **来源**：自有资产，来自 Zeroth 内部的 `roborigo_body_trainable_fullbody_v1` 训练化资产包
  （SolidWorks 导出 → URDF/MJCF/USD 加工，含实测 SI 摩擦与阻尼合同）
- **许可证**：自有，无第三方授权问题；`asset/robot/roborigo/asset_manifest.json` 记录了源文件 SHA256
- **与 `roborigo-description` 的关系**：机器人描述的权威值是
  [`../roborigo-description/assets/roborigo`](../roborigo-description/assets/roborigo)，本目录是自带的资产副本
- **副本说明**：本副本的 URDF、MJCF、USD 与 22 个 STL 已与
  `roborigo-description/assets/roborigo` 逐字节一致；手臂 yaw 限位同步为
  左 `-1.5708 ~ 0.7854`、右 `-0.7854 ~ 1.5708`。
  `PACKAGE_SHA256SUMS` 在当前 Linux 环境重新生成并通过校验。

---

## 4. Python 依赖

以下依赖经由 `pyproject.toml` / `requirements.txt` 引入，不在本仓库内嵌：

| 组件 | 许可证 | 版权 | 用途 |
|---|---|---|---|
| [mink](https://github.com/kevinzakka/mink) | Apache-2.0 | Copyright Kevin Zakka | 基于 MuJoCo 的逆运动学求解 |
| [MuJoCo](https://github.com/google-deepmind/mujoco) | Apache-2.0 | Copyright Google DeepMind | 物理仿真与可视化 |
| [smplx](https://github.com/vchoutas/smplx) | 见上游（模型文件另有限制） | Copyright Vassilis Choutas 等 | SMPL-X 人体模型加载 |
| [trimesh](https://github.com/mikedh/trimesh) | MIT | Copyright Michael Dawson-Haggerty | 网格处理 |
| [PyYAML](https://github.com/yaml/pyyaml) | MIT | Copyright Kirill Simonov 等 | 配置解析 |
| [SciPy](https://github.com/scipy/scipy) | BSD-3-Clause | Copyright SciPy Developers | 数值计算 |
| [PyTorch](https://github.com/pytorch/pytorch) | BSD-3-Clause | Copyright PyTorch Contributors | 张量计算 |
| [tqdm](https://github.com/tqdm/tqdm) | MIT / MPL-2.0 | Copyright tqdm developers | 进度条 |
| [pyGLFW](https://github.com/FlorianRhiem/pyGLFW) | MIT | Copyright Florian Rhiem | 键盘回调 |
| [NumPy](https://github.com/numpy/numpy) | BSD-3-Clause | Copyright NumPy Developers | 数组计算 |

重定向算法的参考实现另有 [GMR](https://github.com/Yanjieze/GMR)（MIT，Copyright 2025 Yanjieze），
未内嵌于本仓库，登记在 [`../roborigo/THIRD_PARTY_NOTICES.md`](../roborigo/THIRD_PARTY_NOTICES.md)。

---

## 5. 合规要求

1. **保留版权声明。** 任何保留下来的第三方代码文件，其版权头与许可证声明一律原文保留。
2. **保留 NOTICE 内容。** 若上游后续补充 Apache-2.0 等许可证并附带 `NOTICE`，其内容必须随附。
3. **声明修改。** 对第三方代码的修改逐条列在本文件第 1 节。
4. **如实标注来源。** 可以重写实现，既有归属声明一律保留。
5. **数据集不得越权分发。** LAFAN1（CC BY-NC-ND）、AMASS/ACCAD、BONES-SEED 均为非商业用途，
   且 LAFAN1 明确禁止演绎——对外发布前必须逐项复核。
