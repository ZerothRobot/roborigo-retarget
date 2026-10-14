# origo-retarget

**人体动作 → Origo 机器人动作的重定向流水线。**

把公开的人体动作数据集（SMPL-X / LAFAN1 / BONES-SEED）转换成 Origo 可以执行的
关节轨迹，供强化学习训练作为参考动作使用。

---

## 来源与致谢

本仓库的代码迁移自开源项目 **[ccrpRepo/robot_retargeter](https://github.com/ccrpRepo/robot_retargeter)**
（Copyright © 2026 ccrpRepo / ZSTU Robotics）。原项目提供了一套完整可用的
「SMPL-X / 源机器人动作 → 目标人形机器人」重定向流水线与实现文档，
本仓库在其基础上裁剪机器人集合、改写默认值，并接入了 Origo。**感谢原作者的实现与文档。**

> **⚠️ 授权状态**：上游仓库**未声明任何许可证**（无 `LICENSE` 文件，README 中亦无许可证章节），
> 按默认规则属于「保留所有权利」。本仓库目前为 **private**，仅限内部使用；
> 如需对外发布、再分发或商用，**必须先取得上游作者的书面授权**。
> 完整的来源、修改清单与数据集许可，见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

上游的算法文档（逐链缩放、膝盖弯曲、接触检测、自适应高度、足端防滑等机制）已完整保留在
[`docs/retargeting-zh.md`](docs/retargeting-zh.md)（中文）与
[`docs/retargeting-en.md`](docs/retargeting-en.md)（英文），插图在 `docs/figures/`。

---

## 职责

| 做什么 | 边界（归属仓库） |
|---|---|
| 从人体动作源提取骨架关键点 | 强化学习训练 → `origo-rl-*` |
| 通过逆运动学映射到 Origo 关节空间 | 机器人模型定义 → `origo-description` |
| 处理脚部接触、缩放、关节限位补偿 | 策略部署 → `origo-deploy` |
| 输出标准化的关节轨迹数据集 | 动作数据保持单一副本 |

---

## 流水线三阶段

```
① Replay / 关键点提取
   SMPL-X (.npz) 或源机器人 (.csv) ──▶ 骨架关键点

② 重定向
   关键点 ──▶ 逆运动学（mink + MuJoCo）──▶ Origo 关节轨迹

③ 可视化
   并排播放一个或多个目标机器人，用于人工校验
```

---

## 目录结构

```
origo-retarget/
├── README.md
├── THIRD_PARTY_NOTICES.md        # 来源、许可与归属声明
├── pyproject.toml
├── requirements.txt
├── config/
│   ├── robot/
│   │   ├── g1.yaml               # 源机器人（LAFAN1 / BONES 数据的载体）
│   │   └── origo.yaml            # 目标机器人：Origo（草稿，待验证）
│   └── skeleton/skeleton.yaml    # SMPL-X 骨架定义
├── scripts/
│   ├── smpl_replay.py            # 人体动作回放与关键点提取
│   ├── robot_replay.py           # 源机器人动作回放与关键点提取
│   ├── robot_retarget.py         # 核心重定向
│   ├── multi_robot_visualize.py  # 多机器人并排可视化
│   └── convert_bones_to_lafan1.py# BONES-SEED → LAFAN1 格式转换
├── bash/
│   ├── retarget_from_robot.sh    # 源机器人动作 → 目标机器人（一键）
│   └── retarget_from_smplx.sh    # SMPL-X 人体动作 → 目标机器人（一键）
├── asset/
│   ├── robot/
│   │   ├── g1_description/       # Unitree G1（源机器人）
│   │   └── origo/                # Origo（目标机器人，本地副本，权威值见 origo-description）
│   └── skeleton/                 # SMPL-X 骨架 URDF / MJCF
├── dataset/
│   ├── lafan1_g1/                # LAFAN1 → G1 的重定向动作（源机器人 CSV）
│   ├── bones_g1/                 # BONES-SEED → LAFAN1 格式
│   ├── bones_g1_origin/          # BONES-SEED 原始 G1 格式
│   └── ACCAD/                    # AMASS/ACCAD 的 SMPL-X 样动作
└── output_data/                  # 输出关键点与关节轨迹（不入库）
```

**机器人集合只有 `g1` 与 `origo` 两个。** 上游支持的其余 20 余款机器人（h1/h2/t800/pm01/agibot_x2 等）
已在本仓库中移除；需要时从上游取回对应的 `config/robot/<name>.yaml` 与 `asset/robot/<name>/` 即可，
脚本按 `config/robot/*.yaml` 自动枚举可用机器人。

---

## 安装

需要 Python >= 3.10（上游在 3.11 上开发验证）。建议使用 conda / venv 虚拟环境。

```bash
conda create -n origo-retarget python=3.11 -y
conda activate origo-retarget

pip install -e .
# 或
pip install -r requirements.txt
```

### SMPL-X 模型（需自行下载）

SMPL-X 模型文件受其自身许可约束，**不包含在本仓库内**。若要跑 `retarget_from_smplx.sh`：

1. 在 <https://smpl-x.is.tue.mpg.de/> 注册并下载 SMPL-X 的 `.npz` 模型；
2. 放到 `asset/smplx/` 下：`SMPLX_NEUTRAL.npz`、`SMPLX_MALE.npz`、`SMPLX_FEMALE.npz`。

### 动作数据

仓库内已带少量样动作（`dataset/ACCAD/`、`dataset/lafan1_g1/`、`dataset/bones_g1*`）供快速跑通。
扩展数据请从各自官网/数据集页面获取，许可与获取方式见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 第 2 节。

---

## 使用

`bash/` 下两个脚本会把三阶段一次跑完：关键点生成 → 重定向 → 可视化。
脚本默认使用当前环境里的 `python`，可用 `PYTHON_BIN` 覆盖。

### 1）从源机器人动作重定向

```bash
./bash/retarget_from_robot.sh
```

| 变量 | 默认值 | 说明 |
|---|---|---|
| `ROBOT_MOTION_FILE` | `dataset/lafan1_g1/dance1_subject2.csv` | 源机器人动作文件 |
| `ORIGIN_ROBOT` | `g1` | 源机器人（提供骨架配置） |
| `VIS_ROBOTS` | `g1 origo` | 目标机器人列表（空格分隔） |
| `SOURCE_FPS` | `30` | 源动作帧率 |
| `RENDER_FPS` | `30` | 可视化渲染帧率 |
| `PYTHON_BIN` | 自动探测 | 使用的 Python 解释器 |

示例（只重定向到 Origo）：

```bash
VIS_ROBOTS="origo" \
ROBOT_MOTION_FILE="dataset/lafan1_g1/dance1_subject1.csv" \
./bash/retarget_from_robot.sh
```

### 2）从 SMPL-X 人体动作重定向

```bash
./bash/retarget_from_smplx.sh
```

| 变量 | 默认值 | 说明 |
|---|---|---|
| `SMPL_MOTION_FILE` | `dataset/ACCAD/Form_1_stageii.npz` | 输入 SMPL-X 动作文件 |
| `VIS_ROBOTS` | `g1 origo` | 目标机器人列表 |
| `SOURCE_FPS` | `120` | 源动作帧率 |
| `RENDER_FPS` | `30` | 可视化渲染帧率 |

### 3）BONES-SEED 数据转换

`dataset/bones_g1_origin/` 的原始格式（根节点欧拉角/厘米、关节角度制）与流水线要求的
LAFAN1 格式（根节点四元数/米、关节弧度）不同，需先转换：

```bash
python scripts/convert_bones_to_lafan1.py            # 批量转换 dataset/bones_g1_origin → dataset/bones_g1
python scripts/convert_bones_to_lafan1.py --input-csv dataset/bones_g1_origin/body_check_001__A548_M.csv
```

运行结束后，重定向好的机器人动作落在 `output_data/robot_motion/` 下。

---

## 依赖

| 依赖 | 用途 |
|---|---|
| [`origo-description`](../origo-description) | 关节定义、URDF/MJCF、限位（**权威值来源**） |
| [mink](https://github.com/kevinzakka/mink) | 基于 MuJoCo 的逆运动学求解 |
| [GMR](https://github.com/Yanjieze/GMR) | 重定向算法参考实现（MIT） |

**Origo 的关节顺序与限位以 `origo-description` 为准。**

---

## 现状与计划

- [x] 迁移上游流水线（代码 / 配置 / 文档 / 插图）并裁剪到 `g1` + `origo`
- [x] 补上来源与归属声明（`THIRD_PARTY_NOTICES.md`、脚本溯源头）
- [x] `config/robot/origo.yaml` 草稿已端到端跑通：以 `dataset/bones_g1/` 的前 200 帧做冒烟测试，
      `robot_replay`（g1 → origo）+ `robot_retarget` 两阶段均成功，输出形状 `(201, 28)`、
      无 NaN、全程无关节越限。**注意：结构跑通 ≠ 姿态正确**
- [ ] **校验 Origo 重定向的动作质量**：最需要复核的是 `key_frame_config` 的 `axis_map_cols`
      （目前逐字沿用 g1，而 Origo 的 body 坐标系由 SolidWorks 导出时确定），
      其次是 `ik_match_table` 的权重比例与 `contact_*` 阈值
- [ ] **恢复足端防滑（接触锁定）**：Origo 只有 2 个踝部 body，而 `setup_contact_targets`
      要求与源侧 6 个接触点一一对应，因此运行时自动跳过（会打印 `[contact target] skip`）；
      需要给 Origo 的 MJCF 补 toe/heel site，或改上游实现按语义配对
- [ ] SMPL-X 路线尚未验证（需先自行下载 `asset/smplx/` 模型才能执行 `retarget_from_smplx.sh`）
- [ ] **对照 Origo 手臂 yaw 限位**：`asset/robot/origo/` 副本仍是旧的对称 `±0.7854`，
      权威值为左 `-1.5708 ~ 0.7854` / 右 `-0.7854 ~ 1.5708`；
      是否回改本地副本由本仓库决定
- [ ] 标注本地资产副本所依据的 `origo-description` 版本
- [ ] 统一重定向配置格式，避免多套格式并存
- [ ] 动作数据版本化（与训练仓库共享同一份）

---

## 相关仓库

- [`origo-description`](../origo-description) — 机器人描述（**上游依赖**）
- [`origo-rl-mjlab`](../origo-rl-mjlab) — 消费本仓库的输出作为参考动作
- [`origo-rl-isaaclab`](../origo-rl-isaaclab) — 同上

---

## 许可证与第三方

本仓库中**由 Origo 自行编写**的部分按 Apache License 2.0 使用；
**迁移自 `ccrpRepo/robot_retargeter` 的部分上游未声明许可证**，不能一并按 Apache-2.0 再分发。

内嵌的第三方组件、动作数据集与机器人描述资产的来源、许可与版权声明，
以及本仓库对其所做的全部修改，见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)，
并已登记在全工作区总表 [`../origo/THIRD_PARTY_NOTICES.md`](../origo/THIRD_PARTY_NOTICES.md)。
