# roborigo-retarget

人体动作（SMPL-X / BVH / GLB）或源机器人动作 → RoboRigo 关节轨迹的重定向流水线。

代码与算法来自开源项目 **[ccrpRepo/robot_retargeter](https://github.com/ccrpRepo/robot_retargeter)**，
本仓库只删除其余机器人、保留 Unitree G1 作为源机器人，并新增 RoboRigo 作为目标机器人。
算法与行为保持不变，仅把默认配置路径改为本仓库存在的机器人；RoboRigo 的适配集中在配置与机器人描述。

---

## 流水线三阶段

```
① Replay / 关键点提取
   SMPL-X (.npz)、BVH / GLB 或源机器人 (.csv) ──▶ 骨架关键点

② 重定向
   关键点 ──▶ 逆运动学（mink + MuJoCo）──▶ RoboRigo 关节轨迹

③ 可视化
   并排播放一个或多个目标机器人，或原始动作骨架，用于人工校验
```

---

## 目录结构

```
roborigo-retarget/
├── config/
│   ├── robot/
│   │   ├── g1.yaml               # 源机器人（LAFAN1 / BONES 数据的载体）
│   │   └── roborigo.yaml         # 目标机器人：RoboRigo
│   └── skeleton/
│       ├── skeleton.yaml         # SMPL-X 骨架定义
│       └── source_bone_mappings.yaml  # BVH / GLB 骨骼别名表
├── scripts/
│   ├── smpl_replay.py            # 人体动作回放与关键点提取
│   ├── robot_replay.py           # 源机器人动作回放与关键点提取
│   ├── robot_retarget.py         # 核心重定向
│   ├── multi_robot_visualize.py  # 多机器人并排可视化
│   ├── motion_replay.py          # BVH / GLB / 统一骨架 → 关键点
│   ├── import_motion.py          # BVH / GLB → 统一骨架 NPZ
│   └── convert_bones_to_lafan1.py# BONES-SEED → LAFAN1 格式转换
├── bash/
│   ├── retarget_from_robot.sh    # 源机器人动作 → 目标机器人（一键）
│   └── retarget_from_smplx.sh    # SMPL-X 人体动作 → 目标机器人（一键）
├── src/roborigo_retarget/        # BVH / GLB 解析、统一骨架契约与接触检测
├── tool/render_video.py          # 机器人与原始骨架并排渲染为 MP4
├── asset/
│   ├── robot/
│   │   ├── g1_description/       # Unitree G1（源机器人）
│   │   └── roborigo/             # RoboRigo（目标机器人，权威值见 roborigo-description）
│   ├── skeleton/                 # SMPL-X 骨架 URDF / MJCF
│   └── smplx/                    # SMPL-X 模型（需自行下载，不入库）
├── dataset/
│   ├── lafan1_g1/                # LAFAN1 → G1 的源机器人 CSV
│   ├── bones_g1/                 # BONES-SEED → LAFAN1 格式
│   ├── bones_g1_origin/          # BONES-SEED 原始 G1 格式
│   └── ACCAD/                    # AMASS/ACCAD 的 SMPL-X 样动作
├── docs/
│   ├── retargeting-zh.md         # 上游算法文档（中文）
│   ├── retargeting-en.md         # 上游算法文档（英文）
│   ├── bvh-glb-support-design.md # BVH / GLB 源支持设计
│   └── figures/                  # 文档插图
└── output_data/                  # 输出关键点与关节轨迹（不入库）
```

机器人集合为 `g1` 与 `roborigo` 两个：`g1` 同时可作为源机器人与目标机器人，
`roborigo` 只作为目标机器人。脚本按 `config/robot/*.yaml` 自动枚举可用机器人。

---

## 安装

需要 Python >= 3.10（上游在 3.11 上开发验证）。

```bash
conda create -n roborigo-retarget python=3.11 -y
conda activate roborigo-retarget

pip install -e .
# 或
pip install -r requirements.txt
```

### SMPL-X 模型（需自行下载）

SMPL-X 模型文件受其自身许可约束，**不包含在本仓库内**。若要跑 `retarget_from_smplx.sh`：

1. 在 <https://smpl-x.is.tue.mpg.de/> 注册并下载 SMPL-X 的 `.npz` 模型；
2. 放到 `asset/smplx/` 下：`SMPLX_NEUTRAL.npz`、`SMPLX_MALE.npz`、`SMPLX_FEMALE.npz`。

---

## 使用

`bash/` 下两个脚本把三个阶段一次跑完：关键点生成 → 重定向 → 可视化。
脚本默认使用当前环境里的 `python`，可用 `PYTHON_BIN` 覆盖。

### 1）从源机器人动作重定向

```bash
./bash/retarget_from_robot.sh
```

| 变量 | 默认值 | 说明 |
|---|---|---|
| `ROBOT_MOTION_FILE` | `dataset/lafan1_g1/dance1_subject2.csv` | 源机器人动作文件 |
| `ORIGIN_ROBOT` | `g1` | 源机器人（提供骨架配置） |
| `VIS_ROBOTS` | `g1 roborigo` | 目标机器人列表（空格分隔） |
| `SOURCE_FPS` | `30` | 源动作帧率 |
| `RENDER_FPS` | `30` | 可视化渲染帧率 |
| `PYTHON_BIN` | 自动探测 | 使用的 Python 解释器 |

示例（只重定向到 RoboRigo）：

```bash
VIS_ROBOTS="roborigo" \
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
| `VIS_ROBOTS` | `g1 roborigo` | 目标机器人列表 |
| `SOURCE_FPS` | `120` | 源动作帧率 |
| `RENDER_FPS` | `30` | 可视化渲染帧率 |

### 3）分步执行

```bash
# 源机器人动作 → 关键点（源 g1，目标 roborigo）
python scripts/robot_replay.py --no-viewer \
  --motion-file dataset/lafan1_g1/dance1_subject2.csv \
  --source-robot-config config/robot/g1.yaml \
  --target-robot-config config/robot/roborigo.yaml \
  --fps 30

# 关键点 → 关节轨迹
python scripts/robot_retarget.py --config config/robot/roborigo.yaml \
  --keypoints-name dance1_subject2_from_g1

# SMPL-X 动作 → 关键点
python scripts/smpl_replay.py --no-viewer \
  --motion_file dataset/ACCAD/Form_1_stageii.npz \
  --smpl-model-path asset/smplx/SMPLX_NEUTRAL.npz \
  --robot-config config/robot/roborigo.yaml \
  --skeleton-config config/skeleton/skeleton.yaml

# 并排可视化
python scripts/multi_robot_visualize.py --motion dance1_subject2_from_g1 \
  --robots g1 roborigo --source_fps 30 --render_fps 30
```

输出位置：关键点在 `output_data/keypoints/<robot>/`，关节轨迹在
`output_data/robot_motion/`。

### 4）BVH / GLB 动作源

`scripts/motion_replay.py` 直接把 BVH、GLB/glTF 或已转换的统一骨架 NPZ 变成关键点，
再交给 `robot_retarget.py`。骨骼名通过 `config/skeleton/source_bone_mappings.yaml`
映射到 SMPL 语义节点；缺失的 toe / hand 由相邻骨骼合成。

```bash
# BVH → 关键点（100STYLE 样例）
python scripts/motion_replay.py \
  --motion-file /path/to/Angry_FW.bvh \
  --robot-config config/robot/roborigo.yaml

# GLB → 关键点（默认对 GLB 开启姿态参考帧校准）
python scripts/motion_replay.py \
  --motion-file /path/to/motion.glb \
  --robot-config config/robot/roborigo.yaml

# 关键点 → 关节轨迹
python scripts/robot_retarget.py --config config/robot/roborigo.yaml \
  --keypoints-name Angry_FW

# 只做格式转换，便于复用或单独渲染
python scripts/import_motion.py --motion-file /path/to/Angry_FW.bvh \
  --output output_data/unified/Angry_FW.npz
```

| 参数 | 说明 |
|---|---|
| `--source-type` | `auto` / `bvh` / `gltf` / `unified` |
| `--fps` | 目标帧率；0 表示保持源帧率（GLB 缺省 30） |
| `--unit` | BVH 长度单位，默认按非根 OFFSET 自动识别 |
| `--up-axis` | 源坐标上轴，默认 `auto`（BVH / glTF 为 Y-up，导入时转为 Z-up） |
| `--orientation-calibration` | `auto` / `on` / `off`；auto 仅对 GLB 开启 |
| `--start-frame` / `--end-frame` / `--stride` | 帧区间裁剪与抽帧（帧率按 stride 折算） |

### 5）视频渲染

`tool/render_video.py` 支持机器人 CSV 与原始骨架（BVH / GLB / NPZ）混合并排渲染：

```bash
# 原始骨架 vs 重定向机器人
python tool/render_video.py --out output_data/preview/demo.mp4 \
  --view skeleton=/path/to/Angry_FW.bvh \
  --view robot:roborigo=output_data/robot_motion/Angry_FW_roborigo.csv \
  --label "100STYLE Angry_FW (source)" --label "RoboRigo (retarget)" \
  --distance 3.0 --distance 2.0 --fps 60 --stride 2

# 只渲染机器人
python tool/render_video.py --out output_data/preview/robot.mp4 \
  --view robot:roborigo=output_data/robot_motion/dance1_subject2_from_g1_roborigo.csv \
  --start 0 --end 900
```

参数：`--view` 可重复（`robot:<config>=<csv>` 或 `skeleton:<bvh|glb|npz>`）、
`--label`、`--distance` 与 `--view` 一一对应；`--start/--end/--stride` 对所有视图同步裁剪；
`--fps` 为源帧率，写入视频的帧率为 `fps / stride`。

### 6）BONES-SEED 数据转换

`dataset/bones_g1_origin/` 的原始格式（根节点欧拉角/厘米、关节角度制）与流水线要求的
LAFAN1 格式（根节点四元数/米、关节弧度）不同，需先转换：

```bash
python scripts/convert_bones_to_lafan1.py
python scripts/convert_bones_to_lafan1.py --input-csv dataset/bones_g1_origin/body_check_001__A548_M_from_g1.csv
```

---

## RoboRigo 适配说明

`config/robot/roborigo.yaml` 只使用上游存在的配置字段；`scripts/` 未为目标机器人修改算法。

### 机器人描述

- `asset/robot/roborigo/mjcf/roborigo.xml`、`meshes/`、`urdf/` 是
  [`../roborigo-description/assets/roborigo`](../roborigo-description/assets/roborigo) 的副本。
- 上游 G1 模型自带 `left_foot_end_link`、`left_toe_link`、`neck_sphere` 等辅助 body，
  RoboRigo 描述没有对应节点。为使上游的 `robot_links` / `contact_links` 直接可用，
  `mjcf/roborigo_retarget.xml` 在上述副本基础上追加了 8 个无关节辅助 body
  （固定体 + 不可见球体 geom，与 G1 约定一致），清单见
  [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) 第 2 节。
- 配置中的 `robot_xml_path` 指向 `roborigo_retarget.xml`；其余字段均按 RoboRigo 的
  关节名与 body 名改写。

### 与 G1 的差异

| 项 | 处理 |
|---|---|
| 无腕关节、无手掌 | `left_hand_link` / `right_hand_link` 表示前臂远端；`ik_match_table` 的前臂项跟踪该点位置，旋转权重为 0 |
| 无颈 / 头自由度 | `neck_sphere` / `head_sphere` 为躯干上的固定参考点；`head` 的位置与旋转权重均为 0，即不约束头部 |
| 左右膝镜像限位 | `joints_limit_offset_degrees` 左膝 `[10, 0]`、右膝 `[0, -10]`，避免 IK 停在伸直奇异位 |
| 手臂零位轴与 G1 不同 | `key_frame_config` 的前臂 `offset_deg_xyz` 补 `-90°`；手臂旋转任务代价为 0，只跟踪位置 |
| 足底接触 | `contact_links` 使用 4 个足端辅助 body + 2 个手部辅助 body，与源侧 6 个接触名一一对应 |

### 实测（本机默认配置）

统计口径：IK 残差取 `ik_match_table` 中位置 / 旋转权重非零的条目相对关键点目标的逐帧误差均值；
足底高度取足端可视网格最低点，只统计 `contact_states` 判为接触的帧。

| 路线 | 帧数 | IK 位置残差 | IK 姿态残差 | 接触相足底均值（左 / 右） | 接触相足底最低（左 / 右） |
|---|---|---|---|---|---|
| 源机器人 `dance1_subject2.csv` → RoboRigo | 3945 | 1.57 cm | 10.0° | +0.59 / +0.47 cm | −8.28 / −5.20 cm |
| SMPL-X `Form_1_stageii.npz` → RoboRigo | 2222 | 1.34 cm | 14.0° | +0.22 / +0.51 cm | −2.82 / −1.81 cm |
| 100STYLE `Angry_FW.bvh` → RoboRigo | 4942 | 1.09 cm | 8.1° | — | — |
| 100STYLE `Chicken_FW.bvh` → RoboRigo | 8480 | 1.26 cm | 8.0° | — | — |
| 100STYLE `Elated_FW.bvh` → RoboRigo | 5223 | 0.94 cm | 7.7° | — | — |
| GLB `cranberry` → RoboRigo | 1613 | 1.81 cm | 39.9° | — | — |

两条路线均无 NaN、无关节越限。上述数值由一次完整运行统计，重跑可能因求解器版本略有差异。

BVH / GLB 路线按 `--fps` 或源帧率重定向（100STYLE 与 Cranberry GLB 均为 60 / 30 fps 原生帧率）。
GLB 骨骼的局部轴约定与 SMPL 差异较大，姿态参考帧校准后姿态残差仍约 40°，位置残差不受影响；
BVH 路线默认不做该校准（骨骼轴向已与机器人一致，校准反而会引入附加偏移）。

**已知限制**：上游算法不含足底落地后处理，足部俯仰时网格角点仍可能低于地面。
源机器人路线接触相单帧最低约 −8 cm，需要在后处理或训练侧另行处理；SMPL-X 路线约 −3 cm。

---

## 依赖

| 依赖 | 用途 |
|---|---|
| [`roborigo-description`](../roborigo-description) | 关节定义、URDF/MJCF、限位（**权威值来源**） |
| MuJoCo + mink | 模型加载、正运动学与 IK 求解 |
| smplx + PyTorch | SMPL-X 动作解码 |
| SciPy / trimesh / PyYAML / tqdm / glfw | 数值、网格、配置、进度与窗口 |

完整清单与版本下限见 `requirements.txt` 与 `pyproject.toml`。

---

## 相关仓库

| 仓库 | 关系 |
|---|---|
| [`roborigo-description`](../roborigo-description) | RoboRigo 机器人描述的权威来源 |
| `roborigo-rl-mjlab`、`roborigo-rl-isaaclab` | 使用本仓库输出的关节轨迹训练策略 |
| `roborigo-deploy` | 策略部署 |

---

## 来源与许可

代码迁移自 `ccrpRepo/robot_retargeter`（Copyright © 2026 ccrpRepo / ZSTU Robotics），
上游未声明 `LICENSE` 文件，使用范围以上游作者的约定为准。机器人描述、动作数据集与
Python 依赖的来源、版权与许可证见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。
上游算法文档保留在 [`docs/retargeting-zh.md`](docs/retargeting-zh.md)（中文）与
[`docs/retargeting-en.md`](docs/retargeting-en.md)（英文）。BVH / GLB 支持的设计见
[`docs/bvh-glb-support-design.md`](docs/bvh-glb-support-design.md)。

100STYLE 数据不在本仓库内，来源于 Ian Mason 等人的
[100STYLE Dataset](https://www.ianxmason.com/100style/)（CC BY 4.0），
本仓库只使用本地副本做验证与录屏，不分发数据本身。
