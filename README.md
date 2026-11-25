# roborigo-retarget

**人体动作 → RoboRigo 机器人动作的重定向流水线。**

把公开的人体动作数据集（SMPL-X / LAFAN1 / BONES-SEED）转换成 RoboRigo 可以执行的
关节轨迹，供强化学习训练作为参考动作使用。

---

## 来源与致谢

本仓库的代码迁移自开源项目 **[ccrpRepo/robot_retargeter](https://github.com/ccrpRepo/robot_retargeter)**
（Copyright © 2026 ccrpRepo / ZSTU Robotics）。原项目提供了一套完整可用的
「SMPL-X / 源机器人动作 → 目标人形机器人」重定向流水线与实现文档，
本仓库在其基础上裁剪机器人集合、改写默认值，并接入了 RoboRigo。**感谢原作者的实现与文档。**

> **⚠️ 授权状态**：上游仓库**未声明任何许可证**（无 `LICENSE` 文件，README 中亦无许可证章节），
> 按默认规则属于「保留所有权利」。本仓库目前为 **private**，仅限内部使用；
> 如需对外发布、再分发或商用，**必须先取得上游作者的书面授权**。
> 完整的来源、修改清单与数据集许可，见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

E1 AMP 动作数据来源于 **[Anwei-Saw/DroidUpE1_mjlab](https://github.com/Anwei-Saw/DroidUpE1_mjlab)**。本仓库使用其中的 E1 动作数据作为源机器人动作，经过 RoboRigo 重定向算法转换后，供 `roborigo-rl-mjlab` 的 AMP 训练使用。感谢 DroidUpE1_mjlab 项目作者提供数据集、训练框架与公开实现。数据集迁移流程见 [`docs/e1-roborigo-migration.md`](docs/e1-roborigo-migration.md)，数据来源与使用限制见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)。

上游的算法文档（逐链缩放、膝盖弯曲、接触检测、自适应高度、足端防滑等机制）已完整保留在
[`docs/retargeting-zh.md`](docs/retargeting-zh.md)（中文）与
[`docs/retargeting-en.md`](docs/retargeting-en.md)（英文），插图在 `docs/figures/`。

---

## 职责

| 做什么 | 边界（归属仓库） |
|---|---|
| 从人体动作源提取骨架关键点 | 强化学习训练 → `roborigo-rl-*` |
| 通过逆运动学映射到 RoboRigo 关节空间 | 机器人模型定义 → `roborigo-description` |
| 处理脚部接触、缩放、关节限位补偿 | 策略部署 → `roborigo-deploy` |
| 输出标准化的关节轨迹数据集 | 动作数据保持单一副本 |

---

## 流水线三阶段

```
① Replay / 关键点提取
   SMPL-X (.npz) 或源机器人 (.csv) ──▶ 骨架关键点

② 重定向
   关键点 ──▶ 逆运动学（mink + MuJoCo）──▶ RoboRigo 关节轨迹

③ 可视化
   并排播放一个或多个目标机器人，用于人工校验
```

---

## 目录结构

```
roborigo-retarget/
├── README.md
├── THIRD_PARTY_NOTICES.md        # 来源、许可与归属声明
├── pyproject.toml
├── requirements.txt
├── config/
│   ├── robot/
│   │   ├── g1.yaml               # 源机器人（LAFAN1 / BONES 数据的载体）
│   │   └── roborigo.yaml            # 目标机器人：RoboRigo（草稿，待验证）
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
├── tools/
│   ├── migrate_e1_to_roborigo.py   # E1 AMP → RoboRigo AMP 批量迁移
│   └── export_amp_motion.py     # RoboRigo CSV → AMP npz（可按 fall→getup 切段）
├── tool/
│   ├── render_compare.py         # 多个目标机器人并排渲染成 MP4 / 抽帧拼图（人工校验）
│   └── motion_metrics.py         # 足底高度 / IK 残差 / 限位统计（定量校验）
├── docs/
│   ├── retargeting-zh.md         # 上游算法文档（中文）
│   ├── retargeting-en.md         # 上游算法文档（英文）
│   ├── contact-points-zh.md      # 目标侧接触点（contact_points）设计与实测
│   └── e1-roborigo-migration.md    # E1 AMP 动作迁移至 RoboRigo 的流程
├── asset/
│   ├── robot/
│   │   ├── g1_description/       # Unitree G1（源机器人）
│   │   └── roborigo/                # RoboRigo（目标机器人，本地副本，权威值见 roborigo-description）
│   ├── skeleton/                 # SMPL-X 骨架 URDF / MJCF
│   └── smplx/                    # SMPL-X 模型（需自行下载，不入库）
├── dataset/
│   ├── lafan1_g1/                # LAFAN1 → G1 的重定向动作（源机器人 CSV）
│   ├── bones_g1/                 # BONES-SEED → LAFAN1 格式
│   ├── bones_g1_origin/          # BONES-SEED 原始 G1 格式
│   └── ACCAD/                    # AMASS/ACCAD 的 SMPL-X 样动作
└── output_data/                  # 输出关键点与关节轨迹（不入库）
```

**机器人集合只有 `g1` 与 `roborigo` 两个。** 上游支持的其余 20 余款机器人（h1/h2/t800/pm01/agibot_x2 等）
已在本仓库中移除；需要时从上游取回对应的 `config/robot/<name>.yaml` 与 `asset/robot/<name>/` 即可，
脚本按 `config/robot/*.yaml` 自动枚举可用机器人。

---

## 安装

需要 Python >= 3.10（上游在 3.11 上开发验证）。建议使用 conda / venv 虚拟环境。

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

### 3）BONES-SEED 数据转换

`dataset/bones_g1_origin/` 的原始格式（根节点欧拉角/厘米、关节角度制）与流水线要求的
LAFAN1 格式（根节点四元数/米、关节弧度）不同，需先转换：

```bash
python scripts/convert_bones_to_lafan1.py            # 批量转换 dataset/bones_g1_origin → dataset/bones_g1
python scripts/convert_bones_to_lafan1.py --input-csv dataset/bones_g1_origin/body_check_001__A548_M.csv
```

运行结束后，重定向好的机器人动作落在 `output_data/robot_motion/` 下。

### 3b）AMP 训练数据导出

`tools/migrate_e1_to_roborigo.py` 把 E1 AMP npz 批量重定向并导出为 RoboRigo AMP npz。
`--use-source-fps` 按每个 E1 文件自带的 fps 重定向与标注；`--work-suffix` 避免覆盖
`output_data/robot_motion/` 下已有的 CSV：

```bash
python tools/migrate_e1_to_roborigo.py \
  --source-dir /path/to/DroidUpE1_mjlab/dataset/e1_21dof/amp \
  --e1-xml /path/to/DroidUpE1_mjlab/src/assets/e1_21dof/mjcf/E1_21dof.xml \
  --output-dir ../roborigo-rl-mjlab/src/roborigo_rl_mjlab/assets/motions/roborigo/amp_omni_20261023 \
  --use-source-fps --work-suffix _v2
```

`tools/export_amp_motion.py` 把单个 RoboRigo 重定向 CSV 导出为 AMP npz；`--segment-getup`
按根高把一段长序列切成 fall→getup 片段：

```bash
python tools/export_amp_motion.py \
  --csv output_data/robot_motion/amp_fallAndGetUp1_subject1_from_g1_optimized_roborigo.csv \
  --output-dir ../roborigo-rl-mjlab/src/roborigo_rl_mjlab/assets/motions/roborigo/amp_recovery_roborigo_20261023 \
  --fps 50 --prefix fallAndGetUp_roborigo --segment-getup
```

### 3c）PartyMimic G1 → RoboRigo 数据集重定向

`tools/migrate_g1_to_roborigo.py` 复用本仓库的 G1 关键点回放与 Mink IK，将 PartyMimic G1 NPZ 转为 RoboRigo NPZ。G1 与 RoboRigo 的主动关节拓扑和名称不同；目标模型、关节限位、足底接触点和虚拟前臂端点使用 RoboRigo 资产。转换器支持 `body_pos_w` / `body_quat_w` / `joint_pos` 格式，以及 Extreme 原始 `qpos` 格式：

```bash
python tools/migrate_g1_to_roborigo.py \
  --source-dir ../roborigo-PartyMimic/data/motions/g1_mix \
  --output-dir ../roborigo-PartyMimic/data/motions/roborigo_mix_retarget \
  --workers 8 --resume

python tools/migrate_g1_to_roborigo.py \
  --source-dir ../roborigo-PartyMimic/data/testsets/extreme_g1/motions \
  --output-dir ../roborigo-PartyMimic/data/testsets/extreme_roborigo_retarget/motions \
  --source-fps 50 --workers 4 --resume
```

输出 NPZ 包含 `fps`、根部 `body_pos_w` / `body_quat_w`、21 维 `joint_pos`、`joint_names` 和 `qpos`；转换器逐条检查有限值与 URDF 关节限位，并生成来源 manifest。批量生成前应检查全身接触、帧间姿态连续性和回放效果。

RoboRigo 当前的 CAD 网格碰撞几何不适合直接构造自碰撞 QP 约束，低根高动作也会使硬地面 QP 不可行。因此 RoboRigo 配置关闭 QP 碰撞约束，使用接触感知足底高度校正；自碰撞规避尚未纳入本管线。代表动作的低姿态 / Extreme 高残差应单独复核。

### 4）预览渲染（人工校验）

`tool/render_compare.py` 把多个目标机器人的重定向结果并排渲染成 MP4 或抽帧拼图，
用同一相机跟随、同一地面，便于逐帧对比（不打开交互式窗口）。渲染**只显示可视网格**：
碰撞几何（box / capsule 等凸包代理）在合并场景时统一归入专用渲染组并整组关闭，
避免盖住可视网格；需要时用 `--show-collision` 打开。需要额外依赖：

```bash
pip install -e ".[preview]"        # Pillow + imageio（含 imageio-ffmpeg）
```

```bash
# 全片段 MP4：g1 在左、RoboRigo 在右
MUJOCO_GL=egl python tool/render_compare.py \
    --motion dance1_subject2_from_g1 --robots g1 roborigo \
    --out output_data/preview/g1_vs_roborigo.mp4

# 上半身特写片段（f=1200~1800）
MUJOCO_GL=egl python tool/render_compare.py --start 1200 --end 1800 \
    --distance 2.8 --elevation -6 --lookat-z 0.5 --label \
    --out output_data/preview/arms_closeup.mp4

# 抽帧拼图 PNG
MUJOCO_GL=egl python tool/render_compare.py --mode sheet --sheet-frames 8 \
    --out output_data/preview/contact_sheet.png
```

无显示器时必须设置 `MUJOCO_GL=egl`（脚本按 EGL 离屏渲染）。

### 5）定量校验

`tool/motion_metrics.py` 对重定向输出做数值统计（不渲染、不需显示器）：逐帧 `mj_forward`
后给出足底最低点、接触相足底高度、每个 `ik_match_table` 条目的位置 / 姿态残差、
关节越限与 NaN，并给出关键点肘内角与 RoboRigo 肘关节几何可达范围的对比
（`arm_reach_p95_deg` / `arm_reach_target_max_deg` / `arm_fraction_above_target`）。
口径见该文件头注释与 [`docs/contact-points-zh.md`](docs/contact-points-zh.md)。

```bash
python tool/motion_metrics.py --motion dance1_subject2_from_g1 --robots g1 roborigo
python tool/motion_metrics.py --motion Form_1_stageii --robots g1 roborigo --json out.json
```

### 6）足底落地校正

`config/robot/roborigo.yaml` 的 `ground_clearance_m` 在 IK 完成后执行落地校正。RoboRigo 配置
`collision_avoidance.enabled: true` 时，地面约束已进入 IK 求解，因此同时设置
`ground_clearance_postprocess: false`，避免只抬 / 降根节点破坏前臂支撑或重新造成身体穿透。
未启用全身约束的目标机器人仍可使用该后处理：

- 逐帧用 MuJoCo 计算左右足端视觉网格最低点；
- `ground_clearance_contact_aware: true` 时，若该帧至少一只脚被判为接触，则把接触脚
  足底最低点对齐到 `ground_clearance_m`（可上可下，下压量由
  `ground_clearance_max_drop_m` 限制）；非接触帧仍只向上抬；
- 只调整根节点 `z`，不改关节角、IK 结果或其他 CSV 列；
- g1 不配置该字段，输出保持逐位不变。

该校正用于消除接触锁定只约束踝体位置、足端网格仍可能因足部俯仰低于地面的残留穿地。
校正后会打印 `lift_frames / max_lift / drop_frames / max_drop / mean_abs / p95_abs`。
需要保留原始 IK 残差时，应同时报告校正前的值；`tool/motion_metrics.py` 的残差基于
最终 CSV，因此包含根节点 z 校正量。

统一骨架路线的目标接触关键点已改用**世界系足底偏移**（不再用源踝四元数旋转 SMPL 的
局部偏移）。Cranberry GLB 的最大抬根由 10.92 cm 降到 2.49 cm，BVH 平均抬根由 2.84 cm
降到 2.04 cm；BVH 剩余的最大 10.89 cm 来自足部俯仰时视觉网格角点低于地面，属于逐脚
踝高约束的剩余项，不能再靠抬根解决。

### 7）全身约束、手部支撑与连续性窗口

RoboRigo 配置新增以下字段。G1 等未声明这些字段的目标保持原有行为。

| 字段 | 作用 |
|---|---|
| `contact_frame_targets` | 源接触名 -> 目标 frame（`frame_type: body` 或 `site`）、源关键点、位置代价。RoboRigo 把 `left_hand`／`right_hand` 映射到 `left_forearm_tip`／`right_forearm_tip` 虚拟 site。 |
| `ik_max_joint_step_degrees` | 按关节名子串配置逐帧最大角度变化；`joint` 为默认值，`knee_joint`、`thigh_yaw_joint` 单独收紧。 |
| `ik_max_root_step` | 自由关节（根节点）的逐帧平移上限（`translation_m`）与旋转上限（`rotation_deg`）；旋转边界沿当前旋转轴施加。 |
| `ik_temporal_posture_cost` | 以本帧起始配置为目标的正则权重，抑制求解过程中的漂移。 |
| `posture_target_joint_map_by_source` | 指定源类型下，将关键点文件携带的源关节轨迹作为目标关节的逐帧姿态参考，需与对应 `posture_cost_by_source` 权重配合使用。 |
| `ik_orientation_cost_by_source` | 按源类型覆盖关键点任务的旋转代价，用于逐帧约束基座朝向。 |
| `collision_avoidance` | 地面与自碰撞距离约束；`ground_enabled`、`self_collision_enabled`、`activation_distance_m`、`ground_margin_m`、`self_margin_m`、`gain`、`recovery_gain`。 |
| `ground_clearance_postprocess` | 关闭仅调整根节点 z 的足底后处理，改由 IK 内地面约束处理全身穿透。 |

接触任务在连续接触区间内使用源关键点均值作为固定目标；离开接触时把目标设为目标 frame
的当前位姿，避免残留约束。`robot_replay.py` 与 `smpl_replay.py` 现在会在统一关键点末尾
追加独立的 `left_hand`／`right_hand` 端点，不再把源手部接触映射到肘部关键点；关键点
pkl 的帧数、帧率与 CSV 保持一致。

地面约束同时检查碰撞代理和可视网格，避免碰撞盒短于外壳造成漏检；自碰撞只使用低数量
碰撞代理，并过滤同体、焊接体、直接父子连杆与不参与接触的几何体。两类约束都在每个 IK
子迭代内生效，`recovery_gain` 只作用于已发生穿透的几何对。

### 8）跌倒自起质量统计

`tool/recovery_quality_metrics.py` 对基线／优化轨迹统计可视网格对地穿透、碰撞代理自碰撞、
膝与大腿 yaw 的帧间变化、1161／1706 邻域、手部支撑漂移与逐区间高度：

```bash
python tool/recovery_quality_metrics.py \
  --baseline output_data/robot_motion/amp_fallAndGetUp1_subject1_from_g1_roborigo.csv \
  --optimized output_data/robot_motion/amp_fallAndGetUp1_subject1_from_g1_optimized_roborigo.csv \
  --keypoints output_data/keypoints/roborigo/amp_fallAndGetUp1_subject1_from_g1_optimized_keypoints.pkl \
  --output output_data/runs/amp_fall_getup/recovery_quality_metrics.json
```

`tool/motion_metrics.py` 新增 `--keypoints`，用于运动名与关键点文件名不一致的场景；缺省时
仍按 `output_data/keypoints/<robot>/<motion>_keypoints.pkl` 查找：

```bash
python tool/motion_metrics.py \
  --motion amp_fallAndGetUp1_subject1_from_g1_optimized --robots roborigo \
  --keypoints output_data/keypoints/roborigo/amp_fallAndGetUp1_subject1_from_g1_optimized_keypoints.pkl \
  --json output_data/runs/amp_fall_getup/optimized_metrics.json
```

本次 AMP 跌倒自起的最终配置、复现命令、指标与剩余限制见
[`output_data/runs/amp_fall_getup/REPORT.md`](output_data/runs/amp_fall_getup/REPORT.md)。

---

## 可复现任务与 Web 预览接口

仓库新增 `src/roborigo_retarget/` 作为可复用 Python 包，脚本入口仍放在 `scripts/`：

| 模块 / 脚本 | 职责 |
|---|---|
| `roborigo_retarget.motion` | 源动作发现、CSV/NPZ 校验、CSV 读取与机器人识别 |
| `roborigo_retarget.config` | 机器人 YAML 结构校验：未知字段、类型错误、目标侧无效字段告警 |
| `roborigo_retarget.preview` | 生成 Web 三维回放 payload：关节顺序、帧、limit、NaN/越限帧、指标 |
| `roborigo_retarget.pipeline` | replay → retarget → metrics 的无头编排与 `report.json` |
| `scripts/retarget_task.py` | 调用 `roborigo_retarget.pipeline` 的任务入口 |
| `scripts/check_regression.py` | 对 `report.json` 做质量门禁：状态、NaN、越限、IK 残差、接触悬空、单侧接触、关节跳变、根步长/根 z 抖动、跳变分析 |
| `scripts/list_sources.py` | 列出可批量重定向的源动作文件 |
| `scripts/preview_payload.py` | 输出 Web 三维回放 payload |
| `scripts/validate_source.py` | 校验机器人 CSV、SMPL 系或统一骨架 NPZ、BVH 和 GLB / glTF 动作 |

这些入口只依赖标准库或本仓库现有环境，不依赖工作台：

```bash
python scripts/validate_source.py --workspace /path/to/Zeroth-RoboRigo \
  --path dataset/ACCAD/Form_1_stageii.npz --source-type smplx
python scripts/preview_payload.py --workspace /path/to/Zeroth-RoboRigo \
  --motion output_data/robot_motion/walk_roborigo.csv --fps 30

# 区间裁剪：关键点、CSV、指标都按 [start, end] 与 stride 输出
python scripts/retarget_task.py --source motion.bvh --source-type bvh \
  --target-robot roborigo --start-frame 600 --end-frame 899 --stride 1 \
  --report output_data/runs/bvh_600_899/report.json

# 统一骨架姿态校准开/关对照（默认开启）
python scripts/retarget_task.py --source motion.bvh --source-type bvh \
  --target-robot roborigo --no-auto-calibration --report output_data/runs/bvh_nocal/report.json

# 质量门禁：任一项超阈值即返回非零
python scripts/check_regression.py --report output_data/runs/bvh_600_899/report.json \
  --max-pos-err 0.05 --max-rot-err 20 --max-contact-float 0.03 \
  --require-both-foot-contacts --max-joint-jump-deg 70 \
  --max-root-step-deg 90 --max-root-z-jitter 0.05
# 可选：把跳变分析也纳入门禁（数量与 --report 一一对应）
python scripts/check_regression.py --report output_data/runs/bvh/report.json \
  --jump-analysis output_data/runs/bvh/jump_analysis.json --max-jump-events 10
```

`preview_payload.py` 输出：

- `joint_names` 与 `joint_limits`；
- `frames: [{index, root_pos, root_quat, joints}]`；
- `issues: nan_frames / limit_violations / issue_frames`；
- 可选 `metrics`（由 `tool/motion_metrics.py --json` 生成）；
- 可选 `source` 关键点骨架（由重定向关键点 PKL 生成）。

工作台只调用这些入口并渲染 payload，不在工作流中重复实现关节顺序、CSV 布局或指标口径。BVH / GLB 使用 `roborigo-retarget` 内的原生解析器，不依赖外部动作转换工程。完整契约见 [`docs/web-preview.md`](docs/web-preview.md)。

`validate_source.py` 会拒绝 SMPL 系模型权重；SMPL 动作 NPZ 必须包含 `trans`、`root_orient`、`pose_body`，统一骨架 NPZ 必须包含骨骼名称、位置、四元数、FPS 和坐标系字段。BVH / GLB 由 `roborigo_retarget.importers` 原生解析并生成统一骨架 NPZ；BVH 长度单位根据骨段 OFFSET 自动识别。

## 依赖

| 依赖 | 用途 |
|---|---|
| [`roborigo-description`](../roborigo-description) | 关节定义、URDF/MJCF、限位（**权威值来源**） |
| [mink](https://github.com/kevinzakka/mink) | 基于 MuJoCo 的逆运动学求解 |
| [GMR](https://github.com/Yanjieze/GMR) | 重定向算法参考实现（MIT） |

**RoboRigo 的关节顺序与限位以 `roborigo-description` 为准。**

---

## 现状与计划

- [x] 迁移上游流水线（代码 / 配置 / 文档 / 插图）并裁剪到 `g1` + `roborigo`
- [x] 补上来源与归属声明（`THIRD_PARTY_NOTICES.md`、脚本溯源头）
- [x] `config/robot/roborigo.yaml` 草稿已端到端跑通：以 `dataset/bones_g1/` 的前 200 帧做冒烟测试，
      `robot_replay`（g1 → roborigo）+ `robot_retarget` 两阶段均成功，输出形状 `(201, 28)`、
      无 NaN、全程无关节越限。**注意：结构跑通 ≠ 姿态正确**
- [x] 全量片段回归（`dataset/lafan1_g1/dance1_subject2.csv`，3945 帧 / 30 fps，131 s）：
      g1 与 RoboRigo 两阶段均跑通，无 NaN、无关节越限；g1 与源动作逐体回环误差 0.8 ~ 3.8 cm，
      IK 跟踪误差均值 g1 1.2 cm；RoboRigo 首次跑通时为 6.8 cm（差在肩/臂），
      经下方「手臂链骨架分解」与「`key_frame_config` 条目错位」两项修复后降至 **1.9 cm**，
      与腿部（2.0 ~ 2.4 cm）相当
- [x] **修复 RoboRigo 全程悬空**：`scale_keypoint_frame_displacements` 原先只按 `leg_displacement_scale`
      缩放根节点的逐帧增量、保留源侧绝对高度，RoboRigo 因此沿用 g1 的骨盆高度（0.62 m，而其腿长仅
      0.347 m），足底最低点全程 ≥ 0.17 m、中位数 0.26 m。改为同时缩放首帧高度锚点后，
      g1 输出数值不变（最大差 1.2e-06），RoboRigo 接触相足底中位数由 +0.26 m 降至 −0.03 m
- [x] **修复 RoboRigo 足底接触相下陷**（新增 `contact_points` 配置段与接触点按语义配对，
      设计与实测见 [`docs/contact-points-zh.md`](docs/contact-points-zh.md)）。下陷有两个
      独立来源，均已消除：
      (a) 接触高度参考落到了源空间 —— RoboRigo 没有 `left_foot_end` / `left_toe` body，
      追加接触关键点时找不到目标 body，`offset_keypoints_by_contact_height` 回落到源侧
      （g1）的接触点高度，RoboRigo 关键点的绝对高度未被修正；
      (b) 接触锁定因 `len(contact_links) = 2 != len(contact_names) = 6` 被整段跳过。
      现在 `contact_points` 用踝体碰撞球的最低点声明足跟 / 足尖接触点，
      `robot_retarget.py` 的接触锁定改为**按目标 body 分组**：多个源接触名可指向同一
      body，每个 body 只建一个 FrameTask，接触状态取各接触名的逻辑或。
      实测（`dataset/lafan1_g1/dance1_subject2.csv` → RoboRigo，3945 帧）：
      接触相足底最低点均值 **−0.0176 / −0.0216 m → +0.0062 / +0.0026 m**
      （g1 同口径 −0.0062 / −0.0090 m），p5 由 −0.043 / −0.053 m 变为 −0.012 / −0.022 m
- [x] **新增定量校验工具 [`tool/motion_metrics.py`](tool/motion_metrics.py)**：逐帧 `mj_forward`
      后统计足底最低点（该脚全部非碰撞可视 geom 的世界系最低 z）、接触相足底高度、
      每个 `ik_match_table` 条目的位置 / 姿态残差、关节越限与 NaN。
      接触相由关键点 pkl 的 `contact_states` 判定。**本文件后续所有足底数字均出自该工具**，
      与上一轮「平均下陷 2.6 cm」的口径不同，不再沿用
- [x] **多片段回归**（同一 g1 → RoboRigo 机器人路线，各片段均无 NaN、无关节越限）：
      `walk1_subject1`（7840 帧）IK 位置残差 0.0167 m、接触相足底 +0.0067 / +0.0062 m（p5 −0.002 m）；
      `run2_subject4`（7345 帧）0.0192 m、+0.0055 / +0.0018 m；
      `jumps1_subject5`（7334 帧）0.0186 m、+0.0079 / +0.0048 m；
      `fight1_subject2`（7347 帧）0.0185 m、+0.0038 / −0.0000 m；
      `body_check_001__A548_M`（3769 帧）0.0203 m、+0.0103 / +0.0092 m；
      `fallAndGetUp1_subject1`（5047 帧）0.0269 m、−0.0141 / −0.0130 m（倒地段落接触判定本身
      不适用于足底对齐，负值属预期）
- [x] **修复 RoboRigo 手臂链的骨架分解（`robot_links`）**：源骨架的 `shoulder_mean`
      （两肩中点）在 RoboRigo 上不是一个 body，而肩带中心（左右 `arm_roll` 的中点 (0,0,0.244)）
      才是源侧那两段的分界点。原先 `neck: [base_link, torso_link]`（0.0986 m）、
      `left_shoulder: [torso_link, left_arm_roll_link]`（0.2221 m）与源侧
      「骨盆→肩带（竖直 0.4221）」+「肩带→肩（横向 0.1406）」的分解方向错位，
      骨架肩位落到 (0, 0.2221, 0.0986)，而机器人实际在 (0.023, 0.166, 0.245)，
      肩位恒差 0.157 m。新增可选配置段 `derived_bodies`（把两个 body 的中点作为目标侧
      参考点，与源侧 `DERIVED_BODY_CENTERS` 同一概念）后两段长度精确对上
      （0.2455 / 0.1662），肩位残差降至 0.023 m（只剩模型本身的 x 偏移）
- [x] **修正 `key_frame_config` 的条目错位与小臂 90° 约定差**：
      ⚠️ 该段的键是**源骨架节点名**（`robot_replay.py` 用 `child_body` 查表），不是目标链名：
      `left_arm` 影响关键点 `left_shoulder`（驱动 `left_arm_roll_link`，肩），
      `left_fore_arm` 影响关键点 `left_arm`（驱动 `left_elbow_pitch_link`，小臂）。
      上臂段两侧约定本就一致（长轴均为 −Z），不应加偏移；小臂段 g1 长轴 +X、RoboRigo 长轴 −Z，
      须在 `left_fore_arm` / `right_fore_arm` 补 `offset_deg_xyz: [0, -90, 0]`。
      修正后肩/小臂姿态指令不再互相矛盾（联合姿态残差 53.5° → 12.4°），
      指令小臂方向与 g1 的偏差 93.7° → 17.2°（残差为模型自身的 14° 静态倾角）
- [x] **手臂重定向质量（上两项叠加后实测）**：IK 均值 0.0794 → **0.0192 m**；
      左肩位置误差 0.1442 → **0.0115 m**、左肘 0.1630 → **0.0290 m**；
      左小臂世界方向与 g1 的偏差 71.3° → **16.5°**；
      肩姿态跟踪误差 41.2° → **7.8°**、小臂 75.8° → **14.0°**。
      腿部与 g1 输出不受影响（g1 逐位不变）
- [ ] **校验 RoboRigo 重定向的动作质量（剩余项：`key_frame_config` 的 `axis_map_cols`）**：
      除 `left_fore_arm` / `right_fore_arm` 的偏移外仍逐字沿用 g1。已核对两侧零位世界姿态
      除 g1 的 `left/right_hip_roll_link` 带 −10° 静倾外全为单位阵，映射本身成立；
      但该 −10° 静倾使 RoboRigo 的髋 / 大腿姿态残差偏大（14.4 / 8.7°，g1 为 1.6 / 1.9°）
- [x] **重标定 `ik_match_table` 权重、关节限位补偿与接触阈值**：
      髋 / 踝位置权重 30 → 60（踝位置残差 2.32 → 1.41 cm、接触相足底由 +1.39 cm 浮空
      降到 +0.62 cm；代价是骨盆位置残差 0.46 → 0.97 cm、姿态残差 9.60 → 10.45°，
      全片段 IK 位置残差 0.0213 → 0.0210 m，整体未变差）；
      `elbow_pitch_joint` 抬升 [20, 0] → [0, 0]（RoboRigo 肘零位本就伸直，抬下限等于砍掉
      20° 行程，去掉后姿态残差 9.60 → 8.38°，位置残差不变）；
      `knee_joint` [10, 0] 实测对结果无影响（IK 位置残差 0.0213 → 0.0208 m、足底高度不变），
      按与 g1 相同的「避免伸直奇异」理由保留。
      `contact_vel_calculate_window` / `contact_vel_threshold` / `contact_height_threshold` /
      `contact_height_lpf_alpha` 实际由**源侧**配置读取（`robot_replay.py` 取源机器人、
      `smpl_replay.py` 取 `config/skeleton/skeleton.yaml`），RoboRigo 本文件的这四个值不参与
      流水线，已在配置注释中说明；`contact_pos_fixed_factor` 由目标侧读取（接触锁定位置代价），
      取 15.0（实测 0 / 15 / 30 对应接触相足底 +1.51 / +1.39 / +1.14 cm，锁定生效但作用有限）
- [x] **恢复足端防滑（接触锁定）**：不再依赖「目标 `contact_links` 与源接触名数量相等」，
      改由 `contact_points` 按语义配对（`left_foot_end` + `left_toe` → `left_ankle_roll_link`）。
      运行时打印 `[contact target] enabled: ['left_foot_end/left_toe->left_ankle_roll_link (src=left_calf)', ...]`，
      g1 的六条单名接触条目输出与改动前逐字节一致
- [x] **SMPL-X 路线跑通并验证**：模型按默认路径放入 `asset/smplx/SMPLX_NEUTRAL.npz`
      （该目录已在 `.gitignore` 中），`bash/retarget_from_smplx.sh` 三阶段
      （关键点提取 → 重定向 → 可视化）在 `dataset/ACCAD/Form_1_stageii.npz`
      （2222 帧 @ 120 fps）上对 g1 与 RoboRigo 全部通过：无 NaN、无关节越限，
      IK 位置残差 g1 0.0239 m / RoboRigo 0.0203 m。
      接触相足底最低点均值 g1 −0.0128 / −0.0126 m、RoboRigo −0.0147 / −0.0096 m
      （修复前）→ RoboRigo +0.0041 / +0.0067 m（修复后）。
      第 3 阶段需显示器；无显示器时用 `tool/render_compare.py` 离屏复核
      （已渲染 `output_data/preview/form1_smplx_sheet.png`）
- [x] **本地资产副本与 `roborigo-description` 对齐（世界放置与场景几何）**：
      `asset/robot/roborigo/mjcf/roborigo.xml` 的根 body 改为
      `pos="0 0 0.368"`（默认位形足底落在 `z=0`），并移除 worldbody 中的 `floor` 平面
      （地面由 `multi_robot_visualize` 自行提供）。重跑后 g1 输出逐位不变、
      RoboRigo 输出最大差 0.5°（关节）/ 0.2 mm（根位置），足底接触相中位高度不变
- [x] **对照 RoboRigo 手臂 yaw 限位**：`asset/robot/roborigo/` 副本原为旧的对称 `±0.7854`，
      已改为权威值 左 `-1.5708 ~ 0.7854` / 右 `-0.7854 ~ 1.5708`（URDF / MJCF / 生成器 /
      `asset_manifest.json` 的 `limits` / USD 五处同步）。
      重跑后左 yaw 不再被旧下界卡住（关节角由钉在 `-0.785` 变为可用到 `-1.571`），
      左小臂世界方向与 g1 的一致性由 39.1° 改善到 37.8°，IK 位置残差不变（0.0794 m）
- [x] **修复统一骨架 GLB 的右足接触失效**：合成 toe 改为由骨盆横向轴推导的身体前向；
      统一骨架的接触点改用世界系足底偏移，不再复用 SMPL 的 `(0,-0.055,0)` 局部偏移。
      Cranberry GLB 的右足接触由 **0/3226 帧变为 2023/3226 帧**，左右足端平均高度
      0.048 / 0.152 m → 0.044 / 0.047 m（修复前口径）
- [x] **区间裁剪真正生效**：`--start-frame/--end-frame/--stride` 现在裁剪关键点与 CSV，
      并按 stride 折算导出帧率；实测 60 帧请求由 3945 帧输出改为 60 帧
- [x] **自动姿态校准可开关**：`--auto-calibration/--no-auto-calibration`，
      `report.json` 记录 `auto_calibration_requested` 与关键点 pkl 内的校准元数据
- [x] **前臂末端改为 `virtual_frames`**：不再在 `roborigo-retarget` 的 MJCF 副本里私加
      `forearm_tip` body；本地 MJCF 与 `roborigo-description` 逐字节一致，运行期把声明的
      局部点作为 MuJoCo site 加到内存模型
- [x] **接触感知落地校正**：接触帧允许小幅下压，非接触帧仍只上抬；打印
      `lift_frames / max_lift / drop_frames / max_drop / mean_abs / p95_abs`
- [x] **posture 权重按关节组配置**：`posture_cost` 覆盖手臂、`thigh_yaw`、`ankle_roll`。
      BVH 全片 >45° 帧间跳变 **12 → 7 次**、最大 75.6° → 61.8°；代价是 IK 姿态残差
      12.66° → 13.48°、位置残差 4.12 → 4.17 cm（机器人 / SMPL 路线跳变也下降）
- [x] **IK 参数配置化**：`ik_step_size` / `ik_max_iter` / `ik_convergence_threshold`
      写入机器人配置与 `report.json`，不再隐式绑定 `model.opt.timestep`
- [x] **指标增加肘部可达性**：`motion_metrics.py` 输出
      `arm_reach_p50/p95/max_deg`、`arm_reach_target_max_deg`、`arm_frames_above_target`、
      `arm_fraction_above_target`
- [x] **配置 schema 校验与报告溯源**：`roborigo_retarget.config` 拒绝未知顶层字段与类型错误，
      对目标侧不生效的四个 contact 参数给出告警；`report.json` 增加源文件 / 配置 / 模型
      SHA-256 与 `roborigo-description` commit
- [x] **质量门禁**：`scripts/check_regression.py` 对报告做状态、NaN、越限、IK 残差与
      接触悬空阈值检查，超阈值返回非零
- [x] **诊断工具增强**：`record_retarget_diagnostic.py` 增加 `--source-view three-quarter`、
      `--source-view-yaw`、`--camera-lookat-z`、`--camera-elevation`，并在源骨架面板显示
      逐帧接触状态
- [x] **预览依赖进 `.venv`**：`uv pip install imageio imageio-ffmpeg Pillow` 后，
      `.venv/bin/python tool/render_compare.py` 可直接离屏渲染
- [x] **右侧镜像膝关节限位按侧补偿**：`left_knee_joint [10, 0]`、`right_knee_joint [0, -10]`；
      右膝范围 `[-70°, 0°]` → `[-70°, -10°]`，不再停在伸直奇异位。BVH 的 >45° 事件
      12 → 4 次，机器人/SMPL 的 IK 姿态残差 10.68° → 9.15°、14.21° → 14.04°
- [x] **统一骨架目标接触关键点改世界系足底偏移**：Cranberry GLB 最大抬根 10.92 → 2.49 cm，
      IK 位置残差 4.08 → 1.46 cm；BVH 平均抬根 2.84 → 2.04 cm，剩余最大 10.89 cm 属足部
      俯仰角点穿地，需逐脚踝高约束
- [x] **腿部 posture 权重按源类型启用**：`posture_cost_by_source.bvh` 才加
      `thigh_yaw` / `ankle_roll`；5 个机器人 CSV 片段（walk/run/jumps/fight/fall）A/B 显示
      全局加腿部权重使 IK 姿态残差全部变差（walk 5.90→6.71、fight 8.47→9.97），故默认只保留手臂
- [x] **门禁扩展**：`check_regression.py` 增加单侧足接触、关节帧间跳变、根朝向步长、
      根 z 二阶差分与跳变分析事件数；v5 四条路线分别用
      `--require-both-foot-contacts`、`--max-joint-jump-deg 70`、`--max-root-z-jitter 0.05`
      全部 PASS
- [x] **自动姿态校准默认值决策**：全帧率 A/B 下关闭校准使 BVH/GLB 的 IK 姿态残差
      13.76° / 9.31° → 77.99° / 91.00°，故默认保持开启
- [x] **测试样本许可登记**：`THIRD_PARTY_NOTICES.md` 与 fixture README 增加来源、许可证、
      是否可再分发；Cranberry GLB 动作资产许可未确认，标记为仅限内部测试
- [x] **AMP 跌倒自起全身约束与手部支撑**（2575 帧 / 50 Hz）：新增逐帧关节与根节点窗口、
      `contact_frame_targets` 手部支撑映射、IK 内地面与自碰撞距离约束、独立手部关键点。
      最终配置（手部位置权重 80、`recovery_gain: 0.5`、根旋转上限 10°）相对原始基线（旧关键点）：
      1161／1706 帧左膝跳变 53.1°／54.0° → 0°；根节点单帧旋转 73.3° → 10.2°；
      可视网格最深穿透 16.75 cm → **0.67 cm**（同关键点、无新约束的基线为 13.90 cm），
      超 5 cm 的帧 409 → 0；自碰撞代理最大重叠 4.26 cm → **0.15 cm**；
      IK 位置误差 4.73 cm → **3.90 cm**（同关键点基线 4.28 cm）；手部支撑最大水平漂移
      7.0／12.9 cm → 8.1／12.9 cm，
      右前臂在部分区间仍受 4 自由度手臂与有限腕部可达性限制。详细指标与复现命令见
      [`output_data/runs/amp_fall_getup/REPORT.md`](output_data/runs/amp_fall_getup/REPORT.md)
- [ ] **SMPL 零位对齐（已评估，暂不启用）**：`asset/skeleton/mjcf/skeleton.xml` 的 rest pose
      所有 body 都在 `(0,0,1)`，无有效骨长；用运动低运动帧替代后 300 帧样本的 IK 姿态残差
      13.77° → 85.01°、位置残差 1.32 → 4.04 cm。需要先从 SMPL 模型生成真正的 rest pose
- [ ] **手臂旋转任务（已评估，暂不启用）**：shoulder/arm 旋转权重 1.0 时 300 帧 BVH 样本
      的 IK 姿态残差 9.35° → 53.45°，位置残差 2.91 → 2.94 cm；保持位置-only
- [ ] 标注本地资产副本所依据的 `roborigo-description` 版本
- [ ] 统一重定向配置格式，避免多套格式并存
- [ ] 动作数据版本化（与训练仓库共享同一份）

---

## 相关仓库

- [`roborigo-description`](../roborigo-description) — 机器人描述（**上游依赖**）
- [`roborigo-rl-mjlab`](../roborigo-rl-mjlab) — 消费本仓库的输出作为参考动作
- [`roborigo-rl-isaaclab`](../roborigo-rl-isaaclab) — 同上

---

## 许可证与第三方

本仓库中**由 RoboRigo 自行编写**的部分按 Apache License 2.0 使用；
**迁移自 `ccrpRepo/robot_retargeter` 的部分上游未声明许可证**，不能一并按 Apache-2.0 再分发。

内嵌的第三方组件、动作数据集与机器人描述资产的来源、许可与版权声明，
以及本仓库对其所做的全部修改，见 [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md)，
并已登记在全工作区总表 [`../roborigo/THIRD_PARTY_NOTICES.md`](../roborigo/THIRD_PARTY_NOTICES.md)。
