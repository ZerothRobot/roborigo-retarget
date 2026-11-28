# BVH / GLB 源支持设计

> 状态：已实现（2026-11-28）。实现文件：`src/roborigo_retarget/{skeleton,naming,bvh,glb,unified,sources}.py`、
> `scripts/import_motion.py`、`scripts/motion_replay.py`、`config/skeleton/source_bone_mappings.yaml`、
> `tool/render_video.py`。与本文最初设计的差异见文末「实现记录」。

## 结论

1. 当前仓库只有两条源路线：SMPL-X `.npz`（`scripts/smpl_replay.py`）与源机器人 CSV
   （`scripts/robot_replay.py`）。BVH 与 GLB 均不支持，仓库内也没有 BVH / GLB 样例。
2. 现有框架的复用边界清晰：源解码之后的所有步骤（逐链缩放、膝弯、接触高度对齐、
   关键点导出）都是纯数组函数，可从 `scripts/smpl_replay.py` 直接导入复用。
   因此新增 BVH / GLB 不需要改上游脚本，也不需要改 `scripts/robot_retarget.py`。
3. 推荐方案：新增独立源适配层（`src/roborigo_retarget/` 包 + `scripts/motion_replay.py`），
   把 BVH / GLB 规范化为「统一骨架 NPZ」，再调用现有函数生成同格式关键点 pkl；
   `smpl_replay.py`、`robot_replay.py`、`robot_retarget.py` 保持上游原版。
4. 需要新写的算法只有两处：**统一骨架的接触检测**（上游 `resolve_contact_positions` 依赖
   SMPL 足部局部轴，直接套用会把左右脚接触判反，新入口改为世界系足底偏移）与
   **姿态规范化**（源骨骼局部轴约定与 SMPL 不同，需要按子骨方向对齐并对 GLB 做参考帧校准）。
   接触阈值与后处理沿用 `config/skeleton/skeleton.yaml`。
5. 分两期：P0 交付 BVH（含契约、解析、入口、测试），P1 交付 GLB（动画采样、蒙皮骨架），
   P2 交付批处理与文档。不引入新的 IK 约束、姿态正则或落地后处理。

---

## 1. 现状代码框架检查

### 1.1 代码结构

| 文件 | 行数 | 职责 | 与源格式的耦合 |
|---|---|---|---|
| `scripts/smpl_replay.py` | 2482 | SMPL-X 解码、关键点构建、接触检测、pkl 导出、可视回放 | 强：`build_replay_buffers` 直接依赖 SMPL 模型与 `SKELETON_TO_SMPL` |
| `scripts/robot_replay.py` | 1016 | 源机器人 CSV 回放、目标关键点构建 | 强：读取机器人 qpos CSV 与源机器人 MJCF |
| `scripts/robot_retarget.py` | 772 | 关键点 → IK → qpos CSV | 弱：只读关键点 pkl 与机器人配置 |
| `config/skeleton/skeleton.yaml` | — | 骨架链、接触名、接触阈值 | 数据契约的一部分 |
| `config/robot/<robot>.yaml` | — | 机器人链接、接触 body、IK 权重、轴映射 | 与本设计无关，不需要新增字段 |

### 1.2 关键数据流

```
motion 文件
  └─ replay（smpl_replay / robot_replay）
       ├─ positions [T,23,3]、quaternions [T,23,4]（wxyz，REPLAY_BODY_NAMES 顺序）
       ├─ contact_positions / contact_speeds / contact_states [T,6]
       ├─ retarget_keypoints [T,15,3]（14 条链 + hips_mean）
       ├─ 追加接触关键点 [T,19,3]（+左右 foot_end / toe）
       ├─ 逐链缩放 + 接触高度对齐
       └─ 关键点 pkl（19 个点、帧率、接触状态）
  └─ retarget（robot_retarget.py）
       └─ IK → output_data/robot_motion/<motion>_<robot>.csv
```

`REPLAY_BODY_NAMES` 共 24 项：22 个 SMPL 语义节点 + `hips_mean` + `shoulder_mean`
（`scripts/smpl_replay.py:62-78`）。24 项里只有 22 项来自源骨骼；两个派生点在
`build_replay_buffers` 内由左右节点中点计算（`scripts/smpl_replay.py:2080`）。

### 1.3 可直接复用的函数

| 函数 | 位置 | 用途 |
|---|---|---|
| `load_robot_links_config` | `smpl_replay.py:461` | 读目标机器人 14 条链 |
| `compute_robot_link_lengths` | `smpl_replay.py:746` | 目标链长 |
| `build_retarget_keypoints` | `smpl_replay.py:1362` | 逐链缩放、膝弯、轴映射、输出 15 个关键点 |
| `append_robot_foot_keypoints` | `smpl_replay.py:1030` | 追加 4 个足端关键点 |
| `compute_windowed_point_speeds` | `smpl_replay.py`（接触段） | 窗口速度 |
| `compute_contact_height_offsets` | `smpl_replay.py:958` | 接触高度偏移 |
| `offset_keypoints_by_contact_height` | `smpl_replay.py:1009` | 按接触参考点对齐高度 |
| `compute_leg_displacement_scale` | `smpl_replay.py:1136` | 整体位移缩放 |
| `scale_keypoint_frame_displacements` | `smpl_replay.py:1185` | 根位移缩放 |
| `save_keypoints_pkl` | `smpl_replay.py:2114` | 导出 pkl |
| `load_robot_motion_csv` | `robot_replay.py:188` | 参考：CSV 四元数 xyzw→wxyz |

`scripts/smpl_replay.py` 的 `main()` 在 `if __name__ == "__main__"` 下，模块本身可安全导入
（已验证 `import smpl_replay` 可用）。

### 1.4 需要规避的耦合点

| 位置 | 问题 | 本设计的处理 |
|---|---|---|
| `build_replay_buffers` | 与 SMPL 模型强绑定，无法直接喂 BVH/GLB 关节轨迹 | 新入口绕开该函数，直接构造 23 点序列 |
| `resolve_contact_positions` | 用 SMPL 足部局部偏移 `(0,-0.055,0)` 与足骨四元数旋转，BVH/GLB 的足骨局部轴左右不保证同向 | 新入口用世界系足底偏移单独计算接触序列 |
| `load_link_pairs_config`（461 行前） | 逐行正则解析 `robot_links` / `contact_links`，只接受行内 `[a, b]` 写法 | 不新增同类字段；新配置只读 `skeleton.yaml` / 别名表 |
| `load_key_frame_config`（656 行） | 逐行解析，`axis_map_cols` 必须块状书写 | 新入口只读，不写 |
| 无 Python 包、无测试 | 脚本互相导入需手工 `sys.path` | 新代码放包内，脚本入口只做编排 |

---

## 2. 目标与非目标

### 目标

1. 支持 BVH（`.bvh`）与 glTF 2.0 二进制（`.glb`，可选 `.gltf` + 外部 bin）作为源动作；
2. 输出与 SMPL-X 路线**完全同格式**的关键点 pkl，`robot_retarget.py` 无需改动；
3. 源解析、规范化、接触检测各自独立成模块，可单独测试；
4. 不修改上游三个脚本的算法与行为。

### 非目标

- 不做 BVH/GLB → SMPL-X 网格/人体模型重建；
- 不做手指、表情、面部跟踪；
- 不新增 IK 约束、姿态正则、足底落地后处理；
- 不自动猜测缺失骨骼的语义（缺失即报错，列出候选名）。

---

## 3. 总体方案

| 方案 | 做法 | 改动面 | 优点 | 缺点 |
|---|---|---|---|---|
| A（推荐） | 新增统一骨架适配层 + 新入口 `scripts/motion_replay.py`，导入 `smpl_replay` 的公共函数 | 新增 5 个模块 + 1 个入口 + 1 个配置 | 上游零改动；可独立测试；两条旧路线不受影响 | 入口多一个；公共函数依赖上游文件名 |
| B | 在 `smpl_replay.py` 的 `build_replay_buffers` 增加统一骨架分支 | 上游 +约 150 行 | 只有一个入口 | 与上游分叉，回退成本高；接触逻辑也要改上游 |
| C | 先把 BVH/GLB 转成源机器人 CSV | 新增转换器 | 入口最少 | 需要先做人体→机器人 IK，误差叠加，不可取 |

采用 **方案 A**。

---

## 4. 模块设计

```
src/roborigo_retarget/
├── __init__.py
├── skeleton.py      # 统一骨架数据契约：读写、校验、帧率/单位检查
├── naming.py        # 骨骼名规范化与别名解析（含缺失报错）
├── bvh.py           # BVH 解析：层级、通道、帧、End Site、单位推断
├── glb.py           # GLB/glTF 解析：节点、skin、animation 采样
├── unified.py       # 规范化：up-axis、朝向、派生点、足尖合成、接触序列
└── sources.py       # 统一入口：按扩展名分发，输出统一骨架 bundle

scripts/
├── import_motion.py # BVH/GLB → 统一骨架 NPZ（可单独跑，便于回归）
└── motion_replay.py  # 统一骨架 NPZ（或 BVH/GLB）→ 关键点 pkl

config/skeleton/
└── source_bone_mappings.yaml  # canonical 名 → 源骨骼别名列表

tests/
├── fixtures/source_motions/BVH/minimal.bvh
├── fixtures/source_motions/GLB/minimal.glb
├── test_bvh_import.py
├── test_glb_import.py
├── test_naming.py
└── test_unified_contact.py
```

### 4.1 `skeleton.py` — 数据契约

不解析任何文件格式，只定义与校验统一骨架。

| 字段 | 类型 | 说明 |
|---|---|---|
| `bone_names` | `U64[B]` | 源骨骼名，保持原始大小写 |
| `positions` | `float32[T,B,3]` | 世界系位置，米，Z-up |
| `quaternions` | `float32[T,B,4]` | 世界系姿态，**wxyz** |
| `framerate` | `float64` 标量 | 源帧率，> 0 |
| `up_axis` | `U8` 标量 | 固定 `Z`；导入时已完成转换 |
| `source_format` | `U16` 标量 | `bvh` / `gltf` / `unified` |
| `root_bone` | `U64` 标量（可选） | 根骨骼名，缺省取第一帧位移最大的骨骼 |

校验：维度、帧数一致、数值有限、四元数模长 `|‖q‖-1| < 1e-3`、`framerate > 0`。

### 4.2 `naming.py` — 骨骼映射

- 规范化：去命名空间前缀（`mixamorig:`、`Armature|` 等）、小写、只保留字母数字；
- 别名表：`canonical_bones: {canonical: [alias, ...]}`，canonical 取
  `REPLAY_BODY_NAMES` 中 21 个非派生节点；
- 解析顺序：精确 → 规范化 → 别名；仍失败时抛错并列出该 canonical 的候选与源中未匹配骨骼；
- 大小写与下划线差异（`LeftUpLeg` / `left_up_leg` / `thigh.L`）靠别名表覆盖。

### 4.3 `bvh.py` — BVH 解析

- 解析 `HIERARCHY`：`ROOT` / `JOINT` / `End Site`、`OFFSET`、`CHANNELS`；
- 解析 `MOTION`：`Frames`、`Frame Time`（fps = 1/Frame Time）；
- 通道顺序按文件声明组合（`Zrotation Xrotation Yrotation` 等），Euler → 四元数；
- 根位移按 OFFSET 单位缩放：自动识别 `mm/cm/m`（非根 OFFSET 模长阈值），可用 `--unit` 覆盖；
- 世界系：按层级累乘得到每骨世界位置/姿态；
- 只做解析与最小校验，不做骨骼映射与坐标系转换。

### 4.4 `glb.py` — GLB / glTF 解析

- 读取 GLB 容器（JSON chunk + BIN chunk）；`.gltf` 允许外部 `.bin`；
- 节点层级、`skins[].joints`、`animations[].channels/samplers`；
- 按 `--clip` 选择动画（缺省第一个），按源采样时间轴插值到目标帧率（缺省源帧率）；
- 逐帧计算 joint 世界变换（平移 + 旋转 + 缩放），输出 joint 世界位置/四元数；
- 仅支持 `TRANSLATION` / `ROTATION`（`SCALE` 只用于层级累乘）；
- 不处理蒙皮网格顶点，只取骨架。

### 4.5 `unified.py` — 规范化与接触

| 步骤 | 规则 |
|---|---|
| up-axis | glTF 原生 Y-up → Z-up（绕 X 轴 −90°）；BVH 同理；已在 NPZ 中标 `Z` 的跳过 |
| 朝向 | 可选 `--heading align`：取参考帧左右髋（或缺省左右肩）的横向轴，绕 Z 旋转到与目标机器人一致；缺省关闭 |
| 根位移 | 保持世界位移；`--root-offset z` 可把首帧最低足底对齐到 0 |
| 派生点 | `hips_mean = 左右 up_leg 中点`；`shoulder_mean = 左右 arm 中点` |
| 足尖 | 源无 toe 骨时，用足骨位置 + 身体前向 × 0.12、再下移 0.055 m 合成 |
| 接触检测 | 见下 |

接触检测（与上游等价的口径，但改用世界系偏移）：

1. 对 `left_foot_end` / `right_foot_end`：`foot_bone_pos + [0,0,-0.055]`；
2. 对 `left_toe` / `right_toe`：取合成足尖点（已含 −0.055 m）；
3. 速度：复用 `compute_windowed_point_speeds`，窗口/阈值取 `skeleton.yaml`
   （`contact_vel_calculate_window`、`contact_vel_threshold`）；
4. 状态：`speed <= threshold` 且 `z <= contact_height_threshold`；
5. 输出 `contact_positions / contact_speeds / contact_states`，字段与 SMPL 路线一致。

手部接触（`left_hand` / `right_hand`）取手骨位置，速度阈值相同；不参与足底高度对齐。

### 4.6 姿态规范化（实现新增）

- `align_link_quaternions`：按 `BODY_CHILDREN`（与 `smpl_replay.py` 相同）从子骨方向推断每根
  骨骼的局部轴，逐帧修正父骨四元数，使局部轴与真实骨段方向一致；修正量记录为
  `axis_alignment_max_deg`。
- `calibrate_keypoint_orientations`：选整体线速度/角速度最低的参考帧，把该帧的关键点姿态
  对齐到机器人零位，得到一个常量偏移后作用到整段动作。仅对 `ik_match_table` 中旋转权重
  大于 0 的关键点生效。
- 入口策略：`--orientation-calibration auto` 仅对 GLB 开启。实测 100STYLE BVH 不做校准时
  姿态残差约 8°，开启后升到 31°；GLB 关闭时约 93°，开启后约 40°。因此按源格式区分，
  并在 `--orientation-calibration on/off` 中保留手动覆盖。

### 4.7 `sources.py` — 统一入口

```python
def load_source(path, source_format, *, target_fps=None, unit="auto", up_axis="auto",
                aliases_path=..., root_offset=None) -> SkeletonBundle
```

按扩展名分发；`unified` 直接读 NPZ；其余走 `bvh.py` / `glb.py`，再做 `unified.py` 的规范化。

### 4.8 `scripts/motion_replay.py` — 编排

```
1. load_source(...) → 23 点 positions / quaternions（wxyz）
2. compute_contact_sequence_unified(...) → contact_*  [T,6]
3. build_retarget_keypoints(...)                    # 复用 smpl_replay
4. append_robot_foot_keypoints(...)                  # 复用
5. compute_leg_displacement_scale / scale_keypoint_frame_displacements
6. offset_keypoints_by_contact_height               # 复用
7. save_keypoints_pkl                               # 复用
```

CLI：

```bash
# 直接重定向 BVH
python scripts/motion_replay.py --source-type bvh \
  --motion-file dataset/lafan1_bvh/dance1_subject2.bvh \
  --robot-config config/robot/roborigo.yaml \
  --skeleton-config config/skeleton/skeleton.yaml \
  --fps 30 --unit auto --start-frame 0 --end-frame 999 --stride 1

# 先转统一骨架 NPZ（便于复用/回归）
python scripts/import_motion.py --source-type glb \
  --motion-file dataset/glb/walk.glb --output output_data/unified/walk.npz

python scripts/motion_replay.py --source-type unified \
  --motion-file output_data/unified/walk.npz \
  --robot-config config/robot/roborigo.yaml
```

输出路径与命名沿用现有规则：`output_data/keypoints/<robot>/<motion>_keypoints.pkl`。

---

## 5. 与现有流程的衔接

| 环节 | 是否改动 | 说明 |
|---|---|---|
| `smpl_replay.py` | 不改 | 新入口导入其公共函数 |
| `robot_replay.py` | 不改 | — |
| `robot_retarget.py` | 不改 | 关键点 pkl 格式相同 |
| `bash/*.sh` | 不改 | 需要时另加 `retarget_from_bvh.sh`（P2） |
| `config/robot/*.yaml` | 不改 | 无新增字段 |
| `config/skeleton/skeleton.yaml` | 不改 | 继续提供链与接触阈值 |
| `pyproject.toml` | 改动 | 恢复 `packages = ["roborigo_retarget"]` 与 `package-dir` |

---

## 6. 测试与验收

### 单元测试

| 用例 | 内容 |
|---|---|
| `test_bvh_import` | 合成 5 帧 BVH（含 `End Site`、`Zrotation` 序），校验帧数、fps、世界位置与手算一致 |
| `test_glb_import` | 合成 3 节点 1 关节动画 GLB，校验采样帧数、四元数归一、世界位置 |
| `test_naming` | 别名命中、命名空间前缀、缺失骨骼报错信息 |
| `test_unified_contact` | 已知足部轨迹：速度/高度阈值下的接触帧与手算一致 |

### 集成验收

1. 用一段 BVH 与一段 GLB 端到端重定向到 RoboRigo，输出 pkl 字段与 SMPL 路线一致；
2. IK 位置残差与姿态残差与 SMPL-X 路线同量级（参考值：1.34 cm / 14.0°），
   无 NaN、无关节越限；
3. 关键点可视化检查左右脚接触不互换、足尖朝前；
4. 同一动作重跑结果逐位一致（确定性）。

### 样例数据

仓库当前没有 BVH / GLB 样例。需要新增最小合成样例（自写，无版权问题）用于测试；
真实动作样本（LAFAN1 BVH、Mixamo GLB）仅本地验证，登记到 `THIRD_PARTY_NOTICES.md`，
不随仓库分发。

---

## 7. 风险与开放问题

| 风险 | 影响 | 缓解 |
|---|---|---|
| 骨骼命名差异大 | 映射失败 | 别名表 + 规范化 + 明确报错；文档给出常见命名对照 |
| BVH 通道顺序/单位不统一 | 姿态或尺度错误 | 按 CHANNELS 组合；单位自动推断 + `--unit` 覆盖 + 首帧日志 |
| GLB 多动画/多 skin | 取错剪辑 | `--clip` 显式选择，缺省打印候选 |
| Y-up / Z-up 混淆 | 角色横躺 | 导入时统一转 Z-up，NPZ 中标注 |
| 足骨局部轴左右相反 | 接触判反 | 统一骨架改用世界系足底偏移（本设计） |
| 缺少 toe / hand 骨 | 接触点缺失 | toe 合成规则；hand 缺失时跳过手部接触并告警 |
| 与上游文件耦合 | 上游改名导致新入口失效 | 只依赖表中公共函数；升级上游时跑集成测试 |
| 样例数据许可 | 不可分发 | 测试只用合成样例，真实数据仅本地 |

---

## 8. 实现记录

| 项 | 状态 |
|---|---|
| `skeleton.py` / `naming.py` / `bvh.py` / `glb.py` / `unified.py` / `sources.py` | 已实现 |
| `scripts/import_motion.py` / `scripts/motion_replay.py` | 已实现 |
| `config/skeleton/source_bone_mappings.yaml` | 已实现，覆盖 LAFAN1、100STYLE、Cranberry GLB、Mixamo 命名 |
| `tool/render_video.py` | 已实现，支持机器人 CSV 与原始骨架混合并排渲染 |
| 姿态规范化 | 已实现（4.6），GLB 默认开启参考帧校准 |
| 单元测试 | 未实现（仓库暂无 pytest 依赖；当前用 100STYLE 与 Cranberry GLB 做集成验证） |

集成验证结果（RoboRigo，详见 README「实测」表）：

| 源 | 帧数 | IK 位置残差 | IK 姿态残差 |
|---|---|---|---|
| 100STYLE `Angry_FW.bvh` | 4942 | 1.09 cm | 8.1° |
| 100STYLE `Chicken_FW.bvh` | 8480 | 1.26 cm | 8.0° |
| 100STYLE `Elated_FW.bvh` | 5223 | 0.94 cm | 7.7° |
| Cranberry `.glb` | 1613 | 1.81 cm | 39.9° |

GLB 的姿态残差仍偏高，原因是源骨骼的局部轴与关节旋向约定和 SMPL 差异较大，
单个常量偏移无法完全消除；后续可按骨骼分别估计铰链轴再对齐。
