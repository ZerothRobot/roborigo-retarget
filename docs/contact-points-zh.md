# 目标侧接触点（contact_points）设计

本文件由 RoboRigo 编写，记录本仓库对上游 `ccrpRepo/robot_retargeter` 的一处改动设计，
对应 `THIRD_PARTY_NOTICES.md` 第 1 节「本仓库所做的修改」的新增条目。

---

## 1. 问题

RoboRigo 在接触相足底平均下陷约 2 cm（g1 为 0.6 ~ 0.9 cm）。实测分解
（`dataset/lafan1_g1/dance1_subject2.csv` → RoboRigo，5314 个接触帧）：

| 量 | 实测值 |
|---|---|
| 接触相足底最低点均值 | −0.0197 m |
| 接触相踝关键点（`left_calf` / `right_calf`）目标高度均值 | +0.0197 m |
| 平放时踝体原点距足底 | 0.0429 m |
| 接触相踝体相对目标的竖直残差均值 | +0.0138 m |
| 踝体竖直残差与足底高度相关系数 | 0.83 |

即：接触相踝关键点的目标高度本应为 0.0429 m，实际只有 0.0197 m，缺口 0.023 m 直接
表现为足底下陷；IK 竖直残差 +0.0138 m 反向补偿了一部分。**下陷主要来自目标高度偏低，
不是 IK 跟踪误差。**

### 根因

`offset_keypoints_by_contact_height` 把「最低的接触参考点」对齐到 `z = 0`。参考点按
`contact_names` 在关键点里查名解析（`resolve_contact_height_reference_indices`，候选名
为 `left_foot_end` 与 `left_foot_end_link`）：

- **g1**：`append_target_contact_keypoints` 依据 `contact_links` 里的
  `left_foot_end_link` 等 body 追加同名关键点，能够解析成功，参考点是 g1 自己的足端 body，
  位置与足底相差 0.006 m（g1 足端 body 原点在零位比足底网格最低点高 0.0061 m），
  因此 g1 足底稳定在 −0.006 m。
- **RoboRigo**：既没有 `left_foot_end` / `left_toe` body，`contact_links` 又只有两个踝体
  （`left_ankle_roll_link` / `right_ankle_roll_link`），追加关键点时找不到目标 body 而跳过。
  解析失败后回落到 `contact_positions`（**源空间**的 g1 足端位置，约 0.006 m），
  于是偏移量几乎为 0，RoboRigo 关键点的绝对高度（由 `scale_keypoint_frame_displacements`
  的首帧高度锚点缩放决定）未被修正，残留 0.023 m 的缺口。

### 次生问题

`robot_retarget.py::setup_contact_targets` 要求
`len(contact_links) == len(contact_names)`，源侧 `contact_names` 固定 6 条
（`left_foot_end`、`left_toe`、`right_foot_end`、`right_toe`、`left_hand`、`right_hand`），
RoboRigo 只能给出 2 条，接触锁定（足端防滑）被整段跳过并打印 `[contact target] skip`。

---

## 2. 目标

1. 让目标机器人能够声明「源接触名 → 目标侧接触点」，无需为目标机器人新增 body；
2. `offset_keypoints_by_contact_height` 对 RoboRigo 解析到**机器人空间**的足底点，
   使接触相足底最低点落在 0 附近（目标：与 g1 同量级，即 |均值| ≤ 0.01 m）；
3. 接触锁定按语义配对启用：多个源接触名可以指向同一个目标 body，**不产生互相冲突的
   同一 body 多重任务**；
4. g1 的输出逐位不变；RoboRigo 的 IK 位置残差不劣化。

---

## 3. 配置格式

`config/robot/<robot>.yaml` 新增可选段 `contact_points`，本仓库当前的实际取值（`roborigo.yaml`）：

```yaml
contact_points:
  left_foot_end:  {geom: left_ankle_roll_link_collision_0}
  left_toe:       {geom: left_ankle_roll_link_collision_2}
  right_foot_end: {geom: right_ankle_roll_link_collision_0}
  right_toe:      {geom: right_ankle_roll_link_collision_2}
```

字段语义：

| 键 | 含义 |
|---|---|
| 顶层键 | **源接触名**（`config/skeleton/skeleton.yaml` 或源机器人 `contact_links` 的规范化名） |
| `geom` | 目标机器人 MJCF 里的**球体** geom 名，接触点取该球的最低点（球心沿 geom 姿态减去半径） |
| `body` | 备选写法：目标机器人上承载该接触点的 body |
| `local_offset` | 备选写法：接触点在 `body` 坐标系下的位置（米） |

`geom` 与 `body` + `local_offset` 二选一。

约束与优先级：

- `contact_points` 存在时，其条目优先于 `contact_links` 的同名接触；
  `contact_links` 继续用于「一个 contact name 对应一个独立 body」的既有情形（g1）。
- 未在 `contact_points` / `contact_links` 中出现的接触名不参与追加关键点与接触锁定，
  行为与上游一致（回落到源空间接触高度）。RoboRigo 的手部接触即属此类。
- 多个接触名可以指向同一个 `body`（RoboRigo 的 4 个足部接触点 → 2 个踝体）。
- 接触点与锚点 body 之间须为刚性连接（同一 body 或固定关节子体），
  否则报错；RoboRigo 直接挂在踝体（即锚点）上，为恒等变换。

RoboRigo 用 4 个踝体碰撞球的最低点表达足底：`left_ankle_roll_link_collision_0`（足跟，
x = −0.0677）与 `_collision_2`（足尖，x = +0.0823）；球心 z = −0.03287、半径 0.01，
故最低点 z = −0.04287，与可视化网格最低点（零位 z = 0）一致。接触点只用于
「接触相最低点对齐」（只用 z）与接触锁定（用 body 位置），其 x / y 取值不影响结果。

---

## 4. 代码改动

### 4.1 `scripts/smpl_replay.py`

- 新增 `load_contact_points_config(config_path) -> dict[str, tuple[str, np.ndarray]]`：
  读取 `contact_points`，把 `{body, local_offset}` / `{geom}` 统一解析成
  `接触名 -> (目标 body, body 系局部偏移)`；`geom` 写法按球体最低点换算。
- 新增 `compute_contact_point_local_offset(...)`（供 `append_robot_foot_keypoints` 复用）。
- `append_robot_foot_keypoints`：接触名按 `contact_points` 优先解析；解析到的目标 body
  允许与锚点 body 相同（RoboRigo 的踝体即锚点），此时直接使用局部偏移而不调用
  `compute_robot_body_local_offset`。追加的关键点命名为**规范化的源接触名**
  （`left_foot_end` 等），使 `resolve_contact_height_reference_indices` 能按首个候选名命中。

### 4.2 `scripts/robot_replay.py`

- 同样在 `append_target_contact_keypoints` 中接入 `contact_points`（复用 4.1 的辅助函数）。

### 4.3 `scripts/robot_retarget.py`

- `setup_contact_targets` 改为**按目标 body 分组**：
  - 分组来源：`contact_points`（若存在）给出「接触名 → body」；否则沿用
    「`contact_links` 与 `contact_names` 等长逐一配对」的既有逻辑；
  - 每个目标 body 只建一个 `FrameTask`；
  - 该 body 的接触状态 = 映射到它的全部接触名的**逻辑或**；
  - 锁定位置 = 该 body 对应关键点（`_resolve_body_source_keypoint`）在**并集接触区间**
    上的均值，沿用 `_build_contact_mean_positions` 的分段均值实现。
- 单接触名单 body 的情形与上游完全等价，保证 g1 输出不变。

### 4.4 修复前输出的复现

`contact_points` 缺省时，追加接触关键点与接触锁定都走上游原路径，因此把
`config/robot/roborigo.yaml` 换成提交 `e3eae8a` 的版本（即 `contact_points` 之前的版本）
重跑 `robot_replay` + `robot_retarget`，即可复现修复前的关节轨迹：

```bash
git show e3eae8a:config/robot/roborigo.yaml > /tmp/roborigo_before_fix.yaml
# 把该文件放回 config/robot/roborigo.yaml（或另存同名字后覆盖）后重跑两阶段
```

修复前的关节轨迹 CSV 已备份，用于生成前后对照视频：
`output_data/robot_motion/dance1_subject2_before_fix_from_g1_roborigo.csv`（md5 `aa91fba0…`）、
`output_data/robot_motion/Form_1_stageii_before_fix_roborigo.csv`（md5 `e656c254…`）。
对照视频见 `output_data/preview/before_after/`，其中
`feet_closeup_before_vs_after.mp4` 为贴地机位（左：修复前、右：修复后），
可直接看出修复前足底陷入地面、修复后足底落在网格上。

---

## 5. 验证

工具：`tool/motion_metrics.py`（本仓库新写的定量校验工具）。

口径：

| 指标 | 定义 |
|---|---|
| 足底最低点 | 该脚全部非碰撞可视 geom 的世界系最低 z（mesh 精确求顶点，球/胶囊/圆柱/盒解析求最低点） |
| 接触相 | 关键点 pkl 的 `contact_states`，`left_foot_end` 或 `left_toe` 为真即该脚接触 |
| IK 位置残差 | `ik_match_table` 中位置权重非零的 body 与关键点目标位置之差的均值 |

验收结果（接触相足底最低点均值）：

| 片段 | 机器人 | 改动前 | 改动后 |
|---|---|---|---|
| `dance1_subject2`（robot 路线，g1 → RoboRigo） | g1 | −0.0062 / −0.0090 m | 逐位不变 |
| 同上 | RoboRigo | −0.0176 / −0.0216 m | **+0.0062 / +0.0026 m** |
| `Form_1_stageii`（SMPL-X 路线） | RoboRigo | −0.0147 / −0.0096 m | **+0.0041 / +0.0067 m** |

其余验收项：

1. RoboRigo IK 位置残差未劣化：robot 路线 0.0212 → 0.0211 m，
   SMPL-X 路线 0.0214 → 0.0203 m；
2. g1 的 `dance1_subject2_from_g1_g1.csv` 与改动前逐字节一致（md5 相同）；
3. 两条路线均无 NaN、无关节越限；
4. `tool/render_compare.py` 渲染复核接触相无可见穿地
   （`output_data/preview/roborigo_foot_check.png`、`form1_smplx_sheet.png`）。

---

## 6. 落地校正（ground_clearance_m）

接触锁定只约束踝体位置，足端网格在足部俯仰时仍可能低于地面。为消除残留穿地，
`config/robot/roborigo.yaml` 增加：

```yaml
ground_clearance_m: 0.0
ground_clearance_contact_aware: true
ground_clearance_max_drop_m: 0.05
```

`scripts/robot_retarget.py::save_results_as_csv` 在 IK 完成后逐帧执行：

1. 用 MuJoCo `mj_forward` 求左右足端视觉 geom 的世界系最低 z；
2. 若该帧至少一只脚被判为接触（由关键点 `contact_states` 与目标 body 分组确定），
   计算 `ground_clearance_m - min(接触脚最低 z)`，允许小幅下压；
   非接触帧仍只计算 `max(0, ground_clearance_m - 全部足最低 z)`；
3. 下压量受 `ground_clearance_max_drop_m` 限制，并做 3 帧平滑后再用「不穿地」下界兜底；
4. 只把该偏移加到根节点 z，不改变关节角；
5. 写入 CSV 后由 `motion_metrics.py` 复核，并打印
   `lift_frames / max_lift / drop_frames / max_drop / mean_abs / p95_abs`。

该步骤是后处理，不改变 IK 求解本身；由于 `motion_metrics.py` 基于最终 CSV 计算残差，
根 z 校正量会计入 IK 位置残差。g1 不配置该字段，输出保持逐位不变。

---

## 7. 统一骨架的足端接触（2026-10-21 补丁）

统一骨架没有 SMPL 的足端局部坐标约定。修复前，Cranberry GLB 的合成 toe 使用身体
局部 ±Y，`align_unified_link_quaternions` 据此推断出左右镜像的足部轴，再套用 SMPL 的
`(0, -0.055, 0)` 局部偏移，导致右足接触点在世界系指向 +z：

| 指标 | 修复前 | 修复后 |
|---|---|---|
| 左足端平均 z | 0.0485 m | 0.0444 m |
| 右足端平均 z | 0.1522 m | 0.0467 m |
| 右足接触帧 | 0 / 3226 | 2023 / 3226 |
| 左/右足端接触均值 | +0.30 cm / 无 | +0.81 cm / +0.59 cm |

修复方式：

1. `build_unified_replay_buffers` 由骨盆左右髋的横向轴推导身体前向，合成 toe 沿前向
   偏移 0.12 m 并直接落到足底高度；
2. 新增 `resolve_unified_contact_positions`：`*_foot_end` 用足骨位置减
   `UNIFIED_SOLE_OFFSET_M = 0.055 m`，真实 toe 骨直接用原位置，不再复用 SMPL 局部偏移；
3. `compute_contact_sequence` 增加 `unified_source` 分支，仅统一骨架走新解析。

BVH 有真实 toe 骨，接触状态与修复前一致（`left_toe` 2397 帧、`right_toe` 2688 帧）；
GLB 的 IK 位置残差由 2.63 cm 变为 4.08 cm，其中包含落地校正最多 10.9 cm 的根 z 抬升
（关闭落地校正后原始 IK 残差为 1.43 cm，但足底穿地 10.9 cm），属于后处理与求解器口径差异。

## 8. 统一骨架的目标侧足端关键点（2026-10-22 补丁）

第 7 节修复的是**源侧接触检测**；目标侧 `append_robot_foot_keypoints` 仍用源踝四元数
旋转 SMPL 的局部偏移。统一骨架的足骨 roll 左右不保证同向，导致：
左足端关键点在接触帧平均 +0.29 cm，右足端 +4.43 cm，落地校正只能按最低脚抬根，
GLB 最大抬根约 10.9 cm。

修复：`append_robot_foot_keypoints(..., world_contact_offsets=unified_motion)`。
统一骨架的 `*_foot_end` / `*_toe` 关键点改用**世界系**局部偏移（踝位置 + 固定
下/前/横向偏移），不再随源踝四元数翻转；SMPL 与机器人 CSV 路线保持原行为。

| 指标 | 修复前（GLB） | 修复后（GLB） |
|---|---|---|
| 落地校正最大抬根 | 10.92 cm | 2.49 cm |
| 落地校正平均抬根 | 3.17 cm | 0.27 cm |
| IK 位置残差 | 4.08 cm | 1.46 cm |
| 接触相足底（左 / 右） | +0.81 / +0.59 cm | +0.46 / +0.58 cm |

BVH 的平均抬根 2.04 cm、IK 位置残差 3.55 cm；最大 10.89 cm 仍来自足部俯仰时视觉
网格角点低于地面，属于逐脚踝高约束的剩余项。
