# BVH 源支持设计

> 状态：已实现（2026-11-28）。GLB / glTF 支持已放弃并删除，本文件只描述 BVH 路线。
> 实现文件：`src/roborigo_retarget/{skeleton,naming,bvh,bodies,contact,provider,sources}.py`、
> `scripts/import_motion.py`、`config/skeleton/source_bone_mappings.yaml`、`tool/render_video.py`。

## 结论

1. BVH 不再有独立入口，直接由 `scripts/smpl_replay.py` 接收；provider 在
   `build_replay_buffers` 与接触序列两处接入，其余步骤完全复用上游实现。
2. 兼容层只保留 BVH 解析、骨骼别名、24 体组装与接触语义；不复制 replay 编排，
   也不复制速度/接触管线。
3. 上游改动只有 `smpl_replay.py` 的两个接缝（源分发、接触覆盖），约 26 行；
   `robot_retarget.py` 恢复为上游原版（仅保留默认配置路径）。
4. BVH 的骨骼局部轴与机器人一致，继续跟踪腿部姿态（实测 7.7–8.1°），
   不需要 GLB 时期的姿态策略与空解约束。

## 1. 设计边界

| 属于适配层 | 不属于适配层 |
|---|---|
| BVH 解析、单位与上轴 | IK 求解与任务权重（`robot_retarget.py`） |
| 骨骼别名与缺失检查 | 逐链缩放与膝弯（`build_retarget_keypoints`） |
| 24 体重定向节点的合成 | 足端关键点与高度对齐（上游函数） |
| 统一骨架的接触语义 | 可视化（`tool/render_video.py`） |

## 2. 模块设计

```
src/roborigo_retarget/
├── skeleton.py      # 统一骨架契约：bone_names/parents/positions/quaternions/fps，NPZ 读写
├── naming.py        # 22 个 SMPL 语义节点与别名解析
├── bvh.py           # BVH 解析：层级、通道顺序、单位、Y-up→Z-up
├── bodies.py        # 22 语义节点 → 24 个重定向节点：toe/hand 合成、派生点
├── contact.py       # 世界系足底偏移、窗口速度、接触状态
├── provider.py      # 源识别、24 体组装、接触
└── sources.py       # 按扩展名分发与重采样

scripts/
├── smpl_replay.py   # 上游脚本 + 2 个接缝
└── import_motion.py # BVH → 统一骨架 NPZ（单位/上轴/帧率覆盖）
```

### 2.1 `skeleton.py` — 数据契约

| 字段 | 类型 | 说明 |
|---|---|---|
| `bone_names` | `U128[B]` | 源骨骼名 |
| `parents` | `int32[B]` | 父骨骼下标，根为 −1 |
| `positions` | `float32[T,B,3]` | 世界位置，米，Z-up |
| `quaternions` | `float32[T,B,4]` | 世界姿态，wxyz |
| `framerate` | `float64` | 帧率 |
| `source_format` | `U16` | `bvh` / `unified` |
| `root_index` | `int32` | 根节点下标 |

### 2.2 `naming.py` — 语义映射

- 规范化：去命名空间前缀、小写、只保留字母数字；
- 别名表覆盖 LAFAN1、100STYLE、Mixamo；
- 每个源骨骼只能被占用一次；必需节点缺失时直接报错并列出候选。

### 2.3 `bvh.py` — 解析

- 层级、`OFFSET`、`CHANNELS`（按声明顺序组合旋转）、`End Site`；
- `Frame Time` 决定帧率；
- 非根 `OFFSET` 最大模长推断 `mm/cm/m`；
- Y-up → Z-up（绕 X 轴 +90°）；
- 只做解析与最小校验，不做语义映射。

### 2.4 `bodies.py` — 24 个重定向节点

按 `REPLAY_BODY_NAMES` 顺序填充 22 个语义节点；toe / hand 缺失时由足骨/前臂方向合成；
`hips_mean` / `shoulder_mean` 取中点后平均四元数。

### 2.5 `contact.py` — 接触语义

| 接触名 | 参考点 |
|---|---|
| `*_foot_end` | 足骨位置 − 0.055 m（世界 z） |
| `*_toe` | 足尖骨位置（合成足尖已含足底偏移） |
| `*_hand` | 手骨位置 |

速度与阈值沿用 `config/skeleton/skeleton.yaml`；与上游差异只在足部参考点改用
世界系偏移，不依赖 SMPL 足骨局部轴。

### 2.6 `provider.py` — 接缝

```python
def detect_unified_motion(path) -> bool            # .bvh 或统一骨架 NPZ
def build_unified_buffers(path, translation_offset) -> UnifiedMotion | None
def build_unified_contact(motion, skeleton_config_path) -> (positions, states)
```

## 3. 上游改动（`smpl_replay.py`）

| 位置 | 改动 | 行数 |
|---|---|---|
| 导入区 | 插入 `src` 路径并导入 provider | 4 |
| `build_replay_buffers` | 命中 BVH/统一骨架时直接返回 24 体轨迹与 provider 句柄 | 12 |
| `main` 接触段 | provider 命中时覆盖接触位置/状态，速度由上游函数计算 | 10 |

`robot_retarget.py`、`robot_replay.py`、`multi_robot_visualize.py`、
`convert_bones_to_lafan1.py` 与上游一致（仅默认配置路径不同）。

## 4. 测试与验收

| 项 | 结果 |
|---|---|
| 100STYLE `Angry_FW` / `Chicken_FW` / `Elated_FW` | 1.09 / 1.26 / 0.94 cm，8.1 / 8.0 / 7.7° |
| 统一骨架 NPZ 往返 | `import_motion.py` + `smpl_replay.py` 通过 |
| SMPL-X `Form_1` 回归 | 1.33 cm / 14.0° |
| 源机器人 `dance1_subject2` 回归 | 1.57 cm / 9.4° |

单元测试尚未实现（仓库无 pytest 依赖），当前以真实动作端到端验证。

## 5. 风险与后续

| 风险 | 处理 |
|---|---|
| 上游升级导致接缝失效 | 接缝集中在 2 处，升级时逐项复核 |
| BVH 单位/上轴异常 | 用 `import_motion.py` 指定参数后转 NPZ |
| 骨骼命名差异 | 别名表 + 规范化 + 缺失报错 |
| 缺少 toe / hand | 合成规则；缺手时接触列保留、状态为假 |
| 样例数据许可 | 100STYLE（CC BY 4.0）仅本地验证，数据与视频不入库 |

## 6. 与现有流程的衔接

| 环节 | 是否改动 |
|---|---|
| `smpl_replay.py` | 改（2 个接缝） |
| `robot_retarget.py` / `robot_replay.py` / `multi_robot_visualize.py` | 不改 |
| `config/robot/*.yaml`、`config/skeleton/skeleton.yaml` | 不改 |
| `tool/render_video.py` | 支持机器人 CSV 与原始 BVH 骨架 |
