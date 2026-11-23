# 多源人体动作处理管线设计

## 决策

在 `roborigo-retarget` 内扩展人体动作预处理，继续使用现有 `robot_retarget.py` 作为目标机器人 IK 与动作导出后端。BVH、GLB/glTF 解析和统一骨架 NPZ 生成均由 `roborigo-retarget` 内的原生模块实现，不依赖外部动作处理工程。参考仓库仅用于比对格式语义和输出行为。

理由：现有工程已有 RoboRigo 机器人配置、关键点到机器人 body 的映射、接触约束、关节限位及 CSV 输出。参考工程的 `Motion`、BVH/GLB 加载器和 URDF 标定流程属于另一套运行时和机器人注册体系；直接并入会形成两套目标机器人配置、环境和任务报告。

## 模块边界

- `roborigo_retarget.motion`：统一识别输入类型并进行轻量格式校验；SMPL/SMPL-X 的模型参数文件与动作序列分别识别。
- 动作导入：`roborigo_retarget.importers` 原生解析 BVH、GLB/glTF 并生成统一骨架 NPZ；SMPL 系由现有 `smpl_replay.py` 解码。
- 新增骨架映射配置：按源骨架名称映射到既有 `REPLAY_BODY_NAMES` 语义节点，缺失必需节点时提供明确错误，不静默猜测。
- 统一关键点适配器：生成 `robot_retarget.py` 已使用的关键点 PKL 契约，包括名称、位置、四元数、FPS 和接触状态。
- `roborigo_retarget.pipeline`：新增人体输入分支，复用现有 IK、指标和报告阶段；机器人 CSV 分支保持独立。
- `roborigo-pipeline`：选择输入格式和机器人配置；将原始人体骨架及目标 URDF/MJCF 同步送入常驻中间预览器。

## 输入契约

| 输入 | 解析方式 | 后续处理 |
|---|---|---|
| SMPL / SMPL-H / SMPL-X NPZ | 按模型类型及动作字段校验，要求对应类型和性别的人体模型权重 | 标准人体关键点 |
| 统一骨架 NPZ | 校验骨骼名称、位置、四元数、FPS 和坐标系字段 | 使用骨骼映射配置生成标准人体关键点 |
| BVH | 解析层级、OFFSET、CHANNELS、帧时间和逐帧变换 | 通过 `config/skeleton/source_bone_mappings.yaml` 生成标准人体关键点 |
| GLB / glTF | 读取带动画的骨架节点、动画通道、采样率和变换 | 通过 `config/skeleton/source_bone_mappings.yaml` 生成标准人体关键点 |
| 机器人 CSV | 保留现有源机器人重放流程 | 源机器人关键点 |

静态 GLB 模型不作为动作输入。缺少动画、必要骨骼或映射配置的文件在校验阶段拒绝启动，并返回缺失项。
根坐标与航向按参考 scaler 行为处理：保留动作根轨迹的绝对位置，不擅自平移到原点；在低运动参考帧用源肩/髋横向轴和目标机器人对应横向轴自动计算 Z 轴航向旋转，并将同一旋转作用于人体位置、根轨迹和全身四元数。该对齐仅用于统一骨架 BVH / GLB 输入。默认保持转换后的原始 FPS，显式提供 `--fps` 时才重采样。此前 2 FPS 冒烟测试并非实时帧率质量评估；恢复原始帧率并加入航向对齐后，LAFAN BVH（约 30 FPS）RoboRigo 输出为 5.06 cm / 32.07° 平均 IK 位置/姿态误差，Cranberry GLB（60 FPS）为 3.50 cm / 31.08°。初次对比的 2 FPS 结果为 BVH 8.04 cm / 57.96°、GLB 8.11 cm / 51.25°，其中同时包含了采样率和航向对齐变化，不作为单项参数效果归因。LAFAN 仓库 README 示例 `--unit m` 与该文件实际非根骨 OFFSET（最大约 43.5）不符；自动识别为厘米，对应首次姿态高度约 1.575 m。


## 工作流

```text
输入校验
  ├─ 机器人 CSV → robot_replay.py ──────────────┐
  └─ 人体数据 → 格式解析 → 骨架映射 → 关键点 PKL ┤
                                                   ↓
                                      robot_retarget.py
                                                   ↓
                                  CSV → 指标 → 统一任务报告
```

预览器维持一个页面实例。载入输入后显示源骨架；选择目标机器人或开始任务时继续显示目标机器人；关键点生成后显示源骨架和目标机器人静态模型；任务成功后切换到目标动作回放。动作预览和重定向分别作为操作入口，共享当前源动作与中间可视化状态。

## 自动姿态校准

统一骨架输入不直接采用 SMPL / G1 的固定 `key_frame_config` 旋转偏移。重定向前由输入轨迹自动选择低运动参考帧：以全身关键点的平移速度和角速度建立逐帧运动分数，在按输入 FPS 推导的短时窗口内平滑后取最小值。对目标机器人配置中参与 IK 的每个关键点，读取其 MJCF 零位姿态，并计算源参考帧到目标零位姿态的四元数变换；该变换作用于整个动作序列，保留相对参考姿态的运动。

任务报告记录参考帧、参与校准的关键点、校准前后参考姿态误差和输入映射来源。早期 2 FPS 冒烟测试曾显示 BVH 姿态误差 62.07° → 57.96°、位置误差 5.71 → 8.04 cm，GLB 姿态误差 66.29° → 51.25°、位置误差 6.89 → 8.11 cm，因此当时把姿态校准视为诊断迭代。恢复全帧率并完成足端接触修复后，按当前代码重做 A/B：**开启**校准的 BVH/GLB IK 姿态残差为 13.76° / 9.31°，**关闭**后升至 77.99° / 91.00°，说明统一骨架的源姿态仍需参考帧对齐；因此默认保持开启，`--no-auto-calibration` 只用于对照。若映射或目标 body 不存在则任务报错；不以单个样本的经验角度补偿来掩盖映射错误。机器人 CSV 与现有 SMPL 系 NPZ 流程保持原行为。

## 当前质量问题

LAFAN BVH 与 Cranberry GLB 已能生成 RoboRigo 动作，但初次指标显示平均 IK 姿态误差约 62° 与 66°。这是输入链路的执行验证，不是动作质量验收。自动校准实施后，需要以两种格式分别对比 IK 姿态/位置误差、足底接触漂移、限位和源/目标叠加预览；只有改善且无明显退化时才接受校准策略。

## 分阶段验收

1. 增加标准人体骨架轨迹与关键点 PKL 的契约、格式校验和单元测试；保持 CSV 与 SMPL-X 流程回归通过。
2. 完成 BVH 转换与标准骨架映射；LAFAN 样本已通过 RoboRigo 端到端运行，继续验证映射与动作质量。
3. 完成 GLB/glTF 原生动画解析与骨架映射；以 Cranberry GLB 对照统一轨迹与参考结果，并覆盖静态 GLB、缺骨架和无动画错误。
4. 补充 SMPL/SMPL-H 类型识别和相应模型资产检查；分别验证各数据源的帧率、坐标系和接触状态。
5. 在 `roborigo-pipeline` 中拆分预览与重定向入口，并验证模型及源动作在任务全过程保持可见。

实现期间不改变现有 IK 算法与机器人配置语义。所有新格式必须通过源文件校验、关键点预览和目标动作生成三项验证后，才在界面中标记为可用。

## 实施状态（2026-10-21 补丁）

- 自动姿态校准改为 `--auto-calibration / --no-auto-calibration`，默认开启；
  `report.json` 记录 `auto_calibration_requested`，关键点 PKL 保存 `auto_calibration` 元数据。
- 统一骨架没有独立 toe 骨时，合成 toe 改由骨盆横向轴推导的身体前向生成，
  不再使用身体局部 ±Y；统一骨架的足端接触点改用世界系足底偏移，不再复用 SMPL
  的 `(0, -0.055, 0)` 局部偏移。Cranberry GLB 的右足接触由 0/3226 帧恢复为 2023/3226 帧。
- `retarget_task.py` 的 `--start-frame / --end-frame / --stride` 现在裁剪关键点与 CSV，
  stride > 1 时导出帧率按 stride 折算。
- 前臂末端改为 `config/robot/roborigo.yaml` 的 `virtual_frames`，运行期作为 MuJoCo site
  加入内存模型；本地 MJCF 与 `roborigo-description` 保持逐字节一致。
- 质量门禁入口为 `scripts/check_regression.py`；配置结构校验在 `roborigo_retarget.config`。

## 实施状态（2026-10-22 第二轮补丁）

- 统一骨架的目标侧接触关键点改用**世界系足底偏移**（`append_robot_foot_keypoints(..., world_contact_offsets=unified_motion)`），
  不再用源踝四元数旋转 SMPL 的局部偏移。Cranberry GLB 的落地校正最大抬根由 10.92 cm 级降到 2.49 cm，
  BVH 平均抬根由 2.84 cm 降到 2.04 cm；BVH 剩余的最大 10.89 cm 来自足部俯仰时视觉网格角点低于地面，
  需要逐脚踝高约束，不能再靠抬根解决。
- 左右膝关节改为按侧限位补偿：`left_knee_joint [10, 0]`、`right_knee_joint [0, -10]`。
  右膝范围由 `[-70°, 0°]` 变为 `[-70°, -10°]`，不再停在伸直奇异位；BVH 的 >45° 事件由 12 次降到 4 次。
- 腿部 posture 权重改为按源类型启用：`posture_cost_by_source.bvh` 才加 `thigh_yaw` / `ankle_roll`。
  5 个机器人 CSV 片段（walk/run/jumps/fight/fall）的 A/B 显示腿部权重使 IK 姿态残差全部变差，
  因此机器人/SMPL/GLB 默认只保留手臂权重；BVH 仍使用腿部权重压跳变。
- `check_regression.py` 增加单侧足接触、关节帧间跳变、根朝向步长、根 z 二阶差分与跳变分析事件数检查。
- 测试样本的来源与许可补登记到 `THIRD_PARTY_NOTICES.md` 与 `tests/fixtures/source_motions/README.md`；
  Cranberry GLB 的动作资产许可仍未确认，标记为仅限内部测试。
