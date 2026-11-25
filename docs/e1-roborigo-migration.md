# E1 动作数据迁移至 RoboRigo

## 目标

使用当前 `roborigo-retarget` 的 E1 到 RoboRigo 重定向算法，将 `--source-dir` 指定目录中的 14 段 E1 AMP 动作转换为 `roborigo-rl-mjlab` 可直接加载的 RoboRigo AMP 动作文件。

## 输入与输出

| 项目 | 路径 |
| --- | --- |
| E1 源数据 | 由迁移脚本的 `--source-dir` 参数指定 |
| E1 机器人模型 | 由迁移脚本的 `--e1-xml` 参数指定 |
| 重定向算法 | `roborigo-retarget/scripts/robot_replay.py`、`robot_retarget.py` |
| RoboRigo 重定向配置 | `roborigo-retarget/config/robot/roborigo.yaml` |
| RoboRigo 训练模型 | `roborigo-retarget/asset/robot/roborigo/mjcf/roborigo.xml` |
| RoboRigo AMP 资产 | `roborigo-rl-mjlab/src/roborigo_rl_mjlab/assets/motions/roborigo/amp_omni_e1_roborigo_20261125_elbow90fix/` |

源目录中的 `.npz` 字段为 E1 模型的 `body_pos_w`、`body_quat_w`、`joint_pos` 等数据。重定向流程先将 E1 根位姿和 21 个关节按源文件帧率转换为 E1 qpos CSV，再经过关键点重放与 RoboRigo IK，最后用 RoboRigo MJCF 前向运动学生成保留源 FPS 的 AMP 字段：`fps`、`joint_pos`、`joint_vel`、`body_pos_w`、`body_quat_w`、`body_lin_vel_w`、`body_ang_vel_w`。

## 处理流程

1. 校验源 E1 `joint_names` 与 E1 MJCF 关节顺序一致。
2. 以 E1 的根位置、四元数和关节位置生成源 CSV，并以脚底局部点计算足部接触状态。
3. 调用 `roborigo-retarget` 的 `robot_replay.py` 生成 RoboRigo 目标关键点。
4. 将 E1 腰部 yaw、左右肘角作为 RoboRigo 对应关节的逐帧姿态参考，并按关键点朝向约束根部姿态，再调用 `robot_retarget.py` 求解 RoboRigo 根位姿和 21 个关节轨迹。
5. 将 RoboRigo CSV 的四元数从 `xyzw` 转为 MuJoCo 使用的 `wxyz`，逐帧执行 RoboRigo MJCF 前向运动学。
6. 按 RoboRigo AMP 配置要求保留 12 个 body 的全局位姿与速度，按每个源文件标注的 FPS 输出 `.npz`。
7. 对每个输出文件执行字段、形状、有限值、关节顺序和 body 顺序校验。

## 边界与验收

- 不修改 E1 源数据。
- 肘部和腰部目标直接来自同帧 E1 关节轨迹，左右肘均按约 90° 零位差和相反的运动方向映射。根部朝向由源类型专用的关键点旋转代价约束。RoboRigo 肩部链以 `torso_link` 为躯干锚点。
- 当前数据集由 E1 MJCF 重新回放并生成 RoboRigo 关节与刚体状态，不修改 E1 源数据。
- 使用新 RoboRigo MJCF 生成 body 数据，保证与 `roborigo-rl-mjlab` 的 `ROBORIGO_JOINT_NAMES` 和 `ROBORIGO_AMP_BODY_NAMES` 一致。
- 14 个输入动作均成功生成，AMP 字段、形状、有限值、四元数、关节顺序、body 顺序、关节速度一致性和关节限位校验通过。
