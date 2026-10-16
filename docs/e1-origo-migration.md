# E1 动作数据迁移至 Origo

## 目标

使用当前 `origo-retarget` 的 E1 到 Origo 重定向算法，将 `--source-dir` 指定目录中的 14 段 E1 AMP 动作转换为 `origo-rl-mjlab` 可直接加载的 Origo AMP 动作文件。

## 输入与输出

| 项目 | 路径 |
| --- | --- |
| E1 源数据 | 由迁移脚本的 `--source-dir` 参数指定 |
| E1 机器人模型 | 由迁移脚本的 `--e1-xml` 参数指定 |
| 重定向算法 | `origo-retarget/scripts/robot_replay.py`、`robot_retarget.py` |
| Origo 重定向配置 | `origo-retarget/config/robot/origo.yaml` |
| Origo 训练模型 | `origo-retarget/asset/robot/origo/mjcf/edu3_nqj13_trainable_fullbody.xml` |
| Origo AMP 资产 | `origo-rl-mjlab/src/origo_rl_mjlab/assets/motions/origo/amp_omni/` |

源目录中的 `.npz` 字段为 E1 模型的 `body_pos_w`、`body_quat_w`、`joint_pos` 等数据。重定向流程先将 E1 根位姿和 21 个关节转换为 100 FPS 的 E1 qpos CSV，再经过关键点重放与 Origo IK，最后用 Origo MJCF 前向运动学生成 30 FPS 的 AMP 字段：`fps`、`joint_pos`、`joint_vel`、`body_pos_w`、`body_quat_w`、`body_lin_vel_w`、`body_ang_vel_w`。

## 处理流程

1. 校验源 E1 `joint_names` 与 E1 MJCF 关节顺序一致。
2. 以 E1 的根位置、四元数和关节位置生成源 CSV。
3. 调用 `origo-retarget` 的 `robot_replay.py` 生成 Origo 目标关键点。
4. 调用 `robot_retarget.py` 生成 Origo 根位姿和 21 个关节轨迹。
5. 将 Origo CSV 的四元数从 `xyzw` 转为 MuJoCo 使用的 `wxyz`，逐帧执行 Origo MJCF 前向运动学。
6. 按 Origo AMP 配置要求保留 12 个 body 的全局位姿与速度，输出 30 FPS `.npz`。
7. 对每个输出文件执行字段、形状、有限值、关节顺序和 body 顺序校验。

## 边界与验收

- 不修改 E1 源数据。
- 不沿用旧 EDU3 的重定向结果或旧的肘部后处理；Origo 关节零位补偿由当前 Origo 配置处理。
- 使用新 Origo MJCF 生成 body 数据，保证与 `origo-rl-mjlab` 的 `ORIGO_JOINT_NAMES` 和 `ORIGO_AMP_BODY_NAMES` 一致。
- 14 个输入动作均成功生成，且输出可由新 AMP `MotionLoader` 读取。
