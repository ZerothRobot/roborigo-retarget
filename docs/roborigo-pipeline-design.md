# RoboRigo PartyMimic 动作库重定向设计

## 目标

使用 `origo-retarget` 的源动作回放、关键点提取和 Mink IK 管线，将 PartyMimic 的 G1 混合训练库及 Extreme 留出集重定向到 RoboRigo，并输出可由 PartyMimic 直接加载的 NPZ 数据。

## 模型关系与边界

Origo 与 RoboRigo 均为 21 个主动关节、22 个连杆的同构运动链，主动关节名称与拓扑一致，URDF 关节原点基本一致。RoboRigo 的质量属性、碰撞/视觉几何以及部分 effort、velocity 参数不同。当前 MJCF 使用完整 CAD 网格作为碰撞体；硬地面距离约束在低根高动作上会令样本 QP 无解，自碰撞也会产生不可行约束。因此本轮关闭 QP 碰撞约束，重定向后启用接触感知足底高度校正，且保留自碰撞限制作为已知局限。本方案复用 Origo 的关键点语义映射和 IK 约束作为初值，但使用 RoboRigo MJCF，重新核对关节限位、虚拟末端、足底接触点和可达性。不得把 Origo 模型输出标记为 RoboRigo。

输入为 PartyMimic G1 NPZ：根位姿来自 `body_pos_w[:, 0]`、`body_quat_w[:, 0]`，主动关节为 29 维 `joint_pos`，帧率来自 `fps`。CSV 适配必须根据 G1 MJCF 关节顺序显式校验，不假定现有 NPZ 的 body 顺序可直接映射。

输出 NPZ 包含 PartyMimic 加载器所需的 `fps`、根部 `body_pos_w` / `body_quat_w`、`joint_pos`，并附 `joint_names` 与完整 `qpos` 供审计。训练集与 Extreme 测试集分开输出，保留源动作映射及原始 split 清单。

## 模块边界

- `config/robot/roborigo.yaml`：RoboRigo 模型路径、复用的关键点映射、RoboRigo 接触几何及 IK 参数。
- `tools/migrate_g1_to_roborigo.py`：PartyMimic G1 NPZ 输入适配、逐片段编排现有 `robot_replay.py` / `robot_retarget.py`、RoboRigo FK 导出及逐文件校验。
- `tool/motion_metrics.py`：使用 RoboRigo MJCF 计算目标关键点残差、足底高度和关节限位，用于代表动作验收。
- 迁移脚本输出来源 manifest；Extreme split 清单由 PartyMimic 数据目录保留。

## 验收阶段

1. 模型验收：21 个主动关节名称和顺序、关节限位、跟踪 body、足底几何、虚拟手端点均与 RoboRigo MJCF 一致。
2. 样本试验：选择步行、舞蹈、跳跃、地面动作和上肢动作，检查重定向输出完整、有限值、无明显越限/脚底穿透，并人工检查回放。
3. 小批对照：对相同 G1 输入运行 HHT R2R 与本管线，以 RoboRigo FK 和相同指标评估。样本未通过则调整 RoboRigo 专属配置，不启动全库生产。
4. 全量生产：转换 10,675 条 G1 训练动作及 308 条 Extreme 留出动作；检查每个输入恰有一个非空输出、manifest 来源一一对应、测试 split 保持隔离、NPZ 字段/形状/fps/有限值/关节限位正确。

## 失败处理

逐片段记录来源、阶段、错误和输出路径；支持跳过已通过校验的结果并续跑。任何缺片、重复映射、无效值或限位验收失败均使批次返回非零状态，不发布为最终动作库。
