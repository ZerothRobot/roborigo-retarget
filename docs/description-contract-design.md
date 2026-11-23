# RoboRigo 描述契约接入设计

## 目标

重定向仓库的 RoboRigo 资产生成器和 Isaac Lab 配置不再另行维护关节力矩、速度、站立高度、初始姿态与 IMU 安装参数，统一读取 `roborigo-description`。

## 数据来源

- `config/joints.yaml` 提供关节名称、顺序、位置限位、轴、根 body 站立高度及训练初始姿态。
- `config/actuators.yaml` 提供电机型号、力矩与速度限制、增益、电枢惯量及动作缩放。
- `config/imu.yaml` 提供基于 URDF `base_link` 惯性原点的 IMU 位置、姿态和传感器名称。

生成器继续从 SolidWorks 导出 URDF 读取几何、质量和惯量；只将描述契约用于机器人语义参数及训练配置，并写入生成的资产清单。

## 验证

生成后运行现有资产验证工具，检查 URDF、MJCF、manifest 与描述契约中的关节顺序、ROM、轴、effort、velocity、电枢惯量、根高度和 IMU 数据一致。
