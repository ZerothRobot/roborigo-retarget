# origo-retarget

**人体动作 → Origo 机器人动作的重定向流水线。**

把公开的人体动作数据集（SMPL-X / LAFAN1 / BVH）转换成 Origo 可以执行的
关节轨迹，供强化学习训练作为参考动作使用。

---

## 职责

| 做什么 | 边界（归属仓库） |
|---|---|
| 从人体动作源提取骨架关键点 | 强化学习训练 → `origo-rl-*` |
| 通过逆运动学映射到 Origo 关节空间 | 机器人模型定义 → `origo-description` |
| 处理脚部接触、缩放、关节限位补偿 | 策略部署 → `origo-deploy` |
| 输出标准化的关节轨迹数据集 | 动作数据保持单一副本 |

---

## 流水线三阶段

```
① Replay / 关键点提取
   SMPL-X (.npz) 或源机器人 (.csv) ──▶ 骨架关键点

② 重定向
   关键点 ──▶ 逆运动学（mink + MuJoCo）──▶ Origo 关节轨迹

③ 可视化
   并排播放一个或多个目标机器人，用于人工校验
```

---

## 依赖

| 依赖 | 用途 |
|---|---|
| [`origo-description`](../origo-description) | 关节定义、URDF/MJCF、限位 |
| [mink](https://github.com/kevinzakka/mink) | 基于 MuJoCo 的逆运动学求解 |
| [GMR](https://github.com/Yanjieze/GMR) | 重定向算法参考实现（MIT） |

**关节顺序与限位一律从 `origo-description` 读取。**

---

## 目录结构

```
origo-retarget/
├── README.md
├── pyproject.toml
├── config/
│   ├── robot/origo.yaml         # Origo 的重定向配置
│   └── skeleton/skeleton.yaml   # 骨架定义
├── scripts/
│   ├── smpl_replay.py           # 人体动作回放与关键点提取
│   ├── robot_retarget.py        # 核心重定向
│   └── multi_robot_visualize.py # 多机器人并排可视化
├── bash/                        # 一键流程脚本
├── asset/                       # 机器人模型（软链到 origo-description）
├── dataset/                     # 输入动作数据
└── output_data/                 # 输出关键点与关节轨迹
```

---

## 现状与计划

- [ ] 完善 Origo 的重定向配置 `config/robot/origo.yaml`
- [ ] 机器人资产统一依赖 `origo-description`
- [ ] 统一重定向配置格式，避免多套格式并存
- [ ] 动作数据版本化（与训练仓库共享同一份）

---

## 相关仓库

- [`origo-description`](../origo-description) — 机器人描述（**上游依赖**）
- [`origo-rl-mjlab`](../origo-rl-mjlab) — 消费本仓库的输出作为参考动作
- [`origo-rl-isaaclab`](../origo-rl-isaaclab) — 同上

---

## 许可证

Apache License 2.0。第三方组件见 [`../origo/THIRD_PARTY_NOTICES.md`](../origo/THIRD_PARTY_NOTICES.md)。
