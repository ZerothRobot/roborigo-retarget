# 重定向结果 Web 可视化设计

## 目标

为重定向后的机器人动作提供浏览器三维回放，并让 NaN、关节越限和定量指标与帧关联。

## 职责边界

| 层 | 归属 | 内容 |
|---|---|---|
| 动作读取 | `roborigo-retarget` | CSV/NPZ 布局、关节顺序、fps、机器人识别 |
| 指标与校验 | `roborigo-retarget` | 足底、IK 残差、NaN、关节越限的口径 |
| 预览 payload | `roborigo-retarget` | 帧、root 位姿、关节角、limit、issue、metrics |
| 任务编排 | `roborigo-retarget` | replay → retarget → metrics → report.json |
| HTTP 服务 | `roborigo-pipeline` | `/api/motion/playback`、任务状态与报告 |
| 三维渲染 | `roborigo-pipeline` | Three.js 播放器、时间轴、图层、指标面板 |

`roborigo-retarget` 不启动 HTTP 服务；`roborigo-pipeline` 不实现 CSV 关节顺序或指标口径。

## 公开入口

```text
scripts/retarget_task.py     # 无头重定向任务
scripts/preview_payload.py   # Web 三维回放 payload
```

## Payload 契约

```json
{
  "schema_version": "1.1",
  "kind": "roborigo_retarget_preview",
  "motion": "output_data/robot_motion/walk_roborigo.csv",
  "robot": "roborigo",
  "fps": 30.0,
  "joint_names": ["left_thigh_pitch_joint", "..."],
  "joint_limits": {"left_thigh_pitch_joint": {"lower": -1.2, "upper": 1.2}},
  "frame_count": 3945,
  "sampled_count": 7347,
  "sample_step": 4,
  "duration_seconds": 131.5,
  "frames": [
    {"index": 0, "root_pos": [0, 0, 0.37], "root_quat": [0, 0, 0, 1], "joints": [0.0]}
  ],
  "issues": {
    "nan_frames": [],
    "limit_violations": [],
    "limit_violation_count": 0,
    "issue_frames": []
  },
  "metrics": {},
  "source": {
    "keypoints": "output_data/keypoints/roborigo/walk_roborigo_keypoints.pkl",
    "names": ["hips_mean", "left_hip", "..."],
    "contact_names": ["left_foot_end", "..."],
    "contact_states": [[true, false]],
    "frames": [{"index": 0, "positions": [[0, 0, 0.9]]}]
  }
}
```

约束：

- `frames[].index` 是原始 CSV 行号；默认输出全部帧，时间轴与原始 CSV 一一对应；
- `root_quat` 为 `xyzw`，与重定向 CSV 一致；
- 根位移在播放器中按相对首帧处理，避免模型默认站立高度被重复叠加；
- 默认 `--max-frames 0`，输出全部帧；只有显式传入正数时才按 `ceil(frame_count / max_frames)` 采样，采样仅影响浏览器传输与渲染，不修改 CSV；
- `metrics` 可选，来自 `tool/motion_metrics.py --json`；
- `source` 可选，来自重定向关键点 PKL；当前渲染 19 个关键点的骨架，暂不加载完整源机器人网格。工作台只接受 `roborigo-retarget/output_data/keypoints` 下的本地生成文件。

## 工作流接入

1. 重定向任务在 `report.json` 中写入 `motion_csv`、`target_model`、`fps`、`metrics_path`；
2. 工作台调用 `GET /api/motion/playback`，由 `preview_payload.py` 生成 payload；
3. 模型查看器加载 `target_model`，播放器按 `joint_names` 绑定关节；
4. 时间轴、播放速度、逐帧和异常帧跳转由工作台实现。

## 非目标

- 不在本轮实现源机器人完整网格回放，只提供关键点骨架叠加；
- 不在本轮实现 GLB 导出、标定和资产库；
- 不在本轮支持 NPZ 重定向结果的三维回放；
- 不修改 IK、接触锁定、关节限位或缩放逻辑。

## 验收

- 选择已生成的重定向 CSV，可以在工作台看到三维动作；
- 时间轴、播放/暂停、速度、逐帧和回起点可用；
- 关节滑条随播放更新；
- 显示原始帧数、显示帧数、时长、NaN 帧、越限计数和可用指标；
- 异常帧可点击跳转；
- 存在关键点 PKL 时叠加源骨架，并可单独显示/隐藏；
- 不启动 Viser，不依赖训练环境。
