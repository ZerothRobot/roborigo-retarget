# RoboRigo 动作重定向流水线

把人体动捕数据（BVH）重定向到 RoboRigo 人形机器人（21 自由度），输出可直接用于
AMP / Mimic 训练的关节轨迹（npz，50 Hz），并附带一套标准指标评测。

重定向引擎使用 [FRDV](https://github.com/DARoSLab/FRDV)（MIT）。

---

## 1. 范围

本仓库包含：

| 内容 | 位置 |
|---|---|
| 重定向与后处理流水线 | `tools/` |
| CMU 子集清单、参考统计与质检明细 | `data/cmu/` |
| 机器人配置 | `config/robot/roborigo.yaml` |
| 设计、指标与工具说明 | `docs/` |

本仓库不包含：

| 内容 | 说明 |
|---|---|
| 动作数据（`data/cmu/*/*.npz`） | 由使用者自行生成，步骤见第 4 节 |
| 机器人模型（URDF / MJCF / 网格） | 由独立仓库维护，见第 3 节 |

---

## 2. 安装

```bash
python -m venv .venv
. .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install "frdv @ git+https://github.com/DARoSLab/FRDV.git"
```

`mujoco` 需要可用的 GL 上下文；无显卡时 Linux 下可设 `MUJOCO_GL=osmesa`，
Windows 使用 WGL。

---

## 3. 机器人模型

模型不随本仓库分发。解析顺序以描述仓库的 `assets/URDF_v2.2` 为先，其次是指定的 MJCF：

```bash
# 方式一：直接给 MJCF
export ROBORIGO_MJCF=/path/to/roborigo.xml        # Windows: set ROBORIGO_MJCF=...

# 方式二：给资产目录（内含 roborigo/mjcf/roborigo.xml）
export ROBORIGO_ASSET_ROOT=/path/to/assets

# 方式三：安装描述包（提供资产路径）
pip install "roborigo-description @ git+https://github.com/ZerothRobot/roborigo-description.git"
```

解析结果缓存在 `output/model/`，已在 `.gitignore` 中。加载时会：

- 把 `meshdir` 改为绝对路径
- 校验存在自由基座（`nq=28`）
- 质量、惯量与关节限位取自所用模型，加载时不做换算
- 若提供的是 URDF，会转成带自由基座的 MJCF 后使用

细节见 [docs/model-zh.md](docs/model-zh.md)。

---

## 4. 数据集

### 4.1 规模

`data/cmu/dataset.json` 记录参考构建的统计：

| 池 | 段数 | 帧率 | 帧数 | 时长 | 中位片段 | 清单 |
|---|---:|---:|---:|---:|---:|---|
| 移动 | 267 | 50 Hz | 192,050 | 1.067 h | 7.46 s | `data/cmu/manifests/locomotion_manifest.json` |
| 舞蹈/特技/交互 | 111 | 50 Hz | 66,462 | 0.369 h | 4.66 s | `data/cmu/manifests/stunt_manifest.json` |
| 合计 | 378 | 50 Hz | 258,512 | 1.436 h | — | — |

子集依据：

- 移动池取 DeepMind `dm_control` 的命名子集（`LOCOMOTION_SMALL` + `RUN_JUMP_TINY` + `GET_UP`）
- 舞蹈/特技/交互池按 CMU 官方受试者类别挑选
- 只使用 BVH 源

### 4.2 生成步骤

源数据取自 CMU Graphics Lab Motion Capture Database（<http://mocap.cs.cmu.edu/>），
需要 BVH 版本，目录结构为 `<CMU_ROOT>/bvh/*.bvh`：

```bash
export CMU_ROOT=/path/to/cmu-mocap      # Windows: set CMU_ROOT=D:\cmu-mocap
```

```bash
# 1) 重定向（清单已随仓库提供）
python tools/cmu_frdv.py --list data/cmu/manifests/locomotion_manifest.json --out out/loco_raw
python tools/cmu_frdv.py --list data/cmu/manifests/stunt_manifest.json      --out out/stunt_raw

# 2) 接触锁定：接触段的脚水平位置锚定到触地首帧
python tools/contact_lock.py --src out/loco_raw --dst out/loco_lk --workers 8 --anchor first

# 3) 逐帧贴地：滑动窗口最小值，窗口 3 帧
python tools/ground_lock.py out/loco_lk out/loco_final

# 4) 帧率归一化
python tools/resample_fps.py out/loco_final data/cmu/locomotion --fps 50

# 5) 指标评测
python tools/eval_standard.py data/cmu/locomotion --json out/eval_loco.json
```

单位换算：CMU BVH 原始值 × 0.056444 = 米（髋高约 17.9 → 1.01 m）。

### 4.3 输出格式

| 键 | 形状 | 说明 |
|---|---|---|
| `fps` | 标量 | 50 |
| `joint_pos` / `joint_vel` | (T, 21) | 关节角 / 角速度 |
| `body_pos_w` | (T, 12, 3) | 世界坐标，`[:,0,:]` 为 `base_link` |
| `body_quat_w` | (T, 12, 4) | wxyz |
| `body_lin_vel_w` / `body_ang_vel_w` | (T, 12, 3) | |
| `joint_names` / `body_names` | (21,) / (12,) | 顺序与训练侧 `DOF` 一致 |

---

## 5. 指标

参考构建的指标中位数（口径见 [docs/standard-metrics-eval-zh.md](docs/standard-metrics-eval-zh.md)）：

| 指标 | 移动 | 舞蹈/特技/交互 | 阈值 |
|---|---:|---:|---:|
| 脚滑（m/s） | 0.066 | 0.019 | ≤ 0.20 |
| 踩实率（脚底 ±2 mm） | 84.8% | 94.5% | ≥ 80% |
| 穿地（< −5 mm） | 0.0% | 0.0% | ≤ 1% |
| 关节超限 | 0.0% | 0.0% | ≤ 0.5% |
| 自碰撞 | 0.8% | 0.7% | ≤ 2% |
| 关节加速度 p95（rad/s²） | 28.8 | 39.2 | ≤ 400 |
| 根 jerk p95（m/s³） | 409 | 635 | ≤ 3000 |

---

## 6. 工具

`tools/` 下 19 个脚本，均可 `--help`。

| 分组 | 脚本 | 作用 |
|---|---|---|
| 重定向 | `frdv_batch.py` | FRDV 驱动（通用 BVH 数据集） |
| | `cmu_frdv.py` | CMU BVH 专用，自动重采样到 50 Hz |
| | `frdv_register.py` | 用 FRDV 从 MJCF 生成机器人配置 |
| | `robot_model.py` | 模型解析（含质量与自由基座处理） |
| 子集 | `cmu_dmcontrol_subset.py` | 解析 dm_control 的命名子集 |
| | `cmu_subjects.py` | 列出受试者类别与本地可用片段数 |
| | `cmu_subset.py` | 按受试者类别筛选四个池 |
| | `cmu_dsi_subset.py` | 舞蹈 / 特技 / 交互候选清单 |
| | `cmu_common.py` | 公共部分（路径查找、清单写出） |
| 后处理 | `contact_lock.py` | 脚水平位置接触锁定 |
| | `ground_lock.py` | 逐帧贴地 |
| | `resample_fps.py` | 帧率归一化 |
| 质检 | `eval_standard.py` | 五组标准指标 |
| | `check_foot_pose.py` | 脚掌倾角、平贴率、水平滑移 |
| | `measure_sole_exact.py` | 脚底网格真实顶点最低点 |
| | `sweep_ground_params.py` | 贴地窗口参数扫描 |
| | `verify_repo.py` | 仓库结构与数据自检 |
| 可视化 | `video.py` | 视频写入（NVENC 优先，x264 回退） |
| | `rebuild_master.py` | 逐段视频合成合集与总览图 |

---

## 7. 设计要点

1. **目标生成**：FRDV 位置跟踪 + `scale.mode: limbs` 逐段比例缩放，
   每脚 4 个角点（`foot_points`），自带防穿地。
2. **肘关节**：机器人配置中的腕目标沿前臂偏移 0.15 m 作为力臂，
   使手臂链的位置约束数覆盖 4 个自由度。
3. **接触与贴地**：FRDV 之上追加 `contact_lock` 与 `ground_lock` 两步后处理，
   分别处理水平接触位置与垂直贴地。
4. **大腿 roll 限位**：所用 MJCF 中为 ±0.22 rad，与碰撞几何一致。

---

## 8. 目录结构

```
README.md  LICENSE  THIRD_PARTY_NOTICES.md  CONTRIBUTING.md
SECURITY.md  CITATION.cff  requirements.txt  .gitignore
config/robot/roborigo.yaml
data/cmu/
  locomotion/          移动池输出目录（空，需自行生成）
  stunt/               特技池输出目录（空，需自行生成）
  manifests/           子集清单与参考质检明细
  dataset.json         参考构建的统计
  README.md            数据获取与生成说明
docs/                  索引与技术文档
tools/                 流水线脚本
```

---

## 9. 许可与引用

- 本仓库代码：MIT，见 [LICENSE](LICENSE)
- 第三方组件与数据：见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)

```bibtex
@software{frdv,
  title  = {FRDV: Fast and Robust Retargeting with Dynamics Validation},
  author = {DARoSLab},
  url    = {https://github.com/DARoSLab/FRDV},
  note   = {MIT License}
}
```

CMU 数据引用：CMU Graphics Lab Motion Capture Database, <http://mocap.cs.cmu.edu/>。
