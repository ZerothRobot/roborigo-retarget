# CMU 通用子集（dm_control 命名子集）· RoboRigo 重定向

> 本文档只描述 CMU MoCap 重定向流水线与结果。文中出现 LAFAN1 / AMASS /
> 100STYLE / ACCAD / BONES-SEED 等名称时，仅用于说明方法验证过程中的对照实验，
> 这些数据均未包含在本仓库，也未随本仓库分发，其许可各不相同（多为非商用）。
> 本仓库的正式数据与指标只针对 CMU。

日期：2026-12-06。

## 一、子集依据

CMU 全量 2435 段里大量是社交、育儿、乐器、球类、游泳等，对人形机器人 Mimic 训练无用或有害
（无腿动作、多人重叠、道具依赖）。业界最接近「公认可直接调用」的 CMU 子集是
DeepMind dm_control 在 `locomotion/tasks/reference_pose/cmu_subsets.py` 里定义的五个
`ClipCollection`：

| 子集 | 段数 | 说明 |
|---|---:|---|
| `LOCOMOTION_SMALL` | 316 | 约 40 分钟的多样化移动行为 |
| `RUN_JUMP_TINY` | 50 | 跑、跳 |
| `GET_UP` | 7 | 从地面起身 |
| `WALK_TINY` | 36 | 纯行走 |
| `ALL` | 316 | 同 `LOCOMOTION_SMALL` |

本数据集采用 `LOCOMOTION_SMALL` + `RUN_JUMP_TINY` + `GET_UP` 去重，
再剔除手臂数据缺失导致肘关节无法求解的片段。

## 二、组成

| 分组 | 段数 |
|---|---:|
| `LOCOMOTION_SMALL` | 275 |
| `RUN_JUMP_TINY` | 14 |
| `GET_UP` | 7 |
| 合计 | 296 |

| 源格式 | 段数 |
|---|---:|
| BVH（cgspeed 转换版） | 267 |
| AMC（ASF+AMC 直接 FK） | 29 |

## 三、路径

```
<repo>
```

| 内容 | 路径 |
|---|---|
| 数据集（296 个 npz） | `...\commercial\cmu_final\` |
| 子集清单 | `...\commercial\cmu_subset_final.json` |
| dm_control 原始子集解析结果 | `...\commercial\cmu_dmcontrol_subset.json` |
| 视频（267 个 mp4） | `...\output_data\videos\cmu\` |
| 合集 | `...\output_data\videos\cmu_合集.mp4`（172.3 MB） |
| 总览 | `...\output_data\videos\cmu_总览.png` |

## 四、规模

| 项 | 值 |
|---|---|
| 片段数 | 296 |
| 总帧数 | 250,897 |
| 总时长 | 1.39 小时（50 Hz） |

## 五、质量指标

| 指标 | 值 |
|---|---|
| 脚底 p5 | 0.000 m |
| 脚底 p50 | +3 mm |
| 穿地帧（< −1 cm） | 0% |
| 悬空帧（> 2 cm） | 8.2% 中位（跑跳的真实腾空） |
| 支撑相占比 | 85.0% 中位 |
| 肘活动范围 | 中位 1.19 rad，最小 0.11 |
| 膝活动范围 | 中位 1.27 rad |

## 六、被剔除的 41 段

原始 337 段里有 41 段被剔除，原因分两类：

1. AMC 片段的手腕骨骼缺失（如受试者 105、127、128、69、75、78 的部分 trial）。
   手臂链 4 个自由度只有肩、肘两个位置约束时，肘关节落在零空间被正则压到限位，
   实测肘活动范围 < 0.10 rad。按「缺数据直接跳过」处理。
2. 其余为同一批次的连带剔除（`91_39/41/43/44/48/52` 等）。

已剔除名单见 `cmu_subset_final.json` 与 `cmu_dmcontrol_subset.json` 的差集。

## 七、与 LAFAN1 40 条的差异

| | LAFAN1 40 | CMU 296 |
|---|---|---|
| 时长 | 1.47 h | 1.39 h |
| 移动 | walk/run/sprint | walk/run/turn/障碍/变步长台阶/潜行受伤 |
| 特技 | jumps1、fight1 | 跑跳闪避、翻滚（`127`/`128`）、起身（`140`） |
| 风格 | 街舞/现代舞 | 无舞蹈，以功能动作为主 |
| 交互 | 无 | 无（交互类未纳入本子集） |

两者互补：LAFAN1 补舞蹈与风格，CMU 补地形、障碍、闪避翻滚。

## 八、复现

```powershell
$r  = "<repo>
$py = "python"<repo>

# 1) 解析 dm_control 命名子集
& $py "$r\tools\cmu_dmcontrol_subset.py"

# 2) 重定向（BVH 与 AMC 同一条 FRDV 路径）
& $py "$r\tools\cmu_frdv.py" --list "$r\output_data\commercial\cmu_subset_final.json" `
                             --out "$r\output_data\commercial\cmu_337"

# 3) 逐帧贴地
& $py "$r\tools\ground_lock.py" "$r\output_data\commercial\cmu_337" `
                                "$r\output_data\commercial\cmu_final"
```

## 九、实现要点

1. AMC 直连：FRDV 不原生支持 AMC。本实现用 ASF+AMC 做 FK，直接构造 FRDV 的
   `Motion`（`names/positions/fps`），跳过 BVH 转换。单位换算 0.056444（已用 711 个
   「同片段既有 AMC 又有 cgspeed BVH」的样本标定）。
2. BVH 单位：cgspeed CMU BVH 的髋高约 17.87（不是厘米的 97），
   换算系数同为 0.056444，不是 0.01。渲染叠加人体骨架时用错单位会让骨架小 5.6 倍。
3. FRDV 边界 bug：`sqp.py::_to_local` 在 `lin.row_ids` 为空时用 `-1` 索引空数组，
   24 段因此崩溃。已在本机安装的 `frdv` 副本中打补丁（原文件备份 `sqp.py.bak`）。
4. 肘关节：机器人配置里腕目标带 0.15 m 沿前臂偏移作为力臂，否则手臂链欠定、肘恒为 0。

## 十、已知限制

1. 未包含交互类（受试者 18/19/22/23 的握手、拉扯、争吵）与特技类
   （49 体操、88/89/90 杂技、118 跳跃）——dm_control 子集本身不含这些，
   需要的话可从 `cmu_subset.json`（649 段按类别筛的版本）里另取。
2. 29 段 AMC-only 片段没有对照视频（缺人体 BVH 叠加），数据本身完整。
3. 部分受试者身高未逐个标定，统一按 1.75 m。
