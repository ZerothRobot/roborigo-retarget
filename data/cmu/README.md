# CMU 动作数据：获取与生成

## 为什么本目录没有 npz

重定向后的动作数据受 CMU MoCap 的许可条款约束：

- 免费用于所有研究项目与商业产品；
- 但不得转售，也不得作为数据集本身再分发。

因此仓库只提供转换代码 + 子集清单 + 统计指标，`.npz` 由使用者自行生成。
`data/cmu/locomotion/*.npz` 与 `data/cmu/stunt/*.npz` 已列入 `.gitignore`。

## 目录内容

| 路径 | 内容 |
|---|---|
| `locomotion/` | 移动池输出目录（**空**，需自行生成 267 段） |
| `stunt/` | 舞蹈/特技/交互池输出目录（**空**，需自行生成 111 段） |
| `manifests/locomotion_manifest.json` | 移动池清单，267 条，含 `clip` / `group` / `subject` |
| `manifests/stunt_manifest.json` | 特技池清单，111 条 |
| `manifests/dmcontrol_subsets.json` | 从 `dm_control` 解析出的五个命名子集原始清单 |
| `manifests/category_subsets_448.json` | 按受试者类别筛的 448 段候选（含舞蹈/体操/武术） |
| `manifests/dsi_candidates_448.json` | 舞蹈/特技/交互的 448 段候选 |
| `manifests/eval_50_*.json` | 参考构建的逐段质检明细 |
| `dataset.json` | 参考构建的统计（段数、帧率、时长、速度、指标） |

## 参考构建的统计

| 池 | 段数 | 帧率 | 总帧 | 时长 | 中位片段 |
|---|---:|---:|---:|---:|---:|
| locomotion | 267 | 50 Hz | 192,050 | 1.067 h | 7.46 s |
| stunt | 111 | 50 Hz | 66,462 | 0.37 h | — |
| 合计 | 378 | 50 Hz | 258,512 | 1.44 h | |

最长片段 `38_04`（143.86 s）。详细数字见 `dataset.json`。

## 生成步骤

### 1. 取源数据

CMU Graphics Lab Motion Capture Database：<http://mocap.cs.cmu.edu/>

需要 BVH 版本（cgspeed 转换版，髋高约 17.9 个原始单位）。
目录结构：

```
<CMU_ROOT>/bvh/01_01.bvh
<CMU_ROOT>/bvh/01_02.bvh
...
```

`export CMU_ROOT=/path/to/cmu-mocap`

### 2. 复核清单

清单已随仓库提供，一般无需重新生成。若要自己算：

```bash
python tools/cmu_dmcontrol_subset.py       # 需要本机有 dm_control 源码
python tools/cmu_subjects.py               # 列出受试者类别
python tools/cmu_dsi_subset.py             # 舞蹈/特技/交互
```

这三个脚本需要 `trials.json`（CMU 官网的试验清单，含受试者类别描述）。
它不是数据包的一部分，用 `--trials` 指定，或放在 `CMU_ROOT/trials.json`。

### 3. 重定向

```bash
python tools/cmu_frdv.py --list data/cmu/manifests/locomotion_manifest.json \
                        --out out/loco_raw --fps 50
python tools/cmu_frdv.py --list data/cmu/manifests/stunt_manifest.json \
                        --out out/stunt_raw --fps 50
```

### 4. 后处理

```bash
python tools/contact_lock.py --src out/loco_raw --dst out/loco_lk --workers 8 --anchor first
python tools/ground_lock.py out/loco_lk out/loco_final
```

### 5. 帧率与质检

```bash
python tools/resample_fps.py out/loco_final data/cmu/locomotion --fps 50
python tools/eval_standard.py data/cmu/locomotion --json out/eval_loco.json
```

## 单位与帧率（容易搞错的地方）

| 项 | 值 | 说明 |
|---|---|---|
| CMU BVH 单位换算 | × 0.056444 | 原始值 → 米。髋高约 17.9 → 1.01 m。不是 0.01 |
| LAFAN1 BVH 单位换算 | × 0.01 | 对照用；LAFAN1 髋高约 91.9 |
| 输出帧率 | 50 Hz | 训练侧 `SIM_DT=0.005 × DECIMATION=4 = 0.02 s` |
| CMU 源帧率 | 60 或 120 Hz | `cmu_frdv.py` 会自动重采样到 50 Hz |

用错单位会让人体骨架小 5.6 倍，选项中会明显看出来但数值指标不易察觉。
