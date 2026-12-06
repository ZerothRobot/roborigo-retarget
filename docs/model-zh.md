# 机器人模型的取用方式

## 来源

模型不随本仓库分发。`tools/robot_model.py` 按以下顺序解析：

1. 环境变量 `ROBORIGO_MJCF`
2. 环境变量 `ROBORIGO_ASSET_ROOT`
3. 已安装的 `roborigo_description` 包（`paths.get_mjcf_path()`）
4. 本地常见目录

解析结果写入 `output/model/`（已在 `.gitignore` 中），加载时把 `meshdir`
改为路径，并校验存在自由基座（`nq=28`）。

## 质量与惯量

质量、惯量与关节限位均取自所用模型，加载时不做换算。

若提供的是 URDF，会先用 MuJoCo 转成 MJCF，并给根刚体加自由基座，
再从缓存目录加载。转换结果写入 `output/model/`。
## 与上游版本的比对

以 URDF 文本逐关节核对，`URDF_v2.2` 与本项目此前重定向所用的训练侧模型
在关节限位上无差异（21 个关节，0 处不同）。

`assets/URDF_v0` 是旧版，其膝限位 1.2217 rad、肘限位 [0, 1.5708]，
与上述两者不同。此前一度按 v0 的数值做过比对，相关结论已作废。

## 大腿 roll 限位

训练侧 MJCF 的 `left/right_thigh_roll` 限位为 ±0.22 rad。原限位比碰撞网格
的几何极限宽约 0.09 rad，roll 推到限位时大腿与 `base_link` 穿透约 2.5 mm；
收窄后该穿透消失。此修正已包含在所用的 MJCF 中。

如需临时收窄其他模型的限位，可设 `ROBORIGO_TIGHTEN_THIGH_ROLL=1`。
