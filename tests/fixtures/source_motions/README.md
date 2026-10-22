# 动作源测试样本

测试样本只用于解析、重定向和诊断回归，**不对外分发**。逐文件来源与许可见
[`THIRD_PARTY_NOTICES.md`](../../../THIRD_PARTY_NOTICES.md) 第 2 节「测试样本」。

| 类型 | 文件 | 来源 | 许可证 / 状态 |
|---|---|---|---|
| BVH | `LAFAN/dance1_subject2.bvh` | `human-humanoid-tools-main/assets/motions/mimic/LAFAN/dance1_subject2.bvh` | LAFAN1 CC BY-NC-ND 4.0；仅限内部研究 |
| GLB | `GLB/cranberry.glb` | `human-humanoid-tools-main/assets/motions/mimic/GLB/cranberry.glb` | 动作资产许可未确认；仅限内部测试 |
| SMPL-X | `SMPLX/Form_1_stageii.npz` | 本仓库 `dataset/ACCAD/Form_1_stageii.npz` | AMASS / ACCAD，非商业研究 |
| 机器人 CSV | `robot/dance1_subject2_g1.csv` | 本仓库 `dataset/lafan1_g1/dance1_subject2.csv` | LAFAN1 CC BY-NC-ND 4.0；仅限内部研究 |

BVH 与 GLB 样本已复制到仓库，可直接用于解析、预览和重定向测试。文件 SHA-256：

- BVH：`4f15d0b1caac72f9e58745f5ab9183d7dc051dd6fcdc4e1bd90af128b8cfab4d`
- GLB：`95cd8d53f859dbe0410972c9fa85396c89e095bfe4ee3aa1ffadfeb680cafd21`

新增 fixture 必须在上表登记来源、许可证和是否可再分发；无法确认许可的样本应改为
下载脚本或合成样本。
