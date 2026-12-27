# E029　同一组推扫射线上的微坑深度

[开发约束](../../protocols/E029_开发.md) · [正演](../../../05_算法代码/pit_forward/API.md) · [反演规则](../../../05_算法代码/pit_inverse/PLAN.md) · [A 的估计](A.md) · [B 的计分](B.md) · [分区主图](../../visuals/displacement/)

本条目索引八组公开模拟开发数据。使用实轨几何与太阳方向，未使用实测像元或测高。真实坑 P、同地面坐标等亮的伪装平面 M、普通平面 F 配对，宽度和中心已知。输入假设、反射律与深度读出都要随结果一起看。

| 问题 | 可核对的记录 |
|---|---|
| 模型是否更准 | [A 独立核算 R140](../../reviews/R140/)分开比较离散搜索和亚格点结果，也报换错反射律的代价。 |
| 收益来自哪里 | [切平面消融](../../../05_算法代码/pit_ablation/)给出分解、相反示例和每种实现的独立耗时。 |
| 另一对影像能否证明地形正确 | [B 独立核算 R141](../../reviews/R141/)包含全部离线重放、去重和同深度原位对照。 |
| 怎样横向比较 | [每组一行](trials.csv) · [汇总](summary.json) · [输入输出清单](manifest.json) · [两项主张](../../claims/C034.json)及[错位对照](../../claims/C035.json)。 |

## 换机核验

在项目根目录使用 py312，安装 [CPU 核验依赖](../../../05_算法代码/environments/cpu.txt)。先检查归档数据，通常不必下载轨道内核。

```powershell
conda run -n py312 python -B -X utf8 tools/lunar.py check --light
conda run -n py312 python -B -X utf8 tools/lunar.py reproduce E029
```

复算逐一核对 4,608 条 A、3,840 条 B、729 条比较摘要和 192 例消融的主方法深度，生成 8 个组级结果。期内先等权配对，最后各组等权。`*_mae_mm` 是绝对深度误差的均值，`*_gain_micro` 是相对零深度的影像均方误差减少乘 $10^6$。`*_wins` 与 `flat_bad` 等为条件数，不能当独立重复。`roles.evaluation` 是现有模式要求的计分纹理标识，仅表示这次索引重算的对象，`split=development`。A 和 B 的纹理相同，不能据此声称独立封闭验证。机器索引在计分后补录，原冻结时间以 [B 期预案](../../../05_算法代码/pit_inverse/B_PLAN.md)和两个阶段记录为准。

## 从射线重放

另备[已固定的相机内核](../../../04_月球数据/repeat_geometry/)和[相机依赖](../../../04_月球数据/repeat_projection/)，在当前会话提供 SpiceyPy。各输出子目录用未用过的字母数字名。数值库、CPU 与稀疏分解可能改变字节顺序或末位，散列不一致须保留原件，按 R141 区分数值差异与条件判定。

```powershell
$inv='05_算法代码/pit_inverse'
conda run -n py312 python -B -X utf8 "$inv/run.py" --folder newA --workers 2
conda run -n py312 python -B -X utf8 "$inv/collect.py" --folder newA
conda run -n py312 python -B -X utf8 "$inv/holdout.py" --folder newB --workers 2
conda run -n py312 python -B -X utf8 "$inv/compare.py" --folder newB
```

B 读出使用仓库中已固定的 A 表。严格重演须先通过 A 比对，不能用本机新结果覆盖归档。只有对照冻结后才能把新视图当成绩。所有脚本均不需要旧测高或私库。
