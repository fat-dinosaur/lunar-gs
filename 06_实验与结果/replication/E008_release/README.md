# E008　先封存地形，再领取站内相对高程

[协议](../../protocols/E008_实施.md) · [主结果](../../records/E008/README.md) · [独立验收](../../reviews/R025/OPINION.md) · [数据与脚本](../../../05_算法代码/laser_pairs/score_public.py)

| 环节 | 不可替代的证据 |
|---|---|
| 影像封存 | 公开版本 [599dc11](https://github.com/fat-dinosaur/lunar-gs/commit/599dc1194a350ab30783f62604551a3e362f438e) 含 219 个单站回执和[预测索引](../E008_predictions/prediction.json)，不含真实测高值 |
| 独立验收 | 314d090 第一次审查。审阅缺边、歧义和冲突后，5d4fd41 对相同提交、438 份数组包与回执重新验算签收。验收不保证地形真实 |
| 人工演练 | [70506da](https://github.com/fat-dinosaur/lunar-gs/commit/70506dada75de8f5e7541480a45042a0a0e9ff2d) 已在交付前推到主分支，含全缺失和全部许可点有读数两例。各有 2,579 条边 |
| 一次登记 | [已用回执](claim.json)和同内容本机独占文件先于读取。每个预登记窗口核对整段散列，限于命名身份字段与许可半径。已用即不可再次登记。由项目本机执行，非第三方公证 |
| 结果 | [ddd574c](https://github.com/fat-dinosaur/lunar-gs/commit/ddd574cefe2c471abd41d20db03b8ff86767d753) 首次提交[相对量](relative.json)、[首次汇总](first_summary.json)与[释放清单](release.json)。清单 SHA-256 为 `486ac2fddc1e6ca7ed7700c2973b470858f3c773816ff1997d32f0736562f116` |

## 如何复核

完整克隆项目并按[运行说明](../../../05_算法代码/README.md)准备 py312，从项目根运行 `tools/lunar.py reproduce E008 --out local/replay_E008`。使用一个尚不存在的输出目录。公开回执、相对表和已登记源码足以复算误差、缺失、分组、通道与闭环敏感性，不需要重新访问传感器。首轮复算覆盖 328 项输入，首份汇总逐字节一致。再次复算逐行及汇总均通过。位置压力 SP01 [单独复核](../E008_effect/README.md)，需要已封存的本地预测盘表。

未在此包发布原始影像、完整轨道、绝对半径或站高。每站从有效 RADIUS 读数中减去该站第一项有效值，保留整数毫米。逐一验证同站高差在变换前后相同。不同站的零点互不通用，切勿将两站相对量直接相减。964 个许可读数均有效，其余 281 个预测失败、21 个支持不足，未领取高度。登记范围和缺失理由可由公开回执重建。脚本没有替代测高来源。

## 数据致谢与更改

NASA LRO Lunar Orbiter Laser Altimeter（LOLA）RDR，LRO-L-LOLA-3-RDR-V1.0，数据产品与使用说明见 [DOI](https://doi.org/10.17189/1520652)、[PDS Geosciences Node](https://pds-geosciences.wustl.edu/faq.html) 和[具体版本清单](../../../04_月球数据/lunokhod_rdr/products.csv)。感谢 NASA、LRO、LOLA、LROC 团队以及 PDS。影像为 [LROC NAC CDR](../../../04_月球数据/lunokhod_images/README.md)，已执行选区、几何投影、地形估计、有限圆盘读出、允许点筛选和站内差分。派生量和结论由本项目产生，不代表仪器团队意见。
