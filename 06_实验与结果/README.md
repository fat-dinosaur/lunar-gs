# 实验与结果

**固定照片开发回放**　在仓库根的 py312 环境中运行下列命令，输出目录须全新。公开表可复核汇总与判定，不能替代逐点计分。

| 实验 | 复算入口 | 判读 |
|---|---|---|
| [E075 同像场配对](records/E075/) | `python tools/lunar.py reproduce E075 --out local/check75` | 训练形状通过保序中点比较，推翻主负预报，未胜过所有简单对手。[C080](claims/C080.json) · [验收](audits/E075/INTEGRATION.md) |
| [E076 完整场重定位](records/E076/) | `python tools/lunar.py reproduce E076 --out local/check76` | 初期细节改善未兼顾主域，后续未稳定通过。[C081](claims/C081.json) · [验收](audits/E076/INTEGRATION.md) |
| [E077 遮挡冲突](records/E077/) | `python tools/lunar.py reproduce E077 --out local/check77` | 联合多留动作，未通过重复保护。[C082](claims/C082.json) · [验收](audits/E077/INTEGRATION.md) |
| [E080 完整新增复核](records/E080/) | `python tools/lunar.py reproduce E080 --out local/check80` | 独立封存，回放只复算公开汇总。guard 末态胜过无保护 joint，未通过双 keep 与 ncc 的联合保护和波动门。[C083](claims/C083.json) · [验收](audits/E080/INTEGRATION.md) |

**[E078 选锚前技术中止](audits/E078/INTEGRATION.md)**　旧核事件超过预设上限，未产生选择锁、训练或评分。仅用 `python tools/lunar.py report` 或 `check --light` 验回执，禁止将缺失结果解读为零新增。

**[E079 选择后复核中止](audits/E079/INTEGRATION.md)**　`report` 和 `check --light` 分别核验两个中止记录。E079 已封存选择，重读到 `joint` 时组合判据失败，具体失败项未记录。无训练许可或成绩，`run` 与 `reproduce` 均拒绝。

**[E074 冻结场配对](records/E074/)** 使用 T11 A_30 固定双目开发对。联合判据未通过。可在仓库根用 py312 运行 `python tools/lunar.py reproduce E074 --out local/check74` 到全新目录，再用 `python tools/lunar.py report` 核对 [C079](claims/C079.json)。[接入验收](audits/E074/INTEGRATION.md) 说明如何从公开表重建判定，以及哪些逐点量需要原始材料。

**[R230](reviews/R230/) 是 v0.13 之后的配对核验。** 只锁零跨轴平移，R229 中仍错的 36 例全部改为真面第一、全部拒判。整段参数上[误差比下界](reviews/R230/CERTIFICATE.md)为 0.520470，原门不超过 0.5。仅限已披露的合成条件。

**[v0.13](../00_项目管理/里程碑/v0.13.md) 阶段记录。** 真实开发区的 [E039](records/E039/) 联合排除跨窗像元复用，[E040](records/E040/) 检查首景平移下的亮差。[R210](reviews/R210/) 给出人工成像中两组观测的可辨与不可辨条件。[R229](reviews/R229/) 重拟合 48 个已知合成错例。锁定真实反射律后仍有 36 项误判，另 12 项拒绝。

[v0.12](../00_项目管理/里程碑/v0.12.md) 的真实 A 期同窗开发从 [E032](records/E032/) 拒判，经 [E033](records/E033/) 地址复用、[E034](records/E034/) 共享偏移、[E036](records/E036/) 形状比较到 [E038](records/E038/) 冻结后额外位置检查。[E035](records/E035/) 为白高斯模拟，[E037](records/E037/) 为已知真形的扫描模拟。[R184](reviews/R184/) 另核人工反号例，[R185](reviews/R185/) 检查 E037 的计数与错配边界。中间版本见 [v0.10](../00_项目管理/里程碑/v0.10.md)、[v0.11](../00_项目管理/里程碑/v0.11.md)。

早期记录见 [E026 全数据更新和局部衰减](records/E026/)、[E025 噪声不确定时的起伏恢复](records/E025/)、[E024 相同外观的坑丘](replication/E024/RESULTS.md)、[E023 有限窗理论](../01_基础知识/sampling_manuscript/)和 [E022 外区实测](records/E022/)。其余按 [项目索引](../PROJECT.yaml) 和 [记录目录](records/) 查找。下表保留早期实验登记时间的状态。

先读[研究约定](protocols/E000-E001_研究约定.md)和[统计分析方案](protocols/统计分析方案.md)。下表的记录关联配置、原始统计、复查与论文图表。核心结果只在有明确测量对象时比较。

| 编号 | 状态 | 主要变量 | 对照条件 | 结论 |
|---|---|---|---|---|
| E000 | 复核通过 | 同一外观两种地形 | 已知模板的理想判别 | [判错率与适用范围](records/E000/README.md) |
| E001 | 首轮已归档 | 期望、中位和最大权重 | 同一高斯场，额外比较平面扫描和零平面 | [测深失败与有效范围](records/E001/README.md) · [大修意见](reviews/R001/README.md) |
| E002 | 重跑通过 | 真实月面局部重建 | 单独报告光度、原生格点偏差和邻域差 | [真实双目与同源产品](records/E002/README.md) |
| E003 | 联合检验未通过 | 粗糙地表与同貌对照 | 固定立体初始化与表面读出 | [32 个地形块的取舍](records/E003/README.md) · [独立复算](reviews/R007/README.md) |
| E004 | 重跑通过 | 25 个真实开发地块 | 原生亮度、遮挡、错行对照与同源格网 | [观测与适用范围](records/E004/README.md) |
| E005 | 未达到测高准入 | 跨仪器测高 | 足迹、地理分带、历史暴露和整轨权限 | [634 个位置](records/E005/README.md) · [独立射线复核](reviews/R011/README.md) |
| E006 | 方案已锁定 | 128 个新地形块 | 真坑、同貌伪坑与背景三者的六类高差误差 | [联合检验和尾部风险](protocols/E006_实施.md) |
| E007 | 几何准备 | 远侧两幅 NAC 加辉夜号三日测轨 | 人工调参和外部高程必须与正式影像预测隔离 | [选址](../04_月球数据/lalt_sites/README.md) · [封存](../04_月球数据/lalt_images/README.md) |
| E008 | 已冻结候选位置 | 月球车二区双右影像与 LOLA | 8 轨、219 块、696 条同帧差分 | [选点与权重](../04_月球数据/lunokhod_sites/README.md) · [逐站几何](../04_月球数据/lunokhod_orbit/README.md) |
| E009 | 准备确认性检验 | 同初值高斯与反查 | 固定计算步骤与支持的 40 个未见模拟地形 | [四因素开发诊断](../02_高斯泼溅学习/factorial/README.md) |

运行前复制 [实验记录模板](实验记录模板.md)，按编号命名。记录表、配置、轻量统计放在本目录。权重和完整输出放在 `local/04_训练输出/实验编号/`，避免覆盖旧运行。

仅在有对应参考、单位、坐标、掩膜和复算依据时填写结果。报告错误或无效区域，以及将它们排除后对覆盖率的影响。
