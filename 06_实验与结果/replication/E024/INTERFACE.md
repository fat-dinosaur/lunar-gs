# E024　共享平移确认，实施前接口

在 047bce4 上先登记接口。已知 [R068 的事后结果](../../reviews/R068/README.md)。本目录负责程序与交接。[正式实施文件](../../protocols/E024_实施.md)由总控另写并和程序一起冻结。此处不抽正式种，不提供任何正式结果。

## 设计与方法

沿用 [E019](../E019/README.md) 的原生成器、相机、盲序、32 字节主种形式和 64×8 规模。正式主种独立一次，开发只用公开的 bytes(range(32)) 和组 0…3。预测每次只收 codes 和 initial_m，匿名号只用于输入输出，不能按组、材质或真值选择方法。三臂全部应用于所有景，另列 initial。方法名和顺序固定。

1. soft 为原逐格区间闭盒和原 soft 一倍动作及证书。
2. shift_fixed 高程图逐字节与 soft 相同。在原 soft 约束下保留扫描区间孔洞传播的端点，并加两相机全图共享平移的必要条件，仅更新证书。
3. shift 对同一收紧域重新计算一倍保护动作及证书。按 [R068 推导](../../reviews/R068/proof.md) 与 geometry68.py 实施。两平移均值造成高度误差至多 1/64 m，相对平移在全图为同一变量且在 ±1/8 m 内。另作零平移、5 m 限幅扫描。整数端点单位 1/256 m。不得把 R068 的事后接触修正、有限模板或真值分支当成预测条件。

对候选中心横纵各 14…18 和正负号共 50 支取并。真实先验、存活支、分支上限和保护逐景复核。每个有正分母的分支取同向 13 格内盘动作和除以该支幅度上界，最小值为事前保证。216 格环动作必须为零。每景 1,089 格和以第 16 列为锚、左右 4、8、12 格的 198 个有向差均做一倍保护。保留绝对高度 4 m、水平坡限 1/4、未保护双侧平均差 99 项诊断。等亮反号对同输入、同输出、零动作、无正证书。弱纹理和等亮均纳入全部硬检查。

实际条件同 E019，格高 MAE 降幅至少 0.02 m、移动至少 55 格、有向差 MAE 降幅至少 0.01 m、真实中心恢复至少 1/4。证书条件为保证至少 1/4。联合要求同时满足。每组只对 A、B 各坑丘四景取全过。三种口径都报每臂计数和两两胜平负、净增。以下三项只用联合组数，分别判断，开发批一律为 null。

|问题|阈值|
|---|---|
|H1|shift 至少 48/64|
|H2|shift 减 soft 至少 8 组|
|H3|shift 减 shift_fixed 至少 4 组|

## 交付顺序

沿用 E019 三个入口，文件名依次为 custodian24.py、predict24.py、score24.py。总控根目录调用保管与评分程序。保管端输出在 local/external/E024/{dev,formal,replay}，预测者只持有隔离 work/ 与外持 job SHA-256。预测端从 work/ 用 python -I -B code/predict24.py JOB predict，可加 --first 和 --last 指定从 1 开始的闭区间。每段核对同一全量作业，不允许部分封盘。随后同一 job 执行 seal 和 verify。同一输入的完整预测工件必须逐字节一致。

正式阶段先 freeze。每一阶段公开后再把 40 位提交号以 --published 传给下一步。依次为 draw、prepare、commit、disclose 和 score24.py formal PIN --published REV4。PIN 取公开 prediction.json 的 SHA-256。公开工件依次为 freeze.json、commitment.json、input.json、prediction.json、reveal.json。评分输出 scores/ 下逐景 trials.csv、逐组 groups.csv、逐景传播诊断 propagation.csv、汇总 summary.json 和绑定清单 manifest.json。公开后允许在隔离目录离线 replay，比对同一预测与评分。失败留档，禁止替代、删景和重抽。
