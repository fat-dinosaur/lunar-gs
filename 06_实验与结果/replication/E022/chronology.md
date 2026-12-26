# E022 交付次序和偏差

**同一 EIMMARTA 来源的测高领取机会已用尽。** E020 和 E022 共用这次机会，禁止以新编号重做。这里只列对证据身份有影响的事件。时间先后以源提交、签收与运行日志为依据。Git 的提交时间、写入者自检和单机隔离均不能替代独立保管机构。

## 先有失败，再有新试验

1. [E020 五例准入](../E020_phantoms/outcome.md)为 0/5。此时无实拍评分。新方案只改密集阶段的共用行裁剪，尤其会影响后续斜面重投影。[E022 预案](../../protocols/E022_实施.md)在另抽两个种子前更正纬带计数。原组和开发例不参与新票。
2. [新十例配对表](../E022_phantoms/report/pairs.csv)中六法和十法的合格窗均由 0 变 10。两臂选峰相同，支持增加。[公共位置诊断](../E022_phantoms/report/matched.csv)只衡量同域，不能把准入解释为精度提升。[d896914](https://github.com/fat-dinosaur/lunar-gs/commit/d896914) 单列实拍的预测和评分依赖。
3. 标签的 `UNIT` 为 `Scaled I/F`。独立检查脚本初版不识别此写法，修订见 [24f797c](https://github.com/fat-dinosaur/lunar-gs/commit/24f797c)。使用原始标签和 [LROC 产品说明](https://pds.lroc.im-ldi.com/data/LRO-L-LROC-5-RDR-V1.0/LROLRC_2001/DOCUMENT/LROCSIS.PDF#page=15) 复核缩放及零偏，未改动估计输入。见[头部](review/headersB.json)和[签收](review/receiptsB.json)。内部重投影方程的残差只检验求解器自洽。
4. 开始运行时一条影像工作进程在 005 和 011 后出现 `threadpoolctl` 的 `GetModuleFileNameEx` 故障。原配置原分片续算，已写件按相同约定重验。未补抽、改阈值或删除失败窗。全部 364 个窗口都有正式回执，含所有拒判。

## 与“公开后独立复核”的时间差

先封盘，制作不含测高的可公开镜像。R063 首次以隔离参数 `-I` 调用时导入失败，改用 `-s` 后，依据封盘预测的派生数组核对窗口、资格和掩膜。**首轮完整独立检查是在本地镜像就绪后、GitHub 推送前完成。** [预测与 R063](https://github.com/fat-dinosaur/lunar-gs/commit/b63a39b) 同次提交。不能声称外部观察者已有机会在该轮检查前取得预测。

远端公布后、接触测高前，再从镜像核对固定资格。测高用毕后完整重演 R063，13,736 份数组检查形成与原来相同的结果。这项事后核查不能倒推更早的远端时间。详见 [R063](review/r063.json) 和[固定资格](review/support.json)。按要求先于测高确定的支持域为 2,881 个点，未按测高选择。

## 单次结算

- [R078](../../reviews/R078/) 指出先写七件再复核有部分结果提前落盘的风险，并要求单独核准 R072。[e1b078c](https://github.com/fat-dinosaur/lunar-gs/commit/e1b078c) 改为先内存复核，核对八件和授权后签收。空、全和混合人工交付、故障演练见 [drill](review/drill.json) 和 [recount](review/recount_drill.json)。[0b7a596](https://github.com/fat-dinosaur/lunar-gs/commit/0b7a596) 固定入口，使用独立摘要逐项核对实现、交付目标、公开数据、名称与大小。授权仅及固定支撑内按窗归零的相对整数毫米。
- [占用](consumed.json) 成功后按约定检查原包。一次交付中原评分与 R072 对同一相对读数进行两套计算，复查 120 项计算、1,352 个分层条目与 10 个指定比较。[审批](settlement/authority.json) · [复核](settlement/recount.json) · [最终签收](settlement/verified.json)。这是两套实现的一致性检查，样本只有一份。
- [6e1448f](https://github.com/fat-dinosaur/lunar-gs/commit/6e1448f) 关闭入口，[d7a0816](https://github.com/fat-dinosaur/lunar-gs/commit/d7a0816) 公开签收。没有发布绝对半径、相对测高行或逐边误差。公开复算最细到分层表与指定对比，仅能验证这些表和签收的一致性，不能从头重算与原始测高的差。
