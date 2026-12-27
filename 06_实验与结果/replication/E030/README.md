# E030 证据与重放

[科学结果与限制](../../records/E030/) · [登记与执行规则](../../protocols/E030_实施.md) · [源码和人工测试](../../../05_算法代码/shape_gate/) · [机器可核查断言](../../claims/C036.json)

## 证据链

1. [抽样承诺](seeds.lock.json)冻结 58 个来源、运行版本和原始抽次文件的 SHA-256。先行发布后才接入求解器。抽次顺序、重复与否均不调整。
2. [预测承诺](predictions.lock.json)在读取评分标签前给出预测、真值副表、组级平地最大值和计算时间四张表的校验值及阈值。`run` 是抽样承诺文件的校验值。原始深度单位 m，向下为正。支持分数无量纲，阈值只在同一个分数内可比。
3. [原始抽次](draw.json)的种子是十进制整数，读取时需要保留完整的 128 位精度。组号从零开始，0 至 159 用于校准，160 至 287 用于评估。[实验索引](../../protocols/E030.json)是评分后对来源及角色的机器登记。纹理编号按 PCG64 的熵字小端组合，8 个通路组单独登记为开发组。
4. [分片列表](tables/tables.json)给出每份字节摘要。每个分片都有列头。`image` 是两轨图数组按小端双精度、C 顺序的摘要，平地在两个太阳方向间复用，不能用它单独作配对键。按 `group,slot` 唯一配对再查影像摘要。
5. [分层统计](details.csv)中 `turn=0` 是名义照明，`turn=1` 是第二轨太阳方位虚拟旋转 85°，`turn=-1` 合并两者。`law=all` 合并四种响应。`fired=-1` 表示方法没有门槛。`recovered` 只对非零真值计算，平地关注 `fired`、`mae_mm` 与 `worst_mm`。`cone_raw` 作为方法名表示带内部收缩但未做外部拒判，在预测列中同名字段指收缩前深度。`agree` 取双法同号时较小绝对值作分数，越阈报告原生深度。

## 离线复算及独立重新求解

在项目根目录用 py312 执行。离线计票只需仓库常规依赖。第二行复核[事后分解](diagnostics.json)，不参与原门槛。

```powershell
$py = 'D:\conda\miniconda3\Scripts\conda.exe'
& $py run --no-capture-output -n py312 python -B -X utf8 tools/lunar.py reproduce E030
& $py run --no-capture-output -n py312 python -B -X utf8 06_实验与结果/replication/E030/diagnose30.py
```

[全量重新求解](recompute30.py)需要补齐[相机辅件](../../../04_月球数据/repeat_geometry/)和 SpiceyPy。在相同目录用 `recompute30.py --folder redoDemo --workers 2`。使用未被占用的 redo 开头目录名，程序只向 `local/rehearsal/E030` 下新建复算记录。中断后从相同目录恢复。不能用首次运行时的 `draw` 再抽组。

比较以每个输入及所有分支为单位。对比原阈值与重算阈值两套决策，分别记录校准及评估中的触发、命中和最终判定。耗时只查历史记录，不要求复算用时一致。不得用重算的更好结果替换原预测。
