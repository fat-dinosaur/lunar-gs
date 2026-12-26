# R105　披露后复算方法

[登记](POST_PLAN.md) · [主分析程序](post.py) · [重演入口](post_replay.py) · [独立汇总核验](test_post.py) · [原评分器](shape.py) · [原推导](README.md)

复核以 Git `83218e075a3b24379c93451e97bdd1e95e6e0324` 的 [E025 模拟](../../protocols/E025_实施.md) 为准。公开材料先于本次登记。R105 的评分函数与开发提交 `e2d9983` 相同，披露后单独提交计划 `9469979` 和执行代码 `453f64e`。原四组开发与这一批完全分开。

## 复算

PowerShell 7，使用与 [freeze.json](../../replication/E025/freeze.json) 一致的 Windows py312 环境，NumPy 1.26.4、SciPy 1.17.1、Python 3.12.13。在已初始化 conda 的仓库根目录执行。若 conda 未加入命令搜索路径，用调用运算符及本机 conda.exe 路径替换命令名。

```powershell
$r = '06_实验与结果/reviews/R105'
$env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = $env:BLIS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = $env:OMP_THREAD_LIMIT = $env:NUMEXPR_NUM_THREADS = '1'
foreach ($file in 'test_shape.py','test_post.py','post.py') {
    conda run -n py312 python -B -I -X utf8 "$r/$file"
    if ($LASTEXITCODE -ne 0) { throw $file }
}
```

前两项只跑手造检验。`post.py` 默认完整重演后逐字节比较本目录三件统计，统一换行到 LF。`--emit` 只在三件都不存在时创建。每次完整重演都在本工作树 `local/` 下创建新的 `r105-post-*` 目录，保留本次临时文件，输入和预测裸数组合计约 396 MiB，另需记录与中间表空间。不接受替代目录和种子，不读取此前运行产物。

1. 先核冻结、承诺、输入、预测、披露、冻结源码和 `shape.py` 的 SHA-256。只调用公开的 `custody25.replay(新目录, False)`，不走主命令分发。原预测子进程白名单保持不变，不能获得真形和本诊断。
2. 重演产生的四件阶段记录分别与公开文件字节相等后，再从已披露材料按原函数重建匿名键到组、族、制度和真形的映射。逐件检查 768 个输入与预测的摘要、序列化往返、raw 与输入相等、同组同族三制度真形相同、14 法与 10,752 条原计价身份无缺重。这里的签名核对指公开 SHA-256 摘要一致。
3. 用全场显式最小二乘与 3×3 滑窗均值复算原两项损失，同原评分代码交叉检查。以原评分的 binary64 损失计算双降及有效改善，同 `useful` 逐项比对。对每份预测单独计算四个形态标量，检查能量恒等式及全场上界，数值复核误差须小于 $10^{-12}$ m²。没有更换原判定阈值。
4. 独立核验器按 64 行组矩阵重算全部分层均值、组标准误、逐次实删一整组的均值范围、关键事件数和首个见证。合成检验特别构造仅 1 组出现 9 景反例的情况，以发现把组数算成景数的错误。

## 输出字段

- `post_manifest.json` 记录五件公开材料和形态函数的摘要、原重演所得四件计价输出摘要、数值复核上限和两张 CSV 摘要。`shape_rows_sha256` 对匿名键升序、键内原法序的 `[key, group, family, regime, method, A, B, C, R]` 逐行调用原 `predict25.encode` 后串接计算，不另存逐格结果。
- `post_summary.csv` 每法 25 行，共 350 行。每族及非平地合并、全体合并，各给名义、中间、压力及全制度四行。另给非平地 `middle_stress` 一行，与原 H2 的六景范围对应，不据此重投票。分层相互重叠。`n` 是场景数，每层均有 64 组。
- `a,b` 是真形局部起伏 RMS 与同形有符号幅度的均值，单位 m。`p,u,ell` 依次是逐景 $(B-A)^2$、$C^2$、$R^2$ 的均值，`dp,du,dl` 是相对稳健局部平面 plane 的配对均差，方法减 plane，单位 m²。与原日志的全局投影系数 `shape` 不同。先按景投影，不对多景共拟一次幅度。
- 设 $z_g$ 为同组内所选场景的配对均差。表中每项均差为 $\bar z=\sum_g z_g/64$，`_se` 为 $\sqrt{\sum_g(z_g-\bar z)^2/(64\times63)}$。`_loo_min/max` 为逐组删除后的最小和最大均差。各层组内景数一致，但独立模拟单位只有组。标准误仅描述这套模拟下的组间波动，不提供事后显著性或同时保证。
- 事件字段为场景数，同名 `_groups` 为至少 1 景发生该事件的组数。`same_scores` 只指本诊断与原损失均相同，不能代替原动作标记。`amp/unmatch/detail` 表示 P、U、L，`better/worse` 为相对 plane 下降或上升超过 $10^{-8}$ m²。`strict` 要求 P 加重，且 $0\le B_{方法}<B_{plane}\le A$。`both` 要求原两项损失均下降超过 $10^{-8}$ m²，`useful` 还要求两项分别至少改善基准的 1%。后缀 `_atten` 表示叠加严格衰减，`_betterL` 表示还要求 L 下降超过容差。原协议另有退步、证书和计组规则，本表不重定义。
- `post_examples.csv` 仅在原有效改善且 L 降又严格衰减时，按方法、地形、制度记录组号最小的见证。`case` 保留四位匿名键，`h,d` 是原高度和原高差均方误差。CSV 显示 12 位有效数字，计数依据未舍入值。
