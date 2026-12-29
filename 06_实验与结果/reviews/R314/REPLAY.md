# 离线复算

从工作树顶层执行。在 Windows PowerShell 7 只给本进程设置数学库的单线程变量。需要 py312 与 NumPy，无网络、原图、姿轨内核、缓存或 GPU 依赖。

~~~powershell
$env:OMP_NUM_THREADS = $env:OPENBLAS_NUM_THREADS = $env:MKL_NUM_THREADS = '1'
& 'D:\conda\miniconda3\Scripts\conda.exe' run --no-capture-output -n py312 python -I -B -X utf8 '06_实验与结果/reviews/R314/audit.py'
~~~

[入口](audit.py)默认只读，核对十个输入的 LF 归一化 SHA-256、全部 15 行及两个摘要。计数、字段、键次序约束和散列单独校验。浮点结果逐值比较，使用相对容差 $2\times10^{-10}$ 或绝对容差 $2\times10^{-12}$，不用于改变任何归档判据。单元测试另查退化双目、非等距变换、三接触点最小圆、漏掉窗口和列符号反转。显式附加 --emit 会用当前输入重写本目录四份表，核查旧结果不使用它。

## 数据和代码

- [输入清单](inputs.json)列出 E032 的读取回执、两份纯 A 期公开导数及 E032、033、034、036、038、039、040 逐窗表。回执验证两件 CDR 身份和两套分段的登记范围，未重新验证原字节。几何仅取[15 行向量](../../../04_月球数据/ratio_geometry/vectors.json)和[逐中心交叉表](../../../04_月球数据/pointing_evidence/geometry.json)中的 centers_0m。其余的非 A 资料不进入计算。
- [几何程序](sensitivity.py)生成 [centers.csv](centers.csv) 和 [geometry.json](geometry.json)。逐窗表用 14 位有效数字，汇总在未舍入值上计算，limits 为逐字段的最小和最大值。shared 的 J 为原生雅可比，J_fd 为原模型在当地三轴 ±0.5 m 的各自差分，radial 为固定首眼射线的 ±4 m 差分。三种路径只检查局部算术，输入有限精度，未做定向舍入。解析紧性和机器数值的地位分开，详见[公式](METHOD.md)。
- [逐表核账](windows.py)仅聚合已公开的行和列，按 k 检查所用切片各有 15 个固定窗口，额外检查旧见证键、旧边分母和两尺度计数。[history.json](history.json)保存原表均值、有效数、负对照及反例。[解读](HISTORY.md)列明失效占位及历史依赖。没有为任何影像重跑匹配、评分或优化。
- 先提交问题判据，再登记消元口径。核实原脚本时已可见旧结论。两条只读复核分别对照几何和历史，主程序另算。零均形变的奇异值、单窗抬升、共用偏置读出、纯朗伯法向例以及 E034 的偏移单位换算属于补充诊断，和已知历史均无留出含义。没有使用资料目录中的另一套等间距筛选格替代 $256k$ m 的 15 个中心。

## centers.csv 字段

|列名|含义及单位|
|---|---|
|k、convergence_deg、sun_deg、phase_gap_deg|窗号、交会角、太阳夹角、次眼减首眼相位角（°）|
|slope_E、slope_N、slope_norm、ray_gap|两视线的水平位移差及其模，逆导求得的视线斜率与观测方向换算的最大差，均为 m/m|
|du、dv、fixed1、fixed2、stacked|固定首眼的次眼列、行导数与模，换锚后的模，两眼合并消水平后的模，均为 px/m|
|tau_perp、tau_along|每米 E034 固定横移对次眼的核线法向、切向响应，px/m|
|one_px_m、row_only_m_px、stacked_m_px|固定首眼二维、仅行、堆叠单位误差换算，m/px|
|two_ls_m_px、two_minimax_m_px、common_ls_m_px|各眼限一个单位球时普通最小二乘与极小极大误差，以及相同像偏时普通最小二乘误差，m/px|
|px_for_50mm、limit50_px|固定首眼时两候选的二维分离及两眼各限球时可保证区分的临界半径，px|
|fd_d_gap、fd_stack_gap、radial_gap、fd_radial_gap、naive_d_gap|分量差分对主路径的锚定差、堆叠差，射线差分对主路径的差、两差分间的差，以及直接减固定点高度列的偏差，px/m|
|min_m_px、max_m_px、area1、area2|两眼水平逆导长度极值（m/px），每个单位像面方格在零高切面的面积（m²）|
|slant1、slant2、fold1、fold2、shade、period_m|单位径向升高所减的斜距（m/m），各眼折叠及两光路较低的挡光临界坡度（m/m），4 m 别名构造所用周期（m）|
|sun_cond、lambert_angle|两太阳方向矩阵的非零奇异值比，纯朗伯反例的法向夹角（°）|
|log_L、log_LS、power_cancel、rho_plus_over_minus、same_power_log_gap|±1% 东坡的对数比差（指数 0 和 1）、零差指数、两假设的材质比、跨窗固定中心指数时的对数比差，均无量纲|
